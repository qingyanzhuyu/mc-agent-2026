"""Open-ocean emergency escape: actual rescues and dispatch across bobbing."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop.flee_retry import mark_fast_flee_stall
from mcagent.loop.floating_surface import FloatingSurfaceBudget
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive

from test_escape_water import EscapeWorld, _basin_blocks, _swim_one_block
from test_flee_stuck_fight_back import CloseThreatWorld, STALLED


class CloseThreatDispatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.world = CloseThreatWorld(items={"stone_sword": 1}, health=10.17)
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(mode="focus", focus_skill="gather_wood", focus_args={"count": 1})
        self.planner.rules.station_client = self.world

    def select(self):
        self.state.set_status(self.world.status())
        return self.planner.select(self.state, [])

    def test_unhurt_neutral_does_not_interrupt_work_even_with_stale_flee_intent(self):
        for name in ("enderman", "zombified_piglin", "piglin", "wolf", "bee", "iron_golem", "llama"):
            with self.subTest(name=name):
                self.world.mob.update(name=name, pos=[5.5, 64, 0.5])
                self.state.set_safety_intent({"kind": "flee", "why": f"{name} 距离 5"})
                self.assertEqual(self.select().skill.name, "gather_wood")

    def test_zombie_above_ceiling_is_not_a_close_threat(self):
        self.world.mob["pos"] = [2.5, 76, 0.5]
        self.world.blocks[0, 66, 0] = "stone"
        self.state.set_safety_intent({"kind": "flee", "severity": "urgent", "why": "旧距离"})
        status = self.world.status

        def coarse_status(**kwargs):
            st = status(**kwargs)
            st["nearest_hostile"].pop("pos")
            return st

        with patch.object(self.world, "status", side_effect=coarse_status):
            self.assertEqual(self.select().skill.name, "gather_wood")

    def test_same_level_solid_wall_is_not_a_close_threat(self):
        self.world.blocks.update({(1, y, 0): "stone" for y in (64, 65)})
        self.assertEqual(self.select().skill.name, "gather_wood")

    def test_third_failed_retreat_dispatches_locked_counter_and_attacks_without_moving(self):
        from mcagent.loop.flee_retry import flee_retry_scope, record_flee_result

        self.state.set_status(self.world.status())
        for _ in range(3):
            record_flee_result(self.state, flee_retry_scope(self.state), tuple(self.state.pos), STALLED, fast=True)
        decision = self.select()
        self.assertEqual(decision.skill.args["intent"], "flee")
        self.assertTrue(decision.skill.stalled_flee)
        self.assertEqual(decision.skill.counter_target, ("zombie", 7))
        drive(decision.skill, self.ex, self.state)
        self.assertEqual(self.ex.acts, ["attack"])
        hit, = [args for action, args in self.world.calls if action == "attack"]
        self.assertEqual((hit["entity_id"], hit["chase"]), (7, False))

    def test_close_creeper_still_dispatches_retreat(self):
        self.world.mob.update(name="creeper", pos=[3.5, 64, 0.5])
        decision = self.select()
        self.assertTrue(decision.safety_escape)
        self.assertEqual(decision.skill.args["intent"], "flee")

    def test_counter_and_retreat_hold_cannot_displace_a_real_group_or_low_hp(self):
        from mcagent.loop.flee_retry import flee_retry_scope, record_flee_result

        for risk in ("group", "low_hp"):
            with self.subTest(risk=risk):
                self.world.mob["id"] += 10
                self.world.st["health"] = 7.5 if risk == "low_hp" else 10.17
                self.state.set_status(self.world.status())
                rows = [self.world.mob]
                if risk == "group":
                    rows += [
                        {**self.world.mob, "id": 8, "pos": [-2.5, 64, 0.5]},
                        {**self.world.mob, "id": 9, "pos": [0.5, 64, 3.5]},
                    ]
                with patch.object(self.world, "get_entities", return_value={"entities": rows}):
                    for _ in range(5):
                        record_flee_result(self.state, flee_retry_scope(self.state), tuple(self.state.pos), STALLED,
                                           fast=True, client=self.world)
                    self.assertEqual(self.select().skill.args["intent"], "flee")

    def test_five_harmless_failures_resume_work_until_damage_or_expiry(self):
        from mcagent.loop.flee_retry import flee_retry_scope, record_flee_result

        for wake, start in (("damage", 1), ("expiry", 200)):
            with self.subTest(wake=wake), patch("time.monotonic", return_value=start) as clock:
                self.world.mob["pos"] = [5.5, 64, 0.5]
                self.world.mob["id"] += 1
                self.world.st["health"] = 10.17
                self.state.set_status(self.world.status())
                scope = flee_retry_scope(self.state)
                for now in range(start, start + 5):
                    clock.return_value = now
                    self.assertEqual(self.select().skill.args["intent"], "flee")
                    # A short sidestep can still fail to clear the mob without being an in-place stall.
                    origin = tuple(self.state.pos)
                    self.world.st["pos"][0] = 0.9 if origin[0] == 0.5 else 0.5
                    self.state.set_status(self.world.status())
                    record_flee_result(self.state, scope, origin,
                                       "脱离未完成：敌对生物仍处于近战威胁距离", fast=True)
                self.assertEqual(self.select().skill.name, "gather_wood")
                if wake == "damage":
                    self.world.st["health"] -= 1
                    self.state.set_status(self.world.status())
                    self.world.st["health"] += 1  # A heal before dispatch must not hide the drop.
                else:
                    clock.return_value = start + 4 + 120
                self.assertEqual(self.select().skill.args["intent"], "flee")


class OpenOceanWorld(EscapeWorld):
    def __init__(self, *, items=None, daytime=False):
        super().__init__(pos=(0.5, 62.2, 0.5), items=items, in_water=True)
        self.st.update(is_day=daytime, on_ground=False, oxygen=20)
        self.mount_succeeds = True
        self.boat = None

    def get_block(self, pos, *, use_cache=True):
        if tuple(pos) not in self.blocks and pos[1] <= 62:
            return {"name": "water", "properties": {"level": "0"}}
        return super().get_block(pos, use_cache=use_cache)

    def get_entities(self, radius=32, types=None):
        return {"entities": [self.boat] if self.boat else []}

    def use_item(self, item, target=None, **kwargs):
        receipt = super().use_item(item, target, **kwargs)
        self.items[item] -= 1
        x, y, z = target["pos"]
        self.boat = {"id": 23, "name": item, "pos": [x + .5, y + .875, z + .5]}
        return {**receipt, "entity": self.boat}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        if self.mount_succeeds and entity_id == self.boat["id"]:
            self.st.update(in_vehicle={"id": entity_id, "name": self.boat["name"]})
        return {"entity": self.boat}


class ShoreThreatWorld(EscapeWorld):
    def __init__(self):
        blocks = {(x, y, z): "water" for x in range(-18, 19) for z in range(-18, 19) for y in range(58, 63)}
        blocks[0, 62, 0] = "dirt"
        super().__init__(pos=(0.5, 63, 0.5), blocks=blocks)
        self.set_hostile("drowned", [0.5, 59, 7.5])
        self.st.update(is_day=True, offhand={"name": "shield", "count": 1})
        self.other = {"id": 8, "type": "hostile", "name": "enderman", "pos": [0.5, 59, -14.5]}

    def set_hostile(self, name, pos, *, entity_id=7):
        self.st["nearest_hostile"] = {
            "id": entity_id, "name": name, "dist": round(math.dist(self.st["pos"], pos), 1),
        }
        self.hostile = {**self.st["nearest_hostile"], "type": "hostile", "pos": pos}

    def get_entities(self, radius=32, types=None):
        return {"entities": [mob for mob in (self.hostile, self.other) if mob
                             and math.dist(self.st["pos"], mob["pos"]) <= radius]}


class OpenWaterEmergencyEscapeTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        for patched in (patch.dict(_COOLDOWN, clear=True),
                        patch("time.monotonic", lambda: self.now), patch("time.time", lambda: self.now)):
            patched.start()
            self.addCleanup(patched.stop)

    def session(self, world):
        ex, state = world.session()
        planner = CampaignPlanner(ledger=(), read_block=world.get_block, clock=lambda: self.now)
        return ex, state, planner

    def surface(self, planner, state):
        decision = planner.select(state, [])
        self.assertEqual(decision.skill.name, "emergency_escape")
        self.assertEqual(decision.skill.args, {"intent": "surface"})
        return decision.skill

    def test_deep_drowned_on_one_block_shore_yields_dispatch_instead_of_repeated_guard(self):
        world = ShoreThreatWorld()
        ex, state, planner = self.session(world)
        self.assertEqual(planner.select(state, []).skill.args, {"intent": "flee"})

        attempts = []
        for second in range(30):
            decision = planner.select(state, [])
            if decision.skill is not None and decision.skill.name == "emergency_escape":
                self.assertEqual(decision.skill.args, {"intent": "flee"})
                with self.assertRaisesRegex(Replan, "岸边.*退避"):
                    drive(decision.skill, ex, state)
                attempts.append(second)
            else:
                self.assertTrue(decision.safety_escape)
                self.assertIn(decision.skill.name if decision.skill else None, (None, "scout_island"))
            self.now += 1

        self.assertEqual(attempts, [0, 5, 10, 15, 20, 25])
        self.assertEqual(world.control_requests, [])
        self.assertEqual(world.move_requests, [])

    def test_shore_backoff_releases_for_changed_threat_hurt_or_water(self):
        for change in ("closer", "different", "hurt", "submerged"):
            with self.subTest(change=change):
                world = ShoreThreatWorld()
                ex, state, planner = self.session(world)
                with self.assertRaisesRegex(Replan, "岸边.*退避"):
                    drive(planner.select(state, []).skill, ex, state)
                self.now += 0.25
                if change == "closer":
                    world.set_hostile("drowned", [0.5, 59, 4.5])
                elif change == "different":
                    world.set_hostile("zombie", [0.5, 63, 6.0], entity_id=9)
                elif change == "hurt":
                    world.st["health"] = 18
                else:
                    world.st.update(in_water=True, submerged=True, on_ground=False, oxygen=5)
                state.set_status(world.status())
                decision = planner.select(state, [])
                self.assertEqual(decision.skill.name, "emergency_escape")
                self.assertEqual(decision.skill.args, {"intent": "surface" if change == "submerged" else "flee"})

    def test_shore_guard_is_preserved_without_deep_water_proof_or_with_another_threat(self):
        for case in ("shallow", "shooter"):
            with self.subTest(case=case):
                world = ShoreThreatWorld()
                if case == "shallow":
                    world.set_hostile("drowned", [0.5, 62, 8.5])
                else:
                    world.other = {"id": 8, "type": "hostile", "name": "skeleton", "pos": [0.5, 63, -8.5]}
                ex, state, planner = self.session(world)
                with self.assertRaisesRegex(Replan, "水平位移不足 0.35m"):
                    drive(planner.select(state, []).skill, ex, state)
                guard, = world.control_requests
                self.assertTrue(guard["sneak"])
                self.assertFalse(world.st["blocking"])

    def test_night_resurface_without_known_shore_defers_the_next_shore_attempt(self):
        world = OpenOceanWorld()
        world.st.update(pos=[0.5, 61.0, 0.5], submerged=True, oxygen=5)
        ex, state, planner = self.session(world)
        world.on_control = lambda _: world.st.update(pos=[0.5, 62.2, 0.5], submerged=False, oxygen=20)
        skill = self.surface(planner, state)

        with self.assertRaisesRegex(Replan, "登岸未完成"):
            drive(skill, ex, state)
        pulse, = [req for req in world.control_requests if req.get("jump") or req.get("forward")]
        self.assertTrue(pulse["jump"])
        self.assertFalse(pulse.get("forward"))
        self.assertTrue(state.st["in_water"])
        self.assertFalse(state.st["submerged"])
        self.assertIn("仍处于水中", skill.verify_done(state))

        self.now += 0.1
        decision = planner.select(state, [])
        self.assertIsNone(decision.skill)
        self.assertIn("开阔水域", decision.reason)

    def test_near_enemy_in_water_uses_surface_instead_of_scout_after_failed_retreat(self):
        for fast_stall in (False, True):
            with self.subTest(fast_stall=fast_stall), patch.dict(_COOLDOWN, clear=True):
                world = OpenOceanWorld()
                world.st.update(health=1.48, nearest_hostile={
                    "id": 7, "name": "drowned", "dist": 7.8, "pos": [-7.3, 62.2, 0.5],
                })
                _, state, planner = self.session(world)
                state.set_safety_intent({"kind": "heal"})
                flee = make("emergency_escape", {"intent": "flee"})
                if fast_stall:
                    mark_fast_flee_stall(state)
                else:
                    flee.mark_failed()

                decision = planner.select(state, [])
                self.assertTrue(decision.safety_escape)
                self.assertEqual(decision.skill.name, "emergency_escape")
                self.assertEqual(decision.skill.args, {"intent": "surface"})

                flee.mark_failed()
                decision.skill.mark_failed()
                decision = planner.select(state, [])
                self.assertTrue(decision.safety_escape)
                self.assertIsNone(decision.skill)

    def test_two_shore_misses_survive_drift_and_resurfacing(self):
        for daytime in (False, True):
            with self.subTest(daytime=daytime):
                world = OpenOceanWorld(daytime=daytime)
                if daytime:
                    world.st["nearest_hostile"] = {"name": "drowned", "dist": 17}
                ex, state, planner = self.session(world)
                for x in (0.5, 2.5):
                    world.st["pos"] = [x, 62.2, 0.5]
                    state.set_status(world.status())
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(self.surface(planner, state), ex, state)
                    last_miss = self.now
                    self.now += 2
                self.assertEqual(ex.acts, [])  # No untargeted swimming from the surface.

                for x in (3.5, 4.5, 5.5):
                    self.now += 1
                    world.st["pos"] = [x, 62.2, 0.5]
                    state.set_status(world.status())
                    decision = planner.select(state, [])
                    self.assertIsNone(decision.skill)
                    self.assertTrue(decision.safety_escape)

                world.st.update(pos=[5.5, 61.0, 0.5], submerged=True, oxygen=5)
                state.set_status(world.status())
                world.on_control = lambda _: world.st.update(pos=[5.5, 62.2, 0.5], submerged=False)
                skill = self.surface(planner, state)
                if daytime:
                    drive(skill, ex, state)
                else:
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(skill, ex, state)
                pulses = [keys for keys in world.control_requests if keys.get("jump")]
                self.assertEqual(len(pulses), 1)
                self.assertFalse(any(keys.get("forward") for keys in world.control_requests))
                self.assertIsNone(planner.select(state, []).skill)

                # Continued misses release only one recheck at a time. Move
                # cells at each retry so the legacy same-cell budget cannot mask a regression.
                for i, backoff in enumerate((60, 120, 240, 300, 300, 300, 300)):
                    world.st["pos"] = [6.5 + i % 2, 62.2, 0.5]
                    state.set_status(world.status())
                    self.now = last_miss + backoff - 0.25
                    self.assertIsNone(planner.select(state, []).skill)
                    self.now += 0.25
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(self.surface(planner, state), ex, state)
                    last_miss = self.now

    def cool_open_water(self, world):
        ex, state, planner = self.session(world)
        for _ in range(2):
            with self.assertRaisesRegex(Replan, "登岸未完成"):
                drive(self.surface(planner, state), ex, state)
            self.now += 2
        return ex, state, planner

    def test_swell_does_not_redispatch_surface_or_clear_floating_budget(self):
        world = OpenOceanWorld(daytime=True)
        world.st["nearest_hostile"] = {"name": "drowned", "dist": 17}
        ex, state, planner = self.cool_open_water(world)
        budget = FloatingSurfaceBudget()
        budget.dispatch(state)
        budget.dispatch(state)
        self.assertTrue(budget.defers(self.now))
        for _ in range(12):
            for y, submerged in ((61.3, True), (62.6, False)):
                self.now += 0.65
                world.st.update(pos=[0.5, y, 0.5], submerged=submerged, oxygen=20)
                state.set_status(world.status())
                budget.observe(state, state.st)
                self.assertTrue(budget.defers(self.now))
                self.assertIsNone(planner.select(state, []).skill)
        self.assertEqual(ex.acts, [])

        world.st.update(pos=[0.5, 61.3, 0.5], submerged=True)
        state.set_status(world.status())
        with self.assertRaisesRegex(Replan, "登岸未完成"):
            drive(make("emergency_escape", {"intent": "surface"}), ex, state)
        self.assertEqual(ex.acts, [])

        world.st["oxygen"] = 11
        state.set_status(world.status())
        budget.observe(state, state.st)
        self.assertFalse(budget.attempted)

    def test_cooling_does_not_mask_oxygen_depth_or_unverified_air(self):
        for y, oxygen, top in ((61.3, 9, "air"), (60.4, 20, "air"),
                               (61.3, 20, "stone"), (61.3, 20, None)):
            with self.subTest(y=y, oxygen=oxygen, top=top):
                world = OpenOceanWorld()
                _, state, planner = self.cool_open_water(world)
                world.st.update(pos=[0.5, y, 0.5], submerged=True, oxygen=oxygen)
                world.blocks[(0, 64, 0)] = top
                state.set_status(world.status())
                self.assertEqual(self.surface(planner, state).args["intent"], "surface")

    def test_cooling_allows_new_waterline_tread_during_swell(self):
        for needs_step in (False, True):
            with self.subTest(needs_step=needs_step):
                world = OpenOceanWorld()
                ex, state, planner = self.cool_open_water(world)
                self.assertIsNone(planner.select(state, []).skill)
                self.now += 25  # Still cooling from the second shore miss.
                world.blocks[(1, 61 if needs_step else 62, 0)] = "stone"
                if needs_step:
                    world.items["cobblestone"] = 1
                    state.set_inventory(world.inventory())
                world.invalidate_block_cache()
                world.st.update(pos=[0.5, 61.3, 0.5], submerged=True)
                state.set_status(world.status())
                world.on_move = lambda _: world.st.update(in_water=False, submerged=False, on_ground=True)
                drive(self.surface(planner, state), ex, state)
                self.assertFalse(state.st["in_water"])
                self.assertEqual("place" in ex.acts, needs_step)
                self.assertFalse(any(keys.get("jump") and not keys.get("forward")
                                     for keys in world.control_requests))

    def test_shallow_step_precedes_blind_swimming(self):
        world = OpenOceanWorld(items={"cobblestone": 1})
        world.blocks[(1, 61, 0)] = "stone"
        world.on_move = lambda _: world.st.update(in_water=False, on_ground=True)
        ex, state, planner = self.session(world)
        drive(self.surface(planner, state), ex, state)
        self.assertEqual(ex.acts[0], "place")
        self.assertEqual(world.blocks[(1, 62, 0)], "cobblestone")
        self.assertFalse(state.st["in_water"])

    def test_boat_is_deployed_and_boarded_instead_of_swimming(self):
        for mounted in (True, False):
            with self.subTest(mounted=mounted):
                world = OpenOceanWorld(items={"oak_boat": 1})
                world.mount_succeeds = mounted
                ex, state, planner = self.session(world)
                skill = self.surface(planner, state)
                if mounted:
                    drive(skill, ex, state)
                    self.assertEqual(skill.verify_done(state), "")
                    decision = planner.rules.choose_urgent_survival_or_safe_mode(state)
                    self.assertIsNone(decision.skill if decision else None)
                else:
                    with self.assertRaisesRegex(Replan, "登岸未完成"):
                        drive(skill, ex, state)
                self.assertEqual(ex.acts, ["use_item", "interact"])

    def test_unsafe_covered_roof_is_left_intact_and_escape_probes_sideways(self):
        for depth, oxygen, roof in (
            (8, 14, ("stone",)),
            (8, 14, ("deepslate", "stone", "stone")),
            (8, 14, ("podzol", "mycelium")),
            (2, 11, ("dirt", "deepslate")),
        ):
            with self.subTest(depth=depth, oxygen=oxygen, roof=roof):
                blocks = _basin_blocks(fy=44 - depth, depth=depth)
                blocks.update({(x, 44, z): "bedrock" for x in range(-1, 2) for z in range(-1, 2)})
                # The eastern water column reaches air above the route search's ascent limit.
                blocks.update({(1, y, 0): "water" for y in range(44, 48)})
                blocks.update({(0, y, 0): material for y, material in enumerate(roof, 44)})
                world = EscapeWorld(pos=(0.5, 42, 0.5), blocks=blocks, items={"iron_pickaxe": 1},
                                    in_water=True, submerged=True)
                world.st.update(on_ground=False, oxygen=oxygen)

                def swim(req):
                    if req.get("forward"):
                        _swim_one_block(world, req)
                    elif req.get("jump") and world.st["submerged"]:
                        self.assertAlmostEqual(world.st["pos"][0], 1.5)
                        world.st["pos"][1] = 47.5
                        world.st.update(submerged=False, oxygen=20)

                world.on_control = swim
                ex, state, planner = self.session(world)
                drive(self.surface(planner, state), ex, state)

                self.assertNotIn("equip", ex.acts)
                self.assertNotIn("dig", ex.acts)
                sweep, rise = world.control_requests[:2]
                self.assertTrue(sweep.get("forward") and not sweep.get("jump"))
                self.assertTrue(rise.get("jump") and not rise.get("forward"))
                self.assertFalse(state.st["submerged"])

    def test_multilayer_cave_roof_is_cut_bottom_up_and_then_used_to_breathe(self):
        for material, pick in (("andesite", "stone_pickaxe"), ("deepslate", "iron_pickaxe")):
            with self.subTest(material=material):
                blocks = _basin_blocks(fy=42, depth=2, radius=0)
                blocks.update({(0, 44, 0): material, (0, 45, 0): "dirt", (0, 46, 0): "tuff"})
                world = EscapeWorld(pos=(0.5, 42, 0.5), blocks=blocks, items={pick: 1},
                                    in_water=True, submerged=True)
                world.st.update(on_ground=False, oxygen=12)

                def lift(req):
                    self.assertTrue(req["jump"])
                    self.assertTrue(all((0, y, 0) not in world.blocks for y in (44, 45, 46)))
                    world.st.update(pos=[0.5, 44, 0.5], submerged=False, oxygen=20)

                world.on_control = lift
                ex, state, planner = self.session(world)
                steps = drive(self.surface(planner, state), ex, state)
                self.assertEqual([(s["op"], s.get("pos")) for s in steps if s["op"] in ("dig", "control")],
                                 [("dig", [0, 44, 0]), ("dig", [0, 45, 0]), ("dig", [0, 46, 0]), ("control", None)])
                self.assertEqual(state.st["held"]["name"], pick)
                self.assertFalse(state.st["submerged"])

    def test_underground_surface_cooldown_yields_to_observed_dry_exit(self):
        blocks = _basin_blocks(fy=42, depth=2, radius=0)
        blocks[(0, 44, 0)] = "stone_bricks"
        world = EscapeWorld(pos=(0.5, 42, 0.5), blocks=blocks, in_water=True, submerged=True)
        world.st.update(time_of_day=6000, oxygen=17)
        ex, state, planner = self.session(world)
        remember_underground(state)
        for i in range(3):
            skill = self.surface(planner, state)
            with self.assertRaisesRegex(Replan, "实心顶板下无已验证脱险路径"):
                drive(skill, ex, state)
            self.assertIn("dig", ex.acts)  # C-1514: each dispatch cuts the head block once.
            ex.acts.clear()
            world.blocks[(0, 44, 0)] = "stone_bricks"
            world.invalidate_block_cache()
            skill.mark_failed(cooldown_s=12 if i == 2 else 1)
            self.now += 1

        def land(req):
            self.assertTrue(req["forward"])
            _swim_one_block(world, req)
            world.st.update(in_water=False, on_ground=True)

        # The current cell becomes breathable; nearby air alone is not enough
        # without a floor and safe runout.
        world.st.update(submerged=False, oxygen=20)
        world.blocks[(0, 43, 0)] = "air"
        state.set_status(world.status())
        self.assertIsNone(planner.select(state, []).skill)
        world.blocks.update({(1, 42, 0): "air", (1, 43, 0): "air", (1, 41, 0): "stone",
                             (2, 42, 0): "stone", (2, 43, 0): "stone"})
        world.invalidate_block_cache()
        world.on_control = land
        self.now += 2
        self.assertTrue(make("emergency_escape", {"intent": "surface"}).is_cooling(state))
        decision = planner.select(state, [])
        self.assertIsNotNone(decision.skill)
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["control"])
        self.assertFalse(state.st["in_water"])
        self.assertEqual(planner.select(state, []).skill.name, "return_to_surface")

    def test_covered_pocket_rechecks_within_30_seconds_if_a_dry_exit_is_not_yet_observed(self):
        blocks = _basin_blocks(fy=42, depth=2, radius=0)
        blocks[(0, 44, 0)] = "stone_bricks"
        world = EscapeWorld(pos=(0.5, 42, 0.5), blocks=blocks, in_water=True, submerged=True)
        world.st.update(time_of_day=15000, oxygen=17)
        ex, state, planner = self.session(world)
        remember_underground(state)
        skill = self.surface(planner, state)
        with self.assertRaisesRegex(Replan, "实心顶板下无已验证脱险路径"):
            drive(skill, ex, state)
        world.st.update(submerged=False, oxygen=20)
        world.blocks[(0, 43, 0)] = "air"
        state.set_status(world.status())

        # Keep the same wetted stance and simulate four failed shore attempts.
        # The open-water budget would wait 60 s after the third, then 180 s.
        skill = self.surface(planner, state)
        for _ in range(4):
            started = self.now
            skill.mark_failed(cooldown_s=12)
            for elapsed in range(1, 31):
                self.now = started + elapsed
                next_decision = planner.select(state, [])
                if next_decision.skill is not None:
                    skill = next_decision.skill
                    self.assertEqual(skill.name, "emergency_escape")
                    break
            else:
                self.fail("井下已换气，但 30 秒内没有重新派发脱险")
