"""Night-respawn policy and the two-block vertical shelter, offline."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base, make, night_shelter as shelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from tests.test_night_shelter_and_speed import _ShelterGridWorld

CAP, HEAD = (0, 64, 0), (0, 65, 0)
D1, D2, FLOOR = (0, 63, 0), (0, 62, 0), (0, 61, 0)
ANCHOR = (1, 64, 0)
SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def shaft(soil=("grass_block", "coarse_dirt"), *, support=False):
    blocks = {(x, y, z): "stone" for x, z in SIDES for y in (62, 63)}
    blocks.update({D1: soil[0], D2: soil[1], FLOOR: "stone"})
    if support:
        blocks[ANCHOR] = "stone"
    return blocks


class RespawnWorld(_ShelterGridWorld):
    def __init__(self, *, blocks, items=None):
        super().__init__(blocks=blocks, items=items, tod_seq=[18000])
        self.missing_drop = None
        self.dawn_on_seal = None

    def dig(self, pos, collect=True, *, stop_on=None):
        result = GridWorld.dig(self, pos, collect=False, stop_on=stop_on)
        x, y, z = map(math.floor, self.st["pos"])
        if tuple(pos) == (x, y - 1, z):
            self.st["pos"][1] -= 1
        drop = {"grass_block": "dirt", "dirt": "dirt", "coarse_dirt": "coarse_dirt"}.get(result["dug"])
        if collect and drop and tuple(pos) != self.missing_drop:
            self.items[drop] = self.items.get(drop, 0) + 1
        return result

    def place(self, item, pos=None, *, stop_on=None):
        x, y, z = pos
        neighbors = ((x, y - 1, z), (x, y + 1, z), *((x + dx, y, z + dz) for dx, dz in SIDES))
        if not any(self.blocks.get(c) in {"stone", "dirt", "coarse_dirt", "grass_block", "cobblestone"}
                   for c in neighbors):
            raise AssertionError(f"placement lacks attachment at {pos}")
        if tuple(pos) == tuple(map(math.floor, self.st["pos"])):
            if not self.st.get("jumping"):
                raise AssertionError(f"placement overlaps player at {pos}")
            self.st["pos"][1] = y + 1.0
        result = super().place(item, pos, stop_on=stop_on)
        if tuple(pos) == self.dawn_on_seal:
            self.set_dawn(24000)
        return result

    def get_block(self, pos, *, use_cache=True):
        block = super().get_block(pos, use_cache=use_cache)
        if block["name"] == "water":
            block["properties"] = {"level": "0"}
        return block

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        water = self.blocks.get(tuple(map(math.floor, result["pos"]))) == "water"
        self.st.update(in_water=water, on_ground=not water, oxygen=20)
        return result


def edits(world):
    return [(op, tuple(args["pos"])) for op, args in world.calls if op in ("dig", "place")]


class NightRespawnBuryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def death(self, world, state):
        world.st["last_death"] = {"t": 1800000000000}
        state.set_status(world.status())

    def plan(self, blocks, stock=None):
        world = RespawnWorld(blocks=blocks)
        cells = [(0, y, 0) for y in range(61, 67)]
        cells.extend((x, y, z) for x, z in SIDES for y in range(62, 66))
        return shelter._plan_emergency_barehand_bury(world.get_blocks_batch(cells), *CAP, stock=stock)

    def test_zero_deaths_reject_explicit_emergency_at_start_and_run(self):
        world = RespawnWorld(blocks=shaft())
        ex, state = world.session()
        skill = shelter.NightShelter(emergency_bury=True)
        self.assertFalse(skill.can_start(state))
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertFalse(ex.acts)

    def test_day_death_does_not_arm_dusk_and_new_day_resets_night_death(self):
        world = RespawnWorld(blocks=shaft())
        world.set_dawn(6000)
        _, state = world.session()
        self.death(world, state)
        world.set_dawn(12650)
        state.set_status({**world.status(), "is_day": True})
        self.assertFalse(shelter.night_respawn_eligible(state))
        world.st["last_death"] = {"t": 1800000020000}
        state.set_status({**world.status(), "is_day": True})
        self.assertTrue(shelter.night_respawn_eligible(state))
        state.set_status({**world.status(), "armor_points": 2})
        self.assertFalse(shelter.night_respawn_eligible(state))
        state.set_status(world.status())
        world.items["stone_pickaxe"] = 1
        state.set_inventory(world.inventory())
        self.assertFalse(shelter.night_respawn_eligible(state))
        world.items.clear()
        state.set_inventory(world.inventory())
        world.set_dawn(6000)
        state.set_status(world.status())
        world.set_dawn(18000)
        state.set_status(world.status())
        self.assertFalse(shelter.night_respawn_eligible(state))

    def test_preflight_requires_real_floor_four_walls_and_dry_open_shaft(self):
        for cell, name in ((FLOOR, "air"), (FLOOR, "water"), (FLOOR, "lava"), (FLOOR, "torch"),
                           ((1, 62, 0), "lava"), ((1, 63, 0), "air"), (HEAD, "sand"),
                           ((-1, 64, 0), "water"), ((-1, 65, 0), "gravel")):
            with self.subTest(cell=cell, name=name):
                self.assertIsNone(self.plan({**shaft(), cell: name}))

    def test_local_cover_patches_open_wall_before_excavating(self):
        wall = (1, 63, 0)
        world = RespawnWorld(blocks={**shaft(), wall: "air"}, items={"dirt": 5})
        ex, state = world.session()

        drive(shelter.NightShelter.for_local_cover(), ex, state)

        self.assertEqual(edits(world)[:2], [("place", wall), ("dig", D1)])
        self.assertEqual(world.blocks[wall], "dirt")
        self.assertTrue(state.is_in_sealed_shelter())

    def test_patches_occluded_lower_wall_from_dry_step_with_return_route(self):
        wall = (1, 62, 0)
        world = RespawnWorld(
            blocks={**shaft(), wall: "air", (0, 62, 2): "stone", (1, 61, 2): "stone"},
            items={"dirt": 5},
        )
        ex, state = world.session()

        drive(shelter.NightShelter.for_local_cover(), ex, state)

        self.assertEqual(edits(world)[:2], [("place", wall), ("dig", D1)])
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"],
                         [(1.5, 62, 2.5), (0.5, 64, 0.5)])
        self.assertTrue(state.is_in_sealed_shelter())

    def test_builds_cap_attachment_before_excavating_if_mouth_is_all_grass(self):
        world = RespawnWorld(
            blocks={**shaft(), **{(x, 64, z): "short_grass" for x, z in SIDES}},
            items={"dirt": 5},
        )
        ex, state = world.session()

        drive(shelter.NightShelter.for_local_cover(), ex, state)

        self.assertEqual(edits(world)[:3], [("dig", ANCHOR), ("place", ANCHOR), ("dig", D1)])
        self.assertTrue(state.is_in_sealed_shelter())

    def test_soft_soil_and_grass_block_walls_need_no_patching(self):
        wall = (1, 63, 0)
        for soil in ("grass_block", "dirt", "sand"):
            with self.subTest(soil=soil):
                world = RespawnWorld(blocks={**shaft((soil, "dirt")), wall: "grass_block"},
                                     items={"dirt": 5})
                ex, state = world.session()
                drive(shelter.NightShelter.for_local_cover(), ex, state)
                self.assertEqual(edits(world)[0], ("dig", D1))
                self.assertNotIn(("place", wall), edits(world))
                self.assertTrue(state.is_in_sealed_shelter())

    def test_fluid_wall_vetoes_even_another_repairable_gap(self):
        for fluid in ("water", "lava"):
            with self.subTest(fluid=fluid):
                world = RespawnWorld(blocks={**shaft(), (1, 63, 0): "air", (-1, 62, 0): fluid},
                                     items={"dirt": 57})
                ex, state = world.session()
                with self.assertRaisesRegex(EnvBlocked, "速埋开挖前"):
                    drive(shelter.NightShelter.for_local_cover(), ex, state)
                self.assertEqual(edits(world), [])

    def test_second_failure_switches_to_best_shaft_three_blocks_away(self):
        weak = {(x - 3, y, z): name for (x, y, z), name in shaft(support=True).items()}
        weak[(-2, 63, 0)] = "air"
        solid = {(x + 3, y, z): name for (x, y, z), name in shaft(support=True).items()}
        world = RespawnWorld(blocks={**shaft(), **weak, **solid, (1, 63, 0): "water"},
                             items={"dirt": 8})
        ex, state = world.session()

        with self.assertRaisesRegex(EnvBlocked, "速埋开挖前"):
            drive(shelter.NightShelter.for_local_cover(), ex, state)
        self.assertFalse(ex.acts)
        drive(shelter.NightShelter.for_local_cover(), ex, state)

        self.assertEqual(edits(world)[0], ("dig", (3, 63, 0)))
        self.assertEqual(state.get_sealed_shelter()["cap"], (3, 64, 0))
        self.assertEqual(world.blocks[D1], "grass_block")

    def test_exclusion_survives_repaired_terrain_but_not_dawn(self):
        remote = {(x + 3, y, z): name for (x, y, z), name in shaft(support=True).items()}
        world = RespawnWorld(blocks={**shaft(support=True), **remote, (-1, 63, 0): "water"},
                             items={"dirt": 8})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(shelter.NightShelter.for_local_cover(), ex, state)
        drive(shelter.NightShelter.for_local_cover(), ex, state)
        # Simulate the pit being dismantled and a later visit to the original site.
        state.set_sealed_shelter(None)
        world.blocks.update(shaft(support=True))
        world.blocks.update(remote)
        world.blocks.pop((3, 64, 0), None)
        world.st["pos"] = [0.5, 64, 0.5]
        drive(shelter.NightShelter.for_local_cover(), ex, state)
        self.assertEqual(state.get_sealed_shelter()["cap"], (3, 64, 0))
        state.set_sealed_shelter(None)
        world.st["pos"] = [0.5, 64, 0.5]
        world.set_dawn(6000)
        state.set_status(world.status())
        world.set_dawn(18000)
        drive(shelter.NightShelter.for_local_cover(), ex, state)
        self.assertEqual(state.get_sealed_shelter()["cap"], CAP)

    def test_three_exhausted_sites_use_box_without_retrying_a_shaft(self):
        blocks = {(x, 63, z): "stone" for x in range(-2, 15) for z in range(-2, 3)}
        world = RespawnWorld(blocks=blocks, items={"dirt": 4})
        ex, state = world.session()
        for x in (0, 4, 8):
            world.st["pos"] = [x + 0.5, 64, 0.5]
            with self.assertRaisesRegex(EnvBlocked, "速埋开挖前"):
                drive(shelter.NightShelter.for_local_cover(), ex, state)
            # Four blocks cannot build a freestanding box.
            with self.assertRaises(Replan) as blocked:
                drive(shelter.NightShelter.for_local_cover(), ex, state)
            self.assertNotIn("速埋开挖前", str(blocked.exception))

        world.blocks.update({(x + 12, y, z): name for (x, y, z), name in shaft().items()})
        world.st["pos"] = [12.5, 64, 0.5]
        world.items["dirt"] = 24
        drive(shelter.NightShelter.for_local_cover(), ex, state)

        self.assertNotIn(("dig", (12, 63, 0)), edits(world))
        self.assertEqual(state.get_sealed_shelter()["kind"], "surface_box")

    def test_covered_sand_floor_is_bearing_under_the_lenient_precheck(self):
        # C-1554: a gravity floor counts as bearing while a solid block still covers it.
        self.assertIsNotNone(self.plan({**shaft(), FLOOR: "sand"}))

    def test_preflight_budgets_early_anchor_and_two_exit_blocks(self):
        self.assertIsNone(self.plan(shaft(("clay", "dirt"))))
        self.assertIsNone(self.plan(shaft(("clay", "clay"), support=True), {"cobblestone": 2}))
        self.assertIsNone(self.plan(shaft(("clay", "clay"), support=True), {"sand": 2, "dirt": 1}))
        self.assertIsNotNone(self.plan(shaft(("clay", "clay"), support=True), {"dirt": 1, "cobblestone": 1}))
        self.assertIsNotNone(self.plan(shaft(("clay", "clay")), {"cobblestone": 2, "dirt": 1}))

    def test_enters_and_pillars_out_at_dawn_only_reclaiming_anchor_if_needed(self):
        for natural, items, reclaim in [(True, {}, False), (False, {"cobblestone": 1}, False), (False, {}, True)]:
            with self.subTest(natural=natural, items=items):
                world = RespawnWorld(blocks=shaft(support=natural), items=items)
                world.dawn_on_seal = CAP
                ex, state = world.session()
                self.death(world, state)
                skill = RulePlanner().choose(state).skill
                self.assertIsInstance(skill, shelter.NightShelter)
                self.assertTrue(skill.args["emergency_bury"])
                drive(skill, ex, state)
                anchor = [] if natural else [("place", ANCHOR)]
                recovery = [("dig", ANCHOR)] if reclaim else []
                self.assertEqual(edits(world), [("dig", D1), *anchor, ("dig", D2), ("place", CAP),
                                                ("dig", CAP), *recovery, ("place", D2), ("place", D1)])
                self.assertEqual(tuple(state.pos), (0.5, 64.0, 0.5))
                self.assertIsNone(state.get_sealed_shelter())
                self.assertFalse(world.st.get("jumping"))

    def test_dawn_exit_uses_surface_cover_not_distance_from_pit(self):
        world = RespawnWorld(blocks={**shaft(support=True), (0, 64, 2): "grass_block"})
        ex, state = world.session()
        self.death(world, state)
        drive(shelter.NightShelter(emergency_bury=True, max_wait_s=0), ex, state)
        world.set_dawn(24000, ("zombie", 6))
        mob = world.hostiles[0]
        mob["pos"] = (0.5, 60, 6.5)
        mob["dist"] = math.dist(state.pos, mob["pos"])
        world.st["nearest_hostile"]["dist"] = mob["dist"]
        state.set_status(world.status())

        leave = RulePlanner().choose(state).skill
        before = len(edits(world))
        drive(leave, ex, state, max_steps=6)

        self.assertEqual(edits(world)[before:], [("dig", CAP), ("place", D2), ("place", D1)])
        self.assertEqual(tuple(state.pos), (0.5, 64.0, 0.5))
        self.assertIsNone(state.get_sealed_shelter())

    def test_dawn_keeps_cap_for_visible_mob_then_exits_on_clear(self):
        for scenario, cover in (("same_level", {}), ("one_ray", {(0, 61, 4): "stone"}),
                                ("second_mob", {(0, 64, 2): "grass_block"})):
            with self.subTest(scenario=scenario):
                world = RespawnWorld(blocks={**shaft(support=True), **cover})
                ex, state = world.session()
                self.death(world, state)
                drive(shelter.NightShelter(emergency_bury=True, max_wait_s=0), ex, state)
                mobs = [("zombie", 6)]
                if scenario == "second_mob":
                    mobs.append(("skeleton", -9))
                world.set_dawn(24000, *mobs)
                if scenario != "same_level":
                    mob = world.hostiles[0]
                    mob["pos"] = (0.5, 60, 6.5)
                    mob["dist"] = math.dist(state.pos, mob["pos"])
                    world.st["nearest_hostile"]["dist"] = mob["dist"]
                state.set_status(world.status())

                start = now = shelter.time.monotonic()

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                before = len(edits(world))
                wait = shelter.NightShelter(max_wait_s=30, poll_interval_s=10)
                with patch.object(shelter.time, "monotonic", side_effect=lambda: now), \
                        patch.object(shelter.time, "sleep", side_effect=sleep):
                    steps = drive(wait, ex, state, max_steps=5)
                self.assertGreaterEqual(now, start + 30)
                self.assertEqual([step["op"] for step in steps], ["shelter_wait"] * 3)
                self.assertEqual(edits(world)[before:], [])
                self.assertEqual(world.blocks[CAP], "dirt")
                self.assertTrue(state.is_in_sealed_shelter())

                world.set_dawn(24000)
                state.set_status(world.status())
                drive(RulePlanner().choose(state).skill, ex, state)
                self.assertEqual(edits(world)[before:], [("dig", CAP), ("place", D2), ("place", D1)])
                self.assertIsNone(state.get_sealed_shelter())

    def test_mob_arriving_after_wait_vetoes_cap_removal(self):
        world = RespawnWorld(blocks=shaft(support=True))
        ex, state = world.session()
        self.death(world, state)
        drive(shelter.NightShelter(emergency_bury=True, max_wait_s=0), ex, state)
        world.set_dawn(24000)
        state.set_status(world.status())
        read_terrain = world.get_blocks_batch

        def approach_during_preflight(cells, **kwargs):
            world.set_dawn(24000, ("zombie", 4))
            return read_terrain(cells, **kwargs)

        before = len(edits(world))
        leave = RulePlanner().choose(state).skill
        with patch.object(world, "get_blocks_batch", side_effect=approach_during_preflight):
            drive(leave, ex, state)

        self.assertEqual(edits(world)[before:], [])
        self.assertEqual(leave.verify_done(state), "")
        self.assertTrue(state.is_in_sealed_shelter())

    def test_anchor_drop_missing_uses_one_pillar_and_steps_to_dry_surface(self):
        world = RespawnWorld(blocks={**shaft(("grass_block", "dirt")), (1, 66, 0): "stone"})
        world.missing_drop = ANCHOR
        world.dawn_on_seal = CAP
        ex, state = world.session()
        self.death(world, state)

        drive(shelter.NightShelter(emergency_bury=True), ex, state)

        self.assertEqual(edits(world), [("dig", D1), ("place", ANCHOR), ("dig", D2), ("place", CAP),
                                        ("dig", CAP), ("dig", ANCHOR), ("place", D2)])
        self.assertEqual(tuple(state.pos), (-0.5, 64.0, 0.5))
        self.assertIsNone(state.get_sealed_shelter())

    def test_short_exit_resumes_after_placing_its_only_block(self):
        world = RespawnWorld(blocks={**shaft(("grass_block", "dirt")), (1, 66, 0): "stone"})
        world.missing_drop = ANCHOR
        world.dawn_on_seal = CAP
        ex, state = world.session()
        self.death(world, state)
        leave = shelter.NightShelter(emergency_bury=True)
        self.addCleanup(leave.abort)
        for _ in range(10):
            self.assertFalse(leave.step(ex, state))
            if edits(world)[-1:] == [("place", D2)]:
                break
        self.assertEqual(edits(world)[-1], ("place", D2))
        leave.abort()

        drive(shelter.NightShelter(), ex, state)

        self.assertEqual(edits(world)[-2:], [("dig", ANCHOR), ("place", D2)])
        self.assertEqual(tuple(state.pos), (-0.5, 64.0, 0.5))
        self.assertIsNone(state.get_sealed_shelter())

    def test_short_stock_without_safe_side_preserves_cap_and_waits_for_stock(self):
        world = RespawnWorld(blocks={**shaft(("grass_block", "dirt")), **{(x, 66, z): "stone" for x, z in SIDES}})
        ex, state = world.session()
        self.death(world, state)
        enter = shelter.NightShelter(emergency_bury=True, max_wait_s=0)
        drive(enter, ex, state)
        del world.blocks[ANCHOR]
        world.set_dawn(24000)
        state.set_status(world.status())
        planner = RulePlanner()
        leave = planner.choose(state).skill
        before = len(edits(world))
        with self.assertRaises(EnvBlocked) as blocked:
            drive(leave, ex, state)
        planner.record_environment_block(leave, blocked.exception, state)

        self.assertEqual(edits(world)[before:], [])
        self.assertEqual(world.blocks[CAP], "dirt")
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertIsNone(planner.choose(state).skill)

        world.items["dirt"] = 1
        state.set_inventory(world.inventory())
        drive(planner.choose(state).skill, ex, state)
        self.assertEqual(edits(world)[before:], [("dig", CAP), ("place", D2), ("place", D1)])
        self.assertIsNone(state.get_sealed_shelter())

    def test_first_drop_missing_does_not_deepen_pit(self):
        world = RespawnWorld(blocks=shaft())
        world.missing_drop = D1
        ex, state = world.session()
        self.death(world, state)
        with self.assertRaises(Replan):
            drive(shelter.NightShelter(emergency_bury=True), ex, state)
        self.assertEqual(edits(world), [("dig", D1)])

    def test_scans_for_soft_soil_away_from_protected_spawn(self):
        remote = {(x + 5, y, z): name for (x, y, z), name in shaft().items()}
        world = RespawnWorld(blocks={**shaft(), **remote})
        world.dawn_on_seal = (5, 64, 0)
        ex, state = world.session()
        memo_for(state).set_spawn(CAP, dimension="overworld")
        self.death(world, state)
        drive(shelter.NightShelter(emergency_bury=True), ex, state)
        self.assertEqual(edits(world)[0], ("dig", (5, 63, 0)))
        self.assertEqual(world.blocks[D1], "grass_block")

    def test_deep_water_requires_two_source_layers_and_restores_jump(self):
        world = RespawnWorld(blocks={D1: "stone", (2, 64, 0): "water", (4, 64, 0): "water", (4, 63, 0): "water"})
        ex, state = world.session()
        self.death(world, state)
        skill = shelter.NightShelter(emergency_bury=True, poll_interval_s=0)
        self.addCleanup(skill.abort)
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(ex.acts, ["move_to"])
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["result"]["mode"], "water_refuge")
        self.assertEqual(tuple(state.pos), (4.5, 64.0, 0.5))
        skill.abort()
        self.assertFalse(world.st.get("jumping"))

    def test_exit_resumes_at_first_pillar_and_rechecks_headroom(self):
        world = RespawnWorld(blocks=shaft(support=True))
        ex, state = world.session()
        self.death(world, state)
        enter = shelter.NightShelter(emergency_bury=True, poll_interval_s=0)
        self.addCleanup(enter.abort)
        for _ in range(4):
            self.assertFalse(enter.step(ex, state))
        self.assertEqual(enter.last["op"], "shelter_wait")
        enter.abort()
        world.set_dawn(24000)
        state.set_status(world.status())
        leave = shelter.NightShelter()
        self.addCleanup(leave.abort)
        self.assertFalse(leave.step(ex, state))  # Remove the cap.
        self.assertFalse(leave.step(ex, state))  # Place the first fill.
        leave.abort()
        self.assertEqual(edits(world)[-1], ("place", D2))
        self.assertEqual(tuple(state.pos), (0.5, 63.0, 0.5))
        self.assertFalse(world.st.get("jumping"))
        before = len(edits(world))
        world.blocks[HEAD] = "sand"
        with self.assertRaises(Replan):
            drive(shelter.NightShelter(), ex, state)
        self.assertEqual(edits(world)[before:], [])
        world.blocks.pop(HEAD)
        drive(shelter.NightShelter(), ex, state)
        self.assertEqual(edits(world)[before:], [("place", D1)])
        self.assertIsNone(state.get_sealed_shelter())

    def test_bootstrap_death_is_not_proof_of_a_death_this_night(self):
        world = RespawnWorld(blocks=shaft())
        world.st["last_death"] = {"t": 1800000000000}
        with patch("mcagent.runtime.time.time", return_value=1800000001):
            _, state = world.session()
        self.assertEqual(state.deaths_in(), 1)
        self.assertFalse(shelter.night_respawn_eligible(state))

    def test_focus_forced_relocation_and_stale_llm_do_not_dispatch_exposed_work(self):
        for name in ("gather_wood", "scout_island", "mine_stone"):
            with self.subTest(name=name):
                world = RespawnWorld(blocks={D1: "stone"})
                ex, state = world.session()
                self.death(world, state)
                planner = CampaignPlanner(mode="focus", focus_skill=name)
                skill = planner.select(state, []).skill
                self.assertIsInstance(skill, shelter.NightShelter)
                self.assertTrue(skill.args["emergency_bury"])
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(skill, ex, state)
                planner.record_environment_block(skill, blocked.exception, state)
                self.assertIsNone(planner.select(state, []).skill)
                self.assertIsNone(planner.make_relocate_skill(state))
                stale = PlanDecision(make(name, {}), "llm", "pre-respawn result")
                self.assertIsNone(planner.rules._gate_surface_dispatch(state, stale).skill)
