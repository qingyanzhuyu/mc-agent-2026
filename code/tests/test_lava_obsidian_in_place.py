"""C-1077: stationary lava work, recorded mine travel and Nether dispatch."""
import time
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, GOAL_MAP, LoopConfig, MainLoop
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.iron_lava import FillLavaBucket, try_fill_mine_lava
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.nether import MineObsidian
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.world_memo import memo_for
from test_diamond_push import IRON_TOOLS, SMELTED, state_with
from test_nether import NetherWorld, _craft_igniter, _departure_supplies, _dig, _equip, _gravel_drop, _move


class LavaObsidianInPlaceTests(unittest.TestCase):
    @staticmethod
    def control_steps():
        def control_step(ex, state, pos, **_):
            here = block_cell(state.pos)
            step = block_cell(pos)
            assert abs(step[0] - here[0]) + abs(step[2] - here[2]) == 1
            assert abs(step[1] - here[1]) <= 1
            yield {"op": "move_to", "result": ex.move_to(pos=pos, rng=0)}

        return (
            patch("mcagent.skills.lava_mine_route.nav_control.available", return_value=True),
            patch("mcagent.skills.lava_mine_route.nav_control.control_step_to", control_step),
        )

    def bucket_world(self):
        source, flow = (3, -50, 0), (1, -50, 0)
        world = NetherWorld(items={"bucket": 1, "cobblestone": 2}, observed=(source, flow))
        world.st.update(pos=[0.5, -50, 0.5], on_ground=True, is_day=True, time_of_day=6000)
        # No retreat and only one solid layer beneath our feet.
        world.blocks = {(0, -49, 0): "air", (0, -51, 0): "stone", (1, -51, 0): "stone",
                        (-1, -50, 0): "stone", source: "lava", flow: "lava"}
        world.properties.update({source: {"level": 0}, flow: {"level": 2}})

        def plug(w, *, item, pos, **_):
            self.assertEqual((item, tuple(pos)), ("cobblestone", flow))
            w.items[item] -= 1
            w.blocks[flow] = item
            del w.properties[flow]
            return {"placed": item}

        def scoop(w, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (source, "bucket"))
            self.assertEqual(w.blocks[flow], "cobblestone")
            w.items.update(bucket=0, lava_bucket=1)
            del w.blocks[source]
            return {"changed": True}

        world.queue("place", plug)
        world.queue("interact", scoop)
        world.queue("advancements", {"ready": True, "advancements": []})
        return world

    def test_bucket_dams_the_flow_before_scooping_without_retreat(self):
        for scheduled in (False, True):
            with self.subTest(scheduled=scheduled):
                world = self.bucket_world()
                ex, state = world.session()
                if scheduled:
                    drive(FillLavaBucket(), ex, state)
                else:
                    drive(try_fill_mine_lava(ex, state, state.st), ex)
                self.assertEqual(ex.acts, ["place", "interact"])
                self.assertEqual(state.count("lava_bucket"), 1)
                self.assertEqual(world.st["pos"], [0.5, -50, 0.5])
                world.assert_exhausted()

    def cast_world(self, x, items, *, scanned=True, gravel=None, y=-50, before_pour=()):
        lava = (x, y - 1, 0)
        world = NetherWorld(items={"diamond_pickaxe": 1, **items}, observed=(lava,) if scanned else ())
        world.st.update(pos=[0.5, y, 0.5], on_ground=True, is_day=True, time_of_day=6000)
        world.blocks = {(k, y - 1, 0): "stone" for k in range(-1, x + 3)}
        world.blocks.update({(0, y + 2, 0): "stone", (x, y - 2, 0): "stone", lava: "lava"})
        water = None
        world.properties[lava] = {"level": 0}

        def pour(w, *, pos, item, **_):
            nonlocal water
            water = tuple(pos)
            self.assertEqual(item, "water_bucket")
            self.assertEqual(abs(water[0] - x) + abs(water[2]), 1)
            self.assertEqual(w.blocks[(water[0], water[1] - 1, water[2])], "stone")
            self.assertEqual(w.items.get("bucket", 0) + w.items.get("lava_bucket", 0), 1)
            w.items.update(bucket=w.items.get("bucket", 0) + 1, water_bucket=0)
            w.blocks.update({water: "water", lava: "obsidian"})
            w.properties[water] = {"level": 0}
            return {"target": pos, "changed": True}

        def recover(w, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (water, "bucket"))
            del w.blocks[water]
            w.items.update(bucket=w.items["bucket"] - 1, water_bucket=1)
            return {"target": pos, "changed": True}

        world.queue("interact", *before_pour, pour, recover)
        world.queue("equip", _equip)
        if gravel is not None:
            world.blocks[gravel] = "gravel"
            world.blocks[(gravel[0], gravel[1] - 1, gravel[2])] = "stone"
            world.observed += (gravel,)
            world.queue("dig", _gravel_drop("flint", expected_pos=gravel))
            world.queue("craft", _craft_igniter)
        world.queue("dig", _dig)
        return world

    def test_distant_remembered_source_is_worked_via_recorded_mine(self):
        world = self.cast_world(80, {"bucket": 1, "water_bucket": 1}, scanned=False)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft((-1, -49, 0), lowest_pos=(0, -50, 0),
                            route=[(-1, -49, 0), (0, -50, 0)])
        record_mine_trail(state, [(x, -50, 0) for x in range(78)], scope=state.world_scope(),
                          extend=True, allow_level=True)
        memo.record_seen("lava_source", "lava", (80, -51, 0))
        world.queue("move_to", *([_move] * 77))

        def control_step(executor, _state, pos, **_):
            before = tuple(map(int, executor.state.pos))
            self.assertEqual(abs(before[0] - int(pos[0])), 1)
            yield {"op": "move_to", "result": executor.move_to(pos=pos, rng=0)}

        with (patch("mcagent.skills.lava_mine_route.nav_control.available", return_value=True),
              patch("mcagent.skills.lava_mine_route.nav_control.control_step_to", control_step)):
            drive(MineObsidian(), ex, state)
        self.assertIn("move_to", ex.acts)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertGreaterEqual(world.st["pos"][0], 76)
        world.assert_exhausted()

    def test_cast_leaves_mine_for_surface_water_then_returns_to_the_source(self):
        shaft = [(x, 50 - x, 0) for x in range(4)]
        bottom, entry = shaft[-1], shaft[0]
        bank, spring, lava = (0, 50, -43), (0, 50, -45), (5, 46, 0)

        def scoop(w, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (spring, "bucket"))
            self.assertEqual(w.st["pos"][1], entry[1])
            w.items.update(bucket=1, water_bucket=1)
            return {"changed": True}

        world = self.cast_world(5, {"bucket": 2}, y=bottom[1], before_pour=(scoop,))
        world.observed += (spring,)
        world.blocks.update({(x, y - 1, z): "stone" for x, y, z in shaft})
        world.blocks[(bank[0], bank[1] - 1, bank[2])] = "stone"
        world.blocks[spring] = "water"
        world.properties[spring] = {"level": 0}
        world.st["pos"] = [bottom[0] + .5, bottom[1], .5]

        def to_water(ex, state, status, cell, *, label, surface, **_):
            self.assertEqual((block_cell(status["pos"]), cell, label, surface),
                             (entry, spring, "water_source", True))
            yield {"op": "move_to", "result": ex.move_to(pos=(.5, 50, -42.5), rng=0)}

        def to_shaft(ex, state, status, cell, *, label, surface, follow_surface_grade, **_):
            self.assertEqual((block_cell(status["pos"]), cell, label, surface, follow_surface_grade),
                             (bank, entry, "primary_mine_shaft", True, True))
            yield {"op": "move_to", "result": ex.move_to(pos=(.5, 50, .5), rng=0)}

        world.queue("move_to", *([_move] * 8))
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(entry, lowest_pos=bottom, route=shaft)
        memo.record_seen("water", "water", spring)
        memo.record_seen("lava_source", "lava", lava)
        available, control = self.control_steps()
        with (available, control, patch("mcagent.skills.nether_mining.walk_to_landmark_anchor", to_water),
              patch("mcagent.skills.lava_mine_route.walk_to_landmark_anchor", to_shaft)):
            drive(MineObsidian(), ex, state)
        self.assertEqual(state.count("obsidian"), 1)
        self.assertEqual(state.count("water_bucket"), 1)
        world.assert_exhausted()

    def test_fill_rejoins_a_sixteen_step_branch_before_cutting_toward_lava(self):
        source = (-5, -50, 0)
        world = NetherWorld(items={"bucket": 1, "iron_pickaxe": 1}, observed=(source,))
        world.st.update(pos=[.5, -50, 16.5], on_ground=True, is_day=True, time_of_day=6000)
        world.blocks = {(0, -51, z): "stone" for z in range(17)}
        world.blocks.update({(x, -51, 0): "stone" for x in range(-5, 1)})
        world.blocks.update({source: "lava", (-2, -50, 0): "stone",
                             (-2, -49, 0): "stone", (0, -48, 16): "stone"})
        world.properties[source] = {"level": 0}

        def cut(w, *, pos, **kwargs):
            self.assertIn(tuple(pos), ((-2, -49, 0), (-2, -50, 0)))
            return _dig(w, pos=pos, **kwargs)

        def scoop(w, *, pos, item, **_):
            self.assertEqual((tuple(pos), item), (source, "bucket"))
            w.items.update(bucket=0, lava_bucket=1)
            del w.blocks[source]
            return {"changed": True}

        ex, state = world.session()
        memo = memo_for(state)
        shaft = [(x, -50, 0) for x in (0, -1)]
        memo.set_mine_shaft(shaft[0], lowest_pos=shaft[-1], route=shaft)
        memo.record_seen("lava_source", "lava", source)
        world.queue("move_to", *([_move] * 19))
        world.queue("dig", cut, cut)
        world.queue("interact", scoop)
        world.queue("advancements", {"ready": True, "advancements": []})
        available, control = self.control_steps()
        with available, control:
            drive(FillLavaBucket(), ex, state)
        self.assertEqual(ex.acts[:17], ["move_to"] * 17)
        self.assertEqual(ex.acts.count("dig"), 2)
        self.assertEqual(state.count("lava_bucket"), 1)
        world.assert_exhausted()

    def test_fill_uses_dry_recorded_route_with_neutral_enderman_but_not_real_threat(self):
        route = [(x, 49, 0) for x in range(3)]
        source = (5, 49, 0)
        enderman = {"id": 31, "name": "minecraft:enderman", "dist": 7.8}
        for threat in ("neutral", "attacking", "creeper_behind_enderman"):
            with self.subTest(threat=threat):
                world = NetherWorld(items={"bucket": 1})
                world.st.update(pos=[.5, 49, .5], on_ground=True, is_day=True,
                                time_of_day=6000, nearest_hostile=enderman)
                world.blocks = {(x, 48, 0): "stone" for x in range(6)}
                world.blocks[source] = "lava"
                world.properties[source] = {"level": 0}
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_seen("lava_source", "lava", source)
                memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
                if threat == "attacking":
                    state.drain(world)  # Prime the event cursor before the live hit.
                    world.queue("events", {"last_seq": 1, "events": [
                        {"seq": 1, "type": "hurt", "source": "mob_attack", "health": 18, "damage": 2,
                         "source_entity": {"id": 31, "name": "enderman"}},
                    ]})
                    state.drain(world)
                    world.st["health"] = 18
                    state.set_status(world.st)
                elif threat == "creeper_behind_enderman":
                    state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos,
                                                    14, ("hostile",), [
                        {"id": 32, "name": "creeper", "type": "hostile", "pos": [8.4, 49, .5]},
                    ])

                def scoop(w, *, pos, item, **_):
                    self.assertEqual((tuple(pos), item), (source, "bucket"))
                    self.assertEqual(block_cell(w.st["pos"]), route[-1])
                    w.items.update(bucket=0, lava_bucket=1)
                    del w.blocks[source]
                    return {"changed": True}

                available, control = self.control_steps()
                with available, control:
                    if threat == "neutral":
                        world.queue("move_to", _move, _move)
                        world.queue("interact", scoop)
                        world.queue("advancements", {"ready": True, "advancements": []})
                        drive(FillLavaBucket(), ex, state)
                        self.assertEqual(state.count("lava_bucket"), 1)
                    else:
                        with self.assertRaisesRegex(Replan, "复走矿道未确认安全干燥落脚"):
                            drive(FillLavaBucket(), ex, state)
                        self.assertEqual(ex.acts, [])
                world.assert_exhausted()

    def test_cast_recovers_water_before_digging(self):
        for spare in ("bucket", "lava_bucket"):
            with self.subTest(spare=spare):
                world = self.cast_world(2, {spare: 1, "water_bucket": 1})
                ex, state = world.session()
                drive(MineObsidian(), ex, state)
                self.assertEqual(ex.acts, ["interact", "interact", "equip", "dig"])
                self.assertEqual((state.count(spare), state.count("water_bucket"), state.count("obsidian")), (1, 1, 1))
                world.assert_exhausted()

    def test_crafts_second_bucket_before_the_pour(self):
        world = self.cast_world(2, {"water_bucket": 1, "iron_ingot": 3})
        table = (0, -50, -1)
        world.blocks[table] = "crafting_table"
        world.observed += (table,)

        def craft(w, *, item, count, **_):
            self.assertEqual((item, count), ("bucket", 1))
            w.items.update(bucket=1, iron_ingot=0)
            return {"crafted": item, "gained": count}

        world.queue("craft", craft)
        ex, state = world.session()
        drive(MineObsidian(), ex, state)
        self.assertEqual(ex.acts, ["craft", "interact", "interact", "equip", "dig"])
        self.assertEqual(state.count("obsidian"), 1)
        world.assert_exhausted()

    def test_cast_trip_collects_flint_and_crafts_ignition_without_a_detour(self):
        world = self.cast_world(2, {"bucket": 1, "water_bucket": 1, "iron_ingot": 1}, gravel=(0, -50, 1))
        world.queue("get_entities", {"entities": []})  # No falling block in the cut column.
        ex, state = world.session()
        drive(MineObsidian(), ex, state)
        self.assertEqual(ex.acts[:2], ["dig", "craft"])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual((state.count("flint_and_steel"), state.count("obsidian")), (1, 1))
        world.assert_exhausted()

    def test_portal_cooldown_at_tier_two_threshold_keeps_the_mine(self):
        world = NetherWorld(items={"diamond_pickaxe": 1, "cooked_beef": 4})
        world.st.update(pos=[0.5, -23, 0.5], on_ground=True)
        ex, state = world.session()
        remember_underground(state)
        memo_for(state).record_seen("obsidian", "obsidian", (43, -24, 0))
        planner = CampaignPlanner(strategy="rule")
        waits = []
        loop = MainLoop(world, state, ex, planner, config=LoopConfig(enable_monitor=False, idle_sleep_s=30),
                        sleep=waits.append, log=lambda *_: None)
        loop._failure_tier = loop._idle_spin_count = 1
        loop._idle_spin_pos = tuple(world.st["pos"])
        stalled = PlanDecision(None, "idle", "黑曜石冷却", blocked_goal_id="form_obsidian",
                               cooldown_blocked=True, idle_wake_on="cooldown")
        stop = PlanDecision(None, "idle", "测试结束", stop_episode=True)
        key = MineObsidian().cooldown_key(state)
        with (patch.dict(_COOLDOWN, {key: time.time() + 2}, clear=True),
              patch.object(world, "wait_ready", side_effect=world.status, create=True),
              patch.object(planner, "select", side_effect=(stalled, stop)),
              patch.object(planner, "make_relocate_skill", side_effect=AssertionError("不应外迁"))):
            self.assertEqual(loop.run().stop_reason, "goal_stopped_out")
        self.assertTrue(waits and 0 < sum(waits) <= 2, waits)
        self.assertNotIn("relocate", loop.failure_escalations)

    def test_portal_goal_dispatches_build_after_stocking_frame_and_igniter(self):
        world = NetherWorld(items=_departure_supplies())
        _, state = world.session()
        planner = RulePlanner(ledger=tuple(GOAL_MAP[gid] for gid in ("enter_the_nether", "form_obsidian", "smelt_iron")))
        skill, why = planner.for_objective("enter_the_nether").expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.name, "build_and_enter_portal")

    def test_short_water_prep_cooldown_does_not_fall_back_to_diamond_armor(self):
        armor = "full_diamond_armor"
        ledger = tuple(GOAL_MAP[gid] for gid in (armor, "form_obsidian", "enter_the_nether",
                                                 "prep_diamond_pickaxe", "shiny_gear"))
        completed = {SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond", "minecraft:story/shiny_gear"}
        state = state_with(("diamond_pickaxe", 250), armor={"feet": "diamond_boots"}, diamond=8,
                           crafting_table=1, bucket=2, flint_and_steel=1)
        memo_for(state).record_seen("water", "water", (15, 64, 0))
        planner = CampaignPlanner(strategy="rule", ledger=ledger)
        planner.rules.completed_advancements.update(completed)
        water_key = MineObsidian(fill_bucket=True).cooldown_key(state)
        for remaining in (30, 120, 0):
            with self.subTest(remaining=remaining), patch.dict(_COOLDOWN, {water_key: time.time() + remaining},
                                                               clear=True):
                menu, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
                self.assertNotIn(armor, {c.goal_id for c in menu})
                skill, _ = planner.rules.expand_objective_skill(state)
                if remaining == 30:
                    self.assertIsNone(skill)
                    self.assertEqual(planner.rules._last_expand_cooldown[0], "form_obsidian")
                    decision = planner.select(state, [])
                    self.assertNotEqual(decision.goal_work_for, armor)
                    self.assertTrue(decision.skill is None or decision.skill.name != "craft_diamond_gear")
                elif not remaining:
                    self.assertEqual(skill.name, "mine_obsidian")
                    self.assertTrue(skill.args["fill_bucket"])

        running = CampaignPlanner(strategy="rule", ledger=ledger)
        running.rules.completed_advancements.update(completed)
        with patch.dict(_COOLDOWN, clear=True):
            before = running.select(state, [])
            self.assertTrue(before.skill.args["fill_bucket"])
            _COOLDOWN[water_key] = time.time() + 30
            wait = running.select(state, [])
            self.assertIs(wait.objective, before.objective)
            self.assertTrue(wait.objective_deferred)
            self.assertTrue(wait.filler)
            self.assertNotEqual(wait.skill.name, "craft_diamond_gear")
            self.assertGreater(wait.cooldown_remaining_s, 0)
            del _COOLDOWN[water_key]
            resumed = running.select(state, [])
            self.assertIs(resumed.objective, before.objective)
            self.assertTrue(resumed.skill.args["fill_bucket"])
