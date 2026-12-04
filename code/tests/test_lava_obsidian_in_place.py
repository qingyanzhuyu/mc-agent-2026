"""C-1077: stationary lava work, recorded mine travel and Nether dispatch."""
import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.skills.iron_lava import FillLavaBucket, try_fill_mine_lava
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.nether import MineObsidian
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_nether import NetherWorld, _craft_igniter, _departure_supplies, _dig, _equip, _gravel_drop, _move


class LavaObsidianInPlaceTests(unittest.TestCase):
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

    def cast_world(self, x, items, *, scanned=True, gravel=None):
        lava = (x, -51, 0)
        world = NetherWorld(items={"diamond_pickaxe": 1, **items}, observed=(lava,) if scanned else ())
        world.st.update(pos=[0.5, -50, 0.5], on_ground=True, is_day=True, time_of_day=6000)
        world.blocks = {(k, -51, 0): "stone" for k in range(-1, x + 3)}
        world.blocks.update({(0, -48, 0): "stone", (x, -52, 0): "stone", lava: "lava"})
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

        world.queue("interact", pour, recover)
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
        ex, state = world.session()
        drive(MineObsidian(), ex, state)
        self.assertEqual(ex.acts[:2], ["dig", "craft"])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual((state.count("flint_and_steel"), state.count("obsidian")), (1, 1))
        world.assert_exhausted()

    def test_portal_goal_dispatches_build_after_stocking_frame_and_igniter(self):
        world = NetherWorld(items=_departure_supplies())
        _, state = world.session()
        planner = RulePlanner(ledger=tuple(GOAL_MAP[gid] for gid in ("enter_the_nether", "form_obsidian", "smelt_iron")))
        skill, why = planner.for_objective("enter_the_nether").expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.name, "build_and_enter_portal")
