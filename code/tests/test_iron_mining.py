import time
import unittest
from unittest.mock import patch

from mcagent.loop import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import LONG_TRIP_COUNT, SmeltIron
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from test_iron import IronWorld, view


class CriticalHealthIronTests(unittest.TestCase):
    def test_new_trip_is_blocked_at_the_surface_before_it_can_retreat_underground(self):
        world = IronWorld(blocks={(0, 61, 0): "stone"})
        world.st.update(pos=[0.5, 62, 0.5], health=6.0, armor_points=0)
        ex, state = world.session()
        skill = SmeltIron(count=LONG_TRIP_COUNT)
        skill._trip_deadline = time.monotonic() + 60

        self.assertIn("暂缓下矿寻铁", SmeltIron.blocked(state))
        self.assertFalse(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "暂缓下矿寻铁"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

        world.st["pos"][1] = 57
        state.set_status(world.status())
        self.assertIn("身处地下", skill._trip_work_block(state))
        world.st["pos"][1] = 62
        state.set_status(world.status())
        self.assertFalse(skill.can_start(state))

        world.st["health"] = 6.1
        state.set_status(world.status())
        self.assertTrue(skill.can_start(state))

    def test_nearby_exposed_iron_can_be_mined_and_smelted_without_descending(self):
        ore = (2, 64, 0)
        furnace = (1, 64, 1)
        world = IronWorld(blocks={ore: "iron_ore", furnace: "furnace"},
                          views=[view(), view(output=1), view()])
        world.st.update(health=6.0, armor_points=0)
        ex, state = world.session()
        memo_for(state).record_station("furnace", furnace, scope="camp")
        voxel_cache_for(state).ingest_find_blocks(world.find_blocks(types=["iron_ore"]), client=world)
        skill = SmeltIron(count=LONG_TRIP_COUNT)

        self.assertTrue(skill.can_start(state))
        with patch("mcagent.skills.iron.time.sleep"):
            drive(skill, ex, state)

        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [ore])
        self.assertNotIn("move_to", ex.acts)

    def test_missing_cached_surface_ore_does_not_fall_back_to_a_shaft(self):
        ore = (2, 64, 0)
        world = IronWorld(blocks={ore: "iron_ore"})
        world.st.update(health=6.0, armor_points=0)
        ex, state = world.session()
        voxel_cache_for(state).ingest_find_blocks(world.find_blocks(types=["iron_ore"]), client=world)
        skill = SmeltIron(count=LONG_TRIP_COUNT)
        del world.blocks[ore]

        self.assertTrue(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "暂缓下矿寻铁"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])


class SmeltIronFuelTests(unittest.TestCase):
    def test_local_furnace_smelts_two_iron_using_fallback_batches(self):
        for tool, sapling in (("wooden_axe", "oak_sapling"), ("wooden_shovel", "cherry_sapling"),
                              ("wooden_sword", "pale_oak_sapling"), ("wooden_axe", None)):
            with self.subTest(tool=tool, sapling=sapling):
                furnace = (1, 64, 1)
                items = {"raw_iron": 2, "stone_pickaxe": 1, tool: 1}
                if sapling:
                    items[sapling] = 2
                else:
                    items[tool] = 2  # Duplicate tools still require separate furnace batches.
                world = IronWorld(items=items, blocks={furnace: "furnace"},
                                  views=[view(), view(output=1), view(), view(output=1), view()])
                ex, state = world.session()
                memo_for(state).record_station("furnace", furnace, scope="camp")

                with patch("mcagent.skills.iron.time.sleep"):
                    drive(SmeltIron(count=2, async_lease=False), ex, state)

                self.assertEqual(state.count("iron_ingot"), 2)
                self.assertEqual([op for verb, args in world.calls if verb == "window_act"
                                  for op in args["ops"] if op.get("to") == "fuel"], [
                    {"op": "put", "item": tool, "count": 1, "to": "fuel"},
                    {"op": "put", "item": sapling or tool, "count": 2 if sapling else 1, "to": "fuel"},
                ])
                self.assertFalse({"move_to", "dig"} & set(ex.acts))

    def test_keeps_wooden_axe_when_conventional_fuel_exists_or_no_stone_pick(self):
        for stock, burned in (({"stone_pickaxe": 1, "coal": 1}, "coal"), ({}, "oak_sapling")):
            with self.subTest(burned=burned):
                furnace = (1, 64, 1)
                world = IronWorld(
                    items={"raw_iron": 1, "wooden_axe": 1, "oak_sapling": 2, **stock},
                    blocks={furnace: "furnace"}, views=[view(), view(output=1), view()],
                )
                ex, state = world.session()
                memo_for(state).record_station("furnace", furnace, scope="camp")
                with patch("mcagent.skills.iron.time.sleep"):
                    drive(SmeltIron(count=1), ex, state)
                self.assertEqual(state.count("iron_ingot"), 1)
                self.assertEqual(state.count("wooden_axe"), 1)
                self.assertEqual([op["item"] for verb, args in world.calls if verb == "window_act"
                                  for op in args["ops"] if op.get("to") == "fuel"], [burned])

    def test_fuel_shortfall_blocks_same_inventory_in_cover_and_on_surface(self):
        for covered in (False, True):
            with self.subTest(covered=covered):
                world = IronWorld(items={"raw_iron": 3, "stone_pickaxe": 1, "furnace": 1})
                if covered:
                    world.blocks.update({(0, 27, 0): "stone", (0, 30, 0): "stone"})
                    world.st.update(pos=[0.5, 28, 0.5], health=12, dimension="overworld",
                                    is_day=False, time_of_day=15000)
                ex, state = world.session()
                if covered:
                    record_mine_trail(state, [(0.5, 30, 2.5), (0.5, 29, 1.5), (0.5, 28, 0.5)],
                                      scope=state.world_scope())
                planner = RulePlanner(registry={SmeltIron.name: SmeltIron}, ledger=())
                skill = planner._try_make(SmeltIron.name, {}, state)
                self.assertIsInstance(skill, SmeltIron)
                skill.covered_mining = covered

                with self.assertRaises(EnvBlocked) as caught:
                    drive(skill, ex, state)

                error = caught.exception
                self.assertEqual(error.missing_predicate, "smelt_fuel")
                self.assertEqual(error.searched_volume, "背包燃料与近场煤/原木")
                self.assertEqual(error.wake_on, "inventory_changed")
                self.assertEqual(state.count("raw_iron"), 3)
                self.assertFalse(ex.acts)
                scans = [args["types"] for verb, args in world.calls if verb == "find_blocks"]
                self.assertEqual(any("oak_log" in (types or ()) for types in scans), not covered)

                planner.record_environment_block(skill, error, state)
                planner.refresh_environment_blocks(state)
                self.assertIsNone(planner._try_make(SmeltIron.name, {}, state))

                world.items["coal"] = 1
                state.set_inventory(world.inventory())
                planner.refresh_environment_blocks(state)
                self.assertIsInstance(planner._try_make(SmeltIron.name, {}, state), SmeltIron)
