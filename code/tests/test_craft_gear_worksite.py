"""CraftGear worksite selection, preparation and night safety."""
import unittest
from unittest.mock import patch

from mcagent.loop import RulePlanner, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class CraftGearWorksiteTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.enterContext(patch.dict(_COOLDOWN, {}, clear=True))

    def worksite(self, east_back="andesite"):
        blocks = {(x, y, z): "andesite"
                  for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
                  for y in (64, 65)}
        blocks.update({(0, 63, 0): "andesite", (1, 63, 0): "andesite",
                       (2, 64, 0): east_back, (1, 64, -1): "andesite", (1, 64, 1): "andesite",
                       (0, 64, -1): "cobblestone", (0, 65, -1): "cobblestone"})
        world = RichGridWorld(pos=(0.35, 64, 0.65), blocks=blocks,
                              items={"crafting_table": 1, "cobblestone": 10, "stick": 4, "oak_planks": 3})
        world.st.update(is_day=False, time_of_day=19128, dimension="overworld")
        return world

    def test_night_pickaxe_uses_one_backed_recess_without_opening_the_stair(self):
        world = self.worksite()
        ex, state = world.session()
        plan = RulePlanner().choose(state)
        self.assertEqual((plan.skill.name, plan.skill.args["item"]), ("craft_gear", "stone_pickaxe"))
        with patch.object(world, "dig", wraps=world.dig) as dig:
            drive(plan.skill, ex, state)
        dig.assert_called_once_with([1, 64, 0], collect=False, stop_on=("hurt", "death"))
        self.assertEqual(ex.acts, ["dig", "place", "craft", "craft"])
        self.assertEqual(world.blocks[1, 64, 0], "crafting_table")
        self.assertEqual(world.blocks[0, 64, -1], "cobblestone")
        self.assertEqual(world.blocks[0, 65, -1], "cobblestone")
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("stone_axe"), 1)

    def test_unbacked_wall_leaves_night_dispatch_to_shelter_until_conditions_change(self):
        for backing in ("air", "water", "gravel"):
            with self.subTest(backing=backing):
                world = self.worksite(east_back=backing)
                ex, state = world.session()
                planner = RulePlanner()
                opener = planner.choose(state).skill
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(opener, ex, state)
                self.assertEqual(ex.acts, [])
                planner.record_environment_block(opener, blocked.exception, state)

                state.set_status({**state.st, "pos": [0.55, 64, 0.45]})
                self.assertEqual(planner.choose(state).skill.name, "night_shelter")
                self.assertIsNotNone(planner.environment_block(make("craft_gear", {"item": "wooden_pickaxe"}).goal))
                self.assertIsNone(planner.environment_block(make("craft_gear", {"item": "stick"}).goal))

                if backing == "air":
                    state.set_status({**state.st, "is_day": True, "time_of_day": 1000})
                elif backing == "water":
                    state.set_status({**state.st, "pos": [1.5, 64, 0.5]})
                else:
                    world.items["wooden_pickaxe"] = 1
                    state.set_inventory(world.inventory())
                self.assertEqual(planner.choose(state).skill.name, "craft_gear")
                self.assertIsNone(planner.environment_block(opener.goal))
                self.assertIsNone(planner.environment_block(make("craft_gear", {"item": "wooden_pickaxe"}).goal))

    def test_hurt_receipt_after_dig_does_not_place(self):
        world = self.worksite()
        ex, state = world.session()
        with patch.object(world, "dig", return_value={"dug": "andesite", "interrupted_by": "hurt"}):
            with self.assertRaisesRegex(Replan, "hurt"):
                drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("crafting_table"), 1)

    def furnace_worksite(self, stock, *, side_spot=True):
        blocks = {
            (0, 63, 0): "stone",
            (1, 63, 0): "stone",  # East has support, but is on the return trail.
            (4, 68, 0): "stone",
            (5, 69, 0): "crafting_table",
        }
        if side_spot:
            blocks[(-1, 63, 0)] = "stone"
        world = RichGridWorld(blocks=blocks, items={"cobblestone": 8, **stock})
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        record_mine_trail(state, [(4.5, 69, 0.5), (1.5, 64, 0.5)], scope=state.world_scope())
        return world, ex, state

    def test_dry_side_spot_beats_mine_return_and_does_not_block_trail(self):
        world, ex, state = self.furnace_worksite({"oak_log": 1})
        steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft", "place", "craft"])
        self.assertEqual(steps[-2]["pos"], [-1, 64, 0])
        self.assertNotIn((1, 64, 0), world.blocks)
        self.assertEqual(state.count("furnace"), 1)

    def test_carried_table_can_use_safe_air_where_a_remembered_table_is_gone(self):
        world, ex, state = self.furnace_worksite({"crafting_table": 1})
        memo_for(state).record_station("crafting_table", [-1, 64, 0])
        steps = drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["place", "craft"])
        self.assertEqual(steps[0]["pos"], [-1, 64, 0])
        self.assertEqual(state.count("furnace"), 1)

    def test_near_table_still_beats_placing_a_table(self):
        world, ex, state = self.furnace_worksite({"oak_log": 1})
        world.blocks[0, 64, -1] = "crafting_table"
        drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("oak_log"), 1)
        self.assertEqual(state.count("furnace"), 1)

    def test_furnace_returns_to_old_table_if_local_placement_is_unsafe_or_unaffordable(self):
        cases = [
            ({}, True, {}),
            ({"oak_log": 1}, False, {}),
            ({"oak_log": 1}, True, {"nearest_hostile": {"name": "zombie", "dist": 4}}),
            ({"oak_log": 1}, True, {"in_water": True}),
        ]
        for stock, side_spot, status in cases:
            with self.subTest(stock=stock, side_spot=side_spot, status=status):
                world, ex, state = self.furnace_worksite(stock, side_spot=side_spot)
                world.st.update(status)
                drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(ex.acts, ["move_to", "craft"])
                self.assertEqual(world.st["pos"][1], 69)
                self.assertEqual(state.count("furnace"), 1)

    def test_changes_during_table_preparation_fall_back_to_the_old_table(self):
        for change in ("support", "clearance", "stance"):
            with self.subTest(change=change):
                world, ex, state = self.furnace_worksite({"oak_log": 1})
                craft = world.craft

                def craft_then_change(item, *args, **kwargs):
                    result = craft(item, *args, **kwargs)
                    if item == "crafting_table":
                        if change == "support":
                            del world.blocks[-1, 63, 0]
                        elif change == "clearance":
                            world.blocks[-1, 64, 0] = "stone"
                        else:
                            world.st["pos"] = [0.5, 64, 1.5]
                    return result

                with patch.object(world, "craft", side_effect=craft_then_change):
                    drive(make("craft_gear", {"item": "furnace"}), ex, state)
                self.assertEqual(ex.acts, ["craft", "craft", "move_to", "craft"])
                self.assertEqual(world.st["pos"][1], 69)
                self.assertEqual(state.count("crafting_table"), 1)
                self.assertEqual(state.count("furnace"), 1)

    def test_world_change_during_table_preparation_does_not_use_old_coordinates(self):
        world, ex, state = self.furnace_worksite({"oak_log": 1})
        craft = world.craft

        def craft_then_change_world(item, *args, **kwargs):
            result = craft(item, *args, **kwargs)
            if item == "crafting_table":
                world.st["dimension"] = "the_nether"
            return result

        with patch.object(world, "craft", side_effect=craft_then_change_world), self.assertRaises(Replan):
            drive(make("craft_gear", {"item": "furnace"}), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft"])
        self.assertEqual(state.count("furnace"), 0)
