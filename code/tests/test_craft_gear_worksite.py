"""C-214: no pickaxe and no adjacent air at a blocked mine stair."""
import unittest
from unittest.mock import patch

from mcagent.loop import RulePlanner, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.testing import drive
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
