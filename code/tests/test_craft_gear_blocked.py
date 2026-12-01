import unittest

from mcagent.loop.starter_skills import CraftGear
from mcagent.planner import skill_choice
from mcagent.runtime import State


def _state(**inventory: int) -> State:
    state = State()
    state.set_inventory({"items": [
        {"name": item, "count": count, "slot": slot}
        for slot, (item, count) in enumerate(inventory.items()) if count > 0
    ]})
    return state


class CraftGearBlockedTests(unittest.TestCase):
    def test_menu_gate_matches_startable_items(self):
        cases = (
            ({"cobblestone": 83, "stick": 1}, {"stone_sword", "furnace"}),
            ({"cobblestone": 3, "stick": 2}, {"stone_pickaxe", "stone_axe", "stone_sword"}),
            ({"oak_planks": 2}, {"stick"}),
            ({"cobblestone": 8, "furnace": 0}, {"furnace"}),
            ({"bamboo": 2}, {"stick"}),
            ({"cobblestone": 2, "stick": 1, "stone_sword": 1}, set()),
            ({"cobblestone": 83, "stick": 1, "stone_sword": 1, "furnace": 1}, set()),
            ({"oak_planks": 3, "stick": 2, "iron_pickaxe": 1}, set()),
        )
        for inventory, expected in cases:
            with self.subTest(inventory=inventory):
                state = _state(**inventory)
                startable = {
                    item for item in CraftGear.params["item"].choices
                    if CraftGear(item=item).can_start(state)
                }
                self.assertEqual(startable, expected)
                self.assertEqual(CraftGear.blocked(state) == "", bool(startable))

    def test_insufficient_wood_points_to_gather_wood_until_recipe_is_affordable(self):
        inventory = {"cobblestone": 83, "stick": 1, "stone_sword": 1, "furnace": 1}
        registry = {CraftGear.name: CraftGear}
        menu = skill_choice.menu(_state(**inventory), registry)
        ready, _, held = menu.partition("\n暂不可启动")
        self.assertNotIn("- craft_gear(", ready)
        self.assertIn("- craft_gear：", held)
        self.assertIn("gather_wood", held)

        stocked = _state(**inventory, oak_log=1)
        ready = skill_choice.menu(stocked, registry).split("\n暂不可启动", 1)[0]
        self.assertIn("- craft_gear(", ready)
        self.assertTrue(CraftGear(item="stone_pickaxe").can_start(stocked))
        self.assertFalse(CraftGear(item="stick").can_start(stocked))
