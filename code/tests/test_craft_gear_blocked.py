import unittest
from unittest.mock import patch

from mcagent.loop.starter_skills import CraftGear
from mcagent.planner import skill_choice
from mcagent.runtime import State
from mcagent.skills.base import _COOLDOWN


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
        menu = skill_choice.menu(_state(**inventory), registry, include_held=True)
        ready, _, held = menu.partition("\n暂不可启动")
        self.assertNotIn("- craft_gear(", ready)
        self.assertIn("- craft_gear：", held)
        self.assertIn("gather_wood", held)

        stocked = _state(**inventory, oak_log=1)
        ready = skill_choice.menu(stocked, registry).split("\n暂不可启动", 1)[0]
        self.assertIn("- craft_gear(", ready)
        self.assertTrue(CraftGear(item="stone_pickaxe").can_start(stocked))
        self.assertTrue(CraftGear(item="stick").can_start(stocked))
        topped_up = _state(**{**inventory, "stick": 2}, oak_log=1)
        self.assertFalse(CraftGear(item="stick").can_start(topped_up))

    def test_tactical_menu_advertises_only_startable_items_and_restores_furnace(self):
        inventory = {
            "crafting_table": 1, "wooden_pickaxe": 1, "stone_axe": 1, "stone_sword": 1,
            "furnace": 1, "stick": 2, "cobblestone": 3,
        }
        registry = {CraftGear.name: CraftGear}
        state = _state(**inventory)
        with patch.dict(_COOLDOWN, {}, clear=True):
            self.assertIn("- craft_gear(item: stone_pickaxe) — ", skill_choice.menu(state, registry))
            choice = {"skill": "craft_gear", "args": {"item": "stone_pickaxe"}}
            self.assertEqual(skill_choice.validate_choice(choice, state, registry), (True, []))
            choice["args"]["item"] = "furnace"
            self.assertFalse(skill_choice.validate_choice(choice, state, registry)[0])

            inventory.update(furnace=0, cobblestone=8)
            state.set_inventory(_state(**inventory).inventory)
            self.assertIn("- craft_gear(item: stone_pickaxe|furnace) — ", skill_choice.menu(state, registry))
            self.assertEqual(skill_choice.validate_choice(choice, state, registry), (True, []))

    def test_tactical_menu_preserves_the_default_when_wooden_pickaxe_is_startable(self):
        state = _state(crafting_table=1, oak_planks=3, stick=2)
        registry = {CraftGear.name: CraftGear}
        with patch.dict(_COOLDOWN, {}, clear=True):
            self.assertIn("- craft_gear(item: wooden_pickaxe = 'wooden_pickaxe') — ",
                          skill_choice.menu(state, registry))
            choice = skill_choice.from_choice({"skill": "craft_gear"}, state, registry)
            self.assertEqual(choice.args["item"], "wooden_pickaxe")

    def test_only_affordable_recipe_cooling_blocks_skill_until_expiry(self):
        state = _state(crafting_table=1, oak_planks=3, stick=2)
        registry = {CraftGear.name: CraftGear}
        with patch.dict(_COOLDOWN, {"craft:wooden_pickaxe": 1020.0}, clear=True), \
                patch("time.time", return_value=1000.0) as now:
            ready, _, held = skill_choice.menu(state, registry, include_held=True).partition("\n暂不可启动")
            self.assertNotIn("- craft_gear(", ready)
            self.assertRegex(held, r"- craft_gear：.*冷却.*20s")
            self.assertFalse(skill_choice.has_ready_skill(state, registry))

            now.return_value = 1020.0
            self.assertTrue(skill_choice.has_ready_skill(state, registry))
            self.assertIn("- craft_gear(item: wooden_pickaxe", skill_choice.menu(state, registry))

    def test_cooling_recipe_is_not_advertised_as_a_choice_or_default(self):
        state = _state(crafting_table=1, oak_planks=3, stick=2, cobblestone=8,
                       stone_axe=1, stone_sword=1)
        registry = {CraftGear.name: CraftGear}
        with patch.dict(_COOLDOWN, {"craft:wooden_pickaxe": 1020.0}, clear=True), \
                patch("time.time", return_value=1000.0):
            ready = skill_choice.menu(state, registry).partition("\n暂不可启动")[0]
            self.assertIn("- craft_gear(item: stone_pickaxe|furnace) — ", ready)
            self.assertTrue(skill_choice.has_ready_skill(state, registry))
