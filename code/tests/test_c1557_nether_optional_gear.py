"""C-1557: shield/iron armor are advisory; a bot without iron ingots still crosses the Nether.

The hs0 failure was: 10 obsidian + flint_and_steel + 4 bread + 63 cobblestone + iron_boots,
zero iron ingots.  The old preflight demanded a shield, so the planner only ever staged a
build-only gate and enter_the_nether never fired.
"""
from __future__ import annotations

import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import State
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_portal import nether_optional_gear_missing, nether_preflight_missing

_CROSSING_ITEMS = (
    {"slot": 1, "name": "obsidian", "count": 10},
    {"slot": 2, "name": "flint_and_steel", "count": 1},
    {"slot": 3, "name": "bread", "count": 4},
    {"slot": 4, "name": "cobblestone", "count": 63},
)


def _state(*, pos=(28160.5, 64.0, 10240.5), is_day: bool = True, items=None) -> State:
    boots = {"name": "iron_boots", "count": 1, "slot": 8}
    armor = {"feet": boots}
    state = State()
    state.st = {
        "ready": True,
        "pos": list(pos),
        "dimension": "overworld",
        "health": 20.0,
        "food": 20,
        "on_ground": True,
        "alive": True,
        "is_day": is_day,
        "time_of_day": 1000 if is_day else 16000,
        "nearest_hostile": None,
        "armor": armor,
    }
    state.set_inventory({
        "items": [dict(item) for item in (_CROSSING_ITEMS if items is None else items)],
        "armor": armor,
    })
    return state


def _items(*, without=(), **replaced):
    out = []
    for item in _CROSSING_ITEMS:
        if item["name"] in without:
            continue
        out.append({**item, "count": replaced.get(item["name"], item["count"])})
    return tuple(out)


class NetherOptionalGearTest(unittest.TestCase):
    def test_hs0_supplies_pass_without_shield_or_iron_armor(self):
        state = _state()

        self.assertEqual(nether_optional_gear_missing(state), ["shield"])
        self.assertEqual(nether_preflight_missing(state), [])

    def test_planner_enters_the_gate_without_an_iron_ingot(self):
        planner = RulePlanner()

        state = _state()
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        skill, reason, args = planner._apply_nether_preflight(state, "build_and_enter_portal", {})

        self.assertIsNone(skill, reason)
        self.assertFalse(args["build_only"])
        self.assertFalse(args["strict_preflight"])
        self.assertTrue(args["auto_bunker"])
        self.assertTrue(BuildAndEnterPortal(**args).can_start(state))

    def test_one_spare_ingot_tries_a_shield_once_then_still_crosses(self):
        state = _state(items=_items() + (
            {"slot": 6, "name": "iron_ingot", "count": 1},
            {"slot": 7, "name": "oak_planks", "count": 6},
            {"slot": 8, "name": "crafting_table", "count": 1},
            {"slot": 9, "name": "iron_pickaxe", "count": 1},
            {"slot": 10, "name": "bucket", "count": 1},
            {"slot": 11, "name": "water_bucket", "count": 1},
        ))
        state.completed_advancements = {"minecraft:story/enter_the_nether"}
        planner = RulePlanner()

        gear, reason, _ = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNotNone(gear, reason)
        self.assertEqual((gear.name, gear.args["item"]), ("craft_iron_gear", "shield"))

        skill, reason, args = planner._apply_nether_preflight(state, "build_and_enter_portal", {})
        self.assertIsNone(skill, reason)
        self.assertFalse(args["build_only"])
        self.assertFalse(args["strict_preflight"])

    def test_underground_night_stages_the_gate_hall_without_daylight(self):
        state = _state(pos=(28160.5, 6.0, 10240.5), is_day=False, items=_items(without=("bread",)))
        state.completed_advancements = {"minecraft:story/enter_the_nether"}

        skill, reason, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})

        self.assertIsInstance(skill, BuildAndEnterPortal, reason)
        self.assertTrue(args["build_only"])

    def test_surface_night_keeps_waiting_for_dawn(self):
        state = _state(pos=(28160.5, 64.0, 10240.5), is_day=False, items=_items(without=("bread",)))
        state.completed_advancements = {"minecraft:story/enter_the_nether"}

        skill, reason, args = RulePlanner()._apply_nether_preflight(state, "build_and_enter_portal", {})

        self.assertIsNone(skill, reason)
        self.assertFalse(BuildAndEnterPortal(**args).can_start(state))

    def test_ignition_food_and_sealing_blocks_still_gate(self):
        cases = (
            ("flint_and_steel", _items(without=("flint_and_steel",))),
            ("nether_food>=4", _items(without=("bread",))),
            ("cobblestone>=16", _items(cobblestone=15)),
        )
        for expected, items in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected, nether_preflight_missing(_state(items=items)))


if __name__ == "__main__":
    unittest.main()
