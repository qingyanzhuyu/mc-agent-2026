"""C-1426: a directed enter_the_nether run must not starve on expedition food or the
strict 14 HP lava-expedition floor when a fed 12 HP bot has a recorded route."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import State
from mcagent.skills.lava_expedition import _ready
from mcagent.skills.nether_portal import focused_nether_entry_ready, nether_preflight_missing

_FOOD_ITEM = "nether_food>=4"


def _state(*, health: float = 12.712, food: int = 10, shield: bool = True) -> State:
    state = State()
    armor = {
        "head": {"name": "iron_helmet", "count": 1, "slot": 5},
        "chest": None,
        "legs": {"name": "iron_leggings", "count": 1, "slot": 7},
        "feet": {"name": "diamond_boots", "count": 1, "slot": 8},
    }
    offhand = {"name": "shield", "count": 1, "slot": 45} if shield else None
    state.st = {
        "ready": True,
        "pos": [28136.5, 63, 10278.5],
        "dimension": "overworld",
        "health": health,
        "food": food,
        "on_ground": True,
        "alive": True,
        "is_day": True,
        "nearest_hostile": None,
        "armor": armor,
        "offhand": offhand,
    }
    state.inventory = {
        "items": [
            {"slot": 1, "name": "water_bucket", "count": 1},
            {"slot": 2, "name": "bucket", "count": 2},
            {"slot": 3, "name": "flint_and_steel", "count": 2},
            {"slot": 4, "name": "obsidian", "count": 7},
            {"slot": 5, "name": "diamond_pickaxe", "count": 1},
            {"slot": 6, "name": "cobblestone", "count": 189},
            {"slot": 7, "name": "dirt", "count": 63},
        ],
        "armor": armor,
        "offhand": offhand,
    }
    return state


class FocusedNetherEntryTest(unittest.TestCase):
    def test_only_the_cooked_food_item_is_waived(self):
        state = _state()

        self.assertEqual(nether_preflight_missing(state), [_FOOD_ITEM])
        self.assertTrue(focused_nether_entry_ready(state))

    def test_low_hp_or_low_food_still_prepares(self):
        for kwargs in ({"health": 7.9}, {"food": 5}):
            with self.subTest(kwargs=kwargs):
                self.assertFalse(focused_nether_entry_ready(_state(**kwargs)))

    def test_missing_shield_is_advisory_not_a_hard_gate(self):
        # C-1557: no iron ingots means no shield; the first crossing must still be allowed.
        state = _state(shield=False)
        self.assertEqual(nether_preflight_missing(state), [_FOOD_ITEM])
        self.assertTrue(focused_nether_entry_ready(state))

    def test_missing_igniter_still_blocks_the_focused_waiver(self):
        state = _state()
        state.inventory["items"] = [
            item for item in state.inventory["items"] if item["name"] != "flint_and_steel"
        ]
        self.assertIn("flint_and_steel", nether_preflight_missing(state))
        self.assertFalse(focused_nether_entry_ready(state))

    def test_planner_dispatches_the_real_portal_for_a_directed_goal(self):
        planner = RulePlanner(target_goal="enter_the_nether")

        skill, reason, args = planner._apply_nether_preflight(
            _state(), "build_and_enter_portal", {}, probe=True,
        )

        self.assertIsNone(skill)
        self.assertEqual(reason, "")
        self.assertFalse(args["strict_preflight"])
        self.assertFalse(args["build_only"])
        self.assertTrue(args["auto_bunker"])

    def test_autonomous_runs_keep_the_food_preparation_gate(self):
        planner = RulePlanner()

        skill, _, args = planner._apply_nether_preflight(
            _state(), "build_and_enter_portal", {}, probe=True,
        )

        self.assertEqual(getattr(skill, "name", None), "gather_food")
        self.assertTrue(args["strict_preflight"])


class LavaExpeditionHealthFloorTest(unittest.TestCase):
    def test_fed_twelve_hp_bot_may_take_the_recorded_lava_route(self):
        state = _state()
        ex = SimpleNamespace(client=None)

        self.assertTrue(_ready(state, state.st, ex))

        state.st["health"] = 9.5
        self.assertFalse(_ready(state, state.st, ex))


if __name__ == "__main__":
    unittest.main()
