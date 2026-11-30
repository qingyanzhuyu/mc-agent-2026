"""EatFood regression coverage for stale slots and close hostile threats."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import EatFood, ScoutIsland
from mcagent.runtime import Replan
from mcagent.skills import base
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


class FoodWorld(GridWorld):
    def __init__(self, items):
        super().__init__(items=items)
        self.st.update(health=12, food=10, is_day=True)

    def use_item(self, item, **kwargs):
        self.calls.append(("use_item", item))
        self._need(item)
        self.items[item] -= 1
        food_before = self.st["food"]
        self.st["food"] += 4
        return {"used": item, "food_before": food_before, "food": self.st["food"]}


class EatFoodTests(unittest.TestCase):
    def test_stale_porkchop_is_not_used_when_server_slots_are_empty(self):
        world = FoodWorld({"porkchop": 1})
        ex, state = world.session()
        world.items.clear()

        with self.assertRaisesRegex(Replan, "背包没有可食用食物"):
            drive(EatFood(), ex, state)

        self.assertEqual(world.calls, [])
        self.assertEqual(state.count("porkchop"), 0)

    def test_missing_item_uses_a_different_food_from_fresh_slots(self):
        world = FoodWorld({"porkchop": 1})
        ex, state = world.session()
        use_item = world.use_item

        def use_with_lagging_slot(item, **kwargs):
            if item == "porkchop":
                world.calls.append(("use_item", item))
                world.items["mutton"] = 1
                # The inventory read still reports the rejected porkchop slot.
                raise ApiError("missing_item", "Item porkchop not found")
            return use_item(item, **kwargs)

        with patch.object(world, "use_item", side_effect=use_with_lagging_slot):
            drive(EatFood(), ex, state)

        self.assertEqual(world.calls, [("use_item", "porkchop"), ("use_item", "mutton")])
        self.assertEqual(state.count("mutton"), 0)
        self.assertEqual(state.st["food"], 14)

    def test_missing_only_food_replans_without_retrying_it(self):
        world = FoodWorld({"porkchop": 1})
        ex, state = world.session()
        use_item = world.use_item

        def lose_slot(item, **kwargs):
            world.items.clear()
            return use_item(item, **kwargs)

        with patch.object(world, "use_item", side_effect=lose_slot):
            with self.assertRaisesRegex(Replan, "missing_item"):
                drive(EatFood(), ex, state)

        self.assertEqual(world.calls, [("use_item", "porkchop")])
        self.assertEqual(state.count("porkchop"), 0)

    def test_removing_stale_slot_does_not_count_as_eating(self):
        world = FoodWorld({"porkchop": 1, "mutton": 1})
        ex, state = world.session()
        world.items.pop("porkchop")
        skill = EatFood()

        with patch.object(world, "use_item", return_value={"used": "mutton"}):
            drive(skill, ex, state)

        self.assertIn("食物未消耗", skill.verify_done(state, {"porkchop": 1, "mutton": 1}))

    def test_threat_after_skill_selection_prevents_use_item(self):
        world = FoodWorld({"porkchop": 1})
        ex, state = world.session()
        skill = EatFood()
        world.st.update(health=1, nearest_hostile={"name": "zombie", "dist": 2})
        state.set_status(world.status())

        with self.assertRaisesRegex(Replan, "先脱险再进食"):
            drive(skill, ex, state)

        self.assertEqual(world.calls, [])

    @patch.dict(base._COOLDOWN, clear=True)
    def test_critical_hp_skips_eating_even_during_escape_cooldown(self):
        world = FoodWorld({"porkchop": 1})
        _, state = world.session()
        registry = {skill.name: skill for skill in (EatFood, EmergencyEscape, ScoutIsland)}
        planner = RulePlanner(registry=registry, ledger=())
        EmergencyEscape(intent="flee").mark_failed(cooldown_s=float("inf"))
        state.set_status(dict(world.st, health=1, nearest_hostile={"name": "zombie", "dist": 2}))

        decision = planner.choose(state)
        self.assertIsInstance(decision.skill, ScoutIsland)
        self.assertTrue(decision.safety_escape)
        decision.skill.mark_failed(cooldown_s=float("inf"))

        state.set_status(dict(world.st, health=4, nearest_hostile={"name": "zombie", "dist": 6}))
        self.assertIsNone(planner.choose(state).skill)

        state.set_status(dict(world.st, health=4, nearest_hostile={"name": "zombie", "dist": 6.1}))
        self.assertIsInstance(planner.choose(state).skill, EatFood)
