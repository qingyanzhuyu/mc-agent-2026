"""Low-health eating regressions, driven one blocking action at a time."""
import unittest
from unittest.mock import patch

from mcagent.loop.starter_skills import EatFood, best_food
from mcagent.runtime import Replan
from mcagent.skills import base
from mcagent.skills.testing import GridWorld, drive


class _FoodWorld(GridWorld):
    RESTORE = {
        "dried_kelp": 1, "cod": 2, "cooked_rabbit": 5, "sweet_berries": 2,
        "golden_apple": 4, "enchanted_golden_apple": 4, "rotten_flesh": 4,
    }

    def __init__(self, items, *, hp=2, food=12):
        super().__init__(items=items)
        self.st.update(health=hp, food=food)

    def use_item(self, item, **kwargs):
        self.calls.append(("use_item", item))
        self._need(item)
        self.items[item] -= 1
        before = self.st["food"]
        self.st["food"] = min(20, before + self.RESTORE[item])
        return {"used": item, "food_before": before, "food": self.st["food"]}


class LowHPEatingTests(unittest.TestCase):
    def test_previously_ignored_foods_can_be_eaten(self):
        for item, after in (("dried_kelp", 13), ("cod", 14), ("cooked_rabbit", 17)):
            with self.subTest(item=item):
                stock = {item: 1}
                world = _FoodWorld(stock)
                ex, state = world.session()
                skill = EatFood()
                self.assertEqual(best_food(state), item)
                self.assertEqual(EatFood.blocked(state), "")
                drive(skill, ex, state)
                self.assertEqual(world.calls, [("use_item", item)])
                self.assertEqual(state.st["food"], after)
                self.assertEqual(skill.verify_done(state, stock), "")

    def test_burst_stops_at_health_target_or_three_bites(self):
        for hp, start, after, bites in (
            (2, 12, 18, 3),  # Budget exhausted at the natural healing threshold.
            (2, 16, 20, 2),  # Below 12 HP, keep going past 18 if possible.
            (12, 14, 18, 2),
            (16, 12, 14, 1),
        ):
            with self.subTest(hp=hp, start=start):
                stock = {"sweet_berries": 5}
                world = _FoodWorld(stock, hp=hp, food=start)
                ex, state = world.session()
                skill = EatFood()
                steps = drive(skill, ex, state)
                self.assertEqual(world.calls, [("use_item", "sweet_berries")] * bites)
                self.assertEqual([step["op"] for step in steps], ["use_item"] * bites)
                self.assertEqual(state.st["food"], after)
                self.assertEqual(state.count("sweet_berries"), 5 - bites)
                self.assertEqual(skill.verify_done(state, stock), "")

    def test_emergency_food_eligibility_and_priority(self):
        for items, hp, food, picked in (
            ({"golden_apple": 1, "rotten_flesh": 1}, 18, 12, None),
            ({"golden_apple": 1, "cod": 1}, 18, 12, "cod"),
            ({"golden_apple": 1, "cod": 1}, 10, 12, "golden_apple"),
            ({"enchanted_golden_apple": 1, "rotten_flesh": 1}, 6, 16, "enchanted_golden_apple"),
            ({"rotten_flesh": 1, "cod": 1}, 6, 12, "cod"),
            ({"rotten_flesh": 1}, 6, 12, "rotten_flesh"),
            ({"rotten_flesh": 1}, 18, 6, "rotten_flesh"),
        ):
            with self.subTest(items=items, hp=hp, food=food):
                world = _FoodWorld(items, hp=hp, food=food)
                ex, state = world.session()
                self.assertEqual(best_food(state), picked)
                if picked in ("enchanted_golden_apple", "rotten_flesh"):
                    skill = EatFood()
                    drive(skill, ex, state)
                    self.assertEqual(world.calls, [("use_item", picked)])
                    self.assertEqual(skill.verify_done(state, items), "")
                elif picked is None:
                    self.assertIn("背包没有可食用食物", EatFood.blocked(state))

    def test_close_hostile_blocks_first_bite(self):
        world = _FoodWorld({"sweet_berries": 5})
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 4}
        ex, state = world.session()
        self.assertIn("先脱险再进食", EatFood.blocked(state))
        with self.assertRaisesRegex(Replan, "先脱险再进食"):
            drive(EatFood(), ex, state)
        self.assertEqual(world.calls, [])

    def test_close_hostile_after_first_bite_stops_burst(self):
        world = _FoodWorld({"sweet_berries": 5})
        ex, state = world.session()
        skill = EatFood()
        flow = skill.run(ex, state)
        self.assertEqual(next(flow)["op"], "use_item")
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 4}
        self.assertEqual(drive(flow, ex), [])
        self.assertEqual(world.calls, [("use_item", "sweet_berries")])
        self.assertEqual(state.st["food"], 14)

    def test_failed_eat_is_eligible_again_after_three_seconds(self):
        _, state = _FoodWorld({"sweet_berries": 5}).session()
        with patch.dict(base._COOLDOWN, clear=True), patch.object(base.time, "time") as clock:
            clock.return_value = 100.0
            EatFood().mark_failed()
            clock.return_value = 102.9
            self.assertTrue(EatFood().is_cooling(state))
            clock.return_value = 103.0
            self.assertFalse(EatFood().is_cooling(state))
