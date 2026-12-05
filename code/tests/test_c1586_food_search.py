"""Food-source exhaustion, wide-herd conservation and hunger regressions."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import CampaignPlanner
from mcagent.loop.starter_skills import EatFood
from mcagent.skills import make
from mcagent.skills.survival_food import FoodSourceBlocked
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos
from test_low_hp_eating import _FoodWorld as EatingWorld
from test_sprint1_survival_food import FoodWorld, _animal


class HerdWorld(FoodWorld):
    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        receipt = super().interact(pos, entity_id, item, stop_on=stop_on)
        if entity_id is not None and item == "wheat_seeds":
            self._need(item)
            self.items[item] -= 1
            if not self.items[item]:
                self.entities.append(_animal("chicken", 3, (74.5, 64, 0.5), baby=True))
        return receipt


class C1586FoodSearchTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def test_empty_site_is_not_rescanned_until_three_minutes(self):
        world = FoodWorld(food=10, items={"stone_sword": 1})
        ex, state = world.session()
        gather = lambda: make("gather_food", {"cook": False})
        with patch("mcagent.skills.food_forage.monotonic", return_value=100.0) as clock:
            with self.assertRaises(FoodSourceBlocked):
                drive(gather(), ex, state)
            world.calls.clear()
            clock.return_value = 279.99
            self.assertFalse(gather().can_start(state))
            with self.assertRaises(FoodSourceBlocked):
                drive(gather(), ex, state)
            self.assertFalse(any(op in ("get_entities", "find_blocks") for op, _ in world.calls))
            clock.return_value = 280.0
            self.assertTrue(gather().can_start(state))
            with self.assertRaises(FoodSourceBlocked):
                drive(gather(), ex, state)
            self.assertTrue(any(op == "get_entities" for op, _ in world.calls))

    def test_remembered_pair_is_fed_before_slaughtering_one_parent(self):
        world = HerdWorld(
            food=10, items={"stone_sword": 1, "wheat_seeds": 2},
            blocks={(x, 63, 0): "stone" for x in range(13, 81)},
            entities=[_animal("chicken", 1, (74.5, 64, 0.5)), _animal("chicken", 2, (75.5, 64, 0.5))],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("chicken_flock", (74, 64, 0))
        # The fallback must breed again even if an earlier herd granted the advancement.
        state.completed_advancements.add("husbandry/breed_an_animal")
        with patch("mcagent.skills.survival_farm.sleep", return_value=None):
            drive(make("gather_food", {"cook": False}), ex, state)
        work = [(op, args["entity_id"]) for op, args in world.calls if op in ("interact", "attack")]
        self.assertEqual({entity_id for op, entity_id in work[:2] if op == "interact"}, {1, 2})
        self.assertEqual([op for op, _ in work], ["interact", "interact", "attack"])
        self.assertGreater(state.count("chicken"), 0)
        self.assertIn(3, {row["id"] for row in world.entities})

    def test_fallback_preserves_unfed_pair_even_after_breeding_advancement(self):
        world = HerdWorld(
            food=10, items={"stone_sword": 1, "wheat_seeds": 1},
            blocks={(x, 63, 0): "stone" for x in range(13, 81)},
            entities=[_animal("chicken", 1, (74.5, 64, 0.5)), _animal("chicken", 2, (75.5, 64, 0.5))],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("chicken_flock", (74, 64, 0))
        state.completed_advancements.add("husbandry/breed_an_animal")
        with self.assertRaises(FoodSourceBlocked):
            drive(make("gather_food", {"cook": False}), ex, state)
        self.assertNotIn("attack", ex.acts)
        self.assertGreater(state.pos[0], 30)

    def test_starvation_eats_one_toxic_item_and_prefers_safe_food(self):
        class World(EatingWorld):
            RESTORE = {**EatingWorld.RESTORE, "spider_eye": 2}

        for item, inventory, food, hp, choice in (
            ("spider_eye", {"spider_eye": 3}, 4, 10, "spider_eye"),
            ("rotten_flesh", {"rotten_flesh": 3}, 2, 10, "rotten_flesh"),
            ("cod", {"spider_eye": 3, "cod": 1}, 4, 18, "cod"),
            (None, {"spider_eye": 3}, 7, 10, None),
        ):
            with self.subTest(food=food, inventory=inventory):
                world = World(inventory, food=food, hp=hp)
                world.st.update(is_day=True, time_of_day=1000)
                ex, state = world.session()
                if choice is None:
                    self.assertTrue(EatFood.blocked(state))
                    continue
                decision = CampaignPlanner().select(state, [])
                self.assertEqual(decision.skill.name, "eat_food")
                drive(decision.skill, ex, state)
                self.assertEqual(world.calls, [("use_item", item)])
