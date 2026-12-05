"""C-1515：残血无粮先封口/先补粮，荒岛补粮区域冷却与随身食物兑现。"""
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.loop.night_prep import food_region
from mcagent.loop.policy import RulePlanner
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.night_shelter import should_open_shelter
from mcagent.skills.survival_food import GatherFood, cooked_food_count
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_sprint1_survival_food import FoodWorld, _animal, _hostile


class HungerGuardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.now = 0.0

    def planner(self, world):
        return RulePlanner(clock=lambda: self.now, station_client=world)

    def test_desperate_low_hp_without_food_does_not_leave_for_outward_work(self):
        world = FoodWorld(items={"stone_pickaxe": 1, "stone_axe": 1, "oak_log": 10},
                          health=5, food=17)
        _, state = world.session()
        decision = self.planner(world).choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertIn(decision.skill.name, ("gather_food", "night_shelter"), decision.reason)
        self.assertNotEqual(decision.skill.name, "mine_diamond")
        self.assertNotEqual(decision.skill.name, "gather_wood")

    def test_desperate_daytime_near_hostile_seals_in_place_instead_of_fleeing_search(self):
        world = FoodWorld(
            entities=[_hostile("zombie", 7, pos=(13.5, 64.0, 0.5))],
            nearest_hostile={"name": "zombie", "dist": 13.0, "pos": [13.5, 64.0, 0.5], "id": 7},
            health=5, food=17,
        )
        _, state = world.session()
        decision = self.planner(world).choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "night_shelter", decision.reason)
        self.assertEqual(decision.skill.args["max_wait_s"], 0)
        self.assertEqual(decision.skill.goal, "safety:desperate_food_cover")

    def test_food_cover_holds_until_sixteen_blocks_are_clear(self):
        world = FoodWorld(items={}, health=5, food=17)
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 13.0, "pos": [13.5, 64.0, 0.5], "id": 7}
        _, state = world.session()
        state.set_sealed_shelter({
            "kind": "emergency_barehand_bury", "dim": "overworld", "pos": [0, 64, 0],
            "cap": [0, 64, 0], "entrance": [0, 64, 0], "exit_plan": {}, "exit_cells": [],
            "food_cover": True,
        })
        self.assertFalse(should_open_shelter(state, state.snapshot()))
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 20.0, "pos": [20.5, 64.0, 0.5], "id": 7}
        state.set_status(world.status())
        self.assertTrue(should_open_shelter(state, state.snapshot()))

    def test_night_respawn_without_food_seals_before_any_outward_work(self):
        world = FoodWorld(items={"stone_pickaxe": 1, "oak_log": 5},
                          is_day=False, time_of_day=16000)
        _, state = world.session()
        state.death_epoch = 1
        state.deaths.append(monotonic())
        decision = self.planner(world).choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "night_shelter", decision.reason)
        self.assertIn("重生无粮", decision.reason)

    def test_same_region_two_empty_searches_cool_blind_food_dispatch(self):
        world = FoodWorld(items={}, health=20, food=15)
        _, state = world.session()
        state.record_entity_observation(
            state.world_scope(), monotonic(), state.pos, 16, ("cow",),
            [_animal("cow", 1, pos=(5.5, 64.0, 0.5))],
        )
        rules = self.planner(world)
        first = rules.choose(state)
        self.assertIsNotNone(first.skill, first.reason)
        self.assertEqual(first.skill.name, "gather_food", first.reason)
        self.assertTrue(getattr(first.skill, "local_search", False))

        budget = rules._food_search
        for _ in range(2):
            budget.record_gather_result(state, GatherFood(target_restore=32), missing_food=True)
        self.assertTrue(budget.region_search_blocked(state))

        cooled = rules.choose(state)
        self.assertNotEqual(getattr(cooled.skill, "name", None), "gather_food", cooled.reason)

        world.st["food"] = 8
        state.set_status(world.status())
        urgent = rules.choose(state)
        self.assertIsNotNone(urgent.skill, urgent.reason)
        self.assertEqual(urgent.skill.name, "gather_food", urgent.reason)

    def test_carried_wheat_bakes_bread_before_blind_search(self):
        world = FoodWorld(items={"wheat": 3}, health=17, food=17)
        _, state = world.session()
        decision = self.planner(world).choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "gather_food", decision.reason)
        self.assertTrue(decision.skill.args["convert_only"])
        self.assertFalse(decision.skill.args["hunt"])
        self.assertIn("面包", decision.reason)

    def test_carried_kelp_is_cooked_before_blind_search(self):
        world = FoodWorld(items={"kelp": 2, "coal": 1}, health=15, food=15)
        _, state = world.session()
        decision = self.planner(world).choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "gather_food", decision.reason)
        self.assertTrue(decision.skill.args["convert_only"])
        self.assertIn("海带", decision.reason)

    def test_convert_only_actually_bakes_bread_from_carried_wheat(self):
        world = FoodWorld(blocks={(-2, 64, 0): "crafting_table"}, items={"wheat": 6},
                          health=17, food=17)
        ex, state = world.session()
        skill = make("gather_food", {"target_restore": 16, "convert_only": True, "hunt": False})
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertGreaterEqual(cooked_food_count(state), 2)

    def test_seed_rich_camp_with_water_opens_a_field(self):
        world = FoodWorld(items={"wheat_seeds": 8, "wooden_hoe": 1, "stick": 2, "oak_log": 10,
                                 "stone_pickaxe": 1, "stone_axe": 1},
                          health=15, food=15)
        _, state = world.session()
        memo = memo_for(state)
        memo.set_camp((4, 64, 0), dimension="overworld")
        memo.record_water_scan([((10, 63, 0), {"level": "0"}, 6.0)], dimension="overworld")
        decision = self.planner(world).choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "plant_seed", decision.reason)
        self.assertTrue(decision.skill.args["camp_field"])

    def test_full_hunger_with_unmet_hp_does_not_search_for_healing(self):
        world = FoodWorld(items={}, health=17, food=19)
        _, state = world.session()
        state.completed_advancements.add("minecraft:story/smelt_iron")
        decision = self.planner(world).choose(state)
        self.assertNotEqual(getattr(decision.skill, "name", None), "gather_food", decision.reason)

    def test_region_cooldown_lifts_when_the_bot_changes_region(self):
        world = FoodWorld(items={}, health=15, food=15)
        _, state = world.session()
        rules = self.planner(world)
        budget = rules._food_search
        for _ in range(2):
            budget.record_gather_result(state, GatherFood(target_restore=32), missing_food=True)
        self.assertTrue(budget.region_search_blocked(state))
        world.st["pos"] = [70.5, 64.0, 0.5]
        state.set_status(world.status())
        self.assertFalse(budget.region_search_blocked(state))
        self.assertEqual(food_region([70.5, 64.0, 0.5]), (1, 0))


if __name__ == "__main__":
    unittest.main()
