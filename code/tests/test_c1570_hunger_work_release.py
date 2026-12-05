"""hs9_38705: stop reopening daylight food covers and let Stone Age proceed."""
import time
import unittest
from unittest.mock import patch

from mcagent.loop.hunger_guard import choose_hunger_guard
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.survival_food import GatherFood
from test_sprint1_survival_food import FoodWorld


class HungerWorkReleaseTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def _stuck_world(self, *, items=None, food=17):
        world = FoodWorld(items=items, health=5, food=food)
        _, state = world.session()
        rules = RulePlanner(clock=lambda: 0.0, station_client=world)
        _COOLDOWN[GatherFood.goal] = time.time() + 600.0
        rules._food_search.scout_retry = ("overworld", 60.0)
        rules._food_search.survey_retry = ("overworld", 60.0)
        return state, rules

    def test_safe_daylight_does_not_seal_a_cover_that_opens_again(self):
        state, rules = self._stuck_world()
        decision = choose_hunger_guard(rules, state)
        self.assertIsNone(decision, getattr(decision, "reason", ""))

    def test_blocked_food_routes_release_stone_age_on_first_dispatch(self):
        state, rules = self._stuck_world(items={"stone_pickaxe": 1, "stone_axe": 1, "oak_log": 10})
        decision = rules.choose(state)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "mine_stone", decision.reason)

    def test_stone_work_does_not_preempt_available_food_relocation(self):
        state, rules = self._stuck_world(items={"stone_pickaxe": 1})
        rules._food_search.scout_retry = None
        decision = rules._gate_surface_dispatch(state, PlanDecision(make("mine_stone", {"count": 3}), "rule", "Stone Age"))
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "scout_island", decision.reason)

    def test_stone_work_is_not_released_while_starving(self):
        state, rules = self._stuck_world(items={"stone_pickaxe": 1}, food=0)
        decision = rules._gate_surface_dispatch(state, PlanDecision(make("mine_stone", {"count": 3}), "rule", "Stone Age"))
        self.assertNotEqual(getattr(decision.skill, "name", None), "mine_stone", decision.reason)
