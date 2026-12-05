"""hs9_38705: stop reopening daylight food covers and let Stone Age proceed."""
import time
import unittest
from unittest.mock import patch

from mcagent.loop.hunger_guard import choose_hunger_guard, choose_low_food_work
from mcagent.loop.opening_window import OPENING_LOGS
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.survival_food import GatherFood
from mcagent.skills.voxel_cache import voxel_cache_for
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

    def test_empty_inventory_can_still_gather_opening_logs(self):
        state, rules = self._stuck_world()
        work = choose_low_food_work(rules, state, state.snapshot())
        self.assertIsNotNone(work)
        self.assertEqual((work.name, work.args["count"]), ("gather_wood", OPENING_LOGS))

    def test_stocked_stone_age_mines_only_the_missing_furnace_stone(self):
        state, rules = self._stuck_world(items={
            "stone_pickaxe": 1, "stone_sword": 1, "stone_axe": 1, "oak_log": 8, "cobblestone": 5,
        })
        work = choose_low_food_work(rules, state, state.snapshot())
        self.assertIsNotNone(work)
        self.assertEqual((work.name, work.args["count"]), ("mine_stone", 3))

    def test_funded_starter_kit_without_local_iron_does_not_gather_more_logs(self):
        state, rules = self._stuck_world(items={
            "stone_pickaxe": 1, "stone_sword": 1, "stone_axe": 1, "oak_log": 8, "furnace": 1,
        })
        self.assertIsNone(choose_low_food_work(rules, state, state.snapshot()))

    def test_blocked_food_routes_release_stock_only_iron_instead_of_wood(self):
        state, rules = self._stuck_world(items={
            "stone_pickaxe": 1, "stone_sword": 1, "stone_axe": 1,
            "oak_log": OPENING_LOGS, "furnace": 1, "raw_iron": 1,
        })
        choice = PlanDecision(make("smelt_iron", {"count": 8}), "rule", "Iron Tools")
        decision = rules._gate_surface_dispatch(state, choice)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "smelt_iron", decision.reason)
        self.assertTrue(decision.skill.args["stock_only"], "随身铁料不足以补满订单时也不得转去盲探")

    def test_campaign_keeps_in_reach_iron_at_the_opening_log_floor(self):
        state, rules = self._stuck_world(items={
            "stone_pickaxe": 1, "stone_sword": 1, "stone_axe": 1, "oak_log": OPENING_LOGS, "furnace": 1,
        })
        ore = (2, 64, 0)
        rules.station_client.blocks[ore] = "iron_ore"
        voxel_cache_for(state).ingest_find_blocks(
            rules.station_client.find_blocks(types=["iron_ore"], radius=6),
        )
        planner = CampaignPlanner(strategy="rule", mine_surface_observer=lambda _: True)
        planner.rules = rules
        choice = PlanDecision(make("smelt_iron", {"count": 8}), "rule", "Iron Tools")
        decision = planner._gate_dispatch(state, choice)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "smelt_iron", decision.reason)
        self.assertFalse(decision.skill.args["stock_only"], "没有随身铁料时须走就地采露矿")
