"""C-1549：残血无粮 food_recheck 死等。

ep-001025 el=959..1576s：gather_food 报 food_source 挂起、desperate_food_cover 预检失效后，
主循环连续数百秒只输出 food_recheck idle；沿途增量扫描已登记新 cow 地标却无法唤醒补粮，
survey 首次被地形拦住没写 survey_retry 时 choose_stalled_food_relocation 也永远不放行。
"""
import time
import unittest
from unittest.mock import patch

from mcagent.loop.hunger_guard import choose_hunger_guard
from mcagent.loop.night_prep import (
    choose_food_scout, choose_food_survey, choose_stalled_food_relocation,
)
from mcagent.loop.policy import RulePlanner
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.survival_food import (
    _FOOD_LANDMARK_KEY, FoodSourceBlocked, FoodSourceWait, GatherFood,
)
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from test_sprint1_survival_food import FoodWorld


def _blocked_hold(world):
    _, state = world.session()
    error = FoodSourceBlocked("无近场食源", seen_prey=set(), empty_scan=False)
    return state, FoodSourceWait.observe(error, state, now=0.0, startup=False)


class FoodLandmarkWakeTests(unittest.TestCase):
    def test_new_cow_landmark_within_64_wakes_the_hold(self):
        world = FoodWorld()
        state, wait = _blocked_hold(world)
        self.assertFalse(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))
        memo_for(state).record_landmark("cow", (40, 64, 0), dimension="overworld")
        self.assertTrue(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))

    def test_landmark_registered_before_the_hold_does_not_wake_it(self):
        world = FoodWorld()
        _, state = world.session()
        memo_for(state).record_landmark("cow", (40, 64, 0), dimension="overworld")
        error = FoodSourceBlocked("无近场食源", seen_prey=set(), empty_scan=False)
        wait = FoodSourceWait.observe(error, state, now=0.0, startup=False)
        self.assertFalse(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))

    def test_far_or_cooled_landmark_does_not_wake_it(self):
        world = FoodWorld()
        state, wait = _blocked_hold(world)
        memo_for(state).record_landmark("cow", (80, 64, 0), dimension="overworld")
        memo_for(state).record_landmark("pig", (40, 64, 20), dimension="overworld")
        voxel_cache_for(state).mark_unreachable(
            _FOOD_LANDMARK_KEY, (40, 64, 20), dimension="overworld", ttl_s=300.0,
        )
        self.assertFalse(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))
        memo_for(state).record_landmark("chicken", (30, 64, 0), dimension="overworld")
        self.assertTrue(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))

    def test_hold_is_not_woken_while_the_status_is_not_alive(self):
        world = FoodWorld()
        state, wait = _blocked_hold(world)
        memo_for(state).record_landmark("cow", (40, 64, 0), dimension="overworld")
        status = {**state.snapshot(), "alive": False}
        self.assertFalse(wait.wake_reason(state, status, now=10.0, read_only=True))


class StalledFoodRelocationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.now = 0.0

    def planner(self, world):
        return RulePlanner(clock=lambda: self.now, station_client=world)

    def test_first_survey_block_without_a_retry_still_dispatches_breakout_travel(self):
        world = FoodWorld(health=5, food=17)
        _, state = world.session()
        rules = self.planner(world)
        budget = rules._food_search
        budget.scout_retry = ("overworld", 60.0)
        # SurveyIsland was offered and _try_make refused it before any retry was reserved.
        budget.record_none("survey_island", "try_make_none", blocker="environment")
        skill = choose_stalled_food_relocation(rules, state, 32)
        self.assertIsNotNone(skill)
        self.assertEqual(skill.name, "breakout_travel")
        self.assertGreaterEqual(skill.minimum, 32)
        self.assertTrue(budget.long_relocation_used)

    def test_no_breakout_without_a_blocked_survey_signal(self):
        world = FoodWorld(health=5, food=17)
        _, state = world.session()
        rules = self.planner(world)
        rules._food_search.scout_retry = ("overworld", 60.0)
        self.assertIsNone(choose_stalled_food_relocation(rules, state, 32))

    def test_breakout_stays_single_shot_per_stall_streak(self):
        world = FoodWorld(health=5, food=17)
        _, state = world.session()
        rules = self.planner(world)
        budget = rules._food_search
        budget.scout_retry = ("overworld", 60.0)
        budget.record_none("survey_island", "try_make_none", blocker="environment")
        budget.long_relocation_used = True
        self.assertIsNone(choose_stalled_food_relocation(rules, state, 32))

    def test_real_scout_and_survey_dispatch_refusals_reopen_the_breakout(self):
        world = FoodWorld(health=5, food=17)
        _, state = world.session()
        rules = self.planner(world)
        _COOLDOWN["explore:island"] = time.time() + 600.0
        _COOLDOWN["survey:overworld"] = time.time() + 600.0
        self.assertIsNone(choose_food_scout(rules, state, state.snapshot()))
        self.assertIsNone(choose_food_survey(rules, state, state.snapshot()))
        skill = choose_stalled_food_relocation(rules, state, 32)
        self.assertIsNotNone(skill)
        self.assertEqual(skill.name, "breakout_travel")

    def test_dispatched_scout_clears_its_stale_blocked_marker_so_breakout_stays_closed(self):
        world = FoodWorld(health=5, food=17)
        _, state = world.session()
        rules = self.planner(world)
        budget = rules._food_search
        budget.record_none("scout_island", "try_make_none", blocker="environment")
        budget.clear_none("scout_island")
        budget.record_none("survey_island", "try_make_none", blocker="environment")
        self.assertIsNone(choose_stalled_food_relocation(rules, state, 32))


class HungerGuardFoodRecheckTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.now = 0.0

    def planner(self, world):
        return RulePlanner(clock=lambda: self.now, station_client=world)

    def _world(self, *, hostile=False):
        world = FoodWorld(health=5, food=17)
        if hostile:
            # Outside the 12-block relocation clearance but inside the 16-block food guard:
            # cover is considered, rather than taking C-1555's clear-day work handoff.
            world.st["nearest_hostile"] = {"name": "zombie", "dist": 14.0, "pos": [14.5, 64.0, 0.5], "id": 7}
        _, state = world.session()
        rules = self.planner(world)
        # GatherFood is hung on food_source; its cooldown keeps this guard from re-dispatching it.
        _COOLDOWN[GatherFood.goal] = time.time() + 600.0
        return world, state, rules

    def test_cover_failure_offers_a_food_scout_before_the_bare_idle(self):
        _, state, rules = self._world(hostile=True)
        with patch("mcagent.loop.hunger_guard._cover_skill", return_value=None):
            decision = choose_hunger_guard(rules, state)
        self.assertIsNotNone(decision)
        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual(decision.skill.name, "scout_island", decision.reason)

    def test_blocked_relocation_routes_do_not_leave_a_day_safe_food_recheck_idle(self):
        """C-1555 接管本分支：白天 16 格无敌、补粮/换位/外迁都派不出时交回砍树/做工具，不再空等。

        C-1549 原本在此返回带 env_stalled 的 15 秒 idle；用户卡明确要求饱食 >0 时不因补粮受阻
        停手（白天 16 格无敌照常作业），该 idle 由本卡交回的常规规划取代。
        """
        _, state, rules = self._world()
        rules._food_search.scout_retry = ("overworld", 60.0)
        rules._food_search.survey_retry = ("overworld", 60.0)
        with patch("mcagent.loop.hunger_guard._cover_skill", return_value=None):
            decision = choose_hunger_guard(rules, state)
        self.assertIsNone(decision, getattr(decision, "reason", ""))

    def test_blocked_relocation_routes_keep_food_recheck_at_zero_food(self):
        world, state, rules = self._world()
        world.st["food"] = 0
        state.set_status(world.status())
        rules._food_search.scout_retry = ("overworld", 60.0)
        rules._food_search.survey_retry = ("overworld", 60.0)

        decision = choose_hunger_guard(rules, state)

        self.assertIsNotNone(decision)
        self.assertEqual(decision.idle_wake_on, "food_recheck")
        self.assertTrue(decision.env_stalled)


if __name__ == "__main__":
    unittest.main()
