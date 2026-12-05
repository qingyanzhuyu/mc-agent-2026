"""C-1501: timed wakeups for bare idles and the food-recheck relocation cadence."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop.engine import MainLoop
from mcagent.loop.night_prep import FOOD_RECHECK_S, FOOD_RECHECK_WAKE, FOOD_RELOCATION_DISTANCE
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.loop.routine_explore import ROUTINE_EXPLORE_WAKE
from mcagent.runtime import EnvBlocked, RuntimeConfig, State
from mcagent.skills import Skill, rec
from mcagent.skills.testing import CountingExecutor
from tests.test_loop_soak import RichGridWorld


class _Clock:
    now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Relocate(Skill):
    name = "breakout_travel"
    goal = "recovery:breakout_travel"

    def run(self, ex, state):
        yield rec("travel", {})


class IdleDispatchStallTests(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.world = RichGridWorld()
        self.world.st.update(is_day=True, time_of_day=400)
        self.state = State(RuntimeConfig(status_ttl_s=0))
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())

    @staticmethod
    def _env_blocked() -> EnvBlocked:
        return EnvBlocked("当前区块无路线", missing_predicate="reachable_route",
                          searched_volume="当前区块", wake_on="cell_or_inventory_changed")

    def test_environment_stall_idle_has_timed_wake(self):
        planner = CampaignPlanner(ledger=(), clock=self.clock)
        idle = planner.rules._environment_stall(self.state, ("gather_food", self._env_blocked()))

        self.assertIsNone(idle.skill)
        self.assertTrue(idle.env_stalled)
        self.assertEqual(idle.idle_wake_on, ROUTINE_EXPLORE_WAKE)
        self.assertEqual(idle.cooldown_remaining_s, 15.0)

    def test_pick_replacement_wait_rechecks_in_fifteen_seconds(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        with (patch.object(planner.rules, "first_iron_rush", return_value=True),
              patch("mcagent.loop.policy.SmeltIron.waiting_for_pick_replacement", return_value=True)):
            idle = planner.rules._choose_goal_or_fallback(self.state, None)

        self.assertIsNone(idle.skill)
        self.assertEqual(idle.reason, "等待补齐石镐或更好的镐")
        self.assertEqual(idle.idle_wake_on, "cooldown")
        self.assertEqual(idle.cooldown_remaining_s, 15.0)

    def test_unverified_fallback_idle_has_timed_wake(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        idle = planner.select(self.state, [])

        self.assertIsNone(idle.skill)
        self.assertEqual(idle.reason, "无符合 verified=offline 且可启动的兜底技能")
        self.assertEqual(idle.idle_wake_on, "cooldown")
        self.assertEqual(idle.cooldown_remaining_s, 15.0)

    def test_focused_blocked_idle_has_timed_wake(self):
        planner = CampaignPlanner(registry={}, target_goal="iron_tools", clock=self.clock)
        with (patch.object(planner.rules, "_rank", return_value=[]),
              patch.object(planner.rules, "_post_diamond_quota", return_value=None),
              patch.object(planner.rules, "first_iron_rush", return_value=False),
              patch.object(planner.rules, "blocked_targets", return_value={"iron_tools": self._env_blocked()}),
              patch.object(planner.rules, "_campaign_explore_decision", return_value=None),
              patch.object(planner.rules, "_choose_explore_fallback",
                           return_value=PlanDecision(None, "idle", "no fallback skill")),
              patch.object(planner.rules, "_choose_idle_unstick", return_value=None)):
            idle = planner.rules.choose(self.state)

        self.assertIsNone(idle.skill)
        self.assertEqual(idle.reason, "等待聚焦目标的环境条件变化")
        self.assertEqual(idle.idle_wake_on, ROUTINE_EXPLORE_WAKE)
        self.assertEqual(idle.cooldown_remaining_s, 15.0)

    def _loop(self) -> tuple[MainLoop, CampaignPlanner]:
        planner = CampaignPlanner(ledger=(), clock=self.clock)
        ex = CountingExecutor(self.world, self.state)
        loop = MainLoop(self.world, self.state, ex, planner, clock=self.clock, log=lambda *_: None)
        return loop, planner

    @staticmethod
    def _food_idle() -> PlanDecision:
        return PlanDecision(
            None, "idle", "残血且本地补给和外迁受阻，短期复核",
            objective_deferred=True, idle_wake_on=FOOD_RECHECK_WAKE,
            blocked_goal_id="gather_food", cooldown_remaining_s=FOOD_RECHECK_S,
        )

    def test_food_recheck_escalates_without_tier_two_after_thirty_seconds(self):
        loop, planner = self._loop()
        idle = self._food_idle()
        with patch.object(planner, "make_relocate_skill", side_effect=lambda *a, **k: _Relocate()) as make:
            self.assertIs(loop._retry_tier3_relocation(idle), idle)
            self.clock.advance(29.0)
            self.assertIs(loop._retry_tier3_relocation(idle), idle)
            make.assert_not_called()

            self.clock.advance(1.0)
            relocated = loop._retry_tier3_relocation(idle)

        self.assertEqual(relocated.skill.name, "breakout_travel")
        self.assertTrue(relocated.environment_recovery)
        make.assert_called_once()
        self.assertEqual(make.call_args.kwargs["minimum_distance"], FOOD_RELOCATION_DISTANCE)

    def test_food_recheck_relocation_backoff_is_fourteen_seconds(self):
        loop, planner = self._loop()
        loop._failure_tier = 2
        loop.failure_tier_state = "food_relocate"
        idle = self._food_idle()
        with patch.object(planner, "make_relocate_skill", side_effect=lambda *a, **k: _Relocate()) as make:
            self.assertEqual(loop._retry_tier3_relocation(idle).skill.name, "breakout_travel")
            self.clock.advance(13.0)
            self.assertIs(loop._retry_tier3_relocation(idle), idle)
            make.assert_called_once()

            self.clock.advance(1.0)
            self.assertEqual(loop._retry_tier3_relocation(idle).skill.name, "breakout_travel")
            self.assertEqual(make.call_count, 2)


if __name__ == "__main__":
    unittest.main()
