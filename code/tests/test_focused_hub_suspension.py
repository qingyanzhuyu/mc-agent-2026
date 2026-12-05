"""定向目标被枢纽临时挂起时不得无唤醒死等（ep-001032 333s no_dispatch）。

ep-001032 (hs5_35348)：聚焦 mine_diamond，引擎 Tier 3 把主线目标转为枢纽挂起后，
`blocked_targets` 为空、`targets_exhausted` 为假，`RulePlanner` 的定向分支返回
`PlanDecision(None, "idle", "等待聚焦目标 mine_diamond 恢复")`（wake=None、无 env_stalled），
el=674..1217 共 333.6s（18.5% 时长）原地空转、0 分。枢纽挂起只在冷却到期或水平位移
>= hub_wake_dist 时解除，原地等待两个条件都满足不了；执行层也因缺 env_stalled 不会定时外迁。
"""
from __future__ import annotations

import unittest

from mcagent.loop.goals import GOALS
from mcagent.loop.policy import RulePlanner, _IDLE_RECHECK_S
from mcagent.loop.routine_explore import ROUTINE_EXPLORE_WAKE
from mcagent.loop.starter_skills import reset_world_memo
from mcagent.runtime import RuntimeConfig, State
from mcagent.skills import REGISTRY
from mcagent.skills import base as _base


class _Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def _iron_tooled_state() -> State:
    """残血、白天、地表、已拿铁镐但 0 钻：与 ep-001032 停顿时一致（无铜/生铁可炼）。"""
    state = State(RuntimeConfig(status_ttl_s=0))
    state.set_status({
        "ready": True, "alive": True, "health": 9, "food": 15, "dimension": "overworld",
        "is_day": True, "time_of_day": 300, "pos": [2514.5, 79.0, 28203.9], "on_ground": True,
        "biome": "birch_forest", "nearest_hostile": None,
    })
    items: list[dict] = []
    slot = 9

    def add(name: str, count: int) -> None:
        nonlocal slot
        while count > 0:
            chunk = min(64, count)
            items.append({"name": name, "count": chunk, "slot": slot})
            slot += 1
            count -= chunk

    for name, count in (
        ("stone_pickaxe", 1), ("iron_pickaxe", 1), ("stone_sword", 1), ("crafting_table", 1),
        ("furnace", 1), ("cobblestone", 128), ("birch_log", 29), ("stick", 4), ("white_wool", 1),
        ("bucket", 1),
    ):
        add(name, count)
    state.set_inventory({"items": items})
    return state


class FocusedHubSuspensionTests(unittest.TestCase):
    def setUp(self):
        _base._COOLDOWN.clear()
        reset_world_memo()
        self.addCleanup(_base._COOLDOWN.clear)
        self.addCleanup(reset_world_memo)
        self.state = _iron_tooled_state()
        self.clock = _Clock()
        self.planner = RulePlanner(REGISTRY, ledger=GOALS, target_goal="mine_diamond", clock=self.clock)

    def _suspend(self):
        self.assertTrue(self.planner.suspend_hub_goal("mine_diamond", state=self.state, reason="test"))

    def test_suspension_is_the_wake_less_wait_precondition(self):
        self._suspend()
        self.assertEqual(self.planner._rank(self.state), [])
        self.assertTrue(self.planner._rank(self.state, ignore_mainline_suspensions=True))
        self.assertFalse(self.planner.targets_exhausted(self.state))
        self.assertEqual(self.planner.blocked_targets(self.state, "mine_diamond", refresh=False), {})

    def test_suspended_focus_gets_bounded_recheck_with_env_stall(self):
        self._suspend()
        decision = self.planner._choose_goal_or_fallback(self.state, None)
        self.assertIsNone(decision.skill)
        self.assertFalse(decision.stop_episode)
        self.assertEqual(decision.blocked_goal_id, "mine_diamond")
        self.assertEqual(decision.idle_wake_on, ROUTINE_EXPLORE_WAKE)
        self.assertEqual(decision.cooldown_remaining_s, _IDLE_RECHECK_S)
        self.assertTrue(decision.env_stalled)
        self.assertIn("挂起", decision.reason)
        self.assertNotIn("等待聚焦目标", decision.reason)

    def test_bounded_recheck_still_wakes_the_goal_after_cooldown(self):
        self._suspend()
        self.clock.now += 601.0
        self.planner.refresh_environment_blocks(self.state)
        self.assertNotIn("mine_diamond", self.planner._hub_suspensions)
        self.assertIn("mine_diamond", [step.step_goal.id for step in self.planner._rank(self.state)])


if __name__ == "__main__":
    unittest.main()
