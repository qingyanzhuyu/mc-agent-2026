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
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.surface_return import ReturnToSurface, remember_underground
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for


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

    def test_underground_suspension_requires_surface_displacement_from_entrance(self):
        bottom = (-17914.5, -9, 28139.5)
        entrance = (-17912.5, 68, 28160.5)
        self.planner.hub_wake_dist = 20.0  # The trip to the entrance already exceeds this.
        self.state.set_status({**self.state.st, "pos": bottom, "health": 20, "food": 20})
        memo_for(self.state).set_mine_shaft(entrance, lowest_y=-9, lowest_pos=bottom)
        self._suspend()
        self.assertIsInstance(self.planner.make_relocate_skill(self.state), ReturnToSurface)

        self.state.set_status({**self.state.st, "pos": entrance})
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), [])
        decision = self.planner._choose_goal_or_fallback(self.state, None)
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.env_stalled)
        self.assertEqual(decision.blocked_goal_id, "mine_diamond")
        relocation = self.planner.make_relocate_skill(self.state)
        self.assertIsNotNone(relocation)
        self.assertIn(relocation.name, ("scout_island", "survey_island"))

        self.clock.now += 601.0
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), [])
        self.assertIsNone(self.planner.recover_exhausted_goals(self.state))
        self.assertIsNone(self.planner._try_make("mine_diamond", {}, self.state))

        x, y, z = entrance
        self.state.set_status({**self.state.st, "pos": (x + 38, 30, z)})
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), [])
        self.state.set_status({**self.state.st, "pos": (x, y, z + 19.5)})
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), [])
        self.state.set_status({**self.state.st, "pos": (x, y, z + 20)})
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), ["mine_diamond"])
        self.assertIn("mine_diamond", [step.step_goal.id for step in self.planner._rank(self.state)])
        self.assertEqual(self.planner._try_make("mine_diamond", {}, self.state).name, "mine_diamond")

    def test_late_planner_tick_counts_movement_from_verified_exit(self):
        world = ScriptedWorld(pos=(0.5, 40, 0.5), blocks={
            (0, 39, 0): "stone", (0, 43, 0): "stone", (1, 40, 0): "stone",
        })
        world.supports = lambda _: False
        ex, self.state = world.session()
        remember_underground(self.state)
        self.planner.hub_wake_dist = 20.0
        self._suspend()

        self.clock.now += 601.0
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), [])
        self.assertEqual(drive(ReturnToSurface(), ex, self.state)[-1]["op"], "surface_confirmed")
        self.state.set_status({**self.state.st, "pos": (20.5, 41, 0.5)})
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), [])
        self.state.set_status({**self.state.st, "pos": (21.5, 41, 0.5)})
        self.assertEqual(self.planner.refresh_environment_blocks(self.state), ["mine_diamond"])


if __name__ == "__main__":
    unittest.main()
