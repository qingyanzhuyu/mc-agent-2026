"""地标只延后战略重选；死亡、昼夜切换和安全模式仍作废异步目标。"""
from __future__ import annotations

import threading
import time
import unittest

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.planner import llm as llm_mod
from mcagent.planner.llm import LLMClient
from mcagent.skills import base as skill_base
from mcagent.skills.world_memo import memo_for
from tests.test_strategy_convergence import FakeClock, _fresh_state, _ok_json, _wait_worker


class LandmarkAsyncTests(unittest.TestCase):
    def setUp(self) -> None:
        for reset in (llm_mod._reset_semaphores, reset_world_memo, skill_base._COOLDOWN.clear):
            reset()
            self.addCleanup(reset)
        self.clock = FakeClock()

    def _start_pending_objective(self):
        state = _fresh_state()
        entered = threading.Event()
        release = threading.Event()
        rows: list[dict] = []

        def poster(*_args):
            entered.set()
            if not release.wait(timeout=5.0):
                raise AssertionError("未释放异步目标响应")
            return _ok_json({"goal_id": "upgrade_tools", "budget_s": 240, "why": "先升石镐"})

        planner = CampaignPlanner(
            strategy="llm",
            llm=LLMClient(key="k", fast_proxy="", poster=poster, clock=self.clock, log=None),
            require_iron=False,
            clock=self.clock,
            on_objective_telemetry=rows.append,
        )
        self.addCleanup(_wait_worker, planner)
        self.addCleanup(release.set)
        first = planner.select(state, [])
        self.assertEqual(first.objective_trigger, "initial")
        self.assertEqual(first.objective_source, "rule")
        self.assertTrue(entered.wait(timeout=3.0))
        return planner, state, rows, release

    def test_pending_objective_survives_landmark_and_gets_used_before_deferred_switch(self) -> None:
        planner, state, rows, release = self._start_pending_objective()
        initial = planner.current_objective
        memo_for(state).landmark_version += 1

        for _ in range(2):
            during = planner.select(state, [])
            self.assertIs(during.objective, initial)
            self.assertIsNone(during.objective_trigger)
        self.assertEqual([(r["trigger"], r["source"]) for r in rows], [("initial", "rule")])

        release.set()
        _wait_worker(planner)
        adopted = planner.select(state, [])
        self.assertEqual(adopted.objective_source, "llm")
        self.assertEqual(adopted.objective.goal_id, "upgrade_tools")
        self.assertIsNone(adopted.objective_trigger)
        self.assertEqual([(r["trigger"], r["source"]) for r in rows], [("initial", "rule"), ("initial", "llm")])
        self.assertTrue(rows[-1]["adopted"])
        self.assertEqual(planner.select(state, []).objective_trigger, "landmark_opportunity")

    def test_landmark_on_boundary_with_unpolled_result_does_not_replace_it(self) -> None:
        planner, state, rows, release = self._start_pending_objective()
        release.set()
        _wait_worker(planner)
        memo_for(state).landmark_version += 1

        self.assertEqual(planner.select(state, []).objective_source, "llm")
        self.assertEqual(rows[-1]["source"], "llm")
        self.assertEqual(planner.select(state, []).objective_trigger, "landmark_opportunity")

    def test_timeout_boundary_keeps_landmark_deferred_until_next_select(self) -> None:
        planner, state, rows, _ = self._start_pending_objective()
        memo_for(state).landmark_version += 1
        self.clock.advance(state.config.model_timeout_s + 1.0)

        self.assertIsNone(planner.select(state, []).objective_trigger)
        self.assertEqual(rows[-1]["source"], "llm_fallback_rule")
        self.assertIn("timeout", rows[-1]["errors"][0])
        self.assertEqual(planner.select(state, []).objective_trigger, "landmark_opportunity")

    def test_state_changes_still_invalidate_pending_objective_with_landmark_deferred(self) -> None:
        for reason in ("respawn", "day_night_changed", "safe_mode"):
            with self.subTest(reason=reason):
                planner, state, rows, release = self._start_pending_objective()
                memo_for(state).landmark_version += 1
                planner.select(state, [])
                if reason == "respawn":
                    state._record_death(mono_ts=self.clock())
                elif reason == "day_night_changed":
                    state.set_status({**state.st, "is_day": False})
                else:
                    state.safe_mode_until = time.monotonic() + 60.0

                selected = planner.select(state, [])
                release.set()
                _wait_worker(planner)
                self.assertNotEqual(selected.objective_source, "llm")
                self.assertEqual(
                    [error for row in rows if row["source"] == "llm_fallback_rule" for error in row["errors"]],
                    [f"异步结果因状态突变作废: {reason}"],
                )
                if reason == "safe_mode":
                    self.assertIsNone(selected.objective_trigger)
                    state.safe_mode_until = 0.0
                    self.assertEqual(planner.select(state, []).objective_trigger, "landmark_opportunity")
                else:
                    self.assertEqual(selected.objective_trigger, reason)
