"""Review model objectives against the current state at the next skill boundary."""
from __future__ import annotations

import json
import threading
import time
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.goals import GOAL_MAP
from mcagent.planner import llm as llm_mod
from mcagent.planner.llm import LLMClient
from mcagent.skills import base as skill_base, make
from tests.test_strategy_convergence import FakeClock, _fresh_state, _ok_json, _wait_worker

_LEDGER = tuple(GOAL_MAP[gid] for gid in (
    "prep_wood", "prep_wooden_pickaxe", "mine_stone", "upgrade_tools", "prep_furnace", "smelt_iron", "plant_seed",
))


class AsyncObjectiveRevalidationTests(unittest.TestCase):
    def setUp(self) -> None:
        for reset in (llm_mod._reset_semaphores, reset_world_memo, skill_base._COOLDOWN.clear):
            reset()
            self.addCleanup(reset)
        self.clock = FakeClock()
        with patch("mcagent.loop.auditor.git_provenance", return_value={}):
            self.observer = SoakObserver(self.enterContext(TemporaryDirectory()), ledger=_LEDGER)

    def _start(self, goal_id: str, *, is_day: bool = True):
        state = _fresh_state(
            is_day=is_day, time_of_day=6000 if is_day else 12550, pos=[123.5, 42.0, -456.5], on_ground=True,
        )
        state.set_inventory({"items": [
            {"name": name, "count": count} for name, count in {
                "stone_pickaxe": 1, "stone_sword": 1, "furnace": 1, "coal": 4,
                "cooked_beef": 6, "oak_planks": 8, "wheat_seeds": 2, "raw_iron": 6,
            }.items()
        ]})
        entered, release = threading.Event(), threading.Event()

        def poster(*_args):
            entered.set()
            if not release.wait(timeout=5.0):
                raise AssertionError("未释放异步目标响应")
            return _ok_json({"goal_id": goal_id, "budget_s": 240, "why": "测试异步目标"})

        planner = CampaignPlanner(
            strategy="llm", ledger=_LEDGER, require_iron=False, clock=self.clock,
            llm=LLMClient(key="k", fast_proxy="", poster=poster, clock=self.clock, log=None),
            on_objective_telemetry=self.observer.on_objective_decision,
        )
        planner.rules.completed_advancements.add("minecraft:story/mine_stone")
        self.addCleanup(_wait_worker, planner)
        self.addCleanup(release.set)
        self.assertEqual(planner.select(state, []).objective_source, "rule")
        self.assertTrue(entered.wait(timeout=3.0))
        return planner, state, release

    def _assert_adopted(self, decision, goal_id: str, *reasons: str) -> None:
        self.assertEqual((decision.objective_source, decision.objective.goal_id), ("llm", goal_id))
        row = json.loads(self.observer.timeline_path.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual((row["trigger"], row["source"], row["goal_id"], row["adopted"]),
                         ("initial", "llm", goal_id, True))
        self.assertEqual(row["revalidated_for"], list(reasons))
        self.assertFalse(any(r["source"] == "llm_fallback_rule" for r in self.observer.objective_decisions))

    def _assert_rejected(self, decision, error: str, *reasons: str) -> None:
        self.assertEqual(decision.objective_source, "rule")
        rejected, = (row for row in self.observer.objective_decisions if row["source"] == "llm_fallback_rule")
        self.assertFalse(rejected["adopted"])
        self.assertIn(error, rejected["errors"][0])
        self.assertEqual(rejected["revalidated_for"], list(reasons))

    def test_in_flight_at_dusk_keeps_rule_goal_until_safe_reply_arrives(self) -> None:
        planner, state, release = self._start("smelt_iron")
        state.set_status({**state.st, "is_day": False, "time_of_day": 12550})
        at_dusk = planner.select(state, [])
        self.assertEqual((at_dusk.objective_trigger, at_dusk.objective_source), ("day_night_changed", "rule"))
        release.set()
        _wait_worker(planner)
        self._assert_adopted(planner.select(state, []), "smelt_iron", "day_night_changed")

    def test_reply_finishing_during_dusk_rule_selection_is_not_overwritten(self) -> None:
        planner, state, release = self._start("smelt_iron")
        state.set_status({**state.st, "is_day": False, "time_of_day": 12550})
        pick_rule = planner._strategy.rule_objective

        def finish_before_dispatch(*args, **kwargs):
            release.set()
            _wait_worker(planner)
            return pick_rule(*args, **kwargs)

        with patch.object(planner._strategy, "rule_objective", side_effect=finish_before_dispatch):
            self.assertEqual(planner.select(state, []).objective_source, "rule")
        self._assert_adopted(planner.select(state, []), "smelt_iron", "day_night_changed")

    def test_late_surface_reply_at_dawn_is_adopted_on_the_flip(self) -> None:
        planner, state, release = self._start("plant_seed", is_day=False)
        self.clock.advance(state.config.model_timeout_s + 1.0)
        release.set()
        _wait_worker(planner)
        state.set_status({**state.st, "is_day": True, "time_of_day": 23600})
        decision = planner.select(state, [])
        self.assertEqual(decision.objective_trigger, "day_night_changed")
        self._assert_adopted(decision, "plant_seed", "day_night_changed", "timeout")

    def test_ready_surface_reply_at_dusk_is_rejected_even_if_shelter_window_has_not_started(self) -> None:
        planner, state, release = self._start("plant_seed")
        release.set()
        _wait_worker(planner)
        state.set_status({**state.st, "is_day": False, "time_of_day": 12550})
        self._assert_rejected(planner.select(state, []), "当前夜间行动风险过高", "day_night_changed")

    def test_late_reply_at_night_checks_risk_without_a_flip(self) -> None:
        planner, state, release = self._start("plant_seed", is_day=False)
        self.clock.advance(state.config.model_timeout_s + 1.0)
        release.set()
        _wait_worker(planner)
        state.set_status({**state.st, "time_of_day": 16000})
        self._assert_rejected(planner.select(state, []), "当前夜间行动风险过高", "timeout")

    def test_late_reply_rechecks_whether_the_skill_can_still_start(self) -> None:
        planner, state, release = self._start("plant_seed")
        self.clock.advance(state.config.model_timeout_s + 1.0)
        skill = make("plant_seed", **GOAL_MAP["plant_seed"].args_dict)
        skill_base._COOLDOWN[skill.cooldown_key(state)] = time.time() + 60.0
        release.set()
        _wait_worker(planner)
        self._assert_rejected(planner.select(state, []), "无法展开出可启动技能", "timeout")

    def test_reply_arriving_after_the_expired_boundary_is_not_reused(self) -> None:
        planner, state, release = self._start("smelt_iron")
        self.clock.advance(state.config.model_timeout_s + 1.0)
        self.assertEqual(planner.select(state, []).objective_source, "rule")
        release.set()
        _wait_worker(planner)
        self.assertEqual(planner.select(state, []).objective_source, "rule")
        rejected, = (row for row in self.observer.objective_decisions if row["source"] == "llm_fallback_rule")
        self.assertIn("timeout", rejected["errors"][0])
        self.assertFalse(any(row["source"] == "llm" for row in self.observer.objective_decisions))
