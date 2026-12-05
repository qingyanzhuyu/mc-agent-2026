"""C-1565：边界上同步等模型选目标、候选过滤/证据、3 分钟粘性与每小时调用上限（verified: offline）。

时序一律用 `FakeClock` + `threading.Event` 控制；等待上限通过 `RuntimeConfig.model_objective_wait_s`
调小，不写依赖真实秒数的断言。
"""
from __future__ import annotations

import json
import threading
import time
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.context import key_stock_line, prepare_llm_candidates
from mcagent.loop.goals import GOAL_MAP
from mcagent.planner import llm as llm_mod
from mcagent.planner.llm import LLMClient
from mcagent.planner.objective import ObjectiveCandidate, format_objective_candidate_line
from mcagent.runtime import RuntimeConfig, State
from mcagent.skills import base as skill_base, make
from tests.test_strategy_convergence import FakeClock, _ok_json, _wait_worker

_LEDGER = tuple(GOAL_MAP[gid] for gid in (
    "prep_wood", "prep_wooden_pickaxe", "mine_stone", "upgrade_tools", "prep_furnace",
    "smelt_iron", "iron_tools", "obtain_armor", "plant_seed",
))


def _state(*, wait_s: float = 0.3) -> State:
    cfg = replace(RuntimeConfig(), model_timeout_s=8.0, model_min_interval_s=0.001,
                  model_objective_wait_s=wait_s)
    state = State(cfg)
    state.set_status({
        "ready": True, "alive": True, "health": 20, "food": 20, "is_day": True,
        "dimension": "overworld", "pos": [123.5, 42.0, -456.5], "on_ground": True,
    })
    state.set_inventory({"items": [
        {"name": name, "count": count} for name, count in {
            "stone_pickaxe": 1, "stone_sword": 1, "furnace": 1, "coal": 4,
            "cooked_beef": 6, "oak_planks": 8, "wheat_seeds": 2, "raw_iron": 6,
        }.items()
    ]})
    return state


class LlmObjectiveSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        for reset in (llm_mod._reset_semaphores, reset_world_memo, skill_base._COOLDOWN.clear):
            reset()
            self.addCleanup(reset)
        self.clock = FakeClock()
        with patch("mcagent.loop.auditor.git_provenance", return_value={}):
            self.observer = SoakObserver(self.enterContext(TemporaryDirectory()), ledger=_LEDGER)

    def _planner(self, poster, *, wait_s: float = 0.3) -> tuple[CampaignPlanner, State]:
        state = _state(wait_s=wait_s)
        planner = CampaignPlanner(
            strategy="llm", ledger=_LEDGER, require_iron=False, clock=self.clock,
            llm=LLMClient(key="k", fast_proxy="", poster=poster, clock=self.clock, log=None),
            on_objective_telemetry=self.observer.on_objective_decision,
        )
        planner.rules.completed_advancements.add("minecraft:story/mine_stone")
        self.addCleanup(_wait_worker, planner)
        return planner, state

    def test_initial_waits_for_model_and_adopts(self) -> None:
        prompts: list[str] = []

        def poster(_url, _headers, data, _timeout, _proxy):
            prompts.append(json.loads(data)["messages"][-1]["content"])
            return _ok_json({"goal_id": "plant_seed", "budget_s": 240, "why": "先拿种植分"})

        planner, state = self._planner(poster)
        decision = planner.select(state, [])
        self.assertEqual((decision.objective_source, decision.objective.goal_id), ("llm", "plant_seed"))
        self.assertIn("物资=", prompts[0])
        adopted = [r for r in self.observer.objective_decisions if r["source"] == "llm" and r["adopted"]]
        self.assertEqual(len(adopted), 1)
        self.assertEqual((adopted[0]["trigger"], adopted[0]["goal_id"]), ("initial", "plant_seed"))
        self.assertEqual(adopted[0]["prompt_tokens"], 180)
        self.assertNotIn("llm_fallback_rule", [r["source"] for r in self.observer.objective_decisions])

    def test_invalid_goal_uses_one_short_model_call_then_falls_back(self) -> None:
        requests: list[dict] = []

        def poster(_url, _headers, data, _timeout, _proxy):
            requests.append(json.loads(data))
            return _ok_json({"goal_id": "not_on_the_menu", "why": "不合法"})

        planner, state = self._planner(poster)
        self.assertEqual(planner.select(state, []).objective_source, "rule")
        self.assertEqual(len(requests), 1)
        self.assertLessEqual(requests[0]["max_tokens"], 64)

    def test_wait_cap_falls_back_to_rule_and_discards_expired_reply(self) -> None:
        release = threading.Event()

        def poster(*_args):
            release.wait(timeout=3.0)
            return _ok_json({"goal_id": "plant_seed", "budget_s": 240, "why": "迟到"})

        planner, state = self._planner(poster, wait_s=0.05)
        decision = planner.select(state, [])
        self.assertEqual(decision.objective_source, "rule")
        self.clock.advance(state.config.model_timeout_s + 1.0)
        self.assertEqual(planner.select(state, []).objective_source, "rule")
        fallback = [r for r in self.observer.objective_decisions if r["source"] == "llm_fallback_rule"]
        self.assertEqual(len(fallback), 1)
        self.assertIn("timeout", fallback[0]["errors"][0])
        release.set()
        _wait_worker(planner)
        self.assertEqual(planner.select(state, []).objective_source, "rule")

    def test_model_goal_sticks_and_no_tactical_skill_reasks_model(self) -> None:
        calls = {"n": 0}

        def poster(_url, _headers, _data, _timeout, _proxy):
            calls["n"] += 1
            return _ok_json({"goal_id": "plant_seed", "budget_s": 240, "why": "种植"})

        planner, state = self._planner(poster)
        first = planner.select(state, [])
        self.assertEqual((first.objective_source, first.objective.goal_id), ("llm", "plant_seed"))
        skill = make("plant_seed", **GOAL_MAP["plant_seed"].args_dict)
        skill_base._COOLDOWN[skill.cooldown_key(state)] = time.time() + 3600.0  # 冷却中，确保展开失败
        self.clock.advance(5.0)

        decision = planner.select(state, [])
        self.assertEqual((decision.objective_source, decision.objective.goal_id), ("llm", "plant_seed"))
        self.assertGreaterEqual(calls["n"], 2, "no_tactical_skill 应先重新问模型，而不是直接换规则目标")
        self.assertTrue(planner._strategy.llm_objective_held(state, self.clock()))

        # 粘性期内规则触发（周期复核/超预算）不得替换模型目标。
        before = planner.current_objective
        self.assertFalse(planner._strategy._switch_objective(
            state, trigger="periodic_review", old_outcome="switched", failure_kind="none", now=self.clock(),
        ))
        self.assertIs(planner.current_objective, before)

        self.clock.advance(200.0)
        self.assertFalse(planner._strategy.llm_objective_held(state, self.clock()))

    def test_hourly_call_cap_falls_back_to_rule(self) -> None:
        calls = {"n": 0}

        def poster(*_args):
            calls["n"] += 1
            return _ok_json({"goal_id": "plant_seed", "budget_s": 240, "why": "种植"})

        planner, state = self._planner(poster)
        now = self.clock()
        for i in range(60):
            planner._strategy.note_objective_ask(now - 3590.0 + i * 0.001)
        decision = planner.select(state, [])
        self.assertEqual(decision.objective_source, "rule")
        self.assertEqual(calls["n"], 0, "额度用尽后不得再调用模型")
        self.clock.advance(3601.0)
        self.assertTrue(planner._strategy.objective_ask_allowed(state, self.clock()))


class LlmCandidateMenuTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        self.state = State()
        self.state.set_status({
            "ready": True, "alive": True, "health": 20, "food": 20, "is_day": True,
            "dimension": "overworld", "pos": [0.5, 64.0, 0.5], "on_ground": True,
        })
        self.state.set_inventory({"items": [{"name": "obsidian", "count": 10}, {"name": "oak_log", "count": 4}]})

    def test_filter_drops_achieved_and_environment_retry_then_attaches_evidence(self) -> None:
        wood = GOAL_MAP["prep_wood"]
        candidates = (
            ObjectiveCandidate("prep_wood", wood.title, 0, 30.0, True),
            ObjectiveCandidate("mine_stone", "采石", 5, 20.0, True, env_retry=True),
            ObjectiveCandidate("enter_the_nether", "下界", 30, 90.0, True, success_rate=0.5),
        )
        kept = prepare_llm_candidates(
            candidates, state=self.state, ledger=(wood, GOAL_MAP["enter_the_nether"]),
            completed_advs={"minecraft:story/wood"}, goal_failures={"enter_the_nether": "门框没挖成"},
        )
        self.assertEqual([c.goal_id for c in kept], ["enter_the_nether"])
        self.assertEqual(kept[0].last_failure, "门框没挖成")
        self.assertIn("黑曜石10/10", kept[0].stock_note)
        line = format_objective_candidate_line(kept[0])
        self.assertIn("本号成功率0.50", line)
        self.assertIn("物资=", line)
        self.assertIn("最近失败=门框没挖成", line)

    def test_stock_line_reports_pick_food_and_blocks(self) -> None:
        self.state.set_inventory({"items": [
            {"name": "iron_pickaxe", "count": 1}, {"name": "cobblestone", "count": 12},
            {"name": "cooked_beef", "count": 3}, {"name": "flint_and_steel", "count": 1},
            {"name": "obsidian", "count": 10},
        ]})
        line = key_stock_line(self.state)
        self.assertIn("黑曜石10/10", line)
        self.assertIn("火有", line)
        self.assertIn("块12", line)
        self.assertIn("铁镐", line)
