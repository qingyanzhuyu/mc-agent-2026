"""战略层异步预取、八类换目标触发时机、多技能单次调用与遥测单测（verified: offline）。

硬约束：
- 异步时序一律通过 `threading.Event` 与可注入假时钟 `FakeClock` 控制，不使用 `time.sleep`；
- 不写依赖操作系统时钟精度的断言（兼容 Windows GBK 复核）；
- 文件读写显式指定 `encoding="utf-8"`。
"""
from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mcagent.loop import (
    GOAL_MAP,
    CampaignPlanner,
    LoopConfig,
    MainLoop,
    RulePlanner,
    SoakObserver,
    reset_world_memo,
)
from mcagent.loop import __main__ as loop_main
from mcagent.loop.goals import GoalSpec
from mcagent.loop.reserve import ReservationBook
from mcagent.planner import llm as llm_mod
from mcagent.planner import skill_choice
from mcagent.planner.llm import LLMClient, LLMError
from mcagent.runtime import EnvBlocked, RuntimeConfig, State
from mcagent.skills import REGISTRY, Param, Skill
from mcagent.skills import base as skill_base
from mcagent.skills.base import rec
from mcagent.skills.testing import CountingExecutor
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class FakeClock:
    def __init__(self, initial: float = 1000.0) -> None:
        self.t = initial

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


def _ok_json(obj: dict, prompt_tokens: int = 210, completion_tokens: int = 25) -> tuple[int, str]:
    return 200, json.dumps({
        "choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }, ensure_ascii=False)


class RescueSkill(Skill):
    name = "emergency_camp"
    description = "战术层无技能时的兜底驻扎技能"
    params = {" radius_check": Param(int, default=1, min=1, max=3)} if False else {"steps": Param(int, default=1, min=1, max=3)}
    goal = "rescue:camp"
    verified = "offline"

    def run(self, ex, state):
        yield rec("noop")


class RuntimeToggleSkill(Skill):
    name = "toggle_gate_skill"
    description = "可由测试开关动态控制受阻的技能"
    goal = "test:toggle"
    verified = "offline"
    is_blocked = False

    @classmethod
    def blocked(cls, state: State) -> str:
        return "测试门禁开启" if cls.is_blocked else ""

    def run(self, ex, state):
        yield rec("noop")


class ObjectiveStrategyAsyncAndTriggersTests(unittest.TestCase):
    _FIXTURE_LEDGER = (
        GOAL_MAP["prep_wood"],
        GOAL_MAP["prep_wooden_pickaxe"],
        GOAL_MAP["mine_stone"],
        GOAL_MAP["upgrade_tools"],
        GOAL_MAP["prep_furnace"],
        GOAL_MAP["smelt_iron"],
        GOAL_MAP["iron_tools"],
    )

    def setUp(self) -> None:
        llm_mod._reset_semaphores()
        skill_base._COOLDOWN.clear()
        reset_world_memo()
        RuntimeToggleSkill.is_blocked = False
        self.clock = FakeClock()

    def tearDown(self) -> None:
        llm_mod._reset_semaphores()
        skill_base._COOLDOWN.clear()
        RuntimeToggleSkill.is_blocked = False

    def _fresh_state(self, **st_overrides) -> State:
        cfg = replace(RuntimeConfig(), model_timeout_s=8.0, model_min_interval_s=0.0,
                      model_objective_wait_s=0.05)
        state = State(cfg)
        base = {"ready": True, "alive": True, "health": 20, "food": 20, "is_day": True, "pos": [0.5, 64.0, 0.5]}
        base.update(st_overrides)
        state.set_status(base)
        state.set_inventory({"items": []})
        return state

    def _wait_worker(self, planner: CampaignPlanner) -> None:
        assert planner.scheduler is not None
        worker = planner.scheduler._worker
        if worker is not None:
            worker.join(timeout=3.0)
            self.assertFalse(worker.is_alive(), "后台规划线程未在预期事件释放后退出")

    def test_empty_initial_retries_only_emit_at_backoff_boundaries(self) -> None:
        state = self._fresh_state()
        rows: list[dict] = []
        planner = CampaignPlanner(
            strategy="llm", llm=LLMClient(key="k", fast_proxy="", clock=self.clock, log=None),
            ledger=(GOAL_MAP["prep_wood"],), clock=self.clock, on_objective_telemetry=rows.append,
        )
        with (
            patch.object(planner._strategy, "rule_objective", return_value=None) as rule_objective,
            patch("mcagent.loop.strategy_async.dispatch_async_objective") as dispatch,
        ):
            triggers = []
            for _ in range(10):
                decision = planner.select(state, [])
                triggers.append(decision.objective_trigger)
                self.assertEqual(decision.skill.name, "gather_wood")  # 战术兜底不随战略退避
                self.clock.advance(0.5)
            self.assertEqual(triggers, ["initial"] + [None] * 9)
            rule_objective.assert_called_once()
            dispatch.assert_called_once()
            self.assertEqual([(row["trigger"], row["goal_id"]) for row in rows], [("initial", None)])

            # 到期重新评估并记录空选，然后进入下一档退避。
            self.assertEqual(planner.select(state, []).objective_trigger, "initial")
            self.assertIsNone(planner.select(state, []).objective_trigger)
            self.assertEqual(rule_objective.call_count, 2)
            self.assertEqual([(row["trigger"], row["goal_id"]) for row in rows], [("initial", None)] * 2)

        self.clock.advance(15.0)
        recovered = planner.select(state, [])
        self.assertEqual(recovered.objective.goal_id, "prep_wood")
        self.assertEqual(recovered.objective_trigger, "initial")
        self.assertEqual([(row["trigger"], row["goal_id"]) for row in rows],
                         [("initial", None), ("initial", None), ("initial", "prep_wood")])

    def test_landmark_wakes_empty_strategy_during_initial_backoff(self) -> None:
        state = self._fresh_state()
        rows: list[dict] = []
        planner = CampaignPlanner(
            ledger=(GOAL_MAP["prep_wood"],), clock=self.clock, on_objective_telemetry=rows.append,
        )
        with patch.object(planner._strategy, "rule_objective", return_value=None):
            self.assertIsNone(planner.select(state, []).objective)

        memo_for(state).landmark_version += 1
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, "prep_wood")
        self.assertEqual(decision.objective_trigger, "landmark_opportunity")
        self.assertEqual([row["trigger"] for row in rows], ["initial", "landmark_opportunity"])

    def test_timeout_and_exception_never_block_select_and_return_rule_objective(self) -> None:
        state = self._fresh_state()
        entered = threading.Event()
        release = threading.Event()

        def blocking_poster(url, headers, data, timeout, proxy):
            entered.set()
            release.wait(timeout=3.0)
            self.clock.advance(0.1)
            return _ok_json({"goal_id": "mine_stone", "budget_s": 120, "why": "迟到且已超时"})

        llm = LLMClient(key="k", fast_proxy="", poster=blocking_poster, clock=self.clock, log=None)
        telemetry_rows: list[dict] = []
        planner = CampaignPlanner(
            mode="campaign",
            strategy="llm",
            llm=llm,
            ledger=self._FIXTURE_LEDGER,
            min_verified="offline",
            clock=self.clock,
            on_objective_telemetry=telemetry_rows.append,
        )

        # 第 1 拍：后台线程卡在 release 上，select() 不等待，立即返回规则 Objective (upgrade_tools)
        dec1 = planner.select(state, [])
        self.assertTrue(entered.wait(timeout=2.0))
        self.assertIsNotNone(dec1.objective)
        assert dec1.objective is not None
        self.assertEqual((dec1.objective.goal_id, dec1.objective.source), ("upgrade_tools", "rule"))
        self.assertEqual(dec1.skill.name, "gather_wood")

        # 推进假时钟越过 model_timeout_s (8s)：后台仍未完成，select() 立即超时回退，保持规则 Objective
        self.clock.advance(9.0)
        dec2 = planner.select(state, [])
        assert dec2.objective is not None
        self.assertEqual((dec2.objective.goal_id, dec2.objective.source), ("upgrade_tools", "rule"))
        self.assertTrue(any(r["source"] == "llm_fallback_rule" and not r["adopted"] for r in telemetry_rows))

        # 释放迟到线程：结果已过 deadline，后续边界绝不采纳 "mine_stone"
        release.set()
        self._wait_worker(planner)
        dec3 = planner.select(state, [])
        assert dec3.objective is not None
        self.assertEqual((dec3.objective.goal_id, dec3.objective.source), ("upgrade_tools", "rule"))

        # 模型抛错分支：select() 同样不阻塞、保持规则 Objective
        err_llm = LLMClient(
            key="k",
            fast_proxy="",
            poster=lambda *a: (_ for _ in ()).throw(LLMError("gateway down", kind="net")),
            clock=self.clock,
            log=None,
        )
        err_rows: list[dict] = []
        err_planner = CampaignPlanner(
            mode="campaign",
            strategy="llm",
            llm=err_llm,
            ledger=self._FIXTURE_LEDGER,
            min_verified="offline",
            clock=self.clock,
            on_objective_telemetry=err_rows.append,
        )
        with patch("mcagent.planner.llm.time.sleep"):
            d_err1 = err_planner.select(state, [])
            self._wait_worker(err_planner)
            d_err2 = err_planner.select(state, [])
        assert d_err1.objective is not None and d_err2.objective is not None
        self.assertEqual((d_err1.objective.source, d_err2.objective.source), ("rule", "rule"))
        self.assertTrue(any(r["source"] == "llm_fallback_rule" and not r["adopted"] for r in err_rows))

    def test_delayed_result_adopted_at_next_boundary_and_stale_result_discarded(self) -> None:
        state = self._fresh_state()
        entered = threading.Event()
        release = threading.Event()

        def controlled_poster(url, headers, data, timeout, proxy):
            entered.set()
            release.wait(timeout=3.0)
            return _ok_json({"goal_id": "mine_stone", "budget_s": 135, "why": "先稳拿圆石分"})

        llm = LLMClient(key="k", fast_proxy="", poster=controlled_poster, clock=self.clock, log=None)
        rows: list[dict] = []
        planner = CampaignPlanner(
            mode="campaign",
            strategy="llm",
            llm=llm,
            ledger=self._FIXTURE_LEDGER,
            min_verified="offline",
            clock=self.clock,
            on_objective_telemetry=rows.append,
        )

        # 边界 1：尚未返回 -> 立即用规则 upgrade_tools
        d1 = planner.select(state, [])
        self.assertTrue(entered.wait(timeout=2.0))
        assert d1.objective is not None
        self.assertEqual((d1.objective.goal_id, d1.objective.source), ("upgrade_tools", "rule"))

        # 技能 1 执行期间模型在 deadline 内返回 -> 下一边界采纳替换！
        self.clock.advance(1.5)
        release.set()
        self._wait_worker(planner)

        d2 = planner.select(state, [])
        assert d2.objective is not None
        self.assertEqual((d2.objective.goal_id, d2.objective.source, d2.objective.budget_s), ("mine_stone", "llm", 135.0))
        adopted_rows = [r for r in rows if r["source"] == "llm" and r["adopted"]]
        self.assertEqual(len(adopted_rows), 1)
        self.assertEqual(adopted_rows[0]["replaced_goal_id"], "upgrade_tools")

        # 过期场景 A：模型在思考 prep_wood 期间，当前技能已经把原木砍完使 prep_wood 达成 -> 下一边界校验丢弃
        state_stale = self._fresh_state()
        entered2 = threading.Event()
        release2 = threading.Event()

        def stale_goal_poster(*_a):
            entered2.set()
            release2.wait(timeout=3.0)
            return _ok_json({"goal_id": "prep_wood", "budget_s": 90, "why": "去砍树"})

        llm_stale = LLMClient(key="k", fast_proxy="", poster=stale_goal_poster, clock=self.clock, log=None)
        stale_rows: list[dict] = []
        p_stale = CampaignPlanner(
            mode="campaign", strategy="llm", llm=llm_stale, ledger=self._FIXTURE_LEDGER, min_verified="offline",
            clock=self.clock, on_objective_telemetry=stale_rows.append,
        )
        p_stale.select(state_stale, [])
        self.assertTrue(entered2.wait(timeout=2.0))
        # 技能执行完，背包已有 4 块原木（prep_wood 已达成！）
        state_stale.set_inventory({"items": [{"name": "oak_log", "count": 4, "slot": 0}]})
        release2.set()
        self._wait_worker(p_stale)

        d_after = p_stale.select(state_stale, [])
        assert d_after.objective is not None
        self.assertNotEqual(d_after.objective.goal_id, "prep_wood")
        self.assertTrue(any(r["source"] == "llm_fallback_rule" and not r["adopted"] for r in stale_rows))

        # 过期场景 B：后台请求尚未返回时发生死亡重生 -> 世代作废，迟到旧目标绝不覆盖重生后的新目标
        state_die = self._fresh_state()
        entered3 = threading.Event()
        release3 = threading.Event()
        respawn_calls = {"n": 0}

        def respawn_race_poster(*_a):
            respawn_calls["n"] += 1
            if respawn_calls["n"] == 1:
                entered3.set()
                release3.wait(timeout=3.0)
                return _ok_json({"goal_id": "prep_wood", "budget_s": 90, "why": "死前旧目标"})
            return _ok_json({"goal_id": "mine_stone", "budget_s": 150, "why": "重生后新目标"})

        llm_die = LLMClient(key="k", fast_proxy="", poster=respawn_race_poster, clock=self.clock, log=None)
        die_rows: list[dict] = []
        p_die = CampaignPlanner(
            mode="campaign", strategy="llm", llm=llm_die, ledger=self._FIXTURE_LEDGER, min_verified="offline",
            clock=self.clock, on_objective_telemetry=die_rows.append,
        )
        p_die.select(state_die, [])
        self.assertTrue(entered3.wait(timeout=2.0))
        state_die._record_death(mono_ts=self.clock())
        p_die.select(state_die, [])  # 触发 respawn -> invalidate 旧世代
        release3.set()
        self._wait_worker(p_die)
        d_post_die = p_die.select(state_die, [])
        assert d_post_die.objective is not None
        self.assertNotEqual(d_post_die.objective.source, "llm")
        self.assertTrue(any(not r["adopted"] and r["source"] == "llm_fallback_rule" for r in die_rows))

    def test_all_eight_triggers_covered_one_by_one(self) -> None:
        calls: list[str] = []

        def make_planner(ledger=None, registry=None, review_s: float = 600.0):
            calls.clear()
            rows: list[dict] = []

            def poster(url, headers, data, timeout, proxy):
                user_text = json.loads(data)["messages"][-1]["content"]
                calls.append(user_text)
                menu_section = user_text.split("可选目标", 1)[1] if "可选目标" in user_text else user_text
                if "- toggle_goal:" in menu_section:
                    gid = "toggle_goal"
                elif "- mine_stone:" in menu_section:
                    gid = "mine_stone"
                else:
                    gid = "upgrade_tools"
                return _ok_json({"goal_id": gid, "budget_s": 120, "why": "测试响应"})

            llm = LLMClient(key="k", fast_proxy="", poster=poster, clock=self.clock, log=None)
            kw = dict(
                mode="campaign",
                strategy="llm",
                llm=llm,
                ledger=self._FIXTURE_LEDGER if ledger is None else ledger,
                min_verified="offline",
                review_interval_s=review_s,
                clock=self.clock,
                on_objective_telemetry=rows.append,
            )
            if registry is not None:
                kw["registry"] = registry
            return CampaignPlanner(**kw), rows

        # 触发器 1：当前目标已达成（goal_achieved）
        st1 = self._fresh_state()
        p1, rows1 = make_planner()
        p1.select(st1, [])
        self._wait_worker(p1)
        p1.select(st1, [])  # 采纳 mine_stone
        self.assertEqual(len(calls), 1)
        st1.set_inventory({"items": [
            {"name": "wooden_pickaxe", "count": 1, "slot": 0},
            {"name": "cobblestone", "count": 4, "slot": 1},
        ]})
        p1.select(st1, [])
        self._wait_worker(p1)
        self.assertEqual(len(calls), 2)
        self.assertIn("goal_achieved", [r["trigger"] for r in rows1])

        # 触发器 2：目标链被环境挂起（env_blocked）
        st2 = self._fresh_state()
        p2, rows2 = make_planner()
        p2.select(st2, [])
        self._wait_worker(p2)
        p2.select(st2, [])
        self.assertEqual(len(calls), 1)
        p2.record_environment_block(
            REGISTRY["gather_wood"](count=3),
            EnvBlocked("无树", missing_predicate="wood", searched_volume="r16", wake_on="chunk_moved"),
            st2,
        )
        # C-1565：模型目标粘性期内首次环境阻塞不换，连续第二次才交给模型改选。
        p2.select(st2, [])
        p2.select(st2, [])
        self._wait_worker(p2)
        self.assertIn("env_blocked", [r["trigger"] for r in rows2])

        # 触发器 3：超出 budget_s（budget_exceeded）
        st3 = self._fresh_state()
        p3, rows3 = make_planner(review_s=3600.0)
        p3.select(st3, [])
        self._wait_worker(p3)
        attempt = p3.select(st3, [])  # 采纳 mine_stone，推进其前置步骤
        self.assertEqual(len(calls), 1)
        # 模型目标有 3 分钟粘性；跨过粘性期后超预算才会触发换目标。
        self.clock.advance(181.0)
        p3.record_skill_outcome(attempt.skill.name, ok=False, elapsed_s=181.0)
        p3.select(st3, [])
        self._wait_worker(p3)
        self.assertEqual(len(calls), 2)
        self.assertIn("budget_exceeded", [r["trigger"] for r in rows3])

        # 触发器 4：连续失败达到台账 max_fails_per_ep（中间穿插 scout_island 成功也不清空连败）
        fragile = GoalSpec(
            id="fragile_goal", title="易败目标", tier="T1", score=25,
            skill="gather_wood", skill_args=(("count", 3),), max_fails_per_ep=2, budget_s=300.0, stage="graduated",
        )
        st4 = self._fresh_state()
        p4, rows4 = make_planner(ledger=(fragile, GOAL_MAP["prep_wood"], GOAL_MAP["prep_wooden_pickaxe"], GOAL_MAP["mine_stone"]))
        p4.select(st4, [])  # 规则首选 fragile_goal
        self._wait_worker(p4)
        p4.set_objective(p4.rule_objective(st4))
        self.assertEqual(p4.current_objective.goal_id, "fragile_goal")
        self.assertEqual(p4.select(st4, []).skill.name, "gather_wood")
        p4.record_skill_outcome("gather_wood", ok=False, elapsed_s=5.0)
        p4.record_skill_outcome("scout_island", ok=True, elapsed_s=3.0)  # 外迁成功不应重置目标连败
        p4.select(st4, [])
        self.assertNotIn("max_fails_reached", [r["trigger"] for r in rows4])
        p4.record_skill_outcome("gather_wood", ok=False, elapsed_s=5.0)
        p4.select(st4, [])
        self._wait_worker(p4)
        self.assertIn("max_fails_reached", [r["trigger"] for r in rows4])

        # 触发器 5：死亡重生（State.deaths 增加）
        st5 = self._fresh_state()
        p5, rows5 = make_planner()
        p5.select(st5, [])
        self._wait_worker(p5)
        p5.select(st5, [])
        self.assertEqual(len(calls), 1)
        st5._record_death(mono_ts=self.clock())
        p5.select(st5, [])
        self._wait_worker(p5)
        self.assertEqual(len(calls), 2)
        self.assertIn("respawn", [r["trigger"] for r in rows5])

        # 触发器 6：昼夜切换（day_night_changed）
        st6 = self._fresh_state(is_day=True)
        p6, rows6 = make_planner()
        p6.select(st6, [])
        self._wait_worker(p6)
        p6.select(st6, [])
        self.assertEqual(len(calls), 1)
        st6.set_status({**st6.st, "is_day": False})
        p6.select(st6, [])
        self._wait_worker(p6)
        self.assertEqual(len(calls), 2)
        self.assertIn("day_night_changed", [r["trigger"] for r in rows6])

        # 触发器 7：每 600 秒例行复核（periodic_review）
        st7 = self._fresh_state()
        p7, rows7 = make_planner(review_s=600.0)
        p7.select(st7, [])
        self._wait_worker(p7)
        # 批一个长预算 1200s 以单独触发 600s 复核而非超时
        from mcagent.planner.objective import Objective
        p7.set_objective(Objective("mine_stone", 1200.0, "长预算", "llm", self.clock()), now=self.clock())
        self.clock.advance(599.0)
        p7.select(st7, [])
        self.assertNotIn("periodic_review", [r["trigger"] for r in rows7])
        self.clock.advance(2.0)
        p7.select(st7, [])
        self._wait_worker(p7)
        self.assertIn("periodic_review", [r["trigger"] for r in rows7])

        # 触发器 8：战术层对当前目标给不出任何技能（no_tactical_skill）
        toggle_goal = GoalSpec(
            id="toggle_goal", title="门禁目标", tier="T1", score=30,
            skill="toggle_gate_skill", budget_s=300.0, stage="graduated",
        )
        reg8 = {**REGISTRY, "toggle_gate_skill": RuntimeToggleSkill}
        st8 = self._fresh_state()
        p8, rows8 = make_planner(
            ledger=(toggle_goal, GOAL_MAP["prep_wood"], GOAL_MAP["prep_wooden_pickaxe"], GOAL_MAP["mine_stone"]),
            registry=reg8,
        )
        d8_first = p8.select(st8, [])
        self._wait_worker(p8)
        p8.select(st8, [])  # 采纳模型选出的 toggle_goal
        self.assertEqual(d8_first.skill.name, "toggle_gate_skill")
        RuntimeToggleSkill.is_blocked = True  # 使当前目标战术展开失灵
        d8_next = p8.select(st8, [])
        self._wait_worker(p8)
        self.assertIn("no_tactical_skill", [r["trigger"] for r in rows8])
        self.assertEqual(d8_next.skill.name, "gather_wood")

    def _upgrade_planner(self, *, focused: bool = True) -> CampaignPlanner:
        return CampaignPlanner(
            strategy="rule", min_verified="offline", ledger=self._FIXTURE_LEDGER[:4],
            target_goal="upgrade_tools" if focused else None, clock=self.clock, review_interval_s=0.0,
        )

    def test_rule_budget_covers_diamond_chain_with_uplift_cap_and_root_floor(self) -> None:
        state = self._fresh_state()
        shiny = GOAL_MAP["shiny_gear"]
        diamond = replace(GOAL_MAP["mine_diamond"], est_cost_s=150.0)
        ledger = tuple(replace(g, est_cost_s=60.0) if g.id == "smelt_iron" else g for g in self._FIXTURE_LEDGER)
        # 木石与铁器前置合计 223s，加上 150s 钻石和 25s 钻甲后是 398s。
        for shiny_cost, root_budget, expected in ((25, 120, 557.2), (300, 120, 600), (300, 750, 750)):
            with self.subTest(shiny_cost=shiny_cost, root_budget=root_budget):
                planner = CampaignPlanner(
                    strategy="rule", min_verified="offline", target_goal=shiny.id, clock=self.clock,
                    ledger=(*ledger, diamond, replace(shiny, est_cost_s=shiny_cost, budget_s=root_budget)),
                )
                decision = planner.select(state, [])
                self.assertEqual(decision.skill.name, "gather_wood")
                self.assertEqual(decision.objective.goal_id, shiny.id)
                self.assertEqual(decision.objective.budget_s, expected)

    def test_night_shelter_pauses_budget_without_erasing_spent_time(self) -> None:
        planner = self._upgrade_planner(focused=False)
        state = self._fresh_state(is_day=False, time_of_day=15000, pos=[0.5, 40.0, 0.5])
        first = planner.select(state, [])
        self.assertEqual(first.skill.name, "gather_wood")
        self.clock.advance(30.0)
        planner.record_skill_outcome(first.skill.name, ok=False, elapsed_s=30.0)

        state.set_status({**state.st, "health": 13, "pos": [0.5, 64.0, 0.5]})
        shelter = planner.select(state, [])
        self.assertEqual(shelter.skill.name, "night_shelter")
        self.clock.advance(350.0)
        planner.record_skill_outcome(shelter.skill.name, ok=True, elapsed_s=350.0)
        state.set_status({**state.st, "health": 20, "pos": [0.5, 40.0, 0.5]})

        resumed = planner.select(state, [])
        self.assertIs(resumed.objective, first.objective)
        self.assertEqual(resumed.skill.name, "gather_wood")
        self.assertIsNone(resumed.objective_trigger)
        self.assertEqual(planner.build_context(state).current_objective_elapsed_s, 30.0)

    def test_successful_prerequisite_skill_renews_before_its_step_changes(self) -> None:
        planner, state = self._upgrade_planner(), self._fresh_state()
        first = planner.select(state, [])
        spent = first.objective.budget_s - 1.0
        self.clock.advance(spent)
        planner.record_skill_outcome(first.skill.name, ok=False, elapsed_s=spent)
        retry = planner.select(state, [])
        self.assertEqual(retry.skill.name, "gather_wood")
        self.clock.advance(10.0)
        planner.record_skill_outcome(retry.skill.name, ok=True, elapsed_s=10.0)

        self.assertEqual(planner.build_context(state).current_objective_elapsed_s, 0.0)
        self.assertIs(planner.select(state, []).objective, first.objective)

    def test_satisfied_prerequisite_renews_even_if_attempt_reported_failure(self) -> None:
        planner, state = self._upgrade_planner(), self._fresh_state()
        first = planner.select(state, [])
        self.clock.advance(152.0)
        planner.record_skill_outcome(first.skill.name, ok=False, elapsed_s=152.0)
        state.set_inventory({"items": [{"name": "oak_log", "count": 3, "slot": 0}]})

        next_step = planner.select(state, [])
        self.assertEqual(next_step.skill.name, "craft_gear")
        self.assertIs(next_step.objective, first.objective)
        self.assertIsNone(next_step.objective_trigger)
        self.assertEqual(planner.build_context(state).current_objective_elapsed_s, 0.0)

    def test_stalled_chain_exhausts_renewed_budget_without_new_advancements(self) -> None:
        alternate = GoalSpec(
            id="toggle_goal", title="独立备选目标", tier="T1", score=1,
            skill="toggle_gate_skill", est_cost_s=75.0, stage="graduated",
        )
        planner = CampaignPlanner(
            strategy="rule", min_verified="offline", clock=self.clock, review_interval_s=0.0,
            target_goal=("upgrade_tools", alternate.id),
            ledger=(*self._FIXTURE_LEDGER[:4], alternate), registry={**REGISTRY, "toggle_gate_skill": RuntimeToggleSkill},
        )
        state = self._fresh_state()
        first = planner.select(state, [])
        self.assertEqual(first.objective.goal_id, "upgrade_tools")
        budget = first.objective.budget_s
        advancements = {"minecraft:story/root"}
        self.clock.advance(budget)
        planner.record_skill_outcome(first.skill.name, ok=False, elapsed_s=budget, completed_advs=advancements)
        resumed = planner.select(state, [])
        self.assertIs(resumed.objective, first.objective)
        self.assertEqual(planner.build_context(state).current_objective_elapsed_s, 0.0)

        self.clock.advance(budget - 1.0)
        planner.record_skill_outcome(resumed.skill.name, ok=False, elapsed_s=budget - 1.0, completed_advs=advancements)
        retry = planner.select(state, [])
        self.assertIs(retry.objective, first.objective)
        self.assertIsNone(retry.objective_trigger)
        self.clock.advance(1.0)
        planner.record_skill_outcome(retry.skill.name, ok=False, elapsed_s=1.0, completed_advs=advancements)

        switched = planner.select(state, [])
        self.assertEqual(switched.objective_trigger, "budget_exceeded")
        self.assertEqual(switched.objective.goal_id, alternate.id)
        self.assertEqual(planner.recent_objectives[-1].elapsed_s, budget)

    def test_consecutive_multi_skill_progression_calls_llm_only_once(self) -> None:
        blocks = {(x, 63, 0): "grass_block" for x in range(-1, 10)}
        for i in range(6):
            blocks[(2 + i, 64, 0)] = "oak_log"
        for i in range(12):
            blocks[(2 + i, 64, 2)] = "stone"
        blocks[(12, 63, 5)] = "grass_block"

        llm_call_count = {"n": 0}

        def poster(url, headers, data, timeout, proxy):
            llm_call_count["n"] += 1
            return _ok_json({"goal_id": "upgrade_tools", "budget_s": 300, "why": "一次定下石镐目标"})

        world = RichGridWorld(blocks=blocks, keep_inventory=True)
        state = State(replace(RuntimeConfig(), model_min_interval_s=0.001))
        ex = CountingExecutor(world, state)
        llm = LLMClient(key="k", fast_proxy="", poster=poster, log=None)

        with tempfile.TemporaryDirectory() as tmp:
            obs = SoakObserver(tmp, source="local-target", target_goal="upgrade_tools")
            planner = CampaignPlanner(
                mode="campaign",
                strategy="llm",
                llm=llm,
                min_verified="offline",
                target_goal="upgrade_tools",
                on_objective_telemetry=obs.on_objective_decision,
            )
            cfg = LoopConfig(
                max_steps=80,
                idle_sleep_s=0.0,
                respawn_poll_s=0.001,
                enable_monitor=False,
                target_goal="upgrade_tools",
                stop_on_goal=True,
            )
            res = MainLoop(world, state, ex, planner, config=cfg, observer=obs, log=lambda *_: None).run()
            self._wait_worker(planner)

            self.assertEqual(res.stop_reason, "goal_reached")
            self.assertGreaterEqual(state.count("stone_pickaxe"), 1)
            # 整个多技能推进期间模型只被调用 1 次！
            self.assertEqual(llm_call_count["n"], 1)

            tl_rows = [
                json.loads(ln)
                for ln in (Path(tmp) / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual([r["skill"] for r in tl_rows if r["event"] == "skill_start"],
                             ["gather_wood", "craft_gear", "mine_stone"])
            obj_rows = [r for r in tl_rows if r["event"] == "objective_decision"]
            self.assertGreaterEqual(len(obj_rows), 1)
            for req_key in ("trigger", "source", "goal_id", "ms", "total_tokens", "errors", "adopted", "replaced_goal_id"):
                self.assertIn(req_key, obj_rows[0])

    def test_survival_and_safe_mode_stay_above_objective_without_calling_llm(self) -> None:
        calls = {"n": 0}
        llm = LLMClient(
            key="k",
            fast_proxy="",
            poster=lambda *a: (calls.__setitem__("n", calls["n"] + 1), _ok_json({"goal_id": "mine_stone"}))[1],
            clock=self.clock,
            log=None,
        )
        planner = CampaignPlanner(mode="campaign", strategy="llm", llm=llm, min_verified="offline", clock=self.clock)
        state = self._fresh_state()
        planner.select(state, [])
        self._wait_worker(planner)
        planner.select(state, [])  # 采纳 mine_stone
        self.assertEqual(calls["n"], 1)
        assert planner.current_objective is not None
        self.assertEqual(planner.current_objective.goal_id, "mine_stone")

        # 饥饿且背包有食物：立即吃面包，不改当前 Objective，也不调模型
        state.set_status({**state.st, "food": 10, "health": 16})
        state.set_inventory({"items": [{"name": "bread", "count": 2, "slot": 0}]})
        eat_dec = planner.select(state, [])
        self.assertEqual(eat_dec.skill.name, "eat_food")
        self.assertEqual(eat_dec.source, "rule")
        assert eat_dec.objective is not None
        self.assertEqual(eat_dec.objective.goal_id, "mine_stone")
        self.assertEqual(calls["n"], 1)

        # safe_mode 期间即使发生死亡，也不在 safe_mode 期间发起目标决策；等冷却结束才补发
        state.set_status({**state.st, "food": 20, "health": 20})
        state.safe_mode_until = time.monotonic() + 30.0
        state._record_death(mono_ts=self.clock())
        safe_dec = planner.select(state, [])
        self.assertEqual(safe_dec.source, "idle")
        self.assertEqual(calls["n"], 1)

        state.safe_mode_until = 0.0
        after_safe_dec = planner.select(state, [])
        self._wait_worker(planner)
        self.assertIsNotNone(after_safe_dec.skill)
        self.assertEqual(calls["n"], 2)

    def test_skill_level_llm_only_used_as_fallback_when_tactical_gives_no_skill(self) -> None:
        # 1) 常规阶段战术层能展开技能：skill_choice.choose 一次都不被调用
        state = self._fresh_state()
        llm_ok = LLMClient(
            key="k", fast_proxy="", poster=lambda *a: _ok_json({"goal_id": "mine_stone"}), clock=self.clock, log=None
        )
        p_normal = CampaignPlanner(mode="campaign", strategy="llm", llm=llm_ok, min_verified="offline", clock=self.clock)
        with patch.object(skill_choice, "choose", wraps=skill_choice.choose) as spy_skill_choose:
            p_normal.select(state, [])
            self._wait_worker(p_normal)
            p_normal.select(state, [])
            spy_skill_choose.assert_not_called()

        # 2) 台账为空（战术层给不出任何目标技能），且仅注册 emergency_camp -> 异步触发技能级模型兜底
        llm_fb = LLMClient(
            key="k",
            fast_proxy="",
            poster=lambda *a: _ok_json({"skill": "emergency_camp", "args": {"steps": 2}, "why": "兜底驻扎"}),
            clock=self.clock,
            log=None,
        )
        p_fb = CampaignPlanner(
            mode="campaign",
            strategy="llm",
            llm=llm_fb,
            ledger=(),
            registry={"emergency_camp": RescueSkill},
            min_verified="offline",
            clock=self.clock,
        )
        d_first = p_fb.select(state, [])
        self.assertEqual(d_first.source, "idle")  # 首拍非阻塞立即返回
        self._wait_worker(p_fb)
        d_second = p_fb.select(state, [])
        self.assertEqual(d_second.source, "llm")
        self.assertIsNotNone(d_second.skill)
        self.assertEqual(d_second.skill.name, "emergency_camp")

    def test_cell_wake_resumes_core_only_after_missing_item_gain_or_commitment_expiry(self) -> None:
        for acquire_water in (False, True):
            with self.subTest(acquire_water=acquire_water):
                state = self._fresh_state(dimension="overworld", on_ground=True, armor_points=9)
                items = [
                    {"name": name, "count": count} for name, count in (
                        ("diamond_pickaxe", 1), ("iron_pickaxe", 1), ("diamond", 8), ("shield", 1),
                        ("cooked_beef", 12), ("copper_block", 1), ("shears", 1), ("campfire", 1),
                        ("bucket", 1),
                    )
                ]
                state.set_inventory({"items": items})
                memo_for(state).record_landmark("bee_nest", (120, 64, 0))
                memo_for(state).record_seen("lava_source", "lava", (12, 63, 0))
                planner = CampaignPlanner(
                    ledger=(GOAL_MAP["form_obsidian"], GOAL_MAP["wax_on"]), clock=self.clock,
                )
                planner.rules.completed_advancements.update({
                    "minecraft:story/mine_diamond", "minecraft:story/iron_tools",
                    "minecraft:story/smelt_iron", "minecraft:story/shiny_gear",
                })
                core = planner.select(state, [])
                self.assertEqual(core.skill.name, "mine_obsidian")
                self.assertTrue(core.skill.args["fill_bucket"])
                planner.record_environment_block(core.skill, EnvBlocked(
                    "浇铸需要水桶", missing_predicate="water_bucket",
                    searched_volume="近场与水源台账", wake_on="cell_or_inventory_changed",
                ), state)
                wax = planner.select(state, [])
                self.assertEqual(wax.skill.name, "harvest_honey_wax")
                self.assertEqual(wax.objective.goal_id, "wax_on")

                # Walk far enough to wake the block without even leaving the original chunk.
                self.clock.advance(7)
                state.set_status({**state.st, "pos": [8.5, 64.0, 0.5]})
                state.set_inventory({"items": [*items, {"name": "dirt", "count": 1}]})
                self.assertIsNone(planner.side_trip_interrupt(state, wax))
                self.assertIs(planner.select(state, []).objective, wax.objective)

                if acquire_water:
                    self.clock.advance(5)
                    state.set_inventory({"items": [*items, {"name": "water_bucket", "count": 1}]})
                    state.invalidate_inventory()
                    self.assertIsNone(planner.side_trip_interrupt(state, wax))
                    self.clock.advance(5)
                    state.set_inventory({"items": [*items, {"name": "water_bucket", "count": 1}]})
                else:
                    self.clock.advance(52)
                    self.assertIs(planner.select(state, []).objective, wax.objective)
                    self.clock.advance(1)

                resumed = planner.select(state, [])
                self.assertEqual(resumed.objective_trigger, "side_trip_core_resumed")
                self.assertEqual(resumed.objective.goal_id, "form_obsidian")

    def test_async_skill_fallback_cannot_redispatch_environment_blocked_recipe(self) -> None:
        state = self._fresh_state(pos=[0.5, 20.0, 0.5])
        state.set_inventory({"items": [
            {"name": "oak_planks", "count": 3}, {"name": "stick", "count": 3}, {"name": "cobblestone", "count": 3},
        ]})
        craft = REGISTRY["craft_gear"]
        for item in ("wooden_pickaxe", "stone_pickaxe"):
            with self.subTest(item=item):
                llm = LLMClient(
                    key="k", fast_proxy="", clock=self.clock, log=None,
                    poster=lambda *a: _ok_json({"skill": craft.name, "args": {"item": item}, "why": "补装备"}),
                )
                planner = CampaignPlanner(
                    strategy="llm", llm=llm, ledger=(), registry={craft.name: craft}, clock=self.clock,
                )
                planner.record_environment_block(
                    craft(item="wooden_pickaxe"),
                    EnvBlocked("站位无法补镐", missing_predicate="station_ready:crafting_table",
                               searched_volume="背包与站位", wake_on="cell_or_inventory_changed"),
                    state,
                )
                self.assertIsNone(planner.select(state, []).skill)
                self._wait_worker(planner)
                decision = planner.select(state, [])
                if item == "wooden_pickaxe":
                    self.assertIsNotNone(planner.rules.environment_block("craft:wooden_pickaxe"))
                    self.assertIsNone(decision.skill)
                else:
                    self.assertEqual(decision.skill.args, {"item": "stone_pickaxe"})

    def test_require_iron_gate_and_dry_cli_strategy_llm(self) -> None:
        calls = {"n": 0}
        llm = LLMClient(
            key="k",
            fast_proxy="",
            poster=lambda *a: (calls.__setitem__("n", calls["n"] + 1), _ok_json({"goal_id": "mine_stone"}))[1],
            clock=self.clock,
            log=None,
        )
        state = self._fresh_state()
        p_gated = CampaignPlanner(
            mode="campaign", strategy="llm", llm=llm, min_verified="offline", require_iron=True, clock=self.clock
        )
        p_gated.select(state, [])
        self.assertEqual(calls["n"], 0)  # 铁器前不调模型

        # 拿到铁锭并触发新事件后放行
        state.set_inventory({"items": [{"name": "iron_ingot", "count": 1, "slot": 0}]})
        state.set_status({**state.st, "is_day": False})
        p_gated.select(state, [])
        self._wait_worker(p_gated)
        self.assertEqual(calls["n"], 1)

        # CLI --dry --strategy llm 离线干跑探测通过
        out = io.StringIO()
        with patch.object(loop_main.Client, "probe", return_value="unauthorized"), redirect_stdout(out):
            rc = loop_main.main(["--dry", "--strategy", "llm"])
        self.assertEqual(rc, 0)
        self.assertIn("strategy=llm", out.getvalue())

    def test_strategy_legacy_matches_current_rule_planner_choose_even_with_llm_flag(self) -> None:
        # 默认值仍为 rule
        self.assertEqual(CampaignPlanner().strategy, "rule")
        self.assertEqual(loop_main.build_parser().parse_args([]).strategy, "rule")
        self.assertEqual(loop_main.build_parser().parse_args(["--strategy", "legacy"]).strategy, "legacy")

        def _inv(*pairs: tuple[str, int]) -> list[dict]:
            return [{"name": name, "count": cnt, "slot": idx} for idx, (name, cnt) in enumerate(pairs)]

        all_achieved_items = _inv(
            ("oak_log", 4), ("wooden_pickaxe", 1), ("cobblestone", 20),
            ("stone_pickaxe", 1), ("stone_sword", 1), ("furnace", 1), ("iron_ingot", 3),
        )
        scenarios: list[tuple[str, dict, list[dict], dict]] = [
            ("cold_start", {}, [], {}),
            ("logs_ready", {}, _inv(("oak_log", 4)), {}),
            ("wooden_pick_and_mine_reserve_ready", {}, _inv(("oak_log", 10), ("wooden_pickaxe", 1)), {}),
            ("cobble_sticks_ready", {}, _inv(("oak_log", 4), ("wooden_pickaxe", 1), ("cobblestone", 4), ("stick", 2), ("oak_planks", 4)), {}),
            ("stone_pick_ready", {}, _inv(("oak_log", 4), ("wooden_pickaxe", 1), ("cobblestone", 6), ("stick", 2), ("stone_pickaxe", 1)), {}),
            ("stone_sword_ready", {}, _inv(("oak_log", 4), ("wooden_pickaxe", 1), ("cobblestone", 12), ("stone_pickaxe", 1), ("stone_sword", 1)), {}),
            ("furnace_ready", {}, _inv(("oak_log", 4), ("wooden_pickaxe", 1), ("cobblestone", 12), ("stone_pickaxe", 1), ("stone_sword", 1), ("furnace", 1)), {}),
            ("hungry_eat", {"food": 12, "health": 16}, _inv(("bread", 2)), {}),
            ("safe_mode_craft", {}, _inv(("oak_planks", 3), ("stick", 2)), {"safe_mode": True}),
            ("safe_mode_idle", {}, [], {"safe_mode": True}),
            ("cooldown_scout", {}, [], {"cooldown_goal": "wood:3"}),
            ("focused_env_blocked", {}, [], {"target_goal": "prep_wood", "env_block_wood": True}),
            ("stock_wood", {}, [x for x in all_achieved_items if x["name"] != "oak_log"], {"advs": {"story/mine_stone", "story/upgrade_tools", "story/smelt_iron"}}),
            ("stock_cobble", {}, [x if x["name"] != "cobblestone" else {**x, "count": 4} for x in all_achieved_items], {"advs": {"story/mine_stone", "story/upgrade_tools", "story/smelt_iron"}}),
            ("all_done_scout", {}, all_achieved_items, {"advs": {"story/mine_stone", "story/upgrade_tools", "story/smelt_iron"}}),
        ]

        obj_events: list[dict] = []
        for label, st_over, items, extra in scenarios:
            with self.subTest(scenario=label):
                skill_base._COOLDOWN.clear()
                st = self._fresh_state(**st_over)
                st.set_inventory({"items": items})
                if extra.get("safe_mode"):
                    st.safe_mode_until = time.monotonic() + 30.0
                if extra.get("cooldown_goal"):
                    skill_base._COOLDOWN[extra["cooldown_goal"]] = time.monotonic() + 30.0

                t_goal = extra.get("target_goal")
                legacy_cp = CampaignPlanner(
                    mode="campaign", strategy="legacy", min_verified="offline",
                    target_goal=t_goal, on_objective_telemetry=obj_events.append,
                )
                ref_rules = RulePlanner(
                    min_verified="offline", target_goal=t_goal, reservations=ReservationBook(), gate_first_iron=not t_goal,
                )
                if extra.get("advs"):
                    legacy_cp.rules.completed_advancements.update(extra["advs"])
                    ref_rules.completed_advancements.update(extra["advs"])
                if extra.get("env_block_wood"):
                    err = EnvBlocked("无树", missing_predicate="wood", searched_volume="r16", wake_on="chunk_moved")
                    legacy_cp.record_environment_block(REGISTRY["gather_wood"](count=3), err, st)
                    ref_rules.record_environment_block(REGISTRY["gather_wood"](count=3), err, st)

                d_leg = legacy_cp.select(st, [])
                d_ref = ref_rules.choose(st)
                self.assertEqual(
                    (d_leg.skill.name, d_leg.skill.args) if d_leg.skill else None,
                    (d_ref.skill.name, d_ref.skill.args) if d_ref.skill else None,
                )
                self.assertEqual((d_leg.source, d_leg.reason, d_leg.environment_recovery), (d_ref.source, d_ref.reason, d_ref.environment_recovery))
                self.assertIsNone(d_leg.objective)
                self.assertIsNone(legacy_cp.current_objective)
                self.assertEqual(len(legacy_cp.recent_objectives), 0)

                if d_leg.skill is not None:
                    legacy_cp.record_skill_outcome(d_leg.skill.name, ok=False, elapsed_s=4.0)
                    ref_rules.record_skill_outcome(d_ref.skill.name, ok=False, elapsed_s=4.0)
                    self.assertEqual(legacy_cp.rules.ep_goal_fails, ref_rules.ep_goal_fails)
                    self.assertEqual(legacy_cp.rules.ep_goal_elapsed, ref_rules.ep_goal_elapsed)
        self.assertEqual(obj_events, [])

        # legacy 始终直接使用当前 RulePlanner.choose()，rule + --llm 保留同步入口。
        llm_rows: list[dict] = []
        st_llm = self._fresh_state()
        ok_llm = LLMClient(
            key="k", fast_proxy="", poster=lambda *a: _ok_json({"skill": "gather_wood", "args": {"count": 2}, "why": "基线对照"}), log=None
        )
        cp_leg_llm = CampaignPlanner(
            mode="campaign", strategy="legacy", use_llm=True, llm=ok_llm,
            min_verified="offline", on_llm_telemetry=llm_rows.append, on_objective_telemetry=obj_events.append,
        )
        with patch.object(ok_llm, "ask_json", side_effect=AssertionError("legacy 必须直接使用规则")):
            d_leg = cp_leg_llm.select(st_llm, [])
        rule_skill = RulePlanner(min_verified="offline", gate_first_iron=True).choose(st_llm).skill
        self.assertEqual((d_leg.source, d_leg.skill.name, d_leg.skill.args), ("rule", rule_skill.name, rule_skill.args))
        self.assertIsNone(d_leg.objective)
        self.assertEqual(llm_rows, [])

        cp_rule_llm = CampaignPlanner(
            mode="campaign", strategy="rule", use_llm=True, llm=ok_llm,
            min_verified="offline", on_llm_telemetry=llm_rows.append,
        )
        d_llm = cp_rule_llm.select(st_llm, [])
        self.assertEqual((d_llm.source, d_llm.skill.name, d_llm.skill.args),
                         ("llm", "gather_wood", {"count": 2, "night_start": False}))
        self.assertEqual(len(llm_rows), 1)
        self.assertEqual(obj_events, [])

        bad_llm = LLMClient(
            key="k", fast_proxy="", poster=lambda *a: _ok_json({"skill": "nonexistent_skill", "args": {}}), log=None
        )
        cp_rule_fb = CampaignPlanner(mode="campaign", strategy="rule", use_llm=True, llm=bad_llm, min_verified="offline")
        d_fb = cp_rule_fb.select(st_llm, [])
        self.assertEqual(
            (d_fb.source, d_fb.skill.name, d_fb.skill.args),
            ("llm_fallback_rule", rule_skill.name, rule_skill.args),
        )

        out = io.StringIO()
        with patch.object(loop_main.Client, "probe", return_value="unauthorized"), redirect_stdout(out):
            rc = loop_main.main(["--dry", "--strategy", "legacy"])
        self.assertEqual(rc, 0)
        self.assertIn("strategy=legacy", out.getvalue())


if __name__ == "__main__":
    unittest.main()
