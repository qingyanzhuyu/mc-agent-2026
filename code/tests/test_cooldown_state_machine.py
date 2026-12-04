"""冷却上限、同位冷却空转 3 层脱困状态机与 EnvBlocked 同格外迁上限离线单测（verified: offline）。

全链路注入 FakeClock / StubClient / StubExecutor，并 patch `time.sleep`、`time.monotonic` 与
`mcagent.skills.base.time.time`，确保零真实墙钟睡眠、100% 确定性。
"""
from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, GoalSpec, LoopConfig, MainLoop, RulePlanner, SoakObserver, reset_world_memo
from mcagent.loop.policy import PlanDecision
from mcagent.loop.starter_skills import CraftGear, ScoutIsland
from mcagent.runtime import EnvBlocked, Replan, RuntimeConfig, State
from mcagent.skills import Param, Skill
from mcagent.skills import base as skill_base
from mcagent.skills.base import rec
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.scout_recovery import SCOUT_EXIT_LIMIT
from mcagent.skills.survey import SurveyIsland
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for


class _FakeClock:
    """确定性虚拟时钟：记录所有 sleep 时长并同步推进时间，零真实睡眠。"""

    def __init__(self, initial: float = 1000.0) -> None:
        self.now = float(initial)
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        s = float(seconds)
        self.sleeps.append(round(s, 4))
        self.now += s

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)

    @property
    def total_slept(self) -> float:
        return sum(self.sleeps)

    def __call__(self) -> float:
        return self.now


class _StubClient:
    """离线最小客户端夹具。"""

    def __init__(self, pos: tuple[float, float, float] = (0.0, 64.0, 0.0)) -> None:
        self.pos: list[float] = [float(pos[0]), float(pos[1]), float(pos[2])]
        self.dimension: str = "overworld"
        self.items: dict[str, int] = {}
        self.alive: bool = True
        self.ready: bool = True

    def wait_ready(self, timeout: float = 120.0) -> dict:
        return self.status()

    def get_block(self, pos, *, use_cache=True) -> dict:
        return {"name": "grass_block"}

    def status(self) -> dict:
        return {
            "ready": self.ready,
            "alive": self.alive,
            "health": 20.0,
            "food": 20.0,
            "oxygen": 300.0,
            "dimension": self.dimension,
            "is_day": True,
            "pos": list(self.pos),
        }

    def inventory(self) -> dict:
        return {
            "items": [
                {"name": name, "count": count, "slot": idx}
                for idx, (name, count) in enumerate(self.items.items())
                if count > 0
            ]
        }

    def events(self, since: int = 0, limit: int = 200) -> dict:
        return {"events": [], "last_seq": since, "has_more": False}

    def advancements(self, **kwargs) -> dict:
        return {"advancements": []}

    def disconnect(self) -> None:
        pass


class _StubExecutor:
    def __init__(self, client: _StubClient) -> None:
        self.client = client


def _make_state(pos: tuple[float, float, float] = (0.0, 64.0, 0.0)) -> State:
    cfg = dataclasses.replace(RuntimeConfig.load(), status_ttl_s=0.0)
    st = State(cfg)
    st.set_status({
        "ready": True,
        "alive": True,
        "health": 20.0,
        "food": 20.0,
        "oxygen": 300.0,
        "dimension": "overworld",
        "is_day": True,
        "pos": list(pos),
    })
    st.set_inventory({"items": []})
    return st


def _patch_clock(clock: _FakeClock) -> ExitStack:
    stack = ExitStack()
    stack.enter_context(patch("time.sleep", side_effect=clock.sleep))
    stack.enter_context(patch("time.monotonic", side_effect=clock))
    stack.enter_context(patch("mcagent.skills.base.time.time", side_effect=clock))
    return stack


class _TwoGoalSwitchPlanner(CampaignPlanner):
    """初始仅暴露 goal_a；goal_a 被 abandon_goal 后立即解锁 goal_b。"""

    def __init__(self, *, goal_a: GoalSpec, goal_b: GoalSpec, **kwargs) -> None:
        super().__init__(ledger=(goal_a, goal_b), **kwargs)
        self._goal_a = goal_a
        self._goal_b = goal_b
        self.rules.active_goals = (goal_a,)

    def abandon_goal(self, goal_id: str | None, *, state: State | None = None) -> bool:
        ok = super().abandon_goal(goal_id, state=state)
        if ok and goal_id == self._goal_a.id:
            self.rules.active_goals = (self._goal_a, self._goal_b)
        return ok


class CooldownStateMachineTests(unittest.TestCase):
    def setUp(self) -> None:
        skill_base._COOLDOWN.clear()
        reset_world_memo()
        self.addCleanup(skill_base._COOLDOWN.clear)
        self.addCleanup(reset_world_memo)

    # ------------------------------------------------------------------
    # 1. failure_cooldown_cap_s 封顶与短技能 1.5x 退避
    # ------------------------------------------------------------------
    def test_failure_cooldown_cap_and_fast_fail_override(self) -> None:
        for error_code, skill_cd, duration, expected_seq in (
            ("path_not_found", 30.0, 1.25, [8.0, 8.0, 8.0]),
            ("stalled", 4.0, 1.25, [4.0, 4.0, 6.0]),
            ("path_not_found", 30.0, 0.05, [8.0, 8.0, 29.5]),
            ("stalled", 4.0, 0.05, [4.0, 4.0, 11.5]),
        ):
            with self.subTest(error_code=error_code, cooldown_s=skill_cd, duration=duration):
                skill_base._COOLDOWN.clear()
                clock = _FakeClock()
                client = _StubClient()
                state = _make_state()
                ex = _StubExecutor(client)

                run_count = {"n": 0}
                observed_delays: list[float] = []

                class _FlakySkill(Skill):
                    name = "flaky_skill"
                    goal = f"act:{error_code}"
                    cooldown_s = skill_cd

                    def run(self, _ex, _state):
                        run_count["n"] += 1
                        clock.advance(duration)
                        yield rec("probe", {"attempt": run_count["n"]})
                        raise Replan("blocked") from ApiError(error_code, f"mock {error_code}")

                goal = GoalSpec(
                    id="goal_cap",
                    title="测试冷却封顶",
                    tier="T1",
                    score=10,
                    skill="flaky_skill",
                    done_items=("emerald>=1",),
                    stage="graduated",
                )
                reg = {"flaky_skill": _FlakySkill}
                planner = CampaignPlanner(mode="campaign", strategy="legacy", registry=reg, ledger=(goal,))

                orig_select = planner.select

                def _select_and_expire(st, recent_failures):
                    # 记录下一拍仍有效的冷却，再推进时钟使其到期。
                    if goal_key in skill_base._COOLDOWN and len(observed_delays) < 3:
                        observed_delays.append(round(skill_base._COOLDOWN[goal_key] - clock.now, 4))
                        clock.advance(50.0)
                    return orig_select(st, recent_failures)

                goal_key = f"act:{error_code}"
                planner.select = _select_and_expire  # type: ignore[method-assign]

                cfg = LoopConfig(
                    max_steps=4,
                    idle_sleep_s=1.0,
                    enable_monitor=False,
                    failure_cooldown_cap_s=8.0,
                )
                loop = MainLoop(client, state, ex, planner, config=cfg, log=lambda *_: None,
                                sleep=clock.sleep, clock=clock)
                with _patch_clock(clock):
                    res = loop.run()

                self.assertEqual(res.stop_reason, "max_steps_reached")
                self.assertEqual(loop._path_failures.get(goal_key), 3)
                self.assertEqual(observed_delays, expected_seq)
                self.assertEqual(clock.sleeps, [0.5] if duration < 1.0 else [])

    def test_fast_temporary_worksite_failure_does_not_cool_down_gear(self):
        clock = _FakeClock()
        state = _make_state()
        client = _StubClient()
        loop = MainLoop(client, state, _StubExecutor(client), CampaignPlanner(strategy="legacy"),
                        clock=clock, log=lambda *_: None)
        error = TempStationUnavailable("4 格内未能放置临时 crafting_table")
        with _patch_clock(clock), patch.dict(skill_base._COOLDOWN, {}, clear=True):
            for _ in range(4):
                gear = CraftGear(item="stone_pickaxe")
                delay = loop._finish_skill_attempt(gear, "replan", "replan", 0.0, error_msg=str(error), error=error)
                self.assertFalse(gear.is_cooling(state))
            self.assertGreater(delay, 0.0)  # No goal cooldown; instantaneous loops still yield.

    def test_fast_physical_escape_interrupts_bypass_retry_delay(self) -> None:
        for hazard, intent, error_code, expect_backoff in (
            ({"submerged": True, "oxygen": -1}, "surface", "interrupted", False),
            ({"submerged": True}, "surface", "interrupted", False),
            ({"oxygen": 6}, "surface", "interrupted", True),
            ({"in_water": True, "oxygen": 6}, "surface", "interrupted", False),
            ({"in_lava": True}, "douse", "interrupted", False),
            ({"on_fire": True}, "douse", "interrupted", False),
            ({}, "flee", "interrupted", True),
            ({"submerged": True, "oxygen": -1}, "surface", "path_not_found", True),
        ):
            with self.subTest(hazard=hazard, code=error_code):
                skill_base._COOLDOWN.clear()
                clock = _FakeClock()
                state = _make_state()
                client = _StubClient()
                if hazard.get("in_water"):
                    client.get_block = lambda pos: {"name": "water" if tuple(pos) == (0, 65, 0) else "air"}
                planner = CampaignPlanner(strategy="legacy")
                loop = MainLoop(client, state, _StubExecutor(client), planner, clock=clock, log=lambda *_: None)
                with _patch_clock(clock):
                    for hp in (14, 12, 10):
                        state.set_status({**state.st, **hazard, "health": hp})
                        escape = EmergencyEscape(intent=intent)
                        delay = loop._finish_skill_attempt(escape, "replan", error_code, 0.8)
                        self.assertFalse(escape.is_cooling(state))
                    self.assertEqual(delay, 0.5 if expect_backoff else 0.0)
                    self.assertFalse(escape.is_cooling(state))

    def test_instant_flee_failures_leave_escape_available_and_offer_one_scout(self) -> None:
        clock = _FakeClock()
        client = _StubClient()
        state = _make_state()
        state.set_status({
            **state.st, "health": 1.0,
            "nearest_hostile": {"id": 7, "name": "zombie", "dist": 4.7, "pos": [-4.7, 64.0, 0.0]},
        })
        state.set_safety_intent({"kind": "flee"})
        planner = CampaignPlanner(strategy="legacy",
                                  registry={"emergency_escape": EmergencyEscape, "scout_island": ScoutIsland})
        loop = MainLoop(client, state, _StubExecutor(client), planner, clock=clock, log=lambda *_: None)
        reason = "脱离未完成：敌对生物仍处于近战威胁距离，水平位移不足 0.35m"
        with _patch_clock(clock):
            for attempt in range(4):
                escape = EmergencyEscape(intent="flee")
                try:
                    raise Replan(reason)
                except Replan as error:
                    delay = loop._finish_skill_attempt(escape, "replan", "replan", 0.0, error_msg=str(error))
                self.assertFalse(escape.is_cooling(state))
                self.assertEqual(delay, 0.5 if attempt >= 2 else 0.0)
                if attempt < 3:
                    expected = "scout_island" if attempt == 2 else "emergency_escape"
                    self.assertEqual(planner.rules._choose_safety_escape(state).skill.name, expected)
                    self.assertEqual(planner.rules._choose_safety_escape(state).skill.name, "emergency_escape")
            # An unavailable scout must not keep the emergency skill out of dispatch.
            del planner.registry["scout_island"]
            self.assertEqual(planner.rules._choose_safety_escape(state).skill.name, "emergency_escape")

    # ------------------------------------------------------------------
    # 2. 同位冷却空转 3 层状态机：local_retry -> relocate -> goal_abandoned -> goal_b
    # ------------------------------------------------------------------
    def test_same_position_idle_spin_escalates_three_tiers_and_completes_goal_b(self) -> None:
        clock = _FakeClock()
        client = _StubClient(pos=(0.0, 64.0, 0.0))
        state = _make_state(pos=(0.0, 64.0, 0.0))
        ex = _StubExecutor(client)

        counts = {"fail_a": 0, "scout": 0, "win_b": 0}

        class _FailA(Skill):
            name = "fail_a"
            goal = "act:a"
            cooldown_s = 30.0

            def run(self, _ex, _state):
                counts["fail_a"] += 1
                yield rec("try_a", {"n": counts["fail_a"]})
                raise Replan("stalled") from ApiError("stalled", "no target")

        class _ScoutStub(Skill):
            name = "scout_island"
            goal = "explore:island"
            cooldown_s = 30.0
            params = {"radius": Param(int, "半径", default=36)}

            def run(self, _ex, _state):
                counts["scout"] += 1
                yield rec("scout", {"n": counts["scout"]})
                raise Replan("cannot relocate")

        class _WinB(Skill):
            name = "win_b"
            goal = "act:b"
            cooldown_s = 10.0

            def run(self, _ex, st):
                counts["win_b"] += 1
                _ex.client.items["diamond"] = 1
                st.invalidate_inventory()
                st.refresh_inventory(_ex.client)
                yield rec("win_b", {"ok": True})

        goal_a = GoalSpec(
            id="goal_a", title="受阻目标 A", tier="T1", score=10,
            skill="fail_a", done_items=("emerald>=1",), stage="graduated",
        )
        goal_b = GoalSpec(
            id="goal_b", title="备选目标 B", tier="T1", score=5,
            skill="win_b", done_items=("diamond>=1",), stage="graduated",
        )
        reg = {"fail_a": _FailA, "scout_island": _ScoutStub, "win_b": _WinB}
        planner = _TwoGoalSwitchPlanner(goal_a=goal_a, goal_b=goal_b, mode="campaign", strategy="legacy", registry=reg)

        # scout_island 初始已在冷却中，触发 goal_a 失败后立即进入同位冷却空转
        skill_base._COOLDOWN["explore:island"] = clock.now + 30.0

        cfg = LoopConfig(
            idle_sleep_s=1.0,
            max_seconds=60.0,
            target_goal="goal_b",
            stop_on_goal=True,
            enable_monitor=False,
        )
        loop = MainLoop(client, state, ex, planner, config=cfg, log=lambda *_: None,
                        sleep=clock.sleep, clock=clock)
        with _patch_clock(clock):
            res = loop.run()

        self.assertEqual(res.stop_reason, "goal_reached")
        self.assertEqual(loop.failure_escalations, ["local_retry", "relocate", "goal_abandoned"])
        self.assertIn("goal_a", planner.rules._abandoned_goals)
        self.assertGreaterEqual(counts["fail_a"], 2)  # 初次 + Tier 1 local_retry 后至少重试一次
        self.assertEqual(counts["scout"], 1)           # Tier 2 同格只执行一次外迁，绝不重复外迁死循环
        self.assertEqual(counts["win_b"], 1)
        self.assertGreaterEqual(state.count("diamond"), 1)
        self.assertLess(clock.total_slept, 10.0)       # 绝不硬睡 30s / 76.5s

    def test_all_environment_blocked_backs_off_without_abandoning_same_goal_again(self) -> None:
        clock = _FakeClock()
        client = _StubClient()
        state = _make_state()
        logs, objectives = [], []

        class _Collect(Skill):
            name = "collect_gem"
            goal = "acq:{gem}"
            params = {"gem": Param(str, "宝石", choices=("emerald", "diamond"))}

            def run(self, ex, st):
                gem = self.args["gem"]
                ex.client.items[gem] = 1
                st.invalidate_inventory()
                yield rec("collect")

        goals = tuple(
            GoalSpec(id=gem, title=gem, tier="T1", score=5, skill=_Collect.name,
                     skill_args=(("gem", gem),), done_items=(f"{gem}>=1",), stage="graduated")
            for gem in ("emerald", "diamond")
        )
        planner = CampaignPlanner(
            mode="campaign", strategy="rule", registry={_Collect.name: _Collect},
            ledger=goals, clock=clock, on_objective_telemetry=objectives.append,
        )
        for goal in goals:
            no_route = EnvBlocked("当前区块无法抵达", missing_predicate=goal.id,
                                  searched_volume="当前区块", wake_on="chunk_moved")
            planner.record_environment_block(_Collect(gem=goal.id), no_route, state)

        choose = planner.rules.choose

        def choose_with_cooling_exploration(st):
            if planner.blocked_targets(st, ("emerald", "diamond"), refresh=False):
                # 冷却的是探索兜底，但空决策仍携带环境挂起的目标 id。
                return PlanDecision(None, "idle", "外迁冷却中", cooldown_blocked=True, blocked_goal_id="emerald")
            return choose(st)

        def sleep_until_moved(seconds):
            clock.sleep(seconds)
            if clock.now >= 1180.0:
                client.pos[0] = 24.0

        cfg = LoopConfig(idle_sleep_s=1.0, max_seconds=185.0, target_goal="diamond",
                         stop_on_goal=True, enable_monitor=False, enable_roadside_scan=False)
        loop = MainLoop(client, state, _StubExecutor(client), planner, config=cfg,
                        log=logs.append, sleep=sleep_until_moved, clock=clock)
        with _patch_clock(clock), patch.object(planner.rules, "choose", side_effect=choose_with_cooling_exploration):
            result = loop.run()

        self.assertEqual(result.stop_reason, "goal_reached")
        self.assertEqual(state.count("diamond"), 1)
        self.assertFalse(any("Tier 1 local_retry" in entry for entry in logs), logs[:10])
        self.assertEqual([entry for entry in logs if "Tier 3 goal_abandoned" in entry],
                         ["[loop] 同位冷却空转 -> Tier 3 goal_abandoned: target=emerald abandoned=True"])
        empty_initial = [row for row in objectives if row["trigger"] == "initial" and row["goal_id"] is None]
        self.assertLessEqual(len(empty_initial), 5)
        self.assertTrue(any(row["goal_id"] == "diamond" for row in objectives))

    def test_environment_stall_without_cooldowns_reaches_tier3_then_switches_goals(self) -> None:
        class _GroundedClient(_StubClient):
            def status(self):
                return {**super().status(), "on_ground": True}

        class _Collect(Skill):
            name = "collect_gem"
            goal = "acq:{gem}"
            params = {"gem": Param(str, "宝石", choices=("emerald", "diamond"))}

            def run(self, ex, st):
                ex.client.items[self.args["gem"]] = 1
                st.invalidate_inventory()
                yield rec("collect")

        class _Scout(Skill):
            name = "scout_island"
            goal = "explore:island"
            params = {"radius": Param(int, "半径", default=36)}

        class _Survey(Skill):
            name = "survey_island"
            goal = "survey:island"
            params = {"radius": Param(int, "半径", default=32), "sectors": Param(int, "扇区", default=2)}

        goals = tuple(
            GoalSpec(id=gem, title=gem, tier="T1", score=5, skill=_Collect.name,
                     skill_args=(("gem", gem),), done_items=(f"{gem}>=1",), stage="graduated")
            for gem in ("emerald", "diamond")
        )
        unavailable = GoalSpec(id="unavailable", title="缺技能", tier="T1", score=5,
                               skill="unregistered_skill", done_items=("gold_ingot>=1",), stage="graduated")
        for extra_goals in ((), (unavailable,)):
            with self.subTest(ranked_candidate=bool(extra_goals)):
                clock = _FakeClock()
                started = clock.now
                client = _GroundedClient()
                state = _make_state()
                planner = CampaignPlanner(
                    registry={cls.name: cls for cls in (_Collect, _Scout, _Survey)},
                    ledger=goals + extra_goals, clock=clock,
                )
                for skill in (_Collect(gem="emerald"), _Collect(gem="diamond"), _Scout(), _Survey()):
                    # Diamond waits for a changed worksite rather than competing for Tier 3 stop-loss.
                    wake_on = "cell_inventory_or_night_changed" if skill.goal == "acq:diamond" else "chunk_moved"
                    planner.record_environment_block(
                        skill, EnvBlocked("当前区块无法抵达", missing_predicate=skill.goal,
                                          searched_volume="当前区块", wake_on=wake_on), state,
                    )
                first_stop_loss = []

                def sleep(seconds):
                    clock.sleep(seconds)
                    if planner.rules._abandoned_goals and not first_stop_loss:
                        first_stop_loss.append((clock.now - started, set(planner.rules._abandoned_goals)))
                    # Later position observation unlocks the surviving candidate.
                    if clock.now - started >= 5.0:
                        client.pos[0] = 24.0

                cfg = LoopConfig(idle_sleep_s=1.0, max_seconds=10.0, target_goal="diamond",
                                 stop_on_goal=True, enable_monitor=False, enable_roadside_scan=False)
                loop = MainLoop(client, state, _StubExecutor(client), planner, config=cfg,
                                log=lambda *_: None, sleep=sleep, clock=clock)
                with _patch_clock(clock):
                    result = loop.run()

                self.assertEqual(result.stop_reason, "goal_reached")
                # C-411 lets the still-ranked, unstartable candidate stop out after emerald.
                expected_goals = {"emerald", unavailable.id} if extra_goals else {"emerald"}
                self.assertEqual(loop.failure_escalations, ["relocate"] + ["goal_abandoned"] * len(expected_goals))
                self.assertEqual(planner.rules._abandoned_goals, expected_goals)
                self.assertEqual(state.count("diamond"), 1)
                self.assertEqual(state.count("emerald"), 0)
                self.assertTrue(first_stop_loss)
                elapsed, first_goals = first_stop_loss[0]
                self.assertLessEqual(elapsed, 3.0)
                self.assertEqual(first_goals, {"emerald"})

    def test_ranked_goal_without_startable_skill_escalates_when_exploration_is_blocked(self) -> None:
        class _GroundedClient(_StubClient):
            def status(self):
                return {**super().status(), "on_ground": True, "time_of_day": 1000}

        class _BlockedCraft(Skill):
            name = "blocked_craft"
            goal = "act:blocked_craft"

            @classmethod
            def blocked(cls, state):
                return "没有可用工作台"

        class _SideWork(Skill):
            name = "side_work"
            goal = "act:side_work"

            def can_start(self, state):
                return clock.now >= started + 2

            def run(self, ex, st):
                ex.client.items["emerald"] = 1
                st.invalidate_inventory()
                yield rec("collect")

        side = GoalSpec(id="side_work", title="支线", tier="T1", score=5, skill=_SideWork.name,
                        done_items=("emerald>=1",), est_cost_s=50, stage="graduated")
        for gid, explorers in (
            ("iron_tools", (ScoutIsland, SurveyIsland)),
            ("iron_tools", (ScoutIsland,)),
            ("obtain_armor", (SurveyIsland,)),
        ):
            with self.subTest(goal=gid, blocked_explorers=tuple(cls.name for cls in explorers)):
                clock = _FakeClock()
                started = clock.now
                client = _GroundedClient()
                client.items["stone_pickaxe"] = 1
                state = _make_state()
                state.set_status(client.status())
                state.set_inventory(client.inventory())
                goal = GoalSpec(id=gid, title="工作台前置受阻", tier="T1", score=5, skill=_BlockedCraft.name,
                                done_items=("iron_boots>=1",), est_cost_s=10, stage="graduated")
                planner = CampaignPlanner(
                    registry={cls.name: cls for cls in (_BlockedCraft, _SideWork, *explorers)},
                    ledger=(goal, side), clock=clock,
                )
                for cls in explorers:
                    planner.record_environment_block(
                        cls(), EnvBlocked("没有可走路线", missing_predicate="dry_exit",
                                          searched_volume="近场", wake_on="chunk_moved"), state,
                    )
                # A same-cell retry would otherwise be due but the local exit budget is spent.
                cell = (state.world_scope()[0], 0, 64, 0)
                planner.rules._idle_unstick_attempts[cell] = deque([started - 50] * SCOUT_EXIT_LIMIT)

                if explorers == (ScoutIsland, SurveyIsland):
                    with _patch_clock(clock):
                        state.set_status({**client.status(), "is_day": False, "time_of_day": 14000})
                        decision = planner.rules.choose(state)
                        self.assertIsNone(decision.skill)
                        self.assertFalse(decision.env_stalled)

                        state.set_status(client.status())
                        state.set_sealed_shelter({"pos": state.pos, "cap": [0, 66, 0], "dim": "overworld"})
                        decision = planner.rules.choose(state)
                        self.assertIsNone(decision.skill)
                        self.assertFalse(decision.env_stalled)
                        state.set_sealed_shelter(None)
                    # A daytime stale sleep flag must not suppress environment stall recovery.
                    state.set_status({**client.status(), "is_sleeping": True})

                planner.rules._idle_unstick_since = cell, started - 50

                with _patch_clock(clock):
                    decision = planner.rules.choose(state)
                self.assertIsNone(decision.skill)
                self.assertFalse(decision.cooldown_blocked)
                self.assertTrue(decision.env_stalled)
                self.assertEqual(decision.blocked_goal_id, gid)

                if explorers == (ScoutIsland, SurveyIsland):
                    cfg = LoopConfig(idle_sleep_s=1.0, max_seconds=10.0, target_goal=side.id,
                                     stop_on_goal=True, enable_monitor=False, enable_roadside_scan=False)
                    loop = MainLoop(client, state, _StubExecutor(client), planner, config=cfg,
                                    log=lambda *_: None, sleep=clock.sleep, clock=clock)
                    with _patch_clock(clock):
                        result = loop.run()
                    self.assertEqual(result.stop_reason, "goal_reached")
                    self.assertEqual(loop.failure_escalations, ["relocate", "goal_abandoned"])
                    suspension = planner.rules._hub_suspensions[gid]
                    self.assertNotIn(gid, planner.rules._abandoned_goals)
                    self.assertLess(suspension.suspended_at - started, 2)
                    self.assertEqual(state.count("emerald"), 1)

    def test_ranked_goal_cross_chunk_scout_limit_switches_to_side_goal(self) -> None:
        scouts = []
        stalls = []

        class _CrossChunkScout(ScoutIsland):
            def run(self, ex, st):
                scouts.append(self.args["radius"])
                ex.client.pos[0] += 36
                st.set_status(ex.client.status())
                memo_for(st).record_landmark("unrelated_ruin", ex.client.pos)
                yield rec("move_to")

        class _Unavailable(Skill):
            name = "unavailable_goal"
            goal = "act:unavailable_goal"

            def can_start(self, state):
                return False

        class _SideWork(Skill):
            name = "side_work"
            goal = "act:side_work"

            def run(self, ex, st):
                ex.client.items["emerald"] = 1
                st.invalidate_inventory()
                yield rec("collect")

        class _WatchPlanner(_TwoGoalSwitchPlanner):
            def select(self, state, recent_failures):
                decision = super().select(state, recent_failures)
                if decision.env_stalled:
                    stalls.append((decision.blocked_goal_id, decision.skill))
                return decision

        blocked = GoalSpec(id="deflect_arrow", title="反弹箭矢", tier="T1", score=5,
                           skill=_Unavailable.name, done_items=("arrow>=1",), stage="graduated")
        side = GoalSpec(id="side_work", title="支线", tier="T1", score=5,
                        skill=_SideWork.name, done_items=("emerald>=1",), stage="graduated")
        clock = _FakeClock()
        client = _StubClient()
        client.items["stone_pickaxe"] = 1
        state = _make_state()
        state.set_inventory(client.inventory())
        planner = _WatchPlanner(
            goal_a=blocked, goal_b=side, strategy="legacy", clock=clock,
            registry={cls.name: cls for cls in (_CrossChunkScout, _Unavailable, _SideWork)},
        )
        cfg = LoopConfig(idle_sleep_s=1, max_seconds=20, max_steps=12, target_goal=side.id,
                         stop_on_goal=True, enable_monitor=False, enable_roadside_scan=False)
        loop = MainLoop(client, state, _StubExecutor(client), planner, config=cfg,
                        log=lambda *_: None, sleep=clock.sleep, clock=clock)
        with _patch_clock(clock):
            result = loop.run()

        self.assertEqual(scouts, [36] * 6)
        self.assertTrue(stalls)
        self.assertTrue(all(stall == (blocked.id, None) for stall in stalls))
        self.assertEqual(loop.failure_escalations, ["goal_abandoned"])
        self.assertEqual(result.stop_reason, "goal_reached")

    def test_ranked_goal_scout_budget_only_reopens_for_own_attempt_or_completion(self) -> None:
        class _Supply(Skill):
            name = "goal_supply"
            goal = "acq:lapis"

            def can_start(self, state):
                return state.count("redstone") > 0

        goal = GoalSpec(
            id="needs_lapis", title="目标", tier="T1", score=5, skill="not_registered",
            prereq_items=("lapis_lazuli>=1",), done_items=("emerald>=1",), stage="graduated",
            gather_fallbacks=(("lapis_lazuli>=1", _Supply.name, ()),),
        )
        for event in ("proposed", "started", "achieved"):
            with self.subTest(event=event):
                clock = _FakeClock()
                client = _StubClient()
                state = _make_state()
                planner = RulePlanner(
                    registry={cls.name: cls for cls in (ScoutIsland, _Supply)}, ledger=(goal,), clock=clock,
                )

                def choose_at_chunk(x):
                    client.pos[0] = x
                    state.set_status(client.status())
                    state.set_inventory(client.inventory())
                    return planner.choose(state)

                for i in range(6):
                    memo_for(state).record_landmark("unrelated_ruin", (36 * i, 64, 0))
                    self.assertIsInstance(choose_at_chunk(36 * i).skill, ScoutIsland)
                self.assertTrue(choose_at_chunk(216).env_stalled)

                if event == "achieved":
                    client.items["emerald"] = 1
                    self.assertIsNone(choose_at_chunk(216).blocked_goal_id)
                else:
                    client.items["redstone"] = 1
                    supply = choose_at_chunk(216)
                    self.assertIsInstance(supply.skill, _Supply, supply.reason)
                    if event == "started":
                        planner.record_goal_skill_start(supply)
                client.items.clear()
                after = choose_at_chunk(252)
                if event == "proposed":
                    self.assertTrue(after.env_stalled)
                else:
                    self.assertIsInstance(after.skill, ScoutIsland, after.reason)

    def test_environment_stall_preserves_shelter_wait_and_ready_local_unstick(self) -> None:
        clock = _FakeClock()
        state = _make_state()
        day = {**state.snapshot(), "is_day": True, "on_ground": True, "time_of_day": 1000}
        goal = GoalSpec(id="explore", title="勘探", tier="T1", score=5, skill=ScoutIsland.name,
                        done_items=("emerald>=1",), stage="graduated")
        planner = RulePlanner({ScoutIsland.name: ScoutIsland}, ledger=(goal,), clock=clock)
        state.set_status(day)
        planner.record_environment_block(
            ScoutIsland(), EnvBlocked("出口受阻", missing_predicate="dry_exit",
                                      searched_volume="近场", wake_on="chunk_moved"), state,
        )

        state.set_status({**day, "is_day": False, "time_of_day": 14000})
        decision = planner.choose(state)
        self.assertIsNone(decision.skill)
        self.assertFalse(decision.env_stalled)

        state.set_sealed_shelter({"pos": state.pos, "cap": [0, 66, 0], "dim": "overworld"})
        decision = planner.choose(state)
        self.assertIsNone(decision.skill)
        self.assertEqual(decision.idle_wake_on, "day")
        self.assertFalse(decision.env_stalled)

        state.set_status(day)
        state.set_sealed_shelter(None)
        self.assertTrue(planner.choose(state).env_stalled)
        clock.advance(46.0)
        decision = planner.choose(state)
        self.assertIsInstance(decision.skill, ScoutIsland)
        self.assertTrue(decision.environment_recovery)
        self.assertFalse(decision.env_stalled)

    def test_postcondition_failure_cools_and_switches_routes_with_or_without_observer(self) -> None:
        for observe in (False, True):
            with self.subTest(observe=observe), tempfile.TemporaryDirectory() as tmp:
                skill_base._COOLDOWN.clear()
                clock = _FakeClock()
                client = _StubClient()
                client.items.update(emerald=1, diamond=1)
                state = _make_state()
                runs = []
                verified = []
                failed_selections = []
                reason = "正常返回但绿宝石未增加"

                class _NoProgress(Skill):
                    name = "no_progress"
                    goal = "acq:emerald"

                    def run(self, _ex, st):
                        runs.append(self.name)
                        yield rec("probe", {"emerald": st.count("emerald")})

                    def verify_done(self, st, before_counts):
                        verified.append(self.name)
                        return reason if st.count("emerald") <= before_counts.get("emerald", 0) else ""

                class _Scout(Skill):
                    name = "scout_island"
                    goal = "explore:island"
                    params = {"radius": Param(int, "半径", default=36)}

                    def run(self, _ex, _st):
                        runs.append(self.name)
                        raise Replan("外迁受阻")

                    def verify_done(self, st, before_counts):
                        raise AssertionError("Interrupted skills must not be verified")

                class _GainDiamond(Skill):
                    name = "gain_diamond"
                    goal = "acq:diamond"

                    def run(self, ex, st):
                        runs.append(self.name)
                        ex.client.items["diamond"] += 1
                        st.invalidate_inventory()
                        yield rec("gain")

                    def verify_done(self, st, before_counts):
                        verified.append(self.name)
                        return "" if st.count("diamond") > before_counts.get("diamond", 0) else "钻石未增加"

                goal_a = GoalSpec(
                    id="silent_goal", title="静默失败目标", tier="T1", score=10,
                    skill=_NoProgress.name, done_items=("emerald>=2",), stage="graduated", max_fails_per_ep=0,
                )
                goal_b = GoalSpec(
                    id="fallback_goal", title="备选目标", tier="T1", score=5,
                    skill=_GainDiamond.name, done_items=("diamond>=2",), stage="graduated",
                )
                planner = _TwoGoalSwitchPlanner(
                    goal_a=goal_a, goal_b=goal_b, mode="campaign", strategy="legacy",
                    registry={cls.name: cls for cls in (_NoProgress, _Scout, _GainDiamond)},
                )
                select = planner.select

                def select_and_check(st, failures):
                    if runs and runs[-1] == _NoProgress.name and len(failed_selections) < runs.count(_NoProgress.name):
                        failed_selections.append((_NoProgress().is_cooling(), failures[-1] if failures else ""))
                    return select(st, failures)

                skill_base._COOLDOWN[_Scout.goal] = clock.now + 30.0
                observer = SoakObserver(tmp) if observe else None
                config = LoopConfig(
                    max_steps=6, max_seconds=60.0, idle_sleep_s=1.0, target_goal=goal_b.id,
                    stop_on_goal=True, enable_monitor=False, enable_roadside_scan=False,
                )
                loop = MainLoop(client, state, _StubExecutor(client), planner, config=config, observer=observer,
                                log=lambda *_: None, sleep=clock.sleep, clock=clock)
                with _patch_clock(clock), patch.object(planner, "select", side_effect=select_and_check):
                    result = loop.run()

                self.assertEqual((result.stop_reason, result.skills_replan, result.skills_completed),
                                 ("goal_reached", 4, 1))
                # Tier 2 interrupts the consecutive failures with a relocation attempt.
                self.assertEqual(runs, ["no_progress", "no_progress", "scout_island", "no_progress", "gain_diamond"])
                self.assertEqual(verified, ["no_progress"] * 3 + ["gain_diamond"])
                self.assertEqual(failed_selections, [(True, f"no_progress: {reason}")] * 3)
                self.assertEqual(planner.rules.ep_goal_fails[goal_a.id], 3)
                self.assertEqual(loop.failure_escalations, ["local_retry", "relocate", "goal_abandoned"])
                if observer is not None:
                    rows = map(json.loads, Path(tmp, "timeline.jsonl").read_text(encoding="utf-8").splitlines())
                    ends = [(r["outcome"], r["postcondition_error"]) for r in rows if r["event"] == "skill_end"]
                    failure = ("postcondition_failed", reason)
                    self.assertEqual(ends, [failure, failure, ("replan", ""), failure, ("completed", "")])

    def test_failed_escape_postcondition_keeps_intent_for_scout_fallback(self) -> None:
        clock = _FakeClock()
        client = _StubClient()
        state = _make_state()
        state.set_safety_intent({"kind": "flee", "why": "测试险情"})
        scouts = []

        class _Escape(Skill):
            name = "emergency_escape"
            goal = "safety:{intent}"
            params = {"intent": Param(str, "安全意图", default="flee")}
            cooldown_s = 1.0

            def run(self, _ex, _st):
                clock.advance(1.0)
                yield rec("escape")

            def verify_done(self, st, before_counts):
                return "仍处于威胁距离"

        class _Scout(Skill):
            name = "scout_island"
            goal = "explore:island"
            params = {"radius": Param(int, "半径", default=36)}

            def run(self, ex, st):
                scouts.append(st.safety_intent["kind"])
                ex.client.items["diamond"] = 1
                st.invalidate_inventory()
                yield rec("scout")

        goal = GoalSpec(id="safe", title="成功撤离", tier="T1", score=5,
                        skill=_Scout.name, done_items=("diamond>=1",), stage="graduated")
        planner = CampaignPlanner(mode="focus", focus_skill=_Escape.name, ledger=(goal,),
                                  registry={cls.name: cls for cls in (_Escape, _Scout)})
        config = LoopConfig(max_steps=4, target_goal=goal.id, stop_on_goal=True, enable_monitor=False,
                            enable_roadside_scan=False)
        loop = MainLoop(client, state, _StubExecutor(client), planner, config=config, log=lambda *_: None,
                        sleep=clock.sleep, clock=clock)
        with _patch_clock(clock):
            result = loop.run()

        self.assertEqual((result.stop_reason, result.skills_replan, result.skills_completed), ("goal_reached", 1, 1))
        self.assertEqual(scouts, ["flee"])
        self.assertIsNone(state.safety_intent)

    def test_tier2_skips_flee_without_scout_or_threat_and_switches_goals(self) -> None:
        clock = _FakeClock()
        client = _StubClient(pos=(0.0, 64.0, 0.0))
        state = _make_state(pos=(0.0, 64.0, 0.0))
        ex = _StubExecutor(client)

        counts = {"fail_a": 0, "escape": 0, "win_b": 0}

        class _FailA(Skill):
            name = "fail_a"
            goal = "act:a"
            cooldown_s = 30.0

            def run(self, _ex, _state):
                counts["fail_a"] += 1
                yield rec("try_a", {"n": counts["fail_a"]})
                raise Replan("stalled")

        class _EscapeStub(Skill):
            name = "emergency_escape"
            goal = "safety:escape"
            cooldown_s = 30.0
            params = {"intent": Param(str, "意图", default="flee")}

            def run(self, _ex, _state):
                counts["escape"] += 1
                yield rec("escape")

        class _WinB(Skill):
            name = "win_b"
            goal = "act:b"

            def run(self, _ex, st):
                counts["win_b"] += 1
                _ex.client.items["diamond"] = 1
                st.invalidate_inventory()
                st.refresh_inventory(_ex.client)
                yield rec("win_b", {"ok": True})

        goal_a = GoalSpec(
            id="goal_a", title="受阻目标 A", tier="T1", score=10,
            skill="fail_a", done_items=("emerald>=1",), stage="graduated",
        )
        goal_b = GoalSpec(
            id="goal_b", title="备选目标 B", tier="T1", score=5,
            skill="win_b", done_items=("diamond>=1",), stage="graduated",
        )
        reg = {"fail_a": _FailA, "emergency_escape": _EscapeStub, "win_b": _WinB}
        planner = _TwoGoalSwitchPlanner(goal_a=goal_a, goal_b=goal_b, mode="campaign", strategy="legacy", registry=reg)

        cfg = LoopConfig(
            idle_sleep_s=1.0,
            max_seconds=60.0,
            target_goal="goal_b",
            stop_on_goal=True,
            enable_monitor=False,
        )
        loop = MainLoop(client, state, ex, planner, config=cfg, log=lambda *_: None,
                        sleep=clock.sleep, clock=clock)
        with _patch_clock(clock):
            res = loop.run()

        self.assertEqual(res.stop_reason, "goal_reached")
        self.assertEqual(loop.failure_escalations, ["local_retry", "relocate", "goal_abandoned"])
        self.assertEqual(counts["escape"], 0)
        self.assertEqual(counts["win_b"], 1)
        self.assertLess(clock.total_slept, 10.0)

    # ------------------------------------------------------------------
    # 3. 单聚焦目标触达 Tier 3 goal_abandoned 时干净退出 goal_stopped_out
    # ------------------------------------------------------------------
    def test_single_focused_goal_abandoned_exits_with_goal_stopped_out(self) -> None:
        for strategy in ("legacy", "rule"):
            with self.subTest(strategy=strategy):
                skill_base._COOLDOWN.clear()
                reset_world_memo()
                clock = _FakeClock()
                client = _StubClient(pos=(0.0, 64.0, 0.0))
                state = _make_state(pos=(0.0, 64.0, 0.0))
                ex = _StubExecutor(client)
                scout_runs = {"n": 0}

                class _FailA(Skill):
                    name = "fail_a"
                    goal = "act:a"
                    cooldown_s = 30.0

                    def run(self, _ex, _state):
                        yield rec("try_a")
                        raise Replan("stuck") from ApiError("path_not_found", "no path")

                class _ScoutFail(Skill):
                    name = "scout_island"
                    goal = "explore:island"
                    cooldown_s = 30.0
                    params = {"radius": Param(int, "半径", default=36)}

                    def run(self, _ex, _state):
                        scout_runs["n"] += 1
                        yield rec("scout")
                        raise Replan("blocked")

                goal_a = GoalSpec(
                    id="goal_a", title="单聚焦目标 A", tier="T1", score=10,
                    skill="fail_a", done_items=("emerald>=1",), stage="graduated",
                )
                reg = {"fail_a": _FailA, "scout_island": _ScoutFail}
                planner = CampaignPlanner(
                    mode="campaign", strategy=strategy, target_goal="goal_a", registry=reg, ledger=(goal_a,)
                )
                skill_base._COOLDOWN["explore:island"] = clock.now + 30.0

                cfg = LoopConfig(
                    idle_sleep_s=1.0,
                    max_seconds=60.0,
                    target_goal="goal_a",
                    stop_on_goal=True,
                    enable_monitor=False,
                )
                loop = MainLoop(client, state, ex, planner, config=cfg, log=lambda *_: None,
                                sleep=clock.sleep, clock=clock)
                with _patch_clock(clock):
                    res = loop.run()

                self.assertEqual(res.stop_reason, "goal_stopped_out")
                self.assertEqual(loop.failure_escalations, ["local_retry", "relocate", "goal_abandoned"])
                self.assertEqual(scout_runs["n"], 1)
                self.assertIn("goal_a", planner.rules._abandoned_goals)
                self.assertLess(clock.total_slept, 10.0)

    # ------------------------------------------------------------------
    # 4. safe_mode 驻留空转不触发同位冷却空转状态机
    # ------------------------------------------------------------------
    def test_safe_mode_idle_does_not_trigger_cooldown_spin(self) -> None:
        clock = _FakeClock()
        client = _StubClient(pos=(0.0, 64.0, 0.0))
        state = _make_state(pos=(0.0, 64.0, 0.0))
        state.safe_mode_until = clock.now + 30.0
        ex = _StubExecutor(client)

        class _NeverRun(Skill):
            name = "never_run"
            goal = "act:never"
            cooldown_s = 30.0

            def run(self, _ex, _state):
                raise AssertionError("safe_mode 期间不应执行普通目标技能")

        goal_a = GoalSpec(
            id="goal_a", title="目标 A", tier="T1", score=10,
            skill="never_run", done_items=("emerald>=1",), stage="graduated",
        )
        reg = {"never_run": _NeverRun}
        planner = CampaignPlanner(mode="campaign", strategy="rule", target_goal="goal_a", registry=reg, ledger=(goal_a,))

        cfg = LoopConfig(
            idle_sleep_s=1.0,
            max_seconds=6.0,
            target_goal="goal_a",
            stop_on_goal=True,
            enable_monitor=False,
        )
        loop = MainLoop(client, state, ex, planner, config=cfg, log=lambda *_: None,
                        sleep=clock.sleep, clock=clock)
        with _patch_clock(clock):
            res = loop.run()

        self.assertEqual(res.stop_reason, "max_seconds_reached")
        self.assertGreaterEqual(len(clock.sleeps), 5)
        self.assertEqual(loop.failure_escalations, [])
        self.assertEqual(loop.failure_tier_state, "normal")
        self.assertEqual(loop._idle_spin_count, 0)

    # ------------------------------------------------------------------
    # 5. 实质脱困进展才重置 failure_tier_state
    # ------------------------------------------------------------------
    def test_moving_ten_blocks_resets_failure_tier_before_dispatch(self) -> None:
        clock = _FakeClock()
        client = _StubClient(pos=(0.0, 64.0, 0.0))
        state = _make_state(pos=(0.0, 64.0, 0.0))
        ex = _StubExecutor(client)

        class _FailUntilMoved(Skill):
            name = "fail_until_moved"
            goal = "act:move_check"
            cooldown_s = 30.0

            def run(self, _ex, st):
                if st.pos[0] < 10.0:
                    yield rec("try")
                    raise Replan("stuck at origin")
                _ex.client.items["emerald"] = 1
                st.invalidate_inventory()
                st.refresh_inventory(_ex.client)
                yield rec("done")

        class _ScoutNoMove(Skill):
            name = "scout_island"
            goal = "explore:island"
            cooldown_s = 30.0
            params = {"radius": Param(int, "半径", default=36)}

            def run(self, _ex, _state):
                yield rec("scout")
                raise Replan("scout blocked")

        goal = GoalSpec(
            id="goal_move", title="移动复位测试", tier="T1", score=10,
            skill="fail_until_moved", done_items=("emerald>=1",), stage="graduated",
        )
        reg = {"fail_until_moved": _FailUntilMoved, "scout_island": _ScoutNoMove}
        planner = CampaignPlanner(mode="campaign", strategy="legacy", target_goal="goal_move", registry=reg, ledger=(goal,))
        skill_base._COOLDOWN["explore:island"] = clock.now + 30.0

        observed_states_on_sleep: list[str] = []
        moved_flag = {"done": False}
        loop_ref: dict[str, MainLoop] = {}

        def _sleep_and_move(s: float) -> None:
            clock.sleep(s)
            lp = loop_ref["loop"]
            observed_states_on_sleep.append(lp.failure_tier_state)
            if lp.failure_tier_state == "local_retry":
                if client.pos[0] == 0.0:
                    client.pos = [3.0, 64.0, 0.0]
                elif client.pos[0] == 3.0:
                    moved_flag["done"] = True
                    client.pos = [10.0, 64.0, 0.0]

        cfg = LoopConfig(
            idle_sleep_s=1.0,
            max_seconds=120.0,
            target_goal="goal_move",
            stop_on_goal=True,
            enable_monitor=False,
        )
        loop = MainLoop(client, state, ex, planner, config=cfg, log=lambda *_: None,
                        sleep=_sleep_and_move, clock=clock)
        loop_ref["loop"] = loop

        orig_select = planner.select
        tiers_at_three_blocks = []

        def _select_and_expire_on_moved(st, recent_failures):
            if st.pos[0] == 3.0:
                tiers_at_three_blocks.append(loop.failure_tier_state)
            if moved_flag["done"] and loop.failure_tier_state == "normal" and lp_ready_to_finish["go"]:
                clock.advance(40.0)
            return orig_select(st, recent_failures)

        lp_ready_to_finish = {"go": False}

        def _track_reset(pos=None):
            if moved_flag["done"]:
                lp_ready_to_finish["go"] = True
            return MainLoop._reset_failure_tier(loop, pos)

        loop._reset_failure_tier = _track_reset  # type: ignore[method-assign]
        planner.select = _select_and_expire_on_moved  # type: ignore[method-assign]

        with _patch_clock(clock):
            res = loop.run()

        self.assertEqual(res.stop_reason, "goal_reached")
        self.assertIn("local_retry", observed_states_on_sleep)
        self.assertEqual(tiers_at_three_blocks, ["local_retry"])
        self.assertEqual(loop.failure_tier_state, "normal")
        self.assertEqual(loop._failure_tier, 0)
        self.assertTrue(lp_ready_to_finish["go"])

    def test_tier2_relocate_moving_ten_blocks_resets_failure_tier(self) -> None:
        clock = _FakeClock()
        client = _StubClient(pos=(0.0, 64.0, 0.0))
        state = _make_state(pos=(0.0, 64.0, 0.0))
        ex = _StubExecutor(client)
        tiers_at_goal_attempt = []

        class _FailOriginWinMoved(Skill):
            name = "fail_origin"
            goal = "act:origin"
            cooldown_s = 30.0

            def run(self, _ex, st):
                if st.pos[0] < 10.0:
                    yield rec("try")
                    raise Replan("stuck")
                tiers_at_goal_attempt.append(loop.failure_tier_state)
                _ex.client.items["emerald"] = 1
                st.invalidate_inventory()
                st.refresh_inventory(_ex.client)
                yield rec("done")

        class _ScoutMovesPlayer(Skill):
            name = "scout_island"
            goal = "explore:island"
            cooldown_s = 30.0
            params = {"radius": Param(int, "半径", default=36)}

            def run(self, _ex, st):
                _ex.client.pos = [10.0, 64.0, 0.0]
                yield rec("move", pos=[10.0, 64.0, 0.0])

        goal = GoalSpec(
            id="goal_reloc", title="外迁复位测试", tier="T1", score=10,
            skill="fail_origin", done_items=("emerald>=1",), stage="graduated",
        )
        reg = {"fail_origin": _FailOriginWinMoved, "scout_island": _ScoutMovesPlayer}
        planner = CampaignPlanner(mode="campaign", strategy="legacy", target_goal="goal_reloc", registry=reg, ledger=(goal,))
        skill_base._COOLDOWN["explore:island"] = clock.now + 30.0

        cfg = LoopConfig(
            idle_sleep_s=1.0,
            max_seconds=30.0,
            target_goal="goal_reloc",
            stop_on_goal=True,
            enable_monitor=False,
        )
        loop = MainLoop(client, state, ex, planner, config=cfg, log=lambda *_: None,
                        sleep=clock.sleep, clock=clock)
        with _patch_clock(clock):
            res = loop.run()

        self.assertEqual(res.stop_reason, "goal_reached")
        self.assertEqual(loop.failure_escalations, ["local_retry", "relocate"])
        self.assertEqual(tiers_at_goal_attempt, ["normal"])
        self.assertEqual(loop.failure_tier_state, "normal")
        self.assertEqual(loop._failure_tier, 0)
        self.assertGreaterEqual(state.count("emerald"), 1)

    # ------------------------------------------------------------------
    # 6. EnvBlocked 同格环境恢复外迁上限 (_max_env_recovery_per_cell)
    # ------------------------------------------------------------------
    def test_env_blocked_same_cell_recovery_cap_stops_scout_loop(self) -> None:
        class _FindOre(Skill):
            name = "find_ore"
            goal = "acq:iron_ingot"

            def run(self, _ex, _state):
                return iter(())

        class _ScoutStub(Skill):
            name = "scout_island"
            goal = "explore:island"
            params = {"radius": Param(int, "半径", default=36)}

            def run(self, _ex, _state):
                return iter(())

        goal = GoalSpec(
            id="iron", title="找铁", tier="T1", score=10,
            skill="find_ore", done_items=("iron_ingot>=1",), stage="graduated",
        )
        reg = {"find_ore": _FindOre, "scout_island": _ScoutStub}
        planner = RulePlanner(reg, ledger=(goal,), target_goal="iron")
        state = _make_state(pos=(1.0, 64.0, 1.0))

        err = EnvBlocked("暂无裸露铁矿", missing_predicate="exposed_iron", searched_volume="半径 32", wake_on="chunk_moved")
        planner.record_environment_block(_FindOre(), err, state)

        cap = planner._max_env_recovery_per_cell
        self.assertGreater(cap, 0)

        for i in range(cap):
            dec = planner.choose(state)
            self.assertIsNotNone(dec.skill, msg=f"第 {i + 1} 次同格环境恢复应派发 scout_island")
            self.assertEqual(dec.skill.name, "scout_island")
            self.assertTrue(dec.environment_recovery)

        # 达到同格上限后，必须停止在同格继续循环派发 scout_island
        for _ in range(2):
            capped_dec = planner.choose(state)
            self.assertIsNone(capped_dec.skill)
            self.assertEqual(capped_dec.source, "idle")
            self.assertFalse(capped_dec.environment_recovery)

        # 同区块重生仍然挂起找铁，但新生命应有独立的外迁预算。
        state.set_status({**state.snapshot(), "last_death": {"t": 1}})
        respawn_dec = planner.choose(state)
        self.assertEqual(getattr(respawn_dec.skill, "name", None), "scout_island")
        self.assertTrue(respawn_dec.environment_recovery)

        # 离开受阻点 24 格后唤醒；再次挂起时新区块拥有独立恢复预算。
        state.set_status({"dimension": "overworld", "pos": [25.0, 64.0, 1.0]})
        self.assertEqual(planner.blocked_targets(state, "iron"), {})
        planner.record_environment_block(_FindOre(), err, state)
        fresh_dec = planner.choose(state)
        self.assertIsNotNone(fresh_dec.skill)
        self.assertEqual(fresh_dec.skill.name, "scout_island")
        self.assertTrue(fresh_dec.environment_recovery)


if __name__ == "__main__":
    unittest.main()
