"""Monotonic-clock regression tests for ready, zero-dispatch intervals."""
from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, PlanDecision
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


class _MineExit(Skill):
    name = "return_to_surface"
    goal = "mine:exit"

    def run(self, ex, state):
        if not state.count("stone_pickaxe"):
            raise EnvBlocked("矿道返表受阻：无可走安全踏步（含低耐久工具保护）",
                             missing_predicate="mine_exit_route", searched_volume="已知矿道与四向近场阶梯",
                             wake_on="cell_or_inventory_changed")
        yield rec("resume_mine_exit", {})


class DispatchIdleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clock = _Clock()
        timer = patch("time.monotonic", self.clock)
        timer.start()
        self.addCleanup(timer.stop)
        self.state = State(RuntimeConfig(status_ttl_s=0))
        self.world = RichGridWorld(pos=(-3.5, 32., 1.5))
        self.observer = SoakObserver(tmp.name, ledger=())

    def _run(self, planner, *, max_seconds, sleep=None):
        return MainLoop(
            self.world, self.state, CountingExecutor(self.world, self.state), planner,
            config=LoopConfig(max_seconds=max_seconds, max_steps=1, idle_sleep_s=5, enable_monitor=False,
                              enable_roadside_scan=False, enable_mob_relog=False),
            observer=self.observer, clock=self.clock, sleep=sleep or self.clock.advance, log=lambda *_: None,
        ).run()

    def _incidents(self):
        return [json.loads(path.read_text(encoding="utf-8"))
                for path in self.observer.incidents_dir.glob("INC-*-P1-dispatch_idle_stall-*.json")]

    def _mine_planner(self):
        return CampaignPlanner(mode="focus", focus_skill=_MineExit.name, ledger=(),
                               registry={_MineExit.name: _MineExit}, clock=self.clock)

    def test_reports_at_sixty_and_updates_same_bundle_on_dispatch(self):
        def sleep(seconds):
            if self.clock.now == 1060:
                opened, = self._incidents()
                self.assertEqual(opened["first_seen_s"], 60)
            self.clock.advance(seconds)
            if self.clock.now == 1075:
                self.world.items["stone_pickaxe"] = 1
                self.state.invalidate_inventory()

        result = self._run(self._mine_planner(), max_seconds=100, sleep=sleep)
        self.assertEqual(result.steps, 1)
        incident, = self._incidents()
        detail = incident["detail"]
        self.assertEqual(incident["count"], 1)
        self.assertEqual(detail["started_elapsed_s"], 0)
        self.assertEqual(detail["duration_s"], 75)
        self.assertEqual(detail["end_reason"], "skill_start")
        self.assertEqual(detail["goal_id"], _MineExit.name)
        self.assertEqual(detail["foot_cell"], [-4, 32, 1])
        self.assertEqual(detail["wake_on"], "cell_or_inventory_changed")
        self.assertEqual(detail["environment"]["missing_predicate"], "mine_exit_route")
        self.assertIn("低耐久工具保护", detail["environment"]["message"])

    def test_run_end_keeps_full_interval_and_no_surface_dispatch(self):
        result = self._run(self._mine_planner(), max_seconds=685)
        self.assertEqual(result.stop_reason, "max_seconds_reached")
        rows = [json.loads(line) for line in self.observer.timeline_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["skill"] for row in rows if row["event"] == "skill_start"], [_MineExit.name])
        incident, = self._incidents()
        self.assertEqual(incident["detail"]["duration_s"], 685)
        self.assertEqual(incident["detail"]["end_reason"], "run_end")

    def test_short_cooldown_does_not_report(self):
        planner = self._mine_planner()
        idle = PlanDecision(None, "idle", "短冷却", cooldown_blocked=True, cooldown_remaining_s=20.)
        self.world.items["stone_pickaxe"] = 1
        with patch.object(planner, "select", side_effect=lambda *_: idle if self.clock.now < 1020
                          else PlanDecision(_MineExit(), "rule", "冷却结束")):
            result = self._run(planner, max_seconds=80)
        self.assertEqual(result.steps, 1)
        self.assertEqual(self._incidents(), [])

    def test_reconnect_time_is_not_part_of_either_idle_interval(self):
        planner = self._mine_planner()
        status = self.world.status
        reconnected = False

        def status_with_disconnect(*args, **kwargs):
            if self.clock.now >= 1045 and not reconnected:
                raise ApiError("not_connected", "socket closed")
            return status(*args, **kwargs)

        def ensure_connected():
            nonlocal reconnected
            self.clock.advance(80)
            reconnected = True
            return {"ok": True}

        with (patch.object(self.world, "status", side_effect=status_with_disconnect),
              patch.object(self.world, "ensure_connected", ensure_connected, create=True)):
            result = self._run(planner, max_seconds=170)
        self.assertTrue(reconnected)
        self.assertEqual(result.steps, 0)
        self.assertEqual(self._incidents(), [])

    def test_normal_shelter_countdown_and_safe_mode_do_not_report(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        self.world.st.update(time_of_day=20000, is_day=False)
        self.state.set_status(self.world.status())
        self.state.set_sealed_shelter({"dim": "overworld", "pos": self.world.st["pos"], "kind": "alcove"})

        def sleep(seconds):
            self.clock.advance(seconds)
            self.world.st["time_of_day"] += int(20 * seconds)

        self._run(planner, max_seconds=75, sleep=sleep)
        self.assertEqual(self._incidents(), [])
        self.state.set_sealed_shelter(None)
        self.world.st.update(time_of_day=400, is_day=True)
        self.state.safe_mode_until = self.clock.now + 70
        self._run(planner, max_seconds=75)
        self.assertEqual(self._incidents(), [])

    def test_verified_foot_cell_or_inventory_change_restarts_the_timer(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)

        def sleep(seconds):
            self.clock.advance(seconds)
            if self.clock.now == 1045:
                self.world.st["pos"] = [-2.5, 32., 1.5]
            elif self.clock.now == 1090:
                self.world.items["stone_pickaxe"] = 1
                self.state.invalidate_inventory()

        self._run(planner, max_seconds=140, sleep=sleep)
        self.assertEqual(self._incidents(), [])
