"""Offline failure injection at the main loop's readiness and dispatch boundaries."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import LoopConfig, MainLoop, PlanDecision, reset_world_memo
from mcagent.runtime import EnvBlocked, State
from mcagent.skills.base import Skill, _COOLDOWN
from mcagent.skills.testing import CountingExecutor, GridWorld


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class _ProbeWorld(GridWorld):
    def __init__(self, clock):
        super().__init__(pos=(-0.25, 64.75, -16.25))
        self.clock = clock
        self.probes = []
        self.probe_fault = None

    def wait_ready(self, timeout=120):
        return self.status()

    def get_block(self, pos, *, use_cache=True):
        self.probes.append((self.clock(), pos, use_cache))
        if self.probe_fault is not None:
            self.probe_fault()
        return super().get_block(pos)


class _ScriptedPlanner:
    mode = "campaign"

    def __init__(self, choose):
        self.choose = choose
        self.environment_blocks = []

    def select(self, state, recent_failures):
        skill = self.choose()
        if skill is None:
            return PlanDecision(None, "idle", "script ended", stop_episode=True)
        # Like a safety override, the script deliberately ignores goal cooldowns.
        return PlanDecision(skill, "safety", "script", safety_escape=True)

    def record_environment_block(self, skill, error, state):
        self.environment_blocks.append(error.missing_predicate)


class _ProbeSkill(Skill):
    name = "_spin_probe"
    goal = "test:spin_probe"
    cooldown_s = 2.0

    def __init__(self, execute, *, post_error=""):
        super().__init__()
        self.execute = execute
        self.post_error = post_error

    def run(self, ex, state):
        self.execute()
        yield from ()

    def verify_done(self, state, before_counts):
        return self.post_error


class TestEngineReadinessAndSpinGuard(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.world = _ProbeWorld(self.clock)
        self.addCleanup(reset_world_memo)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.enterContext(patch("mcagent.skills.base.time.time", self.clock))

    def run_loop(self, planner, **config):
        state = State()
        return MainLoop(
            self.world, state, CountingExecutor(self.world, state), planner,
            config=LoopConfig(enable_monitor=False, idle_sleep_s=0, enable_roadside_scan=False,
                              failure_cooldown_cap_s=0, **config),
            clock=self.clock, sleep=self.clock.sleep, log=lambda *_: None,
        ).run()

    def test_startup_waits_for_uncached_chunk_at_latest_coordinates(self):
        def loading():
            attempt = len(self.world.probes)
            if attempt == 2:
                self.world.st["pos"] = [16.2, 65.1, 0.1]
            if attempt <= 2:
                raise ApiError("not_loaded", "chunk has not arrived")

        self.world.probe_fault = loading
        planned_at = []
        self.run_loop(_ScriptedPlanner(lambda: planned_at.append(self.clock())))

        self.assertEqual(planned_at, [0.75])
        self.assertEqual(self.world.probes, [
            (0, [-1, 63, -17], False), (0.25, [-1, 63, -17], False), (0.75, [16, 64, 0], False),
        ])
        self.assertEqual(self.clock.sleeps, [0.25, 0.5])

    def test_recovery_timeout_keeps_dispatch_gated_despite_ready_status(self):
        for error_code, expected_deaths in (("not_connected", 0), ("dead", 1)):
            with self.subTest(error_code=error_code):
                self.clock.now = 0
                self.world = _ProbeWorld(self.clock)
                planned_at = []

                def loading_after_recovery():
                    if planned_at and self.clock() < 9:
                        code = "not_connected" if self.clock() < 0.25 else "not_ready"
                        raise ApiError(code, "still loading")

                def interrupted():
                    self.world.st["pos"] = [48.3, 70.1, -0.2]
                    raise ApiError(error_code, "world changed during skill")

                def choose():
                    planned_at.append(self.clock())
                    return _ProbeSkill(interrupted) if len(planned_at) == 1 else None

                self.world.probe_fault = loading_after_recovery
                result = self.run_loop(_ScriptedPlanner(choose), transient_retries=0)

                self.assertEqual(result.deaths_recovered, expected_deaths)
                self.assertEqual(planned_at, [0, 9])
                self.assertEqual(self.world.probes[1:], [
                    (at, [48, 69, -1], False)
                    for at in (0, 0.25, 0.75, 1.75, 2.75, 3.75, 4.75, 5.75, 6.75, 7.75, 9)
                ])

    def test_fatal_probe_error_is_not_retried(self):
        def fatal_probe():
            raise ApiError("unknown_api", "unexpected route")

        self.world.probe_fault = fatal_probe
        with self.assertRaisesRegex(ApiError, "unknown_api"):
            self.run_loop(_ScriptedPlanner(lambda: self.fail("must not dispatch")))
        self.assertEqual(len(self.world.probes), 1)
        self.assertEqual(self.clock.sleeps, [])

    def test_fast_postcondition_failures_throttle_safety_override(self):
        dispatched = []
        deadlines = []

        def execute():
            dispatched.append(self.clock())
            self.clock.now += 0.05

        def choose():
            if dispatched:
                deadlines.append(_COOLDOWN[_ProbeSkill.goal])
            if len(dispatched) < 9:
                return _ProbeSkill(execute, post_error="no items acquired")
            return None

        result = self.run_loop(_ScriptedPlanner(choose))

        self.assertEqual((result.skills_completed, result.skills_replan), (0, 9))
        self.assertEqual(self.clock.sleeps, [0.5, 1, 2, 4, 8, 8, 8])
        self.assertEqual([round(b - a, 2) for a, b in zip(dispatched, dispatched[1:])],
                         [0.05, 0.05, 0.55, 1.05, 2.05, 4.05, 8.05, 8.05])
        self.assertEqual([round(end - at - 0.05, 2) for end, at in zip(deadlines, dispatched)],
                         [0, 0, 12, 16, 20, 24, 28, 30, 30])

    def test_streak_resets_on_key_change_success_and_one_second_failure(self):
        def blocked():
            return EnvBlocked("no cover", missing_predicate="cover", searched_volume="same cell", wake_on="day")

        attempts = iter([
            ("a", "not_loaded", 0), ("a", "not_loaded", 0), ("b", "not_loaded", 0),
            ("a", "not_loaded", 0), ("a", "not_loaded", 0), ("a", "out_of_reach", 0),
            ("a", "not_loaded", 0), ("a", "not_loaded", 0), ("a", blocked, 0), ("a", blocked, 0),
            ("a", blocked, 1), ("a", blocked, 0), ("a", blocked, 0), ("a", None, 0),
            ("a", blocked, 0), ("a", blocked, 0), ("a", blocked, 0),
        ])

        def choose():
            attempt = next(attempts, None)
            if attempt is None:
                return None
            name, error, duration = attempt

            def execute():
                self.clock.now += duration
                if callable(error):
                    raise error() from ApiError("not_loaded", "same API code, different outcome")
                if error:
                    raise ApiError(error, "replan")

            skill = _ProbeSkill(execute)
            skill.name = name
            return skill

        planner = _ScriptedPlanner(choose)
        self.run_loop(planner)
        self.assertEqual(planner.environment_blocks, ["cover"] * 8)
        self.assertEqual(self.clock.sleeps, [0.5])
        self.assertAlmostEqual(_COOLDOWN[_ProbeSkill.goal] - self.clock(), 11.5)
