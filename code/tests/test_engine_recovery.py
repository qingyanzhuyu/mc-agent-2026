"""Offline regressions for spawn stalls in the main loop."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import PlanDecision
from mcagent.runtime import SafetyMonitor
from tests.test_loop_edge_cases import EdgeCaseMockClient
from tests.test_loop_resilience import LoopHarness


def _not_ready() -> ApiError:
    return ApiError("not_ready", "Bot is connecting / waiting for spawn")


class TestNotReadyRefresh(unittest.TestCase):
    def test_inventory_not_ready_escalates_within_two_reads(self):
        for status, expected_reads in (
            ({"pos": [0, 0, 0]}, 1),
            ({"ready": False}, 1),
            ({"alive": False}, 1),
            ({}, 2),
        ):
            with self.subTest(status=status):
                client = EdgeCaseMockClient()
                h = LoopHarness(client)
                h.state.set_status({**client.status(), **status})
                with patch.object(client, "inventory", side_effect=_not_ready()) as read:
                    with self.assertRaises(ApiError) as raised:
                        h.loop()._refresh_with_backoff(inventory_only=True)
                self.assertEqual(raised.exception.code, "not_ready")
                self.assertEqual(read.call_count, expected_reads)
                self.assertEqual(h.clock.sleeps, [1.0] if expected_reads == 2 else [])

    def test_successful_refresh_breaks_not_ready_streak(self):
        client = EdgeCaseMockClient()
        h = LoopHarness(client)
        h.state.set_status(client.status())
        inv = client.inventory()
        loop = h.loop()
        with patch.object(client, "inventory", side_effect=[_not_ready(), inv, _not_ready(), inv]):
            self.assertTrue(loop._refresh_with_backoff(inventory_only=True))
            h.state.invalidate_inventory()
            self.assertTrue(loop._refresh_with_backoff(inventory_only=True))
        self.assertEqual(h.clock.sleeps, [1.0, 1.0])
        self.assertEqual(client.connect_count, 0)

    def test_consecutive_not_ready_across_ticks_without_transient_retries(self):
        client = EdgeCaseMockClient()
        h = LoopHarness(client, transient_retries=0)
        h.state.set_status(client.status())
        loop = h.loop()
        with patch.object(client, "inventory", side_effect=_not_ready()):
            self.assertFalse(loop._refresh_with_backoff(inventory_only=True))
            with self.assertRaises(ApiError) as raised:
                loop._refresh_with_backoff(inventory_only=True)
        self.assertEqual(raised.exception.code, "not_ready")


class TestSpawnRecovery(unittest.TestCase):
    def test_async_loop_reconnects_once_and_resumes_only_after_status_and_inventory(self):
        for false_ready_flag in (False, True):
            with self.subTest(false_ready_flag=false_ready_flag):
                client = EdgeCaseMockClient(items={"oak_log": 3})
                h = LoopHarness(client, enable_monitor=True, respawn_poll_s=1, respawn_timeout_s=90,
                                outage_limit_s=120)
                status = client.status()
                inv = client.inventory()
                start = h.clock()
                connects = []
                planning = []
                stalled = False

                def begin_stall():
                    nonlocal stalled
                    stalled = True
                    h.state.set_status({**status, "pos": [0, 0, 0], "ready": false_ready_flag})
                    h.state.invalidate_inventory()

                def read_status():
                    if stalled and h.clock() < (connects[0][0] + 2 if connects else start + 50):
                        return {**status, "pos": [0, 0, 0], "ready": false_ready_flag}
                    return status

                def read_inventory():
                    if stalled and h.clock() < (connects[0][0] + 4 if connects else start + 50):
                        raise _not_ready()
                    return inv

                def connect(*, timeout):
                    connects.append((h.clock(), timeout))
                    return {"ok": True}

                def select(state, _failures):
                    planning.append((h.clock(), state.ready, state.pos, state.count("oak_log")))
                    return PlanDecision(skill=None, source="rule", reason="end test", stop_episode=True)

                with (
                    patch.object(SafetyMonitor, "start", side_effect=begin_stall),
                    patch.object(client, "status", side_effect=read_status),
                    patch.object(client, "inventory", side_effect=read_inventory),
                    patch.object(client, "connect", side_effect=connect),
                    patch.object(h.planner, "select", side_effect=select),
                    patch("mcagent.loop.engine.memo_for"),
                    patch("mcagent.loop.engine.time.sleep", h.clock.sleep),
                    patch("mcagent.loop.engine.time.monotonic", h.clock),
                ):
                    result = h.loop().run()

                self.assertEqual(result.stop_reason, "goal_stopped_out")
                self.assertEqual(result.transient_faults, 0)
                self.assertEqual(len(connects), 1)
                connected_at, timeout = connects[0]
                self.assertGreaterEqual(connected_at - start, 20)
                self.assertLessEqual(connected_at - start, 21)
                self.assertEqual(timeout, 20)
                self.assertEqual(planning, [(connected_at + 4, True, status["pos"], 3)])

    def test_persistent_spawn_stall_times_out_without_a_second_connect(self):
        client = EdgeCaseMockClient()
        h = LoopHarness(client, respawn_poll_s=1, respawn_timeout_s=90)
        status = {**client.status(), "pos": [0, 0, 0], "ready": False}
        h.state.set_status(status)
        start = h.clock()
        with (
            patch.object(client, "status", return_value=status),
            patch("mcagent.loop.engine.time.sleep", h.clock.sleep),
            patch("mcagent.loop.engine.time.monotonic", h.clock),
        ):
            with self.assertRaises(ApiError) as raised:
                h.loop()._recover_session_or_respawn({}, initial_err=_not_ready())
        self.assertEqual(raised.exception.code, "not_ready")
        self.assertEqual(client.connect_count, 1)
        self.assertLessEqual(h.clock() - start, 35)
