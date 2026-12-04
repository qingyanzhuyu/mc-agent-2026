"""Offline regressions for spawn stalls in the main loop."""
from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import PlanDecision
from mcagent.loop.auditor import SoakObserver
from mcagent.runtime import SafetyMonitor
from mcagent.skills import surface_return
from mcagent.skills.base import Skill, _COOLDOWN, rec
from tests.test_loop_edge_cases import EdgeCaseMockClient
from tests.test_loop_resilience import LoopHarness
from tests.test_surface_return import park_return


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
    def test_recovery_clears_return_only_after_relocation_or_death(self):
        for dx, dy, death, pending in ((12, 0, False, False), (0, 8, False, False),
                                       (11, 7, False, True), (0, -8, False, True),
                                       (0, 0, True, False)):
            with self.subTest(dx=dx, dy=dy, death=death):
                client = EdgeCaseMockClient(pos=(0.5, 80, 0.5))
                h = LoopHarness(client)
                h.state.set_status(client.status())
                park_return(self, client, h.ex, h.state)
                loop = h.loop()
                client.st["pos"] = [0.5 + dx, 80 + dy, 0.5]
                client.status_errors.append(ApiError("not_connected", "session disconnected"))

                self.assertIs(loop._recover_session_or_respawn({}, death_signaled=death), death)
                self.assertIs(surface_return.return_pending(h.state), pending)
                self.assertIs(surface_return.is_underground(h.state), pending)

    def test_recovery_retry_uses_the_position_before_disconnect(self):
        client = EdgeCaseMockClient(pos=(0.5, 80, 0.5))
        h = LoopHarness(client)
        h.state.set_status(client.status())
        park_return(self, client, h.ex, h.state)
        loop = h.loop()
        client.st["pos"] = [12.5, 80, 0.5]
        client.status_errors.append(ApiError("not_connected", "session disconnected"))
        with patch.object(client, "inventory", side_effect=ApiError("network", "inventory unavailable")):
            self.assertFalse(loop._recover_guarded({}))
        self.assertTrue(surface_return.return_pending(h.state))

        self.assertFalse(loop._recover_guarded({}))
        self.assertFalse(surface_return.return_pending(h.state))
        self.assertFalse(surface_return.is_underground(h.state))

    def test_async_loop_reconnects_once_and_resumes_only_after_status_and_inventory(self):
        for false_ready_flag in (False, True):
            with self.subTest(false_ready_flag=false_ready_flag):
                client = EdgeCaseMockClient(pos=(0.5, 80, 0.5), items={"oak_log": 3})
                h = LoopHarness(client, enable_monitor=True, respawn_poll_s=1, respawn_timeout_s=90,
                                outage_limit_s=120, enable_roadside_scan=False)
                status = client.status()
                landing = status if false_ready_flag else {**status, "pos": [12.5, 80, 0.5]}
                inv = client.inventory()
                start = h.clock()
                connects = []
                planning = []
                stalled = False

                def begin_stall():
                    nonlocal stalled
                    park_return(self, client, h.ex, h.state)
                    stalled = True
                    h.state.set_status({**status, "pos": [0, 0, 0], "ready": false_ready_flag})
                    h.state.invalidate_inventory()

                def read_status():
                    if stalled and h.clock() < (connects[0][0] + 2 if connects else start + 50):
                        return {**status, "pos": [0, 0, 0], "ready": false_ready_flag}
                    return landing if stalled else status

                def read_inventory():
                    if stalled and h.clock() < (connects[0][0] + 4 if connects else start + 50):
                        raise _not_ready()
                    return inv

                def connect(*, timeout):
                    connects.append((h.clock(), timeout))
                    return {"ok": True}

                def select(state, _failures):
                    planning.append((h.clock(), state.ready, state.pos, state.count("oak_log")))
                    self.assertIs(surface_return.return_pending(state), false_ready_flag)
                    self.assertIs(surface_return.is_underground(state), false_ready_flag)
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
                self.assertEqual(planning, [(connected_at + 4, True, landing["pos"], 3)])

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


class _RecoverySkill(Skill):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.goal = f"test:session_recovery:{name}"

    def run(self, ex, state):
        yield rec("move_to", ex.move_to(pos=state.pos, retries=0))


class TestDispatchRecovery(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def test_not_ready_keeps_async_dispatch_gated_after_recovery_timeout(self):
        for evidence, died in (("status", False), ("status_error", True), ("inventory_error", False)):
            with self.subTest(evidence=evidence, died=died), tempfile.TemporaryDirectory() as tmp:
                client = EdgeCaseMockClient(items={"oak_log": 3})
                h = LoopHarness(client, enable_monitor=True, respawn_poll_s=1, respawn_timeout_s=3,
                                enable_roadside_scan=False, enable_mob_relog=False)
                ready = client.status()
                old_inv = client.inventory()
                move = client.move_to
                get_block = client.get_block
                start = h.clock()
                stalled = False
                corroborated = False
                planned = []

                def read_status():
                    nonlocal corroborated
                    if stalled and not corroborated:
                        corroborated = True
                        if evidence == "status_error":
                            raise _not_ready()
                        if evidence == "inventory_error":
                            return ready
                    elapsed = h.clock() - start
                    st = ready if not stalled or elapsed >= 8 else {**ready, "ready": False, "pos": [0, 0, 0]}
                    if died and stalled and elapsed >= 1:
                        return {**st, "last_death": {"t": 1_700_000_000_000, "pos": ready["pos"], "cause": "fall"}}
                    return st

                def read_inventory():
                    if not stalled:
                        return old_inv
                    if h.clock() - start < 9:
                        raise _not_ready()
                    return {"items": []}

                def read_block(pos, *, use_cache=True):
                    if stalled and h.clock() - start < 10 and not use_cache:
                        raise ApiError("not_loaded", "spawn chunk not yet loaded")
                    return get_block(pos)

                def move_to(*args, **kwargs):
                    nonlocal stalled
                    if not stalled:
                        stalled = True
                        raise _not_ready()
                    return move(*args, **kwargs)

                def backoff(seconds):
                    if seconds == 4:
                        # Background observation leaves a clean inventory cache and an apparent
                        # ready status; neither proves that this recovery has passed its fences.
                        h.state.set_status(ready)
                        h.state.set_inventory(old_inv)
                    h.clock.sleep(seconds)

                def select(state, _failures):
                    planned.append((h.clock() - start, state.count("oak_log")))
                    if len(planned) > 3:
                        return PlanDecision(None, "rule", "end test", stop_episode=True)
                    name = "gather_wood" if len(planned) <= 2 else "scout_island"
                    return PlanDecision(_RecoverySkill(name), "rule", "test")

                with (
                    patch.object(SafetyMonitor, "start"),
                    patch.object(client, "status", side_effect=read_status),
                    patch.object(client, "inventory", side_effect=read_inventory),
                    patch.object(client, "get_block", side_effect=read_block),
                    patch.object(client, "move_to", side_effect=move_to),
                    patch.object(h.planner, "select", side_effect=select),
                    patch.object(h.planner, "record_skill_outcome", wraps=h.planner.record_skill_outcome) as outcome,
                    patch("mcagent.loop.engine.memo_for"),
                    patch("mcagent.loop.engine.time.monotonic", h.clock),
                ):
                    observer = SoakObserver(tmp)
                    loop = h.loop(observer=observer)
                    loop._custom_sleep = backoff
                    result = loop.run()

                events = [json.loads(line) for line in observer.timeline_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([(e["skill"], e["elapsed_s"], e["pos"]) for e in events if e["event"] == "skill_start"],
                                 [("gather_wood", 0, ready["pos"]), ("gather_wood", 10.8, ready["pos"]),
                                  ("scout_island", 10.8, ready["pos"])])
                self.assertEqual(planned, [(0, 3), (10.75, 0), (10.75, 0), (10.75, 0)])
                self.assertEqual([(e["skill"], e["error_code"]) for e in events if e["event"] == "skill_end"],
                                 [("gather_wood", "not_ready"), ("gather_wood", ""), ("scout_island", "")])
                self.assertEqual(result.transient_faults, 1)
                self.assertEqual(result.deaths_recovered, int(died))
                self.assertEqual(observer.deaths_count, int(died))
                self.assertEqual(client.connect_count, 0)
                self.assertEqual([(call.args[0], call.kwargs["ok"]) for call in outcome.call_args_list],
                                 [("gather_wood", True), ("scout_island", True)])

    def test_action_not_ready_with_healthy_session_remains_an_ordinary_skill_failure(self):
        client = EdgeCaseMockClient()
        h = LoopHarness(client, enable_monitor=True, enable_roadside_scan=False, enable_mob_relog=False)
        skill = _RecoverySkill("gather_wood")
        get_block = client.get_block
        with (
            patch.object(SafetyMonitor, "start"),
            patch.object(client, "move_to", side_effect=_not_ready()),
            patch.object(client, "inventory", wraps=client.inventory) as inventory,
            patch.object(client, "get_block", side_effect=lambda pos, *, use_cache=None: get_block(pos)) as block,
            patch.object(h.planner, "select", side_effect=[
                PlanDecision(skill, "rule", "test"), PlanDecision(None, "rule", "end test", stop_episode=True),
            ]),
            patch("mcagent.loop.engine.memo_for"),
        ):
            result = h.loop().run()

        self.assertEqual(result.skills_replan, 1)
        self.assertEqual(result.deaths_recovered, 0)
        self.assertTrue(skill.is_cooling())
        self.assertEqual(inventory.call_count, 2)  # startup and a real read despite a clean cache
        # The startup fence explicitly bypasses the cache; the canopy probe also reads terrain.
        self.assertEqual(sum(c.kwargs.get("use_cache") is False for c in block.call_args_list), 1)
        self.assertEqual(client.connect_count, 0)

    def test_unready_status_arriving_during_selection_prevents_dispatch(self):
        client = EdgeCaseMockClient()
        h = LoopHarness(client, enable_monitor=True, respawn_poll_s=1, respawn_timeout_s=5,
                        enable_roadside_scan=False, enable_mob_relog=False)
        ready = client.status()
        unready = {**ready, "ready": False, "pos": [0, 0, 0]}
        start = h.clock()
        selecting = False

        def read_status():
            return unready if selecting and h.clock() < start + 2 else ready

        def select(_state, _failures):
            nonlocal selecting
            if selecting:
                return PlanDecision(None, "rule", "end test", stop_episode=True)
            selecting = True
            h.state.set_status(unready)
            return PlanDecision(_RecoverySkill("gather_wood"), "rule", "selected before status changed")

        with (
            patch.object(SafetyMonitor, "start"),
            patch.object(client, "status", side_effect=read_status),
            patch.object(h.planner, "select", side_effect=select),
            patch("mcagent.loop.engine.memo_for"),
            patch("mcagent.loop.engine.time.monotonic", h.clock),
        ):
            result = h.loop().run()

        self.assertEqual(h.ex.acts, [])
        self.assertEqual(h.clock() - start, 2)
        self.assertEqual(result.deaths_recovered, 0)
        self.assertEqual(client.connect_count, 0)
