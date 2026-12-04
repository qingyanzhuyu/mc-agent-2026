"""Offline regressions for shelter wait cadence at indoor work deadlines."""
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.runtime import RuntimeConfig, State
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import CountingExecutor, drive


class NightShelterWaitTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.sleeps = []
        for name, fake in (("monotonic", lambda: self.now), ("sleep", self.sleep)):
            clock = patch(f"mcagent.skills.night_shelter.time.{name}", fake)
            clock.start()
            self.addCleanup(clock.stop)
        self.status = {
            "ready": True, "alive": True, "health": 20, "food": 20, "on_ground": True,
            "pos": [0.5, 64.0, 0.5], "dimension": "overworld", "is_day": False, "time_of_day": 18000,
        }
        self.client = Client(Config("http://offline.invalid", "", "", token_file=""))
        self.addCleanup(self.client.session.close)
        transport = patch.object(self.client, "call", side_effect=self.read_status)
        self.transport = transport.start()
        self.addCleanup(transport.stop)
        self.state = State(RuntimeConfig(status_coalesce_s=0.08))
        self.ex = CountingExecutor(self.client, self.state)
        self.state.refresh_status(self.client, max_age_s=0)
        self.stations = {"furnace": (1, 64, 0), "smoker": (-1, 64, 0)}
        self.state.set_sealed_shelter({
            "pos": self.status["pos"], "dim": "overworld", "cap": (0, 66, 0),
            "kind": "dig3_fill1", "work_stations": self.stations,
        })

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def read_status(self, route, **kwargs):
        self.assertEqual(route, "status")
        self.now += 0.001
        return dict(self.status)

    def lease(self, kind, ready_at):
        lease_book_for(self.state).register_lease(
            self.stations[kind], station_kind=kind, input_item="beef", count=1,
            started_at=ready_at - 10, ready_at=ready_at, consumer="gather_food",
        )

    def wait_ops(self, work_check):
        skill = NightShelter(max_wait_s=5)
        with patch.object(skill, "_wake_for_work", side_effect=work_check):
            steps = drive(skill._wait_inside(self.ex, self.state), self.ex, self.state, max_steps=8)
        return [step["op"] for step in steps]

    def test_due_work_bypasses_status_coalescing_and_wakes_without_wait(self):
        self.now += 0.02
        self.lease("furnace", self.now)
        self.status["time_of_day"] = 18100
        cached_at = self.state.status_at
        self.assertEqual(self.state.refresh_status(self.client, max_age_s=0)["time_of_day"], 18000)
        self.assertEqual(self.state.status_at, cached_at)

        self.assertEqual(self.wait_ops(lambda ex, state, st, info, now: st["time_of_day"] == 18100), [])
        self.assertEqual(self.state.st["time_of_day"], 18100)
        self.assertEqual(self.sleeps, [])

    def test_status_discarded_during_work_check_sleeps_before_retry(self):
        self.now += 1
        self.lease("furnace", self.now)
        self.status["time_of_day"] = 18100

        def read_with_action(route, **kwargs):
            self.state.patch_action({"food": 20}, action="use_item")
            self.transport.side_effect = self.read_status
            return self.read_status(route, **kwargs)

        self.transport.side_effect = read_with_action
        self.assertEqual(self.wait_ops(lambda ex, state, st, info, now: st["time_of_day"] == 18100), ["shelter_wait"])
        self.assertEqual(len(self.sleeps), 1)
        self.assertGreaterEqual(self.sleeps[0], 0.2)
        self.assertLessEqual(self.sleeps[0], 2.0)

    def test_second_lease_due_during_rejected_work_check_sleeps_before_retry(self):
        self.now += 1
        self.lease("furnace", self.now)
        second_due = self.now + 0.05
        self.lease("smoker", second_due)

        def wake_when_second_ready(ex, state, st, info, now):
            if now >= second_due:
                return True
            self.now = second_due + 0.01
            return False

        self.assertEqual(self.wait_ops(wake_when_second_ready), ["shelter_wait"])
        self.assertEqual(len(self.sleeps), 1)
        self.assertGreaterEqual(self.sleeps[0], 0.2)
        self.assertLessEqual(self.sleeps[0], 2.0)
