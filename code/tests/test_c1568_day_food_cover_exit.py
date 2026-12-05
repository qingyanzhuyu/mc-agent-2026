"""C-1568: a daylight food-cover pit must not hold the whole day behind a walled-off mob.

ep-001058 (hs6_38605, 1.0 h / 15 score) sealed a desperate-food cover pit at t=17.6 s and then
stayed inside it for 1784 of 1801 s: spiders sat 11.9-12.9 m below in a cave, so C-1515's
16 m food_cover ring never cleared and the day wait only ended at `max_wait_s`, returning
"stay" so the planner re-dispatched the same wait. These tests pin the day exit cases.
"""
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.runtime import RuntimeConfig, State
from mcagent.skills.night_shelter import BURY_MODE, NightShelter, recent_hungry_pit_exit
from mcagent.skills.testing import CountingExecutor


class DayFoodCoverPitTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.sleeps = []
        for name, fake in (("monotonic", lambda: self.now), ("sleep", self.sleep)):
            clock = patch(f"mcagent.skills.night_shelter.time.{name}", fake)
            clock.start()
            self.addCleanup(clock.stop)
        self.status = {
            "ready": True, "alive": True, "health": 6.0, "food": 15, "on_ground": True,
            "pos": [0.5, 62.0, 0.5], "dimension": "overworld", "is_day": True, "time_of_day": 8000,
            "nearest_hostile": None,
        }
        self.entities = []
        self.client = Client(Config("http://offline.invalid", "", "", token_file=""))
        self.addCleanup(self.client.session.close)
        transport = patch.object(self.client, "call", side_effect=self.read)
        transport.start()
        self.addCleanup(transport.stop)
        self.state = State(RuntimeConfig(status_coalesce_s=0.08))
        self.ex = CountingExecutor(self.client, self.state)
        self.state.refresh_status(self.client, max_age_s=0)
        self.state.set_sealed_shelter({
            "pos": [0.5, 62.0, 0.5], "dim": "overworld", "cap": [0, 64, 0],
            "kind": BURY_MODE, "entrance": [0, 64, 0], "food_cover": True,
            "exit_cells": ([0, 63, 0], [0, 62, 0], [0, 64, 0]),
            "exit_plan": {"mode": BURY_MODE, "support": [0, 61, 0], "anchor_cell": [0, 63, 0],
                          "dig_cells": ([0, 61, 0], [0, 60, 0]), "cap_item": "dirt",
                          "anchor_item": None},
        })

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def read(self, route, body=None, **kwargs):
        if route == "inventory":
            return {"slots": []}
        if route == "get_entities":
            return {"entities": list(self.entities)}
        self.assertEqual(route, "status")
        self.now += 0.001
        return dict(self.status)

    def spider(self, pos, dist=None):
        self.status["nearest_hostile"] = {
            "id": 191217, "name": "spider", "pos": pos,
            "dist": dist if dist is not None else round(
                sum((a - b) ** 2 for a, b in zip(pos, self.status["pos"])) ** 0.5, 1),
        }
        self.entities = [dict(self.status["nearest_hostile"])]
        self.state.refresh_status(self.client, max_age_s=0)

    def wait(self, max_wait_s=600.0, beats=200):
        skill = NightShelter(max_wait_s=max_wait_s, poll_interval_s=1.0)
        flow = skill._wait_inside(self.ex, self.state)
        steps = []
        for _ in range(beats):
            try:
                steps.append(next(flow))
            except StopIteration as stop:
                return stop.value, steps
        self.fail("_wait_inside 未在预期拍数内结束")

    def test_day_pit_exits_when_the_nearest_mob_is_walled_off(self):
        # Live geometry from ep-001058: spider at 12.9 m, 12 blocks below the pit floor.
        self.spider([-4.3, 50.1, 0.3])

        outcome, steps = self.wait()

        self.assertEqual(outcome, "exit")
        self.assertEqual(len(steps), 0)
        self.assertTrue(recent_hungry_pit_exit(self.state),
                        "白天出坑后应交回作业窗口，而不是下一拍原地重封")

    def test_day_pit_still_waits_for_a_mob_inside_melee_reach(self):
        # A mob 6 m away at eye level is not proven isolated; keep the seal.
        self.spider([6.0, 62.0, 0.5], dist=6.0)

        outcome, steps = self.wait(max_wait_s=30.0)

        self.assertEqual(outcome, "stay")
        self.assertGreater(len(steps), 1)
        self.assertFalse(recent_hungry_pit_exit(self.state))

    def test_day_pit_keeps_waiting_while_the_mob_is_not_proven_walled_off(self):
        # 10 m at eye level: beyond melee reach, but no full block proven between the mob and
        # the pit mouth, so the 16 m ring alone must not open the cap.
        self.spider([10.0, 62.5, 0.5], dist=10.0)

        outcome, steps = self.wait(max_wait_s=30.0)

        self.assertEqual(outcome, "stay")
        self.assertGreater(len(steps), 1)
        self.assertFalse(recent_hungry_pit_exit(self.state))

    def test_clear_day_pit_exits_as_before(self):
        outcome, steps = self.wait(max_wait_s=600.0)

        self.assertEqual(outcome, "exit")
        self.assertEqual(len(steps), 0)
        self.assertFalse(recent_hungry_pit_exit(self.state))


if __name__ == "__main__":
    unittest.main()
