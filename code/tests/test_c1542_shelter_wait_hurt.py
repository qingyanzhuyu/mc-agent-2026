"""C-1542: a sealed surface pit must leave shelter_wait once something reaches the player.

ep-001019 sat in a dig2_anchor_fill1 pit while a spider at 1.5-1.6 m landed 25 x 0.7 hp hits
(18.3 -> 0.69 hp -> death); _wait_inside only looked for fire/water/suffocation and never for
damage. These tests drive the wait loop offline and pin the exit / no-exit cases.
"""
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.runtime import RuntimeConfig, State
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import CountingExecutor


class SurfacePitWaitTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.sleeps = []
        for name, fake in (("monotonic", lambda: self.now), ("sleep", self.sleep)):
            clock = patch(f"mcagent.skills.night_shelter.time.{name}", fake)
            clock.start()
            self.addCleanup(clock.stop)
        self.status = {
            "ready": True, "alive": True, "health": 18.29, "food": 12, "on_ground": True,
            "pos": [0.5, 63.0, 0.5], "dimension": "overworld", "is_day": False, "time_of_day": 15400,
        }
        self.client = Client(Config("http://offline.invalid", "", "", token_file=""))
        self.addCleanup(self.client.session.close)
        transport = patch.object(self.client, "call", side_effect=self.read_status)
        self.transport = transport.start()
        self.addCleanup(transport.stop)
        self.state = State(RuntimeConfig(status_coalesce_s=0.08))
        self.ex = CountingExecutor(self.client, self.state)
        self.on_read = None
        self.state.refresh_status(self.client, max_age_s=0)
        self.state.set_sealed_shelter({
            "pos": [0.5, 63.0, 0.5], "dim": "overworld", "cap": [0, 65, 0],
            "kind": "dig2_anchor_fill1", "entrance": [1, 63, 0],
            "exit_cells": ([1, 63, 0], [1, 64, 0]),
            "exit_plan": {"mode": "dig2_anchor_fill1", "stand_y": 63},
        })

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def read_status(self, route, **kwargs):
        if route == "inventory":
            return {"slots": []}
        self.assertEqual(route, "status")
        self.now += 0.001
        hook, self.on_read = self.on_read, None
        if hook is not None:
            hook()
        return dict(self.status)

    def hurt(self, hp, *, source="mob_attack", damage=0.7, entity="spider"):
        self.status["health"] = hp
        self.state.last_hurt_at = self.now
        self.state.last_hurt_info = {"source": source, "damage": damage}
        if entity:
            self.state.last_hurt_info["source_entity"] = {"id": 54352, "name": entity}
            self.state.last_hurt_info["likely_attacker"] = {"id": 54352, "name": entity, "dist": 1.6}

    def wait(self, max_wait_s=30.0, beats=40):
        skill = NightShelter(max_wait_s=max_wait_s)
        flow = skill._wait_inside(self.ex, self.state)
        steps = []
        for _ in range(beats):
            try:
                steps.append(next(flow))
            except StopIteration as stop:
                return stop.value, steps
        self.fail("_wait_inside 未在预期拍数内结束")

    def test_spider_hit_inside_surface_pit_leaves_on_the_next_beat(self):
        self.on_read = lambda: self.hurt(17.59)

        outcome, steps = self.wait()

        self.assertEqual(outcome, "emergency")
        self.assertEqual([step["op"] for step in steps], ["shelter_wait"])
        self.assertEqual(self.state.st["health"], 17.59)

    def test_hurt_without_hp_loss_still_leaves(self):
        # Armour or absorption can swallow the hp drop; the fresh hurt event alone must decide.
        self.on_read = lambda: self.hurt(18.29)

        outcome, steps = self.wait()

        self.assertEqual(outcome, "emergency")
        self.assertEqual(len(steps), 1)

    def test_hp_drop_with_adjacent_spider_also_leaves(self):
        # A missed events tape must not turn the pit into a free kill box.
        self.status["nearest_hostile"] = {"name": "spider", "dist": 1.6, "pos": [1.6, 63.0, 0.5]}
        self.on_read = lambda: self.status.__setitem__("health", 16.19)

        outcome, steps = self.wait()

        self.assertEqual(outcome, "emergency")
        self.assertEqual(len(steps), 1)

    def test_hp_drop_without_any_attacker_keeps_waiting(self):
        # Bare hp drops inside the pit also drive the mining-safety sample; with no adjacent
        # attacker they are not by themselves a reason to give up the sealed stance.
        self.on_read = lambda: self.status.__setitem__("health", 13.0)

        outcome, steps = self.wait()

        self.assertEqual(outcome, "stay")
        self.assertGreater(len(steps), 1)

    def test_starvation_tick_keeps_the_hungry_pit_waiting(self):
        # The hungry pit owns a timed exit (C-969); food damage must not pre-empt it.
        self.status["food"] = 0

        def starve():
            self.status["health"] -= 1.0
            self.state.last_hurt_at = self.now
            self.state.last_hurt_info = {"source": "starve", "damage": 1.0}

        self.on_read = starve

        outcome, steps = self.wait()

        self.assertEqual(outcome, "stay")
        self.assertGreater(len(steps), 1)

    def test_hurt_taken_before_the_wait_does_not_abort_it(self):
        # Entering the pit right after a hit must not read as damage taken inside it.
        self.status["health"] = 17.59
        self.hurt(17.59)
        self.state.refresh_status(self.client, max_age_s=0)
        # C-1541's 2.5 s breach window owns a hit this fresh; age it so this test looks at
        # C-1542's entry baseline rather than at the neighbour card's handoff.
        self.now += 5.0

        outcome, steps = self.wait()

        self.assertEqual(outcome, "stay")
        self.assertGreater(len(steps), 1)

    def test_regeneration_does_not_abort_the_wait(self):
        self.on_read = lambda: self.status.__setitem__("health", 19.0)

        outcome, steps = self.wait()

        self.assertEqual(outcome, "stay")
        self.assertGreater(len(steps), 1)


if __name__ == "__main__":
    unittest.main()
