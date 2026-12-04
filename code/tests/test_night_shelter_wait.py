"""Offline regressions for shelter wait cadence at indoor work deadlines."""
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan, RuntimeConfig, State
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.shelter_work import shelter_work_candidates
from mcagent.skills.testing import CountingExecutor, drive
from test_sprint1_survival_food import FoodWorld, _hostile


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


class ShelterFurnaceWorld(FoodWorld):
    def window_act(self, target, ops, *, stop_on=None):
        result = super().window_act(target, ops, stop_on=stop_on)
        if self.furnace["fuel"] and self.furnace["input"] and self.furnace["input"][0]["name"] == "raw_iron":
            raw = self.furnace["input"].pop()
            self.furnace["output"].append({"name": "iron_ingot", "count": raw["count"]})
        return result


class LowHealthShelterWorkTests(unittest.TestCase):
    wall = (1, 65, 0)
    back = (2, 65, 0)
    cap = (0, 66, 0)

    def worksite(self, items, *, kind="dig3_fill1", backing="bedrock", entities=(), extra_seals=(), food=17):
        blocks = {
            (x, y, z): "bedrock" for x in range(-2, 3) for z in range(-2, 3) for y in range(63, 67)
        }
        del blocks[(0, 64, 0)], blocks[(0, 65, 0)]
        blocks[self.wall] = "stone"
        blocks[self.back] = backing
        world = ShelterFurnaceWorld(blocks=blocks, items={"iron_pickaxe": 1, **items}, health=4.0, food=food,
                                   is_day=False, time_of_day=18000, entities=entities)
        ex, state = world.session()
        state.set_sealed_shelter({
            "pos": state.pos, "dim": "overworld", "cap": self.cap, "kind": kind,
            "exit_plan": {"seal_cells": (self.cap, *extra_seals)},
        })
        return world, ex, state

    def wake(self, ex, state):
        wait = NightShelter()
        wait.work_ready = RulePlanner(ledger=())._shelter_work_ready
        return wait._wake_for_work(ex, state, state.snapshot(), state.get_sealed_shelter(), 100)

    def test_low_health_work_wakes_and_smelts_or_cooks_in_one_wall_cell(self):
        for kind, raw, cooked, skill_name in (
            ("dig3_fill1", "raw_iron", "iron_ingot", "smelt_shelter_iron"),
            ("alcove", "beef", "cooked_beef", "gather_food"),
            ("burrow", "raw_iron", "iron_ingot", "smelt_shelter_iron"),
        ):
            with self.subTest(kind=kind, raw=raw):
                world, ex, state = self.worksite({"furnace": 1, "coal": 8, raw: 8}, kind=kind,
                                                 food=20 if raw == "beef" else 17)
                self.assertTrue(self.wake(ex, state))
                candidates = list(shelter_work_candidates(state, state.get_sealed_shelter()))
                self.assertEqual([name for name, _ in candidates], [skill_name])
                skill = RulePlanner(ledger=()).choose(state).skill
                self.assertEqual(skill.name, skill_name)
                steps = drive(skill, ex, state)
                self.assertEqual([step["pos"] for step in steps
                                  if step["op"] == "dig" and step.get("reason") != "temp_station_reclaim"],
                                 [list(self.wall)])
                self.assertEqual([step["pos"] for step in steps if step["op"] == "place"], [list(self.wall)])
                self.assertGreater(state.count(cooked), 0)
                self.assertEqual(state.count("furnace"), 1)
                self.assertNotIn("move_to", ex.acts)
                self.assertEqual(world.blocks[self.cap], "bedrock")
                self.assertEqual(world.blocks[self.back], "bedrock")

    def test_furnace_work_precedes_table_work_when_both_fit_the_recess(self):
        _, ex, state = self.worksite({
            "furnace": 1, "crafting_table": 1, "coal": 8, "raw_iron": 8, "iron_ingot": 1, "oak_planks": 6,
        })
        self.assertTrue(self.wake(ex, state))
        self.assertEqual(RulePlanner(ledger=()).choose(state).skill.name, "smelt_shelter_iron")

    def test_carried_table_uses_same_enclosed_recess(self):
        world, ex, state = self.worksite({"crafting_table": 1, "cobblestone": 8, "coal": 8, "raw_iron": 8})
        self.assertTrue(self.wake(ex, state))
        skill = RulePlanner(ledger=()).choose(state).skill
        self.assertEqual((skill.name, skill.args), ("craft_gear", {"item": "furnace"}))
        steps = drive(skill, ex, state)
        self.assertEqual([step["pos"] for step in steps if step["op"] == "place"], [list(self.wall)])
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(world.blocks[self.cap], "bedrock")

    def test_backing_is_rechecked_before_dig(self):
        world, ex, state = self.worksite({"furnace": 1, "coal": 8, "raw_iron": 8})
        self.assertTrue(self.wake(ex, state))
        skill = RulePlanner(ledger=()).choose(state).skill
        self.assertEqual(skill.name, "smelt_shelter_iron")
        world.blocks[self.back] = "water"
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(world.blocks[self.wall], "stone")
        self.assertEqual(ex.acts, [])

    def test_backing_is_rechecked_after_dig_before_placement(self):
        world, ex, state = self.worksite({"furnace": 1, "coal": 8, "raw_iron": 8})
        self.assertTrue(self.wake(ex, state))
        skill = RulePlanner(ledger=()).choose(state).skill

        def changing_world():
            for step in skill.run(ex, state):
                if step["op"] == "dig":
                    world.blocks[self.back] = "air"
                yield step

        with self.assertRaises(Replan):
            drive(changing_world(), ex, state)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(state.count("furnace"), 1)

    def test_keeps_furnace_if_reclaim_would_open_the_room(self):
        world, ex, state = self.worksite({"furnace": 1, "coal": 8, "raw_iron": 8})
        self.assertTrue(self.wake(ex, state))
        skill = RulePlanner(ledger=()).choose(state).skill

        def changing_world():
            for step in skill.run(ex, state):
                if step["op"] == "place":
                    world.blocks[self.back] = "air"
                yield step

        drive(changing_world(), ex, state)
        self.assertGreater(state.count("iron_ingot"), 0)
        self.assertEqual(world.blocks[self.wall], "furnace")
        self.assertEqual(ex.acts.count("dig"), 1)

    def test_low_health_waits_when_recess_would_open_the_room(self):
        for options in (
            {"backing": "air"}, {"backing": "water"}, {"extra_seals": (self.wall,)},
            {"entities": [_hostile("vex", 7, (2.5, 65, 0.5))]},
        ):
            with self.subTest(options=options):
                world, ex, state = self.worksite({"furnace": 1, "coal": 8, "raw_iron": 8}, **options)
                self.assertFalse(self.wake(ex, state))
                self.assertIsInstance(RulePlanner(ledger=()).choose(state).skill, NightShelter)
                self.assertEqual(world.blocks[self.wall], "stone")
                self.assertEqual(ex.acts, [])
