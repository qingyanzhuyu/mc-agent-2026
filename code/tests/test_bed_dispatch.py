import unittest
from unittest.mock import patch

from mcagent.loop.bed_dispatch import choose_sleep_priority
from mcagent.loop.policy import RulePlanner
from mcagent.skills.night_shelter import shelter_at_stance
from mcagent.skills.testing import GridWorld
from mcagent.skills.world_memo import memo_for


class SealedShelterSleepDispatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("mcagent.skills.base._COOLDOWN", clear=True))
        world = GridWorld(items={"white_bed": 1})
        world.st.update(dimension="overworld", is_day=False, time_of_day=15000)
        _, self.state = world.session()
        cap = (0, 66, 0)
        self.state.set_sealed_shelter({
            "pos": self.state.pos, "dim": "overworld", "kind": "dig3_fill1", "cap": cap,
            "exit_plan": {"seal_cells": (cap,)},
        })
        self.world = world
        self.rules = RulePlanner(read_block=world.get_block)

    def _choose_inside(self):
        st = self.state.snapshot()
        info = shelter_at_stance(self.state, st)
        self.assertIsNotNone(info)
        return self.rules._choose_shelter_work(self.state, st, info)

    def test_far_bound_bed_does_not_interrupt_shelter_wait(self):
        memo_for(self.state).set_respawn_bed((32, 67, 0), (33, 67, 0), "white_bed")
        decision = self._choose_inside()
        self.assertEqual(decision.skill.name, "night_shelter", decision.reason)
        self.assertIsNone(decision.skill.work_ready(self.state, self.state.get_sealed_shelter(), 100.0))

        self.state.set_sealed_shelter(None)
        outside = choose_sleep_priority(self.rules, self.state, self.state.snapshot())
        self.assertEqual(outside.skill.name, "sleep_in_bed")

    def test_unbound_or_nearby_bound_bed_keeps_sleep_priority(self):
        self.assertEqual(self._choose_inside().skill.name, "sleep_in_bed")
        self.world.blocks.update({(2, 64, 0): "white_bed", (3, 64, 0): "white_bed"})
        memo_for(self.state).set_respawn_bed((2, 64, 0), (3, 64, 0), "white_bed")
        self.assertEqual(self._choose_inside().skill.name, "sleep_in_bed")


class RepeatSleepDispatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("mcagent.skills.base._COOLDOWN", clear=True))
        self.now = 0.0
        self.wall_time = 10000.0
        self.enterContext(patch("mcagent.loop.bed_dispatch.time", side_effect=lambda: self.wall_time))
        self.foot, self.head = (2, 64, 0), (3, 64, 0)
        self.world = GridWorld(
            blocks={self.foot: "white_bed", self.head: "white_bed", (0, 64, -1): "furnace"},
            items={"white_bed": 1, "raw_iron": 2, "coal": 1},
        )
        self.world.st.update(dimension="overworld", is_day=False, time_of_day=15000, is_sleeping=False)
        _, self.state = self.world.session()
        self.rules = RulePlanner(clock=lambda: self.now, read_block=self.world.get_block)
        self.rules.completed_advancements.add("minecraft:adventure/sleep_in_bed")
        self.memo = memo_for(self.state)

    def _bind(self, age=0.0):
        with patch("mcagent.skills.world_memo.time.time", return_value=self.wall_time - age):
            self.memo.set_respawn_bed(self.foot, self.head, "white_bed")

    def _status(self, **changes):
        self.world.st.update(changes)
        self.state.set_status(self.world.status())
        self.rules._sleep_wait.observe(self.state, self.state.snapshot())

    def _choose_sleep(self):
        return choose_sleep_priority(self.rules, self.state, self.state.snapshot())

    def _start_sleep(self, *, confirmed=True):
        self._status(is_sleeping=True)
        if confirmed:
            self.rules._sleep_wait.observe_step(self.state, {"op": "interact", "result": {"slept": True}})

    def _next_night(self):
        self._status(is_sleeping=False, is_day=True, time_of_day=1000)
        self._status(is_day=False, time_of_day=15000)

    def test_confirmed_sleep_over_15_seconds_yields_to_shelter_smelting_next_night(self):
        self._bind(age=2500.0)
        self._start_sleep()
        self.now = 15.1
        self._status(time_of_day=15302)
        self.wall_time += 2500.0  # Recent-bed suppression has separately expired.
        self._next_night()
        self.assertIsNone(self._choose_sleep())

        cap = (0, 66, 0)
        self.state.set_sealed_shelter({
            "pos": self.state.pos, "dim": "overworld", "kind": "dig3_fill1", "cap": cap,
            "exit_plan": {"seal_cells": (cap,)}, "work_stations": {"furnace": (0, 64, -1)},
        })
        decision = self.rules.choose(self.state)
        self.assertEqual(decision.skill.name, "smelt_shelter_iron", decision.reason)

    def test_unconfirmed_long_sleep_does_not_disable_repeat(self):
        self._bind(age=2500.0)
        self._start_sleep(confirmed=False)
        self.now = 16.0
        self._status(time_of_day=15320)
        self._next_night()
        self.assertTrue(self._choose_sleep().skill.args["repeat"])

    def test_recent_bind_or_sleep_blocks_repeat_until_two_days(self):
        self._bind()
        self.wall_time += 2399.0
        self.assertIsNone(self._choose_sleep())
        self.wall_time += 1.0
        self.assertTrue(self._choose_sleep().skill.args["repeat"])

        self._start_sleep()
        self.now = 14.9
        self._status(time_of_day=15298)
        self._next_night()
        self.assertIsNone(self._choose_sleep())
        self.wall_time += 2400.0
        self.assertTrue(self._choose_sleep().skill.args["repeat"])

    def test_first_goal_or_missing_binding_preserves_sleep_priority(self):
        self._bind()
        self._start_sleep()
        self.now = 16.0
        self._status(time_of_day=15320)
        self._next_night()

        self.rules.completed_advancements.clear()
        self.assertFalse(self._choose_sleep().skill.args["repeat"])
        self.rules.completed_advancements.add("minecraft:adventure/sleep_in_bed")
        self.memo.clear_respawn_bed()
        self.assertTrue(self._choose_sleep().skill.args["repeat"])
