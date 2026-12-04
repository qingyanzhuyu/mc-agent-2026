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
