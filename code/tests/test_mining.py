from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.base import failure
from mcagent.skills.mining import MineStepUnsafe, mine_step
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive


class MineStepRecoveryTests(unittest.TestCase):
    target = (1, 65, 0)
    landing = (1, 63, 0)
    origin_floor = (0, 63, 0)

    def setUp(self):
        self.world = ScriptedWorld(
            blocks={self.origin_floor: "stone", (1, 62, 0): "stone", self.target: "grass_block"},
            items={"stone_pickaxe": 1},
        )
        self.ex, self.state = self.world.session()

    @staticmethod
    def allow_cut(_cell):
        yield from ()
        return True

    def run_step(self, **kwargs):
        return drive(mine_step(self.ex, self.state, self.landing, before_dig=self.allow_cut, **kwargs), self.ex)

    def interrupt_landing(self, *, grounded):
        landings = []

        def arrive_with_threat(world, *, pos, **_):
            world.st.update(pos=list(pos), on_ground=grounded)
            self.state.safety_intent = {"severity": "urgent"}
            return {"pos": list(pos)}

        self.world.queue("move_to", arrive_with_threat)
        with self.assertRaisesRegex(Replan, r"^interrupted: 探矿阶梯落地期间被安全调度抢占") as caught:
            self.run_step(after_step=landings.append)

        self.assertEqual(failure(caught.exception)[0], "interrupted")
        self.assertEqual(self.ex.acts.count("move_to"), 1)
        self.assertEqual(self.ex.acts[-1], "move_to")
        return [(s["pos"], s["on_ground"]) for s in landings]

    def test_urgent_safety_intent_records_grounded_landing_then_interrupts(self):
        self.assertEqual(self.interrupt_landing(grounded=True), [([1.5, 63.0, 0.5], True)])

    def test_urgent_safety_intent_does_not_record_airborne_landing(self):
        self.assertEqual(self.interrupt_landing(grounded=False), [])

    def test_supported_edge_recenters_before_cutting(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]

        steps = self.run_step()

        self.assertEqual(steps[0]["op"], "move_to")
        self.assertEqual(steps[0]["result"]["pos"], [0.5, 64.0, 0.5])
        self.assertNotIn(self.target, self.world.blocks)
        self.assertEqual(self.state.pos, [1.5, 63.0, 0.5])

    def test_ground_contact_on_neighbor_cannot_support_origin(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]
        del self.world.blocks[self.origin_floor]
        self.world.blocks[(0, 63, 1)] = "stone"

        with self.assertRaises(MineStepUnsafe) as caught:
            self.run_step()

        self.assertEqual(caught.exception.stage, "stance")
        self.assertEqual(self.ex.acts, [])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_recenter_receipt_without_actual_motion_does_not_allow_cut(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]
        self.world.queue("move_to", {"pos": [0.5, 64.0, 0.5]})

        with self.assertRaises(MineStepUnsafe) as caught:
            self.run_step()

        self.assertEqual(caught.exception.stage, "stance")
        self.assertEqual(self.ex.acts, ["move_to"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_recenter_rechecks_floor_before_cutting(self):
        self.world.st["pos"] = [0.5, 64.0, 0.95]

        def recenter_and_lose_floor(world, *, pos, **_):
            world.st["pos"] = list(pos)
            world.blocks.pop(self.origin_floor)
            return {"pos": pos}

        self.world.queue("move_to", recenter_and_lose_floor)
        with self.assertRaises(MineStepUnsafe) as caught:
            self.run_step()

        self.assertEqual(caught.exception.stage, "stance")
        self.assertEqual(self.ex.acts, ["move_to"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_late_air_confirmation_continues_without_second_dig(self):
        def late_break(world, *, pos, **_):
            world.blocks.pop(tuple(pos))
            world.items["dirt"] = 1
            raise ApiError("dig_unconfirmed", "confirmation arrived late")

        self.world.queue("dig", late_break)
        after_cut = []

        def observe_cut():
            yield from ()
            after_cut.append(self.state.count("dirt"))

        self.run_step(after_dig=observe_cut)

        self.assertEqual(after_cut, [1])
        self.assertEqual(self.ex.acts, ["equip", "dig", "move_to"])
        self.assertEqual(self.state.pos, [1.5, 63.0, 0.5])

    def test_unchanged_block_is_dug_once_more_from_origin_without_collecting(self):
        def second_dig(world, *, pos, collect, stop_on):
            self.assertEqual(tuple(pos), self.target)
            self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])
            self.assertFalse(collect)
            self.assertEqual(stop_on, ("hurt", "death"))
            return {"dug": world.blocks.pop(tuple(pos)), "tool": "stone_pickaxe"}

        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"), second_dig)
        with patch("mcagent.skills.mining.time.sleep"):
            self.run_step()

        self.assertEqual(self.ex.acts, ["equip", "dig", "dig", "move_to"])
        self.assertEqual(self.state.pos, [1.5, 63.0, 0.5])
        self.assertEqual(self.world.blocks, {self.origin_floor: "stone", (1, 62, 0): "stone"})

    def test_preemption_during_wait_leaves_block_untouched(self):
        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"))
        with patch("mcagent.skills.mining.time.sleep", side_effect=lambda _: self.ex.emergency("test")):
            with self.assertRaises(Replan) as caught:
                self.run_step()

        self.assertNotIsInstance(caught.exception, MineStepUnsafe)
        self.assertEqual(self.ex.acts, ["equip", "dig"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")

    def test_replaced_target_is_not_cut(self):
        def replace_target(_):
            self.world.blocks[self.target] = "stone"

        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"))
        with patch("mcagent.skills.mining.time.sleep", side_effect=replace_target):
            with self.assertRaises(MineStepUnsafe):
                self.run_step()

        self.assertEqual(self.ex.acts, ["equip", "dig"])
        self.assertEqual(self.world.blocks[self.target], "stone")

    def test_retry_respects_fresh_cut_budget(self):
        approvals = iter((True, False))

        def budget(_cell):
            yield from ()
            return next(approvals)

        self.world.queue("dig", ApiError("dig_unconfirmed", "block remained"))
        with patch("mcagent.skills.mining.time.sleep"), self.assertRaises(MineStepUnsafe) as caught:
            drive(mine_step(self.ex, self.state, self.landing, before_dig=budget), self.ex)

        self.assertEqual(caught.exception.stage, "budget")
        self.assertEqual(self.ex.acts, ["equip", "dig"])
        self.assertEqual(self.world.blocks[self.target], "grass_block")
