"""Iron stair scan cadence and bounded, dry stance recovery."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.runtime import Replan
from mcagent.skills.iron import IRON_ORES, SmeltIron, _OreExclusions
from mcagent.skills.mining import mine_step
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import GridWorld, drive


class ProspectWorld(GridWorld):
    def __init__(self, *, start_y, length, ore, exposed_by):
        blocks = {(0, start_y - 1, 0): "stone"}
        for x in range(1, length + 1):
            y = start_y - x
            blocks.update({(x, y + dy, 0): "stone" for dy in (-1, 0, 1, 2)})
        super().__init__((0.5, start_y, 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        self.st["held"] = {"name": "stone_pickaxe"}
        self.ore = ore
        self.exposed_by = exposed_by
        self.iron_scans = []

    def find_blocks(self, types=None, radius=16, limit=20):
        if tuple(types or ()) != IRON_ORES:
            return {"blocks": []}
        self.iron_scans.append((math.floor(self.st["pos"][0]), radius))
        if self.exposed_by not in self.blocks and math.dist(self.st["pos"], self.ore) <= radius:
            return {"blocks": [{"name": "iron_ore", "pos": list(self.ore)}]}
        return {"blocks": []}


class IronStairScanTests(unittest.TestCase):
    def prospect(self, world):
        ex, state = world.session()
        found = []

        def run():
            found.extend((yield from SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False)))

        drive(run(), ex)
        return found

    def test_regular_shaft_widens_after_every_four_landings(self):
        world = ProspectWorld(start_y=67, length=8, ore=(25, 59, 0), exposed_by=(8, 59, 0))
        self.assertEqual(self.prospect(world), [[25, 59, 0]])
        self.assertEqual(world.iron_scans, [
            (0, 64), (1, 8), (2, 8), (3, 8), (4, 8), (4, 32),
            (5, 8), (6, 8), (7, 8), (8, 8), (8, 32),
        ])

    def test_high_shaft_landing_scans_shallow_ore_beyond_eight_blocks(self):
        world = ProspectWorld(start_y=79, length=8, ore=(19, 71, 0), exposed_by=(8, 71, 0))
        self.assertEqual(self.prospect(world), [[19, 71, 0]])
        self.assertEqual(world.st["pos"], [8.5, 71.0, 0.5])
        self.assertEqual(world.iron_scans, [(x, 16) for x in range(9)])

    def test_ore_exposed_by_upper_cut_is_found_after_landing(self):
        world = ProspectWorld(start_y=64, length=1, ore=(2, 63, 0), exposed_by=(1, 65, 0))
        self.assertEqual(self.prospect(world), [[2, 63, 0]])
        self.assertEqual(world.iron_scans, [(0, 64), (1, 8)])
        self.assertEqual(world.st["pos"], [1.5, 63.0, 0.5])


class MineStepRecoveryTests(unittest.TestCase):
    def make_world(self):
        world = ScriptedWorld(
            items={"stone_pickaxe": 1},
            blocks={(-1, 64, 0): "stone", (0, 63, 0): "stone", (0, 63, 1): "stone",
                    **{(1, y, 0): "stone" for y in range(62, 66)}},
        )
        world.st["held"] = {"name": "stone_pickaxe"}
        return world

    @staticmethod
    def move_requests(world):
        return [(args["pos"], args["rng"], args["timeout"])
                for op, args in world.calls if op == "move_to"]

    @staticmethod
    def step_with_drift(ex, state, world, *, dig_y, drift, **status):
        for record in mine_step(ex, state, (1, 63, 0)):
            yield record
            if record["op"] == "dig" and record["pos"][1] == dig_y:
                world.st.update(pos=list(drift), **status)

    @staticmethod
    def arrive(world, *, pos, **_):
        world.st.update(pos=list(pos), on_ground=True)
        return {"pos": list(pos)}

    def test_realigns_from_previous_step_mid_cut_or_neighbor_before_descent(self):
        for dig_y, drift in ((65, (-0.1, 65.0, 0.5)), (63, (0.5, 64.0, 1.01))):
            with self.subTest(dig_y=dig_y, drift=drift):
                world = self.make_world()
                world.queue("move_to", self.arrive, self.arrive)
                ex, state = world.session()
                drive(self.step_with_drift(ex, state, world, dig_y=dig_y, drift=drift), ex)
                moves = self.move_requests(world)
                self.assertEqual(moves[0], ([0.5, 64.0, 0.5], 0, 6.0))
                self.assertEqual([pos for pos, _, _ in moves], [[0.5, 64.0, 0.5], [1.5, 63.0, 0.5]])
                self.assertEqual([args["pos"][1] for op, args in world.calls if op == "dig"], [65, 64, 63])

    def test_unsafe_offset_does_not_move_or_cut_further(self):
        for status, floor in (({"in_water": True}, "stone"), ({"on_ground": False}, "stone"), ({}, "air")):
            with self.subTest(status=status, floor=floor):
                world = self.make_world()
                world.blocks[(-1, 64, 0)] = floor
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(self.step_with_drift(ex, state, world, dig_y=65, drift=(-0.1, 65.0, 0.5),
                                               **status), ex)
                self.assertEqual(ex.acts, ["dig"])

    def test_success_receipt_without_stance_change_does_not_resume_digging(self):
        world = self.make_world()
        world.queue("move_to", {"pos": [0.5, 64.0, 0.5]})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "站位"):
            drive(self.step_with_drift(ex, state, world, dig_y=65, drift=(-0.1, 65.0, 0.5)), ex)
        self.assertEqual(ex.acts, ["dig", "move_to"])

    @staticmethod
    def still_falling(world, *, pos, **_):
        # G-084: the successful coarse move can report feet within the target cell mid-fall.
        world.st.update(pos=[pos[0], pos[1] + 0.9, pos[2]], on_ground=False)
        return {"pos": world.st["pos"]}

    def test_waits_for_ground_even_when_airborne_feet_are_already_in_target_cell(self):
        world = self.make_world()
        world.queue("move_to", self.still_falling)
        ex, state = world.session()
        observed = []

        with patch("mcagent.skills.mining.time") as clock:
            clock.sleep.side_effect = lambda _: self.arrive(world, pos=[1.5, 63.0, 0.5])
            drive(mine_step(ex, state, (1, 63, 0), after_step=observed.append), ex)

        self.assertEqual([(st["pos"], st["on_ground"]) for st in observed], [([1.5, 63.0, 0.5], True)])
        self.assertEqual(ex.acts.count("move_to"), 1)

    def test_coarse_move_still_above_landing_uses_one_precise_move(self):
        for aligned in (True, False):
            with self.subTest(aligned=aligned):
                world = self.make_world()

                def one_block_high(w, *, pos, **_):
                    w.st.update(pos=[pos[0], pos[1] + 1, pos[2]], on_ground=False)
                    return {"pos": w.st["pos"]}

                world.queue("move_to", one_block_high, self.arrive if aligned else self.still_falling)
                ex, state = world.session()
                observed = []
                flow = mine_step(ex, state, (1, 63, 0), after_step=observed.append)
                with patch("mcagent.skills.mining.time") as clock:
                    if aligned:
                        drive(flow, ex)
                    else:
                        with self.assertRaisesRegex(Replan, "未确认到达落脚点"):
                            drive(flow, ex)

                total_wait = sum(call.args[0] for call in clock.sleep.call_args_list)
                self.assertGreater(total_wait, 0)
                self.assertLessEqual(total_wait, 0.3 if aligned else 0.6)
                self.assertEqual(self.move_requests(world)[1:], [([1.5, 63.0, 0.5], 0.35, 4.0)])
                self.assertEqual([st["pos"] for st in observed], [[1.5, 63.0, 0.5]] if aligned else [])
