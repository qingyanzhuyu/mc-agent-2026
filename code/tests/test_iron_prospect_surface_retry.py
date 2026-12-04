"""Regression coverage for shallow iron stairs and range=1 surface landings."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan, _EarlyMoveStall
from mcagent.skills.base import failure
from mcagent.skills.iron import SmeltIron, _OreExclusions, _exhausted_shafts_for, reset_iron_memo
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class _ProspectWorld(GridWorld):
    def __init__(self, pos, blocks, *, surface_floors=(), exposed_ore=None):
        super().__init__(pos=pos, blocks=blocks, items={"stone_pickaxe": 1})
        self.st["held"] = {"name": "stone_pickaxe"}
        self.surface_floors = surface_floors
        self.exposed_ore = exposed_ore
        self.short_stops = {}
        self.move_errors = {}
        self.move_requests = []

    def find_blocks(self, types=None, radius=16, limit=20):
        visible = self.surface_floors
        if self.exposed_ore is not None and self.st["pos"][1] <= self.exposed_ore[1]:
            visible = (*visible, self.exposed_ore)
        return {"blocks": [{"pos": list(cell), "name": self.blocks[cell]}
                           for cell in visible if self.blocks.get(cell) in (types or ())
                           and math.dist(self.st["pos"], cell) <= radius][:limit]}

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if tool is not None:
            self._need(tool)
            assert not collect and tuple(pos) == self.exposed_ore
        receipt = super().dig(pos, collect=collect, stop_on=stop_on)
        if tool is not None:
            self.items["raw_iron"] = 1
            receipt.update(tool=tool, gained={"raw_iron": 1})
        return receipt

    def move_to(self, *args, pos=None, rng=1, **kwargs):
        target = tuple(pos)
        self.move_requests.append((target, rng))
        if code := self.move_errors.get((target, rng)):
            raise ApiError(code, "scripted move failure")
        if rng == 1 and target in self.short_stops:
            landing = self.short_stops[target]
            # G-751: a successful range=1 move stopped 1.15–1.20 blocks from the target center.
            self.st["pos"] = list(landing)
            return {"pos": list(landing), "dist": math.dist(landing, target)}
        return super().move_to(*args, pos=pos, rng=rng, **kwargs)


def _surface_blocks(z=4):
    return {
        (0, 101, 0): "grass_block", (1, 101, 0): "grass_block", (1, 100, 0): "dirt",
        (2, 100, 0): "dirt", (2, 99, 0): "dirt",
        (3, 99, 0): "rooted_dirt", (2, 99, -1): "oak_log", (2, 99, 1): "rooted_dirt",
        (0, 101, z): "grass_block", (0, 101, z - 1): "grass_block",
        **{(x, y, z): "stone" for x in range(1, 5) for y in range(101 - x, 102)},
        (5, 98, z): "iron_ore",
    }


def _dry_shaft(x0, y0, length):
    blocks = {(x0 + step, y, 0): "stone"
              for step in range(1, length + 1) for y in range(y0 - step - 1, y0)}
    blocks[(x0, y0 - 1, 0)] = "stone"
    return _ProspectWorld((x0 + 0.5, y0, 0.5), blocks)


class IronProspectSurfaceRetryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(reset_iron_memo)

    def prospect(self, ex, state):
        ores = []

        def flow():
            ores.extend((yield from SmeltIron()._prospect(ex, state, _OreExclusions(), in_reach_only=False)))

        records = drive(flow(), ex)
        return ores, records

    def test_airborne_early_stall_cools_surface_landings_and_second_failure_wakes_on_chunk(self):
        floors = ((4, 101, 0), (5, 101, 0), (0, 101, 6))
        world = _ProspectWorld(
            (0.5, 102, 0.5), {(0, 101, 0): "grass_block", (1, 101, 0): "oak_log",
                              **dict.fromkeys(floors, "grass_block"),
                              (4, 100, 1): "stone", (5, 100, 1): "stone", (1, 100, 6): "stone"},
            surface_floors=floors,
        )
        ex, state = world.session()
        targets = []

        def stall(*args, pos, **kwargs):
            targets.append(tuple(pos))
            world.st["on_ground"] = False
            raise _EarlyMoveStall({})

        with patch.object(world, "move_to", side_effect=stall):
            with self.assertRaisesRegex(Replan, "^stalled_early$"):
                self.prospect(ex, state)
            world.st["on_ground"] = True
            with self.assertRaises(EnvBlocked) as blocked:
                self.prospect(ex, state)
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertEqual(targets, [(4.5, 102, 0.5), (0.5, 102, 6.5)])
        self.assertFalse(_exhausted_shafts_for(world, "overworld"))

    def test_blocked_primary_entry_is_skipped_after_chunk_move_without_replacing_the_shaft(self):
        world = _dry_shaft(16, 64, 2)
        world.st["pos"] = [12.5, 64, 0.5]
        world.blocks[12, 63, 0] = world.blocks[6, 63, 0] = "stone"
        world.exposed_ore = (19, 62, 0)
        world.blocks[world.exposed_ore] = "iron_ore"
        world.move_errors[((6.5, 64, 0.5), 2)] = "path_not_found"
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft((6, 64, 0), lowest_y=45, lowest_pos=(11, 45, 0), heading=(1, 0))
        with self.assertRaises(EnvBlocked) as blocked:
            self.prospect(ex, state)
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertEqual(world.move_requests, [((6.5, 64, 0.5), 2)])

        world.st["pos"] = [16.5, 64, 0.5]
        ores, _ = self.prospect(ex, state)
        self.assertEqual(ores, [])
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertNotIn(world.exposed_ore, world.blocks)
        self.assertEqual(world.move_requests[1:], [((17.5, 63, 0.5), 1), ((18.5, 62, 0.5), 1)])
        self.assertEqual(memo.get_mine_shaft()["entry"], [6, 64, 0])

    def test_two_dirt_steps_restart_on_dry_ground_in_the_same_chunk(self):
        for z, short_stop in ((4, False), (3, True), (4, True)):
            with self.subTest(z=z, short_stop=short_stop):
                world = _ProspectWorld((0.5, 102., 0.5), _surface_blocks(z),
                                       surface_floors=((0, 101, z),), exposed_ore=(5, 98, z))
                target = (0.5, 102., z + 0.5)
                if short_stop:
                    # z=3 lands too close to the original column; z=4 lands on a standable
                    # neighbor with no usable cut. Neither can be used to start a new stair.
                    world.short_stops[target] = (0.5, 102., z - 0.7)
                ex, state = world.session()

                ores, records = self.prospect(ex, state)

                self.assertEqual(ores, [])
                self.assertEqual(state.count("raw_iron"), 1)
                self.assertNotIn(world.exposed_ore, world.blocks)
                self.assertEqual([(r["pos"], r["completed_steps"]) for r in records
                                  if r["op"] == "iron_prospect_restart"], [([0, 102, z], 2)])
                self.assertEqual([rng for dest, rng in world.move_requests if dest == target],
                                 [1, 0.4] if short_stop else [1])
                self.assertEqual(world.st["pos"], [4.5, 98., z + 0.5])
                self.assertNotIn((0, 0), _exhausted_shafts_for(world, "overworld"))
                self.assertEqual(memo_for(state).get_mine_shaft()["entry"], [0, 102, z])

    def test_retries_skip_wet_and_close_starts_and_try_at_most_two_routes(self):
        blocks = _surface_blocks()
        for z in (-3, 2, 3, 5):
            blocks[(0, 101, z)] = "grass_block"
            blocks[(-1, 100, z)] = "dirt"
        blocks[(0, 102, -3)] = "water"
        world = _ProspectWorld((0.5, 102., 0.5), blocks,
                               surface_floors=tuple((0, 101, z) for z in (-3, 2, 3, 4, 5)))
        target = (0.5, 102., 3.5)
        world.short_stops[target] = (0.5, 102., 2.3)
        world.move_errors = {(target, 0.4): "path_not_found", ((0.5, 102., 4.5), 1): "path_not_found"}
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            self.prospect(ex, state)

        self.assertEqual(world.move_requests[2:], [(target, 1), (target, 0.4), ((0.5, 102., 4.5), 1)])
        self.assertNotIn((0, 0), _exhausted_shafts_for(world, "overworld"))

    def test_interrupted_alignment_does_not_try_another_route(self):
        blocks = _surface_blocks() | {(0, 101, 5): "grass_block", (-1, 100, 5): "dirt"}
        world = _ProspectWorld((0.5, 102., 0.5), blocks, surface_floors=((0, 101, 4), (0, 101, 5)))
        target = (0.5, 102., 4.5)
        world.short_stops[target] = (0.5, 102., 3.3)
        world.move_errors[(target, 0.4)] = "interrupted"
        ex, state = world.session()

        with self.assertRaises(Replan) as interrupted:
            self.prospect(ex, state)

        self.assertEqual(failure(interrupted.exception)[0], "interrupted")
        self.assertEqual(world.move_requests[2:], [(target, 1), (target, 0.4)])

    def test_shallow_start_is_temporarily_excluded_without_excluding_its_chunk(self):
        world = _ProspectWorld((0.5, 102., 0.5), _surface_blocks())
        ex, state = world.session()
        with patch("mcagent.skills.iron.time.monotonic", return_value=1000.) as clock:
            with self.assertRaises(EnvBlocked) as first:
                self.prospect(ex, state)
            self.assertEqual(first.exception.wake_on, "cell_or_inventory_changed")
            self.assertNotIn((0, 0), _exhausted_shafts_for(world, "overworld"))

            world.st["pos"] = [0.5, 102., 0.5]
            world.move_requests.clear()
            with self.assertRaises(EnvBlocked):
                self.prospect(ex, state)
            self.assertEqual(world.move_requests, [])

            clock.return_value += 180.
            with self.assertRaises(EnvBlocked):
                self.prospect(ex, state)
            self.assertEqual(world.move_requests, [((2.5, 100.0, 0.5), 0.4)])
            self.assertEqual(memo_for(state).get_mine_shaft()["entry"], [0, 102, 0])

    def test_dry_shaft_exhausts_both_chunks_only_after_an_empty_iron_layer_branch(self):
        for start_y, length, expected in ((38, 12, set()), (32, 17, {(0, 0), (1, 0)})):
            with self.subTest(start_y=start_y):
                world = _dry_shaft(10, start_y, length)
                ex, state = world.session()

                with self.assertRaises(EnvBlocked):
                    self.prospect(ex, state)

                self.assertEqual(_exhausted_shafts_for(world, "overworld"), expected)

    def test_seven_steps_in_the_ore_band_still_do_not_exhaust_the_chunk(self):
        world = _dry_shaft(0, 33, 7)
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            self.prospect(ex, state)

        self.assertEqual(world.move_requests[6][0], (7.5, 26., 0.5))
        self.assertNotIn((0, 0), _exhausted_shafts_for(world, "overworld"))

    def test_starting_in_the_iron_band_does_not_exhaust_a_chunk_by_descending(self):
        for length in (4, 6):
            with self.subTest(length=length):
                world = _dry_shaft(0, 18, length)
                ex, state = world.session()

                with self.assertRaisesRegex(EnvBlocked, "Y=18 到 18，走完 0/"):
                    self.prospect(ex, state)

                self.assertEqual(world.move_requests, [])
                self.assertNotIn((0, 0), _exhausted_shafts_for(world, "overworld"))
