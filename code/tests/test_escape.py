"""Offline escape route selection and movement failure tests."""

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills.escape import _find_dry_shore, _find_safe_dry_shore_away, _flee_hostile, _resolve_flee_vector
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for


class CountingWorld(GridWorld):
    def __init__(self, blocks, *, default):
        super().__init__(blocks=blocks)
        self.default = default
        self.reads = []
        self.batches = []

    def get_block(self, pos):
        cell = tuple(pos)
        self.reads.append(cell)
        return {"name": self.blocks.get(cell, self.default)}

    def get_blocks_batch(self, positions, **kwargs):
        self.batches.append(tuple(map(tuple, positions)))
        return {tuple(p): self.get_block(p) for p in positions}


class EscapeProbeTests(unittest.TestCase):
    def test_shore_checks_only_first_ring_bodies_then_clear_candidate_neighbors(self):
        shore = (1, 63, 0)
        for away in (False, True):
            with self.subTest(away=away):
                w = CountingWorld({shore: "air", (1, 64, 0): "air", (-1, 63, 0): "water"}, default="stone")
                ex, state = w.session()
                args = (ex, state.st, voxel_cache_for(state), "overworld")
                if away:
                    actual = _find_safe_dry_shore_away(*args, [(-10., 0.5, "zombie", 10.5, 1)])
                else:
                    actual = _find_dry_shore(*args, set())
                self.assertEqual(actual, shore)
                bodies = {
                    (x, y, z) for x in (-1, 0, 1) for z in (-1, 0, 1)
                    if x or z for y in (63, 64, 65)
                }
                self.assertCountEqual(w.batches[0], bodies)
                self.assertCountEqual(w.reads, bodies | {(1, 62, 0)})

    def test_obstructed_inner_ring_expands_only_as_far_as_the_next_shore(self):
        shore = (2, 66, 0)
        w = CountingWorld({shore: "air", (2, 67, 0): "air"}, default="stone")
        ex, state = w.session()
        self.assertEqual(_find_dry_shore(ex, state.st, voxel_cache_for(state), "overworld", set()), shore)
        rings = [max(abs(x), abs(z)) for x, _, z in w.reads]
        self.assertEqual(rings, sorted(rings))
        self.assertEqual(max(rings), 2)

    def test_flee_relocation_returns_false_when_dry_shore_is_unreachable(self):
        w = CountingWorld(
            {(0, 64, 0): "air", (0, 65, 0): "air", (3, 64, 0): "air", (3, 65, 0): "air"},
            default="stone",
        )
        ex, state = w.session()

        def flee():
            self.assertIs((yield from _flee_hostile(ex, state)), False)

        with patch.object(w, "move_to", side_effect=ApiError("path_not_found", "wall blocks route")) as move:
            steps = drive(flee(), ex)

        move.assert_called_once()
        self.assertEqual(
            [(step["pos"], step["error_code"]) for step in steps],
            [([3.5, 64.0, 0.5], "path_not_found")],
        )

    def test_single_hostile_checks_main_direction_without_unused_deep_cells(self):
        w = CountingWorld({(x, 63, 0): "stone" for x in (1, 2, 3)}, default="air")
        ex, state = w.session()
        direction = _resolve_flee_vector(
            ex, *state.pos, {"name": "zombie", "pos": [-2.5, 64, 0.5]},
            voxel_cache_for(state), "overworld", avoid_water=True,
        )
        self.assertEqual(direction[:2], (1., 0.))
        self.assertCountEqual(w.reads, [(x, y, 0) for x in (1, 2, 3) for y in (63, 64)])

    def test_single_hostile_stops_at_first_dry_high_score_turn(self):
        w = CountingWorld({(1, 64, 0): "water"}, default="stone")
        ex, state = w.session()
        ux, uz, _ = _resolve_flee_vector(
            ex, *state.pos, {"name": "zombie", "pos": [-2.5, 64, 0.5]},
            voxel_cache_for(state), "overworld", avoid_water=True,
        )
        self.assertAlmostEqual(ux, math.sqrt(3) / 2)
        self.assertAlmostEqual(abs(uz), 0.5)
        self.assertEqual(w.reads[0], (1, 64, 0))
        self.assertLessEqual(len(w.reads), 7)
        self.assertTrue(all(z * uz >= 0 for _, _, z in w.reads))
