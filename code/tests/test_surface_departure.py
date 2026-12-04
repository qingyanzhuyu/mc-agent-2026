"""Dawn and landmark departure from a supported but enclosed footing."""
import math
import unittest
from itertools import product

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills.landmark_nav import LandmarkRouteBlocked, landmark_route_cooling, walk_to_landmark_anchor
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class _PitWorld(GridWorld):
    def __init__(self, *, wall="dirt", radius=6, start_y=62, roof=False):
        blocks = {(x, y, z): wall for x, y, z in product(range(-radius, radius + 1), (61, 62, 63),
                                                        range(-radius, radius + 1))}
        for y in range(start_y, 64):
            del blocks[0, y, 0]
        if roof:
            blocks[0, 64, 0] = wall
        blocks.update({(x, 63, 0): "dirt" for x in range(10, 106)} if wall == "dirt" else {})
        super().__init__(pos=(0.5, start_y, 0.5), blocks=blocks)
        self.st.update(dimension="overworld", time_of_day=1000, is_day=True)
        self.failed_departures = 0

    def move_to(self, _x=None, _z=None, *, pos=None, **kwargs):
        x, y, z = map(math.floor, pos)
        sx, sy, sz = map(math.floor, self.st["pos"])
        if (sy < 64 and (abs(x - sx) + abs(z - sz) != 1 or y > sy + 1)
                or (x, y, z) in self.blocks or (x, y + 1, z) in self.blocks
                or (x, y - 1, z) not in self.blocks):
            self.failed_departures += 1
            raise ApiError("path_not_found", extra={"pos": self.st["pos"][:]})
        return super().move_to(pos=pos, **kwargs)


class SurfaceDepartureTests(unittest.TestCase):
    anchor = (100, 64, 0)
    neighbor = (101, 64, 0)
    label = "bee_nest"

    def _landmarks(self, state):
        memo = memo_for(state)
        for cell in (self.anchor, self.neighbor):
            memo.record_landmark(self.label, cell)
        return memo

    def _travel(self, ex, state):
        return walk_to_landmark_anchor(ex, state, state.st, self.anchor, label=self.label, rng=0)

    def test_no_first_waypoint_only_blocks_local_departure(self):
        ex, state = _PitWorld(wall="bedrock").session()
        memo = self._landmarks(state)
        with self.assertRaises(EnvBlocked) as ctx:
            drive(self._travel(ex, state), ex)
        self.assertNotIsInstance(ctx.exception, LandmarkRouteBlocked)
        self.assertEqual(ctx.exception.wake_on, "cell_or_inventory_changed")
        self.assertFalse(landmark_route_cooling(state, state.st, self.label, memo))
        for cell in (self.anchor, self.neighbor):
            self.assertFalse(memo.is_blocked(cell, category="landmark"))

    def test_first_path_misses_cut_a_tread_then_retry_from_the_rim(self):
        world = _PitWorld()
        ex, state = world.session()
        memo = self._landmarks(state)
        steps = drive(self._travel(ex, state), ex)
        self.assertGreater(world.failed_departures, 0)
        self.assertIn("dig", [step["op"] for step in steps])
        self.assertEqual(tuple(map(math.floor, state.pos)), self.anchor)
        self.assertFalse(memo.is_blocked(self.anchor, category="landmark"))

    def test_dawn_at_the_recorded_box_exit_is_not_finished_while_still_in_a_pit(self):
        world = _PitWorld(roof=True)
        ex, state = world.session()
        exit_cell = (0, 62, 0)
        state.set_sealed_shelter({
            "kind": "surface_box", "dim": "overworld", "pos": [0, 63, -1], "entrance": (0, 63, -1),
            "exit_plan": {"mode": "surface_box"}, "exit_cells": (exit_cell,),
            "opening": True, "dawn_exit": True,
        })
        skill = NightShelter()
        drive(skill, ex, state)
        x, y, z = map(math.floor, state.pos)
        self.assertGreaterEqual(y, 64)
        self.assertTrue(any(op == "move_to" for op, _ in world.calls))
        self.assertNotIn((x, y + 2, z), world.blocks)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(skill.verify_done(state), "")
