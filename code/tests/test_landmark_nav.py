"""Offline regressions for landmark navigation and excavation."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills.buried_landmark import underground_start
from mcagent.skills.landmark_nav import (
    LandmarkRouteBlocked,
    approach_buried_structure,
    walk_or_excavate_landmark,
)
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class TrialLandmarkNavigationTests(unittest.TestCase):
    start = (0, -38, 0)
    kind = "trial_chambers"

    def _chamber(self, rise, *, known_mine=True):
        y = self.start[1]
        target = (27, y + rise, 0)
        blocks = {(x, h, z): "deepslate" for x in range(-2, 30)
                  for h in range(y - 2, y + 6) for z in range(-2, 3)}
        # High clearance above the starting tread, but a solid wall on the way in.
        for h in range(y, y + 6):
            del blocks[(0, h, 0)]
        for z, tread_y in ((-1, y + 1), (1, y - 1)):
            for h in range(tread_y, tread_y + 3):
                del blocks[(0, h, z)]
        for x in range(24, 29):
            for z in range(-1, 2):
                blocks[(x, y - 1, z)] = "tuff_bricks"
                for h in range(y, y + 5):
                    del blocks[(x, h, z)]
        blocks[target] = "vault"
        world = GridWorld(pos=(0.5, y, 0.5), blocks=blocks, items={"iron_pickaxe": 1})
        world.st.update(dimension="overworld", is_day=True)

        def find_blocks(*, types, radius, **_):
            dist = math.dist(world.st["pos"], target)
            return {"blocks": [{"name": "vault", "pos": target, "dist": dist}]
                    if "vault" in types and dist <= radius else []}

        world.find_blocks = find_blocks
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark(self.kind, target)
        if known_mine:
            shaft = ((0, y + 1, -1), self.start, (0, y - 1, 1))
            memo.set_mine_shaft(shaft[0], lowest_pos=shaft[-1], route=shaft)
        return world, ex, state, target

    def _assert_entered_on_start_level(self, ex, state, target):
        self.assertIn("dig", ex.acts)
        [(anchor, route, complete)] = memo_for(state).landmark_accesses(self.kind)
        self.assertEqual(anchor, target)
        self.assertTrue(complete)
        self.assertEqual(route[0], self.start)
        self.assertTrue(all(y == self.start[1] for _, y, _ in route))
        self.assertEqual(route[-1], block_cell(state.pos))
        self.assertIn(route[-1][0], range(24, 29))

    def test_known_mine_without_roof_excavates_horizontally_into_trial_chamber(self):
        for rise in (0, 1, 3):
            with self.subTest(rise=rise):
                _, ex, state, target = self._chamber(rise)
                self.assertFalse(underground_start(ex, self.start, target))
                drive(approach_buried_structure(ex, state, state.st, self.kind, target, excavate=True), ex)
                self._assert_entered_on_start_level(ex, state, target)
                self.assertLess(ex.acts.index("dig"), ex.acts.index("move_to"))

    def test_navigation_from_known_mine_excavates_before_trying_to_walk(self):
        _, ex, state, target = self._chamber(1)
        drive(walk_or_excavate_landmark(ex, state, state.st, target, label=self.kind,
                                       rng=2, dig_kind=self.kind), ex)
        self._assert_entered_on_start_level(ex, state, target)
        self.assertLess(ex.acts.index("dig"), ex.acts.index("move_to"))

    def test_blocked_walk_can_excavate_after_reaching_mine_tread(self):
        world, ex, state, target = self._chamber(1)
        y = self.start[1]
        for h in range(y + 1, y + 6):
            world.blocks.pop((0, h, -1), None)
        world.st["pos"] = [0.5, y + 1, -0.5]  # Uncovered shaft mouth, not yet in the mine.
        state.refresh_status(ex.client, force_network=True)

        def blocked_walk(*args, **kwargs):
            world.st["pos"] = [0.5, y, 0.5]
            raise LandmarkRouteBlocked(self.kind)

        with patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor", side_effect=blocked_walk):
            drive(walk_or_excavate_landmark(ex, state, state.st, target, label=self.kind,
                                           rng=2, dig_kind=self.kind), ex)
        self._assert_entered_on_start_level(ex, state, target)

    def test_known_mine_with_anchor_too_high_keeps_underground_deferral(self):
        _, ex, state, target = self._chamber(4)
        with self.assertRaisesRegex(EnvBlocked, "无同层或矿井接入"):
            drive(walk_or_excavate_landmark(ex, state, state.st, target, label=self.kind,
                                           rng=2, dig_kind=self.kind), ex)
        self.assertEqual(ex.acts, [])

    def test_blocked_walk_does_not_excavate_without_mine_evidence(self):
        _, ex, state, target = self._chamber(1, known_mine=False)
        with patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor",
                   side_effect=LandmarkRouteBlocked(self.kind)):
            with self.assertRaises(LandmarkRouteBlocked):
                drive(walk_or_excavate_landmark(ex, state, state.st, target, label=self.kind,
                                               rng=2, dig_kind=self.kind), ex)
        self.assertNotIn("dig", ex.acts)
