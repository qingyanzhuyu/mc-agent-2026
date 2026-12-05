"""C-1533: a recorded trials anchor is reached by a sealed tunnel from the camp/mine, not the surface."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills import landmark_nav
from mcagent.skills.buried_landmark import BuriedTravel
from mcagent.skills.diamond_camp import (
    trial_tunnel_budget_s,
    trial_tunnel_cells,
    trial_tunnel_objective_budget_s,
    trial_tunnel_ready,
)
from mcagent.skills.landmark_nav import approach_buried_structure
from mcagent.skills.sightline import block_cell
from mcagent.skills.survey import DiscoverStructure
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class FarTrialTunnelTests(unittest.TestCase):
    start = (0, -20, 0)
    target = (150, -20, 0)
    kind = "trial_chambers"

    def _world(self, *, camp=True, shaft=True, rise=0, distance=150):
        y = self.start[1]
        target = (distance, y + rise, 0)
        blocks = {(x, h, z): "deepslate" for x in range(-3, distance + 10)
                  for h in range(y - 2, y + 5) for z in range(-3, 4)}
        # Own mine corridor from the stance; solid rock between it and the chamber forces a tunnel.
        for x in range(0, 100):
            for z in (-1, 0, 1):
                for h in (y, y + 1):
                    blocks[(x, h, z)] = "air"
        for x in range(distance - 3, distance + 4):
            for z in range(-2, 3):
                for h in (y, y + 1):
                    blocks[(x, h, z)] = "air"
                blocks[(x, y - 1, z)] = "tuff_bricks"
                blocks[(x, y + 2, z)] = "tuff_bricks"
        blocks[target] = "vault"
        world = GridWorld(pos=(0.5, float(y), 0.5), blocks=blocks, items={"iron_pickaxe": 1})
        world.st.update(dimension="overworld", is_day=True)

        def find_blocks(*, types, radius, **_):
            dist = math.dist(world.st["pos"], (target[0] + 0.5, float(target[1]), target[2] + 0.5))
            return {"blocks": [{"name": "vault", "pos": target, "dist": dist}]
                    if "vault" in (types or ()) and dist <= radius else []}

        world.find_blocks = find_blocks
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark(self.kind, target)
        if shaft:
            route = ((0, y + 1, 0), self.start)
            memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        if camp:
            memo.set_diamond_camp((1, y, 0), shaft_entry=(0, y + 1, 0), depth=y,
                                  route=((0, y + 1, 0), (1, y, 0)))
        return world, ex, state, target

    def test_far_anchor_cuts_a_sealed_tunnel_from_the_mine_instead_of_the_surface(self):
        world, ex, state, target = self._world()
        captured: dict = {}

        class SpyTravel(BuriedTravel):
            def __init__(self, *args, **kwargs):
                captured.update(kwargs)
                super().__init__(*args, **kwargs)

        with patch.object(landmark_nav, "BuriedTravel", SpyTravel):
            skill = DiscoverStructure(structure="trial_chambers")
            drive(skill, ex, state, max_steps=900)

        self.assertEqual(skill.verify_done(state), "")
        self.assertGreater(captured.get("segment_cells") or 0, 32)
        self.assertEqual(captured.get("budget_s"), trial_tunnel_budget_s(self.start, target))
        [(anchor, path, complete)] = memo_for(state).landmark_accesses(self.kind)
        self.assertEqual(anchor, target)
        self.assertTrue(complete)
        self.assertEqual(path[0], self.start)
        self.assertGreaterEqual(path[-1][0], 147)  # broke into the chamber instead of stopping short
        self.assertGreater(len(path), 128)  # no longer capped by the 128-block local-mine radius
        self.assertTrue(all(cell[1] in (-20, -19) for cell in path))
        moves = [args["pos"] for name, args in world.calls if name == "move_to" and args.get("pos")]
        self.assertTrue(any(block_cell(pos)[0] >= 147 for pos in moves))  # reached the chamber wall
        self.assertFalse(any(float(pos[1]) > -19 for pos in moves))  # never surfaced for the walk
        self.assertIn("dig", ex.acts)
        self.assertLessEqual(state.pos[1], -19)

    def test_underground_tread_without_camp_or_shaft_now_cuts_the_tunnel(self):
        """C-1561：已知试炼密室坐标时不再要求先有同层接入，从当前地下站位直接开阶梯。"""
        _, ex, state, target = self._world(camp=False, shaft=False)
        # 这条新路先按默认 32 格分段推进并保存已确认通路，下一趟从梯端续挖。
        with self.assertRaises(EnvBlocked) as paused:
            drive(approach_buried_structure(ex, state, state.st, self.kind, target, excavate=True), ex)
        self.assertEqual(paused.exception.retry_after_s, 2.0)
        [(anchor, path, complete)] = memo_for(state).landmark_accesses(self.kind)
        self.assertEqual(anchor, target)
        self.assertFalse(complete)
        self.assertGreater(len(path), 20)  # 本趟沿矿道推进到分段上限，路线已保存供续挖
        self.assertTrue(ex.acts)

    def test_anchor_above_the_mine_tread_is_not_cut_upwards(self):
        """C-1561 不放宽竖直方向：高差超过 3 格仍不向上硬凿。"""
        _, ex, state, target = self._world(rise=4)
        self.assertFalse(landmark_nav.trial_mine_tunnel_ready(
            state, state.st, (0, -20, 0), target, in_mine=True,
        ))
        self.assertFalse(trial_tunnel_ready(state, state.st, target))
        with self.assertRaisesRegex(EnvBlocked, "无同层或矿井接入"):
            drive(approach_buried_structure(ex, state, state.st, self.kind, target, excavate=True), ex)

    def test_sealed_mine_tread_can_start_the_far_tunnel(self):
        _, ex, state, target = self._world(camp=True, shaft=False)
        with patch.object(landmark_nav, "covered_landmark_mine", return_value=True), \
             patch.object(landmark_nav, "is_underground_in_mine", return_value=False):
            drive(approach_buried_structure(ex, state, state.st, self.kind, target, excavate=True),
                  ex, max_steps=1200)
        [(anchor, path, complete)] = memo_for(state).landmark_accesses(self.kind)
        self.assertEqual(anchor, target)
        self.assertTrue(complete)
        self.assertGreaterEqual(path[-1][0], 147)

    def test_anchor_above_the_mine_tread_is_not_cut_upwards(self):
        _, ex, state, target = self._world(rise=4)
        self.assertFalse(trial_tunnel_ready(state, state.st, target))
        with self.assertRaisesRegex(EnvBlocked, "无同层或矿井接入"):
            drive(approach_buried_structure(ex, state, state.st, self.kind, target, excavate=True), ex)


class TrialTunnelBudgetTests(unittest.TestCase):
    def _state(self, *, y=-20, camp_y=-20):
        world = GridWorld(pos=(0.5, float(y), 0.5), items={"iron_pickaxe": 1})
        world.st.update(dimension="overworld")
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_diamond_camp((1, camp_y, 0), shaft_entry=(0, camp_y + 1, 0), depth=camp_y,
                              route=((0, camp_y + 1, 0), (1, camp_y, 0)))
        return world, ex, state, memo

    def test_tunnel_budget_and_one_trip_cells_grow_with_distance(self):
        near, far = (0, -20, 0), (240, -20, 0)
        self.assertGreater(trial_tunnel_budget_s(near, (40, -20, 0)), 0.0)
        self.assertGreater(trial_tunnel_budget_s(near, far), trial_tunnel_budget_s(near, (40, -20, 0)))
        self.assertGreater(trial_tunnel_budget_s(near, far), 360.0)
        self.assertGreater(trial_tunnel_cells(near, far), trial_tunnel_cells(near, (40, -20, 0)))
        self.assertGreater(trial_tunnel_cells(near, far), 32)
        self.assertGreater(trial_tunnel_budget_s(near, (0, -62, 0)),
                           trial_tunnel_budget_s(near, (0, -20, 0)))

    def test_objective_budget_widens_only_for_a_sanctioned_trial_tunnel(self):
        _, _, state, memo = self._state()
        memo.record_landmark("trial_chambers", (240, -31, 0))
        self.assertGreater(trial_tunnel_objective_budget_s(state, memo, "minecraft_trials_edition"), 360.0)
        self.assertEqual(trial_tunnel_objective_budget_s(state, memo, "mine_diamond"), 0.0)
        self.assertTrue(trial_tunnel_ready(state, state.st, (240, -31, 0)))

    def test_surface_stance_does_not_widen_the_objective_budget(self):
        _, _, state, memo = self._state(y=65)
        memo.record_landmark("trial_chambers", (240, -31, 0))
        self.assertEqual(trial_tunnel_objective_budget_s(state, memo, "minecraft_trials_edition"), 0.0)

    def test_rise_above_the_tread_is_never_sanctioned(self):
        _, _, state, memo = self._state()
        self.assertFalse(trial_tunnel_ready(state, state.st, (240, -19, 0)))


if __name__ == "__main__":
    unittest.main()
