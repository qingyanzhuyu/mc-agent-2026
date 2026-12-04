"""Offline navigation contracts for the spyglass's geode approach."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked
from mcagent.skills.buried_landmark import BuriedRouteBlocked
from mcagent.skills.landmark_nav import goto_known_landmark_or_biome
from mcagent.skills.mine_return import continuing_dry_descent, record_mine_trail, recorded_workings
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

_KIND = "amethyst_geode"


class GeodeWorld(ScriptedWorld):
    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        hits = [
            {"name": name, "pos": list(cell), "dist": distance}
            for cell, name in self.blocks.items()
            if (not types or name in types)
            and (distance := math.dist(self.st["pos"], (cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5))) <= radius
        ]
        return {"blocks": sorted(hits, key=lambda hit: hit["dist"])[:limit]}


def _session(start, target, blocks):
    x, y, z = start
    world = GeodeWorld(pos=(x + 0.5, y, z + 0.5), blocks=blocks, items={"stone_pickaxe": 1})
    world.st.update(dimension="overworld", is_day=True)
    ex, state = world.session()
    memo = memo_for(state)
    memo.record_landmark(_KIND, target)
    return world, ex, state, memo


def _travel(ex, state):
    return goto_known_landmark_or_biome(ex, state, _KIND, allow_excavate=True, min_dist=0.0)


class SpyglassGeodeTravelTests(unittest.TestCase):
    def test_descends_from_y19_and_stops_at_the_first_reachable_cluster(self):
        start, landing = (0, 19, 0), (0, 18, 1)
        cluster, budding = (0, 18, 3), (1, 18, 0)
        blocks = {
            (0, 18, 0): "stone",
            **{(1, y, 0): "stone" for y in range(17, 21)},
            **{(0, y, 1): "stone" for y in range(17, 21)},
            (0, 18, 4): "budding_amethyst",  # Side-mounted cluster.
            cluster: "amethyst_cluster",
            budding: "budding_amethyst",
        }
        for target_y, remote_access in ((7, False), (7, True), (10, None)):
            with self.subTest(target_y=target_y, remote_access=remote_access):
                target = (6, target_y, 0)
                world, ex, state, memo = _session(start, target, blocks)
                if remote_access is not None:
                    # Even a completed surface stair is not the right entry from this mine level.
                    memo.record_landmark(_KIND, target, meta={
                        "access_route": ((1, 64, 0), (2, 63, 0)), "access_complete": remote_access,
                    })

                steps = drive(_travel(ex, state), ex)

                self.assertEqual({block_cell(s["pos"]) for s in steps if s["op"] == "dig"},
                                 {(0, y, 1) for y in range(18, 21)})
                self.assertEqual([block_cell(s["pos"]) for s in steps if s["op"] == "move_to"], [landing])
                self.assertEqual(block_cell(state.pos), landing)
                self.assertEqual(memo.landmark_accesses(_KIND), [(target, (start, landing), True)])
                self.assertEqual(recorded_workings(state, state.pos), (start, landing))
                self.assertFalse(continuing_dry_descent(state, landing, other_than=landing))
                self.assertEqual(world.blocks[cluster], "amethyst_cluster")
                self.assertEqual(world.blocks[budding], "budding_amethyst")

    def test_local_branch_extends_an_existing_dry_exit(self):
        start, landing, target = (0, 19, 0), (0, 18, 1), (0, 7, 6)
        blocks = {
            (0, 18, 0): "stone",
            (0, 17, 1): "stone",
            (0, 19, 1): "stone",  # Blocks reach until the descent is cleared.
            (0, 18, 3): "amethyst_cluster",
            (0, 18, 4): "budding_amethyst",
        }
        world, ex, state, _ = _session(start, target, blocks)
        exit_route = tuple((x, 19 - x, 0) for x in range(-45, 1))
        record_mine_trail(state, exit_route, scope=state.world_scope(), dry_descent=True, surface_entry=True)

        drive(_travel(ex, state), ex)

        self.assertEqual(block_cell(state.pos), landing)
        self.assertEqual(recorded_workings(state, state.pos), (*exit_route, landing))
        self.assertTrue(continuing_dry_descent(state, landing, other_than=landing))

    def test_protected_geode_blocks_cannot_be_cut_to_open_the_only_descent(self):
        protected = (1, 18, 0)
        for name in ("budding_amethyst", "amethyst_cluster"):
            with self.subTest(name=name):
                blocks = {(0, 18, 0): "stone", **{(1, y, 0): "stone" for y in range(17, 21)}}
                blocks[protected] = name
                world, ex, state, memo = _session((0, 19, 0), (6, 7, 0), blocks)

                with self.assertRaises(BuriedRouteBlocked) as blocked:
                    drive(_travel(ex, state), ex)

                self.assertEqual(blocked.exception.retry_after_s, 90.0)
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.blocks[protected], name)
                self.assertEqual(memo.landmark_accesses(_KIND), [])

    def test_hurt_during_surface_approach_cools_anchor_without_another_action(self):
        target = (6, 40, 0)
        blocks = {(x, 63, z): "stone" for x in range(-1, 8) for z in range(-1, 2)}
        world, ex, state, memo = _session((0, 64, 0), target, blocks)
        world.queue("move_to", {"pos": list(state.pos), "interrupted_by": "hurt"})
        with patch.object(memo, "_clock", return_value=1000.0) as clock:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(_travel(ex, state), ex)

            self.assertEqual(blocked.exception.wake_on, "cooldown")
            self.assertEqual(blocked.exception.retry_after_s, 180.0)
            self.assertEqual(ex.acts, ["move_to"])
            self.assertEqual(memo.landmark_accesses(_KIND), [])
            clock.return_value = 1179.9
            self.assertTrue(memo.is_blocked(target, category="landmark"))
            clock.return_value = 1180.1
            self.assertFalse(memo.is_blocked(target, category="landmark"))
