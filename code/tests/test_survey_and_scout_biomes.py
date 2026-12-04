"""Regression coverage for badlands exploration and stale void-edge checkpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mcagent.loop.starter_skills import ScoutIsland, VISITED_ANCHORS, _scout_anchor_cluster, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.scout_breakout import ScoutBreakout
from mcagent.skills.survey import SurveyIsland, _pick_sector_waypoint, survey_sector
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_stage2_survey import _SurveyGridWorld
from tests.test_world_memo_skills import MemoSkillWorld


class _BatchSurveyWorld(_SurveyGridWorld):
    def get_blocks_batch(self, positions, **kwargs):
        self.calls.append(("get_blocks_batch", {"positions": tuple(positions)}))
        return {p: self.get_block(p) for p in positions if p not in self.unloaded}

    unloaded = frozenset()


def _dense_badlands(extra):
    ground = {
        (x, y, z): "terracotta"
        for x in range(-8, 9) for z in range(-8, 9) if x * x + z * z <= 64
        for y in range(91, 94)
    }
    ground.update(extra)
    return _BatchSurveyWorld(pos=(0.5, 94, 0.5), blocks=ground, biome="badlands")


class SurveyAndScoutBiomeTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_scout_uses_badlands_ground(self):
        for ground in ("terracotta", "orange_terracotta", "red_sand"):
            with self.subTest(ground=ground):
                world = _SurveyGridWorld(pos=(0.5, 102, 0.5), blocks={(0, 101, 0): ground, (12, 101, 0): ground})
                ex, state = world.session()
                drive(ScoutIsland(), ex, state)
                self.assertEqual(world.move_calls, [[12.5, 102, 0.5]])

    def test_scout_samples_outer_grass_and_clears_only_supported_void_hints(self):
        world = _dense_badlands({
            **{(x, 93, 0): "grass_block" if x >= 18 else "terracotta" for x in range(9, 24)},
            (-26, 93, 0): "terracotta", (-26, 95, 0): "polished_andesite",
            (0, 93, 26): "grass_block",
        })
        world.unloaded = {(0, 95, 26)}
        ex, state = world.session()
        memo = memo_for(state)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "memo.json"
            path.write_text(json.dumps({
                "schema_version": 1, "landmark_version": 0,
                "stations": {}, "landmarks": {}, "portals": {}, "resources": [],
                "void_edges": {"overworld": [[25, 0], [-26, 0], [0, 26]]},
            }), encoding="utf-8")
            self.assertTrue(memo.load_checkpoint(path))

        drive(ScoutIsland(radius=36), ex, state)

        outer_batches = [args for action, args in world.calls
                         if action == "get_blocks_batch" and (20, 75, 0) in args["positions"]]
        self.assertEqual(len(outer_batches), 1)
        self.assertEqual(state.pos, [20.5, 94.0, 0.5])
        self.assertCountEqual(memo.void_edges(), [(-26, 0), (0, 26)])

    def test_scout_considers_sampled_descent_when_nearby_waypoints_are_cooled(self):
        # Terraces give bounded descents to the navigator without exposing a sampled landing at x=14.
        floors = (92, 91, 90, 88, 87, 85, 85, 84, 82, 81, 80, 79)
        world = _dense_badlands({(x, y, 0): "red_sand" for x, y in enumerate(floors, start=9)})
        ex, state = world.session()
        cache = voxel_cache_for(state)
        for x, y, z in world.blocks:
            if x * x + z * z <= 64:
                cache.mark_unreachable("scout_island", _scout_anchor_cluster((x, y + 1, z)))

        drive(ScoutIsland(radius=36), ex, state)

        self.assertEqual(state.pos, [20.5, 80.0, 0.5])

    def test_scout_checks_headroom_before_using_highland_descent(self):
        world = _SurveyGridWorld(pos=(0.5, 102, 0.5), blocks={
            (0, 101, 0): "terracotta",
            (3, 98, 0): "obsidian",
            (18, 83, 0): "orange_terracotta", (18, 85, 0): "polished_andesite",
            (10, 83, 0): "red_sand",
        })
        ex, state = world.session()
        events = []
        ex.on_reach_fallback = events.append
        # The current navigator can step onto the observed terrace, but must not jump the rest of the cliff.
        with self.assertRaises(EnvBlocked):
            drive(ScoutIsland(), ex, state)
        self.assertEqual(world.move_calls, [[3.5, 99, 0.5]])
        self.assertEqual({tuple(event["target"]) for event in events}, {(10.5, 84, 0.5)})

    def test_scout_prefers_regular_height_window_over_descent(self):
        world = _SurveyGridWorld(pos=(0.5, 102, 0.5), blocks={
            (0, 101, 0): "terracotta", (8, 98, 0): "terracotta", (18, 83, 0): "red_sand",
        })
        ex, state = world.session()
        drive(ScoutIsland(), ex, state)
        self.assertEqual(world.move_calls, [[8.5, 99, 0.5]])

    def test_scout_retries_land_anchor_if_range_stops_on_canopy(self):
        class RangeStopWorld(_SurveyGridWorld):
            def move_to(self, x=None, z=None, *, pos=None, rng=1, **kwargs):
                if pos == [10.5, 78, 0.5] and rng >= 1:
                    pos = [9.5, 78, 0.5]
                return super().move_to(x, z, pos=pos, rng=rng, **kwargs)

        world = RangeStopWorld(pos=(0.5, 78, 0.5), biome="dark_forest", blocks={
            (0, 77, 0): "grass_block", (10, 77, 0): "grass_block",
            (9, 77, 0): "dark_oak_leaves", (6, 77, 0): "grass_block",
        })
        ex, state = world.session()
        drive(ScoutIsland(radius=16), ex, state)
        self.assertEqual(world.move_calls, [[9.5, 78, 0.5], [6.5, 78, 0.5]])

    def test_scout_short_descent_prefers_grass_over_lower_canopy_step(self):
        world = _SurveyGridWorld(pos=(0.5, 78, 0.5), biome="dark_forest", blocks={
            (0, 77, 0): "dark_oak_leaves", (0, 74, 1): "dark_oak_leaves",
            (1, 76, 0): "grass_block",
        })
        ex, state = world.session()
        drive(ScoutIsland(radius=16), ex, state)
        self.assertEqual(world.move_calls, [[1.5, 77, 0.5]])

    def test_survey_prefers_even_expanded_height_grass_over_tree_support(self):
        for tree in ("dark_oak_leaves", "dark_oak_log"):
            for grass_x, grass_y in ((8, 76), (16, 72), (None, None)):
                with self.subTest(tree=tree, grass_x=grass_x, grass_y=grass_y):
                    blocks = {(0, 76, 0): "grass_block", (16, 77, 0): tree}
                    if grass_x is not None:
                        blocks[grass_x, grass_y, 0] = "grass_block"
                    world = _BatchSurveyWorld(
                        pos=(0.5, 77, 0.5), blocks=blocks, biome="dark_forest",
                    )
                    ex, state = world.session()
                    drive(SurveyIsland(sectors=1, radius=16), ex, state)
                    expected = [grass_x + 0.5, grass_y + 1, 0.5] if grass_x is not None else [16.5, 78, 0.5]
                    self.assertEqual(world.move_calls, [expected])

    def test_survey_radar_canopy_does_not_outrank_sector_ground(self):
        for has_grass in (True, False):
            with self.subTest(has_grass=has_grass):
                blocks = {(0, 76, 0): "grass_block", (0, 77, 16): "dark_oak_leaves"}
                if has_grass:
                    blocks[16, 76, 0] = "grass_block"
                world = _SurveyGridWorld(pos=(0.5, 77, 0.5), blocks=blocks, biome="dark_forest")
                ex, state = world.session()
                memo_for(state).record_landmark("village", (0, 78, 32), meta={"radar": True})
                drive(SurveyIsland(sectors=1, radius=16), ex, state)
                self.assertEqual(world.move_calls, [[16.5, 77, 0.5] if has_grass else [0.5, 78, 16.5]])

    def test_survey_finds_canyon_landing_and_removes_stale_edge(self):
        world = _BatchSurveyWorld(pos=(0.5, 102, 0.5), blocks={
            (0, 101, 0): "terracotta", (8, 84, 0): "red_sand",
        })
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_void_edge((8, 0))
        self.assertEqual(_pick_sector_waypoint(ex, state, (0.5, 102, 0.5), "overworld", 0, 4, 8), [8.5, 85, 0.5])
        self.assertEqual(memo.void_edges(), [])

    def test_survey_does_not_record_void_above_deep_terrain_or_unknown(self):
        for bottom in ("terracotta", "water", None):
            with self.subTest(bottom=bottom):
                blocks = {(0, 101, 0): "terracotta"}
                if bottom is not None:
                    blocks[4, 78, 0] = bottom
                world = _BatchSurveyWorld(pos=(0.5, 102, 0.5), blocks=blocks)
                if bottom is None:
                    world.unloaded = {(4, 78, 0)}
                ex, state = world.session()
                self.assertIsNone(_pick_sector_waypoint(ex, state, (0.5, 102, 0.5), "overworld", 0, 4, 4))
                self.assertEqual(memo_for(state).void_edges(), [])

    def test_survey_records_void_only_when_depth_samples_are_known_air(self):
        world = _BatchSurveyWorld(blocks={(0, 63, 0): "terracotta", (4, 48, 0): "void_air"})
        world.unloaded = {(4, 40, 0)}
        ex, state = world.session()
        self.assertIsNone(_pick_sector_waypoint(ex, state, (0.5, 64, 0.5), "overworld", 0, 4, 4))
        memo = memo_for(state)
        self.assertEqual(memo.void_edges(), [(4, 0)])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "memo.json"
            memo.save_checkpoint(path)
            restored = WorldResourceMemo()
            self.assertTrue(restored.load_checkpoint(path))
        restored.prune_void_edges_near((0, 0))
        self.assertTrue(restored.is_near_void_edge((0, 0), margin=8.0))

    def test_scout_clears_loaded_edges_from_confirmed_ground_and_keeps_other_edges(self):
        old = WorldResourceMemo()
        world = _SurveyGridWorld(pos=(0.5, 102, 0.5), blocks={
            (0, 101, 0): "polished_andesite", (14, 101, 0): "orange_terracotta",
        })
        ex, state = world.session()
        memo = memo_for(state)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "memo.json"
            path.write_text(json.dumps({
                "schema_version": 1, "landmark_version": 0,
                "stations": {}, "landmarks": {}, "portals": {}, "resources": [],
                "void_edges": {"overworld": [[0, 1], [12, 0], [32, 0]], "the_nether": [[12, 0]]},
            }), encoding="utf-8")
            self.assertTrue(memo.load_checkpoint(path))
            self.assertTrue(memo.is_near_void_edge((14, 0), margin=8.0))
            drive(ScoutIsland(), ex, state)
            self.assertEqual(world.move_calls, [[14.5, 102, 0.5]])
            self.assertFalse(memo.is_near_void_edge((14, 0), margin=8.0))
            memo.save_checkpoint(path)
            self.assertTrue(old.load_checkpoint(path))
        self.assertEqual(old.void_edges(), [(32, 0)])
        self.assertEqual(old.void_edges(dimension="the_nether"), [(12, 0)])
        old.prune_void_edges_near((34, 0))
        self.assertEqual(old.void_edges(), [])


class ScoutBreakoutTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def _block_wood(self, ex, state):
        with self.assertRaises(EnvBlocked) as blocked:
            drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "exposed_log")

    def test_survey_does_not_follow_spawn_or_radar_back_during_breakout(self):
        origin = (0.5, 77, -48.5)
        radar_floor = (0, 76, -33)
        sector_floor = (5, 76, -34)
        for heading, forward, prefer_radar, landing in (
            (270, (0, 76, -65), True, (0, 76, -65)),
            (270, (8, 76, -63), True, (8, 76, -63)),
            (270, None, True, None),
            (270, None, False, None),
            (0, (16, 76, -49), True, (16, 76, -49)),
            (None, None, True, radar_floor),
            (None, None, False, sector_floor),
        ):
            with self.subTest(heading=heading, forward=forward, prefer_radar=prefer_radar):
                blocks = dict.fromkeys(((0, 76, -49), radar_floor, sector_floor), "grass_block")
                if forward is not None:
                    blocks[forward] = "grass_block"
                world = _SurveyGridWorld(pos=origin, blocks=blocks)
                ex, state = world.session()
                memo = memo_for(state)
                spawn = memo.set_spawn((0.5, 77, 0.5))
                memo.record_landmark("village", (0, 78, -16), meta={"radar": True})
                memo.set_scout_breakout(ScoutBreakout(heading), dimension="overworld")

                drive(survey_sector(ex, state, radius=16, ring_radius=16, anchor=spawn,
                                    prefer_radar=prefer_radar), ex, state)

                expected = [] if landing is None else [[landing[0] + 0.5, 77, landing[2] + 0.5]]
                self.assertEqual(world.move_calls, expected)

    def test_keeps_heading_past_150_blocks_and_releases_on_first_log(self):
        world = MemoSkillWorld(blocks={
            **{(x, 63, 0): "red_sand" for x in range(0, 195)},
            **{(x, 64, 0): "terracotta" for x in range(-26, 0)},
            **{(44, 63, z): "grass_block" for z in range(1, 27)},
            (190, 64, 0): "oak_log",
        })
        ex, state = world.session()
        memo_for(state).set_spawn(state.pos)
        self._block_wood(ex, state)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            for hop in range(20):
                before = state.pos[0]
                # History favors the side branch and would penalize the locked corridor.
                VISITED_ANCHORS.extend((before + d, 0.5) for d in range(1, 22))
                drive(make("scout_island"), ex, state)
                memo = memo_for(state)
                if memo.query("wood"):
                    self.assertGreaterEqual(before - 0.5, 150)
                    self.assertIsNone(memo.get_scout_breakout(dimension="overworld"))
                    break
                self.assertGreater(state.pos[0], before)
                self.assertEqual(state.pos[2], 0.5)
                self.assertEqual(memo.get_scout_breakout(dimension="overworld").heading, 0)
                if hop == 3:
                    memo.save_checkpoint(path)
                    reset_world_memo()
                    ex, state = world.session()
                    memo = memo_for(state)
                    self.assertTrue(memo.load_checkpoint(path))
                    self.assertEqual(memo.get_scout_breakout(dimension="overworld").heading, 0)
            else:
                self.fail("scouting never found the oak log")
        drive(make("gather_wood", {"count": 1}), ex, state)
        self.assertEqual(state.count("oak_log"), 1)

    def test_third_blocked_hop_rotates_after_checkpoint_restore(self):
        world = MemoSkillWorld(
            blocks={(x, 63, z): "grass_block" for x, z in [(0, 0), (11, 0), (8, 0), (4, 8)]},
            move_failures={(x + 0.5, 64, 0.5): "path_not_found" for x in (11, 8, 6)},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_spawn(state.pos)
        self._block_wood(ex, state)
        with self.assertRaises(Replan):
            drive(make("scout_island"), ex, state)
        self.assertEqual(
            [d["pos"] for op, d in world.calls if op == "move_to"],
            [[11.5, 64, 0.5], [8.5, 64, 0.5]],
        )
        breakout = memo.get_scout_breakout(dimension="overworld")
        self.assertEqual((breakout.heading, breakout.blocked_hops), (0, 2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo.save_checkpoint(path)
            ex, state = world.session()
            memo = memo_for(state)
            self.assertTrue(memo.load_checkpoint(path))
        # Previously tried stands are now flooded; only one forward stand remains.
        world.blocks.update({(11, 63, 0): "water", (8, 63, 0): "water", (6, 63, 0): "grass_block"})
        world.calls.clear()
        with self.assertRaises(Replan):
            drive(make("scout_island"), ex, state)
        self.assertEqual([d["pos"] for op, d in world.calls if op == "move_to"], [[6.5, 64, 0.5]])
        self.assertEqual(memo.get_scout_breakout(dimension="overworld").heading, 60)
        drive(make("scout_island"), ex, state)
        self.assertEqual(state.pos, [4.5, 64, 8.5])
        self.assertEqual(memo.get_scout_breakout(dimension="overworld").blocked_hops, 0)

    def test_village_radar_releases_lock_without_a_log_observation(self):
        world = MemoSkillWorld(blocks={(x, 63, 0): "grass_block" for x in range(33)})
        ex, state = world.session()
        self._block_wood(ex, state)
        drive(make("scout_island"), ex, state)
        memo = memo_for(state)
        self.assertIsNotNone(memo.get_scout_breakout(dimension="overworld"))
        memo.ingest_find_blocks(
            {"blocks": [{"name": "hay_block", "pos": [95, 63, 0]}]},
            radar_tags={"hay_block": ("village",)},
        )
        drive(make("scout_island"), ex, state)
        self.assertFalse(memo.query("wood"))
        self.assertIsNone(memo.get_scout_breakout(dimension="overworld"))
