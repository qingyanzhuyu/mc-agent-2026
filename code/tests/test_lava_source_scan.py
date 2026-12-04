"""Bucket source selection from filtered and fresh local lava observations."""

import unittest
from unittest.mock import patch

from mcagent.skills.lava_source_scan import scan_bucket_sources
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.world_memo import memo_for


def lava(cell, level=None):
    row = {"name": "minecraft:lava", "pos": list(cell)}
    if level is not None:
        row["properties"] = {"level": level}
    return row


class SourceWorld(ScriptedWorld):
    def __init__(self, *scans, points):
        super().__init__()
        self.st["dimension"] = "overworld"
        self.queue("find_blocks", *scans)
        self.points = points
        self.reads = []

    def get_block(self, pos):
        cell = tuple(pos)
        self.reads.append(cell)
        return self.points.get(cell, {"name": "stone"})


class LavaSourceScanTests(unittest.TestCase):
    def test_filtered_scan_keeps_confirmed_source_after_twelve_ignored_filter_rows(self):
        source, wrong = (3, 64, 0), (2, 64, 0)
        flows = [lava((x, 62, z), "4") for x in range(-2, 2) for z in range(3)]
        wrong_row = {"name": "water", "pos": list(wrong), "properties": {"level": "0"}}
        world = SourceWorld({"blocks": [*flows, wrong_row, lava(source, "0")]},
                            points={source: lava(source, 0), wrong: lava(wrong, 0)})
        ex, state = world.session()

        with patch("mcagent.skills.lava_source_scan.card_hit") as hit:
            sources, scan = scan_bucket_sources(ex, state, radius=9, limit=20)

        world.assert_exhausted()
        self.assertEqual(world.reads, [source])
        self.assertEqual(sources, [source])
        self.assertEqual([row["pos"] for row in scan["blocks"]], [r["pos"] for r in [*flows, lava(source)]])
        self.assertEqual(scan["blocks"][-1]["properties"], {"level": "0"})
        self.assertEqual(scan["origin"], [0.5, 64.0, 0.5])
        self.assertEqual(world.calls, [("find_blocks", {"types": ["lava"], "radius": 9, "limit": 20,
                                                        "properties": {"level": "0"}, "mature": None})])
        self.assertIn("前 12", next(c.args[1] for c in hit.call_args_list if c.args[0] == "C-706"))
        self.assertIsNotNone(memo_for(state).lava_pools()[0].confirmed_at)

    def test_follows_three_fresh_cardinal_steps_including_falling_flow(self):
        rim, bend, fall, source = (3, 64, 1), (3, 64, 0), (2, 64, 0), (2, 65, 0)
        world = SourceWorld({"blocks": []}, {"blocks": [lava(rim, "7")]},
                            points={rim: lava(rim, 7), bend: lava(bend, "3"),
                                    fall: lava(fall, "8"), source: lava(source, "0")})
        ex, state = world.session()

        with patch("mcagent.skills.lava_source_scan.card_hit") as hit:
            sources, scan = scan_bucket_sources(ex, state, radius=8, limit=12)

        world.assert_exhausted()
        self.assertEqual(sources, [source])
        self.assertEqual([b["pos"] for b in scan["blocks"]], [list(rim)])
        self.assertEqual([call[1]["properties"] for call in world.calls], [{"level": "0"}, None])
        self.assertEqual(world.calls[-1][1]["types"], ["lava", "lava_cauldron"])
        self.assertEqual(set(memo_for(state).lava_pools()[0].sources), {source})
        self.assertEqual(world.reads.count(rim), 1)
        self.assertEqual(world.reads.count(source), 1)
        self.assertTrue(any(c.args[0] == "C-1304" for c in hit.call_args_list))
        self.assertEqual(ex.acts, [])

    def test_does_not_walk_through_unproven_flow_or_past_three_steps(self):
        rim, neighbor, end = (2, 64, 0), (3, 64, 0), (6, 64, 0)
        below, diagonal = (2, 63, 0), (1, 64, 1)
        for suspect in (lava(neighbor), lava(neighbor, 16), lava(neighbor, 7),
                        {"name": "water", "properties": {"level": 1}}, lava(neighbor, 5)):
            with self.subTest(suspect=suspect):
                world = SourceWorld({"blocks": []}, {"blocks": [lava(rim, 7)]}, points={
                    rim: lava(rim, 7), neighbor: suspect, (4, 64, 0): lava((4, 64, 0), 3),
                    (5, 64, 0): lava((5, 64, 0), 1), end: lava(end, 0),
                    below: lava(below, 0), diagonal: lava(diagonal, 0),
                })
                ex, state = world.session()

                sources, _ = scan_bucket_sources(ex, state, radius=8, limit=12)

                self.assertEqual(sources, [])
                self.assertTrue({below, diagonal, end}.isdisjoint(world.reads))
                if suspect != lava(neighbor, 5):
                    self.assertNotIn((4, 64, 0), world.reads)
                self.assertEqual(memo_for(state).query("lava_source"), [])

    def test_missing_level_requires_fresh_proof_and_keeps_original_row(self):
        source = (2, 64, 0)
        world = SourceWorld({"blocks": [lava(source)]}, points={source: lava(source, 0)})
        ex, state = world.session()

        with patch("mcagent.skills.lava_source_scan.card_hit") as hit:
            sources, scan = scan_bucket_sources(ex, state, radius=8, limit=12)

        self.assertEqual(sources, [source])
        self.assertNotIn("properties", scan["blocks"][0])
        self.assertTrue(any(c.args[0] == "C-706" and "缺属性" in c.args[1] for c in hit.call_args_list))
        world.assert_exhausted()

    def test_stale_level_zero_is_not_a_source_and_cauldron_needs_no_level(self):
        stale, cauldron = (2, 64, 0), (3, 64, 0)
        cauldron_row = {"name": "minecraft:lava_cauldron", "pos": list(cauldron)}
        world = SourceWorld({"blocks": [lava(stale, 0)]}, {"blocks": [cauldron_row]},
                            points={cauldron: cauldron_row})
        ex, state = world.session()

        sources, scan = scan_bucket_sources(ex, state, radius=8, limit=12)

        world.assert_exhausted()
        self.assertEqual(sources, [cauldron])
        self.assertEqual([b["pos"] for b in scan["blocks"]], [list(stale), list(cauldron)])
        self.assertEqual(memo_for(state).lava_pools()[0].sources, (cauldron,))

    def test_cooled_pool_seeds_and_upstream_sources_are_skipped(self):
        rim, source = (5, 64, 0), (6, 64, 0)
        for cool_seed in (False, True):
            with self.subTest(cool_seed=cool_seed):
                world = SourceWorld({"blocks": []}, {"blocks": [lava(rim, 2)]},
                                    points={rim: lava(rim, 2), source: lava(source, 0)})
                ex, state = world.session()
                with patch.object(memo_for(state), "lava_cooling", side_effect=lambda p, **_: (
                    p == source or (cool_seed and p == rim)
                )):
                    sources, _ = scan_bucket_sources(ex, state, radius=8, limit=12)

                self.assertEqual(sources, [])
                self.assertNotIn(source, world.reads)
                self.assertEqual(rim not in world.reads, cool_seed)

    def test_point_read_crossing_scope_discards_batch_and_defers_confirmation(self):
        first, second = (2, 64, 0), (3, 64, 0)
        world = SourceWorld({"blocks": [lava(first), lava(second)]}, points={})
        ex, state = world.session()

        def read(pos):
            if tuple(pos) == second:
                state.set_status({**world.st, "dimension": "the_nether"})
            return lava(pos, 0)

        with patch.object(world, "get_block", side_effect=read):
            sources, scan = scan_bucket_sources(ex, state, radius=8, limit=12)

        self.assertEqual(sources, [])
        self.assertFalse(scan["ready"])
        self.assertEqual(scan["blocks"], [])
        self.assertEqual(memo_for(state).query("lava_source", dimension="overworld"), [])
        self.assertEqual(memo_for(state).query("lava_source", dimension="the_nether"), [])
        world.assert_exhausted()
