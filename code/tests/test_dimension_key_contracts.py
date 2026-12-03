"""Dimension key compatibility across caches, leases, and world memo consumers."""

import unittest

from mcagent.runtime import State
from mcagent.skills.furnace_lease import FurnaceLeaseBook
from mcagent.skills.landmark_nav import select_landmark_anchor
from mcagent.skills.voxel_cache import VoxelCache
from mcagent.skills.workstations import record_placed_station
from mcagent.skills.world_memo import memo_for


class DimensionKeyContractsTests(unittest.TestCase):
    def test_furnace_lease_accepts_namespace_and_preserves_case(self):
        pos = (0, 64, 0)
        book = FurnaceLeaseBook(clock=lambda: 10.0)
        book.register_lease(pos, dimension="minecraft: Custom ", input_item="raw_iron", count=1)
        self.assertEqual(book.get_lease(pos, dimension="Custom").expected_output, "iron_ingot")
        self.assertIsNone(book.get_lease(pos, dimension="custom"))

    def test_voxel_cache_keeps_namespaced_and_bare_keys_separate(self):
        pos = (0, 64, 0)
        cache = VoxelCache(clock=lambda: 10.0)
        cache.ingest_find_blocks({"blocks": [{"pos": pos, "name": "netherrack"}]}, dimension=" minecraft:the_nether ")
        cache.ingest_find_blocks({"blocks": [{"pos": pos, "name": "basalt"}]}, dimension="the_nether")
        self.assertEqual(cache.peek_block(pos, dimension="minecraft:the_nether")["name"], "netherrack")
        self.assertEqual(cache.peek_block(pos, dimension="the_nether")["name"], "basalt")

    def test_landmark_links_short_dimension_aliases_to_canonical_anchors(self):
        state = State()
        for alias, canonical in (("NETHER", "the_nether"), ("END", "the_end")):
            with self.subTest(alias=alias):
                state.set_status({"pos": [0.5, 64, 0.5], "dimension": f"minecraft:{alias} "})
                anchor = (20, 64, 0)
                memo_for(state).record_landmark("portal", anchor, dimension=canonical)
                self.assertEqual(select_landmark_anchor(state, state.st, "portal"), (canonical, anchor))

    def test_workstations_normalize_status_dimension_and_explicit_override(self):
        state = State()
        state.set_status({"dimension": "minecraft: THE_NETHER "})
        first, second = (0, 64, 0), (1, 64, 0)
        record_placed_station(state, "furnace", first)
        record_placed_station(state, "furnace", second, dimension="minecraft: THE_END ")
        memo = memo_for(state)
        self.assertEqual(memo.stations("furnace", dimension="the_nether"), [first])
        self.assertEqual(memo.stations("furnace", dimension="the_end"), [second])
