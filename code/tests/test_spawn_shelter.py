import unittest
from itertools import chain, product
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.runtime import Executor, Replan, State
from mcagent.skills import shelter_site
from mcagent.skills.spawn_shelter import BuildSpawnShelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_terrain_view import _Gateway


_EXITS = ((0, 3), (3, 0), (0, -3), (-3, 0))


def _foundation(x, z):
    return {(x + dx, 63, z + dz): "stone"
            for dx, dz in chain(product(range(-2, 3), repeat=2), _EXITS)}


def prefetch_grid(world, cells, *, scanned=None, **kwargs):
    snapshot = {cell: {"name": world.blocks.get(cell, "air")} for cell in cells}
    if scanned is not None:
        scanned.update(snapshot)
    return snapshot


class SpawnShelterSelectionTests(unittest.TestCase):
    def test_prefetched_rejected_sites_do_not_prevent_selecting_the_sixth(self):
        candidates = [(0, 0), (10, 0), (-10, 0), (0, 10), (0, -10),
                      (7, 7), (-7, 7), (7, -7), (-7, -7), (14, 0)]
        blocks = {}
        for x, z in candidates:
            blocks.update(_foundation(x, z))
        for x, z in candidates[:5]:
            # The footprint passes; a log or a puddle vetoes each exterior stance.
            for dx, dz in _EXITS:
                blocks[x + dx, 64, z + dz] = "water" if dz else "oak_log"
        world = GridWorld(blocks=blocks)
        ex, state = world.session()
        with (
            patch.object(shelter_site, "section_blocks", new=prefetch_grid),
            patch.object(world, "get_block", side_effect=AssertionError("unexpected point read")),
            # Isolate the read budget from the separate near-ring change.
            patch.object(shelter_site, "_RING_RADII", (10, 14)),
        ):
            site = shelter_site.select_shelter_site(ex, state, "overworld")
        self.assertEqual(site["center"], (7, 64, 7))
        self.assertEqual(site["edit_cost"], 0)

    def test_near_foundation_is_preferred_to_a_flat_outer_site(self):
        for distance in (4, 7):
            with self.subTest(distance=distance):
                world = GridWorld(blocks=_foundation(distance, 0) | _foundation(-10, 0))
                ex, state = world.session()
                with patch.object(shelter_site, "section_blocks", new=prefetch_grid):
                    center = shelter_site.select_shelter_center(ex, state, "overworld")
                self.assertEqual(center, (distance, 64, 0))

    def test_cached_cells_remain_usable_after_the_last_fallback(self):
        world = GridWorld(blocks=_foundation(0, 0))
        ex, state = world.session()
        omitted = (0, 65, 0)

        def prefetch(client, cells, **kwargs):
            snapshot = prefetch_grid(client, cells)
            snapshot.pop(omitted, None)
            return snapshot

        with (
            patch.object(shelter_site, "section_blocks", new=prefetch),
            patch.object(shelter_site, "_MAX_FALLBACK_READS", 1),
            patch.object(world, "get_block", wraps=world.get_block) as point_read,
        ):
            self.assertEqual(shelter_site.select_shelter_center(ex, state, "overworld"), (0, 64, 0))
        point_read.assert_called_once_with(list(omitted))

    def test_without_sections_the_scan_stops_after_180_point_requests(self):
        gateway = _Gateway()
        client = Client(Config("http://example.invalid", "", "", max_rps=100000, block_cache_ttl_s=0),
                        log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        state = State()
        ex = Executor(client, state, log=lambda _: None)
        with self.assertRaises(shelter_site.ShelterTerrainBlocked):
            shelter_site.select_shelter_site(ex, state, "overworld")
        self.assertEqual(sum(gateway.reads.values()), 180)


class ExistingHomeShelterTests(unittest.TestCase):
    def test_home_room_blocks_tier1_dispatch_and_a_preselected_build(self):
        world = GridWorld(blocks=_foundation(0, 0), items={"cobblestone": 64})
        ex, state = world.session()
        skill = BuildSpawnShelter()
        self.assertTrue(skill.can_start(state))

        memo = memo_for(state)
        memo.set_home_room((80, 65, -2), (80, 64, 0), (0, 1))
        self.assertEqual(memo.get_camp()["shelter_tier"], 0)
        self.assertIn("室内据点", BuildSpawnShelter.blocked(state))
        self.assertFalse(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "室内据点"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

    def test_remote_shelter_can_raise_tier_without_overwriting_home(self):
        memo = WorldResourceMemo()
        entry = (0, 65, -2)
        remote = (80, 64, 0)
        memo.set_home_room(entry, (0, 64, 0), (0, 1))
        home = memo.set_camp(
            entry, furnace=(0, 64, 1), chests={"kit": (1, 64, 0), "vault": (1, 64, 1), "bulk": (1, 64, 2)},
            chest_role="kit", stored_items={"iron_ingot": 4},
        )

        self.assertEqual(memo.set_camp(remote, shelter_tier=1), {**home, "shelter_tier": 1})
        self.assertEqual(memo.get_camp(), {**home, "shelter_tier": 1})

        expected = {**home, "shelter_tier": 2}
        updated = memo.set_camp(
            remote, shelter_tier=2, mine_entry=(80, 63, 1), furnace=(81, 64, 0),
            chests={"kit": (81, 64, 1), "vault": (81, 64, 2), "bulk": (81, 64, 3)},
            chest_role="kit", stored_items={"cobblestone": 8},
        )
        self.assertEqual(updated, expected)
        self.assertEqual(memo.set_camp(remote, shelter_tier=1), expected)
        self.assertEqual(memo.get_camp(), expected)
