"""Compare mine decisions on v1.3.27 section evidence and the single-cell API."""
from collections import Counter
from types import SimpleNamespace
import unittest

from mcagent.client import ApiError, Client, Config
from mcagent.skills.diamond_site import _safe_excavation, _standing
from mcagent.skills.iron_lava import _observed_route
from mcagent.skills.mine_return import _has_solid_mine_ceiling
from mcagent.skills.mining import dry_footing, safe_mine_column
from test_terrain_view import _Gateway


class _MiningGateway(_Gateway):
    def block_at(self, cell):
        name = self.name_at(cell)
        if name in ("oak_slab", "diamond_ore"):
            return {"name": name, "pos": list(cell), "diggable": True,
                    "properties": self.properties.get(cell, {})}
        return super().block_at(cell)


class TerrainViewMiningTests(unittest.TestCase):
    def paths(self, gateway):
        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.status()
        single = SimpleNamespace(get_block=lambda pos: gateway.block_at(tuple(pos)))
        return SimpleNamespace(client=client), SimpleNamespace(client=single)

    def test_mining_column_keeps_fluid_and_named_cut_checks(self):
        pos = (5, 65, 5)
        support = (5, 64, 5)
        face = (6, 65, 5)
        for name, waterlogged, masked_cut, safe in (
            ("stone", False, False, True),
            ("oak_slab", False, False, True),
            ("oak_slab", True, False, False),
            ("stone", False, True, False),
        ):
            with self.subTest(name=name, waterlogged=waterlogged, masked_cut=masked_cut):
                gateway = _MiningGateway()
                gateway.blocks[support] = "stone"
                gateway.blocks[face] = name
                gateway.properties[face] = {"waterlogged": waterlogged}
                if masked_cut:
                    gateway.blocks[pos] = "bedrock"
                    gateway.section_names[pos] = "occluded"
                section, single = self.paths(gateway)
                self.assertEqual(safe_mine_column(single, pos), safe)
                self.assertEqual(safe_mine_column(section, pos), safe)
                self.assertEqual(gateway.sections, {(0, 4, 0): 1})
                self.assertEqual(gateway.reads, Counter(
                    [face] if name == "oak_slab" else [pos] if masked_cut else []))

    def test_excavation_only_accepts_confirmed_diamond(self):
        stance, ore = (5, 65, 5), (7, 65, 5)
        for name, safe in (("diamond_ore", True), ("stone", False)):
            with self.subTest(name=name):
                gateway = _MiningGateway()
                gateway.blocks.update({(5, 64, 5): "stone", ore: name})
                gateway.section_names[ore] = "occluded"
                section, single = self.paths(gateway)
                self.assertEqual(_safe_excavation(single, stance, (ore,), ()), safe)
                self.assertEqual(_safe_excavation(section, stance, (ore,), ()), safe)
                self.assertEqual(gateway.reads, {ore: 1})

    def test_lava_retreat_checks_both_l_shapes_across_section_boundaries(self):
        start, end = (15, 65, 15), (17, 65, 17)
        for closed in (False, True):
            with self.subTest(closed=closed):
                gateway = _Gateway()
                for x, z in ((15, 16), (15, 17), (16, 17), (17, 17),
                             (16, 15), (17, 15), (17, 16)):
                    gateway.blocks[(x, 64, z)] = "stone"
                gateway.blocks[(15, 66, 16)] = "stone"
                if closed:
                    gateway.blocks[(16, 65, 15)] = "water"
                section, single = self.paths(gateway)
                self.assertEqual(_observed_route(single, start, end), not closed)
                self.assertEqual(_observed_route(section, start, end), not closed)
                self.assertGreaterEqual(len(gateway.sections), 3)
                self.assertTrue(all(count == 1 for count in gateway.sections.values()))
                self.assertFalse(gateway.reads)

    def test_failed_section_falls_back_without_treating_unloaded_air_as_clear(self):
        stance = (5, 65, 5)
        gateway = _Gateway()
        gateway.blocks[(5, 64, 5)] = "stone"
        gateway.section_errors[(0, 4, 0)] = ApiError("not_loaded", "section not loaded")
        section, single = self.paths(gateway)
        self.assertTrue(_standing(single, stance))
        self.assertTrue(_standing(section, stance))
        self.assertEqual(gateway.sections, {(0, 4, 0): 1})
        self.assertEqual(set(gateway.reads), {(5, 64, 5), stance, (5, 66, 5)})
        gateway.unloaded.add((5, 66, 5))
        section, single = self.paths(gateway)
        self.assertFalse(_standing(single, stance))
        self.assertFalse(_standing(section, stance))

    def test_forced_failed_refresh_does_not_reuse_old_dry_section(self):
        stance = (5, 65, 5)
        gateway = _Gateway()
        gateway.blocks[(5, 64, 5)] = "stone"
        section, single = self.paths(gateway)
        floors = frozenset({"stone"})
        self.assertTrue(dry_footing(section, stance, floors, force=False))
        gateway.blocks[stance] = "water"
        gateway.section_errors[(0, 4, 0)] = ApiError("not_loaded", "section not loaded")
        self.assertFalse(dry_footing(single, stance, floors))
        self.assertFalse(dry_footing(section, stance, floors))
        self.assertEqual(gateway.sections, {(0, 4, 0): 2})
        self.assertEqual(gateway.reads[stance], 1)

    def test_occluded_roof_counts_as_geometry_without_reading_its_identity(self):
        stance = (5, 64, 5)
        roof = (5, 66, 5)
        gateway = _Gateway()
        gateway.blocks[roof] = "stone"
        gateway.section_names[roof] = "occluded"
        section, single = self.paths(gateway)
        self.assertTrue(_has_solid_mine_ceiling(single, stance))
        self.assertTrue(_has_solid_mine_ceiling(section, stance))
        self.assertFalse(gateway.reads)
