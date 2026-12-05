"""C-1504: cut MineDiamond read amplification — opaque section cells and radar cadence."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.skills.diamond_radar import OreRadar
from mcagent.skills.mining_terrain import MINING_PROBE_MAX_AGE_S, mining_blocks, section_mining_blocks
from mcagent.skills.world_memo import memo_for
from test_diamond_radar import _Gateway as _RadarGateway, _State, _status
from test_terrain_view import _Gateway


class MiningOccludedReadTests(unittest.TestCase):
    def mining_exec(self, gateway):
        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.status()
        return SimpleNamespace(client=client)

    def gateway(self, cells):
        gateway = _Gateway()
        gateway.blocks.update(dict.fromkeys(cells, "stone"))
        gateway.section_names.update(dict.fromkeys(cells[1:], "occluded"))
        return gateway

    def test_geometry_only_cells_use_the_section_marker_without_point_reads(self):
        cells = ((5, 65, 5), (6, 65, 5), (7, 65, 5))
        gateway = self.gateway(cells)
        ex = self.mining_exec(gateway)

        blocks = mining_blocks(ex, cells, need_props=False, opaque=cells)

        self.assertEqual({cell: block["name"] for cell, block in blocks.items()},
                         {cells[0]: "stone", cells[1]: "occluded", cells[2]: "occluded"})
        self.assertEqual(gateway.sections, Counter({(0, 4, 0): 1}))
        self.assertEqual(gateway.reads, Counter())

    def test_need_props_false_without_opaque_still_trusts_masked_geometry(self):
        cells = ((5, 65, 5), (6, 65, 5))
        gateway = self.gateway(cells)
        ex = self.mining_exec(gateway)

        blocks = mining_blocks(ex, cells, need_props=False)

        self.assertEqual(blocks[cells[1]], {"name": "occluded"})
        self.assertEqual(blocks[cells[0]]["name"], "stone")
        self.assertEqual(gateway.reads, Counter())

    def test_shared_snapshot_geometry_cells_skip_the_batch_fallback(self):
        cells = ((5, 65, 5), (6, 65, 5), (7, 65, 5))
        gateway = self.gateway(cells)
        ex = self.mining_exec(gateway)
        snapshot = section_mining_blocks(ex, cells, need_props=False, opaque=cells)
        reads = Counter(gateway.reads)

        blocks = mining_blocks(ex, cells, need_props=False, snapshot=snapshot)

        self.assertEqual(blocks[cells[2]], {"name": "occluded"})
        self.assertEqual(gateway.reads, reads)

    def test_property_probe_still_resolves_masked_identity(self):
        cells = ((5, 65, 5), (6, 65, 5), (7, 65, 5))
        gateway = self.gateway(cells)
        ex = self.mining_exec(gateway)

        blocks = mining_blocks(ex, cells)

        self.assertEqual({cell: block["name"] for cell, block in blocks.items()},
                         dict.fromkeys(cells, "stone"))
        self.assertEqual(gateway.reads, Counter({cells[1]: 1, cells[2]: 1}))

    def test_snapshot_window_propagates_the_probe_max_age_to_the_fallback(self):
        cells = ((5, 65, 5),)
        gateway = self.gateway(cells)
        ex = self.mining_exec(gateway)

        with patch.object(ex.client, "get_blocks_batch",
                          wraps=ex.client.get_blocks_batch) as batch:
            mining_blocks(ex, cells, snapshot={})

        batch.assert_called_once()
        self.assertEqual(batch.call_args.kwargs["max_age_s"], MINING_PROBE_MAX_AGE_S)


class RadarScanReductionTests(unittest.TestCase):
    def setUp(self):
        self.gateway = _RadarGateway()
        self.ex = SimpleNamespace(client=self.gateway)
        self.state = _State()
        self.memo = memo_for(self.state)
        self.radar = OreRadar()

    def test_shallow_scan_skips_companion_ores_and_repeats_within_20m(self):
        self.radar.scan(self.ex, self.state, _status(y=30))
        self.radar.scan(self.ex, self.state, _status(x=10, y=30))

        self.assertEqual(self.gateway.find_calls,
                         [(["diamond_ore", "deepslate_diamond_ore"], 128, 128)])

    def test_guided_target_without_a_candidate_never_scans_lava(self):
        self.assertIsNone(self.radar.guided_target(
            self.ex, self.state, _status(y=7), excluded=(), eligible=lambda _: True))
        self.assertFalse(self.gateway.find_calls)

    def test_lava_coverage_refreshes_on_the_32m_step_only(self):
        ore = (4, 7, 4)
        self.memo.record_exposed_ore("diamond_ore", "diamond_ore", ore, dist=5.6)
        select = lambda status: self.radar.guided_target(
            self.ex, self.state, status, excluded=(), eligible=lambda _: True)

        self.assertEqual(select(_status(y=7)), ore)
        self.assertEqual(self.gateway.find_calls, [(("lava",), 113, 500)])

        self.assertEqual(select(_status(y=7)), ore)
        self.assertEqual(select(_status(x=20, y=7)), ore)
        self.assertEqual(len(self.gateway.find_calls), 1)

        self.assertEqual(select(_status(x=33, y=7)), ore)
        self.assertEqual(len(self.gateway.find_calls), 2)
        self.assertEqual(self.gateway.find_calls[1], (("lava",), 113, 500))


if __name__ == "__main__":
    unittest.main()
