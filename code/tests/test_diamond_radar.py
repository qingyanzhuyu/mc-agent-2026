"""C-1259: official exposed-only observations and durable ore metadata."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills.diamond_radar import OreRadar
from mcagent.skills.world_memo import WorldResourceMemo, memo_for


class _State:
    pass


class _Gateway:
    def __init__(self):
        self.find_calls = []
        self.section_calls = []
        self.hits = []
        self.blocks = {}
        self.section_error = None

    def find_blocks(self, *, types, radius, limit):
        for name in types:
            if name.startswith("flowing_"):
                raise ApiError("bad_args", f"unknown block {name}")
        if not 1 <= limit <= 500:
            raise ApiError("bad_args", "limit must be between 1 and 500")
        self.find_calls.append((types, radius, limit))
        blocks = [{"name": name, "pos": list(cell)} for cell, name in self.hits
                  if name in types or name in ("occluded", "nether_gold_ore")]
        return {"total": len(blocks), "blocks": blocks[:limit]}

    def get_section(self, *, section):
        self.section_calls.append(section)
        if self.section_error:
            raise self.section_error
        origin = [axis * 16 for axis in section]
        palette, data = [], []
        for y in range(origin[1], origin[1] + 16):
            for z in range(origin[2], origin[2] + 16):
                for x in range(origin[0], origin[0] + 16):
                    name = self.blocks.get((x, y, z), "occluded")
                    if name not in palette:
                        palette.append(name)
                    idx = palette.index(name)
                    if data and data[-1][0] == idx:
                        data[-1][1] += 1
                    else:
                        data.append([idx, 1])
        return {"origin": origin, "order": "yzx", "encoding": "rle", "palette": palette, "data": data}


def _status(x=0.5, y=7, z=0.5, **fields):
    return {"pos": (x, y, z), "dimension": "overworld", "on_ground": True} | fields


class DiamondRadarTests(unittest.TestCase):
    def setUp(self):
        self.gateway = _Gateway()
        self.ex = SimpleNamespace(client=self.gateway)
        self.state = _State()
        self.memo = memo_for(self.state)
        self.radar = OreRadar()

    def scan(self, status):
        self.radar.scan(self.ex, self.state, status)

    def test_switches_on_only_at_mine_stances_and_throttles_by_depth_and_displacement(self):
        self.scan(_status(y=40.1))
        self.scan(_status(y=16, on_ground=False))
        self.radar.scan_wall(self.ex, self.state, _status(y=41), (3, 12, 4))
        self.assertFalse(self.gateway.find_calls)
        self.assertFalse(self.gateway.section_calls)
        for status, calls in (
            (_status(y=40), 1),            # 首次矿层站位：浅层下阶只扫钻石
            (_status(y=39), 1),
            (_status(y=19), 1),
            (_status(y=16), 3),            # 首入钻石层立即补扫伴生矿
            (_status(x=12.4, y=16), 3),
            (_status(x=24.5, y=16), 5),    # 位移满 24 m 才再次扫描
        ):
            self.scan(status)
            self.assertEqual(len(self.gateway.find_calls), calls)
        diamond, other = self.gateway.find_calls[0], self.gateway.find_calls[2]
        self.assertEqual(diamond, (["diamond_ore", "deepslate_diamond_ore"], 128, 128))
        self.assertEqual(other[1], 128)
        self.assertTrue({"iron_ore", "gold_ore", "redstone_ore", "lapis_ore"} <= set(other[0]))
        self.assertNotIn("nether_gold_ore", other[0])
        self.assertEqual(self.gateway.find_calls[3:5], [diamond, other])

    def test_genuine_find_hits_and_tri_state_neighbor_evidence(self):
        exposed, glass, remote = (4, 7, 4), (8, 7, 4), (49, 7, 4)
        self.gateway.hits = [
            (exposed, "deepslate_diamond_ore"), (glass, "gold_ore"), (remote, "iron_ore"),
            ((3, 7, 2), "redstone_ore"), ((2, 7, 3), "lapis_ore"),
            ((4, 7, 7), "occluded"), ((5, 7, 7), "nether_gold_ore"),
        ]
        self.gateway.blocks = {(5, 7, 4): "cave_air", (9, 7, 4): "glass"}
        self.scan(_status())
        self.assertEqual(self.gateway.section_calls, [(0, 0, 0)])
        self.assertEqual(len(self.memo), 5)
        for category, pos, adjacent in (
            ("diamond_ore", exposed, True), ("gold_ore", glass, False), ("iron_ore", remote, None),
        ):
            entry, = self.memo.query(category)
            self.assertEqual(entry.pos, pos)
            self.assertIs(entry.cave_adjacent, adjacent)
            self.assertIsNotNone(entry.ore_confirmed_at)
        self.memo.record_seen("lava", "lava", (24, 7, 4))
        self.memo.record_landmark("ravine", (40, 7, 4))
        self.memo.record_landmark("ravine", (40, 45, 4))
        self.assertEqual(self.radar.cave_anchors(self.state, _status()),
                         ((5, 7, 4), (24, 7, 4), (40, 7, 4)))

    def test_guidance_ranks_confirmed_dry_clusters_by_horizontal_distance_plus_drop(self):
        same_level, cross_level = (38, 7, 0), (28, -16, 0)
        wet, too_far = (-25, 7, 0), (0, 7, 65)
        self.gateway.hits = [(c, "diamond_ore") for c in (wet, cross_level, same_level, too_far)]
        self.gateway.hits.append(((-25, 7, 12), "lava"))
        self.memo.record_seen("diamond_ore", "diamond_ore", (8, 7, 0))
        status = _status()
        self.scan(status)

        def select(*excluded):
            return self.radar.guided_target(self.ex, self.state, status, excluded=excluded, eligible=lambda _: True)

        self.assertEqual(select(), same_level)  # 38 steps beats 28 horizontal + 23 down.
        self.assertEqual(select(same_level), cross_level)
        self.assertIsNone(select(same_level, cross_level))

    def test_guidance_keeps_near_dry_ore_and_rejects_ore_beyond_truncated_lava_coverage(self):
        # The bridge sends the nearest 500 hits and reports the full count.
        self.gateway.hits = [((x, y, z), "lava") for x in range(-35, -30)
                             for y in range(35, 45) for z in range(-5, 5)]
        self.gateway.hits.append(((0, 40, 50), "lava"))
        status = _status(y=40)
        near, far = (6, 40, 0), (0, 40, 60)
        for ore in (near, far):
            self.memo.record_exposed_ore("diamond_ore", "diamond_ore", ore, dist=ore[0] or ore[2])

        self.assertEqual(self.radar.guided_target(self.ex, self.state, status, excluded=(),
                                                 eligible=lambda _: True), near)
        self.assertIsNone(self.radar.guided_target(self.ex, self.state, status, excluded=(near,),
                                                  eligible=lambda _: True))

    def test_relevant_hit_can_use_an_observed_neighbor_across_a_section_edge(self):
        ore, opening = (15, 7, 4), (16, 7, 4)
        self.gateway.hits = [(ore, "diamond_ore")]
        self.gateway.blocks = {ore: "diamond_ore", opening: "water"}
        self.scan(_status())
        self.assertEqual(self.gateway.section_calls, [(0, 0, 0), (1, 0, 0)])
        entry, = self.memo.query("diamond_ore")
        self.assertIs(entry.cave_adjacent, True)

    def test_scan_wall_reads_anchor_section_and_ignores_masked_cells(self):
        anchor, ore = (-17, -53, 19), (-18, -53, 19)
        self.gateway.blocks = {anchor: "cave_air", ore: "deepslate_diamond_ore"}
        self.radar.scan_wall(self.ex, self.state, _status(y=-53), anchor)
        self.assertEqual(self.gateway.section_calls, [(-2, -4, 1)])
        self.assertFalse(self.gateway.find_calls)
        self.assertEqual(len(self.memo), 1)
        entry, = self.memo.query("diamond_ore")
        self.assertEqual(entry.pos, ore)
        self.assertIs(entry.cave_adjacent, True)

    def test_unsupported_section_noops_without_disabling_find_or_swallowing_session_errors(self):
        self.gateway.section_error = ApiError("unsupported_api")
        self.gateway.hits = [((3, 7, 4), "diamond_ore")]
        self.radar.scan_wall(self.ex, self.state, _status(), (3, 7, 4))
        self.scan(_status())
        self.assertEqual(len(self.gateway.section_calls), 1)
        entry, = self.memo.query("diamond_ore")
        self.assertIsNone(entry.cave_adjacent)
        self.gateway.section_error = ApiError("not_connected")
        with self.assertRaisesRegex(ApiError, "not_connected"):
            OreRadar().scan_wall(self.ex, self.state, _status(), (3, 7, 4))

    def test_reconfirmation_preserves_route_cooldown_and_roundtrips_checkpoint(self):
        now = 5.0
        memo = WorldResourceMemo(clock=lambda: now)
        cell, other = (4, -45, 5), (5, -45, 5)
        with patch("mcagent.skills.world_memo.time.time", return_value=1000.0):
            memo.record_exposed_ore("diamond_ore", "deepslate_diamond_ore", cell, cave_adjacent=True)
            memo.record_exposed_ore("gold_ore", "deepslate_gold_ore", other, cave_adjacent=False)
        blocked = memo.mark_unreachable(cell, category="diamond_ore", reason="stalled")
        now = 15.0
        with patch("mcagent.skills.world_memo.time.time", return_value=1010.0):
            memo.record_exposed_ore("diamond_ore", "deepslate_diamond_ore", cell, dist=9)
        memo.record_seen("diamond_ore", "deepslate_diamond_ore", cell)
        entry, = memo.query("diamond_ore", include_unreachable=True)
        self.assertEqual((entry.status, entry.updated_at, entry.stall_cooldown_s, entry.attempts),
                         ("unreachable", blocked.updated_at, blocked.stall_cooldown_s, 1))
        self.assertEqual(entry.ore_confirmed_at, 1010.0)
        self.assertIs(entry.cave_adjacent, True)
        self.assertFalse(memo.query("diamond_ore"))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "memo.json"
            memo.save_checkpoint(path)
            loaded = WorldResourceMemo(clock=lambda: now)
            self.assertTrue(loaded.load_checkpoint(path))
        restored, = loaded.query("diamond_ore", include_unreachable=True)
        self.assertEqual((restored.ore_confirmed_at, restored.cave_adjacent, restored.updated_at),
                         (1010.0, True, blocked.updated_at))
        restored_other, = loaded.query("gold_ore")
        self.assertIs(restored_other.cave_adjacent, False)
        self.assertFalse(loaded.query("diamond_ore"))
