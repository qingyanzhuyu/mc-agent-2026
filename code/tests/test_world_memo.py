"""通用共享世界资源台账离线单测（verified: offline）。"""
from __future__ import annotations

import gc
import json
import re
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

from mcagent.runtime import State
from mcagent.skills import REGISTRY, Skill, load_all, world_memo
from mcagent.skills.t2_overworld import SummonIronGolem
from mcagent.skills.world_memo import (
    ALL_LOG_BLOCKS,
    BED_BLOCKS,
    CATEGORY_BLOCKS,
    STRUCTURE_FINGERPRINTS,
    VALID_STATUSES,
    WorldResourceMemo,
    classify_block,
    format_memo_summary,
    harvest_passive_landmarks,
    memo_for,
    nearest_water_source,
    reset_all_world_memos,
    structure_tags_for,
)


class RadarDirectionTests(unittest.TestCase):
    def test_ignores_non_radar_and_other_dimensions_then_expires_visited_hints(self):
        memo = WorldResourceMemo()
        origin = (0.5, 64, 0.5)
        memo.record_landmark("village", (12, 64, 0))  # Not a radar observation.
        memo.record_landmark("village", (40, 64, 0), dimension="the_nether", meta={"radar": True})
        memo.record_landmark("badlands", (80, 64, 0), meta={"radar": True})
        memo.record_landmark("bee_nest", (0, 64, -100), meta={"radar": True})

        target = memo.query_unvisited_radar_direction(origin, dimension="overworld")
        self.assertEqual((target.kind, target.pos), ("badlands", (80, 64, 0)))
        self.assertEqual(target.direction, (1, 0))
        memo.record_biome("wooded_badlands", pos=(40, 64, 10))
        target = memo.query_unvisited_radar_direction(origin, dimension="overworld")
        self.assertEqual(target.kind, "bee_nest")
        self.assertEqual(target.direction, (0, -1))
        memo.mark_grid_visited((0, 64, -101))
        self.assertIsNone(memo.query_unvisited_radar_direction(origin, dimension="overworld"))

    def test_portal_frame_from_radar_is_also_a_navigation_hint(self):
        memo = WorldResourceMemo()
        frame = (40, 20, 0)
        memo.ingest_find_blocks({"blocks": [{"name": "end_portal_frame", "pos": frame}]},
                                radar_tags={"end_portal_frame": ("stronghold",)})
        target = memo.query_unvisited_radar_direction((0.5, 20, 0.5))
        self.assertEqual((target.kind, target.pos), ("stronghold", frame))
        self.assertEqual(memo.landmarks("end_portal_frame"), [frame])


class WorldMemoModuleContractTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def test_exported_without_register_side_effects(self):
        before = dict(REGISTRY)
        loaded = load_all()
        self.assertIn("world_memo", loaded)
        self.assertEqual(dict(REGISTRY), before)
        skill_subclasses = [
            obj for obj in vars(world_memo).values()
            if isinstance(obj, type) and issubclass(obj, Skill) and obj is not Skill
        ]
        self.assertEqual(skill_subclasses, [])

    def test_classification_and_structure_fingerprints(self):
        self.assertEqual(len(ALL_LOG_BLOCKS), 9)
        self.assertEqual(len(BED_BLOCKS), 16)
        self.assertEqual(VALID_STATUSES, ("untested", "reachable", "unreachable", "protected", "depleted"))

        expected = {
            "minecraft:spruce_log": "wood",
            "pale_oak_log": "wood",
            "water": "water",
            "lava": "lava",
            "lava_cauldron": "lava",
            "iron_ore": "iron_ore",
            "deepslate_iron_ore": "iron_ore",
            "raw_iron_block": "iron_ore",
            "coal_ore": "coal_ore",
            "diamond_ore": "diamond_ore",
            "obsidian": "obsidian",
            "crying_obsidian": "obsidian",
            "crafting_table": "station",
            "enchanting_table": "station",
            "damaged_anvil": "station",
            "smithing_table": "station",
            "jukebox": "station",
            "note_block": "station",
            "crafter": "station",
            "beacon": "station",
            "red_bed": "station",
            "minecraft:light_blue_bed": "station",
            "stone": None,
            "air": None,
            "": None,
        }
        for block_name, cat in expected.items():
            with self.subTest(block_name=block_name):
                self.assertEqual(classify_block(block_name), cat)
        for bed in BED_BLOCKS:
            self.assertEqual(classify_block(bed), "station")
            self.assertIn(bed, CATEGORY_BLOCKS["station"])

        tags = structure_tags_for([
            "minecraft:hay_block", "bell", "end_portal_frame", "crying_obsidian",
            "bee_nest", "trial_spawner", "sculk_catalyst", "suspicious_sand", "powder_snow",
            "nether_bricks", "nether_wart", "gilded_blackstone", "purpur_block",
            "moss_block", "amethyst_block", "creaking_heart", "white_banner", "dried_ghast",
            "allium", "lily_pad", "mangrove_roots", "packed_ice", "vault",
        ])
        self.assertEqual(set(tags), set(STRUCTURE_FINGERPRINTS))
        self.assertEqual(len(STRUCTURE_FINGERPRINTS), 20)
        self.assertEqual(tags["village"], ["hay_block", "bell"])
        self.assertEqual(tags["ruined_portal"], ["crying_obsidian"])
        self.assertEqual(tags["nether_fortress"], ["nether_bricks", "nether_wart"])
        self.assertEqual(tags["bastion_remnant"], ["gilded_blackstone"])
        self.assertNotIn("meadow", tags)
        self.assertEqual(tags["swamp"], ["lily_pad"])
        self.assertEqual(tags["mangrove_swamp"], ["mangrove_roots"])
        self.assertEqual(tags["cold_biome"], ["packed_ice"])
        self.assertEqual(tags["trial_vault_ominous"], ["vault", "trial_spawner"])

    def test_common_blocks_are_not_structure_evidence(self):
        self.assertEqual(structure_tags_for([
            "minecraft:clay", "dark_oak_log", "end_stone", "bone_block", "magma_block",
            "stone_bricks", "mossy_stone_bricks", "cracked_stone_bricks", "emerald_ore", "obsidian",
            "infested_stone_bricks", "iron_bars", "oak_door",
        ]), {})
        self.assertEqual(structure_tags_for(["white_wall_banner"]), {"pillager_outpost": ["white_wall_banner"]})
        workstations = ["blast_furnace", "smoker", "smithing_table", "grindstone"]
        self.assertEqual(structure_tags_for(workstations), {"village": workstations})

    def test_waxed_oxidized_copper_bulb_is_trial_chamber_evidence(self):
        bulb = "waxed_oxidized_copper_bulb"
        self.assertEqual(structure_tags_for([f"minecraft:{bulb}"], dimension="overworld"), {"trial_chambers": [bulb]})
        self.assertEqual(structure_tags_for([bulb], dimension="the_nether"), {})
        memo = WorldResourceMemo()
        memo.ingest_find_blocks({"blocks": [{"name": f"minecraft:{bulb}", "pos": [20, -30, 20]}]})
        self.assertEqual(memo.landmarks("trial_chambers"), [(20, -30, 20)])

    def test_dimensions_filter_both_matching_and_ingestion(self):
        blocks = ["bell", "dried_ghast", "nether_bricks", "purpur_block", "gold_block"]
        for dimension, expected in (
            ("overworld", {"village", "ruined_portal"}),
            ("minecraft:the_nether", {"dried_ghast", "nether_fortress", "ruined_portal"}),
            ("the_end", {"end_city"}),
        ):
            with self.subTest(dimension=dimension):
                self.assertEqual(set(structure_tags_for(blocks, dimension=dimension)), expected)
                memo = WorldResourceMemo()
                memo.ingest_find_blocks({"blocks": [
                    {"name": block, "pos": [i, 64, 0]} for i, block in enumerate(blocks)
                ]}, dimension=dimension)
                self.assertEqual({e.tag for e in memo.query("structure", dimension=dimension)}, expected)

    def test_passive_block_observations_do_not_mark_natural_obsidian_as_a_ruin(self):
        state = State()
        harvest_passive_landmarks(state, snapshot={"dimension": "overworld"}, blocks=[
            {"name": "obsidian", "pos": [0, 64, 0]},
            {"name": "crying_obsidian", "pos": [64, 64, 0]},
        ])
        self.assertEqual(
            [(entry.block, entry.pos) for entry in memo_for(state).query("obsidian")],
            [("crying_obsidian", (64, 64, 0))],
        )
        self.assertEqual(memo_for(state).landmarks("ruined_portal"), [(64, 64, 0)])
        harvest_passive_landmarks(state, snapshot={"dimension": "the_end"}, blocks=[
            {"name": "crying_obsidian", "pos": [0, 64, 0]},
        ])
        self.assertFalse(memo_for(state).has_landmark("ruined_portal", dimension="the_end"))
        self.assertEqual(
            [(entry.block, entry.pos) for entry in memo_for(state).query("obsidian", dimension="the_end")],
            [("crying_obsidian", (0, 64, 0))],
        )

    def test_passive_water_clusters_require_static_water_and_preserve_scan_dimension(self):
        state = State()
        rows = [
            {"name": "water", "pos": (12, 63, 0), "properties": {"level": 0}},
            {"name": "water", "pos": (13, 63, 0), "properties": {"level": "0"}},
            {"name": "water", "pos": (19, 35, 0), "properties": {"level": 0}},
            {"name": "water", "pos": (24, 63, 0), "properties": {"level": 2}},
            {"name": "water", "pos": (36, 63, 0)},
            {"name": "water_cauldron", "pos": (48, 64, 0), "properties": {"level": "3"}},
            {"name": "water_cauldron", "pos": (60, 64, 0), "properties": {"level": 1}},
        ]
        harvest_passive_landmarks(state, snapshot={"dimension": "overworld"}, blocks=rows)
        harvest_passive_landmarks(state, snapshot={"dimension": "the_nether"}, blocks=rows)
        memo = memo_for(state)
        self.assertEqual({(e.pos, e.tag, e.water_access) for e in memo.query("water")},
                         {((12, 63, 0), "lake", None), ((19, 35, 0), "groundwater", None)})
        self.assertEqual(memo.landmarks("water_source"), [(48, 64, 0)])  # Legacy cauldron hints only.
        self.assertEqual(memo.landmarks("water_source", dimension="the_nether"), [])
        self.assertEqual({e.pos for e in memo.query("water", dimension="the_nether")},
                         {(12, 63, 0), (19, 35, 0)})

    def test_passive_block_hits_supply_golem_targets_and_enchanting_materials(self):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "dimension": "overworld", "ready": True})
        memo = memo_for(state)
        blocks = [
            {"name": "pumpkin", "pos": [10, 64, 10]},
            {"name": "minecraft:carved_pumpkin", "pos": [11, 64, 10]},
            {"name": "bookshelf", "pos": [12, 65, 10]},
            {"name": "sugar_cane", "pos": [14, 63, 10]},
            {"name": "crafting_table", "pos": [16, 64, 10]},
        ]
        harvest_passive_landmarks(state, blocks=blocks)
        memo.mark_reachable([10, 64, 10], category="pumpkin")
        harvest_passive_landmarks(state, blocks=blocks)

        self.assertEqual(
            [(entry.block, entry.pos, entry.status) for entry in SummonIronGolem._pumpkin_targets(state, memo)],
            [("pumpkin", (10, 64, 10), "reachable"), ("carved_pumpkin", (11, 64, 10), "untested")],
        )
        self.assertEqual([entry.pos for entry in memo.query("bookshelf")], [(12, 65, 10)])
        self.assertEqual([entry.pos for entry in memo.query("sugar_cane")], [(14, 63, 10)])
        self.assertEqual(memo.stations("crafting_table"), [(16, 64, 10)])

    def test_passive_station_hits_preserve_camp_and_use_scan_dimension(self):
        state = State()
        memo = memo_for(state)
        table, furnace = (1, 64, 0), (2, 64, 0)
        camp = memo.set_camp((0, 64, 0), crafting_table=table, furnace=furnace)
        harvest_passive_landmarks(state, blocks=[
            {"name": "crafting_table", "pos": [1, 64, 1]},  # Native 1.5-block dedup.
            {"name": "furnace", "pos": furnace},
            {"name": "crafting_table", "pos": [16, 64, 0]},
            {"name": "bookshelf", "pos": None},
            {"name": "furnace", "pos": [2, 64]},
            {"name": "furnace", "pos": [17, 64, 0]},
            {"name": "enchanting_table", "pos": [4, 64, 0]},
        ])

        self.assertEqual(memo.get_camp(), camp)
        for kind, camp_pos, field_pos in (
            ("crafting_table", table, (16, 64, 0)),
            ("furnace", furnace, (17, 64, 0)),
        ):
            self.assertEqual(memo.stations(kind), [camp_pos, field_pos])
            self.assertEqual(memo.get_station_meta(kind, camp_pos)["scope"], "camp")
            self.assertEqual(memo.get_station_meta(kind, field_pos)["scope"], "field")
        self.assertEqual(memo.get_station_meta("enchanting_table", (4, 64, 0))["scope"], "camp")
        self.assertEqual(memo.query("bookshelf"), [])

        harvest_passive_landmarks(state, snapshot={"dimension": "minecraft:the_nether"}, blocks=[
            {"name": "blast_furnace", "pos": [1, 64, 0]},
            {"name": "brewing_stand", "pos": [2, 64, 0]},
            {"name": "bookshelf", "pos": [3, 64, 0]},
        ])
        self.assertEqual(memo.stations("blast_furnace", dimension="the_nether"), [(1, 64, 0)])
        self.assertEqual(memo.stations("brewing_stand", dimension="the_nether"), [(2, 64, 0)])
        self.assertEqual([entry.pos for entry in memo.query("bookshelf", dimension="the_nether")], [(3, 64, 0)])
        self.assertEqual(memo.stations("blast_furnace"), [])

    def test_anvil_family_matches_chipped_and_damaged(self):
        for variant in ("chipped_anvil", "damaged_anvil"):
            with self.subTest(variant=variant):
                memo = WorldResourceMemo()
                memo.record_station(variant, [1, 64, 2])
                self.assertTrue(memo.has_station("anvil"))
                self.assertEqual(memo.stations("anvil"), [(1, 64, 2)])


class WorldMemoIngestAndQueryTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)
        self.now = [100.0]
        self.memo = WorldResourceMemo(clock=lambda: self.now[0])

    def test_water_caps_each_chunk_layer_and_persists_access_and_route_retirement(self):
        surface, deep = (1, 63, 1), (1, 35, 1)
        cells = [surface, (2, 63, 1), deep, (1, 27, 1), (1, 19, 1), (1, 11, 1)]
        rows = [{"name": "water", "pos": cell, "properties": {"level": 0}} for cell in cells]
        rows += [{"name": "water", "pos": (1, 35, 12), "properties": {"level": 2}},
                 {"name": "water", "pos": (1, 35, 20)}]
        memo = self.memo
        memo.ingest_find_blocks({"blocks": rows}, radar_tags={"water": ()})
        memo.confirm_water_source(surface, access="surface")
        memo.confirm_water_source(deep, access="mine")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memo.json"
            memo.save_checkpoint(path)
            memo = WorldResourceMemo(clock=lambda: self.now[0])
            self.assertTrue(memo.load_checkpoint(path))

        entries = {entry.pos: entry for entry in memo.query("water")}
        self.assertEqual(set(entries), {surface, deep, (1, 27, 1)})
        self.assertEqual((entries[deep].water_access, entries[deep].tag), ("mine", "groundwater"))
        self.assertGreater(entries[deep].water_confirmed_at, 0)
        self.assertIsNone(nearest_water_source(memo, deep, "the_nether", 35))
        self.assertEqual(nearest_water_source(memo, (0, 35, 0), "overworld", 35).pos, deep)
        self.assertEqual(nearest_water_source(memo, (0, 25, 0), "overworld", 25).pos, (1, 27, 1))
        self.assertEqual(nearest_water_source(memo, (0, 18, 0), "overworld", 18).pos, surface)

        for _ in range(3):
            memo.fail_water_source(deep)
            memo.ingest_find_blocks({"blocks": rows})
            self.assertEqual(nearest_water_source(memo, (0, 35, 0), "overworld", 35).pos, surface)
            self.now[0] += 1000
        self.assertTrue(memo.water_source_blocked((2, 35, 1), dimension="overworld"))
        self.assertNotIn(deep, {e.pos for e in memo.query("water")})

    def test_water_route_retirement_is_finite_and_revives_after_reload(self):
        cell = (4, 63, 4)
        memo = self.memo
        memo.ingest_find_blocks(
            {"blocks": [{"name": "water", "pos": cell, "properties": {"level": 0}}]},
            radar_tags={"water": ()},
        )
        for _ in range(3):
            memo.fail_water_source(cell)
            self.now[0] += 1000
        self.now[0] -= 1000  # Leave the last miss's 900 s cooldown running.
        entry = next(e for e in memo._water_entries("overworld") if e.pos == cell)
        self.assertEqual(entry.status, "unreachable")
        self.assertTrue(memo.water_source_blocked(cell, dimension="overworld"))
        self.assertNotIn(cell, {e.pos for e in memo.query("water")})

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memo.json"
            memo.save_checkpoint(path)
            restored = WorldResourceMemo(clock=lambda: self.now[0])
            self.assertTrue(restored.load_checkpoint(path))
        # The session blacklist is not persisted; only the finite cooldown survives.
        self.assertTrue(restored.water_source_blocked(cell, dimension="overworld"))
        self.now[0] += 901
        self.assertFalse(restored.water_source_blocked(cell, dimension="overworld"))
        self.assertIn(cell, {e.pos for e in restored.query("water")})

    def test_legacy_depleted_water_checkpoint_becomes_retryable(self):
        cell = (6, 63, 6)
        self.memo.ingest_find_blocks(
            {"blocks": [{"name": "water", "pos": cell, "properties": {"level": 0}}]},
            radar_tags={"water": ()},
        )
        entry = next(e for e in self.memo._water_entries("overworld") if e.pos == cell)
        entry.status, entry.error_code, entry.attempts = "depleted", "water_route_blocked", 3
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memo.json"
            self.memo.save_checkpoint(path)
            self.now[0] += 5000
            restored = WorldResourceMemo(clock=lambda: self.now[0])
            self.assertTrue(restored.load_checkpoint(path))
        entry = next(e for e in restored._water_entries("overworld") if e.pos == cell)
        self.assertEqual(entry.status, "unreachable")
        self.assertFalse(restored.water_source_blocked(cell, dimension="overworld"))
        self.assertIn(cell, {e.pos for e in restored.query("water")})

    def test_water_classifies_observed_geometry_without_claiming_access(self):
        cells = [(x, 63, z) for x in range(5) for z in range(5)]
        cells += [(x, 63, 0) for x in range(16, 21)]
        cells += [(x, 30, z) for x in (0, 1) for z in (0, 1)]
        self.memo.record_water_scan(((p, {"level": 0}, None) for p in cells), dimension="overworld")
        self.assertEqual({(e.tag, e.water_access) for e in self.memo.query("water")},
                         {("sea", None), ("river", None), ("aquifer", None)})

    def test_ingest_detail_and_summary_modes(self):
        detail_resp = {
            "total": 6,
            "blocks": [
                {"name": "minecraft:spruce_log", "pos": [35.2, 65.0, 0.8], "dist": 35.0},
                {"name": "lava", "pos": [52, 62, 0], "dist": 52.0},
                {"name": "water", "pos": [12, 63, 4], "dist": 12.6, "properties": {"level": "0"}},
                {"name": "iron_ore", "pos": [8, 50, -3], "dist": 16.2},
                {"name": "crafting_table", "pos": [4, 64, 2], "dist": 4.5},
                {"name": "stone", "pos": [1, 63, 0], "dist": 1.0},
            ],
        }
        n1 = self.memo.ingest_find_blocks(detail_resp, origin=[0.5, 64.0, 0.5])
        self.assertEqual(n1, 5)  # stone 被过滤

        self.assertEqual(self.memo.query("wood")[0].pos, (35, 65, 0))
        self.assertEqual(self.memo.query("wood")[0].block, "spruce_log")
        self.assertEqual(self.memo.query("lava")[0].block, "lava")
        self.assertEqual(self.memo.query("water")[0].block, "water")
        self.assertEqual(self.memo.query("iron_ore")[0].block, "iron_ore")
        self.assertEqual(self.memo.query("station")[0].block, "crafting_table")

        summary_resp = {
            "radius": 48,
            "scanned": 512,
            "blocks": {
                "obsidian": {"count": 4, "nearest": [-20, 60, 15], "dist": 25.0},
                "crying_obsidian": {"count": 1, "nearest": [-18, 61, 15], "dist": 23.4},
                "hay_block": {"count": 3, "nearest": [40, 64, -10], "dist": 41.2},
                "cyan_bed": {"count": 1, "nearest": [42, 65, -11], "dist": 43.0},
                "dirt": {"count": 200, "nearest": [1, 63, 1], "dist": 1.4},
            },
        }
        n2 = self.memo.ingest_find_blocks(summary_resp)
        self.assertEqual(n2, 4)  # dirt 被过滤

        obs = self.memo.query("obsidian")
        self.assertEqual([e.block for e in obs], ["crying_obsidian", "obsidian"])
        structs = self.memo.query("structure")
        self.assertEqual({(e.tag, e.block) for e in structs}, {
            ("ruined_portal", "crying_obsidian"),
            ("village", "hay_block"),
        })
        stations = self.memo.query("station")
        self.assertEqual({e.block for e in stations}, {"crafting_table", "cyan_bed"})

    def test_ingest_only_full_hives_when_honey_level_is_known(self):
        for name in ("minecraft:bee_nest", "beehive"):
            for level in ("0", "1", "2", "3", "4", "5", 5):
                with self.subTest(name=name, level=level):
                    memo = WorldResourceMemo(clock=lambda: self.now[0])
                    memo.ingest_find_blocks({"blocks": [
                        {"name": name, "pos": [5, 65, 6], "properties": {"honey_level": level}},
                    ]})
                    self.assertEqual(memo.has_landmark("bee_nest"), str(level) == "5")

    def test_ingest_hives_without_honey_level_remain_landmarks(self):
        self.memo.ingest_find_blocks({"blocks": [
            {"name": "bee_nest", "pos": [0, 65, 0]},
            {"name": "beehive", "pos": [9, 65, 0], "properties": {"facing": "north"}},
        ]})
        self.memo.ingest_find_blocks({"blocks": {"bee_nest": {"nearest": [18, 65, 0]}}})
        self.assertEqual(self.memo.landmarks("bee_nest"), [(0, 65, 0), (9, 65, 0), (18, 65, 0)])

    def test_dist_zero_and_missing_dist_fallback_to_origin(self):
        resp = {
            "blocks": [
                {"name": "oak_log", "pos": [0, 64, 0], "dist": 0},
                {"name": "birch_log", "pos": [10, 64, 0]},
            ],
        }
        self.assertEqual(self.memo.ingest_find_blocks(resp, origin=[0.5, 64.0, 0.5]), 2)
        woods = self.memo.query("wood")
        self.assertEqual(woods[0].block, "oak_log")
        self.assertEqual(woods[0].last_dist, 0.0)
        self.assertIsNotNone(woods[1].last_dist)
        self.assertGreater(woods[1].last_dist, 9.0)

    def test_status_stickiness_cooldown_and_depletion(self):
        pos_log = [15, 65, -4]
        pos_lava = [30, 63, 8]
        pos_iron = [6, 52, 6]
        pos_prot = [2, 64, 2]

        self.memo.ingest_find_blocks({
            "blocks": [
                {"name": "spruce_log", "pos": pos_log, "dist": 16.0},
                {"name": "lava", "pos": pos_lava, "dist": 31.0},
                {"name": "iron_ore", "pos": pos_iron, "dist": 14.0},
                {"name": "oak_log", "pos": pos_prot, "dist": 3.0},
            ],
        })

        # 1) protected 不被后续 find_blocks 洗白，也不被 mark_unreachable 降级
        self.memo.mark_protected(pos_prot)
        self.memo.mark_unreachable(pos_prot, error_code="path_not_found")
        self.memo.ingest_find_blocks({"blocks": [{"name": "oak_log", "pos": pos_prot, "dist": 2.0}]})
        self.assertTrue(self.memo.is_blocked(pos_prot))
        self.assertNotIn((2, 64, 2), [e.pos for e in self.memo.query("wood")])

        # 2) unreachable 在 120s 冷却期内不被普通 find_blocks 洗白，也不重置冷却计时
        self.now[0] = 110.0
        self.memo.mark_unreachable(pos_log, error_code="path_not_found")
        self.assertTrue(self.memo.is_blocked(pos_log))
        self.assertNotIn((15, 65, -4), [e.pos for e in self.memo.query("wood")])
        self.assertIn((15, 65, -4), [e.pos for e in self.memo.query("wood", include_unreachable=True)])

        self.now[0] = 160.0  # 距失败仅 50s (< 120s)
        self.memo.ingest_find_blocks({"blocks": [{"name": "spruce_log", "pos": pos_log, "dist": 12.0}]})
        self.assertTrue(self.memo.is_blocked(pos_log))
        entry_cooling = self.memo.query("wood", include_unreachable=True)[0]
        self.assertEqual(entry_cooling.status, "unreachable")
        self.assertEqual(entry_cooling.error_code, "path_not_found")
        self.assertEqual(entry_cooling.last_dist, 12.0)

        # 距最初失败 110.0 已满 120.5s：允许重探，重扫可洗回 untested
        self.now[0] = 230.5
        self.assertFalse(self.memo.is_blocked(pos_log))
        self.assertIn((15, 65, -4), [e.pos for e in self.memo.query("wood")])
        self.memo.ingest_find_blocks({"blocks": [{"name": "spruce_log", "pos": pos_log, "dist": 11.5}]})
        refreshed = [e for e in self.memo.query("wood") if e.pos == (15, 65, -4)][0]
        self.assertEqual(refreshed.status, "untested")
        self.assertEqual(refreshed.error_code, "")

        # 3) reachable 不被 untested 降级
        self.memo.mark_reachable(pos_lava)
        self.memo.ingest_find_blocks({"blocks": [{"name": "lava", "pos": pos_lava, "dist": 29.0}]})
        lava_entry = self.memo.query("lava")[0]
        self.assertEqual(lava_entry.status, "reachable")
        self.assertEqual(lava_entry.last_dist, 29.0)

        # 4) depleted 永久剔除且不被重扫复活
        self.memo.mark_depleted(pos_iron)
        self.assertTrue(self.memo.is_blocked(pos_iron))
        self.assertEqual(self.memo.query("iron_ore"), [])
        self.memo.ingest_find_blocks({"blocks": [{"name": "iron_ore", "pos": pos_iron, "dist": 10.0}]})
        self.assertTrue(self.memo.is_blocked(pos_iron))
        self.assertEqual(self.memo.query("iron_ore"), [])

    def test_untyped_mark_protected_before_scan_survives_find_blocks(self):
        self.memo.mark_protected([9, 64, 9])
        self.assertTrue(self.memo.is_blocked([9, 64, 9]))
        self.memo.ingest_find_blocks({"blocks": [{"name": "crying_obsidian", "pos": [9, 64, 9], "dist": 9.0}]})
        self.assertTrue(self.memo.is_blocked([9, 64, 9], category="obsidian"))
        self.assertTrue(self.memo.is_blocked([9, 64, 9], category="structure"))
        self.assertEqual(self.memo.query("obsidian"), [])
        self.assertEqual(self.memo.query("structure"), [])

    def test_cross_dimension_isolation_and_origin_sorting(self):
        self.memo.record_seen("lava", "lava", [10, 64, 10], dimension="overworld", dist=10.0)
        self.memo.record_seen("lava", "lava", [10, 64, 10], dimension="the_nether", dist=5.0)
        self.memo.mark_depleted([10, 64, 10], dimension="overworld")

        self.assertTrue(self.memo.is_blocked([10, 64, 10], dimension="overworld"))
        self.assertFalse(self.memo.is_blocked([10, 64, 10], dimension="the_nether"))
        self.assertEqual(self.memo.query("lava", dimension="overworld"), [])
        nether = self.memo.query("lava", dimension="the_nether")
        self.assertEqual(len(nether), 1)
        self.assertEqual(nether[0].dimension, "the_nether")

        self.memo.record_seen("wood", "oak_log", [20, 64, 0], dist=5.0)
        self.memo.record_seen("wood", "spruce_log", [2, 64, 0], dist=20.0)
        self.assertEqual(self.memo.query("wood")[0].block, "oak_log")
        self.assertEqual(self.memo.query("wood", origin=[1.5, 64.0, 0.5])[0].block, "spruce_log")

    def test_bucket_capacity_evicts_oldest_non_protected_first(self):
        bounded = WorldResourceMemo(clock=lambda: self.now[0], max_per_bucket=3)
        self.now[0] = 1.0
        bounded.record_seen("wood", "oak_log", [1, 64, 0], status="protected")
        for x in (2, 3, 4):
            self.now[0] += 1.0
            bounded.record_seen("wood", "birch_log", [x, 64, 0])
        self.assertEqual(len(bounded), 3)
        self.assertTrue(bounded.is_blocked([1, 64, 0]))
        self.assertEqual({e.pos for e in bounded.query("wood")}, {(3, 64, 0), (4, 64, 0)})
        self.assertEqual([e.pos for e in bounded.query("wood", origin=[0.5, 64.0, 0.5])], [(3, 64, 0), (4, 64, 0)])


class WorldMemoIsolationAndSanitizationTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def test_checkpoint_skips_invalid_exposed_ore_without_losing_valid_observations(self):
        memo = WorldResourceMemo()
        with patch("mcagent.skills.world_memo.time.time", return_value=1000.0):
            for x in (1, 2, 3):
                memo.record_exposed_ore("diamond_ore", "deepslate_diamond_ore", (x, -58, 0), cave_adjacent=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo.save_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            for row in payload["resources"]:
                if row["pos"][0] == 1:
                    row["ore_confirmed_at"] = -1
                elif row["pos"][0] == 2:
                    row["cave_adjacent"] = "true"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = WorldResourceMemo()
            self.assertTrue(loaded.load_checkpoint(path))

        entries = loaded.query("diamond_ore", dimension="overworld", origin=(0, -58, 0))
        self.assertEqual([(e.pos, e.ore_confirmed_at, e.cave_adjacent) for e in entries], [((3, -58, 0), 1000.0, True)])

    def test_weakref_isolation_per_state_and_reset(self):
        s1, s2 = State(), State()
        m1, m2 = memo_for(s1), memo_for(s2)
        self.assertIsNot(m1, m2)
        self.assertIs(memo_for(s1), m1)
        m1.record_seen("wood", "oak_log", [10, 64, 10], dist=10.0)
        self.assertEqual(len(m1), 1)
        self.assertEqual(len(m2), 0)

        # 不可弱引用与 None 回退全局默认台账
        self.assertIs(memo_for(None), memo_for({"not": "weakrefable"}))
        memo_for(None).record_seen("water", "water", [3, 63, 3], dist=3.0)
        self.assertEqual(len(memo_for(None)), 1)

        reset_all_world_memos()
        self.assertEqual(len(m1), 0)
        self.assertEqual(len(memo_for(None)), 0)

        # State 销毁后 WeakKeyDictionary 自动回收
        ephemeral = State()
        ref = weakref.ref(ephemeral)
        memo_for(ephemeral).record_seen("lava", "lava", [7, 62, 7], dist=7.0)
        del ephemeral
        gc.collect()
        self.assertIsNone(ref())

    def test_format_memo_summary_never_exposes_3d_coordinates(self):
        state = State()
        state.set_status({"pos": [0.5, 64.0, 0.5], "dimension": "overworld", "sneaking": False})
        memo = memo_for(state)
        memo.ingest_find_blocks({
            "blocks": [
                {"name": "spruce_log", "pos": [123, 68, -456], "dist": 35.2},
                {"name": "lava", "pos": [-987, 61, 345], "dist": 52.0},
                {"name": "hay_block", "pos": [1024, 64, -777], "dist": 48.0},
                {"name": "crying_obsidian", "pos": [42, 70, 88], "dist": 21.0},
            ],
        })
        memo.mark_reachable([-987, 61, 345])

        summary = format_memo_summary(state)
        self.assertIn("原木: spruce_log", summary)
        self.assertIn("熔岩: lava", summary)
        self.assertIn("已确认可达", summary)
        self.assertIn("未探测", summary)
        self.assertIn("village(hay_block)", summary)
        self.assertIn("ruined_portal(crying_obsidian)", summary)

        # J17 严格脱敏：不得出现任何三维坐标元组或原始坐标数字
        self.assertIsNone(re.search(r"-?\d+\s*,\s*-?\d+\s*,\s*-?\d+", summary))
        self.assertIsNone(re.search(r"[\[(]\s*-?\d+[^|\n]*-?\d+[^|\n]*-?\d+\s*[\])]", summary))
        for raw_num in ("123", "-456", "-987", "345", "1024", "-777", "42", "88"):
            self.assertNotIn(raw_num, summary)

        # 维度切换自动隔离
        state.set_status({"pos": [0.5, 64.0, 0.5], "dimension": "the_nether", "sneaking": False})
        self.assertEqual(format_memo_summary(state), "")
        memo.record_seen("lava", "lava", [5, 64, 0], dimension="the_nether")
        nether_summary = format_memo_summary(state)
        self.assertIn("熔岩: lava 约5格(未探测)", nether_summary)


class DeathLedgerTests(unittest.TestCase):
    def test_two_deaths_keep_independent_ids_valuables_and_routes(self):
        memo = WorldResourceMemo()
        route = ((3, 64, 0), (4, 63, 0))
        memo.record_death(route[-1], cause=" Zombie ", now=10, mine_route=route,
                          lost_items={"minecraft:iron_pickaxe": 1, "dirt": 64})
        memo.record_death((20, 70, 5), now=20, lost_items={"water_bucket": 1, "cobblestone": 12})
        memo.record_death((4, 63, 0), dimension="the_nether", now=30, lost_items={"diamond": 2})

        ledger = memo.death_ledger()
        self.assertIsInstance(ledger, tuple)
        latest, first = ledger
        self.assertNotEqual(latest["id"], first["id"])
        self.assertEqual([row["recorded_at"] for row in ledger], [20, 10])
        self.assertEqual([tuple(row["pos"]) for row in ledger], [(20, 70, 5), route[-1]])
        self.assertEqual([row["loaded_s"] for row in ledger], [0, 0])
        self.assertEqual([row["status"] for row in ledger], ["pending", "pending"])
        self.assertEqual(first["cause"], "zombie")
        self.assertEqual(first["lost_items"], {"iron_pickaxe": 1})
        self.assertEqual(latest["lost_items"], {"water_bucket": 1})
        self.assertEqual(tuple(map(tuple, first["mine_route"])), route)
        self.assertEqual(memo.get_last_death(), latest)
        self.assertEqual([row["lost_items"] for row in memo.death_ledger(dimension="the_nether")],
                         [{"diamond": 2}])

        latest["lost_items"].clear()
        latest["pos"][0] = 0
        first["status"] = "expired"
        first["mine_route"][0][0] = 0
        latest_again, first_again = memo.death_ledger()
        self.assertEqual(latest_again["lost_items"], {"water_bucket": 1})
        self.assertEqual(tuple(latest_again["pos"]), (20, 70, 5))
        self.assertEqual(first_again["status"], "pending")
        self.assertEqual(tuple(map(tuple, first_again["mine_route"])), route)

    def test_ledger_keeps_the_newest_eight_deaths_per_dimension(self):
        memo = WorldResourceMemo()
        for i in range(10):
            memo.record_death((i, 64, 0), now=10 + i, lost_items={"diamond": 1})
        memo.record_death((0, 64, 0), dimension="the_nether", now=30, lost_items={"shield": 1})

        self.assertEqual([row["pos"][0] for row in memo.death_ledger()], list(range(9, 1, -1)))
        self.assertEqual(len(memo.death_ledger(dimension="the_nether")), 1)

    def test_expiry_counts_only_intervals_with_both_endpoints_in_horizontal_range(self):
        memo = WorldResourceMemo()
        death = (200, 64, 0)
        memo.record_death(death, now=10, lost_items={"diamond": 1})
        far = (0, 64, 0)
        edge = (72, 250, 0)  # Exactly 128 blocks horizontally, well outside 128 in 3D.
        memo.observe_death_position(far, now=10)
        memo.observe_death_position(far, now=1210)
        memo.observe_death_position(edge, now=1220)
        self.assertEqual(memo.get_last_death()["loaded_s"], 0)
        self.assertEqual(memo.get_last_death()["status"], "pending")

        memo.observe_death_position(edge, now=1370)
        memo.observe_death_position(far, now=1470)
        memo.observe_death_position(edge, now=1570)
        self.assertEqual(memo.get_last_death()["loaded_s"], 150)
        memo.observe_death_position(edge, now=1719)
        self.assertEqual(memo.get_last_death()["loaded_s"], 299)
        self.assertEqual(memo.get_last_death()["status"], "pending")
        memo.observe_death_position(edge, now=1720)
        self.assertEqual(memo.get_last_death()["loaded_s"], 300)
        self.assertEqual(memo.get_last_death()["status"], "expired")

    def test_missing_position_and_dimension_switch_reset_the_observation_baseline(self):
        memo = WorldResourceMemo()
        pos = (0, 64, 0)
        memo.record_death(pos, now=10, lost_items={"shield": 1})
        memo.record_death(pos, dimension="the_nether", now=10, lost_items={"shield": 1})
        memo.observe_death_position(pos, now=10)
        memo.observe_death_position(pos, now=20)
        memo.observe_death_position(None, now=30)
        memo.observe_death_position(pos, now=430)
        memo.observe_death_position(pos, now=450)
        memo.observe_death_position(pos, dimension="the_nether", now=470)
        memo.observe_death_position(pos, dimension="the_nether", now=510)
        memo.observe_death_position(pos, now=900)
        memo.observe_death_position(pos, now=905)

        self.assertEqual(memo.get_last_death()["loaded_s"], 35)
        self.assertEqual(memo.get_last_death()["status"], "pending")
        self.assertEqual(memo.get_last_death(dimension="the_nether")["loaded_s"], 40)

    def test_fresh_status_samples_charge_loaded_time_but_not_connection_gap(self):
        state = State()
        memo = memo_for(state)
        memo.record_death((200, 64, 0), now=1000, lost_items={"diamond": 1})
        for tick, x, ready in ((1000, 0, True), (2200, 0, True), (2210, 160, True),
                               (2310, 160, True), (2320, 160, False), (2720, 160, True),
                               (2920, 160, True)):
            with patch("mcagent.runtime.time.monotonic", return_value=tick):
                state.set_status({"pos": [x, 64, 0], "dimension": "overworld", "ready": ready, "alive": True})
            if tick == 2720:
                self.assertEqual(memo.get_last_death()["loaded_s"], 100)
        self.assertEqual(memo.get_last_death()["status"], "expired")

    def test_checkpoint_roundtrip_preserves_ledger_but_not_the_observation_baseline(self):
        now = [10]
        memo = WorldResourceMemo(clock=lambda: now[0])
        expired_pos = (400, 64, 0)
        route = ((0, 64, 0), (1, 63, 0))
        memo.record_death(expired_pos, lost_items={"diamond": 1})
        memo.observe_death_position(expired_pos, now=10)
        memo.observe_death_position(expired_pos, now=310)
        now[0] = 320
        memo.record_death(route[-1], lost_items={"iron_pickaxe": 1}, mine_route=route)
        memo.observe_death_position(route[-1], now=320)
        now[0] = 370
        memo.observe_death_position(route[-1], now=370)
        saved = memo.death_ledger()
        self.assertEqual([row["status"] for row in saved], ["pending", "expired"])
        self.assertEqual(saved[0]["loaded_s"], 50)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo.save_checkpoint(path)
            now[0] = 1200
            memo.observe_death_position(route[-1], now=1200)  # Install a stale live baseline before reload.
            self.assertTrue(memo.load_checkpoint(path))
            self.assertEqual(memo.death_ledger(), saved)

        memo.observe_death_position(route[-1], now=1500)
        self.assertEqual(memo.get_last_death()["loaded_s"], 50)
        memo.observe_death_position(route[-1], now=1520)
        self.assertEqual(memo.get_last_death()["loaded_s"], 70)

    def test_legacy_checkpoint_migrates_last_death_without_wall_clock_expiry(self):
        memo = WorldResourceMemo(clock=lambda: 1800)
        payload = {
            "schema_version": 1, "landmark_version": 0,
            "stations": {}, "landmarks": {}, "portals": {}, "resources": [],
            "last_deaths": {
                "overworld": {"pos": [200, 64, 0], "cause": "fall", "recorded_at": 10,
                              "lost_items": {"diamond": 3, "stone_pickaxe": 1, "dirt": 4}},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(memo.load_checkpoint(path))

        death = memo.get_last_death()
        self.assertEqual(death["status"], "pending")
        self.assertEqual(death["loaded_s"], 0)
        self.assertEqual(death["lost_items"], {"diamond": 3})
        self.assertTrue(death["lost_pickaxe"])


def _mine_route(entry, low_y):
    x, y, z = entry
    cells = [(x, level, z) for level in range(y, low_y - 1, -1)]
    return cells


class MineNetworkTests(unittest.TestCase):
    def test_deeper_shaft_stays_primary_while_the_shallower_one_is_kept(self):
        memo = WorldResourceMemo()
        deep_entry, shallow_entry = (0, 64, 0), (80, 64, 80)
        deep_route = _mine_route(deep_entry, -40)
        shallow_route = _mine_route(shallow_entry, 20)
        memo.set_mine_shaft(deep_entry, lowest_y=-40, lowest_pos=deep_route[-1], route=deep_route)
        memo.set_mine_shaft(shallow_entry, lowest_y=20, lowest_pos=shallow_route[-1], route=shallow_route)

        primary = memo.get_mine_shaft()
        self.assertEqual(primary["entry"], list(deep_entry))
        self.assertEqual(primary["lowest_y"], -40)
        network = memo.mine_network()
        self.assertEqual({tuple(seg["entry"]) for seg in network}, {deep_entry, shallow_entry})
        self.assertEqual({seg["lowest_y"] for seg in network}, {-40, 20})
        self.assertTrue(next(seg for seg in network if seg["lowest_y"] == -40)["diamond"])

    def test_selects_nearest_and_deepest_unblocked_shaft_then_cools_only_that_segment(self):
        memo = WorldResourceMemo()
        near_shallow, near_deep, far_deep = (10, 64, 10), (20, 64, 20), (200, 64, 200)
        for entry, low in ((near_shallow, 20), (near_deep, -40), (far_deep, -55)):
            route = _mine_route(entry, low)
            memo.set_mine_shaft(entry, lowest_y=low, lowest_pos=route[-1], route=route)

        picked = memo.select_mine_shaft((0.5, 64, 0.5), max_distance=128.0, now=1000.0)
        self.assertEqual(picked["entry"], list(near_deep))
        self.assertLessEqual(picked["lowest_y"], 0)

        self.assertTrue(memo.mark_mine_segment_blocked(
            near_deep, stage="surface", ttl_s=300.0, now=1000.0,
        ))
        # Only the blocked segment is cooled; the other nearby shaft is reusable immediately.
        self.assertEqual(
            memo.select_mine_shaft((0.5, 64, 0.5), max_distance=128.0, now=1100.0)["entry"],
            list(near_shallow),
        )
        self.assertEqual(
            memo.select_mine_shaft((0.5, 64, 0.5), max_distance=128.0, now=1301.0)["entry"],
            list(near_deep),
        )

    def test_new_well_touching_an_old_tread_merges_into_one_network_segment(self):
        memo = WorldResourceMemo()
        old_entry = (0, 64, 0)
        old_route = _mine_route(old_entry, -20)
        memo.set_mine_shaft(old_entry, lowest_y=-20, lowest_pos=old_route[-1], route=old_route)

        new_entry = (6, 64, 0)
        new_route = _mine_route(new_entry, -18) + [(0, -19, 0), (0, -20, 0)]
        memo.set_mine_shaft(new_entry, lowest_y=-20, lowest_pos=new_route[-1], route=new_route)

        network = memo.mine_network()
        self.assertEqual(len(network), 1)
        self.assertIn((0, -20, 0), [tuple(cell) for cell in network[0]["route"]])
        self.assertEqual(network[0]["lowest_y"], -20)
        self.assertIn(tuple(new_entry), [tuple(cell) for cell in network[0]["route"]])

    def test_checkpoint_keeps_the_network_and_trims_shallow_segments(self):
        memo = WorldResourceMemo()
        diamond_entry = (0, 64, 0)
        diamond_route = _mine_route(diamond_entry, -45)
        memo.set_mine_shaft(diamond_entry, lowest_y=-45, lowest_pos=diamond_route[-1], route=diamond_route)
        for index in range(1, 10):
            entry = (index * 40, 64, 0)
            route = _mine_route(entry, 16 + index)
            memo.set_mine_shaft(entry, lowest_y=16 + index, lowest_pos=route[-1], route=route)

        self.assertEqual(len(memo.mine_network()), 8)
        self.assertEqual(memo.get_mine_shaft()["entry"], list(diamond_entry))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo.save_checkpoint(path)
            loaded = WorldResourceMemo()
            self.assertTrue(loaded.load_checkpoint(path))

        network = loaded.mine_network()
        self.assertEqual(len(network), 8)
        self.assertEqual(network[0]["entry"], list(diamond_entry))
        self.assertEqual(network[0]["lowest_y"], -45)
        self.assertEqual(loaded.get_mine_shaft()["entry"], list(diamond_entry))

    def test_legacy_checkpoint_seeds_the_network_from_the_primary_shaft(self):
        memo = WorldResourceMemo()
        route = _mine_route((3, 64, 3), -30)
        payload = {
            "schema_version": 1, "landmark_version": 0,
            "stations": {}, "landmarks": {}, "portals": {}, "resources": [],
            "primary_mine_shafts": {"overworld": {
                "entry": [3, 64, 3], "lowest_y": -30, "lowest_pos": list(route[-1]),
                "heading": [1, 0], "branch_index": {}, "route": route,
            }},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertTrue(memo.load_checkpoint(path))

        network = memo.mine_network()
        self.assertEqual(len(network), 1)
        self.assertEqual(network[0]["entry"], [3, 64, 3])
        self.assertEqual(network[0]["lowest_y"], -30)


class ChestLedgerTests(unittest.TestCase):
    def test_checkpoint_preserves_chest_stock_location_and_invalid_history(self):
        memo = WorldResourceMemo()
        missing, left, right = (2, 61, 0), (7, 61, 0), (8, 61, 0)
        memo.record_chest(missing, items={"lapis_lazuli": 5}, role="field")
        memo.record_chest(right, partner=left, items={"lapis_lazuli": 33, "raw_gold": 14},
                          role="field", stand=(8, 61, 1), underground=True,
                          mine_entry=(2, 64, 0), sealed_shelter=True, source="withdraw")
        memo.remove_station("chest", missing, exact=True)
        memo.record_death((0, 64, 0), cause="fall")
        origin = (0.5, 61.5, 0.5)
        before = memo.chest_records(origin=origin, include_invalid=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            memo.save_checkpoint(path)
            loaded = WorldResourceMemo()
            self.assertTrue(loaded.load_checkpoint(path))
        self.assertEqual(loaded.chest_records(origin=origin, include_invalid=True), before)
        self.assertFalse(loaded.chest_record(missing)["valid"])
        self.assertEqual(loaded.chest_record(right), loaded.chest_record(left))
        self.assertEqual(loaded.chest_has("minecraft:lapis_lazuli", origin=origin), [(left, 33, 7.0)])
        self.assertEqual(loaded.chest_total("raw_gold", origin=origin), 14)
        self.assertEqual(loaded.chest_total("lapis_lazuli", origin=origin, max_dist=6), 0)
        self.assertEqual(loaded.chest_has("lapis_lazuli", dimension="the_nether", origin=origin), [])

    def test_legacy_field_and_exact_camp_stock_are_available_after_resume(self):
        camp, field = [12, 64, 0], [16, 64, 0]
        legacy = {
            "schema_version": 1, "landmark_version": 0,
            "stations": {"overworld": {"chest": [camp, field]}},
            "station_meta": [{"dimension": "overworld", "kind": "chest", "pos": field, "scope": "field"}],
            "landmarks": {}, "portals": {}, "resources": [],
            "camps": {"overworld": {"pos": camp, "chest": camp, "stored_items": {"iron_ingot": 3}}},
            "field_chests": [{"dimension": "overworld", "pos": field, "placed_at_wall": 900,
                              "stock": {"iron_ingot": 2}}],
        }
        memo = WorldResourceMemo()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memo.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            with patch("mcagent.skills.world_memo.time.time", return_value=1000):
                self.assertTrue(memo.load_checkpoint(path))
                self.assertTrue(memo.recent_field_chest(field))
        self.assertEqual(memo.chest_has("iron_ingot", origin=(0.5, 64.5, 0.5)),
                         [(tuple(camp), 3, 12.0), (tuple(field), 2, 16.0)])
        self.assertTrue(memo.remove_station("chest", camp, exact=True))
        self.assertEqual(memo.get_camp()["stored_items"], {})
        self.assertIsNone(memo.get_camp()["chest"])
        self.assertEqual(memo.chest_total("iron_ingot"), 2)
        self.assertEqual(memo.chest_record(camp)["items"], {"iron_ingot": 3})


if __name__ == "__main__":
    unittest.main()
