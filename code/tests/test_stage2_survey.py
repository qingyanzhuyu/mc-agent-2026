"""Stage 2 survey & discovery skills + WorldResourceMemo biome/sector offline tests (verified: offline)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tempfile
import unittest
from typing import Any, Callable, Optional
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import ScoutIsland
from mcagent.planner.skill_choice import validate_choice
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import REGISTRY, bind_args, contract_errors, make
from mcagent.skills.base import FORBIDDEN_PARAMS, PARAM_TYPES, _COOLDOWN
from mcagent.skills.buried_landmark import BuriedRouteBlocked, buried_access_retry_remaining
from mcagent.skills.expedition import OverworldExpedition
from mcagent.skills.items import bare
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.scout_terrain import sample_outer_land
from mcagent.skills.survey import (
    NETHER_BIOMES,
    DiscoverStructure,
    SurveyIsland,
    _is_nether_safe_waypoint,
    _pick_overworld_waypoint,
    _stand_cells,
    resolve_eye_bearings,
    survey_sector,
)
from mcagent.skills.terrain_scan import OCCLUDED
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import get_cached_blocks, reset_all_voxel_caches, voxel_cache_for
from mcagent.skills.world_memo import (
    SPIRAL_RING_RADII,
    STRUCTURE_FINGERPRINTS,
    WorldResourceMemo,
    memo_for,
    reset_all_world_memos,
    structure_tags_for,
)
from tests.test_terrain_view import _Clock, _Gateway

_COORD_TRIPLET_RE = re.compile(r"-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+")
_BRACKETED_COORD_RE = re.compile(r"[\[(]\s*-?\d+[^\]\)\n]*-?\d+[^\]\)\n]*-?\d+\s*[\])]")

_NEW_STRUCTURE_TAGS: dict[str, tuple[str, ...]] = {
    "nether_fortress": ("nether_bricks", "nether_brick_fence", "nether_brick_stairs", "nether_wart"),
    "bastion_remnant": (
        "polished_blackstone_bricks",
        "gilded_blackstone",
        "cracked_polished_blackstone_bricks",
        "chiseled_polished_blackstone",
    ),
    "end_city": ("purpur_block", "purpur_pillar", "end_stone_bricks"),
    "lush_caves": ("moss_block", "azalea", "flowering_azalea", "glow_berries", "cave_vines", "spore_blossom"),
    "amethyst_geode": ("amethyst_block", "budding_amethyst", "calcite"),
    "pale_garden": ("pale_oak_log", "pale_moss_block", "creaking_heart"),
    "pillager_outpost": ("white_banner", "white_wall_banner"),
    "dried_ghast": ("dried_ghast",),
}
_STRUCTURE_DIMENSIONS = {
    "nether_fortress": "the_nether", "bastion_remnant": "the_nether", "dried_ghast": "the_nether",
    "end_city": "the_end",
}


class _SurveyGridWorld(GridWorld):
    """Offline GridWorld supporting find_blocks, dimension, biome, and dynamic biome-by-pos."""

    def __init__(
        self,
        *,
        pos: tuple[float, float, float] = (0.5, 64.0, 0.5),
        blocks: Optional[dict[tuple[int, int, int], str]] = None,
        items: Optional[dict[str, int]] = None,
        dimension: str = "overworld",
        biome: str = "plains",
        biome_fn: Optional[Callable[[list[float]], str]] = None,
    ) -> None:
        super().__init__(pos=pos, blocks=blocks, items=items)
        self._biome_fn = biome_fn
        self.st["dimension"] = dimension
        self.st["biome"] = biome_fn(list(self.st["pos"])) if biome_fn is not None else biome
        self.find_calls: list[dict[str, Any]] = []
        self.move_calls: list[list[float]] = []

    def _sync_biome(self) -> None:
        if self._biome_fn is not None:
            self.st["biome"] = self._biome_fn(list(self.st["pos"]))

    def status(self, timeout: float = 10) -> dict:
        self._sync_biome()
        return super().status(timeout=timeout)

    def get_block(self, pos) -> dict:
        cell = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
        return {"name": self.blocks.get(cell, "air")}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None) -> dict:
        res = super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)
        self.move_calls.append(list(self.st["pos"]))
        self._sync_biome()
        return res

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None) -> dict:
        req_types = list(types) if types is not None else None
        self.find_calls.append({"types": req_types, "radius": radius, "limit": limit})
        self.calls.append(("find_blocks", {"types": req_types, "radius": radius, "limit": limit}))
        cx, cy, cz = self.st["pos"]

        if not req_types:
            summary: dict[str, dict[str, Any]] = {}
            for (bx, by, bz), raw_name in sorted(self.blocks.items()):
                name = bare(raw_name).strip().lower()
                if not name or name == "air":
                    continue
                d = math.dist((bx, by, bz), (cx, cy, cz))
                if d > radius:
                    continue
                entry = summary.get(name)
                if entry is None:
                    summary[name] = {"count": 1, "nearest": [bx, by, bz], "dist": round(d, 2)}
                else:
                    entry["count"] += 1
                    if d < entry["dist"]:
                        entry["nearest"] = [bx, by, bz]
                        entry["dist"] = round(d, 2)
            return {"radius": radius, "scanned": len(self.blocks), "blocks": summary}

        allowed = {bare(t).strip().lower() for t in req_types}
        out: list[dict[str, Any]] = []
        for (bx, by, bz), raw_name in sorted(self.blocks.items()):
            name = bare(raw_name).strip().lower()
            if name not in allowed:
                continue
            d = math.dist((bx, by, bz), (cx, cy, cz))
            if d <= radius:
                out.append({"name": name, "pos": [bx, by, bz], "dist": round(d, 2)})
        out.sort(key=lambda b: b["dist"])
        return {"total": len(out), "blocks": out[:limit]}


def _flat_ground(
    surface: str = "grass_block",
    y: int = 63,
    extent: int = 36,
    hazards: Optional[dict[tuple[int, int, int], str]] = None,
) -> dict[tuple[int, int, int], str]:
    """Build a solid dry floor over [-extent, extent]^2 with optional hazard/structure overrides."""
    blocks: dict[tuple[int, int, int], str] = {
        (x, y, z): surface
        for x in range(-extent, extent + 1)
        for z in range(-extent, extent + 1)
    }
    if hazards:
        blocks.update(hazards)
    return blocks


class SurveySkillContractTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        reset_all_voxel_caches()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_all_world_memos()
        reset_all_voxel_caches()
        _COOLDOWN.clear()

    def test_registration_contract_and_param_validation(self) -> None:
        self.assertIs(REGISTRY.get("survey_island"), SurveyIsland)
        self.assertIs(REGISTRY.get("discover_structure"), DiscoverStructure)
        self.assertEqual(contract_errors(SurveyIsland), [])
        self.assertEqual(contract_errors(DiscoverStructure), [])
        self.assertEqual(SurveyIsland.verified, "live")
        self.assertEqual(DiscoverStructure.verified, "live")
        self.assertEqual(SurveyIsland.goal, "survey:{dimension}")
        self.assertEqual(DiscoverStructure.goal, "discover:{structure}")

        for cls in (SurveyIsland, DiscoverStructure):
            for pname, p in cls.params.items():
                self.assertIn(p.type, PARAM_TYPES)
                self.assertNotIn(pname, FORBIDDEN_PARAMS)

        self.assertEqual(set(SurveyIsland.params), {"dimension", "sectors", "radius"})
        self.assertEqual(set(DiscoverStructure.params), {"structure", "radius"})

        valid_survey = make("survey_island", {"dimension": "overworld", "sectors": 4, "radius": 32})
        self.assertEqual(valid_survey.goal, "survey:overworld")
        valid_discover = make("discover_structure", {"structure": "stronghold", "radius": 48})
        self.assertEqual(valid_discover.goal, "discover:stronghold")

        invalid_survey_cases = [
            {"dimension": ""},
            {"dimension": 123},
            {"dimension": "invalid_dimension"},
            {"sectors": 0},
            {"sectors": -2},
            {"sectors": True},
            {"radius": 0},
            {"radius": -10},
            {"radius": False},
            {"unknown_param": 1},
        ]
        for bad_args in invalid_survey_cases:
            with self.subTest(skill="survey_island", bad_args=bad_args):
                with self.assertRaises(ValueError):
                    make("survey_island", bad_args)

        invalid_discover_cases = [
            {"structure": ""},
            {"structure": 42},
            {"structure": "nonexistent_structure"},
            {"radius": 0},
            {"radius": -5},
            {"radius": True},
            {"unknown_param": "x"},
        ]
        for bad_args in invalid_discover_cases:
            with self.subTest(skill="discover_structure", bad_args=bad_args):
                with self.assertRaises(ValueError):
                    make("discover_structure", bad_args)

        _, errs = bind_args(DiscoverStructure, {"structure": ""})
        self.assertTrue(errs)


class EyeBearingMathTests(unittest.TestCase):
    def test_valid_intersections(self) -> None:
        pt = resolve_eye_bearings((0.0, 0.0, -45.0), (100.0, 0.0, 0.0))
        self.assertIsNotNone(pt)
        assert pt is not None
        self.assertAlmostEqual(pt[0], 100.0, places=5)
        self.assertAlmostEqual(pt[1], 100.0, places=5)

        # Non-axis-aligned intersection at (320.0, -240.0)
        tx, tz = 320.0, -240.0
        o1x, o1z = 15.0, 40.0
        o2x, o2z = -180.0, 90.0
        yaw1 = math.degrees(math.atan2(-(tx - o1x), tz - o1z))
        yaw2 = math.degrees(math.atan2(-(tx - o2x), tz - o2z))
        pt2 = resolve_eye_bearings((o1x, o1z, yaw1), (o2x, o2z, yaw2))
        self.assertIsNotNone(pt2)
        assert pt2 is not None
        self.assertAlmostEqual(pt2[0], tx, places=4)
        self.assertAlmostEqual(pt2[1], tz, places=4)

    def test_parallel_and_antiparallel_return_none(self) -> None:
        self.assertIsNone(resolve_eye_bearings((0.0, 0.0, 0.0), (50.0, 0.0, 0.0)))
        self.assertIsNone(resolve_eye_bearings((0.0, 0.0, 37.5), (12.0, -34.0, 37.5)))
        self.assertIsNone(resolve_eye_bearings((0.0, 0.0, 0.0), (50.0, 0.0, 180.0)))
        self.assertIsNone(resolve_eye_bearings((0.0, 0.0, -45.0), (100.0, 100.0, 135.0)))

    def test_intersection_behind_ray_returns_none(self) -> None:
        # Lines cross at (100, 100), which is behind ray 1 (yaw=135 -> (-1, -1))
        self.assertIsNone(resolve_eye_bearings((0.0, 0.0, 135.0), (100.0, 0.0, 0.0)))
        # Lines cross at (100, 100), which is behind ray 2 (yaw=180 -> (0, -1))
        self.assertIsNone(resolve_eye_bearings((0.0, 0.0, -45.0), (100.0, 0.0, 180.0)))
        # Behind both rays
        self.assertIsNone(resolve_eye_bearings((0.0, 0.0, 135.0), (100.0, 0.0, 180.0)))

    def test_non_finite_and_malformed_inputs_return_none(self) -> None:
        bad_obs = [
            (float("nan"), 0.0, 0.0),
            (0.0, float("inf"), 0.0),
            (0.0, 0.0, float("-inf")),
            (0.0, 0.0),
            (True, 0.0, 0.0),
            "bad",
            None,
        ]
        good = (10.0, 0.0, 45.0)
        for bad in bad_obs:
            with self.subTest(bad=bad):
                self.assertIsNone(resolve_eye_bearings(bad, good))  # type: ignore[arg-type]
                self.assertIsNone(resolve_eye_bearings(good, bad))  # type: ignore[arg-type]


class WorldMemoSurveyTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)
        self.memo = WorldResourceMemo(clock=lambda: 100.0)

    def test_new_structure_fingerprints_and_ingest(self) -> None:
        for tag, blocks in _NEW_STRUCTURE_TAGS.items():
            with self.subTest(tag=tag):
                self.assertEqual(STRUCTURE_FINGERPRINTS[tag], blocks)
                dim = _STRUCTURE_DIMENSIONS.get(tag, "overworld")
                tags = structure_tags_for([f"minecraft:{blocks[0]}"], dimension=dim)
                self.assertEqual(tags.get(tag), [blocks[0]])

                memo = WorldResourceMemo(clock=lambda: 100.0)
                n = memo.ingest_find_blocks(
                    {"blocks": [{"name": f"minecraft:{blocks[-1]}", "pos": [20, 64, 20], "dist": 20.0}]},
                    dimension=dim,
                )
                self.assertGreaterEqual(n, 1)
                self.assertTrue(memo.has_landmark(tag, dimension=dim))
                entries = memo.query("structure", dimension=dim)
                self.assertTrue(any(e.tag == tag for e in entries))

    def test_record_biome_and_sectors_isolation(self) -> None:
        self.assertTrue(self.memo.record_biome("plains"))
        self.assertFalse(self.memo.record_biome("minecraft:plains"))
        self.assertFalse(self.memo.record_biome("  PLAINS  "))
        self.assertFalse(self.memo.record_biome(""))
        self.assertFalse(self.memo.record_biome("   "))
        self.assertFalse(self.memo.record_biome("minecraft:"))
        self.assertEqual(self.memo.biomes(), {"plains"})

        self.assertTrue(self.memo.record_biome("minecraft:crimson_forest", dimension="the_nether"))
        self.assertEqual(self.memo.biomes(dimension="overworld"), {"plains"})
        self.assertEqual(self.memo.biomes(dimension="minecraft:the_nether"), {"crimson_forest"})

        returned_biomes = self.memo.biomes()
        returned_biomes.add("mutated_copy")
        self.assertEqual(self.memo.biomes(), {"plains"})

        self.memo.mark_sector_done(0)
        self.memo.mark_sector_done(3)
        self.memo.mark_sector_done(1, dimension="the_nether")
        self.assertEqual(self.memo.done_sectors(dimension="overworld"), {0, 3})
        self.assertEqual(self.memo.done_sectors(dimension="the_nether"), {1})

        returned_sectors = self.memo.done_sectors()
        returned_sectors.add(99)
        self.assertEqual(self.memo.done_sectors(), {0, 3})

        for bad_idx in (-1, True, False):
            with self.subTest(bad_idx=bad_idx):
                with self.assertRaises(ValueError):
                    self.memo.mark_sector_done(bad_idx)  # type: ignore[arg-type]

    def test_checkpoint_roundtrip_legacy_and_corruption_safety(self) -> None:
        self.memo.record_biome("forest", dimension="overworld")
        self.memo.record_biome("meadow", dimension="overworld")
        self.memo.record_biome("soul_sand_valley", dimension="the_nether")
        self.memo.mark_sector_done(0, dimension="overworld")
        self.memo.mark_sector_done(2, dimension="overworld")
        self.memo.mark_sector_done(1, dimension="the_nether")
        self.memo.record_landmark("amethyst_geode", [120, 40, -240], meta={"block": "calcite"})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt = tmp_dir / "survey_memo.json"
            self.memo.save_checkpoint(ckpt)

            restored = WorldResourceMemo(clock=lambda: 100.0)
            self.assertTrue(restored.load_checkpoint(ckpt))
            self.assertEqual(restored.biomes(dimension="overworld"), {"forest", "meadow"})
            self.assertEqual(restored.biomes(dimension="the_nether"), {"soul_sand_valley"})
            self.assertEqual(restored.done_sectors(dimension="overworld"), {0, 2})
            self.assertEqual(restored.done_sectors(dimension="the_nether"), {1})

            # Legacy schema_version=1 checkpoint without visited_biomes / survey_sectors_done
            legacy_payload = {
                "schema_version": 1,
                "landmark_version": 1,
                "stations": {},
                "landmarks": {"overworld": {"village": [{"pos": [50, 64, 50], "meta": {}}]}},
                "portals": {},
                "resources": [],
            }
            legacy_ckpt = tmp_dir / "legacy_v1.json"
            legacy_ckpt.write_text(json.dumps(legacy_payload), encoding="utf-8")
            legacy_loaded = WorldResourceMemo(clock=lambda: 100.0)
            self.assertTrue(legacy_loaded.load_checkpoint(legacy_ckpt))
            self.assertEqual(legacy_loaded.biomes(), set())
            self.assertEqual(legacy_loaded.done_sectors(), set())
            self.assertEqual(legacy_loaded.landmarks("village"), [(50, 64, 50)])

            # 损坏的群系或扇区分区不应丢掉其他检查点内容。
            base = json.loads(ckpt.read_text(encoding="utf-8"))
            malformed_cases = [
                {**base, "visited_biomes": ["plains"]},
                {**base, "visited_biomes": {"overworld": "plains"}},
                {**base, "visited_biomes": {"overworld": [""]}},
                {**base, "visited_biomes": {"overworld": [123]}},
                {**base, "survey_sectors_done": [0, 1]},
                {**base, "survey_sectors_done": {"overworld": 0}},
                {**base, "survey_sectors_done": {"overworld": [-1]}},
                {**base, "survey_sectors_done": {"overworld": [True]}},
                {**base, "survey_sectors_done": {"overworld": ["0"]}},
            ]
            for idx, bad_data in enumerate(malformed_cases):
                bad_path = tmp_dir / f"bad_{idx}.json"
                bad_path.write_text(json.dumps(bad_data), encoding="utf-8")
                with self.subTest(case=idx):
                    self.assertTrue(restored.load_checkpoint(bad_path, log=lambda _: None))
                    self.assertEqual(restored.biomes(), set() if idx < 4 else {"forest", "meadow"})
                    self.assertEqual(restored.done_sectors(), {0, 2} if idx < 4 else set())
                    self.assertEqual(restored.landmarks("amethyst_geode"), [(120, 40, -240)])

    def test_summary_for_context_includes_biomes_and_sectors_sanitized(self) -> None:
        empty_ctx = self.memo.summary_for_context(dimension="overworld")
        self.assertNotIn("visited_biomes", empty_ctx)
        self.assertNotIn("survey_sectors_done", empty_ctx)

        self.memo.record_biome("plains", dimension="overworld")
        self.memo.record_biome("birch_forest", dimension="overworld")
        self.memo.mark_sector_done(0, dimension="overworld")
        self.memo.mark_sector_done(2, dimension="overworld")
        self.memo.record_landmark("lush_caves", [1234, 48, -5678], meta={"block": "moss_block"})
        self.memo.record_biome("crimson_forest", dimension="the_nether")

        ctx = self.memo.summary_for_context(dimension="overworld")
        self.assertEqual(ctx["visited_biomes"], ["birch_forest", "plains"])
        self.assertEqual(ctx["survey_sectors_done"], [0, 2])
        self.assertIn("lush_caves", ctx["landmarks_discovered"])

        serialized = json.dumps(ctx, ensure_ascii=False)
        self.assertIsNone(_COORD_TRIPLET_RE.search(serialized))
        self.assertIsNone(_BRACKETED_COORD_RE.search(serialized))
        for raw_coord in ("1234", "48", "-5678"):
            self.assertNotIn(raw_coord, serialized)

        nether_ctx = self.memo.summary_for_context(dimension="the_nether")
        self.assertEqual(nether_ctx["visited_biomes"], ["crimson_forest"])
        self.assertNotIn("survey_sectors_done", nether_ctx)


class ExpeditionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(reset_all_world_memos)
        self.addCleanup(reset_all_voxel_caches)
        self.addCleanup(_COOLDOWN.clear)

    def _world(self, *, biome_fn=None, hazards=None):
        floor = {(x, 63, z): "grass_block" for x in range(-300, 301) for z in range(-2, 3)}
        floor.update(hazards or {})
        world = _SurveyGridWorld(
            blocks=floor, biome_fn=biome_fn, items={"iron_pickaxe": 1, "iron_boots": 1, "bread": 4},
        )
        world.st.update(is_day=True, time_of_day=2000)
        return world

    def test_radar_leg_records_biome_then_yields_to_planner(self) -> None:
        world = self._world(biome_fn=lambda pos: "birch_forest" if pos[0] < -36 else "plains")
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("birch_forest", (-100, 64, 0), meta={"radar": True})
        skill = make("overworld_expedition")
        drive(skill, ex, state)
        self.assertGreaterEqual(len(world.move_calls), 3)
        self.assertTrue(all(-12.1 <= b[0] - a[0] < 0 for a, b in zip(world.move_calls, world.move_calls[1:])))
        self.assertEqual(memo.biomes(), {"plains", "birch_forest"})
        self.assertLessEqual(world.move_calls[-1][0], -36)
        self.assertGreater(world.move_calls[-1][0], -50)
        self.assertFalse(contract_errors(OverworldExpedition))

    def test_new_village_stops_progress_and_promotes_trade(self) -> None:
        world = self._world(hazards={(70, 64, 0): "hay_block"})
        ex, state = world.session()
        drive(make("overworld_expedition"), ex, state)
        self.assertIn((70, 64, 0), memo_for(state).landmarks("village"))
        self.assertLess(state.pos[0], 70)
        world.st["pos"] = [55.5, 64, .5]
        state.refresh_status(ex.client, max_age_s=0)
        goals = tuple(GOAL_MAP[n] for n in ("iron_tools", "trade", "adventuring_time"))
        self.assertEqual(rank_actionable_goals(state, goals)[0].step_goal.id, "trade")

    def test_unknown_frontier_is_bounded_and_avoids_visited_bearing(self) -> None:
        world = self._world()
        ex, state = world.session()
        memo_for(state).mark_grid_visited((48, 64, 0))
        drive(make("overworld_expedition"), ex, state)
        self.assertLessEqual(state.pos[0], -200)
        self.assertGreaterEqual(state.pos[0], -400)
        self.assertTrue(all(p[0] < 0 for p in world.move_calls))

    def test_observed_canopy_or_air_is_not_an_expedition_start(self) -> None:
        for support in ("birch_leaves", "air"):
            with self.subTest(support=support):
                world = self._world(hazards={(0, 73, 0): support})
                world.st["pos"][1] = 74
                ex, state = world.session()
                get_cached_blocks(ex, [(0, 73, 0)], state=state)
                self.assertEqual(rank_actionable_goals(state, (GOAL_MAP["adventuring_time"],)), [])
                with self.assertRaises(Replan):
                    drive(make("overworld_expedition"), ex, state)
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.find_calls, [])

    def test_unobserved_canopy_is_checked_before_scouting(self) -> None:
        world = self._world(hazards={(0, 73, 0): "birch_leaves"})
        world.st["pos"][1] = 74
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(make("overworld_expedition"), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.find_calls, [])
        self.assertEqual(rank_actionable_goals(state, (GOAL_MAP["adventuring_time"],)), [])

    def test_two_block_descent_requires_clear_landing_and_drop_column(self) -> None:
        for overhang in (False, True):
            with self.subTest(overhang=overhang):
                world = self._world(biome_fn=lambda pos: "meadow" if pos[0] > 3 else "plains")
                world.blocks = {(0, 63, 0): "grass_block"}
                world.blocks.update({(x, 61, 0): "grass_block" for x in range(1, 13)})
                if overhang:
                    world.blocks.update({(1, y, 0): "stone" for y in (64, 65)})
                ex, state = world.session()
                if overhang:
                    with self.assertRaises(EnvBlocked):
                        drive(make("overworld_expedition"), ex, state)
                    self.assertEqual(ex.acts, [])
                else:
                    drive(make("overworld_expedition"), ex, state)
                    self.assertGreater(state.pos[0], 3)
                    self.assertEqual(state.pos[1], 62)
                    self.assertIn("meadow", memo_for(state).biomes())

    def test_short_side_step_finds_opening_past_two_block_rise(self) -> None:
        world = self._world(biome_fn=lambda pos: "meadow" if pos[0] > 3 else "plains")
        world.blocks = {(0, 63, z): "grass_block" for z in range(5)}
        world.blocks.update({(x, 63, 1): "grass_block" for x in range(1, 13)})
        world.blocks.update({(1, y, 0): "stone" for y in (63, 64, 65)})
        ex, state = world.session()
        drive(make("overworld_expedition"), ex, state)
        self.assertEqual(world.move_calls[0], [.5, 64, 1.5])
        self.assertGreater(state.pos[0], 3)
        self.assertIn("meadow", memo_for(state).biomes())

    def test_mine_treads_are_not_a_dry_lane_from_the_shaft_exit(self) -> None:
        for source, side_path in (("shaft", True), ("trail", True), ("trail", False)):
            with self.subTest(source=source, side_path=side_path):
                world = self._world(biome_fn=lambda pos: "meadow" if pos[0] > 4 and pos[2] > 1 else "plains")
                world.st["pos"][1] = 91
                treads = [(x, 91 - x, 0) for x in range(13)]
                world.blocks = {(x, y - 1, z): "stone" for x, y, z in treads}
                if side_path:
                    world.blocks.update({(x, 90, 1): "grass_block" for x in range(13)})
                ex, state = world.session()
                if source == "shaft":
                    memo_for(state).set_mine_shaft(treads[0], lowest_y=treads[-1][1], lowest_pos=treads[-1])
                else:
                    record_mine_trail(state, treads, scope=state.world_scope())

                skill = make("overworld_expedition")
                if side_path:
                    drive(skill, ex, state)
                    self.assertEqual(world.move_calls[0], [.5, 91, 1.5])
                    self.assertTrue(all(p[1] == 91 and p[2] == 1.5 for p in world.move_calls))
                    self.assertIn("meadow", memo_for(state).biomes())
                else:
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(skill, ex, state)
                    self.assertEqual(blocked.exception.wake_on, "cooldown")
                    self.assertEqual(ex.acts, [])

    def test_unexpected_mine_landing_blocks_retry_across_return_to_exit(self) -> None:
        world = self._world()
        world.st["pos"] = [15.5, 91, .5]
        world.blocks = {(15, 90, 0): "grass_block", (16, 90, 0): "grass_block", (17, 89, 0): "stone"}
        ex, state = world.session()
        # Mine tread reached by an unexpected pathfinder detour, in the next chunk.
        memo_for(state).set_mine_shaft((16, 92, -1), lowest_y=89, lowest_pos=(18, 89, 0),
                                      route=((16, 92, -1), (17, 91, -1), (17, 90, 0), (18, 89, 0)))
        original_move = world.move_to

        def drift(*args, **kwargs):
            return original_move(*args, **{**kwargs, "pos": (17.5, 90, .5)})

        skill = make("overworld_expedition")
        with patch.object(world, "move_to", side_effect=drift) as move:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(skill, ex, state)
        self.assertEqual(move.call_args.kwargs["pos"], (16.5, 91, .5))
        self.assertEqual(ex.acts, ["move_to"])

        planner = RulePlanner(ledger=(), registry={skill.name: type(skill)})
        planner.record_environment_block(skill, blocked.exception, state)
        world.st["pos"] = [15.5, 91, .5]  # Recovery reached the mouth, across a chunk boundary.
        state.refresh_status(ex.client, max_age_s=0)
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(skill.goal))

    def test_airborne_move_miss_settles_before_trying_side_lane(self) -> None:
        world = self._world(biome_fn=lambda pos: "meadow" if pos[0] > 3 and pos[2] > 1 else "plains")
        ex, state = world.session()
        original_move, read_status = world.move_to, world.status
        origin = list(state.pos)

        def miss_first_move(*args, **kwargs):
            if not world.move_calls:
                world.st["on_ground"] = False
                kwargs["pos"] = origin
            return original_move(*args, **kwargs)

        def observe():
            status = read_status()
            world.st["on_ground"] = True
            return status

        with (patch.object(world, "move_to", side_effect=miss_first_move),
              patch.object(world, "status", side_effect=observe)):
            drive(make("overworld_expedition"), ex, state)
        self.assertEqual(world.move_calls[:2], [origin, [.5, 64, 1.5]])
        self.assertIn("meadow", memo_for(state).biomes())

    def test_route_exhaustion_after_a_leg_finishes_without_environment_block(self) -> None:
        world = self._world()
        world.blocks = {(x, 63, 0): "grass_block" for x in range(73)}
        ex, state = world.session()
        drive(make("overworld_expedition"), ex, state)
        self.assertEqual(state.pos, [72.5, 64, .5])

    def test_first_hop_blockage_cools_down_across_chunk_boundary(self) -> None:
        world = self._world()
        world.st["pos"] = [15.5, 64, .5]
        world.blocks = {(15, 63, 0): "grass_block"}
        ex, state = world.session()
        skill = make("overworld_expedition")
        clock = _Clock()
        planner = RulePlanner(ledger=(), registry={skill.name: type(skill)}, clock=clock)

        with self.assertRaisesRegex(EnvBlocked, "远征未找到连续干地") as blocked:
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        error = blocked.exception
        self.assertEqual(error.wake_on, "cooldown")
        delay = max(45.0, skill.cooldown_s)
        self.assertEqual(error.retry_after_s, delay)
        planner.record_environment_block(skill, error, state)

        clock.advance(5.0)
        world.st["pos"] = [16.5, 64, .5]  # A short scout step into the next chunk.
        state.refresh_status(ex.client, max_age_s=0)
        planner.refresh_environment_blocks(state)
        self.assertIs(planner.environment_block(skill.goal), error)

        clock.advance(delay - 5.0)
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.goal))

    def test_route_blockage_after_short_progress_still_wakes_on_chunk_move(self) -> None:
        world = self._world()
        world.blocks = {(x, 63, 0): "grass_block" for x in range(3)}
        ex, state = world.session()

        with self.assertRaisesRegex(EnvBlocked, "远征未找到连续干地") as blocked:
            drive(make("overworld_expedition"), ex, state)

        self.assertEqual(state.pos, [2.5, 64, .5])
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")

    def test_unverified_water_has_no_walking_destination_across_it(self) -> None:
        world = self._world()
        world.blocks = {(x, 63, z): "water" if x >= 1 else name
                        for (x, _, z), name in world.blocks.items() if x <= 32 and x >= 0 and z == 0}
        world.items["oak_boat"] = 1
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(make("overworld_expedition"), ex, state)
        self.assertEqual(ex.acts, [])

    def test_rule_approaches_radar_only_village_then_dispatches_trade(self) -> None:
        world = self._world()
        world.items.update(iron_sword=1, shield=1)
        ex, state = world.session()
        memo_for(state).record_landmark("village", (85, 64, 0), meta={"radar": True})
        planner = RulePlanner(
            ledger=(GOAL_MAP["trade"], GOAL_MAP["adventuring_time"]),
            registry={name: REGISTRY[name] for name in ("overworld_expedition", "trade_villager")},
        )
        outbound = planner.choose(state).skill
        self.assertEqual((outbound.name, outbound.args["destination"]), ("overworld_expedition", "village"))
        drive(outbound, ex, state)
        self.assertGreater(state.pos[0], 50)
        self.assertEqual(planner.choose(state).skill.name, "trade_villager")

    def test_goal_requires_iron_and_stops_at_live_dusk_boundary(self) -> None:
        world = self._world()
        world.items.pop("iron_pickaxe")
        ex, state = world.session()
        goal = GOAL_MAP["adventuring_time"]
        self.assertEqual(rank_actionable_goals(state, (goal,)), [])
        world.items["iron_pickaxe"] = 1
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        self.assertEqual(rank_actionable_goals(state, (goal,))[0].step_goal, goal)
        skill = make("overworld_expedition")
        self.assertFalse(skill.step(ex, state))
        world.st["time_of_day"] = 11000
        self.assertTrue(skill.step(ex, state))
        self.assertEqual(ex.acts, ["move_to"])


class SurveyIslandSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        reset_all_voxel_caches()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_all_world_memos()
        reset_all_voxel_caches()
        _COOLDOWN.clear()

    def _build_overworld_survey_world(self) -> _SurveyGridWorld:
        hazards = {
            (16, 63, 0): "lava",
            (16, 64, 0): "lava",
            (10, 63, 16): "water",
            (-10, 63, 0): "lava",
            (0, 63, -10): "water",
            (14, 63, 14): "amethyst_block",
            (15, 63, 14): "calcite",
            (-14, 63, 14): "moss_block",
            (-15, 63, 14): "azalea",
            (-14, 63, -14): "hay_block",
            (-15, 63, -14): "bell",
        }
        blocks = _flat_ground("grass_block", y=63, extent=36, hazards=hazards)

        def biome_at(pos: list[float]) -> str:
            if pos[0] >= 8.0:
                return "forest"
            if pos[0] <= -4.0:
                return "meadow"
            return "plains"

        return _SurveyGridWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            dimension="overworld",
            biome_fn=biome_at,
        )

    def test_nether_alias_prefetches_and_checks_lava_cliffs_and_overhead(self) -> None:
        for dim in ("nether", "the_nether"):
            cells = set(_stand_cells(0, 64, 0, dim))
            for hazard, safe in (
                ({}, True),
                ({(1, 63, 0): "lava"}, False),
                ({(1, 65, 0): "flowing_lava"}, False),
                ({(1, 64, 0): ""}, False),
                ({(0, 66, 0): "flowing_lava"}, False),
                ({(0, 66, 0): ""}, False),
                ({(1, 63, 0): "air", (-1, 63, 0): "air", (0, 63, 1): "air"}, False),
            ):
                with self.subTest(dim=dim, hazard=hazard):
                    blocks = _flat_ground("netherrack", extent=1, hazards=hazard)
                    names = {cell: blocks.get(cell, "air") for cell in cells}
                    self.assertEqual(
                        _is_nether_safe_waypoint(lambda cell, _: names[cell], 0, 64, 0, dim), safe,
                    )

    def _sealed_nether_world(self, *, waypoint_beyond_wall=False):
        # Eastward exit crosses the x=32 survey-grid boundary, four cuts from the room.
        class SealedRoom(_SurveyGridWorld):
            def find_blocks(self, *args, **kwargs):
                result = super().find_blocks(*args, **kwargs)
                if self.st["pos"][0] < 33.0:
                    if isinstance(result["blocks"], dict):
                        result["blocks"].pop("nether_bricks", None)
                    else:
                        result["blocks"] = [hit for hit in result["blocks"] if hit["name"] != "nether_bricks"]
                        result["total"] = len(result["blocks"])
                return result

            def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
                dest = tuple(map(math.floor, pos))
                here = tuple(map(math.floor, self.st["pos"]))
                if math.dist(here, dest) != 1 or any(
                    (dest[0], dest[1] + dy, dest[2]) in self.blocks for dy in (0, 1)
                ):
                    self.calls.append(("blocked_move", {"pos": list(pos)}))
                    raise ApiError("path_not_found", "the Nether wall blocks the route")
                return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos,
                                       timeout=timeout, stop_on=stop_on)

        blocks = {(x, y, z): "netherrack" for x in range(26, 38)
                  for y in range(63, 69) for z in range(-2, 3)}
        for x in (28, *range(33, 37 if waypoint_beyond_wall else 36)):
            for y in (64, 65):
                del blocks[x, y, 0]
        blocks[33, 64, 1] = "nether_bricks"
        return SealedRoom(
            pos=(28.5, 64.0, 0.5), blocks=blocks, items={"iron_pickaxe": 1}, dimension="nether",
            biome_fn=lambda pos: "warped_forest" if pos[0] >= 33 else "nether_wastes",
        )

    def test_nether_sector_tunnels_through_wall_then_samples_exit(self) -> None:
        for blocked_move in (False, True):
            with self.subTest(blocked_move=blocked_move):
                world = self._sealed_nether_world(waypoint_beyond_wall=blocked_move)
                ex, state = world.session()
                drive(survey_sector(ex, state, radius=8, sector_idx=2,
                                    ring_radius=8, anchor=(44.5, 64, 0.5)), ex, state)
                cuts = [tuple(args["pos"]) for action, args in world.calls if action == "dig"]
                self.assertEqual(cuts, [(x, y, 0) for x in range(29, 33) for y in (65, 64)])
                self.assertEqual([dest[0] for dest in world.move_calls], [29.5, 30.5, 31.5, 32.5, 33.5])
                self.assertEqual(any(action == "blocked_move" for action, _ in world.calls), blocked_move)
                self.assertTrue(all(world.blocks[x, 63, 0] == "netherrack" for x in range(29, 34)))
                memo = memo_for(state)
                self.assertTrue(memo.is_grid_visited((33.5, 64, 0.5), dimension="the_nether"))
                self.assertIn("warped_forest", memo.biomes(dimension="the_nether"))
                self.assertTrue(memo.has_landmark("nether_fortress", dimension="the_nether"))

    def test_nether_sector_can_cut_from_inside_the_arrival_portal(self) -> None:
        world = self._sealed_nether_world()
        world.blocks.update({(28, 63, 0): "obsidian", (28, 64, 0): "nether_portal", (28, 65, 0): "nether_portal"})
        ex, state = world.session()

        drive(survey_sector(ex, state, radius=8), ex, state)

        self.assertEqual([dest[0] for dest in world.move_calls], [29.5, 30.5, 31.5, 32.5, 33.5])
        self.assertEqual(world.blocks[28, 63, 0], "obsidian")
        self.assertEqual(world.blocks[28, 65, 0], "nether_portal")

    def test_nether_sector_stops_before_hazardous_tunnel_faces(self) -> None:
        for cell, hazard in (
            ((31, 65, 0), "lava"),
            ((30, 64, 1), "flowing_lava"),
            ((30, 63, 1), "magma_block"),
            ((30, 65, -1), "fire"),
            ((30, 66, 1), "soul_fire"),
            ((30, 66, -1), "gravel"),
            ((30, 63, 0), "air"),
        ):
            with self.subTest(cell=cell, hazard=hazard):
                world = self._sealed_nether_world()
                world.blocks[cell] = hazard
                ex, state = world.session()
                drive(survey_sector(ex, state, radius=8), ex, state)
                cuts = [tuple(args["pos"]) for action, args in world.calls if action == "dig"]
                self.assertEqual(cuts, [(29, 65, 0), (29, 64, 0)])
                self.assertEqual(world.move_calls, [[29.5, 64.0, 0.5]])
                self.assertEqual(world.blocks[cell], hazard)

    def test_nether_tunnel_rechecks_overhead_after_opening_the_head_cell(self) -> None:
        world = self._sealed_nether_world()
        ex, state = world.session()
        dig = world.dig

        def reveal_lava(pos, **kwargs):
            result = dig(pos, **kwargs)
            world.blocks[29, 66, 0] = "lava"
            return result

        with patch.object(world, "dig", side_effect=reveal_lava):
            drive(survey_sector(ex, state, radius=8), ex, state)

        self.assertNotIn((29, 65, 0), world.blocks)
        self.assertEqual(world.blocks[29, 64, 0], "netherrack")
        self.assertEqual(world.blocks[29, 66, 0], "lava")
        self.assertFalse(world.move_calls)

    def test_nether_sector_does_not_tunnel_without_a_pick_or_while_threatened(self) -> None:
        for flags, items in (
            ({}, {"wooden_pickaxe": 1}),
            ({"on_fire": True}, {"iron_pickaxe": 1}),
            ({"in_lava": True}, {"iron_pickaxe": 1}),
            ({"nearest_hostile": {"name": "hoglin", "dist": 3}}, {"iron_pickaxe": 1}),
        ):
            with self.subTest(flags=flags, items=items):
                world = self._sealed_nether_world()
                world.st.update(flags)
                world.items = items
                ex, state = world.session()
                drive(survey_sector(ex, state, radius=8), ex, state)
                self.assertNotIn("dig", ex.acts)
                self.assertFalse(world.move_calls)

    def test_survey_sector_primitive_records_sector_biome_and_voxel_cache(self) -> None:
        world = self._build_overworld_survey_world()
        ex, state = world.session()

        steps = drive(survey_sector(ex, state, sector_idx=0, total_sectors=4, radius=32), ex, state)
        self.assertTrue(steps)
        memo = memo_for(state)
        self.assertIn(0, memo.done_sectors(dimension="overworld"))
        self.assertTrue(memo.biomes(dimension="overworld"))
        self.assertGreater(voxel_cache_for(state).stats()["ingested"], 0)

    def _terrain_session(self, *, y=69, clock=None):
        gateway = _Gateway()
        gateway.position[1] = float(y)
        gateway.blocks[(0, y - 1, 0)] = "stone"
        client = Client(Config("http://example.invalid", "", "", block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.terrain_view = type(client.terrain_view)(client, clock=_Clock() if clock is None else clock)
        state = State()
        state.refresh_status(client, max_age_s=0)
        return Executor(client, state), state, gateway

    def test_ordinary_waypoint_prunes_occluded_column_without_point_reads_or_deep_sections(self):
        ex, state, gateway = self._terrain_session()
        origin = tuple(gateway.position)
        wall, landing = (16, 0), (24, 0)
        for y in range(48, 72):
            cell = (wall[0], y, wall[1])
            gateway.blocks[cell] = "stone"
            gateway.section_names[cell] = OCCLUDED
        gateway.blocks[(landing[0], 68, landing[1])] = "stone"
        memo = memo_for(state)
        memo.record_void_edge(wall)

        self.assertEqual(
            _pick_overworld_waypoint(ex, state, origin, (wall, landing), (0, 1, -1), check_void=True),
            [24.5, 69.0, 0.5],
        )
        self.assertEqual(memo.void_edges(), [])
        self.assertFalse(gateway.reads)
        self.assertEqual({cy for _, cy, _ in gateway.sections}, {4})

    def test_expanded_waypoint_reads_opaque_support_material_but_not_buried_geometry(self):
        ex, state, gateway = self._terrain_session()
        origin = tuple(gateway.position)
        unsafe_floor, buried, safe_floor = (16, 61, 0), (16, 53, 0), (32, 61, 0)
        gateway.blocks.update({unsafe_floor: "lava", buried: "stone", safe_floor: "stone"})
        # C-658: an ordinary canopy landing should still allow the search for ground.
        gateway.blocks[(24, 68, 0)] = "oak_log"
        # Model a material change between the section snapshot and the point read.
        gateway.section_names.update({unsafe_floor: OCCLUDED, buried: OCCLUDED})

        self.assertEqual(
            _pick_overworld_waypoint(ex, state, origin, ((16, 0), (24, 0), (32, 0)), (0, 1, -1), check_void=True),
            [32.5, 62.0, 0.5],
        )
        self.assertEqual(gateway.reads, {unsafe_floor: 1})
        self.assertIn((1, 3, 0), gateway.sections)

    def test_expanded_waypoint_waits_for_section_tokens_instead_of_point_reads(self):
        clock = _Clock()
        ex, state, gateway = self._terrain_session(y=85, clock=clock)
        columns = tuple((x, 0) for x in range(16, 113, 16))
        gateway.blocks[(112, 78, 0)] = "stone"  # Landing in the last column, below the ordinary window.
        issued_at = []
        gateway.on_section = lambda: issued_at.append(clock())
        started = clock()

        with patch("mcagent.skills.terrain_view.time.sleep", side_effect=clock.advance):
            waypoint = _pick_overworld_waypoint(
                ex, state, tuple(gateway.position), columns, (0, 1, -1), check_void=True,
            )

        self.assertEqual(waypoint, [112.5, 79.0, 0.5])
        expected_sections = {(cx, cy, 0): 1 for cx in range(1, 8) for cy in (3, 4, 5)}
        expected_sections[(0, 5, 0)] = 1
        self.assertEqual(gateway.sections, expected_sections)
        self.assertEqual(sum(at < started + 1 for at in issued_at), 15)
        self.assertLessEqual(clock(), started + 1.1)
        self.assertFalse(gateway.reads)

    def test_waypoint_leaves_unobserved_sections_unknown_when_shared_wait_expires(self):
        clock = _Clock()
        ex, state, gateway = self._terrain_session(y=85, clock=clock)
        columns = tuple((x, 0) for x in range(16, 113, 16))
        # Another reader uses the current rolling window; both height stages
        # must share the next one instead of opening a third.
        ex.client.terrain_view.prefetch(
            (16 * cx, 64, 16 * cz) for cx in range(1, 6) for cz in range(1, 4)
        )
        gateway.blocks[(112, 78, 0)] = "stone"
        started = clock()

        with patch("mcagent.skills.terrain_view.time.sleep", side_effect=clock.advance):
            waypoint = _pick_overworld_waypoint(
                ex, state, tuple(gateway.position), columns, (0, 1, -1), check_void=True,
            )

        self.assertIsNone(waypoint)
        self.assertNotIn(columns[-1], memo_for(state).void_edges())
        self.assertLessEqual(clock(), started + 1.1)
        self.assertFalse(gateway.reads)

    def test_waypoint_keeps_point_read_compatibility_when_sections_are_unsupported(self):
        ex, state, gateway = self._terrain_session()
        gateway.section_errors[(1, 4, 0)] = ApiError("unknown_api", "section endpoint unavailable")
        gateway.blocks[(16, 68, 0)] = "stone"

        self.assertEqual(
            _pick_overworld_waypoint(ex, state, tuple(gateway.position), ((16, 0),), (0, 1, -1), check_void=True),
            [16.5, 69.0, 0.5],
        )

    def test_outer_land_waits_for_section_tokens_and_only_confirms_snow_and_hidden_floor(self):
        clock = _Clock()
        ex, state, gateway = self._terrain_session(y=64, clock=clock)
        ex.client.terrain_view.prefetch(
            (x, 64, z) for x in range(16, 113, 16) for z in (16, 32)
        )
        landing, snowy_floor = (0, 63, -14), (0, 63, 14)
        snow = (0, 64, 14)
        gateway.blocks.update({landing: "stone", snowy_floor: "stone"})
        gateway.section_names.update({landing: OCCLUDED, snow: "snow"})
        point_block = gateway.block_at

        def block_at(cell):
            if cell == snow:
                return {"name": "snow", "pos": list(cell), "properties": {"layers": 8}}
            return point_block(cell)

        started = clock()
        with (patch("mcagent.skills.terrain_view.time.sleep", side_effect=clock.advance),
              patch.object(gateway, "block_at", new=block_at)):
            land = sample_outer_land(ex.client, voxel_cache_for(state), tuple(gateway.position),
                                     dimension="overworld", radius=14, ground_types={"stone"})

        self.assertEqual(land, [{"name": "stone", "pos": list(landing)}])
        self.assertGreaterEqual(clock(), started + 1)
        self.assertLessEqual(clock(), started + 1.1)
        self.assertEqual(gateway.reads, {snow: 1, landing: 1})

    def test_outer_land_does_not_point_read_missing_clearance_after_wait_expires(self):
        clock = _Clock()
        ex, state, gateway = self._terrain_session(clock=clock)
        ex.client.terrain_view.prefetch(
            (16 * cx, 64, 16 * cz) for cx in range(4, 9) for cz in range(1, 4)
        )
        # The refill covers the southern column only up to Y=63; its known
        # floor and foot position do not prove head clearance at Y=64.
        landing, unverified_floor = (14, 68, 0), (0, 62, -20)
        gateway.blocks.update({landing: "stone", unverified_floor: "stone"})
        started = clock()
        with patch("mcagent.skills.terrain_view.time.sleep", side_effect=clock.advance):
            land = sample_outer_land(ex.client, voxel_cache_for(state), tuple(gateway.position),
                                     dimension="overworld", radius=26, ground_types={"stone"})

        self.assertEqual(land, [{"name": "stone", "pos": list(landing)}])
        self.assertGreaterEqual(clock(), started + 1)
        self.assertLessEqual(clock(), started + 1.1)
        self.assertIn((0, 3, -2), gateway.sections)
        self.assertNotIn((0, 4, -2), gateway.sections)
        self.assertFalse(gateway.reads)

    def test_outer_land_falls_back_to_point_reads_when_section_support_is_rejected(self):
        ex, state, gateway = self._terrain_session()
        landing, head = (14, 62, 0), (14, 64, 0)
        gateway.blocks[landing] = "stone"
        gateway.section_errors[(0, 4, 0)] = ApiError("unknown_api", "section endpoint unavailable")

        land = sample_outer_land(ex.client, voxel_cache_for(state), tuple(gateway.position),
                                 dimension="overworld", radius=14, ground_types={"stone"})

        self.assertEqual(land, [{"name": "stone", "pos": list(landing)}])
        self.assertIs(ex.client.supports("get_section"), False)
        self.assertEqual(gateway.reads[landing], 1)  # Even the partially sampled section falls back.
        self.assertEqual(gateway.reads[head], 1)

    def test_survey_island_sweeps_all_sectors_avoids_hazards_and_records_landmarks(self) -> None:
        world = self._build_overworld_survey_world()
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()

        skill = make("survey_island", {"dimension": "overworld", "sectors": 4, "radius": 32})
        self.assertTrue(skill.can_start(state))
        self.assertNotEqual(skill.verify_done(state), "")

        steps = drive(skill, ex, state)
        self.assertTrue(steps)
        self.assertIn("move_to", ex.acts)
        self.assertTrue(world.move_calls)

        hazard_cells = {(16, 63, 0), (16, 64, 0), (10, 63, 16), (-10, 63, 0), (0, 63, -10)}
        for dest in world.move_calls:
            cell = (math.floor(dest[0]), math.floor(dest[1]), math.floor(dest[2]))
            foot_cell = (cell[0], cell[1] - 1, cell[2])
            self.assertNotIn(cell, hazard_cells)
            self.assertNotIn(foot_cell, hazard_cells)

        memo = memo_for(state)
        self.assertEqual(memo.done_sectors(dimension="overworld"), {0, 1, 2, 3})
        self.assertTrue({"plains", "forest", "meadow"}.issubset(memo.biomes(dimension="overworld")))
        self.assertTrue(memo.has_landmark("amethyst_geode", dimension="overworld"))
        self.assertTrue(memo.has_landmark("lush_caves", dimension="overworld"))
        self.assertTrue(memo.has_landmark("village", dimension="overworld"))
        self.assertGreater(voxel_cache_for(state).stats()["ingested"], 0)
        self.assertEqual(skill.verify_done(state), "")

    def test_survey_skips_cached_stall_and_moves_in_another_sector(self) -> None:
        world = self._build_overworld_survey_world()
        ex, state = world.session()
        blocked, alternate = (8.5, 64, 0.5), (0.5, 64, 8.5)
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")):
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.move_to(pos=blocked)
        with patch("mcagent.skills.survey._pick_sector_waypoint", side_effect=(blocked, alternate)):
            drive(SurveyIsland(sectors=2, radius=32), ex, state)
        self.assertEqual(world.move_calls, [list(alternate)])

    def test_partial_resume_runs_only_remaining_sectors(self) -> None:
        full_world = self._build_overworld_survey_world()
        full_ex, full_state = full_world.session()
        drive(SurveyIsland(dimension="overworld", sectors=4, radius=32), full_ex, full_state)
        full_move_count = len(full_world.move_calls)
        self.assertGreaterEqual(full_move_count, 4)

        world = self._build_overworld_survey_world()
        ex, state = world.session()
        memo = memo_for(state)
        memo.mark_sector_done(0, dimension="overworld")
        memo.mark_sector_done(1, dimension="overworld")

        skill = SurveyIsland(dimension="overworld", sectors=4, radius=32)
        drive(skill, ex, state)
        self.assertEqual(memo.done_sectors(dimension="overworld"), {0, 1, 2, 3})
        self.assertGreaterEqual(len(world.move_calls), 1)
        self.assertLess(len(world.move_calls), full_move_count)
        self.assertEqual(skill.verify_done(state), "")

    def test_blocked_spiral_preserves_final_ring_until_32_horizontal_blocks_away(self) -> None:
        world = _SurveyGridWorld(items={"stone_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        for idx in range(2):
            memo.mark_sector_done(idx)
        for _ in range(8 * len(SPIRAL_RING_RADII) - 1):
            memo.advance_spiral_cursor()
        start = memo.get_spiral_cursor()
        rings_done = memo.spiral_rings_completed()
        planner = RulePlanner(ledger=())
        choice = {"skill": "survey_island", "args": {"sectors": 2}}
        seen = []
        escaped = False

        def sample_sector(*_, sector_idx, ring_radius, **__):
            seen.append((sector_idx, ring_radius))
            yield from ()
            return {"moved": False, "landmarks": ["village"] if escaped and sector_idx == 0 else []}

        with (patch.object(memo, "_clock", return_value=100.0),
              patch("mcagent.skills.survey.survey_sector", new=sample_sector)):
            skill = SurveyIsland(sectors=2)
            with self.assertRaisesRegex(EnvBlocked, "全部移动受阻") as failure:
                drive(skill, ex, state)
            planner.record_environment_block(skill, failure.exception, state)
            self.assertEqual(memo.get_spiral_cursor(), start)
            self.assertEqual(memo.spiral_rings_completed(), rings_done)
            self.assertFalse(memo.is_island_survey_exhausted())
            self.assertFalse(SurveyIsland(sectors=2).can_start(state))
            self.assertFalse(validate_choice(choice, state)[0])

            x, y, z = world.st["pos"]
            for dx, dy, dz in ((0, 40, 0), (10, 0, 0), (0, 0, 31.99)):
                with self.subTest(displacement=(dx, dy, dz)):
                    world.st["pos"] = [x + dx, y + dy, z + dz]
                    state.set_status(world.status())
                    self.assertTrue(memo.is_survey_spiral_blocked(state.pos, dimension="overworld"))
                    planner.refresh_environment_blocks(state)
                    self.assertIsNotNone(planner.environment_block(skill.goal))
                    self.assertFalse(SurveyIsland(sectors=2).can_start(state))

            world.st["pos"] = [x, y, z + 32]
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.environment_block(skill.goal))
            retry = SurveyIsland(sectors=2)
            self.assertTrue(retry.can_start(state))
            ok, errors = validate_choice(choice, state)
            self.assertTrue(ok, errors)

            escaped = True
            drive(retry, ex, state)
            self.assertEqual(seen, [(7, start["radius"]), (0, start["radius"])] * 2)
            self.assertEqual(memo.get_spiral_cursor()["sector"], 1)
            self.assertTrue(memo.is_island_survey_exhausted())

    def test_blocked_spiral_backs_off_on_same_site_retry(self) -> None:
        world = _SurveyGridWorld(items={"stone_pickaxe": 1})
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        for idx in range(2):
            memo.mark_sector_done(idx)
        planner = RulePlanner(
            registry={cls.name: cls for cls in (SurveyIsland, ScoutIsland)}, ledger=(),
        )

        start = memo.get_spiral_cursor()
        with patch.object(memo, "_clock", return_value=100.0) as clock:
            skill = planner.choose(state).skill
            self.assertIsInstance(skill, SurveyIsland)
            with self.assertRaisesRegex(EnvBlocked, "全部移动受阻") as failure:
                drive(skill, ex, state)
            self.assertEqual(failure.exception.wake_on, "survey_spiral_ready")
            planner.record_environment_block(skill, failure.exception, state)
            self.assertEqual(memo.get_spiral_cursor(), start)
            world.st["pos"][0] += 10
            state.set_status(world.status())
            for now in (101.0, 130.0, 159.0):
                with self.subTest(now=now):
                    clock.return_value = now
                    self.assertIsInstance(planner.choose(state).skill, ScoutIsland)
            clock.return_value = 219.99
            planner.refresh_environment_blocks(state)
            self.assertIsNotNone(planner.environment_block(skill.goal))
            self.assertFalse(SurveyIsland(sectors=2).can_start(state))
            clock.return_value = 220.0
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.environment_block(skill.goal))
            retry = SurveyIsland(sectors=2)
            self.assertTrue(retry.can_start(state))
            with self.assertRaisesRegex(EnvBlocked, "全部移动受阻") as failure:
                drive(retry, ex, state)
            self.assertEqual(memo.get_spiral_cursor(), {**start, "sector": start["sector"] + 1})
            planner.record_environment_block(retry, failure.exception, state)
            clock.return_value = 459.99
            planner.refresh_environment_blocks(state)
            self.assertIsNotNone(planner.environment_block(retry.goal))
            self.assertFalse(SurveyIsland(sectors=2).can_start(state))
            clock.return_value = 460.0
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.environment_block(retry.goal))
            self.assertIsInstance(planner.choose(state).skill, SurveyIsland)

    def test_blocked_cursor_retry_survives_moving_away_and_blocks_are_dimension_local(self) -> None:
        world = _SurveyGridWorld(items={"stone_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        for idx in range(2):
            memo.mark_sector_done(idx)
        planner = RulePlanner(ledger=())
        start = memo.get_spiral_cursor()

        with patch.object(memo, "_clock", return_value=100.0):
            skill = SurveyIsland(sectors=2)
            with self.assertRaises(EnvBlocked) as failure:
                drive(skill, ex, state)
            planner.record_environment_block(skill, failure.exception, state)
            world.st["pos"][0] += 32
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.environment_block(skill.goal))

            retry = SurveyIsland(sectors=2)
            self.assertTrue(retry.can_start(state))
            with self.assertRaises(EnvBlocked) as failure:
                drive(retry, ex, state)
            planner.record_environment_block(retry, failure.exception, state)
            self.assertEqual(memo.get_spiral_cursor(), {**start, "sector": start["sector"] + 1})
            self.assertTrue(memo.is_survey_spiral_blocked(state.pos, dimension="overworld"))

            world.st["dimension"] = "the_nether"
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.environment_block(retry.goal))
            self.assertFalse(memo.is_survey_spiral_blocked(state.pos, dimension="the_nether"))
            self.assertTrue(SurveyIsland(dimension="the_nether", sectors=2).can_start(state))

    def test_dimension_mismatch_blocks_can_start_and_raises_replan(self) -> None:
        nether_world = _SurveyGridWorld(
            blocks=_flat_ground("netherrack"),
            dimension="the_nether",
            biome="nether_wastes",
        )
        ex, state = nether_world.session()
        skill = SurveyIsland(dimension="overworld", sectors=4, radius=32)
        self.assertFalse(skill.can_start(state))
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

    def test_completed_sectors_disable_can_start_to_prevent_spam_loop(self) -> None:
        # 复现 T4-P2 local-target 缺陷：全扇区体检完成后 can_start 若仍为 True 会触发 0 步空转刷屏。
        world = self._build_overworld_survey_world()
        world.items["oak_log"] = 2
        ex, state = world.session()
        state.refresh_inventory(ex.client)
        skill = SurveyIsland(dimension="overworld", sectors=2, radius=32)
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertFalse(skill.can_start(state))
        # 扩大扇区数后仍可继续扫描剩余扇区
        wider = SurveyIsland(dimension="overworld", sectors=4, radius=32)
        self.assertTrue(wider.can_start(state))


class DiscoverStructureSkillTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_all_world_memos()
        reset_all_voxel_caches()
        _COOLDOWN.clear()

    def tearDown(self) -> None:
        reset_all_world_memos()
        reset_all_voxel_caches()
        _COOLDOWN.clear()

    def test_discover_stronghold_in_overworld(self) -> None:
        extra = {
            (20, 63, 0): "stone_bricks",
            (21, 63, 0): "mossy_stone_bricks",
            (22, 63, 0): "end_portal_frame",
        }
        world = _SurveyGridWorld(
            blocks=_flat_ground("grass_block", hazards=extra),
            dimension="overworld",
            biome="plains",
            items={"stone_pickaxe": 1},
        )
        ex, state = world.session()
        skill = make("discover_structure", {"structure": "stronghold", "radius": 48})
        self.assertTrue(skill.can_start(state))

        drive(skill, ex, state)
        self.assertTrue(world.move_calls)
        self.assertTrue(memo_for(state).has_landmark("stronghold", dimension="overworld"))
        self.assertLessEqual(math.hypot(world.st["pos"][0] - 20.5, world.st["pos"][2] - 0.5), 10.0)
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_trial_chambers_in_overworld(self) -> None:
        extra = {
            (0, 63, 20): "trial_spawner",
            (1, 63, 20): "vault",
        }
        world = _SurveyGridWorld(
            blocks=_flat_ground("grass_block", hazards=extra),
            dimension="overworld",
            biome="plains",
            items={"stone_pickaxe": 1},
        )
        ex, state = world.session()
        skill = DiscoverStructure(structure="trial_chambers", radius=48)
        self.assertTrue(skill.can_start(state))

        drive(skill, ex, state)
        self.assertTrue(world.move_calls)
        self.assertTrue(memo_for(state).has_landmark("trial_chambers", dimension="overworld"))
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_uses_safe_hops_for_trial_chambers_recorded_beyond_local_scan(self) -> None:
        blocks = {(x, 63, z): "grass_block" for x in range(100) for z in range(-2, 3)}
        blocks[96, 63, 0] = "trial_spawner"
        world = _SurveyGridWorld(blocks=blocks, dimension="overworld", biome="plains",
                                 items={"iron_pickaxe": 1, "shield": 1})
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", (96, 63, 0))
        skill = DiscoverStructure(structure="trial_chambers", radius=48)
        start = tuple(state.pos)
        drive(skill, ex, state)
        self.assertGreaterEqual(len(world.move_calls), 4)
        for a, b in zip([start, *world.move_calls], world.move_calls):
            self.assertLessEqual(math.dist(a, b), 28)
        self.assertLessEqual(math.dist(state.pos, (96.5, 64, 0.5)), 2)
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_trial_chambers_from_deeper_mine_cools_unconnected_anchor(self) -> None:
        structure = "trial_chambers"
        target = (180, -31, 0)
        shaft = ((-1, -39, 0), (0, -40, 0))
        world = _SurveyGridWorld(pos=(0.5, -40.0, 0.5), items={"iron_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(shaft[0], lowest_pos=shaft[-1], route=shaft)
        memo.record_landmark(structure, target)
        now = 1000.0

        with (patch("time.monotonic", side_effect=lambda: now),
              patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor",
                    side_effect=AssertionError("井下不得回落到地表寻路"))):
            for delay in (90.0, 83.0):
                skill = DiscoverStructure(structure=structure, radius=48)
                with self.assertRaises(EnvBlocked) as caught:
                    drive(skill, ex, state)
                error = caught.exception
                self.assertNotIsInstance(error, BuriedRouteBlocked)
                self.assertEqual(error.missing_predicate, f"buried_access:{structure}")
                self.assertEqual((error.wake_on, error.retry_after_s), ("cooldown", delay))
                self.assertEqual(buried_access_retry_remaining(state, "overworld", structure, target), delay)
                self.assertNotEqual(skill.verify_done(state), "")
                now += 7
        self.assertEqual(ex.acts, [])

    def test_discover_trial_chambers_reuses_available_access_while_nearer_anchor_cools(self) -> None:
        structure = "trial_chambers"
        blocked, reachable = (12, -31, 0), (0, -40, 16)
        route = [(0, -40, z) for z in range(16)]
        blocks = {(x, -41, z): "deepslate" for x in range(-1, 2) for z in range(-1, 17)}
        blocks[0, -38, 0] = "deepslate"
        world = _SurveyGridWorld(pos=(0.5, -40.0, 0.5), blocks=blocks, items={"iron_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark(structure, blocked)
        with patch("time.monotonic", return_value=1000.0):
            with self.assertRaises(EnvBlocked) as caught:
                drive(DiscoverStructure(structure=structure, radius=48), ex, state)
            self.assertEqual(caught.exception.missing_predicate, f"buried_access:{structure}")
            memo.record_landmark(structure, reachable, meta={"access_route": route, "access_complete": True})
            skill = DiscoverStructure(structure=structure, radius=48)
            drive(skill, ex, state)
        self.assertEqual(tuple(state.pos), (0.5, -40, 15.5))
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_nether_fortress_in_nether(self) -> None:
        extra = {
            (18, 63, 0): "nether_bricks",
            (19, 63, 0): "nether_wart",
        }
        world = _SurveyGridWorld(
            blocks=_flat_ground("netherrack", hazards=extra),
            dimension="the_nether",
            biome="nether_wastes",
        )
        ex, state = world.session()
        skill = DiscoverStructure(structure="nether_fortress", radius=48)
        self.assertTrue(skill.can_start(state))

        drive(skill, ex, state)
        self.assertTrue(world.move_calls)
        self.assertTrue(memo_for(state).has_landmark("nether_fortress", dimension="the_nether"))
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_bastion_remnant_in_nether(self) -> None:
        extra = {
            (-18, 63, 0): "polished_blackstone_bricks",
            (-19, 63, 0): "gilded_blackstone",
        }
        world = _SurveyGridWorld(
            blocks=_flat_ground("netherrack", hazards=extra),
            dimension="the_nether",
            biome="nether_wastes",
        )
        ex, state = world.session()
        skill = DiscoverStructure(structure="bastion_remnant", radius=48)
        self.assertTrue(skill.can_start(state))

        drive(skill, ex, state)
        self.assertTrue(world.move_calls)
        self.assertTrue(memo_for(state).has_landmark("bastion_remnant", dimension="the_nether"))
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_nether_biomes_finds_new_biome(self) -> None:
        def nether_biome_at(pos: list[float]) -> str:
            return "crimson_forest" if math.hypot(pos[0], pos[2]) >= 8.0 else "nether_wastes"

        world = _SurveyGridWorld(
            blocks=_flat_ground("netherrack"),
            dimension="the_nether",
            biome_fn=nether_biome_at,
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_biome("nether_wastes", dimension="the_nether")

        skill = DiscoverStructure(structure="nether_biomes", radius=32)
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)

        self.assertTrue(world.move_calls)
        self.assertIn("crimson_forest", memo.biomes(dimension="the_nether"))
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_nether_biomes_already_all_five_completes_without_moving(self) -> None:
        self.assertEqual(
            NETHER_BIOMES,
            frozenset({"nether_wastes", "soul_sand_valley", "crimson_forest", "warped_forest", "basalt_deltas"}),
        )
        world = _SurveyGridWorld(
            blocks=_flat_ground("netherrack"),
            dimension="the_nether",
            biome="nether_wastes",
        )
        ex, state = world.session()
        memo = memo_for(state)
        for biome in NETHER_BIOMES:
            memo.record_biome(biome, dimension="the_nether")

        skill = DiscoverStructure(structure="nether_biomes", radius=32)
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)

        self.assertEqual(world.move_calls, [])
        self.assertEqual(ex.acts, [])
        self.assertEqual(skill.verify_done(state), "")

    def test_discover_nether_biomes_no_new_biome_raises_env_blocked(self) -> None:
        world = _SurveyGridWorld(
            blocks=_flat_ground("netherrack"),
            dimension="the_nether",
            biome="nether_wastes",
        )
        ex, state = world.session()
        memo_for(state).record_biome("nether_wastes", dimension="the_nether")

        skill = DiscoverStructure(structure="nether_biomes", radius=32)
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        self.assertEqual(caught.exception.wake_on, "chunk_moved")

    def test_dimension_guards_for_nether_and_overworld_structures(self) -> None:
        overworld = _SurveyGridWorld(blocks=_flat_ground("grass_block"), dimension="overworld")
        for struct in ("nether_fortress", "bastion_remnant", "nether_biomes"):
            with self.subTest(dimension="overworld", structure=struct):
                ex, state = overworld.session()
                skill = DiscoverStructure(structure=struct, radius=32)
                self.assertFalse(skill.can_start(state))
                with self.assertRaises(Replan):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, [])

        nether = _SurveyGridWorld(blocks=_flat_ground("netherrack"), dimension="the_nether")
        for struct in ("stronghold", "trial_chambers"):
            with self.subTest(dimension="the_nether", structure=struct):
                ex, state = nether.session()
                skill = DiscoverStructure(structure=struct, radius=32)
                self.assertFalse(skill.can_start(state))
                with self.assertRaises(Replan):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, [])

    def test_missing_structure_in_all_sectors_raises_env_blocked(self) -> None:
        overworld = _SurveyGridWorld(blocks=_flat_ground("grass_block"), dimension="overworld")
        ex_ow, st_ow = overworld.session()
        with self.assertRaises(EnvBlocked) as caught_ow:
            drive(DiscoverStructure(structure="stronghold", radius=32), ex_ow, st_ow)
        self.assertEqual(caught_ow.exception.wake_on, "chunk_moved")

        nether = _SurveyGridWorld(blocks=_flat_ground("netherrack"), dimension="the_nether", biome="nether_wastes")
        ex_ne, st_ne = nether.session()
        with self.assertRaises(EnvBlocked) as caught_ne:
            drive(DiscoverStructure(structure="nether_fortress", radius=32), ex_ne, st_ne)
        self.assertEqual(caught_ne.exception.wake_on, "chunk_moved")

    def test_discover_stronghold_ender_eye_triangulation_end_to_end_and_fallback(self) -> None:
        target_x, target_z = 110.5, 80.5

        class _EnderEyeWorld(_SurveyGridWorld):
            def __init__(self, *, parallel: bool = False, **kw: Any) -> None:
                super().__init__(**kw)
                self.parallel = parallel
                self.eye_throws: list[tuple[float, float, float]] = []

            def get_block(self, pos) -> dict:
                cell = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
                if cell in self.blocks:
                    return {"name": self.blocks[cell]}
                return {"name": "grass_block" if cell[1] == 63 else "air"}

            def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None) -> dict:
                self.calls.append(("use_item", {"item": item, "target": target}))
                self._need(item)
                self.items[item] -= 1
                px, _, pz = self.st["pos"]
                yaw = 0.0 if self.parallel else math.degrees(math.atan2(-(target_x - px), target_z - pz))
                self.eye_throws.append((px, pz, yaw))
                return {"used": item, "thrown": True, "bearing_deg": yaw}

        # Case 1: >=2 ender_eye + distant stronghold (outside 48-block radius) -> triangulates & finds stronghold
        stronghold_blocks = {
            (110, 63, 80): "end_portal_frame",
            (111, 63, 80): "stone_bricks",
        }
        w_ok = _EnderEyeWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=stronghold_blocks,
            items={"ender_eye": 3, "stone_pickaxe": 1},
            dimension="overworld",
            biome="plains",
        )
        ex_ok, st_ok = w_ok.session()
        skill_ok = DiscoverStructure(structure="stronghold", radius=48)
        drive(skill_ok, ex_ok, st_ok)

        self.assertEqual(len(w_ok.eye_throws), 2)
        baseline = math.hypot(
            w_ok.eye_throws[1][0] - w_ok.eye_throws[0][0],
            w_ok.eye_throws[1][1] - w_ok.eye_throws[0][1],
        )
        self.assertGreaterEqual(baseline, 16.0)
        self.assertTrue(memo_for(st_ok).has_landmark("stronghold", dimension="overworld"))
        self.assertLessEqual(math.hypot(w_ok.st["pos"][0] - target_x, w_ok.st["pos"][2] - target_z), 10.0)
        self.assertEqual(skill_ok.verify_done(st_ok), "")

        # Case 2: parallel bearings -> resolve_eye_bearings returns None -> gracefully falls back to sector scan
        w_par = _EnderEyeWorld(
            pos=(0.5, 64.0, 0.5),
            blocks={},
            items={"ender_eye": 2, "stone_pickaxe": 1},
            dimension="overworld",
            biome="plains",
            parallel=True,
        )
        ex_par, st_par = w_par.session()
        with self.assertRaises(EnvBlocked) as caught:
            drive(DiscoverStructure(structure="stronghold", radius=32), ex_par, st_par)
        self.assertEqual(caught.exception.missing_predicate, "structure:stronghold")
        self.assertEqual(len(w_par.eye_throws), 2)
        self.assertGreaterEqual(len(w_par.move_calls), 2)

    def test_discover_nether_biomes_multi_round_spiral_no_repeat_and_avoids_hazards(self) -> None:
        # Procedural Nether terrain: lava sea at +X dist=48 (x in [44,54]), magma patch at +Z dist=48,
        # sheer cliff at -X dist=48, and warped_forest far out in ring 1 (r >= 85) so Round 1 & 2 must advance spiral cursor!
        lava_zone = {(x, 63, z) for x in range(44, 55) for z in range(-6, 7)}
        magma_zone = {(x, 63, z) for x in range(-6, 7) for z in range(44, 55)}
        cliff_zone = {(x, 63, z) for x in range(-54, -43) for z in range(-6, 7)}

        class _LargeNetherWorld(_SurveyGridWorld):
            def get_block(self, pos) -> dict:
                cell = (math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2]))
                if cell in self.blocks:
                    return {"name": self.blocks[cell]}
                if (cell[0], 63, cell[2]) in lava_zone:
                    return {"name": "lava" if cell[1] == 63 else "air"}
                if (cell[0], 63, cell[2]) in magma_zone:
                    return {"name": "magma_block" if cell[1] == 63 else "air"}
                if (cell[0], 63, cell[2]) in cliff_zone:
                    return {"name": "air"}
                return {"name": "netherrack" if cell[1] == 63 else "air"}

        def biome_by_pos(pos: list[float]) -> str:
            return "warped_forest" if math.hypot(pos[0], pos[2]) >= 85.0 else "nether_wastes"

        world = _LargeNetherWorld(
            pos=(0.5, 64.0, 0.5),
            blocks={},
            dimension="the_nether",
            biome_fn=biome_by_pos,
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_biome("nether_wastes", pos=world.st["pos"], dimension="the_nether")

        # Round 1: sweeps ring 0 sectors 0..3 -> raises EnvBlocked, advances cursor to sector 4
        with self.assertRaises(EnvBlocked):
            drive(DiscoverStructure(structure="nether_biomes", radius=48), ex, state)
        cur_after_r1 = memo.get_spiral_cursor(dimension="the_nether")
        self.assertEqual((cur_after_r1["ring"], cur_after_r1["sector"]), (0, 4))
        self.assertTrue(memo.void_edges(dimension="the_nether"))

        # Round 2: sweeps ring 0 sectors 4..7 (does NOT repeat 0..3) -> advances cursor to ring 1 (radius=96)
        moves_before_r2 = len(world.move_calls)
        with self.assertRaises(EnvBlocked):
            drive(DiscoverStructure(structure="nether_biomes", radius=48), ex, state)
        cur_after_r2 = memo.get_spiral_cursor(dimension="the_nether")
        self.assertEqual((cur_after_r2["ring"], cur_after_r2["sector"]), (1, 0))
        self.assertGreater(len(world.move_calls), moves_before_r2)

        # Round 3: ring 1 (radius=96) reaches >= 85 blocks and discovers warped_forest!
        skill_r3 = DiscoverStructure(structure="nether_biomes", radius=48)
        drive(skill_r3, ex, state)
        self.assertIn("warped_forest", memo.biomes(dimension="the_nether"))
        self.assertEqual(skill_r3.verify_done(state), "")

        # Verify no waypoint ever landed on or directly adjacent to lava / magma / cliff
        for dest in world.move_calls:
            wx, wy, wz = math.floor(dest[0]), math.floor(dest[1]), math.floor(dest[2])
            self.assertEqual(world.get_block([wx, wy - 1, wz])["name"], "netherrack")
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = world.get_block([wx + dx, wy - 1, wz + dz])["name"]
                self.assertNotIn(nb, ("lava", "flowing_lava", "magma_block"))


if __name__ == "__main__":
    unittest.main()
