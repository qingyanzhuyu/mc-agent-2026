"""Area 4 skill decisions against v1.3.27 sections and the legacy cell endpoint."""

from collections import Counter
import unittest

from mcagent.client import ApiError, Client, Config
from mcagent.runtime import Executor, State
from mcagent.skills.combat_eval import evaluate_evasion_feasibility
from mcagent.skills.end_rush import _plan_gap_toward
from mcagent.skills.items import SkillTerrain, standing_cells
from mcagent.skills.site_terrain import find_beacon_site, find_sniffer_place_site
from mcagent.skills.survival import _stand_for
from mcagent.skills.t2_overworld import SummonIronGolem
from mcagent.skills.t4_strider_and_trident import _find_lava_start

from test_terrain_view import _Clock, _Gateway


class _Scene(_Gateway):
    def __init__(self, blocks, force_cells=False):
        super().__init__()
        self.position = [5.5, 70, 5.5]
        self.motion["on_ground"] = True
        self.blocks.update(blocks)
        self.force_cells = force_cells

    def section_at(self, section):
        if self.force_cells:
            raise ApiError(self.force_cells, "section unavailable")
        return super().section_at(section)

    def block_at(self, cell):
        if self.name_at(cell) in ("snow", "short_grass", "magma_block", "glass"):
            return {"name": self.name_at(cell), "pos": list(cell), "diggable": True,
                    "properties": self.properties.get(cell, {}), "harvest_tool_ok": True}
        return super().block_at(cell)


class Area4TerrainTests(unittest.TestCase):
    def scene(self, blocks, *, force_cells=False):
        scene = _Scene(blocks, force_cells=force_cells)
        client = Client(Config("http://example.invalid", "", "", max_rps=100000), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = scene
        client.terrain_view = type(client.terrain_view)(client, clock=_Clock())
        state = State()
        ex = Executor(client, state)
        status = state.refresh_status(client, max_age_s=0)
        return ex, state, status, scene

    def test_archaeology_placement_search_matches_cell_endpoint(self):
        blocks = {(6, 69, 5): "lava", (5, 69, 6): "stone", (4, 69, 5): "stone",
                  (5, 71, 6): "stone", (5, 69, 4): "water"}
        legacy, _, st, legacy_gateway = self.scene(blocks, force_cells="unknown_api")
        fast, _, _, gateway = self.scene(blocks)
        expected = find_sniffer_place_site(legacy, st, radius=2, need_two_air=True)
        self.assertEqual(expected, (4, 70, 5))
        self.assertEqual(find_sniffer_place_site(fast, st, radius=2, need_two_air=True), expected)
        self.assertEqual(gateway.sections, {(0, 4, 0): 1})
        self.assertFalse(gateway.reads)
        self.assertLessEqual(sum(gateway.reads.values()) * 5, sum(legacy_gateway.reads.values()))
        self.assertEqual(legacy_gateway.sections, {(0, 4, 0): 1})

    def test_combat_counts_dry_escapes_at_different_heights(self):
        blocks = {(6, 69, 5): "magma_block", (4, 69, 5): "water",
                  (5, 70, 6): "stone", (5, 68, 4): "stone"}
        legacy, legacy_state, _, legacy_gateway = self.scene(blocks, force_cells="not_loaded")
        fast, state, _, gateway = self.scene(blocks)
        expected = evaluate_evasion_feasibility(legacy, legacy_state, [])
        self.assertEqual(expected.open_dirs, 2)
        self.assertEqual(legacy_gateway.sections, {(0, 4, 0): 1})
        self.assertEqual(evaluate_evasion_feasibility(fast, state, []), expected)
        self.assertEqual(gateway.sections, {(0, 4, 0): 1})
        self.assertEqual(gateway.reads, {})

    def test_survival_preserves_support_whitelist_and_covered_stands(self):
        blocks = {(5, 69, 5): "sand", (5, 70, 5): "short_grass",
                  (8, 69, 5): "stone", (7, 69, 4): "lava"}
        legacy, _, st, _ = self.scene(blocks, force_cells="unknown_api")
        fast, _, _, gateway = self.scene(blocks)
        target = (8.0, 71.0, 5.5)
        expected = _stand_for(legacy, st, target=target, reach=4)
        self.assertEqual(expected, (5.5, 70, 5.5))
        self.assertEqual(_stand_for(fast, st, target=target, reach=4), expected)
        self.assertEqual(gateway.reads, {})

    def test_golem_t_shape_picks_only_open_three_by_three_site(self):
        blocks = {(x, 69, z): "stone" for x in range(4, 7) for z in range(3, 7)}
        blocks.update({(3, 69, z): "stone" for z in range(4, 7)})
        blocks[(3, 72, 6)] = "stone"  # Outside the T but obstructs the nearer footprint.
        legacy, legacy_state, _, _ = self.scene(blocks, force_cells="unknown_api")
        fast, state, _, gateway = self.scene(blocks)
        skill = SummonIronGolem()
        expected = ((5, 70, 4), (5, 71, 4), (6, 71, 4), (4, 71, 4), (5, 72, 4))
        self.assertEqual(skill._find_t_shape(legacy, legacy_state), expected)
        self.assertEqual(skill._find_t_shape(fast, state), expected)
        self.assertEqual(gateway.sections, {(0, 4, 0): 1})
        self.assertFalse(gateway.reads)

    def test_strider_keeps_lava_level_check(self):
        flowing, source = (5, 70, 5), (6, 70, 5)
        blocks = {flowing: "lava", source: "lava"}
        for section_error in ("unknown_api", False):
            with self.subTest(section_error=section_error):
                ex, _, st, gateway = self.scene(blocks, force_cells=section_error)
                gateway.properties[source] = {"level": 0}
                self.assertEqual(_find_lava_start(ex, st["pos"]), source)
                if not section_error:
                    self.assertEqual(gateway.reads, Counter({flowing: 1, source: 1}))

    def test_end_bridge_stops_on_far_bank_across_section_boundary(self):
        blocks = {(x, 69, 5): "stone" for x in (*range(6, 15), 18)}
        legacy, _, st, _ = self.scene(blocks, force_cells="unknown_api")
        fast, _, _, gateway = self.scene(blocks)
        expected = ((14, 70, 5), [(15, 69, 5), (16, 69, 5), (17, 69, 5)])
        self.assertEqual(_plan_gap_toward(legacy, st, (19, 70, 5)), expected)
        self.assertEqual(_plan_gap_toward(fast, st, (19, 70, 5)), expected)
        self.assertEqual(gateway.sections, {(0, 4, 0): 1, (1, 4, 0): 1})
        self.assertFalse(gateway.reads)

    def test_snow_layers_and_masked_geometry_are_not_guessed(self):
        thin, thick = (6, 70, 5), (7, 70, 5)
        thin_floor, thick_floor = (6, 69, 5), (7, 69, 5)
        blocks = {thin: "snow", thick: "snow", thin_floor: "stone", thick_floor: "stone"}
        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                ex, _, _, gateway = self.scene(blocks, force_cells="not_loaded" if fallback else False)
                gateway.properties.update({thin: {"layers": 2}, thick: {"layers": "4"}})
                gateway.section_names[thin_floor] = "occluded"
                terrain = SkillTerrain(ex, standing_cells((thin, thick)))
                self.assertTrue(terrain.is_standable(thin))
                self.assertFalse(terrain.is_standable(thick))
                if not fallback:
                    self.assertEqual(gateway.reads, Counter({thin: 1, thick: 1}))
                    self.assertEqual(terrain.name(thin_floor), "stone")
                    self.assertEqual(gateway.reads[thin_floor], 1)
                self.assertEqual(gateway.sections, {(0, 4, 0): 1})

    def test_beacon_checks_exact_transparency_of_masked_overhead_block(self):
        roof = (7, 76, 5)
        blocks = {(7, 69, 5): "stone", (3, 69, 5): "stone", roof: "glass"}
        legacy, _, st, _ = self.scene(blocks, force_cells="unknown_api")
        fast, _, _, gateway = self.scene(blocks)
        gateway.section_names[roof] = "occluded"
        expected = find_beacon_site(legacy, st, unbreakable={"bedrock"})
        self.assertEqual(expected, ((7, 70, 5), []))
        self.assertEqual(find_beacon_site(fast, st, unbreakable={"bedrock"}), expected)
        self.assertEqual(gateway.reads[roof], 1)
