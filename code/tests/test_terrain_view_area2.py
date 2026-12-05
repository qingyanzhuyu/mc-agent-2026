"""Compare mine decisions on v1.3.27 section evidence and the single-cell API."""
from collections import Counter
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.runtime import Executor, State
from mcagent.skills.diamond_site import _safe_excavation, _standing
from mcagent.skills.iron import _prospect_columns
from mcagent.skills.iron_lava import _observed_route
from mcagent.skills.mine_exit_steps import cut_pillar_landings
from mcagent.skills.mine_return import (
    _has_solid_mine_ceiling, _natural_mine_roof, _surface_reached, has_open_mine_ceiling,
)
from mcagent.skills.mining import dry_footing, mine_step, safe_mine_column
from mcagent.skills.mining_terrain import MINING_PROBE_MAX_AGE_S, mining_blocks, section_mining_blocks
from mcagent.skills.ore_ledger import (
    _check_dry_edge, _dry_edge, _edge_geometry, _exposed_neighbors, _ore_evidence, _pickup_site,
    _reach, mine_reachable_ores_and_record,
)
from mcagent.skills.testing import CountingExecutor, drive
from test_terrain_view import _Clock, _Gateway


class _MiningGateway(_Gateway):
    def block_at(self, cell):
        name = self.name_at(cell)
        if name in ("oak_slab", "diamond_ore", "deepslate", "grass_block", "leaf_litter",
                    "deepslate_redstone_ore", "oak_stairs", "chest", "snow", "sculk_vein"):
            return {"name": name, "pos": list(cell), "diggable": True,
                    "properties": self.properties.get(cell, {})}
        return super().block_at(cell)


class _MiningActionsGateway(_MiningGateway):
    def __call__(self, path, body=None, method="POST", timeout=30):
        if path == "inventory":
            pick = {"name": "stone_pickaxe", "count": 1}
            return {"items": [pick], "held": pick}
        if path == "move_to":
            self.position = [body[axis] for axis in ("x", "y", "z")]
            return {"reached": True, "pos": self.position}
        return super().__call__(path, body, method, timeout)


class TerrainViewMiningTests(unittest.TestCase):
    def paths(self, gateway):
        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        client.status()
        single = SimpleNamespace(get_block=lambda pos: gateway.block_at(tuple(pos)))
        return SimpleNamespace(client=client), SimpleNamespace(client=single)

    def test_mining_snapshot_skips_point_reads_for_irrelevant_states(self):
        gateway = _MiningGateway()
        names = {(5, -20, 5): "deepslate", (6, -20, 5): "deepslate_redstone_ore",
                 (5, 64, 5): "grass_block", (5, 65, 5): "leaf_litter", (6, 64, 5): "stone"}
        gateway.blocks.update(names)
        section, _ = self.paths(gateway)
        with (patch.object(section.client, "get_block", wraps=section.client.get_block) as get_block,
              patch.object(section.client, "get_blocks_batch", wraps=section.client.get_blocks_batch) as batch):
            blocks = mining_blocks(section, names, need_props=True)

        self.assertEqual({cell: block["name"] for cell, block in blocks.items()}, names)
        self.assertEqual(gateway.sections, {(0, -2, 0): 1, (0, 4, 0): 1})
        self.assertFalse(gateway.reads)
        get_block.assert_not_called()
        batch.assert_not_called()
        for cell, name in names.items():
            if name != "stone":
                self.assertNotIn("properties", blocks[cell])

    def test_mining_snapshot_trusts_explicit_occluded_cell_as_solid_without_point_read(self):
        gateway = _MiningGateway()
        layout = {
            (5, 65, 5): ("water", {"level": 7}),
            (6, 65, 5): ("lava", {"level": 3}),
            (7, 65, 5): ("oak_stairs", {"waterlogged": True}),
            (8, 65, 5): ("chest", {"waterlogged": True}),
            (9, 65, 5): ("oak_slab", {"waterlogged": False, "type": "top"}),
            (10, 65, 5): ("snow", {"layers": 3}),
            (11, 65, 5): ("sculk_vein", {"waterlogged": True}),
            (12, 65, 5): ("bedrock", {}),
        }
        for cell, (name, properties) in layout.items():
            gateway.blocks[cell] = name
            gateway.properties[cell] = properties
        hidden = (12, 65, 5)
        gateway.section_names[hidden] = "occluded"
        section, _ = self.paths(gateway)

        blocks = mining_blocks(section, layout, need_props=True, opaque={hidden})

        # A caller that marks a cell as geometry-only gets the anonymous solid marker;
        # safety-state cells outside that opt-in still take the single-cell read.
        self.assertEqual(blocks[hidden], {"name": "occluded"})
        for cell, (name, properties) in layout.items():
            if cell != hidden:
                self.assertEqual((blocks[cell]["name"], blocks[cell]["properties"]), (name, properties))
        self.assertEqual(gateway.sections, {(0, 4, 0): 1})
        self.assertEqual(gateway.reads, Counter(layout.keys() - {hidden}))

    def test_mining_snapshot_respects_explicit_property_predicate(self):
        gateway = _MiningGateway()
        grass, log = (5, 65, 5), (6, 65, 5)
        gateway.blocks.update({grass: "grass_block", log: "oak_log"})
        gateway.properties[grass] = {"snowy": True}
        section, _ = self.paths(gateway)

        blocks = mining_blocks(section, (grass, log), need_props=lambda name: name == "grass_block")

        self.assertEqual(blocks[grass]["properties"], {"snowy": True})
        self.assertEqual(blocks[log]["name"], "oak_log")
        self.assertNotIn("properties", blocks[log])
        self.assertEqual(gateway.reads, {grass: 1})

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

    def test_iron_candidates_share_sections_and_see_support_removed_by_dig(self):
        gateway = _MiningGateway()
        cuts = [(x, 68, 8) for x in range(3, 11)]
        origin = (3, 69, 7)
        gateway.blocks.update({(x, 67, 8): "stone" for x, _, _ in cuts})
        gateway.blocks[(3, 69, 9)] = "cave_air"
        section, _ = self.paths(gateway)
        section.client.terrain_view.now = _Clock()
        ex = Executor(section.client, State(), log=lambda _: None)
        self.assertEqual(_prospect_columns(ex, cuts, origin),
                         (list(map(list, cuts)), list(map(list, cuts[1:]))))
        self.assertEqual(gateway.sections, {(0, 4, 0): 1})
        self.assertFalse(gateway.reads)

        ex.dig((3, 67, 8), collect=False)
        remaining = list(map(list, cuts[1:]))
        self.assertEqual(_prospect_columns(ex, cuts, origin), (remaining, remaining))
        self.assertEqual(gateway.sections, {(0, 4, 0): 2})
        self.assertFalse(gateway.reads)

    def test_iron_candidates_stop_after_first_safe_non_cave_column(self):
        origin = (8, 69, 8)
        cuts = [(9, 68, 8), (8, 68, 9), (8, 68, 7)]
        lips = [(10, 68, 8), (8, 68, 10), (8, 68, 6)]
        first_roof = (9, 71, 8)
        # Give each column a disjoint set of occluded support, roof and outer face cells.
        occluded = [
            {(x, y - 1, z), (x, y + 3, z)} | {(fx, y + dy, fz) for dy in range(3)}
            for (x, y, z), (fx, _, fz) in zip(cuts, lips)
        ]
        for hazards, checked, safe, non_cave in (
            ({}, 1, (0,), (0,)),
            ({lips[0]: "water"}, 2, (1,), (1,)),
            ({first_roof: "sand"}, 2, (1,), (1,)),
            ({lips[0]: "cave_air"}, 2, (0, 1), (1,)),
            ({lips[0]: "cave_air", lips[1]: "water", lips[2]: "cave_air"}, 3, (0, 2), ()),
        ):
            with self.subTest(hazards=hazards):
                gateway = _MiningGateway()
                gateway.position = [8.5, 69, 8.5]
                gateway.blocks.update(dict.fromkeys(product(range(5, 12), range(66, 74), range(5, 12)), "stone"))
                gateway.blocks.update({origin: "air", (8, 70, 8): "air", **hazards})
                visible_hazards = {cell for cell, name in hazards.items() if name != "sand"}
                gateway.section_names.update(dict.fromkeys(set().union(*occluded) - visible_hazards, "occluded"))
                section, _ = self.paths(gateway)
                section.client.terrain_view.now = _Clock()
                ex = Executor(section.client, State(), log=lambda _: None)

                self.assertEqual(
                    _prospect_columns(ex, cuts, origin, stop_on_non_cave=True),
                    ([list(cuts[i]) for i in safe], [list(cuts[i]) for i in non_cave]),
                )
                self.assertEqual(gateway.sections, {(0, 4, 0): 1})
                # Named water still needs its properties; cave air does not.
                cave_cells = {cell for cell, name in hazards.items() if name == "cave_air"}
                self.assertEqual(gateway.reads, Counter(set().union(*occluded[:checked]) - cave_cells))

    def test_iron_stair_refreshes_after_cut_but_not_again_for_same_landing(self):
        gateway = _MiningActionsGateway()
        gateway.position = [5.5, 69, 5.5]
        gateway.motion["on_ground"] = True
        landing = (6, 68, 5)
        cut = (6, 70, 5)
        gateway.blocks.update({(5, 68, 5): "stone", (6, 67, 5): "stone", cut: "stone"})
        section, _ = self.paths(gateway)
        section.client.terrain_view.now = _Clock()
        state = State()
        ex = CountingExecutor(section.client, state)

        def allow_cut(_cell):
            yield from ()
            return True

        drive(mine_step(ex, state, landing, before_dig=allow_cut), ex)

        self.assertEqual(state.pos, [6.5, 68.0, 5.5])
        self.assertEqual(gateway.name_at(cut), "air")
        self.assertEqual(gateway.sections, {(0, 4, 0): 2})

    def test_stale_ore_candidates_share_faces_but_verify_each_target(self):
        gateway = _MiningActionsGateway()
        gateway.position = [5.5, 69, 5.5]
        section, _ = self.paths(gateway)
        section.client.terrain_view.now = _Clock()
        state = State()
        state.refresh_status(section.client, max_age_s=0)
        state.refresh_inventory(section.client)
        ex = CountingExecutor(section.client, state)
        cells = [(x, 69, z) for x in range(4, 8) for z in (7, 8)]
        rows = [{"name": "iron_ore", "pos": list(cell)} for cell in cells]
        # All sightings are stale: the section and exact target reads now see air.
        self.assertEqual(drive(mine_reachable_ores_and_record(ex, state, blocks=rows), ex), [])
        self.assertEqual(gateway.sections, {(0, 4, 0): 1})
        self.assertEqual(gateway.reads, Counter(cells))

    def test_expired_point_fallback_rechecks_waterlogged_faces(self):
        gateway = _MiningGateway()
        cut, face = (5, 65, 5), (6, 65, 5)
        gateway.blocks.update({(5, 64, 5): "stone", face: "oak_slab"})
        gateway.properties[face] = {"waterlogged": False}
        section, _ = self.paths(gateway)
        clock = _Clock()
        section.client.terrain_view.now = clock
        with patch("mcagent.client.time.monotonic", clock):
            self.assertTrue(safe_mine_column(section, cut, max_age_s=MINING_PROBE_MAX_AGE_S))
            self.assertTrue(safe_mine_column(section, cut, max_age_s=MINING_PROBE_MAX_AGE_S))
            self.assertEqual(gateway.reads, {face: 1})

            clock.advance(MINING_PROBE_MAX_AGE_S + 0.01)
            gateway.properties[face]["waterlogged"] = True
            self.assertFalse(safe_mine_column(section, cut, max_age_s=MINING_PROBE_MAX_AGE_S))
        self.assertEqual(gateway.sections, {(0, 4, 0): 2})
        self.assertEqual(gateway.reads, {face: 2})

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

    def test_ore_reach_rejects_occluded_ray_without_point_reads(self):
        for target, hidden, reachable in (
            ((8, 66, 5), (6, 66, 5), False),
            ((8, 66, 8), (5, 66, 8), True),
        ):
            with self.subTest(target=target, hidden=hidden):
                gateway = _MiningGateway()
                gateway.blocks[hidden] = "stone"
                gateway.section_names[hidden] = "occluded"
                section, _ = self.paths(gateway)

                self.assertEqual(_reach(section, (5.5, 65, 5.5), target, 5, {}), reachable)
                self.assertFalse(gateway.reads)

    def test_ore_edge_rejects_occluded_headroom_before_point_reads(self):
        gateway = _MiningGateway()
        head, floor = (6, 66, 5), (6, 64, 5)
        gateway.blocks.update({head: "stone", floor: "stone", (5, 64, 5): "stone"})
        gateway.section_names.update({head: "occluded", floor: "occluded"})
        section, _ = self.paths(gateway)

        self.assertIsNone(_dry_edge(section, (5.5, 65, 5.5), (6.5, 65, 5.5), {}))
        self.assertFalse(gateway.reads)

    def test_ore_edge_reads_occluded_floor_and_shell_after_clearance(self):
        pos = (5.5, 65, 5.5)
        floor, shell = (5, 64, 5), (6, 65, 5)
        for support, waterlogged, expected, reads in (
            ("stone", False, {floor}, {floor: 1, shell: 1}),
            ("air", False, None, {floor: 1}),
            ("stone", True, None, {floor: 1, shell: 1}),
        ):
            with self.subTest(support=support, waterlogged=waterlogged):
                gateway = _MiningGateway()
                gateway.blocks.update({floor: support, shell: "oak_slab"})
                gateway.properties[shell] = {"waterlogged": waterlogged}
                gateway.section_names.update({floor: "occluded", shell: "occluded"})
                section, _ = self.paths(gateway)

                geometry = _edge_geometry(pos, pos)
                # A shared prefetch can include blockers for other rays or edges.
                snapshot = section_mining_blocks(
                    section, set.union(*geometry), force=True, opaque={floor, shell},
                )

                self.assertEqual(_check_dry_edge(section, geometry, {}, force=True, snapshot=snapshot), expected)
                self.assertEqual(gateway.reads, reads)

    def test_ore_evidence_reads_occluded_target_and_hazard_faces(self):
        ore, above, side = (7, 65, 5), (7, 66, 5), (6, 65, 5)
        gateway = _MiningGateway()
        gateway.blocks.update({ore: "diamond_ore", above: "sand", side: "oak_slab"})
        gateway.properties[side] = {"waterlogged": True}
        gateway.section_names.update(dict.fromkeys((ore, above, side), "occluded"))
        section, _ = self.paths(gateway)

        _, evidence, _ = _ore_evidence(section, ore, "overworld", (above, side))

        self.assertEqual(evidence[ore]["name"], "diamond_ore")
        self.assertEqual(evidence[above]["name"], "sand")
        self.assertTrue(evidence[side]["properties"]["waterlogged"])
        self.assertEqual(gateway.reads, {ore: 1, above: 1, side: 1})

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

    def test_named_roof_resolves_ceiling_checks_without_reading_buried_rock(self):
        for y in (40, 64):
            with self.subTest(y=y):
                stance = (5, y, 5)
                gateway = _Gateway()
                gateway.position = list(stance)
                for x, z in ((5, 5), (3, 5), (7, 5), (5, 3), (5, 7)):
                    gateway.blocks[x, y + 2, z] = "stone"
                    for h in range(4, 21):
                        cell = (x, y + h, z)
                        gateway.blocks[cell] = "stone"
                        gateway.section_names[cell] = "occluded"
                section, _ = self.paths(gateway)

                self.assertIs(_natural_mine_roof(section, stance), True)
                self.assertFalse(has_open_mine_ceiling(section, stance))
                self.assertFalse(_surface_reached(section, stance, y))
                self.assertFalse(gateway.reads)

    def test_unresolved_ceiling_reads_only_first_four_missing_cells_to_find_roof(self):
        stance = (5, 40, 5)
        gateway = _Gateway()
        gateway.position = list(stance)
        buried = [(5, y, 5) for y in range(44, 61)]
        gateway.blocks.update(dict.fromkeys(buried, "stone"))
        gateway.section_names.update(dict.fromkeys(buried, "occluded"))
        section, _ = self.paths(gateway)

        self.assertIs(_natural_mine_roof(section, stance), True)
        self.assertFalse(has_open_mine_ceiling(section, stance))
        self.assertFalse(_surface_reached(section, stance, stance[1]))
        self.assertEqual(gateway.reads, Counter(buried[:4]))

    def test_unloaded_ceiling_does_not_confirm_rock_or_surface(self):
        stance, missing = (5, 40, 5), (5, 44, 5)
        gateway = _Gateway()
        gateway.position = list(stance)
        gateway.section_names[missing] = "occluded"
        gateway.unloaded.add(missing)
        section, _ = self.paths(gateway)

        self.assertIsNone(_natural_mine_roof(section, stance))
        self.assertFalse(has_open_mine_ceiling(section, stance))
        self.assertFalse(_surface_reached(section, stance, stance[1]))
        self.assertEqual(set(gateway.reads), {missing})

    def test_cut_pillar_prunes_visible_blockers_before_hidden_block_reads(self):
        origin = (5, 64, 5)
        for blocker, material in (((6, 66, 5), "water"), ((5, 66, 5), "bedrock"), ((5, 66, 5), "chest")):
            with self.subTest(material=material):
                gateway = _MiningGateway()
                gateway.position = list(origin)
                gateway.blocks.update({(5, 63, 5): "stone", blocker: material})
                for y in range(68, 80):
                    cell = (5, y, 5)
                    gateway.blocks[cell] = "stone"
                    gateway.section_names[cell] = "occluded"
                section, _ = self.paths(gateway)

                self.assertEqual(list(cut_pillar_landings(section, origin, 12, [("stone_pickaxe", 30)])), [])
                self.assertFalse(gateway.reads)

    def test_cut_pillar_checks_hidden_fluid_before_probing_higher_layers(self):
        origin, wet = (5, 64, 5), (6, 66, 5)
        gateway = _MiningGateway()
        gateway.position = list(origin)
        gateway.blocks.update({(5, 63, 5): "stone", wet: "oak_slab"})
        gateway.properties[wet] = {"waterlogged": True}
        for y in range(68, 80):
            cell = (5, y, 5)
            gateway.blocks[cell] = "stone"
            gateway.section_names[cell] = "occluded"
        section, _ = self.paths(gateway)

        self.assertEqual(list(cut_pillar_landings(section, origin, 12, [("stone_pickaxe", 30)])), [])
        self.assertEqual(gateway.reads, {wet: 1})

    def test_cut_pillar_first_landing_does_not_read_later_microbands(self):
        origin, rim = (5, 64, 5), (6, 70, 5)
        for blocker, material in ((None, ""), ((6, 78, 5), "water"), ((5, 73, 5), "bedrock")):
            with self.subTest(material=material):
                gateway = _Gateway()
                gateway.position = list(origin)
                gateway.blocks.update({(5, 63, 5): "stone", (6, 69, 5): "stone", (5, 66, 5): "stone"})
                for y in range(67, 80):
                    cell = (5, y, 5)
                    gateway.blocks[cell] = "stone"
                    gateway.section_names[cell] = "occluded"
                if blocker is not None:
                    gateway.blocks[blocker] = material
                    gateway.section_names.pop(blocker, None)
                section, _ = self.paths(gateway)

                plans = cut_pillar_landings(section, origin, 12, [("stone_pickaxe", 30)])
                self.assertEqual(next(plans, None), (rim, 72))
                read_end = 73 if material == "bedrock" else 76
                self.assertEqual(gateway.reads, Counter((5, y, 5) for y in range(67, read_end)))
                plans.close()

    def test_buried_vein_neighborhood_needs_no_point_reads(self):
        center = (5, 65, 5)
        gateway = _MiningGateway()
        for cell in product(range(4, 7), range(64, 67), range(4, 7)):
            if cell != center:
                gateway.blocks[cell] = "stone"
                gateway.section_names[cell] = "occluded"
        gateway.blocks[(6, 66, 6)] = "diamond_ore"
        section, _ = self.paths(gateway)

        self.assertEqual(list(_exposed_neighbors(section, center, {})), [])
        self.assertFalse(gateway.reads)

    def test_diagonal_ore_exposure_uses_outer_faces_and_only_reads_unknowns(self):
        center, ore = (5, 65, 5), (6, 66, 6)
        outside, masked = (6, 67, 6), (7, 66, 6)
        for outside_name, unknown in (("air", False), ("air", True), ("water", False)):
            with self.subTest(outside=outside_name, unknown=unknown):
                gateway = _MiningGateway()
                gateway.blocks.update(dict.fromkeys(product(range(4, 8), range(64, 68), range(4, 8)), "stone"))
                gateway.blocks.update({center: "air", ore: "diamond_ore", outside: outside_name})
                gateway.section_names[masked] = "occluded"
                if unknown:
                    gateway.section_names[outside] = "unknown"
                section, _ = self.paths(gateway)
                section.client.terrain_view.now = _Clock()

                actual = list(_exposed_neighbors(section, center, {}))
                self.assertEqual(actual, [(ore, "diamond_ore")] if outside_name == "air" else [])
                self.assertEqual(gateway.reads, Counter([outside] if unknown else []))
                self.assertEqual(gateway.sections, {(0, 4, 0): 1})

    def test_dig_invalidates_recent_occlusion_and_reveals_face_neighbor(self):
        center, ore = (5, 65, 5), (6, 65, 5)
        gateway = _MiningGateway()
        gateway.blocks.update({center: "stone", ore: "diamond_ore"})
        gateway.section_names[ore] = "occluded"
        section, _ = self.paths(gateway)
        section.client.terrain_view.now = _Clock()
        self.assertEqual(list(_exposed_neighbors(section, center, {})), [])

        section.client.dig(center, collect=False)
        del gateway.section_names[ore]
        self.assertEqual(list(_exposed_neighbors(section, center, {})), [(ore, "diamond_ore")])
        self.assertFalse(gateway.reads)

    def test_pickup_rejects_occluded_clearance_or_unidentified_floor(self):
        top, site, floor = (5, 66, 5), (5, 65, 5), (5, 64, 5)
        for masked in (site, floor, None):
            with self.subTest(masked=masked):
                gateway = _MiningGateway()
                gateway.blocks[floor] = "stone"
                if masked is not None:
                    gateway.blocks[masked] = "stone"
                    gateway.section_names[masked] = "occluded"
                section, _ = self.paths(gateway)

                self.assertEqual(_pickup_site(section, top, site[1], {}), site if masked is None else None)
                self.assertFalse(gateway.reads)
