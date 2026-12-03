"""Decision parity for shelter observation phases through the v1.3.27 wire view."""
from collections import Counter
from itertools import product
import unittest

from mcagent.client import ApiError, Client, Config
from mcagent.runtime import Executor, State
from mcagent.skills.canopy_escape import _hops, _next_hop
from mcagent.skills.night_shelter import _probe_shelter
from mcagent.skills.shelter_site import evaluate_shelter_site, shelter_block_reader, shelter_door_open
from mcagent.skills.shelter_terrain import shelter_blocks
from mcagent.skills.shelter_work import _covered_face, _face_observation_cells, _WorkTerrain
from mcagent.skills.spawn_shelter import _shelter_reachable
from mcagent.skills.wool_surface import surface_cell
from test_terrain_view import _Gateway


class _ShelterGateway(_Gateway):
    def __init__(self, cell, blocks, *, props, masked, section_error):
        super().__init__()
        x, y, z = cell
        self.position = [x + 0.5, y, z + 0.5]
        self.blocks.update(blocks)
        self.properties.update(props)
        self.section_names.update({p: "occluded" for p in masked})
        self.section_error = section_error

    def section_at(self, section):
        if self.section_error:
            raise ApiError(self.section_error, "section unavailable")
        return super().section_at(section)

    def block_at(self, cell):
        if self.name_at(cell) in {"dirt", "grass_block", "snow", "oak_door", "oak_leaves"}:
            return {"name": self.name_at(cell), "pos": list(cell), "diggable": True,
                    "properties": self.properties.get(cell, {})}
        return super().block_at(cell)


class ShelterTerrainTests(unittest.TestCase):
    cell = (24, 70, 24)

    def _run_phase(self, phase, blocks, *, props=None, masked=(), section_error=None):
        gateway = _ShelterGateway(self.cell, blocks, props=props or {}, masked=masked, section_error=section_error)
        client = Client(Config("http://example.invalid", "", "", max_rps=100000, block_cache_ttl_s=15),
                        log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = gateway
        state = State()
        st = client.status()
        state.set_status(st)
        ex = Executor(client, state, log=lambda _: None)
        return phase(ex, state, st), gateway

    def test_vertical_shelter_uses_one_prefetch_and_never_guesses_a_cut(self):
        x, y, z = self.cell
        blocks = {(x + dx, y + dy, z + dz): "dirt"
                  for dx, dz, dy in product(range(-3, 4), range(-3, 4), range(-4, 0))}
        cut = (x, y - 2, z)
        blocks[cut] = "bedrock"

        def plan(ex, state, _):
            result, _, _ = _probe_shelter(ex, state, self.cell, dim="overworld", has_pick=False,
                                           inv_caps=2, allow_vertical=True, spawn=None, failed_entries=())
            return result

        for material in ("bedrock", "dirt"):
            with self.subTest(material=material):
                blocks[cut] = material
                slow, legacy = self._run_phase(plan, blocks, masked=(cut,), section_error="not_loaded")
                fast, view = self._run_phase(plan, blocks, masked=(cut,))
                self.assertEqual(fast, slow)
                self.assertEqual(fast and fast["mode"], "dig3_fill1" if material == "dirt" else None)
                self.assertEqual(view.reads, Counter({cut: 1}))
                self.assertEqual(sum(view.sections.values()), 1)
                self.assertLess(sum(view.reads.values()), sum(legacy.reads.values()) / 5)

    def test_wool_landing_retains_snow_layers_on_section_hits(self):
        x, y, z = self.cell
        blocks = {(x, y - 1, z): "stone", self.cell: "snow"}
        phase = lambda ex, state, _: surface_cell(state, ex.client, self.cell, mine_mouth=True)
        for layers in ("2", "4"):
            with self.subTest(layers=layers):
                props = {self.cell: {"layers": layers}}
                expected, _ = self._run_phase(phase, blocks, props=props, section_error="network")
                actual, view = self._run_phase(phase, blocks, props=props)
                self.assertEqual(actual, expected)
                self.assertEqual(actual, layers == "2")
                self.assertEqual(view.reads, Counter({self.cell: 1}))

    def test_wool_landing_checks_waterlogged_support(self):
        x, y, z = self.cell
        support = (x, y - 1, z)
        blocks = {support: "oak_leaves"}
        phase = lambda ex, state, _: surface_cell(state, ex.client, self.cell, mine_mouth=True)
        for wet in (False, True):
            with self.subTest(waterlogged=wet):
                props = {support: {"waterlogged": wet}}
                expected, _ = self._run_phase(phase, blocks, props=props, section_error="not_loaded")
                actual, view = self._run_phase(phase, blocks, props=props)
                self.assertEqual(actual, expected)
                self.assertEqual(actual, not wet)
                self.assertEqual(view.reads, Counter({support: 1}))

    def test_canopy_distinguishes_source_water_from_flow(self):
        x, y, z = self.cell
        water = (x + 1, y, z)
        blocks = {water: "water", (x + 1, y - 1, z): "stone"}

        def can_hop(ex, _, st):
            return any(hop.wet for hop in _hops(ex, st["pos"], st["pos"], {}, swimming=False,
                                                allow_cut=False, allow_water=True))

        for level in (0, 1):
            with self.subTest(level=level):
                props = {water: {"level": level}}
                expected, _ = self._run_phase(can_hop, blocks, props=props, section_error="not_loaded")
                actual, view = self._run_phase(can_hop, blocks, props=props)
                self.assertEqual(actual, expected)
                self.assertEqual(actual, level == 0)
                self.assertEqual(view.reads, Counter({water: 1}))

    def test_canopy_route_prefetch_keeps_the_first_safe_descent(self):
        x, y, z = self.cell
        landing = (x + 1, y - 1, z)
        blocks = {(x + 1, y - 2, z): "stone"}

        def choose(ex, _, st):
            return _next_hop(ex, st, st["pos"], st["pos"], set(), 6)

        expected, legacy = self._run_phase(choose, blocks, section_error="not_loaded")
        actual, view = self._run_phase(choose, blocks)
        self.assertEqual(actual, expected)
        self.assertEqual(actual.cell, landing)
        self.assertEqual(view.reads, Counter())
        self.assertEqual(sum(view.sections.values()), 2)
        self.assertGreater(sum(legacy.reads.values()), 0)

    def test_spawn_footprint_keeps_trim_and_support_rules(self):
        x, y, z = self.cell
        blocks = {(x + dx, y - 1, z + dz): "grass_block" for dx, dz in product(range(-3, 4), repeat=2)}
        blocks[self.cell] = "dirt"
        raised = (x, y, z + 1)
        blocks[raised] = "dirt"
        phase = lambda ex, *_: evaluate_shelter_site(ex, *self.cell)
        expected, legacy = self._run_phase(phase, blocks, section_error="not_loaded")
        actual, view = self._run_phase(phase, blocks)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["trim_cells"], [self.cell, raised])
        self.assertLess(sum(view.reads.values()), sum(legacy.reads.values()) / 5)

    def test_spawn_sightline_uses_opaque_geometry_without_a_material_read(self):
        x, y, z = self.cell
        wall, target = (x + 1, y + 1, z), (x + 3, y + 1, z)

        def reachable(ex, _, st):
            return _shelter_reachable(ex, st, target, reach=4)

        for name in ("air", "stone"):
            with self.subTest(name=name):
                blocks = {wall: name, target: "stone"}
                expected, legacy = self._run_phase(reachable, blocks, section_error="not_loaded")
                masked = (wall,) if name == "stone" else ()
                actual, view = self._run_phase(reachable, blocks, masked=masked)
                self.assertEqual(actual, expected)
                self.assertEqual(actual, name == "air")
                self.assertEqual(view.reads, Counter())
                self.assertEqual(sum(legacy.sections.values()), 1)

    def test_spawn_door_requires_matching_halves_even_with_section_hits(self):
        x, y, z = self.cell
        lower, upper = self.cell, (x, y + 1, z)
        blocks = dict.fromkeys((lower, upper), "oak_door")

        def opened(ex, _, st):
            read = shelter_block_reader(ex, (lower, upper), force=True, reason="shelter_door_after_interact")
            return shelter_door_open(read, lower, "oak_door")

        for upper_open in (True, False):
            with self.subTest(upper_open=upper_open):
                props = {lower: {"half": "lower", "open": True}, upper: {"half": "upper", "open": upper_open}}
                expected, _ = self._run_phase(opened, blocks, props=props, section_error="not_loaded")
                actual, view = self._run_phase(opened, blocks, props=props)
                self.assertIs(actual, expected)
                self.assertIs(actual, True if upper_open else None)
                self.assertEqual(view.reads, Counter({lower: 1, upper: 1}))

    def test_shelter_excavation_checks_full_face_with_occluded_material(self):
        x, y, z = self.cell
        face = (x + 1, y, z)
        cover = (x + 2, y, z)
        blocks = {p: "stone" for p in (face, cover, (x + 1, y - 1, z), (x + 1, y + 1, z),
                                       (x + 1, y, z - 1), (x + 1, y, z + 1))}

        def choose(ex, state, st):
            terrain = _WorkTerrain(ex, st, "overworld", _face_observation_cells((face,)),
                                   sight_targets=(face,), reason="work-mining-frontier")
            return _covered_face(st, (face,), terrain, {self.cell}, materials={"stone"},
                                 has_pick=True, probe=True)

        for material in ("stone", "water"):
            with self.subTest(material=material):
                blocks[cover] = material
                masked = (cover,) if material == "stone" else ()
                expected, _ = self._run_phase(choose, blocks, masked=masked, section_error="not_loaded")
                actual, view = self._run_phase(choose, blocks, masked=masked)
                self.assertEqual(actual, expected)
                self.assertEqual(actual, (face, True, "stone") if material == "stone" else None)
                if masked:
                    self.assertGreaterEqual(view.reads[cover], 1)

    def test_opaque_only_section_support_is_not_a_material_observation(self):
        x, y, z = self.cell
        support = (x, y - 1, z)
        blocks = {support: "stone"}

        def support_and_material(ex, _, st):
            geometry = shelter_blocks(ex.client, (support,), dimension="overworld", force=True,
                                      solid_only={support}, reason="work-seals")
            material = shelter_blocks(ex.client, (support,), dimension="overworld", force=True,
                                      reason="work-mining-frontier")
            return geometry[support], material[support]

        (geometry, material), view = self._run_phase(support_and_material, blocks, masked=(support,))
        self.assertEqual(geometry, {"name": "occluded"})
        self.assertEqual(material["name"], "stone")
        self.assertEqual(view.reads, Counter({support: 1}))

    def test_failed_fresh_section_does_not_keep_old_opaque_wall(self):
        x, y, z = self.cell
        wall = (x + 1, y, z)

        def recheck(ex, _, st):
            options = dict(dimension="overworld", force=True, solid_only={wall}, reason="work-seals")
            initial = shelter_blocks(ex.client, (self.cell, wall), **options)
            gateway = ex.client._call
            gateway.section_error = "not_loaded"
            gateway.blocks[wall] = "air"
            return initial[wall], shelter_blocks(ex.client, (self.cell, wall), **options)[wall]

        (old, current), gateway = self._run_phase(recheck, {wall: "stone"}, masked=(wall,))
        self.assertEqual(old, {"name": "occluded"})
        self.assertEqual(current["name"], "air")
        self.assertEqual(gateway.sections, Counter({(1, 4, 1): 2}))
        self.assertEqual(gateway.reads, Counter({self.cell: 1, wall: 1}))
