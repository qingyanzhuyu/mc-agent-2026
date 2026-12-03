"""Compare movement/observation decisions with and without §3.4.1 support."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.loop.starter_skills import MineStone
from mcagent.runtime import Executor, State
from mcagent.skills.combat_control import _lane
from mcagent.skills.escape import _find_covered_water_exit, _standable_shores
from mcagent.skills.field import _standable_cell
from mcagent.skills.nav import UnsafeSegmentedRoute, _stand_waypoint, move_segmented
from mcagent.skills.nav_control import on_dry_ground
from mcagent.skills.reach import select_column_base
from mcagent.skills.sightline import ray_clear_to_point
from mcagent.skills.strider_track import verify_overworld_lava_track
from mcagent.skills.survey import _pick_approach_dest
from mcagent.skills.terrain_scan import terrain_block, terrain_blocks
from mcagent.skills.voxel_cache import voxel_cache_for
from test_terrain_view import _Clock, _Gateway


class _Terrain(_Gateway):
    def block_at(self, cell):
        name = self.name_at(cell)
        if name in {"oak_stairs", "oak_slab", "snow", "grass_block", "deepslate", "furnace"}:
            return {"name": name, "properties": self.properties.get(cell, {}), "pos": list(cell)}
        if self.name_at(cell) == "magma_block":
            return {"name": "magma_block", "properties": {}, "pos": list(cell)}
        return super().block_at(cell)


class TerrainArea3Tests(unittest.TestCase):
    def make_world(self, *, sections):
        world = _Terrain()
        client = Client(Config("http://example.invalid", "", "", max_rps=100000,
                               block_cache_ttl_s=15), log=lambda _: None)
        self.addCleanup(client.session.close)
        client._call = world
        client.terrain_view = type(client.terrain_view)(client, clock=_Clock())
        if not sections:
            client._route_support["get_section"] = False
        state = State()
        state.set_status(client.status())
        return SimpleNamespace(client=client, state=state), world

    def test_diagonal_ray_checks_corner_blockers_without_unmasking_them(self):
        start, target = (0.5, 64.5, 0.5), (4.5, 64.5, 4.5)
        corner = (1, 64, 0)
        for blocked in (False, True):
            for sections in (False, True):
                with self.subTest(blocked=blocked, sections=sections):
                    ex, world = self.make_world(sections=sections)
                    if blocked:
                        world.blocks[corner] = "stone"
                        world.section_names[corner] = "occluded"
                    self.assertEqual(ray_clear_to_point(ex, start, target), not blocked)
                    if sections:
                        self.assertEqual(sum(world.sections.values()), 1)
                        self.assertFalse(world.reads)
                    else:
                        self.assertTrue(world.reads)

    def test_ray_rechecks_waterlogged_state_only_for_permitted_material(self):
        cell = (2, 64, 1)
        for waterlogged in (False, True):
            for sections in (False, True):
                with self.subTest(waterlogged=waterlogged, sections=sections):
                    ex, world = self.make_world(sections=sections)
                    world.blocks[cell] = "oak_stairs"
                    world.properties[cell] = {"waterlogged": waterlogged}
                    self.assertEqual(
                        ray_clear_to_point(ex, (1.5, 64.5, 1.5), (4.5, 64.5, 1.5),
                                           passable={"air", "oak_stairs"}, reject_waterlogged=True),
                        not waterlogged,
                    )
                    if sections:
                        self.assertEqual(set(world.reads), {cell})

    def test_dry_landing_still_checks_waterlogged_properties(self):
        floor = (0, 63, 0)
        for floor_name, waterlogged in (("stone", False), ("oak_stairs", False), ("oak_stairs", True)):
            for sections in (False, True):
                with self.subTest(floor=floor_name, waterlogged=waterlogged, sections=sections):
                    ex, world = self.make_world(sections=sections)
                    world.blocks[floor] = floor_name
                    world.properties[floor] = {"waterlogged": waterlogged} if floor_name == "oak_stairs" else {}
                    st = {**ex.state.st, "on_ground": True, "in_water": False, "submerged": False}
                    self.assertEqual(on_dry_ground(ex, st), not waterlogged)
                    if sections:
                        self.assertEqual(sum(world.sections.values()), 2)
                        self.assertEqual(set(world.reads), {floor} if floor_name == "oak_stairs" else set())

    def test_wood_column_uses_exact_name_fallback_for_opaque_cell(self):
        hidden = (1, 65, 1)
        for actual_name in ("stone", "oak_log"):
            for sections in (False, True):
                with self.subTest(actual_name=actual_name, sections=sections):
                    ex, world = self.make_world(sections=sections)
                    world.blocks.update({(1, 66, 1): "oak_log", hidden: actual_name, (1, 64, 1): "oak_log"})
                    world.section_names[hidden] = "occluded"
                    base = select_column_base(ex.client, ex.state, (1, 66, 1), match_names="oak_log", max_drop=2)
                    self.assertEqual(base, [1, 64 if actual_name == "oak_log" else 66, 1])
                    if sections:
                        self.assertEqual(set(world.reads), {hidden})

    def test_strider_roof_scan_looks_across_sections_without_losing_lava_levels(self):
        length = 12
        for sections in (False, True):
            ex, world = self.make_world(sections=sections)
            first = (12, 64, 0)
            for i in range(length):
                x = first[0] + i
                world.blocks[x, 64, 0] = "lava"
                world.properties[x, 64, 0] = {"level": 0 if i < length - 1 else 1}
                world.blocks[x, 66, 0] = "stone"
            scan = verify_overworld_lava_track(ex, ex.state, ex.state.st, first, 1, 0, {}, length)
            with self.assertRaises(StopIteration) as stopped:
                next(scan)
            self.assertEqual(stopped.exception.value, length - 1)
            if sections:
                self.assertEqual(sum(world.sections.values()), 2)
                self.assertEqual(set(world.reads), {(first[0] + i, 64, 0) for i in range(length)})

    def test_shore_scan_keeps_preference_and_applies_snow_layers(self):
        feet = [(x, 64, 1) for x in range(1, 13)]
        for sections in (False, True):
            with self.subTest(sections=sections):
                ex, world = self.make_world(sections=sections)
                for x, y, z in feet:
                    world.blocks[x, y - 1, z] = "stone"
                    world.blocks[x, y, z] = "water" if x < 10 else "snow"
                for x in (10, 11, 12):
                    world.properties[x, 64, 1] = {"layers": 4 if x == 10 else 2}
                found = list(_standable_shores(ex, voxel_cache_for(ex.state), "overworld", feet))
                self.assertEqual(found, feet[-2:])
                if sections:
                    self.assertEqual(sum(world.sections.values()), 2)
                    self.assertEqual(set(world.reads), set(feet[-3:]))
                else:
                    self.assertGreater(len(world.reads), len(feet))

    def test_field_stance_rejects_unobserved_clearance_and_unsafe_opaque_floor(self):
        foot, floor = (1, 64, 1), (1, 63, 1)
        for sections in (False, True):
            for missing, material in ((False, "stone"), (True, "stone"), (False, "magma_block")):
                with self.subTest(sections=sections, missing=missing, material=material):
                    ex, world = self.make_world(sections=sections)
                    world.blocks[floor] = material
                    world.section_names[floor] = "occluded"
                    if missing:
                        world.section_names[foot] = "unknown"
                        world.unloaded.add(foot)
                    self.assertEqual(_standable_cell(ex, foot), not missing and material == "stone")
                    if sections and not missing:
                        self.assertEqual(set(world.reads), {floor})

    def test_stone_lava_scan_does_not_unmask_solid_neighbors(self):
        ore, hidden, liquid = (2, 64, 2), (3, 64, 2), (2, 64, 1)
        for sections in (False, True):
            for lava in (False, True):
                with self.subTest(sections=sections, lava=lava):
                    ex, world = self.make_world(sections=sections)
                    world.blocks[hidden] = "stone"
                    world.section_names[hidden] = "occluded"
                    if lava:
                        world.blocks[liquid] = "lava"
                    self.assertEqual(MineStone._touches_lava(ex, ore), lava)
                    if sections:
                        self.assertEqual(sum(world.sections.values()), 2)
                        self.assertFalse(world.reads)

    def test_stone_stair_rechecks_waterlogging_after_edit(self):
        x, y, z = 2, 64, 2
        neighbor = (x + 1, y, z)
        for sections in (False, True):
            with self.subTest(sections=sections):
                ex, world = self.make_world(sections=sections)
                cache = voxel_cache_for(ex.state)
                world.blocks[x, y - 1, z] = "stone"
                world.blocks[neighbor] = "oak_stairs"
                world.properties[neighbor] = {"waterlogged": False}
                self.assertTrue(MineStone._safe_stair_column(ex, x, y, z, cache, "overworld"))
                world.properties[neighbor]["waterlogged"] = True
                world.reads.clear()
                self.assertFalse(MineStone._safe_stair_column(ex, x, y, z, cache, "overworld", force=True))
                if sections:
                    self.assertEqual(set(world.reads), {neighbor})

    def test_failed_section_falls_back_without_retrying_for_every_cell(self):
        ex, world = self.make_world(sections=True)
        world.section_errors[0, 4, 0] = ApiError("not_loaded", "section unavailable")
        world.blocks[4, 64, 4] = "stone"
        self.assertFalse(ray_clear_to_point(ex, (0.5, 64.5, 4.5), (6.5, 64.5, 4.5)))
        self.assertEqual(world.sections, {(0, 4, 0): 1})
        self.assertIn((4, 64, 4), world.reads)

    def test_partial_section_failure_reads_only_the_missing_side_of_the_ray(self):
        ex, world = self.make_world(sections=True)
        world.section_errors[1, 4, 0] = ApiError("not_loaded", "second section unavailable")
        world.blocks[18, 64, 3] = "stone"
        self.assertFalse(ray_clear_to_point(ex, (13.5, 64.5, 3.5), (20.5, 64.5, 3.5)))
        self.assertEqual(world.sections, {(0, 4, 0): 1, (1, 4, 0): 1})
        self.assertIn((18, 64, 3), world.reads)
        self.assertTrue(all(x >= 16 for x, _, _ in world.reads))

    def test_ray_does_not_reuse_sections_from_before_scope_reset(self):
        ex, world = self.make_world(sections=True)
        wall = (14, 64, 3)
        world.blocks[wall] = "stone"

        def reset_during_second_section():
            if world.sections[1, 4, 0]:
                world.blocks[wall] = "air"
                ex.client.invalidate_block_cache(full=True)

        world.on_section = reset_during_second_section
        self.assertTrue(ray_clear_to_point(ex, (13.5, 64.5, 3.5), (20.5, 64.5, 3.5)))
        self.assertIn(wall, world.reads)

    def test_segmented_waypoint_keeps_floor_material_and_snow_checks(self):
        first, second = (2, 64, 1), (3, 64, 1)
        floor = (2, 63, 1)
        for layers in (2, 4):
            for sections in (False, True):
                with self.subTest(layers=layers, sections=sections):
                    ex, world = self.make_world(sections=sections)
                    world.blocks.update({first: "snow", floor: "stone", (3, 63, 1): "stone"})
                    world.properties[first] = {"layers": layers}
                    world.section_names[floor] = "occluded"
                    self.assertEqual(_stand_waypoint(ex, ex.state, "overworld", [first, second]),
                                     (2.5 if layers == 2 else 3.5, 64, 1.5))
                    if sections:
                        self.assertEqual(set(world.reads), {floor, first})

    def test_melee_lane_requires_swept_headroom(self):
        for sections in (False, True):
            for blocked in (False, True):
                with self.subTest(sections=sections, blocked=blocked):
                    ex, world = self.make_world(sections=sections)
                    for x in range(1, 5):
                        world.blocks[x, 63, 1] = "stone"
                    if blocked:
                        world.blocks[3, 65, 1] = "stone"
                    lane = _lane(ex, (1.5, 64.0, 1.5), -math.pi / 2, {})
                    self.assertIs(lane, None if blocked else False)
                    if sections:
                        self.assertEqual(sum(world.sections.values()), 2)
                        self.assertFalse(world.reads)

    def test_melee_and_short_control_share_recent_section_until_dig(self):
        ex, world = self.make_world(sections=True)
        clock = ex.client.terrain_view.now
        feet, floor = (1.5, 70.0, 1.5), (1, 69, 1)
        world.position[:] = feet
        world.motion.update(on_ground=True, in_water=False, submerged=False)
        st = ex.client.status()
        for x in range(1, 6):
            world.blocks[x, 69, 1] = "stone"

        for check in range(6):
            if check % 2:
                self.assertTrue(on_dry_ground(ex, st))
            else:
                self.assertIs(_lane(ex, feet, -math.pi / 2, {}), False)
            clock.advance(0.05)
        self.assertEqual(world.sections, {(0, 4, 0): 1})
        self.assertFalse(world.reads)

        Executor(ex.client, ex.state, log=lambda _: None).dig(list(floor), collect=False)
        self.assertFalse(on_dry_ground(ex, st))
        self.assertEqual(world.sections, {(0, 4, 0): 2})

        world.blocks[floor] = "stone"  # change not caused by the bot
        clock.advance(0.36)
        self.assertTrue(on_dry_ground(ex, st))
        self.assertEqual(world.sections, {(0, 4, 0): 3})

    def test_exact_fallback_keeps_the_same_max_age_and_force_wins(self):
        ex, world = self.make_world(sections=True)
        cell = (1, 65, 1)
        world.blocks[cell] = "oak_slab"
        world.properties[cell] = {"waterlogged": False}
        clock = ex.client.terrain_view.now
        with patch("mcagent.client.time.monotonic", clock):
            self.assertEqual(terrain_block(ex.client, cell, need_props=True, max_age_s=0.35,
                                           reason="test")["properties"], {"waterlogged": False})
            world.properties[cell] = {"waterlogged": True}
            clock.advance(0.1)
            self.assertEqual(terrain_blocks(ex.client, (cell,), need_props=True, max_age_s=0.35,
                                            reason="test")[cell]["properties"], {"waterlogged": False})
            self.assertEqual(world.reads, {cell: 1})
            clock.advance(0.26)
            self.assertEqual(terrain_blocks(ex.client, (cell,), need_props=True, max_age_s=0.35,
                                            reason="test")[cell]["properties"], {"waterlogged": True})
            world.properties[cell] = {"waterlogged": False}
            self.assertEqual(terrain_block(ex.client, cell, need_props=True, max_age_s=0.35,
                                           force=True, reason="test")["properties"], {"waterlogged": False})
        self.assertEqual(world.reads, {cell: 3})
        self.assertEqual(world.sections, {(0, 4, 0): 3})

    def test_segmented_final_approach_reads_properties_only_where_needed(self):
        target, floor = (3, 70, 1), (3, 69, 1)
        for name in ("grass_block", "oak_log", "deepslate", "furnace", "water", "snow", "oak_slab"):
            with self.subTest(name=name):
                ex, world = self.make_world(sections=True)
                world.position[:] = (1.5, 70.0, 1.5)
                world.blocks[floor] = "stone"

                def move_to(*, pos, **_):
                    world.position[:] = pos
                    return {"pos": pos}

                ex.move_to = move_to
                exact = name in {"water", "snow", "oak_slab"}
                cell = target if exact else floor
                world.blocks[cell] = name
                world.properties[target] = {"layers": 4} if name == "snow" else {"waterlogged": True}
                route = move_segmented(ex, ex.state, target, rng=0 if name == "snow" else 1)
                if exact:
                    with self.assertRaises(UnsafeSegmentedRoute):
                        next(route)
                else:
                    list(route)
                    self.assertEqual(world.position, [3.5, 70, 1.5])
                self.assertEqual(world.reads, {cell: 1} if exact else {})
                self.assertEqual(world.sections, {(0, 4, 0): 1})

    def test_survey_approach_keeps_the_first_safe_stance(self):
        target = (4, 64, 4)
        for sections in (False, True):
            for lava in (False, True):
                with self.subTest(sections=sections, lava=lava):
                    ex, world = self.make_world(sections=sections)
                    world.blocks[target] = "lava" if lava else "stone"
                    world.blocks[5, 63, 4] = "stone"
                    stance = _pick_approach_dest(ex, ex.state, target, "overworld")
                    self.assertEqual(stance, [5.5, 64.0, 4.5] if lava else [4.5, 65.0, 4.5])
                    if sections:
                        self.assertFalse(world.reads)

    def test_covered_water_exit_keeps_shallow_support_requirement(self):
        start, exit_cell = (8, 64, 8), (9, 64, 8)
        for sections in (False, True):
            for supported in (False, True):
                with self.subTest(sections=sections, supported=supported):
                    ex, world = self.make_world(sections=sections)
                    world.blocks.update({start: "water", (8, 65, 8): "water", (8, 66, 8): "stone",
                                         (8, 63, 8): "stone", exit_cell: "water"})
                    if supported:
                        world.blocks[9, 63, 8] = "stone"
                        world.section_names[9, 63, 8] = "occluded"
                    st = {**ex.state.st, "pos": [8.5, 64.0, 8.5], "in_water": True, "submerged": True}
                    chosen = _find_covered_water_exit(ex, st, voxel_cache_for(ex.state), "overworld")
                    self.assertEqual(chosen, exit_cell if supported else None)
                    if sections:
                        self.assertEqual(sum(world.sections.values()), 2)
                        self.assertEqual(set(world.reads), {(9, 63, 8)} if supported else set())
