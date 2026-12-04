"""Dawn and landmark departure from a supported but enclosed footing."""
import math
import unittest
from itertools import product
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills import base
from mcagent.skills.landmark_nav import LandmarkRouteBlocked, landmark_route_cooling, walk_to_landmark_anchor
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.surface_departure import recover_surface_departure
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


class _PitWorld(GridWorld):
    def __init__(self, *, wall="dirt", radius=6, start_y=62, roof=False):
        blocks = {(x, y, z): wall for x, y, z in product(range(-radius, radius + 1), (61, 62, 63),
                                                        range(-radius, radius + 1))}
        for y in range(start_y, 64):
            del blocks[0, y, 0]
        if roof:
            blocks[0, 64, 0] = wall
        blocks.update({(x, 63, 0): "dirt" for x in range(10, 106)} if wall == "dirt" else {})
        super().__init__(pos=(0.5, start_y, 0.5), blocks=blocks)
        self.st.update(dimension="overworld", time_of_day=1000, is_day=True)
        self.failed_departures = 0

    def move_to(self, _x=None, _z=None, *, pos=None, **kwargs):
        x, y, z = map(math.floor, pos)
        sx, sy, sz = map(math.floor, self.st["pos"])
        if (sy < 64 and (abs(x - sx) + abs(z - sz) != 1 or y > sy + 1)
                or (x, y, z) in self.blocks or (x, y + 1, z) in self.blocks
                or (x, y - 1, z) not in self.blocks):
            self.failed_departures += 1
            raise ApiError("path_not_found", extra={"pos": self.st["pos"][:]})
        return super().move_to(pos=pos, **kwargs)


class SurfaceDepartureTests(unittest.TestCase):
    anchor = (100, 64, 0)
    neighbor = (101, 64, 0)
    label = "bee_nest"

    @staticmethod
    def _opened_box(state):
        state.set_sealed_shelter({
            "kind": "surface_box", "dim": "overworld", "pos": [0, 63, -1], "entrance": (0, 63, -1),
            "exit_plan": {"mode": "surface_box"}, "exit_cells": ((0, 62, 0),),
            "opening": True, "dawn_exit": True,
        })

    def test_dawn_breaks_a_single_side_block_but_landmark_departure_does_not(self):
        world = _PitWorld(wall="bedrock", roof=True)
        barrier = (1, 62, 0)
        del world.blocks[1, 63, 0]
        world.blocks[barrier] = "cobblestone"
        for x in range(2, 6):
            del world.blocks[x, 62, 0], world.blocks[x, 63, 0]
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(recover_surface_departure(ex, state), ex)
        records = drive(recover_surface_departure(ex, state, shelter_exit=True), ex)
        self.assertEqual([tuple(r["pos"]) for r in records if r["op"] == "dig"], [barrier])
        self.assertEqual(state.pos, [1.5, 62.0, 0.5])
        self.assertEqual(world.blocks[1, 61, 0], "bedrock")

    @staticmethod
    def _grass_roof_exit():
        world = _PitWorld(wall="bedrock", roof=True)
        roof = (0, 64, 1)
        for cell in ((0, 62, 1), *((0, 63, z) for z in range(1, 7))):
            del world.blocks[cell]
        world.blocks[roof] = "grass_block"
        return world, roof

    def test_dawn_steps_back_under_a_grass_roof_to_clear_a_supported_uphill_exit(self):
        world, roof = self._grass_roof_exit()
        ex, state = world.session()
        records = drive(recover_surface_departure(ex, state, shelter_exit=True), ex)
        self.assertEqual([tuple(r["pos"]) for r in records if r["op"] == "dig"], [roof])
        self.assertEqual(state.pos, [0.5, 63.0, 2.5])

    def test_dawn_does_not_dig_if_the_stair_loses_support_during_the_detour(self):
        world, roof = self._grass_roof_exit()
        ex, state = world.session()
        flow = recover_surface_departure(ex, state, shelter_exit=True)
        try:
            self.assertEqual(next(flow)["op"], "move_to")
            del world.blocks[0, 62, 2]
            with self.assertRaises(EnvBlocked):
                drive(flow, ex)
        finally:
            flow.close()
        self.assertEqual(world.blocks[roof], "grass_block")
        self.assertNotIn("dig", ex.acts)

    def test_dawn_rechecks_the_route_after_breaching_into_an_enclosed_column(self):
        world = _PitWorld(wall="bedrock", roof=True)
        del world.blocks[1, 63, 0]
        world.blocks[1, 62, 0] = "dirt"
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(recover_surface_departure(ex, state, shelter_exit=True), ex)
        self.assertEqual(state.pos, [1.5, 62.0, 0.5])

    def test_dawn_does_not_cut_a_side_block_that_would_admit_water(self):
        world = _PitWorld(wall="bedrock", roof=True)
        del world.blocks[1, 63, 0]
        world.blocks[1, 62, 0] = "dirt"
        world.blocks[2, 62, 0] = "water"
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(recover_surface_departure(ex, state, shelter_exit=True), ex)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(state.pos, [0.5, 62.0, 0.5])

    def test_failed_dawn_departure_gets_one_priority_scout_only_at_the_blocked_stance(self):
        for moved in (False, True):
            with self.subTest(moved=moved):
                world = _PitWorld(wall="bedrock", roof=True)
                # ep-000664: an intact-looking sand column whose backing isn't proven by the short scan.
                world.blocks.update({(0, y, 0): "sand" for y in (59, 60, 61)})
                world.blocks[0, 64, 0] = "grass_block"
                ex, state = world.session()
                self._opened_box(state)
                shelter = NightShelter()
                with self.assertRaises(EnvBlocked) as ctx:
                    drive(shelter, ex, state)
                self.assertEqual(ctx.exception.missing_predicate, "walkable_surface_departure")
                self.assertNotIn("dig", ex.acts)
                self.assertIsNone(state.get_sealed_shelter())
                planner = CampaignPlanner(mode="focus", focus_skill="gather_wood", ledger=(), min_verified="offline")
                planner.record_environment_block(shelter, ctx.exception, state)
                if moved:
                    world.st["pos"] = [8.5, 64.0, 0.5]
                    state.set_status(world.status())
                with patch.dict(base._COOLDOWN, {"explore:island": float("inf")}, clear=True):
                    choice = planner.select(state, [])
                    if moved:
                        self.assertEqual(choice.skill.name, "gather_wood")
                        self.assertFalse(choice.environment_recovery)
                    else:
                        self.assertEqual(choice.skill.name, "scout_island")
                        self.assertTrue(choice.environment_recovery)
                        resumed = planner.select(state, [])
                        self.assertEqual(resumed.skill.name, "gather_wood")
                        self.assertFalse(resumed.environment_recovery)

    def _landmarks(self, state):
        memo = memo_for(state)
        for cell in (self.anchor, self.neighbor):
            memo.record_landmark(self.label, cell)
        return memo

    def _travel(self, ex, state):
        return walk_to_landmark_anchor(ex, state, state.st, self.anchor, label=self.label, rng=0)

    def test_no_first_waypoint_only_blocks_local_departure(self):
        ex, state = _PitWorld(wall="bedrock").session()
        memo = self._landmarks(state)
        with self.assertRaises(EnvBlocked) as ctx:
            drive(self._travel(ex, state), ex)
        self.assertNotIsInstance(ctx.exception, LandmarkRouteBlocked)
        self.assertEqual(ctx.exception.wake_on, "cell_or_inventory_changed")
        self.assertFalse(landmark_route_cooling(state, state.st, self.label, memo))
        for cell in (self.anchor, self.neighbor):
            self.assertFalse(memo.is_blocked(cell, category="landmark"))

    def test_first_path_misses_cut_a_tread_then_retry_from_the_rim(self):
        world = _PitWorld()
        ex, state = world.session()
        memo = self._landmarks(state)
        steps = drive(self._travel(ex, state), ex)
        self.assertGreater(world.failed_departures, 0)
        self.assertIn("dig", [step["op"] for step in steps])
        self.assertEqual(tuple(map(math.floor, state.pos)), self.anchor)
        self.assertFalse(memo.is_blocked(self.anchor, category="landmark"))

    def test_dawn_at_the_recorded_box_exit_is_not_finished_while_still_in_a_pit(self):
        world = _PitWorld(roof=True)
        ex, state = world.session()
        self._opened_box(state)
        skill = NightShelter()
        drive(skill, ex, state)
        x, y, z = map(math.floor, state.pos)
        self.assertGreaterEqual(y, 64)
        self.assertTrue(any(op == "move_to" for op, _ in world.calls))
        self.assertNotIn((x, y + 2, z), world.blocks)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(skill.verify_done(state), "")
