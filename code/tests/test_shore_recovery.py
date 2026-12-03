"""C-367 shore recovery and low-waterline shelter regressions."""
from __future__ import annotations

import unittest

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.escape import _flee_hostile, escape_water_to_shore
from mcagent.skills.nav_control import on_dry_ground
from mcagent.skills.night_shelter import _probe_shelter
from tests.test_escape_water import EscapeWorld, _covered_basin, _drive_result, _low_east_shore


def _beach():
    return {(0, 61, 0): "stone", (0, 62, 0): "water"} | {
        (x, 62, 0): "sand" for x in range(1, 10)
    }


def _steep_bank():
    return {(0, y, z): "water" for y in (61, 62) for z in range(-15, 1)} | {
        (1, 62, 0): "sandstone", (1, 63, 0): "sand", (1, 61, -11): "stone",
    }


def _hostile():
    return {"name": "zombie", "dist": 5.0, "pos": [-4.5, 62.0, 0.5]}


class TestShoreRecovery(unittest.TestCase):
    def test_long_forward_jump_lands_inland_without_pathfinding(self):
        world = EscapeWorld(pos=(0.5, 62.7, 0.5), blocks=_beach(), in_water=True)

        def control(req):
            if req.get("forward"):
                world.st.update(pos=[5.5, 63.0, 0.5], in_water=False, on_ground=True)

        world.on_control = control
        ex, state = world.session()
        ok, records = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        self.assertTrue(ok)
        presses = [r for r in records if r.get("reason") == "shore_climb"]
        self.assertEqual(len(presses), 1)
        self.assertTrue(presses[0]["forward"] and presses[0]["jump"])
        self.assertGreaterEqual(presses[0]["ms"], 1200)
        self.assertLessEqual(presses[0]["ms"], 1500)
        self.assertEqual(world.move_requests, [])

    def test_unqualified_runout_never_gets_the_long_press(self):
        for obstacle in (None, "water", "stone"):
            with self.subTest(obstacle=obstacle):
                blocks = _beach()
                blocks[(5, 64 if obstacle == "stone" else 62, 0)] = obstacle
                world = EscapeWorld(pos=(0.5, 62.7, 0.5), blocks=blocks, in_water=True)
                ex, state = world.session()
                _, records = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)
                presses = [r for r in records if r.get("reason") == "shore_climb"]
                self.assertTrue(presses)
                self.assertTrue(all(r["ms"] < 1200 for r in presses))

    def test_move_to_targets_second_dry_cell_only_when_observed(self):
        for inland_support in ("sand", None, "water"):
            with self.subTest(inland_support=inland_support):
                blocks = {(0, 64, 0): "water", (1, 63, 0): "sand", (2, 63, 0): inland_support}
                world = EscapeWorld(blocks=blocks, in_water=True)
                world.on_move = lambda _: world.st.update(in_water=False)
                ex, state = world.session()
                ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

                self.assertTrue(ok)
                self.assertEqual(world.move_requests[0]["pos"], [2.5 if inland_support == "sand" else 1.5, 64.0, 0.5])
                self.assertEqual(world.move_requests[0]["rng"], 1 if inland_support == "sand" else 0.4)

    def test_unobserved_status_and_partial_blocks_cannot_prove_dry_ground(self):
        for missing in ("feet", "head", "support", "in_water", "submerged"):
            with self.subTest(missing=missing):
                world = EscapeWorld(blocks={(0, 63, 0): "stone"})
                if missing in ("feet", "head", "support"):
                    world.blocks[(0, {"feet": 64, "head": 65, "support": 63}[missing], 0)] = None
                else:
                    del world.st[missing]
                ex, _ = world.session()
                self.assertFalse(on_dry_ground(ex, world.status()))

    def test_surface_sand_overhang_does_not_preempt_open_shore(self):
        blocks = {(0, 64, 0): "water", (0, 66, 0): "sand", (1, 63, 0): "stone"}
        world = EscapeWorld(blocks=blocks, in_water=True)
        world.on_move = lambda _: world.st.update(in_water=False)
        ex, state = world.session()
        ok, _ = _drive_result(escape_water_to_shore(ex, state, max_steps=1), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(world.blocks[(0, 66, 0)], "sand")

    def test_steep_sandy_bank_relocates_without_digging_even_under_pursuit(self):
        for mode in ("shore", "flee", "handoff"):
            with self.subTest(mode=mode):
                world = EscapeWorld(pos=(0.5, 62.3, 0.5), blocks=_steep_bank(), in_water=True,
                                    nearest_hostile=_hostile() if mode != "shore" else None)

                def move(target):
                    if target[1] > 62:
                        raise ApiError("path_not_found", "steep bank")
                    world.st.update(in_water=False, on_ground=True, nearest_hostile=None)

                def control(req):
                    self.assertAlmostEqual(req["yaw"], 0.0)
                    self.assertEqual(len(world.move_requests), 2)
                    world.st["pos"][2] -= 2.6

                world.on_move, world.on_control = move, control
                ex, state = world.session()
                flow = _flee_hostile(ex, state) if mode == "flee" else escape_water_to_shore(ex, state)
                ok, records = _drive_result(flow, ex)

                self.assertTrue(ok)
                self.assertEqual(ex.acts[:2], ["move_to", "move_to"])
                self.assertEqual(sum(r.get("reason") == "shore_tangent" for r in records), 4)
                self.assertEqual(world.move_requests[-1]["pos"], [1.5, 62.0, -10.5])
                self.assertNotIn("dig", ex.acts)

    def test_vertical_bobbing_is_not_flank_progress(self):
        world = EscapeWorld(pos=(0.5, 62.3, 0.5), blocks=_steep_bank(), in_water=True)

        def bob(_):
            world.st["pos"][1] += 0.25

        world.on_move = lambda _: (_ for _ in ()).throw(ApiError("path_not_found", "steep bank"))
        world.on_control = bob
        ex, state = world.session()
        ok, records = _drive_result(escape_water_to_shore(ex, state), ex)

        self.assertFalse(ok)
        self.assertEqual([r["op"] for r in records], ["move_to", "move_to", "control"])
        self.assertEqual(records[-1]["reason"], "shore_tangent")

    def test_hostile_water_places_then_uses_the_exact_tread(self):
        tread = (1, 62, 0)
        world = EscapeWorld(pos=(0.5, 62.3, 0.5), blocks={
            (0, 62, 0): "water", tread: "water", (1, 61, 0): "stone",
        }, items={"dirt": 1}, in_water=True, nearest_hostile=_hostile())
        world.on_move = lambda _: world.st.update(in_water=False, nearest_hostile=None)
        ex, state = world.session()
        ok, _ = _drive_result(_flee_hostile(ex, state), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts[-2:], ["place", "move_to"])
        self.assertEqual(world.move_requests[-1]["pos"], [1.5, 63.0, 0.5])
        self.assertEqual(world.blocks[tread], "dirt")

    def test_unknown_or_flooded_notch_is_skipped_and_only_one_verified_cut_is_tried(self):
        blocks = {(0, 62, 0): "water", (0, 61, 0): "stone"}
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            blocks[(x, 62, z)] = "stone"
            blocks[(x, 63, z)] = "dirt"
        blocks[(1, 64, 0)] = None  # east: unknown head
        blocks[(-2, 63, 0)] = "water"  # west: adjacent water would flood the notch
        world = EscapeWorld(pos=(0.5, 62.3, 0.5), blocks=blocks, in_water=True)
        world.on_move = lambda _: (_ for _ in ()).throw(ApiError("path_not_found", "steep bank"))
        ex, state = world.session()
        ok, records = _drive_result(escape_water_to_shore(ex, state), ex)

        self.assertFalse(ok)
        self.assertEqual([r["pos"] for r in records if r["op"] == "dig"], [[0, 63, 1]])
        self.assertEqual(world.blocks[(0, 63, -1)], "dirt")

    def test_submerged_under_sand_uses_the_observed_breathing_route(self):
        blocks = _covered_basin("sand", open_above=True)
        _low_east_shore(blocks)
        world = EscapeWorld(blocks=blocks, in_water=True, submerged=True)

        def control(_):
            if len(world.control_requests) == 1:
                world.st["pos"] = [1.5, 63.0, 0.5]
            else:
                world.st.update(pos=[2.5, 62.0, 0.5], in_water=False, submerged=False)

        world.on_control = control
        ex, state = world.session()
        ok, _ = _drive_result(escape_water_to_shore(ex, state), ex)

        self.assertTrue(ok)
        self.assertEqual(ex.acts, ["control", "control"])
        self.assertEqual(world.blocks[(0, 66, 0)], "sand")

    def test_submerged_under_closed_sand_roof_still_breaks_out(self):
        world = EscapeWorld(blocks=_covered_basin("sand", open_above=True), in_water=True, submerged=True)
        world.on_dig = lambda _: world.st.update(pos=[0.5, 66.0, 0.5], submerged=False)
        world.blocks[(2, 65, 0)] = "stone"
        world.on_move = lambda _: world.st.update(in_water=False)
        ex, state = world.session()
        ok, records = _drive_result(escape_water_to_shore(ex, state, max_steps=3), ex)

        self.assertTrue(ok)
        self.assertEqual(records[0]["op"], "dig")
        self.assertEqual(records[0]["pos"], [0, 66, 0])

    def test_covered_rescue_never_digs_a_newly_placed_stone_step(self):
        step = (1, 64, 0)
        blocks = {(0, 64, 0): "water", step: "water", (1, 63, 0): "stone"}
        world = EscapeWorld(blocks=blocks, items={"stone": 1, "stone_pickaxe": 1}, in_water=True)

        def slip_under_step(_):
            world.st.update(pos=[1.5, 62.0, 0.5], submerged=True)
            world.blocks[(1, 62, 0)] = world.blocks[(1, 63, 0)] = "water"
            world.invalidate_block_cache()
            raise ApiError("path_not_found", "slipped below the step")

        world.on_move = slip_under_step
        ex, state = world.session()
        with self.assertRaises(Replan):
            _drive_result(escape_water_to_shore(ex, state), ex)
        self.assertEqual(ex.acts, ["place", "move_to"])
        self.assertEqual(world.blocks[step], "stone")

    def test_low_shelter_needs_observed_dry_neighbors(self):
        for height, neighbor, vertical in (
            (63, "seagrass", False), (63, None, False), (63, "air", True), (64, "seagrass", True),
        ):
            with self.subTest(height=height, neighbor=neighbor):
                blocks = {(x, y, z): "dirt" for x in range(-4, 5) for z in range(-4, 5)
                          for y in range(height - 4, height)}
                blocks[(1, height, 0)] = neighbor
                world = EscapeWorld(pos=(0.5, height, 0.5), blocks=blocks)
                ex, state = world.session()
                plan, _, _ = _probe_shelter(ex, state, (0, height, 0), dim="overworld", has_pick=False,
                                            inv_caps=0, allow_vertical=True, spawn=None, failed_entries=())
                self.assertEqual(bool(plan and plan["mode"].startswith("dig")), vertical)
