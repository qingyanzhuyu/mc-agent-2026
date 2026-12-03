"""Scripted GridWorld observations, not a simulation of Minecraft physics."""
import math
import unittest

from mcagent.client import ApiError
from mcagent.probe_fixture import CONTROL_STEP_CASE
from mcagent.probe_path import _run_manual_case
from mcagent.runtime import Replan
from mcagent.skills import nav, nav_control
from mcagent.skills.mine_return import _climb_out_stairs
from mcagent.skills.safety_escape import _fallback_escape_step
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive


def floor():
    return {(x, 63, z): "stone" for x in range(-9, 10) for z in range(-9, 10)}


def stairs():
    return floor() | {(0, 67, 0): "stone", (1, 64, 0): "stone", (1, 68, 0): "stone",
                      (2, 64, 0): "stone", (2, 65, 0): "stone", (2, 69, 0): "stone",
                      (3, 64, 0): "stone", (3, 65, 0): "stone", (3, 66, 0): "stone",
                      (4, 65, 0): "stone", (4, 66, 0): "stone", (4, 67, 0): "stone"}


def at(pos, **status):
    def reply(world, **_):
        world.st.update(pos=list(pos), **status)
        return {"pos": list(pos), **status}
    return reply


def move_reply(world, *, pos, **_):
    return at(pos, on_ground=True)(world)


class NavControlTests(unittest.TestCase):
    def run_flow(self, world, fn, *args, session=None, **kwargs):
        ex, state = session or world.session()
        result = None

        def flow():
            nonlocal result
            result = yield from fn(ex, state, *args, **kwargs)

        records = drive(flow(), ex)
        world.assert_exhausted()
        return result, records

    def test_three_cell_walk_reobserves_and_releases(self):
        world = ScriptedWorld(blocks=floor())
        world.queue("control", at((1.8, 64, 0.5)), at((3.5, 64, 0.5)), {"released": True})
        ok, records = self.run_flow(world, nav_control.control_step_to, (3.5, 64, 0.5))
        self.assertTrue(ok)
        self.assertEqual([r["op"] for r in records], ["control"] * 3)
        for step in records[:2]:
            self.assertTrue(step["forward"])
            self.assertFalse(step.get("jump"))
            self.assertAlmostEqual(step["yaw"], -math.pi / 2)
        self.assertEqual(world.calls[-1], ("control", {"wait": False}))

    def test_walk_rechecks_floor_before_second_pulse(self):
        world = ScriptedWorld(blocks=floor())

        def opens_gap(world, **_):
            world.blocks.pop((3, 63, 0))
            return at((1.8, 64, 0.5))(world)

        world.queue("control", opens_gap, {"released": True})
        self.assertFalse(self.run_flow(world, nav_control.control_step_to, (3.5, 64, 0.5))[0])

    def test_walk_rejects_hazards_including_diagonal_corner(self):
        for target, bad in (
            ((2.5, 64, 0.5), {(1, 63, 0): "lava"}),
            ((2.5, 64, 0.5), {(1, 63, 0): "air"}),
            ((2.5, 64, 0.5), {(1, 63, 0): "stone_slab"}),
            ((2.5, 64, 0.5), {(1, 64, 0): "water"}),
            ((1.5, 64, 1.5), {(1, 63, 0): "lava"}),
        ):
            with self.subTest(target=target, bad=bad):
                world = ScriptedWorld(blocks=floor() | bad)
                self.assertEqual(self.run_flow(world, nav_control.control_step_to, target), (False, []))

    def test_flat_walk_leaves_only_a_verified_shallow_start_edge(self):
        start = (-25595.7, 70, 25612.7)
        east = (-25594.5, 70, 25612.5)
        west = (-25597.5, 70, 25612.5)
        edge = (-25597, 69, 25612)
        below = (-25597, 68, 25612)
        edge_feet = (-25597, 70, 25612)
        blocks = {(x, 69, z): "grass_block"
                  for x in range(-25598, -25593) for z in (25612, 25613, 25614)}
        blocks.update({edge: "air", below: "grass_block"})

        world = ScriptedWorld(pos=start, blocks=blocks)
        world.queue("control", at(east), {"released": True})
        ok, records = self.run_flow(world, nav_control.control_step_to, east)
        self.assertTrue(ok)
        self.assertTrue(records[0]["forward"])
        self.assertFalse(records[0].get("jump"))

        for target, changes, protected in (
            (east, {below: "air"}, None),
            (east, {below: "water"}, None),
            (east, {below: ""}, None),  # No observed block name.
            (east, {edge: "water"}, None),
            (east, {edge_feet: "oak_leaves"}, None),
            (east, {(-25597, 71, 25612): "stone"}, None),
            (east, {}, edge_feet),
            (west, {}, None),
            ((start[0], 70, 25613.5), {}, None),
        ):
            with self.subTest(target=target, changes=changes, protected=protected):
                world = ScriptedWorld(pos=start, blocks=blocks | changes)
                self.assertEqual(self.run_flow(
                    world, nav_control.control_step_to, target,
                    protected_fn=lambda cell: tuple(cell) == protected,
                ), (False, []))

    def test_flat_walk_can_leave_but_not_enter_an_overlapped_solid_side(self):
        # Replay the two reported starts: back-side head leaf and side workbench.
        for pos, obstacle, block, away, into in (
            ((-25656.7, 72, 17926.7), (-25657, 73, 17927), "oak_leaves",
             (-25656.5, 72, 17925.5), (-25656.5, 72, 17927.5)),
            ((-23041.3, 84, 25602.9), (-23041, 84, 25602), "crafting_table",
             (-23042.5, 84, 25603.5), (-23040.5, 84, 25602.5)),
        ):
            x, y, z = map(math.floor, pos)
            blocks = {(x + dx, y - 1, z + dz): "grass_block" for dx in range(-3, 4) for dz in range(-3, 4)}
            for target, allowed in ((away, True), (into, False)):
                with self.subTest(block=block, target=target):
                    world = ScriptedWorld(pos=pos, blocks=blocks | {obstacle: block})
                    if allowed:
                        world.queue("control", at(target), {"released": True})
                    ok, records = self.run_flow(world, nav_control.control_step_to, target)
                    self.assertEqual(ok, allowed)
                    self.assertEqual([r["op"] for r in records], ["control", "control"] if allowed else [])

    def test_flat_walk_leaving_a_solid_side_still_checks_floor_water_and_protection(self):
        side_head = (0, 65, 1)
        blocks = floor() | {side_head: "oak_leaves"}
        for bad, protected in (
            ({(0, 63, 1): "air"}, False),
            ({(0, 64, 1): "water"}, False),
            ({}, True),
        ):
            with self.subTest(bad=bad, protected=protected):
                world = ScriptedWorld(pos=(0.5, 64, 0.7), blocks=blocks | bad)
                self.assertEqual(self.run_flow(
                    world, nav_control.control_step_to, (0.5, 64, -0.5),
                    protected_fn=lambda cell: protected and tuple(cell) == side_head,
                ), (False, []))

    def test_one_cell_walk_shortens_pulse_envelope_at_edge(self):
        world = ScriptedWorld(blocks={(0, 63, 0): "stone", (1, 63, 0): "stone"})
        world.queue("control", at((1.0, 64, 0.5)), at((1.5, 64, 0.5)), {"released": True})
        ok, records = self.run_flow(world, nav_control.control_step_to, (1.5, 64, 0.5))
        self.assertTrue(ok)
        self.assertTrue(all(r["sneak"] for r in records[:-1]))

    def test_one_block_descent_but_not_into_lava_or_deep_drop(self):
        for below in ("stone", "lava", "air"):
            with self.subTest(below=below):
                world = ScriptedWorld(blocks={(0, 63, 0): "stone", (1, 62, 0): below})
                if below == "stone":
                    world.queue("control", at((1.5, 63, 0.5)), {"released": True})
                ok, records = self.run_flow(world, nav_control.control_step_to, (1.5, 63, 0.5))
                self.assertEqual(ok, below == "stone")
                self.assertFalse(any(r.get("jump") for r in records))

    def test_g291_short_descent_leaves_canopy_corner_without_pathfinder(self):
        # G-291 seq 33007–33382, translated to local coordinates. The pose overlaps
        # the side leaf, and the center column has a one-block-lower canopy.
        blocks = {(x, 62, z): "oak_leaves" for x in (-1, 0, 1, 2) for z in (-1, 0)}
        blocks.update({(0, 63, -1): "oak_leaves", (0, 64, -1): "oak_leaves",
                       (1, 63, -1): "oak_leaves", (2, 63, 0): "oak_leaves"})
        world = ScriptedWorld(pos=(0.7, 64, 0.1), blocks=blocks)
        world.queue("control", at((1.45, 63, 0.5)), {"released": True})
        _, records = self.run_flow(world, nav.recover_move, (1.5, 63, 0.5))
        self.assertEqual([r.get("reason") for r in records], ["step", None])

    def test_probe_runs_real_short_move_without_pathfinder_fallback(self):
        world = ScriptedWorld(blocks=stairs())
        world.queue("control", at((1.5, 65, 0.5)), {"released": True})
        ex, state = world.session()
        row = {}
        result = _run_manual_case(CONTROL_STEP_CASE, {"target": [1.5, 65, 0.5]}, [], 0, world, state, ex, row)
        self.assertEqual(result["pos"], [1.5, 65.0, 0.5])
        self.assertEqual([r["op"] for r in row["manual_steps"]], ["control", "control"])

    def test_recovery_uses_control_on_reported_stall_or_airborne(self):
        for stalled in (True, False):
            with self.subTest(stalled=stalled):
                world = ScriptedWorld(blocks=floor(), pos=(0.5, 64 if stalled else 65.1, 0.5))
                world.st["on_ground"] = int(stalled)
                world.queue("control", at((1.5, 64, 0.5), on_ground=True), {"released": True})
                _, records = self.run_flow(world, nav.recover_move, (2.5, 64, 0.5), stalled=stalled)
                self.assertEqual([r["op"] for r in records], ["control", "control"])
                self.assertEqual(records[0]["reason"], "unstick")

    def test_unstick_refuses_drop_or_lava_in_all_directions(self):
        world = ScriptedWorld(blocks={(0, 63, 0): "stone", (1, 63, 0): "lava"})
        self.assertEqual(self.run_flow(world, nav_control.control_unstick), (False, []))

    def test_nav_steps_up_from_newly_placed_tread_before_next_placement(self):
        world = ScriptedWorld(blocks=floor(), items={"cobblestone": 2})
        world.queue("control", at((1.5, 65, 0.5)), {"released": True})
        _, records = self.run_flow(world, nav.step_up_1x2, [(1, 64, 0), (0, 65, 0)])
        self.assertEqual([r["op"] for r in records], ["place", "control", "control", "place"])
        self.assertTrue(records[1]["jump"])
        self.assertEqual(world.blocks[(0, 65, 0)], "cobblestone")

    def test_close_stair_face_backs_off_before_forward_jump(self):
        # G-1440/seg-001, translated to a local -X stair with a lower tread behind.
        for face, after_retreat in ((0.35, 0.51), (0.40, 0.56), (0.45, 0.50), (0.40, 0.40)):
            with self.subTest(face=face, after_retreat=after_retreat):
                world = ScriptedWorld(pos=(face, 56, 0.5), blocks={
                    (0, 55, 0): "stone", (-1, 56, 0): "stone", (-2, 56, 0): "stone", (1, 54, 0): "stone",
                })
                world.queue("control", at((after_retreat, 56, 0.5)))
                clears_wall = after_retreat >= 0.50
                if clears_wall:
                    world.queue("control", at((-0.5, 57, 0.5)), {"released": True})
                ok, records = self.run_flow(world, nav_control.control_climb_stair, (-1, 0))
                self.assertTrue(records[0]["back"] and records[0]["sneak"])
                self.assertFalse(records[0].get("forward") or records[0].get("jump"))
                self.assertAlmostEqual(records[0]["yaw"], math.pi / 2)
                if clears_wall:
                    self.assertTrue(ok)
                    self.assertTrue(records[1]["forward"] and records[1]["jump"])
                    self.assertEqual(world.st["pos"], [-0.5, 57, 0.5])
                else:
                    self.assertFalse(ok)
                    self.assertEqual(len(records), 1)
                    self.assertEqual(world.st["pos"], [after_retreat, 56, 0.5])

    def test_flush_stair_face_rechecks_and_completes_two_backoff_pulses(self):
        for rear_floor in ("stone", "lava"):
            with self.subTest(rear_floor=rear_floor):
                world = ScriptedWorld(pos=(0.30, 56, 0.5), blocks={
                    (0, 55, 0): "stone", (-1, 56, 0): "stone", (-2, 56, 0): "stone",
                    (-3, 56, 0): "stone", (1, 54, 0): "stone",
                })

                def first_backoff(world, **_):
                    world.blocks[1, 54, 0] = rear_floor
                    return at((0.40, 56, 0.5))(world)

                world.queue("control", first_backoff)
                if rear_floor == "stone":
                    world.queue("control", at((0.60, 56, 0.5)), at((-0.5, 57, 0.5)), {"released": True})

                ok, records = self.run_flow(world, nav_control.control_climb_stair, (-1, 0))

                backoffs = [r for r in records if r.get("back")]
                self.assertTrue(all(r["sneak"] and not r.get("jump") for r in backoffs))
                self.assertEqual([r["ms"] for r in backoffs], [240, 150] if rear_floor == "stone" else [240])
                self.assertIs(ok, rear_floor == "stone")
                self.assertEqual([r["ms"] for r in records if r.get("jump")], [375] if ok else [])

    def test_close_stair_face_does_not_back_off_toward_unverified_ground(self):
        for face, rear_floor in ((0.30, "air"), (0.30, "lava"), (0.45, "air"), (0.45, "lava")):
            with self.subTest(face=face, rear_floor=rear_floor):
                world = ScriptedWorld(pos=(face, 56, 0.5), blocks={
                    (0, 55, 0): "stone", (-1, 56, 0): "stone", (-2, 56, 0): "stone", (1, 54, 0): rear_floor,
                })
                self.assertEqual(self.run_flow(world, nav_control.control_climb_stair, (-1, 0)), (None, []))

    def test_natural_stair_uses_short_pulse_when_only_the_tread_is_safe(self):
        for runout, lands_on_tread in (("pit", True), ("trunk", True), ("pit", False)):
            with self.subTest(runout=runout, lands_on_tread=lands_on_tread):
                blocks = {(0, 63, 0): "stone", (1, 64, 0): "stone"}
                if runout == "pit":
                    blocks[2, 61, 0] = "stone"
                else:
                    blocks.update({(2, y, 0): "oak_log" for y in range(65, 68)})
                world = ScriptedWorld(blocks=blocks)
                landing = (1.5, 65, 0.5) if lands_on_tread else (0.5, 64, 0.5)
                world.queue("control", at(landing), {"released": True})

                ok, records = self.run_flow(world, nav_control.control_climb_stair, (1, 0))

                self.assertIs(ok, lands_on_tread)
                self.assertEqual([r["ms"] for r in records if r.get("jump")], [250])

    def test_natural_stair_short_pulse_still_rejects_an_unsafe_tread(self):
        for floor_name in ("air", "water"):
            with self.subTest(floor=floor_name):
                world = ScriptedWorld(blocks={(0, 63, 0): "stone", (1, 64, 0): floor_name})
                self.assertEqual(self.run_flow(world, nav_control.control_climb_stair, (1, 0)), (None, []))

    def test_g291_off_center_landing_and_close_face_continue_up_staircase(self):
        world = ScriptedWorld(blocks=stairs() | {(5, y, 0): "stone" for y in (66, 67, 68)})
        world.queue("control", at((1.6, 65, 0.5)), {"released": True},
                    at((1.44, 65, 0.5)),
                    at((2.49, 66.8, 0.5), on_ground=False), at((2.49, 66, 0.5), on_ground=True, released=True),
                    at((3.4, 67, 0.5)), {"released": True})
        _, records = self.run_flow(world, _climb_out_stairs, target_y=72, max_steps=3)
        self.assertEqual([r["op"] for r in records], ["control"] * 7)
        self.assertTrue(records[2]["back"])
        self.assertTrue(all(350 <= r["ms"] <= 380 for r in records if r.get("jump")))
        self.assertEqual(world.st["pos"], [3.4, 67, 0.5])

    def test_turning_stair_can_recenter_away_from_unsupported_edge(self):
        blocks = {(15357, 51, 25617): "stone", (15358, 52, 25617): "stone",
                  (15359, 52, 25617): "stone", (15357, 54, 25618): "diorite"}
        target = (15358, 53, 25617)
        # /status rounds to one decimal; also exercise strict AABB overlap on one and two axes.
        for x, z in ((15357.6, 25617.8), (15357.6, 25617.85), (15357.15, 25617.85)):
            with self.subTest(x=x, z=z):
                pos = (x, 52, z)
                world = ScriptedWorld(pos=pos, blocks=blocks)
                session = world.session()
                climb = nav_control.control_climb_stair
                self.assertEqual(self.run_flow(world, climb, (1, 0), session=session), (None, []))
                center = nav_control.stair_recenter_target(session[0], pos, target)
                self.assertEqual(center, (15357.5, 52.0, 25617.5))

                world.st["pos"] = list(center)
                world.queue("control", at((15358.5, 53, 25617.5)), {"released": True})
                ok, records = self.run_flow(world, climb, (1, 0), session=session)
                self.assertTrue(ok)
                self.assertEqual([r["reason"] for r in records if r.get("jump")], ["climb_stair"])

    def test_turning_stair_recenter_still_requires_floor_clearance_and_safe_takeoff(self):
        blocks = {(0, 63, 0): "stone", (1, 64, 0): "stone", (2, 64, 0): "stone"}
        for cell, name in (((0, 63, 0), "air"), ((0, 65, 1), "stone"), ((1, 66, 0), "diorite")):
            with self.subTest(cell=cell, name=name):
                pos = (0.6, 64, 0.85)
                world = ScriptedWorld(pos=pos, blocks=blocks | {cell: name})
                ex, _ = world.session()
                self.assertIsNone(nav_control.stair_recenter_target(ex, pos, (1, 65, 0)))

    def test_g291_mine_retries_control_at_next_tread_after_local_fallback(self):
        for rejected in (False, True):
            with self.subTest(rejected=rejected):
                world = ScriptedWorld(blocks=stairs(), pos=(0.85 if rejected else 0.5, 64, 0.5))
                first = () if rejected else (at((0.59, 64, 0.5)), {"released": True})
                world.queue("control", *first, at((2.4, 66, 0.5)), {"released": True})
                world.queue("move_to", move_reply)
                _, records = self.run_flow(world, _climb_out_stairs, target_y=70, max_steps=2)
                self.assertEqual([r["op"] for r in records], ["control"] * len(first) + ["move_to", "control", "control"])
                self.assertEqual(world.st["pos"], [2.4, 66, 0.5])

    def test_mine_transient_touchdown_is_not_success(self):
        world = ScriptedWorld(blocks=stairs())
        world.queue("control", at((1.5, 65, 0.5)), at((0.7, 64, 0.5), released=True))
        world.queue("move_to", move_reply)
        _, records = self.run_flow(world, _climb_out_stairs, target_y=70, max_steps=1)
        self.assertEqual([r["op"] for r in records], ["control", "control", "move_to"])

    def test_shore_climb_is_preferred_in_recovery(self):
        world = ScriptedWorld(blocks={(0, 63, 0): "stone", (0, 64, 0): "water",
                                      (1, 64, 0): "dirt", (2, 64, 0): "dirt"})
        world.st.update(in_water=True, submerged=True, on_ground=False)
        world.queue("control", at((0.5, 64.75, 0.5), submerged=False),
                    at((1.5, 65, 0.5), in_water=False, on_ground=True), {"released": True})
        _, records = self.run_flow(world, nav.recover_move, (1.5, 65, 0.5))
        self.assertEqual([r.get("reason") for r in records], ["shore_float", "shore_climb", None])

    def test_shore_float_without_vertical_progress_never_pushes_into_bank(self):
        world = ScriptedWorld(pos=(0.7, 62.1, 0.5), blocks={
            (0, 61, 0): "stone", (0, 62, 0): "water", (1, 62, 0): "dirt", (2, 62, 0): "dirt",
        })
        world.st.update(in_water=True, submerged=False, on_ground=False)
        world.queue("control", at((0.7, 62.1, 0.5)))
        ok, records = self.run_flow(world, nav_control.control_shore_climb, (1, 63, 0))
        self.assertFalse(ok)
        self.assertEqual([r["reason"] for r in records], ["shore_float"])
        self.assertTrue(records[0]["jump"])
        self.assertFalse(records[0].get("forward"))

    def test_diagonal_shore_checks_both_corner_columns(self):
        blocks = {(x, y, z): "water" for x, z in ((0, 0), (1, 0), (0, 1)) for y in (61, 62)}
        blocks.update({(x, 62, z): "dirt" for x in (1, 2) for z in (1, 2)})
        for corner in ("water", "stone"):
            with self.subTest(corner=corner):
                world = ScriptedWorld(pos=(0.5, 62.8, 0.5), blocks=blocks | {(1, 62, 0): corner})
                world.st.update(in_water=True, submerged=False, on_ground=False)
                if corner == "water":
                    world.queue("control", at((1.5, 63, 1.5), in_water=False, on_ground=True), {"released": True})
                ok, records = self.run_flow(world, nav_control.control_shore_climb, (1, 63, 1))
                if corner == "water":
                    self.assertTrue(ok)
                    self.assertAlmostEqual(records[0]["yaw"], -3 * math.pi / 4)
                else:
                    self.assertEqual((ok, records), (None, []))

    def test_escape_burst_or_bounded_unsupported_fallback(self):
        for unsupported in (False, True):
            with self.subTest(unsupported=unsupported):
                world = ScriptedWorld(blocks=floor())
                world.st["nearest_hostile"] = {"name": "zombie", "dist": 3.0, "pos": [-2.5, 64, 0.5]}
                if unsupported:
                    world.queue("control", ApiError("unsupported_api", "old deployment"))
                    world.queue("move_to", move_reply)
                else:
                    world.queue("control", at((2.5, 64, 0.5)), at((4.5, 64, 0.5)), {"released": True})
                ok, records = self.run_flow(world, _fallback_escape_step, "flee")
                self.assertTrue(ok)
                self.assertEqual([r["op"] for r in records], ["control", "move_to"] if unsupported else ["control"] * 3)
                self.assertGreater(world.st["pos"][0], 0.5)
                if unsupported:
                    self.assertLessEqual(world.calls[-1][1]["timeout"], 2.2)
                else:
                    self.assertTrue(records[0]["sprint"] and records[0]["jump"])

    def test_flee_refuses_unsafe_runout(self):
        world = ScriptedWorld(blocks={(x, 63, z): "stone" for x in range(-1, 2) for z in range(-1, 2)})
        self.assertEqual(self.run_flow(world, nav_control.control_flee_burst, (-1.5, 64, 0.5)), (False, []))

    def test_surface_fallback_uses_vertical_control(self):
        world = ScriptedWorld(blocks={(0, 64, 0): "water"})
        world.st.update(in_water=True, submerged=True, on_ground=False)
        world.queue("control", at((0.5, 64.5, 0.5), submerged=False), {"released": True})
        ok, records = self.run_flow(world, _fallback_escape_step, "surface")
        self.assertTrue(ok)
        self.assertTrue(records[0]["jump"])
        self.assertFalse(records[0].get("forward"))

    def test_interrupted_control_does_not_release_over_safety_or_fall_back(self):
        world = ScriptedWorld(blocks=floor())
        world.queue("control", {"interrupted_by": "stop", "pos": world.st["pos"]})
        with self.assertRaises(Replan):
            self.run_flow(world, nav_control.control_step_to, (1.5, 64, 0.5))
        self.assertEqual([op for op, _ in world.calls], ["control"])
