from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.sightline import block_cell
from mcagent.skills.spawn_shelter import BuildSpawnShelter, shelter_blueprint
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import ShelterWork, memo_for


class _ExitWorld(GridWorld):
    def __init__(self, *, door=False, refuse_placement=False, refuse_open=False, exit_fault=None, obstacles=None):
        blocks = {(x, 63, z): "grass_block" for x in range(-3, 4) for z in range(-3, 4)}
        blocks.update(obstacles or {})
        items = {"cobblestone": 64}
        if door:
            items["oak_door"] = 1
        super().__init__(blocks=blocks, items=items)
        self.st["dimension"] = "overworld"
        self.door = None
        self.open = False
        self.refuse_placement = refuse_placement
        self.refuse_open = refuse_open
        self.exit_fault = exit_fault
        self.switches = []
        self.walks = []

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "oak_door":
            block["properties"] = {"open": self.open, "half": "lower" if tuple(pos) == self.door else "upper"}
        return block

    def place(self, item, pos=None, *, stop_on=None):
        if item == "oak_door" and self.refuse_placement:
            raise ApiError("place_failed", "door placement rejected")
        result = super().place(item, pos, stop_on=stop_on)
        if item == "oak_door":
            self.door = tuple(pos)
            x, y, z = pos
            self.blocks[x, y + 1, z] = item
        return result

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": pos}))
        if self.door is None or tuple(pos) not in (self.door, (self.door[0], self.door[1] + 1, self.door[2])):
            raise ApiError("bad_args", "not a door")
        before = self.open
        if not self.refuse_open:
            self.open = not before
        self.switches.append((block_cell(self.st["pos"]), self.open))
        return {"block": "oak_door", "before": {"open": before}, "changed": self.open != before,
                "after": {"name": "oak_door", "properties": {"open": self.open}}}

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        start, target = block_cell(self.st["pos"]), block_cell(pos)
        if rng == 0:
            if self.exit_fault and target == (0, 64, 3):
                if self.exit_fault == "path_not_found":
                    raise ApiError("path_not_found", "exit route rejected")
                return {"pos": pos}  # False positive: the actual status has not moved.
            if not self._connected(start, target):
                raise ApiError("path_not_found", "no supported route through the shell")
            self.walks.append((start, target))
        return super().move_to(x, z, y, entity_id, rng, pos, timeout, stop_on=stop_on)

    def control(self, *, forward, sneak, yaw, ms):
        # Model only the displacement and collision relevant to this passage.
        self.calls.append(("control", {"yaw": yaw, "ms": ms}))
        start = block_cell(self.st["pos"])
        x, y, z = self.st["pos"]
        dest = [x - math.sin(yaw) * ms * 0.00135, y, z - math.cos(yaw) * ms * 0.00135]
        target = block_cell(dest)
        if self._connected(start, target):
            self.st["pos"] = dest
            if start != target:
                self.walks.append((start, target))
        return {"pos": list(self.st["pos"])}

    def _connected(self, start, target):
        pending = [start]
        seen = {start}
        for x, y, z in pending:
            if (x, y, z) == target:
                return True
            for dx, dz in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                cell = x + dx, y, z + dz
                cx, cy, cz = cell
                if cell in seen or self.blocks.get((cx, cy - 1, cz)) not in {"grass_block", "cobblestone"}:
                    continue
                clear = {"air", "oak_door"} if self.open else {"air"}
                if all(self.blocks.get((cx, cy + dy, cz), "air") in clear for dy in (0, 1)):
                    seen.add(cell)
                    pending.append(cell)
        return False


class SpawnShelterExitTests(unittest.TestCase):
    def test_no_door_or_rejected_placement_keeps_witnessed_exit(self):
        for door in (False, True):
            with self.subTest(door=door):
                world = _ExitWorld(door=door, refuse_placement=door)
                ex, state = world.session()
                skill = BuildSpawnShelter()
                drive(skill, ex, state)
                self.assertEqual(skill.verify_done(state), "")
                self.assertEqual(block_cell(world.st["pos"]), (0, 64, 3))
                self.assertIn(((0, 64, 1), (0, 64, 2)), world.walks)
                self.assertIn(((0, 64, 2), (0, 64, 3)), world.walks)
                self.assertTrue(world._connected((0, 64, 0), (0, 64, 3)))

    def test_unsafe_aprons_rejected_before_mutating_world(self):
        for dy, block in ((-1, "air"), (0, "water"), (1, "stone")):
            with self.subTest(block=block):
                obstacles = {(x, 64 + dy, z): block for x, z in ((0, 3), (0, -3), (3, 0), (-3, 0))}
                world = _ExitWorld(obstacles=obstacles)
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(BuildSpawnShelter(), ex, state)
                self.assertFalse(world.calls)
                self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))

    def test_unsafe_default_apron_rotates_the_whole_blueprint(self):
        world = _ExitWorld(obstacles={(0, 63, 3): "air"})
        ex, state = world.session()
        skill = BuildSpawnShelter()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        outside = block_cell(world.st["pos"])
        self.assertNotEqual(outside, (0, 64, 3))
        self.assertEqual(abs(outside[0]) + abs(outside[2]), 3)
        self.assertTrue(world._connected((0, 64, 0), outside))
        self.assertEqual(world.blocks[0, 64, 2], "cobblestone")
        camp = memo_for(state).get_camp(dimension="overworld")
        dx, dz = outside[0] // 3, outside[2] // 3
        self.assertNotIn(tuple(camp["mine_entry"]), [(i * dx, 63, i * dz) for i in (1, 2, 3)])

    def test_no_bypass_means_existing_door_item_is_not_used_to_close_the_only_exit(self):
        obstacles = {(x, 63, z): "air" for x, z in ((0, -3), (3, 0), (-3, 0))}
        world = _ExitWorld(door=True, obstacles=obstacles)
        ex, state = world.session()
        skill = BuildSpawnShelter()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertTrue(world._connected((0, 64, 0), (0, 64, 3)))
        self.assertEqual(world.items["oak_door"], 1)

    def test_rejected_or_false_success_crossing_does_not_upgrade_camp(self):
        for fault in ("path_not_found", "false_success"):
            with self.subTest(fault=fault):
                world = _ExitWorld(exit_fault=fault)
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(BuildSpawnShelter(), ex, state)
                self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
                self.assertTrue(world._connected((0, 64, 0), (0, 64, 3)))

    def test_operable_door_opens_from_both_sides_and_finishes_closed_outside(self):
        world = _ExitWorld(door=True)
        ex, state = world.session()
        skill = BuildSpawnShelter()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertIn(((0, 64, 1), True), world.switches)
        self.assertIn(((0, 64, 3), True), world.switches)
        self.assertEqual(world.switches[-1], ((0, 64, 3), False))
        self.assertIn(((0, 64, 3), (0, 64, 2)), world.walks)
        self.assertIn(((0, 64, 2), (0, 64, 1)), world.walks)
        self.assertEqual(block_cell(world.st["pos"]), (0, 64, 3))
        self.assertFalse(world._connected((0, 64, 0), (0, 64, 3)))

    def test_door_that_will_not_open_leaves_a_supported_bypass(self):
        world = _ExitWorld(door=True, refuse_open=True)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(BuildSpawnShelter(), ex, state)
        self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
        self.assertIsNotNone(world.door)
        actual = block_cell(world.st["pos"])
        self.assertTrue(any(world._connected(actual, (x, 64, z)) for x, z in ((3, 0), (-3, 0), (0, -3))))

    def test_exit_crossing_does_not_promote_if_a_confirmed_wall_disappears(self):
        wall = (-2, 64, -2)

        class DamagedShellWorld(_ExitWorld):
            def move_to(self, *args, pos=None, **kwargs):
                receipt = super().move_to(*args, pos=pos, **kwargs)
                if block_cell(pos) == (0, 64, 3) and (0, 66, 0) in self.blocks:
                    self.blocks.pop(wall, None)  # Damage on the post-build exit, not a construction lap.
                return receipt

        world = DamagedShellWorld()
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "shell_not_verified"):
            drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(world.walks[-1], ((0, 64, 2), (0, 64, 3)))
        self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))

    def _build_until_exit(self, world):
        ex, state = world.session()
        skill = BuildSpawnShelter()
        for _ in range(200):
            if skill.step(ex, state):
                break
            if skill.last["op"] == "shelter_exit_verified":
                return skill, ex, state
        self.fail("no witnessed exit")

    def test_complete_shell_repairs_supported_edge_and_interior_cover_after_exit(self):
        # The shallow recess beside the apron exposes the floor's side face.
        world = _ExitWorld(obstacles={(1, 63, 3): "air", (1, 62, 3): "stone"})
        skill, ex, state = self._build_until_exit(world)

        floor, cover = (1, 63, 2), (1, 64, 0)
        world.blocks.update({floor: "snow", (1, 62, 2): "stone", cover: "short_grass"})
        steps = drive(skill, ex, state)

        repair = next(step for step in steps if step["op"] == "shelter_shell_repair")
        self.assertEqual(repair["floor"], [{"pos": list(floor), "block": "snow"}])
        self.assertEqual(repair["airspace"], [{"pos": list(cover), "block": "short_grass"}])
        self.assertEqual(world.blocks[floor], "cobblestone")
        self.assertNotIn(cover, world.blocks)
        self.assertEqual(memo_for(state).get_camp(dimension="overworld")["shelter_tier"], 1)
        self.assertEqual(block_cell(state.pos), (0, 64, 3))

    def test_complete_shell_does_not_edit_water_or_unbacked_floor(self):
        floor, below, cover = (1, 63, 2), (1, 62, 2), (1, 64, 0)
        for material, support in (("water", "stone"), ("air", "air"), ("ice", "water")):
            with self.subTest(material=material, support=support):
                world = _ExitWorld()
                skill, ex, state = self._build_until_exit(world)

                world.blocks.update({floor: material, below: support, cover: "short_grass"})
                before = len(ex.acts)
                self.assertFalse(skill.step(ex, state))
                self.assertEqual(skill.last["op"], "shelter_shell_unverified")
                self.assertEqual(skill.last["confirmed"], 55)
                self.assertEqual(skill.last["floor"], [{"pos": list(floor), "block": material}])
                with self.assertRaisesRegex(Replan, "shell_terrain_not_verified"):
                    drive(skill, ex, state)
                self.assertEqual(len(ex.acts), before)
                memo = memo_for(state)
                self.assertIsNone(memo.get_camp(dimension="overworld"))
                work, = memo.shelter_works(dimension="overworld", server=None)
                self.assertEqual(len(work.confirmed), 55)

    def test_resume_complete_shell_clears_obstructed_doorway_before_crossing(self):
        center, outer = (0, 64, 0), (0, 64, 3)
        bp = shelter_blueprint(*center)
        shell = {*bp["wall_cells"], *bp["roof_cells"]}
        blocked = bp["door_cells"][1]
        world = _ExitWorld(obstacles={**dict.fromkeys(shell, "cobblestone"), blocked: "oak_leaves"})
        world.st["pos"] = [0.5, 64.0, 3.5]
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_shelter_work(
            ShelterWork(center, (0, 1), shell, outer, foundation_ready=True),
            dimension="overworld", server=None,
        )

        steps = drive(BuildSpawnShelter(), ex, state)

        self.assertEqual([(act, tuple(args["pos"])) for act, args in world.calls if act in ("dig", "place")],
                         [("dig", blocked)])
        ops = [step["op"] for step in steps]
        self.assertLess(ops.index("dig"), ops.index("shelter_exit_verified"))
        self.assertEqual(memo.get_camp(dimension="overworld")["shelter_tier"], 1)
        self.assertEqual(block_cell(state.pos), outer)

    def test_trial_is_recoverable_even_if_skill_is_cut_at_first_place_yield(self):
        world = _ExitWorld()
        ex, state = world.session()
        skill = BuildSpawnShelter()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "place")
        trial = tuple(skill.last["pos"])
        skill.abort()
        self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
        with patch("mcagent.skills.spawn_shelter.select_shelter_site", side_effect=AssertionError("selected a new site")):
            drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(sum(op == "place" and tuple(args["pos"]) == trial for op, args in world.calls), 1)
        self.assertEqual(memo_for(state).get_camp(dimension="overworld")["shelter_tier"], 1)

    def test_trial_and_wall_place_use_observed_block_after_timeout_without_repeating(self):
        delayed = {(-2, 64, -2), (2, 64, 2)}

        class DelayedConfirmationWorld(_ExitWorld):
            def place(self, item, pos=None, *, stop_on=None):
                receipt = super().place(item, pos, stop_on=stop_on)
                if tuple(pos) in delayed:
                    raise ApiError("place_failed", "blockUpdate did not fire within timeout")
                return receipt

        world = DelayedConfirmationWorld()
        ex, state = world.session()
        skill = BuildSpawnShelter()
        steps = drive(skill, ex, state)
        recovered = [tuple(step["pos"]) for step in steps if step.get("confirmed_after_error")]
        self.assertCountEqual(recovered, delayed)
        self.assertEqual(ex.acts.count("place"), 55)
        self.assertEqual(skill.verify_done(state), "")
