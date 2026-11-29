"""C-101: a distant skeleton pins a low-health bot in a dry pit."""
from __future__ import annotations

import math
import unittest

from mcagent.client import ApiError
from mcagent.skills.escape import _flee_hostile
from mcagent.skills.safety_escape import EmergencyEscape
from mcagent.skills.testing import GridWorld, drive


class PitWorld(GridWorld):
    def __init__(self, *, slit=False, items=None, move_error="path_not_found", fake_climb=False):
        blocks = {(x, 63, z): "stone" for x in range(-5, 6) for z in range(-5, 6)}
        blocks.update({
            (x, y, z): "stone"
            for x in range(-5, 6) for z in range(-5, 6) if max(abs(x), abs(z)) >= 2
            for y in range(64, 67) if not (slit and x >= 2 and y == 65 and z == 0)
        })
        super().__init__(blocks=blocks, items=items)
        self.st["health"] = 3.2
        self.skeleton = [10.5, 64.0 if slit else 67.0, 0.5]
        self.move_error = move_error
        self.fake_climb = fake_climb

    def status(self, timeout=10):
        st = super().status(timeout)
        st["nearest_hostile"] = {
            "id": 1, "name": "skeleton", "pos": self.skeleton,
            "dist": math.dist(st["pos"], self.skeleton),
        }
        return st

    def control(self, **keys):
        self.calls.append(("control", keys))
        return {"pos": self.st["pos"][:], "moved": 0}

    def place(self, item, pos=None, *, stop_on=None):
        x, y, z = pos
        if (x, y - 1, z) not in self.blocks:
            raise ApiError("no_support", "fixture requires a supported stair or barricade")
        return super().place(item, pos, stop_on=stop_on)

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        x, y, z = map(math.floor, pos)
        cx, cy, cz = map(math.floor, self.st["pos"])
        if (
            y > 64 and 0 <= y - cy <= 1 and abs(x - cx) + abs(z - cz) == 1
            and (x, y - 1, z) in self.blocks and (x, y, z) not in self.blocks
            and (x, y + 1, z) not in self.blocks
        ):
            if self.fake_climb:
                return {"pos": pos}
            return super().move_to(pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
        self.calls.append(("move_to", {"pos": pos}))
        raise ApiError(self.move_error, "no horizontal exit from the pit")


def flee(world):
    ex, state = world.session()
    results = []
    flow = _flee_hostile(ex, state)

    def capture_result():
        results.append((yield from flow))

    steps = drive(capture_result(), ex)
    return results[0], steps


class RangedPitEscapeTests(unittest.TestCase):
    def assert_stalled_before_edit(self, steps):
        first_edit = next(i for i, step in enumerate(steps) if step["op"] in ("place", "dig"))
        before = steps[:first_edit]
        self.assertTrue(any(step.get("error_code") == "path_not_found" for step in before))
        self.assertGreaterEqual(sum(step["op"] == "control" for step in before), 2)

    def test_builds_cover_after_horizontal_escape_fails(self):
        for count in (1, 2):
            with self.subTest(count=count):
                world = PitWorld(slit=True, items={"dirt": count})
                if count == 1:
                    world.blocks[(1, 64, 0)] = "stone"
                ok, steps = flee(world)
                self.assertTrue(ok)
                self.assert_stalled_before_edit(steps)
                self.assertEqual(world.blocks.get((1, 65, 0)), "dirt")
                self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])

    def test_climbs_to_rim_when_existing_wall_blocks_placement(self):
        world = PitWorld(items={"cobblestone": 4})
        ex, state = world.session()
        steps = drive(EmergencyEscape(intent="flee"), ex, state)
        self.assert_stalled_before_edit(steps)
        self.assertEqual(world.st["pos"], [-1.5, 67.0, 0.5])

    def test_confirmed_rim_exit_counts_before_reaching_generic_flee_distance(self):
        world = PitWorld(items={"cobblestone": 4})
        world.skeleton = [4.05, 67.0, 0.5]  # 4.65m at the bottom, 5.55m on the rim
        ex, state = world.session()
        skill = EmergencyEscape(intent="flee")
        steps = drive(skill, ex, state)
        self.assert_stalled_before_edit(steps)
        self.assertEqual(world.st["pos"], [-1.5, 67.0, 0.5])
        self.assertEqual(skill.verify_done(state), "")

    def test_one_reachable_dig_creates_stair_to_rim_without_materials(self):
        world = PitWorld()
        world.blocks[(-1, 64, 0)] = "stone"
        world.blocks[(-1, 65, 0)] = "dirt"
        del world.blocks[(-2, 66, 0)]
        ok, steps = flee(world)
        self.assertTrue(ok)
        self.assert_stalled_before_edit(steps)
        self.assertNotIn((-1, 65, 0), world.blocks)
        self.assertEqual(world.st["pos"], [-1.5, 66.0, 0.5])

    def test_unconfirmed_climb_does_not_count_as_escape(self):
        world = PitWorld(items={"cobblestone": 4}, fake_climb=True)
        ok, steps = flee(world)
        self.assert_stalled_before_edit(steps)
        self.assertFalse(ok)
        self.assertEqual(world.st["pos"], [0.5, 64.0, 0.5])

    def test_timeout_does_not_trigger_terrain_edit(self):
        world = PitWorld(slit=True, items={"dirt": 2}, move_error="move_timeout")
        ok, _ = flee(world)
        self.assertFalse(ok)
        self.assertEqual(world.items, {"dirt": 2})
