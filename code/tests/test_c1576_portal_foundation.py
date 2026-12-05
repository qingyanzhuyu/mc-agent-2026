"""C-1576: no flat portal site must level a 4×1 foundation instead of giving up."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop import reset_world_memo
from mcagent.runtime import EnvBlocked
from mcagent.skills import base as skill_base
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_portal import _cast_portal_frame_from_lava, cast_leveled_foundation
from mcagent.skills.nether_site import _cell
from mcagent.skills.testing import drive
from test_portal_site import _CampWorld

# Stance cell.  The only diggable face is the four-wide, five-high wall at z=-1.
_START = (0, 64, 0)
_FACE = {(x, y, -1): "stone" for x in range(-1, 3) for y in range(64, 69)}
# One stone in every other candidate face keeps them rejected until the target face
# is leveled; they sit off the z=0 lateral work corridor the caster needs.
_BLOCKERS = {(0, 64, 1): "stone", (1, 64, -2): "stone", (1, 64, -3): "stone",
             (-1, 64, -2): "stone", (-1, 64, -3): "stone"}
# One low footing cell under the target sill, so the leveler has to fill as well as dig.
_LOW = (1, 63, -1)


def _world(case, **items):
    world = _CampWorld(case, items={"dirt": 0, **items}, extra={**_FACE, **_BLOCKERS})
    world.blocks.pop(_LOW)
    world.st.update(pos=[0.5, 64.0, 0.5], is_day=True, time_of_day=1000)
    return world


def _run(flow, ex, state, *, max_steps=900):
    result = {}

    def wrapper():
        result["value"] = yield from flow

    drive(wrapper(), ex, state, max_steps=max_steps)
    return result.get("value")


class GroundFoundationTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        skill_base._COOLDOWN.clear()
        self.addCleanup(skill_base._COOLDOWN.clear)

    def test_raised_face_is_dug_and_the_low_footing_filled_before_the_ring(self):
        # 13 cobblestone: dig the protruding 4×5 face, fill the missing footing cell,
        # then build the ten-cell ring on the leveled 4×1 foundation.
        world = _world(self, obsidian=10, cobblestone=13, flint_and_steel=1)
        ex, state = world.session()
        world.queue("interact", _CampWorld.ignite)

        with patch("mcagent.skills.nether_portal.worksite_candidates", return_value=iter(())):
            drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=400)

        frame = world.frame
        self.assertIsNotNone(frame, "the leveled foundation never produced a portal")
        self.assertEqual(frame.base, (-1, 64, -1))
        self.assertEqual({pos for pos, name in world.blocks.items() if name == "obsidian"},
                         set(frame.ring))
        digs = {tuple(call["pos"]): index for index, (op, call) in enumerate(world.calls)
                if op == "dig"}
        places = [(index, call) for index, (op, call) in enumerate(world.calls) if op == "place"]
        first_obsidian = next(index for index, call in places if call["item"] == "obsidian")
        self.assertIn((0, 64, -1), digs, "the raised sill block was not dug")
        self.assertLess(digs[(0, 64, -1)], first_obsidian)
        fill = [(index, call) for index, call in places
                if tuple(call["pos"]) == _LOW and call["item"] == "cobblestone"]
        self.assertTrue(fill, "the low footing cell was not filled with cobblestone")
        self.assertLess(fill[0][0], first_obsidian)

    def test_cast_flow_levels_the_foundation_then_reuses_the_same_frame(self):
        # No obsidian at all: the casting branch must first dig/fill the foundation,
        # then hand the leveled face back to the same casting loop.
        world = _world(self, obsidian=0, cobblestone=13, dirt=32,
                       water_bucket=1, bucket=1, lava_bucket=1)
        ex, state = world.session()
        start = _cell(state.st["pos"])
        self.assertEqual(start, _START)
        poured = []

        def paint(ex_, state_, frame, stand, front, item, missing, access, **kwargs):
            poured.append((frame, missing))
            for pos in frame.ring:
                world.blocks[pos] = "obsidian"
            return ()

        with patch("mcagent.skills.nether_portal.cast_frame_cells", new=paint):
            result = _run(cast_leveled_foundation(ex, state, start), ex, state)

        self.assertEqual(len(poured), 1, "the leveled face never reached the casting flow")
        frame, missing = poured[0]
        self.assertEqual(frame.base, (-1, 64, -1))
        self.assertEqual(len(missing), 10)
        self.assertIsNotNone(result)
        foot, stand = result
        self.assertEqual(stand, _START)
        self.assertIn(foot, (frame.at(1, 1), frame.at(2, 1)))
        digs = {tuple(call["pos"]) for op, call in world.calls if op == "dig"}
        self.assertIn((0, 64, -1), digs)
        placed = {tuple(call["pos"]) for op, call in world.calls if op == "place"}
        self.assertIn(_LOW, placed)

    def test_fewer_than_six_carried_blocks_still_env_blocks(self):
        world = _world(self, obsidian=0, cobblestone=5)
        ex, state = world.session()
        start = _cell(state.st["pos"])

        self.assertIsNone(_run(cast_leveled_foundation(ex, state, start), ex, state))
        self.assertNotIn("dig", [op for op, _ in world.calls])
        self.assertNotIn("place", [op for op, _ in world.calls])
        with self.assertRaisesRegex(EnvBlocked, "没找到平地"):
            _run(_cast_portal_frame_from_lava(ex, state, start), ex, state)

    def test_water_flooded_faces_still_env_block(self):
        water = {(x, y, z): "water" for x in range(-2, 4) for y in range(64, 69)
                 for z in range(-3, 3)}
        for cell in (_START, (_START[0], _START[1] + 1, _START[2])):
            water.pop(cell)
        world = _CampWorld(self, items={"dirt": 0, "cobblestone": 32}, extra=water)
        world.st.update(pos=[0.5, 64.0, 0.5], is_day=True, time_of_day=1000)
        ex, state = world.session()
        start = _cell(state.st["pos"])

        self.assertIsNone(_run(cast_leveled_foundation(ex, state, start), ex, state))
        self.assertNotIn("dig", [op for op, _ in world.calls])
        with self.assertRaisesRegex(EnvBlocked, "没找到平地"):
            _run(_cast_portal_frame_from_lava(ex, state, start), ex, state)


if __name__ == "__main__":
    unittest.main()
