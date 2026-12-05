"""C-1527: a full obsidian stack in a one-wide mine shaft carves its own portal face."""
from __future__ import annotations

import unittest
from math import floor

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_portal_gallery import gallery_exhausted, gallery_failures
from mcagent.skills.nether_portal_recovery import needs_surface_portal_cast
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_nether import _arrive, _move
from test_portal_site import _CLIFF, _CampWorld

_TUNNEL = {(x, 54, 0) for x in range(-9, 11)} | {(x, 55, 0) for x in range(-9, 11)}


def _tunnel_blocks(hazards=None):
    blocks = {cell: "stone" for x in range(-9, 11) for y in range(48, 64) for z in range(-4, 5)
              if (cell := (x, y, z)) not in _TUNNEL}
    # ``None`` removes a cell (open air); a name overrides it (lava/water/gravel).
    for cell, name in (hazards or {}).items():
        if name is None:
            blocks.pop(cell, None)
        else:
            blocks[cell] = name
    return blocks


class _TunnelWorld(_CampWorld):
    """A two-high shaft at y=54 with solid stone walls on both z sides."""

    def __init__(self, case, *, hazards=None):
        super().__init__(case, items={"obsidian": 10, "flint_and_steel": 1, "diamond_pickaxe": 1,
                                      "cobblestone": 64, "dirt": 64},
                         extra=_tunnel_blocks(hazards))
        self.st.update(pos=[0.5, 54, 0.5], is_day=True, time_of_day=1000)

    def session(self):
        ex, state = super().session()
        remember_underground(state)
        return ex, state


class GalleryPortalTests(unittest.TestCase):
    def _drive(self, world, ex, state, *, enter):
        overworld = {}

        def move(x=None, z=None, *, pos, **kwargs):
            if world.blocks.get(tuple(map(floor, pos))) == "nether_portal":
                overworld.update(world.blocks)
                return _arrive()(world, pos=pos)
            return _move(world, x=x, z=z, pos=pos, **kwargs)

        world.move_to = move
        world.queue("interact", _CampWorld.ignite)
        if enter:
            world.queue("advancements", {"advancements": [
                {"id": "minecraft:story/enter_the_nether", "status": "completed"},
            ]})
        steps = drive(BuildAndEnterPortal() if enter else BuildAndEnterPortal(build_only=True),
                      ex, state, max_steps=1200)
        return overworld, steps

    @staticmethod
    def _front(frame, start):
        if frame.axis == "x":
            return 0, 1 if frame.base[2] < start[2] else -1
        return 1 if frame.base[0] < start[0] else -1, 0

    def test_underground_gallery_carves_a_backed_face_and_enters(self):
        world = _TunnelWorld(self)
        ex, state = world.session()
        self.assertFalse(needs_surface_portal_cast(state))

        overworld, steps = self._drive(world, ex, state, enter=True)

        frame = world.frame
        self.assertIsNotNone(frame)
        self.assertEqual({pos for pos, name in overworld.items() if name == "obsidian"}, set(frame.ring))
        self.assertEqual({pos for pos, name in overworld.items() if name == "nether_portal"},
                         set(frame.inside))
        self.assertEqual(state.count("obsidian"), 0)
        self.assertEqual(world.st["dimension"], "minecraft:the_nether")
        self.assertEqual(memo_for(state).active_portals(dimension="the_nether"), ((80, 50, -31),))
        self.assertEqual(steps[-1]["op"], "portal_landing")
        self.assertTrue(steps[-1]["advancement_confirmed"])

        front = self._front(frame, (0, 54, 0))
        face = {frame.at(u, v) for u in range(4) for v in range(5)}
        room = {(x + front[0], y, z + front[1]) for x, y, z in face}
        dug = {tuple(call["pos"]) for op, call in world.calls if op == "dig"}
        self.assertTrue(face <= dug, "portrait face was not fully cut")
        self.assertTrue({cell for cell in room if cell[1] >= 56} <= dug, "upper work room was not cut")
        self.assertTrue(all(cell not in overworld for cell in room))
        places = [call for op, call in world.calls if op == "place" and call["item"] == "obsidian"]
        self.assertEqual(len(places), 10)
        world.assert_exhausted()

    def test_gravel_and_cave_wall_is_skipped_for_the_other_side(self):
        world = _TunnelWorld(self, hazards={(-1, 55, -1): "gravel", (-1, 59, -1): "air"})
        ex, state = world.session()

        self._drive(world, ex, state, enter=False)

        frame = world.frame
        self.assertIsNotNone(frame)
        self.assertEqual(frame.base[2], 1, "built through the hazardous north wall")
        self.assertNotIn((-1, 55, -1), {tuple(call["pos"]) for op, call in world.calls if op == "dig"})
        self.assertFalse(gallery_exhausted(state))
        self.assertFalse(needs_surface_portal_cast(state))
        entry, = memo_for(state).active_portals(dimension="overworld")
        self.assertIn(entry, (frame.at(1, 1), frame.at(2, 1)))
        self.assertEqual(world.st["dimension"], "overworld")
        self.assertTrue(set(frame.ring) <= set(world.blocks))
        world.assert_exhausted()

    def test_open_face_with_air_backing_builds_in_place(self):
        # North wall is only one block high (y=54); above it is open air and the cave
        # behind it is empty.  C-1553 must not call that face air "undiggable".
        open_face = {}
        for x in range(-6, 9):
            for y in range(54, 59):
                open_face[(x, y, -2)] = None
                if y >= 55:
                    open_face[(x, y, -1)] = None
        world = _TunnelWorld(self, hazards=open_face)
        ex, state = world.session()

        self._drive(world, ex, state, enter=True)

        frame = world.frame
        self.assertIsNotNone(frame, "open face with air backing was still rejected")
        self.assertEqual(frame.base[2], -1, "did not build through the open north face")
        places = [call for op, call in world.calls if op == "place" and call["item"] == "obsidian"]
        self.assertEqual(len(places), 10)
        world.assert_exhausted()

    def test_lava_behind_the_face_rejects_that_wall(self):
        # Both z walls have a lava cell exactly behind the door plane.
        world = _TunnelWorld(self, hazards={(-1, 54, -2): "lava", (-1, 54, 2): "lava"})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=400)

        reasons = " | ".join(gallery_failures(state).values())
        self.assertIn("门框后一格", reasons)
        self.assertIn("lava", reasons)
        self.assertIsNone(world.frame)
        self.assertNotIn("dig", [op for op, _ in world.calls])

    def test_two_rejected_walls_return_to_the_surface(self):
        world = _TunnelWorld(self, hazards={(-1, 55, -1): "lava", (-1, 55, 1): "water"})
        ex, state = world.session()
        self.assertFalse(needs_surface_portal_cast(state))

        with self.assertRaises(EnvBlocked) as caught:
            drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=400)

        self.assertIn("地下门厅四向邻墙均不合格", str(caught.exception))
        self.assertEqual(caught.exception.missing_predicate, "safe_portal_site")
        self.assertEqual(caught.exception.wake_on, "cooldown")
        # Two real faces (both z sides) plus the "no further face" sentinel.
        self.assertEqual(len(gallery_failures(state)), 3)
        self.assertTrue(any(axis == "all" for _wall, axis in gallery_failures(state)))
        self.assertTrue(gallery_exhausted(state))
        self.assertTrue(needs_surface_portal_cast(state))
        self.assertTrue(RulePlanner._requires_surface_skill("build_and_enter_portal", state))
        self.assertNotIn("dig", [op for op, _ in world.calls])
        self.assertIsNone(world.frame)

    def test_surface_site_search_uses_thirty_two_blocks(self):
        world = _CampWorld(self, items={"obsidian": 10}, extra=_CLIFF)
        ex, state = world.session()
        world.queue("interact", _CampWorld.ignite)

        drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=1600)

        radii = [kwargs["radius"] for op, kwargs in world.calls
                 if op == "find_blocks" and "obsidian" in (kwargs.get("types") or ())]
        self.assertIn(32, radii)
        self.assertNotIn(16, radii)
        world.assert_exhausted()


if __name__ == "__main__":
    unittest.main()
