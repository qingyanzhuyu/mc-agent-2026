"""Offline checks for preparing a camp portal site and building or casting its frame."""
from __future__ import annotations

import unittest
from math import dist, floor
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.nether_portal import Frame
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from test_nether import NetherWorld, _activate, _arrive, _equip, _gateway_pour_target

_CAMP = (0, 64, 0)
_CHEST = (-2, 64, -2)
_START = (0.5, 64, -0.5)
_SOLID = {"stone", "obsidian", "cobblestone", "dirt"}
_CLIFF = {(x, y, z): "stone" for x in range(-3, 5) for y in range(64, 69) for z in (1, 2)}


def _side_cells(pos):
    x, y, z = pos
    return ((x - 1, y, z), (x + 1, y, z), (x, y, z - 1), (x, y, z + 1))


def _face(frame):
    return {frame.at(u, v) for u in range(4) for v in range(5)}


def _front(world, frame):
    sx, _, sz = map(floor, world.st["pos"])
    x, _, z = frame.base
    return (0, sz - z) if frame.axis == "x" else (sx - x, 0)


def _apron(frame, front):
    dx, dz = front
    return {(x + dx, y, z + dz) for x, y, z in (frame.at(u, 0) for u in range(4))}


def _backing(frame, front):
    dx, dz = front
    return {(x - dx, y, z - dz) for x, y, z in _face(frame)}


class _CampWorld(NetherWorld):
    def __init__(self, case, *, items=None, extra=None, observed=()):
        ground = {(x, 63, z): "stone" for x in range(-16, 17) for z in range(-16, 17)}
        super().__init__(items={"diamond_pickaxe": 1, "dirt": 64, "flint_and_steel": 1, **(items or {})},
                         extra={**ground, _CHEST: "chest", **(extra or {})}, observed=observed)
        self.st.update(pos=list(_START), is_day=True, time_of_day=1000)
        self.case = case
        self.frame = None

    def session(self):
        ex, state = super().session()
        memo_for(state).set_camp(_CAMP, chest=_CHEST, shelter_tier=1)
        return ex, state

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        name = self.blocks.get(tuple(pos))
        self.case.assertIsNotNone(name, f"digging an empty cell at {pos}")
        self.case.assertNotIn(name, {"chest", "lava", "water", "obsidian"})
        return GridWorld.dig(self, pos, collect=collect, tool=tool, stop_on=stop_on)

    def equip(self, item, slot="hand", *, stop_on=None):
        GridWorld.equip(self, item, slot, stop_on=stop_on)
        return _equip(self, item=item, slot=slot)

    def place(self, item, pos=None, *, stop_on=None):
        x, y, z = target = tuple(pos)
        self.case.assertNotIn(target, self.blocks)
        self.case.assertTrue(any(self.blocks.get(cell) in _SOLID
                                 for cell in (*_side_cells(target), (x, y - 1, z), (x, y + 1, z))),
                             f"no attachment for {item} at {target}")
        return GridWorld.place(self, item, pos, stop_on=stop_on)

    def ignite(self, *, pos, item, **kwargs):
        self.case.assertIsNone(self.frame, "the frame was already ignited")
        x, y, z = tuple(pos)
        obsidian = {p for p, name in self.blocks.items() if name == "obsidian"}
        candidates = [Frame(base, axis) for u in (1, 2)
                      for base, axis in (((x - u, y, z), "x"), ((x, y, z - u), "z"))]
        frames = [frame for frame in candidates if set(frame.ring) == obsidian]
        self.case.assertEqual(len(frames), 1, f"ignition at {pos} without one ten-cell ring")
        self.frame = frames[0]
        self.case.assertTrue(all(p not in self.blocks for p in self.frame.inside), "portal interior is blocked")
        result = _activate(self.frame)(self, pos=pos, item=item, **kwargs)
        self.observed += self.frame.inside
        self.properties.update({p: {"axis": self.frame.axis} for p in self.frame.inside})
        return result


class _BucketActions:
    """Gateway face selection and the ordinary, contained two-high cooling mold."""

    def __init__(self, case, sources):
        self.case = case
        self.sources = set(sources)
        self.fetched = set()
        self.poured = set()
        self.recovered = set()
        self.live_lava = None

    def __call__(self, world, *, pos, item, **kwargs):
        x, y, z = target = tuple(pos)
        world._need(item)
        feet = tuple(map(floor, world.st["pos"]))
        self.case.assertNotIn(feet, world.blocks)
        self.case.assertNotIn((feet[0], feet[1] + 1, feet[2]), world.blocks)
        self.case.assertIn(world.blocks.get((feet[0], feet[1] - 1, feet[2])), _SOLID)
        if item == "lava_bucket":
            self.case.assertIsNone(self.live_lava)
            self.case.assertNotIn(target, self.poured)
            self.case.assertEqual(_gateway_pour_target(world, target), target)
            self.case.assertNotIn(target, world.blocks)
            self.case.assertTrue(all(world.blocks.get(cell) in _SOLID
                                     for cell in (*_side_cells(target), (x, y - 1, z))))
            world.blocks[target] = "lava"
            world.properties[target] = {"level": 0}
            self.poured.add(target)
            self.live_lava = target
            gained = "bucket"
        elif item == "water_bucket":
            self.case.assertIsNotNone(self.live_lava)
            lx, ly, lz = self.live_lava
            target = _gateway_pour_target(world, target)
            self.case.assertNotEqual(tuple(pos), target, "water must use the side-click mold")
            self.case.assertLessEqual(dist(world.st["pos"], pos), 3.5)
            self.case.assertEqual(target, (lx, ly + 2, lz))
            drop = (lx, ly + 1, lz)
            self.case.assertNotIn(target, world.blocks)
            self.case.assertNotIn(drop, world.blocks)
            self.case.assertTrue(all(world.blocks.get(cell) in _SOLID for cell in _side_cells(drop)))
            self.case.assertEqual(world.blocks[self.live_lava], "lava")
            world.blocks[self.live_lava] = "obsidian"
            del world.properties[self.live_lava]
            self.live_lava = None
            world.blocks[target] = "water"
            world.properties[target] = {"level": 0}
            gained = "bucket"
        else:
            self.case.assertEqual(item, "bucket")
            self.case.assertEqual(world.properties.pop(target), {"level": 0})
            if target in self.sources:
                self.case.assertNotIn(target, self.fetched)
                self.case.assertEqual(world.blocks.pop(target), "lava")
                self.fetched.add(target)
                gained = "lava_bucket"
            else:
                cooled = (x, y - 2, z)
                self.case.assertIn(cooled, self.poured)
                self.case.assertNotIn(cooled, self.recovered)
                self.case.assertEqual(world.blocks.get(cooled), "obsidian")
                self.case.assertEqual(world.blocks.pop(target), "water")
                self.recovered.add(cooled)
                gained = "water_bucket"
        world.items[item] -= 1
        world.items[gained] = world.items.get(gained, 0) + 1
        return {"target": list(target), "changed": True}


class PortalSiteTests(unittest.TestCase):
    def _finish(self, world, ex, state):
        drive(BuildAndEnterPortal(build_only=True), ex, state, max_steps=1600)
        frame = world.frame
        self.assertIsNotNone(frame)
        self.assertEqual({p for p, name in world.blocks.items() if name == "nether_portal"}, set(frame.inside))
        entry, = memo_for(state).active_portals(dimension="overworld")
        self.assertIn(entry, (frame.at(1, 1), frame.at(2, 1)))
        self.assertEqual(world.st["dimension"], "overworld")
        self.assertEqual(world.blocks[_CHEST], "chest")
        world.assert_exhausted()
        return frame

    def test_excavates_a_backed_camp_face_then_places_obsidian(self):
        world = _CampWorld(self, items={"obsidian": 10}, extra=_CLIFF)
        ex, state = world.session()
        world.queue("interact", _CampWorld.ignite)

        frame = self._finish(world, ex, state)

        face = _face(frame)
        self.assertTrue(face <= _CLIFF.keys(), "built in open space instead of excavating the stone face")
        digs = {tuple(call["pos"]): i for i, (op, call) in enumerate(world.calls) if op == "dig"}
        first_obsidian = next(i for i, (op, call) in enumerate(world.calls)
                              if op == "place" and call["item"] == "obsidian")
        self.assertTrue(all(cell in digs and digs[cell] < first_obsidian for cell in face))
        self.assertTrue(all(p not in world.blocks for p in face - set(frame.ring) - set(frame.inside)))
        self.assertIn(_CAMP, _apron(frame, _front(world, frame)))
        self.assertTrue(all(world.blocks.get(p) == "stone" for p in _backing(frame, _front(world, frame))))
        self.assertEqual(state.count("obsidian"), 0)

    def test_levels_uneven_front_before_placing_ring(self):
        raised = (1, 64, 0)  # Leave the middle of the apron dry and within approach distance.
        low = (-1, 63, 0)
        world = _CampWorld(self, items={"obsidian": 10}, extra={**_CLIFF, raised: "dirt", (-1, 62, 0): "stone"})
        world.blocks.pop(low)
        ex, state = world.session()
        world.queue("interact", _CampWorld.ignite)

        frame = self._finish(world, ex, state)

        apron = _apron(frame, _front(world, frame))
        self.assertIn(raised, apron)
        first_obsidian = next(i for i, (op, call) in enumerate(world.calls)
                              if op == "place" and call["item"] == "obsidian")
        self.assertIn(raised, {tuple(call["pos"]) for op, call in world.calls[:first_obsidian] if op == "dig"})
        self.assertIn(low, {tuple(call["pos"]) for op, call in world.calls[:first_obsidian] if op == "place"})
        for ax, ay, az in apron:
            support = (ax, ay - 1, az)
            self.assertEqual(world.blocks[support], "dirt" if support == low else "stone")
            self.assertNotIn((ax, ay, az), world.blocks)
            self.assertNotIn((ax, ay + 1, az), world.blocks)
            self.assertNotIn((ax, ay + 2, az), world.blocks)

    def test_casts_ten_cells_with_one_lava_bucket_and_remembered_sources(self):
        # Spread individual sources west of the work stairs, not under a tread or along the portal sill.
        sources = {(x, 63, z): "lava" for x in (-10, -8, -6, -4) for z in (-6, -4, -2)}
        world = _CampWorld(self, items={"lava_bucket": 1, "water_bucket": 1, "dirt": 20, "cobblestone": 32},
                           extra={**sources, (0, 64, 2): "short_grass"},
                           observed=((-4, 63, -4), (-6, 63, -4)))
        original = world.blocks.copy()
        ex, state = world.session()
        memo = memo_for(state)
        for cell in sources:
            world.properties[cell] = {"level": 0}
            memo.record_seen("lava_source", world.get_block(cell)["name"], cell)
        self.assertEqual(state.count("obsidian"), 0)
        actions = _BucketActions(self, sources)
        # Ten lava/water/recovery cycles, with nine trips to sources and no temporary water reservoir.
        world.queue("interact", *([actions] * 39), _CampWorld.ignite)

        frame = self._finish(world, ex, state)

        self.assertEqual(actions.poured, set(frame.ring))
        self.assertEqual(actions.recovered, set(frame.ring))
        self.assertEqual(len(actions.fetched), 9)
        self.assertEqual(state.count("water_bucket"), 1)
        self.assertEqual(state.count("bucket"), 1)
        self.assertEqual(state.count("lava_bucket"), 0)
        self.assertEqual(state.count("obsidian"), 0)
        # C-1616 起到了池边就在现有干地直接铸门，门不一定落在营地门前，这里不再断言营地在门前空地上
        for cell in actions.fetched:
            del original[cell]
            self.assertEqual(world.get_block(cell)["properties"], {})
        for cell in sources.keys() - actions.fetched:
            self.assertEqual(world.get_block(cell)["properties"], {"level": 0})
        expected = {**original, **dict.fromkeys(frame.ring, "obsidian"), **dict.fromkeys(frame.inside, "nether_portal")}
        # 垫背土块的朝向随选址变化（C-1616），只要求多出来的改动都是贴着门框的 dirt
        shell = {(x + dx, y + dy, z + dz) for x, y, z in (*frame.ring, *frame.inside)
                 for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)}
        for cell, _ in world.blocks.items() ^ expected.items():
            self.assertIn(cell, shell)
            self.assertEqual(world.blocks.get(cell), "dirt")
        self.assertFalse(any(op == "place" and call["item"] == "obsidian" for op, call in world.calls))

        world.queue("move_to", _arrive())
        world.queue("advancements", {"advancements": [
            {"id": "minecraft:story/enter_the_nether", "status": "completed"},
        ]})
        steps = drive(BuildAndEnterPortal(), ex, state)
        self.assertEqual(steps[-1]["op"], "portal_landing")
        self.assertTrue(steps[-1]["advancement_confirmed"])
        self.assertEqual(memo.active_portals(dimension="the_nether"), ((80, 50, -31),))
        world.assert_exhausted()

    def test_stages_portal_if_backing_consumes_reserved_nether_blocks(self):
        world = _CampWorld(self, items={"obsidian": 10, "dirt": 0, "cobblestone": 32,
                                      "iron_chestplate": 1, "shield": 1, "cooked_beef": 4})
        ex, state = world.session()
        world.queue("interact", _CampWorld.ignite)

        with self.assertRaisesRegex(Replan, "施工后请先补齐下界远征防爆建材"):
            drive(BuildAndEnterPortal(strict_preflight=True), ex, state)

        self.assertEqual(world.st["dimension"], "overworld")
        entry, = memo_for(state).active_portals(dimension="overworld")
        self.assertIn(entry, world.frame.inside)
        world.assert_exhausted()

    def test_completes_a_residual_frame_before_making_a_camp_site(self):
        residual = Frame((-1, 64, -4), "x")
        missing = {residual.at(0, 2), residual.at(3, 2)}
        existing = dict.fromkeys(set(residual.ring) - missing, "obsidian")
        world = _CampWorld(self, items={"obsidian": 10}, extra=existing, observed=existing)
        ex, state = world.session()
        world.queue("interact", _CampWorld.ignite)

        self.assertEqual(self._finish(world, ex, state), residual)
        self.assertEqual({tuple(call["pos"]) for op, call in world.calls
                          if op == "place" and call["item"] == "obsidian"}, missing)
        self.assertEqual(state.count("obsidian"), 8)

    def test_cools_three_failed_sites_then_builds_at_an_alternate(self):
        world = _CampWorld(self, items={"obsidian": 10}, extra=_CLIFF)
        ex, state = world.session()
        memo = memo_for(state)
        categories = ("portal_site:self:x", "portal_site:self:z")
        with patch.object(world, "place", side_effect=ApiError("protected_region", "fixture protected")):
            for _ in range(3):
                with self.assertRaisesRegex(Replan, "protected"):
                    drive(BuildAndEnterPortal(build_only=True), ex, state)

        blocked = [row for cat in categories for row in memo.query(cat, include_unreachable=True)]
        self.assertEqual(len(blocked), 3)
        self.assertEqual(len({(row.category, row.pos) for row in blocked}), 3)
        for row in blocked:
            self.assertTrue(memo.is_blocked(row.pos, category=row.category))
            self.assertIn("protected", row.error_code)
        self.assertEqual(state.count("obsidian"), 10)
        world.queue("interact", _CampWorld.ignite)

        frame = self._finish(world, ex, state)
        self.assertNotIn((f"portal_site:self:{frame.axis}", frame.base),
                         {(row.category, row.pos) for row in blocked})
