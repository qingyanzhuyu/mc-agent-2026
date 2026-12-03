"""Regression tests for the two-block-high walls of vertical night shelters."""
import unittest
from itertools import product

from mcagent.client import Client, Config
from mcagent.runtime import Executor, State
from mcagent.skills.night_shelter import _plan_dig2_anchor_fill1, _plan_dig3_fill1, _probe_shelter
from tests.test_terrain_view import _Gateway


_ORIGIN = (16, 66, 24)
_PITS = ((_plan_dig2_anchor_fill1, 2), (_plan_dig3_fill1, 3))
_SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _flat_ground(material):
    x, y, z = _ORIGIN
    return {(x + dx, y + dy, z + dz): material
            for dx, dy, dz in product(range(-3, 4), range(-4, 0), range(-3, 4))}


class NightShelterPitTests(unittest.TestCase):
    def _plan(self, planner, blocks):
        x, y, z = _ORIGIN
        snap = {(x + dx, y + dy, z + dz): {"name": "air"}
                for dx, dy, dz in product(range(-3, 4), range(3), range(-3, 4))}
        snap.update((cell, {"name": name}) for cell, name in blocks.items())
        return planner(snap, *_ORIGIN, has_pick=False, inv_caps=2)

    def test_vertical_pits_require_closed_walls_at_head_and_feet(self):
        x, y, z = _ORIGIN
        for planner, depth in _PITS:
            ground = _flat_ground("dirt")
            ground[x, y - depth - 1, z] = "stone"
            self.assertEqual(self._plan(planner, ground)["stand_y"], y - depth)

            for (dx, dz), dy in product(_SIDES, (-depth, 1 - depth)):
                # A single opening need not be on the planned stair exit side.
                gap = (x + dx, y + dy, z + dz)
                with self.subTest(depth=depth, gap=gap):
                    self.assertIsNone(self._plan(planner, {**ground, gap: "air"}))

            for material in ("stone_slab", "oak_fence", "oak_leaves", "dirt_path", "farmland", "soul_sand", "unknown"):
                with self.subTest(depth=depth, material=material):
                    wall = (x - 1, y + 1 - depth, z)
                    self.assertIsNone(self._plan(planner, {**ground, wall: material}))

            for material in ("mud", "muddy_mangrove_roots"):
                with self.subTest(depth=depth, material=material):
                    wall = (x - 1, y + 1 - depth, z)
                    self.assertEqual(self._plan(planner, {**ground, wall: material})["stand_y"], y - depth)

    def test_probe_rejects_cross_section_opening_without_point_reads(self):
        x, y, z = _ORIGIN
        gap = (x - 1, y - 2, z)
        for material, expected in (("stone", "dig3_fill1"), ("air", None)):
            with self.subTest(wall=material):
                gateway = _Gateway()
                gateway.position = [x + 0.5, y, z + 0.5]
                gateway.blocks = _flat_ground("stone")
                gateway.blocks[gap] = material
                client = Client(Config("http://example.invalid", "", "", max_rps=100000, block_cache_ttl_s=15),
                                log=lambda _: None)
                self.addCleanup(client.session.close)
                client._call = gateway
                state = State()
                state.set_status(client.status())
                ex = Executor(client, state, log=lambda _: None)

                plan, _, _ = _probe_shelter(ex, state, _ORIGIN, dim="overworld", has_pick=True,
                                            inv_caps=2, allow_vertical=True, spawn=None, failed_entries=())

                self.assertEqual(plan and plan["mode"], expected)
                self.assertFalse(gateway.reads, "section-covered walls must not trigger /get_block")
