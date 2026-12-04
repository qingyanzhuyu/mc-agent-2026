"""Regression tests for night-shelter excavation and relocation."""
import unittest
from itertools import product
from unittest.mock import patch

from mcagent.client import ApiError, Client, Config
from mcagent.runtime import Executor, Replan, State
from mcagent.skills.base import failure
from mcagent.skills.night_shelter import (
    NightShelter, NightShelterSiteBlocked, _plan_dig2_anchor_fill1, _plan_dig3_fill1, _probe_shelter,
)
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests import test_night_shelter_and_speed as shelter_fixtures
from tests.test_terrain_view import _Gateway


_ORIGIN = (16, 66, 24)
_PITS = ((_plan_dig2_anchor_fill1, 2), (_plan_dig3_fill1, 3))
_SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _flat_ground(material):
    x, y, z = _ORIGIN
    return {(x + dx, y + dy, z + dz): material
            for dx, dy, dz in product(range(-3, 4), range(-4, 0), range(-3, 4))}


class NightShelterPitTests(unittest.TestCase):
    def _plan(self, planner, blocks, **kwargs):
        x, y, z = _ORIGIN
        snap = {(x + dx, y + dy, z + dz): {"name": "air"}
                for dx, dy, dz in product(range(-3, 4), range(3), range(-3, 4))}
        snap.update((cell, {"name": name}) for cell, name in blocks.items())
        return planner(snap, *_ORIGIN, has_pick=False, inv_caps=2, **kwargs)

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

    def test_pits_skip_cooled_dig_cells_and_choose_another_exit(self):
        x, y, z = _ORIGIN
        ground = _flat_ground("dirt")
        for planner, depth in _PITS:
            with self.subTest(depth=depth):
                self.assertIsNone(self._plan(planner, ground, cooling={(x, y - 1, z)}))

                dx, dz = first_exit = self._plan(planner, ground)["exit_dir"]
                failed_stair = (x + dx, y - depth + 1, z + dz)
                alternate = self._plan(planner, ground, cooling={failed_stair})
                self.assertNotEqual(alternate["exit_dir"], first_exit)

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


class NightShelterDigCooldownTests(unittest.TestCase):
    def test_unconfirmed_alcove_cut_switches_direction_on_new_dispatch(self):
        terrain = shelter_fixtures._flat_terrain()
        for x, y, z in product((-3, -2, -1, 1, 2, 3), (64, 65, 66), (-1, 0, 1)):
            terrain[x, y, z] = "dirt"
        world = shelter_fixtures._ShelterGridWorld(blocks=terrain, items={"dirt": 2}, tod_seq=[18000])
        ex, state = world.session()
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))
        original_dig = world.dig
        stuck = (1, 64, 0)
        attempts = []

        def dig(pos, collect=True, *, stop_on=None):
            cell = tuple(pos)
            attempts.append(cell)
            if cell == stuck:
                raise ApiError("dig_unconfirmed")
            return original_dig(pos, collect, stop_on=stop_on)

        with patch.object(world, "dig", side_effect=dig), patch("mcagent.skills.nav.sleep"):
            with self.assertRaises(Replan) as raised:
                drive(NightShelter(max_wait_s=0), ex, state)
            self.assertEqual(failure(raised.exception)[0], "dig_unconfirmed")
            self.assertEqual(attempts, [stuck, stuck])

            drive(NightShelter(max_wait_s=0), ex, state)

        self.assertEqual(attempts[2], (-1, 64, 0))
        self.assertEqual(attempts.count(stuck), 2)
        self.assertEqual(state.get_sealed_shelter()["pos"], [-2, 64, 0])


class NightShelterDescentTests(unittest.TestCase):
    def test_canopy_uses_leaf_steps_when_direct_landing_exceeds_hp_drop_limit(self):
        x, _, z = _ORIGIN
        for hp, drop, direct in ((1.0, 3, True), (1.0, 4, False), (4.0, 4, False), (4.1, 4, True)):
            with self.subTest(hp=hp, drop=drop):
                ground_y = 67 - drop
                blocks = {(bx, by + ground_y - _ORIGIN[1], bz): name
                          for (bx, by, bz), name in _flat_ground("dirt").items()}
                leaves = [(x, y, z) for y in range(66, ground_y - 1, -1)]
                blocks.update(dict.fromkeys(leaves, "birch_leaves"))
                world = shelter_fixtures._ShelterGridWorld(
                    blocks=blocks, pos=(x + 0.5, 67, z + 0.5), items={"dirt": 4}, tod_seq=[18000],
                )
                world.st["health"] = hp
                ex, state = world.session()
                with patch.object(world, "find_blocks", return_value={"blocks": [{"pos": (x + 2, ground_y - 1, z)}]}):
                    steps = shelter_fixtures.NightShelterSkillTests._drive_to_night_work(
                        NightShelter(max_wait_s=5), ex, state,
                    )

                if direct:
                    self.assertEqual((steps[0]["op"], steps[0]["pos"]), ("move_to", [x + 2.5, ground_y, z + 0.5]))
                    self.assertTrue(all(world.blocks.get(cell) == "birch_leaves" for cell in leaves))
                else:
                    self.assertEqual([(step["op"], tuple(step["pos"])) for step in steps[:drop]],
                                     [("dig", leaf) for leaf in leaves])
                    self.assertNotIn("move_to", ex.acts)
                self.assertEqual(state.get_sealed_shelter()["cap"], [x + 2 if direct else x, ground_y - 1, z])
                self.assertEqual(state.hp, hp)

    def test_leaf_descent_does_not_enter_protected_spawn_column(self):
        x, _, z = _ORIGIN
        blocks = {(x, 66, z): "birch_leaves", (x - 1, 66, z): "birch_leaves",
                  (x - 1, 65, z): "birch_leaves", (x - 1, 64, z): "dirt"}
        world = shelter_fixtures._ShelterGridWorld(blocks=blocks, pos=(x + 0.5, 67, z + 0.5), tod_seq=[18000])
        world.st["health"] = 1.0
        ex, state = world.session()
        memo_for(state).set_spawn((x - 3, 67, z))

        with self.assertRaises(NightShelterSiteBlocked):
            drive(NightShelter(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.pos, [x + 0.5, 67.0, z + 0.5])

    def test_wider_solid_ground_fallback_cannot_bypass_drop_limit(self):
        x, _, z = _ORIGIN
        origin = (x, 67, z)
        for hp, drop, direct in ((1.0, 4, False), (20.0, 4, True), (20.0, 5, False)):
            with self.subTest(hp=hp, drop=drop):
                target = (x + 8, 67 - drop, z)
                blocks = {(bx + 8, by + target[1] - _ORIGIN[1], bz): name
                          for (bx, by, bz), name in _flat_ground("dirt").items()}
                blocks[x, 66, z] = "ice"
                world = shelter_fixtures._ShelterGridWorld(
                    blocks=blocks, pos=(x + 0.5, 67, z + 0.5), items={"dirt": 4}, tod_seq=[18000],
                )
                world.st["health"] = hp
                ex, state = world.session()
                steps = drive(NightShelter()._relocate_to_solid_ground(
                    ex, state, state.snapshot(), origin, dim="overworld", spawn=None,
                    observe_landings=lambda: {target}, canopy_miss=True,
                ), ex)
                if direct:
                    self.assertEqual([(step["op"], step["pos"]) for step in steps],
                                     [("move_to", [target[0] + 0.5, target[1], z + 0.5])])
                else:
                    self.assertEqual(ex.acts, [])
