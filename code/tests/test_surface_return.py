"""Regressions for returning to the surface and handing off to surface skills."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills import mine_return, surface_return
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for


EXIT = (-0.5, 63, 0.5)
EXIT_CELL = (-1, 63, 0)
OLD_ENTRY = (-7.5, 70, 0.5)


def park_return(test, world, ex, state, *, refuge_entry_y=None):
    x, y, z = block_cell(state.pos)
    world.blocks.update({
        (x + dx, y + dy, z + dz): "stone"
        for dx in range(-2, 3) for dz in range(-2, 3) for dy in range(-1, 4)
        if dx != 0 or dz != 0 or dy not in (0, 1)
    })
    surface_return.remember_underground(state, refuge_entry_y=refuge_entry_y)
    with test.assertRaises(EnvBlocked):
        drive(surface_return.ReturnToSurface(), ex, state)
    test.assertTrue(surface_return.return_pending(state))


class StaleSurfaceReturnTest(unittest.TestCase):
    def test_displacement_without_mine_evidence_clears_the_return(self):
        for dx, dy, pending in ((23, 0, True), (24, 0, False), (0, 15, True), (0, 16, False),
                                (0, -16, True)):
            with self.subTest(dx=dx, dy=dy):
                world = ScriptedWorld(pos=(0.5, 80, 0.5))
                ex, state = world.session()
                park_return(self, world, ex, state)
                world.st["pos"] = [0.5 + dx, 80 + dy, 0.5]
                state.set_status(world.status())
                self.assertIs(surface_return.is_underground(state), pending)
                self.assertIs(surface_return.return_pending(state), pending)
                if not pending:
                    self.assertIsNone(surface_return.surface_return_hold(state))

    def test_displaced_landing_in_a_recorded_mine_keeps_the_return(self):
        world = ScriptedWorld(pos=(0.5, 80, 0.5))
        ex, state = world.session()
        park_return(self, world, ex, state)
        landing = (24.5, 80, 0.5)
        mine_return.record_mine_trail(
            state, ((22.5, 82, 0.5), (23.5, 81, 0.5), landing), scope=state.world_scope(),
        )
        world.st["pos"] = list(landing)
        state.set_status(world.status())
        self.assertTrue(surface_return.is_underground(state))
        self.assertTrue(surface_return.return_pending(state))


class NightRefugeExitTest(unittest.TestCase):
    def test_wet_sea_exit_clears_the_hint_even_before_dry_landing(self):
        for flag in ("in_water", "submerged"):
            with self.subTest(flag=flag):
                world = ScriptedWorld(pos=(0.5, 59, 0.5), blocks={(0, 61, 0): "stone"})
                ex, state = world.session()
                surface_return.remember_underground(state, refuge_entry_y=64)
                self.assertTrue(surface_return.is_underground(state))
                world.st.update(pos=[6.5, 63, 0.5], on_ground=False, **{flag: True})
                state.set_status(world.status())

                surface_return.observe_surface_return(ex, state)

                self.assertFalse(surface_return.is_underground(state))
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "不在已知地下矿道")

    def test_shore_at_entry_height_clears_a_parked_return(self):
        world = ScriptedWorld(pos=(0.5, 59, 0.5))
        ex, state = world.session()
        park_return(self, world, ex, state, refuge_entry_y=63)
        # Near the entry and under threat: no full ascent or safe-landing confirmation is needed.
        world.st.update(pos=[6.5, 63, 0.5], on_ground=True, nearest_hostile={"name": "spider", "dist": 3})
        world.blocks[(6, 62, 0)] = "stone"
        state.set_status(world.status())

        surface_return.observe_surface_return(ex, state)

        self.assertFalse(surface_return.is_underground(state))
        self.assertFalse(surface_return.return_pending(state))
        self.assertIsNone(surface_return.surface_return_hold(state))

    def test_refuge_hint_survives_a_roof_or_an_unobserved_sky_cell(self):
        for unknown in (False, True):
            with self.subTest(unknown=unknown):
                world = ScriptedWorld(pos=(0.5, 59, 0.5), blocks={(6, 79, 0): "stone"})
                ex, state = world.session()
                surface_return.remember_underground(state, refuge_entry_y=64)
                world.st.update(pos=[6.5, 63, 0.5], on_ground=False, in_water=True)
                state.set_status(world.status())
                read = world.get_block

                def get_block(pos):
                    if unknown and tuple(pos) == (6, 65, 0):
                        raise ApiError("not_loaded", "no observation")
                    return read(pos)

                with patch.object(world, "get_block", side_effect=get_block):
                    surface_return.observe_surface_return(ex, state)

                self.assertTrue(surface_return.is_underground(state))


class CheckpointSurfaceReturnTest(unittest.TestCase):
    route = tuple((x, 66 - x, 0) for x in range(5)) + tuple((4, 62 - z, z) for z in range(1, 7))
    spine = (route[-1], (3, 56, 6), (2, 56, 6), (1, 56, 6))
    face = (spine[-1], (1, 56, 7), (0, 56, 7))
    corridor = (*route, *spine[1:], *face[1:])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.checkpoint = Path(tmp.name) / "memo.json"
        memo = WorldResourceMemo()
        memo.set_mine_shaft(self.route[0], lowest_pos=self.route[-1], heading=(1, 0), route=self.route)
        self.assertTrue(memo.remember_diamond_spine(self.route[0], self.spine, face=self.face))
        memo.save_checkpoint(self.checkpoint)

    def restart(self, start):
        blocks = {(x, y - 1, z): "stone" for x, y, z in self.corridor}
        blocks.update({(x, y + 3, z): "stone" for x, y, z in self.corridor[1:]})
        world = ScriptedWorld(pos=(start[0] + 0.5, start[1], start[2] + 0.5), blocks=blocks)
        ex, state = world.session()
        self.assertTrue(memo_for(state).load_checkpoint(self.checkpoint))
        self.assertNotIn(state, mine_return.MINE_TRAILS)
        return world, ex, state

    def test_walks_back_from_checkpoint_without_excavating(self):
        for start in (self.route[-1], self.spine[-1], self.face[-1]):
            with self.subTest(start=start):
                world, ex, state = self.restart(start)
                self.assertEqual(surface_return.ReturnToSurface.blocked(state), "")
                records = drive(surface_return.ReturnToSurface(), ex, state)
                moves = [block_cell(req["pos"]) for op, req in world.calls if op == "move_to"]
                self.assertEqual(moves, list(reversed(self.corridor[:self.corridor.index(start)])))
                self.assertFalse({"dig", "place"}.intersection(ex.acts))
                self.assertEqual(records[-1]["op"], "surface_confirmed")
                self.assertEqual(block_cell(state.pos), self.route[0])

    def test_checkpoint_tread_with_lost_support_is_not_walked(self):
        start = self.face[-1]
        world, ex, state = self.restart(start)
        x, y, z = self.face[-2]
        del world.blocks[(x, y - 1, z)]
        with self.assertRaises(EnvBlocked):
            drive(surface_return.ReturnToSurface(), ex, state)
        self.assertEqual(block_cell(state.pos), start)
        self.assertNotIn("move_to", ex.acts)


class RecordedStairReconnectTest(unittest.TestCase):
    def test_reconnects_at_y35_through_a_flat_approach_to_the_bent_staircase(self):
        stair = [(x, 64 - x, 0) for x in range(21)] + [(20, 44 - z, z) for z in range(1, 18)]
        approach = [(x, 35, 9) for x in range(14, 20)]
        blocks = {(x, y - 1, z): "stone" for x, y, z in stair + approach}
        blocks.update({(x, y + 4, z): "stone" for x, y, z in stair[1:] + approach})
        # A shorter but unnecessary excavated tread is available next to the starting cell.
        blocks.update({(14, y, 10): "stone" for y in range(35, 39)})
        world = GridWorld(pos=(14.5, 35, 9.5), blocks=blocks,
                          items={"stone_pickaxe": 1, "cobblestone": 64})
        ex, state = world.session()
        points = [(x + 0.5, y, z + 0.5) for x, y, z in stair]
        mine_return.record_mine_trail(state, points, scope=state.world_scope(), dry_descent=True)
        surface_return.remember_underground(state)

        records = drive(surface_return.ReturnToSurface(), ex, state)

        moves = [block_cell(req["pos"]) for op, req in world.calls if op == "move_to"]
        self.assertEqual(moves[:len(approach)], [*approach[1:], (20, 35, 9)])
        self.assertIn((20, 44, 0), moves)
        self.assertFalse({"dig", "place"}.intersection(ex.acts))
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(block_cell(state.pos), stair[0])


class SurfaceReturnHandoffTest(unittest.TestCase):
    def test_plant_seed_at_confirmed_exit_below_old_trail_entry(self):
        field = (-1, 62, 1)
        world = ScriptedWorld(pos=EXIT, blocks={(-1, 62, 0): "stone", field: "farmland"}, items={"wheat_seeds": 1})
        ex, state = world.session()
        mine_bottom = (2.5, 59, 0.5)
        other_route = ((9.5, 70, 0.5), (10.5, 61, 0.5))
        mine_return.record_mine_trail(state, other_route, scope=state.world_scope())
        mine_return.record_mine_trail(state, (OLD_ENTRY, EXIT, mine_bottom), scope=state.world_scope())
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))

        steps = drive(surface_return.ReturnToSurface(), ex, state)
        self.assertEqual(steps[-1]["pos"], list(EXIT_CELL))
        self.assertFalse(surface_return.is_underground(state))
        self.assertFalse(mine_return.is_underground_in_mine(ex, state))

        def plant(w, *, pos, item, **_):
            x, y, z = pos
            w.items[item] -= 1
            w.blocks[x, y + 1, z] = "wheat"
            return {"changed": True, "used": {item: 1}}

        progress = {"ready": True, "advancements": []}
        world.queue("advancements", progress, progress)
        world.queue("find_blocks", {"blocks": [{"name": "farmland", "pos": list(field)}]})
        world.queue("interact", plant)
        drive(PlantSeed(), ex, state)
        self.assertEqual(world.blocks[(-1, 63, 1)], "wheat")
        self.assertEqual(state.count("wheat_seeds"), 0)

        self.assertEqual([tuple(route) for route in mine_return.recorded_mine_waypoints(state)],
                         [other_route, (EXIT, mine_bottom)])
        world.st["pos"] = list(mine_bottom)
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(surface_return.is_underground(state))
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))

    def test_confirmation_respects_shallow_roof_and_world_scope(self):
        world = ScriptedWorld(pos=EXIT, blocks={(-1, 62, 0): "stone", (2, 63, 0): "stone"})
        ex, state = world.session()
        roofed = (2.5, 60, 0.5)
        memo_for(state).set_mine_shaft((-8, 70, 0), lowest_pos=roofed, heading=(1, 0))
        drive(surface_return.ReturnToSurface(), ex, state)
        self.assertFalse(mine_return.is_underground_in_mine(ex, state))

        world.st["pos"] = [1.5, 61, 0.5]  # Same old shaft record, but this column is open.
        state.refresh_status(ex.client, max_age_s=0)
        self.assertFalse(mine_return.is_underground_in_mine(ex, state))

        world.st["pos"] = list(roofed)
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))

        for dim in ("the_nether", "overworld"):
            world.st.update(pos=list(EXIT), dimension=dim)
            state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(mine_return.is_underground_in_mine(ex, state))
