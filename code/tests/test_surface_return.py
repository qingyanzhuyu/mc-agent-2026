"""Regression for the handoff from a confirmed mine exit to surface skills."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked
from mcagent.skills import mine_return, surface_return
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for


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
