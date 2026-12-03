"""Regression for the handoff from a confirmed mine exit to surface skills."""
import unittest

from mcagent.skills import mine_return, surface_return
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for


EXIT = (-0.5, 63, 0.5)
EXIT_CELL = (-1, 63, 0)
OLD_ENTRY = (-7.5, 70, 0.5)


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
