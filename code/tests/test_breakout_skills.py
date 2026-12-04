"""Breakout acts on observed terrain and only commits verified outcomes."""
import math
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import breakout
from mcagent.skills.night_shelter import BURY_MODE, NightShelter, shelter_at_stance
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_night_respawn_bury import CAP, D1, D2, RespawnWorld, edits, shaft
from tests.test_loop_soak import RichGridWorld


class TravelWorld(GridWorld):
    def __init__(self, blocks):
        super().__init__(blocks=blocks)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000)
        self.stall_after = None
        self.moves = 0

    def find_blocks(self, *, types, radius, limit):
        return {"blocks": [{"name": name, "pos": cell} for cell, name in self.blocks.items()
                           if name in types and math.dist(cell, self.st["pos"]) <= radius][:limit]}

    def move_to(self, *args, **kwargs):
        self.moves += 1
        if self.stall_after is not None and self.moves > self.stall_after:
            return {"pos": self.st["pos"].copy()}
        return super().move_to(*args, **kwargs)


def road(length=72):
    return {(x, 63, 0): "stone" for x in range(-length, length + 1)}


class BreakoutTests(unittest.TestCase):
    def setUp(self):
        self.hit = self.enterContext(patch.object(breakout, "card_hit"))
        self.protected = self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))

    def test_travel_avoids_visited_cells_and_commits_dry_arrival_after_bounded_hops(self):
        world = TravelWorld(road())
        ex, state = world.session()
        memo = memo_for(state)
        memo.mark_grid_visited((-65, 64, 0))
        memo.mark_grid_visited((-64, 64, 0))
        skill = breakout.BreakoutTravel()
        steps = drive(skill, ex, state)
        self.assertTrue(skill.arrived)
        self.assertGreaterEqual(skill.traveled, 64)
        self.assertLessEqual(skill.traveled, 128)
        self.assertGreater(state.pos[0], 64)
        self.assertTrue(memo.is_grid_visited(state.pos))
        self.assertGreater(len(steps), 1)
        prev = (0.5, 64, 0.5)
        for step in steps:
            self.assertEqual(step["op"], "move_to")
            self.assertLessEqual(math.dist(prev, step["pos"]), 10)
            prev = step["pos"]
        self.hit.assert_called_once()

    def test_edges_restricted_corridors_and_wet_destinations_are_rejected(self):
        blocks = road()
        for x in range(64, 73):
            blocks[x, 64, 0] = "water"
        world = TravelWorld(blocks)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_void_edge((-45, 0))
        skill = breakout.BreakoutTravel()
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertEqual(world.moves, 0)
        memo.prune_void_edges_near((-45, 0))
        self.protected.append((-45, 0))
        with self.assertRaises(EnvBlocked):
            drive(breakout.BreakoutTravel(), ex, state)
        self.assertEqual(world.moves, 0)
        self.hit.assert_not_called()

    def test_partial_progress_neither_visits_destination_nor_counts_as_arrival(self):
        world = TravelWorld({(x, 63, 0): "stone" for x in range(73)})
        ex, state = world.session()
        world.stall_after = 1
        skill = breakout.BreakoutTravel()
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertGreater(skill.traveled, 0)
        self.assertFalse(skill.arrived)
        self.assertFalse(memo_for(state).is_grid_visited((70, 64, 0)))
        self.hit.assert_not_called()

    def test_landmark_nearest_then_next_after_verified_development(self):
        world = TravelWorld(road())
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("village", (17, 64, 0))
        memo.record_landmark("ruined_portal", (-32, 64, 0))
        for kind in ("village", "ruined_portal"):
            skill = breakout.BreakoutTravel(landmark=True)
            drive(skill, ex, state)
            self.assertTrue(skill.arrived)
            self.assertEqual(skill.landmark_target[0], kind)
        with self.assertRaises(EnvBlocked):
            drive(breakout.BreakoutTravel(landmark=True), ex, state)
        self.assertEqual(self.hit.call_count, 2)

    def test_landmark_beyond_observation_radius_uses_only_short_dry_hops(self):
        world = TravelWorld(road(175))
        ex, state = world.session()
        memo_for(state).record_landmark("village", (160, 64, 0))
        skill = breakout.BreakoutTravel(landmark=True)
        steps = drive(skill, ex, state)
        self.assertTrue(skill.arrived)
        self.assertGreater(skill.traveled, 128)
        prev = (0.5, 64, 0.5)
        for step in steps:
            self.assertLessEqual(math.dist(prev, step["pos"]), 10)
            prev = step["pos"]

    def test_partial_landmark_route_is_not_developed(self):
        world = TravelWorld(road())
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("surface_lava", (30, 64, 0))
        world.stall_after = 1
        skill = breakout.BreakoutTravel(landmark=True)
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(skill.landmark_target[0], "lava")
        self.assertFalse(skill.arrived)
        self.assertFalse(memo.landmarks("breakout_developed_lava"))
        self.hit.assert_not_called()

    def test_l4_uses_local_control_and_verifies_dry_displacement(self):
        world = TravelWorld(road())
        ex, state = world.session()

        def control(_ex, _state, **_kwargs):
            world.st["pos"][0] += 1
            yield {"op": "control"}
            return True

        with patch.object(breakout.nav_control, "control_unstick", side_effect=control):
            skill = breakout.BreakoutTerrain()
            drive(skill, ex, state)
        self.assertTrue(skill.unstuck)
        self.assertEqual(world.moves, 0)
        self.hit.assert_called_once()

    def test_shore_step_edits_supported_water_then_uses_short_control_not_pathfinding(self):
        pad = (1, 64, 0)
        world = TravelWorld({(0, 64, 0): "water", pad: "water", (1, 63, 0): "stone"})
        world.items["dirt"] = 1
        world.st.update(in_water=True, submerged=False, on_ground=False)
        ex, state = world.session()

        def shore_control(_ex, _state, shore, **_kwargs):
            self.assertEqual(shore, (1, 65, 0))
            self.assertEqual(world.blocks[pad], "dirt")
            world.st.update(in_water=False, on_ground=True, pos=[1.5, 65, 0.5])
            yield {"op": "control"}
            return True

        with (patch.object(breakout.nav_control, "available", return_value=True),
              patch.object(breakout.nav_control, "control_shore_climb", side_effect=shore_control)):
            skill = breakout.BreakoutTerrain()
            steps = drive(skill, ex, state)
        self.assertEqual([step["op"] for step in steps], ["place", "control"])
        self.assertTrue(skill.unstuck)
        self.assertEqual(world.moves, 0)
        self.hit.assert_called_once()

    def test_a_control_receipt_without_movement_is_not_an_effective_unstick(self):
        world = TravelWorld(road())
        ex, state = world.session()

        def control(*_args, **_kwargs):
            yield {"op": "control"}
            return True

        with patch.object(breakout.nav_control, "control_unstick", side_effect=control):
            skill = breakout.BreakoutTerrain()
            with self.assertRaises(EnvBlocked):
                drive(skill, ex, state)
        self.assertFalse(skill.unstuck)
        self.assertEqual(world.moves, 0)
        self.hit.assert_not_called()

    def test_night_builds_exact_two_deep_seal_without_pathfinding_or_respawn(self):
        world = RespawnWorld(blocks=shaft(support=True))
        ex, state = world.session()
        skill = breakout.BreakoutTerrain(shelter_only=True)
        drive(skill, ex, state)
        self.assertEqual(edits(world), [("dig", D1), ("dig", D2), ("place", CAP)])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(block_cell(state.pos), D2)
        info = shelter_at_stance(state, state.st)
        self.assertEqual(info["kind"], BURY_MODE)
        self.assertIs(info["breakout_night_work"], True)
        self.assertTrue(skill.unstuck)
        self.hit.assert_called_once()
        world.set_dawn(24000)
        drive(NightShelter(), ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(block_cell(state.pos), CAP)

    def test_night_missing_pit_never_falls_back_to_open_route(self):
        world = RespawnWorld(blocks={**shaft(support=True), (0, 61, 0): "water"})
        ex, state = world.session()
        skill = breakout.BreakoutTerrain(shelter_only=True)
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertFalse(ex.acts)
        self.assertFalse(skill.unstuck)
        self.hit.assert_not_called()

    def test_sealed_pit_dispatches_crafting_without_touching_walls_or_spending_exit_stock(self):
        class CraftWorld(RespawnWorld):
            craft = RichGridWorld.craft
            _need = RichGridWorld._need

        world = CraftWorld(blocks=shaft(support=True))
        world.items.update(oak_planks=4)
        ex, state = world.session()
        drive(breakout.BreakoutTerrain(shelter_only=True), ex, state)
        cp = CampaignPlanner(strategy="legacy", min_verified="offline")
        selected = cp.select(state, [])
        self.assertIsInstance(selected.skill, breakout.BreakoutPitCraft)
        before = edits(world)
        steps = drive(selected.skill, ex, state)
        self.assertEqual([step["op"] for step in steps], ["craft"])
        self.assertEqual(state.count("stick"), 4)
        self.assertEqual(edits(world), before)
        self.assertGreaterEqual(sum(breakout._bury_stock(state).values()), 2)
        self.assertTrue(shelter_at_stance(state, state.st)["breakout_night_work"])
