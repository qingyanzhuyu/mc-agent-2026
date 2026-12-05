"""C-1554: 补木接近与营地箱开箱站位的放宽控制流。"""
import math
import unittest

from mcagent.skills import nav
from mcagent.skills.camp_access import chest_approach_cells, chest_in_opening_reach
from mcagent.skills.sightline import block_cell, eye_to_block_dist
from mcagent.skills.testing import GridWorld, drive


class _UnknownFloorWorld(GridWorld):
    """Blocks that the gateway cannot read at all (no name), not observed air."""

    def __init__(self, unknown, **kwargs):
        super().__init__(**kwargs)
        self.unknown = {tuple(cell) for cell in unknown}

    def get_block(self, pos):
        if tuple(pos) in self.unknown:
            return {}
        return super().get_block(pos)


class WoodApproachRelaxedTests(unittest.TestCase):
    def test_stand_waypoint_strict_needs_dry_support_but_relaxed_accepts_ordinary_floor(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 63, 0): "oak_leaves"})
        ex, state = world.session()

        self.assertIsNone(nav._stand_waypoint(ex, state, "overworld", [(0, 64, 0)]))
        self.assertEqual(
            nav._stand_waypoint(ex, state, "overworld", [(0, 64, 0)], relaxed=True),
            (0.5, 64.0, 0.5),
        )

    def test_move_segmented_relaxed_moves_over_ordinary_solid_midpoints(self):
        ground = {(x, 63, z): "oak_leaves" for x in range(-3, 34) for z in range(-3, 4)}
        world = GridWorld(pos=(0.5, 64.0, 0.5), blocks=ground)
        ex, state = world.session()

        drive(nav.move_segmented(ex, state, (30.5, 64.0, 0.5), relaxed_waypoints=True), ex)

        moves = [call["pos"] for kind, call in world.calls if kind == "move_to"]
        self.assertGreaterEqual(len(moves), 2)
        self.assertNotEqual(moves[0], [30.5, 64.0, 0.5])
        self.assertEqual(moves[-1], [30.5, 64.0, 0.5])
        for pos in moves:
            x, y, z = block_cell(pos)
            self.assertEqual(world.blocks.get((x, y - 1, z)), "oak_leaves")
        self.assertEqual(ex.acts.count("move_to"), len(moves))

    def test_move_segmented_relaxed_still_vetoes_observed_water_or_lava_terminal(self):
        for hazard in ("water", "lava"):
            with self.subTest(hazard=hazard):
                world = GridWorld(pos=(0.5, 64.0, 0.5), blocks={(2, 63, 0): hazard})
                ex, state = world.session()

                with self.assertRaises(nav.UnsafeSegmentedRoute):
                    drive(nav.move_segmented(ex, state, (2.5, 64.0, 0.5), relaxed_waypoints=True), ex)

                self.assertEqual([c for c in world.calls if c[0] == "move_to"], [])
                self.assertEqual(ex.acts, [])

    def test_relaxed_stand_waypoint_rejects_decorative_floor(self):
        for deco in ("torch", "dandelion"):
            with self.subTest(deco=deco):
                world = GridWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 63, 0): deco})
                ex, state = world.session()
                self.assertIsNone(nav._stand_waypoint(ex, state, "overworld", [(0, 64, 0)], relaxed=True))

    def test_relaxed_precise_arrival_rejects_read_void_floor(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5))
        ex, state = world.session()

        with self.assertRaises(nav.UnsafeSegmentedRoute):
            drive(nav.move_segmented(ex, state, (2.5, 64.0, 0.5), rng=0.4, relaxed_waypoints=True), ex)

        self.assertEqual([c for c in world.calls if c[0] == "move_to"], [])

    def test_relaxed_precise_arrival_allows_unread_floor(self):
        world = _UnknownFloorWorld({(2, 63, 0)}, pos=(0.5, 64.0, 0.5))
        ex, state = world.session()

        drive(nav.move_segmented(ex, state, (2.5, 64.0, 0.5), rng=0.4, relaxed_waypoints=True), ex)

        self.assertEqual([c[1]["pos"] for c in world.calls if c[0] == "move_to"], [[2.5, 64.0, 0.5]])


class CampChestRelaxedTests(unittest.TestCase):
    def test_relaxed_approach_cells_include_ordinary_stands_outside_old_window(self):
        blocks = {(x, 63, z): "oak_leaves" for x in range(-5, 6) for z in range(-5, 6)}
        blocks[(0, 64, 0)] = "chest"
        world = GridWorld(pos=(8.5, 64.0, 8.5), blocks=blocks)
        ex, state = world.session()

        self.assertEqual(list(chest_approach_cells(ex, state.st, (0, 64, 0))), [])
        stands = list(chest_approach_cells(ex, state.st, (0, 64, 0), relaxed=True))

        self.assertTrue(stands)
        offsets = [(round(pos[0] - 0.5), round(pos[2] - 0.5)) for pos in stands]
        self.assertTrue(any(max(abs(dx), abs(dz)) >= 3 for dx, dz in offsets))
        self.assertTrue(all(max(abs(dx), abs(dz)) <= 4 for dx, dz in offsets))
        for pos in stands:
            x, y, z = block_cell(pos)
            self.assertEqual(world.blocks.get((x, y - 1, z)), "oak_leaves")

    def test_relaxed_opening_reach_uses_standard_45_blocks(self):
        chest = (0, 64, 0)
        blocks = {(x, 63, z): "stone" for x in range(0, 7) for z in range(-1, 2)}
        blocks[chest] = "chest"
        dy = 1.62 - 0.5

        def stand_at(eye_dist):
            return (0.5 + math.sqrt(eye_dist ** 2 - dy ** 2), 64.0, 0.5)

        world = GridWorld(pos=stand_at(4.4), blocks=blocks)
        ex, _ = world.session()

        near = world.status()
        self.assertAlmostEqual(eye_to_block_dist(near, chest), 4.4)
        self.assertFalse(chest_in_opening_reach(ex, near, chest))
        self.assertTrue(chest_in_opening_reach(ex, near, chest, relaxed=True))

        world.st["pos"] = [stand_at(4.6)[0], 64.0, 0.5]
        far = world.status()
        self.assertFalse(chest_in_opening_reach(ex, far, chest, relaxed=True))

    def test_relaxed_opening_reach_still_rejects_observed_solid_in_front(self):
        chest = (0, 64, 0)
        blocks = {(x, 63, z): "stone" for x in range(0, 7) for z in range(-1, 2)}
        blocks[chest] = "chest"
        dy = 1.62 - 0.5
        pos = (0.5 + math.sqrt(4.4 ** 2 - dy ** 2), 64.0, 0.5)

        clear_world = GridWorld(pos=pos, blocks=blocks)
        clear_ex, _ = clear_world.session()
        self.assertTrue(chest_in_opening_reach(clear_ex, clear_world.status(), chest, relaxed=True))

        blocked_world = GridWorld(pos=pos, blocks={**blocks, (2, 65, 0): "stone"})
        blocked_ex, _ = blocked_world.session()
        self.assertFalse(chest_in_opening_reach(blocked_ex, blocked_world.status(), chest, relaxed=True))


if __name__ == "__main__":
    unittest.main()
