"""Offline return through dry sand and gravel, including a delayed gravity update."""
import unittest
from unittest.mock import patch

from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import mine_exit_steps as steps, surface_return
from mcagent.skills.testing import drive
from tests.test_underground_surface_return_gate import ExitWorld, PillarExitWorld


class GravityExitWorld(ExitWorld):
    def __init__(self, material, layers, *, obstruction=()):
        blocks = {(x, y, 0): "sandstone" for x in range(7) for y in range(57, 61)}
        blocks.update({(x, y, z): "bedrock" for x, z in
                       [(-1, 0), *((x, z) for x in range(7) for z in (-1, 1))]
                       for y in range(57, 61)})
        blocks.update({(x, y, z): material for x in range(-1, 8) for z in range(-1, 2)
                       for y in range(61, 61 + layers)})
        del blocks[0, 58, 0], blocks[0, 59, 0]
        blocks.update(obstruction)
        self.rim_y = 61 + layers
        route = ((0.5, 58, 0.5), (1.5, 58, 0.5), *(
            (x + 0.5, 57 + x, 0.5) for x in range(2, self.rim_y - 56)))
        super().__init__(blocks, {"stone_pickaxe": 2, "copper_pickaxe": 1, "wooden_pickaxe": 1},
                         start=route[0], route=route)
        self.falling = ()
        self.delayed_reads = 0
        self.fallen_dug = []
        self.settled = set()

    def dig(self, pos, collect=True, *, stop_on=None):
        x, y, z = pos
        if self.falling:
            raise AssertionError("must not continue digging while a cap is falling")
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if tuple(pos) in self.settled:
            self.settled.remove(tuple(pos))
            self.fallen_dug.append(tuple(pos))
        pending = []
        while self.blocks.get((x, y + 1, z)) in {"sand", "red_sand", "gravel"}:
            y += 1
            pending.append(self.blocks.pop((x, y, z)))
        if pending:
            self.assert_safe_drop(x, z)
            while (x, y - 1, z) not in self.blocks:
                y -= 1
            self.falling = tuple(((x, y + i, z), kind) for i, kind in enumerate(pending))
            self.delayed_reads = 2
        return result

    def assert_safe_drop(self, x, z):
        if steps.block_cell(self.st["pos"])[::2] == (x, z):
            raise AssertionError("the bot must not stand in a falling column")

    def get_entities(self, radius=32, types=None):
        if not self.falling:
            return {"entities": []}
        if self.delayed_reads:
            self.delayed_reads -= 1
            return {"entities": [{"name": "falling_block", "pos": steps.center(cell)}
                                 for cell, _ in self.falling]}
        self.blocks.update(self.falling)
        self.settled.update(cell for cell, _ in self.falling)
        self.falling = ()
        return {"entities": []}

    def move_to(self, *args, pos=None, **kwargs):
        if self.falling:
            raise AssertionError("must not move into temporarily empty space under a falling cap")
        cell = steps.block_cell(pos)
        base, feet, head = steps.stance_cells(cell)
        if (base not in self.blocks or feet in self.blocks or head in self.blocks
                or (cell[1] > self.st["pos"][1] and steps.above(steps.block_cell(self.st["pos"]), 2) in self.blocks)):
            raise AssertionError("short tread must have real support and takeoff clearance")
        return super().move_to(*args, pos=pos, **kwargs)


class SurfaceGravityReturnTest(unittest.TestCase):
    def test_already_grounded_on_red_sand_over_colored_terracotta(self):
        world = ExitWorld({(0, 70, 0): "red_sand", (0, 69, 0): "orange_terracotta"},
                          start=(0.9, 71, 0.9))
        ex, state = world.session()
        surface_return.remember_underground(state)

        records = drive(surface_return.ReturnToSurface(), ex, state)

        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (0, 71, 0))
        self.assertFalse(surface_return.is_underground(state))
        self.assertFalse(world.moves or world.cuts or world.placed)

    def test_empty_inventory_can_walk_off_a_backed_sand_ledge_under_an_overhang(self):
        # A one-block descent then a flat step around the roof, without cutting the cap.
        route = ((0.5, 73, 0.5), (1.5, 72, 0.5), (2.5, 72, 0.5))
        world = ExitWorld({
            (0, 72, 0): "red_sand", (0, 71, 0): "orange_terracotta",
            (1, 71, 0): "red_sand", (1, 70, 0): "red_sand", (1, 69, 0): "orange_terracotta",
            (2, 71, 0): "red_sand", (2, 70, 0): "orange_terracotta",
            (0, 75, 0): "terracotta", (1, 75, 0): "terracotta",
        }, route=route, start=route[0])
        ex, state = world.session()
        surface_return.remember_underground(state)

        records = drive(surface_return.ReturnToSurface(), ex, state)

        self.assertEqual(world.moves, list(route[1:]))
        self.assertFalse(world.cuts or world.placed)
        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (2, 72, 0))
        self.assertFalse(surface_return.is_underground(state))

    def test_does_not_walk_onto_sand_without_known_dry_backing(self):
        for backing in ("air", "water", "occluded"):
            with self.subTest(backing=backing):
                route = ((0.5, 73, 0.5), (1.5, 73, 0.5))
                world = ExitWorld({
                    (0, 72, 0): "red_sand", (0, 71, 0): "orange_terracotta", (0, 75, 0): "terracotta",
                    (1, 72, 0): "red_sand", (1, 71, 0): backing,
                }, route=route, start=route[0])
                ex, state = world.session()
                surface_return.remember_underground(state)

                with self.assertRaises(EnvBlocked):
                    drive(surface_return.ReturnToSurface(), ex, state)

                self.assertFalse(world.moves or world.cuts or world.placed)
                self.assertIsNone(surface_return.confirmed_surface(state))

    def test_climbs_to_the_rim_without_support_blocks(self):
        for material, layers in (("sand", 1), ("red_sand", 1), ("gravel", 2)):
            with self.subTest(material=material, layers=layers), patch.object(steps.time, "sleep"):
                world = GravityExitWorld(material, layers)
                ex, state = world.session()
                surface_return.remember_underground(state)

                records = drive(surface_return.ReturnToSurface(), ex, state)

                self.assertEqual(records[-1]["op"], "surface_confirmed")
                landing = surface_return.confirmed_surface(state)
                self.assertEqual(landing[1], world.rim_y)
                self.assertEqual(world.blocks[steps.above(landing, -1)], material)
                self.assertEqual(world.fallen_dug[:layers], [(1, y, 0) for y in reversed(range(58, 58 + layers))])
                self.assertFalse(world.placed)

    def test_stalled_falling_update_never_enters_the_column(self):
        world = GravityExitWorld("gravel", 2)
        ex, state = world.session()
        surface_return.remember_underground(state)

        with patch.object(steps.time, "sleep"), patch.object(
                world, "get_entities", return_value={"entities": [{"pos": [1.5, 60, 0.5]}]}):
            with self.assertRaisesRegex(Replan, "尚未确认落稳"):
                drive(surface_return.ReturnToSurface(), ex, state)

        self.assertIn((1, 60, 0), world.cuts)
        self.assertFalse(world.fallen_dug)
        self.assertFalse(world.moves)
        self.assertIsNone(surface_return.confirmed_surface(state))

    def test_rejects_more_layers_covered_caps_and_fluid(self):
        for layers, obstruction in ((3, {}), (1, {(x, 75, 0): "stone" for x in range(7)}),
                                    (1, {(x, 61, 1): "water" for x in range(7)})):
            with self.subTest(layers=layers, obstruction=obstruction):
                world = GravityExitWorld("sand", layers, obstruction=obstruction)
                ex, state = world.session()
                surface_return.remember_underground(state)

                with self.assertRaises(EnvBlocked):
                    drive(surface_return.ReturnToSurface(), ex, state)
                self.assertFalse(world.fallen_dug)
                self.assertFalse(any(y >= 60 for _, y, _ in world.cuts))
                self.assertIsNone(surface_return.confirmed_surface(state))

    def test_cut_pillar_can_leave_on_a_shallow_gravel_rim(self):
        world = PillarExitWorld(stock=16)
        world.blocks = {(0, 55, 0): "stone", (0, 58, 0): "stone"}
        for dx, dz in steps.CARDINALS:
            world.blocks.update({(dx, y, dz): "stone" for y in range(56, 59)})
            world.blocks[dx, 59, dz] = "gravel"
        world.edges = {((0.5, 60, 0.5), (1.5, 60, 0.5))}
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        surface_return.remember_underground(state)

        records = drive(surface_return.ReturnToSurface(), ex, state)

        self.assertEqual(records[-1]["op"], "surface_confirmed")
        self.assertEqual(surface_return.confirmed_surface(state), (1, 60, 0))
        self.assertEqual(world.cuts, [(0, 58, 0)])
        self.assertEqual(len(world.placed), 4)
