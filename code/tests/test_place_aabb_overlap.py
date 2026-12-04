from __future__ import annotations

import unittest
from itertools import product

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.field import place_block
from mcagent.skills.iron import SmeltIron
from mcagent.skills.mine_return import _find_adjacent_table_spot, _place_local_crafting_table
from mcagent.skills.nav import recover_move, step_up_1x2
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import GridWorld, drive


class PathfinderWorld(ScriptedWorld):
    def supports(self, action):
        return action != "control"


class PlaceAABBTests(unittest.TestCase):
    def test_field_checks_horizontal_edges_and_vertical_extent(self):
        target = (-4, 64, -7)
        for feet, blocked in (
            ((-4.25, 64, -6.5), True),
            ((-4.35, 64, -6.5), False),
            ((-3.5, 64, -7.25), True),
            ((-3.5, 64, -7.35), False),
            ((-3.5, 65, -6.5), False),  # feet touch the top face
            ((-3.5, 62.25, -6.5), True),  # head reaches two cells above floor(Y)
            ((-3.5, 62, -6.5), False),
        ):
            with self.subTest(feet=feet):
                world = GridWorld(pos=feet, items={"dirt": 1})
                ex, state = world.session()
                flow = place_block(ex, state, "dirt", target)
                if blocked:
                    with self.assertRaises(Replan):
                        drive(flow, ex)
                    self.assertEqual(ex.acts, [])
                else:
                    drive(flow, ex)
                    self.assertEqual(world.blocks[target], "dirt")

    def test_step_up_replans_instead_of_placing_overlapping_first_cell(self):
        world = GridWorld(pos=(1.75, 64, 0.5), items={"dirt": 1})
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(step_up_1x2(ex, state, [[2, 64, 0]]), ex)
        self.assertEqual(ex.acts, [])

    def test_step_up_recenters_on_supported_cell_before_first_place(self):
        target = [2, 64, 0]
        world = GridWorld(pos=(1.75, 64, 0.5), blocks={(1, 63, 0): "stone"}, items={"dirt": 1})
        ex, state = world.session()
        drive(step_up_1x2(ex, state, [target]), ex)
        self.assertEqual(ex.acts, ["move_to", "place"])
        self.assertEqual(world.blocks[tuple(target)], "dirt")

    def test_step_up_does_not_place_if_move_left_player_overlapping(self):
        world = PathfinderWorld(items={"dirt": 2})
        world.queue("move_to", {"pos": [1.5, 65, 0.5]})  # receipt claims arrival, status still overlaps
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(step_up_1x2(ex, state, [[1, 64, 0], [0, 65, 0]]), ex)
        self.assertEqual(ex.acts, ["place", "move_to"])

    def test_recover_move_uses_another_pillar_column(self):
        world = PathfinderWorld(
            pos=(0.25, 64, 0.5), items={"dirt": 2},
            blocks={(0, 63, 0): "stone", (-1, 63, 0): "stone", (0, 63, 1): "stone",
                    (1, 64, 0): "bedrock", (1, 65, 0): "bedrock"},
        )

        def arrive(world, *, pos, **_):
            world.st["pos"] = list(pos)
            return {"pos": pos}

        world.queue("move_to", ApiError("path_not_found", "adjacent exit blocked"), arrive, arrive)
        ex, state = world.session()
        drive(recover_move(ex, state, dest=[1.5, 66, 0.5]), ex)
        self.assertEqual([req["pos"] for op, req in world.calls if op == "place"],
                         [[0, 64, 1], [0, 65, 0]])
        self.assertEqual(world.st["pos"], [1.5, 66, 0.5])

    @staticmethod
    def furnace_room(**kwargs):
        blocks = dict.fromkeys(product(range(-4, 5), range(60, 71), range(-4, 5)), "bedrock")
        blocks.update({(0, 64, 0): "air", (0, 65, 0): "air"})
        return ScriptedWorld(blocks=blocks, **kwargs)

    @staticmethod
    def verify_temporary_furnace(world):
        def work(pos, kind, *, temporary, worksite_check):
            yield from ()
            worksite_check()
            assert temporary and kind == world.blocks[tuple(pos)] == "furnace"

        return work

    def test_furnace_skips_overlap_at_floor_and_raised_level(self):
        for y in (64, 65):
            with self.subTest(y=y):
                world = self.furnace_room(pos=(0.75, 64, 0.5), items={"furnace": 1})
                world.blocks.update({(1, y, 0): "air", (-1, y, 0): "air"})
                world.queue("find_blocks", {"blocks": []})
                ex, state = world.session()
                drive(SmeltIron(count=1)._furnace(ex, state, work=self.verify_temporary_furnace(world)), ex)
                self.assertEqual([req["pos"] for op, req in world.calls if op == "place"], [[-1, y, 0]])

    def test_table_spot_skips_overlapping_air_or_cover(self):
        world = GridWorld(pos=(-3.25, 64, -6.5), blocks={(-3, 63, -7): "stone"})
        ex, state = world.session()
        self.assertIsNone(_find_adjacent_table_spot(ex, state, state.st))
        world.blocks[(-3, 64, -7)] = "leaf_litter"
        self.assertIsNone(_find_adjacent_table_spot(ex, state, state.st))
        world.blocks[(-5, 63, -7)] = "stone"
        self.assertEqual(_find_adjacent_table_spot(ex, state, state.st), ([-5, 64, -7], "air"))

    def test_furnace_niche_skips_overlapping_candidate_without_digging_it(self):
        world = self.furnace_room(pos=(0.75, 64, 0.5), items={"furnace": 1})
        world.blocks.update({(1, 65, 0): "grass_block", (-1, 65, 0): "grass_block"})
        world.queue("find_blocks", {"blocks": []})
        ex, state = world.session()

        drive(SmeltIron(count=1)._furnace(ex, state, work=self.verify_temporary_furnace(world)), ex)

        dug = [a["pos"] for op, a in world.calls if op == "dig"]
        self.assertEqual(dug, [[-1, 65, 0]])
        self.assertEqual(world.blocks[(1, 65, 0)], "grass_block")

    def test_crafting_table_niche_skips_overlapping_candidate_without_digging_it(self):
        world = ScriptedWorld(
            pos=(0.75, 64, 0.5), items={"crafting_table": 1, "stone_pickaxe": 1},
            blocks={(x, y, 0): "stone" for x in (1, -1) for y in range(63, 67)},
        )
        world.queue("find_blocks", {"blocks": []})
        ex, state = world.session()
        drive(_place_local_crafting_table(ex, state), ex)
        self.assertEqual([req["pos"] for op, req in world.calls if op == "dig"],
                         [[-1, 65, 0], [-1, 64, 0]])
        self.assertEqual(world.blocks[(-1, 64, 0)], "crafting_table")

    def test_cleared_spot_rejected_if_player_moved_into_it(self):
        def clear_and_drift(world, *, pos, collect, stop_on):
            result = GridWorld.dig(world, pos, collect, stop_on=stop_on)
            world.st["pos"] = [0.75, 64, 0.5]
            return result

        for item in ("dirt", "furnace", "crafting_table"):
            with self.subTest(item=item):
                target = (1, 64, 0)
                if item == "furnace":
                    world = self.furnace_room(items={item: 1})
                    world.blocks[target] = "leaf_litter"
                else:
                    world = ScriptedWorld(items={item: 1}, blocks={target: "leaf_litter", (1, 63, 0): "stone"})
                world.queue("dig", clear_and_drift)
                ex, state = world.session()
                if item == "crafting_table":
                    drive(_place_local_crafting_table(ex, state), ex)
                else:
                    if item == "furnace":
                        world.queue("find_blocks", {"blocks": []})
                        flow = SmeltIron(count=1)._furnace(ex, state, work=self.verify_temporary_furnace(world))
                    else:
                        flow = place_block(ex, state, item, target)
                    with self.assertRaises(Replan):
                        drive(flow, ex)
                self.assertEqual(ex.acts, ["dig"])
