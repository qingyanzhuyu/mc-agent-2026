"""Offline regressions for MineStone stairs at a riverbank."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.starter_skills import MineStone, reset_world_memo
from mcagent.runtime import Replan
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for


class _Riverbank(GridWorld):
    def __init__(self, *, flood_after=None, flooded_cell=None, wet_flag=None):
        super().__init__(blocks={(1, 62, 0): "bedrock", (1, 63, 0): "gravel", (1, 65, 0): "gravel"},
                         items={"stone_pickaxe": 1})
        self.st["held"] = {"name": "stone_pickaxe"}
        self.waterlogged = {}
        self.flood_after = flood_after
        self.flooded_cell = flooded_cell
        self.wet_flag = wet_flag

    def find_blocks(self, **kwargs):
        return {"blocks": []}

    def get_block(self, pos):
        if tuple(pos) in self.waterlogged:
            return {"name": "oak_stairs", "properties": {"waterlogged": self.waterlogged[tuple(pos)]}}
        return super().get_block(pos)

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if tuple(pos) == self.flood_after:
            if self.flooded_cell is not None:
                self.blocks[self.flooded_cell] = "water"
            if self.wet_flag:
                self.st[self.wet_flag] = True
        return result

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        if self.flood_after is None and self.wet_flag:
            self.st[self.wet_flag] = True
        return result

    def cuts_and_steps(self):
        return [(op, tuple(args["pos"])) for op, args in self.calls if op in {"dig", "move_to"}]


class MineStoneRiverbankTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_river_next_to_middle_cut_blocks_start_of_stair(self):
        world = _Riverbank()
        world.blocks[1, 64, -1] = "water"
        ex, state = world.session()

        self.assertFalse(MineStone._safe_stair_column(ex, 1, 63, 0, voxel_cache_for(state), "overworld"))
        with self.assertRaises(Replan):
            drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [])

    def test_column_checks_waterlogging_but_excludes_previous_stair_column(self):
        for value in (True, "true"):
            for wet_cell in ((1, 64, 0), (2, 63, 0), (1, 65, 1)):
                with self.subTest(value=value, wet_cell=wet_cell):
                    world = _Riverbank()
                    world.waterlogged[wet_cell] = value
                    world.waterlogged[0, 64, 0] = True
                    ex, state = world.session()
                    vc = voxel_cache_for(state)
                    self.assertFalse(MineStone._safe_stair_column(
                        ex, 1, 63, 0, vc, "overworld", prev_cell=(0, 64, 0),
                    ))
                    del world.waterlogged[wet_cell]
                    self.assertTrue(MineStone._safe_stair_column(
                        ex, 1, 63, 0, vc, "overworld", prev_cell=(0, 64, 0), force=True,
                    ))

    def test_side_water_revealed_after_first_cut_stops_further_digging(self):
        first = (1, 65, 0)
        world = _Riverbank(flood_after=first, flooded_cell=(1, 64, 1))
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "阶梯.*流体"):
            drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [("dig", first)])

    def test_side_water_after_unconfirmed_cut_stops_recovery_move(self):
        first = (1, 65, 0)
        world = _Riverbank()
        world.blocks[0, 63, 1] = "bedrock"  # A dry recovery stance would otherwise be available.
        ex, state = world.session()

        def unconfirmed(pos, **kwargs):
            world.calls.append(("dig", {"pos": pos}))
            world.blocks[1, 64, 1] = "water"
            raise ApiError("dig_unconfirmed", "block still exists")

        with patch.object(world, "dig", side_effect=unconfirmed):
            with self.assertRaisesRegex(Replan, "阶梯.*流体"):
                drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [("dig", first)])

    def test_water_after_last_cut_stops_step_into_column(self):
        first, last = (1, 65, 0), (1, 63, 0)
        world = _Riverbank(flood_after=last, flooded_cell=last)
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "阶梯.*流体"):
            drive(MineStone(count=1), ex, state)
        self.assertEqual(world.cuts_and_steps(), [("dig", first), ("dig", last)])

    def test_wet_status_stops_digging_or_saving_the_landing_as_a_shaft(self):
        first, last = (1, 65, 0), (1, 63, 0)
        for flag in ("in_water", "submerged"):
            for flooded_after in (first, None):
                with self.subTest(flag=flag, flooded_after=flooded_after):
                    world = _Riverbank(flood_after=flooded_after, wet_flag=flag)
                    ex, state = world.session()

                    with self.assertRaisesRegex(Replan, "采石.*入水"):
                        drive(MineStone(count=1), ex, state)
                    actions = [("dig", first)]
                    if flooded_after is None:
                        actions += [("dig", last), ("move_to", (1.5, 63.0, 0.5))]
                    self.assertEqual(world.cuts_and_steps(), actions)
                    self.assertIsNone(memo_for(state).get_mine_shaft(dimension="overworld"))
