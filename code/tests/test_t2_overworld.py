import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.t2_overworld import _smelt_copper_ingots
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_copper_age_smelting import CopperFurnaceWorld, FURNACE


class WaxFurnaceWorld(CopperFurnaceWorld):
    def find_blocks(self, types=None, radius=16, limit=20, *, properties=None, mature=None):
        return super().find_blocks(types, radius, limit)

    def wax_clock(self):
        def advance(seconds):
            self.now += seconds

        return patch("mcagent.skills.t2_overworld.time", SimpleNamespace(sleep=advance))


class WaxCopperSmeltingTests(unittest.TestCase):
    def test_narrow_recess_smelt_reopens_once_and_reclaims_the_portable_furnace(self):
        blocks = {(x, y, z): "stone" for x in range(-1, 2) for y in range(63, 67)
                  for z in range(-1, 2) if (x, y, z) not in {(0, 64, 0), (0, 65, 0)}}
        world = WaxFurnaceWorld({"raw_copper": 3, "coal": 1, "furnace": 1, "stone_pickaxe": 1},
                                blocks=blocks, smelt_after=30)
        ex, state = world.session()
        original_view = world.window_view
        missed = []

        def window_view(target, **kwargs):
            if world.input_at is not None and world.now > world.input_at and not missed:
                missed.append(tuple(target["pos"]))
                raise ApiError("no_window")
            return original_view(target, **kwargs)

        with world.wax_clock(), patch.object(world, "window_view", side_effect=window_view):
            drive(_smelt_copper_ingots(ex, state, 3, 16), ex)

        placed, = [tuple(args["pos"]) for op, args in world.calls if op == "place"]
        self.assertEqual(missed, [placed])
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [placed, placed])
        self.assertEqual(set(blocks) - set(world.blocks), {placed})
        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertEqual(state.count("furnace"), 1)
        self.assertNotIn(placed, memo_for(state).stations("furnace"))
        self.assertEqual(world.ops, [("put", "raw_copper", placed), ("put", "coal", placed),
                                     ("take", "copper_ingot", placed)])

    def test_existing_furnace_poll_reopens_at_most_once_and_only_if_still_present(self):
        for disappears in (False, True):
            with self.subTest(disappears=disappears):
                world = WaxFurnaceWorld({"raw_copper": 1, "coal": 1}, smelt_after=10)
                ex, state = world.session()
                original_view = world.window_view
                failed_views = []

                def window_view(target, **kwargs):
                    if world.input_at is not None and world.now > world.input_at:
                        failed_views.append(tuple(target["pos"]))
                        if disappears:
                            del world.blocks[FURNACE]
                        raise ApiError("no_window")
                    return original_view(target, **kwargs)

                with world.wax_clock(), patch.object(world, "window_view", side_effect=window_view):
                    with self.assertRaisesRegex(Replan, "no_window"):
                        drive(_smelt_copper_ingots(ex, state, 1, 16), ex)

                self.assertEqual(failed_views, [FURNACE] * (1 if disappears else 2))
                self.assertEqual(world.ops, [("put", "raw_copper", FURNACE), ("put", "coal", FURNACE)])
                self.assertFalse(any(op in ("place", "dig") for op, _ in world.calls))
