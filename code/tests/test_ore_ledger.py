"""Post-dig landing contracts for opportunistic ore mining."""
from __future__ import annotations

import unittest

from mcagent.runtime import Replan
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.ore_ledger import _check_local_ore_drift, mine_reachable_ores_and_record
from mcagent.skills.testing import GridWorld, drive


class OreLedgerDriftTests(unittest.TestCase):
    def test_in_place_pickup_can_step_back_up_one_dry_stair(self):
        coal, other = (-1, 72, 0), (2, 72, 0)

        class StairPickupWorld(GridWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect=False, stop_on=stop_on)
                if collect and tuple(pos) == coal:
                    self.items["coal"] = 1
                    self.st["pos"] = [-0.5, 72.0, 0.5]
                    result["gained"] = {"coal": 1}
                return result

        world = StairPickupWorld(
            pos=(0.5, 71.0, 0.5), items={"stone_pickaxe": 1},
            blocks={(0, 70, 0): "stone", (-1, 71, 0): "stone", coal: "coal_ore", other: "coal_ore"},
        )
        ex, state = world.session()
        count = None

        def flow():
            nonlocal count
            count = yield from mine_reachable_ores_and_record(
                ex, state, blocks=[{"name": "coal_ore", "pos": cell} for cell in (coal, other)],
            )

        drive(flow(), ex)
        self.assertEqual(count, 1)
        self.assertEqual(state.count("coal"), 1)
        self.assertEqual(world.blocks.get(other), "coal_ore")

    def test_uphill_drift_requires_adjacent_dry_support(self):
        for landing, floor in (
            ((-0.5, 72.0, 0.5), "air"),
            ((-0.5, 72.0, 0.5), "water"),
            ((-0.5, 73.0, 0.5), "stone"),
            ((-0.5, 72.0, 1.5), "stone"),
        ):
            with self.subTest(landing=landing, floor=floor):
                _, y, z = landing
                world = GridWorld(pos=landing, blocks={(0, 70, 0): "stone", (-1, int(y) - 1, int(z)): floor})
                ex, _ = world.session()
                with self.assertRaisesRegex(Replan, "顺手采矿后未确认邻近矿道站位安全"):
                    _check_local_ore_drift(ex, world.status(), "overworld", (0.5, 71.0, 0.5))

    def test_anchored_sweep_stops_after_dig_on_recorded_dry_stair(self):
        start, landing = (0.5, 66.0, 0.5), (-0.5, 67.0, 0.5)
        foot = (-1, 66, 0)
        ore, other = (0, 68, -1), (2, 68, 0)

        class DriftWorld(GridWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect=collect, stop_on=stop_on)
                self.st["pos"] = list(landing)
                self.blocks[foot] = landing_floor
                return result

        for recorded, landing_floor, failure in (
            (True, "stone", None),
            (False, "stone", "顺手采矿期间离开已确认的矿道站位"),
            (True, "water", "顺手采矿后未确认邻近矿道站位安全"),
        ):
            with self.subTest(recorded=recorded, landing_floor=landing_floor):
                world = DriftWorld(
                    pos=start, items={"stone_pickaxe": 1},
                    blocks={(0, 65, 0): "stone", foot: "stone", ore: "iron_ore", other: "iron_ore"},
                )
                world.st["dimension"] = "overworld"
                ex, state = world.session()
                if recorded:
                    record_mine_trail(
                        state, [(-1.5, 68.0, 0.5), landing, start],
                        scope=state.world_scope(), dry_descent=True, surface_entry=True,
                    )
                count = None

                def flow():
                    nonlocal count
                    count = yield from mine_reachable_ores_and_record(
                        ex, state, pickup_origin=(0, 66, 0),
                        blocks=[{"name": "iron_ore", "pos": cell} for cell in (ore, other)],
                    )

                if failure:
                    with self.assertRaisesRegex(Replan, failure):
                        drive(flow(), ex)
                else:
                    drive(flow(), ex)
                    self.assertEqual(count, 1)
                self.assertNotIn(ore, world.blocks)
                self.assertEqual(world.blocks.get(other), "iron_ore")
                self.assertEqual(tuple(state.pos), landing)
