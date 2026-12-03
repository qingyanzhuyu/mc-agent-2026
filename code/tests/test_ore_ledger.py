"""Post-dig landing contracts for opportunistic ore mining."""
from __future__ import annotations

import unittest

from mcagent.runtime import Replan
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
