"""Field crafting table drops are distinct from the dismantled block."""
import math
from unittest import TestCase
from unittest.mock import patch

from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.workstations import reclaim_field_station
from mcagent.skills.world_memo import memo_for


class _Recess(GridWorld):
    table = (1, 14, 0)
    drop = {"id": 1, "type": "item", "name": "item", "item": "crafting_tablex1", "pos": [1.35, 14.15, 0.5]}

    def __init__(self, *, drops=(), hostile=False):
        super().__init__(pos=(0.5, 13.0, 0.5), items={"crafting_table": 1}, blocks={
            (0, 12, 0): "stone", (1, 13, 0): "stone", (1, 15, 0): "stone",
            self.table: "crafting_table",
        })
        self.drops = list(drops)
        self.hostile = hostile

    def dig(self, pos, collect=True, *, stop_on=None):
        receipt = super().dig(pos, collect=False, stop_on=stop_on)
        if self.hostile:
            self.st["nearest_hostile"] = {"name": "zombie", "dist": 3}
        return {**receipt, "gained": {}}

    def get_entities(self, radius=32, types=None):
        return {"entities": self.drops}

    def move_to(self, *args, **kwargs):
        receipt = super().move_to(*args, **kwargs)
        if receipt["pos"][0] > 0.5 and any(drop == self.drop for drop in self.drops):
            self.drops.remove(self.drop)
            self.items["crafting_table"] += 1
        return receipt


class ReclaimCraftingTableTests(TestCase):
    def _reclaim(self, world, on_wait=None, on_settle=None):
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_station("crafting_table", world.table, scope="field")
        before = state.count("crafting_table")
        flow = reclaim_field_station(ex, state, "crafting_table", world.table,
                                     newly_placed=True, portable_table=True)
        reclaimed = None

        def run():
            nonlocal reclaimed
            reclaimed = yield from flow

        with (patch("mcagent.skills.workstations.sleep", side_effect=on_wait),
              patch("mcagent.skills.food_forage.sleep", side_effect=on_settle)):
            steps = drive(run(), ex)
        self.assertNotIn(world.table, memo.stations("crafting_table"))
        return reclaimed, state.count("crafting_table") - before, steps

    def test_delayed_inventory_confirms_reclaim_without_moving(self):
        world = _Recess()

        def arrive(delay):
            if delay >= 0.3:
                world.items["crafting_table"] += 1

        reclaimed, gained, steps = self._reclaim(world, on_wait=arrive)
        self.assertTrue(reclaimed)
        self.assertEqual(gained, 1)
        self.assertEqual([step["op"] for step in steps], ["dig"])

    def test_recovers_nearby_drop_without_leaving_supported_foot_cell(self):
        world = _Recess(drops=[_Recess.drop])
        reclaimed, gained, steps = self._reclaim(world)
        self.assertTrue(reclaimed)
        self.assertEqual(gained, 1)
        self.assertEqual([step["op"] for step in steps], ["dig", "move_to"])
        self.assertEqual(tuple(int(v) for v in world.st["pos"]), (0, 13, 0))

    def test_reaches_adjacent_drop_from_foot_cell_and_awaits_pickup(self):
        drop = {**_Recess.drop, "pos": [1.8, 13.6, 0.3]}
        world = _Recess(drops=[drop])

        def pickup_ready(delay):
            self.assertGreaterEqual(delay, 0.25)
            x, _, z = world.st["pos"]
            if math.hypot(x - drop["pos"][0], z - drop["pos"][2]) < 1.0:
                world.drops.clear()
                world.items["crafting_table"] += 1

        reclaimed, gained, steps = self._reclaim(world, on_settle=pickup_ready)

        self.assertTrue(reclaimed)
        self.assertEqual(gained, 1)
        self.assertEqual([step["op"] for step in steps], ["dig", "move_to"])
        self.assertEqual(world.st["pos"], [0.84, 13.0, 0.3])

    def test_rescans_and_corrects_approach_after_drop_lands(self):
        drop = {**_Recess.drop, "pos": [1.8, 13.6, 0.3]}
        world = _Recess(drops=[drop])

        def land_or_pick_up(_delay):
            if drop["pos"][1] > 13:
                drop["pos"] = [1.78, 13.0, 0.7]
                return
            x, _, z = world.st["pos"]
            if math.hypot(x - drop["pos"][0], z - drop["pos"][2]) < 1.0:
                world.drops.clear()
                world.items["crafting_table"] += 1

        reclaimed, gained, steps = self._reclaim(world, on_settle=land_or_pick_up)

        self.assertTrue(reclaimed)
        self.assertEqual(gained, 1)
        self.assertEqual([step["op"] for step in steps], ["dig", "move_to", "move_to"])
        self.assertEqual(steps[1]["pos"], (0.84, 13.0, 0.3))
        self.assertEqual(world.st["pos"], [0.84, 13.0, 0.7])

    def test_portable_table_disables_gateway_walk_after_dig(self):
        world = _Recess(drops=[_Recess.drop])
        dig = world.dig

        def gateway_dig(pos, collect=True, *, stop_on=None):
            receipt = dig(pos, collect=collect, stop_on=stop_on)
            if collect:  # The gateway may pick up the table but drop the bot off the stair.
                world.st["pos"] = [1.5, 10.0, 1.5]
                world.items["crafting_table"] += 1
            return receipt

        with patch.object(world, "dig", side_effect=gateway_dig) as action:
            reclaimed, gained, steps = self._reclaim(world)

        self.assertIs(action.call_args.kwargs["collect"], False)
        self.assertTrue(reclaimed)
        self.assertEqual(gained, 1)
        self.assertEqual([step["op"] for step in steps], ["dig", "move_to"])
        self.assertEqual(tuple(int(v) for v in world.st["pos"]), (0, 13, 0))

    def test_missing_drop_does_not_report_success_or_chase_other_drops(self):
        for drops, hostile in (
            ([{**_Recess.drop, "item": "oak_planksx1"}, {**_Recess.drop, "pos": [3.5, 13, 0.5]}], False),
            ([_Recess.drop], True),
        ):
            with self.subTest(hostile=hostile):
                reclaimed, gained, steps = self._reclaim(_Recess(drops=drops, hostile=hostile))
                self.assertFalse(reclaimed)
                self.assertEqual(gained, 0)
                self.assertEqual([step["op"] for step in steps], ["dig", "station_drop_pending"])
