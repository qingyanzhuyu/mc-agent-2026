"""CraftGear keeps furnace work on the current mine route when possible."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.starter_skills import CraftGear, reset_world_memo
from mcagent.runtime import EnvBlocked
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.sightline import STATION_EYE_REACH, can_reach_block
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class _FurnaceWorld(RichGridWorld):
    def __init__(self, blocks, *, items=None):
        super().__init__(pos=(0.5, 33, 0.5), blocks=blocks,
                         items={"cobblestone": 8, "iron_pickaxe": 1, **(items or {"crafting_table": 1})})
        self.crafted_at = []

    def craft(self, item, count=1, *, stop_on=None):
        if item == "furnace":
            table = next((p for p, name in self.blocks.items() if name == "crafting_table"
                          and can_reach_block(self, self.st, p, reach=STATION_EYE_REACH,
                                              read_block=self.get_block)), None)
            if table is None:
                raise ApiError("need_crafting_table", "no table in reach")
            self.crafted_at.append((tuple(self.st["pos"]), table))
        return super().craft(item, count, stop_on=stop_on)


def _boxed_start():
    return {
        (0, 32, 0): "stone", (0, 36, 0): "stone",
        **{(x, y, z): "bedrock" for x, z in ((-1, 0), (0, -1), (0, 1)) for y in (33, 34, 35)},
    }


class CraftGearMineRecoveryTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def test_furnace_stops_at_the_first_tread_with_a_reachable_old_table(self):
        # Rock over the next tread must be cut as the bot climbs, not bypassed
        # by a single move_to to the table. Bedrock sides are not a recess option.
        blocks = _boxed_start()
        for x in range(1, 37):
            y = 33 + x
            blocks[x, y - 1, 0] = "stone"
            blocks[x, y, 0] = "dirt"
            if y < 69:
                blocks[x, y + 3, 0] = "stone"
            for z in (-1, 1):
                for dy in (-1, 0, 1, 2):
                    blocks[x, y + dy, z] = "bedrock"
        table = (15, 48, 2)
        blocks[table] = "crafting_table"
        blocks.pop((15, 48, 1))
        blocks.pop((15, 49, 1))
        world = _FurnaceWorld(blocks, items={"iron_pickaxe": 1})
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table)

        steps = drive(CraftGear(item="furnace"), ex, state)

        self.assertEqual(world.crafted_at, [((15.5, 48, 0.5), table)])
        self.assertEqual(state.count("furnace"), 1)
        self.assertEqual([s["pos"][1] for s in steps
                          if s["op"] == "move_to" and s.get("reason") == "mine_return_climb"], list(range(34, 49)))
        self.assertNotIn("place", ex.acts)

    def test_after_surface_return_places_newly_acquired_table_before_approaching_old_table(self):
        surface = (0.5, 69, 0.5)
        old_table = (40, 69, 0)
        blocks = {**_boxed_start(), (1, 33, 0): "bedrock", (1, 34, 0): "bedrock",
                  (0, 68, 0): "stone", (1, 68, 0): "stone", (-1, 68, 0): "stone",
                  old_table: "crafting_table"}
        world = _FurnaceWorld(blocks, items={"iron_pickaxe": 1})
        ex, state = world.session()
        record_mine_trail(state, [surface, state.pos], scope=state.world_scope())
        memo_for(state).record_station("crafting_table", old_table)

        move_to = world.move_to

        def pick_up_table(*args, **kwargs):
            result = move_to(*args, **kwargs)
            if tuple(world.st["pos"]) == surface:
                world.items["crafting_table"] = 1
                state.invalidate_inventory()
            return result

        with patch.object(world, "move_to", side_effect=pick_up_table):
            steps = drive(CraftGear(item="furnace"), ex, state)

        self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "move_to"], [surface])
        self.assertEqual(world.crafted_at, [(surface, (1, 69, 0))])
        self.assertEqual(state.count("furnace"), 1)

    def test_checks_adjacent_trail_treads_before_full_return_without_an_old_table(self):
        for wet in (False, True):
            with self.subTest(wet=wet):
                room = (2.5, 35, 0.5)
                trail = [(0.5, 69, 0.5), room, (1.5, 34, 0.5), (0.5, 33, 0.5)]
                blocks = {**_boxed_start(), (1, 33, 0): "stone", (2, 34, 0): "stone",
                          (1, 34, 1): "bedrock", (1, 34, -1): "bedrock",
                          (1, 35, 1): "bedrock", (1, 35, -1): "bedrock", (2, 34, 1): "stone"}
                if wet:
                    blocks[1, 34, 0] = "water"
                world = _FurnaceWorld(blocks, items={"oak_planks": 4})
                ex, state = world.session()
                record_mine_trail(state, trail, scope=state.world_scope())
                if wet:
                    # No safe alternative in this fixture: a flooded recorded tread
                    # must not be used for the short worksite search.
                    with self.assertRaises(EnvBlocked):
                        drive(CraftGear(item="furnace"), ex, state)
                    self.assertNotIn("move_to", ex.acts)
                    self.assertNotIn("place", ex.acts)
                    continue

                steps = drive(CraftGear(item="furnace"), ex, state)

                self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "move_to"], trail[2:0:-1])
                self.assertEqual(world.crafted_at, [(room, (2, 35, 1))])
                self.assertEqual(state.count("furnace"), 1)
