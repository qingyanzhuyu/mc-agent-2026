from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import brake_ledger
from mcagent.loop.auditor import SoakObserver
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.copper_smelt import SmeltCopper
from mcagent.skills.recipes import craft_recipe
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.workstations import TempStationUnavailable, _temp_position, temp_station
from mcagent.skills.world_memo import memo_for

from test_copper_age_smelting import CopperFurnaceWorld


class StationWorld(CopperFurnaceWorld):
    def craft(self, item, count=1, *, stop_on=None):
        if item != "diamond_pickaxe":
            return super().craft(item, count, stop_on=stop_on)
        assert "crafting_table" in self.blocks.values()
        assert self.items["diamond"] >= 3 and self.items["stick"] >= 2
        self.items["diamond"] -= 3
        self.items["stick"] -= 2
        self.items[item] = self.items.get(item, 0) + 1
        self.calls.append(("craft", {"item": item}))
        return {"crafted": item, "gained": 1, "used_table": True}

    def dig(self, pos, collect=True, *, stop_on=None, tool=None):
        if self.blocks[tuple(pos)] in ("furnace", "stone"):
            assert tool == "stone_pickaxe"
        return super().dig(pos, collect, stop_on=stop_on, tool=tool)


class TempStationTests(unittest.TestCase):
    def test_snow_clear_records_no_collection_for_auditor(self):
        snow, fallback = (1, 64, 0), (-2, 64, 0)
        for error in (None, "dig_unconfirmed"):
            with self.subTest(error=error), TemporaryDirectory() as run_dir:
                world = GridWorld(
                    blocks={snow: "snow", (0, 63, 0): "stone", (1, 63, 0): "stone", (-2, 63, 0): "stone"},
                    items={"furnace": 1},
                )
                ex, state = world.session()
                original_dig = world.dig

                def dig(pos, collect=True, **kwargs):
                    if error:
                        raise ApiError(error)
                    return {**original_dig(pos, collect, **kwargs), "tool": "iron_sword",
                            "warning": "no proper tool: block drops nothing"}

                with patch.object(world, "dig", side_effect=dig):
                    steps = drive(_temp_position(
                        ex, state, state.st, "furnace", world.status, lambda cell: cell in (snow, fallback),
                        excavate=True, hand_stone=False, placed=[], excavation_tool=None, on_carve=None,
                        on_carve=None,
                    ), ex)

                clear, = (step for step in steps if step["op"] == "dig")
                observer = SoakObserver(run_dir)
                observer._check_step_cheap(None, clear, state)
                self.assertFalse(observer._incidents)
                self.assertIs(clear["collect"], False)
                self.assertEqual(clear.get("error_code"), error)
                self.assertEqual(world.blocks[fallback if error else snow], "furnace")

    def craft_pick(self, blocks, **stock):
        world = StationWorld({"diamond": 3, "stick": 2, **stock}, blocks=blocks)
        ex, state = world.session()
        drive(temp_station(ex, state, state.snapshot(), work=lambda pos: craft_recipe(
            ex, state, "diamond_pickaxe", table_pos=pos)), ex)
        self.assertEqual(world.items["diamond_pickaxe"], 1)
        return world, state

    def test_fully_enclosed_tunnel_carves_one_cell_and_recovers_table(self):
        blocks = {(x, y, z): "stone" for x in range(-1, 2) for y in range(63, 67)
                  for z in range(-1, 2) if (x, y, z) not in {(0, 64, 0), (0, 65, 0)}}
        world, _ = self.craft_pick(blocks, crafting_table=1, stone_pickaxe=1)
        self.assertEqual([op for op, _ in world.calls], ["dig", "place", "craft", "dig"])
        self.assertEqual(len(blocks.keys() - world.blocks.keys()), 1)
        self.assertEqual(world.blocks[0, 63, 0], "stone")
        self.assertEqual(world.items["crafting_table"], 1)

    def test_one_standable_neighbor_and_side_anchor_work_without_excavation(self):
        blocks = {(0, 63, 0): "stone", (1, 63, 0): "stone", (0, 66, 0): "stone"}
        world, _ = self.craft_pick(blocks, crafting_table=1)
        self.assertEqual([op for op, _ in world.calls], ["place", "craft", "dig"])
        self.assertEqual(world.blocks, blocks)
        self.assertEqual(world.items["crafting_table"], 1)

        world, _ = self.craft_pick({(0, 66, 0): "stone"}, crafting_table=1)
        placed = next(args["pos"] for op, args in world.calls if op == "place")
        self.assertEqual(sum(abs(a - b) for a, b in zip(placed, (0, 66, 0))), 1)
        self.assertEqual(world.items["crafting_table"], 1)

    def test_four_planks_make_a_portable_table(self):
        world, _ = self.craft_pick({(0, 63, 0): "stone", (1, 63, 0): "stone"}, oak_planks=4)
        self.assertEqual(world.calls[0], ("craft", {"item": "crafting_table"}))
        self.assertEqual(world.items["crafting_table"], 1)

    def test_hostile_within_three_blocks_defers_before_any_work(self):
        world = StationWorld({"crafting_table": 1}, blocks={(0, 63, 0): "stone"})
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 3.0}
        ex, state = world.session()
        with self.assertRaises(TempStationUnavailable):
            drive(temp_station(ex, state, state.snapshot(), work=lambda _: self.fail("unsafe work")), ex)
        self.assertEqual(world.calls, [])

    def test_existing_camp_table_is_used_and_not_broken(self):
        table = (2, 65, 0)
        blocks = {table: "crafting_table", (0, 63, 0): "stone"}
        world = StationWorld({"diamond": 3, "stick": 2, "crafting_table": 1}, blocks=blocks)
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", table, scope="camp")
        drive(temp_station(ex, state, state.snapshot(), work=lambda pos: craft_recipe(
            ex, state, "diamond_pickaxe", table_pos=pos)), ex)
        self.assertEqual(world.calls, [("craft", {"item": "diamond_pickaxe"})])
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertEqual(world.items["diamond_pickaxe"], 1)

    def test_rejected_placement_without_item_consumption_does_not_claim_the_block(self):
        world = StationWorld({"diamond": 3, "stick": 2, "crafting_table": 1}, blocks={
            (0, 63, 0): "stone", (1, 63, 0): "stone", (-1, 63, 0): "stone",
        })
        ex, state = world.session()
        placed_by_someone_else = []
        place = world.place

        def race(item, pos, **kwargs):
            if not placed_by_someone_else:
                placed_by_someone_else.append(tuple(pos))
                world.blocks[tuple(pos)] = item
                raise ApiError("occupied")
            return place(item, pos, **kwargs)

        worked_at = []

        def craft_at(cell):
            worked_at.append(cell)
            yield from craft_recipe(ex, state, "diamond_pickaxe", table_pos=cell)

        with patch.object(world, "place", side_effect=race):
            drive(temp_station(ex, state, state.snapshot(), work=craft_at, reuse=False), ex)
        external, = placed_by_someone_else
        used, = worked_at
        self.assertNotEqual(external, used)
        self.assertEqual(world.blocks[external], "crafting_table")
        self.assertNotIn(used, world.blocks)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_crafting_a_table_does_not_convert_logs_required_by_the_target_recipe(self):
        world = StationWorld({"resin_block": 1, "pale_oak_log": 2}, blocks={(0, 63, 0): "stone"})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(craft_recipe(ex, state, "creaking_heart"), ex)
        self.assertEqual(state.count("pale_oak_log"), 2)
        self.assertFalse(any(op in ("craft", "place") for op, _ in world.calls))

    def test_copper_batch_makes_furnace_waits_and_recovers_it(self):
        blocks = {(0, 63, 0): "stone", (1, 63, 0): "stone", (0, 63, 1): "stone"}
        world = StationWorld({"cobblestone": 8, "oak_planks": 4, "stone_pickaxe": 1,
                              "raw_copper": 3, "coal": 1}, blocks=blocks, smelt_after=4)
        ex, state = world.session()
        original_dig = world.dig

        def delayed_drop(pos, *args, **kwargs):
            kind = world.blocks[tuple(pos)]
            receipt = original_dig(pos, *args, **kwargs)
            if kind == "furnace":
                del world.items[kind]
                receipt["gained"] = {}
            return receipt

        with (world.copper_clock(), patch.object(world, "dig", side_effect=delayed_drop),
              patch("mcagent.skills.workstations.sleep", side_effect=lambda _: world.items.update(furnace=1))):
            drive(SmeltCopper(), ex, state)
        self.assertEqual(world.items.get("copper_ingot"), 3)
        self.assertEqual(world.items.get("furnace"), 1)
        self.assertEqual(world.items.get("crafting_table"), 1)
        self.assertEqual(world.blocks, blocks)
        self.assertFalse(any(op == "move_to" for op, _ in world.calls))

    def test_unconfirmed_furnace_reclaim_only_prunes_a_confirmed_missing_station(self):
        for outcome in ("receipt", "dig_unconfirmed", "still_present", "not_loaded", "interrupted"):
            with self.subTest(outcome=outcome):
                world = StationWorld({"furnace": 1, "stone_pickaxe": 1}, blocks={(0, 63, 0): "stone"})
                ex, state = world.session()
                cache, memo = voxel_cache_for(state), memo_for(state)
                placed = []
                other = (6, 64, 0)
                memo.record_station("furnace", other)

                def work(cell):
                    placed.append(cell)
                    state.set_sealed_shelter({"work_stations": {"furnace": cell, "crafting_table": other}})
                    yield {"op": "work"}

                def unconfirmed_dig(pos, **kwargs):
                    cell, = placed
                    self.assertEqual(tuple(pos), cell)
                    cache.ingest_find_blocks({"blocks": [{"pos": pos, "name": "furnace"}]}, dimension="overworld")
                    self.assertEqual(cache.peek_block(cell, dimension="overworld")["name"], "furnace")
                    if outcome not in ("still_present", "interrupted"):
                        del world.blocks[cell]
                    if outcome == "not_loaded":
                        world.get_block = lambda _: {}
                    if outcome == "dig_unconfirmed":
                        raise ApiError("dig_unconfirmed")
                    return {"ok": False, "removed": False,
                            **({"interrupted_by": "hurt"} if outcome == "interrupted" else {})}

                flow = temp_station(ex, state, state.st, "furnace", work=work, reuse=False)
                with patch.object(world, "dig", side_effect=unconfirmed_dig):
                    if outcome == "interrupted":
                        with self.assertRaisesRegex(Replan, "回收中断"):
                            drive(flow, ex)
                    else:
                        drive(flow, ex)

                cell, = placed
                if outcome != "interrupted":
                    self.assertEqual(cache.peek_block(cell, dimension="overworld"), {})
                pruned = outcome in ("receipt", "dig_unconfirmed")
                self.assertEqual(set(memo.stations("furnace")), {other} if pruned else {other, cell})
                self.assertEqual(state.get_sealed_shelter()["work_stations"],
                                 {"crafting_table": other} if pruned else {"crafting_table": other, "furnace": cell})

    def test_worksite_rejections_do_not_accumulate_area_bans(self):
        world = StationWorld({}, blocks={})
        _, state = world.session()
        errors = (
            TempStationUnavailable("4 格内未能放置临时 crafting_table"),
            EnvBlocked("当前站位没有可达工作台或可安全放台的空位",
                       missing_predicate="crafting_table_worksite", searched_volume="当前工位",
                       wake_on="cell_or_inventory_changed"),
        )
        for error in errors:
            for now in range(4):
                self.assertIsNone(brake_ledger.record_failure(
                    state, "craft_gear", "replan", "replan", str(error), error, now=float(now),
                ))
            self.assertFalse(brake_ledger.area_banned("craft_gear", state, now=4.0))
