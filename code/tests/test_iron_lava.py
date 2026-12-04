"""Offline drive coverage for the local water kit used before long mining descents."""
import unittest
from unittest.mock import patch

from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import Replan
from mcagent.skills.mine_water import prepare_mine_water
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

_SOURCE = (0, 64, 2)
_TABLE = (-1, 64, 0)


class WaterWorld(ScriptedWorld):
    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, *, water="water", level=0, table=False, portable=False, completed=()):
        items = {"bucket": 1, "iron_ingot": 3}
        blocks = {(0, 63, 0): "stone"}
        if water:
            blocks[_SOURCE] = water
        if table:
            blocks[_TABLE] = "crafting_table"
        if portable:
            items["crafting_table"] = 1
            blocks[(1, 63, 0)] = "stone"
        super().__init__(blocks=blocks, items=items)
        self.st["dimension"] = "overworld"
        self.level = level
        self.queue("advancements", {"ready": True, "advancements": [
            {"id": f"minecraft:story/{name}", "status": "completed"} for name in completed
        ]})

    def get_block(self, pos):
        seen = super().get_block(pos)
        if seen.get("name") in ("water", "water_cauldron"):
            return {**seen, "properties": {"level": self.level}}
        return seen

    @staticmethod
    def find_water(world, *, types, **_):
        assert set(types) == {"water", "water_cauldron"}
        # The candidate may lack block states; the fresh point read supplies the level.
        name = world.blocks.get(_SOURCE)
        return {"blocks": [{"name": name, "pos": list(_SOURCE)}] if name else []}

    @staticmethod
    def find_table(world, *, types, **_):
        assert types == ["crafting_table"]
        return {"blocks": [{"name": "crafting_table", "pos": list(pos)}
                           for pos, block in world.blocks.items() if block == "crafting_table"]}

    @staticmethod
    def craft_bucket(world, *, item, count, **_):
        assert (item, count) == ("bucket", 1)
        assert world.items["bucket"] == 1 and world.items["iron_ingot"] == 3
        assert "crafting_table" in world.blocks.values()
        world.items.update(bucket=2, iron_ingot=0)
        return {"crafted": "bucket", "gained": 1}

    @staticmethod
    def fill_bucket(world, *, pos, item, stop_on, **_):
        assert pos == list(_SOURCE) and item == "bucket" and stop_on == ("hurt", "death")
        assert world.items["bucket"] > 0
        world.items["bucket"] -= 1
        world.items["water_bucket"] = 1
        world.blocks.pop(_SOURCE)
        return {"changed": True}


class PrepareMineWaterTests(unittest.TestCase):
    def test_crafts_a_second_bucket_before_filling_and_keeps_a_spare(self):
        world = WaterWorld(table=True)
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("craft", world.craft_bucket)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()

        with patch("mcagent.skills.mine_water.card_hit") as marker:
            steps = drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["craft", "interact"])
        self.assertEqual([step["op"] for step in steps], ["craft", "interact"])
        self.assertEqual((state.count("bucket"), state.count("water_bucket"), state.count("iron_ingot")), (1, 1, 0))
        self.assertEqual(world.blocks[_TABLE], "crafting_table")
        marker.assert_called_once_with("C-982", "下矿前装好一桶水")
        world.assert_exhausted()

    def test_reclaims_only_the_portable_table_it_placed(self):
        world = WaterWorld(portable=True)
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("craft", world.craft_bucket)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["place", "craft", "dig", "interact"])
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn("crafting_table", world.blocks.values())
        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 1))
        world.assert_exhausted()

    def test_no_craft_or_station_search_if_water_cannot_be_collected_here(self):
        for situation in ("no source", "flowing", "blocked", "unsafe footing"):
            with self.subTest(situation=situation):
                world = WaterWorld(water=None if situation == "no source" else "water",
                                   level=3 if situation == "flowing" else 0, table=True)
                if situation == "blocked":
                    world.blocks.update({(0, y, 1): "stone" for y in (64, 65, 66)})
                if situation == "unsafe footing":
                    world.blocks[(0, 63, 0)] = "lava"
                world.queue("find_blocks", world.find_water)
                ex, state = world.session()

                drive(prepare_mine_water(ex, state, state.st), ex)
                self.assertEqual(ex.acts, [])
                self.assertEqual((state.count("bucket"), state.count("iron_ingot")), (1, 3))
                world.assert_exhausted()

    def test_fills_original_bucket_when_table_is_out_of_reach(self):
        world = WaterWorld()
        world.blocks[(0, 64, -8)] = "crafting_table"
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual((state.count("bucket"), state.count("water_bucket"), state.count("iron_ingot")), (0, 1, 3))
        world.assert_exhausted()

    def test_does_not_spend_the_iron_pick_reserve(self):
        world = WaterWorld(table=True)
        world.queue("find_blocks", world.find_water)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()
        bind_reservation_book(state, ReservationBook())

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual(state.count("iron_ingot"), 3)
        world.assert_exhausted()

    def test_under_roof_near_recorded_entrance_can_fill_from_full_cauldron(self):
        world = WaterWorld(water="water_cauldron", level=3, completed=("lava_bucket",))
        world.items["bucket"] = 2
        world.blocks[(0, 66, 0)] = "stone"
        world.queue("find_blocks", world.find_water)
        world.queue("interact", world.fill_bucket)
        ex, state = world.session()
        memo_for(state).set_mine_shaft((-2, 65, 0), lowest_pos=(1, 62, 0))

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        self.assertEqual((state.count("bucket"), state.count("water_bucket")), (1, 1))
        world.assert_exhausted()

    def test_no_supply_actions_when_both_advancements_are_complete(self):
        world = WaterWorld(table=True, completed=("lava_bucket", "form_obsidian"))
        ex, state = world.session()

        drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, [])
        world.assert_exhausted()

    def test_interrupted_craft_does_not_fall_back_to_the_original_bucket(self):
        world = WaterWorld(table=True)
        world.queue("find_blocks", world.find_water, world.find_table)
        world.queue("craft", {"interrupted_by": "hurt"})
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "中断"):
            drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(state.count("water_bucket"), 0)
        world.assert_exhausted()

    def test_receipt_alone_does_not_report_a_water_bucket(self):
        world = WaterWorld()
        world.items["iron_ingot"] = 0
        world.queue("find_blocks", world.find_water)
        world.queue("interact", {"changed": True})
        ex, state = world.session()

        with patch("mcagent.skills.mine_water.card_hit") as marker:
            drive(prepare_mine_water(ex, state, state.st), ex)
        self.assertEqual(ex.acts, ["interact"])
        marker.assert_not_called()
        world.assert_exhausted()
