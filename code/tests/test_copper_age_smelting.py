"""Copper batch priority, finite fuel/stock budget and full-bag recovery."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.copper_furnace import COPPER_BATCH, _fuel_plan
from mcagent.skills.copper_smelt import SmeltCopper
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import LONG_TRIP_COUNT, SmeltIron
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

FURNACE = (0, 64, 2)


class CopperFurnaceWorld(GridWorld):
    def __init__(self, items, *, blocks=None, pos=(0.5, 64, 0.5)):
        if blocks is None:
            blocks = {(0, 63, 0): "stone", (0, 63, 1): "stone", FURNACE: "furnace"}
        super().__init__(blocks=blocks, items=items, pos=pos)
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000, armor_points=0)
        self.sections = {section: [] for section in ("input", "output", "fuel")}
        self.info = {}
        self.ops = []

    def session(self):
        ex, state = super().session()
        if self.blocks.get(FURNACE) == "furnace":
            memo_for(state).record_station("furnace", FURNACE)
        return ex, state

    def inventory(self, timeout=10):
        stacks = [{"name": name, "count": min(64, count - offset)}
                  for name, count in self.items.items() for offset in range(0, count, 64)]
        for stack in stacks:
            if stack["name"] == "stone_pickaxe":
                stack["durability"] = [131, 131]
        return {"items": [{**stack, "slot": slot} for slot, stack in enumerate(stacks)],
                "empty_slots": 36 - len(stacks), "armor": dict.fromkeys(("chest", "head", "legs", "feet"))}

    def find_blocks(self, types=None, radius=16, limit=20):
        return {"blocks": [{"pos": list(pos), "name": name} for pos, name in self.blocks.items()
                           if name in (types or ()) and math.dist(pos, self.st["pos"]) <= radius][:limit]}

    def window_view(self, target, *, stop_on=None):
        assert self.blocks[tuple(target["pos"])] == "furnace"
        return {"window": "furnace", "sections": deepcopy(self.sections), "info": dict(self.info)}

    def drop(self, item, count=1, *, stop_on=None):
        self.ops.append(("drop", item, count))
        self.items[item] -= count
        return self.inventory()

    def window_act(self, target, ops, *, stop_on=None):
        done = []
        for op in ops:
            if op["op"] == "put":
                item, section, count = op["item"], op["to"], op["count"]
                assert not self.sections[section] and 0 < count <= 64 and self.items[item] >= count
                self.items[item] -= count
                self.sections[section] = [{"name": item, "count": count}]
                done.append({**op, "put": item})
            else:
                section = op["from"]
                stack, = self.sections[section]
                item = stack["name"]
                count = min(op.get("count", stack["count"]), stack["count"])
                if not self.items.get(item) and self.inventory()["empty_slots"] == 0:
                    raise ApiError("inventory_full", "背包满")
                stack["count"] -= count
                if not stack["count"]:
                    self.sections[section].clear()
                self.items[item] = self.items.get(item, 0) + count
                done.append({**op, "took": {item: count}})
            self.ops.append((op["op"], item, tuple(target["pos"])))
        raw = self.sections["input"]
        if raw and raw[0]["name"] == "raw_iron":
            if self.sections["fuel"] and not self.info.get("burning"):
                self.sections["fuel"].clear()
                self.info.update(burning=True, fuel_left=0.75)
            if self.info.get("burning"):
                self.sections["output"] = [{"name": "iron_ingot", "count": raw[0]["count"]}]
                raw.clear()
        return {"done": done, "window": self.window_view(target)}


def ready_copper(world, state, count=3):
    world.sections["output"] = [{"name": "copper_ingot", "count": count}]
    return lease_book_for(state).register_lease(FURNACE, input_item="raw_copper", count=count,
                                                consumer=COPPER_BATCH, ready_at=0)


class CopperAgeSmeltingTests(unittest.TestCase):
    def test_fuel_plan_limits_one_slot_and_leaves_wood_reserve(self):
        for item, stock, expected in (("leaf_litter", 120, (32, "leaf_litter", 64)),
                                      ("birch_log", 7, (4, "birch_log", 3)),
                                      ("oak_planks", 7, (4, "oak_planks", 3)),
                                      ("charcoal", 1, (8, "charcoal", 1))):
            with self.subTest(item=item):
                _, state = CopperFurnaceWorld({item: stock}).session()
                self.assertEqual(_fuel_plan(state, 64, {}), expected)

    def test_existing_furnace_limits_batch_by_demand_fuel_and_eight_item_cap(self):
        for ingots, fuel_stock, expected in ((18, 120, 2), (15, 7, 3), (0, 120, 8)):
            with self.subTest(ingots=ingots, fuel_stock=fuel_stock):
                world = CopperFurnaceWorld({"raw_copper": 64, "copper_ingot": ingots, "leaf_litter": fuel_stock})
                ex, state = world.session()
                drive(SmeltCopper(), ex, state)
                self.assertEqual(world.sections["fuel"], [{"name": "leaf_litter", "count": 2 * expected}])
                self.assertEqual(world.sections["input"], [{"name": "raw_copper", "count": expected}])
                self.assertEqual(lease_book_for(state).get_lease(FURNACE).count, expected)

    def test_preserves_last_portable_furnace_but_can_use_a_nearby_one(self):
        site = {(0, 63, 0): "stone", (0, 63, 1): "stone", (1, 64, 0): "stone"}
        for existing, spare, iron_pick in ((False, 7, 0), (True, 0, 0), (False, 8, 0), (False, 0, 1)):
            with self.subTest(existing=existing, spare=spare, iron_pick=iron_pick):
                world = CopperFurnaceWorld({"furnace": 1, "raw_copper": 20, "birch_log": 9,
                                            "cobblestone": spare, "iron_pickaxe": iron_pick},
                                           blocks={**site, **({FURNACE: "furnace"} if existing else {})})
                ex, state = world.session()
                if not (existing or spare >= 8 or iron_pick):
                    with self.assertRaises(EnvBlocked):
                        drive(SmeltCopper(), ex, state)
                    self.assertEqual(world.ops, [])
                    self.assertEqual(world.items["furnace"], 1)
                    self.assertFalse(SmeltCopper().can_start(state))
                    continue
                drive(SmeltCopper(), ex, state)
                self.assertEqual(world.items["furnace"], int(existing))
                self.assertEqual(world.items["birch_log"], 4)
                self.assertEqual(world.sections["input"], [{"name": "raw_copper", "count": 7}])
                self.assertFalse(any(name == "move_to" for name, _ in world.calls))

    def test_only_nearby_non_deferred_iron_lease_blocks_loading(self):
        for distance, deferred, allowed in ((48, None, False), (49, None, True),
                                             (16, "window", True), (16, "pickup", True)):
            with self.subTest(distance=distance, deferred=deferred):
                world = CopperFurnaceWorld({"raw_copper": 8, "coal": 1}, pos=(0, 64, 0))
                ex, state = world.session()
                book = lease_book_for(state)
                iron = book.register_lease((distance, 64, 0), input_item="raw_iron", count=6, ready_at=0)
                if deferred == "window":
                    book.record_iron_window_timeout(iron)
                elif deferred == "pickup":
                    book.record_iron_pickup_failure(iron, origin=(0, 64, 0))
                self.assertEqual(SmeltCopper().can_start(state), allowed)
                if allowed:
                    drive(SmeltCopper(), ex, state)
                    self.assertEqual(book.get_lease(FURNACE).expected_output, "copper_ingot")
                    self.assertIs(book.get_lease(iron.pos), iron)

    def test_remote_pickup_requires_clear_iron_and_day_health_and_need(self):
        for status, stock in (({"is_day": False, "time_of_day": 13000}, {}), ({"health": 8}, {}),
                              ({}, {"raw_iron": 1}), ({}, {"copper_ingot": 20})):
            with self.subTest(status=status, stock=stock):
                world = CopperFurnaceWorld(stock, pos=(12.5, 71, 8.5))
                world.st.update(status)
                ex, state = world.session()
                copper = ready_copper(world, state)
                self.assertFalse(SmeltCopper().can_start(state))
                with self.assertRaises(Replan):
                    drive(SmeltCopper(), ex, state)
                self.assertEqual(world.calls, [])
                self.assertIs(lease_book_for(state).get_lease(FURNACE), copper)

    def test_rechecks_remote_pickup_iron_priority_before_moving(self):
        world = CopperFurnaceWorld({}, pos=(12.5, 71, 8.5))
        ex, state = world.session()
        ready_copper(world, state)
        self.assertTrue(SmeltCopper().can_start(state))

        def find_stand(*args, **kwargs):
            world.items["raw_iron"] = 1
            return (0, 64, 1)

        with patch("mcagent.skills.copper_smelt._find_adjacent_stand", side_effect=find_stand):
            with self.assertRaises(Replan):
                drive(SmeltCopper(), ex, state)
        self.assertEqual(world.calls, [])
        self.assertEqual(world.ops, [])

    def test_stationary_pickup_releases_lease_even_with_pending_iron(self):
        world = CopperFurnaceWorld({"raw_iron": 6})
        world.st.update(health=8, time_of_day=13000, is_day=False)
        ex, state = world.session()
        book = lease_book_for(state)
        book.register_lease((9, 64, 2), input_item="raw_iron", count=6)
        ready_copper(world, state)
        self.assertTrue(SmeltCopper().can_start(state))
        drive(SmeltCopper(), ex, state)
        self.assertEqual(world.ops, [("take", "copper_ingot", FURNACE)])
        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertIsNone(book.get_lease(FURNACE))
        self.assertFalse(any(name == "move_to" for name, _ in world.calls))

    def test_full_bag_pickup_uses_one_confirmed_slot_without_spending_iron_supplies(self):
        lane_pack = {"cobblestone": 864, "dirt": 157, "diorite": 19, "granite": 22,
                     "raw_copper": 82, "furnace": 1, "coal": 4, "raw_iron": 6, "birch_log": 9}
        world = CopperFurnaceWorld({**lane_pack, "paper": 11 * 64})
        ex, state = world.session()
        self.assertEqual(world.inventory()["empty_slots"], 0)
        ready_copper(world, state)
        drive(SmeltCopper(), ex, state)
        drop, take = world.ops
        self.assertEqual(drop[0], "drop")
        self.assertIn(drop[1], {"cobblestone", "dirt", "diorite", "granite"})
        self.assertEqual(take, ("take", "copper_ingot", FURNACE))
        self.assertEqual(state.count("copper_ingot"), 3)
        self.assertEqual(world.inventory()["empty_slots"], 0)
        for item in ("raw_copper", "furnace", "coal", "raw_iron", "birch_log"):
            self.assertEqual(state.count(item), lane_pack[item])
        self.assertIsNone(lease_book_for(state).get_lease(FURNACE))

    def test_full_bag_without_safe_discard_leaves_output_and_lease(self):
        world = CopperFurnaceWorld({"paper": 36 * 64})
        ex, state = world.session()
        lease = ready_copper(world, state)
        with self.assertRaises(Replan):
            drive(SmeltCopper(), ex, state)
        self.assertEqual(world.ops, [])
        self.assertIs(lease_book_for(state).get_lease(FURNACE), lease)
        self.assertFalse(SmeltCopper().can_start(state))

    def test_rechecks_demand_after_fuel_put(self):
        world = CopperFurnaceWorld({"raw_copper": 64, "copper_ingot": 15, "coal": 1})
        ex, state = world.session()
        flow = SmeltCopper().run(ex, state)
        self.assertEqual(next(flow)["op"], "window_view")
        self.assertEqual(next(flow)["op"], "window_act")
        world.items["copper_ingot"] = 20
        with self.assertRaises(Replan):
            drive(flow, ex)
        self.assertEqual(world.ops, [("put", "coal", FURNACE)])
        self.assertIsNone(lease_book_for(state).get_lease(FURNACE))

    def test_planner_wakes_protected_load_site_on_replacement_stock(self):
        world = CopperFurnaceWorld({"furnace": 1, "raw_copper": 6, "coal": 1},
                                   blocks={(0, 63, 0): "stone", (0, 63, 1): "stone"})
        ex, state = world.session()
        planner = CampaignPlanner(strategy="legacy")
        choice = planner.select(state, [])
        self.assertEqual(choice.skill.name, COPPER_BATCH)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(choice.skill, ex, state)
        planner.record_environment_block(choice.skill, blocked.exception, state)
        world.items["stick"] = 8
        state.set_inventory(world.inventory())
        self.assertNotEqual(planner.select(state, []).skill.name, COPPER_BATCH)
        world.items["cobblestone"] = 8
        state.set_inventory(world.inventory())
        self.assertEqual(planner.select(state, []).skill.name, COPPER_BATCH)

    def test_take_final_iron_then_load_copper_on_remaining_heat(self):
        for ingots, copper_loaded in ((0, True), (20, False)):
            with self.subTest(ingots=ingots):
                world = CopperFurnaceWorld({"raw_iron": 1, "raw_copper": 4, "coal": 1, "copper_ingot": ingots})
                ex, state = world.session()
                self.assertFalse(SmeltCopper().can_start(state))
                drive(SmeltIron(count=1), ex, state)
                expected = [("put", "raw_iron", FURNACE), ("put", "coal", FURNACE), ("take", "iron_ingot", FURNACE)]
                lease = lease_book_for(state).get_lease(FURNACE)
                if copper_loaded:
                    expected.append(("put", "raw_copper", FURNACE))
                    self.assertEqual((lease.consumer, lease.count), (COPPER_BATCH, 4))
                else:
                    self.assertIsNone(lease)
                    self.assertEqual(state.count("raw_copper"), 4)
                self.assertEqual(world.ops, expected)
                self.assertEqual((state.count("iron_ingot"), state.count("copper_ingot")), (1, ingots))

    def test_long_iron_trip_hands_same_furnace_to_copper_after_final_pickup(self):
        world = CopperFurnaceWorld({
            "raw_iron": LONG_TRIP_COUNT, "raw_copper": 4, "coal": 2, "stone_pickaxe": 1,
        })
        ex, state = world.session()
        with patch.object(SmeltIron, "prospecting_cooling", return_value=False):
            steps = drive(SmeltIron(count=LONG_TRIP_COUNT), ex, state)
        self.assertTrue(any(step["op"] == "smelt_lease_started" for step in steps))
        self.assertEqual(world.ops, [("put", "raw_iron", FURNACE), ("put", "coal", FURNACE),
                                     ("take", "iron_ingot", FURNACE), ("put", "raw_copper", FURNACE)])
        self.assertEqual(state.count("iron_ingot"), LONG_TRIP_COUNT)
        lease = lease_book_for(state).get_lease(FURNACE)
        self.assertIsNotNone(lease)
        self.assertEqual((lease.consumer, lease.count), (COPPER_BATCH, 4))
        self.assertFalse(any(name == "move_to" for name, _ in world.calls))

    def test_new_iron_preempts_unfinished_copper_batch_without_more_fuel(self):
        world = CopperFurnaceWorld({"raw_copper": 4, "coal": 1, "furnace": 1})
        ex, state = world.session()
        drive(SmeltCopper(), ex, state)
        world.sections["fuel"].clear()
        world.info.update(burning=True, fuel_left=0.75)
        world.sections["input"][0]["count"] = 3
        world.sections["output"] = [{"name": "copper_ingot", "count": 1}]
        world.items["raw_iron"] = 1
        state.set_inventory(world.inventory())
        drive(SmeltIron(count=1), ex, state)
        self.assertEqual(world.ops[-4:], [("take", "raw_copper", FURNACE), ("take", "copper_ingot", FURNACE),
                                         ("put", "raw_iron", FURNACE), ("take", "iron_ingot", FURNACE)])
        self.assertIsNone(lease_book_for(state).get_lease(FURNACE))
        self.assertEqual(state.count("iron_ingot"), 1)
