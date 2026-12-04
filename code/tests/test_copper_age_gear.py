"""Offline copper gear dispatch, worksite safety and actual equipment postconditions."""
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron_gear import CraftCopperGear, _copper_recipe_ready, copper_gear_candidates, copper_ingot_demand
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.recipes import RECIPES, CraftWindowFault, craft_once, craft_recipe
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for


GEAR = {
    "copper_pickaxe": (3, 2, "hand"), "copper_axe": (3, 2, "hand"),
    "copper_chestplate": (8, 0, "torso"), "copper_helmet": (5, 0, "head"),
    "copper_leggings": (7, 0, "legs"), "copper_boots": (4, 0, "feet"),
}
_TABLE = (-2, 64, 0)


class GearWorld(GridWorld):
    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, items, *, filler=0, field=False):
        blocks = {(0, 63, 0): "stone", (1, 63, 0): "stone"}
        if not field:
            blocks[_TABLE] = "crafting_table"
        super().__init__(blocks=blocks, items={**items, **{f"filler_{i}": 1 for i in range(filler)}})
        self.armor = dict.fromkeys(("head", "chest", "legs", "feet"))
        self.held = None
        self.offhand = None
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000)
        self.report_slots = True
        self.unknown_stack_slots = set()
        self.custom_stacks = set()
        self.fragmented_stacks = {}
        self.zero_output = False
        self.debit = True
        self.delayed_reads = None
        self.pending = None
        self.fault = None
        self.after_place = None
        self.confirm_equip = True
        self.confirm_drop = True

    def session(self):
        ex, state = super().session()
        if self.blocks.get(_TABLE) == "crafting_table":
            memo_for(state).record_station("crafting_table", _TABLE)
        return ex, state

    def inventory(self, timeout=10):
        if self.pending is not None:
            if self.delayed_reads == 0:
                self.items[self.pending] = 1
                self.pending = None
            else:
                self.delayed_reads -= 1
        stacks = []
        for item, qty in self.items.items():
            sizes = self.fragmented_stacks.get(item, (min(64, qty - offset) for offset in range(0, qty, 64)))
            for size in sizes:
                stack = {"name": item, "count": size, "slot": len(stacks)}
                if item in self.unknown_stack_slots:
                    del stack["slot"]
                if item in self.custom_stacks:
                    stack["custom_name"] = "keepsake"
                stacks.append(stack)
        inv = {"items": stacks, "armor": self.armor.copy(), "held": self.held, "offhand": self.offhand}
        if self.report_slots:
            inv["empty_slots"] = 36 - len(stacks)
        return inv

    def find_blocks(self, types=None, radius=16, limit=20):
        return {"blocks": [{"pos": list(pos), "name": name} for pos, name in self.blocks.items()
                           if name in (types or ()) and math.dist(pos, self.st["pos"]) <= radius][:limit]}

    def place(self, item, pos=None, *, stop_on=None):
        result = super().place(item, pos, stop_on=stop_on)
        if self.after_place is not None:
            self.after_place()
        return result

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        if item == self.fault:
            raise ApiError("window_timeout", "槽位更新未确认")
        if item in ("stick", "crafting_table"):
            costs, output = ({"oak_planks": 2}, 4) if item == "stick" else ({"oak_planks": 4}, 1)
        elif item == "oak_planks":
            source = "oak_log" if self.items.get("oak_log") else "stripped_oak_log"
            costs, output = {source: 1}, 4
        else:
            assert "crafting_table" in self.blocks.values()
            assert self.inventory()["empty_slots"] > 0
            ingots, sticks, _ = GEAR[item]
            costs, output = {"copper_ingot": ingots}, 1
            if sticks:
                costs["stick"] = sticks
        for material, qty in costs.items():
            assert self.items.get(material, 0) >= qty * count
            if self.debit:
                self.items[material] -= qty * count
        if item in GEAR and self.zero_output:
            if self.delayed_reads is not None:
                self.pending = item
            return {"crafted": item, "gained": 0}
        self.items[item] = self.items.get(item, 0) + output * count
        return {"crafted": item, "gained": output * count}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        if self.confirm_equip:
            if slot == "hand":
                self.held = {"name": item, "count": 1}
            else:
                key = "chest" if slot == "torso" else slot
                assert self.armor[key] is None, f"overwrote {slot}"
                self.items[item] -= 1
                self.armor[key] = {"name": item, "count": 1}
        return result

    def drop(self, item, count=1, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        assert self.items[item] >= count
        if self.confirm_drop:
            self.items[item] -= count
        return {"inventory": {item: self.items[item]}}

    def hostile_at(self, dist):
        self.st["nearest_hostile"] = {"name": "creeper", "dist": dist}


class CopperAgeGearTests(unittest.TestCase):
    def setUp(self):
        planner = RulePlanner()
        self.decide = lambda state: planner._choose_copper_work(state, state.snapshot())

    def test_pickaxe_without_table_requires_spare_same_species_planks(self):
        for sticks, wood, ready in (
            (2, {}, False),
            (2, {"oak_planks": 2, "birch_planks": 2}, False),
            (2, {"oak_log": 1}, True),
            (0, {"oak_log": 1}, False),
            (0, {"oak_planks": 5}, False),
            (0, {"oak_planks": 6}, True),
        ):
            with self.subTest(sticks=sticks, wood=wood):
                _, state = GearWorld({"copper_ingot": 3, "stick": sticks, **wood}, field=True).session()
                self.assertEqual(_copper_recipe_ready("copper_pickaxe", state, state.snapshot()), ready)
                self.assertEqual(self.decide(state) is not None, ready)

    def test_chestplate_without_table_or_wood_yields_to_other_copper_work(self):
        world = GearWorld({"copper_ingot": 10, "stick": 1, "copper_boots": 1}, field=True)
        ex, state = world.session()
        choice = self.decide(state)
        self.assertEqual(choice.skill.args["item"], "copper_boots")
        drive(choice.skill, ex, state)
        self.assertIsNone(self.decide(state))
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(state.count("copper_ingot"), 10)

    def test_missing_station_supplies_defers_redispatch_until_wood_arrives(self):
        # Dispatch trusts the recorded table; execution must handle it being gone.
        world = GearWorld({"copper_ingot": 10, "stick": 1})
        ex, state = world.session()
        planner = RulePlanner()
        choice = planner._choose_copper_work(state, state.snapshot())
        self.assertEqual(choice.skill.args["item"], "copper_chestplate")
        del world.blocks[_TABLE]
        with self.assertRaises(EnvBlocked) as failed:
            drive(choice.skill, ex, state)
        self.assertIsInstance(failed.exception.__cause__, TempStationUnavailable)
        self.assertTrue(failed.exception.__cause__.missing_supplies)
        planner.record_environment_block(choice.skill, failed.exception, state)
        self.assertIsNone(planner._choose_copper_work(state, state.snapshot()))
        self.assertEqual(ex.acts, [])

        world.items["cobblestone"] = 9
        state.set_inventory(world.inventory())
        planner.refresh_environment_blocks(state)
        self.assertIsNotNone(planner.environment_block(choice.skill.cooldown_key(state)))
        self.assertIsNone(planner._choose_copper_work(state, state.snapshot()))

        world.items["stripped_oak_log"] = 1
        state.set_inventory(world.inventory())
        planner.refresh_environment_blocks(state)
        retry = planner._choose_copper_work(state, state.snapshot())
        self.assertEqual(retry.skill.args["item"], "copper_chestplate")
        drive(retry.skill, ex, state)
        self.assertEqual(world.armor["chest"]["name"], "copper_chestplate")
        self.assertEqual(state.count("crafting_table"), 1)

    def test_station_site_failure_defers_only_the_attempted_recipe(self):
        world = GearWorld({"copper_ingot": 4, "stick": 2, "crafting_table": 1}, field=True)
        ex, state = world.session()
        with patch.dict("mcagent.skills.base._COOLDOWN", clear=True):
            choice = self.decide(state)
            self.assertEqual(choice.skill.args["item"], "copper_pickaxe")
            with patch("mcagent.skills.iron_gear.temp_station", side_effect=TempStationUnavailable("无放台位")):
                with self.assertRaises(TempStationUnavailable):
                    drive(choice.skill, ex, state)
            self.assertEqual(self.decide(state).skill.args["item"], "copper_boots")

    def force_window_backoff(self, world, ex, state, item):
        world.fault = item
        with patch("mcagent.skills.recipes.time.sleep"), self.assertRaises(CraftWindowFault):
            craft_once(ex, state, item, 0, {})
        world.fault = None
        world.calls.clear()
        ex.acts.clear()

    def test_vanilla_recipes_and_equip_slots(self):
        for item, (ingots, sticks, slot) in GEAR.items():
            with self.subTest(item=item):
                costs = {"copper_ingot": ingots}
                if sticks:
                    costs["stick"] = sticks
                self.assertEqual(dict(RECIPES[item].ingredients), costs)
                self.assertEqual(RECIPES[item].output, 1)
                self.assertTrue(RECIPES[item].requires_table)
                world = GearWorld({"copper_ingot": ingots, "oak_planks": 2, "iron_ingot": 3})
                ex, state = world.session()
                skill = CraftCopperGear(item=item)
                drive(skill, ex, state)
                equipped = world.held if slot == "hand" else world.armor["chest" if slot == "torso" else slot]
                self.assertEqual(equipped["name"], item)
                self.assertEqual(world.calls[-1], ("equip", {"item": item, "slot": slot}))
                self.assertFalse(skill.verify_done(state, {}))
                self.assertEqual(state.count("iron_ingot"), 3)
                self.assertEqual(state.count("copper_ingot"), 0)
                self.assertEqual(ex.acts, ["craft"] * (2 if sticks else 1) + ["equip"])

    def test_shared_table_backoff_does_not_spend_sticks_but_allows_equip_only(self):
        world = GearWorld({"copper_ingot": 20, "oak_planks": 3, "copper_helmet": 1,
                           "cobblestone": 64, "granite": 1}, filler=31)
        ex, state = world.session()
        self.force_window_backoff(world, ex, state, "stone_pickaxe")
        gear = CraftCopperGear(item="copper_pickaxe")
        self.assertFalse(gear.can_start(state))
        with self.assertRaisesRegex(Replan, "3×3"):
            drive(gear, ex, state)
        choice = self.decide(state)
        self.assertEqual(choice.skill.args["item"], "copper_helmet")
        drive(choice.skill, ex, state)
        self.assertIsNone(self.decide(state))
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(state.count("oak_planks"), 3)

    def test_local_table_timeout_skips_only_faulted_table(self):
        world = GearWorld({"copper_ingot": 8})
        world.fault = "copper_chestplate"
        ex, state = world.session()
        with patch("mcagent.skills.recipes.time.sleep"), self.assertRaises(CraftWindowFault):
            drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        world.fault = None
        with self.assertRaises(Replan):
            drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        world.blocks[(2, 64, 0)] = "crafting_table"
        memo_for(state).record_station("crafting_table", (2, 64, 0))
        world.st["pos"] = [4.5, 64, 0.5]  # Leave the failed setup stance while the old table is cooling.
        state.set_status(world.status())
        drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft", "equip"])

    def test_inventory_window_backoff_skips_only_tools_that_need_sticks(self):
        world = GearWorld({"copper_ingot": 20, "oak_planks": 4})
        ex, state = world.session()
        self.force_window_backoff(world, ex, state, "stick")
        for item in ("copper_pickaxe", "copper_axe"):
            gear = CraftCopperGear(item=item)
            self.assertFalse(gear.can_start(state))
            with self.assertRaisesRegex(Replan, "2×2"):
                drive(gear, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(self.decide(state).skill.args["item"], "copper_chestplate")
        world.items["stick"] = 2
        state.set_inventory(world.inventory())
        self.assertEqual(self.decide(state).skill.args["item"], "copper_pickaxe")

    def test_daytime_existing_table_can_finish_at_eight_metres(self):
        for dist, day, allowed in ((8, True, True), (7.9, True, False), (11, False, False)):
            with self.subTest(dist=dist, day=day):
                world = GearWorld({"copper_ingot": 3, "oak_planks": 2})
                ex, state = world.session()
                skill = CraftCopperGear(item="copper_pickaxe")
                self.assertFalse(skill.step(ex, state))  # Sticks, before using the existing table.
                world.hostile_at(dist)
                world.st.update(is_day=day, time_of_day=1000 if day else 15000)
                if allowed:
                    drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["craft", "craft", "equip"])
                else:
                    with self.assertRaises(Replan):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(world.blocks[_TABLE], "crafting_table")

    def test_daytime_field_table_rechecks_hostile_distance_before_placement(self):
        for items in ({"copper_ingot": 3, "oak_planks": 2, "crafting_table": 1},
                      {"copper_ingot": 3, "oak_planks": 4, "stick": 2}):
            for dist in (7.9, 8.0):
                with self.subTest(items=items, dist=dist):
                    world = GearWorld(items, field=True)
                    ex, state = world.session()
                    skill = CraftCopperGear(item="copper_pickaxe")
                    self.assertFalse(skill.step(ex, state))  # Stick crafting or portable table crafting.
                    world.hostile_at(dist)
                    if dist < 8:
                        with self.assertRaises(Replan):
                            drive(skill, ex, state)
                        self.assertEqual(ex.acts, ["craft"])
                        self.assertEqual(state.count("copper_ingot"), 3)
                    else:
                        drive(skill, ex, state)
                        self.assertEqual(ex.acts, ["craft", "place", "craft", "dig", "equip"])
                        self.assertEqual(world.held["name"], "copper_pickaxe")
                    self.assertEqual(state.count("crafting_table"), 1)
                    self.assertNotIn("crafting_table", world.blocks.values())

    def test_safe_camp_and_known_mine_allow_placement_at_eight_metres(self):
        for worksite in ("camp", "mine"):
            with self.subTest(worksite=worksite):
                world = GearWorld({"copper_ingot": 4, "crafting_table": 1}, field=True)
                world.hostile_at(8)
                ex, state = world.session()
                if worksite == "camp":
                    memo_for(state).set_camp(state.pos)
                else:
                    record_mine_trail(state, [(-4.5, 70, 0.5), state.pos], scope=state.world_scope())
                skill = CraftCopperGear(item="copper_boots")
                self.assertTrue(skill.can_start(state))
                drive(skill, ex, state)
                self.assertEqual(ex.acts, ["place", "craft", "dig", "equip"])
                self.assertEqual(world.armor["feet"]["name"], "copper_boots")
                self.assertEqual(state.count("crafting_table"), 1)

    def test_daytime_hostile_closes_after_placement_but_gear_can_finish(self):
        world = GearWorld({"copper_ingot": 3, "stick": 2, "crafting_table": 1}, field=True)
        world.after_place = lambda: world.hostile_at(8)
        ex, state = world.session()
        drive(CraftCopperGear(item="copper_pickaxe"), ex, state)
        self.assertEqual(ex.acts, ["place", "craft", "dig", "equip"])
        self.assertEqual(world.held["name"], "copper_pickaxe")
        self.assertEqual(state.count("crafting_table"), 1)

    def test_aborted_setup_reclaims_own_table_when_safe_else_reuses_it(self):
        for dist in (11.2, 7.9):
            with self.subTest(dist=dist):
                world = GearWorld({"copper_ingot": 8, "crafting_table": 1}, field=True)
                ex, state = world.session()

                def lose_material():
                    world.items["copper_ingot"] = 0
                    world.hostile_at(dist)

                world.after_place = lose_material
                with self.assertRaises(Replan):
                    drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                safe = dist >= 8
                self.assertEqual(ex.acts, ["place", "dig"] if safe else ["place"])
                self.assertEqual(world.items["crafting_table"], int(safe))
                if not safe:
                    world.items["copper_ingot"] = 8
                    world.hostile_at(12)
                    drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                    self.assertEqual(ex.acts, ["place", "craft", "equip"])
                    self.assertIn("crafting_table", world.blocks.values())
        world = GearWorld({"copper_ingot": 3, "oak_planks": 2})
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_pickaxe")
        self.assertFalse(skill.step(ex, state))
        world.items["copper_ingot"] = 0
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(world.blocks[_TABLE], "crafting_table")

    def test_reclaim_rechecks_safety_after_confirmed_craft(self):
        world = GearWorld({"copper_ingot": 8, "crafting_table": 1, "stone_axe": 1}, field=True)
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_chestplate")
        self.assertFalse(skill.step(ex, state))  # Place.
        self.assertFalse(skill.step(ex, state))  # Craft, before digging.
        world.hostile_at(7.9)
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["place", "craft"])
        self.assertEqual(state.count("copper_chestplate"), 1)
        self.assertIn("crafting_table", world.blocks.values())

    def test_full_bag_dispatch_drops_one_smallest_eligible_stack_then_crafts_and_equips(self):
        world = GearWorld({"copper_ingot": 8, "stone_pickaxe": 1, "cobblestone": 64, "diorite": 2,
                           "granite": 3, "andesite": 3, "tuff": 1, "dirt": 4, "stick": 1,
                           "oak_planks": 1, "bread": 1}, filler=25)
        world.held = {"name": "tuff", "count": 1}
        world.offhand = {"name": "diorite", "count": 1}
        ex, state = world.session()
        choice = self.decide(state)
        self.assertEqual(choice.skill.args["item"], "copper_chestplate")
        drive(choice.skill, ex, state)
        self.assertEqual(world.calls, [("drop", {"item": "andesite", "count": 3}),
                                       ("craft", {"item": "copper_chestplate", "count": 1}),
                                       ("equip", {"item": "copper_chestplate", "slot": "torso"})])
        self.assertEqual(world.armor["chest"]["name"], "copper_chestplate")
        self.assertEqual(state.count("cobblestone"), 64)
        self.assertEqual(state.count("tuff"), 1)
        self.assertEqual(state.count("stick"), 1)

    def test_full_bag_with_intact_building_reserves_drops_smaller_leaf_stack(self):
        world = GearWorld({"copper_ingot": 64, "stone_pickaxe": 1, "cobblestone": 128, "dirt": 68,
                           "birch_leaves": 2, "oak_leaves": 4}, filler=28)
        ex, state = world.session()
        drive(self.decide(state).skill, ex, state)
        self.assertEqual(ex.acts, ["drop", "craft", "equip"])
        self.assertEqual(world.calls[0], ("drop", {"item": "birch_leaves", "count": 2}))
        self.assertEqual(state.count("copper_ingot"), 56)
        self.assertEqual(state.count("cobblestone"), 128)
        self.assertEqual(state.count("dirt"), 68)

    def test_full_bag_drops_one_whole_dirt_or_cobblestone_stack_above_declutter_quota(self):
        for item, keep in (("dirt", 64), ("cobblestone", 128)):
            with self.subTest(item=item):
                world = GearWorld({"copper_ingot": 8, item: keep + 64}, filler=34 - keep // 64)
                ex, state = world.session()
                self.assertEqual(world.inventory()["empty_slots"], 0)
                drive(self.decide(state).skill, ex, state)
                self.assertEqual(ex.acts, ["drop", "craft", "equip"])
                self.assertEqual(world.calls[0], ("drop", {"item": item, "count": 64}))
                self.assertEqual(state.count(item), keep)

    def test_full_bag_does_not_spend_declutter_quota_for_a_partial_excess_stack(self):
        for item, keep in (("dirt", 64), ("cobblestone", 128)):
            with self.subTest(item=item):
                world = GearWorld({"copper_ingot": 8, item: keep + 1}, filler=34 - keep // 64)
                ex, state = world.session()
                self.assertEqual(world.inventory()["empty_slots"], 0)
                self.assertIsNone(self.decide(state))
                with self.assertRaisesRegex(Replan, "空位"):
                    drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                self.assertEqual(ex.acts, [])

    def test_full_bag_does_not_discard_reserved_stack(self):
        world = GearWorld({"copper_ingot": 8, "birch_leaves": 2, "oak_leaves": 4}, filler=33)
        ex, state = world.session()
        reservations = ReservationBook()
        self.assertTrue(reservations.reserve(state, "fixture", "birch_leaves", 1))
        bind_reservation_book(state, reservations)
        drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        self.assertEqual(world.calls[0], ("drop", {"item": "oak_leaves", "count": 4}))
        self.assertEqual(state.count("birch_leaves"), 2)

    def test_full_bag_does_not_drop_ambiguous_name_even_above_reserved_and_keep_counts(self):
        world = GearWorld({"copper_ingot": 8, "dirt": 192}, filler=32)
        ex, state = world.session()
        reservations = ReservationBook()
        self.assertTrue(reservations.reserve(state, "fixture", "dirt", 1))
        bind_reservation_book(state, reservations)
        with self.assertRaisesRegex(Replan, "空位"):
            drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("dirt"), 192)

    def test_full_bag_uses_carried_table_slot_without_discarding(self):
        for supplies in ({}, {"birch_leaves": 2}):
            with self.subTest(supplies=supplies):
                world = GearWorld({"copper_ingot": 8, "stone_pickaxe": 1, "crafting_table": 1, **supplies},
                                  filler=33 - len(supplies), field=True)
                ex, state = world.session()
                skill = CraftCopperGear(item="copper_chestplate")
                self.assertTrue(skill.can_start(state))
                drive(skill, ex, state)
                self.assertEqual(ex.acts, ["place", "craft", "dig", "equip"])
                self.assertEqual(world.armor["chest"]["name"], "copper_chestplate")
                self.assertEqual(state.count("crafting_table"), 1)

    def test_full_bag_can_confirm_slot_before_crafting_a_workstation(self):
        world = GearWorld({"copper_ingot": 8, "oak_planks": 5, "birch_leaves": 2}, filler=33, field=True)
        ex, state = world.session()
        drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        self.assertEqual(ex.acts, ["drop", "craft", "place", "craft", "dig", "equip"])
        self.assertEqual(world.calls[1], ("craft", {"item": "crafting_table", "count": 1}))
        self.assertEqual(world.items["oak_planks"], 1)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_full_bag_does_not_drop_for_a_workstation_in_inventory_window_backoff(self):
        world = GearWorld({"copper_ingot": 8, "oak_planks": 4, "birch_leaves": 2}, filler=33, field=True)
        ex, state = world.session()
        self.force_window_backoff(world, ex, state, "stick")
        with self.assertRaisesRegex(Replan, "2×2"):
            drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("birch_leaves"), 2)

    def test_full_bag_without_verified_disposable_stack_never_drops(self):
        for rubble, filler, options in (
            ({"granite": 66}, 30, {"fragmented_stacks": {"granite": (1, 1, 64)}}),
            ({"granite": 2}, 32, {"unknown_stack_slots": {"granite"}}),
            ({"granite": 2}, 32, {"custom_stacks": {"granite"}}),
            ({"granite": 2}, 32, {"report_slots": False}),
            ({"granite": 2}, 32, {"without_reserve": True}),
        ):
            with self.subTest(rubble=rubble, options=options):
                world = GearWorld({"copper_ingot": 20, "stone_pickaxe": 1, "cobblestone": 64, **rubble}, filler=filler)
                if options.get("without_reserve"):
                    world.items["cobblestone"] = 8
                for key, val in options.items():
                    if key != "without_reserve":
                        setattr(world, key, val)
                ex, state = world.session()
                self.assertIsNone(self.decide(state))
                with self.assertRaisesRegex(Replan, "空位"):
                    drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                self.assertEqual(ex.acts, [])

    def test_full_bag_rechecks_recent_threat_before_dropping(self):
        world = GearWorld({"copper_ingot": 8, "cobblestone": 64, "granite": 1}, filler=33)
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_chestplate")
        self.assertTrue(skill.can_start(state))
        world.hostile_at(7.9)
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

    def test_failed_drop_aborts_without_spending_copper_or_dropping_another_stack(self):
        world = GearWorld({"copper_ingot": 8, "cobblestone": 64, "granite": 1, "andesite": 2}, filler=32)
        world.confirm_drop = False
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "空位"):
            drive(CraftCopperGear(item="copper_chestplate"), ex, state)
        self.assertEqual(ex.acts, ["drop"])
        self.assertEqual(state.count("copper_ingot"), 8)

    def test_consumed_stack_is_not_enough_without_a_confirmed_output_slot(self):
        world = GearWorld({"copper_ingot": 8, "dirt": 128}, filler=33)
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_chestplate")
        self.assertFalse(skill.step(ex, state))  # Drop.
        self.assertEqual(world.items["dirt"], 64)
        world.items["newly_picked_up_item"] = 1
        with self.assertRaisesRegex(Replan, "空位"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["drop"])
        self.assertEqual(state.count("copper_ingot"), 8)

    def test_preemption_after_drop_does_not_spend_copper(self):
        world = GearWorld({"copper_ingot": 8, "birch_leaves": 1}, filler=34)
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_chestplate")
        self.assertFalse(skill.step(ex, state))  # Drop.
        ex._preempt_epoch += 1
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["drop"])
        self.assertEqual(state.count("copper_ingot"), 8)

    def test_opening_one_slot_does_not_drop_twice_if_stick_prep_fills_it(self):
        world = GearWorld({"copper_ingot": 12, "oak_planks": 4, "birch_leaves": 1, "oak_leaves": 2}, filler=32)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "空位"):
            drive(CraftCopperGear(item="copper_pickaxe"), ex, state)
        self.assertEqual(ex.acts, ["drop", "craft"])
        self.assertEqual(state.count("oak_leaves"), 2)
        self.assertEqual(state.count("copper_ingot"), 12)

    def test_plank_preparation_cannot_trigger_generic_second_drop(self):
        world = GearWorld({"copper_ingot": 12, "oak_log": 2, "birch_leaves": 1, "oak_leaves": 2}, filler=32)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "空槽"):
            drive(CraftCopperGear(item="copper_pickaxe"), ex, state)
        self.assertEqual(world.calls, [("drop", {"item": "birch_leaves", "count": 1}),
                                       ("craft", {"item": "oak_planks", "count": 1})])
        self.assertEqual(state.count("oak_leaves"), 2)
        self.assertEqual(state.count("copper_ingot"), 12)

    def test_stick_preparation_can_fill_last_slot(self):
        world = GearWorld({"copper_ingot": 12, "oak_planks": 4}, filler=33)
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "空位"):
            drive(CraftCopperGear(item="copper_pickaxe"), ex, state)
        self.assertEqual(world.calls, [("craft", {"item": "stick", "count": 1})])
        self.assertEqual(state.count("copper_ingot"), 12)

    def test_guarded_recipe_rechecks_fresh_space_without_generic_declutter(self):
        for ingots in (8, 16):
            with self.subTest(ingots=ingots):
                world = GearWorld({"copper_ingot": ingots, "oak_leaves": 1}, filler=33)
                ex, state = world.session()
                self.assertEqual(state.inventory["empty_slots"], 1)
                world.items["newly_picked_up_item"] = 1
                with self.assertRaisesRegex(Replan, "空位"):
                    list(craft_recipe(ex, state, "copper_chestplate", table_pos=_TABLE,
                                      guard_nonstackable_output=True))
                self.assertEqual(ex.acts, [])
                self.assertEqual(state.count("copper_ingot"), ingots)

    def test_armor_slot_filled_while_drop_is_in_flight_is_not_overwritten(self):
        world = GearWorld({"copper_ingot": 8, "birch_leaves": 1}, filler=34)
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_chestplate")
        self.assertFalse(skill.step(ex, state))  # Drop.
        world.armor["chest"] = {"name": "iron_chestplate", "count": 1}
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["drop"])
        self.assertEqual(state.count("copper_ingot"), 8)
        self.assertEqual(world.armor["chest"]["name"], "iron_chestplate")

    def test_zero_output_is_never_reissued_and_debit_pauses_further_gear(self):
        for debit in (False, True):
            with self.subTest(debit=debit):
                world = GearWorld({"copper_ingot": 20, "stone_pickaxe": 1})
                world.zero_output = True
                world.debit = debit
                ex, state = world.session()
                expected = "copper_ingot" if debit else "gained=0"
                with patch("mcagent.skills.iron_gear.time.sleep"), self.assertRaisesRegex(Replan, expected):
                    drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(state.count("copper_ingot"), 12 if debit else 20)
                self.assertIsNone(world.armor["chest"])
                if debit:
                    self.assertFalse(CraftCopperGear(item="copper_helmet").can_start(state))

    def test_delayed_product_is_equipped_without_recraft(self):
        # Two reads settle inside craft_once; four reach the guarded receipt handler.
        for delayed_reads in (2, 4):
            with self.subTest(delayed_reads=delayed_reads):
                world = GearWorld({"copper_ingot": 20})
                world.zero_output = True
                world.delayed_reads = delayed_reads
                ex, state = world.session()
                with patch("mcagent.skills.iron_gear.time.sleep"):
                    drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                self.assertEqual(ex.acts, ["craft", "equip"])
                self.assertEqual(world.armor["chest"]["name"], "copper_chestplate")
                self.assertEqual(state.count("copper_ingot"), 12)

    def test_successful_equip_receipt_is_not_proof_of_exact_slot(self):
        world = GearWorld({"copper_helmet": 1})
        world.confirm_equip = False
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_helmet")
        with self.assertRaisesRegex(Replan, "未确认"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["equip"])
        self.assertTrue(skill.verify_done(state, {}))

    def test_unconfirmed_or_conflicting_armor_slot_is_not_used(self):
        for armor in ({"chest": {}}, {"torso": {"name": "air"}, "chest": {"name": "iron_chestplate"}}):
            with self.subTest(armor=armor):
                world = GearWorld({"copper_chestplate": 1})
                world.armor = armor
                ex, state = world.session()
                skill = CraftCopperGear(item="copper_chestplate")
                self.assertFalse(skill.can_start(state))
                with self.assertRaises(Replan):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, [])

    def test_auto_order_and_occupied_slots(self):
        world = GearWorld({"copper_ingot": 25, "stick": 2})
        world.armor["legs"] = {"name": "leather_leggings", "count": 1}
        world.hostile_at(11.9)
        ex, state = world.session()
        self.assertIsNone(self.decide(state))
        world.hostile_at(12)
        state.set_status(world.status())
        order = ("copper_pickaxe", "copper_chestplate", "copper_helmet", "copper_boots")
        self.assertEqual(list(copper_gear_candidates(state, state.snapshot())),
                         [("craft_copper_gear", {"item": item}) for item in order])
        for item in order:
            skill = self.decide(state).skill
            self.assertEqual(skill.args["item"], item)
            drive(skill, ex, state)
        self.assertIsNone(self.decide(state))
        self.assertEqual(world.armor["legs"]["name"], "leather_leggings")
        with self.assertRaises(Replan):
            drive(CraftCopperGear(item="copper_leggings"), ex, state)
        self.assertEqual(state.count("copper_ingot"), 5)

    def test_auto_does_not_equip_carried_copper_pick_over_a_better_pick(self):
        world = GearWorld({"copper_pickaxe": 1, "iron_pickaxe": 1})
        _, state = world.session()
        self.assertEqual(list(copper_gear_candidates(state, state.snapshot())), [])
        self.assertIsNone(self.decide(state))

    def test_auto_leaves_the_main_hand_alone_with_a_carried_copper_pick(self):
        for held in (None, "dirt", "stone_sword"):
            with self.subTest(held=held):
                world = GearWorld({"copper_pickaxe": 1, "dirt": 1, "stone_sword": 1})
                world.held = {"name": held, "count": 1} if held else None
                _, state = world.session()
                self.assertEqual(list(copper_gear_candidates(state, state.snapshot())), [])
                self.assertNotIsInstance(RulePlanner().choose(state).skill, CraftCopperGear)

    def test_auto_equips_carried_copper_armor_without_switching_held_tool(self):
        world = GearWorld({"copper_pickaxe": 1, "copper_chestplate": 1, "stone_sword": 1})
        world.held = {"name": "stone_sword", "count": 1}
        ex, state = world.session()
        skill = RulePlanner().choose(state).skill
        self.assertIsInstance(skill, CraftCopperGear)
        self.assertEqual(skill.args["item"], "copper_chestplate")
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.armor["chest"]["name"], "copper_chestplate")
        self.assertEqual(world.held["name"], "stone_sword")

    def test_explicit_carried_copper_pick_can_still_equip_without_crafting(self):
        world = GearWorld({"copper_pickaxe": 1, "stone_sword": 1}, field=True)
        world.held = {"name": "stone_sword", "count": 1}
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_pickaxe")
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(ex.acts, ["equip"])
        self.assertEqual(world.held["name"], "copper_pickaxe")

    def test_automatic_gear_is_pre_iron_and_cannot_interrupt_a_target(self):
        _, state = GearWorld({"copper_ingot": 20, "stick": 2}).session()
        self.assertEqual(self.decide(state).skill.args["item"], "copper_pickaxe")
        for target in ("smelt_iron", "mine_diamond", "shiny_gear", "prep_diamond_pickaxe",
                       "form_obsidian", "enter_the_nether", "prep_wood, shiny_gear"):
            with self.subTest(target=target):
                self.assertIsNone(RulePlanner(target_goal=target).choose_proactive_survival(state))
        for item in ("iron_pickaxe", "iron_helmet", "diamond_pickaxe"):
            with self.subTest(item=item):
                ex, equipped_state = GearWorld({"copper_ingot": 20, "stick": 2, item: 1}).session()
                self.assertIsNone(self.decide(equipped_state))
                skill = CraftCopperGear(item="copper_chestplate")
                self.assertFalse(skill.can_start(equipped_state))
                with self.assertRaises(Replan):
                    drive(skill, ex, equipped_state)
                self.assertEqual(ex.acts, [])
        world = GearWorld({"copper_ingot": 20, "stick": 2})
        world.armor["feet"] = {"name": "iron_boots", "count": 1}
        _, state = world.session()
        self.assertIsNone(self.decide(state))

    def test_ingot_demand_counts_only_missing_auto_pieces_with_empty_slots(self):
        world = GearWorld({"copper_ingot": 2, "stone_pickaxe": 1})
        _, state = world.session()
        self.assertEqual(copper_ingot_demand(state), 20)
        world.items.update(iron_pickaxe=1, copper_chestplate=1)
        world.armor["feet"] = {"name": "leather_boots", "count": 1}
        state.set_inventory(world.inventory())
        self.assertEqual(copper_ingot_demand(state), 5)
        world.armor["head"] = {"name": "golden_helmet", "count": 1}
        state.set_inventory(world.inventory())
        self.assertEqual(copper_ingot_demand(state), 0)

    def test_submission_rechecks_safety_and_armor_after_setup(self):
        for change in ("hostile", "armor"):
            with self.subTest(change=change):
                world = GearWorld({"copper_ingot": 8})
                ex, state = world.session()

                def recipe_after_change(*args, **kwargs):
                    if change == "hostile":
                        world.hostile_at(7.9)
                    else:
                        world.armor["chest"] = {"name": "iron_chestplate", "count": 1}
                    return craft_recipe(*args, **kwargs)

                with patch("mcagent.skills.iron_gear.craft_recipe", side_effect=recipe_after_change):
                    with self.assertRaises(Replan):
                        drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                self.assertEqual(ex.acts, [])
                self.assertEqual(state.count("copper_ingot"), 8)
