"""Offline regressions for bounded fixture placement and dispatch backoff."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import rec
from mcagent.skills.camp_base import ManageCampChest, stash_in_diamond_shaft
from mcagent.skills.camp_plan import INTERACT_EYE_REACH
from mcagent.skills.camp_field import _field_sites, pressure_chests
from mcagent.skills.iron_gear import CraftCopperGear
from mcagent.skills.sightline import can_reach_block
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.workstations import TempStationUnavailable, temp_station
from mcagent.skills.world_memo import memo_for
import test_camp_base
from test_copper_age_gear import GearWorld


class PlacementRetryTests(unittest.TestCase):
    def field(self, blocks):
        items = {**test_camp_base.FieldStashTests.BAG, "chest": 1}
        del items["dirt"]
        world = test_camp_base.FieldStashWorld(blocks=blocks, items=items)
        world.st.update(is_day=True, time_of_day=1000)
        ex, state = world.session()
        return world, ex, state

    def test_steep_ground_uses_one_pad_then_stores(self):
        world, ex, state = self.field({(0, 63, 0): "stone"})
        skill = ManageCampChest(mode="field_stash")
        drive(skill, ex, state)
        puts = [(row["item"], tuple(row["pos"])) for op, row in world.calls if op == "place"]
        self.assertEqual(len(puts), 2)
        pad, chest = puts
        x, y, z = chest[1]
        self.assertEqual(chest[0], "chest")
        self.assertEqual(pad[1], (x, y - 1, z))
        self.assertTrue(world.containers[chest[1]])
        self.assertGreater(world.inventory()["empty_slots"], 2)
        self.assertNotIn("move_to", ex.acts)

    def test_safe_single_recess_is_used_without_digging_a_wall_outlet(self):
        target = (1, 64, 0)
        blocks = {(x, 63, z): "stone" for x in range(-1, 2) for z in range(-1, 2)}
        blocks.update({(x, y, z): "bedrock" for x in range(-1, 2) for z in range(-1, 2)
                       for y in (64, 66) if x or z})
        blocks[target] = "dirt"
        world, ex, state = self.field(blocks)
        drive(ManageCampChest(mode="field_stash"), ex, state)
        self.assertEqual([row["pos"] for op, row in world.calls if op == "dig"], [list(target)])
        self.assertTrue(world.containers[target])

    def test_field_stash_uses_a_dry_approach_when_the_only_lane_must_stay_open(self):
        blocks = {(x, 63, 0): "stone" for x in range(8)}
        blocks.update({(x, y, z): "water" for x in range(-4, 9) for z in (-1, 1)
                       for y in range(62, 67)})
        blocks.update({(-1, y, 0): "water" for y in range(62, 67)})
        world, ex, state = self.field(blocks)
        drive(ManageCampChest(mode="field_stash"), ex, state)
        (cell,) = world.containers
        self.assertIn(cell[0], range(5, 9))
        self.assertEqual(ex.acts[0], "move_to")
        self.assertTrue(world.containers[cell])
        self.assertTrue(all((x, 64, 0) not in world.blocks for x in range(5)))

    def test_field_chest_rejects_center_ray_behind_table_in_narrow_tunnel(self):
        target, table = (0, 64, 2), (0, 64, 1)
        tunnel = {(x, y, z): "bedrock" for x in (-1, 0, 1) for y in range(63, 67)
                  for z in range(-2, 4) if x or y in (63, 66) or z in (-2, 3)}
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                blocks = {**tunnel, table: "crafting_table"} if blocked else tunnel
                world, ex, state = self.field(blocks)
                self.assertTrue(can_reach_block(ex, state.st, target, reach=INTERACT_EYE_REACH))
                sites = list(_field_sites(ex, state, state.st, "chest", world.st["pos"], set(), only=target))
                self.assertEqual(sites, [] if blocked else [(target, None)])

    def test_field_stash_puts_new_table_beyond_the_chest_site(self):
        near, far = (0, 64, 1), (0, 64, 2)
        # A dry rear exit stays open; the front has two possible fixture sites.
        tunnel = {(x, y, z): "bedrock" for x in (-1, 0, 1) for y in range(63, 67)
                  for z in range(-2, 4) if x or y in (63, 66) or z in (-2, 3)}
        world, ex, state = self.field(tunnel)
        del world.items["chest"]
        state.set_inventory(world.inventory())

        drive(ManageCampChest(mode="field_stash"), ex, state)

        self.assertEqual(world.blocks[far], "crafting_table")
        self.assertTrue(world.containers[near])
        self.assertNotIn((0, 64, -1), world.blocks)

    def test_shaft_stash_respects_the_route_and_preserves_the_openable_chest_site(self):
        near, far = (0, 64, 1), (0, 64, 2)
        tunnel = {(x, y, z): "bedrock" for x in (-1, 0, 1) for y in range(63, 67)
                  for z in range(-2, 4) if x or y in (63, 66) or z in (-2, 3)}
        for protected in ({far}, set()):
            with self.subTest(protected=protected):
                world, ex, state = self.field(tunnel)
                del world.items["chest"]
                state.set_inventory(world.inventory())

                drive(stash_in_diamond_shaft(ex, state, protected=protected, shaft=(0, 64, 0)), ex)

                if protected:
                    self.assertEqual(ex.acts, [])
                else:
                    self.assertEqual(world.blocks[far], "crafting_table")
                    self.assertTrue(world.containers[near])
                    self.assertNotIn("move_to", ex.acts)

    def test_field_stash_leaves_the_only_chest_site_unused_when_a_table_is_needed(self):
        side = (1, 64, 1)
        blocks = {(x, y, z): "bedrock" for x in (-1, 0, 1) for y in range(63, 67)
                  for z in (-1, 0, 1) if y in (63, 66) or (x, z) not in ((0, 0), (1, 1))}
        # Open the ray from the stance to the alcove without adding a walkable exit.
        del blocks[(0, 65, 1)], blocks[(1, 65, 0)]
        for full_bag in (False, True):
            with self.subTest(full_bag=full_bag):
                world, ex, state = self.field(blocks)
                del world.items["chest"]
                if full_bag:
                    world.items["crafting_table"] = 1
                state.set_inventory(world.inventory())
                state.set_sealed_shelter({"kind": "mine", "dim": "overworld", "scope": state.world_scope(),
                                          "mine_cells": ((0, 64, 0),)})
                self.assertEqual(world.inventory()["empty_slots"], 0 if full_bag else 1)
                self.assertEqual(list(_field_sites(ex, state, state.st, "chest", world.st["pos"], set(), only=side)),
                                 [(side, None)])

                with self.assertRaises(EnvBlocked) as failed:
                    drive(ManageCampChest(mode="field_stash"), ex, state)

                self.assertEqual(failed.exception.missing_predicate, "field_stash_spot")
                self.assertEqual(failed.exception.retry_after_s, 120.0)
                self.assertEqual(ex.acts, [])
                self.assertFalse(ManageCampChest(mode="field_stash").can_start(state))

    def test_missing_table_wood_falls_back_without_placing_or_crafting(self):
        blocks = {(x, 63, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
        world, ex, state = self.field(blocks)
        del world.items["chest"], world.items["oak_log"]
        world.items["oak_planks"] = 8
        state.set_inventory(world.inventory())
        planner = RulePlanner(ledger=())
        skill = planner._choose_inventory_storage(state).skill
        with self.assertRaisesRegex(EnvBlocked, "木板不足 12") as failed:
            drive(skill, ex, state)
        planner.record_environment_block(skill, failed.exception, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(planner._choose_inventory_storage(state).skill.name, "drop_junk")

    def test_no_site_dispatches_drop_and_only_retries_after_120_seconds(self):
        world, ex, state = self.field({(0, 63, 0): "stone",
                                      **{(x, y, z): "bedrock" for x in (-1, 0, 1) for z in (-1, 0, 1)
                                         if x or z for y in (63, 64, 65, 66)}})
        state.set_sealed_shelter({"kind": "mine", "dim": "overworld", "scope": state.world_scope(),
                                  "mine_cells": ((0, 64, 0),)})
        now = [100.0]
        planner = RulePlanner(ledger=(), clock=lambda: now[0])
        with patch.object(voxel_cache_for(state), "_clock", lambda: now[0]):
            skill = planner._choose_inventory_storage(state).skill
            with self.assertRaises(EnvBlocked) as failed:
                drive(skill, ex, state)
            planner.record_environment_block(skill, failed.exception, state)
            self.assertEqual(ex.acts, [])
            now[0] += 119
            planner.refresh_environment_blocks(state)
            self.assertEqual(planner._choose_inventory_storage(state).skill.name, "drop_junk")
            now[0] += 1
            planner.refresh_environment_blocks(state)
            self.assertEqual(planner._choose_inventory_storage(state).skill.args["mode"], "field_stash")

    def test_registered_box_without_opening_stand_is_skipped(self):
        box = (9, 64, 0)
        world, ex, state = self.field({(0, 63, 0): "stone", box: "chest"})
        memo = memo_for(state)
        memo.record_field_chest(box)
        self.assertEqual(pressure_chests(state, state.st), [(None, box)])
        with self.assertRaisesRegex(EnvBlocked, "没有可达开箱站位"):
            drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertEqual(pressure_chests(state, state.st), [])
        self.assertIn(box, memo.stations("chest"))
        self.assertEqual(ex.acts, [])

    def test_copper_table_uses_far_site_and_reclaims_it(self):
        world = GearWorld({"copper_ingot": 4, "crafting_table": 1}, field=True)
        # A two-high dry corridor. Nearby air is the only passage; bedrock can't be carved.
        world.blocks = {(x, 63, 0): "stone" for x in range(8)}
        world.blocks.update({(x, 66, 0): "bedrock" for x in range(-1, 7)})
        world.blocks.update({(x, y, z): "bedrock" for z in (-1, 1) for y in range(63, 67)
                             for x in range(-1, 7)})
        world.blocks.update({(-1, y, 0): "bedrock" for y in (64, 65)})
        ex, state = world.session()
        far = (7, 64, 0)

        def work(pos):
            self.assertEqual(pos, far)
            receipt = ex.craft("copper_boots")
            yield rec("craft", receipt)

        drive(temp_station(ex, state, state.st, work=work, available=lambda cell: cell == far,
                           extend=True), ex)
        self.assertIn("move_to", ex.acts)
        self.assertEqual(state.count("copper_boots"), 1)
        self.assertEqual(state.count("crafting_table"), 1)
        self.assertNotIn(far, world.blocks)

    def test_copper_geometry_miss_cools_only_that_recipe_for_120_seconds(self):
        world = GearWorld({"copper_ingot": 5, "crafting_table": 1}, field=True)
        world.blocks = {(x, y, z): "bedrock" for x in range(-5, 6) for z in range(-5, 6)
                        for y in range(61, 70) if (x, y, z) not in ((0, 64, 0), (0, 65, 0))}
        ex, state = world.session()
        skill = CraftCopperGear(item="copper_helmet")
        with patch.dict("mcagent.skills.base._COOLDOWN", clear=True), patch("mcagent.skills.base.time.time") as clock:
            clock.return_value = 100
            with self.assertRaises(TempStationUnavailable):
                drive(skill, ex, state)
            clock.return_value = 219
            self.assertEqual(RulePlanner(ledger=())._choose_copper_work(state, state.st).skill.args["item"],
                             "copper_boots")
            self.assertTrue(skill.is_cooling(state))
            self.assertFalse(CraftCopperGear(item="copper_boots").is_cooling(state))
            clock.return_value = 220
            self.assertFalse(skill.is_cooling(state))
            self.assertEqual(RulePlanner(ledger=())._choose_copper_work(state, state.st).skill.args["item"],
                             "copper_helmet")
        self.assertEqual(ex.acts, [])

    def test_iron_tier_pick_does_not_dispatch_or_place_for_copper(self):
        for pick in ("iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"):
            with self.subTest(pick=pick):
                world = GearWorld({pick: 1, "copper_ingot": 8, "crafting_table": 1}, field=True)
                ex, state = world.session()
                self.assertIsNone(RulePlanner(ledger=())._choose_copper_work(state, state.st))
                with self.assertRaises(Replan):
                    drive(CraftCopperGear(item="copper_chestplate"), ex, state)
                self.assertEqual(ex.acts, [])
