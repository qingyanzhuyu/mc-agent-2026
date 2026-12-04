"""Camp chest placement, field storage, and retrieval regressions."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.camp_access import (
    observe_camp_deposit_access, observe_camp_withdraw_access, withdraw_on_backoff, withdraw_route_allowed,
)
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.camp_field import field_stash_blocker, pressure_chests
from mcagent.skills.sightline import block_center
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_sprint1_camp_base import CampGridWorld


class CampChestTerrainTests(unittest.TestCase):
    def test_setup_waits_in_canopy_then_places_chest_on_ground(self):
        world = CampGridWorld(
            pos=(0.5, 89.0, 0.5),
            blocks={
                (0, 88, 0): "dark_oak_leaves", (1, 88, 0): "dark_oak_log",
                (0, 79, 0): "grass_block", (1, 79, 0): "grass_block",
            },
            items={"chest": 1},
        )
        ex, state = world.session()

        with self.assertRaisesRegex(EnvBlocked, "身处树冠悬空层") as blocked:
            drive(ManageCampChest(mode="setup"), ex, state)
        self.assertEqual(blocked.exception.missing_predicate, "camp_place_spot")
        self.assertEqual(blocked.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, [])
        self.assertIsNone(memo_for(state).get_camp())

        world.st["pos"] = [0.5, 80.0, 0.5]
        drive(ManageCampChest(mode="setup"), ex, state)
        self.assertEqual(world.blocks.get((1, 80, 0)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chest"], [1, 80, 0])

    def test_setup_on_ground_skips_log_and_leaf_support_candidates(self):
        world = CampGridWorld(
            blocks={
                (0, 63, 0): "grass_block", (1, 63, 0): "dark_oak_log",
                (-1, 63, 0): "dark_oak_leaves", (0, 63, 1): "oak_planks",
            },
            items={"chest": 1},
        )
        ex, state = world.session()

        drive(ManageCampChest(mode="setup"), ex, state)

        self.assertEqual(world.blocks.get((0, 64, 1)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chest"], [0, 64, 1])

    def test_setup_rechecks_transient_on_ground_false_over_grass(self):
        world = CampGridWorld(
            pos=(-0.1, 64.0, 0.5),
            blocks={(-1, 63, 0): "grass_block", (-2, 63, 0): "grass_block"},
            items={"chest": 1},
        )
        ex, state = world.session()
        world.st["on_ground"] = False

        def land(_delay):
            world.st["on_ground"] = True

        with patch("mcagent.skills.field.time.sleep", side_effect=land):
            drive(ManageCampChest(mode="setup"), ex, state)

        self.assertEqual(world.blocks.get((-2, 64, 0)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chest"], [-2, 64, 0])

    def test_setup_defers_without_chunk_block_when_landing_stays_unconfirmed_over_grass(self):
        for y in (64.0, 65.0, 66.0):
            with self.subTest(y=y):
                world = CampGridWorld(
                    pos=(0.5, y, 0.5),
                    blocks={(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
                    items={"chest": 1},
                )
                ex, state = world.session()
                world.st["on_ground"] = False

                with patch("mcagent.skills.field.time.sleep", return_value=None):
                    with self.assertRaisesRegex(Replan, "建营地箱前站位尚未稳定落地") as deferred:
                        drive(ManageCampChest(mode="setup"), ex, state)
                self.assertNotIsInstance(deferred.exception, EnvBlocked)
                self.assertEqual(ex.acts, [])
                self.assertIsNone(memo_for(state).get_camp())


class CampWithdrawBackoffTests(unittest.TestCase):
    @staticmethod
    def scene(chest, blocks, *, origin=(0.5, 64.0, 0.5)):
        stock = {"iron_pickaxe": 1}
        world = CampGridWorld(pos=origin, blocks={**blocks, chest: "chest"}, containers={chest: stock})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
        return world, ex, state, ManageCampChest(mode="withdraw")

    @staticmethod
    def set_position(world, state, x):
        world.st["pos"] = [x, 64.0, 0.5]
        state.set_status(world.status())

    def test_surface_rejects_unrouted_deep_chest(self):
        cell, origin = (0, 50, 0), (0.5, 67.0, 0.5)
        _, _, state, skill = self.scene(cell, {(0, 66, 0): "stone"}, origin=origin)
        self.assertFalse(withdraw_route_allowed(state, state.st, "overworld", cell, origin))
        self.assertFalse(skill.can_start(state))

    def test_deep_home_chest_requires_registered_stair_route(self):
        origin, entry = (0.5, 67.0, 0.5), (0, 67, 0)
        door, forward, cell = (8, 60, 0), (1, 0), (10, 60, -1)
        _, _, state, _ = self.scene(cell, {}, origin=origin)
        memo = memo_for(state)
        memo.set_home_room(entry, door, forward)
        self.assertFalse(withdraw_route_allowed(state, state.st, "overworld", cell, origin))

        memo.set_home_room(entry, door, forward, route=[(x, 67 - x, 0) for x in range(8)])
        self.assertTrue(withdraw_route_allowed(state, state.st, "overworld", cell, origin))
        self.assertFalse(withdraw_route_allowed(state, state.st, "overworld", (10, 60, 1), origin))

    def test_no_stand_backs_off_box_even_from_outside_failed_start_area(self):
        world, ex, state, skill = self.scene((8, 68, 0), {(0, 63, 0): "stone", (-13, 63, 0): "stone"})
        with patch("mcagent.skills.camp_access.monotonic", return_value=1000) as clock:
            self.assertTrue(skill.can_start(state))
            with self.assertRaisesRegex(EnvBlocked, "没有可达开箱站位"):
                drive(skill, ex, state)
            self.assertEqual(ex.acts, [])
            self.assertFalse(skill.can_start(state))

            self.set_position(world, state, -12.5)
            clock.return_value = 1119
            self.assertFalse(skill.can_start(state))
            clock.return_value = 1120
            self.assertTrue(skill.can_start(state))

    @staticmethod
    def cooled_approach(*_args, **_kwargs):
        yield from ()
        return {"ok": False, "reason": "unreachable_recent"}

    def test_all_stands_on_navigation_cooldown_back_off_only_failed_start_area(self):
        floor = {(x, 63, 0): "stone" for x in (0, 1, 6, 7, 9, 10, -13)}
        world, ex, state, skill = self.scene((8, 64, 0), floor)
        with patch("mcagent.skills.camp_base.move_or_fallback", new=self.cooled_approach):
            with self.assertRaisesRegex(EnvBlocked, "没有可达开箱站位"):
                drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

        self.set_position(world, state, 1.5)
        self.assertFalse(skill.can_start(state))
        self.set_position(world, state, -12.5)
        self.assertTrue(skill.can_start(state))

    def test_second_failed_route_temporarily_backs_off_box_until_fresh_access(self):
        floor = {(x, 63, 0): "stone" for x in (6, 7, 9, 10, -21, -34, -47)}
        world, ex, state, skill = self.scene((8, 64, 0), floor, origin=(-20.5, 64.0, 0.5))
        with patch("mcagent.skills.camp_access.monotonic", return_value=1000) as clock, patch(
            "mcagent.skills.camp_base.move_or_fallback", new=self.cooled_approach,
        ):
            for x in (-20.5, -33.5):
                self.set_position(world, state, x)
                self.assertTrue(skill.can_start(state))
                with self.assertRaisesRegex(EnvBlocked, "没有可达开箱站位"):
                    drive(ManageCampChest(mode="withdraw"), ex, state)

            self.set_position(world, state, -46.5)
            self.assertFalse(skill.can_start(state))
            clock.return_value = 1030
            self.assertTrue(skill.can_start(state))
            self.set_position(world, state, -20.5)
            self.assertFalse(skill.can_start(state))  # The original route backoff outlasts the box backoff.

            # During another short box backoff, verified direct access wakes the box without clearing old routes.
            self.set_position(world, state, -46.5)
            with self.assertRaisesRegex(EnvBlocked, "没有可达开箱站位"):
                drive(ManageCampChest(mode="withdraw"), ex, state)
            self.set_position(world, state, 6.5)
            self.assertFalse(skill.can_start(state))
            observe_camp_withdraw_access(ex, state)
            self.assertTrue(skill.can_start(state))
            drive(ManageCampChest(mode="withdraw"), ex, state)
            self.assertEqual(state.count("iron_pickaxe"), 1)


class FieldStashWorld(CampGridWorld):
    """The same local recipes and windows, with real player slot limits."""

    _DURABILITY = {
        "diamond_pickaxe": 1561, "stone_pickaxe": 131, "wooden_pickaxe": 59,
        "diamond_sword": 1561, "stone_sword": 131, "iron_axe": 250, "stone_axe": 131,
        "flint_and_steel": 64, "shield": 336,
    }
    _STACK_LIMITS = {
        **CampGridWorld._STACK_LIMITS, **dict.fromkeys(_DURABILITY, 1),
        "water_bucket": 1, "lava_bucket": 1,
    }

    def inventory(self, timeout=10):
        rows = []
        for name, qty in self.items.items():
            limit = self._STACK_LIMITS.get(name, 64)
            for start in range(0, qty, limit):
                row = {"name": name, "count": min(qty - start, limit), "slot": 9 + len(rows)}
                if name in self._DURABILITY:
                    row["durability"] = [self._DURABILITY[name]] * 2
                rows.append(row)
        return {"items": rows, "empty_slots": 36 - len(rows)}

    def craft(self, item, count=1, *, stop_on=None):
        before = self.items.copy()
        super().craft(item, count, stop_on=stop_on)
        # Output may merge or take a slot vacated by the ingredients, but may not create slot 37.
        if self.inventory()["empty_slots"] < 0:
            self.items = before
            raise ApiError("inventory_full")
        return {
            "crafted": item, "gained": self.items[item] - before.get(item, 0),
            "used_table": item == "chest", "inventory": dict(self.items),
        }

    def window_act(self, target, ops, *, stop_on=None):
        receipt = super().window_act(target, ops, stop_on=stop_on)
        return {"done": [
            {"op": "put", "put": row["item"], "count": row["count"], "to": row["to"]}
            if row["op"] == "put"
            else {"op": "take", "took": {row["item"]: row["count"]}, "from": row["from"]}
            for row in receipt["done"]
        ]}


class FieldStashTests(unittest.TestCase):
    DIM = "overworld"
    MAIN_CHEST = (179, 64, 0)
    MAIN_STOCK = {"lapis_lazuli": 4, "obsidian": 7}
    PROTECTED = {"diamond_pickaxe": 1, "water_bucket": 1, "flint_and_steel": 1, "iron_ingot": 24}
    JUNK = {
        "stone_pickaxe": 2, "wooden_pickaxe": 1, "stone_sword": 1, "stone_axe": 1,
        "granite": 32, "diorite": 32, "andesite": 32, "basalt": 16, "stone_bricks": 16,
        "gravel": 20, "bone": 9, "wheat": 9,
    }
    BAG = {
        **PROTECTED, **JUNK,
        "oak_log": 5, "dirt": 1, "diamond_sword": 1, "iron_axe": 1, "shield": 1,
        "cooked_beef": 16, "torch": 32, "cobblestone": 64, "cobbled_deepslate": 64,
        "obsidian": 10, "diamond": 3, "coal": 8, "bread": 4, "stick": 8, "lava_bucket": 1,
        "lapis_lazuli": 65, "redstone": 65,
    }

    def scene(self, *, items=None):
        blocks = {(x, 63, z): "grass_block" for x in range(-3, 4) for z in range(-3, 4)}
        blocks[self.MAIN_CHEST] = "chest"
        world = FieldStashWorld(
            blocks=blocks, items=self.BAG if items is None else items,
            containers={self.MAIN_CHEST: self.MAIN_STOCK},
        )
        world.st.update(is_day=True, time_of_day=1000, in_water=False, in_lava=False, submerged=False)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(self.MAIN_CHEST, chest=self.MAIN_CHEST, stored_items=self.MAIN_STOCK, dimension=self.DIM)
        return world, ex, state, memo

    def place_stash(self, ex, state, memo):
        stash = ManageCampChest(mode="field_stash")
        self.assertTrue(stash.can_start(state))
        drive(stash, ex, state)
        self.assertEqual(stash.verify_done(state), "")
        chests = memo.field_chests(dimension=self.DIM)
        self.assertEqual(len(chests), 1)
        return next(iter(chests.items()))

    def test_full_bag_builds_local_stash_without_changing_main_camp(self):
        world, ex, state, memo = self.scene()
        before = world.inventory()
        origin = tuple(world.st["pos"])
        main = memo.get_camp(dimension=self.DIM)
        self.assertEqual(before["empty_slots"], 0)
        self.assertEqual(len(before["items"]), 36)
        self.assertNotIn("crafting_table", world.blocks.values())

        cell, stored = self.place_stash(ex, state, memo)

        self.assertIn("dirt", [row["item"] for action, row in world.calls if action == "place"])
        self.assertLessEqual(math.dist(cell, origin), 32)

        after = world.inventory()
        self.assertGreaterEqual(after["empty_slots"], 10)
        self.assertGreaterEqual(
            sum(row["name"] in self.JUNK for row in before["items"])
            - sum(row["name"] in self.JUNK for row in after["items"]),
            10,
        )
        self.assertEqual(stored, world.containers[cell])
        for item, count in self.JUNK.items():
            self.assertEqual(world.items.get(item, 0) + stored.get(item, 0), count, item)
        for item, count in self.PROTECTED.items():
            self.assertEqual(state.count(item), count, item)
            self.assertNotIn(item, stored)

        self.assertEqual(world.blocks[cell], "chest")
        self.assertIn(cell, memo.stations("chest", dimension=self.DIM))
        station = memo.get_station_meta("chest", cell, dimension=self.DIM)
        self.assertEqual((station["scope"], station["role"]), ("field", "field"))
        self.assertEqual(memo.get_camp(dimension=self.DIM), main)
        self.assertEqual(world.containers[self.MAIN_CHEST], self.MAIN_STOCK)

    def test_pressure_deposit_skips_unreachable_chest_and_uses_next(self):
        world, ex, state, memo = self.scene()
        blocked, available = (0, 60, 0), (7, 64, 0)
        for cell in (blocked, available):
            world.blocks[cell] = "chest"
            world.containers[cell] = {}
        world.blocks.update({(x, 63, 0): "grass_block" for x in range(4, 9)})
        memo.set_camp(blocked, chests={"vault": blocked, "bulk": available})
        origin = tuple(state.pos)
        self.assertEqual([cell for _, cell in pressure_chests(state, state.st)], [blocked, available])

        deposit = ManageCampChest(mode="deposit")
        drive(deposit, ex, state)

        self.assertEqual(deposit.verify_done(state), "")
        self.assertTrue(withdraw_on_backoff(state, self.DIM, blocked, origin))
        self.assertEqual(world.containers[blocked], {})
        self.assertGreater(world.containers[available].get("lapis_lazuli", 0), 0)
        self.assertGreater(world.inventory()["empty_slots"], 0)

    def test_exhausted_pressure_candidates_dispatch_field_stash_on_next_pick(self):
        world, ex, state, memo = self.scene()
        blocked = (0, 60, 0)
        world.blocks[blocked] = "chest"
        world.containers[blocked] = {}
        memo.set_camp(blocked, chests={"vault": blocked})
        planner = RulePlanner(ledger=())
        deposit = planner._choose_inventory_storage(state).skill
        self.assertEqual(deposit.args["mode"], "deposit")

        with self.assertRaises(EnvBlocked) as result:
            drive(deposit, ex, state)
        error = result.exception
        self.assertEqual((error.wake_on, error.retry_after_s), ("cooldown", 120.0))
        planner.record_environment_block(deposit, error, state)
        stash = planner._choose_inventory_storage(state).skill
        self.assertEqual(stash.args["mode"], "field_stash")
        drive(stash, ex, state)

        self.assertEqual(stash.verify_done(state), "")
        self.assertGreater(world.inventory()["empty_slots"], 0)
        self.assertEqual(world.containers[blocked], {})

    def test_withdraw_requested_lapis_from_field_chest(self):
        bag = dict(self.BAG, iron_nugget=9)
        del bag["lapis_lazuli"]
        world, ex, state, memo = self.scene(items=bag)
        cell = (1, 64, 0)
        stock = {"lapis_lazuli": 2, "cooked_beef": 16}
        world.blocks[cell] = "chest"
        world.containers[cell] = dict(stock)
        memo.record_field_chest(cell, dimension=self.DIM)
        memo.update_field_chest(cell, stock, dimension=self.DIM)
        main = memo.get_camp(dimension=self.DIM)
        self.assertEqual(world.inventory()["empty_slots"], 1)
        self.assertEqual(state.count("lapis_lazuli"), 0)

        withdraw = ManageCampChest(mode="withdraw", item="lapis_lazuli", count=1)
        self.assertTrue(withdraw.can_start(state))
        drive(withdraw, ex, state)
        self.assertEqual(withdraw.verify_done(state), "")

        self.assertEqual(state.count("lapis_lazuli"), 1)
        expected = {**stock, "lapis_lazuli": 1}
        self.assertEqual(world.containers[cell], expected)
        self.assertEqual(memo.field_chests(dimension=self.DIM), {cell: expected})
        self.assertEqual(memo.get_camp(dimension=self.DIM), main)
        self.assertEqual(world.containers[self.MAIN_CHEST], self.MAIN_STOCK)

    def test_recent_field_chest_prevents_replacement_even_after_removal(self):
        world, ex, state, memo = self.scene()
        cell, _ = self.place_stash(ex, state, memo)

        del world.blocks[cell]
        del world.containers[cell]
        world.invalidate_block_cache(cell)
        memo.remove_station("chest", cell, dimension=self.DIM, exact=True)
        self.assertNotIn(cell, memo.field_chests(dimension=self.DIM))
        self.assertNotIn(cell, memo.stations("chest", dimension=self.DIM))
        # Restore bag pressure and the materials so neither can explain a refusal.
        world.items = dict(self.BAG)
        state.set_inventory(world.inventory())
        self.assertEqual(world.inventory()["empty_slots"], 0)
        acts_before = len(ex.acts)

        retry = ManageCampChest(mode="field_stash")
        self.assertFalse(retry.can_start(state))
        with self.assertRaises(Replan):
            drive(retry, ex, state)
        self.assertEqual(len(ex.acts), acts_before)
        self.assertEqual(set(world.containers), {self.MAIN_CHEST})

    def test_checkpoint_preserves_contents_and_removed_chest_cooldown(self):
        memo = WorldResourceMemo(clock=lambda: 1000.0)
        removed, active = (0, 64, 0), (40, 64, 0)
        for cell in (removed, active):
            memo.record_field_chest(cell)
            memo.update_field_chest(cell, {"lapis_lazuli": 7})
        memo.remove_station("chest", removed, exact=True)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "memo.json"
            with patch("mcagent.skills.world_memo.time.time", return_value=5000.0):
                memo.save_checkpoint(path)
            loaded = WorldResourceMemo(clock=lambda: 200.0)
            with patch("mcagent.skills.world_memo.time.time", return_value=5599.0):
                self.assertTrue(loaded.load_checkpoint(path))
                self.assertTrue(loaded.recent_field_chest(removed))
            self.assertEqual(loaded.field_chests(), {active: {"lapis_lazuli": 7}})
            self.assertNotIn(removed, loaded.stations("chest"))
            self.assertEqual(loaded.get_station_meta("chest", active)["role"], "field")
            self.assertFalse(loaded.recent_field_chest(removed, dimension="the_nether"))

    def test_night_stash_requires_sealed_shelter(self):
        world, ex, state, _ = self.scene()
        world.st.update(is_day=False, time_of_day=14500)
        state.set_status(world.status())

        self.assertFalse(ManageCampChest(mode="field_stash").can_start(state))
        state.set_sealed_shelter({"pos": world.st["pos"], "dim": self.DIM, "cap": (0, 66, 0)})
        self.assertTrue(ManageCampChest(mode="field_stash").can_start(state))
        self.assertEqual(ex.acts, [])

    def test_blocked_mine_stash_preserves_exit_and_falls_back_to_drop_junk(self):
        items = {**self.BAG, "chest": 1}
        del items["dirt"]
        world, ex, state, _ = self.scene(items=items)
        foot, exit_cell = (0, 64, 0), (-1, 64, 0)
        world.blocks.update({
            (x, y, z): "stone"
            for x in range(-1, 2) for z in range(-1, 2) for y in (63, 64, 65, 66)
            if y in (63, 66) or (x, 64, z) not in (foot, exit_cell)
        })
        state.set_sealed_shelter({
            "kind": "mine", "dim": self.DIM, "scope": state.world_scope(),
            "mine_cells": (foot, exit_cell),
        })
        planner = RulePlanner(ledger=())
        stash = planner._choose_inventory_storage(state).skill
        self.assertEqual((stash.name, stash.args["mode"]), ("manage_camp_chest", "field_stash"))

        with self.assertRaisesRegex(EnvBlocked, "附近无保留出口") as blocked:
            drive(stash, ex, state)
        error = blocked.exception
        self.assertEqual(error.missing_predicate, "field_stash_spot")
        self.assertEqual((error.wake_on, error.retry_after_s), ("cooldown", 120.0))
        self.assertEqual(ex.acts, [])
        self.assertTrue(voxel_cache_for(state).is_unreachable(
            "field_stash_site", foot, dimension=self.DIM, stance_cell=foot,
        ))
        self.assertTrue(field_stash_blocker(state))
        self.assertFalse(ManageCampChest(mode="field_stash").can_start(state))

        planner.record_environment_block(stash, error, state)
        self.assertEqual(planner._choose_inventory_storage(state).skill.name, "drop_junk")

    def test_no_field_stash_site_preserves_logs_before_any_craft(self):
        for free_slots in (0, 1):
            with self.subTest(free_slots=free_slots):
                items = {**self.BAG, "birch_log": 4}
                del items["oak_log"], items["dirt"]
                if free_slots == 0:
                    items["birch_planks"] = 4  # A full bag can merge logs to open a slot.
                world, ex, state, _ = self.scene(items=items)
                world.blocks.update({
                    (x, y, z): "stone"
                    for x in range(-5, 6) for z in range(-5, 6) for y in range(63, 67)
                    if y in (63, 66) or (x, z) not in ((0, 0), (-1, 0))
                })
                planner = RulePlanner(ledger=())
                self.assertEqual(world.inventory()["empty_slots"], free_slots)
                stash = planner._choose_inventory_storage(state).skill
                self.assertEqual((stash.name, stash.args["mode"]), ("manage_camp_chest", "field_stash"))

                with self.assertRaisesRegex(EnvBlocked, "附近无保留出口") as blocked:
                    drive(stash, ex, state)

                error = blocked.exception
                self.assertEqual(error.missing_predicate, "field_stash_spot")
                self.assertEqual((error.wake_on, error.retry_after_s), ("cooldown", 120.0))
                self.assertEqual(ex.acts, [])
                self.assertEqual(world.items, items)
                self.assertFalse(stash.can_start(state))
                planner.record_environment_block(stash, error, state)
                self.assertEqual(planner._choose_inventory_storage(state).skill.name, "drop_junk")

    def test_unmade_field_stash_chest_can_use_a_short_dry_approach(self):
        items = dict(self.BAG)
        del items["dirt"]
        world, ex, state, memo = self.scene(items=items)
        world.blocks = {
            **{(x, 63, 0): "stone" for x in range(7)},
            **{(x, y, z): "bedrock" for x in range(-5, 7) for y in range(63, 67) for z in (-1, 1)},
            **{(x, y, 0): "bedrock" for x in range(-5, 0) for y in range(63, 67)},
            (-1, 64, 0): "crafting_table",  # Usable from the end of the lane, with no room above.
            self.MAIN_CHEST: "chest",
        }

        cell, stored = self.place_stash(ex, state, memo)

        self.assertGreaterEqual(cell[0], 5)
        self.assertEqual(world.blocks[cell], "chest")
        self.assertEqual(world.containers[cell], stored)
        actions = [action for action, _ in world.calls if action in ("craft", "move_to", "place")]
        self.assertEqual(actions[-3:], ["craft", "move_to", "place"])


class DoubleChestWorld(FieldStashWorld):
    """Two east-west blocks with one north-facing 54-slot inventory."""

    LEFT = (1, 64, 0)
    RIGHT = (2, 64, 0)

    def __init__(self, stock, *, items):
        halves = (self.LEFT, self.RIGHT)
        super().__init__(
            blocks={**dict.fromkeys(halves, "chest"), (0, 63, 0): "grass_block"},
            items=items, containers={self.LEFT: stock}, double_chests=halves,
        )
        self.containers[self.RIGHT] = self.containers[self.LEFT]

    def get_block(self, pos):
        block = super().get_block(pos)
        cell = tuple(pos)
        if block["name"] == "chest" and cell in self.double_chests:
            block["properties"] = {"type": "left" if cell == self.LEFT else "right", "facing": "north"}
        return block

    def window_view(self, target, *, stop_on=None):
        view = super().window_view(target, stop_on=stop_on)
        if tuple(target["pos"]) in self.double_chests:
            view["window"] = "generic_9x6"
        return view


class ChestLedgerTests(unittest.TestCase):
    FIELD_STOCK = {"lapis_lazuli": 36, "raw_gold": 14}

    def field_stash_world(self, y=64, *, floor="grass_block"):
        return FieldStashWorld(
            pos=(0.5, y, 0.5),
            blocks={(x, y - 1, z): floor for x in range(-1, 2) for z in range(-1, 2)},
            # Untouched filler stacks put the bag under pressure without adding depositable junk.
            items={"chest": 1, "lapis_lazuli": 100, "raw_gold": 14, "torch": 31 * 64},
        )

    def session(self, world):
        world.st.update(is_day=True, time_of_day=1000, in_water=False, in_lava=False, submerged=False)
        ex, state = world.session()
        return ex, state, memo_for(state)

    def field_chest(self, *, actual, remembered):
        cell = (1, 64, 0)
        world = FieldStashWorld(
            blocks={cell: "chest", (0, 63, 0): "grass_block"}, containers={cell: actual},
        )
        ex, state, memo = self.session(world)
        memo.record_field_chest(cell)
        memo.update_field_chest(cell, remembered)
        return world, ex, state, memo, cell

    def test_field_stash_is_registered_before_open_then_tracks_exact_put_and_take(self):
        world = self.field_stash_world()
        ex, state, memo = self.session(world)
        stash = ManageCampChest(mode="field_stash")
        self.assertTrue(stash.can_start(state))
        at_open = []
        window_view = world.window_view

        def capture_open(target, *, stop_on=None):
            cell = tuple(target["pos"])
            at_open.append(memo.chest_record(cell))
            return window_view(target, stop_on=stop_on)

        with patch.object(world, "window_view", side_effect=capture_open):
            drive(stash, ex, state)

        self.assertEqual(stash.verify_done(state), "")
        first = at_open[0]
        self.assertIsNotNone(first)
        self.assertEqual((first["role"], first["items"], first["valid"]), ("field", {}, True))
        cell = tuple(first["pos"])
        record = memo.chest_record(cell)
        self.assertEqual(memo.chest_records(), [record])
        self.assertEqual(record["cells"], [list(cell)])
        self.assertEqual(record["stand"], [0, 64, 0])
        self.assertEqual(record["dimension"], "overworld")
        self.assertFalse(record["sealed_shelter"])
        self.assertIsNone(record["mine_entry"])
        self.assertEqual((record["source"], record["items"]), ("deposit", self.FIELD_STOCK))
        self.assertEqual(world.containers[cell], self.FIELD_STOCK)
        self.assertEqual(state.count("lapis_lazuli"), 64)
        self.assertEqual(state.count("raw_gold"), 0)

        # The player used the carried stack elsewhere; retrieve three from the same field box.
        del world.items["lapis_lazuli"]
        state.set_inventory(world.inventory())
        withdraw = ManageCampChest(mode="withdraw", item="lapis_lazuli", count=3)
        self.assertTrue(withdraw.can_start(state))
        drive(withdraw, ex, state)

        self.assertEqual(withdraw.verify_done(state), "")
        self.assertEqual(state.count("lapis_lazuli"), 3)
        remaining = {**self.FIELD_STOCK, "lapis_lazuli": 33}
        self.assertEqual(world.containers[cell], remaining)
        record = memo.chest_record(cell)
        self.assertEqual((record["source"], record["items"]), ("withdraw", remaining))
        origin = world.st["pos"]
        self.assertEqual(memo.chest_has("lapis_lazuli", origin=origin), [
            (cell, 33, math.dist(origin, block_center(cell))),
        ])
        self.assertEqual(memo.chest_records(origin=origin, max_dist=1), [])
        self.assertEqual(memo.chest_records(dimension="the_nether", origin=origin), [])

    def test_opening_corrects_stale_stock_even_without_a_transfer(self):
        actual = {"raw_gold": 14, "redstone": 5}
        world, ex, state, memo, cell = self.field_chest(actual=actual, remembered=self.FIELD_STOCK)
        withdraw = ManageCampChest(mode="withdraw", item="lapis_lazuli", count=3)
        self.assertTrue(withdraw.can_start(state))

        with self.assertRaises(Replan):
            drive(withdraw, ex, state)

        self.assertEqual(ex.acts, ["window/view"])
        self.assertEqual(world.containers[cell], actual)
        record = memo.chest_record(cell)
        self.assertEqual((record["source"], record["items"]), ("observed", actual))
        self.assertTrue(record["valid"])
        self.assertEqual(memo.chest_has("lapis_lazuli", origin=world.st["pos"]), [])
        self.assertFalse(withdraw.can_start(state))

    def test_confirmed_non_chest_invalidates_nearby_field_target(self):
        world, ex, state, memo, cell = self.field_chest(actual=self.FIELD_STOCK, remembered=self.FIELD_STOCK)
        withdraw = ManageCampChest(mode="withdraw", item="lapis_lazuli", count=3)
        self.assertTrue(withdraw.can_start(state))
        self.assertEqual([target for _, target in pressure_chests(state, state.st)], [cell])
        world.blocks[cell] = "stone"
        del world.containers[cell]
        world.invalidate_block_cache(cell)

        with self.assertRaises(Replan):
            drive(withdraw, ex, state)

        self.assertEqual(ex.acts, [])
        invalid = memo.chest_record(cell)
        self.assertIsNotNone(invalid)
        self.assertFalse(invalid["valid"])
        self.assertEqual(memo.chest_records(), [])
        self.assertEqual(memo.chest_records(include_invalid=True), [invalid])
        self.assertEqual(memo.chest_has("lapis_lazuli", origin=world.st["pos"]), [])
        self.assertFalse(withdraw.can_start(state))
        self.assertEqual(pressure_chests(state, state.st), [])

    def test_ordinary_camp_deposit_updates_ledger_and_both_compatibility_stocks(self):
        cell = (1, 64, 0)
        world = CampGridWorld(
            blocks={cell: "chest", (0, 63, 0): "grass_block"}, items={"lapis_lazuli": 8},
            containers={cell: {"raw_gold": 14}},
        )
        ex, state, memo = self.session(world)
        memo.set_camp(cell, chests={"vault": cell})
        observe_camp_deposit_access(ex, state)
        deposit = ManageCampChest(mode="deposit")
        self.assertTrue(deposit.can_start(state))

        drive(deposit, ex, state)

        self.assertEqual(deposit.verify_done(state), "")
        stock = {"lapis_lazuli": 8, "raw_gold": 14}
        self.assertEqual(world.containers[cell], stock)
        self.assertEqual(state.count("lapis_lazuli"), 0)
        record = memo.chest_record(cell)
        self.assertEqual((record["role"], record["source"], record["items"]), ("vault", "deposit", stock))
        camp = memo.get_camp()
        self.assertEqual(camp["stored_items"], stock)
        self.assertEqual(camp["chest_items"], {"vault": stock})

    def test_underground_field_stash_records_shaft_entry(self):
        world = self.field_stash_world(y=50, floor="stone")
        world.blocks.update({(0, y, 0): "stone" for y in range(53, 61)})
        ex, state, memo = self.session(world)
        entry = (-14, 64, 0)
        memo.set_mine_shaft(entry, lowest_pos=(0, 50, 0))
        stash = ManageCampChest(mode="field_stash")
        self.assertTrue(stash.can_start(state))

        drive(stash, ex, state)

        self.assertEqual(stash.verify_done(state), "")
        record, = memo.chest_records()
        self.assertEqual(record["role"], "field")
        self.assertTrue(record["underground"])
        self.assertEqual(record["mine_entry"], list(entry))
        self.assertEqual(record["stand"], [0, 50, 0])
        self.assertFalse(record["sealed_shelter"])
        self.assertEqual(record["items"], self.FIELD_STOCK)

    def test_confirmed_double_chest_has_one_inventory_from_either_half(self):
        halves = (DoubleChestWorld.LEFT, DoubleChestWorld.RIGHT)
        for opened in halves:
            with self.subTest(registered_half=opened):
                world = DoubleChestWorld(self.FIELD_STOCK, items={"lapis_lazuli": 1})
                ex, state, memo = self.session(world)
                memo.record_field_chest(opened)
                memo.update_field_chest(opened, self.FIELD_STOCK)
                withdraw = ManageCampChest(mode="withdraw", item="lapis_lazuli", count=3)
                self.assertTrue(withdraw.can_start(state))

                drive(withdraw, ex, state)

                self.assertEqual(withdraw.verify_done(state), "")
                self.assertEqual(state.count("lapis_lazuli"), 3)
                record, = memo.chest_records()
                self.assertCountEqual(record["cells"], [list(cell) for cell in halves])
                stock = {**self.FIELD_STOCK, "lapis_lazuli": 34}
                self.assertEqual(record["items"], stock)
                for half in halves:
                    self.assertEqual(memo.chest_record(half), record)
                    self.assertEqual(world.containers[half], stock)
                origin = world.st["pos"]
                sources = memo.chest_has("lapis_lazuli", origin=origin)
                self.assertEqual([(cell, count) for cell, count, _ in sources], [(tuple(record["pos"]), 34)])
