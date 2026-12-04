"""Camp chest placement, field storage, and retrieval regressions."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.testing import drive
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
