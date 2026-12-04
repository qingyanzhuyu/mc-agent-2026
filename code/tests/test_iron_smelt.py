"""Offline field furnace recovery after the last iron pickup."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills.furnace import collect_furnace
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import SmeltIron
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from test_iron import IronWorld, view

FURNACE = (2, 50, 0)


class IronFurnaceRecoveryTests(unittest.TestCase):
    def setup_world(self, views, *, scope="field", pick="stone_pickaxe", raw_iron=1):
        world = IronWorld(
            items={pick: 1, "raw_iron": raw_iron, "coal": 1},
            blocks={FURNACE: "furnace", (0, 49, 0): "stone"}, views=views,
        )
        world.st["pos"] = [0.5, 50.0, 0.5]
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_station("furnace", FURNACE, scope=scope)
        return world, ex, state, memo

    def assert_kept(self, world, state, memo):
        self.assertEqual(world.blocks[FURNACE], "furnace")
        self.assertIn(FURNACE, memo.stations("furnace"))
        self.assertEqual(state.count("furnace"), 0)
        self.assertFalse(any(op == "dig" for op, _ in world.calls))

    def assert_recovered(self, world, state, memo, *, ingots, furnaces=1):
        self.assertNotIn(FURNACE, world.blocks)
        self.assertNotIn(FURNACE, memo.stations("furnace"))
        self.assertEqual(state.count("furnace"), furnaces)
        self.assertEqual(state.count("iron_ingot"), ingots)
        self.assertEqual([args["pos"] for op, args in world.calls if op == "dig"], [list(FURNACE)])
        self.assertFalse(any(op == "equip" for op, _ in world.calls))

    def test_sync_recovers_field_furnace_without_forgetting_neighbor(self):
        world, ex, state, memo = self.setup_world([view(), view(output=1), view()])
        neighbor = (2, 50, 1)
        world.blocks[neighbor] = "smoker"
        memo.record_station("smoker", neighbor, scope="field")

        drive(SmeltIron(count=1, async_lease=False), ex, state)

        self.assert_recovered(world, state, memo, ingots=1)
        self.assertEqual(memo.stations("smoker"), [neighbor])

    def test_reclaims_when_existing_output_covers_pick_shortfall_without_loading(self):
        world, ex, state, memo = self.setup_world([view(output=1), view()])
        world.items["iron_ingot"] = 2

        drive(SmeltIron(count=1, async_lease=False), ex, state)

        self.assert_recovered(world, state, memo, ingots=3)
        self.assertEqual(state.count("raw_iron"), 1)

    def test_collect_only_recovers_field_furnace_after_lease_completes(self):
        world, ex, state, memo = self.setup_world([view(output=2), view()], raw_iron=0)
        book = lease_book_for(state)
        book.register_lease(FURNACE, input_item="raw_iron", count=2, ready_at=0)

        drive(SmeltIron(collect_only=True), ex, state)

        self.assertIsNone(book.get_lease(FURNACE))
        self.assert_recovered(world, state, memo, ingots=2)

    def test_long_trip_recovers_registered_field_furnace_without_spending_exit_reserve(self):
        for uses, raw, resume in ((1, 0, False), (131, 0, False), (131, 3, False), (131, 0, True)):
            with self.subTest(uses=uses, raw=raw, resume=resume):
                world, ex, state, memo = self.setup_world([view(output=2), view()], raw_iron=raw)
                inventory = world.inventory

                def worn_pick():
                    inv = inventory()
                    next(s for s in inv["items"] if s["name"] == "stone_pickaxe")["durability"] = [uses, 131]
                    return inv

                book = lease_book_for(state)
                lease = book.register_lease(FURNACE, input_item="raw_iron", count=2, ready_at=0)
                skill = SmeltIron()
                skill._begin_trip(ex, state, state.st)
                skill._trip_lease = lease
                with patch.object(world, "inventory", side_effect=worn_pick):
                    drive(skill._trip_take_batch(ex, state, set(), resume=resume), ex)

                self.assertIsNone(book.get_lease(FURNACE))
                if uses == 131 and not raw and not resume:
                    self.assert_recovered(world, state, memo, ingots=2)
                else:
                    self.assertEqual(state.count("iron_ingot"), 2)
                    self.assert_kept(world, state, memo)

    def test_first_ingot_poll_recovers_furnace_when_whole_batch_is_ready(self):
        world, ex, state, memo = self.setup_world([view(), view(output=2), view()], raw_iron=2)

        drive(SmeltIron(count=2, async_lease=True), ex, state)

        self.assertIsNone(lease_book_for(state).get_lease(FURNACE))
        self.assert_recovered(world, state, memo, ingots=2)

    def test_recovers_field_furnace_after_collecting_unleased_output(self):
        world, ex, state, memo = self.setup_world([view(output=1), view()], raw_iron=0)

        drive(SmeltIron(count=1, async_lease=False), ex, state)

        self.assert_recovered(world, state, memo, ingots=1)

    def test_full_bag_clears_split_junk_stacks_to_collect_iron(self):
        class SplitJunkWorld(IronWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                rows = [row for row in inv["items"] if row["name"] != "tuff"]
                if self.items["tuff"]:
                    rows.extend({"name": "tuff", "count": count} for count in (1, 1, 64))
                return {"items": [dict(row, slot=i) for i, row in enumerate(rows)],
                        "empty_slots": 36 - len(rows)}

            def drop(self, item, count=1, *, stop_on=None):
                self.items[item] -= count
                return {"inventory": self.inventory()}

            def window_act(self, target, ops, *, stop_on=None):
                if self.inventory()["empty_slots"] == 0:
                    raise ApiError("inventory_full")
                result = super().window_act(target, ops, stop_on=stop_on)
                self.last_view = view()
                return result

        output = view(output=2)
        world = SplitJunkWorld(
            items={"tuff": 66, **{f"kept_stack_{i}": 64 for i in range(33)}},
            blocks={FURNACE: "furnace", (0, 49, 0): "stone"}, views=[view()],
        )
        world.st["pos"] = [0.5, 50.0, 0.5]
        ex, state = world.session()
        steps = drive(collect_furnace(ex, state, {"pos": list(FURNACE)}, item="iron_ingot", view=output), ex)
        self.assertEqual([(row["item"], row["count"]) for row in steps if row["op"] == "drop"], [("tuff", 66)])
        self.assertEqual(state.count("iron_ingot"), 2)
        self.assertEqual(state.count("tuff"), 0)

    def test_partial_iron_pickup_keeps_furnace_and_active_lease(self):
        world, ex, state, memo = self.setup_world([view(input_count=1, output=1), view()], raw_iron=0)
        book = lease_book_for(state)
        lease = book.register_lease(FURNACE, input_item="raw_iron", count=2, ready_at=0)

        drive(SmeltIron(collect_only=True), ex, state)

        self.assertIs(book.get_lease(FURNACE), lease)
        self.assertEqual(lease.count, 1)
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assert_kept(world, state, memo)

    def test_sync_keeps_empty_furnace_with_active_food_lease(self):
        world, ex, state, memo = self.setup_world([view(), view(output=1), view()])
        book = lease_book_for(state)
        window_act = world.window_act

        def lease_after_take(target, ops, **kwargs):
            receipt = window_act(target, ops, **kwargs)
            if ops[0]["op"] == "take":
                book.register_lease(FURNACE, input_item="beef", count=2, consumer="cook_food")
            return receipt

        with patch.object(world, "window_act", side_effect=lease_after_take):
            drive(SmeltIron(count=1, async_lease=False), ex, state)

        self.assertEqual(book.get_lease(FURNACE).expected_output, "cooked_beef")
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assert_kept(world, state, memo)

    def test_sync_preserves_camp_and_requires_three_empty_slots_and_stone_pick(self):
        for scope, pick, post_take in (
            ("camp", "stone_pickaxe", view()),
            ("field", "stone_pickaxe", view(fuel="coal")),
            ("field", "stone_pickaxe", view(input_count=1)),
            ("field", "stone_pickaxe", {"window": "furnace", "sections": {"output": []}}),
            ("field", "wooden_pickaxe", view()),
        ):
            with self.subTest(scope=scope, pick=pick, post_take=post_take):
                world, ex, state, memo = self.setup_world(
                    [view(), view(output=1), post_take], scope=scope, pick=pick,
                )
                drive(SmeltIron(count=1, async_lease=False), ex, state)
                self.assertEqual(state.count("iron_ingot"), 1)
                self.assert_kept(world, state, memo)

    def test_sync_full_bag_requires_mergeable_furnace_stack(self):
        for furnaces in (0, 63, 64):
            with self.subTest(furnaces=furnaces):
                world, ex, state, memo = self.setup_world([view(), view(output=1), view()])
                world.items["furnace"] = furnaces
                inventory = world.inventory

                def full_bag():
                    return {**inventory(), "empty_slots": 0}

                with patch.object(world, "inventory", side_effect=full_bag):
                    drive(SmeltIron(count=1, async_lease=False), ex, state)

                self.assertEqual(state.count("iron_ingot"), 1)
                if furnaces == 63:
                    self.assert_recovered(world, state, memo, ingots=1, furnaces=64)
                else:
                    self.assertEqual(state.count("furnace"), furnaces)
                    self.assertEqual(world.blocks[FURNACE], "furnace")
                    self.assertIn(FURNACE, memo.stations("furnace"))
                    self.assertNotIn("dig", ex.acts)

    def test_sync_keeps_furnace_in_main_shaft_footing_or_capped_wall(self):
        for lowest in ((2, 51, 0), (2, 50, 1)):
            with self.subTest(lowest=lowest):
                world, ex, state, memo = self.setup_world([view(), view(output=1), view()])
                memo.set_mine_shaft((8, 60, 0), lowest_pos=lowest)
                world.blocks[(2, 51, 0)] = "stone"

                drive(SmeltIron(count=1, async_lease=False), ex, state)

                self.assertEqual(state.count("iron_ingot"), 1)
                self.assert_kept(world, state, memo)

    def test_sync_keeps_empty_furnace_if_hurt_after_collecting(self):
        world, ex, state, memo = self.setup_world([view(), view(output=1), view()])

        def hurt_events(since=0, limit=100):
            if state.count("iron_ingot") and since == 0:
                return {"events": [{"type": "hurt", "seq": 1, "source": "mob_attack"}], "last_seq": 1}
            return {"events": [], "last_seq": since}

        with patch.object(world, "events", side_effect=hurt_events):
            drive(SmeltIron(count=1, async_lease=False), ex, state)

        self.assertEqual(state.count("iron_ingot"), 1)
        self.assert_kept(world, state, memo)

    def test_unconfirmed_dig_is_not_retried_and_keeps_furnace_registered(self):
        world, ex, state, memo = self.setup_world([view(), view(output=1), view()])
        with patch.object(world, "dig", side_effect=ApiError("dig_unconfirmed", "no block change")) as dig:
            drive(SmeltIron(count=1, async_lease=False), ex, state)

        dig.assert_called_once_with(list(FURNACE), collect=True, stop_on=("hurt", "death"))
        self.assertEqual(state.count("iron_ingot"), 1)
        self.assert_kept(world, state, memo)
