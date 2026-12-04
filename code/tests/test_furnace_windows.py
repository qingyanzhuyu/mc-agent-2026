"""Furnace recovery after a definite capacity rejection (API §4.9, §4.13)."""
import unittest
from math import pi
from unittest.mock import DEFAULT, patch

from mcagent.client import ApiError
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import Replan
from mcagent.skills.base import failure
from mcagent.skills.declutter import pickup_backoff_remaining
from mcagent.skills.furnace import collect_furnace, load_furnace
from mcagent.skills.furnace_lease import collect_leased, lease_book_for
from mcagent.skills.testing import drive
from test_declutter import BagWorld


TARGET = {"pos": [1, 64, 0]}


class FurnaceWorld(BagWorld):
    def __init__(self, stacks, item="iron_ingot", section="output", *,
                 reject_retry=False, count=2, ground_pickup=None):
        super().__init__(stacks + [("stone", 64)] * (36 - len(stacks)),
                         blocks={tuple(TARGET["pos"]): "furnace"})
        self.sections = {section: [{"name": item, "count": count}]}
        self.take_error_details = {}
        self.reject_retry = reject_retry
        self.takes = 0
        self.ground_pickup = ground_pickup
        self.retry_empty_slots = None

    def pick_up(self, item, count):
        occupied = {row["slot"] for row in self.stacks}
        empty = next(i for i in range(36) if i not in occupied)
        self.stacks.append({"name": item, "count": count, "slot": empty})

    def window_view(self, target, *, stop_on=None):
        return {"window": "furnace", "sections": self.sections.copy()}

    def window_act(self, target, ops, *, stop_on=None):
        self.calls.append(("window_act", {"target": target, "ops": ops}))
        op, = ops
        if op["op"] == "put":
            stack = next(row for row in self.stacks if row["name"] == op["item"])
            stack["count"] -= op["count"]
            self.sections[op["to"]] = [{"name": op["item"], "count": op["count"]}]
        else:
            self.takes += 1
            if self.takes == 2:
                self.retry_empty_slots = self.inventory()["empty_slots"]
                if self.ground_pickup and self.retry_empty_slots:
                    self.pick_up(*self.ground_pickup)
            section = op["from"]
            slot, = self.sections[section]
            item, count = slot["name"], slot["count"]
            merge = next((row for row in self.stacks
                          if row["name"] == item and row["count"] + count <= 64), None)
            if self.reject_retry or (merge is None and len(self.stacks) == 36):
                raise ApiError("inventory_full", "no room",
                               {"take_attempt": self.takes, **self.take_error_details})
            if merge is None:
                self.pick_up(item, count)
            else:
                merge["count"] += count
            self.sections[section] = []
        return self.window_view(target)


def reserve_granite(state):
    book = ReservationBook()
    assert book.reserve(state, "build", "granite", 1)
    bind_reservation_book(state, book)


class FurnaceWindowRecoveryTests(unittest.TestCase):
    def test_collect_output_retries_after_clearing_one_stack(self):
        world = FurnaceWorld([("iron_ingot", 64), ("granite", 1), ("dirt", 64),
                              *[("cobblestone", 64)] * 5])
        ex, state = world.session()
        reserve_granite(state)

        steps = drive(collect_furnace(ex, state, TARGET, item="minecraft:iron_ingot"), ex)

        self.assertEqual(world.takes, 2)
        self.assertEqual(world.sections["output"], [])
        self.assertEqual(state.count("iron_ingot"), 66)
        self.assertEqual(state.count("cobblestone"), 256)
        self.assertEqual(state.count("dirt"), 64)
        self.assertEqual(state.count("granite"), 1)
        self.assertEqual([(row["item"], row["count"]) for row in steps if row["op"] == "drop"],
                         [("cobblestone", 64)])

    def test_single_stack_turns_away_from_furnace_and_tracks_pickup(self):
        world = FurnaceWorld([("diorite", 8)])
        world.st["yaw"] = -pi / 2  # Facing the furnace to the east.
        ex, state = world.session()
        drop = world.drop

        def drop_against_furnace(item, count, *, stop_on=None):
            receipt = drop(item, count, stop_on=stop_on)
            if world.st["yaw"] == -pi / 2:
                world.pick_up(item, count)
            return receipt

        with patch.object(world, "drop", side_effect=drop_against_furnace):
            drive(collect_furnace(ex, state, TARGET, item="iron_ingot"), ex)

        self.assertEqual([op for op, _ in world.calls if op in ("look", "drop")], ["look", "drop"])
        self.assertAlmostEqual(world.st["yaw"], pi / 2)
        self.assertEqual(state.count("iron_ingot"), 2)

        world.stacks[:] = [stack for stack in world.stacks if stack["name"] != "iron_ingot"]
        world.pick_up("diorite", 8)
        state.set_inventory(world.inventory())
        self.assertGreater(pickup_backoff_remaining(state), 0)

    def test_collect_output_retries_after_emergency_drop(self):
        world = FurnaceWorld([("sand", 32), ("sand", 32), ("copper_ingot", 64)], item="copper_ingot")
        ex, state = world.session()

        drive(collect_furnace(ex, state, TARGET, item="copper_ingot"), ex)

        self.assertEqual(world.takes, 2)
        self.assertEqual(world.sections["output"], [])
        self.assertEqual(state.count("copper_ingot"), 66)
        self.assertEqual(state.count("sand"), 16)

    def test_recent_pickup_uses_aggressive_quota_if_needed_for_second_slot(self):
        world = FurnaceWorld([("diorite", 8), ("sand", 32), ("sand", 32)])
        ex, state = world.session()
        drive(collect_furnace(ex, state, TARGET, item="iron_ingot"), ex)
        self.assertEqual(world.retry_empty_slots, 1)
        self.assertEqual(state.count("sand"), 64)

        # The first throw comes back before another batch is ready to take.
        world.stacks[:] = [stack for stack in world.stacks if stack["name"] != "iron_ingot"]
        world.pick_up("diorite", 8)
        state.set_inventory(world.inventory())
        world.takes = 0
        world.sections["output"] = [{"name": "iron_ingot", "count": 2}]
        world.ground_pickup = ("cobblestone", 6)

        drive(collect_furnace(ex, state, TARGET, item="iron_ingot"), ex)

        self.assertEqual(world.retry_empty_slots, 2)
        self.assertEqual(state.count("cobblestone"), 6)
        self.assertEqual(state.count("sand"), 16)
        self.assertEqual(state.count("iron_ingot"), 2)
        self.assertEqual(world.sections["output"], [])

    def test_leased_output_retries_despite_pickup_during_window_take(self):
        for metal in ("iron", "copper"):
            with self.subTest(metal=metal):
                pos = tuple(TARGET["pos"])
                item = f"{metal}_ingot"
                world = FurnaceWorld([("diorite", 6), ("andesite", 13)], item=item, count=4,
                                     ground_pickup=("cobblestone", 6))
                world.take_error_details.update(failed_op=0, done=[], window=world.window_view(TARGET))
                ex, state = world.session()
                book = lease_book_for(state)
                lease = book.register_lease(pos, input_item=f"raw_{metal}", count=4)

                drive(collect_leased(ex, state, lease), ex)

                self.assertEqual(world.takes, 2)
                self.assertEqual(world.sections["output"], [])
                self.assertEqual(state.count(item), 4)
                self.assertIsNone(book.get_lease(pos))
                self.assertEqual(world.retry_empty_slots, 2)
                self.assertEqual(state.count("cobblestone"), 6)
                self.assertEqual(state.inventory["empty_slots"], 0)

    def test_collect_recovers_message_only_replan_but_not_other_api_errors(self):
        for error in (Replan("背包已满（inventory_full）"), ApiError("bad_args", "invalid inventory_full flag")):
            with self.subTest(error=error):
                world = FurnaceWorld([("diorite", 6)])
                ex, state = world.session()
                flow = collect_furnace(ex, state, TARGET, item="iron_ingot")
                with patch.object(world, "window_act", side_effect=[error, DEFAULT],
                                  wraps=world.window_act):
                    if isinstance(error, Replan):
                        drive(flow, ex)
                        self.assertEqual(state.count("iron_ingot"), 2)
                        self.assertEqual(state.count("diorite"), 0)
                    else:
                        with self.assertRaises(Replan) as caught:
                            drive(flow, ex)
                        self.assertEqual(failure(caught.exception)[0], "bad_args")
                        self.assertEqual(state.count("diorite"), 6)
                        self.assertEqual(world.sections["output"][0]["count"], 2)

    def test_collect_refuses_to_drop_requested_fuel_or_protected_stock(self):
        world = FurnaceWorld([("leaf_litter", 64), ("granite", 1), ("dirt", 64), ("dirt", 7)],
                             item="leaf_litter", section="fuel")
        ex, state = world.session()
        reserve_granite(state)

        with self.assertRaises(Replan) as caught:
            drive(collect_furnace(ex, state, TARGET, item="minecraft:leaf_litter", section="fuel"), ex)

        self.assertEqual(failure(caught.exception)[0], "inventory_full")
        self.assertEqual(world.takes, 1)
        self.assertFalse(any(name == "drop" for name, _ in world.calls))
        self.assertEqual(world.sections["fuel"][0]["count"], 2)

    def test_second_rejection_keeps_first_error_and_does_not_drop_again(self):
        world = FurnaceWorld([("andesite", 1), ("diorite", 1), ("granite", 1)], reject_retry=True)
        ex, state = world.session()

        with self.assertRaises(Replan) as caught:
            drive(collect_furnace(ex, state, TARGET, item="iron_ingot"), ex)

        self.assertEqual(failure(caught.exception), ("inventory_full", {"take_attempt": 1}))
        self.assertEqual(world.takes, 2)
        self.assertEqual(world.sections["output"][0]["count"], 2)
        self.assertEqual(sum(name == "drop" for name, _ in world.calls), 2)

    def test_refilled_slot_only_retries_when_output_can_merge(self):
        for ingots in (62, 63):
            with self.subTest(ingots=ingots):
                world = FurnaceWorld([("copper_ingot", 64), ("diorite", 1)], item="copper_ingot")
                ex, state = world.session()
                original_drop = world.drop

                def drop(item, count, *, stop_on=None):
                    result = original_drop(item, count, stop_on=stop_on)
                    world.stacks.append({"name": "stone", "count": 1, "slot": 1})
                    world.stacks[0]["count"] = ingots
                    return result

                world.drop = drop
                flow = collect_furnace(ex, state, TARGET, item="copper_ingot")
                if ingots == 62:
                    drive(flow, ex)
                    self.assertEqual(world.takes, 2)
                    self.assertEqual(state.count("copper_ingot"), 64)
                else:
                    with self.assertRaisesRegex(Replan, "inventory_full"):
                        drive(flow, ex)
                    self.assertEqual(world.takes, 1)

    def test_replace_fuel_recovers_old_stack_before_loading_new_fuel(self):
        world = FurnaceWorld([("coal", 4), ("tuff", 3)], item="charcoal", section="fuel")
        ex, state = world.session()

        drive(load_furnace(ex, state, TARGET, fuel_item="coal", fuel_count=1, replace_fuel=True), ex)

        self.assertEqual(world.takes, 2)
        self.assertEqual(state.count("charcoal"), 2)
        self.assertEqual(state.count("coal"), 3)
        self.assertEqual(world.sections["fuel"], [{"name": "coal", "count": 1}])
