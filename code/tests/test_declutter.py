"""Offline regression for local bag relief and per-container deposit fuses."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.runtime import Replan
from mcagent.skills.camp_access import observe_camp_deposit_access
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.declutter import DropJunk, select_junk
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_sprint1_camp_base import CampGridWorld


class BagWorld(CampGridWorld):
    def __init__(self, stacks, **kwargs):
        super().__init__(**kwargs)
        self.stacks = [
            {"name": name, "count": count, "slot": i, **(fields[0] if fields else {})}
            for i, (name, count, *fields) in enumerate(stacks)
        ]

    def inventory(self):
        return {"items": deepcopy(self.stacks), "empty_slots": 36 - len(self.stacks)}

    def drop(self, item, count, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        left = count
        for stack in self.stacks:
            if stack["name"] == item:
                take = min(left, stack["count"])
                left -= take
                stack["count"] -= take
        if left:
            raise AssertionError(f"Drop exceeded stock of {item} by {left}")
        self.stacks[:] = [stack for stack in self.stacks if stack["count"]]
        return {"inventory": {stack["name"]: stack["count"] for stack in self.stacks}}


class DeclutterTests(unittest.TestCase):
    def test_shared_retention_and_reservations_add_up_and_mixed_names_are_protected(self):
        _, state = BagWorld([
            *(("cobblestone", 64),) * 3, *(("cobbled_deepslate", 64),) * 2,
            ("dirt", 64), ("dirt", 7), ("sand", 64), ("sand", 1),
            ("rotten_flesh", 16), ("oak_sapling", 6), ("birch_sapling", 6),
            ("dandelion", 6), ("poppy", 7), ("tuff", 8),
            ("oak_leaves", 3, {"custom_name": "souvenir"}), ("oak_leaves", 8),
            ("andesite", 2, {"enchantments": [{"name": "mending", "level": 1}]}),
            ("some_mod_leaves", 64), ("suspicious_sand", 64),
        ]).session()
        book = ReservationBook()
        self.assertTrue(book.reserve(state, "bridge", "cobblestone", 8))
        self.assertTrue(book.reserve(state, "plant", "oak_sapling", 2))
        self.assertTrue(book.reserve(state, "build", "tuff", 8))
        bind_reservation_book(state, book)
        junk = dict(select_junk(state, book))
        self.assertEqual(sum(junk.pop(name, 0) for name in ("cobblestone", "cobbled_deepslate")), 56)
        self.assertEqual(junk, {"dirt": 7, "sand": 1, "rotten_flesh": 8, "birch_sapling": 2,
                                "dandelion": 2, "poppy": 3})

    def test_drop_stops_when_four_slots_are_confirmed(self):
        world = BagWorld([("oak_leaves", 1), ("andesite", 1), ("diorite", 1),
                          ("tuff", 1), ("granite", 1), *(("stone", 64),) * 31])
        ex, state = world.session()
        drive(DropJunk(), ex, state)
        self.assertEqual(ex.acts, ["drop"] * 4)
        self.assertEqual(state.inventory["empty_slots"], 4)
        self.assertEqual(state.count("stone"), 31 * 64)

    def test_drop_exhausts_only_allowlisted_surplus_when_four_slots_are_impossible(self):
        world = BagWorld([("tuff", 3), ("rotten_flesh", 12), ("raw_iron", 9),
                          ("gravel", 64), ("bread", 16), *(("stone", 64),) * 31])
        ex, state = world.session()
        drive(DropJunk(), ex, state)
        self.assertEqual([args for op, args in world.calls if op == "drop"],
                         [{"item": "tuff", "count": 3}, {"item": "rotten_flesh", "count": 4}])
        self.assertEqual(state.inventory["empty_slots"], 1)
        self.assertFalse(DropJunk().can_start(state))


class DepositFuseTests(unittest.TestCase):
    def test_full_bag_after_two_no_stand_failures_drops_locally_until_geometry_changes(self):
        chest = (6, 64, 0)
        world = BagWorld([("leaf_litter", 2), ("oak_leaves", 3), ("diorite", 4), ("calcite", 8),
                          ("iron_ingot", 10), ("raw_iron", 8), ("iron_pickaxe", 1),
                          ("bread", 16), ("flint", 6), *(("stone", 64),) * 27],
                         blocks={chest: "chest"})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        planner = RulePlanner(min_verified="offline")
        for _ in range(2):
            decision = planner.choose_proactive_survival(state)
            self.assertEqual((decision.skill.name, decision.skill.args["mode"]), ("manage_camp_chest", "deposit"))
            with self.assertRaisesRegex(Replan, "没有可达开箱站位"):
                drive(decision.skill, ex, state)
        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))
        world.st["pos"] = [3.5, 64, 0.5]
        state.set_status(world.status())
        observe_camp_deposit_access(ex, state)
        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))

        decision = planner.choose_proactive_survival(state)
        self.assertEqual(decision.skill.name, "drop_junk")
        drive(decision.skill, ex, state)
        self.assertEqual(ex.acts, ["drop"] * 4)
        self.assertEqual(state.inventory["empty_slots"], 4)
        self.assertEqual({name: state.count(name) for name in
                          ("iron_ingot", "raw_iron", "iron_pickaxe", "bread", "flint")},
                         {"iron_ingot": 10, "raw_iron": 8, "iron_pickaxe": 1, "bread": 16, "flint": 6})

        world.blocks[chest] = "trapped_chest"
        with patch("mcagent.skills.camp_access.monotonic", return_value=1e12):
            observe_camp_deposit_access(ex, state)
        decision = planner.choose_proactive_survival(state)
        self.assertEqual((decision.skill.name, decision.skill.args["mode"]), ("manage_camp_chest", "deposit"))

    def test_deposit_timeout_fuses_after_two_attempts_and_world_generation_wakes_it(self):
        chest = (1, 64, 0)
        world = BagWorld([("iron_ingot", 10)], blocks={chest: "chest"})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        skill = ManageCampChest(mode="deposit")
        with patch.object(world, "window_view", side_effect=ApiError("window_timeout", "open timed out")) as view:
            for _ in range(2):
                self.assertTrue(skill.can_start(state))
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(skill, ex, state)
            self.assertFalse(skill.can_start(state))
            self.assertEqual(view.call_count, 2)
        state.set_status({**world.status(), "dimension": "the_nether"})
        state.set_status(world.status())
        self.assertTrue(skill.can_start(state))

    def test_failed_landing_fuses_only_that_container(self):
        chest, other = (6, 64, 0), (0, 64, 2)
        world = CampGridWorld(items={"iron_ingot": 10}, blocks={chest: "chest", (5, 63, 0): "stone"})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(chest, chest=chest)
        skill = ManageCampChest(mode="deposit")
        with patch("mcagent.skills.camp_base._grounded", return_value=False):
            for _ in range(2):
                world.st["pos"] = [0.5, 64, 0.5]
                state.set_status(world.status())
                with self.assertRaisesRegex(Replan, "未确认安全落地"):
                    drive(skill, ex, state)
        self.assertFalse(skill.can_start(state))
        world.st["pos"] = [0.5, 64, 0.5]
        state.set_status(world.status())
        world.blocks[other] = "chest"
        world.containers[other] = {}
        memo.set_camp(chest, chests={"bulk": other})
        world.calls.clear()
        drive(skill, ex, state)
        self.assertEqual(world.containers[other], {"iron_ingot": 6})
        self.assertEqual({tuple(args["target"]["pos"]) for op, args in world.calls if op == "window_view"}, {other})

    def test_successful_deposit_breaks_the_failure_streak(self):
        chest = (1, 64, 0)
        world = CampGridWorld(items={"iron_ingot": 10}, blocks={chest: "chest"}, containers={chest: {}})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        skill = ManageCampChest(mode="deposit")
        for i in range(3):
            with patch.object(world, "window_view", side_effect=ApiError("window_timeout", "open timed out")):
                self.assertTrue(skill.can_start(state))
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(skill, ex, state)
            if i == 0:
                drive(skill, ex, state)
                self.assertEqual(world.containers[chest]["iron_ingot"], 6)
                world.items["iron_ingot"] = 10
                state.set_inventory(world.inventory())
        self.assertFalse(skill.can_start(state))
