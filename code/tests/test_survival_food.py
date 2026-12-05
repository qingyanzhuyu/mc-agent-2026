"""Regressions for bounded hunting, emergency forage and first iron."""
from __future__ import annotations

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.night_prep import choose_day_food, daytime_food_shortage
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make, nav
from mcagent.skills.base import failure, rec
from mcagent.skills.combat_control import ChaseResult
from mcagent.skills.field import place_block
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.survival_food import (
    _FOOD_LANDMARK_KEY, FoodSourceBlocked, FoodSourceWait, GatherFood, cooked_food_restore, effective_food_restore,
)
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.workstations import TempStationUnavailable
from mcagent.skills.world_memo import memo_for
from test_food_fallback_sources import ProvisionWorld, ShoreKelpWorld
from test_sprint1_survival_food import FoodWorld, _animal


class BreedFlockSearchTests(unittest.TestCase):
    def test_all_empty_stops_after_three_clusters_and_leaves_unvisited_flock(self):
        anchors = [(x, 64, 0) for x in (8, 18, 28, 39)]
        alias = (9, 64, 0)
        world = FoodWorld(items={"hay_block": 1}, blocks={(x, 63, 0): "stone" for x in range(40)}, bred=False)
        ex, state = world.session()
        memo = memo_for(state)
        for anchor in anchors:
            memo.record_landmark("sheep_flock", anchor)
        memo.record_landmark("sheep", alias)
        scans = []
        get_entities = world.get_entities

        def observe(**kwargs):
            scans.append(world.st["pos"][0])
            return get_entities(**kwargs)

        with patch.object(world, "get_entities", side_effect=observe):
            with self.assertRaises(EnvBlocked) as stopped:
                drive(make("breed_animal", {"animal": "sheep"}), ex, state)
        self.assertEqual(stopped.exception.missing_predicate, "reachable_pair:sheep")

        self.assertEqual(scans, [0.5, 8.5, 8.5, 18.5, 18.5, 28.5, 28.5])
        self.assertEqual(memo.landmarks("sheep_flock"), [anchors[-1]])
        self.assertNotIn(alias, memo.landmarks("sheep"))
        self.assertEqual(ex.acts, ["move_to"] * 3)
        self.assertEqual(state.count("hay_block"), 1)

    def test_unready_second_scan_does_not_remove_the_flock(self):
        anchor = (8, 64, 0)
        world = FoodWorld(items={"wheat": 2}, bred=False)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("sheep_flock", anchor)

        with patch.object(world, "get_entities",
                          side_effect=[{"entities": []}, {"entities": []}, ApiError("not_ready")]):
            with self.assertRaisesRegex(Replan, "not_ready"):
                drive(make("breed_animal", {"animal": "sheep"}), ex, state)
        self.assertEqual(memo.landmarks("sheep_flock"), [anchor])
        self.assertFalse(memo.is_blocked(anchor, category="landmark"))


class StackedFoodWorld(FoodWorld):
    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        stacks = [
            {"name": item, "count": min(64, total - offset)}
            for item, total in self.items.items() for offset in range(0, total, 64)
        ]
        inv["items"] = [dict(stack, slot=i) for i, stack in enumerate(stacks)]
        inv["empty_slots"] = 36 - len(stacks)
        return inv

    def drop(self, item, count=1, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self.items[item] -= count
        return {"inventory": self.inventory()}


class FullBreadWorld(StackedFoodWorld):
    def craft(self, item, count=1, *, stop_on=None):
        inv = self.inventory()
        if item == "bread" and inv["empty_slots"] == 0 and not self.items.get("bread"):
            self.calls.append(("craft", {"item": item, "count": count}))
            raise ApiError("inventory_full", "no room for bread", {"gained": 0, "empty_slots": 0})
        return super().craft(item, count, stop_on=stop_on)


class MovingCowWorld(FoodWorld):
    def __init__(self, *flee_positions, timeout=False):
        super().__init__(
            items={"stone_sword": 1},
            entities=[_animal("cow", 1, (5.5, 64, 0.5))],
            blocks={(28, 63, 0): "grass_block"},
        )
        self.hops = []
        self.flee_positions = iter(flee_positions)
        self.timeout = timeout

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        if self.entities and self.entities[0]["id"] == 1 and pos == self.entities[0]["pos"]:
            self.hops.append((pos, entity_id, rng, timeout))
            if self.timeout:
                self.entities[1]["pos"] = [1.5, 64, 0.5]
                raise ApiError("network", "read timed out") from ReadTimeout()
            if (new_pos := next(self.flee_positions, None)) is not None:
                self.entities[0]["pos"] = new_pos
        return super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)


class TestFurnacePlacement(unittest.TestCase):
    def test_unconfirmed_cover_dig_recovers_before_placing_furnace(self):
        pos = (1, 64, 0)
        for cleared in (False, True):
            with self.subTest(cleared=cleared):
                world = FoodWorld(pos=(0.25, 64, 0.5), blocks={pos: "leaf_litter"}, items={"furnace": 1})
                ex, state = world.session()
                dig = world.dig
                first = True

                def dig_with_first_miss(target, collect=True, *, stop_on=None):
                    nonlocal first
                    if first:
                        first = False
                        if cleared:
                            dig(target, collect, stop_on=stop_on)
                        raise ApiError("dig_unconfirmed", extra={"ping_ms": 2076})
                    return dig(target, collect, stop_on=stop_on)

                with patch.object(world, "dig", side_effect=dig_with_first_miss):
                    drive(place_block(ex, state, "furnace", pos), ex)

                self.assertEqual(world.blocks[pos], "furnace")
                self.assertNotIn("leaf_litter", world.items)
                self.assertEqual(ex.acts, ["dig", "place"] if cleared else ["dig", "move_to", "dig", "place"])

    def test_unconfirmed_cover_dig_does_not_retry_after_target_replacement(self):
        pos = (1, 64, 0)
        world = FoodWorld(blocks={pos: "leaf_litter"}, items={"furnace": 1})
        ex, state = world.session()

        def replace_cover_during_dig(*args, **kwargs):
            world.blocks[pos] = "crafting_table"
            raise ApiError("dig_unconfirmed")

        with patch.object(world, "dig", side_effect=replace_cover_during_dig), self.assertRaises(Replan):
            drive(place_block(ex, state, "furnace", pos), ex)

        self.assertEqual(world.blocks[pos], "crafting_table")
        self.assertEqual(ex.acts, ["dig"])

    def test_remembered_furnace_timeout_after_moving_defers_cooking(self):
        furnace = (12, 60, 0)
        world = FoodWorld(
            items={"beef": 1, "coal": 1, "furnace": 1}, blocks={furnace: "furnace"},
            is_day=False, time_of_day=15000,
        )
        ex, state = world.session()
        memo_for(state).record_station("furnace", furnace, dimension="overworld")
        planner = RulePlanner(min_verified="offline")
        planner.completed_advancements.add("minecraft:story/smelt_iron")
        cook = planner.choose_proactive_survival(state).skill
        self.assertEqual(cook.name, "gather_food")
        self.assertTrue(cook.args["cook"])
        self.assertFalse(cook.args["hunt"])

        def timeout_after_moving(*args, **kwargs):
            world.st.update(pos=[3.5, 64, 0.5], on_ground=False, in_water=True)
            raise ApiError("timeout", extra={"pos": world.st["pos"]})

        with (patch.object(world, "move_to", side_effect=timeout_after_moving) as move,
              self.assertRaisesRegex(EnvBlocked, "当前站位不适合") as blocked):
            drive(cook, ex, state)
        move.assert_called_once()
        self.assertEqual(blocked.exception.wake_on, "cell_or_inventory_changed")
        self.assertNotIn("place", ex.acts)
        planner.record_environment_block(cook, blocked.exception, state)
        self.assertIs(planner.environment_block(cook.attempted_scope), blocked.exception)

        # Landing in the same cell removes the stance guard, not the cook-site backoff.
        world.st.update(on_ground=True, in_water=False)
        state.set_status(world.status())
        self.assertFalse(cook.can_start(state))
        next_pick = planner.choose_proactive_survival(state)
        self.assertTrue(next_pick is None or next_pick.skill.name != "gather_food")

        # A different cell wakes cooking, but neither the memo nor a fresh scan may
        # send the bot back to the same furnace during its dimension-scoped backoff.
        world.st.update(pos=[4.5, 64, 0.5])
        state.set_status(world.status())
        planner.refresh_environment_blocks(state)
        retry = planner.choose_proactive_survival(state).skill
        self.assertEqual(retry.name, "gather_food")
        with patch("time.sleep"):
            drive(retry, ex, state)
        self.assertEqual(ex.acts.count("move_to"), 1)
        self.assertEqual(state.count("cooked_beef"), 1)

    def test_nearby_hostile_does_not_cool_the_cook_site(self):
        world = FoodWorld(items={"beef": 1, "coal": 1, "furnace": 1})
        ex, state = world.session()
        cook = GatherFood(cook=True, hunt=False)
        world.st["nearest_hostile"] = {"name": "zombie", "dist": 2.0}
        with self.assertRaises(TempStationUnavailable) as blocked:
            drive(cook, ex, state)
        self.assertTrue(blocked.exception.nearby_hostile)
        self.assertNotIn("place", ex.acts)
        del world.st["nearest_hostile"]
        state.set_status(world.status())
        self.assertTrue(cook.can_start(state))

    def test_blocked_furnace_allows_hunt_but_defers_same_site_cook_only(self):
        world = FoodWorld(
            items={"coal": 1, "furnace": 1, "stone_sword": 1, "white_wool": 3},
            entities=[_animal("chicken", 1, (2.5, 64, 0.5))],
        )
        ex, state = world.session()
        now = 100.0
        hunt = CampaignPlanner(mode="focus", focus_skill="gather_food",
                               focus_args={"target_restore": 16, "cook": True, "hunt": True}, clock=lambda: now)
        cook = CampaignPlanner(mode="focus", focus_skill="gather_food",
                               focus_args={"target_restore": 16, "cook": True, "hunt": False}, clock=lambda: now)
        skill = hunt.select(state, []).skill
        self.assertIsInstance(skill, GatherFood)

        with patch.object(voxel_cache_for(state), "_clock", new=lambda: now):
            with patch.object(world, "place", side_effect=ApiError("blocked_by_self")):
                with self.assertRaises(EnvBlocked) as caught:
                    drive(skill, ex, state)
            self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
            self.assertEqual(state.count("chicken"), 1)
            self.assertEqual(state.count("cooked_chicken"), 0)
            self.assertIsInstance(hunt.select(state, []).skill, GatherFood)
            self.assertIsNone(cook.select(state, []).skill)

            world.blocks[(2, 64, 0)] = "furnace"
            now += 15.0
            retry = cook.select(state, []).skill
            self.assertIsInstance(retry, GatherFood)
            with patch("time.sleep"):
                drive(retry, ex, state)
            self.assertEqual(state.count("cooked_chicken"), 1)

    def test_blocked_furnace_still_allows_daytime_hunt_with_enough_raw_stock(self):
        world = FoodWorld(
            items={"mutton": 3, "coal": 1, "furnace": 1, "stone_sword": 1, "white_wool": 3},
            entities=[_animal("cow", 1, (2.5, 64, 0.5))],
        )
        ex, state = world.session()
        skill = GatherFood(target_restore=16, cook=True, hunt=True)
        self.assertTrue(skill.can_start(state))

        with patch.object(world, "place", side_effect=ApiError("blocked_by_self")):
            with self.assertRaisesRegex(EnvBlocked, "临时 furnace") as caught:
                drive(skill, ex, state)
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")

        self.assertEqual(state.count("beef"), 2)

    def test_direct_food_gain_still_completes_when_hunted_meat_cannot_be_cooked(self):
        world = FoodWorld(
            items={"coal": 1, "stone_sword": 1, "white_wool": 3},
            blocks={(-2, 64, 0): "sweet_berry_bush"},
            block_props={(-2, 64, 0): {"age": 3}},
            entities=[_animal("chicken", 1, (2.5, 64, 0.5))],
        )
        ex, state = world.session()
        skill = GatherFood(target_restore=16, cook=True, hunt=True)

        drive(skill, ex, state)

        self.assertEqual(state.count("chicken"), 1)
        self.assertEqual(state.count("sweet_berries"), 3)
        self.assertEqual(skill.verify_done(state), "")

    def test_mixed_gather_cooks_its_new_hunt_before_completing(self):
        world = FoodWorld(
            items={"coal": 1, "stone_sword": 1, "white_wool": 3},
            blocks={(-2, 64, 0): "furnace"},
            entities=[_animal("chicken", 1, (2.5, 64, 0.5))],
        )
        ex, state = world.session()

        with patch("time.sleep"):
            drive(GatherFood(target_restore=16, cook=True, hunt=True), ex, state)

        self.assertEqual(state.count("chicken"), 0)
        self.assertEqual(state.count("cooked_chicken"), 1)


class CookingFurnaceWorld(FoodWorld):
    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        return {**inv, "empty_slots": 36 - len(inv["items"])}


class TestCookingOutput(unittest.TestCase):
    def test_takes_unleased_furnace_output_even_though_input_and_fuel_are_empty(self):
        pos = (2, 64, 0)
        world = FoodWorld(blocks={pos: "furnace"}, items={"mutton": 1, "coal": 1})
        world.furnace["output"] = [{"name": "cooked_beef", "count": 1}]
        ex, state = world.session()
        skill = GatherFood(target_cooked=1, cook=True, hunt=False)
        self.assertTrue(skill.can_start(state))
        self.assertIsNone(lease_book_for(state).get_lease(pos))

        drive(skill, ex, state)

        actions = [req for op, req in world.calls if op == "window_act"]
        self.assertEqual(actions, [{
            "target": {"pos": list(pos)},
            "ops": [{"op": "take", "from": "output", "item": "cooked_beef", "count": 1}],
        }])
        self.assertEqual(state.count("cooked_beef"), 1)
        self.assertEqual(skill.verify_done(state), "")

    def test_collects_other_cooked_food_before_loading_only_if_still_needed(self):
        for target, expected_input in ((16, []), (32, [{"name": "mutton", "count": 1}])):
            with self.subTest(target=target):
                world = FoodWorld(items={"mutton": 1, "oak_planks": 1},
                                  blocks={(2, 64, 0): "furnace"}, delayed_furnace=True)
                world.furnace["output"] = [{"name": "minecraft:cooked_porkchop", "count": 3}]
                ex, state = world.session()

                with patch("mcagent.skills.survival_food.card_hit") as hit, patch("time.sleep"):
                    drive(GatherFood(hunt=False, target_restore=target), ex, state)

                self.assertEqual(state.count("cooked_porkchop"), 3)
                self.assertEqual(world.furnace["output"], [])
                self.assertEqual(world.furnace["input"], expected_input)
                self.assertEqual(state.count("mutton"), 0 if expected_input else 1)
                first_ops = next(req["ops"] for op, req in world.calls if op == "window_act")
                self.assertEqual(first_ops, [{"op": "take", "from": "output", "item": "cooked_porkchop", "count": 3}])
                self.assertIn("C-779", [call.args[0] for call in hit.call_args_list])

    def test_reclaims_cold_registered_furnace_after_taking_last_food(self):
        pos, neighbor = (2, 64, 0), (2, 64, 1)
        for pickup in ("unleased", "ready_lease", "other_food"):
            with self.subTest(pickup=pickup):
                world = CookingFurnaceWorld(
                    blocks={pos: "furnace", neighbor: "smoker"}, items={"mutton": 1, "coal": 1, "stone_pickaxe": 1},
                )
                cooked = "cooked_beef" if pickup == "other_food" else "cooked_mutton"
                world.furnace["output"] = [{"name": cooked, "count": 1}]
                ex, state = world.session()
                memo, book = memo_for(state), lease_book_for(state)
                memo.record_station("furnace", pos, scope="field")
                memo.record_station("smoker", neighbor, scope="field")
                neighbor_lease = book.register_lease(
                    neighbor, station_kind="smoker", input_item="beef", count=1, consumer="gather_food",
                    ready_at=float("inf"),
                )
                memo.record_station("furnace", pos, dimension="the_nether", scope="field")
                if pickup == "ready_lease":
                    book.register_lease(pos, input_item="mutton", count=1, consumer="gather_food", ready_at=0)

                steps = drive(GatherFood(target_cooked=1, cook=True, hunt=False), ex, state)

                self.assertEqual([step["pos"] for step in steps if step["op"] == "dig"], [list(pos)])
                self.assertNotIn("equip", ex.acts)
                self.assertNotIn(pos, world.blocks)
                self.assertEqual(state.count(cooked), 1)
                self.assertEqual(state.count("furnace"), 1)
                self.assertIsNone(book.get_lease(pos))
                self.assertEqual(memo.stations("furnace"), [neighbor])
                self.assertIs(book.get_lease(neighbor), neighbor_lease)
                self.assertEqual(memo.stations("furnace", dimension="the_nether"), [pos])

    def test_preserves_camp_burning_or_newly_leased_food_furnace(self):
        pos = (2, 64, 0)
        for guard in ("camp", "burning", "active_lease"):
            with self.subTest(guard=guard):
                world = CookingFurnaceWorld(
                    blocks={pos: "furnace"}, items={"mutton": 1, "coal": 1, "stone_pickaxe": 1},
                )
                world.furnace["output"] = [{"name": "cooked_mutton", "count": 1}]
                ex, state = world.session()
                memo, book = memo_for(state), lease_book_for(state)
                memo.record_station("furnace", pos, scope="camp" if guard == "camp" else "field")
                open_window = world.window_view
                replacement = None

                def window_view(target, **kwargs):
                    nonlocal replacement
                    view = open_window(target, **kwargs)
                    if guard == "burning":
                        view["info"]["burning"] = True
                    if guard == "active_lease" and not view["sections"]["output"] and replacement is None:
                        replacement = book.register_lease(pos, input_item="raw_iron", count=1)
                    return view

                with patch.object(world, "window_view", side_effect=window_view):
                    drive(GatherFood(target_cooked=1, cook=True, hunt=False), ex, state)

                self.assertEqual(state.count("cooked_mutton"), 1)
                self.assertNotIn("dig", ex.acts)
                self.assertEqual(world.blocks[pos], "furnace")
                self.assertEqual(memo.stations("furnace"), [pos])
                if guard == "active_lease":
                    self.assertIsNotNone(replacement)
                    self.assertIs(book.get_lease(pos), replacement)

    def test_leaves_nonfood_output_untouched(self):
        world = FoodWorld(items={"mutton": 1, "oak_planks": 1}, blocks={(2, 64, 0): "furnace"})
        world.furnace["output"] = [{"name": "iron_ingot", "count": 3}]
        ex, state = world.session()

        with self.assertRaises(EnvBlocked):
            drive(GatherFood(hunt=False, target_restore=16), ex, state)

        self.assertEqual(world.furnace["output"], [{"name": "iron_ingot", "count": 3}])
        self.assertFalse(any(op == "window_act" for op, _ in world.calls))

    def test_skips_loading_when_cooked_output_will_not_fit(self):
        world = FoodWorld(items={"mutton": 1, "oak_planks": 1}, blocks={(2, 64, 0): "furnace"})
        world.furnace["output"] = [{"name": "cooked_porkchop", "count": 3}]
        ex, state = world.session()

        with patch.object(world, "window_act", side_effect=ApiError("inventory_full")) as act:
            with self.assertRaises(EnvBlocked):
                drive(GatherFood(hunt=False, target_restore=16), ex, state)

        act.assert_called_once_with(
            {"pos": [2, 64, 0]}, [{"op": "take", "from": "output", "item": "cooked_porkchop", "count": 3}],
            stop_on=None,
        )
        self.assertEqual(world.furnace["output"], [{"name": "cooked_porkchop", "count": 3}])
        self.assertEqual(world.furnace["input"], [])

    def test_takes_smoker_output_without_touching_occupied_input(self):
        class SmokerWorld(FoodWorld):
            def window_view(self, target, *, stop_on=None):
                view = super().window_view(target, stop_on=stop_on)
                view["window"] = "smoker"
                return view

        pos = (2, 64, 0)
        world = SmokerWorld(blocks={pos: "smoker"}, items={"mutton": 1, "coal": 1})
        world.furnace["input"] = [{"name": "chicken", "count": 1}]
        world.furnace["output"] = [{"name": "cooked_beef", "count": 1}]
        ex, state = world.session()
        skill = GatherFood(target_cooked=2, cook=True, hunt=False)
        self.assertTrue(skill.can_start(state))

        drive(skill, ex, state)

        actions = [req for op, req in world.calls if op == "window_act"]
        self.assertEqual(actions, [{
            "target": {"pos": list(pos)},
            "ops": [{"op": "take", "from": "output", "item": "cooked_beef", "count": 1}],
        }])
        self.assertEqual(world.furnace, {
            "input": [{"name": "chicken", "count": 1}], "fuel": [], "output": [],
        })
        self.assertEqual(state.count("cooked_beef"), 1)
        self.assertEqual(skill.verify_done(state), "")  # A verified pickup counts even below target.

    def test_window_receipt_alone_does_not_count_as_pickup(self):
        world = FoodWorld(blocks={(2, 64, 0): "furnace"}, items={"mutton": 1, "coal": 1})
        world.furnace["output"] = [{"name": "cooked_beef", "count": 1}]
        ex, state = world.session()
        skill = GatherFood(target_cooked=2, cook=True, hunt=False)
        receipt = {
            "done": [{"op": "take", "from": "output", "took": {"cooked_beef": 1}}],
            "window": {"window": "furnace", "sections": {"input": [], "fuel": [], "output": []}},
        }

        with patch.object(world, "window_act", return_value=receipt), patch("mcagent.skills.windows.sleep"):
            with self.assertRaisesRegex(Replan, "背包未确认收到"):
                drive(skill, ex, state)

        self.assertEqual(state.count("cooked_beef"), 0)
        self.assertNotEqual(skill.verify_done(state), "")


class TestFoodStationApproach(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.enterContext(patch("mcagent.skills.survival_food.monotonic", new=lambda: self.now))

    def blocked_station(self, kind, items):
        pos = (8, 64, 0)  # Outside interaction reach, inside both memo and fresh scan range.
        world = FoodWorld(blocks={pos: kind}, items=items)
        ex, state = world.session()
        memo_for(state).record_station(kind, pos, dimension="overworld")
        self.enterContext(patch.object(voxel_cache_for(state), "_clock", new=lambda: self.now))

        def timeout_move(*args, timeout, **kwargs):
            self.now += timeout
            raise ApiError("timeout", "station approach timed out")

        move = self.enterContext(patch.object(world, "move_to", side_effect=timeout_move))
        return ex, state, move

    def test_cook_skips_timed_out_memo_furnace_until_cooldown_expires(self):
        ex, state, move = self.blocked_station("furnace", {"beef": 1, "coal": 1})
        for delay, expected_calls in ((0, 1), (179.0, 1), (1.0, 2)):
            self.now += delay
            with self.assertRaises(EnvBlocked):
                drive(GatherFood(cook=True, hunt=False), ex, state)
            self.assertEqual(move.call_count, expected_calls)

    def test_bread_retries_when_budget_cut_off_move_then_cools_full_timeout(self):
        ex, state, move = self.blocked_station("crafting_table", {"wheat": 3})

        drive(GatherFood()._craft_hay(ex, state, deadline=self.now + 2.0), ex)
        drive(GatherFood()._craft_hay(ex, state, deadline=self.now + 20.0), ex)
        drive(GatherFood()._craft_hay(ex, state, deadline=self.now + 20.0), ex)

        self.assertEqual([call.kwargs["timeout"] for call in move.call_args_list], [2.0, 5.0])


class TestStaticHunting(unittest.TestCase):
    def test_refreshes_moving_prey_and_uses_two_short_coordinate_moves(self):
        world = MovingCowWorld([10.5, 64, 0.5])
        ex, state = world.session()
        drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual(world.hops, [([5.5, 64, 0.5], None, 1, 6.0), ([10.5, 64, 0.5], None, 1, 6.0)])
        self.assertEqual([req["chase"] for op, req in world.calls if op == "attack"], [False])
        self.assertEqual(state.count("beef"), 2)

    def test_does_not_chase_again_after_scanning_from_new_clearing(self):
        world = MovingCowWorld([10.5, 64, 0.5], [15.5, 64, 0.5])
        world.st["food"] = 17
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual([pos for pos, *_ in world.hops], [[5.5, 64, 0.5], [10.5, 64, 0.5]])
        self.assertEqual(state.pos, [28.5, 64, 0.5])
        self.assertNotIn("attack", ex.acts)

    def test_exhausted_coordinate_chase_cools_the_same_prey_for_sixty_seconds(self):
        for flee, moves in (([[8.5, 64, 0.5]], 1), ([[10.5, 64, 0.5], [15.5, 64, 0.5]], 2)):
            with self.subTest(flee=flee):
                world = MovingCowWorld()
                ex, state = world.session()
                with patch("mcagent.skills.survival_food.monotonic") as clock:
                    for now, expected in ((100.0, moves), (159.99, 0), (160.0, moves)):
                        clock.return_value = now
                        world.st["pos"] = [0.5, 64, 0.5]
                        world.entities[0]["pos"] = [5.5, 64, 0.5]
                        world.flee_positions = iter(flee)
                        world.hops.clear()
                        with self.assertRaises(EnvBlocked):
                            drive(GatherFood(target_restore=4, cook=False), ex, state)
                        self.assertEqual(len(world.hops), expected)
                self.assertNotIn("attack", ex.acts)

    def test_read_timeout_stops_once_and_skips_to_other_prey(self):
        world = MovingCowWorld(timeout=True)
        world.entities.append(_animal("pig", 2, (6.5, 64, 0.5)))
        ex, state = world.session()
        drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual(world.hops, [([5.5, 64, 0.5], None, 1, 6.0)])
        self.assertEqual([op for op, _ in world.calls].count("stop"), 1)
        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [2])
        self.assertEqual(state.count("porkchop"), 2)

    def test_approaches_prey_at_1_9_before_stationary_attack(self):
        world = MovingCowWorld()
        world.entities[0]["pos"] = [2.4, 64, 0.5]
        ex, state = world.session()

        steps = drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

        self.assertEqual([s["op"] for s in steps if s["op"] in ("move_to", "attack")][:2],
                         ["move_to", "attack"])
        self.assertEqual(world.hops, [([2.4, 64, 0.5], None, 1, 6.0)])
        self.assertEqual(state.count("beef"), 2)

    def test_two_stationary_zero_hit_attacks_end_hunt_before_third_prey(self):
        class WhiffWorld(FoodWorld):
            def attack(self, entity_id, timeout_ms=20000, **kwargs):
                self.calls.append(("attack", {"entity_id": entity_id}))
                return {"killed": False, "hits": 0}

        world = WhiffWorld(entities=[_animal("cow", i, (x, 64, 0.5))
                                    for i, x in enumerate((1.0, 1.5, 2.0), 1)])
        ex, state = world.session()

        with self.assertRaisesRegex(EnvBlocked, "连续两次追击失败"):
            drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [1, 2])


class TestControlHunting(unittest.TestCase):
    def test_stationary_unhurt_prey_stops_at_six_swings_and_is_skipped_next_run(self):
        for weapon in ("iron_sword", None):
            with self.subTest(weapon=weapon):
                world = FoodWorld(
                    items={weapon: 1} if weapon else {}, entities=[_animal("cow", 1, (1.0, 64, 0.5))],
                )
                ex, state = world.session()
                strikes = []

                def strike(**request):
                    self.assertEqual(request["hit"], 1)
                    eid = 2 if request["yaw"] == 0 else 1  # Pig is north; cow is east.
                    strikes.append(eid)
                    if eid == 2:
                        world.attack(eid, chase=False)
                    return {"hits": [{"entity": {"id": eid}}], "moved": 0}

                args = {"target_restore": 4, "cook": False}
                with (patch.object(world, "control", create=True, side_effect=strike),
                      patch("mcagent.skills.combat_control.swing_cooldown_s", return_value=0)):
                    with self.assertRaisesRegex(EnvBlocked, "附近未找到可获取"):
                        drive(make("gather_food", args), ex, state)
                    self.assertEqual(strikes, [1] * 6)
                    self.assertEqual(world.entities[0]["health"], 10)
                    world.entities.append(_animal("pig", 2, (0.5, 64, -0.5)))
                    steps = drive(make("gather_food", args), ex, state)

                self.assertEqual([step["entity_id"] for step in steps if step["op"] == "control"], [2])
                self.assertEqual(state.count("porkchop"), 2)

    def test_damage_progress_respects_weapon_budget_and_final_swing_can_kill(self):
        for weapon, limit, damage, reason in (
            ("iron_sword", 6, 0.25, "max_swings"),
            ("stone_axe", 10, 0.25, "max_swings"),
            (None, 10, 1, "dead"),
        ):
            with self.subTest(weapon=weapon, reason=reason):
                world = FoodWorld(
                    items={weapon: 1} if weapon else {}, entities=[_animal("cow", 1, (1.0, 64, 0.5))],
                )
                ex, state = world.session()

                def strike(**request):
                    self.assertEqual(request["hit"], 1)
                    world.entities[0]["health"] -= damage
                    return {"hits": [{"entity": {"id": 1}}], "moved": 0}

                with (patch.object(world, "control", create=True, side_effect=strike) as control,
                      patch("mcagent.skills.combat_control.swing_cooldown_s", return_value=0)):
                    steps = drive(GatherFood(cook=False)._hunt_single_animal(
                        ex, state, 1, 0, time.monotonic() + 10,
                    ), ex)

                self.assertEqual(control.call_count, limit)
                self.assertEqual(steps[-1]["reason"], reason)

    def test_timed_out_coordinate_hop_only_retries_if_it_closed_the_gap(self):
        for landed_x, caught in ((26.5, True), (3.0, False)):
            with self.subTest(landed_x=landed_x):
                prey = _animal("cow", 1, (40.5, 64, 0.5))
                world = FoodWorld(
                    items={"stone_sword": 1}, entities=[prey],
                    blocks={(x, 63, 0): "grass_block" for x in range(26, 42)},
                )
                ex, state = world.session()
                move = world.move_to
                hops = []
                now = time.monotonic()

                def move_to(*args, pos=None, timeout=None, **kwargs):
                    nonlocal now
                    if pos == prey["pos"] and any(e["id"] == prey["id"] for e in world.entities):
                        hops.append(timeout)
                        if len(hops) == 1 or not caught:
                            now += timeout
                            world.st["pos"] = [landed_x, 64, 0.5]
                            raise ApiError("timeout", "coordinate chase timed out")
                        pos = [39.5, 64, 0.5]
                    return move(*args, pos=pos, timeout=timeout, **kwargs)

                def strike(**request):
                    self.assertEqual(request["hit"], 1)
                    self.assertEqual(world.st["pos"], [39.5, 64, 0.5])
                    world.attack(1, chase=False)
                    return {"hits": [{"entity": {"id": 1}}]}

                with (patch("mcagent.skills.survival_food.monotonic", new=lambda: now),
                      patch.object(world, "move_to", new=move_to),
                      patch.object(world, "control", create=True, side_effect=strike) as control):
                    if caught:
                        drive(GatherFood(target_restore=4, cook=False), ex, state)
                        self.assertEqual(hops, [10.0, 6.0])
                        self.assertEqual(control.call_count, 1)
                        self.assertEqual(state.count("beef"), 2)
                    else:
                        with self.assertRaises(EnvBlocked):
                            drive(GatherFood(target_restore=4, cook=False), ex, state)
                        self.assertEqual(hops, [10.0])
                        cooldown_end = now + 60
                        for now, expected in ((cooldown_end - 0.01, 1), (cooldown_end, 2)):
                            world.st["pos"] = [0.5, 64, 0.5]
                            with self.assertRaises(EnvBlocked):
                                drive(GatherFood(target_restore=4, cook=False), ex, state)
                            self.assertEqual(len(hops), expected)
                        control.assert_not_called()

    def test_unstable_first_prey_is_skipped_after_landing_and_second_is_collected(self):
        world = FoodWorld(health=9, food=12, entities=[
            _animal("cow", 1, (1.0, 64, 0.5)), _animal("pig", 2, (1.5, 64, 0.5)),
        ])
        ex, state = world.session()
        pursued = []

        def chase(ex, state, eid, **_):
            pursued.append(eid)
            if eid == 1:
                world.st.update(on_ground=False, in_water=True, submerged=False)
                state.set_status(world.status())
                return ChaseResult(reason="unsafe_stance")
            self.assertTrue(state.snapshot()["on_ground"])
            self.assertFalse(state.snapshot()["in_water"])
            receipt = ex.attack(eid, chase=False)
            yield rec("attack", receipt, entity_id=eid)
            return ChaseResult(reason="dead", hits=receipt["hits"])

        def land(_):
            world.st.update(on_ground=True, in_water=False)

        with (patch("mcagent.skills.survival_food.control_available", return_value=True),
              patch("mcagent.skills.survival_food.control_chase_and_strike", new=chase),
              patch("mcagent.skills.survival_food.time.sleep", side_effect=land)):
            drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

        self.assertEqual(pursued, [1, 2])
        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [2])
        self.assertEqual(state.count("porkchop"), 2)

    def test_abandoned_prey_is_not_pursued_again_until_cooldown_expires(self):
        class BlockedHopWorld(FoodWorld):
            def move_to(self, *args, **kwargs):
                raise ApiError("path_not_found", "blocked fallback hop")

        for reason, move_steps in (("unsafe_stance", 0), ("blocked", 0), ("blocked", 1),
                                   ("sidestep_failed", 0), ("out_of_range", 1), ("budget", 0)):
            with self.subTest(reason=reason, move_steps=move_steps):
                world = BlockedHopWorld(entities=[_animal("cow", 1)])
                ex, state = world.session()
                pursued = []

                def chase(ex, state, eid, **_):
                    pursued.append(eid)
                    yield rec("stub_chase")
                    target = world.entities[0]
                    if reason == "out_of_range":
                        target = {**target, "pos": [12.5, 64, 0.5]}
                    return ChaseResult(reason=reason, target=target, move_steps=move_steps)

                args = {"target_restore": 4, "cook": False}
                with (patch("mcagent.skills.survival_food.control_available", return_value=True),
                      patch("mcagent.skills.survival_food.control_chase_and_strike", new=chase),
                      patch("mcagent.skills.survival_food.monotonic") as clock):
                    for now, expected in ((100.0, [1]), (159.99, [1]), (160.0, [1, 1])):
                        clock.return_value = now
                        with self.assertRaisesRegex(EnvBlocked, "附近未找到可获取"):
                            drive(make("gather_food", args), ex, state)
                        self.assertEqual(pursued, expected)
                self.assertEqual(ex.acts.count("move_to"), 2 if reason == "blocked" and move_steps == 0 else 0)

    def test_real_danger_during_control_chase_still_aborts_hunting(self):
        for danger in ("hostile_near", "in_lava", "on_fire", "submerged"):
            with self.subTest(danger=danger):
                world = FoodWorld(entities=[
                    _animal("cow", 1, (1.0, 64, 0.5)), _animal("pig", 2, (1.5, 64, 0.5)),
                ])
                ex, state = world.session()
                pursued = []

                def chase(ex, state, eid, **_):
                    pursued.append(eid)
                    if danger != "hostile_near":
                        world.st[danger] = True
                        state.set_status(world.status())
                    yield rec("stub_chase")
                    return ChaseResult(reason="hostile_near" if danger == "hostile_near" else "unsafe_stance")

                with (patch("mcagent.skills.survival_food.control_available", return_value=True),
                      patch("mcagent.skills.survival_food.control_chase_and_strike", new=chase),
                      self.assertRaisesRegex(Replan, "终止狩猎：hostile_near|站位不安全")):
                    drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

                self.assertEqual(pursued, [1])
                self.assertNotIn("attack", ex.acts)


class TestOpportunisticRabbitHunting(unittest.TestCase):
    def test_far_rabbits_are_ignored_and_near_rabbits_yield_to_better_food(self):
        for x, source in ((20.5, None), (20.5, "cow"), (20.5, "berry"), (1.5, "cow"), (1.5, "berry")):
            with self.subTest(x=x, source=source):
                rabbit = _animal("rabbit", 1, (x, 64, 0.5))
                entities = [rabbit]
                if source == "cow":
                    entities.append(_animal("cow", 2, (5.5, 64, 0.5)))
                bush = (0, 64, 2)
                world = FoodWorld(
                    entities=entities, blocks={bush: "sweet_berry_bush"} if source == "berry" else {},
                    block_props={bush: {"age": 3}} if source == "berry" else {},
                    items={"fishing_rod": 1} if source == "berry" else {},
                )
                ex, state = world.session()
                skill = GatherFood(target_restore=16, cook=False)
                if source is None:
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    self.assertNotIn("move_to", ex.acts)
                else:
                    drive(skill, ex, state)
                    self.assertEqual(state.count("beef" if source == "cow" else "sweet_berries"),
                                     2 if source == "cow" else 3)
                self.assertNotIn(rabbit["pos"], [req["pos"] for op, req in world.calls if op == "move_to"])
                self.assertNotIn(1, [req["entity_id"] for op, req in world.calls if op == "attack"])

    def test_near_rabbit_gets_one_approach_then_cools_if_it_escapes(self):
        world = MovingCowWorld()
        world.entities[0]["name"] = "rabbit"
        ex, state = world.session()
        with patch("mcagent.skills.survival_food.monotonic") as clock:
            started = time.monotonic()
            for elapsed, escapes, expected in ((0.0, True, 1), (59.99, False, 0), (60.0, False, 1)):
                clock.return_value = started + elapsed
                world.st["pos"] = [0.5, 64, 0.5]
                world.entities[0]["pos"] = [8.5, 64, 0.5]  # Exact local radius.
                world.flee_positions = iter(([13.5, 64, 0.5],) if escapes else ())
                world.hops.clear()
                skill = GatherFood(target_restore=4, cook=False)
                if elapsed < 60.0:
                    with self.assertRaises(EnvBlocked):
                        drive(skill, ex, state)
                    self.assertNotIn("attack", ex.acts)
                else:
                    drive(skill, ex, state)
                    self.assertEqual(state.count("rabbit"), 1)
                self.assertEqual(len(world.hops), expected)

    def test_near_rabbits_share_one_short_pursuit_budget(self):
        world = MovingCowWorld([9.5, 64, 0.5])
        world.entities[0]["name"] = "rabbit"
        world.entities.append(_animal("rabbit", 2, (7.5, 64, 0.5)))
        ex, state = world.session()
        move_to = world.move_to

        with patch("mcagent.skills.survival_food.monotonic", return_value=100.0) as clock:
            def slow_move(*args, **kwargs):
                result = move_to(*args, **kwargs)
                clock.return_value = 102.5
                return result

            with (patch.object(world, "move_to", side_effect=slow_move), self.assertRaises(EnvBlocked)):
                drive(GatherFood(target_restore=4, cook=False), ex, state)
        self.assertEqual([req["pos"] for op, req in world.calls if op == "move_to"], [[5.5, 64, 0.5]])
        self.assertNotIn("attack", ex.acts)

    def test_no_walk_to_a_remembered_rabbit(self):
        world = FoodWorld(food=17)
        ex, state = world.session()
        memo_for(state).record_landmark("rabbit", (60, 64, 0))
        with self.assertRaises(EnvBlocked):
            drive(GatherFood(target_restore=4, cook=False), ex, state)
        self.assertNotIn("move_to", ex.acts)

    def test_food_wait_wakes_for_new_observation_of_a_nearby_rabbit(self):
        rabbit = _animal("rabbit", 1, (20.5, 64, 0.5))
        world = FoodWorld(entities=[rabbit])
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as blocked:
            drive(GatherFood(target_restore=4, cook=False), ex, state)
        wait = FoodSourceWait.observe(blocked.exception, state, now=0.0, startup=False)
        state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos, 48, ("animal",), [rabbit])
        self.assertFalse(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))
        rabbit["pos"] = [8.5, 64, 0.5]
        state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos, 48, ("animal",), [rabbit])
        self.assertTrue(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))


class TestFoodSourceWait(unittest.TestCase):
    def test_wide_wait_requires_a_48_block_horizontal_move_or_a_two_minute_retry(self):
        for moved, height, elapsed, wakes in (
            (20, 0, 10, False), (47.99, 32, 10, False), (48, 0, 10, True),
            (0, 0, 60, False), (20, 0, 119.99, False), (0, 0, 120, True),
        ):
            with self.subTest(moved=moved, height=height, elapsed=elapsed):
                world = FoodWorld()
                _, state = world.session()
                error = FoodSourceBlocked(
                    "无近场食源", seen_prey=set(), empty_scan=False, retry_local=True,
                    wide=True, local_sources_missing=True,
                )
                wait = FoodSourceWait.observe(error, state, now=0.0, startup=False)
                state.set_status({**world.status(), "pos": [0.5 + moved, 64 + height, 0.5]})
                self.assertEqual(bool(wait.wake_reason(state, state.snapshot(), now=elapsed, read_only=True)), wakes)

    def test_wide_wait_can_wake_early_on_new_nearby_prey_or_forage_materials(self):
        for evidence in ("prey", "materials"):
            with self.subTest(evidence=evidence):
                world = FoodWorld()
                _, state = world.session()
                error = FoodSourceBlocked(
                    "无近场食源", seen_prey=set(), empty_scan=False, retry_local=True,
                    wide=True, local_sources_missing=True,
                )
                wait = FoodSourceWait.observe(error, state, now=0.0, startup=False)
                if evidence == "prey":
                    state.record_entity_observation(
                        state.world_scope(), time.monotonic(), state.pos, 48, ("animal",), [_animal("cow", 1)],
                    )
                else:
                    world.items["wheat_seeds"] = 1
                    state.set_inventory(world.inventory())
                self.assertTrue(wait.wake_reason(state, state.snapshot(), now=10.0, read_only=True))

    def test_wait_filters_new_distant_prey_until_moved_or_aged(self):
        chicken = _animal("chicken", 1, (35.5, 64, 0.5))
        for distance, moved, elapsed, retry_local, wakes in (
            (35, 0, 5, False, False),
            (24.01, 0, 10, False, False),
            (24, 0, 4.99, False, False),
            (24, 0, 5, False, True),
            (35, 15.99, 10, True, False),
            (35, 16, 10, True, True),  # Still far after moving; the local-food timer is not due.
            (35, 0, 89.99, False, False),
            (35, 0, 90, False, True),
        ):
            with self.subTest(distance=distance, moved=moved, elapsed=elapsed):
                world = FoodWorld()
                _, state = world.session()
                error = FoodSourceBlocked("无近场食源", seen_prey=set(), empty_scan=False, retry_local=retry_local)
                wait = FoodSourceWait.observe(error, state, now=0.0, startup=False)
                world.st["pos"][0] += moved
                state.set_status(world.status())
                chicken["pos"][0] = state.pos[0] + distance
                state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos,
                                                48, ("animal",), [chicken])
                self.assertEqual(bool(wait.wake_reason(state, state.snapshot(), now=elapsed, read_only=True)), wakes)

    def test_wait_without_a_failure_position_does_not_count_movement_from_zero(self):
        world = FoodWorld(pos=(32.5, 64, 0.5))
        _, state = world.session()
        status = state.snapshot()
        del state.st["pos"]
        error = FoodSourceBlocked("无近场食源", seen_prey=set(), empty_scan=False)
        wait = FoodSourceWait.observe(error, state, now=0.0, startup=False)
        state.set_status(status)
        chicken = _animal("chicken", 1, (67.5, 64, 0.5))
        state.record_entity_observation(state.world_scope(), time.monotonic(), state.pos, 48, ("animal",), [chicken])
        self.assertFalse(wait.wake_reason(state, status, now=10.0, read_only=True))


class TestDaytimeFoodShortage(unittest.TestCase):
    def test_no_food_lead_only_dispatches_wide_search_when_hungry_or_hurt(self):
        for hp, food, needs_food in ((20, 15, False), (18, 12, False), (14, 15, True), (20, 10, True)):
            with self.subTest(hp=hp, food=food):
                _, state = FoodWorld(health=hp, food=food).session()
                rules = CampaignPlanner().rules
                st = state.snapshot()
                self.assertEqual(daytime_food_shortage(state, st), needs_food)
                self.assertEqual(daytime_food_shortage(state, st, force_wide=True), needs_food)
                decision = choose_day_food(rules, state, st)
                if needs_food:
                    self.assertIsInstance(decision.skill, GatherFood)
                    self.assertTrue(decision.skill.wide_search)
                else:
                    self.assertIsNone(decision)

    def test_observed_prey_dispatches_local_top_up_even_if_prey_then_disappears(self):
        world = FoodWorld(food=15, health=20, items={"stone_sword": 1})
        ex, state = world.session()
        rules = CampaignPlanner().rules
        memo_for(state).record_landmark("cow", (10, 64, 0))
        self.assertIsNone(choose_day_food(rules, state, state.snapshot()))
        state.record_entity_observation(
            state.world_scope(), time.monotonic(), state.pos, 48, ("animal",), [_animal("cow", 1)],
        )
        self.assertTrue(daytime_food_shortage(state, state.snapshot()))
        choice = choose_day_food(rules, state, state.snapshot())
        self.assertIsInstance(choice.skill, GatherFood)
        with self.assertRaises(FoodSourceBlocked):
            drive(choice.skill, ex, state)
        self.assertFalse(any(op == "move_to" or (op in ("get_entities", "find_blocks") and req["radius"] > 48)
                             for op, req in world.calls))

    def test_healthy_without_food_leads_keeps_core_departure(self):
        for skill in ("mine_diamond", "build_and_enter_portal"):
            with self.subTest(skill=skill):
                _, state = FoodWorld(health=20, food=15, items={"iron_pickaxe": 1, "stone_sword": 1}).session()
                planner = CampaignPlanner()
                planned = make(skill, {})
                with patch.object(planner, "_select_skill", return_value=PlanDecision(planned, "llm", "主线")):
                    self.assertIs(planner.select(state, []).skill, planned)


class TestDenseForage(unittest.TestCase):
    def test_eight_hay_blocks_are_collected_before_processing_bread(self):
        pile = {(2, y, z): "hay_block" for y in (64, 65) for z in range(-1, 3)}
        world = FoodWorld(blocks={**pile, (-2, 64, 0): "crafting_table"})
        ex, state = world.session()

        drive(make("gather_food", {"cook": False}), ex, state)

        self.assertEqual({tuple(req["pos"]) for op, req in world.calls if op == "dig"}, pile.keys())
        self.assertGreaterEqual(state.count("bread") * 5, 32)
        self.assertEqual(state.count("hay_block") * 9 + state.count("wheat") + state.count("bread") * 3, 72)

    def test_full_bag_collects_roadside_hay_after_dropping_junk_or_into_existing_stack(self):
        hay = (1, 64, 0)
        for item, count, actions in (
            ("andesite", 8, ["drop", "dig"]),
            ("hay_block", 1, ["dig"]),
        ):
            with self.subTest(item=item):
                world = StackedFoodWorld(blocks={hay: "hay_block"}, items={"stone": 35 * 64, item: count})
                ex, state = world.session()
                memo_for(state).record_seen("structure", "hay_block", hay)
                self.assertEqual(state.inventory["empty_slots"], 0)
                skill = GatherFood(hay_only=True, hunt=False, cook=False)

                self.assertTrue(skill.can_start(state))
                drive(skill, ex, state)

                self.assertEqual(ex.acts, actions)
                self.assertEqual(state.count("hay_block"), 1 + (count if item == "hay_block" else 0))
                self.assertEqual(state.count("andesite"), 0)
                self.assertEqual(state.count("stone"), 35 * 64)

    def test_full_bag_uses_emergency_quota_to_pick_up_roadside_hay(self):
        hay = (1, 64, 0)
        world = StackedFoodWorld(
            blocks={hay: "hay_block"},
            items={"stone": 31 * 64, "dirt": 16, "cobblestone": 63, "raw_copper": 16,
                   "rotten_flesh": 1, "stone_pickaxe": 1},
        )
        ex, state = world.session()
        memo_for(state).record_seen("structure", "hay_block", hay)
        self.assertEqual(state.inventory["empty_slots"], 0)

        drive(GatherFood(hay_only=True, hunt=False, cook=False), ex, state)

        self.assertEqual(ex.acts, ["drop", "dig"])
        self.assertEqual(state.count("hay_block"), 1)
        self.assertEqual(state.count("raw_copper"), 0)
        for item, count in (("dirt", 16), ("cobblestone", 63), ("rotten_flesh", 1), ("stone_pickaxe", 1)):
            self.assertEqual(state.count(item), count)

    def test_hay_and_nether_food_share_full_inventory_hold_until_inventory_changes(self):
        hay = (1, 64, 0)
        for fail_hay_first in (True, False):
            with self.subTest(fail_hay_first=fail_hay_first):
                world = StackedFoodWorld(blocks={hay: "hay_block"}, items={"stone": 35 * 64, "stone_sword": 1})
                ex, state = world.session()
                memo_for(state).record_seen("structure", "hay_block", hay)
                planner = RulePlanner(registry={"gather_food": GatherFood})

                def roadside():
                    plan = planner.choose_proactive_survival(state)
                    return plan.skill if plan else None

                def preflight():
                    return planner._apply_nether_preflight(state, "build_and_enter_portal", {})[0]

                def assert_both_candidates():
                    self.assertTrue(roadside().args["hay_only"])
                    self.assertGreater(preflight().args["target_cooked"], 0)

                assert_both_candidates()
                skill = roadside() if fail_hay_first else preflight()
                with self.assertRaises(EnvBlocked) as raised:
                    drive(skill, ex, state)
                self.assertEqual(raised.exception.missing_predicate, "inventory:space")
                planner.record_environment_block(skill, raised.exception, state)

                planner.refresh_environment_blocks(state)
                self.assertIsNone(roadside())
                self.assertIsNone(preflight())
                self.assertNotIn("dig", ex.acts)
                self.assertNotIn("drop", ex.acts)

                world.items["stone"] -= 64
                state.set_inventory(world.inventory())
                planner.refresh_environment_blocks(state)
                assert_both_candidates()

    def test_full_bag_makes_room_for_ripe_berries(self):
        bush = (1, 64, 0)
        world = StackedFoodWorld(
            blocks={bush: "sweet_berry_bush"}, block_props={bush: {"age": 3}},
            items={"stone": 35 * 64, "andesite": 8},
        )
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)

        drive(GatherFood(target_restore=4, cook=False), ex, state)

        self.assertEqual(ex.acts, ["drop", "interact"])
        self.assertEqual(state.count("sweet_berries"), 3)

    def test_full_bag_clears_junk_and_bakes_bread_at_existing_table(self):
        world = FullBreadWorld(blocks={(1, 64, 0): "crafting_table"},
                               items={"diamond": 34 * 64, "andesite": 8, "wheat": 9}, food=16)
        ex, state = world.session()
        self.assertEqual(state.inventory["empty_slots"], 0)
        skill = GatherFood(target_restore=8)

        drive(skill, ex, state)

        actions = [(op, req["item"]) for op, req in world.calls if op in ("craft", "drop")]
        self.assertEqual(actions, [("craft", "bread"), ("drop", "andesite"),
                                   ("craft", "bread"), ("craft", "bread")])
        self.assertEqual(state.count("bread"), 2)
        self.assertEqual(state.count("diamond"), 34 * 64)
        self.assertEqual(skill.verify_done(state), "")

    def test_full_bag_with_protected_items_waits_for_space_not_raw_hay(self):
        for harvest in (False, True):
            with self.subTest(harvest=harvest):
                blocks = {(1, 64, 0): "crafting_table"}
                items = {"diamond": 35 * 64, "wheat": 9}
                if harvest:
                    blocks[(-1, 64, 0)] = "hay_block"
                    items.update(diamond=34 * 64, hay_block=1)
                world = FullBreadWorld(blocks=blocks, items=items, food=16)
                ex, state = world.session()
                self.assertEqual(state.inventory["empty_slots"], 0)
                skill = GatherFood(target_restore=8)

                with self.assertRaises(EnvBlocked) as blocked:
                    drive(skill, ex, state)

                self.assertEqual((blocked.exception.missing_predicate, blocked.exception.wake_on),
                                 ("inventory:space", "inventory_changed"))
                self.assertEqual([op for op in ex.acts if op in ("drop", "craft")], ["craft"])
                self.assertEqual(state.count("bread"), 0)
                self.assertEqual(state.count("wheat"), 9)
                if harvest:
                    self.assertEqual(state.count("hay_block"), 2)
                    self.assertTrue(skill.verify_done(state))

    def test_near_herd_is_not_cut_short_at_the_normal_food_target(self):
        world = FoodWorld(items={"stone_sword": 1}, entities=[
            _animal("cow", i, (x, 64, 0.5))
            for i, x in enumerate((1.5, 2.5, 3.5, 4.5, 5.5, 14.5), 1)
        ])
        ex, state = world.session()

        drive(make("gather_food", {"cook": False}), ex, state)

        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [1, 2, 3, 4, 5])
        self.assertEqual(state.count("beef"), 10)

    def test_mature_berries_keep_going_past_32_but_stop_at_96(self):
        bushes = {(x, 64, 0) for x in (1, 2, 3)}
        world = FoodWorld(items={"sweet_berries": 45}, blocks=dict.fromkeys(bushes, "sweet_berry_bush"),
                          block_props=dict.fromkeys(bushes, {"age": 3}))
        ex, state = world.session()

        drive(make("gather_food", {"target_restore": 192, "cook": False}), ex, state)

        self.assertEqual(state.count("sweet_berries"), 48)
        self.assertEqual(len([req for op, req in world.calls if op == "interact"]), 1)


class TestHuntSafety(unittest.TestCase):
    def test_nearby_hostile_blocks_hunt_on_dry_ground(self):
        world = FoodWorld(items={"stone_sword": 1}, on_ground=True,
                          nearest_hostile={"name": "zombie", "dist": 6.5})
        _, state = world.session()
        hunt = GatherFood(hunt=True)

        self.assertFalse(hunt.can_start(state))
        self.assertIn("敌对生物", GatherFood.blocked(state))

        world.st["nearest_hostile"] = {"name": "zombie", "dist": 8.1}
        state.set_status(world.status())
        self.assertTrue(hunt.can_start(state))
        self.assertEqual(GatherFood.blocked(state), "")

    def test_nearby_hostile_still_allows_cook_only(self):
        world = FoodWorld(items={"beef": 2, "coal": 1}, blocks={(2, 64, 0): "furnace"},
                          nearest_hostile={"name": "zombie", "dist": 6.5})
        ex, state = world.session()
        cook = GatherFood(hunt=False)

        self.assertEqual(GatherFood.blocked(state), "")
        self.assertFalse(GatherFood(hunt=True).can_start(state))
        self.assertTrue(cook.can_start(state))
        with patch("time.sleep", return_value=None):
            drive(cook, ex, state)
        self.assertEqual(state.count("cooked_beef"), 2)

    def test_hostile_during_chase_defers_redispatch_after_it_disappears(self):
        class AmbushWorld(MovingCowWorld):
            def move_to(self, *args, **kwargs):
                receipt = super().move_to(*args, **kwargs)
                self.st["nearest_hostile"] = {"name": "zombie", "dist": 6.5}
                return receipt

        world = AmbushWorld()
        ex, state = world.session()
        now = 100.0
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food", focus_args={"cook": False},
                                  clock=lambda: now)
        skill = planner.select(state, []).skill
        with self.assertRaisesRegex(EnvBlocked, "敌怪逼近") as caught:
            drive(skill, ex, state)
        self.assertEqual(len(world.hops), 1)
        self.assertNotIn("attack", ex.acts)
        planner.record_environment_block(skill, caught.exception, state)

        del world.st["nearest_hostile"]
        state.set_status(world.status())
        for now in (100.09, 100.18, 100.27, 109.99):
            with self.subTest(now=now):
                self.assertIsNone(planner.select(state, []).skill)
        now = 115.0
        self.assertEqual(planner.select(state, []).skill.name, "gather_food")


class TestNightCooking(unittest.TestCase):
    def test_furnace_collision_after_dusk_does_not_hunt_or_block_the_goal(self):
        world = FoodWorld(items={"mutton": 3, "coal": 1, "furnace": 1, "stone_sword": 1},
                          entities=[_animal("cow", 1, (2.5, 64, 0.5))])
        ex, state = world.session()
        now = 100.0
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food", clock=lambda: now,
                                  focus_args={"target_restore": 16, "cook": True, "hunt": True})
        self.assertGreaterEqual(effective_food_restore(state), 16)
        self.assertLess(cooked_food_restore(state), 16)
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, GatherFood)

        # The dispatch was legal in daylight; the night window opens before execution.
        world.st["time_of_day"] = 13000
        with patch.object(world, "place", side_effect=ApiError("blocked_by_self")) as place:
            with self.assertRaises(EnvBlocked) as caught:
                drive(skill, ex, state)
            self.assertTrue(any(call.args[0] == "furnace" for call in place.call_args_list))
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")

        self.assertNotIn("window_act", ex.acts)
        self.assertNotIn("attack", ex.acts)
        self.assertNotEqual(skill.verify_done(state), "")
        state.set_status(world.status())
        self.assertIsNone(planner.select(state, []).skill)

        # The local placement miss does not block hunting once daylight returns.
        world.st["time_of_day"] = 1000
        state.set_status(world.status())
        self.assertIsInstance(planner.select(state, []).skill, GatherFood)

    def test_night_dispatch_rejects_mixed_mode_but_leaves_cook_only_available(self):
        _, state = FoodWorld(items={"beef": 1, "coal": 1, "furnace": 1}, time_of_day=13000).session()
        hunt = CampaignPlanner(mode="focus", focus_skill="gather_food", focus_args={"hunt": True})
        cook = CampaignPlanner(mode="focus", focus_skill="gather_food", focus_args={"hunt": False})

        self.assertIsNone(hunt.select(state, []).skill)
        self.assertIsInstance(cook.select(state, []).skill, GatherFood)

    def test_night_hunt_with_no_lease_output_is_not_completed_by_effective_stock(self):
        pos = (2, 64, 0)
        world = FoodWorld(blocks={pos: "furnace"}, time_of_day=13000)
        world.furnace["input"] = [{"name": "beef", "count": 2}]
        ex, state = world.session()
        lease_book_for(state).register_lease(pos, input_item="beef", count=2, ready_at=0, consumer="gather_food")

        with self.assertRaisesRegex(EnvBlocked, "尚无可取成品") as blocked:
            drive(GatherFood(target_restore=16, cook=True, hunt=True), ex, state)

        self.assertEqual(blocked.exception.wake_on, "chunk_moved")

    def test_night_hunt_preserves_window_backoff(self):
        world = FoodWorld(items={"beef": 1, "coal": 1}, blocks={(2, 64, 0): "furnace"}, time_of_day=13000)
        ex, state = world.session()

        with patch.object(world, "window_view", side_effect=ApiError("no_window")), patch("time.sleep"):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(GatherFood(target_restore=16, cook=True, hunt=True), ex, state)

        self.assertEqual(blocked.exception.wake_on, "cooldown")
        self.assertEqual(blocked.exception.retry_after_s, 15.0)


class TestEmergencyForage(unittest.TestCase):
    def test_sowing_without_food_defers_immediate_redispatch(self):
        world = ProvisionWorld(blocks={(1, 63, 0): "farmland"},
                               items={"cooked_chicken": 2, "wheat_seeds": 2}, food=17)
        ex, state = world.session()
        planner = CampaignPlanner(mode="focus", focus_skill="gather_food",
                                  focus_args={"target_restore": 16}, clock=lambda: 100.0)
        skill = planner.select(state, []).skill
        self.assertIsInstance(skill, GatherFood)

        with self.assertRaises(FoodSourceBlocked) as blocked:
            drive(skill, ex, state)

        self.assertEqual(world.blocks[(1, 64, 0)], "wheat")
        self.assertEqual(state.count("wheat_seeds"), 1)
        self.assertEqual(effective_food_restore(state), 12)
        planner.record_environment_block(skill, blocked.exception, state)
        self.assertIsNone(planner.select(state, []).skill)

    def test_sowing_without_food_continues_to_a_safe_surface_stride(self):
        world = ProvisionWorld(
            blocks={(1, 63, 0): "farmland", **{(x, 63, 0): "grass_block" for x in range(13, 21)}},
            items={"cooked_chicken": 2, "wheat_seeds": 2}, food=17,
        )
        ex, state = world.session()

        with self.assertRaises(FoodSourceBlocked):
            drive(GatherFood(target_restore=16), ex, state)

        self.assertEqual(world.blocks[(1, 64, 0)], "wheat")
        self.assertEqual(state.count("wheat_seeds"), 1)
        self.assertEqual(effective_food_restore(state), 12)
        self.assertGreaterEqual(state.pos[0] - 0.5, 16)

    def test_picks_up_fallen_apples_without_leaving_barren_patch(self):
        world = FoodWorld(entities=[{"id": 1, "name": "item", "type": "item", "item": "applex2", "pos": [3.5, 64, 0.5]}])
        ex, state = world.session()
        drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual(state.count("apple"), 2)

    def test_harvests_and_dries_shore_kelp(self):
        world = ShoreKelpWorld(
            blocks={(1, 63, 0): "kelp", (-2, 64, 0): "furnace"},
            items={"coal": 1},
        )
        ex, state = world.session()
        with (patch("mcagent.skills.survival_food.time.sleep", return_value=None),
              patch("mcagent.skills.food_forage.sleep", side_effect=world.settle_pickup)):
            drive(make("gather_food", {"target_restore": 4}), ex, state)
        self.assertEqual(state.count("dried_kelp"), 1)
        self.assertEqual(state.count("kelp"), 0)
        self.assertNotIn("move_to", ex.acts)

    def test_does_not_dive_for_out_of_reach_kelp(self):
        world = FoodWorld(blocks={(2, 59, 0): "kelp", (-2, 64, 0): "furnace"}, items={"coal": 1})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(make("gather_food", {"target_restore": 4}), ex, state)
        self.assertNotIn("dig", ex.acts)
        self.assertNotIn("move_to", ex.acts)


class TestFoodLandmarkForage(unittest.TestCase):
    @staticmethod
    def field(**kwargs):
        return FoodWorld(blocks={(x, 63, 0): "stone" for x in range(13, 121)},
                         health=4.3, food=16, **kwargs)

    def test_empty_local_scan_follows_flock_and_cooks_rescanned_prey(self):
        world = self.field(items={"stone_sword": 1, "coal": 1, "furnace": 1},
                           entities=[_animal("sheep", 1, (70.5, 64, 0.5))])
        ex, state = world.session()
        memo_for(state).record_landmark("sheep_flock", (70, 64, 0))
        memo_for(state).record_landmark("village", (-80, 64, 0))
        self.assertEqual(world.get_entities(radius=48)["entities"], [])

        with patch("time.sleep", return_value=None):
            drive(make("gather_food", {"target_restore": 4}), ex, state)

        first_move = next(req["pos"] for op, req in world.calls if op == "move_to")
        self.assertGreater(first_move[0], 0.5)
        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [1])
        self.assertEqual(state.count("cooked_mutton"), 2)

    def landmark_miss(self, ex, state, anchor, retry_s):
        # These attempts are separated by both the site and the relevant landmark backoff.
        self._food_retry_clock = getattr(self, "_food_retry_clock", 0.0) + 600
        cache = voxel_cache_for(state)
        now = 100.0
        with (patch.object(cache, "_clock", new=lambda: now),
              patch("mcagent.skills.food_forage.monotonic", return_value=self._food_retry_clock)):
            with self.assertRaisesRegex(FoodSourceBlocked, "方向复扫仍未获食") as raised:
                drive(make("gather_food", {"cook": False}), ex, state)
            now += retry_s - 0.5
            self.assertTrue(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchor))
            now += 0.5
            self.assertFalse(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchor))
        return raised.exception

    def test_empty_flock_is_removed_and_not_revisited_after_checkpoint_reload(self):
        world = self.field()
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (70, 64, 0)
        outside = (121, 64, 0)
        memo.record_landmark("sheep_flock", anchor)
        memo.record_landmark("sheep", anchor)
        memo.record_landmark("cow", (86, 64, 0))  # At the removal radius.
        memo.record_landmark("sheep", outside)
        memo.record_landmark("sheep", anchor, dimension="the_nether")
        memo.record_landmark("ruined_portal", (86, 64, 0))
        version, revision = memo.landmark_version, memo.checkpoint_revision

        blocked = self.landmark_miss(ex, state, anchor, 600.0)

        self.assertEqual(blocked.wake_on, "food_source_moved")
        self.assertGreater(state.pos[0], 0.5)
        self.assertLessEqual(state.pos[0] - 0.5, 48)
        self.assertGreaterEqual(sum(op == "get_entities" and req["radius"] == 48
                                    for op, req in world.calls), 2)
        self.assertEqual(memo.landmark_version, version + 1)
        self.assertEqual(memo.checkpoint_revision, revision + 1)
        self.assertEqual(memo.landmarks("sheep_flock"), [])
        self.assertEqual(memo.landmarks("sheep"), [outside])
        self.assertEqual(memo.landmarks("cow"), [])
        self.assertEqual(memo.landmarks("sheep", dimension="the_nether"), [anchor])
        self.assertEqual(memo.landmarks("ruined_portal"), [(86, 64, 0)])
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "memo.json"
            memo.save_checkpoint(checkpoint)
            ex, state = world.session()
            memo = memo_for(state)
            self.assertTrue(memo.load_checkpoint(checkpoint))
        self.assertEqual(memo.landmarks("sheep_flock"), [])
        self.assertEqual(memo.landmarks("sheep"), [outside])
        from_x = state.pos[0]
        world.calls.clear()
        memo.record_landmark("village", (-4, 64, 0))
        world.blocks[(-4, 64, 0)] = "sweet_berry_bush"
        world.block_props[(-4, 64, 0)] = {"age": 3}

        drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

        first_move = next(req["pos"] for op, req in world.calls if op == "move_to")
        self.assertLess(first_move[0], from_x)  # A resurrected flock would be nearer than this village.
        self.assertEqual(state.count("sweet_berries"), 3)

    def test_empty_village_is_retained_with_longer_backoff(self):
        world = self.field()
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (70, 64, 0)
        memo.record_landmark("village", anchor)

        for _ in range(2):
            world.st["pos"] = [0.5, 64.0, 0.5]
            self.landmark_miss(ex, state, anchor, 300.0)
            self.assertGreaterEqual(state.pos[0], 46.5)
            self.assertEqual(memo.landmarks("village"), [anchor])

    def test_full_bag_without_junk_does_not_cool_a_village_with_hay(self):
        anchor, hay = (70, 64, 0), (48, 64, 1)
        world = StackedFoodWorld(
            blocks={**{(x, 63, 0): "stone" for x in range(13, 71)}, hay: "hay_block"},
            items={"stone": 36 * 64}, health=4.3, food=16,
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("village", anchor)
        self.assertEqual(state.inventory["empty_slots"], 0)

        with self.assertRaises(EnvBlocked) as raised:
            drive(GatherFood(cook=False), ex, state)

        error = raised.exception
        self.assertEqual(failure(error)[0], "inventory_full")
        self.assertEqual(error.missing_predicate, "inventory:space")
        self.assertEqual(error.wake_on, "inventory_changed")
        self.assertGreaterEqual(state.pos[0], 46.5)
        self.assertNotIn("drop", ex.acts)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(world.blocks[hay], "hay_block")
        self.assertEqual(memo.landmarks("village"), [anchor])
        self.assertFalse(voxel_cache_for(state).is_unreachable(_FOOD_LANDMARK_KEY, anchor))

    def test_timeout_outside_confirmation_range_keeps_flock_on_first_miss(self):
        world = self.field()
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (70, 64, 0)
        memo.record_landmark("sheep_flock", anchor)

        def partial_move_then_timeout(*args, **kwargs):
            world.st["pos"] = [8.5, 64.0, 0.5]
            raise ApiError("timeout")

        with patch.object(world, "move_to", side_effect=partial_move_then_timeout) as move:
            self.landmark_miss(ex, state, anchor, 180.0)

        self.assertTrue(move.called)
        self.assertLess(state.pos[0], 46.5)
        self.assertEqual(memo.landmarks("sheep_flock"), [anchor])

    def test_second_covered_approach_removes_only_the_attempted_animal_anchor(self):
        world = self.field()
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (70, 64, 0)
        other = (72, 64, 2)
        memo.record_landmark("sheep_flock", anchor)
        memo.record_landmark("sheep", anchor)
        memo.record_landmark("cow", other)
        memo.record_landmark("village", anchor)
        memo.record_landmark("sheep_flock", anchor, dimension="the_nether")
        for x in range(45, 50):
            for z in range(-2, 3):
                world.blocks[(x, 66, z)] = "stone"
        move_to = world.move_to

        def stop_under_roof(*args, **kwargs):
            kwargs["pos"] = [47.5, 64.0, 0.5]
            return move_to(*args, **kwargs)

        with (patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("分段无路点")),
              patch.object(world, "move_to", side_effect=stop_under_roof)):
            self.landmark_miss(ex, state, anchor, 180.0)
            self.assertEqual(state.pos, [47.5, 64.0, 0.5])
            self.assertEqual(memo.landmarks("sheep_flock"), [anchor])
            world.st["pos"] = [0.5, 64.0, 0.5]
            self.landmark_miss(ex, state, anchor, 600.0)

        self.assertEqual(state.pos, [47.5, 64.0, 0.5])
        self.assertEqual(memo.landmarks("sheep_flock"), [])
        self.assertEqual(memo.landmarks("sheep"), [])
        self.assertEqual(memo.landmarks("cow"), [other])
        self.assertEqual(memo.landmarks("village"), [anchor])
        self.assertEqual(memo.landmarks("sheep_flock", dimension="the_nether"), [anchor])

    def test_no_movement_with_nearby_empty_entity_scan_removes_flock_immediately(self):
        world = self.field()
        ex, state = world.session()
        memo = memo_for(state)
        anchor = (18, 77, 0)
        memo.record_landmark("sheep_flock", anchor)
        cache = voxel_cache_for(state)
        now = 100.0

        with (patch.object(cache, "_clock", new=lambda: now),
              patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("分段无路点")),
              self.assertRaises(FoodSourceBlocked)):
            drive(make("gather_food", {"cook": False}), ex, state)

        self.assertEqual(memo.landmarks("sheep_flock"), [])
        with patch.object(cache, "_clock", new=lambda: now):
            now += 599.5
            self.assertTrue(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchor))
            now += 0.5
            self.assertFalse(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchor))

    def test_observed_but_unreachable_sheep_does_not_invalidate_flock(self):
        anchor = (70, 64, 0)
        world = self.field(items={"stone_sword": 1}, entities=[_animal("sheep", 1, (70.5, 78, 0.5))])
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("sheep_flock", anchor)

        self.landmark_miss(ex, state, anchor, 300.0)

        self.assertGreaterEqual(state.pos[0], 46.5)
        self.assertEqual(memo.landmarks("sheep_flock"), [anchor])

    def test_unmoved_landmark_cools_before_trying_the_next_dry_short_leg(self):
        first, second = (-13, 71, 0), (14, 70, 0)
        world = FoodWorld(blocks={(14, 69, 0): "stone"}, food=16)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("sheep_flock", first)
        memo.record_landmark("village", second)
        cache = voxel_cache_for(state)
        attempted = []

        def no_waypoint(ex, state, target, **kwargs):
            attempted.append(target)
            if target[0] > 0:
                self.assertTrue(cache.is_unreachable(_FOOD_LANDMARK_KEY, first))
            raise nav.NoObservedWaypoint("分段无路点")

        def follow():
            selected = yield from GatherFood(cook=False)._follow_food_landmark(
                ex, state, state.snapshot(), time.monotonic() + 20, epoch=ex._preempt_epoch,
            )
            self.assertEqual((selected.dimension, selected.anchor, selected.kind), ("overworld", second, "village"))

        with patch.object(nav, "move_segmented", side_effect=no_waypoint):
            drive(follow(), ex)

        self.assertEqual(attempted, [(-12.5, 71, 0.5), (14.5, 70, 0.5)])
        self.assertEqual([req["pos"] for op, req in world.calls if op == "move_to"], [[14.5, 70, 0.5]])
        self.assertEqual(state.pos, [14.5, 70, 0.5])
        self.assertFalse(cache.is_unreachable(_FOOD_LANDMARK_KEY, second))

    def test_zero_progress_landmarks_fall_back_to_surface_stride(self):
        anchors = [(x, 77, 0) for x in (18, 30, 42, 54)]
        world = FoodWorld(blocks={(28, 63, 0): "grass_block"}, food=16)
        ex, state = world.session()
        memo = memo_for(state)
        for pos in anchors:
            memo.record_landmark("village", pos)
        memo.record_landmark("sheep_flock", anchors[0])

        def no_waypoint(*args, **kwargs):
            raise nav.NoObservedWaypoint("分段无路点")

        with patch.object(nav, "move_segmented", side_effect=no_waypoint):
            with self.assertRaises(FoodSourceBlocked) as raised:
                drive(make("gather_food", {"cook": False}), ex, state)

        self.assertNotIn("方向复扫仍未获食", str(raised.exception))
        self.assertEqual([req["pos"] for op, req in world.calls if op == "move_to"], [[28.5, 64.0, 0.5]])
        self.assertEqual(state.pos, [28.5, 64.0, 0.5])
        cache = voxel_cache_for(state)
        for anchor in anchors[:3]:
            self.assertTrue(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchor))
        self.assertFalse(cache.is_unreachable(_FOOD_LANDMARK_KEY, anchors[3]))


class TestCachedFoodRoutes(unittest.TestCase):
    def cache_stall(self, world, ex, pos):
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.move_to(pos=pos, retries=0)
            move.assert_called_once()

    def test_cached_drop_approach_falls_through_to_hunting(self):
        drop = {"id": 1, "name": "item", "type": "item", "item": "applex2", "pos": [7.5, 64, 0.5]}
        world = FoodWorld(entities=[drop, _animal("pig", 2, (2.5, 64, 0.5))])
        ex, state = world.session()
        self.cache_stall(world, ex, drop["pos"])

        steps = drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

        self.assertTrue(any(s.get("error_code") == "unreachable_recent"
                            and s.get("reason") == "food_pickup" for s in steps))
        self.assertNotIn(drop["pos"], [req["pos"] for op, req in world.calls if op == "move_to"])
        self.assertEqual(state.count("porkchop"), 2)

    def test_cached_chases_skip_to_next_prey_without_counting_physical_stalls(self):
        cows = [_animal("cow", i, (x, 64, 0.5)) for i, x in ((1, 5.5), (2, 6.5))]
        world = FoodWorld(entities=[*cows, _animal("pig", 3, (8.5, 64, 0.5))])
        ex, state = world.session()
        for cow in cows:
            self.cache_stall(world, ex, cow["pos"])

        steps = drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

        skipped = [s["pos"] for s in steps if s.get("error_code") == "unreachable_recent"]
        self.assertEqual(skipped, [cow["pos"] for cow in cows])
        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [3])
        self.assertEqual(state.count("porkchop"), 2)

    def test_hurt_during_chase_after_cached_rejection_is_not_a_route_miss(self):
        cow = _animal("cow", 1, (5.5, 64, 0.5))
        world = FoodWorld(entities=[cow, _animal("pig", 2, (8.5, 64, 0.5))])
        ex, state = world.session()
        self.cache_stall(world, ex, cow["pos"])

        with patch.object(world, "move_to", return_value={"interrupted_by": "hurt"}) as move:
            with self.assertRaisesRegex(Replan, "interrupted_by=hurt") as raised:
                drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)

        self.assertNotIsInstance(raised.exception, EnvBlocked)
        move.assert_called_once()
        self.assertEqual(move.call_args.kwargs["pos"], [8.5, 64, 0.5])
        self.assertNotIn("attack", ex.acts)

    def test_cached_stride_without_food_suspends(self):
        world = FoodWorld(blocks={(28, 63, 0): "grass_block"}, food=17)
        ex, state = world.session()
        self.cache_stall(world, ex, [28.5, 64, 0.5])
        skill = make("gather_food", {"target_restore": 4, "cook": False})

        with self.assertRaises(EnvBlocked) as raised:
            drive(skill, ex, state)

        self.assertEqual(raised.exception.wake_on, "food_source_moved")
        self.assertEqual(skill.last["reason"], "food_forage_stride")
        self.assertEqual(skill.last["error_code"], "unreachable_recent")
        self.assertNotIn("move_to", [op for op, _ in world.calls])


class TestFirstIronFoodGate(unittest.TestCase):
    def test_first_iron_resumes_after_food_attempts_are_exhausted(self):
        items = {"stone_pickaxe": 1, "stone_sword": 1, "furnace": 1, "coal": 2}
        for food, health in ((20, 20), (16, 17), (15, 16)):
            with self.subTest(food=food, health=health):
                ex, state = FoodWorld(items=items, food=food, health=health).session()
                planner = CampaignPlanner(ledger=(GOAL_MAP["smelt_iron"],), strategy="legacy")
                planner.record_environment_block(
                    make("gather_wood"),
                    EnvBlocked("无木料来源", missing_predicate="wood_source", searched_volume="nearby", wake_on="chunk_moved"),
                    state,
                )
                provision = planner.select(state, []).skill
                self.assertEqual(provision.name, "gather_food")
                with self.assertRaises(EnvBlocked) as no_food:
                    drive(provision, ex, state)
                planner.record_environment_block(provision, no_food.exception, state)
                if food < 18:
                    scout = planner.select(state, []).skill
                    self.assertEqual((scout.name, scout.args["radius"]), ("scout_island", 12))
                    survey = planner.select(state, []).skill
                    self.assertEqual((survey.name, survey.minimum_distance), ("survey_island", 32))
                self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")
