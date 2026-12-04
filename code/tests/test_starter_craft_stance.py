"""Starter /craft failures are scoped to the observed table and request footing."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import RulePlanner, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import make
from mcagent.skills.base import failure
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class StarterCraftStanceTests(unittest.TestCase):
    TABLE = (5, 64, 0)
    FIRST = (3.5, 64, 0.5)
    HIGH = (4.5, 65, 0.5)

    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def worksite(self, *, start=FIRST, high=False):
        blocks = {self.TABLE: "crafting_table", (3, 63, 0): "stone", (4, 63, 0): "stone"}
        if high:
            blocks[4, 64, 0] = "stone"
        world = RichGridWorld(pos=start, blocks=blocks, items={"cobblestone": 12, "stick": 2})
        world.st.update(dimension="overworld", server="fixture", is_day=True)
        return world, *world.session()

    def gear(self, item="stone_pickaxe"):
        return make("craft_gear", {"item": item})

    def test_successful_approach_then_craft_stall_recovers_from_verified_higher_footing(self):
        world, ex, state = self.worksite(start=(0.5, 64, 0.5), high=True)
        craft, move = world.craft, world.move_to
        requests = []

        def approach(*args, **kwargs):
            if tuple(kwargs["pos"]) == self.TABLE:
                kwargs["pos"] = list(self.FIRST)
            return move(*args, **kwargs)

        def craft_from_feet(item, *args, **kwargs):
            requests.append(tuple(world.st["pos"]))
            if len(requests) == 1:
                world.st["pos"] = [3.65, 64, 0.5]
                raise ApiError("stalled", "craft stalled after approach")
            return craft(item, *args, **kwargs)

        with patch.object(world, "move_to", side_effect=approach), patch.object(world, "craft", side_effect=craft_from_feet):
            steps = drive(self.gear(), ex, state)
        self.assertEqual(requests, [self.FIRST, self.HIGH])
        self.assertEqual(ex.acts, ["move_to", "craft", "move_to", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        failed = steps[1]
        self.assertEqual(failed["error_code"], "stalled")
        self.assertEqual(tuple(failed["candidate_table"]), self.TABLE)
        self.assertEqual(tuple(failed["request_feet"]), (3, 64, 0))
        self.assertEqual(tuple(failed["failure_feet"]), (3, 64, 0))
        self.assertFalse(memo_for(state).is_blocked(self.TABLE, category="station"))

    def test_request_neighbourhood_not_failure_endpoint_controls_redispatch(self):
        world, ex, state = self.worksite()
        craft = world.craft
        calls = []

        def fail_moving(item, *args, **kwargs):
            calls.append(tuple(world.st["pos"]))
            if len(calls) == 1:
                world.st["pos"] = [4.5, 65, 0.5]  # Unsupported failure endpoint, not the request cell.
                raise ApiError("path_not_found", "craft itself could not path")
            return craft(item, *args, **kwargs)

        with patch.object(world, "craft", side_effect=fail_moving):
            skill = self.gear()
            with self.assertRaises(EnvBlocked):
                drive(skill, ex, state)
            self.assertEqual(skill.last["request_feet"], (3, 64, 0))
            self.assertEqual(skill.last["failure_feet"], (4, 65, 0))
            world.st["pos"] = [4.5, 64, 0.5]  # One cell away, same height.
            with self.assertRaises(EnvBlocked):
                drive(self.gear("furnace"), ex, state)
            world.blocks[4, 64, 0] = "stone"
            world.st["pos"] = list(self.HIGH)
            drive(self.gear(), ex, state)
        self.assertEqual(calls, [self.FIRST, self.HIGH])
        self.assertEqual(ex.acts, ["craft", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_craft_failure_does_not_mask_a_different_table_at_the_same_feet(self):
        world, ex, state = self.worksite()
        with patch.object(world, "craft", side_effect=ApiError("stalled", "no progress")), self.assertRaises(EnvBlocked):
            drive(self.gear(), ex, state)
        other = (3, 64, 2)
        world.blocks[other] = "crafting_table"
        steps = drive(self.gear(), ex, state)
        self.assertEqual(tuple(steps[0]["candidate_table"]), other)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(ex.acts, ["craft", "craft"])

    def test_reposition_receipt_without_observed_arrival_does_not_retry_craft(self):
        world, ex, state = self.worksite(high=True)
        with (
            patch.object(world, "craft", side_effect=ApiError("stalled", "no progress")),
            patch.object(world, "move_to", return_value={"pos": list(self.HIGH)}),
            self.assertRaises(EnvBlocked),
        ):
            drive(self.gear(), ex, state)
        self.assertEqual(ex.acts, ["craft", "move_to"])
        self.assertEqual(state.count("stone_pickaxe"), 0)

    def test_stationary_worksite_and_planner_can_retry_after_sixty_seconds(self):
        world, ex, state = self.worksite()
        with patch("mcagent.loop.starter_skills.time") as clock:
            clock.monotonic.return_value = 100.0
            planner = RulePlanner(clock=clock.monotonic)
            skill = self.gear()
            with patch.object(world, "craft", side_effect=ApiError("stalled", "no progress")):
                with self.assertRaises(EnvBlocked) as stopped:
                    drive(skill, ex, state)
            planner.record_environment_block(skill, stopped.exception, state)
            clock.monotonic.return_value = 159.9
            planner.refresh_environment_blocks(state)
            self.assertIsNotNone(planner.environment_block(skill.goal))
            clock.monotonic.return_value = 160.0
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.environment_block(skill.goal))
            drive(self.gear(), ex, state)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(ex.acts, ["craft", "craft"])

    def test_second_failure_stops_after_one_reposition(self):
        world, ex, state = self.worksite(high=True)
        world.blocks[3, 64, 1] = "stone"  # Another usable high footing.
        with patch.object(world, "craft", side_effect=ApiError("stalled", "no progress")), self.assertRaises(EnvBlocked):
            drive(self.gear(), ex, state)
        self.assertEqual(ex.acts, ["craft", "move_to", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 0)

    def test_night_does_not_take_the_available_step(self):
        world, ex, state = self.worksite(high=True)
        world.st.update(is_day=False, time_of_day=19000)
        with patch.object(world, "craft", side_effect=ApiError("stalled", "no progress")), self.assertRaises(EnvBlocked):
            drive(self.gear(), ex, state)
        self.assertEqual(ex.acts, ["craft"])

    def test_hurt_does_not_reposition_or_poison_next_craft(self):
        world, ex, state = self.worksite(high=True)
        with patch.object(world, "craft", side_effect=ApiError("interrupted", "hurt", {"cause": "hurt"})):
            with self.assertRaises(Replan) as stopped:
                drive(self.gear(), ex, state)
        self.assertEqual(failure(stopped.exception)[0], "interrupted")
        drive(self.gear(), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_stall_with_confirmed_product_does_not_reposition_or_poison_station(self):
        world, ex, state = self.worksite(high=True)
        craft = world.craft

        def craft_then_stall(*args, **kwargs):
            craft(*args, **kwargs)
            raise ApiError("stalled", "late business failure")

        with patch.object(world, "craft", side_effect=craft_then_stall):
            drive(self.gear(), ex, state)
        drive(self.gear("furnace"), ex, state)
        self.assertEqual(ex.acts, ["craft", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("furnace"), 1)

    def test_successful_placement_does_not_authorize_craft_from_unsafe_stance(self):
        for changed in ("airborne", "wet", "no_floor", "lost_table", "hurt", "hostile"):
            with self.subTest(changed=changed):
                world = RichGridWorld(
                    blocks={(0, 63, 0): "stone", (1, 63, 0): "stone", (-1, 63, 0): "stone"},
                    items={"crafting_table": 1, "cobblestone": 3, "stick": 2},
                )
                ex, state = world.session()
                place = world.place

                def place_then_change(item, pos, **kwargs):
                    result = place(item, pos, **kwargs)
                    if changed == "airborne":
                        world.st["on_ground"] = False
                    elif changed == "wet":
                        world.st["in_water"] = True
                    elif changed == "no_floor":
                        del world.blocks[0, 63, 0]
                    elif changed == "lost_table":
                        del world.blocks[tuple(pos)]
                    elif changed == "hurt":
                        world.st["health"] -= 1
                    else:
                        world.st["nearest_hostile"] = {"name": "zombie", "dist": 3}
                    return result

                with patch.object(world, "place", side_effect=place_then_change), self.assertRaises(Replan):
                    drive(self.gear(), ex, state)
                self.assertEqual(ex.acts, ["place"])
                self.assertEqual(state.count("stone_pickaxe"), 0)
