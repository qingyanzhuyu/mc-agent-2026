"""Regressions for bounded hunting, emergency forage and first iron."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills import make
from mcagent.skills.testing import drive
from test_sprint1_survival_food import FoodWorld, _animal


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


class TestEmergencyForage(unittest.TestCase):
    def test_picks_up_fallen_apples_without_leaving_barren_patch(self):
        world = FoodWorld(entities=[{"id": 1, "name": "item", "type": "item", "item": "applex2", "pos": [3.5, 64, 0.5]}])
        ex, state = world.session()
        drive(make("gather_food", {"target_restore": 4, "cook": False}), ex, state)
        self.assertEqual(state.count("apple"), 2)

    def test_harvests_and_dries_shore_kelp(self):
        world = FoodWorld(
            blocks={(1, 63, 0): "water", (2, 63, 0): "kelp", (-2, 64, 0): "furnace"},
            items={"coal": 1},
        )
        ex, state = world.session()
        with patch("mcagent.skills.survival_food.time.sleep", return_value=None):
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


class TestFirstIronFoodGate(unittest.TestCase):
    def test_first_iron_beats_empty_reserve_before_and_after_food_scan_fails(self):
        items = {"stone_pickaxe": 1, "stone_sword": 1, "furnace": 1, "coal": 2}
        for food, health in ((20, 20), (16, 18), (15, 16)):
            with self.subTest(food=food, health=health):
                _, state = FoodWorld(items=items, food=food, health=health).session()
                planner = CampaignPlanner(ledger=(GOAL_MAP["smelt_iron"],), strategy="legacy")
                planner.record_environment_block(
                    make("gather_wood"),
                    EnvBlocked("无木料来源", missing_predicate="wood_source", searched_volume="nearby", wake_on="chunk_moved"),
                    state,
                )
                self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")
                planner.record_environment_block(
                    make("gather_food"),
                    EnvBlocked("无食物源", missing_predicate="food_source", searched_volume="nearby", wake_on="chunk_moved"),
                    state,
                )
                self.assertEqual(planner.select(state, []).skill.name, "smelt_iron")
