"""Offline regressions for hunting across cliffs and out of roofed mines."""
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.survival_food import _FOOD_LANDMARK_KEY, FoodSourceBlocked, GatherFood
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from test_sprint1_survival_food import FoodWorld, _animal


def _mine_world(*, items=None, nearby_blocks=None, block_props=None):
    roof = {(x, 101, z): "stone" for x in range(-2, 3) for z in range(-2, 3)}
    return FoodWorld(
        pos=(0.5, 99, 0.5),
        blocks={**roof, (0, 98, 0): "stone", (6, 108, 0): "stone", (18, 98, 0): "grass_block",
                **(nearby_blocks or {})},
        block_props=block_props, items=items,
        entities=[_animal("pig", 1, (6.5, 109, 0.5))], food=17,
    )


class TestCliffHunting(unittest.TestCase):
    def test_hunts_reachable_pig_without_chasing_cliff_sheep(self):
        sheep = _animal("sheep", 1, (25.5, 100, 0.5))
        pig = _animal("pig", 2, (15.5, 67, 0.5))
        world = FoodWorld(
            pos=(0.5, 66, 0.5), entities=[sheep, pig],
            blocks={(0, 65, 0): "stone", (15, 66, 0): "grass_block", (25, 99, 0): "grass_block"},
        )
        ex, state = world.session()

        drive(GatherFood(target_restore=8, cook=False), ex, state)

        self.assertEqual([req["entity_id"] for op, req in world.calls if op == "attack"], [2])
        self.assertNotIn(sheep["pos"], [req["pos"] for op, req in world.calls if op == "move_to"])
        self.assertEqual(state.count("porkchop"), 2)

    def test_all_prey_beyond_height_limit_block_food_source_without_chasing(self):
        world = FoodWorld(pos=(0.5, 66, 0.5), food=16, entities=[
            _animal("sheep", 1, (25.5, 100, 0.5)), _animal("pig", 2, (15.5, 41, 0.5)),
        ])
        ex, state = world.session()

        with self.assertRaises(FoodSourceBlocked) as raised:
            drive(GatherFood(cook=False), ex, state)

        self.assertEqual(raised.exception.missing_predicate, "food_source")
        self.assertEqual(raised.exception.seen_prey, {1, 2})
        self.assertFalse(raised.exception.empty_scan)
        self.assertNotIn("move_to", ex.acts)
        self.assertNotIn("attack", ex.acts)

    def test_prey_at_exact_height_limit_is_still_eligible(self):
        world = FoodWorld(pos=(0.5, 66, 0.5), food=16, entities=[_animal("pig", 1, (15.5, 90, 0.5))],
                          blocks={(0, 65, 0): "stone", (15, 89, 0): "grass_block"})
        ex, state = world.session()

        drive(GatherFood(target_restore=4, cook=False), ex, state)

        self.assertEqual(state.count("porkchop"), 2)


class TestFoodLandmarkPit(unittest.TestCase):
    def test_landmark_entering_shallow_pit_cools_anchor_without_camp_return_wake(self):
        origin, anchor = (15.5, 64, 0.5), (25, 62, 0)
        roof = {(x, 64, z): "stone" for x in range(23, 28) for z in range(-2, 3)}
        world = FoodWorld(
            pos=origin, food=17,
            blocks={**roof, (15, 63, 0): "stone", (25, 61, 0): "stone"},
        )
        ex, state = world.session()
        memo_for(state).record_landmark("pig", anchor)
        skill = GatherFood(cook=False)

        with self.assertRaises(FoodSourceBlocked) as raised:
            drive(skill, ex, state)

        self.assertEqual(state.pos, [25.5, 62, 0.5])
        self.assertTrue(voxel_cache_for(state).is_unreachable(_FOOD_LANDMARK_KEY, anchor))
        planner = RulePlanner()
        planner.record_environment_block(skill, raised.exception, state)
        world.st["pos"] = list(origin)
        state.set_status(world.status())
        planner.refresh_environment_blocks(state)
        self.assertIs(planner.environment_block(skill.goal), raised.exception)


class TestRoofedMineFood(unittest.TestCase):
    def test_roofed_high_mine_blocks_chase_and_surface_stride(self):
        world = _mine_world()
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as raised:
            drive(GatherFood(cook=False), ex, state)

        self.assertEqual(raised.exception.missing_predicate, "food_source")
        self.assertEqual(raised.exception.wake_on, "pit_exit_or_inventory_changed")
        self.assertNotIn("move_to", ex.acts)
        self.assertNotIn("attack", ex.acts)

    def test_mine_food_block_ignores_inventory_losses_but_wakes_on_food_input_gain(self):
        world = _mine_world(items={"cobblestone": 32, "dirt": 16, "bread": 1})
        ex, state = world.session()
        skill = GatherFood(cook=False)
        planner = RulePlanner()
        with self.assertRaises(EnvBlocked) as raised:
            drive(skill, ex, state)
        planner.record_environment_block(skill, raised.exception, state)

        for item in ("cobblestone", "dirt", "bread"):
            with self.subTest(dropped=item):
                world.items.pop(item)
                state.set_inventory(world.inventory())
                planner.refresh_environment_blocks(state)
                self.assertIs(planner.environment_block(skill.goal), raised.exception)

        world.items["kelp"] = 1
        state.set_inventory(world.inventory())
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.goal))

    def test_roofed_mine_still_harvests_nearby_berries(self):
        berry = (1, 99, 0)
        world = _mine_world(nearby_blocks={berry: "sweet_berry_bush"}, block_props={berry: {"age": 3}})
        ex, state = world.session()

        drive(GatherFood(target_restore=16, cook=False), ex, state)

        self.assertEqual(state.count("sweet_berries"), 3)
        self.assertNotIn("move_to", ex.acts)
        self.assertNotIn("attack", ex.acts)

    def test_roofed_mine_still_cooks_carried_food(self):
        world = _mine_world(items={"beef": 1, "coal": 1}, nearby_blocks={(2, 99, 0): "furnace"})
        ex, state = world.session()

        with patch("mcagent.skills.survival_food.time.sleep", return_value=None):
            drive(GatherFood(target_restore=16), ex, state)

        self.assertEqual(state.count("cooked_beef"), 1)
        self.assertNotIn("move_to", ex.acts)
        self.assertNotIn("attack", ex.acts)
