"""Exhausted stone terrain stays blocked while a safe canopy scout gets one turn."""
import unittest
from unittest.mock import patch

from mcagent.loop import RulePlanner, reset_world_memo
from mcagent.loop.starter_skills import MineStone, ScoutIsland
from mcagent.runtime import EnvBlocked
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.testing import drive
from tests.test_loop_soak import RichGridWorld


class MineStoneCanopyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        reset_world_memo()
        self.addCleanup(reset_world_memo)

    def _night_world(self, y, blocks, *, has_pick=True):
        world = RichGridWorld(pos=(0.5, y, 0.5), blocks=blocks, items={"stone_pickaxe": 1} if has_pick else {})
        world.st.update(dimension="overworld", is_day=False, time_of_day=18000, on_ground=True)
        return world

    def _block_stone(self, planner, ex, state):
        # Record a valid dusk attempt; in the shelter window open ground may no longer start a new stair.
        night = state.snapshot()
        state.set_status({**night, "time_of_day": 12599})
        mining = planner.choose(state).skill
        self.assertIsInstance(mining, MineStone)
        self.assertEqual(mining.args["count"], 12)
        with self.assertRaisesRegex(EnvBlocked, "附近未找到可安全挖掘") as caught:
            drive(mining, ex, state)
        planner.record_environment_block(mining, caught.exception, state)
        state.set_status(night)

    def test_canopy_retains_chunk_block_and_scouts_even_after_shelter_fallback(self):
        world = self._night_world(80, {
            (0, 79, 0): "oak_leaves", (0, 78, 0): "oak_leaves", (0, 77, 0): "oak_leaves",
            (1, 76, 0): "grass_block",
        }, has_pick=False)
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={cls.name: cls for cls in (MineStone, NightShelter, ScoutIsland)})

        shelter = planner.choose(state).skill
        self.assertIsInstance(shelter, NightShelter)
        with self.assertRaises(EnvBlocked) as caught:
            drive(shelter, ex, state)
        planner.record_environment_block(shelter, caught.exception, state)
        # The shelter recovery was dispatched but did not change the stance.
        self.assertIsInstance(planner.choose(state).skill, ScoutIsland)

        world.items["stone_pickaxe"] = 1
        state.invalidate_inventory()
        state.refresh_inventory(world)
        self._block_stone(planner, ex, state)
        self.assertEqual(ex.acts, ["equip"])

        world.st["on_ground"] = False
        state.set_status(world.status())
        # The pick changed inventory, so shelter may be reconsidered, but not midair scouting.
        self.assertIsInstance(planner.choose(state).skill, NightShelter)
        world.st["on_ground"] = True
        state.set_status(world.status())
        retry = planner.choose(state).skill
        self.assertIsInstance(retry, NightShelter)
        with self.assertRaises(EnvBlocked) as caught:
            drive(retry, ex, state)
        planner.record_environment_block(retry, caught.exception, state)
        recovery = planner.choose(state)
        scout = recovery.skill
        self.assertTrue(recovery.environment_recovery)
        self.assertIsInstance(scout, ScoutIsland)
        self.assertEqual(scout.args["radius"], 12)
        self.assertFalse(planner.choose(state).environment_recovery)

        drive(scout, ex, state)
        self.assertEqual(state.pos, [1.5, 77.0, 0.5])
        self.assertIsInstance(planner.choose(state).skill, ScoutIsland)
        world.st["pos"] = [16.5, 77.0, 0.5]
        state.set_status(world.status())
        self.assertIsInstance(planner.choose(state).skill, NightShelter)
        self.assertIsNotNone(planner.environment_block(MineStone.goal))
        # Stone recovery needs 24 horizontal blocks, not merely a chunk boundary.
        world.st["pos"] = [32.5, 77.0, 0.5]
        state.set_status(world.status())
        self.assertIsInstance(planner.choose(state).skill, NightShelter)
        self.assertIsNone(planner.environment_block(MineStone.goal))

    def test_high_leaf_stance_scouts_even_with_ground_beneath(self):
        world = self._night_world(115, {
            (0, 114, 0): "oak_leaves", (0, 112, 0): "dirt", (1, 112, 0): "grass_block",
        })
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={cls.name: cls for cls in (MineStone, ScoutIsland)})
        self._block_stone(planner, ex, state)
        scout = planner.choose(state).skill
        self.assertIsInstance(scout, ScoutIsland)
        drive(scout, ex, state)
        self.assertEqual(state.pos, [1.5, 113.0, 0.5])

    def test_high_solid_ground_is_not_mistaken_for_canopy(self):
        world = self._night_world(115, {(0, 114, 0): "dirt"})
        ex, state = world.session()
        planner = RulePlanner(ledger=(), registry={cls.name: cls for cls in (MineStone, ScoutIsland)})
        self._block_stone(planner, ex, state)
        self.assertIsNone(planner.choose(state).skill)
