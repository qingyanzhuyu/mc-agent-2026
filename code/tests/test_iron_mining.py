import time
import unittest
from unittest.mock import patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.iron import LONG_TRIP_COUNT, SmeltIron, _exhausted_shafts_for, _flooded_chunks_for
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from test_iron import IronWorld, view


class CriticalHealthIronTests(unittest.TestCase):
    def test_new_trip_is_blocked_at_the_surface_before_it_can_retreat_underground(self):
        world = IronWorld(blocks={(0, 61, 0): "stone"})
        world.st.update(pos=[0.5, 62, 0.5], health=6.0, armor_points=0)
        ex, state = world.session()
        skill = SmeltIron(count=LONG_TRIP_COUNT)
        skill._trip_deadline = time.monotonic() + 60

        self.assertIn("暂缓下矿寻铁", SmeltIron.blocked(state))
        self.assertFalse(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "暂缓下矿寻铁"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])

        world.st["pos"][1] = 57
        state.set_status(world.status())
        self.assertIn("身处地下", skill._trip_work_block(state))
        world.st["pos"][1] = 62
        state.set_status(world.status())
        self.assertFalse(skill.can_start(state))

        world.st["health"] = 6.1
        state.set_status(world.status())
        self.assertTrue(skill.can_start(state))

    def test_nearby_exposed_iron_can_be_mined_and_smelted_without_descending(self):
        ore = (2, 64, 0)
        furnace = (1, 64, 1)
        world = IronWorld(blocks={ore: "iron_ore", furnace: "furnace"},
                          views=[view(), view(output=1), view()])
        world.st.update(health=6.0, armor_points=0)
        ex, state = world.session()
        memo_for(state).record_station("furnace", furnace, scope="camp")
        voxel_cache_for(state).ingest_find_blocks(world.find_blocks(types=["iron_ore"]), client=world)
        skill = SmeltIron(count=LONG_TRIP_COUNT)

        self.assertTrue(skill.can_start(state))
        with patch("mcagent.skills.iron.time.sleep"):
            drive(skill, ex, state)

        self.assertEqual(state.count("iron_ingot"), 1)
        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [ore])
        self.assertNotIn("move_to", ex.acts)

    def test_missing_cached_surface_ore_does_not_fall_back_to_a_shaft(self):
        ore = (2, 64, 0)
        world = IronWorld(blocks={ore: "iron_ore"})
        world.st.update(health=6.0, armor_points=0)
        ex, state = world.session()
        voxel_cache_for(state).ingest_find_blocks(world.find_blocks(types=["iron_ore"]), client=world)
        skill = SmeltIron(count=LONG_TRIP_COUNT)
        del world.blocks[ore]

        self.assertTrue(skill.can_start(state))
        with self.assertRaisesRegex(Replan, "暂缓下矿寻铁"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])


class ExhaustedIronReturnTests(unittest.TestCase):
    def shaft(self, *, surface_blocks=None, views=None):
        trail = ((-40.5, 64, 0.5), (-27.5, 42, 0.5), (-14.5, 20, 0.5), (-0.5, -2, 0.5))
        blocks = {(x, y - 1, z): "stone" for x, y, z in map(block_cell, trail)}
        blocks.update({(x, y + 2, z): "stone" for x, y, z in map(block_cell, trail[1:])})
        blocks.update(surface_blocks or {})
        world = IronWorld(blocks=blocks, views=views)
        world.st.update(dimension="overworld", pos=list(trail[-1]))
        ex, state = world.session()
        record_mine_trail(state, trail, scope=state.world_scope())
        _exhausted_shafts_for(world, "overworld").add((-1, 0))
        return world, ex, state, trail[0]

    def test_cross_chunk_return_without_ore_holds_prospecting_until_cooldown_expires(self):
        world, ex, state, surface = self.shaft()
        skill = SmeltIron(count=LONG_TRIP_COUNT)

        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)

        self.assertEqual(tuple(state.pos), surface)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(_exhausted_shafts_for(world, "overworld"), {(-1, 0)})
        error = caught.exception
        self.assertEqual(error.wake_on, "cooldown")
        self.assertIn("返表落地区块 (-3, 0)", error.searched_volume)
        now = 100.0
        planner = RulePlanner(clock=lambda: now)
        planner.record_environment_block(skill, error, state)
        planner.refresh_environment_blocks(state)
        self.assertIs(planner.environment_block(skill.goal), error)
        now += error.retry_after_s
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.goal))

    def test_cross_chunk_return_to_a_flooded_chunk_keeps_the_landing_chunk_block(self):
        world, ex, state, surface = self.shaft()
        _flooded_chunks_for(world, "overworld").add((-3, 0))

        with self.assertRaises(EnvBlocked) as caught:
            drive(SmeltIron(count=LONG_TRIP_COUNT), ex, state)

        self.assertEqual(tuple(state.pos), surface)
        self.assertEqual(caught.exception.wake_on, "chunk_moved")
        self.assertEqual(caught.exception.missing_predicate, "dry_iron_shaft")
        self.assertIn("(-3, 0)", caught.exception.searched_volume)

    def test_cross_chunk_return_mines_reachable_surface_iron_in_same_dispatch(self):
        ore, furnace = (-39, 64, 0), (-41, 64, 1)
        _, ex, state, surface = self.shaft(
            surface_blocks={ore: "iron_ore", furnace: "furnace"}, views=[view(), view(output=1), view()],
        )
        memo_for(state).record_station("furnace", furnace, scope="camp")

        with patch("mcagent.skills.iron.time.sleep"):
            drive(SmeltIron(count=LONG_TRIP_COUNT), ex, state)

        self.assertEqual(state.count("iron_ingot"), 1)
        calls = ex.client.calls
        return_index = next(i for i, (op, args) in enumerate(calls)
                            if op == "move_to" and tuple(args["pos"]) == surface)
        self.assertEqual([tuple(args["pos"]) for op, args in calls[return_index + 1:] if op == "dig"], [ore])
