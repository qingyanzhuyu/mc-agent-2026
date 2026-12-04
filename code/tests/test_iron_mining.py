import time
import unittest
from unittest.mock import patch

from mcagent.runtime import Replan
from mcagent.skills.iron import LONG_TRIP_COUNT, SmeltIron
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
