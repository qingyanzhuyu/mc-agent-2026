"""C-1539: local mine pick prep must share the exec-time safety gate."""
import time
import unittest

from mcagent.loop.starter_skills import CraftGear
from mcagent.runtime import EnvBlocked
from mcagent.skills import mine_return
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_loop_soak import RichGridWorld


def _mine_world(*, hostile_dist=None, is_day=True, health=20):
    world = RichGridWorld(
        pos=(0.5, 59.0, 0.5),
        blocks={(0, 61, 0): "stone"},
        items={"cobblestone": 3, "stick": 2},
    )
    world.st["is_day"] = is_day
    world.st["health"] = health
    if hostile_dist is not None:
        world.st["nearest_hostile"] = {
            "id": 7, "name": "creeper", "dist": hostile_dist, "pos": [hostile_dist, 59.0, 0.5],
        }
    ex, state = world.session()
    memo_for(state).set_mine_shaft([8, 90, 0], lowest_y=59, lowest_pos=[0, 59, 0])
    return world, ex, state


class MinePickPrepSafetyGateTests(unittest.TestCase):
    def test_near_hostile_blocks_local_prep_despite_affordable_recipe(self):
        world, ex, state = _mine_world()
        self.assertEqual(mine_return.mine_pick_prep_item(state), "stone_pickaxe")
        self.assertFalse(mine_return.mine_pick_prep_unsafe(state))

        world.st["nearest_hostile"] = {"id": 7, "name": "creeper", "dist": 4.0, "pos": [4.5, 59.0, 0.5]}
        state.refresh_status(ex.client, max_age_s=0)
        self.assertTrue(mine_return.mine_pick_prep_unsafe(state))
        self.assertIsNone(mine_return.mine_pick_prep_item(state))
        self.assertIsNone(mine_return.mine_pick_prep_item(state, stone_plus=True))

    def test_night_low_hp_blocks_local_prep_until_hp_recovers(self):
        world, ex, state = _mine_world(is_day=False, health=10)
        self.assertIsNone(mine_return.mine_pick_prep_item(state))

        world.st["health"] = 16
        state.refresh_status(ex.client, max_age_s=0)
        self.assertEqual(mine_return.mine_pick_prep_item(state), "stone_pickaxe")

    def test_safe_mode_blocks_local_prep(self):
        world, ex, state = _mine_world()
        state.safe_mode_until = time.monotonic() + 30.0
        self.assertIsNone(mine_return.mine_pick_prep_item(state))


class CraftGearHandbackTests(unittest.TestCase):
    def test_prep_skill_hands_back_instead_of_crafting_at_dangerous_stance(self):
        world, ex, state = _mine_world(hostile_dist=4.0)
        skill = CraftGear.for_pickaxe_prep("stone_pickaxe", local=True)

        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)

        self.assertEqual(caught.exception.missing_predicate, "mine_local_pick_safe_stance")
        self.assertEqual(ex.acts, [])
        self.assertEqual([op for op, _ in world.calls if op == "craft"], [])


if __name__ == "__main__":
    unittest.main()
