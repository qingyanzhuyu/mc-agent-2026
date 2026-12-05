"""C-1543: in-mine pick prep must apply the 8/10 m work gate before dispatch, not only at craft time."""
import unittest

from mcagent.loop.starter_skills import CraftGear
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import mine_return
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_loop_soak import RichGridWorld


def _mine_world(*, hostile_dist=None, is_day=True, health=20, items=None):
    world = RichGridWorld(
        pos=(0.5, 59.0, 0.5),
        blocks={(0, 61, 0): "stone"},
        items={"cobblestone": 3, "stick": 2} if items is None else items,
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


class MinePickPrepDistanceGateTests(unittest.TestCase):
    def test_creeper_at_five_and_a_half_meters_blocks_local_prep(self):
        world, ex, state = _mine_world(hostile_dist=5.5)
        self.assertTrue(mine_return.mine_pick_prep_unsafe(state))
        self.assertTrue(mine_return.mine_pick_prep_safety_blocked(state))
        self.assertIsNone(mine_return.mine_pick_prep_item(state))
        self.assertIsNone(mine_return.mine_pick_prep_item(state, stone_plus=True))

    def test_daytime_gate_reopens_just_past_eight_meters(self):
        world, ex, state = _mine_world(hostile_dist=8.5)
        self.assertFalse(mine_return.mine_pick_prep_unsafe(state))
        self.assertEqual(mine_return.mine_pick_prep_item(state), "stone_pickaxe")

    def test_night_keeps_ten_meter_clearance(self):
        world, ex, state = _mine_world(hostile_dist=8.5, is_day=False)
        self.assertIsNone(mine_return.mine_pick_prep_item(state))
        world.st["nearest_hostile"] = {"id": 7, "name": "creeper", "dist": 10.5, "pos": [10.5, 59.0, 0.5]}
        state.refresh_status(ex.client, max_age_s=0, force_network=True)
        self.assertEqual(mine_return.mine_pick_prep_item(state), "stone_pickaxe")

    def test_night_low_hp_blocks_until_fourteen(self):
        world, ex, state = _mine_world(is_day=False, health=13)
        self.assertIsNone(mine_return.mine_pick_prep_item(state))
        world.st["health"] = 14
        state.refresh_status(ex.client, max_age_s=0, force_network=True)
        self.assertEqual(mine_return.mine_pick_prep_item(state), "stone_pickaxe")


class PickaxePrepSafetyHelperTests(unittest.TestCase):
    def test_blocked_only_when_the_threat_gate_is_the_missing_piece(self):
        world, ex, state = _mine_world(hostile_dist=5.5)
        self.assertTrue(mine_return.mine_pick_prep_safety_blocked(state))
        self.assertTrue(mine_return.mine_pick_prep_safety_blocked(state, stone_plus=True))

        world.items["stone_pickaxe"] = 1
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        self.assertFalse(mine_return.mine_pick_prep_safety_blocked(state))

    def test_surface_stance_is_not_mine_pick_prep(self):
        world = RichGridWorld(pos=(0.5, 59.0, 0.5), items={"cobblestone": 3, "stick": 2})
        world.st["nearest_hostile"] = {"id": 7, "name": "creeper", "dist": 5.5, "pos": [5.5, 59.0, 0.5]}
        ex, state = world.session()
        self.assertIsNone(mine_return.mine_pick_prep_item(state))
        self.assertFalse(mine_return.mine_pick_prep_safety_blocked(state))


class CraftGearHandbackTests(unittest.TestCase):
    def test_stone_plus_prep_hands_back_instead_of_zero_second_replan(self):
        world, ex, state = _mine_world(hostile_dist=5.5)
        skill = CraftGear.for_pickaxe_prep("stone_pickaxe", local=True, stone_plus=True)

        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)

        self.assertEqual(caught.exception.missing_predicate, "mine_local_pick_safe_stance")
        self.assertEqual(ex.acts, [])
        self.assertEqual([op for op, _ in world.calls if op == "craft"], [])

    def test_any_pick_prep_hands_back_at_same_stance(self):
        world, ex, state = _mine_world(hostile_dist=5.5)
        skill = CraftGear.for_pickaxe_prep("stone_pickaxe", local=True)

        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)

        self.assertEqual(caught.exception.missing_predicate, "mine_local_pick_safe_stance")
        self.assertEqual(ex.acts, [])

    def test_missing_materials_still_replan(self):
        world, ex, state = _mine_world(items={"stick": 2})
        skill = CraftGear.for_pickaxe_prep("stone_pickaxe", local=True, stone_plus=True)

        with self.assertRaises(Replan) as caught:
            drive(skill, ex, state)

        self.assertNotIsInstance(caught.exception, EnvBlocked)


if __name__ == "__main__":
    unittest.main()
