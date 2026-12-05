"""C-1561：支线预检只挡真危险；缺镐/缺目标的支线不再被选上。"""
from __future__ import annotations

import unittest

from mcagent.runtime import Replan, State
from mcagent.skills.iron_lava import _grounded_cell
from mcagent.skills.landmark_nav import _day_travel_open, trial_mine_tunnel_ready
from mcagent.skills.nether import MineObsidian
from mcagent.skills.survival_camp import _bed_craft_blocker
from mcagent.skills.t2_overworld import fishing_stance_safe
from mcagent.skills.testing import GridWorld
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for, reset_all_world_memos

from test_stage2_overworld import OverworldTestWorld


def _state(**overrides) -> State:
    state = State()
    base = {
        "ready": True, "alive": True, "health": 20, "food": 20, "is_day": True,
        "dimension": "overworld", "pos": [0.5, 64, 0.5], "on_ground": True,
    }
    base.update(overrides)
    state.set_status(base)
    state.set_inventory({"items": []})
    return state


class FishingStanceRelaxTests(unittest.TestCase):
    """C-1561 ①：任何脚下实心的岸边都算捞鱼站位；夜里只要求有顶。"""

    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    @staticmethod
    def _world(*, pos=(0.5, -20.0, 0.5), day=True, blocks=None):
        world = OverworldTestWorld(pos=pos, blocks=blocks or {(0, -21, 0): "stone"})
        world.st.update(is_day=day, time_of_day=6000 if day else 16000, health=20, food=20,
                        on_ground=True, in_water=False, submerged=False)
        return world

    def test_daytime_mine_bank_is_no_longer_rejected(self):
        world = self._world()
        ex, state = world.session()
        memo_for(state).set_mine_shaft((0, -18, 0), lowest_pos=(0, -20, 0),
                                       route=[(0, -18, 0), (0, -19, 0), (0, -20, 0)])
        # 旧门槛会因“在自家矿道里”直接判否；新门槛只认脚下实心与真危险。
        from mcagent.skills.mine_return import is_in_known_mine

        self.assertTrue(is_in_known_mine(state, (0.5, -20.0, 0.5)))
        self.assertTrue(fishing_stance_safe(state, state.st))

    def test_night_bank_needs_a_roof_or_a_known_mine(self):
        open_world = self._world(pos=(0.5, 64.0, 0.5), day=False, blocks={(0, 63, 0): "stone"})
        _, open_state = open_world.session()
        self.assertFalse(fishing_stance_safe(open_state, open_state.st))

        mine = self._world(day=False)
        _, mine_state = mine.session()
        memo_for(mine_state).set_mine_shaft((0, -18, 0), lowest_pos=(0, -20, 0),
                                            route=[(0, -18, 0), (0, -19, 0), (0, -20, 0)])
        self.assertTrue(fishing_stance_safe(mine_state, mine_state.st))

    def test_night_under_an_observed_roof_is_allowed(self):
        world = self._world(pos=(0.5, 64.0, 0.5), day=False,
                            blocks={(0, 63, 0): "stone", (0, 66, 0): "stone"})
        ex, state = world.session()
        voxel_cache_for(state).get_block(world, (0, 66, 0), dimension="overworld")
        self.assertTrue(fishing_stance_safe(state, state.st))

    def test_submersion_lava_and_point_blank_hostiles_still_block(self):
        world = self._world()
        ex, state = world.session()
        self.assertFalse(fishing_stance_safe(state, {**state.st, "submerged": True}))
        self.assertFalse(fishing_stance_safe(state, {**state.st, "in_lava": True}))
        self.assertFalse(fishing_stance_safe(state, {**state.st, "on_fire": True}))
        self.assertFalse(fishing_stance_safe(state, {
            **state.st, "nearest_hostile": {"name": "zombie", "dist": 2.0},
        }))


class LandmarkTravelRelaxTests(unittest.TestCase):
    """C-1561 ③：白天血量≥12、饱食≥10 就出发。"""

    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    @staticmethod
    def _st(**overrides):
        st = {
            "ready": True, "alive": True, "on_ground": True, "dimension": "overworld",
            "is_day": True, "health": 12, "food": 10, "pos": [0.5, 64.0, 0.5],
            "in_water": False, "submerged": False, "in_lava": False, "on_fire": False,
            "in_vehicle": False,
        }
        st.update(overrides)
        return st

    def test_twelve_hp_and_ten_food_open_day_travel_without_other_conditions(self):
        state = _state()
        self.assertTrue(_day_travel_open(state, self._st()))
        self.assertTrue(_day_travel_open(state, self._st(
            nearest_hostile={"name": "zombie", "pos": [0.5, 64.0, 6.5], "dist": 6.0},
        )))
        self.assertFalse(_day_travel_open(state, self._st(health=11)))
        self.assertFalse(_day_travel_open(state, self._st(food=9)))
        self.assertFalse(_day_travel_open(state, self._st(is_day=False)))

    def test_point_blank_hostile_is_the_only_enemy_that_still_blocks(self):
        state = _state()
        self.assertFalse(_day_travel_open(state, self._st(
            nearest_hostile={"name": "zombie", "pos": [0.5, 64.0, 1.5], "dist": 1.5},
        )))
        self.assertTrue(_day_travel_open(state, self._st(
            nearest_hostile={"name": "zombie", "pos": [0.5, 64.0, 3.5], "dist": 3.5},
        )))


class BedCraftRelaxTests(unittest.TestCase):
    """C-1561 ④：合床原地进行，只拦 8 格内同层、有通路的敌怪。"""

    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    @staticmethod
    def _status(**overrides):
        st = {
            "ready": True, "alive": True, "on_ground": True, "dimension": "overworld",
            "is_day": False, "health": 20, "food": 20, "armor_points": 5,
            "pos": [0.5, 64.0, 0.5], "in_water": False, "submerged": False,
            "in_lava": False, "on_fire": False, "in_vehicle": False,
        }
        st.update(overrides)
        return st

    def test_twenty_four_block_hostile_is_ignored(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5))
        ex, state = world.session()
        status = self._status(nearest_hostile={"name": "zombie", "pos": [0.5, 64.0, 24.5], "dist": 24.0})
        self.assertEqual(_bed_craft_blocker(state, status), "")

    def test_hostile_on_another_layer_is_ignored(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5))
        ex, state = world.session()
        status = self._status(nearest_hostile={"name": "zombie", "pos": [0.5, 68.0, 5.5], "dist": 6.7})
        self.assertEqual(_bed_craft_blocker(state, status), "")

    def test_observed_wall_between_allows_crafting(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 65, 1): "stone", (0, 65, 2): "stone"})
        ex, state = world.session()
        for cell in ((0, 65, 1), (0, 65, 2)):
            voxel_cache_for(state).get_block(world, cell, dimension="overworld")
        status = self._status(nearest_hostile={"name": "zombie", "pos": [0.5, 64.0, 3.5], "dist": 3.0})
        self.assertEqual(_bed_craft_blocker(state, status), "")

    def test_reachable_hostile_within_eight_blocks_still_stops_crafting(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5))
        ex, state = world.session()
        status = self._status(nearest_hostile={"name": "zombie", "pos": [0.5, 64.0, 5.5], "dist": 5.0})
        self.assertIn("8 格内", _bed_craft_blocker(state, status))

    def test_low_health_without_hostiles_no_longer_stops_crafting(self):
        world = GridWorld(pos=(0.5, 64.0, 0.5))
        ex, state = world.session()
        self.assertEqual(_bed_craft_blocker(state, self._status(health=7)), "")


class LavaStanceRelaxTests(unittest.TestCase):
    """C-1561 ⑤：脚下实心且与岩浆隔一格就去装。"""

    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    @staticmethod
    def _status(**overrides):
        st = {
            "ready": True, "alive": True, "on_ground": True, "dimension": "overworld",
            "is_day": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5],
            "in_water": False, "submerged": False, "in_lava": False, "on_fire": False,
            "in_vehicle": False,
        }
        st.update(overrides)
        return st

    def test_unconfirmed_head_clearance_with_a_solid_floor_and_lava_gap_is_accepted(self):
        from mcagent.skills.iron_lava import _dry_stance

        world = GridWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 63, 0): "stone", (0, 65, 0): "occluded"})
        ex, state = world.session()
        # 头部读数未确认时旧路径直接 Replan；服务端 on_ground 与岩浆间隔足够才放行。
        self.assertFalse(_dry_stance(ex, (0, 64, 0), force=True))
        self.assertEqual(_grounded_cell(ex, self._status()), (0, 64, 0))

    def test_point_blank_lava_still_rejects_the_stance(self):
        blocks = {(0, 63, 0): "stone", (0, 65, 0): "occluded",
                  (1, 64, 0): "lava", (1, 65, 0): "lava"}
        world = GridWorld(pos=(0.5, 64.0, 0.5), blocks=blocks)
        ex, state = world.session()
        with self.assertRaises(Replan):
            _grounded_cell(ex, self._status())


class MineObsidianSelectionTests(unittest.TestCase):
    """C-1561 ⑥：没有钻石/下界合金镐时 mine_obsidian 不进候选。"""

    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    @staticmethod
    def _state(items, *, portal=True):
        state = _state()
        state.set_inventory({"items": [
            {"name": name, "count": 1, "slot": index, **extra}
            for index, (name, extra) in enumerate(items)
        ]})
        if portal:
            # 已知废弃门让技能自己的 blocked() 放行；能不能采仍取决于钻石级镐。
            memo_for(state).record_landmark("ruined_portal", (20, 64, 0))
        return state

    def test_wooden_or_stone_pick_does_not_qualify(self):
        for pick in ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe"):
            with self.subTest(pick=pick):
                state = self._state([(pick, {})])
                self.assertFalse(MineObsidian(count=10).can_start(state))

    def test_diamond_pick_qualifies(self):
        state = self._state([("diamond_pickaxe", {"durability": [1561, 1561]})])
        self.assertTrue(MineObsidian(count=10).can_start(state))

    def test_netherite_pick_qualifies(self):
        state = self._state([("netherite_pickaxe", {"durability": [2031, 2031]})])
        self.assertTrue(MineObsidian(count=10).can_start(state))

    def test_fill_bucket_mode_does_not_need_a_diamond_pick(self):
        state = self._state([("bucket", {})], portal=False)
        self.assertTrue(MineObsidian(fill_bucket=True).can_start(state))

    def test_held_obsidian_still_completes_without_a_pick(self):
        state = self._state([("obsidian", {"count": 10})], portal=False)
        self.assertTrue(MineObsidian(count=10).can_start(state))


class TrialMineTunnelRelaxTests(unittest.TestCase):
    """C-1561 ②：已知试炼密室坐标时，从当前矿道直接挖阶梯，不要求同层接入。"""

    @staticmethod
    def _world(*, pick=True):
        world = GridWorld(pos=(0.5, -20.0, 0.5), items={"stone_pickaxe": 1} if pick else {})
        world.st.update(dimension="overworld", is_day=True)
        return world

    def test_known_chambers_below_the_mine_need_no_same_level_access(self):
        world = self._world()
        ex, state = world.session()
        target = (40, -27, 0)
        self.assertTrue(trial_mine_tunnel_ready(state, state.st, (0, -20, 0), target, in_mine=True))
        self.assertFalse(trial_mine_tunnel_ready(state, state.st, (0, -20, 0), target, in_mine=False))

    def test_rising_chambers_and_missing_pick_still_defer(self):
        world = self._world()
        ex, state = world.session()
        self.assertFalse(trial_mine_tunnel_ready(state, state.st, (0, -20, 0), (40, -16, 0), in_mine=True))
        bare_world = self._world(pick=False)
        _, bare_state = bare_world.session()
        self.assertFalse(trial_mine_tunnel_ready(
            bare_state, bare_state.st, (0, -20, 0), (40, -27, 0), in_mine=True,
        ))


if __name__ == "__main__":
    unittest.main()
