"""C-1530：候选期支线准入、白天路线前方敌情与同因环境失败冷却。"""
from __future__ import annotations

import unittest

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.side_target_gate import (
    SURFACE_ROUTE_LIMIT_M, iron_tools_redundant, side_goal_entry_blocked,
)
from mcagent.planner.objective import Objective, collect_objective_candidates, resolve_objective
from mcagent.runtime import State
from mcagent.skills import REGISTRY
from mcagent.skills import landmark_nav as nav
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.world_memo import memo_for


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


class _MemoCase(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        _COOLDOWN.clear()
        self.addCleanup(_COOLDOWN.clear)


class DeepDarkEntryGateTests(_MemoCase):
    def test_goal_is_not_a_candidate_without_a_deep_dark_anchor(self):
        state = _state()
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1, "slot": 0}]})
        ledger = (GOAL_MAP["avoid_vibration"], GOAL_MAP["kill_mob_near_sculk_catalyst"])
        menu, suspended = collect_objective_candidates(state, ledger=ledger)
        self.assertEqual(menu, [])
        self.assertEqual({row.goal_id for row in suspended}, {g.id for g in ledger})

    def test_deep_dark_anchor_without_a_known_mine_is_still_rejected(self):
        state = _state()
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1, "slot": 0}]})
        memo = memo_for(state)
        memo.record_landmark("deep_dark", (8, -40, 0))
        goal = GOAL_MAP["avoid_vibration"]
        self.assertIn("矿井或矿道", side_goal_entry_blocked(goal, state, state.st, memo, registry=REGISTRY))
        menu, _ = collect_objective_candidates(state, ledger=(goal,))
        self.assertEqual(menu, [])

    def test_recorded_shaft_still_allows_the_deep_dark_side_action(self):
        state = _state()
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1, "slot": 0}]})
        memo = memo_for(state)
        memo.record_landmark("deep_dark", (8, -40, 0))
        memo.set_mine_shaft((0, 64, 0), lowest_pos=(0, -40, 0))
        # C-1561：群系锚点不等于目标坐标，记忆里要有幽匿方块坐标才会真的走到目标。
        memo.record_landmark("sculk_sensor", (8, -40, 0))
        self.assertEqual(side_goal_entry_blocked(GOAL_MAP["avoid_vibration"], state, state.st, memo,
                                                 registry=REGISTRY), "")
        menu, _ = collect_objective_candidates(state, ledger=(GOAL_MAP["avoid_vibration"],))
        self.assertIn("avoid_vibration", {row.goal_id for row in menu})

    def test_deep_dark_biome_without_a_sculk_target_is_not_a_candidate(self):
        """C-1561：只有深暗群系、没有幽匿方块坐标时不再送进菜单白跑。"""
        state = _state()
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1, "slot": 0}]})
        memo = memo_for(state)
        memo.record_landmark("deep_dark", (8, -40, 0))
        memo.set_mine_shaft((0, 64, 0), lowest_pos=(0, -40, 0))
        reason = side_goal_entry_blocked(GOAL_MAP["avoid_vibration"], state, state.st, memo, registry=REGISTRY)
        self.assertIn("目标坐标", reason)
        menu, _ = collect_objective_candidates(state, ledger=(GOAL_MAP["avoid_vibration"],))
        self.assertEqual(menu, [])


class SurfaceRouteGateTests(_MemoCase):
    def setUp(self) -> None:
        super().setUp()
        self.state = _state()
        self.state.set_inventory({"items": [
            {"name": "shears", "count": 1, "slot": 0},
            {"name": "copper_block", "count": 1, "slot": 1},
        ]})
        self.memo = memo_for(self.state)

    def test_post_diamond_side_trip_keeps_its_roi_priced_long_route(self):
        self.memo.record_landmark("bee_nest", (int(SURFACE_ROUTE_LIMIT_M) + 56, 64, 0))
        self.assertEqual(
            side_goal_entry_blocked(GOAL_MAP["wax_on"], self.state, self.state.st, self.memo,
                                     registry=REGISTRY, side_trip=True),
            "",
        )

    def test_surface_landmark_beyond_the_route_cap_is_rejected(self):
        self.memo.record_landmark("bee_nest", (int(SURFACE_ROUTE_LIMIT_M) + 56, 64, 0))
        reason = side_goal_entry_blocked(GOAL_MAP["wax_on"], self.state, self.state.st, self.memo, registry=REGISTRY)
        self.assertIn("超过 64 格", reason)

    def test_surface_landmark_inside_the_route_cap_is_allowed(self):
        self.memo.record_landmark("bee_nest", (int(SURFACE_ROUTE_LIMIT_M) - 4, 64, 0))
        self.assertEqual(
            side_goal_entry_blocked(GOAL_MAP["wax_on"], self.state, self.state.st, self.memo, registry=REGISTRY), "",
        )


class IronToolsRedundancyTests(_MemoCase):
    ledger = (GOAL_MAP["iron_tools"],)

    def test_diamond_pick_keeps_iron_tools_out_of_the_menu(self):
        state = _state()
        state.set_inventory({"items": [
            {"name": "diamond_pickaxe", "count": 1, "slot": 0},
            {"name": "iron_ingot", "count": 3, "slot": 1},
        ]})
        self.assertTrue(iron_tools_redundant(state))
        menu, _ = collect_objective_candidates(state, ledger=self.ledger)
        self.assertNotIn("iron_tools", {row.goal_id for row in menu})
        objective, errors = resolve_objective({"goal_id": "iron_tools"}, state, ledger=self.ledger)
        self.assertIsNone(objective)
        self.assertIn("已持有铁镐或钻石镐", errors[0])

    def test_missing_iron_pick_keeps_the_upgrade_candidate(self):
        state = _state()
        state.set_inventory({"items": [
            {"name": "stone_pickaxe", "count": 1, "slot": 0},
            {"name": "iron_ingot", "count": 3, "slot": 1},
        ]})
        self.assertFalse(iron_tools_redundant(state))
        menu, _ = collect_objective_candidates(state, ledger=self.ledger)
        self.assertIn("iron_tools", {row.goal_id for row in menu})


class LandmarkTravelFrontTests(_MemoCase):
    def _status(self, mob_pos, *, name="zombie", hp=12, yaw=0.0):
        import math

        return {
            "ready": True, "alive": True, "on_ground": True, "on_fire": False, "in_water": False,
            "submerged": False, "in_lava": False, "in_vehicle": False,
            "dimension": "overworld", "is_day": True, "health": hp, "food": 20,
            "pos": [0.5, 64.0, 0.5], "yaw": yaw,
            "nearest_hostile": {"name": name, "pos": mob_pos,
                                "dist": round(math.dist((0.5, 64.0, 0.5), mob_pos), 2)},
        }

    def test_zombie_six_blocks_behind_does_not_block_day_travel(self):
        state = _state()
        self.assertTrue(nav.landmark_travel_ready(state, self._status([0.5, 64.0, 6.5]), night=False))

    def test_six_block_hostile_ahead_no_longer_blocks_day_travel(self):
        """C-1561：白天血量≥12、饱食≥10 时只拦贴身敌怪，6 格外的不再挂起。"""
        state = _state()
        self.assertTrue(nav.landmark_travel_ready(state, self._status([0.5, 64.0, -5.5]), night=False))

    def test_point_blank_hostile_still_blocks_day_travel(self):
        state = _state()
        self.assertFalse(nav.landmark_travel_ready(state, self._status([0.5, 64.0, -1.5]), night=False))

    def test_route_destination_decides_ahead_instead_of_the_stale_yaw(self):
        state = _state()
        # C-1561 只在血量不足 12 时才回落到按路线方向判断；贴身敌怪则不分方向。
        st = self._status([0.5, 64.0, 6.5], hp=11)
        self.assertTrue(nav.landmark_travel_ready(state, st, night=False, dest=(0, 64, -20)))
        self.assertFalse(nav.landmark_travel_ready(state, st, night=False, dest=(0, 64, 20)))

    def test_daytime_enderman_spider_and_other_layer_hostiles_do_not_block(self):
        state = _state()
        self.assertTrue(nav.landmark_travel_ready(state, self._status([0.5, 64.0, -5.5], name="enderman"), night=False))
        self.assertTrue(nav.landmark_travel_ready(state, self._status([0.5, 64.0, -5.5], name="spider"), night=False))
        self.assertTrue(nav.landmark_travel_ready(state, self._status([0.5, 68.0, -5.5]), night=False))

    def test_low_daytime_health_still_blocks(self):
        state = _state()
        self.assertFalse(nav.landmark_travel_ready(state, self._status([0.5, 64.0, 6.5], hp=6), night=False))

    def test_night_keeps_the_stricter_health_and_clearance_gate(self):
        state = _state()
        self.assertFalse(nav.landmark_travel_ready(state, self._status([0.5, 64.0, -5.5], hp=12), night=True))
        self.assertTrue(nav.landmark_travel_ready(state, self._status([0.5, 64.0, -20.0], hp=12), night=True))


class RepeatedSideEnvFailTests(_MemoCase):
    def _planner(self):
        return CampaignPlanner(ledger=(GOAL_MAP["wax_on"], GOAL_MAP["form_obsidian"]), clock=lambda: 100.0)

    def _switch(self, planner, detail, now):
        orch = planner._strategy
        orch._last_failure_detail["wax_on"] = detail
        orch.current_objective = Objective(goal_id="wax_on", budget_s=180.0, source="rule", started_at=now)
        return orch._switch_objective(
            _state(), trigger="env_blocked", old_outcome="env_blocked", failure_kind="env_blocked", now=now,
        )

    def test_three_same_reason_blocks_hold_the_side_goal_for_twenty_minutes(self):
        planner = self._planner()
        for offset in (0.0, 60.0):
            self._switch(planner, "harvest_honey_wax: 地标安全出行条件不足", 100.0 + offset)
        self.assertNotIn("wax_on", planner.rules._side_trip_holds)
        self._switch(planner, "harvest_honey_wax: 地标安全出行条件不足", 220.0)
        self.assertEqual(planner.rules._side_trip_holds["wax_on"], 220.0 + 1200.0)
        self.assertIn("wax_on", planner._strategy.side_trip_holds(1300.0))
        self.assertNotIn("wax_on", planner._strategy.side_trip_holds(220.0 + 1200.0))

    def test_different_reasons_do_not_accumulate(self):
        planner = self._planner()
        for offset, detail in ((0.0, "地标安全出行条件不足"), (60.0, "未找到蜂巢或蜂箱"), (120.0, "地标安全出行条件不足")):
            self._switch(planner, f"harvest_honey_wax: {detail}", 100.0 + offset)
        self.assertNotIn("wax_on", planner.rules._side_trip_holds)


if __name__ == "__main__":
    unittest.main()
