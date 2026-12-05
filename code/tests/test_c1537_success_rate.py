"""C-1537：选目标按历史成功率折算、主线久滞轮支线、饿着不开支线（verified: offline）。"""
from __future__ import annotations

import time
import unittest

from mcagent.loop import GOAL_MAP, CampaignPlanner, reset_world_memo
from mcagent.loop.context import ObjectiveRecord
from mcagent.loop.goal_success import (
    STALLED_SIDE_MAX_BUDGET_S, STALLED_SIDE_MIN_BUDGET_S, GoalSuccessLedger, hungry_without_food,
)
from mcagent.planner.objective import collect_objective_candidates, resolve_objective
from mcagent.runtime import State
from mcagent.skills.world_memo import memo_for

SMELTED = "minecraft:story/smelt_iron"
IRON_TOOLS = "minecraft:story/iron_tools"
_STALL_S = 45 * 60.0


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


def _stock(state: State, **items) -> State:
    state.set_inventory({"items": [
        {"name": name, "count": count, "slot": slot} for slot, (name, count) in enumerate(items.items())
    ]})
    return state


def _see_fish(state: State, *, distance: float = 12.0) -> None:
    memo_for(state).record_objective_entities(state.world_scope(), [
        {"id": 7, "name": "cod", "pos": [0.5 + distance, 64, 0.5], "health": 3},
    ])


def _see_lava(state: State, pos=(3, 64, 1)) -> None:
    memo_for(state).ingest_find_blocks({
        "blocks": [{"name": "lava", "pos": pos, "properties": {"level": 0}}],
    }, dimension="overworld")


def _planner(*goal_ids: str, completed=()) -> CampaignPlanner:
    planner = CampaignPlanner(strategy="rule", ledger=tuple(GOAL_MAP[gid] for gid in goal_ids))
    planner.rules.completed_advancements.update(completed)
    return planner


def _fishing_state(**overrides) -> State:
    state = _stock(_state(**overrides), iron_pickaxe=1, bucket=1)
    _see_fish(state)
    _see_lava(state)
    return state


class SuccessRateTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()

    def test_laplace_sinks_a_goal_that_keeps_losing(self):
        ledger = GoalSuccessLedger()
        for _ in range(10):
            ledger.record_outcome("tactical_fishing", gained=False)
        for gained in (True, False, False):
            ledger.record_outcome("lava_bucket", gained=gained)
        rates = ledger.rates()
        self.assertAlmostEqual(rates["tactical_fishing"], 1 / 12)
        self.assertAlmostEqual(rates["lava_bucket"], 2 / 5)
        self.assertLess(rates["tactical_fishing"], rates["lava_bucket"])
        # 全队长跑遥测（episodes/hits）与本局台账合并计数。
        cross_run = GoalSuccessLedger().rates({"crafter": {"episodes": 30, "hits": 0}})
        self.assertAlmostEqual(cross_run["crafter"], 1 / 32)

    def test_success_rate_reorders_equal_roi_candidates_and_is_logged(self):
        state = _fishing_state()
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "lava_bucket", "tactical_fishing"))
        completed = {SMELTED, IRON_TOOLS}
        menu, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
        baseline = {c.goal_id: c.marginal_roi for c in menu}
        self.assertAlmostEqual(baseline["tactical_fishing"], baseline["lava_bucket"])
        scaled, _ = collect_objective_candidates(
            state, ledger=ledger, completed_advs=completed,
            goal_success={"tactical_fishing": 1 / 12, "lava_bucket": 2 / 5},
        )
        by_goal = {c.goal_id: c for c in scaled}
        self.assertLess(by_goal["tactical_fishing"].marginal_roi, by_goal["lava_bucket"].marginal_roi)
        self.assertAlmostEqual(by_goal["tactical_fishing"].success_rate, 1 / 12)

        planner = _planner("smelt_iron", "lava_bucket", "tactical_fishing", completed=completed)
        for _ in range(10):
            planner._strategy.goal_success.record_outcome("tactical_fishing", gained=False)
        for gained in (True, False, False):
            planner._strategy.goal_success.record_outcome("lava_bucket", gained=gained)
        objective = planner.rule_objective(state)
        self.assertEqual(objective.goal_id, "lava_bucket")
        self.assertIn("成功率0.40", objective.why)


class MainlineStallTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()

    def _stalled(self, planner: CampaignPlanner) -> None:
        orch = planner._strategy
        orch._last_score_gain_at = time.monotonic() - _STALL_S - 60.0
        for outcome in ("env_blocked", "budget_exceeded", "max_fails"):
            orch.recent_objectives.append(ObjectiveRecord(goal_id="lava_bucket", outcome=outcome))

    def test_stalled_mainline_rotates_to_a_nearby_side_trip(self):
        state = _fishing_state()
        completed = {SMELTED, IRON_TOOLS}
        planner = _planner("smelt_iron", "lava_bucket", "tactical_fishing", completed=completed)
        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")

        self._stalled(planner)
        objective = planner.rule_objective(state)
        self.assertEqual(objective.goal_id, "tactical_fishing")
        self.assertGreaterEqual(objective.budget_s, STALLED_SIDE_MIN_BUDGET_S)
        self.assertLessEqual(objective.budget_s, STALLED_SIDE_MAX_BUDGET_S)
        self.assertIn("成功率", objective.why)
        self.assertIn("主线久滞轮支线", objective.why)

        # 每个支线只轮一段：同一窗口内再选不会立刻重复，回到主线等下一轮。
        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")

    def test_no_side_rotation_before_the_45_minute_anchor(self):
        state = _fishing_state()
        planner = _planner("smelt_iron", "lava_bucket", "tactical_fishing", completed={SMELTED, IRON_TOOLS})
        orch = planner._strategy
        orch.recent_objectives.extend(
            ObjectiveRecord(goal_id="lava_bucket", outcome="env_blocked") for _ in range(3)
        )
        self.assertFalse(orch.mainline_stall_active(state, time.monotonic()))
        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")


class HungrySideTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_world_memo()

    def test_hungry_without_food_blocks_every_side_trip(self):
        state = _fishing_state(food=10)
        self.assertTrue(hungry_without_food(state, state.st))
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "lava_bucket", "tactical_fishing"))
        menu, suspended = collect_objective_candidates(state, ledger=ledger, completed_advs={SMELTED, IRON_TOOLS})
        self.assertNotIn("tactical_fishing", {c.goal_id for c in menu})
        self.assertIn("tactical_fishing", {row.goal_id for row in suspended if row.missing_predicate == "side_hungry"})
        planner = _planner("smelt_iron", "lava_bucket", "tactical_fishing", completed={SMELTED, IRON_TOOLS})
        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")

        # 补粮成功后才重新允许支线。
        _stock(state, iron_pickaxe=1, bucket=1, cooked_beef=4)
        state.set_status({**state.st, "food": 10})
        self.assertFalse(hungry_without_food(state, state.st))
        menu, _ = collect_objective_candidates(state, ledger=ledger, completed_advs={SMELTED, IRON_TOOLS})
        self.assertIn("tactical_fishing", {c.goal_id for c in menu})

    def test_hungry_llm_choice_of_a_side_trip_is_rejected(self):
        state = _fishing_state(food=10)
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "lava_bucket", "tactical_fishing"))
        objective, errors = resolve_objective(
            {"goal_id": "tactical_fishing", "budget_s": 240, "why": "钓一条鱼"},
            state, ledger=ledger, completed_advs={SMELTED, IRON_TOOLS},
        )
        self.assertIsNone(objective)
        self.assertTrue(any("饱食" in err for err in errors), errors)


if __name__ == "__main__":
    unittest.main()
