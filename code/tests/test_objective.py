from dataclasses import replace
import math
import unittest

from mcagent.loop import GOAL_MAP, CampaignPlanner
from mcagent.planner.objective import Objective, collect_objective_candidates
from mcagent.runtime import State
from mcagent.skills.world_memo import memo_for


def _state(**items: int) -> State:
    state = State()
    state.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "is_day": True})
    state.set_inventory({"items": [
        {"name": item, "count": count, "slot": slot}
        for slot, (item, count) in enumerate(items.items())
    ]})
    return state


class ObjectiveRankingTests(unittest.TestCase):
    def test_empty_inventory_prefers_early_milestones_to_diamond_armor(self) -> None:
        state = _state()
        planner = CampaignPlanner(strategy="rule")
        candidates, _ = collect_objective_candidates(state)
        by_id = {c.goal_id: c for c in candidates}
        self.assertGreater(by_id["upgrade_tools"].marginal_roi, by_id["shiny_gear"].marginal_roi)
        self.assertIn(planner.rule_objective(state).goal_id, {"mine_stone", "upgrade_tools", "smelt_iron"})

    def test_fresh_iron_prioritizes_pickaxe_then_armor_over_diamond_route(self) -> None:
        supplies = dict(crafting_table=1, oak_log=3, cobblestone=8, stone_pickaxe=1,
                        stone_sword=1, furnace=1, stick=4, iron_ingot=6)
        planner = CampaignPlanner(strategy="rule")
        state = _state(**supplies)
        self.assertEqual(planner.rule_objective(state).goal_id, "iron_tools")

        state = _state(**(supplies | {"iron_pickaxe": 1, "iron_ingot": 4}))
        self.assertEqual(planner.rule_objective(state).goal_id, "obtain_armor")

    def test_geared_bot_takes_quick_iron_points_before_unscouted_diamond_armor(self) -> None:
        state = _state(iron_pickaxe=1, iron_boots=1, shield=1, water_bucket=1, iron_ingot=2,
                       stone_sword=1, crafting_table=1, cooked_beef=8, oak_log=3, cobblestone=8)
        planner = CampaignPlanner(strategy="rule")
        self.assertIn(planner.rule_objective(state).goal_id, {"deflect_arrow", "lava_bucket", "tactical_fishing"})

    def test_discount_counts_shared_prerequisite_once_and_does_not_pay_for_earned_score(self) -> None:
        specs = tuple(GOAL_MAP[gid] for gid in ("prep_wood", "prep_wooden_pickaxe", "mine_stone", "upgrade_tools"))
        # Previously earned the wood/stone milestones, but lost the wooden pickaxe. Replacing it costs time.
        wooden_pickaxe = replace(specs[1], score=5, done_advancements=("test:wooden_pickaxe",))
        candidates, _ = collect_objective_candidates(
            _state(oak_log=3), ledger=(specs[0], wooden_pickaxe, *specs[2:]),
            completed_advs={"test:wooden_pickaxe"},
        )
        upgrade = next(c for c in candidates if c.goal_id == "upgrade_tools")
        cost = 15 + 25 + 20
        self.assertAlmostEqual(upgrade.marginal_roi, (5 * math.exp(-40 / 600) + 5 * math.exp(-60 / 600)) / cost * 0.85**2)
        self.assertEqual(upgrade.est_remaining_cost_s, cost)

    def test_unscouted_wax_yields_to_available_iron_and_returns_after_discovery(self) -> None:
        wax = replace(GOAL_MAP["wax_on"], prereq_goals=(), est_cost_s=10)
        tools = replace(GOAL_MAP["iron_tools"], prereq_goals=())
        state = _state(shears=1, iron_ingot=6, stick=2, crafting_table=1)
        planner = CampaignPlanner(strategy="rule", ledger=(wax, tools))

        candidates, _ = collect_objective_candidates(state, ledger=(wax, tools))
        self.assertEqual([c.goal_id for c in candidates], ["iron_tools", "wax_on"])
        self.assertEqual(planner.rule_objective(state).goal_id, "iron_tools")
        self.assertEqual(planner.rule_objective(state, exclude_goals={"iron_tools"}).goal_id, "wax_on")

        memo_for(state).record_landmark("beehive", [8, 64, 4])
        self.assertEqual(planner.rule_objective(state).goal_id, "wax_on")

    def test_budget_switch_prefers_nearby_scoring_goal_to_higher_roi_deep_chain(self) -> None:
        state = _state(oak_log=3, iron_ingot=6, crafting_table=1, stick=2)
        stalled = replace(GOAL_MAP["shiny_gear"], prereq_goals=())
        quick = replace(GOAL_MAP["obtain_armor"], prereq_goals=())
        steps = tuple(
            replace(GOAL_MAP["prep_wood"], id=gid, prereq_goals=prereqs, done_items=(), est_cost_s=15)
            for gid, prereqs in (("prep_a", ()), ("prep_b", ("prep_a",)))
        )
        deep = replace(GOAL_MAP["enchant_item"], prereq_goals=("prep_b",), est_cost_s=20)
        planner = CampaignPlanner(strategy="rule", ledger=(stalled, quick, *steps, deep), clock=lambda: 130.0)
        self.assertEqual(planner.rule_objective(state, exclude_goals={stalled.id}).goal_id, deep.id)

        planner.set_objective(Objective(stalled.id, 120.0, "旧目标超时", "rule", 0.0))
        decision = planner.select(state, [])
        self.assertEqual(decision.objective_trigger, "budget_exceeded")
        self.assertEqual(decision.objective.goal_id, quick.id)
