"""Strategic ROI, resource priors, and recovery after a timeout."""
from dataclasses import replace
from math import exp
import unittest
from unittest.mock import patch

from mcagent.loop import GOAL_MAP, CampaignPlanner
from mcagent.planner.objective import Objective, collect_objective_candidates
from mcagent.runtime import State
from mcagent.skills import base
from mcagent.skills.world_memo import memo_for


def _state(**items: int) -> State:
    state = State()
    state.set_status({"ready": True, "alive": True, "health": 20, "food": 20,
                      "is_day": True, "dimension": "overworld"})
    state.set_inventory({"items": [
        {"name": name, "count": count, "slot": slot,
         **({"durability": [250, 250]} if name == "iron_pickaxe" else {})}
        for slot, (name, count) in enumerate(items.items())
    ]})
    return state


class ObjectiveRankingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def test_empty_inventory_starts_wood_and_stone_instead_of_diamond_armor(self) -> None:
        state = _state()
        planner = CampaignPlanner(strategy="rule")
        candidates, _ = collect_objective_candidates(state)
        self.assertNotIn("shiny_gear", {c.goal_id for c in candidates})
        decision = planner.select(state, [])
        self.assertIn(decision.objective.goal_id, {"mine_stone", "upgrade_tools", "smelt_iron"})
        self.assertEqual(decision.skill.name, "gather_wood")

    def test_fresh_iron_targets_a_quick_iron_goal_before_diamond_armor(self) -> None:
        state = _state(crafting_table=1, oak_log=3, cobblestone=8, stone_pickaxe=1,
                       stone_sword=1, furnace=1, stick=4, iron_ingot=6)
        planner = CampaignPlanner(strategy="rule")
        candidates, _ = collect_objective_candidates(state)
        by_id = {c.goal_id: c for c in candidates}
        self.assertGreater(by_id["iron_tools"].marginal_roi, by_id["obtain_armor"].marginal_roi)
        self.assertEqual(planner.rule_objective(state).goal_id, "iron_tools")

        after_pickaxe = _state(crafting_table=1, oak_log=3, cobblestone=8, iron_pickaxe=1,
                               stone_sword=1, furnace=1, stick=2, iron_ingot=4)
        # The campaign tier gate only admits the diamond route after iron tools.
        candidates, _ = collect_objective_candidates(after_pickaxe)
        by_id = {c.goal_id: c for c in candidates}
        self.assertGreater(by_id["obtain_armor"].marginal_roi, by_id["shiny_gear"].marginal_roi)
        self.assertEqual(planner.rule_objective(after_pickaxe).goal_id, "obtain_armor")

        memo_for(state).record_seen("lava", "lava", [8, 64, 4])
        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")

    def test_discount_counts_shared_prerequisite_once_and_does_not_pay_for_earned_score(self) -> None:
        wood, wooden_pickaxe, stone, upgrade = (GOAL_MAP[gid] for gid in (
            "prep_wood", "prep_wooden_pickaxe", "mine_stone", "upgrade_tools",
        ))
        # An earned advancement survives death, but its tool still has to be replaced.
        wooden_pickaxe = replace(wooden_pickaxe, score=5, done_advancements=("test:wooden_pickaxe",))
        candidates, _ = collect_objective_candidates(
            _state(oak_log=3), ledger=(wood, wooden_pickaxe, stone, upgrade),
            completed_advs={"test:wooden_pickaxe"},
        )
        candidate = next(c for c in candidates if c.goal_id == upgrade.id)
        first_score_at = wooden_pickaxe.est_cost_s + stone.est_cost_s
        total = first_score_at + upgrade.est_cost_s
        expected = (stone.score * exp(-first_score_at / 600) + upgrade.score * exp(-total / 600)) / total
        self.assertEqual(candidate.est_remaining_cost_s, total)
        self.assertAlmostEqual(candidate.marginal_roi, expected * 0.85**2)

    def test_unknown_wax_yields_to_iron_but_remains_available(self) -> None:
        wax = replace(GOAL_MAP["wax_on"], prereq_goals=(), est_cost_s=10)
        tools = replace(GOAL_MAP["iron_tools"], prereq_goals=())
        state = _state(stone_pickaxe=1, shears=1, iron_ingot=6, stick=2, crafting_table=1)
        planner = CampaignPlanner(strategy="rule", ledger=(wax, tools))

        candidates, _ = collect_objective_candidates(state, ledger=(wax, tools))
        self.assertEqual([c.goal_id for c in candidates], [tools.id, wax.id])
        self.assertEqual(planner.rule_objective(state).goal_id, tools.id)
        context = planner.build_context(state)
        short_menu = context.render(max_chars=len(context.render()) - 1)
        self.assertIn(f"- {tools.id}:", short_menu)
        self.assertNotIn(f"- {wax.id}:", short_menu)
        self.assertEqual(planner.rule_objective(state, exclude_goals={tools.id}).goal_id, wax.id)

        memo_for(state).record_landmark("beehive", [8, 64, 4])
        self.assertEqual(planner.rule_objective(state).goal_id, wax.id)

    def test_timeout_prefers_ready_known_score_to_deep_chain_or_unscouted_wax(self) -> None:
        state = _state(oak_log=3, iron_pickaxe=1, iron_ingot=6, crafting_table=1, stick=2, shears=1, shield=1)
        stalled = replace(GOAL_MAP["shiny_gear"], prereq_goals=())
        quick = replace(GOAL_MAP["obtain_armor"], prereq_goals=())
        wax = replace(GOAL_MAP["wax_on"], prereq_goals=(), est_cost_s=10)
        prep_a = replace(GOAL_MAP["prep_wood"], id="prep_a", done_items=(), est_cost_s=15)
        prep_b = replace(prep_a, id="prep_b", prereq_goals=(prep_a.id,))
        deep = replace(GOAL_MAP["enchant_item"], prereq_goals=(prep_b.id,), est_cost_s=20)
        planner = CampaignPlanner(strategy="rule", ledger=(stalled, quick, wax, prep_a, prep_b, deep),
                                  clock=lambda: 130.0)
        self.assertEqual(planner.rule_objective(state, exclude_goals={stalled.id}).goal_id, deep.id)

        planner.set_objective(Objective(stalled.id, 120.0, started_at=130.0))
        attempt = planner.select(state, [])
        self.assertEqual(attempt.objective.goal_id, stalled.id)
        planner.record_skill_outcome(attempt.skill.name, ok=False, elapsed_s=125.0)
        decision = planner.select(state, [])
        self.assertEqual(decision.objective_trigger, "budget_exceeded")
        self.assertEqual(decision.objective.goal_id, quick.id)
