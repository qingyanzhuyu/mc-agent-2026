"""Strategic ROI, resource priors, and recovery after a timeout."""
from dataclasses import replace
from math import exp
import unittest
from unittest.mock import patch

from mcagent.loop import GOAL_MAP, CampaignPlanner
from mcagent.planner.objective import Objective, _remaining_chain, collect_objective_candidates, validate_objective
from mcagent.runtime import State
from mcagent.skills import base, make
from mcagent.skills.world_memo import memo_for


def _state(**items: int) -> State:
    state = State()
    state.set_status({"ready": True, "alive": True, "health": 20, "food": 20,
                      "is_day": True, "dimension": "overworld", "pos": [0.5, 64, 0.5], "on_ground": True})
    state.set_inventory({"items": [
        {"name": name, "count": count, "slot": slot,
         **({"durability": [250, 250]} if name == "iron_pickaxe" else {})}
        for slot, (name, count) in enumerate(items.items())
    ]})
    return state


class ObjectiveRankingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def test_diamond_boots_use_local_craft_cost_only_when_funded(self):
        goal = GOAL_MAP["shiny_gear"]
        ledger = (GOAL_MAP["mine_diamond"], goal)
        completed = {"minecraft:story/mine_diamond"}
        for row, costs in (
            ({"episodes": 4, "hits": 3, "hit_rate": 0.75, "p50_elapsed_s": 45}, (60, 15)),
            ({"episodes": 3, "hits": 0}, (380, 15)),
            ({"episodes": 3, "hits": 3, "hit_rate": 1, "p50_elapsed_s": 8}, (8, 8)),
        ):
            for diamonds, cost in zip((3, 4), costs):
                with self.subTest(telemetry=row, diamonds=diamonds):
                    state = _state(diamond=diamonds, iron_pickaxe=1, crafting_table=1)
                    state.set_status({**state.st, "pos": [0.5, -53.0, 0.5]})
                    candidates, _ = collect_objective_candidates(
                        state, ledger=ledger, completed_advs=completed, telemetry={goal.id: row},
                    )
                    candidate = next(c for c in candidates if c.goal_id == goal.id)
                    self.assertEqual(candidate.prereqs_met, diamonds == 4)
                    self.assertEqual(candidate.est_remaining_cost_s, cost)
                    self.assertAlmostEqual(candidate.marginal_roi, goal.score * exp(-cost / 600) / cost)

    def test_enchant_and_bookshelf_report_missing_tech_steps(self):
        state = _state(lapis_lazuli=1)
        for goal_id, parents in (
            ("enchant_item", ("mine_diamond",)),
            ("read_power_of_chiseled_bookshelf", ("enter_the_nether",)),
        ):
            goal = GOAL_MAP[goal_id]
            ledger = {gid: GOAL_MAP[gid] for gid in (goal_id, *parents)}
            completed = {adv for gid in parents for adv in ledger[gid].done_advancements}
            for parent in parents:
                with self.subTest(goal=goal_id, parent=parent):
                    chain = _remaining_chain(
                        goal, state, ledger, completed.difference(ledger[parent].done_advancements), memo_for(state),
                    )
                    self.assertEqual([g.id for g in chain], [parent, goal_id])
            chain = _remaining_chain(goal, state, ledger, completed, memo_for(state))
            self.assertEqual([g.id for g in chain], [goal_id])

    def test_no_pumpkin_excludes_funded_post_diamond_golem(self):
        golem = GOAL_MAP["summon_iron_golem"]
        ledger = (GOAL_MAP["smelt_iron"], golem)
        completed = ("minecraft:story/iron_tools", "minecraft:story/mine_diamond")
        for head in (None, "pumpkin", "carved_pumpkin"):
            with self.subTest(head=head):
                state = _state(iron_pickaxe=1, iron_block=4, shears=1, **({head: 1} if head else {}))
                candidates, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
                self.assertEqual(golem.id in {c.goal_id for c in candidates}, head is not None)
                ok, _ = validate_objective({"goal_id": golem.id}, state, ledger=ledger, completed_advs=completed)
                self.assertEqual(ok, head is not None)

    def test_empty_inventory_starts_wood_and_stone_instead_of_diamond_armor(self) -> None:
        state = _state()
        planner = CampaignPlanner(strategy="rule")
        candidates, _ = collect_objective_candidates(state)
        self.assertNotIn("shiny_gear", {c.goal_id for c in candidates})
        decision = planner.select(state, [])
        self.assertIn(decision.objective.goal_id, {"mine_stone", "upgrade_tools", "smelt_iron"})
        self.assertEqual(decision.skill.name, "gather_wood")

    def test_first_iron_pick_opens_unscouted_diamond_priority(self) -> None:
        state = _state(crafting_table=1, oak_log=3, cobblestone=8, stone_pickaxe=1,
                       stone_sword=1, furnace=1, stick=4, iron_ingot=7)
        planner = CampaignPlanner(strategy="rule")
        candidates, _ = collect_objective_candidates(state)
        by_id = {c.goal_id: c for c in candidates}
        self.assertEqual(by_id["iron_tools"].est_remaining_cost_s, 15)
        self.assertNotIn("obtain_armor", by_id)
        self.assertEqual(planner.rule_objective(state).goal_id, "iron_tools")

        stock = dict(crafting_table=1, oak_log=3, cobblestone=8, iron_pickaxe=2,
                     stone_sword=1, furnace=1, stick=2, iron_ingot=7, shield=1, compass=1,
                     crafter=1, hopper=1, dropper=1, lever=1)
        after_pickaxe = _state(**stock, redstone=2)
        hostile = {"name": "skeleton", "dist": 12}
        after_pickaxe.set_status({**after_pickaxe.st, "nearest_hostile": hostile})
        # No diamond observation: the mine itself is how we get that evidence.
        candidates, suspended = collect_objective_candidates(after_pickaxe)
        positions = {c.goal_id: i for i, c in enumerate(candidates)}
        for cheap in ("obtain_armor", "deflect_arrow", "plant_seed", "crafters_crafting_crafters"):
            self.assertLess(positions[cheap], positions["shiny_gear"])
        self.assertFalse(candidates[positions["shiny_gear"]].unscouted_resource)
        lodestone = next(c for c in suspended if c.goal_id == "use_lodestone")
        self.assertIn("磁石绑定物资未齐", lodestone.message)
        self.assertEqual(planner.rule_objective(after_pickaxe).goal_id, "deflect_arrow")
        self.assertTrue(validate_objective({"goal_id": "obtain_armor"}, after_pickaxe)[0])

        # An unscouted diamond line remains executable once the short goals are done.
        after_pickaxe = _state(**{**stock, "iron_ingot": 0})
        after_pickaxe.set_status({**after_pickaxe.st, "nearest_hostile": hostile})
        planner.rules.completed_advancements.update({
            "minecraft:story/obtain_armor", "minecraft:husbandry/plant_seed", "minecraft:story/deflect_arrow",
        })
        candidates, suspended = collect_objective_candidates(
            after_pickaxe, completed_advs=planner.rules.completed_advancements,
        )
        self.assertEqual(candidates[0].goal_id, "shiny_gear")
        self.assertIn("crafters_crafting_crafters", {c.goal_id for c in suspended})
        self.assertEqual(planner.rule_objective(after_pickaxe).goal_id, "shiny_gear")

        # 已有空桶，装岩浆不触碰首把铁镐的 3 锭预留。
        no_sticks = _state(crafting_table=1, oak_log=3, cobblestone=8, stone_pickaxe=1,
                           stone_sword=1, furnace=1, iron_ingot=3, bucket=1)
        memo_for(no_sticks).record_seen("lava_source", "lava", [8, 64, 4])
        eligible, _ = collect_objective_candidates(no_sticks)
        self.assertIn("lava_bucket", {row.goal_id for row in eligible})
        self.assertEqual(planner.rule_objective(no_sticks).goal_id, "iron_tools")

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

    def test_unknown_wax_stays_suspended_until_hive_is_seen(self) -> None:
        wax = replace(GOAL_MAP["wax_on"], prereq_goals=(), est_cost_s=10)
        tools = replace(GOAL_MAP["iron_tools"], prereq_goals=())
        # Rebuilding a lost iron pick with advanced loot still permits side opportunities.
        state = _state(stone_pickaxe=1, obsidian=1, shears=1, iron_ingot=6, stick=2, crafting_table=1)
        planner = CampaignPlanner(strategy="rule", ledger=(wax, tools))

        candidates, suspended = collect_objective_candidates(state, ledger=(wax, tools))
        self.assertEqual([c.goal_id for c in candidates], [tools.id])
        self.assertEqual({row.goal_id: row.wake_on for row in suspended}, {wax.id: "site_seen:bee_nest"})
        self.assertEqual(planner.rule_objective(state).goal_id, tools.id)
        self.assertIsNone(planner.rule_objective(state, exclude_goals={tools.id}))

        memo_for(state).record_landmark("bee_nest", [8, 64, 4])
        self.assertEqual(planner.rule_objective(state).goal_id, tools.id)
        self.assertEqual(planner.rule_objective(state, exclude_goals={tools.id}).goal_id, wax.id)

    def test_timeout_prefers_ready_known_score_to_deep_chain_or_unscouted_wax(self) -> None:
        # No local table: exercise objective timeout, not the proactive crafting path.
        state = _state(oak_log=3, iron_pickaxe=2, stick=2, shears=1, shield=1, bucket=2)
        stalled = replace(GOAL_MAP["shiny_gear"], prereq_goals=())
        quick = replace(GOAL_MAP["obtain_armor"], prereq_goals=())
        wax = replace(GOAL_MAP["wax_on"], prereq_goals=(), est_cost_s=10)
        prep_a = replace(GOAL_MAP["prep_wood"], id="prep_a", done_items=(), est_cost_s=15)
        prep_b = replace(prep_a, id="prep_b", prereq_goals=(prep_a.id,))
        deep = replace(GOAL_MAP["enchant_item"], prereq_goals=(prep_b.id,), score=75, est_cost_s=20)
        planner = CampaignPlanner(strategy="rule", ledger=(stalled, quick, wax, prep_a, prep_b, deep),
                                  clock=lambda: 130.0)
        funded = _state(oak_log=3, iron_pickaxe=2, iron_ingot=6, stick=2, shears=1, shield=1, bucket=2)
        self.assertEqual(planner.rule_objective(funded, exclude_goals={stalled.id}).goal_id, quick.id)

        planner.set_objective(Objective(stalled.id, 120.0, started_at=130.0))
        attempt = planner.select(state, [])
        self.assertEqual(attempt.objective.goal_id, stalled.id)
        self.assertEqual(attempt.skill.name, "mine_diamond")
        planner.record_skill_outcome(attempt.skill.name, ok=False, elapsed_s=125.0)
        state.set_inventory(funded.inventory)
        decision = planner.select(state, [])
        self.assertEqual(decision.objective_trigger, "budget_exceeded")
        self.assertEqual(decision.objective.goal_id, quick.id)
