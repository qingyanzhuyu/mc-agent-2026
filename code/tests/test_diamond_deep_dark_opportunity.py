"""Diamond detours enter the live goal queue and reuse reversible mine treads."""
from __future__ import annotations

import math
from unittest.mock import patch

from mcagent.loop import CampaignPlanner
from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals
from mcagent.planner.objective import Objective, collect_objective_candidates, resolve_objective
from mcagent.runtime import Replan
from mcagent.skills import REGISTRY
from mcagent.skills.deep_dark import AVOID_GOAL, KILL_GOAL
from mcagent.skills.testing import drive
from mcagent.skills.t2_overworld import BiomeQuickAction
from mcagent.skills.t3_biomes import KillNearSculkCatalyst
from mcagent.skills.world_memo import memo_for
from test_deep_dark import MiningWorld, Y
from test_side_target_entry_gate import _MemoCase, _state

AVOID_ADV = "minecraft:adventure/avoid_vibration"
IRON_ADV = ("minecraft:story/iron_tools", "minecraft:story/smelt_iron")
LEDGER = tuple(GOAL_MAP[g] for g in ("mine_diamond", KILL_GOAL, AVOID_GOAL, "kill_a_mob"))


class DiamondOpportunityTests(_MemoCase):
    def scene(self, *, cat=(204, -44, -6433), **status):
        state = _state(pos=[200, -25, -6410], **status)
        state.set_inventory({"items": [{"name": name, "count": 1, "slot": slot}
                                       for slot, name in enumerate(("iron_pickaxe", "stone_sword"))]})
        state.deep_dark_mining_goal = "mine_diamond"
        state.completed_advancements.update(IRON_ADV)
        memo = memo_for(state)
        memo.set_diamond_camp((206, -20, -6414))
        memo.record_landmark("sculk_catalyst", cat)
        memo.record_landmark("sculk_sensor", (211, -52, -6413))
        return state

    def candidates(self, state, **kwargs):
        candidates, _ = collect_objective_candidates(
            state, registry=REGISTRY, ledger=LEDGER, completed_advs=state.completed_advancements, **kwargs,
        )
        return [candidate.goal_id for candidate in candidates]

    def test_both_schedulers_put_avoid_then_direct_catalyst_ahead_of_diamond(self):
        state = self.scene()
        for first in (AVOID_GOAL, KILL_GOAL):
            with self.subTest(first=first):
                ids = self.candidates(state)
                self.assertLess(ids.index(first), ids.index("mine_diamond"))
                self.assertNotIn(KILL_GOAL if first == AVOID_GOAL else AVOID_GOAL, ids)
                steps = rank_actionable_goals(state, LEDGER, completed_advs=state.completed_advancements)
                self.assertEqual(steps[0].step_goal.id, first)
                choice, errors = resolve_objective(
                    {"goal_id": first}, state, registry=REGISTRY, ledger=LEDGER,
                    completed_advs=state.completed_advancements,
                )
                self.assertEqual(errors, [])
                self.assertEqual(choice.goal_id, first)
            state.completed_advancements.add(f"minecraft:adventure/{first}")

    def test_outside_band_low_health_and_stop_loss_do_not_displace_diamond(self):
        for state in (self.scene(cat=(280, -44, -6410)), self.scene(health=8), self.scene(food=9)):
            with self.subTest(status=state.st):
                self.assertNotIn(AVOID_GOAL, self.candidates(state))
        self.assertNotIn(AVOID_GOAL, self.candidates(self.scene(), ep_goal_fails={AVOID_GOAL: 2}))

    def test_warden_blocks_both_goals_for_rest_of_episode(self):
        state = self.scene(nearest_hostile={"name": "minecraft:warden", "dist": 15})
        with patch("mcagent.skills.deep_dark.card_hit") as hits:
            self.assertNotIn(AVOID_GOAL, self.candidates(state))
            hits.assert_any_call("C-1601", "深暗之域放弃：warden/尖啸")
        state.set_status({**state.st, "nearest_hostile": None})
        state.completed_advancements.add(AVOID_ADV)
        self.assertNotIn(KILL_GOAL, self.candidates(state))

    def test_current_diamond_objective_hands_off_at_dispatch_boundary(self):
        state = self.scene()
        planner = CampaignPlanner(strategy="rule", ledger=LEDGER)
        planner.rules.completed_advancements.update(IRON_ADV)
        planner.set_objective(Objective("mine_diamond", budget_s=300, source="rule"))
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, AVOID_GOAL)
        self.assertEqual(decision.skill.args["action"], AVOID_GOAL)
        planner.record_skill_outcome(decision.skill.name, ok=True, completed_advs=(AVOID_ADV,))
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, KILL_GOAL)
        self.assertIsInstance(decision.skill, KillNearSculkCatalyst)
        planner.record_skill_outcome(decision.skill.name, ok=True,
                                     completed_advs=(f"minecraft:adventure/{KILL_GOAL}",))
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, "mine_diamond")
        self.assertEqual(decision.skill.name, "mine_diamond")

    def test_unconfirmed_passes_stop_after_two_attempts(self):
        state = self.scene()
        planner = CampaignPlanner(strategy="rule", ledger=LEDGER)
        planner.rules.completed_advancements.update(IRON_ADV)
        planner.set_objective(Objective("mine_diamond", budget_s=300, source="rule"))
        for _ in range(2):
            decision = planner.select(state, [])
            self.assertEqual(decision.objective.goal_id, AVOID_GOAL)
            planner.record_skill_outcome(decision.skill.name, ok=True)
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, "mine_diamond")
        self.assertEqual(decision.skill.name, "mine_diamond")

    def test_known_camp_enables_a_detour_without_an_active_diamond_objective(self):
        state = self.scene(food=10, health=14)
        state.deep_dark_mining_goal = None
        state.set_status({**state.st, "pos": [206.5, -20, -6413.5]})
        memo_for(state).record_landmark("sculk_sensor", (211, -39, -6413))
        self.assertIn(AVOID_GOAL, self.candidates(state))
        state.set_safety_intent({"kind": "heal"})
        self.assertNotIn(AVOID_GOAL, self.candidates(state))

    def test_pass_starts_crouched_and_never_enters_known_shrieker_buffer(self):
        world = MiningWorld(blocks={(14, Y, 0): "sculk_sensor"})
        ex, state = world.session()
        state.deep_dark_mining_goal = "mine_diamond"
        memo_for(state).record_landmark("sculk_sensor", (14, Y, 0))
        memo_for(state).record_landmark("sculk_shrieker", (18, Y, 0))
        drive(BiomeQuickAction(), ex, state)
        self.assertTrue(world.moves)
        self.assertTrue(all(sneak and math.dist(pos, (18.5, Y + .5, .5)) >= 10 for pos, sneak in world.moves))
        self.assertEqual(state.pos, [.5, Y, .5])

    def test_local_catalyst_hit_does_not_require_target_to_follow_first(self):
        world = MiningWorld(blocks={(6, Y, 0): "sculk_catalyst"}, entities=(
            {"id": 1, "name": "zombie", "type": "hostile", "pos": [2.5, Y, .5]},
        ))
        ex, state = world.session()
        state.deep_dark_mining_goal = "mine_diamond"
        state.completed_advancements.add(AVOID_ADV)
        memo_for(state).record_landmark("sculk_catalyst", (6, Y, 0))
        with patch("mcagent.skills.deep_dark.card_hit") as hits:
            drive(KillNearSculkCatalyst(), ex, state)
            hits.assert_any_call("C-1601", "深暗之域顺路：催发体旁击杀")
        self.assertEqual(world.attack_positions, [([2.5, Y, .5], False)])
        self.assertEqual(state.pos, [.5, Y, .5])

    def test_shriek_retraces_to_connected_camp_even_when_hp_falls_below_ten(self):
        world = MiningWorld(blocks={(14, Y, 0): "sculk_sensor"})
        ex, state = world.session()
        state.deep_dark_mining_goal = "mine_diamond"
        memo = memo_for(state)
        memo.set_diamond_camp((-2, Y, 0), tunnel=((-2, Y, 0), (-1, Y, 0), (0, Y, 0)))
        memo.record_landmark("sculk_sensor", (14, Y, 0))

        def alarm(w, pos):
            if pos[0] == 3.5:
                w.event_log[:] = [{"seq": 1, "type": "warden"}]
                w.st["health"] = 9

        world.on_move = alarm
        with self.assertRaisesRegex(Replan, "撤"):
            drive(BiomeQuickAction(), ex, state)
        self.assertEqual([p[0] for p, _ in world.moves], [1.5, 2.5, 3.5, 2.5, 1.5, .5, -.5, -1.5])
        self.assertTrue(all(sneak for _, sneak in world.moves))
        self.assertFalse(world.st["sneaking"])
        self.assertFalse(BiomeQuickAction().can_start(state))
