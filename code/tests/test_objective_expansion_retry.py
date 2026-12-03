"""Regression coverage for tactical unavailability at strategic selection boundaries."""
import unittest
from unittest.mock import Mock, patch

from mcagent.loop import CampaignPlanner
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import PlanDecision
from mcagent.planner.llm import LLMClient
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import Param, Skill
from mcagent.skills.base import _COOLDOWN
from tests.test_objective_strategy import FakeClock


class FishingStep(Skill):
    name = "fish_step"
    goal = "test:fish_step"


class ShieldStep(Skill):
    name = "shield_step"
    goal = "test:shield_step"


class Scout(Skill):
    name = "scout_island"
    goal = "test:scout"
    params = {"radius": Param(int, default=36)}


class ObjectiveExpansionRetryTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.state = State()
        self.state.set_status({
            "ready": True, "alive": True, "health": 20, "food": 20, "is_day": True,
            "on_ground": True, "dimension": "overworld", "pos": [0.5, 70, 0.5],
        })
        self.state.set_inventory({"items": []})
        self.rows = []
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def planner(self, *, use_llm=False):
        ledger = (
            GoalSpec(id="fish", title="捕鱼", tier="T1", score=15, skill=FishingStep.name, stage="graduated"),
            GoalSpec(id="shield", title="盾反", tier="T1", score=5, skill=ShieldStep.name, stage="graduated"),
        )
        self.poster = Mock(side_effect=AssertionError("不应派发战略模型"))
        planner = CampaignPlanner(
            ledger=ledger, registry={cls.name: cls for cls in (FishingStep, ShieldStep, Scout)},
            strategy="llm" if use_llm else "rule", on_objective_telemetry=self.rows.append,
            llm=LLMClient(key="k", fast_proxy="", clock=self.clock, poster=self.poster) if use_llm else None,
            clock=self.clock,
        )
        planner.set_objective(Objective("fish", 150, "", "rule", self.clock()))
        return planner

    def live_gate(self, planner, unavailable):
        for_objective = planner.rules.for_objective
        root_by_skill = {FishingStep.name: "fish", ShieldStep.name: "shield"}

        def guarded(diagnose):
            def diagnose_on_dispatch(name, args, state):
                if (goal := root_by_skill.get(name)) is not None and unavailable(goal, state):
                    return None, "站位无可用的战术动作", None
                return diagnose(name, args, state)
            return diagnose_on_dispatch

        def focused_rules(goal_id):
            focused = for_objective(goal_id)
            # Strategic probes rank both roots; live rules and tactical dispatch have more evidence.
            focused._diagnose_skill = guarded(focused._diagnose_skill)
            return focused

        self.enterContext(patch.object(planner.rules, "for_objective", side_effect=focused_rules))
        self.enterContext(patch.object(planner.rules, "_diagnose_skill", guarded(planner.rules._diagnose_skill)))

    def test_two_unexpandable_roots_do_not_ping_pong_or_revive_from_async(self):
        planner = self.planner(use_llm=True)
        # Rule idle can request a tactical fallback; exercise only the objective scheduler here.
        self.enterContext(patch("mcagent.loop.strategy.dispatch_async_skill_fallback", return_value=False))
        self.live_gate(planner, lambda goal, state: goal == "shield" or not state.count("bucket"))
        self.assertEqual({c.goal_id for c in planner.build_context(self.state).eligible_goals}, {"fish", "shield"})
        revision = planner._strategy.goal_revision

        for tick in range(10):
            decision = planner.select(self.state, [])
            if tick < 2:
                self.assertEqual(decision.skill.name, Scout.name)
            else:
                self.assertIsNone(decision.skill)
                self.assertTrue(decision.env_stalled)
            self.clock.advance(0.3)

        self.assertIsNone(planner.current_objective)
        self.assertFalse(planner.build_context(self.state).eligible_goals)
        self.assertEqual([r["replaced_goal_id"] for r in self.rows if r["trigger"] == "no_tactical_skill"],
                         ["fish", "shield"])
        self.assertEqual(planner.rules.ep_goal_fails, {})
        self.assertEqual(planner.rules.ep_goal_elapsed, {})
        self.assertEqual(planner.rules._hub_suspensions, {})

        for goal_id in ("fish", "shield"):
            earlier_result = {
                "status": "ready", "meta": {"kind": "objective", "trigger": "periodic_review", "goal_revision": revision},
                "value": {"raw_choice": {"goal_id": goal_id, "budget_s": 150, "why": "旧请求"}},
            }
            with patch.object(planner.scheduler, "poll_detailed", return_value=earlier_result):
                decision = planner.select(self.state, [])
            self.assertIsNone(decision.objective)
            self.assertIsNone(decision.objective_trigger)  # rejection must not wake empty backoff
            self.assertFalse(self.rows[-1]["adopted"])
            self.assertEqual(self.rows[-1]["source"], "llm_fallback_rule")
        self.assertFalse(planner.scheduler.has_pending())
        self.poster.assert_not_called()

        _COOLDOWN[ShieldStep.goal] = float("inf")  # shield stays unavailable in the recovery observation
        self.state.set_inventory({"items": [{"name": "bucket", "count": 1, "slot": 0}]})
        decision = planner.select(self.state, [])  # still within the 5s empty-objective backoff
        self.assertEqual((decision.objective.goal_id, decision.skill.name), ("fish", FishingStep.name))

    def test_skill_cooldown_wakes_inside_empty_backoff_without_changing_budget(self):
        planner = self.planner()
        planner.rules.ep_goal_elapsed["fish"] = 27.0
        with patch("mcagent.loop.policy.time.time", self.clock):
            _COOLDOWN[FishingStep.goal] = self.clock() + 2
            _COOLDOWN[ShieldStep.goal] = self.clock() + 60
            self.assertIsNone(planner.select(self.state, []).objective)
            self.clock.advance(1)
            self.assertIsNone(planner.select(self.state, []).objective)
            self.clock.advance(1)
            decision = planner.select(self.state, [])
        self.assertEqual((decision.objective.goal_id, decision.skill.name), ("fish", FishingStep.name))
        self.assertEqual(planner.rules.ep_goal_elapsed, {"fish": 27.0})
        self.assertNotEqual(planner.recent_objectives[-1].failure_kind, "missing_prereq")

    def test_target_environment_unblocks_at_same_station(self):
        planner = self.planner()
        planner.rules.record_environment_block(
            FishingStep(), EnvBlocked("工作点暂不可用", missing_predicate="worksite",
                                      searched_volume="nearby", wake_on="cell_or_inventory_changed"), self.state,
        )
        # Allow ranking and the boundary trigger to see the root; the real dispatch checks the skill scope.
        self.enterContext(patch.object(planner.rules, "blocked_targets", return_value={}))
        self.live_gate(planner, lambda goal, state: goal == "shield")
        self.assertIsNone(planner.select(self.state, []).objective)
        self.clock.advance(0.3)
        del planner.rules._environment_blocks[FishingStep.goal]
        decision = planner.select(self.state, [])
        self.assertEqual((decision.objective.goal_id, decision.skill.name), ("fish", FishingStep.name))

    def test_tactical_survival_gate_keeps_current_objective_and_spent_budget(self):
        planner = self.planner()
        self.assertEqual(planner.select(self.state, []).skill.name, FishingStep.name)
        planner._strategy.on_skill_outcome(FishingStep.name, ok=False, elapsed_s=25)
        original = planner.current_objective
        # The tactical pass can observe a new safety/return-to-surface gate after the outer check.
        tactical = planner.rules.for_objective("fish")
        with (patch.object(planner.rules, "for_objective", return_value=tactical),
              patch.object(tactical, "choose_urgent_survival_or_safe_mode",
                           return_value=PlanDecision(None, "idle", "返表失镐，等待安全退路"))):
            decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill)
        self.assertIs(decision.objective, original)
        self.assertEqual(planner.build_context(self.state).current_objective_elapsed_s, 25.0)
        self.assertFalse(self.rows)
        self.assertEqual(planner.select(self.state, []).skill.name, FishingStep.name)

    def test_unobserved_change_rechecked_by_thirty_seconds_even_with_stalled_backoff(self):
        planner = self.planner()
        planner._strategy.set_cooldown_stalled(True)
        gate = Mock(return_value=True)
        self.live_gate(planner, gate)
        for _ in range(30):
            self.assertIsNone(planner.select(self.state, []).objective)
            self.clock.advance(1)
        gate.return_value = False
        self.assertEqual(planner.select(self.state, []).skill.name, FishingStep.name)
