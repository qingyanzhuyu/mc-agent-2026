"""Offline regressions for stalled campaign objectives."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import Skill
from mcagent.skills import base as skill_base


class _Work(Skill):
    name = "work"
    goal = "test:exhaustion:work"


class _OtherWork(Skill):
    name = "other_work"
    goal = "test:exhaustion:other"


def _goal(gid, skill="work", *, cost=10, prereqs=()):
    return GoalSpec(id=gid, title=gid, tier="T1", score=5, skill=skill, prereq_goals=prereqs,
                    stage="graduated", max_fails_per_ep=2, est_cost_s=cost)


class StrategyExhaustionTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.state = State()
        self.state.set_status({"ready": True, "alive": True, "pos": [0.5, 64, 0.5], "is_day": True})
        self.state.set_inventory({"items": []})
        self.rows = []
        cooldowns = patch.object(skill_base, "_COOLDOWN", {})
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def _planner(self, *goals, registry=None, **kwargs):
        return CampaignPlanner(
            strategy="rule", ledger=goals,
            registry={cls.name: cls for cls in (_Work, _OtherWork)} if registry is None else registry,
            clock=lambda: self.now, on_objective_telemetry=self.rows.append, **kwargs,
        )

    def _block_work(self, planner):
        planner.record_environment_block(
            _Work(), EnvBlocked("resource missing", missing_predicate="resource", searched_volume="local",
                                wake_on="chunk_moved"), self.state,
        )

    def test_core_hubs_only_suspend_even_after_restart_cap(self):
        for gid in ("prep_wood", "mine_stone", "upgrade_tools", "smelt_iron"):
            with self.subTest(gid=gid):
                planner = self._planner(_goal(gid), hub_max_restarts=1, hub_cooldown_s=300)
                for _ in range(2):
                    self.assertTrue(planner.abandon_goal(gid, state=self.state))
                    self.assertNotIn(gid, planner.rules._abandoned_goals)
                    self.assertIsNone(planner.rule_objective(self.state))
                    self.now += 44
                    self.assertTrue(planner.abandon_goal(gid, state=self.state))
                    self.assertIsNone(planner.rule_objective(self.state))
                    self.now += 16
                    self.assertEqual(planner.rule_objective(self.state).goal_id, gid)

    def test_empty_pool_immediately_reopens_shortest_core_hub_and_its_skill(self):
        planner = self._planner(_goal("upgrade_tools", "other_work"), _goal("prep_wood"),
                                _goal("cheap_leaf", cost=1), _goal("failed_leaf", cost=1))
        planner.abandon_goal("upgrade_tools", state=self.state)
        self.now += 10
        planner.abandon_goal("prep_wood", state=self.state)
        planner.abandon_goal("cheap_leaf", state=self.state)
        planner.rules.ep_goal_fails["failed_leaf"] = 2
        work, other = _Work(), _OtherWork()
        work.mark_failed(cooldown_s=float("inf"))
        other.mark_failed(cooldown_s=float("inf"))
        self.assertIsNone(planner.rule_objective(self.state))

        decision = planner.select(self.state, [])

        self.assertEqual(decision.skill.name, "other_work")
        self.assertEqual(decision.objective.goal_id, "upgrade_tools")
        self.assertEqual([(r["goal_id"], r["adopted"]) for r in self.rows], [("upgrade_tools", True)])
        self.assertEqual(set(planner.rules._hub_suspensions), {"prep_wood"})
        self.assertEqual(planner.rules._abandoned_goals, {"cheap_leaf"})
        self.assertEqual(planner.rules.ep_goal_fails["failed_leaf"], 2)
        self.assertTrue(work.is_cooling())
        self.assertFalse(other.is_cooling())

    def test_mainline_suspension_can_recover_without_waiting_for_side_goal_gate(self):
        core = replace(_goal("prep_furnace"), max_fails_per_ep=0)
        planner = self._planner(core)
        planner.abandon_goal(core.id, state=self.state)

        self.assertEqual(planner.rules.recover_exhausted_goals(self.state), core.id)
        self.assertEqual(planner.select(self.state, []).objective.goal_id, core.id)

    def test_regular_goal_does_not_reopen_suspended_hub(self):
        planner = self._planner(_goal("prep_wood", cost=1), _goal("parallel", "other_work"))
        planner.abandon_goal("prep_wood", state=self.state)

        decision = planner.select(self.state, [])

        self.assertEqual(decision.objective.goal_id, "parallel")
        self.assertIn("prep_wood", planner.rules._hub_suspensions)

    def test_recovery_respects_environment_and_hard_budget_then_chooses_cheapest_leaf(self):
        spent = replace(_goal("spent_leaf", "other_work", cost=1), stop_loss=True)
        planner = self._planner(_goal("prep_wood"), _goal("blocked_leaf", "other_work", cost=2,
                                                        prereqs=("prep_wood",)),
                                _goal("costly_leaf", "other_work", cost=30), _goal("cheap_leaf", "other_work"), spent)
        planner.record_environment_block(
            _Work(), EnvBlocked("resource missing", missing_predicate="resource", searched_volume="local",
                                wake_on="cooldown", retry_after_s=1200.0), self.state,
        )
        for goal in planner.rules.active_goals:
            planner.abandon_goal(goal.id, state=self.state)
        planner.rules.ep_goal_elapsed[spent.id] = spent.budget_s

        self.now += 600
        self.state.set_status({**self.state.st, "pos": [48.5, 64, 0.5]})
        self.assertEqual(planner.rules.recover_exhausted_goals(self.state), "cheap_leaf")
        self.assertEqual(planner.rules.first_expandable_step(self.state).root_goal.id, "cheap_leaf")
        self.assertIn("prep_wood", planner.rules._hub_suspensions)
        self.assertEqual(planner.rules._abandoned_goals, {"blocked_leaf", "costly_leaf", spent.id})
        self.assertEqual(planner.rules.ep_goal_elapsed[spent.id], spent.budget_s)
        self.assertIsNotNone(planner.rules.environment_block(_Work.goal))

    def test_switch_from_live_objective_backs_off_when_no_skill_is_available(self):
        planner = self._planner(_goal("leaf"))
        self.assertEqual(planner.select(self.state, []).objective.goal_id, "leaf")
        self._block_work(planner)
        self.assertEqual(planner.select(self.state, []).objective_trigger, "env_blocked")
        self.now += 0.55
        self.assertIsNone(planner.select(self.state, []).objective_trigger)
        self.assertEqual([(r["trigger"], r["goal_id"]) for r in self.rows], [("initial", "leaf"), ("env_blocked", None)])

    def test_empty_retry_is_bounded_and_wakes_on_state_changes(self):
        planner = self._planner(_goal("unavailable"), registry={})
        start = self.now
        retry_times = []
        for i in range(110):  # 60 seconds at the reported 0.55s cadence
            self.now = start + i * 0.55
            decision = planner.select(self.state, [])
            self.assertIsNone(decision.skill)
            if decision.objective_trigger is not None:
                retry_times.append(round(self.now - start, 2))
        self.assertEqual(retry_times, [0, 5.5, 20.9, 51.15])
        self.assertEqual([(r["trigger"], r["goal_id"], r["adopted"]) for r in self.rows],
                         [("initial", None, False)] * 4)

        self.state.set_status({**self.state.st, "pos": [0.6, 64, 0.5]})
        self.assertIsNone(planner.select(self.state, []).objective_trigger)
        self.state.set_status({**self.state.st, "pos": [3.5, 64, 0.5]})
        self.assertEqual(planner.select(self.state, []).objective_trigger, "initial")
        self.state.set_status({**self.state.st, "is_day": False})
        self.assertEqual(planner.select(self.state, []).objective_trigger, "day_night_changed")
        self.state.deaths.append(self.now)
        self.assertEqual(planner.select(self.state, []).objective_trigger, "respawn")
        self.assertEqual([r["trigger"] for r in self.rows[-3:]], ["initial", "day_night_changed", "respawn"])
