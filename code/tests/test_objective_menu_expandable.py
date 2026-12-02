"""战斗叶目标的生命门槛优先于可展开的补料步骤。"""
import unittest

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.planner.objective import collect_objective_candidates, resolve_objective
from mcagent.runtime import State
from mcagent.skills import base as skill_base


class ObjectiveMenuExpandableTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        skill_base._COOLDOWN.clear()
        self.addCleanup(skill_base._COOLDOWN.clear)
        self.state = State()
        self.state.set_inventory({"items": []})
        self.completed_advs = {"minecraft:story/upgrade_tools"}

    def set_health(self, health):
        self.state.set_status({
            "ready": True, "alive": True, "health": health, "food": 20, "is_day": True,
            "dimension": "overworld", "on_ground": True, "pos": [0.5, 64, 0.5],
        })

    def test_missing_wood_does_not_bypass_combat_health_gate(self):
        combat_goals = {"deflect_arrow", "kill_a_mob", "shoot_arrow", "ol_betsy"}
        self.set_health(7.2)
        eligible, suspended = collect_objective_candidates(self.state, completed_advs=self.completed_advs)
        eligible_ids = {g.goal_id for g in eligible}
        suspended_by_id = {g.goal_id: g for g in suspended}
        self.assertIn("prep_wood", eligible_ids)
        self.assertFalse(combat_goals & eligible_ids)
        self.assertTrue(combat_goals <= suspended_by_id.keys())
        self.assertEqual(suspended_by_id["deflect_arrow"].message, "当前生命不足 14 点，暂不切入挡箭")
        self.assertEqual(suspended_by_id["deflect_arrow"].wake_on, "health>=14")

        self.set_health(14)
        eligible, suspended = collect_objective_candidates(self.state, completed_advs=self.completed_advs)
        self.assertTrue(combat_goals <= {g.goal_id for g in eligible})
        self.assertFalse(combat_goals & {g.goal_id for g in suspended})

    def test_rule_and_model_share_the_health_gate(self):
        planner = CampaignPlanner(target_goal="deflect_arrow")
        choice = {"goal_id": "deflect_arrow"}
        self.set_health(7.2)
        rule = planner.rule_objective(self.state)
        self.assertIsNotNone(rule)
        self.assertNotEqual(rule.goal_id, "deflect_arrow")
        model, errors = resolve_objective(choice, self.state, focus_goals="deflect_arrow")
        self.assertIsNone(model)
        self.assertIn("当前生命不足 14 点，暂不切入挡箭", " ".join(errors))

        self.set_health(14)
        self.assertEqual(planner.rule_objective(self.state).goal_id, "deflect_arrow")
        model, errors = resolve_objective(choice, self.state, focus_goals="deflect_arrow")
        self.assertEqual(errors, [])
        self.assertEqual(model.goal_id, "deflect_arrow")
