"""定向段止损的目标必须能在冷却并离开失败现场后回到战役复评（C-1459）。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop import reset_world_memo
from mcagent.loop.policy import CampaignPlanner
from mcagent.runtime import State
from mcagent.skills import base as skill_base
from mcagent.skills.iron_lava import FillLavaBucket
from mcagent.skills.world_memo import memo_for

_LAVA = (8, 60, 0)


def _state(*, pos=(0.5, 64.0, 0.5), day=True, items=None):
    state = State()
    state.set_status({
        "ready": True, "alive": True, "on_ground": True, "dimension": "overworld",
        "is_day": day, "health": 20, "food": 20, "pos": list(pos),
    })
    state.set_inventory({"items": list(items if items is not None else (
        {"name": "bucket", "count": 1},
        {"name": "iron_pickaxe", "count": 1},
        {"name": "iron_ingot", "count": 3},
    ))})
    memo_for(state).observe_lava(_LAVA, {"name": "lava", "properties": {"level": 0}}, fresh=True)
    return state


class FocusedGoalRevivalTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.now = 1000.0
        cooldowns = patch.object(skill_base, "_COOLDOWN", {})
        cooldowns.start()
        self.addCleanup(cooldowns.stop)
        self.addCleanup(reset_world_memo)

    def _planner(self, goal="lava_bucket"):
        return CampaignPlanner(strategy="rule", target_goal=goal, clock=lambda: self.now)

    def _move(self, state, *, x, dimension="overworld"):
        state.set_status({**state.st, "pos": [x, state.st["pos"][1], state.st["pos"][2]],
                          "dimension": dimension})

    def test_stopped_focus_goal_is_revivable_after_cooldown_and_displacement(self):
        # C-1608：钻石护体和钻石镐都完成前岩浆桶被挂起；这里测的是复活机制，先把这两项备齐
        state = _state(items=(
            {"name": "bucket", "count": 1}, {"name": "iron_pickaxe", "count": 1},
            {"name": "iron_ingot", "count": 3}, {"name": "diamond_pickaxe", "count": 1},
        ))
        state.completed_advancements.add("minecraft:story/shiny_gear")
        planner = self._planner()
        planner.release_target_goal(state, stopped_out=True)

        self.assertIsNone(planner.target_goal)
        self.assertIn("lava_bucket", planner.rules._stopped_focus_goals)
        self.assertIn("lava_bucket", planner.rules._abandoned_goals)
        self.assertIn("lava_bucket", planner.rules._side_stopped_meta)

        self.now += 599.0
        self._move(state, x=48.5)
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=self.now))

        self.now += 1.0
        self._move(state, x=46.5)
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=self.now))

        self._move(state, x=48.5)
        self.assertEqual(planner.rules.recover_exhausted_goals(state, now=self.now), "lava_bucket")
        self.assertNotIn("lava_bucket", planner.rules._stopped_focus_goals)
        self.assertNotIn("lava_bucket", planner.rules._abandoned_goals)
        self.assertNotIn("lava_bucket", planner.rules.ep_goal_fails)
        self.assertIn(
            "lava_bucket", {step.root_goal.id for step in planner.rules._rank(state)},
        )

    def test_stopped_focus_goal_stays_retired_at_the_failure_site(self):
        state = _state()
        planner = self._planner()
        planner.release_target_goal(state, stopped_out=True)

        self.now += 3600.0
        self._move(state, x=40.5)
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=self.now))
        self.assertIn("lava_bucket", planner.rules._stopped_focus_goals)
        self.assertIn("lava_bucket", planner.rules._abandoned_goals)
        self.assertTrue(planner.rules.stopped_focus_skill(FillLavaBucket(), state))
        self.assertNotIn(
            "lava_bucket", {step.root_goal.id for step in planner.rules._rank(state)},
        )

    def test_other_dimension_does_not_count_as_leaving_the_failure_site(self):
        state = _state()
        planner = self._planner()
        planner.release_target_goal(state, stopped_out=True)

        self.now += 600.0
        self._move(state, x=52.5, dimension="the_nether")
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=self.now))

    def test_earned_target_does_not_stage_a_revive_site(self):
        state = _state()
        planner = self._planner()
        planner.release_target_goal(state, stopped_out=False)

        self.assertNotIn("lava_bucket", planner.rules._stopped_focus_goals)
        self.assertNotIn("lava_bucket", planner.rules._side_stopped_meta)

    def test_stopped_focus_goal_is_not_dispatchable_before_revival(self):
        state = _state()
        planner = self._planner()
        planner.release_target_goal(state, stopped_out=True)

        self.assertTrue(planner.rules.stopped_focus_skill(FillLavaBucket(), state))
        self.assertNotIn(
            "lava_bucket", {step.root_goal.id for step in planner.rules._rank(state)},
        )


if __name__ == "__main__":
    unittest.main()
