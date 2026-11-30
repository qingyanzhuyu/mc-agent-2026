"""异步技能兜底：用真实调度器和提示词构造，模型响应走离线传输。"""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.goals import GoalSpec
from mcagent.loop.starter_skills import GatherWood, MineStone, ScoutIsland
from mcagent.planner import llm as llm_mod
from mcagent.planner.llm import LLMClient
from mcagent.skills import Skill, base as skill_base
from tests.test_strategy_convergence import FakeClock, _fresh_state, _ok_json, _wait_worker


class SideRoute(Skill):
    name = "side_route"
    goal = "test:side_route"
    description = "尝试台账外的路线"


class AsyncSkillFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        for reset in (llm_mod._reset_semaphores, reset_world_memo, skill_base._COOLDOWN.clear):
            reset()
            self.addCleanup(reset)
        self.clock = FakeClock()
        self.enterContext(patch("mcagent.skills.base.time.time", self.clock))
        self.state = _fresh_state()
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def _inventory(self, **items: int) -> None:
        self.state.set_inventory({"items": [
            {"name": name, "count": count, "slot": slot}
            for slot, (name, count) in enumerate(items.items())
        ]})

    def _planner(self, *classes, ledger=(), target_goal=None, reply="side_route") -> CampaignPlanner:
        def poster(_url, _headers, data, _timeout, _proxy):
            self.prompts.append(json.loads(data)["messages"][-1]["content"])
            return _ok_json({"skill": reply, "args": {}})

        planner = CampaignPlanner(
            strategy="llm", require_iron=False, clock=self.clock,
            registry={cls.name: cls for cls in (*classes, SideRoute)},
            ledger=ledger, target_goal=target_goal,
            llm=LLMClient(key="k", fast_proxy="", poster=poster, clock=self.clock, log=None),
            on_llm_telemetry=self.calls.append,
        )
        self.addCleanup(_wait_worker, planner)
        return planner

    def test_ready_choice_beats_routine_roaming_after_cooldown(self) -> None:
        self._inventory(oak_log=2, cobblestone=16)
        ScoutIsland().mark_failed(cooldown_s=20)
        planner = self._planner(ScoutIsland)
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)

        self.clock.advance(20)
        decision = planner.select(self.state, [])
        self.assertEqual((decision.source, decision.skill.name), ("llm", "side_route"))
        self.assertEqual(len(self.prompts), 1)

    def test_ready_choice_does_not_override_episode_stop(self) -> None:
        goal = GoalSpec("need_wood", "补木", "T1", 5, "gather_wood", stage="graduated", max_fails_per_ep=1)
        GatherWood().mark_failed(cooldown_s=20)
        planner = self._planner(GatherWood, ledger=(goal,), target_goal=goal.id)
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)

        self.assertEqual(len(self.prompts), 1)
        planner.record_skill_outcome("gather_wood", ok=False)
        decision = planner.select(self.state, [])
        self.assertTrue(decision.stop_episode)
        self.assertIsNone(decision.skill)

    def test_active_rule_progress_does_not_dispatch_skill_fallback(self) -> None:
        goal = GoalSpec("need_wood", "补木", "T1", 5, "gather_wood", stage="graduated")
        planner = self._planner(GatherWood, ledger=(goal,))
        decision = planner.select(self.state, [])
        self.assertEqual((decision.source, decision.skill.name), ("rule", "gather_wood"))
        _wait_worker(planner)
        self.assertEqual(self.prompts, [])

    def test_shortest_cooldown_of_eligible_gather_fallback_defers_dispatch(self) -> None:
        self._inventory(wooden_pickaxe=1)
        long = GoalSpec("need_stone", "补石", "T1", 30, "mine_stone", stage="graduated")
        short = GoalSpec(
            "need_material", "补前置", "T1", 5, "missing_skill", stage="graduated",
            prereq_items=("oak_log>=1",), gather_fallbacks=(("oak_log>=1", "gather_wood", ()),),
        )
        MineStone().mark_failed(cooldown_s=30)
        GatherWood().mark_failed(cooldown_s=10)
        planner = self._planner(GatherWood, MineStone, ledger=(long, short))
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)
        self.assertEqual(self.prompts, [])

        self.clock.advance(10)
        self.assertEqual(planner.select(self.state, []).skill.name, "gather_wood")

    def test_short_roaming_cooldown_defers_dispatch(self) -> None:
        self._inventory(oak_log=2, cobblestone=16)
        ScoutIsland().mark_failed(cooldown_s=10)
        planner = self._planner(ScoutIsland)
        self.assertTrue(planner.select(self.state, []).cooldown_blocked)
        _wait_worker(planner)
        self.assertEqual(self.prompts, [])

    def test_saturated_menu_has_goal_hint_and_rejected_choice_is_not_retried(self) -> None:
        self._inventory(oak_log=10, birch_planks=24, cobblestone=30, cobbled_deepslate=18, wooden_pickaxe=1)
        goal = GoalSpec("reach_target", "目标", "T1", 5, "missing_skill", stage="graduated")
        planner = self._planner(GatherWood, MineStone, ledger=(goal,), reply="gather_wood")
        self.assertIsNone(planner.select(self.state, ["上次路线不可达"]).skill)
        _wait_worker(planner)
        self.assertIsNone(planner.select(self.state, []).skill)

        self.assertEqual(len(self.prompts), 1)
        prompt = self.prompts[0]
        self.assertIn("当前目标指引：优先推进 reach_target", prompt)
        self.assertIn("- side_route(", prompt)
        self.assertNotIn("- gather_wood(", prompt)
        self.assertNotIn("- mine_stone(", prompt)
        self.assertEqual([(row["ok"], row["attempts"]) for row in self.calls], [(False, 1)])
