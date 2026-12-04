"""验证环境挂起、唤醒与技能寻路退避，无需比赛账号。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import CampaignPlanner, PlanDecision, RulePlanner
from mcagent.loop.starter_skills import ScoutIsland, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import Param, Skill
from mcagent.skills import base as skill_base
from mcagent.skills.base import rec
from mcagent.skills.survey import SurveyIsland
from mcagent.skills.t4_quick_exploits import DecoratedPotSherds
from mcagent.skills.testing import CountingExecutor
from tests.test_loop_soak import RichGridWorld


def _no_iron(wake_on="chunk_moved"):
    return EnvBlocked("暂无裸露铁矿", missing_predicate="exposed_iron", searched_volume="半径 64", wake_on=wake_on)


class FindIron(Skill):
    name = "find_iron"
    goal = "acq:iron_ingot"

    def run(self, ex, state):
        if state.pos[0] < 16:
            raise _no_iron()
        pos = [23, 64, 0]
        yield rec("dig", ex.dig(pos, collect=True), pos=pos)
        state.refresh_inventory(ex.client)


class FindGem(Skill):
    name = "find_gem"
    goal = "acq:{material}"
    params = {"material": Param(str, "矿物")}


class FindShelter(Skill):
    name = "find_shelter"
    goal = "find:shelter"


class Scout(Skill):
    name = "scout_island"
    goal = "explore:island"
    params = {"radius": Param(int, "半径", default=36)}


_IRON = GoalSpec("iron", "铁", "T1", 5, FindIron.name, done_items=("iron_ingot>=1",), stage="candidate")
_CHAIN = GoalSpec("tools", "工具", "T1", 5, FindShelter.name, prereq_goals=("iron",), stage="graduated")
_OTHER = GoalSpec("shelter", "避难处", "T1", 5, FindShelter.name, stage="graduated")
_REGISTRY = {cls.name: cls for cls in (FindIron, FindGem, FindShelter, Scout)}


class IronScoutWorld(RichGridWorld):
    def __init__(self, navigation_error=None):
        super().__init__(
            blocks={(x, 63, 0): "grass_block" for x in range(27)} | {(23, 64, 0): "iron_ore"},
            items={"stone_pickaxe": 1},
        )
        self.navigation_error = navigation_error

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result.get("dug") == "iron_ore":
            self.items["iron_ingot"] = self.items.get("iron_ingot", 0) + 1
        return result

    def move_to(self, *args, **kwargs):
        if self.navigation_error:
            raise ApiError(self.navigation_error, "夹具寻路失败")
        return super().move_to(*args, **kwargs)


class EnvironmentBlockTests(unittest.TestCase):
    def setUp(self):
        skill_base._COOLDOWN.clear()
        self.state = State()
        self.state.set_status({"pos": [-1, 64, 0], "dimension": "overworld", "is_day": True})
        self.state.set_inventory({"items": []})
        self.addCleanup(skill_base._COOLDOWN.clear)

    def test_rule_suspends_chain_and_selects_alternative_then_retries_after_chunk_change(self):
        planner = RulePlanner(_REGISTRY, (_IRON, _CHAIN, _OTHER), target_goal="tools,shelter")
        planner.record_environment_block(FindIron(), _no_iron(), self.state)
        self.assertEqual(planner.choose(self.state).skill.name, FindShelter.name)
        self.assertEqual(set(planner.blocked_targets(self.state, "tools,shelter")), {"tools"})

        self.state.set_status({"dimension": "overworld", "pos": [-16, 62, 0]})
        self.assertIn("tools", planner.blocked_targets(self.state, "tools"))
        self.state.set_status({"dimension": "overworld", "pos": [-17, 62, 0]})
        self.assertIn("tools", planner.blocked_targets(self.state, "tools"))
        self.state.set_status({"dimension": "overworld", "pos": [-25, 62, 0]})
        self.assertEqual(planner.blocked_targets(self.state, "tools"), {})
        self.assertIn("iron", [step.step_goal.id for step in planner._rank(self.state)])

    def test_chunk_suspension_requests_scout_in_focused_campaign(self):
        planner = RulePlanner(_REGISTRY, (_IRON,), target_goal="iron")
        planner.record_environment_block(FindIron(), _no_iron(), self.state)
        self.assertEqual(planner.choose(self.state).skill.name, Scout.name)

    def test_focused_relocation_alternates_and_stops_after_eight_completed_moves(self):
        registry = dict(_REGISTRY, survey_island=SurveyIsland)
        planner = CampaignPlanner(registry=registry, ledger=(_IRON, _OTHER), target_goal="iron", strategy="rule")
        self.state.set_status({"ready": True, "pos": [1, 64, 1], "dimension": "overworld", "is_day": True})
        self.state.set_inventory({"items": [{"name": "stone_pickaxe", "count": 1}]})
        x = 1
        results = [(False, True), (True, False)] + [(True, True)] * 8
        for hop, (ok, moved) in enumerate(results):
            with self.subTest(hop=hop, ok=ok, moved=moved):
                planner.record_environment_block(FindIron(), _no_iron(), self.state)
                decision = planner.select(self.state, [])
                self.assertIsInstance(decision.skill, SurveyIsland if hop % 2 else Scout)
                self.assertTrue(decision.environment_recovery)
                planner.rules.record_goal_skill_start(decision)
                if moved:
                    x += 32
                    self.state.set_status({**self.state.st, "pos": [x, 64, 1]})
                planner.record_skill_outcome(decision.skill.name, ok=ok, elapsed_s=4.0, count_for_stop_loss=False)

        planner.record_environment_block(FindIron(), _no_iron(), self.state)
        decision = planner.select(self.state, [])
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.stop_episode)
        planner.release_target_goal(self.state, stopped_out=True)
        self.assertIsInstance(planner.select(self.state, []).skill, FindShelter)

    def test_focused_model_relocation_uses_same_completion_budget(self):
        planner = CampaignPlanner(registry=_REGISTRY, ledger=(_IRON,), target_goal="iron",
                                  strategy="rule", use_llm=True)
        with patch("mcagent.loop.policy.skill_choice.choose", side_effect=lambda *a, **kw: (Scout(), [], 1)):
            self.state.set_status({"pos": [1, 64, 1]})
            for hop in range(9):
                planner.record_environment_block(FindIron(), _no_iron(), self.state)
                decision = planner.select(self.state, [])
                self.assertEqual(decision.source, "llm")
                self.assertTrue(decision.environment_recovery)
                planner.rules.record_goal_skill_start(decision)
                self.state.set_status({"pos": [32 * (hop + 1) + 1, 64, 1]})
                planner.record_skill_outcome(Scout.name, ok=hop > 0, count_for_stop_loss=False)
                if hop == 0:
                    planner.retry_void_interruption(decision)
            planner.record_environment_block(FindIron(), _no_iron(), self.state)
            self.assertTrue(planner.select(self.state, []).stop_episode)

    def test_focused_goal_can_use_last_relocation_to_resume_work(self):
        planner = RulePlanner(_REGISTRY, (_IRON,), target_goal="iron")
        for hop in range(8):
            self.state.set_status({"pos": [32 * hop + 1, 64, 1]})
            planner.record_environment_block(FindIron(), _no_iron(), self.state)
            decision = planner.choose(self.state)
            self.assertIsInstance(decision.skill, Scout)
            planner.record_goal_skill_start(decision)
            self.state.set_status({"pos": [32 * (hop + 1) + 1, 64, 1]})
            planner.record_skill_outcome(Scout.name, ok=True, count_for_stop_loss=False)

        decision = planner.choose(self.state)
        self.assertIsInstance(decision.skill, FindIron)
        self.assertFalse(decision.stop_episode)

    def test_autonomous_environment_recovery_escalates_after_six_cross_chunk_attempts(self):
        planner = RulePlanner(_REGISTRY, (_IRON,))
        for hop in range(7):
            self.state.set_status({"pos": [32 * hop + 1, 64, 1]})
            planner.record_environment_block(FindIron(), _no_iron(), self.state)
            decision = planner.choose(self.state)
            if hop < 6:
                self.assertIsInstance(decision.skill, Scout)
                self.assertTrue(decision.environment_recovery)
        self.assertIsNone(decision.skill)
        self.assertTrue(decision.env_stalled)
        self.assertTrue(decision.routine_goal_explore_exhausted)  # No engine Tier-2 relocation.
        self.assertEqual(decision.blocked_goal_id, _IRON.id)
        self.assertFalse(decision.stop_episode)

    def test_autonomous_environment_budget_resets_only_for_goal_progress(self):
        for progress in ("material_gain", "material_loss", "skill_completed", "skill_failed"):
            with self.subTest(progress=progress):
                planner = RulePlanner(_REGISTRY, (_IRON,))
                self.state.set_inventory({"items": [{"name": "raw_iron", "count": 1}]})
                for hop in range(6):
                    self.state.set_status({"pos": [32 * hop + 1, 64, 1]})
                    planner.record_environment_block(FindIron(), _no_iron(), self.state)
                    self.assertIsInstance(planner.choose(self.state).skill, Scout)
                self.state.set_status({"pos": [193, 64, 1]})
                if progress.startswith("material"):
                    count = 2 if progress == "material_gain" else 0
                    self.state.set_inventory({"items": [{"name": "raw_iron", "count": count}]})
                else:
                    work = planner.choose(self.state)
                    self.assertIsInstance(work.skill, FindIron)
                    planner.record_goal_skill_start(work)
                    planner.record_skill_outcome(FindIron.name, ok=progress == "skill_completed")
                planner.record_environment_block(FindIron(), _no_iron(), self.state)
                decision = planner.choose(self.state)
                if progress in ("material_gain", "skill_completed"):
                    self.assertIsInstance(decision.skill, Scout)
                else:
                    self.assertIsNone(decision.skill)
                    self.assertTrue(decision.env_stalled)

    def test_campaign_limits_successful_relocations_for_a_blocked_pot_goal(self):
        pot = GoalSpec(
            "craft_decorated_pot_using_only_sherds", "陶罐", "T4", 30, DecoratedPotSherds.name,
            done_advancements=("minecraft:adventure/craft_decorated_pot_using_only_sherds",), stage="graduated",
        )
        registry = {cls.name: cls for cls in (DecoratedPotSherds, SurveyIsland, Scout)}
        pot_block = EnvBlocked("暂无饰纹陶罐", missing_predicate="decorated_pot",
                               searched_volume="半径 48", wake_on="chunk_moved")
        survey_block = EnvBlocked("扇区受阻", missing_predicate="survey_route",
                                  searched_volume="附近扇区", wake_on="chunk_moved")
        for ledger in ((pot,), (pot, _OTHER)):
            with self.subTest(has_other_goal=len(ledger) > 1):
                self.state.set_status({"pos": [1, 64, 1], "dimension": "overworld", "is_day": True})
                planner = RulePlanner(registry, ledger)
                planner.record_environment_block(DecoratedPotSherds(), pot_block, self.state)
                planner.record_environment_block(SurveyIsland(), survey_block, self.state)

                for hop in range(4):
                    decision = planner.choose(self.state)
                    self.assertIsInstance(decision.skill, Scout)
                    self.assertTrue(decision.environment_recovery)
                    self.state.set_status({"pos": [4 if hop % 2 == 0 else 1, 64, 1]})
                    planner.record_skill_outcome(Scout.name, ok=True, elapsed_s=1.0)

                decision = planner.choose(self.state)
                self.assertIsNone(decision.skill)
                self.assertTrue(decision.env_stalled)
                self.assertEqual(decision.blocked_goal_id, pot.id)

                with patch.dict(skill_base._COOLDOWN):
                    Scout().mark_failed(cooldown_s=60.0)
                    cooling = planner.choose(self.state)
                    self.assertTrue(cooling.env_stalled)
                    self.assertEqual(cooling.blocked_goal_id, pot.id)

                self.state.set_status({"pos": [33, 64, 1]})
                self.assertNotIn(pot.id, planner.blocked_targets(self.state, (pot.id,)))
                planner.record_environment_block(DecoratedPotSherds(), pot_block, self.state)
                planner.record_environment_block(SurveyIsland(), survey_block, self.state)
                decision = planner.choose(self.state)
                self.assertIsInstance(decision.skill, Scout)
                self.assertTrue(decision.environment_recovery)

    def test_day_night_and_inventory_require_real_changed_evidence(self):
        planner = RulePlanner(_REGISTRY, (_IRON,), target_goal="iron")
        planner.record_environment_block(FindIron(), _no_iron("night"), self.state)
        self.state.set_status({"pos": [-1, 64, 0]})
        self.assertIn("iron", planner.blocked_targets(self.state, "iron"))
        self.state.set_status({"is_day": False})
        self.assertEqual(planner.blocked_targets(self.state, "iron"), {})

        planner.record_environment_block(FindIron(), _no_iron("night"), self.state)
        self.assertIn("iron", planner.blocked_targets(self.state, "iron"))
        self.state.set_status({"is_day": True})
        self.assertIn("iron", planner.blocked_targets(self.state, "iron"))
        self.state.set_status({"is_day": False})
        self.assertEqual(planner.blocked_targets(self.state, "iron"), {})

        planner.record_environment_block(FindIron(), _no_iron("inventory_changed"), self.state)
        self.state.invalidate_inventory()
        self.assertIn("iron", planner.blocked_targets(self.state, "iron"))
        self.state.set_inventory({"items": [{"name": "raw_iron", "count": 1, "slot": 0}]})
        self.assertEqual(planner.blocked_targets(self.state, "iron"), {})

    def test_fallback_block_does_not_hide_goal_after_missing_item_is_found(self):
        dependent = GoalSpec(
            "tools", "工具", "T1", 5, FindShelter.name, stage="graduated", prereq_items=("iron_ingot>=3",),
            gather_fallbacks=(("iron_ingot>=3", FindIron.name, ()),),
        )
        planner = RulePlanner(_REGISTRY, (dependent,), target_goal="tools")
        planner.record_environment_block(FindIron(), _no_iron(), self.state)
        self.assertEqual(list(planner.blocked_targets(self.state, "tools")), ["tools"])
        self.state.set_inventory({"items": [{"name": "iron_ingot", "count": 3}]})
        self.assertEqual(planner.blocked_targets(self.state, "tools"), {})
        self.assertEqual(planner.choose(self.state).skill.name, FindShelter.name)

    def test_model_obeys_suspension_and_other_args_stay_available(self):
        planner = CampaignPlanner(registry=_REGISTRY, ledger=(_IRON, _OTHER), use_llm=True)
        planner.record_environment_block(FindIron(), _no_iron(), self.state)
        planner.record_environment_block(FindGem(material="diamond"), _no_iron(), self.state)
        with patch("mcagent.loop.policy.skill_choice.choose", return_value=(FindGem(material="diamond"), [], 1)) as choose:
            decision = planner.select(self.state, [])
        self.assertNotIn(FindIron.name, choose.call_args.kwargs["registry"])
        self.assertIn(FindGem.name, choose.call_args.kwargs["registry"])
        self.assertEqual(decision.skill.name, FindShelter.name)
        with patch("mcagent.loop.policy.skill_choice.choose", return_value=(FindGem(material="coal"), [], 1)):
            decision = planner.select(self.state, [])
        self.assertEqual(decision.skill.args, {"material": "coal"})

    def test_model_scout_is_environment_recovery_only_when_no_other_focused_chain_can_progress(self):
        for focused, expected in (("iron", True), ("iron,shelter", False)):
            with self.subTest(focused=focused):
                planner = CampaignPlanner(registry=_REGISTRY, ledger=(_IRON, _OTHER), use_llm=True,
                                          target_goal=focused)
                planner.record_environment_block(FindIron(), _no_iron(), self.state)
                with patch("mcagent.loop.policy.skill_choice.choose", return_value=(Scout(), [], 1)):
                    decision = planner.select(self.state, [])
                self.assertEqual(decision.environment_recovery, expected)

    def test_run_end_records_environment_evidence_without_enqueuing_related_miss(self):
        world = RichGridWorld()
        registry = {FindIron.name: FindIron, FindShelter.name: FindShelter}
        ledger = (_IRON, _CHAIN, _OTHER)
        goal = "tools,shelter"
        planner = CampaignPlanner(registry=registry, ledger=ledger, target_goal=goal, mode="focus",
                                  focus_skill=FindIron.name)
        config = LoopConfig(mode="focus", target_goal=goal, idle_sleep_s=0, enable_monitor=False)
        with tempfile.TemporaryDirectory() as run_dir:
            observer = SoakObserver(run_dir, ledger=ledger, target_goal=goal)
            loop = MainLoop(world, self.state, CountingExecutor(world, self.state), planner,
                            config=config, observer=observer, log=lambda *_: None)
            result = loop.run()
            rows = [json.loads(line) for line in observer.timeline_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(result.skills_replan, 0)
            self.assertEqual(planner.rules.ep_goal_fails, {})
            self.assertEqual(rows[-1]["environment_blocked_goals"], {"tools": _no_iron().evidence()})
            end, = (row for row in rows if row["event"] == "skill_end")
            self.assertEqual(end["outcome"], "env_blocked")
            self.assertEqual(end["environment"]["searched_volume"], "半径 64")
            tickets = [json.loads(p.read_text(encoding="utf-8")) for p in Path(run_dir).glob("incidents/*.json")]
            self.assertEqual([ticket["fingerprint"] for ticket in tickets], ["GOAL_MISS:shelter"])

    def run_iron_scout(self, world, max_steps, run_dir):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.state = State()
        registry = {FindIron.name: FindIron, ScoutIsland.name: ScoutIsland}
        ledger = (_IRON,)
        planner = CampaignPlanner(registry=registry, ledger=ledger, target_goal="iron")
        observer = SoakObserver(run_dir, ledger=ledger, target_goal="iron")
        config = LoopConfig(target_goal="iron", stop_on_goal=True, idle_sleep_s=0,
                            enable_monitor=False, max_steps=max_steps, max_seconds=2)
        executor = CountingExecutor(world, self.state)
        result = MainLoop(world, self.state, executor, planner, config=config, observer=observer,
                          log=lambda *_: None).run()
        rows = [json.loads(line) for line in observer.timeline_path.read_text(encoding="utf-8").splitlines()]
        tickets = [json.loads(path.read_text(encoding="utf-8"))
                   for path in observer.incidents_dir.glob("*.json")]
        return result, rows, tickets

    def test_real_iron_and_scout_keep_suspend_at_budget_boundary_then_wake_on_next_plan(self):
        with tempfile.TemporaryDirectory() as run_dir:
            result, rows, tickets = self.run_iron_scout(IronScoutWorld(), 1, run_dir)
            self.assertEqual(result.stop_reason, "max_steps_reached")
            self.assertGreater(self.state.pos[0], 0.5)
            self.assertLess(self.state.pos[0], 16)  # Budget stopped at the first safe hop.
            self.assertEqual(rows[-1]["environment_blocked_goals"]["iron"]["wake_on"], "chunk_moved")
            self.assertEqual(tickets, [])

        with tempfile.TemporaryDirectory() as run_dir:
            result, rows, tickets = self.run_iron_scout(IronScoutWorld(), 100, run_dir)
            starts = [row["skill"] for row in rows if row.get("event") == "skill_start"]
            self.assertEqual(starts, ["find_iron", "scout_island", "find_iron"])
            self.assertEqual(result.stop_reason, "goal_reached")
            self.assertEqual(rows[-1]["environment_blocked_goals"], {})
            self.assertEqual(tickets, [])

    def test_recovery_scout_path_failures_are_counted_without_a_strategy_ticket(self):
        world = IronScoutWorld("path_not_found")
        # Distinct failed anchors keep the test focused on recovery accounting.
        world.blocks.update({(x, 63, z): "grass_block" for x in (8, 12, 16, 20) for z in (-12, -6, 6, 12)})
        with tempfile.TemporaryDirectory() as run_dir, patch.object(Skill, "is_cooling", return_value=False):
            result, rows, tickets = self.run_iron_scout(world, 10, run_dir)
            self.assertEqual(result.skills_replan, 0)
            failures = [row for row in rows if row.get("event") == "skill_end" and row["skill"] == "scout_island"]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["outcome"], "env_blocked")
            self.assertEqual(failures[0]["environment"]["wake_on"], "cell_or_inventory_changed")
            failed_approaches = [row for row in rows if row.get("event") == "reach_fallback"
                                 and row["stage"] == "pathfinder"]
            self.assertEqual(len(failed_approaches), 3)
            self.assertTrue(all(not row["ok"] and "path_not_found" in row["reason"] for row in failed_approaches))
            self.assertIn("iron", rows[-1]["environment_blocked_goals"])
            self.assertEqual(tickets, [])

    def test_recovery_scout_contract_bug_still_reports(self):
        with tempfile.TemporaryDirectory() as run_dir:
            _, _, tickets = self.run_iron_scout(IronScoutWorld("bad_args"), 10, run_dir)
            self.assertEqual([(ticket["code"], ticket["category"]) for ticket in tickets],
                             [("CONTRACT_OR_FATAL_ERROR", "bug")])

    def test_three_consecutive_path_failures_extend_existing_cooldown_and_success_resets(self):
        class StuckScout(Scout):
            def run(self, ex, state):
                raise Replan("路径不可达") from ApiError("path_not_found", "no path")

        class RecoveredScout(Scout):
            def run(self, ex, state):
                return iter(())

        world = RichGridWorld()
        planner = CampaignPlanner(registry=_REGISTRY, ledger=())
        failures = [StuckScout(), StuckScout(), StuckScout(), RecoveredScout(), StuckScout()]
        steps = [PlanDecision(skill, "rule", "测试") for skill in failures]
        steps.append(PlanDecision(None, "idle", "测试结束"))
        config = LoopConfig(idle_sleep_s=0, enable_monitor=False)
        with patch.object(planner, "select", side_effect=steps), patch(
            "mcagent.skills.base.time.time", return_value=100.0,
        ), patch.dict(skill_base._COOLDOWN, clear=True):
            recorded = []
            original = Skill.mark_failed

            def record(skill, **kwargs):
                original(skill, **kwargs)
                recorded.append(skill_base._COOLDOWN[skill.goal] - 100.0)

            with patch.object(Skill, "mark_failed", record):
                loop = MainLoop(world, self.state, CountingExecutor(world, self.state), planner,
                                config=config, log=lambda *_: None)
                result = loop.run()
            self.assertEqual(result.skills_replan, 4)
            self.assertEqual(recorded, [Scout.cooldown_s, Scout.cooldown_s, 3 * Scout.cooldown_s, Scout.cooldown_s])
            self.assertTrue(Scout().is_cooling())
