"""Monotonic-clock regression tests for ready, zero-dispatch intervals."""
from __future__ import annotations

import json
import tempfile
import unittest
from math import cos, hypot, sin
from unittest.mock import PropertyMock, patch

from mcagent.client import ApiError
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.breakout_control import BreakoutConfig, BreakoutControl, chunk_of
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.night_prep import (
    FOOD_RECHECK_WAKE, FoodSearchBudget, choose_critical_food, choose_day_food, choose_food_scout,
    choose_food_survey,
)
from mcagent.loop.policy import MINE_RETURN_WAKE, CampaignPlanner, PlanDecision, RulePlanner
from mcagent.loop.routine_explore import ROUTINE_EXPLORE_WAKE
from mcagent.loop.starter_skills import ScoutIsland
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked, Replan, RuntimeConfig, State
from mcagent.skills import REGISTRY, Skill, make, rec
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.breakout import BreakoutTerrain, BreakoutTravel
from mcagent.skills.night_shelter import NightShelter, shelter_at_stance
from mcagent.skills.survey import SurveyIsland
from mcagent.skills.survival_food import FoodSourceBlocked, GatherFood
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.world_memo import SPIRAL_RING_RADII, memo_for
from tests.test_breakout_skills import TravelWorld, road
from tests.test_idle_unstick import blocked_scout
from tests.test_loop_soak import RichGridWorld
from tests.test_night_respawn_bury import CAP, D1, D2, RespawnWorld, edits, shaft
from tests.test_underground_night import MineWorld


class _Clock:
    now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _SpawnColumnWorld(RespawnWorld):
    def __init__(self, *, blocked=False):
        blocks = {(x + 2, y, z): name for (x, y, z), name in shaft(support=True).items()}
        blocks.update({(x, 63, 0): "stone" for x in (0, 1)})
        if blocked:
            blocks[1, 64, 0] = "water"
        super().__init__(blocks=blocks)

    def control(self, **keys):
        self.calls.append(("control", keys))
        if keys.get("forward"):
            yaw = keys["yaw"]
            self.st["pos"][0] -= 1.8 * sin(yaw)
            self.st["pos"][2] -= 1.8 * cos(yaw)
        return {"pos": self.st["pos"].copy(), "on_ground": True}


class _MineExit(Skill):
    name = "return_to_surface"
    goal = "mine:exit"

    def run(self, ex, state):
        if not state.count("stone_pickaxe"):
            raise EnvBlocked("矿道返表受阻：无可走安全踏步（含低耐久工具保护）",
                             missing_predicate="mine_exit_route", searched_volume="已知矿道与四向近场阶梯",
                             wake_on="cell_or_inventory_changed")
        yield rec("resume_mine_exit", {})


class DispatchIdleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clock = _Clock()
        timer = patch("time.monotonic", self.clock)
        timer.start()
        self.addCleanup(timer.stop)
        self.state = State(RuntimeConfig(status_ttl_s=0))
        self.world = RichGridWorld(pos=(-3.5, 32., 1.5))
        self.observer = SoakObserver(tmp.name, ledger=())

    def _run(self, planner, *, max_seconds, sleep=None, max_steps=1):
        return MainLoop(
            self.world, self.state, CountingExecutor(self.world, self.state), planner,
            config=LoopConfig(max_seconds=max_seconds, max_steps=max_steps, idle_sleep_s=5, enable_monitor=False,
                              enable_roadside_scan=False, enable_mob_relog=False),
            observer=self.observer, clock=self.clock, sleep=sleep or self.clock.advance, log=lambda *_: None,
        ).run()

    def _incidents(self):
        return [json.loads(path.read_text(encoding="utf-8"))
                for path in self.observer.incidents_dir.glob("INC-*-P1-dispatch_idle_stall-*.json")]

    def _mine_planner(self):
        return CampaignPlanner(mode="focus", focus_skill=_MineExit.name, ledger=(),
                               registry={_MineExit.name: _MineExit}, clock=self.clock)

    def test_reports_at_sixty_and_updates_same_bundle_on_dispatch(self):
        def sleep(seconds):
            if self.clock.now == 1060:
                opened, = self._incidents()
                self.assertEqual(opened["first_seen_s"], 60)
            self.clock.advance(seconds)
            if self.clock.now == 1075:
                self.world.items["stone_pickaxe"] = 1
                self.state.invalidate_inventory()

        result = self._run(self._mine_planner(), max_seconds=100, sleep=sleep)
        self.assertEqual(result.steps, 1)
        incident, = self._incidents()
        detail = incident["detail"]
        self.assertEqual(incident["count"], 1)
        self.assertEqual(detail["started_elapsed_s"], 0)
        self.assertEqual(detail["duration_s"], 75)
        self.assertEqual(detail["end_reason"], "skill_start")
        self.assertEqual(detail["goal_id"], _MineExit.name)
        self.assertEqual(detail["foot_cell"], [-4, 32, 1])
        self.assertEqual(detail["wake_on"], "cell_or_inventory_changed")
        self.assertEqual(detail["environment"]["missing_predicate"], "mine_exit_route")
        self.assertIn("低耐久工具保护", detail["environment"]["message"])

    def test_run_end_keeps_full_interval_and_no_surface_dispatch(self):
        result = self._run(self._mine_planner(), max_seconds=685)
        self.assertEqual(result.stop_reason, "max_seconds_reached")
        rows = [json.loads(line) for line in self.observer.timeline_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["skill"] for row in rows if row["event"] == "skill_start"], [_MineExit.name])
        incident, = self._incidents()
        self.assertEqual(incident["detail"]["duration_s"], 685)
        self.assertEqual(incident["detail"]["end_reason"], "run_end")

    def test_short_cooldown_does_not_report(self):
        planner = self._mine_planner()
        idle = PlanDecision(None, "idle", "短冷却", cooldown_blocked=True, cooldown_remaining_s=20.)
        self.world.items["stone_pickaxe"] = 1
        with patch.object(planner, "select", side_effect=lambda *_: idle if self.clock.now < 1020
                          else PlanDecision(_MineExit(), "rule", "冷却结束")):
            result = self._run(planner, max_seconds=80)
        self.assertEqual(result.steps, 1)
        self.assertEqual(self._incidents(), [])

    def test_held_loop_is_logged_even_when_model_request_is_pending(self):
        planner = CampaignPlanner(ledger=(), registry={}, clock=self.clock)
        idle = PlanDecision(None, "idle", "同因回环目标暂挂起：lava_bucket（剩余冷却 120.0s）",
                            blocked_goal_id="lava_bucket", idle_wake_on="held_loop", cooldown_remaining_s=120.0)
        with (
            patch.object(planner, "select", return_value=idle),
            patch.object(CampaignPlanner, "scheduler", new_callable=PropertyMock) as scheduler,
        ):
            scheduler.return_value.has_pending.return_value = True
            self._run(planner, max_seconds=20)
        rows = [json.loads(line) for line in self.observer.timeline_path.read_text(encoding="utf-8").splitlines()]
        recorded = [(row["reason"], row["detail"]) for row in rows if row["event"] == "idle_reason"]
        self.assertEqual(recorded, [("held_loop", idle.reason), ("held_loop", idle.reason)])

    def _diamond_day_planner(self, *, hold_mine_diamond: bool = False):
        self.world = RichGridWorld(pos=(0.5, 70.0, 0.5), items={
            "iron_pickaxe": 1, "stone_sword": 1, "acacia_log": 18,
            "cobblestone": 65, "stick": 5, "crafting_table": 1,
        })
        self.world.st.update(is_day=True, time_of_day=400, health=15, food=15, dimension="overworld",
                             on_ground=True, on_fire=False, in_water=False, submerged=False)
        self.state = State(RuntimeConfig(status_ttl_s=0))
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        planner = CampaignPlanner(ledger=(GOAL_MAP["mine_diamond"], GOAL_MAP["shiny_gear"]), clock=self.clock)
        if hold_mine_diamond:
            control = planner.rules.breakout = BreakoutControl(BreakoutConfig(), lambda *_: None)
            for i in range(8):
                control.observe(self.clock() - 8 + i, chunk_of(self.state), tuple(self.state.pos), {}, 0)
                control.failure(self.clock() - 8 + i, "mine_diamond", "mine_diamond", ("replan", "stalled"))
            self.assertEqual(control.held_goals(self.clock()), {"mine_diamond"})
            for level in (2, 3, 4, 6):
                control.dispatched(level)
        return planner

    def test_rule_objective_skips_a_held_goal(self):
        baseline = self._diamond_day_planner()
        self.assertEqual(baseline._strategy.rule_objective(self.state).goal_id, "mine_diamond")
        planner = self._diamond_day_planner(hold_mine_diamond=True)
        self.assertEqual(planner._strategy._held_goal_ids(self.clock()), {"mine_diamond"})
        self.assertEqual(planner._strategy.rule_objective(self.state).goal_id, "shiny_gear")

    def test_held_current_objective_reselects_other_goal_instead_of_idling(self):
        planner = self._diamond_day_planner(hold_mine_diamond=True)
        held_obj = Objective(goal_id="mine_diamond", budget_s=570.0, source="rule", started_at=self.clock())
        planner.current_objective = held_obj
        held_skill, clean_skill = _MineExit(), _MineExit()
        clean_obj = Objective(goal_id="shiny_gear", budget_s=497.0, source="rule", started_at=self.clock())
        with patch.object(planner, "_select_skill", side_effect=[
            PlanDecision(held_skill, "rule", "目标工作", objective=held_obj),
            PlanDecision(clean_skill, "rule", "改选未挂起目标", objective=clean_obj),
        ]) as select_skill:
            decision = planner.select(self.state, [])

        self.assertEqual(select_skill.call_count, 2)
        self.assertIs(decision.skill, clean_skill)
        self.assertEqual(decision.objective, clean_obj)
        self.assertEqual(planner.current_objective.goal_id, "shiny_gear")

    def test_held_goal_releases_selection_and_dispatches_safe_filler(self):
        self.world = RichGridWorld()
        self.world.st.update(is_day=True, time_of_day=400)
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        planner = CampaignPlanner(ledger=(), clock=self.clock)
        control = planner.rules.breakout = BreakoutControl(BreakoutConfig(), lambda *_: None)
        for i in range(8):
            control.observe(self.clock() - 8 + i, chunk_of(self.state), tuple(self.state.pos), {}, 0)
            control.failure(self.clock() - 8 + i, "held_a" if i % 2 else "held_b", "work", ("replan", "stalled"))
        planner._last_selected_goal_id = planner.rules._last_selected_goal_id = "held_a"
        with patch.object(planner, "_select_skill", return_value=PlanDecision(_MineExit(), "rule", "目标工作")):
            decision = planner.select(self.state, [])

        self.assertEqual(decision.skill.name, "gather_wood")
        self.assertTrue(decision.filler)
        self.assertTrue(decision.objective_deferred)
        self.assertEqual(decision.idle_wake_on, "held_loop")
        self.assertGreater(decision.cooldown_remaining_s, 0)
        self.assertIsNone(planner._last_selected_goal_id)
        self.assertIsNone(planner.rules._last_selected_goal_id)

    def test_third_held_dispatch_reselects_with_explicit_exclusions(self):
        planner = self._diamond_day_planner(hold_mine_diamond=True)
        self.world.items.update(diamond=4, bread=6)
        self.world.st.update(health=20, food=20)
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        held = PlanDecision(_MineExit(), "rule", "挂起的战术", goal_work_for="mine_diamond")
        with (
            patch.object(planner, "_select_skill", return_value=held),
            patch.object(planner, "_choose_idle_filler", return_value=None),
            patch.object(planner._strategy, "rule_objective", wraps=planner._strategy.rule_objective) as reselect,
        ):
            for elapsed in (0, 15):
                idle = planner.select(self.state, [])
                self.assertIsNone(idle.skill)
                self.assertEqual((idle.idle_wake_on, idle.blocked_goal_id), ("held_loop", "mine_diamond"))
                self.assertIn(f"{179 - elapsed:.1f}s", idle.reason)
                self.clock.advance(15)
            self.assertEqual(reselect.call_count, 0)
            decision = planner.select(self.state, [])

        self.assertIn("mine_diamond", reselect.call_args.kwargs["exclude_goals"])
        self.assertEqual(planner.current_objective.goal_id, "shiny_gear")
        self.assertEqual(decision.skill.name, "craft_diamond_gear")
        self.assertEqual(decision.objective.goal_id, "shiny_gear")

    def test_held_loop_reconsiders_strategy_when_safe_work_is_still_missing(self):
        planner = self._diamond_day_planner(hold_mine_diamond=True)
        self.world.items.update(diamond=4, bread=6)
        self.world.st.update(health=20, food=20)
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        held = PlanDecision(_MineExit(), "rule", "挂起的战术", goal_work_for="mine_diamond")
        rule_objective = planner._strategy.rule_objective

        def choose(state, **kwargs):
            return rule_objective(state, **kwargs) if self.clock.now >= 1075 else None

        # No eligible short work in this scenario; isolate retry after an empty strategy menu.
        with (
            patch.object(planner, "_select_skill", return_value=held),
            patch.object(planner, "_choose_idle_filler", return_value=None),
            patch("mcagent.loop.policy.choose_held_loop_work", return_value=None),
            patch.object(planner._strategy, "rule_objective", side_effect=choose),
        ):
            for _ in range(5):
                idle = planner.select(self.state, [])
                self.assertIsNone(idle.skill)
                self.assertEqual(idle.idle_wake_on, "held_loop")
                self.clock.advance(15)
            decision = planner.select(self.state, [])

        self.assertEqual(decision.objective.goal_id, "shiny_gear")
        self.assertEqual(decision.skill.name, "craft_diamond_gear")

    def test_failed_night_tactic_does_not_hold_the_strategic_goal(self):
        planner = self._diamond_day_planner()
        self.world.items.update(diamond=4, bread=6)
        self.world.st.update(health=20, food=20)
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        initial = planner.select(self.state, [])
        self.assertEqual(initial.objective.goal_id, "shiny_gear")
        self.assertEqual(initial.skill.name, "craft_diamond_gear")
        obj = initial.objective
        control = planner.rules.breakout = BreakoutControl(BreakoutConfig(), lambda *_: None)
        for elapsed in range(-4, 0):
            tick = self.clock() + elapsed
            control.observe(tick, chunk_of(self.state), tuple(self.state.pos), {}, 0)
            control.failure(tick, obj.goal_id, "night_shelter", ("replan", "回封口矿道的原路不再干燥可站"))
        control.dispatched(2)

        decision = planner.select(self.state, [])

        self.assertEqual(decision.objective, obj)
        self.assertEqual(decision.skill.name, "craft_diamond_gear")

    def test_held_loop_without_other_objective_mines_a_small_batch(self):
        self._diamond_day_planner()
        self.world.items["cobblestone"] = 4
        self.state.set_inventory(self.world.inventory())
        planner = CampaignPlanner(ledger=(GOAL_MAP["mine_diamond"],), clock=self.clock)
        decision = self._select_after_held_idles(planner)
        self.assertEqual((decision.skill.name, decision.skill.args["count"]), ("mine_stone", 1))
        self.assertTrue(decision.filler and decision.objective_deferred)
        self.assertIsNone(planner.current_objective)

    def test_held_loop_at_night_extends_a_safe_sealed_mine(self):
        with patch.dict(_COOLDOWN, clear=True):
            world = MineWorld(y=-40, pick="iron_pickaxe", cobble=32)
            ex, self.state = world.underground_session()
            drive(RulePlanner().choose(self.state).skill, ex, self.state)
            self.assertTrue(self.state.is_in_sealed_shelter())
            plugs = self.state.get_sealed_shelter()["exit_plan"]["seal_cells"]
            planner = CampaignPlanner(ledger=(GOAL_MAP["mine_diamond"],), clock=self.clock)

            decision = self._select_after_held_idles(planner)
            self.assertEqual(decision.skill.name, "night_mine_branch")
            drive(decision.skill, ex, self.state)
            self.assertTrue(world.dug_with)
            self.assertTrue(all(world.blocks.get(pos) == "cobblestone" for pos in plugs))

    def _select_after_held_idles(self, planner):
        control = planner.rules.breakout = BreakoutControl(BreakoutConfig(), lambda *_: None)
        for i in range(4):
            control.observe(self.clock() + i - 4, chunk_of(self.state), tuple(self.state.pos), {}, 0)
            control.failure(self.clock() + i - 4, "mine_diamond", "mine_diamond", ("replan", "stalled"))
        held = PlanDecision(_MineExit(), "rule", "挂起的战术", goal_work_for="mine_diamond")
        with (
            patch.object(planner, "_select_skill", return_value=held),
            patch.object(planner, "_choose_idle_filler", return_value=None),
        ):
            for _ in range(2):
                self.assertIsNone(planner.select(self.state, []).skill)
                self.clock.advance(15)
            return planner.select(self.state, [])

    def test_respawn_without_refuge_has_short_recheck(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        self.world.st.update(is_day=False, time_of_day=18000)
        self.state.set_status(self.world.status())
        idle = planner.rules._choose_respawn_refuge(self.state)

        self.assertIsNone(idle.skill)
        self.assertEqual((idle.idle_wake_on, idle.cooldown_remaining_s), ("night_safety_recheck", 4.0))

    def test_safe_mode_idle_rechecks_by_day_by_night_and_in_focus(self):
        for tod, remaining, focus, expected in ((400, 65., False, 10.), (18000, 5., False, 5.),
                                                 (400, 0.5, True, 2.)):
            with self.subTest(tod=tod, remaining=remaining, focus=focus):
                planner = self._mine_planner() if focus else CampaignPlanner(registry={}, ledger=(), clock=self.clock)
                self.world.st.update(is_day=tod == 400, time_of_day=tod)
                self.state.set_status(self.world.status())
                self.state.set_inventory(self.world.inventory())
                self.state.safe_mode_until = self.clock() + remaining
                idle = planner.select(self.state, [])

                self.assertIsNone(idle.skill)
                self.assertEqual((idle.idle_wake_on, idle.cooldown_remaining_s), ("cooldown", expected))

    def test_routine_explore_backoff_reports_deadline_and_caps_sleep(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        idle = PlanDecision(None, "idle", "探索退避", idle_wake_on=ROUTINE_EXPLORE_WAKE,
                            cooldown_remaining_s=2.5)
        with (patch.object(planner, "select", return_value=idle),
              patch.object(self.observer, "on_dispatch_idle", wraps=self.observer.on_dispatch_idle) as observe):
            self._run(planner, max_seconds=2.5)

        self.assertEqual(observe.call_args.kwargs["wake_on"], ROUTINE_EXPLORE_WAKE)
        self.assertEqual(observe.call_args.kwargs["deadline_mono"], 1002.5)
        self.assertEqual(self.clock(), 1002.5)

    def test_exposed_night_after_three_timed_rechecks_seals_a_pit(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))
        self.world = RespawnWorld(blocks=shaft(support=True))
        memo_for(self.state).set_spawn((10, 64, 0), overwrite=True)
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        idle = PlanDecision(None, "idle", "普通封洞和探路均挂起", idle_wake_on="day", cooldown_remaining_s=4.0)
        with (patch.object(self.world, "wait_ready", self.world.status, create=True),
              patch.object(planner, "select", return_value=idle),
              patch.object(self.observer, "on_skill_start", wraps=self.observer.on_skill_start) as start):
            result = self._run(planner, max_seconds=15, max_steps=0)

        self.assertEqual(result.skills_completed, 1)
        rows = [json.loads(line) for line in self.observer.timeline_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["elapsed_s"] for row in rows if row["event"] == "skill_start"], [12.0])
        skill = start.call_args.args[0]
        self.assertEqual(skill.name, "breakout_terrain")
        self.assertTrue(skill.shelter_only)
        self.assertEqual(edits(self.world), [("dig", D1), ("dig", D2), ("place", CAP)])
        self.assertTrue(self.state.is_in_sealed_shelter())

    def test_sealed_hold_has_timed_recheck_for_opening_pending_cut_and_critical_hunger(self):
        rules = CampaignPlanner(registry={}, ledger=(), clock=self.clock).rules
        for update, hp, expected in (
            ({"opening": True}, 20, ("cooldown", 10.0)),
            ({"pending_cut": True}, 20, ("cooldown", 10.0)),
            ({}, 7.7, ("cooldown", 10.0)),
            ({}, 20, ("day", None)),
        ):
            with self.subTest(update=update, hp=hp):
                self.world.st.update(is_day=False, time_of_day=18000, health=hp, food=9)
                self.state.set_status(self.world.status())
                info = {"kind": "alcove", "dim": "overworld", "pos": self.state.pos, **update}
                self.state.set_sealed_shelter(info)
                idle = rules._choose_shelter_work(self.state, self.state.snapshot(), info)
                self.assertIsNone(idle.skill)
                self.assertEqual((idle.idle_wake_on, idle.cooldown_remaining_s), expected)

    def test_surface_return_hold_without_route_deadline_rechecks_in_ten_seconds(self):
        self.world.items["stone_pickaxe"] = 1
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        rules = self._mine_planner().rules
        with patch("mcagent.loop.policy.return_deferred", return_value=True):
            idle = rules._choose_surface_return(self.state, "地下路不通")
        self.assertIsNone(idle.skill)
        self.assertTrue(idle.objective_deferred)
        self.assertEqual((idle.idle_wake_on, idle.cooldown_remaining_s), (MINE_RETURN_WAKE, 10.0))

    def test_spawn_column_after_three_night_rechecks_walks_before_sealing(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))
        self.world = _SpawnColumnWorld()
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        idle = PlanDecision(None, "idle", "普通封洞和探路均挂起", idle_wake_on="day", cooldown_remaining_s=4.0)
        with (patch.object(self.world, "wait_ready", self.world.status, create=True),
              patch.object(planner, "select", return_value=idle),
              patch.object(self.observer, "on_skill_start", wraps=self.observer.on_skill_start) as start):
            result = self._run(planner, max_seconds=15, max_steps=0)
        self.assertEqual(result.skills_completed, 1)
        rows = [json.loads(line) for line in self.observer.timeline_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["elapsed_s"] for row in rows if row["event"] == "skill_start"], [12.0])
        skill = start.call_args.args[0]
        self.assertTrue(skill.shelter_only and skill.leave_spawn_column)
        first_op, keys = next((op, args) for op, args in self.world.calls if op in ("control", "dig", "place"))
        self.assertEqual(first_op, "control")
        self.assertTrue(keys["forward"])
        self.assertFalse(keys.get("jump"))
        self.assertEqual(edits(self.world), [("dig", (2, 63, 0)), ("dig", (2, 62, 0)), ("place", (2, 64, 0))])
        self.assertEqual(shelter_at_stance(self.state, self.state.st)["cap"], (2, 64, 0))

    def test_spawn_column_exit_does_not_cross_water_or_edit_spawn(self):
        self.world = _SpawnColumnWorld(blocked=True)
        ex, state = self.world.session()
        memo_for(state).set_spawn(state.pos)
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        loop = MainLoop(self.world, state, ex, planner, clock=self.clock, log=lambda *_: None)
        self.assertIsNone(loop._night_hold_pit(planner.rules, loop._night_hold_site(state.st)))
        with self.assertRaises(EnvBlocked):
            drive(BreakoutTerrain(shelter_only=True, leave_spawn_column=True), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.pos, [0.5, 64.0, 0.5])

    def test_post_diamond_survey_backoff_allows_same_cell_unstick_before_stall(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))
        self.world = RichGridWorld(
            blocks={(x, 63, 0): "dirt" for x in (-1, 0, 1)},
            items={"diamond_pickaxe": 1, "diamond": 5, "cooked_beef": 6},
        )
        self.world.st.update(is_day=True, time_of_day=400)
        self.world.completed_advancements = [
            "minecraft:story/iron_tools", "minecraft:story/smelt_iron",
            "minecraft:story/mine_diamond", "minecraft:story/shiny_gear",
        ]
        self.state.set_status(self.world.status())
        self.state.set_inventory(self.world.inventory())
        planner = CampaignPlanner(registry={ScoutIsland.name: ScoutIsland}, ledger=(), clock=self.clock)
        planner.rules.completed_advancements.update(self.world.completed_advancements)
        planner.rules._post_diamond_survey_until = self.clock.now + 240
        planner.rules.record_environment_block(ScoutIsland(), blocked_scout(), self.state)

        result = self._run(planner, max_seconds=80)

        self.assertEqual(result.steps, 1)
        self.assertNotEqual(self.state.pos, [0.5, 64.0, 0.5])
        self.assertEqual(self._incidents(), [])

    def test_reconnect_time_is_not_part_of_either_idle_interval(self):
        planner = self._mine_planner()
        status = self.world.status
        reconnected = False

        def status_with_disconnect(*args, **kwargs):
            if self.clock.now >= 1045 and not reconnected:
                raise ApiError("not_connected", "socket closed")
            return status(*args, **kwargs)

        def ensure_connected():
            nonlocal reconnected
            self.clock.advance(80)
            reconnected = True
            return {"ok": True}

        with (patch.object(self.world, "status", side_effect=status_with_disconnect),
              patch.object(self.world, "ensure_connected", ensure_connected, create=True)):
            result = self._run(planner, max_seconds=170)
        self.assertTrue(reconnected)
        self.assertEqual(result.steps, 0)
        self.assertEqual(self._incidents(), [])

    def test_normal_shelter_countdown_and_safe_mode_do_not_report(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        self.world.st.update(pos=[0.5, 81, 0.5], time_of_day=20000, is_day=False,
                             nearest_hostile={"id": 1, "name": "spider", "dist": 9.6})
        self.state.set_status(self.world.status())
        self.state.set_sealed_shelter({"dim": "overworld", "pos": self.world.st["pos"], "kind": "alcove"})

        def sleep(seconds):
            self.clock.advance(seconds)
            self.world.st["time_of_day"] += int(20 * seconds)

        self._run(planner, max_seconds=75, sleep=sleep)
        self.assertEqual(self._incidents(), [])
        self.state.set_sealed_shelter(None)
        self.world.st.update(time_of_day=400, is_day=True, nearest_hostile=None)
        self.state.safe_mode_until = self.clock.now + 70
        self._run(planner, max_seconds=75)
        self.assertEqual(self._incidents(), [])

    def test_night_danger_rechecks_within_four_seconds_even_with_long_idle_sleep(self):
        self.world.st.update(
            pos=[0.1, 81, 0.5], is_day=False, time_of_day=18000,
            nearest_hostile={"id": 1, "name": "spider", "dist": 9.6},
        )
        self.state.set_sealed_shelter({"dim": "overworld", "kind": "alcove", "pos": (-0.1, 81, 0.5)})
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            self.clock.advance(seconds)

        result = self._run(planner, max_seconds=4, sleep=sleep)

        self.assertEqual(result.steps, 0)
        self.assertEqual(sleeps, [4.0])

    def test_verified_foot_cell_or_inventory_change_restarts_the_timer(self):
        planner = CampaignPlanner(registry={}, ledger=(), clock=self.clock)

        def sleep(seconds):
            self.clock.advance(seconds)
            if self.clock.now == 1045:
                self.world.st["pos"] = [-2.5, 32., 1.5]
            elif self.clock.now == 1090:
                self.world.items["stone_pickaxe"] = 1
                self.state.invalidate_inventory()

        self._run(planner, max_seconds=140, sleep=sleep)
        self.assertEqual(self._incidents(), [])


class RelocateNoneLoggingTests(unittest.TestCase):
    def test_fifty_calls_in_one_second_emit_once_until_window_expires(self):
        clock = _Clock()
        records = []
        budget = FoodSearchBudget(on_relocate_none=records.append)
        start = clock.now
        with patch("mcagent.loop.night_prep.monotonic", clock):
            for i in range(50):
                clock.now = start + i / 50
                budget.record_none("scout_island", "scout_retry", remaining_s=60 - i / 50)
            self.assertEqual([r["result"]["remaining_s"] for r in records], [60])

            clock.now = start + 14.99
            budget.record_none("scout_island", "scout_retry", remaining_s=45.01)
            self.assertEqual(len(records), 1)

            clock.now = start + 15
            budget.record_none("scout_island", "scout_retry", remaining_s=45)
            self.assertEqual([r["result"]["remaining_s"] for r in records], [60, 45])

    def test_interleaved_reasons_are_throttled_independently(self):
        records = []
        budget = FoodSearchBudget(on_relocate_none=records.append)
        reasons = [
            ("scout_island", "scout_retry", None),
            ("scout_island", "cant_search", None),
            ("scout_island", "cant_search", "night_window"),
            ("scout_island", "cant_search", "hostile_clearance"),
            ("survey_island", "cant_search", "hostile_clearance"),
        ]
        with patch("mcagent.loop.night_prep.monotonic", _Clock()):
            for source, why, blocker in reasons * 2:
                budget.record_none(source, why, blocker=blocker)

        self.assertEqual(
            [(r["result"]["source"], r["result"]["why"], r["result"]["blocker"]) for r in records],
            reasons,
        )


class CriticalFoodDispatchTests(unittest.TestCase):
    def setUp(self):
        self.clock = _Clock()
        self.world = RichGridWorld(pos=(15.5, 64.0, 0.5), items={"iron_pickaxe": 1})
        self.world.st.update(health=8, food=12, dimension="overworld", time_of_day=400, is_day=True)
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(ledger=(GOAL_MAP["shiny_gear"],), clock=self.clock)
        self.rules = self.planner.rules
        self.planner.record_environment_block(
            make("gather_food", {}), FoodSourceBlocked("无近场食源", seen_prey=set(), empty_scan=False), self.state,
        )
        self.planner.record_environment_block(
            GatherFood.for_wide_search(),
            FoodSourceBlocked("无宽域食源", seen_prey=set(), empty_scan=False, retry_local=True, wide=True),
            self.state,
        )

    def _scout(self):
        return choose_food_scout(self.rules, self.state, self.state.snapshot())

    def test_food_scout_backoff_survives_chunk_and_world_scope_changes(self):
        # The strategy creates a fresh tactical planner for every objective expansion.
        def scout_from_objective():
            return choose_food_scout(self.rules.for_objective("shiny_gear"), self.state, self.state.snapshot())

        self.assertEqual(scout_from_objective().args["radius"], 12)
        self.world.st["pos"][0] = 16.5
        # A dimension round trip changes State.world_scope's epoch even though a chunk crossing alone doesn't.
        self.state.set_status({**self.world.status(), "dimension": "the_nether"})
        self.state.set_status(self.world.status())
        self.clock.advance(59)
        self.assertIsNone(scout_from_objective())
        self.clock.advance(1)
        self.assertEqual(scout_from_objective().args["radius"], 12)
        self.clock.advance(179)
        self.assertIsNone(self._scout())
        self.clock.advance(1)
        self.assertEqual(scout_from_objective().args["radius"], 12)

    def test_observed_food_supply_resets_the_failed_scout_streak(self):
        self.assertIsNotNone(self._scout())
        self.clock.advance(60)
        self.assertIsNotNone(self._scout())
        self.world.items["bread"] = 1
        self.state.set_inventory(self.world.inventory())
        self.rules.choose(self.state)
        del self.world.items["bread"]
        self.state.set_inventory(self.world.inventory())
        self.assertIsNotNone(self._scout())
        self.clock.advance(59)
        self.assertIsNone(self._scout())
        self.clock.advance(1)
        self.assertIsNotNone(self._scout())

    def test_food_survey_is_dispatched_once_across_both_entry_points_and_moves_32_blocks(self):
        self.assertIsNotNone(self._scout())
        for x in range(-40, 70):
            for z in range(-2, 3):
                self.world.blocks[x, 63, z] = "grass_block"
        # Shortage caused this replacement, so the outer campaign gate must not replace it again.
        departure = PlanDecision(make("mine_diamond", {}), "rule", "开始采钻")
        with patch.object(self.planner, "_select_skill",
                          side_effect=lambda *_: self.rules.for_objective("shiny_gear")._gate_surface_dispatch(
                              self.state, departure,
                          )):
            decision = self.planner.select(self.state, [])
        self.assertEqual(decision.skill.name, "survey_island")
        self.assertTrue(decision.environment_recovery)
        self.assertTrue(decision.objective_deferred)
        self.assertIsNone(self.planner.make_relocate_skill(self.state))
        start = self.state.pos
        drive(decision.skill, self.ex, self.state)
        self.assertGreaterEqual(hypot(self.state.pos[0] - start[0], self.state.pos[2] - start[2]), 32)

    def test_relocation_uses_food_survey_during_repeated_short_scout_backoff(self):
        for wait in (0, 60):
            self.clock.advance(wait)
            scout = self.planner.make_relocate_skill(self.state)
            self.assertEqual((scout.name, scout.args["radius"]), ("scout_island", 12))

        self.clock.advance(20)
        survey = self.planner.make_relocate_skill(self.state)
        self.assertEqual((survey.name, survey.minimum_distance), ("survey_island", 32))
        self.assertIsNone(self.planner.make_relocate_skill(self.state))

    def test_area_banned_short_scout_allows_bounded_food_survey(self):
        with patch("mcagent.loop.brake_ledger.area_banned", side_effect=lambda name, *_a, **_k: name == "scout_island"):
            survey = self.rules.make_relocate_skill(self.state, minimum_distance=24)
            self.assertEqual(survey.name, "survey_island")
            self.assertEqual(survey.minimum_distance, 32)
            self.clock.advance(179)
            self.assertIsNone(choose_critical_food(self.rules, self.state).skill)
            self.clock.advance(1)
            self.assertEqual(choose_critical_food(self.rules, self.state).skill.name, "survey_island")

    def test_failed_food_survey_retries_from_a_new_sector_after_finishing_the_global_spiral(self):
        self.world.st.update(health=8.63, food=17)
        self.state.set_status(self.world.status())
        memo = memo_for(self.state)
        for sector in range(4):
            memo.mark_sector_done(sector)
        # G-2396 used the outer ring: sector 5, 6, 7, then 0 without landing 32 blocks away.
        memo.advance_spiral_cursor(steps=(len(SPIRAL_RING_RADII) - 1) * 8 + 5)
        self.assertIsNotNone(self._scout())
        self.clock.advance(60)
        self.assertIsNotNone(self._scout())
        self.clock.advance(25)

        bearings = []

        def sample(_ex, _state, *, sector_idx, **_kwargs):
            bearings.append(sector_idx)
            yield rec("survey_sample")
            return {"landmarks": ["village"]}  # A scan can advance the global spiral without moving.

        def miss(survey):
            self.assertIsInstance(survey, SurveyIsland)
            self.assertEqual(survey.minimum_distance, 32)
            with self.assertRaisesRegex(Replan, "至少 32 格"):
                drive(survey, self.ex, self.state)

        with patch("mcagent.skills.survey.survey_sector", side_effect=sample):
            miss(self.planner.make_relocate_skill(self.state))
            self.assertEqual(bearings, [5, 6, 7, 0])
            self.assertTrue(memo.is_island_survey_exhausted())
            self.assertFalse(SurveyIsland().can_start(self.state))

            for expected_sector in (1, 5):
                self.clock.advance(155)
                self.assertIsNotNone(self._scout())
                self.clock.advance(24)
                self.assertIsNone(self.planner.make_relocate_skill(self.state))
                self.clock.advance(1)
                if expected_sector == 1:
                    self.state.set_status({**self.world.status(), "is_day": False, "time_of_day": 16000})
                    self.assertIsNone(self.planner.make_relocate_skill(self.state))
                    self.state.set_status(self.world.status())
                    self.state.safe_mode_until = float("inf")
                    self.assertIsNone(self.planner.make_relocate_skill(self.state))
                    self.state.safe_mode_until = 0.0
                    with patch("mcagent.loop.brake_ledger.area_banned",
                               side_effect=lambda name, *_a, **_k: name == SurveyIsland.name):
                        self.assertIsNone(self.planner.make_relocate_skill(self.state))
                bearings.clear()
                miss(self.planner.make_relocate_skill(self.state))
                self.assertEqual(bearings[0], expected_sector)
                self.assertFalse(SurveyIsland().can_start(self.state))

            self.clock.advance(59)
            self.assertIsNone(choose_food_survey(self.rules, self.state, self.state.snapshot()))
            self.clock.advance(1)
            survey = choose_food_survey(self.rules, self.state, self.state.snapshot())
            self.assertIsInstance(survey, SurveyIsland)
            self.assertNotEqual(survey.retry_sector, 5)
            self.assertIsNone(choose_food_survey(self.rules, self.state, self.state.snapshot()))

    def test_tier3_food_stall_relocates_once_while_both_food_paths_are_cooling(self):
        self.world.st.update(health=7.7, food=9)
        self.state.set_status(self.world.status())
        travel_world = TravelWorld(road())
        travel_world.st.update(self.world.status(), pos=list(self.state.pos))
        budget = self.rules._food_search
        budget.scout_retry = budget.survey_retry = ("overworld", self.clock() + 180)
        for t in (self.clock() - 5, self.clock() - 3, self.clock() - 1):
            budget.record_survey_result(t, 4)
        self.assertIsNone(self.planner.make_relocate_skill(self.state))
        loop = MainLoop(self.world, self.state, self.ex, self.planner, clock=self.clock, log=lambda *_: None)
        idle = PlanDecision(None, "idle", "残血短迁受阻", env_stalled=True,
                            blocked_goal_id="gather_food", idle_wake_on=FOOD_RECHECK_WAKE)
        loop._try_abandon_tier3_goal("gather_food", tuple(self.state.pos), "环境挂起", env_stalled=True)
        skill = loop._retry_tier3_relocation(idle).skill
        self.assertIsInstance(skill, BreakoutTravel)
        self.assertIsNone(self.rules.make_relocate_skill(self.state, minimum_distance=32))
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", []))
        start_x = self.state.pos[0]
        drive(skill, CountingExecutor(travel_world, self.state), self.state)
        self.assertGreaterEqual(abs(self.state.pos[0] - start_x), 32)
        self.assertNotEqual(int(self.state.pos[0] // 32), int(start_x // 32))

    def test_food_cooldown_override_does_not_replace_near_hostile_response(self):
        self.world.st.update(health=7.7, food=9, nearest_hostile={"name": "zombie", "dist": 9})
        self.state.set_status(self.world.status())
        budget = self.rules._food_search
        budget.scout_retry = budget.survey_retry = ("overworld", self.clock() + 180)
        skill = self.rules.make_relocate_skill(self.state, minimum_distance=32)
        self.assertNotIsInstance(skill, BreakoutTravel)

    def test_factory_records_scout_backoff_and_survey_exhaustion(self):
        with tempfile.TemporaryDirectory() as log_dir:
            observer = SoakObserver(log_dir, ledger=())
            MainLoop(self.world, self.state, self.ex, self.planner, observer=observer, clock=self.clock)
            self.assertIsNotNone(self._scout())
            memo_for(self.state).advance_spiral_cursor(steps=len(SPIRAL_RING_RADII) * 8)
            self.assertIsNone(self.planner.make_relocate_skill(self.state))
            rows = [json.loads(line) for line in observer.timeline_path.read_text(encoding="utf-8").splitlines()]
            reasons = [r for r in rows if r["event"] == "relocate_none"]
            self.assertEqual([(r["source"], r["why"]) for r in reasons], [
                ("scout_island", "scout_retry"), ("survey_island", "try_make_none"), ("factory", "food_search"),
            ])
            self.assertEqual(reasons[1]["blocker"], "survey_exhausted")

    def test_daytime_shallow_water_dispatches_surface_before_food_wait(self):
        with patch.object(self.rules, "_choose_ocean_departure", return_value=None):
            for health, choose in (
                (6.75, lambda: choose_day_food(self.rules, self.state, self.state.snapshot())),
                (6.75, lambda: choose_critical_food(self.rules, self.state)),
                (5.0, lambda: choose_critical_food(self.rules, self.state)),
            ):
                with self.subTest(health=health, choose=choose):
                    self.state.set_status({**self.world.status(), "health": health, "food": 14,
                                           "in_water": True, "submerged": False, "on_ground": False})
                    decision = choose()
                    self.assertIsNotNone(decision)
                    self.assertIsNotNone(decision.skill)
                    self.assertEqual(decision.skill.name, "emergency_escape")
                    self.assertEqual(decision.skill.args["intent"], "surface")
                    self.assertTrue(decision.objective_deferred)
                    self.assertTrue(decision.environment_recovery)

    def test_dry_stance_block_does_not_dispatch_surface(self):
        self.state.set_status({**self.world.status(), "health": 6.75, "food": 14,
                               "in_water": False, "submerged": False, "on_ground": False})
        self.assertIsNone(choose_day_food(self.rules, self.state, self.state.snapshot()))
        decision = choose_critical_food(self.rules, self.state)
        self.assertIsNone(decision.skill)
        self.assertEqual(decision.idle_wake_on, FOOD_RECHECK_WAKE)

    def test_no_food_survey_at_night_or_on_unsafe_footing(self):
        for status in ({"is_day": False, "time_of_day": 16000}, {"on_ground": False}, {"in_water": True}):
            with self.subTest(status=status):
                self.state.set_status({**self.world.status(), **status})
                decision = choose_critical_food(self.rules, self.state)
                self.assertNotIn(getattr(decision.skill, "name", None), ("scout_island", "survey_island"))
                self.assertIsNone(self.planner.make_relocate_skill(self.state))

    def test_survey_scan_without_displacement_does_not_count_as_food_relocation(self):
        self.assertIsNotNone(self._scout())
        skill = choose_critical_food(self.rules, self.state).skill
        with self.assertRaisesRegex(Replan, "至少 32 格"):
            drive(skill, self.ex, self.state)
        self.assertEqual(self.ex.acts, [])

    def test_daytime_tier3_food_stall_replans_without_abandoning_a_ledger_goal(self):
        self.assertIsNotNone(self._scout())
        loop = MainLoop(self.world, self.state, self.ex, self.planner, clock=self.clock, log=lambda *_: None)
        idle = PlanDecision(None, "idle", "残血短迁受阻", env_stalled=True,
                            blocked_goal_id="gather_food", idle_wake_on=FOOD_RECHECK_WAKE)
        with patch.object(self.planner, "abandon_goal", wraps=self.planner.abandon_goal) as abandon:
            self.assertTrue(loop._try_abandon_tier3_goal("gather_food", tuple(self.state.pos), "环境挂起",
                                                       env_stalled=True))
            relocated = loop._retry_tier3_relocation(idle)
            abandon.assert_not_called()
        self.assertEqual(relocated.skill.name, "survey_island")
        self.assertTrue(relocated.environment_recovery)
        self.assertIs(loop._retry_tier3_relocation(idle), idle)


class NightRouteBlockedRecoveryTests(unittest.TestCase):
    """C-1413: a blocked seal route on dry ground must move or seal, not idle exposed."""

    def setUp(self):
        self.clock = _Clock()
        timer = patch("time.monotonic", self.clock)
        timer.start()
        self.addCleanup(timer.stop)
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    @staticmethod
    def _world(hp, hostile_dist=None):
        world = RichGridWorld(pos=(0.5, 64.0, 0.5))
        world.st.update(is_day=False, time_of_day=18000, dimension="overworld",
                        health=hp, food=9, on_ground=True, in_water=False)
        world.st["nearest_hostile"] = (
            {"name": "zombie", "dist": hostile_dist} if hostile_dist is not None else None
        )
        _, state = world.session()
        return state

    def _planner(self, *skills, min_verified="live"):
        return RulePlanner(ledger=(), min_verified=min_verified,
                           registry={name: REGISTRY[name] for name in skills}, clock=self.clock)

    @staticmethod
    def _block_shelter(planner, state, error=None):
        planner.record_environment_block(NightShelter(), error or EnvBlocked(
            "实心地避难所移位寻路受阻，已排除落脚格 [(1, 64, 0)]",
            missing_predicate="reachable_night_shelter_route",
            searched_volume="当前站位及避难所近场路线", wake_on="chunk_moved",
        ), state)

    def test_low_hp_route_block_releases_short_scout_to_dry_ground(self):
        for hp in (7.7, 9.6):
            for kind in ("route", "plain", "breakout"):
                with self.subTest(hp=hp, kind=kind):
                    state = self._world(hp, hostile_dist=12.5)
                    planner = self._planner("night_shelter", "scout_island")
                    error = None
                    if kind == "plain":
                        error = EnvBlocked(
                            "封口站位寻路受阻，已排除落脚格 [(1, 64, 0)]",
                            missing_predicate="safe_night_shelter_site",
                            searched_volume="当前站位及避难所近场路线", wake_on="chunk_moved",
                        )
                    self._block_shelter(planner, state, error)
                    if kind == "breakout":
                        planner.record_environment_block(BreakoutTerrain(shelter_only=True), EnvBlocked(
                            "未证实可安全脱困的地形动作", missing_predicate="breakout:terrain",
                            searched_volume="当前脚列、邻格及局部岸线", wake_on="cell_or_inventory_changed",
                        ), state)

                    decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

                    self.assertIsNotNone(decision)
                    self.assertIsNotNone(decision.skill, decision.reason)
                    self.assertEqual((decision.skill.name, decision.skill.args["radius"]),
                                     ("scout_island", 12))

    def test_breakout_cooldown_does_not_block_the_short_scout(self):
        state = self._world(7.7, hostile_dist=12.5)
        planner = self._planner("night_shelter", "scout_island")
        self._block_shelter(planner, state)

        with patch.dict(_COOLDOWN, {"recovery:breakout_night_shelter": float("inf")}):
            decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

        self.assertEqual((decision.skill.name, decision.skill.args["radius"]), ("scout_island", 12))

    def test_exhausted_scouts_without_close_hostile_wait_for_dawn(self):
        state = self._world(7.7, hostile_dist=9.0)
        planner = self._planner("night_shelter", "scout_island")
        self._block_shelter(planner, state)
        cell = planner._env_recovery_cell(state)
        planner._env_recovery_counts[cell] = planner._max_env_recovery_per_cell

        with patch.dict(_COOLDOWN, {"explore:island": float("inf")}):
            decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

        self.assertIsNone(decision.skill)
        self.assertEqual(decision.idle_wake_on, "day")
        self.assertFalse(decision.safety_escape)

    def test_exhausted_scouts_seal_a_pit_when_breakout_is_available(self):
        state = self._world(7.7, hostile_dist=9.0)
        planner = self._planner("night_shelter", "scout_island", min_verified="offline")
        self._block_shelter(planner, state)
        cell = planner._env_recovery_cell(state)
        planner._env_recovery_counts[cell] = planner._max_env_recovery_per_cell

        with patch.dict(_COOLDOWN, {"explore:island": float("inf")}):
            decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

        self.assertIsNotNone(decision.skill)
        self.assertEqual(decision.skill.name, "breakout_terrain")
        self.assertTrue(decision.skill.shelter_only)

    def test_cooling_scout_with_budget_still_tries_a_pit(self):
        state = self._world(7.7, hostile_dist=9.0)
        planner = self._planner("night_shelter", "scout_island", min_verified="offline")
        self._block_shelter(planner, state)

        with patch.dict(_COOLDOWN, {"explore:island": float("inf")}):
            decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

        self.assertIsNotNone(decision.skill)
        self.assertEqual(decision.skill.name, "breakout_terrain")
        self.assertTrue(decision.skill.shelter_only)

    def test_breakout_cooling_drops_to_a_day_wait(self):
        state = self._world(7.7, hostile_dist=9.0)
        planner = self._planner("night_shelter", "scout_island", min_verified="offline")
        self._block_shelter(planner, state)
        cell = planner._env_recovery_cell(state)
        planner._env_recovery_counts[cell] = planner._max_env_recovery_per_cell

        with patch.dict(_COOLDOWN, {
            "explore:island": float("inf"), "recovery:breakout_night_shelter": float("inf"),
        }):
            decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

        self.assertIsNone(decision.skill)
        self.assertEqual(decision.idle_wake_on, "day")
        self.assertFalse(decision.safety_escape)

    def test_close_hostile_still_keeps_the_short_recheck(self):
        state = self._world(7.7, hostile_dist=5.0)
        planner = self._planner("night_shelter", "scout_island")
        self._block_shelter(planner, state)
        cell = planner._env_recovery_cell(state)
        planner._env_recovery_counts[cell] = planner._max_env_recovery_per_cell

        with patch.dict(_COOLDOWN, {"explore:island": float("inf")}):
            decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

        self.assertIsNone(decision.skill)
        self.assertTrue(decision.safety_escape)
        self.assertIsNone(decision.idle_wake_on)

    def test_fallback_propagates_the_short_scout_dispatch(self):
        state = self._world(7.7, hostile_dist=12.5)
        planner = self._planner("night_shelter", "scout_island")
        self._block_shelter(planner, state)

        decision = planner._choose_night_shelter_fallback(state, state.snapshot())

        self.assertEqual(decision.skill.name, "scout_island")
        self.assertEqual(decision.skill.args["radius"], 12)

    def test_water_underfoot_keeps_the_careful_relocation_gate(self):
        state = self._world(7.7, hostile_dist=12.5)
        state.set_status({**state.snapshot(), "in_water": True})
        planner = self._planner("night_shelter", "scout_island")
        self._block_shelter(planner, state)

        decision = planner._night_surface_guard(state, state.snapshot(), "低血量夜间避险")

        self.assertNotEqual(getattr(decision.skill, "name", None), "scout_island")
