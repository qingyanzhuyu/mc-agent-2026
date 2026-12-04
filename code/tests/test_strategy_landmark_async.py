"""地标机会、在途战略结果和目标切换的技能边界回归。"""
from __future__ import annotations

import threading
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.diamond_push import side_target_confirmed_reachable
from mcagent.loop.goals import GOALS, GOAL_MAP
from mcagent.planner import llm as llm_mod
from mcagent.planner.llm import LLMClient
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base as skill_base
from mcagent.skills.buried_landmark import BuriedTravel, blocked_access
from mcagent.skills.landmark_nav import (
    LandmarkRouteBlocked, goto_known_landmark_or_biome, walk_to_landmark_anchor,
)
from mcagent.skills.mine_return import has_return_mine_trail
from mcagent.skills.mining import MiningToolUnavailable
from mcagent.skills.survey import DiscoverStructure
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import WorldResourceMemo, memo_for
from tests.test_strategy_convergence import FakeClock, _fresh_state, _ok_json, _wait_worker


# Isolate landmark review from the opening rush and the later campaign tier gates.
_LANDMARK_LEDGER = tuple(
    replace(g, tier="T1", est_cost_s=3.0) if g.id == "follow_ender_eye" else g for g in GOALS
    if g.id != "iron_tools"
)


class LandmarkAsyncTests(unittest.TestCase):
    def setUp(self) -> None:
        for reset in (llm_mod._reset_semaphores, reset_world_memo, skill_base._COOLDOWN.clear):
            reset()
            self.addCleanup(reset)
        self.clock = FakeClock()

    def _start_pending_objective(self, *, review_goal="upgrade_tools", start_empty=False):
        state = _fresh_state()
        entered = threading.Event()
        release = threading.Event()
        rows: list[dict] = []

        def poster(*_args):
            if entered.is_set():
                return _ok_json({"goal_id": review_goal, "budget_s": 240, "why": "地标复核"})
            entered.set()
            if not release.wait(timeout=5.0):
                raise AssertionError("未释放异步目标响应")
            return _ok_json({"goal_id": "upgrade_tools", "budget_s": 240, "why": "先升石镐"})

        planner = CampaignPlanner(
            strategy="llm",
            ledger=_LANDMARK_LEDGER,
            llm=LLMClient(key="k", fast_proxy="", poster=poster, clock=self.clock, log=None),
            require_iron=False,
            clock=self.clock,
            on_objective_telemetry=rows.append,
        )
        self.addCleanup(_wait_worker, planner)
        self.addCleanup(release.set)
        if start_empty:
            with patch.object(planner._strategy, "rule_objective", return_value=None):
                first = planner.select(state, [])
        else:
            first = planner.select(state, [])
        self.assertEqual(first.objective_trigger, "initial")
        self.assertEqual(first.objective_source, None if start_empty else "rule")
        self.assertTrue(entered.wait(timeout=3.0))
        return planner, state, rows, release

    def test_pending_objective_survives_ordinary_biome_without_redundant_review(self) -> None:
        planner, state, rows, release = self._start_pending_objective()
        initial = planner.current_objective
        memo_for(state).record_biome("plains", pos=state.pos, observed_at=self.clock())

        for _ in range(2):
            during = planner.select(state, [])
            self.assertIs(during.objective, initial)
            self.assertIsNone(during.objective_trigger)
        self.assertEqual([(r["trigger"], r["source"]) for r in rows], [("initial", "rule")])

        release.set()
        _wait_worker(planner)
        adopted = planner.select(state, [])
        self.assertEqual(adopted.objective_source, "llm")
        self.assertEqual(adopted.objective.goal_id, "upgrade_tools")
        self.assertIsNone(adopted.objective_trigger)
        self.assertEqual([(r["trigger"], r["source"]) for r in rows], [("initial", "rule"), ("initial", "llm")])
        self.assertTrue(rows[-1]["adopted"])
        self.assertIs(planner.select(state, []).objective, adopted.objective)
        self.assertFalse(planner.scheduler.has_pending())
        self.assertEqual([(r["trigger"], r["source"]) for r in rows], [("initial", "rule"), ("initial", "llm")])

    def test_ordinary_biome_does_not_restart_unchanged_rule_objective(self) -> None:
        state = _fresh_state()
        rows = []
        planner = CampaignPlanner(
            strategy="rule", ledger=(GOAL_MAP["prep_wood"],),
            clock=self.clock, on_objective_telemetry=rows.append,
        )
        initial = planner.select(state, []).objective
        memo = memo_for(state)
        memo.record_biome("plains", pos=state.pos, observed_at=self.clock())
        self.assertEqual(memo.landmark_version, 1)
        self.assertIs(planner.select(state, []).objective, initial)
        self.clock.advance(1.0)
        memo.record_biome("plains", pos=(state.pos[0] + 32, *state.pos[1:]), observed_at=self.clock())
        self.assertEqual(memo.landmark_version, 2)
        self.assertIs(planner.select(state, []).objective, initial)
        self.assertEqual([row["trigger"] for row in rows], ["initial"])
        self.assertFalse(planner.recent_objectives)

    def test_landmark_with_unpolled_result_reviews_new_goal_without_rule_overwrite(self) -> None:
        planner, state, rows, release = self._start_pending_objective(review_goal="follow_ender_eye")
        release.set()
        _wait_worker(planner)
        memo_for(state).record_landmark("stronghold", state.pos)

        adopted = planner.select(state, [])
        self.assertEqual(adopted.objective_source, "llm")
        reviewing = planner.select(state, [])
        self.assertIs(reviewing.objective, adopted.objective)
        self.assertIsNone(reviewing.objective_trigger)
        _wait_worker(planner)
        decision = planner.select(state, [])
        self.assertEqual((decision.objective.goal_id, decision.objective_source), ("follow_ender_eye", "llm"))
        self.assertEqual(
            [(row["source"], row["replaced_goal_id"]) for row in rows if row["trigger"] == "landmark_opportunity"],
            [("llm", "upgrade_tools")],
        )

    def test_same_goal_landmark_review_keeps_current_budget_and_history(self) -> None:
        planner, state, rows, release = self._start_pending_objective()
        memo_for(state).record_landmark("stronghold", state.pos)
        release.set()
        _wait_worker(planner)
        adopted = planner.select(state, []).objective
        history = tuple(planner.recent_objectives)
        planner.select(state, [])
        _wait_worker(planner)
        self.clock.advance(1.0)
        self.assertIs(planner.select(state, []).objective, adopted)
        self.assertEqual(tuple(planner.recent_objectives), history)
        self.assertEqual(
            [(row["source"], row["adopted"], row["replaced_goal_id"])
             for row in rows if row["trigger"] == "landmark_opportunity"],
            [("llm", False, None)],
        )

    def test_stale_completed_result_keeps_other_objective_running(self) -> None:
        planner, state, rows, release = self._start_pending_objective()
        stable = Objective("prep_wood", 90, "继续收木", "rule", self.clock())
        planner.current_objective = stable
        planner.record_skill_outcome("craft_gear", ok=True, completed_advs=("minecraft:story/upgrade_tools",))
        release.set()
        _wait_worker(planner)

        decision = planner.select(state, [])
        self.assertIs(decision.objective, stable)
        self.assertIsNone(decision.objective_trigger)
        self.assertFalse(planner.recent_objectives)
        self.assertFalse(rows[-1]["adopted"])
        self.assertIsNone(rows[-1]["replaced_goal_id"])

    def test_stale_completed_result_wakes_empty_objective_backoff(self) -> None:
        planner, state, rows, release = self._start_pending_objective(start_empty=True)
        planner.record_skill_outcome("craft_gear", ok=True, completed_advs=("minecraft:story/upgrade_tools",))
        release.set()
        _wait_worker(planner)

        decision = planner.select(state, [])
        self.assertEqual(decision.objective_trigger, "initial")
        self.assertNotEqual(decision.objective.goal_id, "upgrade_tools")
        self.assertFalse(any(row["source"] == "llm" and row["adopted"] for row in rows))

    def test_suspension_then_wake_does_not_revive_old_result(self) -> None:
        planner, state, rows, release = self._start_pending_objective()
        stable = Objective("prep_wood", 90, "继续收木", "rule", self.clock())
        planner.current_objective = stable
        self.assertTrue(planner.abandon_goal("upgrade_tools", state=state))
        self.assertIn("upgrade_tools", planner.rules._hub_suspensions)
        state.set_status({**state.st, "pos": [state.pos[0] + 40, *state.pos[1:]]})
        release.set()
        _wait_worker(planner)

        self.assertIs(planner.select(state, []).objective, stable)
        self.assertNotIn("upgrade_tools", planner.rules._hub_suspensions)
        self.assertFalse(rows[-1]["adopted"])
        self.assertIsNone(rows[-1]["replaced_goal_id"])

    def test_timeout_boundary_keeps_landmark_deferred_until_next_select(self) -> None:
        planner, state, rows, _ = self._start_pending_objective()
        memo_for(state).record_landmark("stronghold", state.pos)
        self.clock.advance(state.config.model_timeout_s + 1.0)

        self.assertIsNone(planner.select(state, []).objective_trigger)
        self.assertEqual(rows[-1]["source"], "llm_fallback_rule")
        self.assertIn("timeout", rows[-1]["errors"][0])
        decision = planner.select(state, [])
        self.assertEqual(decision.objective_trigger, "landmark_opportunity")
        self.assertEqual(decision.objective.goal_id, "follow_ender_eye")

    def test_state_changes_still_invalidate_pending_objective_with_landmark_deferred(self) -> None:
        for reason in ("respawn", "safe_mode"):
            with self.subTest(reason=reason):
                planner, state, rows, release = self._start_pending_objective()
                memo_for(state).record_landmark("stronghold", state.pos)
                planner.select(state, [])
                if reason == "respawn":
                    state._record_death(mono_ts=self.clock())
                else:
                    state.safe_mode_until = time.monotonic() + 60.0

                selected = planner.select(state, [])
                release.set()
                _wait_worker(planner)
                self.assertNotEqual(selected.objective_source, "llm")
                self.assertEqual(
                    [error for row in rows if row["source"] == "llm_fallback_rule" for error in row["errors"]],
                    [f"异步结果因状态突变作废: {reason}"],
                )
                if reason == "safe_mode":
                    self.assertIsNone(selected.objective_trigger)
                    state.safe_mode_until = 0.0
                    self.assertEqual(planner.select(state, []).objective_trigger, "landmark_opportunity")
                else:
                    self.assertEqual(selected.objective_trigger, reason)


class LandmarkRouteRecoveryTests(unittest.TestCase):
    kind = "bee_nest"
    first_hop = (27.5, 64, 0.5)
    offset_hop = (27.5, 64, -0.5)
    target = (48, 64, 0)

    def session(self, target, *, blocks=None):
        world = GridWorld(blocks=blocks)
        world.st.update(dimension="overworld", is_day=True)
        ex, state = world.session()
        clock = FakeClock()
        with patch("mcagent.skills.world_memo.WorldResourceMemo", return_value=WorldResourceMemo(clock=clock)):
            memo = memo_for(state)
        memo.record_landmark(self.kind, target)
        return world, ex, state, memo, clock

    def test_stalled_middle_leg_replans_to_observed_offset_waypoint(self):
        world, ex, state, memo, _ = self.session(
            self.target, blocks={(27, 63, 0): "stone", (27, 63, -1): "stone"},
        )
        move = world.move_to

        def stall_first(*args, **kwargs):
            if tuple(kwargs["pos"]) == self.first_hop:
                raise ApiError("stalled", "stalled_early")
            return move(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=stall_first):
            steps = drive(goto_known_landmark_or_biome(ex, state, self.kind), ex)
        self.assertEqual([tuple(step["pos"]) for step in steps],
                         [self.first_hop, self.offset_hop, (48.5, 64, 0.5)])
        self.assertFalse(memo.is_blocked(self.target, category="landmark"))

    def test_two_stalled_middle_legs_cool_anchor_and_region_for_120_seconds(self):
        world, ex, state, memo, clock = self.session(
            self.target, blocks={(27, 63, 0): "stone", (27, 63, -1): "stone"},
        )
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
            with self.assertRaises(LandmarkRouteBlocked) as blocked:
                drive(goto_known_landmark_or_biome(ex, state, self.kind), ex)
            self.assertEqual((blocked.exception.wake_on, blocked.exception.retry_after_s), ("cooldown", 120))
            self.assertEqual([tuple(call.kwargs["pos"]) for call in move.call_args_list],
                             [self.first_hop, self.offset_hop])

        # A second anchor in the same route scope cannot retrigger a new attempt yet.
        memo.record_landmark(self.kind, (18, 64, 0))
        clock.advance(119.99)
        self.assertTrue(memo.is_blocked(self.target, category="landmark"))
        with self.assertRaisesRegex(LandmarkRouteBlocked, "冷却") as regional:
            drive(goto_known_landmark_or_biome(ex, state, self.kind), ex)
        self.assertEqual(regional.exception.wake_on, "chunk_moved")
        self.assertEqual(ex.acts, ["move_to", "move_to"])
        clock.advance(0.01)
        self.assertFalse(memo.is_blocked(self.target, category="landmark"))
        drive(goto_known_landmark_or_biome(ex, state, self.kind), ex)
        self.assertEqual(state.pos, [18.5, 64.0, 0.5])

    def test_shallow_final_retries_once_at_range_two_then_tries_alternate_anchor(self):
        target, alternate = (16, 64, 0), (0, 64, 20)
        world, ex, state, memo, _ = self.session(target)
        memo.record_landmark(self.kind, alternate)
        move = world.move_to

        def stall_nearest(*args, **kwargs):
            if kwargs["pos"] == [16.5, 64.0, 0.5]:
                raise ApiError("stalled", "stalled_early")
            return move(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=stall_nearest) as action:
            drive(goto_known_landmark_or_biome(ex, state, self.kind, rng=1, try_alternate_anchors=True), ex)
        self.assertEqual([(call.kwargs["pos"], call.kwargs["rng"]) for call in action.call_args_list],
                         [([16.5, 64.0, 0.5], 1), ([16.5, 64.0, 0.5], 2), ([0.5, 64.0, 20.5], 1)])
        self.assertEqual(state.pos, [0.5, 64.0, 20.5])
        self.assertTrue(memo.is_blocked(target, category="landmark"))
        self.assertFalse(memo.is_blocked(alternate, category="landmark"))

    def test_surface_final_switches_to_a_verified_dry_neighbor(self):
        target = (16, 44, 0)
        world, ex, state, memo, _ = self.session(
            target, blocks={(16, 63, 0): "stone", (16, 63, -1): "stone"},
        )
        move = world.move_to

        def stall_above_target(*args, **kwargs):
            if kwargs["pos"] == [16.5, 64.0, 0.5]:
                raise ApiError("path_not_found")
            return move(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=stall_above_target) as action:
            drive(walk_to_landmark_anchor(ex, state, state.st, target, label=self.kind, rng=0, surface=True), ex)
        self.assertEqual([(call.kwargs["pos"], call.kwargs["rng"]) for call in action.call_args_list],
                         [([16.5, 64.0, 0.5], 0), ([16.5, 64.0, -0.5], 0)])
        self.assertEqual(state.pos, [16.5, 64.0, -0.5])
        self.assertFalse(memo.is_blocked(target, category="landmark"))

    def test_stalled_middle_leg_with_heavy_damage_does_not_retry_or_cool(self):
        world, ex, state, memo, _ = self.session(
            self.target, blocks={(27, 63, 0): "stone", (27, 63, -1): "stone"},
        )

        def stall_and_take_damage(*args, **kwargs):
            world.st["health"] -= 4
            raise ApiError("stalled", "stalled_early")

        with patch.object(world, "move_to", side_effect=stall_and_take_damage) as move:
            with self.assertRaisesRegex(Replan, "遇险或受伤"):
                drive(goto_known_landmark_or_biome(ex, state, self.kind), ex)
        move.assert_called_once()
        self.assertFalse(memo.is_blocked(self.target, category="landmark"))


class BuriedLandmarkCooldownTests(unittest.TestCase):
    kind = "trial_chambers"
    target = (2, 44, 0)
    route = ((-3, 67, 0), (-2, 66, 0), (-1, 65, 0), (0, 64, 0))

    def session(self, blocks=None, hits=(), *, pick=True):
        floors = {(x, y - 1, z): "stone" for x, y, z in self.route}
        world = GridWorld(blocks={**floors, **(blocks or {})},
                          items={"stone_pickaxe": 1} if pick else {})
        world.st.update(dimension="overworld", is_day=True)
        world.find_blocks = lambda **_: {"blocks": list(hits)}
        ex, state = world.session()
        clock = FakeClock()
        with patch("mcagent.skills.world_memo.WorldResourceMemo", return_value=WorldResourceMemo(clock=clock)):
            memo = memo_for(state)
        memo.record_landmark(self.kind, self.target)
        return ex, state, memo, clock

    def test_explicit_excavation_opt_out_preserves_unregistered_ground(self):
        cut = (3, 64, 0)
        ex, state, _, clock = self.session({(2, 63, 0): "stone", (3, 62, 0): "stone", cut: "stone"})
        with patch("time.monotonic", clock):
            with self.assertRaisesRegex(EnvBlocked, "尚未登记"):
                drive(goto_known_landmark_or_biome(ex, state, self.kind, allow_excavate=False), ex)
            with self.assertRaisesRegex(EnvBlocked, "冷却"):
                drive(goto_known_landmark_or_biome(ex, state, self.kind, allow_excavate=True), ex)
            self.assertEqual(ex.client.blocks[cut], "stone")
            self.assertEqual(ex.acts, [])
            clock.advance(90.0)
            # The first tread is safe, but the void below it rules out further descent.
            with self.assertRaisesRegex(EnvBlocked, "缺少承重"):
                drive(goto_known_landmark_or_biome(ex, state, self.kind), ex)
        self.assertNotIn(cut, ex.client.blocks)
        self.assertEqual(state.pos, [3.5, 63.0, 0.5])

    def test_failed_excavation_cools_anchor_for_planner_and_discovery(self):
        # The fresh scan reports a closer fingerprint of the same memoized landmark.
        ex, state, memo, clock = self.session(hits=({"name": "vault", "pos": (0, 44, 0)},))
        memo.record_landmark(self.kind, self.target, meta={"access_route": self.route})
        goal = GOAL_MAP["who_needs_rockets"]
        self.assertEqual(side_target_confirmed_reachable(goal, state, state.st, memo), "")
        err = blocked_access(self.kind, "阶梯列有流体、未知格或缺少承重")
        with patch.object(BuriedTravel, "excavate", side_effect=err):
            with self.assertRaisesRegex(EnvBlocked, "阶梯列有流体"):
                drive(DiscoverStructure(structure=self.kind), ex, state)

        self.assertTrue(memo.is_blocked(self.target, dimension="overworld", category="landmark"))
        self.assertFalse(memo.is_blocked(self.target, dimension="the_nether", category="landmark"))
        self.assertEqual(memo.landmark_accesses(self.kind), [])
        clock.advance(90.0)
        self.assertNotEqual(side_target_confirmed_reachable(goal, state, state.st, memo), "")
        with self.assertRaises(LandmarkRouteBlocked):
            drive(DiscoverStructure(structure=self.kind), ex, state)
        clock.advance(89.9)
        self.assertTrue(memo.is_blocked(self.target, dimension="overworld", category="landmark"))
        clock.advance(0.2)
        self.assertFalse(memo.is_blocked(self.target, dimension="overworld", category="landmark"))
        self.assertEqual(side_target_confirmed_reachable(goal, state, state.st, memo), "")

    def test_unsafe_column_keeps_walked_prefix_for_return_only(self):
        for blocks in ({(0, 63, 1): "water", (0, 62, 1): "stone"}, {}):
            with self.subTest(blocks=blocks):
                ex, state, memo, _ = self.session(blocks)
                travel = BuriedTravel(ex, state, self.kind, state.st)
                with self.assertRaisesRegex(EnvBlocked, "阶梯列有流体、未知格或缺少承重"):
                    drive(travel.excavate(list(self.route), self.target), ex)
                self.assertEqual(ex.acts, [])
                self.assertEqual(memo.landmark_accesses(self.kind), [])
                self.assertTrue(has_return_mine_trail(state, state.pos))

    def test_missing_pick_does_not_cool_or_discard_resumable_route(self):
        for pick in (False, True):
            with self.subTest(pick_at_start=pick):
                ex, state, memo, _ = self.session({(0, 62, 1): "stone"}, pick=pick)
                memo.record_landmark(self.kind, self.target, meta={"access_route": self.route})
                with patch("mcagent.skills.buried_landmark.mine_step",
                           side_effect=MiningToolUnavailable("探矿开凿前手持的镐已耗尽")):
                    with self.assertRaisesRegex(EnvBlocked, "镐"):
                        drive(DiscoverStructure(structure=self.kind), ex, state)
                self.assertFalse(memo.is_blocked(self.target, dimension="overworld", category="landmark"))
                self.assertEqual(memo.landmark_accesses(self.kind), [(self.target, self.route, False)])
