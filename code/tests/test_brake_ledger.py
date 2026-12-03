"""Offline regression: the loop records failures and planning reacts locally."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, GoalSpec, LoopConfig, MainLoop, SoakObserver
from mcagent.loop import brake_ledger
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.loop.starter_skills import ScoutIsland, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import Skill
from mcagent.skills import base as skill_base
from mcagent.skills.base import rec
from mcagent.skills.testing import drive
from test_cooldown_state_machine import _FakeClock, _patch_clock, _StubClient, _StubExecutor
from tests.test_loop_soak import RichGridWorld


class _Work(Skill):
    name = "brake_work"
    goal = "brake:work"
    cooldown_s = 0

    def run(self, ex, state):
        yield rec("work")
        ex.client.clock.advance(2)
        if ex.client.preemptions:
            ex.client.preemptions -= 1
            ex._preempt_epoch = getattr(ex, "_preempt_epoch", 0) + 1
        raise Replan(f"站位受阻 (12, 64, -3.5)，共 {int(state.status_at)} 次")


class _Fix(Skill):
    name = "brake_fix"
    goal = "brake:fix"


class _Client(_StubClient):
    def status(self):
        return {**super().status(), "on_ground": True}


class _Scout(ScoutIsland):
    def run(self, ex, state):
        ex.client.pos[0] += ex.client.relocate_distance
        yield rec("move_to")


class BrakeLedgerTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock()
        self.state = State()
        self.move(0)
        self.inventory()
        self.goal = GoalSpec("brake_goal", "brake", "T1", 5, _Work.name,
                             done_items=("iron_ingot>=1",), stage="graduated")
        self.registry = {cls.name: cls for cls in (_Work, _Fix, _Scout)}
        self.rules = RulePlanner(self.registry, (self.goal,), target_goal=self.goal.id, clock=self.clock)

    def move(self, x, z=0, **overrides):
        self.state.set_status(dict({"pos": [x, 64, z], "dimension": "overworld", "username": "first",
                                    "alive": True, "ready": True, "on_ground": True, "is_day": True}, **overrides))

    def inventory(self, **counts):
        self.state.set_inventory({"items": [{"name": k, "count": v} for k, v in counts.items()]})

    def record(self, name=_Work.name, message="站位受阻 (12, 64, -3.5)，共 2 次", *, code="stalled",
               outcome="replan", error=None, safety_return=False):
        return brake_ledger.record_failure(self.state, name, outcome, code, message, error,
                                           now=self.clock(), safety_return=safety_return)

    def banned(self, name=_Work.name):
        return brake_ledger.area_banned(name, self.state, now=self.clock())

    def test_second_failure_resolves_and_dispatches_one_remedy(self):
        error = EnvBlocked("站位受阻", missing_predicate="table", wake_on="cell_or_inventory_changed",
                           searched_volume="近场")
        with patch.object(brake_ledger, "remedy_for", return_value=(_Fix.name, {})) as remedy:
            self.assertIsNone(self.record())
            self.clock.advance(899)
            self.move(3, 4)
            self.record(message="站位受阻 [-20, 70, 81]，共 4 次", error=error, outcome="env_blocked")
            remedy.assert_called_once_with(_Work.name, "站位受阻 ，共 次", error)
        self.assertIsInstance(self.rules.choose(self.state).skill, _Fix)
        self.assertIsInstance(self.rules.choose(self.state).skill, _Work)

    def test_third_failure_bans_from_first_site_not_last_and_expires(self):
        self.record()
        self.move(6)
        self.record()
        self.move(12)
        self.record()
        self.assertTrue(self.banned())
        self.assertIsNone(self.rules._try_make(_Work.name, {}, self.state, ignore_cooldown=True))
        self.assertNotIsInstance(self.rules.choose(self.state).skill, _Work)
        self.move(13)
        self.assertFalse(self.banned())
        self.move(0)
        self.clock.advance(599)
        self.assertTrue(self.banned())
        self.clock.advance(1)
        self.assertFalse(self.banned())
        self.assertIsInstance(self.rules._try_make(_Work.name, {}, self.state), _Work)

    def test_ban_extensions_cap_even_when_a_trial_finishes_during_the_ban(self):
        for _ in range(3):
            self.record()
        self.clock.advance(1)
        self.assertEqual(self.record().until, self.clock() + 1200)
        self.assertEqual(self.record().until, self.clock() + 1800)
        self.assertEqual(self.record().until, self.clock() + 1800)

    def test_rolling_window_reason_error_code_skill_and_distance_are_independent(self):
        self.record()
        self.clock.advance(901)
        self.record()
        self.record(message="缺炉位")
        self.record(code="path_not_found")
        self.record(name=_Fix.name)
        self.move(12, 1)
        self.record()
        self.assertFalse(self.banned())
        self.move(0)
        self.record()
        self.assertFalse(self.banned())
        self.record()
        self.assertTrue(self.banned())

    def test_scope_changes_do_not_inherit_bans_or_pending_responses(self):
        for change in ({"username": "second"}, {"dimension": "the_nether"}, {"alive": False}):
            with self.subTest(change=change):
                self.state = State()
                self.move(0)
                for _ in range(3):
                    self.record()
                self.assertTrue(self.banned())
                self.move(0, **change)
                self.assertFalse(self.banned())
                self.assertIsNone(self.record())

    def test_lifesaving_exemptions_and_canopy_retry(self):
        for name in ("emergency_escape", "night_shelter", "eat_food", "return_to_surface", "descend_canopy"):
            with self.subTest(name=name):
                for _ in range(2):
                    self.record(name, safety_return=True)
                self.assertFalse(self.banned(name))
                self.record(name, safety_return=True)
                self.assertEqual(self.banned(name), name == "descend_canopy")
        self.record("return_to_surface")
        self.assertTrue(self.banned("return_to_surface"))
        self.assertFalse(brake_ledger.area_banned("return_to_surface", self.state, now=self.clock(), safety_return=True))

    def test_outcomes_that_do_not_count(self):
        for outcome in ("completed", "safety_preempted", "session_interrupted"):
            for _ in range(3):
                self.record(outcome=outcome)
        self.record()
        self.record()
        self.assertFalse(self.banned())
        self.record()
        self.assertTrue(self.banned())

    def test_combined_wake_uses_horizontal_distance_or_relevant_counts(self):
        for predicate in ("mine_exit_route", "station_ready:crafting_table"):
            for change in ("distance", "inventory"):
                with self.subTest(predicate=predicate, change=change):
                    self.move(15.5)
                    self.inventory(crafting_table=1, stone_pickaxe=1)
                    error = EnvBlocked("工作点受阻", missing_predicate=predicate,
                                       wake_on="cell_or_inventory_changed", searched_volume="近场")
                    self.rules.record_environment_block(_Work(), error, self.state)
                    self.move(16.5)
                    self.inventory(crafting_table=1, stone_pickaxe=1, feather=1)
                    self.rules.refresh_environment_blocks(self.state)
                    self.assertIs(self.rules.environment_block(_Work.goal), error)
                    if change == "inventory":
                        self.inventory(feather=1)
                    else:
                        self.move(23.5)
                    self.rules.refresh_environment_blocks(self.state)
                    self.assertIsNone(self.rules.environment_block(_Work.goal))

    def test_engine_bans_and_prioritizes_relocation_and_audits_actual_distance(self):
        for distance, preemptions in ((23, 0), (24, 0), (24, 2)):
            with self.subTest(distance=distance, preemptions=preemptions):
                client = _Client()
                client.relocate_distance = distance
                client.preemptions = preemptions
                client.clock = self.clock
                self.state = State()
                planner = CampaignPlanner(strategy="legacy", target_goal=self.goal.id, ledger=(self.goal,),
                                          registry=self.registry, clock=self.clock)
                with (tempfile.TemporaryDirectory() as path, _patch_clock(self.clock),
                      patch.dict(skill_base._COOLDOWN, clear=True)):
                    observer = SoakObserver(path)
                    loop = MainLoop(client, self.state, _StubExecutor(client), planner, observer=observer,
                                    config=LoopConfig(max_steps=5 + preemptions, enable_monitor=False,
                                                      enable_roadside_scan=False),
                                    clock=self.clock, sleep=self.clock.sleep, log=lambda *_: None)
                    loop.run()
                    rows = [json.loads(line) for line in Path(observer.timeline_path).read_text(encoding="utf-8").splitlines()]
                attempts = preemptions + 3
                self.assertEqual([r["skill"] for r in rows if r["event"] == "skill_start"][:attempts + 1],
                                 [_Work.name] * attempts + [_Scout.name])
                self.assertEqual([(r["action"], r["n"]) for r in rows if r["event"] == "brake_response"][:2],
                                 [("area_ban", 3), ("relocate", 3)])
                scout_ends = [r for r in rows if r["event"] == "skill_end" and r["skill"] == _Scout.name]
                self.assertEqual(scout_ends[0]["outcome"], "completed" if distance == 24 else "postcondition_failed")

    def test_scout_prefers_a_verified_far_landing_to_a_near_chunk_exit(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        blocks = {(x, 63, z): "grass_block" for x in range(-21, 36) for z in range(5, 8)}
        blocks.update({(-20, 63, 6): "grass_block", (-20, 65, 6): "oak_log", (33, 63, 6): "grass_block"})
        world = RichGridWorld(pos=(6.5, 64, 6.5), blocks=blocks)
        ex, state = world.session()
        planner = RulePlanner({ScoutIsland.name: ScoutIsland}, ledger=(), clock=self.clock)
        for _ in range(3):
            brake_ledger.record_failure(state, _Work.name, "replan", "stalled", "站位受阻", None,
                                       now=self.clock(), main_path=True)
        decision = planner.choose(state)
        self.assertIsInstance(decision.skill, ScoutIsland)
        drive(decision.skill, ex, state)
        self.assertGreaterEqual(state.pos[0] - 6.5, 24)

    def test_urgent_safety_keeps_precedence_over_queued_remedy(self):
        urgent = PlanDecision(None, "idle", "safety", safety_escape=True)
        with patch.object(brake_ledger, "remedy_for", return_value=(_Fix.name, {})):
            self.record()
            self.record()
        with patch.object(self.rules, "choose_urgent_survival_or_safe_mode", return_value=urgent):
            self.assertIs(self.rules.choose(self.state), urgent)
        self.assertIsInstance(self.rules.choose(self.state).skill, _Fix)
