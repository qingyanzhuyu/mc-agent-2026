import tempfile
import unittest
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from mcagent.loop.goal_environment import record_goal_env_failure
from mcagent.loop.goals import GoalSpec, rank_actionable_goals
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates, resolve_objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills.base import Skill
from mcagent.skills.t4_quick_exploits import CrafterChain
from mcagent.skills.world_memo import memo_for


class NestWork(Skill):
    name, goal, verified = "test_nest_work", "test:nest", "live"


class OtherWork(Skill):
    name, goal, verified = "test_other_work", "test:other", "live"


NEST = GoalSpec("nest_test", "蜂巢", "T1", 30, NestWork.name, stage="graduated")
OTHER = GoalSpec("other_test", "备选", "T1", 5, OtherWork.name, stage="graduated")
REGISTRY = {cls.name: cls for cls in (NestWork, OtherWork, CrafterChain)}


class GoalEnvBackoffTest(unittest.TestCase):
    def setUp(self):
        self.now = 10_000.0
        clock = patch("mcagent.skills.world_memo.time.time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.state = self.make_state()
        self.rules = self.make_rules(NEST, OTHER, target=NEST.id)

    @staticmethod
    def make_state(**status):
        state = State()
        state.set_status({"username": "bot", "server": "world-a", "dimension": "overworld",
                          "pos": [0.5, 64, 0.5], "ready": True, "alive": True, "on_ground": True,
                          "health": 20, "food": 20, "is_day": True, **status})
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1}]})
        return state

    def make_rules(self, *goals, target=None):
        return RulePlanner(REGISTRY, ledger=goals, target_goal=target, clock=lambda: self.now)

    def ranked_ids(self, state=None):
        return [step.root_goal.id for step in rank_actionable_goals(
            self.state if state is None else state, (NEST, OTHER),
        )]

    def miss(self, predicate="visible_block:bee_nest"):
        skill, reason = self.rules.expand_objective_skill(self.state)
        self.assertIsInstance(skill, NestWork, reason)
        self.rules.record_environment_block(skill, EnvBlocked(
            "扫描未发现蜂巢", missing_predicate=predicate, searched_volume="半径 32 格", wake_on="chunk_moved",
        ), self.state)
        x, y, z = self.state.pos
        self.state.set_status({**self.state.st, "pos": [x + 64, y, z]})
        self.rules.refresh_environment_blocks(self.state)

    def test_two_misses_cool_then_allow_one_tail_retry(self):
        self.miss()
        self.assertEqual(self.ranked_ids(), [NEST.id, OTHER.id])
        self.miss()
        self.assertEqual(self.ranked_ids(), [OTHER.id])
        self.now += 1799
        self.assertIsNone(self.rules.expand_objective_skill(self.state)[0])
        self.now += 1
        self.assertEqual(self.ranked_ids(), [OTHER.id, NEST.id])
        self.assertEqual([x.root_goal.id for x in self.make_rules(NEST, OTHER)._rank(self.state)],
                         [OTHER.id, NEST.id])
        candidates, _ = collect_objective_candidates(self.state, ledger=(NEST, OTHER), registry=REGISTRY)
        self.assertEqual([x.goal_id for x in candidates], [OTHER.id, NEST.id])
        self.miss()
        self.now += 3600
        self.assertEqual(self.ranked_ids(), [OTHER.id])
        chosen, _ = resolve_objective({"goal_id": NEST.id, "why": "test"}, self.state,
                                      ledger=(NEST, OTHER), registry=REGISTRY)
        self.assertIsNone(chosen)

    def test_checkpoint_only_new_matching_evidence_reopens_same_world(self):
        memo = memo_for(self.state)
        memo.record_landmark("bee_nest", (20, 64, 0))
        self.miss()
        self.miss()
        self.now += 1800
        self.miss()
        resumed = self.make_state()
        restored = memo_for(resumed)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "world.json"
            memo.save_checkpoint(path)
            self.assertTrue(restored.load_checkpoint(path))
        self.assertEqual(self.ranked_ids(resumed), [OTHER.id])
        resumed.set_status({**resumed.st, "username": "other_bot"})
        self.assertEqual(self.ranked_ids(resumed), [NEST.id, OTHER.id])
        resumed.set_status({**resumed.st, "username": "bot"})
        restored.record_landmark("village", (128, 64, 0))
        restored.record_landmark("bee_nest", (20, 64, 0))
        restored.record_landmark("bee_nest", (20, 64, 0), dimension="the_nether")
        self.assertEqual(self.ranked_ids(resumed), [OTHER.id])
        restored.record_seen("test_nests", "beehive", (150, 64, 0))
        self.assertEqual(self.ranked_ids(resumed), [NEST.id, OTHER.id])

    def test_new_matching_landmark_clears_an_active_hold(self):
        self.miss("structure:bee_nest")
        self.miss("structure:bee_nest")
        self.assertEqual(self.ranked_ids(), [OTHER.id])
        memo_for(self.state).record_landmark("bee_nest", (200, 64, 0))
        self.assertEqual(self.ranked_ids(), [NEST.id, OTHER.id])
        self.miss()
        self.assertEqual(self.ranked_ids(), [NEST.id, OTHER.id])

    def test_path_failures_do_not_count_as_missing_environment(self):
        for _ in range(2):
            skill, reason = self.rules.expand_objective_skill(self.state)
            self.assertIsInstance(skill, NestWork, reason)
            self.rules.record_skill_outcome(skill.name, ok=False, elapsed_s=5)
        self.miss("reachable_landmark:bee_nest")
        self.miss("reachable_landmark:bee_nest")
        self.assertEqual(self.ranked_ids(), [NEST.id, OTHER.id])

    def test_only_the_already_deferred_goal_can_use_up_its_retry_on_a_path_failure(self):
        self.miss()
        self.miss()
        self.now += 1800
        skill, reason = self.rules.expand_objective_skill(self.state)
        self.assertIsInstance(skill, NestWork, reason)
        self.rules.record_skill_outcome(skill.name, ok=False, elapsed_s=5)
        self.assertEqual(self.ranked_ids(), [OTHER.id])
        memo_for(self.state).record_landmark("bee_nest", (200, 64, 0))
        self.assertEqual(self.ranked_ids(), [NEST.id, OTHER.id])

    def test_crafter_preflight_counts_real_attempts_not_menu_probes(self):
        crafter = GoalSpec("crafters_crafting_crafters", "合成器链", "T1", 30, CrafterChain.name, stage="graduated")
        rules = self.make_rules(crafter, target=crafter.id)
        for _ in range(3):
            self.assertIsNone(rules.expand_objective_skill(self.state)[0])
            collect_objective_candidates(self.state, ledger=(crafter,), registry=REGISTRY, focus_goals=(crafter.id,))
        self.assertFalse(rules.blocked_targets(self.state, crafter.id))
        self.assertIsNone(rules.choose_for_objective(self.state).skill)
        self.assertFalse(rules.blocked_targets(self.state, crafter.id))
        chosen, _ = resolve_objective({"goal_id": crafter.id, "why": "test"}, self.state,
                                      ledger=(crafter,), registry=REGISTRY, record_env_miss=True)
        self.assertIsNone(chosen)
        self.assertIn(crafter.id, rules.blocked_targets(self.state, crafter.id))
        self.state.set_inventory({"items": [{"name": item, "count": count} for item, count in (
            ("crafter", 1), ("hopper", 1), ("iron_ingot", 8), ("crafting_table", 1),
            ("redstone", 2), ("dropper", 1), ("lever", 1),
        )]})
        skill, reason = rules.expand_objective_skill(self.state)
        self.assertIsInstance(skill, CrafterChain, reason)

    def test_crafter_hold_does_not_stall_status_refresh_or_other_objectives(self):
        crafter = GoalSpec("crafters_crafting_crafters", "合成器链", "T1", 30, CrafterChain.name, stage="graduated")
        state = self.state
        blocked = CrafterChain.blocked
        miss = CrafterChain.missing_environment(state, blocked(state))
        for _ in range(2):
            record_goal_env_failure(crafter.id, state, miss)

        checking_parts, published = Event(), Event()
        next_status = {**state.st, "pos": [1.5, 64, 0.5]}

        def publish_status():
            checking_parts.wait()
            state.set_status(next_status)
            published.set()

        def check_parts(current):
            checking_parts.set()
            self.assertTrue(published.wait(5), "材料复核阻止了状态线程发布观测")
            return blocked(current)

        monitor = Thread(target=publish_status, daemon=True)
        monitor.start()
        try:
            with patch.object(CrafterChain, "blocked", side_effect=check_parts):
                eligible, suspended = collect_objective_candidates(
                    state, ledger=(crafter, OTHER), registry=REGISTRY, focus_goals=(crafter.id, OTHER.id),
                )
        finally:
            checking_parts.set()
            monitor.join(timeout=5)
        self.assertEqual(state.pos, next_status["pos"])
        self.assertEqual([goal.goal_id for goal in eligible], [OTHER.id])
        self.assertIn((crafter.id, "goal_env_backoff"), [(goal.goal_id, goal.missing_predicate) for goal in suspended])
