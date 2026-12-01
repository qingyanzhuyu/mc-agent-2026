"""Regional suspension wake, re-entry and expiry through the planner."""
import unittest

from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import resolve_objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import Skill


class _AcquireIron(Skill):
    name = "find_iron"
    goal = "acq:iron_ingot"


class EnvironmentBlockHysteresisTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        goal = GoalSpec("iron", "铁", "T1", 5, _AcquireIron.name,
                        done_items=("iron_ingot>=1",), stage="graduated")
        self.planner = RulePlanner({_AcquireIron.name: _AcquireIron}, (goal,),
                                   target_goal="iron", clock=lambda: self.now)
        self.state = State()
        self.move(15.5)
        self.inventory()

    def move(self, x, z=0.0, *, y=64.0, dimension="overworld"):
        self.state.set_status({"pos": [x, y, z], "dimension": dimension, "is_day": True})

    def inventory(self, **items):
        self.state.set_inventory({"items": [{"name": name, "count": count} for name, count in items.items()]})

    def block(self, wake_on="chunk_moved"):
        error = EnvBlocked("暂无可采铁矿", missing_predicate="exposed_iron", searched_volume="附近", wake_on=wake_on)
        self.planner.record_environment_block(_AcquireIron(), error, self.state)
        return error

    def assert_block(self, error):
        self.assertEqual(self.planner.blocked_targets(self.state, "iron"), {} if error is None else {"iron": error})

    def test_boundary_crossing_needs_24_horizontal_blocks_from_failure(self):
        error = self.block()
        self.move(18.5, y=90)  # 3m across the boundary; height does not count.
        self.assert_block(error)
        self.move(30.5, 15.0)  # Manhattan 30m, Euclidean <24m.
        self.assert_block(error)
        self.move(39.0)
        self.assert_block(error)
        self.move(39.5)
        self.assert_block(None)
        self.assertIsInstance(self.planner.choose(self.state).skill, _AcquireIron)

    def test_wake_measures_against_nearest_unexpired_site(self):
        self.move(1)
        self.block()
        self.move(64)
        self.assert_block(None)
        second = self.block()
        self.move(18)  # Far from the latest failure, but only 17m from the first.
        self.assert_block(second)
        self.move(32)
        self.assert_block(None)

    def test_return_reactivates_original_failure_without_extending_ttl(self):
        first = self.block()
        self.move(64)
        self.assert_block(None)
        self.now += 5.0
        second = self.block()
        self.move(96)
        self.assert_block(None)
        self.now += 114.0
        self.move(1)  # In the first failed chunk, far from the latest failure.
        self.assert_block(first)
        self.assertIsNone(self.planner.choose(self.state).skill)
        self.move(-1)  # Still near the reactivated point after crossing back out.
        self.assert_block(first)
        self.move(1)
        self.assert_block(first)
        self.now += 1.0
        self.assert_block(None)
        self.move(64)
        self.assert_block(second)

    def test_history_keeps_only_16_most_recent_chunks(self):
        for i in range(17):
            self.move(i * 32)
            self.assert_block(None)
            error = self.block()
            if i == 1:
                oldest_retained = error
            self.now += 1.0
        self.move(17 * 32)
        self.assert_block(None)
        self.move(0)
        self.assert_block(None)
        self.move(32)
        self.assert_block(oldest_retained)

    def test_same_coordinates_in_another_dimension_do_not_match(self):
        error = self.block()
        self.move(15.5, dimension="the_nether")
        self.assert_block(None)
        self.move(15.5)
        self.assert_block(error)

    def test_only_relevant_inventory_gain_bypasses_hysteresis(self):
        self.inventory(raw_iron=1, dirt=2)
        error = self.block("cell_or_inventory_changed")
        self.move(18.5)
        self.assert_block(error)
        self.inventory(raw_iron=1, dirt=3)
        self.assert_block(error)
        self.inventory(dirt=3)
        self.assert_block(error)
        self.inventory(raw_iron=2, dirt=3)
        self.state.invalidate_inventory()
        self.assert_block(error)
        self.inventory(raw_iron=2, dirt=3)
        self.assert_block(None)
        self.move(15.5)
        self.assert_block(None)

    def test_inventory_gain_releases_reactivated_block_near_chunk_boundary(self):
        error = self.block("cell_or_inventory_changed")
        self.move(64)
        self.assert_block(None)
        self.move(15.5)
        self.assert_block(error)
        self.move(18.5)
        self.assert_block(error)
        self.inventory(raw_iron=1)
        self.assert_block(None)

    def test_objective_probe_rejects_reentry_without_mutating_rule_planner(self):
        self.block()
        self.move(64)
        self.assert_block(None)
        self.move(15.5)
        obj, errors = resolve_objective(
            {"goal_id": "iron"}, self.state, ledger=self.planner.ledger,
            registry=self.planner.registry, environment_blocks=self.planner._environment_blocks,
        )
        self.assertIsNone(obj)
        self.assertIn("当前被环境挂起", errors[0])
        self.move(18.5)  # The probe must not latch re-entry in the live planner.
        self.assert_block(None)
