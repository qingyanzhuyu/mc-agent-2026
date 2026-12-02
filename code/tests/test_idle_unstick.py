import unittest

from mcagent.client import ApiError
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.starter_skills import GatherWood, ScoutIsland, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


def blocked_scout(wake="pit_exit_or_inventory_changed"):
    return EnvBlocked("附近无出口", missing_predicate="safe_scout_route", searched_volume="近场", wake_on=wake)


def blocked_wood(wake="cell_or_inventory_changed"):
    return EnvBlocked("无法接近原木", missing_predicate="reachable_log_route", searched_volume="近场", wake_on=wake)


class PitWorld(RichGridWorld):
    def __init__(self, *, wall="red_terracotta", extra=None):
        blocks = {(0, 101, 0): "terracotta"}
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            blocks.update({(dx, y, dz): wall for y in range(101, 104)})
        blocks.update(extra or {})
        super().__init__(pos=(0.5, 102, 0.5), blocks=blocks)

    def get_block(self, pos):
        block = super().get_block(pos)
        name = block["name"]
        if name.endswith("terracotta"):
            return {**block, "diggable": True, "hardness": 1.25, "harvest_tool_ok": False}
        if name == "dirt":
            return {**block, "diggable": True, "hardness": 0.5, "harvest_tool_ok": True}
        return block

    def dig(self, pos, collect=True, *, stop_on=None):
        if self.blocks[tuple(pos)].endswith("terracotta"):
            self.assert_collect_requested = collect
            # Terracotta breaks by hand, but the game only drops it with a pickaxe.
            super().dig(pos, collect=False, stop_on=stop_on)
            return {"dug": "red_terracotta", "gained": {}}
        return super().dig(pos, collect=collect, stop_on=stop_on)


class IdleUnstickTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        self.addCleanup(reset_world_memo)
        self.addCleanup(_COOLDOWN.clear)
        self.t = 0.0
        self.registry = {cls.name: cls for cls in (GatherWood, ScoutIsland)}

    def test_campaign_thaws_only_oldest_and_limits_same_foot_to_three_per_five_minutes(self):
        _, state = RichGridWorld().session()
        planner = CampaignPlanner(registry=self.registry, ledger=(), clock=lambda: self.t)
        rules = planner.rules
        scout, wood = ScoutIsland(), GatherWood(count=3)
        rules.record_environment_block(wood, blocked_wood(), state)
        self.t = 1
        rules.record_environment_block(scout, blocked_scout(), state)
        self.assertIsNone(planner.select(state, []).skill)
        self.t = 45.99
        self.assertIsNone(planner.select(state, []).skill)
        self.t = 46
        for attempt in range(3):
            decision = planner.select(state, [])
            self.assertEqual(decision.skill.name, scout.name)
            self.assertTrue(decision.environment_recovery)
            released, retained = (wood, scout) if attempt % 2 == 0 else (scout, wood)
            self.assertIn(released.goal, decision.reason)
            self.assertIsNone(rules.environment_block(released.goal))
            self.assertIsNotNone(rules.environment_block(retained.goal))
            rules.record_environment_block(released, blocked_scout() if released is scout else blocked_wood(), state)
            self.t += 1
            self.assertIsNone(planner.select(state, []).skill)
            self.t += 45
        self.assertIsNone(planner.select(state, []).skill)
        self.t = 345.99
        self.assertIsNone(planner.select(state, []).skill)
        self.t = 346
        self.assertEqual(planner.select(state, []).skill.name, scout.name)

    def test_ranked_environment_fallback_also_checks_for_idle_deadlock(self):
        _, state = RichGridWorld().session()
        scout, wood = ScoutIsland(), GatherWood()
        goal = GoalSpec("scout_test", "探图", "T1", 5, "scout_island", done_items=("stick>=1",), stage="graduated")
        wood_goal = GoalSpec("wood_test", "木头", "T1", 5, "gather_wood", done_items=("oak_log>=3",), stage="graduated")
        # Keep a ranked, unblocked objective that can't be dispatched yet.
        other = GoalSpec("other", "调查", "T1", 5, "survey_island", done_items=("dirt>=1",), stage="graduated")
        planner = RulePlanner(self.registry, ledger=(goal, wood_goal, other), clock=lambda: self.t)
        planner.record_environment_block(scout, blocked_scout(), state)
        planner.record_environment_block(wood, blocked_wood(), state)
        self.assertIsNone(planner.choose(state).skill)
        self.t = 45
        self.assertEqual(planner.choose(state).skill.name, scout.name)

    def test_non_movement_wake_prevents_forced_release(self):
        _, state = RichGridWorld().session()
        planner = RulePlanner(self.registry, ledger=(), clock=lambda: self.t)
        scout, wood = ScoutIsland(), GatherWood(count=3)
        planner.record_environment_block(scout, blocked_scout(), state)
        planner.record_environment_block(wood, blocked_wood("night"), state)
        self.assertIsNone(planner.choose(state).skill)
        self.t = 120
        self.assertIsNone(planner.choose(state).skill)
        self.assertIsNotNone(planner.environment_block(scout.goal))
        self.assertIsNotNone(planner.environment_block(wood.goal))

    def test_failed_recovery_walk_tries_another_observed_direction_next_dispatch(self):
        class StalledWorld(RichGridWorld):
            def move_to(self, *args, **kwargs):
                self.calls.append(("move_to", {"pos": kwargs["pos"]}))
                raise ApiError("path_not_found", "test blocked direction")

        world = StalledWorld(blocks={(x, 63, 0): "dirt" for x in (-1, 0, 1)})
        ex, state = world.session()
        planner = RulePlanner(self.registry, ledger=(), clock=lambda: self.t)
        planner.record_environment_block(ScoutIsland(), blocked_scout(), state)
        planner.record_environment_block(GatherWood(), blocked_wood(), state)
        self.assertIsNone(planner.choose(state).skill)
        for attempt in range(2):
            self.t += 45
            scout = planner.choose(state).skill
            self.assertEqual(scout.name, ScoutIsland.name)
            with self.assertRaises(Replan) as failure:
                drive(scout, ex, state)
            if isinstance(failure.exception, EnvBlocked):
                planner.record_environment_block(scout, failure.exception, state)
            if attempt == 0:
                self.assertIsNone(planner.choose(state).skill)
        self.assertEqual({tuple(args["pos"]) for op, args in world.calls if op == "move_to"},
                         {(-0.5, 64.0, 0.5), (1.5, 64.0, 0.5)})

    def test_terracotta_stair_is_carved_before_suspending_and_keeps_support(self):
        world = PitWorld(extra={(2, 102, 0): "terracotta", (2, 103, 0): "terracotta", (2, 104, 0): "dirt"})
        ex, state = world.session()
        steps = drive(ScoutIsland(), ex, state)
        self.assertEqual([s["op"] for s in steps], ["dig", "move_to", "dig", "move_to"])
        self.assertEqual(state.pos, [2.5, 104.0, 0.5])
        self.assertTrue(world.assert_collect_requested)
        self.assertEqual(state.count("red_terracotta"), 0)
        self.assertEqual(world.blocks[1, 102, 0], "red_terracotta")
        self.assertEqual(world.blocks[2, 103, 0], "terracotta")
        self.assertEqual(state.count("dirt"), 1)

    def test_excavation_skips_lava_and_spawn_support_and_does_not_walk_into_void(self):
        world = PitWorld(extra={(2, 103, 0): "lava", (-1, 101, 0): "air", (-1, 102, 0): "air",
                                (-1, 103, 0): "air", (0, 103, -1): "bedrock"})
        ex, state = world.session()
        memo_for(state).set_spawn((0, 104, 1))
        with self.assertRaises(EnvBlocked):
            drive(ScoutIsland(), ex, state)
        self.assertNotIn("dig", ex.acts)
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.pos, [0.5, 102.0, 0.5])
