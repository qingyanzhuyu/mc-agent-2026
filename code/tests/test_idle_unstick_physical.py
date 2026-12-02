import math
import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import GatherWood, ScoutIsland, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.survey import SurveyIsland, _pick_sector_waypoint
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_idle_unstick import PitWorld, blocked_scout, blocked_wood
from tests.test_loop_soak import RichGridWorld


class SlopeWorld(RichGridWorld):
    def __init__(self, *, jump_lands=True):
        blocks = {(0, 63, 0): "dirt", (0, 66, 0): "birch_leaves", (1, 65, 0): "birch_leaves"}
        blocks.update({(x, 64, 0): "stone" for x in range(1, 8)})
        blocks.update({(0, 63, -1): "dirt", (0, 64, -2): "stone"})
        # A natural backstop bounds a short jump onto the pad to the north.
        blocks.update({(0, y, -2): "stone" for y in range(65, 68)})
        super().__init__(blocks=blocks, items={"dirt": 5})
        self.jump_lands = jump_lands

    def get_block(self, pos):
        block = super().get_block(pos)
        if block["name"] == "birch_leaves":
            return {**block, "diggable": True, "hardness": 0.2, "harvest_tool_ok": True}
        return block

    def control(self, **keys):
        self.calls.append(("control", keys))
        if keys.get("forward") and keys.get("jump"):
            if math.isclose(keys["yaw"], -math.pi / 2) and self.jump_lands:
                self.st["pos"] = [1.5, 65.0, 0.5]
            elif math.isclose(keys["yaw"], 0.0) and self.blocks.get((0, 64, -1)) == "dirt":
                self.st["pos"] = [0.5, 65.0, -0.5]
        # The receipt can say ok without any displacement.
        return {"pos": self.st["pos"]}


class IdleUnstickPhysicalTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()
        self.addCleanup(reset_world_memo)
        self.addCleanup(_COOLDOWN.clear)
        self.t = 0.0

    def suspended(self, state, *, mixed=False):
        registry = {cls.name: cls for cls in (GatherWood, ScoutIsland)}
        if mixed:
            registry[SurveyIsland.name] = SurveyIsland
        rules = RulePlanner(registry, ledger=(), clock=lambda: self.t)
        rules.record_environment_block(ScoutIsland(), blocked_scout(), state)
        rules.record_environment_block(GatherWood(), blocked_wood(), state)
        if mixed:
            memo_for(state).record_survey_spiral_block(tuple(state.pos), dimension="overworld")
            rules.record_environment_block(
                SurveyIsland(),
                EnvBlocked("扇区移动受阻", missing_predicate="reachable_survey_waypoint", searched_volume="扇区",
                           wake_on="survey_spiral_ready"),
                state,
            )
            rules.record_environment_block(GatherWood(), blocked_wood("night"), state)
        self.assertIsNone(rules.choose(state).skill)
        return rules

    def recovery(self, rules, state):
        self.t += 45
        decision = rules.choose(state)
        self.assertIsInstance(decision.skill, ScoutIsland)
        self.assertTrue(decision.environment_recovery)
        return decision.skill

    def test_idle_pit_digs_without_drops_and_wakes_only_after_landing(self):
        world = PitWorld()
        ex, state = world.session()
        rules = self.suspended(state, mixed=True)
        scout = self.recovery(rules, state)
        self.assertIsNotNone(rules.environment_block(scout.goal))
        steps = drive(scout, ex, state)
        self.assertEqual([step["op"] for step in steps], ["dig", "move_to"])
        self.assertFalse(world.assert_collect_requested)
        self.assertEqual(state.pos, [1.5, 103.0, 0.5])
        self.assertEqual(world.blocks[1, 102, 0], "red_terracotta")
        self.assertEqual(world.items, {})
        self.assertIsNone(rules.environment_block(scout.goal))
        self.assertEqual(rules.environment_block(GatherWood.goal).wake_on, "night")
        self.assertEqual(rules.environment_block("survey:overworld").wake_on, "survey_spiral_ready")

    def test_pit_prefers_soft_wall_even_after_an_earlier_terracotta_candidate(self):
        world = PitWorld(extra={(-1, 103, 0): "dirt"})
        ex, state = world.session()
        steps = drive(ScoutIsland(), ex, state)
        self.assertEqual([step["op"] for step in steps], ["dig", "move_to"])
        self.assertEqual(tuple(steps[0]["pos"]), (-1, 103, 0))
        self.assertEqual(world.blocks[1, 103, 0], "red_terracotta")
        self.assertEqual(state.pos, [-0.5, 103.0, 0.5])

    def test_slope_clears_overhead_and_front_leaves_before_continuous_jump(self):
        world = SlopeWorld()
        ex, state = world.session()
        scout = self.recovery(self.suspended(state), state)
        steps = drive(scout, ex, state)
        self.assertEqual([step["op"] for step in steps], ["dig", "dig", "control"])
        self.assertEqual({tuple(step["pos"]) for step in steps[:2]}, {(0, 66, 0), (1, 65, 0)})
        press = next(args for op, args in world.calls if op == "control")
        self.assertTrue(press["forward"] and press["jump"])
        self.assertEqual(press["ms"], 1200)
        self.assertEqual(state.pos, [1.5, 65.0, 0.5])

    def test_forward_jump_shortens_before_unproven_runout(self):
        world = SlopeWorld()
        del world.blocks[4, 64, 0]
        ex, state = world.session()
        scout = self.recovery(self.suspended(state), state)
        drive(scout, ex, state)
        self.assertEqual([args["ms"] for op, args in world.calls if op == "control"], [375])
        self.assertEqual(state.pos, [1.5, 65.0, 0.5])

    def test_failed_jump_places_one_tread_in_a_different_direction(self):
        world = SlopeWorld(jump_lands=False)
        ex, state = world.session()
        scout = self.recovery(self.suspended(state), state)
        steps = drive(scout, ex, state)
        first_press = next(i for i, step in enumerate(steps) if step["op"] == "control")
        placed = next(i for i, step in enumerate(steps) if step["op"] == "place")
        self.assertGreater(placed, first_press)
        self.assertEqual(tuple(steps[placed]["pos"]), (0, 64, -1))
        self.assertEqual(world.items["dirt"], 4)
        self.assertEqual(state.pos, [0.5, 65.0, -0.5])

    def test_three_unchanged_landings_are_not_success_and_no_fourth_attempt(self):
        class ImmobileWorld(RichGridWorld):
            def move_to(self, *args, **kwargs):
                self.calls.append(("move_to", {"pos": kwargs["pos"]}))
                return {"pos": list(self.st["pos"])}

        world = ImmobileWorld(blocks={(x, 63, z): "dirt" for x, z in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))})
        ex, state = world.session()
        rules = self.suspended(state)
        for _ in range(3):
            scout = self.recovery(rules, state)
            with self.assertRaises(Replan):
                drive(scout, ex, state)
            self.assertIsNotNone(rules.environment_block(scout.goal))
            self.assertIsNone(rules.choose(state).skill)
        self.t += 400  # Expiring the dispatch window must not erase a confirmed trap.
        self.assertIsNone(rules.choose(state).skill)
        self.assertEqual(len({tuple(args["pos"]) for op, args in world.calls if op == "move_to"}), 3)
        self.assertEqual(sum(op == "move_to" for op, _ in world.calls), 3)
        # From four cells away the old foot cell would be a valid sector waypoint.
        self.assertIsNone(_pick_sector_waypoint(ex, state, (4.5, 64.0, 0.5), "overworld", 0, 4, 4,
                                                direction=(-1.0, 0.0)))
