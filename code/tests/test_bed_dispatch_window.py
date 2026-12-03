import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.objective_opportunities import immediate_opportunity_ready
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_day1_wool_bed import WoolWorld


BED = (40, 64, 0)
SLEEP = "sleep_in_bed"


class BedDispatchWindowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("mcagent.skills.base._COOLDOWN", clear=True))

    def test_world_tick_takes_precedence_and_thunder_is_an_exception(self):
        for tick, is_day, thunder, expected in (
            (6000, False, False, False),
            (12541, True, False, False),
            (12600, True, False, True),
            (23459, False, False, True),
            (23460, False, False, False),
            (6000, True, True, True),
        ):
            with self.subTest(tick=tick, thunder=thunder):
                _, state = WoolWorld(items={"white_bed": 1}, time_of_day=tick,
                                     is_day=is_day, thundering=thunder).session()
                rules = RulePlanner(target_goal=SLEEP)
                skill = rules.choose_for_objective(state).skill
                self.assertEqual(skill is not None and skill.name == SLEEP, expected)
                self.assertEqual(immediate_opportunity_ready(SLEEP, state, state.snapshot(), memo_for(state)),
                                 expected)

    def test_dusk_travels_to_recorded_bed_without_clicking_before_night(self):
        floor = {(x, 63, z): "stone" for x in range(37, 44) for z in range(-2, 3)}
        world = WoolWorld(blocks={**floor, BED: "white_bed", (41, 64, 0): "white_bed"},
                          time_of_day=11499, is_day=True)
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(BED, bed=BED, dimension="overworld")
        rules = RulePlanner(target_goal=SLEEP)
        self.assertIsNone(rules.choose_for_objective(state).skill)
        world.st["time_of_day"] = 11600
        state.set_status(world.status())
        self.assertTrue(immediate_opportunity_ready(SLEEP, state, state.snapshot(), memo))
        skill = rules.choose_for_objective(state).skill
        self.assertIsNotNone(skill)
        self.assertEqual(skill.name, SLEEP)
        with self.assertRaises(EnvBlocked):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertGreater(state.pos[0], 37)
        self.assertFalse(world.slept)
        self.assertIsNone(rules.choose_for_objective(state).skill)
        world.st["time_of_day"] = 12542
        state.set_status(world.status())
        drive(rules.choose_for_objective(state).skill, ex, state)
        self.assertTrue(world.slept)

    def test_daytime_denial_defers_without_charging_failure_budget(self):
        class DeniedSleepWorld(WoolWorld):
            def wait_ready(self, timeout):
                return self.status()

            def interact(self, pos=None, entity_id=None, item=None, **kwargs):
                self.st.update(time_of_day=rejected_tick, is_day=True)
                raise ApiError("cannot_sleep", denial)

        for denial, rejected_tick, borrowed in (
            ("现在是白天", 6000, False),
            ("Not night", 6000, True),
            ("You can only sleep at night", 6000, False),
            ("You can only sleep at night", 12600, False),  # Status and server denial disagree.
        ):
            with self.subTest(denial=denial, tick=rejected_tick, borrowed=borrowed):
                world = DeniedSleepWorld(blocks={(2, 64, 0): "white_bed", (3, 64, 0): "white_bed"},
                                         time_of_day=12600, is_day=True)
                bedside = world.st["pos"].copy()
                ex, state = world.session()
                memo = memo_for(state)
                bed = (2, 64, 0)
                memo.record_station("white_bed", bed, dimension="overworld")
                if borrowed:
                    memo.record_seen("station", "white_bed", bed, tag="village_bed", status="reachable")
                planner = CampaignPlanner(strategy="rule", target_goal=SLEEP)
                config = LoopConfig(target_goal=SLEEP, max_seconds=5, enable_monitor=False, enable_mob_relog=False,
                                    idle_sleep_s=0)
                result = MainLoop(world, state, ex, planner, config=config, log=lambda *_: None).run()
                self.assertEqual(ex.acts.count("interact"), 1)
                self.assertEqual(result.skills_replan, 0)
                self.assertEqual(planner.rules.ep_goal_fails.get(SLEEP, 0), 0)
                self.assertEqual(planner.rules.ep_goal_elapsed.get(SLEEP, 0), 0)
                self.assertFalse(memo.is_blocked(bed, dimension="overworld", category="station"))
                for tick, blocked in ((rejected_tick, True), (11499, True), (11500, False)):
                    world.st["time_of_day"] = tick
                    state.set_status(world.status())
                    self.assertEqual(SLEEP in planner.blocked_targets(state, SLEEP), blocked)
                self.assertIsNone(planner.rules.choose_for_objective(state).skill)
                # The loop may scout while sleep is deferred. Retry from the known bed.
                world.st.update(time_of_day=12600, pos=bedside)
                state.set_status(world.status())
                self.assertEqual(planner.rules.choose_for_objective(state).skill.name, SLEEP)
