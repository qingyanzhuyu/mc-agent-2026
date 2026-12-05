import tempfile
import unittest
from unittest.mock import patch

from mcagent.loop.breakout_control import BreakoutConfig, BreakoutControl, SkillWatchdog
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop, SoakObserver
from mcagent.loop.breakout_dispatch import choose_breakout, choose_breakout_defense, isolated_breakout_hostile
from mcagent.loop.policy import PlanDecision
from mcagent.skills import Skill, rec
from mcagent.skills.base import failure
from tests.test_cooldown_state_machine import _FakeClock
from mcagent.runtime import EnvBlocked, Replan
from tests.test_loop_soak import RichGridWorld


class BreakoutControlTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.control = BreakoutControl(BreakoutConfig(), lambda level, detail: self.events.append((level, detail)))
        self.scope = ('overworld', 0, 0)

    def observe(self, now, *, pos=(0, 64, 0), counts=None, score=0):
        self.control.observe(now, self.scope, pos, counts, score)

    def cycles(self, offset=0, goals=('A', 'B'), progress=None):
        for i in range(8):
            self.observe(offset + i, **(progress(i) if progress else {}))
            self.control.failure(offset + i, goals[i % 2], 'skill_' + goals[i % 2], ('stalled', 'same cause'))

    def test_four_rounds_suspend_both_goals_then_escalate(self):
        self.cycles()
        self.assertEqual([2], [level for level, _ in self.events])
        self.assertEqual(2, self.control.pending_level())
        self.assertEqual({'A', 'B'}, self.control.held_goals(8))
        self.control.dispatched(2)
        self.cycles(20, ('C', 'D'))
        self.assertEqual([2, 2, 3], [level for level, _ in self.events])
        self.assertEqual(3, self.control.pending_level())
        self.control.arrived(('overworld', 5, 0))
        self.assertEqual(set(), self.control.held_goals(28))

    def test_goal_hold_expires_within_three_minutes(self):
        self.cycles()
        self.assertEqual(self.control.held_goals(186), {'A', 'B'})
        self.assertEqual(self.control.held_goals(187), set())

    def test_night_shelter_loop_only_cools_the_failed_skill(self):
        for i, objective in enumerate(('shiny_gear', 'lava_bucket', 'lava_bucket', 'lava_bucket')):
            self.observe(i)
            self.control.failure(i, objective, 'night_shelter',
                                 ('replan', '回封口矿道的原路不再干燥可站'))
        self.assertEqual(self.control.pending_level(), 2)
        self.assertEqual(self.control.held_goals(4), set())
        self.assertTrue(self.control.skill_held('night_shelter', self.scope, 4))
        self.assertFalse(self.control.skill_held('fill_lava_bucket', self.scope, 4))
        self.assertFalse(self.control.skill_held('night_shelter', ('overworld', 1, 0), 4))
        self.assertFalse(self.control.skill_held('night_shelter', self.scope, 183))

    def test_score_inventory_or_sixteen_blocks_break_a_cycle(self):
        for progress in (
            lambda i: {'score': int(i >= 4)},
            lambda i: {'counts': {'oak_log': 1 if i >= 4 else 0}},
            lambda i: {'pos': (16 if i >= 4 else 0, 64, 0)},
        ):
            with self.subTest(progress=progress):
                self.setUp()
                self.cycles(progress=progress)
                self.assertEqual([], self.events)

    def test_window_and_failure_reason_both_matter(self):
        for i in range(8):
            self.observe(50 * i)
            self.control.failure(50 * i, 'A', 'a', ('replan', str(i % 2)))
        self.assertEqual([], self.events)
        self.assertEqual(set(), self.control.held_goals(351))

    def test_three_failed_moves_and_score_plateau_dispatch_priorities(self):
        self.observe(0)
        for i in range(3):
            self.control.move((0, 64, 0), (0.49, 64, 0), 'move_to')
        self.assertEqual(4, self.control.pending_level())
        self.control.dispatched(4)
        self.observe(1200)
        self.assertEqual(3, self.control.pending_level())
        self.control.dispatched(3)
        self.observe(2700)
        self.assertEqual(6, self.control.pending_level())

    def test_skill_cooldown_is_name_and_chunk_scoped(self):
        self.observe(0)
        self.control.timed_out(90, 'skill_a', self.scope)
        self.assertTrue(self.control.skill_held('skill_a', self.scope, 389))
        self.assertFalse(self.control.skill_held('skill_a', self.scope, 390))
        self.assertFalse(self.control.skill_held('skill_b', self.scope, 110))
        self.assertFalse(self.control.skill_held('skill_a', ('overworld', -1, 0), 110))


class SkillWatchdogTests(unittest.TestCase):
    def test_completed_receipt_resets_timeout_but_observations_do_not(self):
        watchdog = SkillWatchdog(0, 90)
        watchdog.observe(50, 'dig', {'dug': True})
        watchdog.observe(110, 'window_view', {})
        self.assertFalse(watchdog.expired(139))
        self.assertTrue(watchdog.expired(140))

    def test_only_explicit_intentional_wait_resets_timeout(self):
        for op in ('shelter_wait', 'furnace_wait', 'death_cooldown_wait'):
            with self.subTest(op=op):
                watchdog = SkillWatchdog(0, 90)
                for now in range(2, 200, 2):
                    self.assertFalse(watchdog.expired(now))
                    watchdog.observe(now, op, {})
                self.assertTrue(watchdog.expired(288))


class BreakoutDispatchTests(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock(initial=0)
        self.world = RichGridWorld()
        self.world.st.update(ready=True, on_ground=True, is_day=True, time_of_day=3000)
        self.ex, self.state = self.world.session()
        self.planner = CampaignPlanner(strategy="legacy", clock=self.clock)
        self.rules = self.planner.rules
        self.control = self.rules.breakout = BreakoutControl(BreakoutConfig(), lambda *_: None)
        self.pos = tuple(self.state.pos)
        self.scope = ('overworld', 0, 0)
        self.observe(0)

    def observe(self, now):
        self.control.observe(now, self.scope, self.pos, {}, 0)

    def test_second_cycle_selects_relocation_in_day_and_pit_at_night(self):
        for day in (True, False):
            with self.subTest(day=day):
                self.setUp()
                self.state.set_status({**self.state.st, 'is_day': day, 'time_of_day': 3000 if day else 14000})
                for gid in ('A', 'B'):
                    for i in range(4):
                        self.control.failure(i, gid, 'work', ('stalled', 'blocked'))
                decision = choose_breakout(self.rules, self.state)
                self.assertEqual('breakout_travel' if day else 'breakout_terrain', decision.skill.name)
                if not day:
                    self.assertTrue(decision.skill.shelter_only)

    def test_movement_stalls_choose_terrain_and_45_minutes_choose_landmark(self):
        for _ in range(3):
            self.control.move(self.pos, self.pos, 'stalled')
        self.assertEqual('breakout_terrain', choose_breakout(self.rules, self.state).skill.name)
        self.observe(2700)
        self.assertTrue(choose_breakout(self.rules, self.state).skill.landmark)

    def test_blocked_l4_does_not_redispatch_until_chunk_changes_or_cooldown_expires(self):
        loop = MainLoop(self.world, self.state, self.ex, self.planner, clock=self.clock, log=lambda *_: None)
        self.control = self.rules.breakout

        def raise_l4():
            for _ in range(self.control.config.small_moves):
                self.control.move(self.pos, self.pos, 'stalled')

        raise_l4()
        decision = choose_breakout(self.rules, self.state)
        with self.assertRaises(EnvBlocked) as blocked:
            list(decision.skill.run(self.ex, self.state))
        code, _ = failure(blocked.exception)
        loop._breakout_failure(decision.skill, decision, decision.skill.goal, code, str(blocked.exception), self.pos)
        raise_l4()
        self.state.set_status({**self.state.st, "pos": [self.pos[0] + 2, *self.pos[1:]]})
        self.assertIsNone(choose_breakout(self.rules, self.state))
        self.clock.sleep(self.control.config.remedy_retry_s)
        self.assertEqual("breakout_terrain", choose_breakout(self.rules, self.state).skill.name)

        self.state.set_status({**self.state.st, "pos": list(self.pos)})
        loop._breakout_failure(decision.skill, decision, decision.skill.goal, code, str(blocked.exception), self.pos)
        raise_l4()
        self.state.set_status({**self.state.st, "pos": [self.pos[0] + 16, *self.pos[1:]]})
        self.assertEqual("breakout_terrain", choose_breakout(self.rules, self.state).skill.name)

    def test_five_retreat_stalls_choose_sword_or_cover(self):
        for items, hp, weapon in (({'stone_sword': 1}, 20, 'stone_sword'),
                                  ({'stone_sword': 1, 'dirt': 16}, 5, None),
                                  ({'cobblestone': 16}, 20, None)):
            with self.subTest(items=items, hp=hp):
                self.setUp()
                self.world.items.update(items)
                self.state.set_inventory(self.world.inventory())
                self.state.set_status({**self.state.st, 'health': hp,
                                       'nearest_hostile': {'name': 'zombie', 'id': 8, 'dist': 2.8}})
                for _ in range(5):
                    self.control.flee(0, self.pos, self.pos, '水平位移不足')
                decision = choose_breakout_defense(self.rules, self.state)
                self.assertTrue(decision.safety_escape)
                self.assertEqual(weapon, decision.skill.breakout_defense[0])

    def test_verified_barrier_isolates_different_level_but_open_ceiling_does_not(self):
        self.state.set_status({**self.state.st, 'nearest_hostile': {
            'name': 'zombie', 'id': 8, 'dist': 4, 'pos': [self.pos[0], self.pos[1] + 4, self.pos[2]],
        }})
        for _ in range(5):
            self.control.flee(0, self.pos, self.pos, '水平位移不足')
        self.rules._read_block = lambda cell: {'name': 'stone'}
        self.assertTrue(isolated_breakout_hostile(self.rules, self.state, self.state.st))
        self.rules._read_block = lambda cell: {'name': 'air' if cell[1] >= self.pos[1] + 2 else 'stone'}
        self.assertFalse(isolated_breakout_hostile(self.rules, self.state, self.state.st))

    def test_main_loop_times_out_skill_but_not_intentional_wait(self):
        for op, expected in (('window_view', 1), ('shelter_wait', 0)):
            with self.subTest(op=op):
                self.setUp()
                clock = self.clock

                class WaitSkill(Skill):
                    name = 'wait_skill'

                    def run(self, ex, state):
                        for _ in range(50):
                            clock.sleep(2)
                            yield rec(op, {})

                cfg = LoopConfig(enable_monitor=False, enable_roadside_scan=False, idle_sleep_s=0)
                loop = MainLoop(self.world, self.state, self.ex, self.planner, config=cfg,
                                clock=clock, sleep=clock.sleep, log=lambda *_: None)
                with patch.object(self.planner, 'select', side_effect=lambda *_: PlanDecision(WaitSkill(), 'rule', op)), \
                        patch.object(self.planner, 'record_skill_outcome', wraps=self.planner.record_skill_outcome):
                    # Reuse the loop's budget to stop the intentional wait after 100s.
                    cfg.max_steps = 50 if expected == 0 else 0
                    result = loop.run()
                self.assertEqual(expected, result.skills_replan)
                self.assertEqual(bool(expected), loop._breakout.skill_held('wait_skill', self.scope, clock()))

    def test_low_damage_void_preemption_restarts_without_charging_failure(self):
        world = self.world
        world.blocks[(1, 64, 0)] = "oak_log"
        attempts = []

        class Work(Skill):
            name = 'preempted_work'
            goal = 'test:void-retry'

            def run(self, ex, state):
                attempts.append(self)
                if len(attempts) == 1:
                    ex.emergency('void_risk: 未确认落点')
                    world.st.update(health=17, on_ground=True)
                    raise Replan('动作被安全层抢占: void_risk')
                yield rec('dig', ex.dig((1, 64, 0)))

        planner = CampaignPlanner(mode='focus', focus_skill=Work.name, strategy='legacy',
                                  registry={Work.name: Work}, min_verified='offline', clock=self.clock)
        observer = SoakObserver(self.enterContext(tempfile.TemporaryDirectory()))
        loop = MainLoop(world, self.state, self.ex, planner,
                        config=LoopConfig(max_steps=1, enable_monitor=False, enable_roadside_scan=False),
                        clock=self.clock, sleep=self.clock.sleep, log=lambda *_: None, observer=observer)
        with patch.object(planner, 'record_skill_outcome', wraps=planner.record_skill_outcome) as outcome:
            result = loop.run()
        self.assertEqual(0, result.skills_replan)
        self.assertEqual(observer.skill_stats[Work.name]['replan'], 0)
        outcome.assert_not_called()
        self.assertFalse(loop.recent_failures)
        self.assertNotIn((1, 64, 0), world.blocks)
        self.assertEqual(len(attempts), 2)
        self.assertIsNot(*attempts)
