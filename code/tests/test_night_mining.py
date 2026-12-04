import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import PlanDecision, RulePlanner
from mcagent.runtime import Replan
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

from tests.test_night_mine_entry import _SurfaceWorld
from tests.test_underground_night import MineWorld


class NightMiningTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)

    def session(self, *goals, tick=11000, **status):
        world = MineWorld(y=-30, cobble=32, pick='iron_pickaxe')
        world.items.update(shield=1, diamond=4, bucket=1)
        world.st.update(is_day=tick < 12600, time_of_day=tick, **status)
        ex, state = world.underground_session()
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        return world, ex, state, RulePlanner(ledger=tuple(GOAL_MAP[g] for g in goals))

    def seal(self, rules, ex, state):
        choice = rules.choose(state)
        self.assertEqual(choice.skill and choice.skill.name, 'night_shelter', choice.reason)
        drive(choice.skill, ex, state)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_night_lava_goal_preempts_stockpiling_after_gear_and_diamonds(self):
        # C-646 only supplied diamond/iron in a real mine; C-080's sheltered handoff
        # used a different selector, so neither could schedule lava here.
        world, ex, state, rules = self.session('lava_bucket', tick=16000)
        self.seal(rules, ex, state)
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        choice = rules.choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args['item']), ('night_mine_materials', 'lava_bucket'))
        self.assertEqual(choice.goal_work_for, 'lava_bucket')

    def test_completed_scoring_goals_do_not_stop_enclosed_branch_work(self):
        world, ex, state, rules = self.session('lava_bucket')
        rules.completed_advancements.add('minecraft:story/lava_bucket')
        self.seal(rules, ex, state)
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        work = rules.choose(state).skill
        self.assertEqual((work.name, work.args['item']), ('night_mine_branch', 'prospect'))
        drive(work, ex, state)
        info = state.get_sealed_shelter()
        self.assertGreater(len(info['mine_cells']), 1)
        self.assertTrue(all(world.blocks.get(p) == 'cobblestone' for p in info['exit_plan']['seal_cells']))
        self.assertTrue(all(p[1] == world.y for p in info['mine_cells']))

    def test_elapsed_branch_budget_prevents_further_cuts(self):
        world, ex, state, rules = self.session()
        self.seal(rules, ex, state)
        state.set_inventory({**world.inventory(), 'armor': {'feet': {'name': 'iron_boots', 'count': 1}}})
        work = rules.choose(state).skill
        with (patch('mcagent.skills.night_mine_branch.monotonic', return_value=100),
              patch('mcagent.skills.mine_shelter.monotonic', return_value=280),
              self.assertRaisesRegex(Replan, '预算')):
            drive(work, ex, state)
        self.assertFalse(world.dug_with)
        self.assertTrue(state.is_in_sealed_shelter())

    def test_dusk_reentry_is_selected_before_exposed_shelter_or_surface_goals(self):
        # C-080's pick-craft path did not apply when already holding a pick; the
        # subsequent exposed-night veto (C-843/C-826) had no old-shaft entry step.
        # C-646 only had a seal path after the bot was already on the mine trail.
        for distance in (None, 30):
            with self.subTest(distance=distance):
                world = _SurfaceWorld()
                route = world.staircase(distance) if distance is not None else None
                ex, state = world.session()
                if route is not None:
                    memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
                rules = RulePlanner(ledger=(GOAL_MAP['breed_an_animal'],))
                choice = rules.choose(state)
                self.assertEqual(choice.skill and choice.skill.name, 'night_mine_entry', choice.reason)
                drive(choice.skill, ex, state)
                self.assertTrue(state.is_in_sealed_shelter())
                if route is None:
                    self.assertLessEqual(state.pos[1], 56)
                else:
                    self.assertIn(tuple(state.get_sealed_shelter()['pos']), route[1:])

    def test_daytime_underground_fallback_tries_local_work_before_ascent(self):
        world, ex, state, rules = self.session(tick=6000)
        world.blocks[0, world.y + 1, -1] = 'iron_ore'
        choice = rules._choose_explore_fallback(state, scout_radius=16, scout_reason='地表探图')
        self.assertEqual(choice.skill and choice.skill.name, 'night_mine_branch', choice.reason)
        drive(choice.skill, ex, state)
        self.assertEqual(state.count('raw_iron'), 1)
        self.assertEqual(state.pos, [0.5, world.y, 0.5])

    def test_dusk_surface_task_and_exploration_handoff_seal_existing_mine(self):
        for mode in ('goal', 'fallback'):
            with self.subTest(mode=mode):
                _, ex, state, rules = self.session('breed_an_animal')
                if mode == 'goal':
                    choice = rules._gate_surface_dispatch(state, PlanDecision(make('breed_animal'), 'rule', '地表繁殖'))
                else:
                    choice = rules._choose_explore_fallback(state, scout_radius=16, scout_reason='地表探图')
                self.assertEqual(choice.skill and choice.skill.name, 'night_shelter', choice.reason)
                drive(choice.skill, ex, state)
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertIsNotNone(rules.choose(state).skill)

    def test_dusk_emergency_resupply_is_not_delayed_for_mining(self):
        for hp, food in ((20, 0), (9, 13)):
            with self.subTest(hp=hp, food=food):
                world, _, state, rules = self.session('breed_an_animal', health=hp, food=food)
                del world.items['bread']
                state.set_inventory(world.inventory())
                choice = rules.choose(state)
                self.assertEqual(choice.skill and choice.skill.name, 'return_to_surface', choice.reason)
                self.assertTrue(choice.brake_safety_return)
