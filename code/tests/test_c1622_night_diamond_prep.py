import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.iron import SmeltIron
from mcagent.skills.shelter_descent import COVERED_MINING_STAIR
from mcagent.skills.world_memo import memo_for
from tests.test_diamond_push import state_with


class NightDiamondPrepTests(unittest.TestCase):
    def setUp(self):
        self.state = state_with(('iron_pickaxe', 230), day=False, diamond=2, torch=8,
                                furnace=1, raw_iron=8, coal=1)
        self.state.set_status({**self.state.st, 'pos': [6.5, -19, 0.5], 'time_of_day': 16941})
        route = tuple((step, -13 - step, 0) for step in range(7))
        memo_for(self.state).remember_mine_segment(route[0], route=route)
        self.planner = RulePlanner()

    def surface_wait(self):
        return self.planner._night_mine_surface_wait(self.state, 'catch_aquatic_mob', food_return=False)

    def test_recorded_mine_resumes_with_covered_mining(self):
        choice = self.surface_wait()
        self.assertIsInstance(choice.skill, MineDiamond, choice.reason)
        self.assertTrue(choice.skill.covered_mining)
        self.assertFalse(choice.skill.start_from_shelter)
        self.assertEqual(choice.skill.args['count'], 3)
        self.assertEqual(choice.goal_work_for, 'prep_diamond_pickaxe')
        self.assertTrue(choice.objective_deferred)

    def test_blocked_covered_diamond_batch_dispatches_other_mine_work(self):
        mine = MineDiamond(count=3)
        mine.covered_mining = True
        self.planner.record_environment_block(mine, EnvBlocked(
            '探矿受阻', missing_predicate=COVERED_MINING_STAIR, searched_volume='井底',
            wake_on='cooldown', retry_after_s=60,
        ), self.state)
        self.assertIsNone(self.planner._resume_night_diamond_prep(self.state))
        choice = self.surface_wait()
        self.assertIsInstance(choice.skill, SmeltIron, choice.reason)
        self.assertTrue(choice.skill.covered_mining)
        self.assertTrue(choice.objective_deferred)

    def test_unsafe_stance_refuses_covered_mining(self):
        self.state.set_status({**self.state.st, 'on_ground': False})
        self.assertIsNone(self.planner._resume_night_diamond_prep(self.state))
