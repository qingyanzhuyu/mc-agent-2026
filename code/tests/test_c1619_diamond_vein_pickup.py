import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked
from mcagent.skills.diamond import DIAMOND_ORES, MineDiamond, _record_descent_diamonds
from mcagent.skills.mine_shaft import sweep_descent_side_ores
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_diamond_push import state_with
from tests.test_ore_ledger_short_step import OreWorld


class VeinWorld(OreWorld):
    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        for row in inv['items']:
            if row['name'] == 'iron_pickaxe':
                row['durability'] = [self.uses, 250]
        return inv

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if pos[0] >= 5:
            assert tool == 'iron_pickaxe' and not collect
        self.held = tool
        return super().dig(pos, collect=collect, stop_on=stop_on)


class DiamondVeinPickupTests(unittest.TestCase):
    def test_descent_records_scan_hits_outside_short_step_range(self):
        state = state_with()
        memo = memo_for(state)
        _record_descent_diamonds(memo, [
            {'name': 'deepslate_diamond_ore', 'pos': (7, 65, 0), 'dist': 7.1},
            {'name': 'diamond_ore', 'pos': (5, 65, 0), 'dist': 5.1},
        ])
        self.assertEqual({(e.block, e.pos, e.last_dist) for e in memo.query('diamond_ore')}, {
            ('deepslate_diamond_ore', (7, 65, 0), 7.1), ('diamond_ore', (5, 65, 0), 5.1),
        })

    def test_short_step_picks_up_vein_and_returns_without_spending_exit_reserve(self):
        seed, neighbor = (5, 65, 0), (5, 65, 1)
        for uses, expected in ((100, 2), (15, 0)):
            with self.subTest(uses=uses):
                world = VeinWorld(dict.fromkeys((seed, neighbor), 'diamond_ore'), items={'iron_pickaxe': 1})
                world.uses = uses
                world.drop_on_ground = True
                ex, state = world.session()
                entry = tuple(state.pos)
                steps = drive(sweep_descent_side_ores(
                    ex, state, origin=block_cell(entry), protected=(), target_ores=DIAMOND_ORES,
                    eligible_ores=(), allowed_picks=('iron_pickaxe',), min_high_uses=15,
                    blocks=world.rows(seed), approach_ores=DIAMOND_ORES,
                ), ex)
                self.assertEqual(state.count('diamond'), expected)
                self.assertEqual(tuple(state.pos), entry)
                self.assertEqual(bool(steps), bool(expected))
                if expected:
                    self.assertEqual([cell for cell, _, _ in world.digs], [seed, neighbor])

    def test_night_surface_dispatch_continues_pickaxe_prep_unless_blocked(self):
        for diamonds, env_blocked, continue_mining in ((1, False, True), (1, True, False), (3, False, False)):
            with self.subTest(diamonds=diamonds, env_blocked=env_blocked):
                state = state_with(('iron_pickaxe', 230), day=False, diamond=diamonds, torch=8)
                route = ((0, 64, 0), (1, 63, 0), (2, 62, 0), (3, 61, 0), (4, 60, 0))
                state.set_status({**state.st, 'pos': [4.5, 60, 0.5], 'time_of_day': 14000})
                memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
                planner = RulePlanner(target_goal='axolotl_in_a_bucket')
                planner._autonomous_target = True
                if env_blocked:
                    planner.record_environment_block(MineDiamond(count=3), EnvBlocked(
                        '探矿受阻', missing_predicate='diamond_ore', searched_volume='井底',
                        wake_on='cooldown', retry_after_s=60,
                    ), state)
                choice = planner._night_mine_surface_wait(state, 'catch_aquatic_mob', food_return=False)
                if continue_mining:
                    self.assertIsInstance(choice.skill, MineDiamond, choice.reason)
                    self.assertEqual(choice.skill.args['count'], 3)
                else:
                    self.assertTrue(choice.night_mine_surface_hold, choice)
                    self.assertIsNone(choice.skill)
