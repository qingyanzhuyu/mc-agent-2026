import unittest
from itertools import pairwise
from unittest.mock import patch

from mcagent.runtime import Replan
from mcagent.skills.corpse_descent import descent_budget_ready, descent_in_range, excavate_to_corpse
from mcagent.skills.iron_trip import MIN_EXIT_USES
from mcagent.skills.mine_return import _dry_reentry_cells, recorded_mine_waypoints
from mcagent.skills.sightline import block_cell
from mcagent.skills.world_memo import memo_for
from tests.test_underground_night import MineWorld, actions


_PREFIX = ((-1, 13, 0), (0, 12, 0))
_TARGET = (4, 11, 0)


def _world(*, wet=False, uses=MIN_EXIT_USES + 4, cobble=2, tick=4000):
    world = MineWorld(cobble=cobble)
    world.st.update(time_of_day=tick, is_day=True)
    world.pick_uses['stone_pickaxe'] = uses
    world.blocks[(-1, 12, 0)] = 'stone'  # Support for the entrance above the starting tread.
    for cell in ((-1, 14, 0), (0, 14, 0), (4, 12, 0)):
        world.blocks.pop(cell)
    world.blocks[_TARGET] = 'water' if wet else 'cave_air'
    ex, state = world.session()
    memo_for(state).set_mine_shaft(_PREFIX[0], lowest_pos=_PREFIX[-1], route=_PREFIX)
    return world, ex, state


def _trails(state):
    return [tuple(map(block_cell, trail)) for trail in recorded_mine_waypoints(state)]


class CorpseDescentTests(unittest.TestCase):
    def test_dispatch_range_includes_near_tolerance_but_never_requires_ascent(self):
        self.assertTrue(descent_in_range((0, 12, 0), (34, 12, 0)))
        self.assertTrue(descent_in_range((0, 12, 0), (0, 14, 0)))
        self.assertFalse(descent_in_range((0, 12, 0), (18, 12, 17)))
        self.assertFalse(descent_in_range((0, 12, 0), (0, 15, 0)))

    def test_verified_stair_and_level_tunnel_extend_the_followed_prefix(self):
        world, ex, state = _world()
        self.assertTrue(descent_budget_ready(state))
        flow = excavate_to_corpse(ex, state, _PREFIX[-1], _TARGET, lambda _: None, prefix=_PREFIX)
        with self.assertRaises(StopIteration) as ended:
            while True:
                next(flow)
        self.assertEqual(ended.exception.value, _TARGET)
        expected = (*_PREFIX, *((x, 11, 0) for x in range(1, 5)))
        self.assertIn(expected, _trails(state))
        self.assertEqual(tuple(map(tuple, memo_for(state).get_mine_shaft()['route'])), _PREFIX)
        self.assertEqual(world.pick_uses['stone_pickaxe'], MIN_EXIT_USES)
        self.assertEqual(world.items['cobblestone'], 2)
        self.assertEqual([pos for pos, _, _, _ in world.dug_with], [(1, 11, 0), (2, 11, 0), (3, 12, 0), (3, 11, 0)])
        self.assertTrue(all(not collect for _, _, collect, _ in world.dug_with))
        self.assertTrue(all(_dry_reentry_cells(ex, a, (b,)) for a, b in pairwise(expected)))

    def test_returns_the_actual_dry_station_two_cells_short_of_water(self):
        world, ex, state = _world(wet=True)
        flow = excavate_to_corpse(ex, state, _PREFIX[-1], _TARGET, lambda _: None, prefix=_PREFIX)
        with self.assertRaises(StopIteration) as ended:
            while True:
                next(flow)
        landing = (2, 11, 0)
        self.assertEqual(ended.exception.value, landing)
        self.assertEqual(block_cell(world.st['pos']), landing)
        self.assertIn((*_PREFIX, (1, 11, 0), landing), _trails(state))
        self.assertEqual(world.blocks[_TARGET], 'water')
        self.assertFalse(any(pos[0] >= 3 for pos, *_ in world.dug_with))

    def test_dusk_after_first_cut_stops_before_the_next_action(self):
        world, ex, state = _world()
        flow = excavate_to_corpse(ex, state, _PREFIX[-1], _TARGET, lambda _: None, prefix=_PREFIX)
        self.assertEqual(next(flow)['op'], 'dig')
        world.st['time_of_day'] = 10500
        with self.assertRaisesRegex(Replan, '黄昏'):
            list(flow)
        self.assertEqual(actions(world), [('dig', (1, 11, 0))])
        self.assertFalse(_trails(state))

    def test_a_tread_is_available_for_retreat_as_soon_as_the_move_is_yielded(self):
        _, ex, state = _world()
        flow = excavate_to_corpse(ex, state, _PREFIX[-1], _TARGET, lambda _: None, prefix=_PREFIX)
        self.assertEqual(next(flow)['op'], 'dig')
        self.assertEqual(next(flow)['op'], 'move_to')
        flow.close()
        self.assertIn((*_PREFIX, (1, 11, 0)), _trails(state))

    def test_no_actions_or_card_hit_when_admission_fails(self):
        for kwargs in ({'uses': MIN_EXIT_USES + 2}, {'cobble': 1}, {'tick': 13000}):
            with self.subTest(**kwargs):
                world, ex, state = _world(**kwargs)
                with patch('mcagent.skills.corpse_descent.card_hit') as hit, self.assertRaises(Replan):
                    list(excavate_to_corpse(ex, state, _PREFIX[-1], _TARGET, lambda _: None, prefix=_PREFIX))
                hit.assert_not_called()
                self.assertFalse(actions(world))
                self.assertFalse(_trails(state))
