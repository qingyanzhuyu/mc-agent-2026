"""C-1554: 四向严格下探只缺『确认』时，仍挑一个读到的石/土方向开凿；真危险照旧拒绝。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.loop.starter_skills import PROTECTED_ZONES
from mcagent.runtime import EnvBlocked
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.mine_shelter import KIND, mine_enclosed_branch
from mcagent.skills.night_mine_entry import (
    SURFACE_MINE_ENTRY_DIRECTION, NightMineEntry, _Descent, _NO_SAFE_DIRECTION,
)
from mcagent.skills.ore_tunnel import SHORT_IRON_ORES
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from test_underground_night import MineWorld, actions


def drive_value(flow, ex, max_steps=200):
    """和 testing.drive 一样逐步断言单动作，但保留生成器的返回值。"""
    steps = []
    for i in range(max_steps):
        before = len(ex.acts)
        try:
            record = next(flow)
        except StopIteration as done:
            return done.value, steps
        fired = ex.acts[before:]
        if len(fired) > 1:
            raise AssertionError(f"第 {i + 1} 步发了 {len(fired)} 个阻塞动作 {fired}：每个动作后都要 yield")
        steps.append(record)
    raise AssertionError(f"{max_steps} 步还没结束：技能可能在空转")


class SkyWorld(MineWorld):
    """地表脚格四周为实心岩土、头顶露天；blank 里的格子返回『未确认』。"""

    def __init__(self, *, y=64, blank=(), fluids=()):
        super().__init__(y=y)
        self.blank = {tuple(cell) for cell in blank}
        self.blocks = {(x, h, z): ('grass_block' if h == y - 1 else 'stone')
                       for x in range(-4, 9) for h in range(y - 8, y) for z in range(-4, 7)}
        self.blocks.update({tuple(cell): name for cell, name in fluids})
        self.st.update(pos=[0.5, float(y), 0.5], is_day=False, time_of_day=12630, on_ground=True)

    def get_block(self, pos):
        cell = (int(pos[0]), int(pos[1]), int(pos[2]))
        if cell in self.blank:
            return {}
        return super().get_block(cell)


class SealedWorld(MineWorld):
    """已封口矿道，solid 岩体里故意让几个邻接格读不到（未确认）。"""

    def __init__(self, *, y=17, blank=(), fluids=()):
        super().__init__(y=y, pick='iron_pickaxe')
        self.blank = {tuple(cell) for cell in blank}
        self.blocks = {(x, h, z): 'stone'
                       for x in range(-4, 5) for h in range(y - 6, y + 5) for z in range(-4, 5)}
        self.blocks.pop((0, y, 0), None)
        self.blocks.pop((0, y + 1, 0), None)
        self.blocks.update({tuple(cell): name for cell, name in fluids})
        self.st.update(pos=[0.5, float(y), 0.5], is_day=False, time_of_day=12630, on_ground=True)

    def get_block(self, pos):
        cell = (int(pos[0]), int(pos[1]), int(pos[2]))
        if cell in self.blank:
            return {}
        return super().get_block(cell)


def _unconfirmed_boundaries(y):
    """Each strict direction loses only a lateral face that reads back unconfirmed."""
    return ((1, y, 1), (-1, y, 1), (0, y, 2), (0, y, -2))


class C1554DescentTests(unittest.TestCase):
    def setUp(self):
        cooldowns = patch.dict(_COOLDOWN, clear=True)
        cooldowns.start()
        self.addCleanup(cooldowns.stop)
        protected = list(PROTECTED_ZONES)
        PROTECTED_ZONES.clear()
        self.addCleanup(PROTECTED_ZONES.extend, protected)

    def _sky(self, **kwargs):
        world = SkyWorld(**kwargs)
        ex, state = world.session()
        st = state.refresh_status(world, max_age_s=0)
        return world, ex, state, _Descent(ex, state, st), block_cell(st['pos'])

    def test_strict_probe_lacks_ground_evidence_then_lenient_digs(self):
        world, ex, state, trip, entry = self._sky(blank=_unconfirmed_boundaries(64))
        with patch('mcagent.skills.mine_shelter.card_hit') as hit:
            route, _ = drive_value(trip.excavate(entry), ex)

        writes = actions(world)
        self.assertEqual(writes[0], ('dig', (1, 63, 0)))
        self.assertEqual(writes[1][0], 'move_to')
        self.assertEqual(block_cell(writes[1][1]), (1, 63, 0))
        self.assertEqual(route[:2], [entry, (1, 63, 0)])
        self.assertGreater(len(route), 2)
        self.assertTrue(any(call.args[0] == 'C-1554' for call in hit.call_args_list))
        self.assertLess(state.pos[1], 63)

    def test_lava_direction_is_still_refused_while_dirt_direction_digs(self):
        world, ex, state, trip, entry = self._sky(
            blank=_unconfirmed_boundaries(64), fluids={((1, 63, 0), 'lava')},
        )
        with patch('mcagent.skills.mine_shelter.card_hit') as hit:
            route, _ = drive_value(trip.excavate(entry), ex)

        writes = actions(world)
        self.assertNotIn((1, 63, 0), [pos for kind, pos in writes if kind == 'dig'])
        self.assertEqual(writes[0], ('dig', (-1, 63, 0)))
        self.assertEqual(block_cell(writes[1][1]), (-1, 63, 0))
        self.assertEqual(route[1], (-1, 63, 0))
        self.assertTrue(any(call.args[0] == 'C-1554' for call in hit.call_args_list))

    def test_strict_descent_wins_before_any_lenient_card_hit(self):
        world, ex, state, trip, entry = self._sky()
        with patch('mcagent.skills.mine_shelter.card_hit') as hit:
            route, _ = drive_value(trip.excavate(entry), ex)

        self.assertEqual(route[0], entry)
        self.assertEqual(route[1], (1, 63, 0))
        self.assertEqual(actions(world)[0], ('dig', (1, 63, 0)))
        self.assertFalse(any(call.args[0] == 'C-1554' for call in hit.call_args_list))

    def test_all_four_read_fluid_keeps_the_original_envblocked(self):
        fluids = {((dx, 63, dz), 'water') for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        world, ex, state, trip, entry = self._sky(fluids=fluids)
        skill = NightMineEntry()
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        self.assertEqual(str(caught.exception), _NO_SAFE_DIRECTION)
        self.assertEqual(caught.exception.missing_predicate, SURFACE_MINE_ENTRY_DIRECTION)
        self.assertEqual(world.dug_with, [])
        self.assertEqual(state.get_sealed_shelter(), None)

    def test_sealed_branch_lenient_step_after_strict_only_lacks_reads(self):
        world = SealedWorld(y=17, blank={(1, 17, 1), (0, 17, 2), (0, 17, -2)})
        world.blocks.update({(-1, 17, 0): 'cobblestone', (-1, 18, 0): 'cobblestone'})
        ex, state = world.session()
        info = {
            'kind': KIND, 'dim': 'overworld', 'scope': state.world_scope(), 'pos': (0, 17, 0),
            'cap': (-1, 18, 0), 'mine_cells': {(0, 17, 0): None},
            'work_air': ((0, 17, 0), (0, 18, 0)), 'exit_cells': ((-2, 17, 0),),
            'exit_pick_uses': 2, 'exit_plan': {'seal_cells': ((-1, 17, 0), (-1, 18, 0))},
            'breach_plugs': (), 'heading': (1, 0),
        }
        state.set_sealed_shelter(info)
        state.refresh_status(world, max_age_s=0)
        with patch('mcagent.skills.mine_shelter.card_hit') as hit:
            progressed, _ = drive_value(mine_enclosed_branch(
                ex, state, info, ores=SHORT_IRON_ORES, picks=frozenset({'iron_pickaxe'}),
                descent_only=True, lenient_descent=True,
            ), ex)

        self.assertTrue(progressed)
        writes = actions(world)
        self.assertEqual([kind for kind, _ in writes], ['dig', 'dig', 'dig', 'move_to'])
        self.assertEqual([pos for kind, pos in writes[:3]], [(1, 18, 0), (1, 17, 0), (1, 16, 0)])
        self.assertEqual(block_cell(writes[3][1]), (1, 16, 0))
        saved = state.get_sealed_shelter()
        self.assertEqual(saved['mine_cells'][(1, 16, 0)], (0, 17, 0))
        self.assertIn((1, 16, 0), saved['work_air'])
        self.assertTrue(any(call.args[0] == 'C-1554' for call in hit.call_args_list))
        self.assertTrue(state.is_in_sealed_shelter())

    def test_sealed_branch_without_lenient_flag_keeps_strict_only_behavior(self):
        world = SealedWorld(y=17, blank={(1, 17, 1), (0, 17, 2), (0, 17, -2)})
        world.blocks.update({(-1, 17, 0): 'cobblestone', (-1, 18, 0): 'cobblestone'})
        ex, state = world.session()
        info = {
            'kind': KIND, 'dim': 'overworld', 'scope': state.world_scope(), 'pos': (0, 17, 0),
            'cap': (-1, 18, 0), 'mine_cells': {(0, 17, 0): None},
            'work_air': ((0, 17, 0), (0, 18, 0)), 'exit_cells': ((-2, 17, 0),),
            'exit_pick_uses': 2, 'exit_plan': {'seal_cells': ((-1, 17, 0), (-1, 18, 0))},
            'breach_plugs': (), 'heading': (1, 0),
        }
        state.set_sealed_shelter(info)
        state.refresh_status(world, max_age_s=0)
        progressed, _ = drive_value(mine_enclosed_branch(
            ex, state, info, ores=SHORT_IRON_ORES, picks=frozenset({'iron_pickaxe'}),
            descent_only=True,
        ), ex)

        self.assertFalse(progressed)
        self.assertEqual(world.dug_with, [])
        self.assertEqual(state.get_sealed_shelter()['mine_cells'], {(0, 17, 0): None})


if __name__ == '__main__':
    unittest.main()
