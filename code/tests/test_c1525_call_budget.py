"""C-1525：封口复核、岩浆岸边视线与空闲监视不再按拍逐格重读同一批方块。"""
from __future__ import annotations

import time
import unittest
from collections import Counter
from math import floor
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.loop import engine as loop_engine
from mcagent.runtime import Executor, SafetyMonitor, State
from mcagent.skills import iron_lava
from mcagent.skills.items import bare
from mcagent.skills.mine_shelter import check_mine_seals, mine_seals_intact
from mcagent.skills.shelter_terrain import needs_dry_state as _needs_state, shelter_blocks


def _rle(names):
    palette, data = [], []
    for name in names:
        if name not in palette:
            palette.append(name)
        index = palette.index(name)
        if data and data[-1][0] == index:
            data[-1][1] += 1
        else:
            data.append([index, 1])
    return palette, data


class _World:
    """Minimal gateway: one palette section per 16³ and a per-cell counter."""

    def __init__(self, blocks=None, *, default_low='stone', default_high='air'):
        self.blocks = dict(blocks or {})
        self.default_low = default_low
        self.default_high = default_high
        self.reads = Counter()
        self.sections = Counter()
        self.client = Client(Config('http://example.invalid', '', '', block_cache_ttl_s=5))
        self.client._call = self.call

    def name_at(self, cell):
        if cell in self.blocks:
            return self.blocks[cell]
        return self.default_high if cell[1] >= 64 else self.default_low

    def call(self, path, body=None, method='POST', timeout=30):
        route = path.lstrip('/')
        if route == 'get_block':
            cell = tuple(map(floor, body['pos']))
            self.reads[cell] += 1
            name = self.name_at(cell)
            return {'name': name, 'pos': list(cell), 'properties': {}, 'diggable': name != 'air',
                    'hardness': 1.5, 'harvest_tool_ok': name != 'air'}
        if route == 'get_section':
            section = (body['cx'], body['cy'], body['cz'])
            self.sections[section] += 1
            ox, oy, oz = (value * 16 for value in section)
            palette, data = _rle(
                self.name_at((ox + dx, oy + dy, oz + dz))
                for dy in range(16) for dz in range(16) for dx in range(16)
            )
            return {'section': list(section), 'origin': [ox, oy, oz], 'order': 'yzx', 'encoding': 'rle',
                    'palette': palette, 'data': data}
        raise AssertionError(route)


def _status(pos=(0.5, 64.0, 0.5), **overrides):
    st = {'ready': True, 'alive': True, 'dimension': 'overworld', 'pos': list(pos), 'health': 20.0,
          'food': 20, 'on_ground': True, 'time_of_day': 18000}
    st.update(overrides)
    return st


def _sealed_mine(state, plugs=((-1, 64, 0), (-1, 65, 0))):
    return {
        'kind': 'mine', 'scope': state.world_scope(), 'dim': 'overworld', 'pos': (0, 64, 0),
        'cap': plugs[-1], 'mine_cells': {(0, 64, 0): None, (0, 65, 0): None},
        'work_air': ((0, 64, 0), (0, 65, 0)), 'exit_cells': ((0, 64, 0),),
        'exit_plan': {'seal_cells': list(plugs)}, 'breach_plugs': (), 'entered_at': 0.0,
    }


class SealRecheckTests(unittest.TestCase):
    """封口复核只在受伤、换踩踏点或封口格变化时重读。"""

    def setUp(self):
        self.now = 1000.0
        clock = patch('mcagent.skills.mine_shelter.monotonic', side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        reset = patch('mcagent.skills.mine_shelter._SEAL_READ', None)
        reset.start()
        self.addCleanup(reset.stop)
        self.world = _World()
        self.world.blocks.update({(-1, 64, 0): 'cobblestone', (-1, 65, 0): 'cobblestone'})
        self.addCleanup(self.world.client.session.close)
        self.state = State()
        self.state.set_status(_status())
        self.ex = Executor(self.world.client, self.state, log=lambda *_: None)
        self.info = _sealed_mine(self.state)
        self.state.set_sealed_shelter(self.info)

    def calls(self):
        return sum(self.world.reads.values()), sum(self.world.sections.values())

    def test_reuses_one_reading_per_tread(self):
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        after_first = self.calls()
        self.assertGreater(after_first[1], 0)
        for _ in range(3):
            self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        self.assertEqual(self.calls(), after_first, '同一踩踏点、未受伤时不得重读封口格')

    def test_hurt_forces_a_fresh_reading(self):
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        after_first = self.calls()
        self.state.last_hurt_at = time.monotonic()
        self.state.last_hurt_info = {'type': 'hurt', 'damage': 2}
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        self.assertNotEqual(self.calls(), after_first, '受伤后必须重读封口格')

    def test_new_tread_rechecks(self):
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        after_first = self.calls()
        self.state.st['pos'] = [0.5, 65.0, 0.5]
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        self.assertNotEqual(self.calls(), after_first, '换踩踏点后必须重读封口格')

    def test_breach_plug_extends_the_read_set(self):
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        after_first = self.calls()
        self.world.blocks[(-1, 64, 1)] = 'cobblestone'
        self.info['breach_plugs'] = ((-1, 64, 1),)
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        self.assertEqual(self.world.reads[(-1, 64, 1)], 0, '补封格应随封口快照一起读，不逐格重读')
        self.assertNotEqual(self.calls(), after_first)

    def test_reading_expires_after_the_recheck_window(self):
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        after_first = self.calls()
        self.now += 2.0
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        self.assertEqual(self.calls(), after_first)
        self.now += 8.0
        self.assertTrue(check_mine_seals(self.ex, self.state, self.info))
        self.assertNotEqual(self.calls(), after_first, '超过复核窗口必须重读')

    def test_masked_plugs_are_answerable_from_one_snapshot(self):
        self.world.blocks[(-1, 64, 0)] = 'occluded'
        self.world.blocks[(-1, 65, 0)] = 'occluded'
        self.assertTrue(mine_seals_intact(self.ex, self.info, state=self.state, force=True))
        self.assertEqual(sum(self.world.reads.values()), 0, '封口格整段可见时不得逐格 /get_block')
        self.assertGreaterEqual(sum(self.world.sections.values()), 1)

    def test_masked_cell_fallbacks_reuse_a_sub_second_read(self):
        self.world.blocks[(3, 64, 0)] = 'occluded'  # The section cannot name it; only /get_block can.
        kwargs = dict(dimension='overworld', force=True, reason='test', point_max_age_s=0.35)
        first = shelter_blocks(self.world.client, ((3, 64, 0),), needs_state=_needs_state, **kwargs)
        self.assertEqual(bare(first[(3, 64, 0)].get('name')), 'occluded')
        self.assertEqual(self.world.reads[(3, 64, 0)], 1)
        shelter_blocks(self.world.client, ((3, 64, 0),), needs_state=_needs_state, **kwargs)
        self.assertEqual(self.world.reads[(3, 64, 0)], 1, '同一步内的回退读不得重复逐格请求')

    def test_broken_seal_never_keeps_a_positive_cache(self):
        self.world.blocks[(-1, 65, 0)] = 'air'
        self.assertFalse(mine_seals_intact(self.ex, self.info, state=self.state, force=True))
        self.world.blocks[(-1, 65, 0)] = 'cobblestone'
        self.assertTrue(mine_seals_intact(self.ex, self.info, state=self.state))
        self.world.blocks[(-1, 65, 0)] = 'air'
        self.now += 20.0
        self.assertFalse(check_mine_seals(self.ex, self.state, self.info))
        self.assertTrue(self.state.get_sealed_shelter().get('retreat'))


class LavaReachReadTests(unittest.TestCase):
    """装岩浆前的触达复核只发一次区块段请求，不再逐格 /get_block。"""

    def setUp(self):
        self.world = _World()
        self.world.blocks[(2, 64, 0)] = 'lava'
        self.addCleanup(self.world.client.session.close)
        self.state = State()
        self.state.set_status(_status())
        self.ex = Executor(self.world.client, self.state, log=lambda *_: None)
        self.status = _status()

    def test_one_snapshot_answers_the_whole_sightline(self):
        self.assertTrue(iron_lava._mine_source_in_reach(self.ex, self.status, (2, 64, 0)))
        self.assertEqual(sum(self.world.reads.values()), 0)
        self.assertGreaterEqual(sum(self.world.sections.values()), 1)

    def test_a_wall_still_blocks_the_reach(self):
        self.world.blocks[(1, 64, 0)] = 'stone'
        self.world.blocks[(1, 65, 0)] = 'stone'
        self.assertFalse(iron_lava._mine_source_in_reach(self.ex, self.status, (2, 64, 0)))


class SealedIdlePacingTests(unittest.TestCase):
    """封好的洞里空闲时，监视线程与主线程都放慢到秒级。"""

    def setUp(self):
        self.world = _World()
        self.addCleanup(self.world.client.session.close)
        self.state = State()
        self.state.set_status(_status())
        self.ex = Executor(self.world.client, self.state, log=lambda *_: None)
        self.monitor = SafetyMonitor(self.world.client, self.state, self.ex)

    def test_monitor_slows_inside_a_sealed_mine(self):
        self.state.set_sealed_shelter(_sealed_mine(self.state))
        self.assertTrue(self.monitor._sealed_idle())
        self.assertGreaterEqual(self.monitor.next_interval(), 1.0)

    def test_monitor_returns_to_the_risk_cadence_outside_the_seal(self):
        self.state.set_sealed_shelter(None)
        self.assertFalse(self.monitor._sealed_idle())
        self.assertEqual(self.monitor.next_interval(), self.state.config.poll_risk_s)

    def test_a_running_action_keeps_the_fast_cadence(self):
        self.state.set_sealed_shelter(_sealed_mine(self.state))
        self.ex.active_action = 'move_to'
        try:
            self.assertFalse(self.monitor._sealed_idle())
            self.assertEqual(self.monitor.next_interval(), self.state.config.poll_risk_s)
        finally:
            self.ex.active_action = None

    def test_events_are_polled_every_other_sealed_beat(self):
        self.state.set_sealed_shelter(_sealed_mine(self.state))
        self.state._events_booted = True
        self.monitor._tick_no = 2
        self.assertTrue(self.monitor._poll_events())
        self.monitor._tick_no = 3
        self.assertFalse(self.monitor._poll_events())
        self.state.set_sealed_shelter(None)
        self.assertTrue(self.monitor._poll_events(), '未封口时仍按原节奏取事件')

    def test_main_loop_idle_sleep_slows_inside_the_seal(self):
        self.state.set_sealed_shelter(_sealed_mine(self.state))
        self.assertEqual(loop_engine._sealed_idle_sleep(0.2, self.state), 1.0)
        self.state.set_sealed_shelter(None)
        self.assertEqual(loop_engine._sealed_idle_sleep(0.2, self.state), 0.2)


if __name__ == '__main__':
    unittest.main()
