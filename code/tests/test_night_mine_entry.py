import unittest
from unittest.mock import Mock, patch

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.mine_return import record_mine_trail, recorded_mine_waypoints
from mcagent.skills.mine_shaft import saved_shaft_route
from mcagent.skills.night_mine_entry import NightMineEntry, _UNSAFE_SURFACE
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.registry import make
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_underground_night import MineWorld, actions


class _SurfaceWorld(MineWorld):
    def __init__(self, *, tick=10500):
        super().__init__(y=64)
        self.blocks = {(x, y, z): 'grass_block' if y == 63 else 'stone'
                       for x in range(-3, 43) for y in range(53, 64) for z in range(-3, 4)}
        self.st.update(time_of_day=tick, is_day=tick < 12600)
        self.tools = []

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.tools.append(tool)
        return super().dig(pos, collect=collect, tool=tool, stop_on=stop_on)

    def staircase(self, x, steps=8):
        route = [(x + i, 64 - i, 0) for i in range(steps + 1)]
        for sx, y, z in route[1:]:
            for dy in range(3):
                self.blocks.pop((sx, y + dy, z), None)
        return route


def _recorded(state):
    return [list(map(block_cell, trail)) for trail in recorded_mine_waypoints(state)]


class NightMineEntryTests(unittest.TestCase):
    def test_early_dusk_reuses_saved_mine_via_segmented_approach_and_dry_treads(self):
        world = _SurfaceWorld()
        route = world.staircase(26)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        skill = make('night_mine_entry', {})
        self.assertIsInstance(skill, NightMineEntry)
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)

        writes = actions(world)
        moves = [block_cell(pos) for kind, pos in writes if kind == 'move_to']
        mouth = moves.index(route[0])
        self.assertGreater(mouth, 0)
        self.assertEqual(moves[mouth:], route[:5])
        self.assertFalse(any(kind == 'dig' for kind, _ in writes))
        info = state.get_sealed_shelter()
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual((info['kind'], info['pos']), ('mine', route[4]))
        self.assertIn(route[:5], _recorded(state))
        self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), route)

    def test_reuses_walked_surface_route_without_a_saved_main_shaft(self):
        world = _SurfaceWorld(tick=13200)
        route = world.staircase(7, steps=4)
        ex, state = world.session()
        record_mine_trail(state, [(x + 0.5, y, z + 0.5) for x, y, z in route],
                          scope=state.world_scope(), dry_descent=True, surface_entry=True)
        drive(NightMineEntry(), ex, state)
        self.assertIsNone(memo_for(state).get_mine_shaft())
        self.assertEqual(state.get_sealed_shelter()['pos'], route[-1])
        self.assertFalse(world.dug_with)

    def test_new_eight_step_mine_is_guarded_persisted_and_reopened_at_dawn(self):
        world = _SurfaceWorld(tick=12401)
        world.items['iron_shovel'] = 1
        ex, state = world.session()
        expected = [(i, 64 - i, 0) for i in range(9)]
        world.pick_uses['stone_pickaxe'] = 23  # 21 cuts and exactly two plug removals.
        state.invalidate_inventory()
        steps = drive(NightMineEntry(), ex, state)

        writes = actions(world)
        self.assertEqual([block_cell(pos) for kind, pos in writes if kind == 'move_to'], expected[1:])
        self.assertEqual([tuple(pos) for pos, *_ in world.dug_with], [
            (x, y + dy, z) for x, y, z in expected[1:] for dy in (2, 1, 0) if y + dy < 64
        ])
        self.assertTrue(all(not step['collect'] for step in steps if step['op'] == 'dig'))
        self.assertEqual(world.tools, ['stone_pickaxe'] * 21)
        self.assertEqual(world.pick_uses['stone_pickaxe'], 2)
        self.assertIn(expected, _recorded(state))
        self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), expected)
        self.assertFalse(NightMineEntry().can_start(state))
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual([pos for kind, pos in writes if kind == 'place'], [(7, 57, 0), (7, 58, 0)])

        world.st.update(time_of_day=23500, is_day=True)
        drive(NightShelter(), ex, state)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertIn(expected, _recorded(state))
        self.assertTrue(all(world.get_block(pos)['name'] == 'air' for pos in ((7, 57, 0), (7, 58, 0))))

    def test_new_night_mine_takes_another_direction_to_preserve_camp_apron(self):
        world = _SurfaceWorld()
        apron = (1, 63, 0)
        ex, state = world.session()
        memo_for(state).set_camp((4, 64, 0), shelter_tier=1)

        drive(NightMineEntry(), ex, state)

        self.assertEqual(world.get_block(apron)["name"], "grass_block")
        self.assertTrue(state.is_in_sealed_shelter())
        self.assertEqual(state.get_sealed_shelter()["kind"], "mine")

    def test_far_saved_shaft_does_not_stop_local_excavation_or_get_overwritten(self):
        world = _SurfaceWorld()
        ex, state = world.session()
        distant = [(49 + i, 64 - i, 0) for i in range(19)]
        memo_for(state).set_mine_shaft(distant[0], lowest_pos=distant[-1], route=distant)
        drive(NightMineEntry(), ex, state)
        self.assertEqual(state.get_sealed_shelter()['pos'], (8, 56, 0))
        self.assertEqual(saved_shaft_route(memo_for(state).get_mine_shaft()), distant)
        self.assertIn([(i, 64 - i, 0) for i in range(9)], _recorded(state))

    def test_route_rechecks_water_after_approaching_before_entering(self):
        world = _SurfaceWorld(tick=13500)
        route = world.staircase(4)
        ex, state = world.session()
        memo_for(state).set_mine_shaft(route[0], lowest_pos=route[-1], route=route)

        def flood_after_approach():
            for step in NightMineEntry().run(ex, state):
                if step['op'] == 'move_to' and block_cell(step['pos']) == route[0]:
                    world.blocks[route[1]] = 'water'
                    world.invalidate_block_cache(route[1])
                yield step

        with self.assertRaisesRegex(Replan, '不再干燥'):
            drive(flood_after_approach(), ex)
        self.assertEqual(actions(world), [('move_to', (4.5, 64.0, 0.5))])
        self.assertIsNone(state.get_sealed_shelter())

    def test_short_shaft_seals_above_flooded_layer_without_digging_into_it(self):
        world = _SurfaceWorld(tick=12300)
        for x, y, z in world.blocks:
            if y == 58:
                world.blocks[x, y, z] = 'water'
        ex, state = world.session()
        drive(NightMineEntry(), ex, state)
        info = state.get_sealed_shelter()
        self.assertIsNotNone(info)
        self.assertGreater(info['pos'][1], 59)
        self.assertLess(info['pos'][1], 64)
        self.assertTrue(world.dug_with)
        self.assertTrue(all(world.blocks[p] == 'cobblestone' for p in info['exit_plan']['seal_cells']))
        self.assertTrue(all(cell[1] > 58 for cell, *_ in world.dug_with))
        self.assertEqual(world.blocks[0, 58, 0], 'water')

    def test_short_shaft_without_a_solid_roof_returns_along_verified_treads(self):
        world = _SurfaceWorld(tick=12300)
        for x, y, z in world.blocks:
            if y == 59:
                world.blocks[x, y, z] = 'water'
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, '未确认可封口'):
            drive(NightMineEntry(), ex, state)
        self.assertEqual(block_cell(state.pos), (0, 64, 0))
        self.assertIsNone(state.get_sealed_shelter())
        self.assertTrue(world.dug_with)
        self.assertIsNone(memo_for(state).get_mine_shaft())

    def test_blocked_at_surface_falls_back_to_shelter_without_retrying_same_stair(self):
        world = _SurfaceWorld(tick=13000)
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            world.blocks[x, 62, z] = 'bedrock'
        ex, state = world.session()
        planner = RulePlanner()
        entry = planner.choose(state).skill
        self.assertIsInstance(entry, NightMineEntry)
        with self.assertRaisesRegex(EnvBlocked, '地表四向') as blocked:
            drive(entry, ex, state)
        planner.record_environment_block(entry, blocked.exception, state)
        self.assertEqual(actions(world), [])
        self.assertIsInstance(planner.choose(state).skill, NightShelter)

    def test_unsafe_envelopes_and_spent_pick_do_not_start_a_cut(self):
        for obstacle in ('water', 'lava', 'cave_air', 'gravel', 'pick'):
            with self.subTest(obstacle=obstacle):
                world = _SurfaceWorld()
                if obstacle == 'pick':
                    world.pick_uses['stone_pickaxe'] = 2
                else:
                    for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        world.blocks[x, 62, z] = obstacle
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(NightMineEntry(), ex, state)
                self.assertEqual(actions(world), [])
                self.assertEqual(_recorded(state), [])

    def test_no_safe_direction_backs_off_the_chunk_then_reopens(self):
        world = _SurfaceWorld()
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            world.blocks[x, 62, z] = 'water'
        ex, state = world.session()
        rules = RulePlanner(registry={NightMineEntry.name: NightMineEntry}, ledger=())
        with patch.object(memo_for(state), '_clock', return_value=100.0) as clock:
            skill = rules._try_make(NightMineEntry.name, {}, state)
            self.assertIsNotNone(skill)
            with self.assertRaises(EnvBlocked) as blocked:
                drive(skill, ex, state)
            self.assertEqual(blocked.exception.missing_predicate, 'surface_mine_entry_direction')
            self.assertEqual(blocked.exception.wake_on, 'chunk_moved')
            self.assertEqual(actions(world), [])
            rules.record_environment_block(skill, blocked.exception, state)

            clock.return_value = 159.9
            for x, expected in ((1.5, False), (16.5, True), (0.5, False)):
                world.st['pos'] = [x, 64, 0.5]
                state.set_status(world.status())
                rules.refresh_environment_blocks(state)
                self.assertEqual(rules._try_make(NightMineEntry.name, {}, state) is not None, expected)

            clock.return_value = 160
            rules.refresh_environment_blocks(state)
            self.assertIsNotNone(rules._try_make(NightMineEntry.name, {}, state))

    def test_sparse_sections_fall_back_to_cached_unsafe_blocks(self):
        for y, name, safe_name in ((63, 'water', 'grass_block'), (64, 'dirt', 'air'),
                                   (65, 'dirt', 'air'), (66, 'dirt', 'air')):
            with self.subTest(y=y):
                world = _SurfaceWorld()
                _, state = world.session()
                pos = (0, y, 0)
                cache = voxel_cache_for(state)
                state.terrain_view = Mock()
                with patch.object(cache, '_clock', return_value=100.0) as clock:
                    world.blocks[pos] = name
                    cache.get_block(world, pos, ttl_s=120.0)

                    state.terrain_view.prefetch_names.return_value = {}
                    self.assertEqual(NightMineEntry.blocked(state), _UNSAFE_SURFACE)

                    state.terrain_view.prefetch_names.side_effect = (
                        lambda cells, **_: {pos: safe_name} if pos in cells else {}
                    )
                    self.assertEqual(NightMineEntry.blocked(state), '')

                    state.terrain_view.prefetch_names.side_effect = None
                    clock.return_value += 61.0
                    self.assertEqual(NightMineEntry.blocked(state), '')

    def test_live_surface_failure_cools_only_that_cell_for_thirty_seconds(self):
        for y in (64, 66):
            with self.subTest(y=y):
                world = _SurfaceWorld()
                ex, state = world.session()
                pos = (0, y, 0)
                cache = voxel_cache_for(state)
                world.blocks[pos] = 'dirt'
                self.assertEqual(NightMineEntry.blocked(state), '')

                with patch.object(cache, '_clock', return_value=100.0) as clock:
                    with self.assertRaisesRegex(Replan, _UNSAFE_SURFACE):
                        drive(NightMineEntry(), ex, state)
                    self.assertEqual(actions(world), [])
                    del world.blocks[pos]
                    cache.invalidate(pos)

                    clock.return_value = 129.9
                    self.assertEqual(NightMineEntry.blocked(state), _UNSAFE_SURFACE)
                    world.st['pos'] = [1.5, 64, 0.5]
                    state.set_status(world.status())
                    self.assertEqual(NightMineEntry.blocked(state), '')
                    world.st['pos'] = [0.5, 64, 0.5]
                    state.set_status(world.status())
                    self.assertEqual(NightMineEntry.blocked(state), _UNSAFE_SURFACE)
                    _, fresh_state = world.session()
                    self.assertEqual(NightMineEntry.blocked(fresh_state), '')
                    clock.return_value = 130.0
                    self.assertEqual(NightMineEntry.blocked(state), '')
