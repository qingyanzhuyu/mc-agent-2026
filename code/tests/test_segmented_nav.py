"""Offline route scenarios: assert outgoing hops, not simulated pathfinding."""
import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import EnvBlocked, Replan, _EarlyMoveStall
from mcagent.skills import nav
from mcagent.skills.iron import SmeltIron, _OreExclusions
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.mine_shaft import navigate_to_shaft
from mcagent.skills.mining import mine_step
from mcagent.skills.sightline import block_cell
from mcagent.skills.spawn_shelter import _approach_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import VoxelCache
from mcagent.skills.world_memo import memo_for


class RouteWorld(GridWorld):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.st['dimension'] = 'overworld'
        self.hops = []
        self.error = None
        self.no_progress = False

    def find_blocks(self, *, types, radius, limit):
        blocks = [dict(name=name, pos=list(cell)) for cell, name in self.blocks.items()
                  if name in types and math.dist(cell, self.st['pos']) <= radius]
        return {'blocks': blocks[:limit]}

    def move_to(self, *args, pos=None, rng=1, timeout=None, **kwargs):
        self.hops.append((tuple(self.st['pos']), tuple(pos), rng, timeout))
        if self.error:
            raise ApiError(self.error, 'injected navigation failure')
        if self.no_progress:
            return {'pos': list(self.st['pos'])}
        result = super().move_to(*args, pos=pos, rng=rng, timeout=timeout, **kwargs)
        if self.blocks.get((math.floor(pos[0]), math.floor(pos[1]) - 1, math.floor(pos[2]))) in ('stone', 'dirt'):
            self.st.update(in_water=False, submerged=False)
        return result


class SegmentedNavTests(unittest.TestCase):
    def test_downhill_route_uses_observed_flat_and_stair_landings_with_bounded_requests(self):
        ground = {(x, 64 - x // 2 - 1, 0): 'stone' for x in range(25)}
        world = RouteWorld(blocks=ground)
        ex, state = world.session()
        drive(nav.move_segmented(ex, state, (24, 52, 0), rng=0, hop_timeout=30), ex)
        self.assertEqual(block_cell(state.pos), (24, 52, 0))
        self.assertGreater(len(world.hops), 1)
        self.assertTrue(all(math.dist(start, end) <= 10 and abs(start[1] - end[1]) <= 6
                            and timeout == 12 and ground.get((math.floor(end[0]), end[1] - 1, 0)) == 'stone'
                            for start, end, _, timeout in world.hops))

    def test_deadline_budget_is_checked_after_waypoint_observation(self):
        for budget in (1.99, 2.0):
            with self.subTest(budget=budget):
                world = RouteWorld(blocks={(6, 63, 0): 'stone'})
                ex, state = world.session()
                with patch.object(nav, "monotonic", side_effect=[99, 100]):
                    route = nav.move_segmented(ex, state, (6, 64, 0), rng=0, deadline=100 + budget)
                    if budget < 2:
                        with self.assertRaises(nav.SegmentedRouteLimit):
                            drive(route, ex)
                        self.assertEqual(world.hops, [])
                    else:
                        drive(route, ex)
                        self.assertEqual([hop[3] for hop in world.hops], [2.0])

    def test_no_supported_waypoint_means_no_long_request(self):
        world = RouteWorld(blocks={(24, 63, 0): 'stone'})
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(nav.move_segmented(ex, state, (24, 64, 0), rng=0), ex)
        self.assertFalse(world.hops)

    def test_timeout_and_stall_blacklist_neighboring_cells_until_180_seconds(self):
        for error in ('timeout', 'stalled', None):
            with self.subTest(error=error):
                now = [10.0]
                cache = VoxelCache(clock=lambda: now[0])
                world = RouteWorld(blocks={(x, 63, 0): 'stone' for x in (-6, -5)})
                world.error = error
                world.no_progress = error is None
                ex, state = world.session()
                with patch.object(nav, 'voxel_cache_for', return_value=cache):
                    with self.assertRaises(Replan):
                        drive(nav.move_segmented(ex, state, (-6, 64, 0), rng=0), ex)
                    self.assertEqual(len(world.hops), 1)
                    world.error = None
                    world.no_progress = False
                    now[0] += 179.9
                    with self.assertRaises(Replan):
                        drive(nav.move_segmented(ex, state, (-5, 64, 0), rng=0), ex)
                    self.assertEqual(len(world.hops), 1)
                    now[0] += 0.1
                    drive(nav.move_segmented(ex, state, (-5, 64, 0), rng=0), ex)
                    self.assertEqual(block_cell(state.pos), (-5, 64, 0))

    def test_preempted_hop_does_not_poison_route(self):
        world = RouteWorld(blocks={(6, 63, 0): 'stone'})
        ex, state = world.session()
        world.error = 'interrupted'
        with self.assertRaises(Replan):
            drive(nav.move_segmented(ex, state, (6, 64, 0), rng=0), ex)
        world.error = None
        drive(nav.move_segmented(ex, state, (6, 64, 0), rng=0), ex)
        self.assertEqual(block_cell(state.pos), (6, 64, 0))

    def test_wet_start_takes_nearest_verified_dry_shore_before_continuing(self):
        ground = {(x, 63, 0): 'stone' for x in range(4, 22)}
        ground.update({(1, 63, 0): 'stone', (1, 64, 0): 'water',
                       (2, 63, 0): 'dirt', (2, 65, 0): 'stone_slab', (3, 62, 0): 'stone'})
        world = RouteWorld(blocks=ground)
        world.st.update(in_water=False, submerged=True)
        ex, state = world.session()
        drive(nav.move_segmented(ex, state, (21, 64, 0), rng=0), ex)
        self.assertEqual(block_cell(world.hops[0][1]), (4, 64, 0))
        self.assertLessEqual(math.dist(*world.hops[0][:2]), 8)
        self.assertFalse(state.st['submerged'])
        self.assertEqual(block_cell(state.pos), (21, 64, 0))

    def test_wet_iron_prospect_gets_to_shore_before_evaluating_dry_mining(self):
        world = RouteWorld(blocks={(3, 63, 0): 'stone', (3, 63, 1): 'stone'}, items={'stone_pickaxe': 1})
        world.st.update(in_water=True)
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as blocked:
            drive(SmeltIron(count=1)._prospect(ex, state, _OreExclusions(), in_reach_only=False), ex)
        self.assertEqual(blocked.exception.missing_predicate, 'exposed_iron')
        self.assertEqual(block_cell(state.pos), (3, 64, 0))
        self.assertFalse(state.st['in_water'])

    def test_no_shore_in_range_blocks_long_wet_move(self):
        world = RouteWorld(blocks={(9, 63, 0): 'dirt'})
        world.st.update(in_water=True)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(nav.move_segmented(ex, state, (9, 64, 0), rng=0), ex)
        self.assertFalse(world.hops)

    def test_already_cut_mine_step_bounds_local_move_in_dry_ground(self):
        world = RouteWorld(blocks={(0, 63, 0): 'stone', (1, 62, 0): 'stone'})
        ex, state = world.session()
        drive(mine_step(ex, state, (1, 63, 0)), ex)
        self.assertEqual(block_cell(state.pos), (1, 63, 0))
        self.assertEqual(world.hops[0][3], 12.0)

    def test_shaft_enters_then_follows_turns_and_does_not_guess_missing_links(self):
        trail = [(x, 64 - x, 0) for x in range(7)] + [(6, 58 - z, z) for z in range(1, 9)]
        for gap in (False, True):
            with self.subTest(gap=gap):
                start = (-17.5, 64, 0.5)
                ground = {(x, 63, 0): 'stone' for x in range(-18, 1)}
                ground.update({(x, y - 1, z): 'stone' for x, y, z in trail})
                world = RouteWorld(pos=start, blocks=ground)
                ex, state = world.session()
                memo_for(state).set_mine_shaft(trail[0], lowest_y=50, lowest_pos=trail[-1], heading=(1, 0))
                records = [trail[:7], trail[7:]] if gap else [trail[:7], trail[6:]]
                for record in records:
                    record_mine_trail(state, record, scope=state.world_scope())
                drive(navigate_to_shaft(ex, state, target_y=50), ex)
                cells = [block_cell(hop[1]) for hop in world.hops]
                self.assertLess(cells.index(trail[0]), cells.index(trail[6]))
                self.assertEqual(block_cell(state.pos), trail[6] if gap else trail[-1])
                self.assertTrue(all(math.dist(a, b) <= 8 and abs(a[1] - b[1]) <= 6
                                    for a, b, _, _ in world.hops[cells.index(trail[0]) + 1:]))
                self.assertTrue(all(c in trail for c in cells[cells.index(trail[0]) + 1:]))

    def test_shaft_reports_blocked_entrance_but_hands_off_an_in_shaft_failure(self):
        entry, inside, turn = (0, 64, 0), (1, 63, 0), (1, 62, 1)
        for start, target in (((-4.5, 64, 0.5), entry), ((1.5, 63, 0.5), turn)):
            with self.subTest(start=start):
                world = RouteWorld(pos=start, blocks={(x, y - 1, z): 'stone' for x, y, z in (entry, inside, turn)})
                ex, state = world.session()
                memo_for(state).set_mine_shaft(entry, lowest_y=turn[1], lowest_pos=turn, heading=(1, 0))
                record_mine_trail(state, (entry, inside, turn), scope=state.world_scope())
                world.error = 'path_not_found'
                flow = navigate_to_shaft(ex, state, target_y=50)
                if target == entry:
                    with self.assertRaises(nav.NavRouteBlocked):
                        drive(flow, ex)
                else:
                    records = drive(flow, ex)
                    self.assertEqual(records[-1]['op'], 'shaft_nav_fallback')
                    self.assertEqual(records[-1]['pos'], list(turn))
                self.assertEqual([block_cell(hop[1]) for hop in world.hops], [target])

    def test_iron_ore_approach_early_stall_skips_the_target_cluster_on_redispatch(self):
        ore = {(x, 64, 0): 'iron_ore' for x in (6, 7, 9)}
        for y in (64, 63):
            with self.subTest(y=y):
                world = RouteWorld(blocks=ore, items={'stone_pickaxe': 1})
                ex, state = world.session()
                with patch.object(world, 'move_to', side_effect=_EarlyMoveStall({})) as move:
                    with self.assertRaisesRegex(Replan, '^stalled_early$'):
                        drive(SmeltIron(count=1)._collect(ex, state), ex)
                    world.st['pos'][1] = y
                    if y == 64:
                        with self.assertRaises(EnvBlocked) as blocked:
                            drive(SmeltIron(count=1)._collect(ex, state), ex)
                        self.assertEqual(blocked.exception.wake_on, 'chunk_moved')
                    else:
                        with self.assertRaisesRegex(Replan, '^stalled_early$'):
                            drive(SmeltIron(count=1)._collect(ex, state), ex)
                self.assertEqual([block_cell(call.kwargs['pos']) for call in move.call_args_list],
                                 [(6, 64, 0), (9, 64, 0)])

    def test_shelter_approach_segments_far_site(self):
        world = RouteWorld(blocks={(x, 63, 0): 'stone' for x in range(25)})
        ex, state = world.session()
        drive(_approach_cell(ex, state, (24, 64, 0)), ex)
        self.assertLessEqual(math.dist(state.pos, (24.5, 64, 0.5)), 2)
        self.assertGreater(len(world.hops), 1)
        self.assertTrue(all(math.dist(a, b) <= 10 and timeout <= 12 for a, b, _, timeout in world.hops))
