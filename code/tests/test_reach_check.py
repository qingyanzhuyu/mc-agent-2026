import math
import unittest
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.starter_skills import GatherWood
from mcagent.runtime import Replan
from mcagent.skills import nav
from mcagent.skills.base import failure, rec
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.reach_check import _step_approach, known_stair_route, move_or_fallback, reach_hint
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import WoodPickupWorld


class ReachCheckTests(unittest.TestCase):
    def test_hint_uses_foot_cells_and_current_water(self):
        world = GridWorld()
        _, state = world.session()
        self.assertEqual(reach_hint(state, (1, 67, 0)), 'too_high')
        self.assertEqual(reach_hint(state, (1, 60, 0)), 'too_low')
        self.assertEqual(reach_hint(state, (1, 64, 0), target_block={'name': 'water'}), 'wet')
        state.set_status({**state.st, 'submerged': True})
        self.assertEqual(reach_hint(state, (1, 64, 0)), 'wet')

    def test_confirmed_cardinal_stair_is_not_flagged_as_high(self):
        world = GridWorld()
        _, state = world.session()
        trail = [(3.5, 67, 0.5), (2.5, 66, 0.5), (1.5, 65, 0.5), state.pos]
        record_mine_trail(state, trail, scope=state.world_scope())
        self.assertEqual(reach_hint(state, trail[0]), "ok")
        self.assertEqual(reach_hint(state, (3.5, 67, 2.5)), "ok")
        self.assertEqual(reach_hint(state, (3.5, 67, 3.5)), "too_high")

    def test_stair_neighbor_must_be_connected_to_the_start(self):
        _, state = GridWorld().session()
        trail = [(4.5, 68, 0.5), (3.5, 67, 0.5), (1.5, 65, 0.5), state.pos]
        record_mine_trail(state, trail, scope=state.world_scope())
        self.assertFalse(known_stair_route(state, (4, 68, 1)))

    def test_deep_furnace_next_to_recorded_stairs_gets_more_hops(self):
        target = (0, 24, 1)
        ex, state = GridWorld(pos=(0.5, 52, 0.5), blocks={target: "furnace"}).session()
        trail = [(i % 2 + 0.5, 52 - i, 0.5) for i in range(29)]
        record_mine_trail(state, trail, scope=state.world_scope())
        self.assertTrue(known_stair_route(state, target))

        def walk_segments(ex, state, dest, *, grade, max_hops, **kwargs):
            self.assertEqual(grade, (-6, 6))
            self.assertGreaterEqual(max_hops, 8)
            # Three good hops only reach Y=43; eight are needed to reach range.
            for i in (3, 6, 9, 12, 16, 20, 24, 28):
                yield rec("move_to", ex.move_to(pos=list(trail[i]), rng=0))
            return state.refresh_status(ex.client, max_age_s=0)

        with patch.object(nav, "move_segmented", side_effect=walk_segments):
            result, _ = self._approach(ex, state, target, rng=2)
        self.assertTrue(result["ok"])
        self.assertEqual(state.pos, list(trail[-1]))

    def test_direct_move_caps_only_non_near_unknown_routes(self):
        stair_trail = [(x + 0.5, 64 + min(x, 3), 0.5) for x in range(10, -1, -1)]
        cases = (
            ("unknown 10.5 blocks", (10.75, 64, 0.5), False, None, 10.0),
            ("known stairs", stair_trail[0], True, None, 24.0),
            ("exactly 6 blocks", (6.25, 64, 0.5), False, None, 24.0),
            ("shorter deadline", (10.75, 64, 0.5), False, 107.0, 7.0),
        )
        for case, target, known, deadline, expected_timeout in cases:
            with self.subTest(case=case):
                ex, state = GridWorld(pos=(0.25, 64, 0.5)).session()
                if known:
                    record_mine_trail(state, stair_trail, scope=state.world_scope())
                with (patch.object(nav, "move_segmented", wraps=nav.move_segmented) as segments,
                      patch("mcagent.skills.reach_check.monotonic", return_value=100.0),
                      patch.object(ex, "move_to", wraps=ex.move_to) as move):
                    result, _ = self._approach(ex, state, target, timeout=24.0, deadline=deadline)

                self.assertTrue(result["ok"], result)
                segments.assert_not_called()
                move.assert_called_once_with(pos=list(target), rng=0, timeout=expected_timeout,
                                             retries=0, stop_on=("hurt", "death"), avoid_recent_stalls=True)

    def test_segment_route_failures_get_one_gateway_move_with_remaining_budget(self):
        target = (28.5, 64, 0.5)
        for error in (
            nav.SegmentedRouteLimit("分段移动耗尽路点或时间预算"),
            nav.SegmentedRouteLimit("分段目标格簇暂不可达"),
        ):
            with self.subTest(error=error):
                ex, state = GridWorld().session()
                now = 10.0

                def blocked(*args, **kwargs):
                    nonlocal now
                    now += 3.0
                    yield from ()
                    raise error

                with (patch.object(nav, "move_segmented", side_effect=blocked),
                      patch("mcagent.skills.reach_check.monotonic", side_effect=lambda: now),
                      patch.object(ex, "move_to", wraps=ex.move_to) as move):
                    result, _ = self._approach(ex, state, target, rng=2, timeout=12.0)
                self.assertTrue(result["ok"])
                move.assert_called_once_with(pos=list(target), rng=2, timeout=9.0,
                                             retries=0, stop_on=("hurt", "death"), avoid_recent_stalls=True)

    def test_distant_uphill_furnace_tries_long_segments_then_gateway(self):
        target = (40, 70, 0)
        start = (40.5 - math.sqrt(40**2 - 6**2), 64, 0.5)
        landing = [39.5, 70, 0.5]
        world = ScriptedWorld(pos=start, blocks={(0, 63, 0): "stone", (39, 69, 0): "stone", target: "furnace"})
        ex, state = world.session()
        self.assertEqual(reach_hint(state, target), "too_high")

        def arrive(world, **_):
            world.st["pos"] = landing
            return {"pos": landing}

        # No observed intermediate foothold; only the lease's opt-in allows a gateway move.
        world.queue("move_to", arrive)
        with patch.object(nav, "move_segmented", wraps=nav.move_segmented) as segments:
            result, events = self._approach(ex, state, target, rng=2, allow_direct_after_segments=True,
                                            prefer_segmented_ascent=True)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pos"], landing)
        segments.assert_called_once()
        self.assertEqual(segments.call_args.kwargs["max_hops"], 12)
        self.assertEqual([move["pos"] for name, move in world.calls if name == "move_to"], [list(target)])
        self.assertEqual(events, [("pathfinder", True, "arrived")])

    def test_segment_failure_does_not_retry_after_deadline_or_hazard(self):
        for hazard in ("deadline", "water", "unsafe_target"):
            with self.subTest(hazard=hazard):
                world = GridWorld()
                ex, state = world.session()
                now = 10.0

                def blocked(*args, deadline, **kwargs):
                    nonlocal now
                    if hazard == "deadline":
                        now = deadline
                    elif hazard == "water":
                        world.st["in_water"] = True
                    else:
                        raise nav.UnsafeSegmentedRoute("分段目标不是干燥落点")
                    yield from ()
                    raise nav.SegmentedRouteLimit("分段移动耗尽路点或时间预算")

                with (patch.object(nav, "move_segmented", side_effect=blocked),
                      patch("mcagent.skills.reach_check.monotonic", side_effect=lambda: now)):
                    result, _ = self._approach(ex, state, (0.5, 36, 0.5), rng=2,
                                               allow_direct_after_segments=hazard == "unsafe_target")
                self.assertFalse(result["ok"])
                self.assertNotIn("move_to", ex.acts)

    def test_recent_stall_keys_cell_origin_and_dimension_and_expires(self):
        world = GridWorld()
        ex, state = world.session()
        with patch.object(world, 'move_to', side_effect=ApiError('stalled', 'stalled_early')) as move, \
                patch('mcagent.runtime.time.monotonic', return_value=100.0) as clock:
            with self.assertRaisesRegex(Replan, 'stalled_early'):
                ex.move_to(pos=[9, 64, -1])
            for clock_value in (100.0, 159.9):
                clock.return_value = clock_value
                with self.assertRaises(Replan) as ctx:
                    ex.move_to(pos=[9.5, 64, -0.5], avoid_recent_stalls=True)
                self.assertEqual(failure(ctx.exception)[0], 'unreachable_recent')
            move.assert_called_once()
            move.side_effect = None
            move.return_value = {}
            state.set_status({**state.st, 'dimension': 'the_nether'})
            ex.move_to(pos=[9, 64, -1], avoid_recent_stalls=True)
            state.set_status({**state.st, 'dimension': 'overworld', 'pos': [4.5, 64, 0.5]})
            ex.move_to(pos=[9, 64, -1], avoid_recent_stalls=True)
            state.set_status({**state.st, 'pos': [0.5, 64, 0.5]})
            clock.return_value = 160.0
            ex.move_to(pos=[9, 64, -1], avoid_recent_stalls=True)
            self.assertEqual(move.call_count, 4)

    def test_changed_terrain_and_emergency_can_reopen_recent_route(self):
        world = GridWorld(blocks={(1, 65, 0): "dirt"})
        ex, _ = world.session()
        dest = [9, 64, 0]
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.move_to(pos=dest)
            with self.assertRaisesRegex(Replan, "unreachable_recent"):
                ex.move_to(pos=dest, avoid_recent_stalls=True)
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.emergency("离开危险格", lambda runner: runner.move_to(pos=dest, avoid_recent_stalls=True))
            self.assertEqual(move.call_count, 2)
            ex.dig([1, 65, 0], collect=False)
            move.side_effect = None
            move.return_value = {"pos": dest}
            self.assertEqual(ex.move_to(pos=dest, avoid_recent_stalls=True)["pos"], dest)
            self.assertEqual(move.call_count, 3)

    def test_ordinary_move_can_retry_with_a_different_range(self):
        world = GridWorld()
        ex, _ = world.session()
        dest = [9, 64, 0]
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")):
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.move_to(pos=dest, rng=0)
        with patch.object(world, "move_to", wraps=world.move_to) as move:
            self.assertEqual(ex.move_to(pos=dest, rng=2)["pos"], dest)
        self.assertEqual(move.call_args.kwargs["rng"], 2)

    def test_cached_pathfinder_miss_still_uses_local_step(self):
        dest = [2.5, 64, 0.5]
        world = GridWorld(blocks={(x, 63, 0): "stone" for x in range(3)})
        ex, state = world.session()
        result = {}

        def step(ex, state, landing, *, max_steps):
            world.st["pos"] = list(landing)
            yield rec("control", pos=landing)
            return True

        def flow():
            result.update((yield from move_or_fallback(ex, state, dest, purpose="scout_island", rng=0)))

        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move, \
                patch("mcagent.skills.reach_check.nav_control.available", return_value=True), \
                patch("mcagent.skills.reach_check.nav_control.control_step_to", side_effect=step):
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.move_to(pos=dest)
            drive(flow(), ex)
        move.assert_called_once()
        self.assertTrue(result["ok"])
        self.assertEqual(state.pos, dest)

    def test_high_log_approaches_dry_base_and_digs_low_to_high(self):
        class HighExposure(WoodPickupWorld):
            def find_blocks(self, types=None, radius=16, limit=20, **kwargs):
                return {'blocks': [{'name': 'birch_log', 'pos': [5, 69, 0]}]}

        blocks = {(5, y, 0): 'birch_log' for y in range(67, 70)}
        blocks.update({(5, 66, 0): 'dirt', (4, 64, 0): 'dirt', (0, 63, 0): 'dirt'})
        world = HighExposure(blocks=blocks, items={'wooden_axe': 1}, pickup_pos=[4.5, 65, 0.5])
        ex, state = world.session()
        drive(GatherWood(count=2), ex, state)
        moves = [tuple(a['pos']) for method, a in world.calls if method == 'move_to']
        digs = [a['pos'] for method, a in world.calls if method == 'dig']
        self.assertEqual([tuple(map(math.floor, p)) for p in moves], [(4, 65, 0), (4, 65, 0)])
        self.assertEqual(digs[:2], [[5, 67, 0], [5, 68, 0]])
        self.assertEqual(state.count("birch_log"), 2)

    def test_builds_confirmed_stairs_and_can_collect_missing_material(self):
        for dirt in (0, 3):
            with self.subTest(dirt=dirt):
                world = GridWorld(blocks={
                    (0, 63, 0): 'stone', (1, 63, 0): 'dirt', (3, 66, 0): 'stone',
                    (0, 64, 1): 'dirt', (0, 65, 1): 'dirt', (3, 65, 0): 'stone',
                    (-1, 65, 0): 'dirt', (-1, 64, 0): 'dirt',
                }, items={'dirt': dirt})
                ex, state = world.session()

                def witnessed_climb(ex, state, direction, **kwargs):
                    x, y, z = map(math.floor, state.pos)
                    dx, dz = direction
                    self.assertIn(world.blocks[x + dx, y, z + dz], {'dirt', 'stone'})
                    point = [x + dx + 0.5, y + 1, z + dz + 0.5]
                    yield rec('control', ex.move_to(pos=point), pos=point)
                    return True

                result = {}

                def flow():
                    result.update((yield from move_or_fallback(ex, state, [3.5, 67, 0.5], purpose='scout_island', rng=0)))

                # Script only the landing receipt; retain real placement planning and guards.
                with patch('mcagent.skills.reach_check.nav_control.available', return_value=True), \
                        patch('mcagent.skills.reach_check.nav_control.control_climb_stair', side_effect=witnessed_climb):
                    drive(flow(), ex)
                self.assertTrue(result['ok'], result)
                self.assertEqual(state.pos, [3.5, 67, 0.5])
                self.assertEqual([a['pos'] for method, a in world.calls if method == 'place'],
                                 [[1, 64, 0], [2, 64, 0], [2, 65, 0]])
                if not dirt:
                    self.assertGreaterEqual(sum(method == 'dig' for method, _ in world.calls), 2)

    def _approach(self, ex, state, target, *, rng=0, **kwargs):
        events, result = [], {}
        ex.on_reach_fallback = events.append

        def flow():
            result.update((yield from move_or_fallback(ex, state, target, purpose="scout_island", rng=rng, **kwargs)))

        drive(flow(), ex)
        return result, [(e["stage"], e["ok"], e["reason"]) for e in events]

    def _stall_first_move(self, world):
        move = world.move_to
        failed = False

        def stalled(*args, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                world.st["on_ground"] = False
                raise ApiError("path_not_found", "脚步结束时还未落地")
            return move(*args, **kwargs)

        return patch.object(world, "move_to", side_effect=stalled)

    def _walk(self, ex, state, landing, **_):
        self.assertIs(state.st["on_ground"], True)
        yield rec("move_to", ex.move_to(pos=list(landing), rng=0))
        return True

    def _climb(self, ex, state, direction, **_):
        x, y, z = map(math.floor, state.pos)
        dx, dz = direction
        return (yield from self._walk(ex, state, (x + dx + 0.5, y + 1, z + dz + 0.5)))

    def test_successful_move_waits_for_landing_before_deciding_arrival(self):
        for landing, arrived in (([3.5, 64, 0.5], True), ([0.5, 64, 0.5], False), (None, False)):
            with self.subTest(landing=landing):
                world = GridWorld(blocks={(x, 63, 0): "stone" for x in range(5)})
                ex, state = world.session()

                def moving(*args, **kwargs):
                    world.st.update(pos=[3.5, 64.3, 0.5], on_ground=False)
                    return {"pos": world.st["pos"]}

                def land(_):
                    if landing is not None:
                        world.st.update(pos=landing, on_ground=True)

                with patch.object(world, "move_to", side_effect=moving), \
                        patch("mcagent.skills.reach_check.sleep", side_effect=land) as wait:
                    result, events = self._approach(ex, state, (4.5, 64, 0.5), rng=2)

                self.assertEqual(ex.acts, ["move_to"])
                self.assertEqual(result["ok"], arrived, result)
                self.assertEqual(events[0], ("pathfinder", arrived, "arrived" if arrived else "position_not_reached"))
                self.assertEqual(wait.call_count, 1 if landing is not None else 2)
                if arrived:
                    self.assertEqual(result["pos"], landing)

    def test_failed_move_lands_then_short_steps_before_one_block_ascent(self):
        blocks = {(x, 63, 0): "stone" for x in range(5)}
        blocks.update({(3, 64, 0): "stone", (4, 64, 0): "stone"})
        world = GridWorld(blocks=blocks)
        ex, state = world.session()

        def walk_flat(ex, state, landing, **kwargs):
            if landing[1] != state.pos[1]:
                return False
            return (yield from self._walk(ex, state, landing, **kwargs))

        # The last short pulse is blocked; the stair-specific fallback still gets its turn.
        with self._stall_first_move(world), \
                patch("mcagent.skills.reach_check.sleep", side_effect=lambda _: world.st.update(on_ground=True)), \
                patch("mcagent.skills.reach_check.nav_control.available", return_value=True), \
                patch("mcagent.skills.reach_check.nav_control.control_step_to", side_effect=walk_flat), \
                patch("mcagent.skills.reach_check.nav_control.control_climb_stair", side_effect=self._climb):
            result, events = self._approach(ex, state, (4.5, 65, 0.5), rng=1)

        self.assertTrue(result["ok"], result)
        self.assertEqual([(stage, ok) for stage, ok, _ in events],
                         [("pathfinder", False), ("step", False), ("ascend", True)])
        self.assertEqual([m["pos"] for name, m in world.calls if name == "move_to"],
                         [[1.5, 64, 0.5], [2.5, 64, 0.5], [3.5, 65, 0.5]])

    def _control_landing(self, pos, *, jump=False):
        def land(world, **keys):
            self.assertTrue(keys["forward"])
            self.assertEqual(bool(keys.get("jump")), jump)
            x, _, z = world.st["pos"]
            heading = math.atan2(x - pos[0], z - pos[2])
            self.assertAlmostEqual(math.cos(keys["yaw"] - heading), 1)
            world.st["pos"] = list(pos)
            return world.status()
        return land

    def test_non_cardinal_one_block_rise_and_drop_take_supported_intermediate_steps(self):
        uphill = {(0, 63 if z < 3 else 64, z): "stone" for z in range(5)}
        downhill = {(x, 63 if x == 0 else 62, 0): "stone" for x in range(4)}
        for blocks, landings, final_jump in (
            (uphill, [(0.5, 64, 1.5), (0.5, 64, 2.5), (0.5, 65, 3.5)], True),
            (downhill, [(1.5, 63, 0.5), (2.5, 63, 0.5)], False),
        ):
            target = landings[-1]
            with self.subTest(target=target):
                world = ScriptedWorld(blocks=blocks)
                world.queue("move_to", ApiError("path_not_found", "寻路未找到台阶"))
                for i, landing in enumerate(landings):
                    world.queue("control", self._control_landing(landing, jump=final_jump and i == len(landings) - 1),
                                {"released": True})

                result, events = self._approach(*world.session(), target)

                self.assertTrue(result["ok"], result)
                self.assertEqual(result["pos"], list(target))
                self.assertEqual(events[-1], ("step", True, "arrived"))
                world.assert_exhausted()

    def test_flat_approach_uses_supported_cardinal_step_when_corridor_has_no_stance(self):
        world = ScriptedWorld(blocks={(0, 63, 0): "stone", (0, 63, 1): "stone"})
        world.queue("move_to", ApiError("path_not_found", "直行没有地板"))
        world.queue("control", self._control_landing((0.5, 64, 1.5)), {"released": True})

        result, events = self._approach(*world.session(), (5.5, 64, 2.5), rng=5.2)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pos"], [0.5, 64, 1.5])
        self.assertEqual(events[-1], ("step", True, "arrived"))
        world.assert_exhausted()

    def test_flat_approach_tries_second_waypoint_after_first_control_stalls(self):
        blocks = {(0, 63, 0): "stone", (1, 63, 0): "stone", (0, 63, 1): "stone"}
        world = ScriptedWorld(blocks=blocks)
        world.queue("move_to", ApiError("path_not_found", "直行受阻"))
        world.queue("control", self._control_to(0.5, 64, 0.5), {"released": True},
                    self._control_landing((0.5, 64, 1.5)), {"released": True})

        result, events = self._approach(*world.session(), (5.5, 64, 2.5), rng=5.2)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pos"], [0.5, 64, 1.5])
        self.assertEqual(events[-1], ("step", True, "arrived"))
        headings = [c["yaw"] for op, c in world.calls if op == "control" and c.get("forward")]
        self.assertAlmostEqual(headings[0], -math.pi / 2)
        self.assertEqual(len(headings), 2)
        world.assert_exhausted()

    def test_flat_approach_stops_after_three_stalled_waypoints(self):
        blocks = {(x, 63, z): "stone" for x in range(-2, 5) for z in range(-2, 5)}
        world = ScriptedWorld(blocks=blocks)
        world.queue("move_to", ApiError("path_not_found", "直行受阻"))
        world.queue("control", *([self._control_to(0.5, 64, 0.5), {"released": True}] * 3))

        result, events = self._approach(*world.session(), (5.5, 64, 2.5), allow_edits=False)

        self.assertFalse(result["ok"])
        self.assertEqual(events[-2], ("step", False, "position_not_reached"))
        world.assert_exhausted()

    def test_step_approach_waits_once_for_dry_landing(self):
        target = (1.5, 64, 0.5)
        for lands in (True, False):
            with self.subTest(lands=lands):
                world = ScriptedWorld(pos=(0.5, 64.2, 0.5), blocks={(x, 63, 0): "stone" for x in range(3)})
                world.st["on_ground"] = False
                ex, state = world.session()
                if lands:
                    world.queue("control", self._control_landing(target), {"released": True})

                def land(delay):
                    self.assertLessEqual(delay, 0.25)
                    if lands and delay >= 0.10:
                        world.st.update(pos=[0.5, 64, 0.5], on_ground=True)

                with patch("mcagent.skills.reach_check.sleep", side_effect=land) as wait:
                    drive(_step_approach(
                        ex, state, target, lambda: state.refresh_status(world, max_age_s=0), False,
                        arrived=lambda st: st["pos"] == list(target), deadline=monotonic() + 10,
                    ), ex)

                wait.assert_called_once()
                self.assertEqual(ex.acts, ["control", "control"] if lands else [])
                if lands:
                    self.assertEqual(state.pos, list(target))
                world.assert_exhausted()

    def test_flat_approach_only_clears_leaves_on_an_editable_dry_landing(self):
        leaf = (0, 65, 1)
        for rejection in (None, "no_edits", "protected", "no_floor", "water", "solid_feet"):
            with self.subTest(rejection=rejection):
                blocks = {(0, 63, 0): "stone", (0, 63, 1): "stone", leaf: "oak_leaves"}
                if rejection == "no_floor":
                    blocks.pop((0, 63, 1))
                if rejection in ("water", "solid_feet"):
                    blocks[(0, 64, 1)] = "water" if rejection == "water" else "stone"
                world = ScriptedWorld(blocks=blocks)
                world.queue("move_to", ApiError("path_not_found", "直行受阻"))
                if rejection is None:
                    world.queue("control", self._control_landing((0.5, 64, 1.5)), {"released": True})
                ex, state = world.session()
                if rejection == "protected":
                    memo_for(state).set_spawn(state.pos)

                result, events = self._approach(ex, state, (5.5, 64, 2.5), rng=5.2,
                                                allow_edits=rejection != "no_edits")

                self.assertEqual(result["ok"], rejection is None, result)
                self.assertEqual([tuple(fields["pos"]) for op, fields in world.calls if op == "dig"],
                                 [leaf] if rejection is None else [])
                if rejection is None:
                    self.assertEqual(events[-1], ("step", True, "arrived"))
                world.assert_exhausted()

    def test_solid_target_accepts_other_side_in_original_range_only_if_reached(self):
        blocks = {(0, 65, 1): "stone", (1, 64, 1): "stone", (2, 63, -1): "stone",
                  (2, 64, 0): "crafting_table"}
        for allowed in (True, False):
            with self.subTest(allowed=allowed):
                world = ScriptedWorld(pos=(0.5, 66, 1.5), blocks=blocks)
                world.queue("move_to", ApiError("target_solid", "工作台不能站立"))
                landing = (1.5, 65, 1.5)
                world.queue("control", self._control_landing(landing), {"released": True})

                result, events = self._approach(*world.session(), (2, 64, 0), rng=2,
                                                reached=lambda st: allowed and st["pos"] == list(landing))

                self.assertEqual(result["ok"], allowed, result)
                self.assertEqual([ok for stage, ok, _ in events if stage == "descend"], [allowed])
                world.assert_exhausted()

    def _control_to(self, *pos):
        def reply(world, **_):
            world.st["pos"] = list(pos)
            return {"pos": list(pos)}
        return reply

    def test_ascent_clears_soft_obstacles_and_finishes_at_target_height(self):
        world = ScriptedWorld(blocks={
            (0, 63, 0): "stone", (1, 64, 0): "stone", (2, 64, 0): "stone",
            (2, 65, 0): "stone", (3, 65, 0): "stone", (4, 65, 0): "stone",
            (0, 66, 0): "mangrove_leaves", (1, 65, 0): "mangrove_leaves", (1, 66, 0): "vine",
        })
        world.queue("move_to", ApiError("path_not_found", "无法寻路到高处"))
        world.queue("control", self._control_to(1.5, 65, 0.5), {"released": True},
                    self._control_to(2.5, 66, 0.5), {"released": True},
                    self._control_to(3.5, 66, 0.5), {"released": True})
        ex, state = world.session()

        result, events = self._approach(ex, state, (3.5, 66, 0.5), allow_edits=True)

        world.assert_exhausted()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pos"], [3.5, 66, 0.5])
        self.assertEqual(events[-1], ("ascend", True, "arrived"))
        self.assertEqual([p["pos"] for name, p in world.calls if name == "dig"],
                         [[0, 66, 0], [1, 65, 0], [1, 66, 0]])
        self.assertEqual([name for name, _ in world.calls if name in ("dig", "control")][:4],
                         ["dig", "dig", "dig", "control"])
        self.assertEqual([c.get("jump", False) for name, c in world.calls if name == "control" and c.get("forward")],
                         [True, True, False])

    def test_ascent_does_not_cut_without_permission_or_under_unsafe_roof(self):
        for guard in ("edits_disabled", "spawn", "gravel"):
            with self.subTest(guard=guard):
                world = ScriptedWorld(blocks={
                    (0, 63, 0): "stone", (1, 64, 0): "stone",
                    (1, 65, 0): "mangrove_leaves", (1, 66, 0): "vine",
                })
                world.queue("move_to", ApiError("path_not_found", "无法寻路到高处"))
                if guard == "gravel":
                    world.blocks[1, 67, 0] = "gravel"
                ex, state = world.session()
                if guard == "spawn":
                    memo_for(state).set_spawn(state.pos)

                result, _ = self._approach(ex, state, (2.5, 66, 0.5), allow_edits=guard != "edits_disabled")

                self.assertFalse(result["ok"], result)
                self.assertNotIn("dig", ex.acts)
                self.assertNotIn("control", ex.acts)

    def test_ascent_tries_another_natural_stair_after_a_failed_jump(self):
        world = ScriptedWorld(blocks={
            (0, 63, 0): "stone", (0, 64, 1): "stone", (0, 64, 2): "stone",
            (1, 64, 0): "stone", (2, 64, 0): "stone",
            (1, 65, 1): "stone", (1, 65, 2): "stone",
        })
        world.queue("move_to", ApiError("path_not_found", "无法寻路到高处"))
        world.queue("control", {"pos": [0.5, 64, 0.5]}, {"released": True},
                    self._control_to(1.5, 65, 0.5), {"released": True},
                    self._control_to(1.5, 66, 1.5), {"released": True})
        ex, state = world.session()

        result, events = self._approach(ex, state, (1.5, 66, 1.5), allow_edits=False)

        world.assert_exhausted()
        self.assertTrue(result["ok"], result)
        self.assertEqual(events[-1], ("ascend", True, "arrived"))
        turns = [abs(c["yaw"]) for name, c in world.calls if name == "control" and c.get("jump")]
        self.assertEqual(turns, [math.pi, math.pi / 2, math.pi])

    def test_ascent_walks_one_flat_cell_between_rises(self):
        for rejected_rise in (False, True):
            with self.subTest(rejected_rise=rejected_rise):
                blocks = {
                    (0, 63, 0): "stone", (1, 64, 0): "stone", (2, 64, 0): "stone",
                    (2, 65, 1): "stone", (2, 65, 2): "stone",
                }
                if rejected_rise:
                    blocks.update({(1, 65, 1): "stone", (1, 65, 2): "stone"})
                world = ScriptedWorld(blocks=blocks)
                world.queue("move_to", ApiError("path_not_found", "无法寻路到高处"))
                world.queue("control", self._control_landing((1.5, 65, 0.5), jump=True), {"released": True})
                if rejected_rise:
                    world.queue("control", self._control_to(1.5, 65, 0.5), {"released": True})
                world.queue("control", self._control_landing((2.5, 65, 0.5)), {"released": True},
                            self._control_landing((2.5, 66, 1.5), jump=True), {"released": True})

                result, events = self._approach(*world.session(), (2.5, 66, 1.5), allow_edits=False)

                world.assert_exhausted()
                self.assertTrue(result["ok"], result)
                self.assertEqual(events[-1], ("ascend", True, "arrived"))

    def test_ascent_tries_second_flat_cell_when_first_sweep_hits_riser_corner(self):
        world = ScriptedWorld(blocks={
            (0, 63, 0): "stone", (1, 64, 0): "stone", (2, 64, 0): "stone",
            (1, 64, 1): "stone", (2, 65, 1): "stone", (2, 65, 2): "stone",
        })
        world.queue("move_to", ApiError("path_not_found", "无法寻路到高处"))
        world.queue("control", self._control_landing((1.8, 65, 0.5), jump=True), {"released": True},
                    self._control_landing((2.5, 65, 0.5)), {"released": True},
                    self._control_landing((2.5, 66, 1.5), jump=True), {"released": True})

        result, events = self._approach(*world.session(), (2.5, 66, 1.5), allow_edits=False)

        world.assert_exhausted()
        self.assertTrue(result["ok"], result)
        self.assertEqual(events[-1], ("ascend", True, "arrived"))

    def test_ascent_stops_after_two_flat_transitions(self):
        blocks = {(0, 63, 0): "stone", (5, 65, 0): "stone", (6, 65, 0): "stone"}
        blocks.update({(x, 64, 0): "stone" for x in range(1, 5)})
        world = ScriptedWorld(blocks=blocks)
        world.queue("move_to", ApiError("path_not_found", "无法寻路到高处"))
        for x in (1.5, 2.5, 3.5):
            world.queue("control", self._control_to(x, 65, 0.5), {"released": True})

        result, events = self._approach(*world.session(), (5.5, 66, 0.5), allow_edits=False)

        world.assert_exhausted()
        self.assertFalse(result["ok"], result)
        self.assertEqual(world.st["pos"], [3.5, 65, 0.5])
        self.assertIn(("ascend", False, "position_not_reached"), events)

    def test_ascent_at_target_height_steps_into_arrival_range_from_3_8_blocks(self):
        blocks = {(0, 63, 0): "stone", (1, 64, 0): "stone", (2, 64, 0): "stone"}
        blocks.update({(x, 65, 0): "stone" for x in range(2, 7)})
        world = ScriptedWorld(blocks=blocks)
        world.queue("move_to", ApiError("path_not_found", "无法寻路到高处"))
        final = (3.5, 66, 0.5)
        world.queue("control", self._control_landing((1.5, 65, 0.5), jump=True), {"released": True},
                    self._control_landing((2.4, 66, 0.5), jump=True), {"released": True},
                    self._control_landing(final), {"released": True})

        result, events = self._approach(*world.session(), (6.2, 66, 0.5), rng=3, allow_edits=False,
                                        reached=lambda st: st["pos"] == list(final))

        world.assert_exhausted()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pos"], list(final))
        self.assertEqual(events[-1], ("ascend", True, "arrived"))

    def test_shallow_descent_after_failed_move_walks_supported_detour_before_mining(self):
        for drop in (2, 3):
            with self.subTest(drop=drop):
                world = GridWorld(blocks={
                    (0, 63, 0): "stone", (1, 63, 0): "stone", (1, 62, 0): "stone", (1, 64, 0): "stone",
                    (0, 63, 1): "stone", (1, 62, 1): "stone", (2, 61, 1): "stone",
                    (3, 63 - drop, 1): "stone", (3, 63 - drop, 0): "stone",
                }, items={"stone_pickaxe": 1})
                ex, state = world.session()
                target = (3.5, 64 - drop, 0.5)
                with self._stall_first_move(world), \
                        patch("mcagent.skills.reach_check.sleep", side_effect=lambda _: world.st.update(on_ground=True)), \
                        patch("mcagent.skills.reach_check.nav_control.control_step_to", side_effect=self._walk):
                    result, events = self._approach(ex, state, target)

                self.assertTrue(result["ok"], result)
                self.assertEqual(events[-1], ("descend", True, "arrived"))
                self.assertNotIn("dig", ex.acts)
                self.assertEqual([m["pos"] for name, m in world.calls if name == "move_to"][0], [0.5, 64, 1.5])
                self.assertEqual(state.pos, list(target))

    def test_near_four_block_rise_uses_local_climb(self):
        blocks = {(x, 63, 0): "stone" for x in range(5)}
        blocks.update({(x, 59 + x, 0): "stone" for x in range(5, 9)})
        ex, state = GridWorld(blocks=blocks).session()
        target = (8.5, 68, 0.5)
        with (patch("mcagent.skills.reach_check.nav_control.available", return_value=True),
              patch("mcagent.skills.reach_check.nav_control.control_climb_stair", side_effect=self._climb)):
            result, events = self._approach(ex, state, target, allow_edits=False)

        self.assertTrue(result["ok"], result)
        self.assertEqual(result["pos"], list(target))
        self.assertEqual(events, [("pathfinder", False, "too_high"), ("climb_approach", True, "climb_range"),
                                  ("ascend", True, "arrived")])

    def test_distant_high_target_lands_then_approaches_on_a_safe_hop_before_climbing(self):
        blocks = {(x, 63, 0): "stone" for x in range(5)}
        blocks.update({(5, 64, 0): "stone", (6, 65, 0): "stone", (7, 66, 0): "stone"})
        world = GridWorld(blocks=blocks)
        world.st["on_ground"] = False
        ex, state = world.session()
        target = (7.5, 67, 0.5)
        with patch("mcagent.skills.reach_check.sleep", side_effect=lambda _: world.st.update(on_ground=True)), \
                patch("mcagent.skills.reach_check.nav_control.available", return_value=True), \
                patch("mcagent.skills.reach_check.nav_control.control_climb_stair", side_effect=self._climb):
            result, events = self._approach(ex, state, target)

        self.assertTrue(result["ok"], result)
        self.assertEqual([(stage, ok) for stage, ok, _ in events],
                         [("pathfinder", False), ("climb_approach", True), ("ascend", True)])
        first = next(a["pos"] for method, a in world.calls if method == "move_to")
        self.assertLess(first[1], target[1])
        self.assertEqual(state.pos, list(target))

    def test_climb_approach_without_segment_waypoint_uses_short_step_before_ascending(self):
        blocks = {(x, y, 0): "stone" for x in range(1, 9) for y in range(63, 63 + x)}
        blocks[0, 63, 0] = "stone"
        world = ScriptedWorld(blocks=blocks)
        world.queue("control", self._control_to(1.5, 64, 0.5), {"released": True})
        for x in range(2, 8):
            world.queue("control", self._control_to(x + 0.5, 63 + x, 0.5), {"released": True})
        ex, state = world.session()

        def no_waypoint(*args, grade, **kwargs):
            self.assertEqual(grade, (-3, 2))
            yield from ()
            raise nav.NoObservedWaypoint("分段无路点")

        with patch.object(nav, "move_segmented", side_effect=no_waypoint):
            result, events = self._approach(ex, state, (7.5, 70, 0.5), allow_edits=False)

        world.assert_exhausted()
        self.assertTrue(result["ok"], result)
        self.assertEqual(events[-2:], [("climb_approach", True, "climb_range"), ("ascend", True, "arrived")])
        self.assertEqual(result["pos"], [7.5, 70, 0.5])
        self.assertEqual([c.get("jump", False) for name, c in world.calls if name == "control" and c.get("forward")],
                         [False, True, True, True, True, True, True])

    def test_ascent_waits_for_landing_after_climb_approach(self):
        blocks = {(x, y, 0): "stone" for x in range(7) for y in range(63, 64 + x)}
        blocks[-1, 63, 0] = "stone"
        world = GridWorld(pos=(-0.5, 64, 0.5), blocks=blocks)
        ex, state = world.session()
        events = []
        result = {}

        def on_fallback(event):
            events.append((event["stage"], event["ok"]))
            if event["stage"] == "climb_approach":
                world.st["on_ground"] = False

        def flow():
            result.update((yield from move_or_fallback(
                ex, state, (6.5, 70, 0.5), purpose="scout_island", rng=0, allow_edits=False,
            )))

        ex.on_reach_fallback = on_fallback
        with patch("mcagent.skills.reach_check.sleep", side_effect=lambda _: world.st.update(on_ground=True)), \
                patch("mcagent.skills.reach_check.nav_control.available", return_value=True), \
                patch("mcagent.skills.reach_check.nav_control.control_climb_stair", side_effect=self._climb):
            drive(flow(), ex)

        self.assertTrue(result["ok"], result)
        self.assertEqual(events[-2:], [("climb_approach", True), ("ascend", True)])

    def test_climb_approach_can_ascend_inside_wider_range_without_a_short_waypoint(self):
        blocks = {(x, y, 0): "stone" for x in range(7) for y in range(63, 64 + x)}
        blocks[7, 69, 0] = "stone"
        world = ScriptedWorld(blocks=blocks)
        for x in range(1, 7):
            world.queue("control", self._control_to(x + 0.5, 64 + x, 0.5), {"released": True})
        world.queue("control", self._control_to(7.5, 70, 0.5), {"released": True})
        ex, state = world.session()
        with (patch.object(nav, "move_segmented", side_effect=nav.NoObservedWaypoint("分段无路点")),
              patch.object(nav, "_stand_waypoint", return_value=None)):
            result, events = self._approach(ex, state, (7.5, 70, 0.5), allow_edits=False)

        world.assert_exhausted()
        self.assertTrue(result["ok"], result)
        self.assertEqual(events[-2:], [("climb_approach", False, "分段无路点"), ("ascend", True, "arrived")])
        self.assertEqual(result["pos"], [7.5, 70, 0.5])

    def test_far_climb_does_not_move_without_an_observed_approach_stance(self):
        ex, state = GridWorld(blocks={(0, 63, 0): "stone"}).session()
        with patch("mcagent.skills.reach_check.nav_control.available", return_value=True):
            result, events = self._approach(ex, state, (8.5, 67, 0.5))

        self.assertFalse(result["ok"], result)
        self.assertEqual(ex.acts, [])
        self.assertEqual([(stage, ok) for stage, ok, _ in events],
                         [("pathfinder", False), ("climb_approach", False), ("unreachable", False)])

    def test_near_high_target_approaches_over_observed_slope(self):
        world = GridWorld(blocks={
            (0, 63, 0): "stone", (5, 65, 0): "stone", (6, 67, 1): "stone",
            (5, 69, 0): "stone", (6, 71, 0): "stone",
        })
        ex, state = world.session()

        result, events = self._approach(ex, state, (6.5, 72, 0.5), rng=2.25)

        self.assertTrue(result["ok"], result)
        self.assertEqual(events, [("pathfinder", True, "arrived")])
        self.assertEqual([m["pos"] for name, m in world.calls if name == "move_to"],
                         [[5.5, 66, 0.5], [6.5, 68, 1.5], [5.5, 70, 0.5]])

    def test_near_deep_target_descends_at_most_six_steps_without_a_segment_waypoint(self):
        stairs = [(0, 63, 1), (0, 62, 2), (1, 61, 2), (2, 60, 2),
                  (3, 59, 2), (4, 58, 2), (4, 57, 1), (4, 56, 0)]
        blocks = {(x, y - 1, z): "stone" for x, y, z in stairs}
        blocks[0, 63, 0] = "stone"
        world = GridWorld(blocks=blocks)
        ex, state = world.session()

        with patch("mcagent.skills.reach_check.nav_control.control_step_to", side_effect=self._walk):
            result, events = self._approach(ex, state, (4.9, 56, 0.5))

        self.assertFalse(result["ok"], result)
        self.assertEqual([(stage, ok) for stage, ok, _ in events],
                         [("pathfinder", False), ("descend", False), ("unreachable", False)])
        self.assertIn("无已观察到的安全短跳落点", events[0][2])
        self.assertEqual([m["pos"] for name, m in world.calls if name == "move_to"],
                         [[x + 0.5, y, z + 0.5] for x, y, z in stairs[:6]])

    def test_five_block_descent_uses_supported_mine_steps(self):
        world = GridWorld(blocks={(x, y, 0): 'stone' for x in range(6) for y in range(57, 64)},
                          items={'stone_pickaxe': 1})
        for y in range(59, 64):
            world.blocks.pop((5, y, 0))
        ex, state = world.session()
        result = {}

        def flow():
            result.update((yield from move_or_fallback(ex, state, [5.5, 59, 0.5], purpose='scout_island', rng=0)))

        drive(flow(), ex)
        self.assertTrue(result['ok'], result)
        heights = [m['pos'][1] for name, m in world.calls if name == 'move_to']
        self.assertEqual(heights[-5:], [63, 62, 61, 60, 59])
        self.assertTrue(all(y == 64 for y in heights[:-5]))

    def test_water_dispatch_and_dry_failure_do_not_emit_long_move(self):
        world = GridWorld()
        world.st['in_water'] = True
        ex, state = world.session()
        events = []
        ex.on_reach_fallback = events.append
        result = {}

        def flow():
            result.update((yield from move_or_fallback(ex, state, [25, 64, 0], purpose='gather_wood')))

        with patch('mcagent.skills.reach_check.escape_water_to_shore', return_value=iter(())) as escape:
            drive(flow(), ex)
        escape.assert_called_once()
        self.assertFalse(result['ok'])
        self.assertEqual([s['stage'] for s in events], ['shore', 'unreachable'])
        self.assertFalse(any(name == 'move_to' for name, _ in world.calls))

    def test_water_destination_and_spawn_protection_do_not_start_terrain_edits(self):
        for target in ((2.5, 64, 0.5), (3.5, 67, 0.5)):
            with self.subTest(target=target):
                world = ScriptedWorld(blocks={
                    (0, 63, 0): "stone", (1, 63, 0): "stone", (2, 64, 0): "water", (3, 66, 0): "stone",
                }, items={"dirt": 6})
                if target[1] > 64:
                    world.queue("control", self._control_landing((1.5, 64, 0.5)), {"released": True})
                ex, state = world.session()
                memo_for(state).set_spawn(state.pos)
                result, _ = self._approach(ex, state, target)
                world.assert_exhausted()
                self.assertFalse(result["ok"], result)
                self.assertEqual(ex.acts, ["control", "control"] if target[1] > 64 else [])
