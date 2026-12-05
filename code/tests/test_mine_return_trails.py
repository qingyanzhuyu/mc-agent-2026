"""Offline regressions for session-scoped mine trails and first-failure fallback."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.runtime import Replan
from mcagent.skills.mine_return import has_return_mine_trail, record_mine_trail, return_to_surface_from_mine
from mcagent.skills.sightline import block_cell
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for

TRAIL = ((0.5, 64.0, 0.5), (0.5, 56.0, 0.5), (0.5, 48.0, 0.5))


class _ReturnWorld(GridWorld):
    def __init__(self, *, blocked_code=None, blocks=None):
        super().__init__(pos=(4.5, 47.0, 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        self.st["dimension"] = "overworld"
        self.blocked_code = blocked_code
        self.moves = []

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        self.moves.append((tuple(pos), timeout))
        if self.blocked_code and tuple(pos) == TRAIL[-1]:
            raise ApiError(self.blocked_code, "blocked trail")
        return super().move_to(x, z, y, entity_id, rng, pos, timeout=timeout, stop_on=stop_on)


class MineReturnTrailsTests(unittest.TestCase):
    def test_invalidated_trail_stays_gone_even_at_original_stance(self):
        for change in ("death", "far", "above_tail", "dimension_round_trip"):
            with self.subTest(change=change):
                world = _ReturnWorld()
                ex, state = world.session()
                start = world.st["pos"][:]
                record_mine_trail(state, TRAIL, scope=state.world_scope())
                if change == "death":
                    # Auto-respawn can leave alive=True in both status samples (§3.1).
                    world.st["last_death"] = {"t": 1000}
                elif change == "far":
                    world.st["pos"][0] += 40
                elif change == "above_tail":
                    world.st["pos"][1] = 57.0
                else:
                    # The monitor can observe a portal round trip between skill runs.
                    state.set_status({**world.status(), "dimension": "minecraft:the_nether"})
                drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
                world.st["pos"] = start
                drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
                self.assertEqual(world.moves, [])

    def test_another_session_at_same_coordinates_does_not_use_the_trail(self):
        world = _ReturnWorld()
        _, state = world.session()
        record_mine_trail(state, TRAIL, scope=state.world_scope())
        ex, other = world.session()
        drive(return_to_surface_from_mine(ex, other, max_climb_steps=0), ex)
        self.assertEqual(world.moves, [])

    def test_descent_cleanup_cannot_publish_a_predeath_trail(self):
        world = _ReturnWorld()
        ex, state = world.session()
        scope = state.world_scope()
        world.st["last_death"] = {"t": 1000}
        state.refresh_status(world, max_age_s=0)
        record_mine_trail(state, TRAIL, scope=scope)
        drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
        self.assertEqual(world.moves, [])

    def test_later_hop_must_also_be_local(self):
        world = _ReturnWorld()
        ex, state = world.session()
        record_mine_trail(state, (TRAIL[0], (30.5, 56.0, 0.5), TRAIL[-1]), scope=state.world_scope())
        drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
        self.assertEqual(world.moves, [(TRAIL[-1], 10.0)])

    def test_does_not_skip_nearby_waypoint_if_next_hop_would_be_too_far(self):
        world = _ReturnWorld()
        ex, state = world.session()
        entry = (29.5, 64.0, 0.5)
        bridge = (6.5, 51.0, 0.5)
        record_mine_trail(state, (entry, bridge, TRAIL[-1]), scope=state.world_scope())
        drive(return_to_surface_from_mine(ex, state, target_y=64, max_climb_steps=0), ex)
        self.assertEqual(world.moves, [(TRAIL[-1], 10.0), (bridge, 10.0), (entry, 10.0)])
        self.assertEqual(tuple(state.pos), entry)

    def test_dimension_change_between_hops_stops_trail(self):
        world = _ReturnWorld()
        ex, state = world.session()
        record_mine_trail(state, TRAIL, scope=state.world_scope())
        flow = return_to_surface_from_mine(ex, state, max_climb_steps=0)
        self.assertEqual(next(flow)["reason"], "return_mine_trail")
        world.st["dimension"] = "the_nether"
        self.assertEqual(drive(flow, ex), [])
        self.assertEqual(world.moves, [(TRAIL[-1], 10.0)])

    def test_first_failure_walks_to_spawn_before_cutting_a_new_stair(self):
        for code in ("stalled", "path_not_found", "timeout"):
            with self.subTest(code=code):
                world = _ReturnWorld(blocked_code=code, blocks={(4, 49, 0): "stone", (5, 47, 0): "stone"})
                ex, state = world.session()
                scope = state.world_scope()
                record_mine_trail(state, ((1.5, 64, 0.5), TRAIL[-1]), scope=scope)
                record_mine_trail(state, TRAIL, scope=scope)
                memo_for(state).set_spawn([18, 64, 0], dimension="overworld")
                steps = drive(return_to_surface_from_mine(ex, state, target_y=64, max_climb_steps=1), ex)
                self.assertEqual(steps[0]["error_code"], code)
                self.assertEqual(world.moves[0], (TRAIL[-1], 10.0))
                self.assertEqual([s["reason"] for s in steps[1:]], ["return_spawn", "return_spawn"])
                self.assertEqual(world.get_block([4, 49, 0])["name"], "stone")
                self.assertEqual(state.pos, [18.5, 64.0, 0.5])

    def test_failed_entrance_cools_even_if_skill_aborts_after_failure(self):
        world = _ReturnWorld(blocked_code="stalled")
        ex, state = world.session()
        scope = state.world_scope()
        memo_for(state).set_mine_shaft([0, 64, 0], dimension="overworld")
        with patch("mcagent.skills.mine_return.monotonic", return_value=100.0) as clock:
            record_mine_trail(state, TRAIL, scope=scope)
            flow = return_to_surface_from_mine(ex, state, max_climb_steps=0)
            self.assertEqual(next(flow)["error_code"], "stalled")
            flow.close()
            record_mine_trail(state, TRAIL, scope=scope)
            drive(return_to_surface_from_mine(ex, state, max_climb_steps=0), ex)
            self.assertEqual(world.moves, [(TRAIL[-1], 10.0)])
            clock.return_value = 131.0
            world.blocked_code = None
            drive(return_to_surface_from_mine(ex, state, target_y=64, max_climb_steps=0), ex)
        self.assertEqual(state.pos[1], 64.0)


class _StairReplay(GridWorld):
    """G-1042: long hop stalls one tread up; first pulse rises mostly vertically."""

    def __init__(self, *, omit_tread=False, recenter_x=2.5, retreat_x=None):
        self.treads = [(i + 0.5, 19.0 + i, 0.5) for i in range(10)]
        self.from_tread = self.treads[2]
        self.failed_hop = self.treads[7]
        blocks = {(i, h, 0): "stone" for i in range(10) for h in range(17, 19 + i)}
        blocks.update({(i, 22 + i, 0): "stone" for i in range(8)})
        super().__init__(pos=self.treads[1], blocks=blocks, items={"stone_pickaxe": 1})
        self.st["dimension"] = "overworld"
        self.moves = []
        self.recenter_x = recenter_x
        self.retreat_x = retreat_x
        self.jumps = []
        self.stalls = {self.failed_hop: {"pos": (2.7, 21.0, 0.5)}}
        self.air_frames = []
        self.waits = []
        self.read_budgets = []
        self.now = 100.0
        self.tick_hook = None
        self.ex, self.state = self.session()
        trail = [p for i, p in enumerate(self.treads) if not (omit_tread and i == 3)]
        record_mine_trail(self.state, trail[::-1], scope=self.state.world_scope())

    def move_to(self, *args, pos, rng=1, timeout=None, **kwargs):
        self.moves.append(tuple(pos))
        if tuple(pos) in self.stalls:
            self.st.update(self.stalls[tuple(pos)])
            raise ApiError("stalled", "recorded long hop stalled")
        if rng == 0 and tuple(pos) == self.from_tread:
            self.st.update(pos=(self.recenter_x, 21.0, 0.5), on_ground=True)
            return {"pos": self.st["pos"], "dist": abs(self.recenter_x - 2.5)}
        return super().move_to(*args, pos=pos, rng=rng, timeout=timeout, **kwargs)

    def control(self, *, jump=False, back=False, **keys):
        if back and self.retreat_x is not None:
            self.st.update(pos=(self.retreat_x, 21.0, 0.5), on_ground=True)
        if jump:
            self.jumps.append(tuple(self.st["pos"]))
            if len(self.jumps) == 1:
                self.st.update(pos=(2.7, 21.4, 0.5), on_ground=False)
            else:
                self.st.update(pos=self.treads[4], on_ground=True)
        return {"pos": list(self.st["pos"]), "on_ground": self.st["on_ground"]}

    def status(self, timeout=10):
        if timeout < 10:
            self.read_budgets.append(timeout)
        return super().status(timeout=timeout)

    def advance(self, seconds):
        self.waits.append(seconds)
        self.now += seconds
        if self.air_frames:
            self.st.update(self.air_frames.pop(0))
        if self.tick_hook is not None:
            self.tick_hook()

    def flow(self, *, fallback=False):
        if fallback:
            memo_for(self.state).set_spawn([0, 29, 6], dimension="overworld")
        return return_to_surface_from_mine(self.ex, self.state, target_y=28, max_climb_steps=1)

    def run_return(self, **kwargs):
        return drive(self.flow(**kwargs), self.ex)


class RecentTrailStallTests(unittest.TestCase):
    def replay(self, **kwargs):
        with patch("mcagent.skills.mine_return.monotonic", return_value=100.0):
            world = _StairReplay(**kwargs)
        self.enterContext(patch("mcagent.skills.mine_return.monotonic", side_effect=lambda: world.now))
        self.enterContext(patch("mcagent.skills.mine_return.sleep", side_effect=world.advance))
        return world

    def test_vertical_first_frame_then_exact_landing_continues_without_dig(self):
        world = self.replay()
        world.air_frames = [
            {"pos": (3.1, 22.1, 0.5), "on_ground": False},
            {"pos": world.treads[3], "on_ground": True},
        ]
        steps = world.run_return()
        self.assertEqual(steps[0]["error_code"], "stalled")
        self.assertEqual([s["pos"] for s in steps if s["op"] == "mine_trail_step_confirmed"],
                         [list(block_cell(t)) for t in world.treads[3:5]])
        self.assertEqual(world.moves, [world.failed_hop, world.from_tread, world.treads[-1]])
        self.assertEqual(world.jumps, [world.from_tread, world.treads[3]])
        self.assertEqual(tuple(world.state.pos), world.treads[-1])
        self.assertNotIn("dig", world.ex.acts)
        self.assertEqual(world.state.count("stone_pickaxe"), 1)

    def test_recenter_receipt_still_close_requires_observed_retreat_before_jump(self):
        for retreat_x in (2.44, 2.6):
            with self.subTest(retreat_x=retreat_x):
                world = self.replay(recenter_x=2.6, retreat_x=retreat_x)
                world.air_frames = [{"pos": world.treads[3], "on_ground": True}]
                steps = world.run_return(fallback=True)
                recenter = next(i for i, step in enumerate(steps) if step["reason"] == "mine_trail_recenter")
                self.assertTrue(steps[recenter + 1]["back"])
                self.assertFalse(steps[recenter + 1].get("jump"))
                if retreat_x < 2.5:
                    self.assertEqual(world.jumps, [(retreat_x, 21.0, 0.5), world.treads[3]])
                    self.assertEqual(tuple(world.state.pos), world.treads[-1])
                else:
                    self.assertEqual(world.jumps, [])
                    self.assertEqual(steps[-1]["reason"], "return_spawn")

    def test_terminal_landing_sample_falls_back_without_another_press(self):
        outcomes = {
            "start": {"pos": (2.7, 21.0, 0.5), "on_ground": True},
            "other_column": {"pos": (2.7, 21.4, 1.0)},
            "below_window": {"pos": (2.7, 20.9, 0.5)},
            "above_window": {"pos": (2.7, 22.6, 0.5)},
            "hurt": {"health": 19},
            "fire": {"on_fire": True},
        }
        for case in (*outcomes, "support_lost", "timeout"):
            with self.subTest(case=case):
                world = self.replay()
                target = {"pos": world.treads[3], "on_ground": True}
                if case == "support_lost":
                    world.tick_hook = lambda: world.blocks.update({(3, 21, 0): "water"})
                    world.air_frames = [target]
                elif case != "timeout":
                    world.air_frames = [outcomes[case], target]
                steps = world.run_return(fallback=True)
                self.assertNotIn("mine_trail_step_confirmed", [s["op"] for s in steps])
                self.assertEqual(world.jumps, [world.from_tread])
                self.assertEqual(world.moves.count(world.failed_hop), 1)
                self.assertEqual(steps[-1]["reason"], "return_spawn")
                self.assertNotIn("dig", world.ex.acts)
                self.assertFalse(has_return_mine_trail(world.state, world.treads[1]))
                self.assertAlmostEqual(sum(world.waits), 0.5 if case == "timeout" else 0.05)

    def test_unsafe_or_ineligible_stalled_landing_never_presses(self):
        for case in ("stale", "no_progress", "off_trail", "far", "roof", "missing_tread", "dimension", "death"):
            with self.subTest(case=case):
                world = self.replay(omit_tread=case == "missing_tread")
                if case == "stale":
                    world.now += 31
                if case == "roof":
                    world.blocks[2, 23, 0] = "stone"
                if case == "far":
                    world.blocks[7, 25, 0] = "water"  # Adjacent takeoff recovery has no dry landing.
                world.stalls[world.failed_hop].update({
                    "no_progress": {"pos": world.treads[1]},
                    "off_trail": {"pos": (2.7, 21, 1.5)},
                    "far": {"pos": world.treads[6]},
                    "dimension": {"dimension": "the_nether"},
                    "death": {"last_death": {"t": 1000}},
                }.get(case, {}))
                drive(return_to_surface_from_mine(world.ex, world.state, target_y=28, max_climb_steps=0), world.ex)
                # An observed tread can now continue with exact movements even when
                # it was ineligible for the legacy speculative jump recovery.
                walked = {
                    "stale": world.treads[3:8],
                    "no_progress": world.treads[2:8],
                    "far": world.treads[7:8],
                    "missing_tread": world.treads[4:8],
                }
                self.assertEqual(world.moves, [world.failed_hop, *walked.get(case, ())])
                self.assertEqual(world.jumps, [])
                self.assertEqual(world.read_budgets, [])
                self.assertFalse(has_return_mine_trail(world.state, world.treads[1]))

    def test_old_trail_only_falls_back_after_the_adjacent_tread_and_short_control_fail(self):
        for lands in (True, False):
            with self.subTest(lands=lands):
                world = self.replay()
                world.now += 31
                world.stalls.clear()
                move = world.move_to
                next_step = world.treads[7]

                def fail_initial_and_adjacent(*args, pos, rng=1, **kwargs):
                    if tuple(pos) == next_step:
                        world.moves.append(tuple(pos))
                        raise ApiError("path_not_found", "recorded tread not reachable by pathfinder")
                    return move(*args, pos=pos, rng=rng, **kwargs)

                def control(*, jump=False, **keys):
                    if jump:
                        world.jumps.append(tuple(world.st["pos"]))
                        if lands:
                            world.st["pos"] = next_step
                    return world.status()

                with patch.object(world, "move_to", side_effect=fail_initial_and_adjacent), \
                        patch.object(world, "control", side_effect=control):
                    steps = world.run_return(fallback=True)
                self.assertEqual(world.moves[:7], [world.failed_hop, *world.treads[2:8]])
                self.assertEqual(world.jumps, [world.treads[6]])
                self.assertNotIn("dig", world.ex.acts)
                if lands:
                    self.assertEqual([s["pos"] for s in steps if s["op"] == "mine_trail_step_confirmed"],
                                     [list(block_cell(next_step))])
                    self.assertEqual(tuple(world.state.pos), world.treads[8])  # First tread under open sky.
                else:
                    self.assertEqual(steps[-1]["reason"], "return_spawn")

    def test_second_stall_uses_short_moves_without_another_speculative_recovery(self):
        world = self.replay()
        world.air_frames = [{"pos": world.treads[3], "on_ground": True}]
        world.stalls[world.treads[-1]] = {"pos": world.treads[5]}
        move = world.move_to

        def stall_on_long_hops(*args, pos, rng=1, **kwargs):
            if rng == 0:
                world.stalls.pop(tuple(pos), None)
            return move(*args, pos=pos, rng=rng, **kwargs)

        with patch.object(world, "move_to", side_effect=stall_on_long_hops):
            drive(return_to_surface_from_mine(world.ex, world.state, target_y=28, max_climb_steps=0), world.ex)
        self.assertEqual(world.jumps, [world.from_tread, world.treads[3]])
        self.assertEqual(world.moves, [world.failed_hop, world.from_tread, world.treads[-1], *world.treads[6:9]])
        self.assertEqual(tuple(world.state.pos), world.treads[8])
        self.assertFalse(has_return_mine_trail(world.state, world.treads[1]))

    def test_failed_press_does_not_poll_or_press_again(self):
        world = self.replay()
        with patch.object(world, "control", side_effect=ApiError("timeout", "press timed out")) as press:
            steps = world.run_return(fallback=True)
        self.assertEqual(press.call_count, 1)
        self.assertEqual(world.read_budgets, [])
        self.assertEqual(steps[-1]["reason"], "return_spawn")

    def test_late_landing_sample_does_not_count(self):
        world = self.replay()
        status = world.status

        def delayed_status(timeout=10):
            if timeout < 10:
                world.now += 0.51
                world.st.update(pos=world.treads[3], on_ground=True)
            return status(timeout)

        with patch.object(world, "status", side_effect=delayed_status):
            steps = world.run_return(fallback=True)
        self.assertNotIn("mine_trail_step_confirmed", [s["op"] for s in steps])
        self.assertEqual(world.waits, [])
        self.assertEqual(len(world.read_budgets), 1)
        self.assertGreater(world.read_budgets[0], 0)
        self.assertLessEqual(world.read_budgets[0], 0.5)
        self.assertEqual(steps[-1]["reason"], "return_spawn")

    def test_preemption_transfers_control_at_receipts_and_during_poll(self):
        for actions in (1, 3, None):
            with self.subTest(actions=actions):
                world = self.replay()
                world.air_frames = [{"pos": world.treads[3], "on_ground": True}]
                flow = world.flow(fallback=True)
                if actions is None:
                    world.tick_hook = lambda: world.ex.emergency("hurt")
                else:
                    for _ in range(actions):
                        next(flow)
                    world.ex.emergency("hurt")
                with self.assertRaisesRegex(Replan, "抢占"):
                    drive(flow, world.ex)
                self.assertEqual(len(world.ex.acts), 4 if actions is None else actions)
                self.assertFalse(has_return_mine_trail(world.state, world.treads[1]))
