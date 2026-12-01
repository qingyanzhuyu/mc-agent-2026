"""Offline regressions for session-scoped mine trails and first-failure fallback."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.skills.mine_return import record_mine_trail, return_to_surface_from_mine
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
