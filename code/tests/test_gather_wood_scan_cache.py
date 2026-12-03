"""Offline coverage for GatherWood's per-run scan snapshot."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import starter_skills
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import GatherWood, reset_world_memo
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import base
from mcagent.skills.base import failure
from mcagent.skills.testing import drive
from mcagent.skills.voxel_cache import voxel_cache_for
from tests.test_loop_soak import RichGridWorld


class WoodWorld(RichGridWorld):
    def __init__(self, logs, *, failed_moves=()):
        super().__init__(blocks={pos: "oak_log" for pos in logs})
        self.failed_moves = set(failed_moves)
        self.on_failed_move = None

    def move_to(self, *args, **kwargs):
        pos = kwargs.get("pos")
        if pos is not None and tuple(pos) in self.failed_moves:
            self.calls.append(("move_to", {"pos": pos}))
            if self.on_failed_move is not None:
                self.on_failed_move(tuple(pos))
            raise ApiError("path_not_found", "injected tree route failure")
        return super().move_to(*args, **kwargs)

    def wood_trace(self):
        return [
            (op, args["radius"] if op == "find_blocks" else tuple(args["pos"]))
            for op, args in self.calls
            if op in {"move_to", "dig"} or (op == "find_blocks" and "oak_log" in (args["types"] or ()))
        ]


class StairWoodWorld(WoodWorld):
    def __init__(self, logs):
        super().__init__(logs, failed_moves=logs)
        self.st.update(pos=[0.5, 106.0, 0.5], dimension="overworld")
        self.blocks.update({
            (0, 105, 0): "dirt", (-1, 104, 0): "dirt",
            (1, 106, 0): "dirt", (2, 106, 0): "dirt", (2, 107, 0): "dirt",
        })

    def control(self, **keys):
        self.calls.append(("control", keys))
        if keys.get("forward") and keys.get("jump") and keys["yaw"] < 0:
            self.st["pos"] = [1.5, 107.0, 0.5]
            self.failed_moves.clear()
        return {"pos": list(self.st["pos"]), "on_ground": True}


class GatherWoodScanCacheTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        self.now = 0.0
        self.enterContext(patch.object(starter_skills, "time", SimpleNamespace(monotonic=lambda: self.now)))

    def test_exhausted_and_cooling_wood_routes_wait_for_regional_move(self):
        log = (44, 64, 0)  # Only visible on the radius-64 scan from the failure stance.
        for cooled, message in (
            (False, "候选原木及安全接近路线已用尽"),
            (True, "原木候选仍在寻路冷却"),
        ):
            with self.subTest(cooled=cooled), patch.dict(base._COOLDOWN, clear=True):
                world = WoodWorld([log], failed_moves=[log])
                world.st["is_day"] = True
                ex, state = world.session()
                planner = RulePlanner(registry={"gather_wood": GatherWood}, target_goal="prep_wood",
                                      clock=lambda: self.now)
                wood = planner.choose_for_objective(state).skill
                self.assertIsInstance(wood, GatherWood)
                if cooled:
                    voxel_cache_for(state).mark_unreachable(wood.name, log)

                with self.assertRaisesRegex(EnvBlocked, message) as caught:
                    drive(wood, ex, state)
                self.assertEqual(caught.exception.wake_on, "chunk_moved")
                planner.record_environment_block(wood, caught.exception, state)

                # A 3m step in the same chunk and a chunk crossing short of 24m both stay blocked.
                for x in (3.5, 17.5):
                    world.st["pos"][0] = x
                    state.set_status(world.status())
                    self.assertIsNone(planner.choose_for_objective(state).skill)
                    self.assertIs(planner.environment_block("acq:wood"), caught.exception)

                world.st["pos"][0] = 24.5
                state.set_status(world.status())
                self.assertIsInstance(planner.choose_for_objective(state).skill, GatherWood)
                self.assertIsNone(planner.environment_block("acq:wood"))

    def test_stationary_failures_exhaust_both_radii_without_rescanning(self):
        a, b, c, d, e = [(x, 64, 0) for x in (8, 16, 36, 44, 52)]
        world = WoodWorld([a, b, c, d, e], failed_moves=[a, b, c, d, e])
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(GatherWood(count=1), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "reachable_log_route")
        self.assertEqual(world.wood_trace(), [
            ("find_blocks", 32), ("move_to", a), ("move_to", b),
            ("find_blocks", 64), ("move_to", c), ("move_to", d), ("move_to", e),
        ])

    def test_stationary_path_misses_climb_supported_step_before_retrying_tree(self):
        first, second = (-5, 108, 0), (-9, 108, 0)
        world = StairWoodWorld([first, second])
        ex, state = world.session()

        steps = drive(GatherWood(count=1), ex, state)

        self.assertEqual([s["error_code"] for s in steps[:2]], ["path_not_found"] * 2)
        jumps = [keys for op, keys in world.calls if op == "control" and keys.get("jump")]
        self.assertEqual(len(jumps), 1)
        self.assertEqual(state.count("oak_log"), 1)
        self.assertIn(("dig", second), world.wood_trace())

    def test_refreshes_both_radii_at_distance_or_age_limit(self):
        first, second, new_log = (36, 64, 0), (44, 64, 0), (54, 64, 0)
        for trigger in ("distance", "age"):
            with self.subTest(trigger=trigger):
                self.now = 0.0
                world = WoodWorld([first, second], failed_moves=[first, second])
                ex, state = world.session()

                def advance(pos):
                    if trigger == "distance":
                        world.st["pos"][0] = 5.5 if pos == first else 6.5
                    else:
                        self.now = 14.0 if pos == first else 15.0
                    if pos == second:
                        world.blocks[new_log] = "oak_log"

                world.on_failed_move = advance
                drive(GatherWood(count=1), ex, state)

                self.assertEqual(state.count("oak_log"), 1)
                self.assertEqual(world.wood_trace(), [
                    ("find_blocks", 32), ("find_blocks", 64),
                    ("move_to", first), ("move_to", second),
                    ("find_blocks", 32), ("find_blocks", 64),
                    ("move_to", new_log), ("dig", new_log),
                ])

    def test_successful_dig_refreshes_scan_without_displacement(self):
        base, top = (2, 64, 0), (2, 66, 0)  # Separate cuts, so each changes the scan snapshot.
        world = WoodWorld([base, top])
        ex, state = world.session()

        drive(GatherWood(count=2), ex, state)

        self.assertEqual(state.count("oak_log"), 2)
        self.assertEqual(world.wood_trace(), [
            ("find_blocks", 32), ("dig", base), ("find_blocks", 32), ("dig", top),
        ])

    def test_reused_target_replaced_by_non_log_is_not_dug(self):
        first, next_log = (8, 64, 0), (16, 64, 0)
        world = WoodWorld([first, next_log], failed_moves=[first])
        world.on_failed_move = lambda _: world.blocks.update({next_log: "stone"})
        ex, state = world.session()

        with self.assertRaises(Replan) as caught:
            drive(GatherWood(count=1), ex, state)

        self.assertEqual(failure(caught.exception)[0], "path_not_found")
        self.assertEqual(world.blocks[next_log], "stone")
        self.assertNotIn(("dig", next_log), world.wood_trace())
