"""Offline coverage for GatherWood's per-run scan snapshot."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import starter_skills
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import GatherWood, ScoutIsland, reset_world_memo
from mcagent.loop.wood_canopy import CanopyLogRouteBlocked, block_after_path_misses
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
        # 原木悬空且上方是伤害性整块：放宽分段也找不到普通可站落点，仍按真无路挂起。
        world.blocks.update({(x, 65, 0): "cactus" for x in (8, 16, 36, 44, 52)})
        ex, state = world.session()

        with self.assertRaises(EnvBlocked) as caught:
            drive(GatherWood(count=1), ex, state)

        self.assertEqual(caught.exception.missing_predicate, "reachable_log_route")
        # 同站位恢复后第三次寻路失败即挂起（C-1540），两个半径仍只扫一次、远区候选不再逐一试。
        self.assertEqual(world.wood_trace(), [
            ("find_blocks", 32), ("move_to", a), ("move_to", b),
            ("find_blocks", 64), ("move_to", c),
        ])

    def test_two_path_misses_stop_wood_on_canopy_or_high_perch(self):
        near, first, second, third = [(x, 73, 0) for x in (2, 6, 9, 12)]
        for support, terrain in (
            ("jungle_log", {}),
            ("grass_block", {(0, 71, 0): "dirt", (0, 73, 1): "jungle_leaves",
                             (0, 74, 1): "jungle_leaves", (-1, 73, 0): "jungle_leaves",
                             (0, 73, -1): "grass_block"}),
            ("stone", {(0, 69, 0): "grass_block"}),
        ):
            with self.subTest(support=support):
                world = WoodWorld([near, first, second, third], failed_moves=[first, second, third])
                world.st["pos"][1] = 73
                world.blocks.update({(0, 72, 0): support, **terrain})
                ex, state = world.session()

                with self.assertRaises(CanopyLogRouteBlocked) as caught:
                    drive(GatherWood(count=2), ex, state)

                self.assertEqual(failure(caught.exception.__cause__)[0], "path_not_found")
                self.assertEqual(caught.exception.local_exit, support != "jungle_log")
                self.assertEqual(state.count("oak_log"), 1)
                self.assertEqual([(op, tuple(args["pos"])) for op, args in world.calls
                                  if op in {"dig", "move_to"}],
                                 [("dig", near), ("move_to", first), ("move_to", second)])
                self.assertIn(third, world.blocks)

    def test_leaf_enclosure_handoff_preempts_iron_and_executes_one_safe_hop(self):
        first, second = (6, 73, 0), (9, 73, 0)
        for landing_y, loses_floor in ((71, False), (74, False), (71, True)):
            with self.subTest(landing_y=landing_y, loses_floor=loses_floor), patch.dict(base._COOLDOWN, clear=True):
                world = WoodWorld([first, second], failed_moves=[first, second])
                world.st.update(pos=[0.4, 73.0, 0.6], is_day=True)
                world.items.update(stone_pickaxe=1, oak_planks=16, furnace=1, raw_iron=2, coal=1)
                leaf = (0, 74, 1)
                landing_floor = (0, landing_y - 1, 1)
                world.blocks.update({
                    (0, 72, 0): "grass_block", (0, 71, 0): "dirt",
                    landing_floor: "dirt" if landing_y == 71 else "oak_leaves",
                    leaf: "jungle_leaves",
                    (-1, 73, 0): "jungle_leaves", (-1, 74, 0): "stone",
                })
                if landing_y == 71:
                    world.blocks[(0, 75, 1)] = "stone"  # Blocks rising, not descending.
                ex, state = world.session()
                planner = RulePlanner(target_goal="smelt_iron", min_verified="live", clock=lambda: self.now)
                self.assertEqual(planner.choose_for_objective(state).skill.name, "smelt_iron")
                wood = GatherWood(count=1)
                with self.assertRaises(CanopyLogRouteBlocked) as caught:
                    drive(wood, ex, state)
                blocked = caught.exception
                self.assertEqual(failure(blocked.__cause__)[0], "path_not_found")
                self.assertTrue(blocked.local_exit)
                planner.record_environment_block(wood, blocked, state)
                ScoutIsland().mark_failed()  # Ordinary exploration cooldown must not suppress local recovery.
                world.calls.clear()

                decision = planner.choose_for_objective(state)
                self.assertIsInstance(decision.skill, ScoutIsland)
                self.assertIs(decision.skill.wood_descent, blocked)
                self.assertTrue(decision.environment_recovery)
                if loses_floor:
                    self.assertFalse(decision.skill.step(ex, state))
                    del world.blocks[landing_floor]
                    with self.assertRaisesRegex(Replan, "落脚列已变化"):
                        decision.skill.step(ex, state)
                    self.assertEqual(world.wood_trace(), [("dig", leaf)])
                    self.assertFalse(planner.choose_for_objective(state).environment_recovery)
                    self.assertIs(planner.environment_block(GatherWood.goal), blocked)
                else:
                    steps = drive(decision.skill, ex, state)
                    self.assertEqual([step["reason"] for step in steps], ["wood_canopy_gap", "wood_canopy_step"])
                    self.assertEqual(world.wood_trace(), [("dig", leaf), ("move_to", (0.5, landing_y, 1.5))])
                    self.assertEqual(world.st["pos"], [0.5, landing_y, 1.5])
                    planner.refresh_environment_blocks(state)
                    self.assertIsNone(planner.environment_block(GatherWood.goal))
                self.assertIn((-1, 73, 0), world.blocks)
                self.assertFalse(any(op == "find_blocks" for op, _ in world.calls))

    def test_high_perch_handoff_takes_adjacent_dry_drop_without_cutting(self):
        world = WoodWorld([])
        world.st.update(pos=[0.5, 73.0, 0.5], is_day=True)
        world.blocks.update({
            (0, 72, 0): "stone", (0, 69, 0): "grass_block", (1, 69, 0): "grass_block",
        })
        ex, state = world.session()
        blocked = block_after_path_misses(ex, state, state.st)
        self.assertIsInstance(blocked, CanopyLogRouteBlocked)
        scout = ScoutIsland(radius=12)
        scout.wood_descent = blocked

        drive(scout, ex, state)

        self.assertEqual(world.wood_trace(), [("move_to", (1.5, 70.0, 0.5))])
        self.assertTrue(blocked.landed_outside(state, state.st))

    def test_dry_open_exit_at_the_same_altitude_keeps_third_wood_route(self):
        first, second, third = [(x, 73, 0) for x in (6, 9, 12)]
        world = WoodWorld([first, second, third], failed_moves=[first, second])
        world.st["pos"][1] = 73
        world.blocks.update({
            (0, 71, 0): "dirt", (0, 72, 0): "grass_block", (1, 72, 0): "grass_block",
            (0, 73, 1): "jungle_leaves", (-1, 73, 0): "jungle_leaves",
        })
        ex, state = world.session()

        drive(GatherWood(count=1), ex, state)

        self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "move_to"],
                         [first, second, third])
        self.assertEqual(state.count("oak_log"), 1)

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
