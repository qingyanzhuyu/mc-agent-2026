"""local-target INC-002: scout changes candidates after an observed navigation failure."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import reset_world_memo
from mcagent.loop.policy import RulePlanner
from mcagent.loop.starter_skills import KNOWN_TABLES, RECENT_RECOVERY_LANDINGS, VISITED_ANCHORS
from mcagent.runtime import EnvBlocked, Replan, _EarlyMoveStall
from mcagent.skills import make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.testing import drive
from mcagent.skills.scout_recovery import _logical_feet_cell, scout_local_exit, scout_pit_recovery_available
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import memo_for
from tests.test_loop_soak import RichGridWorld


class ScoutFailureWorld(RichGridWorld):
    def __init__(self, *, blocks=None, failures=None, arrivals=None):
        super().__init__(blocks=blocks or {(11, 63, 0): "grass_block", (6, 63, 0): "grass_block"})
        self.failures = failures or {}
        self.arrivals = arrivals or {}
        self.block_reads = []

    def get_block(self, pos):
        self.block_reads.append(tuple(pos))
        return super().get_block(pos)

    def move_to(self, *args, **kwargs):
        dest = tuple(kwargs["pos"])
        if dest in self.failures:
            self.calls.append(("move_to", {"pos": list(dest)}))
            if self.failures[dest] == "stalled_early":
                raise _EarlyMoveStall({"pos": list(self.st["pos"]), "cause": "stop"})
            raise ApiError(self.failures[dest], "injected scout navigation failure")
        result = super().move_to(*args, **kwargs)
        if dest in self.arrivals:
            self.st["pos"] = list(self.arrivals[dest])
            return {**result, "pos": list(self.st["pos"])}
        return result


def _pit_with_unreachable_grass_exits(blocks):
    # GridWorld teleports on successful move_to; these isolated grass stances have no native route.
    failures = {(x + 0.5, y + 1, z + 0.5): "path_not_found"
                for (x, y, z), name in blocks.items() if name == "grass_block"}
    return ScoutFailureWorld(blocks=blocks, failures=failures)


def _pit_world(*, roofed=True):
    # Relative geometry from ep-000138: one step down and back, but andesite
    # blocks the next step's headroom and the alternate column for a placed step.
    blocks = {(x, y, z): "andesite"
              for x in range(-3, 3) for y in range(45, 51) for z in range(-2, 3)}
    for x, levels in ((-1, (46, 47, 48)), (0, (47, 48, 49)), (1, (48,))):
        for y in levels:
            del blocks[x, y, 0]
    if not roofed:
        del blocks[0, 50, 0]
    blocks[0, 46, 0] = blocks[1, 47, 0] = "stone"
    blocks[12, 49, 0] = "stone"
    world = ScoutFailureWorld(blocks=blocks)
    world.st["pos"] = [0.5, 47.0, 0.5]
    world.items.update(cobblestone=64, oak_planks=3, stick=3)
    RECENT_RECOVERY_LANDINGS.extend([(-0.5, 46.0, 0.5)] * 2)
    return world


class ScoutRecoveryTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def tearDown(self):
        reset_world_memo()
        _COOLDOWN.clear()

    def test_logical_feet_cell_requires_observed_dry_support(self):
        for name, props, y, expected_y in (
            ("mud", {}, 62.875, 63),
            ("soul_sand", {}, 62.9, 63),
            ("dirt_path", {}, 62.9375, 63),
            ("farmland", {}, 62.9375, 63),
            ("honey_block", {}, 62.9375, 63),
            ("snow", {"layers": 7}, 62.75, 63),
            ("snow", {"layers": 6}, 62.8, 62),
            ("snow_layer", {}, 62.8, 62),
            ("muddy_mangrove_roots", {"waterlogged": True}, 62.9, 62),
            ("stone", {"waterlogged": "true"}, 62.9, 62),
            ("water", {}, 62.9, 62),
            ("air", {}, 62.9, 62),
            ("stone", {}, 64.0, 64),
        ):
            with self.subTest(name=name, props=props, y=y):
                blocks = {(28299, 62, -25434): {"name": name, "properties": props}}
                self.assertEqual(_logical_feet_cell(blocks.get, [28299.3, y, -25433.5]),
                                 (28299, expected_y, -25434))

    def test_mud_pit_places_a_step_and_jumps_to_observed_dry_landing(self):
        origin = (28299.3, 62.875, -25433.5)
        rim = (28301.5, 63.9, -25433.5)

        class MudJumpWorld(ScoutFailureWorld):
            def get_block(self, pos):
                block = super().get_block(pos)
                if block["name"] == "mangrove_roots":
                    return {**block, "properties": {"waterlogged": True}}
                return block

            def control(self, **keys):
                self.calls.append(("control", keys))
                self.st["pos"] = list(landing)
                return {"pos": list(landing), "on_ground": True}

        for landing in (rim, origin):
            with self.subTest(landing=landing):
                world = MudJumpWorld(blocks={
                    (28299, 62, -25434): "mud",
                    (28300, 62, -25434): "mud",
                    (28298, 62, -25434): "mangrove_roots",
                    (28299, 62, -25433): "mangrove_roots",
                    (28299, 62, -25435): "water",
                    (28301, 63, -25434): "mud",
                    (28302, 63, -25434): "mud",
                })
                world.st["pos"] = list(origin)
                world.items.update(iron_pickaxe=1, cobblestone=599)
                ex, state = world.session()

                def recover():
                    escaped = yield from scout_local_exit(ex, state, protected=lambda _: False, avoid=set(),
                                                          may_walk=True, confirmed_pit=True)
                    self.assertEqual(escaped, landing == rim)

                steps = drive(recover(), ex, state)
                self.assertEqual([s["op"] for s in steps], ["place", "control"])
                self.assertEqual(world.blocks[(28300, 63, -25434)], "cobblestone")
                self.assertEqual(state.pos, list(landing))
                if landing == origin:
                    self.assertFalse(scout_pit_recovery_available(state, (28299, 62, -25434)))

    def test_enclosed_short_floor_takes_local_exit_but_stone_still_defers_to_stairs(self):
        for floor, y, foot_y in (("mud", 62.9, 63), ("stone", 64.0, 64)):
            with self.subTest(floor=floor):
                dest = (1.5, float(foot_y + 1), 0.5)
                world = ScoutFailureWorld(blocks={
                    (0, foot_y - 1, 0): floor,
                    (1, foot_y, 0): floor,
                    (-1, foot_y, 0): floor,
                    (0, foot_y, 1): floor,
                    (0, foot_y, -1): floor,
                }, arrivals={dest: (1.5, foot_y + 0.875, 0.5)})
                world.st["pos"] = [0.5, y, 0.5]
                world.items.update(iron_pickaxe=1, cobblestone=599)
                ex, state = world.session()

                def recover():
                    escaped = yield from scout_local_exit(ex, state, protected=lambda _: False, avoid=set(),
                                                          may_walk=False)
                    self.assertEqual(escaped, floor == "mud")

                drive(recover(), ex, state)
                if floor == "mud":
                    self.assertEqual(state.pos, [1.5, 63.875, 0.5])
                else:
                    self.assertEqual(state.pos, [0.5, 64.0, 0.5])
                    self.assertEqual(ex.acts, [])

    def _assert_only_rejected_remote_moves(self, steps, min_x):
        for step in steps:
            if step["op"] == "move_to" and step["pos"][0] >= min_x:
                self.assertEqual(step.get("error_code"), "path_not_found")

    def test_tier_relocation_after_same_pit_block_requires_real_survey_movement(self):
        for stationary in (False, True):
            with self.subTest(stationary=stationary):
                world = ScoutFailureWorld(blocks={(x, 70, 0): "grass_block" for x in range(9)})
                world.st["pos"] = [0.5, 71.0, 0.5]
                world.items["iron_pickaxe"] = 1
                ex, state = world.session()
                state.set_safety_intent({"kind": "heal"})
                scout = make("scout_island")
                planner = RulePlanner(ledger=())
                blocked = EnvBlocked(
                    "探索反复落在同一凹坑", missing_predicate="safe_scout_route",
                    searched_volume="周围陆地", wake_on="pit_exit_or_inventory_changed",
                )
                planner.record_environment_block(scout, blocked, state)
                scout.mark_failed()

                relocation = planner.make_relocate_skill(state)
                self.assertEqual(relocation.name, "survey_island")
                self.assertIs(planner.environment_block(scout.goal), blocked)
                if stationary:
                    with patch.object(world, "move_to", return_value={"pos": [8.5, 71.0, 0.5]}):
                        with self.assertRaisesRegex(Replan, "外迁未完成"):
                            drive(relocation, ex, state)
                    self.assertEqual(state.pos, [0.5, 71.0, 0.5])
                else:
                    drive(relocation, ex, state)
                    self.assertGreaterEqual(state.pos[0], 4.5)
                self.assertIn("move_to", ex.acts)

    def test_repeated_roofed_pit_landing_suspends_scout_until_conditions_change(self):
        world = _pit_world()
        # 建材顶板不在应急徒手开阶白名单；获取镐才能恢复这条路线。
        world.blocks[0, 49, 0] = "stone_bricks"
        ex, state = world.session()
        scout = make("scout_island")
        planner = RulePlanner({"scout_island": type(scout)}, ledger=())
        self.assertEqual(planner.choose(state).skill.name, "scout_island")

        with self.assertRaises(EnvBlocked) as caught:
            drive(scout, ex, state)
        self.assertEqual(caught.exception.missing_predicate, "mine_exit_pickaxe")
        self.assertEqual(caught.exception.wake_on, "pit_exit_or_inventory_changed")
        self.assertEqual(state.pos, [0.5, 47.0, 0.5])
        self.assertNotIn("dig", ex.acts)
        self.assertNotIn("place", ex.acts)
        planner.record_environment_block(scout, caught.exception, state)

        # A shuffle to the lower step is still the same pit; Tier 2 cannot
        # bring back scout merely by clearing tactical cooldowns either.
        world.st["pos"] = [-0.5, 46.0, 0.5]
        state.set_status(world.status())
        self.assertIsNone(planner.choose(state).skill)
        self.assertIsNone(planner.make_relocate_skill(state))

        # Obtaining a pick changes the available routes even without leaving.
        world.items["stone_pickaxe"] = 1
        state.set_inventory(world.inventory())
        choice = planner.choose(state)
        self.assertEqual(choice.skill.name, "scout_island")
        with self.assertRaisesRegex(Replan, "地下矿道已抬升"):
            drive(choice.skill, ex, state)
        self.assertFalse(any(
            op == "find_blocks" and args["types"] != ["crafting_table"]
            for op, args in world.calls
        ))
        self.assertGreater(state.pos[1], 47.0)
        self.assertIn("dig", ex.acts)

    def test_repeated_local_landing_does_not_skip_a_safe_alternative(self):
        world = _pit_world(roofed=False)
        world.blocks[-7, 48, 0] = "stone"  # within the dry pathfinder's two-block rise
        ex, state = world.session()
        drive(make("scout_island"), ex, state)
        self.assertNotIn([12.5, 50.0, 0.5], [args["pos"] for op, args in world.calls if op == "move_to"])
        self.assertEqual(state.pos, [-6.5, 49.0, 0.5])
        self.assertEqual(VISITED_ANCHORS, [(-6.5, 0.5)])

    def _spent_low_pit(self, *, table_error=None):
        # Open sky over the upper step keeps this on the ordinary pit path,
        # not the mine-return path. Adjacent rock still blocks further ascent.
        blocks = {
            (x, y, z): "stone"
            for x in range(-1, 3)
            for y in range(17, 24)
            for z in range(-1, 2)
        }
        for y in range(20, 24):
            del blocks[0, y, 0]
        for y in (19, 20, 21):
            del blocks[1, y, 0]
        blocks[18, 18, 0] = "stone"
        # A low doorway out of the pit gives the pathfinder a detour to the
        # station, without creating a new adjacent up-step for local recovery.
        for y in (19, 20):
            del blocks[1, y, 1]
        for x in range(1, 10):
            blocks[x, min(21, 17 + x), 2] = "blackstone"
        blocks[9, 21, 3] = "blackstone"
        blocks[9, 22, 3] = "crafting_table"
        table = (9.5, 22.0, 3.5)
        failures = {(18.5, 19.0, 0.5): "path_not_found"}
        if table_error:
            failures[table] = table_error
        world = ScoutFailureWorld(
            blocks=blocks, failures=failures, arrivals={table: (9.5, 22.0, 2.5)},
        )
        world.st["pos"] = [0.5, 20.0, 0.5]
        world.items.update(oak_planks=3, stick=3, cobblestone=128)
        KNOWN_TABLES.append(table)
        RECENT_RECOVERY_LANDINGS.extend([(1.5, 19.0, 0.5)] * 2)
        return world

    def test_repeated_low_pit_landing_tries_known_upper_route(self):
        world = self._spent_low_pit()
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertIn("move_to_recover", [step["op"] for step in steps])
        self.assertIn([9.5, 22.0, 3.5], [step["pos"] for step in steps if step["op"] == "move_to"])
        self.assertEqual(state.pos, [9.5, 22.0, 2.5])
        self.assertEqual(VISITED_ANCHORS, [(9.5, 2.5)])
        self.assertFalse(RECENT_RECOVERY_LANDINGS)

    def test_exhausted_upper_route_waits_for_pit_exit_or_inventory_change(self):
        for change in ("position", "inventory"):
            with self.subTest(change=change):
                reset_world_memo()
                world = self._spent_low_pit(table_error="path_not_found")
                ex, state = world.session()
                scout = make("scout_island")
                planner = RulePlanner({scout.name: type(scout)}, ledger=())
                self.assertEqual(planner.choose(state).skill.name, scout.name)
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(scout, ex, state)
                self.assertEqual(blocked.exception.missing_predicate, "safe_scout_route")
                self.assertEqual(state.pos, [0.5, 20.0, 0.5])
                self.assertEqual(ex.acts, ["move_to"] * 4)
                self.assertEqual(world.calls.count(("move_to", {"pos": [9.5, 22.0, 3.5]})), 1)
                planner.record_environment_block(scout, blocked.exception, state)
                self.assertIsNone(planner.choose(state).skill)

                if change == "position":
                    world.st["pos"] = [6.5, 20.0, 0.5]
                    state.set_status(world.status())
                else:
                    world.items["oak_planks"] += 1
                    state.invalidate_inventory()
                    state.refresh_inventory(world)
                self.assertEqual(planner.choose(state).skill.name, scout.name)

    def test_failed_farthest_candidate_yields_then_moves_to_alternative(self):
        world = ScoutFailureWorld(failures={(11.5, 64, 0.5): "path_not_found"})
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to", "move_to"])
        self.assertEqual(steps[0]["error_code"], "path_not_found")
        self.assertEqual([s["pos"] for s in steps], [[11.5, 64, 0.5], [6.5, 64, 0.5]])
        self.assertEqual(state.pos, [6.5, 64, 0.5])
        self.assertEqual(VISITED_ANCHORS, [(6.5, 0.5)])

    def test_timeout_cools_anchor_cluster_and_next_hop_prefers_nearer_ground(self):
        world = ScoutFailureWorld(
            blocks={(x, 63, 0): "grass_block" for x in (6, 8, 10, 11)},
            failures={(11.5, 64, 0.5): "timeout"},
        )
        ex, state = world.session()
        with (patch.object(voxel_cache_for(state), "_clock", return_value=0.0) as clock,
              patch.object(world, "move_to", wraps=world.move_to) as move):
            steps = drive(make("scout_island"), ex, state)
            self.assertEqual([s["pos"] for s in steps], [[11.5, 64, 0.5], [6.5, 64, 0.5]])
            self.assertEqual(steps[0]["error_code"], "timeout")
            self.assertEqual([c.kwargs["timeout"] for c in move.call_args_list], [12.0, 12.0])

            world.st["pos"] = [0.5, 64.0, 0.5]
            clock.return_value = 119.9
            steps = drive(make("scout_island"), ex, state)
            self.assertEqual([s["pos"] for s in steps], [[8.5, 64, 0.5]])

            world.st["pos"] = [0.5, 64.0, 0.5]
            clock.return_value = 120.0
            world.failures.clear()
            steps = drive(make("scout_island"), ex, state)
            self.assertEqual([s["pos"] for s in steps], [[11.5, 64, 0.5]])

    def test_early_stall_skips_same_heading_even_if_it_fills_the_prefetch_batch(self):
        north = {(x, 63, z): "grass_block" for x in range(-8, 9, 4) for z in range(-22, -9, 4)}
        world = ScoutFailureWorld(
            blocks={**north, (8, 63, 1): "grass_block"},
            failures={(x + 0.5, y + 1, z + 0.5): "stalled_early" for x, y, z in north},
        )
        ex, state = world.session()

        steps = drive(make("scout_island"), ex, state)

        self.assertEqual(len(steps), 2)
        self.assertLess(steps[0]["pos"][2], 0)
        self.assertEqual(steps[0]["error_msg"], "stalled_early")
        self.assertEqual(state.pos, [8.5, 64, 1.5])

    def test_adjacent_drop_stall_turns_to_a_different_safe_landing(self):
        east, west = (1.5, 63, 0.5), (-0.5, 63, 0.5)
        world = ScoutFailureWorld(
            blocks={(0, 63, 0): "stone", (1, 62, 0): "stone", (-1, 62, 0): "stone"},
            failures={east: "stalled_early"},
        )
        world.st["on_ground"] = True
        ex, state = world.session()

        steps = drive(make("scout_island"), ex, state)

        self.assertEqual([s["pos"] for s in steps], [list(east), list(west)])
        self.assertEqual(steps[0]["error_msg"], "stalled_early")
        self.assertEqual(state.pos, list(west))

    def test_recovery_heading_cooldown_outlasts_replan_and_slope_drift_then_expires(self):
        drop, next_drop = (0.5, 63, -0.5), (0.5, 62, -1.5)
        world = ScoutFailureWorld(
            blocks={(0, 63, 0): "stone", (0, 62, -1): "stone", (0, 61, -2): "stone",
                    (2, 63, 0): "grass_block"},
            failures={drop: "stalled_early", next_drop: "stalled_early"},
        )
        ex, state = world.session()
        now = 100.0
        with (patch.object(memo_for(state), "_clock", lambda: now),
              patch("mcagent.runtime.time.monotonic", lambda: now)):
            first = make("scout_island")
            with self.assertRaises(Replan):
                drive(first, ex, state)
            self.assertEqual(first.last["pos"], list(drop))
            self.assertEqual(first.last["error_msg"], "stalled_early")

            now += 40.0
            world.st["pos"] = list(drop)
            del world.blocks[(0, 63, 0)]
            world.invalidate_block_cache((0, 63, 0))
            before = list(ex.acts)
            with self.assertRaises(Replan):
                drive(make("scout_island"), ex, state)
            self.assertEqual(ex.acts, before)

            world.blocks[(-1, 62, -1)] = "stone"
            world.invalidate_block_cache((-1, 62, -1))
            steps = drive(make("scout_island"), ex, state)
            self.assertEqual([s["pos"] for s in steps], [[-0.5, 63, -0.5]])
            self.assertEqual(state.pos, [-0.5, 63, -0.5])

            now += 21.0
            world.st["pos"] = [0.5, 64, 0.5]
            world.blocks[(0, 63, 0)] = "stone"
            world.invalidate_block_cache((0, 63, 0))
            del world.failures[drop]
            steps = drive(make("scout_island"), ex, state)
            self.assertEqual([s["pos"] for s in steps], [list(drop)])
            self.assertEqual(state.pos, list(drop))

    def test_side_exposed_and_submerged_blocks_are_not_standing_positions(self):
        world = ScoutFailureWorld(blocks={
            (18, 63, 0): "grass_block", (18, 64, 0): "oak_log",
            (14, 63, 0): "sand", (14, 64, 0): "water",
            (10, 63, 0): "grass_block",
        })
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertEqual([s["pos"] for s in steps], [[10.5, 64, 0.5]])
        self.assertEqual(ex.acts, ["move_to"])

    def test_in_water_prefers_nearest_dry_land_over_farthest_destination(self):
        class ShoreWorld(ScoutFailureWorld):
            def move_to(self, *args, **kwargs):
                result = super().move_to(*args, **kwargs)
                if tuple(result["pos"]) == (6.5, 64.0, 0.5):
                    self.st.update(in_water=False, on_ground=True)
                return result

        world = ShoreWorld(blocks={
            (0, 64, 0): "water",
            (6, 63, 0): "sand",
            (7, 63, 2): "grass_block",
            (18, 63, 0): "grass_block",
        })
        world.st.update(in_water=True, submerged=False, on_ground=False)
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertEqual([step["pos"] for step in steps], [[6.5, 64, 0.5]])
        self.assertEqual(state.pos, [6.5, 64, 0.5])
        self.assertFalse(state.st["in_water"])
        self.assertTrue(state.st["on_ground"])

    def test_dry_land_prefers_farther_fresh_anchor_over_a_short_hop(self):
        world = ScoutFailureWorld(blocks={(x, 63, 0): "grass_block" for x in (0, 6, 17)})
        ex, state = world.session()
        # The older visit penalizes the far landing in the ordinary ranking
        # even though the landing is outside the 6-block revisit radius.
        VISITED_ANCHORS.append((24.5, 0.5))

        steps = drive(make("scout_island"), ex, state)

        self.assertEqual([step["pos"] for step in steps], [[17.5, 64, 0.5]])

    def test_brake_relocation_finishes_at_visited_landing_beyond_minimum_distance(self):
        target = (26.5, 64.0, 0.5)
        world = ScoutFailureWorld(blocks={(x, 63, 0): "grass_block" for x in range(27)})
        world.st["pos"][0] = 0.9
        ex, state = world.session()
        scout = make("scout_island")
        scout.chunk_wake_distance = scout.brake_relocation_distance = 24
        VISITED_ANCHORS.append((target[0], target[2]))
        move_to = world.move_to

        def stop_in_range(*args, **kwargs):
            if tuple(kwargs["pos"]) == target and kwargs["rng"] == 2:
                # G-2126: the target is 25.6 blocks away; the loose receipt stops at 23.6.
                world.arrivals[target] = (24.5, 64.0, 0.5)
            return move_to(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=stop_in_range):
            steps = drive(scout, ex, state)

        self.assertGreaterEqual(state.pos[0] - 0.9, 24)
        self.assertEqual(state.pos, list(target))
        final_hop = next(i for i, step in enumerate(steps) if tuple(step["pos"]) == target)
        self.assertEqual(steps[final_hop + 1:], [])

    def test_brake_relocation_does_not_retry_inner_anchors_from_canopy(self):
        target = (28.5, 64.0, 0.5)
        canopy = (27.5, 64.0, 0.5)
        blocks = {(x, 63, 0): "grass_block" for x in (*range(24), 28)}
        blocks[27, 63, 0] = "oak_leaves"
        world = ScoutFailureWorld(blocks=blocks, arrivals={target: canopy})
        ex, state = world.session()
        scout = make("scout_island")
        scout.chunk_wake_distance = scout.brake_relocation_distance = 24

        with self.assertRaises(Replan):
            drive(scout, ex, state)

        moves = [tuple(args["pos"]) for op, args in world.calls if op == "move_to"]
        self.assertEqual(moves[moves.index(target) + 1:], [])
        self.assertEqual(state.pos, list(canopy))

    def test_short_dry_revisit_does_not_complete_and_cools_the_attempted_anchor(self):
        world = ScoutFailureWorld(
            blocks={(0, 63, z): "grass_block" for z in (0, -3, -5)},
            arrivals={(0.5, 64, -4.5): (0.5, 64, -2.5)},
        )
        ex, state = world.session()
        VISITED_ANCHORS.append((0.5, -2.5))

        with self.assertRaisesRegex(Replan, "短跳"):
            drive(make("scout_island"), ex, state)
        self.assertEqual(state.pos, [0.5, 64.0, -2.5])
        self.assertEqual(VISITED_ANCHORS, [(0.5, -2.5)])

        world.st["pos"] = [0.5, 64, 0.5]
        with self.assertRaises(Replan):
            drive(make("scout_island"), ex, state)
        self.assertEqual([args["pos"] for op, args in world.calls if op == "move_to"], [[0.5, 64, -4.5]])

    def test_all_failed_candidates_preserve_error_and_limit_action_attempts(self):
        blocks = {(x, 63, 0): "grass_block" for x in (6, 10, 14, 18, 22)}
        failures = {(x + 0.5, 64, 0.5): "path_not_found" for x, _, _ in blocks}
        world = ScoutFailureWorld(blocks=blocks, failures=failures)
        ex, state = world.session()
        skill = make("scout_island")
        with self.assertRaisesRegex(EnvBlocked, "path_not_found"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, ["move_to"] * 3)
        self.assertEqual(skill.last["error_code"], "path_not_found")
        self.assertEqual(VISITED_ANCHORS, [])

    def test_repeated_failed_scouts_do_not_create_fictitious_visit_history(self):
        # ep-0004: repeated failures from below the surface used to mark each
        # unreachable destination visited, changing the next invocation's ranking.
        land = ((11, 0), (8, 7), (0, 11), (-8, 7), (-11, 0))
        blocks = {(x, 61, z): "grass_block" for x, z in land}
        blocks[0, 59, 0] = "stone"
        failures = {(x + 0.5, 62, z + 0.5): "path_not_found" for x, z in land}
        world = ScoutFailureWorld(blocks=blocks, failures=failures)
        world.st["pos"][1] = 60.0
        ex, state = world.session()
        real_visits = [(0.5, 0.5)]
        VISITED_ANCHORS.extend(real_visits)
        destinations = []
        for count in (3, 2, 0):
            before = len(world.calls)
            exc = EnvBlocked if count else Replan
            with self.assertRaisesRegex(exc, "path_not_found" if count else "未找到"):
                drive(make("scout_island"), ex, state)
            attempted = [tuple(args["pos"]) for op, args in world.calls[before:] if op == "move_to"]
            self.assertEqual(len(attempted), count)
            destinations.extend(attempted)
            self.assertEqual(VISITED_ANCHORS, real_visits)
        self.assertCountEqual(destinations, failures)
        self.assertEqual(ex.acts, ["move_to"] * 5)

    def test_fallback_success_records_observed_arrival_instead_of_requested_target(self):
        # A successful range=2 move can stop short on a different dry stance.
        world = ScoutFailureWorld(
            blocks={(x, 63, 0): "grass_block" for x in (4, 6, 11)},
            failures={(11.5, 64, 0.5): "path_not_found"},
            arrivals={(6.5, 64, 0.5): (4.5, 64, 0.5)},
        )
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertEqual([step["op"] for step in steps], ["move_to", "move_to"])
        self.assertEqual(steps[0]["error_code"], "path_not_found")
        self.assertEqual(steps[1]["pos"], [6.5, 64, 0.5])
        self.assertEqual(state.pos, [4.5, 64.0, 0.5])
        self.assertEqual(VISITED_ANCHORS, [(4.5, 0.5)])

    def test_failed_region_is_not_retried_at_neighboring_block(self):
        world = ScoutFailureWorld(
            blocks={(x, 63, 0): "grass_block" for x in (6, 10, 11)},
            failures={(11.5, 64, 0.5): "unreachable"},
        )
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertEqual([s["pos"] for s in steps], [[11.5, 64, 0.5], [6.5, 64, 0.5]])

    def test_abort_after_failed_move_starts_no_fallback_and_marks_no_visit(self):
        world = ScoutFailureWorld(failures={(11.5, 64, 0.5): "move_timeout"})
        ex, state = world.session()
        skill = make("scout_island")
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["error_code"], "move_timeout")
        skill.abort()
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(VISITED_ANCHORS, [])

    def test_safety_interruption_is_propagated_without_fallback(self):
        world = ScoutFailureWorld(failures={(11.5, 64, 0.5): "interrupted"})
        ex, state = world.session()
        with self.assertRaisesRegex(Replan, "interrupted"):
            drive(make("scout_island"), ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertEqual(VISITED_ANCHORS, [])

    def test_unloaded_candidate_is_skipped_without_navigation(self):
        class UnloadedWorld(ScoutFailureWorld):
            def get_block(self, pos):
                if pos[0] == 11:
                    raise ApiError("not_loaded", "injected unloaded standing space")
                return super().get_block(pos)

        world = UnloadedWorld()
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertEqual([s["pos"] for s in steps], [[6.5, 64, 0.5]])

    def test_surface_bounces_recover_locally_without_building_a_tower(self):
        for prior_landings in (1, 2):
            with self.subTest(prior_landings=prior_landings):
                reset_world_memo()
                # The far anchor is rejected, but there is safe level ground nearby.
                blocks = {(x, 69, z): "grass_block" for x in range(-2, 3) for z in range(-2, 3)}
                blocks[8, 69, 0] = "grass_block"
                world = ScoutFailureWorld(blocks=blocks, failures={(8.5, 70.0, 0.5): "path_not_found"})
                world.st["pos"] = [0.5, 70.0, 0.5]
                world.items["cobblestone"] = 64
                RECENT_RECOVERY_LANDINGS.extend([(0.5, 70.0, 0.5)] * prior_landings)
                ex, state = world.session()

                drive(make("scout_island"), ex, state)

                self.assertNotEqual(state.pos, [0.5, 70.0, 0.5])
                self.assertLessEqual(state.pos[1], 71.0)
                # The independent physical exit can place one local step after a repeat.
                self.assertLessEqual(ex.acts.count("place"), prior_landings - 1)
                self.assertTrue(all(
                    args["pos"][1] <= 71.0 for op, args in world.calls if op == "move_to"
                ))

    def test_surface_one_cell_pit_still_carves_stairs_to_the_rim(self):
        blocks = {(x, y, z): "dirt" for x in range(-3, 4) for z in range(-3, 4) for y in range(69, 73)}
        for y in range(70, 73):
            del blocks[0, y, 0]
        blocks[8, 76, 0] = "grass_block"  # Observed higher land, unreachable from inside the pit.
        world = ScoutFailureWorld(blocks=blocks)
        world.st["pos"] = [0.5, 70.0, 0.5]
        world.items["cobblestone"] = 64
        RECENT_RECOVERY_LANDINGS.append((0.5, 70.0, 0.5))
        ex, state = world.session()

        drive(make("scout_island"), ex, state)

        self.assertIn("dig", ex.acts)
        self.assertEqual(state.pos[1], 73.0)
        self.assertNotIn("place", ex.acts)

    def test_repeated_landing_in_walled_surface_pit_can_climb_without_a_higher_anchor(self):
        # Rooted dirt is a solid pit wall but not one of the scanned land anchors.
        blocks = {(x, y, z): "rooted_dirt" for x in range(-3, 4) for z in range(-3, 4) for y in range(69, 73)}
        for y in range(70, 73):
            del blocks[0, y, 0]
        # The local recovery steps down from the low side into the same pit.
        for y in (71, 72):
            del blocks[-1, y, 0]
        blocks[8, 70, 0] = "grass_block"
        world = ScoutFailureWorld(blocks=blocks, failures={(8.5, 71.0, 0.5): "path_not_found"})
        world.st["pos"] = [-0.5, 71.0, 0.5]
        world.items["cobblestone"] = 64
        RECENT_RECOVERY_LANDINGS.extend([(0.5, 70.0, 0.5)] * 2)
        ex, state = world.session()

        steps = drive(make("scout_island"), ex, state)

        self.assertIn([0.5, 70.0, 0.5], [s["pos"] for s in steps if s["op"] == "move_to_recover"])
        self.assertIn("dig", ex.acts)
        self.assertEqual(state.pos[1], 73.0)

    def test_surface_pillar_does_not_grow_even_with_a_higher_goal(self):
        blocks = {
            (0, 73, 0): "cobblestone",
            (0, 72, 0): "cobblestone",
            (1, 72, 0): "stone",  # A valid base for the old two-block step.
            (8, 80, 0): "grass_block",
        }
        world = ScoutFailureWorld(blocks=blocks)
        world.st["pos"] = [0.5, 74.0, 0.5]
        world.items["cobblestone"] = 64
        ex, state = world.session()

        drive(make("scout_island"), ex, state)

        self.assertNotIn("place", ex.acts)
        self.assertEqual(state.pos, [1.5, 73.0, 0.5])

    def test_above_sea_pit_trapped_climbs_staircase_instead_of_looping(self):
        # 复现 local-target T4-P2 实测缺陷：角色在 Y=67 地表凹坑（高于海平面 Y=62）持镐被围困，
        # 高位地表没有已观察的安全跨越路线，而水平脱困在同一凹坑内打转；须触发 1x2 阶梯向上脱困。
        blocks = {
            # 高位地表候选（全部不可直达）
            (10, 72, 0): "grass_block",
            (14, 72, 0): "grass_block",
            (18, 72, 0): "grass_block",
            # 脚下与凹坑内可水平挪动格 (0,67,1) 及其东侧石墙 (1,67,1)/(1,68,1)
            (0, 66, 0): "stone",
            (0, 66, 1): "stone",
            (1, 66, 0): "stone", (1, 67, 0): "stone", (1, 68, 0): "stone",
            (1, 66, 1): "stone", (1, 67, 1): "stone", (1, 68, 1): "stone",
            (-1, 66, 0): "stone", (-1, 67, 0): "stone", (-1, 68, 0): "stone",
            (-1, 66, 1): "stone", (-1, 67, 1): "stone", (-1, 68, 1): "stone",
            (0, 66, -1): "stone", (0, 67, -1): "stone", (0, 68, -1): "stone",
            (0, 66, 2): "stone", (0, 67, 2): "stone", (0, 68, 2): "stone",
        }
        world = _pit_with_unreachable_grass_exits(blocks)
        world.st["pos"] = [0.5, 67.0, 0.5]
        world.items["wooden_pickaxe"] = 1
        RECENT_RECOVERY_LANDINGS.extend([(0.5, 67.0, 0.5), (0.5, 67.0, 1.5)])
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertGreaterEqual(state.pos[1], 68.0)
        self.assertIn("dig", [s["op"] for s in steps])
        self._assert_only_rejected_remote_moves(steps, 10)
        self.assertEqual(list(RECENT_RECOVERY_LANDINGS), [])

    def test_pit_escape_without_pickaxe_uses_placeable_step_up(self):
        # 复现 local-target 木镐挖断后无镐场景：石壁无法徒手挖，但背包有 dirt/cobblestone 时须自动垫块爬升。
        blocks = {
            (10, 72, 0): "grass_block",
            (14, 72, 0): "grass_block",
            (18, 72, 0): "grass_block",
            (0, 66, 0): "stone",
            (0, 66, 1): "stone",
            (1, 66, 0): "stone", (1, 67, 0): "stone", (1, 68, 0): "stone",
            (1, 66, 1): "stone", (1, 67, 1): "stone", (1, 68, 1): "stone",
            (-1, 66, 0): "stone", (-1, 67, 0): "stone", (-1, 68, 0): "stone",
            (-1, 66, 1): "stone", (-1, 67, 1): "stone", (-1, 68, 1): "stone",
            (0, 66, -1): "stone", (0, 67, -1): "stone", (0, 68, -1): "stone",
            (0, 66, 2): "stone", (0, 67, 2): "stone", (0, 68, 2): "stone",
        }
        world = _pit_with_unreachable_grass_exits(blocks)
        world.st["pos"] = [0.5, 67.0, 0.5]
        world.items["dirt"] = 8
        RECENT_RECOVERY_LANDINGS.extend([(0.5, 67.0, 0.5), (0.5, 67.0, 1.5)])
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertGreaterEqual(state.pos[1], 68.0)
        self.assertIn("place", [s["op"] for s in steps])
        self._assert_only_rejected_remote_moves(steps, 10)
        self.assertEqual(list(RECENT_RECOVERY_LANDINGS), [])

    def test_underground_overhead_fake_move_success_climbs_but_cannot_scan_without_surface(self):
        from mcagent.skills.world_memo import memo_for

        # 正上方井口假成功后要改开阶梯，仅爬升数格仍不得扫描地表。
        class FakeOverheadMoveWorld(ScoutFailureWorld):
            def move_to(self, *args, **kwargs):
                dest = list(kwargs["pos"])
                # 模拟官方服务端：目标与当前同 X/Z 且高出 10+ 格时直接 ok=true 但不移动
                if abs(dest[0] - self.st["pos"][0]) <= 2.0 and abs(dest[2] - self.st["pos"][2]) <= 2.0 and dest[1] > self.st["pos"][1] + 2.0:
                    self.calls.append(("move_to", {"pos": dest}))
                    return {"pos": list(self.st["pos"])}
                return super().move_to(*args, **kwargs)

        blocks = {
            (0, 62, 0): "grass_block",  # 正上方地表
            (0, 51, 0): "stone",
            (1, 51, 0): "stone", (1, 52, 0): "stone", (1, 53, 0): "stone", (1, 54, 0): "stone",
            (-1, 51, 0): "stone", (-1, 52, 0): "stone", (-1, 53, 0): "stone",
            (0, 51, 1): "stone", (0, 52, 1): "stone", (0, 53, 1): "stone",
            (0, 51, -1): "stone", (0, 52, -1): "stone", (0, 53, -1): "stone",
        }
        world = FakeOverheadMoveWorld(blocks=blocks)
        world.st["pos"] = [0.5, 52.0, 0.5]
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        memo_for(state).set_mine_shaft([0, 63, 0], lowest_y=52, lowest_pos=[0, 52, 0])
        with self.assertRaisesRegex(Replan, "地下矿道已抬升"):
            drive(make("scout_island"), ex, state)
        self.assertEqual(world.calls[0], ("move_to", {"pos": [0.5, 63.0, 0.5]}))
        self.assertIn("dig", [op for op, _ in world.calls])
        self.assertFalse(any(op == "find_blocks" for op, _ in world.calls))
        self.assertGreater(state.pos[1], 52.5)

    def test_survey_island_spiral_blocks_after_all_waypoint_moves_fail_without_landmarks(self):
        # 有经检查的落脚点，但寻路全部失败且没有地标进展。

        class BlockedSurveyWorld(ScoutFailureWorld):
            def move_to(self, *args, pos, **kwargs):
                self.calls.append(("move_to", {"pos": list(pos)}))
                raise ApiError("path_not_found", "boxed in underground")

        blocks = {(x, 51, z): "stone" for x in range(-32, 33) for z in range(-32, 33)}
        world = BlockedSurveyWorld(blocks=blocks)
        world.st["pos"] = [0.5, 52.0, 0.5]
        world.st["dimension"] = "overworld"
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        memo = memo_for(state)
        for idx in range(2):
            memo.mark_sector_done(idx, dimension="overworld")
        with self.assertRaisesRegex(EnvBlocked, "全部移动受阻"):
            drive(make("survey_island", {"dimension": "overworld", "sectors": 2, "radius": 32}), ex, state)
        self.assertEqual(ex.acts, ["move_to", "move_to"])

    def test_deep_pit_without_pickaxe_climbs_multi_layer_alternating_step_up_to_rim(self):
        # 3 格深石坑（坑底站位 Y=60，坑壁 Y=60..62，坑沿站位 Y=63），无镐但有圆石：
        # 一次 scout_island 内应优先向上用两列交替 step_up_1x2 连续搭块并直接跨上坑沿，而非先水平乱走或只垫 1 格。
        blocks = {
            (10, 62, 0): "grass_block",
            (14, 62, 0): "grass_block",
            (18, 62, 0): "grass_block",
            # 1x2 坑底 (0, 59, 0) 与 (1, 59, 0)
            (0, 59, 0): "stone",
            (1, 59, 0): "stone",
        }
        # 四周 3 格高石墙（Y=60..62），坑沿顶面站位 Y=63
        for y in (59, 60, 61, 62):
            for x, z in ((-1, 0), (2, 0), (0, -1), (1, -1), (0, 1), (1, 1)):
                blocks[(x, y, z)] = "stone"
        world = _pit_with_unreachable_grass_exits(blocks)
        world.st["pos"] = [0.5, 60.0, 0.5]
        world.items["cobblestone"] = 12
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        place_steps = [s for s in steps if s["op"] == "place"]
        self.assertGreaterEqual(len(place_steps), 3)
        self.assertGreaterEqual(state.pos[1], 63.0)
        self._assert_only_rejected_remote_moves(steps, 10)

    def test_two_block_shallow_pit_detected_and_climbed_out(self):
        # 2 格深凹坑（坑底站位 Y=62，地表草块 Y=63 即站位 Y=64，差值刚好 2 格不可跳出）：
        # 必须按候选站位 y+1 > cur.y + 1.5 触发搭路爬升（修复旧版用方块 y 的差 1 漏判）。
        blocks = {
            (10, 63, 0): "grass_block",
            (14, 63, 0): "grass_block",
            (18, 63, 0): "grass_block",
            (0, 61, 0): "stone",
            (1, 61, 0): "stone",
        }
        for y in (61, 62, 63):
            for x, z in ((-1, 0), (2, 0), (0, -1), (1, -1), (0, 1), (1, 1)):
                blocks[(x, y, z)] = "stone"
        failures = {(x + 0.5, 64, 0.5): "path_not_found" for x in (10, 14, 18)}
        world = ScoutFailureWorld(blocks=blocks, failures=failures)
        world.st["pos"] = [0.5, 62.0, 0.5]
        world.items["dirt"] = 4
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertIn("place", [s["op"] for s in steps])
        self.assertGreaterEqual(state.pos[1], 64.0)

    def test_wide_pit_approaches_wall_before_pillaring_out_to_rim(self):
        # 较宽石坑（坑壁距起点 3 格，在 x=3 处，Y=60..62）：搭柱前先贴近坑壁，再交替垫高并跨上坑沿 Y=63。
        blocks = {
            (12, 62, 0): "grass_block",
            (16, 62, 0): "grass_block",
            (20, 62, 0): "grass_block",
        }
        # 坑底 x in [-2..2], z in [-1..1]
        for x in range(-2, 3):
            for z in range(-1, 2):
                blocks[(x, 59, z)] = "stone"
        # 东侧坑壁在 x=3，Y=60..62（顶面可站立于 Y=63）
        for y in (59, 60, 61, 62):
            for z in range(-1, 2):
                blocks[(3, y, z)] = "stone"
        world = _pit_with_unreachable_grass_exits(blocks)
        world.st["pos"] = [0.5, 60.0, 0.5]
        world.items["cobblestone"] = 12
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertIn("place", [s["op"] for s in steps])
        self.assertGreaterEqual(state.pos[1], 63.0)
        self.assertGreaterEqual(state.pos[0], 3.0)
        self._assert_only_rejected_remote_moves(steps, 12)

    def test_pit_escape_harvests_adjacent_soft_dirt_when_inventory_empty(self):
        # 2 格深石壁坑且背包全空无镐，但坑底旁边有一块安全泥土（下方有石托底）：
        # 先自动挖取泥土进包，再用 step_up_1x2 垫块爬上坑沿。
        blocks = {
            (10, 63, 0): "grass_block",
            (14, 63, 0): "grass_block",
            (18, 63, 0): "grass_block",
            (0, 61, 0): "stone",
            (1, 61, 0): "stone",
            (0, 61, 1): "dirt",
            (0, 60, 1): "stone",  # 泥土下方实心托底
        }
        for y in (61, 62, 63):
            for x, z in ((-1, 0), (2, 0), (0, -1), (1, -1), (1, 1), (-1, 1), (0, 2)):
                blocks[(x, y, z)] = "stone"
        failures = {(x + 0.5, 64, 0.5): "path_not_found" for x in (10, 14, 18)}
        world = ScoutFailureWorld(blocks=blocks, failures=failures)
        world.st["pos"] = [0.5, 62.0, 0.5]
        world.items.clear()
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        ops = [s["op"] for s in steps]
        self.assertIn("dig", ops)
        self.assertIn("place", ops)
        self.assertGreaterEqual(state.pos[1], 64.0)

    def test_official_goal_near_rng_does_not_cause_step_up_fake_success(self):
        # 复现官方服实测 264.9s->265.9s 缺陷：GoalNear(rng=1) 在水平距 0.8 <= rng 时原地返 ok=true 导致搭块后跳不上去；
        # 且地下洞穴 cands 仅含同层不可达石块（high_stand_ys 为空、attempts=1）时仍须立即触发多层搭路爬升而非水平来回走。
        import math

        class OfficialGoalNearWorld(ScoutFailureWorld):
            def move_to(self, *args, **kwargs):
                dest = list(kwargs["pos"])
                rng = float(kwargs.get("rng", 1))
                cur = list(self.st["pos"])
                if tuple(dest) not in self.failures and math.hypot(dest[0] - cur[0], dest[2] - cur[2]) <= rng:
                    self.calls.append(("move_to", {"pos": dest, "rng": rng}))
                    return {"pos": cur}
                return super().move_to(*args, **kwargs)

        blocks = {
            (6, 52, 0): "stone",  # 仅同层不可达石块候选（standing Y=53，high_stand_ys 为空）
            (0, 52, 0): "stone",
            (1, 52, 0): "stone",
        }
        for y in (52, 53, 54, 55):
            for x, z in ((-1, 0), (2, 0), (0, -1), (1, -1), (0, 1), (1, 1)):
                blocks[(x, y, z)] = "stone"
        world = OfficialGoalNearWorld(blocks=blocks, failures={(6.5, 53, 0.5): "path_not_found"})
        world.st["pos"] = [0.7, 53.0, 0.5]  # 距 [1.5, 54, 0.5] 水平仅 0.8 格
        world.items["cobblestone"] = 12
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertGreaterEqual(len([s for s in steps if s["op"] == "place"]), 3)
        self.assertGreaterEqual(state.pos[1], 56.0)

    def test_existing_one_block_ledge_does_not_stop_multi_layer_step_up(self):
        # 复现两格来回打转场景：旁边 (1, 53, 0) 已有 1 块垫脚石，Phase 1 未挖方块仅走上 Y=54 后，
        # 不得提前终止而跳过 Phase 2，必须继续两列交替 step_up_1x2 往上搭到坑沿 Y=57。
        blocks = {
            (6, 52, 0): "stone",
            (0, 52, 0): "stone",
            (1, 52, 0): "stone",
            (1, 53, 0): "cobblestone",  # 上一轮留下的 1 块垫脚石
        }
        for y in (52, 53, 54, 55, 56):
            for x, z in ((-1, 0), (2, 0), (0, -1), (1, -1), (0, 1), (1, 1)):
                blocks[(x, y, z)] = "stone"
        world = ScoutFailureWorld(blocks=blocks, failures={(6.5, 53, 0.5): "path_not_found"})
        world.st["pos"] = [0.5, 53.0, 0.5]
        world.items["cobblestone"] = 12
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertIn("place", [s["op"] for s in steps])
        self.assertGreaterEqual(state.pos[1], 57.0)

    def test_sand_gravel_roof_pit_falls_back_and_climbs_out(self):
        # 沙滩/砂砾坑：西侧顶为 water（严格禁挖），其余三面顶为 sand/gravel（降级备选可挖），须成功向上挖出且绝不碰水侧。
        blocks = {
            (10, 63, 0): "grass_block",
            (14, 63, 0): "grass_block",
            (18, 63, 0): "grass_block",
            (0, 59, 0): "sandstone",
            # 西侧 (-1) 顶上有水，必须避开
            (-1, 60, 0): "sand", (-1, 61, 0): "sand", (-1, 62, 0): "sand", (-1, 63, 0): "water",
            # 东/南/北三面顶上均为 sand/gravel
            (1, 60, 0): "sand", (1, 61, 0): "sand", (1, 62, 0): "sand", (1, 63, 0): "sand",
            (0, 60, 1): "gravel", (0, 61, 1): "gravel", (0, 62, 1): "gravel", (0, 63, 1): "gravel",
            (0, 60, -1): "sand", (0, 61, -1): "sand", (0, 62, -1): "sand", (0, 63, -1): "sand",
        }
        world = _pit_with_unreachable_grass_exits(blocks)
        world.st["pos"] = [0.5, 60.0, 0.5]
        world.items.clear()
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertGreaterEqual(state.pos[1], 61.0)
        dug_positions = [s["pos"] for s in steps if s["op"] == "dig"]
        self.assertTrue(dug_positions)
        self.assertTrue(all(p[0] != -1 for p in dug_positions))
        self._assert_only_rejected_remote_moves(steps, 10)

    def test_protected_zone_pit_walks_out_of_protection_then_climbs(self):
        # 角色位于已知保护区 (0, 0) 半径 6 格内，东侧通道延伸到保护区外（x=7）后遇到坑壁（x=8）：
        # 须先移出保护区边界再开阶梯向上脱困。
        from mcagent.loop.starter_skills import PROTECTED_ZONES

        blocks = {
            (16, 63, 0): "grass_block",
            (20, 63, 0): "grass_block",
            (24, 63, 0): "grass_block",
        }
        for x in range(0, 8):
            blocks[(x, 59, 0)] = "stone"
        # 保护区外 x=8 处有可挖坑壁（Y=60..62）
        for y in (59, 60, 61, 62):
            blocks[(8, y, 0)] = "dirt"
        world = _pit_with_unreachable_grass_exits(blocks)
        world.st["pos"] = [0.5, 60.0, 0.5]
        PROTECTED_ZONES.append((0.0, 0.0))
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        self.assertGreater(state.pos[0], 6.0)
        self.assertGreaterEqual(state.pos[1], 61.0)
        digs = [s["pos"] for s in steps if s["op"] == "dig"]
        self.assertTrue(digs)
        self.assertTrue(all(pos[0] > 6.0 for pos in digs))
        self._assert_only_rejected_remote_moves(steps, 16)

    def test_pickaxe_harvests_adjacent_stone_for_step_up_when_no_placeables(self):
        # 背包有石镐但 0 垫块，四周坑壁顶上有水无法开阶梯，坑底旁边有安全托底石头：
        # 须装备石镐挖取石头获得圆石进包，再用 step_up_1x2 垫块爬上坑沿。
        blocks = {
            (10, 61, 0): "grass_block",
            (14, 61, 0): "grass_block",
            (18, 61, 0): "grass_block",
            (0, 59, 0): "stone",
            (1, 59, 0): "stone",
            (0, 59, 1): "stone",
            (0, 58, 1): "stone",  # 托底石块
        }
        # 2 格深石壁（Y=60, 61），在所有墙顶上方 Y=63 放水阻止 Phase 1 挖阶梯，迫使走 Phase 2 挖石取材 + 搭块爬升
        for x, z in ((-1, 0), (2, 0), (0, -1), (1, -1), (1, 1), (-1, 1), (0, 2)):
            blocks[(x, 59, z)] = "stone"
            blocks[(x, 60, z)] = "stone"
            blocks[(x, 61, z)] = "stone"
            blocks[(x, 63, z)] = "water"
        blocks[(0, 58, -1)] = "stone"
        failures = {(x + 0.5, 62, 0.5): "path_not_found" for x in (10, 14, 18)}
        world = ScoutFailureWorld(blocks=blocks, failures=failures)
        world.st["pos"] = [0.5, 60.0, 0.5]
        world.items.clear()
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        steps = drive(make("scout_island"), ex, state)
        ops = [s["op"] for s in steps]
        self.assertIn("equip", ops)
        self.assertIn("dig", ops)
        self.assertIn("place", ops)
        self.assertGreaterEqual(state.pos[1], 62.0)

    def test_underground_staircase_digs_continuously_up_to_surface_without_stopping_at_two(self):
        # 地下 Y=54 持石镐（目标地表 Y=61）：一次 scout_island 内应连续挖阶梯直抵地表附近（>=6 级），
        # 不再每挖 2 级就退出重规划，且阶梯开挖使用 collect=False 避免每块额外触发捡掉落物寻路。
        dig_collect_flags = []

        class TrackDigWorld(ScoutFailureWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                dig_collect_flags.append(bool(collect))
                return super().dig(pos, collect=collect, stop_on=stop_on)

        blocks = {
            (18, 60, 0): "grass_block",
            (22, 60, 0): "grass_block",
        }
        for x in range(-2, 10):
            for y in range(53, 61):
                for z in range(-2, 3):
                    blocks[(x, y, z)] = "stone"
        del blocks[(0, 54, 0)]
        del blocks[(0, 55, 0)]
        world = TrackDigWorld(
            blocks=blocks,
            failures={(18.5, 61, 0.5): "path_not_found", (22.5, 61, 0.5): "path_not_found"},
        )
        world.st["pos"] = [0.5, 54.0, 0.5]
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        drive(make("scout_island"), ex, state, max_steps=60)
        self.assertGreaterEqual(state.pos[1], 60.0)
        self.assertTrue(dig_collect_flags)
        self.assertTrue(all(flag is False for flag in dig_collect_flags))

    def test_mine_return_climb_out_stairs_uses_batch_prefetch_and_tight_rng(self):
        # 验证 mine_return._climb_out_stairs 启用并发批查 get_blocks_batch 且用 rng=0.4 避免官方服 GoalNear(rng=1) 假成功
        import math
        from mcagent.skills.mine_return import _climb_out_stairs

        class BatchOfficialClimbWorld(ScoutFailureWorld):
            def __init__(self, **kw):
                super().__init__(**kw)
                self.batch_calls = 0

            def get_blocks_batch(self, positions, max_workers=8, use_cache=True):
                self.batch_calls += 1
                return {tuple(p): self.get_block(p) for p in positions}

            def move_to(self, *args, **kwargs):
                dest = list(kwargs["pos"])
                rng = float(kwargs.get("rng", 1))
                cur = list(self.st["pos"])
                if math.hypot(dest[0] - cur[0], dest[2] - cur[2]) <= rng:
                    return {"pos": cur}
                return super().move_to(*args, **kwargs)

        blocks = {}
        for x in range(-2, 8):
            for y in range(52, 60):
                for z in range(-2, 3):
                    blocks[(x, y, z)] = "stone"
        del blocks[(0, 54, 0)]
        del blocks[(0, 55, 0)]
        world = BatchOfficialClimbWorld(blocks=blocks)
        world.st["pos"] = [0.7, 54.0, 0.5]  # 水平距 [1.5, 55, 0.5] 仅 0.8 <= rng=1
        world.items["stone_pickaxe"] = 1
        ex, state = world.session()
        drive(_climb_out_stairs(ex, state, target_y=60.0, max_steps=6), ex, state, max_steps=40)
        self.assertGreater(world.batch_calls, 0)
        self.assertGreaterEqual(state.pos[1], 58.0)


if __name__ == "__main__":
    unittest.main()
