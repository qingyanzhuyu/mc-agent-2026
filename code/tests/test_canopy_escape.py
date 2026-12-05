from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import Skill, make
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.camp_access import withdraw_on_backoff
from mcagent.skills.canopy_escape import canopy_candidate
from mcagent.skills.camp_base import _reach_chest_for_withdraw
from mcagent.skills.night_shelter import NightShelter, NightShelterSiteBlocked
from mcagent.skills.testing import GridWorld, drive


class CanopyWorld(GridWorld):
    def wait_ready(self, timeout=120):
        return self.status()

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        if collect or set(stop_on or ()) != {"hurt", "death"}:
            raise AssertionError("Tree cuts must stop on hurt/death and not collect")
        x, y, z = map(math.floor, self.st["pos"])
        receipt = super().dig(pos, collect, stop_on=stop_on)
        if tuple(pos) == (x, y - 1, z):
            # Script the next observed stance after removing the current tread.
            floor_y = max((by for bx, by, bz in self.blocks if (bx, bz) == (x, z) and by < y - 1),
                          default=-64)
            if y - (floor_y + 1) > (3 if self.st["health"] <= 4 else 4):
                raise AssertionError("Dug out the only support above an unsafe drop")
            self.st["pos"][1] = float(floor_y + 1)
        return receipt

    def move_to(self, *args, pos=None, **kwargs):
        x, y, z = map(math.floor, self.st["pos"])
        tx, ty, tz = map(math.floor, pos)
        if (not 0 < max(abs(tx - x), abs(tz - z)) <= 1
                or not -1 <= y - ty <= (3 if self.st["health"] <= 4 else 4)):
            raise AssertionError("Not a short, adjacent step")
        if ty > y and self.blocks.get((x, y + 2, z), "air") != "air":
            raise AssertionError("No headroom to step up")
        wet = self.blocks.get((tx, ty, tz)) == "water"
        if any(self.blocks.get((tx, h, tz), "air") != "air" for h in range(ty + wet, max(y, ty) + 2)):
            raise AssertionError("Moved before clearing the descent column")
        floor = self.blocks.get((tx, ty - 1, tz), "")
        if (floor not in ("dirt", "mangrove_roots", "cobblestone", "crafting_table")
                and not floor.endswith(("_leaves", "_log"))):
            raise AssertionError("No solid tread in the fixture")
        # Update the stance reported by the deterministic move receipt.
        self.st.update(on_ground=not wet, in_water=wet)
        return super().move_to(*args, pos=pos, **kwargs)


def birch_world(floor_y=77):
    return CanopyWorld(pos=(0.5, 82, 0.5), blocks={
        **{(x, 81, z): "birch_leaves" for x in (0, 1) for z in (0, 1)},
        **{(x, floor_y, z): "dirt" for x in range(-4, 5) for z in range(-4, 5)},
        **{(x, y, z): "birch_leaves" for x, z in ((-1, 0), (1, 0), (0, -1), (0, 1)) for y in (82, 83)},
    })


def high_spruce_world(*, pads=6, anchor="spruce_log"):
    world = CanopyWorld(pos=(0.5, 71, 0.5), items={"cobblestone": pads, "stone_pickaxe": 1}, blocks={
        (0, 70, 0): "spruce_leaves", (1, 69, 1): anchor, (2, 66, 0): "spruce_leaves", (3, 64, 0): "dirt",
    })
    world.st.update(is_day=False, time_of_day=18000, health=11, food=13)
    return world


def repeated_scout_pit():
    return EnvBlocked(
        "探索反复落在同一凹坑，其他安全出口和上阶均未能脱困",
        missing_predicate="safe_scout_route", searched_volume="近场落脚点", wake_on="pit_exit_or_inventory_changed",
    )


class FailedScout(Skill):
    name = "scout_island"
    goal = "scout"

    def run(self, ex, state):
        raise repeated_scout_pit()


class FailedSkill(Skill):
    def __init__(self, name, code="stalled", message="stalled_early", dx=0):
        self.name = self.goal = name
        self.error = ApiError(code, message)
        self.dx = dx
        super().__init__()

    def run(self, ex, state):
        ex.client.st["pos"][0] += self.dx
        raise Replan(str(self.error)) from self.error


class CanopyEscapeTests(unittest.TestCase):
    def run_loop(self, world, skills, *, clock=lambda: 10.0, min_verified="offline", start_off_canopy=False):
        ex, state = world.session()
        crown = world.st["pos"]
        if start_off_canopy:
            world.st["pos"] = [0.5, 82.0, 8.5]
            world.blocks[0, 81, 8] = "dirt"
            state.set_status(world.status())
        planner = CampaignPlanner(registry={NightShelter.name: NightShelter}, ledger=(), min_verified=min_verified)
        decisions = (PlanDecision(skill, "rule", "test") for skill in skills)
        stop = PlanDecision(None, "idle", "test done", stop_episode=True)
        cfg = LoopConfig(enable_monitor=False, enable_mob_relog=False, enable_roadside_scan=False)

        def select(*_):
            nonlocal start_off_canopy
            if start_off_canopy:
                start_off_canopy = False
                world.st["pos"] = crown
                state.set_status(world.status())
            return next(decisions, stop)

        with patch.dict(_COOLDOWN, clear=True), patch.object(planner, "select", side_effect=select):
            return MainLoop(world, state, ex, planner, config=cfg, clock=clock, log=lambda _: None).run()

    def assert_dry_landing(self, world):
        x, y, z = map(math.floor, world.st["pos"])
        self.assertEqual(world.blocks.get((x, y - 1, z)), "dirt")
        self.assertTrue(world.st["on_ground"])
        self.assertFalse(world.st.get("in_water"))

    def test_ground_with_leaves_in_only_one_direction_is_not_a_candidate(self):
        world = GridWorld(blocks={
            (0, 63, 0): "grass_block", (1, 64, 0): "oak_leaves", (1, 65, 0): "oak_leaves",
        })
        ex, state = world.session()
        self.assertFalse(canopy_candidate(ex, state, world.status(), dispatch=True))

    def test_two_canopy_walls_require_no_open_solid_neighbor(self):
        for floor, expected in (("grass_block", False), ("water", True)):
            with self.subTest(floor=floor):
                world = GridWorld(blocks={
                    (0, 63, 0): "grass_block", (1, 64, 0): "oak_leaves",
                    (0, 65, 1): "vine", (-1, 63, 0): floor,
                })
                ex, state = world.session()
                self.assertEqual(canopy_candidate(ex, state, world.status(), dispatch=True), expected)

    def test_leaf_and_hanging_support_remain_dispatch_candidates(self):
        for support in ("oak_leaves", "pale_hanging_moss"):
            with self.subTest(support=support):
                world = GridWorld(blocks={(0, 63, 0): support})
                ex, state = world.session()
                self.assertTrue(canopy_candidate(ex, state, world.status(), dispatch=True))

    def test_airborne_pose_with_short_landing_remains_a_candidate(self):
        world = GridWorld(blocks={(0, 61, 0): "grass_block"})
        world.st["on_ground"] = False
        ex, state = world.session()
        self.assertTrue(canopy_candidate(ex, state, world.status(), dispatch=True))

    def test_first_dispatch_descends_before_night_shelter_or_other_work(self):
        for support in ("birch_leaves", "mangrove_roots"):
            with self.subTest(support=support):
                world = birch_world()
                world.blocks[0, 81, 0] = support
                # Ordinary night shelter is due, but this is not a critical-HP hazard.
                world.st.update(is_day=False, health=9)

                def choices():
                    self.assert_dry_landing(world)
                    yield from ()

                result = self.run_loop(world, choices())
                self.assertEqual((result.skills_completed, result.skills_replan), (1, 0))
                self.assertEqual([op for op, _ in world.calls], ["dig", "dig", "move_to"])

    def test_respawn_rearms_descent_but_obeys_same_cell_cooldown(self):
        for respawn_at, expected_descents in ((54.9, 1), (55.0, 2)):
            with self.subTest(respawn_at=respawn_at):
                world = birch_world()
                crown, original_blocks = world.st["pos"], world.blocks.copy()
                now = [10.0]

                def choices():
                    self.assert_dry_landing(world)
                    now[0] = respawn_at
                    world.st["pos"] = crown.copy()  # Auto-respawn completed before the next /status.
                    world.blocks.update(original_blocks)
                    yield FailedSkill("work", "dead", "died during work")
                    if expected_descents == 2:
                        self.assert_dry_landing(world)
                    else:
                        self.assertEqual(world.st["pos"], crown)

                result = self.run_loop(world, choices(), clock=lambda: now[0])
                self.assertEqual(result.deaths_recovered, 1)
                self.assertEqual(result.skills_completed, expected_descents)
                self.assertEqual([op for op, _ in world.calls], ["dig", "dig", "move_to"] * expected_descents)

    def test_session_recovery_without_death_descends_before_next_selection(self):
        world = birch_world()
        crown = world.st["pos"]
        world.st["pos"] = [0.5, 82.0, 8.5]
        world.blocks[0, 81, 8] = "dirt"

        def choices():
            world.st["pos"] = crown
            yield FailedSkill("work", "not_connected", "lost session")
            self.assert_dry_landing(world)

        result = self.run_loop(world, choices())
        self.assertEqual((result.deaths_recovered, result.skills_completed), (0, 1))
        self.assertEqual([op for op, _ in world.calls], ["dig", "dig", "move_to"])

    def test_completed_descent_cools_down_nearby_same_level_reconnects(self):
        for dx, dy, dz, reconnect_at, expected_descents in (
            (4, 0, 0, 54.9, 1),
            (4, 0, 0, 55.0, 2),
            (5, 0, 0, 54.9, 2),
            (3, 0, 3, 54.9, 2),
            (4, 1, 0, 54.9, 2),
        ):
            with self.subTest(offset=(dx, dy, dz), reconnect_at=reconnect_at):
                world = birch_world()
                relocated_crown = [0.5 + dx, 82.0 + dy, 0.5 + dz]
                relocated_blocks = {(x + dx, y + dy, z + dz): name for (x, y, z), name in world.blocks.items()}
                now = [10.0]

                def choices():
                    self.assert_dry_landing(world)
                    now[0] = reconnect_at
                    world.st["pos"] = relocated_crown.copy()
                    world.blocks = relocated_blocks
                    yield FailedSkill("work", "not_connected", "lost session")
                    if expected_descents == 1:
                        self.assertEqual(world.st["pos"], relocated_crown)
                    else:
                        self.assert_dry_landing(world)

                result = self.run_loop(world, choices(), clock=lambda: now[0])
                self.assertEqual(result.skills_completed, expected_descents)
                self.assertEqual([op for op, _ in world.calls], ["dig", "dig", "move_to"] * expected_descents)

    def test_three_cross_skill_stalls_escape_birch_crown_before_next_selection(self):
        world = birch_world()

        def choices():
            yield FailedSkill("storage", "stalled", "stalled_early")
            self.assertFalse(world.calls)
            yield FailedSkill("creaking", "path_not_found", "no path")
            self.assertFalse(world.calls)
            yield FailedSkill("honey", "stalled", "stalled_early")
            x, y, z = map(math.floor, world.st["pos"])
            self.assertEqual(y, 78)
            self.assertEqual(world.blocks[x, y - 1, z], "dirt")

        result = self.run_loop(world, choices(), start_off_canopy=True)
        self.assertEqual(result.skills_replan, 3)
        self.assertEqual(result.skills_completed, 1)
        self.assertEqual([op for op, _ in world.calls], ["dig", "dig", "move_to"])

    def test_same_place_scout_pit_counts_toward_canopy_retry(self):
        world = birch_world()

        def choices():
            yield FailedSkill("first")
            yield FailedScout()
            self.assertFalse(world.calls)
            yield FailedScout()
            self.assert_dry_landing(world)

        result = self.run_loop(world, choices(), start_off_canopy=True)
        self.assertEqual(result.skills_completed, 1)

    def test_high_spruce_uses_anchored_pad_without_calling_it_ground(self):
        for health in (11, 4):
            with self.subTest(health=health):
                world = high_spruce_world()
                world.st["health"] = health
                ex, state = world.session()
                drive(make("descend_canopy", {}), ex, state)
                self.assert_dry_landing(world)
                self.assertEqual([op for op, _ in world.calls], ["place", "move_to", "move_to", "move_to"])
                self.assertEqual(world.blocks[1, 69, 0], "cobblestone")
                self.assertEqual(world.blocks[1, 69, 1], "spruce_log")

    def test_high_spruce_does_not_step_on_unconfirmed_pad(self):
        world = high_spruce_world()
        ex, state = world.session()
        with patch.object(world, "place", return_value={"placed": "cobblestone"}):
            with self.assertRaisesRegex(Replan, "踏板未确认"):
                drive(make("descend_canopy", {}), ex, state)
        self.assertEqual(ex.acts, ["place"])
        self.assertEqual(world.st["pos"], [0.5, 71, 0.5])

    def test_high_spruce_keeps_snowy_workstation_as_perch_not_exit(self):
        blocks = {
            (0, 70, 0): "spruce_leaves", (0, 70, 1): "spruce_leaves",
            (0, 71, 1): "crafting_table", (0, 72, 1): "snow",
            (1, 68, 1): "spruce_leaves", (2, 65, 1): "spruce_leaves", (3, 63, 1): "dirt",
        }
        for pos in ((0.5, 71, 0.5), (0.5, 72, 1.5)):
            with self.subTest(pos=pos):
                world = CanopyWorld(pos=pos, blocks=blocks)
                world.st["is_day"] = False
                ex, state = world.session()
                drive(make("descend_canopy", {}), ex, state)
                self.assert_dry_landing(world)
                self.assertEqual(world.blocks[0, 71, 1], "crafting_table")
                if pos[1] == 71:
                    self.assertNotIn((0, 72, 1), world.blocks)

    def test_high_spruce_refuses_unanchored_pad_or_insufficient_stock(self):
        for pads, anchor in ((6, "air"), (6, "water"), (5, "spruce_log")):
            with self.subTest(pads=pads, anchor=anchor):
                world = high_spruce_world(pads=pads, anchor=anchor)
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(make("descend_canopy", {}), ex, state)
                self.assertFalse(world.calls)

    def test_high_spruce_descends_trunk_one_verified_tread_at_a_time(self):
        world = CanopyWorld(pos=(0.5, 71, 0.5), items={"stone_axe": 1}, blocks={
            (0, 70, 0): "spruce_leaves",
            **{(0, y, 0): "spruce_log" for y in (68, 67, 66)},
            (0, 64, 0): "dirt",
        })
        ex, state = world.session()
        drive(make("descend_canopy", {}), ex, state)
        self.assert_dry_landing(world)
        self.assertEqual([(op, call["pos"][1]) for op, call in world.calls],
                         [("dig", height) for height in (70, 68, 67, 66)])

    def test_night_guard_retries_canopy_after_blocked_scout_but_not_in_danger(self):
        world = high_spruce_world()
        ex, state = world.session()
        registry = {name: type(make(name, {})) for name in ("night_shelter", "descend_canopy", "scout_island")}
        rules = CampaignPlanner(ledger=(), registry=registry, min_verified="offline").rules
        rules.record_environment_block(make("night_shelter", {}), NightShelterSiteBlocked(
            "无安全封口位", floor="spruce_leaves", searched_volume="近场",
        ), state)
        rules.record_environment_block(make("scout_island", {"radius": 12}), repeated_scout_pit(), state)

        def guard():
            return rules._night_surface_guard(state, state.snapshot(), "夜间低血无粮")

        world.st["nearest_hostile"] = {"name": "zombie", "dist": 11}
        state.set_status(world.status())
        self.assertIsNone(guard().skill)
        world.st["nearest_hostile"] = None
        state.set_status(world.status())
        with patch.dict(_COOLDOWN, {"survive:descend_canopy": math.inf}):
            decision = guard()
            self.assertIsNotNone(decision)
            self.assertEqual(decision.skill.name, "descend_canopy")
            second = guard()  # Same blocked stance: do not bypass the normal cooldown repeatedly.
            self.assertTrue(second is None or second.skill is None)
            drive(decision.skill, ex, state)
        self.assert_dry_landing(world)
        rules.record_skill_outcome(decision.skill.name, ok=True, count_for_stop_loss=False)
        self.assertIsInstance(guard().skill, NightShelter)

    def test_mangrove_cage_cuts_a_two_block_gap_then_exits(self):
        blocks = {(x, 63, z): "dirt" for x in range(-4, 5) for z in range(-4, 5)}
        for x, z in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            blocks[x, 64, z] = "mangrove_roots"
            blocks[x, 65, z] = "mangrove_leaves"
        world = CanopyWorld(blocks=blocks)
        ex, state = world.session()
        self.assertTrue(canopy_candidate(ex, state, world.status(), dispatch=True))
        drive(make("descend_canopy", {}), ex, state)
        self.assertEqual(ex.acts[:3], ["dig", "dig", "move_to"])
        head, feet = [tuple(call["pos"]) for _, call in world.calls[:2]]
        self.assertEqual(head, (feet[0], feet[1] + 1, feet[2]))
        self.assertGreaterEqual(math.dist(world.st["pos"], (0.5, 64, 0.5)), 3)

    def test_seven_block_descent_requires_an_intermediate_tread(self):
        world = birch_world(floor_y=74)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(make("descend_canopy", {}), ex, state)
        self.assertFalse(world.calls)
        world.blocks[-1, 77, 0] = "birch_leaves"
        drive(make("descend_canopy", {}), ex, state)
        self.assertEqual([call["pos"][1] for op, call in world.calls if op == "move_to"], [78, 75])

    def test_low_health_caps_vertical_and_side_drops_at_three(self):
        for dx in (0, 1):
            for health, drop, succeeds in ((4.0, 4, False), (4.0, 3, True), (4.1, 4, True)):
                with self.subTest(dx=dx, health=health, drop=drop):
                    world = CanopyWorld(pos=(0.5, 82, 0.5), blocks={
                        (0, 81, 0): "birch_leaves", (dx, 81 - drop, 0): "dirt",
                    })
                    world.st["health"] = health
                    ex, state = world.session()
                    if succeeds:
                        drive(make("descend_canopy", {}), ex, state)
                        self.assertEqual(world.st["pos"], [dx + 0.5, 82 - drop, 0.5])
                    else:
                        with self.assertRaises(Replan):
                            drive(make("descend_canopy", {}), ex, state)
                        self.assertFalse(world.calls)

    def test_long_drop_from_mangrove_roots_uses_a_pad_before_cutting(self):
        root, pad = (0, 68, 0), (0, 67, 0)
        world = CanopyWorld(pos=(0.5, 69, 0.5), items={"cobblestone": 1}, blocks={
            root: "mangrove_roots", (0, 64, 0): "dirt",
            (0, 68, 1): "mangrove_leaves", (1, 68, 1): "mangrove_leaves", (0, 67, -1): "dirt",
            (0, 69, -1): "mangrove_log",  # The pad anchor is not a walkable exit.
        })
        world.st["health"] = 4.0
        ex, state = world.session()
        drive(make("descend_canopy", {}), ex, state)
        edits = [(op, tuple(call["pos"])) for op, call in world.calls if op in ("dig", "place")]
        self.assertEqual(edits, [("place", pad), ("dig", root)])
        self.assertEqual(world.st["pos"], [0.5, 68, 0.5])
        self.assertEqual(world.blocks[pad], "cobblestone")

    def test_diagonal_perch_requires_clear_corners_before_descending(self):
        for support in ("mangrove_leaves", "mangrove_log"):
            for obstructed in (False, True):
                with self.subTest(support=support, obstructed=obstructed):
                    blocks = {(0, 81, 0): "dirt", (1, 81, 1): support,
                              (-1, 82, 0): "birch_leaves", (0, 82, -1): "birch_leaves",
                              (1, 78, 1): "dirt", (2, 78, 1): "dirt"}
                    if obstructed:
                        blocks[1, 83, 0] = "birch_log"
                    world = CanopyWorld(pos=(0.5, 82, 0.5), blocks=blocks)
                    world.st["health"] = 4.0
                    ex, state = world.session()
                    if obstructed:
                        with self.assertRaises(Replan):
                            drive(make("descend_canopy", {}), ex, state)
                        self.assertFalse(world.calls)
                    else:
                        drive(make("descend_canopy", {}), ex, state)
                        self.assertEqual(world.calls[0][1]["pos"], (1.5, 82, 1.5))
                        self.assert_dry_landing(world)

    def test_shallow_water_requires_daylight_and_a_dry_exit(self):
        for daytime, bank in ((True, True), (True, False), (False, True)):
            with self.subTest(daytime=daytime, bank=bank):
                blocks = {(0, 81, 0): "birch_leaves", (1, 79, 0): "water", (1, 78, 0): "dirt"}
                if bank:
                    blocks[2, 78, 0] = "dirt"
                world = CanopyWorld(pos=(0.5, 82, 0.5), blocks=blocks)
                world.st["is_day"] = daytime
                ex, state = world.session()
                if daytime and bank:
                    drive(make("descend_canopy", {}), ex, state)
                    self.assertEqual([call["pos"] for op, call in world.calls if op == "move_to"],
                                     [(1.5, 79, 0.5), (2.5, 79, 0.5)])
                else:
                    with self.assertRaises(Replan):
                        drive(make("descend_canopy", {}), ex, state)
                    self.assertFalse(world.calls)

    def test_same_cell_cooldown_survives_more_stalls_until_45_seconds(self):
        world = birch_world(floor_y=74)
        now = [10.0]

        def choices():
            for i in range(9):
                if i == 6:
                    now[0] += 44.9
                if i == 7:
                    now[0] += 0.1
                yield FailedSkill(f"stall_{i}")

        result = self.run_loop(world, choices(), clock=lambda: now[0], start_off_canopy=True)
        self.assertEqual(result.skills_replan, 11)  # Nine stalls, two failed recoveries.
        self.assertFalse(world.calls)

    def test_movement_and_unrelated_failures_break_the_streak(self):
        for middle in (FailedSkill("moved", dx=2), FailedSkill("other", "missing_item", "no tool")):
            with self.subTest(middle=middle.name):
                world = birch_world()
                result = self.run_loop(world, [FailedSkill("first"), middle, FailedSkill("last")],
                                       start_off_canopy=True)
                self.assertEqual(result.skills_completed, 0)
                self.assertFalse(world.calls)

    def test_hazard_and_live_only_gate_prevent_offline_recovery(self):
        for min_verified, hostile in (("live", None), ("offline", {"name": "creeper", "dist": 2})):
            with self.subTest(min_verified=min_verified, hostile=hostile):
                world = birch_world()
                world.st["nearest_hostile"] = hostile
                result = self.run_loop(world, [FailedSkill(n) for n in ("one", "two", "three")],
                                       min_verified=min_verified)
                self.assertEqual(result.skills_replan, 3)
                self.assertFalse(world.calls)

    def test_failed_withdraw_landing_exhausts_the_stand_budget_and_records_backoff(self):
        chest = (7, 64, 0)
        # The gateway reports feet down on the crown, but the skill cannot confirm safe support.
        world = GridWorld(blocks={
            chest: "chest", (0, 63, 0): "birch_leaves",
            **{(x, 63, 0): "stone" for x in range(1, 7)},
        })
        ex, state = world.session()
        origin = tuple(state.pos)

        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
            with self.assertRaisesRegex(EnvBlocked, "未确认安全落地") as blocked:
                drive(_reach_chest_for_withdraw(ex, state, world.status(), chest), ex)
        # C-1554: any standable cell within four blocks counts, so the budget is four stands.
        self.assertEqual(move.call_count, 4)
        stands = [tuple(call.kwargs["pos"]) for call in move.call_args_list]
        self.assertEqual(len(set(stands)), 4)
        self.assertEqual(blocked.exception.wake_on, "cell_or_inventory_changed")
        self.assertTrue(withdraw_on_backoff(state, "overworld", chest, origin))
