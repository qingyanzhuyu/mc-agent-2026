from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.auditor import SoakObserver
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import shelter_repair, spawn_shelter
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.shelter_site import evaluate_shelter_site, select_shelter_site, shelter_passage
from mcagent.skills.sightline import STATION_EYE_REACH, block_cell, can_reach_block
from mcagent.skills.spawn_shelter import BuildSpawnShelter, EnterSpawnShelter, _place_structural, shelter_blueprint
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import ShelterWork, memo_for
from tests.test_shelter_site_fast_scan import _floor, _ShelterRouteWorld
from tests.test_spawn_shelter import prefetch_grid
from tests.test_spawn_shelter_exit import _ExitWorld


class Tier1StructuralRetryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]))

    def test_window_error_is_a_single_failed_placement_step(self):
        cell = (2, 64, 0)
        world = GridWorld(blocks=_floor(0), items={"cobblestone": 1})
        ex, state = world.session()
        results = []

        def flow():
            results.append((yield from _place_structural(
                ex, state, cell, "cobblestone", memo=memo_for(state), dim="overworld",
            )))

        with patch.object(world, "place", side_effect=ApiError("use_window_api")):
            steps = drive(flow(), ex)
        self.assertEqual(results, [False])
        self.assertEqual(ex.acts, ["place"])
        self.assertEqual([(step["op"], step["error_code"]) for step in steps], [("place", "use_window_api")])
        self.assertNotIn(cell, world.blocks)

    def test_window_error_on_first_trial_uses_another_cell_and_finishes(self):
        world = _ExitWorld()
        ex, state = world.session()
        place = world.place
        rejected = []

        def open_window_once(item, pos=None, *, stop_on=None):
            if not rejected:
                rejected.append(pos)
                raise ApiError("use_window_api")
            return place(item, pos, stop_on=stop_on)

        skill = BuildSpawnShelter()
        with patch.object(world, "place", side_effect=open_window_once):
            steps = drive(skill, ex, state)
        placements = [step for step in steps if step["op"] == "place"]
        self.assertEqual([step["pos"] for step in placements if step.get("error_code") == "use_window_api"], rejected)
        self.assertEqual(placements[0]["pos"], rejected[0])
        self.assertNotEqual(placements[1]["pos"], rejected[0])
        self.assertEqual(skill.verify_done(state), "")

    def test_persistent_window_error_in_shell_preserves_work_and_pauses_resume(self):
        cell = (2, 64, 1)
        world = _ExitWorld()
        ex, state = world.session()
        place = world.place

        def open_window_at_gap(item, pos=None, *, stop_on=None):
            if tuple(pos) == cell:
                raise ApiError("use_window_api")
            return place(item, pos, stop_on=stop_on)

        with patch.object(world, "place", side_effect=open_window_at_gap):
            with self.assertRaises(EnvBlocked) as raised:
                drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(raised.exception.missing_predicate, "shelter_resume_route")
        memo = memo_for(state)
        work, = memo.shelter_works(dimension="overworld", server=None)
        self.assertNotIn(cell, work.confirmed)
        self.assertEqual(len(work.confirmed), 54)
        self.assertIsNone(memo.get_camp(dimension="overworld"))
        self.assertFalse(BuildSpawnShelter().can_start(state))

    def test_snow_clear_skips_pickup_and_does_not_raise_a_tool_incident(self):
        cell = (1, 64, 0)
        with TemporaryDirectory() as run_dir:
            observer = SoakObserver(run_dir)
            for items, expected_tool in (({"stone_axe": 1}, "hand"), ({"iron_shovel": 1}, None)):
                with self.subTest(items=items):
                    world = GridWorld(blocks={cell: "snow"}, items=items)
                    ex, state = world.session()
                    dig = world.dig

                    def dig_snow(pos, collect=True, *, stop_on=None, tool=None):
                        receipt = dig(pos, collect, stop_on=stop_on)
                        if tool == "hand":
                            receipt["warning"] = "no proper tool: block drops nothing"
                        return receipt

                    with patch.object(world, "dig", side_effect=dig_snow) as action:
                        (step,) = drive(spawn_shelter._clear_if_needed(ex, state, cell, in_place=True), ex)

                    self.assertIs(action.call_args.kwargs["collect"], False)
                    self.assertEqual(action.call_args.kwargs.get("tool"), expected_tool)
                    self.assertNotIn(cell, world.blocks)
                    observer.on_step(BuildSpawnShelter(), step, state)
            self.assertEqual(list(observer.incidents_dir.glob("*.json")), [])

    def test_unconfirmed_snow_clear_skips_only_the_failed_cell(self):
        missed, adjacent = (1, 64, 0), (0, 64, 1)
        world = GridWorld(blocks={missed: "snow", adjacent: "short_grass"})
        ex, state = world.session()
        dig = world.dig

        def dig_with_miss(pos, collect=True, *, stop_on=None, tool=None):
            if tuple(pos) == missed:
                raise ApiError("dig_unconfirmed")
            return dig(pos, collect, stop_on=stop_on)

        def clear_cells():
            self.assertIs((yield from spawn_shelter._clear_if_needed(ex, state, missed, in_place=True)), False)
            self.assertTrue((yield from spawn_shelter._clear_if_needed(ex, state, adjacent, in_place=True)))

        with patch.object(world, "dig", side_effect=dig_with_miss):
            failed, cleared = drive(clear_cells(), ex)
        self.assertEqual(failed["error_code"], "dig_unconfirmed")
        self.assertEqual(cleared["result"]["dug"], "short_grass")
        self.assertEqual(world.blocks, {missed: "snow"})

    def test_new_build_keeps_partial_wall_and_trims_actual_terrain(self):
        wall = {(0, 64, 2): "cobblestone", (1, 64, 2): "cobbled_deepslate"}
        interior_bump = (0, 64, -1)
        wall_bump = (-2, 64, 1)
        world = GridWorld(
            blocks=_floor(0) | wall | {interior_bump: "cobblestone", wall_bump: "stone"},
            items={"cobblestone": 64},
        )
        ex, state = world.session()
        skill = BuildSpawnShelter()
        steps = drive(skill, ex, state)

        edits = {(action, tuple(args["pos"])) for action, args in world.calls if action in ("dig", "place")}
        for cell, material in wall.items():
            self.assertNotIn(("dig", cell), edits)
            self.assertNotIn(("place", cell), edits)
            self.assertEqual(world.blocks[cell], material)
        self.assertIn(("dig", interior_bump), edits)
        self.assertNotIn(interior_bump, world.blocks)
        self.assertIn(("dig", wall_bump), edits)
        self.assertEqual(world.blocks[wall_bump], "cobblestone")

        # The old south threshold is a wall in the east-facing blueprint.
        exit_check = next(step for step in steps if step["op"] == "shelter_exit_verified")
        self.assertEqual(exit_check["door"], [2, 64, 0])
        self.assertEqual(exit_check["end"], [3.5, 64, 0.5])
        self.assertEqual(skill.verify_done(state), "")

    def test_earthwork_checks_wall_edits_again_after_the_trial(self):
        changed_trim = (2, 64, 1)
        changed_foliage = (2, 64, 2)
        world = GridWorld(
            blocks=_floor(0) | {changed_trim: "cobblestone", changed_foliage: "short_grass"},
            items={"cobblestone": 64},
        )
        ex, state = world.session()
        skill = BuildSpawnShelter()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "place")
        world.blocks.update({changed_trim: "stone", changed_foliage: "blackstone"})
        drive(skill, ex, state)

        edits = {(action, tuple(args["pos"])) for action, args in world.calls if action in ("dig", "place")}
        self.assertIn(("dig", changed_trim), edits)
        self.assertEqual(world.blocks[changed_trim], "cobblestone")
        self.assertNotIn(("dig", changed_foliage), edits)
        self.assertNotIn(("place", changed_foliage), edits)
        self.assertEqual(world.blocks[changed_foliage], "blackstone")
        self.assertEqual(skill.verify_done(state), "")

    def test_new_wall_across_temporary_bypass_is_not_dug_to_install_door(self):
        bypass_threshold = (2, 64, 0)
        world = _ExitWorld(door=True, obstacles={bypass_threshold: "short_grass"})
        ex, state = world.session()
        skill = BuildSpawnShelter()
        self.assertFalse(skill.step(ex, state))
        self.assertEqual(skill.last["op"], "place")
        world.blocks[bypass_threshold] = "cobblestone"

        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertNotIn(("dig", {"pos": list(bypass_threshold)}), world.calls)
        self.assertEqual(world.blocks[bypass_threshold], "cobblestone")
        self.assertIsNone(world.door)
        self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))


class Tier1ConstructionStanceTests(unittest.TestCase):
    def test_cross_cell_overlap_after_clearing_wall_moves_then_builds_and_verifies_exit(self):
        wall = (2, 64, 1)
        landed = [1.5, 64.0, 1.5]

        class EdgeWorld(_ExitWorld):
            wall_stance = None

            def place(self, item, pos=None, *, stop_on=None):
                if not any(op == "place" for op, _ in self.calls):
                    self.blocks[wall] = "leaf_litter"  # Arrives after the initial survey.
                if tuple(pos) == wall:
                    self.wall_stance = self.status()["pos"]
                return super().place(item, pos, stop_on=stop_on)

            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) == wall:
                    self.st["pos"] = [1.8, 64, 1.5]  # Feet in x=1, body extends into x=2.
                return result

        world = EdgeWorld()
        ex, state = world.session()
        skill = BuildSpawnShelter()
        steps = drive(skill, ex, state)
        self.assertEqual(world.wall_stance, landed)
        self.assertEqual(world.blocks[wall], "cobblestone")
        exit_check = next(step for step in steps if step["op"] == "shelter_exit_verified")
        self.assertEqual(exit_check["door"], [0, 64, 2])
        self.assertEqual(exit_check["end"], [0.5, 64.0, 3.5])
        self.assertEqual(skill.verify_done(state), "")

    def test_overlap_without_safe_neighbor_does_not_send_place(self):
        cell = (1, 64, 0)
        world = GridWorld(pos=(0.8, 64, 0.5), items={"cobblestone": 1}, blocks={
            (1, 63, 0): "stone",  # Supports the player at the edge, not the centered stance.
            (-1, 63, 0): "stone", (-1, 65, 0): "stone",
            (0, 63, -1): "stone", (0, 64, -1): "water",
            (0, 63, 1): "oak_slab",
        })
        ex, state = world.session()
        drive(_place_structural(ex, state, cell, "cobblestone", memo=memo_for(state), dim="overworld"), ex)
        self.assertEqual(ex.acts, [])
        self.assertNotIn(cell, world.blocks)

    def test_short_move_receipt_cannot_authorize_placement_without_a_safe_landing(self):
        cell = (1, 64, 0)
        for fault in ("still_overlapping", "airborne"):
            with self.subTest(fault=fault):
                world = GridWorld(pos=(0.8, 64, 0.5), blocks={(0, 63, 0): "stone"}, items={"cobblestone": 1})
                ex, state = world.session()

                def move(*args, pos, rng, timeout, **kwargs):
                    if fault == "airborne":
                        world.st.update(pos=list(pos), on_ground=False)
                    return {"pos": pos}

                with patch.object(world, "move_to", side_effect=move) as short_move:
                    drive(_place_structural(ex, state, cell, "cobblestone", memo=memo_for(state), dim="overworld"), ex)
                self.assertEqual(short_move.call_count, 1)
                args = short_move.call_args.kwargs
                self.assertEqual(args["pos"], [0.5, 64, 0.5])
                self.assertEqual((args["rng"], args["timeout"]), (0, 2.0))
                self.assertEqual(ex.acts, ["move_to"])
                self.assertNotIn(cell, world.blocks)

    def test_overlap_reintroduced_at_field_guard_is_local_and_keeps_prior_block(self):
        previous, cell = (0, 64, -1), (1, 64, 0)
        world = GridWorld(blocks={previous: "cobblestone"}, items={"cobblestone": 1})
        ex, state = world.session()
        state.inventory_dirty = True
        inventory = world.inventory

        def inventory_after_push():
            world.st["pos"] = [0.8, 64, 0.5]
            return inventory()

        with patch.object(world, "inventory", side_effect=inventory_after_push):
            steps = drive(_place_structural(ex, state, cell, "cobblestone", memo=memo_for(state), dim="overworld"), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.blocks, {previous: "cobblestone"})
        self.assertEqual([s["error_code"] for s in steps], ["blocked_by_self"])

    def test_unfilled_pad_rejects_candidate_without_declaring_completion(self):
        pad = (1, 63, 1)

        class HoleWorld(_ExitWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) == pad:
                    self.st["pos"] = [1.5, 63, 1.5]
                return result

            def move_to(self, *args, pos=None, rng=1, timeout=None, **kwargs):
                if rng == 0 and timeout == 2.0:
                    return {"pos": pos}  # Refused landing; actual status stays in the hole.
                return super().move_to(*args, pos=pos, rng=rng, timeout=timeout, **kwargs)

        world = HoleWorld(obstacles={pad: "short_grass", (1, 62, 1): "stone"})
        ex, state = world.session()
        skill = BuildSpawnShelter()
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        placed = {tuple(args["pos"]) for op, args in world.calls if op == "place"}
        self.assertEqual(placed, {(-2, 64, -2)})  # Keep the successful trial block only.
        self.assertEqual(world.blocks[(-2, 64, -2)], "cobblestone")
        self.assertNotIn(pad, world.blocks)
        self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
        self.assertNotEqual(skill.verify_done(state), "")


class Tier1SiteSearchPauseTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.enterContext(patch("mcagent.skills.spawn_shelter.monotonic", new=lambda: self.now))
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]))
        self.enterContext(patch("mcagent.skills.base._COOLDOWN", new={}))
        self.enterContext(patch("mcagent.skills.shelter_site.section_blocks", new=prefetch_grid))
        self.select = self.enterContext(patch(
            "mcagent.skills.spawn_shelter.select_shelter_site", wraps=select_shelter_site,
        ))

    def session(self, world, *, daytime=False):
        world.st.update(dimension="overworld", is_day=daytime, time_of_day=6000 if daytime else 15000)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0], dimension="overworld")
        return ex, state

    def cannot_build(self, ex, state):
        with self.assertRaises(Replan) as raised:
            drive(BuildSpawnShelter(), ex, state)
        self.assertNotIsInstance(raised.exception, EnvBlocked)

    def test_window_errors_reject_unusable_trial_site_until_cooldown_expires(self):
        world = GridWorld(pos=(10.5, 64, 0.5), blocks=_floor(10), items={"cobblestone": 64})
        ex, state = self.session(world, daytime=True)
        with patch.object(world, "place", side_effect=ApiError("use_window_api")) as place:
            with self.assertRaisesRegex(EnvBlocked, "多个避难所地基") as raised:
                drive(BuildSpawnShelter(), ex, state)
            self.assertEqual(raised.exception.wake_on, "cooldown")
            self.assertGreater(place.call_count, 1)
        self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
        self.assertFalse(BuildSpawnShelter().can_start(state))

        # The search pause has expired, but a fresh scan must still exclude this trial site.
        self.now += 60
        with self.assertRaisesRegex(EnvBlocked, "多个避难所地基"):
            drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(world.calls, [])

        self.now += 60
        skill = BuildSpawnShelter()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")

    def test_exhausted_scan_holds_dispatch_and_direct_run_until_sixty_seconds(self):
        world = _ShelterRouteWorld(blocks=_floor(10), items={"cobblestone": 64})
        ex, state = self.session(world)
        self.cannot_build(ex, state)
        self.assertEqual(self.select.call_count, 2)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertTrue(NightShelter().can_start(state))

        world.st["pos"][0] += 1
        state.set_status(world.status())
        self.now += 59.99
        planner = RulePlanner(registry={BuildSpawnShelter.name: BuildSpawnShelter})
        self.assertIsNone(planner._try_make(BuildSpawnShelter.name, None, state))
        self.cannot_build(ex, state)
        self.assertEqual(self.select.call_count, 2)

        # C-182 still excludes the east center. A new, reachable west site can be used.
        world.blocks.update(_floor(-10))
        world.invalidate_block_cache(full=True)
        world.reachable.update((10.5, -9.5))
        self.now = 1060.0
        skill = planner._try_make(BuildSpawnShelter.name, None, state)
        self.assertIsInstance(skill, BuildSpawnShelter)
        steps = drive(skill, ex, state)
        self.assertEqual(self.select.call_count, 3)
        self.assertIn("place", [step["op"] for step in steps])
        self.assertEqual(memo_for(state).get_camp(dimension="overworld")["pos"], [-10, 64, 0])
        self.assertEqual(skill.verify_done(state), "")

    def test_recheck_after_center_expiry_scans_once_then_rearms(self):
        world = _ShelterRouteWorld(blocks=_floor(10), items={"cobblestone": 64})
        ex, state = self.session(world)
        self.cannot_build(ex, state)

        self.now = 1070.0
        self.cannot_build(ex, state)
        self.assertEqual(self.select.call_count, 3)
        self.assertFalse(BuildSpawnShelter().can_start(state))
        self.assertEqual(ex.acts, ["move_to"])

        # The original center expires at 1120, before this second pause's 60s cap.
        self.now = 1120.0
        self.assertTrue(BuildSpawnShelter().can_start(state))
        self.cannot_build(ex, state)
        self.assertEqual(self.select.call_count, 4)
        self.assertEqual(ex.acts, ["move_to", "move_to"])
        self.assertFalse(BuildSpawnShelter().can_start(state))
        self.cannot_build(ex, state)
        self.assertEqual(self.select.call_count, 4)

    def test_lost_site_after_last_exclusion_expires_stays_timed(self):
        world = _ShelterRouteWorld(blocks=_floor(10), items={"cobblestone": 64})
        ex, state = self.session(world, daytime=True)
        self.cannot_build(ex, state)
        self.now = 1120.0
        world.blocks.clear()
        world.invalidate_block_cache(full=True)
        with self.assertRaisesRegex(EnvBlocked, "选址预算内"):
            drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(self.select.call_count, 3)
        self.assertFalse(BuildSpawnShelter().can_start(state))
        self.now += 60
        self.assertFalse(BuildSpawnShelter().can_start(state))

    def test_not_ready_block_read_does_not_rearm_expired_pause(self):
        world = _ShelterRouteWorld(blocks=_floor(10), items={"cobblestone": 64})
        ex, state = self.session(world)
        self.cannot_build(ex, state)
        self.now = 1060.0
        world.invalidate_block_cache(full=True)
        with (
            patch("mcagent.skills.shelter_site.section_blocks", return_value={}),
            patch.object(world, "get_block", side_effect=ApiError("not_ready", "loading blocks")),
        ):
            with self.assertRaises(ApiError) as raised:
                drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(raised.exception.code, "not_ready")
        self.assertTrue(BuildSpawnShelter().can_start(state))

    def test_unloaded_chunks_stop_selection_and_allow_building_after_load(self):
        world = GridWorld(blocks=_floor(0), items={"cobblestone": 64})
        ex, state = self.session(world)
        with (
            patch("mcagent.skills.shelter_site.section_blocks", return_value={}),
            patch.object(world, "get_block", side_effect=ApiError("not_loaded", "loading chunk")) as read,
        ):
            with self.assertRaisesRegex(Replan, "not_loaded") as raised:
                drive(BuildSpawnShelter(), ex, state)
        self.assertNotIsInstance(raised.exception, EnvBlocked)
        self.assertLessEqual(read.call_count, 3)
        self.assertEqual(ex.acts, [])

        shelter = BuildSpawnShelter()
        drive(shelter, ex, state)
        self.assertEqual(shelter.verify_done(state), "")

    def test_partial_load_only_replans_if_no_verified_site(self):
        for has_site in (False, True):
            with self.subTest(has_site=has_site):
                world = GridWorld(pos=(8.5, 64, 0.5), blocks=_floor(8, 10) if has_site else {})
                ex, state = world.session()
                get_block = world.get_block
                unloaded_chunks = set()

                def read(pos):
                    if pos[0] < 0:
                        chunk = (pos[0] // 16, pos[2] // 16)
                        self.assertNotIn(chunk, unloaded_chunks, "repeated request to an unloaded chunk")
                        unloaded_chunks.add(chunk)
                        raise ApiError("not_loaded", "western chunks not loaded")
                    return get_block(pos)

                def prefetch(client, cells, **kwargs):
                    return prefetch_grid(client, (cell for cell in cells if cell[0] >= 0))

                with (
                    patch("mcagent.skills.shelter_site.section_blocks", new=prefetch),
                    patch.object(world, "get_block", new=read),
                ):
                    if has_site:
                        site = select_shelter_site(ex, state, "overworld")
                        self.assertEqual(site["center"], (8, 64, 10))
                    else:
                        with self.assertRaisesRegex(Replan, "not_loaded") as raised:
                            select_shelter_site(ex, state, "overworld")
                        self.assertNotIsInstance(raised.exception, EnvBlocked)

    def test_static_shortage_defers_rescans_after_crossing_a_chunk(self):
        for wake in ("expiry", "distance", "world"):
            with self.subTest(wake=wake):
                self.now = 1000.0
                calls = self.select.call_count
                world = GridWorld(items={"cobblestone": 64})
                ex, state = self.session(world, daytime=True)
                memo_for(state).set_camp([4, 64, 0], dimension="overworld")
                planner = RulePlanner(registry={BuildSpawnShelter.name: BuildSpawnShelter}, clock=lambda: self.now)
                skill = planner._try_make(BuildSpawnShelter.name, None, state)
                self.assertIsInstance(skill, BuildSpawnShelter)
                with self.assertRaisesRegex(EnvBlocked, "选址预算内") as raised:
                    drive(skill, ex, state)
                self.assertEqual(raised.exception.missing_predicate, "shelter_flat_site")
                planner.record_environment_block(skill, raised.exception, state)

                world.st["pos"][0] += 16
                world.st["pos"][1] += 20
                state.set_status(world.status())
                self.now += 30
                planner.refresh_environment_blocks(state)
                self.assertIsNone(planner._try_make(BuildSpawnShelter.name, None, state))
                self.cannot_build(ex, state)
                self.assertEqual(self.select.call_count, calls + 1)
                self.assertEqual(ex.acts, [])

                if wake == "expiry":
                    self.now = 1179.99
                    self.assertFalse(BuildSpawnShelter().can_start(state))
                    self.now = 1180.0
                elif wake == "distance":
                    world.st["pos"][0] += 8
                    state.set_status(world.status())
                    self.assertFalse(BuildSpawnShelter().can_start(state))
                    world.st["pos"][0] += 1
                else:
                    state.set_status({**world.status(), "dimension": "the_nether"})
                state.set_status(world.status())
                planner.refresh_environment_blocks(state)
                retry = planner._try_make(BuildSpawnShelter.name, None, state)
                self.assertIsInstance(retry, BuildSpawnShelter)
                with self.assertRaisesRegex(EnvBlocked, "选址预算内"):
                    drive(retry, ex, state)
                self.assertEqual(self.select.call_count, calls + 2)
                self.assertFalse(BuildSpawnShelter().can_start(state))

    def test_one_unloaded_priority_column_can_be_retried_right_after_loading(self):
        world = GridWorld(pos=(64.5, 64, 0.5), blocks=_floor(64), items={"cobblestone": 64})
        ex, state = self.session(world)
        get_block = world.get_block

        def read(pos):
            if pos[0] // 16 == 4:
                raise ApiError("not_loaded", "current chunk still loading")
            return get_block(pos)

        with (
            patch("mcagent.skills.shelter_site.section_blocks", return_value={}),
            patch.object(world, "get_block", new=read),
        ):
            with self.assertRaisesRegex(Replan, "not_loaded") as raised:
                drive(BuildSpawnShelter(), ex, state)
        self.assertNotIsInstance(raised.exception, EnvBlocked)
        skill = BuildSpawnShelter()
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")

    def test_third_approach_interruption_does_not_count_as_site_exhaustion(self):
        for code in ("interrupted", "not_ready"):
            with self.subTest(code=code):
                class InterruptedThird(_ShelterRouteWorld):
                    def move_to(self, *args, pos=None, **kwargs):
                        if pos[2] == 10.5:
                            raise ApiError(code, "interrupted approach", {"cause": "hurt"} if code == "interrupted" else {})
                        return super().move_to(*args, pos=pos, **kwargs)

                world = InterruptedThird(blocks=_floor(10) | _floor(-10) | _floor(0, 10), items={"cobblestone": 64})
                ex, state = self.session(world)
                self.cannot_build(ex, state)
                self.assertEqual(ex.acts, ["move_to"] * 3)
                self.assertTrue(BuildSpawnShelter().can_start(state))

    def test_trial_rejection_and_construction_hurt_do_not_suspend_other_sites(self):
        for code in ("interrupted", "protected_region"):
            with self.subTest(code=code):
                class RejectedBuild(_ShelterRouteWorld):
                    def place(self, item, pos=None, *, stop_on=None):
                        if code == "protected_region" or self.items[item] == 63:
                            raise ApiError(code, "construction stopped", {"cause": "hurt"} if code == "interrupted" else {})
                        return super().place(item, pos, stop_on=stop_on)

                world = RejectedBuild(blocks=_floor(10), items={"cobblestone": 64})
                world.reachable.add(10.5)
                ex, state = self.session(world)
                with self.assertRaises(Replan):
                    drive(BuildSpawnShelter(), ex, state)
                self.assertEqual(ex.acts.count("place"), 2 if code == "interrupted" else 1)
                self.assertTrue(BuildSpawnShelter().can_start(state))


class Tier1ClearanceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]))

    def test_build_clears_disposable_vegetation_and_collects_trimmed_dirt(self):
        center = (10, 64, 0)
        cover = {
            (8, 64, -2): "leaf_litter",  # first trial wall placement
            (9, 65, -1): "oak_leaves",
            (12, 64, 0): "tall_grass",
            (11, 63, 1): "short_dry_grass",  # clear before filling the low spot
            (8, 66, -2): "birch_leaves",  # exposed roof cell, outside the earthwork plan
        }
        pad, trim = (11, 63, 1), (11, 64, -1)

        class OccupancyWorld(GridWorld):
            def place(self, item, pos=None, *, stop_on=None):
                if tuple(pos) in cover and tuple(pos) in self.blocks:
                    raise AssertionError(f"placed over vegetation at {pos}")
                return super().place(item, pos, stop_on=stop_on)

        world = OccupancyWorld(
            pos=(10.5, 64, 0.5), items={"cobblestone": 64},
            blocks=_floor(10) | {(11, 62, 1): "stone", trim: "dirt"} | cover,
        )
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0], dimension="overworld")
        skill = BuildSpawnShelter()
        steps = drive(skill, ex, state)
        dug = {tuple(call["pos"]) for op, call in world.calls if op == "dig"}
        self.assertEqual(dug, set(cover) | {trim})
        self.assertFalse(set(cover.values()) & world.items.keys())
        self.assertEqual(world.items.get("dirt"), 1)
        self.assertEqual(world.blocks[pad], "cobblestone")
        bp = shelter_blueprint(*center)
        for cell in (*bp["wall_cells"], *bp["roof_cells"]):
            self.assertEqual(world.blocks.get(cell), "cobblestone", cell)
        self.assertIn("shelter_exit_verified", [step["op"] for step in steps])
        self.assertEqual(state.pos, [10.5, 64.0, 3.5])
        self.assertEqual(skill.verify_done(state), "")

    def test_dig_receipt_without_empty_cell_does_not_authorize_placement(self):
        cell = (2, 64, 0)
        world = GridWorld(blocks={cell: "leaf_litter"}, items={"cobblestone": 1})
        ex, state = world.session()
        with patch.object(world, "dig", return_value={"dug": "leaf_litter"}):
            drive(_place_structural(ex, state, cell, "cobblestone", memo=memo_for(state), dim="overworld"), ex)
        self.assertEqual(ex.acts, ["dig"])
        self.assertEqual(world.blocks[cell], "leaf_litter")

    def test_successful_clear_does_not_authorize_placement_after_losing_sight(self):
        cell = (2, 64, 0)

        class OccludedWorld(GridWorld):
            def dig(self, pos, collect=True, *, stop_on=None):
                result = super().dig(pos, collect, stop_on=stop_on)
                self.blocks.update({(1, 64, 0): "dirt", (1, 65, 0): "dirt"})
                return result

        world = OccludedWorld(blocks={cell: "leaf_litter"}, items={"cobblestone": 1})
        ex, state = world.session()
        drive(_place_structural(ex, state, cell, "cobblestone", memo=memo_for(state), dim="overworld"), ex)
        self.assertEqual(ex.acts, ["dig"])
        self.assertNotIn(cell, world.blocks)

    def test_clearance_skips_an_observed_undiggable_block(self):
        cell = (2, 64, 0)

        class UndiggableWorld(GridWorld):
            def get_block(self, pos):
                block = super().get_block(pos)
                if tuple(pos) == cell:
                    block["diggable"] = False
                return block

        world = UndiggableWorld(blocks={cell: "oak_leaves"}, items={"cobblestone": 1})
        ex, state = world.session()
        drive(_place_structural(ex, state, cell, "cobblestone", memo=memo_for(state), dim="overworld"), ex)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.blocks[cell], "oak_leaves")

    def test_clearance_interruption_does_not_continue_construction(self):
        for cause in ("hurt", "death"):
            with self.subTest(cause=cause):
                class InterruptedWorld(GridWorld):
                    def dig(self, pos, collect=True, *, stop_on=None):
                        return {**super().dig(pos, collect, stop_on=stop_on), "interrupted_by": cause}

                world = InterruptedWorld(
                    pos=(10.5, 64, 0.5), items={"cobblestone": 64},
                    blocks=_floor(10) | {(8, 64, -2): "leaf_litter"},
                )
                ex, state = world.session()
                with self.assertRaises(Replan):
                    drive(BuildSpawnShelter(), ex, state)
                self.assertEqual(ex.acts, ["dig"])
                self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))


_CENTER = (0, 64, 0)
_PASSAGE = shelter_passage(_CENTER, (0, 1))
_GATE = (0, 64, 4)
_POCKET = (1, 64, 4)
_GAPS = {(x, 66, -1) for x in (-1, 0, 1)}


def _stance(cell):
    x, y, z = cell
    return [x + 0.5, y, z + 0.5]


class Tier1ResumeTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.enterContext(patch.object(spawn_shelter, "monotonic", new=lambda: self.now))
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]))
        self.enterContext(patch("mcagent.skills.base._COOLDOWN", new={}))

    @staticmethod
    def _no_new_site():
        return patch.object(spawn_shelter, "select_shelter_site", side_effect=AssertionError("selected a new site"))

    def _shell(self, gaps, stock, *, blocked=False, start=_POCKET):
        bp = shelter_blueprint(*_CENTER)
        confirmed = set(bp["wall_cells"] + bp["roof_cells"]) - gaps
        world = _ExitWorld()
        world.blocks = _floor(0) | dict.fromkeys(confirmed, "cobblestone")
        for x, y, z in (_GATE, _POCKET, (1, 64, 5)):
            world.blocks[x, y - 1, z] = "grass_block"
        if blocked:
            world.blocks[_GATE] = "bedrock"
        world.st.update(pos=_stance(start), is_day=True, time_of_day=6000)
        world.items.update(cobblestone=stock, shield=1)
        ex, state = world.session()
        memo_for(state).record_shelter_work(
            ShelterWork(_CENTER, (0, 1), confirmed, _CENTER, foundation_ready=True),
            dimension="overworld", server=state.snapshot().get("server"),
        )
        return world, ex, state

    def _night_refuge(self, gaps=_GAPS, *, dirt=2):
        world, ex, state = self._shell(gaps, 3, start=_PASSAGE[2])
        world.items["dirt"] = dirt
        world.st.update(is_day=False, time_of_day=18000)
        state.set_status(world.status())
        memo_for(state).set_camp(_CENTER, shelter_tier=1)
        return world, ex, state

    def test_damaged_refuge_falls_back_to_night_shelter_until_build_is_verified(self):
        world, ex, state = self._night_refuge()
        planner = RulePlanner()
        entry = planner._night_surface_guard(state, state.snapshot(), "夜间避险").skill
        self.assertIsInstance(entry, EnterSpawnShelter)
        with self.assertRaisesRegex(Replan, "营地墙顶不完整"):
            drive(entry, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertIsNone(spawn_shelter.nearby_spawn_refuge(state, state.snapshot()))
        self.assertTrue(EnterSpawnShelter.blocked(state))
        self.assertIsInstance(planner._night_surface_guard(state, state.snapshot(), "夜间避险").skill, NightShelter)

        # Exercise completion of the recorded work without changing the planner's build policy.
        world.st.update(is_day=True, time_of_day=6000)
        state.set_status(world.status())
        build = BuildSpawnShelter()
        with self._no_new_site():
            drive(build, ex, state)
        self.assertEqual(build.verify_done(state), "")
        world.st.update(is_day=False, time_of_day=18000)
        state.set_status(world.status())
        entry = planner._night_surface_guard(state, state.snapshot(), "夜间避险").skill
        self.assertIsInstance(entry, EnterSpawnShelter)
        drive(entry, ex, state)
        self.assertEqual(entry.verify_done(state), "")

    def _refuge_at_dawn(self):
        world, ex, state = self._night_refuge(set())
        drive(EnterSpawnShelter(), ex, state)
        world.st.update(is_day=True, time_of_day=0)
        state.set_status(world.status())
        ex.acts.clear()
        world.walks.clear()
        return world, ex, state

    def test_dawn_exit_uses_confirmed_one_block_step_down_after_apron_is_dug(self):
        world, ex, state = self._refuge_at_dawn()
        _, threshold, outer = _PASSAGE
        x, y, z = outer
        lower = (x, y - 1, z)
        del world.blocks[lower]
        world.blocks[x, y - 2, z] = "dirt"
        original_move = world.move_to

        def move(*args, pos=None, **kwargs):
            if block_cell(pos) == lower:
                self.assertEqual(block_cell(world.st["pos"]), threshold)
                # Only the supported descent is permitted; _ExitWorld models level travel.
                return GridWorld.move_to(world, *args, pos=pos, **kwargs)
            return original_move(*args, pos=pos, **kwargs)

        with patch.object(world, "move_to", side_effect=move):
            skill = NightShelter()
            steps = drive(skill, ex, state)
        self.assertEqual([block_cell(s["pos"]) for s in steps if s["op"] == "move_to"], [threshold, lower])
        self.assertEqual(block_cell(state.pos), lower)
        self.assertIsNone(state.get_sealed_shelter())
        self.assertEqual(skill.verify_done(state), "")

    def test_dawn_exit_rechecks_lower_step_from_threshold(self):
        world, ex, state = self._refuge_at_dawn()
        _, threshold, (x, y, z) = _PASSAGE
        del world.blocks[x, y - 1, z]
        support = (x, y - 2, z)
        world.blocks[support] = "dirt"
        original_move = world.move_to

        def move(*args, pos=None, **kwargs):
            self.assertEqual(block_cell(pos), threshold)
            result = original_move(*args, pos=pos, **kwargs)
            del world.blocks[support]
            return result

        with patch.object(world, "move_to", side_effect=move), self.assertRaises(EnvBlocked):
            drive(NightShelter(), ex, state)
        self.assertEqual(block_cell(state.pos), threshold)
        self.assertTrue(state.get_sealed_shelter()["opening"])

    def test_unsafe_lower_exit_keeps_plugs_and_defers_dispatch_until_recheck(self):
        for obstruction in ("void", "water", "low_headroom"):
            with self.subTest(obstruction=obstruction):
                self.now = 1000.0
                world, ex, state = self._refuge_at_dawn()
                _, threshold, outer = _PASSAGE
                x, y, z = outer
                del world.blocks[x, y - 1, z]
                if obstruction == "water":
                    world.blocks[x, y - 2, z] = "water"
                elif obstruction == "low_headroom":
                    world.blocks[x, y - 2, z] = "dirt"
                    world.blocks[x, y + 1, z] = "stone"
                planner = RulePlanner(clock=lambda: self.now)

                def dispatch():
                    planner.refresh_environment_blocks(state)
                    return planner._choose_shelter_work(state, state.snapshot(), state.get_sealed_shelter()).skill

                skill = dispatch()
                self.assertIsInstance(skill, NightShelter)
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(skill, ex, state)
                self.assertTrue(state.is_in_sealed_shelter())
                self.assertEqual(world.blocks[threshold], "dirt")
                self.assertEqual(ex.acts, [])
                planner.record_environment_block(skill, blocked.exception, state)
                self.assertNotIsInstance(dispatch(), NightShelter)

                world.blocks[x, y - 1, z] = "grass_block"
                world.blocks.pop((x, y + 1, z), None)
                self.now += blocked.exception.retry_after_s + 1
                skill = dispatch()
                self.assertIsInstance(skill, NightShelter)
                drive(skill, ex, state)
                self.assertEqual(block_cell(state.pos), outer)
                self.assertIsNone(state.get_sealed_shelter())

    def test_entry_preflight_failures_cool_only_the_failed_center_for_five_minutes(self):
        for dry_passage in (False, True):
            with self.subTest(dry_passage=dry_passage):
                self.now = 1000.0
                world, ex, state = self._night_refuge(set(), dirt=0 if dry_passage else 2)
                if not dry_passage:
                    world.blocks[_PASSAGE[2]] = "water"
                with self.assertRaisesRegex(Replan, "无门营地缺少" if dry_passage else "没有确认的干燥通道"):
                    drive(EnterSpawnShelter(), ex, state)
                self.assertTrue(EnterSpawnShelter.blocked(state))
                memo = memo_for(state)
                memo.set_camp((8, 64, 0), shelter_tier=1)
                self.assertFalse(EnterSpawnShelter.blocked(state))
                memo.set_camp(_CENTER, shelter_tier=1)
                self.now += 299
                self.assertTrue(EnterSpawnShelter.blocked(state))
                self.now += 1
                self.assertFalse(EnterSpawnShelter.blocked(state))

    def test_damaged_refuge_cooldown_does_not_cross_world_scope(self):
        world, ex, state = self._night_refuge()
        with self.assertRaisesRegex(Replan, "营地墙顶不完整"):
            drive(EnterSpawnShelter(), ex, state)
        self.assertTrue(EnterSpawnShelter.blocked(state))
        state.set_status({**world.status(), "dimension": "the_nether"})
        state.set_status(world.status())
        self.assertFalse(EnterSpawnShelter.blocked(state))

    def test_danger_during_shell_check_uses_threat_cooldown_not_damage_cooldown(self):
        world, ex, state = self._night_refuge()
        get_block = world.get_block
        safe = world.status()

        def hurt_during_read(pos, **kwargs):
            world.st["health"] = 18
            return get_block(pos)

        with (patch.object(world, "get_block", side_effect=hurt_during_read),
              self.assertRaisesRegex(Replan, "回营期间受伤")):
            drive(EnterSpawnShelter(), ex, state)
        state.set_status(safe)
        self.assertTrue(EnterSpawnShelter.blocked(state))
        self.now += 120
        self.assertFalse(EnterSpawnShelter.blocked(state))

    def test_incomplete_terrain_reads_do_not_cool_camp(self):
        for cell in (_PASSAGE[2], (0, 66, 0)):
            with self.subTest(cell=cell):
                world, ex, state = self._night_refuge(set())
                get_block = world.get_block

                def not_loaded(pos, **kwargs):
                    if tuple(pos) == cell:
                        raise ApiError("not_loaded")
                    return get_block(pos)

                with (patch.object(world, "get_block", side_effect=not_loaded),
                      self.assertRaisesRegex(Replan, "尚未完整观测")):
                    drive(EnterSpawnShelter(), ex, state)
                self.assertFalse(EnterSpawnShelter.blocked(state))

    def test_52_of_55_repairs_through_linked_doorway_when_exterior_has_no_sight(self):
        world, ex, state = self._shell(_GAPS, 3)
        inner, threshold, outer = _PASSAGE
        for stand in (_POCKET, _GATE, outer):
            self.assertFalse(any(can_reach_block(ex, _stance(stand), gap, reach=STATION_EYE_REACH) for gap in _GAPS))
        put = world.place

        def visible_place(item, pos=None, **kwargs):
            self.assertTrue(can_reach_block(ex, world.status(), pos, reach=STATION_EYE_REACH))
            return put(item, pos, **kwargs)

        skill = RulePlanner(min_verified="live").choose(state).skill
        self.assertIsInstance(skill, BuildSpawnShelter)
        with self._no_new_site(), patch.object(world, "place", side_effect=visible_place):
            drive(skill, ex, state)
        self.assertIn((outer, threshold), world.walks)
        self.assertEqual(world.walks[-2:], [(inner, threshold), (threshold, outer)])
        self.assertCountEqual([tuple(args["pos"]) for op, args in world.calls if op == "place"], _GAPS)
        self.assertNotIn("dig", ex.acts)
        self.assertEqual(skill.verify_done(state), "")

    def test_disconnected_work_holds_same_side_until_deadline_or_route_change(self):
        for opens in (False, True):
            with self.subTest(opens=opens):
                self.now = 1000
                world, ex, state = self._shell(_GAPS, 3, blocked=True)
                planner = RulePlanner(min_verified="live")
                skill = planner.choose(state).skill
                self.assertIsInstance(skill, BuildSpawnShelter)
                with self._no_new_site(), self.assertRaises(EnvBlocked) as paused:
                    drive(skill, ex, state)
                planner.record_environment_block(skill, paused.exception, state)
                world.st["pos"] = _stance((1, 64, 5))
                state.set_status(world.status())
                self.now += 9 if opens else 59
                planner.refresh_environment_blocks(state)
                self.assertNotIsInstance(planner.choose(state).skill, BuildSpawnShelter)
                with self._no_new_site(), self.assertRaises(EnvBlocked):
                    drive(BuildSpawnShelter(), ex, state)
                self.assertEqual(ex.acts, [])
                if opens:
                    del world.blocks[_GATE]
                    self.now = 1010
                else:
                    self.now = 1060
                planner.refresh_environment_blocks(state)
                skill = planner.choose(state).skill
                self.assertIsInstance(skill, BuildSpawnShelter)
                if opens:
                    with self._no_new_site():
                        drive(skill, ex, state)
                    self.assertEqual(skill.verify_done(state), "")

    def test_nine_gaps_require_normal_stock_and_actual_entry_before_placing(self):
        gaps = {(x, 66, z) for x in (-1, 0, 1) for z in (0, 1, 2)}
        inner, threshold, outer = _PASSAGE
        world, ex, state = self._shell(gaps, 47, start=outer)
        self.assertNotIsInstance(RulePlanner(min_verified="live").choose(state).skill, BuildSpawnShelter)
        world.items["cobblestone"] = 48
        state.set_inventory(world.inventory())
        with (self._no_new_site(), patch.object(world, "move_to", return_value={"pos": _stance(threshold)}),
              self.assertRaises(EnvBlocked)):
            drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(ex.acts, ["move_to"])
        self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
        self.now += 60
        put = world.place

        def after_entry(*args, **kwargs):
            self.assertEqual(world.walks[:2], [(outer, threshold), (threshold, inner)])
            return put(*args, **kwargs)

        with self._no_new_site(), patch.object(world, "place", side_effect=after_entry):
            skill = BuildSpawnShelter()
            drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")

    def test_hurt_during_earthwork_resumes_original_trial_across_slope(self):
        stand, trim = (1, 64, 0), (1, 64, -1)
        for distance, height in ((11, 2), (15, 1)):
            with self.subTest(distance=distance, height=height):
                remote = (stand[0], stand[1] + height, distance)
                world = _ExitWorld(obstacles={trim: "dirt", (remote[0], remote[1] - 1, remote[2]): "grass_block"})
                world.st.update(pos=_stance(stand), is_day=True, time_of_day=6000)
                world.items.update(cobblestone=96, shield=1)
                ex, state = world.session()
                with (patch.object(spawn_shelter, "select_shelter_site", return_value=evaluate_shelter_site(ex, *_CENTER)),
                      patch.object(world, "dig", side_effect=ApiError("interrupted", "hurt", {"cause": "hurt"})),
                      self.assertRaisesRegex(Replan, "hurt|interrupted")):
                    drive(BuildSpawnShelter(), ex, state)
                (trial,) = [tuple(args["pos"]) for op, args in world.calls if op == "place"]
                self.assertIsNone(memo_for(state).get_camp(dimension="overworld"))
                world.st["pos"] = _stance(remote)
                state.set_status(world.status())
                self.now += 16
                world.calls.clear()
                move = world.move_to

                def approach(*args, pos=None, rng=1, timeout=None, stop_on=None, **kwargs):
                    if block_cell(world.st["pos"]) == remote:
                        self.assertEqual((pos, rng, timeout, stop_on), (_stance(stand), 0, 5.0, ("hurt", "death")))
                        return GridWorld.move_to(world, pos=pos, rng=rng, timeout=timeout, stop_on=stop_on)
                    return move(*args, pos=pos, rng=rng, timeout=timeout, stop_on=stop_on, **kwargs)

                skill = RulePlanner(min_verified="live").choose(state).skill
                self.assertIsInstance(skill, BuildSpawnShelter)
                with self._no_new_site(), patch.object(world, "move_to", side_effect=approach):
                    drive(skill, ex, state)
                self.assertEqual([tuple(args["pos"]) for op, args in world.calls if op == "dig"], [trim])
                self.assertNotIn(trial, [tuple(args["pos"]) for op, args in world.calls if op == "place"])
                self.assertEqual(memo_for(state).get_camp(dimension="overworld")["pos"], list(_CENTER))

    def test_earthwork_move_timeout_lands_before_filling_pad_without_suspension(self):
        pad = (1, 63, 1)

        class LateLandingWorld(_ExitWorld):
            fault = False

            def dig(self, pos, collect=True, *, stop_on=None):
                receipt = super().dig(pos, collect, stop_on=stop_on)
                if tuple(pos) == pad:
                    self.st["pos"] = _stance(pad)
                    self.fault = True
                return receipt

            def move_to(self, *args, pos=None, **kwargs):
                if self.fault:
                    self.fault = False
                    GridWorld.move_to(self, pos=pos)
                    self.st["on_ground"] = False
                    raise ApiError("timeout", "earthwork move timed out while landing")
                return super().move_to(*args, pos=pos, **kwargs)

        for landing_after in (0.24, 0.53):
            with self.subTest(landing_after=landing_after):
                world = LateLandingWorld(obstacles={pad: "short_grass", (1, 62, 1): "stone"})
                ex, state = world.session()
                delays = []

                def sleep(delay):
                    delays.append(delay)
                    if sum(delays) >= landing_after:
                        world.st["on_ground"] = True

                settle = shelter_repair.settle_dry_landing
                skill = BuildSpawnShelter()
                with patch.object(shelter_repair, "settle_dry_landing", side_effect=lambda *a, **kw: settle(*a, **kw, sleep_fn=sleep)):
                    steps = drive(skill, ex, state)
                self.assertGreaterEqual(sum(delays), landing_after)
                self.assertLessEqual(sum(delays), 0.55)
                self.assertEqual(world.blocks[pad], "cobblestone")
                self.assertNotIn("shelter_work_suspended", [step["op"] for step in steps])
                self.assertEqual(skill.verify_done(state), "")

    def test_failed_repair_move_in_water_only_attempts_one_shore(self):
        world, ex, state = self._shell(_GAPS, 3)
        moves = []

        def no_landing(*args, pos, **kwargs):
            moves.append(block_cell(pos))
            world.st.update(pos=_stance((1, 64, 5)), in_water=True, on_ground=False)
            raise ApiError("path_not_found")

        shore = {"blocks": [{"name": "grass_block", "pos": [1, 63, 4]}]}
        with (self._no_new_site(), patch.object(world, "move_to", side_effect=no_landing),
              patch.object(world, "find_blocks", create=True, return_value=shore),
              self.assertRaises(EnvBlocked)):
            drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(moves, [_GATE, _POCKET])
        self.assertFalse(BuildSpawnShelter().can_start(state))


class EnterSpawnShelterThreatTests(unittest.TestCase):
    def _camp(self, *, distance=10, hp=8, door=False):
        world = _ExitWorld()
        center = (0, 64, 0)
        bp = shelter_blueprint(*center, direction=(-1, 0))
        world.blocks.update(dict.fromkeys((*bp["wall_cells"], *bp["roof_cells"]), "cobblestone"))
        if door:
            world.door = (-2, 64, 0)
            world.blocks.update({world.door: "oak_door", (-2, 65, 0): "oak_door"})
        world.blocks.update({(x, 63, 0): "grass_block" for x in range(-48, -3)})
        world.items = {"dirt": 2}
        world.st.update(pos=[0.5 - distance, 64.0, 0.5], health=hp, is_day=False, time_of_day=18000)
        ex, state = world.session()
        memo_for(state).set_camp(center, shelter_tier=1)
        return world, ex, state

    def test_night_radius_depends_on_health(self):
        for hp, distance, allowed in ((8, 30, False), (8, 25, False), (8, 16.5, False), (8, 16, True), (8, 10, True),
                                      (10, 40, True), (18, 40, True), (18, 49, False)):
            with self.subTest(hp=hp, distance=distance):
                _, ex, state = self._camp(distance=distance, hp=hp)
                if allowed:
                    skill = EnterSpawnShelter()
                    self.assertFalse(skill.blocked(state))
                    drive(skill, ex, state)
                    self.assertEqual(skill.verify_done(state), "")
                else:
                    self.assertTrue(EnterSpawnShelter.blocked(state))
                    with self.assertRaises(Replan):
                        drive(EnterSpawnShelter(), ex, state)
                    self.assertEqual(ex.acts, [])

    def test_wounded_radius_does_not_apply_to_daytime_refuge_lookup(self):
        world, _, state = self._camp(distance=25)
        world.st.update(is_day=True, time_of_day=6000)
        state.set_status(world.status())
        self.assertIsNotNone(spawn_shelter.nearby_spawn_refuge(state, state.snapshot()))

    def test_hostile_two_blocks_from_closeable_door_does_not_force_retreat(self):
        for distance, appears_midstep in ((4, False), (4, True), (2, False), (6, False)):
            with self.subTest(distance=distance, appears_midstep=appears_midstep):
                world, ex, state = self._camp(distance=distance, hp=20, door=True)
                world.open = distance == 2  # Already in the open doorway.
                hostile = {"name": "zombie_villager", "dist": 4.1}
                move = world.move_to

                def move_with_hostile(*args, **kwargs):
                    result = move(*args, **kwargs)
                    world.st["nearest_hostile"] = hostile
                    return result

                if not appears_midstep:
                    world.st["nearest_hostile"] = hostile
                    state.set_status(world.status())

                entry = RulePlanner()._night_surface_guard(state, state.snapshot(), "夜间避险").skill
                self.assertIsInstance(entry, EnterSpawnShelter)
                with patch.object(world, "move_to", side_effect=move_with_hostile):
                    drive(entry, ex, state)
                self.assertEqual(entry.verify_done(state), "")
                self.assertEqual(world.switches[-1], ((-1, 64, 0), False))
                self.assertTrue(all(target[0] >= start[0] for start, target in world.walks))

    def test_hostile_at_expanded_camp_entrance_still_allows_sealing(self):
        for distance, hp in ((5, 20.0), (6.2, 20.0), (7.5, 8.0), (-5, 8.0)):
            # Exterior stance +2, threshold +4.2, exterior limit, and camp-center limit.
            with self.subTest(distance=distance, hp=hp):
                world, ex, state = self._camp(distance=distance, hp=hp, door=True)
                if distance < 0:
                    world.blocks.update(dict.fromkeys(((4, 63, 0), (5, 63, 0)), "grass_block"))
                world.st["nearest_hostile"] = {"name": "zombie_villager", "dist": 4.1}
                state.set_status(world.status())

                entry = RulePlanner()._night_surface_guard(state, state.snapshot(), "夜间避险").skill
                self.assertIsInstance(entry, EnterSpawnShelter)
                drive(entry, ex, state)
                self.assertEqual(entry.verify_done(state), "")
                self.assertEqual(world.switches[-1], ((-1, 64, 0), False))
                self.assertFalse(getattr(state, "_refuge_threat_backoff", {}))

    def test_healthy_trip_continues_when_hostile_appears_at_sixteen_blocks(self):
        world, ex, state = self._camp(distance=26, hp=10, door=True)
        move = world.move_to

        def move_with_hostile(*args, **kwargs):
            result = move(*args, **kwargs)
            world.st["nearest_hostile"] = {"name": "zombie_villager", "dist": 4.1}
            return result

        skill = EnterSpawnShelter()
        with patch.object(world, "move_to", side_effect=move_with_hostile):
            drive(skill, ex, state)
        self.assertEqual(world.walks[0][1], (-16, 64, 0))
        self.assertEqual(skill.verify_done(state), "")
        self.assertFalse(getattr(state, "_refuge_threat_backoff", {}))

    def test_hostile_does_not_mask_broken_shell_during_preflight(self):
        world, ex, state = self._camp(distance=6.2, hp=8, door=True)
        del world.blocks[shelter_blueprint(0, 64, 0)["roof_cells"][0]]
        world.st["nearest_hostile"] = {"name": "zombie_villager", "dist": 4.1}
        state.set_status(world.status())

        skill = EnterSpawnShelter()
        with self.assertRaisesRegex(Replan, "营地墙顶不完整"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertFalse(getattr(state, "_refuge_threat_backoff", {}))
        world.st.pop("nearest_hostile")
        state.set_status(world.status())
        self.assertTrue(skill.blocked(state))

    def test_wounded_trip_is_rejected_when_confirmed_door_is_farther_away(self):
        world, ex, state = self._camp(distance=-6, hp=8, door=True)
        world.st["nearest_hostile"] = {"name": "zombie_villager", "dist": 4.1}
        state.set_status(world.status())
        self.assertFalse(EnterSpawnShelter.blocked(state))  # The memo doesn't know the door side.
        with self.assertRaisesRegex(Replan, "回营期间发现 12 格内敌怪"):
            drive(EnterSpawnShelter(), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertFalse(state.is_in_sealed_shelter())
        self.assertTrue(state._refuge_threat_backoff)

    def test_hostile_mid_route_cools_only_wounded_trip_after_reconnect(self):
        for hp in (8, 18):
            with self.subTest(hp=hp):
                world, ex, state = self._camp(distance=16, hp=hp)
                departure = world.status()
                started = monotonic()

                def move_with_hostile(*args, **kwargs):
                    # The next observed position is now 30 blocks from the camp, not at the waypoint.
                    world.st.update(pos=[-29.5, 64.0, 0.5],
                                    nearest_hostile={"name": "skeleton", "dist": 11.9})
                    return {"pos": world.st["pos"]}

                with (patch.object(world, "move_to", side_effect=move_with_hostile),
                      patch.object(spawn_shelter, "monotonic", return_value=started) as clock):
                    with self.assertRaisesRegex(Replan, "回营期间发现 12 格内敌怪"):
                        drive(EnterSpawnShelter(), ex, state)
                    self.assertEqual(ex.acts, ["move_to"])
                    self.assertFalse(state.is_in_sealed_shelter())
                    state.set_status({**departure, "ready": False})
                    world.st = departure
                    state.set_status(world.status())
                    clock.return_value = started + 119.99
                    if hp == 8:
                        self.assertTrue(EnterSpawnShelter.blocked(state))
                        with self.assertRaises(Replan):
                            drive(EnterSpawnShelter(), ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                    else:
                        self.assertFalse(EnterSpawnShelter.blocked(state))
                    clock.return_value = started + 120
                    self.assertFalse(EnterSpawnShelter.blocked(state))

    def test_hurt_error_partial_receipt_and_health_drop_cool_camp(self):
        for evidence in ("error", "partial_receipt", "health_drop"):
            with self.subTest(evidence=evidence):
                world, ex, state = self._camp(hp=18)
                departure = world.status()
                move = world.move_to

                def hurt_on_hop(*args, **kwargs):
                    if evidence == "error":
                        raise ApiError("interrupted", extra={"cause": "hurt"})
                    result = move(*args, **kwargs)
                    if evidence == "partial_receipt":
                        return {**result, "interrupted_by": "hurt"}
                    world.st["health"] -= 1
                    return result

                with patch.object(world, "move_to", side_effect=hurt_on_hop):
                    with self.assertRaises(Replan):
                        drive(EnterSpawnShelter(), ex, state)
                self.assertEqual(ex.acts, ["move_to"])
                state.set_status(departure)
                self.assertTrue(EnterSpawnShelter.blocked(state))

    def test_abort_at_action_boundary_with_hostile_cools_only_that_camp_and_scope(self):
        _, ex, state = self._camp(distance=16)
        departure = state.snapshot()
        enter = EnterSpawnShelter()
        self.assertFalse(enter.step(ex, state))
        # Safety closes the generator after observing a threat beyond the expanded entrance range.
        state.set_status({**state.snapshot(), "pos": [-7.5, 64.0, 0.5],
                          "nearest_hostile": {"name": "skeleton", "dist": 5}})
        enter.abort()
        state.set_status(departure)
        self.assertTrue(enter.blocked(state))

        memo = memo_for(state)
        memo.set_camp((-12, 64, 0), shelter_tier=1)
        self.assertFalse(enter.blocked(state))
        memo.set_camp((0, 64, 0), shelter_tier=1)
        self.assertTrue(enter.blocked(state))
        state.set_status({**departure, "dimension": "the_nether"})
        state.set_status(departure)
        self.assertFalse(enter.blocked(state))

    def test_broken_shell_and_route_failure_keep_existing_cooldown_rules(self):
        for fault in ("shell", "route"):
            with self.subTest(fault=fault):
                world, ex, state = self._camp()
                started = monotonic()
                with patch.object(spawn_shelter, "monotonic", return_value=started) as clock:
                    if fault == "shell":
                        del world.blocks[shelter_blueprint(0, 64, 0)["roof_cells"][0]]
                        with self.assertRaises(Replan):
                            drive(EnterSpawnShelter(), ex, state)
                        clock.return_value = started + 120
                        self.assertTrue(EnterSpawnShelter.blocked(state))
                        clock.return_value = started + 300
                    else:
                        with (patch.object(world, "move_to", side_effect=ApiError("path_not_found")),
                              self.assertRaises(Replan)):
                            drive(EnterSpawnShelter(), ex, state)
                    self.assertFalse(EnterSpawnShelter.blocked(state))
