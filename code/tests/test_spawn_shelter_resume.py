from __future__ import annotations

import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills.night_shelter import NightShelter
from mcagent.skills.shelter_site import select_shelter_site
from mcagent.skills.spawn_shelter import BuildSpawnShelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_shelter_site_fast_scan import _floor, _ShelterRouteWorld
from tests.test_spawn_shelter_exit import _ExitWorld


class Tier1StructuralRetryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]))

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


class Tier1SiteSearchPauseTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.enterContext(patch("mcagent.skills.spawn_shelter.monotonic", new=lambda: self.now))
        self.enterContext(patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]))
        self.enterContext(patch("mcagent.skills.base._COOLDOWN", new={}))
        self.select = self.enterContext(patch(
            "mcagent.skills.spawn_shelter.select_shelter_site", wraps=select_shelter_site,
        ))

    def session(self, world):
        world.st.update(dimension="overworld", is_day=False, time_of_day=15000)
        ex, state = world.session()
        memo_for(state).set_spawn([0, 64, 0], dimension="overworld")
        return ex, state

    def cannot_build(self, ex, state):
        with self.assertRaises(Replan) as raised:
            drive(BuildSpawnShelter(), ex, state)
        self.assertNotIsInstance(raised.exception, EnvBlocked)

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
        ex, state = self.session(world)
        self.cannot_build(ex, state)
        self.now = 1120.0
        world.blocks.clear()
        world.invalidate_block_cache(full=True)
        self.cannot_build(ex, state)
        self.assertEqual(self.select.call_count, 3)
        self.assertFalse(BuildSpawnShelter().can_start(state))

    def test_not_ready_block_read_does_not_rearm_expired_pause(self):
        world = _ShelterRouteWorld(blocks=_floor(10), items={"cobblestone": 64})
        ex, state = self.session(world)
        self.cannot_build(ex, state)
        self.now = 1060.0
        world.invalidate_block_cache(full=True)
        with patch.object(world, "get_block", side_effect=ApiError("not_ready", "loading blocks")):
            with self.assertRaises(ApiError) as raised:
                drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(raised.exception.code, "not_ready")
        self.assertTrue(BuildSpawnShelter().can_start(state))

    def test_static_shortage_is_still_environment_blocked(self):
        world = _ShelterRouteWorld(items={"cobblestone": 64})
        ex, state = self.session(world)
        with self.assertRaises(EnvBlocked) as raised:
            drive(BuildSpawnShelter(), ex, state)
        self.assertEqual(raised.exception.missing_predicate, "shelter_flat_site")
        self.assertEqual(raised.exception.wake_on, "chunk_moved")
        self.assertTrue(BuildSpawnShelter().can_start(state))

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
