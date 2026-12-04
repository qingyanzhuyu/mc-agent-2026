from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop import LoopConfig, MainLoop
from mcagent.loop.goals import GoalSpec
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.runtime import EnvBlocked, Replan
from mcagent.skills import REGISTRY, spawn_shelter
from mcagent.skills.shelter_site import ShelterTerrainBlocked
from mcagent.skills.spawn_shelter import BuildSpawnShelter
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import ShelterWork, memo_for


class DayShelterYieldTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.world = GridWorld(items={"cobblestone": 60, "iron_pickaxe": 1,
                                     "crafting_table": 1, "oak_planks": 2})
        self.world.st.update(dimension="overworld", time_of_day=6000)
        self.ex, self.state = self.world.session()
        self.registry = {name: REGISTRY[name] for name in (
            "build_spawn_shelter", "craft_gear", "gather_wood", "gather_food",
            "night_shelter", "emergency_escape",
        )}
        furnace = GoalSpec("camp_furnace", "合成熔炉", "T0_PREP", 0, "craft_gear",
                           skill_args=(("item", "furnace"),), prereq_items=("crafting_table>=1",),
                           done_items=("furnace>=1",), stage="graduated")
        sticks = GoalSpec("camp_sticks", "合成木棍", "T0_PREP", 0, "craft_gear",
                          skill_args=(("item", "stick"),), prereq_goals=(furnace.id,),
                          done_items=("stick>=4",), stage="graduated")
        self.goals = (furnace, sticks)

    def planner(self, *, strategy="rule", goals=True, **kwargs):
        return CampaignPlanner(registry=self.registry, ledger=self.goals if goals else (),
                               strategy=strategy, clock=lambda: self.now, **kwargs)

    def select(self, planner):
        return planner.select(self.state, []).skill

    def fail_new_shelter(self, planner, elapsed=90.0, *, environment=False):
        skill = self.select(planner)
        self.assertIsInstance(skill, BuildSpawnShelter)
        failure = (EnvBlocked("无地基", missing_predicate="shelter_flat_site",
                              searched_volume="出生点外缘", wake_on="chunk_moved")
                   if environment else Replan("地基不可达"))
        with patch.object(spawn_shelter, "select_shelter_site", side_effect=failure):
            with self.assertRaises(type(failure)) as caught:
                drive(skill, self.ex, self.state)
        self.now += elapsed
        if environment:
            planner.record_environment_block(skill, caught.exception, self.state, elapsed_s=elapsed)
        else:
            planner.record_skill_outcome(skill.name, ok=False, elapsed_s=elapsed)
        return self.now

    def set_status(self, **changes):
        self.world.st.update(changes)
        self.state.set_status(self.world.status())

    def test_daytime_equipped_camp_prioritizes_scoring_goal(self):
        goal = replace(self.goals[0], tier="T1", score=5)
        for items, armor, slept, has_kit in (
            ({"shield": 1}, 0, True, True),
            ({"white_bed": 1}, 6, False, False),
            ({"white_bed": 1, "iron_helmet": 1}, 0, False, True),
        ):
            with self.subTest(items=items, armor=armor, slept=slept, has_kit=has_kit):
                self.ex, self.state = self.world.session()
                self.set_status(armor_points=armor)
                inv = self.world.inventory()
                inv["items"].extend({"name": item, "count": count} for item, count in items.items())
                self.state.set_inventory(inv)
                camp = (4, 64, 0)
                memo_for(self.state).set_camp(camp, chest=camp if has_kit else None, shelter_tier=0)
                planner = CampaignPlanner(registry=self.registry, ledger=(goal,), clock=lambda: self.now)
                if slept:
                    planner.record_skill_outcome(
                        "sleep_in_bed", ok=True, completed_advs={"minecraft:adventure/sleep_in_bed"},
                    )
                choice = planner.select(self.state, [])
                self.assertEqual(getattr(choice.skill, "name", None), "craft_gear")
                self.assertEqual(choice.goal_work_for, goal.id)

    def test_new_shelter_kept_when_daytime_gate_is_not_fully_met(self):
        for camp, bed, shield, tick in (
            (False, True, True, 6000),
            (True, False, True, 6000),
            (True, True, False, 6000),
            (True, False, True, 15000),
        ):
            with self.subTest(camp=camp, bed=bed, shield=shield, tick=tick):
                self.world.items.update(white_bed=int(bed), shield=int(shield))
                self.world.st.update(time_of_day=tick, armor_points=5)
                self.ex, self.state = self.world.session()
                if camp:
                    memo_for(self.state).set_camp((4, 64, 0), chest=(4, 64, 0), shelter_tier=0)
                self.assertIsInstance(self.select(self.planner()), BuildSpawnShelter)

    def test_night_equipped_camp_does_not_start_new_shelter(self):
        self.world.items["iron_chestplate"] = 1
        self.set_status(time_of_day=18000, is_day=False, armor_points=6)
        memo_for(self.state).set_camp((4, 64, 0), chest=(4, 64, 0), shelter_tier=0)
        for held_bed in (True, False):
            with self.subTest(held_bed=held_bed):
                self.world.items["white_bed"] = int(held_bed)
                self.state.set_inventory(self.world.inventory())
                planner = self.planner(goals=False)
                if not held_bed:
                    planner.record_skill_outcome(
                        "sleep_in_bed", ok=True, completed_advs={"minecraft:adventure/sleep_in_bed"},
                    )
                self.assertNotIsInstance(self.select(planner), BuildSpawnShelter)

    def test_equipped_camp_can_resume_but_not_replace_near_complete_shelter(self):
        for tick in (6000, 18000):
            with self.subTest(tick=tick):
                self.set_status(time_of_day=tick, is_day=tick < 12000)
                self.world.items.update(shield=1, white_bed=1)
                self.state.set_inventory(self.world.inventory())
                memo = memo_for(self.state)
                memo.set_camp((4, 64, 0), chest=(4, 64, 0), shelter_tier=0)
                center = (1, 64, 0)
                bp = spawn_shelter.shelter_blueprint(*center)
                confirmed = set(bp["wall_cells"] + bp["roof_cells"][1:])
                scope = {"dimension": "overworld", "server": self.state.st.get("server")}
                memo.record_shelter_work(
                    ShelterWork(center, (0, 1), confirmed, center, foundation_ready=True), **scope,
                )
                with patch("mcagent.loop.starter_skills.PROTECTED_ZONES", new=[]):
                    resume = self.select(self.planner())
                    self.assertIsInstance(resume, BuildSpawnShelter)
                    # The remembered site can disappear between selection and execution.
                    memo.clear_shelter_work(center, **scope)
                    with patch.object(spawn_shelter, "select_shelter_site", side_effect=AssertionError("new site search")):
                        with self.assertRaisesRegex(Replan, "近完工避难所已不可续建"):
                            drive(resume, self.ex, self.state)

    def test_long_failure_yields_to_goal_until_240_seconds_even_after_move_and_reconnect(self):
        for strategy in ("legacy", "rule"):
            with self.subTest(strategy=strategy):
                planner = self.planner(strategy=strategy)
                start = self.fail_new_shelter(planner)
                self.assertEqual(self.select(planner).name, "craft_gear")
                self.set_status(ready=False)
                self.world.items["oak_log"] = 1
                self.state.set_inventory(self.world.inventory())
                planner.record_skill_outcome("gather_wood", ok=True)
                self.set_status(ready=True, pos=[32.5, 64.0, 0.5])
                self.now = start + 239.9
                self.assertEqual(self.select(planner).name, "craft_gear")
                self.now = start + 240.0
                self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_repeated_daytime_construction_disconnects_yield_to_scoring(self):
        goal = replace(self.goals[0], tier="T1", score=5)
        planner = CampaignPlanner(registry=self.registry, ledger=(goal,), clock=lambda: self.now)
        select, status = planner.select, self.world.status
        dispatches = []
        action_times = iter((29.1, 32.9))
        disconnected = False

        def next_dispatch(state, failures):
            choice = select(state, failures)
            dispatches.append(choice)
            if len(dispatches) == 3 or not isinstance(choice.skill, BuildSpawnShelter):
                return PlanDecision(None, "rule", "test complete", stop_episode=True)
            return choice

        def build(_skill, ex, *_args):
            yield ex.dig(pos=(1, 64, 0), collect=False)

        def disconnect_during_dig(_pos, **_kwargs):
            nonlocal disconnected
            self.now += next(action_times)
            disconnected = True
            raise ApiError("not_connected", "bot disconnected while dig was running")

        def read_status(**_kwargs):
            if disconnected:
                raise ApiError("not_connected", "bot not connected")
            return status()

        def reconnect():
            nonlocal disconnected
            self.now += 31.0
            disconnected = False

        loop = MainLoop(
            self.world, self.state, self.ex, planner, clock=lambda: self.now,
            config=LoopConfig(enable_monitor=False, enable_roadside_scan=False),
            sleep=lambda _: None, log=lambda _: None,
        )
        with (
            patch.object(planner, "select", side_effect=next_dispatch),
            patch.object(spawn_shelter, "select_shelter_site", return_value={"center": (1, 64, 0)}),
            patch.object(BuildSpawnShelter, "_build_tier1_site", build),
            patch.object(self.world, "dig", side_effect=disconnect_during_dig),
            patch.object(self.world, "status", side_effect=read_status),
            patch.object(self.world, "wait_ready", side_effect=read_status, create=True),
            patch.object(self.world, "ensure_connected", side_effect=reconnect, create=True),
        ):
            result = loop.run()

        self.assertEqual([d.skill.name if d.skill else None for d in dispatches],
                         ["build_spawn_shelter", "build_spawn_shelter", "craft_gear"])
        self.assertEqual(dispatches[-1].goal_work_for, goal.id)
        self.assertFalse(any(d.skill.is_cooling() for d in dispatches[:2]))
        self.assertEqual(result.deaths_recovered, 0)

    def test_short_failure_does_not_defer(self):
        planner = self.planner()
        self.fail_new_shelter(planner, elapsed=45.0)
        self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_two_short_failures_yield_to_scoring_goal_for_240_seconds(self):
        goal = replace(self.goals[0], tier="T1", score=5)
        planner = CampaignPlanner(registry=self.registry, ledger=(goal,), clock=lambda: self.now)
        first_end = self.fail_new_shelter(planner, elapsed=5.0, environment=True)
        self.set_status(pos=[32.5, 64.0, 0.5])  # Clear the first site's local environment block.
        self.now = first_end + 235.0  # Second failure ends exactly 240 seconds after the first.
        shelter = self.select(planner)
        self.assertIsInstance(shelter, BuildSpawnShelter)
        with patch.object(spawn_shelter, "_terrain_scan_paused", return_value=True):
            with self.assertRaises(Replan):
                drive(shelter, self.ex, self.state)
        self.assertFalse(shelter.started_new_tier1)
        self.now += 5.0
        planner.record_skill_outcome(shelter.name, ok=False, elapsed_s=5.0)

        hold = planner.rules._day_shelter
        self.assertTrue(hold.active(self.state, ()))
        choice = planner.select(self.state, [])
        self.assertEqual(choice.goal_work_for, goal.id)
        self.assertEqual(choice.skill.name, "craft_gear")
        self.now += 239.9
        self.assertEqual(self.select(planner).name, "craft_gear")
        self.now += 0.1
        self.assertFalse(hold.active(self.state, ()))
        self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_short_terrain_failures_180_5_seconds_apart_defer(self):
        planner = self.planner()
        with (
            patch.object(spawn_shelter, "monotonic", side_effect=lambda: self.now),
            patch.object(spawn_shelter, "select_shelter_site", side_effect=ShelterTerrainBlocked((0, 64, 0))),
        ):
            for attempt_at in (self.now, self.now + 180.5):
                self.now = attempt_at
                skill = self.select(planner)
                self.assertIsInstance(skill, BuildSpawnShelter)
                with self.assertRaises(ShelterTerrainBlocked) as caught:
                    drive(skill, self.ex, self.state)
                self.now += 0.1
                planner.record_environment_block(skill, caught.exception, self.state, elapsed_s=0.1)

        self.assertTrue(planner.rules._day_shelter.active(self.state, ()))

    def test_short_failures_are_scoped_to_the_current_session_and_chunk(self):
        planner = self.planner()
        self.fail_new_shelter(planner, elapsed=5.0)
        self.now += 235.5  # Outside the legacy soft-yield window.
        self.fail_new_shelter(planner, elapsed=5.0)
        self.assertFalse(planner.rules._day_shelter.active(self.state, ()))
        self.assertEqual(self.select(planner).name, "craft_gear")

        self.ex, self.state = self.world.session()
        self.fail_new_shelter(planner, elapsed=5.0)
        self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_success_breaks_daytime_shelter_failure_streak(self):
        planner = self.planner()
        self.fail_new_shelter(planner, elapsed=5.0)
        shelter = self.select(planner)
        self.assertIsInstance(shelter, BuildSpawnShelter)
        planner.record_skill_outcome(shelter.name, ok=True)
        self.fail_new_shelter(planner, elapsed=5.0)
        self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_long_environment_failure_remains_deferred_after_local_block_clears(self):
        planner = self.planner()
        self.fail_new_shelter(planner, environment=True)
        self.set_status(pos=[32.5, 64.0, 0.5])
        self.assertEqual(self.select(planner).name, "craft_gear")

    def test_only_confirmed_objective_completion_or_new_server_advancement_releases(self):
        for release in ("goal", "advancement"):
            with self.subTest(release=release):
                self.world.items.pop("furnace", None)
                self.state.set_inventory(self.world.inventory())
                planner = self.planner()
                old = {"minecraft:story/smelt_iron"}
                planner.record_skill_outcome("smelt_iron", ok=True, completed_advs=old)
                self.fail_new_shelter(planner)
                step = self.select(planner)
                self.assertEqual(step.name, "craft_gear")
                planner.record_skill_outcome(step.name, ok=True, completed_advs=old)
                step = self.select(planner)
                self.assertEqual(step.name, "craft_gear")
                if release == "goal":
                    self.world.items["furnace"] = 1
                    self.state.set_inventory(self.world.inventory())
                    planner.record_skill_outcome(step.name, ok=True, completed_advs=old)
                else:
                    planner.record_skill_outcome(step.name, ok=False, completed_advs=old | {"minecraft:story/iron_tools"})
                self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_proactive_food_takes_precedence_during_yield(self):
        planner = self.planner(goals=False)
        self.fail_new_shelter(planner)
        self.set_status(food=13)
        self.assertEqual(self.select(planner).name, "gather_food")

    def test_same_chunk_second_failure_holds_construction_even_without_a_candidate(self):
        planner = self.planner()
        # The incomplete furnace goal cannot start without its declared table prerequisite.
        self.world.items.pop("crafting_table")
        self.world.items.pop("oak_planks")
        self.state.set_inventory(self.world.inventory())
        start = self.fail_new_shelter(planner)
        second_end = self.fail_new_shelter(planner)
        self.world.items["crafting_table"] = 1
        self.state.set_inventory(self.world.inventory())
        self.now = start + 240.0
        self.assertEqual(self.select(planner).name, "craft_gear")
        self.now = second_end + 300.0
        self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_dusk_night_explicit_and_nether_paths_do_not_yield(self):
        planner = self.planner()
        self.fail_new_shelter(planner)
        focus = self.planner(mode="focus", focus_skill="build_spawn_shelter")
        self.assertIsInstance(self.select(focus), BuildSpawnShelter)
        self.set_status(time_of_day=12650)
        self.assertIsInstance(self.select(planner), BuildSpawnShelter)
        self.set_status(time_of_day=15000, health=12, nearest_hostile={"name": "zombie", "dist": 10})
        self.assertEqual(self.select(planner).name, "night_shelter")
        self.set_status(dimension="the_nether", health=20, nearest_hostile=None)
        self.assertEqual(self.select(planner).args["mode"], "nether_bunker")

    def test_long_automatic_dusk_failure_does_not_start_daytime_yield(self):
        planner = self.planner()
        self.set_status(time_of_day=12650)
        self.fail_new_shelter(planner)
        self.set_status(time_of_day=6000)
        self.assertIsInstance(self.select(planner), BuildSpawnShelter)

    def test_resume_offer_cannot_fall_through_to_full_site_selection(self):
        planner = self.planner()
        self.fail_new_shelter(planner)
        # C-245 is independent: offer its resume path, then test stale readiness and disappearance
        # before the new-site fallback. Neither may scan for a different foundation.
        for still_offered in (False, True):
            with self.subTest(still_offered=still_offered), patch.object(
                spawn_shelter, "near_complete_shelter_ready", return_value=True, create=True,
            ) as offer:
                resume = self.select(planner)
                self.assertIsInstance(resume, BuildSpawnShelter)
                offer.return_value = still_offered
                with patch.object(spawn_shelter, "select_shelter_site", side_effect=AssertionError("new site search")):
                    with self.assertRaises(Replan):
                        drive(resume, self.ex, self.state)
