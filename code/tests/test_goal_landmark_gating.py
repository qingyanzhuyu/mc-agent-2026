"""Regression coverage for landmark objective gating, ordering, and navigation cooldowns."""
from math import dist, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from requests import ReadTimeout

from mcagent.client import ApiError
from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.diamond_push import side_landmark_travel, side_trip_estimate
from mcagent.loop.goals import GOAL_MAP, GoalSpec, goal_landmarks_satisfied, rank_actionable_goals
from mcagent.loop.objective_opportunities import local_opportunity_reason
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates, resolve_objective
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import make
from mcagent.skills import landmark_nav
from mcagent.skills.landmark_nav import walk_to_landmark_anchor
from mcagent.skills.survey import DiscoverStructure
from mcagent.skills.t4_quick_exploits import DecoratedPotSherds
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.world_memo import memo_for


WOLF_ARMOR = (GOAL_MAP["remove_wolf_armor"], GOAL_MAP["repair_wolf_armor"])
FOUNDATION = tuple(GOAL_MAP[g] for g in (
    "smelt_iron", "iron_tools", "obtain_armor", "plant_seed", "deflect_arrow",
))


class GoalLandmarkGatingTests(unittest.TestCase):
    def setUp(self):
        self.state = State()
        self.set_position(0)
        self.state.set_inventory({"items": [
            {"name": item, "count": count, "slot": slot}
            for slot, (item, count) in enumerate((
                ("stone_pickaxe", 1), ("furnace", 1), ("raw_iron", 6),
                ("coal", 2), ("oak_log", 3), ("shears", 1), ("armadillo_scute", 6),
            ))
        ]})
        self.memo = memo_for(self.state)

    def set_position(self, x, dimension="overworld"):
        self.state.set_status({"ready": True, "alive": True, "health": 20,
                               "dimension": dimension, "biome": "forest", "pos": [x, 64, 0]})

    def assert_wolf_armor_landmarks(self, eligible):
        for goal in WOLF_ARMOR:
            with self.subTest(goal=goal.id):
                self.assertEqual(goal_landmarks_satisfied(goal, self.memo, state=self.state), eligible)

    def test_underwater_archaeology_without_ruin_tag_requires_water_breathing(self):
        self.state.set_status({**self.state.st, "pos": [10130.5, 64, -25717.5]})
        self.memo.record_landmark("archaeology", (10142, 52, -25718))
        goal = GOAL_MAP["obtain_sniffer_egg"]

        self.assertIsNone(side_landmark_travel(goal, self.state, self.state.st, self.memo))
        suspension = side_trip_estimate(
            goal, (goal,), self.state, self.state.st, self.memo, telemetry=None, failed=False, timed_out=False,
        )
        self.assertIn("水下呼吸未就绪", suspension)

        self.state.set_status({**self.state.st, "effects": [{"name": "water_breathing", "duration_s": 180}]})
        self.assertIsNotNone(side_landmark_travel(goal, self.state, self.state.st, self.memo))

    def test_brush_armadillo_stays_out_of_planners_with_only_a_visited_badlands_record(self):
        goal = GOAL_MAP["brush_armadillo"]
        self.state.set_inventory({"items": [
            {"name": "iron_pickaxe", "count": 1, "slot": 0},
            {"name": "brush", "count": 1, "slot": 1},
        ]})
        self.memo.record_biome("badlands")
        self.memo.record_biome("forest", pos=[0, 64, 0], observed_at=1)
        self.memo.record_biome("forest", pos=[16, 64, 0], observed_at=2)

        self.assertFalse(goal_landmarks_satisfied(goal, self.memo))
        self.assertEqual(rank_actionable_goals(self.state, (goal,)), [])
        menu, suspended = collect_objective_candidates(self.state, ledger=(goal,))
        self.assertEqual(menu, [])
        self.assertEqual([row.goal_id for row in suspended], [goal.id])

        # A single biome anchor plus an unrelated nearby animal is still insufficient.
        self.memo.record_biome("badlands", pos=[1, 64, 0], observed_at=3)
        self.memo.record_landmark("wolf", [2, 64, 0], meta={"entity": "wolf"})
        self.assertFalse(goal_landmarks_satisfied(goal, self.memo, state=self.state))

    def test_single_chunk_15_tick_visit_does_not_enter_either_planner(self):
        for tick in range(15):
            self.memo.record_biome("badlands", pos=[1, 64, 0], observed_at=tick / 20)
        self.memo.record_biome("forest", pos=[0, 64, 0], observed_at=15 / 20)
        # A far later decision must not turn the historical sighting into a long visit.
        self.memo.record_biome("forest", pos=[0, 64, 0], observed_at=3600)
        self.assert_wolf_armor_landmarks(False)
        ledger = FOUNDATION + WOLF_ARMOR
        ranked = rank_actionable_goals(self.state, ledger)
        self.assertIn("smelt_iron", {step.step_goal.id for step in ranked})
        self.assertTrue({goal.id for goal in WOLF_ARMOR}.isdisjoint(step.root_goal.id for step in ranked))
        menu, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertIn("smelt_iron", {g.goal_id for g in menu})
        self.assertTrue({goal.id for goal in WOLF_ARMOR}.isdisjoint(g.goal_id for g in menu))

    def test_removal_waits_for_iron_even_with_confirmed_biome(self):
        remove, repair = WOLF_ARMOR
        smelt, tools, *_ = FOUNDATION
        self.assertIn(smelt.id, remove.prereq_goals)
        self.assertGreaterEqual(remove.est_cost_s, 480)
        self.assertGreaterEqual(repair.est_cost_s, 480)
        self.memo.record_biome("badlands", pos=[15, 64, 0], observed_at=0)
        self.memo.record_biome("badlands", pos=[16, 64, 0], observed_at=0.5)
        self.assert_wolf_armor_landmarks(True)

        ledger = (smelt, tools, remove)
        ranked = rank_actionable_goals(self.state, ledger)
        self.assertIn(ranked[0].root_goal.id, (smelt.id, tools.id))
        self.assertEqual(ranked[0].step_goal.id, smelt.id)
        self.assertNotIn(remove.id, {step.root_goal.id for step in ranked})
        menu, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertNotIn(remove.id, {g.goal_id for g in menu})
        focused = rank_actionable_goals(self.state, ledger, target_goal=remove.id)
        self.assertEqual((focused[0].root_goal.id, focused[0].step_goal.id), (remove.id, smelt.id))
        menu, _ = collect_objective_candidates(self.state, ledger=ledger, completed_advs=smelt.done_advancements)
        self.assertEqual([goal.goal_id for goal in menu], [tools.id])
        kwargs = dict(ledger=ledger, completed_advs=smelt.done_advancements, exclude_goals={tools.id})
        menu, _ = collect_objective_candidates(self.state, **kwargs)
        self.assertNotIn(remove.id, {g.goal_id for g in menu})
        self.state.set_inventory({"items": [
            *self.state.inventory["items"], {"name": "iron_pickaxe", "count": 1, "slot": 7},
        ]})
        menu, _ = collect_objective_candidates(self.state, **kwargs)
        self.assertIn(remove.id, {g.goal_id for g in menu})

    def test_trial_goals_wait_for_a_live_iron_pick_and_equipped_armor(self):
        discover, rockets = (GOAL_MAP[gid] for gid in ("minecraft_trials_edition", "who_needs_rockets"))
        self.memo.record_landmark("trial_chambers", (10, 63, 0), meta={"visited": True})
        ledger = (discover, rockets)
        for pick, armor, completed, eligible in (
            ("stone_pickaxe", 0, (), set()),
            ("iron_pickaxe", 2, (), set()),
            ("iron_pickaxe", 6, (), {discover.id, rockets.id}),
            ("iron_pickaxe", 6, discover.done_advancements, {rockets.id}),
            ("stone_pickaxe", 6, (*discover.done_advancements, "minecraft:story/iron_tools"), set()),
            ("iron_pickaxe", 0, (*discover.done_advancements, "minecraft:story/obtain_armor"), set()),
        ):
            with self.subTest(pick=pick, armor=armor, completed=completed):
                self.state.set_status({**self.state.st, "is_day": True, "time_of_day": 5000,
                                       "armor_points": armor})
                self.state.set_inventory(GridWorld(items={pick: 1, "stone_axe": 1}).inventory())
                for goal in ledger:
                    planner = RulePlanner(ledger=ledger, target_goal=goal.id)
                    planner.completed_advancements.update(completed)
                    skill, _ = planner.expand_objective_skill(self.state)
                    expected = None
                    if goal.id in eligible:
                        expected = rockets.skill if discover.done_advancements[0] in completed else discover.skill
                    self.assertEqual(getattr(skill, "name", None), expected)
                menu, _ = collect_objective_candidates(self.state, ledger=ledger, completed_advs=completed)
                self.assertEqual({row.goal_id for row in menu}, eligible)

    def test_focused_trial_replaces_lost_iron_pick_before_departing(self):
        goal = GOAL_MAP["minecraft_trials_edition"]
        self.state.set_status({**self.state.st, "is_day": True, "time_of_day": 5000,
                               "food": 20, "on_ground": True, "armor_points": 0})
        self.state.set_inventory(GridWorld(items={
            "stone_pickaxe": 1, "furnace": 1, "crafting_table": 1, "stick": 3,
        }).inventory())
        # Old checkpoints could have only the tuff facade under the ominous-vault tag.
        self.memo.record_landmark("trial_vault_ominous", (100, 7, 0),
                                  meta={"block": "chiseled_tuff_bricks", "radar": True})
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "memo.json"
            self.memo.save_checkpoint(checkpoint)
            self.memo.clear()
            self.assertTrue(self.memo.load_checkpoint(checkpoint))
        completed = {"minecraft:story/mine_diamond", "minecraft:story/iron_tools",
                     "minecraft:story/smelt_iron", "minecraft:story/obtain_armor"}
        planner = RulePlanner(target_goal=goal.id)
        planner.completed_advancements.update(completed)
        menu, _ = collect_objective_candidates(self.state, focus_goals=goal.id, completed_advs=completed)
        trial = next(candidate for candidate in menu if candidate.goal_id == goal.id)
        self.assertIn("iron_tools", trial.missing_prereqs)
        self.assertFalse(planner.targets_exhausted(self.state))
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertEqual(getattr(skill, "name", None), "smelt_iron", reason)

        self.state.set_inventory(GridWorld(items={
            "iron_ingot": 3, "crafting_table": 1, "stick": 3, "stone_pickaxe": 1,
        }).inventory())
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertEqual((getattr(skill, "name", None), getattr(skill, "args", {}).get("item")),
                         ("craft_iron_gear", "iron_pickaxe"), reason)

        self.state.set_inventory(GridWorld(items={"iron_pickaxe": 1}).inventory())
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertEqual((getattr(skill, "name", None), getattr(skill, "args", {}).get("structure")),
                         ("discover_structure", "trial_chambers"), reason)

    def test_dwell_counts_observation_intervals_not_time_away_or_duplicate_sample(self):
        pos = [2, 64, 0]
        for t in (0, 1, 2):
            self.memo.record_biome("minecraft:wooded_badlands", pos=pos, observed_at=t)
        # A cached biome with a patched position is not a new chunk observation.
        self.memo.record_biome("wooded_badlands", pos=[18, 64, 0], observed_at=2)
        self.memo.record_biome("forest", pos=pos, observed_at=3)
        for t in (100, 101, 102, 1000):
            self.memo.record_biome("wooded_badlands", pos=pos, observed_at=t)
        self.assert_wolf_armor_landmarks(False)
        self.memo.record_biome("wooded_badlands", pos=pos, observed_at=1001)
        self.assert_wolf_armor_landmarks(True)
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "memo.json"
            self.memo.save_checkpoint(checkpoint)
            self.memo.clear()
            self.assert_wolf_armor_landmarks(False)
            self.assertTrue(self.memo.load_checkpoint(checkpoint))
            self.assert_wolf_armor_landmarks(True)

    def test_entity_alternative_needs_nearby_biome_and_key_entity_in_same_dimension(self):
        self.memo.record_biome("badlands", pos=[0, 64, 0], observed_at=0)
        self.memo.record_landmark("wolf", [0, 64, 0], dimension="the_nether", meta={"entity": "wolf"})
        self.memo.record_landmark("wolf", [97, 64, 0], meta={"entity": "wolf"})
        self.memo.record_landmark("badlands", [8, 64, 0], meta={"block": "terracotta"})
        self.assert_wolf_armor_landmarks(False)
        self.set_position(1)
        self.assert_wolf_armor_landmarks(True)
        self.set_position(194)
        self.assert_wolf_armor_landmarks(False)
        self.set_position(0, "the_nether")
        self.assert_wolf_armor_landmarks(False)
        self.set_position(0)
        self.memo.record_landmark("savanna", [24, 64, 0], meta={"entity": "armadillo"})
        self.assert_wolf_armor_landmarks(True)

    def test_roadside_scan_records_wolf_without_counting_cached_status_as_another_chunk(self):
        def get_entities(*, radius, types):
            wolf = {"name": "wolf", "pos": [6, 64, 0]}
            return {"entities": [wolf] if "wolf" in types else []}

        client = SimpleNamespace(get_entities=get_entities)
        planner = CampaignPlanner(mode="campaign", strategy="rule")
        loop = MainLoop(client, self.state, Executor(client, self.state), planner,
                        config=LoopConfig(enable_monitor=False, enable_roadside_scan=True),
                        log=lambda *_: None)
        self.state.set_status({**self.state.st, "biome": "badlands", "pos": [15, 64, 0]})
        loop._record_current_biome()
        self.state.patch_action({"pos": [16, 64, 0]}, action="move_to")
        loop._record_current_biome()
        self.assert_wolf_armor_landmarks(False)
        loop._maybe_roadside_scan(force=True)
        self.assert_wolf_armor_landmarks(True)


class OminousBottleOpportunityTests(unittest.TestCase):
    def setUp(self):
        self.prep = GOAL_MAP["prep_ominous_bottle"]
        self.revault = GOAL_MAP["revaulting"]
        self.ledger = tuple(GOAL_MAP[key] for key in ("smelt_iron", "minecraft_trials_edition")) + (
            self.prep, self.revault,
        )
        self.completed = {"minecraft:story/smelt_iron", "minecraft:adventure/minecraft_trials_edition"}
        self.state = State()
        self.state.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "armor_points": 6,
                               "dimension": "overworld", "pos": [0.5, 64, 0.5]})
        self.state.set_inventory({"items": [
            {"name": "iron_pickaxe", "count": 1, "slot": 0},
            {"name": "iron_sword", "count": 1, "slot": 1},
        ]})
        self.memo = memo_for(self.state)
        self.memo.record_landmark("trial_chambers", (8, 40, 0))

    def assert_planner_availability(self, available):
        menu, suspended = collect_objective_candidates(self.state, ledger=self.ledger, completed_advs=self.completed)
        self.assertEqual({g.goal_id for g in menu}, {self.prep.id, self.revault.id} if available else set())
        if not available:
            self.assertEqual({g.goal_id for g in suspended}, {self.prep.id, self.revault.id})
        for goal in (self.prep, self.revault):
            with self.subTest(goal=goal.id):
                objective, errors = resolve_objective(
                    {"goal_id": goal.id}, self.state, ledger=self.ledger, completed_advs=self.completed,
                    record_env_miss=True,
                )
                self.assertEqual(objective is not None, available, errors)
                planner = RulePlanner(ledger=self.ledger, target_goal=goal.id)
                planner.completed_advancements.update(self.completed)
                skill, reason = planner.expand_objective_skill(self.state, record_env_miss=True)
                self.assertEqual(skill.name if skill else None, "sweep_outpost_captain" if available else None, reason)
                self.assertEqual(planner.blocked_targets(self.state, goal.id), {})
                if not available:
                    self.assertEqual(rank_actionable_goals(
                        self.state, self.ledger, target_goal=goal.id, completed_advs=self.completed,
                    ), [])

    def test_trial_chambers_alone_dont_schedule_bottle_prep_or_revaulting(self):
        self.assertFalse(goal_landmarks_satisfied(self.prep, self.memo, state=self.state))
        self.assertEqual(rank_actionable_goals(self.state, self.ledger, completed_advs=self.completed), [])
        self.assert_planner_availability(False)

    def test_outpost_must_be_local_and_out_of_route_cooldown(self):
        self.memo.record_landmark("pillager_outpost", (49, 64, 0))
        self.assert_planner_availability(False)
        near = (40, 64, 0)
        self.memo.record_landmark("pillager_outpost", near)
        self.assert_planner_availability(True)
        self.memo.mark_unreachable(near, category="landmark", error_code="route_blocked")
        self.assert_planner_availability(False)

    def test_recent_live_illager_can_replace_outpost_but_stale_sighting_cannot(self):
        now = 100.0
        with patch.object(self.memo, "_clock", side_effect=lambda: now):
            for kind in ("minecraft:pillager", "vindicator"):
                with self.subTest(kind=kind):
                    self.memo.record_objective_entities(self.state.world_scope(), [
                        {"id": 1, "name": kind, "type": "hostile", "health": 20, "pos": [32.5, 64, 0.5]},
                    ])
                    self.assert_planner_availability(True)
            now += 20
            self.assert_planner_availability(True)
            now += 0.1
            self.assert_planner_availability(False)

    def test_dead_distant_or_previous_world_scope_illager_is_not_a_source(self):
        pillager = {"id": 1, "name": "pillager", "type": "hostile", "health": 20, "pos": [20, 64, 0]}
        for evidence in ({**pillager, "health": 0}, {**pillager, "pos": [33.5, 64, 0.5]}):
            self.memo.record_objective_entities(self.state.world_scope(), [evidence])
            self.assert_planner_availability(False)
        self.memo.record_objective_entities(self.state.world_scope(), [pillager])
        self.state.set_status({**self.state.st, "dimension": "the_nether"})
        self.state.set_status({**self.state.st, "dimension": "overworld"})
        self.assert_planner_availability(False)

    def test_bottle_or_exile_advancement_bypasses_local_source_check(self):
        def reason(completed_advs):
            return local_opportunity_reason(
                self.prep, self.state, self.state.st, self.memo, completed_advs=completed_advs,
            )

        self.assertTrue(reason(self.completed))
        self.assertEqual(reason(self.completed | {"minecraft:adventure/voluntary_exile"}), "")
        self.state.set_inventory({"items": [{"name": "ominous_bottle", "count": 1, "slot": 0}]})
        self.assertEqual(reason(self.completed), "")


class NearbyLandmarkPriorityTests(unittest.TestCase):
    def _rank(self, goal_id, landmark, *, distance=30, y=64, dimension="overworld",
              gear=("iron_pickaxe", "shield"), status=None, completed=True, suspended=(), competing_ratio=1.25):
        goal = GOAL_MAP[goal_id]
        regular = GoalSpec("regular", "常规目标", "T2", goal.score, "craft_gear",
                           est_cost_s=goal.est_cost_s / competing_ratio)
        state = State()
        state.set_status({"ready": True, "alive": True, "health": 20, "is_day": True,
                          "dimension": "overworld", "pos": [0.5, 64.5, 0.5], **(status or {})})
        state.set_inventory({"items": [
            {"name": item, "count": 1, "slot": slot}
            for slot, item in enumerate((*gear, "oak_log", "shears", "water_bucket", "trial_key"))
        ]})
        if landmark:
            memo_for(state).record_landmark(landmark, (distance, y, 0), dimension=dimension)
            if goal_id == "tadpole_in_a_bucket":
                memo_for(state).record_landmark("tadpole", (distance, y, 0), dimension=dimension)
        # Use real requirements but a one-step competitor to expose the ordering, not a private multiplier.
        parents = tuple(GOAL_MAP[key] for key in goal.prereq_goals)
        advs = tuple(adv for parent in parents for adv in parent.done_advancements) if completed else ()
        steps = rank_actionable_goals(state, (regular, goal), completed_advs=advs, suspended_goals=suspended)
        return [step.root_goal.id for step in steps]

    def test_ready_biome_and_structure_objectives_overtake_higher_base_roi(self):
        for goal, landmark in (("wax_on", "bee_nest"), ("tadpole_in_a_bucket", "swamp"),
                               ("kill_axolotl_target", "lush_caves"), ("under_lock_and_key", "trial_chambers")):
            with self.subTest(goal=goal):
                status = {"armor_points": 6} if landmark == "trial_chambers" else None
                self.assertEqual(self._rank(goal, landmark, status=status), [goal, "regular"])

    def test_missing_safety_requirements_do_not_boost_even_a_close_landmark(self):
        goal = "wax_on"
        for inputs in (
            {"gear": ("stone_pickaxe", "shield")},
            {"gear": ("iron_pickaxe",)},
            {"status": {"health": 8}},
            {"status": {"is_day": False}},
            {"status": {"nearest_hostile": {"name": "zombie", "dist": 5}}},
        ):
            with self.subTest(inputs=inputs):
                self.assertEqual(self._rank(goal, "bee_nest", **({"distance": 30} | inputs)), ["regular", goal])
        self.assertEqual(self._rank(goal, None), ["regular"])
        self.assertEqual(self._rank(goal, "bee_nest", dimension="the_nether"), ["regular"])
        self.assertEqual(self._rank(goal, "bee_nest", distance=129), ["regular"])
        self.assertEqual(self._rank(goal, "bee_nest", y=-62), ["regular"])

    def test_priority_decreases_with_distance_and_requires_protection_at_trials(self):
        goal = "under_lock_and_key"
        armored = {"armor_points": 6}
        self.assertEqual(self._rank(goal, "trial_chambers", distance=5, competing_ratio=1.54, status=armored),
                         [goal, "regular"])
        self.assertEqual(self._rank(goal, "trial_chambers", distance=47, competing_ratio=1.54, status=armored),
                         ["regular", goal])
        self.assertEqual(self._rank(goal, "trial_chambers", distance=47, status=armored), [goal, "regular"])
        self.assertEqual(self._rank(goal, "trial_chambers", distance=128, status=armored), ["regular"])
        self.assertEqual(self._rank(goal, "trial_chambers", status={"armor_points": 2}), ["regular"])
        self.assertEqual(self._rank(goal, "trial_chambers", status={**armored, "health": 13}), ["regular", goal])

    def test_unmet_or_suspended_prerequisite_is_not_a_nearby_opportunity(self):
        goal = "kill_axolotl_target"
        self.assertEqual(self._rank(goal, "lush_caves", completed=False), ["regular", goal])
        self.assertEqual(self._rank(goal, "lush_caves", suspended=("kill_a_mob",)), ["regular", goal])
        self.assertEqual(self._rank(goal, "lush_caves", suspended=(goal,)), ["regular"])


class LandmarkTravelSafetyTests(unittest.TestCase):
    def _route(self, distance=16, kind="bee_nest", **status):
        world = GridWorld(blocks={(x, 63, 0): "stone" for x in range(distance + 1)})
        world.st.update(dimension="overworld", is_day=True, nearest_hostile=None)
        world.st.update(status)
        ex, state = world.session()
        memo_for(state).record_landmark(kind, (distance, 64, 0))
        return world, ex, state, landmark_nav.goto_known_landmark_or_biome(ex, state, kind)

    def test_unsafe_departures_suspend_short_and_segmented_travel(self):
        for distance in (16, 96):
            for hp, night, wake in ((6.0, False, "health_or_clear_area"),
                                    (9.0, True, "day")):
                with self.subTest(distance=distance, hp=hp, night=night):
                    _, ex, _, route = self._route(distance, health=hp, is_day=not night)
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(route, ex)
                    self.assertEqual(blocked.exception.missing_predicate, "safe_landmark_travel")
                    self.assertEqual(blocked.exception.wake_on, wake)
                    self.assertEqual(ex.acts, [])

    def test_heavy_damage_during_short_and_segmented_travel_still_replans(self):
        for distance in (16, 96):
            with self.subTest(distance=distance):
                world, ex, _, route = self._route(distance, health=16)
                next(route)
                world.st["health"] = 12
                with self.assertRaisesRegex(Replan, "遇险或受伤，交由避险") as caught:
                    drive(route, ex)
                self.assertIs(type(caught.exception), Replan)
                self.assertEqual(ex.acts, ["move_to"])

    def test_nearby_hostile_without_damage_suspends_before_next_leg(self):
        world, ex, _, route = self._route(96)
        next(route)
        world.st["nearest_hostile"] = {"name": "creeper", "dist": 6}
        with self.assertRaises(EnvBlocked) as blocked:
            drive(route, ex)
        self.assertEqual(blocked.exception.missing_predicate, "safe_landmark_travel")
        self.assertEqual(ex.acts, ["move_to"])

    def test_landing_sample_can_resume_travel_but_never_waits_past_budget(self):
        for lands in (True, False):
            with self.subTest(lands=lands):
                world, ex, _, route = self._route(on_ground=False)
                elapsed = 0.0

                def tick(delay):
                    nonlocal elapsed
                    elapsed += delay
                    world.st["on_ground"] = lands

                with (patch.object(landmark_nav, "monotonic", lambda: elapsed),
                      patch.object(landmark_nav, "sleep", tick)):
                    if lands:
                        drive(route, ex)
                    else:
                        with self.assertRaises(EnvBlocked):
                            drive(route, ex)
                self.assertLessEqual(elapsed, 0.4)
                self.assertEqual(ex.acts, ["move_to"] if lands else [])

    def test_nearby_shelter_retreat_is_not_suspended_for_low_health(self):
        _, ex, _, route = self._route(kind="micro_village_bunker", health=5, is_day=False)
        drive(route, ex)
        self.assertEqual(ex.acts, ["move_to"])

    def test_planner_holds_daytime_suspension_until_healthy_and_clear(self):
        world, ex, state, route = self._route(health=7, nearest_hostile={"name": "zombie", "dist": 6})
        planner = RulePlanner()
        skill = make("harvest_honey_wax", {"mode": "wax_on"})
        with self.assertRaises(EnvBlocked) as blocked:
            drive(route, ex)
        planner.record_environment_block(skill, blocked.exception, state)
        for health, distance in ((7, 6), (6, 12), (9, 6)):
            world.st.update(health=health, nearest_hostile={"name": "zombie", "dist": distance})
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            self.assertIs(planner.environment_block(skill.attempted_scope), blocked.exception)
        world.st["nearest_hostile"] = None
        state.set_status(world.status())
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.attempted_scope))
        drive(landmark_nav.goto_known_landmark_or_biome(ex, state, "bee_nest"), ex)
        self.assertEqual(ex.acts, ["move_to"])

    def test_planner_holds_night_suspension_until_shelter_window_ends(self):
        world, ex, state, route = self._route(health=9, time_of_day=12600)
        planner = RulePlanner()
        skill = make("transplant_creaking_heart")
        with self.assertRaises(EnvBlocked) as blocked:
            drive(route, ex)
        planner.record_environment_block(skill, blocked.exception, state)
        for tod, is_day in ((12600, True), (13000, False)):
            world.st.update(time_of_day=tod, is_day=is_day)
            state.set_status(world.status())
            planner.refresh_environment_blocks(state)
            self.assertIs(planner.environment_block(skill.attempted_scope), blocked.exception)
        world.st["time_of_day"] = 23501
        state.set_status(world.status())
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.environment_block(skill.attempted_scope))


class _TrialWorld(GridWorld):
    def find_blocks(self, *, types, radius, limit, **kwargs):
        return {"blocks": [
            {"name": name, "pos": list(cell)} for cell, name in self.blocks.items()
            if (types is None or name in types)
            and dist(self.st["pos"], [part + 0.5 for part in cell]) <= radius
        ][:limit]}


class ArchaeologyLandmarkCooldownTests(unittest.TestCase):
    def test_both_skills_share_failed_ruin_routes_across_chunks(self):
        cells = ((64, 50, 0), (66, 51, 0), (96, 50, 0))
        for first, second in ((make("brush_archaeology"), DecoratedPotSherds()),
                              (DecoratedPotSherds(), make("brush_archaeology"))):
            with self.subTest(first=first.name):
                world = _TrialWorld(
                    blocks={
                        **{cell: "suspicious_gravel" for cell in cells},
                        **{(x, y + 1, z): "water" for x, y, z in cells},
                        (0, 63, 0): "stone",
                        (17, 63, 0): "stone",
                    },
                    items={"brush": 1, "iron_pickaxe": 1},
                )
                world.st.update(dimension="overworld", is_day=True)
                ex, state = world.session()
                memo = memo_for(state)
                for kind, cell in zip(("archaeology", "warm_ocean_ruins", "warm_ocean_ruins"), cells):
                    memo.record_landmark(kind, cell)
                now = 1000.0
                campaign = CampaignPlanner(mode="campaign", strategy="rule", clock=lambda: now)
                planner = campaign.rules

                def attempt(skill):
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(skill, ex, state)
                    error = caught.exception
                    self.assertEqual(error.missing_predicate, "reachable_landmark:archaeology|warm_ocean_ruins")
                    self.assertEqual((error.wake_on, error.retry_after_s), ("cooldown", 120))
                    return error

                with (patch.object(memo, "_clock", side_effect=lambda: now),
                      patch.object(landmark_nav.nav, "_stand_waypoint",
                                   wraps=landmark_nav.nav._stand_waypoint) as waypoint):
                    error = attempt(first)
                    self.assertEqual(waypoint.call_count, 2)  # Two clusters, not three fingerprints.
                    with patch.object(campaign._strategy, "records_side_attempt", return_value=True):
                        campaign.record_environment_block(first, error, state)

                    now += 5
                    world.st["pos"] = [17.5, 64.0, 0.5]
                    state.set_status(world.status())
                    planner.refresh_environment_blocks(state)
                    self.assertIs(planner.environment_block(first.attempted_scope), error)
                    attempt(second)
                    self.assertEqual(waypoint.call_count, 2)
                    self.assertEqual(ex.acts, [])

                    now = 1299.0
                    for cell in cells:
                        self.assertTrue(memo.is_blocked(cell, category="landmark", error_code="route_blocked"))
                    now = 1300.0
                    for cell in cells:
                        self.assertFalse(memo.is_blocked(cell, category="landmark"))
                    planner.refresh_environment_blocks(state)
                    self.assertIsNone(planner.environment_block(first.attempted_scope))
                    attempt(make(first.name))
                    self.assertEqual(waypoint.call_count, 4)


class TrialLandmarkCooldownTests(unittest.TestCase):
    cell = (-12808, -3, 25705)

    def _session(self, *, pos=(-12810.5, 75.0, 25705.5), blocks=None):
        world = _TrialWorld(pos=pos, blocks=blocks, items={"iron_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("trial_chambers", self.cell)
        return world, ex, state, memo

    def _record_access(self, world, memo, cell):
        x, y, z = cell
        entry = (x, y + 1, z + 1)
        world.blocks[(x, y, z + 1)] = "stone"
        memo.record_landmark("trial_chambers", cell, meta={
            "access_route": (entry, (x, y, z + 2)),
            "access_complete": True,
        })
        return [x + 0.5, float(y + 1), z + 1.5]

    def _assert_parked(self, error, *, wake_on="chunk_moved"):
        self.assertEqual(error.missing_predicate, "reachable_landmark:trial_chambers")
        self.assertEqual(error.wake_on, wake_on)
        self.assertEqual(error.retry_after_s, 120 if wake_on == "cooldown" else 0)

    def test_buried_access_retries_back_off_for_the_same_anchor_only(self):
        world, ex, state, memo = self._session()
        other = (-12790, -3, 25705)
        for target in (self.cell, other):
            entry = self._record_access(world, memo, target)
            world.blocks[tuple(map(floor, entry))] = "water"
        now = 1000.0
        planner = RulePlanner(clock=lambda: now)

        def attempt(target=self.cell):
            with self.assertRaises(EnvBlocked) as caught:
                drive(landmark_nav.approach_buried_structure(
                    ex, state, state.st, "trial_chambers", target, excavate=True,
                ), ex)
            error = caught.exception
            self.assertEqual(error.missing_predicate, "buried_access:trial_chambers")
            self.assertEqual(error.wake_on, "cooldown")
            return error

        with patch("time.monotonic", side_effect=lambda: now):
            skill = DiscoverStructure(structure="trial_chambers")
            for delay in (90, 300, 600, 600):
                error = attempt()
                self.assertEqual(error.retry_after_s, delay)
                planner.record_environment_block(skill, error, state)
                now += delay - 1
                planner.refresh_environment_blocks(state)
                self.assertIs(planner.environment_block(skill.attempted_scope), error)
                self.assertEqual(attempt().retry_after_s, 1)  # Another caller cannot extend the wait.
                if delay == 90:
                    self.assertEqual(attempt(other).retry_after_s, 90)
                now += 1
                planner.refresh_environment_blocks(state)
                self.assertIsNone(planner.environment_block(skill.attempted_scope))
        self.assertEqual(ex.acts, [])

    def test_no_dry_waypoint_cools_the_anchor_and_skips_it_on_retry(self):
        _, ex, state, memo = self._session(pos=(-12857.5, 75.0, 25705.5))
        with patch.object(landmark_nav.nav, "_stand_waypoint", return_value=None) as waypoint:
            with self.assertRaises(landmark_nav.LandmarkRouteBlocked) as caught:
                drive(walk_to_landmark_anchor(ex, state, state.st, self.cell, label="trial_chambers"), ex)
            self._assert_parked(caught.exception)
            self.assertTrue(memo.is_blocked(self.cell, category="landmark", error_code="route_blocked"))
            with self.assertRaisesRegex(EnvBlocked, "冷却"):
                drive(landmark_nav.goto_known_landmark_or_biome(ex, state, "trial_chambers"), ex)
        waypoint.assert_called_once()
        self.assertEqual(ex.acts, [])

    def test_no_dry_waypoint_allows_alternate_anchor(self):
        first, alternate = (40, 64, 0), (0, 64, 48)
        ex, state = GridWorld(blocks={(0, 63, z): "stone" for z in range(49)}).session()
        memo = memo_for(state)
        for cell in (first, alternate):
            memo.record_landmark("trial_chambers", cell)
        with patch.object(landmark_nav.nav, "_stand_waypoint", side_effect=(None, (0.5, 64, 27.5))):
            route = landmark_nav.goto_known_landmark_or_biome(
                ex, state, "trial_chambers", try_alternate_anchors=True,
            )
            steps = drive(route, ex)
        self.assertEqual([step["pos"] for step in steps], [[0.5, 64, 27.5], [0.5, 64, 48.5]])
        self.assertTrue(memo.is_blocked(first, category="landmark"))
        self.assertFalse(memo.is_blocked(alternate, category="landmark"))

    def test_no_dry_waypoint_does_not_cool_after_travel_state_changes(self):
        for status, error, reason in (
            ({"health": 16}, Replan, "遇险或受伤"),
            ({"on_ground": False}, EnvBlocked, "安全出行条件不足"),
            ({"dimension": "the_nether"}, Replan, "世界已变化"),
        ):
            with self.subTest(status=status):
                world, ex, state, memo = self._session(pos=(-12857.5, 75.0, 25705.5))

                def lose_waypoint(*args, **kwargs):
                    world.st.update(status)
                    return None

                with patch.object(landmark_nav.nav, "_stand_waypoint", side_effect=lose_waypoint):
                    with self.assertRaisesRegex(error, reason) as caught:
                        drive(walk_to_landmark_anchor(ex, state, state.st, self.cell, label="trial_chambers"), ex)
                self.assertNotIsInstance(caught.exception, landmark_nav.LandmarkRouteBlocked)
                self.assertFalse(memo.is_blocked(self.cell, category="landmark"))
                self.assertEqual(ex.acts, [])

    def test_deep_final_stall_cools_the_landmark_anchor(self):
        world, ex, state, memo = self._session()
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
            with self.assertRaises(EnvBlocked) as caught:
                drive(walk_to_landmark_anchor(ex, state, state.st, self.cell, label="trial_chambers"), ex)
        self._assert_parked(caught.exception)
        self.assertTrue(memo.is_blocked(self.cell, category="landmark", error_code="route_blocked"))
        self.assertFalse(memo.is_blocked(self.cell, dimension="the_nether", category="landmark"))
        move.assert_called_once()

    def test_deep_route_failure_cools_the_label_in_the_origin_chunk_for_120_seconds(self):
        world = GridWorld(pos=(-1.5, 64, 0.5))
        world.st["dimension"] = "overworld"
        ex, state = world.session()
        memo = memo_for(state)
        # Test ordinary navigation with tags that do not use a dedicated buried route.
        label, other_label = "village", "pillager_outpost"
        memo.record_landmark(label, (1, 40, 0))
        now = 1000.0

        def approach(label):
            return drive(landmark_nav.goto_known_landmark_or_biome(ex, state, label, min_dist=0), ex)

        with (patch.object(memo, "_clock", side_effect=lambda: now),
              patch.object(world, "move_to", side_effect=ApiError("path_not_found")) as move):
            with self.assertRaisesRegex(EnvBlocked, "地下或地形阻隔"):
                approach(label)
            move.assert_called_once()

            # Another anchor for the same label cannot provoke a move from the same chunk.
            memo.record_landmark(label, (1, 12, 0))
            world.st["pos"] = [-2.5, 64, 0.5]
            now += 119.99
            with self.assertRaisesRegex(EnvBlocked, "冷却"):
                approach(label)
            move.assert_called_once()

            now = 1120.0
            with self.assertRaisesRegex(EnvBlocked, "地下或地形阻隔"):
                approach(label)
            self.assertEqual(move.call_count, 2)

            # Neither a different label nor a new origin chunk inherits the regional block.
            memo.record_landmark(other_label, (1, 15, 0))
            with self.assertRaisesRegex(EnvBlocked, "地下或地形阻隔"):
                approach(other_label)
            world.st["pos"] = [0.5, 64, 0.5]
            with self.assertRaisesRegex(EnvBlocked, "地下或地形阻隔"):
                approach(label)
            self.assertEqual(move.call_count, 4)

            # Returning to the same position after a dimension change makes a new scope.
            for dim in ("the_nether", "overworld"):
                world.st["dimension"] = dim
                state.set_status(world.status())
            memo.record_landmark(label, (1, -10, 0))
            with self.assertRaisesRegex(EnvBlocked, "地下或地形阻隔"):
                approach(label)
            self.assertEqual(move.call_count, 5)

    def test_deep_final_stall_after_a_surface_hop(self):
        blocks = {(x, 74, z): "stone" for x in range(-12858, -12807) for z in range(25704, 25707)}
        world, ex, state, memo = self._session(pos=(-12857.5, 75.0, 25705.5), blocks=blocks)
        advance = world.move_to

        def move(*args, **kwargs):
            if kwargs["pos"][1] < 75:
                raise ApiError("stalled", "stalled_early")
            return advance(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=move) as action:
            with self.assertRaises(EnvBlocked) as caught:
                drive(walk_to_landmark_anchor(ex, state, state.st, self.cell, label="trial_chambers"), ex)
        self._assert_parked(caught.exception)
        self.assertTrue(memo.is_blocked(self.cell, category="landmark"))
        self.assertEqual([call.kwargs["pos"][1] for call in action.call_args_list], [75.0, -3.0])

    def test_deep_final_timeout_after_a_surface_hop_cools_the_anchor(self):
        cell = (10, -37, 10)
        for error in (ReadTimeout("read timed out"), ApiError("read_timeout")):
            with self.subTest(error=error):
                world = GridWorld(pos=(-25.5, 101, 0.5))
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("deep_dark", cell)
                advance = world.move_to

                def move(*args, **kwargs):
                    if kwargs["pos"][1] == cell[1]:
                        raise error
                    return advance(*args, **kwargs)

                with (patch.object(landmark_nav.nav, "_stand_waypoint", return_value=(0.5, 101, 0.5)),
                      patch.object(world, "move_to", side_effect=move) as action):
                    with self.assertRaises(landmark_nav.LandmarkRouteBlocked) as caught:
                        drive(walk_to_landmark_anchor(ex, state, state.st, cell, label="deep_dark"), ex)
                    self.assertEqual(caught.exception.wake_on, "chunk_moved")
                    self.assertTrue(memo.is_blocked(cell, category="landmark", error_code="route_blocked"))
                    with self.assertRaisesRegex(EnvBlocked, "冷却"):
                        drive(landmark_nav.goto_known_landmark_or_biome(ex, state, "deep_dark"), ex)
                self.assertEqual([call.kwargs["pos"] for call in action.call_args_list],
                                 [[0.5, 101, 0.5], [10.5, -37, 10.5]])
                self.assertEqual(action.call_args.kwargs["timeout"], 12.0)

    def test_deep_final_timeout_does_not_cool_after_damage(self):
        world, ex, state, memo = self._session()

        def move(*args, **kwargs):
            world.st["health"] = 16
            raise ApiError("timeout")

        with patch.object(world, "move_to", side_effect=move):
            with self.assertRaisesRegex(Replan, "遇险或受伤") as caught:
                drive(walk_to_landmark_anchor(ex, state, state.st, self.cell, label="trial_chambers"), ex)
        self.assertNotIsInstance(caught.exception, EnvBlocked)
        self.assertFalse(memo.is_blocked(self.cell, category="landmark"))

    def test_unloaded_target_is_not_landmark_route_evidence(self):
        for height, error in (
            (8, ApiError("path_not_found", extra={"target_unloaded": True})),
            (75, ApiError("timeout", extra={"target_unloaded": True})),
        ):
            with self.subTest(height=height, error=error.code):
                world, ex, state, memo = self._session(pos=(-12810.5, height, 25705.5))
                with patch.object(world, "move_to", side_effect=error):
                    with self.assertRaises(Replan) as caught:
                        drive(walk_to_landmark_anchor(ex, state, state.st, self.cell, label="trial_chambers"), ex)
                self.assertNotIsInstance(caught.exception, EnvBlocked)
                self.assertFalse(memo.is_blocked(self.cell, category="landmark"))

    def test_discovery_and_pots_share_the_cooldown_in_both_directions(self):
        for first, second in (
            (DiscoverStructure(structure="trial_chambers"), DecoratedPotSherds()),
            (DecoratedPotSherds(), DiscoverStructure(structure="trial_chambers")),
        ):
            with self.subTest(first=first.name):
                # Both skills now use a recorded entrance rather than walking to a buried fingerprint.
                world, ex, state, memo = self._session(pos=(-12810.5, 35.0, 25705.5),
                                                       blocks={self.cell: "trial_spawner"})
                entry = self._record_access(world, memo, self.cell)
                with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(first, ex, state)
                    self._assert_parked(caught.exception,
                                        wake_on="cooldown" if isinstance(first, DecoratedPotSherds) else "chunk_moved")
                    self.assertTrue(memo.is_blocked(self.cell, category="landmark", error_code="route_blocked"))
                    self.assertEqual(move.call_args.kwargs["pos"], entry)
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(second, ex, state)
                    self._assert_parked(caught.exception,
                                        wake_on="cooldown" if isinstance(second, DecoratedPotSherds) else "chunk_moved")
                    move.assert_called_once()
                    self.assertEqual(ex.acts, ["move_to"])

    def test_each_skill_tries_an_alternate_uncooled_anchor_before_parking(self):
        other = (-12790, -3, 25705)
        for skill in (DecoratedPotSherds(), DiscoverStructure(structure="trial_chambers")):
            with self.subTest(skill=skill.name):
                world, ex, state, memo = self._session()
                memo.record_landmark("trial_chambers", (-12806, 74, 25705))
                memo.mark_unreachable((-12806, 74, 25705), category="landmark", error_code="route_blocked")
                entries = [self._record_access(world, memo, cell) for cell in (self.cell, other)]
                with patch.object(world, "move_to", side_effect=ApiError("path_not_found")) as move:
                    with self.assertRaises(EnvBlocked) as caught:
                        drive(skill, ex, state)
                self._assert_parked(caught.exception,
                                    wake_on="cooldown" if isinstance(skill, DecoratedPotSherds) else "chunk_moved")
                self.assertEqual([call.kwargs["pos"] for call in move.call_args_list], entries)
                self.assertTrue(memo.is_blocked(other, category="landmark", error_code="route_blocked"))
