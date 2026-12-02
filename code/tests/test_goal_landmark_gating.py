"""Regression coverage for discovery gates and nearby landmark objective ordering."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP, GoalSpec, goal_landmarks_satisfied, rank_actionable_goals
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import make
from mcagent.skills import landmark_nav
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

    def test_brush_armadillo_stays_out_of_planners_with_only_a_visited_badlands_record(self):
        goal = GOAL_MAP["brush_armadillo"]
        self.state.set_inventory({"items": [
            {"name": "stone_pickaxe", "count": 1, "slot": 0},
            {"name": "brush", "count": 1, "slot": 1},
        ]})
        self.memo.record_biome("badlands")
        self.memo.record_biome("forest", pos=[0, 64, 0], observed_at=1)
        self.memo.record_biome("forest", pos=[16, 64, 0], observed_at=2)

        self.assertFalse(goal_landmarks_satisfied(goal, self.memo))
        self.assertEqual(rank_actionable_goals(self.state, (goal,)), [])
        self.assertEqual(collect_objective_candidates(self.state, ledger=(goal,)), ([], []))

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
        self.assertIn(remove.id, {g.goal_id for g in menu})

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


class NearbyLandmarkPriorityTests(unittest.TestCase):
    def _rank(self, goal_id, landmark, *, distance=80, y=64, dimension="overworld",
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
        # Use real requirements but a one-step competitor to expose the ordering, not a private multiplier.
        parents = tuple(GOAL_MAP[key] for key in goal.prereq_goals)
        advs = tuple(adv for parent in parents for adv in parent.done_advancements) if completed else ()
        steps = rank_actionable_goals(state, (regular, goal), completed_advs=advs, suspended_goals=suspended)
        return [step.root_goal.id for step in steps]

    def test_ready_biome_and_structure_objectives_overtake_higher_base_roi(self):
        for goal, landmark in (("wax_on", "bee_nest"), ("tadpole_in_a_bucket", "swamp"),
                               ("kill_axolotl_target", "lush_caves"), ("under_lock_and_key", "trial_chambers")):
            with self.subTest(goal=goal):
                self.assertEqual(self._rank(goal, landmark), [goal, "regular"])

    def test_missing_safety_requirements_do_not_boost_even_a_close_landmark(self):
        goal = "wax_on"
        for inputs in (
            {"gear": ("stone_pickaxe", "shield")},
            {"gear": ("iron_pickaxe",)},
            {"status": {"health": 8}},
            {"status": {"is_day": False}},
            {"status": {"nearest_hostile": {"name": "zombie", "dist": 5}}},
            {"dimension": "the_nether"},
            {"distance": 129},
            {"distance": 30, "y": -62},  # Horizontal proximity alone does not qualify.
        ):
            with self.subTest(inputs=inputs):
                self.assertEqual(self._rank(goal, "bee_nest", **({"distance": 30} | inputs)), ["regular", goal])
        self.assertEqual(self._rank(goal, None), ["regular"])

    def test_priority_decreases_with_distance_and_requires_protection_at_trials(self):
        goal = "under_lock_and_key"
        self.assertEqual(self._rank(goal, "trial_chambers", distance=5, competing_ratio=1.5), [goal, "regular"])
        self.assertEqual(self._rank(goal, "trial_chambers", distance=128, competing_ratio=1.5), ["regular", goal])
        self.assertEqual(self._rank(goal, "trial_chambers", distance=128), [goal, "regular"])
        self.assertEqual(self._rank(goal, "trial_chambers", gear=("iron_pickaxe", "stone_sword")), ["regular", goal])
        self.assertEqual(self._rank(goal, "trial_chambers", status={"health": 13}), ["regular", goal])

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
            for hp, night, wake in ((7.0, False, "health_or_clear_area"),
                                    (8.0, False, "health_or_clear_area"), (11.0, True, "day")):
                with self.subTest(distance=distance, hp=hp, night=night):
                    _, ex, _, route = self._route(distance, health=hp, is_day=not night)
                    with self.assertRaises(EnvBlocked) as blocked:
                        drive(route, ex)
                    self.assertEqual(blocked.exception.missing_predicate, "safe_landmark_travel")
                    self.assertEqual(blocked.exception.wake_on, wake)
                    self.assertEqual(ex.acts, [])

    def test_damage_during_short_and_segmented_travel_still_replans(self):
        for distance in (16, 96):
            with self.subTest(distance=distance):
                world, ex, _, route = self._route(distance, health=16)
                next(route)
                world.st["health"] = 14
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
        for health, distance in ((7, 6), (7, 12), (8, 12), (9, 6)):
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
        world, ex, state, route = self._route(health=11, time_of_day=12600)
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
