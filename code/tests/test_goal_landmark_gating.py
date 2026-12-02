"""Regression coverage for discovery gates and nearby landmark objective ordering."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP, GoalSpec, goal_landmarks_satisfied, rank_actionable_goals
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import Executor, State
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
