"""战役战略目标的石器/铁器阶段硬门控（verified: offline）。"""
from dataclasses import replace
import unittest

from mcagent.loop import GOAL_MAP, CampaignPlanner, reset_world_memo
from mcagent.loop.diamond_push import POST_IRON_CORE_GOALS
from mcagent.planner.objective import collect_objective_candidates, resolve_objective
from mcagent.runtime import State
from mcagent.skills import base as skill_base
from mcagent.skills.world_memo import memo_for


_LATE_GOALS = {"shiny_gear", "enchant_item", "enter_the_nether", "obtain_ancient_debris"}
_IRON_ERA_GOALS = {"smelt_iron", "iron_tools", "deflect_arrow", "lava_bucket", "tactical_fishing"}


class ObjectiveTierGateTests(unittest.TestCase):
    def setUp(self) -> None:
        skill_base._COOLDOWN.clear()
        reset_world_memo()
        self.state = State()
        self.state.set_status({"ready": True, "alive": True, "health": 20, "food": 20,
                               "is_day": True, "xp_level": 3, "on_ground": True,
                               "dimension": "overworld", "pos": [0, 64, 0],
                               "nearest_hostile": {"name": "zombie", "dist": 5}})
        self.set_items()
        # Isolate the phase gates from the independent local opportunity gates.
        memo_for(self.state).record_objective_entities(self.state.world_scope(), [
            {"id": 1, "name": "cod", "type": "other", "pos": [4, 64, 0]},
            {"id": 2, "name": "zombie", "type": "hostile", "pos": [5, 64, 0], "health": 20},
        ])
        memo_for(self.state).record_seen("lava_source", "lava", [4, 64, 0])

    def set_items(self, *names: str) -> None:
        self.state.set_inventory({"items": [
            {"name": name, "count": 1, "slot": slot} for slot, name in enumerate(names)
        ]})

    def candidates(self, **kwargs) -> set[str]:
        eligible, _ = collect_objective_candidates(self.state, **kwargs)
        return {goal.goal_id for goal in eligible}

    def test_before_stone_only_early_roots_are_eligible(self) -> None:
        goals = self.candidates()
        self.assertTrue({"prep_wood", "prep_wooden_pickaxe", "mine_stone", "upgrade_tools",
                         "prep_stone_sword", "prep_furnace", "plant_seed"} <= goals, goals)
        self.assertFalse((_LATE_GOALS | _IRON_ERA_GOALS | {"kill_a_mob", "tame_an_animal",
                                                          "prep_diamond_pickaxe"}) & goals, goals)

    def test_stone_opens_iron_and_quick_scores_but_not_cross_era_goals(self) -> None:
        for items, completed_advs in (
            (("stone_pickaxe", "lapis_lazuli", "iron_ingot"), ()),
            (("copper_pickaxe", "lapis_lazuli"), ()),
            ((), ("minecraft:story/upgrade_tools",)),
        ):
            with self.subTest(items=items, completed_advs=completed_advs):
                self.set_items("bucket", *items)
                goals = self.candidates(completed_advs=completed_advs)
                if "iron_ingot" in items:
                    self.assertEqual(goals, {"iron_tools", "lava_bucket"})
                else:
                    self.assertTrue(_IRON_ERA_GOALS <= goals, goals)
                self.assertFalse((_LATE_GOALS | {"mine_diamond", "prep_diamond_pickaxe",
                                                 "form_obsidian"}) & goals, goals)

    def test_live_iron_or_better_pick_unlocks_the_full_diamond_chain(self) -> None:
        for items, completed_advs in (
            (("iron_pickaxe",), ()),
            (("diamond_pickaxe",), ()),
            (("netherite_pickaxe",), ()),
        ):
            with self.subTest(items=items, completed_advs=completed_advs):
                self.set_items("lapis_lazuli")
                self.assertFalse(_LATE_GOALS & self.candidates())
                self.set_items("lapis_lazuli", *items)
                goals = self.candidates(completed_advs=completed_advs)
                if "iron_pickaxe" in items:
                    self.assertEqual(goals, {"obtain_armor"})
                    for gid in ("shiny_gear", "enter_the_nether"):
                        other_core = POST_IRON_CORE_GOALS - {gid}
                        self.assertIn(gid, self.candidates(exclude_goals=other_core))
                    goals = self.candidates(exclude_goals=POST_IRON_CORE_GOALS)
                    self.assertTrue(_LATE_GOALS - POST_IRON_CORE_GOALS <= goals, goals)
                else:
                    self.assertTrue(_LATE_GOALS <= goals, goals)

    def test_recorded_iron_tools_or_advanced_loot_do_not_replace_a_lost_pick(self):
        for items, completed in (
            ((), ("minecraft:story/iron_tools",)), (("diamond",), ()), (("obsidian",), ()),
        ):
            with self.subTest(items=items, completed=completed):
                self.set_items("lapis_lazuli", *items)
                goals = self.candidates(completed_advs=completed)
                self.assertFalse({"mine_diamond", "shiny_gear", "prep_diamond_pickaxe"} & goals, goals)
                if "obsidian" in items:
                    self.assertIn("enter_the_nether", goals)

    def test_gate_follows_dependencies_through_goals_outside_active_stages(self) -> None:
        self.set_items("stone_pickaxe", "stick")
        prep = GOAL_MAP["prep_wood"]
        hidden = replace(prep, id="hidden_prep", stage="draft", prereq_goals=("iron_tools",),
                         done_items=("stick>=1",))
        extension = replace(prep, id="extension", tier="T1", score=15, skill="scout_island",
                            skill_args=(), prereq_goals=("hidden_prep",), done_items=())
        ledger = (*GOAL_MAP.values(), hidden, extension)
        self.assertNotIn("extension", self.candidates(ledger=ledger))
        self.set_items("iron_pickaxe", "stick")
        self.assertIn("extension", self.candidates(ledger=ledger, exclude_goals=POST_IRON_CORE_GOALS))

    def test_focus_goals_can_select_late_targets_on_empty_inventory(self) -> None:
        focused = tuple(sorted(_LATE_GOALS))
        goals = self.candidates(focus_goals=focused)
        self.assertTrue(_LATE_GOALS <= goals, goals)
        obj, errors = resolve_objective({"goal_id": "obtain_ancient_debris"}, self.state,
                                        focus_goals=focused)
        self.assertIsNotNone(obj, errors)
        planner = CampaignPlanner(target_goal="obtain_ancient_debris")
        obj = planner.rule_objective(self.state)
        self.assertIsNotNone(obj)
        self.assertIn(obj.goal_id, _LATE_GOALS)

    def test_model_cannot_select_a_gated_goal_id_directly(self) -> None:
        for goal_id in (*sorted(_LATE_GOALS), "smelt_iron"):
            with self.subTest(goal_id=goal_id):
                obj, errors = resolve_objective({"goal_id": goal_id}, self.state)
                self.assertIsNone(obj)
                self.assertTrue(any("阶段" in error for error in errors), errors)

    def test_campaign_rule_selects_an_eligible_early_root(self) -> None:
        planner = CampaignPlanner()
        for items, blocked in (
            ((), _LATE_GOALS | _IRON_ERA_GOALS),
            (("stone_pickaxe",), _LATE_GOALS),
        ):
            with self.subTest(items=items):
                self.set_items(*items)
                obj = planner.rule_objective(self.state)
                self.assertIsNotNone(obj)
                self.assertNotIn(obj.goal_id, blocked)
                self.assertIn(obj.goal_id, self.candidates())


if __name__ == "__main__":
    unittest.main()
