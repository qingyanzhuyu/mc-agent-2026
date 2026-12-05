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
_IRON_ERA_GOALS = {"smelt_iron", "iron_tools", "deflect_arrow", "lava_bucket"}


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
            {"id": 3, "name": "skeleton", "type": "hostile", "pos": [0, 64, 12], "health": 20},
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

    def test_side_tiers_wait_for_iron_even_with_materials_and_local_targets(self) -> None:
        side_goals = {
            "ride_a_boat_with_a_goat", "avoid_vibration", "follow_ender_eye", "throw_trident",
            "obtain_sniffer_egg", "brush_armadillo", "tactical_fishing", "prep_ominous_bottle",
        }
        self.state.set_status({**self.state.st, "nearest_hostile": None})
        memo = memo_for(self.state)
        # C-1561：深暗支线还要求具体的幽匿目标坐标，不只群系锚点。
        memo.record_landmark("sculk_sensor", [6, 37, 0])
        for kind, pos in (("deep_dark", [6, 37, 0]), ("jagged_peaks", [6, 64, 0]),
                          ("stronghold", [7, 36, 0]), ("warm_ocean_ruins", [8, 60, 0]),
                          ("pillager_outpost", [12, 64, 0])):
            memo.record_landmark(kind, pos)
        # C-1530: 深暗支线还要有已知矿井接入才进候选；这里补一条矿道记录。
        memo.record_landmark("mineshaft", (0, 40, 0))
        memo.record_objective_entities(self.state.world_scope(), [
            {"id": 3, "name": "armadillo", "pos": [3, 64, 0]},
            {"id": 4, "name": "goat", "pos": [4, 64, 0]},
            {"id": 5, "name": "cod", "pos": [4, 64, 0]},
        ])
        items = ("oak_boat", "brush", "trident", "bucket", "stone_sword")
        # Leave independent post-iron core prioritization out of this phase-gate check.
        self.set_items("iron_pickaxe", *items)
        goals = self.candidates(exclude_goals=POST_IRON_CORE_GOALS)
        self.assertTrue(side_goals <= goals, side_goals - goals)

        self.set_items("stone_pickaxe", *items)
        goals = self.candidates()
        self.assertFalse(side_goals & goals, side_goals & goals)
        self.assertTrue({"smelt_iron", "iron_tools"} <= goals, goals)
        for goal_id in side_goals:
            with self.subTest(goal_id=goal_id):
                obj, errors = resolve_objective({"goal_id": goal_id}, self.state)
                self.assertIsNone(obj)
                self.assertTrue(any("铁器阶段" in error for error in errors), errors)

    def test_sign_exception_requires_held_ink_and_a_nearby_sign(self) -> None:
        self.set_items("stone_pickaxe", "glow_ink_sac")
        self.assertNotIn("make_sign_glow", self.candidates())
        memo_for(self.state).record_seen("sign", "oak_sign", [2, 64, 0])
        self.assertIn("make_sign_glow", self.candidates())
        self.state.invalidate_inventory()
        self.assertNotIn("make_sign_glow", self.candidates())
        self.set_items("stone_pickaxe")
        self.assertNotIn("make_sign_glow", self.candidates())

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
                self.assertEqual(goals, {"shiny_gear"})
                for gid in ("shiny_gear", "enter_the_nether"):
                    other_core = POST_IRON_CORE_GOALS - {gid}
                    self.assertIn(gid, self.candidates(exclude_goals=other_core))
                goals = self.candidates(exclude_goals=POST_IRON_CORE_GOALS)
                self.assertTrue(_LATE_GOALS - POST_IRON_CORE_GOALS <= goals, goals)

    def test_lost_pick_blocks_first_diamond_but_not_recovery_after_first_diamond(self):
        for items, completed in (
            ((), ("minecraft:story/iron_tools",)), (("diamond",), ()),
            (("obsidian",), ()), (("obsidian",) * 10 + ("flint_and_steel",), ()),
        ):
            with self.subTest(items=items, completed=completed):
                self.set_items("lapis_lazuli", *items)
                goals = self.candidates(completed_advs=completed)
                self.assertNotIn("mine_diamond", goals)
                recovery_goals = {"shiny_gear", "prep_diamond_pickaxe"}
                self.assertEqual(recovery_goals & goals, recovery_goals if "diamond" in items else set(), goals)
                if "obsidian" in items:
                    self.assertEqual("enter_the_nether" in goals, items.count("obsidian") == 10)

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

    def test_focus_bypasses_tech_tiers_but_still_requires_lapis_for_enchanting(self) -> None:
        focused = tuple(sorted(_LATE_GOALS))
        goals = self.candidates(focus_goals=focused)
        self.assertTrue((_LATE_GOALS - {"enchant_item"}) <= goals, goals)
        self.assertNotIn("enchant_item", goals)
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
