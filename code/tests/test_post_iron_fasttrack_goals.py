"""Offline goal expansion for early iron equipment and the fish-bucket route."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from mcagent.loop.bed_dispatch import choose_spawn_bed_priority
from mcagent.loop.goals import (
    GOAL_MAP, effective_goal_cost, goal_opportunity_available, is_goal_achieved, rank_actionable_goals,
    survival_readiness_multiplier,
)
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.loop.post_diamond import choose_post_diamond_preparation
from mcagent.planner.objective import Objective, collect_objective_candidates
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.iron_gear import CraftIronGear
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

_SMELTED = "minecraft:story/smelt_iron"
_IRON_TOOLS = "minecraft:story/iron_tools"
_SPARE_PICKS = {"iron_pickaxe": 1, "diamond_pickaxe": 1}
_ARMOR = GOAL_MAP["obtain_armor"]
_DIAMOND_PREP = "prep_diamond_pickaxe"
_NATURAL_SUPPLIES = {
    "wax_on": {"honeycomb": 1, "copper_block": 1},
    "safely_harvest_honey": {"glass_bottle": 1, "campfire": 1},
    "tadpole_in_a_bucket": {"bucket": 1},
}
_NATURAL_COMPLETED = (_SMELTED, _IRON_TOOLS, "minecraft:story/mine_diamond", "minecraft:story/shiny_gear")


class PostIronFastTrackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def planner(self, *goal_ids, completed=()):
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", *goal_ids))
        planner = RulePlanner(ledger=ledger, min_verified="live")
        planner.completed_advancements.update((_SMELTED, *completed))
        return planner

    def world(self, items, *, fish_nearby=False, **status):
        class PickWorld(ScriptedWorld):
            def inventory(self, timeout=10):
                inv = super().inventory(timeout)
                for row in inv["items"]:
                    if row["name"] in _SPARE_PICKS:
                        row["durability"] = [250, 250]
                return inv

            def session(self):
                ex, state = super().session()
                if fish_nearby:
                    memo_for(state).record_station("crafting_table", (1, 64, 0))
                    memo_for(state).record_objective_entities(state.world_scope(), [
                        dict(id=1, name="cod", type="other", pos=[2, 64, 0], health=3),
                    ])
                return ex, state

        world = PickWorld(blocks={(1, 64, 0): "crafting_table"}, items=items)
        world.st.update({"dimension": "overworld", "is_day": True, **status})
        return world

    def assert_next_skill(self, planner, state, name):
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, name, reason)
        return skill

    def craft(self, planner, world, product, ingredients):
        ex, state = world.session()
        skill = self.assert_next_skill(planner, state, "craft_iron_gear")
        self.assertEqual(skill.args["item"], product)
        world.queue("find_blocks", {"blocks": [{"pos": [1, 64, 0], "name": "crafting_table"}]})

        def craft_receipt(fixture, *, item, count, **_):
            self.assertEqual((item, count), (product, 1))
            for name, consumed in ingredients.items():
                fixture.items[name] -= consumed
            fixture.items[item] = fixture.items.get(item, 0) + 1
            return {"crafted": item, "gained": 1}

        world.queue("craft", craft_receipt)
        drive(skill, ex, state)
        world.assert_exhausted()
        return state

    def test_only_a_short_preparation_cooldown_warrants_post_diamond_wait(self):
        rules = self.planner("lava_bucket", completed=_NATURAL_COMPLETED)
        _, state = self.world({
            "diamond_pickaxe": 1, "diamond": 5, "iron_ingot": 3, "crafting_table": 1,
        }).session()
        rules._post_diamond_survey_until = rules._clock() + 240
        key = CraftIronGear(item="bucket").cooldown_key(state)

        with patch("time.time", return_value=1000.0):
            _COOLDOWN[key] = 1020.0
            prep = choose_post_diamond_preparation(rules, state, 5)
            self.assertIsNone(prep.skill)
            self.assertEqual(prep.cooldown_remaining_s, 20.0)

            _COOLDOWN[key] = 1020.01
            self.assertIsNone(choose_post_diamond_preparation(rules, state, 5))

    def test_daytime_surface_fallback_has_recheck_even_without_short_work(self):
        rules = RulePlanner(registry={}, ledger=())
        rules.completed_advancements.update(_NATURAL_COMPLETED)
        _, state = self.world({"diamond_pickaxe": 1, "diamond": 5}, on_ground=False).session()

        decision = rules._choose_goal_or_fallback(state, None)

        self.assertIsNone(decision.skill)
        self.assertNotEqual(decision.idle_wake_on, "day")
        self.assertTrue(0 < decision.cooldown_remaining_s <= 15.0, decision)

    def test_without_a_pickaxe_armor_cannot_start_its_own_iron_trip(self):
        planner = self.planner("iron_tools", "obtain_armor")
        _, state = self.world({
            "stone_pickaxe": 1, "furnace": 1, "coal": 1, "oak_log": 3,
            "iron_ingot": 1, "leather": 7, "copper_ingot": 4,
        }).session()

        self.assert_next_skill(planner, state, "smelt_iron")
        ranked = rank_actionable_goals(state, planner.active_goals, completed_advs=planner.completed_advancements)
        self.assertEqual(ranked[0].root_goal.id, "iron_tools")
        self.assertFalse(is_goal_achieved(_ARMOR, state))
        skill, reason = planner.for_objective(_ARMOR.id).expand_objective_skill(state)
        self.assertIsNone(skill, reason)
        candidates, _ = collect_objective_candidates(
            state, ledger=planner.ledger, completed_advs=planner.completed_advancements,
        )
        self.assertIn("iron_tools", {row.goal_id for row in candidates})
        self.assertNotIn(_ARMOR.id, {row.goal_id for row in candidates})

    def test_first_boots_can_score_before_a_first_pick_if_both_recipes_are_not_funded(self):
        for ingots in (4, 5, 6):
            with self.subTest(ingots=ingots):
                planner = self.planner("iron_tools", "obtain_armor", "deflect_arrow")
                world = self.world({"iron_ingot": ingots, "stick": 2, "oak_planks": 6, "crafting_table": 1})
                state = self.craft(planner, world, "iron_boots", {"iron_ingot": 4})
                self.assertTrue(is_goal_achieved(_ARMOR, state))
                self.assertEqual(state.count("iron_ingot"), ingots - 4)
                self.assertEqual(state.count("iron_pickaxe"), 0)

        planner = self.planner("iron_tools", "obtain_armor")
        world = self.world({"iron_ingot": 7, "stick": 2, "crafting_table": 1})
        restored = self.craft(planner, world, "iron_pickaxe", {"iron_ingot": 3, "stick": 2})
        self.assertEqual(restored.count("iron_ingot"), 4)
        self.assertFalse(is_goal_achieved(_ARMOR, restored))

    def test_focused_armor_restores_a_lost_iron_pick_before_spending_that_stock(self):
        planner = self.planner("iron_tools", "obtain_armor", completed=(_IRON_TOOLS,)).for_objective(_ARMOR.id)
        for ingots in (6, 7, 8):
            with self.subTest(ingots=ingots):
                _, state = self.world({"iron_ingot": ingots, "stick": 2, "crafting_table": 1}).session()
                state.completed_advancements.add(_IRON_TOOLS)
                ranked = planner._rank(state)
                self.assertEqual(ranked[0].step_goal.id, "iron_tools")
                self.assertEqual(ranked[0].step_goal.score, 0)
                skill = self.assert_next_skill(planner, state, "craft_iron_gear")
                self.assertEqual(skill.args["item"], "iron_pickaxe")

        _, restored = self.world({"iron_ingot": 5, "iron_pickaxe": 1, "crafting_table": 1}).session()
        restored.completed_advancements.add(_IRON_TOOLS)
        self.assertEqual(self.assert_next_skill(planner, restored, "craft_iron_gear").args["item"], "iron_helmet")

    def test_first_pickaxe_then_helmet_without_waiting_for_bucket_kit(self):
        planner = self.planner("iron_tools", "obtain_armor")
        world = self.world({"iron_ingot": 8, "stick": 2, "oak_planks": 6})

        state = self.craft(planner, world, "iron_pickaxe", {"iron_ingot": 3, "stick": 2})
        self.assertEqual(state.count("iron_ingot"), 5)
        state = self.craft(planner, world, "iron_helmet", {"iron_ingot": 5})
        self.assertEqual(state.count("iron_ingot"), 0)
        self.assertTrue(is_goal_achieved(_ARMOR, state))
        self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_armor_completion_still_requires_an_iron_piece(self):
        for item, achieved in (("leather_boots", False), ("copper_helmet", False), ("iron_helmet", True)):
            with self.subTest(item=item):
                _, state = self.world({item: 1}).session()
                self.assertEqual(is_goal_achieved(_ARMOR, state), achieved)

    def test_funded_pickaxe_and_two_buckets_craft_before_shield(self):
        planner = self.planner("iron_tools", "deflect_arrow")
        ingredients = {"iron_ingot": 1, "oak_planks": 6}
        world = self.world(
            {**ingredients, "iron_ingot": 10, "raw_iron": 3, "coal": 1, "stick": 2},
            nearest_hostile={"name": "skeleton", "dist": 5},
        )
        state = self.craft(planner, world, "iron_pickaxe", {"iron_ingot": 3, "stick": 2})
        self.assertEqual(state.count("iron_ingot"), 7)
        for count in (1, 2):
            state = self.craft(planner, world, "bucket", {"iron_ingot": 3})
            self.assertEqual(state.count("bucket"), count)
        state = self.craft(planner, world, "shield", ingredients)
        self.assertEqual(state.count("iron_ingot"), 0)
        self.assert_next_skill(planner, state, "deflect_skeleton_arrow")

    def test_resmelts_for_missing_shield_after_iron_advancement(self):
        planner = self.planner("deflect_arrow")
        _, state = self.world(
            {"raw_iron": 3, "oak_planks": 6, "furnace": 1}, nearest_hostile={"name": "skeleton", "dist": 5},
        ).session()
        skill = self.assert_next_skill(planner, state, "smelt_iron")
        self.assertEqual(skill.args["count"], 1)

    def test_fishing_uses_surplus_without_dispatching_iron_or_bucket_prep(self):
        planner = self.planner("tactical_fishing", completed=(_IRON_TOOLS,))
        for ingots in (2, 3):
            with self.subTest(ingots=ingots):
                _, state = self.world(
                    {**_SPARE_PICKS, "iron_ingot": ingots, "raw_iron": 3, "furnace": 1}, fish_nearby=True,
                ).session()
                if ingots == 2:
                    self.assertIsNone(planner.expand_objective_skill(state)[0])
                else:
                    skill = self.assert_next_skill(planner, state, "catch_aquatic_mob")
                    self.assertEqual(skill.args["target"], "fish")

    def test_spawn_bed_yields_only_to_a_ready_selected_fishing_goal(self):
        gid = "tactical_fishing"
        rules = self.planner(gid, completed=(_IRON_TOOLS,)).for_objective(gid)
        rules.min_verified = "offline"  # Include the routine bed skill.
        items = {**_SPARE_PICKS, "bucket": 1, "white_bed": 1}
        _, state = self.world(items, fish_nearby=True).session()
        self.assertIsNone(choose_spawn_bed_priority(rules, state))

        memo_for(state).record_objective_entities(state.world_scope(), [
            dict(id=1, name="cod", type="other", pos=[21, 64, 0], health=3),
        ])
        self.assertEqual(choose_spawn_bed_priority(rules, state).skill.name, "bind_spawn_bed")

        _, state = self.world(items, fish_nearby=True).session()
        rules.completed_advancements.update(GOAL_MAP[gid].done_advancements)
        self.assertEqual(choose_spawn_bed_priority(rules, state).skill.name, "bind_spawn_bed")

    def test_campaign_executes_selected_fish_before_routine_bed_binding(self):
        gid = "tactical_fishing"
        planner = CampaignPlanner(ledger=(GOAL_MAP["smelt_iron"], GOAL_MAP[gid]))
        planner.rules.completed_advancements.update((_SMELTED, _IRON_TOOLS))
        planner.set_objective(Objective(gid, 120))
        _, state = self.world({
            **_SPARE_PICKS, "bucket": 1, "white_bed": 1, "cooked_beef": 6,
        }, fish_nearby=True).session()

        decision = planner.select(state, [])

        self.assertIsNotNone(decision.skill, decision.reason)
        self.assertEqual((decision.skill.name, decision.skill.args["target"]), ("catch_aquatic_mob", "fish"))

    def test_fishing_preserves_iron_for_first_pick_and_spare(self):
        planner = self.planner("iron_tools", "tactical_fishing")
        _, state = self.world({"iron_ingot": 3, "stick": 2}).session()
        ranked = rank_actionable_goals(
            state, planner.active_goals, completed_advs={_SMELTED}, target_goal="tactical_fishing",
        )
        self.assertEqual(ranked[0].step_goal.id, "iron_tools")
        skill = self.assert_next_skill(planner, state, "craft_iron_gear")
        self.assertEqual(skill.args["item"], "iron_pickaxe")

        planner = self.planner("tactical_fishing")
        for stock in ({"iron_ingot": 6}, {"iron_pickaxe": 1, "iron_ingot": 5}):
            _, surplus = self.world(stock, fish_nearby=True).session()
            self.assertIsNone(planner.expand_objective_skill(surplus)[0])
        _, surplus = self.world({"iron_ingot": 6, "iron_pickaxe": 1}, fish_nearby=True).session()
        self.assert_next_skill(planner, surplus, "catch_aquatic_mob")

    def test_either_bucket_enables_fishing_after_the_funded_pickaxe(self):
        goal = GOAL_MAP["tactical_fishing"]
        for item in ("bucket", "water_bucket"):
            with self.subTest(item=item):
                planner = self.planner("iron_tools", goal.id)
                _, state = self.world({"iron_ingot": 3, "stick": 2, item: 1}, fish_nearby=True).session()
                craft = self.assert_next_skill(planner, state, "craft_iron_gear")
                self.assertEqual(craft.args["item"], "iron_pickaxe")
                _, state = self.world({item: 1, "iron_pickaxe": 1}, fish_nearby=True).session()
                self.assert_next_skill(planner, state, "catch_aquatic_mob")
                self.assertAlmostEqual(survival_readiness_multiplier(goal, goal, state, ()), 2.5)
                step, = rank_actionable_goals(state, (goal,))
                self.assertEqual(step.path_cost, 50.0)
        _, state = self.world({"iron_ingot": 3, "stick": 2}).session()
        self.assertAlmostEqual(survival_readiness_multiplier(goal, goal, state, ()), 1.0)

    def test_funded_lodestone_bypasses_zero_hit_telemetry_and_dispatches(self):
        goal = GOAL_MAP["use_lodestone"]
        telemetry = {goal.id: {"episodes": 20, "hits": 0}}
        base = {"iron_pickaxe": 1, "diamond_pickaxe": 1, "iron_ingot": 6, "redstone": 1,
                "crafting_table": 1, "furnace": 1, "coal": 2}
        planner = self.planner(goal.id, completed=(_IRON_TOOLS,)).for_objective(goal.id)
        for cobble, ready in ((7, False), (11, True)):
            with self.subTest(cobble=cobble):
                _, state = self.world(base | {"cobblestone": cobble}).session()
                self.assertEqual(effective_goal_cost(goal, telemetry, state=state), 35.0 if ready else 960.0)
                if ready:
                    candidates, _ = collect_objective_candidates(
                        state, ledger=planner.ledger, focus_goals=goal.id, telemetry=telemetry,
                        completed_advs=(_SMELTED, _IRON_TOOLS), min_verified="live",
                    )
                    candidate, = candidates
                    self.assertEqual(candidate.goal_id, goal.id)
                    self.assertEqual(candidate.est_remaining_cost_s, 35.0)
                    step, = rank_actionable_goals(state, (goal,), telemetry=telemetry)
                    self.assertEqual(step.roi, round(15 / 35, 4))
                    self.assert_next_skill(planner, state, "attune_lodestone")
                else:
                    self.assertIsNone(planner.expand_objective_skill(state)[0])

    def test_near_ready_enchant_keeps_a_bounded_roi_under_zero_hit_telemetry(self):
        goal = GOAL_MAP["enchant_item"]
        telemetry = {goal.id: {"episodes": 20, "hits": 0}}
        base = {"diamond_pickaxe": 1, "diamond": 2, "lapis_lazuli": 1}
        for extra, expected in (
            ({"book": 1, "obsidian": 4}, 30.0),
            ({"book": 1}, 75.0),
            ({}, 95.0),
        ):
            with self.subTest(extra=extra):
                _, state = self.world(base | extra, xp_level=1).session()
                step, = rank_actionable_goals(state, (goal,), telemetry=telemetry)
                self.assertEqual(step.path_cost, expected)
                self.assertEqual(step.roi, round(goal.score / expected, 4))

    def test_enchant_uses_a_held_or_known_station_without_a_diamond_pick(self):
        goal = GOAL_MAP["enchant_item"]
        telemetry = {goal.id: {"episodes": 3, "hits": 0}}
        for held in (False, True):
            with self.subTest(held=held):
                _, state = self.world({"lapis_lazuli": 1, "enchanting_table": int(held)}, xp_level=1).session()
                if not held:
                    memo_for(state).record_station("enchanting_table", (2, 64, 0))
                self.assertEqual(effective_goal_cost(goal, telemetry, state=state), 75.0)

    def test_enchant_cost_discount_requires_live_supplies_and_xp(self):
        goal = GOAL_MAP["enchant_item"]
        telemetry = {goal.id: {"episodes": 3, "hits": 0}}
        base = {"lapis_lazuli": 1, "diamond_pickaxe": 1, "diamond": 2}
        for extra, xp, dirty in (
            ({}, 0, False),
            ({}, 1, True),
            ({"lapis_lazuli": 0}, 1, False),
            ({"diamond": 1}, 1, False),
            ({"diamond_pickaxe": 0}, 1, False),
        ):
            with self.subTest(extra=extra, xp=xp, dirty=dirty):
                _, state = self.world(base | extra, xp_level=xp).session()
                if dirty:
                    state.invalidate_inventory()
                self.assertEqual(effective_goal_cost(goal, telemetry, state=state), 640.0)

    def test_lodestone_starts_from_a_known_boxed_compass_not_random_chests(self):
        goal = GOAL_MAP["use_lodestone"]
        planner = self.planner(goal.id, completed=(_IRON_TOOLS,)).for_objective(goal.id)
        _, state = self.world({"iron_pickaxe": 1, "lodestone": 1}).session()
        memo = memo_for(state)
        chest = (2, 64, 0)
        memo.record_chest(chest, role="camp", items={"stick": 2})
        self.assertFalse(goal_opportunity_available(goal, state, memo=memo))
        memo.record_chest(chest, role="camp", items={"compass": 1})
        self.assertTrue(goal_opportunity_available(goal, state, memo=memo))
        skill = self.assert_next_skill(planner, state, "manage_camp_chest")
        self.assertEqual((skill.args["item"], skill.args["count"]), ("compass", 1))
        memo.invalidate_chest(chest, reason="missing_block")
        self.assertIsNone(planner.expand_objective_skill(state)[0])

    def test_lodestone_only_keeps_incomplete_ore_budget_in_a_safe_worksite(self):
        goal = GOAL_MAP["use_lodestone"]
        for iron, redstone, hostile, available in (
            (4, 1, None, False), (5, 0, None, False), (5, 1, None, True), (5, 1, {"dist": 3}, False),
        ):
            with self.subTest(iron=iron, redstone=redstone, hostile=hostile):
                _, state = self.world(
                    {"iron_pickaxe": 1, "iron_ingot": iron, "redstone": redstone}, nearest_hostile=hostile,
                ).session()
                self.assertEqual(goal_opportunity_available(goal, state), available)

    def test_betsy_ranks_above_comparable_work_with_target_materials_or_arrow(self):
        betsy = GOAL_MAP["ol_betsy"]
        other = replace(GOAL_MAP["plant_seed"], score=15, est_cost_s=110.0)
        items = {"iron_pickaxe": 1, "iron_sword": 1, "cooked_beef": 6,
                 "string": 1, "flint": 1, "feather": 1, "stick": 4}
        for supplies, first in (({}, other.id), ({"hay_block": 1, "redstone": 3}, other.id),
                                ({"hay_block": 1, "redstone": 4}, betsy.id), ({"arrow": 1}, betsy.id)):
            with self.subTest(supplies=supplies):
                _, state = self.world({**items, **supplies}).session()
                memo_for(state).record_objective_entities(state.world_scope(), [
                    {"id": 7, "name": "spider", "pos": [4.5, 64, 0.5]},
                ])
                ranked = rank_actionable_goals(state, (betsy, other), completed_advs=(_SMELTED, _IRON_TOOLS))
                self.assertEqual([step.root_goal.id for step in ranked],
                                 [first, other.id if first == betsy.id else betsy.id])

    def test_funded_target_ranks_above_comparable_work_but_does_not_bypass_weapon_gate(self):
        bullseye = GOAL_MAP["bullseye"]
        other = replace(GOAL_MAP["plant_seed"], score=15, est_cost_s=50.0)
        supplies = {"iron_pickaxe": 1, "iron_sword": 1, "cooked_beef": 6, "hay_block": 1, "redstone": 4}
        for weapon in ({}, {"crossbow": 1, "arrow": 1}):
            with self.subTest(weapon=weapon):
                _, state = self.world({**supplies, **weapon}).session()
                ranked = rank_actionable_goals(state, (bullseye, other), completed_advs=(_SMELTED, _IRON_TOOLS))
                self.assertEqual([step.root_goal.id for step in ranked],
                                 [bullseye.id, other.id] if weapon else [other.id])

    def natural_world(self, goal, *, supplies=None, nest=(20, 64, 0), tadpole_pos=(16.5, 64, 0.5),
                      tadpole_health=None, **status):
        _, state = self.world({
            "iron_pickaxe": 1, "diamond": 3, "stick": 2, "shield": 1, "cooked_beef": 6,
            **(_NATURAL_SUPPLIES[goal] if supplies is None else supplies),
        }, **status).session()
        memo = memo_for(state)
        if goal == "safely_harvest_honey" and nest is not None:
            memo.record_landmark("bee_nest", nest)
        if goal == "tadpole_in_a_bucket" and tadpole_pos is not None:
            memo.record_objective_entities(state.world_scope(), [
                dict(name="tadpole", id=1, pos=tadpole_pos, health=tadpole_health),
            ])
        return state, memo

    def natural_ledger(self, goal):
        return tuple(GOAL_MAP[gid] for gid in
                     ("prep_wood", "smelt_iron", "iron_tools", "mine_diamond", "shiny_gear", _DIAMOND_PREP, goal))

    def assert_natural_rank(self, goal, state, *, first=None, completed=_NATURAL_COMPLETED):
        ranked = rank_actionable_goals(state, self.natural_ledger(goal), completed_advs=completed)
        self.assertEqual(ranked[0].root_goal.id, first or goal)
        self.assertEqual(ranked[0].step_goal.id, first or goal)
        return ranked

    def test_ready_natural_opportunities_outrank_diamond_prep(self):
        for goal in _NATURAL_SUPPLIES:
            with self.subTest(goal=goal):
                state, memo = self.natural_world(goal)
                memo.record_station("crafting_table", (1, 64, 0))
                self.assert_natural_rank(goal, state)
                candidates, _ = collect_objective_candidates(
                    state, ledger=self.natural_ledger(goal), completed_advs=_NATURAL_COMPLETED, min_verified="live",
                )
                self.assertEqual(candidates[0].goal_id, goal)
                # C-1562: the earned pick milestone stays out of the strategic menu; its
                # tactical rebuild still wins the ranked list once the side goal is done.
                self.assertNotIn(_DIAMOND_PREP, {c.goal_id for c in candidates})
                ranked = self.assert_natural_rank(
                    goal, state, first=_DIAMOND_PREP, completed=(*_NATURAL_COMPLETED, f"minecraft:husbandry/{goal}"),
                )
                self.assertNotIn(goal, {step.root_goal.id for step in ranked})

    def test_natural_opportunities_require_safe_daylight_surface(self):
        for goal in _NATURAL_SUPPLIES:
            for status in (
                {"is_day": False}, {"is_day": True, "time_of_day": 12600},
                {"health": 11.9}, {"nearest_hostile": {"name": "zombie", "dist": 7}},
                {"in_water": True}, {"dimension": "the_nether"},
            ):
                with self.subTest(goal=goal, status=status):
                    state, _ = self.natural_world(goal, **status)
                    self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)
            with self.subTest(goal=goal, site="mine"):
                state, memo = self.natural_world(goal)
                memo.set_mine_shaft((-4, 68, 0), lowest_y=64, lowest_pos=(0, 64, 0))
                self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)
            with self.subTest(goal=goal, site="sealed"):
                state, _ = self.natural_world(goal)
                state.set_sealed_shelter({"pos": [0, 64, 0], "dim": "overworld"})
                self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)

    def test_natural_opportunities_do_not_preempt_for_missing_materials(self):
        for goal, supplies in (
            ("wax_on", {"honeycomb": 1, "raw_copper": 9}),
            ("wax_on", {"copper_block": 1, "shears": 1}),
            ("wax_on", {"honeycomb": 1, "copper_ingot": 9}),
            ("safely_harvest_honey", {"glass": 3, "campfire": 1}),
            ("safely_harvest_honey", {"glass_bottle": 1, "coal": 1, "oak_log": 3, "stick": 3}),
            ("safely_harvest_honey", {"glass_bottle": 1, "coal": 1, "oak_log": 4, "stick": 3}),
            ("tadpole_in_a_bucket", {"iron_ingot": 3}),
        ):
            with self.subTest(goal=goal, supplies=supplies):
                state, _ = self.natural_world(goal, supplies=supplies)
                self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)
        for goal, supplies in (
            ("wax_on", {"honeycomb": 1, "copper_ingot": 9, "oak_planks": 4}),
            ("safely_harvest_honey", {"glass_bottle": 1, "charcoal": 1, "oak_log": 3, "stick": 3, "crafting_table": 1}),
            ("safely_harvest_honey", {"glass_bottle": 1, "charcoal": 1, "oak_log": 3, "stick": 3, "oak_planks": 16}),
            ("tadpole_in_a_bucket", {"water_bucket": 1}),
        ):
            with self.subTest(goal=goal, supplies=supplies):
                state, _ = self.natural_world(goal, supplies=supplies)
                self.assert_natural_rank(goal, state)

    def test_honey_requires_nearby_nest_outside_both_cooldowns(self):
        goal = "safely_harvest_honey"
        for nest in (None, (49, 64, 0), (20, 77, 0)):
            with self.subTest(nest=nest):
                state, _ = self.natural_world(goal, nest=nest)
                self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)
        state, memo = self.natural_world(goal)
        with patch.object(memo, "_clock", return_value=100.0) as clock:
            nest = (20, 64, 0)
            memo.mark_unreachable(nest, category="landmark", cooldown_s=10)
            memo.record_blocked_region("nest_campfire:overworld", nest, ttl_s=20)
            self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)
            clock.return_value += 11
            self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)
            clock.return_value += 10
            self.assert_natural_rank(goal, state)

    def test_nearby_waxed_copper_bypasses_wax_on_but_not_site_cooldown(self):
        goal = "wax_off"
        state, memo = self.natural_world(goal, supplies={"wooden_axe": 1})
        copper = (40, 64, 0)
        memo.record_landmark("waxed_copper", copper)
        self.assert_natural_rank(goal, state)
        memo.mark_unreachable(copper, category="landmark")
        self.assertNotIn(goal, {step.root_goal.id for step in self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)})

    def test_tadpole_requires_recent_live_entity_not_a_swamp_or_old_sighting(self):
        goal = "tadpole_in_a_bucket"
        for pos, health in ((None, None), ((16.5, 64, 0.5), 0), ((20.5, 78, 0.5), 6)):
            with self.subTest(pos=pos, health=health):
                state, memo = self.natural_world(goal, tadpole_pos=pos, tadpole_health=health)
                memo.record_landmark("swamp", (6, 64, 0))
                self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)
        state, memo = self.natural_world(goal)
        with patch.object(memo, "_clock", return_value=100.0) as clock:
            memo.record_objective_entities(state.world_scope(), [
                dict(name="tadpole", id=2, pos=(16.5, 64, 0.5), health=6),
            ])
            self.assert_natural_rank(goal, state)
            clock.return_value += 30
            self.assert_natural_rank(goal, state, first=_DIAMOND_PREP)

    def test_affordable_shield_readiness_without_iron_pickaxe(self):
        goal = GOAL_MAP["deflect_arrow"]
        cases = ((1, 6, 12, 2.8), (0, 6, 20, 1.0), (1, 5, 20, 1.0), (1, 6, 11.9, 1.0))
        for ingots, planks, hp, expected in cases:
            with self.subTest(ingots=ingots, planks=planks, hp=hp):
                _, state = self.world({"iron_ingot": ingots, "oak_planks": planks}, health=hp).session()
                self.assertAlmostEqual(survival_readiness_multiplier(goal, goal, state, ()), expected)
        _, state = self.world({"iron_ingot": 1, "oak_planks": 6}, is_day=False).session()
        self.assertAlmostEqual(survival_readiness_multiplier(goal, goal, state, ()), 2.8)

    def test_owned_shield_boosts_at_night_or_with_observed_skeleton(self):
        goal = GOAL_MAP["deflect_arrow"]
        cases = ((True, "zombie", 20, 2.8), (True, "minecraft:skeleton", 20, 3.5),
                 (False, None, 12, 3.5), (False, None, 11.9, 0.15))
        for is_day, mob, hp, expected in cases:
            with self.subTest(is_day=is_day, mob=mob, hp=hp):
                hostile = {"name": mob, "dist": 8} if mob else None
                _, state = self.world({"shield": 1}, is_day=is_day, health=hp, nearest_hostile=hostile).session()
                self.assertAlmostEqual(survival_readiness_multiplier(goal, goal, state, ()), expected)
