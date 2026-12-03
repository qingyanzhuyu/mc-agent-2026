"""Offline goal expansion for early iron equipment and the fish-bucket route."""
import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP, is_goal_achieved, rank_actionable_goals, survival_readiness_multiplier
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for

_SMELTED = "minecraft:story/smelt_iron"
_IRON_TOOLS = "minecraft:story/iron_tools"
_SPARE_PICKS = {"iron_pickaxe": 1, "diamond_pickaxe": 1}
_ARMOR = GOAL_MAP["obtain_armor"]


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
            fixture.items[item] = 1
            return {"crafted": item, "gained": 1}

        world.queue("craft", craft_receipt)
        drive(skill, ex, state)
        world.assert_exhausted()
        return state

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

    def test_iron_boots_cannot_spend_the_first_pickaxe_budget(self):
        planner = self.planner("iron_tools", "obtain_armor", completed=(_IRON_TOOLS,)).for_objective(_ARMOR.id)
        _, state = self.world({"iron_ingot": 6, "stick": 2}).session()

        # A past advancement does not replace a lost pickaxe.
        ranked = rank_actionable_goals(
            state, planner.active_goals, completed_advs=planner.completed_advancements, target_goal=_ARMOR.id,
        )
        self.assertNotIn(_ARMOR.id, {step.root_goal.id for step in ranked})
        _, state = self.world({"iron_ingot": 7, "stick": 2}).session()
        skill = self.assert_next_skill(planner, state, "craft_iron_gear")
        self.assertEqual(skill.args["item"], "iron_boots")

    def test_first_pickaxe_then_boots_from_the_remaining_four_ingots(self):
        planner = self.planner("iron_tools", "obtain_armor")
        world = self.world({"iron_ingot": 7, "stick": 2})

        state = self.craft(planner, world, "iron_pickaxe", {"iron_ingot": 3, "stick": 2})
        self.assertEqual(state.count("iron_ingot"), 4)
        state = self.craft(planner, world, "iron_boots", {"iron_ingot": 4})
        self.assertTrue(is_goal_achieved(_ARMOR, state))
        self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_armor_completion_still_requires_an_iron_piece(self):
        for item, achieved in (("leather_boots", False), ("copper_helmet", False), ("iron_helmet", True)):
            with self.subTest(item=item):
                _, state = self.world({item: 1}).session()
                self.assertEqual(is_goal_achieved(_ARMOR, state), achieved)

    def test_funded_pickaxe_crafts_before_shield(self):
        planner = self.planner("iron_tools", "deflect_arrow")
        ingredients = {"iron_ingot": 1, "oak_planks": 6}
        world = self.world(
            {**ingredients, "iron_ingot": 7, "raw_iron": 3, "coal": 1, "stick": 2},
            nearest_hostile={"name": "skeleton", "dist": 5},
        )
        state = self.craft(planner, world, "iron_pickaxe", {"iron_ingot": 3, "stick": 2})
        self.assertEqual(state.count("iron_ingot"), 4)
        state = self.craft(planner, world, "shield", ingredients)
        self.assertEqual(state.count("iron_ingot"), 3)
        self.assert_next_skill(planner, state, "deflect_skeleton_arrow")

    def test_resmelts_for_missing_gear_with_a_furnace_after_iron_advancement(self):
        for goal, stock, count in (("deflect_arrow", 0, 1), ("tactical_fishing", 2, 3)):
            with self.subTest(goal=goal):
                planner = self.planner(goal)
                picks = _SPARE_PICKS if goal == "tactical_fishing" else {}
                _, state = self.world(
                    {**picks, "iron_ingot": stock, "raw_iron": 3, "oak_planks": 6, "furnace": 1},
                    fish_nearby=goal == "tactical_fishing",
                ).session()
                if goal == "deflect_arrow":
                    state.set_status({**state.snapshot(), "nearest_hostile": {"name": "skeleton", "dist": 5}})
                skill = self.assert_next_skill(planner, state, "smelt_iron")
                self.assertEqual(skill.args["count"], count)

    def test_three_ingots_craft_bucket_then_empty_bucket_enables_fishing(self):
        planner = self.planner("tactical_fishing", completed=(_IRON_TOOLS,))
        ingredients = {"iron_ingot": 3}
        world = self.world({**ingredients, **_SPARE_PICKS}, fish_nearby=True)
        state = self.craft(planner, world, "bucket", ingredients)
        self.assertEqual(state.count("iron_ingot"), 0)
        skill = self.assert_next_skill(planner, state, "catch_aquatic_mob")
        self.assertEqual(skill.args["target"], "fish")

    def test_bucket_waits_for_first_pick_even_with_surplus_ingots(self):
        planner = self.planner("iron_tools", "tactical_fishing")
        _, state = self.world({"iron_ingot": 3, "stick": 2}).session()
        ranked = rank_actionable_goals(
            state, planner.active_goals, completed_advs={_SMELTED}, target_goal="tactical_fishing",
        )
        self.assertEqual(ranked[0].step_goal.id, "iron_tools")
        skill = self.assert_next_skill(planner, state, "craft_iron_gear")
        self.assertEqual(skill.args["item"], "iron_pickaxe")

        planner = self.planner("tactical_fishing")
        _, surplus = self.world({"iron_ingot": 6}, fish_nearby=True).session()
        self.assertIsNone(planner.expand_objective_skill(surplus)[0])
        _, surplus = self.world({"iron_ingot": 3, "iron_pickaxe": 1}, fish_nearby=True).session()
        skill = self.assert_next_skill(planner, surplus, "craft_iron_gear")
        self.assertEqual(skill.args["item"], "bucket")

    def test_either_bucket_enables_fishing_after_the_funded_pickaxe(self):
        goal = GOAL_MAP["tactical_fishing"]
        for item in ("bucket", "water_bucket"):
            with self.subTest(item=item):
                planner = self.planner("iron_tools", goal.id)
                _, state = self.world({"iron_ingot": 3, "stick": 2, item: 1}, fish_nearby=True).session()
                craft = self.assert_next_skill(planner, state, "craft_iron_gear")
                self.assertEqual(craft.args["item"], "iron_pickaxe")
                for tools in ({}, {"iron_pickaxe": 1}):
                    _, state = self.world({item: 1, **tools}, fish_nearby=True).session()
                    self.assert_next_skill(planner, state, "catch_aquatic_mob")
                    self.assertAlmostEqual(survival_readiness_multiplier(goal, goal, state, ()), 2.5)
                    step, = rank_actionable_goals(state, (goal,))
                    self.assertEqual(step.path_cost, 50.0)
        _, state = self.world({"iron_ingot": 3, "stick": 2}).session()
        self.assertAlmostEqual(survival_readiness_multiplier(goal, goal, state, ()), 1.0)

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
