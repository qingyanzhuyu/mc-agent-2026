import unittest
from unittest.mock import patch

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.objective_opportunities import LAVA_OPPORTUNITY_GOALS, first_diamond_precedes_lava
from mcagent.loop.policy import RulePlanner
from mcagent.planner.objective import collect_objective_candidates
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.world_memo import memo_for
from tests.test_diamond_push import IRON_TOOLS, SMELTED, see_lava, state_with

MINED = "minecraft:story/mine_diamond"
SHINY = "minecraft:story/shiny_gear"
LEDGER = tuple(GOAL_MAP[gid] for gid in (
    "smelt_iron", "iron_tools", "mine_diamond", "shiny_gear", "prep_diamond_pickaxe",
    "lava_bucket", "form_obsidian", "enter_the_nether",
))


class DiamondBeforeNetherTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def _plans(self, state, completed):
        rules = RulePlanner(ledger=LEDGER)
        rules.completed_advancements.update(completed)
        candidates, _ = collect_objective_candidates(state, ledger=LEDGER, completed_advs=completed)
        return rules._rank(state), candidates

    def test_empty_bucket_cast_cannot_overtake_any_of_the_three_diamond_steps(self):
        for diamonds, shiny, expected in ((1, False, "shiny_gear"), (4, False, "shiny_gear"),
                                          (3, True, "prep_diamond_pickaxe")):
            with self.subTest(diamonds=diamonds, shiny=shiny):
                state = state_with(("iron_pickaxe", 230), diamond=diamonds, bucket=1,
                                   flint_and_steel=1, cobblestone=64, shield=1, iron_helmet=1,
                                   crafting_table=1, stick=2)
                see_lava(state)
                completed = {SMELTED, IRON_TOOLS, MINED} | ({SHINY} if shiny else set())
                ranked, candidates = self._plans(state, completed)
                self.assertEqual(ranked[0].step_goal.id, expected)
                self.assertEqual(candidates[0].goal_id, expected)
                self.assertTrue(LAVA_OPPORTUNITY_GOALS.isdisjoint(s.step_goal.id for s in ranked))
                self.assertTrue(LAVA_OPPORTUNITY_GOALS.isdisjoint(c.goal_id for c in candidates))
                rules = RulePlanner(ledger=LEDGER, target_goal="enter_the_nether")
                rules.completed_advancements.update(completed)
                skill, reason = rules.expand_objective_skill(state)
                self.assertIsNotNone(skill, reason)
                if diamonds == 1:
                    self.assertEqual((skill.name, skill.args["count"]), ("mine_diamond", 4))
                else:
                    item = "diamond_pickaxe" if shiny else "diamond_boots"
                    self.assertEqual((skill.name, skill.args["item"]), ("craft_diamond_gear", item))

    def test_held_pick_alone_does_not_unlock_cast_even_after_looting_obsidian(self):
        state = state_with(("diamond_pickaxe", 230), diamond=4, obsidian=1, water_bucket=1, lava_bucket=1,
                           flint_and_steel=1, crafting_table=1, cobblestone=64, shield=1, iron_helmet=1)
        completed = {SMELTED, IRON_TOOLS, MINED, "minecraft:story/form_obsidian"}
        rules = RulePlanner(ledger=LEDGER, target_goal="enter_the_nether")
        rules.completed_advancements.update(completed)
        skill, reason = rules.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual((skill.name, skill.args["item"]), ("craft_diamond_gear", "diamond_boots"))

    def test_carried_armor_does_not_replace_shiny_gear_advancement_for_cast(self):
        state = state_with(("diamond_pickaxe", 230), diamond_boots=1, obsidian=1, water_bucket=1,
                           lava_bucket=1, flint_and_steel=1, cobblestone=64, shield=1, iron_helmet=1)
        rules = RulePlanner(ledger=LEDGER, target_goal="enter_the_nether")
        rules.completed_advancements.update({SMELTED, IRON_TOOLS, MINED, "minecraft:story/form_obsidian"})
        skill, _ = rules.expand_objective_skill(state)
        self.assertIsNone(skill)
        rules.completed_advancements.add(SHINY)
        skill, reason = rules.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "build_and_enter_portal")

    def test_both_milestones_restore_cast_and_accept_either_advancement_source(self):
        for state_only in (False, True):
            with self.subTest(state_only=state_only):
                state = state_with(("diamond_pickaxe", 230), water_bucket=1, lava_bucket=1, flint_and_steel=1,
                                   cobblestone=64, shield=1, iron_helmet=1)
                completed = {SMELTED, IRON_TOOLS, MINED, "minecraft:story/form_obsidian"}
                (state.completed_advancements if state_only else completed).add(SHINY)
                self.assertFalse(first_diamond_precedes_lava(state, memo_for(state), completed))
                ranked, candidates = self._plans(state, completed)
                self.assertEqual(ranked[0].step_goal.id, "enter_the_nether")
                self.assertEqual(candidates[0].goal_id, "enter_the_nether")

    def test_first_three_diamonds_do_not_trigger_pick_rebuild_before_armor(self):
        state = state_with(("iron_pickaxe", 230), diamond=3, bucket=1, flint_and_steel=1,
                           crafting_table=1, stick=2, shield=1, armor={"chest": "iron_chestplate"})
        ranked, candidates = self._plans(state, {SMELTED, IRON_TOOLS, MINED})
        self.assertEqual(ranked[0].step_goal.id, "shiny_gear")
        self.assertEqual(candidates[0].goal_id, "shiny_gear")

    def test_no_cast_route_after_milestones_uses_diamond_pick_for_obsidian(self):
        state = state_with(("diamond_pickaxe", 230), water_bucket=1, flint_and_steel=1,
                           cobblestone=64, shield=1, iron_helmet=1)
        rules = RulePlanner(ledger=LEDGER, target_goal="enter_the_nether")
        rules.completed_advancements.update({SMELTED, IRON_TOOLS, MINED, SHINY})
        skill, reason = rules.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "mine_obsidian")
        self.assertFalse(skill.args["fill_bucket"])
