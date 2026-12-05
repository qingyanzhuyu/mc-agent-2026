from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mcagent.loop import CampaignPlanner, GOAL_MAP, RulePlanner
from mcagent.loop.goals import is_goal_achieved, is_prereq_satisfied, rank_actionable_goals
from mcagent.runtime import State
from mcagent.skills.testing import GridWorld
from mcagent.skills.world_memo import memo_for

IRON = "minecraft:story/iron_tools"
ARMOR = "minecraft:story/obtain_armor"
DIAMONDS = "minecraft:story/mine_diamond"
TRIAL = "minecraft_trials_edition"


def setup_state(armor=0, **stock):
    state = State()
    state.set_status({"pos": [0.5, 64, 0.5], "dimension": "overworld", "ready": True,
                      "alive": True, "health": 20, "food": 20, "on_ground": True,
                      "is_day": True, "time_of_day": 5000, "armor_points": armor})
    set_stock(state, **stock)
    return state


def set_stock(state, **stock):
    state.set_inventory(GridWorld(items={"crafting_table": 1, "furnace": 1, "stick": 2,
                                         "cooked_beef": 8, **stock}).inventory())


class GearRebuildTests(unittest.TestCase):
    def test_history_does_not_fill_a_live_gear_prerequisite(self):
        state = setup_state(stone_pickaxe=1, iron_ingot=3)
        completed = {IRON, ARMOR, "prep_diamond_pickaxe", "minecraft:story/smelt_iron"}
        self.assertTrue(is_goal_achieved(GOAL_MAP["iron_tools"], state, completed))
        for gid in ("iron_tools", "prep_diamond_pickaxe"):
            self.assertFalse(is_prereq_satisfied(GOAL_MAP[gid], state, completed))
        planner = RulePlanner()
        planner.completed_advancements.update(completed)
        step = rank_actionable_goals(state, planner.active_goals, completed_advs=completed)[0]
        self.assertEqual(step.step_goal.id, "iron_tools")
        choice = planner.choose(state)
        self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_iron_gear", "iron_pickaxe"))

    def test_three_diamonds_are_used_for_pick_before_side_work(self):
        state = setup_state(armor=11, iron_pickaxe=1, diamond=3, wheat_seeds=1)
        planner = CampaignPlanner(strategy="rule")
        planner.rules.completed_advancements.update({IRON, ARMOR, DIAMONDS, "minecraft:story/shiny_gear"})
        choice = planner.select(state, [])
        self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_diamond_gear", "diamond_pickaxe"))

    def test_broken_pick_is_replaced_after_loading_a_checkpoint(self):
        planner = RulePlanner()
        before = setup_state(armor=11, diamond_pickaxe=1)
        planner.completed_advancements.add("minecraft:story/shiny_gear")
        planner.refresh_environment_blocks(before)
        state = setup_state(armor=11, iron_pickaxe=1, diamond_pickaxe=1)
        inv = state.inventory
        next(row for row in inv["items"] if row["name"] == "diamond_pickaxe")["durability"] = [0, 1561]
        state.set_inventory(inv)
        self.assertFalse(is_prereq_satisfied(GOAL_MAP["prep_diamond_pickaxe"], state))
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "memo.json"
            memo_for(before).save_checkpoint(checkpoint)
            self.assertTrue(memo_for(state).load_checkpoint(checkpoint))
        choice = planner.choose(state)
        self.assertEqual(getattr(choice.skill, "name", None), "mine_diamond", choice.reason)
        self.assertEqual(choice.skill.args["count"], 3)

    def test_focused_trial_still_stops_after_its_real_failure_budget(self):
        state = setup_state(stone_pickaxe=1, iron_ingot=3)
        planner = RulePlanner(target_goal=TRIAL)
        planner.completed_advancements.add(IRON)
        planner.ep_goal_fails[TRIAL] = GOAL_MAP[TRIAL].max_fails_per_ep
        self.assertTrue(planner.choose(state).stop_episode)

    def test_known_ingots_and_diamonds_are_withdrawn_before_prospecting(self):
        for target, item, qty, stock in (
            (TRIAL, "iron_ingot", 3, {"stone_pickaxe": 1, "furnace": 0}),
            ("form_obsidian", "diamond", 3, {"iron_pickaxe": 1}),
        ):
            with self.subTest(target=target):
                state = setup_state(**stock)
                memo_for(state).set_camp([0, 64, 0], chest=[2, 64, 0], stored_items={item: qty})
                planner = RulePlanner(target_goal=target)
                planner.completed_advancements.update({IRON, ARMOR})
                skill, reason = planner.expand_objective_skill(state)
                self.assertEqual(getattr(skill, "name", None), "manage_camp_chest", reason)
                self.assertEqual(skill.args, {"mode": "withdraw", "item": item, "count": qty})

    def test_focused_trial_rebuilds_pick_then_armor_and_resumes(self):
        state = setup_state(stone_pickaxe=1, iron_ingot=18)
        memo_for(state).record_landmark("trial_chambers", (10, 63, 0), meta={"visited": True})
        planner = CampaignPlanner(strategy="rule", target_goal=TRIAL)
        planner.rules.completed_advancements.update({IRON, ARMOR, "minecraft:story/smelt_iron"})
        choice = planner.select(state, [])
        self.assertFalse(choice.stop_episode)
        self.assertIn("先补铁级镐", choice.reason)
        self.assertEqual(choice.skill.args["item"], "iron_pickaxe")
        set_stock(state, iron_pickaxe=1, iron_ingot=15)
        choice = planner.select(state, [])
        self.assertFalse(choice.stop_episode)
        self.assertIn("先补护甲", choice.reason)
        self.assertEqual(choice.skill.args["item"], "iron_chestplate")
        state.set_status({**state.st, "armor_points": 6})
        choice = planner.select(state, [])
        self.assertEqual((choice.skill.name, choice.skill.args["structure"]), ("discover_structure", "trial_chambers"))

    def test_focused_obsidian_mines_three_diamonds_before_obsidian(self):
        state = setup_state(armor=11, iron_pickaxe=1, water_bucket=1)
        planner = RulePlanner(target_goal="form_obsidian")
        skill, reason = planner.expand_objective_skill(state)
        self.assertEqual(getattr(skill, "name", None), "mine_diamond", reason)
        self.assertEqual(skill.args["count"], 3)
        self.assertFalse(planner.targets_exhausted(state))
        set_stock(state, iron_pickaxe=1, diamond=3, water_bucket=1)
        skill, reason = planner.expand_objective_skill(state)
        self.assertEqual((skill.name, skill.args["item"]), ("craft_diamond_gear", "diamond_pickaxe"), reason)
        set_stock(state, diamond_pickaxe=1, water_bucket=1)
        skill, reason = planner.expand_objective_skill(state)
        self.assertEqual(getattr(skill, "name", None), "mine_obsidian", reason)

    def test_focused_parrot_prepares_spyglass_before_looking_for_parrots(self):
        state = setup_state(stone_pickaxe=1, copper_ingot=2, amethyst_shard=1)
        planner = RulePlanner(target_goal="spyglass_at_parrot")
        skill, reason = planner.expand_objective_skill(state)
        self.assertEqual(getattr(skill, "name", None), "spyglass_observe", reason)
        self.assertEqual(skill.args["target"], "prepare")
        self.assertIn("先补望远镜", reason)


if __name__ == "__main__":
    unittest.main()
