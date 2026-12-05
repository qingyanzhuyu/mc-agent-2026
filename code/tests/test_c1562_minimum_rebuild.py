"""C-1562: an old account rebuilds the minimum kit, not a fresh diamond pick and armor set."""
import unittest

from mcagent.loop import CampaignPlanner
from mcagent.loop.gear_rebuild import (
    campaign_rebuild_goal, diamond_pick_rebuild_needed, earned_pick_target_redundant,
)
from mcagent.loop.goals import REINFORCE_IRON_ARMOR
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import State
from mcagent.skills.testing import GridWorld
from mcagent.skills.world_memo import memo_for

IRON = "minecraft:story/iron_tools"
DIAMONDS = "minecraft:story/mine_diamond"
SHINY = "minecraft:story/shiny_gear"
ARMOR = "minecraft:story/obtain_armor"
SMELT = "minecraft:story/smelt_iron"
EARNED = {IRON, DIAMONDS, SHINY, ARMOR, SMELT}


def setup_state(armor=11, **stock):
    state = State()
    state.set_status({"pos": [0.5, 64, 0.5], "dimension": "overworld", "ready": True,
                      "alive": True, "health": 20, "food": 20, "on_ground": True,
                      "is_day": True, "time_of_day": 5000, "armor_points": armor})
    state.set_inventory(GridWorld(items={"crafting_table": 1, "furnace": 1, "stick": 2,
                                         "cooked_beef": 8, **stock}).inventory())
    return state


def objective_ids(state, completed=EARNED):
    candidates, _ = collect_objective_candidates(state, completed_advs=set(completed))
    return [candidate.goal_id for candidate in candidates]


class MinimumRebuildTests(unittest.TestCase):
    def test_earned_pick_milestones_leave_the_target_menu(self):
        state = setup_state(iron_pickaxe=1, diamond=3)
        memo_for(state).record_active_portal((4, 64, 1), dimension="overworld")
        self.assertTrue(earned_pick_target_redundant("iron_tools", state, EARNED))
        self.assertTrue(earned_pick_target_redundant("prep_diamond_pickaxe", state, EARNED))
        ids = objective_ids(state)
        self.assertNotIn("iron_tools", ids)
        self.assertNotIn("prep_diamond_pickaxe", ids)

    def test_earned_milestone_without_a_pick_is_still_a_restore_target(self):
        state = setup_state(stone_pickaxe=1)
        self.assertFalse(earned_pick_target_redundant("iron_tools", state, EARNED))
        self.assertFalse(earned_pick_target_redundant("prep_diamond_pickaxe", state, EARNED))
        self.assertEqual(campaign_rebuild_goal(state, memo_for(state), EARNED, True), "iron_tools")

    def test_portal_frame_on_hand_drops_the_diamond_pick_rebuild(self):
        state = setup_state(iron_pickaxe=1, obsidian=10, flint_and_steel=1)
        memo = memo_for(state)
        memo.record_diamond_pick()
        self.assertFalse(diamond_pick_rebuild_needed(state, EARNED, memo))
        self.assertIsNone(campaign_rebuild_goal(state, memo, EARNED, True))

        planner = CampaignPlanner(strategy="rule")
        planner.rules.completed_advancements.update(EARNED)
        choice = planner.select(state, [])
        self.assertNotIn("先补钻石镐", choice.reason)
        self.assertEqual(choice.objective.goal_id, "enter_the_nether")
        self.assertIn("enter_the_nether", objective_ids(state))

    def test_missing_obsidian_keeps_the_diamond_pick_for_that_step(self):
        state = setup_state(iron_pickaxe=1)
        memo = memo_for(state)
        memo.record_diamond_pick()
        self.assertTrue(diamond_pick_rebuild_needed(state, EARNED, memo))
        self.assertEqual(campaign_rebuild_goal(state, memo, EARNED, True), "prep_diamond_pickaxe")

    def test_lost_armor_is_not_rebuilt_by_mining_iron(self):
        state = setup_state(armor=0, iron_pickaxe=1, iron_ingot=1)
        state._record_death()
        completed = EARNED - {SHINY}
        self.assertIsNone(campaign_rebuild_goal(state, memo_for(state), completed, True))

        funded = setup_state(armor=0, iron_pickaxe=1, iron_ingot=12)
        funded._record_death()
        self.assertEqual(campaign_rebuild_goal(funded, memo_for(funded), completed, True),
                         REINFORCE_IRON_ARMOR)

    def test_carried_armor_piece_is_equipped_without_new_iron(self):
        state = setup_state(armor=0, iron_pickaxe=1, iron_chestplate=1)
        state._record_death()
        self.assertEqual(campaign_rebuild_goal(state, memo_for(state), EARNED - {SHINY}, True),
                         REINFORCE_IRON_ARMOR)

    def test_no_pick_still_restores_the_iron_pick_first(self):
        state = setup_state(stone_pickaxe=1, iron_ingot=3)
        state._record_death()
        planner = CampaignPlanner(strategy="rule")
        planner.rules.completed_advancements.update(EARNED)
        choice = planner.select(state, [])
        self.assertEqual(choice.skill.name, "craft_iron_gear")
        self.assertEqual(choice.skill.args["item"], "iron_pickaxe")
        self.assertIn("先补铁级镐", choice.reason)


if __name__ == "__main__":
    unittest.main()
