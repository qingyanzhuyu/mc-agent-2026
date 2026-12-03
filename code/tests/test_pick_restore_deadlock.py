import unittest
from unittest.mock import patch

from mcagent.loop import GOAL_MAP, CampaignPlanner, RulePlanner
from mcagent.loop.goals import goal_opportunity_available, is_goal_achieved
from mcagent.runtime import State
from mcagent.skills import base


_IRON_TOOLS = "minecraft:story/iron_tools"
_COMPLETED = {_IRON_TOOLS, "minecraft:story/smelt_iron", "minecraft:story/mine_stone",
              "minecraft:story/upgrade_tools"}


def _ledger(*goals):
    return tuple(GOAL_MAP[gid] for gid in (
        "prep_wood", "prep_wooden_pickaxe", "mine_stone", "upgrade_tools", "prep_furnace",
        "smelt_iron", "iron_tools", *goals,
    ))


def _state(*, pick="stone_pickaxe", iron=0, **stock):
    state = State()
    state.set_status({"pos": [0.5, 64, 0.5], "dimension": "overworld", "ready": True,
                      "alive": True, "health": 20, "food": 20, "is_day": True, "on_ground": True})
    items = {"cooked_beef": 6, "stick": 2, "crafting_table": 1, "furnace": 1, "coal": 1,
             "iron_ingot": iron, **stock}
    if pick:
        items[pick] = 1
    _set_items(state, items)
    return state


def _set_items(state, items):
    state.set_inventory({"items": [
        {"name": name, "count": count, "slot": slot}
        for slot, (name, count) in enumerate(items.items()) if count
    ]})


class PickRestoreDeadlockTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def test_campaign_replaces_lost_iron_pick_before_ready_side_goal(self):
        for already_held in (0, 2):
            with self.subTest(ingots=already_held):
                state = _state(iron=already_held, wheat_seeds=1)
                planner = CampaignPlanner(strategy="rule", ledger=_ledger("mine_diamond", "plant_seed"))
                planner.rules.completed_advancements.update(_COMPLETED)
                self.assertFalse(goal_opportunity_available(GOAL_MAP["mine_diamond"], state))
                self.assertEqual(planner.rule_objective(state).goal_id, "iron_tools")
                choice = planner.select(state, [])
                self.assertEqual((choice.skill.name, choice.skill.args["count"]), ("smelt_iron", 3 - already_held))
                self.assertFalse(choice.skill.args["async_lease"])
                self.assertFalse(choice.skill.allow_copper_handoff)
                self.assertEqual(planner.relog_target_goal, "iron_tools")
                stocked = {item["name"]: item["count"] for item in state.inventory["items"]}
                _set_items(state, dict(stocked, iron_ingot=3))
                choice = planner.select(state, [])
                self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_iron_gear", "iron_pickaxe"))
                self.assertTrue(is_goal_achieved(GOAL_MAP["iron_tools"], state, _COMPLETED))

                _set_items(state, dict(stocked, iron_pickaxe=1, iron_ingot=0))
                next_choice = planner.select(state, [])
                self.assertEqual(next_choice.objective.goal_id, "mine_diamond")
                self.assertEqual(next_choice.skill.name, "mine_diamond")

    def test_armor_gate_does_not_block_independent_pick_restore(self):
        state = _state()
        planner = CampaignPlanner(strategy="rule", ledger=_ledger("obtain_armor"))
        planner.rules.completed_advancements.update(_COMPLETED)
        self.assertFalse(goal_opportunity_available(GOAL_MAP["obtain_armor"], state))
        self.assertEqual(planner.rule_objective(state).goal_id, "iron_tools")

    def test_usable_iron_or_better_pick_keeps_downstream_available(self):
        for pick in ("iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"):
            with self.subTest(pick=pick):
                state = _state(pick=pick)
                planner = CampaignPlanner(strategy="rule", ledger=_ledger("mine_diamond", "obtain_armor"))
                planner.rules.completed_advancements.update(_COMPLETED)
                for gid in ("mine_diamond", "obtain_armor"):
                    self.assertTrue(goal_opportunity_available(GOAL_MAP[gid], state))
                self.assertNotEqual(planner.rule_objective(state).goal_id, "iron_tools")

    def test_completed_consumers_do_not_trigger_restoration(self):
        planner = CampaignPlanner(strategy="rule", ledger=_ledger("mine_diamond", "shiny_gear", "obtain_armor",
                                                                "prep_diamond_pickaxe", "lava_bucket", "deflect_arrow"))
        planner.rules.completed_advancements.update(_COMPLETED | {
            "minecraft:story/mine_diamond", "minecraft:story/shiny_gear", "minecraft:story/obtain_armor",
            "minecraft:story/lava_bucket", "minecraft:story/deflect_arrow",
        })
        # The craft-only diamond-pick step doesn't need iron if its diamonds are already in hand.
        obj = planner.rule_objective(_state(diamond=3))
        self.assertTrue(obj is None or obj.goal_id != "iron_tools", obj)

    def test_no_pick_restores_stone_before_mining_iron(self):
        planner = RulePlanner(ledger=_ledger("mine_diamond"))
        planner.completed_advancements.update(_COMPLETED)
        state = _state(pick=None, cobblestone=3)
        skill, why = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "stone_pickaxe"))

    def test_no_pick_or_stone_stock_reopens_wooden_pick_and_stone_supply(self):
        planner = RulePlanner(ledger=_ledger("mine_diamond"))
        planner.completed_advancements.update(_COMPLETED)
        state = _state(pick=None, oak_planks=5)
        skill, why = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "wooden_pickaxe"))
        state = _state(pick="wooden_pickaxe", oak_planks=5)
        skill, why = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.name, "mine_stone")
