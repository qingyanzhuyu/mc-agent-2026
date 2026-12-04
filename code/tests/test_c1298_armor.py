"""C-1298: cash in the first iron armor without losing the pick recovery budget."""
import unittest
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, GOAL_MAP, RulePlanner
from mcagent.loop.goals import goal_opportunity_available
from mcagent.loop.reserve import ReservationBook, bind_reservation_book
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.iron_gear import CraftIronGear
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from test_iron import IronWorld, view


_ARMOR = GOAL_MAP["obtain_armor"]
_LEDGER = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "prep_furnace", "obtain_armor"))
_LOST_PICK = "minecraft:story/iron_tools"


class MixedOreWorld(IronWorld):
    """The test supplies observed output and residual heat between the two inputs."""

    def __init__(self):
        super().__init__(items={"iron_ingot": 2, "iron_ore": 1, "deepslate_iron_ore": 1, "coal": 1},
                         blocks={(1, 64, 0): "furnace"})
        self.st.update(dimension="overworld", is_day=True, time_of_day=1000)
        self._input = 0
        self._output = 0
        self._burning = False

    def window_view(self, target, *, stop_on=None):
        result = view(output=self._output)
        result["info"].update(burning=self._burning, fuel_left=0.75)
        return result

    def window_act(self, target, ops, *, stop_on=None):
        result = super().window_act(target, ops, stop_on=stop_on)
        for op in ops:
            if op["op"] == "put" and op["to"] == "input":
                self._input += op["count"]
            elif op["op"] == "put" and op["to"] == "fuel":
                self._burning = True
            elif op["op"] == "take" and op["from"] == "output":
                self._output -= op["count"]
        if self._burning:
            self._output += self._input
            self._input = 0
        return result


class OpeningArmorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def session(self, **stock):
        world = ScriptedWorld(
            blocks={(0, 63, 0): "stone", (1, 64, 0): "crafting_table"},
            items={"cooked_beef": 6, "crafting_table": 1, "stick": 2, **stock},
        )
        world.st.update(dimension="overworld", is_day=True, time_of_day=1000)
        return world, *world.session()

    @staticmethod
    def focused(state, *, client=None):
        planner = RulePlanner(target_goal="obtain_armor", ledger=_LEDGER, station_client=client)
        planner.completed_advancements.update(state.completed_advancements)
        return planner.expand_objective_skill(state)

    def test_four_ingots_score_boots_before_the_first_pick_even_when_the_pick_is_craftable(self):
        world, ex, state = self.session(iron_ingot=4)
        candidates, _ = collect_objective_candidates(state, ledger=_LEDGER)
        self.assertIn("obtain_armor", [candidate.goal_id for candidate in candidates])
        bind_reservation_book(state, ReservationBook())
        choice = CampaignPlanner(strategy="rule", ledger=_LEDGER).select(state, [])
        self.assertEqual((choice.skill.name, choice.skill.args["item"], choice.goal_work_for),
                         ("craft_iron_gear", "iron_boots", "obtain_armor"))

        def craft_boots(fixture, *, item, count, **kwargs):
            self.assertEqual((item, count), ("iron_boots", 1))
            fixture.items.update(iron_ingot=0, iron_boots=1)
            return {"crafted": item, "gained": 1}

        world.queue("find_blocks", {"blocks": [{"name": "crafting_table", "pos": [1, 64, 0]}]})
        world.queue("craft", craft_boots)
        drive(choice.skill, ex, state)
        self.assertEqual(state.count("iron_boots"), 1)
        self.assertEqual(state.count("iron_ingot"), 0)
        self.assertIn("equip", ex.acts)
        world.assert_exhausted()

    def test_exact_deficit_can_come_from_carried_stock_without_mining(self):
        for stock, missing in (({"iron_ingot": 1, "raw_iron": 3}, 3), ({"raw_iron_block": 1}, 4),
                               ({"iron_ingot": 2, "iron_ore": 1, "deepslate_iron_ore": 1}, 2)):
            with self.subTest(stock=stock):
                _, _, state = self.session(furnace=1, coal=1, **stock)
                self.assertTrue(goal_opportunity_available(_ARMOR, state))
                skill, why = self.focused(state)
                self.assertIsNotNone(skill, why)
                self.assertEqual((skill.name, skill.args["count"]), ("smelt_iron", missing), why)
        _, _, state = self.session(iron_ingot=1, raw_iron=2, furnace=1, coal=1)
        self.assertFalse(goal_opportunity_available(_ARMOR, state))
        skill, why = self.focused(state)
        self.assertIsNone(skill, why)

    def test_two_carried_ore_types_share_verified_heat_and_fund_boots(self):
        world = MixedOreWorld()
        ex, state = world.session()
        skill, why = self.focused(state, client=world)
        self.assertIsNotNone(skill, why)
        self.assertEqual(skill.args["count"], 2)
        self.assertTrue(skill.args["stock_only"])
        drive(skill, ex, state)
        self.assertEqual(state.count("iron_ingot"), 4)
        self.assertNotIn("dig", ex.acts)
        inputs = [(op["item"], op["count"]) for name, request in world.calls if name == "window_act"
                  for op in request["ops"] if op["op"] == "put"]
        self.assertEqual(inputs, [("iron_ore", 1), ("coal", 1), ("deepslate_iron_ore", 1)])

    def test_carried_iron_does_not_bypass_smelting_fuel_gate(self):
        _, _, state = self.session(raw_iron=4, furnace=1, stick=0, crafting_table=0)
        skill, why = self.focused(state)
        self.assertIsNone(skill, why)

    def test_spare_iron_restores_a_broken_pick_before_armor_and_uses_only_residue(self):
        for ingots, next_piece in ((6, None), (7, "iron_boots"), (8, "iron_helmet")):
            with self.subTest(ingots=ingots):
                world, _, state = self.session(iron_ingot=ingots)
                state.completed_advancements.add(_LOST_PICK)
                skill, why = self.focused(state)
                self.assertIsNotNone(skill, why)
                self.assertEqual((skill.name, skill.args["item"]), ("craft_iron_gear", "iron_pickaxe"), why)
                self.assertFalse(CraftIronGear(item="iron_boots").can_start(state))
                self.assertFalse(CraftIronGear(item="iron_helmet").can_start(state))
                world.items.update(iron_ingot=ingots - 3, iron_pickaxe=1)
                state.set_inventory(world.inventory())
                if next_piece is not None:
                    skill, why = self.focused(state)
                    self.assertIsNotNone(skill, why)
                    self.assertEqual((skill.name, skill.args["item"]), ("craft_iron_gear", next_piece), why)
                else:
                    self.assertFalse(CraftIronGear(item="iron_boots").can_start(state))

    def test_stale_armor_dispatch_cannot_spend_ingots_after_pick_loss(self):
        world, ex, state = self.session(iron_ingot=4)
        skill, why = self.focused(state)
        self.assertIsNotNone(skill, why)
        state.completed_advancements.add(_LOST_PICK)
        with self.assertRaises(Replan):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(world.items["iron_ingot"], 4)
