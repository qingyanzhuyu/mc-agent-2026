"""Routine deposits use only confirmed local surface opportunities."""
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.policy import RulePlanner
from mcagent.planner.skill_choice import has_ready_skill
from mcagent.runtime import Replan
from mcagent.skills.camp_access import observe_camp_deposit_access
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.survival_food import FoodSourceBlocked, GatherFood
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from test_sprint1_camp_base import CampGridWorld, ControlCampGridWorld


class OpportunisticCampDepositTests(unittest.TestCase):
    def test_lapis_waits_in_mine_then_is_deposited_on_natural_return(self):
        chest = (2, 106, 0)
        world = CampGridWorld(pos=(0.5, 57, 0.5), items={"lapis_lazuli": 8, "cobblestone": 127},
                              blocks={chest: "chest", (0, 56, 0): "stone", (0, 59, 0): "stone",
                                      (0, 105, 0): "grass_block"})
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft((0, 106, 0), lowest_pos=(0, 57, 0))
        memo.set_camp(chest, chest=chest)
        planner = RulePlanner()
        observe_camp_deposit_access(ex, state)
        reason, _ = ManageCampChest.menu_entry(state)
        self.assertTrue(reason)
        self.assertFalse(has_ready_skill(state, {ManageCampChest.name: ManageCampChest}))
        self.assertIsNone(planner.choose_proactive_survival(state))
        with self.assertRaises(Replan):
            drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("lapis_lazuli"), 8)

        world.st["pos"] = [0.5, 106, 0.5]
        state.set_status(world.status())
        observe_camp_deposit_access(ex, state)
        reason, params = ManageCampChest.menu_entry(state)
        self.assertFalse(reason)
        self.assertEqual(params["mode"].choices, ("deposit",))
        self.assertEqual(params["mode"].default, "deposit")
        skill = planner.choose_proactive_survival(state).skill
        self.assertEqual(skill.args["mode"], "deposit")
        drive(skill, ex, state)
        self.assertEqual(world.containers[chest], {"lapis_lazuli": 8})
        self.assertEqual([op for op in ex.acts if op != "window/view"], ["window/act"])

    def test_low_health_at_openable_daylight_chest_allows_deposit_but_not_withdraw(self):
        chest = (4, 89, 0)
        stock = {"iron_pickaxe": 1}
        for x in (3.8, 1.2):  # Horizontal distances 0.7 and 3.3 from the chest center.
            with self.subTest(x=x):
                world = CampGridWorld(pos=(x, 89, 0.5), items={"raw_iron": 12, "cobblestone": 127},
                                      blocks={chest: "chest"}, containers={chest: stock})
                world.st.update(is_day=True, nearest_hostile=None)
                ex, state = world.session()
                memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
                withdraw = ManageCampChest(mode="withdraw")
                self.assertTrue(withdraw.can_start(state))
                reason, params = ManageCampChest.menu_entry(state)
                self.assertFalse(reason)
                self.assertEqual(params["mode"].choices, ("withdraw",))
                self.assertTrue(params["mode"].required)
                world.st["health"] = 7.0
                state.set_status(world.status())
                observe_camp_deposit_access(ex, state)
                self.assertTrue(ManageCampChest(mode="deposit").can_start(state))
                self.assertFalse(withdraw.can_start(state))
                reason, params = ManageCampChest.menu_entry(state)
                self.assertFalse(reason)
                self.assertEqual(params["mode"].choices, ("deposit",))
                planner = RulePlanner()
                # No food source found: keep food search above housekeeping.
                planner.record_environment_block(
                    GatherFood(), FoodSourceBlocked("附近无可采食物", seen_prey=set(), empty_scan=True), state,
                )
                skill = planner.choose_proactive_survival(state).skill
                self.assertEqual(skill.args["mode"], "deposit")
                drive(skill, ex, state)
                self.assertEqual(world.containers[chest], {**stock, "raw_iron": 6})
                self.assertEqual(state.count("raw_iron"), 6)
                self.assertEqual([op for op in ex.acts if op != "window/view"], ["window/act"])

    def test_lapis_does_not_justify_even_a_verified_short_approach(self):
        chest = (4, 64, 0)
        floor = {(x, 63, 0): "grass_block" for x in range(5)}
        world = ControlCampGridWorld(items={"lapis_lazuli": 8}, blocks={chest: "chest", **floor})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        observe_camp_deposit_access(ex, state)
        self.assertIsNone(RulePlanner().choose_proactive_survival(state))
        with self.assertRaises(Replan):
            drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertEqual(ex.acts, [])

    def test_covered_cave_at_camp_height_is_not_a_surface_opportunity(self):
        chest = (2, 64, 0)
        world = CampGridWorld(items={"lapis_lazuli": 8}, blocks={chest: "chest", (0, 66, 0): "stone"})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        observe_camp_deposit_access(ex, state)
        self.assertIsNone(RulePlanner().choose_proactive_survival(state))
        with self.assertRaises(Replan):
            drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertEqual(ex.acts, [])

    def test_openable_spare_takes_precedence_over_approaching_preferred_vault(self):
        vault, spare = (4, 64, 0), (-1, 64, 0)
        floor = {(x, 63, 0): "grass_block" for x in range(5)}
        world = ControlCampGridWorld(items={"diamond": 3}, blocks={vault: "chest", spare: "chest", **floor})
        ex, state = world.session()
        memo_for(state).set_camp(vault, chests={"vault": vault, "bulk": spare})
        observe_camp_deposit_access(ex, state)
        drive(RulePlanner().choose_proactive_survival(state).skill, ex, state)
        self.assertEqual(world.containers, {spare: {"diamond": 3}})
        self.assertEqual([op for op in ex.acts if op != "window/view"], ["window/act"])

    def test_short_failure_suspends_until_naturally_in_reach(self):
        chest, other = (4, 64, 0), (5, 64, 0)
        floor = {(x, 63, z): "grass_block" for x in range(6) for z in (-1, 0, 1)}
        world = ControlCampGridWorld(items={"diamond": 3}, blocks={chest: "chest", other: "chest", **floor})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chests={"vault": chest, "bulk": other})
        planner = RulePlanner()
        self.assertIsNone(planner.choose_proactive_survival(state))  # Distance alone is not evidence.
        observe_camp_deposit_access(ex, state)
        skill = planner.choose_proactive_survival(state).skill
        with patch.object(world, "control", side_effect=ApiError("stalled", "blocked")) as control:
            with self.assertRaisesRegex(Replan, "短接近失败"):
                drive(skill, ex, state)
            control.assert_called_once()
            self.assertLessEqual(control.call_args.kwargs["ms"], 375)
        self.assertEqual(ex.acts, ["control"])
        skill.mark_failed()

        world.st["pos"] = [1.0, 64, 0.5]
        state.set_status(world.status())
        observe_camp_deposit_access(ex, state)
        self.assertIsNone(planner.choose_proactive_survival(state))
        world.st["pos"] = [2.5, 64, 0.5]
        state.set_status(world.status())
        observe_camp_deposit_access(ex, state)
        drive(planner.choose_proactive_survival(state).skill, ex, state)
        self.assertEqual(world.containers[chest], {"diamond": 3})
        self.assertEqual([op for op in ex.acts if op != "window/view"], ["control", "window/act"])
