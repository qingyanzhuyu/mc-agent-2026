import time
import unittest
from unittest.mock import patch

from mcagent.loop import policy
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.nether import MineObsidian
from mcagent.skills.surface_return import remember_underground
from mcagent.skills.world_memo import memo_for
from test_diamond_push import state_with


class NightShelterObsidianPriorityTests(unittest.TestCase):
    def trip(self, *, underground=False, obsidian=10, hp=20, food=20, cooked=4, lead="obsidian"):
        rules = policy.RulePlanner(ledger=tuple(policy.GOAL_MAP[gid] for gid in (
            "mine_diamond", "enter_the_nether", "enchant_item",
        )))
        rules.completed_advancements.update(("minecraft:story/mine_diamond", "minecraft:story/shiny_gear"))
        state = state_with(("diamond_pickaxe", 100), day=False, hp=hp, cooked=cooked,
                           obsidian=obsidian, iron_ingot=3)
        y = 34 if underground else 64
        state.set_status({**state.st, "pos": [0.5, y, 0.5], "time_of_day": 15000, "food": food})
        if underground:
            remember_underground(state)
        memo_for(state).record_seen(lead, "lava" if lead == "lava_source" else "obsidian", (2, y - 1, 0))
        return rules, state

    def test_shelter_prioritizes_obsidian_without_iron_pick(self):
        for kind in ("surface_box", policy.MINE_SHELTER):
            with self.subTest(kind=kind), patch.dict(_COOLDOWN, clear=True):
                rules, state = self.trip(underground=kind == policy.MINE_SHELTER)
                skill, goal = rules._select_shelter_work(state, state.st, {"kind": kind})
                self.assertEqual((skill.name, skill.args["count"], goal), ("mine_obsidian", 14, "enter_the_nether"))
                decision = rules._choose_night_mining_skill(state, covered=True, shelter={"kind": kind})
                self.assertEqual((decision.skill.name, decision.skill.args["count"], decision.goal_work_for),
                                 ("mine_obsidian", 14, "enter_the_nether"))
                choice = rules._choose_shelter_work(state, state.st, {"kind": kind})
                self.assertEqual((choice.skill.name, choice.goal_work_for), ("mine_obsidian", "enter_the_nether"))

    def test_cooldown_does_not_fall_back_to_shelter_descent(self):
        rules, state = self.trip()
        shelter = {"kind": "surface_box"}
        with (patch.dict(_COOLDOWN, {MineObsidian.goal: time.time() + 120}, clear=True),
              patch.object(policy.NightShelterDescent, "_ready", return_value=True)):
            self.assertIsNone(rules._select_shelter_work(state, state.st, shelter))
            self.assertIsNone(rules._choose_night_mining_skill(state, covered=True, shelter=shelter))
            choice = rules._choose_shelter_work(state, state.st, shelter)
            self.assertNotEqual(getattr(choice.skill, "name", None), policy.NightShelterDescent.name)

    def test_complete_portal_or_full_stock_restores_existing_mining_order(self):
        for obsidian, entered in ((14, False), (10, True)):
            with self.subTest(obsidian=obsidian, entered=entered):
                rules, state = self.trip(underground=True, obsidian=obsidian)
                if entered:
                    rules.completed_advancements.add("minecraft:story/enter_the_nether")
                with patch.object(rules, "_choose_diamond_resume", return_value=policy.PlanDecision(
                    policy.MineDiamond(count=2), "rule", "resume")):
                    choice = rules._choose_night_mining_skill(state, covered=True,
                                                             shelter={"kind": policy.MINE_SHELTER})
                self.assertEqual(choice.skill.name, "mine_diamond")

    def test_buried_lava_lead_works_without_a_known_obsidian_block(self):
        rules, state = self.trip(underground=True, hp=11, lead="lava_source")
        choice = rules._choose_night_mining_skill(state, covered=True, shelter={"kind": policy.MINE_SHELTER})
        self.assertEqual((choice.skill.name, choice.skill.args["count"]), ("mine_obsidian", 14))

    def test_unsealed_shallow_mine_stays_only_with_enough_health_and_food(self):
        for hp, food, cooked, retreat in ((20, 20, 4, False), (11, 20, 4, True), (20, 3, 0, True)):
            with self.subTest(hp=hp, food=food):
                rules, state = self.trip(underground=True, hp=hp, food=food, cooked=cooked)
                with (patch.object(policy, "mine_shelter_retreat", return_value=True),
                      patch.object(rules, "_surface_dispatch_deferred", return_value=False),
                      patch.object(policy, "choose_hunger_guard", return_value=None),
                      patch.object(rules, "_choose_surface_return", return_value=policy.PlanDecision(
                          None, "idle", "return to surface")) as surface):
                    rules.choose_urgent_survival_or_safe_mode(state)
                self.assertEqual(surface.called, retreat)
