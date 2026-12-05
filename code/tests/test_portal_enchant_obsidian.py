"""First obsidian trip stocks the portal and, if needed, the enchanting table."""
import unittest

from mcagent.loop.goals import GOAL_MAP
from mcagent.loop.policy import RulePlanner
from mcagent.loop.post_diamond import _preparation
from mcagent.skills.nether import BuildAndEnterPortal
from mcagent.skills.world_memo import memo_for
from test_diamond_push import state_with


class PortalEnchantObsidianTests(unittest.TestCase):
    def setup_trip(self, mode, **items):
        goal_ids = ["form_obsidian", "enter_the_nether"]
        if mode != "absent":
            goal_ids.append("enchant_item")
        rules = RulePlanner(ledger=tuple(GOAL_MAP[gid] for gid in goal_ids))
        rules.completed_advancements.update(("minecraft:story/mine_diamond", "minecraft:story/shiny_gear"))
        if mode == "completed":
            rules.completed_advancements.add("minecraft:story/enchant_item")
        if mode == "abandoned":
            rules._abandoned_goals.add("enchant_item")
        if mode == "carried":
            items["enchanting_table"] = 1
        state = state_with(("diamond_pickaxe", 250), flint_and_steel=1, **items)
        memo = memo_for(state)
        memo.record_seen("obsidian", "obsidian", (2, 63, 0))
        if mode == "known":
            memo.record_station("enchanting_table", (1, 64, 0))
        return rules, state

    def test_both_policy_paths_stock_the_table_only_when_needed(self):
        form = GOAL_MAP["form_obsidian"]
        portal = GOAL_MAP["enter_the_nether"]
        for mode in ("pending", "absent", "completed", "abandoned", "carried", "known"):
            with self.subTest(mode=mode):
                rules, state = self.setup_trip(mode)
                expected = 14 if mode == "pending" else 10
                skill, reason, _ = rules._diagnose_goal_skill(form, form.args_dict, state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual((skill.name, skill.args["count"]), ("mine_obsidian", expected))
                supplies = rules._goal_supplies(portal.for_state(state, rules.completed_advancements), state)
                candidates = [(req, args["count"]) for req, name, args in supplies
                              if name == "mine_obsidian" and not args.get("fill_bucket")]
                self.assertEqual(candidates, [("obsidian>=10", expected)])

    def test_post_diamond_combines_the_trip_without_lapis_or_table_inputs(self):
        for mode in ("pending", "absent", "completed", "abandoned", "carried", "known"):
            with self.subTest(mode=mode):
                rules, state = self.setup_trip(mode)
                rules.completed_advancements.add("minecraft:story/form_obsidian")
                trips = [args["count"] for name, args, _, _ in _preparation(rules, state, lava_survey_ready=False)
                         if name == "mine_obsidian" and not args.get("fill_bucket")]
                self.assertEqual(trips, [14 if mode == "pending" else 10])

    def test_post_diamond_first_block_does_not_preempt_the_combined_trip(self):
        rules, state = self.setup_trip("pending")
        trips = [args["count"] for name, args, _, _ in _preparation(rules, state, lava_survey_ready=False)
                 if name == "mine_obsidian" and not args.get("fill_bucket")]
        self.assertEqual(trips, [14])

    def test_fill_only_is_not_expanded(self):
        rules, state = self.setup_trip("pending", bucket=1)
        skill, reason, _ = rules._diagnose_goal_skill(
            GOAL_MAP["form_obsidian"], {"fill_bucket": True}, state,
        )
        self.assertIsNotNone(skill, reason)
        self.assertTrue(skill.args["fill_bucket"])
        self.assertEqual(skill.args["count"], 1)

    def test_full_portal_only_budgets_ten_of_the_fourteen_blocks(self):
        state = state_with(obsidian=14, flint_and_steel=1)
        plan = BuildAndEnterPortal.material_plan({}, state)
        self.assertEqual([row for row in plan if row[0] == "obsidian"], [("obsidian", 10, "consume")])
