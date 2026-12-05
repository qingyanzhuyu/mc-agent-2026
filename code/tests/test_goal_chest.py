"""C-1526: goal materials banked in a camp chest are withdrawn before re-mining them."""
from __future__ import annotations

from unittest.mock import patch
import unittest

from mcagent.loop.policy import RulePlanner
from mcagent.runtime import Replan
from mcagent.skills.base import _COOLDOWN
from mcagent.skills.camp_access import withdraw_targets
from mcagent.skills.camp_base import ManageCampChest
from mcagent.skills.camp_plan import compute_deposit_plan, has_surplus_for_deposit
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
from tests.test_sprint1_camp_base import CampGridWorld, _make_state


def _floor() -> dict[tuple[int, int, int], str]:
    return {(x, 63, z): "grass_block" for x in range(-4, 13) for z in range(-4, 5)}


class GoalChestWithdrawTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch.dict(_COOLDOWN, clear=True))

    def test_enter_the_nether_withdraws_banked_obsidian_before_mining(self) -> None:
        chest = (2, 64, 0)
        stock = {"obsidian": 10, "flint_and_steel": 1}
        world = CampGridWorld(
            blocks={**_floor(), chest: "chest"},
            items={"diamond_pickaxe": 1, "stone_sword": 1, "cooked_beef": 8},
            containers={chest: dict(stock)},
        )
        ex, state = world.session()
        state.completed_advancements.add("minecraft:story/shiny_gear")
        memo = memo_for(state)
        memo.set_camp(chest, chest=chest, chests={"vault": chest})
        memo.update_camp_stored(stock, role="vault")

        skill, reason = RulePlanner(target_goal="enter_the_nether").expand_objective_skill(state)

        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "manage_camp_chest", reason)
        self.assertEqual(skill.args, {"mode": "withdraw", "item": "obsidian", "count": 10})
        self.assertNotEqual(skill.name, "mine_obsidian")
        drive(skill, ex, state)
        self.assertEqual(state.count("obsidian"), 10)
        self.assertEqual(world.containers[chest], {"flint_and_steel": 1})

    def test_portal_obsidian_is_not_deposited_as_surplus(self) -> None:
        state = _make_state(items={
            "diamond_pickaxe": 1, "stone_sword": 1, "cooked_beef": 8,
            "obsidian": 10, "flint_and_steel": 1,
        })
        self.assertEqual(compute_deposit_plan(state), [])
        self.assertFalse(has_surplus_for_deposit(state))

        # Only the amount above the portal frame is bankable.
        extra = _make_state(items={
            "diamond_pickaxe": 1, "stone_sword": 1, "cooked_beef": 8,
            "obsidian": 12, "flint_and_steel": 1,
        })
        self.assertEqual(compute_deposit_plan(extra), [("obsidian", 2)])

        # With lapis and diamonds on hand the four table blocks are live enchant stock too.
        enchant = _make_state(items={
            "diamond_pickaxe": 1, "stone_sword": 1, "cooked_beef": 8,
            "obsidian": 4, "lapis_lazuli": 1, "diamond": 2,
        })
        self.assertNotIn("obsidian", dict(compute_deposit_plan(enchant)))

    def test_blaze_rod_goal_withdraws_from_nether_camp_chest(self) -> None:
        state = _make_state(
            dimension="the_nether", pos=(0.5, 64.0, 0.5),
            items={"diamond_pickaxe": 1, "stone_sword": 1, "cooked_beef": 8,
                   "gold_helmet": 1, "gold_chestplate": 1},
        )
        state.st["is_day"] = True
        memo = memo_for(state)
        chest = (2, 64, 0)
        memo.set_camp((0, 64, 0), dimension="the_nether", chest=chest, chests={"vault": chest})
        memo.update_camp_stored({"blaze_rod": 2}, dimension="the_nether", role="vault")

        skill, reason = RulePlanner(target_goal="obtain_blaze_rod").expand_objective_skill(state)

        self.assertIsNotNone(skill, reason)
        self.assertEqual((skill.name, skill.args),
                         ("manage_camp_chest", {"mode": "withdraw", "item": "blaze_rod", "count": 2}))

    def test_missing_chest_item_reconciles_ledger_and_falls_back(self) -> None:
        chest = (2, 64, 0)
        world = CampGridWorld(
            blocks={**_floor(), chest: "chest"},
            items={"diamond_pickaxe": 1, "stone_sword": 1, "cooked_beef": 8},
            containers={chest: {}},
        )
        ex, state = world.session()
        state.completed_advancements.add("minecraft:story/shiny_gear")
        memo = memo_for(state)
        memo.set_camp(chest, chest=chest, chests={"vault": chest})
        memo.update_camp_stored({"obsidian": 10}, role="vault")
        self.assertEqual(withdraw_targets(state, item="obsidian", count=10), [("vault", chest)])

        with self.assertRaisesRegex(Replan, "台账箱未确认取回 obsidian"):
            drive(ManageCampChest(mode="withdraw", item="obsidian", count=10), ex, state)

        self.assertEqual(memo.chest_record(chest)["items"], {})
        self.assertEqual(withdraw_targets(state, item="obsidian", count=10), [])
        skill, reason = RulePlanner(target_goal="enter_the_nether").expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "mine_obsidian", reason)


if __name__ == "__main__":
    unittest.main()
