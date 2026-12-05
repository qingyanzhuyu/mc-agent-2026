import unittest
from dataclasses import replace
from unittest.mock import patch

from mcagent.loop import GOAL_MAP, CampaignPlanner, LoopConfig, MainLoop, PlanDecision, RulePlanner
from mcagent.loop.diamond_push import (
    FULL_DIAMOND_ARMOR, diamond_push_ready, diamond_survival_ready, next_core_gear_upgrade,
)
from mcagent.loop.goals import is_goal_achieved, rank_actionable_goals, survival_readiness_multiplier
from mcagent.planner.objective import collect_objective_candidates, validate_objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import base, make
from mcagent.skills.mine_shelter import seal_mine
from mcagent.skills.testing import CountingExecutor, GridWorld, drive
from mcagent.skills.world_memo import memo_for
from tests.test_night_mine_materials import MaterialsMine


SMELTED = "minecraft:story/smelt_iron"
IRON_TOOLS = "minecraft:story/iron_tools"


def state_with(*picks, hp=20, cooked=4, day=True, armor=None, **items):
    state = State()
    state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "alive": True, "health": hp,
                      "food": 20, "is_day": day, "dimension": "overworld", "on_ground": True})
    stacks = [{"name": item, "count": count} for item, count in items.items()]
    if cooked:
        stacks.append({"name": "cooked_beef", "count": cooked})
    stacks.extend({"name": name, "count": 1, "durability": [uses, 250]} for name, uses in picks)
    state.set_inventory({"items": [dict(stack, slot=slot) for slot, stack in enumerate(stacks)],
                         "armor": {slot: {"name": name} for slot, name in (armor or {}).items()}})
    return state


def see_lava(state, level=0, dimension="overworld", *, pos=(3, 64, 1)):
    memo_for(state).ingest_find_blocks({"blocks": [
        {"name": "lava", "pos": pos, "properties": {"level": level}},
    ]}, dimension=dimension)


def see_fish(state, *, distance=12, health=3):
    memo_for(state).record_objective_entities(state.world_scope(), [
        {"id": 7, "name": "cod", "pos": [0.5 + distance, 64, 0.5], "health": health},
    ])


class DiamondPushTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(base._COOLDOWN, clear=True))

    def test_first_iron_gear_then_funded_reinforcement(self):
        items, worn = {"iron_ingot": 14, "oak_planks": 6}, {}
        for piece, cost, slot in (("iron_helmet", 5, "head"), ("bucket", 3, None), ("bucket", 3, None),
                                  ("shield", 1, None), ("iron_chestplate", 8, "chest"),
                                  ("iron_leggings", 7, "legs")):
            with self.subTest(piece=piece):
                reinforce = piece in ("iron_chestplate", "iron_leggings")
                items["iron_ingot"] = max(items["iron_ingot"], cost)
                state = state_with(("iron_pickaxe", 200), armor=worn, **items)
                upgrade = next_core_gear_upgrade(state, set())
                args = {"item": piece, "reinforce": True} if reinforce else {"item": piece}
                self.assertIsNotNone(upgrade)
                self.assertEqual(upgrade[:2], ("craft_iron_gear", args))
                if slot:
                    worn[slot] = piece
                else:
                    items[piece] = items.get(piece, 0) + 1
                items["iron_ingot"] -= cost

    def test_core_iron_reserve_and_per_slot_replacement(self):
        state = state_with(iron_ingot=5, oak_planks=6, shield=1)
        state.completed_advancements.add(IRON_TOOLS)
        self.assertIsNone(next_core_gear_upgrade(state, set()))
        state = state_with(("iron_pickaxe", 200), iron_ingot=10, shield=1, bucket=2,
                           armor={"chest": "diamond_chestplate", "head": "iron_helmet", "feet": "iron_boots"})
        upgrade = next_core_gear_upgrade(state, set())
        self.assertIsNotNone(upgrade)
        self.assertEqual(upgrade[1], {"item": "iron_leggings", "reinforce": True})

    def test_day_and_night_dispatch_funded_upgrades_before_spare_pick_or_mining(self):
        for day in (True, False):
            for items, want in (
                ({"iron_ingot": 1, "oak_planks": 6, "bucket": 2}, "shield"),
                ({"iron_ingot": 9, "diamond": 3, "stick": 2}, "diamond_pickaxe"),
                ({"diamond": 3, "oak_planks": 2}, "diamond_pickaxe"),
                ({"diamond": 4, "diamond_pickaxe": 1}, "diamond_boots"),
            ):
                with self.subTest(day=day, want=want):
                    state = state_with(("iron_pickaxe", 200), day=day, crafting_table=1,
                                       armor={"feet": "diamond_boots"} if want == "diamond_pickaxe" else None, **items)
                    if not day:
                        state.set_status({**state.st, "time_of_day": 16000})
                    planner = CampaignPlanner(strategy="rule")
                    planner.rules.completed_advancements.update({SMELTED, IRON_TOOLS})
                    choice = planner.select(state, [])
                    self.assertIsNotNone(choice.skill, choice.reason)
                    self.assertEqual(choice.skill.args.get("item"), want, choice.reason)

    def test_unfunded_iron_armor_waits_for_first_diamond_and_diamond_boots(self):
        ledger = tuple(GOAL_MAP[gid] for gid in (
            "smelt_iron", "iron_tools", "obtain_armor", "mine_diamond", "shiny_gear",
        ))
        for diamonds, expected in ((0, "mine_diamond"), (1, "shiny_gear")):
            with self.subTest(diamonds=diamonds):
                state = state_with(
                    ("iron_pickaxe", 79), ("stone_pickaxe", 100), diamond=diamonds,
                    crafting_table=1, furnace=1, oak_log=10, shield=1,
                )
                self.assertFalse(diamond_push_ready(state, True))
                candidates, suspended = collect_objective_candidates(
                    state, ledger=ledger, completed_advs={SMELTED, IRON_TOOLS},
                )
                self.assertEqual([candidate.goal_id for candidate in candidates], [expected])
                self.assertIn(
                    ("obtain_armor", "post_iron_core_priority"),
                    {(row.goal_id, row.missing_predicate) for row in suspended},
                )

    def test_funded_iron_armor_still_dispatches_when_not_ready_for_diamonds(self):
        for day in (True, False):
            with self.subTest(day=day):
                state = state_with(("iron_pickaxe", 200), day=day, hp=17, cooked=0, crafting_table=1,
                                   iron_ingot=11, shield=1, bucket=2, armor={
                                       "feet": "iron_boots", "head": "iron_helmet",
                                   })
                if not day:
                    state.set_status({**state.st, "time_of_day": 16000})
                planner = CampaignPlanner(strategy="rule")
                planner.rules.completed_advancements.update({SMELTED, IRON_TOOLS})
                choice = planner.select(state, [])
                self.assertEqual((choice.skill.name, choice.skill.args["item"]),
                                 ("craft_iron_gear", "iron_chestplate"), choice.reason)

    def test_night_without_local_table_still_replaces_lost_first_pick(self):
        state = state_with(day=False, iron_ingot=3, stick=2, oak_planks=4)
        state.set_status({**state.st, "time_of_day": 16000})
        planner = CampaignPlanner(strategy="rule")
        planner.rules.completed_advancements.update({SMELTED, IRON_TOOLS})
        choice = planner.select(state, [])
        self.assertIsNotNone(choice.skill, choice.reason)
        self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_iron_gear", "iron_pickaxe"))

    def test_diamond_armour_saves_for_the_next_piece_and_replaces_boots_after_death(self):
        advs = {"minecraft:story/shiny_gear"}
        for amount, armor, want in (
            (4, {}, "diamond_boots"),
            (7, {"feet": "diamond_boots"}, None),
            (8, {"feet": "diamond_boots"}, "diamond_chestplate"),
            (7, {"feet": "diamond_boots", "chest": "netherite_chestplate"}, "diamond_leggings"),
            (5, {"feet": "diamond_boots", "chest": "diamond_chestplate", "legs": "diamond_leggings"}, "diamond_helmet"),
        ):
            with self.subTest(amount=amount, want=want):
                state = state_with(("netherite_pickaxe", 200), diamond=amount, armor=armor)
                upgrade = next_core_gear_upgrade(state, advs)
                self.assertEqual(upgrade[1]["item"] if upgrade else None, want)

    def test_unarmored_mining_and_pick_prep_use_health_and_food_reserves(self):
        for hp, cooked, expected in ((14, 4, 1), (13.9, 4, 0.2), (14, 1, 1), (14, 0, 0.2), (20, 0, 1)):
            with self.subTest(hp=hp, cooked=cooked):
                state = state_with(hp=hp, cooked=cooked)
                for gid in ("mine_diamond", "prep_diamond_pickaxe", "shiny_gear", FULL_DIAMOND_ARMOR, "enter_the_nether"):
                    goal = GOAL_MAP[gid]
                    mult = survival_readiness_multiplier(goal, goal, state, {SMELTED})
                    self.assertEqual(mult, 0.2 if gid == "enter_the_nether" else expected)

    def test_diamond_survival_readiness_needs_reserve_or_high_health_and_food(self):
        for hp, food, apples, expected in (
            (20, 20, 0, True), (18, 17, 0, False), (17, 20, 0, False),
            (14, 10, 1, True), (14, 10, 0, False), (13, 20, 4, False),
        ):
            with self.subTest(hp=hp, food=food, apples=apples):
                state = state_with(hp=hp, cooked=0, apple=apples)
                state.set_status({**state.st, "food": food})
                self.assertIs(diamond_survival_ready(state, hp), expected)

    def test_ready_lava_outranks_mining_without_bypassing_night_route_checks(self):
        ids = ("iron_tools", "smelt_iron", "mine_diamond", "lava_bucket", "wax_on")
        ledger = tuple(GOAL_MAP[gid] for gid in ids)
        completed = {SMELTED, IRON_TOOLS}
        telemetry = {"mine_diamond": {"episodes": 3, "hits": 0}}
        for material, uses, day, in_shaft in (
            ("iron_pickaxe", 80, True, False),
            ("diamond_pickaxe", 80, False, True),
            ("iron_pickaxe", 79, True, False),
            ("iron_pickaxe", 80, False, False),
        ):
            with self.subTest(material=material, uses=uses, day=day, in_shaft=in_shaft):
                state = state_with((material, uses), day=day, bucket=2, honeycomb=1, oak_log=10, obsidian=10)
                memo = memo_for(state)
                memo.record_landmark("bee_nest", [8, 64, 4])
                see_lava(state)
                if in_shaft:
                    memo.set_mine_shaft((0, 76, 0), lowest_y=55, lowest_pos=(0, 55, 0))
                    state.set_status({**state.st, "pos": [0.5, 55, 0.5], "time_of_day": 16000})
                ranked = rank_actionable_goals(state, ledger, completed_advs=completed, telemetry=telemetry)
                self.assertEqual(ranked[0].step_goal.id, "lava_bucket")
                planner = CampaignPlanner(strategy="rule", ledger=ledger, telemetry=telemetry)
                planner.rules.completed_advancements.update(completed)
                self.assertEqual(planner.rule_objective(state).goal_id, "mine_diamond" if in_shaft else "lava_bucket")
                if day:
                    decision = planner.select(state, [])
                    self.assertEqual(decision.objective.goal_id, "lava_bucket")
                    self.assertEqual(decision.skill.name, "fill_lava_bucket")

    def test_local_quick_craft_prioritizes_boots_over_first_diamond_pickaxe(self):
        state = state_with(("iron_pickaxe", 200), cooked=0, diamond=4, stick=2,
                           crafting_table=1, iron_boots=1)
        planner = CampaignPlanner(strategy="rule")
        planner.rules.completed_advancements.update({SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond"})
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, "shiny_gear")
        self.assertEqual((decision.skill.name, decision.skill.args["item"]),
                         ("craft_diamond_gear", "diamond_boots"))

    def test_obsidian_then_portal_rank_before_unfunded_diamond_armor(self):
        ledger = tuple(GOAL_MAP[gid] for gid in (
            FULL_DIAMOND_ARMOR, "enter_the_nether", "form_obsidian", "shiny_gear",
            "prep_diamond_pickaxe", "mine_diamond", "smelt_iron",
        ))
        completed = {SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond", "minecraft:story/shiny_gear"}
        planner = CampaignPlanner(strategy="rule", ledger=ledger)
        planner.rules.completed_advancements.update(completed)
        for obsidian, first in ((0, "form_obsidian"), (10, "enter_the_nether")):
            with self.subTest(first=first):
                state = state_with(("diamond_pickaxe", 250), armor={"feet": "diamond_boots"},
                                   obsidian=obsidian, flint_and_steel=1, water_bucket=1)
                see_lava(state)
                ranked = rank_actionable_goals(state, ledger, completed_advs=completed)
                self.assertEqual(ranked[0].root_goal.id, first)
                self.assertNotIn(FULL_DIAMOND_ARMOR, {step.root_goal.id for step in ranked})
                self.assertEqual(planner.rule_objective(state).goal_id, first)

    def test_funded_full_armor_does_not_preempt_surface_score_after_obsidian_blocks(self):
        ledger = tuple(GOAL_MAP[gid] for gid in (
            FULL_DIAMOND_ARMOR, "form_obsidian", "mine_diamond", "shiny_gear",
            "prep_diamond_pickaxe", "trade",
        ))
        completed = {SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond", "minecraft:story/shiny_gear"}
        state = state_with(("diamond_pickaxe", 250), armor={"feet": "diamond_boots"},
                           diamond=8, crafting_table=1, water_bucket=1)
        state.set_status({**state.st, "pos": [0.5, 55, 0.5]})
        state.completed_advancements.update(completed)
        memo = memo_for(state)
        memo.set_mine_shaft((0, 64, 0), lowest_y=55, lowest_pos=(0, 55, 0))
        planner = CampaignPlanner(strategy="rule", ledger=ledger)
        planner.rules.completed_advancements.update(completed)
        planner.record_environment_block(
            make("mine_obsidian", {"count": 1}),
            EnvBlocked("无安全黑曜石来源", missing_predicate="safe_obsidian_source",
                       searched_volume="nearby", wake_on="chunk_moved"),
            state,
        )
        initial = planner.select(state, [])
        self.assertIsNone(initial.objective)
        self.assertNotEqual(initial.skill and initial.skill.name, "craft_diamond_gear")

        memo.record_landmark("village", (5, 64, 5))
        ranked = rank_actionable_goals(state, ledger, completed_advs=completed, suspended_goals={"form_obsidian"})
        self.assertEqual([step.root_goal.id for step in ranked], ["trade"])
        menu, _ = collect_objective_candidates(
            state, ledger=ledger, completed_advs=completed, environment_blocks=planner.rules._environment_blocks,
        )
        self.assertEqual([candidate.goal_id for candidate in menu], ["trade"])
        decision = planner.select(state, [])
        self.assertEqual(decision.objective.goal_id, "trade")
        self.assertEqual(decision.skill.name, "return_to_surface", decision.reason)

        planner.rules.completed_advancements.add("minecraft:adventure/trade")
        self.assertIsNone(planner.rule_objective(state))
        choice = planner.select(state, [])
        self.assertNotEqual(choice.skill and choice.skill.name, "craft_diamond_gear")

    def test_unfunded_full_armor_does_not_force_more_mining_in_a_night_tunnel(self):
        ledger = tuple(GOAL_MAP[gid] for gid in (
            FULL_DIAMOND_ARMOR, "mine_diamond", "shiny_gear", "prep_diamond_pickaxe", "trade",
        ))
        completed = {SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond", "minecraft:story/shiny_gear"}
        for template in (0, 1):
            with self.subTest(template=template):
                state = state_with(("diamond_pickaxe", 250), ("iron_pickaxe", 200), day=False,
                                   armor={"feet": "diamond_boots"}, shield=1, cobblestone=64,
                                   netherite_upgrade_smithing_template=template)
                state.set_status({**state.st, "pos": [0.5, 55, 0.5], "time_of_day": 16000})
                state.completed_advancements.update(completed)
                memo = memo_for(state)
                memo.set_mine_shaft((0, 64, 0), lowest_y=55, lowest_pos=(0, 55, 0))
                memo.record_landmark("village", (5, 64, 5))
                planner = CampaignPlanner(strategy="rule", ledger=ledger)
                planner.rules.completed_advancements.update(completed)

                decision = planner.select(state, [])
                self.assertEqual(decision.objective.goal_id, "trade")
                self.assertEqual(decision.idle_wake_on, "day", decision.reason)

    def test_core_upgrade_leaves_diamonds_for_scoring_unless_template_is_held(self):
        completed = {"minecraft:story/shiny_gear"}
        for template in (0, 1):
            with self.subTest(template=template):
                state = state_with(("diamond_pickaxe", 250), armor={"feet": "diamond_boots"},
                                   diamond=8, netherite_upgrade_smithing_template=template)
                upgrade = next_core_gear_upgrade(state, completed)
                if template:
                    self.assertEqual((upgrade[0], upgrade[1]), ("craft_diamond_gear", {"item": "diamond_chestplate"}))
                else:
                    self.assertIsNone(upgrade)

    def test_autonomous_mining_has_only_the_remaining_score_and_pick_quota(self):
        from mcagent.loop.policy import RulePlanner

        rules = RulePlanner()
        for used, enchant_done, stock, expected in (
            (300, False, 1, 2), (300, False, 2, None),
            (299, False, 4, 5), (299, False, 5, None),
            (299, True, 2, 3), (299, True, 3, None),
            (300, True, 0, None),
        ):
            with self.subTest(uses=used, enchanted=enchant_done, stock=stock):
                state = state_with(("diamond_pickaxe", used), diamond=stock)
                rules.completed_advancements = {"minecraft:story/shiny_gear"}
                if enchant_done:
                    rules.completed_advancements.add("minecraft:story/enchant_item")
                skill, _, _ = rules._diagnose_skill("mine_diamond", {"count": 8}, state)
                self.assertEqual(skill.args["count"] if skill else None, expected)
        rules.completed_advancements.clear()
        first, _, _ = rules._diagnose_skill("mine_diamond", {"count": 4}, state)
        self.assertEqual(first.args["count"], 4)

    def test_async_diamond_suggestion_cannot_bypass_optional_armor_quota(self):
        rules = CampaignPlanner().rules
        rules.completed_advancements.add("minecraft:story/shiny_gear")
        state = state_with(("diamond_pickaxe", 299), diamond=5, crafting_table=1)
        mine = PlanDecision(make("mine_diamond", {"count": 2}), "llm", "旧库存下的采钻建议")
        leggings = PlanDecision(make("craft_diamond_gear", {"item": "diamond_leggings"}), "llm", "补甲")
        self.assertIsNone(rules._gate_surface_dispatch(state, mine).skill)
        self.assertIsNone(rules._gate_surface_dispatch(state, leggings).skill)

    def test_full_armor_mines_then_crafts_each_slot_and_equips_owned_pieces(self):
        goal = GOAL_MAP[FULL_DIAMOND_ARMOR]
        planner = CampaignPlanner(strategy="rule", target_goal=goal.id)
        completed = planner.rules.completed_advancements
        completed.update({SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond", "minecraft:story/shiny_gear"})
        worn = {"feet": "diamond_boots"}
        for slot, item, cost in (("chest", "diamond_chestplate", 8), ("legs", "diamond_leggings", 7),
                                 ("head", "diamond_helmet", 5)):
            for diamonds, owned in ((cost - 1, False), (cost, False), (0, True)):
                with self.subTest(item=item, diamonds=diamonds, owned=owned):
                    state = state_with(("diamond_pickaxe", 250), armor=worn, diamond=diamonds,
                                       crafting_table=1, **({item: 1} if owned else {}))
                    state.set_status({**state.st, "pos": [0.5, -58, 0.5]})
                    self.assertEqual(planner.rule_objective(state).goal_id, goal.id)
                    skill, reason = planner.rules.for_objective(goal.id).expand_objective_skill(state)
                    self.assertIsNotNone(skill, reason)
                    if owned or diamonds >= cost:
                        self.assertEqual((skill.name, skill.args), ("craft_diamond_gear", {"item": item}))
                    else:
                        self.assertEqual((skill.name, skill.args), ("mine_diamond", {"count": cost}))
                    self.assertFalse(is_goal_achieved(goal, state, completed))
            worn[slot] = item
        self.assertTrue(is_goal_achieved(goal, state_with(("diamond_pickaxe", 250), armor=worn), completed))

    def test_ready_bucket_craft_precedes_diamond_departure(self):
        state = state_with(("iron_pickaxe", 100), ("iron_pickaxe", 200),
                           crafting_table=1, iron_ingot=3, oak_log=10, shield=1)
        see_lava(state)
        ledger = tuple(GOAL_MAP[gid] for gid in ("iron_tools", "smelt_iron", "lava_bucket", "mine_diamond"))
        for strategy in ("legacy", "rule"):
            with self.subTest(strategy=strategy):
                planner = CampaignPlanner(strategy=strategy, ledger=ledger)
                planner.rules.completed_advancements.update({SMELTED, IRON_TOOLS})
                decision = planner.select(state, [])
                self.assertEqual((decision.skill.name, decision.skill.args),
                                 ("craft_iron_gear", {"item": "bucket", "reinforce": False}))

    def test_sealed_mine_prioritizes_iron_for_lava_over_optional_enchant_diamond(self):
        ledger = tuple(GOAL_MAP[gid] for gid in
                       ("smelt_iron", "iron_tools", "mine_diamond", "lava_bucket", "enchant_item"))
        for stock, lava_done, shiny_done, expected, count, work_for in (
            ({}, False, True, "smelt_iron", 2, "lava_bucket"),
            ({"iron_ingot": 0, "raw_iron": 1, "water_bucket": 1}, False, True, "smelt_iron", 3, "lava_bucket"),
            ({"bucket": 1}, False, True, "mine_diamond", 2, None),
            ({}, True, True, "mine_diamond", 2, None),
            ({"raw_iron": 2, "furnace": 1, "coal": 1}, False, True, "smelt_shelter_iron", None, None),
            ({"raw_iron_block": 1}, False, True, "mine_diamond", 2, None),
            ({"iron_ingot": 3}, False, True, "craft_iron_gear", None, None),
            ({}, False, False, "mine_diamond", 4, None),
        ):
            with self.subTest(stock=stock, lava_done=lava_done, shiny_done=shiny_done):
                world = MaterialsMine(**{"diamond": 1, "iron_ingot": 1, "crafting_table": 1, "shield": 1, **stock})
                ex, state = world.underground_session()
                drive(seal_mine(ex, state, state.st), ex)
                state.set_inventory({**state.inventory, "armor": {"feet": {"name": "diamond_boots"}}})
                planner = RulePlanner(ledger=ledger)
                planner.completed_advancements.update({SMELTED, IRON_TOOLS, "minecraft:story/mine_diamond"})
                if shiny_done:
                    planner.completed_advancements.add("minecraft:story/shiny_gear")
                if lava_done:
                    planner.completed_advancements.add("minecraft:story/lava_bucket")

                decision = planner.choose(state)
                self.assertIsNotNone(decision.skill, decision.reason)
                self.assertEqual(decision.skill.name, expected, decision.reason)
                if count is not None:
                    self.assertEqual(decision.skill.args["count"], count)
                if expected == "craft_iron_gear":
                    self.assertEqual(decision.skill.args["item"], "bucket")
                if work_for is not None:
                    self.assertEqual(decision.goal_work_for, work_for)

    def test_ready_shore_fishing_passes_strategy_and_dispatch_during_diamond_push(self):
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "mine_diamond", "lava_bucket", "tactical_fishing"))
        completed = {SMELTED, IRON_TOOLS}
        for picks, gear in (
            ((("iron_pickaxe", 250),), {"bucket": 1}),
            ((("iron_pickaxe", 250),), {"iron_ingot": 6, "crafting_table": 1}),
            ((("iron_pickaxe", 250), ("iron_pickaxe", 120)), {"iron_ingot": 3, "crafting_table": 1}),
        ):
            for strategy in ("legacy", "rule"):
                with self.subTest(gear=gear, strategy=strategy):
                    state = state_with(*picks, **gear)
                    see_fish(state)
                    see_lava(state, pos=(65, 64, 1))  # Known lava outside the 64-block surface opportunity.
                    eligible, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
                    self.assertEqual({c.goal_id: c.prereqs_met for c in eligible}, {
                        "tactical_fishing": True, "mine_diamond": True,
                    })
                    planner = CampaignPlanner(strategy=strategy, ledger=ledger)
                    planner.rules.completed_advancements.update(completed)
                    self.assertEqual(planner.rule_objective(state).goal_id, "tactical_fishing")
                    skill, reason = planner.rules.for_objective("tactical_fishing").expand_objective_skill(state)
                    self.assertIsNotNone(skill, reason)
                    self.assertEqual((skill.name, skill.args), ("catch_aquatic_mob", {"target": "fish", "radius": 20}))
                    if ingots := gear.get("iron_ingot"):
                        decision = planner.select(state, [])
                        self.assertEqual((decision.skill.name, decision.skill.args.get("item")),
                                         ("craft_iron_gear", "bucket"), decision.reason)
                        # Apply the funded bucket crafts before checking fishing dispatch.
                        stocked = state_with(*picks, bucket=ingots // 3, crafting_table=1)
                        state.set_inventory(stocked.inventory)
                    decision = planner.select(state, [])
                    self.assertEqual(decision.skill.name, "catch_aquatic_mob", decision.reason)

    def test_shore_fishing_waits_for_live_nearby_fish_safe_stance_and_pick_budget(self):
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "mine_diamond", "tactical_fishing"))
        for label, state, fish in (
            ("not seen", state_with(("iron_pickaxe", 250), bucket=1), None),
            ("too far", state_with(("iron_pickaxe", 250), bucket=1), {"distance": 20.01}),
            ("dead", state_with(("iron_pickaxe", 250), bucket=1), {"health": 0}),
            ("no pick", state_with(("stone_pickaxe", 100), iron_ingot=9, crafting_table=1), {}),
            ("spare reserved", state_with(("iron_pickaxe", 250), iron_ingot=5, crafting_table=1), {}),
            ("no table", state_with(("iron_pickaxe", 250), iron_ingot=6), {}),
            ("night", state_with(("iron_pickaxe", 250), day=False, bucket=1), {}),
            ("submerged", state_with(("iron_pickaxe", 250), bucket=1), {}),
        ):
            with self.subTest(label=label):
                if label == "submerged":
                    state.set_status({**state.st, "on_ground": False, "in_water": True, "submerged": True})
                elif label == "mine":
                    memo_for(state).set_mine_shaft((0, 80, 0), lowest_y=64, lowest_pos=(0, 64, 0))
                if fish is not None:
                    see_fish(state, **fish)
                completed = {SMELTED, IRON_TOOLS}
                menu, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
                self.assertNotIn("tactical_fishing", {candidate.goal_id for candidate in menu})
                ranked = rank_actionable_goals(state, ledger, completed_advs=completed)
                self.assertNotIn("tactical_fishing", {step.root_goal.id for step in ranked})

    def test_shore_fishing_accepts_a_wounded_mine_bank_on_a_clear_day(self):
        """C-1561：矿道里的白天岸边、八点生命都算安全，只是不再按六格清场挡下。"""
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "mine_diamond", "tactical_fishing"))
        completed = {SMELTED, IRON_TOOLS}
        for label, state in (
            ("wounded", state_with(("iron_pickaxe", 250), hp=7.9, bucket=1)),
            ("mine", state_with(("iron_pickaxe", 250), bucket=1)),
        ):
            with self.subTest(label=label):
                if label == "mine":
                    memo_for(state).set_mine_shaft((0, 80, 0), lowest_y=64, lowest_pos=(0, 64, 0))
                see_fish(state)
                menu, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
                self.assertIn("tactical_fishing", {candidate.goal_id for candidate in menu})

    def test_first_diamond_gate_keeps_pick_restoration_separate(self):
        state = state_with(("stone_pickaxe", 120), raw_iron=6, furnace=1, coal=2, stick=4)
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "iron_tools", "mine_diamond", "shiny_gear"))
        for diamonds, expected in ((0, "smelt_iron"), (2, "smelt_iron"), (4, "craft_diamond_gear")):
            with self.subTest(diamonds=diamonds, expected=expected):
                state.set_inventory({"items": [i for i in state.inventory["items"] if i["name"] != "diamond"]
                                     + [{"name": "diamond", "count": diamonds}]})
                completed = {SMELTED, IRON_TOOLS}
                candidates, _ = collect_objective_candidates(state, ledger=ledger, completed_advs=completed)
                ids = {c.goal_id for c in candidates}
                self.assertNotIn("mine_diamond", ids)
                self.assertEqual("iron_tools" in ids, diamonds < 4)
                self.assertEqual("shiny_gear" in ids, diamonds > 0)
                valid, _ = validate_objective({"goal_id": "shiny_gear"}, state, ledger=ledger, completed_advs=completed)
                self.assertEqual(valid, diamonds > 0)
                planner = CampaignPlanner(strategy="rule", ledger=ledger)
                planner.rules.completed_advancements.update(completed)
                skill, _ = planner.rules.for_objective("shiny_gear").expand_objective_skill(state)
                self.assertEqual(skill.name if skill else None, expected)
                if expected == "smelt_iron":
                    self.assertEqual(skill.args["count"], 3)

    def test_lava_requires_a_local_dimension_source_and_first_pick_before_crafting_bucket(self):
        ledger = (GOAL_MAP["lava_bucket"],)
        for evidence, has_bucket, has_pick, allowed in (
            ("none", True, True, False), ("flow", True, True, False), ("other_dimension", True, True, False),
            ("source", True, False, True), ("source", False, False, False), ("source", False, True, True),
        ):
            with self.subTest(evidence=evidence, has_bucket=has_bucket, has_pick=has_pick):
                picks = [("iron_pickaxe", 110)] if has_pick else []
                state = state_with(*picks, bucket=int(has_bucket), iron_ingot=3, crafting_table=1)
                if evidence != "none":
                    see_lava(state, level=3 if evidence == "flow" else 0,
                             dimension="the_nether" if evidence == "other_dimension" else "overworld")
                candidates, _ = collect_objective_candidates(state, ledger=ledger, completed_advs={SMELTED})
                self.assertEqual("lava_bucket" in {c.goal_id for c in candidates}, allowed)
                self.assertEqual(validate_objective({"goal_id": "lava_bucket"}, state, ledger=ledger)[0], allowed)

    def test_roadside_scan_unlocks_lava_when_it_observes_a_source(self):
        class World(GridWorld):
            level = 4

            def find_blocks(self, *, types, **kwargs):
                return {"blocks": [
                    {"name": "lava", "pos": [3, 64, 1], "properties": {"level": self.level}},
                ] if "lava" in types else []}

        world = World(items={"bucket": 1})
        world.st.update(dimension="overworld", is_day=True)
        ex, state = world.session()
        planner = CampaignPlanner(ledger=(GOAL_MAP["lava_bucket"],))
        loop = MainLoop(world, state, ex, planner, config=LoopConfig(enable_monitor=False), log=lambda *_: None)
        loop._maybe_roadside_scan(force=True)
        self.assertIsNone(planner.rule_objective(state))
        world.level = 0
        loop._maybe_roadside_scan(force=True)
        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")

    def test_goal_stop_loss_uses_actual_attempt_duration_and_expires_at_300s(self):
        # Use the engine's EnvBlocked path, with a short ordinary cooldown between attempts.
        lava = GOAL_MAP["lava_bucket"]
        other = replace(lava, id="another_lava_goal")
        now = 0.0

        class World(GridWorld):
            def wait_ready(self, timeout=120):
                return self.status()

        world = World(items={"bucket": 2, "iron_pickaxe": 1}, pos=(0.5, 64, 0.5),
                      blocks={(0, 63, 0): "stone"})
        world.st["dimension"] = "overworld"
        state = State()
        durations = iter((0.05, 2.0, 0.05, 0.05))
        # Distinct local causes share the goal-level environment budget, not the same-cause brake.
        reasons = iter(("unreachable bank", "no visible source", "unsafe floor", "blocked exit"))
        selected = []

        class Planner(CampaignPlanner):
            def select(self, state, recent_failures):
                nonlocal now
                now += 0.02
                see_lava(state)
                if len(selected) == 4:
                    return PlanDecision(None, "idle", "done", stop_episode=True)
                obj = self.rule_objective(state)
                selected.append(obj.goal_id)
                skill, _ = self.rules.for_objective(obj.goal_id).expand_objective_skill(state)
                self.rules._last_selected_goal_id = obj.goal_id
                return PlanDecision(skill, "rule", "try", objective=obj)

        def fail_fast(skill, ex, state):
            nonlocal now
            now += next(durations)
            raise EnvBlocked(next(reasons), missing_predicate="lava_source", searched_volume="local",
                             wake_on="cooldown", retry_after_s=0.01)
            yield  # pragma: no cover

        planner = Planner(strategy="rule", ledger=(lava, other), clock=lambda: now)
        planner.rules.completed_advancements.add(SMELTED)
        with patch.object(type(make("fill_lava_bucket")), "run", fail_fast):
            MainLoop(world, state, CountingExecutor(world, state), planner,
                     config=LoopConfig(enable_monitor=False, enable_roadside_scan=False),
                     clock=lambda: now, log=lambda *_: None, sleep=lambda _: None).run()
        self.assertEqual(selected, [lava.id] * 4)
        deadline = now - 0.02 + 300
        for ts, expected in ((deadline - 0.01, other.id), (deadline, lava.id)):
            now = ts
            self.assertEqual(planner.rule_objective(state).goal_id, expected)
            self.assertEqual(validate_objective({"goal_id": lava.id}, state, ledger=(lava, other),
                                                environment_blocks=planner.rules._environment_blocks)[0],
                             expected == lava.id)
