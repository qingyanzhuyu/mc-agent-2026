"""T1 goal, material, and dispatch integration checks using offline fixtures."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.loop.draft_scores import ADVANCEMENT_SCORES_V2
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP, GOALS, is_goal_achieved, is_prereq_satisfied, resolve_active_goals
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.runtime import State
from mcagent.skills import base
from mcagent.skills import REGISTRY, bind_args, make
from mcagent.skills.recipes import crafting_table_unavailable
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for
try:
    from test_enchant import EnchantWorld
    from test_loop_soak import RichGridWorld
    from test_nether import NetherWorld
except ModuleNotFoundError:
    from tests.test_enchant import EnchantWorld
    from tests.test_loop_soak import RichGridWorld
    from tests.test_nether import NetherWorld


def stock(state, **items):
    state.set_inventory({"items": [{"name": name, "count": count} for name, count in items.items()]})


def make_goal(goal_id):
    spec = GOAL_MAP[goal_id]
    return make(spec.skill, spec.args_dict)


def plan(skill, state):
    return type(skill).material_plan(skill.args, state)


class LedgerContractTests(unittest.TestCase):
    def test_every_main_and_fallback_skill_registered_and_bindable_including_drafts(self):
        root = Path(__file__).resolve().parents[2]
        for goal in (row for row in GOALS if row.tier in {"T0_PREP", "T1"}):
            bindings = [(goal.skill, goal.skill_args)] + [(name, args) for _, name, args in goal.gather_fallbacks]
            for name, args in bindings:
                with self.subTest(goal=goal.id, skill=name, args=args):
                    self.assertIn(name, REGISTRY)
                    self.assertEqual(bind_args(REGISTRY[name], dict(args))[1], [])
            for path in goal.editable_files:
                self.assertTrue((root / path).is_file(), (goal.id, path))

    def test_every_t1_goal_resolves_exact_prerequisite_closure_regardless_of_stage(self):
        def closure(goal_id):
            return {goal_id}.union(*(closure(child) for child in GOAL_MAP[goal_id].prereq_goals))

        for goal in (row for row in GOALS if row.tier == "T1"):
            with self.subTest(goal=goal.id):
                resolved = resolve_active_goals(GOALS, target_goal=goal.id)
                expected = closure(goal.id)
                if goal.id == "obtain_armor":
                    expected |= closure("iron_tools")
                self.assertEqual({row.id for row in resolved}, expected)
                self.assertEqual(len(resolved), len(expected))

    def test_focused_armor_only_requires_pickaxe_after_historical_loss(self):
        armor = GOAL_MAP["obtain_armor"]
        self.assertNotIn("iron_tools", armor.prereq_goals)
        state = State()
        stock(state, iron_ingot=4)
        self.assertEqual(armor.active_prereqs(state), ())

        state.completed_advancements.add("minecraft:story/iron_tools")
        self.assertEqual(armor.active_prereqs(state), ("iron_tools",))
        focused_ids = {row.id for row in resolve_active_goals(GOALS, target_goal=armor.id)}
        self.assertIn("iron_tools", focused_ids)
        self.assertEqual(
            {row.id for row in resolve_active_goals(GOALS, target_goal=armor.id, state=state)},
            focused_ids,
        )

        stock(state, iron_pickaxe=1, iron_ingot=4)
        self.assertEqual(armor.active_prereqs(state), ())
        self.assertEqual(
            {row.id for row in resolve_active_goals(GOALS, target_goal=armor.id, state=state)},
            {armor.id},
        )

    def test_t1_scoring_and_candidate_limit(self):
        t1 = [goal for goal in GOALS if goal.tier == "T1" and goal.score > 0]
        self.assertEqual((len(t1), sum(goal.score for goal in t1)), (20, 275))
        self.assertEqual(len({goal.done_advancements[0] for goal in t1}), 20)
        for goal in t1:
            self.assertEqual(ADVANCEMENT_SCORES_V2[goal.done_advancements[0]], goal.score, goal.id)
        self.assertLessEqual(len([g for g in GOALS if g.stage == "candidate"]), 1)

    def test_iron_score_is_exact_but_higher_tier_can_unlock_downstream(self):
        state = State()
        stock(state, diamond_pickaxe=1)
        goal = GOAL_MAP["iron_tools"]
        self.assertFalse(is_goal_achieved(goal, state))
        self.assertTrue(is_prereq_satisfied(goal, state))

    def test_iron_chain_converts_wood_instead_of_repeating_wood_gather(self):
        for sticks in (0, 1):
            with self.subTest(sticks=sticks), patch.dict(base._COOLDOWN, clear=True):
                world = RichGridWorld(items={"iron_ingot": 3, "oak_log": 2, "stick": sticks})
                world.st.update(is_day=True, time_of_day=1000, dimension="overworld")
                ex, state = world.session()
                planner = CampaignPlanner(target_goal="iron_tools")
                planner.rules.completed_advancements.add("minecraft:story/smelt_iron")
                action = planner.select(state, []).skill
                self.assertEqual((action.name, action.args["item"]), ("craft_gear", "stick"))
                drive(action, ex, state)
                self.assertEqual(state.count("stick"), sticks + 4)
                next_skill = planner.select(state, []).skill
                self.assertEqual((next_skill.name, next_skill.args["item"]), ("craft_iron_gear", "iron_pickaxe"))

    def test_iron_chain_makes_payable_table_after_confirmed_workbench_failure(self):
        world = RichGridWorld(items={"iron_ingot": 3, "stick": 2, "oak_planks": 4})
        world.st.update(is_day=True, time_of_day=1000, dimension="overworld")
        ex, state = world.session()
        with patch.dict(base._COOLDOWN, clear=True):
            planner = RulePlanner(target_goal="iron_tools")
            planner.completed_advancements.add("minecraft:story/smelt_iron")
            pick = make_goal("iron_tools")
            planner.record_environment_block(pick, crafting_table_unavailable(supplies_can_wake=True), state)
            for rules in (planner, planner.for_objective("iron_tools")):
                skill, reason = rules.expand_objective_skill(state)
                self.assertEqual((skill.name, skill.args["item"]), ("craft_gear", "crafting_table"), reason)
            choice = planner.choose(state)
            self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_gear", "crafting_table"))
            drive(choice.skill, ex, state)
            self.assertEqual(state.count("crafting_table"), 1)
            choice = planner.choose(state)
            self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_iron_gear", "iron_pickaxe"))

    def test_first_pick_stops_dry_scouts_across_chunks_but_does_not_hold_local_work(self):
        now = 0.0
        world = RichGridWorld(items={"iron_ingot": 3, "stone_pickaxe": 1, "stick": 1})
        world.st.update(is_day=True, time_of_day=1000, dimension="overworld")
        _, state = world.session()
        registry = {name: REGISTRY[name] for name in ("craft_gear", "craft_iron_gear", "scout_island")}
        with patch.dict(base._COOLDOWN, clear=True):
            planner = RulePlanner(registry=registry, gate_first_iron=True, clock=lambda: now)
            planner.completed_advancements.add("minecraft:story/smelt_iron")

            def scout_rounds():
                for _ in range(5):
                    choice = planner.choose(state)
                    self.assertEqual(choice.skill.name, "scout_island")
                    self.assertIn("木棍不足（1/2）", choice.reason)
                    world.st["pos"][0] += 16
                    state.set_status(world.status())

            scout_rounds()
            choice = planner.choose(state)
            self.assertIsNone(choice.skill)
            self.assertEqual((choice.blocked_goal_id, choice.cooldown_remaining_s), ("iron_tools", 60.0))
            now = 59.0
            self.assertIsNone(planner.choose(state).skill)
            now = 60.0
            self.assertEqual(planner.choose(state).skill.name, "scout_island")
            self.assertIsNone(planner.choose(state).skill)
            memo_for(state).record_landmark("village", world.st["pos"])
            scout_rounds()
            self.assertIsNone(planner.choose(state).skill)
            world.items["oak_log"] = 2
            state.set_inventory(world.inventory())
            choice = planner.choose(state)
            self.assertEqual((choice.skill.name, choice.skill.args["item"]), ("craft_gear", "stick"))


class ReservationIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.planner = CampaignPlanner()
        self.book = self.planner.reservations
        self.state = State()
        self.state.set_status({"ready": True, "alive": True, "dimension": "overworld"})

    def test_iron_tools_and_armor_compete_on_same_book_without_partial_claim(self):
        pick, boots = (make_goal(gid) for gid in ("iron_tools", "obtain_armor"))
        stock(self.state, iron_ingot=6, stick=2)
        self.assertIs(self.planner.rules.reservations,
                      self.planner.rules.for_objective("iron_tools").reservations)
        self.assertTrue(self.book.reserve_plan(self.state, "pick", plan(pick, self.state), for_pick=True))
        before = self.book.entries
        self.assertFalse(self.book.reserve_plan(self.state, "boots", plan(boots, self.state)))
        self.assertEqual(self.book.entries, before)
        stock(self.state, iron_ingot=7, stick=2)
        self.assertTrue(self.book.reserve_plan(self.state, "boots", plan(boots, self.state)))
        self.assertEqual(self.book.available(self.state, "iron_ingot"), 0)

    def test_one_bucket_moves_from_lava_to_water_use_only_after_settlement(self):
        lava = make_goal("lava_bucket")
        water = make_goal("form_obsidian")
        world = NetherWorld(items={"bucket": 1, "diamond_pickaxe": 1})
        _, state = world.session()
        self.assertEqual(plan(lava, state), (("bucket", 1, "borrow"),))
        self.assertTrue(self.book.reserve_plan(state, "lava", plan(lava, state)))
        world.items = {"lava_bucket": 1, "diamond_pickaxe": 1}
        state.set_inventory(world.inventory())
        self.assertEqual(self.book.available(state, "lava_bucket"), 0)
        world.items = {"bucket": 1, "diamond_pickaxe": 1}
        state.set_inventory(world.inventory())
        water_plan = plan(water, state)
        self.assertIn(("bucket", 1, "borrow"), water_plan)
        self.assertFalse(self.book.reserve_plan(state, "water", water_plan))
        self.assertFalse(any(row.consumer == "water" for row in self.book.entries))
        self.book.release("lava")
        self.assertTrue(self.book.reserve_plan(state, "water", water_plan))
        world.items = {"water_bucket": 1, "diamond_pickaxe": 1}
        state.set_inventory(world.inventory())
        self.assertEqual(self.book.available(state, "water_bucket"), 0)

    def test_boots_pickaxe_and_enchanting_table_need_nine_diamonds(self):
        boots, pick, enchant = (make_goal(gid) for gid in ("shiny_gear", "prep_diamond_pickaxe", "enchant_item"))
        other = {"iron_pickaxe": 1, "lapis_lazuli": 1, "obsidian": 4, "book": 1, "stick": 2}
        world = EnchantWorld(items={**other, "diamond": 8}, at_table=False)
        _, state = world.session()
        self.assertTrue(self.book.reserve_plan(state, "boots", plan(boots, state)))
        self.assertTrue(self.book.reserve_plan(state, "pick", plan(pick, state), for_pick=True))
        self.assertIn(("diamond", 2, "consume"), plan(enchant, state))
        self.assertFalse(self.book.reserve_plan(state, "enchant", plan(enchant, state)))
        world.items["diamond"] = 9
        state.set_inventory(world.inventory())
        self.assertTrue(self.book.reserve_plan(state, "enchant", plan(enchant, state)))
        self.assertEqual(self.book.available(state, "diamond"), 0)

    def test_seed_claims_cover_one_plant_and_two_chicken_feedings(self):
        plant, breed = (make_goal(gid) for gid in ("plant_seed", "breed_an_animal"))
        stock(self.state, wheat_seeds=2)
        self.assertTrue(self.book.reserve_plan(self.state, "plant", plan(plant, self.state)))
        self.assertFalse(self.book.reserve_plan(self.state, "breed", plan(breed, self.state)))
        stock(self.state, wheat_seeds=3)
        self.assertTrue(self.book.reserve_plan(self.state, "breed", plan(breed, self.state)))
        self.assertEqual(self.book.available(self.state, "wheat_seeds"), 0)

    def test_real_focus_dispatch_observes_contention_then_releases_when_finished(self):
        planner = CampaignPlanner(mode="focus", focus_skill="craft_iron_gear", focus_args={"item": "iron_boots"})
        stock(self.state, iron_ingot=6, iron_pickaxe=2, bucket=2, shield=1)
        self.assertTrue(planner.reservations.reserve(self.state, "pick", "iron_ingot", 3))
        self.assertIsNone(planner.select(self.state, []).skill)
        planner.reservations.release("pick")
        self.assertEqual(planner.select(self.state, []).skill.name, "craft_iron_gear")
        self.assertEqual(planner.reservations.available(self.state, "iron_ingot"), 2)
        planner.record_skill_outcome("craft_iron_gear", ok=False)
        self.assertEqual(planner.reservations.available(self.state, "iron_ingot"), 6)

    def test_dimension_change_discards_old_reservations_only_after_refresh(self):
        stock(self.state, iron_ingot=7)
        self.assertTrue(self.book.reserve(self.state, "prior", "iron_ingot", 4))
        self.state.set_status({"ready": True, "alive": True, "dimension": "nether"})
        self.state.invalidate_inventory()
        self.planner.select(self.state, [])
        self.assertTrue(self.book.stale)
        self.assertEqual(len(self.book.entries), 1)
        stock(self.state, iron_ingot=7)
        self.planner.select(self.state, [])
        self.assertFalse(self.book.stale)
        self.assertEqual(self.book.entries, ())

    def test_main_loop_budget_interrupt_releases_active_claim(self):
        class World(ScriptedWorld):
            def wait_ready(self, timeout=120):
                return self.status()

        planner = CampaignPlanner(mode="focus", focus_skill="craft_iron_gear", focus_args={"item": "flint_and_steel"})
        world = World(items={"iron_ingot": 4, "flint": 1})

        def craft(world, *, item, count, **_):
            self.assertEqual({row.item for row in planner.reservations.entries}, {"iron_ingot", "flint"})
            self.assertEqual((item, count), ("flint_and_steel", 1))
            world.items = {item: 1, "iron_ingot": 3}
            return {"item": item}

        world.queue("craft", craft)
        ex, state = world.session()
        loop = MainLoop(world, state, ex, planner, log=lambda *_: None,
                        config=LoopConfig(mode="focus", max_steps=1, enable_monitor=False, enable_roadside_scan=False))
        self.assertEqual(loop.run().stop_reason, "max_steps_reached")
        self.assertEqual(planner.reservations.entries, ())
