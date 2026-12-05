"""Post-diamond landmark trips through the live strategic menu and rule dispatch."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP
from mcagent.planner.objective import resolve_objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import base as skill_base
from mcagent.skills.base import rec
from mcagent.skills.landmark_nav import _cool_landmark_route
from mcagent.skills.nether import MineObsidian
from mcagent.skills.t2_overworld import HarvestHoneyAndWax
from mcagent.skills.testing import CountingExecutor, drive
from mcagent.skills.world_memo import memo_for
from test_deep_dark import MiningWorld, Y
from test_loop_soak import RichGridWorld


HONEY = "safely_harvest_honey"
OBSIDIAN = "form_obsidian"
ARMOR = "full_diamond_armor"
DIAMOND = "minecraft:story/mine_diamond"


class SideQuestTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        skill_base._COOLDOWN.clear()
        self.addCleanup(skill_base._COOLDOWN.clear)
        self.now = 100.0
        self.state = State()
        self.state.set_status(dict(ready=True, alive=True, dimension="overworld", pos=[0.5, 64, 0.5],
                                   health=20, food=20, armor_points=9, on_ground=True, is_day=True))
        self.stock(diamond_pickaxe=1, diamond=8)
        self.advs = {DIAMOND, "minecraft:story/iron_tools", "minecraft:story/smelt_iron",
                     "minecraft:story/shiny_gear"}
        memo = memo_for(self.state)
        memo.record_landmark("bee_nest", (120, 64, 0))
        memo.record_seen("obsidian", "obsidian", (8, 64, 0))

    def stock(self, **items):
        inventory = dict(iron_pickaxe=1, glass_bottle=1, campfire=1, water_bucket=1, shield=1,
                         cooked_beef=12, crafting_table=1, oak_log=8, stick=16)
        self.state.set_inventory({
            "items": [{"name": k, "count": v} for k, v in (inventory | items).items() if v],
            "armor": {"feet": {"name": "diamond_boots", "count": 1}},
        })

    def planner(self, *goals, match_seconds=0):
        ledger = tuple(GOAL_MAP[g] if isinstance(g, str) else g for g in goals)
        planner = CampaignPlanner(ledger=ledger, max_seconds=match_seconds, clock=lambda: self.now)
        planner.rules.completed_advancements.update(self.advs)
        return planner

    def cool_obsidian(self, planner):
        for key in planner.rules._goal_cooldown_keys(OBSIDIAN, self.state):
            skill_base._COOLDOWN[key] = float("inf")

    def dispatch_wax_after_obsidian_miss(self, planner, *, predicate="safe_obsidian_source"):
        core = planner.select(self.state, [])
        self.assertEqual(core.objective.goal_id, OBSIDIAN)
        self.assertEqual(core.skill.name, "mine_obsidian")
        planner.record_environment_block(core.skill, EnvBlocked(
            "附近没有安全黑曜石来源", missing_predicate=predicate,
            searched_volume="露面黑曜石和岩浆源", wake_on="chunk_moved",
        ), self.state)
        wax = planner.select(self.state, [])
        self.assertEqual(wax.objective.goal_id, "wax_on")
        self.assertEqual(wax.skill.name, "harvest_honey_wax")
        return wax

    def move(self, x, z):
        self.state.set_status({**self.state.st, "pos": [x, 64, z]})

    def start_repeated_obsidian_miss_trip(self, *, second_predicate="safe_obsidian_source"):
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, water_bucket=0)
        planner = self.planner(OBSIDIAN, "wax_on")
        self.dispatch_wax_after_obsidian_miss(planner)
        self.move(24.5, 0.5)
        self.now += 20
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, water_bucket=1)
        return planner, self.dispatch_wax_after_obsidian_miss(planner, predicate=second_predicate)

    def test_far_honey_enters_menu_and_is_dispatched_while_obsidian_cools(self):
        planner = self.planner(OBSIDIAN, HONEY)
        self.cool_obsidian(planner)
        menu = planner._strategy.build_context(self.state).eligible_goals
        honey, = (c for c in menu if c.goal_id == HONEY)
        self.assertAlmostEqual(honey.marginal_roi, 15 * 0.75 / (140 + 120 / 4), places=6)
        decision = planner.select(self.state, [])
        self.assertEqual(decision.objective.goal_id, HONEY)
        self.assertEqual(decision.skill.name, "harvest_honey_wax")
        self.assertEqual(decision.objective.budget_s, GOAL_MAP[HONEY].budget_s)

    def test_faster_core_step_keeps_honey_out_of_menu_and_model_choice(self):
        planner = self.planner(OBSIDIAN, HONEY)
        self.assertNotIn(HONEY, {c.goal_id for c in planner._strategy.build_context(self.state).eligible_goals})
        self.assertEqual(planner.rule_objective(self.state).goal_id, OBSIDIAN)
        choice, _ = resolve_objective({"goal_id": HONEY}, self.state, ledger=planner.rules.ledger,
                                      completed_advs=self.advs)
        self.assertIsNone(choice)

    def test_silk_nest_does_not_start_enchant_chain_without_silk_tool(self):
        # Holding the materials for a generic enchant is not holding Silk Touch.
        self.stock(diamond_pickaxe=1, diamond=3, obsidian=4, lapis_lazuli=3, book=1, enchanting_table=1)
        planner = self.planner("silk_touch_nest", "enchant_item", HONEY)
        ctx = planner._strategy.build_context(self.state)
        self.assertNotIn("silk_touch_nest", {c.goal_id for c in ctx.eligible_goals})
        self.assertTrue(any(s.goal_id == "silk_touch_nest" and "精准采集" in s.message
                            for s in ctx.suspended_goals))

    def test_landmark_trip_does_not_expand_missing_diamond_pick(self):
        self.stock(diamond=3, leather_boots=1)
        snow = replace(GOAL_MAP["walk_on_powder_snow_with_leather_boots"], prereq_goals=("prep_diamond_pickaxe",))
        memo_for(self.state).record_landmark("powder_snow", (16, 64, 0))
        planner = self.planner(snow, "prep_diamond_pickaxe", HONEY)
        ctx = planner._strategy.build_context(self.state)
        self.assertNotIn(snow.id, {c.goal_id for c in ctx.eligible_goals})
        self.assertEqual(planner.rule_objective(self.state).goal_id, HONEY)

    def test_warm_ruin_route_cooldown_blocks_all_brush_objectives(self):
        self.stock(diamond_pickaxe=1, brush=1, shears=1)
        st = {**self.state.st, "effects": [{"name": "water_breathing", "duration_s": 180}]}
        memo = memo_for(self.state)
        ruin = (40, 50, 0)
        for kind in ("archaeology", "warm_ocean_ruins"):
            memo.record_landmark(kind, ruin)
        memo.record_landmark("warm_ocean", (32, 64, 0))
        brush_goals = {"salvage_sherd", "obtain_sniffer_egg", "feed_snifflet",
                       "craft_decorated_pot_using_only_sherds"}
        planner = self.planner(OBSIDIAN, HONEY, *sorted(brush_goals))
        self.cool_obsidian(planner)

        def menu():
            return {c.goal_id for c in planner._strategy.build_context(self.state).eligible_goals}

        self.assertFalse(menu() & brush_goals)  # Underwater travel is not ready without breathing.
        self.state.set_status(st)
        with patch.object(memo, "_clock", lambda: self.now):
            self.assertIn("obtain_sniffer_egg", menu())
            decision = planner.select(self.state, [])
            self.assertIn(decision.objective.goal_id, brush_goals)
            err = _cool_landmark_route(self.state, st, ruin, "overworld", "archaeology|warm_ocean_ruins")
            planner.record_environment_block(decision.skill, err, self.state)
            self.assertFalse(menu() & brush_goals)
            self.assertEqual(planner.select(self.state, []).objective.goal_id, HONEY)
            self.state.set_status({**st, "pos": [16.5, 64, 0.5]})
            self.assertFalse(menu() & brush_goals)  # The cooled anchor still vetoes a different origin chunk.
            self.state.set_status(st)
            self.now += 119
            self.assertFalse(menu() & brush_goals)
            self.now += 1
            self.assertIn("obtain_sniffer_egg", menu())

    def test_dry_suspicious_sand_fingerprint_does_not_require_water_breathing(self):
        self.stock(diamond_pickaxe=1, brush=1)
        for kind in ("archaeology", "warm_ocean_ruins"):
            memo_for(self.state).record_landmark(kind, (60, 65, 0))
        planner = self.planner("salvage_sherd")
        self.assertEqual(planner.select(self.state, []).skill.name, "brush_archaeology")

    def test_wax_off_roi_counts_unfinished_wax_on_once(self):
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, iron_axe=1)
        planner = self.planner("wax_off", "wax_on")
        ctx = planner._strategy.build_context(self.state)
        wax_off, = (c for c in ctx.eligible_goals if c.goal_id == "wax_off")
        self.assertAlmostEqual(wax_off.marginal_roi, 5 * 0.5 / (100 + 140 + 120 / 4), places=6)

    def test_two_failures_cool_trip_even_after_moving_then_allow_retry(self):
        planner = self.planner(OBSIDIAN, HONEY)
        self.cool_obsidian(planner)
        for _ in range(2):
            decision = planner.select(self.state, [])
            self.assertEqual(decision.skill.name, "harvest_honey_wax")
            planner.record_skill_outcome(decision.skill.name, ok=False, elapsed_s=2)
        skill_base._COOLDOWN.clear()
        self.assertEqual(planner.select(self.state, []).objective.goal_id, OBSIDIAN)
        self.cool_obsidian(planner)
        self.state.set_status({**self.state.st, "pos": [70.5, 64, 0.5]})
        self.now += 1799
        self.assertIsNone(planner.rule_objective(self.state))
        self.now += 1
        self.assertEqual(planner.rule_objective(self.state).goal_id, HONEY)

    def test_remaining_match_time_filters_long_trips(self):
        long_honey = replace(GOAL_MAP[HONEY], est_cost_s=580.0, budget_s=600.0)
        snow = "walk_on_powder_snow_with_leather_boots"
        self.stock(diamond_pickaxe=1, diamond=8, leather_boots=1)
        memo_for(self.state).record_landmark("powder_snow", (100, 64, 0))
        planner = self.planner(long_honey, snow, match_seconds=7200)
        self.now += 4800
        ids = {c.goal_id for c in planner._strategy.build_context(self.state).eligible_goals}
        self.assertEqual(ids, {snow})
        self.assertEqual(planner.rule_objective(self.state).goal_id, snow)

    def test_positive_side_quest_beats_funded_zero_score_armor(self):
        self.stock(diamond_pickaxe=1, diamond=8, netherite_upgrade_smithing_template=1)
        planner = self.planner(ARMOR, HONEY)
        self.assertEqual(planner.select(self.state, []).skill.name, "harvest_honey_wax")

    def test_pre_diamond_keeps_near_field_gate(self):
        self.advs.difference_update({DIAMOND, "minecraft:story/shiny_gear"})
        self.stock()
        planner = self.planner(HONEY)
        self.assertIsNone(planner.rule_objective(self.state))
        memo_for(self.state).record_landmark("bee_nest", (16, 64, 0))
        self.assertEqual(planner.rule_objective(self.state).goal_id, HONEY)

    def test_timeout_uses_wall_clock_and_faster_core_resumes_without_cooling_side(self):
        planner = self.planner(OBSIDIAN, HONEY)
        self.cool_obsidian(planner)
        self.assertEqual(planner.select(self.state, []).objective.goal_id, HONEY)
        skill_base._COOLDOWN.clear()
        self.now += 5
        self.assertEqual(planner.select(self.state, []).objective.goal_id, OBSIDIAN)
        self.cool_obsidian(planner)
        planner.set_objective(None)
        trip = planner.select(self.state, []).objective
        self.assertEqual(trip.goal_id, HONEY)
        self.now += trip.budget_s
        self.assertIsNone(planner.select(self.state, []).objective)
        self.assertIsNone(planner.rule_objective(self.state))
        self.now += 1800
        honey, = (c for c in planner._strategy.build_context(self.state).eligible_goals if c.goal_id == HONEY)
        self.assertAlmostEqual(honey.marginal_roi, 15 * 0.75 * 0.25 / (140 + 120 / 4), places=6)

    def test_chunk_wake_does_not_interrupt_wax_until_commitment_window_ends(self):
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1)
        planner = self.planner(OBSIDIAN, "wax_on")
        wax = self.dispatch_wax_after_obsidian_miss(planner)
        self.move(24.5, 0.5)
        self.now += 20
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, dirt=12)
        self.assertIsNone(planner.side_trip_interrupt(self.state, wax))
        self.assertIs(planner.select(self.state, []).objective, wax.objective)
        self.now += 40
        resumed = planner.select(self.state, [])
        self.assertEqual(resumed.objective_trigger, "side_trip_core_resumed")
        self.assertEqual(resumed.objective.goal_id, OBSIDIAN)

    def test_core_material_gain_can_interrupt_after_one_chunk_wake_miss(self):
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, water_bucket=0)
        planner = self.planner(OBSIDIAN, "wax_on")
        wax = self.dispatch_wax_after_obsidian_miss(planner)
        self.move(24.5, 0.5)
        self.now += 20
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, water_bucket=1)
        self.state.invalidate_inventory()
        self.assertIsNone(planner.side_trip_interrupt(self.state, wax))
        self.now += 5
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, water_bucket=1)
        self.assertEqual(planner.side_trip_interrupt(self.state, wax), "side_trip_core_resumed")

    def test_repeated_local_core_miss_needs_both_commitment_and_new_material(self):
        planner, wax = self.start_repeated_obsidian_miss_trip()
        self.move(24.5, 24.5)
        self.now += 20
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, lava_bucket=1)
        self.assertIsNone(planner.side_trip_interrupt(self.state, wax))
        self.now += 40
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1)
        self.assertIsNone(planner.side_trip_interrupt(self.state, wax))
        self.now += 5
        self.stock(diamond_pickaxe=1, copper_block=1, shears=1, lava_bucket=1)
        self.assertEqual(planner.side_trip_interrupt(self.state, wax), "side_trip_core_resumed")

    def test_repeated_miss_expires_without_material_gain(self):
        planner, wax = self.start_repeated_obsidian_miss_trip()
        self.move(24.5, 24.5)
        self.now += 60
        self.assertIsNone(planner.side_trip_interrupt(self.state, wax))
        self.now += 40  # The first miss is now outside the 120-second window.
        self.assertEqual(planner.side_trip_interrupt(self.state, wax), "side_trip_core_resumed")

    def test_repeat_hold_does_not_require_new_material_outside_its_region(self):
        planner, wax = self.start_repeated_obsidian_miss_trip()
        self.move(24.5, 56.5)
        self.now += 60
        self.assertEqual(planner.side_trip_interrupt(self.state, wax), "side_trip_core_resumed")

    def test_different_chunk_wake_predicates_do_not_count_as_a_repeat(self):
        planner, wax = self.start_repeated_obsidian_miss_trip(second_predicate="safe_obsidian_stance")
        self.move(24.5, 24.5)
        self.now += 60
        self.assertEqual(planner.side_trip_interrupt(self.state, wax), "side_trip_core_resumed")

    def test_admission_margin_does_not_recall_unchanged_core(self):
        core = replace(GOAL_MAP[OBSIDIAN], est_cost_s=205.0)
        planner = self.planner(core, HONEY)
        self.assertEqual(planner.select(self.state, []).objective.goal_id, HONEY)
        self.now += 5
        self.assertEqual(planner.select(self.state, []).objective.goal_id, HONEY)

    def test_sealed_mine_at_night_dispatches_local_deep_dark_not_surface_honey(self):
        gid = "avoid_vibration"
        self.state.set_status({**self.state.st, "pos": [0.5, -40, 0.5], "is_day": False, "time_of_day": 18000})
        self.state.set_sealed_shelter({
            "pos": (0, -40, 0), "kind": "mine", "cap": (0, -38, 0),
            "scope": self.state.world_scope(), "mine_cells": ((0, -40, 0),),
        })
        memo = memo_for(self.state)
        memo.set_mine_shaft((0, 64, 0), lowest_pos=(0, -40, 0))
        memo.record_landmark("deep_dark", (8, -40, 0))
        # C-1561：深暗支线要有具体幽匿坐标才进候选，不能只凭群系名。
        memo.record_landmark("sculk_sensor", (8, -40, 0))
        planner = self.planner(HONEY, gid)
        decision = planner.select(self.state, [])
        self.assertEqual(decision.objective.goal_id, gid)
        self.assertEqual(decision.skill.name, "biome_quick_action")
        self.assertEqual(decision.skill.args["action"], gid)

    def test_existing_core_objective_yields_when_its_step_enters_cooldown(self):
        planner = self.planner(OBSIDIAN, HONEY)
        self.assertEqual(planner.select(self.state, []).objective.goal_id, OBSIDIAN)
        self.cool_obsidian(planner)
        self.now += 5
        decision = planner.select(self.state, [])
        self.assertEqual(decision.objective.goal_id, HONEY)
        self.assertEqual(decision.skill.name, "harvest_honey_wax")

    def test_covered_deep_dark_skill_retraces_without_breaking_plugs(self):
        cap = (0, Y + 2, 0)
        world = MiningWorld(blocks={(6, Y, 0): "sculk_sensor", cap: "cobblestone"})
        world.st.update(dimension="overworld", is_day=False, time_of_day=18000)
        ex, state = world.session()
        state.completed_advancements.add(DIAMOND)
        state.set_sealed_shelter({
            "pos": (0, Y, 0), "kind": "mine", "cap": cap, "scope": state.world_scope(),
            "mine_cells": ((0, Y, 0),),
        })
        memo_for(state).record_landmark("deep_dark", (6, Y, 0))
        memo_for(state).record_landmark("sculk_sensor", (6, Y, 0))
        decision = self.planner("avoid_vibration").select(state, [])
        drive(decision.skill, ex, state)
        self.assertEqual(state.pos, [0.5, Y, 0.5])
        self.assertEqual(world.blocks[cap], "cobblestone")
        self.assertTrue(any(pos[0] > 0.5 and sneaking for pos, sneaking in world.moves))

    def test_known_geode_allows_local_spyglass_prep_in_sealed_mine(self):
        self.stock(copper_ingot=2, diamond_pickaxe=1)
        self.state.set_status({**self.state.st, "pos": [0.5, 32, 0.5], "is_day": False, "time_of_day": 18000})
        self.state.set_sealed_shelter({
            "pos": (0, 32, 0), "kind": "mine", "cap": (0, 34, 0),
            "scope": self.state.world_scope(), "mine_cells": ((0, 32, 0),),
        })
        memo_for(self.state).record_landmark("amethyst_geode", (10, 28, 0))
        decision = self.planner("prep_spyglass").select(self.state, [])
        self.assertEqual(decision.skill.name, "spyglass_observe")
        self.assertEqual(decision.objective.goal_id, "prep_spyglass")

    def test_stalled_scoring_prefers_one_daylight_survey_before_armor(self):
        self.stock(diamond_pickaxe=1, diamond=10)
        planner = self.planner(OBSIDIAN, ARMOR)
        self.cool_obsidian(planner)
        survey = planner.select(self.state, [])
        self.assertEqual(survey.skill.name, "survey_island")
        self.assertEqual((survey.skill.args["sectors"], survey.skill.args["radius"]), (4, 64))
        armor = planner.select(self.state, [])
        self.assertEqual(armor.goal_work_for, ARMOR)
        self.assertEqual(armor.skill.args["item"], "diamond_chestplate")

    def test_main_loop_stops_long_side_skill_before_its_next_action(self):
        outer = self
        events = []

        class LongHoney(HarvestHoneyAndWax):
            def run(self, ex, state):
                try:
                    receipt = ex.move_to(pos=[1.5, 64, 0.5], rng=0)
                    outer.now += GOAL_MAP[HONEY].budget_s
                    yield rec("move_to", receipt)
                    events.append("second side action")
                    yield rec("move_to", ex.move_to(pos=[2.5, 64, 0.5], rng=0))
                finally:
                    events.append("aborted")
                    skill_base._COOLDOWN.clear()

        class CoreStep(MineObsidian):
            def run(self, ex, state):
                events.append("resumed core")
                yield rec("move_to", ex.move_to(pos=[3.5, 64, 0.5], rng=0))

        world = RichGridWorld(items={item["name"]: item["count"] for item in self.state.inventory["items"]},
                              blocks={(x, 63, 0): "stone" for x in range(10)})
        world.st.update(self.state.st)
        world.completed_advancements[:] = list(self.advs)
        planner = self.planner(OBSIDIAN, HONEY)
        planner.registry = planner.rules.registry = {LongHoney.name: LongHoney, CoreStep.name: CoreStep}
        self.cool_obsidian(planner)
        loop = MainLoop(world, self.state, CountingExecutor(world, self.state), planner,
                        config=LoopConfig(max_steps=2, max_seconds=2, enable_monitor=False, idle_sleep_s=0),
                        clock=lambda: self.now, log=lambda *_: None)
        loop.run()
        self.assertEqual(events, ["aborted", "resumed core"])
        self.assertEqual(planner.current_objective.goal_id, OBSIDIAN)
        self.assertEqual(planner.recent_objectives[-1].outcome, "budget_exceeded")
