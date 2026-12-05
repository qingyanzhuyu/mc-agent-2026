"""战略目标菜单区分可展开的前置、附近机会与生命门槛。"""
import json
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from mcagent.loop import CampaignPlanner, reset_world_memo
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.goals import GOAL_MAP, GoalSpec, rank_actionable_goals
from mcagent.loop.objective_opportunities import _has_hive_opportunity, chain_opportunity_reason, immediate_opportunity_ready
from mcagent.loop.policy import RulePlanner
from mcagent.loop.strategy_async import dispatch_async_objective, poll_async_scheduler
from mcagent.planner.llm import LLMClient
from mcagent.planner.objective import collect_objective_candidates, render_objective_menu, resolve_objective
from mcagent.runtime import EnvBlocked, State
from mcagent.skills import REGISTRY, Skill
from mcagent.skills import base as skill_base
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.voxel_cache import voxel_cache_for
from mcagent.skills.world_memo import harvest_passive_landmarks, memo_for


class ObjectiveMenuExpandableTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        skill_base._COOLDOWN.clear()
        self.addCleanup(skill_base._COOLDOWN.clear)
        self.state = State()
        self.state.set_inventory({"items": []})
        self.completed_advs = {"minecraft:story/upgrade_tools"}

    def set_health(self, health, *, hostile=None, nearby=()):
        status = {
            "ready": True, "alive": True, "health": health, "food": 20, "is_day": True,
            "dimension": "overworld", "on_ground": True, "pos": [0.5, 64, 0.5],
        }
        if hostile is not None:
            status["nearest_hostile"] = {**hostile, "dist": 5}
        self.state.set_status(status)
        if hostile is not None:
            memo_for(self.state).record_objective_entities(self.state.world_scope(), [hostile, *nearby])

    def test_missing_wood_does_not_bypass_combat_health_gate(self):
        combat_goals = {"deflect_arrow", "kill_a_mob", "shoot_arrow", "ol_betsy"}
        # Supply string and ammo so the health gate is reached, but leave wood preparation unresolved.
        self.state.set_inventory({"items": [{"name": "string", "count": 3}, {"name": "arrow", "count": 1}]})
        hostile = dict(id=1, name="spider", type="hostile", pos=[5.5, 64, 0.5], health=16)
        skeleton = dict(id=2, name="skeleton", type="hostile", pos=[0.5, 64, 12.5], health=20)
        self.set_health(7.2, hostile=hostile, nearby=(skeleton,))
        eligible, suspended = collect_objective_candidates(self.state, completed_advs=self.completed_advs)
        eligible_ids = {g.goal_id for g in eligible}
        suspended_by_id = {g.goal_id: g for g in suspended}
        self.assertIn("prep_wood", eligible_ids)
        self.assertFalse(combat_goals & eligible_ids)
        self.assertTrue(combat_goals <= suspended_by_id.keys())
        self.assertEqual(suspended_by_id["deflect_arrow"].message, "当前生命不足 14 点，暂不切入挡箭")
        self.assertEqual(suspended_by_id["deflect_arrow"].wake_on, "health>=14")

        self.set_health(14, hostile=hostile, nearby=(skeleton,))
        eligible, suspended = collect_objective_candidates(self.state, completed_advs=self.completed_advs)
        self.assertTrue(combat_goals <= {g.goal_id for g in eligible})
        self.assertFalse(combat_goals & {g.goal_id for g in suspended})

    def test_rule_and_model_share_the_health_gate(self):
        planner = CampaignPlanner(target_goal="deflect_arrow")
        choice = {"goal_id": "deflect_arrow"}
        skeleton = dict(id=1, name="skeleton", type="hostile", pos=[5.5, 64, 0.5], health=20)
        self.set_health(7.2, hostile=skeleton)
        rule = planner.rule_objective(self.state)
        self.assertIsNotNone(rule)
        self.assertNotEqual(rule.goal_id, "deflect_arrow")
        model, errors = resolve_objective(choice, self.state, focus_goals="deflect_arrow")
        self.assertIsNone(model)
        self.assertIn("当前生命不足 14 点，暂不切入挡箭", " ".join(errors))

        self.set_health(14, hostile=skeleton)
        self.assertEqual(planner.rule_objective(self.state).goal_id, "deflect_arrow")
        model, errors = resolve_objective(choice, self.state, focus_goals="deflect_arrow")
        self.assertEqual(errors, [])
        self.assertEqual(model.goal_id, "deflect_arrow")


class _Ready(Skill):
    name = "menu_ready"
    goal = "test:menu_ready"


class _CannotStart(Skill):
    name = "menu_cannot_start"
    goal = "test:menu_cannot_start"

    def can_start(self, state):
        return state.count("stick") >= 1


def _goal(gid, skill, score):
    return GoalSpec(id=gid, title=gid, tier="T1", score=score, skill=skill.name, stage="graduated")


class _Roadside:
    def __init__(self):
        self.entities = []
        self.calls = 0

    def get_entities(self, *, radius, types):
        self.calls += 1
        return {"entities": [row for row in self.entities if row["name"] in types or row["type"] in types]}


class ExpandableObjectiveMenuTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()
        self.addCleanup(reset_world_memo)
        skill_base._COOLDOWN.clear()
        self.addCleanup(skill_base._COOLDOWN.clear)
        self.state = State()
        self.status = dict(pos=[0.5, 64, 0.5], dimension="overworld", ready=True, alive=True,
                           on_ground=True, health=20, food=20, is_day=False, time_of_day=15000)
        self.state.set_status(self.status)
        self.inventory()

    def inventory(self, **items):
        self.state.set_inventory({"items": [{"name": name, "count": count} for name, count in items.items()]})

    def test_suspended_reason_is_visible_and_rule_ranks_only_startable_targets(self):
        blocked = _goal("cannot_start", _CannotStart, 100)
        ready = _goal("parallel", _Ready, 5)
        planner = CampaignPlanner(ledger=(blocked, ready), registry={s.name: s for s in (_CannotStart, _Ready)})
        ctx = planner.build_context(self.state)
        self.assertEqual([row.goal_id for row in ctx.eligible_goals], [ready.id])
        self.assertIn(blocked.id, {row.goal_id for row in ctx.suspended_goals})
        self.assertIn("当前不可启动", ctx.render())
        self.assertEqual(planner.rule_objective(self.state).goal_id, ready.id)
        self.inventory(stick=1)
        self.assertEqual(planner.rule_objective(self.state).goal_id, blocked.id)

    def test_env_and_hub_suspensions_keep_reason_without_leaking_position(self):
        ready = _goal("mine_stone", _Ready, 5)
        planner = CampaignPlanner(ledger=(ready,), registry={_Ready.name: _Ready})
        kws = dict(ledger=(ready,), registry=planner.registry)
        planner.rules.record_environment_block(_Ready(), EnvBlocked(
            "附近没有裸石 pos=[12, 67, -33]", missing_predicate="rock", searched_volume="近处", wake_on="chunk_moved",
        ), self.state)
        eligible, suspended = collect_objective_candidates(self.state, environment_blocks=planner.rules._environment_blocks, **kws)
        self.assertEqual(eligible, [])
        self.assertEqual(suspended[0].wake_on, "chunk_moved")
        rendered = render_objective_menu(eligible, suspended)
        self.assertIn("附近没有裸石", rendered)
        self.assertNotIn("[12, 67, -33]", rendered)
        planner.rules.suspend_hub_goal(ready.id, state=self.state, reason="max_fails")
        ctx = planner.build_context(self.state)
        self.assertEqual(ctx.eligible_goals, ())
        self.assertIn("枢纽目标临时挂起", ctx.render())

    def test_no_local_opportunity_even_with_iron_and_a_bucket(self):
        self.inventory(stone_pickaxe=1, obsidian=1, iron_ingot=7, bucket=1)
        eligible, suspended = collect_objective_candidates(self.state)
        reasons = {row.goal_id: row.message for row in suspended}
        for gid, expected in {
            "breed_an_animal": "成对动物", "kill_a_mob": "落单", "tactical_fishing": "鱼", "sleep_in_bed": "无床",
        }.items():
            with self.subTest(gid=gid):
                self.assertNotIn(gid, {row.goal_id for row in eligible})
                self.assertIn(expected, reasons[gid])
                obj, errs = resolve_objective({"goal_id": gid}, self.state)
                self.assertIsNone(obj)
                self.assertIn(expected, errs[0])
        self.assertIn("iron_tools", {row.goal_id for row in eligible})

    def test_redstone_goals_stay_off_campaign_menu_before_iron_tools(self):
        self.inventory(oak_log=6, crafting_table=1)
        goals = {"use_lodestone", "crafters_crafting_crafters"}
        eligible, _ = collect_objective_candidates(self.state)
        self.assertFalse(goals & {row.goal_id for row in eligible})

        self.inventory(oak_log=6, crafting_table=1, stone_pickaxe=1, iron_ingot=5, stick=2)
        eligible, _ = collect_objective_candidates(self.state, completed_advs={"minecraft:story/smelt_iron"})
        ids = {row.goal_id for row in eligible}
        self.assertFalse(goals & ids)
        self.assertIn("iron_tools", ids)

    def test_redstone_goals_reopen_on_their_respective_materials(self):
        lodestone, crafter = "use_lodestone", "crafters_crafting_crafters"
        completed = {"minecraft:story/" + adv for adv in ("mine_stone", "upgrade_tools", "smelt_iron", "iron_tools")}
        # The campaign defers side work while its post-iron core line can advance.
        completed.add("minecraft:story/enter_the_nether")
        # A spare pick keeps the five ingots available to these side objectives.
        base = dict(iron_pickaxe=1, diamond_pickaxe=1, stone_sword=1, furnace=1, iron_ingot=5, crafting_table=1)
        components = dict(crafter=1, hopper=1, dropper=1, lever=1)
        planner = RulePlanner()
        planner.completed_advancements.update(completed)
        for supplies, expected in (
            ({}, {}),
            (dict(redstone=1, **components), {}),
            (dict(compass=1, chiseled_stone_bricks=8), {lodestone: "attune_lodestone"}),
            (dict(redstone=2, chiseled_stone_bricks=8), {lodestone: "attune_lodestone"}),
            (dict(redstone=2, **components), {crafter: "crafter_chain"}),
            (dict(redstone=2, chiseled_stone_bricks=8, **components),
             {lodestone: "attune_lodestone", crafter: "crafter_chain"}),
            (dict(iron_ingot=15, redstone=6, cobblestone=15, oak_log=6, coal=2),
             {lodestone: "attune_lodestone", crafter: "crafter_chain"}),
        ):
            with self.subTest(supplies=supplies):
                self.inventory(**(base | supplies))
                eligible, suspended = collect_objective_candidates(self.state, completed_advs=completed)
                self.assertEqual({row.goal_id for row in eligible} & {lodestone, crafter}, expected.keys())
                reasons = {row.goal_id: row.message for row in suspended}
                lodestone_missing = "磁石绑定物资未齐" if "redstone" in supplies else "磁石缺铁锭、红石或石材"
                for gid, missing in ((lodestone, lodestone_missing), (crafter, "缺少红石或合成器前置组件")):
                    skill, reason = planner.for_objective(gid).expand_objective_skill(self.state)
                    if gid in expected:
                        self.assertIsNotNone(skill, reason)
                        self.assertEqual(skill.name, expected[gid])
                    else:
                        self.assertIsNone(skill)
                        tactical_reason = "尚缺现场机会或物资" if gid == lodestone and not supplies else missing
                        self.assertIn(tactical_reason, reason)
                        self.assertIn(missing, reasons[gid])

    def test_lodestone_nearby_ore_only_replaces_the_missing_compass_dust(self):
        chain = (GOAL_MAP["use_lodestone"],)
        memo = memo_for(self.state)
        kit = dict(iron_pickaxe=1, iron_ingot=5, crafting_table=1, chiseled_stone_bricks=8)
        self.inventory(**kit)

        def assert_blocked():
            blocked = chain_opportunity_reason(chain, self.state, self.state.snapshot(), memo)
            self.assertIsNotNone(blocked)
            self.assertEqual(blocked[0], "use_lodestone")
            self.assertIn("磁石缺铁锭、红石或石材", blocked[1])

        assert_blocked()
        ore = [4, 63, 0]
        memo.record_seen("redstone_ore", "deepslate_redstone_ore", ore)
        self.assertIsNone(chain_opportunity_reason(chain, self.state, self.state.snapshot(), memo))
        self.inventory(**{**kit, "chiseled_stone_bricks": 0})
        assert_blocked()
        self.inventory(**kit, redstone=1)
        self.assertIsNone(chain_opportunity_reason(chain, self.state, self.state.snapshot(), memo))

    def test_empty_objective_menu_does_not_dispatch_blocked_local_skills(self):
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        self.inventory(iron_pickaxe=1, bucket=1, wheat_seeds=2, white_bed=1)
        for gid, expected in {
            "tactical_fishing": "鱼", "breed_an_animal": "成对动物", "sleep_in_bed": "白天",
        }.items():
            with self.subTest(gid=gid):
                goal = GOAL_MAP[gid]
                registry = {goal.skill: REGISTRY[goal.skill]}
                planner = CampaignPlanner(ledger=(goal,), registry=registry, strategy="rule")
                self.assertIsNone(planner.rule_objective(self.state))
                self.assertIsNone(planner.rules.choose(self.state).skill)
                decision = planner.select(self.state, [])
                self.assertIsNone(decision.objective)
                self.assertIsNone(decision.skill)
                self.assertIn(expected, decision.reason)

                skill, reason = planner.rules.for_objective(gid).expand_objective_skill(self.state)
                self.assertIsNone(skill)
                self.assertIn(expected, reason)

    def test_missing_opportunity_blocks_its_chain_but_not_an_independent_route_to_shared_prep(self):
        self.inventory(iron_pickaxe=1, bucket=1)
        prep = replace(_goal("shared_prep", _Ready, 0), requires_landmarks=("village",))
        fish = replace(GOAL_MAP["tactical_fishing"], prereq_goals=(prep.id,))
        dependent = replace(_goal("needs_fish", _Ready, 100), prereq_goals=(fish.id,))
        alternative = replace(_goal("other_goal", _Ready, 5), prereq_goals=(prep.id,))
        planner = RulePlanner(
            ledger=(prep, fish, dependent, alternative), registry={_Ready.name: _Ready},
            target_goal=dependent.id,
        )
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertIsNone(skill)
        self.assertIn("前置", reason)
        self.assertIn("鱼", reason)

        planner = RulePlanner(
            ledger=(prep, fish, dependent, alternative), registry={_Ready.name: _Ready},
            target_goal=(dependent.id, alternative.id),
        )
        self.assertEqual(planner.choose(self.state).skill.name, _Ready.name)

    def test_tactical_expansion_resumes_when_local_opportunity_appears(self):
        self.inventory(iron_pickaxe=1, bucket=1, wheat_seeds=2, white_bed=1)
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        ledger = tuple(GOAL_MAP[gid] for gid in ("tactical_fishing", "breed_an_animal", "sleep_in_bed"))
        planner = RulePlanner(ledger=ledger)
        for goal in ledger:
            self.assertIsNone(planner.for_objective(goal.id).expand_objective_skill(self.state)[0])

        memo_for(self.state).record_objective_entities(self.state.world_scope(), [
            dict(id=1, name="cod", type="other", pos=[4, 64, 0], health=3),
            dict(id=2, name="chicken", type="animal", pos=[2, 64, 0], health=4),
            dict(id=3, name="chicken", type="animal", pos=[3, 64, 0], health=4),
        ])
        for goal in ledger:
            with self.subTest(gid=goal.id):
                if goal.id == "sleep_in_bed":
                    self.state.set_status(self.status)
                skill, reason = planner.for_objective(goal.id).expand_objective_skill(self.state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual(skill.name, goal.skill)

    def test_taming_miss_does_not_trigger_exploration_during_mainline_suspension(self):
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        self.inventory(oak_planks=8, stone_pickaxe=1)
        ledger = tuple(GOAL_MAP[gid] for gid in ("prep_wood", "prep_furnace", "iron_tools", "tame_an_animal"))
        planner = RulePlanner(ledger=ledger)
        for gid in ("prep_furnace", "iron_tools"):
            self.assertTrue(planner.suspend_hub_goal(gid, state=self.state, reason="max_fails"))

        decision = planner._choose_goal_or_fallback(self.state, None)
        self.assertEqual(getattr(decision.skill, "name", None), "mine_stone", decision.reason)

    def test_missing_breeding_pair_only_drives_exploration_with_feed_in_inventory(self):
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        goal = GOAL_MAP["breed_an_animal"]
        registry = {name: REGISTRY[name] for name in (goal.skill, "mine_stone", "survey_island", "scout_island")}
        for feed, breed_exploration in (
            ({}, False), ({"wheat": 1}, False), ({"wheat": 2}, True),
            ({"hay_block": 1}, True), ({"carrot": 2}, True),
        ):
            with self.subTest(feed=feed):
                self.inventory(oak_planks=8, iron_pickaxe=1, **feed)
                planner = RulePlanner(ledger=(goal,), registry=registry)
                if breed_exploration:
                    for expected_skill in ("survey_island", "scout_island"):
                        decision = planner._choose_goal_or_fallback(self.state, None)
                        self.assertEqual(getattr(decision.skill, "name", None), expected_skill, decision.reason)
                        self.assertIn("breed_an_animal:", decision.reason)
                else:
                    decision = planner._choose_goal_or_fallback(self.state, None)
                    self.assertEqual(getattr(decision.skill, "name", None), "mine_stone", decision.reason)

        # Food for pigs does not make an already-observed cow pair a search target.
        memo_for(self.state).record_objective_entities(self.state.world_scope(), [
            dict(id=i, name="cow", type="animal", pos=[i + 2, 64, 1], health=10) for i in (1, 2)
        ])
        self.inventory(oak_planks=8, iron_pickaxe=1, carrot=2)
        planner = RulePlanner(ledger=(goal,), registry=registry)
        decision = planner._choose_goal_or_fallback(self.state, None)
        self.assertEqual(getattr(decision.skill, "name", None), "mine_stone", decision.reason)

    def test_breeding_does_not_drive_exploration_when_mainline_cools(self):
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        self.inventory(oak_planks=8, iron_pickaxe=1, cobblestone=16, wheat=2)
        breed, diamond = (GOAL_MAP[gid] for gid in ("breed_an_animal", "mine_diamond"))
        diamond = replace(diamond, prereq_goals=())
        registry = {name: REGISTRY[name] for name in (breed.skill, diamond.skill, "scout_island")}
        planner = RulePlanner(ledger=(breed, diamond), registry=registry)
        planner.record_environment_block(REGISTRY[diamond.skill](**diamond.args_dict), EnvBlocked(
            "浅层下探受阻，保留现有井道待续挖",
            missing_predicate="reachable_diamond", searched_volume="近处", wake_on="cooldown", retry_after_s=30,
        ), self.state)

        decision = planner._choose_goal_or_fallback(self.state, None)
        self.assertEqual(getattr(decision.skill, "name", None), "scout_island", decision.reason)
        self.assertNotIn("breed_an_animal", decision.reason)

    def test_missing_bed_and_wool_do_not_drive_daytime_scouting(self):
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        self.inventory(oak_planks=8, stone_pickaxe=1, cobblestone=16)
        registry = {name: REGISTRY[name] for name in ("sleep_in_bed", "scout_island")}
        planner = RulePlanner(ledger=(GOAL_MAP["sleep_in_bed"],), registry=registry, clock=lambda: 0.0)

        for i in range(55):
            decision = planner.choose(self.state)
            self.assertEqual(getattr(decision.skill, "name", None), "scout_island" if i < 4 else None)
            if decision.skill is not None:
                self.assertNotIn("sleep_in_bed", decision.reason)

    def test_unranked_low_ground_scout_uses_backoff(self):
        self.state.set_status({**self.status, "pos": [0.5, 57, 0.5], "is_day": True, "time_of_day": 5000})
        self.inventory(oak_planks=8, stone_pickaxe=1, cobblestone=16)
        now = 0.0
        planner = RulePlanner(ledger=(), registry={"scout_island": REGISTRY["scout_island"]}, clock=lambda: now)

        for _ in range(4):
            self.assertEqual(planner.choose(self.state).skill.name, "scout_island")
        waiting = planner.choose(self.state)
        self.assertIsNone(waiting.skill)
        self.assertEqual(waiting.cooldown_remaining_s, 45.0)

        now = 44.0
        self.state.set_status({**self.state.st, "pos": [8.5, 57, 8.5]})
        self.assertIsNone(planner.choose(self.state).skill)
        now = 45.0
        self.assertEqual(planner.choose(self.state).skill.name, "scout_island")
        self.assertIsNone(planner.choose(self.state).skill)

    def test_taming_requires_recent_matching_untamed_entity_in_range(self):
        goal = GOAL_MAP["tame_an_animal"]
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id)
        memo = memo_for(self.state)
        scope = self.state.world_scope()
        wolf = dict(id=1, name="wolf", type="animal", pos=[4.5, 64, 0.5], health=8)
        cat = dict(id=2, name="cat", type="animal", pos=[5.5, 64, 0.5], health=10)
        memo.record_landmark("wolf", wolf["pos"], meta={"entity": "wolf"})
        with patch.object(memo, "_clock", return_value=100.0) as clock:
            for item, rows, age, allowed in (
                ("bone", [], 0, False),                              # historical landmark only
                ("bone_meal", [wolf], 0, False),                      # no usable food
                ("bone", [cat], 0, False),                            # wrong food for the species
                ("bone", [{**wolf, "tamed": True}], 0, False),
                ("bone", [{**wolf, "pos": [49.5, 64, 0.5]}], 0, False),
                ("bone", [wolf], 51, False),
                ("bone", [wolf], 0, True),
                ("cod", [cat], 0, True),
                ("salmon", [cat], 0, True),
            ):
                with self.subTest(item=item, rows=rows, age=age):
                    self.inventory(**{item: 1})
                    memo.record_objective_entities(scope, rows)
                    clock.return_value += age
                    skill, reason = planner.expand_objective_skill(self.state)
                    self.assertEqual(getattr(skill, "name", None), goal.skill if allowed else None, reason)

    def assert_suspended_for_opportunity(self, goal_id, wake_on, reason, *, ledger):
        eligible, suspended = collect_objective_candidates(self.state, ledger=ledger)
        self.assertNotIn(goal_id, {row.goal_id for row in eligible})
        entry = {row.goal_id: row for row in suspended}[goal_id]
        self.assertEqual(entry.wake_on, wake_on)
        self.assertIn(reason, entry.message)
        obj, errors = resolve_objective({"goal_id": goal_id}, self.state, ledger=ledger)
        self.assertIsNone(obj)
        self.assertIn(wake_on, errors[0])

    def test_lava_bucket_waits_for_lava_in_current_dimension(self):
        goal = GOAL_MAP["lava_bucket"]
        ledger = (goal,)
        self.inventory(bucket=1)
        memo = memo_for(self.state)
        memo.record_landmark("surface_lava", [5, 64, 1], dimension="the_nether")
        memo.record_seen("lava_source", "lava", [5, 64, 1], dimension="the_nether")
        self.assert_suspended_for_opportunity(goal.id, "site_seen:lava", "尚未观测到岩浆源", ledger=ledger)
        planner = CampaignPlanner(ledger=ledger, target_goal=goal.id)
        self.assertIsNone(planner.rule_objective(self.state))

        memo.record_landmark("surface_lava", [5, 64, 1])
        # A same-dimension surface lead is enough to plan; the skill verifies the source on arrival.
        self.assertEqual(planner.rule_objective(self.state).goal_id, goal.id)
        obj, errors = resolve_objective({"goal_id": goal.id}, self.state, ledger=ledger)
        self.assertEqual(errors, [])
        self.assertEqual(obj.goal_id, goal.id)

    def test_rule_and_model_do_not_switch_to_rod_fishing_in_a_deep_shaft(self):
        goal = GOAL_MAP["fishy_business"]
        ledger = (GOAL_MAP["kill_a_mob"], goal)
        completed = {"minecraft:adventure/kill_a_mob"}
        self.inventory(stone_pickaxe=1, iron_pickaxe=1, string=2, stick=3)
        self.state.set_status({**self.status, "pos": [0.5, 13, 0.5]})
        memo_for(self.state).set_mine_shaft((0, 64, 0), lowest_pos=(0, 13, 0))
        planner = CampaignPlanner(ledger=ledger)
        planner.rules.completed_advancements.update(completed)

        eligible, suspended = collect_objective_candidates(self.state, ledger=ledger, completed_advs=completed)
        self.assertFalse(eligible)
        self.assertEqual(suspended[0].missing_predicate, "nearby_side_target")
        obj, errors = resolve_objective({"goal_id": goal.id}, self.state, ledger=ledger, completed_advs=completed)
        self.assertIsNone(obj)
        self.assertIn("地下矿道", errors[0])
        self.assertIsNone(planner.rule_objective(self.state))

        self.state.set_status(self.status)
        self.assertEqual(planner.rule_objective(self.state).goal_id, goal.id)

    def test_post_iron_rod_fishing_ranks_only_with_nearby_water_evidence_in_a_mine(self):
        goal = GOAL_MAP["fishy_business"]
        self.inventory(iron_pickaxe=1, fishing_rod=1)
        self.state.set_status({**self.status, "pos": [0.5, 13, 0.5]})
        memo = memo_for(self.state)
        memo.set_mine_shaft((0, 64, 0), lowest_pos=(0, 13, 0))

        def ranked():
            return rank_actionable_goals(self.state, (goal,), completed_advs={"minecraft:adventure/kill_a_mob"})

        memo.record_seen("water", "water", (0, 63, 0))
        memo.record_biome("frozen_river", pos=(0, 64, 0))
        memo.record_biome("deep_cold_ocean", pos=(4, 13, 0), dimension="the_end")
        self.assertEqual(ranked(), [])

        water = (4, 12, 0)
        memo.record_seen("water", "water", water)
        self.assertEqual([step.root_goal.id for step in ranked()], [goal.id])
        memo.mark_unreachable(water, category="water")
        self.assertEqual(ranked(), [])

        memo.record_biome("deep_cold_ocean", pos=(8, 13, 0))
        self.assertEqual([step.root_goal.id for step in ranked()], [goal.id])

    def test_bee_goals_wait_for_hive_and_do_not_retreat_to_surface_from_mine(self):
        ids = ("safely_harvest_honey", "wax_on")
        ledger = tuple(GOAL_MAP[gid] for gid in ids)
        self.inventory(iron_pickaxe=1, glass_bottle=1, campfire=1, shears=1)
        for gid in ids:
            self.assert_suspended_for_opportunity(gid, "site_seen:bee_nest", "未观测到可用蜂巢", ledger=ledger)

        memo = memo_for(self.state)
        memo.set_mine_shaft([0, 72, 0], lowest_pos=[8, 64, 0])
        self.state.set_status({**self.status, "pos": [8.5, 64, 0.5]})
        harvest_passive_landmarks(self.state, blocks=[{"name": "beehive", "pos": [3, 74, 0]}])
        for gid in ids:
            self.assert_suspended_for_opportunity(gid, "site_seen:bee_nest", "地下矿道", ledger=ledger)

        self.state.set_status({**self.status, "pos": [0.5, 72, 0.5]})
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual({row.goal_id for row in eligible}, set(ids))

        self.state.set_status({**self.status, "pos": [8.5, 64, 0.5]})
        memo.record_landmark("bee_nest", [10, 64, 1])
        for gid in ids:
            self.assert_suspended_for_opportunity(gid, "site_seen:bee_nest", "地下矿道", ledger=ledger)

    def test_hive_screen_checks_range_height_shelter_and_route_cooldown(self):
        wax = GOAL_MAP["wax_on"]
        memo = memo_for(self.state)
        for pos in ((49, 64, 0), (5, 75, 0)):
            memo.record_landmark("bee_nest", pos)
            self.assertFalse(_has_hive_opportunity(wax, self.state, self.status, memo))
        near = (30, 64, 0)
        memo.record_landmark("bee_nest", near)
        self.assertTrue(_has_hive_opportunity(wax, self.state, self.status, memo))
        self.state.set_sealed_shelter({"pos": self.status["pos"], "dim": "overworld"})
        self.assertFalse(_has_hive_opportunity(wax, self.state, self.status, memo))
        self.state.set_sealed_shelter(None)
        memo.mark_unreachable(near)
        self.assertFalse(_has_hive_opportunity(wax, self.state, self.status, memo))

    def test_trial_and_pale_garden_campaign_routes_wait_for_iron_tools(self):
        ids = ("minecraft_trials_edition", "who_needs_rockets",
               "craft_decorated_pot_using_only_sherds", "heart_transplanter")
        ledger = tuple(GOAL_MAP[gid] for gid in ids)
        daylight = {**self.status, "is_day": True, "time_of_day": 5000}
        self.state.set_status({**daylight, "health": 5.1})
        self.inventory(stone_pickaxe=1, wooden_pickaxe=1, stone_axe=1)
        memo = memo_for(self.state)
        memo.record_landmark("trial_chambers", [366, 20, 0])
        memo.record_landmark("pale_garden", [366, 64, 0])
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual(eligible, [])

        # Make all routes expandable apart from the campaign stage gate.
        self.state.set_status(daylight)
        memo.record_landmark("trial_chambers", [10, 63, 0], meta={"visited": True})
        memo.ingest_find_blocks({"blocks": [{"name": "creaking_heart", "pos": [12, 64, 0]}]})
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual(eligible, [])
        for gid in ids:
            with self.subTest(gid=gid):
                obj, errors = resolve_objective({"goal_id": gid}, self.state, ledger=ledger)
                self.assertIsNone(obj)
                self.assertIn("铁器阶段未解锁", errors[0])
        focused, _ = collect_objective_candidates(self.state, ledger=ledger, focus_goals="who_needs_rockets")
        self.assertEqual(focused, [])

        self.inventory(iron_pickaxe=1, stone_axe=1)
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual({row.goal_id for row in eligible}, set(ids[2:]))

        self.state.set_status({**daylight, "armor_points": 6})
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual({row.goal_id for row in eligible}, set(ids))

    def test_trial_pottery_waits_for_a_visited_entry_or_an_alternative(self):
        gid = "craft_decorated_pot_using_only_sherds"
        ledger = (GOAL_MAP[gid],)
        self.inventory(iron_pickaxe=1)
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        memo = memo_for(self.state)
        trial = (10, 63, 0)
        memo.record_landmark("trial_chambers", trial)
        memo.record_landmark("trial_chambers", trial, dimension="the_nether", meta={"visited": True})
        self.assert_suspended_for_opportunity(
            gid, "site_seen:trial_chambers_entrance", "尚未登记走通的试炼密室入口", ledger=ledger,
        )
        self.assertIsNone(CampaignPlanner(ledger=ledger).rule_objective(self.state))

        self.inventory(iron_pickaxe=1, angler_pottery_sherd=4)
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual([row.goal_id for row in eligible], [gid])
        self.inventory(iron_pickaxe=1)

        memo.record_landmark("trial_chambers", trial, meta={"visited": True})
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual([row.goal_id for row in eligible], [gid])
        memo.mark_unreachable(trial, category="landmark")
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual(eligible, [])

        self.inventory(iron_pickaxe=1, brush=1)
        memo.record_landmark("archaeology", [4, 64, 2])
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual([row.goal_id for row in eligible], [gid])

    def test_remote_fingerprints_and_biome_visits_do_not_offer_side_targets(self):
        ids = ("heart_transplanter", "wax_on", "brush_armadillo", "tadpole_in_a_bucket")
        ledger = tuple(GOAL_MAP[gid] for gid in ids)
        self.inventory(iron_pickaxe=1, shears=1, brush=1, water_bucket=1)
        memo = memo_for(self.state)
        memo.ingest_find_blocks({"blocks": [
            {"name": "pale_moss_block", "pos": [85, 64, 0]},
            {"name": "pale_moss_block", "pos": [8, 64, 0]},
            {"name": "bee_nest", "pos": [85, 81, 0]},
        ]})
        for biome in ("badlands", "swamp"):
            memo.record_biome(biome, pos=[1, 64, 0])
        completed = {"minecraft:story/smelt_iron", "minecraft:story/iron_tools"}
        eligible, suspended = collect_objective_candidates(self.state, ledger=ledger, completed_advs=completed)
        self.assertEqual(eligible, [])
        self.assertEqual({row.goal_id for row in suspended}, set(ids))
        for gid in ids:
            obj, _ = resolve_objective({"goal_id": gid}, self.state, ledger=ledger, completed_advs=completed)
            self.assertIsNone(obj)

        memo.ingest_find_blocks({"blocks": [{"name": "creaking_heart", "pos": [10, 64, 0]}]})
        rows = [
            {"id": 2, "name": "armadillo", "type": "animal", "pos": [7, 64, 0], "health": 12},
            {"id": 3, "name": "tadpole", "type": "animal", "pos": [11, 64, 0], "health": 6},
        ]
        with patch.object(memo, "_clock", return_value=100.0) as clock:
            memo.record_objective_entities(self.state.world_scope(), rows)
            eligible, _ = collect_objective_candidates(self.state, ledger=ledger, completed_advs=completed)
            self.assertEqual({row.goal_id for row in eligible}, set(ids) - {"wax_on"})
            memo.mark_unreachable([7, 64, 0])
            eligible, _ = collect_objective_candidates(self.state, ledger=ledger, completed_advs=completed)
            self.assertEqual({row.goal_id for row in eligible}, {"heart_transplanter", "tadpole_in_a_bucket"})
            clock.return_value += 51
            eligible, _ = collect_objective_candidates(self.state, ledger=ledger, completed_advs=completed)
            self.assertEqual({row.goal_id for row in eligible}, {"heart_transplanter"})

    def test_post_iron_core_order_and_wax_only_after_core_is_blocked(self):
        order = ("shiny_gear", "mine_diamond", "prep_diamond_pickaxe", "obtain_armor",
                 "form_obsidian", "enter_the_nether")
        # Isolate ranking from the prerequisites of the real DAG; every stage can start.
        core = tuple(replace(_goal(gid, _Ready, i), est_cost_s=5) for i, gid in enumerate(order, 1))
        wax = GOAL_MAP["wax_on"]
        ledger = (wax, *reversed(core))
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 6000})
        self.inventory(iron_pickaxe=1, shears=1)
        memo_for(self.state).record_active_portal((4, 64, 1), dimension="overworld")
        memo_for(self.state).record_landmark("bee_nest", [30, 64, 0])
        planner = CampaignPlanner(ledger=ledger, registry={**REGISTRY, _Ready.name: _Ready})
        excluded = set()
        for gid in (*order, "wax_on"):
            with self.subTest(gid=gid):
                kwargs = dict(ledger=ledger, registry=planner.registry, exclude_goals=excluded)
                eligible, suspended = collect_objective_candidates(self.state, **kwargs)
                self.assertEqual(eligible[0].goal_id, gid)
                self.assertIsNotNone(resolve_objective({"goal_id": gid}, self.state, **kwargs)[0])
                self.assertEqual(planner.rule_objective(self.state, exclude_goals=excluded).goal_id, gid)
                if gid != "wax_on":
                    self.assertNotIn("wax_on", {row.goal_id for row in eligible})
                    self.assertEqual(next(row.wake_on for row in suspended if row.goal_id == "wax_on"),
                                     "diamond_stage_blocked_or_done" if gid in order[:3] else "core_blocked_or_nether_done")
                    self.assertIsNone(resolve_objective({"goal_id": "wax_on"}, self.state, **kwargs)[0])
                    for later in set(order) - excluded - {gid}:
                        self.assertIsNone(resolve_objective({"goal_id": later}, self.state, **kwargs)[0])
                    excluded.add(gid)

    def test_core_menu_only_exempts_confirmed_immediate_opportunities(self):
        core = _goal("obtain_armor", _Ready, 5)
        registry = {**REGISTRY, _Ready.name: _Ready}
        memo = memo_for(self.state)

        def offered(gid):
            menu, _ = collect_objective_candidates(self.state, ledger=(core, GOAL_MAP[gid]), registry=registry)
            return {row.goal_id for row in menu}

        self.inventory(iron_pickaxe=1, bucket=2, shield=1)
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 6000})
        memo.record_seen("lava_source", "lava", [65, 64, 0])
        # 0e0ba97 赛中把岩浆桶抬成核心目标（还没黑曜石、没门时与 form_obsidian 同级），白天只知道远处岩浆也进菜单
        self.assertEqual(offered("lava_bucket"), {core.id, "lava_bucket"})
        memo.record_landmark("surface_lava", [40, 64, 0])
        self.assertEqual(offered("lava_bucket"), {core.id, "lava_bucket"})
        self.state.set_status(self.status)
        self.assertEqual(offered("lava_bucket"), {core.id})

        self.state.set_status({**self.status, "nearest_hostile": {"name": "skeleton", "dist": 12.1}})
        self.assertEqual(offered("deflect_arrow"), {core.id})
        self.state.set_status({**self.status, "nearest_hostile": {"name": "skeleton", "dist": 12}})
        self.assertEqual(offered("deflect_arrow"), {core.id, "deflect_arrow"})

        self.state.set_status({**self.status, "armor_points": 3})
        self.inventory(iron_pickaxe=1, crafting_table=1, oak_planks=3, white_wool=2, black_wool=1)
        self.assertEqual(offered("sleep_in_bed"), {core.id})
        self.inventory(iron_pickaxe=1, crafting_table=1, oak_planks=3, white_wool=3)
        self.assertEqual(offered("sleep_in_bed"), {core.id, "sleep_in_bed"})

    def test_failed_side_goal_is_not_immediately_revived_by_empty_menu_recovery(self):
        self.inventory(iron_pickaxe=1)
        side = replace(_goal("heart_transplanter", _Ready, 30), max_fails_per_ep=2, stop_loss=True)
        memo_for(self.state).ingest_find_blocks({"blocks": [{"name": "creaking_heart", "pos": [25, 64, 0]}]})
        for advance_s, x in ((300, 0.5), (31, 32.5)):
            with self.subTest(advance_s=advance_s, x=x):
                self.state.set_status({**self.status, "pos": [0.5, 64, 0.5], "is_day": True, "time_of_day": 6000})
                now = 1000.0
                planner = CampaignPlanner(ledger=(side,), strategy="rule", clock=lambda: now,
                                          registry={_Ready.name: _Ready})
                for _ in range(2):
                    self.assertEqual(planner.select(self.state, []).objective.goal_id, side.id)
                    planner.record_skill_outcome(_Ready.name, ok=False, elapsed_s=1.0)
                self.assertIsNone(planner.select(self.state, []).objective)
                now += 30
                self.assertIsNone(planner.select(self.state, []).objective)
                now = 1000.0 + advance_s
                self.state.set_status({**self.state.st, "pos": [x, 64, 0.5]})
                self.assertIsNone(planner.select(self.state, []).objective)
                # C-396 still requires both 600 s and 48 horizontal blocks.
                now = 1600.0
                self.state.set_status({**self.state.st, "pos": [48.5, 64, 0.5]})
                self.assertEqual(planner.select(self.state, []).objective.goal_id, side.id)

    def test_honeycomb_bypasses_hive_check_only_for_wax_on(self):
        ledger = (GOAL_MAP["wax_on"], GOAL_MAP["safely_harvest_honey"])
        self.inventory(iron_pickaxe=1, honeycomb=1, copper_block=1, glass_bottle=1, campfire=1)
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual([row.goal_id for row in eligible], ["wax_on"])
        self.assert_suspended_for_opportunity(
            "safely_harvest_honey", "site_seen:bee_nest", "未观测到可用蜂巢", ledger=ledger,
        )

    def test_deflect_arrow_without_shield_wakes_on_nearby_skeleton(self):
        goal = GOAL_MAP["deflect_arrow"]
        ledger = (goal,)
        self.inventory(stone_pickaxe=1, oak_planks=8, raw_iron=1, furnace=1)
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        self.assert_suspended_for_opportunity(goal.id, "entity_seen:skeleton", "未观察到骷髅", ledger=ledger)

        self.state.set_status({**self.state.st, "nearest_hostile": {"name": "skeleton", "dist": 12}})
        eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
        self.assertEqual([row.goal_id for row in eligible], [goal.id])

    def test_deflect_arrow_without_shield_does_not_trigger_daytime_scouting(self):
        self.inventory(stone_pickaxe=1, oak_planks=8)
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        registry = {name: REGISTRY[name] for name in ("deflect_skeleton_arrow", "mine_stone", "scout_island")}
        planner = RulePlanner(ledger=(GOAL_MAP["deflect_arrow"],), registry=registry)

        decision = planner.choose(self.state)
        self.assertEqual(getattr(decision.skill, "name", None), "mine_stone", decision.reason)

    def test_deflect_arrow_waits_for_current_nearby_skeleton_evidence(self):
        goal = GOAL_MAP["deflect_arrow"]
        ledger = (goal,)
        self.inventory(shield=1)
        self.state.set_status({**self.status, "nearest_hostile": {"name": "zombie", "dist": 3}})
        self.assert_suspended_for_opportunity(goal.id, "entity_seen:skeleton", "未观察到骷髅", ledger=ledger)

        memo = memo_for(self.state)
        world = _Roadside()
        world.entities = [dict(id=3, name="minecraft:skeleton", type="hostile", pos=[5.5, 64, 0.5])]
        loop = MainLoop(world, self.state, None, CampaignPlanner(ledger=ledger),
                        config=LoopConfig(enable_monitor=False), log=lambda *_: None)
        with patch("time.monotonic", return_value=100.0) as clock, patch.object(memo, "_clock", clock):
            loop._maybe_roadside_scan(force=True)
            eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
            self.assertEqual([row.goal_id for row in eligible], [goal.id])
            clock.return_value = 115.1
            eligible, _ = collect_objective_candidates(self.state, ledger=ledger)
            self.assertNotIn(goal.id, [row.goal_id for row in eligible])
            clock.return_value = 120.1
            self.assert_suspended_for_opportunity(goal.id, "entity_seen:skeleton", "未观察到骷髅", ledger=ledger)

        for name, supported in (("skeleton", True), ("parched", True), ("stray", False), ("bogged", False)):
            with self.subTest(name=name):
                self.state.set_status({**self.status, "nearest_hostile": {"name": name, "dist": 5}})
                obj, errors = resolve_objective({"goal_id": goal.id}, self.state, ledger=ledger)
                if supported:
                    self.assertEqual(errors, [])
                    self.assertEqual(obj.goal_id, goal.id)
                else:
                    self.assertIsNone(obj)
                    self.assertIn("未观察到骷髅", errors[0])

    def test_existing_roadside_scan_reopens_opportunities_without_planning_io(self):
        target_ids = ("breed_an_animal", "kill_a_mob", "tactical_fishing", "sleep_in_bed")
        ledger = tuple(GOAL_MAP[gid] for gid in target_ids)
        planner = CampaignPlanner(ledger=ledger, target_goal=target_ids)
        world = _Roadside()
        loop = MainLoop(world, self.state, None, planner, config=LoopConfig(enable_monitor=False), log=lambda *_: None)
        self.inventory(iron_pickaxe=1, stone_sword=1, wheat_seeds=2, water_bucket=1, white_bed=1)
        hostile = dict(id=4, name="zombie", type="hostile", pos=[5.5, 64, 0.5], health=20)
        guarded_night = {**self.status, "nearest_hostile": {**hostile, "dist": 5}}
        self.state.set_status(guarded_night)
        world.entities = [
            dict(id=1, name="chicken", type="animal", pos=[3.5, 64, 0.5], health=4),
            dict(id=2, name="chicken", type="animal", pos=[5.5, 64, 0.5], health=4),
            dict(id=3, name="cod", type="other", pos=[9.5, 64, 0.5], health=3), hostile,
        ]
        loop._maybe_roadside_scan(force=True)
        self.assertEqual({row.goal_id for row in planner.build_context(self.state).eligible_goals}, {"kill_a_mob"})
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        self.assertIn("breed_an_animal", {row.goal_id for row in planner.build_context(self.state).eligible_goals})
        self.assertEqual(world.calls, 1)
        self.state.set_status(guarded_night)

        world.entities[1]["baby"] = True
        world.entities.append(dict(id=5, name="zombie", type="hostile", pos=[6.5, 64, 0.5], health=20))
        loop._maybe_roadside_scan(force=True)
        ctx = planner.build_context(self.state)
        self.assertEqual(ctx.eligible_goals, ())
        self.assertEqual(world.calls, 2)
        self.state.set_status(self.status)  # No nearby threat, so sleeping is now allowed.
        self.assertIn("sleep_in_bed", {row.goal_id for row in planner.build_context(self.state).eligible_goals})
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        memo = memo_for(self.state)
        self.assertTrue(memo.has_landmark("chicken_flock"))
        memo.mark_unreachable((3, 64, 0), category="landmark", cooldown_s=600)
        self.assertEqual({row.goal_id for row in planner.build_context(self.state).eligible_goals}, {"tactical_fishing"})
        self.assertEqual(world.calls, 2)

        for dim in ("the_nether", "overworld"):
            self.state.set_status({**self.status, "dimension": dim, "is_day": True, "time_of_day": 5000})
        ctx = planner.build_context(self.state)
        self.assertEqual(ctx.eligible_goals, ())
        self.assertIn("白天", {row.goal_id: row.message for row in ctx.suspended_goals}["sleep_in_bed"])

    def test_post_iron_breeding_takes_nearby_flock_or_fed_pair_before_mainline(self):
        breed = GOAL_MAP["breed_an_animal"]
        armor = _goal("obtain_armor", _Ready, 5)
        diamond = _goal("mine_diamond", _Ready, 15)
        registry = {**REGISTRY, _Ready.name: _Ready}
        memo = memo_for(self.state)
        day = {**self.status, "is_day": True, "time_of_day": 6000}

        def assert_priority(core, *other_core):
            ledger = (core, *other_core, breed)
            ranked = rank_actionable_goals(self.state, ledger)
            self.assertEqual([step.root_goal.id for step in ranked[:2]], [breed.id, core.id])
            menu, _ = collect_objective_candidates(self.state, ledger=ledger, registry=registry)
            self.assertEqual([entry.goal_id for entry in menu], [breed.id, core.id])
            planner = CampaignPlanner(ledger=ledger, registry=registry)
            self.assertEqual(planner.rule_objective(self.state).goal_id, breed.id)

        self.state.set_status({**day, "health": 12})  # Post-iron, but not eligible for a diamond push.
        self.inventory(iron_pickaxe=1, wheat=2)
        memo.record_landmark("sheep_flock", (31, 64, 0))  # Persisted anchors need no entity metadata.
        assert_priority(armor)

        self.state.set_status(day)
        self.inventory(iron_pickaxe=1, wheat_seeds=2)
        memo.record_objective_entities(self.state.world_scope(), [
            dict(id=i, name="chicken", type="animal", pos=[x, 64, 0.5], health=4)
            for i, x in ((1, 22.5), (2, 24.5))
        ])
        assert_priority(diamond, armor)

    def test_post_iron_breeding_does_not_jump_core_outside_safe_daylight(self):
        breed = GOAL_MAP["breed_an_animal"]
        core = _goal("obtain_armor", _Ready, 5)
        ledger = (breed, core)
        registry = {**REGISTRY, _Ready.name: _Ready}
        self.inventory(iron_pickaxe=1, wheat=2)
        memo = memo_for(self.state)
        memo.record_landmark("sheep_flock", (3, 64, 0))
        day = {**self.status, "is_day": True, "time_of_day": 6000, "pos": [8.5, 64, 8.5]}
        memo.set_mine_shaft((0, 72, 0), lowest_pos=(0, 63, 0))
        self.state.set_status(day)
        self.assertTrue(immediate_opportunity_ready(breed.id, self.state, self.state.snapshot(), memo))

        for case, status, sealed in (
            ("night", self.status, False),
            ("mine", {**day, "pos": [0.5, 63, 0.5]}, False),
            ("sealed shelter", day, True),
            ("low health", {**day, "health": 11.9}, False),
        ):
            with self.subTest(case=case):
                self.state.set_status(status)
                self.state.set_sealed_shelter({"dim": "overworld", "pos": status["pos"]} if sealed else None)
                self.assertFalse(immediate_opportunity_ready(breed.id, self.state, self.state.snapshot(), memo))
                ranked = rank_actionable_goals(self.state, ledger)
                self.assertEqual(ranked[0].root_goal.id, core.id)
                menu, _ = collect_objective_candidates(self.state, ledger=ledger, registry=registry)
                self.assertEqual([entry.goal_id for entry in menu], [core.id])

    def test_immediate_breeding_requires_nearby_pairs_or_feedable_unblocked_flocks(self):
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 6000})
        memo = memo_for(self.state)

        def ready():
            return immediate_opportunity_ready("breed_an_animal", self.state, self.state.snapshot(), memo)

        cows = [dict(id=i, name="cow", type="animal", pos=[x, 64, 0.5], health=10)
                for i, x in ((1, 7.5), (2, 22.5))]
        memo.record_objective_entities(self.state.world_scope(), cows)
        self.inventory(wheat_seeds=2)
        self.assertFalse(ready())
        self.inventory(hay_block=1)
        memo.mark_unreachable((7, 64, 0), category="landmark", cooldown_s=600)
        self.assertTrue(ready())
        memo.record_objective_entities(self.state.world_scope(), [cows[0], {**cows[1], "baby": True}])
        self.assertFalse(ready())
        memo.record_objective_entities(self.state.world_scope(), [cows[0], {**cows[1], "pos": (40.5, 64, 0.5)}])
        self.assertFalse(ready())

        midrange = (33, 64, 0)
        memo.record_landmark("sheep_flock", midrange)
        self.assertTrue(ready())
        memo.mark_unreachable(midrange, category="landmark", cooldown_s=30)
        self.assertFalse(ready())
        close = (3, 64, 0)
        memo.record_landmark("sheep", close)
        self.assertTrue(ready())
        memo.mark_unreachable(close, category="landmark", cooldown_s=30)
        self.assertFalse(ready())

    def test_breeding_priority_keeps_ready_sleep_and_pick_restore_ahead(self):
        breed = GOAL_MAP["breed_an_animal"]
        registry = {**REGISTRY, _Ready.name: _Ready}
        day = {**self.status, "is_day": True, "time_of_day": 6000}
        memo = memo_for(self.state)
        memo.record_landmark("sheep_flock", (30, 64, 0))

        def assert_ahead(gid, *, completed=()):
            extra = (GOAL_MAP["obtain_armor"],) if gid == "iron_tools" else (_goal("obtain_armor", _Ready, 5),)
            ledger = (*extra, breed, GOAL_MAP[gid])
            ranked = rank_actionable_goals(self.state, ledger, completed_advs=completed)
            self.assertEqual([step.root_goal.id for step in ranked[:2]], [gid, breed.id])
            menu, _ = collect_objective_candidates(self.state, ledger=ledger, registry=registry,
                                                   completed_advs=completed)
            self.assertEqual([entry.goal_id for entry in menu[:2]], [gid, breed.id])

        self.state.set_status({**day, "thundering": True})
        self.inventory(iron_pickaxe=1, white_bed=1, wheat=2)
        assert_ahead("sleep_in_bed")

        self.state.set_status(day)
        self.inventory(iron_ingot=4, stick=2, crafting_table=1, wheat=2)
        assert_ahead("iron_tools", completed={"minecraft:story/iron_tools", "minecraft:story/smelt_iron"})

    def test_breeding_requires_the_observed_pair_to_match_available_feed(self):
        goal = GOAL_MAP["breed_an_animal"]
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        self.inventory(wheat_seeds=2)
        memo_for(self.state).record_objective_entities(self.state.world_scope(), [
            dict(id=i, name="cow", type="animal", pos=[i + 2, 64, 1], health=10) for i in (1, 2)
        ])
        eligible, suspended = collect_objective_candidates(self.state, ledger=(goal,))
        self.assertEqual(eligible, [])
        self.assertIn("缺少对应饲料", suspended[0].message)
        self.assertIsNone(RulePlanner(ledger=(goal,), target_goal=goal.id).expand_objective_skill(self.state)[0])

        for feed in ({"wheat": 2}, {"hay_block": 1}):
            with self.subTest(feed=feed):
                self.inventory(**feed)
                self.assert_breeding_menu_and_expansion(goal)

        self.inventory()
        voxel_cache_for(self.state).ingest_find_blocks({"blocks": [
            {"name": "wheat", "pos": [2, 64, 2], "properties": {"age": 7}},
            {"name": "wheat", "pos": [3, 64, 2], "properties": {"age": "7"}},
        ]}, dimension="overworld")
        self.assert_breeding_menu_and_expansion(goal)

    def test_breeding_opens_for_a_known_flock_only_with_feed_and_an_unblocked_anchor(self):
        goal = GOAL_MAP["breed_an_animal"]
        self.state.set_status({**self.status, "is_day": True, "time_of_day": 5000})
        memo = memo_for(self.state)
        pos = (40, 64, 0)
        memo.record_landmark("sheep_flock", pos, dimension="overworld", meta={"entity": "sheep"})
        eligible, _ = collect_objective_candidates(self.state, ledger=(goal,))
        self.assertEqual(eligible, [])

        self.inventory(hay_block=1)
        self.assert_breeding_menu_and_expansion(goal)

        memo.mark_unreachable(pos, category="landmark", error_code="no_dry_waypoint", cooldown_s=30)
        eligible, suspended = collect_objective_candidates(self.state, ledger=(goal,))
        self.assertEqual(eligible, [])
        self.assertEqual(suspended[0].missing_predicate, "nearby_side_target")
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id)
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertIsNone(skill)
        self.assertIn("没观察到成对动物", reason)

    def test_breeding_flock_is_not_an_opportunity_from_a_mine_or_sealed_shelter(self):
        goal = GOAL_MAP["breed_an_animal"]
        self.inventory(wheat=2)
        memo_for(self.state).record_landmark("sheep_flock", (20, 64, 0))
        surface = {**self.status, "is_day": True, "time_of_day": 5000}
        self.state.set_status(surface)
        self.assert_breeding_menu_and_expansion(goal)

        underground = {**surface, "pos": [0.5, 61, 0.5]}
        self.state.set_status(underground)
        record_mine_trail(self.state, ((-2.5, 64, 0.5), underground["pos"]), scope=self.state.world_scope())

        for status, shelter in ((underground, None), (surface, {"pos": surface["pos"]})):
            with self.subTest(pos=status["pos"], shelter=bool(shelter)):
                self.state.set_status(status)
                self.state.set_sealed_shelter(shelter)
                self.assertEqual(collect_objective_candidates(self.state, ledger=(goal,))[0], [])
                skill, reason = RulePlanner(ledger=(goal,), target_goal=goal.id).expand_objective_skill(self.state)
                self.assertIsNone(skill)
                self.assertIn("没观察到成对动物", reason)

        self.state.set_sealed_shelter(None)
        self.assert_breeding_menu_and_expansion(goal)

    def assert_breeding_menu_and_expansion(self, goal):
        eligible, _ = collect_objective_candidates(self.state, ledger=(goal,))
        self.assertEqual([row.goal_id for row in eligible], [goal.id])
        choice, errors = resolve_objective({"goal_id": goal.id}, self.state, ledger=(goal,))
        self.assertEqual(errors, [])
        self.assertEqual(choice.goal_id, goal.id)
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id)
        skill, reason = planner.expand_objective_skill(self.state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "breed_animal")

    def test_menu_probe_can_see_a_wake_without_committing_it(self):
        goal = _goal("parallel", _Ready, 5)
        planner = CampaignPlanner(ledger=(goal,), registry={_Ready.name: _Ready})
        memo = memo_for(self.state)
        original = tuple(self.state.pos)
        memo.record_survey_spiral_block(original, dimension="overworld")
        error = EnvBlocked("外扩受阻", missing_predicate="exposed_route", searched_volume="近处",
                           wake_on="survey_spiral_ready")
        planner.rules.record_environment_block(_Ready(), error, self.state)
        self.state.set_status({**self.status, "pos": [original[0] + 32, original[1], original[2]]})
        self.assertEqual([item.goal_id for item in planner.build_context(self.state).eligible_goals], [goal.id])
        self.assertTrue(memo.is_survey_spiral_blocked(original, dimension="overworld"))
        self.assertEqual(planner.rules.blocked_targets(self.state, goal.id, refresh=False), {goal.id: error})

    def test_async_model_must_choose_an_offered_goal(self):
        dormant = _goal("dormant", _CannotStart, 100)
        just_failed = _goal("just_failed", _Ready, 200)
        ready = _goal("parallel", _Ready, 5)
        other = _goal("alternative", _Ready, 3)
        prompts = []
        replies = iter((just_failed.id, other.id))

        def poster(url, headers, data, timeout, proxy):
            prompts.append(json.loads(data)["messages"][-1]["content"])
            answer = json.dumps({"goal_id": next(replies)})
            return 200, json.dumps({"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]})

        rows = []
        planner = CampaignPlanner(ledger=(dormant, just_failed, ready, other),
                                  registry={s.name: s for s in (_CannotStart, _Ready)},
                                  strategy="llm", llm=LLMClient(key="fake", fast_proxy="", poster=poster, log=None),
                                  on_objective_telemetry=rows.append)
        orch = planner._strategy
        excluded = {just_failed.id}
        self.assertEqual(planner.rule_objective(self.state, exclude_goals=excluded).goal_id, ready.id)
        now = time.monotonic()
        self.assertTrue(dispatch_async_objective(
            orch, self.state, trigger="initial", prev_objective=None, prev_elapsed_s=0, now=now,
            exclude_goals=excluded,
        ))
        planner.scheduler._worker.join(timeout=3)
        self.assertFalse(planner.scheduler._worker.is_alive())
        poll_async_scheduler(orch, self.state, time.monotonic())
        self.assertEqual(len(prompts), 1)
        self.assertIsNone(orch.current_objective)
        self.assertEqual(rows[0]["source"], "llm_fallback_rule")
        self.assertIn("不在本次可选列表", rows[0]["errors"][0])

        # A later eligible boundary can still pick an offered alternative.
        later = now + self.state.config.model_min_interval_s + 1
        self.assertTrue(dispatch_async_objective(
            orch, self.state, trigger="periodic_review", prev_objective=None, prev_elapsed_s=0, now=later,
            exclude_goals=excluded,
        ))
        planner.scheduler._worker.join(timeout=3)
        self.assertFalse(planner.scheduler._worker.is_alive())
        poll_async_scheduler(orch, self.state, later)
        self.assertEqual([row["goal_id"] for row in rows if row["adopted"]], [other.id])
        choices, suspended = prompts[0].split("被挂起目标（", 1)
        self.assertNotIn("- dormant:", choices)
        self.assertNotIn("- just_failed:", choices)
        self.assertIn("- dormant:", suspended)
