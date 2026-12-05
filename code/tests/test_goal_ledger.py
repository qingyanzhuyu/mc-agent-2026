"""目标台账（Goal Ledger）、链路性价比排序、单轮止损与单目标闭环离线单测（verified: offline）。

全部用例完全断网可跑，覆盖：
1. `validate_ledger` 台账静态契约检查：默认 `GOALS` 通过，捕获重复 ID、前置环路、多 `candidate`（WIP=1 违规）、
   未注册技能与非法参数；
2. `rank_actionable_goals` 与 `RulePlanner` / `CampaignPlanner`：
   - 0 分准备项继承下游链路分值，前期铁器与已具备资源的机会目标优先于深层或缺前提的目标；
   - `must_hold_for_children=True` 在 `keepInventory=False` 重生丢包后自动重补前置工具；
   - 挂机实测遥测（`p50_elapsed_s`、`hit_rate`、连败惩罚）动态重排优先级；
   - 单轮止损（`max_fails_per_ep` 与 `stop_loss=True` + `budget_s`）跳过卡死支线并切往下一目标；
   - `--llm` 模式自动将 `当前目标指引：...` 注入模型提示词，且 `live` 模式自动隔离 `candidate` 阶段目标；
3. `MainLoop` + `SoakObserver` 单目标生命周期：
   - `target_goal="upgrade_tools", stop_on_goal=True` 从空包自举砍树->木镐->采石->石镐，达成即停（`goal_reached`），
     `timeline.jsonl` 记录 `goals_reached` 且零 `GOAL_MISS` 误报；
   - 仅靠服务端 `done_advancements` 判定的目标在主技能完成当拍即刻强制复核达成，无需苦等 25s 周期；
   - 静默假完成技能（`completed` 零报错但未产出目标物/进度）准确产出 `INC-001-P1-goal_miss-*.json`，含精确缺口、
     `editable_files` 与可由 `replay_incident()` 确定性离线重放的 `http_tape`；
4. CLI 参数核验：`--goal nonexistent_goal --local-target` 返回码 2，`--dry` 离线校验台账返回码 0。
"""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mcagent.client import Client, Config
from mcagent.loop import (
    GOAL_MAP,
    GOALS,
    CampaignPlanner,
    GoalSpec,
    LoopConfig,
    MainLoop,
    RulePlanner,
    SoakObserver,
    TapeClient,
    TapeRecorder,
    diagnose_goal_gap,
    is_goal_achieved,
    load_goal_telemetry,
    replay_incident,
    reset_world_memo,
    validate_ledger,
)
from mcagent.loop import __main__ as loop_main
from mcagent.loop.diamond_push import side_target_confirmed_reachable
from mcagent.loop.goals import (
    DEFAULT_CAMPAIGN_STAGES,
    OFFICIAL_CAMPAIGN_STAGES,
    effective_goal_cost,
    goal_opportunity_available,
    is_goal_stopped_out,
    rank_actionable_goals,
    resolve_active_goals,
    survival_readiness_multiplier,
)
from mcagent.planner import skill_choice
from mcagent.planner.llm import LLMClient
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import REGISTRY, Skill, rec, register
from mcagent.skills import base as skill_base
from mcagent.skills.buried_landmark import BuriedTravel
from mcagent.skills.diamond import MineDiamond
from mcagent.skills.furnace_lease import lease_book_for
from mcagent.skills.iron import IRON_ORES, SmeltIron
from mcagent.skills.t3_biomes import AssistAxolotlHunt
from mcagent.skills.testing import CountingExecutor
from mcagent.skills.world_memo import memo_for
from tests.test_iron import IronWorld, view
from tests.test_loop_soak import RichGridWorld


class LedgerValidationTests(unittest.TestCase):
    def setUp(self):
        skill_base._COOLDOWN.clear()
        reset_world_memo()

    def test_default_goals_ledger_passes_validation(self):
        self.assertEqual(validate_ledger(GOALS), [])
        self.assertEqual(len(GOALS), len(GOAL_MAP))

    def test_validate_ledger_catches_duplicate_id(self):
        dup = (GOALS[0], replace(GOALS[0], title="重复项"))
        errs = validate_ledger(dup)
        self.assertTrue(any("重复的目标 id: prep_wood" in e for e in errs), errs)

    def test_validate_ledger_catches_dependency_cycle(self):
        cyc = (
            GoalSpec(id="g_a", title="A", tier="T1", score=5, skill="gather_wood", prereq_goals=("g_b",), stage="draft"),
            GoalSpec(id="g_b", title="B", tier="T1", score=5, skill="mine_stone", prereq_goals=("g_a",), stage="draft"),
        )
        errs = validate_ledger(cyc)
        self.assertTrue(any("环路" in e for e in errs), errs)

    def test_validate_ledger_enforces_single_candidate_wip_limit(self):
        two_cands = (
            replace(GOALS[0], stage="candidate"),
            replace(GOALS[1], stage="candidate"),
        )
        errs = validate_ledger(two_cands)
        self.assertTrue(any("最多允许 1 个 candidate" in e for e in errs), errs)

    def test_validate_ledger_catches_unregistered_skill_on_active_stages(self):
        bad_cand = (
            GoalSpec(
                id="missing_skill_goal",
                title="未注册技能目标",
                tier="T1",
                score=10,
                skill="nonexistent_magic_skill",
                stage="candidate",
            ),
        )
        errs = validate_ledger(bad_cand)
        self.assertTrue(any("nonexistent_magic_skill" in e and "未在 skills.REGISTRY 注册" in e for e in errs), errs)

        bad_grad_fb = (
            GoalSpec(
                id="missing_fb_goal",
                title="补料技能未注册",
                tier="T1",
                score=5,
                skill="gather_wood",
                gather_fallbacks=(("oak_log>=1", "unregistered_fb_skill", ()),),
                stage="graduated",
            ),
        )
        errs_fb = validate_ledger(bad_grad_fb)
        self.assertTrue(any("unregistered_fb_skill" in e for e in errs_fb), errs_fb)

    def test_validate_ledger_catches_bad_skill_args(self):
        bad_args_ledger = (
            GoalSpec(
                id="bad_args_goal",
                title="越界参数",
                tier="T0_PREP",
                score=0,
                skill="gather_wood",
                skill_args=(("count", 999), ("unknown_param", 1)),
                stage="graduated",
            ),
        )
        errs = validate_ledger(bad_args_ledger)
        self.assertTrue(any("主技能参数" in e and "不符合契约" in e for e in errs), errs)


class AxolotlHuntGateTests(unittest.TestCase):
    def setUp(self):
        self.state = State()
        self.state.set_status({"ready": True, "alive": True, "health": 20, "is_day": False,
                               "on_ground": True, "dimension": "overworld", "pos": [0.5, 64, 0.5]})
        self._stock("iron_sword")
        self.memo = memo_for(self.state)

    def _stock(self, *items):
        self.state.set_inventory({"items": [
            {"name": item, "count": 1, "slot": slot} for slot, item in enumerate(items)
        ]})

    def _observe_axolotl(self, pos=(6.5, 64, 0.5), *, health=14):
        self.memo.record_objective_entities(self.state.world_scope(), [
            {"id": 1, "name": "minecraft:axolotl", "pos": pos, "health": health},
        ])

    def _assert_gate(self, *, blocked):
        goal = GOAL_MAP["kill_axolotl_target"]
        self.assertEqual(bool(side_target_confirmed_reachable(
            goal, self.state, self.state.st, self.memo,
        )), blocked)
        self.assertEqual(bool(AssistAxolotlHunt.blocked(self.state)), blocked)

    def test_known_target_still_requires_health_and_hostile_clearance(self):
        self._observe_axolotl()
        for hp, nearest, blocked in (
            (9, None, True),
            (10, None, False),
            (12, None, False),
            (14, {"name": "zombie", "dist": 7.9}, True),
            (14, {"name": "zombie", "dist": 8}, False),
        ):
            with self.subTest(hp=hp, nearest=nearest):
                self.state.set_status({**self.state.st, "health": hp, "nearest_hostile": nearest})
                self._assert_gate(blocked=blocked)

    def test_only_recent_live_local_entity_counts(self):
        now = 100
        with patch.object(self.memo, "_clock", side_effect=lambda: now):
            self._assert_gate(blocked=True)
            self._observe_axolotl(health=0)
            self._assert_gate(blocked=True)
            self._observe_axolotl((49.5, 64, 0.5))
            self._assert_gate(blocked=True)
            self._observe_axolotl((6.5, 52, 0.5))  # The skill cannot approach a hit through a cave roof.
            self._assert_gate(blocked=True)
            self._observe_axolotl((48.5, 64, 0.5))
            self._assert_gate(blocked=False)
            now += 51
            self._assert_gate(blocked=True)

    def test_bucket_requires_observed_nearby_water(self):
        self._stock("iron_sword", "axolotl_bucket")
        self._assert_gate(blocked=True)
        self.memo.record_seen("water", "water", (20, 63, 0))
        self._assert_gate(blocked=True)
        self.memo.record_seen("water", "water", (5, 63, 0))
        self._assert_gate(blocked=False)

    def test_only_local_uncooldowned_cave_anchors_count(self):
        now = 100
        cave = (16, 64, 0)
        with patch.object(self.memo, "_clock", side_effect=lambda: now):
            self.memo.record_landmark("lush_caves", (55, 64, 0))
            self._assert_gate(blocked=True)
            self.memo.record_landmark("lush_caves", cave)
            self.memo.mark_unreachable(cave, category="landmark",
                                       error_code="buried_route_blocked", cooldown_s=60)
            self._assert_gate(blocked=True)
            now += 61
            self._assert_gate(blocked=False)

    def test_buried_anchor_requires_access_or_excavation_tools(self):
        self.memo.record_landmark("lush_caves", (15, 40, 0))
        self._assert_gate(blocked=True)
        self._stock("iron_sword", "stone_pickaxe")
        self._assert_gate(blocked=False)

    def test_buried_route_backoff_blocks_even_with_excavation_tools(self):
        cave = (15, 40, 0)
        self._stock("iron_sword", "stone_pickaxe")
        self.memo.record_landmark("lush_caves", cave)
        with patch("mcagent.skills.buried_landmark.time.monotonic", return_value=100) as clock:
            travel = BuriedTravel(Executor(None, self.state), self.state, "lush_caves", self.state.st, target=cave)
            retry = travel.blocked("入口暂不可用")
            self._assert_gate(blocked=True)
            clock.return_value += retry.retry_after_s
            self._assert_gate(blocked=False)

    def test_menu_offers_live_local_target_without_a_cave_landmark(self):
        self._stock("iron_pickaxe", "iron_sword")
        goal = GOAL_MAP["kill_axolotl_target"]
        parent = GOAL_MAP["kill_a_mob"]
        completed = (*parent.done_advancements, "minecraft:story/smelt_iron")
        self.state.set_status({**self.state.st, "is_day": True})

        def offered():
            candidates, _ = collect_objective_candidates(
                self.state, ledger=(parent, goal), completed_advs=completed,
            )
            return [candidate.goal_id for candidate in candidates]

        self.assertNotIn(goal.id, offered())
        self._observe_axolotl()
        self.assertIn(goal.id, offered())


class IronSpendingGoalTests(unittest.TestCase):
    def test_focused_armor_goal_supplies_buckets_then_shield_then_armor(self):
        state = State()
        state.set_status({"pos": [0.5, 64, 0.5], "ready": True, "on_ground": True,
                          "alive": True, "is_day": True, "health": 20, "food": 20})
        for kit, expected in (
            ({}, "bucket"),
            ({"water_bucket": 1}, "bucket"),
            ({"water_bucket": 1, "lava_bucket": 1}, "shield"),
            ({"water_bucket": 1, "lava_bucket": 1, "shield": 1}, "iron_boots"),
        ):
            with self.subTest(kit=kit):
                state.set_inventory({"items": [{"name": item, "count": qty} for item, qty in {
                    "diamond_pickaxe": 1, "iron_ingot": 8, "oak_planks": 6, "crafting_table": 1, **kit,
                }.items()]})
                planner = RulePlanner(target_goal="obtain_armor")
                planner.completed_advancements.add("minecraft:story/smelt_iron")
                skill, why = planner.expand_objective_skill(state)
                self.assertIsNotNone(skill, why)
                self.assertEqual((skill.name, skill.args.get("item")), ("craft_iron_gear", expected), why)


class RankingTelemetryStopLossAndLlmHintTests(unittest.TestCase):
    def setUp(self):
        skill_base._COOLDOWN.clear()
        reset_world_memo()

    def _empty_state(self) -> State:
        st = State()
        st.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5]})
        st.set_inventory({"items": []})
        return st

    def test_enchant_objective_dispatches_missing_table_inputs_not_other_goals(self):
        for obsidian, diamond, table, expected in (
            (1, 2, 0, "mine_obsidian"),
            (4, 1, 0, "mine_diamond"),
            (4, 2, 0, "enchant_item"),
            (0, 0, 1, "enchant_item"),
        ):
            with self.subTest(obsidian=obsidian, diamond=diamond, table=table):
                state = self._empty_state()
                state.set_status({**state.st, "dimension": "overworld", "is_day": True,
                                  "on_ground": True, "xp_level": 1})
                state.set_inventory({"items": [
                    {"name": name, "count": count, "durability": (200, 1561)}
                    for name, count in (("diamond_pickaxe", 1), ("oak_log", 4), ("book", 1), ("lapis_lazuli", 1),
                                        ("obsidian", obsidian), ("diamond", diamond), ("enchanting_table", table))
                    if count
                ]})
                planner = RulePlanner(target_goal="enchant_item")
                planner.completed_advancements.update({
                    "minecraft:story/mine_diamond", "minecraft:story/form_obsidian",
                })
                skill, why = planner.expand_objective_skill(state)
                self.assertIsNotNone(skill, why)
                self.assertEqual(skill.name, expected)
                if expected != "enchant_item":
                    self.assertEqual(skill.args["count"], 4)
                    self.assertIn("为目标 enchant_item 补齐", why)

    def test_enchant_readiness_requires_lapis_experience_and_actual_table_supplies(self):
        goal = GOAL_MAP["enchant_item"]
        for xp, lapis, obsidian, table, formed, multiplier in (
            (1, 1, 0, 0, True, 1.0),
            (1, 1, 4, 0, False, 2.5),
            (1, 1, 0, 1, False, 2.5),
            (1, 1, 3, 0, False, 1.0),
            (1, 0, 0, 0, True, 1.0),
            (0, 1, 0, 0, True, 1.0),
        ):
            with self.subTest(xp=xp, lapis=lapis, obsidian=obsidian, table=table, formed=formed):
                state = self._empty_state()
                state.set_status({**state.st, "xp_level": xp})
                state.set_inventory({"items": [
                    {"name": name, "count": count}
                    for name, count in (("lapis_lazuli", lapis), ("obsidian", obsidian), ("enchanting_table", table),
                                        ("diamond", 2), ("book", 1), ("iron_pickaxe", 1))
                    if count
                ]})
                completed = {"minecraft:story/form_obsidian"} if formed else set()
                self.assertEqual(survival_readiness_multiplier(goal, goal, state, completed), multiplier)

    def test_zero_point_prereqs_inherit_downstream_chain_score(self):
        state = self._empty_state()
        # 激活全部台账目标（模拟全技能就绪后的全局性价比竞争）
        all_active = tuple(replace(g, stage="graduated") for g in GOALS)
        ranked = rank_actionable_goals(state, all_active)
        self.assertGreater(len(ranked), 0)

        # 空包首步为 0 分的备木；根目标可随成本估计变化。
        top = ranked[0]
        self.assertEqual(top.step_goal.id, "prep_wood")
        self.assertEqual(top.step_goal.score, 0)
        self.assertGreater(top.path_score, top.step_goal.score)
        stone_path = rank_actionable_goals(state, all_active, target_goal="upgrade_tools")[0]
        self.assertEqual(stone_path.step_goal.id, "prep_wood")
        self.assertEqual(stone_path.path_score, GOAL_MAP["mine_stone"].score + GOAL_MAP["upgrade_tools"].score)

        # 定向验收钻石链时，缺铁镐仍可构造完整前置；战役选目标不会由此回派炼铁。
        mid_state = self._empty_state()
        mid_state.set_inventory({
            "items": [
                {"name": "stone_pickaxe", "count": 1, "slot": 0},
                {"name": "stone_sword", "count": 1, "slot": 1},
                {"name": "oak_log", "count": 4, "slot": 2},
                {"name": "cobblestone", "count": 8, "slot": 3},
            ]
        })
        ranked_mid = rank_actionable_goals(
            mid_state,
            all_active,
            completed_advs={"minecraft:story/mine_stone", "minecraft:story/upgrade_tools"},
            target_goal="shiny_gear", allow_diamond_prereqs=True,
        )
        step_ids = [s.step_goal.id for s in ranked_mid]
        self.assertEqual(ranked_mid[0].step_goal.id, "prep_furnace")
        self.assertEqual(ranked_mid[0].root_goal.id, "shiny_gear")
        self.assertLess(step_ids.index("prep_furnace"), step_ids.index("breed_an_animal"))

    def test_redstone_goals_rank_iron_tools_before_the_direct_step(self):
        state = self._empty_state()
        completed = {"minecraft:story/smelt_iron"}
        for goal_id, cost in (("use_lodestone", 35.0), ("crafters_crafting_crafters", 120.0)):
            active = resolve_active_goals(GOALS, target_goal=goal_id)
            for pick, chain in (("stone_pickaxe", ["iron_tools", goal_id]), ("diamond_pickaxe", [goal_id])):
                with self.subTest(goal=goal_id, pick=pick):
                    stock = [{"name": pick, "count": 1}]
                    if goal_id == "use_lodestone":
                        stock.extend({"name": name, "count": 1} for name in ("compass", "lodestone"))
                    state.set_inventory({"items": stock})
                    step = rank_actionable_goals(state, active, completed_advs=completed, target_goal=goal_id)[0]
                    self.assertEqual([node.id for node in step.chain], chain)
                    if pick == "diamond_pickaxe":
                        self.assertEqual(step.path_cost, cost)

    def test_ready_score_goals_outrank_the_earned_diamond_pickaxe_rebuild(self):
        core = "prep_diamond_pickaxe"
        completed = {
            f"minecraft:story/{adv}" for adv in
            ("upgrade_tools", "smelt_iron", "iron_tools", "mine_diamond", "shiny_gear", "obtain_armor")
        }
        base = {"iron_pickaxe": 1, "shield": 1, "bucket": 1, "cooked_beef": 6,
                "oak_log": 4, "stick": 2, "crafting_table": 2, "iron_boots": 1}
        crafter = {"crafter": 1, "hopper": 1, "iron_ingot": 5, "dropper": 1, "redstone": 2, "lever": 1}
        enchant = {"diamond": 2, "obsidian": 4, "book": 1, "lapis_lazuli": 1}
        for goal_id, stock, missing, xp, hostile in (
            ("use_lodestone", {"compass": 1, "lodestone": 1}, None, 1, None),
            ("use_lodestone", {"compass": 1, "lodestone": 1}, "lodestone", 1, None),
            ("use_lodestone", {"compass": 1, "lodestone": 1}, None, 1, {"dist": 5}),
            ("crafters_crafting_crafters", crafter, None, 1, None),
            ("crafters_crafting_crafters", crafter, "redstone", 1, None),
            ("crafters_crafting_crafters", crafter, None, 1, {"dist": 5}),
            ("enchant_item", enchant, None, 1, None),
            ("enchant_item", enchant, "book", 1, None),
            ("enchant_item", enchant, None, 1, {"dist": 5}),
            ("enchant_item", {"enchanting_table": 1, "lapis_lazuli": 1}, None, 1, None),
            ("enchant_item", {"enchanting_table": 1, "lapis_lazuli": 1}, None, 0, None),
            ("enchant_item", {"enchanting_table": 1, "lapis_lazuli": 1}, "lapis_lazuli", 1, None),
            ("make_sign_glow", {"glow_ink_sac": 1}, None, 1, None),
            ("make_sign_glow", {"glow_ink_sac": 1}, "glow_ink_sac", 1, None),
            ("make_sign_glow", {"glow_ink_sac": 1}, None, 1, {"dist": 5}),
        ):
            with self.subTest(goal=goal_id, stock=stock, missing=missing, xp=xp, hostile=hostile):
                state = self._empty_state()
                state.set_status({**state.st, "dimension": "overworld", "is_day": True, "time_of_day": 6000,
                                  "on_ground": True, "xp_level": xp, "nearest_hostile": hostile})
                state.set_inventory({"items": [
                    {"name": name, "count": count, **({"durability": [250, 250]} if name == "iron_pickaxe" else {})}
                    for name, count in {**base, **stock}.items() if name != missing
                ]})
                if goal_id == "make_sign_glow":
                    memo_for(state).record_seen("sign", "oak_sign", (2, 64, 0))
                planner = RulePlanner(target_goal=core)
                planner.completed_advancements.update(completed)
                skill, why = planner.expand_objective_skill(state)
                self.assertEqual(skill.name if skill else why, "mine_diamond")

                candidates, suspended = collect_objective_candidates(state, completed_advs=completed)
                eligible = [c.goal_id for c in candidates]
                ranked = [s.step_goal.id for s in rank_actionable_goals(state, GOALS, completed_advs=completed)]
                # C-1562: the earned diamond pick is no longer a strategic target, but its
                # tactical rebuild still competes in the ranked step list.
                self.assertNotIn(core, eligible)
                ready = missing is None and xp > 0 and hostile is None
                if ready:
                    self.assertIn(goal_id, eligible, suspended)
                    self.assertLess(ranked.index(goal_id), ranked.index(core))
                else:
                    self.assertNotIn(goal_id, eligible)
                    self.assertIn(goal_id, [s.goal_id for s in suspended])
                    self.assertNotIn(goal_id, ranked[:ranked.index(core)])

    def test_ready_score_goal_does_not_overtake_sleep_or_pick_restoration(self):
        completed = {
            f"minecraft:story/{adv}" for adv in
            ("upgrade_tools", "smelt_iron", "iron_tools", "mine_diamond", "shiny_gear", "obtain_armor")
        }
        for expected_first, is_day, extra in (
            ("sleep_in_bed", False, {"white_bed": 1, "iron_pickaxe": 1}),
            ("iron_tools", True, {"iron_ingot": 3}),
        ):
            with self.subTest(first=expected_first):
                state = self._empty_state()
                state.set_status({**state.st, "dimension": "overworld", "is_day": is_day,
                                  "time_of_day": 6000 if is_day else 15000, "on_ground": True, "xp_level": 1})
                stock = {"enchanting_table": 1, "lapis_lazuli": 1, "iron_boots": 1, "stick": 2,
                         "crafting_table": 1, **extra}
                state.set_inventory({"items": [{"name": name, "count": count} for name, count in stock.items()]})
                candidates, _ = collect_objective_candidates(state, completed_advs=completed)
                ranked = rank_actionable_goals(state, GOALS, completed_advs=completed)
                for ordered in ([c.goal_id for c in candidates], [s.step_goal.id for s in ranked]):
                    self.assertLess(ordered.index(expected_first), ordered.index("enchant_item"))

    def test_iron_stage_ranks_pickaxe_then_funded_armor_before_diamond(self):
        completed = {"minecraft:story/smelt_iron"}
        state = self._empty_state()
        state.set_status({**state.st, "is_day": True})
        memo_for(state).record_seen("lava_source", "lava", [5, 64, 0])
        for stock, first in (
            ({"iron_ingot": 10}, "iron_tools"),
            ({"iron_pickaxe": 1, "iron_ingot": 7}, "obtain_armor"),
            ({"iron_pickaxe": 1, "iron_boots": 1, "iron_ingot": 3}, "mine_diamond"),
        ):
            with self.subTest(stock=stock):
                items = {"stone_pickaxe": 1, "stone_sword": 1, "oak_log": 4, "stick": 2,
                         "furnace": 1, "cooked_beef": 6, "bucket": 1, **stock}
                state.set_inventory({"items": [
                    {"name": k, "count": v, **({"durability": [79, 250]} if k == "iron_pickaxe" else {})}
                    for k, v in items.items()
                ]})
                ranked = rank_actionable_goals(state, GOALS, completed_advs=completed)
                ids = [s.step_goal.id for s in ranked]
                self.assertEqual(ids[0], first)
                self.assertEqual(ranked[0].root_goal.id, first)
                if stock.get("iron_pickaxe") and not stock.get("iron_boots"):
                    self.assertLess(ids.index("obtain_armor"), ids.index("mine_diamond"))
                if first == "mine_diamond":
                    self.assertLess(ids.index("mine_diamond"), ids.index("lava_bucket"))
                self.assertIn("lava_bucket", ids)

    def test_campaign_crafts_the_full_loadout_before_optional_work(self):
        for strategy, day in (("legacy", True), ("rule", True), ("rule", False)):
            with self.subTest(strategy=strategy, day=day):
                state = self._empty_state()
                # A full iron pick covers descent from here; test the loadout, not departure restock.
                state.set_status({**state.st, "dimension": "overworld", "is_day": day,
                                  "on_ground": True, "in_water": False,
                                  "time_of_day": 6000 if day else 15000, "pos": [0.5, 8.0, 0.5]})
                if not day:
                    memo_for(state).set_mine_shaft((-56, 64, 0), lowest_y=8, lowest_pos=(0, 8, 0), heading=(1, 0))
                base_items = {"stone_pickaxe": 1, "stone_axe": 1, "stone_sword": 1, "crafting_table": 1,
                              "furnace": 1, "oak_planks": 6, "coal": 2, "wheat_seeds": 1,
                              "cooked_beef": 4}
                planner = CampaignPlanner(strategy=strategy, min_verified="live")

                def choose(p, *, armor=None, **items):
                    state.set_inventory({"items": [
                        {"name": name, "count": count} for name, count in {**base_items, **items}.items()
                    ], "armor": {slot: {"name": name, "count": 1} for slot, name in (armor or {}).items()}})
                    skill = p.select(state, []).skill
                    self.assertIsNotNone(skill)
                    return skill

                starter = CampaignPlanner(target_goal="smelt_iron", min_verified="live") if day else planner
                skill = choose(starter)
                self.assertEqual((skill.name, skill.args["count"]), ("smelt_iron", 12))
                planner.record_skill_outcome(skill.name, ok=True, completed_advs=("minecraft:story/smelt_iron",))
                # Keep prospecting unavailable so this case exercises equipment selection.
                planner.record_environment_block(
                    MineDiamond(count=4),
                    EnvBlocked("附近暂无可达钻石", missing_predicate="reachable_diamond",
                               searched_volume="附近矿道", wake_on="cooldown", retry_after_s=1200),
                    state,
                )

                for stock, expected in (
                    ({"iron_ingot": 10}, ("craft_iron_gear", "iron_pickaxe")),
                    ({"iron_ingot": 7, "iron_pickaxe": 1}, ("craft_iron_gear", "iron_helmet")),
                    ({"iron_ingot": 4, "iron_pickaxe": 1, "armor": {"head": "iron_helmet"}},
                     ("craft_iron_gear", "bucket")),
                    ({"iron_ingot": 4, "iron_pickaxe": 1, "armor": {"head": "iron_helmet"}, "bucket": 1},
                     ("craft_iron_gear", "bucket")),
                    ({"iron_ingot": 1, "iron_pickaxe": 1, "armor": {"head": "iron_helmet"}, "bucket": 2},
                     ("craft_iron_gear", "shield")),
                    ({"iron_ingot": 11, "iron_pickaxe": 1, "shield": 1, "bucket": 2,
                      "armor": {"head": "iron_helmet"}},
                     ("craft_iron_gear", "iron_chestplate")),
                    ({"iron_ingot": 10, "iron_pickaxe": 1, "shield": 1, "bucket": 2,
                      "armor": {"head": "iron_helmet", "chest": "iron_chestplate"}},
                     ("craft_iron_gear", "iron_leggings")),
                    ({"diamond": 4, "iron_pickaxe": 1, "iron_boots": 1, "shield": 1},
                     ("craft_diamond_gear", "diamond_boots")),
                    ({"diamond": 3, "iron_pickaxe": 1, "armor": {"feet": "diamond_boots"}, "shield": 1},
                     ("craft_diamond_gear", "diamond_pickaxe")),
                ):
                    skill = choose(planner, **stock)
                    self.assertEqual((skill.name, skill.args.get("item")), expected)
                    planner.record_skill_outcome(skill.name, ok=True)

    def test_iron_trip_budget(self):
        self.assertEqual(GOAL_MAP["smelt_iron"].budget_s, 540.0)

    def test_healthy_night_planner_does_not_spend_the_first_ingot_on_a_shield(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": False, "time_of_day": 15000})
        state.set_inventory({"items": [
            {"name": name, "count": count} for name, count in
            {"iron_ingot": 1, "stone_pickaxe": 1, "oak_planks": 6, "crafting_table": 1}.items()
        ]})
        planner = CampaignPlanner(strategy="rule", min_verified="live")
        # Isolate lease priority from the separate first-pickaxe spending reserve.
        planner.rules.completed_advancements.add("minecraft:story/iron_tools")
        book = lease_book_for(state)
        with patch.object(book, "_clock", return_value=100.0) as clock:
            book.register_lease((1, 64, 0), input_item="raw_iron", count=9, ready_at=190.0)
            waiting = planner.select(state, []).skill
            self.assertNotEqual(waiting.args.get("item") if waiting else None, "shield")
            clock.return_value = 190.0
            pickup = planner.select(state, []).skill
            self.assertIsNotNone(pickup)
            self.assertEqual(pickup.name, "smelt_iron")
            self.assertTrue(pickup.args["collect_only"])

    def test_opportunity_roots_require_a_trim_template_or_pumpkin(self):
        state = self._empty_state()
        state.set_status({**state.st, "on_ground": True})
        trim, golem = "trim_with_any_armor_pattern", "summon_iron_golem"
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", trim, golem))
        post_diamond = ("minecraft:story/smelt_iron", "minecraft:story/mine_diamond")

        def rank(completed=(), **items):
            state.set_inventory({"items": [{"name": name, "count": count} for name, count in items.items()]})
            return {step.root_goal.id: step.path_cost for step in rank_actionable_goals(
                state, ledger, completed_advs=completed,
            )}

        for completed in ((), post_diamond):
            ranked = rank(completed, netherite_upgrade_smithing_template=1, iron_boots=1, iron_block=4, stone_pickaxe=1)
            self.assertNotIn(trim, ranked)
            self.assertNotIn(golem, ranked)
        self.assertEqual(rank(**{"minecraft:coast_armor_trim_smithing_template": 1}, iron_boots=1)[trim], 60)
        for head in ("pumpkin", "carved_pumpkin"):
            self.assertEqual(rank(post_diamond, **{head: 1}, iron_block=4, shears=1, stone_pickaxe=1)[golem], 110)

    def test_diamond_chain_cost_includes_both_mining_and_armor(self):
        state = self._empty_state()
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1}]})
        ledger = tuple(GOAL_MAP[gid] for gid in ("mine_diamond", "shiny_gear"))
        chain = rank_actionable_goals(state, ledger, target_goal="shiny_gear")[0]
        self.assertEqual(chain.step_goal.id, "mine_diamond")
        self.assertEqual(chain.path_cost, 355.0)
        after_diamond = rank_actionable_goals(
            state, ledger, completed_advs={"minecraft:story/mine_diamond"}
        )[0]
        self.assertEqual(after_diamond.step_goal.id, "shiny_gear")
        self.assertEqual(after_diamond.path_cost, 95.0)

    def test_sleep_ranking_distinguishes_missing_wool_sheep_and_ready_bed(self):
        state = self._empty_state()
        state.set_status({**state.st, "is_day": False})
        ledger = tuple(GOAL_MAP[gid] for gid in ("sleep_in_bed", "plant_seed", "breed_an_animal"))

        def sleep_index():
            return [s.step_goal.id for s in rank_actionable_goals(state, ledger)].index("sleep_in_bed")

        state.set_inventory({"items": [{"name": "white_wool", "count": 2}, {"name": "iron_boots", "count": 1}]})
        self.assertEqual(sleep_index(), 2)
        memo = memo_for(state)
        memo.record_landmark("sheep_flock", state.pos, dimension="the_nether")
        self.assertEqual(sleep_index(), 2)
        for items in ({"white_wool": 3}, {"white_bed": 1}, {"white_wool": 2, "red_wool": 1, "white_dye": 1}):
            with self.subTest(items=items):
                state.set_inventory({"items": [{"name": k, "count": v} for k, v in items.items()]})
                self.assertEqual(
                    rank_actionable_goals(state, GOALS, completed_advs=(), memo=memo)[0].root_goal.id,
                    "sleep_in_bed",
                )
        state.set_inventory({"items": []})
        memo.record_landmark("sheep_flock", state.pos, dimension="overworld")
        self.assertEqual(sleep_index(), 0)

    def test_daytime_hunt_keeps_its_own_opportunity_gate(self):
        state = self._empty_state()
        state.set_status({**state.st, "is_day": True})
        state.set_inventory({"items": [
            {"name": "stone_sword", "count": 1}, {"name": "cooked_beef", "count": 6},
        ]})
        ledger = (GOAL_MAP["breed_an_animal"], GOAL_MAP["kill_a_mob"])
        self.assertEqual(rank_actionable_goals(state, ledger)[0].step_goal.id, "breed_an_animal")
        state.set_status({**state.st, "nearest_hostile": {"name": "zombie", "dist": 6.0}})
        self.assertEqual(rank_actionable_goals(state, ledger)[0].step_goal.id, "kill_a_mob")

    def test_bow_and_rod_wait_for_a_string_source_even_in_surface_daylight(self):
        for y, day_fields in (
            (33, {"is_day": True}),
            (64, {"is_day": False}),
            (64, {}),
            (64, {"is_day": True}),
        ):
            with self.subTest(y=y, day_fields=day_fields):
                state = self._empty_state()
                state.set_status({**state.st, "pos": [0.5, y, 0.5], "dimension": "overworld",
                                  "on_ground": True, **day_fields})
                state.set_inventory({"items": [{"name": "stone_sword", "count": 1}]})
                if y == 33:
                    memo_for(state).set_mine_shaft((0, 64, 0), lowest_pos=(0, 33, 0))
                ledger = (GOAL_MAP["shoot_arrow"], GOAL_MAP["fishy_business"])
                for goal in ledger:
                    self.assertFalse(goal_opportunity_available(goal, state), goal.id)
                self.assertEqual(rank_actionable_goals(state, ledger), [])

    def test_bow_and_rod_string_gate_recovers_with_stock_or_nearby_mineshaft(self):
        for goal_id, gear, needed in (("shoot_arrow", "bow", 3), ("fishy_business", "fishing_rod", 2)):
            with self.subTest(goal=goal_id):
                state = self._empty_state()
                state.set_status({**state.st, "pos": [0.5, 33, 0.5], "dimension": "overworld",
                                  "is_day": False, "on_ground": True})
                memo = memo_for(state)
                memo.set_mine_shaft((0, 64, 0), lowest_pos=(0, 33, 0))
                memo.record_landmark("mineshaft", (7, 59, 0))  # Outside even the known-mine window.
                sword = {"name": "stone_sword", "count": 1}
                goal = GOAL_MAP[goal_id]

                for item, count, expected in (
                    ("string", needed - 1, False),
                    ("string", needed, True),
                    (gear, 1, True),
                ):
                    state.set_inventory({"items": [sword, {"name": item, "count": count}]})
                    self.assertEqual(goal_opportunity_available(goal, state, memo=memo), expected, item)

                state.set_inventory({"items": [sword]})
                memo.record_landmark("mineshaft", (7, 43, 0))
                self.assertTrue(goal_opportunity_available(goal, state, memo=memo))

    def test_string_goals_dispatch_with_exact_recipe_or_finished_gear_before_first_kill(self):
        for goal_id, gear, count, ingredients in (
            ("fishy_business", "fishing_rod", 2, {"stick": 3}),
            ("shoot_arrow", "bow", 3, {"stick": 3, "arrow": 1}),
            ("ol_betsy", "crossbow", 2, {"stick": 5, "iron_ingot": 4, "tripwire_hook": 1, "arrow": 1}),
        ):
            with self.subTest(goal=goal_id):
                state = self._empty_state()
                state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
                memo_for(state).record_landmark("mineshaft", (7, 64, 0))
                items = {"stone_pickaxe": 1, "stone_sword": 1, **ingredients}
                planner = RulePlanner(target_goal=goal_id, min_verified="offline")
                if goal_id == "ol_betsy":
                    planner.record_skill_outcome("smelt_iron", ok=True, completed_advs={"minecraft:story/smelt_iron"})
                for stock, action in (
                    ({"string": count - 1}, "gather_string"),
                    ({"string": count}, GOAL_MAP[goal_id].skill),
                    ({gear: 1}, GOAL_MAP[goal_id].skill),
                ):
                    state.set_inventory({"items": [{"name": k, "count": v} for k, v in {**items, **stock}.items()]})
                    skill, reason = planner.expand_objective_skill(state)
                    self.assertIsNotNone(skill, reason)
                    self.assertEqual(skill.name, action, reason)
                    if action == "gather_string":
                        self.assertEqual(skill.args["count"], count)

    def test_pillager_fallback_needs_two_strings_or_one_crossbow(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
        goal = GOAL_MAP["whos_the_pillager_now"]
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id, min_verified="offline")
        memo_for(state).record_landmark("pillager_outpost", (5, 64, 0))
        ingredients = {"arrow": 2, "stone_sword": 1, "iron_ingot": 1, "tripwire_hook": 1, "stick": 3}
        state.set_inventory({"items": [{"name": k, "count": v} for k, v in {**ingredients, "string": 1}.items()]})
        self.assertIsNone(planner.expand_objective_skill(state)[0])
        memo_for(state).record_landmark("mineshaft", (7, 64, 0))
        for stock, action in (
            ({"string": 1}, "gather_string"),
            ({"string": 2}, "biome_quick_action"),
            ({"crossbow": 1}, "biome_quick_action"),
        ):
            with self.subTest(stock=stock):
                state.set_inventory({"items": [{"name": k, "count": v} for k, v in {**ingredients, **stock}.items()]})
                skill, reason = planner.expand_objective_skill(state)
                self.assertIsNotNone(skill, reason)
                self.assertEqual(skill.name, action, reason)
                if action == "gather_string":
                    self.assertEqual(skill.args["count"], 2)

    def test_ready_crossbow_ranks_first_without_a_kill_despite_stale_telemetry(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
        ledger = tuple(GOAL_MAP[gid] for gid in ("plant_seed", "smelt_iron", "kill_a_mob", "ol_betsy"))
        completed = {"minecraft:story/smelt_iron"}
        # The competitor beats the unweighted 15/25 shot even without the sword/food penalty.
        telemetry = {
            "plant_seed": {"episodes": 4, "hits": 4, "hit_rate": 1.0, "p50_elapsed_s": 5.0},
            "ol_betsy": {"episodes": 8, "hits": 1, "hit_rate": 0.125, "p50_elapsed_s": 140.0},
        }
        recipe = {"string": 2, "iron_ingot": 2, "arrow": 1, "oak_log": 2}
        for stock in (
            recipe,
            {"crossbow": 1, "flint": 1, "stick": 1, "feather": 1},
            *({"crossbow": 1, ammo: 1} for ammo in ("arrow", "spectral_arrow", "tipped_arrow", "firework_rocket")),
        ):
            with self.subTest(stock=stock):
                state.set_inventory({"items": [{"name": name, "count": count} for name, count in stock.items()]})
                ranked = rank_actionable_goals(state, ledger, completed_advs=completed, telemetry=telemetry)
                self.assertEqual([step.root_goal.id for step in ranked[:2]], ["ol_betsy", "plant_seed"])
                self.assertEqual([goal.id for goal in ranked[0].chain], ["ol_betsy"])
                self.assertEqual(ranked[0].path_cost, 25.0)

        for stock in (
            {**recipe, "iron_ingot": 1},
            {"crossbow": 1, "arrow": 1, "spectral_arrow": 1},
        ):
            with self.subTest(stock=stock):
                state.set_inventory({"items": [{"name": name, "count": count} for name, count in stock.items()]})
                self.assertGreater(effective_goal_cost(GOAL_MAP["ol_betsy"], telemetry, state=state), 25.0)

    def test_daytime_missing_crossbow_needs_a_usable_string_lead(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
        stock = {"string": 1, "iron_ingot": 2, "arrow": 1, "oak_log": 2, "stone_sword": 1, "cooked_beef": 6}
        state.set_inventory({"items": [{"name": name, "count": count} for name, count in stock.items()]})
        ledger = tuple(GOAL_MAP[gid] for gid in ("plant_seed", "smelt_iron", "ol_betsy"))
        for mob in (None, "zombie", "minecraft:spider", "pillager"):
            with self.subTest(mob=mob):
                nearest = {"id": 1, "name": mob, "dist": 6.0} if mob else None
                state.set_status({**state.st, "nearest_hostile": nearest})
                ranked = rank_actionable_goals(state, ledger, completed_advs={"minecraft:story/smelt_iron"})
                roots = {step.root_goal.id for step in ranked}
                self.assertIn("plant_seed", roots)
                self.assertNotIn("ol_betsy", roots)

        state.set_status({**state.st, "nearest_hostile": None})
        memo = memo_for(state)
        memo.record_objective_entities(state.world_scope(), [
            {"id": 1, "type": "hostile", "name": "spider", "pos": [8.5, 64, 0.5], "health": 16},
        ])
        ranked = rank_actionable_goals(state, ledger, completed_advs={"minecraft:story/smelt_iron"}, memo=memo)
        self.assertIn("ol_betsy", {step.root_goal.id for step in ranked})

    def test_shoot_arrow_waits_for_a_string_source_day_and_night(self):
        for is_day in (True, False):
            with self.subTest(is_day=is_day):
                state = self._empty_state()
                state.set_status({**state.st, "dimension": "overworld", "is_day": is_day, "on_ground": True})
                state.set_inventory({"items": [{"name": k, "count": v} for k, v in {
                    "stone_sword": 1, "stone_pickaxe": 1, "string": 1, "stick": 3, "arrow": 1, "cooked_beef": 6,
                }.items()]})
                side, shoot = (GOAL_MAP[gid] for gid in ("plant_seed", "shoot_arrow"))
                ledger = (side, shoot)
                memo = memo_for(state)

                def ranked():
                    return rank_actionable_goals(state, ledger, memo=memo)

                def candidate():
                    menu, _ = collect_objective_candidates(state, ledger=ledger, focus_goals=(shoot.id,))
                    return next((item for item in menu if item.goal_id == shoot.id), None)

                self.assertIsNone(candidate())
                before = ranked()
                self.assertNotIn(shoot.id, {step.root_goal.id for step in before})
                self.assertEqual(before[0].root_goal.id, side.id)
                memo.record_landmark("mineshaft", (7, 64, 0))
                self.assertIsNotNone(candidate())
                self.assertIn(shoot.id, {step.root_goal.id for step in ranked()})

    def test_night_betsy_needs_less_priority_without_a_local_mineshaft(self):
        state = self._empty_state()
        state.set_status({**state.st, "pos": [0.5, 31, 0.5], "dimension": "overworld",
                          "is_day": False, "on_ground": True})
        state.set_inventory({"items": [{"name": "stone_sword", "count": 1}]})
        goal = GOAL_MAP["ol_betsy"]
        memo = memo_for(state)
        memo.record_landmark("mineshaft", (7, 64, 0))

        def weight():
            return survival_readiness_multiplier(goal, goal, state, (), memo=memo)

        without_source = weight()
        memo.record_landmark("mineshaft", (7, 31, 0))
        self.assertAlmostEqual(without_source, weight() * 0.05)

    def test_night_betsy_needs_a_local_mineshaft_when_short_on_string(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": False, "on_ground": True})
        goal = GOAL_MAP["ol_betsy"]
        ledger = (GOAL_MAP["plant_seed"], GOAL_MAP["smelt_iron"], goal)
        stock = [{"name": "stone_sword", "count": 1}, {"name": "stone_pickaxe", "count": 1}]
        state.set_inventory({"items": stock})
        self.assertFalse(goal_opportunity_available(goal, state))
        menu, _ = collect_objective_candidates(
            state, ledger=ledger, completed_advs={"minecraft:story/smelt_iron"},
        )
        self.assertNotIn(goal.id, {candidate.goal_id for candidate in menu})

        state.set_inventory({"items": [*stock, {"name": "arrow", "count": 1}]})
        memo = memo_for(state)
        memo.record_objective_entities(state.world_scope(), [
            {"id": 1, "type": "hostile", "name": "spider", "pos": [8.5, 64, 0.5], "health": 16},
        ])
        self.assertFalse(goal_opportunity_available(goal, state))
        memo.record_landmark("mineshaft", (7, 64, 0))
        self.assertTrue(goal_opportunity_available(goal, state))

    def test_unloaded_crossbow_needs_a_nearby_arrow_hunt(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": False, "on_ground": True})
        state.set_inventory({"items": [
            {"name": "crossbow", "count": 1}, {"name": "stone_sword", "count": 1},
        ]})
        goal = GOAL_MAP["ol_betsy"]
        memo = memo_for(state)
        memo.record_landmark("mineshaft", (7, 64, 0))  # A string lead does not provide ammunition.
        for nearest, expected in (
            (None, False),
            ({"name": "pillager", "dist": 8.0}, False),
            ({"name": "skeleton", "dist": 18.0}, False),
            ({"name": "minecraft:skeleton", "dist": 8.0}, True),
        ):
            with self.subTest(nearest=nearest):
                state.set_status({**state.st, "nearest_hostile": nearest})
                self.assertEqual(goal_opportunity_available(goal, state), expected)

        state.set_status({**state.st, "nearest_hostile": {"name": "zombie", "dist": 7.0}})
        memo.record_objective_entities(state.world_scope(), [
            {"id": 1, "type": "hostile", "name": "skeleton", "pos": [8.5, 64, 0.5], "health": 20},
        ])
        self.assertTrue(goal_opportunity_available(goal, state))

    def test_betsy_uses_prep_cost_until_a_shot_is_ready(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": False, "on_ground": True})
        goal = GOAL_MAP["ol_betsy"]
        telemetry = {goal.id: {"episodes": 4, "hits": 4, "hit_rate": 1.0, "p50_elapsed_s": 25.0}}
        self.assertGreaterEqual(effective_goal_cost(goal, state=state), 150.0)
        self.assertGreaterEqual(effective_goal_cost(goal, telemetry, state=state), 150.0)

        state.set_inventory({"items": [
            {"name": "crossbow", "count": 1}, {"name": "firework_rocket", "count": 1},
        ]})
        self.assertTrue(goal_opportunity_available(goal, state))
        self.assertEqual(effective_goal_cost(goal, telemetry, state=state), 25.0)

    def test_crossbow_tactics_smelt_missing_iron_but_do_not_recraft_a_carried_crossbow(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
        ledger = tuple(GOAL_MAP[gid] for gid in ("smelt_iron", "kill_a_mob", "ol_betsy"))
        planner = RulePlanner(ledger=ledger, target_goal="ol_betsy")
        planner.record_skill_outcome("smelt_iron", ok=True, completed_advs={"minecraft:story/smelt_iron"})

        # Two healthy picks satisfy the existing reserve without leaving extra recipe iron.
        picks = [{"name": "iron_pickaxe", "count": 1, "durability": [250, 250], "slot": slot}
                 for slot in (0, 1)]
        furnace = {"furnace": 1, "raw_iron": 2, "coal": 1}
        recipe = {"string": 2, "arrow": 1, "oak_log": 2}
        for stock, expected in (
            ({**furnace, **recipe}, "smelt_iron"),
            ({**recipe, "iron_ingot": 2}, "fire_crossbow"),
            ({**furnace, "crossbow": 1, "arrow": 1}, "fire_crossbow"),
            # A blocked shot must not fall through to resupplying parts for a second crossbow.
            ({**furnace, "crossbow": 1, "arrow": 1, "spectral_arrow": 1}, None),
        ):
            with self.subTest(stock=stock):
                state.set_inventory({"items": [
                    *picks, *({"name": name, "count": count} for name, count in stock.items()),
                ]})
                skill, reason = planner.expand_objective_skill(state)
                self.assertEqual(skill.name if skill else None, expected, reason)
                if expected == "smelt_iron":
                    self.assertEqual(skill.args["count"], 2)

    def test_ready_crossbow_does_not_bypass_combat_safety(self):
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
        state.set_inventory({"items": [{"name": "crossbow", "count": 1}, {"name": "arrow", "count": 1}]})
        planner = RulePlanner(ledger=(GOAL_MAP["smelt_iron"], GOAL_MAP["ol_betsy"]), target_goal="ol_betsy")
        planner.record_skill_outcome("smelt_iron", ok=True, completed_advs={"minecraft:story/smelt_iron"})
        skill, reason = planner.expand_objective_skill(state)
        self.assertIsNotNone(skill, reason)
        self.assertEqual(skill.name, "fire_crossbow")

        healthy_status = state.snapshot()
        for unsafe in ({"health": 13}, {"on_ground": False}, {"in_water": True}):
            with self.subTest(unsafe=unsafe):
                state.set_status({**healthy_status, **unsafe})
                skill, reason = planner.expand_objective_skill(state)
                self.assertIsNone(skill, reason)

    def test_plant_seed_ranks_higher_only_for_supported_early_seeds(self):
        state = self._empty_state()
        state.set_status({**state.st, "is_day": True})
        ledger = tuple(GOAL_MAP[gid] for gid in ("plant_seed", "breed_an_animal"))
        for item, expected in (
            ("carrot", "breed_an_animal"), ("wheat_seeds", "plant_seed"),
            ("pumpkin_seeds", "plant_seed"), ("melon_seeds", "plant_seed"), ("beetroot_seeds", "plant_seed"),
        ):
            with self.subTest(item=item):
                state.set_inventory({"items": [{"name": item, "count": 1}]})
                self.assertEqual(rank_actionable_goals(state, ledger)[0].root_goal.id, expected)

    def test_held_seed_outranks_iron_without_charging_for_seed_search(self):
        state = self._empty_state()
        state.set_status({**state.st, "is_day": True, "on_ground": True})
        ledger = tuple(GOAL_MAP[gid] for gid in ("prep_wood", "smelt_iron", "plant_seed"))
        logs = {"name": "oak_log", "count": 4}
        telemetry = {"plant_seed": {"episodes": 6, "hits": 1, "hit_rate": 0.25, "p50_elapsed_s": 100.0}}

        def ranked():
            return rank_actionable_goals(state, ledger, telemetry=telemetry)

        state.set_inventory({"items": [logs]})
        self.assertEqual(ranked()[0].root_goal.id, "smelt_iron")
        state.set_inventory({"items": [logs, {"name": "wheat_seeds", "count": 1}]})
        plant, iron = ranked()
        self.assertEqual((plant.root_goal.id, plant.path_cost, plant.marginal_roi), ("plant_seed", 25.0, 0.2))
        self.assertEqual((iron.root_goal.id, iron.path_cost), ("smelt_iron", 180.0))
        menu, _ = collect_objective_candidates(state, ledger=ledger, focus_goals=("plant_seed",), telemetry=telemetry)
        self.assertEqual([(c.goal_id, c.est_remaining_cost_s) for c in menu], [("plant_seed", 25.0)])
        state.invalidate_inventory()
        self.assertEqual(ranked()[0].root_goal.id, "smelt_iron")

    def test_must_hold_for_children_rebuilds_tools_when_keep_inventory_false(self):
        state = self._empty_state()
        # 模拟本局早已拿过 mine_stone 与 upgrade_tools 服务端进度，但死亡掉落后当前空包
        planner = RulePlanner(target_goal="prep_furnace")
        planner.completed_advancements.update({
            "minecraft:story/mine_stone",
            "minecraft:story/upgrade_tools",
        })
        dec = planner.choose(state)
        self.assertIsNotNone(dec.skill)
        self.assertEqual(dec.skill.name, "gather_wood")
        gap = diagnose_goal_gap(GOAL_MAP["prep_furnace"], state, planner.completed_advancements)
        self.assertIn("prep_wooden_pickaxe", gap["missing_prereqs"])
        self.assertIn("upgrade_tools", gap["missing_prereqs"])

    def test_empirical_telemetry_dynamically_reranks_goals_and_loads_json(self):
        custom_ledger = (
            GoalSpec(
                id="goal_fast_static",
                title="静态看似快实测慢",
                tier="T1",
                score=10,
                skill="gather_wood",
                skill_args=(("count", 2),),
                est_cost_s=20.0,
                stage="graduated",
            ),
            GoalSpec(
                id="goal_slow_static",
                title="静态看似慢实测极快",
                tier="T1",
                score=10,
                skill="scout_island",
                skill_args=(("radius", 24),),
                est_cost_s=80.0,
                stage="graduated",
            ),
        )
        state = self._empty_state()

        # 无遥测时：按静态 est_cost_s 排序，goal_fast_static (10/20=0.5) > goal_slow_static (10/80=0.125)
        r_static = rank_actionable_goals(state, custom_ledger)
        self.assertEqual([x.step_goal.id for x in r_static], ["goal_fast_static", "goal_slow_static"])

        # 写入实测遥测文件：goal_fast_static 命中率低且慢，goal_slow_static 100% 命中且仅 12s
        with tempfile.TemporaryDirectory() as tmp:
            tel_path = Path(tmp) / "goal_cost_table.json"
            tel_path.write_text(
                json.dumps({
                    "goals": {
                        "goal_fast_static": {"episodes": 6, "hits": 2, "hit_rate": 0.25, "p50_elapsed_s": 50.0},
                        "goal_slow_static": {"episodes": 6, "hits": 6, "hit_rate": 1.0, "p50_elapsed_s": 12.0},
                    }
                }),
                encoding="utf-8",
            )
            telemetry = load_goal_telemetry(tel_path)
            self.assertEqual(load_goal_telemetry(Path(tmp) / "missing.json"), {})

        self.assertAlmostEqual(effective_goal_cost(custom_ledger[0], telemetry), 200.0)
        self.assertAlmostEqual(effective_goal_cost(custom_ledger[1], telemetry), 12.0)

        r_emp = rank_actionable_goals(state, custom_ledger, telemetry=telemetry)
        self.assertEqual([x.step_goal.id for x in r_emp], ["goal_slow_static", "goal_fast_static"])

    def test_per_episode_stop_loss_max_fails_and_budget_skips_to_next_goal(self):
        custom_ledger = (
            GoalSpec(
                id="opt_high_roi",
                title="高分但本局卡死支线",
                tier="T2",
                score=30,
                skill="gather_wood",
                skill_args=(("count", 4),),
                budget_s=60.0,
                max_fails_per_ep=2,
                stop_loss=True,
                est_cost_s=25.0,
                stage="graduated",
            ),
            GoalSpec(
                id="opt_steady_backup",
                title="稳健次选目标",
                tier="T1",
                score=10,
                skill="scout_island",
                skill_args=(("radius", 24),),
                budget_s=120.0,
                max_fails_per_ep=3,
                stop_loss=True,
                est_cost_s=25.0,
                stage="graduated",
            ),
        )
        state = self._empty_state()
        planner = CampaignPlanner(mode="campaign", min_verified="offline", ledger=custom_ledger)
        planner.rules.completed_advancements.add("minecraft:story/iron_tools")

        # 初始选择高 ROI 支线 opt_high_roi
        d1 = planner.select(state, [])
        self.assertEqual(d1.skill.name, "gather_wood")
        planner.record_skill_outcome("gather_wood", ok=False, elapsed_s=15.0)
        skill_base._COOLDOWN.clear()

        # 第 2 次失败触及 max_fails_per_ep=2 -> 自动止损跳过 opt_high_roi，切到 opt_steady_backup
        d2 = planner.select(state, [])
        self.assertEqual(d2.skill.name, "gather_wood")
        planner.record_skill_outcome("gather_wood", ok=False, elapsed_s=15.0)
        skill_base._COOLDOWN.clear()

        d3 = planner.select(state, [])
        self.assertEqual(d3.skill.name, "scout_island")
        self.assertIn("opt_steady_backup", d3.reason)

        # 验证时间预算硬止损（stop_loss=True 且累计耗时 >= budget_s=120s）
        planner.record_skill_outcome("scout_island", ok=True, elapsed_s=125.0)
        skill_base._COOLDOWN.clear()
        ranked_after = rank_actionable_goals(
            state,
            custom_ledger,
            ep_goal_fails=planner.rules.ep_goal_fails,
            ep_goal_elapsed=planner.rules.ep_goal_elapsed,
        )
        self.assertEqual(ranked_after, [])

    def test_failed_side_goal_survives_env_block_and_empty_objective_retries(self):
        class HeartWork(Skill):
            name = "test_heart_work"
            goal = "test:heart_work"

        class WaxWork(Skill):
            name = "test_wax_work"
            goal = "test:wax_work"

        heart = replace(GOAL_MAP["heart_transplanter"], skill=HeartWork.name, prereq_goals=(),
                        requires_landmarks=())
        wax = replace(GOAL_MAP["wax_on"], skill=WaxWork.name, skill_args=(), prereq_goals=(),
                      requires_landmarks=(), gather_fallbacks=())
        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1}, {"name": "shears", "count": 1}]})
        memo = memo_for(state)
        memo.ingest_find_blocks({"blocks": [
            {"name": "creaking_heart", "pos": [25, 64, 0]},
            {"name": "creaking_heart", "pos": [48, 64, 0]},
        ]})
        memo.record_landmark("bee_nest", [12, 64, 0])
        now, decisions, dispatches = 590.0, [], []
        planner = CampaignPlanner(strategy="rule", ledger=(heart, wax), clock=lambda: now,
                                  registry={cls.name: cls for cls in (HeartWork, WaxWork)},
                                  on_objective_telemetry=decisions.append)

        def dispatch():
            decision = planner.select(state, [])
            if decision.skill is not None:
                dispatches.append(decision.skill.name)
            return decision

        def move(x, *, y=64.0, dimension="overworld"):
            state.set_status({**state.st, "pos": [x, y, 0.5], "dimension": dimension})

        for started_at, failed_at in ((590.0, 595.0), (595.0, 600.3)):
            now = started_at
            self.assertEqual(dispatch().skill.name, HeartWork.name)
            now = failed_at
            move(10.5 if failed_at < 600.0 else 20.5)
            planner.record_skill_outcome(HeartWork.name, ok=False, elapsed_s=failed_at - started_at)

        wax_attempt = dispatch()
        self.assertEqual(wax_attempt.skill.name, WaxWork.name)
        self.assertEqual(wax_attempt.objective_trigger, "max_fails_reached")
        self.assertEqual(planner.rules.ep_goal_fails[heart.id], 2)

        now = 601.7
        planner.record_environment_block(
            wax_attempt.skill,
            EnvBlocked("蜂巢不可达", missing_predicate="hive_route", searched_volume="近场",
                       wake_on="cooldown", retry_after_s=1200.0),
            state,
        )
        self.assertIsNone(dispatch().skill)
        self.assertEqual(decisions[-1]["trigger"], "env_blocked")
        self.assertIsNone(planner.current_objective)

        for now, x in ((651.7, 20.5), (682.8, 30.5), (711.3, 30.5), (754.1, 30.5), (772.2, 20.5)):
            with self.subTest(now=now, x=x):
                move(x)
                self.assertIsNone(dispatch().skill)
                self.assertEqual(decisions[-1]["trigger"], "initial")
                self.assertIsNone(planner.current_objective)
                self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=now))
                self.assertEqual(planner.rules.ep_goal_fails[heart.id], 2)
        self.assertEqual(dispatches, [HeartWork.name, HeartWork.name, WaxWork.name])

        now = 1199.3
        move(68.5)
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=now))  # 599s, 48 blocks
        now = 1200.3
        move(67.5, y=140.0)
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=now))  # 600s, 47 horizontal
        move(68.5, dimension="the_nether")
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=now))
        state.set_status({**state.st, "dimension": "overworld", "pos": None})
        self.assertIsNone(planner.rules.recover_exhausted_goals(state, now=now))
        move(68.5)
        self.assertEqual(dispatch().skill.name, HeartWork.name)
        self.assertNotIn(heart.id, planner.rules.ep_goal_fails)
        planner.record_skill_outcome(HeartWork.name, ok=False, elapsed_s=5.0)
        self.assertEqual(dispatch().skill.name, HeartWork.name)  # Both failure counters restarted.

    def test_side_failure_counts_against_selected_goal_using_shared_supply_skill(self):
        class Supply(Skill):
            name = "test_supply"
            goal = "test:supply"

        other = GoalSpec(id="other_supply_goal", title="备选", tier="T1", score=5, skill=Supply.name,
                         stage="graduated")
        selected = GoalSpec(id="side", title="支线", tier="T1", score=30, skill="missing_main_skill",
                            prereq_items=("stick>=1",), gather_fallbacks=(("stick>=1", Supply.name, ()),),
                            max_fails_per_ep=2, stage="graduated")
        state = self._empty_state()
        planner = RulePlanner({Supply.name: Supply}, ledger=(other, selected), clock=lambda: 100.0)
        for _ in range(2):
            decision = planner.choose(state)
            self.assertEqual(decision.skill.name, Supply.name)
            self.assertIn("side", decision.reason)
            planner.record_skill_outcome(Supply.name, ok=False)
        self.assertEqual(planner.ep_goal_fails, {selected.id: 2})
        self.assertIn(other.id, planner.choose(state).reason)

    def test_mainline_retries_after_backoff_and_repeated_hub_suspensions(self):
        for gid in (
            "prep_wood", "mine_stone", "upgrade_tools", "prep_furnace", "smelt_iron",
            "iron_tools", "mine_diamond", "prep_diamond_pickaxe", "form_obsidian", "enter_the_nether",
        ):
            with self.subTest(goal=gid):
                self.assertFalse(is_goal_stopped_out(GOAL_MAP[gid], {gid: 6}, {gid: 3600}))
        side = GOAL_MAP["find_fortress"]
        self.assertTrue(is_goal_stopped_out(side, {side.id: 2}))
        self.assertTrue(is_goal_stopped_out(side, ep_goal_elapsed={side.id: side.budget_s}))

        state = self._empty_state()
        state.set_status({**state.st, "dimension": "overworld", "is_day": True, "on_ground": True})
        state.set_inventory({"items": [{"name": "iron_pickaxe", "count": 1, "durability": [250, 250]}]})
        goal = replace(GOAL_MAP["mine_diamond"], prereq_goals=())
        with patch.dict(skill_base._COOLDOWN, clear=True), patch("time.time", return_value=1000.0) as now:
            planner = RulePlanner(
                ledger=(goal,), target_goal=goal.id, clock=lambda: now.return_value, hub_max_restarts=1,
            )
            for _ in range(6):
                skill = planner.choose(state).skill
                self.assertIsNotNone(skill)
                self.assertEqual(skill.name, goal.skill)
                skill.mark_failed()
                planner.record_skill_outcome(skill.name, ok=False, elapsed_s=100.0)
                self.assertTrue(planner.choose(state).cooldown_blocked)
                now.return_value += skill.cooldown_s + 1
            for _ in range(2):
                planner.abandon_goal(goal.id, state=state)
                pending = planner.choose(state)
                self.assertIsNone(pending.skill)
                self.assertFalse(pending.stop_episode)
                now.return_value += 600
                self.assertEqual(planner.choose(state).skill.name, goal.skill)

    def test_prospecting_hub_suspension_wakes_for_ready_lease_without_clearing_prospecting_backoff(self):
        state = self._empty_state()
        state.set_inventory({"items": [{"name": "stone_pickaxe", "count": 1}]})
        goal = replace(GOAL_MAP["smelt_iron"], prereq_goals=())
        planner = RulePlanner(ledger=(goal,), target_goal=goal.id, clock=lambda: 0.0)
        book = lease_book_for(state)
        with patch.dict(skill_base._COOLDOWN, clear=True), patch("time.time", return_value=1000.0), \
                patch.object(book, "_clock", return_value=0.0) as lease_clock:
            SmeltIron().mark_failed()
            planner.abandon_goal(goal.id, state=state)
            book.register_lease((1, 64, 0), input_item="raw_iron", count=1, ready_at=60.0)
            self.assertIsNone(planner.choose(state).skill)
            lease_clock.return_value = 60.0
            self.assertTrue(planner.choose(state).skill.args["collect_only"])
            self.assertTrue(SmeltIron().is_cooling())

    def test_skill_menu_and_selection_follow_iron_phase(self):
        state = self._empty_state()
        pick = {"name": "stone_pickaxe", "count": 1}
        state.set_inventory({"items": [pick]})
        registry = {"smelt_iron": SmeltIron}
        choice = {"skill": "smelt_iron"}
        with patch.dict(skill_base._COOLDOWN, clear=True), patch("time.time", return_value=1000.0):
            SmeltIron().mark_failed()
            self.assertFalse(skill_choice.has_ready_skill(state, registry))
            self.assertFalse(skill_choice.validate_choice(choice, state, registry)[0])
            state.set_inventory({"items": [pick, {"name": "raw_iron", "count": 1}, {"name": "coal", "count": 1}]})
            self.assertTrue(skill_choice.has_ready_skill(state, registry))
            self.assertTrue(skill_choice.validate_choice(choice, state, registry)[0])

    def test_campaign_planner_llm_injects_goal_hint_and_filters_stages_by_verified(self):
        cand_ledger = (
            replace(GOAL_MAP["prep_wood"], stage="graduated"),
            GoalSpec(
                id="cand_trial_goal",
                title="单候选试验目标",
                tier="T1",
                score=50,
                skill="scout_island",
                stage="candidate",
            ),
        )
        # live 模式只收 OFFICIAL_CAMPAIGN_STAGES，自动排除 candidate
        p_live = CampaignPlanner(mode="campaign", min_verified="live", ledger=cand_ledger)
        self.assertEqual([g.id for g in p_live.rules.active_goals], ["prep_wood"])
        self.assertEqual(
            [g.id for g in resolve_active_goals(cand_ledger, include_stages=OFFICIAL_CAMPAIGN_STAGES)],
            ["prep_wood"],
        )
        self.assertEqual(
            [g.id for g in resolve_active_goals(cand_ledger, include_stages=DEFAULT_CAMPAIGN_STAGES)],
            ["prep_wood", "cand_trial_goal"],
        )

        # LLM 模式收到包含「当前目标指引：...」的用户提示词
        captured_prompts: list[str] = []

        def fake_poster(url, headers, data, timeout, proxy):
            body = json.loads(data)
            user_msgs = [m["content"] for m in body.get("messages", []) if m.get("role") == "user"]
            captured_prompts.extend(user_msgs)
            return 200, json.dumps({
                "choices": [{
                    "message": {"content": '{"skill": "gather_wood", "args": {"count": 3}, "why": "按指引砍树"}'},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            })

        world = RichGridWorld(blocks={(2, 64, 0): "oak_log"})
        _, state = world.session()
        llm = LLMClient(key="dummy", fast_proxy="", poster=fake_poster, log=None)
        planner = CampaignPlanner(
            mode="campaign",
            use_llm=True,
            llm=llm,
            min_verified="offline",
            target_goal="upgrade_tools",
        )
        dec = planner.select(state, [])
        self.assertEqual(dec.source, "llm")
        self.assertEqual(dec.skill.name, "gather_wood")
        self.assertGreaterEqual(len(captured_prompts), 1)
        self.assertIn("当前目标指引：", captured_prompts[0])
        self.assertIn("prep_wood", captured_prompts[0])
        self.assertIn("upgrade_tools", captured_prompts[0])


class _IronLoopWorld(IronWorld):
    def wait_ready(self, timeout=120):
        return self.status()


class SingleGoalLifecycleAndIncidentTests(unittest.TestCase):
    def setUp(self):
        skill_base._COOLDOWN.clear()
        reset_world_memo()

    def test_prospect_failure_does_not_block_smelting_or_lease_pickup(self):
        goal = replace(GOAL_MAP["smelt_iron"], prereq_goals=())
        for from_lease, env_blocked in ((False, False), (True, False), (False, True)):
            with self.subTest(from_lease=from_lease, env_blocked=env_blocked), \
                    patch.dict(skill_base._COOLDOWN, clear=True):
                world = _IronLoopWorld(views=[view(output=1), view()] if from_lease else
                                       [view(), view(output=1), view()])
                world.st["is_day"] = True
                ex, state = world.session()
                find = world.find_blocks

                def fail_first_ore_scan(types=None, **kwargs):
                    if not set(types or ()).intersection(IRON_ORES):
                        return find(types=types, **kwargs)
                    world.find_blocks = find
                    world.blocks[(2, 64, 0)] = "iron_ore"
                    if from_lease:
                        pos = (1, 64, 0)
                        world.blocks[pos] = "furnace"
                        lease_book_for(state).register_lease(pos, input_item="raw_iron", count=1, ready_at=0.0)
                    else:
                        world.items["raw_iron"] = 1
                        state.invalidate_inventory()
                    if env_blocked:
                        raise EnvBlocked(
                            "矿点受阻", missing_predicate="test_ore_site",
                            searched_volume="近场矿点", wake_on="chunk_moved",
                        )
                    raise Replan("断续探矿")

                world.find_blocks = fail_first_ore_scan
                planner = CampaignPlanner(ledger=(goal,), target_goal=goal.id)
                loop = MainLoop(
                    world, state, ex, planner, config=LoopConfig(
                        max_steps=20, idle_sleep_s=0.0, enable_monitor=False, enable_roadside_scan=False,
                        target_goal=goal.id, stop_on_goal=True,
                    ), log=lambda *_: None,
                )
                with patch("time.time", return_value=1000.0):
                    result = loop.run()
                    if not env_blocked:
                        self.assertTrue(SmeltIron().is_cooling())
                        self.assertEqual(result.skills_replan, 1)
                self.assertEqual(result.stop_reason, "goal_reached")
                self.assertEqual(state.count("iron_ingot"), 1)
                self.assertEqual(planner.rules.ep_goal_fails.get(goal.id, 0), 0)
                self.assertFalse(any(
                    op == "find_blocks" and set(args.get("types") or ()).intersection(IRON_ORES)
                    for op, args in world.calls
                ))

    def test_furnace_failure_keeps_its_own_backoff(self):
        goal = replace(GOAL_MAP["smelt_iron"], prereq_goals=())
        world = _IronLoopWorld(items={"raw_iron": 1, "furnace": 1, "coal": 1})
        world.st["is_day"] = True
        ex, state = world.session()
        planner = CampaignPlanner(ledger=(goal,), target_goal=goal.id)
        loop = MainLoop(
            world, state, ex, planner, config=LoopConfig(
                max_steps=4, idle_sleep_s=0.0, enable_monitor=False, enable_roadside_scan=False,
                target_goal=goal.id,
            ), log=lambda *_: None,
        )
        with patch.object(world, "window_view", side_effect=Replan("熔炉无法打开")) as open_window, \
                patch("time.time", return_value=1000.0):
            result = loop.run()
            self.assertFalse(SmeltIron().is_cooling())
            self.assertTrue(planner.select(state, []).cooldown_blocked)
        self.assertEqual(result.skills_replan, 1)
        self.assertEqual(open_window.call_count, 1)

    def _make_island_blocks(self) -> dict:
        blocks = {(x, 63, 0): "grass_block" for x in range(-1, 10)}
        blocks.update({(2 + i, 64, 0): "oak_log" for i in range(7)})
        # 两面采石墙在砍完树的位置附近，移动不会踩到待挖的石块上。
        blocks.update({(x, y, z): "stone" for x in range(3, 7) for y in (64, 65) for z in (-2, 2)})
        blocks[(12, 63, 5)] = "grass_block"
        return blocks

    def test_mainloop_target_goal_upgrade_tools_bootstraps_and_stops_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            world = RichGridWorld(blocks=self._make_island_blocks(), keep_inventory=True)
            state = State()
            ex = CountingExecutor(world, state)
            obs = SoakObserver(tmp, world_snapshot_id="snap-goal-ok", source="local-target", target_goal="upgrade_tools")
            planner = CampaignPlanner(mode="campaign", min_verified="offline", target_goal="upgrade_tools")
            cfg = LoopConfig(
                max_steps=80,
                idle_sleep_s=0.0,
                respawn_poll_s=0.001,
                enable_monitor=False,
                target_goal="upgrade_tools",
                stop_on_goal=True,
            )
            loop = MainLoop(world, state, ex, planner, config=cfg, observer=obs, log=lambda *_: None)
            res = loop.run()

            self.assertEqual(res.stop_reason, "goal_reached")
            self.assertGreaterEqual(state.count("stone_pickaxe"), 1)
            # 达成石镐后立即停止，不继续合成后续的 stone_sword / furnace
            self.assertEqual(state.count("stone_sword"), 0)
            self.assertEqual(state.count("furnace"), 0)
            self.assertIn("upgrade_tools", obs.goals_reached)
            self.assertTrue(is_goal_achieved(GOAL_MAP["upgrade_tools"], state, obs.server_advancements))

            # 零 GOAL_MISS 误报
            inc_files = list((Path(tmp) / "incidents").glob("*.json"))
            self.assertEqual(inc_files, [])

            # 核查 timeline.jsonl 的 run_end 字段与 summary.md
            tl_rows = [json.loads(line) for line in (Path(tmp) / "timeline.jsonl").read_text(encoding="utf-8").splitlines() if line]
            run_end = [r for r in tl_rows if r.get("event") == "run_end"][-1]
            self.assertEqual(run_end["stop_reason"], "goal_reached")
            self.assertEqual(run_end["target_goal"], "upgrade_tools")
            self.assertTrue(run_end["target_goal_reached"])
            self.assertIsNotNone(run_end["target_goal_elapsed_s"])
            self.assertIn("upgrade_tools", run_end["goals_reached"])

            summary = (Path(tmp) / "summary.md").read_text(encoding="utf-8")
            self.assertIn("`upgrade_tools` -> ✅ 已达成", summary)

    def test_mainloop_stocks_furnace_and_spare_pick_materials_on_first_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            world = RichGridWorld(blocks=self._make_island_blocks())
            state = State()
            ex = CountingExecutor(world, state)
            goal = "prep_furnace"
            obs = SoakObserver(tmp, target_goal=goal)
            planner = CampaignPlanner(mode="campaign", min_verified="offline", target_goal=goal)
            cfg = LoopConfig(
                max_steps=80, idle_sleep_s=0.0, enable_monitor=False,
                target_goal=goal, stop_on_goal=True,
            )
            res = MainLoop(world, state, ex, planner, config=cfg, observer=obs, log=lambda *_: None).run()

            self.assertEqual(res.stop_reason, "goal_reached")
            self.assertEqual(state.count("furnace"), 1)
            with self.subTest(material="stone"):
                self.assertEqual(obs.skill_stats["mine_stone"]["started"], 1)
                self.assertGreaterEqual(state.count("cobblestone"), 3)  # 备用石镐
            with self.subTest(material="wood"):
                self.assertEqual(obs.skill_stats["gather_wood"]["started"], 1)
                # 盾牌 6 + 两把镐的木棍 2 + 燃料和火把 8。
                self.assertGreaterEqual(4 * state.count("oak_log") + state.count("oak_planks"), 16)

    def test_advancement_only_target_goal_detected_immediately_without_25s_throttle(self):
        @register
        class MockSleepSkill(Skill):
            name = "mock_sleep_bed"
            description = "测试用躺床触发服务端进度技能"
            params = {}
            goal = "test:sleep"
            verified = "offline"

            def run(self, ex, state):
                ex.client.completed_advancements.append("minecraft:adventure/sleep_in_bed")
                yield rec("use_item", ex.use_item("red_bed"), item="red_bed")

        custom_ledger = (
            GoalSpec(
                id="sleep_in_bed_test",
                title="躺床仅服务端进度验收",
                tier="T1",
                score=5,
                skill="mock_sleep_bed",
                done_advancements=("minecraft:adventure/sleep_in_bed",),
                stage="candidate",
                editable_files=("code/mcagent/skills/survival.py",),
            ),
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                world = RichGridWorld(items={"red_bed": 1})
                state = State()
                ex = CountingExecutor(world, state)
                obs = SoakObserver(tmp, target_goal="sleep_in_bed_test", ledger=custom_ledger)
                planner = CampaignPlanner(
                    mode="campaign",
                    min_verified="offline",
                    target_goal="sleep_in_bed_test",
                    ledger=custom_ledger,
                )
                cfg = LoopConfig(
                    max_steps=10,
                    idle_sleep_s=0.0,
                    enable_monitor=False,
                    target_goal="sleep_in_bed_test",
                    stop_on_goal=True,
                )
                loop = MainLoop(world, state, ex, planner, config=cfg, observer=obs, log=lambda *_: None)
                res = loop.run()

                self.assertEqual(res.stop_reason, "goal_reached")
                self.assertEqual(res.skills_completed, 1)
                self.assertIn("sleep_in_bed_test", obs.goals_reached)
                self.assertEqual(list((Path(tmp) / "incidents").glob("*.json")), [])
        finally:
            REGISTRY.pop("mock_sleep_bed", None)

    def test_quiet_noop_skill_without_goal_item_emits_replayable_goal_miss_incident(self):
        ran_count = {"n": 0}

        @register
        class QuietNoopDiamondSkill(Skill):
            name = "quiet_noop_diamond"
            description = "正常结束零报错但未产出钻石的假技能"
            params = {}
            goal = "test:quiet_diamond"
            verified = "offline"

            def can_start(self, state):
                return ran_count["n"] < 1

            def run(self, ex, state):
                state.refresh_status(ex.client, max_age_s=0)
                ex.client.find_blocks(types=["diamond_ore"], radius=16, limit=4)
                yield rec("move_to", ex.move_to(pos=[2, 64, 0], rng=2), pos=[2, 64, 0])
                ran_count["n"] += 1

        custom_ledger = (
            GoalSpec(
                id="quiet_diamond_goal",
                title="采集至少 2 颗钻石",
                tier="T1",
                score=15,
                skill="quiet_noop_diamond",
                done_advancements=("minecraft:story/mine_diamond",),
                done_items=("diamond>=2",),
                budget_s=60.0,
                max_fails_per_ep=1,
                est_cost_s=30.0,
                stage="candidate",
                editable_files=("code/mcagent/skills/diamond.py", "code/tests/test_diamond.py"),
            ),
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tape_path = Path(tmp) / "http_tape.jsonl"
                recorder = TapeRecorder(tape_path=str(tape_path))
                client_cfg = Config(base="http://mock.local/api/v1", username="u1", password="pw", token_file="")
                client = TapeClient(client_cfg, recorder, log=lambda *_: None)
                client.token = "tok"

                def fake_send(method, path, body=None, timeout=30, auth=True, token=None):
                    clean = path.lstrip("/")
                    if clean == "get_block":
                        return {"ok": True, "ms": 1, "result": {"name": "grass_block", "pos": body["pos"]}}
                    if clean == "status":
                        return {"ok": True, "ms": 1, "result": {"ready": True, "alive": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5]}}
                    if clean == "inventory":
                        return {"ok": True, "ms": 1, "result": {"items": []}}
                    if clean.startswith("events"):
                        return {"ok": True, "ms": 1, "result": {"events": [], "next": 0}}
                    if clean.startswith("advancements"):
                        return {"ok": True, "ms": 1, "result": {"ready": True, "advancements": []}}
                    if clean == "find_blocks":
                        return {"ok": True, "ms": 2, "result": {"total": 1, "blocks": [{"name": "diamond_ore", "pos": [2, 64, 0], "dist": 1.5}]}}
                    if clean == "move_to":
                        return {"ok": True, "ms": 3, "result": {"pos": [1.5, 64.0, 0.5]}}
                    raise AssertionError(f"未预期的请求路径: {clean}")

                client._send = fake_send
                state = State()
                ex = Executor(client, state, log=lambda *_: None)
                obs = SoakObserver(
                    tmp,
                    tape=recorder,
                    world_snapshot_id="snap-goal-miss",
                    source="local-target",
                    target_goal="quiet_diamond_goal",
                    ledger=custom_ledger,
                )
                planner = CampaignPlanner(
                    mode="campaign",
                    min_verified="offline",
                    registry={"quiet_noop_diamond": QuietNoopDiamondSkill},
                    target_goal="quiet_diamond_goal",
                    ledger=custom_ledger,
                )
                loop_cfg = LoopConfig(
                    max_steps=5,
                    idle_sleep_s=0.0,
                    enable_monitor=False,
                    target_goal="quiet_diamond_goal",
                    stop_on_goal=True,
                )
                loop = MainLoop(client, state, ex, planner, config=loop_cfg, observer=obs, log=lambda *_: None)
                res = loop.run()

                self.assertEqual(res.skills_completed, 1)
                self.assertEqual(res.skills_replan, 0)
                self.assertTrue(res.stop_reason.startswith("idle:"), res.stop_reason)

                inc_files = sorted((Path(tmp) / "incidents").glob("INC-001-P1-goal_miss-*.json"))
                self.assertEqual(len(inc_files), 1)
                inc = json.loads(inc_files[0].read_text(encoding="utf-8"))

                self.assertEqual(inc["id"], "INC-001")
                self.assertEqual(inc["incident_id"], "INC-001")
                self.assertEqual(inc["code"], "GOAL_MISS")
                self.assertEqual(inc["severity"], "P1")
                self.assertEqual(inc["category"], "strategy")
                self.assertEqual(inc["fingerprint"], "GOAL_MISS:quiet_diamond_goal")
                self.assertEqual(inc["skill"], "quiet_noop_diamond")
                self.assertEqual(inc["goal_id"], "quiet_diamond_goal")
                self.assertEqual(
                    inc["editable_files"],
                    ["code/mcagent/skills/diamond.py", "code/tests/test_diamond.py"],
                )
                self.assertTrue(inc["detail"]["target_skill_started"])
                self.assertIn("diamond (0/2)", inc["detail"]["missing_items"])
                self.assertGreater(len(inc["http_tape"]), 0)

                # 重置测试计数后验证异常包可由 replay_incident() 100% 离线确定性重放且磁带精确对齐
                ran_count["n"] = 0
                replayed = replay_incident(inc_files[0])
                self.assertEqual(replayed["skill"], "quiet_noop_diamond")
                self.assertEqual(replayed["outcome"], "completed")
                self.assertEqual(replayed["steps_executed"], 1)
                self.assertEqual(replayed["tape_consumed"], replayed["tape_total"])

                summary = (Path(tmp) / "summary.md").read_text(encoding="utf-8")
                self.assertIn("`quiet_diamond_goal` -> ❌ 未达成", summary)
        finally:
            REGISTRY.pop("quiet_noop_diamond", None)

    def test_goal_miss_when_blocked_at_prereq_reports_bottleneck_and_last_replan(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 前置树木位于保护区且周边无陆地外迁时，prep_wood 以常规 Replan 受阻而非环境缺树挂起，
            # 从而准确落盘 GOAL_MISS:upgrade_tools 并记录瓶颈归因与 last_replan。
            world = RichGridWorld(blocks={(2, 64, 0): "oak_log"}, items={})
            world.protected_blocks.add((2, 64, 0))
            state = State()
            ex = CountingExecutor(world, state)
            obs = SoakObserver(tmp, target_goal="upgrade_tools")
            planner = CampaignPlanner(mode="campaign", min_verified="offline", target_goal="upgrade_tools")
            cfg = LoopConfig(
                max_steps=5,
                idle_sleep_s=0.0,
                enable_monitor=False,
                target_goal="upgrade_tools",
                stop_on_goal=True,
            )
            loop = MainLoop(world, state, ex, planner, config=cfg, observer=obs, log=lambda *_: None)
            res = loop.run()

            self.assertTrue(res.stop_reason.startswith("idle:"), res.stop_reason)
            inc_files = sorted((Path(tmp) / "incidents").glob("INC-001-P1-goal_miss-*.json"))
            self.assertEqual(len(inc_files), 1)
            inc = json.loads(inc_files[0].read_text(encoding="utf-8"))
            self.assertEqual(inc["fingerprint"], "GOAL_MISS:upgrade_tools")
            self.assertFalse(inc["detail"]["target_skill_started"])
            self.assertEqual(inc["detail"]["bottleneck_goal_id"], "prep_wood")
            self.assertEqual(inc["detail"]["bottleneck_skill"], "gather_wood")
            self.assertIn("prep_wood", inc["detail"]["missing_prereqs"])
            self.assertIsNotNone(inc["detail"]["last_replan"])


class CliGoalAndDryTests(unittest.TestCase):
    def test_cli_nonexistent_goal_exits_with_code_2(self):
        with io.StringIO() as err_buf, redirect_stderr(err_buf):
            rc = loop_main.main(["--goal", "nonexistent_goal", "--local-target"])
            err_text = err_buf.getvalue()
        self.assertEqual(rc, 2)
        self.assertIn("nonexistent_goal", err_text)

    def test_cli_dry_validates_ledger_and_returns_zero(self):
        with patch.object(Client, "probe", return_value="unauthorized"):
            with io.StringIO() as out_buf, redirect_stdout(out_buf):
                rc = loop_main.main(["--dry"])
                out_text = out_buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("[dry] 目标台账核验通过", out_text)

    def test_cli_dry_returns_1_when_ledger_invalid(self):
        with patch.object(loop_main, "validate_ledger", return_value=["模拟台账错误"]):
            with io.StringIO() as out_buf, redirect_stdout(out_buf):
                rc = loop_main.main(["--dry"])
                out_text = out_buf.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn("[dry] 目标台账契约不合格", out_text)


if __name__ == "__main__":
    unittest.main()
