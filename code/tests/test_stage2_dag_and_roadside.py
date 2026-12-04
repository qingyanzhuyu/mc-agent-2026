"""Stage 2 Wave 3: Multi-Goal Shared-Subgraph Marginal ROI & Roadside Incremental Scan tests (verified: offline)."""
from __future__ import annotations

import math
import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import patch

from mcagent.client import FATAL, ApiError
from mcagent.loop import CampaignPlanner, GoalSpec, LoopConfig, MainLoop, reset_world_memo
from mcagent.loop.diamond_push import POST_IRON_CORE_GOALS
from mcagent.loop.goals import GoalPlanStep, compute_goal_marginal_rois, rank_actionable_goals
from mcagent.loop.starter_skills import ScoutIsland
from mcagent.loop.strategy_async import _skill_menu_registry
from mcagent.planner.skill_choice import has_ready_skill, validate_choice
from mcagent.runtime import State
from mcagent.skills import REGISTRY, Skill, base as skill_base
from mcagent.skills.base import rec
from mcagent.skills.survival_farm import PlantSeed
from mcagent.skills.survey import SurveyIsland
from mcagent.skills.testing import CountingExecutor, GridWorld, drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


class _OneTickSkill(Skill):
    name = "roadside_probe_skill"
    description = "一步完成的测试技能，用于触发技能完成边界的沿途扫描"
    params = {}
    goal = "test:roadside"
    verified = "offline"

    def run(self, ex, state):
        yield rec("noop")


class _MockRoadsideWorld:
    """支持可控 find_blocks / get_entities 响应与时钟推进的轻量世界替身。"""

    pos = (10.5, 64.0, 10.5)
    biome = ""

    def __init__(
        self,
        *,
        clock: _FakeClock,
        step_advance_s: float = 0.0,
        dimension: str = "overworld",
        blocks_resp=None,
        entities_resp=None,
        blocks_err: Exception | None = None,
        entities_err: Exception | None = None,
    ) -> None:
        self.clock = clock
        self.step_advance_s = step_advance_s
        self.dimension = dimension
        self.blocks_resp = blocks_resp if blocks_resp is not None else {"blocks": []}
        self.entities_resp = entities_resp if entities_resp is not None else {"entities": []}
        self.blocks_err = blocks_err
        self.entities_err = entities_err
        self.find_blocks_calls: list[dict] = []
        self.get_entities_calls: list[dict] = []

    def wait_ready(self, timeout=120):
        return self.status()

    def get_block(self, pos, *, use_cache=True):
        return {"name": "grass_block"}

    def status(self):
        return {
            "ready": True,
            "alive": True,
            "health": 20,
            "food": 20,
            "is_day": True,
            "dimension": self.dimension,
            "pos": list(self.pos),
            "biome": self.biome,
        }

    def inventory(self):
        return {"items": []}

    def events(self, since=0, limit=100):
        return {"events": [], "next_id": since}

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        self.find_blocks_calls.append({"types": list(types or ()), "radius": radius, "limit": limit})
        if self.blocks_err is not None:
            raise self.blocks_err
        rows = [
            row for row in self.blocks_resp["blocks"]
            if row["name"].removeprefix("minecraft:") in types and math.dist(row["pos"], self.pos) <= radius
        ]
        return {"blocks": sorted(rows, key=lambda row: math.dist(row["pos"], self.pos))[:limit]}

    def get_entities(self, radius=32, types=None):
        self.get_entities_calls.append({"radius": radius, "types": list(types or ())})
        if self.entities_err is not None:
            raise self.entities_err
        return self.entities_resp


class _NoScanClient:
    """不实现 find_blocks / get_entities 的最小客户端，验证安全降级。"""

    def wait_ready(self, timeout=120):
        return self.status()

    def get_block(self, pos, *, use_cache=True):
        return {"name": "grass_block"}

    def status(self):
        return {
            "ready": True,
            "alive": True,
            "health": 20,
            "food": 20,
            "is_day": True,
            "dimension": "overworld",
            "pos": [0.5, 64.0, 0.5],
        }

    def inventory(self):
        return {"items": []}

    def events(self, since=0, limit=100):
        return {"events": [], "next_id": since}


class SharedSubgraphMarginalRoiTests(unittest.TestCase):
    def setUp(self) -> None:
        skill_base._COOLDOWN.clear()
        reset_world_memo()
        reset_all_world_memos()

    def _empty_state(self) -> State:
        st = State()
        st.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5]})
        st.set_inventory({"items": []})
        return st

    def test_first_pick_gate_releases_side_goals_on_inventory_advancement_or_stop_loss(self):
        for release in ("inventory", "advancement", "smelt_iron", "iron_tools"):
            with self.subTest(release=release):
                world = GridWorld(items={
                    "stone_pickaxe": 1, "stone_sword": 1, "stone_axe": 1, "furnace": 1,
                    "oak_log": 3, "wheat_seeds": 2, "stone_hoe": 1, "iron_ingot": 3,
                    "stick": 2, "crafting_table": 1,
                })
                world.st.update(is_day=True, dimension="overworld", nearest_hostile={"name": "zombie", "dist": 9})
                _, state = world.session()
                planner = CampaignPlanner()

                def hunt_is_eligible():
                    ctx = planner.build_context(state, exclude_goals=POST_IRON_CORE_GOALS)
                    return any(g.goal_id == "kill_a_mob" for g in ctx.eligible_goals)

                self.assertTrue(planner.rules.first_iron_rush(state))
                self.assertNotIn("plant_seed", {step.root_goal.id for step in planner.rules._rank(state)})
                self.assertFalse(hunt_is_eligible())

                if release == "inventory":
                    world.items["iron_pickaxe"] = 1
                    state.set_inventory(world.inventory())
                elif release == "advancement":
                    planner.record_skill_outcome(
                        "craft_iron_gear", ok=True, completed_advs=("minecraft:story/iron_tools",),
                    )
                else:
                    self.assertTrue(planner.abandon_goal(release, state=state))

                self.assertFalse(planner.rules.first_iron_rush(state))
                self.assertIn("plant_seed", {step.root_goal.id for step in planner.rules._rank(state)})
                self.assertTrue(hunt_is_eligible())

    def test_async_menu_preserves_ready_planting_when_opening_resources_are_saturated(self):
        world = GridWorld(items={
            "stone_pickaxe": 1, "stone_sword": 1, "stone_axe": 1, "furnace": 1,
            "crafting_table": 1, "oak_log": 20, "cobblestone": 64, "wheat_seeds": 2, "stone_hoe": 1,
        })
        world.st.update(is_day=True, dimension="overworld")
        _, state = world.session()
        registry = {name: REGISTRY[name] for name in ("gather_wood", "mine_stone", PlantSeed.name)}
        planner = CampaignPlanner(registry=registry)

        self.assertTrue(planner.rules.first_iron_rush(state))
        self.assertTrue(has_ready_skill(state, {PlantSeed.name: PlantSeed}, planner.min_verified))
        menu = _skill_menu_registry(planner, state, async_fallback=True)
        self.assertNotIn("gather_wood", menu)
        self.assertNotIn("mine_stone", menu)
        self.assertIs(menu.get(PlantSeed.name), registry[PlantSeed.name])
        ok, errors = validate_choice({"skill": PlantSeed.name, "args": {}}, state, menu, planner.min_verified)
        self.assertTrue(ok, errors)

    def test_shared_prerequisite_hub_outranks_higher_base_roi_dead_end(self) -> None:
        ledger = (
            GoalSpec(
                id="dead_end_side",
                title="略高基础ROI的死胡同支线",
                tier="T2",
                score=15,
                skill="gather_wood",
                est_cost_s=100.0,
                stage="graduated",
            ),
            GoalSpec(
                id="shared_hub",
                title="共享前置枢纽（类似 smelt_iron）",
                tier="T1",
                score=5,
                skill="smelt_iron",
                est_cost_s=100.0,
                stage="graduated",
            ),
            GoalSpec(
                id="branch_a",
                title="高分下游 A",
                tier="T2",
                score=20,
                skill="craft_iron_gear",
                prereq_goals=("shared_hub",),
                est_cost_s=100.0,
                stage="graduated",
            ),
            GoalSpec(
                id="branch_b",
                title="高分下游 B",
                tier="T2",
                score=20,
                skill="fill_lava_bucket",
                prereq_goals=("shared_hub",),
                est_cost_s=100.0,
                stage="graduated",
            ),
            GoalSpec(
                id="branch_c",
                title="高分下游 C",
                tier="T2",
                score=20,
                skill="deflect_skeleton_arrow",
                prereq_goals=("shared_hub",),
                est_cost_s=100.0,
                stage="graduated",
            ),
        )
        ranked = rank_actionable_goals(self._empty_state(), ledger)
        self.assertEqual([s.step_goal.id for s in ranked], ["shared_hub", "dead_end_side"])

        hub_step, dead_end_step = ranked[0], ranked[1]
        # 原始 path_score / path_cost / roi 保持精确原始链路总计：
        # branch_a 原始 ROI = 25/200 = 0.125 < dead_end_side 原始 ROI = 15/100 = 0.15
        self.assertEqual(hub_step.path_score, 25)
        self.assertEqual(hub_step.path_cost, 200.0)
        self.assertAlmostEqual(hub_step.roi, 0.125, places=4)
        self.assertEqual(dead_end_step.path_score, 15)
        self.assertEqual(dead_end_step.path_cost, 100.0)
        self.assertAlmostEqual(dead_end_step.roi, 0.15, places=4)

        # 但共享子图分摊后 marginal_roi 严格反超 dead_end_side
        self.assertEqual(hub_step.shared_dependents, 4)
        self.assertEqual(dead_end_step.shared_dependents, 1)
        assert hub_step.marginal_roi is not None and dead_end_step.marginal_roi is not None
        self.assertGreater(hub_step.marginal_roi, hub_step.roi)
        self.assertGreater(hub_step.marginal_roi, dead_end_step.marginal_roi)
        self.assertAlmostEqual(dead_end_step.marginal_roi, dead_end_step.roi, places=4)

    def test_disjoint_goals_preserve_exact_base_roi_ordering(self) -> None:
        ledger = (
            GoalSpec(id="solo_low", title="低分独立", tier="T1", score=5, skill="gather_wood", est_cost_s=50.0, stage="graduated"),
            GoalSpec(id="solo_high", title="高分独立", tier="T1", score=20, skill="mine_stone", est_cost_s=40.0, stage="graduated"),
            GoalSpec(id="solo_mid", title="中分独立", tier="T1", score=15, skill="scout_island", est_cost_s=60.0, stage="graduated"),
        )
        ranked = rank_actionable_goals(self._empty_state(), ledger)
        self.assertEqual([s.step_goal.id for s in ranked], ["solo_high", "solo_mid", "solo_low"])
        for step in ranked:
            self.assertEqual(step.shared_dependents, 1)
            self.assertEqual(step.marginal_roi, step.roi)

        # 向后兼容：GoalPlanStep 仅传 6 个基础字段依然可构造
        compat = GoalPlanStep(ledger[0], ledger[0], (ledger[0],), 5, 50.0, 0.1)
        self.assertEqual(compat.shared_dependents, 1)
        self.assertIsNone(compat.marginal_roi)

    def test_shared_prereq_chain_keeps_order_and_skips_completed_nodes_before_stopout(self) -> None:
        state = self._empty_state()
        done = "minecraft:story/upgrade_tools"
        shared = GoalSpec("shared", "shared", "T0_PREP", 0, "gather_wood", est_cost_s=10, done_advancements=(done,))
        left = replace(shared, id="left", done_advancements=(), prereq_goals=("shared",))
        right = replace(left, id="right", prereq_goals=("absent", "shared"))
        root = replace(left, id="root", tier="T2", score=30, prereq_goals=("right", "left"))
        ledger = (root, left, right, shared)

        for opts, expected_chain, expected_roi in (
            ({}, (shared, right, left, root), 0.75),
            ({"completed_advs": {done}, "suspended_goals": {"shared"}}, (right, left, root), 1.0),
        ):
            with self.subTest(opts=opts):
                step = rank_actionable_goals(state, ledger, target_goal=root.id, **opts)[0]
                self.assertEqual(step.chain, expected_chain)
                self.assertEqual(step.marginal_roi, expected_roi)
                self.assertEqual(compute_goal_marginal_rois(state, ledger, **opts)[root.id], expected_roi)

        opts = {"suspended_goals": {"shared"}}
        self.assertEqual(rank_actionable_goals(state, ledger, **opts), [])
        self.assertEqual(compute_goal_marginal_rois(state, ledger, **opts), {})


class RoadsideIncrementalScanTests(unittest.TestCase):
    def setUp(self) -> None:
        skill_base._COOLDOWN.clear()
        reset_world_memo()
        reset_all_world_memos()

    def tearDown(self) -> None:
        skill_base._COOLDOWN.clear()
        reset_world_memo()
        reset_all_world_memos()

    def _make_loop(
        self,
        world,
        *,
        clock: _FakeClock,
        interval_s: float = 30.0,
        enable_roadside_scan: bool = True,
        telemetry_sink=None,
        max_steps: int = 3,
        landmark_goals: bool = False,
    ) -> tuple[MainLoop, State, CampaignPlanner]:
        state = State()
        state.set_status(world.status())
        state.set_inventory(world.inventory())
        registry = {_OneTickSkill.name: _OneTickSkill}
        ledger = (
            GoalSpec(
                id="probe_goal_a",
                title="沿途探查测试目标 A",
                tier="T1",
                score=10,
                skill=_OneTickSkill.name,
                est_cost_s=20.0,
                stage="graduated",
            ),
            GoalSpec(
                id="probe_goal_b",
                title="沿途探查测试目标 B",
                tier="T1",
                score=5,
                skill=_OneTickSkill.name,
                est_cost_s=30.0,
                stage="graduated",
            ),
        )
        if landmark_goals:
            ledger += tuple(
                GoalSpec(
                    id=tag, title=f"沿途探查：{tag}", tier="T1", score=score,
                    skill=_OneTickSkill.name, est_cost_s=20.0, stage="graduated", requires_landmarks=(tag,),
                )
                for tag, score in (("village", 20), ("bee_nest", 30))
            )
        planner = CampaignPlanner(
            mode="campaign",
            strategy="rule",
            registry=registry,
            ledger=ledger,
            min_verified="offline",
            clock=clock,
            on_objective_telemetry=telemetry_sink,
        )
        cfg = LoopConfig(
            max_steps=max_steps,
            idle_sleep_s=0.0,
            enable_monitor=False,
            enable_roadside_scan=enable_roadside_scan,
            roadside_scan_interval_s=interval_s,
        )
        ex = CountingExecutor(world, state)
        loop = MainLoop(world, state, ex, planner, config=cfg, clock=clock, log=lambda *_: None)
        return loop, state, planner

    def test_roadside_scan_throttling_interval(self) -> None:
        clock = _FakeClock(1000.0)
        world = _MockRoadsideWorld(
            clock=clock,
            blocks_resp={"blocks": [{"name": "iron_ore", "pos": [14, 64, 12]}]},
            entities_resp={"entities": [{"id": 1, "name": "wandering_trader", "pos": [12, 64, 11]}]},
        )
        loop, state, _ = self._make_loop(world, clock=clock, interval_s=30.0)

        # 未满 30s：严禁调用 find_blocks / get_entities
        clock.advance(29.9)
        self.assertEqual(loop._maybe_roadside_scan(), [])
        self.assertEqual(len(world.find_blocks_calls), 0)
        self.assertEqual(len(world.get_entities_calls), 0)

        # 满 30s：触发一次扫描并写入地标
        clock.advance(0.1)
        found = loop._maybe_roadside_scan()
        self.assertEqual(set(found), {"wandering_trader"})
        self.assertEqual(len(world.find_blocks_calls), 1)
        self.assertEqual(len(world.get_entities_calls), 1)
        self.assertEqual(world.find_blocks_calls[0]["radius"], 48)
        self.assertEqual(world.find_blocks_calls[0]["limit"], 64)
        self.assertEqual(world.get_entities_calls[0]["radius"], 48)

        # 再次立即调用（未过下一个 30s）：不触发
        clock.advance(25.0)
        self.assertEqual(loop._maybe_roadside_scan(), [])
        self.assertEqual(len(world.find_blocks_calls), 1)
        self.assertEqual(len(world.get_entities_calls), 1)

        # 再过 5s（满第二个 30s）：允许再次扫描，但重复位置不重复递增 landmark_version
        memo = memo_for(state)
        ver_before = memo.landmark_version
        clock.advance(5.0)
        found_repeat = loop._maybe_roadside_scan()
        self.assertEqual(found_repeat, [])
        self.assertEqual(len(world.find_blocks_calls), 2)
        self.assertEqual(len(world.get_entities_calls), 2)
        self.assertEqual(memo.landmark_version, ver_before)

    def test_roadside_discovery_records_memo_and_triggers_landmark_opportunity(self) -> None:
        clock = _FakeClock(2000.0)
        world = _MockRoadsideWorld(
            clock=clock,
            blocks_resp={
                "blocks": [
                    {"name": "minecraft:hay_block", "pos": [15, 64, 10]},
                    {"name": "crying_obsidian", "pos": [30, 64, 10]},
                ],
            },
            entities_resp={
                "entities": [
                    {"id": 7, "name": "minecraft:wandering_trader", "pos": [12, 64, 12]},
                    {"id": 8, "type": "zombie_villager", "pos": [22, 64, 12]},
                ],
            },
        )
        telemetry: list[dict] = []
        loop, state, planner = self._make_loop(
            world, clock=clock, interval_s=30.0, telemetry_sink=telemetry.append, max_steps=2, landmark_goals=True,
        )
        planner._strategy.landmark_cooldown_s = 60.0

        # First dispatch must not wait for the panorama; the next planning beat consumes it.
        orig_step = _OneTickSkill.step

        def advancing_step(skill_self, ex, st):
            done = orig_step(skill_self, ex, st)
            if loop._radar_pending is not None:
                loop._radar_pending.result(timeout=2)
            if done:
                clock.advance(35.0)
            return done

        _OneTickSkill.step = advancing_step
        try:
            res = loop.run()
        finally:
            _OneTickSkill.step = orig_step

        self.assertEqual(res.stop_reason, "max_steps_reached")
        memo = memo_for(state)
        self.assertTrue(memo.has_landmark("village"))
        self.assertTrue(memo.has_landmark("ruined_portal"))
        self.assertTrue(memo.has_landmark("wandering_trader"))
        self.assertTrue(memo.has_landmark("zombie_villager"))
        self.assertGreaterEqual(memo.landmark_version, 4)
        self.assertEqual(
            [(row["replaced_goal_id"], row["goal_id"]) for row in telemetry if row["trigger"] == "landmark_opportunity"],
            [("probe_goal_a", "village")],
        )

        # 验证 StrategyOrchestrator 冷却去重：在冷却窗内再次新增地标不立即刷屏，冷却结束后触发一次
        memo.record_landmark("bee_nest", [20, 65, 20])
        ver_after_nest = memo.landmark_version
        self.assertEqual(ver_after_nest, 5)
        dec_cool = planner.select(state, [])
        self.assertEqual(dec_cool.objective.goal_id, "village")
        self.assertIsNone(dec_cool.objective_trigger)

        clock.advance(planner._strategy.landmark_cooldown_s + 1.0)
        dec_after_cool = planner.select(state, [])
        self.assertEqual(dec_after_cool.objective_trigger, "landmark_opportunity")
        self.assertEqual(dec_after_cool.objective.goal_id, "bee_nest")

    def test_roadside_scan_failure_safety_and_fatal_propagation(self) -> None:
        clock = _FakeClock(3000.0)

        # 1) 客户端缺失 find_blocks / get_entities：绝不崩溃
        no_scan_client = _NoScanClient()
        loop1, _, _ = self._make_loop(no_scan_client, clock=clock, interval_s=10.0)
        clock.advance(15.0)
        self.assertEqual(loop1._maybe_roadside_scan(), [])

        # 2) 客户端抛出非致命 ApiError("not_ready")：绝不崩溃
        err_world = _MockRoadsideWorld(
            clock=clock,
            blocks_err=ApiError("not_ready", "chunks loading"),
            entities_err=ApiError("not_ready", "entities loading"),
        )
        loop2, _, _ = self._make_loop(err_world, clock=clock, interval_s=10.0)
        clock.advance(15.0)
        self.assertEqual(loop2._maybe_roadside_scan(), [])
        self.assertEqual(len(err_world.find_blocks_calls), 1)
        self.assertEqual(len(err_world.get_entities_calls), 1)

        # 3) FATAL ApiError 必须向上传播，不静默吞掉
        fatal_err = ApiError("unauthorized", "bad token")
        self.assertEqual(fatal_err.kind, FATAL)
        fatal_world = _MockRoadsideWorld(
            clock=clock,
            blocks_err=fatal_err,
        )
        loop3, _, _ = self._make_loop(fatal_world, clock=clock, interval_s=10.0)
        clock.advance(15.0)
        with self.assertRaises(ApiError):
            loop3._maybe_roadside_scan()

    def test_panorama_reserves_rare_slots_despite_dense_blocks(self):
        clock = _FakeClock()
        world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [
            *({"name": ("coal_ore", "iron_ore")[i % 2], "pos": [12 + i % 8, 64, 11 + i // 8]}
              for i in range(80)),
            {"name": "hay_block", "pos": [112, 64, 10]},
            {"name": "terracotta", "pos": [-98, 64, 10]},
            {"name": "dark_oak_log", "pos": [10, 68, 115]},
        ]})
        world.blocks_resp["blocks"].extend([
            *({"name": ("birch_log", "amethyst_block")[i % 2], "pos": [24 + i % 8, 64, 11 + i // 8]}
              for i in range(80)),
            *({"name": ("pale_oak_log", "pale_moss_block")[i % 2], "pos": [40 + i % 8, 64, 16 + i // 8]}
              for i in range(80)),
            {"name": "pale_oak_log", "pos": [14, 64, 16]},
            {"name": "creaking_heart", "pos": [94, 64, 18]},
            {"name": "crying_obsidian", "pos": [100, 64, 15]},
            {"name": "bee_nest", "pos": [-95, 64, 10], "properties": {"honey_level": "0"}},
            {"name": "beehive", "pos": [-96, 64, 10], "properties": {"honey_level": "5"}},
            {"name": "trial_spawner", "pos": [12, 48, 90]},
            {"name": "suspicious_sand", "pos": [100, 60, 20]},
            *({"name": name, "pos": [11, 64, 11]} for name in
              ("clay", "end_stone", "bone_block", "magma_block", "stone_bricks", "emerald_ore", "obsidian")),
        ])
        loop, state, _ = self._make_loop(world, clock=clock)
        state.set_status({**world.status(), "on_ground": False})
        loop._maybe_radar_scan(idle=True)
        self.assertIsNone(loop._radar_pending)
        state.set_status({**world.status(), "on_ground": True})
        with patch.object(world, "get_block", side_effect=AssertionError("radar must not read individual blocks")):
            loop._maybe_radar_scan(idle=True)
            loop._radar_pending.result(timeout=2)
            loop._maybe_radar_scan(idle=True)
        loop._maybe_roadside_scan(force=True)

        rare, secondary, nearby = world.find_blocks_calls
        self.assertEqual([(call["radius"], call["limit"]) for call in (rare, secondary, nearby)],
                         [(128, 64), (128, 64), (48, 64)])
        self.assertFalse(set(rare["types"]) & set(secondary["types"]))
        self.assertIn("creaking_heart", rare["types"])
        self.assertFalse((set(rare["types"]) | set(secondary["types"])) & set(nearby["types"]))
        self.assertTrue({"birch_log", "amethyst_block", "pale_oak_log", "pale_moss_block"}.issubset(secondary["types"]))
        self.assertTrue({"clay", "end_stone", "bone_block", "magma_block", "stone_bricks", "emerald_ore", "obsidian"}
                        .isdisjoint(set(rare["types"]) | set(secondary["types"])))
        memo = memo_for(state)
        self.assertEqual(memo.landmarks("village"), [(112, 64, 10)])
        self.assertEqual(memo.landmarks("ruined_portal"), [(100, 64, 15)])
        self.assertEqual(memo.landmarks("bee_nest"), [(-96, 64, 10)])
        self.assertEqual(memo.landmarks("trial_chambers"), [(12, 48, 90)])
        self.assertEqual(memo.landmarks("archaeology"), [(100, 60, 20)])
        self.assertEqual(memo.landmarks("warm_ocean_ruins"), [(100, 60, 20)])
        self.assertIn((14, 64, 16), memo.landmarks("pale_garden"))
        self.assertTrue(memo.has_landmark("birch_forest"))
        self.assertTrue(memo.has_landmark("amethyst_geode"))
        self.assertFalse(memo.has_landmark("pillager_outpost"))
        self.assertNotIn("badlands", memo.biomes())
        self.assertIn((13, 64, 11), {entry.pos for entry in memo.query("iron_ore")})

        clock.advance(90)
        state.set_status({**state.st, "pos": [28.5, 70, 28.5]})
        loop._maybe_radar_scan(idle=True)
        self.assertIsNone(loop._radar_pending)
        self.assertEqual(len(world.find_blocks_calls), 3)

        world.dimension = "the_nether"
        state.set_status(world.status())
        loop._maybe_radar_scan(idle=True)
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan(idle=True)
        nether, = world.find_blocks_calls[3:]
        self.assertIn("nether_bricks", nether["types"])
        self.assertIn("dried_ghast", nether["types"])
        self.assertNotIn("terracotta", nether["types"])

    def test_empty_bucket_radar_preserves_other_discoveries_and_records_deep_water(self):
        clock = _FakeClock()
        source = (26, -35, 10)
        world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [
            {"name": "water", "pos": source, "properties": {"level": 0}},
            {"name": "water", "pos": (25, -35, 10), "properties": {"level": 1}},
            {"name": "water", "pos": (59, -35, 10), "properties": {"level": 0}},
            {"name": "sculk_shrieker", "pos": (60, -37, 10)},
            {"name": "birch_log", "pos": (70, -35, 10)},
        ]})
        world.pos = (10.5, -35.0, 10.5)
        loop, state, _ = self._make_loop(world, clock=clock)
        state.set_inventory({"items": [{"name": "bucket", "count": 1}]})

        loop._maybe_radar_scan()
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan()

        rare, secondary, water, _lava = world.find_blocks_calls
        self.assertEqual([(call["radius"], call["limit"]) for call in (rare, secondary)],
                         [(128, 64), (128, 64)])
        self.assertIn("sculk_shrieker", rare["types"])
        self.assertIn("birch_log", secondary["types"])
        self.assertNotIn("water", rare["types"] + secondary["types"])
        self.assertEqual(water, {"types": ["water"], "radius": 48, "limit": 48})
        memo = memo_for(state)
        self.assertEqual({entry.pos for entry in memo.query("water")}, {source})
        self.assertEqual(memo.landmarks("deep_dark"), [(60, -37, 10)])
        self.assertEqual(memo.landmarks("birch_forest"), [(70, -35, 10)])

    def test_water_radar_requires_an_empty_bucket_in_the_overworld(self):
        for dimension, item, expected_lanes in (
            ("overworld", "water_bucket", 3),
            ("the_nether", "bucket", 1),
        ):
            with self.subTest(dimension=dimension, item=item):
                clock = _FakeClock()
                world = _MockRoadsideWorld(clock=clock, dimension=dimension)
                loop, state, _ = self._make_loop(world, clock=clock)
                state.set_inventory({"items": [{"name": item, "count": 1}]})
                loop._maybe_radar_scan()
                loop._radar_pending.result(timeout=2)
                loop._maybe_radar_scan()

                self.assertEqual(len(world.find_blocks_calls), expected_lanes)
                self.assertTrue(all("water" not in call["types"] for call in world.find_blocks_calls))

    def test_unfocused_lava_radar_tracks_missing_server_advancements(self):
        goals = {"lava_bucket", "form_obsidian", "enter_the_nether"}
        for item, missing in (
            ("bucket", {"lava_bucket"}),
            ("water_bucket", {"form_obsidian"}),
            ("water_bucket", {"enter_the_nether"}),
            ("bucket", set()),
            ("lava_bucket", goals),
        ):
            with self.subTest(item=item, missing=missing):
                clock = _FakeClock()
                world = _MockRoadsideWorld(clock=clock)
                loop, state, _ = self._make_loop(world, clock=clock)
                state.set_inventory({"items": [{"name": item, "count": 1}]})
                loop._server_advancements.update(f"minecraft:story/{goal}" for goal in goals - missing)

                loop._maybe_radar_scan()
                loop._radar_pending.result(timeout=2)
                loop._maybe_radar_scan()

                lava_calls = [call for call in world.find_blocks_calls if "lava" in call["types"]]
                expected = [{"types": ["lava", "lava_cauldron"], "radius": 128, "limit": 64}]
                self.assertEqual(lava_calls, expected if missing and item != "lava_bucket" else [])

    def test_lava_radar_reopens_when_the_last_usable_pool_cools(self):
        clock = _FakeClock()
        old, new = (24, 63, 10), (96, 63, 10)
        lava = {"name": "lava", "properties": {"level": 0}}
        world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [
            {**lava, "pos": old},
            {**lava, "pos": new},
        ]})
        loop, state, _ = self._make_loop(world, clock=clock)
        state.set_inventory({"items": [{"name": "water_bucket", "count": 1}]})
        memo = memo_for(state)
        memo.observe_lava(old, lava, fresh=True)
        memo.record_lava_stance(old, (23, 64, 10))

        loop._maybe_radar_scan()
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan()
        self.assertEqual([entry.pos for entry in memo.query("lava_source")], [old])
        self.assertFalse(any("lava" in call["types"] for call in world.find_blocks_calls))

        for _ in range(3):
            memo.record_lava_failure(old)
        clock.advance(31)
        loop._maybe_radar_scan(idle=True)
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan(idle=True)
        self.assertEqual([entry.pos for entry in memo.query("lava_source")], [new])

    def test_lava_radar_keeps_searching_past_unusable_remembered_sources(self):
        for kind, pos in (
            ("unverified", (25, 33, 10)),
            ("source_cooling", (25, 63, 10)),
            ("distant_bank", (200, 63, 10)),
        ):
            with self.subTest(kind=kind):
                old, new = pos, (64, 63, 10)
                lava = {"name": "lava", "properties": {"level": 0}}
                clock = _FakeClock()
                world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [{**lava, "pos": new}]})
                loop, state, _ = self._make_loop(world, clock=clock)
                state.set_inventory({"items": [{"name": "bucket", "count": 1}]})
                memo = memo_for(state)
                memo.observe_lava(old, lava, fresh=True)
                if kind != "unverified":
                    x, y, z = old
                    memo.record_lava_stance(old, (x - 1, y + 1, z))
                if kind == "source_cooling":
                    memo.cool_lava_source(old, cooldown_s=300)

                loop._maybe_radar_scan()
                loop._radar_pending.result(timeout=2)
                loop._maybe_radar_scan()

                self.assertIn(new, {entry.pos for entry in memo.query("lava_source")})

    def test_lava_radar_scans_when_only_deep_pools_are_remembered_at_surface(self):
        for has_stance in (False, True):
            with self.subTest(has_stance=has_stance):
                clock = _FakeClock()
                new = (96, 63, 10)
                lava = {"name": "lava", "properties": {"level": 0}}
                world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [{**lava, "pos": new}]})
                loop, state, _ = self._make_loop(world, clock=clock)
                state.set_inventory({"items": [{"name": "bucket", "count": 1}]})
                memo = memo_for(state)
                for deep in ((24, 33, 10), (48, -48, 10)):
                    memo.observe_lava(deep, lava)
                    if has_stance:
                        x, y, z = deep
                        memo.record_lava_stance(deep, (x - 1, y + 1, z), route_kind="mine")

                loop._maybe_radar_scan()
                loop._radar_pending.result(timeout=2)
                loop._maybe_radar_scan()

                self.assertEqual([call for call in world.find_blocks_calls if "lava" in call["types"]],
                                 [{"types": ["lava", "lava_cauldron"], "radius": 128, "limit": 64}])
                self.assertIn(new, {entry.pos for entry in memo.query("lava_source")})

    def test_empty_lava_scan_is_not_repeated_in_the_same_cell_when_bucket_changes(self):
        clock = _FakeClock()
        world = _MockRoadsideWorld(clock=clock)
        loop, state, _ = self._make_loop(world, clock=clock)
        state.set_inventory({"items": [{"name": "water_bucket", "count": 1}]})
        loop._maybe_radar_scan()
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan()

        clock.advance(31)
        state.set_inventory({"items": [{"name": "bucket", "count": 1}]})
        loop._maybe_radar_scan(idle=True)
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan(idle=True)
        water_and_lava = [call["types"] for call in world.find_blocks_calls
                          if "water" in call["types"] or "lava" in call["types"]]
        self.assertEqual(water_and_lava, [["lava", "lava_cauldron"], ["water"]])

    def test_focused_lava_radar_unlocks_bucket_goal_beyond_roadside_range(self):
        clock = _FakeClock()
        world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [
            {"name": "lava", "pos": (13, 63, 10), "properties": {"level": 1}},
            {"name": "lava", "pos": (64, 63, 10), "properties": {"level": 0}},
        ]})
        state = State()
        state.set_status({**world.status(), "on_ground": True, "time_of_day": 6000})
        state.set_inventory({"items": [{"name": "bucket", "count": 2},
                                       {"name": "iron_pickaxe", "count": 1}]})
        planner = CampaignPlanner(mode="campaign", strategy="rule", target_goal="lava_bucket", clock=clock)
        loop = MainLoop(world, state, CountingExecutor(world, state), planner,
                        config=LoopConfig(target_goal="lava_bucket", enable_monitor=False),
                        clock=clock, log=lambda *_: None)

        loop._maybe_roadside_scan(force=True)
        self.assertIn("lava_bucket", planner.rules.blocked_targets(state, "lava_bucket"))
        loop._maybe_radar_scan()
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan()

        self.assertEqual([entry.pos for entry in memo_for(state).query("lava_source")], [(64, 63, 10)])
        self.assertEqual(planner.rule_objective(state).goal_id, "lava_bucket")
        skill, reason = planner.rules.expand_objective_skill(state)
        self.assertEqual(getattr(skill, "name", None), "fill_lava_bucket", reason)

    def test_water_radar_skips_dispatch_if_bucket_was_filled_during_structure_scan(self):
        clock = _FakeClock()
        world = _MockRoadsideWorld(clock=clock)
        loop, state, _ = self._make_loop(world, clock=clock)
        state.set_inventory({"items": [{"name": "bucket", "count": 1}]})
        find = world.find_blocks

        def fill_bucket(**kwargs):
            payload = find(**kwargs)
            if len(world.find_blocks_calls) == 1:
                state.set_inventory({"items": [{"name": "water_bucket", "count": 1}]})
            return payload

        with patch.object(world, "find_blocks", side_effect=fill_bucket):
            loop._maybe_radar_scan()
            loop._radar_pending.result(timeout=2)
            loop._maybe_radar_scan()

        self.assertEqual([call["types"] for call in world.find_blocks_calls[2:]],
                         [["lava", "lava_cauldron"]])
        self.assertTrue(all("water" not in call["types"] for call in world.find_blocks_calls))

    def test_radar_rescans_the_same_column_at_mining_depths(self):
        clock = _FakeClock()
        world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [
            {"name": "waxed_oxidized_copper_bulb", "pos": [11, -30, 12]},
            {"name": "sculk_shrieker", "pos": [124, -54, 10]},
        ]})
        world.pos = (10.5, 105.0, 10.5)
        loop, state, _ = self._make_loop(world, clock=clock)
        memo = memo_for(state)

        with patch.object(world, "get_block", side_effect=AssertionError("radar must not read individual blocks")):
            for y, dispatch, expected_trial, expected_dark in (
                (105.0, True, [], []),
                (63.0, True, [(11, -30, 12)], []),
                (64.0, False, [(11, -30, 12)], []),
                (16.0, True, [(11, -30, 12)], []),
                (-54.0, True, [(11, -30, 12)], [(124, -54, 10)]),
            ):
                with self.subTest(y=y):
                    world.pos = (10.5, y, 10.5)
                    state.set_status(world.status())
                    loop._maybe_radar_scan()
                    if dispatch:
                        self.assertIsNotNone(loop._radar_pending)
                        loop._radar_pending.result(timeout=2)
                        loop._maybe_radar_scan()
                    else:
                        self.assertIsNone(loop._radar_pending)
                    self.assertEqual(memo.landmarks("trial_chambers"), expected_trial)
                    self.assertEqual(memo.landmarks("deep_dark"), expected_dark)

            for y in (16.0, 105.0, -54.0, 63.0, 64.0, 63.0):
                world.pos = (10.5, y, 10.5)
                state.set_status(world.status())
                loop._maybe_radar_scan(idle=True)
                self.assertIsNone(loop._radar_pending)

        self.assertEqual([(call["radius"], call["limit"]) for call in world.find_blocks_calls],
                         [(128, 64)] * 8)

    def test_layer_crossed_in_flight_rescans_after_landing(self):
        clock = _FakeClock()
        started, release = Event(), Event()

        class World(_MockRoadsideWorld):
            def find_blocks(self, **kwargs):
                payload = super().find_blocks(**kwargs)
                if len(self.find_blocks_calls) == 1:
                    started.set()
                    release.wait(timeout=2)
                return payload

        world = World(clock=clock)
        world.pos = (10.5, -15.75, 10.5)
        loop, state, _ = self._make_loop(world, clock=clock)
        loop._maybe_radar_scan()
        pending = loop._radar_pending
        try:
            self.assertTrue(started.wait(timeout=2))
            world.pos = (10.5, -16.25, 10.5)
            state.set_status({**world.status(), "on_ground": True})
            loop._maybe_radar_scan()
            self.assertIs(loop._radar_pending, pending)
        finally:
            release.set()
        pending.result(timeout=2)

        state.set_status({**world.status(), "on_ground": False})
        loop._maybe_radar_scan()
        self.assertIsNone(loop._radar_pending)
        state.set_status({**world.status(), "on_ground": True})
        loop._maybe_radar_scan()
        self.assertIsNotNone(loop._radar_pending)
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan()
        self.assertEqual([call["radius"] for call in world.find_blocks_calls], [128] * 4)

    def test_secondary_radar_prunes_only_confirmed_biome_blocks(self):
        clock = _FakeClock()
        world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [
            {"name": "birch_log", "pos": [40, 64, 10]},
            {"name": "spruce_log", "pos": [60, 64, 10]},
            {"name": "cherry_log", "pos": [80, 64, 10]},
            {"name": "dark_oak_log", "pos": [100, 64, 10]},
        ]})
        loop, state, _ = self._make_loop(world, clock=clock)
        memo = memo_for(state)
        for i, (dimension, biome) in enumerate((
            ("overworld", "old_growth_birch_forest"),
            ("overworld", "taiga"),
            ("the_nether", "dark_forest"),
            ("overworld", "pale_garden"),
        )):
            memo.record_biome(biome, dimension=dimension, pos=(1, 64, 1), observed_at=2 * i + 1)
            memo.record_biome(biome, dimension=dimension, pos=(17, 64, 1), observed_at=2 * i + 2)
        memo.record_biome("cherry_grove", pos=(1, 64, 1), observed_at=9)

        loop._maybe_radar_scan(idle=True)
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan(idle=True)

        rare, secondary = world.find_blocks_calls
        self.assertTrue({"birch_log", "spruce_log", "pale_oak_log", "pale_moss_block"}.isdisjoint(secondary["types"]))
        self.assertIn("creaking_heart", rare["types"])
        self.assertEqual(memo.landmarks("cherry_grove"), [(1, 64, 1), (80, 64, 10)])
        self.assertEqual(memo.landmarks("dark_forest"), [(100, 64, 10)])

    def test_failed_lane_does_not_discard_or_repeat_successful_lane(self):
        for failed_type, successful_tag, retried_tag in (
            ("hay_block", "birch_forest", "village"),
            ("birch_log", "village", "birch_forest"),
        ):
            with self.subTest(failed_type=failed_type):
                clock = _FakeClock()
                world = _MockRoadsideWorld(clock=clock, blocks_resp={"blocks": [
                    {"name": "hay_block", "pos": [112, 64, 10]},
                    {"name": "birch_log", "pos": [60, 64, 10]},
                ]})
                loop, state, _ = self._make_loop(world, clock=clock)
                find = world.find_blocks

                def one_failure(**kwargs):
                    if failed_type in kwargs["types"]:
                        world.blocks_err = ApiError("not_ready", "chunks loading")
                    try:
                        return find(**kwargs)
                    finally:
                        world.blocks_err = None

                with patch.object(world, "find_blocks", side_effect=one_failure):
                    loop._maybe_radar_scan(idle=True)
                    loop._radar_pending.result(timeout=2)
                    loop._maybe_radar_scan(idle=True)
                memo = memo_for(state)
                self.assertTrue(memo.has_landmark(successful_tag))
                self.assertFalse(memo.has_landmark(retried_tag))
                self.assertEqual(len(world.find_blocks_calls), 2)

                clock.advance(31)
                loop._maybe_radar_scan(idle=True)
                loop._radar_pending.result(timeout=2)
                loop._maybe_radar_scan(idle=True)
                self.assertEqual([failed_type in call["types"] for call in world.find_blocks_calls],
                                 [failed_type == "hay_block", failed_type == "birch_log", True])
                self.assertTrue(memo.has_landmark(retried_tag))

    def test_multistep_travel_samples_biome_and_never_waits_for_radar(self):
        clock = _FakeClock()
        started, release = Event(), Event()

        class World(_MockRoadsideWorld):
            def find_blocks(self, **kwargs):
                if kwargs["radius"] == 128 and self.pos[2] < 0:
                    started.set()
                    release.wait(timeout=2)
                return super().find_blocks(**kwargs)

        world = World(clock=clock)
        loop, state, _ = self._make_loop(world, clock=clock)

        def travel(skill, ex, state):
            loop._radar_pending.result(timeout=2)  # Startup panorama complete at the initial position.
            world.pos = (30.5, 64, 10.5)
            state.set_status(world.status())
            yield rec("move_to")
            self.assertEqual(len(world.find_blocks_calls), 2)
            world.pos, world.biome = (30.5, 64, -9.5), "taiga"
            state.set_status(world.status())
            yield rec("move_to")
            self.assertTrue(started.wait(timeout=2))
            self.assertFalse(loop._radar_pending.done())
            self.assertIn("taiga", memo_for(state).biomes())
            release.set()
            loop._radar_pending.result(timeout=2)
            yield rec("travel_continues")

        try:
            with patch.object(_OneTickSkill, "run", travel):
                self.assertEqual(loop.run().stop_reason, "max_steps_reached")
        finally:
            release.set()
        self.assertEqual([call["radius"] for call in world.find_blocks_calls], [128, 128, 128, 128])

    def test_inflight_panorama_cannot_publish_into_another_dimension(self):
        clock = _FakeClock()
        started, release = Event(), Event()

        class World(_MockRoadsideWorld):
            def find_blocks(self, **kwargs):
                if "hay_block" in kwargs["types"]:
                    started.set()
                    release.wait(timeout=2)
                    return {"blocks": [{"name": "hay_block", "pos": [112, 64, 10]}]}
                return super().find_blocks(**kwargs)

        world = World(clock=clock)
        loop, state, _ = self._make_loop(world, clock=clock)
        loop._maybe_radar_scan()
        try:
            self.assertTrue(started.wait(timeout=2))
            pending = loop._radar_pending
            world.dimension = "the_nether"
            state.set_status(world.status())
            loop._maybe_radar_scan()
            self.assertIs(loop._radar_pending, pending)
        finally:
            release.set()
        pending.result(timeout=2)
        loop._maybe_radar_scan()
        loop._radar_pending.result(timeout=2)
        loop._maybe_radar_scan()
        self.assertFalse(memo_for(state).has_landmark("village", dimension="overworld"))
        self.assertFalse(memo_for(state).has_landmark("village", dimension="the_nether"))
        self.assertIn("nether_bricks", world.find_blocks_calls[0]["types"])

    def test_explorers_choose_safe_radar_heading_over_default_east(self):
        class Land(GridWorld):
            def find_blocks(self, types=None, radius=16, limit=64):
                if types is None:
                    return {"blocks": {}}
                return {"blocks": [
                    {"name": name, "pos": list(pos)} for pos, name in self.blocks.items() if name in types
                ][:limit]}

        for skill in (ScoutIsland(radius=24), SurveyIsland(sectors=1, radius=24)):
            with self.subTest(skill=skill.name):
                reset_world_memo()
                world = Land(blocks={(x, 63, 0): "grass_block" for x in (0, -24, 24)},
                             items={"oak_log": 1, "stone_pickaxe": 1})
                ex, state = world.session()
                memo_for(state).record_landmark("village", (-100, 64, 0), meta={"radar": True})
                steps = drive(skill, ex, state)
                first_move = next(row for row in steps if row and row["op"] == "move_to")
                self.assertEqual(first_move["pos"], [-23.5, 64, 0.5])


if __name__ == "__main__":
    unittest.main()
