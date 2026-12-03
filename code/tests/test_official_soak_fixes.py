"""2026-11-19 官方长跑实测暴露的 3 类卡死/烧 Token 根因回归单测（verified: offline）。

覆盖：
1. CraftGear 优先复用 WorldResourceMemo.stations / KNOWN_TABLES 已有工作台（缺 4 木板不再误报木板不足），
   且寻路失败时不永久遗忘真实存在的工作台；MineStone 下挖阶梯同步写入 MINE_TRAILS；
2. ScoutIsland 先沿已知矿井返表，受阻时换阶或就地脱困，未返表不扫安全陆地；保留露天凹坑的站点脱困。
3. strategy="llm" 下：rules.choose() 已有规则技能时不触发旧战术 LLM 菜单兜底；真正无技能时对
   skill_fallback 强制冷却与指数退避；MainLoop Tier 3 goal_abandoned(target=None) 不做 0ms 忙等空转。
"""
from __future__ import annotations

import json
import math
import unittest
from unittest.mock import DEFAULT, patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, PlanDecision
from mcagent.loop.starter_skills import (
    KNOWN_TABLES,
    _TABLE_PLACE_FAILURES,
    CraftGear,
    GatherWood,
    MineStone,
    ScoutIsland,
    reset_world_memo as reset_starter_memory,
)
from mcagent.planner import skill_choice
from mcagent.planner.llm import LLMClient
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import base as skill_base
from mcagent.skills.base import Param, Skill, rec
from mcagent.skills.mine_return import MINE_TRAILS, record_mine_trail
from mcagent.skills.testing import drive
from mcagent.skills.world_memo import memo_for, reset_all_world_memos as reset_world_memo
from tests.test_loop_soak import RichGridWorld as GridWorld


def _ok_json(obj: dict) -> tuple[int, str]:
    return 200, json.dumps({
        "choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }, ensure_ascii=False)


class _DummyRescueSkill(Skill):
    name = "dummy_rescue"
    description = "无目标无规则技能时的占位兜底技能"
    params = {"n": Param(int, "步数", default=1, min=1, max=3)}
    goal = "rescue:dummy"
    cooldown_s = 1.0
    verified = "offline"

    def run(self, ex, state):
        yield rec("noop", {"n": self.args["n"]})


class CraftGearReuseTableTests(unittest.TestCase):
    def setUp(self):
        reset_starter_memory()
        reset_world_memo()
        skill_base._COOLDOWN.clear()

    def tearDown(self):
        reset_starter_memory()
        reset_world_memo()
        skill_base._COOLDOWN.clear()

    def test_empty_craft_retries_and_next_gear_reuses_new_table_from_memo(self):
        world = GridWorld(
            blocks={(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
            items={"crafting_table": 1, "stick": 3, "cobblestone": 5},
        )
        ex, state = world.session()
        with (
            patch.object(world, "craft", wraps=world.craft, side_effect=[
                {"crafted": "stone_pickaxe", "gained": 0, "used_table": True},
                DEFAULT,
            ]),
            patch("mcagent.loop.starter_skills.time.sleep"),
        ):
            steps = drive(CraftGear(item="stone_pickaxe"), ex, state)
        self.assertEqual([s["op"] for s in steps], ["place", "craft", "craft"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        pos = tuple(steps[0]["result"]["pos"])
        self.assertEqual(world.blocks[pos], "crafting_table")
        self.assertIn(pos, memo_for(state).stations("crafting_table"))

        # 复用只允许走台账，不走扫描或 KNOWN_TABLES。
        KNOWN_TABLES.clear()
        with patch.object(world, "find_blocks", return_value={"blocks": []}):
            steps = drive(CraftGear(item="stone_sword"), ex, state)
        self.assertEqual([s["op"] for s in steps], ["craft"])
        self.assertEqual(state.count("stone_sword"), 1)

    def test_existing_table_window_timeout_skips_it_after_shared_backoff(self):
        backup = (13, 64, 0)
        for distance in (1, 8):
            with self.subTest(distance=distance):
                failed = (distance, 64, 0)
                world = GridWorld(
                    blocks={
                        failed: "crafting_table", backup: "crafting_table",
                        (distance - 1, 63, 0): "grass_block", (12, 63, 0): "grass_block",
                    },
                    items={"stick": 2, "cobblestone": 4},
                )
                ex, state = world.session()
                memo = memo_for(state)
                KNOWN_TABLES[:] = [failed]

                def approach(*args, pos, **kwargs):
                    world.st["pos"] = [pos[0] - 0.5, pos[1], pos[2] + 0.5]
                    return {"pos": world.st["pos"]}

                def timeout(*args, **kwargs):
                    # No inventory change is already handled by the shared station cooldown.
                    world.items["cobblestone"] -= 1
                    raise ApiError("window_timeout", "windowOpen")

                with (
                    patch.object(world, "move_to", side_effect=approach) as move,
                    patch("mcagent.skills.recipes.time") as clock,
                ):
                    clock.monotonic.return_value = 1000.0
                    with patch.object(world, "craft", side_effect=timeout) as craft:
                        with self.assertRaisesRegex(Replan, "window_timeout.*材料减少"):
                            drive(CraftGear(item="stone_pickaxe"), ex, state)
                    craft.assert_called_once()
                    self.assertEqual([tuple(c.kwargs["pos"]) for c in move.call_args_list],
                                     [failed] if distance > 1 else [])
                    self.assertTrue(memo.is_blocked(failed, category="station", error_code="window_timeout"))
                    self.assertNotIn(failed, KNOWN_TABLES)
                    self.assertFalse(memo.is_blocked(backup, category="station"))

                    clock.monotonic.return_value = 1029.0
                    ex.acts.clear()
                    with self.assertRaisesRegex(Replan, "3×3.*退避"):
                        drive(CraftGear(item="stone_pickaxe"), ex, state)
                    self.assertEqual(ex.acts, [])

                    clock.monotonic.return_value = 1031.0
                    steps = drive(CraftGear(item="stone_pickaxe"), ex, state)
                    self.assertEqual([tuple(s["pos"]) for s in steps if s["op"] == "move_to"], [backup])
                    self.assertEqual(tuple(steps[-1]["candidate_table"]), backup)
                    self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_newly_placed_table_is_not_blocked_by_window_timeout_with_material_loss(self):
        table = (1, 64, 0)
        world = GridWorld(
            blocks={(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
            items={"crafting_table": 1, "stick": 2, "cobblestone": 4},
        )
        ex, state = world.session()

        def timeout(*args, **kwargs):
            world.items["cobblestone"] -= 1
            raise ApiError("window_timeout", "windowOpen")

        with (
            patch.object(world, "craft", side_effect=timeout),
            patch("mcagent.skills.recipes.time.sleep"),
            self.assertRaisesRegex(Replan, "window_timeout.*材料减少"),
        ):
            drive(CraftGear(item="stone_pickaxe"), ex, state)
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertFalse(memo_for(state).is_blocked(table, category="station"))
        self.assertIn(table, KNOWN_TABLES)

    def test_safety_preemption_with_window_timeout_cause_does_not_block_table(self):
        table = (1, 64, 0)
        world = GridWorld(blocks={table: "crafting_table"}, items={"stick": 2, "cobblestone": 3})
        ex, state = world.session()

        def preempt(*args, **kwargs):
            ex.emergency("近敌")
            raise ApiError("window_timeout", "windowOpen")

        with patch.object(world, "craft", side_effect=preempt), self.assertRaisesRegex(Replan, "安全层抢占"):
            drive(CraftGear(item="stone_pickaxe"), ex, state)
        self.assertFalse(memo_for(state).is_blocked(table, category="station"))

    def _mine_craft_session(self, items, *, blocks=None):
        origin = (0.5, 59.0, 0.5)
        world = GridWorld(
            pos=origin,
            blocks={(0, 58, 0): "stone", (1, 58, 0): "stone",
                    (8, 67, 0): "crafting_table", (7, 66, 0): "grass_block",
                    **(blocks or {})},
            items=items,
        )
        ex, state = world.session()
        record_mine_trail(state, [(7.5, 67.0, 0.5), origin], scope=state.world_scope())
        return world, ex, state

    def _deep_furnace_exit(self, blocks, **items):
        bottom, mouth = (0.5, 33.0, 0.5), (18.5, 69.0, 0.5)
        world = GridWorld(
            pos=bottom,
            blocks={(0, 32, 0): "stone", (0, 35, 0): "stone", (1, 42, 0): "crafting_table",
                    (18, 68, 0): "podzol", **blocks},
            items={"cobblestone": 8, **items},
        )
        ex, state = world.session()
        record_mine_trail(state, [mouth, bottom], scope=state.world_scope())
        return world, ex, state

    def test_mine_furnace_rescans_from_exit_and_reuses_new_surface_table(self):
        for x in (19, 26):
            with self.subTest(x=x):
                table = (x, 69, 0)
                world, ex, state = self._deep_furnace_exit({
                    table: "crafting_table", (x - 1, 68, 0): "podzol",
                })
                move_to = world.move_to

                def approach(*args, pos, **kwargs):
                    # The pathfinder stops beside the solid table, not inside it.
                    if tuple(pos) == table:
                        pos = [x - 0.5, 69.0, 0.5]
                    return move_to(*args, pos=pos, **kwargs)

                with patch.object(world, "move_to", side_effect=approach):
                    steps = drive(CraftGear(item="furnace"), ex, state)

                self.assertEqual(ex.acts, ["move_to", "craft"] if x == 19 else ["move_to", "move_to", "craft"])
                self.assertEqual(steps[0]["reason"], "return_mine_trail")
                self.assertEqual(steps[-1]["candidate_table"], list(table))
                self.assertEqual(state.count("furnace"), 1)

    def test_mine_furnace_clears_exit_cover_without_blocking_the_way_out(self):
        refused = (17, 69, 0)
        for previously_refused in (False, True):
            with self.subTest(previously_refused=previously_refused):
                if previously_refused:
                    cover = (19, 69, 0)
                    blocks = {(19, 68, 0): "podzol", (17, 68, 0): "podzol", cover: "leaf_litter"}
                else:
                    # The covered east step is the only dry exit. The raised west
                    # spot can hold a table but has no headroom to walk through.
                    cover = (17, 70, 0)
                    blocks = {(19, 68, 0): "podzol", (19, 69, 0): "leaf_litter",
                              refused: "stone", cover: "leaf_litter", (17, 71, 0): "oak_leaves"}
                world, ex, state = self._deep_furnace_exit(blocks)
                site = (state.world_scope(), world.st.get("server"), (18, 69, 0))
                cooldown = {state: {(site, refused): math.inf}} if previously_refused else {}
                move_to = world.move_to

                def pick_up_table(*args, **kwargs):
                    result = move_to(*args, **kwargs)
                    if tuple(world.st["pos"]) == (18.5, 69.0, 0.5):
                        world.items["crafting_table"] = 1
                        state.invalidate_inventory()
                    return result

                with (patch.dict(_TABLE_PLACE_FAILURES, cooldown),
                      patch.object(world, "move_to", side_effect=pick_up_table)):
                    steps = drive(CraftGear(item="furnace"), ex, state)

                self.assertEqual(steps[0]["reason"], "return_mine_trail")
                self.assertEqual((steps[1]["reason"], steps[1]["pos"]), ("clear_crafting_table_spot", list(cover)))
                self.assertEqual([s["pos"] for s in steps if s["op"] == "place"], [list(cover)])
                self.assertEqual(state.count("furnace"), 1)

    def test_mine_sword_and_furnace_reuse_the_left_pickaxe_table_without_returning(self):
        world, ex, state = self._mine_craft_session(
            {"crafting_table": 1, "stick": 3, "cobblestone": 13, "oak_planks": 4, "stone_axe": 1},
            blocks={(-1, 58, 0): "stone"},  # Another dry exit remains open after placement.
        )
        steps = drive(CraftGear(item="stone_pickaxe"), ex, state)
        self.assertEqual([s["op"] for s in steps], ["place", "craft"])
        table = tuple(steps[0]["pos"])
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("stone_sword"), 0)
        self.assertEqual(state.count("furnace"), 0)

        for item in ("stone_sword", "furnace"):
            with self.subTest(item=item):
                ex.acts.clear()
                steps = drive(CraftGear(item=item), ex, state)
                self.assertEqual(ex.acts, ["craft"])
                self.assertEqual(steps[0]["item"], item)
                self.assertEqual(state.count(item), 1)
                self.assertEqual(world.blocks[table], "crafting_table")

    def test_mine_sword_uses_visible_table_before_a_higher_memo_station(self):
        near, high = (2, 60, 0), (8, 67, 0)
        world, ex, state = self._mine_craft_session(
            {"stone_pickaxe": 1, "stick": 1, "cobblestone": 2}, blocks={near: "crafting_table"},
        )
        world.st["pos"] = [0.6, 59.0, 0.5]  # Eye-to-table-center distance: about 1.9 blocks.
        memo_for(state).record_station("crafting_table", high)
        with patch.object(world, "find_blocks", return_value={"blocks": [
            {"name": "crafting_table", "pos": list(near)},
        ]}):
            steps = drive(CraftGear(item="stone_sword"), ex, state)
        self.assertEqual(ex.acts, ["craft"])
        self.assertEqual(steps[0]["candidate_table"], list(near))
        self.assertEqual(state.count("stone_sword"), 1)

    def test_mine_furnace_waits_for_dry_landing_after_approaching_a_lower_table(self):
        near = (-3, 57, 1)
        for hurt_on_landing in (False, True):
            with self.subTest(hurt_on_landing=hurt_on_landing):
                world, ex, state = self._mine_craft_session(
                    {"stone_pickaxe": 1, "cobblestone": 8},
                    blocks={near: "crafting_table", (-1, 57, 0): "stone"},
                )
                move_to, status = world.move_to, world.status
                airborne_frames = 0

                def approach(*args, pos, **kwargs):
                    nonlocal airborne_frames
                    self.assertEqual(pos, list(near))
                    airborne_frames = 2
                    world.st.update(on_ground=False, velocity=[0, -3.105, 0])
                    return move_to(*args, pos=[-0.5, 58.8, 0.5], **kwargs)

                def status_after_move(*args, **kwargs):
                    nonlocal airborne_frames
                    if airborne_frames:
                        airborne_frames -= 1
                    elif world.st["on_ground"] is False:
                        world.st.update(pos=[-0.5, 58.0, 0.5], on_ground=True, velocity=[0, 0, 0])
                        if hurt_on_landing:
                            world.st["health"] -= 1
                    return status(*args, **kwargs)

                with (
                    patch.object(world, "move_to", side_effect=approach),
                    patch.object(world, "status", side_effect=status_after_move),
                ):
                    if hurt_on_landing:
                        with self.assertRaisesRegex(Replan, "接近工作台期间会话或安全状态变化"):
                            drive(CraftGear(item="furnace"), ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                        self.assertEqual(state.count("furnace"), 0)
                    else:
                        steps = drive(CraftGear(item="furnace"), ex, state)
                        self.assertEqual(ex.acts, ["move_to", "craft"])
                        self.assertEqual(steps[-1]["candidate_table"], list(near))
                        self.assertEqual(state.count("furnace"), 1)

    def test_mine_sword_approaches_real_near_table_before_placing_a_spare(self):
        near = (2, 59, 0)
        world, ex, state = self._mine_craft_session(
            {"stone_pickaxe": 1, "stick": 1, "cobblestone": 2, "crafting_table": 1},
            blocks={near: "crafting_table", (1, 59, 0): "stone", (1, 60, 0): "stone",
                    (2, 58, 1): "stone", (-1, 58, 0): "stone", (0, 58, 1): "stone"},
        )
        move_to = world.move_to

        def approach(*args, pos, **kwargs):
            self.assertEqual(pos, list(near))
            return move_to(*args, pos=[2.5, 59.0, 1.5], **kwargs)

        with patch.object(world, "move_to", side_effect=approach):
            steps = drive(CraftGear(item="stone_sword"), ex, state)
        self.assertEqual(ex.acts, ["move_to", "craft"])
        self.assertEqual(steps[-1]["candidate_table"], list(near))
        self.assertEqual(state.count("stone_sword"), 1)
        self.assertEqual(state.count("crafting_table"), 1)

    def test_mine_furnace_falls_back_to_local_table_only_after_watchdog_stop(self):
        near = (6, 59, 0)
        for mode in ("watchdog_error", "watchdog_partial", "external_stop"):
            with self.subTest(mode=mode):
                world, ex, state = self._mine_craft_session(
                    {"stone_pickaxe": 1, "oak_planks": 4, "cobblestone": 8},
                    blocks={near: "crafting_table", (-1, 58, 0): "stone"},
                )

                def approach(*args, **kwargs):
                    # Feed both interruption receipts through Executor's watchdog normalization.
                    if mode != "external_stop":
                        ex._in_flight_move.stopped = True
                    if mode == "watchdog_partial":
                        return {"interrupted_by": "stop", "pos": list(world.st["pos"])}
                    raise ApiError("interrupted", "Action move_to interrupted by stop",
                                   {"cause": "stop", "pos": list(world.st["pos"]), "dist_left": 6.2, "ms": 4766})

                with patch.object(world, "move_to", side_effect=approach) as move:
                    if mode == "external_stop":
                        with self.assertRaisesRegex(Replan, "interrupted"):
                            drive(CraftGear(item="furnace"), ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                        self.assertEqual(state.count("furnace"), 0)
                    else:
                        steps = drive(CraftGear(item="furnace"), ex, state)
                        self.assertEqual(ex.acts, ["move_to", "craft", "place", "craft", "dig"])
                        self.assertEqual(steps[0]["error_code"], "stalled")
                        self.assertEqual(steps[2]["reason"], "craft_gear_local_table")
                        # The current baseline packs only the table just placed in the mine.
                        self.assertEqual(steps[4]["pos"], steps[2]["pos"])
                        self.assertEqual(state.count("crafting_table"), 1)
                        self.assertEqual(state.count("furnace"), 1)
                move.assert_called_once()
                self.assertEqual(move.call_args.kwargs["pos"], list(near))

    def test_mine_sword_falls_back_if_the_near_table_disappears_or_is_occluded(self):
        near = (2, 59, 0)
        for occluded in (False, True):
            with self.subTest(occluded=occluded):
                blocks = {near: "crafting_table"}
                if occluded:
                    blocks.update({(1, 59, 0): "stone", (1, 60, 0): "stone"})
                world, ex, state = self._mine_craft_session(
                    {"stone_pickaxe": 1, "stick": 1, "cobblestone": 2}, blocks=blocks,
                )
                find_blocks = world.find_blocks
                move_to = world.move_to

                def scan(**kwargs):
                    result = find_blocks(**kwargs)
                    if not occluded:
                        world.blocks.pop(near, None)
                    return result

                def approach(*args, pos, **kwargs):
                    if occluded and tuple(pos) == near:
                        raise ApiError("path_not_found", "near table blocked by the mine wall")
                    return move_to(*args, pos=pos, **kwargs)

                with (
                    patch.object(world, "find_blocks", side_effect=scan),
                    patch.object(world, "move_to", side_effect=approach),
                ):
                    steps = drive(CraftGear(item="stone_sword"), ex, state)
                if occluded:
                    self.assertEqual(ex.acts, ["move_to", "move_to", "craft"])
                    self.assertEqual(steps[0]["pos"], list(near))
                else:
                    self.assertEqual(ex.acts, ["move_to", "craft"])
                self.assertEqual(steps[-2]["reason"], "return_mine_trail")
                self.assertEqual(state.count("stone_sword"), 1)

    def test_mine_sword_falls_back_if_near_table_disappears_while_making_sticks(self):
        near = (1, 59, 0)
        world, ex, state = self._mine_craft_session(
            {"stone_pickaxe": 1, "oak_planks": 2, "cobblestone": 2},
            blocks={near: "crafting_table"},
        )
        craft = world.craft

        def craft_and_remove_near_table(item, count, **kwargs):
            result = craft(item, count, **kwargs)
            if item == "stick":
                del world.blocks[near]
            return result

        with patch.object(world, "craft", side_effect=craft_and_remove_near_table):
            steps = drive(CraftGear(item="stone_sword"), ex, state)
        self.assertEqual(ex.acts, ["craft", "move_to", "craft"])
        self.assertEqual(steps[0]["item"], "stick")
        self.assertEqual(steps[1]["reason"], "return_mine_trail")
        self.assertEqual(state.count("stone_sword"), 1)

    def test_exhausted_empty_crafts_replan_instead_of_reclaiming_expedition_table(self):
        world = GridWorld(
            pos=(40.5, 64, 0.5),
            blocks={(40, 63, 0): "grass_block", (41, 63, 0): "grass_block"},
            items={"stone_axe": 1, "crafting_table": 1, "stick": 2, "cobblestone": 3},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_spawn([0, 64, 0])
        with (
            patch.object(world, "craft", return_value={"crafted": "stone_pickaxe", "gained": 0}),
            patch("mcagent.loop.starter_skills.time.sleep"),
            self.assertRaisesRegex(Replan, "stone_pickaxe.*未增加"),
        ):
            drive(CraftGear(item="stone_pickaxe"), ex, state)

        self.assertEqual(ex.acts, ["place", "craft", "craft", "craft"])
        self.assertEqual(memo.stations("crafting_table"), [(41, 64, 0)])
        self.assertEqual(world.blocks[(41, 64, 0)], "crafting_table")

    def test_night_starter_does_not_retry_after_taking_damage(self):
        world = GridWorld(
            blocks={(0, 63, 0): "grass_block", (1, 63, 0): "grass_block"},
            items={"crafting_table": 1, "stick": 2, "cobblestone": 3},
        )
        world.st.update(is_day=False, time_of_day=14000, on_ground=True)
        ex, state = world.session()

        def empty_craft(item, count, **_):
            world.st["health"] -= 1
            return {"crafted": item, "gained": 0}

        with (
            patch.object(world, "craft", side_effect=empty_craft),
            patch("mcagent.loop.starter_skills.time.sleep"),
            self.assertRaisesRegex(Replan, "夜间开局受伤"),
        ):
            drive(CraftGear(item="stone_pickaxe"), ex, state)
        self.assertEqual(ex.acts, ["place", "craft"])

    def test_craft_furnace_reuses_memo_station_table_without_extra_planks(self):
        # 复现官方 t=158s：背包有 127 圆石、仅 1 块云杉木板（不够造新工作台），
        # find_blocks(crafting_table, r=16) 未直接返回，但 memo.stations 记着 [10, 64, 0] 的工作台。
        blocks = {
            (10, 64, 0): "crafting_table",
            (10, 63, 0): "grass_block",
            (9, 63, 0): "grass_block",
            (0, 63, 0): "grass_block",
        }
        world = GridWorld(
            blocks=blocks,
            items={"cobblestone": 127, "spruce_planks": 1, "stick": 4},
            pos=(0.5, 64.0, 0.5),
        )
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", [10, 64, 0], dimension="overworld")

        orig_find = world.find_blocks
        def find_no_table(types=None, radius=16, limit=20, **kw):
            if types and "crafting_table" in types:
                return {"blocks": []}
            return orig_find(types=types, radius=radius, limit=limit, **kw)
        world.find_blocks = find_no_table

        orig_craft = world.craft
        def craft_furnace(item, count=1, **kw):
            if item == "furnace":
                world.items["cobblestone"] -= 8
                world.items["furnace"] = world.items.get("furnace", 0) + 1
                return {"crafted": "furnace", "count": 1}
            return orig_craft(item, count, **kw)
        world.craft = craft_furnace

        sk = CraftGear(item="furnace")
        recs = drive(sk, ex, state, max_steps=10)
        self.assertGreaterEqual(state.count("furnace"), 1, f"未复用已知工作台合成熔炉: {recs}")

    def test_craft_gear_climbs_mine_trail_to_surface_station_and_retains_station_memo(self):
        # 身处地下 y=59 矿井，MINE_TRAILS 记着回地表 y=64 入口，memo.stations 记着地表工作台 [10, 64, 0]；
        # 验证 CraftGear 先沿 MINE_TRAILS 爬出矿井再接近地表工作台，且 memo.stations 持久保留工作台记录。
        blocks = {
            (10, 64, 0): "crafting_table",
            (10, 63, 0): "grass_block",
            (0, 63, 0): "grass_block",
            (0, 58, 0): "stone",
        }
        world = GridWorld(
            blocks=blocks,
            items={"cobblestone": 16, "spruce_planks": 1},
            pos=(0.5, 59.0, 0.5),
        )
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", [10, 64, 0], dimension="overworld")
        record_mine_trail(state, [(0.5, 64.0, 0.5), (0.5, 59.0, 0.5)], scope=state.world_scope())

        orig_craft = world.craft
        def craft_furnace(item, count=1, **kw):
            if item == "furnace":
                world.items["cobblestone"] -= 8
                world.items["furnace"] = world.items.get("furnace", 0) + 1
                return {"crafted": "furnace", "count": 1}
            return orig_craft(item, count, **kw)
        world.craft = craft_furnace

        sk = CraftGear(item="furnace")
        recs = drive(sk, ex, state, max_steps=10)
        self.assertGreaterEqual(state.count("furnace"), 1, f"未先爬井再复用工作台合成熔炉: {recs}")
        self.assertIn((10, 64, 0), memo_for(state).stations("crafting_table", dimension="overworld"))

    def test_mine_stone_stair_descent_records_mine_trails(self):
        # 构造无可直挖石头、必须向下挖 1 格阶梯的环境，验证 MINE_TRAILS 记录了入口与下挖点
        blocks = {}
        for x in range(-3, 5):
            for z in range(-3, 5):
                blocks[(x, 62, z)] = "stone"
                blocks[(x, 63, z)] = "dirt"
        blocks[(1, 63, 0)] = "dirt"
        blocks[(1, 62, 0)] = "dirt"
        blocks[(1, 61, 0)] = "stone"  # 阶梯底板
        world = GridWorld(
            blocks=blocks,
            items={"stone_pickaxe": 1},
            pos=(0.5, 64.0, 0.5),
        )
        ex, state = world.session()
        orig_find = world.find_blocks
        def no_exposed_stones(types=None, radius=16, limit=24, **kw):
            return {"blocks": []}
        world.find_blocks = no_exposed_stones

        sk = MineStone(count=1)
        try:
            drive(sk, ex, state, max_steps=6)
        except Replan:
            pass
        self.assertGreaterEqual(len(MINE_TRAILS[state].trails[-1].waypoints), 2)


class ScoutIslandUndergroundEscapeTests(unittest.TestCase):
    def setUp(self):
        reset_starter_memory()
        reset_world_memo()
        skill_base._COOLDOWN.clear()

    def tearDown(self):
        reset_starter_memory()
        reset_world_memo()
        skill_base._COOLDOWN.clear()

    def _shaft_world(self, blocks=None, *, entry=(41, 64, 0), items=None):
        world = GridWorld(
            pos=(0.5, 23.0, 0.5),
            blocks={(0, 22, 0): "stone", (0, 25, 0): "stone", **(blocks or {})},
            items=items,
        )
        ex, state = world.session()
        memo_for(state).set_mine_shaft(entry, lowest_y=23, lowest_pos=[0, 23, 0], heading=(-1, 0))
        return world, ex, state

    def test_scout_follows_shaft_before_first_surface_scan(self):
        blocks = {(0, 43, 8): "grass_block"}
        for x in range(1, 41):
            for dy, z in ((-1, 0), (2, 0), (0, -1), (1, -1), (0, 1), (1, 1)):
                blocks[x, 23 + x + dy, z] = "stone"
        for x in range(41, 69):
            blocks[x, 63, 0] = "grass_block"
        world, ex, state = self._shaft_world(blocks)

        drive(ScoutIsland(), ex, state)

        first_scan = next(i for i, (op, _) in enumerate(world.calls) if op == "find_blocks")
        moves = [args["pos"] for op, args in world.calls[:first_scan] if op == "move_to"]
        self.assertGreater(len(moves), 1)
        for x, y, z in moves:
            self.assertGreater(y, 23)
            self.assertAlmostEqual(x - 0.5, y - 23)
            self.assertEqual(z, 0.5)
        self.assertEqual(moves[-1], [41.5, 64.0, 0.5])
        self.assertEqual(state.pos, [68.5, 64.0, 0.5])

    def test_scout_recovers_sideways_then_climbs_without_retrying_blocked_shaft(self):
        blocks = {(0, 22, 1): "stone", (0, 25, 1): "stone"}
        for x in range(1, 6):
            for y in range(22 + x, 26 + x):
                blocks[x, y, 1] = "stone"
        for x in range(6, 15):
            blocks[x, 28, 1] = "grass_block"
        world, ex, state = self._shaft_world(blocks, entry=(6, 29, 0), items={"stone_pickaxe": 1})
        move = world.move_to
        blocked_exit = [6.5, 29.0, 0.5]

        def reject_exit(*args, **kwargs):
            if kwargs["pos"] == blocked_exit:
                world.calls.append(("move_to", {"pos": kwargs["pos"]}))
                raise ApiError("path_not_found", "blocked shaft")
            return move(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=reject_exit):
            steps = drive(ScoutIsland(), ex, state)

        first_scan = next(i for i, (op, _) in enumerate(world.calls) if op == "find_blocks")
        actions = world.calls[:first_scan]
        moves = [args["pos"] for op, args in actions if op == "move_to"]
        self.assertEqual(moves[:2], [blocked_exit, [0.5, 23.0, 1.5]])
        self.assertEqual(moves.count(blocked_exit), 1)
        self.assertIn([1, 24, 1], [s["pos"] for s in steps if s["op"] == "dig"])
        self.assertEqual(state.pos, [14.5, 29.0, 1.5])

    def test_scout_and_wood_do_not_reissue_blocked_anchor_or_stair_from_same_cell(self):
        blocks = {(1, 23, 0): "stone", (0, 43, 8): "grass_block"}
        world, ex, state = self._shaft_world(blocks, items={"stone_pickaxe": 1})
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "no movement")) as move:
            with self.assertRaisesRegex(EnvBlocked, "地下矿道"):
                drive(ScoutIsland(), ex, state)
            self.assertTrue(any(call.kwargs["pos"] == [1.5, 24.0, 0.5] for call in move.call_args_list))
            self.assertFalse(any(op == "find_blocks" for op, _ in world.calls))
            move.reset_mock()
            with self.assertRaisesRegex(EnvBlocked, "地下矿道"):
                drive(GatherWood(count=1), ex, state)
            with self.assertRaisesRegex(EnvBlocked, "地下矿道"):
                drive(ScoutIsland(), ex, state)
            move.assert_not_called()
        self.assertEqual(memo_for(state).get_mine_shaft()["entry"], [41, 64, 0])

    def test_scout_escapes_open_pit_via_known_surface_station_when_stone_has_no_headroom(self):
        # 露天凹坑的地表站点不在正上方；采石断面不能当落点。
        blocks = {}
        for dx in range(-10, 11):
            for dz in range(-10, 11):
                if abs(dx) >= 5 or abs(dz) >= 5:
                    for y in range(51, 58):
                        blocks[(dx, y, dz)] = "stone"
        # 真实可落脚的缓坡：每批短跳最多抬升两格，工作台放在坡顶站位旁边。
        for x in range(23):
            floor = 51 + sum(x >= step for step in (4, 7, 11, 14, 18, 22))
            blocks[x, floor, 0] = "cobblestone"
            for y in range(floor + 1, 59):
                blocks.pop((x, y, 0), None)
        blocks[22, 57, 1] = "cobblestone"
        blocks[22, 58, 1] = "crafting_table"
        world = GridWorld(
            blocks=blocks,
            items={"stone_pickaxe": 1, "cobblestone": 64},
            pos=(0.5, 52.0, 0.5),
        )
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", [22, 58, 1], dimension="overworld")
        # 模拟常规 SAFE_GROUND 查询被石壁占满，但能走到已记录的站点。
        orig_find = world.find_blocks
        def buried_land_find(types=None, radius=16, limit=20, **kw):
            if types and "stone" in types and "grass_block" in types:
                return {"blocks": [{"name": "stone", "pos": [dx, 52, dz]} for dx in (-6, 6) for dz in (-6, 6)]}
            return orig_find(types=types, radius=radius, limit=limit, **kw)
        world.find_blocks = buried_land_find

        move = world.move_to

        def stop_beside_table(*args, **kwargs):
            if kwargs["pos"] == [22.5, 58.0, 1.5]:
                self.assertEqual(kwargs["rng"], 2)
                return move(*args, **{**kwargs, "pos": [22.5, 58.0, 0.5]})
            return move(*args, **kwargs)

        world.move_to = stop_beside_table

        sk = ScoutIsland(radius=36)
        recs = drive(sk, ex, state, max_steps=10)
        self.assertTrue(recs)
        prior = [0.5, 52.0, 0.5]
        for step in recs:
            self.assertEqual(step["op"], "move_to")
            self.assertLessEqual(math.dist(prior, step["pos"]), 10.0)
            rise = step["pos"][1] - prior[1]
            self.assertGreaterEqual(rise, 0.0)
            self.assertLessEqual(rise, 2.0)
            prior = step["result"]["pos"]
        self.assertEqual(recs[-1]["pos"], [22.5, 58.0, 1.5])
        self.assertEqual(state.pos, [22.5, 58.0, 0.5])

    def test_scout_digs_upward_staircase_when_trapped_underground_with_pickaxe(self):
        # 无矿井档案时，也必须沿 1×2 阶梯到达露天地面，而非升一格就算脱困。
        blocks = {}
        for x in range(-6, 8):
            for y in range(50, 58):
                for z in range(-6, 8):
                    blocks[(x, y, z)] = "stone"
        # 当前站立 1x2 空间 (0,52,0) & (0,53,0) 为空气
        del blocks[(0, 52, 0)]
        del blocks[(0, 53, 0)]
        for x in range(1, 9):
            blocks[(x, 51 + x, 0)] = "stone"
        world = GridWorld(
            blocks=blocks,
            items={"stone_pickaxe": 1, "cobblestone": 32},
            pos=(0.5, 52.0, 0.5),
        )
        ex, state = world.session()
        sk = ScoutIsland(radius=36)
        recs = drive(sk, ex, state)
        self.assertTrue(any(s["op"] == "dig" for s in recs))
        first_scan = next(i for i, (op, _) in enumerate(world.calls) if op == "find_blocks")
        exit_pos = [args["pos"] for op, args in world.calls[:first_scan] if op == "move_to"][-1]
        self.assertEqual(exit_pos, [8.5, 60.0, 0.5])


class StrategyTokenBlackHoleAndSpinTests(unittest.TestCase):
    def setUp(self):
        reset_starter_memory()
        reset_world_memo()
        skill_base._COOLDOWN.clear()
        self.now = 100.0

    def tearDown(self):
        reset_starter_memory()
        reset_world_memo()
        skill_base._COOLDOWN.clear()

    def _clock(self) -> float:
        return self.now

    def _wait_worker(self, planner: CampaignPlanner) -> None:
        sched = planner.scheduler
        if sched is not None and sched._worker is not None:
            sched._worker.join(timeout=2.0)

    def test_strategy_llm_does_not_bypass_rule_exploration_or_its_backoff(self):
        # 复现官方 291 万 Token 黑洞：current_objective=None 时，rules.choose() 已经有 scout_island，
        # 不得在后台仍派发旧战术 skill_fallback LLM 调用！
        state = State()
        state.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5]})
        state.set_inventory({"items": [{"name": "stone_pickaxe", "count": 1}]})

        calls = {"n": 0}
        def poster(*args):
            calls["n"] += 1
            return _ok_json({"skill": "scout_island", "args": {"radius": 32}, "why": "fallback"})

        llm = LLMClient(key="k", fast_proxy="", poster=poster, clock=self._clock, log=None)
        planner = CampaignPlanner(
            mode="campaign",
            strategy="llm",
            llm=llm,
            ledger=(),  # 模拟活动目标已空（全部挂起/完成）
            registry={"scout_island": ScoutIsland},
            min_verified="offline",
            clock=self._clock,
        )
        with patch.object(skill_choice, "choose", wraps=skill_choice.choose) as spy_choose:
            for _ in range(4):
                dec = planner.select(state, [])
                self._wait_worker(planner)
                self.assertIsNotNone(dec.skill)
                self.assertEqual(dec.skill.name, "scout_island")
                self.assertEqual(dec.source, "rule")
                planner.record_skill_outcome(dec.skill.name, ok=True)
            waiting = planner.select(state, [])
            self._wait_worker(planner)
            self.assertIsNone(waiting.skill, waiting.reason)
            self.assertGreater(waiting.cooldown_remaining_s, 0)
            spy_choose.assert_not_called()
            self.assertEqual(calls["n"], 0)

    def test_skill_fallback_obeys_cooldown_and_exponential_backoff(self):
        # 当 rules.choose() 也真正返回 None 时，首拍允许立刻触发 skill_fallback，
        # 但连续触发必须遵守冷却（>= model_min_interval_s）并在失败时指数退避，防止 5s 一次狂烧 Token。
        state = State()
        state.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5]})
        state.set_inventory({"items": []})

        calls = {"n": 0}
        def poster_bad(*args):
            calls["n"] += 1
            return _ok_json({"skill": "nonexistent_skill", "args": {}, "why": "invalid"})

        llm = LLMClient(key="k", fast_proxy="", poster=poster_bad, clock=self._clock, log=None)
        planner = CampaignPlanner(
            mode="campaign",
            strategy="llm",
            llm=llm,
            ledger=(),
            registry={"dummy_rescue": _DummyRescueSkill},
            min_verified="offline",
            clock=self._clock,
        )
        # t=100s：首次真正无技能 -> 立即派发第 1 次（skill_choice.choose 内含 attempts=2，故 poster=2）
        planner.select(state, [])
        self._wait_worker(planner)
        first_calls = calls["n"]
        self.assertGreaterEqual(first_calls, 1)

        # t=105s（仅过 5s < 20s）：回收上次失败结果，但不得立刻重发第 2 次！
        self.now = 105.0
        planner.select(state, [])
        self._wait_worker(planner)
        self.assertEqual(calls["n"], first_calls, "5s 内重复派发了 skill_fallback LLM！")

        # t=119s（仍 < 首次失败指数退避 40s）：依然拦截
        self.now = 119.0
        planner.select(state, [])
        self._wait_worker(planner)
        self.assertEqual(calls["n"], first_calls)

        # t=150s（超过首次失败退避 40s）：允许第 2 次派发
        self.now = 150.0
        planner.select(state, [])
        self._wait_worker(planner)
        self.assertGreater(calls["n"], first_calls)

    def test_tier3_goal_abandoned_with_no_target_sleeps_instead_of_busy_spin(self):
        # 复现官方日志 Tier 1 -> Tier 3 goal_abandoned: target=None abandoned=False 0ms 忙等空转
        world = GridWorld(blocks={(0, 63, 0): "grass_block"}, items={}, pos=(0.5, 64.0, 0.5))
        ex, state = world.session()

        sleeps: list[float] = []
        tick_calls = {"n": 0}

        class _CooldownEmptyPlanner:
            current_objective = None
            def select(self, st, failures):
                tick_calls["n"] += 1
                if len(sleeps) >= 3 or tick_calls["n"] > 40:
                    return PlanDecision(None, "idle", "测试止损退出", stop_episode=True)
                return PlanDecision(None, "idle", "全部冷却中", cooldown_blocked=True)
            def clear_tactical_cooldowns(self, st, goal_id=None, include_relocate=False):
                return []
            def make_relocate_skill(self, st):
                return None
            def abandon_goal(self, gid, *, state=None):
                return False

        cfg = LoopConfig(max_seconds=0.0, idle_sleep_s=1.0, max_steps=0)
        loop = MainLoop(world, state, ex, _CooldownEmptyPlanner(), config=cfg, log=lambda *_: None)
        loop._do_sleep = lambda sec: sleeps.append(sec)
        loop.run()
        self.assertGreaterEqual(len(sleeps), 3, f"Tier 3 target=None 发生了无 sleep 忙等空转 (ticks={tick_calls['n']}, sleeps={sleeps})")
        self.assertLessEqual(tick_calls["n"], 20, f"空转拍数过高: {tick_calls['n']}")


if __name__ == "__main__":
    unittest.main()
