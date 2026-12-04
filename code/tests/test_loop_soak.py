"""统一比赛主循环、死亡自愈、预期收敛核对与 HTTP 离线录制回放单测（verified: offline）。

全部用例断网可跑，覆盖：
1. 首批 5 个 L3 技能的契约检查与 `skills.testing.drive()` 单步单动作硬约束；
2. `MainLoop` 正常推进、中途死亡自愈重生、`keepInventory` 开/关双态阶段自动衔接、重生零多余 `/posture`；
3. `SoakObserver` 的技能后置判据核对、非死亡姿态泄漏检测、单次波动过滤与重复震荡升级、指纹去重、进度分曲线与基线对比；
4. `TapeClient` 脱敏录制（含后台 monitor 线程交错调用过滤）与 `replay_incident()` 离线确定性重现；
5. `focus` 定向模式、`--llm` 延迟统计与非法输出自动回退规则队列；
6. `code/mcagent` 与 `tools/test-island` 的零耦合隔离校验。
"""
from __future__ import annotations

import ast
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from mcagent.client import ApiError, Config
from mcagent.loop import (
    CampaignPlanner,
    LoopConfig,
    MainLoop,
    RulePlanner,
    SoakObserver,
    TapeClient,
    TapeRecorder,
    replay_incident,
    reset_world_memo,
)
from mcagent.loop.goals import GOAL_MAP, rank_actionable_goals
from mcagent.planner.llm import LLMClient
from mcagent.runtime import EnvBlocked, Executor, Replan, State
from mcagent.skills import REGISTRY, Skill, contract_errors, make, rec, register
from mcagent.skills import base as skill_base
from mcagent.skills.field import scan_blocks, scan_entities
from mcagent.skills.testing import CountingExecutor, GridWorld, drive
from mcagent.skills.world_memo import memo_for


class RichGridWorld(GridWorld):
    """扩展离线夹具以支持 `find_blocks` / `craft` / `use_item` / `advancements` 控制流测试。"""

    def __init__(self, pos=(0.5, 64.0, 0.5), blocks=None, items=None, keep_inventory: bool = True):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.keep_inventory = keep_inventory
        self.completed_advancements: list[str] = []
        self.protected_blocks: set[tuple[int, int, int]] = set()
        self.die_on_next_dig = False
        self._dead_polls_left = 0

    def status(self, timeout: float = 10) -> dict:
        if self._dead_polls_left > 0:
            self._dead_polls_left -= 1
            return {
                **self.st,
                "alive": False,
                "ready": False,
                "sneaking": False,
                "blocking": False,
                "last_death": {"pos": list(self.st["pos"]), "t": 1791881333488, "cause": "Bot was slain by Zombie"},
            }
        self.st["alive"] = True
        self.st["ready"] = True
        return super().status(timeout=timeout)

    def wait_ready(self, timeout: float = 120) -> dict:
        while self._dead_polls_left > 0:
            self.status()
        return self.status()

    def connect(self, timeout: float = 20) -> dict:
        return {"ok": True}

    def disconnect(self) -> dict:
        return {"ok": True}

    def advancements(self, status="completed", include_recipes=False) -> dict:
        return {
            "ready": True,
            "advancements": [{"id": aid, "status": "completed"} for aid in self.completed_advancements],
        }

    def get_entities(self, radius=32, types=None) -> dict:
        return {"entities": []}

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None) -> dict:
        self.calls.append(("find_blocks", {"types": types, "radius": radius}))
        cx, cy, cz = self.st["pos"]
        if not types:
            summary: dict[str, dict] = {}
            for (bx, by, bz), name in self.blocks.items():
                d = ((bx - cx) ** 2 + (by - cy) ** 2 + (bz - cz) ** 2) ** 0.5
                if d <= radius and name != "air":
                    entry = summary.setdefault(name, {"count": 0, "nearest": [bx, by, bz], "dist": round(d, 1)})
                    entry["count"] += 1
            return {"radius": radius, "scanned": len(self.blocks), "blocks": summary}

        allowed = set(types)
        out = []
        for (bx, by, bz), name in sorted(self.blocks.items()):
            if name not in allowed:
                continue
            d = ((bx - cx) ** 2 + (by - cy) ** 2 + (bz - cz) ** 2) ** 0.5
            if d <= radius:
                out.append({"name": name, "pos": [bx, by, bz], "dist": round(d, 2)})
        out.sort(key=lambda b: b["dist"])
        return {"total": len(out), "blocks": out[:limit]}

    def dig(self, pos, collect=True, *, stop_on=None) -> dict:
        tpos = (int(pos[0]), int(pos[1]), int(pos[2]))
        if self.die_on_next_dig:
            self.die_on_next_dig = False
            self._dead_polls_left = 2
            self.st["sneaking"] = False
            self.st["blocking"] = False
            if not self.keep_inventory:
                self.items.clear()
            self.st["pos"] = [0.5, 64.0, 0.5]
            raise ApiError("interrupted", "dig interrupted by death", {"interrupted_by": "death"})
        if tpos in self.protected_blocks:
            self.calls.append(("dig", {"pos": list(pos)}))
            raise ApiError("protected_region", "spawn protection rollback")
        raw = self.blocks.get(tpos, "air")
        res = super().dig(pos, collect=collect, stop_on=stop_on)
        if raw == "stone" and collect:
            # 原版挖 stone 掉落 cobblestone
            self.items["stone"] = max(0, self.items.get("stone", 0) - 1)
            self.items["cobblestone"] = self.items.get("cobblestone", 0) + 1
            if "minecraft:story/mine_stone" not in self.completed_advancements:
                self.completed_advancements.append("minecraft:story/mine_stone")
        return {**res, "gained": {"cobblestone": 1} if raw == "stone" else ({raw: 1} if raw != "air" else {})}

    def place(self, item, pos=None, *, stop_on=None) -> dict:
        if pos is None:
            x, y, z = int(self.st["pos"][0]), int(self.st["pos"][1]), int(self.st["pos"][2])
            pos = [x + 1, y, z]
        return super().place(item, pos=pos, stop_on=stop_on)

    def craft(self, item, count=1, *, stop_on=None) -> dict:
        self.calls.append(("craft", {"item": item, "count": count}))
        if item.endswith("_planks"):
            log_name = item.removesuffix("_planks") + "_log"
            self._need(log_name)
            self.items[log_name] -= 1
            self.items[item] = self.items.get(item, 0) + 4
            return {"crafted": item, "gained": 4}
        if item == "stick":
            plank = next((k for k, v in self.items.items() if k.endswith("_planks") and v >= 2), None)
            if not plank:
                raise ApiError("missing_ingredients", "need 2 planks")
            self.items[plank] -= 2
            self.items["stick"] = self.items.get("stick", 0) + 4
            return {"crafted": "stick", "gained": 4}
        if item == "crafting_table":
            plank = next((k for k, v in self.items.items() if k.endswith("_planks") and v >= 4), None)
            if not plank:
                raise ApiError("missing_ingredients", "need 4 planks")
            self.items[plank] -= 4
            self.items["crafting_table"] = self.items.get("crafting_table", 0) + 1
            return {"crafted": "crafting_table", "gained": 1}
        has_table = any(v == "crafting_table" for v in self.blocks.values())
        if not has_table:
            raise ApiError("need_crafting_table", "need nearby crafting_table")
        if item == "wooden_pickaxe":
            plank = next((k for k, v in self.items.items() if k.endswith("_planks") and v >= 3), None)
            if not plank or self.items.get("stick", 0) < 2:
                raise ApiError("missing_ingredients", "need 3 planks + 2 sticks")
            self.items[plank] -= 3
            self.items["stick"] -= 2
            self.items["wooden_pickaxe"] = self.items.get("wooden_pickaxe", 0) + 1
            return {"crafted": item, "gained": 1, "used_table": True}
        if item in ("stone_pickaxe", "stone_axe"):
            if self.items.get("cobblestone", 0) < 3 or self.items.get("stick", 0) < 2:
                raise ApiError("missing_ingredients", "need 3 cobble + 2 sticks")
            self.items["cobblestone"] -= 3
            self.items["stick"] -= 2
            self.items[item] = self.items.get(item, 0) + 1
            if item == "stone_pickaxe" and "minecraft:story/upgrade_tools" not in self.completed_advancements:
                self.completed_advancements.append("minecraft:story/upgrade_tools")
            return {"crafted": item, "gained": 1, "used_table": True}
        if item == "stone_sword":
            if self.items.get("cobblestone", 0) < 2 or self.items.get("stick", 0) < 1:
                raise ApiError("missing_ingredients", "need 2 cobble + 1 stick")
            self.items["cobblestone"] -= 2
            self.items["stick"] -= 1
            self.items["stone_sword"] = self.items.get("stone_sword", 0) + 1
            return {"crafted": item, "gained": 1, "used_table": True}
        if item == "furnace":
            if self.items.get("cobblestone", 0) < 8:
                raise ApiError("missing_ingredients", "need 8 cobble")
            self.items["cobblestone"] -= 8
            self.items["furnace"] = self.items.get("furnace", 0) + 1
            return {"crafted": item, "gained": 1, "used_table": True}
        raise ApiError("no_recipe", item)

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None) -> dict:
        self.calls.append(("use_item", {"item": item}))
        self._need(item)
        self.items[item] -= 1
        self.st["food"] = min(20, int(self.st.get("food", 20)) + 6)
        return {"used": item, "food": self.st["food"]}


class WoodPickupWorld(RichGridWorld):
    """Script one observed stack of cut logs and its pickup; no drop physics."""

    pickup_id = 12

    def __init__(self, *args, pickup_pos, **kwargs):
        super().__init__(*args, **kwargs)
        self.pickup_pos = pickup_pos
        self.pending_wood = {}

    def dig(self, pos, collect=True, *, stop_on=None):
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        name = result.get("dug", "")
        if not collect and name.endswith("_log"):
            self.pending_wood[name] = self.pending_wood.get(name, 0) + 1
        return result

    def get_entities(self, radius=32, types=None):
        if types == ["item"] and self.pending_wood:
            (name, count), = self.pending_wood.items()
            return {"entities": [{"id": self.pickup_id, "type": "item",
                                  "pos": list(self.pickup_pos), "item": f"{name}x{count}"}]}
        return super().get_entities(radius=radius, types=types)

    def move_to(self, *args, entity_id=None, pos=None, **kwargs):
        if entity_id == self.pickup_id and self.pending_wood:
            pos = self.pickup_pos
            for name, count in self.pending_wood.items():
                self.items[name] = self.items.get(name, 0) + count
            self.pending_wood.clear()
        return super().move_to(*args, entity_id=entity_id, pos=pos, **kwargs)


class MineStoneGridWorld(RichGridWorld):
    def __init__(self, blocks, *, rollback_cell=None, reject_plug=False, pick_uses=None, unscanned=()):
        self.pick_uses = pick_uses or {}
        picks = {pick: 1 for pick in pick_uses} if pick_uses else {"stone_pickaxe": 1}
        super().__init__(blocks=blocks, items={**picks, "dirt": 2})
        self.st["held"] = {"name": next(iter(picks))}
        self.rollback_cell = rollback_cell
        self.reject_plug = reject_plug
        self.unscanned = set(unscanned)

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        found = super().find_blocks(types, radius, limit, properties, mature)
        if types and self.unscanned:
            found["blocks"] = [row for row in found["blocks"] if tuple(row["pos"]) not in self.unscanned]
        return found

    def inventory(self, timeout=10):
        inv = super().inventory(timeout)
        held = self.st["held"].copy()
        for entry in [held, *inv["items"]]:
            if (pick := entry.get("name")) in self.pick_uses:
                entry["durability"] = [self.pick_uses[pick], 250]
        return {**inv, "held": held}

    def equip(self, item, slot="hand", *, stop_on=None):
        result = super().equip(item, slot, stop_on=stop_on)
        self.st["held"] = {"name": item}
        return result

    def place(self, item, pos=None, *, stop_on=None):
        self.st["held"] = {"name": item}
        if self.reject_plug:
            raise ApiError("place_failed", "block is still air")
        return super().place(item, pos, stop_on=stop_on)

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        cell = tuple(pos)
        tool = tool or self.st["held"].get("name", "hand")
        name = self.blocks.get(cell)
        warning = name in ("coal_ore", "terracotta") and tool == "dirt"
        warning |= name == "redstone_ore" and tool != "iron_pickaxe"
        warning |= name == "iron_ore" and tool not in ("stone_pickaxe", "copper_pickaxe", "iron_pickaxe")
        result = super().dig(pos, collect=collect and not warning, stop_on=stop_on)
        if name == "iron_ore" and collect and not warning:
            self.items[name] -= 1
            self.items["raw_iron"] = self.items.get("raw_iron", 0) + 1
            result["gained"] = {"raw_iron": 1}
        if tool in self.pick_uses:
            self.pick_uses[tool] -= 1
            if self.pick_uses[tool] == 0:
                del self.items[tool]
                self.st["held"] = {}
        if cell == self.rollback_cell:
            # 故障注入：服务端回滚方块，同时主手已被切走。
            self.blocks[cell] = name
            self.st["held"] = {"name": "dirt"}
            self.rollback_cell = None
        if warning:
            result["warning"] = f"Tool {tool} may not harvest drops from {name}"
        return {**result, "tool": tool}


class MineStoneStairToolTests(unittest.TestCase):
    def setUp(self):
        reset_world_memo()

    def test_surface_stone_prefers_either_durable_cheap_pick_to_held_iron(self):
        class AutoPickWorld(MineStoneGridWorld):
            def dig(self, pos, collect=True, *, tool=None, stop_on=None):
                return super().dig(pos, collect, tool=tool or "iron_pickaxe", stop_on=stop_on)

        for cheap, expected in (({"stone_pickaxe": 8}, "stone_pickaxe"),
                                ({"copper_pickaxe": 8}, "copper_pickaxe"),
                                ({"copper_pickaxe": 8, "stone_pickaxe": 8}, "stone_pickaxe")):
            with self.subTest(cheap=cheap):
                world = AutoPickWorld({(1, 65, 0): "stone"}, pick_uses={"iron_pickaxe": 16, **cheap})
                ex, state = world.session()

                steps = drive(make("mine_stone", {"count": 1}), ex, state)

                cut = next(s["result"] for s in steps if s["op"] == "dig")
                self.assertEqual((cut["dug"], cut["tool"]), ("stone", expected))
                self.assertEqual(state.count("cobblestone"), 1)
                self.assertEqual(world.pick_uses["iron_pickaxe"], 16)

    def test_surface_stone_uses_iron_only_when_the_stone_pick_breaks(self):
        world = MineStoneGridWorld(
            {(1, 65, 0): "stone", (2, 65, 0): "stone"},
            pick_uses={"iron_pickaxe": 16, "stone_pickaxe": 1},
        )
        ex, state = world.session()

        steps = drive(make("mine_stone", {"count": 2}), ex, state)

        self.assertEqual([s["result"]["tool"] for s in steps if s["op"] == "dig"], ["stone_pickaxe", "iron_pickaxe"])
        self.assertEqual(state.count("cobblestone"), 2)
        self.assertEqual(state.count("stone_pickaxe"), 0)
        self.assertEqual(world.pick_uses["iron_pickaxe"], 15)

    def test_stair_uses_stone_for_andesite_but_switches_to_iron_for_redstone(self):
        world = MineStoneGridWorld(
            {(0, 63, 0): "bedrock", (1, 65, 0): "andesite", (1, 64, 0): "andesite",
             (1, 63, 0): "redstone_ore", (1, 62, 0): "bedrock", (2, 62, 0): "stone"},
            pick_uses={"iron_pickaxe": 16, "stone_pickaxe": 8},
        )
        ex, state = world.session()

        steps = drive(make("mine_stone", {"count": 1}), ex, state)

        self.assertEqual(
            [(s["result"]["dug"], s["result"]["tool"]) for s in steps if s["op"] == "dig"],
            [("andesite", "stone_pickaxe"), ("andesite", "stone_pickaxe"),
             ("redstone_ore", "iron_pickaxe"), ("stone", "stone_pickaxe")],
        )
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertEqual(world.pick_uses["iron_pickaxe"], 15)
        self.assertEqual(state.pos, [1.5, 63.0, 0.5])

    def test_stair_skips_entire_column_when_no_legal_pick_and_mines_side(self):
        head, ore = (1, 65, 0), (1, 64, 0)
        for ore_name, pick in (("iron_ore", "wooden_pickaxe"), ("redstone_ore", "stone_pickaxe")):
            with self.subTest(ore=ore_name):
                world = MineStoneGridWorld({
                    head: "andesite", ore: ore_name, (1, 62, 0): "bedrock",
                    (-1, 62, 0): "bedrock", (-2, 61, 0): "stone",
                }, pick_uses={pick: 8}, unscanned=(ore,))
                ex, state = world.session()

                drive(make("mine_stone", {"count": 1}), ex, state)

                digs = {tuple(args["pos"]) for op, args in world.calls if op == "dig"}
                self.assertTrue(digs.isdisjoint((head, ore)))
                self.assertEqual(world.blocks[ore], ore_name)
                self.assertIn(ore, {entry.pos for entry in memo_for(state).query(ore_name)})
                self.assertEqual(state.count("cobblestone"), 1)
                self.assertEqual(state.pos, [-0.5, 63.0, 0.5])

    def test_stair_harvests_unscanned_iron_with_stone_pick(self):
        ore = (1, 64, 0)
        world = MineStoneGridWorld({
            (1, 65, 0): "andesite", ore: "iron_ore", (1, 62, 0): "bedrock",
            (2, 62, 0): "stone",
        }, pick_uses={"wooden_pickaxe": 8, "stone_pickaxe": 8}, unscanned=(ore,))
        ex, state = world.session()

        steps = drive(make("mine_stone", {"count": 1}), ex, state)

        cut = next(s["result"] for s in steps if s["op"] == "dig" and s["pos"] == list(ore))
        self.assertEqual(cut["tool"], "stone_pickaxe")
        self.assertEqual(state.count("raw_iron"), 1)
        self.assertEqual(state.count("cobblestone"), 1)
        self.assertNotIn(ore, world.blocks)
        self.assertNotIn(ore, {entry.pos for entry in memo_for(state).query("iron_ore")})

    def test_stair_switches_columns_when_stone_pick_breaks_on_preceding_cut(self):
        head, ore = (1, 65, 0), (1, 64, 0)
        world = MineStoneGridWorld({
            head: "andesite", ore: "iron_ore", (1, 62, 0): "bedrock",
            (-1, 62, 0): "bedrock", (-2, 61, 0): "stone",
        }, pick_uses={"stone_pickaxe": 1, "wooden_pickaxe": 8}, unscanned=(ore,))
        ex, state = world.session()

        steps = drive(make("mine_stone", {"count": 1}), ex, state)

        self.assertEqual(
            [(tuple(s["pos"]), s["result"]["tool"]) for s in steps if s["op"] == "dig"],
            [(head, "stone_pickaxe"), ((-2, 61, 0), "wooden_pickaxe")],
        )
        self.assertEqual(world.blocks[ore], "iron_ore")
        self.assertIn(ore, {entry.pos for entry in memo_for(state).query("iron_ore")})
        self.assertEqual(state.count("cobblestone"), 1)

    def test_stair_preserves_rolled_back_iron_after_last_legal_pick_breaks(self):
        ore = (1, 65, 0)
        world = MineStoneGridWorld({
            ore: "iron_ore", (1, 62, 0): "bedrock",
            (-1, 62, 0): "bedrock", (-2, 61, 0): "stone",
        }, pick_uses={"stone_pickaxe": 1, "wooden_pickaxe": 8}, rollback_cell=ore, unscanned=(ore,))
        ex, state = world.session()

        drive(make("mine_stone", {"count": 1}), ex, state)

        digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
        self.assertEqual(digs, [ore, (-2, 61, 0)])
        self.assertEqual(world.blocks[ore], "iron_ore")
        self.assertIn(ore, {entry.pos for entry in memo_for(state).query("iron_ore")})
        self.assertEqual(state.count("cobblestone"), 1)

    def test_stair_rechecks_ore_pick_after_dig_recovery_changes_stance(self):
        ore = (1, 65, 0)
        world = MineStoneGridWorld({
            ore: "iron_ore", (1, 62, 0): "bedrock", (0, 63, 0): "andesite",
            (0, 63, 1): "andesite", (-1, 62, 1): "bedrock", (-2, 61, 1): "stone",
        }, pick_uses={"stone_pickaxe": 8, "wooden_pickaxe": 8}, unscanned=(ore,))
        ex, state = world.session()
        dig, move_to = world.dig, world.move_to

        def dig_unconfirmed_once(pos, collect=True, *, stop_on=None):
            if tuple(pos) == ore and not any(op == "dig" for op, _ in world.calls):
                world.calls.append(("dig", {"pos": list(pos)}))
                raise ApiError("dig_unconfirmed", "block still exists")
            return dig(pos, collect=collect, stop_on=stop_on)

        def lose_pick_during_recovery(*args, **kwargs):
            if kwargs.get("rng") == 0.35:
                del world.items["stone_pickaxe"]
                world.st["held"] = {}
                state.invalidate_inventory()
            return move_to(*args, **kwargs)

        with patch.object(world, "dig", side_effect=dig_unconfirmed_once), \
                patch.object(world, "move_to", side_effect=lose_pick_during_recovery):
            steps = drive(make("mine_stone", {"count": 1}), ex, state)

        self.assertIn([0.5, 64.0, 1.5], [s["pos"] for s in steps if s["op"] == "move_to"])
        digs = [tuple(args["pos"]) for op, args in world.calls if op == "dig"]
        self.assertEqual(digs, [ore, (-2, 61, 1)])
        self.assertEqual(world.blocks[ore], "iron_ore")
        self.assertEqual(state.count("cobblestone"), 1)

    def test_shelter_mining_prefers_cheap_pick_only_above_the_exit_reserve(self):
        for uses, expected in ((8, "stone_pickaxe"), (2, "iron_pickaxe")):
            with self.subTest(uses=uses):
                blocks = {(x, y, z): "bedrock" for x in range(-1, 3) for y in range(63, 67) for z in range(-1, 2)}
                del blocks[0, 64, 0], blocks[0, 65, 0]
                blocks[1, 65, 0] = "stone"
                world = MineStoneGridWorld(blocks, pick_uses={"iron_pickaxe": 16, "stone_pickaxe": uses})
                world.st.update(dimension="overworld", is_day=False, time_of_day=18000)
                ex, state = world.session()
                state.set_sealed_shelter({
                    "pos": state.pos, "dim": "overworld", "kind": "dig3_fill1", "cap": (0, 66, 0),
                    "exit_cells": ((-1, 65, 0),), "exit_plan": {"seal_cells": ((0, 66, 0),)}, "exit_pick_uses": 2,
                })

                steps = drive(make("mine_stone", {"count": 1}), ex, state)

                cut = next(s["result"] for s in steps if s["op"] == "dig")
                self.assertEqual((cut["dug"], cut["tool"]), ("stone", expected))
                self.assertEqual(state.count("cobblestone"), 1)
                self.assertTrue(state.is_in_sealed_shelter())

    def test_mine_stone_restores_pick_after_dirt_plug_before_cutting_ore_or_terracotta(self):
        for block in ("coal_ore", "terracotta"):
            with self.subTest(block=block):
                world = MineStoneGridWorld({
                    (1, 62, 0): "bedrock", (1, 65, 0): "dirt", (2, 65, 0): "cave_air",
                    (0, 63, 0): "bedrock",
                    # 两个方向都接触洞穴；回填 +X 后转向 -X，陶土或煤矿起初被黏土挡住。
                    (-1, 62, 0): "bedrock", (-1, 63, 0): block,
                    (-1, 64, 0): "clay", (-1, 65, 1): "cave_air",
                    (-2, 62, 0): "stone",
                })
                ex, state = world.session()

                steps = drive(make("mine_stone", {"count": 1}), ex, state)

                plug = next(i for i, s in enumerate(steps) if s.get("reason") == "plug_cave_breach")
                self.assertEqual(steps[plug]["item"], "dirt")
                self.assertEqual((steps[plug + 1]["op"], steps[plug + 1]["item"]), ("equip", "stone_pickaxe"))
                cut = next(s for s in steps[plug + 2:] if s["op"] == "dig" and s["pos"] == [-1, 63, 0])
                self.assertEqual((cut["result"]["dug"], cut["result"]["tool"]), (block, "stone_pickaxe"))
                self.assertEqual(state.count("cobblestone"), 1)

    def test_mine_stone_prepares_pick_for_rock_even_if_plug_placement_failed(self):
        world = MineStoneGridWorld({
            (1, 62, 0): "bedrock", (1, 64, 0): "terracotta", (1, 65, 0): "dirt",
            (2, 65, 0): "cave_air", (2, 62, 0): "stone",
        }, reject_plug=True)
        ex, state = world.session()

        steps = drive(make("mine_stone", {"count": 1}), ex, state)

        cut = next(i for i, s in enumerate(steps) if s["op"] == "dig" and s["pos"] == [1, 64, 0])
        self.assertEqual((steps[cut - 1]["op"], steps[cut - 1]["item"]), ("equip", "stone_pickaxe"))
        self.assertEqual(steps[cut]["result"]["tool"], "stone_pickaxe")

    def test_mine_stone_prepares_pick_again_before_ghost_block_redig(self):
        cell = (1, 65, 0)
        world = MineStoneGridWorld({
            (1, 62, 0): "bedrock", cell: "terracotta", (2, 61, 0): "stone",
        }, rollback_cell=cell)
        ex, state = world.session()

        steps = drive(make("mine_stone", {"count": 1}), ex, state)

        digs = [i for i, s in enumerate(steps) if s["op"] == "dig" and s["pos"] == list(cell)]
        self.assertEqual(len(digs), 2)
        self.assertEqual([steps[i]["result"]["tool"] for i in digs], ["stone_pickaxe", "stone_pickaxe"])
        self.assertEqual([(s["op"], s["item"]) for s in steps[digs[0] + 1:digs[1]]], [("equip", "stone_pickaxe")])


class StarterSkillsContractTests(unittest.TestCase):
    def setUp(self):
        skill_base._COOLDOWN.clear()
        reset_world_memo()

    def test_all_starter_skills_pass_contract_and_one_action_per_step(self):
        expected = {
            "eat_food": "live",
            "scout_island": "live",
            "gather_wood": "live",
            "craft_gear": "live",
            "mine_stone": "live",
        }
        self.assertTrue(set(expected).issubset(set(REGISTRY)))
        for name, level in expected.items():
            self.assertEqual(contract_errors(REGISTRY[name]), [], name)
            self.assertEqual(REGISTRY[name].verified, level, name)

        blocks = {
            (0, 63, 0): "grass_block",
            (1, 63, 0): "grass_block",
            (2, 64, 0): "oak_log", (2, 65, 0): "oak_log", (2, 66, 0): "oak_log",
            (3, 64, 0): "stone", (3, 65, 0): "stone", (4, 64, 0): "stone",
            (10, 63, 0): "grass_block",
        }
        world = WoodPickupWorld(blocks=blocks, items={"bread": 1}, pickup_pos=[1.5, 64, 0.5])
        world.st["food"] = 12
        ex, state = world.session()

        drive(make("eat_food"), ex, state)
        self.assertEqual(world.st["food"], 18)

        drive(make("gather_wood", {"count": 3}), ex, state)
        state.refresh_inventory(world)
        self.assertEqual(state.count("oak_log"), 3)

        drive(make("craft_gear", {"item": "wooden_pickaxe"}), ex, state)
        state.refresh_inventory(world)
        self.assertEqual(state.count("wooden_pickaxe"), 1)

        drive(make("mine_stone", {"count": 3}), ex, state)
        state.refresh_inventory(world)
        self.assertEqual(state.count("cobblestone"), 3)

        drive(make("craft_gear", {"item": "stone_pickaxe"}), ex, state)
        state.refresh_inventory(world)
        self.assertEqual(state.count("stone_pickaxe"), 1)

        drive(make("scout_island", {"radius": 20}), ex, state)

    def test_protected_region_marks_blacklist_and_scout_moves_away(self):
        self.addCleanup(reset_world_memo)
        blocks = {(2, 64, 0): "oak_log", (14, 63, 0): "grass_block"}
        world = RichGridWorld(blocks=blocks)
        world.protected_blocks.add((2, 64, 0))
        ex, state = world.session()

        with self.assertRaisesRegex(Replan, "保护区"):
            drive(make("gather_wood", {"count": 1}), ex, state)

        # scout_island 会避开刚标记的保护区点位，走向远端安全陆地
        steps = drive(make("scout_island", {"radius": 24}), ex, state)
        self.assertEqual(steps[0]["pos"], [14.5, 64, 0.5])


class MainLoopDeathAndProgressionTests(unittest.TestCase):
    def setUp(self):
        skill_base._COOLDOWN.clear()
        reset_world_memo()

    def _make_island_blocks(self) -> dict:
        blocks = {(x, 63, z): "grass_block" for x in range(-1, 16) for z in (0, 1, 2)}
        for i in range(14):  # 两轮起步批次：首次采集及清包重生后再采集
            blocks[(2 + i, 64, 0)] = "oak_log"
        for i in range(12):
            blocks[(2 + i, 64, 2)] = "stone"
        blocks[(12, 63, 5)] = "grass_block"
        return blocks

    def test_campaign_recovers_from_death_keep_inventory_true_and_no_respawn_posture_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            world = RichGridWorld(blocks=self._make_island_blocks(), keep_inventory=True)
            state = State()
            ex = CountingExecutor(world, state)
            obs = SoakObserver(tmp, world_snapshot_id="void-snap-01", source="local-target")
            planner = CampaignPlanner(mode="campaign", min_verified="offline")
            cfg = LoopConfig(
                max_steps=25, idle_sleep_s=0.0, respawn_poll_s=0.001, enable_monitor=False
            )
            loop = MainLoop(world, state, ex, planner, config=cfg, observer=obs, log=lambda *_: None)

            # 在拿到木镐开始挖第一块石头时注入一次死亡
            orig_dig = world.dig

            def inject_once(pos, collect=True, *, stop_on=None):
                if (
                    world.items.get("wooden_pickaxe", 0) >= 1
                    and world.blocks.get(tuple(pos)) == "stone"
                    and not getattr(inject_once, "fired", False)
                ):
                    inject_once.fired = True
                    world.die_on_next_dig = True
                    # 模拟死前处于潜行态：按规范 §4.11 死亡自动复位，不应误判姿态泄漏也不应调 /posture
                    world.st["sneaking"] = True
                return orig_dig(pos, collect=collect, stop_on=stop_on)

            world.dig = inject_once
            res = loop.run()

            self.assertEqual(res.deaths_recovered, 1)
            # 重生恢复不发多余的 POST /posture
            posture_calls = [c for c in world.calls if c[0] == "posture"]
            self.assertEqual(posture_calls, [])
            # keepInventory=True：保留木镐，重生后即使 mine_stone 刚进冷却也不会退回重造木镐，而是继续推进
            self.assertTrue(obs.keep_inventory_inferred)
            self.assertEqual(state.count("wooden_pickaxe"), 1)
            # 死前潜行不应误报 POSTURE_LEAK
            bugs = [inc for inc in obs._incidents.values() if inc["code"] == "POSTURE_LEAK"]
            self.assertEqual(bugs, [])
            # 进度曲线与 summary.md 已落盘
            self.assertTrue((Path(tmp) / "summary.md").exists())
            self.assertTrue((Path(tmp) / "progress_curve.jsonl").exists())

    def test_campaign_recovers_from_death_keep_inventory_false_restarts_from_wood(self):
        with tempfile.TemporaryDirectory() as tmp:
            world = RichGridWorld(blocks=self._make_island_blocks(), keep_inventory=False)
            state = State()
            ex = CountingExecutor(world, state)
            obs = SoakObserver(tmp, world_snapshot_id="void-snap-drop", source="local-target")
            planner = CampaignPlanner(mode="campaign", min_verified="offline")
            cfg = LoopConfig(
                max_steps=50, idle_sleep_s=0.0, respawn_poll_s=0.001, enable_monitor=False
            )
            loop = MainLoop(world, state, ex, planner, config=cfg, observer=obs, log=lambda *_: None)

            orig_dig = world.dig

            def wipe_once(pos, collect=True, *, stop_on=None):
                if (
                    world.items.get("wooden_pickaxe", 0) >= 1
                    and world.blocks.get(tuple(pos)) == "stone"
                    and not getattr(wipe_once, "fired", False)
                ):
                    wipe_once.fired = True
                    world.die_on_next_dig = True
                return orig_dig(pos, collect=collect, stop_on=stop_on)

            world.dig = wipe_once
            res = loop.run()

            self.assertEqual(res.deaths_recovered, 1)
            self.assertFalse(obs.keep_inventory_inferred)
            # keepInventory=False 装备清空后，规划层从真实空包重新推导回砍树 -> 重新造出木镐！
            self.assertGreaterEqual(state.count("wooden_pickaxe"), 1)


class AuditorNoiseAndTapeReplayTests(unittest.TestCase):
    def setUp(self):
        skill_base._COOLDOWN.clear()
        reset_world_memo()

    def test_auditor_distinguishes_bug_strategy_and_variance_and_compares_baseline(self):
        with tempfile.TemporaryDirectory() as base_dir, tempfile.TemporaryDirectory() as run_dir:
            # 写一份上一版 baseline 进度曲线
            (Path(base_dir) / "progress_curve.jsonl").write_text(
                json.dumps({"elapsed_s": 30.0, "server_score_v2": 5, "inferred_score_v2": 5}) + "\n",
                encoding="utf-8",
            )
            obs = SoakObserver(
                run_dir,
                world_snapshot_id="snap-42",
                replan_oscillation_threshold=3,
                baseline_dir=base_dir,
            )
            world = RichGridWorld(items={"cobblestone": 4, "stone_pickaxe": 1})
            _, state = world.session()
            obs.on_run_start(state)

            # 1) 单次正常 Replan（如 path_not_found）只计入波动，不生成异常文件
            gw = make("gather_wood", {"count": 2})
            obs.on_skill_start(gw, "rule", "test", state)
            obs.on_skill_end(gw, "replan", state, error_code="path_not_found", error_msg="no path")
            self.assertEqual(len(list((Path(run_dir) / "incidents").glob("*.json"))), 0)
            self.assertEqual(obs.env_variance_counts["gather_wood:path_not_found"], 1)

            # 2) 同一目标连续失败达 3 次 -> 升级为 strategy 震荡单，第 4 次按指纹去重合并
            for _ in range(3):
                obs.on_skill_start(gw, "rule", "test", state)
                obs.on_skill_end(gw, "replan", state, error_code="path_not_found", error_msg="no path")
            inc_files = list((Path(run_dir) / "incidents").glob("*.json"))
            self.assertEqual(len(inc_files), 1)
            inc_data = json.loads(inc_files[0].read_text(encoding="utf-8"))
            self.assertEqual((inc_data["code"], inc_data["category"], inc_data["count"]),
                             ("REPLAN_OSCILLATION", "strategy", 2))

            # 3) 非死亡场景下技能结束残留 sneaking=True -> 抓出 POSTURE_LEAK (bug)
            sc = make("scout_island")
            obs.on_skill_start(sc, "rule", "test", state)
            state.st["sneaking"] = True
            obs.on_skill_end(sc, "replan", state, error_code="timeout", died_or_disconnected=False)
            summary = obs.write_summary()
            self.assertIn("POSTURE_LEAK", summary)
            self.assertIn("基线对比", summary)
            self.assertIn("snap-42", summary)

    def test_http_tape_records_without_secrets_and_replays_deterministically_offline(self):
        @register
        class BuggyPhantomWood(Skill):
            name = "buggy_phantom_wood"
            description = "测试用假成功技能（用于验证录制与离线回放）"
            params = {}
            goal = "test:phantom"

            def run(self, ex, state):
                state.refresh_status(ex.client, max_age_s=0)
                ex.client.find_blocks(types=["oak_log"], radius=16, limit=4)
                yield rec("move_to", ex.move_to(pos=[2, 64, 0], rng=2), pos=[2, 64, 0])
                # 正常结束但实际上根本没挖树 -> 触发 verify_done 失败

            def verify_done(self, state, before_counts) -> str:
                return "" if state.count("oak_log") > before_counts.get("oak_log", 0) else "未挖到原木却提前返回"

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tape_path = Path(tmp) / "http_tape.jsonl"
                recorder = TapeRecorder(tape_path=str(tape_path))
                cfg = Config(base="http://mock.local/api/v1", username="u1", password="TOP_SECRET_PASSWORD", token_file="")
                client = TapeClient(cfg, recorder, log=lambda *_: None)
                client.token = "SECRET_BEARER_TOKEN_123"

                # 模拟底层 _send：穿插一条来自 SafetyMonitor 后台线程的 status 轮询，验证回放线程隔离
                responses = [
                    {"ready": True, "alive": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5]},
                    {"total": 1, "blocks": [{"name": "oak_log", "pos": [2, 64, 0], "dist": 1.5}]},
                    {"pos": [1.5, 64.0, 0.0]},
                ]
                idx = {"i": 0}

                def fake_send(method, path, body=None, timeout=30, auth=True, token=None):
                    if threading.current_thread().name == "mcagent-safety-monitor":
                        return {"ok": True, "ms": 2, "result": {"ready": True, "alive": True, "pos": [0.5, 64.0, 0.5]}}
                    r = responses[idx["i"]]
                    idx["i"] += 1
                    return {"ok": True, "ms": 3, "result": r}

                client._send = fake_send
                state = State()
                state.set_status({"ready": True, "alive": True, "health": 20, "food": 20, "pos": [0.5, 64.0, 0.5]})
                state.set_inventory({"items": []})
                ex = Executor(client, state, log=lambda *_: None)
                obs = SoakObserver(tmp, tape=recorder, world_snapshot_id="snap-replay")

                skill = make("buggy_phantom_wood")
                before_counts = obs.on_skill_start(skill, "focus", "repro", state)

                # 插入后台安全线程并发调用，验证不会弄乱主线程技能回放序列
                t = threading.Thread(target=lambda: client.status(), name="mcagent-safety-monitor")
                t.start()
                t.join()

                while not skill.step(ex, state):
                    obs.on_step(skill, skill.last, state)
                post_err = skill.verify_done(state, before_counts)
                self.assertIn("未挖到原木", post_err)
                obs.on_skill_end(skill, "postcondition_failed", state,
                                 error_code="postcondition_failed", error_msg=post_err)

                raw_tape = tape_path.read_text(encoding="utf-8")
                self.assertNotIn("TOP_SECRET_PASSWORD", raw_tape)
                self.assertNotIn("SECRET_BEARER_TOKEN_123", raw_tape)

                inc_files = list((Path(tmp) / "incidents").glob("*.json"))
                self.assertEqual(len(inc_files), 1)

                # 完全离线重放该异常包：应精确复现 postcondition_failed 与未挖到原木结论
                replayed = replay_incident(inc_files[0])
                self.assertEqual(replayed["outcome"], "postcondition_failed")
                self.assertIn("未挖到原木", replayed["postcondition_error"])
                self.assertTrue(replayed["matched_original_outcome"])
                self.assertEqual(replayed["steps_executed"], 1)
                self.assertEqual(replayed["tape_consumed"], replayed["tape_total"])
        finally:
            REGISTRY.pop("buggy_phantom_wood", None)

    def test_llm_mode_records_latency_and_falls_back_to_rules_on_bad_output(self):
        world = RichGridWorld(blocks={(2, 64, 0): "oak_log"})
        _, state = world.session()
        seen_telemetry: list[dict] = []

        bad_reply = (200, json.dumps({"choices": [{"message": {"content": "乱七八糟不是JSON"}, "finish_reason": "stop"}]}))
        llm = LLMClient(key="dummy", poster=lambda *a: bad_reply)
        planner = CampaignPlanner(
            mode="campaign",
            use_llm=True,
            llm=llm,
            min_verified="offline",
            on_llm_telemetry=seen_telemetry.append,
        )
        decision = planner.select(state, [])
        self.assertEqual(decision.source, "llm_fallback_rule")
        self.assertEqual(decision.skill.name, "gather_wood")
        self.assertEqual(len(seen_telemetry), 1)
        self.assertFalse(seen_telemetry[0]["ok"])

    def test_live_inc001_regressions_dense_scout_canopy_wood_and_table_memo(self):
        """密集草地与悬空原木回归；2 原木只够带台合成，不可先花掉木板。"""
        blocks = {}
        # 近处 5 格内铺满 >50 块草方块（旧版 limit=40 会被近处草块截断导致找不到远端落脚点）
        for dx in range(-4, 5):
            for dz in range(-4, 5):
                blocks[(dx, 63, dz)] = "grass_block"
        blocks[(12, 63, 0)] = "grass_block"
        # 头顶 y=69 悬空树冠原木（dy=5 > 4）+ 远端可达第 2 棵树
        blocks[(1, 69, 0)] = "birch_log"
        blocks[(6, 64, 0)] = "birch_log"
        blocks[(6, 65, 0)] = "birch_log"

        world = WoodPickupWorld(blocks=blocks, pickup_pos=[5.5, 64, 0.5])
        ex, state = world.session()

        # 1) scout_island 在密集地形下仍能找到 >=5 格外的远端陆地
        steps = drive(make("scout_island", {"radius": 24}), ex, state)
        self.assertEqual(steps[0]["pos"], [12.5, 64, 0.5])

        # 重置回原点验证悬空树冠跳过与不足以同时造台和合镐时的调度。
        world.st["pos"] = [0.5, 64.0, 0.5]
        world.blocks[(5, 63, 0)] = "grass_block"
        state.set_status(world.status())
        move_to = world.move_to

        def approach_tree(*args, **kwargs):
            if kwargs.get("pos") == [6, 64, 0]:
                kwargs["pos"] = [5.5, 64.0, 0.5]  # Reach the trunk without standing inside it.
            return move_to(*args, **kwargs)

        with patch.object(world, "move_to", side_effect=approach_tree) as move:
            drive(make("gather_wood", {"count": 3}), ex, state)
        self.assertEqual([(call.kwargs.get("pos"), call.kwargs.get("entity_id")) for call in move.call_args_list],
                         [([6, 64, 0], None), (None, world.pickup_id)])
        state.refresh_inventory(world)
        # 悬空 (1,69,0) 被跳过，成功砍下 2 块可达白桦原木并正常完成（不抛 Replan）
        self.assertEqual(state.count("birch_log"), 2)

        # 2) 仅有 2 原木且无台：补木冷却不能成为派发缺料合成的理由。
        make("gather_wood").mark_failed()
        planner = CampaignPlanner(mode="campaign", min_verified="offline")
        dec = planner.select(state, [])
        self.assertIsNone(dec.skill)
        self.assertTrue(dec.cooldown_blocked)

        table = (5, 64, 1)
        world.blocks[table] = "crafting_table"
        memo_for(state).record_station("crafting_table", table)
        dec = planner.select(state, [])
        self.assertEqual(dec.skill.goal, "craft:wooden_pickaxe")
        drive(dec.skill, ex, state)
        self.assertEqual(state.count("wooden_pickaxe"), 1)

    def test_physical_isolation_between_mcagent_and_tools(self):
        mcagent_root = Path(__file__).resolve().parent.parent / "mcagent"
        forbidden = {"tools", "rcon", "rcon_ctl"}
        for py in mcagent_root.rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        parts = set(alias.name.lower().split("."))
                        self.assertFalse(parts & forbidden, f"{py}: {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    parts = set(node.module.lower().split("."))
                    self.assertFalse(parts & forbidden, f"{py}: {node.module}")


class PassiveLandmarkAndEnvironmentTests(unittest.TestCase):
    def test_tactical_and_sync_llm_retry_shelter_on_first_selection_after_moving(self):
        llm = LLMClient(key="dummy", poster=lambda *a: self.fail("夜间避险不应调用模型"))
        with patch.dict(skill_base._COOLDOWN, {}, clear=True):
            for entry in ("objective", "sync_llm"):
                with self.subTest(entry=entry):
                    world = RichGridWorld(items={"stone_sword": 1})
                    world.st.update(dimension="overworld", is_day=False, time_of_day=15000)
                    _, state = world.session()
                    planner = CampaignPlanner(strategy="rule", use_llm=True, llm=llm, min_verified="live")
                    planner.rules._night_wood_attempted = True  # 开局夜间短程补木（gather_wood 已是 live）已用过，下面只测避险

                    def select():
                        if entry == "objective":
                            return planner.rules.choose_for_objective(state)
                        return planner.select(state, [])

                    planner.record_environment_block(make("night_shelter"), EnvBlocked(
                        "当前站位没有安全避难所",
                        missing_predicate="safe_night_shelter_site",
                        searched_volume="脚下四格",
                        wake_on="cell_or_inventory_changed",
                    ), state)

                    self.assertEqual(select().skill.name, "scout_island")
                    state.set_status({**state.st, "pos": [1.5, 64, 0.5]})
                    self.assertEqual(select().skill.name, "scout_island")
                    state.set_status({**state.st, "pos": [8.5, 64, 0.5]})
                    self.assertEqual(select().skill.name, "night_shelter")

    def test_block_scan_summary_unlocks_honey_without_extra_reads(self):
        world = RichGridWorld(blocks={
            (2, 64, 0): "beehive",
            (4, 64, 0): "crying_obsidian",
            (6, 64, 0): "rail",
            (4, 50, 1): "lava",
        }, items={"oak_log": 3, "glass_bottle": 1, "campfire": 1})
        ex, state = world.session()
        goals = (GOAL_MAP["prep_wood"], GOAL_MAP["safely_harvest_honey"])
        self.assertEqual(rank_actionable_goals(state, goals), [])

        with patch.object(world, "status", wraps=world.status) as status, \
                patch.object(world, "get_block", wraps=world.get_block) as get_block:
            scan_blocks(ex, state, radius=24)
            status.assert_called_once()
            get_block.assert_not_called()
        self.assertEqual([name for name, _ in world.calls], ["find_blocks"])
        self.assertEqual([step.step_goal.id for step in rank_actionable_goals(state, goals)],
                         ["safely_harvest_honey"])
        memo = memo_for(state)
        for tag, pos in (("bee_nest", (2, 64, 0)), ("ruined_portal", (4, 64, 0)),
                         ("mineshaft", (6, 64, 0)), ("surface_lava", (4, 50, 1))):
            self.assertEqual(memo.landmarks(tag), [pos])

    def test_verified_block_scan_uses_current_hits_and_dimension(self):
        world = RichGridWorld(blocks={
            (1, 64, 0): "cobweb", (2, 64, 0): "crying_obsidian",
            (3, 64, 0): "gold_block", (4, 49, 0): "lava", (5, 64, 0): "obsidian",
        })
        world.st["dimension"] = "minecraft:the_nether"
        ex, state = world.session()
        original = world.get_block
        with patch.object(world, "get_block", side_effect=lambda pos: (
            {"name": "air"} if tuple(pos) == (3, 64, 0) else original(pos)
        )):
            scan_blocks(ex, state, ["cobweb", "crying_obsidian", "gold_block", "lava", "obsidian"], radius=24)
        memo = memo_for(state)
        self.assertEqual(memo.landmarks("mineshaft", dimension="the_nether"), [(1, 64, 0)])
        self.assertEqual(memo.landmarks("ruined_portal", dimension="the_nether"), [(2, 64, 0)])
        self.assertFalse(memo.has_landmark("surface_lava", dimension="the_nether"))
        self.assertFalse(memo.has_landmark("ruined_portal", dimension="overworld"))

    def test_entity_scan_unlocks_armadillo_but_bee_sighting_is_not_a_nest(self):
        world = RichGridWorld(items={"brush": 1, "oak_log": 3, "glass_bottle": 1, "campfire": 1})
        ex, state = world.session()
        entities = [
            {"id": 1, "name": "minecraft:bee", "type": "animal", "pos": [-2.5, 65.4, 0.5]},
            {"id": 2, "name": "armadillo", "type": "animal", "pos": [4.5, 64.0, 0.5]},
        ]
        goals = tuple(GOAL_MAP[g] for g in ("prep_wood", "safely_harvest_honey", "brush_armadillo"))
        self.assertEqual(rank_actionable_goals(state, goals), [])
        with patch.object(world, "get_entities", return_value={"entities": entities}) as query:
            scan_entities(ex, state, types="animal")
            query.assert_called_once_with(radius=32, types=["animal"])
        memo = memo_for(state)
        self.assertEqual(memo.landmarks("bee_sighting"), [(-3, 65, 0)])
        self.assertEqual(memo.landmarks("savanna"), [(4, 64, 0)])
        self.assertEqual([step.step_goal.id for step in rank_actionable_goals(state, goals)], ["brush_armadillo"])

    def test_biome_observed_during_empty_scan_needs_confirmed_visit_to_unlock_armadillo_goal(self):
        for biome in ("badlands", "wooded_badlands", "eroded_badlands",
                      "savanna", "savanna_plateau", "windswept_savanna"):
            with self.subTest(biome=biome):
                world = RichGridWorld(items={"brush": 1})
                world.st["biome"] = f"minecraft:{biome}"
                ex, state = world.session()
                goals = (GOAL_MAP["brush_armadillo"],)
                self.assertEqual(rank_actionable_goals(state, goals), [])
                scan_blocks(ex, state)
                memo = memo_for(state)
                self.assertEqual(memo.landmarks(biome), [(0, 64, 0)])
                self.assertEqual(rank_actionable_goals(state, goals), [])

                # The scan supplies a route hint only; two fresh observations confirm a visit.
                memo.record_biome(biome, pos=[0, 64, 0], observed_at=1)
                memo.record_biome(biome, pos=[16, 64, 0], observed_at=2)
                self.assertEqual([step.step_goal.id for step in rank_actionable_goals(state, goals)],
                                 ["brush_armadillo"])

    def test_cached_status_does_not_confirm_a_second_biome_chunk(self):
        world = RichGridWorld()
        world.st["biome"] = "badlands"
        world.smoothed_rtt_s = 0.3
        with patch("mcagent.runtime.time.monotonic", return_value=100.0) as clock:
            ex, state = world.session()
            memo = memo_for(state)
            with patch.object(memo, "_clock", new=clock), patch.object(world, "status", wraps=world.status) as status:
                scan_blocks(ex, state)
                state.patch_action({"pos": [16.5, 64, 0.5]}, action="move_to")
                clock.return_value = 100.5
                scan_blocks(ex, state)
                status.assert_not_called()
        self.assertTrue(memo.has_landmark("badlands"))
        self.assertFalse(memo.has_biome_evidence("badlands"))


if __name__ == "__main__":
    unittest.main()
