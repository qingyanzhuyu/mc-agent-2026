"""Sprint 1 营地存储、补给、受控捡尸与 WorldResourceMemo 离线单测（verified: offline）。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.engine import LoopConfig, MainLoop
from mcagent.loop.policy import CampaignPlanner, RulePlanner
from mcagent.planner.llm import LLMClient
from mcagent.planner.objective import Objective
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills import REGISTRY, contract_errors, load_all, make
from mcagent.skills.base import FORBIDDEN_PARAMS, PARAM_TYPES, _COOLDOWN, failure
from mcagent.skills.camp_access import observe_camp_deposit_access, observe_camp_withdraw_access
from mcagent.skills.camp_base import (
    ManageCampChest,
    compute_deposit_plan,
    compute_withdraw_plan,
    has_surplus_for_deposit,
    is_near_camp,
    needs_camp_withdraw,
)
from mcagent.skills.items import bare
from mcagent.skills.observations import observe_block
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import reset_all_voxel_caches
from mcagent.skills.windows import put_window_item
from mcagent.skills.world_memo import (
    WorldResourceMemo,
    format_memo_summary,
    memo_for,
    reset_all_world_memos,
)

_COORD_TRIPLET_RE = re.compile(r"-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?")
_BRACKETED_COORD_RE = re.compile(r"[\[(]\s*-?\d+[^\]\)\n]*-?\d+[^\]\)\n]*-?\d+\s*[\])]")


def _make_state(
    *,
    pos=(0.5, 64.0, 0.5),
    dimension="overworld",
    items: dict[str, int] | None = None,
    ready: bool = True,
    alive: bool = True,
) -> State:
    state = State()
    state.set_status(
        {
            "ready": ready,
            "alive": alive,
            "health": 20,
            "food": 20,
            "pos": [float(v) for v in pos],
            "dimension": dimension,
            "on_ground": True,
            "sneaking": False,
        }
    )
    state.set_inventory(
        {
            "items": [
                {"name": name, "count": count, "slot": idx}
                for idx, (name, count) in enumerate((items or {}).items())
                if count > 0
            ]
        }
    )
    return state


class CampGridWorld(GridWorld):
    """支持营地建箱、容器存取、合成与掉落物自动拾取的离线网格世界替身。"""

    _STACK_LIMITS = {"ender_pearl": 16, "iron_pickaxe": 1, "stone_pickaxe": 1, "iron_chestplate": 1}

    def __init__(
        self,
        *,
        pos=(0.5, 64.0, 0.5),
        dimension="overworld",
        blocks: dict[tuple[int, int, int], str] | None = None,
        items: dict[str, int] | None = None,
        containers: dict[tuple[int, int, int], dict[str, int]] | None = None,
        drops: list[dict] | None = None,
        double_chests: tuple[tuple[int, int, int], ...] = (),
    ):
        super().__init__(pos=pos, blocks=blocks, items=items)
        self.st["dimension"] = dimension
        self.containers: dict[tuple[int, int, int], dict[str, int]] = {
            tuple(k): dict(v) for k, v in (containers or {}).items()
        }
        self.drops: list[dict] = [dict(d) for d in (drops or [])]
        self.double_chests = double_chests

    def get_block(self, pos) -> dict:
        block = super().get_block(pos)
        if block["name"] == "chest":
            block["properties"] = {"type": "left" if tuple(pos) in self.double_chests else "single"}
        return block

    def _container_stacks(self, cell):
        for item, qty in sorted(self.containers[cell].items()):
            limit = self._STACK_LIMITS.get(item, 64)
            for start in range(0, qty, limit):
                yield item, min(qty - start, limit)

    def _pickup_nearby_drops(self, max_dist: float = 2.5) -> None:
        cur = self.st["pos"]
        remaining: list[dict] = []
        for drop in self.drops:
            dpos = drop.get("pos")
            if dpos is not None and math.dist(cur, dpos) <= max_dist:
                item_raw = str(drop.get("item", ""))
                name, sep, qty_str = item_raw.rpartition("x")
                if sep and qty_str.isascii() and qty_str.isdigit() and int(qty_str) > 0:
                    item_name = bare(name)
                    qty = int(qty_str)
                else:
                    item_name = bare(item_raw)
                    qty = int(drop.get("count", 1) or 1)
                if item_name and qty > 0:
                    self.items[item_name] = self.items.get(item_name, 0) + qty
            else:
                remaining.append(drop)
        self.drops = remaining

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None) -> dict:
        self.calls.append(("find_blocks", {"types": types, "radius": radius, "limit": limit}))
        cx, cy, cz = self.st["pos"]
        allowed = {bare(t) for t in types} if types else None
        hits: list[dict] = []
        for (bx, by, bz), name in sorted(self.blocks.items()):
            bname = bare(name)
            if bname == "air":
                continue
            if allowed is not None and bname not in allowed:
                continue
            dist = math.dist((cx, cy, cz), (bx + 0.5, by + 0.5, bz + 0.5))
            if dist <= radius:
                hits.append({"name": bname, "pos": [bx, by, bz], "dist": round(dist, 2)})
        hits.sort(key=lambda b: b["dist"])
        return {"total": len(hits), "blocks": hits[:limit]}

    def get_entities(self, radius=32, types=None) -> dict:
        self.calls.append(("get_entities", {"radius": radius, "types": types}))
        cur = self.st["pos"]
        wanted = {bare(t) for t in ([types] if isinstance(types, str) else types or ())}
        out: list[dict] = []
        for ent in self.drops:
            dpos = ent.get("pos")
            if dpos is None or math.dist(cur, dpos) > radius:
                continue
            ename = bare(ent.get("name"))
            etype = bare(ent.get("type"))
            if wanted and ename not in wanted and etype not in wanted:
                continue
            out.append(dict(ent))
        return {"entities": out}

    def place(self, item, pos=None, *, stop_on=None) -> dict:
        res = super().place(item, pos=pos, stop_on=stop_on)
        if bare(item) in ("chest", "trapped_chest", "barrel") and pos is not None:
            self.containers.setdefault(tuple(int(v) for v in pos), {})
        return res

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None) -> dict:
        if entity_id is not None:
            entity = next((drop for drop in self.drops if drop.get("id") == entity_id), None)
            if entity is None:
                raise ApiError("no_such_entity", f"掉落物 {entity_id} 已消失")
            pos = entity["pos"]
        res = super().move_to(x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)
        self._pickup_nearby_drops()
        return res

    def _consume_any(self, candidates: tuple[str, ...], needed: int) -> None:
        total = sum(self.items.get(c, 0) for c in candidates)
        if total < needed:
            raise ApiError("missing_item", f"缺少合成材料: {candidates} x{needed}")
        rem = needed
        for c in candidates:
            have = self.items.get(c, 0)
            if have <= 0:
                continue
            used = min(have, rem)
            self.items[c] = have - used
            if self.items[c] <= 0:
                self.items.pop(c, None)
            rem -= used
            if rem == 0:
                break

    def _has_nearby_table(self) -> bool:
        cx, cy, cz = self.st["pos"]
        eye = (cx, cy + 1.62, cz)
        return any(
            bare(name) == "crafting_table" and math.dist(eye, (bx + 0.5, by + 0.5, bz + 0.5)) <= 3.5
            for (bx, by, bz), name in self.blocks.items()
        )

    def craft(self, item, count=1, *, stop_on=None) -> dict:
        self.calls.append(("craft", {"item": item, "count": count}))
        target = bare(item)
        planks = ("oak_planks", "spruce_planks", "birch_planks", "jungle_planks", "acacia_planks", "dark_oak_planks")
        for _ in range(count):
            if target.endswith("_planks"):
                log_name = target.removesuffix("_planks") + "_log"
                self._consume_any((log_name,), 1)
                self.items[target] = self.items.get(target, 0) + 4
            elif target == "crafting_table":
                self._consume_any(planks, 4)
                self.items["crafting_table"] = self.items.get("crafting_table", 0) + 1
            elif target == "chest":
                if not self._has_nearby_table():
                    raise ApiError("no_window", "合成 chest 需要附近有工作台")
                self._consume_any(planks, 8)
                self.items["chest"] = self.items.get("chest", 0) + 1
            else:
                raise ApiError("unsupported_recipe", f"未知离线合成配方: {target}")
        return {"crafted": target, "count": count}

    def _container_cell(self, target: dict) -> tuple[int, int, int]:
        pos = target.get("pos") if isinstance(target, dict) else None
        if not pos or len(pos) != 3:
            raise ApiError("invalid_target", "缺少容器坐标")
        cell = (int(pos[0]), int(pos[1]), int(pos[2]))
        if bare(self.blocks.get(cell, "air")) not in ("chest", "trapped_chest", "barrel"):
            raise ApiError("not_found", f"位置 {cell} 不是容器")
        return cell

    def window_view(self, target, *, stop_on=None) -> dict:
        self.calls.append(("window_view", {"target": target}))
        cell = self._container_cell(target)
        self.containers.setdefault(cell, {})
        container_entries = [
            {"slot": idx, "name": name, "count": qty}
            for idx, (name, qty) in enumerate(self._container_stacks(cell))
        ]
        return {
            "window": bare(self.blocks[cell]),
            "target": bare(self.blocks.get(cell, "chest")),
            "sections": {"container": container_entries},
        }

    def window_act(self, target, ops, *, stop_on=None) -> dict:
        self.calls.append(("window_act", {"target": target, "ops": ops}))
        cell = self._container_cell(target)
        stored = self.containers.setdefault(cell, {})
        done: list[dict] = []
        for op in ops:
            kind = op.get("op")
            item = bare(op.get("item"))
            qty = int(op.get("count", 0) or 0)
            if kind == "put" and op.get("to") == "container":
                have = self.items.get(item, 0)
                if have < qty or qty <= 0:
                    raise ApiError("missing_item", f"背包 {item} 不足 {qty}")
                slots = list(self._container_stacks(cell))
                stack_limit = self._STACK_LIMITS.get(item, 64)
                size = 54 if cell in self.double_chests else 27
                room = (size - len(slots)) * stack_limit
                room += sum(stack_limit - count for name, count in slots if name == item)
                if qty > room:
                    raise ApiError("bad_args", "destination full")
                self.items[item] = have - qty
                if self.items[item] <= 0:
                    self.items.pop(item, None)
                stored[item] = stored.get(item, 0) + qty
                done.append({"op": "put", "item": item, "count": qty, "to": "container"})
            elif kind == "take" and op.get("from") == "container":
                have = stored.get(item, 0)
                if have < qty or qty <= 0:
                    raise ApiError("missing_item", f"箱内 {item} 不足 {qty}")
                stored[item] = have - qty
                if stored[item] <= 0:
                    stored.pop(item, None)
                self.items[item] = self.items.get(item, 0) + qty
                done.append({"op": "take", "item": item, "count": qty, "from": "container"})
            else:
                raise ApiError("invalid_op", f"不支持的窗口操作: {op!r}")
        return {"ok": True, "done": done}


class ControlCampGridWorld(CampGridWorld):
    """An unobstructed forward pulse with enough displacement to enter window reach."""

    def control(self, *, forward=False, yaw=0, ms=0, **kwargs):
        self.calls.append(("control", {"forward": forward, "ms": ms}))
        if forward:
            self.st["pos"][0] -= 1.3 * math.sin(yaw)
            self.st["pos"][2] -= 1.3 * math.cos(yaw)
        return {"pos": list(self.st["pos"])}


class WorldMemoCampAndDeathTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        reset_all_voxel_caches()
        self.addCleanup(reset_all_world_memos)
        self.addCleanup(reset_all_voxel_caches)
        self.now = [1000.0]
        self.memo = WorldResourceMemo(clock=lambda: self.now[0])

    def test_camp_crud_normalization_station_matching_and_defensive_copies(self):
        self.assertIsNone(self.memo.get_camp())
        self.assertFalse(self.memo.camp_has_recovery_kit())

        raw_stored = {"minecraft:iron_pickaxe": 1, "cooked_beef": 4}
        created = self.memo.set_camp(
            [10.8, 64.0, -3.2],
            chest=[11.9, 64.0, -3.9],
            bed=[12.1, 64.0, -2.5],
            furnace=[9.2, 64.0, -3.1],
            crafting_table=[10.0, 64.0, -4.5],
            stored_items=raw_stored,
        )
        self.assertEqual(created["pos"], [10, 64, -4])
        self.assertEqual(created["chest"], [11, 64, -4])
        self.assertEqual(created["bed"], [12, 64, -3])
        self.assertEqual(created["furnace"], [9, 64, -4])
        self.assertEqual(created["crafting_table"], [10, 64, -5])
        self.assertEqual(created["stored_items"], {"iron_pickaxe": 1, "cooked_beef": 4})

        # 外部修改入参或返回值不得污染台账内部状态
        raw_stored["diamond"] = 99
        created["pos"][0] = 999
        created["chest"][0] = 888
        created["stored_items"]["iron_pickaxe"] = 77

        snap = self.memo.get_camp()
        assert snap is not None
        self.assertEqual(snap["pos"], [10, 64, -4])
        self.assertEqual(snap["chest"], [11, 64, -4])
        self.assertEqual(snap["stored_items"], {"iron_pickaxe": 1, "cooked_beef": 4})
        snap["stored_items"]["cooked_beef"] = 0
        self.assertEqual(self.memo.get_camp()["stored_items"]["cooked_beef"], 4)

        # 自动登记四类营地工作站
        self.assertEqual(self.memo.stations("chest"), [(11, 64, -4)])
        self.assertEqual(self.memo.stations("bed"), [(12, 64, -3)])
        self.assertEqual(self.memo.stations("furnace"), [(9, 64, -4)])
        self.assertEqual(self.memo.stations("crafting_table"), [(10, 64, -5)])

        # 省略字段在 set_camp 更新时必须保留
        updated = self.memo.set_camp([15.2, 65.0, -1.1], furnace=[16, 65, -1])
        self.assertEqual(updated["pos"], [15, 65, -2])
        self.assertEqual(updated["chest"], [11, 64, -4])
        self.assertEqual(updated["bed"], [12, 64, -3])
        self.assertEqual(updated["furnace"], [16, 65, -1])
        self.assertEqual(updated["crafting_table"], [10, 64, -5])
        self.assertEqual(updated["stored_items"], {"iron_pickaxe": 1, "cooked_beef": 4})

        # stations("chest") 兼容 chest / trapped_chest / barrel
        self.memo.record_station("trapped_chest", [30, 64, 30])
        self.memo.record_station("minecraft:barrel", [35, 64, 35])
        self.assertEqual(
            set(self.memo.stations("chest")),
            {(11, 64, -4), (30, 64, 30), (35, 64, 35)},
        )

        # update_camp_stored 与 camp_has_recovery_kit
        self.assertTrue(self.memo.camp_has_recovery_kit())
        self.memo.update_camp_stored({"cobblestone": 64, "diamond": 3, "iron_ingot": 12})
        self.assertFalse(self.memo.camp_has_recovery_kit())
        self.memo.update_camp_stored({"shield": 1})
        self.assertTrue(self.memo.camp_has_recovery_kit())
        self.memo.update_camp_stored({"iron_helmet": 1})
        self.assertTrue(self.memo.camp_has_recovery_kit())
        self.memo.update_camp_stored({"bread": 2})
        self.assertTrue(self.memo.camp_has_recovery_kit())

        # 无 chest 时 camp_has_recovery_kit 必须为 False
        self.memo.set_camp([0, 64, 0], stored_items={"diamond_sword": 1}, dimension="the_end")
        self.assertFalse(self.memo.camp_has_recovery_kit(dimension="the_end"))

        # 跨维度隔离
        self.assertIsNone(self.memo.get_camp(dimension="the_nether"))
        self.assertFalse(self.memo.camp_has_recovery_kit(dimension="the_nether"))
        self.memo.update_camp_stored({"cobblestone": 10}, dimension="the_nether")
        self.assertEqual(self.memo.get_camp(dimension="overworld")["stored_items"], {"bread": 2})

        # clear() 清空营地与死亡记录
        self.memo.record_death([20, 64, 20], cause="zombie", lost_items={"iron_pickaxe": 1})
        self.memo.clear()
        self.assertIsNone(self.memo.get_camp())
        self.assertIsNone(self.memo.get_camp(dimension="the_end"))
        self.assertIsNone(self.memo.get_last_death())
        self.assertEqual(self.memo.stations("chest"), [])

    def test_checkpoint_roundtrip_legacy_compatibility_and_row_recovery(self):
        self.memo.set_camp(
            [10, 64, 20],
            chest=[11, 64, 20],
            bed=[12, 64, 20],
            furnace=[13, 64, 20],
            crafting_table=[14, 64, 20],
            stored_items={"iron_pickaxe": 1, "cooked_beef": 8},
        )
        self.memo.set_camp([-5, 70, 5], chest=[-4, 70, 5], stored_items={"obsidian": 4}, dimension="the_nether")
        self.memo.record_death([40, 64, -10], cause="zombie", lost_items={"diamond": 2, "shield": 1}, now=950.0)
        self.memo.record_death([8, 60, 8], cause="blaze", lost_items={"blaze_rod": 3}, dimension="the_nether", now=990.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "camp_ckpt.json"
            self.memo.save_checkpoint(ckpt)

            restored = WorldResourceMemo(clock=lambda: self.now[0])
            self.assertTrue(restored.load_checkpoint(ckpt))
            self.assertEqual(restored.get_camp(dimension="overworld"), self.memo.get_camp(dimension="overworld"))
            self.assertEqual(restored.get_camp(dimension="the_nether"), self.memo.get_camp(dimension="the_nether"))
            self.assertEqual(restored.get_last_death(dimension="overworld"), self.memo.get_last_death(dimension="overworld"))
            self.assertEqual(restored.get_last_death(dimension="the_nether"), self.memo.get_last_death(dimension="the_nether"))
            self.assertTrue(restored.camp_has_recovery_kit(dimension="overworld"))
            self.assertFalse(restored.camp_has_recovery_kit(dimension="the_nether"))

            # 向后兼容缺少 camps / last_deaths 的旧版 schema_version=1 检查点
            legacy_payload = {
                "schema_version": 1,
                "landmark_version": 2,
                "stations": {"overworld": {"crafting_table": [[1, 64, 1]]}},
                "landmarks": {},
                "portals": {},
                "resources": [],
            }
            legacy_path = Path(tmp) / "legacy.json"
            legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
            legacy_memo = WorldResourceMemo()
            self.assertTrue(legacy_memo.load_checkpoint(legacy_path))
            self.assertEqual(legacy_memo.stations("crafting_table"), [(1, 64, 1)])
            self.assertIsNone(legacy_memo.get_camp())
            self.assertIsNone(legacy_memo.get_last_death())

            # 损坏的营地或旧版尸体记录不能影响另一维度及其他分区。
            base_payload = json.loads(ckpt.read_text(encoding="utf-8"))
            malformed_cases = {
                "camps_not_dict": {**base_payload, "camps": []},
                "camp_entry_not_dict": {**base_payload, "camps": {"overworld": "bad"}},
                "camp_bad_pos": {**base_payload, "camps": {"overworld": {"pos": [1, 2], "stored_items": {}}}},
                "camp_bad_station": {**base_payload, "camps": {"overworld": {"pos": [1, 64, 1], "chest": [1.5, 64, 1], "stored_items": {}}}},
                "camp_bad_stored_type": {**base_payload, "camps": {"overworld": {"pos": [1, 64, 1], "stored_items": []}}},
                "camp_bad_stored_bool": {**base_payload, "camps": {"overworld": {"pos": [1, 64, 1], "stored_items": {"diamond": True}}}},
                "camp_bad_stored_zero": {**base_payload, "camps": {"overworld": {"pos": [1, 64, 1], "stored_items": {"diamond": 0}}}},
                "deaths_not_dict": {**base_payload, "last_deaths": []},
                "death_entry_not_dict": {**base_payload, "last_deaths": {"overworld": []}},
                "death_bad_pos": {**base_payload, "last_deaths": {"overworld": {"pos": [1, True, 3], "cause": "fall", "lost_items": {}, "recorded_at": 1.0}}},
                "death_bad_cause": {**base_payload, "last_deaths": {"overworld": {"pos": [1, 64, 3], "cause": 123, "lost_items": {}, "recorded_at": 1.0}}},
                "death_bad_lost_items": {**base_payload, "last_deaths": {"overworld": {"pos": [1, 64, 3], "cause": "fall", "lost_items": {"diamond": -1}, "recorded_at": 1.0}}},
                "death_missing_recorded_at": {**base_payload, "last_deaths": {"overworld": {"pos": [1, 64, 3], "cause": "fall", "lost_items": {}}}},
                "death_bool_recorded_at": {**base_payload, "last_deaths": {"overworld": {"pos": [1, 64, 3], "cause": "fall", "lost_items": {}, "recorded_at": False}}},
            }
            for name, payload in malformed_cases.items():
                bad_path = Path(tmp) / f"{name}.json"
                is_camp_case = name.startswith("camp")
                if name.startswith("camp_"):
                    payload["camps"]["the_nether"] = base_payload["camps"]["the_nether"]
                elif not is_camp_case:
                    del payload["death_ledger"]
                    if isinstance(payload["last_deaths"], dict):
                        payload["last_deaths"]["the_nether"] = base_payload["death_ledger"]["the_nether"][0]
                bad_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(case=name):
                    self.assertTrue(restored.load_checkpoint(bad_path, log=lambda _: None))
                    self.assertEqual(restored.get_camp(), None if is_camp_case else self.memo.get_camp())
                    self.assertEqual(restored.get_last_death(), self.memo.get_last_death() if is_camp_case else None)
                    self.assertEqual(restored.get_camp(dimension="the_nether"),
                                     None if name == "camps_not_dict" else self.memo.get_camp(dimension="the_nether"))
                    self.assertEqual(restored.get_last_death(dimension="the_nether"),
                                     None if name == "deaths_not_dict" else self.memo.get_last_death(dimension="the_nether"))

    def test_j17_zero_coordinates_and_camp_context_summary_fields(self):
        state = _make_state(pos=(0.5, 64.0, 0.5), dimension="overworld")
        memo = memo_for(state)

        # 无营地时省略营地字段
        empty_ctx = memo.summary_for_context(dimension="overworld")
        for key in ("has_camp", "camp_has_chest", "camp_has_recovery_kit", "camp_stored_count"):
            self.assertNotIn(key, empty_ctx)

        # 写入含大数字坐标的营地、死亡与资源记录
        memo.set_camp(
            [1234, 167, -8910],
            chest=[2345, 168, -7654],
            bed=[3456, 169, -6543],
            furnace=[4567, 170, -5432],
            crafting_table=[5678, 171, -4321],
            stored_items={"iron_pickaxe": 2, "cooked_beef": 10},
        )
        memo.record_death([6789, 172, -3210], cause="creeper", lost_items={"diamond": 3})
        memo.record_seen("wood", "oak_log", [7890, 173, -2109], dist=18.0)

        ctx = memo.summary_for_context(dimension="overworld")
        self.assertTrue(ctx["has_camp"])
        self.assertTrue(ctx["camp_has_chest"])
        self.assertTrue(ctx["camp_has_recovery_kit"])
        self.assertEqual(ctx["camp_stored_count"], 12)

        # 其他维度仍无营地字段
        nether_ctx = memo.summary_for_context(dimension="the_nether")
        for key in ("has_camp", "camp_has_chest", "camp_has_recovery_kit", "camp_stored_count"):
            self.assertNotIn(key, nether_ctx)

        # chest=None 时 camp_has_chest / camp_has_recovery_kit 为 False
        memo.set_camp([9876, 165, -1987], stored_items={"diamond_sword": 1}, dimension="the_nether")
        nether_ctx2 = memo.summary_for_context(dimension="the_nether")
        self.assertTrue(nether_ctx2["has_camp"])
        self.assertFalse(nether_ctx2["camp_has_chest"])
        self.assertFalse(nether_ctx2["camp_has_recovery_kit"])
        self.assertEqual(nether_ctx2["camp_stored_count"], 1)

        summ = memo.summarize(dimension="overworld", origin=[0.5, 64.0, 0.5])
        fmt = format_memo_summary(state)
        ctx_json = json.dumps(ctx, ensure_ascii=False)
        nether_json = json.dumps(nether_ctx2, ensure_ascii=False)

        forbidden_nums = (
            "1234", "167", "-8910", "2345", "168", "-7654",
            "3456", "169", "-6543", "4567", "170", "-5432",
            "5678", "171", "-4321", "6789", "172", "-3210",
            "7890", "173", "-2109", "9876", "165", "-1987",
        )
        for text in (summ, fmt, ctx_json, nether_json):
            self.assertIsNone(_COORD_TRIPLET_RE.search(text))
            self.assertIsNone(_BRACKETED_COORD_RE.search(text))
            for num in forbidden_nums:
                self.assertIsNone(re.search(rf"(?<![-\d]){re.escape(num)}(?!\d)", text), f"{num!r} leaked in {text!r}")


class ControlledCorpseRecoveryPolicyTests(unittest.TestCase):
    def setUp(self):
        self.now = [1000.0]
        self.memo = WorldResourceMemo(clock=lambda: self.now[0])

    def test_recovered_death_is_not_eligible_but_remains_in_its_dimension(self):
        ok, reason = self.memo.should_attempt_corpse_recovery([0.0, 64.0, 0.0])
        self.assertFalse(ok)
        self.assertEqual(reason, "no_death_record")

        death = self.memo.record_death([10, 64, 0], cause="zombie", lost_items={"iron_pickaxe": 1})
        self.memo.record_death([10, 64, 0], cause="zombie", lost_items={"iron_pickaxe": 1}, dimension="the_nether")
        self.memo.record_corpse_pickup("overworld", death["id"], {"iron_pickaxe": 1})

        self.assertEqual(self.memo.get_last_death(dimension="overworld")["status"], "recovered")
        self.assertIsNotNone(self.memo.get_last_death(dimension="the_nether"))
        ok2, reason2 = self.memo.should_attempt_corpse_recovery([0.0, 64.0, 0.0], dimension="overworld")
        self.assertFalse(ok2)
        self.assertEqual(reason2, "recovered")

    def test_unrecoverable_causes_rejected(self):
        for cause in ("lava", "void", "out_of_world", "fell_out_of_world", "in_fire", "on_fire", "magma", "fire"):
            with self.subTest(cause=cause):
                self.memo.record_death([10, 64, 0], cause=cause, lost_items={"diamond": 3}, now=1000.0)
                ok, reason = self.memo.should_attempt_corpse_recovery([0.0, 64.0, 0.0], now=1010.0)
                self.assertFalse(ok)
                self.assertEqual(reason, "unrecoverable_cause")

    def test_immediate_distance_and_loaded_time_boundaries(self):
        self.memo.record_death([160, 64, 0], cause="fall", lost_items={"diamond": 1}, now=1000.0)
        self.assertEqual(
            self.memo.should_attempt_corpse_recovery([-0.1, 64.0, 0.0], now=1010.0), (False, "too_far"),
        )
        self.assertEqual(
            self.memo.should_attempt_corpse_recovery([0.0, 64.0, 0.0], now=1010.0), (True, "eligible"),
        )
        self.memo.observe_death_position([50.0, 64.0, 0.0], now=1000.0)
        self.memo.observe_death_position([50.0, 64.0, 0.0], now=1299.99)
        self.assertEqual(
            self.memo.should_attempt_corpse_recovery([50.0, 64.0, 0.0], now=1299.99), (True, "eligible"),
        )
        self.memo.observe_death_position([50.0, 64.0, 0.0], now=1300.0)
        self.assertEqual(
            self.memo.should_attempt_corpse_recovery([50.0, 64.0, 0.0], now=1300.0), (False, "expired"),
        )

    def test_low_value_rejected_and_high_value_eligible(self):
        self.memo.record_death(
            [12, 64, 0],
            cause="zombie",
            lost_items={"oak_log": 16, "cobblestone": 32, "dirt": 20, "wooden_pickaxe": 1, "stone_sword": 1},
            now=1000.0,
        )
        ok_low, reason_low = self.memo.should_attempt_corpse_recovery([0.0, 64.0, 0.0], now=1030.0)
        self.assertFalse(ok_low)
        self.assertEqual(reason_low, "no_valuable_items")

        for item in ("iron_pickaxe", "diamond", "shield", "obsidian", "water_bucket", "ender_pearl", "blaze_rod"):
            for cause in ("zombie", "fall", "creeper"):
                with self.subTest(item=item, cause=cause):
                    self.memo.record_death([12, 64, 0], cause=cause, lost_items={item: 1}, now=1000.0)
                    ok, reason = self.memo.should_attempt_corpse_recovery([0.0, 64.0, 0.0], now=1060.0)
                    self.assertTrue(ok)
                    self.assertEqual(reason, "eligible")


class CampPureHelpersTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        self.addCleanup(reset_all_world_memos)

    def test_compute_deposit_plan_enforces_exact_quotas(self):
        state = _make_state(
            items={
                "diamond_pickaxe": 2,
                "iron_pickaxe": 1,
                "wooden_pickaxe": 1,
                "iron_sword": 2,
                "stone_sword": 1,
                "shield": 3,
                "diamond_helmet": 1,
                "iron_helmet": 2,
                "iron_chestplate": 2,
                "golden_carrot": 8,
                "cooked_beef": 7,
                "bread": 5,
                "iron_ingot": 10,
                "diamond": 3,
                "obsidian": 4,
            }
        )
        plan = dict(compute_deposit_plan(state))
        self.assertEqual(
            plan,
            {
                "diamond_pickaxe": 1,
                "iron_pickaxe": 1,
                "iron_sword": 1,
                "stone_sword": 1,
                "shield": 2,
                "iron_helmet": 2,
                "iron_chestplate": 1,
                "cooked_beef": 3,
                "bread": 5,
                "iron_ingot": 6,
                "diamond": 3,
                "obsidian": 4,
            },
        )
        self.assertNotIn("wooden_pickaxe", plan)
        self.assertNotIn("diamond_helmet", plan)
        self.assertNotIn("golden_carrot", plan)

        exact_quota_state = _make_state(
            items={
                "iron_pickaxe": 1,
                "iron_sword": 1,
                "shield": 1,
                "iron_chestplate": 1,
                "cooked_beef": 12,
                "iron_ingot": 4,
            }
        )
        self.assertEqual(compute_deposit_plan(exact_quota_state), [])

    def test_deposit_keeps_one_usable_working_pick_besides_best_pick(self):
        for copper_uses, expected in ((30, {"stone_pickaxe": 2}), (0, {"copper_pickaxe": 1, "stone_pickaxe": 1})):
            with self.subTest(copper_uses=copper_uses):
                state = _make_state()
                state.set_inventory({"items": [
                    {"name": "iron_pickaxe", "count": 1, "slot": 0},
                    {"name": "stone_pickaxe", "count": 1, "slot": 1, "durability_used": 89},
                    {"name": "stone_pickaxe", "count": 1, "slot": 2},
                    {"name": "copper_pickaxe", "count": 1, "slot": 3, "durability": [copper_uses, 190]},
                ]})
                self.assertEqual(dict(compute_deposit_plan(state)), expected)

    def test_diamond_deposit_retains_goal_progress_but_stores_surplus(self):
        state = _make_state(items={"iron_pickaxe": 1, "diamond": 3})
        self.assertEqual(compute_deposit_plan(state), [])
        self.assertFalse(has_surplus_for_deposit(state))
        state = _make_state(items={"iron_pickaxe": 1, "diamond": 6, "diamond_boots": 1})
        self.assertEqual(compute_deposit_plan(state), [("diamond", 2)])
        self.assertTrue(has_surplus_for_deposit(state))

    def test_has_surplus_for_deposit_thresholds(self):
        self.assertTrue(has_surplus_for_deposit(_make_state(items={"iron_ingot": 8})))
        self.assertTrue(has_surplus_for_deposit(_make_state(items={"diamond": 3})))
        self.assertTrue(has_surplus_for_deposit(_make_state(items={"obsidian": 4})))
        # 总存量 >= 4 且含高价值/装备富余
        self.assertTrue(has_surplus_for_deposit(_make_state(items={"iron_ingot": 7, "iron_pickaxe": 2})))
        # 仅食物富余或少量铁锭不触发存箱
        self.assertFalse(has_surplus_for_deposit(_make_state(items={"cooked_beef": 24})))
        self.assertFalse(has_surplus_for_deposit(_make_state(items={"iron_ingot": 7})))

    def test_compute_withdraw_plan_gear_and_food_rules(self):
        stored = {
            "diamond_pickaxe": 1,
            "iron_pickaxe": 1,
            "wooden_pickaxe": 1,
            "iron_sword": 1,
            "shield": 2,
            "iron_helmet": 1,
            "diamond_chestplate": 1,
            "golden_carrot": 4,
            "cooked_beef": 10,
        }
        # 空身角色取出最优工具/武器/盾/护甲 + 8 份熟食
        plan_empty = dict(compute_withdraw_plan(_make_state(items={}), stored))
        self.assertEqual(
            plan_empty,
            {
                "diamond_pickaxe": 1,
                "iron_sword": 1,
                "shield": 1,
                "iron_helmet": 1,
                "diamond_chestplate": 1,
                "golden_carrot": 4,
                "cooked_beef": 4,
            },
        )

        # 仅有木镐时：若箱内只有木镐则不再多取木镐；若箱内有石以上镐则取之
        only_wood_stored = {"wooden_pickaxe": 2, "bread": 5}
        self.assertEqual(
            compute_withdraw_plan(_make_state(items={}), only_wood_stored),
            [("wooden_pickaxe", 1), ("bread", 5)],
        )
        self.assertEqual(
            compute_withdraw_plan(_make_state(items={"wooden_pickaxe": 1}), only_wood_stored),
            [("bread", 5)],
        )
        self.assertEqual(
            compute_withdraw_plan(_make_state(items={"wooden_pickaxe": 1}), {"iron_pickaxe": 1}),
            [("iron_pickaxe", 1)],
        )

        # 可食用食物 < 6 时按 8 - current_cooked 补齐；>= 6 时跳过食物
        part_food_state = _make_state(items={"cooked_beef": 2, "apple": 3})  # edible=5 < 6, cooked=2 -> need 6
        self.assertEqual(
            compute_withdraw_plan(part_food_state, {"cooked_beef": 10}),
            [("cooked_beef", 6)],
        )
        enough_edible_state = _make_state(items={"apple": 6})  # edible=6 >= 6 -> skip food
        self.assertEqual(compute_withdraw_plan(enough_edible_state, {"cooked_beef": 10}), [])

    def test_withdraw_diamonds_for_pending_gear_only_up_to_four(self):
        for bag, stored, expected in (
            ({"iron_pickaxe": 1, "diamond": 2}, 2, [("diamond", 2)]),
            ({"iron_pickaxe": 1, "diamond": 3}, 8, [("diamond", 1)]),
            ({"diamond_pickaxe": 1}, 1, [("diamond", 1)]),
            ({"iron_pickaxe": 1, "diamond": 4}, 8, []),
            ({"diamond_pickaxe": 1, "diamond_boots": 1}, 8, []),
            ({"stone_pickaxe": 1, "diamond": 2}, 8, []),
        ):
            with self.subTest(bag=bag, stored=stored):
                self.assertEqual(compute_withdraw_plan(_make_state(items=bag), {"diamond": stored}), expected)

    def test_needs_camp_withdraw_and_is_near_camp(self):
        state = _make_state(pos=(10.0, 64.0, 0.0), items={})
        self.assertFalse(needs_camp_withdraw(state))
        self.assertFalse(is_near_camp(state))

        memo = memo_for(state)
        memo.set_camp([58, 64, 0], chest=[58, 64, 0], stored_items={"iron_pickaxe": 1})
        self.assertTrue(needs_camp_withdraw(state))
        # 恰好 48.0 格内为 True，超过 48.0 格为 False
        self.assertTrue(is_near_camp(state, max_dist=48.0))
        state.set_status({"pos": [9.9, 64.0, 0.0], "dimension": "overworld", "ready": True, "alive": True})
        self.assertFalse(is_near_camp(state, max_dist=48.0))

        # 维度隔离
        state.set_status({"pos": [58.0, 64.0, 0.0], "dimension": "the_nether", "ready": True, "alive": True})
        self.assertFalse(needs_camp_withdraw(state))
        self.assertFalse(is_near_camp(state, max_dist=48.0))


class ManageCampChestSkillTests(unittest.TestCase):
    def setUp(self):
        reset_all_world_memos()
        reset_all_voxel_caches()
        _COOLDOWN.clear()
        self.addCleanup(reset_all_world_memos)
        self.addCleanup(reset_all_voxel_caches)
        self.addCleanup(_COOLDOWN.clear)

    @staticmethod
    def _flat_floor(x0: int = -4, x1: int = 12, z0: int = -4, z1: int = 4) -> dict[tuple[int, int, int], str]:
        return {(x, 63, z): "grass_block" for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)}

    def test_contract_registry_blocked_and_can_start_gates(self):
        loaded = load_all()
        self.assertIn("camp_base", loaded)
        self.assertIn("manage_camp_chest", REGISTRY)
        self.assertEqual(contract_errors(ManageCampChest), [])
        self.assertEqual(ManageCampChest.verified, "live")
        self.assertTrue(set(ManageCampChest.params).isdisjoint(FORBIDDEN_PARAMS))
        for p in ManageCampChest.params.values():
            self.assertIn(p.type, PARAM_TYPES)

        # blocked() 在未就绪/死亡以及空包无营地无捡尸记录时拦截，有箱材/营地箱/可捡尸时放行
        self.assertNotEqual(ManageCampChest.blocked(_make_state()), "")
        self.assertEqual(ManageCampChest.blocked(_make_state(items={"oak_log": 2})), "")
        self.assertEqual(ManageCampChest.blocked(_make_state(items={"chest": 1})), "")
        self.assertNotEqual(ManageCampChest.blocked(_make_state(ready=False)), "")
        self.assertNotEqual(ManageCampChest.blocked(_make_state(alive=False)), "")

        # setup can_start
        self.assertFalse(make("manage_camp_chest", {"mode": "setup"}).can_start(_make_state(items={"oak_log": 1})))
        self.assertTrue(make("manage_camp_chest", {"mode": "setup"}).can_start(_make_state(items={"oak_log": 2})))
        self.assertTrue(make("manage_camp_chest", {"mode": "setup"}).can_start(_make_state(items={"chest": 1})))

        # deposit can_start
        dep = make("manage_camp_chest", {"mode": "deposit"})
        self.assertFalse(dep.can_start(_make_state(items={"oak_log": 2})))  # 无富余物资
        self.assertFalse(dep.can_start(_make_state(items={"diamond": 3})))  # 无已知营地箱
        self.assertFalse(dep.can_start(_make_state(items={"diamond": 3, "oak_log": 2})))  # 造箱归 setup

        # withdraw can_start
        wd = make("manage_camp_chest", {"mode": "withdraw"})
        empty_state = _make_state(items={})
        self.assertFalse(wd.can_start(empty_state))
        memo_for(empty_state).set_camp([5, 64, 0], chest=[5, 64, 0], stored_items={"iron_pickaxe": 1})
        self.assertTrue(wd.can_start(empty_state))
        full_state = _make_state(
            items={
                "diamond_pickaxe": 1,
                "iron_sword": 1,
                "shield": 1,
                "iron_helmet": 1,
                "iron_chestplate": 1,
                "iron_leggings": 1,
                "iron_boots": 1,
                "cooked_beef": 8,
            }
        )
        memo_for(full_state).set_camp([5, 64, 0], chest=[5, 64, 0], stored_items={"iron_pickaxe": 1})
        self.assertFalse(wd.can_start(full_state))

        # recover_corpse can_start
        rec_skill = make("manage_camp_chest", {"mode": "recover_corpse"})
        self.assertFalse(rec_skill.can_start(empty_state))
        memo_for(empty_state).record_death([10, 64, 0], cause="zombie", lost_items={"iron_pickaxe": 1})
        self.assertTrue(rec_skill.can_start(empty_state))
        reason, params = ManageCampChest.menu_entry(empty_state)
        self.assertFalse(reason)
        self.assertEqual(params["mode"].choices, ("withdraw", "recover_corpse"))

    def test_setup_waits_until_back_at_known_mine_entrance(self):
        state = _make_state(pos=(26.5, 38, 0.5), items={"chest": 1})
        memo_for(state).set_mine_shaft([0, 64, 0], lowest_pos=[26, 38, 0])
        setup = ManageCampChest(mode="setup")

        self.assertFalse(setup.can_start(state))
        self.assertTrue(ManageCampChest.menu_entry(state)[0])

        state.set_status({**state.st, "pos": [0.5, 64.0, 0.5]})
        self.assertTrue(setup.can_start(state))
        self.assertIn("setup", ManageCampChest.menu_entry(state)[1]["mode"].choices)

    def test_setup_only_available_for_missing_storage_at_an_existing_camp(self):
        state = _make_state(items={"chest": 1})
        memo = memo_for(state)
        memo.set_camp([1, 64, 0], chests={"kit": [1, 64, 0]}, shelter_tier=0)
        setup = ManageCampChest(mode="setup")

        self.assertFalse(setup.can_start(state))
        self.assertTrue(ManageCampChest.menu_entry(state)[0])

        memo.set_camp([1, 64, 0], chests={"vault": [3, 64, 0]}, shelter_tier=1)
        self.assertTrue(setup.can_start(state))
        self.assertIn("setup", ManageCampChest.menu_entry(state)[1]["mode"].choices)

        memo.set_camp([1, 64, 0], chests={"bulk": [5, 64, 0]})
        self.assertFalse(setup.can_start(state))
        self.assertTrue(ManageCampChest.menu_entry(state)[0])

    def test_async_fallback_menu_hides_setup_using_camp_memo(self):
        chest = (1, 64, 0)
        # A small surplus is eligible for tactical deposit without triggering proactive dispatch.
        world = CampGridWorld(items={"chest": 1, "lapis_lazuli": 1}, blocks={chest: "chest"})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chests={"kit": chest}, shelter_tier=0)
        observe_camp_deposit_access(ex, state)
        prompts = []

        def poster(url, headers, data, timeout, proxy):
            prompts.append(json.loads(data)["messages"][-1]["content"])
            # A stale model suggestion must still be rejected at dispatch.
            choice = {"skill": "manage_camp_chest", "args": {"mode": "setup"}}
            return 200, json.dumps({"choices": [{"message": {"content": json.dumps(choice)}}]})

        planner = CampaignPlanner(
            strategy="llm", llm=LLMClient(key="k", fast_proxy="", poster=poster, log=None),
            ledger=(), registry={ManageCampChest.name: ManageCampChest},
        )
        self.assertIsNone(planner.select(state, []).skill)
        assert planner.scheduler is not None
        worker = planner.scheduler._worker
        assert worker is not None
        worker.join(timeout=3.0)
        self.assertFalse(worker.is_alive())
        (prompt,) = prompts
        entry = next(line for line in prompt.splitlines() if line.startswith("- manage_camp_chest("))
        self.assertNotIn("setup", entry)
        self.assertIn("mode: deposit", entry)
        self.assertIsNone(planner.select(state, []).skill)

    def test_setup_with_nearby_table_and_without_table(self):
        # 场景 A：已有附近工作台，从原木合木板再合箱子并放置（不重复放工作台）
        blocks_with_table = {**self._flat_floor(), (1, 64, 1): "crafting_table"}
        world_a = CampGridWorld(blocks=blocks_with_table, items={"oak_log": 2})
        ex_a, state_a = world_a.session()
        memo_for(state_a).record_station("red_bed", [2, 64, 1])
        skill_a = make("manage_camp_chest", {"mode": "setup"})

        steps_a = drive(skill_a, ex_a, state_a)
        self.assertEqual([s["op"] for s in steps_a], ["craft", "craft", "craft", "place"])
        self.assertEqual(skill_a.verify_done(state_a), "")
        camp_a = memo_for(state_a).get_camp()
        assert camp_a is not None
        self.assertIsNotNone(camp_a["chest"])
        chest_cell = tuple(camp_a["chest"])
        self.assertEqual(world_a.blocks.get(chest_cell), "chest")
        self.assertEqual(camp_a["bed"], [2, 64, 1])
        self.assertIsNone(camp_a["crafting_table"])

        # 场景 B：无附近工作台时自动合成并放置工作台后再合箱子放置
        world_b = CampGridWorld(blocks=self._flat_floor(), items={"oak_log": 3})
        ex_b, state_b = world_b.session()
        skill_b = make("manage_camp_chest", {"mode": "setup"})

        steps_b = drive(skill_b, ex_b, state_b)
        ops_b = [s["op"] for s in steps_b]
        self.assertIn("place", ops_b)
        self.assertEqual(ops_b.count("place"), 2)
        self.assertEqual(skill_b.verify_done(state_b), "")
        camp_b = memo_for(state_b).get_camp()
        assert camp_b is not None
        self.assertIsNotNone(camp_b["chest"])
        self.assertIsNotNone(camp_b["crafting_table"])
        self.assertEqual(world_b.blocks.get(tuple(camp_b["chest"])), "chest")
        self.assertEqual(world_b.blocks.get(tuple(camp_b["crafting_table"])), "crafting_table")

    def test_setup_skips_neighbor_cell_intersecting_player_box(self):
        world = CampGridWorld(
            pos=(0.75, 64.0, 0.5),
            blocks={**self._flat_floor(), (3, 64, 0): "crafting_table"},
            items={"oak_planks": 8},
        )
        ex, state = world.session()
        skill = make("manage_camp_chest", {"mode": "setup"})

        drive(skill, ex, state)

        self.assertEqual(ex.acts, ["craft", "place"])
        self.assertEqual(world.blocks.get((-1, 64, 0)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chests"]["kit"], [-1, 64, 0])
        self.assertEqual(skill.verify_done(state), "")

    def test_setup_reselects_from_fresh_stance_after_clearing_cover(self):
        world = CampGridWorld(
            blocks={
                **self._flat_floor(), (1, 64, 0): "short_grass",
                (-1, 64, 0): "short_grass", (-1, 65, 0): "stone",
            },
            items={"chest": 1},
        )
        ex, state = world.session()
        dig = world.dig

        def drift_during_dig(*args, **kwargs):
            receipt = dig(*args, **kwargs)
            world.st["pos"] = [0.75, 64.0, 0.75]
            return receipt

        with patch.object(world, "dig", side_effect=drift_during_dig):
            drive(make("manage_camp_chest", {"mode": "setup"}), ex, state)

        # 新站位也挡住 +Z；-X 虽不相交但箱顶不空，改放 -Z。
        self.assertEqual(ex.acts, ["dig", "place"])
        self.assertEqual(world.blocks.get((0, 64, -1)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chests"]["kit"], [0, 64, -1])

    def test_setup_does_not_retry_original_target_after_gateway_collision(self):
        world = CampGridWorld(blocks=self._flat_floor(), items={"chest": 1})
        ex, state = world.session()
        place = world.place

        def reject_first_target(item, pos, **kwargs):
            if pos == [1, 64, 0]:
                # The gateway caught a transient overlap; the next status is centered again.
                raise ApiError("blocked_by_self", "inside own hitbox")
            return place(item, pos, **kwargs)

        with patch.object(world, "place", side_effect=reject_first_target) as place_attempt:
            drive(make("manage_camp_chest", {"mode": "setup"}), ex, state)

        self.assertEqual([call.args[1] for call in place_attempt.call_args_list], [[1, 64, 0], [-1, 64, 0]])
        self.assertEqual(world.blocks.get((-1, 64, 0)), "chest")
        self.assertEqual(memo_for(state).get_camp()["chests"]["kit"], [-1, 64, 0])

    def test_setup_uses_ring_search_when_all_supported_candidates_overlap(self):
        world = CampGridWorld(
            pos=(0.75, 64.0, 0.75),
            blocks={
                **{(x, 63, z): "stone" for x in (0, 1) for z in (0, 1)},
                (8, 63, 0): "stone", (0, 63, 8): "stone",
            },
            items={"chest": 1},
        )
        ex, state = world.session()

        move_to = world.move_to

        def land_at_edge(*args, pos, **kwargs):
            return move_to(*args, pos=[pos[0] + 0.25, pos[1], pos[2] + 0.25], **kwargs)

        with patch.object(world, "move_to", side_effect=land_at_edge):
            with self.assertRaises(EnvBlocked) as blocked:
                drive(make("manage_camp_chest", {"mode": "setup"}), ex, state)

        self.assertEqual(blocked.exception.missing_predicate, "camp_place_spot")
        self.assertEqual(ex.acts, ["move_to"] * 3)
        self.assertEqual(world.items["chest"], 1)
        self.assertIsNone(memo_for(state).get_camp())

    def test_setup_only_clears_ground_cover_at_table_and_chest_cells(self):
        floor = self._flat_floor(-2, 2, -2, 2)
        cover = {(x, y + 1, z): "short_grass" for x, y, z in floor}
        world = CampGridWorld(blocks={**floor, **cover}, items={"oak_log": 3})
        ex, state = world.session()

        steps = drive(make("manage_camp_chest", {"mode": "setup"}), ex, state)

        changes = [s for s in steps if s["op"] in ("dig", "place")]
        self.assertEqual([s["op"] for s in changes], ["dig", "place", "dig", "place"])
        self.assertEqual(changes[0]["pos"], changes[1]["pos"])
        self.assertEqual(changes[2]["pos"], changes[3]["pos"])
        camp = memo_for(state).get_camp()
        self.assertEqual(world.blocks[tuple(camp["crafting_table"])], "crafting_table")
        self.assertEqual(world.blocks[tuple(camp["chest"])], "chest")
        self.assertEqual(sum(block == "short_grass" for block in world.blocks.values()), len(cover) - 2)

    def test_setup_suspends_when_fresh_inventory_lacks_eight_planks(self):
        world = CampGridWorld(blocks=self._flat_floor(), items={"oak_planks": 8, "crafting_table": 1})
        ex, state = world.session()
        skill = ManageCampChest(mode="setup")
        self.assertTrue(skill.can_start(state))
        world.items["oak_planks"] = 7

        with self.assertRaisesRegex(EnvBlocked, "需要 8 块木板") as blocked:
            drive(skill, ex, state)

        self.assertEqual(blocked.exception.wake_on, "inventory_changed")
        self.assertEqual(ex.acts, [])

    def test_setup_suspends_when_cached_table_is_gone_and_twelve_planks_are_missing(self):
        world = CampGridWorld(
            blocks=self._flat_floor(),
            items={"oak_planks": 8, "stone_pickaxe": 1, "furnace": 1, "cooked_beef": 4},
        )
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", [2, 64, 0])
        planner = RulePlanner(min_verified="offline")
        dec = planner.choose_proactive_survival(state)
        self.assertIsNotNone(dec)
        self.assertEqual(dec.skill.args["mode"], "setup")

        with self.assertRaisesRegex(EnvBlocked, "附近无工作台，且木板不足 12 份") as blocked:
            drive(dec.skill, ex, state)

        self.assertEqual(ex.acts, [])
        planner.record_environment_block(dec.skill, blocked.exception, state)
        planner.refresh_environment_blocks(state)
        self.assertIsNone(planner.choose_proactive_survival(state))

        # 补到 12 块，无须跨区块即可恢复建箱。
        world.items["oak_planks"] = 12
        state.set_inventory(world.inventory())
        planner.refresh_environment_blocks(state)
        dec = planner.choose_proactive_survival(state)
        self.assertIsNotNone(dec)
        drive(dec.skill, ex, state)
        self.assertEqual(dec.skill.verify_done(state), "")

    def test_setup_suspends_on_server_missing_ingredients_until_inventory_changes(self):
        world = CampGridWorld(
            blocks={**self._flat_floor(), (2, 64, 0): "crafting_table"},
            items={"oak_planks": 8, "stone_pickaxe": 1, "furnace": 1, "cooked_beef": 4},
        )
        ex, state = world.session()
        memo_for(state).record_station("crafting_table", [2, 64, 0])
        planner = RulePlanner(min_verified="offline")
        dec = planner.choose_proactive_survival(state)
        self.assertIsNotNone(dec)
        with patch.object(world, "craft", side_effect=ApiError("missing_ingredients", "缺材料")) as craft:
            with self.assertRaises(EnvBlocked) as blocked:
                drive(dec.skill, ex, state)
        craft.assert_called_once_with("chest", 1, stop_on=None)
        self.assertEqual(failure(blocked.exception)[0], "missing_ingredients")
        planner.record_environment_block(dec.skill, blocked.exception, state)

        # 时间推移不解锁；用真实执行器的失败路径验证库存唤醒基线。
        with patch("mcagent.skills.base.time.time", return_value=10**10):
            planner.refresh_environment_blocks(state)
            self.assertIsNone(planner.choose_proactive_survival(state))

        world.items["oak_planks"] = 9
        state.set_inventory(world.inventory())
        planner.refresh_environment_blocks(state)
        dec = planner.choose_proactive_survival(state)
        self.assertIsNotNone(dec)
        drive(dec.skill, ex, state)
        self.assertEqual(dec.skill.verify_done(state), "")

    def test_deposit_end_to_end_preserves_carry_quotas_and_syncs_memo(self):
        chest = (4, 64, 0)
        blocks = {**self._flat_floor(), chest: "chest"}
        initial_items = {
            "iron_pickaxe": 2,
            "stone_pickaxe": 1,
            "iron_sword": 1,
            "iron_chestplate": 2,
            "cooked_beef": 15,
            "iron_ingot": 10,
            "diamond": 3,
            "obsidian": 4,
        }
        world = ControlCampGridWorld(blocks=blocks, items=initial_items, containers={chest: {}})
        ex, state = world.session()
        before_counts = {k: state.count(k) for k in initial_items}

        memo = memo_for(state)
        memo.set_camp(chest, chest=chest)
        observe_camp_deposit_access(ex, state)

        skill = make("manage_camp_chest", {"mode": "deposit"})
        self.assertTrue(skill.can_start(state))
        steps = drive(skill, ex, state)
        self.assertEqual([args["ms"] for op, args in world.calls if op == "control" and args["forward"]], [300])
        self.assertNotIn("move_to", ex.acts)
        self.assertIn("window_act", [s["op"] for s in steps])
        self.assertEqual(skill.verify_done(state, before_counts=before_counts), "")

        # 验证身上恰好保留随身配额
        self.assertEqual(state.count("iron_pickaxe"), 1)
        self.assertEqual(state.count("stone_pickaxe"), 1)
        self.assertEqual(state.count("iron_sword"), 1)
        self.assertEqual(state.count("iron_chestplate"), 1)
        self.assertEqual(state.count("cooked_beef"), 12)
        self.assertEqual(state.count("iron_ingot"), 4)
        self.assertEqual(state.count("diamond"), 3)
        self.assertEqual(state.count("obsidian"), 0)

        expected_stored = {
            "iron_pickaxe": 1,
            "iron_chestplate": 1,
            "cooked_beef": 3,
            "iron_ingot": 6,
            "obsidian": 4,
        }
        self.assertEqual(world.containers[chest], expected_stored)
        camp = memo.get_camp()
        assert camp is not None
        self.assertEqual(camp["stored_items"], expected_stored)

    def test_deposit_caps_incident_bulk_transfer_to_observed_room(self):
        chest = (1, 64, 0)
        contents = {"cobblestone": 1237, "dirt": 111, "coal": 5, "oak_log": 1}
        world = CampGridWorld(
            blocks={**self._flat_floor(), chest: "chest"}, items={"cobblestone": 504},
            containers={chest: contents},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(chest, chest=chest)
        with patch.object(world, "inventory", side_effect=lambda: {**GridWorld.inventory(world), "empty_slots": 4}):
            skill = make("manage_camp_chest", {"mode": "deposit"})
            drive(skill, ex, state)
            self.assertEqual(skill.verify_done(state, before_counts={"cobblestone": 504}), "")
            self.assertEqual(state.count("cobblestone"), 269)
            self.assertEqual(memo.get_camp()["stored_items"], {**contents, "cobblestone": 1472})
            # The next attempt sees a full box; it must not send another put.
            with self.assertRaises(Replan) as blocked:
                drive(make("manage_camp_chest", {"mode": "deposit"}), ex, state)
            self.assertEqual(failure(blocked.exception)[0], "replan")
        self.assertEqual(
            [body["ops"][0]["count"] for op, body in world.calls if op == "window_act"],
            [235],
        )

    def test_deposit_skips_a_blocked_row_but_uses_another_items_partial_stack(self):
        chest = (1, 64, 0)
        world = CampGridWorld(
            blocks={**self._flat_floor(), chest: "chest"}, items={"cobblestone": 128, "dirt": 64},
            containers={chest: {"cobblestone": 26 * 64, "dirt": 50}},
        )
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        with patch.object(world, "inventory", side_effect=lambda: {**GridWorld.inventory(world), "empty_slots": 4}):
            drive(make("manage_camp_chest", {"mode": "deposit"}), ex, state)
        self.assertEqual(state.count("cobblestone"), 128)
        self.assertEqual(state.count("dirt"), 50)
        self.assertEqual(world.containers[chest], {"cobblestone": 26 * 64, "dirt": 64})

    def test_deposit_falls_back_from_gateway_full_and_skips_it_on_next_trip(self):
        for message in ("destination full", "Container FULL"):
            with self.subTest(message=message):
                vault, bulk = (1, 64, 0), (-1, 64, 0)
                world = CampGridWorld(
                    blocks={**self._flat_floor(), vault: "chest", bulk: "chest"},
                    items={"diamond": 3, "cobblestone": 128},
                )
                ex, state = world.session()
                memo_for(state).set_camp(vault, chests={"vault": vault, "bulk": bulk})
                window_act = world.window_act

                def put(target, ops, **kwargs):
                    if tuple(target["pos"]) == vault:
                        raise ApiError("bad_args", message)
                    return window_act(target, ops, **kwargs)

                with (
                    patch.object(world, "window_act", side_effect=put) as attempt,
                    patch.object(world, "inventory", side_effect=lambda: {**GridWorld.inventory(world), "empty_slots": 4}),
                ):
                    drive(ManageCampChest(mode="deposit"), ex, state)
                    world.items["diamond"] = 2
                    state.set_inventory(world.inventory())
                    world.calls.clear()
                    drive(ManageCampChest(mode="deposit"), ex, state)

                self.assertEqual(
                    sum(tuple(call.args[0]["pos"]) == vault for call in attempt.call_args_list), 1,
                )
                self.assertEqual(world.containers[bulk], {"diamond": 5, "cobblestone": 64})
                self.assertTrue(all(tuple(args["target"]["pos"]) == bulk for op, args in world.calls if op == "window_view"))

    def test_deposit_fallback_preserves_carry_quota_after_partial_gateway_put(self):
        vault, spare = (1, 64, 0), (-1, 64, 0)
        world = CampGridWorld(
            blocks={**self._flat_floor(), vault: "chest", spare: "chest"}, items={"iron_ingot": 10},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(vault, chests={"vault": vault, "bulk": spare})
        window_act = world.window_act

        def put(target, ops, **kwargs):
            if tuple(target["pos"]) == vault:
                window_act(target, [{**ops[0], "count": 3}], **kwargs)
                raise ApiError("bad_args", "destination full")
            return window_act(target, ops, **kwargs)

        with patch.object(world, "window_act", side_effect=put):
            skill = ManageCampChest(mode="deposit")
            drive(skill, ex, state)

        self.assertEqual(state.count("iron_ingot"), 4)
        self.assertEqual(world.containers, {vault: {"iron_ingot": 3}, spare: {"iron_ingot": 3}})
        self.assertEqual(memo.get_camp()["stored_items"], {"iron_ingot": 6})
        self.assertEqual(skill.verify_done(state, before_counts={"iron_ingot": 10}), "")

    def test_deposit_counts_verified_partial_success_and_avoids_full_chest(self):
        bulk, spare = (1, 64, 0), (-1, 64, 0)
        world = CampGridWorld(
            blocks={**self._flat_floor(), bulk: "chest"},
            items={"cobblestone": 673, "dirt": 64}, containers={bulk: {"cobblestone": 1228}},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(bulk, chests={"bulk": bulk})
        window_act = world.window_act

        def put(target, ops, **kwargs):
            if target["pos"] == list(bulk) and ops[0]["item"] == "cobblestone":
                # The observed slots suggest room for 500; the server fits only 242.
                window_act(target, [{**ops[0], "count": 242}], **kwargs)
                return {"done": [{"op": "put", "put": "cobblestone", "count": 242, "to": "container"}]}
            return window_act(target, ops, **kwargs)

        with (
            patch.object(world, "window_act", side_effect=put) as attempt,
            patch.object(world, "inventory", side_effect=lambda: {**GridWorld.inventory(world), "empty_slots": 4}),
        ):
            skill = ManageCampChest(mode="deposit")
            drive(skill, ex, state)
            self.assertEqual(skill._op_result["deposited"], {"cobblestone": 242})
            self.assertEqual(state.count("cobblestone"), 431)
            self.assertEqual(memo.get_camp()["stored_items"], {"cobblestone": 1470})
            attempt.assert_called_once()
            self.assertEqual(attempt.call_args.args[1][0]["count"], 500)

            # The old box still appears to have room in the view, but must be skipped.
            world.blocks[spare] = "chest"
            memo.set_camp(bulk, chests={"vault": spare})
            world.calls.clear()
            drive(ManageCampChest(mode="deposit"), ex, state)

        self.assertEqual(world.containers[spare], {"cobblestone": 367, "dirt": 32})
        self.assertFalse(any(args["target"]["pos"] == list(bulk) for op, args in world.calls if op == "window_view"))

    def test_put_window_item_needs_opt_in_and_both_deltas_for_partial_success(self):
        chest, item = (1, 64, 0), "cobblestone"
        target = {"pos": list(chest)}
        for allow_partial, reported, removed, stored, failed, error in (
            (True, 242, 242, 242, False, None),
            (False, 242, 242, 242, False, "背包未确认扣除 500"),
            (True, 242, 241, 242, False, "背包未确认扣除 242"),
            (True, 242, 242, 241, False, "窗口 container 未确认"),
            (True, 0, 0, 0, False, "背包未确认扣除 500"),
            (True, 242, 242, 242, True, "背包未确认扣除 500"),
        ):
            with self.subTest(allow_partial=allow_partial, reported=reported, removed=removed, stored=stored, failed=failed):
                world = CampGridWorld(blocks={chest: "chest"}, items={item: 500})
                ex, state = world.session()

                def put(*args, **kwargs):
                    world.items[item] -= removed
                    world.containers[chest][item] = stored
                    receipt = {"done": [{"op": "put", "put": item, "count": reported, "to": "container"}]}
                    if failed:
                        receipt["failed_op"] = 0
                    return receipt

                result = {}

                def flow():
                    result.update((yield from put_window_item(
                        ex, state, target, item, 500, "container", allow_partial=allow_partial,
                    )))

                with patch.object(world, "window_act", side_effect=put):
                    if error is None:
                        drive(flow(), ex)
                        self.assertEqual(result["count"], 242)
                    else:
                        with self.assertRaisesRegex(Replan, error):
                            drive(flow(), ex)

    def test_full_deposit_cooldown_ignores_bulk_but_wakes_on_valuables_or_new_chest(self):
        for wake in ("valuable", "new_chest", "timeout"):
            with self.subTest(wake=wake):
                chest, spare = (1, 64, 0), (-1, 64, 0)
                world = CampGridWorld(
                    blocks={**self._flat_floor(), chest: "chest"}, items={"cobblestone": 128},
                )
                ex, state = world.session()
                memo = memo_for(state)
                memo.set_camp(chest, chest=chest)
                planner = RulePlanner(min_verified="offline")
                now = [1000.0]
                with (
                    patch("mcagent.skills.camp_base.monotonic", side_effect=lambda: now[0]),
                    patch.object(world, "inventory", side_effect=lambda: {**GridWorld.inventory(world), "empty_slots": 4}),
                    patch.object(world, "window_act", side_effect=ApiError("bad_args", "destination full")) as rejected,
                ):
                    state.set_inventory(world.inventory())
                    observe_camp_deposit_access(ex, state)
                    choice = planner.choose_proactive_survival(state)
                    self.assertEqual(choice.skill.args["mode"], "deposit")
                    with self.assertRaisesRegex(Replan, "营地箱满") as blocked:
                        drive(choice.skill, ex, state)
                    self.assertEqual(failure(blocked.exception)[0], "replan")
                    rejected.assert_called_once()
                    choice.skill.mark_failed()

                    world.items.update(cobblestone=192, dirt=64)
                    state.set_inventory(world.inventory())
                    now[0] += 179
                    self.assertIsNone(planner.choose_proactive_survival(state))
                    self.assertFalse(ManageCampChest(mode="deposit").can_start(state))
                    self.assertTrue(ManageCampChest.menu_entry(state)[0])
                    if wake == "valuable":
                        world.items["diamond"] = 2
                        state.set_inventory(world.inventory())
                    elif wake == "new_chest":
                        world.blocks[spare] = "chest"
                        memo.set_camp(chest, chests={"bulk": spare})
                    else:
                        now[0] += 1
                    observe_camp_deposit_access(ex, state)
                    next_choice = planner.choose_proactive_survival(state)
                    self.assertEqual(next_choice.skill.args["mode"], "deposit")
                    reason, params = ManageCampChest.menu_entry(state)
                    self.assertFalse(reason)
                    self.assertEqual(params["mode"].choices, ("deposit",))

                world.calls.clear()
                with (
                    patch("mcagent.skills.camp_base.monotonic", side_effect=lambda: now[0]),
                    patch.object(world, "inventory", side_effect=lambda: {**GridWorld.inventory(world), "empty_slots": 4}),
                ):
                    drive(next_choice.skill, ex, state)
                expected = spare if wake == "new_chest" else chest
                self.assertEqual(world.containers[expected]["cobblestone"], 128)
                self.assertTrue(all(tuple(args["target"]["pos"]) == expected for op, args in world.calls if op == "window_view"))

    def test_full_deposit_expands_camp_without_replacing_kit_and_retains_stock(self):
        kit, vault, bulk = (1, 64, 0), (-1, 64, 0), (0, 64, 1)
        kit_stock = {"iron_pickaxe": 1}
        table = (0, 64, -2)
        world = CampGridWorld(
            blocks={**self._flat_floor(), kit: "chest", vault: "chest", bulk: "chest", table: "crafting_table"},
            items={"diamond": 3, "iron_ingot": 8, "oak_planks": 8}, containers={kit: kit_stock},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(kit, chest=kit, stored_items=kit_stock, chest_role="kit", chests={"vault": vault, "bulk": bulk})
        window_act = world.window_act

        def put(target, ops, **kwargs):
            if tuple(target["pos"]) in (kit, vault, bulk):
                raise ApiError("bad_args", "destination full")
            return window_act(target, ops, **kwargs)

        with patch.object(world, "window_act", side_effect=put) as attempt:
            drive(ManageCampChest(mode="deposit"), ex, state)

        targets = [tuple(call.args[0]["pos"]) for call in attempt.call_args_list]
        self.assertEqual(targets[0], vault)
        self.assertCountEqual(targets[:3], [vault, kit, bulk])
        new_chest, = set(world.containers) - {kit, vault, bulk}
        self.assertEqual(targets[3:], [new_chest, new_chest])
        self.assertEqual(world.containers[new_chest], {"diamond": 3, "iron_ingot": 4})
        camp = memo.get_camp()
        self.assertEqual(camp["chest"], list(kit))
        self.assertEqual(camp["stored_items"], {**kit_stock, "diamond": 3, "iron_ingot": 4})
        self.assertEqual({tuple(cell) for cell in camp["chests"].values()}, {kit, vault, bulk, new_chest})
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "camp.json"
            memo.save_checkpoint(checkpoint)
            loaded = WorldResourceMemo()
            self.assertTrue(loaded.load_checkpoint(checkpoint))
            self.assertEqual(loaded.get_camp(), camp)

        world.items.clear()
        state.set_inventory(world.inventory())
        drive(ManageCampChest(mode="withdraw"), ex, state)
        self.assertEqual(state.count("iron_pickaxe"), 1)
        self.assertEqual(state.count("iron_ingot"), 4)
        self.assertEqual(state.count("diamond"), 3)
        self.assertEqual(world.containers[new_chest], {})
        self.assertEqual(memo.get_camp()["chest"], list(kit))

    def test_full_deposit_does_not_expand_without_safe_support(self):
        chest = (1, 64, 0)
        world = CampGridWorld(blocks={chest: "chest"}, items={"diamond": 2, "chest": 1})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        with patch.object(world, "window_act", side_effect=ApiError("bad_args", "destination full")):
            with self.assertRaisesRegex(Replan, "营地箱满"):
                drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertNotIn("place", ex.acts)
        self.assertNotIn("move_to", ex.acts)
        self.assertFalse(ManageCampChest(mode="deposit").can_start(state))

    def test_other_bad_args_is_not_treated_as_a_full_box(self):
        chest = (1, 64, 0)
        world = CampGridWorld(blocks={**self._flat_floor(), chest: "chest"}, items={"diamond": 2, "chest": 1})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        with patch.object(world, "window_act", side_effect=ApiError("bad_args", "unknown destination")):
            with self.assertRaisesRegex(Replan, "unknown destination"):
                drive(ManageCampChest(mode="deposit"), ex, state)
        self.assertEqual(ex.acts, ["window/view", "window/act"])
        observe_camp_deposit_access(ex, state)
        self.assertTrue(ManageCampChest(mode="deposit").can_start(state))

    def test_deposit_uses_double_chest_slots_and_pearl_stack_limit(self):
        chest = (1, 64, 0)
        world = CampGridWorld(
            blocks={**self._flat_floor(), chest: "chest"}, items={"ender_pearl": 66},
            containers={chest: {"cobblestone": 50 * 64, "ender_pearl": 14}}, double_chests=(chest,),
        )
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        drive(make("manage_camp_chest", {"mode": "deposit"}), ex, state)
        self.assertEqual(state.count("ender_pearl"), 16)
        self.assertEqual(world.containers[chest]["ender_pearl"], 64)

    def test_withdraw_end_to_end_rearms_respawned_bot_and_syncs_memo(self):
        blocks = {**self._flat_floor(), (6, 64, 0): "chest"}
        chest_stock = {
            "diamond_pickaxe": 1,
            "iron_pickaxe": 1,
            "iron_sword": 1,
            "shield": 1,
            "iron_helmet": 1,
            "iron_chestplate": 1,
            "cooked_beef": 12,
        }
        world = CampGridWorld(blocks=blocks, items={}, containers={(6, 64, 0): chest_stock})
        ex, state = world.session()
        before_counts = {k: 0 for k in chest_stock}

        memo = memo_for(state)
        memo.set_camp([6, 64, 0], chest=[6, 64, 0], stored_items=chest_stock)

        skill = make("manage_camp_chest", {"mode": "withdraw"})
        self.assertTrue(skill.can_start(state))
        steps = drive(skill, ex, state)
        self.assertEqual(steps[0]["op"], "move_to")
        self.assertIn("window_act", [s["op"] for s in steps])
        self.assertEqual(skill.verify_done(state, before_counts=before_counts), "")

        self.assertEqual(state.count("diamond_pickaxe"), 1)
        self.assertEqual(state.count("iron_pickaxe"), 0)
        self.assertEqual(state.count("iron_sword"), 1)
        self.assertEqual(state.count("shield"), 1)
        self.assertEqual(state.count("iron_helmet"), 1)
        self.assertEqual(state.count("iron_chestplate"), 1)
        self.assertEqual(state.count("cooked_beef"), 8)

        expected_left = {"iron_pickaxe": 1, "cooked_beef": 4}
        self.assertEqual(world.containers[(6, 64, 0)], expected_left)
        self.assertEqual(memo.get_camp()["stored_items"], expected_left)

    def test_campaign_withdraws_near_spawn_before_armor_prerequisites(self):
        chest = (9, 64, 0)
        for items, stock in (
            ({}, {"wooden_pickaxe": 1}),
            ({}, {"iron_sword": 1, "iron_helmet": 1}),
            ({"stone_pickaxe": 1}, {"iron_sword": 1, "iron_helmet": 1}),
        ):
            with self.subTest(items=items, stock=stock):
                world = CampGridWorld(
                    blocks={**self._flat_floor(), chest: "chest"},
                    items=items, containers={chest: stock},
                )
                world.st["is_day"] = True
                ex, state = world.session()
                state._record_death()
                memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
                planner = CampaignPlanner(target_goal="obtain_armor")
                objective = Objective(goal_id="obtain_armor", budget_s=150, source="rule", started_at=0, why="")
                planner.set_objective(objective)

                decision = planner.select(state, [])

                self.assertEqual(decision.skill.name, "manage_camp_chest")
                self.assertEqual(decision.skill.args["mode"], "withdraw")
                self.assertIs(decision.objective, objective)
                drive(decision.skill, ex, state)
                for item in stock:
                    self.assertEqual(state.count(item), 1, item)

    def test_campaign_rebuilds_pickaxe_prerequisites_without_nearby_respawn_stock(self):
        for after_death, chest_x, stock in (
            (False, 9, {"wooden_pickaxe": 1}),
            (True, 30, {"wooden_pickaxe": 1}),
            (True, 9, {}),
        ):
            with self.subTest(after_death=after_death, chest_x=chest_x, stock=stock):
                state = _make_state()
                state.set_status({**state.snapshot(), "is_day": True})
                if after_death:
                    state._record_death()
                chest = (chest_x, 64, 0)
                memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
                planner = CampaignPlanner(target_goal="iron_tools")

                self.assertEqual(planner.select(state, []).skill.name, "gather_wood")

    def test_withdraw_same_blocked_start_only_paths_once_per_stance_budget(self):
        chest = (6, 64, 0)
        stock = {"iron_pickaxe": 1}
        world = CampGridWorld(blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
        planner = RulePlanner(min_verified="offline")
        skill = make("manage_camp_chest", {"mode": "withdraw"})
        with patch("mcagent.skills.camp_access.monotonic", return_value=1000) as clock, patch.object(
            world, "move_to", side_effect=ApiError("path_not_found", "No path to the goal!")
        ) as move:
            with self.assertRaisesRegex(EnvBlocked, "没有可达开箱站位"):
                drive(skill, ex, state)
            self.assertEqual(move.call_count, 4)
            for call in move.call_args_list:
                self.assertEqual(call.kwargs["timeout"], 12.0)
                self.assertEqual(tuple(call.kwargs["stop_on"]), ("hurt", "death"))
            self.assertEqual(ex.acts, ["move_to"] * 4)
            world.st["pos"] = [1.5, 64.0, 0.5]
            state.set_status(world.status())
            clock.return_value = 1119
            self.assertFalse(skill.can_start(state))
            choice = planner.choose_proactive_survival(state)
            self.assertNotEqual(getattr(getattr(choice, "skill", None), "args", {}).get("mode"), "withdraw")
            with self.assertRaises(Replan):
                drive(skill, ex, state)
            self.assertEqual(move.call_count, 4)
            world.st["pos"] = [-11.5, 64.0, 0.5]
            state.set_status(world.status())
            self.assertTrue(skill.can_start(state))
            world.st["pos"] = [0.5, 64.0, 0.5]
            state.set_status(world.status())
            clock.return_value = 1120
            self.assertTrue(skill.can_start(state))

    def test_withdraw_window_timeout_reopens_only_after_fresh_geometry_change(self):
        chest = (2, 64, 0)
        lid = (2, 65, 0)
        stock = {"iron_pickaxe": 1}
        world = CampGridWorld(blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
        skill = make("manage_camp_chest", {"mode": "withdraw"})
        with patch("mcagent.skills.camp_access.monotonic", return_value=1000) as clock:
            with patch.object(world, "window_view", side_effect=ApiError(
                "window_timeout", "Event windowOpen did not fire within timeout of 20000ms",
            )) as window:
                with self.assertRaisesRegex(Replan, "window_timeout"):
                    drive(skill, ex, state)
                self.assertFalse(skill.can_start(state))
                with self.assertRaises(Replan):
                    drive(skill, ex, state)
                self.assertEqual(window.call_count, 1)
            self.assertEqual(ex.acts, ["window/view"])
            self.assertEqual(memo_for(state).get_camp()["stored_items"], stock)

            clock.return_value = 1006
            observe_camp_withdraw_access(ex, state)
            self.assertFalse(skill.can_start(state))
            world.blocks[lid] = "stone"
            clock.return_value = 1012
            observe_camp_withdraw_access(ex, state)
            self.assertFalse(skill.can_start(state))
            self.assertEqual(ex.acts, ["window/view"])
            del world.blocks[lid]
            clock.return_value = 1018
            observe_camp_withdraw_access(ex, state)
            self.assertTrue(skill.can_start(state))
            drive(skill, ex, state)
            self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_withdraw_does_not_send_equipped_miner_back_to_the_surface(self):
        state = _make_state(pos=(0.5, 69, 0.5), items={"stone_pickaxe": 1})
        memo = memo_for(state)
        memo.set_mine_shaft((0, 103, 0), heading=(1, 0), lowest_y=69, lowest_pos=(0, 69, 0))
        memo.set_camp((1, 103, 0), chest=(1, 103, 0), stored_items={"shield": 1})
        skill = make("manage_camp_chest", {"mode": "withdraw"})
        self.assertFalse(skill.can_start(state))
        choice = RulePlanner(min_verified="offline").choose_proactive_survival(state)
        self.assertNotEqual(getattr(getattr(choice, "skill", None), "args", {}).get("mode"), "withdraw")

    def test_withdraw_rejects_newly_occluded_chest_after_approach(self):
        chest = (6, 64, 0)
        stock = {"iron_pickaxe": 1}
        world = CampGridWorld(blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
        wall = ((4, 64, 0), (4, 65, 0))
        for cell in wall:
            observe_block(ex, cell)  # Cache the earlier open corridor.

        def arrive(*args, **kwargs):
            world.blocks.update(dict.fromkeys(wall, "stone"))
            world.st["pos"] = [3.5, 64.0, 0.5]
            return {"pos": list(world.st["pos"])}

        skill = make("manage_camp_chest", {"mode": "withdraw"})
        with patch.object(world, "move_to", side_effect=arrive):
            with self.assertRaisesRegex(EnvBlocked, "没有可达开箱站位"):
                drive(skill, ex, state)
        self.assertNotIn("window/view", ex.acts)
        self.assertFalse(skill.can_start(state))

    def test_withdraw_timeout_after_take_does_not_reopen_or_clear_stock(self):
        chest = (2, 64, 0)
        stock = {"iron_pickaxe": 1, "shield": 1}
        world = CampGridWorld(blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
        skill = make("manage_camp_chest", {"mode": "withdraw"})
        initial = world.window_view({"pos": list(chest)})
        with patch.object(world, "window_view", side_effect=[initial, ApiError("window_timeout", "windowOpen")]):
            with self.assertRaisesRegex(Replan, "window_timeout"):
                drive(skill, ex, state)
        self.assertEqual(ex.acts, ["window/view", "window/act", "window/view"])
        self.assertEqual(state.count("iron_pickaxe"), 1)
        self.assertEqual(memo_for(state).get_camp()["stored_items"], stock)
        self.assertFalse(skill.can_start(state))

    def test_withdraw_rechecks_arrival_before_opening_and_stops_on_interruption(self):
        chest = (6, 64, 0)
        stock = {"iron_pickaxe": 1}
        for interrupted in (True, False):
            with self.subTest(interrupted=interrupted):
                world = CampGridWorld(blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock})
                ex, state = world.session()
                memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
                skill = make("manage_camp_chest", {"mode": "withdraw"})
                result = {"pos": world.st["pos"]}
                if interrupted:
                    result["interrupted_by"] = "hurt"
                with patch.object(world, "move_to", return_value=result):
                    with self.assertRaises(Replan):
                        drive(skill, ex, state)
                self.assertNotIn("window/view", ex.acts)
                if interrupted:
                    self.assertEqual(ex.acts, ["move_to"])
                self.assertEqual(skill.can_start(state), interrupted)
                self.assertEqual(memo_for(state).get_camp()["stored_items"], stock)

    def test_withdraw_respawn_at_box_wakes_route_backoff_without_approaching_again(self):
        chest = (6, 64, 0)
        stock = {"iron_pickaxe": 1}
        world = CampGridWorld(blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock})
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
        skill = make("manage_camp_chest", {"mode": "withdraw"})
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")):
            with self.assertRaises(Replan):
                drive(skill, ex, state)
        moves_before_respawn = ex.acts.count("move_to")
        world.st.update(pos=[4.5, 64.0, 0.5], last_death={"t": 1000})
        state.set_status(world.status())
        self.assertEqual(state.death_epoch, 1)
        # The live loop rechecks access before dispatch, without a special retry skill.
        planner = CampaignPlanner(mode="campaign", min_verified="offline")
        config = LoopConfig(max_steps=3, idle_sleep_s=0, enable_monitor=False, enable_mob_relog=False)
        with patch.object(world, "wait_ready", create=True, side_effect=world.status):
            loop = MainLoop(world, state, ex, planner, config=config, log=lambda *_: None)
            loop.run()
        self.assertEqual(ex.acts[moves_before_respawn], "window/view")
        self.assertEqual(ex.acts.count("move_to"), moves_before_respawn)
        self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_covered_chest_yields_to_starter_without_spending_a_move(self):
        chest, lid = (5, 63, 0), (5, 64, 0)
        stock = {"iron_pickaxe": 1}
        world = CampGridWorld(
            blocks={**self._flat_floor(), chest: "chest", lid: "cobblestone"},
            containers={chest: stock},
        )
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(chest, chest=chest, stored_items=stock)
        planner = RulePlanner(min_verified="offline")
        decision = planner.choose(state)
        self.assertEqual(decision.skill.args["mode"], "withdraw")

        with patch("mcagent.skills.camp_access.monotonic", return_value=1000) as clock:
            with self.assertRaisesRegex(EnvBlocked, "cobblestone") as blocked:
                drive(decision.skill, ex, state)

            self.assertEqual(ex.acts, [])
            self.assertEqual(world.blocks[lid], "cobblestone")
            self.assertEqual(memo.get_camp()["stored_items"], stock)
            planner.record_environment_block(decision.skill, blocked.exception, state)
            with patch("mcagent.skills.base.time.time", return_value=10**10):
                self.assertEqual(planner.choose(state).skill.name, "gather_wood")

            # On a changed stance, a fresh sightline and an unblocked lid restore access.
            del world.blocks[lid]
            world.invalidate_block_cache(lid)
            world.st["pos"] = [3.5, 64, 0.5]
            state.set_status(world.status())
            clock.return_value = 1006
            observe_camp_withdraw_access(ex, state)
            decision = planner.choose(state)
            self.assertEqual(decision.skill.args["mode"], "withdraw")
            drive(decision.skill, ex, state)
            self.assertEqual(state.count("iron_pickaxe"), 1)

    def test_withdraw_reaches_fourth_visible_stance_after_three_early_stalls(self):
        chest = (6, 64, 0)
        stock = {"stone_pickaxe": 1}
        world = CampGridWorld(
            blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock},
        )
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
        move = world.move_to
        destinations = []

        def stall_until_fourth(*args, pos=None, **kwargs):
            destinations.append(tuple(pos))
            self.assertNotEqual(tuple(map(math.floor, pos)), chest)
            self.assertLess(kwargs["rng"], 1)
            if len(destinations) < 4:
                raise ApiError("stalled", "stalled_early")
            return move(*args, pos=pos, **kwargs)

        with patch.object(world, "move_to", side_effect=stall_until_fourth):
            drive(ManageCampChest(mode="withdraw"), ex, state)

        self.assertEqual(len(destinations), 4)
        self.assertEqual(len(set(destinations)), 4)
        self.assertEqual(state.count("stone_pickaxe"), 1)

    def test_deposit_defers_without_moving_when_observed_landing_loses_support(self):
        chest = (4, 64, 0)
        support = (1, 63, 0)
        world = ControlCampGridWorld(
            blocks={**self._flat_floor(), chest: "chest"}, items={"iron_ingot": 10},
        )
        ex, state = world.session()
        memo_for(state).set_camp(chest, chest=chest)
        skill = ManageCampChest(mode="deposit")
        observe_camp_deposit_access(ex, state)
        self.assertTrue(skill.can_start(state))

        del world.blocks[support]
        with self.assertRaisesRegex(Replan, "等待自然进入箱子近场"):
            drive(skill, ex, state)
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("iron_ingot"), 10)

        world.blocks[support] = "grass_block"
        observe_camp_deposit_access(ex, state)
        self.assertFalse(skill.can_start(state))

    def test_stalled_chest_route_suspends_withdraw_but_hurt_does_not(self):
        chest = (6, 64, 0)
        stock = {"iron_pickaxe": 1}
        for error in (ApiError("stalled", "stalled_early"),
                      ApiError("interrupted", "hurt", {"cause": "hurt"})):
            with self.subTest(code=error.code):
                world = CampGridWorld(
                    blocks={**self._flat_floor(), chest: "chest"}, containers={chest: stock},
                )
                ex, state = world.session()
                memo_for(state).set_camp(chest, chest=chest, stored_items=stock)
                with patch.object(world, "move_to", side_effect=error):
                    with self.assertRaises(Replan) as blocked:
                        drive(ManageCampChest(mode="withdraw"), ex, state)
                if error.code == "stalled":
                    self.assertIsInstance(blocked.exception, EnvBlocked)
                    self.assertFalse(ManageCampChest(mode="withdraw").can_start(state))
                else:
                    self.assertNotIsInstance(blocked.exception, EnvBlocked)
                    self.assertEqual(failure(blocked.exception)[0], "interrupted")
                    self.assertEqual(ex.acts, ["move_to"])

    def test_withdraw_skips_covered_kit_and_opens_vault_barrel(self):
        kit, vault = (4, 64, 0), (0, 64, 2)
        kit_stock, vault_stock = {"iron_chestplate": 1}, {"iron_pickaxe": 1}
        world = CampGridWorld(
            blocks={**self._flat_floor(), kit: "chest", (4, 65, 0): "cobblestone",
                    vault: "barrel", (0, 65, 2): "cobblestone"},
            containers={kit: kit_stock, vault: vault_stock},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(kit, chest=kit, chest_role="kit", stored_items=kit_stock)
        memo.set_camp(kit, chests={"vault": vault})
        memo.update_camp_stored(vault_stock, role="vault")

        drive(ManageCampChest(mode="withdraw"), ex, state)

        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("iron_pickaxe"), 1)
        self.assertEqual(world.containers[kit], kit_stock)
        self.assertEqual(memo.get_camp()["stored_items"], kit_stock)

    def test_shiny_gear_objective_refills_diamonds_from_vault_before_crafting(self):
        kit, vault = (2, 64, 0), (0, 64, 2)
        world = CampGridWorld(
            blocks={**self._flat_floor(), kit: "chest", vault: "barrel"},
            items={"iron_pickaxe": 1, "diamond": 2},
            containers={kit: {}, vault: {"diamond": 5}},
        )
        world.st["is_day"] = True
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_camp(kit, chests={"kit": kit, "vault": vault})
        memo.update_camp_stored({"diamond": 5}, role="vault")
        planner = CampaignPlanner(target_goal="shiny_gear")
        planner.rules.completed_advancements.add("minecraft:story/mine_diamond")

        decision = planner.select(state, [])
        self.assertEqual((decision.skill.name, decision.skill.args), ("manage_camp_chest", {"mode": "withdraw"}))
        drive(decision.skill, ex, state)
        self.assertEqual(state.count("diamond"), 4)
        self.assertEqual(memo.get_camp()["chest_items"]["vault"], {"diamond": 3})
        self.assertFalse(ManageCampChest(mode="withdraw").can_start(state))
        next_skill = planner.select(state, []).skill
        self.assertEqual((next_skill.name, next_skill.args), ("craft_diamond_gear", {"item": "diamond_boots"}))

    def test_recover_corpse_collects_drops_closes_entry_and_rejects_lava(self):
        drops = [
            {"id": 101, "type": "item", "name": "item", "item": "iron_pickaxe", "count": 1, "pos": [10.5, 64.0, 0.5]},
            {"id": 102, "type": "item", "name": "item", "item": "diamondx2", "pos": [14.5, 64.0, 0.5]},
        ]
        world = CampGridWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=self._flat_floor(-2, 18, -2, 2),
            items={},
            drops=drops,
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_death([10, 64, 0], cause="zombie", lost_items={"iron_pickaxe": 1, "diamond": 2})

        skill = make("manage_camp_chest", {"mode": "recover_corpse"})
        self.assertTrue(skill.can_start(state))
        steps = drive(skill, ex, state)
        self.assertEqual(steps[-1]["op"], "corpse_recovery")
        self.assertCountEqual(steps[-1]["result"]["recovered"], ["iron_pickaxe", "diamond"])
        self.assertEqual(state.count("iron_pickaxe"), 1)
        self.assertEqual(state.count("diamond"), 2)
        self.assertEqual(memo.get_last_death()["status"], "recovered")
        self.assertEqual(memo.get_last_death()["recovered_items"], {"iron_pickaxe": 1, "diamond": 2})
        self.assertEqual(skill.verify_done(state), "")

        # 岩浆死因直接抛 Replan 拒绝捡尸
        memo.record_death([10, 64, 0], cause="lava", lost_items={"diamond": 3})
        lava_skill = make("manage_camp_chest", {"mode": "recover_corpse"})
        self.assertFalse(lava_skill.can_start(state))
        with self.assertRaises(Replan):
            drive(lava_skill, ex, state)


if __name__ == "__main__":
    unittest.main()
