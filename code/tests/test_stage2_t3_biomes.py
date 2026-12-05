"""Stage 2 Wave 3 群系 T3 技能离线单元测试。"""
from __future__ import annotations

import math
import unittest
from copy import deepcopy
from itertools import takewhile
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.diamond_push import side_target_confirmed_reachable
from mcagent.loop.goals import GOAL_MAP, goal_opportunity_available, rank_actionable_goals
from mcagent.planner.objective import collect_objective_candidates
from mcagent.runtime import EnvBlocked, Replan, State, _EarlyMoveStall
from mcagent.skills import deep_dark, landmark_nav, t3_biomes, t4_quick_exploits
from mcagent.skills.axolotl_hunt import axolotl_hunt_blocked
from mcagent.skills.buried_landmark import BuriedRouteBlocked, BuriedTravel, filter_buried_hits, is_buried
from mcagent.skills.field import scan_blocks
from mcagent.skills.landmark_nav import goto_known_landmark_or_biome
from mcagent.skills.recipes import RECIPES
from mcagent.skills.registry import REGISTRY, contract_errors
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.surface_return import is_underground, remember_underground
from mcagent.skills.t2_overworld import BiomeQuickAction, CatchAquaticMob
from mcagent.skills.t3_biomes import (
    AllayDeliverItem,
    AssistAxolotlHunt,
    BoatWithGoat,
    CatchTadpole,
    KillNearSculkCatalyst,
    ManageWolfArmor,
    SilkTouchBeeNest,
    SpyglassObserve,
    lure_entity,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import reset_all_voxel_caches
from mcagent.skills.world_memo import memo_for, reset_all_world_memos

_SKILLS = (
    KillNearSculkCatalyst,
    AssistAxolotlHunt,
    ManageWolfArmor,
    AllayDeliverItem,
    BoatWithGoat,
    SilkTouchBeeNest,
    CatchTadpole,
    SpyglassObserve,
)


def _flat_floor(x0=-10, x1=10, z0=-10, z1=10, y=63, block="stone") -> dict[tuple[int, int, int], str]:
    return {(x, y, z): block for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)}


def _run_gen(gen, ex):
    """驱动带 return 值的 L2 生成器，强制一步最多一个阻塞动作。"""
    for i in range(200):
        before = len(ex.acts)
        try:
            next(gen)
        except StopIteration as stop:
            fired = ex.acts[before:]
            if len(fired) > 1:
                raise AssertionError(f"第 {i + 1} 步发了 {len(fired)} 个阻塞动作 {fired}")
            return stop.value
        fired = ex.acts[before:]
        if len(fired) > 1:
            raise AssertionError(f"第 {i + 1} 步发了 {len(fired)} 个阻塞动作 {fired}")
    raise AssertionError("生成器超过 200 步未结束")


class BiomeWorld(ScriptedWorld):
    """支持群系 T3 全套交互、诱饵跟随、附魔元数据、船乘骑与望远镜的离线夹具。"""

    def __init__(
        self,
        pos=(0.5, 64.0, 0.5),
        *,
        blocks=None,
        items=None,
        item_meta=None,
        entities=None,
        hp=20.0,
        time_of_day=6000,
        is_raining=False,
        in_water=False,
    ):
        floor = _flat_floor()
        if blocks:
            floor.update({tuple(k): v for k, v in blocks.items()})
        super().__init__(pos=pos, blocks=floor, items=items)
        self.st.update(
            dimension="overworld",
            health=hp,
            time_of_day=time_of_day,
            is_raining=is_raining,
            in_water=in_water,
            in_vehicle=False,
            on_ground=not in_water,
        )
        self.entities: list[dict] = [deepcopy(e) for e in (entities or ())]
        self.item_meta: dict[str, dict] = {k: deepcopy(v) for k, v in (item_meta or {}).items()}
        self.held: dict | None = None
        self.on_move = None
        self.spawn_boat = True
        self.boat_mounts = True
        self.allay_accepts = True
        self.allay_deliver_after = 2
        self._pending_deliver: tuple[str, int] | None = None
        self._deliver_polls = 0
        self.dig_grants_nest = True
        self.tadpole_catch_ok = True
        self.attack_kills = True
        self.kill_damage = 0.0
        self.spyglass_ok = True
        self.wolf_armor_full = False
        self.next_eid = 900

    def supports(self, route):
        return getattr(self, "control_supported", False) if route == "control" else None

    def inventory(self, timeout=10):
        if self._pending_deliver is not None:
            self._deliver_polls += 1
            if self.allay_deliver_after >= 0 and self._deliver_polls >= self.allay_deliver_after:
                item, cnt = self._pending_deliver
                self.items[item] = self.items.get(item, 0) + cnt
                self._pending_deliver = None
        rows = []
        for i, (n, c) in enumerate(self.items.items()):
            if c > 0:
                row = {"name": n, "count": c, "slot": i}
                if n in self.item_meta:
                    row.update(deepcopy(self.item_meta[n]))
                rows.append(row)
        inv: dict = {"items": rows}
        if self.held:
            inv["held"] = deepcopy(self.held)
        return inv

    def find_blocks(self, types=None, radius=16, limit=20, properties=None, mature=None):
        self.calls.append(("find_blocks", {"types": types, "radius": radius, "limit": limit}))
        allowed = {t.removeprefix("minecraft:") for t in (types or ())}
        px, py, pz = self.st["pos"]
        hits = []
        for (bx, by, bz), name in sorted(self.blocks.items()):
            if allowed and name not in allowed:
                continue
            d = math.dist((px, py, pz), (bx + 0.5, by + 0.5, bz + 0.5))
            if d <= radius:
                hits.append({"name": name, "pos": [bx, by, bz], "dist": round(d, 2)})
        hits.sort(key=lambda b: b["dist"])
        return {"blocks": hits[:limit]}

    def get_entities(self, radius=32, types=None):
        self.calls.append(("get_entities", {"radius": radius, "types": types}))
        allowed = {t.removeprefix("minecraft:") for t in (types or ())}
        px, py, pz = self.st["pos"]
        return {
            "entities": [
                deepcopy(e)
                for e in self.entities
                if (not allowed or e.get("name") in allowed or e.get("type") in allowed)
                and math.dist((px, py, pz), e["pos"]) <= radius
            ]
        }

    def equip(self, item, slot="hand", *, stop_on=None):
        res = GridWorld.equip(self, item, slot=slot, stop_on=stop_on)
        if slot == "hand":
            self.held = {"name": item, "count": self.items[item], **deepcopy(self.item_meta.get(item, {}))}
        return res

    def move_to(self, x=None, z=None, y=None, entity_id=None, rng=1, pos=None, timeout=None, *, stop_on=None):
        res = GridWorld.move_to(self, x=x, z=z, y=y, entity_id=entity_id, rng=rng, pos=pos, timeout=timeout, stop_on=stop_on)
        if self.on_move:
            self.on_move(self, res["pos"])
        return res

    def dig(self, pos, collect=True, *, tool=None, stop_on=None):
        self.calls.append(("dig", {"pos": list(pos)}))
        dug = self.blocks.pop(tuple(int(v) for v in pos), "air")
        if dug == "bee_nest" and collect and self.dig_grants_nest:
            self.items["bee_nest"] = self.items.get("bee_nest", 0) + 1
        elif dug == "amethyst_cluster":
            pick = (self.held or {}).get("name") if tool == "hand" else tool
            if tool in (None, "auto"):
                pick = "diamond_pickaxe" if self.items.get("diamond_pickaxe") else "stone_pickaxe"
            if collect and pick == "stone_pickaxe":
                self.items["amethyst_shard"] = self.items.get("amethyst_shard", 0) + 4
        elif dug not in ("air", "bee_nest") and collect:
            self.items[dug] = self.items.get(dug, 0) + 1
        return {"dug": dug}

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        if item.endswith("_planks"):
            wood = item.removesuffix("_planks")
            if wood == "bamboo":
                src, out_qty = "bamboo_block", 2
            else:
                src, out_qty = f"{wood}_log", 4
            if self.items.get(src, 0) < count:
                raise ApiError("missing_item", f"合成 {item} 缺少 {src}")
            self.items[src] -= count
            self.items[item] = self.items.get(item, 0) + out_qty * count
            return {"crafted": item, "count": out_qty * count}
        if item.endswith("_boat") or item == "bamboo_raft":
            planks = "bamboo_planks" if item == "bamboo_raft" else f"{item.removesuffix('_boat')}_planks"
            if self.items.get(planks, 0) < 5 * count:
                raise ApiError("missing_item", f"合成 {item} 缺少 {planks}")
            self.items[planks] -= 5 * count
            self.items[item] = self.items.get(item, 0) + count
            return {"crafted": item, "count": count}
        recipes = {
            "shears": ((("iron_ingot", 2),), 1),
            "wolf_armor": ((("armadillo_scute", 6),), 1),
            "spyglass": ((("copper_ingot", 2), ("amethyst_shard", 1)), 1),
        }
        if item not in recipes:
            raise ApiError("missing_recipe", f"未知测试配方 {item}")
        if item == "spyglass" and not self.find_blocks(types=["crafting_table"], radius=5, limit=1)["blocks"]:
            raise ApiError("need_crafting_table", "望远镜需要工作台")
        ings, out_qty = recipes[item]
        for ing, need in ings:
            if self.items.get(ing, 0) < need * count:
                raise ApiError("missing_item", f"合成 {item} 缺少 {ing}")
        for ing, need in ings:
            self.items[ing] -= need * count
        self.items[item] = self.items.get(item, 0) + out_qty * count
        return {"crafted": item, "count": out_qty * count}

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
        self.calls.append(("interact", {"pos": pos, "entity_id": entity_id, "item": item}))
        if item is not None:
            self._need(item)
        if pos is not None and item == "bucket" and self.blocks.get(tuple(int(v) for v in pos)) == "water":
            self.items["bucket"] -= 1
            self.items["water_bucket"] = self.items.get("water_bucket", 0) + 1
            return {"changed": True}
        if pos is not None and item == "axolotl_bucket":
            self.items["axolotl_bucket"] -= 1
            self.items["water_bucket"] = self.items.get("water_bucket", 0) + 1
            self.next_eid += 1
            self.entities.append({"id": self.next_eid, "name": "axolotl", "type": "animal", "pos": [pos[0] + 0.5, float(pos[1]), pos[2] + 0.5]})
            return {"changed": True}
        if pos is not None and item and item.endswith(("_boat", "_raft")):
            self.items[item] -= 1
            if self.spawn_boat:
                self.next_eid += 1
                self.entities.append({"id": self.next_eid, "name": "boat", "type": "other", "pos": [pos[0] + 0.5, pos[1] + 1.0, pos[2] + 0.5]})
            return {"changed": True}
        ent = next((e for e in self.entities if e["id"] == entity_id), None)
        if ent is None:
            return {"changed": False}
        if ent["name"] == "wolf":
            if item == "wolf_armor" and not ent.get("has_armor"):
                self.items["wolf_armor"] -= 1
                ent["has_armor"] = True
                return {"changed": True}
            if item == "shears" and ent.get("has_armor"):
                ent["has_armor"] = False
                self.items["wolf_armor"] = self.items.get("wolf_armor", 0) + 1
                return {"changed": True}
            if item == "armadillo_scute" and ent.get("has_armor"):
                if self.wolf_armor_full or ent.get("armor_damaged") is False:
                    return {"changed": False}
                self.items["armadillo_scute"] -= 1
                return {"changed": True}
            return {"changed": False}
        if ent["name"] == "allay" and item is not None:
            if not self.allay_accepts:
                return {"changed": False}
            self.items[item] -= 1
            ent["held"] = item
            return {"changed": True}
        if ent["name"] in ("boat", "raft") or ent["name"].endswith(("_boat", "_raft")):
            if self.boat_mounts:
                self.st["in_vehicle"] = True
                return {"changed": True, "mounted": True}
            return {"changed": False}
        if ent["name"] in ("tadpole", "axolotl") and item == "water_bucket":
            if ent["name"] == "tadpole" and not self.tadpole_catch_ok:
                return {"changed": False}
            bucket = f'{ent["name"]}_bucket'
            self.items["water_bucket"] -= 1
            self.items[bucket] = self.items.get(bucket, 0) + 1
            self.entities = [e for e in self.entities if e["id"] != entity_id]
            return {"changed": True}
        return {"changed": False}

    def drop(self, item, count=1, *, stop_on=None):
        self.calls.append(("drop", {"item": item, "count": count}))
        self._need(item)
        self.items[item] -= count
        self._pending_deliver = (item, count)
        self._deliver_polls = 0
        return {"dropped": item, "count": count}

    def dismount(self, *, stop_on=None):
        self.calls.append(("dismount", {}))
        self.st["in_vehicle"] = False
        return {"dismounted": True, "pos": list(self.st["pos"])}

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None):
        self.calls.append(("look", {"yaw": yaw, "pitch": pitch, "pos": pos, "entity_id": entity_id}))
        return {"ok": True}

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None):
        self.calls.append(("use_item", {"item": item, "target": target, "ms": ms}))
        self._need(item)
        if item == "spyglass":
            return {"ok": self.spyglass_ok, "item": item}
        self.items[item] -= 1
        return {"used": item, "target": target}

    def attack(self, entity_id, timeout_ms=20000, *, max_hits=None, interval_ms=None, stop_on=None):
        self.calls.append(("attack", {"entity_id": entity_id}))
        if self.kill_damage:
            self.st["health"] = max(0.0, float(self.st["health"]) - self.kill_damage)
        if self.attack_kills:
            self.entities = [e for e in self.entities if e["id"] != entity_id]
            return {"killed": True, "entity_id": entity_id}
        return {"killed": False, "entity_id": entity_id}

    def shoot(self, entity_id=None, pos=None, weapon="bow", charge_ms=1100, *, stop_on=None):
        self.calls.append(("shoot", {"entity_id": entity_id, "weapon": weapon}))
        self._need("arrow")
        self.items["arrow"] -= 1
        if entity_id is not None:
            self.entities = [e for e in self.entities if e["id"] != entity_id]
        return {"fired": True, "entity_id": entity_id}


class LandmarkNavigationTests(unittest.TestCase):
    def _route(self, *, blocks=None, hp=20):
        world = BiomeWorld(blocks=blocks if blocks is not None else _flat_floor(x1=100, z0=-2, z1=2), hp=hp)
        ex, state = world.session()
        memo_for(state).record_landmark("lush_caves", (96, 64, 0))
        return world, ex, state, goto_known_landmark_or_biome(ex, state, "lush_caves")

    def test_remote_landmark_reaches_anchor_in_bounded_dry_hops(self):
        blocks = _flat_floor(x1=100, z0=-2, z1=2)
        blocks.update({(x, 64, 0): "water" for x in range(20, 29)})
        world, ex, state, route = self._route(blocks=blocks)
        steps = drive(route, ex)
        self.assertGreaterEqual(len(steps), 4)
        self.assertEqual(len(steps), len(ex.acts))
        previous = [0.5, 64, 0.5]
        for step in steps:
            pos = step["pos"]
            distance = math.hypot(pos[0] - previous[0], pos[2] - previous[2])
            self.assertLessEqual(distance, 28)
            self.assertLessEqual(step["timeout"], 12)
            if step is not steps[-1]:
                self.assertGreaterEqual(distance, 20)
                self.assertEqual(world.get_block(tuple(map(math.floor, pos)))["name"], "air")
            previous = pos
        self.assertLessEqual(math.dist(state.pos, [96.5, 64, 0.5]), 4)

    def test_route_hands_back_control_before_next_move_on_new_danger(self):
        for change in (
            {"health": 16},
            {"health": 8},
            {"nearest_hostile": {"name": "creeper", "dist": 5}},
            {"dimension": "the_nether"},
            {"safety_intent": {"kind": "flee"}},
        ):
            with self.subTest(change=change):
                world, ex, state, route = self._route()
                if "safety_intent" in change:
                    world.on_move = lambda *_: state.set_safety_intent(change["safety_intent"])
                else:
                    world.on_move = lambda w, _: w.st.update(change)
                with self.assertRaises(Replan):
                    drive(route, ex)
                self.assertEqual(ex.acts, ["move_to"])

    def test_critical_hp_or_no_observed_dry_hop_prevents_departure(self):
        for kwargs in ({"hp": 6}, {"blocks": _flat_floor(x1=19)}):
            with self.subTest(kwargs=kwargs.keys()):
                _, ex, _, route = self._route(**kwargs)
                with self.assertRaises(Replan):
                    drive(route, ex)
                self.assertEqual(ex.acts, [])

    def test_two_false_arrivals_stop_without_repeating_the_same_hop(self):
        world, ex, state, route = self._route()
        start = list(state.pos)
        world.on_move = lambda w, _: w.st.update(pos=start)
        with self.assertRaisesRegex(Replan, "无进展"):
            drive(route, ex)
        moves = [move["pos"] for op, move in world.calls if op == "move_to"]
        self.assertEqual(len(moves), 2)
        self.assertNotEqual(moves[0], moves[1])
        self.assertEqual(state.pos, start)


class BuriedBiomeNavigationTests(unittest.TestCase):
    def _descend_until(self, world, target, stop_y, *, kind="deep_dark"):
        ex, state = world.session()
        route = [tuple(map(math.floor, state.pos))]
        excavation = BuriedTravel(ex, state, kind, state.st).excavate(route, target)
        try:
            drive(takewhile(lambda _: world.st["pos"][1] > stop_y, excavation), ex)
        finally:
            excavation.close()
        self.assertEqual(world.st["pos"][1], stop_y)

    def test_thin_snow_on_all_four_treads_allows_a_supported_first_step(self):
        class SnowWorld(BiomeWorld):
            def get_block(self, pos):
                block = super().get_block(pos)
                return {**block, "properties": {"layers": 1}} if block["name"] == "snow" else block

        blocks = _flat_floor(y=62)
        snow = {(1, 64, 0), (-1, 64, 0), (0, 64, 1), (0, 64, -1)}
        blocks.update(dict.fromkeys(snow, "snow"))
        world = SnowWorld(blocks=blocks, items={"stone_pickaxe": 1})
        self._descend_until(world, (0, 48, 0), 63)
        landing = tuple(map(math.floor, world.st["pos"]))
        self.assertIn((landing[0], 64, landing[2]), snow - world.blocks.keys())
        self.assertEqual(world.blocks[landing[0], 62, landing[2]], "stone")

    def test_fingerprint_scan_starts_only_within_fourteen_levels_of_target(self):
        target = (0, -30, 0)
        for start_y, stop_y, scan_levels in ((120, 110, []), (-15, -17, [-16])):
            with self.subTest(start_y=start_y):
                class ScanWorld(BiomeWorld):
                    def find_blocks(self, *args, **kwargs):
                        if kwargs.get("radius") == 10:
                            scan_levels_seen.append(self.st["pos"][1])
                        return super().find_blocks(*args, **kwargs)

                scan_levels_seen = []
                blocks = {(x, y, z): "stone"
                          for x in range(-3, 4) for y in range(stop_y - 1, start_y) for z in range(-3, 4)}
                world = ScanWorld(pos=(0.5, start_y, 0.5), blocks=blocks,
                                  items={"stone_pickaxe": 1, "cobblestone": 8})
                self._descend_until(world, target, stop_y)
                self.assertEqual(scan_levels_seen, scan_levels)

    def test_cave_breach_is_plugged_then_descent_switches_to_a_safe_column(self):
        for kind, count, expect_plug in (("deep_dark", 4, True), ("deep_dark", 3, False),
                                         ("trial_chambers", 4, False)):
            with self.subTest(kind=kind, count=count):
                blocks = _flat_floor(y=62)
                blocks[2, 63, 0] = "cave_air"
                world = BiomeWorld(blocks=blocks, items={"stone_pickaxe": 1, "cobblestone": count})
                self._descend_until(world, (0, 48, 0), 63, kind=kind)
                self.assertEqual(world.blocks.get((1, 63, 0)), "cobblestone" if expect_plug else None)
                self.assertEqual(tuple(map(math.floor, world.st["pos"])),
                                 (0, 63, 1) if expect_plug else (1, 63, 0))

    def test_avoid_vibration_reports_buried_cooldown_when_all_anchors_are_cooling(self):
        world = BiomeWorld(items={"stone_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        for cell in ((0, -30, 0), (10, -30, 0)):
            memo.record_landmark("deep_dark", cell)
            memo.mark_unreachable(cell, category="landmark", error_code="buried_route_blocked", cooldown_s=180)
        self.assertFalse(BiomeQuickAction(action="avoid_vibration").can_start(state))
        with self.assertRaisesRegex(BuriedRouteBlocked, "冷却") as failure:
            drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
        self.assertEqual(failure.exception.wake_on, "cooldown")
        self.assertEqual(failure.exception.missing_predicate, "buried_access:deep_dark")
        self.assertEqual(ex.acts, [])

    def test_shallow_biome_anchor_uses_supported_descent_even_within_eight_blocks(self):
        for kind in ("deep_dark", "lush_caves"):
            with self.subTest(kind=kind):
                blocks = {(x, y, z): "stone"
                          for x in range(-3, 4) for y in range(57, 64) for z in range(-3, 4)}
                world = BiomeWorld(blocks=blocks, items={"stone_pickaxe": 1})
                ex, state = world.session()
                memo_for(state).record_biome(kind, pos=(0, 58, 0))
                descent = goto_known_landmark_or_biome(ex, state, kind, allow_excavate=True)
                try:
                    drive(takewhile(lambda _: world.st["pos"][1] > 63, descent), ex)
                finally:
                    descent.close()
                x, y, z = map(math.floor, world.st["pos"])
                self.assertEqual(y, 63)
                self.assertEqual(world.blocks[x, y - 1, z], "stone")
                self.assertFalse(world.blocks.get((x, y, z)))

    def test_only_cave_anchors_use_one_block_depth_threshold(self):
        st = {"pos": [0.5, 64, 0.5]}
        for kind in ("lush_caves", "deep_dark", "amethyst_geode", "trial_chambers", "stronghold"):
            with self.subTest(kind=kind):
                self.assertTrue(is_buried(kind, st, (0, 52, 0)))
                cave = kind in ("lush_caves", "deep_dark", "amethyst_geode")
                self.assertEqual(is_buried(kind, st, (0, 53, 0)), cave)
                self.assertEqual(is_buried(kind, st, (0, 63, 0)), cave)
                self.assertFalse(is_buried(kind, st, (0, 64, 0)))

    def test_cave_scan_keeps_only_hits_less_than_twelve_blocks_above_or_below(self):
        st = {"pos": [0.5, 6, 0.5]}
        hits = [{"pos": [0, y, 0]} for y in (-6, -5, 17, 18, 30)]
        for kind in ("lush_caves", "deep_dark", "amethyst_geode"):
            with self.subTest(kind=kind):
                self.assertEqual(filter_buried_hits(st, kind, hits), hits[1:3])
        self.assertEqual(filter_buried_hits(st, "trial_chambers", hits), hits[1:])

    def test_underground_cave_anchor_above_without_local_connection_cools_without_moving(self):
        for kind, start_y, target_y in (("lush_caves", 6, 30), ("deep_dark", -20, -8)):
            with self.subTest(kind=kind):
                world = BiomeWorld(pos=(0.5, start_y, 0.5), blocks={(0, start_y + 2, 0): "stone"})
                ex, state = world.session()
                memo_for(state).record_landmark(kind, (9, target_y, 0))
                with self.assertRaisesRegex(EnvBlocked, "同层") as caught:
                    drive(goto_known_landmark_or_biome(ex, state, kind, allow_excavate=True), ex)
                self.assertEqual(caught.exception.wake_on, "cooldown")
                self.assertEqual(caught.exception.missing_predicate, f"buried_access:{kind}")
                self.assertEqual(ex.acts, [])

    def test_underground_same_layer_anchor_uses_a_dry_neighbor(self):
        world = BiomeWorld(
            pos=(0.5, 6, 0.5),
            blocks={**_flat_floor(x0=0, x1=10, z0=0, z1=0, y=5),
                    (0, 8, 0): "stone", (10, 6, 0): "sculk_catalyst"},
        )
        ex, state = world.session()
        memo_for(state).record_landmark("deep_dark", (10, 6, 0))
        moved = _run_gen(goto_known_landmark_or_biome(ex, state, "deep_dark"), ex)
        self.assertTrue(moved)
        self.assertEqual(state.pos, [9.5, 6, 0.5])

    def test_underground_cave_joins_recorded_shaft_at_current_level(self):
        route = [(x, 10 - x, 0) for x in range(5)]
        world = BiomeWorld(
            pos=(2.5, 8, 1.5),
            blocks={**{(x, y - 1, z): "stone" for x, y, z in route},
                    (2, 7, 1): "stone", (2, 10, 1): "stone"},
            items={"stone_pickaxe": 1},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        memo.record_landmark("lush_caves", (11, 6, 0))
        gen = goto_known_landmark_or_biome(ex, state, "lush_caves", allow_excavate=True)
        try:
            drive(takewhile(lambda _: state.pos[1] > 6, gen), ex)
        finally:
            gen.close()
        self.assertEqual([tuple(map(math.floor, move["pos"])) for op, move in world.calls if op == "move_to"],
                         route[2:])

    def test_skills_reach_the_dry_excavation_entry_instead_of_walking_to_depth(self):
        cases = (
            (CatchAquaticMob(target="axolotl", radius=64), "lush_caves", "lush_caves", 20, None),
            (CatchAquaticMob(target="axolotl"), "axolotl", "lush_caves", 20, None),
            (AssistAxolotlHunt(radius=64), "lush_caves", "lush_caves", 20, None),
            (KillNearSculkCatalyst(), "deep_dark", "deep_dark", -40, None),
            (BiomeQuickAction(action="avoid_vibration"), "deep_dark", "deep_dark", -40, None),
            (KillNearSculkCatalyst(), "deep_dark", "deep_dark", 48, "sculk_catalyst"),
            (BiomeQuickAction(action="avoid_vibration"), "deep_dark", "deep_dark", 48, "sculk_sensor"),
            (KillNearSculkCatalyst(), "deep_dark", "deep_dark", 58, "sculk_catalyst"),
            (BiomeQuickAction(action="avoid_vibration"), "deep_dark", "deep_dark", 58, "sculk_sensor"),
            (CatchAquaticMob(target="axolotl"), "lush_caves", "lush_caves", 58, None),
            (AssistAxolotlHunt(), "lush_caves", "lush_caves", 58, None),
        )
        for skill, tag, kind, depth, block in cases:
            with self.subTest(skill=skill.name, tag=tag, depth=depth):
                target = (6, depth, 0)
                # At radius 64 a deep entity is observable even before stepping underground.
                entities = [{"id": 1, "name": "axolotl", "type": "animal", "pos": [6.5, depth, 0.5]}] if tag == "lush_caves" else []
                world = BiomeWorld(
                    items={"stone_pickaxe": 1, "iron_sword": 1, "water_bucket": 1},
                    blocks={target: block} if block else None,
                    entities=entities,
                )
                ex, state = world.session()
                memo_for(state).record_landmark(tag, target)
                with (
                    patch.object(landmark_nav, "approach_buried_structure", wraps=landmark_nav.approach_buried_structure) as approach,
                    patch.object(BuriedTravel, "excavate", autospec=True, side_effect=Replan("stop at dry entry")) as dig,
                    self.assertRaisesRegex(Replan, "stop at dry entry"),
                ):
                    drive(skill, ex, state)
                approach.assert_called_once()
                self.assertEqual(approach.call_args.args[-2:], (kind, target))
                self.assertIs(approach.call_args.kwargs["excavate"], True)
                self.assertEqual(dig.call_args.args[1:], ([(6, 64, 0)], target))
                self.assertEqual(ex.acts, ["move_to"])

    def test_lush_caves_reuses_a_connected_mine_bottom_at_y20(self):
        route = [(x, 32 - x, 0) for x in range(13)]
        target = (16, 20, 0)
        world = BiomeWorld(
            pos=(0.5, 32, 0.5), blocks={(x, y - 1, z): "stone" for x, y, z in route},
            items={"stone_pickaxe": 1},
        )
        ex, state = world.session()
        memo = memo_for(state)
        memo.set_mine_shaft(route[0], lowest_pos=route[-1], route=route)
        memo.record_landmark("lush_caves", target)
        with (
            patch.object(BuriedTravel, "excavate", autospec=True, side_effect=Replan("stop at mine bottom")) as dig,
            self.assertRaisesRegex(Replan, "stop at mine bottom"),
        ):
            drive(goto_known_landmark_or_biome(ex, state, "lush_caves", allow_excavate=True), ex)
        self.assertEqual(dig.call_args.args[1:], (route, target))
        self.assertIs(dig.call_args.kwargs["underground"], True)
        self.assertEqual([tuple(map(math.floor, m["pos"])) for op, m in world.calls if op == "move_to"], route[1:])

    def test_geode_fingerprint_completes_a_supported_route_through_the_roof(self):
        target = (6, 50, 0)
        blocks = {(x, y, z): "stone"
                  for x in range(-2, 14) for y in range(49, 64) for z in range(-8, 9)}
        for x in range(4, 9):
            for z in range(-2, 3):
                blocks[(x, 49, z)] = "calcite"
                blocks[(x, 52, z)] = "smooth_basalt"
                blocks[(x, 50, z)] = blocks[(x, 51, z)] = "cave_air"
        blocks[target] = "amethyst_cluster"
        world = BiomeWorld(blocks=blocks, items={"stone_pickaxe": 1, "cobblestone": 8}, hp=11.9, time_of_day=14000)
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("amethyst_geode", target)

        drive(goto_known_landmark_or_biome(ex, state, "amethyst_geode", allow_excavate=True), ex)

        (anchor, route, complete), = memo.landmark_accesses("amethyst_geode")
        self.assertTrue(complete)
        self.assertEqual(anchor, target)
        self.assertIn("dig", ex.acts)
        self.assertLessEqual(route[-1][1], 52)
        self.assertEqual(world.blocks[target], "amethyst_cluster")

    def test_new_entries_require_both_opt_in_and_stone_or_better_pick(self):
        for picks, allow_excavate, expected in (
            ({"wooden_pickaxe": 1}, True, "石镐"),
            ({"stone_pickaxe": 1}, False, "尚未登记"),
        ):
            with self.subTest(picks=picks, allow_excavate=allow_excavate):
                ex, state = BiomeWorld(items=picks).session()
                memo_for(state).record_landmark("amethyst_geode", (6, 20, 0))
                with self.assertRaisesRegex(EnvBlocked, expected):
                    drive(goto_known_landmark_or_biome(
                        ex, state, "amethyst_geode", allow_excavate=allow_excavate,
                    ), ex)
                self.assertEqual(ex.acts, [])

    def test_strategy_accepts_a_safe_deep_anchor_within_horizontal_range(self):
        _, state = BiomeWorld(hp=14, items={"iron_sword": 1, "stone_pickaxe": 1}).session()
        memo = memo_for(state)
        memo.record_landmark("deep_dark", (8, -20, 0))
        self.assertEqual(side_target_confirmed_reachable(
            GOAL_MAP["kill_mob_near_sculk_catalyst"], state, state.st, memo,
        ), "")

    def test_surface_cave_gate_matches_skill_and_goal(self):
        cases = (
            ("kill_mob_near_sculk_catalyst", "deep_dark", "sculk_catalyst", KillNearSculkCatalyst()),
            ("avoid_vibration", "deep_dark", "sculk_sensor", BiomeQuickAction(action="avoid_vibration")),
            ("axolotl_in_a_bucket", "lush_caves", "axolotl", CatchAquaticMob(target="axolotl")),
        )
        for gid, cave, name, skill in cases:
            with self.subTest(goal=gid):
                local, anchor = (3, 64, 0), (8, 58, 0)
                deep = cave == "deep_dark"
                world = BiomeWorld(hp=13.9 if deep else 11, items={
                    "iron_sword": 1, "stone_pickaxe": 1, "water_bucket": 1,
                })
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark(cave, anchor)

                def check(blocked):
                    self.assertEqual(not skill.can_start(state), blocked)
                    self.assertEqual(bool(side_target_confirmed_reachable(GOAL_MAP[gid], state, state.st, memo)), blocked)

                check(True)
                if isinstance(skill, KillNearSculkCatalyst):
                    self.assertIn("14", skill.blocked(state))
                with self.assertRaisesRegex(Replan if deep else EnvBlocked, "至少 14"):
                    drive(skill, ex, state)
                self.assertEqual(ex.acts, [])

                state.set_status({**state.st, "health": 14})
                check(False)
                world.items.pop("stone_pickaxe")
                state.set_inventory(world.inventory())
                check(True)
                route = tuple((2 + step, 64 - step, 0) for step in range(7))
                memo.record_landmark(cave, anchor, meta={"access_route": route, "access_complete": True})
                check(False)
                travel = BuriedTravel(ex, state, cave, state.st, target=anchor, check_now=False)
                travel.blocked("入口暂不可用")
                check(True)
                travel.clear_backoff()

                hostile = {"name": "zombie", "dist": 7.9}
                state.set_status({**state.st, "nearest_hostile": hostile})
                check(True)
                if deep:
                    world.blocks[local] = name
                    world.st.update(health=14, nearest_hostile=hostile)
                    scan_blocks(ex, state, name)
                    check(False)  # Local sculk bypasses the excavation gate, not the surface HP floor.
                    world.st["health"] = 13.9
                    state.set_status(world.status())
                    check(True)
                    with self.assertRaisesRegex(Replan, "至少 14"):
                        drive(skill, ex, state)
                    self.assertEqual(ex.acts, [])
                else:
                    memo.record_objective_entities(state.world_scope(), [
                        {"id": 1, "name": name, "pos": [3.5, 64, 0.5]},
                    ])
                    state.set_status({**state.st, "health": 11, "nearest_hostile": None})
                    check(False)

    def test_covered_avoid_vibration_dispatches_without_a_surface_landmark(self):
        ex, state = BiomeWorld(items={"diamond": 1}, time_of_day=18000).session()
        origin = (0, 64, 0)
        state.set_sealed_shelter({
            "pos": origin, "kind": "mine", "cap": (0, 66, 0),
            "scope": state.world_scope(), "mine_cells": (origin,),
        })
        self.assertFalse(is_underground(state))
        skill = BiomeQuickAction(action="avoid_vibration")
        self.assertTrue(skill.can_start(state))
        self.assertEqual(side_target_confirmed_reachable(
            GOAL_MAP["avoid_vibration"], state, state.st, memo_for(state),
        ), "")
        with self.assertRaises(EnvBlocked) as caught:
            drive(skill, ex, state)
        self.assertEqual(caught.exception.missing_predicate, "deep_dark_near_mine")
        self.assertEqual(ex.acts, [])

    def test_safe_surface_avoid_vibration_uses_far_anchor_over_nearer_cooling_entry(self):
        anchor = (60, 44, 0)
        route = tuple((x, 64 - min(20, max(0, x - 10)), 0) for x in range(56))
        blocks = {(x, y - 1, z): "stone" for x, y, z in route}
        blocks.update({(x, 43, 0): "stone" for x in range(56, 60)})
        world = BiomeWorld(blocks={**blocks, anchor: "sculk_sensor"}, hp=14)
        ex, state = world.session()
        self.assertFalse(is_underground(state))
        memo = memo_for(state)
        memo.record_landmark("deep_dark", anchor, meta={"access_route": route, "access_complete": True})
        cooled = (4, 44, 0)
        memo.record_landmark("deep_dark", cooled)
        BuriedTravel(ex, state, "deep_dark", state.st, target=cooled, check_now=False).blocked(
            "入口暂不可用", route_failed=False,
        )

        world.st["nearest_hostile"] = {"name": "zombie", "dist": 7}
        with self.assertRaisesRegex(EnvBlocked, "8 格内无威胁"):
            drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
        self.assertEqual(ex.acts, [])
        world.st["nearest_hostile"] = None
        state.set_status(world.status())
        self.assertEqual(side_target_confirmed_reachable(GOAL_MAP["avoid_vibration"], state, state.st, memo), "")

        steps = drive(BiomeQuickAction(action="avoid_vibration"), ex, state)
        self.assertIn(anchor, memo.landmarks("sculk_sensor"))
        self.assertTrue(any(step.get("sneak") is True for step in steps))
        self.assertEqual(state.pos, [55.5, 44, 0.5])
        self.assertFalse(world.st["sneaking"])

    def test_underground_avoid_vibration_reaches_70_block_anchor_and_rescans(self):
        y = -20
        anchor = (70, y, 0)
        route = tuple((x, y, 0) for x in range(66))
        world = BiomeWorld(
            pos=(0.5, y, 0.5),
            blocks={**_flat_floor(x0=0, x1=70, z0=0, z1=0, y=y - 1), anchor: "sculk_sensor"},
        )
        ex, state = world.session()
        remember_underground(state)
        memo = memo_for(state)
        memo.record_landmark("deep_dark", anchor, meta={"access_route": route, "access_complete": True})
        for cooled in ((35, y, 0), (55, y, 0)):
            memo.record_landmark("deep_dark", cooled)
            BuriedTravel(ex, state, "deep_dark", state.st, target=cooled, check_now=False).blocked(
                "入口暂不可用", route_failed=False,
            )
        blocked = (25, y, 0)
        memo.record_landmark("deep_dark", blocked)
        memo.mark_unreachable(blocked, category="landmark", error_code="route_blocked", cooldown_s=90)

        with patch.object(deep_dark, "goto_known_landmark_or_biome", wraps=goto_known_landmark_or_biome) as nav:
            steps = drive(deep_dark.underground_trip(ex, state, deep_dark.AVOID_GOAL, radius=48), ex)

        self.assertEqual(nav.call_args.kwargs["max_distance"], 96)
        self.assertIn(anchor, memo.landmarks("sculk_sensor"))
        self.assertEqual([s["sneak"] for s in steps if "sneak" in s], [True])
        self.assertEqual(tuple(state.pos), (65.5, y, 0.5))
        self.assertFalse(world.st["sneaking"])

    def test_underground_avoid_vibration_skips_cooling_or_out_of_range_remote_anchor(self):
        for x, cooling in ((70, True), (97, False)):
            with self.subTest(x=x, cooling=cooling):
                y = -20
                ex, state = BiomeWorld(pos=(0.5, y, 0.5)).session()
                remember_underground(state)
                anchor = (x, y, 0)
                memo = memo_for(state)
                memo.record_landmark("deep_dark", anchor)
                if cooling:
                    BuriedTravel(ex, state, "deep_dark", state.st, target=anchor, check_now=False).blocked(
                        "入口暂不可用", route_failed=False,
                    )
                with self.assertRaises(EnvBlocked) as caught:
                    drive(deep_dark.underground_trip(ex, state, deep_dark.AVOID_GOAL, radius=48), ex)
                self.assertEqual(caught.exception.missing_predicate, "deep_dark_near_mine")
                self.assertEqual(ex.acts, [])

    def test_deep_dark_advance_sneaks_around_obstacle_and_retraces(self):
        y = -20
        target = (9, y, 0)
        for width in (1, 2, 3):
            with self.subTest(width=width):
                world = BiomeWorld(
                    pos=(0.5, y, 0.5),
                    blocks={
                        **_flat_floor(x0=0, x1=1, z0=0, z1=width, y=y - 1),
                        (0, y - 1, -1): "stone",  # Dry dead end on the other side.
                        (1, y, 0): "stone", (1, y + 1, 0): "stone",
                        **{(1, y, z): "water" for z in range(1, width)},
                        target: "sculk_sensor",
                    },
                )
                ex, state = world.session()
                trip = deep_dark._Trip(ex, state, mode=deep_dark.AVOID_GOAL, protected=(),
                                       cut_allowed=lambda: False, deadline=math.inf)
                postures = []
                world.on_move = lambda w, _: postures.append(w.st["sneaking"])
                if width == 3:
                    with self.assertRaises(deep_dark._NoRoute):
                        drive(trip.advance(trip.status(), target), ex)
                    self.assertEqual(ex.acts, [])
                    continue
                for _ in range(width + 1):
                    st, _, _ = trip.poll()
                    drive(trip.advance(st, target), ex)
                self.assertEqual(tuple(state.pos), (1.5, y, width + 0.5))
                drive(trip.retreat(), ex)
                outbound = [(0.5, y, z + 0.5) for z in range(1, width + 1)] + [(1.5, y, width + 0.5)]
                moves = [tuple(req["pos"]) for op, req in world.calls if op == "move_to"]
                self.assertEqual(moves, outbound + outbound[-2::-1] + [(0.5, y, 0.5)])
                self.assertEqual(postures, [True] * len(moves))

    def test_capture_at_eleven_hp_uses_fresh_live_axolotl_instead_of_cave_entry(self):
        world = BiomeWorld(hp=11, items={"water_bucket": 1}, entities=[
            {"id": 1, "name": "axolotl", "type": "animal", "pos": [1.5, 64.0, 0.5], "alive": False},
            {"id": 2, "name": "axolotl", "type": "animal", "pos": [2.5, 64.0, 0.5]},
        ])
        ex, state = world.session()
        memo_for(state).record_landmark("lush_caves", (8, 58, 0))
        skill = CatchAquaticMob(target="axolotl")
        self.assertFalse(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual([args["entity_id"] for op, args in world.calls if op == "interact"], [2])
        self.assertNotIn("dig", ex.acts)


class BiomeContractTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_contract_registry_verified_and_empty_bag_blocked(self):
        empty_ready = State()
        empty_ready.set_status({"ready": True, "alive": True, "health": 20, "pos": [0.5, 64.0, 0.5]})
        empty_ready.set_inventory({"items": []})
        for cls in _SKILLS:
            with self.subTest(skill=cls.name):
                self.assertEqual(contract_errors(cls), [])
                self.assertEqual(cls.verified, "live")
                self.assertIs(REGISTRY[cls.name], cls)
                self.assertTrue(cls.blocked(State()))
                self.assertTrue(cls.blocked(empty_ready))
                self.assertTrue(cls().verify_done(empty_ready))
        self.assertNotIn("lure_entity", REGISTRY)

    def test_carried_dried_ghast_is_a_local_overworld_goal_without_landmarks(self):
        goal = GOAL_MAP["place_dried_ghast_in_water"]
        entered = {"minecraft:story/enter_the_nether"}
        water = (2, 63, 0)
        world = BiomeWorld(blocks={water: "water"}, items={"dried_ghast": 1, "iron_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        self.assertTrue(goal_opportunity_available(goal, state, memo=memo))
        ranked = rank_actionable_goals(state, (goal,), completed_advs=entered, memo=memo)
        self.assertEqual([plan.step_goal.id for plan in ranked], [goal.id])
        candidates, _ = collect_objective_candidates(state, ledger=(goal,), completed_advs=entered)
        self.assertEqual([candidate.goal_id for candidate in candidates], [goal.id])
        skill = BiomeQuickAction(**ranked[0].step_goal.args_dict)
        self.assertEqual(skill.blocked(state), "")
        self.assertTrue(skill.can_start(state))
        drive(skill, ex, state)
        self.assertEqual(world.blocks[water], "dried_ghast")
        self.assertEqual(state.count("dried_ghast"), 0)

    def test_dried_ghast_only_waives_landmark_with_current_overworld_stock(self):
        goal = GOAL_MAP["place_dried_ghast_in_water"]
        for dimension, count, dirty in (
            ("overworld", 0, False), ("overworld", 1, True), ("nether", 1, False), ("the_end", 1, False),
        ):
            with self.subTest(dimension=dimension, count=count, dirty=dirty):
                state = State()
                state.set_status({"ready": True, "dimension": dimension, "pos": [0.5, 64.0, 0.5]})
                state.set_inventory({"items": [{"name": "dried_ghast", "count": count}]})
                if dirty:
                    state.invalidate_inventory()
                self.assertFalse(goal_opportunity_available(goal, state, memo=memo_for(state)))

        world = BiomeWorld()
        world.st["dimension"] = "the_nether"
        _, state = world.session()
        memo = memo_for(state)
        memo.record_biome("soul_sand_valley", pos=[0, 64, 0], dimension="the_nether")
        self.assertTrue(goal_opportunity_available(goal, state, memo=memo))

    def test_dried_ghast_in_offhand_opens_quick_action_with_empty_main_bag(self):
        state = State()
        state.set_status({"ready": True, "dimension": "overworld"})
        state.set_inventory({"items": [], "offhand": {"name": "dried_ghast", "count": 1, "slot": 45}})
        skill = BiomeQuickAction(action="dried_ghast")
        self.assertEqual(skill.blocked(state), "")
        self.assertTrue(skill.can_start(state))

    def test_dried_ghast_nether_alias_harvests_but_never_places_in_water(self):
        block = (2, 64, 0)
        world = BiomeWorld(blocks={block: "dried_ghast", (2, 63, 1): "water"})
        world.st["dimension"] = "nether"
        ex, state = world.session()
        drive(BiomeQuickAction(action="dried_ghast"), ex, state)
        self.assertEqual(state.count("dried_ghast"), 1)
        with self.assertRaises(EnvBlocked) as caught:
            drive(BiomeQuickAction(action="dried_ghast"), ex, state)
        self.assertEqual(caught.exception.missing_predicate, "dimension:overworld")
        self.assertNotIn("place", ex.acts)

    def test_biome_and_quick_block_approaches_keep_dig_reach_and_blocked_evidence(self):
        target = (8, 64, 3)
        for module in (t3_biomes, t4_quick_exploits):
            with self.subTest(module=module.__name__):
                world = GridWorld(blocks={target: "crafting_table"})
                ex, state = world.session()
                with self.assertRaises(EnvBlocked) as caught:
                    drive(module._approach_block(ex, state, target), ex)
                self.assertEqual(caught.exception.evidence(), {
                    "message": "目标方块 [8, 64, 3] 附近无安全可达站位",
                    "missing_predicate": "standable_approach",
                    "searched_volume": "目标附近 3 格",
                    "wake_on": "chunk_moved",
                })
                self.assertEqual(ex.acts, [])

                world.blocks[(5, 63, 0)] = "stone"
                ex, state = world.session()
                steps = drive(module._approach_block(ex, state, target), ex)
                self.assertEqual([s["pos"] for s in steps if s["op"] == "move_to"], [[5.5, 64.0, 0.5]])

                world.st["pos"] = [0.5, 64.0, 0.5]
                real_move = world.move_to

                def stop_one_cell_short(*args, pos, **kwargs):
                    return real_move(*args, pos=[4.5, 64.0, 0.5], **kwargs)

                with patch.object(world, "move_to", side_effect=stop_one_cell_short):
                    with self.assertRaisesRegex(Replan, "接近目标方块 .* 后仍超出眼距"):
                        drive(module._approach_block(ex, state, target), ex)

    def test_biome_and_quick_entity_approaches_keep_supported_stand_and_coordinate_fallback(self):
        entity = {"pos": [8.5, 66.0, 0.5]}
        for module in (t3_biomes, t4_quick_exploits):
            for blocks, expected in (
                ({(7, 63, 0): "stone"}, [7.5, 64.0, 0.5]),
                ({}, entity["pos"]),
            ):
                with self.subTest(module=module.__name__, blocks=blocks):
                    ex, state = GridWorld(blocks=blocks).session()
                    steps = drive(module._approach_ent(ex, state, entity), ex)
                    self.assertEqual([(s["op"], s["pos"]) for s in steps], [("move_to", expected)])

    def test_biome_entity_approach_uses_observed_hops_for_a_distant_target(self):
        world = BiomeWorld(blocks=_flat_floor(x0=0, x1=20, z0=-2, z1=2))
        ex, state = world.session()
        entity = {"pos": [18.5, 64, 0.5]}
        steps = drive(t3_biomes._approach_ent(ex, state, entity), ex)
        points = [s["pos"] for s in steps if s["op"] == "move_to"]
        self.assertGreater(len(points), 1)
        self.assertLessEqual(math.dist((0.5, 64, 0.5), points[0]), 10)
        self.assertLessEqual(t3_biomes.eye_to_point_dist(state.st, entity["pos"]), t3_biomes.ENTITY_EYE_REACH)

    def test_biome_entity_approach_does_not_direct_move_through_overhead_rock(self):
        blocks = {(0, 5, 0): "stone", (0, 8, 0): "stone", (0, 29, 0): "stone"}
        world = BiomeWorld(pos=(0.5, 6, 0.5), blocks=blocks)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(t3_biomes._approach_ent(ex, state, {"pos": [0.5, 30, 0.5]}), ex)
        self.assertEqual(ex.acts, [])

    def test_abort_cleans_up_active_posture(self):
        world = BiomeWorld(
            items={"spyglass": 1},
            entities=[{"id": 1, "name": "parrot", "type": "animal", "pos": [4.5, 65.0, 0.5]}],
        )
        world.st["sneaking"] = True
        ex, state = world.session()
        skill = SpyglassObserve(target="parrot")
        skill.step(ex, state)
        skill.abort()
        self.assertFalse(world.st["sneaking"])
        self.assertTrue(any(m == "posture" for m, _ in world.calls))


class LureEntityTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_lure_entity_approaches_and_guides_to_target(self):
        world = BiomeWorld(
            pos=(0.5, 64.0, 0.5),
            items={"wheat": 3},
            entities=[{"id": 10, "name": "goat", "type": "animal", "pos": [7.5, 64.0, 0.5]}],
        )

        def follow(w, new_pos):
            goat = w.entities[0]
            # 玩家移动后山羊向玩家拉近
            gx, gy, gz = goat["pos"]
            goat["pos"] = [gx + (new_pos[0] - gx) * 0.7, gy, gz + (new_pos[2] - gz) * 0.7]

        world.on_move = follow
        ex, state = world.session()
        ent = _run_gen(lure_entity(ex, state, ("goat",), "wheat", (-2.5, 64.0, 0.5)), ex)
        self.assertEqual(ent["id"], 10)
        self.assertLessEqual(math.dist(ent["pos"], (-2.5, 64.0, 0.5)), 4.5)
        self.assertEqual(ex.acts[0], "equip")
        self.assertIn("move_to", ex.acts)

    def test_lure_entity_missing_bait_or_entity(self):
        w1 = BiomeWorld(items={}, entities=[{"id": 1, "name": "goat", "type": "animal", "pos": [2.5, 64.0, 0.5]}])
        ex1, st1 = w1.session()
        with self.assertRaises(Replan):
            _run_gen(lure_entity(ex1, st1, ("goat",), "wheat", (0.5, 64.0, 0.5)), ex1)

        w2 = BiomeWorld(items={"wheat": 2}, entities=[])
        ex2, st2 = w2.session()
        with self.assertRaises(EnvBlocked):
            _run_gen(lure_entity(ex2, st2, ("goat",), "wheat", (0.5, 64.0, 0.5)), ex2)

    def test_lure_entity_lost_midway_raises_replan(self):
        world = BiomeWorld(
            items={"wheat": 2},
            entities=[{"id": 11, "name": "goat", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        world.on_move = lambda w, _: w.entities.clear()
        ex, state = world.session()
        with self.assertRaises(Replan):
            _run_gen(lure_entity(ex, state, ("goat",), "wheat", (-6.5, 64.0, 0.5)), ex)


class KillNearSculkCatalystTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_melee_kill_near_catalyst_happy_path(self):
        world = BiomeWorld(
            blocks={(4, 64, 0): "sculk_catalyst"},
            items={"iron_sword": 1},
            entities=[{"id": 21, "name": "zombie", "type": "hostile", "pos": [3.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        skill = KillNearSculkCatalyst()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertIn("attack", ex.acts)

    def test_ranged_kill_when_only_bow_and_arrow(self):
        world = BiomeWorld(
            blocks={(5, 64, 0): "sculk_catalyst"},
            items={"bow": 1, "arrow": 4},
            entities=[{"id": 22, "name": "zombie", "type": "hostile", "pos": [4.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        skill = KillNearSculkCatalyst()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertIn("shoot", ex.acts)

    def test_missing_catalyst_or_mob_out_of_8_blocks_and_hp_stoploss(self):
        w_no_cat = BiomeWorld(items={"iron_sword": 1}, entities=[{"id": 1, "name": "zombie", "type": "hostile", "pos": [2.5, 64.0, 0.5]}])
        ex1, st1 = w_no_cat.session()
        with self.assertRaises(EnvBlocked):
            drive(KillNearSculkCatalyst(), ex1, st1)

        w_far = BiomeWorld(
            blocks={(0, 64, 4): "sculk_catalyst"},
            items={"iron_sword": 1},
            entities=[{"id": 2, "name": "zombie", "type": "hostile", "pos": [0.5, 64.0, -8.0]}],
        )
        ex2, st2 = w_far.session()
        with self.assertRaises(EnvBlocked):
            drive(KillNearSculkCatalyst(), ex2, st2)

        w_low = BiomeWorld(hp=8.0, blocks={(2, 64, 0): "sculk_catalyst"}, items={"iron_sword": 1})
        _, st3 = w_low.session()
        self.assertTrue(KillNearSculkCatalyst.blocked(st3))


class AssistAxolotlHuntTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_eleven_hp_only_allows_the_local_entity_or_bucket(self):
        for local in ("entity", "bucket", "buried_entity", "buried_water", None):
            with self.subTest(local=local):
                bucket = local in ("bucket", "buried_water")
                world = BiomeWorld(hp=11, items={"iron_sword": 1, "stone_pickaxe": 1, "axolotl_bucket": int(bucket)})
                _, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("lush_caves", (8, 58, 0))
                if local in ("entity", "buried_entity"):
                    y = 64 if local == "entity" else 58
                    memo.record_objective_entities(state.world_scope(), [
                        {"id": 1, "name": "axolotl", "pos": [3.5, y, 0.5]},
                    ])
                if bucket:
                    memo.record_seen("water", "water", (3, 63 if local == "bucket" else 58, 0))
                self.assertEqual(bool(axolotl_hunt_blocked(state, state.st, memo)), local not in ("entity", "bucket"))

    def test_assist_hunt_happy_path_and_bucket_release(self):
        world = BiomeWorld(
            blocks={(2, 63, 0): "water"},
            items={"iron_sword": 1, "axolotl_bucket": 1},
            hp=11,
            entities=[{"id": 31, "name": "drowned", "type": "hostile", "pos": [3.5, 64.0, 0.5]}],
        )
        world.control_supported = True
        ex, state = world.session()
        memo_for(state).record_seen("water", "water", (2, 63, 0))
        memo_for(state).record_landmark("lush_caves", (8, 58, 0))
        skill = AssistAxolotlHunt()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertIn("interact", ex.acts)
        self.assertIn("attack", ex.acts)
        self.assertNotIn("control", ex.acts)

    def test_assist_hunt_enters_water_after_start_and_uses_direct_attack(self):
        world = BiomeWorld(
            items={"trident": 1},
            hp=11,
            entities=[
                {"id": 32, "name": "axolotl", "type": "animal", "pos": [2.5, 64.0, 0.5]},
                {"id": 33, "name": "squid", "type": "animal", "pos": [6.5, 64.0, 0.5]},
            ],
        )
        ex, state = world.session()
        memo_for(state).record_objective_entities(state.world_scope(), world.entities)
        world.on_move = lambda w, _: w.st.update(in_water=True, on_ground=False)
        skill = AssistAxolotlHunt()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertTrue(world.st["in_water"])
        self.assertIn("attack", ex.acts)

    def test_missing_axolotl_blocks_start_but_missing_prey_raises_env_blocked(self):
        w1 = BiomeWorld(items={"iron_sword": 1}, entities=[{"id": 1, "name": "cod", "type": "animal", "pos": [2.5, 64.0, 0.5]}])
        ex1, st1 = w1.session()
        with self.assertRaisesRegex(Replan, "没有已记录且未受阻的洞穴地标"):
            drive(AssistAxolotlHunt(), ex1, st1)
        self.assertEqual(ex1.acts, [])

        w2 = BiomeWorld(items={"iron_sword": 1}, entities=[{"id": 2, "name": "axolotl", "type": "animal", "pos": [2.5, 64.0, 0.5]}])
        ex2, st2 = w2.session()
        memo_for(st2).record_objective_entities(st2.world_scope(), w2.entities)
        with self.assertRaises(EnvBlocked) as failure:
            drive(AssistAxolotlHunt(), ex2, st2)
        self.assertEqual(failure.exception.missing_predicate, "visible_entity:aquatic_prey")

    def test_axolotl_hunt_and_capture_do_not_chase_an_upper_cave(self):
        for skill in (AssistAxolotlHunt(), CatchAquaticMob(target="axolotl")):
            with self.subTest(skill=skill.name):
                world = BiomeWorld(
                    pos=(0.5, 6, 0.5),
                    blocks={(0, 8, 0): "stone"},
                    items={"iron_sword": 1, "water_bucket": 1},
                    entities=[
                        {"id": 1, "name": "axolotl", "type": "animal", "pos": [0.5, 30, 0.5]},
                        {"id": 2, "name": "cod", "type": "animal", "pos": [0.5, 28, 0.5]},
                    ],
                )
                ex, state = world.session()
                memo_for(state).record_landmark("lush_caves", (0, 30, 0))
                with self.assertRaises(EnvBlocked) as caught:
                    drive(skill, ex, state)
                self.assertEqual(caught.exception.wake_on, "cooldown")
                self.assertEqual(caught.exception.missing_predicate, "buried_access:lush_caves")
                self.assertEqual(ex.acts, [])

    def test_assist_hunt_skips_closer_prey_above_and_below_the_player_layer(self):
        for outside_y in (-1, 13):
            with self.subTest(outside_y=outside_y):
                world = BiomeWorld(
                    pos=(0.5, 6, 0.5), blocks={(0, 5, 0): "stone"}, items={"trident": 1},
                    entities=[
                        {"id": 1, "name": "axolotl", "type": "animal", "pos": [2.5, 6.0, 0.5]},
                        {"id": 2, "name": "squid", "type": "animal", "pos": [2.5, outside_y, 0.5]},
                        {"id": 3, "name": "salmon", "type": "animal", "pos": [2.5, 6, 0.5]},
                    ],
                )
                ex, state = world.session()
                memo_for(state).record_objective_entities(state.world_scope(), world.entities)
                drive(AssistAxolotlHunt(), ex, state)
                self.assertEqual([args["entity_id"] for op, args in world.calls if op == "attack"], [3])
                self.assertNotIn("move_to", ex.acts)


class ManageWolfArmorTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_remove_and_repair_modes(self):
        w_rem = BiomeWorld(
            items={"shears": 1},
            entities=[{"id": 41, "name": "wolf", "type": "animal", "tamed": True, "has_armor": True, "pos": [2.5, 64.0, 0.5]}],
        )
        ex1, st1 = w_rem.session()
        self.assertFalse(ManageWolfArmor(mode="repair").can_start(st1))
        s_rem = ManageWolfArmor(mode="remove")
        self.assertTrue(s_rem.can_start(st1))
        drive(s_rem, ex1, st1)
        self.assertEqual(s_rem.verify_done(st1), "")
        self.assertEqual(st1.count("wolf_armor"), 1)

        w_rep = BiomeWorld(
            items={"armadillo_scute": 2},
            entities=[{"id": 42, "name": "wolf", "type": "animal", "tamed": True, "has_armor": True, "pos": [2.5, 64.0, 0.5]}],
        )
        ex2, st2 = w_rep.session()
        self.assertFalse(ManageWolfArmor(mode="remove").can_start(st2))
        s_rep = ManageWolfArmor(mode="repair")
        drive(s_rep, ex2, st2)
        self.assertEqual(s_rep.verify_done(st2), "")
        self.assertEqual(st2.count("armadillo_scute"), 1)

    def test_remove_auto_crafts_shears_and_equips_or_crafts_wolf_armor(self):
        # 1) 无剪刀但有 2 铁锭 -> 自动合剪刀再卸铠
        w_shears = BiomeWorld(
            items={"iron_ingot": 2},
            entities=[{"id": 44, "name": "wolf", "type": "animal", "tamed": True, "has_armor": True, "pos": [2.5, 64.0, 0.5]}],
        )
        ex1, st1 = w_shears.session()
        s1 = ManageWolfArmor(mode="remove")
        self.assertTrue(s1.can_start(st1))
        steps1 = drive(s1, ex1, st1)
        self.assertTrue(any(s["op"] == "craft" and s.get("item") == "shears" for s in steps1))
        self.assertEqual(st1.count("wolf_armor"), 1)
        self.assertEqual(s1.verify_done(st1), "")

        # 2) 狼未穿狼铠但背包有 wolf_armor -> 先穿再卸
        w_equip = BiomeWorld(
            items={"shears": 1, "wolf_armor": 1},
            entities=[{"id": 45, "name": "wolf", "type": "animal", "tamed": True, "has_armor": False, "pos": [2.5, 64.0, 0.5]}],
        )
        ex2, st2 = w_equip.session()
        s2 = ManageWolfArmor(mode="remove")
        steps2 = drive(s2, ex2, st2)
        inter_items = [s.get("item") for s in steps2 if s["op"] == "interact"]
        self.assertEqual(inter_items, ["wolf_armor", "shears"])
        self.assertEqual(st2.count("wolf_armor"), 1)
        self.assertEqual(s2.verify_done(st2), "")

        # 3) 无剪刀无狼铠但有 2 铁锭 + 6 犰狳鳞甲 -> 自动合剪刀 + 合狼铠 + 穿戴 + 卸下
        w_full = BiomeWorld(
            blocks={(2, 64, 0): "crafting_table"},
            items={"iron_ingot": 2, "armadillo_scute": 6},
            entities=[{"id": 46, "name": "wolf", "type": "animal", "tamed": True, "has_armor": False, "pos": [2.5, 64.0, 1.5]}],
        )
        ex3, st3 = w_full.session()
        s3 = ManageWolfArmor(mode="remove")
        steps3 = drive(s3, ex3, st3)
        crafted = [s.get("item") for s in steps3 if s["op"] == "craft"]
        self.assertEqual(crafted, ["shears", "wolf_armor"])
        self.assertEqual(st3.count("wolf_armor"), 1)
        self.assertEqual(s3.verify_done(st3), "")

    def test_repair_full_durability_or_unarmored_wolf_raises_env_blocked(self):
        # 1) 元数据明确满耐久 -> 前置即抛 EnvBlocked，不浪费交互
        w_meta_full = BiomeWorld(
            items={"armadillo_scute": 2},
            entities=[{"id": 47, "name": "wolf", "type": "animal", "tamed": True, "has_armor": True, "armor_durability": [64, 64], "pos": [2.5, 64.0, 0.5]}],
        )
        ex1, st1 = w_meta_full.session()
        with self.assertRaises(EnvBlocked) as ctx1:
            drive(ManageWolfArmor(mode="repair"), ex1, st1)
        self.assertEqual(ctx1.exception.missing_predicate, "wolf_armor:damaged")
        self.assertEqual(ex1.acts, [])

        # 2) 无耐久元数据但服务端因满耐久拒消费 -> 清晰转 EnvBlocked
        w_srv_full = BiomeWorld(
            items={"armadillo_scute": 2},
            entities=[{"id": 48, "name": "wolf", "type": "animal", "tamed": True, "has_armor": True, "pos": [2.5, 64.0, 0.5]}],
        )
        w_srv_full.wolf_armor_full = True
        ex2, st2 = w_srv_full.session()
        with self.assertRaises(EnvBlocked) as ctx2:
            drive(ManageWolfArmor(mode="repair"), ex2, st2)
        self.assertEqual(ctx2.exception.missing_predicate, "wolf_armor:damaged")

        # 3) 狼未穿戴狼铠执行 repair -> EnvBlocked
        w_unarmored = BiomeWorld(
            items={"armadillo_scute": 2},
            entities=[{"id": 49, "name": "wolf", "type": "animal", "tamed": True, "has_armor": False, "pos": [2.5, 64.0, 0.5]}],
        )
        ex3, st3 = w_unarmored.session()
        with self.assertRaises(EnvBlocked):
            drive(ManageWolfArmor(mode="repair"), ex3, st3)

    def test_unarmored_wolf_replan_and_missing_wolf_blocked(self):
        w1 = BiomeWorld(
            items={"shears": 1},
            entities=[{"id": 43, "name": "wolf", "type": "animal", "tamed": True, "has_armor": False, "pos": [2.5, 64.0, 0.5]}],
        )
        ex1, st1 = w1.session()
        with self.assertRaises(Replan):
            drive(ManageWolfArmor(mode="remove"), ex1, st1)

        w2 = BiomeWorld(items={"shears": 1}, entities=[])
        ex2, st2 = w2.session()
        with self.assertRaises(EnvBlocked):
            drive(ManageWolfArmor(mode="remove"), ex2, st2)


class AllayDeliverItemTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def _outpost(self, *args, blocks=None, **kwargs):
        floor = _flat_floor(x0=19, x1=42, z0=-2, z1=2, y=66)
        world = BiomeWorld(*args, blocks=floor | (blocks or {}), items={"cookie": 3}, **kwargs)
        ex, state = world.session()
        memo_for(state).record_landmark("pillager_outpost", (40, 68, 0))
        return world, ex, state

    def _fail_outpost(self, world, error):
        move = world.move_to

        def fail(*args, pos=None, **kwargs):
            if pos == [40.5, 68.0, 0.5] or (pos and kwargs.get("rng") == 0 and pos[0] >= 20):
                world.calls.append(("move_to", {"pos": pos}))
                raise error
            return move(*args, pos=pos, **kwargs)

        return patch.object(world, "move_to", side_effect=fail)

    def test_outpost_stall_blocks_same_approach_across_chunk_boundary(self):
        world, ex, state = self._outpost(pos=(15.5, 67, 0.5))
        with patch("mcagent.skills.allay_approach.monotonic", return_value=200) as clock:
            with self._fail_outpost(world, _EarlyMoveStall({"cause": "stop"})):
                with self.assertRaisesRegex(Replan, "stalled_early"):
                    drive(AllayDeliverItem(), ex, state)
            world.st["pos"][0] = 16.5
            state.set_status(world.status())
            clock.return_value = 319
            self.assertTrue(AllayDeliverItem.blocked(state))
            with self.assertRaises(Replan):
                drive(AllayDeliverItem(), ex, state)
            self.assertEqual(ex.acts, ["move_to"])
            clock.return_value = 320
            self.assertFalse(AllayDeliverItem.blocked(state))
            with self.assertRaises(EnvBlocked):
                drive(AllayDeliverItem(), ex, state)
            self.assertEqual(ex.acts, ["move_to", "move_to"])

    def test_path_not_found_does_not_block_another_approach(self):
        world, ex, state = self._outpost(pos=(23.5, 67, 0.5))
        with self._fail_outpost(world, ApiError("path_not_found", "No path to the goal!")):
            with self.assertRaises(Replan):
                drive(AllayDeliverItem(), ex, state)
        world.st["pos"] = [40.5, 68, 16.5]
        state.set_status(world.status())
        self.assertFalse(AllayDeliverItem.blocked(state))
        with self.assertRaises(EnvBlocked):
            drive(AllayDeliverItem(), ex, state)
        self.assertEqual(ex.acts, ["move_to", "move_to"])

    def test_newly_observed_allay_bypasses_outpost_pause(self):
        from mcagent.skills.allay_approach import observe_allay_approach

        world, ex, state = self._outpost()
        with patch("mcagent.skills.allay_approach.monotonic", return_value=200) as clock:
            with self._fail_outpost(world, ApiError("path_not_found", "No path")):
                with self.assertRaises(Replan):
                    drive(AllayDeliverItem(), ex, state)
            self.assertTrue(AllayDeliverItem.blocked(state))
            observe_allay_approach(ex, state)
            self.assertTrue(AllayDeliverItem.blocked(state))
            world.entities.append({"id": 53, "name": "allay", "type": "other", "pos": [2.5, 64.5, 0.5]})
            clock.return_value += 6
            observe_allay_approach(ex, state)
            self.assertFalse(AllayDeliverItem.blocked(state))
            skill = AllayDeliverItem()
            drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(ex.acts.count("move_to"), 1)
        self.assertIn("drop", ex.acts)
        self.assertEqual(state.count("cookie"), 2)

    def test_loop_cools_down_allay_after_route_failure_then_allows_new_approach(self):
        from mcagent.loop import CampaignPlanner, LoopConfig, MainLoop
        from mcagent.skills.base import _COOLDOWN

        class LoopWorld(BiomeWorld):
            def wait_ready(self, timeout=120):
                return self.status()

        world = LoopWorld(blocks=_flat_floor(x1=42, z0=-2, z1=2), items={"cookie": 3, "oak_log": 8})
        ex, state = world.session()
        memo_for(state).record_landmark("pillager_outpost", (40, 68, 0))
        goal = "allay_deliver_item_to_player"
        planner = CampaignPlanner(target_goal=goal)
        sleeps = []

        def run(max_steps):
            config = LoopConfig(target_goal=goal, max_steps=max_steps, idle_sleep_s=0, enable_monitor=False,
                                enable_roadside_scan=False, enable_mob_relog=False)
            return MainLoop(world, state, ex, planner, config=config, log=lambda *_: None, sleep=sleeps.append).run()

        with (
            patch.dict(_COOLDOWN, clear=True),
            patch("mcagent.skills.base.time.time", return_value=1000) as clock,
            patch("mcagent.skills.allay_approach.monotonic", side_effect=clock),
        ):
            with self._fail_outpost(world, ApiError("path_not_found", "No path")):
                self.assertEqual(run(2).skills_replan, 1)
                world.st["pos"] = [16.5, 64.0, 0.5]
                clock.return_value = 1029.5
                self.assertTrue(AllayDeliverItem().is_cooling(state))
                moves_before = ex.acts.count("move_to")
                self.assertEqual(run(1).skills_replan, 0)
                self.assertEqual(ex.acts.count("move_to"), moves_before)
                clock.return_value = 1030
                self.assertFalse(AllayDeliverItem().is_cooling(state))
                self.assertEqual(run(2).skills_replan, 1)
                self.assertTrue(AllayDeliverItem().is_cooling(state))
            clock.return_value = 1060
            world.entities.append({"id": 54, "name": "allay", "type": "other", "pos": [17.5, 64.5, 0.5]})
            run(6)
        self.assertEqual(sleeps, [0.5, 0.5])
        self.assertIn("drop", ex.acts)

    def test_interrupted_outpost_move_does_not_block_fresh_attempt(self):
        for code, extra in (
            ("interrupted", {"cause": "hurt", "inner_code": "path_not_found"}),
            ("interrupted", {"cause": "stop", "inner_code": "path_not_found"}),
            ("not_connected", {}),
        ):
            with self.subTest(code=code, extra=extra):
                world, ex, state = self._outpost()
                with self._fail_outpost(world, ApiError(code, "move interrupted", extra)):
                    with self.assertRaises(Replan):
                        drive(AllayDeliverItem(), ex, state)
                self.assertFalse(AllayDeliverItem.blocked(state))
                with self.assertRaises(EnvBlocked):
                    drive(AllayDeliverItem(), ex, state)
                self.assertEqual(ex.acts, ["move_to", "move_to", "move_to"])

    def test_confirmed_mine_failure_yields_before_recovery_and_surface_wakes(self):
        from mcagent.skills.allay_approach import observe_allay_approach

        roof = {(x, 70, z): "stone" for x in range(-2, 4) for z in range(-2, 3)}
        world, ex, state = self._outpost(pos=(0.5, 67, 0.5), blocks=roof)

        def exit_mine(executor, state, **kwargs):
            yield {"op": "move_to", "result": executor.move_to(pos=[1.5, 67, 0.5])}
            return False  # Merely moving within the mine does not count as reaching the surface.

        with self._fail_outpost(world, ApiError("path_not_found", "No path")):
            with patch("mcagent.skills.allay_approach.return_to_surface_from_mine", side_effect=exit_mine):
                with self.assertRaises(Replan):
                    drive(AllayDeliverItem(), ex, state)
        first, recovery = [params["pos"] for name, params in world.calls if name == "move_to"]
        self.assertTrue(20 <= first[0] - 0.5 <= 28)
        self.assertEqual(recovery, [1.5, 67, 0.5])
        self.assertTrue(AllayDeliverItem.blocked(state))
        world.st["pos"] = [1.5, 71, 0.5]
        state.set_status(world.status())
        observe_allay_approach(ex, state)
        self.assertFalse(AllayDeliverItem.blocked(state))
        with self.assertRaises(EnvBlocked):
            drive(AllayDeliverItem(), ex, state)
        self.assertEqual(ex.acts.count("move_to"), 4)

    def test_hand_drop_and_deliver_happy_path(self):
        world = BiomeWorld(
            items={"cookie": 3},
            entities=[{"id": 51, "name": "allay", "type": "other", "pos": [2.5, 64.5, 0.5]}],
        )
        ex, state = world.session()
        skill = AllayDeliverItem()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertIn("interact", ex.acts)
        self.assertIn("drop", ex.acts)
        self.assertEqual(state.count("cookie"), 2)

    def test_single_item_blocked_and_delivery_timeout_replan(self):
        w_one = BiomeWorld(items={"cookie": 1})
        _, st_one = w_one.session()
        self.assertTrue(AllayDeliverItem.blocked(st_one))

        w_slow = BiomeWorld(
            items={"cookie": 3},
            entities=[{"id": 52, "name": "allay", "type": "other", "pos": [2.5, 64.5, 0.5]}],
        )
        w_slow.allay_deliver_after = -1  # 永不归还
        ex, state = w_slow.session()
        with self.assertRaises(Replan):
            drive(AllayDeliverItem(), ex, state)


class BoatWithGoatTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_place_lure_board_and_dismount_happy_path(self):
        world = BiomeWorld(
            items={"oak_boat": 1, "wheat": 2},
            entities=[{"id": 61, "name": "goat", "type": "animal", "pos": [3.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        skill = BoatWithGoat()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertIn("dismount", ex.acts)
        self.assertFalse(world.st["in_vehicle"])

    def test_clears_thin_snow_before_placing_away_from_a_high_blocker(self):
        class SnowWorld(BiomeWorld):
            def get_block(self, pos):
                block = super().get_block(pos)
                if block["name"] == "snow":
                    block["properties"] = {"layers": "1"}
                return block

        wall = (3, 65, 0)
        cover = _flat_floor(x0=-1, x1=7, z0=-4, z1=4, y=64, block="snow")
        world = SnowWorld(
            blocks={**cover, wall: "stone"},
            items={"spruce_boat": 1},
            entities=[{"id": 61, "name": "goat", "pos": [3.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        steps = drive(BoatWithGoat(), ex, state)
        floor_place = next(s for s in steps if s["op"] == "interact" and s.get("item") == "spruce_boat")
        x, y, z = floor_place["pos"]
        self.assertGreater(max(abs(x - wall[0]), abs(z - wall[2])), 1)
        dig = next(s for s in steps if s["op"] == "dig")
        self.assertEqual(tuple(dig["pos"]), (x, y + 1, z))
        self.assertLess(steps.index(dig), steps.index(floor_place))
        self.assertEqual(world.get_block((x, y + 1, z))["name"], "air")
        self.assertEqual(state.count("snow"), 0)

    def test_unchanged_placement_retries_other_cell_before_luring_or_boarding(self):
        class RejectedSiteWorld(BiomeWorld):
            def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
                if pos is not None and item == "spruce_boat" and not any(
                    op == "interact" for op, _ in self.calls
                ):
                    self.calls.append(("interact", {"pos": pos, "item": item}))
                    self.entities.append({"id": 88, "name": "oak_boat", "pos": [0.5, 64.0, 2.5]})
                    return {"changed": False}
                return super().interact(pos, entity_id, item, stop_on=stop_on)

        world = RejectedSiteWorld(
            items={"spruce_boat": 1, "wheat": 1},
            entities=[{"id": 61, "name": "goat", "pos": [3.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        skill = BoatWithGoat()
        steps = drive(skill, ex, state)
        actions = [s for s in steps if s["op"] in ("interact", "equip", "dismount")]
        first, second, lure, board, dismount = actions
        self.assertEqual([s["op"] for s in actions],
                         ["interact", "interact", "equip", "interact", "dismount"])
        self.assertNotEqual(first["pos"], second["pos"])
        self.assertEqual(lure["item"], "wheat")
        self.assertEqual(board["entity_id"], world.next_eid)
        self.assertEqual(skill.verify_done(state), "")

    def test_negative_ack_with_placement_evidence_does_not_place_another_boat(self):
        class NegativeAckWorld(BiomeWorld):
            def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None):
                receipt = super().interact(pos, entity_id, item, stop_on=stop_on)
                return {"changed": False} if item == "spruce_boat" else receipt

        for spawn_boat in (True, False):
            with self.subTest(spawn_boat=spawn_boat):
                world = NegativeAckWorld(
                    items={"spruce_boat": 2},
                    entities=[{"id": 61, "name": "goat", "pos": [3.5, 64.0, 0.5]}],
                )
                world.spawn_boat = spawn_boat
                ex, state = world.session()
                skill = BoatWithGoat()
                if spawn_boat:
                    drive(skill, ex, state)
                    self.assertEqual(skill.verify_done(state), "")
                else:
                    with self.assertRaisesRegex(Replan, "未扫描到船实体"):
                        drive(skill, ex, state)
                self.assertEqual(world.items["spruce_boat"], 1)

    def test_auto_crafts_boat_from_five_planks_and_from_two_logs(self):
        # 1) 5 同色木板直合木船（1.21 无需木铲）
        w_planks = BiomeWorld(
            blocks={(2, 64, 0): "crafting_table"},
            items={"spruce_planks": 5},
            entities=[{"id": 64, "name": "goat", "type": "animal", "pos": [3.5, 64.0, 1.5]}],
        )
        ex1, st1 = w_planks.session()
        self.assertEqual(BoatWithGoat.blocked(st1), "")
        s1 = BoatWithGoat()
        steps1 = drive(s1, ex1, st1)
        self.assertTrue(any(s["op"] == "craft" and s.get("item") == "spruce_boat" for s in steps1))
        self.assertEqual(s1.verify_done(st1), "")
        self.assertFalse(w_planks.st["in_vehicle"])

        # 2) 2 原木 + 背包工作台 -> 先合木板再放工作台合木船再同乘下船
        w_logs = BiomeWorld(
            items={"oak_log": 2, "crafting_table": 1},
            entities=[{"id": 65, "name": "goat", "type": "animal", "pos": [3.5, 64.0, 1.5]}],
        )
        ex2, st2 = w_logs.session()
        self.assertEqual(BoatWithGoat.blocked(st2), "")
        s2 = BoatWithGoat()
        steps2 = drive(s2, ex2, st2)
        crafted = [s.get("item") for s in steps2 if s["op"] == "craft"]
        self.assertEqual(crafted, ["oak_planks", "oak_planks", "oak_boat"])
        placed = next(s for s in steps2 if s["op"] == "place" and s.get("item") == "crafting_table")
        self.assertEqual(w_logs.blocks[tuple(placed["result"]["pos"])], "crafting_table")
        self.assertFalse(any(s["op"] == "dig" and s.get("reason") == "reclaim_station" for s in steps2))
        self.assertEqual(s2.verify_done(st2), "")
        self.assertFalse(w_logs.st["in_vehicle"])

    def test_abort_while_mounted_dismounts_cleanly(self):
        world = BiomeWorld(
            items={"bamboo_raft": 1},
            entities=[{"id": 62, "name": "goat", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        skill = BoatWithGoat()
        for _ in range(10):
            if skill.step(ex, state):
                break
            if world.st["in_vehicle"]:
                skill.abort()
                break
        self.assertFalse(world.st["in_vehicle"])
        self.assertTrue(any(m == "dismount" for m, _ in world.calls))

    def test_missing_goat_env_blocked_and_no_boat_entity_replan(self):
        w1 = BiomeWorld(items={"oak_boat": 1}, entities=[])
        ex1, st1 = w1.session()
        with self.assertRaises(EnvBlocked):
            drive(BoatWithGoat(), ex1, st1)

        w2 = BiomeWorld(items={"oak_boat": 1}, entities=[{"id": 63, "name": "goat", "type": "animal", "pos": [2.5, 64.0, 0.5]}])
        w2.spawn_boat = False
        ex2, st2 = w2.session()
        with self.assertRaises(Replan):
            drive(BoatWithGoat(), ex2, st2)


class SilkTouchBeeNestTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_silk_touch_detection_formats(self):
        # 无精准采集被拦截
        w_no = BiomeWorld(items={"diamond_axe": 1}, item_meta={"diamond_axe": {"enchantments": [{"name": "fortune", "level": 3}]}})
        _, st_no = w_no.session()
        self.assertTrue(SilkTouchBeeNest.blocked(st_no))

        # 附魔书（stored_enchantments 或 enchantments）不得被误判为精准采集工具
        w_book = BiomeWorld(
            items={"enchanted_book": 1},
            item_meta={"enchanted_book": {"components": {"minecraft:stored_enchantments": {"levels": {"minecraft:silk_touch": 1}}}}},
        )
        _, st_book = w_book.session()
        self.assertTrue(SilkTouchBeeNest.blocked(st_book))

        # enchantments 列表格式
        w_e = BiomeWorld(items={"diamond_axe": 1}, item_meta={"diamond_axe": {"enchantments": [{"name": "silk_touch", "level": 1}]}})
        _, st_e = w_e.session()
        self.assertEqual(SilkTouchBeeNest.blocked(st_e), "")

        # components 嵌套格式
        w_c = BiomeWorld(
            items={"iron_pickaxe": 1},
            item_meta={"iron_pickaxe": {"components": {"minecraft:enchantments": {"levels": {"minecraft:silk_touch": 1}}}}},
        )
        _, st_c = w_c.session()
        self.assertEqual(SilkTouchBeeNest.blocked(st_c), "")

    def test_remote_bee_nest_anchor_respects_daytime_and_nighttime_protection(self):
        meta = {"diamond_axe": {"enchantments": [{"name": "silk_touch", "level": 1}]}}
        blocks = _flat_floor(x0=0, x1=68, z0=-5, z1=5)
        blocks[(62, 65, 0)] = "bee_nest"
        # 白天无雨无蜂：导航至 bee_nest 锚点后仍严格遵守归巢保护，不挖蜂巢
        w_day = BiomeWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, items={"diamond_axe": 1}, item_meta=meta, time_of_day=6000)
        ex1, st1 = w_day.session()
        memo_for(st1).record_landmark("bee_nest", [60, 64, 0], dimension="overworld")
        with self.assertRaises(EnvBlocked) as ctx:
            drive(SilkTouchBeeNest(radius=16), ex1, st1)
        self.assertEqual(ctx.exception.wake_on, "night")
        self.assertIn("move_to", ex1.acts)
        self.assertNotIn("dig", ex1.acts)

        # 夜间：导航至 bee_nest 锚点后安全精准采集成功
        w_night = BiomeWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, items={"diamond_axe": 1}, item_meta=meta, time_of_day=15000)
        ex2, st2 = w_night.session()
        memo_for(st2).record_landmark("bee_nest", [60, 64, 0], dimension="overworld")
        s2 = SilkTouchBeeNest(radius=16)
        drive(s2, ex2, st2)
        self.assertEqual(s2.verify_done(st2), "")
        self.assertEqual(st2.count("bee_nest"), 1)

    def test_night_harvest_with_campfire_and_daytime_conservative_block(self):
        meta = {"diamond_axe": {"enchantments": [{"name": "silk_touch", "level": 1}]}}
        # 夜间 + 营火 -> 先放营火再精准采集
        w_night = BiomeWorld(
            blocks={(2, 65, 0): "bee_nest"},
            items={"diamond_axe": 1, "campfire": 1},
            item_meta=meta,
            time_of_day=15000,
        )
        ex1, st1 = w_night.session()
        skill = SilkTouchBeeNest()
        drive(skill, ex1, st1)
        self.assertEqual(skill.verify_done(st1), "")
        self.assertIn("place", ex1.acts)
        self.assertIn("dig", ex1.acts)
        self.assertEqual(st1.count("bee_nest"), 1)

        # 白天且无雨且无蜜蜂 -> 保守 EnvBlocked(wake_on="night")
        w_day = BiomeWorld(blocks={(2, 65, 0): "bee_nest"}, items={"diamond_axe": 1}, item_meta=meta, time_of_day=6000)
        ex2, st2 = w_day.session()
        with self.assertRaises(EnvBlocked) as ctx:
            drive(SilkTouchBeeNest(), ex2, st2)
        self.assertEqual(ctx.exception.wake_on, "night")

        # 白天但有蜜蜂活动 -> 允许保守采集
        w_bee = BiomeWorld(
            blocks={(2, 65, 0): "bee_nest"},
            items={"diamond_axe": 1},
            item_meta=meta,
            entities=[{"id": 71, "name": "bee", "type": "animal", "pos": [3.0, 65.5, 0.5]}],
            time_of_day=6000,
        )
        ex3, st3 = w_bee.session()
        s3 = SilkTouchBeeNest()
        drive(s3, ex3, st3)
        self.assertEqual(s3.verify_done(st3), "")

        # 雨天无营火也能正常精准采集；挖完未收到蜂巢则抛 Replan
        w_rain = BiomeWorld(blocks={(2, 65, 0): "bee_nest"}, items={"diamond_axe": 1}, item_meta=meta, time_of_day=6000, is_raining=True)
        ex4, st4 = w_rain.session()
        s4 = SilkTouchBeeNest()
        drive(s4, ex4, st4)
        self.assertEqual(s4.verify_done(st4), "")

        w_nodrop = BiomeWorld(blocks={(2, 65, 0): "bee_nest"}, items={"diamond_axe": 1}, item_meta=meta, time_of_day=15000)
        w_nodrop.dig_grants_nest = False
        ex5, st5 = w_nodrop.session()
        with self.assertRaises(Replan):
            drive(SilkTouchBeeNest(), ex5, st5)


class CatchTadpoleTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_catch_tadpole_happy_path_and_errors(self):
        world = BiomeWorld(
            items={"water_bucket": 1},
            entities=[{"id": 81, "name": "tadpole", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        skill = CatchTadpole()
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(state.count("tadpole_bucket"), 1)

        w_none = BiomeWorld(items={"water_bucket": 1}, entities=[])
        ex_none, st_none = w_none.session()
        with self.assertRaises(EnvBlocked):
            drive(CatchTadpole(), ex_none, st_none)

        w_fail = BiomeWorld(
            items={"water_bucket": 1},
            entities=[{"id": 82, "name": "tadpole", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        w_fail.tadpole_catch_ok = False
        ex2, st2 = w_fail.session()
        with self.assertRaises(Replan):
            drive(CatchTadpole(), ex2, st2)

    def test_empty_bucket_fills_water_from_nearby_source_then_catches_tadpole(self):
        world = BiomeWorld(
            blocks={(2, 63, 0): "water"},
            items={"bucket": 1},
            entities=[{"id": 83, "name": "tadpole", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        ex, state = world.session()
        self.assertEqual(CatchTadpole.blocked(state), "")
        skill = CatchTadpole()
        steps = drive(skill, ex, state)
        inter_items = [s.get("item") for s in steps if s["op"] == "interact"]
        self.assertEqual(inter_items, ["bucket", "water_bucket"])
        self.assertEqual(state.count("tadpole_bucket"), 1)
        self.assertEqual(skill.verify_done(state), "")

        # 无水源时抛 EnvBlocked
        w_dry = BiomeWorld(
            items={"bucket": 1},
            entities=[{"id": 84, "name": "tadpole", "type": "animal", "pos": [2.5, 64.0, 0.5]}],
        )
        ex_dry, st_dry = w_dry.session()
        with self.assertRaises(EnvBlocked) as ctx:
            drive(CatchTadpole(), ex_dry, st_dry)
        self.assertEqual(ctx.exception.missing_predicate, "visible_block:water")


class SpyglassObserveTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_buried_health_floor_allows_eleven_but_preserves_damage_guard(self):
        ex, state = BiomeWorld(hp=11.9).session()
        trial = BuriedTravel(ex, state, "trial_chambers", state.st)
        self.assertEqual(trial.check(state.st), (0, 64, 0))
        travel = BuriedTravel(ex, state, "amethyst_geode", state.st, min_hp=10.0)
        self.assertEqual(travel.check(state.st), (0, 64, 0))
        with self.assertRaisesRegex(EnvBlocked, "受伤状态不安全"):
            travel.check({**state.st, "health": 11.0})

    def test_prepare_applies_geode_safety_and_anchor_backoff_before_dispatch(self):
        anchor = (6, 35, 0)
        world = BiomeWorld(pos=(0.5, 52, 0.5), items={"copper_ingot": 2, "stone_pickaxe": 1}, hp=8)
        ex, state = world.session()
        memo_for(state).record_landmark("amethyst_geode", anchor)
        for health, hostile_dist in ((8.0, 18.2), (9.9, 18.2), (11.9, 7.9)):
            with self.subTest(health=health, hostile_dist=hostile_dist):
                state.set_status({**world.status(), "health": health,
                                  "nearest_hostile": {"name": "creeper", "dist": hostile_dist}})
                self.assertTrue(SpyglassObserve.blocked(state))
                self.assertFalse(SpyglassObserve.preparation_opportunity(state))
        state.set_status({**world.status(), "health": 11.9, "nearest_hostile": {"name": "creeper", "dist": 18.2}})
        self.assertEqual(SpyglassObserve.blocked(state), "")
        self.assertTrue(SpyglassObserve.preparation_opportunity(state))

        with patch("mcagent.skills.buried_landmark.time") as clock:
            clock.monotonic.return_value = 1000
            travel = BuriedTravel(ex, state, "amethyst_geode", state.st, target=anchor, min_hp=10.0)
            self.assertEqual(travel.blocked("入口受阻").retry_after_s, 90)
            self.assertIn("冷却", SpyglassObserve.blocked(state))
            self.assertFalse(SpyglassObserve.preparation_opportunity(state))
            clock.monotonic.return_value = 1090
            self.assertEqual(SpyglassObserve.blocked(state), "")
            self.assertEqual(travel.blocked("入口再度受阻").retry_after_s, 600)
            clock.monotonic.return_value = 1689
            self.assertIn("冷却", SpyglassObserve.blocked(state))
            state.set_inventory({"items": [{"name": "copper_ingot", "count": 2},
                                           {"name": "amethyst_shard", "count": 1}]})
            self.assertEqual(SpyglassObserve.blocked(state), "")
            state.set_inventory(world.inventory())
            clock.monotonic.return_value = 1690
            self.assertEqual(SpyglassObserve.blocked(state), "")

    def test_prepare_rejects_excess_depth_and_combined_route_before_any_action(self):
        for anchor in ((20, -1, 0), (0, 24, 0), (17, 25, 0)):
            with self.subTest(anchor=anchor):
                world = BiomeWorld(pos=(0.5, 49, 0.5), items={"copper_ingot": 2, "stone_pickaxe": 1}, hp=14.3)
                ex, state = world.session()
                memo_for(state).record_landmark("amethyst_geode", anchor)

                self.assertFalse(SpyglassObserve.preparation_opportunity(state))
                self.assertTrue(SpyglassObserve.blocked(state))
                with self.assertRaises(Replan):
                    drive(SpyglassObserve(target="prepare"), ex, state)
                self.assertEqual(ex.acts, [])

    def test_prepare_at_y52_harvests_near_cluster_without_following_deep_anchor(self):
        cluster = (1, 53, 0)
        world = BiomeWorld(
            pos=(0.5, 52, 0.5), hp=11.9,
            blocks={**_flat_floor(y=51), cluster: "amethyst_cluster", (0, 52, 2): "crafting_table"},
            items={"copper_ingot": 2, "stone_pickaxe": 1},
        )
        ex, state = world.session()
        memo_for(state).record_landmark("amethyst_geode", (6, -1, 0))
        scan_blocks(ex, state, "amethyst_cluster", radius=4)

        self.assertTrue(SpyglassObserve.preparation_opportunity(state))
        steps = drive(SpyglassObserve(target="prepare"), ex, state)
        self.assertEqual([s["pos"] for s in steps if s["op"] == "dig"], [list(cluster)])
        self.assertNotIn("move_to", ex.acts)
        self.assertEqual(state.count("spyglass"), 1)

    def test_prepare_caps_excavation_time_and_cools_only_the_eligible_anchor(self):
        anchor, too_deep = (17, 29, 0), (0, 26, 0)
        blocks = {(x, y, z): "stone" for x in range(-2, 3) for y in range(49, 52) for z in range(-2, 3)}
        world = BiomeWorld(pos=(0.5, 52, 0.5), blocks=blocks, items={"copper_ingot": 2, "stone_pickaxe": 1})
        ex, state = world.session()
        memo = memo_for(state)
        memo.record_landmark("amethyst_geode", too_deep)
        memo.record_landmark("amethyst_geode", anchor)
        self.assertTrue(SpyglassObserve.preparation_opportunity(state))
        with patch("mcagent.skills.buried_landmark.time") as clock:
            clock.monotonic.side_effect = lambda: 1046 if "dig" in ex.acts else 1000
            with self.assertRaises(EnvBlocked) as ctx:
                drive(SpyglassObserve(target="prepare"), ex, state)
            self.assertFalse(SpyglassObserve.preparation_opportunity(state))
        self.assertEqual(ex.acts, ["equip", "dig"])
        self.assertEqual(ctx.exception.missing_predicate, "buried_access:amethyst_geode")
        self.assertIn(str(anchor), ctx.exception.searched_volume)
        self.assertEqual(ctx.exception.retry_after_s, 600)

    def test_deep_geode_excavation_cannot_start_with_stone_pick(self):
        target = (0, 20, 0)
        world = BiomeWorld(pos=(0.5, 52, 0.5), blocks=_flat_floor(y=51), items={"stone_pickaxe": 1})
        ex, state = world.session()
        memo_for(state).record_landmark("amethyst_geode", target)
        with self.assertRaisesRegex(EnvBlocked, "铁级镐"):
            drive(goto_known_landmark_or_biome(ex, state, "amethyst_geode", allow_excavate=True), ex)
        self.assertEqual(ex.acts, [])

    def test_observe_parrot_and_ghast(self):
        for target in ("parrot", "ghast"):
            with self.subTest(target=target):
                world = BiomeWorld(
                    items={"spyglass": 1},
                    entities=[{"id": 91, "name": target, "type": "animal", "pos": [6.5, 66.5, 0.5]}],
                )
                ex, state = world.session()
                skill = SpyglassObserve(target=target)
                steps = drive(skill, ex, state)
                self.assertEqual(skill.verify_done(state), "")
                ops = [s["op"] for s in steps if s]
                self.assertEqual(ops, ["look", "use_item"])
                self.assertEqual(skill.goal, f"t3:spyglass_{target}")

    def test_auto_crafts_spyglass_from_copper_and_amethyst_then_observes_parrot(self):
        world = BiomeWorld(
            blocks={(2, 64, 0): "crafting_table"},
            items={"copper_ingot": 2, "amethyst_shard": 1},
            entities=[{"id": 93, "name": "parrot", "type": "animal", "pos": [6.5, 66.5, 0.5]}],
        )
        ex, state = world.session()
        self.assertEqual(SpyglassObserve.blocked(state), "")
        skill = SpyglassObserve(target="parrot")
        steps = drive(skill, ex, state)
        self.assertTrue(any(s["op"] == "craft" and s.get("item") == "spyglass" for s in steps))
        self.assertEqual(state.count("spyglass"), 1)
        self.assertEqual(skill.verify_done(state), "")

    def test_mines_one_mature_cluster_then_crafts_and_observes_parrot(self):
        recipe = RECIPES["spyglass"]
        self.assertTrue(recipe.requires_table)
        self.assertEqual(dict(recipe.ingredients), {"copper_ingot": 2, "amethyst_shard": 1})
        cluster, budding = (1, 21, 0), (2, 21, 0)
        world = BiomeWorld(
            pos=(0.5, 20.0, 0.5),
            blocks={**_flat_floor(y=19), cluster: "amethyst_cluster", budding: "budding_amethyst",
                    (0, 20, 2): "crafting_table"},
            items={"copper_ingot": 2, "stone_pickaxe": 1, "diamond_pickaxe": 1},
            item_meta={"diamond_pickaxe": {"enchantments": [{"name": "silk_touch", "level": 1}]}},
            entities=[{"id": 94, "name": "parrot", "type": "animal", "pos": [6.5, 22.5, -3.5]}],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("amethyst_geode", budding)
        self.assertEqual(SpyglassObserve.blocked(state), "")

        observe = SpyglassObserve(target="parrot")
        steps = drive(observe, ex, state)

        self.assertEqual([s["op"] for s in steps], ["equip", "dig", "craft", "look", "use_item"])
        self.assertNotIn(cluster, world.blocks)
        self.assertEqual(world.blocks[budding], "budding_amethyst")
        self.assertEqual(state.count("copper_ingot"), 0)
        self.assertEqual(state.count("amethyst_shard"), 3)
        self.assertEqual(state.count("spyglass"), 1)
        self.assertEqual(steps[-2]["entity_id"], 94)
        self.assertEqual(steps[-1]["target"], {"entity_id": 94})
        self.assertEqual(observe.verify_done(state), "")

    def test_approaches_out_of_reach_cluster_before_digging(self):
        cluster = (8, 21, 0)
        world = BiomeWorld(
            pos=(0.5, 20, 0.5),
            blocks={**_flat_floor(y=19), cluster: "amethyst_cluster", (7, 20, 2): "crafting_table"},
            items={"copper_ingot": 2, "stone_pickaxe": 1},
        )
        ex, state = world.session()
        memo_for(state).record_landmark("amethyst_geode", cluster)
        steps = drive(SpyglassObserve(target="prepare"), ex, state)
        self.assertLess([s["op"] for s in steps].index("move_to"), [s["op"] for s in steps].index("dig"))
        self.assertEqual(state.count("spyglass"), 1)

    def test_fresh_nearby_cluster_alone_opens_preparation_only_in_overworld(self):
        world = BiomeWorld(
            pos=(0.5, 20, 0.5), blocks={(1, 21, 0): "amethyst_cluster"},
            items={"copper_ingot": 2, "stone_pickaxe": 1},
        )
        ex, state = world.session()
        self.assertTrue(SpyglassObserve.blocked(state))
        scan_blocks(ex, state, "amethyst_cluster", radius=4)
        self.assertEqual(SpyglassObserve.blocked(state), "")
        world.st["dimension"] = "the_nether"
        state.set_status(world.status())
        scan_blocks(ex, state, "amethyst_cluster", radius=4)
        self.assertTrue(SpyglassObserve.blocked(state))

    def test_full_bag_without_junk_leaves_the_mature_cluster_intact(self):
        cluster = (1, 21, 0)
        world = BiomeWorld(pos=(0.5, 20, 0.5), blocks={**_flat_floor(y=19), cluster: "amethyst_cluster"},
                           items={"copper_ingot": 2, "stone_pickaxe": 1})
        inventory = world.inventory
        with patch.object(world, "inventory", side_effect=lambda **kw: {**inventory(**kw), "empty_slots": 0}):
            ex, state = world.session()
            memo_for(state).record_landmark("amethyst_geode", cluster)
            with self.assertRaisesRegex(Replan, "保留成熟簇"):
                drive(SpyglassObserve(target="prepare"), ex, state)
        self.assertEqual(world.blocks[cluster], "amethyst_cluster")

    def test_parrot_goal_still_needs_jungle_after_spyglass_prep(self):
        world = BiomeWorld(pos=(0.5, 20.0, 0.5), items={"amethyst_shard": 1, "copper_ingot": 2})
        _, state = world.session()
        memo = memo_for(state)
        parrot = GOAL_MAP["spyglass_at_parrot"]
        ledger = (GOAL_MAP["prep_spyglass"], parrot)

        def parrot_steps():
            return [plan.step_goal.id for plan in rank_actionable_goals(state, ledger)
                    if plan.root_goal.id == parrot.id]

        self.assertEqual(parrot_steps(), [])
        memo.record_biome("jungle", pos=state.pos)
        self.assertEqual(parrot_steps(), ["prep_spyglass"])
        state.set_inventory({"items": [{"name": "spyglass", "count": 1}]})
        self.assertEqual(parrot_steps(), [parrot.id])

    def test_missing_or_occluded_target_raises_env_blocked(self):
        w_none = BiomeWorld(items={"spyglass": 1}, entities=[])
        ex0, st0 = w_none.session()
        with self.assertRaises(EnvBlocked):
            drive(SpyglassObserve(target="parrot"), ex0, st0)

        wall = {(3, y, z): "stone" for y in range(64, 70) for z in range(-3, 4)}
        world = BiomeWorld(
            blocks=wall,
            items={"spyglass": 1},
            entities=[{"id": 92, "name": "ghast", "type": "hostile", "pos": [8.5, 66.5, 0.5]}],
        )
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as ctx:
            drive(SpyglassObserve(target="ghast"), ex, state)
        self.assertIn("visible_los", ctx.exception.missing_predicate)


if __name__ == "__main__":
    unittest.main()
