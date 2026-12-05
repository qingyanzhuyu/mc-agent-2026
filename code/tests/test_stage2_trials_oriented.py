"""Stage 2 Wave 2 试炼密室与朝向放置离线单元测试。"""
from __future__ import annotations

import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from mcagent.client import ApiError
from mcagent.loop.goals import GOAL_MAP, GoalSpec, check_item_expr, rank_actionable_goals
from mcagent.loop.policy import RulePlanner
from mcagent.runtime import EnvBlocked, Replan, State
from mcagent.skills.buried_landmark import nearby_shaft_route
from mcagent.skills.landmark_nav import approach_buried_structure, walk_or_excavate_landmark
from mcagent.skills.mine_return import record_mine_trail
from mcagent.skills.recipes import RECIPES, has_craft_materials
from mcagent.skills.registry import REGISTRY, contract_errors
from mcagent.skills.scripted_world import ScriptedWorld
from mcagent.skills.sightline import block_cell
from mcagent.skills.t2_trials_oriented import (
    ReadChiseledBookshelf,
    ScrapeLitCopperBulb,
    TransplantCreakingHeart,
    UnlockTrialVault,
    WindChargeBounce,
    _approach_block,
    clear_trial_wave,
    place_oriented,
    power_block_once,
)
from mcagent.skills.testing import GridWorld, drive
from mcagent.skills.voxel_cache import reset_all_voxel_caches
from mcagent.skills.world_memo import memo_for, reset_all_world_memos

_SKILLS = (
    UnlockTrialVault,
    WindChargeBounce,
    ScrapeLitCopperBulb,
    ReadChiseledBookshelf,
    TransplantCreakingHeart,
)
_OX_PREV = {
    "oxidized_copper_bulb": "weathered_copper_bulb",
    "weathered_copper_bulb": "exposed_copper_bulb",
    "exposed_copper_bulb": "copper_bulb",
}


def _flat_floor(x0=-5, x1=5, z0=-5, z1=5, y=63, block="stone") -> dict[tuple[int, int, int], str]:
    return {(x, y, z): block for x in range(x0, x1 + 1) for z in range(z0, z1 + 1)}


def _run_gen(gen, ex, state=None):
    """驱动带 return 值的 L2 生成器，强制一步最多一个阻塞动作。"""
    result = None
    for i in range(200):
        before = len(ex.acts)
        try:
            next(gen)
        except StopIteration as stop:
            fired = ex.acts[before:]
            if len(fired) > 1:
                raise AssertionError(f"第 {i + 1} 步发了 {len(fired)} 个阻塞动作 {fired}")
            result = stop.value
            return result
        fired = ex.acts[before:]
        if len(fired) > 1:
            raise AssertionError(f"第 {i + 1} 步发了 {len(fired)} 个阻塞动作 {fired}")
    raise AssertionError("生成器超过 200 步未结束")


class TrialApproachTests(unittest.TestCase):
    def test_cached_stance_rejection_uses_another_observed_stance(self):
        target = (9, 64, 0)
        first = (6.5, 64, 0.5)
        world = GridWorld(blocks={(6, 63, 0): "stone", (7, 63, 0): "stone", target: "creaking_heart"})
        ex, state = world.session()
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")):
            with self.assertRaisesRegex(Replan, "stalled_early"):
                ex.move_to(pos=first)
        drive(_approach_block(ex, state, target), ex)
        requested = [call["pos"] for op, call in world.calls if op == "move_to"]
        self.assertEqual(requested, [[7.5, 64.0, 0.5]])

    def test_only_stance_stalls_then_approach_suspends_without_retry(self):
        target = (9, 64, 0)
        world = GridWorld(blocks={(6, 63, 0): "stone", target: "creaking_heart"})
        ex, state = world.session()
        with patch.object(world, "move_to", side_effect=ApiError("stalled", "stalled_early")) as move:
            for _ in range(2):
                with self.assertRaises(EnvBlocked) as blocked:
                    drive(_approach_block(ex, state, target), ex)
                self.assertEqual(blocked.exception.wake_on, "cooldown")
        move.assert_called_once()


class UndergroundTrialAccessTests(unittest.TestCase):
    kind = "trial_chambers"

    def _tunnel_world(self, target):
        tx, ty, tz = target
        blocks = {(x, y, z): "stone" for x in range(-2, tx + 4)
                  for y in range(ty - 2, 21) for z in range(tz - 2, tz + 3)}
        for y in (16, 17):
            del blocks[(0, y, 0)]
        room = {(x, ty + dy, z) for x in range(tx - 2, tx + 2)
                for z in range(tz - 1, tz + 2) for dy in (0, 1)}
        for x, y, z in room:
            del blocks[(x, y, z)]
            blocks[(x, ty - 1, z)] = "tuff_bricks"
        blocks[target] = "vault"
        world = GridWorld(pos=(0.5, 16, 0.5), blocks=blocks, items={"stone_pickaxe": 1})
        world.st.update(dimension="overworld", is_day=True)

        def find_blocks(*, types, radius, **_):
            dist = math.dist(world.st["pos"], target)
            return {"blocks": [{"name": "vault", "pos": target, "dist": dist}]
                    if "vault" in types and dist <= radius else []}

        world.find_blocks = find_blocks
        return world, room

    def _start(self, world, target):
        ex, state = world.session()
        memo_for(state).record_landmark(self.kind, target)
        return ex, state

    def _excavate(self, ex, state, target):
        return approach_buried_structure(ex, state, state.st, self.kind, target, excavate=True)

    def test_reuses_connected_main_shaft_ninety_blocks_from_trial(self):
        _, state = GridWorld().session()
        shaft = tuple((x, 64 - x, 0) for x in range(49))
        memo_for(state).set_mine_shaft(shaft[0], lowest_pos=shaft[-1], route=shaft)
        self.assertEqual(nearby_shaft_route(state, self.kind, (138, -3, 0)), shaft)
        self.assertEqual(nearby_shaft_route(state, self.kind, (209, -3, 0)), ())

    def test_reuses_recorded_side_mine_when_primary_is_too_far(self):
        _, state = GridWorld().session()
        primary = ((-201, 17, 0), (-200, 16, 0))
        side = ((-2, 18, 0), (-1, 17, 0), (0, 16, 0))
        memo_for(state).set_mine_shaft(primary[0], lowest_pos=primary[-1], route=primary)
        record_mine_trail(state, side, scope=state.world_scope(), dry_descent=True, surface_entry=True)
        self.assertEqual(nearby_shaft_route(state, self.kind, (90, -3, 0)), side)

    def test_low_covered_stance_descends_towards_chamber_then_walks_in_at_target_level(self):
        target = (27, -3, 0)
        world, room = self._tunnel_world(target)
        ex, state = self._start(world, target)
        with patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor",
                   side_effect=AssertionError("underground stance must not use landmark pathfinding")):
            self.assertTrue(_run_gen(self._excavate(ex, state, target), ex))
        _, route, complete = memo_for(state).landmark_accesses(self.kind)[0]
        self.assertTrue(complete)
        self.assertEqual(route[:20], tuple((x, 16 - x, 0) for x in range(20)))
        self.assertTrue(all(y == -3 and z == 0 for _, y, z in route[20:]))
        self.assertIn(block_cell(state.pos), room)

    def test_no_roof_at_low_y_still_uses_surface_approach(self):
        target = (27, -3, 0)
        world = GridWorld(pos=(0.5, 16, 0.5), items={"stone_pickaxe": 1},
                          blocks={(0, 15, 0): "stone"})
        ex, state = self._start(world, target)
        with patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor", return_value=iter(())) as approach:
            with self.assertRaisesRegex(EnvBlocked, "地标正上方"):
                drive(self._excavate(ex, state, target), ex)
        self.assertTrue(approach.call_args.kwargs["surface"])
        self.assertEqual(ex.acts, [])

    def test_underground_trial_approach_never_uses_surface_walk_for_unconnected_anchor(self):
        # 高于矿道或没有可开凿的坐标时仍在井下挂起；C-1561 只放宽“已知坐标且能下挖”的情况。
        for target in ((180, -31, 0), (12, -31, 0)):
            for use_walk_wrapper in (False, True):
                with self.subTest(target=target, use_walk_wrapper=use_walk_wrapper):
                    world = GridWorld(pos=(0.5, -40.0, 0.5), items={"iron_pickaxe": 1},
                                      blocks={(0, -41, 0): "deepslate", (0, -38, 0): "deepslate"})
                    ex, state = self._start(world, target)
                    attempt = (walk_or_excavate_landmark(
                        ex, state, state.st, target, label=self.kind, rng=2, dig_kind=self.kind,
                    ) if use_walk_wrapper else self._excavate(ex, state, target))
                    with (patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor",
                                side_effect=AssertionError("井下不得直走地表航段")),
                          self.assertRaises(EnvBlocked) as blocked):
                        drive(attempt, ex)
                    self.assertEqual(blocked.exception.missing_predicate, f"buried_access:{self.kind}")
                    self.assertEqual(blocked.exception.wake_on, "cooldown")
                    self.assertEqual(ex.acts, [])

    def test_deep_unconnected_trial_anchor_opens_a_mine_stair_instead_of_surfacing(self):
        """C-1561：已知试炼密室在更深处时，从当前矿道直接开阶梯，不再先要同层接入。"""
        target = (180, -53, 0)
        world = GridWorld(pos=(0.5, -40.0, 0.5), items={"iron_pickaxe": 1},
                          blocks={(0, -41, 0): "deepslate", (0, -38, 0): "deepslate"})
        world.find_blocks = lambda **_: {"blocks": []}
        ex, state = self._start(world, target)
        with patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor",
                   side_effect=AssertionError("井下不得直走地表航段")), \
                self.assertRaises(EnvBlocked) as blocked:
            drive(self._excavate(ex, state, target), ex, max_steps=400)
        self.assertEqual(blocked.exception.missing_predicate, f"buried_access:{self.kind}")
        self.assertNotIn("无同层或矿井接入", str(blocked.exception))

    def test_isolated_dry_stance_does_not_open_a_long_underground_hop(self):
        target = (20, -39, 0)
        world = GridWorld(
            pos=(0.5, -40.0, 0.5), items={"iron_pickaxe": 1},
            blocks={(0, -41, 0): "deepslate", (0, -38, 0): "deepslate",
                    (1, -40, 0): "deepslate", (-1, -40, 0): "deepslate",
                    (0, -40, -1): "deepslate", (0, -40, 1): "deepslate",
                    (20, -41, 1): "deepslate", target: "vault"},
        )
        # The only fingerprint is 20 blocks away, outside the excavation scan.
        world.find_blocks = lambda **_: {"blocks": []}
        ex, state = self._start(world, target)
        with self.assertRaises(EnvBlocked) as blocked:
            drive(self._excavate(ex, state, target), ex)
        self.assertEqual(blocked.exception.missing_predicate, f"buried_access:{self.kind}")
        self.assertEqual(blocked.exception.wake_on, "cooldown")
        self.assertEqual(ex.acts, [])

    def test_segment_saves_partial_and_new_session_follows_it_before_digging(self):
        target = (45, -3, 0)
        world, room = self._tunnel_world(target)
        ex, state = self._start(world, target)
        with self.assertRaises(EnvBlocked) as paused:
            drive(self._excavate(ex, state, target), ex)
        self.assertEqual(paused.exception.retry_after_s, 2.0)
        memo = memo_for(state)
        _, route, complete = memo.landmark_accesses(self.kind)[0]
        self.assertFalse(complete)
        self.assertGreater(len(route), 20)
        self.assertEqual(route[-1], block_cell(state.pos))
        self.assertFalse(memo.is_blocked(target, category="landmark"))
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "memo.json"
            memo.save_checkpoint(checkpoint)
            # A retreat to an earlier tread survives a process restart.
            x, y, z = route[20]
            world.st["pos"] = [x + 0.5, y, z + 0.5]
            world.calls.clear()
            ex, state = world.session()
            self.assertTrue(memo_for(state).load_checkpoint(checkpoint))
            with patch("mcagent.skills.landmark_nav.walk_to_landmark_anchor",
                       side_effect=AssertionError("resuming on a tread must not leave the tunnel")):
                drive(self._excavate(ex, state, target), ex)
        first_dig = next(i for i, (op, _) in enumerate(world.calls) if op == "dig")
        replayed = [block_cell(args["pos"]) for op, args in world.calls[:first_dig] if op == "move_to"]
        self.assertEqual(replayed, list(route[21:]))
        self.assertTrue(memo_for(state).landmark_accesses(self.kind)[0][2])
        self.assertIn(block_cell(state.pos), room)

    def test_safety_stop_preserves_treads_since_last_periodic_checkpoint(self):
        target = (27, -3, 0)
        world, _ = self._tunnel_world(target)
        ex, state = self._start(world, target)
        move = world.move_to

        def move_until_hurt(*args, pos, **kwargs):
            receipt = move(*args, pos=pos, **kwargs)
            if block_cell(pos) == (11, 5, 0):
                world.st["health"] = 13
            return receipt

        with patch.object(world, "move_to", side_effect=move_until_hurt):
            with self.assertRaises(Replan):
                drive(self._excavate(ex, state, target), ex)
        self.assertEqual(state.hp, 13)
        memo = memo_for(state)
        _, route, complete = memo.landmark_accesses(self.kind)[0]
        self.assertFalse(complete)
        self.assertEqual(route[-1], (10, 6, 0))
        self.assertFalse(memo.is_blocked(target, category="landmark"))

    def test_safe_stone_pick_underground_raises_only_unfinished_trial_objective(self):
        trial = GOAL_MAP["minecraft_trials_edition"]
        other = GoalSpec("regular", "常规目标", "T2", 15, "craft_gear", est_cost_s=150)
        for distance, hp, item, done, expected in (
            (96, 14, "stone_pickaxe", False, trial.id),
            (96, 14, "iron_pickaxe", False, trial.id),
            (97, 14, "stone_pickaxe", False, other.id),
            (96, 13, "stone_pickaxe", False, other.id),
            (96, 14, "wooden_pickaxe", False, other.id),
            (96, 14, "stone_pickaxe", True, other.id),
        ):
            with self.subTest(distance=distance, hp=hp, item=item, done=done):
                world = GridWorld(pos=(0.5, 16, 0.5), items={item: 1})
                world.st.update(dimension="overworld", health=hp, is_day=False)
                _, state = self._start(world, (distance, -3, 0))
                ranked = rank_actionable_goals(
                    state, (other, trial), completed_advs=trial.done_advancements if done else (),
                )
                self.assertEqual(ranked[0].root_goal.id, expected)
                if done:
                    self.assertNotIn(trial.id, [step.root_goal.id for step in ranked])


class TrialsWorld(ScriptedWorld):
    """支持方块属性、朝向模拟、红石通电、铜灯刮氧化、试炼怪与风弹弹跳的离线夹具。"""

    passive_dig_drops = frozenset({"crafting_table"})

    def __init__(self, pos=(0.5, 64.0, 0.5), *, blocks=None, items=None, item_meta=None, entities=None, block_props=None, hp=20.0):
        floor = _flat_floor()
        if blocks:
            floor.update({tuple(k): v for k, v in blocks.items()})
        super().__init__(pos=pos, blocks=floor, items=items)
        self.st.update(dimension="overworld", health=hp)
        self.entities: list[dict] = [deepcopy(e) for e in (entities or ())]
        self.block_props: dict[tuple[int, int, int], dict] = {tuple(k): dict(v) for k, v in (block_props or {}).items()}
        self.item_meta: dict[str, dict] = {k: deepcopy(v) for k, v in (item_meta or {}).items()}
        self.held: dict | None = None
        self.place_props_fn = None
        self.status_y_seq: list[float] = []
        self.kill_damage: float = 0.0
        self.on_attack_fn = None
        self.resin_per_dig: int = 3
        self.silk_required_for_heart: bool = False

    def supports(self, route):
        return False if route == "control" else None  # Trial fixtures script legacy /attack receipts.

    def status(self, timeout=10):
        if self.status_y_seq:
            self.st["pos"][1] = float(self.status_y_seq.pop(0))
        return super().status(timeout=timeout)

    def inventory(self, timeout=10):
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

    def get_block(self, pos):
        cell = tuple(int(v) for v in pos)
        out = {"name": self.blocks.get(cell, "air")}
        if cell in self.block_props:
            out["properties"] = deepcopy(self.block_props[cell])
        return out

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
                row = {"name": name, "pos": [bx, by, bz], "dist": round(d, 2)}
                if (bx, by, bz) in self.block_props:
                    row["properties"] = deepcopy(self.block_props[(bx, by, bz)])
                hits.append(row)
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

    def _default_place_props(self, item: str, cell: tuple[int, int, int]) -> dict:
        px, py, pz = self.st["pos"]
        dx, dz = (cell[0] + 0.5) - px, (cell[2] + 0.5) - pz
        if item == "comparator":
            if abs(dx) >= abs(dz):
                return {"facing": "east" if dx > 0 else "west", "powered": "false"}
            return {"facing": "south" if dz > 0 else "north", "powered": "false"}
        if item in ("pale_oak_log", "creaking_heart"):
            return {"axis": "y"}
        if item == "chiseled_bookshelf":
            return {"books_stored": 0}
        return {}

    def place(self, item, pos=None, *, stop_on=None):
        res = GridWorld.place(self, item, pos=pos, stop_on=stop_on)
        cell = tuple(int(v) for v in pos)
        props = self.place_props_fn(self, item, cell) if self.place_props_fn else self._default_place_props(item, cell)
        if props:
            self.block_props[cell] = dict(props)
        return res

    def _held_has_silk(self) -> bool:
        if not self.held or self.held.get("name") in ("book", "enchanted_book"):
            return False
        enchs = self.held.get("enchantments") or ()
        return any(isinstance(e, dict) and e.get("name") == "silk_touch" and int(e.get("level", 0)) > 0 for e in enchs)

    def dig(self, pos, collect=True, *, stop_on=None):
        self.calls.append(("dig", {"pos": list(pos)}))
        cell = tuple(int(v) for v in pos)
        self.block_props.pop(cell, None)
        dug = self.blocks.pop(cell, "air")
        if dug != "air" and (collect or dug in self.passive_dig_drops):
            if dug == "creaking_heart":
                if not self.silk_required_for_heart or self._held_has_silk():
                    self.items["creaking_heart"] = self.items.get("creaking_heart", 0) + 1
                else:
                    self.items["resin_clump"] = self.items.get("resin_clump", 0) + self.resin_per_dig
            elif dug == "resin_clump":
                self.items["resin_clump"] = self.items.get("resin_clump", 0) + self.resin_per_dig
            else:
                self.items[dug] = self.items.get(dug, 0) + 1
        return {"dug": dug}

    def craft(self, item, count=1, *, stop_on=None):
        self.calls.append(("craft", {"item": item, "count": count}))
        recipes = {
            "wind_charge": ((("breeze_rod", 1),), 4),
            "resin_block": ((("resin_clump", 9),), 1),
            "creaking_heart": ((("resin_block", 1), ("pale_oak_log", 2)), 1),
            "pale_oak_planks": ((("pale_oak_log", 1),), 4),
            "crafting_table": ((("pale_oak_planks", 4),), 1),
            "lever": ((("stick", 1), ("cobblestone", 1)), 1),
            "stone_button": ((("stone", 1),), 1),
            "oak_button": ((("oak_planks", 1),), 1),
            "redstone_torch": ((("redstone", 1), ("stick", 1)), 1),
            "oak_slab": ((("oak_planks", 3),), 6),
            "comparator": ((("stone", 3), ("redstone_torch", 3), ("quartz", 1)), 1),
            "chiseled_bookshelf": ((("oak_planks", 6), ("oak_slab", 3)), 1),
        }
        if item not in recipes:
            raise ApiError("missing_recipe", f"未知测试配方 {item}")
        ings, out_qty = recipes[item]
        if item in ("resin_block", "creaking_heart", "oak_slab", "comparator", "chiseled_bookshelf") and not any(
            hit["dist"] <= 4 for hit in self.find_blocks(["crafting_table"])["blocks"]
        ):
            raise ApiError("need_crafting_table", "没有就近工作台")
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
        cell = tuple(int(v) for v in pos) if pos is not None else None
        bname = self.blocks.get(cell, "air") if cell is not None else ""
        if cell is not None and item is None and (bname == "lever" or bname.endswith("_button")):
            self.block_props.setdefault(cell, {})["powered"] = "true"
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nb = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                if "copper_bulb" in self.blocks.get(nb, ""):
                    cur = self.block_props.setdefault(nb, {})
                    cur["lit"] = "false" if cur.get("lit") in (True, "true") else "true"
            return {"changed": True}
        if cell is not None and bname == "vault" and item in ("trial_key", "ominous_trial_key"):
            self.items[item] -= 1
            self.block_props.setdefault(cell, {})["vault_state"] = "unlocking"
            return {"changed": True}
        if cell is not None and item and item.endswith("_axe") and "copper_bulb" in bname:
            if bname.startswith("waxed_"):
                self.blocks[cell] = bname.removeprefix("waxed_")
                return {"changed": True}
            if bname in _OX_PREV:
                self.blocks[cell] = _OX_PREV[bname]
                return {"changed": True}
        if cell is not None and bname == "chiseled_bookshelf" and item in ("book", "enchanted_book", "writable_book", "written_book"):
            self.items[item] -= 1
            props = self.block_props.setdefault(cell, {"books_stored": 0})
            props["books_stored"] = int(props.get("books_stored", 0)) + 1
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cell[0] + dx, cell[1], cell[2] + dz)
                if self.blocks.get(nb) == "comparator":
                    self.block_props.setdefault(nb, {})["powered"] = "true"
            return {"changed": True}
        return {"changed": False}

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None):
        self.calls.append(("use_item", {"item": item, "target": target}))
        self._need(item)
        self.items[item] -= 1
        return {"used": item, "target": target}

    def attack(self, entity_id, timeout_ms=20000, *, max_hits=None, interval_ms=None, stop_on=None):
        self.calls.append(("attack", {"entity_id": entity_id}))
        victim = next((e for e in self.entities if e["id"] == entity_id), None)
        self.entities = [e for e in self.entities if e["id"] != entity_id]
        if self.kill_damage:
            self.st["health"] = max(0.0, float(self.st["health"]) - self.kill_damage)
        if self.on_attack_fn and victim is not None:
            self.on_attack_fn(self, victim)
        return {"killed": True, "entity_id": entity_id}


class TrialsContractTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_contract_registry_verified_and_empty_bag_blocked(self):
        for cls in _SKILLS:
            with self.subTest(skill=cls.name):
                self.assertEqual(contract_errors(cls), [])
                self.assertEqual(cls.verified, "live")
                self.assertIs(REGISTRY[cls.name], cls)
                self.assertTrue(cls.blocked(State()))
                empty_ready = State()
                empty_ready.set_status({"ready": True, "alive": True, "health": 20, "pos": [0.5, 64.0, 0.5]})
                empty_ready.set_inventory({"items": []})
                self.assertTrue(cls.blocked(empty_ready))
                inst = cls()
                self.assertTrue(inst.verify_done(empty_ready))
        for l2_name in ("place_oriented", "power_block_once", "clear_trial_wave"):
            self.assertNotIn(l2_name, REGISTRY)

    def test_abort_cleans_up_active_posture(self):
        world = TrialsWorld(items={"wind_charge": 1})
        world.st["sneaking"] = True
        ex, state = world.session()
        skill = WindChargeBounce()
        skill.step(ex, state)
        skill.abort()
        self.assertFalse(world.st["sneaking"])
        self.assertTrue(any(m == "posture" for m, _ in world.calls))


class PlaceOrientedTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_retries_sides_until_facing_matches(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), items={"comparator": 1})
        ex, state = world.session()
        # 从西侧 (1,64,0) 放置 (2,64,0) 会得到 facing="east"，期望 "west" 时应挖掉换侧重试直到东侧 (3,64,0)
        blk = _run_gen(place_oriented(ex, state, (2, 64, 0), "comparator", want_facing="west"), ex, state)
        self.assertEqual(blk["properties"]["facing"], "west")
        self.assertGreaterEqual(ex.acts.count("place"), 2)
        self.assertGreaterEqual(ex.acts.count("dig"), 1)

    def test_retries_sides_for_want_axis_y(self):
        world = TrialsWorld(
            pos=(0.5, 64.0, 0.5),
            blocks={(3, 64, 0): "stone"},  # 东侧高台 (3,65,0) 可站立，作为垂直/高位视角
            items={"creaking_heart": 1},
        )
        attempts = {"n": 0}

        def props_fn(w, item, cell):
            attempts["n"] += 1
            return {"axis": "y"} if w.st["pos"][1] >= 65.0 or attempts["n"] >= 2 else {"axis": "x"}

        world.place_props_fn = props_fn
        ex, state = world.session()
        blk = _run_gen(place_oriented(ex, state, (2, 64, 0), "creaking_heart", want_axis="y"), ex, state)
        self.assertEqual(blk["properties"]["axis"], "y")

    def test_all_sides_fail_raises_replan_with_expected_and_observed(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), items={"comparator": 1})
        world.place_props_fn = lambda w, item, cell: {"facing": "north"}
        ex, state = world.session()
        with self.assertRaises(Replan) as ctx:
            _run_gen(place_oriented(ex, state, (2, 64, 0), "comparator", want_facing="south", max_sides=3), ex, state)
        self.assertIn("south", str(ctx.exception))
        self.assertIn("north", str(ctx.exception))
        self.assertEqual(ex.acts.count("place"), 3)
        self.assertEqual(ex.acts.count("dig"), 2)

    def test_no_constraint_returns_first_placement_immediately(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), items={"comparator": 1})
        ex, state = world.session()
        blk = _run_gen(place_oriented(ex, state, (1, 64, 0), "comparator"), ex, state)
        self.assertEqual(blk["name"], "comparator")
        self.assertIn(blk["properties"]["facing"], ("north", "south", "east", "west"))
        self.assertEqual(ex.acts.count("place"), 1)
        self.assertEqual(ex.acts.count("dig"), 0)


class PowerBlockAndWaveTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_power_block_once_places_switch_and_interacts(self):
        world = TrialsWorld(
            pos=(0.5, 64.0, 0.5),
            blocks={(2, 64, 0): "oxidized_copper_bulb"},
            block_props={(2, 64, 0): {"lit": "false"}},
            items={"stone_button": 1},
        )
        ex, state = world.session()
        res = _run_gen(power_block_once(ex, state, (2, 64, 0)), ex, state)
        self.assertEqual(res["item"], "stone_button")
        self.assertEqual(res["target"]["properties"]["lit"], "true")
        self.assertEqual(res["switch"]["properties"]["powered"], "true")
        self.assertIn("place", ex.acts)
        self.assertIn("interact", ex.acts)

    def test_power_block_once_approaches_distant_target_and_uses_wood_button(self):
        world = TrialsWorld(
            pos=(-4.5, 64.0, 0.5),
            blocks={(4, 64, 0): "oxidized_copper_bulb"},
            block_props={(4, 64, 0): {"lit": "false"}},
            items={"oak_button": 1},
        )
        ex, state = world.session()
        res = _run_gen(power_block_once(ex, state, (4, 64, 0)), ex, state)
        self.assertEqual(res["item"], "oak_button")
        self.assertIn("move_to", ex.acts)
        self.assertEqual(res["target"]["properties"]["lit"], "true")

    def test_power_block_once_missing_switch_raises_replan(self):
        world = TrialsWorld(blocks={(2, 64, 0): "oxidized_copper_bulb"}, items={})
        ex, state = world.session()
        with self.assertRaises(Replan):
            _run_gen(power_block_once(ex, state, (2, 64, 0)), ex, state)

    def test_clear_trial_wave_clears_respects_max_kills_and_hp_stop_loss(self):
        mobs = [
            {"id": 1, "type": "hostile", "name": "breeze", "pos": [2.5, 64.0, 0.5], "health": 30},
            {"id": 2, "type": "hostile", "name": "bogged", "pos": [3.5, 64.0, 0.5], "health": 16},
            {"id": 3, "type": "hostile", "name": "skeleton", "pos": [4.5, 64.0, 0.5], "health": 20},
        ]
        world = TrialsWorld(items={"iron_sword": 1}, entities=mobs)
        ex, state = world.session()
        killed = _run_gen(clear_trial_wave(ex, state, radius=16, max_kills=2, min_hp=10.0), ex, state)
        self.assertEqual(killed, 2)
        self.assertEqual(len(world.entities), 1)
        self.assertIn("equip", ex.acts)

        # 低血量止损
        low_hp_world = TrialsWorld(items={"iron_sword": 1}, entities=mobs[:2], hp=12.0)
        low_hp_world.kill_damage = 5.0  # 杀第一只后血量降到 7 < 10
        ex2, state2 = low_hp_world.session()
        with self.assertRaises(Replan):
            _run_gen(clear_trial_wave(ex2, state2, radius=16, max_kills=4, min_hp=10.0), ex2, state2)
        self.assertEqual(len(low_hp_world.entities), 1)


class UnlockTrialVaultTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_clears_wave_and_unlocks_vault(self):
        world = TrialsWorld(
            blocks={(4, 64, 0): "vault"},
            block_props={(4, 64, 0): {"vault_state": "active", "ominous": "false"}},
            items={"trial_key": 1, "iron_sword": 1},
            entities=[{"id": 10, "type": "hostile", "name": "breeze", "pos": [2.5, 64.0, 0.5], "health": 30}],
        )
        ex, state = world.session()
        skill = UnlockTrialVault(radius=16, clear_wave=True)
        steps = drive(skill, ex, state)
        self.assertTrue(any(s["op"] == "attack" for s in steps))
        self.assertTrue(any(s["op"] == "interact" and s.get("item") == "trial_key" for s in steps))
        self.assertEqual(world.items["trial_key"], 0)
        self.assertEqual(world.block_props[(4, 64, 0)]["vault_state"], "unlocking")
        self.assertEqual(skill.verify_done(state), "")

    def test_ominous_vault_uses_ominous_key_and_skips_wave_when_disabled(self):
        world = TrialsWorld(
            blocks={(2, 64, 0): "vault"},
            block_props={(2, 64, 0): {"vault_state": "active", "ominous": "true"}},
            items={"trial_key": 1, "ominous_trial_key": 1},
            entities=[{"id": 11, "type": "hostile", "name": "bogged", "pos": [3.5, 64.0, 0.5], "health": 16}],
        )
        ex, state = world.session()
        skill = UnlockTrialVault(radius=16, clear_wave=False)
        steps = drive(skill, ex, state)
        self.assertFalse(any(s["op"] == "attack" for s in steps))
        self.assertTrue(any(s["op"] == "interact" and s.get("item") == "ominous_trial_key" for s in steps))
        self.assertEqual(world.items["ominous_trial_key"], 0)
        self.assertEqual(skill.verify_done(state), "")

    def test_missing_vault_raises_env_blocked(self):
        reset_all_world_memos()
        world = TrialsWorld(items={"trial_key": 1})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(UnlockTrialVault(radius=16), ex, state)

    def test_navigates_to_remote_trial_chambers_anchor_and_unlocks_vault(self):
        reset_all_world_memos()
        blocks = _flat_floor(x0=0, x1=68, z0=-5, z1=5)
        blocks[(62, 64, 0)] = "vault"
        world = TrialsWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            block_props={(62, 64, 0): {"vault_state": "active", "ominous": "false"}},
            items={"trial_key": 1},
        )
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", [60, 64, 0], dimension="overworld")
        skill = UnlockTrialVault(radius=16, clear_wave=True)
        steps = drive(skill, ex, state)
        self.assertTrue(any(s["op"] == "move_to" and s.get("landmark") == "trial_chambers" for s in steps))
        self.assertEqual(world.items["trial_key"], 0)
        self.assertEqual(world.block_props[(62, 64, 0)]["vault_state"], "unlocking")
        self.assertEqual(skill.verify_done(state), "")

    def test_farms_trial_spawner_key_when_no_key_in_bag(self):
        reset_all_world_memos()
        blocks = _flat_floor(x0=0, x1=68, z0=-5, z1=5)
        blocks[(61, 64, 0)] = "trial_spawner"
        blocks[(63, 64, 0)] = "vault"
        world = TrialsWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            block_props={(63, 64, 0): {"vault_state": "active", "ominous": "false"}},
            items={"iron_sword": 1},
            entities=[{"id": 15, "type": "hostile", "name": "bogged", "pos": [61.5, 64.0, 1.5], "health": 16}],
        )
        world.on_attack_fn = lambda w, v: w.items.__setitem__("trial_key", w.items.get("trial_key", 0) + 1)
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", [60, 64, 0], dimension="overworld")
        self.assertEqual(UnlockTrialVault.blocked(state), "")
        skill = UnlockTrialVault(radius=16, clear_wave=True)
        steps = drive(skill, ex, state)
        self.assertTrue(any(s["op"] == "attack" for s in steps))
        self.assertTrue(any(s["op"] == "interact" and s.get("item") == "trial_key" for s in steps))
        self.assertEqual(world.block_props[(63, 64, 0)]["vault_state"], "unlocking")
        self.assertEqual(skill.verify_done(state), "")

    def test_farm_trial_spawner_without_key_drop_raises_env_blocked(self):
        reset_all_world_memos()
        world = TrialsWorld(
            blocks={(2, 64, 0): "trial_spawner", (4, 64, 0): "vault"},
            items={"iron_sword": 1},
            entities=[{"id": 16, "type": "hostile", "name": "bogged", "pos": [2.5, 64.0, 1.5], "health": 16}],
        )
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", [2, 64, 0], dimension="overworld")
        with self.assertRaises(EnvBlocked) as ctx:
            drive(UnlockTrialVault(radius=16), ex, state)
        self.assertEqual(ctx.exception.missing_predicate, "item:trial_key")
        self.assertFalse(check_item_expr(State(), GOAL_MAP["under_lock_and_key"].prereq_items[0]))


class WindChargeBounceTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_bounce_reaches_target_dy(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), items={"wind_charge": 2}, hp=20.0)
        ex, state = world.session()
        world.status_y_seq = [64.0, 67.5, 71.8]
        skill = WindChargeBounce(target_dy=7)
        steps = drive(skill, ex, state)
        self.assertEqual([s["op"] for s in steps], ["use_item"])
        self.assertEqual(steps[0]["target"], {"pos": [0.5, 63.5, 0.5]})
        self.assertEqual(skill.verify_done(state), "")

    def test_crafts_wind_charge_from_breeze_rod_then_bounces(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), items={"breeze_rod": 1}, hp=20.0)
        ex, state = world.session()
        self.assertEqual(WindChargeBounce.blocked(state), "")
        orig_use_item = world.use_item

        def use_and_bounce(item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None):
            res = orig_use_item(item, target=target, ms=ms, timeout_ms=timeout_ms, source=source, stop_on=stop_on)
            world.status_y_seq = [68.0, 72.0]
            return res

        world.use_item = use_and_bounce
        skill = WindChargeBounce(target_dy=7)
        steps = drive(skill, ex, state)
        self.assertEqual([s["op"] for s in steps], ["craft", "use_item"])
        self.assertEqual(world.items["breeze_rod"], 0)
        self.assertEqual(world.items["wind_charge"], 3)
        self.assertEqual(skill.verify_done(state), "")

    def test_hunts_breeze_at_trial_chambers_crafts_wind_charge_and_bounces(self):
        blocks = _flat_floor(x0=0, x1=68, z0=-5, z1=5)
        world = TrialsWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"iron_sword": 1},
            entities=[{"id": 25, "type": "hostile", "name": "breeze", "pos": [61.5, 64.0, 0.5], "health": 30}],
        )
        world.on_attack_fn = lambda w, v: w.items.__setitem__("breeze_rod", w.items.get("breeze_rod", 0) + 1)
        orig_use_item = world.use_item

        def use_and_bounce(item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None):
            res = orig_use_item(item, target=target, ms=ms, timeout_ms=timeout_ms, source=source, stop_on=stop_on)
            world.status_y_seq = [68.5, 72.5]
            return res

        world.use_item = use_and_bounce
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", [60, 64, 0], dimension="overworld")
        skill = WindChargeBounce(target_dy=7)
        steps = drive(skill, ex, state)
        ops = [s["op"] for s in steps]
        self.assertIn("move_to", ops)
        self.assertIn("attack", ops)
        self.assertIn("craft", ops)
        self.assertIn("use_item", ops)
        self.assertEqual(skill.verify_done(state), "")

    def test_low_ceiling_navigates_to_trial_chambers_anchor_with_clear_headroom(self):
        blocks = _flat_floor(x0=0, x1=56, z0=-5, z1=5)
        blocks[(0, 68, 0)] = "stone"
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), blocks=blocks, items={"wind_charge": 1}, hp=20.0)
        orig_use_item = world.use_item

        def use_and_bounce(item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None):
            res = orig_use_item(item, target=target, ms=ms, timeout_ms=timeout_ms, source=source, stop_on=stop_on)
            world.status_y_seq = [69.0, 72.0]
            return res

        world.use_item = use_and_bounce
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", [50, 64, 0], dimension="overworld")
        skill = WindChargeBounce(target_dy=7)
        steps = drive(skill, ex, state)
        self.assertEqual([s["op"] for s in steps], ["move_to", "move_to", "use_item"])
        self.assertEqual(skill.verify_done(state), "")

    def test_bounce_insufficient_height_raises_replan(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), items={"wind_charge": 1}, hp=20.0)
        ex, state = world.session()
        world.status_y_seq = [64.0, 66.0, 67.0, 66.5, 65.0, 64.0]
        with self.assertRaises(Replan):
            drive(WindChargeBounce(target_dy=7), ex, state)

    def test_low_ceiling_rejected_before_firing(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), blocks={(0, 68, 0): "stone"}, items={"wind_charge": 1}, hp=20.0)
        ex, state = world.session()
        with self.assertRaises(Replan):
            drive(WindChargeBounce(target_dy=7), ex, state)
        self.assertEqual(ex.acts, [])


class ScrapeLitCopperBulbTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_powers_unlit_bulb_then_scrapes(self):
        world = TrialsWorld(
            blocks={(2, 64, 0): "oxidized_copper_bulb"},
            block_props={(2, 64, 0): {"lit": "false"}},
            items={"iron_axe": 1, "lever": 1},
        )
        ex, state = world.session()
        skill = ScrapeLitCopperBulb(radius=16)
        steps = drive(skill, ex, state)
        self.assertIn("place", [s["op"] for s in steps])
        self.assertEqual(world.blocks[(2, 64, 0)], "weathered_copper_bulb")
        self.assertEqual(world.block_props[(2, 64, 0)]["lit"], "true")
        self.assertEqual(skill.verify_done(state), "")

    def test_navigates_to_remote_trial_chambers_anchor_and_auto_crafts_lever(self):
        blocks = _flat_floor(x0=0, x1=68, z0=-5, z1=5)
        blocks[(62, 64, 0)] = "oxidized_copper_bulb"
        world = TrialsWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            block_props={(62, 64, 0): {"lit": "false"}},
            items={"iron_axe": 1, "stick": 1, "cobblestone": 1},
        )
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", [60, 64, 0], dimension="overworld")
        skill = ScrapeLitCopperBulb(radius=16)
        steps = drive(skill, ex, state)
        ops = [s["op"] for s in steps]
        self.assertIn("move_to", ops)
        self.assertIn("craft", ops)
        self.assertIn("place", ops)
        self.assertEqual(world.blocks[(62, 64, 0)], "weathered_copper_bulb")
        self.assertEqual(world.block_props[(62, 64, 0)]["lit"], "true")
        self.assertEqual(skill.verify_done(state), "")

    def test_already_lit_bulb_skips_powering(self):
        world = TrialsWorld(
            blocks={(2, 64, 0): "weathered_copper_bulb"},
            block_props={(2, 64, 0): {"lit": "true"}},
            items={"diamond_axe": 1, "lever": 1},
        )
        ex, state = world.session()
        skill = ScrapeLitCopperBulb(radius=16)
        steps = drive(skill, ex, state)
        self.assertNotIn("place", [s["op"] for s in steps])
        self.assertEqual(world.blocks[(2, 64, 0)], "exposed_copper_bulb")
        self.assertEqual(skill.verify_done(state), "")

    def test_waxed_unlit_bulb_lights_unwaxes_then_scrapes(self):
        world = TrialsWorld(
            blocks={(2, 64, 0): "waxed_oxidized_copper_bulb"},
            block_props={(2, 64, 0): {"lit": "false"}},
            items={"iron_axe": 1, "stone_button": 1},
        )
        ex, state = world.session()
        skill = ScrapeLitCopperBulb(radius=16)
        steps = drive(skill, ex, state)
        axe_clicks = [s for s in steps if s["op"] == "interact" and s.get("item") == "iron_axe"]
        self.assertEqual(len(axe_clicks), 2)
        self.assertEqual(world.blocks[(2, 64, 0)], "weathered_copper_bulb")
        self.assertEqual(world.block_props[(2, 64, 0)]["lit"], "true")
        self.assertEqual(skill.verify_done(state), "")


class BuriedTrialSkillTests(unittest.TestCase):
    anchor = (14, 46, 0)

    def test_unfinished_buried_route_requires_a_usable_pick(self):
        for cls, supplies in (
            (UnlockTrialVault, {"trial_key": 1}),
            (ScrapeLitCopperBulb, {"iron_axe": 1}),
            (WindChargeBounce, {"iron_sword": 1}),
        ):
            with self.subTest(skill=cls.name):
                world = TrialsWorld(items={**supplies, "wooden_pickaxe": 1, "iron_pickaxe": 1},
                                    item_meta={"iron_pickaxe": {"durability": [0, 250]}})
                _, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("trial_chambers", self.anchor)
                self.assertIn("石镐", cls.blocked(state))

                route = tuple((14 + (y % 2), y, 0) for y in range(64, 45, -1))
                memo.record_landmark("trial_chambers", self.anchor, meta={"access_route": route[:2]})
                self.assertIn("石镐", cls.blocked(state))
                world.items["stone_pickaxe"] = 1
                state.set_inventory(world.inventory())
                self.assertEqual(cls.blocked(state), "")

                del world.items["stone_pickaxe"]
                state.set_inventory(world.inventory())
                # On the chamber level, local observations don't require a surface entrance.
                world.st["pos"] = [12.5, 46.0, 0.5]
                state.set_status(world.status())
                self.assertEqual(cls.blocked(state), "")
                world.st["pos"] = [0.5, 64.0, 0.5]
                state.set_status(world.status())
                memo.record_landmark("trial_chambers", self.anchor, meta={
                    "access_route": route,
                    "access_complete": True,
                })
                self.assertEqual(cls.blocked(state), "")

    def test_trial_skills_excavate_without_a_recorded_entrance(self):
        x, y, z = self.anchor
        for skill, supplies, expected in (
            (UnlockTrialVault(clear_wave=False), {"trial_key": 1}, "vault"),
            (ScrapeLitCopperBulb(), {"iron_axe": 1}, "bulb"),
            (WindChargeBounce(), {"iron_sword": 1}, "breeze"),
            (WindChargeBounce(), {"wind_charge": 1}, "headroom"),
        ):
            with self.subTest(path=expected):
                blocks = {(i, j, k): "stone" for i in range(-1, 25)
                          for j in range(y - 2, 64) for k in range(-10, 11)}
                for i in range(x - 2, x + 3):
                    for k in range(z - 2, z + 3):
                        blocks[(i, y + 2, k)] = "tuff_bricks"
                        del blocks[(i, y, k)], blocks[(i, y + 1, k)]
                blocks[self.anchor] = "vault" if expected == "vault" else "oxidized_copper_bulb"
                blocks[(0, 68, 0)] = "stone"
                world = TrialsWorld(
                    blocks=blocks, items={**supplies, "stone_pickaxe": 1},
                    block_props={self.anchor: {"lit": "true", "vault_state": "active"}},
                    entities=[{"id": 1, "type": "hostile", "name": "breeze",
                               "pos": [x + 0.5, y, z + 1.5], "health": 30}] if expected == "breeze" else [],
                )
                world.on_attack_fn = lambda w, _: w.items.__setitem__("breeze_rod", 1)
                ex, state = world.session()
                memo = memo_for(state)
                memo.record_landmark("trial_chambers", self.anchor)
                if expected in ("breeze", "headroom"):
                    with self.assertRaisesRegex(Replan, "头顶净空不足"):
                        drive(skill, ex, state)
                    self.assertEqual(state.count("wind_charge"), 4 if expected == "breeze" else 1)
                    self.assertNotIn("use_item", ex.acts)
                else:
                    drive(skill, ex, state)
                    if expected == "vault":
                        self.assertEqual(state.count("trial_key"), 0)
                    else:
                        self.assertEqual(world.blocks[self.anchor], "weathered_copper_bulb")
                self.assertIn("dig", ex.acts)
                _, route, complete = memo.landmark_accesses("trial_chambers")[0]
                self.assertTrue(complete)
                self.assertEqual((route[0][1], route[-1][1]), (64, y))

    def test_wind_charge_can_bounce_outside_a_buried_chamber_without_a_pick(self):
        world = TrialsWorld(items={"wind_charge": 1})
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", self.anchor)
        world.status_y_seq = [64.0, 71.0]
        drive(WindChargeBounce(), ex, state)
        self.assertEqual(ex.acts, ["use_item"])
        self.assertEqual(state.count("wind_charge"), 0)

    def test_low_ceiling_without_pick_parks_before_using_wind_charge(self):
        world = TrialsWorld(blocks={(0, 68, 0): "stone"}, items={"wind_charge": 1})
        ex, state = world.session()
        memo_for(state).record_landmark("trial_chambers", self.anchor)
        with self.assertRaisesRegex(EnvBlocked, "石镐") as caught:
            drive(WindChargeBounce(), ex, state)
        self.assertEqual(caught.exception.wake_on, "cell_or_inventory_changed")
        self.assertEqual(ex.acts, [])
        self.assertEqual(state.count("wind_charge"), 1)


class ReadChiseledBookshelfTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()

    def test_java_1_21_11_bookshelf_recipes(self):
        woods = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "pale_oak",
                 "mangrove", "cherry", "crimson", "warped", "bamboo")
        for wood in woods:
            slab = f"{wood}_slab"
            with self.subTest(wood=wood):
                recipe = RECIPES[slab]
                self.assertEqual(recipe.ingredients, ((f"{wood}_planks", 3),))
                self.assertEqual(recipe.output, 6)
                self.assertTrue(recipe.requires_table)
                self.assertTrue(has_craft_materials("chiseled_bookshelf", {"oak_planks": 6, slab: 3}))
        for item, ingredients in (
            ("chiseled_bookshelf", {"#planks": 6, "#wooden_slabs": 3}),
            ("comparator", {"stone": 3, "redstone_torch": 3, "quartz": 1}),
        ):
            with self.subTest(item=item):
                recipe = RECIPES[item]
                self.assertEqual(dict(recipe.ingredients), ingredients)
                self.assertEqual(recipe.output, 1)
                self.assertTrue(recipe.requires_table)
        for slab in ("stone_slab", "bamboo_mosaic_slab"):
            self.assertFalse(has_craft_materials("chiseled_bookshelf", {"oak_planks": 6, slab: 3}))

    def test_goal_crafts_pair_and_recovers_carried_table_before_inserting_book(self):
        world = TrialsWorld(items={
            "quartz": 1, "redstone": 3, "stone": 3, "oak_planks": 12, "stick": 3, "book": 1, "crafting_table": 1,
        })
        ex, state = world.session()
        self.assertEqual(ReadChiseledBookshelf.blocked(state), "")
        bookshelf = GOAL_MAP["read_power_of_chiseled_bookshelf"]
        planner = RulePlanner(ledger=(bookshelf,))
        skill, why = planner.expand_objective_skill(state)
        self.assertIsInstance(skill, ReadChiseledBookshelf, why)
        drive(skill, ex, state)
        self.assertEqual(world.items["quartz"], 0)
        self.assertEqual(world.items["oak_planks"], 3)
        self.assertEqual(world.items["oak_slab"], 3)
        self.assertEqual(world.items["crafting_table"], 1)
        self.assertNotIn("crafting_table", world.blocks.values())
        self.assertEqual(world.items["book"], 0)
        comp = next(pos for pos, name in world.blocks.items() if name == "comparator")
        self.assertEqual(world.block_props[comp]["powered"], "true")
        self.assertEqual(skill.verify_done(state), "")

    def test_reuses_local_table_and_crafts_only_missing_torch_and_comparator(self):
        table = (1, 64, 0)
        world = TrialsWorld(blocks={table: "crafting_table"}, items={
            "quartz": 1, "redstone": 1, "stone": 3, "stick": 1, "redstone_torch": 2,
            "book": 1, "chiseled_bookshelf": 1,
        })
        ex, state = world.session()
        drive(ReadChiseledBookshelf(), ex, state)
        self.assertEqual(world.blocks[table], "crafting_table")
        self.assertEqual(world.items["redstone_torch"], 0)
        self.assertEqual(world.items["book"], 0)

    def test_slab_batch_must_leave_six_planks_for_the_bookshelf(self):
        for stock, blocked in (
            ({"oak_planks": 8}, True),
            ({"oak_planks": 9}, False),
            ({"oak_planks": 6, "warped_slab": 2, "birch_slab": 1}, False),
            ({"oak_planks": 6, "stone_slab": 3}, True),
        ):
            with self.subTest(stock=stock):
                _, state = TrialsWorld(items={"comparator": 1, "book": 1, "crafting_table": 1, **stock}).session()
                self.assertEqual(bool(ReadChiseledBookshelf.blocked(state)), blocked)

    def test_places_comparator_reads_facing_places_bookshelf_and_inserts_book(self):
        world = TrialsWorld(items={"comparator": 1, "chiseled_bookshelf": 1, "book": 1})
        ex, state = world.session()
        skill = ReadChiseledBookshelf(radius=16)
        drive(skill, ex, state)
        comp_pos = next(p for p, name in world.blocks.items() if name == "comparator")
        shelf_pos = next(p for p, name in world.blocks.items() if name == "chiseled_bookshelf")
        facing = world.block_props[comp_pos]["facing"]
        delta = {"north": (0, 0, -1), "south": (0, 0, 1), "east": (1, 0, 0), "west": (-1, 0, 0)}[facing]
        self.assertEqual(shelf_pos, (comp_pos[0] + delta[0], comp_pos[1] + delta[1], comp_pos[2] + delta[2]))
        self.assertEqual(world.items["book"], 0)
        self.assertEqual(world.block_props[shelf_pos]["books_stored"], 1)
        self.assertEqual(world.block_props[comp_pos]["powered"], "true")
        self.assertEqual(skill.verify_done(state), "")

    def test_moves_off_shelf_cell_when_comparator_input_points_at_player(self):
        world = TrialsWorld(pos=(0.5, 64.0, 0.5), items={"comparator": 1, "chiseled_bookshelf": 1, "writable_book": 1})
        # 强制比较器朝向指向玩家起始位置方向，验证放置书架前会自动让开不触发 blocked_by_self
        def force_toward_player(w, item, cell):
            if item == "comparator":
                dx, dz = 0 - cell[0], 0 - cell[2]
                facing = ("east" if dx > 0 else "west") if abs(dx) >= abs(dz) else ("south" if dz > 0 else "north")
                return {"facing": facing, "powered": "false"}
            return w._default_place_props(item, cell)
        world.place_props_fn = force_toward_player
        ex, state = world.session()
        skill = ReadChiseledBookshelf(radius=8)
        drive(skill, ex, state)
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(world.items["writable_book"], 0)


class PaleGardenWorld(TrialsWorld):
    """Heart loot is an entity until the bot reaches the landing cell."""

    def dig(self, pos, collect=True, *, stop_on=None):
        loot = "creaking_heart" if self._held_has_silk() else "resin_clump"
        before = self.items.get(loot, 0)
        result = super().dig(pos, collect=collect, stop_on=stop_on)
        if result["dug"] == "creaking_heart" and (gained := self.items.get(loot, 0) - before):
            self.items[loot] = before
            self.entities.append({
                "id": 100, "name": "item", "type": "item", "item": f"{loot}x{gained}",
                "pos": [pos[0] + 0.5, self.st["pos"][1], pos[2] + 0.5],
            })
        return result

    def move_to(self, *args, **kwargs):
        result = super().move_to(*args, **kwargs)
        for drop in self.entities[:]:
            if math.dist(self.st["pos"], drop["pos"]) <= 0.5:
                loot, count = drop["item"].rsplit("x", 1)
                self.items[loot] = self.items.get(loot, 0) + int(count)
                self.entities.remove(drop)
        return result


class TransplantCreakingHeartTests(unittest.TestCase):
    def setUp(self):
        reset_all_voxel_caches()
        reset_all_world_memos()

    def test_java_1_21_11_heart_recipes_require_a_table(self):
        for item, ingredients in (
            ("resin_block", {"resin_clump": 9}),
            ("creaking_heart", {"pale_oak_log": 2, "resin_block": 1}),
        ):
            with self.subTest(item=item):
                recipe = RECIPES[item]
                self.assertEqual(dict(recipe.ingredients), ingredients)
                self.assertEqual(recipe.output, 1)
                self.assertTrue(recipe.requires_table)

    def test_night_waits_for_day_unless_ready_to_place(self):
        world = TrialsWorld(blocks={(3, 64, 1): "creaking_heart"}, items={"pale_oak_log": 2})
        world.st.update(time_of_day=16000, biome="pale_garden")
        ex, state = world.session()
        with self.assertRaises(EnvBlocked) as ctx:
            drive(TransplantCreakingHeart(), ex, state)
        self.assertEqual(ctx.exception.wake_on, "day")
        self.assertEqual(ex.acts, [])

        del world.blocks[(3, 64, 1)]
        world.items["creaking_heart"] = 1
        drive(TransplantCreakingHeart(), ex, state)
        self.assertEqual(ex.acts.count("place"), 3)

    def test_second_anchor_finds_distant_hearts_and_uses_loot_to_craft_and_place(self):
        blocks = _flat_floor(x0=0, x1=145)
        hearts = {(134, 66, 0), (137, 66, 2), (139, 66, -2)}
        blocks.update(dict.fromkeys(hearts, "creaking_heart"))
        blocks.update({(x, 64, 3): "pale_oak_log" for x in range(134, 139)})
        world = PaleGardenWorld(blocks=blocks, items={"iron_axe": 1})
        world.silk_required_for_heart = True
        world.st["time_of_day"] = 1000
        ex, state = world.session()
        memo = memo_for(state)
        for x in (38, 94):
            memo.record_biome("pale_garden", pos=[x, 64, 0], dimension="overworld")

        skill = TransplantCreakingHeart(radius=16)
        steps = drive(skill, ex, state)

        visited = [s["pos"][0] for s in steps if s.get("landmark") == "pale_garden"]
        self.assertIn(38.5, visited)
        self.assertTrue(any(abs(x - 94.5) <= 4 for x in visited[visited.index(38.5) + 1:]))
        dug = {tuple(s["pos"]) for s in steps if s["op"] == "dig"}
        self.assertTrue(hearts <= dug)
        self.assertEqual(world.entities, [])
        self.assertEqual([s["item"] for s in steps if s["op"] == "craft"],
                         ["pale_oak_planks", "crafting_table", "resin_block", "creaking_heart"])
        self.assertEqual(sum(s["op"] == "place" and s.get("item") == "crafting_table" for s in steps), 1)
        self.assertEqual(world.items["resin_clump"], 0)
        mid, = (pos for pos, name in world.blocks.items() if name == "creaking_heart")
        for dy, name in ((-1, "pale_oak_log"), (0, "creaking_heart"), (1, "pale_oak_log")):
            cell = mid[0], mid[1] + dy, mid[2]
            self.assertEqual(world.get_block(cell), {"name": name, "properties": {"axis": "y"}})
        self.assertEqual(skill.verify_done(state), "")

    def test_landmark_resumes_light_hurt_but_hands_real_hazards_to_safety(self):
        for hp, distance, severity in (
            (19, None, None), (16, None, None), (16, 10, "soft"),
            (8, None, None), (16, 5, None), (16, None, "urgent"),
        ):
            with self.subTest(hp=hp, distance=distance, severity=severity):
                blocks = _flat_floor(x0=0, x1=66)
                blocks.update({(59, 64, 0): "creaking_heart", (60, 64, 1): "pale_oak_log",
                               (61, 64, 1): "pale_oak_log"})
                world = TrialsWorld(blocks=blocks, items={"diamond_axe": 1}, item_meta={
                    "diamond_axe": {"enchantments": [{"name": "silk_touch", "level": 1}]},
                })
                ex, state = world.session()
                memo_for(state).record_biome("pale_garden", pos=[54, 64, 0])
                move = world.move_to

                tripped = False

                def trip(*args, **kwargs):
                    nonlocal tripped
                    result = move(*args, **kwargs)
                    if not tripped:
                        tripped = True
                        world.st["health"] = hp
                        if hp == 16 and distance is None and severity is None:
                            world.st["on_ground"] = False
                        if distance is not None:
                            world.st["nearest_hostile"] = {"name": "zombie", "dist": distance}
                        if severity:
                            state.set_safety_intent({"kind": "flee", "severity": severity})
                    return result

                skill = TransplantCreakingHeart(radius=16)
                def land(_delay):
                    world.st["on_ground"] = True

                with (patch.object(world, "move_to", side_effect=trip),
                      patch("mcagent.skills.t2_trials_oriented.sleep", side_effect=land)):
                    if hp < 12 or distance == 5 or severity == "urgent":
                        with self.assertRaisesRegex(Replan, "地标分段导航遇险或受伤"):
                            drive(skill, ex, state)
                        self.assertEqual(ex.acts, ["move_to"])
                        self.assertFalse(memo_for(state).is_blocked((54, 64, 0), category="landmark"))
                        state.set_safety_intent(None)
                        world.st["health"] = 20
                        world.st.pop("nearest_hostile", None)
                        skill = TransplantCreakingHeart(radius=16)
                    drive(skill, ex, state)
                    self.assertEqual(ex.acts.count("place"), 3)
                    self.assertNotIn((59, 64, 0), world.blocks)

    def test_soft_pauses_retry_at_most_twice_on_the_saved_leg(self):
        world = TrialsWorld(blocks=_flat_floor(x0=0, x1=60))
        ex, state = world.session()
        memo_for(state).record_biome("pale_garden", pos=[54, 64, 0])

        def pause_without_progress(*_args, **_kwargs):
            state.set_safety_intent({"kind": "flee", "severity": "soft"})
            return {"pos": world.st["pos"]}

        with patch.object(world, "move_to", side_effect=pause_without_progress) as move:
            with self.assertRaisesRegex(Replan, "地标分段导航遇险或受伤"):
                drive(TransplantCreakingHeart(), ex, state)
        self.assertEqual(ex.acts, ["move_to"] * 3)
        self.assertEqual(move.call_args_list, [move.call_args_list[0]] * 3)
        self.assertEqual(state.safety_intent["severity"], "soft")

    def test_four_planks_make_a_table_without_consuming_the_placement_logs(self):
        world = TrialsWorld(items={"resin_clump": 9, "pale_oak_log": 4, "pale_oak_planks": 4})
        ex, state = world.session()
        steps = drive(TransplantCreakingHeart(), ex, state)
        self.assertEqual([s["item"] for s in steps if s["op"] == "craft"],
                         ["crafting_table", "resin_block", "creaking_heart"])
        self.assertEqual(world.items["pale_oak_log"], 0)
        self.assertEqual(state.count("crafting_table"), 1)
        mid, = (pos for pos, name in world.blocks.items() if name == "creaking_heart")
        for dy in (-1, 1):
            self.assertEqual(world.get_block((mid[0], mid[1] + dy, mid[2]))["name"], "pale_oak_log")

    def test_landmark_stays_bounded_when_mild_hurt_repeats(self):
        world = TrialsWorld(blocks=_flat_floor(x0=0, x1=60))
        ex, state = world.session()
        memo_for(state).record_biome("pale_garden", pos=[54, 64, 0])

        def hurt_without_progress(*_args, **_kwargs):
            world.st["health"] -= 1
            return {"pos": world.st["pos"]}

        with patch.object(world, "move_to", side_effect=hurt_without_progress):
            with self.assertRaisesRegex(Replan, "连续两段无进展"):
                drive(TransplantCreakingHeart(), ex, state)
        self.assertEqual(ex.acts, ["move_to"] * 2)

    def test_places_vertical_pale_oak_and_creaking_heart_axis_y(self):
        world = TrialsWorld(items={"pale_oak_log": 2, "creaking_heart": 1})
        ex, state = world.session()
        skill = TransplantCreakingHeart(radius=16)
        drive(skill, ex, state)
        mid = next(p for p, name in world.blocks.items() if name == "creaking_heart")
        bot, top = (mid[0], mid[1] - 1, mid[2]), (mid[0], mid[1] + 1, mid[2])
        self.assertEqual(world.blocks[bot], "pale_oak_log")
        self.assertEqual(world.blocks[top], "pale_oak_log")
        for cell in (bot, mid, top):
            self.assertEqual(world.block_props[cell]["axis"], "y")
        self.assertEqual(skill.verify_done(state), "")

    def test_pale_garden_anchor_silk_touch_harvests_heart_and_logs_then_places(self):
        blocks = _flat_floor(x0=0, x1=68, z0=-5, z1=5)
        blocks[(62, 64, 0)] = "creaking_heart"
        blocks[(63, 64, 0)] = "pale_oak_log"
        blocks[(63, 65, 0)] = "pale_oak_log"
        world = PaleGardenWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"diamond_axe": 1},
            item_meta={"diamond_axe": {"enchantments": [{"name": "silk_touch", "level": 1}]}},
        )
        world.silk_required_for_heart = True
        ex, state = world.session()
        memo_for(state).record_biome("pale_garden", pos=[60, 64, 0], dimension="overworld")
        self.assertEqual(TransplantCreakingHeart.blocked(state), "")
        skill = TransplantCreakingHeart(radius=16)
        steps = drive(skill, ex, state)
        self.assertTrue(any(s["op"] == "move_to" and s.get("landmark") == "pale_garden" for s in steps))
        self.assertGreaterEqual(ex.acts.count("dig"), 3)
        mid = next(p for p, name in world.blocks.items() if name == "creaking_heart")
        self.assertEqual(world.blocks[(mid[0], mid[1] - 1, mid[2])], "pale_oak_log")
        self.assertEqual(world.blocks[(mid[0], mid[1] + 1, mid[2])], "pale_oak_log")
        self.assertEqual(skill.verify_done(state), "")
        self.assertEqual(world.entities, [])

    def test_pale_garden_anchor_resin_craft_route_builds_heart_and_places(self):
        blocks = _flat_floor(x0=0, x1=68, z0=-5, z1=5)
        blocks[(62, 64, 1)] = "resin_clump"
        blocks[(62, 64, 2)] = "resin_clump"
        blocks[(62, 64, -1)] = "resin_clump"
        for i in range(4):
            blocks[(64, 64 + (i % 2), i // 2)] = "pale_oak_log"
        world = TrialsWorld(
            pos=(0.5, 64.0, 0.5),
            blocks=blocks,
            items={"iron_axe": 1, "crafting_table": 1},
        )
        ex, state = world.session()
        memo_for(state).record_biome("pale_garden", pos=[60, 64, 0], dimension="overworld")
        skill = TransplantCreakingHeart(radius=16)
        steps = drive(skill, ex, state)
        crafted = [s.get("item") for s in steps if s["op"] == "craft"]
        self.assertEqual(crafted, ["resin_block", "creaking_heart"])
        self.assertNotIn("crafting_table", world.blocks.values())
        self.assertEqual(state.count("crafting_table"), 1)
        mid = next(p for p, name in world.blocks.items() if name == "creaking_heart")
        self.assertEqual(world.blocks[(mid[0], mid[1] - 1, mid[2])], "pale_oak_log")
        self.assertEqual(world.blocks[(mid[0], mid[1] + 1, mid[2])], "pale_oak_log")
        self.assertEqual(skill.verify_done(state), "")

    def test_bag_resin_block_and_four_logs_crafts_and_places_without_landmark(self):
        world = TrialsWorld(
            blocks={(2, 64, 0): "crafting_table"},
            items={"resin_block": 1, "pale_oak_log": 4},
        )
        ex, state = world.session()
        self.assertEqual(TransplantCreakingHeart.blocked(state), "")
        skill = TransplantCreakingHeart(radius=16)
        steps = drive(skill, ex, state)
        self.assertTrue(any(s["op"] == "craft" and s.get("item") == "creaking_heart" for s in steps))
        self.assertEqual(skill.verify_done(state), "")

    def test_retries_when_creaking_heart_axis_initially_wrong(self):
        world = TrialsWorld(items={"pale_oak_log": 2, "creaking_heart": 1})
        heart_tries = {"n": 0}
        def props_fn(w, item, cell):
            if item == "creaking_heart":
                heart_tries["n"] += 1
                return {"axis": "x"} if heart_tries["n"] == 1 else {"axis": "y"}
            return {"axis": "y"}
        world.place_props_fn = props_fn
        ex, state = world.session()
        skill = TransplantCreakingHeart(radius=16)
        drive(skill, ex, state)
        self.assertEqual(heart_tries["n"], 2)
        self.assertEqual(skill.verify_done(state), "")

    def test_no_vertical_column_raises_env_blocked(self):
        ceiling = {(x, 65, z): "stone" for x in range(-5, 6) for z in range(-5, 6)}
        world = TrialsWorld(blocks=ceiling, items={"pale_oak_log": 2, "creaking_heart": 1})
        ex, state = world.session()
        with self.assertRaises(EnvBlocked):
            drive(TransplantCreakingHeart(radius=16), ex, state)


if __name__ == "__main__":
    unittest.main()
