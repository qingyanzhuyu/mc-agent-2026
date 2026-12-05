"""Plan and execute bounded trips to pending entries in the death ledger."""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from itertools import pairwise
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError, RequestDeadlineExceeded, request_deadline
from ..runtime import (
    Replan, State, _inv_fingerprint, has_equipped_armor, is_mine_night_window, is_night_shelter_window,
)
from .base import rec
from .camp_plan import ARMOR_BY_SLOT, SWORD_ORDER, armor_equip_slot_for
from .corpse_descent import DIRECT_DESCENT_STEPS, descent_budget_ready, descent_in_range, excavate_to_corpse
from .corpse_kit import STARTER_KIT_RADIUS, STARTER_KIT_SECONDS, prepare_starter_kit, starter_kit_possible
from .corpse_shore import build_corpse_pad
from .field import LocalMoveMiss, _drop_name, collect_drops, move_local, scan_entities
from .items import AIR, PICKAXE_ORDER, bare, best_pickaxe
from .mine_return import _blocks_open_ceiling, _dry_reentry_cells, _iron_stair_runs, _stair_edge, recorded_mine_waypoints
from .mine_shaft import saved_shaft_route
from . import nether_open
from .nav import (
    NavRouteBlocked, SegmentedRouteLimit, UnsafeSegmentedRoute, _dry_stance, _hop_stance, _stand_waypoint,
    _wet_block, move_segmented,
)
from .night_shelter import hostile_clear
from .observations import refresh_inventory
from .sightline import Cell, Point3, block_cell, feet_pos, point3
from .survival_food import inventory_food_restore
from .terrain_scan import WATERLOGGABLE_OR_SNOW_PROPS, section_names, terrain_blocks
from .voxel_cache import voxel_cache_for
from .world_memo import CORPSE_DESPAWN_S, CORPSE_LOAD_RADIUS, _is_valuable_lost_item, corpse_loaded, corpse_rejection, memo_for

_MAX_IMMEDIATE_DIST = 160.0
_MAX_LEDGER_DIST = 400.0
_HOSTILE_RETRY_S = 30.0
_ROUTE_RETRY_S = 60.0
_AFTER_FIRST_FAILURE_S = 181.0  # The auditor counts failures through 180 seconds inclusive.
_NEAR_RNG = 2
_NIGHT_GEARED_DIST = 96
_NIGHT_UNGEARED_DIST = 64
_RUSH_WINDOW_S = 60
_APPROACH_RESERVE_S = 30
_HOSTILE_DIST = 10.0
_CLOSE_PICKUP_DIST = 20.0
# Within 30 blocks a valuable corpse is worth running for even when the despawn budget looks gone.
_VALUABLE_CLOSE_PICKUP_DIST = 30.0
# 4 blocks/s on flat ground, discounted to 3 for detours, rubble and pickup.
_VALUABLE_WALK_PER_S = 3.0
VALUABLE_RECOVER_DIST = 48.0
_CORPSE_HOSTILE_DIST = 6.0
# Losing any of these to death is worth walking back for even at night and without starter supplies.
_MUST_RECOVER_ITEMS = frozenset({
    "diamond_pickaxe", "obsidian", "diamond", "lava_bucket", "flint_and_steel", "blaze_rod",
})
_SURFACE_SPEED = 4.0
_STAIR_SPEED = 2.5
_CUT_S_PER_TREAD = 8.0
_RECHECK_SITE_DIST = 48.0
_RESTART_LOOT = frozenset({"diamond_pickaxe", "bucket", "water_bucket", "lava_bucket", "iron_ingot"})
_RUSH_LOOT = frozenset({"iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots", "shield",
                        "diamond", "iron_pickaxe", "diamond_pickaxe", "bucket", "water_bucket", "lava_bucket"})

_APPROACH_FAILURES: WeakKeyDictionary[State, tuple[tuple[str, int, int], dict[int, float]]] = WeakKeyDictionary()


class _CorpseApproachHostile(Replan):
    """A fresh hostile observation stopped the approach."""



class _CorpseColumnBlocked(Replan):
    """A previously unknown column proved to have a roof."""


class _CorpseShoreFound(Replan):
    """The approach revealed a shallow water site."""


def _night_distance(state):
    return (_NIGHT_GEARED_DIST if has_equipped_armor(state) or any(state.count(s) for s in SWORD_ORDER)
            else _NIGHT_UNGEARED_DIST)


def must_recover_loot(items: Mapping[str, int]) -> bool:
    """Diamond tools/gear, obsidian, diamonds, the lava kit and blaze rods are walked back for unconditionally."""
    for name, count in items.items():
        if not isinstance(count, int) or count <= 0:
            continue
        item = bare(name)
        if item in _MUST_RECOVER_ITEMS or item.startswith(("diamond_", "netherite_")):
            return True
    return False


def valuable_walk_budget(distance: float, remaining_s: float) -> bool:
    """A valuable corpse is reachable while the ground route fits the loaded despawn budget.

    The walk is costed at 3 blocks/s: 4 blocks/s on flat ground discounted for detours and pickup.
    """
    return math.isfinite(distance) and remaining_s > 0 and distance <= remaining_s * _VALUABLE_WALK_PER_S


def _close_pickup_dist(must_recover: bool) -> float:
    return _VALUABLE_CLOSE_PICKUP_DIST if must_recover else _CLOSE_PICKUP_DIST


def _hostile_name_dist(st):
    hostile = st.get("nearest_hostile")
    if not isinstance(hostile, Mapping) or not hostile:
        return "", math.inf
    name = bare(hostile.get("name"))
    try:
        dist = float(hostile.get("dist", math.inf))
    except (TypeError, ValueError):
        dist = math.inf
    return name, dist if math.isfinite(dist) else math.inf


def _corpse_hostile_blocks(client, st, target, remaining, *, must_recover=False) -> str:
    """A single ordinary mob may be bypassed/fought; creepers or a pack still stop the approach."""
    name, dist = _hostile_name_dist(st)
    if not name or dist >= _HOSTILE_DIST:
        return ""
    if name == "creeper":
        return "苦力怕守尸"
    if client is None:
        return "敌怪数量未确认"
    try:
        rows = client.get_entities(radius=_HOSTILE_DIST, types=["hostile"]).get("entities") or ()
    except ApiError:
        return "敌怪数量未确认"
    near = [entity for entity in rows
            if isinstance(entity, Mapping) and entity.get("pos")
            and math.dist(point3(entity["pos"]), target) <= _CORPSE_HOSTILE_DIST]
    if any(bare(entity.get("name")) == "creeper" for entity in near):
        return "苦力怕守尸"
    if len(near) >= 2:
        return "多只敌怪守尸"
    if near and remaining <= _RUSH_WINDOW_S and not must_recover:
        return "剩余不足60秒且近敌未清"
    return ""


def _direct_height_ok(origin, cell):
    return cell[1] - _NEAR_RNG <= origin[1] <= cell[1] + DIRECT_DESCENT_STEPS


def _foot_center(cell: Cell) -> Point3:
    x, y, z = cell
    return x + 0.5, y, z + 0.5


def _nearby_cells(cell: Cell):
    x, y, z = cell
    for dx in range(-_NEAR_RNG, _NEAR_RNG + 1):
        for dz in range(-_NEAR_RNG, _NEAR_RNG + 1):
            for dy in (0, 1, -1):
                if dx * dx + dz * dz + dy * dy <= _NEAR_RNG ** 2:
                    yield x + dx, y + dy, z + dz


@dataclass(frozen=True, slots=True)
class CorpseRoute:
    target: Point3
    landing: Point3
    death_id: int
    recorded_at: float
    dist: float
    stairs: tuple[Cell, ...]
    remaining_s: float
    unloaded_eta: float
    delayed: bool
    excavate: bool
    probe_column: bool
    rush: bool
    pad: bool
    needs_starter_kit: bool = False
    must_recover: bool = False
    valuable_rush: bool = False


def _saved_route(shaft):
    route = saved_shaft_route(shaft)
    if route and (spine := shaft.get("diamond_spine")) and tuple(spine[0]) == route[-1]:
        route.extend(map(tuple, spine[1:]))
    return tuple(route)


def _mine_path(death, saved) -> tuple[Cell, ...]:
    target = tuple(death["pos"])
    route = tuple(map(tuple, death.get("mine_route", ())))
    if (route and route[-1] == target and len(set(route)) == len(route)
            and all(_stair_edge(a, b) for a, b in pairwise(route))):
        return route
    return saved[:saved.index(target) + 1] if target in saved[1:] else ()


def _dry_and_healthy(state, status) -> bool:
    intent = state.safety_intent
    urgent = intent.get("severity") == "urgent" if isinstance(intent, Mapping) else bool(intent)
    return (not state.in_safe_mode and status.get("ready") is not False and status.get("alive") is not False
            and status.get("on_ground") is not False and state.hp >= 14
            and not urgent
            and not state.has_contact_fire(status)
            and not any(status.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")))


def defer_corpse_for_safety(state, status, reason=None) -> None:
    """Keep the ledger on the delayed path when safety takes the dispatcher first."""
    if reason is None:
        if not _dry_and_healthy(state, status):
            reason = "血量或落脚不安全"
        elif not hostile_clear(status, _HOSTILE_DIST):
            reason = "10格内有敌怪"
        else:
            return
    dim = state.world_scope()[0]
    memo = memo_for(state)
    now = monotonic()
    for death in memo.death_ledger(dimension=dim):
        if death["status"] == "pending" and death["lost_items"]:
            memo.defer_corpse_recovery(dim, death["id"], reason, now=now)


def _corpse_terrain(state, dim, cell, origin, client, cells):
    cache = voxel_cache_for(state)
    if client is None or not corpse_loaded(origin, cell):
        return {p: cache.peek_block(p, dimension=dim) for p in cells}
    return terrain_blocks(client, cells, dimension=dim, cache=cache, opaque=False,
                          need_props=WATERLOGGABLE_OR_SNOW_PROPS, reason="捡尸前复核死亡点和近岸落脚格")


def _death_site(state, dim, cell, origin, client):
    x, y, z = cell
    cells = (*_hop_stance(cell), (x, y - 2, z))
    blocks = _corpse_terrain(state, dim, cell, origin, client, cells)
    feet, head, floor, below = (blocks.get(p, {}) for p in cells)
    if any(bare(b.get("name")) in ("lava", "flowing_lava") for b in (feet, head, floor)):
        card_hit("C-1305", "实测死亡点为岩浆，拒绝回收")
        return "死亡点有岩浆", False
    wet_feet, wet_head, wet_floor, wet_below = map(_wet_block, (feet, head, floor, below))
    if (wet_feet and (wet_head or wet_floor)) or (wet_floor and wet_below):
        card_hit("C-1305", "实测死亡点在深水，拒绝回收")
        return "死亡点在深水", True
    return "", wet_feet or wet_head or wet_floor


def _surface_landing(state, dim, cell, origin, night, client, wet) -> Cell | None:
    if not wet:
        return cell  # Unknown is not water evidence; segmented travel still validates the endpoint.
    if night:
        card_hit("C-1032", "夜间水中死亡点不派发回收")
        return None

    x, y, z = cell

    def horizontal_steps(p):
        return abs(p[0] - x) + abs(p[2] - z)

    candidates = [p for p in _nearby_cells(cell) if horizontal_steps(p)]
    blocks = _corpse_terrain(state, dim, cell, origin, client,
                            (p for candidate in candidates for p in _hop_stance(candidate)))
    landing = min((p for p in candidates if _dry_stance(blocks, p, shore=True)),
                  key=lambda p: (horizontal_steps(p) != 1, abs(p[1] - y), math.dist(origin, _foot_center(p))),
                  default=None)
    if landing is not None and horizontal_steps(landing) > 1:
        card_hit("C-1036", "白天水中死亡点使用两格内已确认干岸")
    return landing


def _death_column(state, dim, cell, origin, client):
    """Tri-state local evidence. Unknown/unloaded blocks are never a roof or open sky."""
    if dim != "overworld":
        return None
    x, y, z = cell
    overhead = [(x, y + dy, z) for dy in range(1, 21)]
    stance = _hop_stance(cell)
    cache = voxel_cache_for(state)
    blocks = {p: cache.peek_block(p, dimension=dim) for p in (*stance, *overhead)}
    if client is not None and corpse_loaded(origin, cell):
        names = section_names(client, (*stance, *overhead), reason="复核死亡点自身的净空与顶板", dimension=dim)
        if names:
            blocks.update({p: {"name": name} for p, name in names.items()})
        # Point reads are bounded when sections cannot supply evidence (older gateways).
        if not names:
            blocks.update(terrain_blocks(client, (*stance, *overhead), names=names, dimension=dim, cache=cache,
                                         reason="复核死亡点自身的净空与顶板", opaque=False))
    above = [bare((blocks.get(p) or {}).get("name")) for p in overhead]
    if any(n and n != "unknown" and _blocks_open_ceiling(n) for n in above):
        return "underground"
    if (all(n in AIR for n in above) and above[-1] == "air"
            and _dry_stance({p: b or {} for p, b in blocks.items()}, cell)):
        return "surface"
    return None


def _entry_prefix(state, shaft, saved, entries, origin, target):
    paths = [saved or (block_cell(shaft["entry"]),)] if shaft else []
    paths.extend(tuple(map(tuple, row["mine_route"])) for row in entries if row.get("mine_route"))
    paths.extend(tuple(map(block_cell, walk)) for walk in recorded_mine_waypoints(state))
    best, best_key = (), (math.inf, math.inf)
    for path in paths:
        if (not path or math.dist(path[0], origin) > _MAX_LEDGER_DIST or len(set(path)) != len(path)
                or not all(_stair_edge(a, b) for a, b in pairwise(path))):
            continue
        candidates = ((math.dist(tread, target), i) for i, tread in enumerate(path)
                      if descent_in_range(tread, target))
        distance, index = min(candidates, default=(math.inf, -1))
        key = (math.dist(path[0], target), distance)
        if index >= 0 and key < best_key:
            best, best_key = path[:index + 1], key
    return best


def _travel_eta(origin, target, landing, route, excavate):
    points = tuple(map(_foot_center, route)) if route else (landing,)
    outside, total = 0.0, 0.0
    entered = corpse_loaded(origin, target)
    a = origin
    for index, b in enumerate(points):
        leg = math.dist(a, b) / (_STAIR_SPEED if index else _SURFACE_SPEED)
        if not entered:
            # Find the first crossing even when both endpoints are outside the loading radius.
            dx, dz = b[0] - a[0], b[2] - a[2]
            x, z = a[0] - target[0], a[2] - target[2]
            length2 = dx * dx + dz * dz
            dot = x * dx + z * dz
            disc = dot * dot - length2 * (x * x + z * z - CORPSE_LOAD_RADIUS ** 2)
            t = (-dot - math.sqrt(disc)) / length2 if disc >= 0 and length2 else math.inf
            entered = 0 <= t <= 1
            outside += leg * t if entered else leg
        total += leg
        a = b
    if excavate:
        total += max(abs(a[1] - target[1]), abs(a[0] - target[0]) + abs(a[2] - target[2])) * _CUT_S_PER_TREAD
    return total - outside, outside


def plan_corpse_recovery(state, status, *, client=None, death_id=None) -> CorpseRoute | None:
    try:
        origin = feet_pos(status)
    except Replan:
        return None
    scope = state.world_scope()
    dim = scope[0]
    memo = memo_for(state)
    if dim == "overworld":
        decision = nether_open.nether_corpse_decision(state, memo, st=status, origin=origin)
        if decision is not None and decision["action"] == "abandon":
            nether_open.review_nether_corpses(state, memo, st=status, origin=origin)
        elif decision is not None and decision["action"] == "recover":
            card_hit("C-1636", "捡尸预规划保留下界回收窗口，不提前冷却")
    entries = memo.death_ledger(dimension=dim)
    if not entries or state.is_in_sealed_shelter():
        return None
    if client is None and state.terrain_view is not None:
        client = state.terrain_view._client
    now = monotonic()
    night = is_night_shelter_window(status)
    late = is_mine_night_window(status)
    healthy = _dry_and_healthy(state, status)
    clear = hostile_clear(status, _HOSTILE_DIST)
    supplied = best_pickaxe(state) or any(state.count(s) for s in SWORD_ORDER) or inventory_food_restore(state) >= 4
    shaft = memo.get_mine_shaft(dimension=dim)
    saved = _saved_route(shaft)

    for index, death in enumerate(entries):
        ident = death["id"]
        if death_id is not None and ident != death_id:
            continue
        cell = tuple(death["pos"])
        target = _foot_center(cell)
        distance = math.dist(origin, target)
        remaining = CORPSE_DESPAWN_S - death["loaded_s"]
        must = must_recover_loot(death["lost_items"])
        # Valuable loot is judged by the walk that fits the remaining loaded budget, not a fixed radius.
        valuable_walk = must and valuable_walk_budget(distance, remaining)
        rejection = corpse_rejection(
            death, origin, now, max(_MAX_LEDGER_DIST, distance) if valuable_walk else _MAX_LEDGER_DIST,
        )
        if rejection:
            if rejection == "unrecoverable_cause" and "lava" in death["cause"]:
                card_hit("C-1305", "死亡台账确认为岩浆死亡，拒绝回收")
            if rejection == "too_far":
                memo.defer_corpse_recovery(dim, ident, "超出台账回收400格", now=now)
            if rejection == "recovery_deferred" and distance > _close_pickup_dist(must):
                memo.abandon_corpse_approach(dim, ident, cutoff=_APPROACH_RESERVE_S)
            continue

        def defer(reason):
            memo.defer_corpse_recovery(dim, ident, reason, now=now)

        # Stamp the respawn-first planning pass so pickup seconds can be tuned later.
        if state.respawn_corpse == (state.death_epoch, dim, ident):
            memo.note_corpse_respawn(dim, ident, now=now)
        close = _close_pickup_dist(must)
        if distance > close and remaining < _APPROACH_RESERVE_S:
            memo.abandon_corpse_approach(dim, ident, cutoff=_APPROACH_RESERVE_S)
            continue
        if distance <= close and remaining < _APPROACH_RESERVE_S:
            if must and distance > _CLOSE_PICKUP_DIST:
                card_hit("C-1538", f"贵重掉落距{distance:.0f}格、剩{remaining:.0f}秒，30格内不放弃继续冲")
            elif distance <= _CLOSE_PICKUP_DIST:
                card_hit("C-1516", "离尸体不足20格，剩余不足30秒也继续冲过去捡")
        critical_window = (index == 0 and distance <= _MAX_IMMEDIATE_DIST and remaining > _RUSH_WINDOW_S
                           and now <= death["recorded_at"] + CORPSE_DESPAWN_S
                           and any(death["lost_items"].get(item, 0) > death["recovered_items"].get(item, 0)
                                   for item in _RUSH_LOOT))
        rush = critical_window and not death.get("recovery_retry_at")
        delayed = index > 0 or bool(death.get("deferred_reason")) or distance > _MAX_IMMEDIATE_DIST
        # Wall age affects the one-shot respawn priority, not the loaded despawn budget.
        if (state.respawn_corpse == (state.death_epoch, dim, ident)
                and now > death["recorded_at"] + CORPSE_DESPAWN_S):
            card_hit("C-1305", "重生时尸点已超过五分钟，改走原台账延后回收")
            if not death.get("deferred_reason"):
                defer("死亡已超过五分钟，等待延后回收")
            delayed = True
        if not healthy:
            defer("血量或落脚不安全")
            continue
        if not clear:
            # A single ordinary mob beside the corpse is bypassed or fought; only a pack or a
            # creeper warrants giving up the current approach.
            blocked = (_corpse_hostile_blocks(client, status, target, remaining, must_recover=must)
                       if must else "10格内有敌怪")
            if blocked:
                defer(blocked)
                continue
        night_limit = _night_distance(state)
        if night and distance > night_limit:
            if valuable_walk:
                card_hit("C-1538", f"贵重掉落距{distance:.0f}格在剩余{remaining:.0f}秒×3格预算内，夜间也去")
            else:
                defer(f"夜间死亡点超过{night_limit}格")
                continue
        if delayed and valuable_walk and (late or not supplied):
            card_hit("C-1516", f"贵重掉落距{distance:.0f}格，不再等补镐补粮，立即回收")
        if delayed and not rush and not valuable_walk and (late or not supplied):
            if must and distance <= VALUABLE_RECOVER_DIST:
                card_hit("C-1516", f"贵重掉落距{distance:.0f}格，不再等补镐补粮，立即回收")
            else:
                if not death.get("deferred_reason"):
                    defer("等待安全白天和镐、剑或随身补粮")
                continue

        hazard, wet = _death_site(state, dim, cell, origin, client)
        if hazard:
            defer(hazard)
            continue
        route = _mine_path(death, saved)
        landing, excavate, probe_column, pad = cell, False, False, False
        needs_starter_kit = False
        if route and rush and not wet and not must and not descent_budget_ready(state):
            needs_starter_kit = starter_kit_possible(state, origin, client)
            if needs_starter_kit:
                card_hit("C-1401", "已知矿道空手重生，计划下井前就地补起步装备")
        if not route:
            column = _death_column(state, dim, cell, origin, client)
            if column == "underground":
                # C-1140's ordinary prefix-based excavation still waits for daylight.
                route = () if late else _entry_prefix(state, shaft, saved, entries, origin, cell)
                budget_ready = descent_budget_ready(state)
                direct = not route and (rush or not late and critical_window) and _direct_height_ok(origin, cell)
                # Valuable loot is walked to immediately; gathering a whole starter kit first burns
                # most of the five-minute budget and is done only after the pickup attempt.
                needs_starter_kit = ((route or direct) and rush and not budget_ready and not must
                                     and starter_kit_possible(state, origin, client))
                if needs_starter_kit and route:
                    card_hit("C-1401", "旧矿梯井口空手重生，放行先补起步装备再下井")
                if not ((route or direct) and (budget_ready or needs_starter_kit or must)):
                    defer("地下无安全开凿条件，缺少可达井口或新矿梯的封口和返程余量")
                    continue
                excavate = True
            else:
                # Missing column evidence does not classify a slope as underground.
                # Navigation may probe it only by walking observed dry stances.
                probe_column = dim == "overworld" and column is None
                landing = _surface_landing(state, dim, cell, origin, night, client, wet)
                if landing is None:
                    pad = wet and not night and bool(state.count("cobblestone"))
                    if not pad:
                        if wet and not night:
                            card_hit("C-1032", "水中死亡点没有已确认近岸干地，也无垫块")
                        defer("死亡点附近未确认可用干岸")
                        continue
                    landing = cell
        if route and not excavate and block_cell(origin) in route:
            route = route[route.index(block_cell(origin)):]
        direct = excavate and not route
        loaded_eta, unloaded_eta = _travel_eta(origin, target, _foot_center(landing), route, excavate and not direct)
        # A new cut has no reliable per-tread ETA before observations; the live stop-loss still applies.
        # Inside the close radius there is no useful reserve: run for the corpse and pick it up.
        if (not direct and distance > close
                and remaining < loaded_eta + _APPROACH_RESERVE_S):
            defer("剩余加载时间不足以到达")
            continue
        if state.world_scope() != scope:
            return None
        return CorpseRoute(target, _foot_center(landing), ident, death["recorded_at"], distance, route,
                           remaining, unloaded_eta, delayed and not rush, excavate, probe_column, rush, pad,
                           needs_starter_kit=needs_starter_kit, must_recover=must, valuable_rush=valuable_walk)
    return None


def _equip_recovered(ex, state, inv, gained, equipped):
    armor = inv.get("armor") or {}
    for slot_items in ARMOR_BY_SLOT.values():
        best = next((item for item in slot_items if state.count(item)), None)
        if best not in gained:
            continue
        slot = armor_equip_slot_for(best)
        current = armor.get(slot) or (armor.get("chest") if slot == "torso" else None) or {}
        if bare(current.get("name")) != best:
            receipt = ex.equip(best, slot)
            card_hit("C-987", "捡回护甲立即穿戴")
            yield rec("equip", receipt, item=best, slot=slot)
    for order in (PICKAXE_ORDER, SWORD_ORDER):
        best = next((item for item in order if state.count(item)), None)
        if best in gained:
            yield rec("equip", ex.equip(best, "hand"), item=best, slot="hand")
            equipped[order] = best


def recover_corpse(ex, state, status, dim, memo, *, death_id=None):
    scope = state.world_scope()
    history = _APPROACH_FAILURES.get(state)
    if history is None or history[0] != scope:
        history = scope, {}
        _APPROACH_FAILURES[state] = history
    failures = history[1]
    # A dispatched attempt breaks the streak even if fresh observations veto the route.
    previous_failure = failures.pop(death_id, None) if death_id is not None else None
    plan = plan_corpse_recovery(state, status, client=ex.client, death_id=death_id)
    if plan is None or scope[0] != dim or state.world_scope() != scope:
        raise Replan("死亡点距离、时限或安全路线不满足回收条件")
    if death_id is None:
        previous_failure = failures.pop(plan.death_id, None)
    if 80 < plan.dist <= _MAX_IMMEDIATE_DIST:
        card_hit("C-987", "160格内按路程估时回收")
    if is_night_shelter_window(status) and plan.dist > 40:
        card_hit("C-1344", f"夜间装备回收扩至{_night_distance(state)}格：尸点距{plan.dist:.0f}格（C-1323）")
    started = monotonic()
    # Bound the attempt independently of the ledger timer (which stops outside loaded chunks).
    deadline = started + plan.remaining_s + plan.unloaded_eta
    # Inside the close radius there is no useful 30-second reserve: run for the corpse and pick it up.
    close = _close_pickup_dist(plan.must_recover)
    close_run = plan.dist <= close
    approach_deadline = deadline if close_run else deadline - _APPROACH_RESERVE_S
    epoch = ex._preempt_epoch
    approaching = True
    safe_pos, retreat = feet_pos(status), None
    initial = _inv_fingerprint(refresh_inventory(ex, state)) or {}
    inventory = initial
    kit_origin = safe_pos
    equipped = {}
    cooldown = _ROUTE_RETRY_S
    matched_loot = False
    late_on_dispatch = is_mine_night_window(status)
    probe_column = plan.probe_column
    wet_approach = plan.pad or plan.landing != plan.target
    # The ledger's simulation radius is not proof the gateway can read this cell yet.
    recheck_site = math.hypot(safe_pos[0] - plan.target[0], safe_pos[2] - plan.target[2]) > _RECHECK_SITE_DIST

    def check(st):
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("回收装备途中角色状态变化或安全抢占")
        if (approaching and math.dist(feet_pos(st), plan.target) > close
                and memo.abandon_corpse_approach(dim, plan.death_id, cutoff=_APPROACH_RESERVE_S,
                                                deadline_reached=monotonic() >= approach_deadline)):
            raise Replan("回收装备途中触及30秒止损线")
        if (not _dry_and_healthy(state, st) or monotonic() >= deadline
                or memo.corpse_status(dim, plan.death_id) in (None, "expired", "abandoned")
                or ((plan.delayed or (plan.stairs and (plan.excavate or not plan.rush and not late_on_dispatch)))
                    and is_mine_night_window(st)
                    and not (plan.must_recover and (plan.valuable_rush or plan.dist <= VALUABLE_RECOVER_DIST)))
                or (is_night_shelter_window(st)
                    and ((plan.dist > _night_distance(state) and not plan.valuable_rush) or wet_approach))):
            raise Replan("回收装备途中落脚、血量、时段或剩余时间已不安全")

    def check_cut(st):
        nonlocal cooldown
        check(st)
        if not hostile_clear(st, _HOSTILE_DIST):
            cooldown = _HOSTILE_RETRY_S
            raise _CorpseApproachHostile("下阶回收途中遇近敌，停止开凿")

    def guard():
        nonlocal safe_pos, retreat, cooldown, probe_column, recheck_site
        st = state.refresh_status(ex.client, max_age_s=0)
        check(st)
        if not hostile_clear(st, _HOSTILE_DIST):
            remaining = memo.corpse_remaining(dim, plan.death_id)
            blocked = _corpse_hostile_blocks(
                ex.client, st, plan.target, plan.remaining_s if remaining is None else remaining,
                must_recover=plan.must_recover,
            )
            if blocked:
                cooldown = _HOSTILE_RETRY_S
                try:
                    pos = feet_pos(st)
                    haven = safe_pos if block_cell(pos) != block_cell(safe_pos) else retreat
                    if haven is not None:
                        try:
                            yield from move_local(ex, state, haven, rng=0.4, max_distance=12, retries=0,
                                                  stop_on=("hurt", "death"))
                        except LocalMoveMiss:
                            haven = None
                    if haven is None:
                        from .escape import escape_hazard_step

                        yield from escape_hazard_step(ex, state, "flee")
                finally:
                    card_hit("C-1036", "途中遇近敌，停止接近死亡点")
                raise _CorpseApproachHostile(f"回收装备途中遇近敌，停止拾取（{blocked}）")
            card_hit("C-1516", "尸体 6 格内只有单只普通怪，继续绕行或交给反击")
        pos = feet_pos(st)
        if ((probe_column or recheck_site)
                and math.hypot(pos[0] - plan.target[0], pos[2] - plan.target[2]) <= _RECHECK_SITE_DIST):
            cell = block_cell(plan.target)
            if recheck_site:
                recheck_site = False
                hazard, wet = _death_site(state, dim, cell, pos, ex.client)
                if hazard:
                    raise Replan(hazard)
                if wet and not (plan.stairs or plan.excavate or wet_approach):
                    raise _CorpseShoreFound("接近后确认死亡点在浅水")
            if probe_column:
                probe_column = False
                if _death_column(state, dim, cell, pos, ex.client) == "underground":
                    raise _CorpseColumnBlocked("接近后确认死亡点有顶板")
        if block_cell(pos) != block_cell(safe_pos):
            retreat, safe_pos = safe_pos, pos
        return pos

    def guarded(steps):
        for step in steps:
            yield step
            yield from guard()

    def approach_near(origin, anchor):
        origin_cell = block_cell(origin)
        if (math.dist(origin, anchor) <= _NEAR_RNG
                and _stand_waypoint(ex, state, dim, [origin_cell], shore=True) is not None):
            card_hit("C-1102", "精确落点不可达，站在两格内干地拾取")
            return True
        candidates = sorted((p for p in _nearby_cells(block_cell(anchor)) if p != block_cell(anchor)),
                            key=lambda p: (math.dist(anchor, _foot_center(p)), math.dist(origin, _foot_center(p))))
        for _ in range(2):
            landing = _stand_waypoint(ex, state, dim, candidates, shore=True, reason="捡尸复核两格内干地")
            if landing is None:
                break
            try:
                st = yield from move_segmented(ex, state, landing, rng=0, deadline=move_deadline(),
                                               shore_on_wet=False, widen_dry_corridor=True)
            except NavRouteBlocked:
                yield from guard()
                candidates.remove(block_cell(landing))
                continue
            pos = feet_pos(st)
            if (math.dist(pos, anchor) <= _NEAR_RNG
                    and _stand_waypoint(ex, state, dim, [block_cell(pos)], shore=True) is not None):
                card_hit("C-1102", "精确落点不可达，改走两格内已确认干地拾取")
                return True
            candidates.remove(block_cell(landing))
        return False

    def move_deadline():
        return approach_deadline if approaching and math.dist(safe_pos, plan.target) > close else deadline


    def travel(dest, *, near=None, surface=False):
        try:
            yield from move_segmented(ex, state, dest, rng=0, deadline=move_deadline(), shore_on_wet=False,
                                      widen_dry_corridor=surface)
        except NavRouteBlocked:
            if near is None:
                raise
            origin = yield from guard()
            if not (yield from approach_near(origin, near)):
                raise

    def resupply_before_descent():
        kit_deadline = min(monotonic() + STARTER_KIT_SECONDS, approach_deadline)
        hp, hurt_at = state.hp, state.last_hurt_at

        def check_kit():
            st = state.refresh_status(ex.client, max_age_s=0)
            check_cut(st)
            if monotonic() >= kit_deadline:
                raise Replan("捡尸起步补给已用完时间预算")
            if state.hp < hp or state.last_hurt_at > hurt_at:
                raise _CorpseApproachHostile("捡尸起步补给期间受伤")
            return st

        with closing(prepare_starter_kit(ex, state, kit_origin, deadline=kit_deadline, check=check_kit)) as kit:
            while True:
                try:
                    # Limit each request, without holding the budget across a scheduler yield.
                    with request_deadline(kit_deadline, monotonic, optional=False):
                        step = next(kit)
                except StopIteration:
                    break
                except RequestDeadlineExceeded as exc:
                    if monotonic() >= approach_deadline:
                        reason = ("回收装备途中剩余时间已用完" if close_run
                                  else "回收装备途中触及30秒止损线")
                    else:
                        reason = "捡尸起步补给已用完时间预算"
                    raise Replan(reason) from exc
                yield step
        # Starter materials are not loot; keep any valuable items picked up on the way.
        for item, count in (_inv_fingerprint(state.inventory) or {}).items():
            if not _is_valuable_lost_item(item) and count > initial.get(item, 0):
                initial[item] = count
        return (yield from guard())

    def cut_direct():
        target = block_cell(plan.target)
        start = yield from guard()
        if not _direct_height_ok(start, target):
            raise Replan("死亡点有顶板且缺少可逆的新矿梯开凿条件")
        refresh_inventory(ex, state)
        if not descent_budget_ready(state):
            if plan.must_recover:
                # Gathering a pick, planks and a table eats most of the five minutes;
                # valuable loot is worth the walk first and supply afterwards.
                card_hit("C-1516", "贵重掉落不先补起步装备，缺开凿材料则本次止损待下轮")
                raise Replan("贵重掉落优先赶到尸点，缺少可逆开凿的封口和返程材料")
            if not plan.rush or math.dist(start, kit_origin) > STARTER_KIT_RADIUS:
                raise Replan("死亡点有顶板且缺少可逆的新矿梯开凿条件")
            card_hit("C-1368", "地下抢救缺镐或封口圆石，先就地补起步装备")
            start = yield from resupply_before_descent()
            if not descent_budget_ready(state) or not _direct_height_ok(start, target):
                raise Replan("补给后未确认新矿梯的封口、返程余量或开凿高度")
        dx, dz = start[0] - plan.target[0], start[2] - plan.target[2]
        offset = math.hypot(dx, dz)
        # Walk the surface part of the route before cutting. Arrive offset from the roof,
        # with enough horizontal room for the descent; never dig vertically from above.
        stand_off = min(30, max(4, int(start[1] - target[1]) + 1))
        if offset > stand_off + 1:
            aim = (plan.target[0] + dx * stand_off / offset, start[1],
                   plan.target[2] + dz * stand_off / offset)
            yield from guarded(move_segmented(
                ex, state, aim, rng=0, deadline=move_deadline(), shore_on_wet=False, widen_dry_corridor=True,
                reached=lambda st: math.hypot(st["pos"][0] - plan.target[0], st["pos"][2] - plan.target[2])
                <= stand_off + 1,
            ))
            start = yield from guard()
        yield from guarded(excavate_to_corpse(ex, state, block_cell(start), target,
                                              check_cut, max_steps=DIRECT_DESCENT_STEPS, allow_night=plan.rush))

    def shore():
        return (yield from build_corpse_pad(ex, state, dim, block_cell(plan.target), guard=guard,
                                           travel=lambda dest: guarded(travel(dest, surface=True))))

    def confirm_pickup(inv):
        nonlocal inventory, matched_loot
        after = _inv_fingerprint(inv) or {}
        gained = {bare(name): count - inventory.get(name, 0) for name, count in after.items()
                  if count > inventory.get(name, 0)}
        inventory = after
        if gained:
            matched_loot = memo.record_corpse_pickup(dim, plan.death_id, gained, now=monotonic(),
                                                     distance=plan.dist) or matched_loot
            yield from guarded(_equip_recovered(ex, state, inv, gained, equipped))
        return gained

    def walk_pad_edge(pos):
        x, y, z = pad_landing
        dx, dz = pos[0] - x, pos[2] - z
        # Keep the 0.6-wide player entirely on the same checked support block.
        delta = max(abs(dx), abs(dz), 0.19)
        edge = (x + dx / delta * 0.19, y, z + dz / delta * 0.19)
        origin = yield from guard()
        cell = block_cell(pad_landing)
        if block_cell(origin) != cell:
            yield from guarded(travel(pad_landing))
        if _stand_waypoint(ex, state, dim, [cell], shore=True) is None:
            raise Replan("拾取前未确认垫块承重和净空")
        try:
            yield from move_local(ex, state, edge, rng=0, max_distance=1, retries=0, stop_on=("hurt", "death"),
                                  check_start=check)
            card_hit("C-1344", "从圆石站位格内贴近水面掉落，不进入水中（C-1323）")
        except LocalMoveMiss:
            pass  # The actual pickup is checked via the bag, including after a partial move.

    pad_landing = None

    try:
        if plan.stairs:
            route = plan.stairs
            if plan.needs_starter_kit and not descent_budget_ready(state):
                card_hit("C-1401", "已知矿梯缺封口或返程物资，下井前先补起步装备")
                yield from resupply_before_descent()
                if not descent_budget_ready(state):
                    raise Replan("补给后未确认旧矿梯的封口和返程余量")
            here = block_cell(safe_pos)
            start = route.index(here) if here in route else 0
            if here != route[start]:
                yield from guarded(travel(_foot_center(route[start]), surface=True))
            for begin, end in _iron_stair_runs(route, start, len(route) - 1):
                if not _dry_reentry_cells(ex, route[begin], route[begin + 1:end + 1]):
                    raise Replan("旧矿道有阻塞、流体或缺少承重，停止地下回收")
                yield from guard()
                if begin == start:
                    card_hit("C-987", "沿已记矿道回地下死亡点")
                near = plan.target if not plan.excavate and end == len(route) - 1 else None
                yield from guarded(travel(_foot_center(route[end]), near=near))
            if plan.excavate:
                yield from guarded(excavate_to_corpse(ex, state, route[-1], block_cell(plan.target), check_cut, prefix=route))
        elif plan.excavate:
            yield from cut_direct()
        elif plan.pad:
            pad_landing = yield from shore()
        else:
            if plan.landing != plan.target:
                card_hit("C-1032", "白天水中死亡点仅从已确认干岸回收")
            try:
                yield from guard()
                yield from guarded(travel(plan.landing, near=plan.target, surface=True))
            except _CorpseColumnBlocked:
                if not plan.rush:
                    raise Replan("接近后确认死亡点有顶板，等待按矿道回收") from None
                yield from cut_direct()
            except _CorpseShoreFound:
                probe_column = False
                wet_approach = True
                cell = block_cell(plan.target)
                pos = feet_pos(state.st)
                if is_night_shelter_window(state.st):
                    raise Replan("夜间不靠近浅水死亡点") from None
                landing = _surface_landing(state, dim, cell, pos, False, ex.client, True)
                if landing is not None:
                    yield from guarded(travel(_foot_center(landing), near=plan.target, surface=True))
                elif state.count("cobblestone"):
                    pad_landing = yield from shore()
                else:
                    raise Replan("死亡点附近未确认可用干岸") from None

        yield from guard()
        approaching = False
        # Walking onto the death cell can collect items before the scan.
        yield from confirm_pickup(refresh_inventory(ex, state))
        attempted = set()
        for _ in range(40):
            yield from guard()
            scan = scan_entities(ex, state, "item", radius=12, limit=40)
            if scan.get("ready") is not True:
                raise Replan("掉落实体尚未加载")
            target = min(((item, ent) for ent in scan["entities"] if ent["id"] not in attempted
                          and (item := _drop_name(ent)) and math.dist(point3(ent["pos"]), plan.target) <= 12),
                         key=lambda row: 0 if row[0] in _RESTART_LOOT else 1 if _is_valuable_lost_item(row[0]) else 2,
                         default=None)
            if target is None:
                break
            item, entity = target
            if not attempted and item in _RESTART_LOOT:
                card_hit("C-1305", "优先捡回钻石镐、桶和铁锭")
            attempted.add(entity["id"])
            walk = None
            if pad_landing is not None:
                pos = point3(entity["pos"])
                if math.dist(pos, pad_landing) <= 1.65 and _death_site(
                    state, dim, block_cell(pos), safe_pos, ex.client,
                )[1]:
                    walk = walk_pad_edge
            yield from guarded(collect_drops(ex, state, item, radius=12, max_targets=1, observed=[entity],
                                            walk_to_drop=walk))
            gained = yield from confirm_pickup(state.inventory)  # collect_drops already refreshed the bag.
            if len(gained) > 1:
                card_hit("C-1344", "一次接近捡回多类物品，重扫实体而非追逐旧ID（C-1323）")

        # Both tools use the same slot. Leave the best recovered sword in hand for the exit.
        if PICKAXE_ORDER in equipped and SWORD_ORDER in equipped:
            held = state.inventory.get("held") or {}
            sword = equipped[SWORD_ORDER]
            if bare(held.get("name")) != sword:
                yield from guarded(_equip_hand(ex, sword))
        if not matched_loot:
            raise Replan("未确认拾取本条台账的贵重掉落")
        if memo.corpse_status(dim, plan.death_id) == "pending":
            memo.defer_corpse_recovery(dim, plan.death_id, "仍有贵重掉落未确认拾取",
                                       now=monotonic(), cooldown_s=_ROUTE_RETRY_S)
    except (Replan, ApiError) as err:
        if state.world_scope() == scope:
            now = monotonic()
            if approaching and ex._preempt_epoch == epoch and now >= approach_deadline:
                pos = state.pos
                if pos is not None and math.dist(pos, plan.target) > close:
                    memo.abandon_corpse_approach(dim, plan.death_id, cutoff=_APPROACH_RESERVE_S,
                                                deadline_reached=True)
            route_blocked = isinstance(err, NavRouteBlocked) and not isinstance(
                err, (SegmentedRouteLimit, UnsafeSegmentedRoute),
            )
            if (approaching and ex._preempt_epoch == epoch
                    and (route_blocked or isinstance(err, _CorpseApproachHostile))
                    and memo.corpse_status(dim, plan.death_id) == "pending"):
                failures[plan.death_id] = now
                if previous_failure is not None and previous_failure + _AFTER_FIRST_FAILURE_S > now + cooldown:
                    cooldown = previous_failure + _AFTER_FIRST_FAILURE_S - now
                    card_hit("C-1041", "同一尸点连续接近失败，退避至首次失败移出180秒窗口")
            memo.defer_corpse_recovery(dim, plan.death_id, str(err), now=now, cooldown_s=cooldown)
        raise

    recovered = sorted(name for name, count in inventory.items() if count > initial.get(name, 0))
    yield rec("corpse_recovery", {"dist": plan.dist, "age_s": started - plan.recorded_at, "recovered": recovered})
    return {"mode": "recover_corpse", "death_id": plan.death_id}


def _equip_hand(ex, item):
    yield rec("equip", ex.equip(item, "hand"), item=item, slot="hand")
