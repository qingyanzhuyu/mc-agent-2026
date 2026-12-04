"""Plan and execute bounded trips to pending entries in the death ledger."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan, State, _inv_fingerprint, is_mine_night_window, is_night_shelter_window
from .base import rec
from .camp_plan import ARMOR_BY_SLOT, SWORD_ORDER, armor_equip_slot_for
from .corpse_descent import descent_budget_ready, descent_in_range, excavate_to_corpse
from .field import LocalMoveMiss, _drop_name, collect_drops, move_local, scan_entities
from .items import AIR, PICKAXE_ORDER, bare, best_pickaxe
from .mine_return import _blocks_open_ceiling, _dry_reentry_cells, _iron_stair_runs, _stair_edge, recorded_mine_waypoints
from .mine_shaft import saved_shaft_route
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
_NIGHT_DIST = 40.0
_HOSTILE_DIST = 10.0
_SURFACE_SPEED = 4.0
_STAIR_SPEED = 2.5
_CUT_S_PER_TREAD = 8.0
_RECHECK_SITE_DIST = 48.0
_RESTART_LOOT = frozenset({"diamond_pickaxe", "bucket", "water_bucket", "lava_bucket", "iron_ingot"})

_APPROACH_FAILURES: WeakKeyDictionary[State, tuple[tuple[str, int, int], dict[int, float]]] = WeakKeyDictionary()


class _CorpseApproachHostile(Replan):
    """A fresh hostile observation stopped the approach."""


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
    if landing is None:
        card_hit("C-1032", "水中死亡点没有已确认的近岸干地，不派发回收")
    elif horizontal_steps(landing) > 1:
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
        rejection = corpse_rejection(death, origin, now, _MAX_LEDGER_DIST)
        if rejection:
            if rejection == "unrecoverable_cause" and "lava" in death["cause"]:
                card_hit("C-1305", "死亡台账确认为岩浆死亡，拒绝回收")
            if rejection == "too_far":
                memo.defer_corpse_recovery(dim, ident, "超出台账回收400格", now=now)
            continue

        def defer(reason):
            memo.defer_corpse_recovery(dim, ident, reason, now=now)

        cell = tuple(death["pos"])
        target = _foot_center(cell)
        distance = math.dist(origin, target)
        delayed = index > 0 or bool(death.get("deferred_reason")) or distance > _MAX_IMMEDIATE_DIST
        # Wall age affects the one-shot respawn priority, not the loaded despawn budget.
        if (state.respawn_corpse == (state.death_epoch, dim, ident)
                and now > death["recorded_at"] + CORPSE_DESPAWN_S):
            card_hit("C-1305", "重生时尸点已超过五分钟，改走原台账延后回收")
            if not death.get("deferred_reason"):
                defer("死亡已超过五分钟，等待延后回收")
            delayed = True
        if not healthy or not clear:
            defer("血量或落脚不安全" if not healthy else "10格内有敌怪")
            continue
        if night and distance > _NIGHT_DIST:
            defer("夜间死亡点超过40格")
            continue
        if delayed and (late or not supplied):
            if not death.get("deferred_reason"):
                defer("等待安全白天和镐、剑或随身补粮")
            continue

        hazard, wet = _death_site(state, dim, cell, origin, client)
        if hazard:
            defer(hazard)
            continue
        route = _mine_path(death, saved)
        landing, excavate, probe_column = cell, False, False
        if not route:
            column = _death_column(state, dim, cell, origin, client)
            if column == "underground":
                route = _entry_prefix(state, shaft, saved, entries, origin, cell)
                if late or not route or not descent_budget_ready(state):
                    defer("地下无已验路线，等待白天、已知井口及封口和返程余量")
                    continue
                excavate = True
            else:
                # Missing column evidence does not classify a slope as underground.
                # Navigation may probe it only by walking observed dry stances.
                probe_column = dim == "overworld" and column is None
                landing = _surface_landing(state, dim, cell, origin, night, client, wet)
                if landing is None:
                    defer("死亡点附近未确认可用干岸")
                    continue
        if route and not excavate and block_cell(origin) in route:
            route = route[route.index(block_cell(origin)):]
        remaining = CORPSE_DESPAWN_S - death["loaded_s"]
        loaded_eta, unloaded_eta = _travel_eta(origin, target, _foot_center(landing), route, excavate)
        if remaining <= loaded_eta:
            defer("剩余加载时间不足以到达")
            continue
        if state.world_scope() != scope:
            return None
        return CorpseRoute(target, _foot_center(landing), ident, death["recorded_at"], distance, route,
                           remaining, unloaded_eta, delayed, excavate, probe_column)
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
    started = monotonic()
    # Bound the attempt independently of the ledger timer (which stops outside loaded chunks).
    deadline = started + plan.remaining_s + plan.unloaded_eta
    epoch = ex._preempt_epoch
    approaching = True
    safe_pos, retreat = feet_pos(status), None
    initial = _inv_fingerprint(refresh_inventory(ex, state)) or {}
    inventory = initial
    equipped = {}
    cooldown = _ROUTE_RETRY_S
    matched_loot = False
    late_on_dispatch = is_mine_night_window(status)
    probe_column = plan.probe_column
    # The ledger's simulation radius is not proof the gateway can read this cell yet.
    recheck_site = math.hypot(safe_pos[0] - plan.target[0], safe_pos[2] - plan.target[2]) > _RECHECK_SITE_DIST

    def check(st):
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("回收装备途中角色状态变化或安全抢占")
        if (not _dry_and_healthy(state, st) or monotonic() >= deadline
                or memo.corpse_status(dim, plan.death_id) in (None, "expired")
                or ((plan.delayed or plan.excavate or (plan.stairs and not late_on_dispatch))
                    and is_mine_night_window(st))
                or (is_night_shelter_window(st) and (plan.dist > _NIGHT_DIST or plan.landing != plan.target))):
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
            raise _CorpseApproachHostile("回收装备途中遇近敌，停止拾取")
        pos = feet_pos(st)
        if ((probe_column or recheck_site)
                and math.hypot(pos[0] - plan.target[0], pos[2] - plan.target[2]) <= _RECHECK_SITE_DIST):
            cell = block_cell(plan.target)
            if recheck_site:
                recheck_site = False
                hazard, _ = _death_site(state, dim, cell, pos, ex.client)
                if hazard:
                    raise Replan(hazard)
            if probe_column:
                probe_column = False
                if _death_column(state, dim, cell, pos, ex.client) == "underground":
                    raise Replan("接近后确认死亡点有顶板，等待按矿道回收")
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
                st = yield from move_segmented(ex, state, landing, rng=0, deadline=deadline,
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

    def travel(dest, *, near=None, surface=False):
        try:
            yield from move_segmented(ex, state, dest, rng=0, deadline=deadline, shore_on_wet=False,
                                      widen_dry_corridor=surface)
        except NavRouteBlocked:
            if near is None:
                raise
            origin = yield from guard()
            if not (yield from approach_near(origin, near)):
                raise

    def confirm_pickup(inv):
        nonlocal inventory, matched_loot
        after = _inv_fingerprint(inv) or {}
        gained = {bare(name): count - inventory.get(name, 0) for name, count in after.items()
                  if count > inventory.get(name, 0)}
        inventory = after
        if gained:
            matched_loot = memo.record_corpse_pickup(dim, plan.death_id, gained) or matched_loot
            yield from guarded(_equip_recovered(ex, state, inv, gained, equipped))

    try:
        if plan.stairs:
            route = plan.stairs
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
        else:
            if plan.landing != plan.target:
                card_hit("C-1032", "白天水中死亡点仅从已确认干岸回收")
            yield from guarded(travel(plan.landing, near=plan.target, surface=True))

        yield from guard()
        approaching = False
        # Walking onto the death cell can collect items before the scan.
        yield from confirm_pickup(refresh_inventory(ex, state))
        scan = scan_entities(ex, state, "item", radius=12, limit=40)
        if scan.get("ready") is not True:
            raise Replan("掉落实体尚未加载")
        targets = [(item, ent) for ent in scan["entities"] if (item := _drop_name(ent))
                   and math.dist(point3(ent["pos"]), plan.target) <= 12]
        targets.sort(key=lambda target: (
            0 if target[0] in _RESTART_LOOT else 1 if _is_valuable_lost_item(target[0]) else 2
        ))
        if targets and targets[0][0] in _RESTART_LOOT:
            card_hit("C-1305", "优先捡回钻石镐、桶和铁锭")
        for item, entity in targets:
            yield from guard()
            yield from guarded(collect_drops(ex, state, item, radius=12, max_targets=1, observed=[entity]))
            yield from confirm_pickup(state.inventory)  # collect_drops already refreshed the bag.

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
