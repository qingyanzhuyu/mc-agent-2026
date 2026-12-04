"""Bounded recovery of equipment from an observed death site, without terrain changes."""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import Replan, State, _inv_fingerprint, is_night_shelter_window
from .base import rec
from .camp_plan import ARMOR_BY_SLOT, SWORD_ORDER, armor_equip_slot_for
from .field import LocalMoveMiss, _drop_name, collect_drops, move_local, scan_entities
from .items import PICKAXE_ORDER, bare
from .mine_return import _dry_reentry_cells, _iron_stair_runs, _stair_edge, death_mine_route
from .mine_shaft import saved_shaft_route
from .nav import NavRouteBlocked, _dry_stance, _hop_stance, _stand_waypoint, _wet_block, move_segmented
from .night_shelter import hostile_clear
from .observations import refresh_inventory
from .sightline import Cell, Point3, block_cell, feet_pos, point3
from .terrain_scan import WATERLOGGABLE_OR_SNOW_PROPS, terrain_blocks
from .voxel_cache import voxel_cache_for
from .world_memo import _is_valuable_lost_item, memo_for

_ARRIVE_S = 240.0
_DESPAWN_S = 300.0
_HOSTILE_RETRY_S = 30.0
_ROUTE_RETRY_S = 60.0
_MAX_ROUTE_MISSES = 3
_NEAR_RNG = 2
_NIGHT_DIST = 40.0
_HOSTILE_DIST = 10.0

_CorpseKey = tuple[tuple[str, int, int], float]


@dataclass(frozen=True, slots=True)
class _CorpseCooldown:
    key: _CorpseKey
    retry_at: float
    route_misses: int


# One slot per session: a new world scope or death does not inherit the last attempt.
_CORPSE_COOLDOWNS: WeakKeyDictionary[State, _CorpseCooldown] = WeakKeyDictionary()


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
    assigned_at: float
    recorded_at: float
    dist: float
    stairs: tuple[Cell, ...]


def _mine_path(state, dim, death, shaft) -> tuple[Cell, ...]:
    target = tuple(death["pos"])
    route = tuple(map(tuple, death.get("mine_route", ()))) or death_mine_route(state, target, dim)
    if (route and route[-1] == target and len(set(route)) == len(route)
            and all(_stair_edge(a, b) for a, b in pairwise(route))):
        return route
    saved = saved_shaft_route(shaft)
    if saved and (spine := shaft.get("diamond_spine")) and tuple(spine[0]) == saved[-1]:
        saved.extend(map(tuple, spine[1:]))  # The checkpoint validates every spine edge.
    if target in saved[1:]:
        return tuple(saved[:saved.index(target) + 1])
    return ()


def _dry_and_healthy(state, status) -> bool:
    return (not state.in_safe_mode and status.get("ready") is not False and status.get("alive") is not False
            and status.get("on_ground") is not False and state.hp >= 14
            and not any(status.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")))


def _surface_landing(state, dim, cell, origin, night, client) -> Cell | None:
    cache = voxel_cache_for(state)
    if client is None and state.terrain_view is not None:
        client = state.terrain_view._client

    def observed(cells):
        if client is None:
            return {p: cache.peek_block(p, dimension=dim) for p in cells}
        return terrain_blocks(client, cells, dimension=dim, cache=cache, opaque=False,
                              need_props=WATERLOGGABLE_OR_SNOW_PROPS, reason="捡尸前复核死亡点和近岸落脚格")

    x, y, z = cell
    if not any(_wet_block(b) for b in observed((cell, (x, y - 1, z))).values()):
        return cell  # Unknown is not water evidence; segmented travel still validates the endpoint.
    if night:
        card_hit("C-1032", "夜间水中死亡点不派发回收")
        return None

    def horizontal_steps(p):
        return abs(p[0] - x) + abs(p[2] - z)

    candidates = [p for p in _nearby_cells(cell) if horizontal_steps(p)]
    blocks = observed(p for candidate in candidates for p in _hop_stance(candidate))
    landing = min((p for p in candidates if _dry_stance(blocks, p, shore=True)),
                  key=lambda p: (horizontal_steps(p) != 1, abs(p[1] - y), math.dist(origin, _foot_center(p))),
                  default=None)
    if landing is None:
        card_hit("C-1032", "水中死亡点没有已确认的近岸干地，不派发回收")
    elif horizontal_steps(landing) > 1:
        card_hit("C-1036", "白天水中死亡点使用两格内已确认干岸")
    return landing


def plan_corpse_recovery(state, status, *, client=None) -> CorpseRoute | None:
    if not _dry_and_healthy(state, status) or not hostile_clear(status, _HOSTILE_DIST):
        return None
    try:
        origin = feet_pos(status)
    except Replan:
        return None
    scope = state.world_scope()
    dim = scope[0]
    memo = memo_for(state)
    now = monotonic()
    if not memo.should_attempt_corpse_recovery(origin, dimension=dim, max_age_s=_ARRIVE_S, now=now)[0]:
        return None
    death = memo.get_last_death(dimension=dim)
    if death is None:
        return None
    cooldown = _CORPSE_COOLDOWNS.get(state)
    if cooldown is not None and cooldown.key == (scope, death["recorded_at"]) and now < cooldown.retry_at:
        return None
    cell = tuple(death["pos"])
    distance = math.dist(origin, cell)
    night = is_night_shelter_window(status)
    if night and distance > _NIGHT_DIST:
        return None
    shaft = memo.get_mine_shaft(dimension=dim)
    route = _mine_path(state, dim, death, shaft)
    landing = cell
    if route:
        if block_cell(origin) in route:
            route = route[route.index(block_cell(origin)):]
        surface_dist = math.dist(origin, _foot_center(route[0]))
        mine_dist = sum(math.dist(a, b) for a, b in pairwise(route))
    else:
        # The respawn stance is the fallback surface reference when no local anchor was recorded.
        camp = memo.get_camp(dimension=dim)
        anchors = [p for p in ((shaft or {}).get("entry"), (camp or {}).get("pos"), memo.get_spawn(dimension=dim)) if p]
        anchor = min(anchors, default=origin, key=lambda p: math.hypot(p[0] - cell[0], p[2] - cell[2]))
        surface_y = anchor[1] if math.hypot(anchor[0] - cell[0], anchor[2] - cell[2]) <= 48 else origin[1]
        if surface_y - cell[1] > 8 or surface_y - origin[1] > 8:
            return None
        landing = _surface_landing(state, dim, cell, origin, night, client)
        if landing is None or state.world_scope() != scope:
            return None
        surface_dist, mine_dist = math.dist(origin, _foot_center(landing)), 0.0
    eta = surface_dist / 4.0 + mine_dist / 2.5
    if now - death["recorded_at"] + eta >= _ARRIVE_S:
        return None
    return CorpseRoute(_foot_center(cell), _foot_center(landing), now, death["recorded_at"], distance, route)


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


def recover_corpse(ex, state, status, dim, memo):
    plan = plan_corpse_recovery(state, status, client=ex.client)
    if plan is None or state.world_scope()[0] != dim:
        raise Replan("死亡点距离、时限或安全路线不满足回收条件")
    if plan.dist > 80:
        card_hit("C-987", "160格内按路程估时回收")
    deadline = plan.recorded_at + _ARRIVE_S
    scope, epoch = state.world_scope(), ex._preempt_epoch
    key = scope, plan.recorded_at
    safe_pos, retreat = feet_pos(status), None
    initial = _inv_fingerprint(refresh_inventory(ex, state)) or {}
    inventory = initial
    equipped = {}

    def defer(reason, *, route_blocked):
        if state.world_scope() != scope:
            return
        now = monotonic()
        if not route_blocked:
            _CORPSE_COOLDOWNS[state] = _CorpseCooldown(key, now + _HOSTILE_RETRY_S, 0)
            card_hit("C-1036", "途中遇近敌，死亡点退避30秒")
            return
        previous = _CORPSE_COOLDOWNS.get(state)
        misses = 1 + (previous.route_misses if previous is not None and previous.key == key else 0)
        if misses >= _MAX_ROUTE_MISSES:
            _CORPSE_COOLDOWNS[state] = _CorpseCooldown(key, plan.recorded_at + _DESPAWN_S, misses)
            card_hit("C-1036", f"{reason}连续三次，放弃本次死亡点")
        else:
            _CORPSE_COOLDOWNS[state] = _CorpseCooldown(key, now + _ROUTE_RETRY_S, misses)
            card_hit("C-1036", f"{reason}，死亡点退避60秒")

    def guard():
        nonlocal safe_pos, retreat
        st = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("回收装备途中角色状态变化或安全抢占")
        if not hostile_clear(st, _HOSTILE_DIST):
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
                defer("途中遇近敌", route_blocked=False)
            raise Replan("回收装备途中遇近敌，停止拾取")
        if (not _dry_and_healthy(state, st) or monotonic() >= deadline
                or (is_night_shelter_window(st) and (plan.dist > _NIGHT_DIST or plan.landing != plan.target))):
            raise Replan("回收装备途中落脚、血量或剩余时间已不安全")
        pos = feet_pos(st)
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
            card_hit("C-1036", "精确落点受阻，已在两格内干地")
            return True
        candidates = sorted(_nearby_cells(block_cell(anchor)),
                            key=lambda p: (math.dist(anchor, _foot_center(p)), math.dist(origin, _foot_center(p))))
        landing = _stand_waypoint(ex, state, dim, candidates, shore=True, reason="捡尸复核两格内干地")
        if landing is None:
            return False
        card_hit("C-1036", "精确落点受阻，改从附近干地接近")
        st = yield from move_segmented(ex, state, landing, rng=_NEAR_RNG, deadline=deadline, shore_on_wet=True)
        pos = feet_pos(st)
        # The loose goal may stop short of the selected cell. Check the actual stance.
        if (math.dist(pos, anchor) > _NEAR_RNG + 1
                or _stand_waypoint(ex, state, dim, [block_cell(pos)], shore=True) is None):
            raise NavRouteBlocked("分段近接未到达死亡点或矿井入口的干地")
        return True

    def travel(dest, *, near=None):
        try:
            try:
                yield from move_segmented(ex, state, dest, rng=0, deadline=deadline, shore_on_wet=False)
            except NavRouteBlocked:
                if near is None:
                    raise
                origin = yield from guard()
                if not (yield from approach_near(origin, near)):
                    raise
        except NavRouteBlocked as exc:
            defer("捡尸路线不可达", route_blocked=True)
            raise Replan(str(exc)) from exc

    def confirm_pickup(inv):
        nonlocal inventory
        after = _inv_fingerprint(inv) or {}
        gained = {name for name, count in after.items() if count > inventory.get(name, 0)}
        inventory = after
        if gained:
            yield from guarded(_equip_recovered(ex, state, inv, gained, equipped))

    if plan.stairs:
        entry = _foot_center(plan.stairs[0])
        yield from guarded(travel(entry, near=entry))
        for begin, end in _iron_stair_runs(plan.stairs, 0, len(plan.stairs) - 1):
            if not _dry_reentry_cells(ex, plan.stairs[begin], plan.stairs[begin + 1:end + 1]):
                defer("旧矿道受阻", route_blocked=True)
                raise Replan("旧矿道有阻塞、流体或缺少承重，停止地下回收")
            yield from guard()
            dest = _foot_center(plan.stairs[end])
            if begin == 0:
                card_hit("C-987", "沿已记矿道回地下死亡点")
            yield from guarded(travel(dest))
    else:
        if plan.landing != plan.target:
            card_hit("C-1032", "白天水中死亡点仅从已确认干岸回收")
        yield from guarded(travel(plan.landing, near=plan.target))

    deadline = plan.recorded_at + _DESPAWN_S
    yield from guard()
    # Walking onto the death cell can collect items before the scan.
    yield from confirm_pickup(refresh_inventory(ex, state))
    scan = scan_entities(ex, state, "item", radius=12, limit=40)
    if scan.get("ready") is not True:
        raise Replan("掉落实体尚未加载，暂不清除死亡记录")
    targets = [(item, ent) for ent in scan["entities"] if (item := _drop_name(ent))
               and math.dist(point3(ent["pos"]), plan.target) <= 12]
    targets.sort(key=lambda target: not _is_valuable_lost_item(target[0]))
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
    recovered = sorted(name for name, count in inventory.items() if count > initial.get(name, 0))
    memo.clear_last_death(dimension=dim)
    _CORPSE_COOLDOWNS.pop(state, None)
    yield rec("corpse_recovery", {"dist": plan.dist, "age_s": plan.assigned_at - plan.recorded_at, "recovered": recovered})
    return {"mode": "recover_corpse", "death_pos": list(block_cell(plan.target))}


def _equip_hand(ex, item):
    yield rec("equip", ex.equip(item, "hand"), item=item, slot="hand")
