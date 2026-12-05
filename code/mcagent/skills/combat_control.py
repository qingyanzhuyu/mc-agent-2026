"""L2 实时追砍（API v1.3.21 §3.1、§3.4–5、§4.1、§4.6、§4.16）。"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import chain, product

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .animal_husbandry import protects_parent
from .base import failure, rec
from .field import _KNOWN_SUPPORT
from .items import AIR, NAV_FAIL_CODES, PASSABLE_COVER, bare, is_clear_space
from .sightline import block_cell, eye_pos, feet_pos, point3, ray_clear_to_point
from .terrain_scan import OCCLUDED, READ_ONLY_TERRAIN_MAX_AGE_S, has_terrain_view, section_names, terrain_blocks

_OPEN = AIR - {"void_air"}
_PASSABLE = _OPEN | (PASSABLE_COVER - {"vine"})
_WALK_PASSABLE = _PASSABLE | {"snow"}
_MAX_THIN_SNOW_HEIGHT = 0.25
_HALF_WIDTH = 0.35  # 碰撞箱半宽 + /status 舍入余量
_MOVE_ERRORS = frozenset((*NAV_FAIL_CODES, "timeout", "read_timeout", "out_of_reach"))
_AIM_HEIGHT = {
    "rabbit": 0.25, "chicken": 0.35, "pig": 0.55, "sheep": 0.75, "cow": 0.8, "mooshroom": 0.8,
    "spider": 0.45, "cave_spider": 0.3, "silverfish": 0.2, "endermite": 0.2,
    "slime": 0.25, "magma_cube": 0.25, "wither_skeleton": 1.2, "enderman": 1.2, "iron_golem": 1.2,
}


@dataclass(slots=True)
class ChaseResult:
    reason: str = "lost"
    target: dict | None = None
    receipt: dict | None = None
    initial_dist: float | None = None
    final_dist: float | None = None
    move_steps: int = 0
    hits: int = 0
    sidestep_used: bool = False
    swings: int = 0

    @property
    def killed(self) -> bool:
        return self.reason == "dead"

    def trace(self, deadline):
        return dict(initial_dist=self.initial_dist, final_dist=self.final_dist, move_steps=self.move_steps,
                    hits=self.hits, sidestep_used=self.sidestep_used, remaining_s=max(0, deadline - time.monotonic()))


def control_available(ex) -> bool:
    supports = getattr(ex.client, "supports", None)
    return (callable(getattr(ex, "control", None)) and callable(getattr(ex.client, "control", None))
            and (not callable(supports) or supports("control") is not False))


def entity_dead(entity) -> bool:
    hp = entity.get("health")
    return entity.get("alive") is False or (type(hp) in (int, float) and hp <= 0)


def world_stamp(st):
    return st.get("server"), bare(st.get("dimension") or "overworld"), (st.get("last_death") or {}).get("t")


def check_preempted(ex, state, epoch):
    if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
        raise Replan("追击被安全层抢占")


def check_interrupted(receipt) -> None:
    if cause := receipt.get("interrupted_by") or ("stop" if receipt.get("stop_reason") == "interrupted" else None):
        raise Replan(f"近战被中断（interrupted_by={cause}）") from ApiError("interrupted", str(cause), {"cause": cause})
    if receipt.get("dimension_changed"):
        raise Replan("近战期间维度已改变")


def swing_cooldown_s(receipt) -> float:
    interval = receipt.get("hit_interval_ms")
    # §4.16：跨过受击无敌帧；无回执按最慢武器。
    return max(0.55, interval / 1000) if type(interval) in (int, float) and interval > 0 else 1.667


def _scan(ex, blocks, cells, *, reason):
    return section_names(ex.client, (c for c in cells if c not in blocks),
                         max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, reason=reason)


def _read(ex, blocks, cells, names=None):
    if missing := [c for c in cells if c not in blocks]:
        blocks.update(terrain_blocks(
            ex.client, missing, max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, need_props=_needs_dry_state,
            names=names, reason="近战扫掠地形与视线，通行格和承重格核对含水状态",
        ))


def _name(blocks, cell):
    block = blocks.get(cell, {})
    if (block.get("properties") or {}).get("waterlogged") in (True, "true"):
        return ""
    return bare(block.get("name"))


def _walk_name(blocks, cell):
    name = _name(blocks, cell)
    if name == "snow":
        block = blocks[cell]
        # A section name alone cannot distinguish thin cover from a full drift.
        if "layers" not in (block.get("properties") or {}) or not is_clear_space(block):
            return ""
    return name


def _solid(name):
    return name in _KNOWN_SUPPORT or name.endswith(("_log", "_wood", "_ore", "_planks", "_wool"))


def _needs_dry_state(name):
    return name in _WALK_PASSABLE or _solid(name)


def _support(ex, blocks, cell, name):
    if name == OCCLUDED:
        # The mask blocks clearance but cannot prove a dry, allowed tread or riser.
        blocks.update(terrain_blocks(
            ex.client, (cell,), max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, names={},
            reason="近战复核遮蔽承重格的材质与含水状态",
        ))
        name = _name(blocks, cell)
    return _solid(name)


def _column_entries(feet, dx=0, dz=0, *, margin=_HALF_WIDTH):
    """扫过的列及其进入时刻；margin=0 只取中心线经过的踏面。"""
    x, _, z = feet
    xs = range(math.floor(min(x, x + dx) - margin), math.floor(max(x, x + dx) + margin) + 1)
    zs = range(math.floor(min(z, z + dz) - margin), math.floor(max(z, z + dz) + margin) + 1)
    for cx, cz in product(xs, zs):
        lo, hi = 0.0, 1.0
        for start, delta, cell in ((x, dx, cx), (z, dz, cz)):
            if delta:
                a, b = (cell - margin - start) / delta, (cell + 1 + margin - start) / delta
                lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
        if lo < hi or (margin and lo == hi):
            yield (cx, cz), lo


def _columns(feet, dx=0, dz=0):
    return (cell for cell, _ in _column_entries(feet, dx, dz))


def _floor_cells(y, cols):
    return ((x, y + dy, z) for x, z in cols for dy in (-1, 0, 1))


def _floors(ex, blocks, y, cols, names=None):
    _read(ex, blocks, _floor_cells(y, cols), names)
    for x, z in cols:
        yield x, z, _walk_name(blocks, (x, y - 1, z)), _walk_name(blocks, (x, y, z)), _name(blocks, (x, y + 1, z))


def _lane_cells(feet, yaw, *, jumping=False):
    _, y, _ = block_cell(feet)
    ux, uz = -math.sin(yaw), -math.cos(yaw)
    if not jumping:
        yield from ((x, h, z) for x, z in _columns(feet, ux * 2.5, uz * 2.5) for h in range(y - 3, y + 2))
    yield from ((x, h, z) for x, z in _columns(feet, ux * 3.5, uz * 3.5) for h in range(y - 2, y + 4))


def _lane(ex, feet, yaw, blocks, *, jumping=False, flat_only=False, names=None):
    """True=登一阶，False=直行，None=未证实安全。距离包含释放按键后的滑行。"""
    x, y, z = block_cell(feet)
    travel = 3.5 if jumping else 2.5
    dx, dz = -math.sin(yaw) * travel, -math.cos(yaw) * travel
    entries = dict(_column_entries(feet, dx, dz))
    cols = tuple(sorted(entries, key=entries.__getitem__))
    center_entries = dict(_column_entries(feet, dx, dz, margin=0)) if jumping else {}
    if names is None and has_terrain_view(ex.client):
        names = _scan(ex, blocks, _lane_cells(feet, yaw, jumping=jumping),
                      reason="近战在同一次区块段扫描内核验直行与跳跃的净空和承重")
    tread_at = math.inf
    second_riser = False
    snowy = False
    drops = []
    for cx, cz, floor, foot, head in _floors(ex, blocks, y, cols, names):
        snowy |= foot == "snow"
        if head not in _PASSABLE:
            # 先让中心越过第一阶边缘；后方实心第二阶仅挡住本次跳跃，不当作落脚点。
            if not (entries[cx, cz] > tread_at and _support(ex, blocks, (cx, y, cz), foot)
                    and _support(ex, blocks, (cx, y + 1, cz), head)):
                return None
            second_riser = True
        elif foot not in _WALK_PASSABLE:
            if flat_only or (cx, cz) == (x, z) or not _support(ex, blocks, (cx, y, cz), foot) or head not in _OPEN:
                return None
            if not jumping:
                return _lane(ex, feet, yaw, blocks, jumping=True, names=names)
            tread_at = min(tread_at, center_entries.get((cx, cz), math.inf))
        elif not _support(ex, blocks, (cx, y - 1, cz), floor):
            if flat_only or (cx, cz) == (x, z) or floor not in _WALK_PASSABLE or entries[cx, cz] > tread_at:
                return None
            drops.append((cx, cz))
    depths = (2,) if jumping else (2, 3)
    _read(ex, blocks, ((cx, y - d, cz) for cx, cz in drops for d in depths), names)
    for cx, cz in drops:
        for d in depths:
            cell = cx, y - d, cz
            name = _walk_name(blocks, cell)
            if _support(ex, blocks, cell, name):
                break
            if name not in _WALK_PASSABLE:
                return None
        else:
            return None
    if jumping:
        clearance = tuple((cx, y + dy, cz) for cx, cz in cols for dy in (2, 3))
        _read(ex, blocks, clearance, names)
        if any(_name(blocks, c) not in _OPEN for c in clearance):
            return None
        if second_riser:
            card_hit("C-478", "连续上坡首阶可登且第二阶净空，先跳首阶")
    if snowy:
        card_hit("C-703", "追击跑道通过薄雪净空与承重复核")
    return jumping


def _level_clear(ex, feet, dest, blocks, *, peel_from_edge=False, names=None):
    x, y, z = block_cell(feet)
    dx, dz = dest[0] - feet[0], dest[2] - feet[2]
    snowy = False
    for cx, cz, floor, foot, head in _floors(ex, blocks, y, tuple(_columns(feet, dx, dz)), names):
        if foot not in _WALK_PASSABLE or head not in _PASSABLE:
            return False
        snowy |= foot == "snow"
        if not _support(ex, blocks, (cx, y - 1, cz), floor):
            # 只能从脚边已擦到的空列离开，不能踏入无承重的新列。
            peeling = (cx - x) * dx < 0 or (cz - z) * dz < 0
            if not (peel_from_edge and peeling and floor in _OPEN):
                return False
    if snowy:
        card_hit("C-703", "横移或后撤路线通过薄雪净空与承重复核")
    return True


def dry_combat_stance(st):
    return not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire", "is_sleeping", "held_controls"))


def level_backstep_clear(ex, st, yaw, *, distance=2.5):
    x, y, z = feet = feet_pos(st)
    return (st.get("on_ground") is True and dry_combat_stance(st)
            and _level_clear(ex, feet, (x + distance * math.sin(yaw), y, z + distance * math.cos(yaw)), {}))


def _sidestep(ex, feet, pos):
    x, y, z = block_cell(feet)
    dx, dz = pos[0] - feet[0], pos[2] - feet[2]
    if math.hypot(dx, dz) < 0.1:
        return None
    offsets = ((0, -1), (0, 1)) if abs(dx) >= abs(dz) else ((-1, 0), (1, 0))
    candidates = sorted(((x + ax + 0.5, y, z + az + 0.5) for ax, az in offsets), key=lambda p: math.dist(p, pos))
    blocks = {}
    names = _scan(
        ex, blocks, chain.from_iterable(
            _floor_cells(y, _columns(feet, p[0] - feet[0], p[2] - feet[2])) for p in candidates
        ), reason="近战侧移批量校验两条候选路线的净空与承重",
    )
    return next((p for p in candidates if _level_clear(ex, feet, p, blocks, peel_from_edge=True, names=names)), None)


def _ray_box(start, end):
    return product(*(range(math.floor(min(a, b)), math.floor(max(a, b)) + 1) for a, b in zip(start, end)))


def _clear_ray(ex, eye, aim, blocks, *, names=None):
    _read(ex, blocks, _ray_box(eye, aim), names)
    cell = block_cell(aim)
    snow_aim = _name(blocks, cell) not in _PASSABLE
    # Only exempt the aim cell, above the snow itself; intervening voxels still occlude.
    if snow_aim and (min(eye[1], aim[1]) < cell[1] + _MAX_THIN_SNOW_HEIGHT or _walk_name(blocks, cell) != "snow"):
        return False
    clear = ray_clear_to_point(ex, eye, aim, passable=_PASSABLE, reject_waterlogged=True, cache=blocks)
    if clear and snow_aim:
        card_hit("C-703", "瞄准点高于已复核的薄雪且视线无阻挡")
    return clear


def _crit_apex(ex, st, feet, eye, aim, reach):
    v = st.get("velocity")
    apex = (eye[0], eye[1] + 1.25, eye[2])
    if (not v or math.hypot(v[0], v[2]) > 0.2 or st.get("health", 20) < 14
            or abs(feet[1] - round(feet[1])) > 0.05 or math.dist(apex, aim) > reach
            or any(st.get(k) for k in ("sneaking", "blocking", "jumping", "effects", "using_item"))
            or (getattr(ex.client, "smoothed_rtt_s", 0) or 0) > 0.15):
        return None
    return apex


def _crit_cells(feet, eye, aim, apex):
    y = round(feet[1])
    cols = tuple(_columns(feet))
    stance_cells = tuple((x, y + dy, z) for x, z in cols for dy in (-1, 0, 1, 2, 3))
    ray_start = eye[0], min(eye[1], aim[1]), eye[2]
    ray_end = aim[0], max(apex[1], aim[1]), aim[2]
    return y, cols, stance_cells, ray_start, ray_end


def _crit_ready(ex, eye, aim, apex, blocks, crit_cells, names):
    y, cols, stance_cells, ray_start, ray_end = crit_cells
    _read(ex, blocks, stance_cells, names)
    if any(not _support(ex, blocks, (x, y - 1, z), _name(blocks, (x, y - 1, z)))
           or any(_name(blocks, (x, y + dy, z)) not in _OPEN for dy in (0, 1, 2, 3)) for x, z in cols):
        return False
    _read(ex, blocks, _ray_box(ray_start, ray_end), names)
    return _clear_ray(ex, apex, aim, blocks, names=names)


def hostile_near(st, entities=(), feet=None, prey=None):
    dist = (st.get("nearest_hostile") or {}).get("dist")
    return (type(dist) in (int, float) and dist <= 8) or any(
        e.get("type") == "hostile" and not entity_dead(e) and e.get("pos")
        and (math.dist(p := point3(e["pos"]), feet) <= 8 or (prey is not None and math.dist(p, prey) <= 8))
        for e in entities
    )


def _observe(ex, state, eid, radius, types, world, epoch):
    check_preempted(ex, state, epoch)
    scan = ex.client.get_entities(radius=radius, types=types)
    st = state.refresh_status(ex.client, max_age_s=0)  # 最后读自身速度，留出下落击打窗口。
    check_preempted(ex, state, epoch)
    if scan.get("ready") is False or st.get("ready") is not True or st.get("alive") is not True or world_stamp(st) != world:
        raise Replan("追击期间世界或生命状态已改变")
    entities = scan.get("entities") or ()
    target = next((e for e in entities if e.get("id") == eid and e.get("type") not in ("player", "item")), None)
    return st, entities, target


def _move(ex, pos, rng, timeout, reason, **fields):
    try:
        reply = ex.move_to(pos=list(pos), rng=rng, timeout=timeout, retries=0, stop_on=("hurt", "death"))
    except Replan as exc:
        code = failure(exc)[0]
        if code not in _MOVE_ERRORS or "抢占" in str(exc):
            raise
        yield rec("move_to", pos=pos, reason=reason, error_code=code, **fields)
        return False
    yield rec("move_to", reply, pos=pos, reason=reason, **fields)
    check_interrupted(reply)
    return True


def control_chase_and_strike(ex, state, entity_id, *, max_steps=16, stop_dist=2.7, allow_crit=False,
                             abort_on_hostile=False, max_chase_dist=10.0, target_name=None, radius=32,
                             max_swings=None, deadline=math.inf, fallback=True, allow_snapshot=True,
                             allow_sidestep=False, strike_feet_dist=math.inf, guard=None,
                             waive_parent_protection: bool = False):
    """按最新坐标追砍；control 挥砍可另外限制脚底距，不替代眼距和遮挡检查。"""
    result = ChaseResult()
    result.reason = yield from _chase(ex, state, entity_id, result, max_steps, min(stop_dist, 3.0), allow_crit,
                                      abort_on_hostile, max_chase_dist, target_name, radius, max_swings,
                                      deadline, fallback, allow_snapshot, allow_sidestep, strike_feet_dist, guard,
                                      waive_parent_protection=waive_parent_protection)
    return result


def _chase(ex, state, eid, result, max_steps, reach, allow_crit, passive, max_dist, target_name,
           radius, max_swings, deadline, fallback, allow_snapshot, allow_sidestep, strike_feet_dist, guard, *,
           waive_parent_protection: bool = False):
    legacy = not control_available(ex)
    types = ["hostile"] if guard is not None else (
        ([target_name, "hostile"] if passive else [target_name]) if target_name else None
    )
    start = state.snapshot()
    world, epoch, hp = world_stamp(start), ex._preempt_epoch, start.get("health", 20)
    steps = misses = air_polls = stationary_hits = 0
    last_strike = None
    crit = hit_pos = side_dest = None
    side_until = ready_at = 0.0
    snapshot_used = False
    while True:
        st, entities, target = _observe(ex, state, eid, radius, types, world, epoch)
        result.target = target
        if guard is not None:
            guard(target or {"id": eid, "pos": hit_pos or feet_pos(st)}, status=st, entities=entities)
        feet = feet_pos(st)
        pos = point3(target["pos"]) if target and target.get("pos") else None
        dist = math.dist(feet, pos) if pos is not None else None
        if dist is not None:
            result.final_dist = dist
            if result.initial_dist is None:
                result.initial_dist = dist
        now = time.monotonic()
        grounded = st.get("on_ground") is True
        if not dry_combat_stance(st):
            return "unsafe_stance"
        if passive and hostile_near(st, entities, feet, pos):
            return "hostile_near"
        if passive and st.get("health", hp) < hp:
            raise Replan("追击期间受击")
        if side_dest is not None:
            if not grounded or not _level_clear(ex, feet, feet, {}):
                return "unsafe_stance"
            if now > side_until or math.dist(feet, side_dest) > 0.25:
                return "not_arrived"
            side_dest = None
        # 命中回执仅证明发包；目标消失还需同世界、未截断的扫描覆盖最后命中点。
        dead = ((target is not None and entity_dead(target)) or
                (target is None and hit_pos is not None and len(entities) < 40 and math.dist(feet, hit_pos) <= radius - 2))
        if dead and grounded:
            return "dead"
        if not dead and pos is None:
            return "lost" if grounded else "unsafe_stance"
        if passive and not dead and not waive_parent_protection and protects_parent(state, target, entities):
            return "protected_breeding_parent"
        if last_strike is not None and not dead:
            strike_feet, strike_pos, strike_hp = last_strike
            target_hp = target.get("health")
            damage = type(target_hp) in (int, float) and type(strike_hp) in (int, float) and target_hp < strike_hp
            if damage or math.dist(feet, strike_feet) >= 0.05 or math.dist(pos, strike_pos) >= 0.05:
                stationary_hits = 0
                last_strike = None
            elif grounded and stationary_hits >= 6:
                card_hit("C-1233", "连续六次原地命中后猎物仍存活且无伤害或位移证据")
                return "unconfirmed_damage"
        swing_limit = max_swings is not None and result.swings >= max_swings
        if grounded and passive and swing_limit:
            card_hit("C-1233", f"猎物仍存活，达到 {max_swings} 次挥砍上限")
            return "max_swings"
        if not passive and st.get("health", 20) <= state.config.hp_crit:
            return "low_health"
        if now >= deadline:
            return "budget" if grounded else "unsafe_stance"
        if grounded and legacy and not fallback:
            return "unsupported_api"
        if grounded and (swing_limit or misses >= 2):
            return "missed" if misses else "hit"
        if grounded and steps >= max_steps:
            return "budget"
        needs_approach = not dead and (dist > max_dist or (legacy and passive and dist > reach))
        if grounded and needs_approach:
            if snapshot_used or not allow_snapshot:
                return "out_of_range"
            check_preempted(ex, state, epoch)
            if not (yield from _move(ex, pos, 2, min(6.0, deadline - now), "combat_chase_snapshot")):
                return "snapshot_failed"
            snapshot_used, hit_pos = True, None
            steps += 1
            stationary_hits = 0
            last_strike = None
            continue
        if legacy and grounded:
            timeout_ms = int(min(2.5 if passive else 8.0, deadline - now) * 1000)
            if timeout_ms < 50:
                return "budget"
            options = {"chase": False, "stop_on": ("hurt", "death")} if passive else {"stop_on": ("death",)}
            check_preempted(ex, state, epoch)
            result.receipt = ex.attack(eid, timeout_ms=timeout_ms, **options)
            yield rec("attack", result.receipt, entity_id=eid, reason="combat_control_legacy")
            check_interrupted(result.receipt)
            return "dead" if result.receipt.get("killed") is True else "legacy_unconfirmed"

        if grounded:
            air_polls = 0
        v = st.get("velocity")
        descending = (crit is not None and v and v[1] < 0 and feet[1] > crit[0][1] + 0.1
                      and math.hypot(feet[0] - crit[0][0], feet[2] - crit[0][2]) <= 0.15)
        air_strike = not grounded and descending and not (dead or needs_approach or legacy or steps >= max_steps or now < ready_at)
        keys = None
        if (grounded or air_strike) and not dead:
            eye = eye_pos(st)
            aim = (pos[0], pos[1] + _AIM_HEIGHT.get(bare(target.get("name")), 0.9), pos[2])
            dx, dy, dz = (aim[i] - eye[i] for i in range(3))
            horizontal = math.hypot(dx, dz)
            yaw, pitch = math.atan2(-dx, -dz), math.atan2(dy, horizontal)
            blocks = {} if grounded else crit[2]
            in_reach = math.dist(eye, aim) <= reach
            level_feet = abs(feet[1] - round(feet[1])) <= 0.05
            may_advance = grounded and horizontal >= 0.1 and (
                level_feet or feet[1] % 1 <= _MAX_THIN_SNOW_HEIGHT + 0.05
            )
            apex = None
            if (grounded and in_reach and dist <= strike_feet_dist and ready_at <= now
                    and allow_crit and crit is None and steps + 1 < max_steps):
                apex = _crit_apex(ex, st, feet, eye, aim, reach)
            crit_cells = _crit_cells(feet, eye, aim, apex) if apex else None
            ray_allowed = in_reach and (grounded or all(c in blocks for c in _ray_box(eye, aim)))
            names = None
            if grounded and has_terrain_view(ex.client):
                names = _scan(
                    ex, blocks, chain(
                        _ray_box(eye, aim) if ray_allowed else (),
                        chain(crit_cells[2], _ray_box(*crit_cells[3:])) if crit_cells else (),
                        _lane_cells(feet, yaw) if may_advance else (),
                    ), reason="近战合并当前射线、暴击准备和追击跑道的区块段扫描",
                )
            can_strike = ray_allowed and _clear_ray(ex, eye, aim, blocks, names=names)
            if can_strike and dist > strike_feet_dist:
                card_hit("C-400", "猎物有视线但脚底距未到近身范围，先追不挥空")
                can_strike = False
            if can_strike:
                if ready_at > now:
                    time.sleep(max(0, min(ready_at, deadline, now + 0.15) - time.monotonic()))
                    if passive:
                        # Keep observing prey and hazards without counting read-only polls as skill steps.
                        card_hit("C-642", "狩猎挥砍冷却保持复查，但不产生停滞步骤")
                    else:
                        yield rec("wait_cooldown", entity_id=eid)
                    continue
                if apex and _crit_ready(ex, eye, aim, apex, blocks, crit_cells, names):
                    # Carry only the envelope, then observe it after the jump and before checking descent.
                    crit = (feet, tuple(blocks), {})
                    keys, reason = {"jump": True, "ms": 150}, "combat_crit_jump"
                else:
                    keys, reason = {"hit": 1}, "combat_crit_strike" if air_strike else "combat_strike"
            elif grounded:
                if may_advance and not level_feet:
                    cell = block_cell(feet)
                    _read(ex, blocks, (cell,), names)
                    may_advance = _walk_name(blocks, cell) == "snow"
                    if may_advance:
                        card_hit("C-703", "离整层高度的落脚点确认有薄雪，允许校验追击路线")
                jump = _lane(ex, feet, yaw, blocks, flat_only=guard is not None, names=names) if may_advance else None
                if jump is None:
                    if (not may_advance or not passive or not allow_sidestep or result.sidestep_used
                            or deadline - time.monotonic() < 3 or not (dest := _sidestep(ex, feet, pos))):
                        return "blocked"
                    fresh, nearby, prey = _observe(ex, state, eid, radius, types, world, epoch)
                    if not dry_combat_stance(fresh) or fresh.get("on_ground") is not True or math.dist(feet_pos(fresh), feet) > 0.1:
                        return "unsafe_stance"
                    if not prey or not prey.get("pos") or entity_dead(prey):
                        return "lost"
                    prey_pos = point3(prey["pos"])
                    result.target = prey
                    result.final_dist = math.dist(feet_pos(fresh), prey_pos)
                    if hostile_near(fresh, nearby, feet_pos(fresh), prey_pos):
                        return "hostile_near"
                    if fresh.get("health", hp) < hp:
                        raise Replan("追击期间受击")
                    if result.final_dist > max_dist:
                        return "out_of_range"
                    if deadline - time.monotonic() < 3:
                        return "blocked"
                    side_dest, side_until = dest, time.monotonic() + 2.0
                    result.sidestep_used = True
                    card_hit("C-145", "狩猎追击受阻，改走已复核的一格侧移")
                    if not (yield from _move(ex, dest, 0, 2.0, "food_hunt_sidestep", entity_id=eid, **result.trace(deadline))):
                        return "sidestep_failed"
                    steps += 1
                    hit_pos = None
                    stationary_hits = 0
                    last_strike = None
                    continue
                crit = None
                keys, reason = {"forward": True, "sprint": True, "jump": jump, "ms": 300}, "combat_chase"
        if keys is None:
            if air_polls >= 10:
                return "unsafe_stance"
            air_polls += 1
            time.sleep(max(0, min(0.05, deadline - now)))
            yield rec("wait_landing", entity_id=eid)
            continue

        striking = "hit" in keys
        if time.monotonic() + keys.get("ms", 50) / 1000 > deadline:
            return "budget" if grounded else "unsafe_stance"
        check_preempted(ex, state, epoch)
        if striking and passive:
            previous_foraging = getattr(state, "foraging_passive", False)
            state.foraging_passive = True
        try:
            reply = ex.control(**keys, yaw=yaw, pitch=pitch,
                               stop_on=("hurt", "death") if guard is not None or (passive and not striking) else ("death",))
        except (ApiError, Replan) as exc:
            if failure(exc)[0] != "unsupported_api" or "抢占" in str(exc):
                raise
            reply = None
        finally:
            if striking and passive:
                state.foraging_passive = previous_foraging
        if reply is None:
            legacy = True
            crit = None
            card_hit("C-145", "旧网关不支持 control，切回兼容近战")
            yield rec("control", entity_id=eid, reason=reason, error_code="unsupported_api", **keys)
            continue
        hit_at = time.monotonic()
        if keys.get("forward"):
            result.move_steps += 1
            hit_pos = None
            card_hit("C-145", "control 疾跑翻坎" if keys["jump"] else "control 疾跑追击实时目标")
        if striking:
            result.receipt = reply
            hit = next(iter(reply.get("hits") or ()), {})
            hit_id = (hit.get("entity") or {}).get("id")
            if hit_id == eid:
                result.hits += 1
                card_hit("C-145", "control 下落挥砍命中目标" if air_strike else "control 挥砍命中目标")
        yield rec("control", reply, entity_id=eid, reason=reason, yaw=yaw, pitch=pitch, **keys)
        check_interrupted(reply)
        steps += 1
        if reason == "combat_crit_jump" and time.monotonic() < deadline:
            _read(ex, crit[2], crit[1])
        if striking:
            crit = None
            result.swings += 1
            ready_at = hit_at + swing_cooldown_s(reply)
            if hit_id == eid:
                hit_pos, misses = pos, 0
                if passive:
                    stationary_hits += 1
                    last_strike = feet, pos, target.get("health")
            elif hit_id is not None:
                return "intercepted"
            else:
                misses += 1
        if not striking or hit_id != eid:
            stationary_hits = 0
            last_strike = None
