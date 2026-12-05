"""Dry, contained bucket work for a portal frame (one source per ring cell)."""
from __future__ import annotations

import time
from collections import deque
from functools import cache, partial
from itertools import chain, islice
from math import dist

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .field import clear_placement_cover, is_placement_space, place_block, scan_blocks
from .interaction import use_item_on
from .iron_lava import observe_lava_source, plug_lava_flows, remember_lava_stance
from .items import AIR, PASSABLE_COVER, bare, is_clear_space
from .lava_source_trace import trace_lava_source
from .nether_cast_access import lava_anchors
from .mining_terrain import mining_block, mining_name, mining_names
from .nether_mining import _work_corridor, _work_route_to, _work_standing
from .nether_site import (
    OBSIDIAN, SOLID, _above, _cell, _center, _dimension, _flag, _ground, _hazard, _near,
    _neighbors, _pos, _stable_block, _stance_clear, _standable, _step_head, _walk, portal_igniter,
)
from .reach import settle_dry_landing
from .sightline import block_center, can_reach_block, eye_pos, ray_clear_to_point
from .water_source import is_water_source
from .world_memo import is_lava_bucket_source, memo_for

_RADIUS = 12
_LIMIT = 32
_STOP = ("hurt", "death")
_REACH = 4.25
_CAST_CLEAR = AIR | PASSABLE_COVER
# C-1563: the gateway may walk the bot a short distance to a placement. Keep that drift.
_DRIFT = 3.0
_HURT = 4
_GRASP = 4.2
_GATEWAY = 3.5
_NO_JUMP = 2


def _local(pos, sites):
    return bool(pos.get("pos")) and any(_near(pos, cell, radius=_RADIUS) for cell in sites)


def _anchors(state, category, landmark):
    memo = memo_for(state)
    return dict.fromkeys(chain((entry.pos for entry in memo.query(category)), memo.landmarks(landmark)))


def cast_supplied(state) -> bool:
    """Cheap dispatch evidence only. The caster rechecks sources, stance, and containment.

    An anchor whose in-world cast recheck already failed stays cooling, so a no-pick bot
    returns to the ordinary prep chain instead of selecting the portal again every tick.
    """
    if not state.ready or _dimension(state.st) != "overworld":
        return False
    igniter = portal_igniter(state)
    if not (igniter or (state.count("flint") and state.count("iron_ingot"))):
        return False
    if state.count("water_bucket"):
        return bool(state.count("lava_bucket") or lava_anchors(state))
    if not state.count("bucket"):
        return bool(state.count("lava_bucket") and state.count("iron_ingot") >= (3 if igniter else 4))
    lava = bool(lava_anchors(state))
    if _local(state.st, _anchors(state, "water", "water_source")):
        return lava or bool(state.count("lava_bucket"))
    if lava:
        # _require_cast_water checks the ledger and scans from dry land before travelling to lava.
        card_hit("C-1258", "已有空桶和岩浆源线索，交铸门流程实查水源")
    return lava


def _fresh(ex, cell):
    return mining_block(ex, cell, force=True)


def _solid(ex, cell):
    return _solid_block(_fresh(ex, cell))


def _solid_block(block):
    name = bare(block.get("name"))
    return (name in SOLID or name.endswith("_ore")) and not _flag(block, "waterlogged")


def _guard(ex, state, stand, health, *, reserved=()):
    status = state.refresh_status(ex.client, max_age_s=0)
    airborne = status.get("on_ground") is False
    if (airborne and status.get("ready") is True and _dimension(status) == "overworld"
            and health - status.get("health", 20) < _HURT and not _hazard(status)):
        scope, epoch = state.world_scope(), ex._preempt_epoch
        status = settle_dry_landing(ex, state)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.get_active_escape()
                or health - status.get("health", 20) >= _HURT):
            raise Replan("站位不稳：铸门等落地时受伤、世界变化或被抢占")
    cell = _cell(_pos(status))
    moved = cell != stand
    # C-1563: a gateway placement may step the bot one or two cells. A short, dry, unhurt
    # landing is kept; _put tries to walk back and otherwise continues from the new stance.
    if (_dimension(status) != "overworld" or health - status.get("health", 20) >= _HURT
            or (moved and (cell in reserved or dist(_center(stand), _pos(status)) > _DRIFT
                           or not _drift_standing(ex, status)))
            or (not moved and not _work_standing(ex, status, force=True))):
        raise Replan("站位不稳：铸门时未保持原干燥承重站位，或已受伤")
    if airborne and not moved:
        card_hit("C-1351", "铸门短等后确认原位干燥落地与承重")
    return status


def _blocked(reason, predicate):
    return EnvBlocked(reason, missing_predicate=predicate,
                      searched_volume=f"{_RADIUS} 格内最多 {_LIMIT} 个源格或 8 个邻近门位",
                      wake_on="chunk_moved")


def _reach(ex, status, pos, *, passable=AIR, read_block=None):
    return can_reach_block(ex, status, pos, reach=_REACH, passable=passable, reject_waterlogged=True,
                           read_block=read_block or (lambda cell: _fresh(ex, cell)))



def cast_space(block):
    """Accept only air or diggable, dry cover (including thin snow) in the casting chute."""
    return is_placement_space(block) or (bare(block.get("name")) == "snow" and is_clear_space(block)
                                        and block.get("diggable") is not False and not _flag(block, "waterlogged"))


def _clear_cast_cover(ex, cell, check):
    stance = check()
    block = _fresh(ex, cell)
    if bare(block.get("name")) in AIR:
        return
    if not cast_space(block) or not _reach(ex, stance, cell, passable=_CAST_CLEAR):
        raise Replan("铸门前未确认干燥地被仍可从施工踏格安全清除")
    yield rec("dig", ex.dig(list(cell), collect=False, stop_on=_STOP), pos=list(cell), purpose="portal_cast_cover")
    check()
    if mining_name(ex, cell, force=True) not in AIR:
        raise Replan("铸门前未确认清除地被后的净空")
    card_hit("C-1288", "浇铸前从干燥踏格清理门框及水道地被")

def _drift_standing(ex, status):
    """Feet/floor evidence for a stance the gateway walked us into, ignoring headroom.

    A placement can put the bot one cell under the block it just placed; the caller then
    walks back. Rejecting that pose aborted the whole portal (C-1563).
    """
    cell = _cell(_pos(status))
    floor = _fresh(ex, _ground(cell))
    return (status.get("on_ground") is True and not _hazard(status) and _solid_block(floor)
            and bare(floor.get("name")) not in AIR and _stance_clear(_fresh(ex, cell)))


def _place_pose(status, pos):
    """The gateway walks the bot to a block unless eye/feet reach is already enough without a jump."""
    feet = _cell(_pos(status))
    return (_dimension(status) == "overworld"
            and pos[1] - feet[1] <= _NO_JUMP
            and dist(_pos(status), pos) <= _GATEWAY
            and dist(eye_pos(status), block_center(pos)) <= _GRASP)


def _walk_into_reach(ex, state, status, pos, check, reserved):
    feet = _cell(_pos(status))
    candidates = []
    for dx in range(-1, 2):
        for dz in range(-1, 2):
            if not 0 < abs(dx) + abs(dz) <= 1:
                continue
            cell = (pos[0] + dx, feet[1], pos[2] + dz)
            if cell not in reserved and _standable(ex, cell) and _place_pose({**status, "pos": _center(cell)}, pos):
                candidates.append(cell)
    route = _work_route_to(ex, feet, candidates, max_steps=1) if candidates else None
    if not route:
        return status
    pose = _pos(status)
    yield from _walk(ex, state, route, "overworld", allow_steps=True)
    try:
        return check()
    except Replan as exc:
        if "站位不稳" not in str(exc):
            raise
        yield rec("move_to", ex.move_to(pos=list(pose), rng=0.5, timeout=4.0, stop_on=_STOP),
                  from_cell=list(_cell(_pos(state.snapshot()))), pos=list(feet),
                  purpose="portal_cast_restore_stance")
        return check()


def _drift_recoverable(ex, stance, pose, landed):
    """True when a gateway-caused drift differs only by a short, dry, unhurt step."""
    return (_cell(_pos(landed)) != _cell(pose) and _dimension(landed) == "overworld"
            and stance.get("health", 20) - landed.get("health", 20) < _HURT
            and dist(pose, _pos(landed)) <= _DRIFT and _drift_standing(ex, landed))


def _recover_place_drift(ex, state, stance, pose, stand, check, reserved):
    landed = state.snapshot()
    if not _work_standing(ex, {**stance, "pos": pose}, force=True):
        # The old pose is no longer a dry stance; only adopt a full dry new cell.
        if _cell(_pos(landed)) not in reserved and _work_standing(ex, landed, force=True):
            card_hit("C-1563", "站位漂移但新位置可用，换站位继续")
            return
        raise Replan("站位不稳：铸门放置后漂移格不可用")
    try:
        # C-1563: a gateway placement may step us one or two cells. Walk the exact pose back.
        yield rec("move_to", ex.move_to(pos=list(pose), rng=0.5, timeout=4.0, stop_on=_STOP),
                  from_cell=list(_cell(_pos(landed))), pos=list(stand), purpose="portal_cast_restore_stance")
    except Replan:
        after = check()
        if _cell(_pos(after)) == stand:
            card_hit("C-1365", "高处放置后偏到相邻干格，原路返回并复核铸门站位")
            card_hit("C-1563", "铸门站位漂移，回原位继续")
            return
        if _cell(_pos(after)) in reserved or not _work_standing(ex, after, force=True):
            raise Replan("站位不稳：铸门放置后漂移格不可用")
        card_hit("C-1563", "站位漂移但新位置可用，换站位继续")
        return
    after = check()
    if _cell(_pos(after)) == stand:
        card_hit("C-1365", "高处放置后偏到相邻干格，原路返回并复核铸门站位")
        card_hit("C-1563", "铸门站位漂移，回原位继续")
        return
    if _cell(_pos(after)) in reserved or not _work_standing(ex, after, force=True):
        raise Replan("站位不稳：铸门放置后漂移格不可用")
    card_hit("C-1563", "站位漂移但新位置可用，换站位继续")


def _put(ex, state, pos, item, owned, check, *, clear_cover=False, reserved=()):
    block = _fresh(ex, pos)
    if _solid_block(block):
        return
    stance = check()
    if (clear_cover and bare(block.get("name")) not in AIR and is_placement_space(block)):
        yield from clear_placement_cover(ex, state, pos, stance)
        stance = check()
        block = _fresh(ex, pos)
    if not _place_pose(stance, pos):
        # Do not let the gateway's goNear relocate us; step into reach first.
        stance = yield from _walk_into_reach(ex, state, stance, pos, check, reserved)
    if (not item or bare(block.get("name")) not in AIR
            or not _reach(ex, stance, pos, passable=AIR | PASSABLE_COVER if clear_cover else AIR)
            or not any(_solid(ex, p) for p in (*_neighbors(pos), _ground(pos), _above(pos)))):
        raise Replan("未确认铸门模具的干燥空格、贴面或触达")
    scope, epoch = state.world_scope(), ex._preempt_epoch
    pose, stand = _pos(stance), _cell(_pos(stance))
    yield from place_block(ex, state, item, pos, check_status=lambda _: check(),
                           on_confirmed=lambda cell, _: owned.append(cell))
    try:
        check()
    except Replan:
        # A reserved (frame/interior) drift is still recoverable by walking back.
        landed = state.snapshot()
        if (not _drift_recoverable(ex, stance, pose, landed)
                or state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.safety_intent or state.get_active_escape()):
            raise
        yield from _recover_place_drift(ex, state, stance, pose, stand, check, reserved)
        return
    landed = state.snapshot()  # The guard refreshed status before checking the pose.
    if _cell(_pos(landed)) == stand:
        return
    if (state.world_scope() != scope or ex._preempt_epoch != epoch
            or state.safety_intent or state.get_active_escape()):
        raise Replan("站位不稳：铸门放置后世界变化或被抢占")
    yield from _recover_place_drift(ex, state, stance, pose, stand, check, reserved)


def _remove(ex, state, pos, item, check, *, passable=AIR):
    status = check()
    if mining_name(ex, pos, force=True) != item or not _reach(ex, status, pos, passable=passable):
        raise Replan(f"临时模具 {pos} 已变更或从 {_pos(status)} 不可安全触达，不拆除")
    yield rec("dig", ex.dig(list(pos), collect=True, stop_on=_STOP), pos=list(pos), purpose="portal_cast_mold")
    check()
    if mining_name(ex, pos, force=True) not in passable:
        raise Replan("未确认临时模具拆除")


def _shift(pos, direction, distance=1, dy=0):
    return pos[0] + direction[0] * distance, pos[1] + dy, pos[2] + direction[1] * distance


def _stairs(pos, front, ground_y):
    rise = pos[1] + 2 - ground_y
    return tuple(_shift(pos, front, rise - i + 1, ground_y + i - pos[1]) for i in range(rise + 1))


def _step(ex, state, start, dest, health, *, aim=None):
    _guard(ex, state, start, health)
    if not _standable(ex, dest, fresh=True):
        raise Replan("站位不稳：铸门阶梯的下一格未确认干燥承重和净空")
    if (head := _step_head(start, dest)) is not None and mining_name(ex, head, force=True) not in AIR:
        raise Replan("站位不稳：铸门阶梯缺少跨层净空")
    yield rec("move_to", ex.move_to(pos=aim or _center(dest), rng=0, stop_on=_STOP),
              pos=list(dest), purpose="portal_cast_stair")
    return _guard(ex, state, dest, health)


def _bucket(ex, state, pos, used, gained, check, *, target=None, on_receipt=None):
    check()
    state.refresh_inventory(ex.client)
    before_used, before_gained = state.count(used), state.count(gained)
    evidence = yield from use_item_on(ex, state, pos, used, stop_on=_STOP, on_receipt=on_receipt)
    check()
    receipt = evidence["receipt"]
    reported = receipt.get("target")
    if (receipt.get("changed") is False or state.count(used) != before_used - 1
            or state.count(gained) != before_gained + 1
            or ((target is not None or reported is not None) and reported != list(target or pos))):
        raise Replan("铸门桶操作未确认预期的流体位置或背包变化")


def _interact_here(status, target):
    # Gateway goNear uses distance from the feet to the integer argument, not eye reach.
    return dist(_pos(status), target) <= 3.5 and _near(status, target, radius=_REACH)


def _top_visible(ex, status, pos, *, passable=AIR, read_block=None):
    x, y, z = pos
    aim = (x + 0.5, y + 0.01, z + 0.5)
    return (_interact_here(status, pos) and dist(eye_pos(status), aim) <= _REACH
            and ray_clear_to_point(ex, eye_pos(status), aim, passable=passable, reject_waterlogged=True,
                                   read_block=read_block or (lambda cell: _fresh(ex, cell))))


def _pour_air(ex, state, pos, item, check):
    status = check()
    x, y, z = pos
    if (mining_name(ex, pos, force=True) not in AIR or not _solid(ex, _ground(pos))
            or not all(_solid(ex, p) for p in _neighbors(pos)) or not _near(status, pos, radius=_REACH)
            or not ray_clear_to_point(ex, eye_pos(status), (x + 0.5, y + 0.01, z + 0.5),
                                      read_block=lambda cell: _fresh(ex, cell))):
        raise Replan("倒桶前未确认空槽、完整侧壁与可见的承载顶面")
    yield from _bucket(ex, state, pos, item, "bucket", check)


def _fill(ex, state, pos, item, check, verify, *, on_lingering=None):
    if not verify(_fresh(ex, pos)) or not _reach(ex, check(), pos):
        raise Replan("未确认可从干地收取静止流体源")
    yield from _bucket(ex, state, pos, "bucket", item, check)
    if verify(_fresh(ex, pos)):
        if on_lingering is not None:
            on_lingering()
        raise Replan("装桶后源格未消失")


def _lava(block):
    return is_lava_bucket_source(bare(block.get("name")), block.get("properties"))


def _water(block):
    return bare(block.get("name")) == "water" and is_water_source(block)


def dry_bank_routes(ex, start, goals, *, min_y, max_y, max_steps, reserved):
    """Yield shortest dry routes first. Each step is reversible, including its headroom."""
    goals = set(goals)
    if not goals or start in reserved or _above(start) in reserved:
        return

    @cache
    def standable(cell):
        return cell not in reserved and _above(cell) not in reserved and _standable(ex, cell)

    @cache
    def head_clear(cell):
        return cell not in reserved and mining_name(ex, cell) in AIR

    frontier = deque([(start, 0)])
    previous = {start: None}
    while frontier and goals:
        here, steps = frontier.popleft()
        if here in goals:
            goals.remove(here)
            route = []
            cell = here
            while cell != start:
                route.append(cell)
                cell = previous[cell]
            route.reverse()
            yield here, route
        remaining = max_steps - steps - 1
        if remaining < 0 or not goals:
            continue
        for x, y, z in _neighbors(here):
            for dy in (0, -1, 1):
                there = (x, y + dy, z)
                if (there in previous or not min_y <= there[1] <= max_y or not any(
                        abs(x - gx) + abs(z - gz) <= remaining and abs(there[1] - gy) <= remaining
                        for gx, gy, gz in goals
                ) or not standable(there)):
                    continue
                if (head := _step_head(here, there)) is not None and not head_clear(head):
                    continue
                previous[there] = here
                frontier.append((there, steps + 1))


def _source_routes(ex, start, sources, status, reserved, banks=None):
    """Select dry round trips, never a pathfinding target inside the pool."""
    for source in sources:
        x, y, z = source
        offsets = [(x + dx, z + dz) for dx in range(-3, 4) for dz in range(-3, 4)
                   if 1 <= abs(dx) + abs(dz) <= 3]
        offsets.sort(key=lambda p: abs(p[0] - start[0]) + abs(p[1] - start[2]))
        level = start[1]
        bank = banks.get(source) if banks else None
        if bank is not None and bank[1] == level and (offset := bank[::2]) in offsets:
            offsets.remove(offset)
            offsets.insert(0, offset)

        def can_scoop(stand):
            stance = {**status, "pos": _center(stand)}
            return (stand not in reserved and _interact_here(stance, source) and _standable(ex, stand)
                    and _reach(ex, stance, source))

        for sx, sz in offsets:
            stand = (sx, level, sz)
            if abs(sx - start[0]) + abs(sz - start[2]) > _RADIUS or not can_scoop(stand):
                continue
            for axes in ((0, 2), (2, 0)):
                route = _work_corridor(start, stand, axes)
                if not reserved.intersection(route) and all(_standable(ex, p) for p in route):
                    break
            else:
                continue
            yield source, route
            break
        else:
            if (bank is not None and 0 < abs(bank[1] - level) <= 2
                    and abs(bank[0] - start[0]) + abs(bank[2] - start[2]) <= _RADIUS and can_scoop(bank)):
                path = next(dry_bank_routes(ex, start, (bank,), min_y=level - 2, max_y=level + 2,
                                            max_steps=_RADIUS, reserved=reserved), None)
                if path is not None:
                    yield source, path[1]
                    continue
            levels = tuple(h for h in (y, y + 1) if 0 < abs(h - level) <= 2)
            if not levels:
                continue
            goals = ((sx, h, sz) for h in (*levels, level) for sx, sz in offsets
                     if abs(sx - start[0]) + abs(sz - start[2]) <= _RADIUS and can_scoop((sx, h, sz)))
            path = next(dry_bank_routes(ex, start, goals, min_y=level - 2, max_y=level + 2,
                                        max_steps=_RADIUS, reserved=reserved), None)
            if path is not None:
                yield source, path[1]


def _lava_routes(ex, state, start, needed, reserved, *, require_all=True):
    if state.count("lava_bucket") >= needed:
        return []
    status = state.refresh_status(ex.client, max_age_s=0)
    memo = memo_for(state)
    pools = memo.lava_pools(dimension="overworld", origin=status)
    banks = {p: pool.stance for pool in pools if pool.stance is not None for p in pool.sources}
    leads = tuple(islice((p for p in lava_anchors(state)
                          if p not in reserved and _near(status, p, radius=_RADIUS)), _LIMIT))
    seen = set()
    wanted = needed - state.count("lava_bucket")

    def sources(candidates):
        for pos in candidates:
            if (pos in seen or pos in reserved or not _near(status, pos, radius=_RADIUS)
                    or memo.lava_cooling(pos) or memo.cast_anchor_cooling(pos)):
                continue
            seen.add(pos)
            if observe_lava_source(ex, state, pos):
                yield pos
            else:
                memo.cool_cast_anchor(pos, dimension="overworld", reason="实读源格已不是可装桶的静止岩浆源")

    routes = list(islice(_source_routes(ex, start, sources(leads), status, reserved, banks), wanted))
    if len(routes) >= wanted:
        card_hit("C-1232", "台账已提供铸门所需全部可往返岩浆源，跳过扩大扫描")
        return routes
    hits = scan_blocks(ex, state, "lava", radius=_RADIUS, limit=_LIMIT,
                       properties={"level": "0"}, verify=False)["blocks"]
    routes.extend(islice(_source_routes(ex, start, sources(tuple(hit["pos"]) for hit in hits),
                                       status, reserved, banks), wanted - len(routes)))
    if len(routes) < wanted:
        traced = (source for lead in leads[:4] if (source := trace_lava_source(ex, state, lead)) is not None)
        routes.extend(islice(_source_routes(ex, start, sources(traced), status, reserved, banks),
                             wanted - len(routes)))
    if require_all and len(routes) < wanted:
        raise _blocked("未确认足够可往返装桶的静止岩浆源", "portal_lava_sources")
    return routes


def _reverse_route(start, route):
    return (*reversed(route[:-1]), start) if route else ()


def _reservoir(ex, state, home, front, frame, rows, work, item, owned, health):
    """A closed ground-level well, accessed from the top of its near wall."""
    unavailable = set(frame.ring) | set(frame.inside)
    unavailable.update(cell for source, route in rows for cell in (source, *route))
    for _, route in rows:
        prev = home
        for stand in route:
            unavailable.add(_above(stand))
            if (head := _step_head(prev, stand)) is not None:
                unavailable.add(head)
            prev = stand
    unavailable.update(cell for stairs, route in work for cell in (*stairs, *route))
    for side in ((front[1], -front[0]), (-front[1], front[0]), front, (-front[0], -front[1])):
        pos = _shift(home, side, 3)
        near_wall = _shift(home, side, 2)
        bank = _shift(home, side)
        walls = _neighbors(pos)
        if (unavailable.intersection((pos, *walls)) or not _standable(ex, bank)
                or mining_name(ex, pos, force=True) not in AIR or not _solid(ex, _ground(pos))
                or any(not _solid(ex, wall) and (
                    not item or mining_name(ex, wall, force=True) not in AIR or not _solid(ex, _ground(wall))
                ) for wall in walls)):
            continue
        # Place the near wall last; leave its line of sight open to the other walls.
        yield from _walk(ex, state, (bank,), "overworld")
        check = lambda: _guard(ex, state, bank, health)
        for wall in (*[wall for wall in walls if wall != near_wall], near_wall):
            yield from _put(ex, state, wall, item, owned, check)
        yield from _walk(ex, state, (home,), "overworld")
        return pos, bank, _above(near_wall)
    raise _blocked("单桶铸门未找到干燥的临时存水槽", "portal_cast_water")


def _reservoir_bucket(ex, state, reservoir, home, health, *, store):
    pos, bank, stand = reservoir
    yield from _walk(ex, state, (bank,), "overworld")
    yield from _step(ex, state, bank, stand, health)
    check = lambda: _guard(ex, state, stand, health)
    if store:
        yield from _pour_air(ex, state, pos, "water_bucket", check)
        if not _water(_fresh(ex, pos)):
            raise Replan("单桶暂存的水源未确认")
    else:
        yield from _fill(ex, state, pos, "water_bucket", check, _water)
    yield from _step(ex, state, stand, bank, health)
    yield from _walk(ex, state, (home,), "overworld")


def _collect_lava(ex, state, home, rows, health, *, required=True):
    while rows:
        source, route = rows.pop(0)
        stand = route[-1] if route else home
        slope = any(p[1] != home[1] for p in route)
        if slope:
            card_hit("C-1243", "沿干燥台阶换层往返取岩浆")
        yield from _walk(ex, state, route, "overworld", allow_steps=slope)
        status = _guard(ex, state, stand, health)
        if not observe_lava_source(ex, state, source):
            memo_for(state).cool_cast_anchor(source, dimension="overworld", reason="实读源格已不可装桶")
            yield from _walk(ex, state, _reverse_route(home, route), "overworld", allow_steps=slope)
            continue
        if not (yield from plug_lava_flows(ex, state, status, source)):
            memo = memo_for(state)
            memo.record_lava_failure(source)
            memo.cool_cast_anchor(source, dimension="overworld", reason="取浆位挡流失败")
            raise Replan("挡流没确认：铸门取浆位未能挡住流浆")
        status = _guard(ex, state, stand, health)
        if not _interact_here(status, source):
            raise Replan("装岩浆前未确认不会触发自动寻路")
        remember_lava_stance(ex, state, status, source, route=route)
        yield from _fill(ex, state, source, "lava_bucket", lambda: _guard(ex, state, stand, health), _lava,
                         on_lingering=lambda: memo_for(state).cool_cast_anchor(
                             source, dimension="overworld", reason="装桶后源格未消失"))
        memo_for(state).record_lava_success(source)
        card_hit("C-1232", "铸门装桶实收入包，登记此处成功")
        yield from _walk(ex, state, _reverse_route(home, route), "overworld", allow_steps=slope)
        return True
    if required:
        raise _blocked("可往返的静止岩浆源已耗尽", "portal_lava_sources")
    return False


def _mold_blocks(pos, front, solid):
    rear = _shift(pos, front, -1)
    front_wall = _shift(pos, front)
    sides = [p for p in _neighbors(pos) if p not in (front_wall, rear)]
    yield _ground(pos)
    for side in sides:
        if not solid(side) and not solid(_ground(side)):
            yield _shift(side, front)
        yield side
    if not solid(rear) and not solid(_ground(rear)):
        yield _shift(sides[0], front, -1)
    yield rear
    yield from map(_above, (*sides, rear))
    yield _above(_above(rear))


def _mold(ex, state, pos, front, item, owned, check, put):
    for cell in _mold_blocks(pos, front, lambda p: _solid(ex, p)):
        yield from put(ex, state, cell, item, owned, check)
    return cell


def _water_face(ex, pos, back, front, stance, *, read_block=None):
    read = read_block or (lambda cell: _fresh(ex, cell))
    drop = _above(pos)
    water = _above(drop)
    eye, center = eye_pos(stance), block_center(back)
    dx, dy, dz = (eye[i] - center[i] for i in range(3))
    ax, ay, az = abs(dx), abs(dy), abs(dz)
    # §4.4 / session.js useBucket: the top override precedes axis selection;
    # X wins horizontal ties and either horizontal axis must beat or tie Y.
    inward = (dx * front[0] > 0 and ax >= max(ay, az) if front[0]
              else dz * front[1] > 0 and az > ax and az >= ay)
    aim = (center[0] + 0.49 * front[0], center[1], center[2] + 0.49 * front[1])
    if (dy > 0.5 or not inward or _shift(back, front) != water
            or not _interact_here(stance, back) or not _solid_block(read(back))
            or not ray_clear_to_point(ex, eye, aim, read_block=read)
            or any(bare(read(p).get("name")) not in AIR for p in (water, drop))
            or not all(_solid_block(read(p)) for p in _neighbors(drop))):
        raise Replan("未确认模具上层四壁、下流水道及朝内倒水面")
    return water


def _cool(ex, state, pos, back, front, lower_check, *, on_cast=None):
    water = _water_face(ex, pos, back, front, lower_check())
    yield from _cool_at(ex, state, pos, back, water, lower_check, allow_pending=True, on_cast=on_cast)


def _cool_at(ex, state, pos, click, water, lower_check, *, allow_pending=False, pool=False, on_cast=None):
    if not _lava(_fresh(ex, pos)):
        raise Replan("倒水前未确认静止岩浆")
    if pool:
        card_hit("C-984", "池边岩浆源直接浇成门底")
    converted = False
    scope = state.world_scope()

    def confirm():
        nonlocal converted
        converted = mining_name(ex, pos, force=True) == OBSIDIAN
        if converted and on_cast is not None:
            on_cast(pos)

    def remember_on_receipt(receipt):
        if not receipt.get("dimension_changed") and state.world_scope() == scope:
            confirm()

    yield from _bucket(ex, state, click, "water_bucket", "bucket", lower_check, target=water,
                       on_receipt=remember_on_receipt if on_cast is not None else None)
    if allow_pending:
        card_hit("C-1012", "高一格水源下流冷却岩浆")
    deadline = time.monotonic() + 1.5
    while not converted:
        lower_check()
        confirm()
        if converted or time.monotonic() >= deadline:
            break
        yield rec("wait_portal_cast", pos=list(pos))
        if (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(0.15, remaining))
    if allow_pending and not converted:
        raise Replan("未确认目标格的静止岩浆凝成黑曜石")
    try:
        yield from _fill(ex, state, water, "water_bucket", lower_check, _water)
    except Replan as err:
        code, _ = failure(err)
        if (not allow_pending or "抢占" in str(err)
                or code not in ("replan", "cannot_interact", "out_of_reach", "out_of_range")):
            raise
        lower_check()
        yield rec("portal_cast_water_pending", pos=list(water), error_code=code, error=str(err))
    else:
        if not converted:
            raise Replan("未确认目标格的静止岩浆凝成黑曜石，已收回水源")
        if allow_pending:
            card_hit("C-1012", "冷却后收回水源")
        card_hit("C-908", "门框格确认凝成黑曜石并收回水桶")


def _wait_dry(ex, cells, check, *, stands=False):
    predicate = _standable if stands else lambda ex, p: mining_name(ex, p, force=True) in AIR
    deadline = time.monotonic() + 1.5
    while True:
        check()
        if all(predicate(ex, p) for p in cells):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Replan("施工退路未恢复干燥，留在安全站位")
        yield rec("wait_portal_cast", reason="dry_retreat")
        time.sleep(min(0.15, remaining))


def _work_steps(ex, pos, home, front, standable=None):
    standable = standable or (lambda cell: _standable(ex, cell))
    stairs = _stairs(pos, front, home[1])
    base = stairs[0]
    # On the single-bucket round trip, the new treads and mold are still up.
    unavailable = {cell[::2] for cell in stairs[1:]}
    unavailable.update(cell[::2] for cell in _neighbors(pos))
    for side in ((front[1], -front[0]), (-front[1], front[0])):
        unavailable.add(_shift(_shift(pos, side), front)[::2])
    if home[::2] not in unavailable:
        for axes in ((0, 2), (2, 0)):
            route = _work_corridor(home, base, axes)
            if len(route) <= 12 and all(p[::2] not in unavailable and standable(p) for p in route):
                return stairs, route
    return None


def _cast_pose(stand, front=None):
    pos = _center(stand)
    if front is not None:
        pos[0] -= front[0] * 0.34
        pos[2] -= front[1] * 0.34
    return pos


def _tread_blocks(step):
    floor = _ground(step)
    return _ground(floor), floor


def _dry_stance(read, cell):
    return (_stable_block(read(_ground(cell)), stance=True)
            and _stance_clear(read(cell)) and _stance_clear(read(_above(cell))))


def _shaped_cell_peak(ex, status, read_site, pos, front, work):
    """Preview the same placements, bucket faces and reverse steps as the live cast."""
    stairs, _ = work
    edits = {}
    air, solid = {"name": "air"}, {"name": "cobblestone"}

    def read(cell):
        return edits[cell] if cell in edits else read_site(cell)

    def is_solid(cell):
        return _solid_block(read(cell))

    def is_air(cell):
        return bare(read(cell).get("name")) in AIR

    def stance(cell, direction=None):
        return {**status, "pos": _cast_pose(cell, direction)}

    def dry_step(prev, step):
        return (_dry_stance(read, prev) and _dry_stance(read, step)
                and is_air(_step_head(prev, step)))

    def put(cell, at, owned):
        if is_solid(cell):
            return True
        if (not is_placement_space(read(cell))
                or not _reach(ex, at, cell, passable=_CAST_CLEAR, read_block=read)
                or not any(is_solid(p) for p in (*_neighbors(cell), _ground(cell), _above(cell)))):
            return False
        edits[cell] = solid
        owned.append(cell)
        return True

    def remove(cell, at):
        if not _reach(ex, at, cell, read_block=read):
            return False
        edits[cell] = air
        return True

    treads = []
    for prev, step in zip(stairs, stairs[1:]):
        owned = []
        at = stance(prev)
        if not all(put(cell, at, owned) for cell in _tread_blocks(step)) or not dry_step(prev, step):
            return None
        treads.append(owned)
    near, lower = stairs[-1], stairs[-2]
    at, down = stance(near, front), stance(lower)
    mold = []
    for back in _mold_blocks(pos, front, is_solid):
        if not put(back, at, mold):
            return None
    if (not is_air(pos) or not dry_step(near, lower) or not is_solid(_ground(pos))
            or not all(is_solid(p) for p in _neighbors(pos))
            or not _top_visible(ex, at, pos, read_block=read)):
        return None
    try:
        water = _water_face(ex, pos, back, front, down, read_block=read)
    except Replan:
        return None
    if not _reach(ex, down, water, read_block=read):
        return None
    peak = len(mold) + sum(map(len, treads))
    edits[pos] = {"name": OBSIDIAN}
    floor = _ground(pos)
    at = stance(near)
    if not all(remove(p, at) for p in reversed(mold) if p != floor):
        return None
    for a, b, placed in zip(reversed(stairs[1:]), reversed(stairs[:-1]), reversed(treads)):
        if not dry_step(a, b) or not all(remove(p, stance(b)) for p in reversed(placed)):
            return None
        if b == stairs[-3] and floor in mold and not remove(floor, stance(b)):
            return None
    return peak


def plan_shaped_cast(ex, state, start, front, missing, *, frame, cut, fill):
    """Budget reusable blocks on the finished site, including earlier casts in ring order."""
    if not missing:
        return None, 0
    # §4.4 goNear measures to the click's integer corner. Keep the mold on
    # the negative side and reach it around the frame, never through the future doorway.
    cast_front = (-abs(front[0]), -abs(front[1]))
    face_cells = {frame.at(u, 0) for u in range(4)} if cast_front != front else ()

    @cache
    def observed(cell):
        if cell in fill:
            return {"name": "cobblestone"}
        if cell in cut:
            return {"name": "air"}
        return mining_block(ex, cell)

    @cache
    def standable(cell):
        return _dry_stance(observed, cell)

    side = (front[1], -front[0])
    for depth in range(4):
        for lateral in (3, -3, 4, -4, 2, -2):
            home = _shift(_shift(start, side, lateral), cast_front, depth + (2 if face_cells else 0))
            approaches = (_work_corridor(start, home, axes) for axes in ((0, 2), (2, 0)))
            approach = next((route for route in approaches if all(
                p not in face_cells and standable(p) for p in route
            )), None)
            if approach is None:
                continue
            work = []
            peak = 0
            cast = set()

            def read(cell):
                return {"name": OBSIDIAN} if cell in cast else observed(cell)

            for pos in missing:
                step = _work_steps(ex, pos, home, cast_front, standable)
                if step is None or (need := _shaped_cell_peak(ex, state.st, read, pos, cast_front, step)) is None:
                    break
                peak = max(peak, need)
                work.append(step)
                cast.add(pos)
            else:
                return (approach, work, cast_front), peak


def _cast_cell(ex, state, pos, home, front, item, rows, health, reservoir, work, *, resupply=None,
               needed=1, cover=(), mold_peak=0, on_cast=None):
    stairs, route = work
    stored = not state.count("lava_bucket") and not state.count("bucket")
    if resupply is not None and (stored or not state.count("water_bucket")):
        raise Replan("自建铸门须分开保留水桶及岩浆桶或空桶")
    if stored:
        yield from _reservoir_bucket(ex, state, reservoir, home, health, store=True)
        card_hit("C-908", "单桶先存水，再往返取岩浆")
    if not state.count("lava_bucket"):
        if resupply is None:
            yield from _collect_lava(ex, state, home, rows, health)
        elif not (yield from _collect_lava(ex, state, home, rows, health, required=False)):
            yield from resupply(ex, state, home, health, needed=needed)
    if resupply is not None:
        state.refresh_inventory(ex.client)
        if state.count(item) < mold_peak:
            raise Replan("运浆后可回收建材不足以支撑该门位铸造")
    yield from _walk(ex, state, route, "overworld", allow_steps=resupply is not None)
    treads = []
    put = _put if resupply is None else partial(_put, clear_cover=True)
    for prev, step in zip(stairs, stairs[1:]):
        owned = []
        check = lambda: _guard(ex, state, prev, health)
        for cell in _tread_blocks(step):
            yield from put(ex, state, cell, item, owned, check)
        treads.append(owned)
        yield from _step(ex, state, prev, step, health)

    near, lower = stairs[-1], stairs[-2]
    near_check = lambda: _guard(ex, state, near, health)
    lower_check = lambda: _guard(ex, state, lower, health)
    aim = _cast_pose(near, front)
    yield from _step(ex, state, near, near, health, aim=aim)
    if cover:
        for cell in (pos, _above(pos), _above(_above(pos))):
            if cell in cover:
                yield from _clear_cast_cover(ex, cell, near_check)
    owned = []
    back = yield from _mold(ex, state, pos, front, item, owned, near_check, put)
    stance = near_check()
    down = {**stance, "pos": _center(lower)}
    water = _water_face(ex, pos, back, front, down)
    if resupply is not None and (not _standable(ex, lower, fresh=True)
                                or mining_name(ex, _step_head(near, lower), force=True) not in AIR
                                or not _top_visible(ex, stance, pos) or not _reach(ex, down, water)):
        raise Replan("倒浆前未确认原地倒桶和干燥收水退路")
    yield from _pour_air(ex, state, pos, "lava_bucket", near_check)
    yield from _step(ex, state, near, lower, health)
    if stored:
        for a, b in zip(reversed(stairs[:-1]), reversed(stairs[:-2])):
            yield from _step(ex, state, a, b, health)
        yield from _walk(ex, state, _reverse_route(home, route), "overworld")
        yield from _reservoir_bucket(ex, state, reservoir, home, health, store=False)
        yield from _walk(ex, state, route, "overworld")
        for a, b in zip(stairs, stairs[1:-1]):
            yield from _step(ex, state, a, b, health)
    if resupply is None:
        yield from _cool(ex, state, pos, back, front, lower_check, on_cast=on_cast)
    else:
        water = _water_face(ex, pos, back, front, lower_check())
        yield from _cool_at(ex, state, pos, back, water, lower_check, on_cast=on_cast)
        yield from _wait_dry(ex, (water, _above(pos)), lower_check)
        card_hit("C-1249", "自建门位的一格已浇成黑曜石、收水并确认退水")
    # Use the center on return so a missed scoop cannot wet us across the tread edge.
    yield from _step(ex, state, lower, near, health)
    floor = _ground(pos)
    remove_floor = floor in owned
    # Cleanup can see through receding water, but the working step must stay dry.
    mold_passable = AIR | {"water"}
    for p in reversed(owned):
        if p != floor:
            yield from _remove(ex, state, p, item, near_check, passable=mold_passable)
    for a, b, placed in zip(reversed(stairs[1:]), reversed(stairs[:-1]), reversed(treads)):
        yield from _step(ex, state, a, b, health)
        for p in reversed(placed):
            yield from _remove(ex, state, p, item, lambda: _guard(ex, state, b, health))
        if remove_floor and b == stairs[-3]:
            yield from _remove(ex, state, floor, item, lambda: _guard(ex, state, b, health))
    yield from _walk(ex, state, _reverse_route(home, route), "overworld", allow_steps=resupply is not None)


def plan_cast_access(ex, state, start, front, missing, *, wall_stand=None, item=None, direct=()):
    if wall_stand is not None:
        from .nether_cast_wall import plan_wall_access

        return plan_wall_access(ex, state, start, wall_stand, front, missing, item, direct)
    side = (front[1], -front[0])
    # The gateway's interact calls goNear(s, p, 3) before choosing the face.
    # The lower step stays inside its 3.5-block no-walk radius on the negative
    # side; on the positive side the anchor's integer corner can be too far.
    cast_front = (-abs(front[0]), -abs(front[1]))
    for lateral in (3, -3):
        home = _shift(start, side, lateral)
        approach = _work_route_to(ex, start, (home,), max_steps=4)
        if not approach:
            continue
        work = [_work_steps(ex, pos, approach[-1], cast_front) for pos in missing]
        if all(step is not None for step in work):
            if cast_front != front:
                card_hit("C-1012", "从负轴侧施工，避免倒水前网关自动寻路")
            return approach, work, cast_front
    return None


def cast_frame_cells(ex, state, frame, start, front, item, missing, access, *, wall=False, pool_work=(),
                     shaped=False, cover=(), mold_peak=0):
    health = state.refresh_status(ex.client, max_age_s=0).get("health", 20)
    memo = memo_for(state)
    placed = None

    def remember(pos):
        nonlocal placed
        if placed is None:
            placed = {cell for cell, name in mining_names(ex, frame.ring, state=state, force=True).items()
                      if name == OBSIDIAN}
        placed.add(pos)
        memo.record_partial_portal("overworld", frame.base, frame.axis, placed, stand=start)

    if pool_work:
        from .nether_cast_pool import cast_pool_bottom

        yield from cast_pool_bottom(ex, state, start, pool_work, item, on_cast=remember)
    if not missing:
        return
    approach, work, cast_front = access
    caster = partial(_cast_cell, cover=cover) if cover else _cast_cell
    if wall:
        from .nether_cast_wall import cast_wall_cell

        caster = cast_wall_cell
    home = approach[-1]
    yield from _walk(ex, state, approach, "overworld", allow_steps=shaped)
    reserved = {*frame.ring, *map(_ground, frame.ring)}
    if shaped:
        reserved.update(frame.inside)
        reserved.update(_shift(p, front, -1) for p in (*frame.ring, *frame.inside))
    rows = _lava_routes(ex, state, home, len(missing), reserved, require_all=not shaped)
    reservoir = None
    owned = []
    if not shaped and rows and not (state.count("lava_bucket") or state.count("bucket")):
        reservoir = yield from _reservoir(ex, state, home, front, frame, rows, work, item, owned, health)
    if shaped:
        from .nether_portal_supply import fetch_portal_lava

        for index, (pos, work_step) in enumerate(zip(missing, work)):
            yield from _cast_cell(ex, state, pos, home, cast_front, item, rows, health, reservoir,
                                  work_step, resupply=fetch_portal_lava, needed=len(missing) - index,
                                  mold_peak=mold_peak, on_cast=remember)
    else:
        for pos, work_step in zip(missing, work):
            yield from caster(ex, state, pos, home, cast_front, item, rows, health, reservoir, work_step,
                              on_cast=remember)
    if reservoir is not None:
        bank = reservoir[1]
        yield from _walk(ex, state, (bank,), "overworld")
        for p in reversed(owned):
            yield from _remove(ex, state, p, item, lambda: _guard(ex, state, bank, health))
        yield from _walk(ex, state, (home,), "overworld")
    yield from _walk(ex, state, _reverse_route(start, approach), "overworld", allow_steps=shaped)
