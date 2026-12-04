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
from .nether_cast_access import lava_anchors
from .mining_terrain import mining_block, mining_blocks, mining_name
from .nether_mining import _work_corridor, _work_route_to, _work_standing
from .nether_site import (
    OBSIDIAN, SOLID, _above, _cell, _center, _dimension, _flag, _ground, _near,
    _neighbors, _pos, _standable, _step_head, _walk, portal_igniter,
)
from .sightline import block_center, can_reach_block, eye_pos, ray_clear_to_point
from .water_source import is_water_source
from .world_memo import is_lava_bucket_source, memo_for

_RADIUS = 12
_LIMIT = 32
_STOP = ("hurt", "death")
_REACH = 4.25
_CAST_CLEAR = AIR | PASSABLE_COVER


def _local(pos, sites):
    return bool(pos.get("pos")) and any(_near(pos, cell, radius=_RADIUS) for cell in sites)


def _anchors(state, category, landmark):
    memo = memo_for(state)
    return dict.fromkeys(chain((entry.pos for entry in memo.query(category)), memo.landmarks(landmark)))


def cast_supplied(state) -> bool:
    """Cheap dispatch evidence only. The caster rechecks sources, stance, and containment."""
    if not state.ready or _dimension(state.st) != "overworld":
        return False
    if not (portal_igniter(state) or (state.count("flint") and state.count("iron_ingot"))):
        return False
    if state.count("water_bucket"):
        return bool(state.count("lava_bucket") or lava_anchors(state))
    if not state.count("bucket"):
        return False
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


def _guard(ex, state, stand, health):
    status = state.refresh_status(ex.client, max_age_s=0)
    if (_dimension(status) != "overworld" or _cell(_pos(status)) != stand
            or status.get("health", 20) < health or not _work_standing(ex, status, force=True)):
        raise Replan("铸门时未保持原干燥承重站位，或已受伤")
    return status


def _blocked(reason, predicate):
    return EnvBlocked(reason, missing_predicate=predicate,
                      searched_volume=f"{_RADIUS} 格内最多 {_LIMIT} 个源格或 8 个邻近门位",
                      wake_on="chunk_moved")


def _reach(ex, status, pos, *, passable=AIR):
    return can_reach_block(ex, status, pos, reach=_REACH, passable=passable, reject_waterlogged=True,
                           read_block=lambda cell: _fresh(ex, cell))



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

def _put(ex, state, pos, item, owned, check, *, clear_cover=False):
    block = _fresh(ex, pos)
    if _solid_block(block):
        return
    stance = check()
    if (clear_cover and bare(block.get("name")) not in AIR and is_placement_space(block)):
        yield from clear_placement_cover(ex, state, pos, stance)
        stance = check()
        block = _fresh(ex, pos)
    if (not item or bare(block.get("name")) not in AIR
            or not _reach(ex, stance, pos, passable=AIR | PASSABLE_COVER if clear_cover else AIR)
            or not any(_solid(ex, p) for p in (*_neighbors(pos), _ground(pos), _above(pos)))):
        raise Replan("未确认铸门模具的干燥空格、贴面或触达")
    yield from place_block(ex, state, item, pos, check_status=lambda _: check(),
                           on_confirmed=lambda cell, _: owned.append(cell))
    check()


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
    if not _standable(ex, dest):
        raise Replan("铸门阶梯的下一格未确认干燥承重和净空")
    if (head := _step_head(start, dest)) is not None and mining_name(ex, head, force=True) not in AIR:
        raise Replan("铸门阶梯缺少跨层净空")
    yield rec("move_to", ex.move_to(pos=aim or _center(dest), rng=0, stop_on=_STOP),
              pos=list(dest), purpose="portal_cast_stair")
    return _guard(ex, state, dest, health)


def _bucket(ex, state, pos, used, gained, check, *, target=None):
    check()
    state.refresh_inventory(ex.client)
    before_used, before_gained = state.count(used), state.count(gained)
    evidence = yield from use_item_on(ex, state, pos, used, stop_on=_STOP)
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


def _top_visible(ex, status, pos, *, passable=AIR):
    x, y, z = pos
    aim = (x + 0.5, y + 0.01, z + 0.5)
    return (_interact_here(status, pos) and dist(eye_pos(status), aim) <= _REACH
            and ray_clear_to_point(ex, eye_pos(status), aim, passable=passable, reject_waterlogged=True,
                                   read_block=lambda cell: _fresh(ex, cell)))


def _pour_air(ex, state, pos, item, check):
    status = check()
    x, y, z = pos
    if (mining_name(ex, pos, force=True) not in AIR or not _solid(ex, _ground(pos))
            or not all(_solid(ex, p) for p in _neighbors(pos)) or not _near(status, pos, radius=_REACH)
            or not ray_clear_to_point(ex, eye_pos(status), (x + 0.5, y + 0.01, z + 0.5),
                                      read_block=lambda cell: _fresh(ex, cell))):
        raise Replan("倒桶前未确认空槽、完整侧壁与可见的承载顶面")
    yield from _bucket(ex, state, pos, item, "bucket", check)


def _fill(ex, state, pos, item, check, verify):
    if not verify(_fresh(ex, pos)) or not _reach(ex, check(), pos):
        raise Replan("未确认可从干地收取静止流体源")
    yield from _bucket(ex, state, pos, "bucket", item, check)
    if verify(_fresh(ex, pos)):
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
    leads = (p for p in lava_anchors(state) if p not in reserved and _near(status, p, radius=_RADIUS))
    seen = set()
    wanted = needed - state.count("lava_bucket")

    def sources(candidates):
        for pos in candidates:
            if (pos in seen or pos in reserved or not _near(status, pos, radius=_RADIUS)
                    or memo.lava_cooling(pos)):
                continue
            seen.add(pos)
            if observe_lava_source(ex, state, pos):
                yield pos

    routes = list(islice(_source_routes(ex, start, sources(islice(leads, _LIMIT)), status, reserved, banks), wanted))
    if len(routes) >= wanted:
        card_hit("C-1232", "台账已提供铸门所需全部可往返岩浆源，跳过扩大扫描")
        return routes
    hits = scan_blocks(ex, state, "lava", radius=_RADIUS, limit=_LIMIT,
                       properties={"level": "0"}, verify=False)["blocks"]
    routes.extend(islice(_source_routes(ex, start, sources(tuple(hit["pos"]) for hit in hits),
                                       status, reserved, banks), wanted - len(routes)))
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
            yield from _walk(ex, state, _reverse_route(home, route), "overworld", allow_steps=slope)
            continue
        if not (yield from plug_lava_flows(ex, state, status, source)):
            memo_for(state).record_lava_failure(source)
            raise Replan("铸门取浆位未能挡住流浆")
        status = _guard(ex, state, stand, health)
        if not _interact_here(status, source):
            raise Replan("装岩浆前未确认不会触发自动寻路")
        remember_lava_stance(ex, state, status, source, route=route)
        yield from _fill(ex, state, source, "lava_bucket", lambda: _guard(ex, state, stand, health), _lava)
        memo_for(state).record_lava_success(source)
        card_hit("C-1232", "铸门装桶实收入包，登记此处成功")
        yield from _walk(ex, state, _reverse_route(home, route), "overworld", allow_steps=slope)
        return True
    if required:
        raise _blocked("可往返的静止岩浆源已耗尽", "portal_lava_sources")
    return False


def _mold(ex, state, pos, front, item, owned, check, put):
    rear = _shift(pos, front, -1)
    front_wall = _shift(pos, front)
    sides = [p for p in _neighbors(pos) if p not in (front_wall, rear)]
    yield from put(ex, state, _ground(pos), item, owned, check)
    for side in sides:
        if not _solid(ex, side) and not _solid(ex, _ground(side)):
            yield from put(ex, state, _shift(side, front), item, owned, check)
        yield from put(ex, state, side, item, owned, check)
    if not _solid(ex, rear) and not _solid(ex, _ground(rear)):
        yield from put(ex, state, _shift(sides[0], front, -1), item, owned, check)
    yield from put(ex, state, rear, item, owned, check)
    for wall in (*sides, rear):
        yield from put(ex, state, _above(wall), item, owned, check)
    back = _above(_above(rear))
    yield from put(ex, state, back, item, owned, check)
    return back


def _water_face(ex, pos, back, front, stance):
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
            or not _near(stance, back, radius=_REACH) or not _solid(ex, back)
            or not ray_clear_to_point(ex, eye, aim, read_block=lambda cell: _fresh(ex, cell))
            or mining_name(ex, water, force=True) not in AIR
            or mining_name(ex, drop, force=True) not in AIR
            or not all(_solid(ex, p) for p in _neighbors(drop))):
        raise Replan("未确认模具上层四壁、下流水道及朝内倒水面")
    return water


def _cool(ex, state, pos, back, front, lower_check):
    water = _water_face(ex, pos, back, front, lower_check())
    yield from _cool_at(ex, state, pos, back, water, lower_check, allow_pending=True)


def _cool_at(ex, state, pos, click, water, lower_check, *, allow_pending=False, pool=False):
    if not _lava(_fresh(ex, pos)):
        raise Replan("倒水前未确认静止岩浆")
    if pool:
        card_hit("C-984", "池边岩浆源直接浇成门底")
    yield from _bucket(ex, state, click, "water_bucket", "bucket", lower_check, target=water)
    if allow_pending:
        card_hit("C-1012", "高一格水源下流冷却岩浆")
    deadline = time.monotonic() + 1.5
    while True:
        lower_check()
        converted = mining_name(ex, pos, force=True) == OBSIDIAN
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


def _work_steps(ex, pos, home, front):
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
            if len(route) <= 12 and all(p[::2] not in unavailable and _standable(ex, p) for p in route):
                return stairs, route
    return None


def _shaped_molds_clear(ex, state, front, missing, work, cut):
    clear = set()
    chute = set()
    supports = set()
    for pos, (stairs, _) in zip(missing, work):
        clear.update((*stairs, *map(_above, stairs)))
        chute.update((_above(pos), _above(_above(pos))))
        supports.update(p for step in stairs[1:] for p in (_ground(step), _ground(_ground(step))))
        rear = _shift(pos, front, -1)
        sides = [p for p in _neighbors(pos) if p not in (rear, _shift(pos, front))]
        supports.update((_ground(pos), rear, *sides, *map(_above, (rear, *sides)), _above(_above(rear))))
        supports.update(_shift(p, front) for p in sides)
        supports.add(_shift(sides[0], front, -1))
    blocks = mining_blocks(ex, clear | chute | supports, state=state)
    return (all(p in cut or bare(blocks.get(p, {}).get("name")) in AIR for p in chute)
            and all(p in cut or is_placement_space(blocks.get(p, {})) for p in clear)
            and all(p in cut or is_placement_space(blocks.get(p, {}))
                    or _solid_block(blocks.get(p, {})) for p in supports))


def _cast_cell(ex, state, pos, home, front, item, rows, health, reservoir, work, *, resupply=None, cover=()):
    stairs, route = work
    stored = not state.count("lava_bucket") and not state.count("bucket")
    if stored:
        yield from _reservoir_bucket(ex, state, reservoir, home, health, store=True)
        card_hit("C-908", "单桶先存水，再往返取岩浆")
    if not state.count("lava_bucket"):
        if resupply is None:
            yield from _collect_lava(ex, state, home, rows, health)
        elif not (yield from _collect_lava(ex, state, home, rows, health, required=False)):
            yield from resupply(ex, state, home, health)
    yield from _walk(ex, state, route, "overworld")
    treads = []
    put = _put if resupply is None else partial(_put, clear_cover=True)
    for prev, step in zip(stairs, stairs[1:]):
        owned = []
        check = lambda: _guard(ex, state, prev, health)
        yield from put(ex, state, _ground(_ground(step)), item, owned, check)
        yield from put(ex, state, _ground(step), item, owned, check)
        treads.append(owned)
        yield from _step(ex, state, prev, step, health)

    near, lower = stairs[-1], stairs[-2]
    near_check = lambda: _guard(ex, state, near, health)
    lower_check = lambda: _guard(ex, state, lower, health)
    aim = _center(near)
    aim[0] -= front[0] * 0.34
    aim[2] -= front[1] * 0.34
    yield from _step(ex, state, near, near, health, aim=aim)
    if cover:
        for cell in (pos, _above(pos), _above(_above(pos))):
            if cell in cover:
                yield from _clear_cast_cover(ex, cell, near_check)
    owned = []
    back = yield from _mold(ex, state, pos, front, item, owned, near_check, put)
    _water_face(ex, pos, back, front, {**near_check(), "pos": _center(lower)})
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
        yield from _cool(ex, state, pos, back, front, lower_check)
    else:
        water = _water_face(ex, pos, back, front, lower_check())
        yield from _cool_at(ex, state, pos, back, water, lower_check)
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
    yield from _walk(ex, state, _reverse_route(home, route), "overworld")


def plan_cast_access(ex, state, start, front, missing, *, wall_stand=None, item=None, direct=(), cut=None):
    if wall_stand is not None:
        from .nether_cast_wall import plan_wall_access

        return plan_wall_access(ex, state, start, wall_stand, front, missing, item, direct)
    side = (front[1], -front[0])
    # The gateway's interact calls goNear(s, p, 3) before choosing the face.
    # The lower step stays inside its 3.5-block no-walk radius on the negative
    # side; on the positive side the anchor's integer corner can be too far.
    cast_front = (-abs(front[0]), -abs(front[1]))
    if cut is not None and cast_front != front:
        return None
    staging = ((0, 3), (0, -3)) if cut is None else (
        (depth, lateral) for depth in range(4) for lateral in (3, -3, 4, -4, 2, -2)
    )
    for depth, lateral in staging:
        home = _shift(_shift(start, side, lateral), cast_front, depth)
        approach = _work_route_to(ex, start, (home,), max_steps=7 if cut is not None else 4)
        if not approach:
            continue
        work = [_work_steps(ex, pos, approach[-1], cast_front) for pos in missing]
        if all(step is not None for step in work) and (
                cut is None or _shaped_molds_clear(ex, state, front, missing, work, cut)):
            if cast_front != front:
                card_hit("C-1012", "从负轴侧施工，避免倒水前网关自动寻路")
            return approach, work, cast_front
    return None


def cast_frame_cells(ex, state, frame, start, front, item, missing, access, *, wall=False, pool_work=(),
                     shaped=False, cover=()):
    health = state.refresh_status(ex.client, max_age_s=0).get("health", 20)
    if pool_work:
        from .nether_cast_pool import cast_pool_bottom

        yield from cast_pool_bottom(ex, state, start, pool_work, item)
    if not missing:
        return
    approach, work, cast_front = access
    caster = partial(_cast_cell, cover=cover) if cover else _cast_cell
    if wall:
        from .nether_cast_wall import cast_wall_cell

        caster = cast_wall_cell
    home = approach[-1]
    yield from _walk(ex, state, approach, "overworld")
    reserved = {*frame.ring, *map(_ground, frame.ring)}
    if shaped:
        reserved.update(frame.inside)
        reserved.update(_shift(p, front, -1) for p in (*frame.ring, *frame.inside))
    rows = _lava_routes(ex, state, home, len(missing), reserved, require_all=not shaped)
    reservoir = None
    owned = []
    if rows and not (state.count("lava_bucket") or state.count("bucket")):
        reservoir = yield from _reservoir(ex, state, home, front, frame, rows, work, item, owned, health)
    if shaped:
        from .nether_portal_supply import fetch_portal_lava

        for pos, work_step in zip(missing, work):
            yield from _cast_cell(ex, state, pos, home, cast_front, item, rows, health, reservoir,
                                  work_step, resupply=fetch_portal_lava)
    else:
        for pos, work_step in zip(missing, work):
            yield from caster(ex, state, pos, home, cast_front, item, rows, health, reservoir, work_step)
    if reservoir is not None:
        bank = reservoir[1]
        yield from _walk(ex, state, (bank,), "overworld")
        for p in reversed(owned):
            yield from _remove(ex, state, p, item, lambda: _guard(ex, state, bank, health))
        yield from _walk(ex, state, (home,), "overworld")
    yield from _walk(ex, state, _reverse_route(start, approach), "overworld")
