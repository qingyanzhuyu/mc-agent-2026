"""Dry, contained bucket work for a portal frame (one source per ring cell)."""
from __future__ import annotations

import time
from itertools import chain, islice

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import rec
from .field import place_block, scan_blocks
from .interaction import use_item_on
from .items import AIR, bare
from .mining_terrain import mining_block, mining_name
from .nether_mining import _fetch_water, _water_source, _work_corridor, _work_route_to, _work_standing
from .nether_site import (
    OBSIDIAN, SOLID, _above, _cell, _center, _dimension, _flag, _ground, _near,
    _neighbors, _pos, _standable, _walk,
)
from .sightline import block_center, can_reach_block, eye_pos, ray_clear_to_point
from .world_memo import is_lava_bucket_source, memo_for

_RADIUS = 12
_LIMIT = 32
_STOP = ("hurt", "death")
_REACH = 4.25


def _local(pos, sites):
    return bool(pos.get("pos")) and any(_near(pos, cell, radius=_RADIUS) for cell in sites)


def _anchors(state, category, landmark):
    memo = memo_for(state)
    return dict.fromkeys(chain((entry.pos for entry in memo.query(category)), memo.landmarks(landmark)))


def cast_supplied(state) -> bool:
    """Cheap dispatch evidence only. The caster rechecks sources, stance, and containment."""
    if not state.ready or _dimension(state.st) != "overworld":
        return False
    if not (state.count("flint_and_steel") or (state.count("flint") and state.count("iron_ingot"))):
        return False
    if not (state.count("water_bucket") or (state.count("bucket") and _local(
            state.st, _anchors(state, "water", "water_source")))):
        return False
    return bool(state.count("lava_bucket") or _local(state.st, _anchors(state, "lava_source", "lava_source")))


def _fresh(ex, cell):
    return mining_block(ex, cell, force=True)


def _solid(ex, cell):
    block = _fresh(ex, cell)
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


def _reach(ex, status, pos):
    return can_reach_block(ex, status, pos, reach=_REACH, reject_waterlogged=True,
                           read_block=lambda cell: _fresh(ex, cell))


def _put(ex, state, pos, item, owned, check):
    if _solid(ex, pos):
        return
    if (mining_name(ex, pos, force=True) not in AIR or not _reach(ex, check(), pos)
            or not any(_solid(ex, p) for p in (*_neighbors(pos), _ground(pos), _above(pos)))):
        raise Replan("未确认铸门模具的干燥空格、贴面或触达")
    yield from place_block(ex, state, item, pos, check_status=lambda _: check(),
                           on_confirmed=lambda cell, _: owned.append(cell))
    check()


def _remove(ex, state, pos, item, check):
    status = check()
    if mining_name(ex, pos, force=True) != item or not _reach(ex, status, pos):
        raise Replan(f"临时模具 {pos} 已变更或从 {_pos(status)} 不可安全触达，不拆除")
    yield rec("dig", ex.dig(list(pos), collect=True, stop_on=_STOP), pos=list(pos), purpose="portal_cast_mold")
    check()
    if mining_name(ex, pos, force=True) not in AIR:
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
    # The head must clear the upper tread while stepping onto/off a one-block rise.
    if start[1] != dest[1] and mining_name(ex, _above(_above(min(start, dest, key=lambda p: p[1]))),
                                            force=True) not in AIR:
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
    if (receipt.get("changed") is False or state.count(used) != before_used - 1
            or state.count(gained) != before_gained + 1
            or (receipt.get("target") is not None and receipt["target"] != list(target or pos))):
        raise Replan("铸门桶操作未确认预期的流体位置或背包变化")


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
    return bare(block.get("name")) == "water" and _water_source(block)


def _source_routes(ex, start, sources, status, reserved):
    """Select dry round trips, never a pathfinding target inside the pool."""
    for source in sources:
        x, _, z = source
        options = [(x + dx, start[1], z + dz) for dx in range(-3, 4) for dz in range(-3, 4)
                   if 2 <= abs(dx) + abs(dz) <= 3]
        options.sort(key=lambda p: abs(p[0] - start[0]) + abs(p[2] - start[2]))
        for stand in options:
            if (abs(stand[0] - start[0]) + abs(stand[2] - start[2]) > _RADIUS
                    or not _standable(ex, stand) or not _reach(ex, {**status, "pos": _center(stand)}, source)):
                continue
            for axes in ((0, 2), (2, 0)):
                route = _work_corridor(start, stand, axes)
                if not reserved.intersection(route) and all(_standable(ex, p) for p in route):
                    break
            else:
                continue
            yield source, route
            break


def _lava_routes(ex, state, start, needed, reserved):
    if state.count("lava_bucket") >= needed:
        return []
    status = state.refresh_status(ex.client, max_age_s=0)
    hits = scan_blocks(ex, state, "lava", radius=_RADIUS, limit=_LIMIT,
                       properties={"level": "0"}, verify=False)["blocks"]
    candidates = dict.fromkeys(chain((tuple(hit["pos"]) for hit in hits),
                                     _anchors(state, "lava_source", "lava_source")))
    sources = [p for p in islice((p for p in candidates if _near(status, p, radius=_RADIUS)), _LIMIT)
               if _lava(_fresh(ex, p))]
    routes = list(_source_routes(ex, start, sources, status, reserved))
    if len(routes) + state.count("lava_bucket") < needed:
        raise _blocked("未确认足够可往返装桶的静止岩浆源", "portal_lava_sources")
    return routes


def _reverse_route(start, route):
    return (*reversed(route[:-1]), start) if route else ()


def _reservoir(ex, state, home, front, frame, rows, work, item, owned, health):
    """A closed ground-level well, accessed from the top of its near wall."""
    unavailable = set(frame.ring) | set(frame.inside)
    unavailable.update(cell for source, route in rows for cell in (source, *route))
    unavailable.update(cell for stairs, route in work for cell in (*stairs, *route))
    for side in ((front[1], -front[0]), (-front[1], front[0])):
        pos = _shift(home, side, 3)
        near_wall = _shift(home, side, 2)
        bank = _shift(home, side)
        walls = _neighbors(pos)
        if (unavailable.intersection((pos, *walls)) or not _standable(ex, bank)
                or mining_name(ex, pos, force=True) not in AIR or not _solid(ex, _ground(pos))
                or any(not _solid(ex, wall) and (
                    mining_name(ex, wall, force=True) not in AIR or not _solid(ex, _ground(wall))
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


def _collect_lava(ex, state, home, rows, health):
    while rows:
        source, route = rows.pop(0)
        if not _lava(_fresh(ex, source)):
            continue
        stand = route[-1] if route else home
        yield from _walk(ex, state, route, "overworld")
        yield from _fill(ex, state, source, "lava_bucket", lambda: _guard(ex, state, stand, health), _lava)
        yield from _walk(ex, state, _reverse_route(home, route), "overworld")
        return
    raise _blocked("可往返的静止岩浆源已耗尽", "portal_lava_sources")


def _mold(ex, state, pos, front, item, owned, check):
    rear = _shift(pos, front, -1)
    front_wall = _shift(pos, front)
    sides = [p for p in _neighbors(pos) if p not in (front_wall, rear)]
    yield from _put(ex, state, _ground(pos), item, owned, check)
    for side in sides:
        if not _solid(ex, side) and not _solid(ex, _ground(side)):
            yield from _put(ex, state, _shift(side, front), item, owned, check)
        yield from _put(ex, state, side, item, owned, check)
    if not _solid(ex, rear) and not _solid(ex, _ground(rear)):
        yield from _put(ex, state, _shift(sides[0], front, -1), item, owned, check)
    yield from _put(ex, state, rear, item, owned, check)
    for wall in (*sides, rear):
        yield from _put(ex, state, _above(wall), item, owned, check)
    return _above(rear)


def _water_face(ex, pos, back, front, stance):
    water = _above(pos)
    eye, center = eye_pos(stance), block_center(back)
    axis = 0 if front[0] else 2
    face = center[axis] + front[axis // 2] * 0.5
    fraction = (face - eye[axis]) / (center[axis] - eye[axis])
    hit_y = eye[1] + fraction * (center[1] - eye[1])
    # §4.4: click the inward face of the upper back wall, not its top.
    if (not back[1] + 0.02 < hit_y < back[1] + 0.98 or not _near(stance, back, radius=_REACH)
            or not ray_clear_to_point(ex, eye, center, read_block=lambda cell: _fresh(ex, cell))
            or not all(_solid(ex, p) for p in _neighbors(water)) or mining_name(ex, water, force=True) not in AIR):
        raise Replan("未确认模具上层四壁及朝内倒水面")


def _cool(ex, state, pos, back, front, lower_check):
    _water_face(ex, pos, back, front, lower_check())
    if not _lava(_fresh(ex, pos)):
        raise Replan("倒水前未确认模具中的静止岩浆")
    yield from _bucket(ex, state, back, "water_bucket", "bucket", lower_check, target=_above(pos))
    for attempt in range(5):
        lower_check()
        if mining_name(ex, pos, force=True) == OBSIDIAN:
            break
        if attempt < 4:
            yield rec("wait_portal_cast", pos=list(pos))
            time.sleep(0.15)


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


def _cast_cell(ex, state, pos, home, front, item, rows, health, reservoir, work):
    stairs, route = work
    stored = not state.count("lava_bucket") and not state.count("bucket")
    if stored:
        yield from _reservoir_bucket(ex, state, reservoir, home, health, store=True)
        card_hit("C-908", "单桶先存水，再往返取岩浆")
    if not state.count("lava_bucket"):
        yield from _collect_lava(ex, state, home, rows, health)
    yield from _walk(ex, state, route, "overworld")
    treads = []
    for prev, step in zip(stairs, stairs[1:]):
        owned = []
        check = lambda: _guard(ex, state, prev, health)
        yield from _put(ex, state, _ground(_ground(step)), item, owned, check)
        yield from _put(ex, state, _ground(step), item, owned, check)
        treads.append(owned)
        yield from _step(ex, state, prev, step, health)

    near, lower = stairs[-1], stairs[-2]
    near_check = lambda: _guard(ex, state, near, health)
    lower_check = lambda: _guard(ex, state, lower, health)
    aim = _center(near)
    aim[0] -= front[0] * 0.34
    aim[2] -= front[1] * 0.34
    yield from _step(ex, state, near, near, health, aim=aim)
    owned = []
    back = yield from _mold(ex, state, pos, front, item, owned, near_check)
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
    yield from _cool(ex, state, pos, back, front, lower_check)
    yield from _step(ex, state, lower, near, health, aim=aim)
    yield from _fill(ex, state, _above(pos), "water_bucket", near_check, _water)
    if mining_name(ex, pos, force=True) != OBSIDIAN:
        raise Replan("未确认目标格的静止岩浆凝成黑曜石")
    card_hit("C-908", "门框格确认凝成黑曜石并收回水桶")
    floor = _ground(pos)
    remove_floor = floor in owned
    for p in reversed(owned):
        if p != floor:
            yield from _remove(ex, state, p, item, near_check)
    for a, b, placed in zip(reversed(stairs[1:]), reversed(stairs[:-1]), reversed(treads)):
        yield from _step(ex, state, a, b, health)
        for p in reversed(placed):
            yield from _remove(ex, state, p, item, lambda: _guard(ex, state, b, health))
        if remove_floor and b == stairs[-3]:
            yield from _remove(ex, state, floor, item, lambda: _guard(ex, state, b, health))
    yield from _walk(ex, state, _reverse_route(home, route), "overworld")


def plan_cast_access(ex, start, front, missing):
    side = (front[1], -front[0])
    for distance in (3, -3):
        approach = _work_route_to(ex, start, (_shift(start, side, distance),), max_steps=4)
        if not approach:
            continue
        work = [_work_steps(ex, pos, approach[-1], front) for pos in missing]
        if all(step is not None for step in work):
            return approach, work
    return None


def cast_frame_cells(ex, state, frame, start, front, item, missing, access):
    health = state.refresh_status(ex.client, max_age_s=0).get("health", 20)
    approach, work = access
    if missing and not state.count("water_bucket"):
        if not (yield from _fetch_water(ex, state, "overworld")):
            raise _blocked("空桶没有可安全舀取的近场水源", "portal_cast_water")
        card_hit("C-908", "从近场水源装好铸门水桶")
    home = approach[-1]
    yield from _walk(ex, state, approach, "overworld")
    rows = _lava_routes(ex, state, home, len(missing), {*frame.ring, *map(_ground, frame.ring)})
    reservoir = None
    owned = []
    if rows and not (state.count("lava_bucket") or state.count("bucket")):
        reservoir = yield from _reservoir(ex, state, home, front, frame, rows, work, item, owned, health)
    for pos, work_step in zip(missing, work):
        yield from _cast_cell(ex, state, pos, home, front, item, rows, health, reservoir, work_step)
    if reservoir is not None:
        bank = reservoir[1]
        yield from _walk(ex, state, (bank,), "overworld")
        for p in reversed(owned):
            yield from _remove(ex, state, p, item, lambda: _guard(ex, state, bank, health))
        yield from _walk(ex, state, (home,), "overworld")
    yield from _walk(ex, state, _reverse_route(start, approach), "overworld")
