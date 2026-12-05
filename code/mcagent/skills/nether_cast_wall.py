"""Cast into a backed stone face; the front lip confines liquid below the tread."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import Replan
from .base import rec
from .field import equip_item
from .items import AIR, bare, best_pickaxe
from .mining_terrain import mining_blocks, mining_name
from .nether_cast import (
    _STOP, _bucket, _collect_lava, _cool_at, _fresh, _guard, _lava, _put, _reach,
    _remove, _reservoir_bucket, _reverse_route, _shift, _solid, _step, _top_visible, _wait_dry,
)
from .nether_mining import _work_corridor
from .nether_site import OBSIDIAN, _above, _approach, _center, _flag, _ground, _neighbors, _standable, _walk

_STONE = frozenset({"stone", "deepslate", "tuff", "andesite", "diorite", "granite", "calcite"})


def _stone(block):
    return bare(block.get("name")) in _STONE and not _flag(block, "waterlogged")


def wall_backing(ex, frame, front, direct):
    face = tuple(frame.at(u, v) for u in range(4) for v in range(5))
    backing = tuple(_shift(p, front, -1) for p in face)
    ring = set(frame.ring)
    blocks = mining_blocks(ex, (*face, *backing), force=True)
    if not all(_stone(blocks.get(p, {})) for p in backing):
        return False
    open_sills = {_above(p) for p in direct}
    for p in face:
        block = blocks.get(p, {})
        name = bare(block.get("name"))
        if p in direct:
            if name != "lava" or not _lava(block):
                return False
        elif not (_stone(block) or (name == OBSIDIAN and p in ring) or (name in AIR and p in open_sills)):
            return False
    return True


def _pocket(pos, front):
    lip = _shift(pos, front)
    return lip, tuple(p for p in _neighbors(lip) if p != pos)


def _work(ex, home, front, missing, item, state, direct):
    result = []
    budget = state.count(item) if item else 0
    for pos in missing:
        rise = pos[1] + 1 - home[1]
        if not 0 <= rise <= 5:
            return None
        stairs = tuple(_shift(pos, front, rise + 2 - i, i - rise + 1) for i in range(rise + 1))
        lip, walls = _pocket(pos, front)
        supports = {*walls, _ground(lip), *(p for p in _neighbors(pos) if p != lip)}
        supports.update(p for step in stairs[1:] for p in (_ground(step), _ground(_ground(step))))
        cells = (*supports, lip, _ground(pos), *stairs, *map(_above, stairs))
        blocks = mining_blocks(ex, cells, force=True)
        name = lambda p: bare(blocks.get(p, {}).get("name"))
        if (name(lip) not in AIR or home == lip or home in supports
                or (not _solid(ex, _ground(pos)) and _ground(pos) not in (*missing, *direct))
                or any(name(p) not in AIR for p in (*stairs, *map(_above, stairs)))
                or any(name(p) not in AIR and p not in direct and not _solid(ex, p) for p in supports)
                or sum(name(p) in AIR for p in supports) > budget):
            return None
        for axes in ((0, 2), (2, 0)):
            route = _work_corridor(home, stairs[0], axes)
            if len(route) <= 12 and all(_standable(ex, p) and p not in supports for p in route):
                result.append((stairs, route))
                break
        else:
            return None
    return result


def plan_wall_access(ex, state, start, stand, front, missing, item, direct):
    side = (front[1], -front[0])
    for lateral in (3, -3, 2, -2, 4, -4):
        for depth in (1, 2, 0):
            home = _shift(_shift(stand, side, lateral), front, depth)
            staging = _approach(ex, start, home)
            if not staging:
                continue
            work = _work(ex, home, front, missing, item, state, direct)
            if work is not None:
                return staging, work, front
    return None


def _carve(ex, state, pos, front, check, *, inside=False):
    def safe():
        status = check()
        return (_stone(_fresh(ex, pos)) and _stone(_fresh(ex, _shift(pos, front, -1)))
                and _reach(ex, status, pos)
                and all(_solid(ex, p) or mining_name(ex, p, force=True) in AIR
                        for p in (*_neighbors(pos), _ground(pos), _above(pos))))

    if not (pick := best_pickaxe(state)) or not safe():
        raise Replan("挖铸门石模前未确认可安全触达的干燥石壁和镐")
    yield from equip_item(ex, state, pick)
    if not safe():
        raise Replan("铸门石壁已变更或紧邻未知方块/流体")
    yield rec("dig", ex.dig(list(pos), collect=False, stop_on=_STOP), pos=list(pos),
              purpose="portal_clear_inside" if inside else "portal_carve_wall")
    check()
    if mining_name(ex, pos, force=True) not in AIR:
        raise Replan("未确认石壁凿空")


def _up(ex, state, stairs, item, health):
    treads = []
    for prev, dest in zip(stairs, stairs[1:]):
        owned = []
        check = lambda: _guard(ex, state, prev, health)
        for p in (_ground(_ground(dest)), _ground(dest)):
            yield from _put(ex, state, p, item, owned, check)
        treads.append(owned)
        yield from _step(ex, state, prev, dest, health)
    return treads


def _down(ex, state, home, stairs, route, health, *, treads=None, item=None):
    for i in range(len(stairs) - 1, 0, -1):
        a, b = stairs[i], stairs[i - 1]
        yield from _step(ex, state, a, b, health)
        if treads is not None:
            for p in reversed(treads[i - 1]):
                yield from _remove(ex, state, p, item, lambda: _guard(ex, state, b, health))
    yield from _walk(ex, state, _reverse_route(home, route), "overworld")


def cast_wall_cell(ex, state, pos, home, front, item, rows, health, reservoir, work, *, on_cast=None):
    stairs, route = work
    stored = not state.count("lava_bucket") and not state.count("bucket")
    if stored:
        yield from _reservoir_bucket(ex, state, reservoir, home, health, store=True)
        card_hit("C-908", "单桶先存水，再往返取岩浆")
    if not state.count("lava_bucket"):
        yield from _collect_lava(ex, state, home, rows, health)
    yield from _walk(ex, state, route, "overworld")
    treads = yield from _up(ex, state, stairs, item, health)
    stand = stairs[-1]
    check = lambda: _guard(ex, state, stand, health)
    lip, walls = _pocket(pos, front)
    flanks = tuple(p for p in _neighbors(pos) if p != lip)
    owned = []
    for p in (*flanks, _ground(lip), *walls):
        yield from _put(ex, state, p, item, owned, check)
    boundaries = (_ground(pos), _ground(lip), *flanks, *walls)
    if (not all(_solid(ex, p) for p in boundaries) or mining_name(ex, lip, force=True) not in AIR
            or stand[1] <= pos[1] or stand[::2] in (pos[::2], lip[::2])):
        raise Replan("铸门石模和池唇未形成封闭的低位双格槽")
    aim = _center(stand)
    aim[0] += 0.22 * front[0]
    aim[2] += 0.22 * front[1]
    yield from _step(ex, state, stand, stand, health, aim=aim)
    yield from _carve(ex, state, pos, front, check)
    card_hit("C-984", "地下石壁凿模铸门")
    status = check()
    if (not all(_solid(ex, p) for p in boundaries)
            or not _top_visible(ex, status, pos) or not _top_visible(ex, status, lip)):
        raise Replan("石模边界已变更，或池唇没有可见的承载顶面")
    yield from _bucket(ex, state, pos, "lava_bucket", "bucket", check, target=pos)
    if stored:
        yield from _down(ex, state, home, stairs, route, health)
        yield from _reservoir_bucket(ex, state, reservoir, home, health, store=False)
        yield from _walk(ex, state, route, "overworld")
        for a, b in zip(stairs, stairs[1:]):
            yield from _step(ex, state, a, b, health)
    # In this backed pocket the click is the lip, not the top of the wall:
    # §4.4 chooses the lip's full floor through an empty collision box (air/flowing lava).
    lip_name = mining_name(ex, lip, force=True)
    if (lip_name not in AIR | {"lava"} or _lava(_fresh(ex, lip))
            or not all(_solid(ex, p) for p in boundaries)
            or not _top_visible(ex, check(), lip, passable=AIR | {"lava"})):
        raise Replan("未确认岩浆源和可从干地投水的受限池唇")
    yield from _cool_at(ex, state, pos, lip, lip, check, on_cast=on_cast)
    yield from _wait_dry(ex, (lip,), check)
    for p in reversed(owned):
        yield from _remove(ex, state, p, item, check)
    yield from _down(ex, state, home, stairs, route, health, treads=treads, item=item)


def clear_wall_inside(ex, state, frame, stand, front, health):
    check = lambda: _guard(ex, state, stand, health)
    for pos in frame.inside:
        if mining_name(ex, pos, force=True) not in AIR:
            yield from _carve(ex, state, pos, front, check, inside=True)
