"""Prepare a witnessed 4×5 portal face without relying on a lava pool as the footing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .field import is_placement_space, place_block
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, bare, best_pickaxe
from .mining_terrain import mining_blocks
from .nether_cast import _STOP, _fresh, _guard, _put, _reach, _shift, dry_bank_routes, plan_shaped_cast
from .nether_site import (
    OBSIDIAN, SCAFFOLDS, _above, _approach, _cell, _dimension, _flag, _ground, _grounded_status,
    _hazard, _neighbors, _pos, _stable_block, _standable, _standing, _walk,
)
from .shelter_repair import BLAST_BLOCKS
from .sightline import Cell
from .world_memo import memo_for

if TYPE_CHECKING:
    from .nether_portal import Frame

_BIOME_CUT = frozenset({"snow_block", "sandstone", "red_sandstone", "terracotta", "mud",
                        "clay", "netherrack", "blackstone"})
# Do not excavate camp fixtures, masonry, gravity blocks or unrecognized blocks. Surface
# cover (grass, ferns, leaf litter) and cheap coal/copper ore are cleared so a steep shore
# or terraced bank can be leveled into a cast face; plants are cover, never support.
_CUT = frozenset({"stone", "deepslate", "tuff", "andesite", "diorite", "granite", "calcite",
                  "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "moss_block",
                  "short_grass", "tall_grass", "fern", "leaf_litter", "coal_ore", "copper_ore"}) | _BIOME_CUT  # card_hit: 无（只扩充可清除方块白名单）
_cast_failures = WeakKeyDictionary()
# Carried blocks used to level a dry 4×1 footing when no flat portal site exists.
_FOUNDATION_BLOCKS = ("cobblestone", "cobbled_deepslate", "stone", "blackstone",
                      "andesite", "diorite", "granite", "tuff", "dirt")
FOUNDATION_MIN_BLOCKS = 6


@dataclass(frozen=True)
class Worksite:
    frame: Frame
    front: tuple[int, int]
    apron: tuple[Cell, ...]
    route: tuple[Cell, ...]
    first: int
    missing: tuple[Cell, ...]
    cast_access: tuple | None
    mold_peak: int
    fill_item: str | None
    mold_item: str | None
    cut: frozenset[Cell]
    fill: frozenset[Cell]
    rear_apron: tuple[Cell, ...] = ()


@dataclass(frozen=True)
class GroundFoundation:
    """A witnessed 4×1 footing leveled next to the current stance (C-1576)."""

    frame: Frame
    front: tuple[int, int]
    stand: Cell
    first: int
    fill_item: str | None
    fill: tuple[Cell, ...]
    cut: tuple[Cell, ...]


def site_category(kind, frame):
    return f"portal_site:{kind}:{frame.axis}"


def site_cooling(state, kind, frame):
    if kind == "partial":
        if memo_for(state).is_blocked(frame.base, category=site_category(kind, frame),
                                      unreachable_cooldown_s=20, repeated_unreachable_cooldown_s=20):
            card_hit("C-1633", "半成品门位按 20 秒冷却")
            return True
        return False
    return memo_for(state).is_blocked(frame.base, category=site_category(kind, frame),
                                     unreachable_cooldown_s=90, repeated_unreachable_cooldown_s=180)


def cool_site(state, kind, frame, reason):
    memo_for(state).mark_unreachable(frame.base, category=site_category(kind, frame),
                                    reason=str(reason))
    card_hit("C-1249", f"{kind} 门位 {frame.base} 冷却：{reason}")


def portal_failure(reason, err):
    """Keep the wake condition and exception chain when adding a casting diagnosis."""
    message = str(err)
    if not message.startswith(("没找到平地：", "挡流没确认：", "站位不稳：")):
        message = f"{reason}：{message}"
    if isinstance(err, EnvBlocked):
        return EnvBlocked(message, missing_predicate=err.missing_predicate, searched_volume=err.searched_volume,
                          wake_on=err.wake_on, retry_after_s=err.retry_after_s)
    return Replan(message)


def clear_cast_failure(state, frame):
    if (record := _cast_failures.get(state)) is not None and record[0] == state.world_scope():
        record[1].pop(frame, None)


def record_site_failure(ex, state, snap, kind, frame, err, *, casting=False):
    scope, epoch, hurt_at, hp = snap
    st = state.refresh_status(ex.client, max_age_s=0)
    code, detail = failure(err)
    safe_to_count = st.get("ready") is True and not _hazard(st) if casting else _grounded_status(st)
    if (state.world_scope() == scope and ex._preempt_epoch == epoch and state.last_hurt_at <= hurt_at
            and safe_to_count and st.get("health", 20) >= hp and not state.safety_intent
            and not state.get_active_escape() and not detail.get("interrupted_by")
            and code not in ("not_ready", "interrupted", "busy")):
        if casting:
            if (record := _cast_failures.get(state)) is None or record[0] != scope:
                record = scope, {}
                _cast_failures[state] = record
            counts = record[1]
            if (count := counts.get(frame, 0) + 1) < 3:
                counts[frame] = count
                return
            counts.pop(frame, None)
            kind = "cast"
            card_hit("C-1322", f"{frame.base} 的铸门位失败三次，冷却并换下一处：{err}")
        cool_site(state, kind, frame, err)


def local_portal_anchors(state, start):
    memo = memo_for(state)
    camp = memo.get_camp() or {}
    shaft = memo.get_mine_shaft() or {}
    anchors = tuple(tuple(p) for p in (camp.get("pos"), camp.get("mine_entry"), shaft.get("entry")) if p)
    return tuple(p for p in anchors if p[1] == start[1] and sum(abs(a - b) for a, b in zip(p, start)) <= 6)


def worksite_candidates(state, start, *, cast, allow_all_fronts=False):
    from .nether_portal import Frame

    local = local_portal_anchors(state, start)
    seen = set()
    origins = dict.fromkeys((*local, start))
    for dy in (0, -1, 1):
        for ox, oy, oz in origins:
            for depth in (1, 2, 3, 4):
                for front in ((0, -1), (-1, 0), (0, 1), (1, 0)):
                    if cast and not allow_all_fronts and max(front) > 0:
                        continue  # A backed site cannot use the opposite side for the water click.
                    x, y, z = _shift((ox, oy + dy, oz), front, -depth)
                    axis = "x" if front[1] else "z"
                    for u in (1, 2):
                        frame = Frame((x - (u if axis == "x" else 0), y, z - (u if axis == "z" else 0)), axis)
                        key = frame, front
                        if (key not in seen and not site_cooling(state, "self", frame)
                                and not (cast and site_cooling(state, "cast", frame))):
                            seen.add(key)
                            yield frame, front, local


def _dry_full(block):
    return _stable_block(block) and bare(block.get("name")) in SCAFFOLDS | _CUT | {"bedrock", OBSIDIAN}


def _can_cut(block):
    return ((bare(block.get("name")) in _CUT and block.get("diggable") is not False
             and not _flag(block, "waterlogged")) or is_placement_space(block))


def _dig_neighbors(cell):
    return (*_neighbors(cell), _above(cell), _ground(cell))


def plan_worksite(ex, state, start, frame, front, anchors, *, cast, open_rear=False):
    # Keep the approach and its reverse on the front side of the future frame.
    if open_rear and (start[0] - frame.base[0]) * front[0] + (start[2] - frame.base[2]) * front[1] <= 0:
        return None
    face = tuple(frame.at(u, v) for u in range(4) for v in range(5))
    backing = tuple(_shift(p, front, -1) for p in face)
    apron = tuple(_shift(frame.at(u, 0), front) for u in range(4))
    rear_apron = backing[::5]
    floor = (*map(_ground, apron), *map(_ground, face[::5]), *map(_ground, rear_apron))
    strip = (*apron, *rear_apron) if open_rear else apron
    clearance = (*face, *strip, *map(_above, strip), *(_above(_above(p)) for p in strip))
    support = floor if open_rear else (*floor, *backing)
    occupied = set(face) | set(backing)
    blocks = mining_blocks(ex, (*clearance, *support), state=state)
    # Neither the live position nor the recorded home/entry may be excavated or walled in.
    protected = {cell for p in (*anchors, start) for cell in (p, _above(p), _ground(p))}
    if occupied & protected:
        return None
    cut, fill = set(), set()
    for p in clearance:
        block = blocks.get(p, {})
        name = bare(block.get("name"))
        if name in AIR or (name == OBSIDIAN and p in frame.ring) or (p in apron and p == start):
            continue
        if not _can_cut(block):
            return None
        cut.add(p)
    for p in support:
        block = blocks.get(p, {})
        if _dry_full(block):
            continue
        if not is_placement_space(block):
            return None
        fill.add(p)
    if (cut | fill) & protected:
        return None
    # A one-block low spot can be filled from its witnessed solid foundation.
    if any(not _dry_full(_fresh(ex, _ground(p))) for p in floor if p in fill):
        return None
    if cut and not best_pickaxe(state):
        return None
    envelope = {p for cell in cut for p in _dig_neighbors(cell)}
    # A dry, cuttable neighbor need not be a full block that can support the mold.
    blocks.update(mining_blocks(ex, envelope.difference(blocks), state=state))
    for p in envelope:
        block = blocks.get(p, {})
        if not (_dry_full(block) or _can_cut(block)):
            return None
    stock = {p: state.count(p) for p in PLACEABLE_BLOCKS
             if p in SCAFFOLDS and (not cast or not p.endswith("_planks"))}
    backfill = [p for p in stock if stock[p] >= len(fill)] if fill else [None]
    if not backfill:
        return None
    backfill.sort(key=lambda p: p in BLAST_BLOCKS)
    missing = tuple(p for p in frame.ring if bare(blocks[p].get("name")) != OBSIDIAN)
    goals = {}
    for u in (1, 2, 0, 3):
        foot = apron[u]
        floor_cell = _ground(foot)
        if floor_cell in fill or {foot, _above(foot)} & cut:
            # Clearance and the foundation for every fill were verified above.
            # Never walk onto a future tread: reach a dry neighbor first and level it from there.
            for staging in _neighbors(foot):
                goals.setdefault(staging, []).append(u)
        elif _standable(ex, foot):
            goals.setdefault(foot, []).insert(0, u)
    reserved = occupied | cut | fill | set(map(_above, cut))
    if start[1] == frame.base[1]:
        routes = ((goal, route) for goal in goals if goal not in reserved
                  and (goal != start or _standable(ex, start))
                  and (route := _approach(ex, start, goal)) is not None
                  and all(p not in reserved and _above(p) not in reserved for p in route))
    else:
        low, high = sorted((start[1], frame.base[1]))
        routes = dry_bank_routes(ex, start, goals, min_y=low, max_y=high, max_steps=6, reserved=reserved)
    options = [(u, route, p != apron[u]) for p, route in routes for u in goals[p]]
    for first, route, _ in sorted(options, key=lambda option: (len(option[1]) + option[2], option[2])):
        plan = (plan_shaped_cast(ex, state, apron[first], front, missing, frame=frame, cut=cut, fill=fill)
                if cast else (None, 0))
        if plan is None:
            continue
        access, peak = plan
        molds = [p for p in stock if stock[p] >= peak] if cast and missing else [None]
        materials = next(((build, mold) for build in backfill for mold in molds
                          if build is None or stock[build] >= len(fill) + (peak if build == mold else 0)), None)
        if materials is not None:
            return Worksite(frame, front, apron, tuple(route), first, missing, access, peak,
                            *materials, frozenset(cut), frozenset(fill), rear_apron if open_rear else ())
    return None


def _dig(ex, state, cell, check):
    st = check()
    closed = mining_blocks(ex, (cell, *_dig_neighbors(cell)), state=state, force=True)
    if bare(closed.get(cell, {}).get("name")) in AIR:
        return
    if (not _can_cut(closed.get(cell, {})) or not _reach(ex, st, cell, passable=AIR | PASSABLE_COVER)
            or any(not _dry_full(block) and not _can_cut(block) for block in closed.values())
            or len(closed) != 7):
        raise Replan(f"挡流没确认：门位挖掘前未确认 {cell} 的视线或无重力块、流体和未知邻格")
    yield rec("dig", ex.dig(list(cell), collect=False, stop_on=_STOP), pos=list(cell),
              collect=False, purpose="portal_site")
    if (name := bare(closed[cell].get("name"))) in _BIOME_CUT:
        card_hit("C-1350", f"整平门位时清除地形方块 {name}")
    check()
    if bare(_fresh(ex, cell).get("name")) not in AIR:
        raise Replan(f"门位挖掘后未确认 {cell} 净空")


def _adjacent_frame(start, front, column):
    from .nether_portal import Frame

    sx, sy, sz = start
    if front[0]:
        return Frame((sx - front[0], sy, sz - column), "z")
    return Frame((sx - column, sy, sz - front[1]), "x")


def _foundation_order(column, solid):
    """Fill the four footing cells outward from the stance column, one support face each."""
    remaining = [u for u in range(4) if u not in solid]
    order = []
    if column in remaining:
        # The cell directly in front of the stance touches the block the bot stands on.
        order.append(column)
        remaining.remove(column)
    supported = {*solid, *order}
    while remaining:
        u = next((u for u in remaining if u - 1 in supported or u + 1 in supported), None)
        if u is None:
            return None
        order.append(u)
        remaining.remove(u)
        supported.add(u)
    return order


def _foundation_clearance(frame, front):
    face = tuple(frame.at(u, v) for u in range(4) for v in range(5))
    side = (front[1], -front[0])
    # One dry cell on each side of the 4×5 face is cleared so the frame is never walled in.
    sides = tuple(_shift(p, side, offset) for offset in (-1, 1) for p in face)
    ground = tuple(_ground(frame.at(u, 0)) for u in range(4))
    return face, sides, ground


def _foundation_fill_items(state, count, reserve):
    if count == 0:
        return ()
    if sum(state.count(item) for item in _FOUNDATION_BLOCKS) < count + reserve:
        return None
    picked = []
    for item in _FOUNDATION_BLOCKS:
        take = min(state.count(item), count - len(picked))
        picked.extend([item] * take)
        if len(picked) == count:
            break
    return tuple(picked)


def level_ground_foundation(ex, state, start, *, reserve_blocks=1):
    """C-1576: dig and fill a dry 4×1 footing beside the stance when no flat site exists.

    Returns the leveled ``GroundFoundation`` (stance unchanged) or ``None`` when the
    carried blocks, the dry terrain or the dig envelope cannot support one.
    """
    if best_pickaxe(state) is None:
        return None
    if sum(state.count(item) for item in _FOUNDATION_BLOCKS) < FOUNDATION_MIN_BLOCKS:
        return None
    status = state.refresh_status(ex.client, max_age_s=0)
    if (_dimension(status) != "overworld" or _cell(_pos(status)) != start
            or not _standing(ex, status)):
        return None
    health = status.get("health", 20)
    for front in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        for column in (1, 2):
            frame = _adjacent_frame(start, front, column)
            foot = frame.at(column, 0)
            if _shift(foot, front) != start:
                continue
            face, sides, ground = _foundation_clearance(frame, front)
            blocks = mining_blocks(ex, (*face, *sides, *ground), state=state)
            if any(cell not in blocks for cell in (*face, *sides, *ground)):
                continue
            cut = []
            for cell in (*face, *sides):
                block = blocks[cell]
                name = bare(block.get("name"))
                if name in AIR or (name == OBSIDIAN and cell in frame.ring):
                    continue
                if not _can_cut(block):
                    cut = None
                    break
                cut.append(cell)
            if cut is None:
                continue
            solid, fill = set(), []
            for u, cell in enumerate(ground):
                block = blocks[cell]
                if _stable_block(block):
                    solid.add(u)
                elif is_placement_space(block):
                    fill.append(u)
                else:
                    fill = None
                    break
            if fill is None:
                continue
            order = _foundation_order(column, solid)
            fill_items = (_foundation_fill_items(state, len(order), reserve_blocks)
                          if order is not None else None)
            if order is None or set(order) != set(fill) or fill_items is None:
                continue
            envelope = {p for cell in cut for p in _dig_neighbors(cell)} - set(blocks)
            if envelope:
                blocks.update(mining_blocks(ex, tuple(envelope), state=state))
                if any(not (_dry_full(blocks.get(p, {})) or _can_cut(blocks.get(p, {})))
                       for p in envelope):
                    continue
            reserved = frozenset((*frame.ring, *frame.inside))
            check = lambda: _guard(ex, state, start, health, reserved=reserved)
            # Dig the protruding face top-down, then fill the footing from the stance outward.
            for cell in sorted(cut, key=lambda p: (-p[1], p[0], p[2])):
                yield from _dig(ex, state, cell, check)
            for u, item in zip(order, fill_items):
                yield from place_block(ex, state, item, ground[u])
            after = mining_blocks(ex, (*face, *sides, *ground), state=state, force=True)
            if any(bare(after.get(cell, {}).get("name")) not in
                   (AIR | {OBSIDIAN} if cell in frame.ring else AIR) for cell in (*face, *sides)):
                raise Replan("垫地基建门后未确认四门面及两侧净空")
            if any(not _stable_block(after.get(cell, {})) for cell in ground):
                raise Replan("垫地基建门后未确认 4×1 地基干燥承重")
            if cut or order:
                card_hit("C-1576", f"没有现成平地，垫地基建门（挖 {len(cut)} 格、垫 {len(order)} 格）")
            return GroundFoundation(frame, front, start, column, fill_items[0] if fill_items else None,
                                    tuple(ground[u] for u in order), tuple(cut))
    return None


def prepare_worksite(ex, state, site):
    frame, front = site.frame, site.front
    health = state.st.get("health", 20)
    origin = _cell(_pos(state.st))
    # C-1563: a drifted stance may never become a frame or portal-interior cell.
    reserved = frozenset((*frame.ring, *frame.inside))
    if frame.base[1] != origin[1]:
        card_hit("C-1350", "沿已核验干燥台阶到高低一格的门位")
    yield from _walk(ex, state, site.route, "overworld", allow_steps=True)
    stand = site.route[-1] if site.route else origin
    if stand != site.apron[site.first]:
        card_hit("C-1377", "在已核验的相邻踏格施工，先补挖再进入首个门前站位")

    def fill_floor(cell, check):
        if not _dry_full(_fresh(ex, _ground(cell))):
            raise Replan("补平门位之前未确认缺口下方的干燥实底")
        yield from _put(ex, state, cell, site.fill_item, [], check, clear_cover=True, reserved=reserved)

    for columns in (range(site.first, 4), range(site.first - 1, -1, -1)):
        for u in columns:
            dest = site.apron[u]
            check = lambda: _guard(ex, state, stand, health, reserved=reserved)
            # Normalize the adjacent standing strip from its still-dry neighbor.
            for p in (_above(dest), dest, _above(_above(dest))):
                if p in site.cut:
                    yield from _dig(ex, state, p, check)
            if (p := _ground(dest)) in site.fill:
                yield from fill_floor(p, check)
            if dest != stand:
                route = _approach(ex, stand, dest)
                if route is None:
                    raise Replan("门前整平后仍未确认连续干燥站位")
                yield from _walk(ex, state, route, "overworld", allow_steps=True)
                stand = dest
            for v in (1, 0, 2, 3, 4):
                if (p := frame.at(u, v)) in site.cut:
                    yield from _dig(ex, state, p, check)
            base = frame.at(u, 0)
            rear = _shift(base, front, -1)
            if site.rear_apron:
                # Work from the dry front after removing the intervening face.
                for p in (_above(_above(rear)), _above(rear), rear):
                    if p in site.cut:
                        yield from _dig(ex, state, p, check)
            for p in (_ground(base), _ground(rear)):
                if p in site.fill:
                    yield from fill_floor(p, check)
            if not site.rear_apron:
                for v in range(5):
                    if (p := _shift(frame.at(u, v), front, -1)) in site.fill:
                        yield from _put(ex, state, p, site.fill_item, [], check, clear_cover=True,
                                        reserved=reserved)
            if stand != dest or not _standable(ex, dest):
                raise Replan("门位施工后未确认干燥站位")
        # The return to the center runs entirely across the already prepared strip.
        center = site.apron[site.first]
        route = _approach(ex, stand, center)
        if route is None:
            raise Replan("门位施工后的整平退路已变化")
        yield from _walk(ex, state, route, "overworld", allow_steps=True)
        stand = center
    if any(not _standable(ex, p, fresh=True) or bare(_fresh(ex, _above(_above(p))).get("name")) not in AIR
           for p in site.apron):
        raise Replan("门位施工后未确认四格门前承重和三格净空")
    face = tuple(frame.at(u, v) for u in range(4) for v in range(5))
    rear_cells = site.rear_apron
    if rear_cells:
        rear_clearance = (*rear_cells, *map(_above, rear_cells), *(_above(_above(p)) for p in rear_cells))
        backing = ()
    else:
        rear_cells = tuple(_shift(p, front, -1) for p in face[::5])
        rear_clearance = ()
        backing = tuple(_shift(p, front, -1) for p in face)
    foundations = (*map(_ground, face[::5]), *map(_ground, rear_cells))
    if site.rear_apron:
        foundations += tuple(map(_ground, site.apron))
    blocks = mining_blocks(ex, (*face, *backing, *foundations, *rear_clearance), state=state, force=True)
    existing = set(frame.ring).difference(site.missing)
    if (any(bare(blocks.get(p, {}).get("name")) not in ({OBSIDIAN} if p in existing else AIR)
            for p in face)
            or any(not _dry_full(blocks.get(p, {})) for p in (*backing, *foundations))):
        raise Replan("门位施工后未确认门面净空和干燥实底（有背墙门位另需核实背墙）")
    if site.rear_apron:
        if any(bare(blocks.get(p, {}).get("name")) not in AIR for p in rear_clearance):
            raise Replan("站位不稳：浇铸前未确认门后三格干燥净空")
        if not all(_standable(ex, p, fresh=True) for p in dict.fromkeys((*site.route, origin))):
            raise Replan("站位不稳：浇铸前未确认门前干燥退路")
        _guard(ex, state, stand, health, reserved=reserved)
        card_hit("C-1322", "确认无永久背墙的干燥门位、前后站位及退路")
    elif site.cut or site.fill:
        card_hit("C-1249", "挖平或补平门前站位并完成有背墙的 4×5 门位")
    return stand
