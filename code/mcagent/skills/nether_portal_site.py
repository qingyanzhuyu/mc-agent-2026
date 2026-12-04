"""Prepare a witnessed 4×5 portal face without relying on a lava pool as the footing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..runtime import Replan
from .base import failure, rec
from .field import is_placement_space
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, bare, best_pickaxe
from .mining_terrain import mining_blocks
from .nether_cast import _STOP, _fresh, _guard, _put, _reach, _shift, plan_shaped_cast
from .nether_site import (
    OBSIDIAN, SCAFFOLDS, _above, _approach, _flag, _ground, _grounded_status, _neighbors,
    _stable_block, _standable, _walk,
)
from .shelter_repair import BLAST_BLOCKS
from .sightline import Cell
from .world_memo import memo_for

if TYPE_CHECKING:
    from .nether_portal import Frame

# Do not excavate camp fixtures, masonry, ores, gravity blocks or unrecognized blocks.
_CUT = frozenset({"stone", "deepslate", "tuff", "andesite", "diorite", "granite", "calcite",
                  "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "moss_block"})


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


def site_category(kind, frame):
    return f"portal_site:{kind}:{frame.axis}"


def site_cooling(state, kind, frame):
    return memo_for(state).is_blocked(frame.base, category=site_category(kind, frame),
                                     unreachable_cooldown_s=90, repeated_unreachable_cooldown_s=180)


def cool_site(state, kind, frame, reason):
    memo_for(state).mark_unreachable(frame.base, category=site_category(kind, frame),
                                    reason=str(reason))
    card_hit("C-1249", f"{kind} 门位 {frame.base} 冷却：{reason}")


def record_site_failure(ex, state, snap, kind, frame, err):
    scope, epoch, hurt_at, hp = snap
    st = state.refresh_status(ex.client, max_age_s=0)
    code, detail = failure(err)
    if (state.world_scope() == scope and ex._preempt_epoch == epoch and state.last_hurt_at <= hurt_at
            and _grounded_status(st) and st.get("health", 20) >= hp and not state.safety_intent
            and not detail.get("interrupted_by") and code not in ("not_ready", "interrupted", "busy")):
        cool_site(state, kind, frame, err)


def worksite_candidates(state, start, *, cast):
    from .nether_portal import Frame

    memo = memo_for(state)
    camp = memo.get_camp() or {}
    shaft = memo.get_mine_shaft() or {}
    anchors = tuple(tuple(p) for p in (camp.get("pos"), camp.get("mine_entry"), shaft.get("entry")) if p)
    local = tuple(p for p in anchors if p[1] == start[1] and sum(abs(a - b) for a, b in zip(p, start)) <= 6)
    seen = set()
    for origin in dict.fromkeys((*local, start)):
        for depth in (1, 2, 3, 4):
            for front in ((0, -1), (-1, 0), (0, 1), (1, 0)):
                if cast and max(front) > 0:
                    continue  # §4.4: use the side from which the water click never auto-walks.
                x, y, z = _shift(origin, front, -depth)
                axis = "x" if front[1] else "z"
                for u in (1, 2):
                    frame = Frame((x - (u if axis == "x" else 0), y, z - (u if axis == "z" else 0)), axis)
                    key = frame, front
                    if key not in seen and not site_cooling(state, "self", frame):
                        seen.add(key)
                        yield frame, front, local


def _dry_full(block):
    return _stable_block(block) and bare(block.get("name")) in SCAFFOLDS | _CUT | {"bedrock", OBSIDIAN}


def _can_cut(block):
    return ((bare(block.get("name")) in _CUT and block.get("diggable") is not False
             and not _flag(block, "waterlogged")) or is_placement_space(block))


def _dig_neighbors(cell):
    return (*_neighbors(cell), _above(cell), _ground(cell))


def plan_worksite(ex, state, start, frame, front, anchors, *, cast):
    face = tuple(frame.at(u, v) for u in range(4) for v in range(5))
    backing = tuple(_shift(p, front, -1) for p in face)
    apron = tuple(_shift(frame.at(u, 0), front) for u in range(4))
    floor = (*map(_ground, apron), *map(_ground, face[::5]), *map(_ground, backing[::5]))
    clearance = (*face, *apron, *map(_above, apron), *(_above(_above(p)) for p in apron))
    occupied = set(face) | set(backing)
    blocks = mining_blocks(ex, (*clearance, *floor, *backing), state=state)
    # Neither the live position nor the recorded home/entry may be excavated or walled in.
    if occupied.intersection((*anchors, start)):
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
    for p in (*floor, *backing):
        block = blocks.get(p, {})
        if _dry_full(block):
            continue
        if not is_placement_space(block):
            return None
        fill.add(p)
    # A one-block low spot can be filled from its witnessed solid foundation.
    if any(not _dry_full(_fresh(ex, _ground(p))) for p in floor if p in fill):
        return None
    if cut and not best_pickaxe(state):
        return None
    envelope = {p for cell in cut for p in _dig_neighbors(cell)}
    blocks.update(mining_blocks(ex, envelope.difference(blocks), state=state))
    for p in envelope:
        block = blocks.get(p, {})
        if not (_dry_full(block) or is_placement_space(block)):
            return None
    stock = {p: state.count(p) for p in PLACEABLE_BLOCKS
             if p in SCAFFOLDS and (not cast or not p.endswith("_planks"))}
    backfill = [p for p in stock if stock[p] >= len(fill)] if fill else [None]
    if not backfill:
        return None
    backfill.sort(key=lambda p: p in BLAST_BLOCKS)
    missing = tuple(p for p in frame.ring if bare(blocks[p].get("name")) != OBSIDIAN)
    options = [(u, _approach(ex, start, apron[u])) for u in (1, 2, 0, 3)
               if _standable(ex, apron[u]) and not cut.intersection((apron[u], _above(apron[u])))]
    options = [(u, route) for u, route in options if route is not None and occupied.isdisjoint(route)]
    for first, route in sorted(options, key=lambda pair: len(pair[1])):
        plan = plan_shaped_cast(ex, state, apron[first], front, missing, cut=cut, fill=fill) if cast else (None, 0)
        if plan is None:
            continue
        access, peak = plan
        molds = [p for p in stock if stock[p] >= peak] if cast and missing else [None]
        materials = next(((build, mold) for build in backfill for mold in molds
                          if build is None or stock[build] >= len(fill) + (peak if build == mold else 0)), None)
        if materials is not None:
            return Worksite(frame, front, apron, tuple(route), first, missing, access, peak,
                            *materials, frozenset(cut), frozenset(fill))
    return None


def _dig(ex, state, cell, check):
    st = check()
    closed = mining_blocks(ex, (cell, *_dig_neighbors(cell)), state=state, force=True)
    if bare(closed.get(cell, {}).get("name")) in AIR:
        return
    if (not _can_cut(closed.get(cell, {})) or not _reach(ex, st, cell, passable=AIR | PASSABLE_COVER)
            or any(not _dry_full(block) and not is_placement_space(block) for block in closed.values())
            or len(closed) != 7):
        raise Replan(f"门位挖掘前未确认 {cell} 的视线或无重力块、流体和未知邻格")
    yield rec("dig", ex.dig(list(cell), collect=False, stop_on=_STOP), pos=list(cell), purpose="portal_site")
    check()
    if bare(_fresh(ex, cell).get("name")) not in AIR:
        raise Replan(f"门位挖掘后未确认 {cell} 净空")


def prepare_worksite(ex, state, site):
    frame, front = site.frame, site.front
    health = state.st.get("health", 20)
    yield from _walk(ex, state, site.route, "overworld", allow_steps=True)
    stand = site.apron[site.first]

    def fill_floor(cell, check):
        if not _dry_full(_fresh(ex, _ground(cell))):
            raise Replan("补平门位之前未确认缺口下方的干燥实底")
        yield from _put(ex, state, cell, site.fill_item, [], check, clear_cover=True)

    for columns in (range(site.first, 4), range(site.first - 1, -1, -1)):
        for u in columns:
            dest = site.apron[u]
            check = lambda: _guard(ex, state, stand, health)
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
            for p in (_ground(base), _ground(_shift(base, front, -1))):
                if p in site.fill:
                    yield from fill_floor(p, check)
            for v in range(5):
                if (p := _shift(frame.at(u, v), front, -1)) in site.fill:
                    yield from _put(ex, state, p, site.fill_item, [], check, clear_cover=True)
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
    backing = tuple(_shift(p, front, -1) for p in face)
    foundations = (*map(_ground, face[::5]), *map(_ground, backing[::5]))
    blocks = mining_blocks(ex, (*face, *backing, *foundations), state=state, force=True)
    existing = set(frame.ring).difference(site.missing)
    if (any(bare(blocks.get(p, {}).get("name")) not in ({OBSIDIAN} if p in existing else AIR)
            for p in face)
            or any(not _dry_full(blocks.get(p, {})) for p in (*backing, *foundations))):
        raise Replan("门位施工后未确认门面净空、背墙和干燥实底")
    if site.cut or site.fill:
        card_hit("C-1249", "挖平或补平门前站位并完成有背墙的 4×5 门位")
    return stand
