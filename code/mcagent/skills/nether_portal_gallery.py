"""Carve a dry, backed portal face and its work room inside a mine tunnel.

C-1527: a bot that already owns ten obsidian usually stands in a one-wide shaft where
the generic 4×5 worksite search finds no walking apron.  Instead of giving up (or
climbing to the surface first), this module reads a 4×5×2 block slab around a wall,
rejects lava, water, gravity and cave openings, then cuts the face and its five-high
work room and places the ten-cell ring in place.
"""
from __future__ import annotations

from dataclasses import dataclass
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import Replan
from .base import failure, rec
from .field import is_placement_space, place_block
from .items import AIR, best_pickaxe, bare
from .mining_terrain import mining_blocks
from .nether_cast import _STOP, _fresh, _guard, _reach
from .nether_portal import Frame
from .nether_portal_site import _CUT, _dig_neighbors
from .nether_site import (
    FLUID, GRAVITY, OBSIDIAN, SCAFFOLDS, _above, _approach, _cell, _dimension, _ground, _name, _pos,
    _stable_block, _standable, _standing, _walk,
)

_GALLERY_WALLS = 2
_FRONTS = ((0, 1), (0, -1), (1, 0), (-1, 0))
# Wall keys already rejected for this world scope; two distinct walls send the bot
# back to the surface per C-1502.
_wall_failures = WeakKeyDictionary()


@dataclass(frozen=True)
class GallerySite:
    frame: Frame
    front: tuple[int, int]
    column: int
    stand: tuple[int, int, int]


def gallery_failures(state) -> dict:
    """Rejected wall planes for the current world scope, keyed by wall cell and face axis."""
    record = _wall_failures.get(state)
    if record is None or record[0] != state.world_scope():
        return {}
    return dict(record[1])


def _near_current(state, wall) -> bool:
    pos = state.st.get("pos") if isinstance(getattr(state, "st", None), dict) else None
    if not (isinstance(pos, (list, tuple)) and len(pos) == 3):
        return True
    return max(abs(wall[i] - pos[i]) for i in range(3)) <= 16


def gallery_exhausted(state) -> bool:
    """Two rejected walls *near the current stance*; a new tunnel area may try again."""
    return sum(_near_current(state, key[0]) for key in gallery_failures(state)) >= _GALLERY_WALLS


def _record_wall_failure(state, key, reason) -> None:
    scope = state.world_scope()
    record = _wall_failures.get(state)
    if record is None or record[0] != scope:
        record = (scope, {})
        _wall_failures[state] = record
    record[1][key] = str(reason)
    card_hit("C-1527", f"地下门厅墙面 {key[0]}/{key[1]} 不合格：{reason}")


def _waterlogged(block) -> bool:
    return str((block.get("properties") or {}).get("waterlogged", "")).lower() == "true"


def _carveable(block) -> bool:
    # Natural rock, cover, a player-sealed tunnel face and every ore (a mine wall
    # commonly holds iron, gold or redstone).  The face additionally requires
    # `_stable_block`, so plants never become a frame face; fluids, gravity and
    # undiggable cells are never carved.
    name = bare(block.get("name"))
    return (name not in GRAVITY and block.get("diggable") is not False
            and not _waterlogged(block)
            and (name in _CUT or name in SCAFFOLDS or name.endswith("_ore")))


def _solid_dry(block) -> bool:
    # Backing, border and floor accept ores and player-placed solids, but never air,
    # fluids, gravity or a waterlogged cell.
    return bare(block.get("name")) not in AIR and bare(block.get("name")) not in FLUID and _stable_block(block)


def _frame_at(start, front, column) -> Frame:
    sx, sy, sz = start
    if front[0]:
        return Frame((sx - front[0], sy, sz - column), "z")
    return Frame((sx - column, sy, sz - front[1]), "x")


def _at(frame, front, u, v, depth):
    x, y, z = frame.at(u, v)
    return x + front[0] * depth, y, z + front[1] * depth


def _cells(frame, front):
    room = tuple(_at(frame, front, u, v, 1) for u in range(4) for v in range(5))
    face = tuple(_at(frame, front, u, v, 0) for u in range(4) for v in range(5))
    backing = tuple(_at(frame, front, u, v, -1) for u in range(4) for v in range(5))
    border = tuple(_at(frame, front, u, v, depth)
                   for depth in (0, -1)
                   for u in range(-1, 5) for v in range(-1, 6)
                   if not (0 <= u < 4 and 0 <= v < 5))
    floor = tuple(_ground(_at(frame, front, u, 0, depth))
                  for depth in (0, 1, -1) for u in range(4))
    return tuple(dict.fromkeys((*room, *face, *backing, *border, *floor))), room, face, backing, border, floor


def _screen(ex, state, start, front, column):
    """Return (site, "") or (None, reason) after one 4×5×2 + surrounding-ring read."""
    frame = _frame_at(start, front, column)
    if frame.at(column, 0) != (start[0] - front[0], start[1], start[2] - front[1]):
        return None, "门厅墙面与站位不共面"
    if not _standable(ex, start, fresh=True):
        return None, "当前站位不是两格净空的干燥承重"
    cells, room, face, backing, border, floor = _cells(frame, front)
    blocks = mining_blocks(ex, cells, state=state, force=True)
    missing = [cell for cell in cells if cell not in blocks]
    if missing:
        return None, f"门厅候选有 {len(missing)} 格未加载"
    for u in range(4):
        for v in range(5):
            room_cell = _at(frame, front, u, v, 1)
            room_block = blocks[room_cell]
            name = bare(room_block.get("name"))
            if name in FLUID:
                return None, f"门厅前方 {room_cell} 是{name}"
            if name not in AIR and not _carveable(room_block):
                return None, f"门厅前方 {room_cell} 的{name}不可挖"
            face_block = blocks[_at(frame, front, u, v, 0)]
            if not (_carveable(face_block) and _stable_block(face_block)):
                return None, f"门框面 {_at(frame, front, u, v, 0)} 的{bare(face_block.get('name')) or '空'}不可挖"
            if not _solid_dry(blocks[_at(frame, front, u, v, -1)]):
                return None, f"门框后一格 {_at(frame, front, u, v, -1)} 不是干燥实心"
    for cell in border:
        if not _solid_dry(blocks[cell]):
            return None, f"门框外圈 {cell} 不是干燥实心"
    for cell in floor:
        if not _solid_dry(blocks[cell]):
            return None, f"门厅地面 {cell} 不是干燥实心"
    return GallerySite(frame, front, column, start), ""


def _dig_cell(ex, state, cell, stand, health):
    if bare(_name(ex, cell)) in AIR:
        return
    check = lambda: _guard(ex, state, stand, health)
    st = check()
    closed = mining_blocks(ex, (cell, *_dig_neighbors(cell)), state=state, force=True)
    block = closed.get(cell, {})
    if bare(block.get("name")) in AIR:
        return
    if (len(closed) != 7 or not _carveable(block) or not _reach(ex, st, cell)
            or any(not _solid_dry(other) and not _carveable(other) and not is_placement_space(other)
                   for other in closed.values())):
        raise Replan(f"地下门厅挖掘前未确认 {cell} 的视线或周围干燥实心/可挖格")
    yield rec("dig", ex.dig(list(cell), collect=False, stop_on=_STOP), pos=list(cell), collect=False,
              purpose="portal_gallery")
    check()
    if bare(_fresh(ex, cell).get("name")) not in AIR:
        raise Replan(f"地下门厅挖掘后未确认 {cell} 净空")


def _place_ring(ex, state, cell, stand, health):
    if bare(_name(ex, cell)) == OBSIDIAN:
        return
    check = lambda: _guard(ex, state, stand, health)
    state.refresh_inventory(ex.client)
    before = state.count(OBSIDIAN)
    if before < 1:
        raise Replan("地下门厅放门框时背包没有黑曜石")
    yield from place_block(ex, state, OBSIDIAN, cell, check_status=lambda _: check())
    state.refresh_inventory(ex.client)
    if state.count(OBSIDIAN) != before - 1:
        raise Replan("地下门厅放置门框后背包未确认少一块黑曜石")


def _column_of(frame, front, stand):
    for u in range(4):
        if _at(frame, front, u, 0, 1) == stand:
            return u
    raise Replan("地下门厅站位不在已规划的门前通廊")


def _walk_to(ex, state, frame, front, current, dest, health):
    """Clear the feet/head of each next room cell and step one block at a time."""
    stand = _at(frame, front, current, 0, 1)
    while current != dest:
        current += 1 if dest > current else -1
        cell = _at(frame, front, current, 0, 1)
        yield from _dig_cell(ex, state, cell, stand, health)
        yield from _dig_cell(ex, state, _above(cell), stand, health)
        yield from _walk(ex, state, (cell,), "overworld")
        stand = cell
    return stand


def _build_site(ex, state, site):
    frame, front, column = site.frame, site.front, site.column
    health = state.st.get("health", 20)
    order = [column, *(u for u in range(column + 1, 4)), *(u for u in range(column - 1, -1, -1))]
    stand = site.stand
    dug = 0
    for u in order:
        if _column_of(frame, front, stand) != u:
            stand = yield from _walk_to(ex, state, frame, front, _column_of(frame, front, stand), u, health)
        for v in range(5):
            cell = _at(frame, front, u, v, 1)
            if bare(_name(ex, cell)) not in AIR:
                dug += 1
            yield from _dig_cell(ex, state, cell, stand, health)
        for v in range(5):
            cell = _at(frame, front, u, v, 0)
            dug += 1
            yield from _dig_cell(ex, state, cell, stand, health)
        for v in ((1, 2, 3) if u in (0, 3) else (0, 4)):
            yield from _place_ring(ex, state, _at(frame, front, u, v, 0), stand, health)
    if stand != site.stand:
        route = _approach(ex, stand, site.stand)
        if route is None:
            raise Replan("地下门厅建好后未确认回门前站位的干燥退路")
        yield from _walk(ex, state, route, "overworld")
    blocks = mining_blocks(ex, (*frame.ring, *frame.inside), state=state, force=True)
    if (any(bare(blocks.get(pos, {}).get("name")) != OBSIDIAN for pos in frame.ring)
            or any(bare(blocks.get(pos, {}).get("name")) not in AIR for pos in frame.inside)):
        raise Replan("地下门厅未确认十格黑曜石门框和门内净空")
    card_hit("C-1527", f"地下门厅挖 {dug} 格并放好十块黑曜石门框，交回点火")
    return frame.at(column, 1), site.stand


def build_gallery_portal(ex, state, start):
    """Carve a backed 4×5 face in a dry tunnel wall and place the minimum ring.

    Returns ``(entry_foot, stand)`` on success, or ``None`` when no wall qualifies.
    Two rejected walls set ``gallery_exhausted`` so the planner returns to the surface.
    """
    if best_pickaxe(state) is None or state.count(OBSIDIAN) < 10 or gallery_exhausted(state):
        return None
    status = state.refresh_status(ex.client, max_age_s=0)
    if (_dimension(status) != "overworld" or _cell(_pos(status)) != start
            or not _standing(ex, status)):
        return None
    failed = gallery_failures(state)
    for front in _FRONTS:
        sx, sy, sz = start
        wall = (sx - front[0], sy, sz - front[1])
        name = bare(_name(ex, wall))
        if name in AIR or name in FLUID:
            continue
        axis = "x" if front[1] else "z"
        key = (wall, axis)
        if key in failed:
            continue
        reason = "墙面不合格"
        site = None
        for column in (1, 2):
            site, reason = _screen(ex, state, start, front, column)
            if site is not None:
                break
        if site is None:
            _record_wall_failure(state, key, reason)
            if gallery_exhausted(state):
                return None
            continue
        card_hit("C-1527", f"地下门厅选墙 {front}：就地挖 4x5 门面并留门前站位")
        snap = state.world_scope(), ex._preempt_epoch, state.last_hurt_at, state.hp
        try:
            result = yield from _build_site(ex, state, site)
        except Replan as err:
            code, _ = failure(err)
            unsafe = (state.world_scope() != snap[0] or ex._preempt_epoch != snap[1]
                      or state.last_hurt_at > snap[2] or state.hp < snap[3]
                      or state.safety_intent or state.get_active_escape()
                      or code in ("not_ready", "interrupted", "busy", "missing_item"))
            if unsafe:
                raise
            # A local dig/move failure may have left the bot off the planned stance;
            # then the next wall has to be planned from a fresh dispatch, not this start.
            status = state.refresh_status(ex.client, max_age_s=0)
            if (_dimension(status) != "overworld" or _cell(_pos(status)) != start
                    or not _standing(ex, status)):
                raise
            state.refresh_inventory(ex.client)
            if state.count(OBSIDIAN) < 10:
                raise
            _record_wall_failure(state, key, err)
            if gallery_exhausted(state):
                return None
            continue
        _wall_failures.pop(state, None)
        card_hit("C-1527", f"地下门厅门框完成 {site.frame.base}/{site.frame.axis}，由调用方点火")
        return result
    return None
