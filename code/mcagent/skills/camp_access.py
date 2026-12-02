"""Camp container geometry, approach cells, and withdraw dispatch/backoffs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
import math
from time import monotonic
from typing import NamedTuple
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Executor, Replan, State
from .camp_plan import (
    INTERACT_EYE_REACH, SWORD_ORDER, compute_withdraw_plan, fused_deposit_chests,
    observe_fused_deposit_geometry, state_snap,
)
from .field import _standable_cell
from .items import PLACEABLE_BLOCKS, bare, best_pickaxe
from .mine_return import is_in_known_mine
from .night_shelter import safe_for_night_work
from .sightline import Cell, Point3, block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist, point3, voxel_line_cells
from .voxel_cache import get_cached_blocks
from .world_memo import memo_for

CONTAINERS = ("chest", "trapped_chest", "barrel")
# Only known solid full blocks prove a lid obstruction; glass and slabs do not.
_LID_BLOCKERS = frozenset(PLACEABLE_BLOCKS) | {"grass_block", "stone_bricks", "deepslate", "bedrock", "obsidian"}
_BACKOFF_S = 120.0
_RECHECK_S = 5.0
_START_RADIUS_SQ = 12.0 ** 2
_MAX_TRIP = 64.0


class ChestGeometry(NamedTuple):
    body: str
    lid: str
    kind: str | None
    facing: str | None

    @property
    def openable(self) -> bool:
        return self.body in CONTAINERS and (self.body == "barrel" or self.lid not in _LID_BLOCKERS)


@dataclass(slots=True)
class _AccessBackoff:
    routes: dict[Point3, float] = field(default_factory=dict)
    window_until: float = 0.0
    geometry: ChestGeometry | None = None
    check_after: float = 0.0

    def route_blocked(self, pos: Point3, now: float) -> bool:
        return any(until > now and (pos[0] - x) ** 2 + (pos[2] - z) ** 2 < _START_RADIUS_SQ
                   for (x, _, z), until in self.routes.items())


_BACKOFFS: WeakKeyDictionary[State, dict[tuple[str, Cell], _AccessBackoff]] = WeakKeyDictionary()


def withdraw_safe(state: State, status: Mapping) -> bool:
    return (status.get("on_ground") is not False and (state.safety_intent or {}).get("severity") != "urgent"
            and safe_for_night_work(state, status, clear_dist=10.0))


def withdraw_route_allowed(state: State, status: Mapping, dim: str, cell: Cell, origin: Point3) -> bool:
    distance = eye_to_block_dist(status, cell)
    if distance > _MAX_TRIP:
        return False
    # Leave a working miner underground; walking to a box already in eye range is not a return trip.
    if (distance > INTERACT_EYE_REACH and dim == "overworld" and best_pickaxe(state)
            and is_in_known_mine(state, origin)):
        if cell[1] > origin[1] + 6.0:
            card_hit("C-228", "井下有镐，跳过专程返表取箱")
            return False
    return True


def withdraw_on_backoff(state: State, dim: str, cell: Cell, origin: Point3) -> bool:
    records = _BACKOFFS.get(state)
    record = records and records.get((dim, cell))
    if not record:
        return False
    now = monotonic()
    if record.window_until > now:
        card_hit("C-228", "同箱开窗退避，跳过再次接近和开窗")
        return True
    if record.route_blocked(origin, now):
        card_hit("C-228", "同箱同起步区寻路退避，跳过重派")
        return True
    return False


def withdraw_targets(state: State) -> list[tuple[str, Cell]]:
    status = state_snap(state)
    if not withdraw_safe(state, status):
        return []
    try:
        origin = point3(status.get("pos"))
    except Replan:
        return []
    dim = state.world_scope()[0]
    memo = memo_for(state)
    camp = memo.get_camp(dimension=dim) or {}
    chests, by_role = camp.get("chests") or {}, camp.get("chest_items") or {}
    stock = camp.get("stored_items") or {}
    preferred = ("kit", "vault", "bulk")
    candidates = [(r, block_cell(chests[r])) for r in preferred if r in chests]
    candidates.extend((r, block_cell(pos)) for r, pos in chests.items() if r not in preferred)
    if not candidates:
        candidates = [(None, block_cell(camp["chest"]))] if camp.get("chest") else [
            (None, cell) for cell in memo.stations("chest", dimension=dim)
        ]
    split = len(chests) >= 2
    bare_respawn = not stock and state.death_epoch > 0 and not best_pickaxe(state) and not any(state.count(s) for s in SWORD_ORDER)
    needed = bool(stock and compute_withdraw_plan(state, stock))
    targets = {}
    for role, cell in candidates:
        if split and role in by_role:
            wanted = needed and bool(compute_withdraw_plan(state, by_role[role]))
        else:
            # Do not interrupt routine work to inspect an unverified stock ledger.
            wanted = needed or (bare_respawn and role not in by_role
                                and eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH)
        if (wanted and withdraw_route_allowed(state, status, dim, cell, origin)
                and not withdraw_on_backoff(state, dim, cell, origin)):
            targets.setdefault(cell, role or "kit")
    return [(role, cell) for cell, role in targets.items()]


def observe_chest_geometry(ex: Executor, cell: Cell) -> ChestGeometry | None:
    x, y, z = cell
    top = (x, y + 1, z)
    blocks = get_cached_blocks(ex, (cell, top), force=True)
    chest, lid = blocks.get(cell, {}), blocks.get(top, {})
    body_name, lid_name = bare(chest.get("name")), bare(lid.get("name"))
    if not body_name or (body_name in ("chest", "trapped_chest") and not lid_name):
        return None
    props = chest.get("properties") or {}
    return ChestGeometry(body_name, lid_name, props.get("type"), props.get("facing"))


def chest_approach_cells(ex: Executor, status: Mapping, cell: Cell):
    x, y, z = cell
    origin = point3(status.get("pos"))
    stands = sorted(
        ((x + dx + 0.5, y + dy, z + dz + 0.5)
         for dx, dy, dz in product(range(-2, 3), repeat=3)),
        key=lambda pos: math.dist(origin, pos),
    )
    cache = {}
    for pos in stands:
        if (eye_to_block_dist(pos, cell) <= INTERACT_EYE_REACH
                and _standable_cell(ex, pos)
                and can_reach_block(ex, pos, cell, reach=INTERACT_EYE_REACH, cache=cache)):
            yield pos


def fresh_chest_sightline(ex: Executor, status: Mapping, cell: Cell) -> bool:
    """Preload the center ray and the cells touched by corner crossings without either cache."""
    ray = voxel_line_cells(eye_pos(status), block_center(cell))
    cells = set(ray[:-1])
    for prev, cur in zip(ray, ray[1:]):
        if sum(a != b for a, b in zip(prev, cur)) > 1:
            cells.update(product(*((a,) if a == b else (a, b) for a, b in zip(prev, cur))))
    cells.discard(cell)
    fresh = get_cached_blocks(ex, tuple(cells), force=True)
    return can_reach_block(ex, status, cell, reach=INTERACT_EYE_REACH, face_fallback=False, cache=fresh)


def record_withdraw_backoff(state: State, dim: str, cell: Cell, *, origin: Point3 | None = None,
                            geometry: ChestGeometry | None = None) -> None:
    now = monotonic()
    records = _BACKOFFS.setdefault(state, {})
    key = (dim, cell)
    if key not in records:
        records[key] = _AccessBackoff()
    record = records[key]
    if origin is not None:
        for start, until in tuple(record.routes.items()):
            if until <= now:
                del record.routes[start]
        record.routes[origin] = now + _BACKOFF_S
        card_hit("C-228", "取箱接近失败，记录箱位与起步区退避")
    else:
        record.geometry = geometry
        record.window_until = now + _BACKOFF_S
        card_hit("C-228", "箱窗超时或箱体净空受阻，按箱退避")
    record.check_after = now if origin is not None else now + _RECHECK_S


def observe_camp_deposit_access(ex: Executor, state: State) -> None:
    """Recheck a fused box only while naturally in reach, without walking or opening it."""
    records = tuple(fused_deposit_chests(state))
    if not records:
        return
    status = state_snap(state)
    if not status.get("pos") or status.get("ready") is False or status.get("alive") is False:
        return
    scope, now = state.world_scope(), monotonic()
    for cell, record in records:
        if now < record.check_after or eye_to_block_dist(status, cell) > INTERACT_EYE_REACH:
            continue
        record.check_after = now + _RECHECK_S
        try:
            geometry = observe_chest_geometry(ex, cell)
        except ApiError:
            continue
        if geometry is not None and state.world_scope() == scope:
            observe_fused_deposit_geometry(state, cell, geometry)


def observe_camp_withdraw_access(ex: Executor, state: State) -> None:
    """Only suspended boxes already within eye range qualify for a periodic read-only probe."""
    if not (records := _BACKOFFS.get(state)):
        return
    status, scope, now = state_snap(state), state.world_scope(), monotonic()
    if not withdraw_safe(state, status) or not status.get("pos"):
        return
    for (dim, cell), record in tuple(records.items()):
        active_route = any(until > now for until in record.routes.values())
        active_window = record.window_until > now
        if not (active_route or active_window):
            del records[dim, cell]
            continue
        if dim != scope[0]:
            continue
        if eye_to_block_dist(status, cell) > INTERACT_EYE_REACH:
            continue
        origin = point3(status["pos"])
        route_wake = record.route_blocked(origin, now)
        if not (route_wake or active_window):
            continue
        # Recheck immediately on reaching eye range from a route miss, but throttle subsequent reads.
        if now < record.check_after:
            continue
        record.check_after = now + _RECHECK_S
        try:
            geometry = observe_chest_geometry(ex, cell)
            if geometry is None or state.world_scope() != scope:
                continue
            if not geometry.openable:
                if active_window:
                    record.geometry = geometry  # A later restoration is observable even if it matches the original.
                continue
            window_wake = active_window and geometry != record.geometry
            if not (window_wake or route_wake):
                continue
            if not fresh_chest_sightline(ex, status, cell) or state.world_scope() != scope:
                continue
        except ApiError:
            continue  # An observation error is not evidence that the box changed.
        if route_wake:
            for start in tuple(record.routes):
                if (origin[0] - start[0]) ** 2 + (origin[2] - start[2]) ** 2 < _START_RADIUS_SQ:
                    del record.routes[start]
            card_hit("C-228", "已在眼距内观测到可交互箱子，解除寻路退避")
        if window_wake:
            record.window_until = 0.0
            card_hit("C-228", "箱体或箱顶变化且已核实可交互，解除开窗退避")
