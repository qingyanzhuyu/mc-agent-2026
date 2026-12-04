"""Camp container geometry, local deposit opportunities, and withdraw backoffs."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
import math
from time import monotonic
from typing import NamedTuple
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Executor, Replan, State
from . import nav_control
from .camp_plan import (
    INTERACT_EYE_REACH, SWORD_ORDER, classify_chest_role, compute_deposit_plan, compute_withdraw_plan,
    full_without_pickup_stack,
    deposit_chest_fused, fused_deposit_chests, observe_fused_deposit_geometry, restart_chest, restart_kit_for, state_snap,
)
from .field import _grounded, _standable_cell
from .items import PLACEABLE_BLOCKS, bare, best_pickaxe
from .mine_return import has_open_mine_ceiling, is_in_known_mine, is_underground_in_mine
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .recipes import craft_table_cooling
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
_DEPOSIT_HEIGHT = 3.0
_DEPOSIT_RADIUS = 12.0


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


def withdraw_route_allowed(state: State, status: Mapping, dim: str, cell: Cell, origin: Point3, *,
                           max_eye_dist: float = _MAX_TRIP) -> bool:
    distance = eye_to_block_dist(status, cell)
    if distance > max_eye_dist:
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


def withdraw_targets(
    state: State, *, max_eye_dist: float = _MAX_TRIP, item: str = "", count: int = 1,
) -> list[tuple[str, Cell]]:
    status = state_snap(state)
    if not withdraw_safe(state, status):
        return []
    try:
        origin = point3(status.get("pos"))
    except Replan:
        return []
    dim = state.world_scope()[0]
    memo = memo_for(state)
    fields = memo.field_chests(dimension=dim)
    field_targets = []
    if fields:
        from .camp_field import field_work_blocker

        item = bare(item)
        if not field_work_blocker(state, status):
            local_only = state.is_in_sealed_shelter()
            for cell, stored in fields.items():
                if item:
                    wanted = stored.get(item, 0) > 0 and state.count(item) < count
                else:
                    wanted = bool(compute_withdraw_plan(state, stored, allow_restart=False))
                if (wanted and (not item or not full_without_pickup_stack(state, (item,)))
                        and (not local_only or eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH)
                        and withdraw_route_allowed(state, status, dim, cell, origin, max_eye_dist=max_eye_dist)
                        and not withdraw_on_backoff(state, dim, cell, origin)):
                    field_targets.append(("field", cell))
    if item:
        return sorted(field_targets, key=lambda target: eye_to_block_dist(status, target[1]))
    camp = memo.get_camp(dimension=dim) or {}
    chests, by_role = camp.get("chests") or {}, camp.get("chest_items") or {}
    stock = camp.get("stored_items") or {}
    preferred = ("kit", "vault", "bulk")
    candidates = [(r, block_cell(chests[r])) for r in preferred if r in chests]
    candidates.extend((r, block_cell(pos)) for r, pos in chests.items() if r not in preferred)
    if not candidates:
        candidates = [(None, block_cell(camp["chest"]))] if camp.get("chest") else [
            (None, cell) for cell in memo.stations("chest", dimension=dim) if cell not in fields
        ]
    split = len(chests) >= 2
    bare_respawn = not stock and state.death_epoch > 0 and not best_pickaxe(state) and not any(state.count(s) for s in SWORD_ORDER)
    kit = restart_kit_for(camp)
    routine_needed = bool(stock and compute_withdraw_plan(state, stock, restart_kit=kit, allow_restart=False))
    targets = {}
    for role, cell in candidates:
        local_kit = restart_kit_for(camp, cell)
        if split and role in by_role:
            wanted = bool(compute_withdraw_plan(state, by_role[role], restart_kit=local_kit))
        else:
            # Aggregate stock can suggest a routine source, but only the tagged box can supply the restart kit.
            wanted = (routine_needed
                      or bool(local_kit and compute_withdraw_plan(state, stock, restart_kit=local_kit))
                      or (bare_respawn and role not in by_role and eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH))
        if (wanted and withdraw_route_allowed(state, status, dim, cell, origin, max_eye_dist=max_eye_dist)
                and not withdraw_on_backoff(state, dim, cell, origin)):
            targets.setdefault(cell, role or "kit")
    return [(role, cell) for cell, role in targets.items()] + field_targets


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


def camp_chests(camp: Mapping) -> dict[str, Cell]:
    chests = {role: block_cell(pos) for role, pos in (camp.get("chests") or {}).items()}
    if not chests and camp.get("chest"):
        chests["kit"] = block_cell(camp["chest"])
    return chests


@dataclass(slots=True)
class _DepositAccess:
    scope: tuple[str, int, int]
    site: tuple[Cell, tuple[Cell, ...], bool] | None = None
    check_after: float = 0.0
    stands: dict[Cell, Point3 | None] = field(default_factory=dict)
    failed_approach: Cell | None = None


_DEPOSIT_ACCESS: WeakKeyDictionary[State, _DepositAccess] = WeakKeyDictionary()


def _deposit_safe(state: State, status: Mapping) -> bool:
    # Opening a nearby box doesn't require enough health for a resupply trip.
    return (status.get("on_ground") is True and (state.safety_intent or {}).get("severity") != "urgent"
            and safe_for_night_work(state, status, clear_dist=10.0, min_hp=0.0))


def _deposit_origin(state: State, status: Mapping) -> Point3 | None:
    if not _deposit_safe(state, status):
        return None
    try:
        return point3(status.get("pos"))
    except Replan:
        return None


def deposit_local_chests(state: State, status: Mapping, chests: dict[str, Cell]) -> dict[str, Cell]:
    origin = _deposit_origin(state, status)
    if origin is None or not chests:
        return {}
    x, y, z = origin
    nearby = {role: cell for role, cell in chests.items()
              if abs(y - cell[1]) <= _DEPOSIT_HEIGHT
              and math.hypot(x - cell[0] - 0.5, z - cell[2] - 0.5) <= _DEPOSIT_RADIUS}
    if nearby and state.world_scope()[0] == "overworld" and is_in_known_mine(state, origin):
        return {}
    return nearby


def deposit_at_surface(ex: Executor, status: Mapping, camp: Mapping) -> bool:
    x, y, z = block_cell(status["pos"])
    cx, cy, cz = camp["pos"]
    # The known camp roof is surface infrastructure, not evidence of a mine.
    return ((camp.get("shelter_tier", 0) >= 1 and cy <= y <= cy + 1 and max(abs(x - cx), abs(z - cz)) <= 2)
            or has_open_mine_ceiling(ex, status["pos"]))


def deposit_short_approach_worthwhile(plan: Sequence[tuple[str, int]]) -> bool:
    # Lapis/redstone and bulk can wait until normal travel brings the bot into eye range.
    return any(classify_chest_role(item) != "bulk" and item not in ("lapis_lazuli", "redstone") for item, _ in plan)


def observed_deposit_access(state: State, status: Mapping) -> dict[Cell, Point3 | None]:
    """Current read-only evidence; a None stand means open in place."""
    probe = _DEPOSIT_ACCESS.get(state)
    if probe is None or probe.site is None or probe.scope != state.world_scope() or monotonic() >= probe.check_after:
        return {}
    origin = _deposit_origin(state, status)
    if origin is None or probe.site[0] != block_cell(origin):
        return {}
    return {cell: stand for cell, stand in probe.stands.items()
            if ((stand is None and eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH)
                or (stand is not None and probe.failed_approach is None))}


def defer_deposit_approach(state: State, cell: Cell) -> None:
    scope = state.world_scope()
    probe = _DEPOSIT_ACCESS.get(state)
    if probe is None or probe.scope != scope:
        probe = _DEPOSIT_ACCESS[state] = _DepositAccess(scope)
    probe.failed_approach = cell
    probe.site = None


def clear_deposit_approach(state: State, cell: Cell) -> None:
    probe = _DEPOSIT_ACCESS.get(state)
    if probe is not None and probe.scope == state.world_scope() and probe.failed_approach == cell:
        probe.failed_approach = None
        probe.site = None


def chest_in_opening_reach(ex: Executor, status: Mapping, cell: Cell) -> bool:
    return eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH and fresh_chest_sightline(ex, status, cell)


def _within_deposit_step(origin: Point3, stand: Point3) -> bool:
    return (abs(block_cell(origin)[1] - stand[1]) <= 1
            and math.hypot(origin[0] - stand[0], origin[2] - stand[2]) <= 3.0)


def recheck_deposit_stand(ex: Executor, status: Mapping, cell: Cell, stand: Point3) -> bool:
    if not _within_deposit_step(point3(status["pos"]), stand):
        return False
    x, y, z = block_cell(stand)
    get_cached_blocks(ex, [(x, y + dy, z) for dy in (-1, 0, 1)], force=True)
    return _standable_cell(ex, stand) and fresh_chest_sightline(ex, {"pos": stand}, cell)


def _observe_deposit_opportunity(ex: Executor, state: State, status: Mapping) -> None:
    scope = state.world_scope()
    camp = memo_for(state).get_camp(dimension=scope[0]) or {}
    cells = tuple(dict.fromkeys(cell for cell in deposit_local_chests(state, status, camp_chests(camp)).values()
                                if not deposit_chest_fused(state, cell)))
    if not cells or not (plan := compute_deposit_plan(state)):
        return
    probe = _DEPOSIT_ACCESS.get(state)
    if probe is None or probe.scope != scope:
        probe = _DEPOSIT_ACCESS[state] = _DepositAccess(scope)
    allow_short = (probe.failed_approach is None and deposit_short_approach_worthwhile(plan)
                   and nav_control.available(ex))
    if not allow_short and all(eye_to_block_dist(status, cell) > INTERACT_EYE_REACH for cell in cells):
        return
    origin = point3(status["pos"])
    site = (block_cell(origin), cells, allow_short)
    now = monotonic()
    if probe.site == site and now < probe.check_after:
        return
    stands = {}
    if deposit_at_surface(ex, status, camp):
        for cell in cells:
            if not allow_short and eye_to_block_dist(status, cell) > INTERACT_EYE_REACH:
                continue
            geometry = observe_chest_geometry(ex, cell)
            if geometry is None or not geometry.openable:
                continue
            if chest_in_opening_reach(ex, status, cell):
                stands[cell] = None
            elif allow_short:
                stand = next(chest_approach_cells(ex, status, cell, short_step=True), None)
                if stand is not None:
                    stands[cell] = stand
    if state.world_scope() == scope:
        probe.site, probe.stands, probe.check_after = site, stands, now + _RECHECK_S


class _RestartSite(NamedTuple):
    scope: tuple[str, int, int]
    origin: Point3
    sneaking: bool
    cell: Cell
    until: float
    openable: bool
    table: Cell | None


_RESTART_SITES: WeakKeyDictionary[State, _RestartSite] = WeakKeyDictionary()


def _restart_candidate(state: State):
    from ..loop.context import is_daytime

    st, scope = state_snap(state), state.world_scope()
    if (scope[0] != "overworld" or state.inventory_dirty or best_pickaxe(state) != "stone_pickaxe"
            or st.get("on_ground") is not True or state.active_escape_intent
            or (state.safety_intent or {}).get("severity") == "urgent"
            or is_daytime(state) is not True or is_night_shelter_window(st)
            or not safe_for_night_work(state, st, clear_dist=12.0) or state.is_in_sealed_shelter()):
        return None
    camp = memo_for(state).get_camp(dimension="overworld") or {}
    if (cell := restart_chest(camp)) is None:
        return None
    try:
        origin = point3(st.get("pos"))
    except Replan:
        return None
    if (eye_to_block_dist(st, cell) > INTERACT_EYE_REACH or deposit_chest_fused(state, cell)
            or is_in_known_mine(state, origin)):
        return None
    kit = restart_kit_for(camp, cell)
    return st, (scope, origin, bool(st.get("sneaking")), cell), kit["items"] if kit else {}


def local_restart_table(ex: Executor, state: State) -> Cell | None:
    st = state_snap(state)
    for cell in memo_for(state).stations("crafting_table", dimension="overworld"):
        if (eye_to_block_dist(st, cell) <= INTERACT_EYE_REACH and not craft_table_cooling(state, cell)
                and bare(get_cached_blocks(ex, (cell,), force=True).get(cell, {}).get("name")) == "crafting_table"
                and fresh_chest_sightline(ex, st, cell)):
            return cell
    return None


def restart_deposit_site(state: State, *, reservations=None) -> _RestartSite | None:
    if (site := _RESTART_SITES.get(state)) is None or not site.openable or site.until <= monotonic():
        return None
    if (candidate := _restart_candidate(state)) is None:
        return None
    _, stance, stock = candidate
    if site[:4] == stance and compute_deposit_plan(
        state, reservations=reservations, restart_stock=stock, restart_table=site.table is not None,
    ):
        return site
    return None


def _observe_restart_site(ex: Executor, state: State) -> None:
    if (candidate := _restart_candidate(state)) is None:
        return
    st, stance, stock = candidate
    now = monotonic()
    site = _RESTART_SITES.get(state)
    if site and site[:4] == stance and now < site.until:
        return
    if not (possible := compute_deposit_plan(state, restart_stock=stock, restart_table=True)):
        return
    scope, _, _, cell = stance
    try:
        geometry = observe_chest_geometry(ex, cell)
        openable = bool(geometry and geometry.openable and _grounded(ex, st, force=True)
                        and fresh_chest_sightline(ex, st, cell) and not is_underground_in_mine(ex, state))
        table = local_restart_table(ex, state) if openable and not possible[0][0].endswith("_pickaxe") else None
    except ApiError:
        return
    if scope == state.world_scope():
        _RESTART_SITES[state] = _RestartSite(*stance, now + _RECHECK_S, openable, table)


def chest_approach_cells(ex: Executor, status: Mapping, cell: Cell, *, short_step: bool = False):
    x, y, z = cell
    origin = point3(status.get("pos"))
    stands = sorted(
        ((x + dx + 0.5, y + dy, z + dz + 0.5)
         for dx, dy, dz in product(range(-2, 3), repeat=3)
         if (dx, dy, dz) != (0, 1, 0)),  # Do not path onto the container we intend to open.
        key=lambda pos: math.dist(origin, pos),
    )
    cache = {}
    for pos in stands:
        if ((not short_step or _within_deposit_step(origin, pos))
                and eye_to_block_dist(pos, cell) <= INTERACT_EYE_REACH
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
    """Sample nearby deposit and restart opportunities and recheck fused boxes without walking or opening."""
    status = state_snap(state)
    if not status.get("pos") or status.get("ready") is False or status.get("alive") is False:
        return
    _observe_restart_site(ex, state)
    scope, now = state.world_scope(), monotonic()
    for cell, record in tuple(fused_deposit_chests(state)):
        if now < record.check_after or eye_to_block_dist(status, cell) > INTERACT_EYE_REACH:
            continue
        record.check_after = now + _RECHECK_S
        try:
            geometry = observe_chest_geometry(ex, cell)
        except ApiError:
            continue
        if geometry is not None and state.world_scope() == scope:
            observe_fused_deposit_geometry(state, cell, geometry)
    try:
        _observe_deposit_opportunity(ex, state, status)
    except ApiError:
        pass  # Failed or unloaded observations are not access evidence.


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
