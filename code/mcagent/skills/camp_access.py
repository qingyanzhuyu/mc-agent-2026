"""Camp container geometry, local deposit opportunities, and withdraw backoffs."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
import math
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Executor, Replan, State, in_dusk_food_window, is_mine_night_window
from . import nav_control
from .action_cell_backoff import cell_action_blocked
from .block_table import BLOCK_TABLE
from .camp_plan import (
    INTERACT_EYE_REACH, SWORD_ORDER, classify_chest_role, compute_deposit_plan, compute_withdraw_plan,
    full_without_pickup_stack,
    deposit_chest_fused, fused_deposit_chests, is_protected_cell, observe_fused_deposit_geometry,
    restart_chest, restart_kit_for, state_snap,
)
from .field import _grounded, _standable_cell
from .items import (
    PLACEABLE_BLOCKS, bare, best_pickaxe, is_clear_space, is_safe_solid_floor,
)
from .mine_return import (
    _blocks_open_ceiling, _ceiling_cells, _match_ceiling_names,
    has_open_mine_ceiling, is_in_known_mine, is_underground_in_mine,
)
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .recipes import craft_table_cooling
from .sightline import Cell, Point3, block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist, point3, voxel_line_cells
from .voxel_cache import get_cached_blocks
from .world_memo import memo_for

if TYPE_CHECKING:
    from .home_room import HomeRoom

CONTAINERS = ("chest", "trapped_chest", "barrel")
# Only known solid full blocks prove a lid obstruction; glass and slabs do not.
_LID_BLOCKERS = frozenset(PLACEABLE_BLOCKS) | {"grass_block", "stone_bricks", "deepslate", "bedrock", "obsidian"}
#: 规范开箱距离：4.5 格眼距内任何普通可站格都算开箱站位（不再要求开窗几何）
OPEN_CHEST_EYE_REACH = 4.5
_OPEN_STAND_RADIUS = 4
_OPEN_STAND_HAZARDS = frozenset({
    "water", "flowing_water", "lava", "flowing_lava", "bubble_column",
    "fire", "soul_fire", "magma_block", "campfire", "soul_campfire",
})
CHEST_ACCESS_BACKOFF_S = 120.0
_REPEATED_ROUTE_BACKOFF_S = 30.0
_RECHECK_S = 5.0
_START_RADIUS_SQ = 12.0 ** 2
_MAX_TRIP = 64.0
_DEPOSIT_HEIGHT = 3.0
_DEPOSIT_RADIUS = 12.0
# Excess valuables are worth a deliberate short trip before nightfall or a mine descent.
STASH_TRIP_RADIUS = 32.0
_STASH_TRIP_HEIGHT = 6.0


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
    route_box_until: float = 0.0
    window_until: float = 0.0
    reopen: tuple[tuple[str, int, int], float] | None = None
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
    if distance > INTERACT_EYE_REACH and dim == "overworld":
        if cell[1] > origin[1] + 6.0 and best_pickaxe(state) and is_in_known_mine(state, origin):
            card_hit("C-228", "井下有镐，跳过专程返表取箱")
            return False
        if cell[1] < origin[1] - 6.0 and not is_in_known_mine(state, origin):
            from .home_room import active_home

            # The fixed chest uses enter_home, not a straight approach through the mine.
            room = active_home(state, status)
            if room is None or cell != room.chest or not room.route:
                card_hit("C-1379", "从地表跳过无据点路线的深层箱")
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
    if record.route_box_until > now:
        return True
    if record.route_blocked(origin, now):
        card_hit("C-228", "同箱同起步区寻路退避，跳过重派")
        return True
    return False


def _withdraw_options(
    state: State, max_eye_dist: float, requests: Mapping[str, int] | None = None,
) -> Iterator[tuple[str, Cell, tuple[tuple[str, int, int], ...]]]:
    """Yield eligible boxes in trip order, with named requests limited to confirmed unreserved stock."""
    from .home_room import active_home

    status = state_snap(state)
    if not withdraw_safe(state, status):
        return
    try:
        origin = point3(status.get("pos"))
    except Replan:
        return
    scope = state.world_scope()
    dim = scope[0]
    memo = memo_for(state)
    local_only = state.is_in_sealed_shelter()
    needs = {}
    if requests is not None:
        for item, count in requests.items():
            if (missing := count - state.count(item)) > 0 and not full_without_pickup_stack(state, (item,)):
                needs[item] = missing
        if not needs:
            return

    camp = memo.get_camp(dimension=dim) or {}
    locations = camp_chests(camp)
    home = active_home(state, status) if "home_room" in camp else None
    home_cell = home.chest if home is not None and home.chest in locations.values() else None

    def route_ready(cell: Cell) -> bool:
        return ((not local_only or (eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH
                                   and (cell != home_cell or home.contains(origin))))
                and withdraw_route_allowed(state, status, dim, cell, origin, max_eye_dist=max_eye_dist)
                and not withdraw_on_backoff(state, dim, cell, origin))

    kit = restart_kit_for(camp)
    options = []
    field_allowed = None
    backoffs = _BACKOFFS.get(state, {})

    def recent_opening_proof(cell: Cell) -> bool:
        backoff = backoffs.get((dim, cell))
        proof = backoff.reopen if backoff else None
        return bool(proof and proof[0] == scope and proof[1] > monotonic()
                    and eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH)

    for row in memo.chest_records(dimension=dim, origin=origin, max_dist=max_eye_dist,
                                 include_invalid=requests is None and bool(backoffs)):
        role = row["role"]
        cells = [block_cell(cell) for cell in row["cells"]]
        if home_cell in cells:
            # A double chest still has to be opened from the fixed home half.
            cells = [home_cell]
            role = "kit"
        if not row["valid"]:
            if row["invalid_reason"] not in ("window_timeout", "no_window"):
                continue
            cells = [cell for cell in cells if recent_opening_proof(cell)]
            if not cells:
                continue
        if not row.get("items_known", True) or not (stock := row["items"]):
            continue
        local_kit = kit if kit and kit["cell"] in row["cells"] else None
        if requests is None:
            matches = ()
            if not compute_withdraw_plan(state, stock, restart_kit=local_kit, allow_restart=role != "field"):
                continue
        else:
            reserved = local_kit["items"] if local_kit else {}
            matches = tuple((item, requests[item], min(missing, available))
                            for item, missing in needs.items()
                            if (available := stock.get(item, 0) - reserved.get(item, 0)) > 0)
            if not matches:
                continue
        if role == "field":
            if field_allowed is None:
                from .camp_field import field_work_blocker

                field_allowed = not field_work_blocker(state, status)
            if not field_allowed:
                continue
        for cell in sorted(cells, key=lambda pos: math.dist(origin, block_center(pos))):
            if math.dist(origin, block_center(cell)) <= max_eye_dist and route_ready(cell):
                options.append((role, cell, matches))
                break

    if requests is None:
        # Older checkpoints may have only a station or undifferentiated camp stock.
        # An invalid ledger entry or its other half must never become a legacy candidate.
        candidates = (locations.items() if locations or "home_room" in camp else
                      (("kit", cell) for cell in memo.stations("chest", dimension=dim)))
        stock = camp.get("stored_items") or {}
        bare_respawn = (not stock and state.death_epoch > 0 and not best_pickaxe(state)
                        and not any(state.count(s) for s in SWORD_ORDER))
        routine_needed = bool(stock and compute_withdraw_plan(state, stock, restart_kit=kit, allow_restart=False))
        seen = {cell for _, cell, _ in options}
        for role, cell in candidates:
            if cell in seen:
                continue
            row = memo.chest_record(cell, dimension=dim)
            if row is not None and (not row["valid"] or row.get("items_known", True)
                                    or block_cell(row["pos"]) != cell or row["role"] == "field"):
                continue
            local_kit = restart_kit_for(camp, cell)
            if ((routine_needed or (local_kit and compute_withdraw_plan(state, stock, restart_kit=local_kit))
                 or (bare_respawn and eye_to_block_dist(status, cell) <= INTERACT_EYE_REACH))
                    and route_ready(cell)):
                options.append((role, cell, ()))
                seen.add(cell)
    # Emergency resupply still checks the kit before the other camp roles and field caches.
    order = {"kit": 0, "camp": 0, "vault": 1, "bulk": 2, "field": 4} if requests is None else {}
    yield from sorted(options, key=lambda target: (
        target[1] != home_cell,
        order.get(target[0], 3), math.dist(origin, block_center(target[1])), target[1],
    ))


def withdraw_targets(
    state: State, *, max_eye_dist: float = _MAX_TRIP, item: str = "", count: int = 1,
) -> list[tuple[str, Cell]]:
    requests = {item: count} if (item := bare(item)) else None
    return [(role, cell) for role, cell, _ in _withdraw_options(state, max_eye_dist, requests)]


def withdraw_requests(state: State, requests: Mapping[str, int]) -> Iterator[tuple[str, int, Cell, int]]:
    """Yield concrete item, desired bag count, source cell and available shortfall in trip order."""
    if requests:
        for _, cell, matches in _withdraw_options(state, _MAX_TRIP, requests):
            for item, count, available in matches:
                yield item, count, cell, available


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


def _observe_chest_access_geometry(
    ex: Executor, state: State, scope: tuple[str, int, int], cell: Cell,
) -> ChestGeometry | None:
    geometry = observe_chest_geometry(ex, cell)
    if geometry is None or state.world_scope() != scope:
        return None
    if geometry.body not in CONTAINERS:
        memo_for(state).remove_station("chest", cell, dimension=scope[0], exact=True)
    return geometry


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


def home_storage_room(state: State, status: Mapping) -> HomeRoom | None:
    """Allow storage from the room, saved stairs, or a safe bounded surface trip."""
    from .home_room import active_home

    if not status.get("pos") or (room := active_home(state, status)) is None:
        return None
    origin = _deposit_origin(state, status)
    return room if origin is not None and _home_deposit_allowed(state, status, room, origin) else None


def _home_deposit_allowed(state: State, status: Mapping, room: HomeRoom, origin: Point3) -> bool:
    if not withdraw_safe(state, status) or state.active_escape_intent:
        return False
    if room.contains(origin):
        return True
    if state.is_in_sealed_shelter():
        return False
    here = block_cell(origin)
    if here == room.anchor or here in room.route:
        return True
    return (abs(origin[1] - room.entry[1]) <= _DEPOSIT_HEIGHT and not is_in_known_mine(state, origin)
            and withdraw_route_allowed(state, status, "overworld", room.chest, origin))


def deposit_local_chests(state: State, status: Mapping, chests: dict[str, Cell]) -> dict[str, Cell]:
    origin = _deposit_origin(state, status)
    if origin is None or not chests:
        return {}
    from .home_room import active_home

    if (room := active_home(state, status)) is not None:
        if (room.chest in chests.values()
                and _home_deposit_allowed(state, status, room, origin)
                and not withdraw_on_backoff(state, "overworld", room.chest, origin)):
            return {role: cell for role, cell in chests.items() if cell == room.chest}
        return {}
    x, y, z = origin
    nearby = {role: cell for role, cell in chests.items()
              if abs(y - cell[1]) <= _DEPOSIT_HEIGHT
              and math.hypot(x - cell[0] - 0.5, z - cell[2] - 0.5) <= _DEPOSIT_RADIUS}
    if nearby and state.world_scope()[0] == "overworld" and is_in_known_mine(state, origin):
        return {}
    if nearby:
        return nearby
    return stash_trip_chests(state, status, chests)


def stash_trip_chests(state: State, status: Mapping, chests: Mapping[str, Cell]) -> dict[str, Cell]:
    """Camp chests worth walking to (≤32 blocks) purely to drop off excess valuables."""
    if state.world_scope()[0] != "overworld" or not chests or not stash_trip_due(status):
        return {}
    origin = _deposit_origin(state, status)
    if origin is None or is_in_known_mine(state, origin):
        return {}
    x, y, z = origin
    pockets: dict[str, Cell] = {}
    for role, cell in chests.items():
        if abs(y - cell[1]) > _STASH_TRIP_HEIGHT:
            continue
        horizontal = math.hypot(x - cell[0] - 0.5, z - cell[2] - 0.5)
        if not _DEPOSIT_RADIUS < horizontal <= STASH_TRIP_RADIUS:
            continue  # Close chests keep the existing observed-access dispatch.
        if withdraw_on_backoff(state, "overworld", cell, origin):
            continue
        if not withdraw_route_allowed(state, status, "overworld", cell, origin, max_eye_dist=STASH_TRIP_RADIUS):
            continue
        pockets[role] = cell
    return pockets


def stash_trip_due(status: Mapping) -> bool:
    """A deliberate stash trip is for the dusk/night or mine departure window, not all-day housekeeping."""
    return bool(isinstance(status, Mapping) and (
        in_dusk_food_window(status) or is_night_shelter_window(status) or is_mine_night_window(status)
    ))


def _camp_roof_stand(status: Mapping, camp: Mapping) -> bool:
    pos = camp.get("pos")
    if not pos:
        return False
    x, y, z = block_cell(status["pos"])
    cx, cy, cz = pos
    # The known camp roof is surface infrastructure, not evidence of a mine.
    return camp.get("shelter_tier", 0) >= 1 and cy <= y <= cy + 1 and max(abs(x - cx), abs(z - cz)) <= 2


def deposit_at_surface(ex: Executor, status: Mapping, camp: Mapping) -> bool:
    return _camp_roof_stand(status, camp) or has_open_mine_ceiling(ex, status["pos"])


def stash_surface_stand(state: State, status: Mapping, camp: Mapping) -> bool:
    """Cache-only surface evidence for a ≤32-block stash trip.

    `_reach_deposit_chest` re-checks the live ceiling before opening anything; this gate
    only stops dispatching a trip from a stand whose roof is already known to be solid.
    """
    if _camp_roof_stand(status, camp):
        return True
    view = getattr(state, "terrain_view", None)
    if view is None:
        return False
    cells = _ceiling_cells(*block_cell(status["pos"]))
    names = view.prefetch_names(cells, cache_only=True)
    return _match_ceiling_names((names.get(cell) for cell in cells), _blocks_open_ceiling) is False


STORAGE_WAIT_BACKOFF_S = 15.0
_STORAGE_WAITS: WeakKeyDictionary[State, dict[tuple[tuple[str, int, int], Cell], float]] = WeakKeyDictionary()


def _prune_storage_waits(waits: dict[tuple[tuple[str, int, int], Cell], float], now: float) -> None:
    for key, until in tuple(waits.items()):
        if until <= now:
            del waits[key]


def note_storage_wait(state: State) -> None:
    """Short cell-scoped backoff after a `_DepositDeferred` so the same stand cannot retry at 0 s."""
    st = state.st if isinstance(state.st, Mapping) else {}
    pos = st.get("pos")
    if not pos:
        return
    try:
        cell = block_cell(pos)
    except Replan:
        return
    waits = _STORAGE_WAITS.setdefault(state, {})
    now = monotonic()
    waits[(state.world_scope(), cell)] = now + STORAGE_WAIT_BACKOFF_S
    _prune_storage_waits(waits, now)


def storage_wait_active(state: State) -> bool:
    """Whether this exact stand just deferred storage; moving to another cell clears the wait."""
    waits = _STORAGE_WAITS.get(state)
    if not waits:
        return False
    st = state.st if isinstance(state.st, Mapping) else {}
    pos = st.get("pos")
    if not pos:
        return False
    now = monotonic()
    _prune_storage_waits(waits, now)
    try:
        cell = block_cell(pos)
    except Replan:
        return False
    return now < waits.get((state.world_scope(), cell), 0.0)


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


def _open_hazard(block: object) -> bool:
    if not isinstance(block, Mapping):
        return False
    if (block.get("properties") or {}).get("waterlogged") in (True, "true"):
        return True
    return bare(block.get("name")) in _OPEN_STAND_HAZARDS


def _relaxed_stance_cells(pos: Point3) -> tuple[Cell, Cell, Cell]:
    x, y, z = block_cell(pos)
    return (x, y - 1, z), (x, y, z), (x, y + 1, z)


def _relaxed_stance_ok(ex: Executor, pos: Point3) -> bool:
    """普通站姿：实心落地 + 净空脚/头 + 三格都不是水/岩浆/火。"""
    cells = _relaxed_stance_cells(pos)
    try:
        blocks = get_cached_blocks(ex, cells)
    except ApiError:
        return False
    floor, feet, head = (blocks.get(c, {}) for c in cells)
    return (is_safe_solid_floor(floor) and is_clear_space(feet) and is_clear_space(head)
            and not any(_open_hazard(b) for b in (floor, feet, head)))


def _solid_before_chest(ex: Executor, status: Mapping, cell: Cell) -> bool:
    """Only already-read opaque solid blocks block the face; unknown cells are not a veto."""
    try:
        ray = voxel_line_cells(eye_pos(status), block_center(cell))
        blocks = get_cached_blocks(ex, tuple(c for c in dict.fromkeys(ray) if c != cell))
    except (ApiError, Replan):
        return False
    for block in blocks.values():
        name = bare(block.get("name")) if isinstance(block, Mapping) else ""
        info = BLOCK_TABLE.get(name) if name else None
        if info is not None and info.collision == "block" and not info.transparent:
            return True
    return False


def chest_in_opening_reach(ex: Executor, status: Mapping, cell: Cell, *, relaxed: bool = False) -> bool:
    if relaxed:
        if eye_to_block_dist(status, cell) > OPEN_CHEST_EYE_REACH:
            return False
        # 站位本身是水/岩浆/火照旧拒绝；未读到的格子不否决。
        try:
            stance = _relaxed_stance_cells(status["pos"])
            stance_blocks = get_cached_blocks(ex, stance)
        except (ApiError, KeyError):
            stance_blocks = {}
        if any(_open_hazard(stance_blocks.get(c, {})) for c in stance):
            return False
        return not _solid_before_chest(ex, status, cell)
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
    if "home_room" in camp:
        return  # Only the verified home route may approach an underground home chest.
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
            geometry = _observe_chest_access_geometry(ex, state, scope, cell)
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
    from .home_room import active_home

    st, scope = state_snap(state), state.world_scope()
    home = active_home(state, st)
    inside_home = home is not None and home.contains(st.get("pos"))
    if (scope[0] != "overworld" or state.inventory_dirty or best_pickaxe(state) != "stone_pickaxe"
            or st.get("on_ground") is not True or state.active_escape_intent
            or (state.safety_intent or {}).get("severity") == "urgent"
            or is_daytime(state) is not True or is_night_shelter_window(st)
            or not safe_for_night_work(state, st, clear_dist=12.0)
            or (state.is_in_sealed_shelter() and not inside_home)):
        return None
    camp = memo_for(state).get_camp(dimension="overworld") or {}
    if (cell := restart_chest(camp)) is None:
        return None
    try:
        origin = point3(st.get("pos"))
    except Replan:
        return None
    if (eye_to_block_dist(st, cell) > INTERACT_EYE_REACH or deposit_chest_fused(state, cell)
            or ("home_room" in camp and (not inside_home or cell != home.chest))
            or (not inside_home and is_in_known_mine(state, origin))):
        return None
    kit = restart_kit_for(camp, cell)
    return st, (scope, origin, bool(st.get("sneaking")), cell), kit["items"] if kit else {}


def local_restart_table(ex: Executor, state: State) -> Cell | None:
    from .home_room import active_home

    st = state_snap(state)
    memo = memo_for(state)
    room = active_home(state, st)
    cells = (room.crafting_table,) if room is not None and room.contains(st.get("pos")) else memo.stations(
        "crafting_table", dimension="overworld")
    for cell in cells:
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
    from .home_room import active_home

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
        geometry = _observe_chest_access_geometry(ex, state, scope, cell)
        home = active_home(state, st)
        inside_home = home is not None and cell == home.chest and home.contains(st.get("pos"))
        openable = bool(geometry and geometry.openable and _grounded(ex, st, force=True)
                        and fresh_chest_sightline(ex, st, cell)
                        and (inside_home or not is_underground_in_mine(ex, state)))
        table = local_restart_table(ex, state) if openable and not possible[0][0].endswith("_pickaxe") else None
    except ApiError:
        return
    if scope == state.world_scope():
        _RESTART_SITES[state] = _RestartSite(*stance, now + _RECHECK_S, openable, table)


def chest_approach_cells(
    ex: Executor, status: Mapping, cell: Cell, *, short_step: bool = False, preferred: Cell | None = None,
    relaxed: bool = False,
):
    x, y, z = cell
    origin = point3(status.get("pos"))
    preferred_stand = (preferred[0] + 0.5, preferred[1], preferred[2] + 0.5) if preferred is not None else None
    stands = sorted(
        ((x + dx + 0.5, y + dy, z + dz + 0.5)
         for dx, dy, dz in product(range(-2, 3), repeat=3)
         if (dx, dy, dz) != (0, 1, 0)),  # Do not path onto the container we intend to open.
        key=lambda pos: (pos != preferred_stand, math.dist(origin, pos)),
    )
    cache, seen = {}, set()
    for pos in stands:
        if ((not short_step or _within_deposit_step(origin, pos))
                and eye_to_block_dist(pos, cell) <= INTERACT_EYE_REACH
                and _standable_cell(ex, pos)
                and can_reach_block(ex, pos, cell, reach=INTERACT_EYE_REACH, cache=cache)):
            seen.add(block_cell(pos))
            yield pos
    if not relaxed:
        return
    # 放宽来源：箱心水平切比雪夫 4 格内任何普通可站格，排在原有开窗站位之后。
    state = getattr(ex, "state", None)
    extras = sorted(
        ((x + dx + 0.5, y + dy, z + dz + 0.5)
         for dy in (-2, -1, 0, 1)
         for dx in range(-_OPEN_STAND_RADIUS, _OPEN_STAND_RADIUS + 1)
         for dz in range(-_OPEN_STAND_RADIUS, _OPEN_STAND_RADIUS + 1)),
        key=lambda pos: math.dist(origin, pos),
    )
    for pos in extras:
        key = block_cell(pos)
        if (key in seen or key == cell or (key[0], key[1] - 1, key[2]) == cell
                or (short_step and not _within_deposit_step(origin, pos))
                or eye_to_block_dist(pos, cell) > OPEN_CHEST_EYE_REACH
                or is_protected_cell(key)
                or (state is not None and cell_action_blocked(state, "move_to", pos))
                or not _relaxed_stance_ok(ex, pos)):
            continue
        seen.add(key)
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
    record.reopen = None
    if origin is not None:
        for start, until in tuple(record.routes.items()):
            if until <= now:
                del record.routes[start]
        if record.routes:
            # Another failed start region is evidence against retrying the box from a third one.
            record.route_box_until = now + _REPEATED_ROUTE_BACKOFF_S
            card_hit("C-1239", "同箱两次起步区退避重叠，追加短箱级退避")
        record.routes[origin] = now + CHEST_ACCESS_BACKOFF_S
        card_hit("C-228", "取箱接近失败，记录箱位与起步区退避")
    else:
        record.geometry = geometry
        record.window_until = now + CHEST_ACCESS_BACKOFF_S
        card_hit("C-228", "记录箱级退避，等待到期或近场复核")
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
            geometry = _observe_chest_access_geometry(ex, state, scope, cell)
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
        active_route_box = record.route_box_until > now
        active_window = record.window_until > now
        if not (active_route or active_route_box or active_window or (record.reopen and record.reopen[1] > now)):
            del records[dim, cell]
            continue
        if dim != scope[0]:
            continue
        if eye_to_block_dist(status, cell) > INTERACT_EYE_REACH:
            continue
        origin = point3(status["pos"])
        route_wake = record.route_blocked(origin, now)
        if not (route_wake or active_route_box or active_window):
            continue
        # Recheck immediately on reaching eye range from a route miss, but throttle subsequent reads.
        if now < record.check_after:
            continue
        record.check_after = now + _RECHECK_S
        try:
            geometry = _observe_chest_access_geometry(ex, state, scope, cell)
            if geometry is None or state.world_scope() != scope:
                continue
            if not geometry.openable:
                if active_window:
                    record.geometry = geometry  # A later restoration is observable even if it matches the original.
                continue
            window_wake = active_window and geometry != record.geometry
            if not (window_wake or route_wake or active_route_box):
                continue
            if not fresh_chest_sightline(ex, status, cell) or state.world_scope() != scope:
                continue
        except ApiError:
            continue  # An observation error is not evidence that the box changed.
        if active_route_box:
            record.route_box_until = 0.0
        if route_wake:
            for start in tuple(record.routes):
                if (origin[0] - start[0]) ** 2 + (origin[2] - start[2]) ** 2 < _START_RADIUS_SQ:
                    del record.routes[start]
            card_hit("C-228", "已在眼距内观测到可交互箱子，解除寻路退避")
        if window_wake:
            record.window_until = 0.0
            record.reopen = scope, now + _RECHECK_S
            card_hit("C-228", "箱体或箱顶变化且已核实可交互，解除开窗退避")
