"""地下矿道回地表/营地与就地临时工作台 L2 原语。

遵守 AGENTS.md §9 全部约束：
- 纯 L2 原语，禁止 `@register`、禁止继承 `Skill`、禁止导入 `mcagent.loop`；
- 每次阻塞动作立即 `yield rec(...)`，复用 `skills.sightline` 与 `voxel_cache`。
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from itertools import chain
from statistics import median
from time import monotonic, sleep
from typing import Any, NamedTuple, Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Executor, Replan, Safety, State
from .action_cell_backoff import attempt_cell_action, cell_action_blocked
from .base import failure, rec
from .camp_plan import empty_slot_count, is_protected_cell
from .field import settle_local_status
from .items import (
    AIR,
    NAV_FAIL_CODES,
    PICKAXE_ORDER,
    PASSABLE_COVER,
    PLACEABLE_BLOCKS,
    STONE_OR_BETTER_PICKS,
    bare,
    best_pickaxe,
    is_clear_space,
    is_safe_solid_floor,
    pick_placeable,
    stack_remaining_durability,
    total_placeable,
)
from .mining import CARDINALS, SOLID_SUPPORT, matches_fluid, prepare_mining_pick
from .mining_terrain import (
    has_mining_view, mining_block, mining_blocks, mining_name, mining_names, section_mining_blocks,
)
from .nav import (
    NavRouteBlocked, StepUpOverlap, is_hop_cluster_blocked, move_segmented,
    overlaps_player_aabb, step_up_1x2,
)
from .nav_control import available as control_available, control_climb_stair, stair_recenter_target
from .night_shelter import is_night_pickaxe_window, safe_for_night_work, shelter_at_stance
from .observations import refresh_inventory as _fresh_inventory
from .ore_ledger import (
    IRON_OR_BETTER_PICK_ORDER, can_walk_dry_ore_route, pickaxe_for_ore, record_ore_observations,
    required_picks_for_ore,
)
from .recipes import (
    RECIPES, CraftWindowFault, _ingredient_items, check_craft_window_backoff, craft_recipe, craft_table_cooling,
    craft_window_backoff_reason,
)
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, TEMP_STATION_REACH, Point3, block_cell, can_reach_block, eye_to_block_dist,
)
from .voxel_cache import get_block_snapshot, has_batch_get_blocks, voxel_cache_for
from .world_memo import ALL_LOG_BLOCKS, CATEGORY_BLOCKS, memo_for

Cell = tuple[int, int, int]
_PLANK_INPUTS = {
    item: _ingredient_items(recipe.ingredients[0][0])
    for item, recipe in RECIPES.items() if item.endswith("_planks")
}
_SOFT_HAND_DIG: frozenset[str] = frozenset({
    "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mud", "clay", "gravel", "sand", "red_sand", "snow_block", "moss_block",
})
_VALID_TABLE_SUPPORTS = SOLID_SUPPORT | _SOFT_HAND_DIG | frozenset((*_PLANK_INPUTS, *PLACEABLE_BLOCKS, *ALL_LOG_BLOCKS))
_TABLE_OPEN_CELLS = AIR | PASSABLE_COVER
# Shared with the dedicated exit-supply worksite in mine_exit_supply.
_TABLE_RECESS_ROCK = frozenset({"stone", "andesite", "diorite", "granite", "tuff"})
_TABLE_RECESS_BACKING = SOLID_SUPPORT | {"bedrock"}
_EXIT_CONSERVATION_BLOCKS = _TABLE_RECESS_ROCK | {
    "cobblestone", "deepslate", "cobbled_deepslate", "calcite", "dripstone_block", "smooth_basalt",
    "sandstone", "red_sandstone", "terracotta", "mossy_cobblestone", "stone_bricks",
    "coal_ore", "deepslate_coal_ore", "copper_ore", "deepslate_copper_ore", "raw_copper_block",
}
_UNSAFE_CLIMB: frozenset[str] = frozenset({
    "bedrock", "obsidian", "crying_obsidian", "crafting_table", "chest", "furnace",
})
_FALLING_ROOF = frozenset({"sand", "red_sand", "gravel"})
_BLOCK_FACES: tuple[Cell, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_ROUTE_ERRS: frozenset[str] = frozenset((*NAV_FAIL_CODES, "timeout"))
_STEP_PLACE_BLOCK_ON = frozenset({"ERR_ASSERTION", "use_window_api"})
_STEP_PLACE_ERRORS = _STEP_PLACE_BLOCK_ON | {
    "place_failed", "no_support", "occupied", "blocked_by_self", "out_of_reach", "protected_region",
}
_STEP_DIG_ERRORS = frozenset({
    "dig_unconfirmed", "nothing_to_dig", "undiggable", "out_of_reach", "out_of_range", "protected_region",
})
_NATURAL_MINE_CEILING = (_SOFT_HAND_DIG | SOLID_SUPPORT | {"bedrock"}) - {
    "cobblestone", "cobbled_deepslate", "mossy_cobblestone", "stone_bricks",
}
_MAX_CLIMB_ABOVE_TARGET = 16
_SURFACE_ANCHOR_RADIUS = 96.0  # 水平距离，井深不影响地表锚点是否在附近。
_CEILING_SIDES = ((2, 0), (-2, 0), (0, 2), (0, -2))
_CEILING_POINT_BATCH = 4
_TRAIL_MOVE_TIMEOUT_S = 10.0
_TRAIL_ENTRY_COOLDOWN_S = 30.0
_TRAIL_VOID_REENTRY_COOLDOWN_S = 60.0
_IRON_REENTRY_RADIUS = 48.0
_IRON_EXACT_ENTRY_RADIUS = 64.0
_IRON_BOTTOM_APPROACH_RADIUS = 8.0
_IRON_TAIL_RADIUS = 16.0
_IRON_TAIL_GAIN = 4.0
_IRON_REENTRY_HOP = 4  # Consecutive stairs in one direction, never skip a turn.
_IRON_REENTRY_AIR = AIR - {"void_air"}
_TRAIL_STAIR_FRESH_S = 30.0
_TRAIL_STAIR_TAIL_RADIUS = 8.0
_TRAIL_TAIL_SKIP_RADIUS = 2.5
_TRAIL_LANDING_S = 0.5
_TRAIL_LANDING_POLL_S = 0.05
_TABLE_ROUTE_COOLDOWN_S = 120.0
_TABLE_ROUTE_STANCE_RADIUS = 4.0
_LOW_EXIT_PICK = 6
_EXIT_WALK_S = 12.0
_EXIT_OBSERVE_S = 10.0
_EXIT_PICK_RETRY_S = 20.0
_EXIT_PICK_MAX_ATTEMPTS = 3
_EXIT_PICK_WAIT_LIMIT_S = 45.0
_EXIT_PICK_SITE_COOLDOWN_S = 90.0
_TABLE_NEAR = tuple((dx, dy, dz) for dy in (0, 1) for dx, dz in CARDINALS)
_TABLE_EXTRA = tuple(
    (dx, dy, dz) for dy in (-1, 0, 1) for dx in range(-2, 3) for dz in range(-2, 3)
    if 0 < dx * dx + dy * dy + dz * dz <= 4 and (dx, dy, dz) not in _TABLE_NEAR
)
_log = logging.getLogger(__name__)


@dataclass(eq=False, slots=True)
class _MineTrail:
    waypoints: list[tuple[float, float, float]]
    recorded_at: float
    dry_reentry: bool = False
    ore_target: Cell | None = None
    return_end: int | None = -1  # Last confirmed index for ascent; None retires only the return route.
    resume_after: float = 0.0
    shelter: bool = False


@dataclass(slots=True)
class _TrailLog:
    scope: tuple[str, int, int]  # dimension, death_epoch, dimension_epoch
    trails: list[_MineTrail] = field(default_factory=list)
    cooldowns: dict[Cell, float] = field(default_factory=dict)
    checkpoint_resume_after: dict[tuple[Cell, Cell], float] = field(default_factory=dict)


MINE_TRAILS: WeakKeyDictionary[State, _TrailLog] = WeakKeyDictionary()

# A scout's incomplete ascent is evidence for the landing, not for nearby columns or another life.
_SCOUT_MINE_ASCENTS: WeakKeyDictionary[State, tuple[tuple[str, int, int], Cell, int]] = WeakKeyDictionary()


@dataclass(slots=True)
class _TableRouteFailures:
    scope: tuple[str, int, int]
    until: dict[tuple[Cell, tuple[float, ...]], float] = field(default_factory=dict)


_TABLE_ROUTE_FAILURES: WeakKeyDictionary[State, _TableRouteFailures] = WeakKeyDictionary()


class _PickSite(NamedTuple):
    cell: Cell
    item: str | None
    plank_costs: tuple[int, ...]
    can_supply_table: bool
    carries_table: bool
    has_room: bool
    safe: bool


class _PickFailure(NamedTuple):
    reason: str
    transient: bool = False


class _PickObservation(NamedTuple):
    tables: frozenset[Cell]
    reachable_tables: frozenset[Cell]
    placement: Cell | None
    landings: tuple[Cell, ...]


@dataclass(slots=True)
class _ExitWalkBudget:
    deadline: float
    remaining: int = 2

    def timeout(self) -> float:
        return min(6.0, self.deadline - monotonic()) if self.remaining else 0.0


@dataclass(slots=True)
class _PickWait:
    scope: tuple[str, int, int]
    created_at: float
    cell: Cell
    last_progress_at: float | None = None
    exhausted_at: float = 0.0
    attempts: dict[Cell, int] = field(default_factory=dict)
    ore: str = ""  # Preserve the minimum harvest tier of a blocked climb column.
    checked: _PickSite | None = None
    exhausted: _PickSite | None = None
    exhausted_reason: _PickFailure | None = None
    tried: set[Cell] = field(default_factory=set)
    observation: _PickObservation | None = None
    observe_after: float = 0.0

    @property
    def deadline(self) -> float:
        since = self.created_at if self.last_progress_at is None else self.last_progress_at
        return since + _EXIT_PICK_WAIT_LIMIT_S


_PICK_WAITS: WeakKeyDictionary[State, _PickWait] = WeakKeyDictionary()
_PICK_SITE_COOLDOWNS: WeakKeyDictionary[State, dict[tuple[tuple[str, int, int], Cell], float]] = WeakKeyDictionary()


def invalidate_mine_trails(
    state: State | None = None, *, reason: str, trail: _MineTrail | None = None,
) -> None:
    """清除会话轨迹，或剪掉单条轨迹并保留入口冷却。"""
    if state is None:
        MINE_TRAILS.clear()
    elif trail is None:
        MINE_TRAILS.pop(state, None)
    elif (log := MINE_TRAILS.get(state)) is not None and trail in log.trails:
        log.trails.remove(trail)
    _log.debug("invalidate mine trails: %s", reason)


def _trail_log(state: State) -> _TrailLog | None:
    log = MINE_TRAILS.get(state)
    if log is not None and log.scope != state.world_scope():
        invalidate_mine_trails(state, reason="death_or_dimension_changed")
        return None
    return log


def _stair_edge(a: Cell, b: Cell) -> bool:
    return a[1] - b[1] in (0, 1) and abs(a[0] - b[0]) + abs(a[2] - b[2]) == 1


def record_mine_trail(
    state: State, waypoints: Sequence[Sequence[float]], *, scope: tuple[str, int, int], extend: bool = False,
    dry_descent: bool = False, surface_entry: bool = False, saved_route: Sequence[Cell] = (),
    reusable_only: bool = False, bridge_executor: Executor | None = None, shelter: bool = False,
    allow_level: bool = False, allow_rise: bool = False,
) -> Sequence[Sequence[float]] | None:
    """Record an exit trail and return its full route only if connected to a dry entrance."""
    log = _trail_log(state)
    if scope != state.world_scope() or state.st.get("alive") is False or len(waypoints) < 2:
        return None
    min_drop = 0 if extend else 1.5
    joined_tail = None
    joined_prefix: Sequence[tuple[float, float, float]] = ()
    cells = tuple(map(block_cell, waypoints)) if extend or dry_descent else ()
    stair_route = all(_stair_edge(a, b) for a, b in zip(cells, cells[1:]))
    # A walked rock bank may be uphill on the way in. Keep it as a live
    # exit trail, not a monotone iron shaft to promote for dry reentry.
    rising_route = allow_rise and not stair_route and all(
        _stair_edge(a, b) or _stair_edge(b, a) for a, b in zip(cells, cells[1:])
    )
    if extend and log is not None and (stair_route or rising_route):
        joined_tail = next((
            trail for trail in reversed(log.trails)
            if trail.shelter == shelter and trail.return_end == -1 and block_cell(trail.waypoints[-1]) == cells[0]
        ), None)
        if joined_tail is None and (not dry_descent or rising_route):
            # A side branch can start at an intermediate tread on its return trail.
            for trail in reversed(log.trails):
                if trail.shelter != shelter or trail.return_end != -1:
                    continue
                join = next((i for i, wp in enumerate(trail.waypoints) if block_cell(wp) == cells[0]), None)
                if join is not None:
                    joined_prefix = trail.waypoints[:join]
                    break
    if rising_route and joined_tail is None and not joined_prefix and cells[0] in saved_route:
        prefix = saved_route[:saved_route.index(cells[0])]
        if set(cells).isdisjoint(prefix):
            joined_prefix = prefix
    flat_route = (shelter or allow_level) and extend and (stair_route or rising_route)
    has_join = joined_tail is not None or bool(joined_prefix)
    allow_shallow = (flat_route or has_join) and not reusable_only
    if not (dry_descent or allow_shallow) and waypoints[0][1] - waypoints[-1][1] <= min_drop:
        return None
    route = [tuple(wp) for wp in waypoints]
    now = monotonic()
    dry_prefix: Sequence[tuple[float, float, float]] = ()
    dry_descent = dry_descent and stair_route and not shelter
    if dry_descent:
        unique = set(cells)
        dry_descent = len(unique) == len(cells)
        if dry_descent:
            prefixes = [t.waypoints for t in reversed(log.trails)
                        if t.dry_reentry and t.resume_after <= now] if log else []
            if saved_route:
                prefixes.append([(x + 0.5, float(y), z + 0.5) for x, y, z in saved_route])
            bridge = None
            for prefix in prefixes:
                previous = list(map(block_cell, prefix))
                if cells[0] in previous:
                    # Open sky above an already walked stair does not discard its entrance.
                    join = previous.index(cells[0])
                    if unique.isdisjoint(previous[:join]):
                        dry_prefix = prefix[:join]
                        surface_entry = True
                        break
                elif (bridge is None and bridge_executor is not None and not surface_entry
                      and previous[-1][1] > cells[0][1] and _stair_edge(previous[-1], cells[0])
                      and unique.isdisjoint(previous)):
                    bridge = prefix, previous[-1]
            else:
                if bridge is not None and bridge_executor is not None:
                    prefix, tail = bridge
                    try:
                        verified = _dry_reentry_cells(bridge_executor, tail, cells[:1])
                    except ApiError as err:
                        if err.kind == FATAL:
                            raise
                        verified = False
                    if scope != state.world_scope() or state.st.get("alive") is False:
                        return None
                    if verified:
                        dry_prefix = prefix
                        surface_entry = True
                        card_hit("C-463", "重新核验缺失一级的干燥阶梯并接回地表井口")
    drop = (dry_prefix[0] if dry_prefix else route[0])[1] - route[-1][1]
    reusable = dry_descent and surface_entry and drop > 0
    if not reusable and (reusable_only or (not allow_shallow and drop <= min_drop)):
        return None
    if log is None:
        log = MINE_TRAILS[state] = _TrailLog(scope)
    if reusable:
        if dry_prefix:
            route[:0] = dry_prefix
        for previous in reversed(log.trails):
            if not previous.dry_reentry or previous.resume_after > now:
                continue
            if all(block_cell(a) == block_cell(b) for a, b in zip(previous.waypoints, route)):
                if len(previous.waypoints) >= len(route) and previous.return_end is not None:
                    return route
                if len(previous.waypoints) <= len(route):
                    log.trails.remove(previous)
                    break
        # The promoted route supersedes any live escape prefix it fully covers.
        for previous in tuple(log.trails):
            if (not previous.dry_reentry and not previous.shelter and previous.return_end == -1
                    and len(previous.waypoints) <= len(route)
                    and all(block_cell(a) == block_cell(b) for a, b in zip(previous.waypoints, route))):
                log.trails.remove(previous)
        target = memo_for(state).nearest_iron_for_mine_tail(route[-1], dimension=scope[0], radius=_IRON_TAIL_RADIUS)
        log.trails.append(_MineTrail(route, now, dry_reentry=True, ore_target=target[0] if target else None))
    elif joined_tail is not None and not joined_tail.dry_reentry:
        joined_tail.waypoints.extend(route[1:])
        joined_tail.recorded_at = now
    else:
        if joined_tail is not None:
            # Keep the dry iron route independent of a diamond branch at its tail.
            route[:0] = joined_tail.waypoints[:-1]
        elif joined_prefix:
            route[:0] = joined_prefix
        log.trails.append(_MineTrail(route, now, shelter=shelter))
    same_kind = [trail for trail in log.trails if trail.shelter == shelter]
    if len(same_kind) > 6:
        # Short underground work must not evict the only known route to daylight.
        evicted = same_kind[0] if shelter else next((t for t in same_kind[:-1] if not t.dry_reentry), same_kind[0])
        log.trails.remove(evicted)
    return route if reusable else None


def rebase_mine_trails_at_exit(state: State, exit_cell: Cell) -> None:
    """Drop obsolete higher approaches only where the verified exit joins the actual trail."""
    if (log := _trail_log(state)) is None:
        return
    for i in range(len(log.trails) - 1, -1, -1):
        trail = log.trails[i]
        if trail.waypoints[0][1] <= exit_cell[1]:
            continue
        start = next((j for j, wp in enumerate(trail.waypoints) if block_cell(wp) == exit_cell), None)
        if not start:
            continue
        if start == len(trail.waypoints) - 1:
            del log.trails[i]
        else:
            del trail.waypoints[:start]
            if (end := trail.return_end) is not None and end != -1:
                trail.return_end = end - start if end > start else None
        card_hit("C-480", "用已确认的低处露天出口截断旧矿道高入口")


def continuing_dry_descent(state: State, cell: Cell, *, other_than: Cell) -> bool:
    log = _trail_log(state)
    return log is not None and any(
        trail.dry_reentry and block_cell(trail.waypoints[0]) not in (cell, other_than)
        and any(block_cell(wp) == cell for wp in trail.waypoints)
        for trail in log.trails
    )


def recorded_mine_waypoints(state: State, *, shelter: bool = False) -> Iterator[Sequence[Sequence[float]]]:
    """Same-session main mining routes, or return routes under an emergency shelter."""
    if (log := _trail_log(state)) is not None:
        for trail in log.trails:
            if trail.shelter == shelter:
                yield trail.waypoints


def recorded_dry_surface_entry(state: State, entry: Cell) -> bool:
    log = _trail_log(state)
    return log is not None and any(
        trail.dry_reentry and block_cell(trail.waypoints[0]) == entry for trail in log.trails
    )


def death_mine_route(state: State, pos: Sequence[float], dim: str) -> tuple[Cell, ...]:
    """Snapshot a walked entrance-to-death route before the old life is retired."""
    log = MINE_TRAILS.get(state)
    current_dim, death_epoch, dimension_epoch = state.world_scope()
    if (log is None or log.scope[0] != dim or death_epoch - log.scope[1] not in (0, 1)
            or dimension_epoch - log.scope[2] != int(current_dim != dim)):
        return ()
    here = block_cell(pos)
    shaft = memo_for(state).get_mine_shaft(dimension=dim)
    entry = block_cell(shaft["entry"]) if shaft else None
    for trail in reversed(log.trails):
        if trail.shelter or trail.return_end != -1:
            continue
        cells = tuple(map(block_cell, trail.waypoints))
        if not trail.dry_reentry and cells[0] != entry:
            continue
        if here in cells[1:]:
            route = cells[:cells.index(here) + 1]
            if len(set(route)) == len(route) and all(_stair_edge(a, b) for a, b in zip(route, route[1:])):
                return route
    return ()


def recorded_workings(state: State, pos: Sequence[float]) -> Sequence[Cell]:
    """Return the recorded shaft containing this tread, not a nearby or deeper guess."""
    here = block_cell(pos)
    for trail in recorded_mine_waypoints(state):
        if here[1] < trail[0][1] and any(block_cell(wp) == here for wp in trail[1:]):
            return tuple(map(block_cell, trail))
    memo = memo_for(state)
    if shaft := memo.get_mine_shaft(dimension=state.world_scope()[0]):
        route = checkpoint_iron_route(shaft)
        if here in route[1:]:
            return route
        if here == block_cell(shaft["lowest_pos"]) and here[1] < shaft["entry"][1]:
            return (block_cell(shaft["entry"]), here)
    for segment in memo.mine_network(dimension=state.world_scope()[0]):
        route = tuple(block_cell(cell) for cell in segment.get("route", ()))
        if here in route[1:]:
            return route
    return ()


def redirect_directions(
    route: Sequence[Cell], here: Cell, heading: tuple[int, int], attempt: int,
) -> tuple[tuple[int, int], ...]:
    """Try the two orthogonal directions first, starting on the other side at retry four."""
    try:
        i = route.index(here)
    except ValueError:
        i = 0
    if i:
        x, _, z = route[i - 1]
        incoming = (here[0] - x, here[2] - z)
        if incoming in CARDINALS:
            heading = incoming
    dx, dz = heading if heading in CARDINALS else CARDINALS[0]
    side = (-dz, dx) if attempt == 3 else (dz, -dx)
    return side, (-side[0], -side[1]), (-dx, -dz), (dx, dz)


def _retire_return_trail(state: State, trail: _MineTrail, *, reason: str) -> None:
    # An uphill shortcut can stall even though the individual steps remain dry downhill.
    if trail.dry_reentry:
        trail.return_end = None
    else:
        invalidate_mine_trails(state, reason=reason, trail=trail)


def _local_waypoint(cur: Sequence[float], wp: Sequence[float]) -> bool:
    return cur[1] - wp[1] <= 8.0 and math.hypot(cur[0] - wp[0], cur[2] - wp[2]) <= 24.0


def _local_mine_trails(state: State, cur: Sequence[float]) -> Sequence[_MineTrail]:
    log = _trail_log(state)
    if log is None:
        return ()
    for trail in reversed(log.trails):
        if trail.return_end is not None and not _local_waypoint(cur, trail.waypoints[trail.return_end]):
            _retire_return_trail(state, trail, reason="trail_tail_out_of_range")
    return [trail for trail in log.trails if trail.return_end is not None]


def _entry_cooling(state: State, entry: Sequence[float]) -> bool:
    log = _trail_log(state)
    until = None if log is None else log.cooldowns.get(block_cell(entry))
    return until is not None and until > monotonic()


def _return_trail(state: State, cur: Sequence[float]) -> _MineTrail | None:
    local = _local_mine_trails(state, cur)
    if (shelter := state.get_sealed_shelter()) is not None and shelter.get("pos") and shelter.get("cap"):
        root, here = block_cell(shelter["pos"]), block_cell(cur)
        if here != root:
            for trail in reversed(local):
                if (trail.shelter and trail.return_end == -1 and block_cell(trail.waypoints[0]) == root
                        and any(block_cell(wp) == here for wp in trail.waypoints[1:])
                        and not _entry_cooling(state, trail.waypoints[0])):
                    return trail
    for trail in reversed(local):
        entry = trail.waypoints[0]
        if not trail.shelter and entry[1] > cur[1] + 2.0 and not _entry_cooling(state, entry):
            return trail
    return None


def has_return_mine_trail(state: State, cur: Sequence[float]) -> bool:
    return _return_trail(state, cur) is not None


def _is_preemption(err: BaseException) -> bool:
    return isinstance(err, EnvBlocked) or failure(err)[0] == "interrupted" or "抢占" in str(err)


def _bounded_move_to(ex: Executor, pos: Sequence[float | int], *, rng: float = 2, timeout: float = 30.0) -> dict:
    dest = list(pos)
    try:
        return ex.move_to(pos=dest, rng=rng, timeout=timeout, retries=0)
    except TypeError:
        return ex.move_to(pos=dest, rng=rng)


def _cur_status(ex: Executor, state: State) -> tuple[dict[str, Any], list[float], str]:
    st = state.refresh_status(ex.client, max_age_s=0) or {}
    return st, list(st.get("pos") or state.pos), bare(st.get("dimension")).strip().lower() or "overworld"


def _probe_name(ex: Executor, pos: Sequence[int], *, force: bool = False, snapshot=None) -> str:
    if has_mining_view(ex):
        return mining_name(ex, pos, force=force, snapshot=snapshot)
    try:
        blk = get_block_snapshot(ex.client, list(pos), force=force)
        return bare(blk.get("name"))
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return ""
        raise


def _reference_surface_y(state: State, dim: str, trail: _MineTrail | None = None) -> Optional[float]:
    memo = memo_for(state)
    anchors: list[Sequence[float]] = []
    shaft = memo.get_mine_shaft(dimension=dim)
    if isinstance(shaft, Mapping) and isinstance(shaft.get("entry"), (list, tuple)) and len(shaft["entry"]) >= 3:
        return float(shaft["entry"][1])
    camp = memo.get_camp(dimension=dim)
    if isinstance(camp, Mapping):
        anchors.extend(camp[k] for k in ("pos", "crafting_table", "mine_entry")
                       if isinstance(camp.get(k), (list, tuple)) and len(camp[k]) >= 3)
    spawn = memo.get_spawn(dimension=dim)
    if isinstance(spawn, (list, tuple)) and len(spawn) >= 3:
        anchors.append(spawn)
    if trail is not None and not trail.shelter:
        anchors.append(trail.waypoints[0])
    x, _, z = state.pos
    nearby = {block_cell(p): float(p[1]) for p in anchors
              if math.hypot(x - p[0], z - p[2]) <= _SURFACE_ANCHOR_RADIUS}
    return median(nearby.values()) if nearby else None


def _ceiling_cells(cx: int, cy: int, cz: int) -> list[Cell]:
    return [(cx, cy + dy, cz) for dy in range(2, 21)]


def _section_ceiling_names(ex: Executor, cells: Iterable[Cell], *, opaque_roof: bool = False) -> dict[Cell, str]:
    st = getattr(getattr(ex, "state", None), "st", None)
    dim = (st.get("dimension") or "overworld") if isinstance(st, Mapping) else None
    return ex.client.terrain_view.prefetch_names(cells, dimension=dim, opaque=opaque_roof)


def _match_ceiling_names(names: Iterable[str], matches: Callable[[str], bool]) -> bool | None:
    complete = True
    for name in names:
        if not name or name in ("occluded", "unknown"):
            complete = False
        elif matches(name):
            return True
    return False if complete else None


def _ceiling_has(
    ex: Executor, cells: Sequence[Cell], matches: Callable[[str], bool], *,
    visible: Mapping[Cell, str] | None = None, opaque_roof: bool = False,
) -> bool | None:
    """Find a witness; absence is conclusive only for a fully identified column."""
    if visible is None and has_mining_view(ex):
        visible = _section_ceiling_names(ex, cells, opaque_roof=opaque_roof)
    if visible is not None:
        if any(matches(visible[c]) for c in cells if c in visible):
            if any(c not in visible for c in cells):
                card_hit("C-749", "区块段已足以判断顶板，跳过该列缺失格的逐格读取")
            return True
        missing = [c for c in cells if c not in visible]
    elif has_batch_get_blocks(ex.client):
        missing = cells
    else:
        return _match_ceiling_names((_probe_name(ex, c) for c in cells), matches)

    complete = True
    for lo in range(0, len(missing), _CEILING_POINT_BATCH):
        hi = lo + _CEILING_POINT_BATCH
        names = mining_names(ex, missing[lo:hi], snapshot={})
        result = _match_ceiling_names(names.values(), matches)
        if result is True:
            if hi < len(missing):
                card_hit("C-749", "顶板逐格复核已得到结论，跳过更高层")
            return True
        if result is None:
            complete = False
    return False if complete else None


def _blocks_open_ceiling(name: str) -> bool:
    return not is_clear_space(name) and not name.endswith(("_leaves", "_log"))


def _has_solid_mine_ceiling(ex: Executor, pos: Sequence[float | int]) -> bool:
    # Masked solids count here only; natural roof and open sky still require exact names.
    return _ceiling_has(ex, _ceiling_cells(*block_cell(pos)), _blocks_open_ceiling, opaque_roof=True) is True

def _has_broad_natural_ceiling(ex: Executor, cell: Cell) -> bool | None:
    cx, cy, cz = cell
    columns = [_ceiling_cells(cx + dx, cy, cz + dz) for dx, dz in _CEILING_SIDES]
    visible = _section_ceiling_names(ex, chain.from_iterable(columns)) if has_mining_view(ex) else None
    complete = True
    for column in columns:
        result = _ceiling_has(ex, column, _NATURAL_MINE_CEILING.__contains__, visible=visible)
        if result is False:
            return False
        if result is None:
            complete = False
    return True if complete else None


def _natural_mine_roof(ex: Executor, pos: Sequence[float]) -> bool | None:
    cell = block_cell(pos)
    center = _ceiling_has(ex, _ceiling_cells(*cell), _NATURAL_MINE_CEILING.__contains__)
    if center is not True or pos[1] <= 56.0:
        return center
    # 高处的单列岩土可能是悬檐；四侧也要有天然顶板的正证据。
    return _has_broad_natural_ceiling(ex, cell)


def observed_missing_mine_roof(state: State, pos: Sequence[float]) -> bool:
    """Veto a known open overhead column at dispatch without falling back to point reads."""
    if (view := state.terrain_view) is None:
        return False
    cells = _ceiling_cells(*block_cell(pos))
    names = view.prefetch_names(cells, dimension="overworld")
    return _match_ceiling_names((names.get(c, "") for c in cells), _NATURAL_MINE_CEILING.__contains__) is False


def record_scout_mine_return(
    ex: Executor, state: State, pos: Sequence[float], *, scope: tuple[str, int, int], surfaced: bool,
) -> None:
    if scope != state.world_scope():
        return
    if surfaced:
        _SCOUT_MINE_ASCENTS.pop(state, None)
    else:
        _SCOUT_MINE_ASCENTS[state] = scope, block_cell(pos), ex.n_actions


def _mine_surface_site(state: State) -> tuple[tuple[str, int, int], Cell] | None:
    scope, st = state.world_scope(), state.st
    if scope[0] != "overworld" or not st.get("ready") or st.get("on_ground") is False or not _dry_stance(st):
        return None
    try:
        return scope, block_cell(st.get("pos"))
    except Replan:
        return None


def observe_pre_mine_surface(ex: Executor, state: State) -> bool | None:
    """Confirm surface for an otherwise dispatchable precautionary wood trip."""
    site = _mine_surface_site(state)
    if site is None:
        return None
    scope, cell = site
    if _SCOUT_MINE_ASCENTS.get(state) == (scope, cell, ex.n_actions):
        return False
    _SCOUT_MINE_ASCENTS.pop(state, None)
    try:
        roof = _natural_mine_roof(ex, cell)
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return None
    if roof is None or _mine_surface_site(state) != site:
        return None
    return not roof


def has_open_mine_ceiling(ex: Executor, pos: Sequence[float]) -> bool:
    """Require known clear skyward blocks; unloaded columns are not exit evidence."""
    return _ceiling_has(ex, _ceiling_cells(*block_cell(pos)), _blocks_open_ceiling) is False


def _surface_reached(
    ex: Executor, pos: Sequence[float], reference_y: float | None, *,
    min_target_y: float | None = None, shaft_entry: Sequence[int] | None = None,
) -> bool:
    if min_target_y is not None:
        return pos[1] >= min_target_y and not _has_solid_mine_ceiling(ex, pos)
    if reference_y is not None and pos[1] >= reference_y:
        return _ceiling_has(ex, _ceiling_cells(*block_cell(pos)), _NATURAL_MINE_CEILING.__contains__) is False
    if pos[1] < 60.0:
        # 井口寻路可落在相邻的低一级露天台阶，不必再翻山去营地。
        if shaft_entry is None:
            return False
        sx, sy, sz = shaft_entry
        if pos[1] < sy - 1.0 or math.hypot(pos[0] - sx - 0.5, pos[2] - sz - 0.5) > 2.0:
            return False
    return has_open_mine_ceiling(ex, pos)


def recorded_mine_descent(state: State, dim: str = "overworld") -> bool:
    """本号是否确实沿自己记录的矿梯/矿道下过井（下行至少两格）。

    只有走过下行矿道才谈得上「返表失镐」：新号出生在山脊、树下或自挖浅坑里，
    头顶也常有岩土，但那不是矿道，空手砍原木/挖泥土本来就被允许（C-1555）。
    """
    memo = memo_for(state)

    def descended(segment: Mapping) -> bool:
        try:
            return float(segment["entry"][1]) - float(segment.get("lowest_y", segment["entry"][1])) >= 2.0
        except (KeyError, IndexError, TypeError, ValueError):
            return False

    shaft = memo.get_mine_shaft(dimension=dim)
    if isinstance(shaft, Mapping) and descended(shaft):
        return True
    if any(descended(segment) for segment in memo.mine_network(dimension=dim)):
        return True
    return any(
        len(trail) >= 2 and float(trail[0][1]) - min(float(wp[1]) for wp in trail[1:]) >= 2.0
        for trail in recorded_mine_waypoints(state)
    )


def _local_surface_y(state: State, pos: Sequence[float]) -> float | None:
    """该处地表高度：先看井口/营地/出生点锚点，再用返表实测出口。"""
    from .surface_return import confirmed_surface

    ref = _reference_surface_y(state, "overworld", _return_trail(state, pos))
    if ref is not None:
        return ref
    surface = confirmed_surface(state)
    return float(surface[1]) if surface else None


def surface_depth(state: State, pos: Sequence[float], *, margin: float = 3.0) -> bool | None:
    """脚下 Y 相对该处地表：True 明显在地表以下，False 明显高于地表，None 同一高度带。

    同一高度带返回 None 而不是 False：出生点锚点可能就是登录时的坑口/矿口，
    与它齐平不等于回到了露天（C-1555 离线夹具与"登录已在洞里"都靠这条）。
    """
    ref = _local_surface_y(state, pos)
    if ref is None:
        return None
    if float(pos[1]) > ref + 1.0:
        return False
    if float(pos[1]) < ref - margin:
        return True
    return None


def mine_exit_block_applies(ex: Executor, state: State) -> bool:
    """「返表失镐」只在真下过井、且人还埋在地表以下、头顶有实心方块时成立。

    深层（Y<56）不看顶板读数；地表高度未知（开局心跳前、没有锚点的离线夹具）
    沿用顶板判断，不改变既有返表补镐契约。
    """
    if state.world_scope()[0] != "overworld":
        return False
    st = state.st if isinstance(state.st, Mapping) else {}
    pos = st.get("pos") or state.pos
    if not (isinstance(pos, (list, tuple)) and len(pos) >= 3):
        return False
    depth = surface_depth(state, pos)
    if depth is False:
        return False  # 明确在地表以上（山上、树下、浅坑）：不拦空手砍树/挖土。
    if float(pos[1]) < 56.0:
        return True  # 深层必在地表以下；顶板读数在夹具/未加载区块里不可靠。
    if depth is True and not recorded_mine_descent(state):
        return False  # 从没走过下行矿道：自然坑洞不是"返表"。
    try:
        return _has_solid_mine_ceiling(ex, pos)
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return False  # 读不到顶板就不拦人：地表作业优先，宁可少拦。


def is_underground_in_mine(ex: Executor, state: State) -> bool:
    """以已知避难所、矿道记录和头顶岩土区分地下矿道与地表。"""
    from .home_room import active_home
    from .surface_return import confirmed_surface

    st = state.st if isinstance(state.st, Mapping) and state.st.get("pos") is not None else state.refresh_status(ex.client, max_age_s=0)
    if not isinstance(st, Mapping) or st.get("alive") is False or state.world_scope()[0] != "overworld":
        return False
    pos = st.get("pos") or state.pos
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return False
    if state.is_in_sealed_shelter():
        return False
    if (room := active_home(state, st)) is not None and room.contains(pos):
        return False
    cell = block_cell(pos)
    cx, cy, cz = cell
    surface = confirmed_surface(state) if _safe_pick_stance(st) and not st.get("dimension_changing") else None
    if surface == cell:
        card_hit("C-480", "地表技能沿用返表实测出口，跳过地下判定")
        return False
    memo = memo_for(state)
    camp = memo.get_camp(dimension="overworld")
    if camp and camp["shelter_tier"] >= 1:
        sx, sy, sz = camp["pos"]
        # 避难所蓝图的 5×5 屋檐下两格；不能把同一列更深的矿道也排除掉。
        if sy <= cy <= sy + 1 and max(abs(cx - sx), abs(cz - sz)) <= 2:
            return False

    if is_in_known_mine(state, pos):
        near_exit = False
        if surface is not None:
            sx, sy, sz = surface
            near_exit = cy >= sy - 3 and max(abs(cx - sx), abs(cz - sz)) <= 4
        if near_exit or surface_depth(state, pos) is False:
            try:
                if has_open_mine_ceiling(ex, pos):
                    if near_exit:
                        card_hit("C-480", "出口邻坡复核露天，跳过旧矿道判定")
                    else:
                        card_hit("C-1605", "露天旧矿道格复核非井下")
                    return False
            except ApiError as exc:
                if exc.kind == FATAL:
                    raise
        return True
    if _natural_mine_roof(ex, pos) is not True:
        return False
    depth = surface_depth(state, pos)
    if depth is not False:
        return True
    # C-1555：出生/行走在山脊悬檐下的新号会被这一列岩土骗成「井下矿道」，
    # 随后返表补镐把它锁在地表。没有下行记录且不低于该处地表时，就是地表。
    card_hit("C-1555", "高处无下行记录的岩土悬檐不再判成井下矿道")
    return False


def is_in_known_mine(
    state: State, pos: Sequence[float], *, recorded_only: bool = False, require_record: bool = False,
) -> bool:
    """试算落点不裁剪返程记录；require_record 要求主世界站位实际属于已知矿道。"""
    if require_record and state.world_scope()[0] != "overworld":
        return False
    cx, cy, cz = block_cell(pos)
    memo = memo_for(state)

    # 井口和附近露天区域不能仅因存在一条旧矿道记录而被判成地下。
    shaft = memo.get_mine_shaft(dimension="overworld")
    if shaft:
        sx, sy, sz = shaft["entry"]
        hx, hz = shaft["heading"]
        depth = sy - cy
        if require_record:
            here = (cx, cy, cz)
            if shaft["lowest_y"] <= cy < sy and (
                here == block_cell(shaft["lowest_pos"]) or any(block_cell(pt) == here for pt in shaft.get("route", ()))
            ):
                return True
        else:
            route = shaft.get("route")
            if route and cy < sy and [cx, cy, cz] in route:
                if not recorded_only and (cx, cz) != (sx + depth * hx, sz + depth * hz) and [cx, cy, cz] != shaft["lowest_pos"]:
                    card_hit("C-646", "通过走过的矿梯转折识别原判定未覆盖的自家矿道")
                return True
            if (not recorded_only or not route) and shaft["lowest_y"] <= cy < sy and (
                (cx, cz) == (sx + depth * hx, sz + depth * hz) or [cx, cy, cz] == shaft["lowest_pos"]
            ):
                return True
    if state.world_scope()[0] == "overworld" and memo.mine_tread_recorded(pos, dimension="overworld"):
        return True
    if not (recorded_only or require_record):
        _local_mine_trails(state, pos)  # Retire out-of-range return trails without discarding dry reentry routes.
    if any((shelter or pos[1] < trail[0][1]) and any(block_cell(pt) == (cx, cy, cz) for pt in trail[1:])
           for shelter in (False, True) for trail in recorded_mine_waypoints(state, shelter=shelter)):
        return True

    py = float(pos[1])
    if not (recorded_only or require_record) and py <= 56.0:
        ref_y = _reference_surface_y(state, "overworld", _return_trail(state, pos))
        if ref_y is not None and py <= ref_y - 8.0:
            return True
    return False


def _shaft_return_waypoints(cur: Sequence[float], entry: Sequence[float]) -> list[list[float]]:
    """沿矿井起止点构造分段上升路点，避免深井跨 30+ 格一次寻路超时或 path_not_found。"""
    dest = [float(entry[0]) + (0.5 if float(entry[0]).is_integer() else 0.0),
            float(entry[1]),
            float(entry[2]) + (0.5 if float(entry[2]).is_integer() else 0.0)]
    dist = math.dist(cur, entry)
    if dist <= 18.0:
        return [dest]
    segs = max(2, min(5, int(math.ceil(dist / 12.0))))
    return [[round(float(cur[i]) + (dest[i] - float(cur[i])) * (k / segs), 2) for i in range(3)]
            for k in range(1, segs + 1)]


def _dry_block(block: Mapping[str, Any]) -> bool:
    return bool(block.get("name")) and not matches_fluid(block)


def _dry_stance(st: Mapping[str, Any]) -> bool:
    return st.get("alive") is not False and not any(st.get(f) for f in ("in_water", "submerged", "in_lava"))


class MineTrailResume(NamedTuple):
    status: dict
    target: Cell | None
    route: Sequence[Cell]
    blocked_tail: Sequence[Cell] = ()


class IronMineRouteMiss(Replan):
    """An exact shaft failed after moving; the caller must check where it landed."""


def checkpoint_iron_route(shaft: Mapping[str, Any]) -> list[Cell]:
    from .mine_shaft import saved_shaft_route

    entry, bottom = block_cell(shaft["entry"]), block_cell(shaft["lowest_pos"])
    if shaft.get("route"):
        route = saved_shaft_route(shaft)
        return route if route and route[-1] == bottom else []
    x, y, z = entry
    dx, dz = shaft["heading"]
    depth = y - bottom[1]
    # Legacy checkpoints lack turns: only infer a straight tread per level, within world height.
    if not (0 < depth < 384 and (dx, dz) in CARDINALS
            and (x + dx * depth, z + dz * depth) == (bottom[0], bottom[2])):
        return []
    return [(x + dx * i, y - i, z + dz * i) for i in range(depth + 1)]


def _iron_stair_runs(route: Sequence[Cell], start: int, stop: int) -> Iterator[tuple[int, int]]:
    while start < stop:
        dx, dy, dz = (b - a for a, b in zip(route[start], route[start + 1]))
        end = start + 1
        while end < min(stop, start + _IRON_REENTRY_HOP):
            x, y, z = route[end]
            if route[end + 1] != (x + dx, y + dy, z + dz):
                break
            end += 1
        yield start, end
        start = end


def iron_reentry_stance_safe(st: dict) -> bool:
    hostile = st.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, Mapping) else None
    return (st.get("pos") is not None and st.get("ready") is not False and st.get("alive") is not False
            and st.get("on_ground") is True
            and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
            and (not hostile or (isinstance(dist, (int, float)) and math.isfinite(dist) and dist > 8)))


def _reentry_cells_dry(ex: Executor, entry: Cell, steps: Sequence[Cell]) -> bool | None:
    """Distinguish an observed obstruction from missing block observations."""
    columns = [(entry, (0, 1))]
    previous_y = entry[1]
    for cell in steps:
        columns.append((cell, (0, 1, 2) if cell[1] < previous_y else (0, 1)))
        previous_y = cell[1]
    cells = [(x, y + dy, z) for (x, y, z), offsets in columns for dy in (-1, *offsets)]
    blocks = mining_blocks(ex, cells, force=True)
    complete = True
    for (x, y, z), offsets in columns:
        for dy in (-1, *offsets):
            block = blocks.get((x, y + dy, z), {})
            name = bare(block.get("name"))
            if name in ("", "occluded"):
                complete = False
                continue
            if matches_fluid(block):
                return False
            if dy == -1:
                if name not in SOLID_SUPPORT:
                    return False
            elif name not in _IRON_REENTRY_AIR and not (
                (x, y, z) == entry and name != "void_air" and is_clear_space(block)
            ):
                return False
    return True if complete else None


def _dry_reentry_cells(ex: Executor, entry: Cell, steps: Sequence[Cell]) -> bool:
    return _reentry_cells_dry(ex, entry, steps) is True


def resume_iron_mine_trail(
    ex: Executor, state: State, status: dict, *,
    excluded: Collection[Cell], flooded_chunks: Collection[tuple[int, int]],
    exhausted_shafts: Collection[tuple[int, int]], ore_walk_radius: float = 0.0,
    shaft: tuple[Cell, Cell] | None = None,
    excluded_entry: Cell | None = None,
    allow_branch: bool = False,
) -> Generator[dict, None, MineTrailResume | None]:
    """Recheck a dry route to known ore or an exact (entry, bottom) pair."""
    from .mine_shaft import shaft_entry_cooling

    log = _trail_log(state)
    if not iron_reentry_stance_safe(status) or state.is_in_sealed_shelter():
        return None
    if log is None and shaft is None:
        return None
    cur: Point3 = tuple(status["pos"])
    scope, epoch = state.world_scope(), ex._preempt_epoch
    dim = scope[0]
    if shaft is not None and shaft_entry_cooling(state, shaft[0], dimension=dim):
        return None  # Also covers routes rebuilt from a checkpoint without a live trail.
    memo = memo_for(state)
    now = monotonic()
    best = None
    trail = None
    matched = False
    trails = log.trails if log is not None else ()
    for candidate in trails if shaft is None else reversed(trails):
        if not candidate.dry_reentry:
            continue
        entry, tail = candidate.waypoints[0], candidate.waypoints[-1]
        if shaft is not None:
            if (block_cell(entry), block_cell(tail)) != shaft:
                continue
            matched = True
        if excluded_entry == block_cell(entry):
            card_hit("C-463", "恢复会话内铁矿轨迹时跳过冷却中的旧井口")
            continue
        entry_dist = math.dist(cur, entry)
        if (candidate.resume_after > now or (shaft is None and entry_dist > _IRON_REENTRY_RADIUS)
                or is_hop_cluster_blocked(state, entry, dimension=dim)
                or any((x // 16, z // 16) in flooded_chunks for x, _, z in map(block_cell, candidate.waypoints))):
            continue
        ore = None
        if shaft is None:
            ore = memo.nearest_iron_for_mine_tail(tail, dimension=dim, radius=_IRON_TAIL_RADIUS,
                                                 excluded=excluded, reopen_from=cur, min_gain=_IRON_TAIL_GAIN)
            candidate.ore_target = ore[0] if ore else None
            if ore is None:
                continue
        tail_cell = block_cell(tail)
        x, _, z = tail_cell
        if (x // 16, z // 16) in exhausted_shafts:
            if ore is not None and (
                shaft_entry_cooling(state, entry, dimension=dim)
                or voxel_cache_for(state).is_unreachable("smelt_iron", ore[0], dimension=dim, stance_cell=tail_cell)
            ):
                card_hit("C-784", "跳过井底干路实走失败后仍在冷却的旧井或矿点")
                continue
            if ore is None or not can_walk_dry_ore_route(
                ex, tail, ore[0], reach=DIG_EYE_REACH, max_radius=ore_walk_radius,
            ):
                card_hit("C-500", "候选旧井井底区块已耗尽，且无可直接采到的铁矿，跳过下井")
                continue
        elif shaft is None and shaft_entry_cooling(state, entry, dimension=dim):
            card_hit("C-874", "露铁轨迹跳过仍在冷却的井口")
            continue
        if ore is None:
            trail = candidate
            break
        if best is None or (ore[1], entry_dist) < best:
            best, trail = (ore[1], entry_dist), candidate
    if trail is not None:
        return (yield from _follow_iron_mine_trail(
            ex, state, status, trail, shaft, flooded_chunks, scope, epoch, allow_branch=allow_branch,
        ))
    if shaft is None or matched:  # A persisted route must not bypass the live route's cooldown.
        return None
    if log is not None and log.checkpoint_resume_after.get(shaft, 0.0) > now:
        return None
    primary = memo.get_mine_shaft(dimension=dim)
    if primary is None or (block_cell(primary["entry"]), block_cell(primary["lowest_pos"])) != shaft:
        return None
    entry, bottom = shaft
    route = checkpoint_iron_route(primary)
    if (not route or entry == excluded_entry or is_hop_cluster_blocked(state, entry, dimension=dim)
            or (bottom[0] // 16, bottom[2] // 16) in exhausted_shafts
            or any((x // 16, z // 16) in flooded_chunks for x, _, z in route)):
        return None
    waypoints = [(x + 0.5, float(y), z + 0.5) for x, y, z in route]
    trail = _MineTrail(waypoints, now, return_end=None)
    try:
        return (yield from _follow_iron_mine_trail(
            ex, state, status, trail, shaft, flooded_chunks, scope, epoch,
            recovered_route=route, allow_branch=allow_branch,
        ))
    finally:
        # Only expose the prefix actually verified and reached, never a guessed or blocked tail.
        if trail.return_end is not None and trail.return_end > 0 and record_mine_trail(
            state, waypoints[:trail.return_end + 1], scope=scope, dry_descent=True, surface_entry=True,
        ):
            card_hit("C-540", "重启后从主井档案核验并恢复已到达的干燥矿梯")


def _follow_iron_mine_trail(
    ex: Executor, state: State, status: dict, trail: _MineTrail, shaft: tuple[Cell, Cell] | None,
    flooded_chunks: Collection[tuple[int, int]], scope: tuple[str, int, int], epoch: int, *,
    recovered_route: Sequence[Cell] = (),
    allow_branch: bool = False,
) -> Generator[dict, None, MineTrailResume | None]:
    from .mine_shaft import cool_shaft_entry

    cur: Point3 = tuple(status["pos"])
    cur_cell = block_cell(cur)
    dim = scope[0]

    target = trail.ore_target if shaft is None else None
    if shaft is None and (target is None or is_underground_in_mine(ex, state)):
        return None
    ores = CATEGORY_BLOCKS["iron_ore"]
    if target is not None:
        name = _probe_name(ex, target, force=True)
        if name and name not in ores:
            memo_for(state).mark_depleted(target, dimension=dim, category="iron_ore")
            return None

    def check_context() -> None:
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("沿旧铁矿阶梯下井期间角色状态变化或安全抢占")

    def checked_status() -> dict:
        after = state.refresh_status(ex.client, max_age_s=0)
        check_context()
        if after.get("on_ground") is False and _dry_stance(after):
            after = settle_local_status(ex, state)
        check_context()
        if not iron_reentry_stance_safe(after):
            trail.resume_after = monotonic() + _TRAIL_ENTRY_COOLDOWN_S
            if shaft is not None:
                cool_shaft_entry(state, route[0], dimension=dim)
            card_hit("C-847", "旧铁矿阶梯落脚不安全，冷却轨迹并暂避已知井口")
            raise Replan("沿旧铁矿阶梯下井未确认安全落脚")
        return after

    def route_miss(after: dict, pos: Cell) -> None:
        trail.resume_after = monotonic() + _TRAIL_ENTRY_COOLDOWN_S
        # Report displacement so the caller can keep underground failures from reopening a shaft.
        if block_cell(after["pos"]) == cur_cell:
            return None
        error = IronMineRouteMiss if shaft is not None else Replan
        raise error(f"旧铁矿阶梯到 {pos} 受阻，停止下降并重新规划")

    route = recovered_route or list(map(block_cell, trail.waypoints))

    def cool_blocked_entry() -> None:
        cool_shaft_entry(state, route[0], dimension=dim)
        card_hit("C-874", "首段铁矿阶梯受阻，在地表冷却井口并取消复走")

    def check_exit(index: int) -> bool:
        for begin, end in _iron_stair_runs(route, 0, index):
            dry = _dry_reentry_cells(ex, route[begin], route[begin + 1:end + 1])
            check_context()
            if not dry:
                return False
        return True

    def approach(index: int, *, short: bool = False) -> Generator[dict, None, dict | None]:
        def at_entry(st: dict) -> bool:
            if not iron_reentry_stance_safe(st) or block_cell(st["pos"]) != route[0]:
                return False
            if math.dist(st["pos"], trail.waypoints[0]) > 0.16:
                card_hit("C-1118", "已站稳在核验井口格内，不因偏离格心否决入井")
            return True

        wp = trail.waypoints[index]
        if short:
            move = move_segmented(ex, state, wp, rng=0, max_hop=_IRON_BOTTOM_APPROACH_RADIUS,
                                  hop_timeout=_TRAIL_MOVE_TIMEOUT_S, max_hops=1, grade=(-1, 1), shore_on_wet=False)
        else:
            if at_entry(state.st):
                after = checked_status()
                return after if block_cell(after["pos"]) == route[0] else route_miss(after, route[0])
            move = move_segmented(ex, state, wp, rng=0.4, shore_on_wet=shaft is None, reached=at_entry)
        try:
            for step in move:
                yield step
                check_context()
        except NavRouteBlocked:
            return route_miss(checked_status(), route[index])
        after = checked_status()
        if block_cell(after["pos"]) != route[index]:
            return route_miss(after, route[index])
        return after

    i = 0
    approach_entry = shaft is None
    if shaft is not None:
        bottom = route[-1]
        if cur_cell in route:
            i = route.index(cur_cell)
            status = checked_status()
            if block_cell(status["pos"]) != cur_cell:
                return route_miss(status, cur_cell)
            if recovered_route and not check_exit(i):
                return route_miss(status, cur_cell)
            if recovered_route:
                trail.return_end = i
        elif (abs(cur[1] - bottom[1]) <= 1
              and math.dist(cur, trail.waypoints[-1]) <= _IRON_BOTTOM_APPROACH_RADIUS):
            if (cur_cell[0] // 16, cur_cell[2] // 16) in flooded_chunks:
                return None
            dry = (not recovered_route or check_exit(len(route) - 1)) and _dry_reentry_cells(ex, bottom, ())
            check_context()
            if not dry:
                return route_miss(status, bottom)
            after = yield from approach(len(route) - 1, short=True)
            if after is None:
                return None
            status, i = after, len(route) - 1
        else:
            # Off-route underground, only the bounded leg beside the bottom is allowed.
            if math.dist(cur, trail.waypoints[0]) > _IRON_EXACT_ENTRY_RADIUS or is_underground_in_mine(ex, state):
                return None
            approach_entry = True

    unchecked_prefix = i if not recovered_route else 0
    for i, end in _iron_stair_runs(route, i, len(route) - 1):
        steps = route[i + 1:end + 1]
        dry = _reentry_cells_dry(ex, route[i], steps)
        check_context()
        if i == 0 and dry is False:
            return cool_blocked_entry()
        if dry is False and allow_branch:
            # A blocked tail is not a failed landing. Hand off only a verified route back.
            status = checked_status()
            if (block_cell(status["pos"]) == route[i] and _dry_reentry_cells(ex, route[i], ())
                    and check_exit(unchecked_prefix)):
                check_context()
                trail.resume_after = monotonic() + _TRAIL_ENTRY_COOLDOWN_S
                trail.return_end = i
                if not recovered_route:
                    record_mine_trail(
                        state, trail.waypoints[:i + 1], scope=scope, dry_descent=True, surface_entry=True,
                    )
                return MineTrailResume(status, None, route[:i + 1], route[i + 1:])
        if not dry:
            return route_miss(status, route[end])
        if i == 0 and approach_entry:
            after = yield from approach(0)
            if after is None:
                return None
            status = after
            dry = _dry_reentry_cells(ex, route[0], steps)
            check_context()
            if not dry:
                return cool_blocked_entry()
        trail.return_end = i
        wp = trail.waypoints[end]
        try:
            receipt = ex.move_to(pos=list(wp), rng=0.4, timeout=_TRAIL_MOVE_TIMEOUT_S, retries=0,
                                 stop_on=["hurt", "death"])
        except Replan as err:
            if _is_preemption(err):
                if "void_risk" in str(err):
                    now = monotonic()
                    trail.resume_after = now + _TRAIL_VOID_REENTRY_COOLDOWN_S
                    if recovered_route and shaft is not None and state.world_scope() == scope:
                        # The reconstructed trail is temporary; keep its cooldown without trusting its waypoints.
                        log = _trail_log(state)
                        if log is None:
                            log = MINE_TRAILS[state] = _TrailLog(scope)
                        log.checkpoint_resume_after = {
                            key: until for key, until in log.checkpoint_resume_after.items() if until > now
                        }
                        log.checkpoint_resume_after[shaft] = trail.resume_after
                    card_hit("C-752", "旧铁矿阶梯下行触发 void_risk，暂停复走 60 秒")
                raise
            code, _ = failure(err)
            if code not in _ROUTE_ERRS:
                raise
            check_context()
            trail.resume_after = monotonic() + _TRAIL_ENTRY_COOLDOWN_S
            yield rec("move_to", pos=list(wp), reason="resume_mine_trail", error_code=code)
            return route_miss(checked_status(), route[end])
        yield rec("move_to", receipt, pos=list(wp), reason="resume_mine_trail")
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("沿旧铁矿阶梯下井中断")
        status = checked_status()
        if block_cell(status["pos"]) != route[end] or receipt.get("partial"):
            return route_miss(status, route[end])
        if shaft is None or end < len(route) - 1:
            trail.return_end = end

    if shaft is not None:
        if block_cell(status["pos"]) != route[-1]:
            return route_miss(status, route[-1])
        dry = _dry_reentry_cells(ex, route[-1], ())
        check_context()
        if not dry:
            return route_miss(status, route[-1])
        trail.return_end = len(route) - 1
        if cur_cell == route[-1]:
            return MineTrailResume(status, None, route)
        card_hit("C-345", "沿原高海拔铁矿阶梯返回已确认的井底")
    else:
        if target is not None and (name := _probe_name(ex, target, force=True)) not in ores:
            if name:
                memo_for(state).mark_depleted(target, dimension=dim, category="iron_ore")
            trail.ore_target = None
        check_context()
    yield rec("iron_mine_resume", pos=list(status["pos"]), entry=route[0], target=target)
    check_context()
    return MineTrailResume(status, trail.ore_target if shaft is None else None, route)


def _climb_envelope(origin: Cell, floor: Cell) -> tuple[Cell, Cell, Cell]:
    x, y, z = floor
    # Keep feet before landing headroom so an unharvestable ore can veto the cut early.
    return (origin[0], y + 2, origin[2]), (x, y + 1, z), (x, y + 2, z)


def _climb_faces(cell: Cell) -> Generator[Cell, None, None]:
    x, y, z = cell
    for dx, dy, dz in _BLOCK_FACES:
        yield x + dx, y + dy, z + dz


def _plank_stock(state: State, *, include_inputs: bool = False) -> int:
    total = sum(state.count(item) for item in _PLANK_INPUTS)
    if include_inputs:
        total += sum(RECIPES[item].output * sum(state.count(n) for n in inputs)
                     for item, inputs in _PLANK_INPUTS.items())
    return total


def _make_local_planks(ex: Executor, state: State, needed: int) -> Generator[dict, None, None]:
    shortfall = needed - _plank_stock(state)
    for item, inputs in _PLANK_INPUTS.items():
        if shortfall <= 0:
            break
        output = RECIPES[item].output
        batches = min(sum(state.count(n) for n in inputs), math.ceil(shortfall / output))
        if batches:
            yield from craft_recipe(ex, state, item, goal_qty=state.count(item) + batches * output)
            shortfall -= batches * output


def _exit_conservation_pick(block: str, inv: Mapping[str, Any], *, minimum: int = 1) -> str | None:
    """Use a cheap pick for known stone-tier blocks only when there is a better pick to save."""
    if block not in _EXIT_CONSERVATION_BLOCKS:
        return None
    held = inv.get("held") or {}
    offhand_slot = (inv.get("offhand") or {}).get("slot")
    uses = {}
    has_better = False
    for stack in chain(inv.get("items") or (), (held,)):
        if not isinstance(stack, Mapping) or (stack is not held and offhand_slot is not None
                                              and stack.get("slot") == offhand_slot):
            continue
        name = bare(stack.get("name"))
        if name in IRON_OR_BETTER_PICK_ORDER:
            has_better |= stack_remaining_durability(stack) != 0
        elif name in ("copper_pickaxe", "stone_pickaxe"):
            left = stack_remaining_durability(stack) or 0
            uses[name] = min(left, uses.get(name, left))
    if not has_better:
        return None
    held_name = bare(held.get("name"))
    if held_name in uses:
        # §4.2 retains the held instance; otherwise the gateway may choose any same-name stack.
        uses[held_name] = stack_remaining_durability(held) or 0
    return next((name for name in ("copper_pickaxe", "stone_pickaxe") if uses.get(name, 0) >= minimum), None)


def _require_exit_dig_tool(result: dict, tool: str | None) -> None:
    if tool is not None and (actual := bare(result.get("tool"))) != tool:
        raise Replan(f"返表挖掘回执工具不符：预期 {tool}，实际 {actual or '未报告'}")


def _single_pick_left(state: State) -> int | None:
    pick = best_pickaxe(state)
    if pick is None or sum(state.count(name) for name in PICKAXE_ORDER) != 1:
        return None
    inv = state.inventory
    for entry in (inv.get("held"), inv.get("offhand"), *(inv.get("items") or ())):
        if isinstance(entry, Mapping) and bare(entry.get("name")) == pick:
            dur = entry.get("durability")
            if isinstance(dur, (list, tuple)) and len(dur) == 2 and type(dur[0]) is int:
                return dur[0]
    return None


def _worn_pick(state: State) -> bool:
    left = _single_pick_left(state)
    return left is not None and left <= _LOW_EXIT_PICK


def _plank_types(state: State) -> tuple[int, ...]:
    return tuple(state.count(plank) + RECIPES[plank].output * sum(state.count(n) for n in inputs)
                 for plank, inputs in _PLANK_INPUTS.items())


def _can_spend_planks(stock: tuple[int, ...], costs: tuple[int, ...]) -> bool:
    if not costs:
        return True
    need, *rest = costs
    # /craft chooses the wood type; the rest of the plan must work after any eligible choice.
    choices = tuple(i for i, count in enumerate(stock) if count >= need)
    return bool(choices) and all(
        _can_spend_planks(stock[:i] + (stock[i] - need,) + stock[i + 1:], tuple(rest)) for i in choices
    )


def _exit_recipe(state: State, ore: str = "") -> tuple[str | None, tuple[int, ...], bool, str]:
    allowed = required_picks_for_ore(ore) if ore else PICKAXE_ORDER
    if "stone_pickaxe" not in allowed:
        return None, (), False, "阶梯所需镐等级高于可就地补造的石镐"
    stone_tag, stone_needed = RECIPES["stone_pickaxe"].ingredients[0]
    stone = sum(state.count(n) for n in _ingredient_items(stone_tag)) >= stone_needed
    if not stone and "wooden_pickaxe" not in allowed:
        return None, (), False, "无足够石料造所需石镐（也缺更高等级的镐）"
    stock = _plank_types(state)
    # If both 2×2 recipes are available, §4.8 leaves the choice to the server.
    sticks = state.count("stick")
    stick_planks = sticks < 2 and (
        state.count("bamboo") < 2 * (2 - sticks) or any(n >= 2 for n in stock)
    )
    costs = ((2,) if stick_planks else ()) + (() if stone else (3,))
    if not _can_spend_planks(stock, costs):
        return None, (), False, "无足够木料造镐"
    can_supply = bool(state.count("crafting_table")) or _can_spend_planks(stock, (4, *costs))
    return ("stone_pickaxe" if stone else "wooden_pickaxe"), costs, can_supply, ""


def mine_pick_prep_unsafe(state: State) -> bool:
    """Mirror `recover_mine_prep_pick.check`'s safety gate for a prospective local craft."""
    st = state.st
    night = is_night_pickaxe_window(st)
    return bool(
        state.in_safe_mode
        or not safe_for_night_work(state, st, clear_dist=10.0 if night else 8.0, min_hp=14.0 if night else 0.0)
    )


def _mine_pick_prep_setup_ready(state: State, *, stone_plus: bool) -> bool:
    """Non-threat preconditions shared by the planning gate and the skill-side handback."""
    st = state.st
    pick = best_pickaxe(state)
    has_pick = pick in STONE_OR_BETTER_PICKS if stone_plus else pick is not None
    return not (
        state.world_scope()[0] != "overworld" or state.inventory_dirty or not st.get("pos")
        or has_pick or not _safe_pick_stance(st)
        or shelter_at_stance(state, st) is not None or not is_in_known_mine(state, st["pos"])
        or mine_exit_pick_recovery_cooling(state) or mine_exit_pick_backoff_remaining(state) > 0
    )


def mine_pick_prep_safety_blocked(state: State, *, stone_plus: bool = False) -> bool:
    """True when the stance would allow a local craft but the shared 8/10 m safety gate refuses it."""
    return _mine_pick_prep_setup_ready(state, stone_plus=stone_plus) and mine_pick_prep_unsafe(state)


def mine_pick_prep_item(state: State, *, stone_plus: bool = False) -> str | None:
    """Recipe inputs for restoring the requested mining capability in a known mine."""
    if not _mine_pick_prep_setup_ready(state, stone_plus=stone_plus):
        return None
    if mine_pick_prep_unsafe(state):
        card_hit("C-1539", "就地补镐门禁因安全模式/近敌/夜低血否决，交还返表或避险")
        card_hit("C-1543", "井下 8~10m 敌情或夜低血时就地补镐返回 None，规划不再派发必败 craft_gear")
        return None
    return _exit_recipe(state, ore="iron_ore" if stone_plus else "")[0]


def recover_mine_prep_pick(ex: Executor, state: State, *, stone_plus: bool = False) -> Generator[dict, None, bool]:
    """Reuse exit recovery's local worksite without starting a surface return."""
    start = state.st
    scope, hp, hurt_at = state.world_scope(), state.hp, state.last_hurt_at

    def check(st: dict) -> None:
        night = is_night_pickaxe_window(st)
        if (state.world_scope() != scope or st.get("server") != start.get("server")
                or state.in_safe_mode or state.hp < hp or state.last_hurt_at > hurt_at
                or not _safe_pick_stance(st) or shelter_at_stance(state, st) is not None
                or not safe_for_night_work(state, st, clear_dist=10.0 if night else 8.0, min_hp=14.0 if night else 0.0)):
            raise Replan("井下补镐时站位或安全状态变化")

    check(start)
    with closing(_recover_climb_pick(
        ex, state, ore="iron_ore" if stone_plus else "", allow_walk=not is_night_pickaxe_window(start), craft_spare=True,
    )) as recovery:
        for step in recovery:
            yield step
            st = state.refresh_status(ex.client, max_age_s=0)
            if step.get("op") == "move_to" and st.get("on_ground") is False and _dry_stance(st):
                card_hit("C-781", "井下步行寻台后短等落稳再复核站位")
                st = settle_local_status(ex, state)
            check(st)
    pick = best_pickaxe(state)
    return pick in STONE_OR_BETTER_PICKS if stone_plus else pick is not None


def _make_matching_planks(
    ex: Executor, state: State, needed: int, *, allow_slot_clear: bool = True,
    check_request: Callable[[], None] | None = None,
) -> Generator[dict, None, None]:
    if any(state.count(plank) >= needed for plank in _PLANK_INPUTS):
        return
    for plank, available in zip(_PLANK_INPUTS, _plank_types(state)):
        if available >= needed:
            yield from craft_recipe(
                ex, state, plank, goal_qty=needed, allow_slot_clear=allow_slot_clear, check_request=check_request,
            )
            return
    raise Replan(f"无同种木板 ×{needed}")


def _recover_climb_pick(
    ex: Executor, state: State, *, ore: str = "", replace_worn: bool = False, budget: _ExitWalkBudget | None = None,
    allow_walk: bool = True, craft_spare: bool = False,
) -> Generator[dict, None, _PickFailure | None]:
    """就地补能开路的镐；不递归返表，不借造台消耗最后的镐。"""
    from .workstations import TempStationUnavailable, temp_station, temp_station_site

    state.refresh_inventory(ex.client)
    if not replace_worn and (pickaxe_for_ore(state, ore) if ore else best_pickaxe(state)):
        return None
    if mine_exit_pick_recovery_cooling(state):
        return _PickFailure("本站位已交还退路规划，暂缓就地补镐")
    pick, costs, can_supply, reason = _exit_recipe(state, ore)
    if pick is None:
        return _PickFailure(reason)
    before = state.count(pick)
    if reason := craft_window_backoff_reason(state, pick):
        return _PickFailure(reason, transient=True)
    st, _, _ = _cur_status(ex, state)
    scope, connection, epoch = state.world_scope(), state.connection_epoch, ex._preempt_epoch
    table, st, reason = yield from _existing_local_crafting_table(ex, state, st, budget=budget, allow_walk=allow_walk)
    origin = block_cell(st.get("pos") or state.pos)

    class WorksiteChanged(Replan):
        pass

    def check_stance() -> None:
        now, cur, _ = _cur_status(ex, state)
        if (state.world_scope() != scope or state.connection_epoch != connection
                or ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent"):
            raise WorksiteChanged("井下补镐时会话变化或被安全层抢占")
        if not _safe_pick_stance(now) or block_cell(cur) != origin:
            raise WorksiteChanged("井下补镐时站位已变化，停止原地合成")

    craft_error = None

    def track_craft(flow: Generator[dict, None, None]) -> Generator[dict, None, None]:
        nonlocal craft_error
        try:
            yield from flow
        except Replan as err:
            craft_error = err
            raise

    def craft_pick(table: Cell) -> Generator[dict, None, None]:
        if state.count("stick") < 2:
            if costs and costs[0] == 2:
                yield from _make_matching_planks(ex, state, 2, check_request=check_stance)
            yield from craft_recipe(ex, state, "stick", goal_qty=2, check_request=check_stance)
        if pick == "wooden_pickaxe":
            yield from _make_matching_planks(ex, state, 3, check_request=check_stance)
        yield from craft_recipe(
            ex, state, pick, goal_qty=before + 1, table_pos=table, empty_retries=1, check_request=check_stance,
        )
        if (craft_spare and pick == "stone_pickaxe" and state.count(pick) < 2
                and (empty_slot_count(state) or 0) > 0 and state.count("cobblestone") >= 3):
            if state.count("stick") < 2 and any(state.count(plank) >= 2 for plank in _PLANK_INPUTS):
                yield from craft_recipe(
                    ex, state, "stick", goal_qty=2, empty_retries=0, allow_slot_clear=False,
                    check_request=check_stance,
                )
            if state.count("stick") >= 2 and (empty_slot_count(state) or 0) > 0:
                spare = yield from craft_recipe(
                    ex, state, pick, goal_qty=2, table_pos=table, guard_nonstackable_output=True,
                    check_request=check_stance,
                )
                if spare["gained"]:
                    card_hit("C-497", "井下同一工作台补造的备用石镐已入包")

    # Do not let siting for a replacement spend the worn pick it is intended to protect.
    excavate = best_pickaxe(state) is None

    def work() -> Generator[dict, None, None]:
        if table is not None:
            yield from track_craft(craft_pick(block_cell(table)))
        else:
            if not state.count("crafting_table"):
                yield from track_craft(_make_matching_planks(ex, state, 4, check_request=check_stance))
            yield from temp_station(
                ex, state, state.st, work=lambda cell: track_craft(craft_pick(cell)),
                reuse=False, excavate=excavate, check=check_stance,
            )

    check_stance()
    if table is None:
        if not can_supply:
            return _PickFailure(reason)
        if not state.count("crafting_table") and (reason := craft_window_backoff_reason(state, "crafting_table")):
            return _PickFailure(reason, transient=True)
        if temp_station_site(ex, state, state.st, excavate=excavate) is None:
            return _PickFailure("无可用工作台（放台空间不足）")
    try:
        with closing(work()) as flow:
            for action in flow:
                yield action
                check_stance()
    except TempStationUnavailable as err:
        return _PickFailure(str(err))
    except Replan as err:
        code, _ = failure(err)
        transient = (isinstance(err, CraftWindowFault) or code in ("replan", "window_timeout", "no_window")
                     or any(craft_window_backoff_reason(state, item) for item in (pick, "crafting_table")))
        if isinstance(err, WorksiteChanged) or _is_preemption(err) or (
            err is not craft_error and not isinstance(err, CraftWindowFault)
        ) or (
            not transient and code not in ("missing_ingredients", "need_crafting_table", "inventory_full", "no_recipe")
        ):
            raise
        return _PickFailure(str(err), transient)
    _PICK_WAITS.pop(state, None)
    return None


def _blocked_without_pick(reason: str) -> EnvBlocked:
    return EnvBlocked(
        f"返表失镐：{reason}，不可徒手或持杂物凿石",
        missing_predicate="mine_exit_pickaxe",
        searched_volume="背包、16 格内工作台、近场放台位及返表台阶",
        wake_on="cell_or_inventory_changed",
    )


def _blocked_climb_pick(ex: Executor, state: State, reason: str) -> EnvBlocked:
    if best_pickaxe(state) is None:
        if not mine_exit_block_applies(ex, state):
            # C-1555：人在地表（山上、树下、浅坑）或从没下过井时，砍原木/挖泥土是合法的空手作业。
            card_hit("C-1555", "返表失镐范围外：未下过井或人已在地表，不拦空手作业")
            raise Replan(f"返表补镐不适用（未下过井或已在地表）：{reason}")
        return _blocked_without_pick(reason)
    return EnvBlocked(
        f"返表受阻：{reason}，不可用低级镐慢挖开路",
        missing_predicate="mine_exit_pickaxe",
        searched_volume="背包、16 格内工作台、近场放台位及返表台阶",
        wake_on="cell_or_inventory_changed",
    )


def mine_exit_pick_recovery_cooling(state: State) -> bool:
    sites = _PICK_SITE_COOLDOWNS.get(state)
    return bool(sites and monotonic() < sites.get((state.world_scope(), block_cell(state.pos)), 0.0))


def _release_pick_wait(state: State, scope: tuple[str, int, int], cell: Cell, now: float, reason: str) -> None:
    _PICK_WAITS.pop(state, None)
    sites = _PICK_SITE_COOLDOWNS.setdefault(state, {})
    for key, until in tuple(sites.items()):
        if key[0] != scope or now >= until:
            del sites[key]
    sites[scope, cell] = now + _EXIT_PICK_SITE_COOLDOWN_S
    card_hit("C-326", f"释放返表补镐等待并暂避当前格：{reason}")


def remember_mine_exit_block(state: State) -> _PickWait | None:
    if mine_exit_recovery_active(state):
        return _PICK_WAITS[state]
    if mine_exit_pick_recovery_cooling(state):
        return None
    wait = _PICK_WAITS[state] = _PickWait(state.world_scope(), monotonic(), block_cell(state.pos))
    return wait


def mine_exit_recovery_active(state: State, *, prune: bool = True) -> bool:
    wait = _PICK_WAITS.get(state)
    if wait is None:
        return False
    if wait.scope != state.world_scope() or state.is_in_sealed_shelter():
        if prune:
            _PICK_WAITS.pop(state, None)
        return False
    if not state.inventory_dirty:
        pick = pickaxe_for_ore(state, wait.ore) if wait.ore else best_pickaxe(state)
        if pick is not None and not _worn_pick(state):
            if prune:
                _PICK_WAITS.pop(state, None)
            return False
    if mine_exit_pick_recovery_cooling(state):
        return False
    now = monotonic()
    cell = block_cell(state.pos)
    moved = cell != wait.cell and _safe_pick_stance(state.st)
    if moved and prune:
        wait.cell, wait.last_progress_at = cell, now
    if not moved:
        cell = wait.cell
    deadline = now + _EXIT_PICK_WAIT_LIMIT_S if moved else wait.deadline
    reason = ""
    if now >= deadline:
        reason = "同站位返表等待已达 45 秒"
    elif wait.attempts.get(cell, 0) >= _EXIT_PICK_MAX_ATTEMPTS:
        reason = "同格补镐已失败 3 次"
    elif (wait.exhausted is not None and wait.exhausted.cell == cell
          and now >= wait.exhausted_at + _EXIT_PICK_RETRY_S
          and not (wait.exhausted_reason and wait.exhausted_reason.transient)):
        reason = "短等待结束，未发现可复试的合成故障"
    if reason:
        if prune:
            _release_pick_wait(state, wait.scope, cell, now, reason)
        return False
    return True


def _safe_pick_stance(st: Mapping[str, Any]) -> bool:
    return (_dry_stance(st) and st.get("ready") is not False and st.get("on_ground") is not False
            and not st.get("in_vehicle"))


def _exit_site(state: State, ore: str) -> _PickSite:
    pick, costs, table, _ = _exit_recipe(state, ore)
    return _PickSite(
        block_cell(state.pos), pick, costs, table, bool(state.count("crafting_table")),
        state.inventory.get("empty_slots") != 0, _safe_pick_stance(state.st),
    )


def mine_exit_pick_request(state: State) -> tuple[bool, str | None]:
    if not mine_exit_recovery_active(state) or state.inventory_dirty:
        return False, None
    wait = _PICK_WAITS[state]
    site = _exit_site(state, wait.ore)
    return site.safe and (site != wait.exhausted or monotonic() >= wait.exhausted_at + _EXIT_PICK_RETRY_S), site.item


def mine_exit_pick_backoff_remaining(state: State) -> float:
    wait = _PICK_WAITS.get(state)
    if wait is None or wait.exhausted is None or wait.exhausted.cell != block_cell(state.pos):
        return 0.0
    deadline = min(wait.exhausted_at + _EXIT_PICK_RETRY_S, wait.deadline)
    return max(0.0, deadline - monotonic())


def _exit_landing_candidates(state: State, stance: Cell) -> tuple[Cell, ...]:
    x, y, z = stance
    dim = state.world_scope()[0]
    memo = memo_for(state)
    anchors = {block_cell(wp) for waypoints in recorded_mine_waypoints(state) for wp in waypoints}
    if shaft := memo.get_mine_shaft(dimension=dim):
        sx, sy, sz = shaft["entry"]
        dx, dz = shaft["heading"]
        anchors.update((sx + (sy - h) * dx, h, sz + (sy - h) * dz)
                       for h in range(max(y, shaft["lowest_y"]), min(y + 6, sy) + 1))
    if camp := memo.get_camp(dimension=dim):
        anchors.add(block_cell(camp["pos"]))
    if spawn := memo.get_spawn(dimension=dim):
        anchors.add(block_cell(spawn))
    near = tuple((x + dx, y + dy, z + dz) for dy in (1, 0, -1) for dx, dz in CARDINALS)
    short = sorted((p for p in anchors if p[1] >= y and 0 < math.dist(stance, p) <= 8),
                   key=lambda p: (-p[1], math.dist(stance, p), p))
    return tuple(dict.fromkeys((*near[:4], *short, *near[4:])))


def _exit_landings(ex: Executor, state: State, stance: Cell, tried: set[Cell]) -> tuple[Cell, ...]:
    x, y, z = stance
    overhead = (x, y + 2, z)
    candidates = {}
    for cell in _exit_landing_candidates(state, stance):
        if cell in tried:
            continue
        px, py, pz = cell
        clearance = [cell, (px, py + 1, pz)]
        if abs(px - x) + abs(pz - z) == 1:
            if py == y + 1:
                clearance.append(overhead)
            elif py == y - 1:
                clearance.append((px, y + 1, pz))
        candidates[cell] = ((px, py - 1, pz), clearance)
    blocks = mining_blocks(ex, [p for floor, clear in candidates.values() for p in (floor, *clear)],
                           state=state, force=True)
    return tuple(cell for cell, (floor, clear) in candidates.items()
                 if _dry_block(blocks[floor]) and bare(blocks[floor].get("name")) in _VALID_TABLE_SUPPORTS
                 and all(_dry_block(blocks[p]) and is_clear_space(blocks[p]) for p in clear))


def _observe_pick_site(ex: Executor, state: State, site: _PickSite) -> _PickObservation:
    from .workstations import TEMP_STATION_PASSABLE, temp_station_site

    st = state.st
    tables = _nearby_exit_tables(ex) if site.item else ()
    reachable = frozenset(tuple(p) for p in tables if can_reach_block(
        ex, st, p, reach=TEMP_STATION_REACH, passable=TEMP_STATION_PASSABLE, reject_waterlogged=True,
    ))
    placement = None
    if site.item and site.can_supply_table:
        placement = temp_station_site(ex, state, st, excavate=best_pickaxe(state) is None)
    return _PickObservation(frozenset(map(tuple, tables)), reachable, placement,
                            _exit_landings(ex, state, site.cell, set()))


def observe_mine_exit_recovery(ex: Executor, state: State) -> None:
    """Permit early wake during the bounded wait only on verified worksite or route changes."""
    if not mine_exit_recovery_active(state):
        return
    wait = _PICK_WAITS[state]
    now = monotonic()
    if wait.exhausted is None or wait.observation is None or now < wait.observe_after or state.inventory_dirty:
        return
    site = _exit_site(state, wait.ore)
    if site != wait.exhausted or not site.safe:
        return
    wait.observe_after = now + _EXIT_OBSERVE_S
    try:
        observed = _observe_pick_site(ex, state, site)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return  # Ordinary loop refresh owns session recovery.
    last = wait.observation
    gained = (observed.tables - last.tables or observed.reachable_tables - last.reachable_tables
              or (observed.placement is not None and observed.placement != last.placement)
              or any(p not in last.landings for p in observed.landings))
    if gained and wait.scope == state.world_scope() and block_cell(state.pos) == site.cell:
        card_hit("C-165", "工作台或退路出现后唤醒井下补镐")
        wait.exhausted = wait.checked = None
        wait.tried.clear()


def craft_mine_exit_pick(ex: Executor, state: State) -> Generator[dict, None, None]:
    """Try local crafting plus at most two distinct movement targets in 12 s of walking."""
    _, cur, dim = _cur_status(ex, state)
    shaft = memo_for(state).get_mine_shaft(dimension=dim)
    entry = shaft["entry"] if shaft else None
    reference = _reference_surface_y(state, dim)
    if dim != "overworld" or _surface_reached(ex, cur, reference, shaft_entry=entry):
        _PICK_WAITS.pop(state, None)
        return
    if not mine_exit_block_applies(ex, state):
        # C-1555：地表/未下井的误报不能留下补镐挂起，否则 gather_wood/craft_gear/scout 全被同一句挡住。
        _PICK_WAITS.pop(state, None)
        card_hit("C-1555", "地表或未下过井：清掉返表补镐挂起，交还砍树/挖土")
        raise Replan("当前不在已记录的井下矿道，返表补镐不适用")
    wait = remember_mine_exit_block(state)
    if wait is None:
        raise Replan("本站位补镐已交还退路规划")
    budget = _ExitWalkBudget(monotonic() + _EXIT_WALK_S)
    start = block_cell(cur)
    wait.tried.add(start)
    if wait.exhausted is not None:
        if (start == wait.exhausted.cell and wait.exhausted_reason and wait.exhausted_reason.transient
                and monotonic() >= wait.exhausted_at + _EXIT_PICK_RETRY_S):
            card_hit("C-326", "合成故障退避到期，重新核验同格补镐")
        wait.exhausted = wait.checked = None
        wait.exhausted_reason = None

    def eligible() -> bool:
        return state.world_scope() == wait.scope and _safe_pick_stance(state.st)

    retreat_block = "无已核实退路"
    while eligible():
        if dim != "overworld" or _surface_reached(ex, cur, reference, shaft_entry=entry):
            _PICK_WAITS.pop(state, None)
            return
        state.refresh_inventory(ex.client)
        site = _exit_site(state, wait.ore)
        if site != wait.checked:
            reason = yield from _recover_climb_pick(
                ex, state, ore=wait.ore, replace_worn=_worn_pick(state), budget=budget,
            )
            if reason is None:
                _PICK_WAITS.pop(state, None)
                return
            if not eligible():
                break
            wait.exhausted_reason = reason
            cur = state.pos
            wait.tried.add(block_cell(cur))
            wait.checked = _exit_site(state, wait.ore)
            cell = wait.checked.cell
            wait.attempts[cell] = wait.attempts.get(cell, 0) + 1
            if _surface_reached(ex, cur, reference, shaft_entry=entry):
                _PICK_WAITS.pop(state, None)
                return
        stance = block_cell(cur)
        landings = _exit_landings(ex, state, stance, wait.tried)
        if not landings:
            break
        timeout = budget.timeout()
        if timeout < 1:
            if stance != start:
                _fresh_inventory(ex, state)
                pick = pickaxe_for_ore(state, wait.ore) if wait.ore else best_pickaxe(state)
                if eligible() and not state.inventory_dirty and pick is not None and not _worn_pick(state):
                    _PICK_WAITS.pop(state, None)
                    return
                card_hit("C-429", "退步耗尽预算且未确认可用镐，交回井下补镐退避")
            retreat_block = "本轮步行预算已耗尽"
            break
        dest = landings[0]
        wait.tried.add(dest)
        budget.remaining -= 1
        point = (dest[0] + 0.5, float(dest[1]), dest[2] + 0.5)
        card_hit("C-165", "补镐受阻后步行至已核验的干燥落点")
        _, cur = yield from _try_move_wp(ex, state, point, rng=0.4, timeout=timeout, reason="mine_exit_pick_retreat")
        wait.tried.add(block_cell(cur))
    if not eligible():
        raise Replan("井下恢复前须有安全、干燥的站位")
    wait.exhausted = _exit_site(state, wait.ore)
    wait.observation = _observe_pick_site(ex, state, wait.exhausted)
    wait.exhausted_at = monotonic()
    wait.observe_after = wait.exhausted_at + _EXIT_OBSERVE_S
    if (wait.exhausted.item is None and not wait.observation.reachable_tables
            and all(p in wait.tried for p in wait.observation.landings)):
        _release_pick_wait(state, wait.scope, wait.exhausted.cell, wait.exhausted_at, "确认缺料且无可用工作台或未试退路")
    reason = wait.exhausted_reason.reason if wait.exhausted_reason is not None else "无可用工作台"
    raise _blocked_climb_pick(ex, state, f"{reason}；{retreat_block}")


def _record_preserved_ore(state: State, cell: Sequence[int], name: str, dim: str, st: dict) -> None:
    record_ore_observations(state, ({"name": name, "pos": cell},), dimension=dim, origin=st)


@dataclass(slots=True)
class _ClimbStep:
    floor: Cell
    needs_placement: bool
    cuts: list[Cell]
    pick_ore: str  # strictest ore in the column, or "" for no ore requirement
    hard_cuts: int


def _choose_climb_step(
    ex: Executor, state: State, st: dict, dim: str, stance: Cell,
    envelopes: Mapping[Cell, Sequence[Cell]], *,
    uphill: Cell | None, pick_checks: Collection[tuple[Cell, str]], durability_left: int | None,
) -> tuple[_ClimbStep | None, str | None]:
    """先排已验干燥、承重的台阶；仍由执行阶段逐格验证视线和实际落点。"""
    ix, fy, iz = stance
    can_place = total_placeable(state) >= 1
    pick = best_pickaxe(state)
    # Keep stateful observations: names alone cannot distinguish waterlogged blocks.
    origin_roof = (ix, fy + 3, iz)
    probe = {origin_roof}
    for (x, y, z), clearance in envelopes.items():
        probe.update((x, y + dy, z) for dy in (-1, 0, 3))
        for cell in clearance:
            probe.add(cell)
            probe.update(_climb_faces(cell))
    blocks = mining_blocks(ex, sorted(probe), state=state, dimension=dim)

    chosen = best_rank = None
    blocked_ore = None
    blocked_pick_count = 0
    for step, clearance in envelopes.items():
        nx, _, nz = step
        floor = blocks[step]
        if not _dry_block(floor) or bare(floor.get("name")) in _UNSAFE_CLIMB:
            continue
        need_place = is_clear_space(floor)
        if need_place:
            support = blocks[(nx, fy - 1, nz)]
            if (bare(floor.get("name")) not in AIR or not can_place
                    or not _dry_block(support) or not is_safe_solid_floor(support)
                    or bare(support.get("name")) in _UNSAFE_CLIMB):
                continue
        elif not is_safe_solid_floor(floor):
            continue
        if any(not _dry_block(blocks[c]) for c in clearance):
            continue
        roofs = (origin_roof, (nx, fy + 3, nz))
        if any(not _dry_block(blocks[c]) or bare(blocks[c].get("name")) in _FALLING_ROOF for c in roofs):
            continue
        cuts = [c for c in clearance if not is_clear_space(blocks[c])]
        if any(not _dry_block(blocks[n]) for c in cuts for n in _climb_faces(c)):
            continue
        cut_rank = hard_cuts = 0
        pick_ore = ""
        pick_count = len(PICKAXE_ORDER)
        for cell in cuts:
            name = bare(blocks[cell].get("name"))
            required = required_picks_for_ore(name)
            if required and pickaxe_for_ore(state, name) is None:
                fresh = mining_blocks(ex, (cell,), state=state, dimension=dim, force=True)[cell]
                if not _dry_block(fresh):
                    break
                if is_clear_space(fresh):
                    continue
                name = bare(fresh.get("name"))
                required = required_picks_for_ore(name)
                if required and pickaxe_for_ore(state, name) is None:
                    _record_preserved_ore(state, cell, name, dim, st)
            if name in _UNSAFE_CLIMB:
                break
            if name in _SOFT_HAND_DIG:
                cut_rank = max(cut_rank, 1)
                continue
            cut_rank = 2
            hard_cuts += 1
            # 台账的等级集合逐层嵌套，整列按最严格的矿块要求。
            if required and len(required) <= pick_count:
                pick_ore, pick_count = name, len(required)
        else:
            usable_pick = pickaxe_for_ore(state, pick_ore) if pick_ore else pick
            if hard_cuts and (usable_pick is None or (
                durability_left is not None and hard_cuts > durability_left and (stance, pick_ore) in pick_checks
            )):
                if pick_count > blocked_pick_count:
                    blocked_ore, blocked_pick_count = pick_ore, pick_count
                continue
            on_trail = uphill == (nx, fy + 1, nz)
            # 净空、软块、用镐开凿；同级保留绕矿、沿矿道和少垫少挖的排序。
            rank = (cut_rank, bool(pick_ore), not on_trail, need_place, len(cuts))
            if best_rank is None or rank < best_rank:
                chosen = _ClimbStep(step, need_place, cuts, pick_ore, hard_cuts)
                best_rank = rank
    return chosen, blocked_ore


def _climb_ledge_landing(ex: Executor, stance: Cell, cur: Sequence[float]) -> Cell | None:
    x, y, z = stance
    under = (x, y - 1, z)
    columns = [tuple((x + dx, y + dy, z + dz) for dy in (-1, 0, 1)) for dx, dz in CARDINALS]
    probe = [p for column in columns for p in column]
    snapshot = section_mining_blocks(ex, (under, *probe), force=True)
    if is_safe_solid_floor(mining_blocks(ex, (under,), force=True, snapshot=snapshot)[under]):
        return None
    blocks = mining_blocks(ex, probe, force=True, snapshot=snapshot)
    landings = (feet for floor, feet, head in columns
                if _dry_block(blocks[floor]) and is_safe_solid_floor(blocks[floor])
                and all(_dry_block(blocks[p]) and is_clear_space(blocks[p]) for p in (feet, head)))
    return min(landings, key=lambda p: math.hypot(p[0] + 0.5 - cur[0], p[2] + 0.5 - cur[2]), default=None)


def _climb_out_stairs(
    ex: Executor,
    state: State,
    *,
    target_y: float | None = None,
    reference_y: float | None = None,
    shaft_entry: Sequence[int] | None = None,
    max_steps: int = 64,
    trail: Sequence[Sequence[float]] = (),
    stop_after_pick: Callable[[], bool] | None = None,
    stop_at_stance: Callable[[dict], bool] | None = None,
) -> Generator[dict, None, bool | None]:
    """在既有矿道不通时开凿有界 1×2 阶梯；None 表示按调用方目标早停。"""
    vc = voxel_cache_for(state)
    scope = state.world_scope()
    cells = [block_cell(wp) for wp in trail]
    uphill = dict(zip(cells[1:], cells))
    failed_steps: set[tuple[Cell, Cell]] = set()
    ledge_moves: set[Cell] = set()
    no_rise_streak = 0
    last_dir: Optional[tuple[int, int]] = None
    interrupted_by_pick_loss: tuple[_PickFailure, str] | None = None  # blocker, required ore
    checked: dict[tuple[Cell, str], _PickFailure] = {}
    min_target_y = target_y - 2.0 if target_y is not None else None
    limit_ref = target_y if target_y is not None else reference_y
    max_y = math.floor((limit_ref if limit_ref is not None else 62.0) + _MAX_CLIMB_ABOVE_TARGET)

    def at_surface(pos: Sequence[float]) -> bool:
        return _surface_reached(ex, pos, reference_y, min_target_y=min_target_y, shaft_entry=shaft_entry)

    def blocked(failure: _PickFailure, ore: str, *, detail: str = "") -> EnvBlocked:
        if best_pickaxe(state) is None and not mine_exit_block_applies(ex, state):
            # C-1555：地表误判时不能登记补镐挂起，否则同一格会把砍树/合成/探图全锁死。
            card_hit("C-1555", "地表或未下过井：开凿受阻不登记返表补镐挂起")
            raise Replan(f"返表补镐不适用（未下过井或已在地表）：{detail}{failure.reason}")
        if (wait := remember_mine_exit_block(state)) is not None:
            wait.ore = ore
            wait.checked = _exit_site(state, ore)
            wait.exhausted_reason = failure
            wait.attempts.setdefault(wait.checked.cell, 1)
        return _blocked_climb_pick(ex, state, detail + failure.reason)

    def try_pick(stance: Cell, ore: str, left: int | None) -> Generator[dict, None, tuple[_PickFailure | None, bool]]:
        if left is not None:
            card_hit("C-165", "开凿硬岩前检查最后一把低耐久镐能否就地补换")
        reason = yield from _recover_climb_pick(ex, state, ore=ore, replace_worn=left is not None)
        if reason is not None and state.world_scope() == scope:
            checked[stance, ore] = checked[block_cell(state.pos), ore] = reason
        if left is not None:
            yield rec("mine_exit_pick_preflight", durability_left=left, blocker=reason.reason if reason else None)
        # 补镐配方已核对背包，只有调用方的目标实收才允许提前结束。
        stop = (reason is None and stop_after_pick is not None
                and state.world_scope() == scope and stop_after_pick())
        if stop:
            card_hit("C-283", "返表补镐已达成合成目标，不再开凿下一阶")
        return reason, stop

    steps_left = max(1, int(max_steps))
    while steps_left:
        steps_left -= 1
        st, cur, dim = _cur_status(ex, state)
        if state.world_scope() != scope or not _dry_stance(st):
            return False
        if at_surface(cur):
            return True
        if stop_at_stance is not None and stop_at_stance(st):
            return None
        if cur[1] >= max_y:
            return False
        state.refresh_inventory(ex.client)
        left = _single_pick_left(state)
        worn = left is not None and left <= _LOW_EXIT_PICK
        stance = ix, fy, iz = block_cell(cur)
        failed_control = getattr(state, "_mine_control_failed_edge", None)
        if failed_control is not None and failed_control[:2] != (dim, stance):
            state._mine_control_failed_edge = failed_control = None

        dirs = CARDINALS if last_dir is None else (last_dir, *(d for d in CARDINALS if d != last_dir))
        envelopes = {}
        for dx, dz in dirs:
            step = (ix + dx, fy, iz + dz)
            if (stance, step) not in failed_steps and not vc.is_unreachable(
                "mine_return_step", step, dimension=dim, stance_cell=stance,
            ):
                envelopes[step] = _climb_envelope(stance, step)
        if not envelopes:
            break

        chosen, blocked_ore = _choose_climb_step(
            ex, state, st, dim, stance, envelopes,
            uphill=uphill.get(stance), pick_checks=checked, durability_left=left if worn else None,
        )
        if (chosen is not None and chosen.hard_cuts and worn and (stance, chosen.pick_ore) not in checked):
            ore = chosen.pick_ore
            reason, stop = yield from try_pick(stance, ore, left)
            if stop:
                return None
            interrupted_by_pick_loss = (reason, ore) if reason is not None else None
            steps_left += 1  # No stair was attempted; rebuild from the observed stance.
            continue
        if chosen is None:
            if blocked_ore is not None:
                blocker = checked.get((stance, blocked_ore))
                if blocker is None:
                    reason, stop = yield from try_pick(stance, blocked_ore, left if worn else None)
                    if stop:
                        return None
                    interrupted_by_pick_loss = (reason, blocked_ore) if reason is not None else None
                    steps_left += 1
                    continue
                detail = f"剩余 {left} 点耐久不足以开通台阶；" if worn else ""
                raise blocked(blocker, blocked_ore, detail=detail)
            break
        step, need_place, cuts = chosen.floor, chosen.needs_placement, chosen.cuts
        column_ore = chosen.pick_ore
        column_picks = required_picks_for_ore(column_ore)
        nx, _, nz = step
        if need_place and stance not in ledge_moves and st.get("on_ground") is True and not st.get("in_vehicle"):
            landing = _climb_ledge_landing(ex, stance, cur)
            if landing is not None:
                ledge_moves.add(stance)
                lx, ly, lz = landing
                card_hit("C-334", "悬边垫块前短移到已核验的邻格实底")
                _, after = yield from _try_move_wp(
                    ex, state, (lx + 0.5, float(ly), lz + 0.5), reason="mine_return_ledge_step", rng=0.25, timeout=2.0,
                )
                if state.world_scope() != scope or not _dry_stance(state.st) or state.st.get("on_ground") is not True:
                    return False
                landed = block_cell(after)
                if landed != stance:
                    if landed == landing:
                        steps_left += 1  # 已站稳，未耗掉一次上阶机会。
                    continue  # 按实测站位重新选向，不沿用旧位置的台阶。
        edge = (stance, step)
        failed_steps.add(edge)
        if need_place:
            step_cell = list(step)
            blk = pick_placeable(state)
            if not blk:
                return False
            try:
                yield from step_up_1x2(ex, state, [step_cell], item=blk)
            except Replan as err:
                if isinstance(err, StepUpOverlap):
                    code = "step_up_overlap"
                    card_hit("C-334", "垫块与自身站位重叠，跳过该方向")
                else:
                    code, _ = failure(err)
                    if _is_preemption(err) or code not in _STEP_PLACE_ERRORS:
                        raise
                    if code in _STEP_PLACE_BLOCK_ON:
                        card_hit("C-1050", f"返表旧阶梯垫块遭 {code} 拒斥，改选方向")
                yield rec("place", item=blk, pos=step_cell, error_code=code, reason="mine_return_climb")
                continue
            placed_floor = mining_blocks(ex, (step,), state=state, dimension=dim, force=True)[step]
            if not _dry_block(placed_floor) or not is_safe_solid_floor(placed_floor):
                continue
        # Recheck each cut after the preceding action: a new face can become wet.
        reselect = False
        for cell in cuts:
            ready = recovered = equip_attempted = False
            equipped_pick = None
            tool = None
            while True:
                st, cut_pos, _ = _cur_status(ex, state)
                if state.world_scope() != scope or not _dry_stance(st):
                    return False
                if block_cell(cut_pos) != stance:
                    failed_steps.discard(edge)
                    break
                seen = mining_blocks(ex, (cell, *_climb_faces(cell)), state=state, dimension=dim, force=True)
                if not all(_dry_block(b) for b in seen.values()):
                    break
                bn = bare(seen[cell].get("name"))
                clear = is_clear_space(seen[cell])
                if clear:
                    ready = True
                    break
                if bn in _UNSAFE_CLIMB:
                    break
                if bn in _SOFT_HAND_DIG:
                    if not equip_attempted and _worn_pick(state):
                        inv = _fresh_inventory(ex, state)
                        held = bare((inv.get("held") or {}).get("name"))
                        spare = next((bare(stack.get("name")) for stack in inv.get("items") or ()
                                      if stack.get("name") and bare(stack["name"]) not in PICKAXE_ORDER
                                      and not stack.get("durability")), None)
                        if held in PICKAXE_ORDER and spare:
                            equip_attempted = True
                            yield rec("equip", ex.equip(spare, "hand"), item=spare, reason="reserve_mine_exit_pick")
                            continue  # Recheck that the block is still soft after yielding.
                    ready = True
                    break
                inv = _fresh_inventory(ex, state)
                required = required_picks_for_ore(bn)
                ore = bn if required and (not column_picks or len(required) <= len(column_picks)) else column_ore
                pick = pickaxe_for_ore(state, ore) if ore else best_pickaxe(state)
                if pick is None:
                    if ore:
                        if required and (ore == bn or pickaxe_for_ore(state, bn) is None):
                            _record_preserved_ore(state, cell, bn, dim, st)
                        interrupted_by_pick_loss = (_PickFailure("缺少可开凿阶梯所需的镐"), ore)
                        failed_steps.discard(edge)
                        break  # 先重选安全路线，无路时才补足整列所需等级。
                    if recovered:
                        interrupted_by_pick_loss = (_PickFailure("合成后仍无镐"), ore)
                        break
                    blocker = checked.get((stance, ore))
                    if blocker is None:
                        blocker, stop = yield from try_pick(stance, ore, None)
                        if stop:
                            return None
                    if blocker is not None:
                        interrupted_by_pick_loss = (blocker, ore)
                    st, after_craft, _ = _cur_status(ex, state)
                    if state.world_scope() != scope or not _dry_stance(st):
                        return False
                    if blocker is not None or block_cell(after_craft) != stance:
                        reselect = True
                        break  # 合成后站位变化，重新选台阶。
                    recovered = True
                    continue
                remaining = _single_pick_left(state)
                if remaining is not None and remaining <= _LOW_EXIT_PICK:
                    if (stance, ore) not in checked:
                        reason, stop = yield from try_pick(stance, ore, remaining)
                        if stop:
                            return None
                        interrupted_by_pick_loss = (reason, ore) if reason is not None else None
                        reselect = True
                        break
                    if remaining <= 0:
                        interrupted_by_pick_loss = (checked[stance, ore], ore)
                        break
                if tool := _exit_conservation_pick(bn, inv):
                    ready = True
                    break  # §4.2: the explicit /dig tool selects and equips the spare.
                held = bare((inv.get("held", st.get("held")) or {}).get("name"))
                if held == pick or ("held" not in inv and equipped_pick == pick):
                    ready = True
                    break
                if equip_attempted:
                    break
                equip_attempted = True
                try:
                    equipped = ex.equip(pick, "hand")
                except Replan as err:
                    code, _ = failure(err)
                    if _is_preemption(err):
                        raise
                    if code != "missing_item":
                        return False
                    yield rec("equip", item=pick, error_code=code, reason="mine_return_climb")
                else:
                    equipped_pick = pick
                    yield rec("equip", equipped, item=pick)
                # 装备动作让出了控制权；重新查块和手持，不沿用装备前的矿种。
            if not ready:
                break
            if clear:
                continue
            # 换镐或上一刀 yield 后可能已经滑落，查块和背包期间也可能发生位移。
            shot = state.refresh_status(ex.client, max_age_s=0)
            if state.world_scope() != scope or not _dry_stance(shot):
                return False
            pos = shot.get("pos")
            if shot.get("on_ground") is not True or not pos or block_cell(pos) != stance:
                failed_steps.discard(edge)
                break  # 站位丢失不代表此边不可达，从新站位重选。
            if not can_reach_block(
                ex, shot, cell, reach=DIG_EYE_REACH, passable=_TABLE_OPEN_CELLS,
                reject_waterlogged=True, cache=seen,
            ):
                break  # 同格已不可达，保留该边的失败标记。
            try:
                if tool:
                    card_hit("C-711", "返表开阶指定石/铜镐，保留高阶镐耐久")
                    res = ex.dig(list(cell), collect=False, tool=tool)
                else:
                    res = ex.dig(list(cell), collect=False)
            except Replan as err:
                if _is_preemption(err) or failure(err)[0] not in _STEP_DIG_ERRORS:
                    raise
                yield rec("dig", pos=list(cell), collect=False, error_code=failure(err)[0], reason="mine_return_climb")
                break
            vc.invalidate(cell, dimension=dim)
            if bn == "snow_block" and res.get("warning") == "no proper tool: block drops nothing":
                card_hit("C-1309", "返表清除雪块只开路不拾取，审计不报无掉落告警")
            yield rec("dig", res, pos=list(cell), collect=False, reason="mine_return_climb")
            if cause := res.get("interrupted_by"):
                raise Replan(f"矿井返表开阶被中断：{cause}")
            _require_exit_dig_tool(res, tool)
        else:
            if need_place or cuts:
                st, step_pos, _ = _cur_status(ex, state)
                if state.world_scope() != scope or not _dry_stance(st):
                    return False
                if block_cell(step_pos) != stance:
                    continue
                clearance = envelopes[step]
                landing = mining_blocks(ex, (step, *clearance), state=state, dimension=dim, force=True)
                if not (_dry_block(landing[step]) and is_safe_solid_floor(landing[step])
                        and all(_dry_block(landing[c]) and is_clear_space(landing[c]) for c in clearance)):
                    continue
            up = [nx + 0.5, float(fy + 1), nz + 0.5]
            direction = (nx - ix, nz - iz)
            control_edge = (dim, stance, step)
            if control_available(ex) and failed_control != control_edge:
                climbed = yield from control_climb_stair(ex, state, direction, start_cell=stance)
                if state.world_scope() != scope or not _dry_stance(state.st):
                    return False
                if climbed:
                    last_dir = direction
                    no_rise_streak = 0
                    interrupted_by_pick_loss = None
                    continue
                if climbed is False:
                    # A failed press is local to this edge; rejections before pressing aren't stalls.
                    state._mine_control_failed_edge = control_edge
            _, after = yield from _try_move_wp(ex, state, up, reason="mine_return_climb", rng=0.4, timeout=5.0)
            if state.world_scope() != scope or not _dry_stance(state.st):
                return False
            # 以实测落点判定；失败或假成功时不从同一站位重试同一阶。
            if block_cell(after) == (nx, fy + 1, nz) and after[1] >= cur[1] + 0.5:
                last_dir = direction
                no_rise_streak = 0
                interrupted_by_pick_loss = None
            else:
                vc.mark_unreachable("mine_return_step", step, dimension=dim, stance_cell=stance)
                no_rise_streak += 1
                if no_rise_streak >= 3:
                    return False
        if reselect:
            failed_steps.discard(edge)
            steps_left += 1
    st, cur_end, _ = _cur_status(ex, state)
    if state.world_scope() != scope or not _dry_stance(st):
        return False
    if at_surface(cur_end):
        return True
    if stop_at_stance is not None and stop_at_stance(st):
        return None
    if interrupted_by_pick_loss is not None:
        raise blocked(*interrupted_by_pick_loss)
    return False


def _fail_trail(state: State, trail: _MineTrail, code: str) -> None:
    if (log := _trail_log(state)) is not None and trail in log.trails:
        now = monotonic()
        log.cooldowns = {cell: until for cell, until in log.cooldowns.items() if until > now}
        log.cooldowns[block_cell(trail.waypoints[0])] = now + _TRAIL_ENTRY_COOLDOWN_S
        _retire_return_trail(state, trail, reason=code)


def _trail_is_fresh(trail: _MineTrail) -> bool:
    return monotonic() - trail.recorded_at <= _TRAIL_STAIR_FRESH_S


def _check_trail_preemption(ex: Executor, epoch: int) -> None:
    if ex._preempt_epoch != epoch:
        raise Replan("矿道短阶恢复被安全层抢占")


def _await_trail_tread(
    ex: Executor, state: State, start: Cell, target: Cell, safe: Callable[[dict], bool],
) -> bool:
    """After a guarded pulse and release, observe only within the two stair columns."""
    deadline = monotonic() + _TRAIL_LANDING_S
    polling = False
    sx, sy, sz = start
    tx, _, tz = target
    while safe(state.st) and (remaining := deadline - monotonic()) > 0:
        try:
            st = state.refresh_status(ex.client, max_age_s=0, timeout_s=remaining)
        except TimeoutError:
            return False
        except ApiError as err:
            if err.code in ("network", "rate_limited", "not_ready"):
                return False
            raise
        if not safe(st) or monotonic() >= deadline:
            return False
        cell = block_cell(st["pos"])
        if st.get("on_ground") is True:
            return cell == target
        if (st.get("on_ground") is not False or (cell[0], cell[2]) not in ((sx, sz), (tx, tz))
                or not sy <= st["pos"][1] <= sy + 1.5):
            return False
        if not polling:
            card_hit("C-185", "原路短阶松键后仍在安全窗内，限时复读落点")
            polling = True
        remaining = deadline - monotonic()
        if remaining <= 0:
            return False
        sleep(min(_TRAIL_LANDING_POLL_S, remaining))
    return False


def _recover_trail_stall(
    ex: Executor, state: State, trail: _MineTrail, scope: tuple[str, int, int],
    wps: Sequence[Sequence[float]], start: Sequence[float], segment_tail: int, failed_idx: int, epoch: int,
    *, single_tread: bool = False,
) -> Generator[dict, None, int | None]:
    """Rebase the return cursor on a grounded, observed tread, not the failed move's goal."""
    before = block_cell(start)
    _check_trail_preemption(ex, epoch)
    health, hurt_at = state.st.get("health", 20), state.last_hurt_at
    safety = Safety(state.config)

    def safe(st: dict) -> bool:
        _check_trail_preemption(ex, epoch)
        pos = st.get("pos")
        return (state.world_scope() == scope and (single_tread or _trail_is_fresh(trail)) and _dry_stance(st)
                and st.get("ready") is True and not (st.get("on_fire") or st.get("in_vehicle"))
                and state.last_hurt_at <= hurt_at and st.get("health", 20) >= health
                and isinstance(pos, (list, tuple)) and len(pos) == 3
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos)
                and not any(h["severity"] == "urgent" or h["kind"] == "flee" for h in safety.hazards(state)))

    st, pos, _ = _cur_status(ex, state)
    if not safe(st) or st.get("on_ground") is not True:
        return None
    stance = block_cell(pos)
    if single_tread:
        if stance != before or not _stair_edge(block_cell(wps[failed_idx]), stance):
            return None
        cursor = failed_idx + 1  # The adjacent target is wps[cursor - 1].
    else:
        if (math.dist(pos, wps[-1]) > _TRAIL_STAIR_TAIL_RADIUS or not _local_waypoint(pos, wps[failed_idx])
                or stance == before or stance[1] < before[1]
                or (stance[1] == before[1]
                    and math.dist(pos, wps[failed_idx]) >= math.dist(start, wps[failed_idx]))):
            return None
        cursor = None
        for idx in range(segment_tail, failed_idx - 1, -1):
            recorded = block_cell(wps[idx])
            if recorded == before:
                cursor = None  # Forget treads behind the pre-stall position, even on a loop.
            elif recorded == stance and cursor is None:
                cursor = idx
        if cursor is None:
            return None
        card_hit("C-185", "大跳停滞后在鲜活尾段的记录格重新定位")

    recentered = False
    for _ in range(1 if single_tread else 2):
        if cursor == failed_idx:
            break
        wp = wps[cursor - 1]
        target = block_cell(wp)
        x, y, z = stance
        tx, ty, tz = target
        direction = (tx - x, tz - z)
        if (ty != y + 1 or abs(direction[0]) + abs(direction[1]) != 1
                or (not single_tread and math.dist(wp, wps[-1]) > _TRAIL_STAIR_TAIL_RADIUS)):
            return None

        def at_cell(st: dict, cell: Cell) -> bool:
            return safe(st) and st.get("on_ground") is True and block_cell(st["pos"]) == cell

        def climb() -> Generator[dict, None, bool | None]:
            def can_press(pos: Sequence[float]) -> bool:
                latest = state.st
                # The common control path checks clearance before jumping, also after recentering.
                return at_cell(latest, stance) and latest["pos"] == pos

            def confirm() -> bool:
                return _await_trail_tread(ex, state, stance, target, safe)

            try:
                with closing(control_climb_stair(ex, state, direction, start_cell=stance,
                                                 can_press=can_press, confirm_landing=confirm)) as motion:
                    while safe(state.st):
                        try:
                            step = next(motion)
                        except StopIteration as done:
                            return done.value
                        if step.get("reason") == "stair_backoff":
                            card_hit("C-408", "原路短阶改走贴墙微退，未直接起跳")
                        if step.get("jump") and step["result"] is not None:
                            if single_tread:
                                card_hit("C-1581", "近距返表寻路失败后跳上已复核的原矿梯台阶")
                            card_hit("C-185", "核验通过的原路短阶发出单次跳跃")
                        yield step
            except (ApiError, Replan) as err:
                if _is_preemption(err) or failure(err)[0] not in _ROUTE_ERRS | {"network"}:
                    raise
            return False

        if not at_cell(state.st, stance):
            return None
        # Recenter at most once, and only if the guarded control path made no press.
        climbed = yield from climb()
        if climbed is None and not recentered and at_cell(state.st, stance):
            center = stair_recenter_target(ex, state.st["pos"], target)
            if center is not None and at_cell(state.st, stance):
                recentered = True
                fields = dict(reason="mine_trail_recenter", from_cell=stance, target_cell=target, pos=list(center))
                try:
                    moved = ex.move_to(pos=list(center), rng=0, timeout=1.0, retries=0, stop_on=("hurt", "death"))
                except Replan as err:
                    code, _ = failure(err)
                    if _is_preemption(err) or code not in _ROUTE_ERRS:
                        raise
                    yield rec("move_to", error_code=code, **fields)
                    _check_trail_preemption(ex, epoch)
                    _cur_status(ex, state)
                    return None
                card_hit("C-185", "原路短阶起跳前在同格回中")
                yield rec("move_to", moved, **fields)
                _check_trail_preemption(ex, epoch)
                if moved.get("interrupted_by"):
                    raise Replan("矿道回中被中断") from ApiError("interrupted", str(moved["interrupted_by"]))
                st, pos, _ = _cur_status(ex, state)
                if (moved.get("dimension_changed") or not at_cell(st, stance)
                        or math.hypot(pos[0] - center[0], pos[2] - center[2]) > 0.15 + 1e-6):
                    return None
                climbed = yield from climb()

        if climbed is not True or not at_cell(state.st, target):
            if climbed is False and safe(state.st):
                state._mine_control_failed_edge = (scope[0], stance, (tx, y, tz))
            yield rec("mine_trail_recovery_failed", reason="return_mine_trail", from_cell=stance,
                      target_cell=target, observed_pos=state.st.get("pos"),
                      stage="takeoff_rejected" if climbed is None else "landing_unconfirmed")
            _check_trail_preemption(ex, epoch)
            return None
        card_hit("C-185", "原路短阶已踩稳记录格且承重干燥")
        yield rec("mine_trail_step_confirmed", reason="return_mine_trail",
                  pos=list(target), from_cell=list(stance), observed_pos=state.st["pos"])
        if not at_cell(state.st, target):
            return None
        cursor -= 1
        stance = target
    return cursor


def _try_move_wp(
    ex: Executor, state: State, wp: Sequence[float], *, reason: str, rng: float = 2, timeout: float = 30.0,
    trail: _MineTrail | None = None,
    recover_stall: Callable[[int], Generator[dict, None, bool]] | None = None,
    track_cell: bool = False, retry_trail: bool = False,
) -> Generator[dict, None, tuple[bool, list[float]]]:
    epoch = ex._preempt_epoch if recover_stall is not None else 0
    fields = {"pos": list(wp), "reason": reason}
    if retry_trail:
        fields["retry_trail"] = True
    try:
        if trail is None:
            if track_cell:
                moved = attempt_cell_action(
                    state, "move_to", wp, lambda: _bounded_move_to(ex, wp, rng=rng, timeout=timeout))
            else:
                moved = _bounded_move_to(ex, wp, rng=rng, timeout=timeout)
        else:
            moved = ex.move_to(pos=list(wp), rng=rng, timeout=_TRAIL_MOVE_TIMEOUT_S, retries=0)
    except Replan as err:
        code, _ = failure(err)
        if _is_preemption(err) or code not in _ROUTE_ERRS:
            raise
        if trail is not None and code == "stalled" and recover_stall is not None and _trail_is_fresh(trail):
            recovered = False
            try:
                yield rec("move_to", error_code=code, **fields)
                outcome = yield from recover_stall(epoch)
                _check_trail_preemption(ex, epoch)
                recovered = outcome
                return recovered, list(state.pos)
            finally:
                # Preserve the existing cooldown on safety preemption during recovery.
                if not recovered and (not retry_trail or ex._preempt_epoch != epoch):
                    _fail_trail(state, trail, code)
        if trail is not None and not retry_trail:
            _fail_trail(state, trail, code)
        yield rec("move_to", error_code=code, **fields)
        return False, _cur_status(ex, state)[1]
    yield rec("move_to", moved, **fields)
    if moved.get("interrupted_by"):
        raise Replan("返表移动被中断") from ApiError("interrupted", str(moved["interrupted_by"]))
    return True, _cur_status(ex, state)[1]


def backtrack_mine_treads(
    ex: Executor, state: State, stop_at_stance: Callable[[dict], bool],
) -> Generator[dict, None, bool]:
    """Inspect up to three adjacent recorded treads without digging or taking a shortcut."""
    st = state.snapshot()
    trail = _return_trail(state, st["pos"])
    if trail is None or trail.shelter or (end := trail.return_end) is None:
        return False
    here = block_cell(st["pos"])
    wps = trail.waypoints
    if end == -1:
        end = len(wps) - 1
    idx = next((i for i in range(end, 0, -1) if block_cell(wps[i]) == here), 0)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    health, hurt_at = state.hp, state.last_hurt_at
    for _ in range(min(idx, 3)):
        target = block_cell(wps[idx - 1])
        if not (_stair_edge(target, here) and iron_reentry_stance_safe(st)
                and _dry_reentry_cells(ex, here, (target,))):
            return False
        if target[1] > here[1]:
            headroom = mining_block(ex, (here[0], here[1] + 2, here[2]), force=True)
            if not (_dry_block(headroom) and bare(headroom.get("name")) in _IRON_REENTRY_AIR):
                return False
        _check_trail_preemption(ex, epoch)
        ok, pos = yield from _try_move_wp(
            ex, state, (target[0] + 0.5, float(target[1]), target[2] + 0.5),
            reason="craft_gear_mine_backtrack", rng=0, timeout=2.0,
        )
        st = state.snapshot()
        _check_trail_preemption(ex, epoch)
        if (state.world_scope() != scope or not iron_reentry_stance_safe(st)
                or state.hp < health or state.last_hurt_at > hurt_at):
            raise Replan("矿道短退期间会话或安全站位变化")
        if not ok or block_cell(pos) != target:
            return False
        if stop_at_stance(st):
            return True
        here, idx = target, idx - 1
    return False


def _return_via_anchors(
    ex: Executor, state: State, cur: list[float], dim: str, at_surface: Callable[[Sequence[float]], bool],
    *, retry_entry: Cell | None = None, failed_hops: Collection[Cell] = (), trail_failed: bool = False,
    stop_at_stance: Callable[[dict], bool] | None = None,
) -> Generator[dict, None, bool | None]:
    memo = memo_for(state)
    vc = voxel_cache_for(state)
    scope = state.world_scope()
    if at_surface(cur):
        return True

    # 没有可用轨迹时，仍沿持久化矿井、营地或出生点锚点返表。
    anchors: list[tuple[str, list[float]]] = []
    shaft = memo.get_mine_shaft(dimension=dim)
    if isinstance(shaft, Mapping) and isinstance(shaft.get("entry"), (list, tuple)) and len(shaft["entry"]) >= 3:
        anchors.append(("primary_mine_shaft", [float(v) for v in shaft["entry"][:3]]))
    camp = memo.get_camp(dimension=dim)
    if isinstance(camp, Mapping):
        for key in ("crafting_table", "pos"):
            val = camp.get(key)
            if isinstance(val, (list, tuple)) and len(val) >= 3:
                anchors.append((f"camp_{key}", [float(v) for v in val[:3]]))
    spawn = memo.get_spawn(dimension=dim)
    if isinstance(spawn, (list, tuple)) and len(spawn) >= 3:
        anchors.append(("spawn", [float(v) for v in spawn[:3]]))

    seen_anchors: set[Cell] = set()
    for label, anchor in anchors:
        acell = block_cell(anchor)
        if (
            acell in seen_anchors or float(anchor[1]) <= float(cur[1]) + 2.0
            or math.dist(cur, anchor) > 96.0 or vc.is_unreachable("mine_return_anchor", acell, dimension=dim)
            or (acell != retry_entry and _entry_cooling(state, anchor))
        ):
            continue
        seen_anchors.add(acell)
        wps = _shaft_return_waypoints(cur, anchor)
        for idx, wp in enumerate(wps):
            if block_cell(wp) in failed_hops:
                continue
            if trail_failed:
                card_hit("C-165", "矿道航点失败后先走已知锚点返表")
                trail_failed = False
            prev_cell = block_cell(cur)
            ok, cur = yield from _try_move_wp(ex, state, wp, reason=f"return_{label}")
            if state.world_scope() != scope or not _dry_stance(state.st):
                return False
            if at_surface(cur):
                return True
            if stop_at_stance is not None and stop_at_stance(state.st):
                return None
            if ok and (block_cell(cur) != prev_cell or block_cell(wp) == prev_cell):
                continue
            if idx < len(wps) - 1 and acell not in failed_hops and math.dist(cur, anchor) <= 64.0:
                _, cur = yield from _try_move_wp(ex, state, wps[-1], reason=f"return_{label}_direct")
                if state.world_scope() != scope or not _dry_stance(state.st):
                    return False
                if at_surface(cur):
                    return True
                if stop_at_stance is not None and stop_at_stance(state.st):
                    return None
            break
        # 只冷却未到达的锚点；到达较低锚点但未满足返表高度不等于寻路失败。
        if math.dist(cur, anchor) > 3.0:
            vc.mark_unreachable("mine_return_anchor", acell, dimension=dim)
    return False


def return_to_surface_from_mine(
    ex: Executor, state: State, *, target_y: Optional[float] = None, max_climb_steps: int = 64,
    stop_after_pick: Callable[[], bool] | None = None,
    stop_at_stance: Callable[[dict], bool] | None = None,
    walked_ascent: list[Cell] | None = None,
) -> Generator[dict, None, bool]:
    """回溯矿道，再尝试锚点和开阶；提前到达调用方工位时返回 False 且保留矿道。"""
    st, cur, dim = _cur_status(ex, state)
    scope = state.world_scope()
    trail = _return_trail(state, cur)
    if st.get("alive") is False:
        return False
    if dim != "overworld":
        return True
    if not _dry_stance(st):
        return False
    if not recorded_mine_descent(state) and surface_depth(state, cur) is False:
        # C-1555：山上/树下/浅坑里的地表站位没有下行矿道可返，别把地表当井下开凿。
        card_hit("C-1555", "无下行记录且不低于地表：返表流程直接结束，不走上行开凿")
        return True
    ref_y = _reference_surface_y(state, dim, trail) if target_y is None else None
    min_target_y = target_y - 3.0 if target_y is not None else None
    shaft = memo_for(state).get_mine_shaft(dimension=dim)
    shaft_entry = shaft["entry"] if shaft is not None else None

    def _at_surface(pt: Sequence[float]) -> bool:
        if trail is not None and trail.shelter and block_cell(pt) == block_cell(trail.waypoints[0]):
            return False  # The designated retreat point is inside the seal, not the surface.
        return _surface_reached(ex, pt, ref_y, min_target_y=min_target_y, shaft_entry=shaft_entry)

    trail_failed = False
    failed_hops: set[Cell] = set()
    if trail is not None:
        if _at_surface(cur):
            return True
        wps = trail.waypoints
        if (return_end := trail.return_end) is not None and return_end != -1:
            wps = wps[:return_end + 1]
        tread_index = ({block_cell(wp): i for i, wp in enumerate(wps)}
                       if walked_ascent and not trail.shelter else {})
        last_idx = idx = segment_tail = len(wps) - 1
        epoch = ex._preempt_epoch
        short_treads = False
        if stop_at_stance is not None and not trail.shelter:
            # When already on the recorded route, resume from this tread, not its old tail.
            idx = segment_tail = next(
                (i - 1 for i in range(last_idx, -1, -1) if block_cell(wps[i]) == block_cell(cur)), idx,
            )
        if trail.shelter:
            # Resume at the actual recorded tread, not at a farther tail on this fork.
            idx = next(i for i, wp in enumerate(wps) if block_cell(cur) == block_cell(wp)) - 1

        def remember_walked_segment(origin: Cell, landing: Cell) -> None:
            if tread_index and walked_ascent[-1] == origin:
                before, after = tread_index.get(origin, -1), tread_index.get(landing, -1)
                # Only retain the recorded segment bounded by the two actual feet cells.
                if 0 <= after < before:
                    walked_ascent.extend(block_cell(wps[i]) for i in range(before - 1, after - 1, -1))

        def recover_stall(epoch: int) -> Generator[dict, None, bool]:
            nonlocal idx, recovery_attempted
            failed_hops.add(block_cell(wps[idx]))
            with closing(_recover_trail_stall(ex, state, trail, scope, wps, cur, segment_tail, idx, epoch)) as flow:
                while True:
                    try:
                        step = next(flow)
                    except StopIteration as done:
                        reached = done.value
                        break
                    recovery_attempted = True
                    yield step
            if reached is None:
                return False
            idx = reached
            return True

        while idx >= 0:
            recovery_attempted = False
            attempt_idx = idx
            while not short_treads and not trail.shelter and idx > 0:
                wp = wps[idx]
                if ((stop_at_stance is not None and _stair_edge(block_cell(wp), block_cell(cur)))
                        or math.dist(cur, wp) > (_TRAIL_TAIL_SKIP_RADIUS if idx == last_idx else 8.0)
                        or not _local_waypoint(cur, wps[idx - 1])):
                    break
                idx -= 1
            wp = wps[idx]
            if not _local_waypoint(cur, wp) or (short_treads and math.dist(cur, wp) > 8.0):
                _retire_return_trail(state, trail, reason="trail_hop_out_of_range")
                trail_failed = True
                break
            prev_cell, target_cell = block_cell(cur), block_cell(wp)
            if short_treads and prev_cell == target_cell:
                idx -= 1
                continue
            adjacent_tread = stop_at_stance is not None and _stair_edge(target_cell, prev_cell)
            skipped = idx < attempt_idx
            retry_trail = skipped or short_treads
            if not short_treads and target_cell in failed_hops:
                _fail_trail(state, trail, "stalled")
                trail_failed = True
                break  # Never resend the failed long hop.
            may_recover = (
                not short_treads and not failed_hops and _trail_is_fresh(trail)
                and math.dist(cur, wp) > _TRAIL_TAIL_SKIP_RADIUS
                and math.dist(cur, wps[-1]) <= _TRAIL_STAIR_TAIL_RADIUS and control_available(ex)
            )
            start, target_idx = cur, idx
            _check_trail_preemption(ex, epoch)
            ok, cur = yield from _try_move_wp(
                ex, state, wp, reason="return_mine_trail", trail=trail,
                rng=0 if trail.shelter or adjacent_tread or short_treads else 2,
                recover_stall=recover_stall if may_recover else None, retry_trail=retry_trail,
            )
            if state.world_scope() != scope or state.st.get("alive") is False:
                _trail_log(state)
                return False
            if not _dry_stance(state.st):
                return False
            _check_trail_preemption(ex, epoch)
            if stop_at_stance is not None and stop_at_stance(state.st):
                return False
            landed = block_cell(cur)
            if not ok or (trail.shelter and landed != target_cell) or (
                landed == prev_cell and target_cell != prev_cell
            ) or (short_treads and landed != target_cell):
                if skipped and not recovery_attempted and state.st.get("on_ground") is True:
                    if _at_surface(cur):
                        _retire_return_trail(state, trail, reason="returned_to_surface")
                        return True
                    # A failed shortcut may still have reached a skipped tread; don't walk back downhill.
                    reached_idx = next((i for i in range(attempt_idx, target_idx - 1, -1)
                                        if block_cell(wps[i]) == landed), None)
                    retry_idx = attempt_idx if reached_idx is None else reached_idx - 1
                    if (landed == prev_cell or reached_idx is not None) and (
                        retry_idx != target_idx or landed != prev_cell or _stair_edge(target_cell, landed)
                    ):
                        idx = retry_idx
                        failed_hops.add(target_cell)
                        remember_walked_segment(prev_cell, landed)
                        short_treads = True
                        card_hit("C-1581", "跨段矿梯寻路失败，改为逐个回走原航点")
                        continue
                recovered = None
                if (short_treads and landed == prev_cell and target_cell[1] == prev_cell[1] + 1
                        and _stair_edge(target_cell, prev_cell) and control_available(ex)):
                    recovered = yield from _recover_trail_stall(
                        ex, state, trail, scope, wps, start, idx, idx, epoch, single_tread=True,
                    )
                    cur = list(state.pos)
                    if state.world_scope() != scope or not _dry_stance(state.st):
                        return False
                    if stop_at_stance is not None and stop_at_stance(state.st):
                        return False
                if recovered is None:
                    if retry_trail:
                        _fail_trail(state, trail, "trail_tread_failed")
                    elif ok:
                        _retire_return_trail(state, trail, reason="no_displacement")
                    failed_hops.add(target_cell)
                    trail_failed = True
                    break
            remember_walked_segment(prev_cell, block_cell(cur))
            if _at_surface(cur):
                _retire_return_trail(state, trail, reason="returned_to_surface")
                return True
            segment_tail = idx
            idx -= 1
        if trail.shelter:
            return False  # Do not abandon an intact sealed return route for main-shaft/terrain fallbacks.

    if trail_failed:
        if target_y is None:
            ref_y = _reference_surface_y(state, dim)
        # 失败也可能有位移；已到地面或位于封闭避难所时不再开挖。
        if _at_surface(cur):
            return True
    if state.is_in_sealed_shelter():
        return False
    anchored = yield from _return_via_anchors(
        ex, state, cur, dim, _at_surface,
        retry_entry=block_cell(trail.waypoints[0]) if trail_failed else None, failed_hops=failed_hops,
        trail_failed=trail_failed, stop_at_stance=stop_at_stance,
    )
    if anchored is not False:
        return anchored is True
    if state.world_scope() != scope or not _dry_stance(state.st) or state.is_in_sealed_shelter():
        return False

    # 3. 若既有矿道不可通行且仍处地下，尝试安全向上开凿有界阶梯。
    if max_climb_steps > 0 and (trail_failed or is_underground_in_mine(ex, state)):
        climbed = yield from _climb_out_stairs(
            ex,
            state,
            target_y=target_y,
            reference_y=ref_y,
            shaft_entry=shaft_entry,
            max_steps=max_climb_steps,
            trail=wps if trail is not None else (),
            stop_after_pick=stop_after_pick,
            stop_at_stance=stop_at_stance,
        )
        if climbed is None:
            return False  # 目标满足但未返表，不按返表成功清理轨迹。
        if climbed:
            if trail is not None:
                _retire_return_trail(state, trail, reason="returned_to_surface")
            return True
    st, cur_final, _ = _cur_status(ex, state)
    return _dry_stance(st) and _at_surface(cur_final)


def _table_route_columns(state: State) -> set[tuple[int, int]]:
    # Reserve headroom as well as feet, including room to jump on a stair.
    columns = {(x, z) for shelter in (False, True)
               for trail in recorded_mine_waypoints(state, shelter=shelter) for x, _, z in map(block_cell, trail)}
    dim = state.world_scope()[0]
    memo = memo_for(state)
    if shaft := memo.get_mine_shaft(dimension=dim):
        columns.update((shaft[key][0], shaft[key][2]) for key in ("entry", "lowest_pos"))
    if (camp := memo.get_camp(dimension=dim)) and (entry := camp.get("mine_entry")):
        columns.add((entry[0], entry[2]))
    if (shelter := state.get_sealed_shelter()) and shelter.get("dim", "overworld") == dim:
        columns.update((x, z) for x, _, z in shelter.get("exit_cells", ()))
    return columns


def _table_cell_blocked(state: State, op: str, pos: Sequence[float]) -> bool:
    if not cell_action_blocked(state, op, pos):
        return False
    card_hit("C-783", f"找工作台跳过退避中的 {op} 格 {block_cell(pos)}")
    return True


def _find_adjacent_table_spot(
    ex: Executor, state: State, st: dict, *,
    clear_cover: bool = True, preserve_route: bool = False, expected_pos: Sequence[int] | None = None,
    excluded: Collection[Cell] = (), preserve_exit: bool = False,
    mine_local: bool = False, force: bool = False,
    stance_floor: Cell | None = None,
) -> Optional[tuple[list[int], str]]:
    cur = st.get("pos") or state.pos
    x, y, z = block_cell(cur)
    if mine_local:
        groups = []
        for offsets in (_TABLE_NEAR, _TABLE_EXTRA):
            cells = [(x + dx, y + dy, z + dz) for dx, dy, dz in offsets]
            groups.append((cells, [(bx, by - 1, bz) for bx, by, bz in cells]))
        snapshot = None
        if has_mining_view(ex):
            snapshot = section_mining_blocks(
                ex, (p for group in groups for cells in group for p in cells), state=state, force=force,
            )
        for cells, floors in groups:
            blocks = mining_blocks(ex, cells + floors, state=state, force=force, snapshot=snapshot)
            for cell, floor in zip(cells, floors):
                if expected_pos is not None and cell != tuple(expected_pos):
                    continue
                spot = bare(blocks[cell].get("name"))
                if (spot in AIR and _dry_block(blocks[floor])
                        and bare(blocks[floor].get("name")) in _VALID_TABLE_SUPPORTS
                        and not overlaps_player_aabb(cur, cell) and not is_protected_cell(cell)
                        and not _table_cell_blocked(state, "place", cell)
                        and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH,
                                            reject_waterlogged=True, cache=blocks)):
                    return list(cell), spot
        return None
    candidates = [(x + dx, y + dy, z + dz) for dy in (0, 1) for dx, dz in CARDINALS]
    if expected_pos is not None:
        expected = tuple(expected_pos)
        candidates = [expected] if expected in candidates else []
    if preserve_route:
        reserved = _table_route_columns(state)
        candidates = [p for p in candidates if (p[0], p[2]) not in reserved and not is_protected_cell(p)]
    if excluded:
        remaining = [p for p in candidates if p not in excluded]
        if len(remaining) < len(candidates):
            card_hit("C-261", "放台选址跳过当前脚格仍在冷却的失败落点")
        candidates = remaining
    if not candidates:
        return None
    protect_exit = preserve_route and (preserve_exit or bool(excluded))

    snap = {}
    section_view = has_mining_view(ex)
    if section_view or preserve_route or has_batch_get_blocks(ex.client):
        probe = [cell for cx, cy, cz in candidates for cell in ((cx, cy, cz), (cx, cy - 1, cz))]
        if preserve_route:
            footing = stance_floor if stance_floor is not None else (x, math.floor(cur[1] - 0.01), z)
            probe.extend((footing, (x, y, z), (x, y + 1, z)))
            # A ray to a foot-level spot can pass through the cell just above it.
            probe.extend((cx, cy + 1, cz) for cx, cy, cz in candidates)
            if protect_exit:
                probe.append((x, y + 2, z))
                probe.extend((x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in range(-2, 3))
        snap = mining_blocks(ex, probe, state=state, dimension=st.get("dimension"), force=preserve_route)
        if preserve_route:
            ground = snap.get(footing, {})
            if not is_safe_solid_floor(ground) or not _dry_block(ground):
                return None

    def observed(cell: Cell, *, snapshot=None) -> dict:
        if cell in snap:
            return snap[cell]
        if section_view:
            block = mining_block(ex, cell, dimension=st.get("dimension"), force=preserve_route, snapshot=snapshot)
        else:
            try:
                block = get_block_snapshot(ex.client, list(cell), force=preserve_route)
            except ApiError as exc:
                if exc.code not in ("not_loaded", "not_ready"):
                    raise
                block = {}
        snap[cell] = block
        return block

    def supported(cell: Cell, *, snapshot=None) -> bool:
        block = observed(cell, snapshot=snapshot)
        return bare(block.get("name")) in _VALID_TABLE_SUPPORTS and (not preserve_route or _dry_block(block))

    def clear(cell: Cell) -> bool:
        block = observed(cell)
        return is_clear_space(block) and _dry_block(block)

    retreat_columns: set[tuple[int, int]] = set()
    if protect_exit:
        # Trails reserve known exits; also leave the only dry flat step, rise or drop
        # open when the approach wasn't recorded. A refused air cell can still be walked through.
        for dx, dz in CARDINALS:
            cx, cz = x + dx, z + dz
            for ry in (y, y + 1, y - 1):
                floor = observed((cx, ry - 1, cz))
                if (not is_safe_solid_floor(floor) or not _dry_block(floor)
                        or not all(clear((cx, yy, cz)) for yy in range(ry, max(y, ry) + 2))
                        or (ry > y and not clear((x, y + 2, z)))):
                    continue
                retreat_columns.add((cx, cz))
                break

    cover = None
    canopy_spot = None
    for cell in candidates:
        if overlaps_player_aabb(cur, cell):
            continue
        spot = bare(observed(cell).get("name"))
        if spot not in AIR and (not clear_cover or cover is not None or spot not in PASSABLE_COVER):
            continue
        if _table_cell_blocked(state, "place", cell) or (spot not in AIR and _table_cell_blocked(state, "dig", cell)):
            continue
        cx, cy, cz = cell
        leaf_support = False
        below = (cx, cy - 1, cz)
        if not supported(below):
            sides = tuple((cx + ox, cy + oy, cz + oz) for ox, oy, oz in _BLOCK_FACES if oy != -1)
            snapshot = None
            if section_view:
                snapshot = section_mining_blocks(
                    ex, (p for p in sides if p not in snap), state=state,
                    dimension=st.get("dimension"), force=preserve_route,
                )
            if not any(supported(p, snapshot=snapshot) for p in sides):
                floor = observed(below)
                # A dry leaf block is a full collision block, but only use it as a
                # temporary floor anchor after the route-preserving live probe.
                leaf_support = preserve_route and bare(floor.get("name")).endswith("_leaves") and _dry_block(floor)
                if not leaf_support:
                    continue
        if not can_reach_block(ex, st, cell, passable=_TABLE_OPEN_CELLS,
                               reject_waterlogged=preserve_route, cache=snap):
            continue
        if len(retreat_columns) == 1 and (cx, cz) in retreat_columns:
            if not excluded:
                card_hit("C-303", "井下放台避开未记录的唯一干燥出口")
            continue
        if leaf_support:
            if canopy_spot is None or (spot in AIR and canopy_spot[1] not in AIR):
                canopy_spot = (list(cell), spot)
            continue
        if spot in AIR:
            return list(cell), spot
        cover = (list(cell), spot)
    if cover is None and canopy_spot is not None:
        card_hit("C-358", "常规承托缺失，选用经复查的干燥树叶作临时放台支撑")
        return canopy_spot
    return cover


def prepare_crafting_table_spot(
    ex: Executor, state: State, st: dict, *, clear_cover: bool = True,
    preserve_route: bool = False, expected_pos: Sequence[int] | None = None,
    excluded: Collection[Cell] = (), preserve_exit: bool = False,
) -> Generator[dict, None, Optional[list[int]]]:
    """Choose an adjacent supported spot without blocking reserved routes or the protected exit."""
    found = _find_adjacent_table_spot(
        ex, state, st, clear_cover=clear_cover, preserve_route=preserve_route, expected_pos=expected_pos,
        excluded=excluded, preserve_exit=preserve_exit,
    )
    if found is None:
        return None
    pos, spot = found
    if spot in PASSABLE_COVER:
        dug = attempt_cell_action(state, "dig", pos, lambda: ex.dig(pos, collect=False, retries=0))
        dim = bare(st.get("dimension")).strip().lower() or "overworld"
        voxel_cache_for(state).invalidate(pos, dimension=dim)
        yield rec("dig", dug, pos=pos, reason="clear_crafting_table_spot")
        _, cur, _ = _cur_status(ex, state)
        if overlaps_player_aabb(cur, pos) or _probe_name(ex, pos) not in AIR:
            return None
    return pos


def _soft_table_cell(ex: Executor, state: State, st: dict) -> Cell | None:
    cur = st.get("pos") or state.pos
    x, y, z = block_cell(cur)
    memo = memo_for(state)
    dim = state.world_scope()[0]
    cells = [(x + dx, y, z + dz) for dx, dz in CARDINALS]
    blocks = mining_blocks(ex, [p for cell in cells for p in (cell, *_climb_faces(cell))],
                           state=state, force=True)
    for cell in cells:
        bx, by, bz = cell
        block = blocks[cell]
        if (bare(block.get("name")) not in _SOFT_HAND_DIG or block.get("diggable") is False
                or overlaps_player_aabb(cur, cell) or is_protected_cell(cell)
                or memo.is_blocked(cell, dimension=dim)
                or _table_cell_blocked(state, "place", cell) or _table_cell_blocked(state, "dig", cell)):
            continue
        if (all(_dry_block(blocks[p]) for p in (cell, *_climb_faces(cell)))
                and bare(blocks[bx, by - 1, bz].get("name")) in _VALID_TABLE_SUPPORTS
                and bare(blocks[bx, by + 1, bz].get("name")) not in _FALLING_ROOF
                and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH, reject_waterlogged=True, cache=blocks)):
            return cell
    return None


def _clear_soft_table_spot(ex: Executor, state: State, st: dict) -> Generator[dict, None, list[int] | None]:
    if (cell := _soft_table_cell(ex, state, st)) is None:
        return None
    scope = state.world_scope()
    pos = list(cell)
    card_hit("C-165", "井下无镐时仅清一格已核验软块腾出放台位")
    try:
        dug = attempt_cell_action(state, "dig", cell, lambda: ex.dig(
            pos, collect=False, stop_on=("hurt", "death"), retries=0))
    except Replan as err:
        code, _ = failure(err)
        if _is_preemption(err) or code not in _STEP_DIG_ERRORS:
            raise
        yield rec("dig", pos=pos, error_code=code, reason="clear_soft_table_spot")
        return None
    voxel_cache_for(state).invalidate(pos, dimension=scope[0])
    yield rec("dig", dug, pos=pos, reason="clear_soft_table_spot")
    if cause := dug.get("interrupted_by"):
        raise Replan("工作台软块清理被中断") from ApiError("interrupted", str(cause))
    now, cur, _ = _cur_status(ex, state)
    if (state.world_scope() != scope or not _dry_stance(now) or overlaps_player_aabb(cur, cell)):
        return None
    floor = (cell[0], cell[1] - 1, cell[2])
    blocks = mining_blocks(ex, (cell, *_climb_faces(cell)), state=state, force=True)
    if (bare(blocks[cell].get("name")) in AIR
            and all(_dry_block(b) for b in blocks.values())
            and bare(blocks[floor].get("name")) in _VALID_TABLE_SUPPORTS
            and can_reach_block(ex, now, cell, reach=STATION_EYE_REACH, reject_waterlogged=True, cache=blocks)):
        return pos
    return None


def _place_local_crafting_table(
    ex: Executor, state: State, *, mine_local: bool = False,
    placement_pos: Cell | None = None,
    check_local_setup: Callable[[dict], None] | None = None,
    on_placed: Callable[[list[int]], None] | None = None,
) -> Generator[dict, None, Optional[list[int]]]:
    st, _, dim = _cur_status(ex, state)
    scope = state.world_scope()
    memo = memo_for(state)
    vc = voxel_cache_for(state)
    if mine_local and not _dry_stance(st):
        return None
    try:
        if mine_local:
            found = _find_adjacent_table_spot(ex, state, st, mine_local=True, force=True, expected_pos=placement_pos)
            pos = found[0] if found else None
            if pos is not None:
                base = block_cell(st.get("pos") or state.pos)
                if tuple(v - start for v, start in zip(pos, base)) in _TABLE_EXTRA:
                    card_hit("C-165", "使用近邻之外有支撑且可达的空气格放台")
        else:
            pos = yield from prepare_crafting_table_spot(ex, state, st)
    except Replan as err:
        code, _ = failure(err)
        if _is_preemption(err) or code not in _STEP_DIG_ERRORS:
            raise
        yield rec("dig", error_code=code, reason="clear_crafting_table_spot")
        return None
    if pos is None and placement_pos is None and mine_local and best_pickaxe(state) is None:
        if check_local_setup is not None:
            st, _, _ = _cur_status(ex, state)
            check_local_setup(st)
        pos = yield from _clear_soft_table_spot(ex, state, st)
    if pos is None and not mine_local and best_pickaxe(state) in STONE_OR_BETTER_PICKS:
        cur = state.pos
        x, y, z = block_cell(cur)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cand = [x + dx, y, z + dz]
            if overlaps_player_aabb(cur, cand) or _table_cell_blocked(state, "place", cand):
                continue
            column = ((cand[0], y - 1, cand[2]), (cand[0], y + 2, cand[2]),
                      (cand[0], y, cand[2]), (cand[0], y + 1, cand[2]))
            snapshot = section_mining_blocks(ex, column, state=state, dimension=dim, need_props=False)
            sup, roof, b0, b1 = (_probe_name(ex, c, snapshot=snapshot) for c in column)
            if any(kind not in AIR and _table_cell_blocked(state, "dig", cell)
                   for kind, cell in ((b0, column[2]), (b1, column[3]))):
                continue
            if sup in SOLID_SUPPORT and roof in SOLID_SUPPORT and b0 in (AIR | SOLID_SUPPORT) and b1 in (AIR | SOLID_SUPPORT):
                for cell in ([cand[0], y + 1, cand[2]], cand):
                    name = _probe_name(ex, cell)
                    if name not in AIR:
                        tool = _exit_conservation_pick(name, state.refresh_inventory(ex.client))
                        if tool is None:
                            yield from prepare_mining_pick(ex, state)
                        else:
                            card_hit("C-711", "临时工作台双格凹位指定石/铜镐")
                        dug = attempt_cell_action(
                            state, "dig", cell, lambda: ex.dig(cell, collect=True, tool=tool, retries=0))
                        vc.invalidate(cell, dimension=dim)
                        yield rec("dig", dug, pos=cell, reason="carve_table_niche")
                        _require_exit_dig_tool(dug, tool)
                _, cur, _ = _cur_status(ex, state)
                if overlaps_player_aabb(cur, cand):
                    continue
                if _probe_name(ex, cand) in AIR:
                    pos = cand
                break
    if pos is None or state.world_scope() != scope:
        return None
    if check_local_setup is not None:
        # A short approach or a yielded space-clearing action may change safety.
        st, _, _ = _cur_status(ex, state)
        check_local_setup(st)
    try:
        placed = attempt_cell_action(state, "place", pos, lambda: ex.place("crafting_table", pos=pos, retries=0))
    except Replan as err:
        if _is_preemption(err):
            raise
        code, _ = failure(err)
        if code == "unreachable_recent":
            return None
        yield rec("place", item="crafting_table", pos=pos, error_code=code)
        return None
    if (on_placed is not None and not placed.get("interrupted_by") and not placed.get("dimension_changed")
            and bare(placed.get("placed")) == "crafting_table" and placed.get("pos") == pos):
        on_placed(pos)
    vc.invalidate(pos, dimension=dim)
    yield rec("place", placed, item="crafting_table", pos=pos, reason="temp_crafting_table")
    state.refresh_inventory(ex.client)
    if mine_local:
        st, _, _ = _cur_status(ex, state)
        if (state.world_scope() != scope or not _dry_stance(st)
                or not can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, reject_waterlogged=True)):
            return None
    if _probe_name(ex, pos, force=mine_local) == "crafting_table":
        memo.record_station("crafting_table", pos, dimension=dim)
        memo.mark_reachable(pos, dimension=dim, category="station", block="crafting_table")
        return pos
    return None


def _table_route_failures(state: State) -> _TableRouteFailures:
    scope = state.world_scope()
    routes = _TABLE_ROUTE_FAILURES.get(state)
    if routes is None or routes.scope != scope:
        routes = _TABLE_ROUTE_FAILURES[state] = _TableRouteFailures(scope)
    now = monotonic()
    for key, until in tuple(routes.until.items()):
        if now >= until:
            del routes.until[key]
    return routes


def _require_table_route_scope(state: State, st: dict, routes: _TableRouteFailures) -> None:
    if state.world_scope() != routes.scope or st.get("alive") is False or st.get("ready") is False:
        raise Replan("找工作台时角色未就绪、死亡或切换维度，需重新核实")


def _approach_crafting_tables(
    ex: Executor, state: State, st: dict, candidates: Collection[Cell], routes: _TableRouteFailures,
) -> Generator[dict, None, list[int] | None]:
    from .workstations import verify_or_prune_station

    dim = routes.scope[0]
    memo = memo_for(state)
    for table in sorted(candidates, key=lambda p: eye_to_block_dist(st, p)):
        if craft_table_cooling(state, table):
            card_hit("C-307", "返表找台跳过仍在冷却的工作台")
            continue
        if eye_to_block_dist(st, table) > 96.0:
            continue
        pos = list(table)
        if can_reach_block(ex, st, pos, reach=STATION_EYE_REACH):
            if _probe_name(ex, pos, force=True) == "crafting_table":
                return pos
            verify_or_prune_station(ex, state, "crafting_table", pos, dimension=dim)
            continue

        if _table_cell_blocked(state, "move_to", table):
            continue
        origin = tuple(st.get("pos") or state.pos)
        now = monotonic()
        if any(t == table and until > now and math.dist(origin, stance) <= _TABLE_ROUTE_STANCE_RADIUS
               for (t, stance), until in routes.until.items()):
            continue
        if (not verify_or_prune_station(ex, state, "crafting_table", pos, dimension=dim)
                and table not in memo.stations("crafting_table", dimension=dim)):
            continue
        try:
            moved = attempt_cell_action(state, "move_to", table, lambda: _bounded_move_to(ex, pos, rng=2, timeout=30.0))
        except Replan as err:
            code = failure(err)[0]
            if _is_preemption(err) or code not in _ROUTE_ERRS:
                raise
            yield rec("move_to", pos=pos, error_code=code, reason="return_camp_table")
        else:
            yield rec("move_to", moved, pos=pos, reason="return_camp_table")
        st, cur, _ = _cur_status(ex, state)
        _require_table_route_scope(state, st, routes)
        if (can_reach_block(ex, st, pos, reach=STATION_EYE_REACH)
                and _probe_name(ex, pos, force=True) == "crafting_table"):
            return pos
        # 失败中也可能走了一段；下一个铁器目标常从这个落点起步。
        until = monotonic() + _TABLE_ROUTE_COOLDOWN_S
        routes.until[table, origin] = until
        routes.until[table, tuple(cur)] = until
    return None


def _nearby_exit_tables(ex: Executor) -> list[list[int]]:
    result = ex.client.find_blocks(types=["crafting_table"], radius=16, limit=5) or {}
    return [b["pos"] for b in result.get("blocks") or () if b.get("pos")]


def _existing_local_crafting_table(
    ex: Executor, state: State, st: dict, *, budget: _ExitWalkBudget | None = None,
    skip_scan: bool = False, allow_walk: bool = True,
    skip_table: Cell | None = None,
    check_local_setup: Callable[[dict], None] | None = None,
) -> Generator[dict, None, tuple[list[int] | None, dict, str]]:
    from .workstations import TEMP_STATION_PASSABLE

    cur = st.get("pos") or state.pos
    scope = state.world_scope()
    dim = scope[0]
    if not _dry_stance(st):
        return None, st, "当前不是安全干燥的工作站位"
    vc = voxel_cache_for(state)
    tables = [] if skip_scan else sorted(_nearby_exit_tables(ex), key=lambda p: eye_to_block_dist(st, p))
    if skip_table is not None:
        tables = [pos for pos in tables if block_cell(pos) != skip_table]
    available = [pos for pos in tables if not craft_table_cooling(state, pos)]
    if len(available) != len(tables):
        card_hit("C-307", "矿道补镐找台跳过仍在冷却的工作台")
        tables = available

    def reachable_table() -> list[int] | None:
        snapshot = section_mining_blocks(
            ex, (block_cell(p) for p in tables if eye_to_block_dist(st, p) <= TEMP_STATION_REACH),
            state=state, dimension=dim, force=True, need_props=False,
        )
        return next((p for p in tables if can_reach_block(
            ex, st, p, reach=TEMP_STATION_REACH, passable=TEMP_STATION_PASSABLE, reject_waterlogged=True,
        ) and _probe_name(ex, p, force=True, snapshot=snapshot) == "crafting_table"), None)

    if (pos := reachable_table()) is not None:
        return pos, st, ""
    stance = block_cell(cur)
    walk_s = _EXIT_WALK_S if budget is None else budget.timeout()
    if allow_walk and walk_s >= 1 and (budget is None or budget.remaining == 2):
        target = next((p for p in tables if not vc.is_unreachable(
            "mine_return_table", p, stance_cell=stance, dimension=dim,
        ) and not _table_cell_blocked(state, "move_to", p)), None)
        if target is not None:
            if check_local_setup is not None:
                st, cur, _ = _cur_status(ex, state)
                check_local_setup(st)
                stance = block_cell(cur)
            if budget is not None:
                budget.remaining -= 1
            card_hit("C-165", "井下步行接近眼距外的已观测工作台")
            yield from _try_move_wp(
                ex, state, target, rng=2, timeout=walk_s, reason="mine_return_local_table", track_cell=True,
            )
            st = state.st
            if state.world_scope() != scope or not _dry_stance(st):
                return None, st, "寻台后站位不安全"
            if (pos := reachable_table()) is not None:
                return pos, st, ""
            vc.mark_unreachable("mine_return_table", target, stance_cell=stance, dimension=dim, ttl_s=120)
    return None, st, f"无可用工作台（{'候选工作台不可达' if tables else '无备用台材料'}）"


def _local_crafting_table(
    ex: Executor, state: State, *, can_supply: bool, budget: _ExitWalkBudget | None = None,
    skip_scan: bool = False, allow_walk: bool = True,
    skip_table: Cell | None = None,
    placement_pos: Cell | None = None,
    check_local_setup: Callable[[dict], None] | None = None,
    on_placed: Callable[[list[int]], None] | None = None,
    ensure_table_space: Callable[[], Generator[dict, None, None]] | None = None,
) -> Generator[dict, None, tuple[list[int] | None, str]]:
    st, _, _ = _cur_status(ex, state)
    scope = state.world_scope()
    pos, st, reason = yield from _existing_local_crafting_table(
        ex, state, st, budget=budget, skip_scan=skip_scan, allow_walk=allow_walk, skip_table=skip_table,
        check_local_setup=check_local_setup,
    )
    if pos is not None:
        return pos, ""
    if not can_supply or state.world_scope() != scope or not _dry_stance(st):
        return None, reason
    if state.count("crafting_table") < 1:
        if check_local_setup is not None:
            st, _, _ = _cur_status(ex, state)
            check_local_setup(st)
        if (_find_adjacent_table_spot(ex, state, st, mine_local=True, force=True, expected_pos=placement_pos) is None
                and (placement_pos is not None or best_pickaxe(state) is not None or _soft_table_cell(ex, state, st) is None)):
            return None, "无可用工作台（放台空间不足）"
        if ensure_table_space is not None:
            check_craft_window_backoff(state, "crafting_table")
            yield from ensure_table_space()
        allow_slot_clear = ensure_table_space is None
        yield from _make_matching_planks(ex, state, 4, allow_slot_clear=allow_slot_clear)
        if check_local_setup is not None:
            st, _, _ = _cur_status(ex, state)
            check_local_setup(st)
        yield from craft_recipe(ex, state, "crafting_table", allow_slot_clear=allow_slot_clear)
    if state.world_scope() != scope:
        raise Replan("井下造台时角色死亡或切维")
    pos = yield from _place_local_crafting_table(
        ex, state, mine_local=True, check_local_setup=check_local_setup, on_placed=on_placed,
        placement_pos=placement_pos,
    )
    return (pos, "") if pos is not None else (None, "无可用工作台（放台空间不足）")


def ensure_crafting_table_ready(
    ex: Executor,
    state: State,
    *,
    reserve_planks: int = 0,
    skip_nearby_scan: bool = False,
    local_only: bool = False,
    placement_pos: Cell | None = None,
    check_local_setup: Callable[[dict], None] | None = None,
    on_placed: Callable[[list[int]], None] | None = None,
    ensure_table_space: Callable[[], Generator[dict, None, None]] | None = None,
    existing_only: bool = False,
) -> Generator[dict, None, Optional[list[int]]]:
    """优先使用固定居所的工作台；就地模式不返表或移往居所。"""
    from .home_room import active_home, ensure_home_fixture

    st, cur, dim = _cur_status(ex, state)
    room = active_home(state, st)
    sheltered = room is not None and shelter_at_stance(state, st) is not None
    stationary = local_only or sheltered
    if (room is not None and (not stationary or room.contains(cur))
            and not craft_table_cooling(state, room.crafting_table)):
        if check_local_setup is not None:
            check_local_setup(st)
        if not stationary:
            pos = yield from ensure_home_fixture(
                ex, state, room, "crafting_table", existing_only=existing_only, reserve_planks=reserve_planks,
            )
            if pos is None:
                st, _, dim = _cur_status(ex, state)
        elif not _dry_stance(st):
            pos = None
        elif (not sheltered and block_cell(cur) == room.stand and placement_pos is None
              and check_local_setup is None and ensure_table_space is None and on_placed is None):
            # At the designated tread the helper never walks or opens the entrance.
            pos = yield from ensure_home_fixture(
                ex, state, room, "crafting_table", existing_only=existing_only, reserve_planks=reserve_planks,
            )
        else:
            cell = room.crafting_table
            pos = (cell if can_reach_block(ex, st, cell, reach=STATION_EYE_REACH, reject_waterlogged=True)
                   and _probe_name(ex, cell, force=True) == "crafting_table" else None)
        if pos is not None:
            card_hit("C-1241", "复用固定居所工作台")
            return list(pos)

    if stationary:
        can_supply = False
        if not existing_only and room is None and not sheltered:
            state.refresh_inventory(ex.client)
            stock = _plank_types(state)
            can_supply = bool(state.count("crafting_table")) or (
                sum(stock) >= 4 + max(0, int(reserve_planks)) and max(stock) >= 4
            )
        pos, _ = yield from _local_crafting_table(
            ex, state, can_supply=can_supply, skip_scan=skip_nearby_scan,
            allow_walk=not sheltered and room is None, skip_table=room.crafting_table if room is not None else None,
            placement_pos=placement_pos,
            check_local_setup=check_local_setup, on_placed=on_placed, ensure_table_space=ensure_table_space,
        )
        return pos
    observed = {}
    if not skip_nearby_scan:
        observed = ex.client.find_blocks(types=["crafting_table"], radius=16, limit=5) or {}
    routes = _table_route_failures(state)
    _require_table_route_scope(state, st, routes)
    home_table = room.crafting_table if room is not None else None
    nearby = [cell for block in observed.get("blocks") or ()
              if isinstance(pos := block.get("pos"), list) and len(pos) == 3
              and (cell := block_cell(pos)) != home_table]
    if nearby:
        pos = yield from _approach_crafting_tables(ex, state, st, nearby, routes)
        if pos is not None:
            return pos

    underground = is_underground_in_mine(ex, state)
    memo = memo_for(state)
    camp = memo.get_camp(dimension=dim)
    known_tables = set(memo.stations("crafting_table", dimension=dim))
    if isinstance(camp, Mapping) and isinstance(camp.get("crafting_table"), (list, tuple)) and len(camp["crafting_table"]) >= 3:
        known_tables.add(block_cell(camp["crafting_table"]))
    if room is not None:
        known_tables.discard(room.crafting_table)

    # 1. 若背包已有工作台，或扣除目标配方所需木板后仍有 >=4 木板等价木材，优先就地合成并放置登记
    state.refresh_inventory(ex.client)
    table_planks = 4 + max(0, int(reserve_planks))
    can_make_local = room is None and not existing_only and (
        state.count("crafting_table") >= 1 or _plank_stock(state, include_inputs=True) >= table_planks
    )
    if not known_tables and (room is not None or not underground and not can_make_local):
        return None
    if can_make_local:
        if state.count("crafting_table") < 1:
            yield from _make_local_planks(ex, state, table_planks)
            yield from craft_recipe(ex, state, "crafting_table", goal_qty=1)
        if state.count("crafting_table") >= 1:
            placed_pos = yield from _place_local_crafting_table(ex, state, on_placed=on_placed)
            if placed_pos is not None:
                st, _, _ = _cur_status(ex, state)
                _require_table_route_scope(state, st, routes)
                if (can_reach_block(ex, st, placed_pos, reach=STATION_EYE_REACH)
                        and _probe_name(ex, placed_pos, force=True) == "crafting_table"):
                    return placed_pos

    # 2. 无法就地放台时：先沿共享主矿井/阶梯返回地表，再走向营地/已知工作台
    if underground:
        yield from return_to_surface_from_mine(ex, state)
    st, _, _ = _cur_status(ex, state)
    _require_table_route_scope(state, st, routes)
    return (yield from _approach_crafting_tables(ex, state, st, known_tables, routes))
