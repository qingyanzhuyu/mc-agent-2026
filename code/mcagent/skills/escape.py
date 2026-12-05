"""水体/岩浆/火焰/敌对生物紧急脱困原语（L2）。

所有阻塞动作均通过 `Executor` 发出，遵守"一次动作后立即 yield 一条记录"契约；
地形扫描使用 §3.4.1，缺失名称或状态时退回单块观察。安全抢占 `Replan` 立即原样上抛。
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import cache as memoize
from itertools import chain, groupby, islice
from typing import TYPE_CHECKING, Any, Callable, Generator, Literal, Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import FATAL, ApiError, Client, _is_falling_block
from ..runtime import (
    CONTACT_FIRE_BLOCKS, Replan, _dry_grounded, effective_hostile_flee_dist, fire_contact_cells,
    has_equipped_armor, lower_melee_out_of_reach, safety_proximity_hostile,
)
from . import nav, nav_control
from .base import Skill, failure, rec
from .block_table import BLOCK_TABLE
from .camp_plan import is_protected_cell
from .items import (
    AIR, NAV_FAIL_CODES, PICKAXE_ORDER, bare, best_pickaxe, is_clear_space, is_safe_solid_floor,
    pick_placeable, total_placeable,
)
from .lava_safety import LAVA_BLOCKS, UNVERIFIED_LAVA_BUFFER, lava_buffer_cells, retreat_from_lava
from .mining import SOLID_SUPPORT
from .ocean_surface import SEA_SURFACE_Y, deep_ocean_surface_keys
from .sightline import (
    DIG_EYE_REACH, block_cell, can_reach_block, eye_height, eye_pos, eye_to_block_dist, foot_center, voxel_line_cells,
)
from .terrain_scan import OCCLUDED, has_terrain_view, section_block, section_names, terrain_block, terrain_blocks
from .tunnel_seal import TunnelSeal, protected_tunnel_seal, tunnel_hostile_isolated
from .voxel_cache import get_block_snapshot, has_batch_get_blocks, voxel_cache_for
from .world_memo import (
    BIOME_BLOCK_FINGERPRINTS, is_water_bucket_source, memo_for, nearest_water_source,
)

if TYPE_CHECKING:
    from ..runtime import Executor, InWallHurt, State
    from .safety_escape import BlockReader

Cell = tuple[int, int, int]
_CoveredSupport = Literal["floor", "deep_water"]
PLACE_EYE_REACH: float = DIG_EYE_REACH
_OBSERVED_HALF_WIDTH = 0.35  # 0.3 player half-width + 0.05 status rounding (§3.1).
_WATER_BLOCKS = frozenset({"water", "flowing_water", "bubble_column"})
_COVERED_AIR = AIR - {"void_air"}
_COVERED_CLEAR = _COVERED_AIR | _WATER_BLOCKS
_NO_COVERED_EXIT = "上浮未完成：实心顶板下无已验证脱险路径"
_FLUID_OR_FIRE = _WATER_BLOCKS | {"lava", "flowing_lava", "fire", "soul_fire"}
_RANGED_HOSTILES = frozenset({"skeleton", "stray", "bogged", "pillager", "parched"})
_FAST_PURSUERS = frozenset({"spider", "cave_spider", "baby_zombie"})
_SOFT_OVERHANG = frozenset({
    "dirt", "grass_block", "coarse_dirt", "rooted_dirt",
    "sand", "red_sand", "clay", "mud", "gravel", "snow", "snow_block",
})
_COVERED_SOIL = frozenset({"dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mycelium", "clay", "mud"})
_COVERED_ROCK = frozenset({
    "stone", "andesite", "diorite", "granite", "deepslate", "cobblestone", "sandstone", "red_sandstone", "tuff",
})
_COVERED_ICE = frozenset({"ice", "packed_ice", "blue_ice"})
_COVERED_HARD_ICE = _COVERED_ICE - {"ice"}
_COVERED_SNOW = frozenset({"snow", "snow_block"})
_COVERED_FROZEN = _COVERED_ICE | _COVERED_SNOW
_COVERED_ROOF = _COVERED_SOIL | _COVERED_ROCK | _COVERED_FROZEN | {"gravel"}
_COVERED_LOCAL_RADIUS = 4  # Five columns from the starting column, inclusive.
_COVERED_SWIM_RADIUS = 10
_COVERED_LOCAL_RISE = 2
_COVERED_EXTENDED_RISE = 4
_COVERED_MAX_DIVE = 2
_COVERED_MAX_PROBES = 2
_UNSTABLE_SHORE = frozenset({"sand", "red_sand", "gravel"})
_CARDINALS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
_SWIM_YAWS: tuple[float, ...] = (0.0, math.pi / 2, math.pi, -math.pi / 2)
_BLIND_SWIM_LEG_PULSES = 4
_SHORELESS_RADIUS = 16.0  # Matches the offshore shore radar, not the current foot cell.
_SHORELESS_WINDOW_S = 30.0
_SHORELESS_COOLDOWN_S = 60.0
_SHORELESS_MAX_COOLDOWN_S = 300.0
_RESURFACE_RADIUS = 2.0
_BLIND_SWIM_TURN = math.pi * (3 - math.sqrt(5))  # Golden angle: successive legs do not close a square.
_SPAWN_LAST_RESORT_LEGS = 4  # Blind legs without any lead before the recorded respawn platform is admissible again.
_SPAWN_BANK_RADIUS = 2  # The recorded respawn cell can sit at a corner of its own platform.
_SPAWN_BANK_COOLDOWN_S = 120.0  # A failed ladder or Y=64 pathfind must not re-target the platform every dispatch.
# The offshore radar only sees 16 m of water.  Beyond it the memo already knows
# where the explored land is; a camp/bed/table or a land-biome landmark is a
# verified-observation bearing, not a guessed coordinate (see `_memo_land_bearing`).
_MEMO_LAND_MIN_DIST = 16.0
_MEMO_LAND_MAX_DIST = 96.0
_MEMO_LAND_MAX_RISE = 24  # A land record inside a deep cave is not a swim target.
_MEMO_LAND_MAX_DROP = 6
_MEMO_LAND_RECHECK_S = 5.0
_MEMO_LAND_ARRIVE_DIST = 3.0
_MEMO_LAND_SWITCH_RATIO = 1.5  # Keep the current bearing unless another lead is much closer.
_MEMO_LAND_PLATFORM_RADIUS = 6  # Same-platform records share the floating slab's footprint.
_MEMO_LAND_LANDMARK_KINDS: tuple[str, ...] = tuple(sorted(
    (set(BIOME_BLOCK_FINGERPRINTS) - {"warm_ocean_ruins"})
    | {"village", "pillager_outpost", "bee_nest"},
))
_SWIM_DETOURS = (0.0, math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2)
_NIGHT_OPEN_WATER_RADIUS = 5
_NIGHT_SWIM_EXTRA_PULSES = 30
_SPAWN_NEAR_DIST = 3.5
_SPAWN_RETREAT_DIST = 2.5
_SPAWN_MIN_SWIM_ADVANCE = 0.3
_SPAWN_RETREAT_TURNS = (0.0, math.pi / 2, -math.pi / 2)
_SHORE_RADAR_TYPES = (
    "grass_block", "dirt", "coarse_dirt", "podzol", "mycelium", "mud",
    "sand", "red_sand", "gravel", "stone", "sandstone", "red_sandstone", "clay",
)
_HIGH_SHORE_OFFSETS = (3, 4)  # Bearings, never pathfinder destinations from the waterline.
_SHORE_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    sorted(
        ((dx, dz) for dx in range(-6, 7) for dz in range(-6, 7) if (dx, dz) != (0, 0)),
        key=lambda d: (max(abs(d[0]), abs(d[1])), d[0] * d[0] + d[1] * d[1]),
    )
)
_FLEE_DIRECTIONS = tuple(
    (math.cos(i * math.pi / 6.0), math.sin(i * math.pi / 6.0)) for i in range(12)
)
_WATER_DIRECTION_PENALTY = 22.0
FLEE_MIN_HORIZONTAL_PROGRESS = 0.35
FLEE_RELOCATE_MIN_HORIZONTAL = 2.0
_TUNNEL_TIMEOUT_WINDOW_S = 30.0
_TUNNEL_TIMEOUT_RADIUS = 6.0
_CreeperRoute = tuple[tuple[str, int, int], int, int]


@dataclass(frozen=True, slots=True)
class _TunnelTimeout:
    route: _CreeperRoute
    origin: tuple[float, float, float]
    until: float


_tunnel_timeouts: WeakKeyDictionary[State, _TunnelTimeout] = WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class _MeleeAttempt:
    world: tuple[tuple[str, int, int], int]
    entity_id: int
    pos: tuple[float, float, float]
    until: float


_MELEE_RETRY_S = 3.0
_pushback_attempts: WeakKeyDictionary[State, _MeleeAttempt] = WeakKeyDictionary()
_counterattack_attempts: WeakKeyDictionary[State, _MeleeAttempt] = WeakKeyDictionary()


@dataclass(slots=True)
class _SpawnRetreat:
    origin: tuple[float, float, float]
    away_yaw: float
    turn: int = 0
    cleared: bool = False

    @property
    def yaw(self) -> float:
        return math.remainder(self.away_yaw + _SPAWN_RETREAT_TURNS[self.turn], math.tau)


@dataclass(slots=True)
class _OpenWaterSearch:
    scope: tuple[str, int, int]
    blind_yaw: float = 0.0
    blind_pulses: int = 0
    blind_legs: int = 0
    spawn_last_resort: bool = False
    spawn_failed_until: float = 0.0
    detour_idx: int = 0
    scan_origin: tuple[float, float, float] | None = None
    rescan_at: float = 0.0
    shore: Cell | None = None
    recent_shore: Cell | None = None
    spawn_stalled: bool = False
    spawn_retreat: _SpawnRetreat | None = None
    bypassed_shore: Cell | None = None
    memo_guide: Cell | None = None
    memo_recheck_at: float = 0.0
    shoreless_origin: tuple[float, float, float] | None = None
    shoreless_until: float = 0.0
    shoreless_delay_s: float = 0.0
    shoreless_recheck_at: float = 0.0
    resurface_origin: tuple[float, float, float] | None = None
    last_resurface_at: float = 0.0
    resurface_count: int = 0


_OPEN_WATER_SEARCHES: WeakKeyDictionary[State, _OpenWaterSearch] = WeakKeyDictionary()
_WATER_STEP_BACKOFF_S = 20.0


@dataclass(slots=True)
class _WaterStepBackoff:
    scope: tuple[str, int, int]
    pending: dict[Cell, float] = field(default_factory=dict)
    blocked: dict[Cell, float] = field(default_factory=dict)


_WATER_STEP_BACKOFF: WeakKeyDictionary[State, _WaterStepBackoff] = WeakKeyDictionary()


@dataclass(slots=True)
class _CoveredWaterRecovery:
    scope: tuple[str, int, int]
    cell: Cell
    checked_cell: Cell | None = None
    recheck_at: float = 0.0


_COVERED_WATER_RECOVERY: WeakKeyDictionary[State, _CoveredWaterRecovery] = WeakKeyDictionary()


def _remember_covered_water(state: State, st: dict, dim: str) -> None:
    if _water_escape_active(st, dim) and (st.get("in_water") or st.get("submerged")):
        if (pos := _valid_vec3(st.get("pos"))) is not None:
            _COVERED_WATER_RECOVERY[state] = _CoveredWaterRecovery(state.world_scope(), block_cell(pos))


def covered_water_recovery_pending(state: State) -> bool:
    recovery = _COVERED_WATER_RECOVERY.get(state)
    if recovery is None:
        return False
    st = state.st
    from .aquatic_swim import fishing_surface_override

    if fishing_surface_override(state, st) is False:
        card_hit("C-1252", "主动捞鱼接管当前水路，不接续旧的有顶登岸任务")
        return False
    pos = _valid_vec3(st.get("pos"))
    if (pos is not None and recovery.scope == state.world_scope()
            and (st.get("in_water") or st.get("submerged"))
            and _in_covered_bounds(block_cell(pos), recovery.cell, _COVERED_LOCAL_RADIUS)):
        return True
    _COVERED_WATER_RECOVERY.pop(state, None)
    return False


def _water_step_backoff(state: State, *, create: bool = False) -> _WaterStepBackoff | None:
    backoff = _WATER_STEP_BACKOFF.get(state)
    if backoff is None and not create:
        return None
    scope = state.world_scope()
    if backoff is not None and backoff.scope != scope:
        del _WATER_STEP_BACKOFF[state]
        backoff = None
    if backoff is None and create:
        backoff = _WATER_STEP_BACKOFF[state] = _WaterStepBackoff(scope)
    if backoff is not None:
        now = time.monotonic()
        for entries in (backoff.pending, backoff.blocked):
            for cell in [cell for cell, until in entries.items() if now >= until]:
                del entries[cell]
    return backoff


def _remember_water_step(state: State, cache: Any, dim: str, cell: Cell) -> None:
    cache.invalidate(cell, dimension=dim)
    backoff = _water_step_backoff(state, create=True)
    assert backoff is not None
    backoff.pending[cell] = time.monotonic() + _WATER_STEP_BACKOFF_S


def clear_pending_water_steps(state: State) -> None:
    if (backoff := _WATER_STEP_BACKOFF.get(state)) is not None:
        backoff.pending.clear()


def _back_off_water_steps(state: State, st: dict, dim: str) -> None:
    if not st.get("submerged") or not _water_escape_active(st, dim):
        return
    backoff = _water_step_backoff(state)
    pos = _valid_vec3(st.get("pos"))
    if backoff is None or not backoff.pending or pos is None:
        return
    fx, fy, fz = block_cell(pos)
    for cell in tuple(backoff.pending):
        x, y, z = cell
        if abs(x - fx) <= 1 and abs(z - fz) <= 1 and 1 <= y - fy <= 4:
            del backoff.pending[cell]
            backoff.blocked[cell] = time.monotonic() + _WATER_STEP_BACKOFF_S
            card_hit("C-526", "垫脚后仍困水下，将附近失败放置格跨派发短期拉黑")


def _open_water_search(state: "State") -> _OpenWaterSearch:
    scope = state.world_scope()
    search = _OPEN_WATER_SEARCHES.get(state)
    if search is None or search.scope != scope:
        search = _OPEN_WATER_SEARCHES[state] = _OpenWaterSearch(scope)
    return search


def bypassed_ocean_bank(state: "State") -> Cell | None:
    """Observed floating bank from this swim, for the ocean departure handoff."""
    search = _OPEN_WATER_SEARCHES.get(state)
    if search is not None and search.scope == state.world_scope():
        return search.bypassed_shore
    return None


def _near_shoreless_origin(search: _OpenWaterSearch, pos: tuple[float, float, float]) -> bool:
    origin = search.shoreless_origin
    return (origin is not None
            and abs(pos[1] - origin[1]) <= 1.5
            and math.hypot(pos[0] - origin[0], pos[2] - origin[2]) < _SHORELESS_RADIUS)


def open_water_surface_cooling(
    state: "State", st: Mapping[str, Any], *, read_block: BlockReader | None = None,
) -> bool:
    """A shore miss defers landing, including an observed breathable sea-level swell."""
    search = _OPEN_WATER_SEARCHES.get(state)
    if search is None or search.scope != state.world_scope():
        return False
    if st.get("in_water") is False and st.get("on_ground") is True:
        search.shoreless_origin = None
        search.resurface_origin = None
        return False
    if (search.shoreless_delay_s <= 0 or time.monotonic() >= search.shoreless_until
            or st.get("in_water") is not True or (pos := _valid_vec3(st.get("pos"))) is None):
        return False
    from .aquatic_swim import fishing_surface_override

    if fishing_surface_override(state, st) is False:
        card_hit("C-1252", "主动捞鱼期间不重派旧的开阔水域登岸任务")
        return False
    if st.get("submerged") is True:
        from .safety_escape import ocean_swell

        origin = search.shoreless_origin
        return (origin is not None and math.hypot(pos[0] - origin[0], pos[2] - origin[2]) < _SHORELESS_RADIUS
                and ocean_swell(st, read_block))
    return st.get("submerged") is False and _near_shoreless_origin(search, pos)


def _breathing_at_surface(ex: "Executor", st: dict) -> bool:
    from .safety_escape import _read_head_cell, head_in_water

    return (st.get("in_water") is True and st.get("submerged") is False
            and head_in_water(st, lambda cell: _read_head_cell(ex.client, cell)) is not True)


def _same_resurface_site(pos: tuple[float, float, float], origin: tuple[float, float, float]) -> bool:
    return math.hypot(pos[0] - origin[0], pos[2] - origin[2]) < _RESURFACE_RADIUS


def _note_cooling_resurface(
    search: _OpenWaterSearch, pos: tuple[float, float, float],
) -> tuple[int, tuple[float, float, float]]:
    now = time.monotonic()
    origin = search.resurface_origin
    if (origin is None or now - search.last_resurface_at >= _SHORELESS_WINDOW_S
            or not _same_resurface_site(pos, origin)):
        origin = search.resurface_origin = pos
        search.resurface_count = 0
    search.last_resurface_at = now
    search.resurface_count += 1
    return search.resurface_count, origin


def _note_shoreless_surface(search: _OpenWaterSearch, pos: tuple[float, float, float], *, immediate: bool) -> None:
    now = time.monotonic()
    delay = search.shoreless_delay_s
    # An ordinary first miss expires in 30 s; a failed probe shortly after cooldown
    # instead lengthens it. This bounds retries even over an entire soak segment.
    if (not _near_shoreless_origin(search, pos)
            or now >= search.shoreless_until + (_SHORELESS_WINDOW_S if delay else 0.0)):
        search.shoreless_origin = pos
        search.shoreless_delay_s = _SHORELESS_COOLDOWN_S if immediate else 0.0
        search.shoreless_until = now + (search.shoreless_delay_s or _SHORELESS_WINDOW_S)
        if immediate:
            card_hit("C-1033", "夜间上浮后已查无可达岸，直接进入开阔水域退避")
    elif not delay or now >= search.shoreless_until:
        delay = min(_SHORELESS_MAX_COOLDOWN_S, max(_SHORELESS_COOLDOWN_S, delay * 2))
        search.shoreless_origin = pos
        search.shoreless_until = now + delay
        search.shoreless_delay_s = delay
        card_hit("C-730", f"同一开阔水域仍无可达岸且已能呼吸，登岸退避 {delay:g} 秒")


def open_water_shore_available(state: "State", read_block: BlockReader | None) -> bool:
    """During shore backoff, admit a bounded recheck for a new nearby tread or step support."""
    search = _OPEN_WATER_SEARCHES.get(state)
    now = time.monotonic()
    if read_block is None or search is None or now < search.shoreless_recheck_at:
        return False
    if (pos := _valid_vec3(state.st.get("pos"))) is None:
        return False
    search.shoreless_recheck_at = now + 20.0
    x, _, z = block_cell(pos)
    y = SEA_SURFACE_Y - 1
    columns = [(x + dx, z + dz) for _, dx, dz in _shore_columns(1)]
    view = state.terrain_view
    names = view.prefetch_names((a, h, b) for a, b in columns for h in range(y - 1, y + 4)) if view else {}

    @memoize
    def read(cell):
        if (block := section_block(names, cell, need_props=_wet_or_snow_props, opaque=False)) is not None:
            return block
        try:
            return read_block(cell)
        except ApiError as err:
            if err.kind == FATAL:
                raise
            return None

    can_place = total_placeable(state) > 0
    for a, b in columns:
        if any(_is_dry_standable(None, None, (a, h, b), "overworld", read=read) for h in (y + 1, y + 2)):
            return True
        if (can_place and (a == x or b == z) and _covered_block_name(read((a, y, b))) in _WATER_BLOCKS
                and _covered_floor(read((a, y - 1, b)))
                and all(_covered_block_name(read((a, h, b))) in _COVERED_AIR for h in (y + 1, y + 2))):
            return True
    return False


def _is_preemption(err: BaseException) -> bool:
    code, _ = failure(err)
    return code in ("replan", "interrupted") or "抢占" in str(err)


def _is_soft_overhang(name: str) -> bool:
    return name in _SOFT_OVERHANG or (name.endswith("_leaves") and len(name) > len("_leaves"))


def _is_water_cell(blk: Optional[dict]) -> bool:
    if not isinstance(blk, dict):
        return False
    return (nav_control.is_water_block(bare(blk.get("name")))
            or (blk.get("properties") or {}).get("waterlogged") in (True, "true"))


def _valid_vec3(pos: Any) -> Optional[tuple[float, float, float]]:
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return None
    vals = pos[:3]
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
        return None
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def _is_solid_wall_block(blk: Optional[dict]) -> bool:
    if not isinstance(blk, dict):
        return False
    name = bare(blk.get("name")).strip().lower()
    if not name or name in AIR or name in _FLUID_OR_FIRE or is_clear_space(blk):
        return False
    return True


def _refresh_status(ex: "Executor", state: "State") -> dict:
    return state.refresh_status(ex.client, max_age_s=0) or {}


def _read_block(
    cache: Any, client: Any, cell: Cell, dim: str, *, fresh: bool = False, section_attempted: bool = False,
) -> Optional[dict]:
    try:
        if section_attempted:
            # Keep the single-cell reader's distinction between a local error and {}.
            blk = client._read_block(cell, use_cache=not fresh, dimension=dim, terrain_fallback=True)
        elif fresh:
            blk = client.get_block(list(cell), use_cache=False)
        else:
            blk = cache.get_block(client, list(cell), dimension=dim)
    except ApiError as err:
        if err.code in ("not_loaded", "not_ready"):
            return None
        raise
    return blk if isinstance(blk, dict) else None


def _read_dig_block(cache: Any, client: Any, cell: Cell, dim: str) -> Optional[dict]:
    view_enabled = has_terrain_view(client)
    return _read_block(cache, client, cell, dim, fresh=view_enabled, section_attempted=view_enabled)


def _prefetch_legacy(client: Any, cache: Any, cells: Sequence[Cell], dim: str) -> None:
    if not cells or not has_batch_get_blocks(client) or not callable(getattr(cache, "get_blocks_batch", None)):
        return
    try:
        cache.get_blocks_batch(client, cells, dimension=dim)
    except ApiError as err:
        if err.code in ("not_loaded", "not_ready", "unsupported_api", "unknown_api"):
            return
        raise


def _snow_props(name: str) -> bool:
    return name == "snow"



def is_dry_landing(st: Mapping[str, Any]) -> bool:
    return (st.get("on_ground") is True and st.get("alive") is not False and st.get("ready") is not False
            and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle")))


def has_landing_support(client: Any, st: Mapping[str, Any], *, cache: Any = None) -> bool:
    if (pos := _valid_vec3(st.get("pos"))) is None:
        return False
    x, y, z = block_cell(pos)
    under = terrain_block(client, (x, y - 1, z), cache=cache, dimension=str(st.get("dimension") or "overworld"),
                          reason="坠落风险下当前支撑", need_props=_snow_props, opaque=False)
    return bare(under.get("name")) not in (OCCLUDED, "unknown") and is_safe_solid_floor(under)


def _wet_or_snow_props(name: str) -> bool:
    # Named water already resolves the wet test; snow needs its layers for clearance.
    return name != OCCLUDED and not nav_control.is_water_block(name)


def _covered_props(name: str) -> bool:
    # This decision tests water occupancy, not the water's level.
    return name != OCCLUDED and name not in _WATER_BLOCKS


def _terrain_reader(
    client: Any, cache: Any, dim: str, cells: Iterable[Cell], *, reason: str,
    need_props: bool | Callable[[str], bool] = _covered_props, opaque: bool = True,
    fresh: bool = False, prefetch_legacy: bool = False, names: Mapping[Cell, str] | None = None,
) -> Callable[[Cell], Optional[dict]]:
    """Pin one read phase, preserving lazy single-cell fallback and its errors."""
    if not has_terrain_view(client):
        if prefetch_legacy:
            _prefetch_legacy(client, cache, list(cells), dim)

        def read_legacy(cell: Cell) -> Optional[dict]:
            return _read_block(cache, client, cell, dim, fresh=fresh)

        return memoize(read_legacy) if fresh else read_legacy
    if names is None:
        names = section_names(client, cells, reason=reason, dimension=dim, force=fresh)

    @memoize
    def read(cell: Cell) -> Optional[dict]:
        if (block := section_block(names, cell, need_props=need_props, opaque=opaque)) is not None:
            return block
        return _read_block(cache, client, cell, dim, fresh=fresh, section_attempted=True)

    return read


def _dry_shore_space(block: Optional[dict]) -> bool:
    return bool(block and bare(block.get("name")) != "void_air" and not _is_water_cell(block)
                and is_clear_space(block))


def _shore_space_name(name: str) -> bool:
    # Snow's default is only a candidate; the exact layers are checked below.
    return name != "void_air" and is_clear_space(name)


def _is_dry_standable(
    cache: Any, client: Any, cell: Cell, dim: str, *,
    read: Callable[[Cell], Optional[dict]] | None = None, fresh: bool = False,
) -> bool:
    sx, sy, sz = cell
    floor, head = (sx, sy - 1, sz), (sx, sy + 1, sz)
    if read is None:
        read = _terrain_reader(client, cache, dim, (cell, floor, head), reason="干燥立足格",
                               need_props=_wet_or_snow_props, fresh=fresh, opaque=not fresh)
    body = read(cell)
    if not _dry_shore_space(body):
        return False
    below = read(floor)
    if bare((below or {}).get("name")) == OCCLUDED and has_terrain_view(client):
        # The floor must be safe and dry, not merely opaque at the expected height.
        below = _read_block(cache, client, floor, dim, fresh=fresh, section_attempted=True)
    if _is_water_cell(below) or not is_safe_solid_floor(below):
        return False
    return _dry_shore_space(read(head))


def _exec_step(
    op: str, call: Callable[[], dict], *, on_ok: Optional[Callable[[], None]] = None, **fields: Any,
) -> Generator[dict, None, bool]:
    try:
        res = call()
        if on_ok is not None:
            on_ok()
        yield rec(op, res, **fields)
        return True
    except Replan as err:
        if _is_preemption(err):
            raise
        yield rec(op, error_code=failure(err)[0], **fields)
        return False


def _call_move_once(
    ex: "Executor", target_pos: list[float], *, rng: float, timeout: float, stop_on: tuple[str, ...] = ("death",),
) -> dict:
    try:
        return ex.move_to(pos=target_pos, rng=rng, timeout=timeout, retries=0, stop_on=stop_on)
    except TypeError:
        try:
            return ex.move_to(pos=target_pos, rng=rng, timeout=timeout, retries=0)
        except TypeError:
            return ex.move_to(pos=target_pos, rng=rng)


def _move_to_bounded(ex: "Executor", target_pos: list[float], **kwargs: Any) -> Generator[dict, None, bool]:
    return not (yield from _move_to_error(ex, target_pos, **kwargs))


def _move_to_error(
    ex: "Executor",
    target_pos: list[float],
    *,
    rng: float = 1,
    timeout: float = 15.0,
    stop_on: tuple[str, ...] = ("death",),
    retry_busy: Optional[Callable[[], bool]] = None,
    **fields: Any,
) -> Generator[dict, None, str]:
    # 默认使用 stop_on=("death",)：逃离怪群/岩浆/火焰时挨一下或受灼烧绝不能中途停步；
    # 无怪上岸寻路可传 stop_on=("hurt", "death")，一旦中途遭偷袭立即打断并移交敌怪逃离。
    for attempt in range(2):
        try:
            res = _call_move_once(ex, target_pos, rng=rng, timeout=timeout, stop_on=stop_on)
            yield rec("move_to", res, pos=target_pos, **fields)
            return ""
        except Replan as err:
            if _is_preemption(err):
                raise
            code, _ = failure(err)
            if code == "busy" and attempt == 0:
                yield rec("move_to", pos=target_pos, error_code="busy", **fields)
                if retry_busy is not None and not retry_busy():
                    return code
                stop_fn = getattr(ex, "stop", None)
                if callable(stop_fn):
                    stop_fn(raise_on_error=False)
                continue
            if code in NAV_FAIL_CODES or code == "timeout" or ("hurt" in stop_on and code == "interrupted"):
                yield rec("move_to", pos=target_pos, error_code=code, **fields)
                return code
            raise
    return "busy"


def _control_step(ex: "Executor", *, record_extra: Optional[dict[str, Any]] = None, **kwargs: Any) -> Generator[dict, None, tuple[bool, str]]:
    kwargs.setdefault("stop_on", ("death",))
    extra = dict(record_extra or {})
    try:
        res = ex.control(**kwargs)
        yield rec("control", res, **{k: v for k, v in kwargs.items() if k in ("yaw", "ms")}, **extra)
        return True, ""
    except AttributeError:
        yield rec("control", error_code="unsupported_api", **extra)
        return False, "unsupported_api"
    except Replan as err:
        if _is_preemption(err):
            raise
        code, _ = failure(err)
        yield rec("control", error_code=code, **extra)
        return False, code


def _find_soft_overhang(
    ex: "Executor", st: dict, cache: Any, dim: str, tried_digs: set[Cell], tried_places: set[Cell],
) -> Optional[Cell]:
    if not st.get("submerged"):
        return None  # A bank overhang is not an emergency roof while we can breathe.
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return None
    fx, fy, fz = block_cell(pos)
    reason = "松软顶板和上方净空"
    view_enabled = has_terrain_view(ex.client)
    names = section_names(ex.client, ((fx, y, fz) for y in range(fy + 1, fy + 8)),
                          dimension=dim, reason=reason, force=view_enabled)
    read = _terrain_reader(ex.client, cache, dim, (), names=names, reason=reason,
                           opaque=False, fresh=view_enabled)
    y0: Optional[int] = None
    for y in range(fy + 1, fy + 5):
        name = _covered_block_name(read((fx, y, fz)))
        if not name or name == "void_air":
            return None
        if name not in _COVERED_CLEAR:
            y0 = y
            break
    if y0 is None:
        return None
    lowest = (fx, y0, fz)
    if lowest in tried_places:
        card_hit("C-379", "软顶扫描跳过本轮垫脚格")
        return None
    if lowest in tried_digs:
        return None
    lowest_block = None
    for k in range(4):
        cell = (fx, y0 + k, fz)
        blk = read(cell)
        name = _covered_block_name(blk)
        if k < 3 and _is_soft_overhang(name):
            if "diggable" not in blk and names.get(cell) not in (None, OCCLUDED):
                blk = _read_dig_block(cache, ex.client, cell, dim)
                name = _covered_block_name(blk)
            if _is_soft_overhang(name) and blk.get("diggable") is not False:
                if is_protected_cell(cell):
                    card_hit("C-714", "跳过保护区内的松软水下顶板")
                    return None
                if k == 0:
                    lowest_block, lowest_name = blk, name
                continue
        if lowest_block is None or name not in _COVERED_AIR:
            return None
        if not can_reach_block(ex, st, lowest, passable=_COVERED_CLEAR, reject_waterlogged=True,
                               face_fallback=False, cache={lowest: lowest_block}):
            card_hit("C-1160", "松软顶板未通过眼距和视线复核，跳过破拆")
            return None
        unstable = lowest_name in _UNSTABLE_SHORE
        hostile = st.get("nearest_hostile")
        dist = hostile.get("dist") if isinstance(hostile, dict) else None
        prefer_swim = (
            not unstable and type(dist) in (int, float) and dist <= 3.5 and bare(hostile.get("name")) == "drowned"
            and st.get("on_ground") is not True and nav_control.available(ex)
            and _over_deep_water(ex, cache, dim, (fx, fy, fz))
        )
        if (prefer_swim or unstable) and (
            _find_covered_water_exit(ex, st, cache, dim, origin=(fx, fy, fz)) is not None
        ):
            if prefer_swim:
                card_hit("C-1160", "近身水鬼下脚无实底，沿已核验水路绕过松软顶板")
            else:
                card_hit("C-367", "沙顶下已有可验证的呼吸通道，绕行而不挖沙")
            return None
        if unstable:
            card_hit("C-367", "无已验证呼吸通道，保留溺水时的松软顶板破拆")
        return lowest
    return None


def _break_soft_overhang(ex: "Executor", cache: Any, dim: str, cell: Cell) -> Generator[dict, None, bool]:
    dig_pos = list(cell)
    card_hit("C-1160", "原地破拆已核验的松软顶板，受伤不中断且不寻路拾取")
    return (yield from _exec_step(
        "dig", lambda: ex.dig(dig_pos, collect=False, stop_on=("death",), retries=0),
        on_ok=lambda: cache.invalidate(cell, dimension=dim), pos=dig_pos,
    ))


def _shore_columns(max_radius: int) -> Iterator[tuple[int, int, int]]:
    for dx, dz in _SHORE_OFFSETS:
        ring = max(abs(dx), abs(dz))
        if ring > max_radius:
            break
        yield ring, dx, dz


def _standable_shores(
    ex: "Executor", cache: Any, dim: str, cells: list[Cell], names: Mapping[Cell, str] | None = None,
    *, section_only: bool = False,
) -> Iterator[Cell]:
    reason = "干岸候选脚格、支撑及净空"
    if names is None:
        names = section_names(ex.client, ((x, y + dy, z) for x, y, z in cells for dy in (0, -1, 1)),
                              dimension=dim, reason=reason)
    if section_only:
        # Past the old RPC budget, consider only fully observed stances.
        def observed(cell: Cell) -> Optional[dict]:
            return section_block(names, cell, need_props=_wet_or_snow_props, opaque=False)

        for x, y, z in cells:
            below = observed((x, y - 1, z))
            if (is_safe_solid_floor(below) and not _is_water_cell(below)
                    and _dry_shore_space(observed((x, y, z))) and _dry_shore_space(observed((x, y + 1, z)))):
                yield x, y, z
        return
    bodies = (cell for cell in cells if not (name := names.get(cell)) or _shore_space_name(name))
    blocks = terrain_blocks(ex.client, bodies, cache=cache, dimension=dim, reason=reason, names=names,
                            need_props=_wet_or_snow_props)
    candidates = []
    missing: dict[Cell, None] = {}
    for cell in cells:
        if not _dry_shore_space(blocks.get(cell)):
            continue
        x, y, z = cell
        floor, head = (x, y - 1, z), (x, y + 1, z)
        floor_name, head_name = names.get(floor), names.get(head)
        if ((floor_name and floor_name != "snow" and not is_safe_solid_floor(floor_name))
                or (head_name and not _shore_space_name(head_name))):
            continue
        if floor in blocks and (_is_water_cell(blocks[floor]) or not is_safe_solid_floor(blocks[floor])):
            continue
        if head in blocks and not _dry_shore_space(blocks[head]):
            continue
        candidates.append((cell, floor, head))
        if floor not in blocks:
            missing[floor] = None
        if head not in blocks:
            missing[head] = None
    if missing:
        blocks.update(terrain_blocks(ex.client, missing, cache=cache, dimension=dim, reason=reason, names=names,
                                     need_props=_wet_or_snow_props, opaque=False))
    for cell, floor, head in candidates:
        below = blocks.get(floor)
        if is_safe_solid_floor(below) and not _is_water_cell(below) and _dry_shore_space(blocks.get(head)):
            yield cell


def _find_shore_in_ring(
    ex: "Executor", cache: Any, dim: str, fy: int,
    columns: Sequence[tuple[int, int]], tried_shores: set[Cell], names: Mapping[Cell, str],
    *, section_only: bool = False,
) -> Optional[Cell]:
    # Check directly climbable heights first; only then look for a two-block ledge.
    for heights in ((0, 1, -1), (2,)):
        cells = [(x, fy + dy, z) for x, z in columns for dy in heights if (x, fy + dy, z) not in tried_shores]
        if cells and (shore := next(_standable_shores(
            ex, cache, dim, cells, names, section_only=section_only,
        ), None)) is not None:
            return shore
    return None


def _shore_water_sides(
    ex: "Executor", cache: Any, dim: str, shore: Cell, names: Mapping[Cell, str] | None = None,
) -> set[tuple[int, int]]:
    x, y, z = shore
    cells = [(x + dx, h, z + dz) for dx, dz in _CARDINALS for h in (y, y - 1)]
    reason = "识别岸边临水侧"
    if names is None:
        names = section_names(ex.client, cells, dimension=dim, reason=reason)
    # Retain legacy batching without section evidence. Otherwise, only an open,
    # dry body cell makes the water state below it relevant.
    probes = cells[::2] if names else cells
    blocks = terrain_blocks(ex.client, probes, cache=cache, dimension=dim, reason=reason,
                            need_props=_wet_or_snow_props, opaque=False, names=names)
    if names:
        floors = (floor for body, floor in zip(cells[::2], cells[1::2]) if _dry_shore_space(blocks.get(body)))
        blocks.update(terrain_blocks(ex.client, floors, cache=cache, dimension=dim, reason=reason,
                                     need_props=_wet_or_snow_props, opaque=False, names=names))
    sides = set()
    for dx, dz in _CARDINALS:
        body = blocks.get((x + dx, y, z + dz))
        if _is_water_cell(body) or (_dry_shore_space(body) and _is_water_cell(blocks.get((x + dx, y - 1, z + dz)))):
            sides.add((dx, dz))
    return sides


def _backed_shore(
    ex: "Executor", cache: Any, dim: str, approach: Sequence[float], shore: Cell,
    water_sides: set[tuple[int, int]], excluded: set[Cell] | None = None,
) -> Optional[Cell]:
    """Prefer continuing inland, including one step up onto a drier tread."""
    x, y, z = shore
    sx, sz = x + 0.5 - approach[0], z + 0.5 - approach[2]
    directions = [direction for direction in sorted(_CARDINALS, key=lambda d: -(sx * d[0] + sz * d[1]))
                  if direction not in water_sides]
    if not directions:
        return None
    reason = "岸内立足、攀岸净空与临水侧"
    names = section_names(
        ex.client, chain(
            ((x, y + 2, z),),
            ((x + dx + ax, y + h, z + dz) for dx, dz in directions
             for ax, az in ((0, 0), *_CARDINALS) for h in (-1, 0, 1, 2)),
        ),
        dimension=dim, reason=reason,
    )
    read = _terrain_reader(ex.client, cache, dim, (), reason=reason, names=names,
                           need_props=_wet_or_snow_props)
    for dx, dz in directions:
        for dy in (0, 1):
            inland = (x + dx, y + dy, z + dz)
            if ((excluded is None or inland not in excluded)
                    and _is_dry_standable(cache, ex.client, inland, dim, read=read)
                    and (dy == 0 or _dry_shore_space(read((x, y + 2, z))))
                    and len(_shore_water_sides(ex, cache, dim, inland, names)) < len(water_sides)):
                return inland
    return None


def _find_dry_shore(
    ex: "Executor",
    st: dict,
    cache: Any,
    dim: str,
    tried_shores: set[Cell],
    *,
    max_radius: int = 6,
    max_cols: int = 80,
    avoid_tips: bool = False,
    min_horizontal: float = 0.0,
    foot_y: int | None = None,
    include_high: bool = False,
) -> Optional[Cell]:
    pos = st.get("pos")
    if not pos or len(pos) < 3:
        return None
    fx, fy, fz = block_cell(pos)
    if foot_y is not None:
        fy = foot_y
    all_cols = _shore_columns(max_radius)
    if min_horizontal:
        px, _, pz = pos
        all_cols = (col for col in all_cols
                    if math.hypot(fx + col[1] + 0.5 - px, fz + col[2] + 0.5 - pz) >= min_horizontal)
    cols: Iterable[tuple[int, int, int]] = islice(all_cols, max(0, max_cols))
    extra: Sequence[tuple[int, int, int]] = ()
    names: Mapping[Cell, str] = {}
    view_enabled = has_terrain_view(ex.client)
    if include_high or view_enabled:
        cols = list(cols)
    if view_enabled:
        extra = list(all_cols)
        neighbors = _CARDINALS if avoid_tips else ()
        names = section_names(
            ex.client, ((fx + dx + ax, fy + dy, fz + dz + az) for _, dx, dz in chain(cols, extra)
                        for ax, az in ((0, 0), *neighbors) for dy in range(-2, 4)),
            dimension=dim, reason="按原有环序挑选干岸及临水侧",
        )
    # Keep the original winner if there is one; fallback reads stay inside its old budget.
    for search_cols, section_only in ((cols, False), (extra if names else (), True)):
        for _, ring_cols in groupby(search_cols, key=lambda col: col[0]):
            columns = [(fx + dx, fz + dz) for _, dx, dz in ring_cols]
            if avoid_tips:
                cells = [(x, fy + dy, z) for x, z in columns for dy in (0, 1, -1)
                         if (x, fy + dy, z) not in tried_shores]
                for shore in _standable_shores(ex, cache, dim, cells, names, section_only=section_only):
                    x, y, z = shore
                    if section_only and any(
                        section_block(names, (x + dx, h, z + dz), need_props=_wet_or_snow_props, opaque=False) is None
                        for dx, dz in _CARDINALS for h in (y, y - 1)
                    ):
                        continue
                    if len(_shore_water_sides(ex, cache, dim, shore, names)) < 3:
                        return shore
                continue
            if (shore := _find_shore_in_ring(
                ex, cache, dim, fy, columns, tried_shores, names, section_only=section_only,
            )) is not None:
                return shore
    if include_high:
        # Probe the higher band only after exhausting the original shoreline search.
        high_names = section_names(
            ex.client, ((fx + dx, fy + dy, fz + dz) for _, dx, dz in chain(cols, extra)
                        for dy in range(2, 6)),
            dimension=dim, reason="找不到低岸时探测陡岸脚格",
        )
        for search_cols, section_only in ((cols, False), (extra if high_names else (), True)):
            for _, ring_cols in groupby(search_cols, key=lambda col: col[0]):
                cells = [(fx + dx, fy + dy, fz + dz) for _, dx, dz in ring_cols
                         for dy in _HIGH_SHORE_OFFSETS if (fx + dx, fy + dy, fz + dz) not in tried_shores]
                shore = next(_standable_shores(ex, cache, dim, cells, high_names, section_only=section_only), None)
                if shore is not None:
                    card_hit("C-854", "低岸搜索无结果，找到高 3–4 格的近岸向导")
                    return shore
    return None


def _floating_ocean_bank(ex: "Executor", cache: Any, dim: str, shore: Cell) -> bool:
    x, y, z = shore
    if dim != "overworld" or y != SEA_SURFACE_Y + 1:
        return False
    below = ((x, y - 2, z), (x, y - 3, z))
    read = _terrain_reader(ex.client, cache, dim, below, reason="辨认海面上方悬空的高岸")
    return all(_covered_block_name(read(cell)) in _WATER_BLOCKS for cell in below)


def _over_deep_water(ex: "Executor", cache: Any, dim: str, feet: Cell) -> bool:
    x, y, z = feet
    below = tuple((x, y - d, z) for d in (1, 2, 3))
    read = _terrain_reader(ex.client, cache, dim, below, reason="脚下深水复核")
    return _covered_water_support(read, feet) == "deep_water"


def _find_offshore_stance(
    ex: "Executor", cache: Any, dim: str, pos: tuple[float, float, float], tried_shores: set[Cell],
) -> Cell | None:
    # Query likely bank supports rather than reading every voxel in a 16-block radius.
    find_blocks = getattr(ex.client, "find_blocks", None)
    if not callable(find_blocks):
        return None
    try:
        rows = find_blocks(types=_SHORE_RADAR_TYPES, radius=16, limit=32).get("blocks") or []
    except ApiError as err:
        if err.code not in ("not_loaded", "not_ready", "unsupported_api", "unknown_api"):
            raise
        return None

    fx, fy, fz = block_cell(pos)
    candidates, high_candidates = [], []
    for row in rows:
        floor = _valid_vec3(row.get("pos")) if isinstance(row, dict) else None
        if floor is None:
            continue
        x, y, z = block_cell(floor)
        feet = (x, y + 1, z)
        if (x, z) == (fx, fz) or feet in tried_shores:
            continue
        dy = feet[1] - fy
        if -1 <= dy <= 2:
            candidates.append(feet)
        elif dy in _HIGH_SHORE_OFFSETS:
            high_candidates.append(feet)
    for cells in (candidates, high_candidates):
        if not cells:
            continue
        shore = min(
            _standable_shores(ex, cache, dim, cells),
            key=lambda cell: (cell[0] + 0.5 - pos[0]) ** 2 + (cell[2] + 0.5 - pos[2]) ** 2,
            default=None,
        )
        if shore is not None:
            if cells is high_candidates:
                card_hit("C-854", "雷达低岸未通过核验，改用高 3–4 格的干岸向导")
            return shore
    return None


def _recent_swim_footing(
    state: "State", pos: tuple[float, float, float], search: _OpenWaterSearch, tried: set[Cell],
) -> Cell | None:
    px, py, pz = pos
    swim_column = math.floor(px), math.floor(pz)
    fy = math.floor(py)
    bank = search.bypassed_shore
    best, best_dist = None, 64.0 ** 2
    # Keep a useful bearing after the footing history ages out mid-swim.
    for cell in chain(state.recent_dry_footings(), (search.recent_shore,)):
        if cell is None or cell in tried:
            continue
        x, y, z = cell
        if not fy - 2 <= y <= fy + 5:
            continue  # Ignore treads too far above or below the waterline to guide this swim.
        if bank is not None and y >= bank[1] and (x - bank[0]) ** 2 + (z - bank[2]) ** 2 <= 36:
            continue
        dist = (x + 0.5 - px) ** 2 + (z + 0.5 - pz) ** 2
        if dist < best_dist and (dist >= 1.0 or (y > fy + 2 and (x, z) != swim_column)):
            best, best_dist = cell, dist
    if best is not None and not fy - 1 <= best[1] <= fy + 2:
        card_hit("C-854", "保留旧高度窗口外的近期干地脚格作为回游向导")
    return best


def _observed_open_water(state: "State", feet: Cell) -> bool:
    view = state.terrain_view
    if view is None:
        return False
    x, y, z = feet
    r = _NIGHT_OPEN_WATER_RADIUS
    cells = tuple((x + dx, y, z + dz) for dx in range(-r, r + 1)
                  for dz in range(-r, r + 1) if dx * dx + dz * dz <= r * r)
    names = view.prefetch_names(cells)
    return all(nav_control.is_water_block(names.get(cell)) for cell in cells)


def _above_water(state: "State", pos: tuple[float, float, float]) -> bool:
    view = state.terrain_view
    if view is None:
        return False
    x, y, z = block_cell(pos)
    feet, below = (x, y, z), (x, y - 1, z)
    names = view.prefetch_names((feet, below))
    name = names.get(feet)
    return nav_control.is_water_block(name) or (
        name in _COVERED_AIR and nav_control.is_water_block(names.get(below))
    )


def _standable_spawn(ex: "Executor", cache: Any, dim: str, spawn: Cell) -> bool:
    """The recorded respawn cell is land only if its own column still has a solid floor and air."""
    x, y, z = spawn
    cells = ((x, y - 1, z), (x, y, z), (x, y + 1, z))
    try:
        blocks = terrain_blocks(ex.client, cells, cache=cache, dimension=dim,
                                force=True, reason="回游出生石台前复核承重")
    except ApiError:
        return False
    return (is_safe_solid_floor(blocks.get(cells[0]))
            and all(_covered_block_name(blocks.get(cell)) in _COVERED_AIR for cell in cells[1:]))


def _spawn_bank(state: "State", dim: str, shore: Cell) -> bool:
    """A shore cell on the recorded respawn platform, the last known land after a lost shore."""
    spawn = memo_for(state).get_spawn(dimension=dim)
    return (spawn is not None and shore[1] == spawn[1]
            and abs(shore[0] - spawn[0]) <= _SPAWN_BANK_RADIUS
            and abs(shore[2] - spawn[2]) <= _SPAWN_BANK_RADIUS)


def _spawn_bank_ladder(
    ex: "Executor", st: dict, cache: Any, dim: str, shore: Cell,
) -> Optional[tuple[Cell, Cell]]:
    """Two water cells for a staircase under a floating respawn platform edge.

    `shore` is the Y=64 feet cell on top of the Y=63 platform. A straight pathfinder
    move there cannot climb from the water (ep-001017: 24 timeouts, then the retreat
    dug out the spawn platform from below). Placing block 1 against the platform's
    bottom face and block 2 beside it gives a Y=63 tread: one normal +1 step to the
    platform. Both cells must be open water; the caller abandons the bank if either
    place fails, because a bottom-face placement is not guaranteed by the gateway.
    """
    if dim != "overworld" or shore[1] != SEA_SURFACE_Y + 1:
        return None
    pos = _valid_vec3(st.get("pos"))
    if pos is None or st.get("submerged") is not False:
        return None
    sx, sy, sz = shore
    anchor = (sx, sy - 2, sz)
    if anchor[1] != SEA_SURFACE_Y - 1 or anchor[1] != block_cell(pos)[1]:
        return None  # The ladder height only matches a surface swimmer at the waterline.
    platform = (sx, sy - 1, sz)
    if is_protected_cell(platform) or is_protected_cell(anchor):
        return None
    read = _terrain_reader(
        ex.client, cache, dim,
        chain(
            ((sx + dx, anchor[1] + h, sz + dz) for dx, dz in _CARDINALS for h in (0, 1, 2)),
            (platform, anchor),
        ),
        reason="出生浮台贴顶台阶的底块、水面与净空", fresh=True, opaque=False,
    )
    if not _covered_floor(read(platform)) or _covered_block_name(read(anchor)) not in _WATER_BLOCKS:
        return None
    best = None
    for dx, dz in sorted(
        _CARDINALS,
        key=lambda d: (sx + d[0] + 0.5 - pos[0]) ** 2 + (sz + d[1] + 0.5 - pos[2]) ** 2,
    ):
        step = (sx + dx, anchor[1], sz + dz)
        if step in (anchor, platform) or nav.overlaps_player_aabb(pos, step) or is_protected_cell(step):
            continue
        if (_covered_block_name(read(step)) not in _WATER_BLOCKS
                or _covered_block_name(read((sx + dx, anchor[1] + 1, sz + dz))) not in _COVERED_AIR
                or _covered_block_name(read((sx + dx, anchor[1] + 2, sz + dz))) not in _COVERED_AIR):
            continue
        best = (anchor, step)
        break
    return best


def _memo_land_bearing(
    state: "State", dim: str, pos: tuple[float, float, float], search: _OpenWaterSearch,
    tried: set[Cell], *, bypassed: Cell | None,
) -> Cell | None:
    """Nearest recorded surface land from the memo, used as a swim bearing.

    The 16 m offshore radar cannot see a real beach across open water, so without
    this the swim falls back to a golden-angle blind leg or the isolated respawn
    platform.  Mid-game the memo already holds the camp and land-biome landmarks
    (ep-001017: 262 s around a 3x3 slab while savanna records sat 70-83 m away).
    Candidates are surface records only: camp/bed/table, the confirmed respawn
    bed, and land-biome landmarks.  Nothing on the platform just bypassed, and
    nothing further than 96 m, because that is no longer a swim destination.
    """
    now = time.monotonic()
    guide = search.memo_guide
    gap: float | None = None
    if guide is not None:
        gap = math.hypot(guide[0] + 0.5 - pos[0], guide[2] + 0.5 - pos[2])
        if not _MEMO_LAND_ARRIVE_DIST <= gap <= _MEMO_LAND_MAX_DIST:
            search.memo_guide = guide = None
            gap = None
        elif now < search.memo_recheck_at:
            return guide
    fx, fy, fz = block_cell(pos)
    memo = memo_for(state)
    raw: list[Any] = []
    if (camp := memo.get_camp(dimension=dim)) is not None:
        raw.extend(camp.get(key) for key in ("pos", "bed", "crafting_table"))
    if (bed := memo.get_respawn_bed(dimension=dim)) is not None:
        raw.extend((bed.get("pos"), bed.get("foot")))
    for kind in _MEMO_LAND_LANDMARK_KINDS:
        raw.extend(memo.landmarks(kind, dimension=dim))
    best, best_sq = None, _MEMO_LAND_MAX_DIST ** 2
    seen: set[Cell] = set()
    for value in raw:
        vec = _valid_vec3(value)
        if vec is None:
            continue
        x, y, z = block_cell(vec)
        if (x, z) == (fx, fz) or (x, y, z) in tried:
            continue
        if not fy - _MEMO_LAND_MAX_DROP <= y <= fy + _MEMO_LAND_MAX_RISE:
            continue
        if (bypassed is not None
                and (x - bypassed[0]) ** 2 + (z - bypassed[2]) ** 2 <= _MEMO_LAND_PLATFORM_RADIUS ** 2):
            continue  # A record sharing the bypassed platform is not new land.
        seen.add((x, y, z))
        dsq = (x - fx) ** 2 + (z - fz) ** 2
        if _MEMO_LAND_MIN_DIST ** 2 <= dsq < best_sq:
            best, best_sq = (x, y, z), dsq
    if guide is not None and gap is not None and guide in seen and (
        best is None or best_sq * _MEMO_LAND_SWITCH_RATIO ** 2 >= gap ** 2
    ):
        best = guide  # Keep the current bearing unless the new lead is much closer.
    search.memo_guide, search.memo_recheck_at = best, now + _MEMO_LAND_RECHECK_S
    return best


def _open_water_heading(
    ex: "Executor", state: "State", cache: Any, dim: str, pos: tuple[float, float, float] | None,
    hostile_pos: tuple[float, float, float] | None, tried_shores: set[Cell],
    *, submerged: bool, local_bank: Cell | None = None,
) -> tuple[float, _OpenWaterSearch, Literal["shore", "spawn", "retreat", "blind"], Cell | None]:
    search = _open_water_search(state)
    if time.monotonic() < search.spawn_failed_until:
        search.spawn_last_resort = False  # The ladder/pathfind just failed; swim out before retrying.

    if pos is not None:
        fy = math.floor(pos[1])
        if local_bank is not None:
            search.spawn_retreat = None
        retreat = search.spawn_retreat
        if retreat is not None and not retreat.cleared:
            if math.hypot(pos[0] - retreat.origin[0], pos[2] - retreat.origin[2]) < _SPAWN_RETREAT_DIST:
                return retreat.yaw, search, "retreat", None
            retreat.cleared = True
            search.rescan_at = 0.0
            # With no new shore, keep going outward and resume swimming up.
            search.blind_yaw, search.blind_pulses = retreat.yaw, 0
            card_hit("C-467", "实测横移至少 2.5 格，重新探岸或上浮")

        origin = search.scan_origin
        if local_bank is None and (origin is None or time.monotonic() >= search.rescan_at
                                   or math.hypot(pos[0] - origin[0], pos[2] - origin[2]) >= 4):
            search.shore = _find_offshore_stance(ex, cache, dim, pos, tried_shores)
            search.scan_origin, search.rescan_at = pos, time.monotonic() + 5

        shore = local_bank or (search.shore if search.shore not in tried_shores else None)
        bypassed = search.bypassed_shore
        spawn_platform = (search.spawn_last_resort and shore is not None
                          and _spawn_bank(state, dim, shore))
        if (bypassed is not None and shore is not None and not spawn_platform
                and _floating_ocean_bank(ex, cache, dim, shore)):
            tried_shores.add(shore)
            card_hit("C-566", "离岛后忽略雷达发现的悬空高岸")
            shore = None
        if submerged and shore is not None and shore[1] > fy + 2:
            shore = None  # A high ledge is not an underwater exit from a reef or overhang.
        if shore is None:
            search.recent_shore = _recent_swim_footing(state, pos, search, tried_shores)
        footing = search.recent_shore if shore is None else None
        if submerged and footing is not None and footing[1] > fy + 2:
            footing = None
        spawn = memo_for(state).get_spawn(dimension=dim) if shore is None and footing is None else None
        if spawn is not None and time.monotonic() < search.spawn_failed_until:
            spawn = None  # After a failed ladder, do not turn back to the same floating bank during cooldown.
        guide = None
        if shore is None and footing is None:
            guide = _memo_land_bearing(state, dim, pos, search, tried_shores, bypassed=bypassed)
            if guide is not None:
                # A recorded camp or land landmark outranks the isolated respawn
                # platform: it is real explored land, not a guessed coordinate.
                spawn = None
        if bypassed is not None and spawn is not None and (
            spawn[1] >= bypassed[1] and math.hypot(spawn[0] - bypassed[0], spawn[2] - bypassed[2]) <= 6
        ):
            # C-566 keeps the next dispatch away from the platform it just bypassed.
            # Once several blind legs found no other lead, however, the recorded respawn
            # cell is the only known land: a verified solid column there is admissible
            # again instead of circling open water forever (ep-000898: 373 s, 100 runs).
            if (not submerged and search.blind_legs >= _SPAWN_LAST_RESORT_LEGS
                    and time.monotonic() >= search.spawn_failed_until
                    and _standable_spawn(ex, cache, dim, spawn)):
                card_hit("C-1466", "盲游多段仍无岸，回游已核实的出生石台落脚")
                search.spawn_last_resort = True
            else:
                card_hit("C-566", "远离悬空高岸后不再折返同一浮台的出生点")
                search.spawn_last_resort = False
                spawn = None
        target = shore or footing or spawn
        if target is not None:
            dx, dz = target[0] + 0.5 - pos[0], target[2] + 0.5 - pos[2]
            distance = math.hypot(dx, dz)
            if spawn is not None:
                near_spawn = distance < _SPAWN_NEAR_DIST
                if submerged or (near_spawn and spawn[1] > pos[1] + 2.5):
                    if retreat is None and (near_spawn or search.spawn_stalled):
                        away_yaw = math.atan2(dx, dz) if distance > 1e-4 else search.blind_yaw
                        search.spawn_retreat = retreat = _SpawnRetreat(pos, away_yaw)
                        search.detour_idx = 0
                        card_hit("C-467", "水下贴近出生点或朝出生点游不动，改向外横游")
                        return retreat.yaw, search, "retreat", None
                    # Don't turn back into the obstruction before getting air.
                    if retreat is not None:
                        target = None
                else:
                    search.spawn_retreat = None
            if target is not None and (distance >= 1.0 or (spawn is None and target[1] > fy + 2)):
                if footing is not None:
                    card_hit("C-733", "无雷达干岸，朝最近的已观测干地脚格短控回游")
                elif local_bank is None:
                    card_hit("C-388", "开阔水体朝已核验的雷达干岸游" if shore is not None else "开阔水体朝已知出生点游")
                if search.detour_idx:
                    card_hit("C-388", "直游未向目标推进，改侧向绕游")
                return math.atan2(-dx, -dz) + _SWIM_DETOURS[search.detour_idx], search, (
                    "spawn" if spawn is not None else "shore"
                ), (target if spawn is None else None)

        if guide is not None:
            # No radar stance, no recent footing and no admissible respawn cell:
            # swim the recorded land bearing instead of a blind golden-angle leg.
            dx, dz = guide[0] + 0.5 - pos[0], guide[2] + 0.5 - pos[2]
            if math.hypot(dx, dz) >= 1.0:
                if search.detour_idx:
                    card_hit("C-1535", "朝记忆陆地直游未推进，侧向绕开水面障碍")
                else:
                    card_hit("C-1535", "16m 雷达无岸，按记忆中的营地/陆地地标游向真实岛岸")
                return (math.atan2(-dx, -dz) + _SWIM_DETOURS[search.detour_idx], search,
                        "shore", None)

    if search.blind_pulses >= _BLIND_SWIM_LEG_PULSES:
        search.blind_yaw = math.remainder(search.blind_yaw + _BLIND_SWIM_TURN, math.tau)
        search.blind_pulses = 0
        search.blind_legs += 1
        card_hit("C-388", "没有陆地线索，跨派发短程试游后换向")
    # Count before yielding so aborting this generator cannot restart the leg.
    search.blind_pulses += 1
    search.detour_idx = 0
    yaw = search.blind_yaw
    if pos is not None and hostile_pos is not None:
        dx, dz = pos[0] - hostile_pos[0], pos[2] - hostile_pos[2]
        if 1e-4 < math.hypot(dx, dz) <= 16.0:
            yaw = math.atan2(-dx, -dz) + math.remainder(yaw, math.pi)
    return yaw, search, "blind", None


def _water_place_reachable(ex: Executor, st: dict, pos: Sequence[float], cell: Cell) -> bool:
    return (not nav.overlaps_player_aabb(pos, cell) and not is_protected_cell(cell)
            and can_reach_block(ex, st, cell, reach=PLACE_EYE_REACH,
                                passable=_COVERED_CLEAR, reject_waterlogged=True))


def _find_step_cell(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str, tried_places: set[Cell],
    *, bank: Optional[Cell] = None, at_waterline: bool = False,
) -> Optional[Cell]:
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return None
    fx, fy, fz = block_cell(pos)
    if at_waterline:
        fy = SEA_SURFACE_Y - 1
    directions: Sequence[tuple[int, int]] = _CARDINALS
    if bank is not None:
        sx, sz = bank[0] - fx, bank[2] - fz
        directions = sorted((d for d in _CARDINALS if sx * d[0] + sz * d[1] > 0),
                            key=lambda d: -(sx * d[0] + sz * d[1]))
    backoff = _water_step_backoff(state)
    heights = (fy,) if at_waterline else (fy, fy + 1)
    read = _terrain_reader(
        ex.client, cache, dim,
        ((fx + dx + ox, sy + dy, fz + dz + oz)
         for sy in ((fy,) if st.get("submerged") else heights) for dx, dz in directions
         for ox, dy, oz in ((0, 0, 0), (0, 1, 0), (0, 2, 0), (0, -1, 0),
                            (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))),
        reason="上岸垫脚位、净空及相邻支撑",
    )
    exact = None
    if has_terrain_view(ex.client):
        exact = memoize(lambda cell: _read_block(cache, ex.client, cell, dim, section_attempted=True))
    for sy in heights:
        if sy > fy and st.get("submerged"):
            card_hit("C-368", "潜水时跳过头高垫脚层，保留水平通路")
            break
        allowed = _COVERED_CLEAR if bank is None and sy > fy else _WATER_BLOCKS
        for dx, dz in directions:
            x, z = fx + dx, fz + dz
            cand = (x, sy, z)
            if cand in tried_places or _covered_block_name(read(cand)) not in allowed:
                continue
            if any(_covered_block_name(read((x, y, z))) not in _COVERED_AIR for y in (sy + 1, sy + 2)):
                continue
            if (bank is not None or at_waterline) and not _water_place_reachable(ex, st, pos, cand):
                continue
            for ox, oy, oz in ((0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)):
                if not _covered_floor(_covered_support(read, (x + ox, sy + oy, z + oz), exact)):
                    continue
                if sy > fy:
                    card_hit("C-526", "已有放置参照，但垫脚顶面比当前脚格高两格，拒绝封顶")
                    return None
                if oy == 0 and not _is_dry_standable(cache, ex.client, (x + ox, sy + 1, z + oz), dim):
                    card_hit("C-526", "水中垫脚无实底且侧面不是干岸")
                    continue
                if backoff is not None and any(
                    abs(bx - x) <= 1 and abs(bz - z) <= 1 and abs(by - sy) <= 1
                    for bx, by, bz in backoff.blocked
                ):
                    card_hit("C-526", "拒绝在短期黑名单的失败垫脚格附近继续放块")
                    break
                return cand
    return None


def _covered_block_name(blk: Optional[dict]) -> str:
    if not blk or (blk.get("properties") or {}).get("waterlogged") in (True, "true"):
        return ""
    return bare(blk.get("name"))


def _covered_floor(blk: Optional[dict]) -> bool:
    return bool(_covered_block_name(blk)) and not _is_water_cell(blk) and is_safe_solid_floor(blk)


def _solid_overhead(
    read: Callable[[Cell], Optional[dict]], feet: Cell, pos: Optional[Sequence[float]] = None,
) -> Optional[Cell]:
    x, y, z = feet
    center = (x, z)
    columns = [center]
    if pos is not None:
        columns.extend(sorted(nav_control._sweep(pos, half_width=_OBSERVED_HALF_WIDTH) - {center}))
    roof = None
    for bx, bz in columns:
        for top in range(y + 1, roof[1] if roof is not None else y + 5):
            cell = (bx, top, bz)
            blk = read(cell)
            if _covered_block_name(blk) in _COVERED_CLEAR:
                continue
            # Unknown cells and passable cover do not prove a roof in this column.
            if _is_solid_wall_block(blk) and is_safe_solid_floor(blk):
                if (pos is not None and (bx, bz) != center and top == y + 1
                        and nav_control._surface_side_wall(pos, (bx, y, bz), lambda c: _covered_block_name(read(c)))):
                    card_hit("C-482", "顶板扫描排除仅擦到观测余量的整列岸墙")
                    break
                roof = cell
            break
    return roof


def _observed_roof(
    client: Any, cache: Any, dim: str, feet: Cell, pos: Sequence[float] | None = None,
    *, fresh: bool = False,
) -> Optional[Cell]:
    x, y, z = feet
    columns = {(x, z)} if pos is None else nav_control._sweep(pos, half_width=_OBSERVED_HALF_WIDTH) | {(x, z)}
    cells = ((bx, h, bz) for bx, bz in columns
             for h in range(y + 1 if (bx, bz) == (x, z) else y, y + 5))
    read = _terrain_reader(client, cache, dim, cells,
                           reason="水上实心顶板", need_props=_snow_props, fresh=fresh)
    return _solid_overhead(read, feet, pos=pos)


def _covered_breathing(read: Callable[[Cell], Optional[dict]], feet: Cell) -> bool:
    x, y, z = feet
    return (
        _covered_block_name(read(feet)) in _COVERED_CLEAR
        and _covered_block_name(read((x, y + 1, z))) in _COVERED_AIR
        and _covered_block_name(read((x, y + 2, z))) in _COVERED_AIR
    )


def _covered_support(
    read: Callable[[Cell], Optional[dict]], cell: Cell, exact: Callable[[Cell], Optional[dict]] | None,
) -> Optional[dict]:
    block = read(cell)
    # Opaque evidence blocks motion, but does not certify safe footing material.
    if exact is not None and _covered_block_name(block) == OCCLUDED:
        return exact(cell)
    return block


def _covered_water_support(
    read: Callable[[Cell], Optional[dict]], cell: Cell, exact: Callable[[Cell], Optional[dict]] | None = None,
) -> _CoveredSupport | None:
    """Accept a safe floor or three consecutive observed water blocks below feet."""
    x, y, z = cell
    for below in range(y - 1, y - 4, -1):
        block = _covered_support(read, (x, below, z), exact)
        if _covered_block_name(block) in _WATER_BLOCKS:
            continue
        return "floor" if _covered_floor(block) else None
    return "deep_water"


def _in_covered_bounds(cell: Cell, origin: Cell, radius: int, *, rise: int = _COVERED_LOCAL_RISE) -> bool:
    x, y, z = cell
    ox, oy, oz = origin
    return max(abs(x - ox), abs(z - oz)) <= radius and oy - 3 <= y <= oy + rise


def _covered_edge(
    read: Callable[[Cell], Optional[dict]], start: Cell, target: Cell, *, headroom: int = 1,
    exact: Callable[[Cell], Optional[dict]] | None = None, allow_dive: bool = False,
) -> _CoveredSupport | None:
    x, y, z = start
    tx, ty, tz = target
    if _covered_block_name(read(start)) not in _WATER_BLOCKS:
        return None
    start_support = _covered_water_support(read, start, exact)
    dive = ty < y and (x, z) == (tx, tz)
    if dive and (not allow_dive or _covered_block_name(read(target)) not in _WATER_BLOCKS):
        return None
    # Only an intentional dive through observed water may descend without a floor.
    if start_support is None or (ty < y and not dive and start_support == "deep_water"):
        return None
    if any(_covered_block_name(read((x, top, z))) not in _COVERED_CLEAR
           for top in range(y + 1, y + headroom + 1)):
        return None
    head_y = max(y, ty) + headroom
    # A drop crosses into the *upper* part of the receiving column first.
    if any(_covered_block_name(read((tx, top, tz))) not in _COVERED_CLEAR
           for top in range(ty, head_y + 1)):
        return None
    if _covered_block_name(read(target)) in _WATER_BLOCKS:
        target_support = _covered_water_support(read, target, exact)
        if target_support is None or (ty < y and not dive and target_support == "deep_water"):
            return None
        return "deep_water" if start_support == "deep_water" else target_support

    def safe_floor(cell: Cell) -> bool:
        return _covered_floor(_covered_support(read, cell, exact))

    if start_support != "floor" or (tx, tz) == (x, z) or not safe_floor((tx, ty - 1, tz)):
        return None
    if _covered_block_name(read((tx, ty + 1, tz))) not in _COVERED_AIR:
        return None
    # A dry landing must have supported runout or a solid backstop. A timed
    # keypress cannot promise to stop before an unobserved or unsupported edge.
    rx, rz = 2 * tx - x, 2 * tz - z
    forward = [_covered_support(read, (rx, top, rz), exact) for top in range(ty, head_y + 1)]
    if all(_covered_floor(block) for block in forward):
        return "floor"
    if all(_covered_block_name(block) in _COVERED_CLEAR for block in forward) and safe_floor((rx, ty - 1, rz)):
        return "floor"
    return None


def _find_covered_water_exit(
    ex: "Executor", st: dict, cache: Any, dim: str, *,
    origin: Optional[Cell] = None, excluded: Optional[set[tuple[Cell, Cell]]] = None,
    extended: bool = False,
) -> Optional[Cell]:
    """Return only the first edge of a shortest observed water route."""
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return None
    start = block_cell(pos)
    origin = start if origin is None else origin
    radius = _COVERED_SWIM_RADIUS if extended else _COVERED_LOCAL_RADIUS
    rise = _COVERED_EXTENDED_RISE if extended else _COVERED_LOCAL_RISE
    if not _in_covered_bounds(start, origin, radius, rise=rise):
        return None
    ox, oy, oz = origin
    view_enabled = has_terrain_view(ex.client)
    # A route can inspect a one-column runout, supports three below and air two above.
    read = _terrain_reader(
        ex.client, cache, dim,
        ((x, y, z) for x in range(ox - radius - 1, ox + radius + 2) for z in range(oz - radius - 1, oz + radius + 2)
         for y in range(oy - 6, oy + rise + 3)),
        reason="有顶水路与第一安全转移格",
    )
    exact = None
    if view_enabled:
        exact = memoize(lambda cell: _read_block(cache, ex.client, cell, dim, section_attempted=True))
    else:
        read = memoize(read)

    short_top = oy + _COVERED_LOCAL_RISE
    queue = deque([(start, start, start[1] > short_top)])
    seen = {start}
    while queue:
        cell, first, high_route = queue.popleft()
        x, y, z = cell
        headroom = math.floor(pos[1] + 1.8) - y if cell == start else 1
        neighbors = [(x + dx, y + dy, z + dz) for dx, dz in _CARDINALS for dy in (0, -1)]
        neighbors.append((x, y + 1, z))
        if extended and y > oy - _COVERED_MAX_DIVE:
            neighbors.append((x, y - 1, z))
        for target in neighbors:
            if (target in seen or not _in_covered_bounds(target, origin, radius, rise=rise)
                    or (excluded and (cell, target) in excluded)):
                continue
            if _covered_edge(read, cell, target, headroom=headroom, exact=exact, allow_dive=extended) is None:
                continue
            first_step = target if cell == start else first
            needs_extra_rise = high_route or target[1] > short_top
            dry = _covered_block_name(read(target)) in _COVERED_AIR
            if (_is_dry_standable(cache, ex.client, target, dim, read=read if view_enabled else None)
                    if dry else _covered_breathing(read, target)):
                if needs_extra_rise:
                    card_hit("C-1092", "找到超过原两格上升范围的已核验换气路线")
                return first_step
            if not dry:
                seen.add(target)
                queue.append((target, first_step, needs_extra_rise))
    return None


def _probe_covered_water(
    read: Callable[[Cell], Optional[dict]], start: Cell, origin: Cell, headroom: int,
    excluded: set[tuple[Cell, Cell]], exact: Callable[[Cell], Optional[dict]] | None,
) -> Optional[Cell]:
    """Select a level, entirely observed swim with a safe runout or backstop."""
    x, y, z = start
    best, best_clearance = None, -1
    for dx, dz in _CARDINALS:
        target = (x + dx, y, z + dz)
        if ((start, target) in excluded or not _in_covered_bounds(target, origin, _COVERED_SWIM_RADIUS)
                or _covered_block_name(read(target)) not in _WATER_BLOCKS
                or _covered_edge(read, start, target, headroom=headroom, exact=exact) is None):
            continue
        runout = (x + 2 * dx, y, z + 2 * dz)
        if not all(_covered_floor(read((runout[0], h, runout[2]))) for h in range(y, y + headroom + 1)):
            if (_covered_block_name(read(runout)) not in _WATER_BLOCKS
                    or _covered_edge(read, target, runout, headroom=headroom, exact=exact) is None):
                continue
        clearance = 0
        for h in range(y + headroom + 1, y + 5):
            if _covered_block_name(read((target[0], h, target[2]))) not in _COVERED_CLEAR:
                break
            clearance += 1
        if clearance > best_clearance:
            best, best_clearance = target, clearance
    return best


def _clear_water_ascent(read: Callable[[Cell], Optional[dict]], feet: Cell) -> bool:
    x, y, z = feet
    return _covered_block_name(read(feet)) in _WATER_BLOCKS and all(
        _covered_block_name(read((x, h, z))) in _COVERED_CLEAR for h in range(y + 1, y + 5)
    )


def _recenter_under_overhang(
    read: Callable[[Cell], Optional[dict]], pos: Sequence[float], feet: Cell,
    exact: Callable[[Cell], Optional[dict]] | None = None,
) -> Optional[tuple[float, float]]:
    x, y, z = feet
    outer = nav_control._sweep(pos, half_width=_OBSERVED_HALF_WIDTH) - {(x, z)}
    if (not outer or not _clear_water_ascent(read, feet)
            or _solid_overhead(read, feet, pos=pos) is None or _covered_water_support(read, feet, exact) != "floor"):
        return None
    # Going straight toward the center only shrinks the footprint. Check the
    # already overlapped body space, without requiring clearance above the head.
    if any(_covered_block_name(read((bx, h, bz))) not in _COVERED_CLEAR
           for bx, bz in outer for h in range(y, math.ceil(pos[1] + nav.PLAYER_HEIGHT))):
        return None
    return x + 0.5 - pos[0], z + 0.5 - pos[2]


def _escape_covered_water(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str, steps_left: int, roof_attempted: bool,
    *, protected_steps: set[Cell],
) -> Generator[dict, None, tuple[dict, int, bool]]:
    view_enabled = has_terrain_view(ex.client)

    def exact(cell: Cell) -> Optional[dict]:
        return _read_block(cache, ex.client, cell, dim, fresh=True, section_attempted=True)

    def no_exit() -> Replan:
        _back_off_water_steps(state, st, dim)
        _remember_covered_water(state, st, dim)
        return Replan(_NO_COVERED_EXIT)

    def emerged(st: dict) -> bool:
        if st.get("submerged"):
            return False
        if not st.get("in_water"):
            return True
        pos = _valid_vec3(st.get("pos"))
        if pos is None:
            return False
        x, y, z = feet = block_cell(pos)
        # Eyes can enter the air while the feet still round down to the lower water cell.
        eyes_above_upper_water = st.get("submerged") is False and pos[1] + eye_height(st) >= y + 2
        read = _terrain_reader(
            ex.client, cache, dim, ((x, y + h, z) for h in range(4 if eyes_above_upper_water else 3)),
            reason="有顶水路脱水净空复核", fresh=True,
        )
        if _covered_breathing(read, feet):
            return True
        if (eyes_above_upper_water
                and _covered_block_name(read(feet)) in _WATER_BLOCKS
                and _covered_block_name(read((x, y + 1, z))) in _WATER_BLOCKS
                and _covered_block_name(read((x, y + 2, z))) in _COVERED_AIR
                and _covered_block_name(read((x, y + 3, z))) in _COVERED_AIR):
            card_hit("C-1132", "脚格仍低一格，但眼睛已进入核验的两格空气")
            return True
        return False

    pos = _valid_vec3(st.get("pos"))
    if pos is None or not _water_escape_active(st, dim):
        raise no_exit()
    if emerged(st):
        return st, steps_left, roof_attempted
    origin = block_cell(pos)

    def recenter() -> Optional[tuple[float, float]]:
        x, y, z = origin
        cols = nav_control._sweep(pos, half_width=_OBSERVED_HALF_WIDTH)
        if cols == {(x, z)}:
            return None
        read = _terrain_reader(
            ex.client, cache, dim,
            ((bx, h, bz) for bx, bz in cols | {(x, z)} for h in range(y - 3, y + 5)),
            reason="悬挑顶板下回中复核", fresh=True,
        )
        return _recenter_under_overhang(read, pos, origin, exact if view_enabled else None)

    def ascent(pos_now: Sequence[float]) -> bool:
        _, y, _ = block_cell(pos_now)
        cols = nav_control._sweep(pos_now, half_width=_OBSERVED_HALF_WIDTH)
        read = _terrain_reader(ex.client, cache, dim, ((x, h, z) for x, z in cols for h in range(y, y + 5)),
                               reason="横游后垂直上浮净空", fresh=True)
        return all(_clear_water_ascent(read, (x, y, z)) for x, z in cols)

    excluded: set[tuple[Cell, Cell]] = set()
    if steps_left and st.get("submerged") and nav_control.available(ex) and (
        shift := recenter()
    ) is not None:
        dx, dz = shift
        steps_left -= 1
        card_hit("C-466", "悬挑顶板下沿已核验水格回中")
        ok, code = yield from _control_step(
            ex, forward=True, yaw=math.atan2(-dx, -dz), ms=min(350, max(200, int(600 * math.hypot(dx, dz)))),
        )
        st = _refresh_status(ex, state)
        if not _water_escape_active(st, dim) or code == "unsupported_api":
            raise no_exit()
        if emerged(st):
            return st, steps_left, roof_attempted
        after = _valid_vec3(st.get("pos"))
        center = (origin[0], origin[2])
        if (ok and steps_left and st.get("submerged") and after is not None
                and nav_control._sweep(after, half_width=_OBSERVED_HALF_WIDTH) == {center}
                and ascent(after)):
            steps_left -= 1
            card_hit("C-466", "回中后净空复核通过，纯跳上浮")
            _, code = yield from _control_step(ex, jump=True, ms=500)
            st = _refresh_status(ex, state)
            if not _water_escape_active(st, dim) or code == "unsupported_api":
                raise no_exit()
            if emerged(st):
                return st, steps_left, roof_attempted
            if (lifted := _valid_vec3(st.get("pos"))) is not None and lifted[1] - after[1] < 0.08:
                feet = block_cell(after)
                excluded.add((feet, (feet[0], feet[1] + 1, feet[2])))

    extended = False
    probes = 0
    probed_edges: set[tuple[Cell, Cell]] = set()
    checked_roofs: set[Cell] = set()
    while steps_left > 0 and st.get("submerged") and _water_escape_active(st, dim):
        pos = _valid_vec3(st.get("pos"))
        if pos is None:
            break
        start = block_cell(pos)
        target = _find_covered_water_exit(ex, st, cache, dim, origin=origin, excluded=excluded, extended=extended)
        if target is None and not extended:
            extended = True
            target = _find_covered_water_exit(ex, st, cache, dim, origin=origin, excluded=excluded, extended=True)

        probing = target is None
        if probing:
            if not roof_attempted and start not in checked_roofs:
                checked_roofs.add(start)
                st, steps_left, roof_attempted = yield from _try_break_covered_roof(
                    ex, state, st, cache, dim, steps_left, origin, protected_steps, emerged,
                )
                if roof_attempted:
                    if _water_escape_active(st, dim) and emerged(st):
                        return st, steps_left, roof_attempted
                    continue  # Refresh route geometry after any equip, dig or ascent.
            if probes >= _COVERED_MAX_PROBES or not nav_control.available(ex):
                break
            x, y, z = start
            read = _terrain_reader(
                ex.client, cache, dim,
                ((x + d * dx, h, z + d * dz) for dx, dz in _CARDINALS
                 for d in (0, 1, 2) for h in range(y - 3, y + 5)),
                reason="无完整水路时复核相邻水格和横游止步区", fresh=True,
            )
            target = _probe_covered_water(
                read, start, origin, math.floor(pos[1] + 1.8) - y, excluded | probed_edges,
                exact if view_enabled else None,
            )
            if target is None:
                break
        vertical = (start[0], start[2]) == (target[0], target[2])
        diving = vertical and target[1] < start[1]
        dx, dz = target[0] + 0.5 - pos[0], target[2] + 0.5 - pos[2]
        length = math.hypot(dx, dz)
        # Stay within the verified columns. A vertical pulse cannot clear a side overlap.
        axes = (0, 2) if vertical else ((2,) if start[0] != target[0] else (0,))
        margin = _OBSERVED_HALF_WIDTH if vertical else 0.3
        if any(not start[i] + margin <= pos[i] <= start[i] + (1 - margin) for i in axes):
            excluded.add((start, target))
            continue
        x, y, z = start
        tx, ty, tz = target
        if not probing:  # The probe already used a fresh snapshot, including its runout.
            headroom = math.floor(pos[1] + 1.8) - y
            read = _terrain_reader(
                ex.client, cache, dim,
                ((bx, h, bz) for bx, bz in ((x, z), (tx, tz), (2 * tx - x, 2 * tz - z))
                 for h in range(min(y, ty) - 3, max(y, ty) + max(1, headroom) + 1)),
                reason="有顶水路第一步临行动复核", fresh=True,
            )
            support = _covered_edge(
                read, start, target, headroom=headroom, exact=exact if view_enabled else None, allow_dive=diving,
            )
            if support is None:
                excluded.add((start, target))
                continue
            if support == "deep_water" and not diving:
                card_hit("C-470", "脚下连续三格为已观测水，执行同高横游或上浮")
        if probing:
            probes += 1
            probed_edges.update(((start, target), (target, start)))
            card_hit("C-714", "无完整脱险路线，短距试游到已核验水格")
        elif extended:
            card_hit("C-714", "沿已核验水路短潜绕过悬挑" if diving else "执行扩大搜索后找到的有顶水路")
        steps_left -= 1
        if diving:
            ok, code = yield from _control_step(ex, sneak=True, ms=350)
        elif vertical:
            ok, code = yield from _control_step(ex, jump=True, ms=350)
        else:
            # No jump or assumed dive. For a low transfer, leave the verified
            # ledge in the receiving column and measure where the pulse actually went.
            ms = min(350, max(100, int(250 * length)))
            ok, code = yield from _control_step(ex, forward=True, yaw=math.atan2(-dx, -dz),
                                                ms=min(ms, 250) if probing else ms)
        st = _refresh_status(ex, state)
        if not _water_escape_active(st, dim):
            raise no_exit()
        after = _valid_vec3(st.get("pos"))
        # Check the full cells before projecting progress, including the two levels of a drop.
        if after is not None and block_cell(after) in (start, target):
            progress = after[1] - pos[1] if vertical else (
                ((after[0] - pos[0]) * dx + (after[2] - pos[2]) * dz) / length
            )
            if diving:
                progress = -progress
        else:
            progress = 0.0
        directed = ok and progress >= 0.08
        if not directed:
            excluded.add((start, target))
        if not st.get("submerged") and (not st.get("in_water") or (directed and emerged(st))):
            return st, steps_left, roof_attempted
        if probing and directed and after is not None and ascent(after):
            card_hit("C-714", "试游已移出顶板，交回开阔水面上浮")
            return st, steps_left, roof_attempted
        if code == "unsupported_api":
            raise no_exit()

    raise no_exit()


def _covered_retreat_target(st: Mapping[str, Any], read: Callable[[Cell], Optional[dict]]) -> Cell | None:
    """An adjacent supported dry landing or a short transfer into breathable water."""
    pos = _valid_vec3(st.get("pos"))
    if pos is None or not st.get("in_water"):
        return None
    x, y, z = start = block_cell(pos)
    headroom = math.floor(pos[1] + 1.8) - y
    candidates = [(x + dx, y + dy, z + dz) for dy in (0, -1) for dx, dz in _CARDINALS]
    if st.get("submerged"):
        candidates.append((x, y + 1, z))
    breathing = None
    for target in candidates:
        tx, ty, tz = target
        vertical = (x, z) == (tx, tz)
        axes = (0, 2) if vertical else ((2,) if x != tx else (0,))
        margin = _OBSERVED_HALF_WIDTH if vertical else 0.3
        if any(not start[i] + margin <= pos[i] <= start[i] + 1 - margin for i in axes):
            continue
        if _covered_edge(read, start, target, headroom=headroom) is None:
            continue
        if not st.get("submerged") and any(
            _covered_block_name(read((tx, h, tz))) not in _COVERED_AIR for h in range(ty + 1, y + headroom + 1)
        ):
            continue
        if _covered_block_name(read(target)) in _COVERED_AIR:
            return target
        if (breathing is not None or (not st.get("submerged") and ty >= y)
                or not _covered_breathing(read, target)):
            continue
        if not vertical:
            rx, rz = 2 * tx - x, 2 * tz - z
            if not all(_covered_floor(read((rx, h, rz))) for h in range(ty, y + headroom + 1)):
                if _covered_edge(read, target, (rx, ty, rz), headroom=y + headroom - ty) is None:
                    continue
        breathing = target
    return breathing


class CoveredWaterRetreat(Skill):
    """Policy-only short step during a covered-water failure cooldown; never digs or places."""

    name = goal = "covered_water_retreat"
    cooldown_s = 3.0

    @classmethod
    def choose(cls, state: State, read_block) -> CoveredWaterRetreat | None:
        skill = cls()
        pos = _valid_vec3(state.st.get("pos"))
        recovery = _COVERED_WATER_RECOVERY.get(state)
        if read_block is None or pos is None or recovery is None or skill.is_cooling(state):
            return None
        feet = block_cell(pos)
        now = time.monotonic()
        if recovery.checked_cell == feet and now < recovery.recheck_at:
            return None

        @memoize
        def read(cell):
            try:
                block = read_block(cell)
                return None if _covered_block_name(block) in (OCCLUDED, "unknown") else block
            except ApiError as err:
                if err.code not in ("not_loaded", "not_ready"):
                    raise
                return None

        if _covered_retreat_target(state.st, read) is not None:
            return skill
        recovery.checked_cell, recovery.recheck_at = feet, now + 1.0
        return None

    def run(self, ex, state):
        st = _refresh_status(ex, state)
        pos = _valid_vec3(st.get("pos"))
        dim = str(st.get("dimension") or "overworld")
        if (pos is None or not _water_escape_active(st, dim) or not nav_control.available(ex)
                or st.get("in_vehicle") or state.get_in_wall() is not None or state.has_contact_fire(st)):
            raise Replan("有顶水路短步不可用")
        cache = voxel_cache_for(state)
        x, y, z = block_cell(pos)
        cells = ((x + d * dx, y + h, z + d * dz)
                 for dx, dz in _CARDINALS for d in (0, 1, 2) for h in range(-4, 4))
        read = _terrain_reader(ex.client, cache, dim, cells, reason="冷却中有顶水路短步复核",
                               fresh=True, opaque=False)
        target = _covered_retreat_target(st, read)
        if target is None:
            raise Replan("有顶水路短步已无可核验退路")
        start = block_cell(pos)
        vertical = target[::2] == start[::2]
        dx, dz = target[0] + 0.5 - pos[0], target[2] + 0.5 - pos[2]
        keys = ({"jump": True, "ms": 350} if vertical else
                {"forward": True, "yaw": math.atan2(-dx, -dz), "ms": 250})
        card_hit("C-737", "有顶水路冷却中沿已核验干地或换气方向短步")
        ok, _ = yield from _control_step(ex, **keys)
        after_st = _refresh_status(ex, state)
        after = _valid_vec3(after_st.get("pos"))
        if (not ok or not _water_escape_active(after_st, dim) or after is None
                or block_cell(after) not in (start, target)
                or (not st.get("submerged") and after_st.get("submerged"))):
            raise Replan("有顶水路短步未确认安全推进")
        progress = (after[1] - pos[1] if vertical else
                    ((after[0] - pos[0]) * dx + (after[2] - pos[2]) * dz) / math.hypot(dx, dz))
        if progress < 0.08:
            raise Replan("有顶水路短步未确认位移")


def _try_break_covered_roof(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str, steps_left: int,
    origin: Cell, protected_steps: set[Cell], emerged: Callable[[dict], bool],
) -> Generator[dict, None, tuple[dict, int, bool]]:
    """Cut at most the roof and two layers above it, rechecking the shaft after each cut."""
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return st, steps_left, False
    x, y, z = feet = block_cell(pos)
    if not _in_covered_bounds(feet, origin, _COVERED_SWIM_RADIUS):
        return st, steps_left, False
    view_enabled = has_terrain_view(ex.client)
    reason = "破顶前复核顶板、水柱、脚下支撑和上方净空"

    def exact_support(cell: Cell) -> Optional[dict]:
        return _read_block(cache, ex.client, cell, dim, fresh=True, section_attempted=True)

    def read_roof(
        bx: int, bz: int, heights: range, *, need_props: Callable[[str], bool] = _covered_props,
    ) -> Callable[[Cell], Optional[dict]]:
        cells = ((a, h, b) for a in range(bx - 1, bx + 2) for b in range(bz - 1, bz + 2) for h in heights)
        return _terrain_reader(ex.client, cache, dim, cells, reason=reason, need_props=need_props, fresh=True)

    read = read_roof(x, z, range(y - 3, y + 9), need_props=_snow_props)
    roof = _solid_overhead(read, feet, pos=pos)
    if roof is None:
        return st, steps_left, False
    rx, roof_y, rz = roof
    overlap_reach = 0.5 + _OBSERVED_HALF_WIDTH
    if _covered_block_name(read(feet)) not in _WATER_BLOCKS:
        return st, steps_left, False
    attempted = False
    cut_through = roof_y - 1
    cut_ice: set[int] = set()
    equipped = False
    while steps_left and _water_escape_active(st, dim) and not emerged(st):
        pos = _valid_vec3(st.get("pos"))
        if pos is None:
            break
        fx, fy, fz = block_cell(pos)
        if (not (roof_y - 4 <= fy <= roof_y)
                or max(abs(pos[0] - (rx + 0.5)), abs(pos[2] - (rz + 0.5))) > overlap_reach):
            break
        if not all(_covered_block_name(read((bx, h, bz))) in _COVERED_CLEAR
                   for bx, bz in {(fx, fz), (rx, rz)} for h in range(fy, roof_y)):
            break

        cuts = []
        for h in range(roof_y, roof_y + 3):
            cell = (rx, h, rz)
            block = read(cell)
            if view_enabled and _covered_block_name(block) == OCCLUDED:
                block = _read_dig_block(cache, ex.client, cell, dim)
            material = _covered_block_name(block)
            if material in _COVERED_AIR:
                continue
            if h in cut_ice and material in _WATER_BLOCKS:
                continue  # Ordinary ice can leave water in the cut cell instead of air.
            if (h <= cut_through or material not in _COVERED_ROOF or block.get("diggable") is False
                    or (h != roof_y and _is_falling_block(material))):
                return st, steps_left, attempted
            if cell in protected_steps:
                card_hit("C-367", "实心顶板脱困跳过本轮刚放置的垫脚格")
                return st, steps_left, attempted
            if is_protected_cell(cell):
                card_hit("C-714", "跳过保护区内的实心水下顶板")
                return st, steps_left, attempted
            cuts.append((cell, material, block))

        if not cuts:
            if cut_through < roof_y:
                break
            steps_left -= 1
            ok, _ = yield from _control_step(ex, jump=True, ms=400)
            st = _refresh_status(ex, state)
            after = _valid_vec3(st.get("pos"))
            if not ok or after is None or after[1] - pos[1] < 0.08:
                break
        else:
            target, material, block = cuts[0]
            if view_enabled and "diggable" not in block:
                exact = _read_dig_block(cache, ex.client, target, dim)
                if _covered_block_name(exact) != material or exact.get("diggable") is False:
                    break
                block = exact
            if not st.get("submerged") or target[1] <= fy:
                break
            frozen_shaft = all(kind in _COVERED_FROZEN for _, kind, _ in cuts)
            if cuts[-1][0][1] == roof_y + 2:
                # An ice/snow shaft must open within the cut budget. Never free a gravity block.
                above_cell = (rx, roof_y + 3, rz)
                above = _covered_block_name(read(above_cell))
                if view_enabled and above == OCCLUDED:
                    above = _covered_block_name(_read_dig_block(cache, ex.client, above_cell, dim))
                if above not in _COVERED_AIR and (
                    frozen_shaft or above not in _COVERED_ROOF or _is_falling_block(above)
                ):
                    break
            layered = len(cuts) > 1 or target != roof
            hard_ice = any(kind in _COVERED_HARD_ICE for _, kind, _ in cuts)
            needs_footing = not frozen_shaft and (layered or material in _COVERED_ROCK)
            needs_pick = hard_ice or needs_footing
            if needs_footing and st.get("on_ground") is not True and _covered_water_support(
                read, (fx, fy, fz), exact_support if view_enabled else None,
            ) != "floor":
                card_hit("C-855", "脚下无已确认的实底支撑，跳过岩石或多层顶板")
                return st, steps_left, attempted
            if hard_ice or (layered and any(kind in _COVERED_ROCK for _, kind, _ in cuts)):
                oxygen = st.get("oxygen")
                if not (isinstance(oxygen, (int, float)) and 12 <= oxygen < math.inf):
                    if not hard_ice:
                        card_hit("C-855", "氧气未达 12，停止开凿多层岩石顶板")
                    return st, steps_left, attempted
            held = bare((st.get("held") or {}).get("name"))
            if len(cuts) > 1 and steps_left <= len(cuts) + int(needs_pick and held not in PICKAXE_ORDER):
                break
            ray_blocks = {target: block}
            if not can_reach_block(ex, st, target, passable=_COVERED_CLEAR, reject_waterlogged=True,
                                   face_fallback=False, cache=ray_blocks):
                break
            if needs_pick and (held not in PICKAXE_ORDER or (
                material in _COVERED_ROCK and block.get("harvest_tool_ok") is False
            )):
                if equipped:
                    break
                state.refresh_inventory(ex.client)
                pick = best_pickaxe(state)
                if pick is None or pick == held:
                    break
                equipped = attempted = True
                steps_left -= 1
                if not (yield from _exec_step("equip", lambda: ex.equip(pick, "hand"), item=pick, slot="hand")):
                    break
            else:
                attempted = True
                steps_left -= 1
                dig_pos = list(target)
                # Keep the equipped pick on hard ice or between layers that need it.
                keep_hand = material in _COVERED_HARD_ICE or (
                    needs_pick and len(cuts) > 1 and material not in _COVERED_ROCK
                )
                tool = "hand" if keep_hand else None
                if material in _COVERED_FROZEN:
                    card_hit("C-1157", f"破开冻洋顶板的已核验冰雪层: {material}")
                elif layered or material == "gravel":
                    card_hit("C-737", f"破开已核验的有顶水路岩土层: {material}")
                elif material != "stone":
                    card_hit("C-714", f"破开有已验证换气净空的天然顶板: {material}")
                if ((rx, rz) != (x, z)
                        or not (x + 0.3 <= pos[0] <= x + 0.7 and z + 0.3 <= pos[2] <= z + 0.7)):
                    card_hit("C-1183", f"破开原居中条件会拒绝的重叠列顶板: {material}")
                if not (yield from _exec_step(
                    "dig", lambda: ex.dig(dig_pos, collect=False, tool=tool, stop_on=("death",), retries=0),
                    on_ok=lambda: cache.invalidate(target, dimension=dim), pos=dig_pos,
                )):
                    return _refresh_status(ex, state), steps_left, True
                cut_through = target[1]
                if material == "ice":
                    cut_ice.add(cut_through)
        st = _refresh_status(ex, state)
        # The next stance can be as low as roof_y - 4, with support three cells below.
        read = read_roof(rx, rz, range(roof_y - 7, roof_y + 4))
    return st, steps_left, attempted


_ROOF_LAST_RESORT_RADIUS = 6
_ROOF_LAST_RESORT_PULSES = 3


def surface_roof_last_resort(ex: "Executor", state: "State") -> Generator[dict, None, bool]:
    """Bounded last resort after "实心顶板下无已验证脱险路径".

    Cut the one block over the head with any tool (hand allowed), then swim toward the
    nearest scanned open-air water column. At oxygen <= 5, also try one block-displaced
    air pocket above the head. Each path yields one blocking action at a time.
    """
    st = _refresh_status(ex, state)
    dim = str(st.get("dimension") or "overworld")
    pos = _valid_vec3(st.get("pos"))
    if (pos is None or not _water_escape_active(st, dim) or not (st.get("submerged") or st.get("in_water"))
            or state.get_in_wall() is not None):
        return False
    cache = voxel_cache_for(state)
    feet = block_cell(pos)
    fx, fy, fz = feet
    read = _terrain_reader(
        ex.client, cache, dim,
        ((cx, cy, cz) for cx in range(fx - _ROOF_LAST_RESORT_RADIUS, fx + _ROOF_LAST_RESORT_RADIUS + 1)
         for cz in range(fz - _ROOF_LAST_RESORT_RADIUS, fz + _ROOF_LAST_RESORT_RADIUS + 1)
         for cy in range(fy - 1, fy + 5)),
        reason="实心顶板脱困兜底扫描", fresh=True, prefetch_legacy=True,
    )

    def head_wet(latest: dict) -> bool:
        from .safety_escape import _read_head_cell, head_in_water

        return head_in_water(latest, lambda cell: _read_head_cell(ex.client, cell)) is not False

    roof = _solid_overhead(read, feet, pos=pos)
    if roof is not None:
        rx, ry, rz = roof
        block = read(roof)
        material = _covered_block_name(block)
        steps = _water_step_backoff(state)
        recent_steps = set(steps.pending) | set(steps.blocked) if steps is not None else set()
        if (not block or material in _COVERED_CLEAR or block.get("diggable") is False or roof in recent_steps
                or is_protected_cell(roof)
                or is_protected_cell((rx, ry + 1, rz)) or _is_falling_block(material)
                or not can_reach_block(ex, st, roof, reach=DIG_EYE_REACH, passable=_COVERED_CLEAR,
                                       reject_waterlogged=False, cache={roof: block})):
            card_hit("C-1514", "头顶顶板不可安全开挖，改查横游或气泡")
        else:
            state.refresh_inventory(ex.client)
            tool = best_pickaxe(state) or "hand"
            card_hit("C-1514", f"实心顶板下无路线，任意工具开挖 {material} 头顶一格")
            if (yield from _exec_step(
                "dig", lambda: ex.dig(list(roof), collect=False, tool=tool, stop_on=("death",), retries=0),
                on_ok=lambda: cache.invalidate(roof, dimension=dim), pos=list(roof), tactical="surface_roof_break",
            )):
                latest = _refresh_status(ex, state)
                if not _water_escape_active(latest, dim):
                    return False
                if not latest.get("submerged") and not head_wet(latest):
                    return True
                pos = _valid_vec3(latest.get("pos")) or pos
                feet = block_cell(pos)

    oxygen = st.get("oxygen")
    if _valid_oxygen(oxygen) and oxygen <= 5 and total_placeable(state):
        bubble = (fx, fy + 2, fz)
        current = read(bubble)
        if (_covered_block_name(current) in _WATER_BLOCKS
                and not nav.overlaps_player_aabb(pos, bubble) and not is_protected_cell(bubble)):
            item = pick_placeable(state)
            card_hit("C-1514", "氧气见底，先在头顶水格放方块挤掉水再挖回空气")
            if (yield from _exec_step(
                "place", lambda: ex.place(item, pos=list(bubble), stop_on=("death",), retries=0),
                on_ok=lambda: cache.invalidate(bubble, dimension=dim), item=item, pos=list(bubble),
                tactical="surface_air_pocket",
            )):
                if (yield from _exec_step(
                    "dig", lambda: ex.dig(list(bubble), collect=False, tool="hand", stop_on=("death",), retries=0),
                    on_ok=lambda: cache.invalidate(bubble, dimension=dim), pos=list(bubble),
                    tactical="surface_air_pocket",
                )):
                    latest = _refresh_status(ex, state)
                    if not latest.get("submerged") and not head_wet(latest):
                        return True

    target = _nearest_open_air_column(read, feet, radius=_ROOF_LAST_RESORT_RADIUS)
    if target is None:
        card_hit("C-1514", "近场未扫描到露天空气或水面，无法横游")
        return False
    card_hit("C-1514", f"改向最近露天空气/水面横游 {target}")
    for _ in range(_ROOF_LAST_RESORT_PULSES):
        latest = _refresh_status(ex, state)
        if not _water_escape_active(latest, dim):
            return False
        if not latest.get("submerged") and not head_wet(latest):
            return True
        here = _valid_vec3(latest.get("pos"))
        if here is None:
            return False
        dx, dz = target[0] + 0.5 - here[0], target[2] + 0.5 - here[2]
        if math.hypot(dx, dz) < 0.6:
            break
        before = block_cell(here)
        ok, code = yield from _control_step(
            ex, forward=True, yaw=math.atan2(-dx, -dz), ms=350, record_extra={"tactical": "surface_last_resort"},
        )
        latest = _refresh_status(ex, state)
        if not _water_escape_active(latest, dim):
            return False
        if not latest.get("submerged") and not head_wet(latest):
            return True
        after = _valid_vec3(latest.get("pos"))
        if not ok or code == "unsupported_api" or after is None or block_cell(after) == before:
            break
    return False


def _valid_oxygen(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _nearest_open_air_column(read: Callable[[Cell], Optional[dict]], feet: Cell, *, radius: int) -> Optional[Cell]:
    """A water foot cell whose two cells overhead are both observed air."""
    fx, fy, fz = feet
    best = None
    for cx in range(fx - radius, fx + radius + 1):
        for cz in range(fz - radius, fz + radius + 1):
            if (cx, cz) == (fx, fz):
                continue
            for cy in range(fy - 1, fy + 3):
                if (_covered_block_name(read((cx, cy, cz))) not in _COVERED_CLEAR
                        or _covered_block_name(read((cx, cy + 1, cz))) not in _COVERED_AIR
                        or _covered_block_name(read((cx, cy + 2, cz))) not in _COVERED_AIR):
                    continue
                key = (abs(cx - fx) + abs(cz - fz), cy - fy, math.hypot(cx - fx, cz - fz))
                if best is None or key < best[0]:
                    best = (key, (cx, cy, cz))
    return best[1] if best is not None else None


def _water_escape_active(st: dict, dim: str) -> bool:
    return (st.get("alive") is not False and st.get("ready") is not False
            and not st.get("in_lava") and str(st.get("dimension") or "overworld") == dim)


def _water_landing(ex: "Executor", state: "State", st: dict, dim: str) -> tuple[dict, Optional[bool]]:
    """None means still swimming. A dry sample without support is not completion."""
    for attempt in range(2):
        if not _water_escape_active(st, dim):
            return st, False
        if st.get("in_water") or st.get("submerged"):
            return st, None
        if attempt or st.get("on_ground") is not False:
            break
        card_hit("C-379", "短暂离水尚未落地，复读站位再判登岸")
        time.sleep(0.25)
        st = _refresh_status(ex, state)
    return st, nav_control.on_dry_ground(ex, st)


def _shallow_tunnel_inlet(ex: "Executor", st: dict, cache: Any, dim: str, feet: Cell) -> Cell | None:
    """Find a single falling-water feed that can be capped above walking height."""
    pos = _valid_vec3(st.get("pos"))
    if (pos is None or block_cell(pos) != feet or st.get("on_ground") is not True
            or st.get("in_water") is not True or st.get("submerged") is not False or st.get("in_vehicle")):
        return None
    x, y, z = feet
    read = _terrain_reader(
        ex.client, cache, dim,
        ((x + dx, h, z + dz) for dx in range(-2, 3) for dz in range(-2, 3) for h in range(y - 1, y + 3)),
        reason="核验浅水矿道的唯一来水与封堵后的净空", need_props=True, fresh=True, opaque=False,
    )

    def level(cell: Cell) -> str:
        block = read(cell)
        if _covered_block_name(block) not in ("water", "flowing_water"):
            return ""
        return str((block.get("properties") or {}).get("level"))

    if (level(feet) not in ("1", "2", "3", "4", "5", "6", "7")
            or _covered_block_name(read((x, y - 1, z))) not in SOLID_SUPPORT
            or _covered_block_name(read((x, y + 1, z))) not in _COVERED_AIR
            or _covered_block_name(read((x, y + 2, z))) not in SOLID_SUPPORT):
        return None
    inlet = None
    falling = ("8", "9", "10", "11", "12", "13", "14", "15")
    for dx, dz in _CARDINALS:
        side = (x + dx, y, z + dz)
        if _covered_block_name(read(side)) in SOLID_SUPPORT:
            continue
        if inlet is not None or level(side) not in falling:
            return None
        inlet = side
    if inlet is None:
        return None
    ix, _, iz = inlet
    if (level((ix, y + 1, iz)) not in falling
            or _covered_block_name(read((ix, y - 1, iz))) not in SOLID_SUPPORT):
        return None
    cap = (ix, y + 2, iz)
    if (_covered_block_name(read(cap)) not in _WATER_BLOCKS or is_protected_cell(cap)
            or nav.overlaps_player_aabb(pos, cap)):
        return None
    # No side feed can replace the falling column immediately below the cap.
    # Its solid neighbor also supplies a placement face without filling either tread cell.
    for dx, dz in _CARDINALS:
        lower = _covered_block_name(read((ix + dx, y + 1, iz + dz)))
        upper = _covered_block_name(read((ix + dx, y + 2, iz + dz)))
        if lower not in SOLID_SUPPORT and (lower not in _COVERED_AIR or upper not in SOLID_SUPPORT):
            return None
    if can_reach_block(ex, st, cap, reach=PLACE_EYE_REACH, passable=_COVERED_CLEAR,
                       reject_waterlogged=True, read_block=lambda cell: read(cell) or {}):
        return cap
    return None


def _cap_shallow_tunnel(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str, feet: Cell,
) -> Generator[dict, None, dict | None]:
    scope = state.world_scope()
    cap = _shallow_tunnel_inlet(ex, st, cache, dim, feet)
    if cap is None:
        return None
    state.refresh_inventory(ex.client)
    if not total_placeable(state):
        return None
    latest = _refresh_status(ex, state)
    if (state.world_scope() != scope or not _water_escape_active(latest, dim)
            or latest.get("pos") != st.get("pos") or latest.get("in_water") is not True
            or latest.get("submerged") is not False or latest.get("on_ground") is not True
            or latest.get("in_vehicle") or latest.get("sneaking") != st.get("sneaking")):
        raise Replan("堵水前站位变化，重新确认脱险路线")

    item, target = pick_placeable(state), list(cap)
    card_hit("C-1065", "干岸寻路失败，封住已核验的唯一落水入口，保留两格净空")
    placed = yield from _exec_step(
        "place", lambda: ex.place(item, pos=target, stop_on=("hurt", "death"), retries=0),
        on_ok=lambda: cache.invalidate(cap, dimension=dim), item=item, pos=target, reason="cap_shallow_water_inlet",
    )
    for attempt in range(7):
        if attempt:
            time.sleep(0.25)
        st = _refresh_status(ex, state)
        if state.world_scope() != scope or not _water_escape_active(st, dim) or st.get("in_vehicle"):
            raise Replan("堵水后脱险处境已变化")
        if not placed or st.get("submerged") or (st.get("in_water") is False and st.get("on_ground") is True):
            break
    return st


def _approach_shore(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str, shore: Cell, tried_shores: set[Cell], *,
    covered: bool, keep_tread: bool, try_control: bool, under_hostile_fire: bool, stop_on: tuple[str, ...],
    retry_busy: Optional[Callable[[], bool]] = None,
) -> Generator[dict, None, tuple[dict, Cell, str]]:
    pos = _valid_vec3(st.get("pos"))
    climbable = pos is not None and shore[1] <= block_cell(pos)[1] + 1
    surface = bool(st.get("in_water") and st.get("submerged") is False)
    target, rng, narrow = shore, 0.4, False
    if surface and climbable and not (covered or keep_tread or under_hostile_fire):
        water_sides = _shore_water_sides(ex, cache, dim, shore)
        backed = _backed_shore(ex, cache, dim, pos, shore, water_sides, tried_shores) if water_sides else None
        if backed is not None:
            target, rng = backed, 1
        elif len(water_sides) >= 3:
            tried_shores.add(shore)
            alternate = _find_dry_shore(ex, st, cache, dim, tried_shores, avoid_tips=True)
            if alternate is None:
                narrow = True  # Keep the only exit; just require the exact tread.
            else:
                shore = target = alternate
                card_hit("C-365", "避开三面临水的窄岸尖，改向较宽干地")
    tried_shores.add(shore)
    if try_control and not covered:
        if narrow:
            card_hit("C-365", "无更宽的岸格，仍尝试按键攀登唯一窄岸")
        climbed = yield from nav_control.control_shore_climb(ex, state, shore, inland=not (keep_tread or narrow))
        if climbed is not None:
            return (state.snapshot() if climbed else _refresh_status(ex, state)), shore, ""
        st = state.snapshot()
        if not _water_escape_active(st, dim) or not (st.get("in_water") or st.get("submerged")):
            return st, shore, ""

    # Preserve the exact second-cell goal on hostile approaches or unclassified banks.
    pos = _valid_vec3(st.get("pos"))
    if pos is not None and target == shore and not (covered or keep_tread or narrow):
        x, _, z = block_cell(pos)
        sx, y, sz = shore
        dx, dz = sx - x, sz - z
        if dx or dz:
            inland = (sx + (1 if dx > 0 else -1), y, sz) if abs(dx) >= abs(dz) else (
                sx, y, sz + (1 if dz > 0 else -1),
            )
            if inland not in tried_shores and _is_dry_standable(cache, ex.client, inland, dim):
                target = inland
                card_hit("C-367", "寻路目标由水线退到已核验的第二格干地")
    tried_shores.add(target)
    if under_hostile_fire:
        timeout = 2.2
    elif not climbable:
        timeout = 4.0
    elif covered or keep_tread or not (st.get("in_water") and st.get("submerged") is False):
        timeout = 5.0
    else:
        timeout = 7.5
        card_hit("C-365", "无近敌的水面可攀岸点使用 7.5 秒寻路")
    if rng == 1:
        card_hit("C-365", "上岸寻路瞄准水线后方已核验干地")
    else:
        card_hit("C-379", "登岸寻路使用精确干燥脚格")
    code = yield from _move_to_error(
        ex, [target[0] + 0.5, float(target[1]), target[2] + 0.5], rng=rng,
        timeout=timeout, stop_on=stop_on, retry_busy=retry_busy,
    )
    return _refresh_status(ex, state), shore, code


def _board_emergency_boat(ex: "Executor", state: "State", st: dict, cache: Any, dim: str) -> Generator[dict, None, bool]:
    from .expedition_water import _boat_reachable, _boats, _source
    from .recipes import BOAT_PLANKS

    boat = next((name for name in BOAT_PLANKS if state.count(name)), None)
    if boat is None or (pos := _valid_vec3(st.get("pos"))) is None or st.get("in_vehicle"):
        return False
    x, _, z = block_cell(pos)
    y = SEA_SURFACE_Y - 1
    targets = [(x + 2 * dx, y, z + 2 * dz) for dx, dz in _CARDINALS]
    read = _terrain_reader(
        ex.client, cache, dim,
        ((tx + dx, h, tz + dz) for tx, _, tz in targets
         for dx in (-1, 0, 1) for dz in (-1, 0, 1) for h in (y, y + 1)),
        reason="水面应急放船的实测水源与净空", fresh=True, need_props=lambda name: name == "water",
    )
    for target in targets:
        tx, _, tz = target
        if (is_protected_cell(target) or not can_reach_block(
                ex, st, target, reach=PLACE_EYE_REACH, passable=_COVERED_AIR | {"water"},
                reject_waterlogged=True)):
            continue
        if all(_source(read((tx + dx, y, tz + dz)) or {}) and
               _covered_block_name(read((tx + dx, y + 1, tz + dz))) in _COVERED_AIR
               for dx in (-1, 0, 1) for dz in (-1, 0, 1)):
            break
    else:
        return False

    scope = state.world_scope()
    stop_on = ("hurt", "death")
    source = "off-hand" if bare((state.inventory.get("offhand") or {}).get("name")) == boat else None
    card_hit("C-730", "无可达岸，优先在已核验净空的近处水面放船")
    try:
        receipt = ex.use_item(boat, target={"pos": list(target)}, source=source, stop_on=stop_on)
    except Replan as err:
        if _is_preemption(err):
            raise
        yield rec("use_item", item=boat, pos=target, error_code=failure(err)[0])
        return False
    yield rec("use_item", receipt, item=boat, pos=target)
    entity_id = (receipt.get("entity") or {}).get("id")
    st = _refresh_status(ex, state)
    pos = _valid_vec3(st.get("pos"))
    if (type(entity_id) is not int or state.world_scope() != scope or not _water_escape_active(st, dim)
            or st.get("in_water") is not True or st.get("submerged") is not False or pos is None):
        return False
    if not any(i == entity_id and math.dist(pos, hull) <= 2.8 and _boat_reachable(ex, st, hull, 3.25)
               for i, hull in _boats(ex, boat)):
        return False
    if not (yield from _exec_step("interact", lambda: ex.interact(entity_id=entity_id, stop_on=stop_on),
                                  surface_boat=entity_id)):
        return False
    st = _refresh_status(ex, state)
    vehicle = st.get("in_vehicle")
    return (state.world_scope() == scope and _water_escape_active(st, dim) and st.get("submerged") is False
            and isinstance(vehicle, Mapping) and vehicle.get("id") == entity_id)


@dataclass(frozen=True, slots=True)
class _WaterPillar:
    base: Cell
    support: Cell
    landing: Cell
    staging: tuple[float, float, float] | None
    dive: bool


def _water_pillar_support(block: Optional[dict]) -> bool:
    name = _covered_block_name(block)
    return name != OCCLUDED and nav_control._full(name) and _covered_floor(block)


def _find_water_pillar(ex: Executor, state: State, st: dict, cache: Any, dim: str,
                       pos: tuple[float, float, float], tried: set[Cell], budget: int) -> _WaterPillar | None:
    fx, fy, fz = block_cell(pos)
    columns = [(fx + dx, fz + dz) for _, dx, dz in _shore_columns(2) if dx * dx + dz * dz <= 4]
    columns.append((fx, fz))
    read = _terrain_reader(
        ex.client, cache, dim,
        ((x, y, z) for x, z in columns for y in range(fy - 6, fy + 5)),
        reason="水柱实底、岩壁、水面与落脚净空", fresh=True, opaque=False,
    )

    def name(cell: Cell) -> str:
        return _covered_block_name(read(cell))

    water_y = next((y for y in (SEA_SURFACE_Y - 1, fy + 1, fy, fy - 1)
                    if abs(y - fy) <= 1 and name((fx, y, fz)) in _WATER_BLOCKS
                    and name((fx, y + 1, fz)) in _COVERED_AIR), None)
    if water_y is None:
        return None
    backoff = _water_step_backoff(state)
    blocked = backoff.blocked if backoff else ()
    count = total_placeable(state)
    best = None
    best_cost = budget + 1
    for x, z in columns:
        cap = (x, water_y, z)
        landing = (x, water_y + 1, z)  # First dry feet height: Y=63 at sea level.
        if not all(name((x, y, z)) in _COVERED_AIR for y in range(water_y + 1, water_y + 4)):
            continue
        staging = None
        if math.hypot(x + 0.5 - pos[0], z + 0.5 - pos[2]) > 1.5 or nav.overlaps_player_aabb(pos, cap):
            for dx, dz in sorted(_CARDINALS, key=lambda d: math.hypot(x + d[0] + 0.5 - pos[0],
                                                                       z + d[1] + 0.5 - pos[2])):
                dest = (x + dx + 0.5, pos[1], z + dz + 0.5)
                ux, uz, length = nav_control._unit(pos, dest)
                if 0.25 <= length <= 1.5 and nav_control._swim_lane(ex, pos, ux, uz, length):
                    staging = dest
                    break
            else:
                continue
        for y in range(water_y, water_y - min(5, count), -1):
            base = (x, y, z)
            if (base in tried or base in blocked or is_protected_cell(base)
                    or name(base) not in _WATER_BLOCKS):
                break
            depth = water_y - y + 1
            if depth == 1:  # Ordinary one-block treads were already considered.
                continue
            below = (x, y - 1, z)
            support = below if _water_pillar_support(read(below)) else next(
                (side for dx, dz in _CARDINALS if name(side := (x + dx, y, z)) in _COVERED_ROCK), None,
            )
            if support is None:
                continue
            dive = eye_to_block_dist(staging or pos, base, sneaking=bool(st.get("sneaking"))) > PLACE_EYE_REACH
            cost = depth + 2 + (staging is not None) + dive  # Reserve a float and a climb.
            if cost < best_cost and (not dive or (type(st.get("oxygen")) in (int, float) and st["oxygen"] >= 12)):
                best = _WaterPillar(base, support, landing, staging, dive)
                best_cost = cost
            break
        if best_cost == 4:
            break
    return best


def _water_pillar_swimming(state: State, st: dict, scope: tuple[str, int, int], dim: str) -> bool:
    return (state.world_scope() == scope and _water_escape_active(st, dim)
            and not st.get("dimension_changing") and st.get("in_water") is True and not st.get("in_vehicle"))


def _float_water_pillar(ex: Executor, pos: Sequence[float], dim: str, *, building: bool) -> Generator[dict, None, bool]:
    if not nav_control._can_surface_jump(ex, pos, _COVERED_CLEAR, allow_bank=True, dimension=dim):
        return False
    card_hit("C-856", "水柱放置前恢复氧气或放置距离" if building else "水柱搭成后短控上浮至可攀高度")
    return (yield from nav_control._pulse(ex, "water_pillar_float", jump=True, ms=500, stop_on=("hurt", "death")))


def _climb_water_pillar(ex: Executor, state: State, st: dict, dim: str,
                        landing: Cell, *, floats_left: int) -> Generator[dict, None, bool]:
    scope = state.world_scope()
    max_floats = min(3, floats_left)
    for attempt in range(max_floats + 1):
        pos = _valid_vec3(st.get("pos"))
        if pos is None or not _water_pillar_swimming(state, st, scope, dim):
            return False
        if st.get("submerged") is False and pos[1] >= landing[1] - 0.35:
            break
        if attempt == max_floats or not (yield from _float_water_pillar(ex, pos, dim, building=False)):
            return False
        st = _refresh_status(ex, state)
    dx, dz, length = nav_control._unit(pos, (landing[0] + 0.5, landing[1], landing[2] + 0.5))
    if (landing[1] - math.floor(pos[1]) not in (0, 1) or not 0.3 <= length <= 1.65
            or not nav_control._guard(ex, pos, dx, dz, length, landing=landing,
                                      swim=True, jump=True, protected_fn=is_protected_cell)):
        return False
    # The checked sweep ends on the column; don't use a bank's longer runout.
    card_hit("C-856", "向已搭成的一格干地柱短跳，复核干地落脚")
    ok = yield from nav_control._pulse(ex, "water_pillar_climb", forward=True, jump=True,
                                       yaw=math.atan2(-dx, -dz), ms=500, stop_on=("hurt", "death"))
    st, landed = _water_landing(ex, state, _refresh_status(ex, state), dim)
    return bool(ok and landed and state.world_scope() == scope and block_cell(st["pos"]) == landing)


def _build_water_pillar(ex: Executor, state: State, st: dict, cache: Any, dim: str, plan: _WaterPillar,
                        tried: set[Cell], budget: int) -> Generator[dict, None, bool]:
    scope = state.world_scope()
    stop_on = ("hurt", "death")
    x, bottom, z = plan.base
    floats_left = budget - (plan.landing[1] - bottom) - 1 - (plan.staging is not None) - plan.dive
    recoveries_left = 2
    pos = _valid_vec3(st.get("pos"))
    if pos is None or not _water_pillar_swimming(state, st, scope, dim):
        return False
    if plan.staging is not None:
        dx, dz, length = nav_control._unit(pos, plan.staging)
        if not 0.25 <= length <= 1.5 or not nav_control._swim_lane(ex, pos, dx, dz, length):
            return False
        jump = not st.get("submerged") and nav_control._can_surface_jump(
            ex, pos, _COVERED_CLEAR, allow_bank=True, dimension=dim,
        )
        if jump:
            card_hit("C-856", "靠近水柱时沿已核验水道踩水防沉")
        ok = yield from nav_control._pulse(ex, "water_pillar_approach", forward=True, jump=jump,
                                           yaw=math.atan2(-dx, -dz), ms=min(400, max(150, int(280 * length))),
                                           stop_on=stop_on)
        st = _refresh_status(ex, state)
        if not ok or not _water_pillar_swimming(state, st, scope, dim):
            return False
    if plan.dive:
        pos = _valid_vec3(st.get("pos"))
        if (pos is None or not _breathing_at_surface(ex, st) or type(st.get("oxygen")) not in (int, float)
                or not st["oxygen"] >= 12):
            return False
        fy = math.floor(pos[1])
        if not all(_covered_block_name(_read_block(cache, ex.client, (a, y, b), dim, fresh=True)) in _WATER_BLOCKS
                   for a, b in nav_control._sweep(pos) for y in range(fy - 2, fy)):
            return False
        ok = yield from nav_control._pulse(ex, "water_pillar_dip", sneak=True, ms=450, stop_on=stop_on)
        st = _refresh_status(ex, state)
        if not ok:
            return False

    def place(item: str, cell: Cell) -> dict:
        result = ex.place(item, pos=list(cell), stop_on=stop_on, retries=0)
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("水柱放置被中断") from ApiError("interrupted")
        return result

    support = plan.support
    for y in range(bottom, plan.landing[1]):
        cell = (x, y, z)
        while True:
            pos = _valid_vec3(st.get("pos"))
            if (pos is None or not _water_pillar_swimming(state, st, scope, dim)
                    or math.hypot(x + 0.5 - pos[0], z + 0.5 - pos[2]) > 1.65
                    or _covered_block_name(_read_block(cache, ex.client, cell, dim, fresh=True)) not in _WATER_BLOCKS
                    or not _water_pillar_support(_read_block(cache, ex.client, support, dim, fresh=True))):
                return False
            oxygen = st.get("oxygen")
            breath_ok = st.get("submerged") is False or (type(oxygen) in (int, float) and oxygen >= 10)
            if breath_ok and _water_place_reachable(ex, st, pos, cell):
                if st.get("submerged") and not plan.dive:
                    card_hit("C-856", "放置潜行后沉头，氧气与距离仍足够，继续搭柱")
                break
            if not (recoveries_left and floats_left and (st.get("submerged") or pos[1] < plan.landing[1] - 0.35)
                    and (yield from _float_water_pillar(ex, pos, dim, building=True))):
                return False
            recoveries_left -= 1
            floats_left -= 1
            st = _refresh_status(ex, state)
        state.refresh_inventory(ex.client)
        if not total_placeable(state):
            return False
        item = pick_placeable(state)
        if y == bottom:
            card_hit("C-856", "无可达干岸与可用船，沿观测实底或岩壁开始搭水柱")
        tried.add(cell)
        placed = yield from _exec_step(
            "place", lambda: place(item, cell),
            on_ok=lambda: _remember_water_step(state, cache, dim, cell),
            item=item, pos=list(cell), reason="water_pillar",
        )
        if not placed or _covered_block_name(_read_block(cache, ex.client, cell, dim, fresh=True)) != item:
            return False
        st = _refresh_status(ex, state)
        support = cell
    return (yield from _climb_water_pillar(ex, state, st, dim, plan.landing, floats_left=floats_left))


def escape_water_to_shore(
    ex: "Executor", state: "State", *, max_steps: int = 10, stop_at_open_water: bool = False,
    night_surface: bool = False,
    shore_only: bool = False, surfaced_from_below: bool = False,
    cooling_resurface_from: tuple[float, float, float] | None = None,
) -> Generator[dict, None, bool]:
    """优先经可攀登干岸脱水；潜水时先上浮或走有顶水路，再考虑垫脚。"""
    # A repeated cooling resurface may also finish with observed horizontal escape
    # while still afloat. It uses the same shore/step choices, but a short swim budget.
    recovery_scope = state.world_scope() if cooling_resurface_from is not None else None
    st = _refresh_status(ex, state)
    started_submerged = surfaced_from_below or st.get("submerged") is True
    dim = str(st.get("dimension") or "overworld")

    cache = voxel_cache_for(state)
    tried_shores, tried_digs, tried_places = set(), set(), set()
    control_unsupported, shore_fails = False, 0
    placed_shore: Optional[Cell] = None
    failed_shore: Optional[Cell] = None
    steps_left = max(0, int(max_steps))
    roof_attempted = bank_dug = False
    surface_pulsed = False
    checked_inlet = False
    boat_attempted = False
    pillar_attempted = False
    pillar_misses = 0
    night_open_water = False
    extra_swim_pulses = _NIGHT_SWIM_EXTRA_PULSES

    def active() -> bool:
        return _water_escape_active(st, dim)

    def hostile_nearby() -> bool:
        nh = st.get("nearest_hostile")
        dist = nh.get("dist") if isinstance(nh, dict) else None
        return ((isinstance(dist, (int, float)) and not isinstance(dist, bool) and dist <= 16.0)
                or isinstance(state.get_recent_hurt(max_age_s=6.0), dict))

    def check_landing(*, settling: bool = False) -> Optional[bool]:
        nonlocal st
        st, landed = _water_landing(ex, state, st, dim)
        if recovery_scope is not None and state.world_scope() != recovery_scope:
            return False
        if (landed is False and night_open_water and active() and st.get("on_ground") is False
                and (pos := _valid_vec3(st.get("pos"))) is not None and _above_water(state, pos)):
            card_hit("C-733", "夜间续游中短暂弹出水面但仍悬在水上，保留本轮登岸")
            return None
        if landed and not settling:
            _OPEN_WATER_SEARCHES.pop(state, None)
            clear_pending_water_steps(state)
        return landed

    def finish_shore(approach: Sequence[float], *, advance: bool = True) -> Generator[dict, None, Optional[bool]]:
        nonlocal st, steps_left
        landed = check_landing(settling=True)
        if landed is not True:
            return landed
        if not hostile_nearby():
            feet = block_cell(st["pos"])
            water_sides = _shore_water_sides(ex, cache, dim, feet)
            if water_sides:
                if advance and steps_left:
                    inland = _backed_shore(ex, cache, dim, approach, feet, water_sides)
                    if inland is not None:
                        steps_left -= 1
                        card_hit("C-365", "踩到水线落脚格，再精确前往岸内干地")
                        yield from _move_to_bounded(
                            ex, [inland[0] + 0.5, float(inland[1]), inland[2] + 0.5], rng=0.4,
                            timeout=2.2, stop_on=("hurt", "death"), retry_busy=lambda: False,
                        )
                card_hit("C-365", "水线落地稍后复查，排除回弹入水")
                time.sleep(0.45)
                st = _refresh_status(ex, state)
                return check_landing()
        _OPEN_WATER_SEARCHES.pop(state, None)
        clear_pending_water_steps(state)
        return True

    def under_solid_roof() -> bool:
        pos = _valid_vec3(st.get("pos"))
        if not st.get("submerged") or pos is None:
            return False
        feet = block_cell(pos)
        roof = _observed_roof(ex.client, cache, dim, feet, pos)
        if roof is not None and (roof[0], roof[2]) != (feet[0], feet[2]):
            card_hit("C-466", "水平碰撞箱重叠的悬挑格命中实心顶板")
        return roof is not None

    def place_shore_step(cell: Cell) -> Generator[dict, None, bool]:
        tried_places.add(cell)
        step_pos, block = list(cell), pick_placeable(state)

        def remember_step() -> None:
            nonlocal placed_shore
            _remember_water_step(state, cache, dim, cell)
            placed_shore = (cell[0], cell[1] + 1, cell[2])

        return (yield from _exec_step(
            "place", lambda: ex.place(block, pos=step_pos), on_ok=remember_step, item=block, pos=step_pos,
        ))

    def retire_spawn_bank(bank: Cell) -> None:
        # ep-001017: after the platform was admitted as a last resort, every dispatch
        # pathfound to Y=64, timed out, dived under the slab and dug out the spawn
        # platform. Clear the admission and swim out before trying that bank again.
        search = _open_water_search(state)
        search.spawn_last_resort = False
        search.spawn_failed_until = time.monotonic() + _SPAWN_BANK_COOLDOWN_S
        search.blind_legs = 0
        search.bypassed_shore = bank

    def swim_toward_spawn_step(cell: Cell) -> Generator[dict, None, bool]:
        nonlocal st
        pos = _valid_vec3(st.get("pos"))
        if pos is None:
            return False
        dx, dz, dist = nav_control._unit(pos, (cell[0] + 0.5, pos[1], cell[2] + 0.5))
        if dist < 0.6 or not nav_control._swim_lane(ex, pos, dx, dz, min(1.5, dist)):
            return False
        yaw = math.atan2(-dx, -dz)
        card_hit("C-1466", "出生石台台阶还差一点，沿已验证水道靠近")
        ok, _ = yield from _control_step(
            ex, forward=True, jump=not st.get("submerged"), yaw=yaw, ms=600,
        )
        st = _refresh_status(ex, state)
        after = _valid_vec3(st.get("pos"))
        if not ok or after is None:
            return False
        advance = -(after[0] - pos[0]) * math.sin(yaw) - (after[2] - pos[2]) * math.cos(yaw)
        return advance >= _SPAWN_MIN_SWIM_ADVANCE

    def place_spawn_bank_ladder(anchor: Cell, step: Cell) -> Generator[dict, None, bool]:
        nonlocal st
        for cell in (anchor, step):
            state.refresh_inventory(ex.client)
            if total_placeable(state) < 1:
                return False
            block, pos = pick_placeable(state), list(cell)
            tried_places.add(cell)
            ok = yield from _exec_step(
                "place", lambda b=block, p=pos: ex.place(b, pos=p),
                on_ok=lambda c=cell: _remember_water_step(state, cache, dim, c),
                item=block, pos=pos, reason="spawn_bank_ladder",
            )
            if not ok:
                return False
            st = _refresh_status(ex, state)
        return True

    def can_try_pillar(under_fire: bool) -> bool:
        return (not (shore_only or pillar_attempted or control_unsupported)
                and (night_surface or st.get("is_day") is False or under_fire)
                and steps_left >= 3 and st.get("in_water") is True and st.get("submerged") is False
                and active() and not st.get("dimension_changing") and not st.get("in_vehicle")
                and nav_control.available(ex))

    def try_pillar(under_fire: bool) -> Generator[dict, None, bool | None]:
        from .recipes import BOAT_PLANKS

        nonlocal st, pillar_attempted, boat_attempted
        if not can_try_pillar(under_fire) or (pos := _valid_vec3(st.get("pos"))) is None:
            return None
        state.refresh_inventory(ex.client)
        if total_placeable(state) < 4 or not _breathing_at_surface(ex, st):
            return None
        pillar_attempted = True
        budget = steps_left + 1
        plan = _find_water_pillar(ex, state, st, cache, dim, pos, tried_places, budget)
        if plan is None:
            return None
        if not boat_attempted and any(state.count(boat) for boat in BOAT_PLANKS):
            scope = state.world_scope()
            boat_attempted = True
            if (yield from _board_emergency_boat(ex, state, st, cache, dim)):
                return True
            st = _refresh_status(ex, state)
            if state.world_scope() != scope or not active() or st.get("in_vehicle"):
                return False
            after = _valid_vec3(st.get("pos"))
            if after is None or math.dist(after, pos) > 0.35 or not _breathing_at_surface(ex, st):
                return check_landing() is True  # The boat attempt invalidated the build plan.
        landed = yield from _build_water_pillar(ex, state, st, cache, dim, plan, tried_places, budget)
        if landed:
            _OPEN_WATER_SEARCHES.pop(state, None)
            clear_pending_water_steps(state)
        elif plan.base in tried_places:
            backoff = _water_step_backoff(state, create=True)
            assert backoff is not None
            backoff.blocked[plan.base] = time.monotonic() + _WATER_STEP_BACKOFF_S
        return landed

    while True:
        landing = check_landing()
        if landing is not None:
            return landing
        if (cooling_resurface_from is not None and (pos := _valid_vec3(st.get("pos"))) is not None
                and not _same_resurface_site(pos, cooling_resurface_from) and _breathing_at_surface(ex, st)):
            return True
        if not steps_left:
            return False
        steps_left -= 1
        nh_cur = st.get("nearest_hostile") if isinstance(st.get("nearest_hostile"), dict) else None
        nh_name = bare(nh_cur.get("name")).strip().lower() if nh_cur else ""
        nh_dist_raw = nh_cur.get("dist") if nh_cur else None
        nh_dist = float(nh_dist_raw) if isinstance(nh_dist_raw, (int, float)) and not isinstance(nh_dist_raw, bool) else 99.0
        recent_hurt = state.get_recent_hurt(max_age_s=6.0) if hasattr(state, "get_recent_hurt") else None
        if ((night_surface or stop_at_open_water)
                and isinstance(recent_hurt, dict) and bare(recent_hurt.get("source")) == "drown"):
            if st.get("submerged") is False:
                if night_surface:
                    card_hit("C-733", "夜间上浮后旧溺水伤害不把登岸短控转成交战脱敌")
                recent_hurt = None  # Old drowning damage is not an attacker to flee.
            elif night_surface:
                card_hit("C-929", "夜间未确认头部出水，保留近期溺水伤情")
        under_hostile_fire = (nh_cur is not None and nh_dist <= 16.0) or isinstance(recent_hurt, dict)
        flee_thresh = effective_hostile_flee_dist(state, nh_name) if nh_cur else 9.0
        # 仅当敌怪真正进入逃跑预警圈（nh_dist < flee_thresh）或 6s 内刚受击时，浮水态才转交 _flee_hostile；
        # 敌怪在预警圈外（如 enderman 10.6m >= 9.0m）必须留在本函数继续执行上岸/垫脚/挖岸，严禁来回乒乓空转。
        if placed_shore is None and under_hostile_fire and not st.get("submerged") and (
            isinstance(recent_hurt, dict) or (nh_cur is not None and nh_dist < flee_thresh)
        ):
            with closing(_flee_hostile(ex, state, protected_steps=tried_places)) as flee:
                for _ in range(steps_left + 1):
                    try:
                        yield next(flee)
                    except StopIteration:
                        break
                    st = _refresh_status(ex, state)
            return check_landing() is True

        if placed_shore is None and shore_fails >= 2 and failed_shore is not None and not under_solid_roof():
            if (landing := (yield from try_pillar(under_hostile_fire))) is not None:
                return landing
            approach = _valid_vec3(st.get("pos")) or failed_shore
            used, relocated = yield from nav_control.control_swim_along_shore(
                ex, state, failed_shore, max_steps=steps_left + 1,
            )
            st = state.snapshot()
            steps_left -= max(0, used - 1)
            if not relocated:
                return (yield from finish_shore(approach)) is True
            tried_shores.clear()
            failed_shore, shore_fails = None, 0
            pillar_misses = 0
            continue

        shore, placed_shore = placed_shore, None
        using_step = shore is not None and _is_dry_standable(cache, ex.client, shore, dim)
        if using_step:
            card_hit("C-379", "垫脚成功后优先攀登该格上方")
            card_hit("C-367", "放置后不交接或换岸，先尝试正上方落脚格")
        else:
            shore = None
        if shore is None and (dig_cell := _find_soft_overhang(ex, st, cache, dim, tried_digs, tried_places)) is not None:
            tried_digs.add(dig_cell)
            yield from _break_soft_overhang(ex, cache, dim, dig_cell)
        else:
            p_cur = _valid_vec3(st.get("pos"))
            cur_cell = block_cell(p_cur) if p_cur is not None else None
            cur_fy = cur_cell[1] if cur_cell is not None else None
            high_bank = None
            if shore is None:
                if under_hostile_fire and p_cur is not None:
                    ents = _collect_nearby_hostiles(ex, p_cur[0], p_cur[1], p_cur[2], nh_cur or {}, radius=18)
                    threats: list[tuple[float, float, str, float, Optional[int]]] = []
                    for ent in ents:
                        ep = _valid_vec3(ent.get("pos"))
                        if ep is None:
                            continue
                        threats.append((
                            ep[0], ep[2],
                            bare(ent.get("name")).strip().lower(),
                            math.hypot(p_cur[0] - ep[0], p_cur[2] - ep[2]),
                            ent.get("id") if isinstance(ent.get("id"), int) and not isinstance(ent.get("id"), bool) else None,
                        ))
                    shore = _find_safe_dry_shore_away(ex, st, cache, dim, threats, tried_shores=tried_shores)
                if shore is None:
                    shore = _find_dry_shore(
                        ex, st, cache, dim, tried_shores, max_radius=1 if shore_only else 6,
                        foot_y=SEA_SURFACE_Y - 1 if shore_only else None,
                        include_high=not shore_only and not st.get("submerged"),
                    )
            # Only high banks retain the second attempt that gates long lateral relocation.
            if shore is None and failed_shore is not None and cur_fy is not None and _is_dry_standable(
                cache, ex.client, failed_shore, dim,
            ):
                if failed_shore[1] > cur_fy + 1:
                    shore = failed_shore
                else:
                    card_hit("C-365", "已试过的低岸唇不原地重撞")
                    failed_shore = None
            if not shore_only and shore is not None and cur_fy is not None and shore[1] > cur_fy + 2:
                high_bank, shore = shore, None
            shore_climbable = shore is not None and (cur_fy is None or shore[1] <= cur_fy + 1)
            spawn_bank = (shore is not None and _open_water_search(state).spawn_last_resort
                          and time.monotonic() >= _open_water_search(state).spawn_failed_until
                          and _spawn_bank(state, dim, shore))
            if not shore_climbable and st.get("submerged") and not shore_only:
                if under_solid_roof():
                    card_hit("C-368", "水下无可直接登岸点，先走已验证的有顶水路")
                    st, steps_left, roof_attempted = yield from _escape_covered_water(
                        ex, state, st, cache, dim, steps_left + 1, roof_attempted, protected_steps=tried_places,
                    )
                    if stop_at_open_water and roof_attempted and st.get("submerged") is False:
                        _remember_covered_water(state, st, dim)
                        if cooling_resurface_from is None:
                            return True  # The opened column already provides verified air.
                    continue
                if not surface_pulsed and not control_unsupported and nav_control.available(ex):
                    card_hit("C-368", "水下无可直接登岸点，先检查垂直上浮再选垫脚")
                    jumped = yield from nav_control.control_surface_jump(ex, state)
                    st = state.snapshot()
                    if jumped is not None:
                        surface_pulsed = True
                        continue
                    card_hit("C-482", "未发上浮脉冲，保留本轮试跳机会")
                    if not active():
                        return False
                    if not st.get("submerged") or _valid_vec3(st.get("pos")) != p_cur:
                        continue
            step_cell = soft_dig = None
            if not shore_climbable and not using_step:
                state.refresh_inventory(ex.client)
                if spawn_bank and st.get("submerged") is False:
                    if total_placeable(state) < 2:
                        retire_spawn_bank(shore)
                        tried_shores.add(shore)
                        shore = None
                        card_hit("C-1466", "出生石台搭阶不足两块垫块，清最后兜底并外游冷却")
                        continue
                    ladder = _spawn_bank_ladder(ex, st, cache, dim, shore)
                    if ladder is None:
                        retire_spawn_bank(shore)
                        tried_shores.add(shore)
                        shore = None
                        card_hit("C-1466", "出生浮台边没有可搭的两格台阶，清最后兜底并外游冷却")
                        continue
                    anchor, step = ladder
                    spawn_pos = _valid_vec3(st.get("pos"))
                    reachable = (
                        spawn_pos is not None
                        and not nav.overlaps_player_aabb(spawn_pos, anchor)
                        and can_reach_block(ex, st, anchor, reach=PLACE_EYE_REACH, check_los=False)
                        and _water_place_reachable(ex, st, spawn_pos, step)
                    )
                    if not reachable:
                        # The platform is still too far for a bottom-face placement.
                        # Close the water gap instead of pathfinding to its Y=64 top.
                        if (yield from swim_toward_spawn_step(step)):
                            continue
                        retire_spawn_bank(shore)
                        tried_shores.add(shore)
                        shore = None
                        card_hit("C-1466", "出生石台台阶不可达，清最后兜底并外游冷却")
                        continue
                    if not (yield from place_spawn_bank_ladder(anchor, step)):
                        retire_spawn_bank(shore)
                        tried_shores.add(shore)
                        shore = None
                        card_hit("C-1466", "出生石台贴顶搭阶放置失败，放弃该岸并外游冷却")
                        continue
                    card_hit("C-1466", "出生石台贴顶搭 Y=62 两格台阶")
                    step_feet = (step[0], step[1] + 1, step[2])
                    if not (yield from _move_to_bounded(
                        ex, [step_feet[0] + 0.5, float(step_feet[1]), step_feet[2] + 0.5],
                        rng=0.4, timeout=5.0, stop_on=("hurt", "death"),
                    )):
                        retire_spawn_bank(shore)
                        tried_shores.add(shore)
                        shore = None
                        card_hit("C-1466", "出生石台台阶登岸超时，清最后兜底并外游冷却")
                        continue
                    st = _refresh_status(ex, state)
                    if check_landing() is not True:
                        retire_spawn_bank(shore)
                        tried_shores.add(shore)
                        shore = None
                        card_hit("C-1466", "出生石台台阶未确认干地，清最后兜底并外游冷却")
                        continue
                    if (yield from _move_to_bounded(
                        ex, [shore[0] + 0.5, float(shore[1]), shore[2] + 0.5],
                        rng=0.4, timeout=2.2, stop_on=("hurt", "death"),
                    )):
                        st = _refresh_status(ex, state)
                        check_landing()
                        card_hit("C-1466", "出生石台台阶登上台面")
                    return True
                if total_placeable(state) >= 1:
                    if (high_bank is None and shore is None and not (shore_only or st.get("submerged"))
                            and p_cur is not None and cur_cell is not None):
                        recent = _recent_swim_footing(state, p_cur, _open_water_search(state), tried_shores)
                        if recent is not None and recent[1] > cur_cell[1] + 2 and max(
                            abs(recent[0] - cur_cell[0]), abs(recent[2] - cur_cell[2]),
                        ) <= 2:
                            high_bank = recent
                    step_cell = _find_step_cell(ex, state, st, cache, dim, tried_places,
                                                bank=high_bank, at_waterline=shore_only)
                if step_cell is None and not bank_dug and not shore_only:
                    soft_dig = _find_soft_bank_dig_cell(ex, st, cache, dim, tried_digs, tried_places)
            if step_cell is not None:
                if high_bank is not None:
                    card_hit("C-854", "沿陡岸方向放置有支撑的一格登岸垫脚")
                yield from place_shore_step(step_cell)
            elif soft_dig is not None:
                bank_dug = True
                card_hit("C-367", "无可用低岸与垫脚，单次开凿已验证的脱困台阶")
                tried_digs.add(soft_dig)
                dig_pos = list(soft_dig)
                yield from _exec_step(
                    "dig",
                    lambda: ex.dig(dig_pos),
                    on_ok=lambda: cache.invalidate(dig_pos, dimension=dim),
                    pos=dig_pos,
                )
            elif (shore is not None and not shore_climbable and cur_cell is not None and nav_control.available(ex)
                  and (shore_only or (st.get("submerged") is False and cur_fy == SEA_SURFACE_Y - 1))
                  and _floating_ocean_bank(ex, cache, dim, shore)
                  and _over_deep_water(ex, cache, dim, cur_cell)):
                # A dry stance above a water-backed slab is not a landing from
                # the adjacent water. A pathfind can dive under the slab.
                tried_shores.add(shore)
                _open_water_search(state).bypassed_shore = shore
                card_hit("C-566", "拒绝寻路钻入悬空高岸，改查切向水路换岸")
                used, _ = yield from nav_control.control_swim_along_shore(ex, state, shore, max_steps=steps_left + 1)
                steps_left -= max(0, used - 1)
                if used == 0:
                    yield from nav_control.control_shore_slide(ex, state, shore)
                st = state.snapshot()
                if (landing := (yield from finish_shore(p_cur or shore))) is not None:
                    return landing
                continue
            elif shore is not None:
                covered = under_solid_roof()

                def retry_busy() -> bool:
                    nonlocal st, steps_left
                    st = _refresh_status(ex, state)
                    if (not steps_left or covered or not active()
                            or not (st.get("in_water") or st.get("submerged")) or under_solid_roof()):
                        return False
                    steps_left -= 1
                    return True

                stop_on = ("hurt", "death")
                oxygen = st.get("oxygen")
                if st.get("submerged") and (
                    not isinstance(oxygen, (int, float)) or isinstance(oxygen, bool)
                    or not math.isfinite(oxygen) or oxygen <= 6
                    or (isinstance(recent_hurt, dict) and bare(recent_hurt.get("source")) == "drown")
                ):
                    card_hit("C-362", "水下有溺水风险，登岸寻路不中断于掉血")
                    stop_on = ("death",)
                keep_tread = shore in tried_digs or (shore[0], shore[1] - 1, shore[2]) in tried_places
                st, shore, shore_error = yield from _approach_shore(
                    ex, state, st, cache, dim, shore, tried_shores, covered=covered, keep_tread=keep_tread,
                    try_control=shore_climbable and shore != failed_shore, under_hostile_fire=under_hostile_fire,
                    stop_on=stop_on, retry_busy=retry_busy,
                )
                if spawn_bank and shore_error in ("timeout", "path_not_found"):
                    retire_spawn_bank(shore)
                    tried_shores.add(shore)
                    shore = None
                    card_hit("C-1466", "出生石台直接登岸失败，清最后兜底并外游冷却")
                    continue
                approach = p_cur or shore
                landing = yield from finish_shore(approach, advance=not keep_tread)
                if landing is not None:
                    return landing
                if (shore_error == "path_not_found" and steps_left and not (checked_inlet or shore_only)
                        and cur_cell is not None):
                    checked_inlet = True
                    after = yield from _cap_shallow_tunnel(ex, state, st, cache, dim, cur_cell)
                    if after is not None:
                        st = after
                        landed = check_landing()
                        if landed is False:
                            raise Replan("堵水后未确认干地承重")
                        return landed is True
                shore_fails = shore_fails + 1 if shore == failed_shore else 1
                pillar_misses += 1
                failed_shore = shore
                if st.get("submerged") and (covered or under_solid_roof()):
                    st, steps_left, roof_attempted = yield from _escape_covered_water(
                        ex, state, st, cache, dim, steps_left, roof_attempted, protected_steps=tried_places,
                    )
                    if stop_at_open_water and roof_attempted and st.get("submerged") is False:
                        _remember_covered_water(state, st, dim)
                        return True
                elif (shore_climbable and steps_left and not (covered or using_step or under_hostile_fire)
                      and st.get("in_water") and st.get("submerged") is False and not hostile_nearby()):
                    state.refresh_inventory(ex.client)
                    if total_placeable(state) and (
                        step_cell := _find_step_cell(ex, state, st, cache, dim, tried_places, bank=failed_shore,
                                                     at_waterline=shore_only)
                    ) is not None:
                        steps_left -= 1
                        card_hit("C-365", "登岸失败，在朝岸的水格放一块可攀台阶")
                        placed = yield from place_shore_step(step_cell)
                        st = _refresh_status(ex, state)
                        if placed or not active() or not steps_left or hostile_nearby():
                            continue
                    slid = yield from nav_control.control_shore_slide(ex, state, failed_shore)
                    st = state.snapshot()
                    if slid is not None:
                        steps_left -= 1
                        if slid:
                            shore_fails = 0  # Rescan from here, retaining rejected shore cells.
                            pillar_misses = 0
                        landing = yield from finish_shore(approach)
                        if landing is not None:
                            return landing
                continue
            elif control_unsupported or shore_only:
                break
            else:
                hostile_pos = _valid_vec3(nh_cur.get("pos")) if nh_cur else None
                yaw, search, mode, swim_shore = _open_water_heading(
                    ex, state, cache, dim, p_cur, hostile_pos, tried_shores, submerged=bool(st.get("submerged")),
                    local_bank=high_bank,
                )
                if (stop_at_open_water and mode in ("blind", "spawn") and not st.get("submerged")
                        and covered_water_recovery_pending(state)):
                    return False  # Do not swim back into an unobserved pocket after finding air.
                if (cooling_resurface_from is None and stop_at_open_water
                        and mode in ("blind", "spawn") and dim == "overworld"
                        and not (mode == "spawn" and search.spawn_last_resort)
                        and p_cur is not None and SEA_SURFACE_Y - 2 <= p_cur[1] < SEA_SURFACE_Y + 1
                        and cur_cell is not None and _over_deep_water(ex, cache, dim, cur_cell)
                        and _breathing_at_surface(ex, st)):
                    if open_water_surface_cooling(state, st):
                        return False
                    # Neither the local scan nor the offshore radar found a usable stance.
                    # Do not spend the emergency budget swimming without an observed shore.
                    scope = state.world_scope()
                    if not boat_attempted:
                        boat_attempted = True
                        if (yield from _board_emergency_boat(ex, state, st, cache, dim)):
                            return True
                        st = state.snapshot()
                    if state.world_scope() != scope or not active():
                        return False
                    if (not st.get("in_vehicle") and _breathing_at_surface(ex, st)
                            and (pos := _valid_vec3(st.get("pos"))) is not None
                            and math.dist(pos, p_cur) < 2):
                        if (landing := (yield from try_pillar(under_hostile_fire))) is not None:
                            return landing
                        _note_shoreless_surface(search, pos, immediate=night_surface and started_submerged)
                        return False
                    continue  # A boat action changed the observed stance; rescan before doing anything else.
                pillar_misses += 1
                progressing_to_low_bank = (swim_shore is not None and cur_fy is not None
                                           and swim_shore[1] <= cur_fy + 1 and not search.detour_idx)
                if pillar_misses >= 2 and mode != "retreat" and not progressing_to_low_bank:
                    if (landing := (yield from try_pillar(under_hostile_fire))) is not None:
                        return landing
                swim_ms = 600
                if (swim_shore is not None and p_cur is not None and cur_fy is not None
                        and swim_shore[1] > cur_fy + 2 and not st.get("submerged")):
                    # The high feet cell is a bearing only. Close the water gap, then
                    # slide along a checked lane and rescan for a ramp or usable tread.
                    dx, dz = swim_shore[0] + 0.5 - p_cur[0], swim_shore[2] + 0.5 - p_cur[2]
                    gap = math.hypot(dx, dz)
                    can_approach = gap >= 1.5 and nav_control._swim_lane(
                        ex, p_cur, dx / gap, dz / gap, min(1.5, gap - 0.5),
                    )
                    if not can_approach or search.detour_idx:
                        card_hit("C-854", "陡岸不可直登，尝试沿核验的切向水道寻找低坡")
                        slid = yield from nav_control.control_shore_slide(ex, state, swim_shore)
                        st = state.snapshot()
                        if slid is not None:
                            search.detour_idx = 0
                            if slid:
                                pillar_misses = 0
                                continue
                        if slid is False or not can_approach:
                            if pillar_misses == 1 and can_try_pillar(under_hostile_fire) and total_placeable(state) >= 4:
                                steps_left -= int(slid is False)
                                continue  # Recheck the shoreline once before building.
                            return (yield from finish_shore(p_cur)) is True
                        if not active() or not st.get("in_water") or st.get("submerged") or _valid_vec3(st.get("pos")) != p_cur:
                            continue
                    yaw = math.atan2(-dx, -dz)
                    card_hit("C-854", "沿已验证水道短游靠近陡岸")
                    swim_ms = 350
                if cooling_resurface_from is not None:
                    if p_cur is None or st.get("submerged"):
                        return False
                    seen: dict[Cell, str] = {}
                    for turn in _SWIM_DETOURS:
                        heading = yaw + turn
                        if nav_control._swim_lane(ex, p_cur, -math.sin(heading), -math.cos(heading), 2.5, seen=seen):
                            yaw = heading
                            break
                    else:
                        return False
                started_night_swim = (cooling_resurface_from is None and night_surface
                                      and not night_open_water and mode != "retreat"
                                      and cur_cell is not None and _observed_open_water(state, cur_cell))
                if started_night_swim:
                    night_open_water = True
                ok, err_code = yield from _control_step(
                    ex, forward=True, jump=mode != "retreat", yaw=yaw, ms=swim_ms,
                    record_extra={"night_open_water": True} if started_night_swim else None,
                )
                st = _refresh_status(ex, state)
                if not ok and err_code == "unsupported_api":
                    control_unsupported = True
                else:
                    after = _valid_vec3(st.get("pos"))
                    advance = (-(after[0] - p_cur[0]) * math.sin(yaw) - (after[2] - p_cur[2]) * math.cos(yaw)
                               if after is not None and p_cur is not None else 0.0)
                    stalled = not ok or advance < _SPAWN_MIN_SWIM_ADVANCE
                    if night_open_water and extra_swim_pulses and not stalled and mode != "retreat":
                        # Preserve the normal budget for failed pulses and bank/roof work.
                        extra_swim_pulses -= 1
                        steps_left += 1
                    search.spawn_stalled = mode == "spawn" and bool(st.get("submerged")) and stalled
                    if mode in ("shore", "spawn"):
                        search.detour_idx = 0 if ok and advance >= 0.4 else (search.detour_idx + 1) % len(_SWIM_DETOURS)
                    elif mode == "retreat":
                        if stalled and (retreat := search.spawn_retreat) is not None:
                            retreat.turn = (retreat.turn + 1) % len(_SPAWN_RETREAT_TURNS)
                    elif not ok or advance < 0.4:
                        search.blind_pulses = _BLIND_SWIM_LEG_PULSES
                continue
        st = _refresh_status(ex, state)

    return check_landing() is True


def _observe_contact_fire(ex: "Executor", state: "State", st: dict, scope: tuple,
                          observed_at: float) -> tuple[bool | None, frozenset[Cell]]:
    pos = st.get("pos")
    cells = list(fire_contact_cells(pos))
    if not cells or st.get("ready") is False or st.get("alive") is False:
        return None, frozenset()
    blocks = terrain_blocks(ex.client, cells, reason="接触火焰及脱离后的火格复核",
                            dimension=str(st.get("dimension") or "overworld"), force=True, opaque=False)
    names = {cell: bare(blocks.get(cell, {}).get("name")) for cell in cells}
    contact = state.note_fire_contact(scope, pos, names, observed_at)
    return contact, frozenset(cell for cell, name in names.items() if name in CONTACT_FIRE_BLOCKS)


def _leave_contact_fire(ex: "Executor", state: "State", st: dict, scope: tuple,
                        observed_at: float) -> Generator[dict, None, bool]:
    contact, burning = _observe_contact_fire(ex, state, st, scope, observed_at)
    if contact is not True:
        return contact is False and not state.has_contact_fire()
    if not (yield from nav_control.control_leave_fire(ex, state, st, scope, burning)):
        return False  # Unknown/unsafe exits must not fall through to a blind jump or A*.
    observed_at = time.monotonic()
    after = _refresh_status(ex, state)
    contact, _ = _observe_contact_fire(ex, state, after, scope, observed_at)
    if contact is False and not after.get("in_lava") and not state.has_contact_fire():
        card_hit("C-227", "短控后无缓存复核已离开火焰接触范围")
        return True
    return False


_FIRE_WAIT_S = 18.0
_LAVA_MISS_WINDOW_S = 10.0
_lava_misses: WeakKeyDictionary[State, tuple[tuple, deque[tuple[float, Cell | None]]]] = WeakKeyDictionary()


def _lava_jump_heading(ex, st, shore: Cell, dim: str) -> float | None:
    pos = st["pos"]
    y = block_cell(pos)[1]
    dx, dz, dist = nav_control._unit(pos, (shore[0] + .5, shore[1], shore[2] + .5))
    if not dist or shore[1] > y + 1:
        return None
    cols = nav_control._sweep(pos, dx, dz, 1.15)
    # 同层/下阶岸格只需脚格与头格净空：2 格高矿道（y+2 就是顶板）同样能走/跳离岩浆。
    # 只有 shore[1] == y+1 需要跳上阶时才把 y+2 纳入硬校验，避免为了顶板少一层就站桩烧死。
    climb = shore[1] == y + 1
    names = terrain_blocks(ex.client, ((a, h, b) for a, b in cols for h in range(y - 1, y + 3)),
                            dimension=dim, force=True, reason="跳离岩浆前确认短控方向脚格、头格与顶板净空")
    relaxed = False
    for a, b in cols:
        floor, feet, head, above = (names.get((a, h, b), {}) for h in range(y - 1, y + 3))
        riser = (a, b) == shore[::2] and climb and is_safe_solid_floor(feet)
        if not (riser or bare(feet.get("name")) in LAVA_BLOCKS
                or (_dry_shore_space(feet)
                    and (is_safe_solid_floor(floor) or bare(floor.get("name")) in LAVA_BLOCKS))):
            return None
        if not (_dry_shore_space(head) or bare(head.get("name")) in LAVA_BLOCKS):
            return None
        if not (_dry_shore_space(above) or bare(above.get("name")) in LAVA_BLOCKS):
            if climb:
                return None
            relaxed = True  # 旧实现会因 y+2 顶板放弃；同层/下阶无需跳起，放行。
    if relaxed:
        card_hit("C-1505", "2 格高矿道同层岸格：只校验脚格与头格后放行跳离岩浆")
    return math.atan2(-dx, -dz)


def _jump_from_lava(ex, state, st, scope):
    entry = _lava_misses.get(state)
    if entry is None or entry[0] != scope:
        entry = _lava_misses[state] = scope, deque(maxlen=3)
    misses = entry[1]
    now = time.monotonic()
    while misses and now - misses[0][0] >= _LAVA_MISS_WINDOW_S:
        misses.popleft()
    alternate = len(misses) == 3
    tried = {cell for _, cell in misses if cell is not None} if alternate else set()
    if alternate:
        misses.clear()
        ex.log("[safety] C-1230: 10 秒内三次仍浸在岩浆，跳过已失败岸格并扩大脱险搜索")
        card_hit("C-1230", "同因三次脱岩浆失败，改查更远及较高的未试岸格")

    dim = scope[0][0]
    cache = voxel_cache_for(state)
    shore = None
    for _ in range(3):
        pos = _valid_vec3(st.get("pos"))
        if pos is None or st.get("alive") is False or st.get("ready") is False:
            return st
        yaw = None
        for _ in range(4):
            shore = _find_dry_shore(ex, st, cache, dim, tried, max_radius=6 if alternate else 3,
                                    include_high=alternate)
            if shore is None or (yaw := _lava_jump_heading(ex, st, shore, dim)) is not None:
                break
            tried.add(shore)
        if yaw is not None:
            card_hit("C-1230", "仍浸在岩浆，优先朝核验的干岸短跳，不在岩浆里倒水")
            yield from nav_control._pulse(ex, "lava_exit", forward=True, jump=True, yaw=yaw,
                                          ms=250, stop_on=("death",))
        else:
            # With no proved horizontal lane, raise the bot without steering into an unknown pocket.
            yield from nav_control.control_surface_jump(ex, state)
        st = _refresh_status(ex, state)
        if (not st.get("in_lava") and st.get("on_ground") is False and not st.get("in_water")
                and (state.world_scope(), state.connection_epoch) == scope):
            # The first dry status can still be the top of the jump, not an actual landing.
            st, _ = nav_control._after_jump(ex, state, pos)
        if (state.world_scope(), state.connection_epoch) != scope or not st.get("in_lava"):
            _lava_misses.pop(state, None)
            return st
        after = _valid_vec3(st.get("pos"))
        if yaw is None or after is None or math.hypot(after[0] - pos[0], after[2] - pos[2]) < .15:
            break
    misses.append((time.monotonic(), shore))
    return st


def _douse_lane_clear(ex: Executor, pos: tuple[float, float, float], cell: Cell, dim: str,
                      dx: float, dz: float, dist: float) -> bool:
    """Prove a direct walk (at most one step down into water), including pulse runout."""
    y, sy = math.floor(pos[1]), cell[1]
    if y - sy not in (0, 1) or pos[1] - y > .05:
        return False
    cols = nav_control._sweep(pos, dx, dz, max(dist, 1.75))
    origin = {b for x, z in nav_control._sweep(pos) for b in lava_buffer_cells((x, y, z))}
    goal = set(lava_buffer_cells(cell))
    buffer = goal | {b for x, z in cols for b in lava_buffer_cells((x, y, z))}
    blocks = terrain_blocks(
        ex.client, buffer, dimension=dim, force=True, reason="核验台账灭火水源、落脚与扫掠岩浆缓冲带",
        need_props=lambda name: name == "water" or (name != OCCLUDED and nav_control._full(name)),
    )
    for b in buffer:
        name = bare(blocks.get(b, {}).get("name"))
        if name in UNVERIFIED_LAVA_BUFFER:
            # Existing lava near the origin is tolerable only when strictly leaving its buffer.
            if (name not in LAVA_BLOCKS or b not in origin or b in goal
                    or (pos[0] - b[0] - .5) * dx + (pos[2] - b[2] - .5) * dz < 0):
                return False

    for x, z in cols:
        target = (x, z) == cell[::2]
        fy = sy if target else y
        floor, feet, head = (blocks[(x, h, z)] for h in (fy - 1, fy, fy + 1))
        floor_name = bare(floor.get("name"))
        if (floor_name == OCCLUDED or not nav_control._full(floor_name) or not is_safe_solid_floor(floor)
                or _is_water_cell(floor) or bare(head.get("name")) not in _COVERED_AIR):
            return False
        name = bare(feet.get("name"))
        shallow = name == "water" and is_water_bucket_source(name, feet.get("properties"))
        if not (shallow if target else shallow or name in _COVERED_AIR):
            return False
        if fy < y and bare(blocks[(x, y + 1, z)].get("name")) not in _COVERED_AIR:
            return False
    return True


def _douse_from_ledger(ex: Executor, state: State, st: dict, dim: str,
                       can_approach: Callable[[dict], bool]) -> Generator[dict, None, dict]:
    if dim != "overworld" or not nav_control.available(ex) or not can_approach(st):
        return st
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return st
    water = nearest_water_source(memo_for(state), pos, dim, pos[1], max_dist=6)
    if water is None:
        return st
    target = foot_center(water.pos)
    dx, dz, dist = nav_control._unit(pos, target)
    for _ in range(6):
        if not dist or block_cell(pos) == water.pos:
            break
        clear = _douse_lane_clear(ex, pos, water.pos, dim, dx, dz, dist)
        hp = st["health"]
        st = _refresh_status(ex, state)
        if (not clear or not can_approach(st) or st["health"] < hp
                or _valid_vec3(st.get("pos")) != pos):
            break
        card_hit("C-1193", "沿已复核的安全短路进入台账浅水灭火")
        ok = yield from nav_control._pulse(ex, "ledger_douse", forward=True, sprint=False,
                                           yaw=math.atan2(-dx, -dz), ms=300, stop_on=("death",))
        st = _refresh_status(ex, state)
        after = _valid_vec3(st.get("pos"))
        if not ok or after is None or not can_approach(st) or st["health"] < hp:
            break
        next_dx, next_dz, remaining = nav_control._unit(after, target)
        if remaining >= dist - .05:
            break
        pos, dx, dz, dist = after, next_dx, next_dz, remaining
    return st


#: 站着不动还在掉血的伤害源：火、灵魂火、营火 + 岩浆 + 岩浆块（C-1558）。
_BURN_HAZARD_BLOCKS = CONTACT_FIRE_BLOCKS | LAVA_BLOCKS | {"magma_block"}
_BURN_LOW_HP = 6.0            # 卡面阈值：残血且着火时不再原地等火灭
_BURN_FAST_WINDOW_S = 2.0     # 掉血速率的采样窗口
_BURN_FAST_DROP = 3.0         # 窗口内累计掉血 >= 3 点 = 快于单纯着火（每秒 1 点）
_BURN_EXIT_PULSES = 2         # 一次撤离最多 2 段短控（约 2~3 格）


def _burn_sample(samples: list[tuple[float, float]], st: dict, now: float) -> None:
    hp = st.get("health")
    if type(hp) in (int, float) and not isinstance(hp, bool) and math.isfinite(hp):
        samples.append((now, float(hp)))
    cutoff = now - _BURN_FAST_WINDOW_S
    while len(samples) > 1 and samples[0][0] < cutoff:
        samples.pop(0)


def _burn_hurting_fast(samples: list[tuple[float, float]]) -> bool:
    """单纯身上着火每秒只掉 1 点；掉得更快说明脚下/身边还有没识别出的伤害源。"""
    if len(samples) < 2:
        return False
    (t0, h0), (t1, h1) = samples[0], samples[-1]
    dt, drop = t1 - t0, h0 - h1
    if drop <= 0 or dt < .25:
        return False
    # 1.2 秒内掉 2 点已经是每秒 >1.5 点；更长的窗口按累计 3 点判（仍是 >1.5 点/秒）。
    return drop >= 2 if dt < 1.2 else drop >= _BURN_FAST_DROP


def _burn_low_hp(st: dict) -> bool:
    hp = st.get("health")
    return (type(hp) in (int, float) and not isinstance(hp, bool) and math.isfinite(hp)
            and float(hp) <= _BURN_LOW_HP)


def _burn_exit_heading(ex: "Executor", pos: tuple[float, float, float], dim: str,
                       ) -> tuple[int, int, int] | None:
    """读脚下/脚/头三层，挑一个 3x3 内无伤害源、脚下实心、头顶两格空的方向。

    返回 (dx, dz, 可验证的连续格数 1~2)；都不安全时返回 None。
    """
    x, y, z = block_cell(pos)
    span = range(-3, 4)
    cells = [(x + a, h, z + b) for a in span for b in span for h in (y - 1, y, y + 1)]
    blocks = terrain_blocks(ex.client, cells, dimension=dim, force=True, opaque=False,
                            reason="着火掉血后扫描脚下、脚、头三层 3x3 选离开伤害源的方向")
    names = {cell: bare(block.get("name")) for cell, block in blocks.items()}
    if len(names) != len(cells) or any(not name or name == OCCLUDED for name in names.values()):
        return None  # 有未观测格就不猜方向，交给垫高兜底。
    hazards = [cell for cell, name in names.items() if name in _BURN_HAZARD_BLOCKS]
    hx = sum(c[0] for c in hazards) / len(hazards) if hazards else float(x)
    hz = sum(c[2] for c in hazards) / len(hazards) if hazards else float(z)

    def clear(dx: int, dz: int) -> bool:
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for h in (y - 1, y, y + 1):
                    if names[(x + dx + a, h, z + dz + b)] in _BURN_HAZARD_BLOCKS:
                        return False
        if (names[(x + dx, y, z + dz)] not in _COVERED_CLEAR
                or names[(x + dx, y + 1, z + dz)] not in _COVERED_CLEAR):
            return False
        floor = blocks[(x + dx, y - 1, z + dz)]
        return is_safe_solid_floor(floor) and not _is_water_cell(floor)

    scored = []
    for dx, dz in _CARDINALS:
        if not clear(dx, dz):
            continue
        steps = 2 if clear(dx * 2, dz * 2) else 1
        away = math.hypot(x + dx + .5 - hx, z + dz + .5 - hz)
        scored.append((steps, away, (dx, dz)))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], -item[1]))
    steps, _, (dx, dz) = scored[0]
    return dx, dz, steps


def _burn_hazard_near(ex: "Executor", st: dict, dim: str) -> bool:
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return False
    cells = tuple(lava_buffer_cells(block_cell(pos)))
    blocks = terrain_blocks(ex.client, cells, dimension=dim, force=True, opaque=False,
                            reason="着火撤离短控后复查身边伤害源")
    return any(bare(block.get("name")) in _BURN_HAZARD_BLOCKS for block in blocks.values())


def _burn_pillar_up(ex: "Executor", state: "State", pos: tuple[float, float, float], dim: str,
                    ) -> Generator[dict, None, bool]:
    """脚下就是伤害源且四周无干地：起跳把脚格垫成实心，站到上面离开火/岩浆块。

    `encounter.pillar_up` 在 on_fire 时直接拒绝（那是战斗用垫高），所以这里单独走一条最窄的垫高。
    """
    x, y, z = block_cell(pos)
    st = state.snapshot()
    if (st.get("alive") is False or st.get("ready") is False or st.get("on_ground") is not True
            or st.get("in_lava") or st.get("in_water")):
        return False
    cells = ((x, y + 1, z), (x, y + 2, z))
    blocks = terrain_blocks(ex.client, cells, dimension=dim, force=True, opaque=False,
                            reason="着火垫高前确认头顶两格可站立")
    if any(bare(blocks.get(cell, {}).get("name")) not in _COVERED_CLEAR for cell in cells):
        return False
    state.refresh_inventory(ex.client)
    try:
        block = pick_placeable(state, "cobblestone" if state.count("cobblestone") else None)
    except Replan as err:
        yield rec("place", None, tactic="burn_pillar", error_code=failure(err)[0])
        return False
    try:
        ex.posture(jump=True)
    except (ApiError, Replan) as err:
        yield rec("place", None, item=block, tactic="burn_pillar", error_code=failure(err)[0])
        return False
    for retry in range(2):
        try:
            res = ex.place(block, pos=[x, y, z])
        except (ApiError, Replan) as err:
            code, _ = failure(err)
            yield rec("place", None, item=block, pos=[x, y, z], tactic="burn_pillar", error_code=code)
            if code == "blocked_by_self" and retry == 0:
                time.sleep(.15)  # 起跳后脚格才会空出来
                continue
            return False
        yield rec("place", res, item=block, pos=[x, y, z], tactic="burn_pillar")
        card_hit("C-1558", "跳起把脚格垫实，离开脚下的火源")
        return True
    return False


def _flee_burn_source(ex: "Executor", state: "State", st: dict, scope: tuple,
                      ) -> Generator[dict, None, dict]:
    """离开仍在造成伤害的火源；四周都被伤害源包住时原地垫高一层跳上去。"""
    pos = _valid_vec3(st.get("pos"))
    dim = scope[0][0] if scope else str(st.get("dimension") or "overworld")
    heading = _burn_exit_heading(ex, pos, dim) if pos is not None else None
    if heading is None:
        card_hit("C-1558", "四周没有安全落地：垫高一层离开脚下伤害源")
        if pos is not None:
            yield from _burn_pillar_up(ex, state, pos, dim)
        return _refresh_status(ex, state)
    dx, dz, steps = heading
    yaw = math.atan2(-dx, -dz)
    card_hit("C-1558", "着火掉血过快，离开伤害源而不是原地等")
    for _ in range(min(steps, _BURN_EXIT_PULSES)):
        if not (yield from nav_control._pulse(ex, "burn_flee", forward=True, yaw=yaw, ms=450,
                                              stop_on=("death",))):
            break
        st = _refresh_status(ex, state)
        if st.get("alive") is False or not st.get("on_ground") or not _dry_grounded(st):
            break
        after = _valid_vec3(st.get("pos"))
        if after is None or math.hypot(after[0] - pos[0], after[2] - pos[2]) < .6:
            break
        pos = after
        if not _burn_hazard_near(ex, st, dim):
            break
    return st


def _douse_or_escape_lava(ex: "Executor", state: "State") -> Generator[dict, None, bool]:
    observed_at = time.monotonic()
    scope = state.world_scope(), state.connection_epoch
    st = _refresh_status(ex, state)
    if (state.world_scope(), state.connection_epoch) != scope:
        return False
    if not st.get("in_lava") and state.has_contact_fire(st):
        return (yield from _leave_contact_fire(ex, state, st, scope[0], observed_at))
    if st.get("in_lava"):
        st = yield from _jump_from_lava(ex, state, st, scope)
    else:
        _lava_misses.pop(state, None)

    def active(status):
        return ((state.world_scope(), state.connection_epoch) == scope
                and status.get("alive") is not False and status.get("ready") is not False
                and not status.get("in_lava") and not state.has_contact_fire(status)
                and state.get_in_wall() is None)

    if not active(st):
        return False
    if not st.get("on_fire"):
        return True
    state.refresh_inventory(ex.client)
    has_water_bucket = state.count("water_bucket") > 0
    if scope[0][0] == "overworld" and has_water_bucket and (
            _dry_grounded(st) and (pos := _valid_vec3(st.get("pos"))) is not None):
        floor = math.floor(pos[0]), math.floor(pos[1] - .01), math.floor(pos[2])
        support = terrain_block(ex.client, floor, dimension=scope[0][0],
                                force=True, opaque=False, reason="倒水灭火承载格")
        if is_safe_solid_floor(support) and can_reach_block(ex, st, floor):
            card_hit("C-1230", "离开岩浆后朝脚下承载块倒水灭火")
            yield from _exec_step(
                "interact", lambda: ex.interact(pos=list(floor), item="water_bucket", stop_on=("death",), retries=0),
                item="water_bucket", pos=list(floor),
            )
            st = _refresh_status(ex, state)

    def no_competing_urgent():
        intent = state.safety_intent
        return not (isinstance(intent, dict) and intent.get("severity") == "urgent"
                    and intent.get("kind") not in ("douse", "escape_lava", "lava"))

    def can_approach_water(status):
        hp = status.get("health")
        return (active(status) and status.get("ready") is True and status.get("on_fire")
                and _dry_grounded(status) and not status.get("dimension_changing") and no_competing_urgent()
                and type(hp) in (int, float) and math.isfinite(hp) and hp > state.config.hp_crit)

    if not has_water_bucket and _dry_grounded(st):
        st = yield from _douse_from_ledger(ex, state, st, scope[0][0], can_approach_water)
        if st.get("submerged"):
            return False  # Yield to water escape if the observed landing became unsafe.

    if active(st) and st.get("on_fire"):
        st = yield from retreat_from_lava(ex, state, st, reason="burn_retreat", stop_on=("death",))

    if active(st) and st.get("on_fire") and no_competing_urgent():
        samples: list[tuple[float, float]] = []
        if _burn_low_hp(st):
            # 残血还在着火：18 秒原地等火灭足够把人烧死，先离开伤害源（C-1558）。
            card_hit("C-1558", "残血仍着火：先离开伤害源而不是原地等火灭")
            st = yield from _flee_burn_source(ex, state, st, scope)
            _burn_sample(samples, st, time.monotonic())
        if active(st) and st.get("on_fire") and no_competing_urgent():
            card_hit("C-1230", "余火未灭但已不在岩浆，同次应急派发原地复查直至火灭")
            yield rec("wait_for_fire")
            until = time.monotonic() + _FIRE_WAIT_S
            _burn_sample(samples, st, time.monotonic())
            while (active(st) and st.get("on_fire") and no_competing_urgent()
                   and (left := until - time.monotonic()) > 0):
                if _burn_hurting_fast(samples):
                    st = yield from _flee_burn_source(ex, state, st, scope)
                    samples.clear()
                    _burn_sample(samples, st, time.monotonic())
                    continue
                time.sleep(min(.35, left))
                st = _refresh_status(ex, state)
                _burn_sample(samples, st, time.monotonic())
                if active(st) and st.get("on_fire"):
                    yield rec("wait_for_fire")
    return active(st) and not st.get("on_fire")


def _has_shield(state: "State", st: dict) -> bool:
    if bare((st.get("offhand") or {}).get("name")) == "shield":
        return True
    return hasattr(state, "count") and state.count("shield") >= 1


def _set_shield(ex: "Executor", state: "State", active: bool) -> bool:
    if not active and state.st.get("alive") is False:
        return False
    try:
        res = ex.posture(shield=active)
        return bool(res.get("blocking", active)) if isinstance(res, dict) else active
    except (ApiError, Replan, AttributeError):
        return False


def _collect_nearby_hostiles(
    ex: "Executor", px: float, py: float, pz: float, hostile: dict, *, radius: int = 18,
) -> list[dict[str, Any]]:
    """收集 18 格内全部敌对生物（融合 get_entities 与 /status.nearest_hostile），避免逃离近怪时撞向远程骷髅或苦力怕。"""
    collected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    get_ent = getattr(ex.client, "get_entities", None)
    if callable(get_ent):
        try:
            res = get_ent(radius=radius, types=["hostile"])
            ents = res.get("entities") if isinstance(res, dict) else None
        except (ApiError, AttributeError, TypeError):
            ents = None
        if isinstance(ents, list):
            for ent in ents:
                if not isinstance(ent, dict):
                    continue
                ep = _valid_vec3(ent.get("pos"))
                if ep is None:
                    continue
                eid = ent.get("id")
                if isinstance(eid, int) and not isinstance(eid, bool):
                    seen_ids.add(eid)
                collected.append(ent)
    if isinstance(hostile, dict):
        hp = _valid_vec3(hostile.get("pos"))
        eid = hostile.get("id")
        if hp is not None and not (isinstance(eid, int) and not isinstance(eid, bool) and eid in seen_ids):
            collected.append(hostile)
    return collected


def _score_escape_dir(
    px: float,
    pz: float,
    cx: float,
    cz: float,
    threats: list[tuple[float, float, str, float, Optional[int]]],
    attacker_id: Optional[int],
    *,
    in_water: bool = False,
) -> float:
    """对候选逃跑单位方向 (cx, cz) 评分：最大化对所有威胁的 4m/8m 净空，重罚朝向苦力怕/骷髅/水中溺尸/刚偷袭者前进。"""
    score = 0.0
    min_clear = float("inf")
    for hx, hz, name, d0, eid in threats:
        is_creeper = name == "creeper"
        is_attacker = attacker_id is not None and eid == attacker_id
        is_ranged = name in _RANGED_HOSTILES or (name == "drowned" and (in_water or is_attacker))
        weight = 2.5 if is_creeper else (1.8 if is_ranged else 1.0)
        if is_attacker:
            weight *= 1.6
        d4 = math.hypot((px + cx * 4.0) - hx, (pz + cz * 4.0) - hz)
        d8 = math.hypot((px + cx * 8.0) - hx, (pz + cz * 8.0) - hz)
        min_d = min(d4, d8)
        min_clear = min(min_clear, min_d / max(1.0, weight * 0.6))
        # 鼓励远离，惩罚接近
        score += (d8 - d0) * weight
        if is_creeper and min_d < 7.5:
            score -= (7.5 - min_d) * 8.0
        elif is_ranged and min_d < 8.5:
            score -= (8.5 - min_d) * 4.0
        elif min_d < 4.5:
            score -= (4.5 - min_d) * 5.0
        if is_attacker and d8 < d0 - 1.0:
            score -= (d0 - d8) * 4.0
    return score + min_clear * 2.0


def _water_probe_cells(
    px: float,
    py: float,
    pz: float,
    dirs: Sequence[tuple[float, float]],
    probes: tuple[int, ...] = (2, 4, 6),
) -> list[Cell]:
    _, fy, _ = block_cell([px, py, pz])
    cols: set[tuple[int, int]] = set()
    cells: list[Cell] = []
    for cx, cz in dirs:
        norm = math.hypot(cx, cz)
        if norm <= 1e-6:
            continue
        ux, uz = cx / norm, cz / norm
        for dist in probes:
            bx, bz = math.floor(px + ux * dist), math.floor(pz + uz * dist)
            if (bx, bz) in cols:
                continue
            cols.add((bx, bz))
            cells.append((bx, fy, bz))
            cells.append((bx, fy - 1, bz))
            cells.append((bx, fy - 2, bz))
    return cells


def _path_enters_water(
    ex: "Executor",
    px: float,
    py: float,
    pz: float,
    cx: float,
    cz: float,
    cache: Any,
    dim: str,
    *,
    probes: tuple[int, ...] = (2, 4, 6),
    read: Callable[[Cell], Optional[dict]] | None = None,
) -> bool:
    """检测干地逃离方向前 probes 格是否会直接踏入河道/深水（防止干地遇怪反跳进溺尸河里）。"""
    norm = math.hypot(cx, cz)
    if norm <= 1e-6:
        return False
    ux, uz = cx / norm, cz / norm
    _, fy, _ = block_cell([px, py, pz])
    if read is None:
        read = _terrain_reader(ex.client, cache, dim, _water_probe_cells(px, py, pz, [(cx, cz)], probes),
                               reason="逃离方向前方水体", need_props=_wet_or_snow_props, opaque=False)
    checked: set[tuple[int, int]] = set()
    for dist in probes:
        bx, bz = math.floor(px + ux * dist), math.floor(pz + uz * dist)
        if (bx, bz) in checked:
            continue
        checked.add((bx, bz))
        blk_body = read((bx, fy, bz))
        if _is_water_cell(blk_body):
            return True
        blk_floor = read((bx, fy - 1, bz))
        if _is_water_cell(blk_floor) and (blk_body is None or is_clear_space(blk_body)):
            return True
        if blk_floor is not None and is_clear_space(blk_floor) and (blk_body is None or is_clear_space(blk_body)):
            blk_drop = read((bx, fy - 2, bz))
            if _is_water_cell(blk_drop):
                return True
    return False


def _adjacent_dry_retreat(
    ex: "Executor", pos: tuple[float, float, float], ux: float, uz: float, cache: Any, dim: str,
) -> Optional[Cell]:
    """Look for a dry sidestep or retreat without crossing a water gap."""
    fx, fy, fz = block_cell(pos)
    headings = sorted(_CARDINALS, key=lambda d: -(d[0] * ux + d[1] * uz))
    cells = [(fx + dx, fy, fz + dz) for dx, dz in headings if dx * ux + dz * uz >= -1e-6]
    return next(_standable_shores(ex, cache, dim, cells), None)


def _retreat_water_surface(read: Callable[[Cell], Optional[dict]], x: int, y: int, z: int) -> int | None:
    """Require actual surface water within two blocks of deck height, not a waterlogged block."""
    for wy in (y - 1, y - 2):
        name = _covered_block_name(read((x, wy, z)))
        if name in ("water", "flowing_water"):
            return wy
        if name not in _COVERED_AIR:
            break
    return None


def _platform_swim_lane(
    ex: "Executor", pos: tuple[float, float, float], deck: Cell, away: tuple[float, float],
    threat: Sequence[float], cache: Any, dim: str,
) -> tuple[float, list[float]] | None:
    px, py, pz = pos
    fx, fy, fz = deck
    ux, uz = away
    yaw = math.atan2(-ux, -uz)
    lanes = []
    for turn in (0, math.pi / 6, -math.pi / 6, math.pi / 3, -math.pi / 3):
        heading = yaw + turn
        dx, dz = -math.sin(heading), -math.cos(heading)
        if dx * (px - threat[0]) + dz * (pz - threat[2]) > 0:
            lanes.append((heading, dx, dz, nav_control._sweep(pos, dx, dz, 5.0)))
    cols = {col for _, _, _, sweep in lanes for col in sweep}
    top = math.floor(max(py, fy)) + 2
    read = _terrain_reader(
        ex.client, cache, dim, ((x, y, z) for x, z in cols for y in range(fy - 4, top + 1)),
        reason="孤立水面垫块逃生走廊", need_props=False, opaque=False, prefetch_legacy=True,
    )

    @memoize
    def water_column(x: int, z: int) -> tuple[int, int] | None:
        wy = _retreat_water_surface(read, x, fy, z)
        if wy is None or any(_covered_block_name(read((x, y, z))) not in _COVERED_AIR
                             for y in range(wy + 1, top + 1)):
            return None
        depth = 1
        for y in (wy - 1, wy - 2):
            name = _covered_block_name(read((x, y, z)))
            if name in ("lava", "flowing_lava", "magma_block", "bubble_column"):
                return None
            if name not in ("water", "flowing_water"):
                break
            depth += 1
        return wy, depth

    # The only permitted dry column is the takeoff block under the current footprint.
    takeoff = {(fx, fz)} & nav_control._sweep(pos)
    if takeoff and any(_covered_block_name(read((fx, y, fz))) not in _COVERED_AIR
                       for y in range(max(fy, math.floor(py)), top + 1)):
        return None
    best, best_depth = None, 0
    for heading, dx, dz, sweep in lanes:
        tx, tz = px + 4.0 * dx, pz + 4.0 * dz
        water = water_column(math.floor(tx), math.floor(tz))
        if water is None:
            continue
        depth = min(((water_column(x, z) or (0, 0))[1] for x, z in sweep - takeoff), default=0)
        if depth > best_depth:
            best, best_depth = (heading, [tx, water[0] + 0.5, tz]), depth
    return best


def _flee_water_platform(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str,
    away: tuple[float, float], threat: Sequence[float] | None,
) -> Generator[dict, None, bool | None]:
    """None leaves the caller's original guard/pushback available; never swim blind."""
    hostile = safety_proximity_hostile(state, st, filter_neutral=False)
    distance = hostile.get("dist")
    origin = _valid_vec3(st.get("pos"))
    if (origin is None or threat is None or not hostile or not is_dry_landing(st)
            or (_has_shield(state, st) and not (type(distance) in (int, float) and distance <= 5.0))):
        return None
    fx, fy, fz = deck = block_cell(origin)
    footing = (fx, fy - 1, fz)
    rim = [(fx + dx, fz + dz) for dx, dz in _CARDINALS]
    read = _terrain_reader(
        ex.client, cache, dim, chain((footing,), ((x, fy - d, z) for x, z in rim for d in (1, 2))),
        reason="确认单格干支撑四面环水", need_props=_wet_or_snow_props, opaque=False, prefetch_legacy=True,
    )
    floor = read(footing)
    if not is_safe_solid_floor(floor) or _is_water_cell(floor) or any(
        _retreat_water_surface(read, x, fy, z) is None for x, z in rim
    ):
        return None

    attempted = False
    scope = state.world_scope()
    if total_placeable(state):
        from .encounter import pillar_up
        from .field import scan_entities
        from .reach import settle_dry_landing

        mob = hostile
        if not _valid_vec3(mob.get("pos")):
            mob = next((row for row in _collect_nearby_hostiles(ex, *origin, hostile)
                        if row.get("id") == hostile.get("id")), hostile)
        raised_st = {**st, "pos": (origin[0], origin[1] + 1, origin[2])}
        # A single block only buys safety if it can reach the existing dry melee-height cutoff.
        if lower_melee_out_of_reach(state, raised_st, mob) and all(
            _covered_block_name(read((fx, fy + h, fz))) in _COVERED_AIR for h in range(4)
        ):
            attempted = True
            card_hit("C-830", "单格水台可用一块垫高脱离近战，先尝试干地退路")
            try:
                raised = yield from pillar_up(ex, state, height=1)
            except Replan as err:
                code, _ = failure(err)
                if _is_preemption(err) or code not in ("out_of_reach", "missing_item", "protected_region"):
                    raise
                yield rec("place", error_code=code, phase="water_platform_pillar")
                raised = False
            st = settle_dry_landing(ex, state) if raised else _refresh_status(ex, state)
            if raised and is_dry_landing(st) and not (st.get("nearest_hostile") or {}).get("pos") and callable(
                getattr(ex.client, "get_entities", None)
            ):
                scan_entities(ex, state, "hostile", radius=14)
                st = state.snapshot()
            if (raised and state.world_scope() == scope and is_dry_landing(st)
                    and has_landing_support(ex.client, st, cache=cache)
                    and not safety_proximity_hostile(state, st, filter_neutral=False)):
                return True

    control = nav_control.available(ex)
    for _ in range(3):
        pos = _valid_vec3(st.get("pos"))
        if (pos is None or state.world_scope() != scope or not _water_escape_active(st, dim)
                or st.get("in_vehicle")):
            return False
        wet = bool(st.get("in_water") or st.get("submerged"))
        if not wet and not is_dry_landing(st):
            return False
        lane = _platform_swim_lane(ex, pos, deck, away, threat, cache, dim)
        if lane is None:
            return False if attempted else None
        yaw, target = lane
        attempted = True
        if control:
            card_hit("C-830", "孤立水台无干退路，沿已核验的开阔水面短控撤离")
            _, code = yield from _control_step(ex, forward=True, sprint=True, jump=wet, yaw=yaw, ms=700)
            control = code != "unsupported_api"
            if not control:
                st = _refresh_status(ex, state)
                continue  # Revalidate before using the bounded A* fallback.
        else:
            card_hit("C-830", "短控不可用，改用有界寻路撤入已核验水面")
            yield from _move_to_bounded(ex, target, rng=0, timeout=2.2)
        st = _refresh_status(ex, state)
        after = _valid_vec3(st.get("pos"))
        if after is None or state.world_scope() != scope or not _water_escape_active(st, dim):
            return False
        current = safety_proximity_hostile(state, st, filter_neutral=False)
        dist = current.get("dist")
        moved = math.hypot(after[0] - origin[0], after[2] - origin[2])
        if ((st.get("in_water") or is_dry_landing(st)) and not st.get("submerged")
                and moved >= FLEE_MIN_HORIZONTAL_PROGRESS
                and (not current or (type(dist) in (int, float)
                     and dist >= effective_hostile_flee_dist(state, bare(current.get("name")))))
                and not flee_stalled_from_range(origin, distance, st, start_clearance=6.0)):
            return True  # Escape only; the normal surface intent owns subsequent shore recovery.
        if (not current or not (st.get("in_water") or st.get("submerged"))
                or math.hypot(after[0] - pos[0], after[2] - pos[2]) < FLEE_MIN_HORIZONTAL_PROGRESS):
            return False
        ux, uz, threat = _resolve_flee_vector(
            ex, *after, current, cache, dim, state=state, avoid_water=False, in_water=True,
        )
        if threat is None:
            return False
        away = ux, uz
    return False


_SHORE_FLEE_BACKOFF_S = 5.0
_SHORE_FLEE_MIN_DIST = 6.0


def _shore_drowned_id(st: Mapping[str, Any]) -> int | None:
    mob = st.get("nearest_hostile")
    if (isinstance(mob, Mapping) and bare(mob.get("name")) == "drowned"
            and type(entity_id := mob.get("id")) is int
            and type(dist := mob.get("dist")) in (int, float)
            and _SHORE_FLEE_MIN_DIST <= dist < math.inf):
        return entity_id
    return None


@dataclass(frozen=True, slots=True)
class _ShoreFleeBackoff:
    scope: tuple[tuple[str, int, int], int]
    cell: Cell
    hostile_id: int
    hp: float
    until: float

    def matches(self, state: "State", st: dict) -> bool:
        return (time.monotonic() < self.until and (state.world_scope(), state.connection_epoch) == self.scope
                and state.hp >= self.hp and _shore_drowned_id(st) == self.hostile_id
                and (pos := _valid_vec3(st.get("pos"))) is not None and block_cell(pos) == self.cell
                and not _unsafe_to_hold_position(state, st) and state.get_recent_hurt(max_age_s=6.0) is None)


_shore_flee_backoffs: WeakKeyDictionary[State, _ShoreFleeBackoff] = WeakKeyDictionary()


def shore_flee_deferred(state: "State") -> bool:
    hold = _shore_flee_backoffs.get(state)
    if hold is None:
        return False
    if hold.matches(state, state.snapshot()):
        return True
    _shore_flee_backoffs.pop(state, None)
    return False


def _defer_shore_flee(ex: "Executor", state: "State", st: dict, cache: Any, dim: str) -> bool:
    """Short retry delay, not proof of safety: §3.5 does not expose tridents."""
    entity_id = _shore_drowned_id(st)
    pos = _valid_vec3(st.get("pos"))
    if (entity_id is None or pos is None or _unsafe_to_hold_position(state, st)
            or state.get_recent_hurt(max_age_s=6.0) is not None):
        return False
    from .combat_eval import observe_nearby_hostiles

    scope = state.world_scope(), state.connection_epoch
    hp = state.hp
    try:
        threats = observe_nearby_hostiles(ex, state, radius=14, require_entities=True)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return False
    if (len(threats) != 1 or threats[0].get("id") != entity_id or bare(threats[0].get("name")) != "drowned"
            or (mob_pos := _valid_vec3(threats[0].get("pos"))) is None
            or pos[1] - mob_pos[1] < 2.0 or math.dist(pos, mob_pos) < _SHORE_FLEE_MIN_DIST
            or not has_landing_support(ex.client, st, cache=cache)):
        return False
    x, y, z = block_cell(mob_pos)
    cells = ((x, y, z), (x, y + 1, z))
    blocks = terrain_blocks(ex.client, cells, cache=cache, dimension=dim, force=True, opaque=False,
                            reason="核验岸外溺尸浸在两格水中", need_props=False)
    if any(not nav_control.is_water_block(bare(blocks.get(cell, {}).get("name"))) for cell in cells):
        return False
    hold = _ShoreFleeBackoff(scope, block_cell(pos), entity_id, hp, time.monotonic() + _SHORE_FLEE_BACKOFF_S)
    if not hold.matches(state, state.snapshot()):
        return False
    _shore_flee_backoffs[state] = hold
    return True


def _guard_without_retreat(
    ex: "Executor", state: "State", shield_yaw: float,
) -> Generator[dict, None, None]:
    shield_up = False
    try:
        shield_up = _set_shield(ex, state, True)
        if shield_up:
            yield from _control_step(ex, sneak=True, yaw=shield_yaw, ms=450)
    finally:
        if shield_up:
            _set_shield(ex, state, False)


def _find_safe_dry_shore_away(
    ex: "Executor",
    st: dict,
    cache: Any,
    dim: str,
    threats: list[tuple[float, float, str, float, Optional[int]]],
    *,
    tried_shores: set[Cell] = frozenset(),
    max_radius: int = 4,
    max_cols: int = 48,
) -> Optional[Cell]:
    """Find the best dry shore in the first viable ring after filtering threat exposure."""
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return None
    px, _, pz = pos
    fx, fy, fz = block_cell(pos)

    def safe_columns() -> Iterator[tuple[int, int, int, float]]:
        for ring, dx, dz in _shore_columns(max_radius):
            sx, sz = fx + dx, fz + dz
            cx, cz = sx + 0.5, sz + 0.5
            min_clearance = 18.0
            for hx, hz, name, d0, _ in threats:
                d_cand = math.hypot(cx - hx, cz - hz)
                if name == "creeper" and d_cand < max(6.5, min(d0, 8.0)):
                    break
                if d0 < 9.0 and d_cand < max(4.5, d0 - 0.5):
                    break
                min_clearance = min(min_clearance, d_cand)
            else:
                yield ring, sx, sz, min_clearance - 0.85 * math.hypot(cx - px, cz - pz)

    all_cols = safe_columns()
    cols: Iterable[tuple[int, int, int, float]] = islice(all_cols, max(0, max_cols))
    extra: Sequence[tuple[int, int, int, float]] = ()
    names: Mapping[Cell, str] = {}
    if has_terrain_view(ex.client):
        cols, extra = list(cols), list(all_cols)
        names = section_names(
            ex.client, ((x, fy + dy, z) for _, x, z, _ in chain(cols, extra) for dy in range(-2, 4)),
            dimension=dim, reason="避开敌怪的干岸候选环",
        )
    for search_cols, section_only in ((cols, False), (extra if names else (), True)):
        for _, ring_cols in groupby(search_cols, key=lambda col: col[0]):
            columns = [(x, z) for _, x, z, _ in sorted(ring_cols, key=lambda col: -col[3])]
            if (shore := _find_shore_in_ring(
                ex, cache, dim, fy, columns, tried_shores, names, section_only=section_only,
            )) is not None:
                return shore
    return None


def _resolve_flee_vector(
    ex: "Executor",
    px: float,
    py: float,
    pz: float,
    hostile: dict,
    cache: Any,
    dim: str,
    *,
    state: Optional["State"] = None,
    avoid_water: bool = False,
    in_water: bool = False,
    close_fast: Optional[bool] = None,
) -> tuple[float, float, Optional[list[float]]]:
    """计算远离 18 格内全部敌对生物的单位逃离向量，避免避开近怪时直冲远程骷髅/苦力怕或从干地跳入水中。"""
    ents = _collect_nearby_hostiles(ex, px, py, pz, hostile, radius=18)
    st = state.st if state is not None else None
    attacker_id: Optional[int] = None
    if state is not None:
        try:
            from .combat_eval import recent_hurt_attacker_id
            attacker_id = recent_hurt_attacker_id(state)
        except Exception:
            attacker_id = None

    threats: list[tuple[float, float, str, float, Optional[int]]] = []
    nearest_pos: Optional[list[float]] = None
    nearest_d = float("inf")
    has_close_creeper = False
    for ent in ents:
        if st is not None and lower_melee_out_of_reach(state, st, ent):
            card_hit("C-481", "逃生选向不被脚下的近战怪牵引")
            continue
        ep = _valid_vec3(ent.get("pos"))
        if ep is None:
            continue
        dx, dz = px - ep[0], pz - ep[2]
        d = math.hypot(dx, dz)
        name = bare(ent.get("name")).strip().lower()
        eid = ent.get("id") if isinstance(ent.get("id"), int) and not isinstance(ent.get("id"), bool) else None
        if d < nearest_d:
            nearest_d = d
            nearest_pos = [ep[0], ep[1], ep[2]]
        if name == "creeper" and d <= 6.5:
            has_close_creeper = True
        threats.append((ep[0], ep[2], name, d, eid))

    if close_fast is None:
        is_close_fast = nearest_pos is not None and (nearest_d <= 3.5 or has_close_creeper)
    else:
        is_close_fast = bool(close_fast) and (nearest_pos is not None)
    water_probes: tuple[int, ...] = (1, 2, 3) if is_close_fast else (2, 4, 6)

    def water_reader(dirs: Sequence[tuple[float, float]], *, batch: bool = False) -> Callable[[Cell], Optional[dict]]:
        return _terrain_reader(ex.client, cache, dim, _water_probe_cells(px, py, pz, dirs, probes=water_probes),
                               reason="比较退路方向的水体探针", need_props=_wet_or_snow_props,
                               opaque=False, prefetch_legacy=batch)

    if len(threats) == 1:
        hx, hz, _, d, _ = threats[0]
        if d >= 1e-6:
            ux0, uz0 = (px - hx) / d, (pz - hz) / d
            if not avoid_water:
                return ux0, uz0, nearest_pos
            alternatives = sorted(_FLEE_DIRECTIONS, key=lambda c: -(ux0 * c[0] + uz0 * c[1]))
            read = water_reader([(ux0, uz0), *alternatives]) if has_terrain_view(ex.client) else None
            if not _path_enters_water(ex, px, py, pz, ux0, uz0, cache, dim, probes=water_probes, read=read):
                return ux0, uz0, nearest_pos
            wet_score = _score_escape_dir(px, pz, ux0, uz0, threats, attacker_id, in_water=in_water) - _WATER_DIRECTION_PENALTY
            # Against one threat, the geometric score decreases with deviation from directly away.
            for cx, cz in alternatives:
                if (cx - ux0) ** 2 + (cz - uz0) ** 2 < 1e-12:
                    continue
                if _score_escape_dir(px, pz, cx, cz, threats, attacker_id, in_water=in_water) <= wet_score:
                    break
                if not _path_enters_water(ex, px, py, pz, cx, cz, cache, dim, probes=water_probes, read=read):
                    return cx, cz, nearest_pos
            return ux0, uz0, nearest_pos
    elif len(threats) >= 2:
        rx, rz = 0.0, 0.0
        for hx, hz, name, d, eid in threats:
            if d < 1e-6:
                continue
            is_ranged_t = name in _RANGED_HOSTILES or (name == "drowned" and (in_water or (attacker_id is not None and eid == attacker_id)))
            mult = 2.5 if name == "creeper" else (1.8 if is_ranged_t else 1.0)
            if attacker_id is not None and eid == attacker_id:
                mult *= 1.6
            w = mult / max(0.5, d * d)
            rx += ((px - hx) / d) * w
            rz += ((pz - hz) / d) * w
        candidates = list(_FLEE_DIRECTIONS)
        if (rnorm := math.hypot(rx, rz)) >= 1e-6:
            candidates.insert(0, (rx / rnorm, rz / rnorm))
        if not avoid_water:
            best_dir = max(
                candidates,
                key=lambda c: _score_escape_dir(px, pz, c[0], c[1], threats, attacker_id, in_water=in_water),
            )
            return best_dir[0], best_dir[1], nearest_pos
        view_enabled = has_terrain_view(ex.client)
        if is_close_fast:
            best_geo = max(
                candidates,
                key=lambda c: _score_escape_dir(px, pz, c[0], c[1], threats, attacker_id, in_water=in_water),
            )
            read = water_reader(candidates if view_enabled else [best_geo], batch=True)
            if not _path_enters_water(ex, px, py, pz, best_geo[0], best_geo[1], cache, dim,
                                      probes=water_probes, read=read):
                return best_geo[0], best_geo[1], nearest_pos
        if not is_close_fast or not view_enabled:
            read = water_reader(candidates, batch=True)

        def score_dir(c: tuple[float, float]) -> float:
            score = _score_escape_dir(px, pz, *c, threats, attacker_id, in_water=in_water)
            if _path_enters_water(ex, px, py, pz, *c, cache, dim, probes=water_probes, read=read):
                score -= _WATER_DIRECTION_PENALTY
            return score

        best_dir = max(candidates, key=score_dir)
        return best_dir[0], best_dir[1], nearest_pos

    fx, fy, fz = block_cell([px, py, pz])
    read = _terrain_reader(
        ex.client, cache, dim,
        ((fx + dx, fy + ky, fz + dz) for dx, dz in _CARDINALS for ky in (-1, 0, 1)),
        reason="无敌怪方向时的邻近干格", need_props=_wet_or_snow_props, prefetch_legacy=True,
    )
    for dx, dz in _CARDINALS:
        if _is_dry_standable(cache, ex.client, (fx + dx, fy, fz + dz), dim, read=read):
            return float(dx), float(dz), None
    return 1.0, 0.0, None


def _is_ranged_los_blocked(
    ex: "Executor", px: float, py: float, pz: float, h_pos: Optional[Sequence[float]], cache: Any, dim: str,
) -> bool:
    """检查玩家当前眼位与远程敌怪眼位之间是否已有实心墙体阻挡射界。"""
    hp = _valid_vec3(h_pos)
    if hp is None:
        return False
    cells = _ranged_los_cells((px, py, pz), hp)
    read = _terrain_reader(ex.client, cache, dim, cells, reason="远程敌怪射线遮挡",
                           need_props=_snow_props, opaque=True)
    return any(_is_solid_wall_block(read(cell)) for cell in cells)


def _ranged_los_cells(pos: Sequence[float], threat: Sequence[float]) -> list[Cell]:
    p_cell, h_cell = block_cell(pos), block_cell(threat)
    skip = {p_cell, (p_cell[0], p_cell[1] + 1, p_cell[2]), h_cell, (h_cell[0], h_cell[1] + 1, h_cell[2])}
    eye = (pos[0], pos[1] + 1.62, pos[2])
    target = (threat[0], threat[1] + 1.62, threat[2])
    return [cell for cell in voxel_line_cells(eye, target) if cell not in skip]


_RANGED_HOLD_WINDOW_S = 15.0
_RANGED_HOLD_RADIUS = 3.0
_RANGED_HOLD_CLOSE_DIST = 4.5
_RANGED_URGENT_DIST = 8.0  # The safety monitor may urgently preempt at or below this distance.


@dataclass(frozen=True, slots=True)
class _RangedHold:
    origin: tuple[float, float, float]
    hostile_id: int
    world: tuple[tuple[str, int, int], int]
    health: float
    hurt_at: float
    hurt_seq: int | None
    until: float
    wall: Cell | None = None
    cooling: bool = False

    def matches(self, state: "State", st: Mapping[str, Any]) -> bool:
        hostile = st.get("nearest_hostile")
        return (
            time.monotonic() < self.until and (state.world_scope(), state.connection_epoch) == self.world
            and state.last_hurt_at <= self.hurt_at and state.last_hurt_seq == self.hurt_seq
            and state.hp >= self.health and isinstance(hostile, dict) and hostile.get("id") == self.hostile_id
            and (pos := _valid_vec3(st.get("pos"))) is not None
            and math.dist(pos, self.origin) <= _RANGED_HOLD_RADIUS
        )


_ranged_holds: WeakKeyDictionary[State, _RangedHold] = WeakKeyDictionary()


def _unsafe_to_hold_position(state: "State", st: dict) -> bool:
    intent = state.safety_intent
    return (
        not is_dry_landing(st) or state.get_in_wall() is not None
        or state.has_contact_fire(st) or bool(state.get_support().get("risk"))
        or intent == "void_risk" or isinstance(intent, Mapping) and (
            intent.get("kind") == "void_risk" or intent.get("severity") == "urgent"
            or intent.get("source") == "hurt_interrupt"
        )
    )


def _verify_ranged_hold(state: "State", st: dict, client: Any, hold: _RangedHold) -> Cell | None:
    """Only defer a soft flee with one confirmed shooter and a full block in its current ray."""
    if not hold.matches(state, st) or _unsafe_to_hold_position(state, st):
        return None
    hostile = st["nearest_hostile"]
    name = bare(hostile.get("name")).strip().lower()
    dist = hostile.get("dist")
    if name not in _RANGED_HOSTILES or type(dist) not in (int, float) or not math.isfinite(dist):
        return None
    flee_dist = effective_hostile_flee_dist(state, name)
    if (not _RANGED_HOLD_CLOSE_DIST < dist < max(flee_dist, _RANGED_URGENT_DIST)
            or not callable(get_entities := getattr(client, "get_entities", None))):
        return None
    pos = st["pos"]
    if hold.cooling and block_cell(pos) != block_cell(hold.origin):
        return None
    try:
        kwargs = {"timeout": 2.0} if isinstance(client, Client) else {}
        radius = max(12.0, flee_dist)
        observed_at = time.monotonic()
        nearby = get_entities(radius=radius, types=["hostile"], **kwargs).get("entities")
        if isinstance(nearby, list):
            # Publish the alternate threats too: a covered nearest shooter must not mask a second one.
            state.record_entity_observation(hold.world[0], observed_at, pos, radius, ("hostile",), nearby)
        if (not isinstance(nearby, list) or len(nearby) != 1 or not isinstance(mob := nearby[0], dict)
                or mob.get("id") != hold.hostile_id or (threat := _valid_vec3(mob.get("pos"))) is None
                or math.dist(pos, threat) <= _RANGED_HOLD_CLOSE_DIST):
            return None
        ray = _ranged_los_cells(pos, threat)
        walls = ray if hold.wall is None else ((hold.wall,) if hold.wall in ray else ())
        wall = next((cell for cell in walls if bare(get_block_snapshot(
            client, cell, force=True, dimension=hold.world[0][0],
        ).get("name")) in SOLID_SUPPORT), None)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return None
    latest = state.st
    return wall if latest.get("pos") == pos and hold.matches(state, latest) and not _unsafe_to_hold_position(state, latest) else None


def ranged_hold_isolated(state: "State", st: dict, client: Any) -> bool:
    hold = _ranged_holds.get(state)
    if hold is None or not hold.cooling:
        return False
    if _verify_ranged_hold(state, st, client, hold) is not None:
        return True
    _ranged_holds.pop(state, None)
    return False


def _sprint_yaw_probe_cells(
    px: float,
    py: float,
    pz: float,
    yaws: Sequence[float],
    *,
    lookahead: int = 5,
    include_under: bool = False,
) -> list[Cell]:
    fx, fy, fz = block_cell([px, py, pz])
    cells: list[Cell] = []
    if include_under:
        cells.append((fx, fy - 1, fz))
    seen_cols: set[tuple[int, int]] = {(fx, fz)}
    for yaw in yaws:
        dx, dz = -math.sin(yaw), -math.cos(yaw)
        for step in range(1, lookahead + 1):
            cx, cz = math.floor(px + dx * step), math.floor(pz + dz * step)
            if (cx, cz) in seen_cols:
                continue
            seen_cols.add((cx, cz))
            for dy in (1, 0, -1, -2, -3):
                cells.append((cx, fy + dy, cz))
    return cells


def _sprint_near_cells(fx: int, fy: int, fz: int) -> list[Cell]:
    return [(fx, fy, fz), *((fx, fy - depth, fz) for depth in range(2, 7)),
            *((fx + dx, fy - depth, fz + dz) for depth in range(1, 5) for dx, dz in _CARDINALS)]


def _is_sprint_yaw_safe(
    ex: "Executor",
    px: float,
    py: float,
    pz: float,
    yaw: float,
    cache: Any,
    dim: str,
    *,
    lookahead: int = 5,
    avoid_water: bool = False,
    read: Callable[[Cell], Optional[dict]] | None = None,
) -> bool:
    """检查沿 yaw 疾跑前冲 1..lookahead 格是否存在 >3 格深坑/悬崖、岩浆或（干地逃敌时）水面。"""
    fx, fy, fz = block_cell([px, py, pz])
    shared = has_terrain_view(ex.client)
    if read is None:
        read = _terrain_reader(
            ex.client, cache, dim,
            _sprint_yaw_probe_cells(px, py, pz, (yaw,), lookahead=lookahead, include_under=True)
            + (_sprint_near_cells(fx, fy, fz) if shared else []),
            reason="冲刺方向岩浆、积水与深坑", need_props=_wet_or_snow_props, opaque=False,
        )
    under = read((fx, fy - 1, fz))
    if under is None or not bare(under.get("name")):
        return True
    if not is_safe_solid_floor(under):
        # 脚下悬空/起跳滞空（如刚跳到峡谷崖壁边 Y+1/+2）时，向下扩探至 dy=-6 与邻列实心/水体，
        # 防止把真实深崖滞空误判为空壳单测世界而放行冲崖入水。
        probe_cells = _sprint_near_cells(fx, fy, fz)
        near = read
        if not shared:
            near = _terrain_reader(ex.client, cache, dim, probe_cells, reason="滞空时邻格与下方地形",
                                   prefetch_legacy=True)
        has_terrain = any(
            (nb := near(cell)) is not None
            and (is_safe_solid_floor(nb) or _is_water_cell(nb))
            for cell in probe_cells
        )
        if not has_terrain:
            return True
    dx, dz = -math.sin(yaw), -math.cos(yaw)
    checked: set[tuple[int, int]] = {(fx, fz)}
    for step in range(1, lookahead + 1):
        cx, cz = math.floor(px + dx * step), math.floor(pz + dz * step)
        if (cx, cz) in checked:
            continue
        checked.add((cx, cz))
        has_floor = False
        for dy in (1, 0, -1, -2, -3):
            blk = read((cx, fy + dy, cz))
            if blk is None:
                has_floor = True
                break
            bname = bare(blk.get("name"))
            if bname in ("lava", "flowing_lava"):
                return False
            if avoid_water and _is_water_cell(blk):
                return False
            if is_safe_solid_floor(blk):
                has_floor = True
                break
        if not has_floor:
            return False
    return True


def _pick_cliff_safe_yaw(
    ex: "Executor",
    px: float,
    py: float,
    pz: float,
    preferred_yaw: float,
    cache: Any,
    dim: str,
    *,
    avoid_water: bool = False,
    tried_yaws: Sequence[float] = (),
    hostile_dir: Optional[tuple[float, float]] = None,
    lookahead: int = 5,
) -> Optional[float]:
    """若首选逃离方向前方有深坑/悬崖/岩浆（干地时兼避水面），依次改选侧向 ±90°/±45°/±135°/180° 安全方向；尽量拒绝直冲敌怪正脸。"""
    offsets = (0.0, math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4, 3 * math.pi / 4, -3 * math.pi / 4, math.pi)
    h_unit: Optional[tuple[float, float]] = None
    if hostile_dir is not None:
        hnorm = math.hypot(hostile_dir[0], hostile_dir[1])
        if hnorm > 1e-6:
            h_unit = (hostile_dir[0] / hnorm, hostile_dir[1] / hnorm)

    def _toward_hostile(yaw: float) -> bool:
        if h_unit is None:
            return False
        dx, dz = -math.sin(yaw), -math.cos(yaw)
        return (dx * h_unit[0] + dz * h_unit[1]) > 0.70

    # 选出换向角后仍要防坠，但防坠过滤不能把已确认零位移的朝向重新选回来。
    candidates = [
        (idx, cand)
        for idx, cand in enumerate(preferred_yaw + off for off in offsets)
        if not any(_yaw_diff(cand, ty) < 0.65 for ty in tried_yaws)
    ]
    away = [(idx, cand) for idx, cand in candidates if not _toward_hostile(cand)]
    toward = [cand for _, cand in candidates if _toward_hostile(cand)]
    if has_terrain_view(ex.client):
        read = _terrain_reader(
            ex.client, cache, dim,
            _sprint_yaw_probe_cells(px, py, pz, [cand for _, cand in candidates],
                                    lookahead=lookahead, include_under=True)
            + _sprint_near_cells(*block_cell((px, py, pz))),
            reason="候选逃跑角度的悬崖与积水", need_props=_wet_or_snow_props, opaque=False,
        )
    else:
        read = None
        _prefetch_legacy(ex.client, cache, _sprint_yaw_probe_cells(
            px, py, pz, [cand for idx, cand in away if idx < 5], lookahead=lookahead, include_under=True,
        ), dim)
    secondary = [cand for idx, cand in away if idx >= 5] if read is None else []

    for aw in ((True, False) if avoid_water else (False,)):
        for idx, cand in away:
            if idx >= 5 and secondary:
                _prefetch_legacy(ex.client, cache, _sprint_yaw_probe_cells(
                    px, py, pz, secondary, lookahead=lookahead,
                ), dim)
                secondary.clear()
            if _is_sprint_yaw_safe(ex, px, py, pz, cand, cache, dim, lookahead=lookahead, avoid_water=aw, read=read):
                return cand
    if h_unit is not None:
        # 仅当所有非直冲方向均不可用时，才考虑未试过的朝敌方向。
        if read is None:
            _prefetch_legacy(ex.client, cache, _sprint_yaw_probe_cells(px, py, pz, toward, lookahead=lookahead), dim)
        for aw in ((True, False) if avoid_water else (False,)):
            for cand in toward:
                if _is_sprint_yaw_safe(ex, px, py, pz, cand, cache, dim, lookahead=lookahead, avoid_water=aw, read=read):
                    return cand
    return None


def _is_yaw_wall_blocked(
    ex: "Executor", px: float, py: float, pz: float, ux: float, uz: float, cache: Any, dim: str,
) -> bool:
    """检查逃离主方向紧邻前 1 格是否存在 2 格高实心墙体阻挡（避免疾跑撞墙空转）。"""
    norm = math.hypot(ux, uz)
    if norm <= 1e-6:
        return False
    sx, sz = int(round(ux / norm)), int(round(uz / norm))
    if (sx, sz) == (0, 0):
        return False
    fx, fy, fz = block_cell([px, py, pz])
    x, z = fx + sx, fz + sz
    read = _terrain_reader(ex.client, cache, dim, ((x, fy + dy, z) for dy in (1, 0, 2)),
                           reason="撤退方向相邻实心墙", need_props=_snow_props, opaque=True)
    b_head = read((x, fy + 1, z))
    if not _is_solid_wall_block(b_head):
        return False
    b_foot = read((x, fy, z))
    b_top = read((x, fy + 2, z))
    return _is_solid_wall_block(b_foot) or _is_solid_wall_block(b_top)


def _yaw_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _load_blocked_yaws(
    state: "State", dim: str, px: float, pz: float, *, ttl_s: float = 10.0, cell: Optional[Cell] = None,
) -> list[float]:
    """读取同位置 10s 内因实墙或服务端隐形边界回弹导致 Δxz<0.35m 的受阻朝向，避免跨轮反复撞向同一侧。"""
    rec_mem = getattr(state, "_escape_blocked_yaws", None)
    if not isinstance(rec_mem, dict) or rec_mem.get("dim") != dim:
        return []
    if cell is not None and rec_mem.get("cell") not in (None, cell):
        return []
    origin = rec_mem.get("pos")
    if not (isinstance(origin, (list, tuple)) and len(origin) >= 2):
        return []
    if math.hypot(px - float(origin[0]), pz - float(origin[1])) > 1.8:
        setattr(state, "_escape_blocked_yaws", None)
        return []
    now = time.monotonic()
    fresh = [(float(y), float(ts)) for y, ts in (rec_mem.get("yaws") or ()) if now - float(ts) <= ttl_s]
    rec_mem["yaws"] = fresh
    return [y for y, _ in fresh]


def _record_blocked_yaw(
    state: "State", dim: str, px: float, pz: float, yaw: float, *, cell: Optional[Cell] = None,
) -> None:
    now = time.monotonic()
    rec_mem = getattr(state, "_escape_blocked_yaws", None)
    if (
        not isinstance(rec_mem, dict)
        or rec_mem.get("dim") != dim
        or (cell is not None and rec_mem.get("cell") not in (None, cell))
        or not (isinstance(rec_mem.get("pos"), (list, tuple)) and len(rec_mem["pos"]) >= 2)
        or math.hypot(px - float(rec_mem["pos"][0]), pz - float(rec_mem["pos"][1])) > 1.8
    ):
        rec_mem = {"dim": dim, "pos": (px, pz), "cell": cell, "yaws": []}
        setattr(state, "_escape_blocked_yaws", rec_mem)
    elif cell is not None:
        rec_mem["cell"] = cell
    fresh = [(float(y), float(ts)) for y, ts in (rec_mem.get("yaws") or ()) if now - float(ts) <= 10.0]
    if not any(_yaw_diff(float(yaw), y) < 0.35 for y, _ in fresh):
        fresh.append((float(yaw), now))
    rec_mem["yaws"] = fresh[-8:]


def _pick_alternate_escape_yaw(
    ex: "Executor", px: float, py: float, pz: float, ux: float, uz: float, cache: Any, dim: str,
    *, tried_yaws: Sequence[float] = (), in_water: bool = False, prefer_opposite: bool = False,
) -> float:
    """主逃离方向撞墙/遇隐形边界回弹时，依次扫描左右正交、斜向与反方向可通行通道（水中兼容开放水道），并跳过已受阻的 tried_yaws。"""
    fx, fy, fz = block_cell([px, py, pz])
    candidate_dirs = [
        (-uz, ux),
        (uz, -ux),
        (-ux, -uz),
        (-uz - ux, ux - uz),
        (uz - ux, -ux - uz),
        (ux - uz, uz + ux),
        (ux + uz, uz - ux),
        (ux, uz),
    ]
    if prefer_opposite and tried_yaws:
        # 遇零位移隐形墙/服务端边界回弹时，优先按与全部受阻角最小夹角从大到小排序（优先切入反半球脱墙）
        candidate_dirs.sort(
            key=lambda d: min(_yaw_diff(math.atan2(-d[0], -d[1]), ty) for ty in tried_yaws)
            if math.hypot(d[0], d[1]) > 1e-6 else 0.0,
            reverse=True,
        )
    untried_yaws: list[float] = []
    open_water_yaws: list[float] = []
    probe_offsets: list[tuple[int, int]] = []
    for ox, oz in candidate_dirs:
        norm = math.hypot(ox, oz)
        if norm <= 1e-6:
            continue
        nx, nz = ox / norm, oz / norm
        cand_yaw = math.atan2(-nx, -nz)
        if tried_yaws and any(_yaw_diff(cand_yaw, ty) < 0.65 for ty in tried_yaws):
            continue
        sx, sz = int(round(nx)), int(round(nz))
        if (sx, sz) != (0, 0) and (sx, sz) not in probe_offsets:
            probe_offsets.append((sx, sz))
    read = _terrain_reader(
        ex.client, cache, dim,
        ((fx + sx, fy + ky, fz + sz) for sx, sz in probe_offsets for ky in (-2, -1, 0, 1, 2)),
        reason="换向候选干地与通水格", need_props=_wet_or_snow_props, opaque=not in_water, prefetch_legacy=True,
    )
    for ox, oz in candidate_dirs:
        norm = math.hypot(ox, oz)
        if norm <= 1e-6:
            continue
        nx, nz = ox / norm, oz / norm
        cand_yaw = math.atan2(-nx, -nz)
        if tried_yaws and any(_yaw_diff(cand_yaw, ty) < 0.65 for ty in tried_yaws):
            continue
        untried_yaws.append(cand_yaw)
        sx, sz = int(round(nx)), int(round(nz))
        if (sx, sz) == (0, 0):
            continue
        for dy in (0, 1, -1):
            if _is_dry_standable(cache, ex.client, (fx + sx, fy + dy, fz + sz), dim, read=read):
                return cand_yaw
        if in_water:
            foot_w = read((fx + sx, fy, fz + sz))
            head_w = read((fx + sx, fy + 1, fz + sz))
            if (
                foot_w is not None
                and head_w is not None
                and (_is_water_cell(foot_w) or is_clear_space(foot_w))
                and not _is_solid_wall_block(head_w)
            ):
                open_water_yaws.append(cand_yaw)
    if open_water_yaws:
        return open_water_yaws[0]
    if untried_yaws:
        return untried_yaws[0]
    if tried_yaws:
        # 若全部候选都接近 tried_yaws，选与最近受阻角度夹角最大（反向/正交）的角度强制换向
        return max(
            (math.atan2(-ox, -oz) for ox, oz in candidate_dirs if math.hypot(ox, oz) > 1e-6),
            key=lambda y: min(_yaw_diff(y, ty) for ty in tried_yaws),
        )
    return math.atan2(uz, -ux)  # 右旋 90° 保底


def _needs_step_jump(
    ex: "Executor", px: float, py: float, pz: float, yaw: float, cache: Any, dim: str,
) -> bool:
    """检查沿 yaw 紧邻前 1 格是否为可一步跳上的 1 格实心台阶（脚部实心且头顶净空），避免禁跳卡在 1 格台阶前。"""
    dx, dz = -math.sin(yaw), -math.cos(yaw)
    sx, sz = int(round(dx)), int(round(dz))
    if (sx, sz) == (0, 0):
        return False
    fx, fy, fz = block_cell([px, py, pz])
    x, z = fx + sx, fz + sz
    read = _terrain_reader(ex.client, cache, dim, ((x, fy + dy, z) for dy in (0, 1, 2)),
                           reason="单级跳步净空", need_props=_snow_props, opaque=True)
    foot, head, above = (read((x, fy + dy, z)) for dy in (0, 1, 2))
    return bool(
        _is_solid_wall_block(foot)
        and head is not None and is_clear_space(head)
        and (above is None or is_clear_space(above))
    )


def _is_fast_breachable(blk: Optional[dict], has_pick: bool) -> bool:
    return bool(blk and blk.get("diggable") is not False and _fast_breach_name(bare(blk.get("name")), has_pick))


def _fast_breach_name(name: str, has_pick: bool) -> bool:
    if not name or name in AIR or name in _FLUID_OR_FIRE or name in ("bedrock", "obsidian", "crying_obsidian"):
        return False
    if _is_soft_overhang(name) or name.endswith("_leaves") or name.endswith("_planks") or name.endswith("_log"):
        return True
    if has_pick and (
        name in ("stone", "cobblestone", "deepslate", "cobbled_deepslate", "andesite", "diorite", "granite", "tuff", "sandstone", "netherrack")
        or name.endswith("_bricks") or name.endswith("_ore")
    ):
        return True
    return False


def _avoids_recent_seal(state: "State", *cells: Cell) -> bool:
    seal = protected_tunnel_seal(state)
    if seal is not None and any(cell in cells for cell in seal.cells):
        card_hit("C-849", "撤退候选会经过或拆到近期封道，改搜其他出口")
        return False
    return True


def _retreat_crosses_recent_seal(state: "State", start: Sequence[float], end: Sequence[float]) -> bool:
    seal = protected_tunnel_seal(state)
    if seal is None:
        return False
    cells = seal.cells
    for dy in (0, 1):
        ray = voxel_line_cells((start[0], start[1] + dy, start[2]), (end[0], end[1] + dy, end[2]))
        if any(cell in cells for cell in islice(ray, 1, None)):
            card_hit("C-849", "盲向长撤会穿过近期封道，改用近场退路")
            return True
    return False


def _find_dry_pocket_breach_cell(
    ex: "Executor",
    st: dict,
    state: "State",
    cache: Any,
    dim: str,
    *,
    away_dir: Optional[tuple[float, float]] = None,
) -> Optional[Cell]:
    """干地逃敌陷入四面封堵的 1×1 凹坑/石穴（四向均无平步 2 格出口）时，寻找 1 格速破出口方块。"""
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return None
    fx, fy, fz = block_cell(pos)
    client = ex.client
    reason = "干坑出口与破拆候选地形"
    cells = [(fx + dx, fy + ky, fz + dz) for dx, dz in _CARDINALS for ky in (-1, 0, 1, 2)]
    names = section_names(client, cells, dimension=dim, reason=reason)
    read = _terrain_reader(client, cache, dim, cells, names=names, reason=reason,
                           need_props=_snow_props, prefetch_legacy=True)
    # 若四向任一方向存在 2 格高平步通道，则并非封闭 1×1 坑，无需破墙
    for dx, dz in _CARDINALS:
        f_blk = read((fx + dx, fy, fz + dz))
        h_blk = read((fx + dx, fy + 1, fz + dz))
        if f_blk is None or h_blk is None:
            return None
        if is_clear_space(f_blk) and is_clear_space(h_blk):
            return None

    has_pick = bool(best_pickaxe(state))
    ax, az = away_dir if away_dir is not None else (0.0, 0.0)

    def dig_evidence(cell: Cell, observed: Optional[dict]) -> Optional[dict]:
        name = bare((observed or {}).get("name"))
        if ((name != OCCLUDED and not _fast_breach_name(name, has_pick))
                or eye_to_block_dist(st, cell) > DIG_EYE_REACH):
            return None
        if cell in names and "diggable" not in observed:
            return _read_dig_block(cache, client, cell, dim)
        return observed

    scored: list[tuple[float, Cell]] = []
    for dx, dz in _CARDINALS:
        foot_cell = (fx + dx, fy, fz + dz)
        head_cell = (fx + dx, fy + 1, fz + dz)
        ceil_cell = (fx + dx, fy + 2, fz + dz)
        under_cell = (fx + dx, fy - 1, fz + dz)
        f_blk = read(foot_cell)
        h_blk = read(head_cell)
        c_blk = read(ceil_cell)
        u_blk = read(under_cell)
        if names.get(under_cell) == OCCLUDED:
            u_blk = _read_block(cache, client, under_cell, dim, section_attempted=True)
        if u_blk is not None and bare(u_blk.get("name")) in ("lava", "flowing_lava"):
            continue
        align = dx * ax + dz * az
        if not is_clear_space(h_blk):
            continue
        if not _avoids_recent_seal(state, foot_cell, head_cell, under_cell):
            continue
        # 优先 A：挖掉脚部 1 格即成 2 格高平步门洞（如自封的圆石/泥土墙）
        if _is_fast_breachable(foot_dig := dig_evidence(foot_cell, f_blk), has_pick):
            soft_bonus = 2.0 if _is_soft_overhang(bare(foot_dig.get("name"))) else 0.0
            scored.append((10.0 + soft_bonus + align, foot_cell))
        # 次选 B：脚部为 1 格台阶、中间空、头顶 y+2 顶石卡头 -> 挖掉 y+2 即可一步上台阶
        elif (
            _is_solid_wall_block(f_blk)
            and _avoids_recent_seal(state, ceil_cell)
            and _is_fast_breachable(ceil_dig := dig_evidence(ceil_cell, c_blk), has_pick)
        ):
            soft_bonus = 2.0 if _is_soft_overhang(bare(ceil_dig.get("name"))) else 0.0
            scored.append((5.0 + soft_bonus + align, ceil_cell))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def _dig_breach_cell(
    ex: "Executor", state: "State", cache: Any, dim: str, breach_cell: Cell,
) -> Generator[dict, None, bool]:
    """破拆封闭坑壁方块前自动切出最优镐（非松软方块），避免空手/拿圆石慢挖 7s 触发 DIG_TOOL_WARNING。"""
    blk = _read_dig_block(cache, ex.client, breach_cell, dim)
    bname = bare(blk.get("name")) if isinstance(blk, dict) else ""
    view_enabled = has_terrain_view(ex.client)
    if view_enabled and not _is_fast_breachable(blk, bool(best_pickaxe(state))):
        return False
    if bname and not _is_soft_overhang(bname):
        pick = best_pickaxe(state)
        held_name = bare(((state.snapshot() or {}).get("held") or {}).get("name"))
        if pick and held_name != pick and hasattr(ex, "equip"):
            yield from _exec_step("equip", lambda p=pick: ex.equip(p), item=pick)
            if view_enabled:
                latest = _read_dig_block(cache, ex.client, breach_cell, dim)
                if not _is_fast_breachable(latest, True) or bare(latest.get("name")) != bname:
                    return False
    if not _avoids_recent_seal(state, breach_cell):
        return False
    breach_pos = list(breach_cell)
    return (yield from _exec_step(
        "dig",
        lambda bp=breach_pos: ex.dig(bp),
        on_ok=lambda bp=breach_pos: cache.invalidate(bp, dimension=dim),
        pos=breach_pos,
    ))


def _find_soft_bank_dig_cell(
    ex: "Executor", st: dict, cache: Any, dim: str, tried_digs: set[Cell], tried_places: set[Cell],
) -> Optional[Cell]:
    """Only cut a single reachable block that exposes a supported, dry notch."""
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return None
    fx, fy, fz = block_cell(pos)
    reason = "软岸开口周围积水与支撑"
    view_enabled = has_terrain_view(ex.client)
    names = section_names(
        ex.client, ((fx + dx + ax, fy + dy, fz + dz + az) for dx, dz in _CARDINALS
                    for ax, az in ((0, 0), *_CARDINALS) for dy in (-1, 0, 1, 2)),
        reason=reason, dimension=dim, force=view_enabled,
    )
    read = _terrain_reader(ex.client, cache, dim, (), names=names, reason=reason,
                           opaque=False, fresh=view_enabled)
    loose_notch = None
    enclosed: Optional[bool] = None
    for dx, dz in _CARDINALS:
        for sy in (fy + 1, fy):
            cand = (fx + dx, sy, fz + dz)
            if cand in tried_places:
                card_hit("C-379", "软岸扫描跳过本轮垫脚格")
                continue
            if cand in tried_digs or eye_to_block_dist(st, cand) > DIG_EYE_REACH:
                continue
            observed = names.get(cand)
            if observed and observed != OCCLUDED and not _is_soft_overhang(observed):
                continue
            blk = _read_dig_block(cache, ex.client, cand, dim) if view_enabled else read(cand)
            name = _covered_block_name(blk)
            if not _is_soft_overhang(name) or blk.get("diggable") is False:
                continue
            x, _, z = cand
            if not _covered_floor(read((x, sy - 1, z))):
                continue
            if _covered_block_name(read((x, sy + 1, z))) not in _COVERED_AIR:
                continue
            if any(
                (side := _covered_block_name(read((x + ax, sy, z + az))))
                in ("", "void_air", "lava", "flowing_lava") or nav_control.is_water_block(side)
                for ax, az in _CARDINALS
            ):
                card_hit("C-367", "开凿后落脚格会邻水或未核验，不在水线挖岸")
                continue
            if name not in _UNSTABLE_SHORE:
                return cand
            if enclosed is None:
                enclosed = all(
                    _covered_floor(read((fx + ax, fy, fz + az)))
                    for ax, az in _CARDINALS
                )
                if not enclosed:
                    card_hit("C-367", "未证实四面封死，不挖松沙岸壁")
            if enclosed and loose_notch is None:
                loose_notch = cand
    return loose_notch


def _tunnel_mouth(
    pos: tuple[float, float, float], threat: tuple[float, float, float],
) -> tuple[Cell, Cell, Cell]:
    x, y, z = block_cell(pos)
    hx, hz = threat[0] - pos[0], threat[2] - pos[2]
    dx, dz = ((1 if hx > 0 else -1), 0) if abs(hx) >= abs(hz) else (0, (1 if hz > 0 else -1))
    x, z = x + dx, z + dz
    return (x, y, z), (x - dz, y, z + dx), (x + dz, y, z - dx)


def _try_seal_underground_tunnel(
    ex: "Executor", state: "State", st: dict, h_pos: Optional[list[float]], cache: Any, dim: str,
) -> Generator[dict, None, bool]:
    p = _valid_vec3(st.get("pos"))
    hp = _valid_vec3(h_pos)
    if p is None or hp is None:
        return False
    fx, fy, fz = block_cell(p)
    foot_cell, left, right = _tunnel_mouth(p, hp)
    x, y, z = foot_cell
    head_cell = (x, y + 1, z)
    d = math.hypot(hp[0] - p[0], hp[2] - p[2])
    roof = ((fx, fy + 2, fz), (fx, fy + 3, fz)) if p[1] >= 58.0 else ()
    cross_section = (foot_cell, head_cell, left, (left[0], fy + 1, left[2]),
                     right, (right[0], fy + 1, right[2]))
    read = _terrain_reader(ex.client, cache, dim, chain(roof, cross_section if 1.5 <= d <= 10.0 else ()),
                           reason="封道洞顶、横截面与两侧实墙", need_props=_snow_props)
    if roof and not any(_is_solid_wall_block(read(cell)) for cell in roof):
        return False

    if getattr(state, "inventory_dirty", False):
        try:
            state.refresh_inventory(ex.client)
        except AttributeError:
            pass
    if total_placeable(state) < 2:
        return False

    if not (1.5 <= d <= 10.0):
        return False

    foot_blk, head_blk = read(foot_cell), read(head_cell)
    if not (foot_blk and head_blk and is_clear_space(foot_blk) and is_clear_space(head_blk)):
        return False

    left_solid = any(_is_solid_wall_block(read((left[0], y, left[2]))) for y in (fy, fy + 1))
    right_solid = any(_is_solid_wall_block(read((right[0], y, right[2]))) for y in (fy, fy + 1))
    if not (left_solid and right_solid):
        return False

    nearest = st.get("nearest_hostile") or {}
    hostile_id = nearest.get("id")
    world = (state.world_scope(), state.connection_epoch)
    hurt_at, hurt_seq = state.last_hurt_at, state.last_hurt_seq
    health = st.get("health", 20.0)

    placed = 0
    for cell in (foot_cell, head_cell):
        if eye_to_block_dist(st, cell) > PLACE_EYE_REACH or total_placeable(state) < 1:
            break
        if placed and has_terrain_view(ex.client):
            latest = terrain_block(ex.client, cell, cache=cache, dimension=dim, force=True,
                                   reason="封道第一块后复核上格", need_props=_snow_props)
            if not is_clear_space(latest):
                break
        block = pick_placeable(state)
        cell_pos = list(cell)
        ok = yield from _exec_step(
            "place",
            lambda b=block, p_pos=cell_pos: ex.place(b, pos=p_pos),
            on_ok=lambda p_pos=cell_pos: cache.invalidate(p_pos, dimension=dim),
            item=block,
            pos=cell_pos,
            tunnel_seal=True,
        )
        if not ok:
            break
        placed += 1
        if getattr(state, "inventory_dirty", False):
            try:
                state.refresh_inventory(ex.client)
            except AttributeError:
                pass
        st_next = _refresh_status(ex, state)
        if st_next.get("pos"):
            st = st_next
    if placed < 2:
        return False
    if type(hostile_id) is int and type(health) in (int, float):
        state.tunnel_seal = TunnelSeal(foot_cell, (fx, fy, fz), hostile_id, world, hurt_at, hurt_seq, health)
    return True


def _find_skeleton_cover_cell(
    ex: "Executor", px: float, py: float, pz: float, h_pos: Optional[list[float]], cache: Any, dim: str,
) -> Optional[Cell]:
    hp = _valid_vec3(h_pos)
    if hp is None:
        return None
    fx, fy, fz = block_cell([px, py, pz])
    hx, _, hz = hp
    cells = [(fx + dx, fy + dy, fz + dz) for dx, dz in _CARDINALS for dy in (0, 1, -1)]
    stance_cells = [(fx + dx, fy + h, fz + dz) for dx, dz in _CARDINALS for h in (-2, -1, 0, 1, 2)]
    view_enabled = has_terrain_view(ex.client)
    rays = {}
    names = None
    if view_enabled:
        rays = {c: _ranged_los_cells((c[0] + 0.5, float(c[1]), c[2] + 0.5), hp) for c in cells}
        names = section_names(ex.client, chain(stance_cells, (v for ray in rays.values() for v in ray)),
                              reason="骷髅掩体候选脚格与射线", dimension=dim)

    read = _terrain_reader(
        ex.client, cache, dim,
        stance_cells, names=names,
        reason="骷髅掩体旁干燥候选脚格", need_props=_wet_or_snow_props, prefetch_legacy=True,
    )

    standable: list[tuple[float, int, Cell, list[Cell]]] = []
    for cand in cells:
        if not _is_dry_standable(cache, ex.client, cand, dim, read=read):
            continue
        center = (cand[0] + 0.5, float(cand[1]), cand[2] + 0.5)
        dist_h = math.hypot(center[0] - hx, center[2] - hz)
        if dist_h < 1.5:
            continue
        ray = rays[cand] if view_enabled else _ranged_los_cells(center, hp)
        standable.append((dist_h, cand[1] - fy, cand, ray))

    if not standable:
        return None
    read = _terrain_reader(
        ex.client, cache, dim, (cell for _, _, _, ray in standable for cell in ray),
        names=names, reason="候选掩体射线遮挡", need_props=_snow_props, prefetch_legacy=True,
    )

    candidates: list[tuple[float, int, Cell]] = []
    for dist_h, dy, cand, ray in standable:
        if any(_is_solid_wall_block(read(cell)) for cell in ray):
            candidates.append((-dist_h, abs(dy), cand))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


def _ranged_threat_pos(ex: "Executor", p: tuple[float, float, float], hostile: dict) -> Optional[tuple[float, float, float]]:
    if (pos := _valid_vec3(hostile.get("pos"))) is not None:
        return pos
    eid = hostile.get("id")
    if eid is not None:
        for ent in _collect_nearby_hostiles(ex, *p, hostile, radius=24):
            if ent.get("id") == eid:
                return _valid_vec3(ent.get("pos"))
    return None


def _try_place_ranged_barricade(
    ex: "Executor", state: "State", st: dict, h_pos: Optional[Sequence[float]], cache: Any, dim: str,
) -> Generator[dict, None, bool]:
    """朝远程敌怪立一至两块掩体；只有实际遮住射线才成功。"""
    p = _valid_vec3(st.get("pos"))
    hp = _valid_vec3(h_pos)
    if p is None or hp is None:
        return False
    px, py, pz = p
    fx, fy, fz = block_cell([px, py, pz])
    hx, hz = hp[0] - px, hp[2] - pz
    if not (2.0 <= math.hypot(hx, hz) <= 16.0):
        return False

    if getattr(state, "inventory_dirty", False):
        try:
            state.refresh_inventory(ex.client)
        except AttributeError:
            pass
    if total_placeable(state) < 1:
        return False

    # 选射线穿过的脚前邻格；已有矮墙时只需补上方的一块。
    targets = [cell for cell in voxel_line_cells(eye_pos(p), eye_pos(hp))
               if max(abs(cell[0] - fx), abs(cell[2] - fz)) == 1 and cell[1] in (fy, fy + 1)]
    los = _ranged_los_cells(p, hp)
    reason = "远程掩体放置空间、支撑与射线"
    names = section_names(ex.client, chain(los, ((x, h, z) for x, y, z in targets for h in range(fy - 1, y + 1))),
                          dimension=dim, reason=reason)
    wall = _terrain_reader(ex.client, cache, dim, (), names=names, reason=reason, need_props=_snow_props)
    if any(_is_solid_wall_block(wall(cell)) for cell in los):
        return False
    read = _terrain_reader(ex.client, cache, dim, (), names=names, reason=reason, need_props=_snow_props, opaque=False)
    for target in targets:
        x, y, z = target
        if bare((read(target) or {}).get("name")) not in _COVERED_AIR:
            continue
        support = (x, y - 1, z)
        floor = read(support)
        cells = (target,)
        if not is_safe_solid_floor(floor):
            if (
                y != fy + 1 or bare((floor or {}).get("name")) not in _COVERED_AIR
                or total_placeable(state) < 2
            ):
                continue
            cells = (support, target)
            support = (x, fy - 1, z)
            if not is_safe_solid_floor(read(support)):
                continue
        if not can_reach_block(ex, st, support, reach=PLACE_EYE_REACH):
            continue
        hostile = st.get("nearest_hostile") or {}
        for index, cell in enumerate(cells):
            if index and has_terrain_view(ex.client):
                upper = terrain_block(ex.client, cell, cache=cache, dimension=dim, force=True,
                                      reason="掩体第一块后复核上格")
                if bare(upper.get("name")) not in _COVERED_AIR:
                    return False
            if total_placeable(state) < 1 or not can_reach_block(ex, st, cell, reach=PLACE_EYE_REACH):
                return False
            item = pick_placeable(state)
            pos = list(cell)
            if not (yield from _exec_step(
                "place", lambda: ex.place(item, pos=pos),
                on_ok=lambda: cache.invalidate(cell, dimension=dim),
                item=item, pos=pos, skeleton_cover=True,
            )):
                return False
            st = _refresh_status(ex, state)
            p = _valid_vec3(st.get("pos"))
            now = st.get("nearest_hostile") or {}
            if st.get("alive") is False or p is None or now.get("id") != hostile.get("id"):
                return False
            if _is_ranged_los_blocked(ex, *p, _ranged_threat_pos(ex, p, now), cache, dim):
                return True
            if getattr(state, "inventory_dirty", False):
                state.refresh_inventory(ex.client)
        return False
    return False


def _try_climb_ranged_pit(
    ex: "Executor", state: "State", st: dict, threat: tuple[float, float, float], cache: Any, dim: str,
) -> Generator[dict, None, bool]:
    """短梯最多升三格；先确认整条路线，且每一级都必须实际踩上去。"""
    fx, fy, fz = block_cell(st["pos"])

    columns = ((fx, fz), *((fx + d * dx, fz + d * dz) for dx, dz in _CARDINALS for d in (1, 2)))
    block = _terrain_reader(
        ex.client, cache, dim, ((x, y, z) for x, z in columns for y in range(fy - 1, fy + 5)),
        reason="远程敌怪石坑台阶与坑沿", need_props=_wet_or_snow_props, opaque=False,
    )

    def clear(cell: Cell) -> bool:
        b = block(cell)
        return is_clear_space(b) and not _is_water_cell(b)

    def stand(cell: Cell) -> Generator[dict, None, bool]:
        x, y, z = cell
        if not _avoids_recent_seal(state, cell, (x, y + 1, z), (x, y - 1, z)):
            return False
        if not _is_dry_standable(cache, ex.client, cell, dim, fresh=has_terrain_view(ex.client)):
            return False
        target = [x + 0.5, float(y), z + 0.5]
        if not (yield from _move_to_bounded(ex, target, rng=0, timeout=2.2, ranged_pit_step=True)):
            return False
        after = _refresh_status(ex, state)
        p = _valid_vec3(after.get("pos"))
        return (
            after.get("alive") is not False and after.get("on_ground") is True
            and p is not None and math.dist(p, target) <= 0.35
        )

    if not clear((fx, fy + 2, fz)):
        return False
    ax, az = st["pos"][0] - threat[0], st["pos"][2] - threat[2]
    dirs = sorted(_CARDINALS, key=lambda d: -(d[0] * ax + d[1] * az))
    materials = total_placeable(state)
    for dx, dz in dirs:
        if dx * ax + dz * az < 0:
            break
        nx, nz = fx + dx, fz + dz
        for distance in (1, 2):
            rx, rz = fx + distance * dx, fz + distance * dz
            for rise in (2, 3):
                rim = (rx, fy + rise, rz)
                if not _is_dry_standable(cache, ex.client, rim, dim, read=block):
                    continue
                if not _avoids_recent_seal(state, rim, (rx, fy + rise + 1, rz), (rx, fy + rise - 1, rz)):
                    continue
                if distance == 2 and rise == 2:
                    # 有一步台阶但被单格墙/顶卡住：只拆一格，随后踏上已知安全的坑沿。
                    first = (nx, fy + 1, nz)
                    head = (nx, fy + 2, nz)
                    if is_safe_solid_floor(block((nx, fy, nz))) and clear((nx, fy + 3, nz)):
                        dig = head if clear(first) and not clear(head) else first if clear(head) and not clear(first) else None
                        if (
                            dig is not None
                            and _avoids_recent_seal(state, first, head, (nx, fy, nz))
                            and _is_fast_breachable(_read_dig_block(cache, ex.client, dig, dim),
                                                    bool(best_pickaxe(state)))
                            and can_reach_block(ex, st, dig)
                        ):
                            return (
                                (yield from _dig_breach_cell(ex, state, cache, dim, dig))
                                and (yield from stand(first))
                                and (yield from stand(rim))
                            )
                if not materials:
                    continue
                sides = ((dx, dz),) if distance == 2 else tuple(d for d in dirs if d != (dx, dz))
                for sx, sz in sides:
                    bx, bz = fx + sx, fz + sz
                    steps = [(bx, fy + 1, bz)]
                    if distance == 1 or rise == 3:
                        steps.append((fx, fy + rise - 1, fz))
                    if distance == 2 and rise == 3:
                        steps.append((bx, fy + 2, bz))
                    # 为每个落脚点从下往上补支撑，不依赖悬空或对角放置。
                    added: set[Cell] = set()
                    plan: list[tuple[Cell, list[list[int]]]] = []
                    for x, y, z in steps:
                        if (not _avoids_recent_seal(state, (x, y, z), (x, y + 1, z), (x, y - 1, z))
                                or not all(clear((x, y + dy, z)) for dy in (0, 1, 2))):
                            break
                        column = []
                        for by in range(y - 1, fy - 2, -1):
                            cell = (x, by, z)
                            b = block(cell)
                            if cell in added or is_safe_solid_floor(b):
                                break
                            if bare((b or {}).get("name")) not in _COVERED_AIR:
                                break
                            column.append(cell)
                        else:
                            break
                        if cell not in added and not is_safe_solid_floor(b):
                            break
                        added.update(column)
                        plan.append(((x, y, z), [list(c) for c in reversed(column)]))
                    if len(plan) != len(steps) or not 0 < len(added) <= materials:
                        continue
                    for dest, cells in plan:
                        for cell in cells:
                            current = _refresh_status(ex, state)
                            support = (cell[0], cell[1] - 1, cell[2])
                            if (current.get("alive") is False or str(current.get("dimension") or dim) != dim
                                    or not can_reach_block(ex, current, support, reach=PLACE_EYE_REACH)):
                                return False
                            if has_terrain_view(ex.client) and not is_safe_solid_floor(terrain_block(
                                ex.client, support, cache=cache, dimension=dim, force=True,
                                reason="石坑垫步前复核本级支撑", need_props=_snow_props, opaque=False,
                            )):
                                return False
                            try:
                                # 每次只铺一格；台阶移动仍走紧急逃生的 2.2s 上限。
                                yield from nav.step_up_1x2(ex, state, [cell])
                            except Replan as err:
                                if _is_preemption(err):
                                    raise
                                yield rec("place", pos=cell, error_code=failure(err)[0])
                                return False
                        if not (yield from stand(dest)):
                            return False
                    return (yield from stand(rim))
    return False


def _try_recover_ranged_pit(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str,
) -> Generator[dict, None, bool]:
    def dry_position(status: dict) -> Optional[tuple[float, float, float]]:
        if (
            status.get("alive") is False or status.get("on_ground") is not True
            or status.get("in_water") or status.get("submerged") or status.get("in_lava")
        ):
            return None
        return _valid_vec3(status.get("pos"))

    hostile = st.get("nearest_hostile") or {}
    p = dry_position(st)
    if p is None or bare(hostile.get("name")).strip().lower() not in _RANGED_HOSTILES:
        return False
    threat = _ranged_threat_pos(ex, p, hostile)
    if threat is None:
        return False
    if math.dist(p, threat) >= 4.5:
        covered = yield from _try_place_ranged_barricade(ex, state, st, threat, cache, dim)
        st = _refresh_status(ex, state)
        p = dry_position(st)
        if p is None:
            return False
        hostile = st.get("nearest_hostile") or {}
        if not hostile:
            return True
        if bare(hostile.get("name")).strip().lower() not in _RANGED_HOSTILES:
            return False
        threat = _ranged_threat_pos(ex, p, hostile)
        if threat is None:
            return False
        if covered and math.dist(p, threat) >= 4.5 and _is_ranged_los_blocked(ex, *p, threat, cache, dim):
            return True
    if not (yield from _try_climb_ranged_pit(ex, state, st, threat, cache, dim)):
        return False
    setattr(state, "_escape_blocked_yaws", None)
    yield rec("ranged_pit_exit", pos=state.snapshot().get("pos"), threat_id=hostile.get("id"))
    return True


def _strafe_control_keys(dx: float, dz: float, face_yaw: float) -> dict[str, bool]:
    """保持面敌 face_yaw 不转身的前提下，将目标水平位移 (dx, dz) 映射到 Mineflayer 前后左右键。"""
    norm = math.hypot(dx, dz)
    if norm < 1e-6:
        return {"back": True}
    # prismarine-physics: forward=(-sin(yaw), -cos(yaw)), right=(cos(yaw), -sin(yaw))
    proj_fwd = dx * (-math.sin(face_yaw)) + dz * (-math.cos(face_yaw))
    proj_right = dx * math.cos(face_yaw) + dz * (-math.sin(face_yaw))
    thresh = 0.25 * norm
    keys: dict[str, bool] = {}
    if proj_fwd > thresh:
        keys["forward"] = True
    elif proj_fwd < -thresh:
        keys["back"] = True
    if proj_right > thresh:
        keys["right"] = True
    elif proj_right < -thresh:
        keys["left"] = True
    return keys or {"back": True}


def _resolve_shield_guard_yaw(
    ex: "Executor", state: "State", px: float, py: float, pz: float, fallback_yaw: float,
) -> tuple[float, Optional[int]]:
    """融合 16 格内敌群加权角平分线与最近 hurt 偷袭者，算出最优举盾朝向。"""
    from .combat_eval import observe_nearby_hostiles, recent_hurt_attacker_id, shield_guard_yaw

    attacker_id = recent_hurt_attacker_id(state)
    hostiles = observe_nearby_hostiles(ex, state, radius=16.0)
    yaw = shield_guard_yaw([px, py, pz], hostiles, preferred_attacker_id=attacker_id)
    return (yaw if yaw is not None else fallback_yaw), attacker_id


def _look_at_hostile(
    ex: "Executor", h_pos: Optional[list[float]], face_yaw: float, *, prefer_yaw: bool = False,
) -> None:
    if not hasattr(ex, "look"):
        return
    try:
        if not prefer_yaw and isinstance(h_pos, (list, tuple)) and len(h_pos) >= 3:
            ex.look(pos=[float(h_pos[0]), float(h_pos[1]) + 0.9, float(h_pos[2])])
        else:
            ex.look(yaw=face_yaw, pitch=0.0)
    except (ApiError, Replan, AttributeError):
        pass


def creeper_flee_clearance(state: State) -> float:
    """Keep distance-only success outside both soft and urgent flee radii."""
    urgent = float(getattr(getattr(state, "config", None), "creeper_urgent_dist", 5.0))
    return max(8.5, max(urgent, effective_hostile_flee_dist(state, "creeper")) + 0.5)


def flee_progress_start_dist(state: State, name: str) -> float:
    # Once the attempt starts outside ordinary melee range, a larger policy
    # radius or a latched intent can still require escape.
    return creeper_flee_clearance(state) if name == "creeper" else 6.0


def flee_stalled_from_range(
    start_pos: Optional[tuple[float, float, float]], start_dist: Any, st: Mapping[str, Any],
    *, start_clearance: float,
) -> bool:
    """Require fresh progress when starting at or beyond the ordinary clearance."""
    if (not isinstance(start_dist, (int, float)) or isinstance(start_dist, bool)
            or not math.isfinite(start_dist) or start_dist < start_clearance):
        return False
    hostile = st.get("nearest_hostile")
    if not isinstance(hostile, Mapping) or not hostile:
        return False
    dist = hostile.get("dist")
    if isinstance(dist, (int, float)) and not isinstance(dist, bool) and math.isfinite(dist) and dist >= start_dist + 2.0:
        return False
    pos = _valid_vec3(st.get("pos"))
    return start_pos is None or pos is None or math.hypot(pos[0] - start_pos[0], pos[2] - start_pos[2]) < 1.5



def short_range_flee_confirmed(
    start_pos: tuple[float, float, float], start_dist: Any, st: Mapping[str, Any], *, min_moved: float,
) -> bool:
    """Confirm clearance from the latest nearest hostile, not just movement away from its old position."""
    if st.get("alive") is False or st.get("submerged"):
        return False
    hostile = st.get("nearest_hostile")
    if not isinstance(hostile, Mapping):
        return False
    name = bare(hostile.get("name")).strip().lower()
    if name in _RANGED_HOSTILES:
        return False
    dist = hostile.get("dist")
    if not isinstance(dist, (int, float)) or isinstance(dist, bool) or not math.isfinite(dist):
        return False
    pos = _valid_vec3(st.get("pos"))
    if pos is None or math.hypot(pos[0] - start_pos[0], pos[2] - start_pos[2]) < FLEE_MIN_HORIZONTAL_PROGRESS:
        return False
    if dist >= 6.5:
        # A close-range burst can buy room before full clearance. Already being
        # outside the burst range is not progress, even after a small sidestep.
        return name != "creeper" or (
            isinstance(start_dist, (int, float)) and not isinstance(start_dist, bool)
            and start_dist < 6.5 and dist >= start_dist + 0.5
        )
    # Partial retreat only counts outside point-blank range, with a real gain in clearance.
    if dist <= 3.5 or not isinstance(start_dist, (int, float)) or isinstance(start_dist, bool):
        return False
    return dist > start_dist + 0.5 and math.dist(start_pos, pos) >= min_moved


def _pick_melee_exit(
    ex: "Executor", pos: tuple[float, float, float], threat: Sequence[float],
    away_yaw: float, excluded: Sequence[float], cache: Any, dim: str, *, recover: bool,
) -> Optional[tuple[float, bool]]:
    """Select one observed dry corridor or a guarded step onto nearby terrain."""
    px, py, pz = pos
    hx, _, hz = threat
    seen: dict[Cell, str] = {}

    def allowed(yaw: float, dx: float, dz: float) -> bool:
        return (dx * (hx - px) + dz * (hz - pz) <= 1e-6
                and not any(_yaw_diff(yaw, tried) < 0.65 for tried in excluded))

    if recover:
        fx, fy, fz = block_cell(pos)
        stance_cells = [(fx + dx, fy + h, fz + dz) for dx, dz in _CARDINALS for h in (-1, 0, 1, 2)]
        hp = _valid_vec3(threat)
        rays: dict[Cell, list[Cell]] = {}
        names = None
        reason = "近战脱困邻格落脚与掩体射线"
        if hp is not None and has_terrain_view(ex.client):
            for sx, sz in _CARDINALS:
                for h in (0, 1):
                    landing = (fx + sx, fy + h, fz + sz)
                    center = (landing[0] + 0.5, float(landing[1]), landing[2] + 0.5)
                    rays[landing] = _ranged_los_cells(center, hp)
            names = section_names(ex.client, chain(stance_cells, (v for ray in rays.values() for v in ray)),
                                  dimension=dim, reason=reason)
        read = _terrain_reader(ex.client, cache, dim, stance_cells, names=names, reason=reason,
                               need_props=_wet_or_snow_props)
        wall = _terrain_reader(ex.client, cache, dim, (), names=names, reason=reason, need_props=_snow_props)
        landings = []
        for sx, sz in _CARDINALS:
            for step_height in (0, 1):
                landing = (fx + sx, fy + step_height, fz + sz)
                center = (landing[0] + 0.5, float(landing[1]), landing[2] + 0.5)
                dx, dz = center[0] - px, center[2] - pz
                dist = math.hypot(dx, dz)
                yaw = math.atan2(-dx, -dz)
                if not allowed(yaw, dx, dz) or not _is_dry_standable(cache, ex.client, landing, dim, read=read):
                    continue
                # Cover is a route preference, not evidence a melee mob stopped pursuing.
                covered = any(_is_solid_wall_block(wall(cell)) for cell in rays[landing]) if rays else (
                    _is_ranged_los_blocked(ex, *center, threat, cache, dim)
                )
                if covered or step_height:
                    landings.append((not covered, _yaw_diff(yaw, away_yaw), yaw, dx / dist, dz / dist, landing))
        for _, _, yaw, dx, dz, landing in sorted(landings):
            jump = landing[1] > fy
            if nav_control._guard(ex, pos, dx, dz, 2.0 if jump else 1.75,
                                  landing=landing if jump else None, jump=jump, seen=seen):
                return yaw, jump

    angles = (90, -90, 45, -45, 0) if recover else (0, 45, -45, 90, -90)
    for angle in angles:
        yaw = away_yaw + math.radians(angle)
        dx, dz = -math.sin(yaw), -math.cos(yaw)
        if allowed(yaw, dx, dz) and nav_control._guard(
            ex, pos, dx, dz, 1.75 if recover else 3.25, unstick=recover, seen=seen,
        ):
            return yaw, False
    return None


def _flee_close_melee(
    ex: "Executor", state: "State", st: dict, cache: Any, dim: str,
) -> Generator[dict, None, bool | None]:
    """Return None on confirmed death, False when another escape route may be tried."""
    if not nav_control.available(ex):
        return False
    stalls = 0
    recovery_used = False
    pivot_from: Optional[float] = None
    recovery_failed = False
    for remaining in range(5, -1, -1):
        if (st.get("alive") is False or st.get("in_water") or st.get("submerged") or st.get("in_lava")
                or str(st.get("dimension") or "overworld") != dim):
            return False
        hostile = safety_proximity_hostile(state, st, filter_neutral=False)
        if not hostile:
            return True
        if not isinstance(hostile, dict):
            return False
        name = bare(hostile.get("name")).strip().lower()
        dist = hostile.get("dist")
        pos = _valid_vec3(st.get("pos"))
        if pos is None or not isinstance(dist, (int, float)) or isinstance(dist, bool) or not math.isfinite(dist):
            return False
        if dist >= effective_hostile_flee_dist(state, name):
            return True
        if not remaining or recovery_failed or name == "creeper":
            return False

        ux, uz, threat = _resolve_flee_vector(ex, *pos, hostile, cache, dim, state=state, avoid_water=True)
        if threat is None:
            return False
        cell = block_cell(pos)
        excluded = _load_blocked_yaws(state, dim, pos[0], pos[2], cell=cell)
        recover = stalls >= 2 or len(excluded) >= 2 or pivot_from is not None
        if pivot_from is not None:
            excluded.append(pivot_from)
        if recover and recovery_used:
            return False
        away_yaw = math.atan2(-ux, -uz)
        choice = _pick_melee_exit(ex, pos, threat, away_yaw, excluded, cache, dim, recover=recover)
        if choice is None and not recover and not recovery_used:
            recover = True
            choice = _pick_melee_exit(ex, pos, threat, away_yaw, excluded, cache, dim, recover=True)
        if choice is None:
            return False
        yaw, jump = choice
        ms = (375 if jump else 300) if recover else 450
        hurt_at = getattr(state, "last_hurt_at", 0.0)
        result = ex.control(forward=True, sprint=not recover, jump=jump, yaw=yaw, ms=ms, stop_on=("death",))
        yield rec("control", result, yaw=yaw, ms=ms, reason="melee_recovery" if recover else "melee_flee")
        interrupted = result.get("interrupted_by")
        if interrupted == "death":
            return None
        if interrupted == "stop":
            raise Replan("近战撤离被抢占") from ApiError("interrupted", "stop")

        after = _refresh_status(ex, state)
        after_pos = _valid_vec3(after.get("pos"))
        if after_pos is None:
            return False
        after_dist = safety_proximity_hostile(state, after, filter_neutral=False).get("dist")
        gained = isinstance(after_dist, (int, float)) and after_dist > dist + 0.35
        hp, after_hp = st.get("health"), after.get("health")
        hurt = (interrupted == "hurt" or getattr(state, "last_hurt_at", 0.0) > hurt_at
                or (isinstance(hp, (int, float)) and isinstance(after_hp, (int, float)) and after_hp < hp))
        moved = result.get("moved")
        stalled = (math.hypot(after_pos[0] - pos[0], after_pos[2] - pos[2]) < 0.35
                   or (isinstance(moved, (int, float)) and moved < 0.35))
        if stalled or (hurt and not gained):
            _record_blocked_yaw(state, dim, pos[0], pos[2], yaw, cell=cell)
        stalls = stalls + 1 if stalled else 0
        pivot_from = yaw if hurt and not gained else None
        recovery_used = recovery_used or recover
        st = after
        # Check the final observation, but don't start another action after a failed pivot.
        recovery_failed = recover and (stalled or pivot_from is not None)
    return False


def _try_melee_water_retreat(
    ex: "Executor", state: "State", st: dict, threat: Sequence[float],
    distance: float, cache: Any, dim: str,
) -> Generator[dict, None, bool]:
    """Walk off a blocked bank into an observed open lane, not into unknown water."""
    pos = _valid_vec3(st.get("pos"))
    scan = getattr(ex.client, "get_entities", None)
    if (pos is None or st.get("on_ground") is not True or not nav_control.available(ex)
            or not callable(scan) or st.get("on_fire") or st.get("in_vehicle")):
        return False
    px, _, pz = pos
    fx, fy, fz = block_cell(pos)
    origin = (fx, fz)
    # 600ms of walking cannot cover three blocks on normal ground; check the full swept body.
    sweeps = [(dx, dz, nav_control._sweep(pos, dx, dz, 3.0, half_width=_OBSERVED_HALF_WIDTH) - {origin})
              for dx, dz in _CARDINALS if dx * (px - threat[0]) + dz * (pz - threat[2]) > 0]
    read = _terrain_reader(
        ex.client, cache, dim, ((x, y, z) for _, _, cols in sweeps for x, z in cols for y in range(fy - 1, fy + 2)),
        reason="近战走投无路时核验临水短撤通道", need_props=_wet_or_snow_props, opaque=False,
    )

    def open_water_column(x: int, z: int) -> bool:
        feet, floor = read((x, fy, z)), read((x, fy - 1, z))
        feet_water = bare((feet or {}).get("name")) in ("water", "flowing_water")
        floor_water = bare((floor or {}).get("name")) in ("water", "flowing_water")
        return ((feet_water and (floor_water or is_safe_solid_floor(floor))
                 or floor_water and _dry_shore_space(feet))
                and _dry_shore_space(read((x, fy + 1, z))))

    lanes = [(dx, dz) for dx, dz, cols in sweeps if all(open_water_column(x, z) for x, z in cols)]
    if not lanes:
        return False
    try:
        observed = scan(radius=12, types=["hostile"])
    except ApiError as error:
        if error.kind == FATAL:
            raise
        return False
    entities = observed.get("entities") if isinstance(observed, Mapping) else None
    if not isinstance(entities, list):
        return False
    threats = [(float(threat[0]), float(threat[2]))]
    for entity in entities:
        if not isinstance(entity, dict):
            return False
        name = bare(entity.get("name")).strip().lower()
        point = _valid_vec3(entity.get("pos"))
        if point is None or not name or name in _RANGED_HOSTILES or name in ("drowned", "creeper"):
            return False
        threats.append((point[0], point[2]))
    for dx, dz in lanes:
        if any(dx * (x - px) + dz * (z - pz) > 0 or math.hypot(x - px - dx, z - pz - dz) < 3.5
               for x, z in threats):
            continue
        scope = state.world_scope()
        yaw = math.atan2(-dx, -dz)
        card_hit("C-825", "低血近战无干地退路，走入已核验且远离近敌的开阔水道")
        result = ex.control(forward=True, yaw=yaw, ms=600, stop_on=("death",))
        yield rec("control", result, yaw=yaw, ms=600, reason="melee_water_retreat")
        if result.get("interrupted_by") == "stop":
            raise Replan("临水近战撤离被抢占") from ApiError("interrupted", "stop")
        if result.get("interrupted_by") == "death":
            return False
        after = _refresh_status(ex, state)
        return (state.world_scope() == scope and after.get("alive") is not False
                and after.get("in_water") and not after.get("submerged") and not after.get("in_lava")
                and (not safety_proximity_hostile(state, after, filter_neutral=False)
                     or short_range_flee_confirmed(pos, distance, after, min_moved=1.5)))
    return False


def _melee_pushback_cover(
    ex: "Executor", state: "State", pos: tuple[float, float, float],
    hostile: dict, cache: Any, dim: str,
) -> bool:
    x, y, z = block_cell(pos)
    rim = [(x + dx, y, z + dz) for dx, dz in _CARDINALS]
    roof = ((x, y + 2, z), (x, y + 3, z))
    threat = _valid_vec3(hostile.get("pos"))
    if threat is None:
        threat = next((_valid_vec3(row["pos"]) for row in
                       _collect_nearby_hostiles(ex, *pos, hostile, radius=4)
                       if row.get("id") == hostile["id"]), None)
    mouth = _tunnel_mouth(pos, threat) if threat and (threat[0], threat[2]) != (pos[0], pos[2]) else None
    cells = [*roof, *((a, b + dy, c) for a, b, c in rim for dy in (0, 1))]
    if mouth:
        foot, left, right = mouth
        a, b, c = foot
        head = (a, b + 1, c)
        shell = ((a, b - 1, c), (a, b + 2, c), left, (left[0], b + 1, left[2]),
                 right, (right[0], b + 1, right[2]))
        cells.extend((foot, head, *shell))
    read = _terrain_reader(ex.client, cache, dim, cells, reason="近战单击前核验四向墙或可封断面")

    def full(cell: Cell) -> bool:
        return bare((read(cell) or {}).get("name")) in SOLID_SUPPORT

    if all(full(cell) or full((cell[0], y + 1, cell[2])) for cell in rim):
        return True
    if (mouth and total_placeable(state) >= 2 and full(roof[0])
            and all(full(cell) for cell in shell) and _dry_shore_space(read(foot)) and _dry_shore_space(read(head))
            and not any(is_protected_cell(cell) for cell in (foot, head))):
        return True
    if any(_is_solid_wall_block(read(cell)) for cell in roof):
        card_hit("C-910", "头顶有方块但没有四向实墙或可封矿道，跳过站桩单击")
    return False


def _melee_attempt_cooling(
    attempts: WeakKeyDictionary[State, _MeleeAttempt], state: "State",
    entity_id: int, pos: tuple[float, float, float],
) -> bool:
    prev = attempts.get(state)
    return (prev is not None and prev.entity_id == entity_id and time.monotonic() < prev.until
            and prev.world == (state.world_scope(), state.connection_epoch)
            and (block_cell(prev.pos) == block_cell(pos) or math.dist(prev.pos, pos) <= 1.0))


def _melee_fallback_attack(
    ex: "Executor", state: "State", entity_id: int, pos: tuple[float, float, float],
    attempts: WeakKeyDictionary[State, _MeleeAttempt], *, weapon: str | None = None,
) -> Generator[dict, None, bool]:
    world = state.world_scope(), state.connection_epoch
    reason = "melee_counterattack" if weapon else "melee_pushback"
    try:
        result = ex.attack(
            entity_id, timeout_ms=2600 if weapon else 500, max_hits=4 if weapon else 1, chase=False,
            weapon=weapon, stop_on=("hurt", "death") if weapon else ("death",),
        )
    except Replan as err:
        if _is_preemption(err):
            raise
        yield rec("attack", entity_id=entity_id, error_code=failure(err)[0], reason=reason)
        return False
    finally:
        attempts[state] = _MeleeAttempt(world, entity_id, pos, time.monotonic() + _MELEE_RETRY_S)
    yield rec("attack", result, entity_id=entity_id, reason=reason)
    if result.get("interrupted_by") == "stop":
        raise Replan("近战兜底被抢占") from ApiError("interrupted", "stop")
    return result.get("interrupted_by") != "death"


def _try_melee_pushback(
    ex: "Executor", state: "State", st: dict, hostile: dict, entity_id: int, cache: Any, dim: str,
) -> Generator[dict, None, bool | None]:
    """None declines the route; False is an attempted but unconfirmed escape."""
    pos = _valid_vec3(st.get("pos"))
    if pos is None:
        return None
    if _melee_attempt_cooling(_pushback_attempts, state, entity_id, pos):
        card_hit("C-910", "同一敌怪及站位的击退未脱险，冷却内不再单击")
        return None
    if not _melee_pushback_cover(ex, state, pos, hostile, cache, dim):
        return None

    card_hit("C-650", "封闭矿道短撤和封道均未成，原地单击后复查封道距离")
    if not (yield from _melee_fallback_attack(ex, state, entity_id, pos, _pushback_attempts)):
        return False
    st = _refresh_status(ex, state)
    pos = _valid_vec3(st.get("pos"))
    if (pos is None or st.get("alive") is False or any(st.get(f) for f in ("in_water", "submerged", "in_lava"))
            or _pushback_attempts[state].world != (state.world_scope(), state.connection_epoch)):
        return False
    hostile = safety_proximity_hostile(state, st, filter_neutral=False)
    if hostile and hostile.get("id") != entity_id:
        return False
    if hostile:
        _, _, h_pos = _resolve_flee_vector(ex, *pos, hostile, cache, dim, state=state)
        if not (yield from _try_seal_underground_tunnel(ex, state, st, h_pos, cache, dim)):
            attempt = _pushback_attempts[state]
            _pushback_attempts[state] = replace(attempt, until=time.monotonic() + _MELEE_RETRY_S)
            return False
    _pushback_attempts.pop(state, None)
    return True


def _counterattack_hostile(
    ex: "Executor", state: "State", st: dict, entity_id: int, cache: Any, dim: str,
) -> Generator[dict, None, bool]:
    """When close retreat fails, a winning sword fight may clear the foe without chasing."""
    from .combat_eval import evaluate_combat_power, observe_nearby_hostiles

    pos, hp = _valid_vec3(st.get("pos")), st.get("health")
    if (pos is None or type(hp) not in (int, float) or hp < 10.0 or state.in_safe_mode
            or any(st.get(flag) for flag in ("on_fire", "in_vehicle"))):
        return False
    if _melee_attempt_cooling(_counterattack_attempts, state, entity_id, pos):
        card_hit("C-910", "同一敌怪与站位的剑击未脱险，冷却内不再连派")
        return False
    try:
        hostiles = observe_nearby_hostiles(ex, state, radius=16.0, require_entities=True)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return False
    if len(hostiles) != 1 or hostiles[0].get("id") != entity_id or hostiles[0]["dist"] >= 3.2:
        return False
    power = evaluate_combat_power(state, hostiles)
    weapon = power.best_weapon
    if not weapon or not weapon.endswith("_sword") or power.force_flee or power.win_ratio < 1.25:
        return False
    card_hit("C-910", "无已核验短撤且单击不可用，战力占优时改用有界剑击，不追击")
    if not (yield from _melee_fallback_attack(ex, state, entity_id, pos, _counterattack_attempts, weapon=weapon)):
        return False
    after = _refresh_status(ex, state)
    if (after.get("alive") is False or any(after.get(f) for f in ("in_water", "submerged", "in_lava"))
            or _counterattack_attempts[state].world != (state.world_scope(), state.connection_epoch)):
        return False
    remaining = safety_proximity_hostile(state, after, filter_neutral=False)
    if not remaining:
        _counterattack_attempts.pop(state, None)
        return True
    dist = remaining.get("dist")
    if remaining.get("id") == entity_id and type(dist) in (int, float) and dist > hostiles[0]["dist"] + 0.35:
        # Observed knockback can open a previously blocked escape lane; a swing receipt cannot.
        return (yield from _flee_close_melee(ex, state, after, cache, dim)) is True
    return False


def _midrange_creeper_route(state: "State", st: dict) -> _CreeperRoute | None:
    if any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle")):
        return None
    mob = st.get("nearest_hostile") or {}
    dist = mob.get("dist")
    if (bare(mob.get("name")) == "creeper" and type(mob.get("id")) is int
            and isinstance(dist, (int, float)) and 6.5 <= dist < 8.5):
        return state.world_scope(), state.connection_epoch, mob["id"]
    return None


def _skip_timed_out_tunnel(
    state: "State", route: _CreeperRoute | None, origin: tuple[float, float, float],
) -> bool:
    previous = _tunnel_timeouts.get(state)
    if previous is None:
        return False
    if (previous.route == route and time.monotonic() < previous.until
            and math.dist(origin, previous.origin) <= _TUNNEL_TIMEOUT_RADIUS):
        return True
    _tunnel_timeouts.pop(state, None)
    return False


def _remember_tunnel_timeout(
    ex: "Executor", state: "State", cache: Any, dim: str, route: _CreeperRoute, origin: tuple[float, float, float],
) -> None:
    # Don't penalize a timeout on open ground; require an observed ceiling at the launch point.
    x, y, z = block_cell(origin)
    roof = ((x, y + 2, z), (x, y + 3, z))
    read = _terrain_reader(ex.client, cache, dim, roof, reason="长撤超时后核对矿道顶板", need_props=_snow_props)
    if any(_is_solid_wall_block(read(cell)) for cell in roof):
        _tunnel_timeouts[state] = _TunnelTimeout(route, origin, time.monotonic() + _TUNNEL_TIMEOUT_WINDOW_S)


def _flee_hostile(
    ex: "Executor", state: "State", *, protected_steps: Optional[set[Cell]] = None,
    landing_recovery: bool = False,
) -> Generator[dict, None, bool]:
    st = _refresh_status(ex, state)
    start_pos = _valid_vec3(st.get("pos"))
    if start_pos is None or st.get("alive") is False:
        return False
    px, py, pz = start_pos
    dim = str(st.get("dimension") or "overworld")
    cache = voxel_cache_for(state)

    close_failed = False
    refuge_checked = False
    while True:
        hostile = safety_proximity_hostile(state, st, filter_neutral=False)
        h_name = bare(hostile.get("name")).strip().lower()
        dist_now = hostile.get("dist")
        h_dist = float(dist_now) if isinstance(dist_now, (int, float)) and not isinstance(dist_now, bool) else 99.0
        is_creeper = h_name == "creeper"
        recent_hurt = state.get_recent_hurt(max_age_s=6.0) if hasattr(state, "get_recent_hurt") else None
        hurt_source = str((recent_hurt or {}).get("source") or "").strip().lower()
        hurt_entity = (recent_hurt or {}).get("source_entity")
        hurt_name = bare(hurt_entity.get("name")).strip().lower() if isinstance(hurt_entity, dict) else ""
        is_ranged = h_name in _RANGED_HOSTILES or hurt_source in ("arrow", "trident") or hurt_name in _RANGED_HOSTILES
        if close_failed:
            break
        if not refuge_checked:
            refuge_checked = True
            h_dist_raw = dist_now
            start_clearance = flee_progress_start_dist(state, h_name)
            if h_name and not landing_recovery:
                from .escape_refuge import try_escape_refuge

                refuge = yield from try_escape_refuge(ex, state, st, hostile, ranged=is_ranged)
                if refuge is True:
                    return True
                if refuge is False:
                    # A partially completed move or pillar can change the escape geometry.
                    st = _refresh_status(ex, state)
                    pos = _valid_vec3(st.get("pos"))
                    if (pos is None or st.get("alive") is False or st.get("ready") is False or st.get("in_lava")
                            or str(st.get("dimension") or "overworld") != dim):
                        return False
                    px, py, pz = pos
                    continue
        hp = st.get("health")
        hp_risk = getattr(getattr(state, "config", None), "hp_risk", 14.0)
        if not (h_name and not (is_ranged or is_creeper) and h_dist <= 6.0
                and isinstance(hp, (int, float)) and hp < hp_risk
                and not (st.get("in_water") or st.get("submerged") or st.get("in_lava"))):
            break
        escaped = yield from _flee_close_melee(ex, state, st, cache, dim)
        if escaped is not False:
            return escaped is True
        st = _refresh_status(ex, state)
        pos = _valid_vec3(st.get("pos"))
        if (pos is None or st.get("alive") is False or st.get("in_lava")
                or str(st.get("dimension") or "overworld") != dim):
            return False
        px, py, pz = pos
        close_failed = True
        card_hit("C-650", "残血近战短撤未完成，按最新站位和威胁继续走原脱险兜底")

    def retreat_progress_ok(current: Mapping[str, Any]) -> bool:
        if flee_stalled_from_range(start_pos, h_dist_raw, current, start_clearance=start_clearance):
            card_hit("C-312", "远距起跑后既未有效位移也未拉开敌距，继续脱困或报告失败")
            return False
        return True

    ranged_stalls = 0

    def note_ranged_control(ok: bool, before: tuple[float, float, float], after: Any) -> None:
        nonlocal ranged_stalls
        if h_name in _RANGED_HOSTILES:
            p = _valid_vec3(after) if ok else None
            ranged_stalls = ranged_stalls + 1 if p and math.hypot(p[0] - before[0], p[2] - before[2]) < 0.35 else 0

    # 无敌对生物时的 void_risk 脱险：禁止执行盲目 12 格 move_to + 悬崖疾跑跳，仅就近踏上已确认实心干地
    if (not (st.get("in_water") or st.get("submerged")) and not hostile
            and not any(not lower_melee_out_of_reach(state, st, ent) for ent in
                        _collect_nearby_hostiles(ex, px, py, pz, hostile, radius=18))):
        if st.get("on_ground") is True and has_landing_support(ex.client, st, cache=cache):
            if landing_recovery:
                if not is_dry_landing(st):
                    return False
                card_hit("C-723", "坠落抢占后已踩稳干地，不再强制外迁")
                return True
            if st.get("in_vehicle") or st.get("in_lava") or st.get("on_fire") or state.is_in_sealed_shelter():
                return False
            dest = _find_dry_shore(
                ex, st, cache, dim, set(), max_radius=3, min_horizontal=FLEE_RELOCATE_MIN_HORIZONTAL + 0.15,
            )
            if dest is None:
                return False
            scope = state.world_scope()
            card_hit("C-630", "无敌怪且脚下已安全，尝试短距移到另一处已核实的干地")
            target = [dest[0] + 0.5, float(dest[1]), dest[2] + 0.5]
            if not (yield from _move_to_bounded(
                ex, target, rng=0, timeout=4.0, stop_on=("hurt", "death"), purpose="flee_relocate",
            )):
                card_hit("C-900", "无敌怪短距外迁移动失败，交回逃生兜底")
                return False
            after = _refresh_status(ex, state)
            return (state.world_scope() == scope and after.get("alive") is not False
                    and after.get("on_ground") is True
                    and not any(after.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle")))
        safe_ground = _find_dry_shore(ex, st, cache, dim, set())
        if safe_ground is not None:
            # 必须使用 rng=0 真正踏上该实心安全格；rng=1 会在角色仍悬空于相邻 4 格坑口上方（距中心 1.0m）时 30ms 误报到达导致坠死
            moved_safe = yield from _move_to_bounded(
                ex, [safe_ground[0] + 0.5, float(safe_ground[1]), safe_ground[2] + 0.5], rng=0, timeout=4.0,
            )
            st_safe = _refresh_status(ex, state)
            if st_safe.get("alive") is False:
                return False
            if st_safe.get("on_ground") is True:
                return True
            if moved_safe:
                spos = st_safe.get("pos")
                if isinstance(spos, (list, tuple)) and len(spos) >= 3:
                    sfx, sfy, sfz = block_cell(spos)
                    s_under = terrain_block(ex.client, (sfx, sfy - 1, sfz), cache=cache, dimension=dim,
                                            reason="退到干地后的落脚支撑", need_props=_snow_props, opaque=False)
                    if s_under is not None and is_safe_solid_floor(s_under):
                        return True
        return False

    in_water_init = bool(st.get("in_water") or st.get("submerged"))
    if getattr(state, "inventory_dirty", False):
        try:
            state.refresh_inventory(ex.client)
        except AttributeError:
            pass
    has_shield = _has_shield(state, st)
    close_fast_escape = (is_creeper and h_dist <= 6.5 and not has_shield) or (h_dist < 3.5)
    ux, uz, h_pos = _resolve_flee_vector(
        ex, px, py, pz, hostile, cache, dim, state=state,
        avoid_water=not in_water_init, in_water=in_water_init,
        close_fast=close_fast_escape,
    )

    away_yaw = math.atan2(-ux, -uz)
    to_mob_yaw = math.atan2(ux, uz)
    tried_yaws: list[float] = _load_blocked_yaws(state, dim, px, pz)
    zero_stall = bool(tried_yaws)
    burst_blocked = bool(tried_yaws and any(_yaw_diff(away_yaw, ty) < 0.75 for ty in tried_yaws))
    shield_yaw, hurt_attacker_id = (
        _resolve_shield_guard_yaw(ex, state, px, py, pz, to_mob_yaw)
        if has_shield
        else (to_mob_yaw, None)
    )
    use_bisector = has_shield and (abs(shield_yaw - to_mob_yaw) > 0.15 or hurt_attacker_id is not None)

    # 苦力怕贴脸/近距（无盾或水中 <=6.5 格，持盾 <=3.5 格）时：
    # 苦力怕 4.8m 仅需 ~0.55s 即进入 3.0m 引爆圈并在 1.5s 内爆炸（快于 move_to 2.2s 超时），
    # 故持盾近距先举盾后退挡爆，无盾 <=6.5m 严禁落入慢速 A* move_to，立即原生防跳崖疾跑跳拉开爆炸半径。
    creeper_burst_range = 6.5 if (st.get("in_water") or not has_shield) else 3.5
    if is_creeper and h_dist <= creeper_burst_range:
        if has_shield and h_dist <= 3.5:
            shield_up = _set_shield(ex, state, True)
            try:
                _look_at_hostile(ex, h_pos, shield_yaw, prefer_yaw=use_bisector)
                yield from _control_step(ex, back=True, yaw=shield_yaw, ms=500)
            finally:
                if shield_up:
                    _set_shield(ex, state, False)
            st_mid = _refresh_status(ex, state)
            mid_hostile = st_mid.get("nearest_hostile") or {}
            if not mid_hostile or (
                isinstance(mid_hostile.get("dist"), (int, float))
                and mid_hostile["dist"] >= creeper_flee_clearance(state)
            ):
                return True
            mid_pos = st_mid.get("pos")
            if mid_pos and len(mid_pos) >= 3:
                px, py, pz = float(mid_pos[0]), float(mid_pos[1]), float(mid_pos[2])
        else:
            # 无盾直面近距/起爆苦力怕（<=6.5 格）：跳过慢速 A* move_to，立即原生疾跑跳（至多 2 段）拉脱爆炸半径
            for cb_idx in range(2):
                creeper_pref_yaw = (
                    _pick_alternate_escape_yaw(
                        ex, px, py, pz, ux, uz, cache, dim,
                        tried_yaws=tried_yaws, in_water=in_water_init, prefer_opposite=zero_stall,
                    )
                    if (burst_blocked or zero_stall or _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim))
                    else away_yaw
                )
                safe_creeper_yaw = _pick_cliff_safe_yaw(
                    ex, px, py, pz, creeper_pref_yaw, cache, dim,
                    avoid_water=not in_water_init,
                    tried_yaws=tried_yaws,
                    hostile_dir=(-ux, -uz) if h_pos is not None else None,
                    lookahead=3 if close_fast_escape else 5,
                )
                if safe_creeper_yaw is None:
                    break
                before_cb = (px, py, pz)
                cb_jump = (not zero_stall) or _needs_step_jump(ex, px, py, pz, safe_creeper_yaw, cache, dim)
                ok_cb, _ = yield from _control_step(
                    ex, forward=True, sprint=True, jump=cb_jump, yaw=safe_creeper_yaw, ms=900 if cb_idx == 0 else 800,
                )
                if not ok_cb:
                    break
                st_mid = _refresh_status(ex, state)
                if st_mid.get("alive") is False:
                    return False
                if short_range_flee_confirmed(start_pos, h_dist_raw, st_mid, min_moved=2.0):
                    return True
                mid_hostile = st_mid.get("nearest_hostile") or {}
                if not mid_hostile or (
                    isinstance(mid_hostile.get("dist"), (int, float))
                    and not isinstance(mid_hostile.get("dist"), bool)
                    and mid_hostile["dist"] >= creeper_flee_clearance(state)
                ):
                    return True
                mid_pos = st_mid.get("pos")
                if mid_pos and len(mid_pos) >= 3:
                    px, py, pz = float(mid_pos[0]), float(mid_pos[1]), float(mid_pos[2])
                    moved_cb_xz = math.hypot(px - before_cb[0], pz - before_cb[2])
                    if math.dist(before_cb, (px, py, pz)) < 1.5:
                        burst_blocked = True
                        tried_yaws.append(safe_creeper_yaw)
                    else:
                        burst_blocked = False
                    if moved_cb_xz < 0.35:
                        zero_stall = True
                        _record_blocked_yaw(state, dim, px, pz, safe_creeper_yaw)
                    elif moved_cb_xz >= 1.5:
                        zero_stall = False
                in_water_init = bool(st_mid.get("in_water") or st_mid.get("submerged"))
                if in_water_init:
                    break
                mid_d = mid_hostile.get("dist")
                if not (isinstance(mid_d, (int, float)) and not isinstance(mid_d, bool) and float(mid_d) <= 6.5):
                    break
                ux, uz, h_pos = _resolve_flee_vector(
                    ex, px, py, pz, mid_hostile, cache, dim, state=state,
                    avoid_water=True, in_water=False,
                    close_fast=not has_shield,
                )
                away_yaw = math.atan2(-ux, -uz)
    else:
        sealed = yield from _try_seal_underground_tunnel(ex, state, st, h_pos, cache, dim)
        if sealed:
            return True
        if close_failed and not (is_ranged or is_creeper or in_water_init):
            island_escape = yield from _flee_water_platform(ex, state, st, cache, dim, (ux, uz), h_pos)
            if island_escape is not None:
                return island_escape
            # The close route exhausted its guarded exits. Don't retry with blind sprint/A*.
            if (h_name and h_name != "drowned" and h_dist <= 6.0 and h_pos is not None
                    and (yield from _try_melee_water_retreat(ex, state, st, h_pos, h_dist, cache, dim))):
                return True
            if h_dist < 3.2 and type(entity_id := hostile.get("id")) is int:
                st = _refresh_status(ex, state)
                if (st.get("alive") is False or str(st.get("dimension") or "overworld") != dim
                        or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava"))):
                    return False
                hostile = safety_proximity_hostile(state, st, filter_neutral=False)
                if not hostile:
                    return True
                dist = hostile.get("dist")
                if hostile.get("id") != entity_id or type(dist) not in (int, float) or not (0 <= dist < 3.2):
                    return False
                if dist < 2.5:
                    pushed = yield from _try_melee_pushback(ex, state, st, hostile, entity_id, cache, dim)
                    if pushed is not None:
                        return pushed
                return (yield from _counterattack_hostile(ex, state, st, entity_id, cache, dim))
            return False
        hp_raw = st.get("health", 20)
        hp_val = float(hp_raw) if isinstance(hp_raw, (int, float)) and not isinstance(hp_raw, bool) else 20.0
        hp_risk = float(getattr(getattr(state, "config", None), "hp_risk", 14.0) or 14.0)
        if is_ranged and h_dist < 16.0:
            already_los_blocked = bool(
                h_pos is not None and _is_ranged_los_blocked(ex, px, py, pz, h_pos, cache, dim)
            )
            # Existing cover buys one local retreat, not repeated sidesteps against the same shooter.
            all_hostiles_far = h_dist >= _RANGED_HOLD_CLOSE_DIST and all(
                math.hypot(px - float(ep[0]), pz - float(ep[2])) >= _RANGED_HOLD_CLOSE_DIST
                for ent in _collect_nearby_hostiles(ex, px, py, pz, hostile, radius=10)
                if (ep := _valid_vec3(ent.get("pos"))) is not None
            )
            hold = _ranged_holds.get(state) if already_los_blocked and all_hostiles_far else None
            repeated_hold = hold is not None and hold.matches(state, st)
            if repeated_hold:
                card_hit("C-774", "同一实心掩体附近仍有同一射手，跳过重复的短冲")
                if (wall := _verify_ranged_hold(state, st, ex.client, hold)) is not None:
                    if not hold.cooling:
                        _ranged_holds[state] = replace(
                            hold, origin=(px, py, pz), wall=wall, cooling=True,
                            until=time.monotonic() + _RANGED_HOLD_WINDOW_S,
                        )
                        card_hit("C-774", "复核同一射手仍被实墙隔开，短时让出逃生调度")
                        if h_dist <= _RANGED_URGENT_DIST:
                            card_hit("C-834", "8 格内同一射手仍被实墙隔开，阻止再次掩体短冲")
                    raise Replan("实心掩体仍隔开同一远程敌怪，短时退避复查")
            if already_los_blocked and all_hostiles_far and not repeated_hold:
                hold_pref_yaw = (
                    _pick_alternate_escape_yaw(
                        ex, px, py, pz, ux, uz, cache, dim,
                        tried_yaws=tried_yaws, prefer_opposite=zero_stall,
                    )
                    if (burst_blocked or zero_stall or _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim))
                    else away_yaw
                )
                safe_hold_yaw = _pick_cliff_safe_yaw(
                    ex, px, py, pz, hold_pref_yaw, cache, dim,
                    avoid_water=True,
                    tried_yaws=tried_yaws,
                    hostile_dir=(-ux, -uz) if h_pos is not None else None,
                )
                if safe_hold_yaw is not None:
                    entity_id = hostile.get("id")
                    hold = _RangedHold(
                        (px, py, pz), entity_id, (state.world_scope(), state.connection_epoch),
                        state.hp, state.last_hurt_at, state.last_hurt_seq, time.monotonic() + _RANGED_HOLD_WINDOW_S,
                    ) if h_name in _RANGED_HOSTILES and type(entity_id) is int else None
                    ok_hold, _ = yield from _control_step(
                        ex,
                        record_extra={"skeleton_cover": True, "ranged_hold": True},
                        forward=True,
                        sprint=True,
                        jump=(not zero_stall) or _needs_step_jump(ex, px, py, pz, safe_hold_yaw, cache, dim),
                        yaw=safe_hold_yaw,
                        ms=850,
                    )
                    st_hold = _refresh_status(ex, state)
                    note_ranged_control(ok_hold, (px, py, pz), st_hold.get("pos"))
                    if st_hold.get("alive") is False:
                        return False
                    hp_after = _valid_vec3(st_hold.get("pos")) or (px, py, pz)
                    moved_hold_xz = math.hypot(hp_after[0] - px, hp_after[2] - pz)
                    if moved_hold_xz >= 0.5:
                        after_hostile = safety_proximity_hostile(state, st_hold, filter_neutral=False)
                        after_dist = after_hostile.get("dist")
                        after_name = bare(after_hostile.get("name")).strip().lower()
                        clearance = creeper_flee_clearance(state) if after_name == "creeper" else (
                            effective_hostile_flee_dist(state, after_name)
                        )
                        if not after_hostile or (
                            type(after_dist) in (int, float) and after_dist >= max(clearance, _RANGED_URGENT_DIST)
                        ):
                            _ranged_holds.pop(state, None)
                            return True
                        if hold is not None and hold.matches(state, st_hold):
                            wall = _verify_ranged_hold(state, st_hold, ex.client, hold)
                            _ranged_holds[state] = replace(hold, wall=wall)
                            if wall is not None:
                                if h_dist <= _RANGED_URGENT_DIST:
                                    card_hit("C-834", "8 格内的掩体短冲后仍有实墙遮挡，登记退避证据")
                                yield rec("hold_ranged_cover", threat_id=hold.hostile_id)
                                return True
                            card_hit("C-774", "短冲未脱离射程且未确认仍有实墙遮挡，继续搜退路")
                    px, py, pz = hp_after
                    burst_blocked = True
                    tried_yaws.append(safe_hold_yaw)
                    if moved_hold_xz < 0.35:
                        zero_stall = True
                        _record_blocked_yaw(state, dim, px, pz, safe_hold_yaw)
            cover = (
                _find_skeleton_cover_cell(ex, px, py, pz, h_pos, cache, dim)
                if (
                    not already_los_blocked
                    and h_dist < 10.0
                    and (has_shield or not has_equipped_armor(state) or hp_val < hp_risk)
                )
                else None
            )
            if cover is not None:
                cx, cy, cz = cover[0] + 0.5, float(cover[1]), cover[2] + 0.5
                same_y = cover[1] == block_cell([px, py, pz])[1]
                horiz_to_cover = math.hypot(cx - px, cz - pz)
                if has_shield and same_y and horiz_to_cover <= 2.2:
                    # 持盾进入同高近处掩体：用 /control 锁面敌 yaw 横移/倒退，避免 move_to 转身把后背露给骷髅
                    move_keys = _strafe_control_keys(cx - px, cz - pz, shield_yaw)
                    shield_up = _set_shield(ex, state, True)
                    try:
                        _look_at_hostile(ex, h_pos, shield_yaw, prefer_yaw=use_bisector)
                        ok_strafe, _ = yield from _control_step(
                            ex,
                            record_extra={"skeleton_cover": True},
                            yaw=shield_yaw,
                            ms=650,
                            **move_keys,
                        )
                    finally:
                        if shield_up:
                            _set_shield(ex, state, False)
                    if ok_strafe:
                        st_after_cov = _refresh_status(ex, state)
                        note_ranged_control(ok_strafe, (px, py, pz), st_after_cov.get("pos"))
                        ap = st_after_cov.get("pos") or [px, py, pz]
                        if (
                            math.hypot(float(ap[0]) - px, float(ap[2]) - pz) >= 0.5
                            or (not already_los_blocked and _is_ranged_los_blocked(ex, float(ap[0]), float(ap[1]), float(ap[2]), h_pos, cache, dim))
                        ):
                            return True
                moved_cover = yield from _move_to_bounded(
                    ex, [cx, cy, cz], rng=0, timeout=5.0, skeleton_cover=True,
                )
                if moved_cover:
                    st_after_cov = _refresh_status(ex, state)
                    ap = st_after_cov.get("pos") or [px, py, pz]
                    if (
                        math.hypot(float(ap[0]) - px, float(ap[2]) - pz) >= 0.5
                        or (not already_los_blocked and _is_ranged_los_blocked(ex, float(ap[0]), float(ap[1]), float(ap[2]), h_pos, cache, dim))
                    ):
                        return True
            if has_shield:
                # 持盾面对远程怪且无近处天然掩体：锁威胁方向举盾后撤格挡箭矢，再收盾拉脱
                shield_up = _set_shield(ex, state, True)
                try:
                    _look_at_hostile(ex, h_pos, shield_yaw, prefer_yaw=use_bisector)
                    ok_back, _ = yield from _control_step(ex, back=True, yaw=shield_yaw, ms=550)
                finally:
                    if shield_up:
                        _set_shield(ex, state, False)
                st_mid = _refresh_status(ex, state)
                mid_pos = st_mid.get("pos")
                note_ranged_control(ok_back, (px, py, pz), mid_pos)
                if mid_pos and len(mid_pos) >= 3:
                    px, py, pz = float(mid_pos[0]), float(mid_pos[1]), float(mid_pos[2])
            elif (
                not already_los_blocked
                and (not has_equipped_armor(state) or hp_val < hp_risk)
                and hp_val > float(getattr(getattr(state, "config", None), "hp_crit", 6.0) or 6.0)
                and h_dist < 10.5
            ):
                # 仅在血量可承受 1 箭（hp > hp_crit）且中近距（<10.5m）时原地立挡箭墙；
                # 残血一箭即死或已距 >=10.5m 时严禁站桩放块吃箭，直接疾跑拉出 16m 射程。
                barricaded = yield from _try_place_ranged_barricade(ex, state, st, h_pos, cache, dim)
                if barricaded:
                    return True
        elif has_shield and hurt_attacker_id is not None and h_dist < 10.0:
            # 刚被偷袭受伤且持盾：立刻转向攻击者举盾短后撤挡下第二击，再收盾拉脱
            shield_up = _set_shield(ex, state, True)
            try:
                _look_at_hostile(ex, h_pos, shield_yaw, prefer_yaw=True)
                yield from _control_step(ex, back=True, yaw=shield_yaw, ms=500)
            finally:
                if shield_up:
                    _set_shield(ex, state, False)
            st_mid = _refresh_status(ex, state)
            mid_pos = st_mid.get("pos")
            if mid_pos and len(mid_pos) >= 3:
                px, py, pz = float(mid_pos[0]), float(mid_pos[1]), float(mid_pos[2])
        if h_dist < 2.5:
            # 贴脸挨打（<2.5 格）时跳过慢速 A* 寻路，先检测正前墙体与同位置历史回弹角并绕开，再用防跳崖检查的原生疾跑脱离近战命中圈
            burst_pref_yaw = (
                _pick_alternate_escape_yaw(
                    ex, px, py, pz, ux, uz, cache, dim,
                    tried_yaws=tried_yaws, prefer_opposite=zero_stall,
                )
                if (burst_blocked or zero_stall or _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim))
                else away_yaw
            )
            safe_burst_yaw = _pick_cliff_safe_yaw(
                ex, px, py, pz, burst_pref_yaw, cache, dim,
                avoid_water=not in_water_init,
                tried_yaws=tried_yaws,
                hostile_dir=(-ux, -uz) if h_pos is not None else None,
                lookahead=3,
            )
            before_burst = (px, py, pz)
            ok_burst = False
            if safe_burst_yaw is not None:
                burst_jump = (not zero_stall) or _needs_step_jump(ex, px, py, pz, safe_burst_yaw, cache, dim)
                ok_burst, _ = yield from _control_step(
                    ex, forward=True, sprint=True, jump=burst_jump, yaw=safe_burst_yaw, ms=900,
                )
            if ok_burst:
                st_mid = _refresh_status(ex, state)
                if st_mid.get("alive") is False:
                    return False
                if not is_ranged and short_range_flee_confirmed(start_pos, h_dist_raw, st_mid, min_moved=2.0):
                    return True
                mid_hostile = st_mid.get("nearest_hostile") or {}
                base_flee = float(getattr(getattr(state, "config", None), "hostile_flee_dist", 6.0) or 6.0)
                safe_mid_clear = (
                    creeper_flee_clearance(state)
                    if is_creeper
                    else max(base_flee + 2.0, effective_hostile_flee_dist(state, h_name))
                )
                if not mid_hostile or (
                    isinstance(mid_hostile.get("dist"), (int, float)) and float(mid_hostile["dist"]) >= safe_mid_clear
                ):
                    return True
                mid_pos = st_mid.get("pos")
                if mid_pos and len(mid_pos) >= 3:
                    px, py, pz = float(mid_pos[0]), float(mid_pos[1]), float(mid_pos[2])
                    moved_burst_xz = math.hypot(px - before_burst[0], pz - before_burst[2])
                    if math.dist(before_burst, (px, py, pz)) < 1.5:
                        burst_blocked = True
                        if safe_burst_yaw is not None:
                            tried_yaws.append(safe_burst_yaw)
                    if moved_burst_xz < 0.35 and safe_burst_yaw is not None:
                        zero_stall = True
                        _record_blocked_yaw(state, dim, px, pz, safe_burst_yaw)
                    elif moved_burst_xz >= 1.5:
                        zero_stall = False
                # 首段疾跑后若近怪仍在追杀半径内（<=5.5 格，远程 <=6.5 格，或撞墙/隐形边界受阻）：
                # 立即以最新坐标重算背敌向量并最多连补 2 次原生疾跑脱离，遇零位移回弹优先切反半球脱墙
                for _ in range(2):
                    if isinstance(mid_hostile, dict) and mid_hostile:
                        in_w_mid = bool(st_mid.get("in_water") or st_mid.get("submerged"))
                        md_val = mid_hostile.get("dist")
                        md_name = bare(mid_hostile.get("name")).strip().lower()
                        mid_fast = isinstance(md_val, (int, float)) and not isinstance(md_val, bool) and (
                            float(md_val) < 3.5 or (md_name == "creeper" and float(md_val) <= 6.5 and not has_shield)
                        )
                        ux, uz, h_pos = _resolve_flee_vector(
                            ex, px, py, pz, mid_hostile, cache, dim, state=state,
                            avoid_water=not in_w_mid, in_water=in_w_mid,
                            close_fast=mid_fast,
                        )
                        away_yaw = math.atan2(-ux, -uz)
                    mid_dist_val = mid_hostile.get("dist") if isinstance(mid_hostile, dict) else None
                    mid_name = bare(mid_hostile.get("name")).strip().lower() if isinstance(mid_hostile, dict) else ""
                    close_cap = 6.5 if mid_name in _RANGED_HOSTILES else 5.5
                    if not (
                        isinstance(mid_dist_val, (int, float))
                        and not isinstance(mid_dist_val, bool)
                        and float(mid_dist_val) <= close_cap
                    ):
                        break
                    alt_yaw = (
                        _pick_alternate_escape_yaw(
                            ex, px, py, pz, ux, uz, cache, dim,
                            tried_yaws=tried_yaws, prefer_opposite=zero_stall,
                        )
                        if (burst_blocked or zero_stall or _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim))
                        else away_yaw
                    )
                    safe_alt_yaw = _pick_cliff_safe_yaw(
                        ex, px, py, pz, alt_yaw, cache, dim,
                        avoid_water=not bool(st_mid.get("in_water") or st_mid.get("submerged")),
                        tried_yaws=tried_yaws,
                        hostile_dir=(-ux, -uz) if h_pos is not None else None,
                        lookahead=3 if (float(mid_dist_val) < 3.5 or (mid_name == "creeper" and float(mid_dist_val) <= 6.5 and not has_shield)) else 5,
                    )
                    if safe_alt_yaw is None:
                        break
                    before_alt = (px, py, pz)
                    alt_jump = (not zero_stall) or _needs_step_jump(ex, px, py, pz, safe_alt_yaw, cache, dim)
                    ok_alt, _ = yield from _control_step(
                        ex, forward=True, sprint=True, jump=alt_jump, yaw=safe_alt_yaw, ms=800,
                    )
                    if not ok_alt:
                        break
                    st_mid = _refresh_status(ex, state)
                    if st_mid.get("alive") is False:
                        return False
                    if not is_ranged and short_range_flee_confirmed(start_pos, h_dist_raw, st_mid, min_moved=2.0):
                        return True
                    mid_hostile = st_mid.get("nearest_hostile") or {}
                    if not mid_hostile or (
                        isinstance(mid_hostile.get("dist"), (int, float))
                        and not isinstance(mid_hostile.get("dist"), bool)
                        and float(mid_hostile["dist"]) >= safe_mid_clear
                    ):
                        return True
                    alt_pos = st_mid.get("pos")
                    moved_alt = 0.0
                    moved_alt_xz = 0.0
                    if isinstance(alt_pos, (list, tuple)) and len(alt_pos) >= 3:
                        px, py, pz = float(alt_pos[0]), float(alt_pos[1]), float(alt_pos[2])
                        moved_alt = math.dist(before_alt, (px, py, pz))
                        moved_alt_xz = math.hypot(px - before_alt[0], pz - before_alt[2])
                    if moved_alt < 1.5:
                        burst_blocked = True
                        tried_yaws.append(safe_alt_yaw)
                    else:
                        burst_blocked = False
                    if moved_alt_xz < 0.35:
                        zero_stall = True
                        _record_blocked_yaw(state, dim, px, pz, safe_alt_yaw)
                    elif moved_alt_xz >= 1.5:
                        zero_stall = False
                    if moved_alt < 0.5 and not zero_stall:
                        break
                    if isinstance(mid_hostile, dict) and mid_hostile:
                        in_w_mid = bool(st_mid.get("in_water") or st_mid.get("submerged"))
                        ux, uz, h_pos = _resolve_flee_vector(
                            ex, px, py, pz, mid_hostile, cache, dim, state=state,
                            avoid_water=not in_w_mid, in_water=in_w_mid,
                        )
                        away_yaw = math.atan2(-ux, -uz)
                    else:
                        ux, uz = -math.sin(safe_alt_yaw), -math.cos(safe_alt_yaw)
                        away_yaw = safe_alt_yaw

    # 高速追击怪（蜘蛛/洞穴蜘蛛/小僵尸，移速高于 move_to 步行 4.3m/s）：禁止用 5s 慢速 move_to 站桩挨咬，直接连续防跳崖疾跑跳拉脱
    if h_name in _FAST_PURSUERS and h_dist < 8.5:
        sprint_supported = True
        fast_safe_dist = max(10.0, effective_hostile_flee_dist(state, h_name))
        consecutive_stalls = 0
        cur_fast_dist = h_dist
        for _ in range(3):
            if _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim) or burst_blocked:
                cand_yaw = _pick_alternate_escape_yaw(ex, px, py, pz, ux, uz, cache, dim, tried_yaws=tried_yaws)
            else:
                cand_yaw = away_yaw
            safe_fast_yaw = _pick_cliff_safe_yaw(
                ex, px, py, pz, cand_yaw, cache, dim, lookahead=3 if cur_fast_dist < 3.5 else 5,
                tried_yaws=tried_yaws,
            )
            if safe_fast_yaw is None:
                sprint_supported = False
                break
            before_fast = (px, py, pz)
            ok_fast, err_fast = yield from _control_step(
                ex, forward=True, sprint=True, jump=True, yaw=safe_fast_yaw, ms=900,
            )
            if not ok_fast and err_fast == "unsupported_api":
                sprint_supported = False
                break
            st_mid = _refresh_status(ex, state)
            if st_mid.get("alive") is False:
                return False
            mid_pos = st_mid.get("pos")
            moved_fast = 0.0
            if isinstance(mid_pos, (list, tuple)) and len(mid_pos) >= 3:
                px, py, pz = float(mid_pos[0]), float(mid_pos[1]), float(mid_pos[2])
                moved_fast = math.dist(before_fast, (px, py, pz))
                burst_blocked = moved_fast < 1.5
                if burst_blocked:
                    tried_yaws.append(safe_fast_yaw)
            if moved_fast < 0.5:
                consecutive_stalls += 1
                if consecutive_stalls >= 2:
                    # 连续 2 个不同角度疾跑均卡在树干/河岸坑位 <0.5 格：交给 A* move_to 绕障爬出，绝不原地站桩挨咬
                    sprint_supported = False
                    break
            else:
                consecutive_stalls = 0
            mid_hostile = st_mid.get("nearest_hostile") or {}
            if not isinstance(mid_hostile, dict) or not mid_hostile:
                return True
            md = mid_hostile.get("dist")
            if (isinstance(md, (int, float)) and not isinstance(md, bool)
                    and float(md) >= fast_safe_dist and retreat_progress_ok(st_mid)):
                return True
            cur_fast_dist = float(md) if isinstance(md, (int, float)) and not isinstance(md, bool) else cur_fast_dist
            ux, uz, h_pos = _resolve_flee_vector(ex, px, py, pz, mid_hostile, cache, dim, state=state)
            away_yaw = math.atan2(-ux, -uz)
        if sprint_supported:
            st_after_fast = _refresh_status(ex, state)
            ah = st_after_fast.get("nearest_hostile") or {}
            if not isinstance(ah, dict) or not ah:
                return True
            ad = ah.get("dist")
            if (isinstance(ad, (int, float)) and not isinstance(ad, bool)
                    and float(ad) >= effective_hostile_flee_dist(state, h_name) and retreat_progress_ok(st_after_fast)):
                return True
            return (math.hypot(px - start_pos[0], pz - start_pos[2]) >= FLEE_MIN_HORIZONTAL_PROGRESS
                    and math.dist(start_pos, (px, py, pz)) >= 3.0 and retreat_progress_ok(st_after_fast))

    # Keep approaches under pursuit short. A repeated failed approach can spend
    # the bounded water budget on an observed route to a different bank.
    st_cur = state.snapshot() or st
    if st_cur.get("in_water") or st_cur.get("submerged"):
        water_safe_dist = creeper_flee_clearance(state) if is_creeper else max(7.0, effective_hostile_flee_dist(state, h_name))
        tried_shores_flee: set[Cell] = set()
        protected_steps = set() if protected_steps is None else protected_steps
        tried_digs_flee: set[Cell] = set()
        failed_shore = placed_shore = None
        water_stalls = swim_attempts = shore_fails = 0
        bank_dug = roof_attempted = climbed = False
        steps_left = 8
        while True:
            if climbed:
                landed = True
            else:
                st_cur, landed = _water_landing(ex, state, st_cur, dim)
            current_pos = _valid_vec3(st_cur.get("pos"))
            if landed is False or current_pos is None:
                return False
            px, py, pz = current_pos
            if landed:
                _OPEN_WATER_SEARCHES.pop(state, None)
                clear_pending_water_steps(state)
                nh_bank = st_cur.get("nearest_hostile") or {}
                if not isinstance(nh_bank, dict) or not nh_bank:
                    return True
                bd = nh_bank.get("dist")
                if (isinstance(bd, (int, float)) and not isinstance(bd, bool)
                        and float(bd) >= water_safe_dist and retreat_progress_ok(st_cur)):
                    return True
                ux, uz, h_pos = _resolve_flee_vector(ex, *current_pos, nh_bank, cache, dim, state=state, avoid_water=True)
                away_yaw = math.atan2(-ux, -uz)
                break
            if not steps_left:
                break
            steps_left -= 1

            if st_cur.get("submerged"):
                roof = _find_soft_overhang(ex, st_cur, cache, dim, tried_digs_flee, protected_steps)
                if roof is not None and _avoids_recent_seal(state, roof):
                    tried_digs_flee.add(roof)
                    yield from _break_soft_overhang(ex, cache, dim, roof)
                    st_cur = _refresh_status(ex, state)
                    continue
                if _observed_roof(ex.client, cache, dim, block_cell(current_pos)):
                    seal = protected_tunnel_seal(state)
                    st_cur, steps_left, roof_attempted = yield from _escape_covered_water(
                        ex, state, st_cur, cache, dim, steps_left + 1, roof_attempted,
                        protected_steps=protected_steps if seal is None else protected_steps.union(seal.cells),
                    )
                    continue

            if placed_shore is None and shore_fails >= 2 and failed_shore is not None:
                used, relocated = yield from nav_control.control_swim_along_shore(
                    ex, state, failed_shore, max_steps=min(5, steps_left + 1),
                )
                failed_shore, shore_fails = None, 0
                if relocated:
                    tried_shores_flee.clear()
                    tried_yaws.clear()
                    water_stalls = 0
                if used:
                    steps_left -= used - 1
                    st_cur = state.snapshot()
                    continue
                st_cur = state.snapshot()
                if not _water_escape_active(st_cur, dim) or not (st_cur.get("in_water") or st_cur.get("submerged")):
                    continue

            shore, placed_shore = placed_shore or failed_shore, None
            if shore is not None and not _is_dry_standable(cache, ex.client, shore, dim):
                failed_shore, shore_fails, shore = None, 0, None
            if shore is None:
                cur_hostile = st_cur.get("nearest_hostile") or hostile
                cur_ents = _collect_nearby_hostiles(
                    ex, *current_pos, cur_hostile if isinstance(cur_hostile, dict) else {}, radius=18,
                )
                cur_threats = [
                    (ep[0], ep[2], bare(ent.get("name")).strip().lower(), math.hypot(px - ep[0], pz - ep[2]),
                     ent.get("id") if isinstance(ent.get("id"), int) and not isinstance(ent.get("id"), bool) else None)
                    for ent in cur_ents if (ep := _valid_vec3(ent.get("pos"))) is not None
                ]
                shore = _find_safe_dry_shore_away(ex, st_cur, cache, dim, cur_threats, tried_shores=tried_shores_flee)
            _, fy, _ = block_cell(current_pos)
            shore_climbable = shore is not None and shore[1] <= fy + 1
            target = shore if shore is not None and math.hypot(shore[0] + 0.5 - px, shore[2] + 0.5 - pz) <= 2.5 else None
            if water_stalls >= 2:
                target = target or shore or _find_dry_shore(ex, st_cur, cache, dim, tried_shores_flee)
                if target is None or target[1] > fy + 1:
                    if getattr(state, "inventory_dirty", False):
                        state.refresh_inventory(ex.client)
                    step = _find_step_cell(ex, state, st_cur, cache, dim, protected_steps) if total_placeable(state) else None
                    if step is not None:
                        protected_steps.add(step)
                        step_pos, block = list(step), pick_placeable(state)
                        placed = yield from _exec_step(
                            "place", lambda: ex.place(block, pos=step_pos), item=block, pos=step_pos,
                            on_ok=lambda: _remember_water_step(state, cache, dim, step),
                        )
                        st_cur = _refresh_status(ex, state)
                        if placed:
                            placed_shore = (step[0], step[1] + 1, step[2])
                        continue
                    if not bank_dug:
                        notch = _find_soft_bank_dig_cell(ex, st_cur, cache, dim, tried_digs_flee, protected_steps)
                        if notch is not None and _avoids_recent_seal(state, notch):
                            bank_dug = True
                            tried_digs_flee.add(notch)
                            dig_pos = list(notch)
                            card_hit("C-367", "避敌水坑无现成出口，仅破一格已验证台阶")
                            yield from _exec_step(
                                "dig", lambda: ex.dig(dig_pos), pos=dig_pos,
                                on_ok=lambda: cache.invalidate(notch, dimension=dim),
                            )
                            st_cur = _refresh_status(ex, state)
                            continue

            if target is not None:
                keep_tread = (target[0], target[1] - 1, target[2]) in protected_steps
                if keep_tread:
                    card_hit("C-367", "避敌水中垫脚后直接登该格上方，避免先游走")
                st_cur, _, _ = yield from _approach_shore(
                    ex, state, st_cur, cache, dim, target, tried_shores_flee, covered=False, keep_tread=keep_tread,
                    try_control=target != failed_shore, under_hostile_fire=True, stop_on=("death",),
                )
                shore_fails = shore_fails + 1 if target == failed_shore else 1
                failed_shore = target
                continue

            if swim_attempts >= 3:
                break
            swim_attempts += 1
            swim_yaw = away_yaw
            if shore_climbable and shore is not None and water_stalls == 0:
                sx_dx, sx_dz = (shore[0] + 0.5) - px, (shore[2] + 0.5) - pz
                if math.hypot(sx_dx, sx_dz) > 1e-4 and not _is_yaw_wall_blocked(ex, px, py, pz, sx_dx, sx_dz, cache, dim):
                    shore_yaw = math.atan2(-sx_dx, -sx_dz)
                    if not any(_yaw_diff(shore_yaw, ty) < 0.65 for ty in tried_yaws):
                        swim_yaw = shore_yaw
            if swim_yaw == away_yaw and (
                burst_blocked or water_stalls > 0 or _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim)
            ):
                swim_yaw = _pick_alternate_escape_yaw(
                    ex, px, py, pz, ux, uz, cache, dim, tried_yaws=tried_yaws, in_water=True,
                )
            ok_sw, err_sw = yield from _control_step(ex, forward=True, sprint=True, jump=True, yaw=swim_yaw, ms=800)
            st_cur = _refresh_status(ex, state)
            if not _water_escape_active(st_cur, dim):
                return False
            if not (st_cur.get("in_water") or st_cur.get("submerged")):
                continue  # Confirm dry support before reporting a landed escape.
            if not ok_sw and err_sw == "unsupported_api":
                return False
            after = _valid_vec3(st_cur.get("pos"))
            if after is None:
                return False
            moved_sw_xz = math.hypot(after[0] - px, after[2] - pz)
            burst_blocked = not ok_sw or moved_sw_xz < 0.5
            water_stalls = water_stalls + 1 if burst_blocked else 0
            if burst_blocked:
                tried_yaws.append(swim_yaw)
            nh_sw = st_cur.get("nearest_hostile") or {}
            sd = nh_sw.get("dist") if isinstance(nh_sw, dict) else None
            if moved_sw_xz >= 0.5 and not st_cur.get("submerged") and (
                not nh_sw or (isinstance(sd, (int, float)) and not isinstance(sd, bool)
                              and float(sd) >= water_safe_dist and retreat_progress_ok(st_cur))
            ):
                return True  # Threat escaped, not a dry-landing claim.
            ux, uz, h_pos = _resolve_flee_vector(
                ex, *after, nh_sw, cache, dim, state=state, avoid_water=False, in_water=True,
            )
            away_yaw = math.atan2(-ux, -uz)
        if st_cur.get("submerged"):
            return False
        if st_cur.get("in_water"):
            nh_end = st_cur.get("nearest_hostile") or {}
            total_sw_xz = math.hypot(px - start_pos[0], pz - start_pos[2])
            if not isinstance(nh_end, dict) or not nh_end:
                return total_sw_xz >= 0.5
            ed = nh_end.get("dist")
            if (total_sw_xz >= 0.5 and isinstance(ed, (int, float)) and not isinstance(ed, bool)
                    and float(ed) >= effective_hostile_flee_dist(state, h_name) and retreat_progress_ok(st_cur)):
                return True
            return total_sw_xz >= 2.5

    # 若掩体退离/前序疾跑刚撞墙或遇服务端隐形边界回弹（burst_blocked / zero_stall）：
    # 1) 若四面被实心方块围困于 1×1 干地凹坑/石穴，优先速破 1 格墙体开出 2 格门洞；
    # 2) 否则在敌怪 <=5.0 格或零位移回弹时沿避开 tried_yaws 的防跳崖替代角（零位移平地禁跳防回弹，遇 1 格台阶仍允许跳）脱困。
    if (burst_blocked or zero_stall) and not (st_cur.get("in_water") or st_cur.get("submerged")):
        breach_cell = (
            _find_dry_pocket_breach_cell(ex, st_cur, state, cache, dim, away_dir=(ux, uz))
            if zero_stall
            else None
        )
        if breach_cell is not None and (protected_steps is None or breach_cell not in protected_steps):
            ok_br = yield from _dig_breach_cell(ex, state, cache, dim, breach_cell)
            st_br = _refresh_status(ex, state)
            if st_br.get("alive") is False:
                return False
            st_cur = st_br
            if ok_br:
                tried_yaws.clear()
                setattr(state, "_escape_blocked_yaws", None)
                zero_stall = False
                burst_blocked = False
                b_yaw = math.atan2(-((breach_cell[0] + 0.5) - px), -((breach_cell[2] + 0.5) - pz))
                yield from _control_step(
                    ex, forward=True, sprint=True, jump=True, yaw=b_yaw, ms=700,
                )
                st_cur = _refresh_status(ex, state)
                if st_cur.get("alive") is False:
                    return False
                cpos_br = st_cur.get("pos")
                if isinstance(cpos_br, (list, tuple)) and len(cpos_br) >= 3:
                    px, py, pz = float(cpos_br[0]), float(cpos_br[1]), float(cpos_br[2])
        cur_nh_blk = st_cur.get("nearest_hostile") or hostile
        cur_d_blk = cur_nh_blk.get("dist") if isinstance(cur_nh_blk, dict) else h_dist
        if zero_stall or (isinstance(cur_d_blk, (int, float)) and not isinstance(cur_d_blk, bool) and float(cur_d_blk) <= 5.0):
            for _ in range(2 if zero_stall else 1):
                blk_alt_yaw = _pick_alternate_escape_yaw(
                    ex, px, py, pz, ux, uz, cache, dim,
                    tried_yaws=tried_yaws, prefer_opposite=zero_stall,
                )
                safe_blk_yaw = _pick_cliff_safe_yaw(
                    ex, px, py, pz, blk_alt_yaw, cache, dim,
                    avoid_water=True,
                    tried_yaws=tried_yaws,
                    hostile_dir=(-ux, -uz) if h_pos is not None else None,
                )
                if safe_blk_yaw is None:
                    break
                before_blk = (px, py, pz)
                blk_jump = (not zero_stall) or _needs_step_jump(ex, px, py, pz, safe_blk_yaw, cache, dim)
                ok_blk, _ = yield from _control_step(
                    ex, forward=True, sprint=True, jump=blk_jump, yaw=safe_blk_yaw, ms=800,
                )
                if not ok_blk:
                    ranged_stalls = 0
                    break
                st_blk = _refresh_status(ex, state)
                if st_blk.get("alive") is False:
                    return False
                if (not is_ranged and short_range_flee_confirmed(start_pos, h_dist_raw, st_blk, min_moved=2.0)
                        and retreat_progress_ok(st_blk)):
                    return True
                st_cur = st_blk
                bpos = st_blk.get("pos")
                note_ranged_control(ok_blk, before_blk, bpos)
                moved_blk_xz = 0.0
                if isinstance(bpos, (list, tuple)) and len(bpos) >= 3:
                    px, py, pz = float(bpos[0]), float(bpos[1]), float(bpos[2])
                    moved_blk_xz = math.hypot(px - before_blk[0], pz - before_blk[2])
                    if math.dist(before_blk, (px, py, pz)) < 1.5:
                        tried_yaws.append(safe_blk_yaw)
                    else:
                        burst_blocked = False
                if moved_blk_xz < 0.35:
                    zero_stall = True
                    _record_blocked_yaw(state, dim, px, pz, safe_blk_yaw)
                else:
                    zero_stall = False
                nh_blk = st_blk.get("nearest_hostile") or {}
                if not isinstance(nh_blk, dict) or not nh_blk:
                    return True
                bd_blk = nh_blk.get("dist")
                safe_blk_dist = creeper_flee_clearance(state) if is_creeper else max(6.0, effective_hostile_flee_dist(state, h_name))
                if (isinstance(bd_blk, (int, float)) and not isinstance(bd_blk, bool)
                        and float(bd_blk) >= safe_blk_dist and retreat_progress_ok(st_blk)):
                    return True
                ux, uz, h_pos = _resolve_flee_vector(
                    ex, px, py, pz, nh_blk, cache, dim, state=state, avoid_water=True, in_water=False,
                )
                away_yaw = math.atan2(-ux, -uz)
                if not zero_stall:
                    break

    # 若近战敌怪此刻仍贴脸 <=2.5 格（如前序 2 段疾跑遇拐角脱墙后僵尸仍在 1.4m），
    # 严禁落入慢速步行 move_to(2.2s) 站桩挨两刀致死：直接沿避敌防跳崖方向补一段 800ms 疾跑拉开身位。
    cur_nh_mv = st_cur.get("nearest_hostile") if isinstance(st_cur.get("nearest_hostile"), dict) else None
    cur_d_mv = cur_nh_mv.get("dist") if cur_nh_mv else None
    if (
        not (st_cur.get("in_water") or st_cur.get("submerged"))
        and isinstance(cur_d_mv, (int, float))
        and not isinstance(cur_d_mv, bool)
        and float(cur_d_mv) <= 2.5
    ):
        pb_yaw = (
            _pick_alternate_escape_yaw(
                ex, px, py, pz, ux, uz, cache, dim,
                tried_yaws=tried_yaws, prefer_opposite=zero_stall,
            )
            if (burst_blocked or zero_stall or _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim))
            else away_yaw
        )
        safe_pb = _pick_cliff_safe_yaw(
            ex, px, py, pz, pb_yaw, cache, dim, avoid_water=True, hostile_dir=(-ux, -uz), lookahead=3,
            tried_yaws=tried_yaws,
        )
        if safe_pb is not None:
            ok_pb, _ = yield from _control_step(
                ex, forward=True, sprint=True, jump=not zero_stall, yaw=safe_pb, ms=800,
            )
            if ok_pb:
                st_pb = _refresh_status(ex, state)
                if st_pb.get("alive") is False:
                    return False
                if (not is_ranged and short_range_flee_confirmed(start_pos, h_dist_raw, st_pb, min_moved=2.0)
                        and retreat_progress_ok(st_pb)):
                    return True
                nh_pb = st_pb.get("nearest_hostile") or {}
                if not isinstance(nh_pb, dict) or not nh_pb:
                    return True
                d_pb = nh_pb.get("dist")
                safe_pb_dist = creeper_flee_clearance(state) if is_creeper else effective_hostile_flee_dist(state, h_name)
                if (isinstance(d_pb, (int, float)) and not isinstance(d_pb, bool)
                        and d_pb >= safe_pb_dist and retreat_progress_ok(st_pb)):
                    return True
                p_pb = st_pb.get("pos")
                if p_pb and len(p_pb) >= 3:
                    moved_pb = math.hypot(float(p_pb[0]) - px, float(p_pb[2]) - pz)
                    if moved_pb >= 1.5 and retreat_progress_ok(st_pb):
                        return True
                    if moved_pb < 0.35:
                        _record_blocked_yaw(state, dim, px, pz, safe_pb)
                return False

    # Preserve shield, ranged cover and multi-threat routing; on ordinary dry retreats
    # try the guarded burst in the already selected direction before calling A*.
    if (h_pos is not None and not (is_ranged or has_shield or zero_stall or burst_blocked)
            and not (st_cur.get("in_water") or st_cur.get("submerged")) and nav_control.available(ex)):
        burst = yield from nav_control.control_flee_burst(ex, state, h_pos, direction=(ux, uz))
        st_cur = state.snapshot()
        latest = _valid_vec3(st_cur.get("pos"))
        if st_cur.get("alive") is False or latest is None:
            return False
        px, py, pz = latest
        hostile_now = st_cur.get("nearest_hostile") or {}
        if burst:
            dist_now = hostile_now.get("dist")
            safe_burst_dist = creeper_flee_clearance(state) if is_creeper else max(6.0, effective_hostile_flee_dist(state, h_name))
            if not hostile_now or (
                (short_range_flee_confirmed(start_pos, h_dist_raw, st_cur, min_moved=1.5)
                 or (isinstance(dist_now, (int, float)) and not isinstance(dist_now, bool) and dist_now >= safe_burst_dist))
                and retreat_progress_ok(st_cur)
            ):
                return True
            ux, uz, h_pos = _resolve_flee_vector(
                ex, px, py, pz, hostile_now, cache, dim, state=state, avoid_water=True,
            )
            away_yaw = math.atan2(-ux, -uz)

    flee_stride = 18.0 if (is_ranged and not has_shield) else (16.0 if is_creeper else 12.0)
    local_retreat = None
    before_mt = (px, py, pz)
    creeper_route = _midrange_creeper_route(state, st_cur) if is_creeper else None
    skip_long_move = _skip_timed_out_tunnel(state, creeper_route, before_mt)
    if not skip_long_move and not (st_cur.get("in_water") or st_cur.get("submerged")):
        # 干地逃离若远端落点伸入河道，收缩落点到入水前的干地岸段，防止 move_to 把角色带下水
        stride_probes = (6, 8, 10, 12, int(flee_stride))
        short_probes = (2, 4, 6, 8, 10)
        view_enabled = has_terrain_view(ex.client)
        read = _terrain_reader(
            ex.client, cache, dim,
            _water_probe_cells(px, py, pz, [(ux, uz)], stride_probes + short_probes if view_enabled else stride_probes),
            reason="远撤终点与缩步水体探针", need_props=_wet_or_snow_props, opaque=False, prefetch_legacy=True,
        )
        if _path_enters_water(ex, px, py, pz, ux, uz, cache, dim, probes=stride_probes, read=read):
            if not view_enabled:
                _prefetch_legacy(ex.client, cache, _water_probe_cells(px, py, pz, [(ux, uz)], short_probes), dim)
            for cand_stride in (10.0, 8.0, 6.0, 4.0):
                if cand_stride < flee_stride and not _path_enters_water(
                    ex, px, py, pz, ux, uz, cache, dim, probes=tuple(range(2, int(cand_stride) + 1, 2)), read=read,
                ):
                    flee_stride = cand_stride
                    break
            else:
                card_hit("C-370", "远撤与全部缩步均入水，检查相邻干格")
                local_retreat = _adjacent_dry_retreat(ex, (px, py, pz), ux, uz, cache, dim)
                if local_retreat is not None:
                    x, y, z = local_retreat
                    if not _avoids_recent_seal(state, local_retreat, (x, y + 1, z), (x, y - 1, z)):
                        local_retreat = None
                if local_retreat is None:
                    if h_name and not (is_ranged or is_creeper):
                        island_escape = yield from _flee_water_platform(
                            ex, state, st_cur, cache, dim, (ux, uz), h_pos,
                        )
                        if island_escape is not None:
                            return island_escape
                    if has_shield:
                        if shore_flee_deferred(state) or _defer_shore_flee(ex, state, st_cur, cache, dim):
                            card_hit("C-1133", "干地无安全退路且仅有中距深水溺尸，跳过零位移举盾，交回安全调度")
                            raise Replan("岸边无安全干地退路：深水溺尸退避复查")
                        yield from _guard_without_retreat(ex, state, shield_yaw)
                    return False
    # 脱险寻路超时上限压紧至 2.2s（原 5.0s）：一旦地形/矿洞墙体导致 pathfinder 原地重算卡滞，
    # 最多 2.2s 即中止并转入实时换向疾跑跳，严禁原地站桩 5s 连吃 3~4 箭/刀致死。
    sealed_route = False
    if skip_long_move:
        card_hit("C-764", "同矿道苦力怕仍在中距，跳过已超时的盲向寻路，改用现有防坠短撤")
        move_error, st_after = "", st_cur
    elif local_retreat is None:
        target = [round(px + ux * flee_stride, 2), py, round(pz + uz * flee_stride, 2)]
        sealed_route = _retreat_crosses_recent_seal(state, before_mt, target)
        if sealed_route:
            move_error, st_after = "", st_cur
        else:
            move_error = yield from _move_to_error(ex, target, rng=2, timeout=2.2)
    else:
        x, y, z = local_retreat
        move_error = yield from _move_to_error(ex, [x + 0.5, float(y), z + 0.5], rng=0, timeout=2.2)
    if not (skip_long_move or sealed_route):
        st_after = _refresh_status(ex, state)
    if st_after.get("alive") is False:
        return False
    if move_error == "timeout" and local_retreat is None and creeper_route is not None:
        if (state.world_scope(), state.connection_epoch) == creeper_route[:2]:
            _remember_tunnel_timeout(ex, state, cache, dim, creeper_route, before_mt)
    if local_retreat is not None:
        landed = _valid_vec3(st_after.get("pos"))
        if (move_error or landed is None or block_cell(landed) != local_retreat
                or st_after.get("on_ground") is not True or st_after.get("in_water") or st_after.get("submerged")):
            return False
    # Only a long retreat may fall back to sprinting; that would overrun a small platform.
    long_retreat_moved = (local_retreat is None and not (skip_long_move or sealed_route)
                          and not move_error and retreat_progress_ok(st_after))
    if local_retreat is None and not long_retreat_moved:
        st_retry = st_after
        rpos = st_retry.get("pos")
        if isinstance(rpos, (list, tuple)) and len(rpos) >= 3:
            px, py, pz = float(rpos[0]), float(rpos[1]), float(rpos[2])
        if not _valid_vec3(rpos) or math.hypot(px - before_mt[0], pz - before_mt[2]) >= 0.35:
            ranged_stalls = 0
        # move_to 超时/失败期间角色可能已移动数格，兜底疾跑前必须在新坐标重扫敌群，避免盲冲苦力怕/骷髅
        retry_hostile = st_retry.get("nearest_hostile") or {}
        in_w_retry = bool(st_retry.get("in_water") or st_retry.get("submerged"))
        if isinstance(retry_hostile, dict) and retry_hostile:
            ux, uz, h_pos = _resolve_flee_vector(
                ex, px, py, pz, retry_hostile, cache, dim, state=state,
                avoid_water=not in_w_retry, in_water=in_w_retry,
            )
            away_yaw = math.atan2(-ux, -uz)
        breached_pocket = False
        if not (skip_long_move or in_w_retry) and math.hypot(px - before_mt[0], pz - before_mt[2]) < 0.35:
            breach_mt = _find_dry_pocket_breach_cell(ex, st_retry, state, cache, dim, away_dir=(ux, uz))
            if breach_mt is not None:
                ok_br_mt = yield from _dig_breach_cell(ex, state, cache, dim, breach_mt)
                if ok_br_mt:
                    tried_yaws.clear()
                    setattr(state, "_escape_blocked_yaws", None)
                    br_yaw = math.atan2(-((breach_mt[0] + 0.5) - px), -((breach_mt[2] + 0.5) - pz))
                    yield from _control_step(
                        ex, forward=True, sprint=True, jump=True, yaw=br_yaw, ms=700,
                    )
                    breached_pocket = True
        if not breached_pocket:
            retry_yaw = (
                _pick_alternate_escape_yaw(
                    ex, px, py, pz, ux, uz, cache, dim,
                    tried_yaws=tried_yaws, prefer_opposite=zero_stall,
                )
                if (burst_blocked or zero_stall or _is_yaw_wall_blocked(ex, px, py, pz, ux, uz, cache, dim))
                else away_yaw
            )
            safe_retry_yaw = _pick_cliff_safe_yaw(
                ex, px, py, pz, retry_yaw, cache, dim,
                avoid_water=not in_w_retry,
                tried_yaws=tried_yaws,
                hostile_dir=(-ux, -uz) if h_pos is not None else None,
            )
        else:
            safe_retry_yaw = None
        if safe_retry_yaw is not None:
            before_retry = (px, py, pz)
            ok_rt, _ = yield from _control_step(
                ex, forward=True, sprint=True, jump=not zero_stall, yaw=safe_retry_yaw, ms=800,
            )
            if not ok_rt:
                ranged_stalls = 0
            if ok_rt:
                st_rt_chk = _refresh_status(ex, state)
                if st_rt_chk.get("alive") is False:
                    return False
                rt_pos_chk = st_rt_chk.get("pos")
                note_ranged_control(ok_rt, before_retry, rt_pos_chk)
                moved_rt_xz = (
                    math.hypot(float(rt_pos_chk[0]) - before_retry[0], float(rt_pos_chk[2]) - before_retry[2])
                    if (isinstance(rt_pos_chk, (list, tuple)) and len(rt_pos_chk) >= 3)
                    else 0.0
                )
                if moved_rt_xz < 0.35:
                    # 兜底疾跑遇封闭 1×1 石坑或隐形边界零位移回弹：先检测是否四面被方块封堵可速破 1 格脱坑，
                    # 否则记录受阻角并立即反半球脱墙
                    breach_rt = (
                        _find_dry_pocket_breach_cell(ex, st_rt_chk, state, cache, dim, away_dir=(ux, uz))
                        if not in_w_retry
                        else None
                    )
                    if breach_rt is not None:
                        ok_br_rt = yield from _dig_breach_cell(ex, state, cache, dim, breach_rt)
                        if ok_br_rt:
                            tried_yaws.clear()
                            setattr(state, "_escape_blocked_yaws", None)
                            br_yaw = math.atan2(-((breach_rt[0] + 0.5) - px), -((breach_rt[2] + 0.5) - pz))
                            yield from _control_step(
                                ex, forward=True, sprint=True, jump=True, yaw=br_yaw, ms=700,
                            )
                    else:
                        tried_yaws.append(safe_retry_yaw)
                        _record_blocked_yaw(state, dim, px, pz, safe_retry_yaw)
                        pivot_yaw = _pick_alternate_escape_yaw(
                            ex, px, py, pz, ux, uz, cache, dim,
                            tried_yaws=tried_yaws, prefer_opposite=True,
                        )
                        safe_pivot = _pick_cliff_safe_yaw(
                            ex, px, py, pz, pivot_yaw, cache, dim,
                            avoid_water=not in_w_retry,
                            tried_yaws=tried_yaws,
                            hostile_dir=(-ux, -uz) if h_pos is not None else None,
                        )
                        if safe_pivot is not None:
                            piv_jump = _needs_step_jump(ex, px, py, pz, safe_pivot, cache, dim)
                            ok_piv, _ = yield from _control_step(
                                ex, forward=True, sprint=True, jump=piv_jump, yaw=safe_pivot, ms=700,
                            )
                            if h_name in _RANGED_HOSTILES:
                                pivot_pos = _refresh_status(ex, state).get("pos")
                                note_ranged_control(ok_piv, _valid_vec3(rt_pos_chk) or before_retry, pivot_pos)
            # 无盾遭远程弓箭/三叉戟追射（骷髅仇恨/射程 16~20 格）：若首段兜底疾跑通畅（>=2m）但敌怪仍在 18m 内且无掩体遮挡，
            # 顺势补第二段 800ms 疾跑跳一次性拉断 16m 仇恨链，避免停在 14.8m 空地 4s 后再挨箭
            if ok_rt and is_ranged and not has_shield:
                st_rt2 = _refresh_status(ex, state)
                if st_rt2.get("alive") is False:
                    return False
                rt2_pos = st_rt2.get("pos")
                rt2_nh = st_rt2.get("nearest_hostile") or {}
                rt2_d = rt2_nh.get("dist") if isinstance(rt2_nh, dict) else None
                if (
                    isinstance(rt2_pos, (list, tuple))
                    and len(rt2_pos) >= 3
                    and math.dist(before_retry, (float(rt2_pos[0]), float(rt2_pos[1]), float(rt2_pos[2]))) >= 2.0
                    and isinstance(rt2_d, (int, float))
                    and not isinstance(rt2_d, bool)
                    and float(rt2_d) < 18.0
                ):
                    px2, py2, pz2 = float(rt2_pos[0]), float(rt2_pos[1]), float(rt2_pos[2])
                    in_w2 = bool(st_rt2.get("in_water") or st_rt2.get("submerged"))
                    ux2, uz2, hpos2 = _resolve_flee_vector(
                        ex, px2, py2, pz2, rt2_nh, cache, dim, state=state,
                        avoid_water=not in_w2, in_water=in_w2,
                    )
                    if not (hpos2 is not None and _is_ranged_los_blocked(ex, px2, py2, pz2, hpos2, cache, dim)):
                        yaw2 = (
                            _pick_alternate_escape_yaw(ex, px2, py2, pz2, ux2, uz2, cache, dim, tried_yaws=tried_yaws)
                            if _is_yaw_wall_blocked(ex, px2, py2, pz2, ux2, uz2, cache, dim)
                            else math.atan2(-ux2, -uz2)
                        )
                        safe_yaw2 = _pick_cliff_safe_yaw(ex, px2, py2, pz2, yaw2, cache, dim, avoid_water=not in_w2)
                        if safe_yaw2 is not None:
                            yield from _control_step(ex, forward=True, sprint=True, jump=True, yaw=safe_yaw2, ms=800)
        elif has_shield:
            # 四周有悬崖/岩浆无法疾跑且寻路失败：持盾面向敌群最优方向短暂格挡保命
            shield_up = _set_shield(ex, state, True)
            try:
                _look_at_hostile(ex, h_pos, shield_yaw, prefer_yaw=True)
                yield from _control_step(ex, back=True, yaw=shield_yaw, ms=450)
            finally:
                if shield_up:
                    _set_shield(ex, state, False)

        st_after = _refresh_status(ex, state)
    if st_after.get("alive") is False:
        return False
    after_hostile = st_after.get("nearest_hostile") or {}
    if long_retreat_moved and isinstance(after_hostile, dict) and after_hostile:
        after_d = after_hostile.get("dist")
        after_pos_now = st_after.get("pos")
        after_hpos = after_hostile.get("pos")
        if (isinstance(after_pos_now, (list, tuple)) and len(after_pos_now) >= 3
                and isinstance(after_hpos, (list, tuple)) and len(after_hpos) >= 3):
            actual_d = math.dist(after_pos_now[:3], after_hpos[:3])
        elif isinstance(after_d, (int, float)) and not isinstance(after_d, bool):
            actual_d = float(after_d)
        else:
            actual_d = 99.0
        if actual_d < 5.5:
            # move_to 寻路禁疾跑，若结束时高速敌怪仍紧贴 <5.5 格，重算实时敌群方向后补一次防跳崖疾跑跳拉脱
            ap = after_pos_now if (isinstance(after_pos_now, (list, tuple)) and len(after_pos_now) >= 3) else [px, py, pz]
            f_ux, f_uz, _ = _resolve_flee_vector(ex, float(ap[0]), float(ap[1]), float(ap[2]), after_hostile, cache, dim, state=state)
            follow_away_yaw = math.atan2(-f_ux, -f_uz)
            safe_follow_yaw = _pick_cliff_safe_yaw(ex, float(ap[0]), float(ap[1]), float(ap[2]), follow_away_yaw, cache, dim)
            if safe_follow_yaw is not None:
                yield from _control_step(ex, forward=True, sprint=True, jump=True, yaw=safe_follow_yaw, ms=900)
            st_after = _refresh_status(ex, state)
            after_hostile = st_after.get("nearest_hostile") or {}
    if not after_hostile:
        return True
    after_name = bare(after_hostile.get("name")).strip().lower()
    safe_dist = creeper_flee_clearance(state) if after_name == "creeper" else effective_hostile_flee_dist(state, after_name)
    after_dist = after_hostile.get("dist")
    if (isinstance(after_dist, (int, float)) and not isinstance(after_dist, bool)
            and after_dist >= safe_dist and retreat_progress_ok(st_after)):
        return True
    after_pos = _valid_vec3(st_after.get("pos"))
    stalled = after_pos is not None and math.hypot(
        after_pos[0] - start_pos[0], after_pos[2] - start_pos[2],
    ) < FLEE_MIN_HORIZONTAL_PROGRESS
    if (not is_ranged and short_range_flee_confirmed(start_pos, h_dist_raw, st_after, min_moved=1.5)
            and retreat_progress_ok(st_after)):
        return True
    if (not stalled and after_pos is not None and math.dist(start_pos, after_pos) >= 1.5
            and retreat_progress_ok(st_after)):
        if isinstance(h_pos, (list, tuple)) and len(h_pos) >= 3:
            return math.dist(after_pos, h_pos[:3]) > math.dist(start_pos, h_pos[:3]) + 0.5
        return True
    if move_error == "path_not_found" and h_name in _RANGED_HOSTILES and h_dist >= 4.5 and ranged_stalls >= 2:
        return (yield from _try_recover_ranged_pit(ex, state, st_after, cache, dim))
    if stalled:
        card_hit("C-294", "敌怪仍在，退路尝试耗尽且未产生 0.35m 水平位移")
    return False


_WALL_FLOORS = SOLID_SUPPORT | {"bedrock", "obsidian", "netherrack", "blackstone", "basalt"}
_WALL_CUTTABLE = SOLID_SUPPORT | {"gravel", "sand", "red_sand"}
_FALLING_ROOF = {"sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel",
                 "anvil", "chipped_anvil", "damaged_anvil", "pointed_dripstone"}
_WALL_UNSAFE = _FLUID_OR_FIRE | {"void_air", "powder_snow"}
_WALL_STALE_QUIET_S = 10.0


def _wall_stance(st: dict) -> tuple[float, float, float] | None:
    if (not st.get("ready") or not st.get("alive", True)
            or any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle"))):
        return None
    return _valid_vec3(st.get("pos"))


def _wall_columns(start: Sequence[float], end: Sequence[float],
                  w: float = _OBSERVED_HALF_WIDTH) -> Iterator[tuple[int, int]]:
    # Only used for a short one-column transition; a bounding rectangle safely overapproximates the sweep.
    for x in range(math.floor(min(start[0], end[0]) - w), math.floor(max(start[0], end[0]) + w) + 1):
        for z in range(math.floor(min(start[2], end[2]) - w), math.floor(max(start[2], end[2]) + w) + 1):
            yield x, z


def _wall_body(pos: tuple[float, float, float], w: float = _OBSERVED_HALF_WIDTH) -> tuple[Cell, ...]:
    y = pos[1]
    return tuple((x, h, z) for x, z in _wall_columns(pos, pos, w)
                 for h in range(math.floor(y), math.ceil(y + nav.PLAYER_HEIGHT + 0.05)))


def _wall_name(block: dict) -> str:
    name = bare(block.get("name"))
    return "" if name in ("unknown", OCCLUDED) or _is_water_cell(block) else name


def _wall_supported(pos: tuple[float, float, float], blocks: dict[Cell, dict]) -> bool:
    x, y, z = pos
    fy = round(y)
    if abs(y - fy) > 0.05:
        return False  # No inferred collision geometry for slabs or fractional stances.
    # Require some support even at the edges of /status's rounding uncertainty.
    return any(
        _wall_name(blocks[bx, fy - 1, bz]) in _WALL_FLOORS
        and bx - 0.25 < x < bx + 1.25 and bz - 0.25 < z < bz + 1.25
        for bx, bz in _wall_columns(pos, pos)
    )


def _wall_observe(
    ex: "Executor", pos: tuple[float, float, float], names: Mapping[Cell, str] | None = None,
) -> tuple[tuple[Cell, ...], dict[Cell, dict]]:
    body = _wall_body(pos)
    floors = [(x, round(pos[1]) - 1, z) for x, z in _wall_columns(pos, pos)]
    return body, terrain_blocks(ex.client, [*floors, *body], reason="窒息足下支撑与碰撞箱净空",
                                names=names, force=True, need_props=_wet_or_snow_props, opaque=False)


def _wall_clear(pos: tuple[float, float, float], body: Sequence[Cell], blocks: dict[Cell, dict]) -> bool:
    return _wall_supported(pos, blocks) and all(_wall_name(blocks[cell]) in _COVERED_AIR for cell in body)


def _confirm_wall_clear(ex: "Executor", state: "State", hit: "InWallHurt") -> bool:
    while delay := state.in_wall_quiet_remaining(hit):
        time.sleep(min(delay, 0.15))
        state.drain(ex.client)
        if state.get_in_wall() is not hit:
            return False
    st = _refresh_status(ex, state)
    pos = _wall_stance(st)
    if pos is None or st.get("on_ground") is not True or state.get_in_wall() is not hit:
        return False
    body, blocks = _wall_observe(ex, pos)
    if not _wall_clear(pos, body, blocks):
        return False
    state.drain(ex.client)
    if not state.clear_in_wall(hit, pos):
        return False
    card_hit("C-195", "新鲜站位净空且无新 in_wall，解除锁存")
    card_hit("C-202", "确认落地净空且无新增窒息，解除锁存")
    ex.log(f"  [safety] 窒息解除: first_hurt_seq={hit.first_seq} hurt_seq={hit.seq} pos={pos}")
    return True


def review_in_wall_retry(client, state: "State", hit: "InWallHurt") -> bool | None:
    """True: freshly confirmed collision. False: cleared. None: wait for proof or new hurt."""
    st = state.snapshot()
    pos = _wall_stance(st)
    if client is None or pos is None or st.get("on_ground") is not True:
        return None
    # The outer 0.05m rounding band is appropriate for authorizing a move,
    # but an adjacent block in that band alone is not evidence of suffocation.
    cells = _wall_body(pos, w=0.25)  # 0.3m half-width minus §3.1 rounding margin
    try:
        blocks = terrain_blocks(client, cells, reason="窒息重复派发前复核头脚净空",
                                dimension=st.get("dimension"), force=True,
                                need_props=_wet_or_snow_props, opaque=False)
        clear = True
        for cell in cells:
            name = _wall_name(blocks.get(cell, {}))
            info = BLOCK_TABLE.get(name)
            if name in _WALL_FLOORS or name in _WALL_CUTTABLE or (
                info is not None and info.collision == "block" and not info.dynamic_state
            ):
                if state.get_in_wall() is hit and _wall_stance(state.snapshot()) == pos:
                    return True
                return None
            clear &= (
                name in _COVERED_AIR or (
                    name not in _WALL_UNSAFE and info is not None
                    and info.collision == "empty" and not info.fluid and not info.danger
                )
            )
        if not clear or not state.in_wall_health_quiet(_WALL_STALE_QUIET_S):
            return None
        state.refresh_status(client, max_age_s=0, force_network=True)
        state.drain(client)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return None  # Missing position, terrain or events cannot prove clearance.
    if state.clear_in_wall(hit, pos, quiet_hp_s=_WALL_STALE_QUIET_S):
        card_hit("C-1148", f"伤害安静 10 秒且实测头脚非实心，清除旧窒息 seq={hit.seq}")
        return False
    return None


def _wall_retreat(ex: "Executor", pos: tuple[float, float, float], target: Cell,
                  blocks: dict[Cell, dict], names: Mapping[Cell, str]) -> dict | None:
    sx, sy, sz = block_cell(pos)
    tx, ty, tz = target
    height = ty - sy
    dx_col, dz_col = tx - sx, tz - sz
    if abs(dx_col) + abs(dz_col) != 1 or abs(height) > 1:
        return None
    end = (tx + 0.5, ty, tz + 0.5)
    dx, dz = end[0] - pos[0], end[2] - pos[2]
    # Descend without jumping or sprinting. Use the same 200ms / 1.15-block
    # runout bound as control_step_to, measured from takeoff, not beyond the tread.
    if height == -1:
        length = math.hypot(dx, dz)
        scale = max(1.0, 1.15 / length)
        end = (pos[0] + dx * scale, ty, pos[2] + dz * scale)
    floors = {(tx, ty - 1, tz)}
    clear = set()
    occupied_columns = set(_wall_columns(pos, pos))
    for x, z in _wall_columns(pos, end):
        if (x, z) == (sx, sz):
            if height == 1:
                floors.add((x, sy - 1, z))
                clear.update(((x, sy + 2, z), (x, sy + 3, z)))
            continue  # Existing intersection is what we are trying to leave.
        if (x, z) == (tx, tz):
            clear.update((x, y, z) for y in range(ty, max(ty + 2, sy + (4 if height == 1 else 2))))
        elif (x, z) in occupied_columns and (x - sx, z - sz) == (-dx_col, -dz_col):
            continue  # Leave an already intersecting rear wall; never enter a new side column.
        elif height == -1 and (x - tx, z - tz) == (dx_col, dz_col):
            floors.add((x, ty - 1, z))
            clear.update((x, y, z) for y in range(ty, sy + 2))
        else:
            return None  # Do not cross an unverified side column.
    blocks.update(terrain_blocks(
        ex.client, sorted((floors | clear) - blocks.keys()), names=names,
        reason="窒息候选短退的支撑与净空", force=True, need_props=_wet_or_snow_props, opaque=False,
    ))
    if (any(_wall_name(blocks[cell]) not in _WALL_FLOORS for cell in floors)
            or any(_wall_name(blocks[cell]) not in _COVERED_AIR for cell in clear)):
        return None
    return dict(forward=True, sneak=height != -1, jump=height == 1,
                yaw=math.atan2(-dx, -dz), ms=700 if height == 0 else (375 if height == 1 else 200))


def _wall_slide_on_tread(pos: tuple[float, float, float], source: Cell, target: Cell,
                         keys: dict, body: Sequence[Cell], blocks: dict[Cell, dict]) -> dict | None:
    """The center reached the tread, but the trailing shoulder still overlaps the old column."""
    x, y, z = pos
    yaw = keys["yaw"]
    end = (x - 0.35 * math.sin(yaw), y, z - 0.35 * math.cos(yaw))
    if (_wall_name(blocks[target[0], target[1] - 1, target[2]]) not in _WALL_FLOORS
            or any(col not in (source[::2], target[::2]) for col in _wall_columns(pos, end))
            or any(_wall_name(blocks[cell]) not in _COVERED_AIR and cell[::2] != source[::2]
                   for cell in body)):
        return None
    return dict(forward=True, sneak=True, jump=False, yaw=yaw, ms=200)


def _wall_cut(ex: "Executor", state: "State", st: dict, pos: tuple[float, float, float],
              footings: Sequence[Cell], body: Sequence[Cell], blocks: dict[Cell, dict],
              names: Mapping[Cell, str]) -> Cell | None:
    blockers = [cell for cell in body if _wall_name(blocks[cell]) not in _COVERED_AIR]
    if len(blockers) != 1:
        return None
    target = blockers[0]
    bx, by, bz = target
    block = blocks[target]
    x, y, z = pos
    # Do not treat the rounding margin as actual overlap, or a ray beginning
    # inside the target (eye in a solid voxel) as an exposed face.
    if (abs(bx + 0.5 - x) >= 0.75 or abs(bz + 0.5 - z) >= 0.75
            or not y <= by < y + (1.45 if st.get("sneaking") else 1.75)
            or block_cell(eye_pos(st)) == target or is_protected_cell(target)
            or (bx, by + 1, bz) in footings
            or _wall_name(block) not in _WALL_CUTTABLE):
        return None
    if "diggable" not in block and target in names:
        # §3.4.1 has no live diggability or tool verdict.
        block = terrain_blocks(ex.client, (target,), names={}, reason="窒息破拆实时工具判定",
                               force=True, opaque=False).get(target, {})
    if (_wall_name(block) not in _WALL_CUTTABLE
            or block.get("diggable") is not True or block.get("harvest_tool_ok") is not True):
        return None
    blocks[target] = block
    above = (bx, by + 1, bz)
    shelter = state.get_sealed_shelter() or {}
    if bare(st.get("dimension") or "overworld") == shelter.get("dim", "overworld"):
        seals = (shelter.get("cap"), *((shelter.get("exit_plan") or {}).get("seal_cells") or ()))
        if any(target == tuple(cell) for cell in seals if cell):
            return None
    neighbors = [above, (bx, by - 1, bz), *((bx + dx, by, bz + dz) for dx, dz in _CARDINALS)]
    blocks.update(terrain_blocks(
        ex.client, (c for c in neighbors if c not in blocks), reason="窒息破拆相邻流体与坠落危险",
        names=names, force=True, need_props=_wet_or_snow_props, opaque=False,
    ))
    if (_wall_name(blocks[above]) in _FALLING_ROOF
            or any(not (name := _wall_name(blocks[c])) or name in _WALL_UNSAFE
                   for c in neighbors)):
        return None
    return target if can_reach_block(ex, st, target, reach=2.0, reject_waterlogged=True,
                                     passable=_COVERED_AIR, face_fallback=False, cache=blocks) else None


def _escape_in_wall(ex: "Executor", state: "State") -> Generator[dict, None, bool]:
    hit = state.get_in_wall()
    if hit is None:
        return False
    state.note_in_wall_attempt(hit)
    st = _refresh_status(ex, state)
    pos = _wall_stance(st)
    current = state.get_in_wall()
    if pos is None or st.get("on_ground") is not True or current is None or current.episode != hit.episode:
        return False
    hit = current
    state.note_in_wall_attempt(hit)

    def recheck():
        latest = _refresh_status(ex, state)
        current = state.get_in_wall()
        if (current is None or current.episode != hit.episode or _wall_stance(latest) != pos
                or latest.get("on_ground") is not True):
            return None, latest
        return current, latest

    sx, sy, sz = block_cell(pos)

    def wall_evidence() -> dict[Cell, str]:
        sx, sy, sz = block_cell(pos)
        # Include the short retreat's runout and every possible blocker neighbor.
        return section_names(
            ex.client, ((sx + dx, sy + h, sz + dz) for dx in range(-2, 3) for dz in range(-2, 3)
                        for h in range(-2, 4)),
            dimension=str(st.get("dimension") or "overworld"), reason="窒息站位、短退与破拆邻格", force=True,
        )

    names = wall_evidence()
    body, blocks = _wall_observe(ex, pos, names)
    if _wall_clear(pos, body, blocks):
        if _confirm_wall_clear(ex, state, hit):
            return True
        # Damage can persist through a transiently open voxel view. A newer
        # event at the same stance calls for a verified step, not another wait.
        current, st = recheck()
        if current is None or current is hit:
            return False
        hit = current
        state.note_in_wall_attempt(hit)
        names = wall_evidence()
        body, blocks = _wall_observe(ex, pos, names)
    if not _wall_supported(pos, blocks) or any(
        not (name := _wall_name(blocks[cell])) or name in _WALL_UNSAFE for cell in body
    ):
        return (state.in_wall_health_quiet(_WALL_STALE_QUIET_S)
                and review_in_wall_retry(ex.client, state, hit) is False)

    footings = state.recent_dry_footings()
    retreated = False
    if nav_control.available(ex):
        # Prefer the most recent other tread. Without usable history, try newly
        # observed same-level or one-block-down exits, never an exploratory jump.
        side_cells = ((sx + dx, sy + height, sz + dz) for height in (0, -1) for dx, dz in _CARDINALS)
        for target in dict.fromkeys((*footings, *side_cells)):
            if (keys := _wall_retreat(ex, pos, target, blocks, names)) is None:
                continue
            current, latest = recheck()
            if current is None or (keys["sneak"] is False and (latest.get("speed") or 0) > 0.8):
                return False
            state.note_in_wall_attempt(current)
            if target in footings:
                reason = "in_wall_retreat"
                card_hit("C-195", "窒息时短控退往已观测且重新验证的干燥落脚格")
                card_hit("C-202", "窒息短退到已复测的前一阶")
            else:
                reason = "in_wall_side_step"
                card_hit("C-202", "窒息短步走实测安全侧格")
            source = (sx, sy, sz)
            for pulse in range(2):
                ok, _ = yield from _control_step(ex, **keys, record_extra={
                    "reason": reason if pulse == 0 else "in_wall_slide",
                    "hurt_seq": current.seq, "first_hurt_seq": current.first_seq,
                    "start_pos": pos, "target": target,
                })
                retreated = True
                if _confirm_wall_clear(ex, state, current):
                    return True

                # The receipt may report motion without AABB clearance. Both
                # continuation and cutting must use the resulting stance.
                st = _refresh_status(ex, state)
                current = state.get_in_wall()
                pos = _wall_stance(st)
                if (current is None or current.episode != hit.episode or pos is None
                        or st.get("on_ground") is not True):
                    return False
                hit = current
                names = wall_evidence()
                body, blocks = _wall_observe(ex, pos, names)
                if not _wall_supported(pos, blocks) or any(
                    not (name := _wall_name(blocks[cell])) or name in _WALL_UNSAFE for cell in body
                ):
                    return False
                if all(_wall_name(blocks[cell]) in _COVERED_AIR for cell in body):
                    return False  # A new hurt may have invalidated confirmation, not the geometry.
                if pulse or not ok:
                    break

                cell = block_cell(pos)
                if cell == target:
                    keys = _wall_slide_on_tread(pos, source, target, keys, body, blocks)
                elif cell == source:
                    keys = _wall_retreat(ex, pos, target, blocks, names)
                    if keys is not None and source[1] == target[1]:
                        keys["ms"] = 250
                else:
                    keys = None
                if keys is None:
                    break
                current, latest = recheck()
                if current is None or (not keys["sneak"] and (latest.get("speed") or 0) > 0.8):
                    return False
                state.note_in_wall_attempt(current)
                card_hit("C-1225", "首段短退后仍与墙重叠，沿实测退路补一段短控")
            break
    target = _wall_cut(ex, state, st, pos, footings, body, blocks, names)
    if target is None:
        return (state.in_wall_health_quiet(_WALL_STALE_QUIET_S)
                and review_in_wall_retry(ex.client, state, hit) is False)
    current, latest = recheck()
    if (current is None or latest.get("held") != st.get("held") or latest.get("sneaking") != st.get("sneaking")
            or not state.claim_in_wall_cut(current)):
        return False
    state.note_in_wall_attempt(current)
    if retreated:
        card_hit("C-1225", "短退未解除窒息，从最新落脚点补挖已核验的占墙格")
    card_hit("C-195", "没有安全退路，原地仅挖一格已实证的非承重阻塞")
    card_hit("C-202", "无安全退路，仅执行一次原地窒息清障")
    yield from _exec_step(
        "dig", lambda: ex.dig(list(target), collect=False, stop_on=("death",), retries=0),
        pos=list(target), reason="in_wall_obstruction", hurt_seq=current.seq, first_hurt_seq=current.first_seq,
    )
    return _confirm_wall_clear(ex, state, current)


def _surface_deep_ocean(ex: "Executor", state: "State") -> Generator[dict, None, bool]:
    if state.terrain_view is None or not nav_control.available(ex):
        return False
    scope = state.world_scope()
    st = _refresh_status(ex, state)
    for _ in range(10):
        if (scope[0] != "overworld" or state.world_scope() != scope or st.get("ready") is not True
                or st.get("alive") is False or st.get("in_lava") or not st.get("submerged")
                or (pos := _valid_vec3(st.get("pos"))) is None
                or (keys := deep_ocean_surface_keys(state.terrain_view, pos)) is None):
            return False
        if keys.get("forward"):
            card_hit("C-515", "应急上浮先沿已验证的深水通道横移出顶板")
        ok, _ = yield from _control_step(ex, **keys)
        st = _refresh_status(ex, state)
        if st.get("submerged") is False and st.get("alive") is not False and state.world_scope() == scope:
            return True
        after = _valid_vec3(st.get("pos"))
        if not ok or after is None:
            return False
        progress = math.hypot(after[0] - pos[0], after[2] - pos[2]) if keys.get("forward") else after[1] - pos[1]
        if progress < 0.08:
            return False
    return False


def escape_hazard_step(
    ex: "Executor", state: "State", intent: str, *, landing_recovery: bool = False,
    night_surface: bool = False,
) -> Generator[dict, None, bool]:
    """按安全意图分派单轮应急脱困流程（遭遇敌怪时先评估双方战力与躲避可行性，决定反杀或规避）。"""
    if intent == "in_wall":
        return (yield from _escape_in_wall(ex, state))
    if intent == "surface" and state.get_in_wall() is None:
        from .safety_escape import _read_head_cell, surface_escape_required

        st = state.snapshot()

        @memoize
        def read(cell):
            return _read_head_cell(ex.client, cell)

        if (open_water_surface_cooling(state, st, read_block=read)
                and (st.get("submerged") or not surface_escape_required(st, read))):
            card_hit("C-852", "海面登岸退避只试近岸，不为波浪原地上浮")
            return (yield from escape_water_to_shore(
                ex, state, max_steps=3, stop_at_open_water=True, night_surface=night_surface, shore_only=True,
            ))
    surfaced_from_below = (
        intent == "surface" and state.st.get("submerged") is True and (yield from _surface_deep_ocean(ex, state))
    )
    if surfaced_from_below:
        st = state.snapshot()
        if (state.get_in_wall() is None and open_water_surface_cooling(state, st) and _breathing_at_surface(ex, st)
                and (pos := _valid_vec3(st.get("pos"))) is not None):
            search = _open_water_search(state)
            count, origin = _note_cooling_resurface(search, pos)
            yield rec("cooling_resurface", count=count)
            if state.world_scope() != search.scope:
                return False
            if count == 1:
                card_hit("C-730", "物理上浮仍立即执行，恢复呼吸后不重跑冷却中的登岸")
                return True
            card_hit("C-913", "同处反复上浮，恢复有界登岸或核验水道短游")
            return (yield from escape_water_to_shore(
                ex, state, max_steps=3, stop_at_open_water=True, night_surface=night_surface,
                cooling_resurface_from=origin,
            ))
        if st.get("in_water") is False and st.get("on_ground") is False:
            card_hit("C-566", "上浮短暂离水但尚未落地，复查是否回沉")
        if st.get("in_water") or st.get("on_ground") is not True:
            card_hit("C-543", "深水上浮后未确认脱水，接续登岸")
    if intent in ("surface", "escape_water"):
        return (yield from escape_water_to_shore(
            ex, state, stop_at_open_water=intent == "surface", night_surface=night_surface,
            surfaced_from_below=surfaced_from_below,
        ))
    if intent in ("douse", "escape_lava"):
        return (yield from _douse_or_escape_lava(ex, state))
    if intent in ("flee", "fight"):
        st = _refresh_status(ex, state)
        if tunnel_hostile_isolated(state, st, ex.client):
            card_hit("C-633", "已复核双格封道仍隔开同一敌怪，跳过战斗与掘壁撤离")
            yield rec("hold_tunnel_seal")
            return True
        if intent == "fight":
            from .combat_eval import counterattack_equipped

            scope = state.world_scope(), state.connection_epoch
            if (yield from counterattack_equipped(ex, state)):
                yield rec("counterattack_cleared")
                return True
            st = state.snapshot()
            if (scope != (state.world_scope(), state.connection_epoch)
                    or st.get("alive") is False or state.get_in_wall() is not None
                    or state.has_contact_fire(st) or st.get("in_lava") or st.get("submerged")):
                return False  # Hand newly emerged physical hazards back to the safety dispatcher.
        elif safety_proximity_hostile(state, st, filter_neutral=False):
            from .combat_eval import counterattack_hostile, decide_combat_or_flee

            decision = decide_combat_or_flee(ex, state)
            if decision.action == "fight":
                if (yield from counterattack_hostile(ex, state, decision)):
                    return True
        return (yield from _flee_hostile(ex, state, landing_recovery=landing_recovery))
    return False
