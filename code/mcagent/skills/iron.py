"""铁矿采集与熔炼 L3；窗口协议见 agent-api-spec-dist §4.9。

只依赖当场暴露面观察；燃烧耗时仅作有界等待预算，不当作成功判据。
"""
from __future__ import annotations

import math
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
from itertools import chain, pairwise, takewhile
from typing import TYPE_CHECKING, Callable, Collection, Generator, Iterator, Optional, Sequence
from weakref import WeakKeyDictionary

from mcagent.cardhit import card_hit

from ..client import ApiError, _is_falling_block
from ..runtime import EnvBlocked, Replan, has_equipped_armor
from .action_cell_backoff import attempt_cell_action, cell_action_blocked
from .base import Param, Skill, _COOLDOWN, failure, rec
from .batch_dig import FAST_DIG_REACH
from .block_table import BLOCK_TABLE
from .brake_remedies import owns_station
from .camp_plan import empty_slot_count, full_without_pickup_stack
from .copper_furnace import (
    COPPER_BATCH, burn_capacity, give_iron_priority, known_burn_fuel, reuse_iron_furnace_for_copper,
)
from .copper_mining import COPPER_DIG_BUDGET, COPPER_ORE_FAMILY, collect_bonus_copper
from .declutter import DropUnconfirmed, drop_junk_in_place
from .diamond_site import DIAMOND_ORES
from .field import (
    DropPickupUnconfirmed, LocalMoveMiss, _drop_name, _grounded, collect_drops, move_local, scan_entities,
    settle_local_status,
)
from .furnace import collect_furnace, furnace_slots_empty, load_furnace, reclaim_empty_furnace
from .furnace_lease import (
    EXTENDED_FUEL_BURNS, IRON_LEASE_PICKUP_LEAD_S, IRON_LEASE_RADIUS, IRON_LEASE_RETRY_RADIUS,
    FurnaceLease, IronWindowDeferred, SMELTING_STATIONS,
    checked_smelting_station, collect_leased, lease_book_for, load_and_lease, smelt_seconds_per_item,
    view_iron_lease, window_open_timeout,
)
from .gravel import GravelSweep
from .iron_gear import next_early_iron_gear
from .iron_lava import try_fill_mine_lava
from .iron_memo import (
    MEMO_IRON_RANGE, approach_memo_iron, memo_iron_targets, nearest_memo_iron, short_memo_iron,
)
from .iron_trip import (
    MIN_EXIT_USES, SHALLOW_TRIP_DEPTH, SURFACE_RETRY_Y, _gear_bill, _local_station, check_trip_worksite,
    craft_trip_gear, dry_trip_status, refresh_worksite, trip_furnace, trip_picks,
)
from .items import (
    AIR, NAV_FAIL_CODES, PICKAXE_ORDER, PLACEABLE_BLOCKS, STONE_OR_BETTER_PICKS,
    bare, best_pickaxe, stack_remaining_durability,
)
from .mine_water import prepare_mine_water
from .mine_return import (
    IronMineRouteMiss, MineTrailResume, _dry_reentry_cells, _reference_surface_y, _stair_edge, checkpoint_iron_route,
    continuing_dry_descent, has_open_mine_ceiling, iron_reentry_stance_safe, is_in_known_mine,
    is_underground_in_mine, record_mine_trail, recorded_mine_waypoints, recorded_workings, redirect_directions,
    resume_iron_mine_trail, return_to_surface_from_mine,
)
from .mine_return import _entry_cooling as trail_entry_cooling
from .mine_shaft import (
    BranchProgress,
    DEEP_SHAFT_MAX_Y, DEEP_SHAFT_MIN_DROP, DESCENT_SIDE_ORES,
    branch_mine_level, column_has_water, column_touches_natural_cave,
    cool_shaft_entry, horizontal_step, navigate_to_shaft, plug_or_detour_water, remember_shaft_descent, saved_shaft_route,
    shaft_entry_cooling, shaft_entry_recently_blocked, shaft_waypoints,
    sweep_descent_side_ores,
)
from .mine_shelter import (
    can_seal_mine, mine_enclosed_branch, mine_shelter_at_stance, mine_work_ready, mine_work_scope, seal_mine,
)
from .mining import (
    CARDINALS, CONSERVATION_BLOCKS, MINE_FLUIDS, SOLID_SUPPORT, SURFACE_MINE_COVER, WATER_BLOCKS,
    MineStepRouteCooling, MineStepUnsafe, MiningToolUnavailable,
    _mine_column_cells, dry_footing, low_conservation_pick_budget, matches_fluid, mine_step, prepare_mining_pick,
    restock_conservation_pick, safe_mine_column, try_craft_spare_stone_pick, under_feet,
)
from .mining_terrain import (
    MINING_PROBE_MAX_AGE_S, has_mining_view, mining_block, mining_blocks, mining_name, mining_names, section_mining_blocks,
)
from .nav import (
    NavRouteBlocked, NoObservedWaypoint, SegmentedRouteLimit, UnsafeSegmentedRoute, _hop_cluster, is_hop_cluster_blocked,
    move_segmented, overlaps_player_aabb,
)
from .night_furnace import local_iron_furnaces
from .night_shelter import is_night_pickaxe_window, safe_for_night_work, shelter_at_stance
from .observations import completed_advancements
from .ore_ledger import (
    _walk_edge,
    OrePickupFull, ensure_ore_pickup_space, mine_reachable_ores_and_record, ore_category,
    ore_drift_cooling, query_harvestable_memo_ores, record_ore_observations, retreat_ore_drift, walk_dry_ore_route,
)
from .ore_tunnel import (
    SHORT_IRON_ORES, SHORT_ORE_DY, SHORT_ORE_RADIUS, VISIBLE_SHORT_ORE_RADIUS,
    approach_short_ore, clear_iron_drop_route,
)
from .pick_budget import IRON_PICK_INGOTS, iron_pick_count, iron_pick_replacement_urgent
from .reach_check import _protected, move_or_fallback
from .recipes import craft_recipe, craft_table_cooling
from .registry import register
from .shelter_descent import CoveredMining
from .sightline import (
    API_DIG_EYE_REACH, DIG_EYE_REACH, STATION_EYE_REACH, TEMP_STATION_REACH, block_cell, block_center, can_reach_block,
    eye_pos, eye_to_block_dist,
)
from .supply_route import place_one_cell_bridge
from .survival_food import inventory_food_restore
from .voxel_cache import Cell, has_batch_get_blocks, track_local_mutation, voxel_cache_for
from .windows import _put, window_amount, window_section
from .workstations import TEMP_STATION_PASSABLE, TempStationUnavailable, require_temp_station_clear, temp_station
from .world_memo import CORPSE_LOAD_RADIUS, memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

_IRON_VEIN_ORES = SHORT_IRON_ORES
IRON_ORES = (*_IRON_VEIN_ORES, "raw_iron_block")
IRON_SMELTING_INPUTS = ("raw_iron", *_IRON_VEIN_ORES)
_COAL_ORES = ("coal_ore", "deepslate_coal_ore")
_CHARCOAL_BATCH = "smelt_iron:charcoal"
_IRON_TRIP_SIDE_ORES = DESCENT_SIDE_ORES | DIAMOND_ORES
_BATCH_VEIN_ORES = (*_IRON_VEIN_ORES, *_COAL_ORES)
_VEIN_BATCH_CAP = 12
_VEIN_FLUIDS = MINE_FLUIDS | {"kelp", "kelp_plant", "seagrass", "tall_seagrass"}
_OPTIONAL_ORE_MISSES = frozenset({
    *NAV_FAIL_CODES, "timeout", "out_of_reach", "nothing_to_dig", "undiggable",
    "dig_unconfirmed", "protected_region", "not_loaded", "inventory_full",
})
WOODS = ("oak", "birch", "spruce", "jungle", "acacia", "dark_oak", "cherry", "mangrove", "pale_oak")
_FURNACE_AIR = AIR - {"void_air"}
_MINE_FURNACE_SEARCH_RADIUS = 12
_MINE_FURNACE_SEARCH_DY = 6.0
_LEASE_APPROACH_BUDGET_S = 18.0
_LEASE_MAX_DIRECT_DY = 6.0
_LEASE_APPROACH_TIMEOUTS = frozenset({"timeout", "read_timeout", "move_timeout"})
_BLAST_INPUTS = frozenset({
    "raw_iron", "iron_ore", "deepslate_iron_ore",
    "raw_gold", "gold_ore", "deepslate_gold_ore", "nether_gold_ore",
    "raw_copper", "copper_ore", "deepslate_copper_ore",
    "ancient_debris",
})
_SMOKER_INPUTS = frozenset({
    "beef", "porkchop", "chicken", "mutton", "rabbit",
    "cod", "salmon", "potato", "kelp",
})


def _fuel_units(item: str) -> int:
    return int(round(EXTENDED_FUEL_BURNS[item] * 2))


# 每 2 单位烧 1 件。新兜底排在现有燃料之后，且不替代原木拆板。
_PREFERRED_FUEL_NAMES = (
    "coal", "charcoal", "coal_block", "dried_kelp_block", "blaze_rod",
    *(f"{w}_planks" for w in WOODS),
    "bamboo_planks", "bamboo_mosaic",
)
_RAW_LOG_FUEL_NAMES = (
    "bamboo_block",
    *(f"{w}_log" for w in WOODS),
)
_PREFERRED_FUELS = tuple((name, _fuel_units(name)) for name in _PREFERRED_FUEL_NAMES)
_RAW_LOG_FUELS = tuple((name, _fuel_units(name)) for name in _RAW_LOG_FUEL_NAMES)
BASE_FUELS = _PREFERRED_FUELS + _RAW_LOG_FUELS
_EXTRA_FUELS = tuple((name, _fuel_units(name)) for name in ("stick", "leaf_litter", "lava_bucket"))
_SAPLING_FUELS = tuple((f"{wood}_sapling", 1) for wood in WOODS if wood != "mangrove")
_RETIRED_WOOD_TOOLS = ("wooden_axe", "wooden_shovel", "wooden_sword")
_RETIRED_WOOD_FUELS = tuple((name, 2) for name in _RETIRED_WOOD_TOOLS)
_FALLBACK_FUEL_NAMES = frozenset(_RETIRED_WOOD_TOOLS) | {name for name, _ in _SAPLING_FUELS}
_FUELS_WITHOUT_STONE_PICK = _PREFERRED_FUELS + _EXTRA_FUELS + _RAW_LOG_FUELS + _SAPLING_FUELS
_FUELS_WITH_STONE_PICK = (
    _PREFERRED_FUELS + (("wooden_pickaxe", 2),) + _EXTRA_FUELS + _RAW_LOG_FUELS
    + _RETIRED_WOOD_FUELS + _SAPLING_FUELS
)
RADIUS = 32
MINING_REACH = DIG_EYE_REACH
_ORE_BATCH_REACH = min(MINING_REACH, FAST_DIG_REACH)
PROSPECT_STEPS = 6
PROSPECT_RADIUS = 8
PROSPECT_WIDE_STRIDE = 4
SHALLOW_IRON_Y = 16
_IRON_BRANCH_MAX_Y = SHALLOW_IRON_Y + 3
_IRON_BRANCH_ROUNDS = 3
_IRON_BRANCH_EXHAUSTED_CELLS = 24
MAX_PROSPECT_STEPS = 56
_HIGH_SHAFT_Y = 72
_IRON_BAND_TOP = SHALLOW_IRON_Y + 8
_HIGH_ORE_RADIUS = 30
_FIRST_PICK_INGOTS = 3
LONG_TRIP_COUNT = 12
FIRST_TRIP_BATCH = 4
# Leave 140s of the goal budget for settling the furnace and retreating.
TRIP_MINING_SECONDS = 400.0
_TRIP_CANOPY_RADIUS = 12
_UPGRADE_ORES = ("diamond_ore", "gold_ore", "redstone_ore", "emerald_ore")
_SURFACE_COVER_STEPS = 4  # A snow block under the surface layer can be the fourth tread's roof.
SURFACE_START_TTL_S = 120.0
_IRON_ROUTE_TTL_S = 60.0
_IRON_ROUTE = "smelt_iron_route"
_SURFACE_SUPPORT = SOLID_SUPPORT | {"snow_block"}
_SURFACE_FLOORS = tuple(sorted(_SURFACE_SUPPORT))
_LAVA_BLOCKS = MINE_FLUIDS - WATER_BLOCKS
_NOT_SURFACE_OBSTACLES = AIR | SOLID_SUPPORT | MINE_FLUIDS | {"", "unknown"} | SURFACE_MINE_COVER
MAX_ORE_ROUTE_FAILURES = 3
_CAVE_BREACH_TTL_S = 120.0
_UNSEALED_BLOCKS = AIR | MINE_FLUIDS
ORE_VEIN_RADIUS = 3.5  # 与慢路由失败的矿簇判据一致。
_SURFACE_Y = 58
_IRON_DRIFT_RANGE = 16
_IRON_DRIFT_DY = 4
_IRON_DRIFT_STEPS = 16
_SURFACE_ORE_DY = 14
_SURFACE_CAVE_DROP = 4
_SURFACE_CAVE_RADIUS = 16
_UNDERGROUND_ORE_DY = 20
_SHAFT_WAYPOINT_RADIUS = 16
_ORE_FACES = ((0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
POLL_SECONDS = 2.0  # §4.9: 每次查看都会重新打开炉窗，不用高频轮询。
_SHORE_RADIUS = 12
_SHORE_FLOORS = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS) | {
    "bedrock", "rooted_dirt", "podzol", "mycelium", "moss_block", "sand", "red_sand", "gravel",
    "snow_block", "mud", "packed_mud", "obsidian", "blackstone", "basalt", "nether_bricks", "end_stone",
}
_SHORE_FLOOR_TYPES = tuple(sorted(_SHORE_FLOORS))
_SHORE_WATER = WATER_BLOCKS | {"seagrass", "tall_seagrass", "kelp", "kelp_plant"}
# 矿点与洞簇黑名单跨区块共享，积水与耗尽矿井另记。
_SESSION_EXCLUDED = WeakKeyDictionary()
_FLOODED_CHUNKS = WeakKeyDictionary()
_EXHAUSTED_SHAFTS = WeakKeyDictionary()
_SHALLOW_STARTS: WeakKeyDictionary[object, dict[str, dict[tuple[int, int], float]]] = WeakKeyDictionary()
_TOOL_COOLDOWNS: WeakKeyDictionary[State, tuple[float, dict[str, int]]] = WeakKeyDictionary()
_IRON_EARLY_STALLS: WeakKeyDictionary[State, tuple[tuple[str, int, int], Cell, float]] = WeakKeyDictionary()
_CaveEdges = dict[tuple[Cell, Cell], tuple[Cell, float]]  # (origin, landing) -> (plug cell, expiry)
_CAVE_EDGES: WeakKeyDictionary[State, tuple[tuple[str, int, int], _CaveEdges]] = WeakKeyDictionary()


def reset_iron_memo() -> None:
    _SESSION_EXCLUDED.clear()
    _FLOODED_CHUNKS.clear()
    _EXHAUSTED_SHAFTS.clear()
    _SHALLOW_STARTS.clear()
    _CAVE_EDGES.clear()
    _IRON_EARLY_STALLS.clear()


def _candidate_iron_window_stance(st: dict, pos: Sequence[float], *, reach: float = STATION_EYE_REACH) -> bool:
    return (st.get("on_ground") is True
            and not any(st.get(flag) for flag in ("in_water", "in_lava", "in_vehicle", "on_fire"))
            and eye_to_block_dist(st, pos) <= reach)


def _block_furnace_cell(state: "State", op: str, pos: Sequence[float], ttl_s: float) -> None:
    voxel_cache_for(state).mark_unreachable(f"iron_furnace:{op}", pos, dimension=state.world_scope()[0], ttl_s=ttl_s)


def _furnace_cell_blocked(state: "State", op: str, pos: Sequence[float]) -> bool:
    if not (cell_action_blocked(state, op, pos) or voxel_cache_for(state).is_unreachable(
        f"iron_furnace:{op}", pos, dimension=state.world_scope()[0],
    )):
        return False
    card_hit("C-783", f"熔炉作业跳过退避中的 {op} 格 {block_cell(pos)}")
    return True


def _nearby_iron_lease(
    state: "State", *, lead_s: float | None = None, near_departure: bool = False, ex: "Executor | None" = None,
    stationary: bool = False,
) -> FurnaceLease | None:
    from .home_room import active_home

    st = state.snapshot()
    pos = st.get("pos")
    try:
        origin = block_cell(pos)
    except Replan:
        return None
    if near_departure and not _dry_furnace_stance(st):
        return None
    dim = str(st.get("dimension") or "overworld")
    book = lease_book_for(state)
    leases = (book.active_leases(dimension=dim) if lead_s is None
              else book.ready_leases(dimension=dim, lead_s=lead_s))
    room = active_home(state, st) if leases and not near_departure else None
    inside_home = room is not None and room.contains(pos)
    for lease in leases:
        if lease.expected_output != "iron_ingot":
            continue
        at_home = room is not None and lease.pos == room.furnace
        if stationary and ((at_home and not inside_home) or not _candidate_iron_window_stance(st, lease.pos)
                           or (ex is not None and not _verified_iron_window_stance(ex, state, st, lease.pos))):
            continue
        if lead_s is not None and (_furnace_cell_blocked(state, "window_view", lease.pos)
                or (_furnace_cell_blocked(state, "move_to", lease.pos)
                    and (not _candidate_iron_window_stance(st, lease.pos)
                         or (ex is not None and not can_reach_block(ex, st, lease.pos, reach=STATION_EYE_REACH))))):
            continue
        if not near_departure:
            # Chunk simulation is horizontal. Keep the tighter field-furnace limit elsewhere.
            distance = (math.hypot(pos[0] - lease.pos[0], pos[2] - lease.pos[2])
                        if at_home else math.dist(pos, lease.pos))
            if distance > (CORPSE_LOAD_RADIUS if at_home else IRON_LEASE_RADIUS):
                continue
            if lease.pickup_failures and (distance > IRON_LEASE_RETRY_RADIUS
                    or book.iron_approach_deferred(lease.pos, dimension=lease.dimension, origin=origin)):
                card_hit("C-759", "跳过回收失败且仍过远或在路线退避中的铁炉租约")
                continue
            return lease
        # Field furnaces may be at foot or head height, but not on another mining level.
        if (lease.count > 0 and not lease.pickup_failures and abs(origin[1] - lease.pos[1]) <= 1
                and math.dist(pos, block_center(lease.pos)) <= 6.0
                and not book.iron_approach_deferred(lease.pos, dimension=lease.dimension, origin=origin)):
            return lease
    return None


def has_ready_iron_lease(state: "State") -> bool:
    """Whether a nearby iron lease is dispatchable, respecting pickup and open backoffs."""
    return _nearby_iron_lease(state, lead_s=IRON_LEASE_PICKUP_LEAD_S) is not None


def has_active_iron_lease(state: "State") -> bool:
    """Whether a nearby iron lease is active, regardless of pickup readiness."""
    return _nearby_iron_lease(state) is not None


def departure_iron_lease(state: "State", *, max_eta_s: float) -> FurnaceLease | None:
    """Return the near-field batch worth a short departure hold, without probing a route."""
    return _nearby_iron_lease(state, lead_s=max_eta_s, near_departure=True)


def _flooded_chunks_for(client: object, dim: str) -> set[tuple[int, int]]:
    by_dim = _FLOODED_CHUNKS.get(client)
    if by_dim is None:
        by_dim = {}
        _FLOODED_CHUNKS[client] = by_dim
    return by_dim.setdefault(dim, set())


def _exhausted_shafts_for(client: object, dim: str) -> set[tuple[int, int]]:
    by_dim = _EXHAUSTED_SHAFTS.get(client)
    if by_dim is None:
        by_dim = {}
        _EXHAUSTED_SHAFTS[client] = by_dim
    return by_dim.setdefault(dim, set())


def iron_shaft_exhausted(client: object | None, state: State, route: Sequence[Cell]) -> bool:
    dim = state.world_scope()[0]
    by_dim = _EXHAUSTED_SHAFTS.get(client) if client is not None else None
    if not by_dim or not (exhausted := by_dim.get(dim)):
        return False
    x, _, z = block_cell(state.pos)
    return (x // 16, z // 16) in exhausted or any(
        (x // 16, z // 16) in exhausted for x, _, z in (route[0], route[-1])
    )


def _shallow_starts_for(client: object, dim: str) -> dict[tuple[int, int], float]:
    starts = _SHALLOW_STARTS.setdefault(client, {}).setdefault(dim, {})
    now = time.monotonic()
    for column in [column for column, expiry in starts.items() if expiry <= now]:
        del starts[column]
    return starts


def _cave_edges_for(state: State, scope: tuple[str, int, int]) -> _CaveEdges:
    entry = _CAVE_EDGES.get(state)
    if entry is None or entry[0] != scope:
        edges: _CaveEdges = {}
        _CAVE_EDGES[state] = (scope, edges)
        return edges
    edges = entry[1]
    now = time.monotonic()
    for edge in [edge for edge, (_, expires) in edges.items() if expires <= now]:
        del edges[edge]
    return edges


def _sealed_cave_columns(ex: Executor, state: State, edges: _CaveEdges,
                         origin: Cell, columns: Sequence[Cell]) -> set[Cell]:
    if not edges:
        return set()
    now = time.monotonic()
    plugs = {}
    for column in columns:
        edge = (origin, column)
        if (entry := edges.get(edge)) is not None:
            plug, expires = entry
            if expires <= now:
                del edges[edge]
            else:
                plugs[column] = plug
    if not plugs:
        return set()
    names = mining_names(ex, plugs.values(), state=state, max_age_s=MINING_PROBE_MAX_AGE_S)
    sealed = set()
    for column, plug in plugs.items():
        # Missing observations are not evidence that a known plug was removed.
        if names.get(plug) in _UNSEALED_BLOCKS:
            del edges[(origin, column)]
        else:
            sealed.add(column)
    return sealed


def _blocked_prospect_edges(
    state: State, saved_route: Sequence[Cell], blocked_chunks: set[tuple[int, int]],
) -> dict[Cell, set[Cell]]:
    """Do not rediscover the prefix of a recorded descent into a blocked chunk."""
    edges: dict[Cell, set[Cell]] = {}
    if blocked_chunks:
        routes = chain((saved_route,), (list(map(block_cell, route)) for route in recorded_mine_waypoints(state)))
        for route in routes:
            blocked_ahead = False
            for dest, origin in pairwise(reversed(route)):
                blocked_ahead |= (dest[0] // 16, dest[2] // 16) in blocked_chunks
                if blocked_ahead:
                    edges.setdefault(origin, set()).add(dest)
    return edges


def _prospect_columns(
    ex: Executor, cuts: Sequence[Cell], origin: Cell, *, surface: bool = False, stop_on_non_cave: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Rank safe stairs in input order; with early stop, return only the checked prefix."""
    snapshot = None
    if cuts and has_mining_view(ex):
        x, y, z = origin
        # Column envelopes already include all faces of the three cut cells.
        # The cave classifier additionally checks the player's enclosure.
        cells = {cell for cut in cuts for cell in _mine_column_cells(cut)}
        cells.update(((x, y + 2, z), (x, y + 3, z)))
        cells.update((x + dx, y + 1, z + dz) for dx, dz in CARDINALS)
        snapshot = section_mining_blocks(ex, cells, max_age_s=MINING_PROBE_MAX_AGE_S)
        if len(cuts) > 1 and snapshot:
            card_hit("C-532", "探铁选阶共用候选柱和洞口初筛的短窗区块段快照")

    safe, non_cave = [], []
    max_age_s = MINING_PROBE_MAX_AGE_S if snapshot is not None else None
    for i, cut in enumerate(cuts):
        if not safe_mine_column(ex, cut, blocks=snapshot, max_age_s=max_age_s, surface=surface):
            continue
        candidate = list(cut)
        safe.append(candidate)
        if column_touches_natural_cave(ex, candidate, prev_cell=origin, snapshot=snapshot):
            continue
        non_cave.append(candidate)
        if stop_on_non_cave and i + 1 < len(cuts):
            card_hit("C-840", "探铁选中首个安全非洞穴阶梯，跳过其余候选柱精读")
            break
    return safe, non_cave


def _has_surface_obstacle(ex: "Executor", cuts: Sequence[Cell], *, surface: bool) -> bool:
    # Inspect the support/roof/cut cells. A plain drop is not an obstacle.
    names = set(mining_names(ex, [(x, y + dy, z) for x, y, z in cuts for dy in range(-1, 4)]).values())
    if names & _LAVA_BLOCKS:
        return False
    if names - _NOT_SURFACE_OBSTACLES:
        return True
    cover = bool(names & SURFACE_MINE_COVER)
    if surface and cover:
        card_hit("C-741", "不再把地表雪被和地被当作换井口障碍")
    return cover and not surface


def _dry_prospect_start(ex: "Executor", cell: Cell, *, force: bool = False) -> bool:
    x, y, z = cell
    use_view = has_mining_view(ex)
    max_age_s = MINING_PROBE_MAX_AGE_S if use_view else None

    def dry_start(surface: bool) -> bool:
        return dry_footing(
            ex, cell, SOLID_SUPPORT, force=force and not use_view,
            max_age_s=max_age_s, allow_cover=True, surface=surface,
        ) and any(
            safe_mine_column(ex, cut, surface=surface) and not column_has_water(ex, cut)
            for cut in ((x + dx, y - 1, z + dz) for dx, dz in CARDINALS)
        )

    return dry_start(False) or (
        y >= SURFACE_RETRY_Y and dry_start(True) and has_open_mine_ceiling(ex, cell)
    )


def _retry_surface_start(
    ex: "Executor", state: "State", status: dict,
    eligible: Callable[[Cell], bool], attempted: set[tuple[int, int]],
    *, radius: int = PROSPECT_RADIUS,
) -> Generator[dict, None, Cell | None]:
    if len(attempted) >= 2:
        return None
    scope = state.world_scope()
    epoch = ex._preempt_epoch
    dimension = status.get("dimension")

    def dry_status(st: dict) -> bool:
        return (state.world_scope() == scope and st.get("dimension") == dimension
                and st.get("pos") is not None and st.get("on_ground") is True
                and st.get("alive") is not False and st.get("ready") is not False
                and not any(st.get(key) for key in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")))

    if not dry_status(status):
        raise Replan("未确认地表站位安全，停止移动重开探矿")
    origin = current = status["pos"]
    found = ex.client.find_blocks(types=list(_SURFACE_FLOORS), radius=radius, limit=96)
    sites = []
    for block in found.get("blocks") or ():
        pos = block.get("pos")
        name = bare(block.get("name"))
        if (not isinstance(pos, (list, tuple)) or len(pos) != 3
                or any(type(v) is not int for v in pos) or name not in _SURFACE_SUPPORT):
            continue
        x, floor_y, z = pos
        cell = (x, floor_y + 1, z)
        if name == "snow_block" and cell[1] < SURFACE_RETRY_Y:
            continue
        dest = (x + 0.5, float(cell[1]), z + 0.5)
        distance = math.dist(origin, dest)
        if distance <= radius and eligible(cell):
            sites.append((distance, cell, dest, name))
    for _, cell, dest, name in sorted(sites):
        column = (cell[0], cell[2])
        current_column = (math.floor(current[0]), math.floor(current[2]))
        if (column == current_column or column in attempted or not eligible(cell)
                or math.dist(current, dest) > radius or not _dry_prospect_start(ex, cell)):
            continue
        attempted.add(column)
        if name == "snow_block":
            card_hit("C-741", "露出的整块雪经干地复核后作为移位开井候选")
        card_hit("C-113", "浅阶受阻后尝试移位重开")
        try:
            after = yield from move_local(
                ex, state, dest, max_distance=radius, require_move=True, allow_surface_snow=cell[1] >= SURFACE_RETRY_Y,
            )
            if not dry_status(after):
                raise Replan("探矿移位后未确认在同一维度干地落脚")
            landing = after["pos"]
            actual = block_cell(landing)
            landed_column = (actual[0], actual[2])
            if (landed_column != current_column and (landed_column == column or landed_column not in attempted)
                    and eligible(actual) and math.dist(origin, landing) <= radius
                    and _dry_prospect_start(ex, actual, force=True)):
                return actual
            # §4.1 / G-751: a successful range=1 move may stop in an unsuitable neighbor.
            # move_local already checked arrival distance; finish this same route once, precisely.
            if actual != cell and _dry_prospect_start(ex, cell, force=True):
                target = list(dest)
                card_hit("C-113", "粗移停在不合格邻格，精确补位一次")
                receipt = ex.move_to(pos=target, rng=0.4, timeout=15.0, retries=0)
                yield rec("move_to", receipt, pos=target, reason="iron_prospect_surface_align")
                after = settle_local_status(ex, state)
                if (receipt.get("dimension_changed") or receipt.get("interrupted_by") or not dry_status(after)):
                    raise Replan("探矿移位精确落脚中断或未确认安全")
                landing = after["pos"]
                if (block_cell(landing) == cell and math.dist(origin, landing) <= radius
                        and _dry_prospect_start(ex, cell, force=True)):
                    return cell
        except Replan as err:
            code, _ = failure(err)
            # Only route and arrival misses allow another destination; leave interruptions to Safety.
            if _is_ore_preemption(err, code) or (
                not isinstance(err, LocalMoveMiss) and code not in (*NAV_FAIL_CODES, "timeout")
            ):
                raise
            after = state.refresh_status(ex.client, max_age_s=0)
            if _iron_move_stalled_early(err):
                _record_iron_early_stall(ex, state, block_cell(current), cell, after, epoch=epoch, scope=scope)
            if not dry_status(after):
                raise
            yield rec("iron_prospect_route_blocked", pos=list(cell), error_code=code)
        if len(attempted) >= 2:
            break
        current = after["pos"]
    return None


class _OreDropUncollected(Replan):
    """合规挖掘和局部拾取后，仍未确认预期掉落物入包。"""

    def __init__(self, vein: Sequence[Cell], drop: str):
        super().__init__(f"挖掘 {vein[0]} 后背包 {drop} 未确认增加")
        self.vein = vein
        self.drop = drop


class _UnsafeOreBatch(Replan):
    """A safety or world change invalidates the observed mining stance."""


class _OreDigFailed(Replan):
    def __init__(self, pos: list[int], err: Replan):
        super().__init__(str(err))
        self.pos = pos


def _check_ore_context(ex: "Executor", state: "State", epoch: int, scope: tuple[str, int, int]) -> None:
    if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
        raise _UnsafeOreBatch("采矿被安全层抢占")
    if state.world_scope() != scope:
        raise _UnsafeOreBatch("采矿期间死亡或维度变化")


def _check_ore_receipt(result: dict) -> None:
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise _UnsafeOreBatch("采矿动作中断或切换维度")


def _usable_ore_pick(item: dict | None) -> bool:
    return (bool(item) and bare(item.get("name")) in STONE_OR_BETTER_PICKS
            and (not (durability := item.get("durability")) or durability[0] > 0))


def _observed_ore_rows(ex: "Executor", candidates: Sequence[Sequence[int]]) -> list[dict]:
    sections = section_mining_blocks(ex, map(block_cell, candidates), need_props=False)
    return [{"name": mining_name(ex, pos, strict=True, snapshot=sections), "pos": pos} for pos in candidates]


def _batch_footing(status: dict) -> bool:
    return status.get("on_ground") is True and not any(
        status.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")
    )


def _rejoin_prospect_after_restock(ex, state, origin, landing, waypoints, *, scope, epoch, surface):
    status = state.refresh_status(ex.client, max_age_s=0, force_network=True)
    _check_ore_context(ex, state, epoch, scope)
    actual = block_cell(status["pos"]) if status.get("pos") is not None else None
    if actual == origin:
        return
    error = f"探铁补镐后不能从原阶续挖: actual={actual} expected={origin}"
    start = next((i for i in range(len(waypoints) - 2, -1, -1) if block_cell(waypoints[i]) == actual), None)
    if start is None or block_cell(waypoints[-1]) != origin:
        raise Replan(f"{error}；站位不在通往原阶的已走路线上")

    src = tuple(status["pos"])
    for i in range(start + 1, len(waypoints)):
        dest = tuple(waypoints[i])
        target = block_cell(dest)
        if not _stair_edge(block_cell(src), target):
            raise Replan(f"{error}；矿阶不相邻: {block_cell(src)} -> {target}")
        try:
            walked = yield from _walk_edge(
                ex, state, src, dest, dim=scope[0], scope=scope, epoch=epoch,
                reason="iron_restock_rejoin", single_step=True,
            )
        except (ApiError, Replan) as exc:
            raise Replan(f"{error}；返回 {target} 时中断: {exc}") from exc
        if not walked:
            raise Replan(f"{error}；未确认安全到达 {target}")
        src = dest

    status = state.refresh_status(ex.client, max_age_s=0)
    _check_ore_context(ex, state, epoch, scope)
    if (not status.get("pos") or block_cell(status["pos"]) != origin or not _batch_footing(status)
            or not dry_footing(ex, origin, SOLID_SUPPORT, force=True, surface=surface)):
        raise Replan(f"{error}；未确认原阶干燥承重")
    if not safe_mine_column(ex, landing, force=True, surface=surface):
        raise Replan(f"{error}；原开凿列 {tuple(landing)} 不再安全")
    card_hit("C-919", "探铁补镐移位后沿干阶返回原阶并复核下一阶")


def _ore_batch_reach(ex: "Executor", status: dict, cell: Cell, *, cache=None) -> bool:
    # The local bridge uses standing eye height for its automatic approach even when sneaking.
    return (eye_to_block_dist(status, cell, sneaking=False) <= _ORE_BATCH_REACH
            and can_reach_block(ex, status, cell, reach=_ORE_BATCH_REACH, cache=cache))


def _dry_ore_cut(ex: "Executor", state: "State", status: dict, cell: Cell, dim: str, *, force: bool = False) -> bool:
    x, y, z = cell
    cur = status["pos"]
    if y < cur[1] and overlaps_player_aabb(cur, (x, y + 1, z)):
        return False  # An off-center player can stand on more than their foot cell.
    faces = [(x + dx, y + dy, z + dz) for dx, dy, dz in _ORE_FACES]
    blocks = mining_blocks(ex, faces, state=state, dimension=dim, force=force, max_age_s=MINING_PROBE_MAX_AGE_S)
    return (len(blocks) == len(faces)
            and all(bare(block.get("name")) not in ("", "void_air", "occluded")
                    and not matches_fluid(block, _VEIN_FLUIDS) for block in blocks.values())
            and not _is_falling_block(bare(blocks[(x, y + 1, z)].get("name"))))


def _ore_neighbors(a: Cell, b: Cell) -> bool:
    # Keep the existing vein definition, including diagonally touching blocks.
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= 1


def _is_ore_preemption(err: Replan, code: str) -> bool:
    message = str(err)
    return code in ("interrupted", "void_risk") or any(
        marker in message for marker in ("抢占", "void_risk", "interrupted")
    )


def _iron_move_stalled_early(err: BaseException) -> bool:
    cause = err
    while not isinstance(cause, ApiError) and cause.__cause__ is not None:
        cause = cause.__cause__
    return isinstance(cause, ApiError) and cause.code == "stalled" and cause.message == "stalled_early"


def _iron_route_cooling(state: State, target: Sequence[int], dim: str) -> bool:
    return voxel_cache_for(state).is_unreachable(_IRON_ROUTE, _hop_cluster(target), dimension=dim)


def _cool_iron_route(state: State, target: Sequence[int], dim: str) -> None:
    voxel_cache_for(state).mark_unreachable(_IRON_ROUTE, _hop_cluster(target), dimension=dim, ttl_s=_IRON_ROUTE_TTL_S)


def _iron_route_blocked(origin: Cell, target: Sequence[int], message: str) -> EnvBlocked:
    return EnvBlocked(message, missing_predicate="reachable_iron_route", wake_on="chunk_moved",
                      searched_volume=f"起点 {origin} 至目标 {tuple(target)}")


def _record_iron_early_stall(
    ex: Executor, state: State, origin: Cell, target: Sequence[int], after: dict, *,
    epoch: int, scope: tuple[str, int, int],
) -> None:
    _check_ore_context(ex, state, epoch, scope)
    if not after.get("pos") or after.get("ready") is False or after.get("alive") is False:
        return
    now = time.monotonic()
    end = block_cell(after["pos"])
    if _batch_footing(after) and end[1] < origin[1]:
        _IRON_EARLY_STALLS.pop(state, None)
        return
    _cool_iron_route(state, target, scope[0])
    card_hit("C-339", "早停且未确认下降，冷却本次铁矿路线目标格簇")
    previous = _IRON_EARLY_STALLS.get(state)
    _IRON_EARLY_STALLS[state] = (scope, origin, now + _IRON_ROUTE_TTL_S)
    if previous is not None:
        old_scope, (x, y, z), expiry = previous
        if (old_scope == scope and now < expiry and origin[1] >= y
                and (x // 16, z // 16) == (origin[0] // 16, origin[2] // 16)):
            card_hit("C-339", "同区块两次早停且无下降进尺，挂起探铁直至换区块")
            raise _iron_route_blocked(origin, target, "探铁同区块连续两次早停且未下降，需换区块")


def _halt_residual_motion(ex: "Executor", state: "State") -> dict:
    """残留水平速度过高时主动刹停，防止 path_not_found 后惯性/按键粘连导致阶梯站位偏移。"""
    status = state.refresh_status(ex.client, max_age_s=0)
    vel = status.get("velocity")
    if (not status.get("in_lava") and isinstance(vel, (list, tuple)) and len(vel) >= 3
            and math.hypot(float(vel[0]), float(vel[2])) > 0.25):
        stop_fn = getattr(ex, "stop", None)
        if callable(stop_fn):
            stop_fn(raise_on_error=False)
            status = state.refresh_status(ex.client, max_age_s=0)
    return status


def _dry_bank(ex: "Executor", cell: Cell, *, force: bool = True) -> bool:
    x, y, z = cell
    neighbors = [(x + dx, y, z + dz) for dx, dz in CARDINALS]
    # An isolated perch with no neighboring dry step is not a bank.
    if not has_mining_view(ex):
        return dry_footing(ex, cell, _SHORE_FLOORS, force=force) and any(
            dry_footing(ex, c, _SHORE_FLOORS, force=force) for c in neighbors
        )
    blocks = section_mining_blocks(
        ex, ((bx, by + dy, bz) for bx, by, bz in (cell, *neighbors) for dy in (-1, 0, 1)), force=force,
    )
    return dry_footing(ex, cell, _SHORE_FLOORS, force=force, blocks=blocks) and any(
        dry_footing(ex, c, _SHORE_FLOORS, force=force, blocks=blocks) for c in neighbors
    )


def _nearest_prospect_bank(ex: "Executor", cur: Sequence[float]) -> list[float] | None:
    # Use the water surface, not the submerged feet, to reject cliff-height banks.
    x, y, z = block_cell(cur)
    column = [(x, by, z) for by in range(y, y + _SHORE_RADIUS + 1)]
    sections = section_mining_blocks(ex, column, need_props=False)
    for cell in column:
        if (section := sections.get(cell)) is not None:
            # A water name alone settles this predicate; only other stateful
            # blocks can require a waterlogged-property check.
            name = bare(section["name"])
            if name in _SHORE_WATER:
                continue
            if (info := BLOCK_TABLE.get(name)) is not None and not info.has_states:
                break
        try:
            block = mining_block(ex, cell, strict=True, snapshot={})
        except ApiError as err:
            if err.code != "not_loaded":
                raise
            return None
        if not matches_fluid(block, _SHORE_WATER):
            break
    else:
        return None
    surface = cell[1]
    found = ex.client.find_blocks(types=list(_SHORE_FLOOR_TYPES), radius=_SHORE_RADIUS, limit=500)
    candidates = []
    for block in found.get("blocks") or ():
        bx, by, bz = block_cell(block["pos"])
        dest = [bx + 0.5, by + 1, bz + 0.5]
        if abs(by + 1 - surface) <= 1 and (distance := math.dist(cur, dest)) <= _SHORE_RADIUS:
            candidates.append((distance, dest))
    return next((dest for _, dest in sorted(candidates) if _dry_bank(ex, block_cell(dest), force=False)), None)


def _dry_prospect_blocked(reason: str, *, searched: bool = False) -> EnvBlocked:
    return EnvBlocked(reason, missing_predicate="dry_ground", wake_on="chunk_moved",
                      searched_volume=f"半径 {_SHORE_RADIUS} 格陆地扫描" if searched else "local")


def _land_for_prospect(ex: "Executor", state: "State", start: dict) -> Generator[dict, None, dict]:
    scope = state.world_scope()

    def check_session(status: dict) -> None:
        if (not status.get("pos") or status.get("alive") is False or status.get("ready") is False
                or status.get("in_vehicle") or status.get("server") != start.get("server")
                or status.get("last_death") != start.get("last_death") or state.world_scope() != scope):
            raise Replan("探矿上岸期间角色状态或维度变化，停止下挖")

    check_session(start)
    dest = _nearest_prospect_bank(ex, start["pos"])
    after = state.refresh_status(ex.client, max_age_s=0)
    check_session(after)
    if after.get("in_lava"):
        raise _dry_prospect_blocked("上岸前进入岩浆，停止探矿", searched=True)
    if after.get("in_water") or after.get("submerged"):
        if (dest is None or math.dist(after["pos"], dest) > _SHORE_RADIUS
                or not _dry_bank(ex, block_cell(dest))):
            raise _dry_prospect_blocked("水域起挖：附近没有确认可站立的干燥岸边", searched=True)
        try:
            result = ex.move_to(pos=dest, rng=1, timeout=10, retries=0)
        except Replan as err:
            code, _ = failure(err)
            if (isinstance(err, EnvBlocked) or _is_ore_preemption(err, code)
                    or code not in (*NAV_FAIL_CODES, "timeout", "read_timeout")):
                raise
            yield rec("move_to", pos=dest, reason="prospect_dry_bank", timeout=10, error_code=code)
        else:
            yield rec("move_to", result, pos=dest, reason="prospect_dry_bank", timeout=10)
            if result.get("dimension_changed") or result.get("interrupted_by"):
                raise Replan("探矿上岸被打断或切换维度")
        after = state.refresh_status(ex.client, max_age_s=0)
        check_session(after)

    if (after.get("on_ground") is False
            and not (after.get("in_water") or after.get("submerged") or after.get("in_lava"))):
        from .reach import settle_dry_landing

        after = settle_dry_landing(ex, state, delays=(0.08, 0.08, 0.08))
        check_session(after)
    if (after.get("in_water") or after.get("submerged") or after.get("in_lava")
            or after.get("on_ground") is not True or not _dry_bank(ex, block_cell(after["pos"]))):
        raise _dry_prospect_blocked("水域起挖：未确认踏上干燥陆地", searched=True)
    return after


def stations_for_item(item: str) -> tuple[str, ...]:
    """Return preferred smelting station kinds for `item` in priority order."""
    name = bare(item).strip()
    if name in _BLAST_INPUTS:
        return ("blast_furnace", "furnace")
    if name in _SMOKER_INPUTS:
        return ("smoker", "furnace")
    return ("furnace",)


def _nearby_smelting_stations(ex: "Executor", kinds: tuple[str, ...], *, radius: int = 16) -> list[dict]:
    return ex.client.find_blocks(types=list(kinds), radius=radius, limit=8).get("blocks") or []


def _missing_iron_furnace(*, nearby_radius: int = 16, mine_local: bool = False) -> EnvBlocked:
    volume = f"半径 {nearby_radius} 格内最多 8 个暴露炉位、半径 32 格内的工作站台账及背包"
    if mine_local:
        volume = (f"半径 {_MINE_FURNACE_SEARCH_RADIUS} 格且高差不超过 {_MINE_FURNACE_SEARCH_DY:g} 格的"
                  "暴露炉位和工作站台账及背包")
    return EnvBlocked(
        "背包缺熔炉，附近及台账没有可用的熔炉",
        missing_predicate="station_ready:furnace",
        searched_volume=volume,
        wake_on="cell_or_inventory_changed",
    )


def _require_prospect_furnace(
    ex: "Executor", state: "State", nearby: list[dict] | None, *, use_home: bool = False,
) -> None:
    from .home_room import active_home

    # Only furnaces that can process raw iron count; the memo's furnace family also includes smokers.
    kinds = stations_for_item("raw_iron")
    if any(state.count(kind) for kind in kinds):
        return
    pos, scope = state.pos, state.world_scope()
    dim, origin = scope[0], block_cell(pos)
    memo, book = memo_for(state), lease_book_for(state)

    def available(cell: Cell) -> bool:
        if (memo.is_blocked(cell, dimension=dim, category="station")
                or _furnace_cell_blocked(state, "window_view", cell)
                or book.iron_approach_deferred(cell, dimension=dim, origin=origin)
                or book.unleased_iron_window_retry_mode(cell, origin, scope=scope) == "deferred"):
            return False
        lease = book.get_lease(cell, dimension=dim)
        return lease is None or lease.consumer == COPPER_BATCH

    room = active_home(state)
    inside_home = room is not None and room.contains(pos)
    if use_home and inside_home:
        from ..loop.starter_skills import can_afford_gear

        # This is a lead for later setup, not proof of an empty, reachable furnace.
        if available(room.furnace) and (
            room.furnace in memo.stations("furnace", dimension=dim) or can_afford_gear(
                state, "furnace", assume_no_table=room.crafting_table not in memo.stations("crafting_table", dimension=dim),
            )
        ):
            return

    for cell in memo.stations("furnace", dimension=dim):
        if room is not None and not inside_home and cell == room.furnace:
            continue
        if (math.dist(pos, block_center(cell)) <= 32 and available(cell)
                and mining_name(ex, cell, dimension=dim, max_age_s=MINING_PROBE_MAX_AGE_S) in kinds):
            return
    if nearby is None:
        nearby = _nearby_smelting_stations(ex, kinds)
    for row in nearby:
        cell = row.get("pos")
        if (bare(row.get("name")) in kinds and isinstance(cell, list) and len(cell) == 3
                and (room is None or inside_home or block_cell(cell) != room.furnace)
                and available(block_cell(cell))):
            return
    if is_underground_in_mine(ex, state):
        return  # This gate prevents leaving the surface, not resuming an underground working.
    card_hit("C-864", "开挖前未确认可用铁炉，先让位补炉")
    raise _missing_iron_furnace()


def _reach_mod():
    try:
        from . import reach
        return reach
    except ImportError:
        return None


def _settle_prospect_landing(ex: "Executor", state: "State", status: dict) -> dict:
    if status.get("on_ground") is False and not any(
        status.get(flag) for flag in ("in_water", "submerged", "in_lava")
    ):
        settle = getattr(_reach_mod(), "settle_dry_landing", None)
        if settle is not None:
            landed = settle(ex, state)
            if _batch_footing(landed):
                card_hit("C-463", "探铁先等干地落脚，再确定井口起点")
            return landed
    return status


def _bounded_move_to(ex: "Executor", pos, *, rng: int = 2, timeout: float = 30.0):
    """Call ex.move_to with bounded timeout/retries, falling back for strict mocks."""
    try:
        return ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0)
    except TypeError:
        return ex.move_to(pos=pos, rng=rng)


def _is_furnace_route_miss(exc: Replan, code: str, extra: dict) -> bool:
    return (code in (*NAV_FAIL_CODES, "stalled_early", "timeout", "read_timeout", "unreachable_recent")
            and not _is_ore_preemption(exc, code) and not extra.get("dimension_changed")
            and extra.get("cause") not in ("hurt", "death", "server_changed"))


def _station_dimension(status: dict) -> str:
    return bare(status.get("dimension")).strip() or "overworld"


def _furnace_stance(ex: "Executor", state: "State", dimension: str) -> dict:
    status = state.refresh_status(ex.client, max_age_s=0)
    if (_station_dimension(status) != dimension or not status.get("pos")
            or status.get("ready") is False or status.get("alive") is False):
        raise Replan("接近熔炉期间世界状态已变化，需重新观察")
    return status


def _dry_furnace_stance(st: dict) -> bool:
    return st.get("on_ground") is True and not any(
        st.get(key) for key in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")
    )


def _verified_iron_window_stance(
    ex: "Executor", state: "State", stance: dict, pos: Sequence[float], *, temporary: bool = False,
) -> bool:
    reach = TEMP_STATION_REACH if temporary else STATION_EYE_REACH
    return (not state.in_safe_mode and _candidate_iron_window_stance(stance, pos, reach=reach)
            and _grounded(ex, stance)
            and can_reach_block(ex, stance, pos, reach=reach,
                                passable=TEMP_STATION_PASSABLE if temporary else AIR, reject_waterlogged=True))


def _approach_furnace(
    ex: "Executor", state: "State", pos: list, dimension: str, *, lease: FurnaceLease | None = None,
) -> Iterator[dict]:
    """Return a reachable stance, or None for a proven route miss or an active backoff."""
    from .home_room import active_home, enter_home

    stance = _furnace_stance(ex, state, dimension)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hp, hurt = state.hp, state.last_hurt_at

    def checked_stance():
        current = _furnace_stance(ex, state, dimension)
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("接近熔炉期间被抢占或世界状态已变化")
        return current

    origin = block_cell(stance["pos"])
    room = active_home(state, stance)
    if room is not None and block_cell(pos) != room.furnace:
        room = None
    in_home = room is not None and room.contains(stance["pos"])
    if room is not None and not in_home and lease is None:
        card_hit("C-1337", "野外铁炉选点不为未登记租约的固定炉返家")
        return None
    book = lease_book_for(state)
    if _furnace_cell_blocked(state, "window_view", pos):
        if lease is not None:
            raise IronWindowDeferred(f"熔炉 {lease.pos} 开窗格仍在退避")
        return None
    if lease is None:
        mode = book.unleased_iron_window_retry_mode(pos, origin, scope=state.world_scope())
        if mode != "normal":
            if (mode == "in_place" and (room is None or in_home)
                    and _verified_iron_window_stance(ex, state, stance, pos)):
                card_hit("C-194", "旧炉开窗暂缓期间，确认其他站位可原地交互")
                return stance
            card_hit("C-194", "探旧炉或装炉选点时跳过开窗暂缓炉位")
            return None
    if (room is None or in_home) and can_reach_block(ex, stance, pos, reach=STATION_EYE_REACH):
        return stance
    if _furnace_cell_blocked(state, "move_to", pos):
        if lease is not None:
            card_hit("C-815", "租约炉接近格退避不再报缺炉")
            raise EnvBlocked(
                f"租约炉 {pos} 接近格仍在退避", missing_predicate="leased_furnace_reachable",
                searched_volume=f"从 {origin} 至租约炉位 {tuple(pos)} 的接近路线",
                wake_on="cooldown", retry_after_s=SmeltIron.cooldown_s,
            )
        return None
    if lease is None and book.iron_approach_deferred(pos, dimension=dimension, origin=origin):
        return None
    if room is not None and shelter_at_stance(state, stance) is not None:
        raise Replan("避难站位不能移动去固定居所熔炉")
    cross_layer = lease is not None and abs(pos[1] - stance["pos"][1]) > _LEASE_MAX_DIRECT_DY
    approach_deadline = None
    if lease is not None and room is None:
        approach_deadline = time.monotonic() + _LEASE_APPROACH_BUDGET_S
        card_hit("C-901", "租约炉接近共用 18 秒预算，跨层只沿已观察路线")
    err = None
    try:
        if room is not None:
            moved = yield from enter_home(ex, state, room)
        else:
            moved = yield from move_or_fallback(
                ex, state, pos, purpose=SmeltIron.name, rng=2,
                timeout=_LEASE_APPROACH_BUDGET_S if lease is not None else 30.0,
                deadline=approach_deadline, max_direct_dy=_LEASE_MAX_DIRECT_DY if lease is not None else None,
                allow_direct_after_segments=lease is not None and not cross_layer,
                prefer_segmented_ascent=lease is not None, track_move_cells=True,
            )
    except Replan as exc:
        code, extra = failure(exc)
        if not _is_furnace_route_miss(exc, code, extra):
            raise
        reason, message, err = code, str(exc), exc
    else:
        if moved.get("interrupted_by") or moved.get("dimension_changed"):
            raise Replan("接近熔炉的移动被打断或切换维度")
        reason = moved.get("reason")
        if moved.get("ok") is False:
            err = moved.get("error")
            message = str(err) if err is not None else moved["msg"]
        else:
            message = f"熔炉 {pos} 未到达交互距离"
    after = checked_stance()
    if (room is None or room.contains(after["pos"])) and can_reach_block(ex, after, pos, reach=STATION_EYE_REACH):
        return after
    if approach_deadline is not None:
        remaining = approach_deadline - time.monotonic()
        if (remaining > 0 and not cross_layer and abs(pos[1] - after["pos"][1]) <= _LEASE_MAX_DIRECT_DY
                and isinstance(err, SegmentedRouteLimit) and reason != "unreachable_recent"
                and not _furnace_cell_blocked(state, "move_to", pos)
                and _dry_furnace_stance(stance) and _dry_furnace_stance(after)
                and not state.in_safe_mode and (state.safety_intent or {}).get("severity") != "urgent"
                and state.hp >= hp and state.last_hurt_at <= hurt):
            card_hit("C-409", "租约炉分段预算或格簇受阻，补一次短超时直达")
            try:
                direct = attempt_cell_action(
                    state, "move_to", pos, lambda: ex.move_to(pos=pos, rng=2, timeout=min(15.0, remaining), retries=0))
            except Replan as exc:
                code, extra = failure(exc)
                if not _is_furnace_route_miss(exc, code, extra):
                    raise
                reason, message, err = code, str(exc), exc
                yield rec("move_to", pos=pos, error_code=code, error_msg=message)
                checked_stance()
            else:
                yield rec("move_to", direct, pos=pos)
                if direct.get("interrupted_by") or direct.get("dimension_changed"):
                    raise Replan("接近熔炉的移动被打断或切换维度")
                after = checked_stance()
                if can_reach_block(ex, after, pos, reach=STATION_EYE_REACH):
                    return after
                message = f"熔炉 {pos} 未到达交互距离"
    if lease is not None:
        if reason != "unreachable_recent":
            failed_origin = None if cross_layer or reason in _LEASE_APPROACH_TIMEOUTS else origin
            book.record_iron_pickup_failure(lease, origin=failed_origin)
        # Keep the usual retry delay; a stance-only wake could strand a deferred lease.
        card_hit("C-815", "未进入租约炉交互范围不再报缺炉")
        raise EnvBlocked(
            message, missing_predicate="leased_furnace_reachable",
            searched_volume=f"从 {origin} 至租约炉位 {tuple(pos)} 的接近路线",
            wake_on="cooldown", retry_after_s=SmeltIron.cooldown_s,
        ) from err
    if reason != "unreachable_recent":
        book.record_iron_approach_failure(pos, dimension=dimension, origin=origin)
    return None


def collect_smelt_lease(
    ex: "Executor", state: "State", lease: FurnaceLease, *, stationary: bool = False,
) -> Iterator[dict]:
    """Move into station reach if needed and collect output/bucket for `lease`."""
    from .home_room import active_home

    if lease_book_for(state).iron_window_deferred(lease):
        raise IronWindowDeferred(f"熔炉 {lease.pos} 开窗暂缓")
    if stationary:
        stance = _furnace_stance(ex, state, lease.dimension)
        room = active_home(state, stance)
        if ((room is not None and lease.pos == room.furnace and not room.contains(stance["pos"]))
                or not _verified_iron_window_stance(ex, state, stance, lease.pos)):
            raise Replan(f"熔炉 {lease.pos} 不可从当前固定站位安全取回")
    else:
        yield from _approach_furnace(ex, state, list(lease.pos), lease.dimension, lease=lease)
    collected = yield from collect_leased(ex, state, lease)
    if collected and (room := active_home(state)) is not None and lease.pos == room.furnace:
        card_hit("C-1241", "返回固定居所领取已到期的铁炉租约")
    return collected


def _inspect_station(
    ex: "Executor", state: "State", target: dict, station_kind: str = "furnace",
) -> Iterator[dict]:
    """Inspect a smelting station window, preserving `furnace` error messages."""
    kind = bare(station_kind).strip() or "furnace"
    with checked_smelting_station(ex, state, target["pos"]):
        view = attempt_cell_action(state, "window_view", target["pos"], lambda: ex.window_view(target, retries=0))
        yield rec("window_view", view, target=target)
        if not isinstance(view.get("sections"), dict):
            raise Replan("窗口观察未提供 sections，无法确认槽位")
    win = bare(view.get("window"))
    if kind == "furnace" and win != "furnace":
        raise Replan("目标窗口未确认是普通熔炉")
    win = win.strip()
    if win != kind and win not in SMELTING_STATIONS:
        raise Replan(f"目标窗口未确认是 {kind}")
    return view


def _inspect_iron_window(
    ex: "Executor", state: "State", target: dict, *, station_kind: str, origin: Cell,
    check_safety: Callable[[], None] | None = None, temporary: bool = False,
) -> Generator[dict, None, dict | None]:
    """Retry no_window once from the same safe stance; return None to skip an open failure."""
    pos = target["pos"]
    scope, epoch, hurt_at = state.world_scope(), ex._preempt_epoch, state.last_hurt_at
    book = lease_book_for(state)

    def context_changed() -> bool:
        return (state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.last_hurt_at != hurt_at)

    for attempt in range(2):
        if _furnace_cell_blocked(state, "window_view", pos):
            return None
        if check_safety is not None:
            check_safety()
        try:
            view = yield from _inspect_station(ex, state, target, station_kind=station_kind)
        except Replan as exc:
            cause = window_open_timeout(exc)
            if cause is None or context_changed():
                raise
            failed = rec("window_view", target=target, error_code=cause.code, error_msg=str(exc))
            if attempt == 0 and cause.code == "no_window":
                # no_window is REPLAN in Executor; yield before the explicit second open.
                yield failed
                time.sleep(0.3)
                current = _furnace_stance(ex, state, scope[0])
                if (context_changed() or block_cell(current["pos"]) != origin
                        or not _verified_iron_window_stance(ex, state, current, pos, temporary=temporary)):
                    raise Replan("旧炉重试前站位不再安全或世界状态已变化") from None
                card_hit("C-575", "旧炉 no_window 后确认原站位可达并复开一次")
                continue
            # A food or copper lease owns its own recovery; don't overwrite it.
            if book.record_unleased_iron_window_timeout(pos, origin, scope=scope):
                if cause.code != "window_timeout":
                    card_hit("C-575", "旧炉开窗失败已按站位退避，继续检查下一炉")
                card_hit("C-194", "无租约旧炉只读开窗超时，暂缓同站位并继续搜索")
            yield failed
            if context_changed():
                raise Replan("旧炉开窗失败后安全状态已变化，停止换炉") from None
            return None
        else:
            book.clear_unleased_iron_window_backoff(pos, scope=scope)
            return view


def _collect_station(
    ex: "Executor",
    state: "State",
    target: dict,
    *,
    item: str,
    section: str = "output",
    view: Optional[dict] = None,
    station_kind: str = "furnace",
    inspect_after: bool = True,
    require_empty: bool = False,
    check_safety: Callable[[], None] | None = None,
) -> Iterator[dict]:
    """Collect from any smelting station window (`furnace`, `blast_furnace`, `smoker`)."""
    kind = bare(station_kind).strip() or "furnace"
    if view is None:
        if check_safety is not None:
            check_safety()
        view = yield from _inspect_station(ex, state, target, station_kind=kind)
    with checked_smelting_station(ex, state, target["pos"]):
        if check_safety is not None:
            check_safety()
        result = yield from collect_furnace(
            ex, state, target, item=item, section=section, view=view, inspect_after=False,
        )
    after = None
    if inspect_after or require_empty:
        if check_safety is not None:
            check_safety()
        after = yield from _inspect_station(ex, state, target, station_kind=kind)
        if require_empty and window_section(after, section):
            raise Replan(f"熔炉 {target.get('pos')} 取出后 {section} 仍有剩余产物：{after}")
    result["view"] = after
    return result


def _record_station(state: "State", kind: str, pos, dimension: str = "overworld") -> None:
    memo = memo_for(state)
    rec_fn = getattr(memo, "record_station", None)
    if callable(rec_fn):
        rec_fn(kind, pos, dimension=dimension)


def _reclaim_iron_furnace(
    ex: "Executor", state: "State", kind: str, pos: Sequence[int], *,
    scope: tuple[str, int, int], view: dict | None = None, newly_placed: bool = False,
) -> Generator[dict, None, bool]:
    """Attribute confirmed portable-station recovery without bypassing furnace safety checks."""
    from .home_room import active_home

    if (room := active_home(state)) is not None and block_cell(pos) == room.furnace:
        return False
    owned = state.world_scope() == scope and owns_station(state, kind, pos)
    before = state.count(kind) if owned else 0
    reclaimed = yield from reclaim_empty_furnace(
        ex, state, kind, pos, scope=scope, view=view, newly_placed=newly_placed,
    )
    if reclaimed and owned and state.world_scope() == scope and state.count(kind) > before:
        card_hit("C-783", "临时工位用完拆回背包")
    return reclaimed


def _cave_band(pos: Sequence[int]) -> tuple[int, int, int]:
    x, y, z = pos
    return x // 16, z // 16, y // 8


@dataclass(slots=True)
class _OreExclusions:
    points: set[tuple[int, int, int]] = field(default_factory=set)
    caves: set[tuple[int, int, int]] = field(default_factory=set)
    walk_failed: set[Cell] = field(default_factory=set)

    def blocks_walk(self, ex: "Executor", stance, pos: Sequence[int]) -> bool:
        # New cuts may expose a block we can dig without retrying the failed route.
        return (bool(self.caves) and _cave_band(pos) in self.caves
                and not can_reach_block(ex, stance, pos, reach=MINING_REACH))


def _session_excluded_for(client: object, state: "State") -> _OreExclusions:
    scope = state.world_scope()
    entry = _SESSION_EXCLUDED.get(client)
    if entry is None or entry[0] != scope:
        entry = (scope, _OreExclusions())
        _SESSION_EXCLUDED[client] = entry
    return entry[1]


def _dense_iron_fuel(state: State) -> int:
    return 8 * (state.count("coal") + state.count("charcoal") + 9 * state.count("coal_block"))


def _observed_charcoal_recipe(ex) -> bool:
    """Use only recipe IDs actually supplied by the server (API §3.7)."""
    if not callable(advancements := getattr(ex.client, "advancements", None)):
        return False
    try:
        payload = advancements(status="completed", include_recipes=True)
    except ApiError as exc:
        if exc.code == "not_ready":
            return False
        raise
    return payload.get("ready") is True and any(
        isinstance(row, dict) and row.get("status") == "completed"
        and (key := bare(row.get("id"))).startswith("recipes/") and key.endswith("/charcoal")
        for row in payload.get("advancements") or ()
    )


def _spare_charcoal_log(state: State) -> str | None:
    logs = _RAW_LOG_FUEL_NAMES[1:]  # Bamboo blocks cannot be smelted into charcoal.
    return max(logs, key=state.count) if sum(map(state.count, logs)) > 16 else None


def _fuels_for(state: "State") -> tuple[tuple[str, int], ...]:
    return _FUELS_WITH_STONE_PICK if best_pickaxe(state) in STONE_OR_BETTER_PICKS else _FUELS_WITHOUT_STONE_PICK


class _OreRouteUnconfirmed(Replan):
    pass


class _OreApproachFailed(NavRouteBlocked):
    def __init__(self, err: NavRouteBlocked, start_y: float):
        super().__init__(str(err))
        self.start_y = start_y


def _near_drift_target(cur: Sequence[float], cell: Cell) -> bool:
    return (abs(cur[1] - cell[1]) <= _IRON_DRIFT_DY
            and math.dist(cur, block_center(cell)) <= _IRON_DRIFT_RANGE
            and not under_feet(cur, cell))


def _confirmed_drift_ore(ex: Executor, state: State, cell: Cell, dim: str) -> bool:
    if memo_for(state).is_blocked(cell, dimension=dim, category="iron_ore"):
        return False
    block = mining_block(ex, cell, force=True, dimension=dim)
    return (bare(block.get("name")) in _IRON_VEIN_ORES
            and block.get("diggable") is not False and not matches_fluid(block))


def _ore_walk_tier(pos: Sequence[int], cur: Sequence[float]) -> int:
    dy = abs(pos[1] - cur[1])
    horizontal_sq = (pos[0] + 0.5 - cur[0]) ** 2 + (pos[2] + 0.5 - cur[2]) ** 2
    if dy <= 6 and horizontal_sq <= 32**2:
        return 0
    if dy <= 12 and horizontal_sq <= 48**2:
        return 1
    return 2


def _nearby_shaft_waypoints(state: "State", shaft: dict | None, cur: Sequence[float]) -> list:
    if shaft is None:
        return []
    route = shaft_waypoints(state, shaft, target_y=shaft["lowest_y"])
    if len(route) < 2:
        return []  # A recorded entrance/bottom pair alone does not prove a connected route.
    waypoints = [(x + 0.5, y, z + 0.5) for x, y, z in route]
    return waypoints if any(math.dist(cur, wp) <= _SHAFT_WAYPOINT_RADIUS for wp in waypoints) else []


def mine_fuel_log_shortfall(state: "State") -> int:
    """Departure fuel reserve, distinct from wood needed for tools and a workbench."""
    if state.count("coal") + state.count("charcoal") + 9 * state.count("coal_block") >= 8:
        return 0
    return max(0, 4 - sum(state.count(item) for item in _RAW_LOG_FUEL_NAMES))


def mine_fuel_stock_requests(state: "State", shortfall: int) -> dict[str, int]:
    return {
        "coal": 8 - state.count("charcoal"),
        "charcoal": 8 - state.count("coal"),
        "coal_block": 1,
        **{name: state.count(name) + shortfall for name in _RAW_LOG_FUEL_NAMES},
    }


def _log_for_fuel(stock, fuels, count: int) -> Optional[str]:
    preferred_non_log = sum(
        stock(n) * u // 2
        for n, u in fuels
        if not n.endswith("_log") and n not in ("bamboo_block", "lava_bucket", "stick")
        and n not in _FALLBACK_FUEL_NAMES
    )
    if preferred_non_log >= count:
        return None
    return (
        next((w for w in WOODS if stock(f"{w}_log") > 0 and stock(f"{w}_planks") > 0), None)
        or next((w for w in WOODS if stock(f"{w}_log") > 0), None)
    )


def _fuel_batches(stock, fuels, remaining: int) -> tuple[list[tuple[str, int, int]], int]:
    plan = []
    for item, units in fuels:
        available = stock(item)
        if item == "stick" and available > 2 and remaining * 2 <= (available - 2) * units:
            available -= 2
        batch = min(remaining, available * units // 2)
        if batch:
            if item in _RETIRED_WOOD_TOOLS:
                plan.extend((item, 1, 1) for _ in range(batch))  # Single unstackable tool per fuel slot.
            else:
                plan.append((item, math.ceil(batch * 2 / units), batch))
            remaining -= batch
        if not remaining:
            break
    return plan, remaining


def _pickup_stair_drop(
    ex: "Executor", state: "State", landing: Cell, *, epoch: int, scope: tuple[str, int, int], item: str,
) -> Generator[dict, None, Cell | None]:
    """Make at most one local move for a relevant drop on a verified level floor."""
    if not callable(getattr(ex.client, "get_entities", None)):
        return None

    def needed():
        return item != "coal" or bool(_fuel_batches(state.count, _fuels_for(state), 1)[1])

    if not needed():
        return None

    hp, hurt_at = state.hp, state.last_hurt_at
    scan = scan_entities(ex, state, "item", radius=2)
    # Landing or the scan can already have picked up enough coal without moving.
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if not scan["ready"] or not needed():
        return None
    before = state.refresh_status(ex.client, max_age_s=0)
    _check_ore_context(ex, state, epoch, scope)
    if state.hp < hp or state.last_hurt_at > hurt_at:
        raise _UnsafeOreBatch("阶梯拾矿前受击，停止探矿")
    if (before.get("alive") is not True or before.get("ready") is not True
            or not before.get("pos") or block_cell(before["pos"]) != landing
            or not _batch_footing(before) or not dry_footing(ex, landing, SOLID_SUPPORT)):
        return None
    x, y, z = landing
    for entity in scan["entities"]:
        if _drop_name(entity) != item:
            continue
        cell = block_cell(entity["pos"])
        nx, ny, nz = cell
        if ny != y or abs(nx - x) + abs(nz - z) > 1:
            continue
        if cell == landing:
            if math.dist(before["pos"], entity["pos"]) <= 0.5:
                return None  # Already in pickup range; no pathfinding.
        elif not dry_footing(ex, cell, SOLID_SUPPORT):
            continue

        _check_ore_context(ex, state, epoch, scope)
        if state.hp < hp or state.last_hurt_at > hurt_at:
            raise _UnsafeOreBatch("阶梯拾矿前受击，停止探矿")
        # Pin the goal to verified ground instead of following a moving entity.
        dest = [nx + 0.5, float(ny), nz + 0.5]
        card_hit("C-281", "落稳且缺首锭燃料，沿已核验实底尝试一次拾煤")
        try:
            receipt = ex.move_to(pos=dest, rng=0, timeout=4, retries=0, stop_on=("hurt", "death"))
        except Replan as err:
            code, extra = failure(err)
            if code not in (*NAV_FAIL_CODES, "timeout", "stalled_early") or _is_ore_preemption(err, code):
                raise
            yield rec("move_to", pos=dest, reason=f"stair_{item}_pickup", error_code=code, error=extra)
        else:
            yield rec("move_to", receipt, pos=dest, reason=f"stair_{item}_pickup")
            _check_ore_receipt(receipt)

        after = settle_local_status(ex, state)
        _check_ore_context(ex, state, epoch, scope)
        actual = block_cell(after["pos"]) if after.get("pos") else None
        if (actual not in (landing, cell) or not _batch_footing(after)
                or after.get("ready") is not True or after.get("alive") is not True
                or state.hp < hp or state.last_hurt_at > hurt_at
                or not dry_footing(ex, actual, SOLID_SUPPORT)):
            raise _UnsafeOreBatch("阶梯拾矿后未确认原地或相邻干燥落脚，停止探矿")
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        return actual
    return None


def _fuel_shortfall(count: int, remaining: int) -> EnvBlocked:
    blocked = EnvBlocked(
        f"检查背包燃料与允许的近场补给后燃料不足：需冶炼 {count} 个，"
        f"缺 {remaining} 个冶炼单位（至少 {math.ceil(remaining / 1.5)} 块木板）",
        missing_predicate="smelt_fuel", searched_volume="背包燃料与近场煤/原木",
        wake_on="inventory_changed",
    )
    card_hit("C-1250", "可用燃料不足，挂起炼铁直到背包变化")
    return blocked


class SmeltSafetyInterrupted(Replan):
    """Leave the smelting batch in place and yield to the loop's survival policy."""


class _SealIronAtNightfall(SmeltSafetyInterrupted):
    """Unwind an open trip before any more mining, furnace or return actions."""


def _smelt_event_cursor(ex: "Executor", state: "State") -> int:
    # Drain before loading (or starting a new recovery), not after the first view.
    state.drain(ex.client)
    return state.last_seq


def _smelt_close_hostile(status: dict, *, radius: float = 5.0) -> dict | None:
    hostile = status.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, dict) else None
    return hostile if isinstance(dist, (int, float)) and 0 <= dist <= radius else None


_LOW_HP_PROSPECT_BLOCK = "低血量无甲无盾(hp<=6.0)，暂缓下矿寻铁，先回血或做盾/甲"


def _has_local_surface_iron(state: State, status: dict) -> bool:
    if not _batch_footing(status):
        return False
    # The planner has no Executor. Cache evidence permits a fresh in-place scan, never a descent.
    cells = voxel_cache_for(state).observed_positions(
        IRON_ORES, dimension="overworld", origin=eye_pos(status), radius=MINING_REACH + 1, after=0.0,
    )
    return any(not under_feet(status["pos"], cell) and eye_to_block_dist(status, cell) <= MINING_REACH
               for cell in cells)


def _iron_work_block(
    state: State, status: dict, *, has_iron_input: bool = False, surface_only: bool = False,
) -> str:
    """Guard fragile players without treating mining and local smelting alike."""
    if (bare(status.get("dimension") or "overworld").strip().lower() or "overworld") != "overworld":
        return ""
    hp = status.get("health", 20.0)
    if (not isinstance(hp, (int, float)) or isinstance(hp, bool) or not math.isfinite(hp)
            or hp > 8.0 or state.count("shield") or has_equipped_armor(state)):
        return ""
    if _smelt_close_hostile(status, radius=12.0):
        card_hit("C-420", "残血无甲无盾且 12 格内有敌怪，暂停采铁冶炼")
        return "低血量无甲无盾且 12 格内有敌怪，暂缓采铁冶炼"
    if state.get_recent_hurt(4.0):
        card_hit("C-420", "残血无甲无盾且过去 4 秒受伤，暂停采铁冶炼")
        return "低血量无甲无盾且过去 4 秒内受伤，暂缓采铁冶炼"
    pos = status.get("pos")
    valid_pos = (isinstance(pos, (list, tuple)) and len(pos) == 3
                 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                         and math.isfinite(v) for v in pos))
    in_cave_y = valid_pos and pos[1] < _SURFACE_Y
    if has_iron_input:
        if hp <= 6.0 and in_cave_y and not state.count("raw_iron_block") and state.count("raw_iron") < 3:
            card_hit("C-420", "暗洞残血时允许熔炼手头不足三块的粗铁")
        return ""
    if hp <= 6.0 and valid_pos and not state.is_in_sealed_shelter():
        if in_cave_y or is_in_known_mine(state, pos):
            return f"低血量无甲无盾且身处地下(hp={hp:.1f}<=6.0, Y={pos[1]:.0f})，暂缓寻矿，先脱险回血"
        if not surface_only:
            return _LOW_HP_PROSPECT_BLOCK
    card_hit("C-420", "不再仅因低血量无甲无盾阻塞采铁")
    return ""


def _is_copper_furnace(view: dict, lease: FurnaceLease | None) -> bool:
    if lease is not None:
        return lease.consumer == COPPER_BATCH
    return bool(window_amount(view, "input", "raw_copper") or window_amount(view, "output", "copper_ingot"))


class _TripRetreat(EnvBlocked):
    def __init__(self, message: str):
        super().__init__(message, missing_predicate="iron_trip_worksite",
                         searched_volume="当前干燥矿道与已核验返路", wake_on="cooldown", retry_after_s=30.0)


class _IronShaftBlocked(_TripRetreat):
    """A dry working remains usable even when its next stair does not."""


class _IronRibsEmpty(EnvBlocked):
    """A local search miss is not a reason to spend the trip's return budget."""


class _IronBranchIncomplete(EnvBlocked):
    """The search did not justify leaving or exhausting this shaft."""


def _prospect_step_limit(start_y: int, long_trip: bool, *, high_shaft: bool) -> int:
    if high_shaft:
        # Landings can include backtracking or a small stance adjustment.
        return max(MAX_PROSPECT_STEPS, start_y - SHALLOW_IRON_Y + 8)
    if start_y <= SHALLOW_IRON_Y:
        return 0
    if long_trip:
        return min(112, max(MAX_PROSPECT_STEPS, start_y - SHALLOW_IRON_Y + 8))
    depth = start_y - SHALLOW_IRON_Y
    return min(MAX_PROSPECT_STEPS, max(PROSPECT_STEPS, depth + 4))


def _near_high_shaft(state: State, shaft: dict | None, cur: Cell) -> bool:
    if (shaft is None or shaft["entry"][1] < _HIGH_SHAFT_Y
            or not SHALLOW_IRON_Y <= shaft["lowest_y"] < shaft["entry"][1]):
        return False
    return (math.dist(cur, shaft["entry"]) <= 64 or math.dist(cur, shaft["lowest_pos"]) <= 8
            or (shaft["lowest_y"] <= cur[1] <= shaft["entry"][1]
                and (cur in shaft_waypoints(state, shaft, target_y=shaft["lowest_y"])
                     or (not shaft.get("route") and cur in checkpoint_iron_route(shaft)))))


def _spent_shallow_shaft(state: State, shaft: dict | None, dim: str) -> Cell | None:
    """浅铁井同层鱼骨已耗尽或井口仍在冷却时返回该井口，否则 None（C-1487）。

    `lowest_y <= SHALLOW_IRON_Y` 的井已经没有阶梯预算：复走一次只会在 Y=16 各层
    0/0 级空跑。`branch_index` 落盘在世界台账里，比进程内的井口冷却更耐用。
    """
    if shaft is None:
        return None
    low_y = int(shaft["lowest_y"])
    if low_y > SHALLOW_IRON_Y:
        return None
    entry = block_cell(shaft["entry"])
    branches = shaft.get("branch_index")
    rounds = branches.get(str(low_y), 0) if isinstance(branches, dict) else 0
    if isinstance(rounds, int) and rounds >= _IRON_BRANCH_ROUNDS:
        return entry
    if shaft_entry_cooling(state, entry, dimension=dim) or _iron_route_cooling(state, entry, dim):
        return entry
    return None


def _high_iron_context(state: State, cur: Cell) -> bool:
    dim = state.world_scope()[0]
    return dim == "overworld" and (cur[1] >= _HIGH_SHAFT_Y or _near_high_shaft(
        state, memo_for(state).get_mine_shaft(dimension=dim), cur,
    ))


def _iron_pick_deficit(state: State) -> int:
    ingots = state.count("iron_ingot")
    if 0 < ingots < _FIRST_PICK_INGOTS and best_pickaxe(state) in ("stone_pickaxe", "copper_pickaxe"):
        return _FIRST_PICK_INGOTS - ingots
    return 0


def _first_pick_batch(state: State) -> int:
    if (state.count("iron_ingot") < _FIRST_PICK_INGOTS
            and best_pickaxe(state) in ("stone_pickaxe", "copper_pickaxe")):
        return _FIRST_PICK_INGOTS
    return 0


def carried_iron_input_count(state: State) -> int:
    return sum(map(state.count, IRON_SMELTING_INPUTS)) + 9 * state.count("raw_iron_block")


@register
class SmeltIron(Skill):
    name = "smelt_iron"
    description = "采集暴露铁矿，缺矿时有界阶梯探矿，再安全熔炼取出铁锭"
    params = {
        "count": Param(int, "期望新增铁锭数（粗铁用完即止）", default=3, min=1, max=16),
        "async_lease": Param(bool, "多锭批次首锭快取，其余异步；关闭则等待整批", default=True),
        "collect_only": Param(bool, "只领取附近到期的铁锭租约，不采矿或投料", default=False, internal=True),
        "stock_only": Param(bool, "仅冶炼已携带的铁料，不探矿", default=False, internal=True),
    }
    goal = "acq:iron_ingot"
    verified = "live"
    furnace_scope = f"{goal}:furnace"
    allow_copper_handoff = True
    night_furnace = False
    covered_mining = False
    start_from_shelter = False
    _furnace_phase = False
    _mine_scope: str | None = None
    _copper_budget = COPPER_DIG_BUDGET

    def _handoff_to_copper(self, ex, state, pos, kind, **kwargs):
        if self.args["stock_only"]:
            return None
        if not self.allow_copper_handoff:
            if not state.inventory_dirty and state.count("raw_copper"):
                card_hit("C-473", "主目标推进中，收铁后不转装铜炉")
            return None
        return (yield from reuse_iron_furnace_for_copper(ex, state, pos, kind, **kwargs))

    @staticmethod
    def has_iron_input(state: "State") -> bool:
        return carried_iron_input_count(state) > 0

    @classmethod
    def has_furnace_work(cls, state: "State") -> bool:
        return cls.has_iron_input(state) or has_active_iron_lease(state)

    @classmethod
    def failure_scope(cls, goal: str, state: "State") -> str:
        if (shelter := mine_shelter_at_stance(state)) is not None:
            return mine_work_scope(cls.goal, shelter)
        return cls.furnace_scope if cls.has_furnace_work(state) else cls.goal

    @property
    def attempted_scope(self) -> str:
        if self._mine_scope is not None:
            return self._mine_scope
        return self.furnace_scope if self._furnace_phase or self.args["collect_only"] else self.goal

    @classmethod
    def prospecting_cooling(cls) -> bool:
        until = _COOLDOWN.get(cls.goal)
        return until is not None and time.time() < until

    def step(self, ex: "Executor", state: "State") -> bool:
        if self._flow is None:
            self._tool_failure = None
            self._window_deferred = False
        try:
            return super().step(ex, state)
        except IronWindowDeferred:
            self._window_deferred = True
            raise
        except MiningToolUnavailable:
            if self.attempted_scope == self.goal:
                self._tool_failure = state, {item: state.count(item) for item in STONE_OR_BETTER_PICKS}
            raise

    def mark_failed(self, *, cooldown_s: Optional[float] = None) -> None:
        if getattr(self, "_window_deferred", False):
            return  # A per-furnace defer must not cool down other iron pickups.
        super().mark_failed(cooldown_s=cooldown_s)
        if self.attempted_scope != self.goal:
            return  # Furnace failures do not replace a pending pick-replacement wake.
        _TOOL_COOLDOWNS.clear()
        if (failed := getattr(self, "_tool_failure", None)) is not None:
            state, counts = failed
            _TOOL_COOLDOWNS[state] = _COOLDOWN[self._fail_key()], counts
            self._tool_failure = None

    @classmethod
    def waiting_for_pick_replacement(cls, state: "State") -> bool:
        pending = _TOOL_COOLDOWNS.get(state)
        if pending is None:
            return False
        until, counts = pending
        if _COOLDOWN.get(cls.goal) != until or time.time() >= until:
            del _TOOL_COOLDOWNS[state]
        elif not state.inventory_dirty and any(state.count(item) > count for item, count in counts.items()):
            del _COOLDOWN[cls.goal]
            del _TOOL_COOLDOWNS[state]
        else:
            return True
        return False

    @classmethod
    def material_plan(cls, args: dict, state: "State") -> tuple[tuple[str, int, str], ...]:
        """Declare the current stock the planned batch can use; mined inputs enter later."""
        if args.get("collect_only") or mine_shelter_at_stance(state) is not None:
            return ()
        count = args.get("count", 3)
        if not args.get("stock_only"):
            count = min(count, _iron_pick_deficit(state) or count)
        materials = {}
        remaining = count
        for item in sorted(IRON_SMELTING_INPUTS, key=state.count, reverse=True):
            if (take := min(remaining, state.count(item))) > 0:
                materials[item] = take
                remaining -= take
        blocks = min(state.count("raw_iron_block"), math.ceil(remaining / 9))
        if blocks:
            materials["raw_iron_block"] = blocks
        fuels = _fuels_for(state)
        stock = {item: state.count(item) for item, _ in fuels}
        batch = min(count, count - remaining + 9 * blocks) or count
        for _ in range(batch):
            wood = _log_for_fuel(stock.__getitem__, fuels, batch)
            if wood is None:
                break
            log, plank = f"{wood}_log", f"{wood}_planks"
            materials[log] = materials.get(log, 0) + 1
            stock[log] -= 1
            stock[plank] += 4
        for item, qty, _ in _fuel_batches(stock.__getitem__, fuels, batch)[0]:
            materials[item] = materials.get(item, 0) + min(qty, state.count(item))
        return tuple((item, qty, "consume") for item, qty in materials.items() if qty)

    @classmethod
    def blocked(cls, state: "State") -> str:
        if (shelter := mine_shelter_at_stance(state)) is not None:
            return "" if mine_work_ready(state, state.st, shelter) else "封口矿段暂无可安全开凿的支线"
        return cls._start_check(state)[0]

    @classmethod
    def _start_check(cls, state: State) -> tuple[str, bool]:
        """Return the dispatch blocker and whether collection must stay in place."""
        waiting_for_pick = cls.waiting_for_pick_replacement(state)
        if has_ready_iron_lease(state):
            return "", False
        has_iron_input = cls.has_iron_input(state)
        if has_active_iron_lease(state):
            return "铁锭异步熔炉租约尚未就绪或暂缓回收", False
        if not has_iron_input and waiting_for_pick:
            return "等待补齐石镐或更好的镐", False
        if not has_iron_input and best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
            return "背包无粗铁且缺石镐或更好的镐（木镐、金镐不能采铁）", False
        if not any(state.count(n) for n, _ in _fuels_for(state)) and best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
            if not (has_iron_input and state.st.get("pos") and any(
                lease.consumer == COPPER_BATCH and eye_to_block_dist(state.st, lease.pos) <= STATION_EYE_REACH
                for lease in lease_book_for(state).active_leases(dimension=state.world_scope()[0])
            )):
                return "背包缺煤、木板或原木燃料，且无可采煤的镐", False
        st = state.st
        reason = _iron_work_block(state, st, has_iron_input=has_iron_input)
        if reason == _LOW_HP_PROSPECT_BLOCK:
            if _has_local_surface_iron(state, st):
                return "", True
            card_hit("C-742", "地表残血无甲无盾且无粗铁或近场露铁，拦在开井前")
        return reason, False

    def can_start(self, state: "State") -> bool:
        if self.args["collect_only"]:
            return mine_shelter_at_stance(state) is None and has_ready_iron_lease(state)
        if self.args["stock_only"] and (
            mine_shelter_at_stance(state) is not None
            or (not self.has_iron_input(state) and not has_ready_iron_lease(state))
        ):
            return False
        return super().can_start(state)

    @property
    def _long_trip(self):
        return (not self.night_furnace and not self.covered_mining
                and not self.args["stock_only"] and self.args["async_lease"] and self.args["count"] >= LONG_TRIP_COUNT)

    def _trip_target_count(self, state):
        count = self.args["count"]
        return count if self.args["collect_only"] or self.args["stock_only"] else min(
            count, _iron_pick_deficit(state) or count,
        )

    @property
    def _trip_restoring_pick(self):
        return self._trip_target < self.args["count"]

    def _prepare_trip_entry(self, ex, state, *, local_iron: _OreExclusions | None = None, target=None):
        scope, epoch = state.world_scope(), ex._preempt_epoch
        st = _halt_residual_motion(ex, state)
        if st.get("in_lava"):
            raise _dry_prospect_blocked("身处岩浆中无法向下开挖探矿阶梯，请先换干燥地形")
        if st.get("in_water") or st.get("submerged"):
            st = yield from _land_for_prospect(ex, state, st)
        st = _settle_prospect_landing(ex, state, st)
        ground = refresh_worksite(ex, state, status=st)
        _check_ore_context(ex, state, epoch, scope)
        if ground is not None:
            return ground
        st = state.st
        if local_iron is not None and dry_trip_status(st, state=state, client=ex.client) and st.get("on_ground") is True:
            if (yield from self._try_local_trip_iron(ex, state, st, local_iron, target=target)):
                return None  # Already holding input; use the normal smelting path, not a new shaft.
            st = state.st
        if (dry_trip_status(st, state=state, client=ex.client) and st.get("on_ground") is True
                and not is_underground_in_mine(ex, state)):
            cell = yield from _retry_surface_start(ex, state, st, lambda _: True, set(), radius=_TRIP_CANOPY_RADIUS)
            _check_ore_context(ex, state, epoch, scope)
            if cell is not None and (ground := refresh_worksite(ex, state)) is not None:
                card_hit("C-237", "离开树冠等非实底站位，确认干地后才探铁")
                return ground
        raise EnvBlocked(
            "探铁未找到可作业的干燥实底，暂挂后再选矿口", missing_predicate="dry_ground",
            searched_volume=f"当前落点及 {_TRIP_CANOPY_RADIUS} 格内的地表站位",
            wake_on="cooldown", retry_after_s=SURFACE_START_TTL_S,
        )

    def _try_local_trip_iron(self, ex, state, st, excluded, *, target, surface_only=False):
        scope, epoch = state.world_scope(), ex._preempt_epoch

        def check_work():
            _check_ore_context(ex, state, epoch, scope)
            if reason := _iron_work_block(
                state, state.st, has_iron_input=self.has_iron_input(state), surface_only=surface_only,
            ):
                raise _TripRetreat(reason)

        check_work()
        if self.has_iron_input(state):
            card_hit("C-459", "没有干燥开井站位，直接冶炼已有粗铁")
            return True
        candidates = self._ore_candidates(ex, state, excluded=excluded, in_reach_only=True, status=st)
        if not candidates:
            return False

        def guard(_):
            yield from ()
            check_work()
            return target == self.args["count"] or (
                state.count("raw_iron") + 9 * state.count("raw_iron_block") < target
            )

        rows = _observed_ore_rows(ex, candidates)
        yield from mine_reachable_ores_and_record(
            ex, state, blocks=rows, max_mine=target, eligible_ores=IRON_ORES,
            excluded=excluded.points, before_dig=guard,
        )
        state.refresh_inventory(ex.client)
        check_work()
        if self.has_iron_input(state):
            if not dry_trip_status(state.st, state=state, client=ex.client) or state.st.get("on_ground") is not True:
                raise _TripRetreat("拾取露矿后未确认安全落脚，保留已采粗铁")
            if surface_only:
                card_hit("C-742", "地表残血仅采到原地可达的露铁，不开井")
            else:
                card_hit("C-459", "没有干燥开井站位，采到原地可达的露铁后冶炼")
            return True
        return False

    def _begin_trip(self, ex, state, st, *, target=None):
        # New ingots and upgrades must not expand or shrink the current trip's goal.
        self._trip_target = self._trip_target_count(state) if target is None else target
        self._trip_scope, self._trip_epoch = state.world_scope(), ex._preempt_epoch
        self._trip_deadline = time.monotonic() + TRIP_MINING_SECONDS
        self._trip_lease = self._trip_portable = None
        self._trip_batch_attempt = self._trip_gear_attempt = None
        self._trip_smelted = 0
        self._trip_first_ingot = state.count("iron_ingot") > 0
        self._trip_took_copper_furnace = False
        self._trip_fuel_sites: set[Cell] = set()
        self._trip_fuel_digs = 0
        self._trip_links: dict[Cell, set[Cell]] = {}
        self._trip_return_path: set[Cell] = set()
        self._trip_walked: set[Cell] = set()
        self._trip_exit_y = _reference_surface_y(state, self._trip_scope[0])
        self._trip_origin = block_cell(st["pos"])
        self._trip_high_shaft = _high_iron_context(state, self._trip_origin)
        self._trip_underground = is_underground_in_mine(ex, state)
        self._anchor_trip(ex, state, self._trip_origin)

    def _anchor_trip(self, ex, state, origin):
        self._trip_walked.add(origin)
        if origin in self._trip_return_path:
            return
        if (not is_in_known_mine(state, origin) and has_open_mine_ceiling(ex, origin)
                and dry_footing(ex, origin, SOLID_SUPPORT, allow_cover=True, surface=origin[1] >= SURFACE_RETRY_Y)):
            self._trip_exit_y = origin[1]
            self._trip_return_path.add(origin)
            return
        paths = [tuple(map(block_cell, trail)) for trail in recorded_mine_waypoints(state)]
        for path in paths:
            for a, b in zip(path, path[1:]):
                self._link_trip(a, b)
        for path in paths:
            entry = path[0]
            if (entry[1] <= origin[1] or (self._trip_exit_y is not None and entry[1] < self._trip_exit_y - 3)
                    or not (route := self._trip_route(entry, origin))):
                continue
            if (has_open_mine_ceiling(ex, entry)
                    and dry_footing(ex, entry, SOLID_SUPPORT, allow_cover=True, surface=entry[1] >= SURFACE_RETRY_Y)
                    and all(dry_footing(ex, pos, SOLID_SUPPORT) for pos in route[1:])):
                self._trip_exit_y = entry[1]
                self._trip_return_path.update((entry, *route))
                card_hit("C-237", "续接已走过且重验实底的返程阶梯")
                break

    def _link_trip(self, a, b):
        if abs(a[1] - b[1]) <= 1 and abs(a[0] - b[0]) + abs(a[2] - b[2]) == 1:
            self._trip_links.setdefault(a, set()).add(b)
            self._trip_links.setdefault(b, set()).add(a)
            return True
        return False

    def _trip_landing(self, origin, landing):
        self._trip_walked.add(landing)
        if self._link_trip(origin, landing) and origin in self._trip_return_path:
            self._trip_return_path.add(landing)

    def _trip_route(self, start, goal):
        previous = {start: None}
        pending = deque([start])
        while pending and goal not in previous:
            cell = pending.popleft()
            for neighbor in sorted(self._trip_links.get(cell, ())):
                if neighbor not in previous:
                    previous[neighbor] = cell
                    pending.append(neighbor)
        if goal not in previous:
            return None
        route = []
        while goal != start:
            route.append(goal)
            goal = previous[goal]
        return route[::-1]

    def _trip_reserve(self, state, *, extra_depth=0):
        if block_cell(state.pos) in self._trip_return_path:
            return MIN_EXIT_USES
        reference = self._trip_exit_y
        if reference is None:
            reference = self._trip_origin[1] + SHALLOW_TRIP_DEPTH
        return max(MIN_EXIT_USES, 3 * (math.ceil(reference - state.pos[1]) + extra_depth))

    def _trip_protected(self):
        return {(x, y + dy, z) for x, y, z in self._trip_walked | self._trip_return_path
                for dy in (-1, 0, 1, 2)}

    def _trip_interrupted(self, ex, state, err=None):
        intent = state.safety_intent or {}
        if (state.world_scope() != self._trip_scope or ex._preempt_epoch != self._trip_epoch
                or state.in_safe_mode or state.st.get("alive") is False
                or (intent.get("severity") == "urgent" and time.monotonic() < intent.get("expires_at", math.inf))):
            return True
        if err is None:
            return False
        code, extra = failure(err)
        return (isinstance(err, (SmeltSafetyInterrupted, _UnsafeOreBatch)) or _is_ore_preemption(err, code)
                or code in {"dead", "not_ready", "not_connected", "wrong_server", "death_loop_cooldown"}
                or extra.get("dimension_changed") or extra.get("interrupted_by")
                or extra.get("cause") in {"hurt", "death", "server_changed"})

    def _trip_site(self, ex, state, status=None):
        st, blocker = check_trip_worksite(ex, state, status=status)
        if self._trip_interrupted(ex, state):
            raise SmeltSafetyInterrupted("探铁工作站被安全层中断")
        if blocker:
            raise _TripRetreat(blocker)
        if can_seal_mine(state, st):
            raise _SealIronAtNightfall("自家矿道已入夜，先就地封口再续采铁")
        return st

    def _replace_trip_pick(self, ex, state, reserve, protected):
        key = (block_cell(state.pos), trip_picks(state), state.count("cobblestone"), state.count("cobbled_deepslate"))
        if key == self._trip_gear_attempt:
            return False
        self._trip_gear_attempt = key
        return (yield from craft_trip_gear(ex, state, "stone_pickaxe", reserve=reserve, protected=protected))

    def _trip_work_block(self, state) -> str:
        if time.monotonic() >= self._trip_deadline:
            return "达到采掘时间边界，优先结清熔炉"
        if reason := _iron_work_block(state, state.st, has_iron_input=self.has_iron_input(state)):
            if reason == _LOW_HP_PROSPECT_BLOCK:
                card_hit("C-742", "长趟在地表达到残血线，停止下探")
            return reason
        if state.hp <= 10:
            card_hit("C-459", "长趟按 C-420 风险条件放行原先被血量拦住的采掘")
        return ""

    def _trip_guard(self, ex, state, *, cuts, descending=False, protected=(), prepare=True, reserve=None):
        self._trip_site(ex, state)
        state.refresh_inventory(ex.client)
        if reason := self._trip_work_block(state):
            raise _TripRetreat(reason)
        if reserve is None:
            reserve = self._trip_reserve(state, extra_depth=int(descending))
        uses = trip_picks(state)
        near_exit = (block_cell(state.pos) in self._trip_return_path and self._trip_exit_y is not None
                     and self._trip_exit_y - state.pos[1] < SHALLOW_TRIP_DEPTH)
        spare = sum(n >= MIN_EXIT_USES for n in uses) >= 2
        if prepare and (sum(uses) <= reserve + cuts or (descending and not spare)):
            needs_wear = sum(uses) < reserve + cuts
            if (yield from self._replace_trip_pick(ex, state, reserve, self._trip_protected() | set(protected))):
                uses = trip_picks(state)
                spare = sum(n >= MIN_EXIT_USES for n in uses) >= 2
                if needs_wear and sum(uses) >= reserve + cuts:
                    card_hit("C-611", "井下补成石镐，恢复切削与返程耐久后继续采掘")
        if descending and not (spare or near_exit):
            card_hit("C-237", "未验证备镐或近场返路，停止继续下探")
            raise _TripRetreat("缺少可确认的备镐，停止深探并补给")
        if sum(uses) < reserve + cuts:
            card_hit("C-237", "守住返程所需耐久，停止开凿")
            raise _TripRetreat("继续采掘将耗尽返程耐久")
        return reserve

    def _trip_total(self, state):
        return (self._trip_smelted + state.count("raw_iron") + 9 * state.count("raw_iron_block")
                + (self._trip_lease.count if self._trip_lease else 0))

    def _trip_batch_threshold(self, state):
        if self._trip_restoring_pick:
            return max(1, self._trip_target - self._trip_smelted)
        return _first_pick_batch(state) or FIRST_TRIP_BATCH

    def _trip_sweep(self, ex, state, excluded, *, max_mine, iron_only=False, blocks=None,
                    short_attempts=None, exclusions=None, step_radius=None):
        if self._trip_restoring_pick:
            max_mine = min(max_mine, self._trip_target - self._trip_total(state))
            if max_mine <= 0:
                return 0
        origin = block_cell(state.pos)
        threshold = self._trip_batch_threshold(state)
        high_scan = self._trip_high_shaft and iron_only and blocks is None
        targets = {} if high_scan and short_attempts is not None else None
        if high_scan:
            candidates = self._ore_candidates(
                ex, state, excluded=exclusions if exclusions is not None else _OreExclusions(points=set(excluded)),
                near_shallow=True, status=state.st, tunnel_targets=targets,
            )
            blocks = _observed_ore_rows(ex, candidates)
            if not blocks and not targets:
                return 0
        keep_open = self._trip_protected()
        retreat = None
        raw_before = state.count("raw_iron")
        reserve = self._trip_reserve(state)

        def new_batch():
            # Short-step sweeps must retrace before installing a worksite.
            return self._trip_lease is None and raw_before < threshold <= state.count("raw_iron")

        def guard(cell):
            nonlocal retreat
            at_origin = block_cell(state.pos) == origin
            if self._trip_total(state) >= self._trip_target or (new_batch() and not at_origin):
                return False
            try:
                yield from self._trip_guard(ex, state, cuts=1, protected=keep_open | {cell},
                                            prepare=at_origin, reserve=reserve)
            except _TripRetreat as err:
                retreat = err
                return False  # Return from temporary ore stances before handling the stop.
            if high_scan and eye_to_block_dist(origin, cell) > PROSPECT_RADIUS:
                card_hit("C-345", "长趟采铁走到干燥浅壁露铁的采掘站位")
            return True

        def after_mine():
            if self._trip_lease is not None:
                card_hit("C-237", "铁租约在途时继续采掘矿脉")
            elif new_batch() and block_cell(state.pos) == origin:
                yield from self._trip_checkpoint(ex, state, excluded)

        eligible = IRON_ORES if iron_only or self._trip_restoring_pick or not self._trip_first_ingot else None
        mined = 0
        if blocks is None or blocks:
            mined = yield from mine_reachable_ores_and_record(
                ex, state, blocks=blocks, allow_scan=blocks is None, scan_radius=8, max_mine=max_mine,
                excluded=excluded | keep_open, eligible_ores=eligible, allow_step=True,
                excluded_bonus_ores=COPPER_ORE_FAMILY,
                step_radius=step_radius if step_radius is not None else (_HIGH_ORE_RADIUS if high_scan else 6.0),
                before_dig=guard, after_mine=after_mine,
            )
        if retreat is not None:
            raise retreat
        if mined and new_batch():
            yield from self._trip_checkpoint(ex, state, excluded)
        if not mined and targets:
            return (yield from self._try_short_ore(
                ex, state, exclusions, targets, short_attempts, long_trip=True, max_mine=max_mine,
            ))
        if (not self._trip_restoring_pick and self._copper_budget >= 2
                and (mined or not iron_only) and self._trip_first_ingot
                and state.hp > 10 and time.monotonic() < self._trip_deadline
                and not self._trip_interrupted(ex, state)):
            spare_uses = sum(trip_picks(state)) - self._trip_reserve(state)
            yield from self._bonus_copper(ex, state, excluded=excluded | keep_open, max_attempts=spare_uses)
        return mined

    def _trip_first_fuel(self, ex, state, excluded, *, count):
        fuels = tuple(fuel for fuel in _fuels_for(state) if fuel[0] != "wooden_pickaxe")
        origin = block_cell(state.pos)
        need = count if self._trip_restoring_pick else 1
        if (len(self._trip_fuel_sites) >= 2 or origin in self._trip_fuel_sites
                or self._trip_fuel_digs >= 2 or _dense_iron_fuel(state) >= need):
            return
        known = query_harvestable_memo_ores(state, ("coal_ore",), max_dist=5)
        if not known and ((self._trip_first_ingot and not self._trip_restoring_pick)
                          or not _fuel_batches(state.count, fuels, need)[1]):
            return
        self._trip_fuel_sites.add(origin)
        deadline = time.monotonic() + 10.0
        reserve = self._trip_reserve(state)

        def guard(_):
            yield from ()
            return (not self._trip_interrupted(ex, state) and time.monotonic() < deadline
                    and sum(trip_picks(state)) > reserve and _dense_iron_fuel(state) < need
                    and bool(known or _fuel_batches(state.count, fuels, need)[1]))

        for step in mine_reachable_ores_and_record(
            ex, state, scan_radius=5, allow_scan=True, eligible_ores=_COAL_ORES,
            candidates=known,
            excluded=excluded | self._trip_protected(), max_mine=2 - self._trip_fuel_digs, before_dig=guard,
            allow_step=True, step_radius=3.5,
        ):
            if step["op"] == "dig":
                self._trip_fuel_digs += 1
                if (step.get("result") or {}).get("dug") in _COAL_ORES:
                    card_hit("C-237", "首锭前有界补采近场燃料")
                    if known:
                        card_hit("C-1343", "原 C-1316：长途采铁在已记裸煤作业面顺手补燃料")
            yield step

    def start_smelt_lease(self, ex, state, *, count, retreat=False):
        st = self._trip_site(ex, state)
        book = lease_book_for(state)
        dim, origin = self._trip_scope[0], block_cell(st["pos"])
        reserve, keep_open = self._trip_reserve(state), self._trip_protected()

        def stock(item):
            have = state.count(item)
            if item == "wooden_pickaxe":
                return 0
            if not retreat:
                if item.endswith("_planks"):
                    return max(0, have - (0 if state.count("crafting_table") else 4)
                               - (2 if state.count("stick") < 2 else 0))
                if item.endswith("_log") or item == "bamboo_block":
                    return max(0, have - 1)
                if item == "stick":
                    return max(0, have - 2)
            return have

        fuels = _fuels_for(state)
        if not _fuel_batches(stock, fuels, count)[0]:
            return False
        kinds = stations_for_item("raw_iron")

        def available(pos):
            if _furnace_cell_blocked(state, "window_view", pos):
                return False
            lease = book.get_lease(pos, dimension=dim)
            return ((lease is None or lease.consumer == COPPER_BATCH)
                    and not book.iron_approach_deferred(pos, dimension=dim, origin=origin)
                    and book.unleased_iron_window_retry_mode(pos, origin, scope=self._trip_scope) != "deferred")

        station = yield from trip_furnace(ex, state, kinds, reserve=reserve, protected=keep_open, available=available)
        if station is None and not any(state.count(kind) for kind in kinds):
            if (yield from craft_trip_gear(ex, state, "furnace", reserve=reserve, protected=keep_open)):
                station = yield from trip_furnace(
                    ex, state, kinds, reserve=reserve, protected=keep_open, available=available,
                )
        if station is None or not (plans := _fuel_batches(stock, fuels, count)[0]):
            return False
        pos, kind, placed = station
        target = {"pos": pos}
        try:
            view = yield from _inspect_station(ex, state, target, station_kind=kind)
        except Replan as err:
            if window_open_timeout(err) is not None:
                book.record_unleased_iron_window_timeout(pos, origin, scope=self._trip_scope)
                raise IronWindowDeferred(str(err)) from err
            raise
        book.clear_unleased_iron_window_backoff(pos, scope=self._trip_scope)
        copper_lease = book.get_lease(pos, dimension=dim)
        took_copper_furnace = _is_copper_furnace(view, copper_lease)
        if took_copper_furnace:
            view = yield from give_iron_priority(ex, state, pos, kind, view, copper_lease)
        if window_section(view, "input"):
            return False
        if window_amount(view, "output", "iron_ingot"):
            before = state.count("iron_ingot")
            result = yield from _collect_station(
                ex, state, target, item="iron_ingot", view=view, station_kind=kind, require_empty=True,
            )
            self._trip_smelted += max(0, state.count("iron_ingot") - before)
            self._trip_first_ingot |= state.count("iron_ingot") > 0
            view = result["view"]
        elif window_section(view, "output"):
            return False
        fuel, fuel_count, batch = plans[0]
        if self._trip_restoring_pick:
            batch = min(batch, self._trip_target - self._trip_smelted)
            if batch <= 0:
                return False  # Existing output covered the shortfall without loading a batch.
            card_hit("C-682", f"长趟按铁镐缺口就地投炉 {batch} 块")
        burn_fuel = known_burn_fuel(view, None, fuel)
        self._trip_lease_since = _smelt_event_cursor(ex, state)
        self._trip_lease = self._phase_lease = lease = yield from load_and_lease(
            ex, state, pos, input_item="raw_iron", count=batch, fuel_item=fuel, fuel_count=fuel_count,
            station_kind=kind, consumer=self.name, view=view, replace_fuel=True, burn_fuel=burn_fuel,
            check_safety=lambda: self._trip_site(ex, state),
        )
        if fuel in _FALLBACK_FUEL_NAMES:
            card_hit("C-1250", f"长趟铁炉装入兜底燃料 {fuel}")
        self._trip_took_copper_furnace = took_copper_furnace
        self._trip_station_anchor = origin
        if placed:
            self._trip_portable = lease.pos
        card_hit("C-237", f"长趟就地开启铁租约：{batch} 块")
        yield rec("smelt_lease_started", {"pos": list(lease.pos), "count": batch,
                  "ready_at": lease.ready_at, "station_kind": kind}, reason="long_iron_trip")
        return True

    def _trip_walk_to(self, ex, state, target):
        origin = block_cell(state.pos)
        if target == origin:
            return True
        if origin[1] == target[1] and (yield from walk_dry_ore_route(ex, state, target)):
            return True
        route = self._trip_route(block_cell(state.pos), target)
        if route is None or len(route) > 24:
            return False
        for cell in route:
            self._trip_site(ex, state)
            if not dry_footing(ex, cell, SOLID_SUPPORT, allow_cover=True):
                return False
            st = yield from move_local(ex, state, [cell[0] + .5, cell[1], cell[2] + .5],
                                       rng=0, max_distance=2, retries=0, stop_on=("hurt", "death"))
            if block_cell(self._trip_site(ex, state, st)["pos"]) != cell:
                return False
        return True

    def _trip_upgrade(self, ex, state, excluded):
        if not is_underground_in_mine(ex, state):
            return
        reserve, keep_open = self._trip_reserve(state), self._trip_protected()
        upgraded = False
        if state.count("iron_ingot") >= IRON_PICK_INGOTS and iron_pick_replacement_urgent(state):
            upgraded = yield from craft_trip_gear(ex, state, "iron_pickaxe", reserve=reserve, protected=keep_open)
        if iron_pick_count(state) and not iron_pick_replacement_urgent(state) and state.count("iron_ingot"):
            gear = next_early_iron_gear(state)
            if gear is not None:
                if (yield from craft_trip_gear(ex, state, gear, reserve=reserve, protected=keep_open)):
                    card_hit("C-611", f"井下把铁锭优先制成 {gear}")
            elif not state.count("iron_boots"):
                feet = (state.inventory.get("armor") or {}).get("feet") or {}
                if bare(feet.get("name")) not in ("iron_boots", "diamond_boots", "netherite_boots"):
                    yield from craft_trip_gear(ex, state, "iron_boots", reserve=reserve, protected=keep_open)
        if not upgraded:
            return
        omit = excluded | keep_open
        hits = query_harvestable_memo_ores(state, _UPGRADE_ORES, max_dist=6.0, excluded=omit)

        def guard(_):
            yield from ()
            return (not self._trip_interrupted(ex, state) and sum(trip_picks(state)) > reserve
                    and not self._trip_work_block(state))

        if hits and (mined := (yield from mine_reachable_ores_and_record(
            ex, state, candidates=hits, excluded=omit, max_mine=12, before_dig=guard, allow_step=True,
        ))):
            card_hit("C-237", "井下铁镐升级后实采已记录的高镐级矿")
            yield rec("ore_memo_reharvest", count=mined)

    def _trip_take_batch(self, ex, state, excluded, *, wait=False, retreat=False, resume=True):
        lease = self._trip_lease
        st = self._trip_site(ex, state)
        origin = block_cell(st["pos"])
        if not can_reach_block(ex, st, lease.pos, reach=STATION_EYE_REACH, reject_waterlogged=True):
            if not (yield from self._trip_walk_to(ex, state, self._trip_station_anchor)):
                raise _TripRetreat("熔炉没有已核验的短程干路，保留租约")
            if not can_reach_block(ex, self._trip_site(ex, state), lease.pos, reach=STATION_EYE_REACH,
                                   reject_waterlogged=True):
                raise _TripRetreat("失去熔炉视线，保留租约")
        before = state.count("iron_ingot")
        had_bucket = lease.returns_empty_bucket
        if wait:
            yield from self._poll_and_take(
                ex, state, list(lease.pos), {"pos": list(lease.pos)}, lease.count, since=self._trip_lease_since,
                station_kind=lease.station_kind, first_lease=lease,
                worksite_check=lambda status: self._trip_site(ex, state, status),
            )
        else:
            yield from collect_leased(ex, state, lease, check_safety=lambda: self._trip_site(ex, state))
        gained = max(0, state.count("iron_ingot") - before)
        self._trip_smelted += gained
        self._trip_first_ingot |= gained > 0
        if lease_book_for(state).get_lease(lease.pos, dimension=lease.dimension) is not lease:
            self._trip_lease = None
        if not retreat and gained and not self._trip_restoring_pick:
            yield from self._trip_upgrade(ex, state, excluded)
        if (self._trip_lease is None and gained and not resume and not retreat
                and not self._trip_restoring_pick and not self._trip_took_copper_furnace):
            yield from self._handoff_to_copper(
                ex, state, lease.pos, lease.station_kind, dimension=lease.dimension, burn_fuel=lease.burn_fuel,
            )
        portable = self._trip_portable == lease.pos
        last_batch = (not resume and not retreat
                      and (self._trip_smelted >= self._trip_target or not self.has_iron_input(state)))
        if (self._trip_lease is None and (portable or last_batch)
                and (gained or (had_bucket and not lease.returns_empty_bucket))
                and sum(trip_picks(state)) > self._trip_reserve(state)):
            if (yield from reclaim_empty_furnace(
                ex, state, lease.station_kind, lease.pos, scope=self._trip_scope, newly_placed=portable,
            )) and portable:
                self._trip_portable = None
        if resume and not (yield from self._trip_walk_to(ex, state, origin)):
            raise _TripRetreat("收铁后无法安全返回采矿站位")

    def _trip_checkpoint(self, ex, state, excluded):
        st = self._trip_site(ex, state)
        if (lease := self._trip_lease) is not None:
            far = eye_to_block_dist(st, lease.pos) >= 10.0
            if far or (time.monotonic() >= lease.ready_at and not lease_book_for(state).iron_window_deferred(lease)):
                yield from self._trip_take_batch(ex, state, excluded, wait=far)
            return
        if state.count("raw_iron_block"):
            target = self._trip_target - self._trip_smelted if self._trip_restoring_pick else None
            yield from self._unpack_raw_iron_blocks(ex, state, target=target)
        raw = state.count("raw_iron")
        threshold = self._trip_batch_threshold(state)
        if raw >= threshold:
            count = min(raw, self._trip_target - self._trip_smelted)
            key = (block_cell(st["pos"]), count, tuple(state.count(n) for n, _ in _fuels_for(state)))
            if count > 0 and key != self._trip_batch_attempt:
                self._trip_batch_attempt = key
                yield from self._trip_first_fuel(ex, state, excluded, count=count)
                started = yield from self.start_smelt_lease(ex, state, count=count)
                if started and not self._trip_restoring_pick and raw < FIRST_TRIP_BATCH:
                    if self._trip_high_shaft:
                        card_hit("C-345", "长趟采铁已提前投炉首批铁镐用铁")
                    else:
                        card_hit("C-514", "普通矿井长趟采铁攒到 3 块粗铁即投炉")

    def _finish_trip_smelting(self, ex, state, excluded, *, retreat):
        if self._trip_lease is not None:
            yield from self._trip_take_batch(ex, state, excluded, wait=True, retreat=retreat, resume=False)
            if self._trip_lease is not None:
                return
        goal = self._trip_target
        if retreat:
            goal = min(goal, self._trip_smelted + 1) if self._trip_restoring_pick else self._trip_smelted + 1
        if state.count("raw_iron_block"):
            target = goal - self._trip_smelted if self._trip_restoring_pick else None
            yield from self._unpack_raw_iron_blocks(ex, state, target=target)
        while (count := min(goal - self._trip_smelted, state.count("raw_iron"))) > 0:
            yield from self._trip_first_fuel(ex, state, excluded, count=count)
            started = yield from self.start_smelt_lease(ex, state, count=count, retreat=retreat)
            if not started and not retreat and (not self._trip_restoring_pick or self._trip_smelted < goal):
                started = yield from self.start_smelt_lease(
                    ex, state, count=count if self._trip_restoring_pick else 1, retreat=True,
                )
            if not started:
                if self._trip_restoring_pick and self._trip_smelted >= goal:
                    return
                raise _TripRetreat("缺燃料或安全炉位，保留已采粗铁")
            before = self._trip_smelted
            yield from self._trip_take_batch(ex, state, excluded, wait=True, retreat=retreat, resume=False)
            if retreat and self._trip_smelted > before:
                card_hit("C-237", "触线撤退前就地取出至少一锭铁")
            if self._trip_smelted == before or self._trip_lease is not None:
                break

    def _collect_long(self, ex, state, excluded):
        short_attempts = {}
        for _ in range(self._trip_target + MAX_ORE_ROUTE_FAILURES):
            self._trip_site(ex, state)
            if self._trip_restoring_pick and self._trip_total(state) >= self._trip_target:
                return
            if reason := self._trip_work_block(state):
                raise _TripRetreat(reason)
            yield from self._trip_checkpoint(ex, state, excluded.points)
            if self._trip_total(state) >= self._trip_target:
                return
            if (yield from self._trip_sweep(
                ex, state, excluded.points, max_mine=12, iron_only=True,
                short_attempts=short_attempts, exclusions=excluded,
            )):
                continue
            before_prospect = self._trip_total(state)
            before_short = sum(short_attempts.values())
            candidates = yield from self._prospect(
                ex, state, excluded, in_reach_only=True, checked_wide_shallow=True, short_attempts=short_attempts,
            )
            if self._trip_total(state) >= self._trip_target:
                return
            if not candidates:
                if self._trip_total(state) > before_prospect or sum(short_attempts.values()) > before_short:
                    continue  # Sweep the rest of the exposed vein before another cut.
                raise _TripRetreat("探矿无下一块可采铁，先结清熔炉")
            rows = _observed_ore_rows(ex, candidates)
            if not (yield from self._trip_sweep(ex, state, excluded.points, max_mine=12, iron_only=True, blocks=rows)):
                for pos in candidates:
                    cell = block_cell(pos)
                    if cell not in excluded.points and not can_reach_block(ex, state.st, cell, reach=MINING_REACH):
                        excluded.walk_failed.add(cell)
                    excluded.points.add(cell)
        raise _TripRetreat("探采次数触线，先就地烧铁")

    def _run_long_trip(self, ex, state, *, target):
        excluded = _session_excluded_for(ex.client, state)
        entry = yield from self._prepare_trip_entry(ex, state, local_iron=excluded, target=target)
        if entry is None:
            return False
        yield from prepare_mine_water(ex, state, entry)
        entry = state.st
        self._begin_trip(ex, state, entry, target=target)
        error = None
        try:
            yield from self._collect_long(ex, state, excluded)
        except (EnvBlocked, MiningToolUnavailable, MineStepUnsafe, IronWindowDeferred, LocalMoveMiss) as err:
            if self._trip_interrupted(ex, state, err):
                raise
            error = err
            yield rec("iron_trip_stop", reason=str(err))
        state.refresh_inventory(ex.client)
        if not isinstance(error, IronWindowDeferred) and (self.has_iron_input(state) or self._trip_lease):
            try:
                yield from self._finish_trip_smelting(ex, state, excluded.points, retreat=error is not None)
            except (Replan, ApiError) as err:
                if self._trip_interrupted(ex, state, err):
                    raise
                self._furnace_phase = True
                error = error or err
                yield rec("iron_trip_smelt_deferred", reason=str(err))
        local_shaft_failure = (
            isinstance(error, (_IronShaftBlocked, MiningToolUnavailable))
            or isinstance(error, MineStepUnsafe) and error.stage == "cut"
        )
        keep_working = local_shaft_failure and bool(recorded_workings(state, state.pos))
        if (error is not None and not isinstance(error, (_IronBranchIncomplete, _IronRibsEmpty))
                and not keep_working
                and (self._trip_underground or len(self._trip_walked) > 1)
                and (self._trip_exit_y is None or state.pos[1] < self._trip_exit_y - 4)
                and not self._trip_interrupted(ex, state) and (st := refresh_worksite(ex, state)) is not None):
            if can_seal_mine(state, st):
                raise _SealIronAtNightfall("触线时自家矿道已入夜，先就地封口再续采铁")
            card_hit("C-237", "触线保存炉内进度后沿现有矿道返程")
            try:
                if not (yield from return_to_surface_from_mine(ex, state, target_y=self._trip_exit_y)):
                    yield rec("iron_trip_exit_deferred", reason="未确认返表")
            except (Replan, ApiError) as err:
                if self._trip_interrupted(ex, state, err):
                    raise
                yield rec("iron_trip_exit_deferred", reason=str(err))
        if not self._trip_smelted and self._trip_lease is None:
            raise error or _TripRetreat("长趟采铁未取得铁锭或在途租约")
        return True

    def _unpack_raw_iron_blocks(self, ex: "Executor", state: "State", *, target: int | None = None) -> Iterator[dict]:
        deficit = max(0, (self.args["count"] if target is None else target) - state.count("raw_iron"))
        for _ in range(min(state.count("raw_iron_block"), math.ceil(deficit / 9))):
            before = state.count("raw_iron")
            yield rec("craft", ex.craft("raw_iron", 1), item="raw_iron")
            state.refresh_inventory(ex.client)
            if state.count("raw_iron") <= before:
                raise Replan("拆解 raw_iron_block 后背包 raw_iron 未增加")

    def _bonus_copper(
        self, ex: "Executor", state: "State", *, excluded: Collection[Cell],
        max_attempts: int = COPPER_DIG_BUDGET,
    ) -> Iterator[dict]:
        budget = min(self._copper_budget, max_attempts)
        if budget >= 2:
            attempts = yield from collect_bonus_copper(ex, state, budget=budget, excluded=excluded)
            self._copper_budget -= attempts

    def _cut_to_near_iron(
        self, ex: Executor, state: State, target: Cell, *, start: Sequence[float],
        epoch: int, scope: tuple[str, int, int], same_level: bool = False,
    ) -> Generator[dict, None, dict | None]:
        dim = scope[0]
        if dim != "overworld" or state.is_in_sealed_shelter() or ore_drift_cooling(state, target, dim):
            return None
        surface_route = start[1] >= _SURFACE_Y and not any(
            block_cell(trail[-1]) == block_cell(start) and trail[0][1] > trail[-1][1]
            for trail in recorded_mine_waypoints(state)
        )
        if surface_route and not (same_level and state.count("cobblestone")):
            return None
        status = state.refresh_status(ex.client, max_age_s=0)
        _check_ore_context(ex, state, epoch, scope)
        if (not iron_reentry_stance_safe(status) or state.in_safe_mode
                or not _near_drift_target(status["pos"], target)
                or not _confirmed_drift_ore(ex, state, target, dim)):
            return None
        status = _halt_residual_motion(ex, state)
        _check_ore_context(ex, state, epoch, scope)
        if not iron_reentry_stance_safe(status) or not _near_drift_target(status["pos"], target):
            return None
        origin = block_cell(status["pos"])
        waypoints = [status["pos"]]
        protected = {(x, y - 1, z) for trail in recorded_mine_waypoints(state)
                     for x, y, z in map(block_cell, trail)}
        if self._long_trip:
            protected.update(self._trip_protected())
        known_air: set[Cell] = set()
        hit = False
        hp, hurt_at = state.hp, state.last_hurt_at

        def safe_stance(st: dict, expected: Cell) -> bool:
            _check_ore_context(ex, state, epoch, scope)
            return (iron_reentry_stance_safe(st) and not state.in_safe_mode
                    and state.hp >= hp and state.last_hurt_at <= hurt_at
                    and block_cell(st["pos"]) == expected and dry_footing(ex, expected, SOLID_SUPPORT))

        def cut_protected(st: dict, cut: Cell) -> bool:
            return (cut == target or cut in protected or _protected(state, cut)
                    or overlaps_player_aabb(st["pos"], cut))

        def before_action(st: dict, cut: Cell | None) -> None:
            nonlocal hit
            if not safe_stance(st, origin):
                raise _UnsafeOreBatch("近铁横切站位或安全状态变化")
            if cut is not None and cut_protected(st, cut):
                raise MineStepUnsafe("cut", "近铁横切保留目标矿与原矿道承重")
            if cut is not None and surface_route:
                raise MineStepUnsafe("cut", "地表露铁绕路只允许垫已观察到的一格缺口，不开挖")
            if self._long_trip and (reason := self._trip_work_block(state)):
                raise _TripRetreat(reason)
            _check_ore_context(ex, state, epoch, scope)
            if not hit and cut is not None:
                card_hit("C-501", "到矿寻路失败，沿实见露铁方向切安全短巷")
                if same_level:
                    card_hit("C-1343", "原 C-1316：露铁短跳失败后，开挖已核验的同层净空")
                hit = True

        def keep_pick(_cut: Cell) -> Generator[dict, None, bool]:
            # Leave a use for the observed ore, in addition to the exit reserve.
            if self._long_trip:
                yield from self._trip_guard(ex, state, cuts=2, prepare=False)
                return True
            yield from ()
            uses = trip_picks(state)
            # Missing durability is tolerated by the existing mining primitives.
            return not uses or sum(uses) >= MIN_EXIT_USES + 2

        def dry_faces(cell: Cell) -> bool:
            x, y, z = cell
            faces = [(x + dx, y + dy, z + dz) for dx, dy, dz in _ORE_FACES]
            blocks = mining_blocks(ex, faces, force=True)
            return (all(block.get("name") and not matches_fluid(block) for block in blocks.values())
                    and not _is_falling_block(bare(blocks[(x, y + 1, z)].get("name"))))

        def guard_clear(cut: Cell) -> Generator[dict, None, bool]:
            if not self._long_trip:
                state.refresh_inventory(ex.client)
            block = mining_block(ex, cut, force=True, dimension=dim)
            return (bare(block.get("name")) in SOLID_SUPPORT and block.get("diggable") is not False
                    and not matches_fluid(block) and dry_faces(cut) and (yield from keep_pick(cut)))

        def guard_pickup(st: dict) -> Generator[dict, None, dict]:
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
            try:
                checked = yield from ensure_ore_pickup_space(ex, state, "raw_iron", st, epoch=epoch, scope=scope)
            except OrePickupFull:
                card_hit("C-501", "近铁短巷没有粗铁拾取空间，保留露铁")
                raise
            if checked is not st and not safe_stance(checked, origin):
                raise _UnsafeOreBatch("近铁清包后未确认原站位")
            return checked

        def advance_level(landing: Cell, *, require_repair: bool):
            if require_repair:
                x, y, z = landing
                floor, head = (x, y - 1, z), (x, y + 1, z)
                blocks = mining_blocks(ex, (floor, landing, head), dimension=dim, force=True)
                if floor not in protected and bare(blocks.get(floor, {}).get("name")) in AIR - {"void_air"}:
                    before_action(state.st, None)
                    if not (yield from place_one_cell_bridge(ex, state, floor, gap_kind="air")):
                        raise MineStepUnsafe("cut", "未确认可垫的干燥单格缺口")
                elif surface_route or not any(
                    bare(blocks.get(cell, {}).get("name")) in SOLID_SUPPORT for cell in (landing, head)
                ):
                    raise MineStepUnsafe("cut", "没有实见的阻挡岩壁或可垫缺口，不重走失败路径")
            yield from horizontal_step(
                ex, state, landing, before_dig=keep_pick, before_action=before_action,
                protected=protected, avoid_caves=False, plug_caves=False, known_air=known_air,
            )

        if not safe_stance(status, origin):
            return None
        status = yield from guard_pickup(status)
        reach_mod = _reach_mod()
        # The long-trip collector digs without server-side approach or pickup.
        dig_reach = _ORE_BATCH_REACH if self._long_trip else MINING_REACH
        try:
            for step in range(_IRON_DRIFT_STEPS + 1):
                x, y, z = origin
                protected.add((x, y - 1, z))
                if not under_feet(status["pos"], target) and eye_to_block_dist(status, target) <= MINING_REACH:
                    if not _confirmed_drift_ore(ex, state, target, dim) or not dry_faces(target):
                        return None
                    reachable = can_reach_block(ex, status, target, reach=MINING_REACH, reject_waterlogged=True)
                    if not reachable and reach_mod is not None and not surface_route:
                        with closing(reach_mod.clear_line_of_sight(
                            ex, state, target, max_clear=2, reach=API_DIG_EYE_REACH,
                            protected_fn=lambda cut: cut_protected(state.st, block_cell(cut)),
                            check_stance=lambda st: before_action(st, None), before_dig=guard_clear,
                        )) as clearance:
                            for record in clearance:
                                result = record.get("result") or {}
                                if record["op"] == "dig" and result.get("dug"):
                                    card_hit("C-501", "眼距内清开露铁的挡视岩块")
                                yield record
                                _check_ore_context(ex, state, epoch, scope)
                                _check_ore_receipt(result)
                        status = state.refresh_status(ex.client, max_age_s=0)
                        if not safe_stance(status, origin):
                            raise _UnsafeOreBatch("近铁清障后未确认原站位")
                        reachable = can_reach_block(ex, status, target, reach=MINING_REACH, reject_waterlogged=True)
                        if reachable and (not _confirmed_drift_ore(ex, state, target, dim) or not dry_faces(target)):
                            return None
                    if reachable and eye_to_block_dist(status, target) <= dig_reach:
                        checked = yield from guard_pickup(status)
                        if checked is not status and (
                            not can_reach_block(ex, checked, target, reach=dig_reach, reject_waterlogged=True)
                            or not _confirmed_drift_ore(ex, state, target, dim) or not dry_faces(target)
                        ):
                            return None
                        return checked
                dx, dz = target[0] - x, target[2] - z
                if step == _IRON_DRIFT_STEPS or not (dx or dz):
                    break
                x_axis = (1 if dx > 0 else -1 if dx < 0 else 0, 0)
                z_axis = (0, 1 if dz > 0 else -1 if dz < 0 else 0)
                axes = (x_axis, z_axis) if abs(dx) >= abs(dz) else (z_axis, x_axis)
                known_air.update(((x, y, z), (x, y + 1, z)))
                for index, (sx, sz) in enumerate(axes):
                    nx, nz = x + sx, z + sz
                    if not (sx or sz) or (nx, nz) == (target[0], target[2]):
                        continue  # Never cut the target as rock cover or stand on it.
                    down = (nx, y - 1, nz)
                    if (not same_level and y > target[1] and down not in protected and safe_mine_column(ex, down)
                            and not column_touches_natural_cave(ex, down, known_air=known_air, prev_cell=origin)):
                        landing = down
                        advance = mine_step(ex, state, landing, before_dig=keep_pick, before_action=before_action,
                                            collect_ores=(), plug_caves=False, known_air=known_air)
                    else:
                        landing = (nx, y, nz)
                        advance = advance_level(landing, require_repair=same_level and step == 0)
                    stepped = False
                    step_error = None
                    try:
                        with closing(advance):
                            for record in advance:
                                if record["op"] == "move_to" and record.get("pos") is not None:
                                    stepped |= block_cell(record["pos"]) == landing
                                yield record
                                _check_ore_context(ex, state, epoch, scope)
                                _check_ore_receipt(record.get("result") or {})
                    except Replan as err:
                        code, _ = failure(err)
                        landing_miss = (code == "replan"
                                        or isinstance(err, MineStepUnsafe) and err.stage in ("move", "landed"))
                        if not stepped or not landing_miss or _is_ore_preemption(err, code):
                            if (not isinstance(err, (MineStepUnsafe, MineStepRouteCooling))
                                    and code != "protected_region"):
                                raise
                            status = state.refresh_status(ex.client, max_age_s=0)
                            if not safe_stance(status, origin):
                                raise _UnsafeOreBatch("近铁横切中断后未确认原站位")
                            continue
                        step_error = err
                    status = state.refresh_status(ex.client, max_age_s=0)
                    if not safe_stance(status, landing):
                        if (state.hp < hp or state.last_hurt_at > hurt_at or state.in_safe_mode
                                or not (yield from retreat_ore_drift(
                                    ex, state, status, waypoints[-1], target, dim=dim, scope=scope, epoch=epoch,
                                ))):
                            raise _UnsafeOreBatch("近铁横切未确认干燥实底落脚")
                        card_hit("C-1206", "近铁横切未确认落脚，退回上一矿道格并冷却露铁")
                        return None
                    if step_error is not None:
                        raise step_error
                    if index:
                        card_hit("C-809", "近铁横切主轴受阻，确认次轴干燥落脚")
                    if self._long_trip:
                        self._trip_landing(origin, landing)
                    origin = landing
                    waypoints.append(status["pos"])
                    break
                else:
                    break
        finally:
            if len(waypoints) > 1:
                record_mine_trail(state, waypoints, scope=scope, extend=True, dry_descent=True, allow_level=True)
        return None

    def _memo_iron_cut(self, ex, state, target, excluded) -> Generator[dict, None, bool]:
        """C-1523：按台账铁矿开同层封闭短隧；安全与长趟预算仍由本技能把关。"""
        long_trip = self._long_trip and not state.is_in_sealed_shelter()

        def guard(cell):
            if long_trip:
                yield from self._trip_guard(ex, state, cuts=1, protected=(cell,), prepare=False)
                return True
            yield from ()
            st = state.refresh_status(ex.client, max_age_s=0)
            if (st.get("alive") is False or st.get("ready") is False or not _batch_footing(st)
                    or state.in_safe_mode or (state.safety_intent or {}).get("severity") == "urgent"):
                return False
            state.refresh_inventory(ex.client)
            if sum(trip_picks(state)) <= MIN_EXIT_USES + 1:
                card_hit("C-1523", "台账短隧保留返程耐久后停止")
                return False
            return True

        return (yield from approach_memo_iron(
            ex, state, block_cell(target), excluded=excluded.points,
            reach=_ORE_BATCH_REACH if long_trip else MINING_REACH, before_cut=guard,
            fatal=(SmeltSafetyInterrupted,),
        ))

    def _trip_near_iron(self, ex, state, status, excluded, resume_target, *, epoch, scope):
        """Try the normal dry walk first; spend rock cuts only on a confirmed target."""
        if not iron_reentry_stance_safe(status):
            return None
        cur = status["pos"]
        dim = scope[0]
        target = resume_target
        if (target is None or (target in excluded.points and target not in excluded.walk_failed)
                or ore_drift_cooling(state, target, dim)
                or not _near_drift_target(cur, target) or not _confirmed_drift_ore(ex, state, target, dim)):
            candidates = self._ore_candidates(
                ex, state, status=status, excluded=excluded, radius=_IRON_DRIFT_RANGE, max_dy=_IRON_DRIFT_DY,
            )
            target = next((cell for pos in candidates if _near_drift_target(cur, cell := block_cell(pos))
                           and _confirmed_drift_ore(ex, state, cell, dim)), None)
        if target is None or target in self._trip_protected():
            return None
        pos = list(target)
        if not can_reach_block(ex, status, target, reach=_ORE_BATCH_REACH, reject_waterlogged=True):
            mined = yield from self._trip_sweep(
                ex, state, excluded.points - {target}, max_mine=1, iron_only=True,
                blocks=_observed_ore_rows(ex, [pos]), step_radius=_IRON_DRIFT_RANGE,
            )
            _check_ore_context(ex, state, epoch, scope)
            if mined:
                return []
            if block_cell(state.pos) != block_cell(cur):
                raise _TripRetreat("短步寻矿后未回到原干燥站位")
            if not (yield from self._cut_to_near_iron(ex, state, target, start=cur, epoch=epoch, scope=scope)):
                if ore_drift_cooling(state, target, dim):
                    return None
                distance = eye_to_block_dist(state.st, target)
                previous = eye_to_block_dist(status, target)
                if distance < previous and distance <= MINING_REACH + 1.5:
                    card_hit("C-501", "短巷已推进到近场，保留露铁供后续复查")
                    excluded.points.discard(target)
                    excluded.walk_failed.discard(target)
                elif distance >= previous:
                    excluded.points.add(target)
                    excluded.walk_failed.add(target)
                return None
        excluded.points.discard(target)
        excluded.walk_failed.discard(target)
        return [pos]

    def _mine(
        self, ex: "Executor", state: "State", pos, ores, drop: str, *,
        candidates: Sequence[Sequence[int]] = (), excluded: _OreExclusions | None = None,
        max_blocks: int = 1, allow_surplus: bool = True, allow_drift: bool = False,
    ) -> Iterator[dict]:
        epoch = ex._preempt_epoch
        status = state.refresh_status(ex.client, max_age_s=0)
        scope = state.world_scope()
        _check_ore_context(ex, state, epoch, scope)
        dimension = status.get("dimension")
        dim_name = str(dimension or "overworld")
        cur = status.get("pos") or state.pos
        stance = status if status.get("pos") is not None else cur
        approach_start = cur
        landed = cleared = False
        walk_miss = None
        reach_mod = _reach_mod()

        def clear_cover() -> Iterator[dict]:
            nonlocal cleared
            yield from prepare_mining_pick(ex, state)
            _check_ore_context(ex, state, epoch, scope)
            for step in reach_mod.clear_line_of_sight(ex, state, pos, max_clear=2, reach=API_DIG_EYE_REACH):
                yield step
                _check_ore_context(ex, state, epoch, scope)
                result = step.get("result") or {}
                _check_ore_receipt(result)
                cleared |= bool(result.get("dug"))

        if not can_reach_block(ex, stance, pos, reach=MINING_REACH):
            if (reach_mod is not None
                    and not under_feet(cur, pos)
                    and eye_to_block_dist(stance, pos) <= MINING_REACH):
                yield from clear_cover()
                status = state.refresh_status(ex.client, max_age_s=0)
                _check_ore_context(ex, state, epoch, scope)
                cur = status.get("pos") or state.pos
                stance = status if status.get("pos") is not None else cur
            if not can_reach_block(ex, stance, pos, reach=MINING_REACH):
                # GoalNear uses block cells. If already in range, tighten the goal to actually move.
                rng = 1 if math.dist(block_cell(cur), block_cell(pos)) <= 2 else 2
                try:
                    status = yield from move_segmented(ex, state, pos, rng=rng)
                except NavRouteBlocked as err:
                    _check_ore_context(ex, state, epoch, scope)
                    code, extra = failure(err)
                    safe_route_miss = err.__cause__ is None or code in ("path_not_found", "arrival_unconfirmed")
                    if (allow_drift and not isinstance(err, (UnsafeSegmentedRoute, SegmentedRouteLimit))
                            and not _is_ore_preemption(err, code) and not extra.get("dimension_changed")
                            and extra.get("cause") not in ("hurt", "death", "server_changed")
                            and safe_route_miss):
                        if err.__cause__ is not None:
                            walk_miss = _OreApproachFailed(err, cur[1])
                            walk_miss.__cause__ = err
                        else:
                            walk_miss = err
                        status = state.st
                    elif drop == "raw_iron" and err.__cause__ is not None:
                        raise _OreApproachFailed(err, cur[1]) from err
                    else:
                        raise
                _check_ore_context(ex, state, epoch, scope)
                if (walk_miss is None and reach_mod is not None and hasattr(reach_mod, "settle_dry_landing")
                        and not status.get("on_ground")
                        and not status.get("in_water")
                        and not status.get("in_lava")):
                    status = reach_mod.settle_dry_landing(ex, state)
                    landed = status.get("on_ground") is True
                cur = status.get("pos") or state.pos
                _check_ore_context(ex, state, epoch, scope)
                stance = status if status.get("pos") is not None else cur
                if (walk_miss is None and reach_mod is not None
                        and status.get("dimension") == dimension
                        and not under_feet(cur, pos)
                        and not can_reach_block(ex, stance, pos, reach=MINING_REACH)
                        and eye_to_block_dist(stance, pos) <= API_DIG_EYE_REACH):
                    yield from clear_cover()
        status = state.refresh_status(ex.client, max_age_s=0)
        _check_ore_context(ex, state, epoch, scope)
        cur = status.get("pos") or state.pos
        stance = status if status.get("pos") is not None else cur
        if status.get("dimension") != dimension:
            raise _UnsafeOreBatch("移动到矿点期间维度变化，重新观察后再挖")
        if under_feet(cur, pos):
            raise Replan(f"观察到 {drop} 矿 {pos} 已在脚下，停止挖掘以保留支撑")
        reachable = can_reach_block(ex, stance, pos, reach=API_DIG_EYE_REACH)
        if walk_miss is not None and reachable and iron_reentry_stance_safe(status) and dry_footing(
            ex, block_cell(cur), SOLID_SUPPORT,
        ):
            walk_miss = None  # An unsuccessful path can still leave us safely in range.
        if walk_miss is not None or not reachable:
            same_level = (
                drop == "raw_iron" and walk_miss is not None
                and (isinstance(walk_miss, NoObservedWaypoint) or failure(walk_miss)[0] == "path_not_found")
                and abs(block_cell(cur)[1] - pos[1]) <= 1 and block_cell(cur) == block_cell(approach_start)
            )
            improved = (yield from self._cut_to_near_iron(
                ex, state, block_cell(pos), start=approach_start, epoch=epoch, scope=scope,
                same_level=same_level,
            )) if allow_drift else None
            if improved is None:
                if allow_drift and ore_drift_cooling(state, block_cell(pos), dim_name):
                    return
                if walk_miss is not None:
                    raise walk_miss
                raise _OreRouteUnconfirmed(f"移动后未确认到达矿点 {pos} 的挖掘范围")
            status = improved
            cur = status["pos"]
        block_type = mining_name(ex, pos, dimension=dim_name, strict=True)
        if block_type not in ores:
            memo_for(state).mark_depleted(
                pos,
                dimension=dim_name,
                category="coal_ore" if drop == "coal" else "iron_ore",
            )
            raise Replan(f"到达 {pos} 后 get_block 未确认目标矿 {ores}")

        seed = block_cell(pos)
        vein = self._reachable_vein(ex, state, seed, block_type, status, candidates, max_blocks,
                                    allow_surplus=allow_surplus, excluded=excluded)
        # Old observations may miss an exposed face after landing or cutting the cover.
        if ((cleared or landed or cur != approach_start)
                and block_type in _BATCH_VEIN_ORES and _batch_footing(status)
                and _ore_batch_reach(ex, status, seed)
                and ((len(vein) == 1 and max_blocks > 1) or (
                    allow_surplus and len(vein) < _VEIN_BATCH_CAP
                    and self._vein_surplus_budget(ex, state, status, block_type) > max(max_blocks, len(vein))
                ))):
            nearby = self._ore_candidates(ex, state, radius=5, in_reach_only=True, excluded=excluded,
                                          status=status, ores=ores)
            refreshed = self._reachable_vein(ex, state, seed, block_type, status, nearby, max_blocks,
                                             allow_surplus=allow_surplus, excluded=excluded)
            if len(refreshed) > len(vein):
                vein = refreshed
        yield from self._dig_ore_batch(ex, state, vein, block_type, drop, status, epoch=epoch, scope=scope,
                                       max_blocks=max_blocks, protected=excluded.points if excluded else ())

    def _vein_surplus_budget(self, ex, state, status, block_type) -> int:
        if not _batch_footing(status) or _smelt_close_hostile(status):
            return 0
        inv = state.refresh_inventory(ex.client)
        if not empty_slot_count(state) or state.inventory_dirty:
            return 0  # One verified empty slot fits a full single-type vein, even with Fortune III.
        # §4.2 auto can select a different pick from the visible hand. Keep the
        # return reserve with even the weakest eligible pick, not just the best.
        eligible = PICKAXE_ORDER if block_type in _COAL_ORES else STONE_OR_BETTER_PICKS
        uses = [stack_remaining_durability(item) or 0 for item in inv.get("items") or ()
                if bare(item.get("name")) in eligible]
        if (held := status.get("held")) and bare(held.get("name")) in eligible:
            uses.append(stack_remaining_durability(held) or 0)
        reserve = MIN_EXIT_USES
        if getattr(self, "_trip_scope", None) == state.world_scope():
            reserve = self._trip_reserve(state)
        else:
            surface = _reference_surface_y(state, str(status.get("dimension") or "overworld"))
            if surface is not None:
                reserve = max(reserve, 3 * math.ceil(surface - status["pos"][1]))
        return max(0, min(uses, default=0) - reserve)

    def _reachable_vein(
        self, ex: "Executor", state: "State", seed: Cell, block_type: str, status: dict,
        candidates: Sequence[Sequence[int]], max_blocks: int, *, allow_surplus: bool = True,
        excluded: _OreExclusions | None = None, dug_prefix: Sequence[Cell] = (), batch_cap: int = _VEIN_BATCH_CAP,
    ) -> list[Cell]:
        vein = list(dug_prefix) if dug_prefix else [seed]
        cur = status.get("pos")
        base_limit = min(max(1, max_blocks), batch_cap)
        if ((base_limit == 1 and not allow_surplus) or not candidates
                or not cur or not _batch_footing(status) or block_type not in _BATCH_VEIN_ORES
                or under_feet(cur, seed) or not _ore_batch_reach(ex, status, seed)):
            return vein
        dim = str(status.get("dimension") or "overworld")
        stance_cell = block_cell(cur)
        vc = voxel_cache_for(state)
        if vc.is_unreachable(self.name, seed, dimension=dim, stance_cell=stance_cell):
            return vein

        cells = tuple(map(block_cell, candidates))
        snapshot = section_mining_blocks(
            ex, (c for c in cells if not under_feet(cur, c)
                 and eye_to_block_dist(status, c, sneaking=False) <= _ORE_BATCH_REACH),
            state=state, dimension=dim, need_props=False, max_age_s=MINING_PROBE_MAX_AGE_S,
        )
        seen = set(vein)
        los_cache = {}

        def expand(limit: int, *, surplus: bool = False) -> None:
            if len(vein) >= limit:
                return
            # Breadth-first: rejected cells cannot connect a farther ore to the seed.
            for anchor in vein:
                for cell in cells:
                    if cell in seen or not _ore_neighbors(anchor, cell):
                        continue
                    seen.add(cell)
                    if (under_feet(cur, cell) or (excluded is not None and cell in excluded.points)
                            or ore_drift_cooling(state, cell, dim)
                            or vc.is_unreachable(self.name, cell, dimension=dim, stance_cell=stance_cell)
                            or not _ore_batch_reach(ex, status, cell, cache=los_cache)
                            or mining_name(ex, cell, dimension=dim, strict=not surplus, snapshot=snapshot,
                                           max_age_s=MINING_PROBE_MAX_AGE_S) != block_type
                            or (surplus and not _dry_ore_cut(ex, state, status, cell, dim))):
                        continue
                    vein.append(cell)
                    if len(vein) == limit:
                        return

        expand(base_limit)
        if allow_surplus and len(vein) == base_limit < batch_cap and any(c not in seen for c in cells):
            limit = min(batch_cap, self._vein_surplus_budget(ex, state, status, block_type) + len(dug_prefix))
            if limit > base_limit and all(_dry_ore_cut(ex, state, status, cell, dim) for cell in vein):
                expand(limit, surplus=True)
        return vein

    def _dig_ore_batch(
        self, ex: "Executor", state: "State", vein: Sequence[Cell],
        block_type: str, drop: str, status: dict, *, epoch: int, scope: tuple[str, int, int], max_blocks: int,
        protected: Collection[Cell] = (),
    ) -> Iterator[dict]:
        origin = status.get("pos")
        dimension = status.get("dimension")
        dim = str(dimension or "overworld")
        expected_drop = "raw_iron_block" if block_type == "raw_iron_block" else drop
        category = ore_category(block_type) or ("coal_ore" if drop == "coal" else "iron_ore")
        memo = memo_for(state)
        multi = len(vein) > 1
        equipped = None
        dug_cells = []
        hit_surplus = False

        def check_context() -> None:
            _check_ore_context(ex, state, epoch, scope)

        def current_status(cell: Cell | None = None) -> dict:
            check_context()
            now = state.refresh_status(ex.client, max_age_s=0)
            check_context()
            cur = now.get("pos")
            if (not origin or not cur or now.get("alive") is False or now.get("ready") is False
                    or now.get("health", 20) <= 0 or now.get("dimension") != dimension):
                raise _UnsafeOreBatch("批量挖矿期间角色未就绪、死亡或维度变化")
            if cell is not None and (
                block_cell(origin) != block_cell(cur) or math.dist(origin, cur) > 0.5
                or under_feet(cur, cell) or ((multi or max_blocks == 0) and not _batch_footing(now))
            ):
                raise _UnsafeOreBatch(f"批量挖矿期间站位变化或矿 {cell} 已在脚下")
            return now

        def held_pick(now: dict) -> dict | None:
            if "held" in now:
                return now["held"]  # Explicitly empty live hand overrides cached inventory.
            inv = state.refresh_inventory(ex.client)
            # Adapters missing both hand fields can only confirm from this batch's equip receipt.
            fallback = equipped if equipped and state.count(bare(equipped.get("name"))) else None
            return inv.get("held", fallback)

        if drop == "raw_iron":
            state.invalidate_inventory()  # The approach could pick up loose terrain drops.

        for index, cell in enumerate(vein):
            now = current_status(cell)
            surplus = index >= max_blocks
            held = held_pick(now)
            if surplus and (
                not _usable_ore_pick(held)
                or self._vein_surplus_budget(ex, state, now, block_type) <= 0
                or not _dry_ore_cut(ex, state, now, cell, dim, force=True)
            ):
                break
            if not _usable_ore_pick(held):
                state.invalidate_inventory()
                inv = state.refresh_inventory(ex.client)
                if index:
                    raise MiningToolUnavailable("批量挖矿期间未持有可用的石镐或更好的镐")
                available = {bare(item.get("name")) for item in inv.get("items", ()) if _usable_ore_pick(item)}
                pick = next((name for name in PICKAXE_ORDER if name in available), None)
                if pick is None:
                    raise MiningToolUnavailable("挖掘前检查背包缺可用的石镐或更好的镐")
                current_status(cell)
                try:
                    result = ex.equip(pick, "hand")
                except Replan as err:
                    check_context()
                    code, _ = failure(err)
                    if _is_ore_preemption(err, code) or code == "dead":
                        raise _UnsafeOreBatch(f"挖矿装备被中断：{err}") from err
                    state.refresh_inventory(ex.client)
                    raise MiningToolUnavailable(f"挖掘前装备 {pick} 未成功：{err}") from err
                yield rec("equip", result, item=pick)
                _check_ore_receipt(result)
                equipped = result.get("held", {"name": result.get("equipped")})
                now = current_status(cell)
                if not _usable_ore_pick(held_pick(now)):
                    state.refresh_inventory(ex.client)
                    raise MiningToolUnavailable(f"挖掘前装备 {pick} 后未确认持有可用镐")
            if index == 0:
                state.refresh_inventory(ex.client)
                if drop == "raw_iron":
                    ready_stance = yield from ensure_ore_pickup_space(
                        ex, state, expected_drop, now, epoch=epoch, scope=scope,
                    )
                    if ready_stance is not now:
                        card_hit("C-786", f"满包原地清理白名单杂物，恢复 {expected_drop} 拾取空间")
                        now = current_status(cell)
                # A partly filled stack may fit only one drop, not the entire planned vein.
                merge_only = drop == "raw_iron" and empty_slot_count(state) == 0
                before = state.count(expected_drop)

            pos = list(cell)
            if surplus:
                if not _ore_batch_reach(ex, now, cell):
                    break
                block = mining_block(ex, cell, dimension=dim, force=True, snapshot={})
                if bare(block.get("name")) != block_type or block.get("diggable") is False:
                    break
            elif (not (_ore_batch_reach(ex, now, cell) if multi
                       else can_reach_block(ex, now, cell, reach=API_DIG_EYE_REACH))
                  or mining_name(ex, cell, dimension=dim, force=True, snapshot={}) != block_type):
                raise _UnsafeOreBatch(f"挖掘前矿点 {cell} 或视线已变化")
            check_context()
            collect = merge_only or index == len(vein) - 1
            try:
                with track_local_mutation(ex, state, cell, dimension=dim):
                    if surplus:
                        result = ex.dig(pos, collect=collect, retries=0)
                    else:
                        result = ex.dig(pos, collect=collect)
            except Replan as err:
                check_context()
                code, extra = failure(err)
                stopped = extra.get("cause") in ("hurt", "death", "stop") or (
                    extra.get("dimension_changed") or extra.get("interrupted_by")
                )
                if _is_ore_preemption(err, code) or code == "dead" or (surplus and stopped):
                    raise _UnsafeOreBatch(f"批量挖矿被中断：{err}") from err
                if surplus and code in _OPTIONAL_ORE_MISSES:
                    yield rec("ore_surplus_skip", pos=pos, error_code=code)
                    break
                if index:
                    raise _OreDigFailed(pos, err) from err
                raise
            dug = bare(result.get("dug")) == block_type
            if dug:
                dug_cells.append(cell)
                if surplus and not hit_surplus:
                    card_hit("C-509", "原地继续挖掘超出本轮需求的同一矿脉")
                    hit_surplus = True
                memo.mark_depleted(cell, dimension=dim, category=category)
                if multi and index == 0 and drop == "raw_iron":
                    card_hit("C-163", "同站位铁矿批次首刀跳过服务端拾取")
            yield rec("dig", result, pos=pos, collect=collect, vein_size=len(vein))
            check_context()
            _check_ore_receipt(result)
            if result.get("warning"):
                state.refresh_inventory(ex.client)
                raise MiningToolUnavailable(f"挖掘 {pos} 后工具告警：{result['warning']}")
            if not dug:
                raise _UnsafeOreBatch(f"挖掘 {pos} 的回执未确认目标矿种")
            if merge_only:
                if multi:
                    card_hit("C-786", "满包仅可并堆，采一块并确认实收后再判断余矿")
                break

        if not dug_cells:
            return

        # The final dig may move while collecting; only the world/safety context must still match.
        now = current_status()
        state.refresh_inventory(ex.client)
        has_room = True
        if (drop == "raw_iron" and state.count(expected_drop) - before < len(dug_cells)
                and full_without_pickup_stack(state, (expected_drop,))):
            try:
                yield from ensure_ore_pickup_space(ex, state, expected_drop, now, epoch=epoch, scope=scope)
            except OrePickupFull:
                has_room = False
            current_status()
        missing = len(dug_cells) - (state.count(expected_drop) - before)
        supplement = has_room and missing > 0 and callable(getattr(ex.client, "get_entities", None))
        if supplement:
            check_context()
            pickup_hp, pickup_hurt_at = state.hp, state.last_hurt_at
            blocked_drops: set[Cell] = set()
            if multi and drop == "raw_iron":
                card_hit("C-163", "整批铁矿未收齐，限制补捡为一个掉落实体")
            try:
                for step in collect_drops(
                    ex, state, expected_drop, count=min(missing, len(dug_cells)), radius=6,
                    max_targets=1 if multi or max_blocks == 0 else 2,
                ):
                    yield step
                    _check_ore_receipt(step.get("result") or {})
                    current_status()
                    if expected_drop == "raw_iron" and step.get("error_code") == "path_not_found":
                        error = step.get("error") or {}
                        if (not error.get("target_unloaded") and not error.get("interrupted_by")
                                and not error.get("dimension_changed")
                                and error.get("cause") not in ("hurt", "death", "stop")):
                            blocked_drops.add(block_cell(step["pos"]))
            except (EnvBlocked, DropPickupUnconfirmed):
                current_status()
                # 掉落可能在扫描期间被吸入；空扫描不代表背包没变。
                state.invalidate_inventory()
            except Replan as err:
                code, _ = failure(err)
                if _is_ore_preemption(err, code) or code == "dead":
                    raise _UnsafeOreBatch(f"批量拾取被中断：{err}") from err
                raise
            state.refresh_inventory(ex.client)
            if (blocked_drops and state.count(expected_drop) - before < len(dug_cells)
                    and not full_without_pickup_stack(state, (expected_drop,))):
                scan = scan_entities(ex, state, "item", radius=6)
                current_status()

                def budget(cuts):
                    if getattr(self, "_trip_scope", None) == scope:
                        yield from self._trip_guard(ex, state, cuts=cuts, prepare=False)
                        return True
                    state.refresh_inventory(ex.client)
                    return sum(trip_picks(state)) >= MIN_EXIT_USES + cuts

                for entity in scan["entities"]:
                    if _drop_name(entity) == expected_drop and block_cell(entity["pos"]) in blocked_drops:
                        yield from clear_iron_drop_route(
                            ex, state, entity["pos"], epoch=epoch, scope=scope, hp=pickup_hp,
                            hurt_at=pickup_hurt_at, excluded=protected, budget=budget,
                        )
                        state.invalidate_inventory()
                        state.refresh_inventory(ex.client)
                        break
        gained = state.count(expected_drop) - before
        if multi:
            yield rec("ore_batch_summary", vein_size=len(dug_cells), pickup_calls=int(supplement),
                      **{f"{drop}_gained": gained})
            check_context()
        if gained <= 0:
            raise _OreDropUncollected(dug_cells, expected_drop)
        if expected_drop == "raw_iron_block":
            check_context()
            yield from self._unpack_raw_iron_blocks(ex, state)

    def _ore_candidates(
        self, ex: "Executor", state: "State", radius: int | None = None, *,
        excluded: _OreExclusions | None = None,
        in_reach_only: bool = False,
        max_dy: Optional[float] = None,
        status: dict | None = None,
        near_shallow: bool = False,
        ores: Sequence[str] = IRON_ORES,
        tunnel_targets: dict[Cell, str] | None = None,
    ) -> list[list[int]]:
        if near_shallow:
            radius, max_dy = _HIGH_ORE_RADIUS, 4.0
        elif radius is None:
            radius = RADIUS if not in_reach_only else (
                SHORT_ORE_RADIUS if tunnel_targets is not None else math.ceil(API_DIG_EYE_REACH)
            )
        limit = 16 if in_reach_only else 64
        found = ex.client.find_blocks(types=list(ores), radius=radius, limit=limit)
        blocks = (found.get("blocks") if isinstance(found, dict) else None) or []
        if status is None:
            status = state.refresh_status(ex.client, max_age_s=0)
        cur = status.get("pos") or state.pos
        stance = status if status.get("pos") is not None else cur
        dim = str(status.get("dimension") or "overworld")
        if excluded is None:
            excluded = _session_excluded_for(ex.client, state)
        cur_cell = tuple(map(math.floor, cur))
        vc = voxel_cache_for(state)
        vc.ingest_find_blocks(found, dimension=dim, client=ex.client)
        vc.clear_stance_blacklist_if_moved(cur)
        memo = memo_for(state)
        memo.ingest_find_blocks(found, dimension=dim, origin=stance)
        raw_hp = status.get("health", 20.0)
        hp_val = float(raw_hp) if isinstance(raw_hp, (int, float)) and not isinstance(raw_hp, bool) and math.isfinite(raw_hp) else 20.0
        low_hp_fragile = (
            not in_reach_only
            and dim == "overworld"
            and not has_equipped_armor(state)
            and state.count("shield") < 1
            and (hp_val <= 12.0 or (hp_val < 16.0 and inventory_food_restore(state) < 4))
        )
        nearby_shaft = None
        shaft_entries: tuple[Sequence[int], ...] = ()

        def eligible(pos: Sequence[int], *, shortcut: bool = False) -> bool:
            nonlocal nearby_shaft, shaft_entries
            dy = abs(pos[1] - cur[1])
            if dy > _UNDERGROUND_ORE_DY or (not shortcut and max_dy is not None and dy > max_dy):
                return False
            if near_shallow and math.dist(cur, block_center(pos)) > _HIGH_ORE_RADIUS:
                return False
            cell = tuple(pos)
            if (ore_drift_cooling(state, cell, dim) or under_feet(cur, pos)
                    or (cell in excluded.points and not (shortcut and cell in excluded.walk_failed))):
                return False
            if (not in_reach_only or shortcut) and cur[1] >= _SURFACE_Y:
                # An exposed face in a remote cave is not evidence of a path from the surface.
                far_descent = (
                    cur[1] - pos[1] > _SURFACE_CAVE_DROP
                    and math.dist(cur, block_center(pos)) > _SURFACE_CAVE_RADIUS
                )
                if far_descent or dy > _SURFACE_ORE_DY:
                    if nearby_shaft is None:
                        shaft = memo.get_mine_shaft(dimension=dim)
                        nearby_shaft = _nearby_shaft_waypoints(state, shaft, cur)
                        if shaft is not None and nearby_shaft:
                            # A stored floor marker can be one cell below the observed trail entry.
                            shaft_entries = (shaft["entry"], block_cell(nearby_shaft[0]))
                    center = (pos[0] + 0.5, pos[1], pos[2] + 0.5)
                    if not any(math.dist(center, wp) <= _SHAFT_WAYPOINT_RADIUS for wp in nearby_shaft):
                        if far_descent and dy <= _SURFACE_ORE_DY:
                            card_hit("C-428", "地表跳过没有已知矿井进路的远处下方铁矿")
                        return False
                    if far_descent and any(
                        trail_entry_cooling(state, entry) or _iron_route_cooling(state, entry, dim)
                        or shaft_entry_cooling(state, entry, dimension=dim)
                        for entry in shaft_entries
                    ):
                        card_hit("C-428", "矿井入口冷却中，跳过远处下方铁矿")
                        return False
            if shortcut:
                return not vc.is_unreachable("short_ore_tunnel", cell, dimension=dim, stance_cell=cur_cell)
            if vc.is_unreachable("smelt_iron", pos, dimension=dim, stance_cell=cur_cell):
                return False
            if (not in_reach_only and _iron_route_cooling(state, pos, dim)
                    and not can_reach_block(ex, stance, pos, reach=MINING_REACH)):
                return False
            if low_hp_fragile and pos[1] < _SURFACE_Y:
                eye_dist = eye_to_block_dist(stance, pos)
                if eye_dist > MINING_REACH and (pos[1] < cur[1] - 3 or eye_dist > 10.0):
                    return False
            if in_reach_only:
                return can_reach_block(ex, stance, pos, reach=MINING_REACH)
            return not excluded.blocks_walk(ex, stance, pos)

        cands = [
            pos for b in blocks if isinstance(pos := b.get("pos"), list) and len(pos) == 3 and eligible(pos)
        ]
        memo_tunnel = False
        if tunnel_targets is not None:
            visible = {tuple(pos) for pos in cands} if in_reach_only else set()
            seen = {block_cell(pos) for row in blocks if isinstance(pos := row.get("pos"), list) and len(pos) == 3}
            for row in blocks:
                pos, name = row.get("pos"), bare(row.get("name"))
                if (name in SHORT_IRON_ORES and isinstance(pos, list) and len(pos) == 3
                        and tuple(pos) not in visible and abs(pos[1] - cur_cell[1]) <= SHORT_ORE_DY
                        and math.dist(cur, block_center(pos)) <= VISIBLE_SHORT_ORE_RADIUS and eligible(pos, shortcut=True)
                        and not can_reach_block(ex, stance, pos, reach=MINING_REACH, reject_waterlogged=True)):
                    tunnel_targets[block_cell(pos)] = name
            closest_visible = min((eye_to_block_dist(stance, cell) for cell in cands), default=math.inf)
            for name, cell in short_memo_iron(
                state, stance, excluded=excluded.points - excluded.walk_failed,
                max_dy=SHORT_ORE_DY if in_reach_only else 1,
            ):
                if (name in ores and cell not in seen
                        and eye_to_block_dist(stance, cell) < closest_visible and eligible(cell, shortcut=True)
                        and not can_reach_block(ex, stance, cell, reach=MINING_REACH, reject_waterlogged=True)):
                    tunnel_targets[cell] = name
                    memo_tunnel = True
                    if not in_reach_only:
                        card_hit("C-1613", "常规探铁没有更近的露铁，将同层台账铁矿交给封闭短隧")
                    else:
                        card_hit("C-1523", "近场无露铁，射程内的台账铁矿改由封闭短隧开采")
        if in_reach_only:
            if not cands:
                # C-1523：近场只看实见矿，但台账矿点已在射程内就直接采；更远的由 _prospect 开短隧/阶梯。
                # 走失败不等于挖失败：同站位短隧能挖到的矿点仍可复用（只放宽 walk_failed）。
                for _, cell in memo_iron_targets(
                    state, stance, excluded=excluded.points - excluded.walk_failed, radius=MEMO_IRON_RANGE,
                ):
                    if (not under_feet(cur, cell) and not ore_drift_cooling(state, cell, dim)
                            and cell not in (excluded.points - excluded.walk_failed)
                            and not vc.is_unreachable("smelt_iron", cell, dimension=dim, stance_cell=cur_cell)
                            and can_reach_block(ex, stance, cell, reach=MINING_REACH, reject_waterlogged=True)):
                        cands.append(list(cell))
                        card_hit("C-1523", "近场无露铁，台账里已在眼距内的铁矿直接可采")
            return cands
        if not cands and not memo_tunnel:
            memo_hits = query_harvestable_memo_ores(
                state,
                ("iron_ore",),
                dimension=dim,
                max_dist=float(radius if near_shallow or radius <= 8 else max(radius, MEMO_IRON_RANGE)),
                excluded=excluded.points,
                origin=stance,
            )
            cands = [list(cell) for _, cell in memo_hits if eligible(cell)]
        if len(cands) > 1:
            cands.sort(key=lambda pos: (_ore_walk_tier(pos, cur), eye_to_block_dist(stance, pos)))
            if _ore_walk_tier(cands[1], cur) == 0:
                # §3.3 also counts transparent faces. Batch section evidence, but
                # stop legacy probes once the next target is chosen.
                probes = [
                    [(x + dx, y + dy, z + dz) for dx, dy, dz in _ORE_FACES]
                    for x, y, z in takewhile(lambda pos: _ore_walk_tier(pos, cur) == 0, cands)
                ]
                faces = dict.fromkeys(cell for probe in probes for cell in probe)
                sections = section_mining_blocks(
                    ex, faces, state=state, dimension=dim, need_props=False, opaque=faces,
                )
                for i, probe in enumerate(probes):
                    neighbors = mining_names(ex, probe, state=state, dimension=dim, snapshot=sections)
                    if any(name in AIR for name in neighbors.values()):
                        if i:
                            cands.insert(0, cands.pop(i))
                        break
        return cands

    def _try_short_ore(self, ex, state, excluded, targets, attempted, *, candidates=(), long_trip=False,
                       first_batch=None, max_mine=12):
        if not targets or (candidates and can_reach_block(
            ex, state.st, candidates[0], reach=MINING_REACH, reject_waterlogged=True,
        )):
            return 0
        origin = block_cell(state.pos)
        protected = excluded.points - excluded.walk_failed
        if long_trip:
            protected.update(self._trip_protected())
            max_mine = min(max_mine, self._trip_target - self._trip_total(state))
            first_batch = self._trip_batch_threshold(state) if self._trip_lease is None else None
        before = state.count("raw_iron")
        if first_batch and before < first_batch:
            max_mine = min(max_mine, first_batch - before)
        if max_mine <= 0:
            return 0

        def budget(cuts):
            yield from self._trip_guard(ex, state, cuts=cuts, prepare=False)

        selected = sorted((cell for cell in targets if cell not in protected and (origin, cell) not in attempted),
                          key=lambda cell: (eye_to_block_dist(state.st, cell), cell))
        for cell in selected[:2]:
            mined = yield from approach_short_ore(
                ex, state, cell, targets[cell], excluded=protected, max_mine=max_mine,
                budget=budget if long_trip else None, on_landing=self._trip_landing if long_trip else None,
            )
            attempted[origin, cell] = mined
            if mined:
                if long_trip and state.count("raw_iron") > before:
                    yield from self._trip_checkpoint(ex, state, excluded.points)
                return mined  # Even a missed drop changes the vein; rescan from the verified landing.
        return 0

    @staticmethod
    def _initial_heading(start: tuple[int, int, int], excluded: Collection[tuple[int, int, int]]) -> tuple[int, int]:
        deep = [p for p in excluded if p[1] <= start[1] - 4]
        if not deep:
            return (1, 0)
        nearest = min(deep, key=lambda p: math.hypot(p[0] - start[0], p[2] - start[2]))
        dx, dz = nearest[0] - start[0], nearest[2] - start[2]
        if abs(dx) >= abs(dz):
            return (1, 0) if dx >= 0 else (-1, 0)
        return (0, 1) if dz >= 0 else (0, -1)

    def _prospect(
        self, ex: "Executor", state: "State", excluded: _OreExclusions, *,
        in_reach_only: bool, checked_wide_shallow: bool = False, pick_target: int | None = None,
        short_attempts: dict[tuple[Cell, Cell], int] | None = None,
        searched_shafts: dict[Cell, Cell] | None = None,
    ) -> Iterator[dict]:
        # API §3.3 只返回暴露矿，不能据空扫描断言环境无矿。
        prospect_started = time.monotonic()
        initial_cell = block_cell(state.pos)
        high_shaft = _high_iron_context(state, initial_cell)
        if initial_cell[1] <= _IRON_BRANCH_MAX_Y:
            in_reach_only = checked_wide_shallow = True
        long_trip = self._long_trip and not state.is_in_sealed_shelter()
        if not hasattr(self, "_gravel_sweep"):
            self._gravel_sweep = GravelSweep()

        def scan(*, radius=None, reach_only=False, status=None, max_dy=None):
            targets = {} if short_attempts is not None else None
            candidates = self._ore_candidates(
                ex, state, radius=radius, excluded=excluded, in_reach_only=reach_only, near_shallow=high_shaft,
                max_dy=max_dy, status=status, tunnel_targets=targets,
            )
            return candidates, targets

        def shortcut(candidates, targets):
            if not targets or (long_trip and not hasattr(self, "_trip_scope")):
                return 0
            return (yield from self._try_short_ore(
                ex, state, excluded, targets, short_attempts, candidates=candidates, long_trip=long_trip,
                first_batch=pick_target if pick_target is not None else (_first_pick_batch(state) if high_shaft else 0),
            ))

        if not high_shaft and not in_reach_only:
            candidates, targets = scan(radius=64)
            if (yield from shortcut(candidates, targets)):
                return []
            if candidates:
                return candidates
        elif not high_shaft and not checked_wide_shallow:
            shallow_wide, targets = scan(radius=64, max_dy=12.0)
            if (yield from shortcut(shallow_wide, targets)):
                return []
            if shallow_wide:
                return shallow_wide
        elif short_attempts is not None and not (long_trip and high_shaft and getattr(self, "_trip_high_shaft", False)):
            candidates, targets = scan(radius=SHORT_ORE_RADIUS, reach_only=True)
            if (yield from shortcut(candidates, targets)):
                return []
            if candidates:
                return candidates

        shore_attempted = False

        def ensure_dry(status: dict) -> Generator[dict, None, tuple[dict, bool]]:
            nonlocal shore_attempted
            if status.get("in_lava"):
                raise _dry_prospect_blocked("身处岩浆中无法向下开挖探矿阶梯，请先换干燥地形")
            if not (status.get("in_water") or status.get("submerged")):
                return status, False
            if shore_attempted:
                raise _dry_prospect_blocked("本次探矿已尝试上岸，再次进入水域，停止下挖", searched=True)
            shore_attempted = True
            return (yield from _land_for_prospect(ex, state, status)), True

        st0, new_shaft = yield from ensure_dry(_halt_residual_motion(ex, state))
        if long_trip and not hasattr(self, "_trip_scope"):
            self._begin_trip(ex, state, (yield from self._prepare_trip_entry(ex, state)))
            st0 = state.st
        restoring_pick = self._trip_restoring_pick if long_trip else pick_target is not None
        prospect_deadline = self._trip_deadline if long_trip else prospect_started + TRIP_MINING_SECONDS

        def pick_target_reached():
            return (self._trip_total(state) >= self._trip_target if long_trip
                    else state.count("raw_iron") + 9 * state.count("raw_iron_block") >= pick_target)

        def stop_pick_stairs():
            yield from ()
            if pick_target_reached():
                card_hit("C-682", "阶梯开凿已凑齐铁镐用铁，不再下挖")
                return True
            return None

        trail_scope = state.world_scope()
        prospect_epoch = ex._preempt_epoch
        settled = _settle_prospect_landing(ex, state, st0)
        _check_ore_context(ex, state, prospect_epoch, trail_scope)
        if settled is not st0:
            st0, landed = yield from ensure_dry(settled)
            new_shaft |= landed
        dim = trail_scope[0]
        flooded_chunks = _flooded_chunks_for(ex.client, dim)
        exhausted_shafts = _exhausted_shafts_for(ex.client, dim)
        excluded_starts = _shallow_starts_for(ex.client, dim)
        memo = memo_for(state)
        primary = memo.get_mine_shaft(dimension=dim)
        primary_entry = block_cell(primary["entry"]) if primary else None
        saved_route = saved_shaft_route(primary)
        bypassed_entry = None
        if primary_entry is not None:
            iron_cooling = _iron_route_cooling(state, primary_entry, dim)
            if iron_cooling and not shaft_entry_recently_blocked(state, primary_entry, dimension=dim):
                cool_shaft_entry(state, primary_entry, dimension=dim)
            if iron_cooling or shaft_entry_cooling(state, primary_entry, dimension=dim):
                bypassed_entry = primary_entry
                card_hit("C-463", "绕过仍在冷却的主井口，另选探矿起点")
        # A retryable primary must not interrupt work already on its standby.
        avoid_entry = bypassed_entry
        if (avoid_entry is None and primary_entry is not None
                and shaft_entry_recently_blocked(state, primary_entry, dimension=dim)
                and continuing_dry_descent(state, block_cell(st0.get("pos") or state.pos), other_than=primary_entry)):
            avoid_entry = primary_entry
            card_hit("C-463", "旧井重试到期但仍在备用干阶上，沿备用阶梯续挖")
        existing_shaft = None if new_shaft or avoid_entry is not None else primary

        def is_excluded_shallow_shaft(shaft: dict | None) -> bool:
            if shaft is None:
                return False
            x, y, z = shaft["entry"]
            return (x, z) in excluded_starts and y - shaft["lowest_y"] < 6

        spent_entry = _spent_shallow_shaft(state, existing_shaft, dim)
        if spent_entry is not None:
            # C-1487：同层鱼骨已耗尽、复走只会 0/0 级空跑，不再回这口浅井，就地另起探矿阶梯。
            card_hit("C-1487", "浅铁井同层鱼骨已耗尽，跳过复走该井口")
            avoid_entry = spent_entry
            existing_shaft = None

        cur = block_cell(st0.get("pos") or state.pos)
        redirect_route = (recorded_workings(state, st0["pos"])
                          if self.shaft_redirect and not new_shaft and iron_reentry_stance_safe(st0) else ())
        if redirect_route:
            barred = flooded_chunks | exhausted_shafts
            if any((x // 16, z // 16) in barred for x, _, z in redirect_route):
                redirect_route = ()
        redirect = self.shaft_redirect if redirect_route else 0
        primary_route = None
        if (dim == "overworld" and _near_high_shaft(state, existing_shaft, cur)
                and not is_excluded_shallow_shaft(existing_shaft)):
            entry, bottom = block_cell(existing_shaft["entry"]), block_cell(existing_shaft["lowest_pos"])
            if all((x // 16, z // 16) not in flooded_chunks and (x // 16, z // 16) not in exhausted_shafts
                   for x, _, z in (entry, bottom)):
                primary_route = (entry, bottom)
        if redirect_route:
            # Already on the recorded route: stay below the entry and choose a new stair.
            primary_route = primary_route if primary_route and cur == primary_route[1] else None
            if bypassed_entry == redirect_route[0]:
                bypassed_entry = None
                existing_shaft = primary
        anchored_lease = long_trip and self._trip_lease is not None
        if primary_route is not None and anchored_lease and cur != primary_route[1]:
            raise _TripRetreat("先结清当前熔炉，再沿原井续挖")
        restock = not long_trip and state.count("stone_pickaxe") == 1 and best_pickaxe(state) == "stone_pickaxe"
        restock_at_entry = restock and primary_route is not None and cur != primary_route[1]
        if restock_at_entry:
            yield from try_craft_spare_stone_pick(ex, state, surface_spare=True)
            st0 = state.refresh_status(ex.client, max_age_s=0)
            _check_ore_context(ex, state, prospect_epoch, trail_scope)
        resumed = None
        displaced = None
        ore_walk_radius = 0.0 if in_reach_only else PROSPECT_RADIUS
        if redirect_route:
            resumed = MineTrailResume(st0, None, redirect_route[:redirect_route.index(cur) + 1])
        elif not new_shaft and (not anchored_lease or primary_route is not None):
            try:
                resumed = yield from resume_iron_mine_trail(
                    ex, state, st0, excluded=excluded.points - excluded.walk_failed, flooded_chunks=flooded_chunks,
                    exhausted_shafts=exhausted_shafts, ore_walk_radius=ore_walk_radius,
                    excluded_entry=avoid_entry, shaft=primary_route,
                    allow_branch=not anchored_lease,
                )
            except IronMineRouteMiss as err:
                displaced = err
            if resumed is None:
                # Reentry can decline after a checked move to the old mouth.
                st0 = state.st
                cur = block_cell(st0.get("pos") or state.pos)
                if primary_route is None and shaft_entry_cooling(state, cur, dimension=dim):
                    avoid_entry = cur
                    existing_shaft = None
                    card_hit("C-874", "露铁轨迹在冷却井口停步，就地另选开挖点")
        if primary_route is not None and resumed is None:
            _check_ore_context(ex, state, prospect_epoch, trail_scope)
            if not iron_reentry_stance_safe(st0) or state.is_in_sealed_shelter():
                raise EnvBlocked("井口续探等待安全落脚", missing_predicate="safe_iron_stance",
                                 searched_volume=f"当前位置 {cur}", wake_on="cooldown", retry_after_s=30.0)
            bypassed_entry = avoid_entry = primary_route[0]
            cool_shaft_entry(state, bypassed_entry, dimension=dim)
            card_hit("C-540", "原高井复核失败，暂避井口并允许另选探矿起点")
            if displaced is not None:
                if is_underground_in_mine(ex, state):
                    raise _iron_route_blocked(cur, bypassed_entry, "原井中途受阻，保留已核验回程") from displaced
                card_hit("C-874", "主井复走受阻但仍在地表，改用附近干地新开探井")
            primary_route = existing_shaft = None
        if resumed is not None:
            st0 = resumed.status
            resume_target, resume_route = resumed.target, resumed.route
            if primary_route is None:
                card_hit("C-319", "已沿旧干井抵达末端，从原矿道接续探铁")
            elif cur != primary_route[1]:
                _IRON_EARLY_STALLS.pop(state, None)
        else:
            resume_target, resume_route = None, ()
        resumed_shaft = (resume_route[0], resume_route[-1]) if resume_route else None
        cur0 = st0.get("pos") or state.pos
        start = block_cell(cur0)
        start_y = start[1]
        start_chunk = (start[0] // 16, start[2] // 16)
        cooled_high_entry = bypassed_entry if bypassed_entry is not None and bypassed_entry[1] >= _HIGH_SHAFT_Y else None
        cooled_high_route = set(saved_route or checkpoint_iron_route(primary)) if cooled_high_entry is not None else set()
        cooled_shaft_columns = {(x, z) for x, _, z in cooled_high_route}
        if avoid_entry == start and bypassed_entry is None:
            # A live ore trail has no primary checkpoint, but its upper columns are not new starts.
            for route in recorded_mine_waypoints(state):
                if block_cell(route[0]) == start:
                    cooled_shaft_columns.update((math.floor(x), math.floor(z)) for x, _, z in route)
        if (cooled_high_entry is not None and start[1] < cooled_high_entry[1]
                and (start in cooled_high_route or start == block_cell(primary["lowest_pos"]))):
            raise _iron_route_blocked(start, cooled_high_entry, "当前仍在暂避的原井阶梯，先退出")

        def _check_blocked_chunk(chunk: tuple[int, int]) -> None:
            if chunk in flooded_chunks:
                raise EnvBlocked(
                    f"当前区块 {chunk} 已探明存在水矿洞，直接绕开前往其他区域",
                    missing_predicate="dry_iron_shaft",
                    searched_volume=f"已跳过积水区块 {chunk}",
                    wake_on="chunk_moved",
                )
            if chunk in exhausted_shafts:
                raise EnvBlocked(
                    f"当前区块 {chunk} 的探矿阶梯已耗尽，直接外迁换区探索",
                    missing_predicate="exposed_iron",
                    searched_volume=f"已跳过耗尽矿口区块 {chunk}",
                    wake_on="chunk_moved",
                )

        if resume_target is None:
            _check_blocked_chunk(start_chunk)
        if restock and not restock_at_entry:
            yield from try_craft_spare_stone_pick(ex, state, surface_spare=True)

        def can_seed_shaft(*, after_shore: bool = False) -> bool:
            shaft = memo.get_mine_shaft(dimension=dim)
            return shaft is None or (
                not shaft.get("route") and (after_shore or is_excluded_shallow_shaft(shaft))
                and not shaft_entry_recently_blocked(state, shaft["entry"], dimension=dim)
            )

        camp = memo.get_camp(dimension=dim) if primary is None and not new_shaft and avoid_entry is None else None
        if is_excluded_shallow_shaft(existing_shaft):
            existing_shaft = None
        seed_shaft = can_seed_shaft(after_shore=new_shaft)

        def on_primary_route(cell: Cell) -> bool:
            return existing_shaft is not None and (
                cell in saved_route or cell == primary_entry or cell == block_cell(existing_shaft["lowest_pos"])
            )

        track_primary = seed_shaft or on_primary_route(start) or (
            bool(resume_route) and existing_shaft is not None and resume_route[0] == primary_entry
        )
        entry = (camp or {}).get("mine_entry")
        if not resume_route and entry is not None and (
            _iron_route_cooling(state, entry, dim) or shaft_entry_cooling(state, entry, dimension=dim)
        ):
            card_hit("C-339", "绕过仍在冷却的井口，另选探矿起点")
            camp = None
        approach_entry = None
        if not anchored_lease and not resume_route and existing_shaft is not None:
            low_pos = existing_shaft["lowest_pos"]
            entry_pos = existing_shaft["entry"]
            low_chunk = (int(low_pos[0]) // 16, int(low_pos[2]) // 16)
            entry_chunk = (int(entry_pos[0]) // 16, int(entry_pos[2]) // 16)
            if (low_chunk not in flooded_chunks and low_chunk not in exhausted_shafts
                    and entry_chunk not in flooded_chunks and entry_chunk not in exhausted_shafts):
                anchor = low_pos if int(existing_shaft["lowest_y"]) >= SHALLOW_IRON_Y - 4 else entry_pos
                if saved_route:
                    needs_approach = (start_y > max(SHALLOW_IRON_Y, saved_route[-1][1])
                                      and (start in saved_route or math.dist(start, entry_pos) <= 64.0))
                else:
                    needs_approach = 3.0 < math.dist(start, anchor) <= 64.0
                if needs_approach:
                    if (start_y < entry_pos[1] and is_in_known_mine(state, cur0, require_record=True)
                            and start not in shaft_waypoints(state, existing_shaft, target_y=SHALLOW_IRON_Y)):
                        card_hit("C-1013", "已在走过的井下支梯，跳过需先上行到井口的复走路线")
                    else:
                        approach_entry = entry_pos
        elif not anchored_lease and not resume_route and camp is not None and camp.get("mine_entry") is not None:
            me = tuple(camp["mine_entry"])
            me_chunk = (int(me[0]) // 16, int(me[2]) // 16)
            if (me_chunk not in flooded_chunks and me_chunk not in exhausted_shafts
                    and (me[0], me[2]) not in excluded_starts
                    and 3.0 < math.dist(start, me) <= 64.0):
                approach_entry = me

        reopened_shaft = False
        if approach_entry is not None:
            try:
                approached_shaft = yield from navigate_to_shaft(
                    ex, state, target_y=SHALLOW_IRON_Y, dimension=dim, max_dist=64.0,
                )
            except NavRouteBlocked:
                after = state.refresh_status(ex.client, max_age_s=0)
                _check_ore_context(ex, state, prospect_epoch, trail_scope)
                if after.get("ready") is False or after.get("alive") is False:
                    raise
                entry_cell = block_cell(approach_entry)
                here = block_cell(after["pos"]) if after.get("pos") else None
                cool_shaft_entry(state, entry_cell, dimension=dim)
                if (dim != "overworld" or here is None or here == entry_cell or here[1] <= SHALLOW_IRON_Y
                        or time.monotonic() >= prospect_deadline or not iron_reentry_stance_safe(after)
                        or state.in_safe_mode or state.is_in_sealed_shelter() or _iron_work_block(state, after)
                        or (here[0], here[2]) in excluded_starts
                        or is_in_known_mine(state, after["pos"], recorded_only=True)
                        or not has_open_mine_ceiling(ex, here) or not _dry_prospect_start(ex, here, force=True)):
                    _cool_iron_route(state, entry_cell, dim)
                    card_hit("C-339", "井口路线失败，冷却入口格簇并要求换区块")
                    raise _iron_route_blocked(start, entry_cell, "矿井入口不可达，需换区块") from None
                _check_ore_context(ex, state, prospect_epoch, trail_scope)
                st0 = after
                bypassed_entry = avoid_entry = entry_cell
                existing_shaft = primary_route = None
                seed_shaft = track_primary = False
                reopened_shaft = True
            else:
                st0 = _settle_prospect_landing(ex, state, _halt_residual_motion(ex, state))
                _check_ore_context(ex, state, prospect_epoch, trail_scope)
                st0, new_shaft = yield from ensure_dry(st0)
                if new_shaft:
                    existing_shaft = None
                seed_shaft = new_shaft and can_seed_shaft(after_shore=True)
                here = block_cell(st0.get("pos") or state.pos)
                track_primary = seed_shaft or (
                    not new_shaft and approached_shaft is not None
                    and (here in shaft_waypoints(state, approached_shaft, target_y=SHALLOW_IRON_Y)
                         or here == block_cell(approached_shaft["lowest_pos"]))
                )
                if approached_shaft is not None and not new_shaft:
                    existing_shaft = approached_shaft
                    primary_entry = block_cell(approached_shaft["entry"])
                    saved_route = saved_shaft_route(approached_shaft)
                    if here[1] < primary_entry[1] and here == block_cell(approached_shaft["lowest_pos"]):
                        resumed_shaft = primary_entry, here
            cur0 = st0.get("pos") or state.pos
            start = here
            if _batch_footing(st0) and start[1] < start_y:
                _IRON_EARLY_STALLS.pop(state, None)
            start_y = start[1]
            start_chunk = (start[0] // 16, start[2] // 16)
            _check_blocked_chunk(start_chunk)
            if reopened_shaft:
                card_hit("C-809", "旧井口不可达，仅暂避入口并从实落干地重开探铁阶梯")
        if long_trip and start not in self._trip_walked:
            self._anchor_trip(ex, state, start)

        def note_searched_shaft(entry: Cell, bottom: Cell) -> None:
            if searched_shafts is not None and bottom[1] < searched_shafts.get(entry, entry)[1]:
                searched_shafts[entry] = bottom

        # Use the walked route, not a nearby checkpoint that was only considered for approach.
        if resumed_shaft is not None and start == resumed_shaft[1]:
            note_searched_shaft(*resumed_shaft)
        elif primary_entry is not None and on_primary_route(start):
            note_searched_shaft(primary_entry, start)

        blocked_chunks = flooded_chunks | exhausted_shafts
        blocked_stairs = _blocked_prospect_edges(state, saved_route, blocked_chunks)
        surface_origin = start
        # Use the confirmed shaft landing, not the entry or a synthesized block center.
        memo_stance = start
        memo_guide = nearest_memo_iron(state, st0, excluded=excluded.points, radius=MEMO_IRON_RANGE)
        memo_attempted: set[Cell] = set()

        def refresh_memo_guide(status: dict, cell: Cell) -> None:
            nonlocal memo_stance, memo_guide
            if cell != memo_stance:
                memo_stance = cell
                memo_guide = nearest_memo_iron(
                    state, status, excluded=excluded.points | memo_attempted, radius=MEMO_IRON_RANGE,
                )

        def try_memo_guide(status: dict, cell: Cell) -> Generator[dict, None, Cell | None]:
            nonlocal memo_guide
            refresh_memo_guide(status, cell)
            target = memo_guide
            if (target is None or target in memo_attempted or target in excluded.points
                    or ore_drift_cooling(state, target, dim) or not iron_reentry_stance_safe(status)
                    or abs(target[1] - cell[1]) > 1
                    or math.dist(status["pos"], block_center(target)) > SHORT_ORE_RADIUS
                    or under_feet(status["pos"], target)):
                return None
            memo_attempted.add(target)
            _check_ore_context(ex, state, prospect_epoch, trail_scope)
            if cell != initial_cell:
                card_hit("C-1613", "按井下实落位置刷新台账，转向同层已知铁矿")
            reached = yield from self._memo_iron_cut(ex, state, target, excluded)
            _check_ore_context(ex, state, prospect_epoch, trail_scope)
            if reached:
                return target
            voxel_cache_for(state).mark_unreachable("ore_drift", target, dimension=dim, ttl_s=60.0)
            memo_guide = None
            return None
        attempted_starts: set[tuple[int, int]] = set()
        local_blocked = False

        def eligible_surface_start(cell: Cell) -> bool:
            x, y, z = cell
            chunk = (x // 16, z // 16)
            if not (y >= SURFACE_RETRY_Y and (x, z) not in excluded_starts
                    and not _iron_route_cooling(state, cell, dim)
                    and cell != avoid_entry
                    and (x, z) not in cooled_shaft_columns
                    and math.hypot(x - surface_origin[0], z - surface_origin[2]) >= 3
                    and chunk not in blocked_chunks):
                return False
            if cell in blocked_stairs:
                card_hit("C-784", "移位重开探铁时跳过同一条受阻旧梯上的站位")
                return False
            return True

        def remember_shallow_start(end_y: int) -> bool:
            if 1 <= completed_steps - shaft_start_step < 8 and start_y - end_y < 6:
                excluded_starts[(start[0], start[2])] = time.monotonic() + SURFACE_START_TTL_S
                card_hit("C-113", "浅探仅暂避起挖柱位，不标记区块耗尽")
                return True
            return False

        high_shaft = dim == "overworld" and (start_y >= _HIGH_SHAFT_Y or primary_route is not None)
        if long_trip:
            self._trip_high_shaft = high_shaft
        max_steps = _prospect_step_limit(start_y, long_trip, high_shaft=high_shaft)
        visited = {(x, z) for x, _, z in redirect_route or resume_route}
        if resumed is not None and resumed.blocked_tail:
            visited.update((x, z) for x, _, z in resumed.blocked_tail)
            card_hit("C-1135", "旧铁矿阶梯确认受阻，从已核验的干燥阶梯换向，不拆封口")
        completed_steps = 0
        shaft_start_step = 0
        backtracks = 0
        water_plug_failures = 0
        water_blocked = False
        blocked_heading: tuple[int, int] | None = None
        has_deep_excluded = any(p[1] <= start[1] - 4 for p in excluded.points)
        if existing_shaft is not None and not has_deep_excluded:
            heading = (int(existing_shaft["heading"][0]), int(existing_shaft["heading"][1]))
        else:
            heading = self._initial_heading(start, excluded.points)
        waypoints: list[list[float]] = [[start[0] + 0.5, float(start_y), start[2] + 0.5]]
        def at_surface(pos: Sequence[float]) -> bool:
            return has_open_mine_ceiling(ex, pos) or (high_shaft and not is_underground_in_mine(ex, state))

        surface_checked = start if not resume_route and _batch_footing(st0) else None
        surface_entry = reopened_shaft or (surface_checked is not None and at_surface(cur0))
        primary_has_route = bool(saved_route)
        lowest_y = start_y
        deepest_trail = None

        def preserve_bottom() -> None:
            nonlocal deepest_trail
            if high_shaft and deepest_trail is None and waypoints[-1][1] == lowest_y:
                deepest_trail = waypoints.copy()

        def remember_trail(*, checkpoint: bool = False) -> None:
            nonlocal existing_shaft, primary_entry, saved_route, track_primary, primary_has_route, seed_shaft
            trail = waypoints if checkpoint or deepest_trail is None else deepest_trail
            entry = remember_shaft_descent(
                ex, state, trail, scope=trail_scope, epoch=prospect_epoch, surface_entry=surface_entry,
                checkpoint=checkpoint, water_blocked=water_blocked, bypassed_entry=bypassed_entry,
                extend=high_shaft,
            )
            if entry is not None:
                track_primary, seed_shaft = True, False
                existing_shaft = memo.get_mine_shaft(dimension=dim)
                primary_entry = block_cell(existing_shaft["entry"])
                saved_route = saved_shaft_route(existing_shaft)
                primary_has_route = bool(saved_route)
            if searched_shafts is not None and not checkpoint and not water_blocked and trail[-1][1] <= _IRON_BRANCH_MAX_Y:
                bottom = block_cell(trail[-1])
                if entry is None:
                    route = recorded_workings(state, bottom)
                    entry = route[0] if route else block_cell(trail[0])
                note_searched_shaft(entry, bottom)

        def align_trail(status: dict, origin: Cell, *, lost_tread: Cell | None = None) -> None:
            nonlocal waypoints, surface_entry, surface_checked, track_primary, seed_shaft
            nonlocal start, start_y, start_chunk, max_steps, high_shaft, lowest_y, deepest_trail
            if not _batch_footing(status):
                return
            tail = block_cell(waypoints[-1])
            if (len(waypoints) == 1 and completed_steps == shaft_start_step
                    and (not resume_route or tail == lost_tread) and surface_checked != origin):
                ox, oy, oz = origin
                if tail != origin:
                    chunk = (ox // 16, oz // 16)
                    _check_blocked_chunk(chunk)
                    start, start_y, start_chunk = origin, oy, chunk
                    lowest_y, deepest_trail = oy, None
                    high_shaft |= dim == "overworld" and oy >= _HIGH_SHAFT_Y
                    if long_trip:
                        self._trip_high_shaft = high_shaft
                    max_steps = shaft_start_step + _prospect_step_limit(oy, long_trip, high_shaft=high_shaft)
                    track_primary = seed_shaft or on_primary_route(origin)
                waypoints[0] = [ox + 0.5, float(oy), oz + 0.5]
                surface_checked = origin
                surface_entry = at_surface(status["pos"])
                if surface_entry:
                    card_hit("C-463", "确认首阶前已落在露天井口，补记地表前缀")
                return
            if tail == origin:
                return
            for i in range(len(waypoints) - 2, -1, -1):
                if block_cell(waypoints[i]) == origin:
                    preserve_bottom()
                    remember_trail()
                    del waypoints[i + 1:]
                    card_hit("C-463", "顺采回到已走阶梯，截断旧尾并从实落格续接")
                    return
            ox, oy, oz = origin
            point = [ox + 0.5, float(oy), oz + 0.5]
            if tail != lost_tread and _stair_edge(tail, origin) and _dry_reentry_cells(ex, tail, (origin,)):
                preserve_bottom()
                waypoints.append(point)
                return
            remember_trail()
            waypoints = [point]
            lowest_y, deepest_trail = oy, None
            surface_checked = origin
            surface_entry = at_surface(status["pos"])
            seed_shaft = can_seed_shaft()
            track_primary = seed_shaft or on_primary_route(origin)
            card_hit("C-463", "偏离已走阶梯且不能续接，封存旧段并另记实落起点")

        if resume_route and start_chunk in exhausted_shafts:
            # A known ore may justify reentry, but not another cut in an exhausted shaft.
            if resume_target is not None:
                if (yield from walk_dry_ore_route(
                    ex, state, resume_target, reach=MINING_REACH, max_radius=ore_walk_radius,
                )):
                    card_hit("C-500", "耗尽井只交还干路可达的已知铁矿，不续挖阶梯")
                    return [list(resume_target)]
                _check_ore_context(ex, state, prospect_epoch, trail_scope)
                if iron_reentry_stance_safe(state.st):
                    cool_shaft_entry(state, resume_route[0], dimension=dim)
                    voxel_cache_for(state).mark_unreachable(
                        self.name, resume_target, dimension=dim, stance_cell=start,
                    )
                    card_hit("C-784", "耗尽井底干路实走失败，冷却井口并记下站位不可达矿点")
            _check_blocked_chunk(start_chunk)

        cave_edges = _cave_edges_for(state, trail_scope)
        pickup_attempted = False

        def sweep_side(origin, protected=(), blocks=None, *, target_ores=()):
            batch_end = (self._trip_batch_threshold(state) if long_trip else
                         min(self.args["count"], _first_pick_batch(state)) if high_shaft else 0)

            def side_budget(cell):
                _check_ore_context(ex, state, prospect_epoch, trail_scope)
                if long_trip:
                    if (self._trip_total(state) >= self._trip_target
                            or (self._trip_lease is None and state.count("raw_iron") >= batch_end)):
                        return False
                    yield from self._trip_guard(ex, state, cuts=1, protected=(cell,), prepare=False)
                elif batch_end and state.count("raw_iron") + 9 * state.count("raw_iron_block") >= batch_end:
                    return False
                return True

            stairs = {(x, y + dy, z) for x, y, z in map(block_cell, waypoints) for dy in (-1, 0, 1, 2)}
            stairs.update(excluded.points)
            if long_trip:
                stairs.update(self._trip_protected())
            return sweep_descent_side_ores(
                ex, state, origin=origin, protected=stairs.union(protected), target_ores=target_ores,
                eligible_ores=_IRON_TRIP_SIDE_ORES, allowed_picks=STONE_OR_BETTER_PICKS, blocks=blocks,
                min_high_uses=self._trip_reserve(state) if long_trip else MIN_EXIT_USES, before_dig=side_budget,
            )

        def sweep_branch(origin, protected, blocks):
            return sweep_side(origin, protected, blocks, target_ores=IRON_ORES)

        def observe_step(status: dict) -> Generator[dict, None, list[list[int]] | None]:
            candidates, targets = scan(radius=PROSPECT_RADIUS, reach_only=in_reach_only, status=status)
            if (resume_target is not None and resume_target in excluded.walk_failed
                    and iron_reentry_stance_safe(status) and not under_feet(status["pos"], resume_target)
                    and can_reach_block(ex, status, resume_target, reach=MINING_REACH, reject_waterlogged=True)
                    and mining_name(ex, resume_target, dimension=dim, strict=True,
                                    max_age_s=MINING_PROBE_MAX_AGE_S) in IRON_ORES):
                # The old blacklist was for walking, not a dig from this newly reached stance.
                return [list(resume_target)]
            if (not long_trip and resume_target is not None and iron_reentry_stance_safe(status)
                    and (not candidates or block_cell(candidates[0]) != resume_target)
                    and _near_drift_target(status["pos"], resume_target)
                    and _confirmed_drift_ore(ex, state, resume_target, dim)):
                # Reassess the route from the verified tail, even if walking failed from the surface.
                card_hit("C-501", "从已核验旧井底重新尝试近距露铁")
                return [list(resume_target), *(pos for pos in candidates if tuple(pos) != resume_target)]
            if (yield from shortcut(candidates, targets)):
                return []
            if candidates or (not long_trip and self.has_iron_input(state)):
                return candidates
            # Count landings, not cuts or retries; entering the iron band never adds an extra scan.
            if not high_shaft and not in_reach_only and completed_steps % PROSPECT_WIDE_STRIDE == 0:
                pos = status.get("pos") or state.pos
                if (completed_steps - shaft_start_step >= PROSPECT_WIDE_STRIDE
                        and (pos[1] < _SURFACE_Y or not has_open_mine_ceiling(ex, pos))):
                    card_hit("C-437", "地下阶梯已走四级，跳过周期广扫与远端矿台账")
                    return None
                wide, targets = scan(status=status)
                if (yield from shortcut(wide, targets)):
                    return []
                return wide or None
            return None

        lava_stance = None

        def fill_prospect_lava():
            nonlocal lava_stance
            if not state.count("bucket") or block_cell(state.pos) == lava_stance:
                return
            st = state.st
            _check_ore_context(ex, state, prospect_epoch, trail_scope)
            lava_stance = block_cell(st["pos"])
            yield from try_fill_mine_lava(ex, state, st, reserve_for_water=True)

        if long_trip and high_shaft and resume_route:
            if (yield from self._trip_sweep(
                ex, state, excluded.points, max_mine=6, iron_only=True,
                short_attempts=short_attempts, exclusions=excluded,
            )):
                return []
        elif resume_route or (high_shaft and not long_trip):
            if (observed := (yield from observe_step(st0))) is not None:
                return observed
        stance_retries = 0
        dig_resync_stances: set[tuple[int, int, int]] = set()
        last_drift_step = -1
        try:
            while completed_steps < max_steps:
                status = _halt_residual_motion(ex, state)
                if state.world_scope() != trail_scope:
                    raise Replan("探矿期间角色状态或维度变化，停止下挖")
                status = _settle_prospect_landing(ex, state, status)
                _check_ore_context(ex, state, prospect_epoch, trail_scope)
                status, landed = yield from ensure_dry(status)
                if state.world_scope() != trail_scope or status.get("alive") is False:
                    raise Replan("探矿期间角色状态或维度变化，停止下挖")
                origin = block_cell(status.get("pos") or state.pos)
                x, y, z = origin
                if landed:
                    if long_trip:
                        raise _TripRetreat("离开干燥矿道，停止下探")
                    # The swim is not part of the previous shaft's return trail.
                    next_chunk = (x // 16, z // 16)
                    _check_blocked_chunk(next_chunk)
                    if completed_steps > shaft_start_step:
                        remember_trail()
                    start, start_y, start_chunk = (x, y, z), y, next_chunk
                    waypoints = [[x + 0.5, float(y), z + 0.5]]
                    lowest_y, deepest_trail = y, None
                    primary_route = None
                    high_shaft = dim == "overworld" and y >= _HIGH_SHAFT_Y
                    if high_shaft:
                        max_steps = completed_steps + _prospect_step_limit(y, long_trip, high_shaft=True)
                    surface_checked = origin if _batch_footing(status) else None
                    surface_entry = _batch_footing(status) and has_open_mine_ceiling(ex, status["pos"])
                    resume_target = None
                    visited.clear()
                    heading = self._initial_heading(start, excluded.points)
                    backtracks = stance_retries = water_plug_failures = 0
                    blocked_heading = None
                    shaft_start_step = completed_steps
                    existing_shaft = None
                    seed_shaft = track_primary = can_seed_shaft(after_shore=True)
                else:
                    align_trail(status, origin)
                if y < _SURFACE_Y:
                    if (target := (yield from try_memo_guide(status, origin))) is not None:
                        card_hit("C-1523", "阶梯已到台账铁矿同层，就地开封闭短隧")
                        return [list(target)]
                    if block_cell(state.pos) != origin:
                        continue  # A partial short tunnel can leave a new confirmed landing.
                else:
                    refresh_memo_guide(status, origin)
                if long_trip:
                    yield from self._trip_checkpoint(ex, state, excluded.points)
                    if self._trip_total(state) >= self._trip_target:
                        return []
                    if ((start_y < _SURFACE_Y or resume_route)
                            and completed_steps != last_drift_step
                            and completed_steps % PROSPECT_WIDE_STRIDE == 0):
                        last_drift_step = completed_steps
                        nearby = yield from self._trip_near_iron(
                            ex, state, state.st, excluded, resume_target,
                            epoch=prospect_epoch, scope=trail_scope,
                        )
                        if nearby is not None:
                            return nearby
                        if block_cell(state.pos) != origin:
                            continue  # Rebuild the descent from any confirmed corridor landing.
                if state.count("bucket") and (completed_steps or not surface_entry or y <= _IRON_BRANCH_MAX_Y):
                    yield from fill_prospect_lava()
                yield from self._gravel_sweep.collect(ex, state, state.st, excluded=excluded.points)
                if y <= SHALLOW_IRON_Y or (completed_steps == 0 and y <= _IRON_BRANCH_MAX_Y):
                    if (observed := (yield from observe_step(state.st))) is not None:
                        return observed
                    break
                visited.add((x, z))
                preferred = heading
                if (resume_target is not None and resume_target[1] < y
                        and completed_steps - shaft_start_step < PROSPECT_RADIUS):
                    dx, dz = resume_target[0] - x, resume_target[2] - z
                    if dx or dz:
                        preferred = (1 if dx > 0 else -1, 0) if abs(dx) >= abs(dz) else (0, 1 if dz > 0 else -1)
                elif (memo_guide is not None and memo_guide[1] <= y
                        and math.hypot(memo_guide[0] - x, memo_guide[2] - z) > SHORT_ORE_RADIUS):
                    dx, dz = memo_guide[0] - x, memo_guide[2] - z
                    if dx or dz:
                        preferred = (1 if dx > 0 else -1, 0) if abs(dx) >= abs(dz) else (0, 1 if dz > 0 else -1)
                        if preferred != heading and completed_steps == 0:
                            card_hit("C-1523", "近场无露铁，阶梯方向改指台账里的已知铁矿")
                dirs = (redirect_directions(redirect_route, origin, heading, redirect)
                        if redirect and not completed_steps else (preferred,) + tuple(d for d in CARDINALS if d != preferred))
                side_dirs = ()
                if blocked_heading is not None:
                    blocked_axis = 0 if blocked_heading[0] else 1
                    side_dirs = tuple(d for d in dirs if not d[blocked_axis])
                    dirs = side_dirs + tuple(d for d in dirs if d[blocked_axis])
                columns = [(x + dx, y - 1, z + dz) for dx, dz in dirs]
                sealed = _sealed_cave_columns(ex, state, cave_edges, origin, columns)
                cuts = [cut for cut in columns if (cut[0], cut[2]) not in visited]
                if any(cut in sealed for cut in cuts):
                    card_hit("C-173", "跳过仍封住的自然洞口边")
                    cuts = [cut for cut in cuts if cut not in sealed]
                shaft_steps = completed_steps - shaft_start_step
                start_excluded = shaft_steps == 0 and (start[0], start[2]) in excluded_starts
                cooled_entry = avoid_entry if origin == avoid_entry else None
                if cooled_high_entry is not None and (x, z) == (cooled_high_entry[0], cooled_high_entry[2]):
                    cooled_entry = cooled_high_entry
                start_excluded |= cooled_entry is not None
                available, cooled_hops = [], []
                retired_cuts = blocked_stairs.get(origin, ())
                for cut in cuts:
                    if (cut[0] // 16, cut[2] // 16) in blocked_chunks or cut in retired_cuts:
                        card_hit("C-784", "探铁跳过通往耗尽或积水区块的下一阶")
                        continue
                    iron_cooling = _iron_route_cooling(state, cut, dim)
                    if not start_excluded and is_hop_cluster_blocked(state, cut, dimension=dim):
                        if not iron_cooling:
                            _cool_iron_route(state, cut, dim)
                        cooled_hops.append(cut)
                    elif not iron_cooling:
                        available.append(cut)
                skipped_cuts = len(available) < len(cuts)
                surface = (dim == "overworld" and surface_entry and start_y >= SURFACE_RETRY_Y
                           and 0 <= start_y - y < _SURFACE_COVER_STEPS and shaft_steps < _SURFACE_COVER_STEPS
                           and (not high_shaft or has_open_mine_ceiling(ex, start)))
                safe_candidates, non_cave = ([], []) if start_excluded else _prospect_columns(
                    ex, available, origin, surface=surface, stop_on_non_cave=True,
                )
                pos = (non_cave or safe_candidates)[0] if safe_candidates else None
                if cooled_hops:
                    _check_ore_context(ex, state, prospect_epoch, trail_scope)
                    card_hit("C-235", "探矿选点跳过分段导航冷却簇")
                    ex.log(f"[iron_prospect_hop_cooling] origin={origin} "
                           f"clusters={sorted({_hop_cluster(cut) for cut in cooled_hops})} "
                           f"skipped={cooled_hops} safe={safe_candidates} selected={pos}")
                    if pos is None:
                        card_hit("C-235", "无未冷却的安全落脚方向，挂起探铁")
                        raise _iron_route_blocked(origin, cooled_hops[0], "探矿阶梯没有未冷却的安全落脚方向")
                if pos is None:
                    if sealed and blocked_heading is None:
                        bx, _, bz = next(cut for cut in columns if cut in sealed)
                        blocked_heading = (bx - x, bz - z)
                    # 水路绕行可能在身体高度拆掉同一封堵格。
                    has_water = (not sealed and not start_excluded and not skipped_cuts
                                 and any(column_has_water(ex, cut) for cut in available))
                    retreat_limit = 4 if blocked_heading is not None else 2
                    can_backtrack = len(waypoints) >= 2 and backtracks < retreat_limit
                    if has_water and blocked_heading is None:
                        can_recover_water = not long_trip and (
                            shaft_steps > 0
                            or existing_shaft is not None
                            or mining_name(ex, (x, y + 2, z), dimension=dim, strict=True) in SOLID_SUPPORT
                        )
                        if can_recover_water and water_plug_failures < 2:
                            now = time.monotonic()
                            # Only plugs within the horizontal passage's floor-to-roof span matter here.
                            excluded_cols = {
                                (px, pz) for (px, py, pz), expires in cave_edges.values()
                                if y - 1 <= py <= y + 2 and expires > now
                            }
                            recovered, new_heading = yield from plug_or_detour_water(
                                ex, state, origin, heading, visited=visited, excluded_cols=excluded_cols,
                            )
                            if recovered:
                                heading = new_heading
                                st_rec = state.refresh_status(ex.client, max_age_s=0) or {}
                                cur_rec = st_rec.get("pos") or state.pos
                                nx, ny, nz = map(math.floor, cur_rec)
                                if (nx, ny, nz) != (x, y, z):
                                    align_trail(st_rec, (nx, ny, nz))
                                    visited.add((nx, nz))
                                continue
                            water_plug_failures += 1
                        if not can_recover_water or water_plug_failures >= 2:
                            can_backtrack = False
                    elif (not redirect and not has_water and primary_route is None and not sealed
                          and y >= SURFACE_RETRY_Y and shaft_steps < 4 and (
                        start_excluded or skipped_cuts or _has_surface_obstacle(ex, available, surface=surface)
                    )):
                        if long_trip and self._trip_lease is not None:
                            raise _TripRetreat("浅阶受阻，先结清当前熔炉再换位置")
                        remember_shallow_start(y)
                        new_start = yield from _retry_surface_start(
                            ex, state, status, eligible_surface_start, attempted_starts,
                        )
                        if new_start is None:
                            if cooled_entry is not None:
                                raise _iron_route_blocked(origin, cooled_entry, "旧井口附近未找到安全的新起点")
                            local_blocked = True
                            break
                        if shaft_steps:
                            remember_trail()
                        previous_start = start
                        start = new_start
                        start_y = start[1]
                        start_chunk = (start[0] // 16, start[2] // 16)
                        high_shaft = dim == "overworld" and start_y >= _HIGH_SHAFT_Y
                        lowest_y, deepest_trail = start_y, None
                        max_steps = _prospect_step_limit(start_y, long_trip, high_shaft=high_shaft)
                        if long_trip:
                            self._anchor_trip(ex, state, start)
                            self._trip_high_shaft = high_shaft
                        waypoints = [[start[0] + 0.5, float(start_y), start[2] + 0.5]]
                        surface_checked = start
                        surface_entry = has_open_mine_ceiling(ex, waypoints[0])
                        resume_target = None
                        visited.clear()
                        completed_steps = shaft_start_step = backtracks = water_plug_failures = stance_retries = 0
                        blocked_heading = None
                        heading = self._initial_heading(start, excluded.points)
                        existing_shaft = None
                        seed_shaft = track_primary = can_seed_shaft()
                        yield rec("iron_prospect_restart", pos=list(start), previous_start=list(previous_start),
                                  completed_steps=shaft_steps)
                        continue
                    elif start_excluded:
                        local_blocked = True
                        break
                    if not has_water and blocked_heading is None and (
                        y <= _IRON_BRANCH_MAX_Y or (high_shaft and y <= _IRON_BAND_TOP)
                    ):
                        break  # Search this dry level before backing out of the iron band.
                    # 沿已验证的阶梯后退一级尝试侧向分支。
                    if can_backtrack and (blocked_heading is None or origin == block_cell(waypoints[-1])):
                        prev = waypoints[-2]
                        remember_trail()
                        # §4.1: range=1 可在邻格停步，这里必须落回上一阶的脚格。
                        card_hit("C-537", "探铁受阻，改用精确移动回退到上一阶")
                        previous_cell = block_cell(prev)
                        allow_surface_snow = previous_cell[1] >= SURFACE_RETRY_Y
                        if allow_surface_snow:
                            card_hit("C-1034", "探铁回退至地表高度的上一阶时启用薄雪落脚复核")
                        status = yield from move_local(
                            ex, state, prev, rng=0.4, require_move=True, allow_surface_snow=allow_surface_snow,
                        )
                        if block_cell(status.get("pos") or state.pos) != previous_cell:
                            raise Replan("未确认退到上一阶，保留原阶梯轨迹供退出")
                        if has_water and blocked_heading is not None:
                            card_hit("C-751", "已封洞口回退途中遇水，不再横绕并确认退回上一矿阶路点")
                        backtracks += 1
                        if backtracks > 2:
                            card_hit("C-574", "已封自然洞口受阻，确认回退到第三级或第四级")
                        if start_y > SHALLOW_IRON_Y and previous_cell[1] > y:
                            # Use spare capacity first; never add more than the confirmed rise.
                            needed = completed_steps + previous_cell[1] - SHALLOW_IRON_Y
                            if needed > max_steps:
                                max_steps += min(previous_cell[1] - y, needed - max_steps)
                                card_hit("C-437", "确认回退抬升，补回下探 Y=16 所需的阶梯预算")
                        preserve_bottom()
                        waypoints.pop()
                        continue
                    if has_water:
                        if long_trip and (self._trip_lease is not None or shaft_steps > 0
                                          or recorded_workings(state, status["pos"])):
                            raise _IronShaftBlocked("下一阶未证实干路，保留出口不封堵")
                        water_blocked = True
                        flooded_chunks.add((x // 16, z // 16))
                        flooded_chunks.add(start_chunk)
                        if blocked_heading is not None:
                            card_hit("C-751", "洞口回退止于积水方向，按水路受阻退出")
                        if long_trip:
                            card_hit("C-676", "长趟无租约且首阶遇水，标记积水区块等待换区")
                    break
                visited.add((pos[0], pos[2]))
                budget = {}
                if long_trip:
                    keep_open = {(pos[0], pos[1] + dy, pos[2]) for dy in range(-1, 4)}
                    yield from self._trip_guard(ex, state, cuts=3, descending=True, protected=keep_open)
                    if low_conservation_pick_budget(state, STONE_OR_BETTER_PICKS, threshold=MIN_EXIT_USES + 3):
                        names = mining_names(ex, ((pos[0], pos[1] + dy, pos[2]) for dy in (0, 1, 2)), dimension=dim)
                        if any(name in CONSERVATION_BLOCKS for name in names.values()):
                            yield from restock_conservation_pick(ex, state, reserved_columns=visited)
                            yield from _rejoin_prospect_after_restock(
                                ex, state, origin, pos, waypoints, scope=trail_scope, epoch=prospect_epoch,
                                surface=surface,
                            )
                            yield from self._trip_guard(ex, state, cuts=3, descending=True, protected=keep_open,
                                                        prepare=False)

                    def before_dig(_):
                        yield from self._trip_guard(ex, state, cuts=1, protected=keep_open, prepare=False)
                        return True

                    budget = dict(before_dig=before_dig, plug_caves=False)
                if restoring_pick:
                    budget["after_dig"] = stop_pick_stairs
                try:
                    coal_cut = iron_cut = False
                    with closing(mine_step(
                        ex, state, pos, collect_ores=_IRON_VEIN_ORES, spare_pick_reserved=visited, surface=surface,
                        dig_resync_stances=dig_resync_stances,
                        allow_entry_reanchor=stance_retries < 4,
                        **budget,
                    )) as cuts_flow:
                        while True:
                            try:
                                step = next(cuts_flow)
                            except StopIteration as done:
                                dest, _ = done.value
                                break
                            if step["op"] == "dig":
                                dug = bare((step.get("result") or {}).get("dug"))
                                coal_cut |= dug in _COAL_ORES
                                iron_cut |= dug in _IRON_VEIN_ORES
                            yield step
                except MineStepUnsafe as err:
                    if err.reason == "cave_breach" and err.origin is not None and err.plugged_cell is not None:
                        if state.world_scope() != trail_scope:
                            raise
                        cave_edges[(err.origin, block_cell(pos))] = (
                            err.plugged_cell, time.monotonic() + _CAVE_BREACH_TTL_S,
                        )
                        card_hit("C-173", "记录成功封堵的探铁阶梯边")
                        if state.count("raw_iron"):
                            return []
                        continue
                    if err.stage == "stance":
                        _check_ore_context(ex, state, prospect_epoch, trail_scope)
                        if err.reason == "entry_footing" or stance_retries >= 4:
                            card_hit("C-1282", "探铁起点未能确认稳定实底或站位重试耗尽，挂起至换区")
                            raise EnvBlocked(
                                str(err), missing_predicate="dry_iron_shaft", wake_on="chunk_moved",
                                searched_volume=f"探矿脚格 {err.origin or origin} 及紧邻踏格",
                            ) from err
                        if err.reason == "entry_reanchored":
                            current = state.st
                            new_origin = block_cell(current["pos"])
                            _check_blocked_chunk((new_origin[0] // 16, new_origin[2] // 16))
                            align_trail(current, new_origin, lost_tread=err.origin)
                            if long_trip:
                                self._anchor_trip(ex, state, new_origin)
                        elif (err.raised_stance is not None and block_cell(waypoints[-1]) == origin
                              and (len(waypoints) == 1
                                   or _stair_edge(block_cell(waypoints[-2]), err.raised_stance))):
                            _, raised_y, _ = err.raised_stance
                            preserve_bottom()
                            waypoints[-1] = [x + 0.5, float(raised_y), z + 0.5]
                            if start == (x, y, z):
                                start, start_y = err.raised_stance, raised_y
                            yield rec("stair_reanchor", pos=err.raised_stance, reason=str(err))
                        visited.discard((pos[0], pos[2]))
                        stance_retries += 1
                        continue
                    if completed_steps > shaft_start_step:
                        continue
                    if err.stage == "cut" and (sealed or any(
                        (cut[0], cut[2]) not in visited and safe_mine_column(ex, cut, surface=surface)
                        for cut in available
                    )):
                        continue
                    raise
                except Replan as err:
                    if _iron_move_stalled_early(err):
                        after = state.refresh_status(ex.client, max_age_s=0)
                        _record_iron_early_stall(ex, state, origin, pos, after, epoch=prospect_epoch, scope=trail_scope)
                    if isinstance(err, MineStepRouteCooling):
                        _check_ore_context(ex, state, prospect_epoch, trail_scope)
                        if state.count("raw_iron_block"):
                            yield from self._unpack_raw_iron_blocks(ex, state)
                        if state.count("raw_iron"):
                            return []
                        # Reconsider this cut only through the cooldown filter; don't mistake it for a visited stair.
                        visited.discard((pos[0], pos[2]))
                        continue
                    raise
                if dest is None:
                    return []
                stance_retries = 0
                heading = (pos[0] - x, pos[2] - z)
                if heading in side_dirs:
                    card_hit("C-574", "回退后沿已封洞口的正交方向确认下阶")
                blocked_heading = None
                waypoints.append(dest)
                previous = waypoints[-2]
                if (dest[1] < previous[1] and _stair_edge(block_cell(previous), block_cell(dest))
                        and state.world_scope() == trail_scope and state.st.get("alive") is not False):
                    # Extend the live escape trail without replaying the whole prefix on each landing.
                    record_mine_trail(state, (previous, dest), scope=trail_scope, extend=True, dry_descent=True)
                    card_hit("C-1004", "探铁确认下阶后立即续记实走矿道")
                completed_steps += 1
                if high_shaft:
                    old_limit = _prospect_step_limit(start_y, long_trip, high_shaft=False)
                    if completed_steps - shaft_start_step == old_limit + 1:
                        card_hit("C-345", "高海拔铁井实际越过旧探矿级数上限")
                if long_trip:
                    self._trip_landing(origin, block_cell(dest))
                    if completed_steps == MAX_PROSPECT_STEPS + 1:
                        card_hit("C-237", "实际落地越过旧 56 级探矿上限")
                elif completed_steps == max(PROSPECT_STEPS, start_y - SHALLOW_IRON_Y) + 1:
                    card_hit("C-459", "短趟下探实际用到新增的四级余量")
                _IRON_EARLY_STALLS.pop(state, None)
                if cooled_hops:
                    ex.log(f"[iron_prospect_hop_cooling] origin={origin} confirmed_landing={tuple(pos)}")
                if track_primary and not primary_has_route:
                    _check_ore_context(ex, state, prospect_epoch, trail_scope)
                    if seed_shaft:
                        # An excluded, route-less surface attempt is abandoned: this cut is the new primary.
                        memo.set_mine_shaft(
                            block_cell(waypoints[0]), dimension=dim, lowest_pos=dest, heading=heading,
                            promote=True,
                        )
                        seed_shaft = False
                    elif not high_shaft or dest[1] < lowest_y:
                        memo.update_mine_shaft(dimension=dim, lowest_pos=dest, heading=heading)
                if pos[1] < lowest_y:
                    lowest_y, deepest_trail = pos[1], None
                if dest[1] <= DEEP_SHAFT_MAX_Y and (
                    len(waypoints) == 2 or dest[1] in (DEEP_SHAFT_MAX_Y, waypoints[0][1] - DEEP_SHAFT_MIN_DROP)
                ):
                    remember_trail(checkpoint=True)
                side_iron = False
                if dim == "overworld" and not restoring_pick:
                    before = (state.count("raw_iron"), state.count("raw_iron_block"))
                    yield from sweep_side(block_cell(dest))
                    side_iron = before != (state.count("raw_iron"), state.count("raw_iron_block"))
                if coal_cut and not pickup_attempted:
                    landing = block_cell(dest)
                    pickup_cell = yield from _pickup_stair_drop(
                        ex, state, landing, epoch=prospect_epoch, scope=trail_scope, item="coal",
                    )
                    if pickup_cell is not None:
                        pickup_attempted = True
                        if pickup_cell != landing:
                            preserve_bottom()
                            visited.add((pickup_cell[0], pickup_cell[2]))
                            if long_trip:
                                self._trip_landing(landing, pickup_cell)
                if long_trip and iron_cut:
                    landing = block_cell(state.pos)
                    pickup_cell = yield from _pickup_stair_drop(
                        ex, state, landing, epoch=prospect_epoch, scope=trail_scope, item="raw_iron",
                    )
                    if pickup_cell is not None and pickup_cell != landing:
                        preserve_bottom()
                        visited.add((pickup_cell[0], pickup_cell[2]))
                        self._trip_landing(landing, pickup_cell)
                if restoring_pick and pick_target_reached():
                    return []
                if long_trip and side_iron:
                    yield from self._trip_checkpoint(ex, state, excluded.points)
                    if high_shaft or self._trip_total(state) >= self._trip_target:
                        return []
                if long_trip and (high_shaft or completed_steps % 2 == 0):
                    if high_shaft and iron_cut:
                        yield from self._trip_checkpoint(ex, state, excluded.points)
                    mined = yield from self._trip_sweep(
                        ex, state, excluded.points, max_mine=6, iron_only=high_shaft or dim == "overworld",
                        short_attempts=short_attempts, exclusions=excluded,
                    )
                    if (high_shaft and mined) or self._trip_total(state) >= self._trip_target:
                        return []
                observation = None if long_trip and high_shaft else (yield from observe_step(state.st))
                if observation is not None:
                    if state.count("raw_iron_block"):
                        yield from self._unpack_raw_iron_blocks(ex, state)
                    return observation
                if not long_trip and not restoring_pick and completed_steps > 0 and completed_steps % 4 == 0:
                    if dim != "overworld":
                        yield from mine_reachable_ores_and_record(
                            ex, state, scan_radius=8, max_mine=2, dimension=dim, excluded=excluded.points,
                            target_ores=IRON_ORES, skip_target_ores=True, excluded_bonus_ores=COPPER_ORE_FAMILY,
                            allow_scan=True,
                        )
                    if not self.night_furnace:
                        yield from self._bonus_copper(ex, state, excluded=excluded.points)
        finally:
            if completed_steps > shaft_start_step:
                remember_trail()

        cur_end = tuple(map(math.floor, (state.refresh_status(ex.client, max_age_s=0).get("pos") or state.pos)))
        branch_empty = False
        branch_cut_blocked = False
        incomplete_branch = False
        branch_top = _IRON_BAND_TOP if high_shaft else _IRON_BRANCH_MAX_Y
        cave_limited = not water_blocked and blocked_heading is not None
        safe_end = not (water_blocked or local_blocked or cave_limited)
        if safe_end and cur_end[1] < _SURFACE_Y:
            if (target := (yield from try_memo_guide(state.st, cur_end))) is not None:
                card_hit("C-1523", "铁层近场无露铁，按台账已知铁矿开同层封闭短隧")
                return [list(target)]
            cur_end = block_cell(state.pos)
        searched_layer = safe_end and cur_end[1] <= branch_top
        if searched_layer:
            def skip_target(cell) -> bool:
                stance = state.st if state.st.get("pos") is not None else state.pos
                return excluded.blocks_walk(ex, stance, cell)

            at_iron_layer = cur_end[1] <= _IRON_BRANCH_MAX_Y
            # Extend multi-round search only from a settled stance in the upper band.
            # A transient descent sample may still settle on the previous stair.
            progress = BranchProgress() if (cur_end[1] <= SHALLOW_IRON_Y
                                            or (at_iron_layer and _batch_footing(state.st))) else None
            heading_override = (redirect_directions(redirect_route, cur_end, heading, redirect)[0]
                                if redirect and not completed_steps else None)
            # C-1523：本层近场没有露铁时，鱼骨主轴也改指台账里最近的已知铁矿方向。
            if heading_override is None and memo_guide is not None:
                dx, dz = memo_guide[0] - cur_end[0], memo_guide[2] - cur_end[2]
                if dx or dz:
                    heading_override = ((1 if dx > 0 else -1, 0) if abs(dx) >= abs(dz)
                                        else (0, 1 if dz > 0 else -1))
            zero_rounds = 0
            round_start = cur_end
            track_shaft = track_primary and cur_end == block_cell(waypoints[-1])
            branch_stop = None

            def observe_branch():
                _check_ore_context(ex, state, prospect_epoch, trail_scope)
                st = state.st
                if (st.get("alive") is False or st.get("ready") is False or not _batch_footing(st)
                        or block_cell(state.pos)[1] != cur_end[1]):
                    raise _TripRetreat("支道未确认在原矿层干燥落脚，停止续挖")
                if time.monotonic() >= prospect_deadline:
                    raise _TripRetreat("达到采掘时间边界，停止鱼骨续挖")
                if not long_trip and (reason := _iron_work_block(state, st)):
                    raise _TripRetreat(reason)

            def guard_branch(cell):
                nonlocal branch_stop
                try:
                    if long_trip:
                        yield from self._trip_guard(ex, state, cuts=1, protected=(cell,), prepare=False)
                    else:
                        observe_branch()
                        if sum(trip_picks(state)) <= MIN_EXIT_USES:
                            raise _TripRetreat("继续开凿支道将耗尽返程耐久")
                except _TripRetreat as err:
                    branch_stop = err
                    return False
                return True

            def prepare_branch(cells):
                names = mining_names(ex, cells, state=state, dimension=dim, opaque=cells)
                cuts = sum(name not in AIR for name in names.values())
                if cuts and long_trip:
                    if at_iron_layer:
                        yield from self._trip_guard(ex, state, cuts=cuts, protected=cells)
                    else:
                        observe_branch()
                        state.refresh_inventory(ex.client)
                elif cuts:
                    if progress is not None:
                        observe_branch()
                    state.refresh_inventory(ex.client)
                    uses = sum(trip_picks(state))
                    if uses <= MIN_EXIT_USES + cuts and (yield from craft_trip_gear(
                        ex, state, "stone_pickaxe", reserve=MIN_EXIT_USES,
                        protected=(*cells, *(block_cell(wp) for wp in waypoints)),
                    )):
                        card_hit("C-611", "浅铁层支道就地补石镐后继续开凿")
                if (cuts and any(name in CONSERVATION_BLOCKS for name in names.values())
                        and low_conservation_pick_budget(
                            state, STONE_OR_BETTER_PICKS, threshold=MIN_EXIT_USES + cuts,
                        )):
                    reserved = {(x, z) for x, _, z in cells}
                    reserved.update((x, z) for x, _, z in map(block_cell, waypoints))
                    yield from restock_conservation_pick(ex, state, reserved_columns=reserved)
                return STONE_OR_BETTER_PICKS

            if at_iron_layer:
                card_hit("C-611", "铁层近场无露铁，改挖两组 16 格鱼骨支道")
            if not long_trip and not high_shaft and start_y <= SHALLOW_IRON_Y:
                card_hit("C-570", "已在铁矿峰值或更低层，跳过向下斜挖")
            if high_shaft and cur_end[1] > _IRON_BRANCH_MAX_Y:
                card_hit("C-345", "在主产带内以实际井底高度展开平推")
            elif cur_end[1] > SHALLOW_IRON_Y:
                card_hit("C-459", "在 Y=17–19 的实际落点尝试支矿")
            for round_index in range(_IRON_BRANCH_ROUNDS if progress is not None else 1):
                # The initial two groups count against the existing same-layer search limit.
                if progress is not None and progress.groups_started >= _IRON_BRANCH_ROUNDS:
                    break
                if long_trip:
                    yield from self._trip_checkpoint(ex, state, excluded.points)
                    if self._trip_total(state) >= self._trip_target:
                        return []
                    if not at_iron_layer:
                        yield from self._trip_guard(ex, state, cuts=2, protected=self._trip_protected())
                    card_hit("C-570", "长趟鱼骨使用半径 12 扫描暴露矿")
                if progress is not None:
                    observe_branch()
                    previous_cuts = progress.cut_cells
                    if round_index:
                        if cur_end[1] > SHALLOW_IRON_Y:
                            card_hit("C-1280", "浅铁带首轮鱼骨未见铁，按已核验落点同层续探")
                        card_hit("C-570", "脊柱受阻后改向续挖鱼骨" if progress.turn
                                 else "从已推进的脊柱端点续挖鱼骨")
                try:
                    branch_ores = yield from branch_mine_level(
                        ex,
                        state,
                        level_y=cur_end[1],
                        target_ores=IRON_ORES,
                        bonus_ores=_IRON_TRIP_SIDE_ORES if dim == "overworld" else _COAL_ORES,
                        scan_radius=12 if long_trip else 16,
                        max_length=16,
                        scan_stride=3,
                        rib_groups=2 if at_iron_layer and round_index == 0 else 1,
                        dimension=dim,
                        excluded=excluded.points | self._trip_protected() if long_trip else excluded.points,
                        skip_target=skip_target if excluded.caves else None,
                        track_primary_shaft=track_shaft,
                        excluded_bonus_ores=COPPER_ORE_FAMILY,
                        collect_bonus=not restoring_pick and (dim == "overworld" or not long_trip or self._trip_first_ingot),
                        side_sweep=sweep_branch if dim == "overworld" else None,
                        on_landing=self._trip_landing if long_trip else None,
                        before_dig=guard_branch if long_trip or progress is not None else None,
                        observe_stance=observe_branch if progress is not None else None,
                        prepare_picks=prepare_branch if at_iron_layer or long_trip else None,
                        on_scan=fill_prospect_lava if at_iron_layer else None,
                        heading_override=heading_override,
                        progress=progress,
                        dig_resync_stances=dig_resync_stances,
                    )
                except MineStepUnsafe as err:
                    if branch_stop is not None and err.stage == "budget":
                        raise branch_stop from err
                    raise
                if branch_ores or self.has_iron_input(state):
                    return branch_ores
                if progress is None:
                    break
                end_cell = block_cell(state.pos)
                observe_branch()
                stalled = end_cell == round_start and progress.cut_cells == previous_cuts
                if stalled and progress.cut_failed and not progress.advanced:
                    card_hit("C-715", "开凿受阻且无一步推进，结束本趟鱼骨续挖")
                    branch_cut_blocked = True
                    break
                zero_rounds = zero_rounds + 1 if stalled and not progress.cut_failed else 0
                if zero_rounds == 2:
                    break
                heading_override = progress.turn or heading_override
                round_start = end_cell
            branch_empty = (branch_cut_blocked or progress is None
                            or progress.cut_cells >= _IRON_BRANCH_EXHAUSTED_CELLS or zero_rounds == 2)
            incomplete_branch = not branch_empty

        end = tuple(map(math.floor, state.pos))
        if water_blocked:
            raise EnvBlocked(
                f"探矿遇水矿洞（Y={start_y} 到 {end[1]}，走完 {completed_steps}/{max_steps} 级），直接绕开换区探索",
                missing_predicate="dry_iron_shaft",
                searched_volume=f"起点 {start} 遇水矿洞，已标记积水区块 {start_chunk} 与 {(end[0] // 16, end[2] // 16)}",
                wake_on="chunk_moved",
            )
        if cave_limited:
            card_hit("C-173", "无安全方向，只挂起探铁而不标记区块耗尽")
            raise EnvBlocked(
                "局部探矿阶梯遇到已封自然洞口，未找到其他安全方向；需换起点",
                missing_predicate="exposed_iron",
                searched_volume=f"起点 {start} 至 {end}，已探 {completed_steps}/{max_steps} 级阶梯",
                wake_on="chunk_moved",
            )
        shaft_steps = completed_steps - shaft_start_step
        incomplete_high = False
        # Reaching the old tail is not progress on a new stair. Keep the exit trail,
        # but do not let a surface chunk change send prospecting back to this dead end.
        # 浅铁井鱼骨已耗尽且一个阶梯都没下探，同样只是复走旧井底（Y=16 的 0/0 级空跑）。
        spent_tail = (resumed_shaft is not None and start == end == resumed_shaft[1]
                      and shaft_steps == 0 and branch_empty and end[1] <= _IRON_BRANCH_MAX_Y)
        if (resumed_shaft is not None and start == end == resumed_shaft[1]
                and shaft_steps == 0 and (spent_tail or not (searched_layer or local_blocked))
                and iron_reentry_stance_safe(state.st)):
            _check_ore_context(ex, state, prospect_epoch, trail_scope)
            shaft_entry = resumed_shaft[0]
            cool_shaft_entry(state, shaft_entry, dimension=dim)
            _cool_iron_route(state, shaft_entry, dim)
            card_hit("C-770", "续探旧井底零推进，冷却已走井口")
            if spent_tail:
                card_hit("C-1487", "浅铁井同层鱼骨耗尽且零下探，冷却井口不再复走该井")
            if end[1] <= _IRON_BAND_TOP + 4:
                exhausted_shafts.update((start_chunk, (end[0] // 16, end[2] // 16),
                                         (shaft_entry[0] // 16, shaft_entry[2] // 16)))
                card_hit("C-770", "铁带附近旧井底无法下探或开支道，标记井口和井底区块耗尽")
        elif high_shaft and not searched_layer and (shaft_steps > 0 or primary_route is not None):
            incomplete_high = True
            local_blocked = True
            if primary_route is None:
                remember_shallow_start(end[1])
            if lowest_y > _IRON_BAND_TOP and shaft_steps >= 8:
                card_hit("C-345", "未抵主产带，保留半截铁井而不标耗尽")
        elif (
            (branch_cut_blocked and end[1] <= _IRON_BRANCH_MAX_Y) or (high_shaft and searched_layer)
            or ((shaft_steps >= 8 or (shaft_steps >= max_steps and end[1] <= SHALLOW_IRON_Y))
                and (start_y - end[1] >= 6 or end[1] <= SHALLOW_IRON_Y + 16))
        ):
            if branch_empty and ((high_shaft and searched_layer) or end[1] <= _IRON_BRANCH_MAX_Y):
                if primary_route is not None:
                    x, _, z = primary_route[0]
                    exhausted_shafts.add((x // 16, z // 16))
                exhausted_shafts.add(start_chunk)
                exhausted_shafts.add((end[0] // 16, end[2] // 16))
                if branch_cut_blocked:
                    card_hit("C-797", "鱼骨开凿无推进，标记井底区块耗尽并交还换区")
            else:
                card_hit("C-459", "未在有效深度完成无矿的支道尝试，保留矿井")
        elif not local_blocked:
            local_blocked = remember_shallow_start(end[1])
            if not local_blocked and shaft_steps:
                card_hit("C-113", "未达有效下探门槛，不标记区块耗尽")
        scan_scope = (f"浅壁半径 {_HIGH_ORE_RADIUS}" if high_shaft else
                      f"仅查近场 {MINING_REACH} 格" if in_reach_only else "半径 32/64")
        if incomplete_branch:
            blocked = _IronBranchIncomplete
        elif branch_empty and end[1] <= _IRON_BRANCH_MAX_Y:
            blocked = _IronRibsEmpty
        else:
            blocked = EnvBlocked
        raise blocked(
            f"{scan_scope} 内未找到可采的暴露铁矿，"
            + ("铁层支道搜索未发现；" if blocked is _IronRibsEmpty else "")
            + f"安全阶梯探矿仍未发现（Y={start_y} 到 {end[1]}，走完 {completed_steps}/{max_steps} 级，"
              f"浅矿目标 Y≈{SHALLOW_IRON_Y}）；"
            + ("保留原井，等待续挖" if incomplete_high or incomplete_branch else
               "可换附近起挖柱位" if local_blocked else
               "先返浅层或换区域探索" if branch_cut_blocked and end[1] < 0 else
               "保留已验证矿道，不自动返表" if blocked is _IronRibsEmpty and not branch_cut_blocked
               else "需换区域探索"),
            missing_predicate="exposed_iron",
            searched_volume=(f"起点 {start} 暴露矿扫描{scan_scope}；"
                             f"跳过 {len(excluded.points)} 个已试矿点与 {len(excluded.caves)} 个洞簇；"
                             f"至 {end} 阶梯 {completed_steps}/{max_steps} 级"),
            wake_on=("cooldown" if incomplete_branch else "cell_or_inventory_changed" if local_blocked
                     else "chunk_moved"),
            retry_after_s=30.0 if incomplete_branch else 0.0,
        )

    def _skip_uncollected_ore(self, ex, state, pos, err: _OreDropUncollected,
                              previous_loss, candidates, excluded: _OreExclusions):
        cell = tuple(pos)
        vein = err.vein
        if state.inventory_dirty:
            state.refresh_inventory(ex.client)
        if full_without_pickup_stack(state, (err.drop,)):
            stale_walk = excluded.walk_failed.intersection(vein)
            excluded.walk_failed.difference_update(stale_walk)
            excluded.points.difference_update(stale_walk)
            card_hit("C-786", "满包失收不拉黑铁矿脉，等待清包后复采")
            raise OrePickupFull(err.drop) from err
        excluded.points.update(vein)
        excluded.walk_failed.difference_update(vein)
        if len(vein) > 1:
            # The batch confirmed at least two adjacent digs, but none of their drops entered inventory.
            previous_loss = vein[1]
        nearby = self._ore_candidates(ex, state, radius=8, excluded=excluded, max_dy=4.0)
        same_vein = previous_loss is not None and math.dist(previous_loss, cell) <= ORE_VEIN_RADIUS
        blocked = set()
        if same_vein:
            # 挖掉第二块可能露出之前未见的矿；以两次失收为种子，纳入相连的已观测矿格。
            observed = {tuple(p) for p in (*candidates, *nearby)} - excluded.points
            blocked = {p for p in observed if min(math.dist(p, cell), math.dist(p, previous_loss)) <= ORE_VEIN_RADIUS}
            frontier = list(blocked)
            observed.difference_update(blocked)
            while frontier and observed:
                anchor = frontier.pop()
                neighbors = {p for p in observed if math.dist(p, anchor) < 2}
                frontier.extend(neighbors)
                blocked.update(neighbors)
                observed.difference_update(neighbors)
            if blocked:
                # A drop lost over a cavity is not evidence against ore above a solid floor.
                floors = {p: (p[0], p[1] - 1, p[2]) for p in blocked}
                blocks = mining_blocks(ex, floors.values(), state=state, max_age_s=MINING_PROBE_MAX_AGE_S)
                supported = {
                    p for p, floor in floors.items()
                    if (block := blocks.get(floor)) and bare(block.get("name")) in SOLID_SUPPORT
                    and not matches_fluid(block)
                }
                if supported:
                    blocked.difference_update(supported)
                    if _first_pick_batch(state):
                        card_hit("C-1256", "补铁镐时同脉失收不拉黑已核验干燥实底的余矿")
                    else:
                        card_hit("C-1613", "普通补铁失收后保留同脉已核验干燥实底的余矿")
            excluded.points.update(blocked)
            excluded.walk_failed.difference_update(blocked)
        yield rec("ore_route_skip", pos=pos, error_code="drop_uncollected", vein_blacklisted=len(blocked))
        return same_vein, any(tuple(p) not in excluded.points for p in nearby)

    def _sweep_adjacent_vein(
        self, ex: "Executor", state: "State", excluded: _OreExclusions,
    ) -> Iterator[dict]:
        """采满当次目标粗铁后，检查紧邻 5 格内同矿脉暴露铁矿并顺手挖完，避免重复下矿。"""
        if self.args["count"] < 2 or best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
            return
        vein_cap = min(16, max(12, self.args["count"] + 6)) if self.args["count"] >= 3 else min(12, self.args["count"] + 6)
        previous_loss = None
        for _ in range(vein_cap):
            if state.count("raw_iron") >= vein_cap or best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
                return
            nearby = self._ore_candidates(ex, state, radius=5, excluded=excluded, max_dy=4.0)
            if not nearby:
                return
            vpos = nearby[0]
            try:
                yield from self._mine(
                    ex, state, vpos, IRON_ORES, "raw_iron", candidates=nearby, excluded=excluded,
                    max_blocks=vein_cap - state.count("raw_iron"), allow_surplus=False,
                )
            except _OreDropUncollected as err:
                same_vein, _ = yield from self._skip_uncollected_ore(
                    ex, state, vpos, err, previous_loss, nearby, excluded,
                )
                if same_vein:
                    return
                previous_loss = tuple(vpos)
            except OrePickupFull:
                return  # This sweep is optional; smelt the batch already collected.
            except (_UnsafeOreBatch, MiningToolUnavailable):
                raise
            except Replan as err:
                code, _ = failure(err)
                if code in ("dead", "not_ready") or _is_ore_preemption(err, code):
                    raise
                failed_cell = tuple(err.pos if isinstance(err, _OreDigFailed) else vpos)
                excluded.points.add(failed_cell)
                excluded.walk_failed.discard(failed_cell)
                state.refresh_inventory(ex.client)
                if best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
                    return
            else:
                previous_loss = None

    def _collect(
        self, ex: "Executor", state: "State", *, pick_target: int | None = None,
    ) -> Generator[dict, None, dict[Cell, Cell] | None]:
        status = state.refresh_status(ex.client, max_age_s=0)
        scope, epoch = state.world_scope(), ex._preempt_epoch
        excluded = _session_excluded_for(ex.client, state)
        if reason := _iron_work_block(state, status):
            raise Replan(reason)
        cur_col = (status.get("pos") or state.pos) if isinstance(status, dict) else state.pos
        high_shaft = _high_iron_context(state, block_cell(cur_col))
        first_batch = _first_pick_batch(state) if high_shaft else 0
        target = pick_target if pick_target is not None else min(self.args["count"], first_batch or self.args["count"])
        route_failures = (
            sum(1 for p in excluded.points if math.hypot(p[0] - cur_col[0], p[2] - cur_col[2]) <= 32.0)
            if isinstance(cur_col, (list, tuple)) and len(cur_col) >= 3
            else len(excluded.points)
        )
        checked_wide_shallow = False
        previous_loss = None
        short_attempts = {}
        searched_shafts: dict[Cell, Cell] = {}
        for _ in range((pick_target or self.args["count"]) + MAX_ORE_ROUTE_FAILURES + 4):
            # 同一深洞常返回多块矿。直达预算用完后，只试一次 64 格浅表露矿便切入近场阶梯探矿。
            in_reach_only = route_failures >= MAX_ORE_ROUTE_FAILURES
            targets = {}
            candidates = self._ore_candidates(
                ex, state, excluded=excluded, in_reach_only=in_reach_only, near_shallow=high_shaft,
                tunnel_targets=targets,
            )
            if (yield from self._try_short_ore(
                ex, state, excluded, targets, short_attempts, candidates=candidates,
                first_batch=target if first_batch or pick_target is not None else None,
            )):
                previous_loss = None
                if state.count("raw_iron") >= target:
                    break
                continue
            if not candidates:
                if state.count("raw_iron"):
                    return
                before_prospect = state.count("raw_iron")
                candidates = yield from self._prospect(
                    ex, state, excluded,
                    in_reach_only=in_reach_only,
                    checked_wide_shallow=checked_wide_shallow,
                    pick_target=pick_target,
                    short_attempts=short_attempts,
                    searched_shafts=searched_shafts,
                )
                if pick_target is not None and state.count("raw_iron_block"):
                    yield from self._unpack_raw_iron_blocks(ex, state, target=pick_target)
                if state.count("raw_iron") > before_prospect:
                    previous_loss = None
                if in_reach_only:
                    checked_wide_shallow = True
                if state.count("raw_iron") >= target:
                    break
                if state.count("raw_iron") and not candidates:
                    return
                if not candidates:
                    continue
            pos = candidates[0]
            if high_shaft and eye_to_block_dist(state.st, pos) > PROSPECT_RADIUS:
                card_hit("C-345", "探铁优先尝试 16 格内浅壁露铁")
            origin, epoch, scope = block_cell(state.pos), ex._preempt_epoch, state.world_scope()
            try:
                yield from self._mine(
                    ex, state, pos, IRON_ORES, "raw_iron", candidates=candidates, excluded=excluded,
                    max_blocks=target - state.count("raw_iron"), allow_surplus=not first_batch and pick_target is None,
                    allow_drift=True,
                )
            except _OreDropUncollected as err:
                same_vein, has_more = yield from self._skip_uncollected_ore(
                    ex, state, pos, err, previous_loss, candidates, excluded,
                )
                if not has_more and not (same_vein and any(tuple(p) not in excluded.points for p in candidates)):
                    if state.count("raw_iron"):
                        return
                    previous_loss = None
                    card_hit("C-1009", "首批铁矿失收且近场无备选，保留排除点并继续搜矿或探矿")
                    continue
                previous_loss = None if same_vein else tuple(pos)
                continue
            except (_UnsafeOreBatch, MiningToolUnavailable):
                raise
            except Replan as err:
                code, _ = failure(err)
                # 安全层抢占不是不可达证据，也不能用 /stop 打断安全层的逃生动作。
                if _is_ore_preemption(err, code):
                    raise
                if isinstance(err, _OreApproachFailed) and _iron_move_stalled_early(err):
                    after = state.refresh_status(ex.client, max_age_s=0)
                    _record_iron_early_stall(ex, state, origin, pos, after, epoch=epoch, scope=scope)
                    raise
                if isinstance(err, _OreDigFailed):
                    pos = err.pos
                if isinstance(err, _OreRouteUnconfirmed) or (isinstance(err, NavRouteBlocked) and err.__cause__ is None):
                    code = "arrival_unconfirmed"
                elif code == "read_timeout":
                    code = "move_timeout"
                elif code == "network" and ("timed out" in str(err).lower() or "timeout" in str(err).lower()):
                    code = "move_timeout"
                dig_skip = code in ("dig_unconfirmed", "out_of_reach", "protected_region")
                route_skip = code in (
                    "path_not_found", "unreachable", "move_timeout", "timeout", "stalled", "arrival_unconfirmed",
                )
                if route_skip:
                    _halt_residual_motion(ex, state)
                if not dig_skip and (
                    (
                        in_reach_only
                        and eye_to_block_dist(state.st, pos) <= MINING_REACH
                        and can_reach_block(ex, state.st, pos, reach=MINING_REACH)
                    )
                    or not route_skip
                ):
                    raise
                excluded.points.add(tuple(pos))
                if route_skip:
                    excluded.walk_failed.add(tuple(pos))
                else:
                    excluded.walk_failed.discard(tuple(pos))
                err_st = state.refresh_status(ex.client, max_age_s=0)
                err_cur = err_st.get("pos") or state.pos
                err_dim = str(err_st.get("dimension") or "overworld")
                vc_err = voxel_cache_for(state)
                cave_fields = {}
                if isinstance(err, _OreApproachFailed) and _session_excluded_for(ex.client, state) is excluded:
                    descent = err.start_y - pos[1]
                    if descent > _SURFACE_ORE_DY or (pos[1] < _SURFACE_Y and descent > 6):
                        band = _cave_band(pos)
                        excluded.caves.add(band)
                        cave_fields["cave_band"] = band
                stance_cell = block_cell(err_cur)
                stationary_route_miss = (
                    code in ("path_not_found", "arrival_unconfirmed")
                    and stance_cell == origin
                    and math.dist(stance_cell, pos) >= 5.0
                )
                if stationary_route_miss or code in ("timeout", "move_timeout", "stalled"):
                    if stationary_route_miss:
                        _check_ore_context(ex, state, epoch, scope)
                    # 同一矿簇可跨区块或高度带；原地快速失败只冷却当前进路。
                    vein_cluster = [pos] + [
                        c for c in candidates
                        if tuple(c) != tuple(pos) and math.dist(c, pos) <= ORE_VEIN_RADIUS
                    ]
                    for vp in vein_cluster:
                        cell = tuple(vp)
                        if cell not in excluded.points:
                            excluded.points.add(cell)
                            excluded.walk_failed.add(cell)
                            if stationary_route_miss:
                                card_hit("C-1267", "原地远距寻铁失败，跳过同簇相邻矿点")
                        vc_err.mark_unreachable(
                            "smelt_iron",
                            vp,
                            dimension=err_dim,
                            stance_cell=stance_cell if stationary_route_miss else None,
                            ttl_s=180.0,
                        )
                else:
                    vc_err.mark_unreachable(
                        "smelt_iron",
                        pos,
                        dimension=err_dim,
                        stance_cell=stance_cell,
                    )
                route_failures += 1
                yield rec("ore_route_skip", pos=pos, error_code=code, **cave_fields)
                state.refresh_inventory(ex.client)
                continue
            _IRON_EARLY_STALLS.pop(state, None)
            previous_loss = None
            if state.count("raw_iron") >= target:
                break
        else:
            if searched_shafts and not self.has_iron_input(state):
                _check_ore_context(ex, state, epoch, scope)
                return searched_shafts
        if pick_target is None and state.count("raw_iron") >= target:
            if first_batch:
                card_hit("C-345", "首批铁镐用铁已齐，不扫余矿，立即转入熔炼")
            else:
                yield from self._sweep_adjacent_vein(ex, state, excluded)

    def _prepare_fuel(self, ex: "Executor", state: "State", count: int) -> Iterator[dict]:
        fuels = _fuels_for(state)
        # 1 原木合成 4 木板可将可熔炼件数由 1 件提升至 6 件；非原木燃料不足时优先拆板，避免直烧原木。
        for _ in range(count):
            log_wood = _log_for_fuel(state.count, fuels, count)
            if log_wood is None:
                break
            plank = f"{log_wood}_planks"
            try:
                for step in craft_recipe(ex, state, plank, goal_qty=state.count(plank) + 1):
                    yield step
                    _check_ore_receipt(step.get("result") or {})
            except Replan as exc:
                if failure(exc)[0] == "inventory_full":
                    break
                raise

    def _prefer_iron_coal(self, ex, state, count, *, allow_approach, just_mined=False):
        if (_dense_iron_fuel(state) >= count or best_pickaxe(state) not in STONE_OR_BETTER_PICKS
                or not _batch_footing(state.st) or _smelt_close_hostile(state.st)):
            return
        known = query_harvestable_memo_ores(
            state, ("coal_ore",), max_dist=16 if allow_approach else _ORE_BATCH_REACH,
        )
        if known or just_mined:
            yield from self._mine_local_fuel_coal(ex, state, count, known=known, allow_approach=allow_approach,
                                                just_mined=just_mined)

    def _mine_local_fuel_coal(self, ex: "Executor", state: "State", count: int, *,
                             known=(), allow_approach=False, just_mined=False) -> Iterator[dict]:
        """Try at most two fuel cuts; only extend the final successful cut's local vein."""
        epoch, scope = ex._preempt_epoch, state.world_scope()

        def observe() -> dict:
            st = state.refresh_status(ex.client, max_age_s=0)
            _check_ore_context(ex, state, epoch, scope)
            if not st.get("pos") or st.get("ready") is False or st.get("alive") is False:
                raise _UnsafeOreBatch("补煤时角色未就绪或死亡")
            return st

        st = observe()
        if not _batch_footing(st) or _smelt_close_hostile(st):
            return
        # The scan is foot-centered; allow headroom, then apply the tighter eye reach.
        memo = memo_for(state)
        remembered = {pos for _, pos in known}
        nearby = set(remembered)
        if not known or just_mined:
            coal = ex.client.find_blocks(types=list(_COAL_ORES), radius=7, limit=12).get("blocks") or []
            record_ore_observations(state, coal, dimension=scope[0], origin=st)
            nearby.update(block_cell(pos) for b in coal if isinstance(pos := b.get("pos"), list) and len(pos) == 3)
        cells = sorted(nearby, key=lambda p: (eye_to_block_dist(st, p), p))
        attempts = 0
        previous = None
        approached = False
        for cell in cells:
            if under_feet(st["pos"], cell) or memo.is_blocked(cell, dimension=scope[0], category="coal_ore"):
                continue
            if not _ore_batch_reach(ex, st, cell):
                if (not allow_approach or approached or cell not in remembered
                        or abs(cell[1] - st["pos"][1]) > 2):
                    continue
                approached = True
                card_hit("C-1343", "原 C-1316：短走已核验干路，接近雷达台账中的裸露煤")
                if not (yield from walk_dry_ore_route(
                    ex, state, cell, reach=_ORE_BATCH_REACH, max_radius=16, require_pickup=True,
                )):
                    continue
                st = observe()
                state.refresh_inventory(ex.client)
                if not _batch_footing(st) or _smelt_close_hostile(st) or not _ore_batch_reach(ex, st, cell):
                    return
            if full_without_pickup_stack(state, ("coal",)):
                return
            pos = list(cell)
            try:
                block = mining_block(ex, cell, dimension=scope[0], strict=True, max_age_s=MINING_PROBE_MAX_AGE_S)
            except ApiError as err:
                if err.code == "not_loaded":
                    continue
                raise
            ore = bare(block.get("name"))
            if ore not in _COAL_ORES or block.get("diggable") is False:
                if cell in remembered and ore and ore not in _COAL_ORES:
                    memo.mark_depleted(cell, dimension=scope[0], category="coal_ore")
                continue
            x, y, z = cell
            faces = mining_blocks(ex, [(x + dx, y + dy, z + dz) for dx, dy, dz in _ORE_FACES],
                                  state=state, dimension=scope[0], max_age_s=MINING_PROBE_MAX_AGE_S)
            if (any(not b.get("name") or matches_fluid(b) for b in faces.values())
                    or _is_falling_block(bare(faces[(x, y + 1, z)].get("name")))):
                continue
            _check_ore_context(ex, state, epoch, scope)
            attempts += 1
            card_hit("C-196", "燃料短缺时只挖已在触及范围内的煤")
            if cell in remembered:
                card_hit("C-1343", "原 C-1316：复核雷达台账的裸露煤矿，优先采煤而非烧木板")
            elif just_mined:
                card_hit("C-1343", "原 C-1316：采铁后顺手收走同一干燥作业面的暴露煤")
            dug = False
            origin = st["pos"]
            try:
                with track_local_mutation(ex, state, cell, dimension=scope[0]):
                    result = ex.dig(pos, collect=True, retries=0)
            except Replan as err:
                code, extra = failure(err)
                if (_is_ore_preemption(err, code) or extra.get("cause") in ("hurt", "death", "stop")
                        or extra.get("dimension_changed") or code not in _OPTIONAL_ORE_MISSES):
                    raise
                yield rec("fuel_coal_skip", pos=pos, error_code=code)
            else:
                yield rec("dig", result, pos=pos, collect=True, reason="fuel_coal")
                _check_ore_receipt(result)
                dug = bare(result.get("dug")) == ore
                if dug:
                    memo.mark_depleted(cell, dimension=scope[0], category="coal_ore")
            st = observe()
            state.refresh_inventory(ex.client)
            stayed = block_cell(origin) == block_cell(st["pos"]) and math.dist(origin, st["pos"]) <= 0.5
            if (attempts >= 2 or not _batch_footing(st) or _smelt_close_hostile(st)
                    or best_pickaxe(state) not in STONE_OR_BETTER_PICKS
                    or not _fuel_batches(state.count, _fuels_for(state), count)[1]):
                if dug and stayed and _batch_footing(st) and not _smelt_close_hostile(st):
                    prefix = [cell]
                    if previous is not None:
                        old_cell, old_ore, old_origin = previous
                        if (old_ore == ore and _ore_neighbors(cell, old_cell)
                                and block_cell(origin) == block_cell(old_origin)
                                and math.dist(origin, old_origin) <= 0.5):
                            prefix.append(old_cell)
                    vein = self._reachable_vein(
                        ex, state, cell, ore, st, cells, len(prefix), dug_prefix=prefix,
                        batch_cap=_VEIN_BATCH_CAP + len(prefix) - attempts,
                    )
                    if len(vein) > len(prefix):
                        try:
                            yield from self._dig_ore_batch(ex, state, vein[len(prefix):], ore, "coal", st,
                                                           epoch=epoch, scope=scope, max_blocks=0)
                        except _OreDropUncollected:
                            pass  # The requested fuel attempt has already completed.
                return
            if dug and stayed:
                previous = cell, ore, origin

    def _gather_fuel_wood(self, ex: "Executor", state: "State") -> Iterator[dict]:
        # 地表最多补砍 1 块原木；调用方决定是缺燃料兜底还是补底仓。
        log_types = [f"{w}_log" for w in WOODS]
        logs = ex.client.find_blocks(types=log_types, radius=24, limit=8).get("blocks") or []
        status = state.refresh_status(ex.client, max_age_s=0)
        for b in logs:
            cur = status.get("pos") or state.pos
            lpos = b.get("pos")
            if (not isinstance(lpos, list) or len(lpos) != 3
                    or under_feet(cur, lpos) or abs(lpos[1] - cur[1]) > 6.0):
                continue
            try:
                if not can_reach_block(ex, status, lpos, reach=MINING_REACH):
                    result = _bounded_move_to(ex, lpos, rng=3, timeout=30.0)
                    yield rec("move_to", result, pos=lpos)
                    _check_ore_receipt(result)
                    status = state.refresh_status(ex.client, max_age_s=0)
                if (under_feet(status.get("pos") or state.pos, lpos)
                        or not can_reach_block(ex, status, lpos, reach=API_DIG_EYE_REACH)
                        or mining_name(ex, lpos, strict=True) not in log_types):
                    continue
                before_logs = sum(state.count(x) for x in log_types)
                result = ex.dig(lpos, collect=True)
                yield rec("dig", result, pos=lpos)
                _check_ore_receipt(result)
                state.refresh_inventory(ex.client)
                if sum(state.count(x) for x in log_types) > before_logs:
                    return
            except Replan as err:
                code, extra = failure(err)
                if (_is_ore_preemption(err, code) or extra.get("cause") in ("hurt", "death", "stop")
                        or extra.get("dimension_changed") or code not in (
                            *NAV_FAIL_CODES, "timeout", "out_of_reach", "dig_unconfirmed",
                            "protected_region", "nothing_to_dig", "undiggable",
                        )):
                    raise
                yield rec("fuel_wood_skip", pos=lpos, error_code=code)
            status = state.refresh_status(ex.client, max_age_s=0)

    def _fuel_plan(self, state: "State", count: int) -> list[tuple[str, int, int]]:
        plan, remaining = _fuel_batches(state.count, _fuels_for(state), count)
        if not remaining:
            return plan
        raise _fuel_shortfall(count, remaining)

    @staticmethod
    def _night_furnace_stance(ex, state, cover: CoveredMining | None, st: dict | None = None) -> dict:
        if cover is not None:
            return cover.check_stance()
        if st is None:
            st = state.refresh_status(ex.client, max_age_s=0)
        if (not st.get("pos") or not _dry_furnace_stance(st) or not is_night_pickaxe_window(st)
                or not safe_for_night_work(state, st, clear_dist=12.0)):
            raise Replan("夜间炉位未确认安全站位")
        return st

    @staticmethod
    def _furnace_worksite(ex, state, cell, check_stance, *, temporary=False):
        def check(status=None):
            current = check_stance(status)
            if temporary:
                require_temp_station_clear(current)
            if not _verified_iron_window_stance(ex, state, current, cell, temporary=temporary):
                raise Replan(f"熔炉 {cell} 已不能原地安全使用")
            return current

        return check

    def _temporary_furnace(self, ex, state, st, kind, *, work, check_stance, available=None, reclaim_check=None):
        dim = state.world_scope()[0]
        book = lease_book_for(state)
        reclaiming = False

        def check():
            check_stance()
            if reclaiming and reclaim_check is not None:
                reclaim_check()

        def placement_allowed(cell):
            return (book.get_lease(cell, dimension=dim) is None
                    and not _furnace_cell_blocked(state, "place", cell)
                    and not _furnace_cell_blocked(state, "window_view", cell)
                    and (available is None or available(cell)))

        def work_at(cell):
            nonlocal reclaiming
            check_worksite = self._furnace_worksite(ex, state, cell, check_stance, temporary=True)
            try:
                return (yield from work(list(cell), kind, temporary=True, worksite_check=check_worksite))
            finally:
                reclaiming = True

        return (yield from temp_station(
            ex, state, st, kind, work=work_at, reuse=False, available=placement_allowed, check=check, use_home=False,
        ))

    def _night_station(self, ex: "Executor", state: "State", cover: CoveredMining | None, *, work):
        """Use a local furnace without approaching or retreating."""
        from .home_room import HomeWorkUnavailable, active_home, allow_home_work_fallback, ensure_home_fixture

        st = self._night_furnace_stance(ex, state, cover)
        dim = _station_dimension(st)
        origin = block_cell(st["pos"])
        scope, epoch = state.world_scope(), ex._preempt_epoch
        kinds = stations_for_item("raw_iron")

        def check_stance(status=None):
            current = self._night_furnace_stance(ex, state, cover, status)
            _check_ore_context(ex, state, epoch, scope)
            if block_cell(current["pos"]) != origin:
                raise Replan("夜间熔炼站位已变化，停止开炉")
            return current

        room = active_home(state, st)
        inside_home = room is not None and room.contains(st["pos"])
        if inside_home:
            book = lease_book_for(state)
            cell = room.furnace
            if (not _furnace_cell_blocked(state, "window_view", cell)
                    and book.get_lease(cell, dimension=dim) is None
                    and book.unleased_iron_window_retry_mode(cell, origin, scope=scope) != "deferred"):
                if origin == room.stand and shelter_at_stance(state, st) is None:
                    try:
                        pos = yield from ensure_home_fixture(ex, state, room, "furnace", existing_only=cover is not None)
                    except HomeWorkUnavailable as exc:
                        allow_home_work_fallback(ex, state, room, exc)
                        pos = None
                        inside_home = False
                    st = check_stance()
                else:
                    pos = (cell if _verified_iron_window_stance(ex, state, st, cell)
                           and mining_name(ex, cell, dimension=dim, force=True, strict=True) == "furnace" else None)
                if pos is not None and _verified_iron_window_stance(ex, state, st, pos):
                    card_hit("C-1241", "夜间原地复用固定居所熔炉")
                    if (yield from work(
                        list(pos), "furnace", worksite_check=self._furnace_worksite(ex, state, pos, check_stance),
                    )):
                        return True

        for cell in sorted(local_iron_furnaces(state, st), key=lambda p: (eye_to_block_dist(st, p), p)):
            if room is not None and cell == room.furnace:
                continue
            if _furnace_cell_blocked(state, "window_view", cell):
                continue
            try:
                kind = mining_name(ex, cell, dimension=dim, force=True, strict=True)
            except ApiError as err:
                if err.code == "not_loaded":
                    continue
                raise
            if kind and kind not in SMELTING_STATIONS:
                memo_for(state).remove_station("furnace", cell, dimension=dim)
            if kind in kinds and _verified_iron_window_stance(ex, state, st, cell):
                _check_ore_context(ex, state, epoch, scope)
                card_hit("C-285", "夜间复核并原地使用近场熔炉")
                if (yield from work(
                    list(cell), kind, worksite_check=self._furnace_worksite(ex, state, cell, check_stance),
                )):
                    return True
        item = next((kind for kind in kinds if state.count(kind)), None) if not inside_home else None
        if item is not None:
            def available(cell):
                if cover is None:
                    return True
                if not cover.enclosed((cell,), origin):
                    return False
                if mining_name(ex, cell, force=True) not in _FURNACE_AIR:
                    if _furnace_cell_blocked(state, "dig", cell):
                        return False
                    try:
                        cover.preserve_pick()
                    except EnvBlocked:
                        return False
                return True

            return (yield from self._temporary_furnace(
                ex, state, st, item, work=work, check_stance=check_stance, available=available,
                reclaim_check=cover.preserve_pick if cover is not None else None,
            ))
        if inside_home:
            raise EnvBlocked(
                "固定居所熔炉当前不可原地使用", missing_predicate="station_ready:furnace",
                searched_volume=f"固定居所炉位 {room.furnace}", wake_on="cell_or_inventory_changed",
            )
        card_hit("C-285", "夜间原地核验无可用炉位，不移动找炉")
        raise EnvBlocked("背包缺可放置的熔炉，当前站位没有可直接使用的熔炉",
                         missing_predicate="station_ready:furnace", searched_volume="当前站位的触及范围及相邻落点",
                         wake_on="cell_or_inventory_changed")

    def _craft_mine_furnace(
        self, ex: "Executor", state: "State", st: dict, epoch: int, scope: tuple[str, int, int],
    ) -> Generator[dict, None, dict]:
        origin = block_cell(st["pos"])

        def check_context() -> None:
            _check_ore_context(ex, state, epoch, scope)
            if state.in_safe_mode or state.get_recent_hurt():
                raise SmeltSafetyInterrupted("井下补炉被安全层中断")

        def check_stance(status: dict) -> None:
            check_context()
            if (block_cell(status["pos"]) != origin or not _dry_furnace_stance(status)
                    or not dry_trip_status(status, state=state, client=ex.client)):
                raise SmeltSafetyInterrupted("井下补炉未确认安全干地站位")

        check_stance(st)
        reserve = MIN_EXIT_USES
        if not is_in_known_mine(state, st["pos"], require_record=True):
            if (surface_y := _reference_surface_y(state, scope[0])) is not None:
                reserve = max(reserve, 3 * math.ceil(surface_y - st["pos"][1]))
        with closing(craft_trip_gear(ex, state, "furnace", reserve=reserve)) as craft:
            for step in craft:
                yield step
                check_context()
        st = _furnace_stance(ex, state, scope[0])
        check_stance(st)
        return st

    def _furnace(
        self, ex: "Executor", state: "State", *, work, item: str = "raw_iron", excluded: Collection[Cell] = (),
    ) -> Iterator[dict]:
        from .home_room import (
            HomeWorkUnavailable, active_home, allow_home_work_fallback, ensure_home_fixture, sealed_home_at_stance,
        )

        valid_stations = stations_for_item(item)
        st = state.refresh_status(ex.client, max_age_s=0)
        dim = _station_dimension(st)
        scope = state.world_scope()
        epoch = ex._preempt_epoch
        connection_epoch = state.connection_epoch
        book = lease_book_for(state)
        vc = voxel_cache_for(state)

        def available(pos: Sequence[float], origin: Cell) -> bool:
            if tuple(pos) in excluded or _furnace_cell_blocked(state, "window_view", pos):
                return False
            if book.unleased_iron_window_retry_mode(pos, origin, scope=scope) == "deferred":
                card_hit("C-648", "选炉时跳过本站位已退避的炉")
                return False
            lease = book.get_lease(pos, dimension=dim)
            return lease is None or lease.expected_output != "iron_ingot"

        feet = st.get("pos") or state.pos
        stance = st if st.get("pos") is not None else feet
        origin = block_cell(feet)
        room = active_home(state, st)
        # active_home only checks horizontal proximity. Keep deep mine work out of the home approach.
        inside_home = room is not None and room.contains(feet)
        use_home = room is not None and (inside_home or (origin == room.anchor and _dry_furnace_stance(st)))
        if room is not None and not use_home:
            card_hit("C-1337", "不在室内或紧邻的矿梯站位，继续现场选铁炉")
        if use_home:
            cell = room.furnace
            sheltered = shelter_at_stance(state, st) is not None
            if "furnace" in valid_stations and available(cell, origin):
                in_reach = inside_home and _verified_iron_window_stance(ex, state, st, cell)
                mode = book.unleased_iron_window_retry_mode(cell, origin, scope=scope)
                if sheltered or mode == "in_place":
                    pos = (cell if in_reach and mining_name(ex, cell, dimension=dim, force=True, strict=True) == "furnace"
                           else None)
                elif not in_reach and book.iron_approach_deferred(cell, dimension=dim, origin=origin):
                    pos = None
                    use_home = False
                    card_hit("C-1308", "固定炉路线仍在退避，改走现场选炉")
                elif in_reach or not _furnace_cell_blocked(state, "move_to", cell):
                    try:
                        pos = yield from ensure_home_fixture(
                            ex, state, room, "furnace", existing_only=book.get_lease(cell, dimension=dim) is not None,
                        )
                    except (HomeWorkUnavailable, NavRouteBlocked) as exc:
                        _check_ore_context(ex, state, epoch, scope)
                        if state.connection_epoch != connection_epoch:
                            raise
                        allow_home_work_fallback(ex, state, room, exc)
                        if isinstance(exc, NavRouteBlocked):
                            book.record_iron_approach_failure(cell, dimension=dim, origin=origin)
                            card_hit("C-1308", "固定炉路线受阻，记录退避并改走现场选炉")
                        pos = None
                        use_home = False
                else:
                    pos = None
                if pos is not None:
                    def check_stance(status=None):
                        current = _furnace_stance(ex, state, dim) if status is None else status
                        _check_ore_context(ex, state, epoch, scope)
                        if not current.get("pos") or not room.contains(current["pos"]):
                            raise SmeltSafetyInterrupted("固定居所熔炼已离开室内站位")
                        return current

                    check = self._furnace_worksite(ex, state, pos, check_stance)
                    check()
                    card_hit("C-1241", "复用固定居所熔炉冶炼铁")
                    if (yield from work(list(pos), "furnace", worksite_check=check)):
                        return True
            if sheltered or sealed_home_at_stance(ex, state, room, state.snapshot()):
                card_hit("C-1337", "封口内固定炉不可用时不改走野外选炉")
                raise EnvBlocked(
                    "封口站位不能外出找炉，固定居所熔炉不可原地使用", missing_predicate="station_ready:furnace",
                    searched_volume=f"固定居所炉位 {cell}", wake_on="cell_or_inventory_changed",
                )
            feet = state.pos
            stance = state.st
            origin = block_cell(feet)
        carried = any(state.count(kind) for kind in valid_stations)
        has_cobble = "furnace" in valid_stations and state.count("cobblestone") >= 8
        search_for_craft = not carried and has_cobble and is_underground_in_mine(ex, state)
        mine_local: bool | None = None if carried else False
        if carried and is_in_known_mine(state, feet, recorded_only=True):
            mine_local = is_underground_in_mine(ex, state)
        if search_for_craft:
            has_table = state.count("crafting_table") > 0
            mine_local = _gear_bill(state, "furnace", make_table=not has_table) is not None
            if not mine_local and not has_table and _gear_bill(state, "furnace", make_table=False) is not None:
                mine_local = _local_station(
                    ex, state, stance, ("crafting_table",), lambda cell: not craft_table_cooling(state, cell),
                ) is not None

        def in_mine_search_band(pos: Sequence[float], y: float, dist: float) -> bool:
            nonlocal mine_local
            if mine_local is False or (
                dist <= _MINE_FURNACE_SEARCH_RADIUS and abs(pos[1] - y) <= _MINE_FURNACE_SEARCH_DY
            ):
                return True
            # With a carried furnace and no recorded mine, only probe the roof if it can change the choice.
            if mine_local is None:
                mine_local = is_underground_in_mine(ex, state)
            if not mine_local:
                return True
            card_hit("C-1001", "井下可就地补炉，跳过远距或跨层旧炉")
            return False

        nearby_radius = 32 if search_for_craft else 16
        if mine_local:
            nearby_radius = _MINE_FURNACE_SEARCH_RADIUS
            card_hit("C-1001", "井下自备熔炉或合炉条件，缩小暴露炉搜索")
        found = _nearby_smelting_stations(ex, valid_stations, radius=nearby_radius)
        valid_pos_list = [
            pos for b in found
            if isinstance(pos := b.get("pos"), list) and len(pos) == 3 and available(pos, origin)
            and (room is None or block_cell(pos) != room.furnace)
            and (mine_local is False or in_mine_search_band(pos, feet[1], math.dist(feet, block_center(pos))))
        ]
        names = (mining_names(ex, map(block_cell, valid_pos_list), state=state, dimension=dim)
                 if len(valid_pos_list) > 1 and has_batch_get_blocks(ex.client) else {})
        observed: list[tuple[str, list]] = []
        for pos in valid_pos_list:
            if names:
                block_name = names[block_cell(pos)]
            elif has_mining_view(ex):
                block_name = mining_name(ex, pos, dimension=dim, strict=True)
            else:
                block_name = bare(vc.get_block(ex.client, pos, dimension=dim, require_snapshot=True).get("name"))
            if block_name in valid_stations:
                observed.append((block_name, pos))
        observed.sort(key=lambda entry: (valid_stations.index(entry[0]), eye_to_block_dist(stance, entry[1])))
        tried = set()
        for kind, pos in observed:
            cell = tuple(pos)
            if cell in tried:
                continue
            tried.add(cell)
            if (yield from _approach_furnace(ex, state, pos, dim)):
                _record_station(state, kind, pos, dimension=dim)
                return (yield from work(pos, kind))

        # 台账中其余炉按距离逐个复核；矿道可补炉时使用相同的近场范围。接近失败不是销账证据。
        origin = state.pos
        origin_cell = block_cell(origin)
        memo = memo_for(state)
        known = sorted(
            (math.dist(origin, block_center(cell)), cell)
            for cell in memo.stations("furnace", dimension=dim)
            if cell not in tried and available(cell, origin_cell)
            and (room is None or cell != room.furnace)
            and not memo.is_blocked(cell, dimension=dim, category="station")
        )
        for dist, cell in known:
            if dist > 32.0:
                break
            if not in_mine_search_band(cell, origin[1], dist):
                continue
            pos = list(cell)
            kind = mining_name(ex, pos, dimension=dim, max_age_s=MINING_PROBE_MAX_AGE_S)
            if kind not in valid_stations:
                if kind and kind not in SMELTING_STATIONS:
                    memo.remove_station("furnace", pos, dimension=dim)
                    vc.invalidate(pos, dimension=dim)
                continue
            if (yield from _approach_furnace(ex, state, pos, dim)):
                _record_station(state, kind, pos, dimension=dim)
                return (yield from work(pos, kind))
        if use_home:
            raise EnvBlocked(
                "固定居所熔炉不可用，附近也没有可复用的铁炉", missing_predicate="station_ready:furnace",
                searched_volume=f"固定居所炉位 {room.furnace} 和附近已知炉位",
                wake_on="cooldown", retry_after_s=self.cooldown_s,
            )
        station_item = next((kind for kind in valid_stations if state.count(kind) >= 1), None)
        craft_local = (station_item is None and search_for_craft and state.count("cobblestone") >= 8
                       and is_underground_in_mine(ex, state))
        if station_item is None:
            if "furnace" not in valid_stations or state.count("cobblestone") < 8:
                raise _missing_iron_furnace(nearby_radius=nearby_radius, mine_local=mine_local is True)
            station_item = "furnace"
        st = _furnace_stance(ex, state, dim)
        if st.get("in_water") or st.get("submerged"):
            # check_stance 只接受干燥站位：水坑里放炉会在第一个动作前就抛中断，整轮原地空转。
            card_hit("C-1496", "临时炉站位在水中，先登上近处干岸再选炉位")
            try:
                st = yield from _land_for_prospect(ex, state, st)
            except EnvBlocked as exc:
                if exc.missing_predicate != "dry_ground":
                    raise
                raise EnvBlocked(
                    "临时熔炉站位在浅水中，附近没有可站立的干燥岸边", missing_predicate="dry_ground",
                    searched_volume=f"{_SHORE_RADIUS} 格内已观察的干燥落脚",
                    wake_on="chunk_moved",
                ) from exc
        hp, hurt_at = state.hp, state.last_hurt_at
        if st.get("on_ground") is not True:
            _check_ore_context(ex, state, epoch, scope)
            require_temp_station_clear(st)
            x, y, z = block_cell(st["pos"])
            if (state.in_safe_mode or any(st.get(flag) for flag in
                    ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
                    or not any(dry_footing(ex, (x, level, z), SOLID_SUPPORT, allow_cover=True, surface=True)
                               for level in (y, y - 1))):
                raise SmeltSafetyInterrupted("临时熔炉未确认可干燥落地")
            from .reach import settle_dry_landing

            st = settle_dry_landing(ex, state)
            _check_ore_context(ex, state, epoch, scope)
            if (state.connection_epoch != connection_epoch or _station_dimension(st) != dim
                    or not st.get("pos") or st.get("ready") is False or st.get("alive") is False
                    or not _dry_furnace_stance(st) or not _grounded(ex, st)
                    or state.in_safe_mode or state.hp < hp or state.last_hurt_at > hurt_at):
                raise SmeltSafetyInterrupted("临时熔炉未确认安全干地落地")
            card_hit("C-1308", "就地冶炼先确认干燥落地，再确定临时炉站位")
        if craft_local:
            st = yield from self._craft_mine_furnace(ex, state, st, epoch, scope)
            if state.count("furnace"):
                card_hit("C-930", "无可用熔炉时在矿道就地合成一座熔炉")
        origin = block_cell(st["pos"])

        def check_stance(status=None):
            current = _furnace_stance(ex, state, dim) if status is None else status
            _check_ore_context(ex, state, epoch, scope)
            if (not _dry_furnace_stance(current) or not current.get("pos")
                    or block_cell(current["pos"]) != origin or state.in_safe_mode
                    or state.hp < hp or state.last_hurt_at > hurt_at):
                raise SmeltSafetyInterrupted("临时熔炉已失去安全干地站位")
            return current

        def placement_available(cell):
            return (cell not in excluded and not _furnace_cell_blocked(state, "dig", cell)
                    and book.unleased_iron_window_retry_mode(cell, origin, scope=scope) != "deferred")

        try:
            return (yield from self._temporary_furnace(
                ex, state, st, station_item, work=work, check_stance=check_stance, available=placement_available,
            ))
        except TempStationUnavailable as exc:
            if exc.missing_supplies:
                raise _missing_iron_furnace(nearby_radius=nearby_radius, mine_local=mine_local is True) from exc
            raise

    def _poll_and_take(
        self,
        ex: "Executor",
        state: "State",
        pos,
        target: dict,
        batch: int,
        *,
        since: int,
        station_kind: str = "furnace",
        first_lease: FurnaceLease | None = None,
        worksite_check: Callable[[dict], dict] | None = None,
    ) -> Iterator[dict]:
        kind = station_kind
        output_item = first_lease.expected_output if first_lease is not None else "iron_ingot"
        sec = smelt_seconds_per_item(kind)
        wait_limit = int(sec * batch + 20)
        deadline = time.monotonic() + sec * batch + 20
        max_polls = math.ceil((sec * batch + 20) / POLL_SECONDS) + 1
        view = {}
        epoch = ex._preempt_epoch

        def check_preempt() -> None:
            intent = state.safety_intent or {}
            urgent = intent.get("severity") == "urgent" and time.monotonic() < intent.get("expires_at", math.inf)
            if urgent or ex._preempt_epoch != epoch:
                reason = intent.get("why") if urgent else ex._preempt_reason
                card_hit("C-247", "熔炼等待响应安全抢占，停止开炉")
                raise SmeltSafetyInterrupted(f"熔炼等待被安全层中断：{reason}")

        def check_combat() -> None:
            # §3.6 is pull-only; the monitor may have skipped this events frame.
            state.drain(ex.client)
            with state._lock:
                check_preempt()
                hostile = _smelt_close_hostile(state.st)
                if not hostile:
                    return
                for ev in reversed(state.events):
                    seq = ev.get("seq")
                    if seq is None:
                        continue
                    if seq <= since:
                        return
                    if ev.get("type") != "hurt" or ev.get("source") != "mob_attack":
                        continue
                    why = f"近战受击 seq={seq}，{hostile.get('name', 'hostile')} 距离 {hostile['dist']:g}"
                    now = time.monotonic()
                    state.set_safety_intent({
                        "kind": "flee", "severity": "soft", "why": why,
                        "source": "hurt_interrupt", "at": now, "expires_at": now + 10.0,
                        "hostile": hostile.get("name"), "dist": hostile["dist"],
                    })
                    break
                else:
                    return
            card_hit("C-247", "熔炼等待发现本段近战受击且仍有近敌，移交撤离")
            raise SmeltSafetyInterrupted(f"熔炼等待中断：{why}")

        def check_safety() -> None:
            check_preempt()
            status = state.refresh_status(ex.client, max_age_s=0)
            if _smelt_close_hostile(status):
                check_combat()
                status = state.st
            if worksite_check is not None:
                worksite_check(status)
            check_preempt()
            if first_lease is not None and lease_book_for(state).get_lease(
                first_lease.pos, dimension=first_lease.dimension,
            ) is not first_lease:
                raise Replan(f"熔炉 {pos} 的铁批租约已失效或被替换")

        def ready():
            return ((first_lease is not None or not window_section(view, "input"))
                    and window_amount(view, "output", output_item) >= batch)

        check_safety()
        for poll in range(max_polls):
            if poll:
                next_poll = time.monotonic() + POLL_SECONDS
                while (remaining := next_poll - time.monotonic()) > 0 and state._safety_wake.wait(remaining):
                    check_safety()
                    if state._safety_wake.is_set():
                        # The monitor owns this flag. Do not clear it or spin on a pending wake.
                        time.sleep(max(0.0, next_poll - time.monotonic()))
                        break
                check_safety()
            if first_lease is None:
                view = yield from _inspect_station(ex, state, target, station_kind=kind)
            else:
                with checked_smelting_station(ex, state, pos, dimension=first_lease.dimension):
                    view = yield from view_iron_lease(ex, target, lease_book_for(state), first_lease, state=state)
                    if kind == "furnace" and bare(view.get("window")) != kind:
                        raise Replan("目标窗口未确认是普通熔炉")
            check_safety()
            if ready():
                break
            if time.monotonic() >= deadline:
                break
            yield rec("furnace_wait", {"pos": list(pos), "batch": batch})
        else:
            raise Replan(f"观察熔炉 {pos} 超过轮询上限，冶炼 {batch} 个 {output_item} 超时：{view}")
        if not ready():
            raise Replan(f"观察熔炉 {pos} 等待 {wait_limit}s 后 {output_item} 未烧完，检查燃料/原料：{view}")
        if first_lease is not None:
            return (yield from collect_leased(ex, state, first_lease, view=view,
                                             check_safety=check_safety if worksite_check is not None else None))
        result = yield from _collect_station(
            ex,
            state,
            target,
            item="iron_ingot",
            view=view,
            station_kind=kind,
            require_empty=True,
            check_safety=check_safety if worksite_check is not None else None,
        )
        return result["view"]

    def _recover_placed_furnace(self, ex: "Executor", state: "State", found: list[dict]) -> Iterator[dict]:
        """抢占或重连后若粗铁与熔炉均已离手，先检查附近已放熔炉回收在途铁锭，避免重复下矿。"""
        dim = state.world_scope()[0]
        valid_stations = stations_for_item("raw_iron")
        book = lease_book_for(state)
        for b in found:
            pos = b.get("pos")
            if (not isinstance(pos, list) or len(pos) != 3
                    or _furnace_cell_blocked(state, "window_view", pos)
                    or book.get_lease(pos, dimension=dim) is not None):
                continue
            block_name = mining_name(ex, pos, dimension=dim, strict=True)
            if block_name not in valid_stations:
                continue
            stance = yield from _approach_furnace(ex, state, pos, dim)
            if stance is None:
                continue
            _record_station(state, block_name, pos, dimension=dim)
            target = {"pos": pos}
            since = _smelt_event_cursor(ex, state)
            view = yield from _inspect_iron_window(
                ex, state, target, station_kind=block_name, origin=block_cell(stance["pos"]),
            )
            if view is None:
                continue
            in_raw = sum(window_amount(view, "input", item) for item in IRON_SMELTING_INPUTS)
            out_ingot = window_amount(view, "output", "iron_ingot")
            if in_raw > 0:
                if not window_amount(view, "input", "raw_iron"):
                    card_hit("C-1343", "原 C-1298：复核普通铁矿炉料，接续已投放铁批")
                self._furnace_phase = True
                burn_fuel = None
                if not (view.get("info") or {}).get("burning") and not window_section(view, "fuel"):
                    yield from self._prepare_fuel(ex, state, in_raw)
                    if _fuel_batches(state.count, _fuels_for(state), in_raw)[1]:
                        yield from self._gather_fuel_wood(ex, state)
                        yield from self._prepare_fuel(ex, state, in_raw)
                    burn_fuel, fuel_count, _ = self._fuel_plan(state, in_raw)[0]
                    yield from load_furnace(
                        ex, state, target, fuel_item=burn_fuel, fuel_count=fuel_count, view=view,
                        output_item="iron_ingot",
                    )
                    if burn_fuel in _FALLBACK_FUEL_NAMES:
                        card_hit("C-1250", f"用兜底燃料 {burn_fuel} 恢复中断的铁炉")
                view = yield from self._poll_and_take(
                    ex, state, pos, target, in_raw + out_ingot, since=since, station_kind=block_name,
                )
                if view and window_amount(view, "fuel", "bucket") > 0:
                    yield from _collect_station(
                        ex, state, target, item="bucket", section="fuel", view=view,
                        station_kind=block_name, inspect_after=False, require_empty=False,
                    )
                    view = None  # Fuel slot changed; reobserve before reusing.
                return pos, block_name, dim, view, burn_fuel
            if out_ingot > 0 and not window_section(view, "input"):
                self._furnace_phase = True
                yield from _collect_station(
                    ex, state, target, item="iron_ingot", view=view,
                    station_kind=block_name, inspect_after=False,
                )
                if window_amount(view, "fuel", "bucket") > 0:
                    yield from _collect_station(
                        ex, state, target, item="bucket", section="fuel", view=view,
                        station_kind=block_name, inspect_after=False, require_empty=False,
                    )
                return pos, block_name, dim, None, None

    def _recover_copper_fuel(self, ex: "Executor", state: "State") -> Iterator[dict]:
        """Reclaim copper fuel or use its verified residual heat for iron without travel."""
        st = state.refresh_status(ex.client, max_age_s=0)
        if not st.get("pos"):
            return False
        dim = _station_dimension(st)
        for lease in lease_book_for(state).active_leases(dimension=dim):
            if (lease.consumer != COPPER_BATCH or _furnace_cell_blocked(state, "window_view", lease.pos)
                    or not can_reach_block(ex, st, lease.pos, reach=STATION_EYE_REACH, reject_waterlogged=True)):
                continue
            pos, kind = list(lease.pos), lease.station_kind
            target = {"pos": pos}
            view = yield from _inspect_station(ex, state, target, station_kind=kind)
            queued = window_section(view, "fuel")
            if queued:
                if bare(queued[0].get("name")) not in EXTENDED_FUEL_BURNS:
                    continue
            elif not burn_capacity(view, lease.burn_fuel):
                continue
            view = yield from give_iron_priority(ex, state, pos, kind, view, lease)
            queued = window_section(view, "fuel")
            if queued and (fuel := bare(queued[0].get("name"))) in EXTENDED_FUEL_BURNS:
                yield from _collect_station(ex, state, target, item=fuel, section="fuel", view=view,
                                            station_kind=kind, inspect_after=False)
                card_hit("C-048", "回收铜炉预装燃料，优先供铁")
                return False
            if not queued and burn_capacity(view, lease.burn_fuel):
                since = _smelt_event_cursor(ex, state)
                with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=kind):
                    receipt = yield from _put(ex, state, target, {
                        "op": "put", "item": "raw_iron", "count": 1, "to": "input",
                    })
                _check_ore_receipt(receipt)
                card_hit("C-048", "先用铜炉余火熔一锭铁")
                yield from self._poll_and_take(ex, state, pos, target, 1, since=since, station_kind=kind)
                return True
        return False

    def run(self, ex: "Executor", state: "State") -> Iterator[dict]:
        from .home_room import HomeWorkUnavailable, active_home, allow_home_work_fallback, sealed_home_at_stance

        self._mine_scope = None
        self._sealed_mine_work = False
        self._sealed_at_nightfall = False
        if (shelter := mine_shelter_at_stance(state)) is not None:
            self._mine_scope = mine_work_scope(self.goal, shelter)
            if self.args["collect_only"] or self.args["stock_only"]:
                raise Replan("封口矿道的现有铁料须交由封口炉务处理")
            self._sealed_mine_work = yield from mine_enclosed_branch(
                ex, state, shelter, ores=_IRON_VEIN_ORES, picks=STONE_OR_BETTER_PICKS,
            )
            if not self._sealed_mine_work:
                raise Replan("封口矿段暂无可安全开凿的支线")
            return
        self._copper_budget = COPPER_DIG_BUDGET
        self._gravel_sweep = GravelSweep()
        self._phase_lease: FurnaceLease | None = None
        self._picked_up_bucket = False
        self._trip_smelted = 0
        self._furnace_phase = self.has_furnace_work(state)
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        self._furnace_phase = self.has_furnace_work(state)
        start_ingots = state.count("iron_ingot")
        target_count = self._trip_target_count(state)
        stock_only = self.args["stock_only"]
        restoring_pick = not (self.args["collect_only"] or stock_only) and _iron_pick_deficit(state) > 0
        stationary = self.night_furnace or self.covered_mining
        st = state.snapshot()
        if not stationary and (state.is_in_sealed_shelter() or shelter_at_stance(state, st) is not None
                or sealed_home_at_stance(ex, state, active_home(state, st), st)):
            card_hit("C-1337", "封口站位的普通采冶不外出，仅取可原地交互的租约")
            if not self.args["collect_only"]:
                raise Replan("封口站位不能开始普通采铁冶炼")
            stationary = True
        ready = (_nearby_iron_lease(state, lead_s=IRON_LEASE_PICKUP_LEAD_S, ex=ex, stationary=stationary)
                 if not stationary or self.args["collect_only"] else None)
        if ready is not None:
            self._furnace_phase = True
            if self.prospecting_cooling():
                card_hit("C-148", "探矿冷却中，领取到期铁锭租约")
            had_bucket = ready.returns_empty_bucket
            scope = state.world_scope()
            try:
                collected = yield from collect_smelt_lease(ex, state, ready, stationary=stationary)
            except HomeWorkUnavailable as exc:
                room = active_home(state)
                if self.args["collect_only"] or room is None or ready.pos != room.furnace:
                    raise
                allow_home_work_fallback(ex, state, room, exc)
                ready = None
        if ready is not None:
            self._phase_lease = ready
            self._picked_up_bucket = had_bucket and not ready.returns_empty_bucket
            if (not stationary and not restoring_pick and collected
                    and lease_book_for(state).get_lease(ready.pos, dimension=ready.dimension) is None):
                yield from self._handoff_to_copper(
                    ex, state, ready.pos, ready.station_kind, dimension=ready.dimension, burn_fuel=ready.burn_fuel,
                )
            empty_pickup = not collected and not self._picked_up_bucket
            if not stationary and (not empty_pickup
                                   or lease_book_for(state).get_lease(ready.pos, dimension=ready.dimension) is None):
                if empty_pickup:
                    card_hit("C-1093", "铁炉租约取空结清后尝试回收空炉")
                yield from _reclaim_iron_furnace(
                    ex, state, ready.station_kind, ready.pos, scope=scope, newly_placed=ready.newly_placed,
                )
            if self.args["collect_only"] and empty_pickup:
                card_hit("C-1093", "仅取铁未取到铁锭或空桶，交回调度")
                raise Replan("熔炉租约输出槽为空，未取到铁锭")
            return
        if self.args["collect_only"]:
            raise Replan("附近没有到期的铁锭熔炉租约")
        if stock_only:
            if not self.has_iron_input(state):
                raise Replan("首件铁甲仅使用现有粗铁或铁矿，不展开探矿")
            card_hit("C-1343", "原 C-1298：首件铁甲仅消耗随身铁料，跳过探矿和铁镐截留")
        nearby = None
        if (not stationary and not self.has_iron_input(state)
                and not any(state.count(s) >= 1 for s in stations_for_item("raw_iron"))):
            scan_pos = state.refresh_status(ex.client, max_age_s=0).get("pos")
            scope = state.world_scope()
            nearby = _nearby_smelting_stations(ex, stations_for_item("raw_iron"))
            recovered = yield from self._recover_placed_furnace(ex, state, nearby)
            reached_goal = state.count("iron_ingot") - start_ingots >= target_count
            if recovered is not None:
                pos, kind, dim, view, burn_fuel = recovered
                if reached_goal and not restoring_pick:
                    action_epoch = state._action_epoch
                    if (yield from self._handoff_to_copper(
                        ex, state, pos, kind, dimension=dim, view=view, burn_fuel=burn_fuel,
                    )):
                        return
                    if state._action_epoch != action_epoch:
                        view = None  # 转装铜料可能只完成了部分炉窗操作。
                yield from _reclaim_iron_furnace(ex, state, kind, pos, scope=scope, view=view)
            if reached_goal:
                return
            if state.world_scope() != scope or state.pos != scan_pos:
                nearby = None
        reason, surface_only = self._start_check(state)
        if reason:
            if state.count("iron_ingot") > start_ingots:
                return
            raise Replan(f"检查背包后：{reason}")
        if empty_slot_count(state) == 0 and not self.has_iron_input(state):
            if not stationary and not state.in_safe_mode:
                scope, epoch = state.world_scope(), ex._preempt_epoch
                st = state.refresh_status(ex.client, max_age_s=0)
                if dry_trip_status(st, state=state, client=ex.client) and _grounded(ex, st):
                    _check_ore_context(ex, state, epoch, scope)
                    try:
                        yield from drop_junk_in_place(ex, state, target_slots=2, aggressive=True)
                    except DropUnconfirmed:
                        pass  # The primitive already refreshed the bag; judge by actual free slots.
            slots = empty_slot_count(state)
            if slots:
                card_hit("C-957", f"采铁前紧急清包已腾出 {slots} 格，继续探采")
            elif slots == 0:
                card_hit("C-739", "开工复核发现背包已满且没有粗铁，停止探采")
                card_hit("C-957", "无粗铁且仍满包，短暂退避，不因铜器变动重新派发探采")
                raise EnvBlocked(
                    "背包已满且没有粗铁可继续冶炼，先腾出一格再探采",
                    missing_predicate="iron_pickup_space", searched_volume="已同步背包",
                    wake_on="cooldown", retry_after_s=30.0,
                )
        remaining_goal = max(1, target_count - (state.count("iron_ingot") - start_ingots))
        if surface_only:
            if stationary:
                raise Replan(_LOW_HP_PROSPECT_BLOCK)
            st = state.refresh_status(ex.client, max_age_s=0)
            if not _batch_footing(st) or not (yield from self._try_local_trip_iron(
                ex, state, st, _session_excluded_for(ex.client, state),
                target=remaining_goal if restoring_pick else target_count, surface_only=True,
            )):
                raise Replan(_LOW_HP_PROSPECT_BLOCK)
        local_only = self.has_iron_input(state) and (
            self.prospecting_cooling() or best_pickaxe(state) not in STONE_OR_BETTER_PICKS
        )
        long_trip = (self._long_trip and not surface_only and not local_only and not state.is_in_sealed_shelter()
                     and state.world_scope()[0] == "overworld" and not any(state.count(item) for item in _IRON_VEIN_ORES))
        if long_trip:
            _require_prospect_furnace(ex, state, nearby)
            try:
                if (yield from self._run_long_trip(ex, state, target=remaining_goal if restoring_pick else target_count)):
                    return
            except _SealIronAtNightfall:
                st = state.refresh_status(ex.client, max_age_s=0)
                if self._trip_interrupted(ex, state):
                    raise SmeltSafetyInterrupted("封口前探铁工作站被安全层中断")
                yield from seal_mine(ex, state, st)
                self._sealed_at_nightfall = True
                card_hit("C-1229", "长趟采铁入夜就地封口，交回封闭采矿和炉务队列")
                yield rec("iron_trip_sealed", pos=list(state.pos))
                return
        pick_target = remaining_goal if restoring_pick else None
        cover = CoveredMining(ex, state, from_shelter=self.start_from_shelter) if self.covered_mining else None
        has_input = self.has_iron_input(state)
        searched_shafts = None
        if has_input:
            if self.prospecting_cooling():
                card_hit("C-148", "探矿冷却中，直接冶炼已有粗铁")
            unpack_target = pick_target
            if stock_only:
                unpack_target = max(0, remaining_goal - sum(map(state.count, _IRON_VEIN_ORES)))
            yield from self._unpack_raw_iron_blocks(ex, state, target=unpack_target)
        if not has_input or (
            not stationary and restoring_pick and not surface_only and not local_only and not long_trip
            and sum(map(state.count, IRON_SMELTING_INPUTS)) < remaining_goal and not _iron_work_block(state, state.st)
        ):
            if not (stationary or long_trip or surface_only):
                _require_prospect_furnace(ex, state, nearby, use_home=True)
            self._furnace_phase = False
            if cover is not None:
                yield from cover.prospect(ores=_IRON_VEIN_ORES, drop="raw_iron", target=remaining_goal,
                                          allowed_picks=STONE_OR_BETTER_PICKS, steps=MAX_PROSPECT_STEPS,
                                          min_y=SHALLOW_IRON_Y)
            else:
                searched_shafts = yield from self._collect(ex, state, pick_target=pick_target)
                if not stationary and not restoring_pick and self.has_iron_input(state):
                    yield from self._bonus_copper(ex, state, excluded=_session_excluded_for(ex.client, state).points)
        # An input slot holds exactly one item type.
        input_item = max(IRON_SMELTING_INPUTS, key=state.count)
        count = min(remaining_goal, state.count(input_item))
        if count <= 0:
            card_hit("C-586", "采集后无粗铁，跳过燃料规划和放炉")
            lease = self._phase_lease
            if (state.count("iron_ingot") > start_ingots or self._trip_smelted > 0
                    or (lease is not None
                        and lease_book_for(state).get_lease(lease.pos, dimension=lease.dimension) is lease)):
                return
            self._furnace_phase = False
            if searched_shafts:
                dim = state.world_scope()[0]
                for entry, bottom in searched_shafts.items():
                    cool_shaft_entry(state, entry, dimension=dim)
                    _cool_iron_route(state, entry, dim)
                    card_hit("C-1119", "探采次数用尽且未获铁，冷却本趟实走井口")
                    if bottom[1] <= _IRON_BRANCH_MAX_Y:
                        _exhausted_shafts_for(ex.client, dim).update(
                            (x // 16, z // 16) for x, _, z in (entry, bottom)
                        )
                        card_hit("C-1119", "无收获的探采已抵铁层，标记井口和井底区块耗尽")
            raise EnvBlocked(
                "采集后当前无待冶炼的粗铁，暂挂探铁并换区",
                missing_predicate="reachable_iron",
                searched_volume="本趟采矿后 raw_iron=0",
                wake_on="chunk_moved",
            )
        self._furnace_phase = True
        if cover is None and not stock_only:
            yield from self._prefer_iron_coal(
                ex, state, count, allow_approach=not stationary, just_mined=not has_input,
            )
        _, shortage = _fuel_batches(state.count, _fuels_for(state), count)
        if (not shortage and (state.count("coal") + state.count("charcoal")) * 8 < count
                and best_pickaxe(state) in STONE_OR_BETTER_PICKS):
            card_hit("C-196", "背包已有足量替代燃料，跳过冶炼寻煤")
        yield from self._prepare_fuel(ex, state, count)
        plan, remaining = _fuel_batches(state.count, _fuels_for(state), count)
        if input_item == "raw_iron" and not (stationary or stock_only) and remaining and count and any(
            lease.consumer == COPPER_BATCH for lease in lease_book_for(state).active_leases(dimension=state.world_scope()[0])
        ):
            if (yield from self._recover_copper_fuel(ex, state)):
                if not restoring_pick or count == 1:
                    return
                count -= 1
            plan, remaining = _fuel_batches(state.count, _fuels_for(state), count)
        if remaining and not stock_only and cover is None and best_pickaxe(state) in STONE_OR_BETTER_PICKS:
            yield from self._mine_local_fuel_coal(ex, state, count)
            plan, remaining = _fuel_batches(state.count, _fuels_for(state), count)
        elif shortage and not remaining:
            card_hit("C-196", "背包原木拆板已补足，跳过冶炼寻煤")
        if remaining and not stock_only and cover is None and (
            not plan or (not stationary and iron_pick_count(state) and mine_fuel_log_shortfall(state)
                         and not is_underground_in_mine(ex, state) and not is_night_pickaxe_window(state.st)
                         and safe_for_night_work(state, state.st, clear_dist=12.0))
        ):
            if plan:
                card_hit("C-1234", "地表铁批燃料部分不足，先补原木再用现有木板缩批")
            yield from self._gather_fuel_wood(ex, state)
            yield from self._prepare_fuel(ex, state, count)
            plan, remaining = _fuel_batches(state.count, _fuels_for(state), count)
        if not plan:
            if not remaining:
                card_hit("C-586", "燃料计划为空且没有账面缺额，停止放炉")
            raise _fuel_shortfall(count, remaining)
        if remaining:
            card_hit("C-196", "按现有燃料缩小冶炼批次，余下粗铁留包")
        book = lease_book_for(state)
        failed_furnaces: set[Cell] = set()

        def work(pos, station_kind, *, temporary=False, worksite_check=None):
            nonlocal count, plan
            if any(state.count(fuel) < amount for fuel, amount, _ in plan):
                # A furnace setup can consume wood previously counted as fuel.
                if worksite_check is not None:
                    worksite_check()
                for step in self._prepare_fuel(ex, state, count):
                    yield step
                    if worksite_check is not None:
                        worksite_check()
                plan, missing = _fuel_batches(state.count, _fuels_for(state), count)
                if not plan:
                    raise _fuel_shortfall(count, missing)
            target = {"pos": pos}
            scope, epoch = state.world_scope(), ex._preempt_epoch
            dim = scope[0]
            existing = book.get_lease(pos, dimension=dim)
            if existing is not None and existing.consumer == _CHARCOAL_BATCH and not stationary:
                recovered = yield from self._poll_and_take(
                    ex, state, pos, target, existing.count, since=_smelt_event_cursor(ex, state),
                    station_kind=station_kind, first_lease=existing, worksite_check=worksite_check,
                )
                if not recovered or book.get_lease(pos, dimension=dim) is not None:
                    raise Replan("未确认已登记的木炭批次全部取回，保留炉内产物")
                card_hit("C-1343", "原 C-1316：从上次中断的木炭租约取回燃料")
                existing = None
                plan, _ = _fuel_batches(state.count, _fuels_for(state), count)
            if existing is not None and (stationary or temporary or existing.expected_output == "iron_ingot"):
                raise Replan(f"熔炉 {pos} 已有活跃租约，停止开窗和装料")
            view = yield from _inspect_iron_window(
                ex, state, target, station_kind=station_kind, origin=block_cell(state.pos),
                check_safety=worksite_check, temporary=temporary,
            )
            if view is not None:
                if temporary and not furnace_slots_empty(view):
                    raise Replan(f"临时熔炉 {pos} 未确认空闲，停止装料")
                took_copper_furnace = ((existing is not None or not window_section(view, "input"))
                                       and _is_copper_furnace(view, existing))
                if took_copper_furnace:
                    if worksite_check is not None:
                        worksite_check()
                    view = yield from give_iron_priority(ex, state, pos, station_kind, view, existing)
                    existing = None
                if existing is not None:
                    # A finished food batch may share the station; never replace an in-flight batch.
                    if window_section(view, "input"):
                        raise Replan(f"熔炉 {pos} 已有活跃租约，停止装料")
                    yield from collect_leased(ex, state, existing, view=view, check_safety=worksite_check)
                    if book.get_lease(pos, dimension=dim) is not None:
                        raise Replan(f"熔炉 {pos} 已有活跃租约，停止装料")
                    view = yield from _inspect_iron_window(
                        ex, state, target, station_kind=station_kind, origin=block_cell(state.pos),
                        check_safety=worksite_check,
                    )
            if view is None:
                if stationary or temporary:
                    raise Replan(f"原地熔炉 {pos} 开窗暂缓，停止冶炼")
                card_hit("C-648", "装料前开窗恢复失败，跳过炉位重新选炉")
                failed_furnaces.add(block_cell(pos))
                return False
            if (not (stock_only or stationary) and station_kind == "furnace" and furnace_slots_empty(view)
                    and _dense_iron_fuel(state) < count
                    and (log_item := _spare_charcoal_log(state))
                    and (starter := next((fuel for fuel, _, _ in plan if fuel.endswith("_planks")), None))
                    and _observed_charcoal_recipe(ex)):
                hp, hurt_at = state.hp, state.last_hurt_at

                def check_charcoal(st=None):
                    current = _furnace_stance(ex, state, dim) if st is None else st
                    _check_ore_context(ex, state, epoch, scope)
                    if state.hp < hp or state.last_hurt_at != hurt_at:
                        raise SmeltSafetyInterrupted("木炭炉作业期间受伤")
                    if worksite_check is not None:
                        worksite_check(current)
                    elif not _verified_iron_window_stance(ex, state, current, pos):
                        raise SmeltSafetyInterrupted("木炭炉失去安全交互站位")

                since = _smelt_event_cursor(ex, state)
                check_charcoal()
                card_hit("C-1343", "原 C-1316：实见木炭配方且原木超过随身储备，先烧一份木炭")
                lease = yield from load_and_lease(
                    ex, state, pos, input_item=log_item, count=1, fuel_item=starter, fuel_count=1,
                    station_kind=station_kind, consumer=_CHARCOAL_BATCH, view=view, check_safety=check_charcoal,
                )
                if not (yield from self._poll_and_take(
                    ex, state, pos, target, 1, since=since, station_kind=station_kind,
                    first_lease=lease, worksite_check=check_charcoal,
                )):
                    raise Replan("未确认木炭取回，保留炉内产物")
                plan, _ = _fuel_batches(state.count, _fuels_for(state), count)
                view = yield from _inspect_station(ex, state, target, station_kind=station_kind)
            if input_slots := window_section(view, "input"):
                def check_old_batch():
                    _check_ore_context(ex, state, epoch, scope)
                    if worksite_check is not None:
                        worksite_check()
                    if book.get_lease(pos, dimension=dim) is not None:
                        raise Replan(f"熔炉 {pos} 租约已变化，停止接续旧料")

                check_old_batch()
                old_iron = bare(input_slots[0].get("name"))
                raw_count = window_amount(view, "input", old_iron) if old_iron in IRON_SMELTING_INPUTS else 0
                output = window_section(view, "output")
                if (len(input_slots) == 1 and raw_count
                        and all(bare(slot.get("name")) == "iron_ingot" for slot in output)):
                    fuel_slots = window_section(view, "fuel")
                    burning = (view.get("info") or {}).get("burning") is True
                    fuel = bare(fuel_slots[0].get("name")) if fuel_slots else ""
                    if not burning and not fuel_slots:
                        # Refuel only the witnessed batch; do not add new raw iron.
                        for fuel_item, units in _fuels_for(state):
                            fuel_count = math.ceil(raw_count * 2 / units)
                            if fuel_count > 1 and fuel_item in _RETIRED_WOOD_TOOLS:
                                continue
                            if state.count(fuel_item) < fuel_count:
                                continue
                            with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=station_kind):
                                yield from load_furnace(
                                    ex, state, target, fuel_item=fuel_item, fuel_count=fuel_count,
                                    view=view, check_safety=check_old_batch,
                                )
                            check_old_batch()
                            fuel = fuel_item
                            break
                    if burning or fuel in EXTENDED_FUEL_BURNS or fuel in _FALLBACK_FUEL_NAMES:
                        if fuel in _FALLBACK_FUEL_NAMES:
                            card_hit("C-1250", f"接续以兜底燃料 {fuel} 供热的旧铁批")
                        if old_iron != "raw_iron":
                            card_hit("C-1343", "原 C-1298：为已观察到普通铁矿炉批登记可恢复租约")
                        lease = book.register_lease(
                            pos, dimension=dim, station_kind=station_kind, input_item=old_iron,
                            count=raw_count + window_amount(view, "output", "iron_ingot"),
                            ready_at=time.monotonic() + raw_count * smelt_seconds_per_item(station_kind),
                            consumer=self.name, returns_empty_bucket=fuel in ("bucket", "lava_bucket"),
                            burn_fuel=fuel or None,
                        )
                        self._phase_lease = lease
                        card_hit("C-1206", "接续未登记的旧炉铁批，不重复投放粗铁")
                        yield rec("smelt_lease_started", {
                            "pos": list(lease.pos), "station_kind": station_kind, "count": lease.count,
                            "ready_at": lease.ready_at, "returns_empty_bucket": lease.returns_empty_bucket,
                        })
                        return True
                failed_furnaces.add(block_cell(pos))
                _block_furnace_cell(state, "window_view", pos, 60.0)
                card_hit("C-1206", "旧炉原料槽被占，暂避 60 秒并继续选炉")
                return False
            if restoring_pick and not window_section(view, "input") and window_amount(view, "output", "iron_ingot"):
                before = state.count("iron_ingot")
                result = yield from _collect_station(
                    ex, state, target, item="iron_ingot", view=view, station_kind=station_kind, require_empty=True,
                    check_safety=worksite_check,
                )
                view = result["view"]
                count -= max(0, state.count("iron_ingot") - before)
                if count <= 0:
                    if not stationary:
                        yield from _reclaim_iron_furnace(ex, state, station_kind, pos, scope=scope, view=view)
                    return True
                plan, _ = _fuel_batches(state.count, _fuels_for(state), count)

            # Only the last batch in a persistent furnace may be left to finish asynchronously.
            burn_fuel = None
            reuse_view = None
            for batch_index, (fuel, fuel_count, batch) in enumerate(plan, 1):
                if input_item != "raw_iron":
                    card_hit("C-1343", f"原 C-1298：冶炼随身携带的 {input_item}")
                burn_fuel = known_burn_fuel(view, burn_fuel, fuel)
                last_batch = batch_index == len(plan)
                if restoring_pick:
                    card_hit("C-682", f"短趟按铁镐缺口同步烧取 {batch} 锭")
                async_batch = not restoring_pick and self.args["async_lease"] and last_batch and batch >= 2
                if temporary or async_batch:
                    if not window_section(view, "input") and window_amount(view, "output", "iron_ingot"):
                        # Do not charge older ingots against the new lease.
                        result = yield from _collect_station(
                            ex, state, target, item="iron_ingot", view=view, station_kind=station_kind,
                            require_empty=True, check_safety=worksite_check,
                        )
                        view = result["view"]
                    wait_first = not temporary and state.count("iron_ingot") == 0 and not (
                        callable(getattr(ex.client, "advancements", None))
                        and "story/smelt_iron" in completed_advancements(ex)
                    )
                    since = _smelt_event_cursor(ex, state) if temporary or wait_first else None
                    lease = yield from load_and_lease(
                        ex, state, pos, input_item=input_item, count=batch, fuel_item=fuel,
                        fuel_count=fuel_count, station_kind=station_kind, consumer=self.name,
                        view=view, replace_fuel=True, burn_fuel=burn_fuel, check_safety=worksite_check,
                    )
                    if fuel in _FALLBACK_FUEL_NAMES:
                        card_hit("C-1250", f"铁炉租约装入兜底燃料 {fuel}")
                    self._phase_lease = lease
                    collected = 0
                    if temporary:
                        # Keep a recoverable lease on interruption, but normally finish it on site.
                        collected = yield from self._poll_and_take(
                            ex, state, pos, target, batch, since=since, station_kind=station_kind,
                            first_lease=lease, worksite_check=worksite_check,
                        )
                        if collected < batch or book.get_lease(pos, dimension=dim) is lease:
                            raise Replan(f"未确认取回临时熔炉 {pos} 的整批铁锭及容器")
                        card_hit("C-981", f"临时熔炉原地等出炉并取回 {collected} 铁锭")
                        if not last_batch:
                            worksite_check()
                            view = yield from _inspect_station(ex, state, target, station_kind=station_kind)
                        continue
                    if since is not None:
                        collected = yield from self._poll_and_take(
                            ex, state, pos, target, 1, since=since, station_kind=station_kind, first_lease=lease,
                            worksite_check=worksite_check,
                        )
                    if book.get_lease(pos, dimension=lease.dimension) is lease:
                        yield rec("smelt_lease_started", {
                            "pos": list(lease.pos), "station_kind": lease.station_kind,
                            "count": lease.count, "ready_at": lease.ready_at,
                            "returns_empty_bucket": lease.returns_empty_bucket,
                        })
                    elif not stationary and collected:
                        if not took_copper_furnace:
                            yield from self._handoff_to_copper(
                                ex, state, pos, station_kind, dimension=dim, burn_fuel=burn_fuel,
                            )
                        yield from _reclaim_iron_furnace(ex, state, station_kind, pos, scope=scope)
                    return True
                since = _smelt_event_cursor(ex, state)
                yield from load_furnace(
                    ex, state, target, raw_item=input_item, raw_count=batch, fuel_item=fuel,
                    fuel_count=fuel_count, view=view, replace_fuel=True, output_item="iron_ingot",
                    check_safety=worksite_check,
                )
                if fuel in _FALLBACK_FUEL_NAMES:
                    card_hit("C-1250", f"同步铁批装入兜底燃料 {fuel}")
                view = yield from self._poll_and_take(
                    ex, state, pos, target, batch, since=since, station_kind=station_kind,
                    worksite_check=worksite_check,
                )
                reuse_view = view
                if fuel == "lava_bucket" and view and window_amount(view, "fuel", "bucket") > 0:
                    bucket_res = yield from _collect_station(
                        ex, state, target, item="bucket", section="fuel", view=view, station_kind=station_kind,
                        inspect_after=not last_batch, require_empty=False, check_safety=worksite_check,
                    )
                    reuse_view = None  # Fuel slot changed; reobserve before reusing.
                    view = bucket_res["view"] or bucket_res["receipt"].get("window")
            if stock_only or any(state.count(item) for item in _IRON_VEIN_ORES):
                for other_input in IRON_SMELTING_INPUTS:
                    if other_input == input_item or not state.count(other_input):
                        continue
                    deficit = target_count - (state.count("iron_ingot") - start_ingots)
                    if deficit <= 0:
                        break
                    if worksite_check is not None:
                        worksite_check()
                    view = yield from _inspect_station(ex, state, target, station_kind=station_kind)
                    batch = min(deficit, state.count(other_input), burn_capacity(view, burn_fuel))
                    if batch <= 0 or window_section(view, "input") or window_section(view, "output"):
                        break
                    since = _smelt_event_cursor(ex, state)
                    _check_ore_context(ex, state, epoch, scope)
                    if worksite_check is not None:
                        worksite_check()
                    with checked_smelting_station(ex, state, pos, dimension=dim, expected_kind=station_kind):
                        yield from _put(ex, state, target, {
                            "op": "put", "item": other_input, "count": batch, "to": "input",
                        })
                    card_hit("C-1343", f"原 C-1298：复用已核验余热，熔炼下一种随身铁料 {other_input}")
                    reuse_view = view = yield from self._poll_and_take(
                        ex, state, pos, target, batch, since=since, station_kind=station_kind,
                        worksite_check=worksite_check,
                    )
            if stationary or temporary:
                return True
            action_epoch = state._action_epoch
            if not restoring_pick and not took_copper_furnace and (yield from self._handoff_to_copper(
                ex, state, pos, station_kind, dimension=dim, view=reuse_view, burn_fuel=burn_fuel,
            )):
                return True
            yield from _reclaim_iron_furnace(
                ex, state, station_kind, pos, scope=scope, view=view if state._action_epoch == action_epoch else None,
            )
            return True

        if stationary:
            yield from self._night_station(ex, state, cover, work=work)
            return
        while not (yield from self._furnace(ex, state, work=work, excluded=failed_furnaces)):
            pass  # Existing station unavailable; try other stations before placing.

    def verify_done(self, state: "State", before_counts: dict[str, int]) -> str:
        if getattr(self, "_sealed_mine_work", False):
            return ""  # Enclosed mining produces ore or branch progress, not ingots.
        if getattr(self, "_sealed_at_nightfall", False):
            return ""  # The confirmed seal is the handoff to the next local work decision.
        if getattr(self, "_trip_smelted", 0) or state.count("iron_ingot") > before_counts.get("iron_ingot", 0):
            return ""
        if getattr(self, "_picked_up_bucket", False):
            return ""
        lease = getattr(self, "_phase_lease", None)
        if lease is not None and lease_book_for(state).get_lease(lease.pos, dimension=lease.dimension) is lease:
            return ""
        return "smelt_iron 结束但背包铁锭未增加"
