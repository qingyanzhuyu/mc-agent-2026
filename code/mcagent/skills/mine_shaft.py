"""共享主矿井导航、水体封堵/绕行与分层分支采掘 L2 原语。

所有阻塞动作均通过 `Executor` 发出，遵守"一次动作后立即 yield 一条记录"契约；
禁止 `@register`、禁止继承 `Skill`、禁止导入 `mcagent.loop`。
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from time import sleep
from typing import Any

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Executor, Replan, State, _move_coordinate, safety_proximity_hostile
from .base import failure, rec
from .block_table import NAV_STATE_BLOCKS
from .field import settle_local_status
from .iron_trip import _trip_hostile_position
from .items import AIR, NAV_FAIL_CODES, STONE_OR_BETTER_PICKS, bare, pick_placeable
from .mine_return import (
    _dry_reentry_cells, _stair_edge, has_open_mine_ceiling, iron_reentry_stance_safe, record_mine_trail,
    recorded_mine_waypoints,
)
from .mining import (
    CARDINALS, CONSERVATION_BLOCKS, CONSERVATION_PICKS, SOLID_SUPPORT, WATER_BLOCKS,
    BeforeMiningDig, MineStepUnsafe, MiningToolUnavailable,
    _CLEAR_AIR, _cut_allowed_picks, _dry_name, _footing, _mine_column_cells, _prepare_cut_pick, _require_mining_pick,
    covered_work_footing, dry_footing, low_conservation_pick_budget, matches_fluid, recenter_for_dig,
    restock_conservation_pick,
    restore_spare_pick_stance, safe_mine_column, under_feet,
)
from .mining_terrain import (
    MINING_PROBE_MAX_AGE_S, has_mining_view, mining_block, mining_blocks, mining_name, mining_names, section_mining_blocks,
)
from .nav import NavRouteBlocked, _move_hop, is_hop_cluster_blocked, move_segmented, overlaps_player_aabb
from .observations import fire_landing_blocked, observe_block
from .ore_ledger import (
    IRON_OR_BETTER_PICK_ORDER,
    _allowed_lava_source,
    _hurt as _ore_sweep_hurt,
    _interrupted as _ore_sweep_interrupted,
    _safe_status as _ore_sweep_safe_status,
    mine_reachable_ores_and_record,
    ore_category,
    ores_for_dimension,
    record_ore_observations,
)
from .pick_budget import IRON_PICK_INGOTS, iron_pick_entries
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist,
    ray_clear_to_point, voxel_line_cells,
)
from .stronghold import STRONGHOLD_SCAN_BLOCKS
from .terrain_scan import OCCLUDED, WATERLOGGABLE_OR_SNOW_PROPS
from .voxel_cache import get_block_snapshot, track_local_mutation, voxel_cache_for
from .world_memo import memo_for

_LOG = logging.getLogger(__name__)

Cell = tuple[int, int, int]
SideOreSweep = Callable[..., Generator[dict, None, int]]
IRON_LAYER_Y, DIAMOND_LAYER_Y = 16, -58
DEEP_SHAFT_MAX_Y = 32
DEEP_SHAFT_MIN_DROP = 12
HERRINGBONE_RIB_LENGTH = 16
HERRINGBONE_RIB_SPACING = 3
BONUS_BRANCH_ORES: tuple[str, ...] = (
    "coal_ore", "deepslate_coal_ore", "lapis_ore", "deepslate_lapis_ore", "redstone_ore", "deepslate_redstone_ore",
)
_SIDE_IRON = frozenset(("iron_ore", "deepslate_iron_ore", "raw_iron_block"))
_SIDE_GOLD = frozenset(("gold_ore", "deepslate_gold_ore", "raw_gold_block"))
DESCENT_SIDE_ORES = _SIDE_IRON | _SIDE_GOLD | frozenset(BONUS_BRANCH_ORES)
_CHEAP_SIDE_PICKS = ("stone_pickaxe", "copper_pickaxe")
PLACE_EYE_REACH: float = DIG_EYE_REACH
_NATURAL_CAVE_AIR: frozenset[str] = frozenset({"cave_air"})
_SOLID_ENCLOSURE: frozenset[str] = SOLID_SUPPORT | frozenset({"bedrock", "obsidian", "netherrack", "basalt", "blackstone"})
_GRAVITY_OR_UTILITY_BLOCKS: frozenset[str] = frozenset({
    "sand", "red_sand", "gravel", "furnace", "blast_furnace", "smoker",
    "crafting_table", "chest", "anvil", "chipped_anvil", "damaged_anvil",
})
_FACES: tuple[Cell, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_PLUG_WATER = WATER_BLOCKS - {"bubble_column"}
_PLUG_LAVA = frozenset({"lava", "flowing_lava"})
_PLUG_FLUIDS = _PLUG_WATER | _PLUG_LAVA
_DESCENT_PLUG_BLOCKS = ("cobblestone", "cobbled_deepslate", "dirt")
_DESCENT_PLUG_FLOORS = _SOLID_ENCLOSURE | {"gravel", "sand", "red_sand"}
_DESCENT_WET_PLANTS = frozenset({"seagrass", "tall_seagrass", "kelp", "kelp_plant"})
_PLUG_REACH_MISSES = frozenset({"out_of_reach", "no_los", "los_blocked"})
_DIG_FAIL_CODES = frozenset({"dig_unconfirmed", "out_of_reach", "protected_region"})
_BONUS_NAV_MISSES = frozenset((*NAV_FAIL_CODES, "timeout", "read_timeout", "out_of_reach"))
_ENTRY_CATEGORY = "mine_shaft_entry"
_ENTRY_BLOCKED = "shaft_entry_blocked"
_LEGACY_ENTRY_CATEGORY = "mine_shaft"
_LEGACY_ENTRY_BLOCKED = "route_blocked"
_ENTRY_BACKOFF = (300.0, 1800.0)
_ENTRY_REPLACEMENT_WINDOW = (1800.0, 3600.0)
_MINE_SEGMENT_MIN_DROP = 3
_MINE_SEGMENT_WATER_COOLDOWN_S = 600.0
_ENTRY_REPAIR_RUBBLE = frozenset({
    "snow", "snow_block", "grass_block", "dirt", "coarse_dirt", "podzol", "rooted_dirt",
    "stone", "cobblestone", "granite", "diorite", "andesite", "sand", "red_sand", "gravel",
})


def _face_neighbors(cell: Cell) -> Generator[Cell, None, None]:
    x, y, z = cell
    for dx, dy, dz in _FACES:
        yield x + dx, y + dy, z + dz


def _is_preemption(err: BaseException) -> bool:
    return isinstance(err, EnvBlocked) or failure(err)[0] == "interrupted" or "抢占" in str(err)

def _same_world(start: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    return current.get("alive") is not False and start.get("dimension") == current.get("dimension")

def _bounded_move_to(ex: Executor, pos: Sequence[float | int], *, rng: float = 2, timeout: float = 30.0) -> dict:
    try:
        return ex.move_to(pos=list(pos), rng=rng, timeout=timeout, retries=0)
    except TypeError:
        return ex.move_to(pos=list(pos), rng=rng)

def _cur_cell(ex: Executor, state: State) -> tuple[dict[str, Any], Cell]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if not st:
        try:
            st = state.refresh_status(ex.client, max_age_s=0, timeout_s=1.0)
        except TimeoutError:
            st = {}
        st = st or state.snapshot()
        if not st:
            raise Replan("矿井 /status 补读后仍无状态，未确认站位")
        if st.get("pos"):
            card_hit("C-720", "空 /status 补读后恢复矿井站位")
    return st, block_cell(st.get("pos") or state.pos)

def _grounded_dry(status: Mapping[str, Any]) -> bool:
    return (bool(status.get("pos")) and status.get("ready") is not False and status.get("on_ground") is True
            and not any(status.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire")))


def _dig_and_record(
    ex: Executor, state: State, pos: list[int], *, collect: bool, dim: str,
    tool: str | None = None,
    guarded_picks: frozenset[str] | None = None,
    stop_on: tuple[str, ...] = (),
    recoverable: bool = False,
) -> Generator[dict, None, str | None]:
    if guarded_picks is not None and tool not in guarded_picks:
        raise MiningToolUnavailable("支道开凿前未指定允许的镐")
    try:
        with track_local_mutation(ex, state, pos, dimension=dim):
            if guarded_picks is not None:
                res = ex.dig(pos, collect=False, tool=tool, stop_on=("hurt", "death"), retries=0)
            elif recoverable:
                res = ex.dig(pos, collect=collect, tool=tool, stop_on=("hurt", "death"), retries=0)
            elif stop_on:
                res = ex.dig(pos, collect=collect, tool=tool, stop_on=stop_on)
            else:
                res = ex.dig(pos, collect=collect, tool=tool)
    except Replan as err:
        code, _ = failure(err)
        if not _is_preemption(err) and code in _DIG_FAIL_CODES:
            if guarded_picks is not None or recoverable:
                yield rec("dig", pos=pos, error_code=code)
            return code
        raise
    used = bare(res.get("tool"))
    if tool in CONSERVATION_PICKS and used == tool and not (
        res.get("warning") or res.get("interrupted_by") or res.get("dimension_changed")
    ):
        card_hit("C-491", f"水平掘进确认使用 {tool}，保留铁级镐耐久")
    yield rec("dig", res, pos=pos)
    if guarded_picks is not None or tool is not None or recoverable:
        if res.get("interrupted_by") or res.get("dimension_changed"):
            raise Replan("interrupted: 支道挖掘被中断或切换维度")
    elif stop_on and (res.get("interrupted_by") or res.get("dimension_changed") or res.get("warning")):
        raise Replan("水平掘进挖掘中断或工具告警")
    state.refresh_inventory(ex.client)
    if tool is not None and (res.get("warning") or (used and used != tool)):
        raise MiningToolUnavailable("支道挖掘工具告警，停止开凿")
    return None


def resolve_shaft_entry(
    ex: Executor, state: State, *, dimension: str = "overworld",
    max_camp_dist: float = 96.0, default_heading: tuple[int, int] = (1, 0),
) -> dict[str, Any]:
    """解析或初始化指定维度的共享主矿井档案，优先复用近距营地 `mine_entry`。"""
    memo = memo_for(state)
    if (existing := memo.get_mine_shaft(dimension=dimension)) is not None:
        return existing
    st = state.st if isinstance(state.st, dict) and state.st.get("pos") is not None else state.refresh_status(ex.client, max_age_s=0)
    cur_cell = block_cell((st or {}).get("pos") or state.pos)
    camp = memo.get_camp(dimension=dimension)
    anchor = block_cell(camp["mine_entry"]) if (camp and camp.get("mine_entry") is not None) else cur_cell
    if math.dist(cur_cell, anchor) > float(max_camp_dist):
        anchor = cur_cell
    return memo.set_mine_shaft(anchor, dimension=dimension, lowest_y=anchor[1], lowest_pos=anchor, heading=default_heading)


def _shaft_entry_blocked(state: State, entry: Sequence[int], dimension: str, windows: tuple[float, float]) -> bool:
    memo = memo_for(state)
    for category, code in ((_ENTRY_CATEGORY, _ENTRY_BLOCKED), (_LEGACY_ENTRY_CATEGORY, _LEGACY_ENTRY_BLOCKED)):
        if memo.is_blocked(
            entry, dimension=dimension, category=category, error_code=code,
            unreachable_cooldown_s=windows[0], repeated_unreachable_cooldown_s=windows[1],
        ):
            return True
    return False


def shaft_entry_cooling(state: State, entry: Sequence[int], *, dimension: str) -> bool:
    return _shaft_entry_blocked(state, entry, dimension, _ENTRY_BACKOFF)


def shaft_entry_recently_blocked(state: State, entry: Sequence[int], *, dimension: str) -> bool:
    # A first failure can justify takeover even after navigation may retry the old entrance.
    return _shaft_entry_blocked(state, entry, dimension, _ENTRY_REPLACEMENT_WINDOW)


def cool_shaft_entry(
    state: State, entry: Sequence[int], *, dimension: str, ttl_s: float | None = None,
    stage: str = "surface",
) -> None:
    memo = memo_for(state)
    ttl = 300.0 if ttl_s is None else float(ttl_s)
    if memo.mark_mine_segment_blocked(entry, dimension=dimension, stage=stage, ttl_s=ttl):
        card_hit("C-1509", f"只冷却受阻的{stage}段，矿道网其余段仍可复用")
    if not shaft_entry_cooling(state, entry, dimension=dimension):
        # Continue a C-375 record in place so the first retry counts as a repeat.
        if memo.is_blocked(entry, dimension=dimension, category=_LEGACY_ENTRY_CATEGORY,
                           error_code=_LEGACY_ENTRY_BLOCKED, unreachable_cooldown_s=math.inf):
            category, code = _LEGACY_ENTRY_CATEGORY, _LEGACY_ENTRY_BLOCKED
        else:
            category, code = _ENTRY_CATEGORY, _ENTRY_BLOCKED
        memo.mark_unreachable(entry, dimension=dimension, category=category, error_code=code, cooldown_s=ttl_s)
        card_hit("C-463", "把不可达井口的短期冷却写入世界台账")


def saved_shaft_route(shaft: Mapping[str, Any] | None) -> list[Cell]:
    if not shaft or not isinstance((saved := shaft.get("route")), (list, tuple)) or len(saved) < 2:
        return []
    route = list(map(block_cell, saved))
    if (route[0] != block_cell(shaft["entry"]) or len(set(route)) != len(route)
            or not all(_stair_edge(a, b) for a, b in pairwise(route))):
        return []
    return route


def _same_descent_context(ex: Executor, state: State, scope: tuple[str, int, int], epoch: int) -> bool:
    return (state.world_scope() == scope and ex._preempt_epoch == epoch
            and state.st.get("ready") is not False and state.st.get("alive") is not False
            and (state.safety_intent or {}).get("severity") != "urgent")


def remember_shaft_descent(
    ex: Executor, state: State, waypoints: Sequence[Sequence[float]], *, scope: tuple[str, int, int],
    epoch: int, surface_entry: bool, checkpoint: bool = False, water_blocked: bool = False,
    bypassed_entry: Cell | None = None, extend: bool = False,
) -> Cell | None:
    """Record a walked segment; persist only a deep, dry route connected to an entrance."""
    if len(waypoints) < 2:
        return None
    dim = scope[0]
    memo = memo_for(state)
    if water_blocked:
        route = record_mine_trail(
            state, waypoints, scope=scope, reusable_only=checkpoint, extend=extend,
        )
        cells = [block_cell(cell) for cell in (route or waypoints)]
        if len(cells) > 1 and cells[0][1] - min(cell[1] for cell in cells) >= _MINE_SEGMENT_MIN_DROP:
            memo.remember_mine_segment(
                cells[0], dimension=dim, lowest_pos=cells[-1], route=cells, wet=True,
            )
            memo.mark_mine_segment_blocked(
                cells[0], dimension=dim, stage="inside_water", ttl_s=_MINE_SEGMENT_WATER_COOLDOWN_S,
            )
        return None

    primary = memo.get_mine_shaft(dimension=dim)
    same_context = _same_descent_context(ex, state, scope, epoch)
    saved = saved_shaft_route(primary) if same_context else []
    route = record_mine_trail(
        state, waypoints, scope=scope, extend=extend, dry_descent=True, surface_entry=surface_entry,
        saved_route=saved, reusable_only=checkpoint, bridge_executor=ex if same_context else None,
    )
    if not route or not same_context or not _same_descent_context(ex, state, scope, epoch):
        return None
    entry, low = block_cell(route[0]), block_cell(route[-1])
    old = block_cell(primary["entry"]) if primary else None
    cells = list(map(block_cell, route))
    if (entry != bypassed_entry and len(cells) > 1
            and entry[1] - min(cell[1] for cell in cells) >= _MINE_SEGMENT_MIN_DROP):
        # Keep every walked descent in the network even when it does not become the primary.
        memo.remember_mine_segment(entry, dimension=dim, lowest_pos=low, route=cells)
        if old is not None and old != entry and int(primary["lowest_y"]) <= low[1]:
            card_hit("C-1509", f"浅于主井 Y={primary['lowest_y']} 的新井仍入网备用，不丢弃已挖过的旧矿道")
    if entry == bypassed_entry or shaft_entry_cooling(state, entry, dimension=dim):
        return None
    if low[1] > DEEP_SHAFT_MAX_Y or entry[1] - low[1] < DEEP_SHAFT_MIN_DROP:
        return entry if entry == old else None
    if old == entry and saved and low[1] >= saved[-1][1]:
        return entry
    if (primary is not None and old != entry and old != bypassed_entry and primary["lowest_y"] <= low[1]
            and not shaft_entry_recently_blocked(state, primary["entry"], dimension=dim)):
        return None

    prev = cells[-2]
    heading = (low[0] - prev[0], low[2] - prev[2])
    if heading not in CARDINALS:
        heading = tuple(primary["heading"]) if primary is not None else CARDINALS[0]
    if old == entry:
        memo.update_mine_shaft(dimension=dim, lowest_y=low[1], lowest_pos=low, heading=heading, route=cells)
        card_hit("C-463", "实走至更深落点，同步保存主井阶梯")
    else:
        memo.set_mine_shaft(
            entry, dimension=dim, lowest_y=low[1], lowest_pos=low, heading=heading, route=cells,
            promote=bool(primary is not None and shaft_entry_recently_blocked(
                state, primary["entry"], dimension=dim,
            )),
        )
        card_hit("C-463", "由实走干燥深井接管主矿井并保存转折路点")
    return entry


def remember_returned_shaft(
    ex: Executor, state: State, ascent: Sequence[Cell], exit_cell: Cell, *,
    scope: tuple[str, int, int], epoch: int,
) -> None:
    """Promote a confirmed surface exit only if the walked stairs also work downhill."""
    dim = scope[0]
    if (dim != "overworld" or not ascent or ascent[-1] != exit_cell
            or not _same_descent_context(ex, state, scope, epoch)):
        return
    low = ascent[0]
    if low[1] > DEEP_SHAFT_MAX_Y or exit_cell[1] - low[1] < DEEP_SHAFT_MIN_DROP:
        return
    memo = memo_for(state)
    primary = memo.get_mine_shaft(dimension=dim)
    old = block_cell(primary["entry"]) if primary is not None else None
    old_cooling = old is not None and shaft_entry_cooling(state, old, dimension=dim)
    if (primary is not None and primary["lowest_y"] <= low[1] and not old_cooling
            or old != exit_cell and shaft_entry_cooling(state, exit_cell, dimension=dim)):
        return
    route = list(reversed(ascent))
    if len(set(route)) != len(route) or not all(_stair_edge(a, b) for a, b in pairwise(route)):
        return
    try:
        if not _dry_reentry_cells(ex, exit_cell, route[1:]):
            return
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return  # Missing terrain evidence must not prevent an otherwise successful return.
    st = state.st
    if (not _same_descent_context(ex, state, scope, epoch) or not _grounded_dry(st)
            or block_cell(st["pos"]) != exit_cell):
        return
    prev = route[-2]
    heading = (low[0] - prev[0], low[2] - prev[2])
    if old == exit_cell and primary["lowest_y"] > low[1]:
        memo.update_mine_shaft(dimension=dim, lowest_y=low[1], lowest_pos=low, heading=heading, route=route)
    else:
        memo.set_mine_shaft(
            exit_cell, dimension=dim, lowest_pos=low, heading=heading, route=route,
            promote=old_cooling,
        )
    if old == exit_cell and old_cooling:
        memo.forget_seen(_ENTRY_CATEGORY, exit_cell, dimension=dim)
        memo.forget_seen(_LEGACY_ENTRY_CATEGORY, exit_cell, dimension=dim)
    card_hit("C-1110", f"露天返表后反向保存干燥主井 Y={low[1]} 至 Y={exit_cell[1]}")


def _shaft_route(state: State, entry: Cell, low: Cell, target_y: int) -> list[Cell]:
    """Join recent trail fragments only at matching observed cells."""
    links: dict[Cell, Cell] = {}
    for trail in recorded_mine_waypoints(state):
        cells = [block_cell(pos) for pos in trail]
        for start, end in zip(cells, cells[1:]):
            if start != end and 0 <= start[1] - end[1] <= 6 and math.dist(start, end) <= 8:
                links[start] = end
    route = [entry]
    seen = {entry}
    while route[-1] != low and route[-1][1] > target_y:
        nxt = links.get(route[-1])
        if nxt is None or nxt in seen or nxt[1] < low[1]:
            break
        route.append(nxt)
        seen.add(nxt)
    return route


def _recent_shaft_route(state: State, entry: Cell, low: Cell, target_y: int) -> list[Cell]:
    route = _shaft_route(state, entry, low, target_y)
    if len(route) == 1 and low != entry:
        # A camp marker may describe the floor; trail cells describe feet.
        above = (entry[0], entry[1] + 1, entry[2])
        foot_route = _shaft_route(state, above, low, target_y)
        if len(foot_route) > 1:
            return foot_route
    return route


def _shaft_route_limit(route: Sequence[Cell], target_y: int) -> int:
    return next((i + 1 for i, cell in enumerate(route) if cell[1] <= target_y), len(route))


def shaft_waypoints(state: State, shaft: Mapping[str, Any], *, target_y: int) -> list[Cell]:
    """Return the observed route connected to the recorded entrance."""
    if saved := saved_shaft_route(shaft):
        end = _shaft_route_limit(saved, target_y)
        return saved if end == len(saved) else saved[:end]
    return _recent_shaft_route(state, block_cell(shaft["entry"]), block_cell(shaft["lowest_pos"]), target_y)


def _shaft_entry_repair_plan(
    ex: Executor, route: Sequence[Cell], idx: int, limit: int,
) -> list[tuple[Cell, list[Cell]]]:
    """Find a dry rejoin within six treads past at most two blocked treads."""
    # A downstep also needs clearance at the head height of the previous tread.
    columns = [
        [(x, y + dy, z) for dy in range(1 + (y < route[i - 1][1]), -2, -1)]
        for i, (x, y, z) in enumerate(route[idx + 1:min(idx + 7, limit)], idx + 1)
    ]
    blocks = mining_blocks(ex, [cell for column in columns for cell in column], force=True)
    plan = []
    blocked_treads = 0
    for column in columns:
        *clearance, floor = column
        if _dry_name(blocks.get(floor, {})) not in SOLID_SUPPORT:
            break
        cuts = []
        for cell in clearance:
            block = blocks.get(cell, {})
            name = _dry_name(block)
            if name not in _CLEAR_AIR:
                x, y, z = cell
                if (name not in _ENTRY_REPAIR_RUBBLE or block.get("diggable") is False
                        or (x, y + 1, z) in route):  # Never cut support for another saved tread.
                    return []
                cuts.append(cell)
        plan.append((clearance[-1], cuts))
        if cuts:
            blocked_treads += 1
            if blocked_treads > 2:
                break
        elif blocked_treads:
            return plan
    return []


def _repair_shaft_entry(
    ex: Executor, state: State, route: Sequence[Cell], idx: int, limit: int,
    settled: Callable[[dict], dict], dimension: str,
) -> Generator[dict, None, tuple[int, dict] | None]:
    def at_safe_tread(st: dict, cell: Cell) -> bool:
        return iron_reentry_stance_safe(st) and block_cell(st["pos"]) == cell

    start = route[idx]
    st = settled(state.refresh_status(ex.client, max_age_s=0))
    if not at_safe_tread(st, start) or not _dry_reentry_cells(ex, start, ()):
        return None
    plan = _shaft_entry_repair_plan(ex, route, idx, limit)
    for tread, cuts in plan:
        for cut in cuts:
            x, y, z = cut
            floor = (tread[0], tread[1] - 1, tread[2])
            faces = [(x + dx, y + dy, z + dz) for dx, dy, dz in _FACES]
            blocks = mining_blocks(ex, [floor, *faces], force=True)
            block = observe_block(ex, cut, force=True)
            name = _dry_name(block)
            if name in _CLEAR_AIR:
                continue
            st = settled(state.refresh_status(ex.client, max_age_s=0))
            if (name not in _ENTRY_REPAIR_RUBBLE or block.get("diggable") is False
                    or _dry_name(blocks.get(floor, {})) not in SOLID_SUPPORT
                    or any(_dry_name(blocks.get(face, {})) in ("", "occluded", "void_air")
                           or matches_fluid(blocks.get(face)) for face in faces)
                    or _dry_name(blocks.get((x, y + 1, z), {})) in _GRAVITY_OR_UTILITY_BLOCKS
                    or not at_safe_tread(st, start) or overlaps_player_aabb(st["pos"], cut)
                    or not can_reach_block(ex, st, cut, passable=_CLEAR_AIR, reject_waterlogged=True)):
                return None
            settled(st)
            card_hit("C-1008", "确认主井入口局部堵塞和后继干阶，清除旧阶净空内碎块")
            if (yield from _dig_and_record(ex, state, list(cut), collect=False, dim=dimension, recoverable=True)):
                return None
            st = settled(state.refresh_status(ex.client, max_age_s=0))
            if not at_safe_tread(st, start):
                raise Replan("主井入口清障后未确认仍在原阶")
            if _dry_name(observe_block(ex, cut, force=True)) not in _CLEAR_AIR:
                return None
        if fire_landing_blocked(ex, state, tread, dimension) or not _dry_reentry_cells(ex, start, (tread,)):
            return None
        st = settled(state.refresh_status(ex.client, max_age_s=0))
        if not at_safe_tread(st, start):
            raise Replan("主井入口修复移动前未确认仍在原阶")
        point = (tread[0] + 0.5, tread[1], tread[2] + 0.5)
        st = settled((yield from _move_hop(ex, state, st, point, dest=point, rng=0, timeout=5.0,
                                          reason="shaft_entry_repair")))
        if not at_safe_tread(st, tread):
            raise NavRouteBlocked(f"主井入口清障后未确认到达 {tread}", waypoint=tread)
        start = tread
    return (idx + len(plan), st) if plan else None


def navigate_to_shaft(
    ex: Executor, state: State, *, target_y: int, dimension: str = "overworld", max_dist: float = 96.0,
    alternate_entry: Cell | None = None, before_descent=None, travel_guard=None,
) -> Generator[dict, None, dict[str, Any]]:
    """Reach the entrance, then follow recorded staircase cells, not a direct line to the bottom."""
    st, cur = _cur_cell(ex, state)
    if str(st.get("dimension") or "overworld") != dimension:
        raise Replan("矿井不在当前维度")
    # An alternate camp mouth is an approach target, not a replacement for the primary record.
    shaft = (resolve_shaft_entry(ex, state, dimension=dimension, max_camp_dist=max_dist)
             if alternate_entry is None else {
                 "entry": list(alternate_entry), "lowest_pos": list(alternate_entry), "lowest_y": alternate_entry[1],
                 "heading": CARDINALS[0], "branch_index": {},
             })
    entry = block_cell(shaft["entry"])
    low = block_cell(shaft["lowest_pos"])
    saved = saved_shaft_route(shaft)
    route = saved or _recent_shaft_route(state, entry, low, target_y)
    limit = _shaft_route_limit(saved, target_y) if saved else len(route)
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def settled(status: dict) -> dict:
        if not _same_descent_context(ex, state, scope, epoch):
            raise Replan("主井下探期间角色状态变化或安全抢占")
        if status.get("on_ground") is False:
            status = settle_local_status(ex, state)
            if not _same_descent_context(ex, state, scope, epoch):
                raise Replan("主井下探期间角色状态变化或安全抢占")
        if travel_guard is not None:
            travel_guard(status)
        return status

    def check_approach(status):
        if status.get("on_ground") is False:
            landed = settled(status)
            if not _grounded_dry(landed) or block_cell(landed["pos"]) != block_cell(status["pos"]):
                raise Replan("接近矿井后未确认在原脚格干燥落地")
            card_hit("C-1339", "接近矿井短等原脚格干燥落地，再继续下井")
        else:
            travel_guard(status)
        return False

    reached = check_approach if travel_guard is not None else None

    if saved or travel_guard is not None:
        st = settled(st)
        if not st.get("pos"):
            raise Replan("主井下探未确认当前位置")
        cur = block_cell(st["pos"])
    on_saved_route = bool(saved)
    idx = next((i for i, cell in enumerate(route) if cell == cur and (on_saved_route or i > 0)), -1)
    if idx < 0:
        if cur == low and cur[1] < entry[1]:
            return shaft
        if math.dist(cur, entry) > max_dist:
            return shaft
        if cur != route[0] and shaft_entry_cooling(state, entry, dimension=dimension):
            card_hit("C-463", "共享下井路线在冷却期内跳过已知不可达井口")
            raise NavRouteBlocked(f"矿井入口暂不可达: {entry}", waypoint=entry)
        x, _, z = route[0]
        rng = 0 if limit > 1 else 2
        if (limit > 1 and dimension == "overworld" and _grounded_dry(st)
                and math.hypot(st["pos"][0] - x - 0.5, st["pos"][2] - z - 0.5) > 3.0
                and has_open_mine_ceiling(ex, cur)):
            rng = 1
            card_hit("C-809", "远处露天井口先用 range=1 接近")
        try:
            st = yield from move_segmented(ex, state, route[0], rng=rng, reached=reached)
            if rng == 1:
                st = settled(st)
                if not _grounded_dry(st):
                    raise NavRouteBlocked(f"矿井入口附近未确认干燥落脚: {entry}", waypoint=entry)
                # A loose approach may stop in the next column; do not descend from there.
                if block_cell(st["pos"]) != route[0]:
                    st = yield from move_segmented(ex, state, route[0], rng=0, max_hops=1, shore_on_wet=False,
                                                   reached=reached)
        except NavRouteBlocked:
            if _same_descent_context(ex, state, scope, epoch):
                cool_shaft_entry(state, entry, dimension=dimension)
            card_hit("C-339", "井口未到达，向调用方报告入口路线失败而非井内交接")
            raise
        if saved or travel_guard is not None:
            st = settled(st)
        if ((not saved or iron_reentry_stance_safe(st)) and st.get("pos") and block_cell(st["pos"]) == route[0]
                and _same_descent_context(ex, state, scope, epoch)):
            memo = memo_for(state)
            memo.forget_seen(_ENTRY_CATEGORY, entry, dimension=dimension)
            memo.forget_seen(_LEGACY_ENTRY_CATEGORY, entry, dimension=dimension)
        idx = 0
    if before_descent is not None and idx == 0 and limit > 1 and block_cell(st["pos"]) == route[0]:
        yield from before_descent(ex, state, st)
        st = settled(state.st)
    initial_idx = idx
    repair_attempted = False
    try:
        while idx + 1 < limit:
            if travel_guard is not None:
                travel_guard(st)
            start = route[idx]
            anchor = route[idx + 1]
            if saved and (not iron_reentry_stance_safe(st) or block_cell(st["pos"]) != start):
                raise NavRouteBlocked(f"持久化矿梯到 {anchor} 未确认干燥落脚", waypoint=anchor)
            direction = tuple(b - a for a, b in zip(start, route[idx + 1]))
            pos = st["pos"]
            end = idx + 1
            while end < limit:
                wp = route[end]
                point = (wp[0] + 0.5, wp[1], wp[2] + 0.5)
                if (math.dist(pos, point) > 8 or abs(pos[1] - point[1]) > 6
                        or tuple(b - a for a, b in zip(route[end - 1], wp)) != direction):
                    break
                end += 1
            if end == idx + 1:
                break
            anchor = route[end - 1]
            if saved:
                try:
                    dry_group = (not is_hop_cluster_blocked(state, anchor, dimension=dimension)
                                 and not fire_landing_blocked(ex, state, anchor, dimension)
                                 and _dry_reentry_cells(ex, start, route[idx + 1:end]))
                    if not _same_descent_context(ex, state, scope, epoch):
                        raise Replan("主井阶梯复核期间角色状态变化或安全抢占")
                    if not dry_group:
                        raise NavRouteBlocked(f"持久化矿梯到 {anchor} 未确认干燥落脚", waypoint=anchor)
                    x, y, z = anchor
                    point = (x + 0.5, y, z + 0.5)
                    # Only send the revalidated anchor; an adaptive hop could leave this staircase.
                    st = yield from _move_hop(ex, state, st, point, dest=point, rng=0, timeout=12.0,
                                             reason="saved_shaft_route")
                    st = settled(st)
                    if not iron_reentry_stance_safe(st) or block_cell(st["pos"]) != anchor:
                        raise NavRouteBlocked(f"持久化矿梯未确认到达 {anchor}", waypoint=anchor)
                except NavRouteBlocked:
                    if repair_attempted or idx >= 6:
                        raise
                    repair_attempted = True
                    repaired = yield from _repair_shaft_entry(ex, state, route, idx, limit, settled, dimension)
                    if repaired is None:
                        raise
                    idx, st = repaired
                    continue
            else:
                st = yield from move_segmented(ex, state, anchor, max_hop=8.0, rng=0, reached=reached)
            idx = end - 1
    except NavRouteBlocked as err:
        yield rec("shaft_nav_fallback", pos=list(anchor), error_code=failure(err)[0])
    if saved and idx > initial_idx and _same_descent_context(ex, state, scope, epoch):
        if initial_idx == 0:
            record_mine_trail(
                state, [(x + 0.5, float(y), z + 0.5) for x, y, z in route[:idx + 1]],
                scope=scope, dry_descent=True, surface_entry=True,
            )
        card_hit("C-463", "分段重验并走通检查点保存的主井阶梯")
        memo_for(state).touch_mine_segment(entry, dimension=dimension)
    return shaft


def find_water_cells(ex: Executor, pos: Sequence[int]) -> list[list[int]]:
    """检查给定脚底基准坐标列 `dy in (-1, 0, 1, 2, 3)` 内的含水方块。"""
    x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
    cells = [(x, y + dy, z) for dy in (-1, 0, 1, 2, 3)]
    blocks = mining_blocks(ex, cells)
    return [list(c) for c in cells if matches_fluid(blocks.get(c), WATER_BLOCKS)]


def column_has_water(ex: Executor, pos: Sequence[int]) -> bool:
    """判断给定列 `dy in (-1..3)` 是否含水或含水方块。"""
    return bool(find_water_cells(ex, pos))


def find_natural_cave_breach_cells(
    ex: Executor,
    target_cells: Sequence[Sequence[int]],
    *,
    known_air: Collection[Sequence[int]] = (),
    player_cell: Sequence[int] | None = None,
    check_enclosed_air: bool = True,
    snapshot: Mapping[Cell, dict] | None = None,
) -> list[Cell]:
    """探测目标格组 6 邻面是否接触 MC 自然矿洞（`cave_air` 或封闭地下岩层中 >=2 格连通空气）。"""
    targets: list[Cell] = []
    seen_t: set[Cell] = set()
    for raw in target_cells:
        c = (int(raw[0]), int(raw[1]), int(raw[2]))
        if c not in seen_t:
            seen_t.add(c)
            targets.append(c)
    if not targets:
        return []

    known: set[Cell] = {(int(c[0]), int(c[1]), int(c[2])) for c in known_air} | seen_t
    neighbors: list[Cell] = []
    seen_nb: set[Cell] = set()
    for tx, ty, tz in targets:
        for dx, dy, dz in _FACES:
            nb = (tx + dx, ty + dy, tz + dz)
            if nb not in known and nb not in seen_nb:
                seen_nb.add(nb)
                neighbors.append(nb)
    if not neighbors:
        return []

    probe_cells: list[Cell] = list(neighbors)
    pcell: Cell | None = None
    ceiling_c: Cell | None = None
    roof_c: Cell | None = None
    wall_cells: list[Cell] = []
    if check_enclosed_air and player_cell is not None:
        px, py, pz = int(player_cell[0]), int(player_cell[1]), int(player_cell[2])
        pcell = (px, py, pz)
        ceiling_c = (px, py + 2, pz)
        roof_c = (px, py + 3, pz)
        wall_cells = [
            c for c in ((px + 1, py + 1, pz), (px - 1, py + 1, pz), (px, py + 1, pz + 1), (px, py + 1, pz - 1))
            if c not in known
        ]
        for c in (ceiling_c, roof_c, *wall_cells):
            if c not in seen_nb:
                probe_cells.append(c)

    enclosure = {ceiling_c, roof_c, *wall_cells}
    if snapshot is None:
        names = mining_names(ex, probe_cells, opaque=seen_nb - enclosure, max_age_s=MINING_PROBE_MAX_AGE_S)
    else:
        retained = {c: snapshot[c] for c in probe_cells if snapshot.get(c)}
        extra = section_mining_blocks(ex, (c for c in probe_cells if c not in retained),
                                      need_props=False, opaque=seen_nb - enclosure, max_age_s=MINING_PROBE_MAX_AGE_S)
        extra.update(retained)
        names = mining_names(ex, probe_cells, snapshot=extra, max_age_s=MINING_PROBE_MAX_AGE_S)
    breaches: list[Cell] = []
    breach_set: set[Cell] = set()
    air_candidates: list[Cell] = []

    for nb in neighbors:
        bname = names.get(nb)
        if bname in _NATURAL_CAVE_AIR:
            breaches.append(nb)
            breach_set.add(nb)
        elif bname == "air":
            air_candidates.append(nb)

    if check_enclosed_air and pcell is not None and air_candidates:
        assert ceiling_c is not None and roof_c is not None
        ceil_solid = names.get(ceiling_c) in _SOLID_ENCLOSURE
        roof_solid = names.get(roof_c) in _SOLID_ENCLOSURE
        has_overhead = ceil_solid or roof_solid
        solid_walls = sum(
            1 for wc in wall_cells
            if names.get(wc) in _SOLID_ENCLOSURE
        )
        enclosure_count = (1 if has_overhead else 0) + solid_walls
        if has_overhead and enclosure_count >= 2:
            outward_cells: list[Cell] = []
            seen_out: set[Cell] = set()
            for nx, ny, nz in air_candidates:
                for dx, dy, dz in _FACES:
                    nb2 = (nx + dx, ny + dy, nz + dz)
                    if nb2 not in known and nb2 not in names and nb2 not in seen_out:
                        seen_out.add(nb2)
                        outward_cells.append(nb2)
            if outward_cells:
                names.update(mining_names(ex, outward_cells, opaque=seen_out, max_age_s=MINING_PROBE_MAX_AGE_S))
            for nb in air_candidates:
                if nb in breach_set:
                    continue
                nx, ny, nz = nb
                if any(
                    nb2 not in known and names.get(nb2) in {"air", "cave_air"}
                    for dx, dy, dz in _FACES
                    for nb2 in ((nx + dx, ny + dy, nz + dz),)
                ):
                    breaches.append(nb)
                    breach_set.add(nb)

    return breaches


def column_touches_natural_cave(
    ex: Executor,
    target_cells: Sequence[int] | Sequence[Sequence[int]],
    *,
    known_air: Collection[Sequence[int]] = (),
    player_cell: Sequence[int] | None = None,
    prev_cell: Sequence[int] | None = None,
    snapshot: Mapping[Cell, dict] | None = None,
) -> bool:
    """判断目标格组或单格落点列 `(x, y..y+2, z)` 是否紧邻自然矿洞/裂谷。"""
    if (
        isinstance(target_cells, Sequence)
        and len(target_cells) == 3
        and all(isinstance(v, int) and not isinstance(v, bool) for v in target_cells)
    ):
        tx, ty, tz = int(target_cells[0]), int(target_cells[1]), int(target_cells[2])
        cells: list[Cell] = [(tx, ty, tz), (tx, ty + 1, tz), (tx, ty + 2, tz)]
    else:
        cells = [(int(c[0]), int(c[1]), int(c[2])) for c in target_cells]
    eff_player = player_cell if player_cell is not None else prev_cell
    eff_known: list[Sequence[int]] = list(known_air)
    if prev_cell is not None:
        px, py, pz = int(prev_cell[0]), int(prev_cell[1]), int(prev_cell[2])
        eff_known.extend(((px, py, pz), (px, py + 1, pz), (px, py + 2, pz)))
    return bool(find_natural_cave_breach_cells(
        ex, cells, known_air=eff_known, player_cell=eff_player, snapshot=snapshot,
    ))


def _choose_plug_block(first: Any, state: State | None = None) -> str | None:
    if state is None:
        st_obj = first
    else:
        st_obj = state
        if getattr(first, "client", None) is not None:
            st_obj.refresh_inventory(first.client)
    for item in ("cobblestone", "cobbled_deepslate", "dirt", "stone", "netherrack"):
        if st_obj.count(item) >= 1:
            return item
    try:
        cand = pick_placeable(st_obj)
    except Replan:
        return None
    return cand if cand not in _GRAVITY_OR_UTILITY_BLOCKS else None


def plug_cave_breach(
    ex: Executor,
    state: State,
    dug_cell: Sequence[int],
    *,
    known_air: Collection[Sequence[int]] = (),
    player_cell: Sequence[int] | None = None,
) -> Generator[dict, None, bool]:
    """挖掘后检测是否打穿自然矿洞；若打穿且可达安全不挡身，立即用非重力实心方块封堵。"""
    cell = (int(dug_cell[0]), int(dug_cell[1]), int(dug_cell[2]))
    st, cur = _cur_cell(ex, state)
    if st.get("alive") is False:
        return False
    pcell = (int(player_cell[0]), int(player_cell[1]), int(player_cell[2])) if player_cell is not None else cur
    if not find_natural_cave_breach_cells(ex, [cell], known_air=known_air, player_cell=pcell):
        return False
    if mining_name(ex, cell, force=True, strict=True, snapshot={}) not in AIR:
        return False
    if cell in (cur, (cur[0], cur[1] + 1, cur[2])):
        return False
    stance = st if st.get("pos") is not None else state.pos
    if eye_to_block_dist(stance, cell) > DIG_EYE_REACH:
        return False
    plug_blk = _choose_plug_block(ex, state)
    if plug_blk is None:
        return False
    dim = str(st.get("dimension") or "overworld")
    try:
        with track_local_mutation(ex, state, cell, kind="place", dimension=dim):
            res = ex.place(plug_blk, pos=list(cell), stop_on=("death",))
    except Replan as err:
        if _is_preemption(err):
            raise
        yield rec("place", item=plug_blk, pos=list(cell), reason="plug_cave_breach", error_code=failure(err)[0])
        return False
    yield rec("place", res, item=plug_blk, pos=list(cell), reason="plug_cave_breach")
    state.refresh_inventory(ex.client)
    return True


def _horizontal_cells(cell: Cell) -> tuple[list[Cell], list[Cell]]:
    x, y, z = cell
    column = [(x, y + dy, z) for dy in (-1, 0, 1, 2)]
    neighbors = [(x + dx, by + dy, z + dz) for by in (y, y + 1) for dx, dy, dz in _FACES]
    return column, neighbors


def safe_horizontal_cell(
    ex: Executor,
    cell: Sequence[int],
    *,
    solid: frozenset[str] = SOLID_SUPPORT,
    avoid_caves: bool = False,
    known_air: Collection[Sequence[int]] = (),
    player_cell: Sequence[int] | None = None,
    force: bool = False,
    require_observed: bool = False,
    snapshot: Mapping[Cell, dict] | None = None,
    max_age_s: float | None = None,
    allowed_fluids: Collection[Cell] = (),
) -> bool:
    """校验水平步进；仅允许指定的静止岩浆源出现在列外邻格。"""
    column, neighbors = _horizontal_cells((int(cell[0]), int(cell[1]), int(cell[2])))
    floor_c, body0, body1, roof_c = column
    blocks = mining_blocks(ex, [*column, *neighbors], force=force, snapshot=snapshot, max_age_s=max_age_s)
    allow = AIR | solid
    ok = (
        bare((blocks.get(floor_c) or {}).get("name")) in solid
        and all(bare((blocks.get(c) or {}).get("name")) in allow for c in (body0, body1, roof_c))
        and not any(matches_fluid(block := blocks.get(c)) and not (
            c not in column and _allowed_lava_source(ex, c, block, allowed_fluids)
        ) for c in neighbors)
        and (not require_observed or all((blocks.get(c) or {}).get("name") for c in neighbors))
    )
    if ok and avoid_caves:
        if find_natural_cave_breach_cells(
            ex, [body0, body1], known_air=known_air, player_cell=player_cell,
            snapshot=blocks if has_mining_view(ex) else None,
        ):
            return False
    return ok


def _open_corridor_prefix(
    ex: Executor, origin: Cell, direction: tuple[int, int], limit: int, *,
    dimension: str, solid: frozenset[str], targets: set[str], ignored_targets: set[Cell],
    visited: set[tuple[int, int]],
) -> list[Cell]:
    """Prove a narrow dry tunnel from names alone; unobserved or open side faces end the proof."""
    x, y, z = origin
    dx, dz = direction
    # Don't fetch the rest of the corridor for a solid digging face.
    ahead = ((x + dx, y, z + dz), (x + dx, y + 1, z + dz))
    peek = section_mining_blocks(
        ex, ahead, dimension=dimension, need_props=False, max_age_s=MINING_PROBE_MAX_AGE_S,
    )
    if any(bare(peek.get(cell, {}).get("name")) != "air" for cell in ahead):
        return []
    axis = [(x + dx * i, y, z + dz * i) for i in range(1, limit + 2)]
    probes = {cell for foot in axis[:-1] for cells in _horizontal_cells(foot) for cell in cells}
    blocks = section_mining_blocks(
        ex, probes, dimension=dimension, need_props=False, max_age_s=MINING_PROBE_MAX_AGE_S,
    )
    names = {cell: bare(block.get("name")) for cell, block in blocks.items()}
    walls = (solid | _SOLID_ENCLOSURE) - NAV_STATE_BLOCKS
    prefix: list[Cell] = []
    for foot, front in pairwise(axis):
        fx, _, fz = foot
        head = (fx, y + 1, fz)
        if (fx, fz) in visited or names.get(foot) != "air" or names.get(head) != "air":
            break
        floor = (fx, y - 1, fz)
        shell = [(fx, y + 2, fz), *(
            (fx + sign * dz, by, fz - sign * dx) for sign in (-1, 1) for by in (y, y + 1)
        )]
        if (names.get(floor) not in solid or names[floor] in NAV_STATE_BLOCKS
                or any(names.get(cell) not in walls for cell in shell)
                or any(name != "air" and name not in walls
                       for name in (names.get(front), names.get((front[0], y + 1, front[2]))))):
            break
        # A target that is also the floor must be inspected from the preceding cell.
        if names[floor] in targets and floor not in ignored_targets:
            break
        prefix.append(foot)
        # Stop alongside the first visible ore face, even outside the current /find_blocks
        # radius. The landing scan can then apply stance-dependent skip_target rules.
        if any(names[cell] in targets and cell not in ignored_targets for cell in shell):
            break
    return prefix


def _cut_reachable(ex: Executor, status: Mapping[str, Any], cell: Cell) -> bool:
    if not has_mining_view(ex):
        return can_reach_block(ex, status, cell, reject_waterlogged=True)
    if eye_to_block_dist(status, cell) > DIG_EYE_REACH:
        return False
    ray = (c for c in voxel_line_cells(eye_pos(status), block_center(cell)) if c != cell)
    evidence = section_mining_blocks(ex, ray)
    return can_reach_block(ex, status, cell, reject_waterlogged=True, cache=evidence)


def horizontal_step(
    ex: Executor, state: State, target_cell: Sequence[int], *,
    allowed_picks: frozenset[str] = STONE_OR_BETTER_PICKS, solid: frozenset[str] = SOLID_SUPPORT,
    avoid_caves: bool = True, plug_caves: bool = True, known_air: Collection[Sequence[int]] = (),
    before_dig: BeforeMiningDig | None = None, protected: Collection[Cell] = (),
    before_action: Callable[[dict, Cell | None], None] | None = None,
    spare_pick_reserved: Collection[tuple[int, int]] | None = None,
    dig_resync_stances: set[Cell] | None = None,
    collect_ores: bool = True,
    allowed_fluids: Collection[Cell] = (),
    covered_origin: bool = False,
) -> Generator[dict, None, list[float]]:
    """Cut one adjacent horizontal cell; guarded cuts cannot seal or collect.

    before_action(status, cell) runs just before a cut; cell is None before moving.
    Guarded route cuts require observed faces. Other cuts may disable ore pickup to keep
    the gateway from moving the bot before the verified step into the cleared tread.
    Unguarded cuts can replenish a cheap pick while preserving the supplied travel columns.
    """
    if len(target_cell) != 3:
        raise Replan("水平掘进目标需要三维整数坐标")
    x, y, z = int(target_cell[0]), int(target_cell[1]), int(target_cell[2])
    start, (cx, cy, cz) = _cur_cell(ex, state)
    if start.get("alive") is False:
        raise Replan("水平掘进开工前角色未存活")
    if y != cy or abs(x - cx) + abs(z - cz) != 1:
        raise MineStepUnsafe("stance", "水平掘进落点须与当前站位同高且曼哈顿距离为 1")
    if start.get("nearest_hostile"):
        from .mine_spider import defend_during_mining

        start = yield from defend_during_mining(ex, state, start)
    known_air_set: set[Cell] = {(int(c[0]), int(c[1]), int(c[2])) for c in known_air} | {(cx, cy, cz), (cx, cy + 1, cz)}
    if not safe_horizontal_cell(
        ex, (x, y, z), solid=solid, avoid_caves=avoid_caves, known_air=known_air_set, player_cell=(cx, cy, cz),
        require_observed=before_action is not None, allowed_fluids=allowed_fluids,
    ):
        raise MineStepUnsafe("cut", "水平掘进目标格存在流体/自然矿洞或缺少支撑/净空")

    dim = str(start.get("dimension") or "overworld")
    origin = (cx, cy, cz)
    landing = (x, y, z)
    cuts = ((x, y + 1, z), landing)
    recoverable = dig_resync_stances is not None and before_action is None
    scope, connection, epoch = state.world_scope(), state.connection_epoch, ex._preempt_epoch
    spare_attempted = False

    def require_uninterrupted() -> None:
        if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
            raise Replan("interrupted: 支道被安全抢占，停止开凿")
        if state.get_recent_hurt():
            raise Replan("支道作业近期受伤，停止开凿")

    def require_guarded_stance(status: dict, here: Cell, expected: Cell) -> None:
        require_uninterrupted()
        if here != expected or not _same_world(start, status) or state.world_scope() != scope:
            raise Replan("支道站位、维度或存活状态变化，停止开凿")
        if not _grounded_dry(status):
            raise Replan("支道未确认干燥落地，停止开凿")
        safe_footing = covered_work_footing(ex, here) if covered_origin and here == origin else dry_footing(ex, here, solid)
        if not safe_footing:
            raise Replan("支道脚下支撑或净空变化，停止开凿")
        raw = status.get("nearest_hostile")
        dist = raw.get("dist") if isinstance(raw, dict) else None
        if _move_coordinate(dist) and 0 <= dist < 8.0:
            hostile = safety_proximity_hostile(state, status)
            distance = hostile.get("dist")
            if _move_coordinate(distance) and 0 <= distance < 8.0:
                mob = _trip_hostile_position(status, hostile, state, ex.client)
                if mob is not None and abs(mob[1] - status["pos"][1]) < 4.0 and ray_clear_to_point(
                    ex, eye_pos(status), (mob[0], mob[1] + 0.8, mob[2]),
                ):
                    raise Replan("支道有直通近敌，停止开凿")
            require_uninterrupted()
            card_hit("C-720", "近敌距离小于八格但未确认直通，不因裸距离中断支道")

    if before_dig is not None:
        require_guarded_stance(start, origin, origin)
        state.refresh_inventory(ex.client)
        names = section_mining_blocks(ex, cuts, dimension=dim, need_props=False)
        for cell in cuts:
            name = mining_name(ex, cell, dimension=dim, strict=True, snapshot=names)
            if name not in AIR:
                if cell in protected:
                    raise MineStepUnsafe("cut", "水平掘进禁止开凿已记录的矿道支撑")
                _cut_allowed_picks(state, name, cell, allowed_picks, start)
    for cell in cuts:
        tpos = list(cell)
        name = mining_name(ex, cell, dimension=dim, strict=True)
        if name in AIR:
            known_air_set.add(cell)
            continue
        picks = allowed_picks
        if before_dig is not None:
            st, here = _cur_cell(ex, state)
            require_guarded_stance(st, here, origin)
            if (cell in protected or name not in solid
                    or not _cut_reachable(ex, st, cell)):
                raise MineStepUnsafe("cut", "支道开凿目标或视线不安全")
            if (yield from before_dig(cell)) is False:
                card_hit("C-237", "保留返程耐久，停止开凿支道")
                raise MineStepUnsafe("budget", "支道余量不足，停止开凿")
            st, here = _cur_cell(ex, state)
            require_guarded_stance(st, here, origin)
            state.refresh_inventory(ex.client)
            picks = _cut_allowed_picks(state, name, cell, allowed_picks, st)
        tool, receipt_pick = yield from _prepare_cut_pick(ex, state, name, picks, guarded=before_dig is not None)
        cur_st, cur_c = _cur_cell(ex, state)
        if (before_dig is None and spare_pick_reserved is not None and not spare_attempted
                and cur_c == origin and _grounded_dry(cur_st) and name in CONSERVATION_BLOCKS
                and low_conservation_pick_budget(state, picks)):
            spare_attempted = True
            yield from restock_conservation_pick(
                ex, state, reserved_columns={*spare_pick_reserved, (cx, cz), (x, z), (2 * cx - x, 2 * cz - z)},
            )
            cur_st, cur_c = _cur_cell(ex, state)
            if cur_c != origin:
                cur_st = yield from restore_spare_pick_stance(
                    ex, state, cur_st, origin, scope=scope, connection=connection, epoch=epoch, phase="支道补镐",
                )
                cur_c = block_cell(cur_st.get("pos") or state.pos)
            if cur_c != origin or not _same_descent_context(ex, state, scope, epoch) or not _grounded_dry(cur_st):
                raise Replan("支道补镐后站位变化或被抢占")
            tool, receipt_pick = yield from _prepare_cut_pick(ex, state, name, picks, guarded=False)
            cur_st, cur_c = _cur_cell(ex, state)
        if before_dig is not None:
            require_guarded_stance(cur_st, cur_c, origin)
        if (
            cur_c != (cx, cy, cz)
            or not _same_world(start, cur_st)
            or not safe_horizontal_cell(
                ex, (x, y, z), solid=solid, avoid_caves=avoid_caves, known_air=known_air_set, player_cell=(cx, cy, cz),
                max_age_s=MINING_PROBE_MAX_AGE_S, require_observed=before_action is not None,
                allowed_fluids=allowed_fluids,
            )
        ):
            raise MineStepUnsafe("cut" if cur_c == (cx, cy, cz) else "stance", "水平掘进站位或承重变化，停止挖掘")
        if has_mining_view(ex):
            card_hit("C-532", "开凿支道前按短窗复核承重、洞口与净空")
        if before_dig is None:
            actual = mining_name(ex, cell, dimension=dim, strict=True)
        else:
            # Validate the actual hand's harvest permission, not the section's inferred capability.
            block = get_block_snapshot(ex.client, tpos, force=True, dimension=dim)
            actual = bare(block.get("name"))
        if actual in AIR:
            known_air_set.add(cell)
            continue
        if before_dig is None and tool is not None and actual != name:
            raise MineStepUnsafe("cut", "支道开凿目标变化，停止使用指定镐")
        if actual not in solid:
            raise MineStepUnsafe("cut", f"水平掘进目标方块 {actual} 非安全岩体")
        if before_dig is not None:
            if actual != name:
                _cut_allowed_picks(state, actual, cell, allowed_picks, cur_st)
                raise MineStepUnsafe("cut", "支道开凿目标变化，停止挖掘")
            if block.get("diggable") is False or not _cut_reachable(ex, cur_st, cell):
                raise MineStepUnsafe("cut", "支道目标不可开凿或视线变化")
            _require_mining_pick(ex, state, cur_st, picks, receipt_pick)
            if block.get("harvest_tool_ok") is False:
                raise MiningToolUnavailable(f"支道开凿前手持镐无法采掘 {actual}")
            require_uninterrupted()
        if before_action is not None:
            before_action(cur_st, cell)
        collect = actual.endswith("_ore") and before_action is None
        if collect and not collect_ores:
            collect = False
            card_hit("C-1150", "绕洞开凿矿石时禁用自动追捡，留待核验后迈步")
        guarded_picks = picks if before_dig is not None else None
        code = yield from _dig_and_record(
            ex, state, tpos, collect=collect, dim=dim, tool=tool, guarded_picks=guarded_picks,
            stop_on=("hurt", "death") if before_action is not None else (), recoverable=recoverable,
        )
        if code == "dig_unconfirmed" and recoverable:
            assert dig_resync_stances is not None

            def recovery_stance() -> dict:
                st, here = _cur_cell(ex, state)
                require_guarded_stance(st, here, origin)
                if not st.get("ready") or state.in_safe_mode:
                    raise Replan("支道补挖前角色未就绪或处于安全冷却")
                return st

            recovery_stance()
            block = observe_block(ex, cell, force=True)
            observed = _dry_name(block)
            if observed in _CLEAR_AIR:
                card_hit("C-606", "探铁支道复查确认目标已清空，不补挖")
                code = None
            elif (observed == actual and block.get("diggable") is not False
                  and origin not in dig_resync_stances):
                home = [cx + 0.5, float(cy), cz + 0.5]
                dig_resync_stances.add(origin)
                card_hit("C-606", "探铁支道目标仍在，补挖前回原脚格中心")
                yield from recenter_for_dig(ex, home)
                st = recovery_stance()
                if math.dist(st["pos"], home) > 0.15:
                    raise Replan("支道回中未确认安全落点")
                if before_dig is not None:
                    if (yield from before_dig(cell)) is False:
                        raise MineStepUnsafe("budget", "支道余量不足，停止补挖")
                    st = recovery_stance()
                if safe_horizontal_cell(ex, landing, solid=solid, avoid_caves=avoid_caves,
                                        known_air=known_air_set, player_cell=origin, force=True,
                                        allowed_fluids=allowed_fluids):
                    block = observe_block(ex, cell, force=True)
                    observed = _dry_name(block)
                    if observed in _CLEAR_AIR:
                        code = None
                    elif (observed == actual and block.get("diggable") is not False
                          and _cut_reachable(ex, st, cell)):
                        _require_mining_pick(ex, state, st, picks, receipt_pick)
                        if block.get("harvest_tool_ok") is False:
                            raise MiningToolUnavailable(f"支道补挖前手持镐无法采掘 {actual}")
                        require_uninterrupted()
                        code = yield from _dig_and_record(
                            ex, state, tpos, collect=collect, dim=dim, tool=tool,
                            guarded_picks=guarded_picks, recoverable=True,
                        )
                        recovery_stance()
        if before_dig is not None:
            require_guarded_stance(*_cur_cell(ex, state), origin)
        if code is not None or mining_name(ex, cell, dimension=dim, force=True, strict=True, snapshot={}) not in AIR:
            raise MineStepUnsafe("cut", f"水平掘进开凿 {tpos} 失败或方块未清除")
        if before_dig is not None:
            if (category := ore_category(actual)) is not None:
                memo_for(state).mark_depleted(cell, dimension=dim, category=category)
            card_hit("C-237", "为返程保留耐久后开凿支道")
        elif plug_caves and (yield from plug_cave_breach(ex, state, tpos, known_air=known_air_set, player_cell=origin)):
            raise MineStepUnsafe("cut", "挖穿自然矿道已立即封堵，转向避开")
        known_air_set.add(cell)

    if not safe_horizontal_cell(
        ex, landing, solid=solid, avoid_caves=avoid_caves, known_air=known_air_set,
        player_cell=origin, max_age_s=MINING_PROBE_MAX_AGE_S, require_observed=before_action is not None,
        allowed_fluids=allowed_fluids,
    ):
        raise MineStepUnsafe("move", "水平掘进移动前净空或支撑变化")
    cleared = section_mining_blocks(ex, cuts, dimension=dim, need_props=False, max_age_s=MINING_PROBE_MAX_AGE_S)
    if any(mining_name(ex, cell, dimension=dim, strict=True, snapshot=cleared) not in AIR for cell in cuts):
        raise MineStepUnsafe("move", "水平掘进移动前净空或支撑变化")
    dest = [x + 0.5, float(y), z + 0.5]
    cur_st, cur_c = _cur_cell(ex, state)
    if before_dig is not None:
        require_guarded_stance(cur_st, cur_c, origin)
        if not dry_footing(ex, landing, solid):
            raise MineStepUnsafe("move", "水平掘进移步前未确认干燥支撑和净空")
        require_uninterrupted()
    elif cur_c == landing and _same_world(start, cur_st) and cur_st.get("on_ground") is True:
        return dest
    # API §4.1: range=1 can succeed from the adjacent cell without entering the tunnel.
    card_hit("C-336", "水平掘进以 range=0 步入目标格")
    if before_action is not None:
        before_action(cur_st, None)
    try:
        if before_action is not None:
            res = ex.move_to(pos=dest, rng=0, timeout=15.0, retries=0, stop_on=("hurt", "death"))
        else:
            res = _bounded_move_to(ex, dest, rng=0, timeout=15.0)
    except (Replan, ApiError) as exc:
        # §9.2-1：失败的移动也算一次阻塞动作，先交还一次再抛，免得调用方接着发下一个动作（12-05 赛后）
        yield rec("move_to", pos=dest, error_code=failure(exc)[0])
        raise
    yield rec("move_to", res, pos=dest)
    if before_action is not None and res.get("interrupted_by"):
        card_hit("C-1636", "短巷移步被受伤或死亡打断，停止推进")
        raise Replan("interrupted: 水平短巷步进被中断")
    after, after_c = _cur_cell(ex, state)
    if before_dig is not None:
        if res.get("interrupted_by") or res.get("dimension_changed"):
            raise Replan("interrupted: 支道步进被中断或切换维度")
        require_guarded_stance(after, after_c, landing)
    if after_c != (x, y, z) or not _same_world(start, after) or res.get("dimension_changed"):
        raise MineStepUnsafe("move", f"水平掘进未确认到达目标格 {(x, y, z)}")
    return dest

def _detour_check(
    ex: Executor, nx: int, ny: int, nz: int, heading: tuple[int, int], perp: tuple[int, int],
    *, solid: frozenset[str], include_perp_horiz: bool,
) -> tuple[bool, tuple[int, int]] | None:
    columns = [(d, [nx + d[0], ny - 1, nz + d[1]]) for d in (heading, perp)]
    horizontal = [(d, (nx + d[0], ny, nz + d[1]))
                  for d in ((heading, perp) if include_perp_horiz else (heading,))]
    blocks = None
    if has_mining_view(ex):
        cells = [c for _, pos in columns for c in _mine_column_cells(pos)]
        cells.extend(c for _, pos in horizontal for part in _horizontal_cells(pos) for c in part)
        blocks = section_mining_blocks(ex, cells)
    for d, pos in columns:
        if (safe_mine_column(ex, pos, solid=solid) if blocks is None
                else safe_mine_column(ex, pos, solid=solid, blocks=blocks)):
            return True, d
    for d, pos in horizontal:
        if (safe_horizontal_cell(ex, pos, solid=solid) if blocks is None
                else safe_horizontal_cell(ex, pos, solid=solid, snapshot=blocks)):
            return True, d
    return None


def _lava_plug_isolated(ex: Executor, status: Mapping[str, Any], origin: Cell, cell: Cell) -> bool:
    # Do not cover lava below the player's footprint, even across an intact floor.
    if overlaps_player_aabb(status["pos"], (cell[0], origin[1], cell[2])):
        return False
    # Require two consecutive full, dry blocks on the low line from footing to lava.
    # This barrier is separate from the sightline used to place against the exposed face.
    between = voxel_line_cells(status["pos"], block_center(cell))[1:-1]
    if len(between) < 2:
        return False
    blocks = mining_blocks(ex, between, force=True)
    solids = (bare(blocks[c].get("name")) in _SOLID_ENCLOSURE and not matches_fluid(blocks[c])
              for c in between)
    return any(a and b for a, b in pairwise(solids))


def _descent_plug_footing(ex: Executor, origin: Cell, status: Mapping[str, Any]) -> bool:
    # Same dry support/clearance observations as dry_footing, also allowing partial treads.
    support, feet, head = _footing(ex, origin, force=True)
    partial = ("_stairs", "_slab")
    if head not in _CLEAR_AIR:
        return False
    if feet in _CLEAR_AIR:
        return support in _DESCENT_PLUG_FLOORS or (
            support.endswith(partial) and not support.startswith("waterlogged:")
        )
    return (feet.endswith(partial) and not feet.startswith("waterlogged:")
            and status["pos"][1] > origin[1])


def plug_descent_fluids(
    ex: Executor, state: State, origin: Cell, landing: Cell, *,
    protected: Collection[Cell], max_blocks: int, guard: Callable[[Mapping[str, Any], Cell], bool] | None,
    shaft_clearance: Collection[Cell] = (), allow_scoop: bool = True,
) -> Generator[dict, None, set[str] | None]:
    """Clear liquids in the landing envelope from the current dry tread."""
    scope, epoch = state.world_scope(), ex._preempt_epoch
    cells = _mine_column_cells(landing)
    remaining = max_blocks

    def read_stock():
        state.refresh_inventory(ex.client)
        return sum(state.count(item) for item in _DESCENT_PLUG_BLOCKS)

    def need_props(name):
        # A section name alone cannot distinguish a source from flowing water.
        return name in _PLUG_WATER or WATERLOGGABLE_OR_SNOW_PROPS(name)

    def read_column():
        return mining_blocks(ex, cells, force=True, need_props=need_props)

    def fluid_targets(blocks):
        return {cell: block for cell, block in blocks.items()
                if matches_fluid(block) or bare(block.get("name")) in _DESCENT_WET_PLANTS}

    def skip(why):
        card_hit("C-1011", "堵水放弃原因已记录")
        yield rec("plug_skip", {"why": why, "landing": landing, "targets": len(targets),
                                "stock": stock, "remaining": remaining})

    def current_stance():
        status, here = _cur_cell(ex, state)
        if not _same_descent_context(ex, state, scope, epoch):
            raise Replan("下探封堵期间中断或切换维度")
        if here == origin and _grounded_dry(status) and _descent_plug_footing(ex, origin, status):
            return status
        return None

    def can_place_from(stance, cell):
        return can_reach_block(ex, stance, cell, reach=PLACE_EYE_REACH, passable=AIR | _PLUG_WATER,
                               reject_waterlogged=True)

    def is_source(block):
        return (bare(block.get("name")) in _PLUG_WATER
                and str((block.get("properties") or {}).get("level")) == "0")

    def has_flow(blocks):
        return any(bare(block.get("name")) in _PLUG_WATER and not is_source(block)
                   for block in blocks.values())

    def lava_isolated(stance, blocks):
        return all(_lava_plug_isolated(ex, stance, origin, cell)
                   for cell, block in blocks.items() if bare(block.get("name")) in _PLUG_LAVA)

    def reachable_source(stance):
        for cell, block in targets.items():
            if not is_source(block) or overlaps_player_aabb(stance["pos"], cell):
                continue
            if not can_reach_block(ex, stance, cell, reach=STATION_EYE_REACH,
                                   passable=_CLEAR_AIR, reject_waterlogged=True, face_fallback=False):
                continue
            x, y, z = cell
            # A source on the side of the envelope can touch lava outside the plug scan.
            neighbors = [(x + dx, y + dy, z + dz) for dx, dy, dz in _FACES]
            fringe = [neighbor for neighbor in neighbors if neighbor not in cells]
            extra = mining_blocks(ex, fringe, force=True, need_props=False) if fringe else {}
            if (any(not extra.get(neighbor, {}).get("name") for neighbor in fringe)
                    or not lava_isolated(stance, extra)):
                continue
            if not is_source(mining_block(ex, cell, force=True, need_props=need_props)):
                continue
            if guard is None or guard(stance, cell):
                return cell
        return None

    targets = fluid_targets(read_column())
    if not targets:
        return set()  # The caller still rechecks the entire descent column.
    stock = read_stock()
    empty = state.count("bucket") if allow_scoop and not state.count("water_bucket") else 0
    can_scoop = empty > 0 and any(is_source(block) for block in targets.values())
    if not can_scoop:
        if remaining <= 0:
            return (yield from skip("budget"))
        if not stock:
            return (yield from skip("no_stock"))
    status = current_stance()
    if status is None:
        return (yield from skip("stance"))
    if not lava_isolated(status, targets):
        return (yield from skip("lava_isolation"))

    if (can_scoop and not any(cell in protected or bare(block.get("name")) not in _PLUG_FLUIDS
                             for cell, block in targets.items())
            and (source_cell := reachable_source(status)) is not None):
        if not _same_descent_context(ex, state, scope, epoch):
            raise Replan("下探舀水期间中断或切换维度")
        had_flow = has_flow(targets)
        pos = list(source_cell)
        try:
            with track_local_mutation(ex, state, source_cell, kind="fluid", dimension=scope[0]):
                receipt = ex.interact(pos=pos, item="bucket", stop_on=("hurt", "death"), retries=0)
        except Replan as exc:
            if _is_preemption(exc):
                raise
            yield rec("scoop_water", {"error_code": failure(exc)[0]}, pos=pos, item="bucket")
        else:
            yield rec("scoop_water", receipt, pos=pos, item="bucket")
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan("下探舀水期间中断或切换维度")
        status = current_stance()
        if status is None:
            return (yield from skip("stance"))
        stock = read_stock()  # Executor invalidates inventory on every interact attempt.
        column = read_column()
        after = column.get(source_cell, {})
        targets = fluid_targets(column)
        name = bare(after.get("name"))
        level = (after.get("properties") or {}).get("level")
        if (state.count("water_bucket") == 1 and state.count("bucket") == empty - 1 and name
                and (name not in _PLUG_WATER or (level is not None and not is_source(after)))):
            card_hit("C-1073", "下探遇水源先舀进空桶")
            if has_flow(targets) and not any(is_source(block) for block in targets.values()):
                sleep(0.5)  # Same flow update window as source plugs.
                targets = fluid_targets(read_column())
                status = current_stance()
                if status is None:
                    return (yield from skip("stance"))
            if had_flow and not targets:
                card_hit("C-1073", "舀水后余水退去免堵")
        if not targets:
            return set()
        if not lava_isolated(status, targets):
            return (yield from skip("lava_isolation"))
    if remaining <= 0:
        return (yield from skip("budget"))
    if not stock:
        return (yield from skip("no_stock"))

    plugged = set()
    retry_cell = None
    settle_flow = False
    while targets:
        if any(cell in protected for cell in targets):
            return (yield from skip("protected"))
        if any(bare(block.get("name")) not in _PLUG_FLUIDS for block in targets.values()):
            return (yield from skip("verify"))  # Waterlogged blocks, bubble columns and plants are not plugs.
        sources = [cell for cell, block in targets.items() if is_source(block)]
        if settle_flow and not sources and has_flow(targets):
            # Neighboring flow updates can arrive after the source placement receipt.
            sleep(0.5)
            targets = fluid_targets(read_column())
            settle_flow = False
            status = current_stance()
            if status is None:
                return (yield from skip("stance"))
            continue
        pressure = len(targets) > min(stock, remaining)
        if remaining <= 0 or (pressure and (not stock or not sources)):
            return (yield from skip("budget"))
        cell = retry_cell or max(sources or targets, key=lambda pos: eye_to_block_dist(status, pos))
        liquid = _PLUG_WATER if bare(targets[cell].get("name")) in _PLUG_WATER else _PLUG_LAVA
        kind = "water" if liquid == _PLUG_WATER else "lava"
        observed = mining_block(ex, cell, force=True, need_props=need_props)
        name = bare(observed.get("name"))
        if name not in liquid:
            if not matches_fluid(observed) and name in _CLEAR_AIR | SOLID_SUPPORT:
                del targets[cell]
                retry_cell = None
                continue
            return (yield from skip("verify"))
        source = is_source(observed)
        if cell in sources and not source:
            targets[cell] = observed
            retry_cell = None
            continue
        if guard is not None and not guard(status, cell):
            return (yield from skip("guard"))
        if overlaps_player_aabb(status["pos"], cell):
            return (yield from skip("overlap"))
        if kind == "lava" and not _lava_plug_isolated(ex, status, origin, cell):
            return (yield from skip("lava_isolation"))

        why = "reach"
        if can_place_from(status, cell):
            item = next((item for item in _DESCENT_PLUG_BLOCKS if state.count(item)), None)
            if item is None:
                return (yield from skip("no_item"))
            pos = list(cell)
            remaining -= 1  # An unconfirmed place may still consume a block.
            try:
                with track_local_mutation(ex, state, cell, kind="fluid"):
                    receipt = ex.place(item, pos=pos, stop_on=("hurt", "death"), retries=0)
            except Replan as exc:
                if _is_preemption(exc):
                    raise
                code = failure(exc)[0]
                yield rec("place", pos=pos, item=item, reason=f"plug_{kind}", error_code=code)
                why = ("reach" if code in _PLUG_REACH_MISSES else
                       {"missing_item": "no_item", "blocked_by_self": "overlap",
                        "protected_region": "protected"}.get(code, "verify"))
                if why == "no_item":
                    state.invalidate_inventory()
                stock = read_stock()
            else:
                yield rec("place", receipt, pos=pos, item=item, reason=f"plug_{kind}")
                if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                    raise Replan("下探封堵期间中断或切换维度")
                status, stock = current_stance(), read_stock()
                if status is None:
                    return (yield from skip("stance"))
                if bare(mining_block(ex, cell, force=True).get("name")) != item:
                    return (yield from skip("verify"))
                plugged.add(kind)
                retry_cell = None
                if kind == "water" and cell in shaft_clearance:
                    card_hit("C-1011", "井道旁流入水格放行封堵")
                if source:
                    if pressure:
                        card_hit("C-1011", "堵水独立预算先堵水源")
                    targets = fluid_targets(read_column())
                    settle_flow = True
                else:
                    del targets[cell]
                continue

        if why != "reach" or kind == "lava" or retry_cell is not None or remaining <= 0:
            return (yield from skip(why))
        status = current_stance()
        if status is None:
            return (yield from skip("stance"))
        if guard is not None and not guard(status, cell):
            return (yield from skip("guard"))
        # Preflight a point away from the target but within the same dry tread.
        x, y, z = status["pos"]
        dx, dz = cell[0] - origin[0], cell[2] - origin[2]
        norm = math.hypot(dx, dz) or 1
        point = [min(origin[0] + 0.68, max(origin[0] + 0.32, x - 0.5 * dx / norm)), y,
                 min(origin[2] + 0.68, max(origin[2] + 0.32, z - 0.5 * dz / norm))]
        retry_stance = {"pos": point, "sneaking": status.get("sneaking")}
        if ((x, y, z) == tuple(point) or overlaps_player_aabb(point, cell)
                or not can_place_from(retry_stance, cell)):
            return (yield from skip("reach"))
        retry_cell = cell
        try:
            result = ex.move_to(pos=point, rng=0, timeout=3, retries=0, stop_on=("hurt", "death"))
        except Replan as exc:
            if _is_preemption(exc):
                raise
            yield rec("move_to", pos=point, reason="plug_reach_resync", error_code=failure(exc)[0])
            return (yield from skip("reach"))
        yield rec("move_to", result, pos=point, reason="plug_reach_resync")
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("下探封堵期间中断或切换维度")
        status = current_stance()
        if status is None:
            return (yield from skip("stance"))
    return plugged


def plug_or_detour_water(
    ex: Executor, state: State, origin: Sequence[int], heading: tuple[int, int], *,
    solid: frozenset[str] = SOLID_SUPPORT, allowed_picks: frozenset[str] = STONE_OR_BETTER_PICKS,
    visited: Collection[tuple[int, int]] = (), excluded_cols: Collection[tuple[int, int]] = (),
    plug: bool = True,
    before_action: Callable[[dict, Cell | None], None] | None = None,
) -> Generator[dict, None, tuple[bool, tuple[int, int]]]:
    """遇水先封堵，失败则侧向开凿 1–2 格，避开已走或已封堵的 (x, z) 列。"""
    ox, oy, oz = int(origin[0]), int(origin[1]), int(origin[2])
    dx, dz = int(heading[0]), int(heading[1])
    fwd_col = [ox + dx, oy - 1, oz + dz]
    water_cells = []
    if plug:
        probe = [(ox + dx, oy - 1 + dy, oz + dz) for dy in (0, 1, 2, -1)]
        st = state.refresh_status(ex.client, max_age_s=0) or {}
        dim, stance = str(st.get("dimension") or "overworld"), (st if st.get("pos") is not None else state.pos)
        blocks = mining_blocks(ex, probe, state=state, dimension=dim)
        water_cells = [list(c) for c in probe if matches_fluid(blocks.get(c), WATER_BLOCKS)]
    if water_cells and (blk := _choose_plug_block(ex, state)) is not None:
        for wpos in water_cells:
            if eye_to_block_dist(stance, wpos) > PLACE_EYE_REACH:
                continue
            try:
                with track_local_mutation(ex, state, wpos, kind="fluid", dimension=dim):
                    res = ex.place(blk, pos=wpos)
            except Replan as err:
                if _is_preemption(err):
                    raise
                break
            yield rec("place", res, item=blk, pos=wpos, reason="plug_water")
            state.refresh_inventory(ex.client)
            if safe_mine_column(ex, fwd_col, solid=solid):
                return True, (dx, dz)
            break

    for pdx, pdz in ((-dz, dx), (dz, -dx)):
        nx, ny, nz = ox, oy, oz
        for step_num in (1, 2):
            nxt = (nx + pdx, ny, nz + pdz)
            col = (nxt[0], nxt[2])
            if col in visited or col in excluded_cols:
                card_hit("C-751", "水路水平绕行跳过已访问列或已封洞口列")
                break
            if not safe_horizontal_cell(ex, nxt, solid=solid):
                break
            try:
                yield from horizontal_step(
                    ex, state, nxt, allowed_picks=allowed_picks, solid=solid, before_action=before_action,
                )
            except MineStepUnsafe:
                if step_num == 1 and _cur_cell(ex, state)[1] == (ox, oy, oz):
                    break
                return False, (dx, dz)
            nx, ny, nz = nxt
            if (hit := _detour_check(ex, nx, ny, nz, (dx, dz), (pdx, pdz), solid=solid, include_perp_horiz=(step_num == 2))) is not None:
                return hit
        if _cur_cell(ex, state)[1] != (ox, oy, oz):
            return False, (dx, dz)
    return False, (dx, dz)


def sweep_descent_side_ores(
    ex: Executor, state: State, *, origin: Cell, protected: Collection[Cell],
    target_ores: Collection[str], eligible_ores: Collection[str], allowed_picks: Collection[str],
    min_high_uses: int, blocks: Sequence[Mapping[str, Any]] | None = None,
    before_dig: BeforeMiningDig | None = None, skip_ore: Callable[[Cell], bool] | None = None,
    previous_tread: Cell | None = None,
    dig_guard: Callable[[Cell, str], bool] | None = None,
    approach_ores: Collection[str] = (),
) -> Generator[dict, None, int]:
    """Sweep selected ores by dry detour; keep other digs anchored to the landing."""
    def side_picks(name: str) -> tuple[str, ...]:
        kind = ore_category(name)
        if kind == "coal_ore":
            return _CHEAP_SIDE_PICKS if state.count("coal") + state.count("charcoal") < 2 else ()

        high = tuple((pick, qty, uses) for pick, qty, uses in iron_pick_entries(state, include_offhand=False)
                     if pick in allowed_picks and uses is not None and uses > 0)
        total = sum(qty * uses for _, qty, uses in high)
        # §4.2 can keep the held instance even when another same-name pick has more wear left.
        strong = tuple(pick for pick in IRON_OR_BETTER_PICK_ORDER
                       if any(p == pick for p, _, _ in high)
                       and all(uses > 1 for p, _, uses in high if p == pick)) if total > min_high_uses else ()
        if kind == "iron_ore":
            iron_supply = state.count("iron_ingot") + state.count("raw_iron") + 9 * state.count("raw_iron_block")
            return (*_CHEAP_SIDE_PICKS, *strong) if iron_supply < IRON_PICK_INGOTS else _CHEAP_SIDE_PICKS
        if kind == "diamond_ore":
            return strong
        if not high:
            return ()
        spare = sum(qty for _, qty, uses in high if uses > 1) >= 2
        surplus = tuple(p for p in strong if p != "iron_pickaxe" or spare)
        return (*_CHEAP_SIDE_PICKS, *surplus) if kind == "lapis_ore" else surplus

    mined = 0
    if approach_ores and blocks:
        # 12-05 赛后：C-1619 的短步近接只接管站着挖不到的钻矿；够得着的仍由调用方原地开采并自动拾取。
        candidates = [(name, row["pos"]) for row in blocks if (name := bare(row.get("name"))) in approach_ores
                      and eye_to_block_dist(state.st, row["pos"]) > DIG_EYE_REACH]
        if candidates and side_picks(candidates[0][0]):
            def detour_guard(cell, name):
                if dig_guard is not None and not dig_guard(cell, name):
                    return False
                if block_cell(state.pos) != origin:
                    card_hit("C-1619", "沿核验干路近接到位，开挖阶梯外侧钻矿")
                return True

            mined = yield from mine_reachable_ores_and_record(
                ex, state, candidates=candidates, dimension="overworld", excluded=protected,
                eligible_ores=approach_ores, allowed_picks=allowed_picks, allow_step=True,
                step_radius=6.0, max_mine=6, pick_order=side_picks, before_dig=before_dig,
                skip_ore=skip_ore, dig_guard=detour_guard,
            )
            if mined == 6 or block_cell(state.pos) != origin:
                return mined

    return mined + (yield from mine_reachable_ores_and_record(
        ex, state, blocks=blocks, allow_scan=blocks is None, scan_radius=5, dimension="overworld",
        excluded=protected, target_ores=target_ores, eligible_ores=eligible_ores, allowed_picks=allowed_picks,
        allow_step=False, pickup_origin=origin, max_mine=6 - mined, pick_order=side_picks,
        before_dig=before_dig, skip_ore=skip_ore, previous_tread=previous_tread,
        dig_guard=dig_guard,
    ))


def _enclosed_side_cut(ex: Executor, cell: Cell, *, known_air: Collection[Cell], dimension: str) -> bool:
    """C-1259: only a dry, enclosed face can be removed from a fishbone."""
    faces = tuple(_face_neighbors(cell))
    snapshot = section_mining_blocks(ex, faces, dimension=dimension, force=True, opaque=faces)
    blocks = mining_blocks(ex, faces, dimension=dimension, force=True, need_props=False, snapshot=snapshot)
    has_tunnel_face = False
    for neighbor in faces:
        block = blocks.get(neighbor, {})
        name = bare(block.get("name"))
        if matches_fluid(block):
            return False
        if name == "air" and neighbor in known_air:
            has_tunnel_face = True
        elif name not in _SOLID_ENCLOSURE and name != OCCLUDED and ore_category(name) is None:
            return False
    return has_tunnel_face


def _scan_and_collect_bonus(
    ex: Executor, state: State, st: dict, cur_cell: Cell, *,
    target_ores: Collection[str], bonus_ores: Collection[str],
    allowed_picks: frozenset[str], scan_radius: int, dimension: str,
    excluded_set: set[Cell], tried_bonus: set[Cell], collect_bonus: bool,
    skip_target: Callable[[Cell], bool] | None,
    excluded_bonus_ores: Collection[str],
    solid: frozenset[str], protected: Collection[Cell], before_dig: BeforeMiningDig | None,
    side_sweep: SideOreSweep | None,
    local_blocks: list[dict] | None = None,
    dig_guard: Callable[[Cell, str], bool] | None = None,
    note_edit: Callable[[dict], None] | None = None,
) -> Generator[dict, None, tuple[list[list[int]], bool]]:
    """Return target hits and whether the bonus sweep changed the terrain."""
    if local_blocks is None:
        types = list(dict.fromkeys([*target_ores, *bonus_ores, *ores_for_dimension(dimension)]))
        if not types:
            return [], False
        overworld = bare(dimension) == "overworld"
        if overworld:
            types.extend(STRONGHOLD_SCAN_BLOCKS)
        found = ex.client.find_blocks(types=types, radius=scan_radius, limit=64 if overworld else 32) or {}
        blocks_list = [
            entry for entry in ((found.get("blocks") if isinstance(found, Mapping) else None) or ())
            if isinstance(entry, Mapping)
        ]
    else:
        blocks_list = local_blocks
        found = {"blocks": local_blocks}
    cur_pos, stance = st.get("pos") or state.pos, (st if st.get("pos") is not None else state.pos)
    dim = str(st.get("dimension") or dimension)
    memo_for(state).ingest_find_blocks(found, dimension=dim, origin=stance)
    record_ore_observations(state, blocks_list, dimension=dim, origin=stance)
    vc = voxel_cache_for(state)
    vc.ingest_find_blocks(found, dimension=dim, client=ex.client)
    vc.clear_stance_blacklist_if_moved(cur_pos)

    target_set = {bare(t).strip().lower() for t in target_ores}
    bonus_set = {bare(b).strip().lower() for b in bonus_ores} - target_set
    target_hits: list[list[int]] = []
    bonus_excluded = excluded_set | tried_bonus | set(protected) if collect_bonus else set()
    if collect_bonus:
        x, y, z = cur_cell
        bonus_excluded.update((x, y + dy, z) for dy in (-1, 0, 1, 2))
    local_bonus = []
    for entry in blocks_list:
        raw_pos = entry.get("pos")
        if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) < 3:
            continue
        cell = (int(raw_pos[0]), int(raw_pos[1]), int(raw_pos[2]))
        if cell in excluded_set or under_feet(cur_pos, cell) or vc.is_unreachable("mine_shaft", cell, dimension=dim, stance_cell=cur_cell):
            if collect_bonus:
                bonus_excluded.add(cell)
            continue
        bname = bare(entry.get("name")).strip().lower()
        if bname in target_set or (not bname and not bonus_set):
            if (before_dig is None or cell not in protected) and (skip_target is None or not skip_target(cell)):
                target_hits.append(list(cell))
        if (local_blocks is not None and collect_bonus and bname in bonus_set
                and bname not in excluded_bonus_ores and cell not in bonus_excluded):
            local_bonus.append((cell, bname, entry))
    if target_hits:
        return sorted(target_hits, key=lambda p: eye_to_block_dist(stance, p)), False

    if not collect_bonus or not (blocks_list if local_blocks is None else local_bonus):
        return [], False
    if (not _grounded_dry(st) or not dry_footing(ex, cur_cell, solid)
            or not safe_horizontal_cell(ex, cur_cell, solid=solid, force=True)):
        return [], False

    scope, epoch = state.world_scope(), ex._preempt_epoch
    vetoed = False

    def guard(cell: Cell) -> Generator[dict, None, bool]:
        nonlocal vetoed
        assert before_dig is not None
        vetoed = (yield from before_dig(cell)) is False
        return not vetoed

    swept = False
    edited = False
    missed_ore = miss_code = miss_error = None
    try:
        def sweep():
            if local_blocks is None:
                if side_sweep is not None:
                    yield from side_sweep(cur_cell, bonus_excluded, blocks_list)
                else:
                    yield from mine_reachable_ores_and_record(
                        ex, state, blocks=blocks_list, dimension=dim, excluded=bonus_excluded,
                        target_ores=target_set, allowed_picks=allowed_picks, max_mine=8, allow_step=True,
                        step_radius=6.0, vein_cap=12, before_dig=guard if before_dig is not None else None,
                        excluded_bonus_ores=excluded_bonus_ores,
                    )
                return
            assert dig_guard is not None
            for cell, name, entry in local_bonus:
                def guard_candidate(cut: Cell, block_name: str) -> bool:
                    return cut == cell and block_name == name and dig_guard(cut, block_name)

                # Never give either sweeper a vein or a radius. Check the newly
                # opened faces for targets before attempting the next bonus cut.
                if side_sweep is not None:
                    yield from side_sweep(cur_cell, bonus_excluded, (entry,), dig_guard=guard_candidate)
                else:
                    yield from mine_reachable_ores_and_record(
                        ex, state, blocks=(entry,), dimension=dim, excluded=bonus_excluded,
                        target_ores=target_set, allowed_picks=allowed_picks, max_mine=1, pickup_origin=cur_cell,
                        before_dig=guard if before_dig is not None else None, dig_guard=guard_candidate,
                    )
                if edited or vetoed or miss_code is not None:
                    return

        flow = sweep()
        for step in flow:
            if note_edit is not None:
                note_edit(step)
            swept = True
            if step.get("op") == "dig" and (pos := step.get("pos")) is not None:
                tried_bonus.add(block_cell(pos))
                result = step.get("result")
                if isinstance(result, Mapping) and (dug := bare(result.get("dug"))) and (
                    dug == step.get("item") or (local_blocks is not None and dug not in AIR)
                ):
                    edited = True
                    if not result.get("warning"):
                        if side_sweep is not None:
                            card_hit("C-593", "支道从落脚格顺采伴生矿")
                        else:
                            card_hit("C-237", "沿已核验短路顺采支道伴生矿")
                elif local_blocks is not None and step.get("error_code") == "dig_unconfirmed":
                    edited = True  # A possibly opened face must be checked before the next cut.
            elif step.get("op") == "place":
                edited = True
            elif (ore_pos := step.get("ore_pos")) is not None:
                # The sweeper may handle the miss and retrace without raising.
                missed_ore, miss_code = ore_pos, step["error_code"]
            yield step
    except Replan as err:
        code, extra = failure(err)
        if _ore_sweep_interrupted(err, code, extra) or not _same_descent_context(ex, state, scope, epoch):
            raise
        if code == "replan":
            code = str(err).partition(":")[0].strip()
        if code not in _BONUS_NAV_MISSES:
            raise
        miss_code, miss_error = code, err
    if swept or vetoed or miss_code is not None:
        after, here = _cur_cell(ex, state)
        if (here != cur_cell or not _same_descent_context(ex, state, scope, epoch)
                or not _same_world(st, after) or not _grounded_dry(after)
                or (miss_code is not None and (_ore_sweep_hurt(st, after)
                                               or not _ore_sweep_safe_status(after, dim, grounded=True)))
                or not dry_footing(ex, here, solid) or not safe_horizontal_cell(ex, here, solid=solid, force=True)):
            if miss_error is not None:
                raise miss_error
            raise Replan("支道顺采后未确认返回原有安全矿道格，停止延伸")
    if vetoed:
        card_hit("C-237", "保留返程耐久，停止顺采支道伴生矿")
        raise MineStepUnsafe("budget", "支道余量不足，停止顺采")
    if miss_code is not None:
        if missed_ore is not None:
            tried_bonus.add(missed_ore)
        _LOG.warning("支道顺采不可达（%s，矿格 %s），从 %s 继续开凿", miss_code, missed_ore, cur_cell)
        card_hit("C-726", "跳过不可达伴生矿，从已核验的原脚格继续开凿")
    return [], edited


@dataclass
class BranchProgress:
    """Excavation evidence shared by successive fishbones on one level."""

    known_air: set[Cell] = field(default_factory=set)
    groups_started: int = 0
    cut_cells: int = 0
    dug_blocks: int = 0
    cut_failed: bool = False
    turn: tuple[int, int] | None = None
    advanced: bool = False
    turn_cut_cells: int = 0
    turn_reach: int = 0


def branch_mine_level(
    ex: Executor, state: State, *, level_y: int, target_ores: Collection[str],
    bonus_ores: Collection[str] = (), allowed_picks: frozenset[str] = STONE_OR_BETTER_PICKS,
    max_length: int = HERRINGBONE_RIB_LENGTH, scan_stride: int = 3, scan_radius: int = 16,
    dimension: str = "overworld", excluded: Collection[tuple[int, int, int]] = (),
    solid: frozenset[str] = SOLID_SUPPORT,
    rib_spacing: int = HERRINGBONE_RIB_SPACING,
    local_faces_only: bool = False,
    rib_groups: int = 1,
    collect_bonus: bool = True,
    skip_target: Callable[[Cell], bool] | None = None,
    observe_stance: Callable[[], None] | None = None,
    prepare_picks: Callable[[tuple[Cell, Cell]], Generator[dict, None, frozenset[str] | None]] | None = None,
    before_dig: BeforeMiningDig | None = None,
    on_landing: Callable[[Cell, Cell], None] | None = None,
    on_scan: Callable[[], Generator[dict, None, bool | None]] | None = None,
    track_primary_shaft: bool = True,
    excluded_bonus_ores: Collection[str] = (),
    heading_override: tuple[int, int] | None = None,
    progress: BranchProgress | None = None,
    dig_resync_stances: set[Cell] | None = None,
    side_sweep: SideOreSweep | None = None,
    interior_air: Collection[Cell] = (),
    before_move: Callable[[dict, Cell], None] | None = None,
    on_rib_complete: Callable[[], None] | None = None,
) -> Generator[dict, None, list[list[int]]]:
    """在固定 Y 矿层执行鱼骨挖矿法：左右支道各挖 `max_length`（默认 16）格，回主干道后沿脊柱推进 `rib_spacing`（默认 3）格。

    周期扫矿始终记账；允许顺采时才收伴生矿。一旦发现目标矿立即返回坐标。
    local_faces_only 逐格观察钻石鱼骨当前矿面；顺采回调必须支持并在每次开凿前执行 dig_guard(cell, name)。
    每组两翼完成后从下一脊柱节点续挖；无法安全推进时不重复同一组。
    excluded_bonus_ores 只过滤顺手采掘，不影响观察记账或主目标。
    提供 prepare_picks 时由调用方检查具体开凿格；批量复用已挖通的空巷不需备镐。
    返回 None 时停止当前通道；备镐/耐久守卫启用时不走隐式水绕行。
    observe_stance 在确认步进/回到主干道后记录落脚点，不接受近似回程或换站重试。
    before_dig(cell) 返回 False 时抛 MineStepUnsafe("budget")，不另开支道。
    on_landing(origin, dest) 仅报告确认的向外步进（批量移动只报告实际抵达前的相邻边）。
    before_move(status, dest) 逐步复核已开凿的前进或返回落点，不批量前进。
    独立备用矿道传 track_primary_shaft=False，不读写主井档案。
    progress 跨轮复用已核验的矿道空气；只有确实挖开且踏入的新格计入 cut_cells。
    advanced 记录本轮是否完成过水平步进，包括走过已开凿的格。
    脊柱原地受阻时，turn 指向走通较远的肋骨；无可走肋骨则回头试未探的方向。
    turn_cut_cells 只统计本组在 turn 支道实际挖开并踏入的新格。
    """
    memo = memo_for(state) if track_primary_shaft else None
    shaft = {}
    if memo is not None:
        shaft = resolve_shaft_entry(ex, state, dimension=dimension)
    hx, hz = heading_override or tuple(map(int, shaft.get("heading") or (1, 0)))
    if (hx, hz) not in CARDINALS:
        hx, hz = (1, 0)
    left_dir, right_dir = (-hz, hx), (hz, -hx)
    _, spine_node = _cur_cell(ex, state)
    known_air_cells = progress.known_air if progress is not None else set()
    known_air_cells.update((spine_node, (spine_node[0], spine_node[1] + 1, spine_node[2])))
    known_air_cells.update(interior_air)
    if progress is not None:
        progress.turn = None
        progress.turn_cut_cells = 0
        progress.turn_reach = 0
        progress.cut_failed = False
        progress.advanced = False
    for key in ("entry", "lowest_pos"):
        raw_p = shaft.get(key)
        if isinstance(raw_p, (list, tuple)) and len(raw_p) >= 3:
            pc = block_cell(raw_p)
            known_air_cells.add(pc)
            known_air_cells.add((pc[0], pc[1] + 1, pc[2]))
    if not local_faces_only:
        back_cells = [(spine_node[0] - hx, spine_node[1] + dy, spine_node[2] - hz) for dy in (0, 1, 2)]
        back_names = mining_names(ex, back_cells, state=state, dimension=dimension, opaque=back_cells)
        for bc in back_cells:
            if back_names.get(bc) in AIR:
                known_air_cells.add(bc)

    excluded_set = {(int(e[0]), int(e[1]), int(e[2])) for e in excluded}
    target_set = {bare(t) for t in target_ores}
    tried_bonus: set[Cell] = set()
    stride = max(1, int(scan_stride))
    rib_len = max(0, int(max_length))
    spacing = max(1, int(rib_spacing))
    if rib_len <= 0:
        return []
    protected_shaft = {
        (x, y + dy, z) for x, y, z in shaft_waypoints(state, shaft, target_y=shaft["lowest_y"])
        for dy in (-1, 0, 1, 2)
    } if memo is not None and (collect_bonus or before_dig is not None) else set()
    ignored_faces = excluded_set | protected_shaft if before_dig is not None else excluded_set
    strict_walk = any(hook is not None for hook in (observe_stance, before_dig, on_landing, progress))
    last_empty_scan = None
    face_names: dict[Cell, str] = {}
    fresh_cuts: set[Cell] = set()
    if local_faces_only:
        face_types = target_set | {bare(b) for b in bonus_ores} | set(ores_for_dimension(dimension))
        if bare(dimension) == "overworld":
            face_types.update(STRONGHOLD_SCAN_BLOCKS)

    def _note_face_edit(step: dict, *, opens_corridor: bool = True) -> None:
        pos = step.get("pos")
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            return
        op = step.get("op")
        dug = bare((step.get("result") or {}).get("dug")) if op == "dig" else ""
        uncertain = op == "dig" and step.get("error_code") == "dig_unconfirmed"
        if op != "place" and not uncertain and (not dug or dug in AIR):
            return
        cell = block_cell(pos)
        face_names.pop(cell, None)
        for neighbor in _face_neighbors(cell):
            face_names.pop(neighbor, None)
        if op == "place":
            fresh_cuts.discard(cell)
        elif opens_corridor:
            fresh_cuts.add(cell)

    def _local_face_rows(apertures: set[Cell]) -> list[dict]:
        # Only use freshly opened apertures, never follow natural air beyond them.
        if fresh_cuts:
            cells = fresh_cuts - apertures
            opened = mining_names(ex, cells, dimension=dimension, opaque=cells, max_age_s=MINING_PROBE_MAX_AGE_S)
            for cell, name in opened.items():
                if name == "air":
                    apertures.add(cell)
                    known_air_cells.add(cell)
                    face_names[cell] = name
            fresh_cuts.clear()
        faces = sorted({face for cell in apertures for face in _face_neighbors(cell)} - apertures)
        unchecked = [cell for cell in faces if cell not in face_names]
        if unchecked:
            # Accept a masked negative without a point probe. Only missing
            # current faces use the standard fallback.
            names = mining_names(
                ex, unchecked, dimension=dimension, opaque=True, max_age_s=MINING_PROBE_MAX_AGE_S,
            )
            face_names.update((cell, name) for cell, name in names.items() if name)
            card_hit("C-1259", "逐格核验当前钻石鱼骨新露矿面，不做半径扫矿")
        return [{"pos": cell, "name": name} for cell in faces if (name := face_names.get(cell)) in face_types]

    def _scan() -> Generator[dict, None, list[list[int]]]:
        nonlocal last_empty_scan
        if on_scan is not None:
            for step in on_scan():
                last_empty_scan = None
                if local_faces_only:
                    _note_face_edit(step, opens_corridor=False)
                yield step
        st, cur_cell = _cur_cell(ex, state)
        key = (cur_cell, state.world_scope(), ex._preempt_epoch)
        if key == last_empty_scan and _grounded_dry(st) and st.get("alive") is not False:
            card_hit("C-715", "站位与地形未变，跳过重复扫矿及矿面核验")
            return []
        apertures: set[Cell] = set()
        if local_faces_only:
            stance_air = (cur_cell, (cur_cell[0], cur_cell[1] + 1, cur_cell[2]))
            names = mining_names(ex, stance_air, dimension=dimension, opaque=stance_air,
                                 max_age_s=MINING_PROBE_MAX_AGE_S)
            for cell, name in names.items():
                if name in {"air", "cave_air"}:
                    apertures.add(cell)
                    face_names[cell] = name

        def guard_side(cell: Cell, _name: str) -> bool:
            return _enclosed_side_cut(ex, cell, known_air=known_air_cells | apertures, dimension=dimension)

        while True:
            hits, edited = [], False
            rows = _local_face_rows(apertures) if local_faces_only else None
            if rows != []:
                hits, edited = yield from _scan_and_collect_bonus(
                    ex, state, st, cur_cell, target_ores=target_ores, bonus_ores=bonus_ores, allowed_picks=allowed_picks,
                    scan_radius=scan_radius, dimension=dimension, excluded_set=excluded_set, tried_bonus=tried_bonus,
                    collect_bonus=collect_bonus, skip_target=skip_target,
                    excluded_bonus_ores=excluded_bonus_ores,
                    solid=solid, before_dig=before_dig,
                    side_sweep=side_sweep, local_blocks=rows, dig_guard=guard_side if local_faces_only else None,
                    note_edit=_note_face_edit if local_faces_only else None,
                    protected=protected_shaft | {
                        (x, y + dy, z) for x, y, z in known_air_cells for dy in (-1, 0, 1)
                    } if collect_bonus else protected_shaft,
                )
            if hits or not (local_faces_only and edited):
                # The negative result covers all headings at an unchanged stance.
                last_empty_scan = key if not (hits or edited) and _grounded_dry(st) else None
                return hits
            st = state.st

    def _dig_straight_corridor(
        direction: tuple[int, int], steps_budget: int, *, rib: bool = False,
    ) -> Generator[dict, None, list[list[int]]]:
        """沿单一水平方向笔直掘进至多 `steps_budget` 格；遇矿即返，遇矿洞/流体安全止步不串道。"""
        nonlocal last_empty_scan
        steps_done, last_scanned = 0, -1
        new_blocks = 0
        corridor_visited: set[tuple[int, int]] = set()
        scan_after_walk = False
        while steps_done < steps_budget:
            scanned_here = local_faces_only or scan_after_walk or steps_done % stride == 0
            if scanned_here:
                last_scanned = steps_done
                scan_after_walk = False
                if (hits := (yield from _scan())):
                    return hits
            start, cur_cell = _cur_cell(ex, state)
            corridor_visited.add((cur_cell[0], cur_cell[2]))
            known_air_cells.add((cur_cell[0], cur_cell[1], cur_cell[2]))
            known_air_cells.add((cur_cell[0], cur_cell[1] + 1, cur_cell[2]))
            next_cell = (cur_cell[0] + direction[0], cur_cell[1], cur_cell[2] + direction[1])
            if (next_cell[0], next_cell[2]) in corridor_visited:
                break
            ahead_cells = (next_cell, (next_cell[0], next_cell[1] + 1, next_cell[2]))
            # The stance scan already handled eligible targets. A rejected
            # target or an unconfirmed face must not become a terrain cut.
            if local_faces_only and any(
                (name := face_names.get(cell)) in (None, OCCLUDED) or name in target_set for cell in ahead_cells
            ):
                break
            remaining = steps_budget - steps_done
            if (not local_faces_only and before_move is None and scanned_here and remaining >= 3
                    and start.get("alive") is not False and _grounded_dry(start)):
                # Prove the whole segment after _scan, whose optional side work may move or dig.
                scope, epoch = state.world_scope(), ex._preempt_epoch
                prefix = _open_corridor_prefix(
                    ex, cur_cell, direction, remaining, dimension=dimension, solid=solid,
                    targets=target_set, ignored_targets=ignored_faces, visited=corridor_visited,
                )
                if len(prefix) >= 3:
                    current, here = _cur_cell(ex, state)
                    hostile = current.get("nearest_hostile")
                    distance = hostile.get("dist") if isinstance(hostile, Mapping) else None
                    if (here != cur_cell or not _same_world(start, current) or not _grounded_dry(current)
                            or (before_dig is not None and (
                                (type(distance) in (int, float) and distance < 8.0)
                                or not dry_footing(ex, cur_cell, solid)
                            ))):
                        raise MineStepUnsafe("move", "支道空巷移步前站位或处境变化")
                    if (state.world_scope() != scope or ex._preempt_epoch != epoch
                            or (state.safety_intent or {}).get("severity") == "urgent"):
                        raise Replan("interrupted: 支道空巷移步前被抢占")
                    x, y, z = prefix[-1]
                    dest = [x + 0.5, float(y), z + 0.5]
                    card_hit("C-694", "沿批量核验的干燥支道空巷直行")
                    res = _bounded_move_to(ex, dest, rng=0.5 if strict_walk else 1, timeout=20.0)
                    yield rec("move_to", res, pos=dest, reason="herringbone_open_corridor")
                    landed, here = _cur_cell(ex, state)
                    if (here not in prefix or (strict_walk and here != prefix[-1])
                            or not _same_world(start, landed) or not _grounded_dry(landed)
                            or res.get("interrupted_by") or res.get("dimension_changed")
                            or state.world_scope() != scope or ex._preempt_epoch != epoch
                            or (state.safety_intent or {}).get("severity") == "urgent"
                            or not dry_footing(ex, here, solid)):
                        raise MineStepUnsafe("move", "支道空巷直行未确认安全落脚")
                    walked = prefix.index(here) + 1
                    for cell in prefix[:walked]:
                        cx, cy, cz = cell
                        corridor_visited.add((cx, cz))
                        known_air_cells.update((cell, (cx, cy + 1, cz)))
                        if on_landing is not None:
                            on_landing(cur_cell, cell)
                        cur_cell = cell
                    steps_done += walked
                    if progress is not None:
                        progress.advanced = True
                    if observe_stance is not None:
                        observe_stance()
                    scan_after_walk = True
                    continue
            if not safe_horizontal_cell(
                ex, next_cell, solid=solid, avoid_caves=True, known_air=known_air_cells, player_cell=cur_cell,
            ):
                if local_faces_only:
                    break
                recovered_straight = False
                if column_has_water(ex, [next_cell[0], next_cell[1] - 1, next_cell[2]]):
                    if prepare_picks is not None or before_dig is not None or progress is not None:
                        break
                    actions_before = ex.n_actions
                    ok, _ = yield from plug_or_detour_water(
                        ex, state, cur_cell, direction, solid=solid, allowed_picks=allowed_picks,
                    )
                    if ex.n_actions != actions_before:
                        last_empty_scan = None
                    _, cur_cell = _cur_cell(ex, state)
                    corridor_visited.add((cur_cell[0], cur_cell[2]))
                    known_air_cells.add((cur_cell[0], cur_cell[1], cur_cell[2]))
                    known_air_cells.add((cur_cell[0], cur_cell[1] + 1, cur_cell[2]))
                    next_cell = (cur_cell[0] + direction[0], cur_cell[1], cur_cell[2] + direction[1])
                    recovered_straight = (
                        ok
                        and (next_cell[0], next_cell[2]) not in corridor_visited
                        and safe_horizontal_cell(
                            ex, next_cell, solid=solid, avoid_caves=True, known_air=known_air_cells, player_cell=cur_cell,
                        )
                    )
                if not recovered_straight:
                    break
                ahead_cells = (next_cell, (next_cell[0], next_cell[1] + 1, next_cell[2]))
            if not local_faces_only:
                ahead = [cell for cell in ahead_cells if cell not in ignored_faces]
                names = section_mining_blocks(ex, ahead, dimension=dimension, need_props=False)
                ahead_hits = [
                    list(cell) for cell in ahead
                    if mining_name(ex, cell, dimension=dimension, strict=True, snapshot=names) in target_set
                    and (skip_target is None or not skip_target(cell))
                ]
                if ahead_hits:
                    return ahead_hits
            corridor_visited.add((next_cell[0], next_cell[2]))
            picks = allowed_picks
            if prepare_picks is not None:
                actions_before = ex.n_actions
                picks = yield from prepare_picks((next_cell, (next_cell[0], next_cell[1] + 1, next_cell[2])))
                if ex.n_actions != actions_before:
                    last_empty_scan = None
                if picks is None:
                    break
            cut = False
            try:
                for step in horizontal_step(
                    ex, state, next_cell, allowed_picks=picks, solid=solid,
                    avoid_caves=True, plug_caves=before_dig is None, known_air=known_air_cells,
                    before_dig=before_dig, protected=protected_shaft if before_dig is not None else (),
                    before_action=(
                        (lambda st, cut: before_move(st, next_cell) if cut is None else None)
                        if before_move is not None else None
                    ),
                    spare_pick_reserved=corridor_visited if prepare_picks is None else None,
                    dig_resync_stances=dig_resync_stances,
                ):
                    if local_faces_only:
                        _note_face_edit(step)
                    if step["op"] == "dig" and (dug := bare((step.get("result") or {}).get("dug"))) and dug not in AIR:
                        last_empty_scan = None
                        new_blocks += 1
                        if progress is not None:
                            progress.dug_blocks += 1
                        cut |= dug in solid
                    elif step["op"] == "place":
                        last_empty_scan = None
                    yield step
            except MineStepUnsafe as err:
                if err.stage == "budget":
                    raise
                if progress is not None and err.stage == "cut":
                    progress.cut_failed = True
                if observe_stance is not None:
                    if err.stage != "cut":
                        raise
                    observe_stance()
                _, cur_now = _cur_cell(ex, state)
                known_air_cells.add((cur_now[0], cur_now[1], cur_now[2]))
                known_air_cells.add((cur_now[0], cur_now[1] + 1, cur_now[2]))
                break
            known_air_cells.add((next_cell[0], next_cell[1], next_cell[2]))
            known_air_cells.add((next_cell[0], next_cell[1] + 1, next_cell[2]))
            steps_done += 1
            if progress is not None:
                progress.advanced = True
                progress.cut_cells += cut
            if on_landing is not None:
                if before_dig is None:
                    landed, here = _cur_cell(ex, state)
                    if here != next_cell or not _grounded_dry(landed) or not dry_footing(ex, here, solid):
                        raise Replan("支道步进未确认落脚")
                on_landing(cur_cell, next_cell)
            if observe_stance is not None:
                observe_stance()
        if rib and steps_done == steps_budget and new_blocks and on_rib_complete is not None:
            on_rib_complete()
        if (steps_done > 0 and last_scanned != steps_done) or fresh_cuts:
            if (hits := (yield from _scan())):
                return hits
        return []

    def _return_to_spine(node: Cell) -> Generator[dict, None, bool]:
        """沿已开凿的笔直鱼刺支道返回主干道节点。"""
        start, cur_cell = _cur_cell(ex, state)
        if cur_cell == node:
            return True
        dest = [node[0] + 0.5, float(node[1]), node[2] + 0.5]
        guarded_return = before_dig is not None or progress is not None
        strict = observe_stance is not None or guarded_return
        scope, epoch = state.world_scope(), ex._preempt_epoch
        try:
            if before_move is not None:
                before_move(start, node)
            res = _bounded_move_to(ex, dest, rng=0 if guarded_return else 0.5 if strict else 1, timeout=20.0)
            yield rec("move_to", res, pos=dest, reason="herringbone_return_spine")
        except Replan as err:
            if _is_preemption(err) or strict:
                raise
            return False
        after, after_cell = _cur_cell(ex, state)
        if strict:
            if after_cell != node or (guarded_return and (
                not _same_world(start, after) or not _grounded_dry(after)
                or res.get("interrupted_by") or res.get("dimension_changed")
                or state.world_scope() != scope or ex._preempt_epoch != epoch
                or (state.safety_intent or {}).get("severity") == "urgent"
                or not dry_footing(ex, node, solid)
            )):
                raise Replan("钻探支道未确认返回主干道节点")
            if observe_stance is not None:
                observe_stance()
            return True
        return after_cell[1] == node[1] and math.hypot(after_cell[0] - node[0], after_cell[2] - node[2]) <= 1.5

    for group in range(rib_groups):
        if group == 1:
            card_hit("C-611", "从已核验的新脊柱节点开始第二组鱼骨支道")
        if progress is not None:
            progress.groups_started += 1
        if memo is not None:
            memo.next_mine_branch(level_y, dimension=dimension)
        before_left = progress.cut_cells if progress is not None else 0
        if (hits := (yield from _dig_straight_corridor(left_dir, rib_len, rib=True))):
            return hits
        _, after_left = _cur_cell(ex, state)
        if not (yield from _return_to_spine(spine_node)):
            return []
        before_right = progress.cut_cells if progress is not None else 0
        if (hits := (yield from _dig_straight_corridor(right_dir, rib_len, rib=True))):
            return hits
        _, after_right = _cur_cell(ex, state)
        if not (yield from _return_to_spine(spine_node)):
            return []

        rib_dug = after_left != spine_node or after_right != spine_node
        if progress is not None:
            left_reach = abs(after_left[0] - spine_node[0]) + abs(after_left[2] - spine_node[2])
            right_reach = abs(after_right[0] - spine_node[0]) + abs(after_right[2] - spine_node[2])
            if not rib_dug:
                progress.turn, progress.turn_cut_cells = (-hx, -hz), 0
            elif left_reach >= right_reach:
                progress.turn, progress.turn_cut_cells = left_dir, before_right - before_left
                progress.turn_reach = left_reach
            else:
                progress.turn, progress.turn_cut_cells = right_dir, progress.cut_cells - before_right
                progress.turn_reach = right_reach
        # 孤立矿桥两翼均无岩体时不盲目前推。
        if not rib_dug:
            perp_cells = [
                (spine_node[0] + d[0], spine_node[1] + dy, spine_node[2] + d[1])
                for d in (left_dir, right_dir) for dy in (-1, 0, 1)
            ]
            perp_names = mining_names(ex, perp_cells, state=state, dimension=dimension, opaque=perp_cells)
            if not any(name and name not in AIR for name in perp_names.values()):
                return []
        if (hits := (yield from _dig_straight_corridor((hx, hz), spacing))):
            return hits
        _, end_cell = _cur_cell(ex, state)
        if end_cell == spine_node:
            break
        spine_node = end_cell
        if progress is not None:
            progress.turn = None
        if memo is not None:
            memo.update_mine_shaft(dimension=dimension, lowest_y=end_cell[1], lowest_pos=end_cell)
    return []
