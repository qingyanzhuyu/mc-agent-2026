"""地下矿道回地表/营地与就地临时工作台 L2 原语。

遵守 AGENTS.md §9 全部约束：
- 纯 L2 原语，禁止 `@register`、禁止继承 `Skill`、禁止导入 `mcagent.loop`；
- 每次阻塞动作立即 `yield rec(...)`，复用 `skills.sightline` 与 `voxel_cache`。
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median
from time import monotonic
from typing import Any, Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import failure, rec
from .camp_plan import is_protected_cell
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
    total_placeable,
)
from .mining import CARDINALS, SOLID_SUPPORT, matches_fluid, prepare_mining_pick
from .nav import overlaps_player_aabb, step_up_1x2
from .nav_control import available as control_available, control_climb_stair
from .observations import refresh_inventory as _fresh_inventory
from .ore_ledger import pickaxe_for_ore, record_ore_observations, required_picks_for_ore
from .recipes import RECIPES, _ingredient_items, craft_recipe
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .voxel_cache import client_get_blocks_batch, get_block_snapshot, get_cached_blocks, has_batch_get_blocks, voxel_cache_for
from .world_memo import ALL_LOG_BLOCKS, memo_for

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
# No-drop blocks cheap enough to break without a pick. Exclude cobble and other
# typical seals, ores and deep rock; this is one recess, not a mining route.
_TABLE_RECESS_ROCK = frozenset({"stone", "andesite", "diorite", "granite", "tuff"})
_TABLE_RECESS_BACKING = SOLID_SUPPORT | {"bedrock"}
_UNSAFE_CLIMB: frozenset[str] = frozenset({
    "bedrock", "obsidian", "crying_obsidian", "crafting_table", "chest", "furnace",
})
_FALLING_ROOF = frozenset({"sand", "red_sand", "gravel"})
_BLOCK_FACES: tuple[Cell, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_ROUTE_ERRS: frozenset[str] = frozenset((*NAV_FAIL_CODES, "timeout"))
_STEP_PLACE_ERRORS = frozenset({"place_failed", "no_support", "occupied", "blocked_by_self", "out_of_reach", "protected_region"})
_STEP_DIG_ERRORS = frozenset({
    "dig_unconfirmed", "nothing_to_dig", "undiggable", "out_of_reach", "out_of_range", "protected_region",
})
_NATURAL_MINE_CEILING = (_SOFT_HAND_DIG | SOLID_SUPPORT | {"bedrock"}) - {
    "cobblestone", "cobbled_deepslate", "mossy_cobblestone", "stone_bricks",
}
# One emergency riser needs takeoff headroom plus the next stance's feet and head.
_HAND_ROCK_PER_RISER = 3
_HAND_ESCAPE_ROCK = frozenset({
    "stone", "cobblestone", "deepslate", "cobbled_deepslate", "andesite", "diorite", "granite",
    "tuff", "calcite", "sandstone", "red_sandstone", "netherrack", "blackstone",
    "basalt", "smooth_basalt", "dripstone_block", "terracotta",
})
_MAX_CLIMB_ABOVE_TARGET = 16
_SURFACE_ANCHOR_RADIUS = 96.0  # 水平距离，井深不影响地表锚点是否在附近。
_CEILING_SIDES = ((2, 0), (-2, 0), (0, 2), (0, -2))
_TRAIL_MOVE_TIMEOUT_S = 10.0
_TRAIL_ENTRY_COOLDOWN_S = 30.0
_TABLE_ROUTE_COOLDOWN_S = 120.0
_TABLE_ROUTE_STANCE_RADIUS = 4.0
_log = logging.getLogger(__name__)


@dataclass(eq=False, slots=True)
class _MineTrail:
    waypoints: list[tuple[float, float, float]]
    recorded_at: float


@dataclass(slots=True)
class _TrailLog:
    scope: tuple[str, int, int]  # dimension, death_epoch, dimension_epoch
    trails: list[_MineTrail] = field(default_factory=list)
    cooldowns: dict[Cell, float] = field(default_factory=dict)


MINE_TRAILS: WeakKeyDictionary[State, _TrailLog] = WeakKeyDictionary()


@dataclass(slots=True)
class _TableRouteFailures:
    scope: tuple[str, int, int]
    until: dict[tuple[Cell, tuple[float, ...]], float] = field(default_factory=dict)


_TABLE_ROUTE_FAILURES: WeakKeyDictionary[State, _TableRouteFailures] = WeakKeyDictionary()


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


def record_mine_trail(
    state: State, waypoints: Sequence[Sequence[float]], *, scope: tuple[str, int, int], extend: bool = False,
) -> None:
    """scope 取自下探前，防止中断清理时跨死亡或切维补记旧坐标。"""
    log = _trail_log(state)
    if scope != state.world_scope() or state.st.get("alive") is False or len(waypoints) < 2:
        return
    if waypoints[0][1] - waypoints[-1][1] <= (0 if extend else 1.5):
        return
    if log is None:
        log = MINE_TRAILS[state] = _TrailLog(scope)
    now = monotonic()
    if extend and log.trails and block_cell(log.trails[-1].waypoints[-1]) == block_cell(waypoints[0]):
        log.trails[-1].waypoints.extend(tuple(waypoints[i]) for i in range(1, len(waypoints)))
        log.trails[-1].recorded_at = now
    else:
        log.trails.append(_MineTrail([tuple(wp) for wp in waypoints], now))
        if len(log.trails) > 6:
            del log.trails[0]


def recorded_mine_waypoints(state: State) -> Iterator[Sequence[Sequence[float]]]:
    """下井用的同会话轨迹；不套用从井底返程的距离限制。"""
    if (log := _trail_log(state)) is not None:
        for trail in log.trails:
            yield trail.waypoints


def _local_waypoint(cur: Sequence[float], wp: Sequence[float]) -> bool:
    return cur[1] - wp[1] <= 8.0 and math.hypot(cur[0] - wp[0], cur[2] - wp[2]) <= 24.0


def _local_mine_trails(state: State, cur: Sequence[float]) -> Sequence[_MineTrail]:
    log = _trail_log(state)
    if log is None:
        return ()
    for trail in reversed(log.trails):
        if not _local_waypoint(cur, trail.waypoints[-1]):
            invalidate_mine_trails(state, reason="trail_tail_out_of_range", trail=trail)
    return log.trails


def _entry_cooling(state: State, entry: Sequence[float]) -> bool:
    log = _trail_log(state)
    until = None if log is None else log.cooldowns.get(block_cell(entry))
    return until is not None and until > monotonic()


def _return_trail(state: State, cur: Sequence[float]) -> _MineTrail | None:
    for trail in reversed(_local_mine_trails(state, cur)):
        entry = trail.waypoints[0]
        if entry[1] > cur[1] + 2.0 and not _entry_cooling(state, entry):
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


def _probe_name(ex: Executor, pos: Sequence[int], *, force: bool = False) -> str:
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
    if trail is not None:
        anchors.append(trail.waypoints[0])
    x, _, z = state.pos
    nearby = {block_cell(p): float(p[1]) for p in anchors
              if math.hypot(x - p[0], z - p[2]) <= _SURFACE_ANCHOR_RADIUS}
    return median(nearby.values()) if nearby else None


def _ceiling_cells(cx: int, cy: int, cz: int) -> list[Cell]:
    return [(cx, cy + dy, cz) for dy in range(2, 21)]


def _ceiling_names(ex: Executor, pos: Sequence[float | int]) -> Generator[str, None, None]:
    """观察正上方 2..20 格；接口 §3.4 不直接返回开放天空标记。"""
    cells = _ceiling_cells(*block_cell(pos))
    if has_batch_get_blocks(ex.client):
        snap = get_cached_blocks(ex, cells)
        yield from (bare(snap[c].get("name")) for c in cells)
    else:
        yield from (_probe_name(ex, c) for c in cells)


def _has_solid_mine_ceiling(ex: Executor, pos: Sequence[float | int], *, natural_only: bool = False) -> bool:
    names = _ceiling_names(ex, pos)
    if natural_only:
        return any(n in _NATURAL_MINE_CEILING for n in names)
    return any(n and not is_clear_space(n) and not n.endswith(("_leaves", "_log")) for n in names)


def _has_broad_natural_ceiling(ex: Executor, cell: Cell) -> bool:
    cx, cy, cz = cell
    if has_batch_get_blocks(ex.client):
        columns = [_ceiling_cells(cx + dx, cy, cz + dz) for dx, dz in _CEILING_SIDES]
        snap = get_cached_blocks(ex, [c for column in columns for c in column])
        return all(any(bare(snap[c].get("name")) in _NATURAL_MINE_CEILING for c in column) for column in columns)
    return all(
        _has_solid_mine_ceiling(ex, (cx + dx, cy, cz + dz), natural_only=True)
        for dx, dz in _CEILING_SIDES
    )


def _surface_reached(
    ex: Executor, pos: Sequence[float], reference_y: float | None, *,
    min_target_y: float | None = None, shaft_entry: Sequence[int] | None = None,
) -> bool:
    if min_target_y is not None:
        return pos[1] >= min_target_y and not _has_solid_mine_ceiling(ex, pos)
    if reference_y is not None and pos[1] >= reference_y:
        return all(n and n not in _NATURAL_MINE_CEILING for n in _ceiling_names(ex, pos))
    if pos[1] < 60.0:
        # 井口寻路可落在相邻的低一级露天台阶，不必再翻山去营地。
        if shaft_entry is None:
            return False
        sx, sy, sz = shaft_entry
        if pos[1] < sy - 1.0 or math.hypot(pos[0] - sx - 0.5, pos[2] - sz - 0.5) > 2.0:
            return False
    return all(is_clear_space(n) or n.endswith(("_leaves", "_log")) for n in _ceiling_names(ex, pos))


def is_underground_in_mine(ex: Executor, state: State) -> bool:
    """以已知避难所、矿道记录和头顶岩土区分地下矿道与地表。"""
    st = state.st if isinstance(state.st, Mapping) and state.st.get("pos") is not None else state.refresh_status(ex.client, max_age_s=0)
    if not isinstance(st, Mapping) or st.get("alive") is False or state.world_scope()[0] != "overworld":
        return False
    pos = st.get("pos") or state.pos
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return False
    if state.is_in_sealed_shelter():
        return False
    cx, cy, cz = block_cell(pos)
    memo = memo_for(state)
    camp = memo.get_camp(dimension="overworld")
    if camp and camp["shelter_tier"] >= 1:
        sx, sy, sz = camp["pos"]
        # 避难所蓝图的 5×5 屋檐下两格；不能把同一列更深的矿道也排除掉。
        if sy <= cy <= sy + 1 and max(abs(cx - sx), abs(cz - sz)) <= 2:
            return False

    if is_in_known_mine(state, pos):
        return True
    if not _has_solid_mine_ceiling(ex, pos, natural_only=True):
        return False
    # 高处的单列岩土可能是悬檐；四侧也要有天然顶板的正证据。
    return pos[1] <= 56.0 or _has_broad_natural_ceiling(ex, (cx, cy, cz))


def is_in_known_mine(state: State, pos: Sequence[float]) -> bool:
    """仅凭主世界矿道/深度记录确认地下，不发观察请求。"""
    cx, cy, cz = block_cell(pos)
    memo = memo_for(state)

    # 井口和附近露天区域不能仅因存在一条旧矿道记录而被判成地下。
    shaft = memo.get_mine_shaft(dimension="overworld")
    if shaft:
        sx, sy, sz = shaft["entry"]
        hx, hz = shaft["heading"]
        depth = sy - cy
        if shaft["lowest_y"] <= cy < sy and (
            (cx, cz) == (sx + depth * hx, sz + depth * hz) or [cx, cy, cz] == shaft["lowest_pos"]
        ):
            return True
    for trail in _local_mine_trails(state, pos):
        if pos[1] < trail.waypoints[0][1] and any(block_cell(pt) == (cx, cy, cz) for pt in trail.waypoints):
            return True

    py = float(pos[1])
    if py <= 56.0:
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


def _recover_climb_pick(ex: Executor, state: State, *, ore: str = "") -> Generator[dict, None, str | None]:
    """就地补能开路的镐；不为找工作台再次尝试返表。"""
    state.refresh_inventory(ex.client)
    if pickaxe_for_ore(state, ore) if ore else best_pickaxe(state):
        return None
    allowed = required_picks_for_ore(ore) if ore else PICKAXE_ORDER
    if "stone_pickaxe" not in allowed:
        return "阶梯所需镐等级高于可就地补造的石镐"
    stone_tag, stone_needed = RECIPES["stone_pickaxe"].ingredients[0]
    stone_pick = sum(state.count(n) for n in _ingredient_items(stone_tag)) >= stone_needed
    if not stone_pick and "wooden_pickaxe" not in allowed:
        return "无足够石料造所需石镐（也缺更高等级的镐）"
    pick = "stone_pickaxe" if stone_pick else "wooden_pickaxe"
    make_sticks = state.count("stick") < 2
    needed = (0 if stone_pick else 3) + (2 if make_sticks else 0)
    if _plank_stock(state, include_inputs=True) < needed:
        return "无足够木料造镐"
    table = yield from ensure_crafting_table_ready(ex, state, reserve_planks=needed, local_only=True)
    if table is None:
        return "当前站位无可用工作台（缺造台木料或放台空间）"
    yield from _make_local_planks(ex, state, needed)
    if make_sticks:
        yield from craft_recipe(ex, state, "stick", goal_qty=2)
    yield from craft_recipe(ex, state, pick, table_pos=table, empty_retries=1)
    return None


def _blocked_climb_pick(state: State, reason: str) -> EnvBlocked:
    if best_pickaxe(state) is None:
        message = f"返表失镐：{reason}，不可徒手或持杂物凿石"
    else:
        message = f"返表受阻：{reason}，不可用低级镐慢挖开路"
    return EnvBlocked(
        message,
        missing_predicate="mine_exit_pickaxe",
        searched_volume="当前背包和站位、四向阶梯",
        wake_on="cell_or_inventory_changed",
    )


def _record_preserved_ore(state: State, cell: Sequence[int], name: str, dim: str, st: dict) -> None:
    record_ore_observations(state, ({"name": name, "pos": cell},), dimension=dim, origin=st)


@dataclass(slots=True)
class _ClimbStep:
    floor: Cell
    needs_placement: bool
    cuts: list[Cell]
    pick_ore: str  # strictest ore in the column, or "" for no ore requirement
    hand_cuts: int


def _choose_climb_step(
    ex: Executor, state: State, st: dict, dim: str, stance: Cell,
    envelopes: Mapping[Cell, Sequence[Cell]], *,
    uphill: Cell | None, hand_left: int, hand_edge: tuple[Cell, Cell] | None,
) -> tuple[_ClimbStep | None, str | None]:
    """先排已验干燥、承重的台阶；仍由执行阶段逐格验证视线和实际落点。"""
    vc = voxel_cache_for(state)
    ix, fy, iz = stance
    can_place = total_placeable(state) >= 1
    pick = best_pickaxe(state)
    # Batch full snapshots: names alone cannot distinguish waterlogged blocks.
    origin_roof = (ix, fy + 3, iz)
    probe = {origin_roof}
    for (x, y, z), clearance in envelopes.items():
        probe.update((x, y + dy, z) for dy in (-1, 0, 3))
        for cell in clearance:
            probe.add(cell)
            probe.update(_climb_faces(cell))
    blocks = vc.get_blocks_batch(ex.client, sorted(probe), dimension=dim, require_snapshot=True)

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
        cut_rank = hand_cuts = 0
        hand_safe = True
        pick_ore = ""
        pick_count = len(PICKAXE_ORDER)
        for cell in cuts:
            name = bare(blocks[cell].get("name"))
            required = required_picks_for_ore(name)
            if required and pickaxe_for_ore(state, name) is None:
                fresh = client_get_blocks_batch(ex.client, [cell], use_cache=False)[cell]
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
            hand_cuts += 1
            hand_safe &= not required and name in _HAND_ESCAPE_ROCK
            # 台账的等级集合逐层嵌套，整列按最严格的矿块要求。
            if required and len(required) <= pick_count:
                pick_ore, pick_count = name, len(required)
        else:
            usable_pick = pickaxe_for_ore(state, pick_ore) if pick_ore else pick
            if hand_cuts and usable_pick is None:
                if pick_count > blocked_pick_count:
                    blocked_ore, blocked_pick_count = pick_ore, pick_count
                if not (hand_safe and hand_cuts <= hand_left and hand_edge in (None, (stance, step))):
                    continue
            else:
                hand_cuts = 0
            on_trail = uphill == (nx, fy + 1, nz)
            # 净空、软块、用镐开凿；同级保留绕矿、沿矿道和少垫少挖的排序。
            rank = (hand_cuts, cut_rank, bool(pick_ore), not on_trail, need_place, len(cuts))
            if best_rank is None or rank < best_rank:
                chosen = _ClimbStep(step, need_place, cuts, pick_ore, hand_cuts)
                best_rank = rank
    return chosen, blocked_ore


def _climb_out_stairs(
    ex: Executor,
    state: State,
    *,
    target_y: float | None = None,
    reference_y: float | None = None,
    shaft_entry: Sequence[int] | None = None,
    max_steps: int = 64,
    trail: Sequence[Sequence[float]] = (),
) -> Generator[dict, None, bool]:
    """在既有矿道不通时开凿有界 1×2 阶梯，优先走不需补镐的路线。"""
    vc = voxel_cache_for(state)
    scope = state.world_scope()
    cells = [block_cell(wp) for wp in trail]
    uphill = dict(zip(cells[1:], cells))
    failed_steps: set[tuple[Cell, Cell]] = set()
    no_rise_streak = 0
    last_dir: Optional[tuple[int, int]] = None
    interrupted_by_pick_loss: str | None = None
    hand_left = _HAND_ROCK_PER_RISER
    hand_edge: Optional[tuple[Cell, Cell]] = None
    min_target_y = target_y - 2.0 if target_y is not None else None
    limit_ref = target_y if target_y is not None else reference_y
    max_y = math.floor((limit_ref if limit_ref is not None else 62.0) + _MAX_CLIMB_ABOVE_TARGET)

    def at_surface(pos: Sequence[float]) -> bool:
        return _surface_reached(ex, pos, reference_y, min_target_y=min_target_y, shaft_entry=shaft_entry)

    for _ in range(max(1, int(max_steps))):
        st, cur, dim = _cur_status(ex, state)
        if state.world_scope() != scope or not _dry_stance(st):
            return False
        if at_surface(cur):
            return True
        if cur[1] >= max_y:
            if hand_edge is not None:
                raise Replan("无镐无法继续破岩出坑；已达返表高度上限")
            return False
        state.refresh_inventory(ex.client)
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
            uphill=uphill.get(stance), hand_left=hand_left, hand_edge=hand_edge,
        )
        blocker = None
        if (chosen is None or chosen.hand_cuts) and blocked_ore is not None:
            blocker = yield from _recover_climb_pick(ex, state, ore=blocked_ore)
            st, cur, _ = _cur_status(ex, state)
            if state.world_scope() != scope or not _dry_stance(st):
                return False
            if at_surface(cur):
                return True
            if block_cell(cur) != stance:
                continue
            if blocker is None:
                interrupted_by_pick_loss = None
                chosen, _ = _choose_climb_step(
                    ex, state, st, dim, stance, envelopes,
                    uphill=uphill.get(stance), hand_left=hand_left, hand_edge=hand_edge,
                )
        if chosen is None:
            if hand_edge is not None:
                raise Replan("无镐无法继续破岩出坑；按当前站位重新规划")
            if blocker is not None:
                raise _blocked_climb_pick(state, blocker)
            break
        step, need_place, cuts = chosen.floor, chosen.needs_placement, chosen.cuts
        column_ore = chosen.pick_ore
        column_picks = required_picks_for_ore(column_ore)
        nx, _, nz = step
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
                if _is_preemption(err) or failure(err)[0] not in _STEP_PLACE_ERRORS:
                    raise
                yield rec("place", item=blk, pos=step_cell, error_code=failure(err)[0], reason="mine_return_climb")
                continue
            placed_floor = client_get_blocks_batch(ex.client, [step], use_cache=False)[step]
            if not _dry_block(placed_floor) or not is_safe_solid_floor(placed_floor):
                continue
        # Recheck each cut after the preceding action: a new face can become wet.
        for cell in cuts:
            ready = recovered = equip_attempted = False
            hand = False
            equipped_pick = None
            while True:
                st, cut_pos, _ = _cur_status(ex, state)
                if state.world_scope() != scope or not _dry_stance(st):
                    return False
                if block_cell(cut_pos) != stance:
                    failed_steps.discard(edge)
                    break
                seen = client_get_blocks_batch(ex.client, [cell, *_climb_faces(cell)], use_cache=False)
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
                        interrupted_by_pick_loss = "缺少可开凿阶梯所需的镐"
                        failed_steps.discard(edge)
                        break  # 先重选安全路线，无路时才补足整列所需等级。
                    if chosen.hand_cuts and bn in _HAND_ESCAPE_ROCK and hand_left and hand_edge in (None, edge):
                        hand = ready = True
                        break
                    if recovered:
                        interrupted_by_pick_loss = "合成后仍无镐"
                        break
                    blocker = yield from _recover_climb_pick(ex, state)
                    if blocker is not None:
                        interrupted_by_pick_loss = blocker
                        # Reconsider the remaining cuts alongside any easier route next round.
                        failed_steps.discard(edge)
                        break  # 重选台阶，允许软块/空通道。
                    st, after_craft, _ = _cur_status(ex, state)
                    if state.world_scope() != scope or not _dry_stance(st):
                        return False
                    if block_cell(after_craft) != stance:
                        failed_steps.discard(edge)
                        break  # 合成后站位变化，重新选台阶。
                    recovered = True
                    continue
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
            if hand:
                hand_left -= 1
                hand_edge = edge
            try:
                res = ex.dig(list(cell), collect=False)
            except Replan as err:
                if _is_preemption(err) or failure(err)[0] not in _STEP_DIG_ERRORS:
                    raise
                yield rec("dig", pos=list(cell), error_code=failure(err)[0], reason="mine_return_climb")
                if hand:
                    vc.mark_unreachable("mine_return_step", step, dimension=dim, stance_cell=stance)
                break
            vc.invalidate(cell, dimension=dim)
            yield rec("dig", res, pos=list(cell), reason="mine_return_hand_step" if hand else "mine_return_climb")
            if cause := res.get("interrupted_by"):
                raise Replan(f"矿井返表开阶被中断：{cause}")
        else:
            if need_place or cuts:
                st, step_pos, _ = _cur_status(ex, state)
                if state.world_scope() != scope or not _dry_stance(st):
                    return False
                if block_cell(step_pos) != stance:
                    continue
                clearance = envelopes[step]
                landing = client_get_blocks_batch(ex.client, [step, *clearance], use_cache=False)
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
                if no_rise_streak >= 3 and hand_edge is None:
                    return False
    st, cur_end, _ = _cur_status(ex, state)
    if state.world_scope() != scope or not _dry_stance(st):
        return False
    if at_surface(cur_end):
        return True
    if hand_edge is not None:
        raise Replan("无镐无法继续破岩出坑；按当前站位重新规划")
    if interrupted_by_pick_loss is not None:
        raise _blocked_climb_pick(state, interrupted_by_pick_loss)
    return False


def _try_move_wp(
    ex: Executor, state: State, wp: Sequence[float], *, reason: str, rng: float = 2, timeout: float = 30.0,
    trail: _MineTrail | None = None,
) -> Generator[dict, None, tuple[bool, list[float]]]:
    try:
        if trail is None:
            moved = _bounded_move_to(ex, wp, rng=rng, timeout=timeout)
        else:
            moved = ex.move_to(pos=list(wp), rng=rng, timeout=_TRAIL_MOVE_TIMEOUT_S, retries=0)
    except Replan as err:
        code, _ = failure(err)
        if _is_preemption(err) or code not in _ROUTE_ERRS:
            raise
        if trail is not None and (log := _trail_log(state)) is not None and trail in log.trails:
            now = monotonic()
            log.cooldowns = {cell: until for cell, until in log.cooldowns.items() if until > now}
            log.cooldowns[block_cell(trail.waypoints[0])] = now + _TRAIL_ENTRY_COOLDOWN_S
            # 回执可能触发安全抢占，先剪枝再 yield。
            invalidate_mine_trails(state, reason=code, trail=trail)
        yield rec("move_to", pos=list(wp), error_code=code, reason=reason)
        return False, _cur_status(ex, state)[1]
    yield rec("move_to", moved, pos=list(wp), reason=reason)
    return True, _cur_status(ex, state)[1]


def _return_via_anchors(
    ex: Executor, state: State, cur: list[float], dim: str, at_surface: Callable[[Sequence[float]], bool],
) -> Generator[dict, None, bool]:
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
            or _entry_cooling(state, anchor)
        ):
            continue
        seen_anchors.add(acell)
        wps = _shaft_return_waypoints(cur, anchor)
        for idx, wp in enumerate(wps):
            prev_cell = block_cell(cur)
            ok, cur = yield from _try_move_wp(ex, state, wp, reason=f"return_{label}")
            if state.world_scope() != scope or not _dry_stance(state.st):
                return False
            if ok:
                if at_surface(cur):
                    return True
                if block_cell(cur) != prev_cell or block_cell(wp) == prev_cell:
                    continue
            if idx < len(wps) - 1 and math.dist(cur, anchor) <= 64.0:
                ok2, cur = yield from _try_move_wp(ex, state, wps[-1], reason=f"return_{label}_direct")
                if state.world_scope() != scope or not _dry_stance(state.st):
                    return False
                if ok2 and at_surface(cur):
                    return True
            break
        # 只冷却未到达的锚点；到达较低锚点但未满足返表高度不等于寻路失败。
        if math.dist(cur, anchor) > 3.0:
            vc.mark_unreachable("mine_return_anchor", acell, dimension=dim)
    return False


def return_to_surface_from_mine(
    ex: Executor, state: State, *, target_y: Optional[float] = None, max_climb_steps: int = 64,
) -> Generator[dict, None, bool]:
    """回溯有效矿道，首败后走局部阶梯；无镐应急开阶预算用完后从新站位重规划。"""
    st, cur, dim = _cur_status(ex, state)
    scope = state.world_scope()
    trail = _return_trail(state, cur)
    if st.get("alive") is False:
        return False
    if dim != "overworld":
        return True
    if not _dry_stance(st):
        return False
    ref_y = _reference_surface_y(state, dim, trail) if target_y is None else None
    min_target_y = target_y - 3.0 if target_y is not None else None
    shaft = memo_for(state).get_mine_shaft(dimension=dim)
    shaft_entry = shaft["entry"] if shaft is not None else None

    def _at_surface(pt: Sequence[float]) -> bool:
        return _surface_reached(ex, pt, ref_y, min_target_y=min_target_y, shaft_entry=shaft_entry)

    trail_failed = False
    if trail is not None:
        if _at_surface(cur):
            return True
        wps = trail.waypoints
        last_idx = len(wps) - 1
        for idx in range(last_idx, -1, -1):
            wp = wps[idx]
            if not _local_waypoint(cur, wp):
                invalidate_mine_trails(state, reason="trail_hop_out_of_range", trail=trail)
                trail_failed = True
                break
            if idx > 0 and math.dist(cur, wp) <= (2.5 if idx == last_idx else 8.0):
                # 只有跳过后下一跳仍在就地范围内，才能省掉近邻航点。
                if _local_waypoint(cur, wps[idx - 1]):
                    continue
            prev_cell = block_cell(cur)
            ok, cur = yield from _try_move_wp(ex, state, wp, reason="return_mine_trail", trail=trail)
            if state.world_scope() != scope or state.st.get("alive") is False:
                _trail_log(state)
                return False
            if not _dry_stance(state.st):
                return False
            if not ok or (block_cell(cur) == prev_cell and block_cell(wp) != prev_cell):
                if ok:
                    invalidate_mine_trails(state, reason="no_displacement", trail=trail)
                trail_failed = True
                break
            if _at_surface(cur):
                invalidate_mine_trails(state, reason="returned_to_surface", trail=trail)
                return True

    if trail_failed:
        if target_y is None:
            ref_y = _reference_surface_y(state, dim)
        # 失败也可能有位移；已到地面或位于封闭避难所时不再开挖。
        if _at_surface(cur):
            return True
        if state.is_in_sealed_shelter():
            return False
    elif (yield from _return_via_anchors(ex, state, cur, dim, _at_surface)):
        return True
    if state.world_scope() != scope or not _dry_stance(state.st):
        return False

    # 3. 若既有矿道不可通行且仍处地下，尝试安全向上开凿有界阶梯。
    if max_climb_steps > 0 and (trail_failed or is_underground_in_mine(ex, state)):
        if (yield from _climb_out_stairs(
            ex,
            state,
            target_y=target_y,
            reference_y=ref_y,
            shaft_entry=shaft_entry,
            max_steps=max_climb_steps,
            trail=trail.waypoints if trail is not None else (),
        )):
            if trail is not None:
                invalidate_mine_trails(state, reason="returned_to_surface", trail=trail)
            return True
    st, cur_final, _ = _cur_status(ex, state)
    return _dry_stance(st) and _at_surface(cur_final)


def _table_route_columns(state: State) -> set[tuple[int, int]]:
    # Reserve headroom as well as feet, including room to jump on a stair.
    columns = {(x, z) for trail in recorded_mine_waypoints(state) for x, _, z in map(block_cell, trail)}
    dim = state.world_scope()[0]
    memo = memo_for(state)
    if shaft := memo.get_mine_shaft(dimension=dim):
        columns.update((shaft[key][0], shaft[key][2]) for key in ("entry", "lowest_pos"))
    if (camp := memo.get_camp(dimension=dim)) and (entry := camp.get("mine_entry")):
        columns.add((entry[0], entry[2]))
    if (shelter := state.get_sealed_shelter()) and shelter.get("dim", "overworld") == dim:
        columns.update((x, z) for x, _, z in shelter.get("exit_cells", ()))
    return columns


def _find_adjacent_table_spot(
    ex: Executor, state: State, st: dict, *,
    clear_cover: bool = True, preserve_route: bool = False, expected_pos: Sequence[int] | None = None,
    excluded: Collection[Cell] = (),
) -> Optional[tuple[list[int], str]]:
    cur = st.get("pos") or state.pos
    x, y, z = block_cell(cur)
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

    snap = {}
    if preserve_route or has_batch_get_blocks(ex.client):
        probe = [cell for cx, cy, cz in candidates for cell in ((cx, cy, cz), (cx, cy - 1, cz))]
        if preserve_route:
            footing = (x, math.floor(cur[1] - 0.01), z)
            probe.extend((footing, (x, y, z), (x, y + 1, z)))
            # A ray to a foot-level spot can pass through the cell just above it.
            probe.extend((cx, cy + 1, cz) for cx, cy, cz in candidates)
            if excluded:
                probe.append((x, y + 2, z))
                probe.extend((x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in range(-2, 3))
        snap = get_cached_blocks(ex, probe, state=state, dimension=st.get("dimension"), force=preserve_route)
        if preserve_route:
            ground = snap.get(footing, {})
            if not is_safe_solid_floor(ground) or not _dry_block(ground):
                return None

    def observed(cell: Cell) -> dict:
        if cell in snap:
            return snap[cell]
        try:
            block = get_block_snapshot(ex.client, list(cell), force=preserve_route)
        except ApiError as exc:
            if exc.code not in ("not_loaded", "not_ready"):
                raise
            block = {}
        snap[cell] = block
        return block

    def supported(cell: Cell) -> bool:
        block = observed(cell)
        return bare(block.get("name")) in _VALID_TABLE_SUPPORTS and (not preserve_route or _dry_block(block))

    def clear(cell: Cell) -> bool:
        block = observed(cell)
        return is_clear_space(block) and _dry_block(block)

    retreat_columns: set[tuple[int, int]] = set()
    if excluded and preserve_route:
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
    for cell in candidates:
        if overlaps_player_aabb(cur, cell):
            continue
        spot = bare(observed(cell).get("name"))
        if spot not in AIR and (not clear_cover or cover is not None or spot not in PASSABLE_COVER):
            continue
        cx, cy, cz = cell
        if len(retreat_columns) == 1 and (cx, cz) in retreat_columns:
            continue
        if not supported((cx, cy - 1, cz)) and not any(
            supported((cx + ox, cy + oy, cz + oz)) for ox, oy, oz in _BLOCK_FACES if oy != -1
        ):
            continue
        if not can_reach_block(ex, st, cell, passable=_TABLE_OPEN_CELLS,
                               reject_waterlogged=preserve_route, cache=snap):
            continue
        if spot in AIR:
            return list(cell), spot
        cover = (list(cell), spot)
    return cover


def prepare_crafting_table_spot(
    ex: Executor, state: State, st: dict, *, clear_cover: bool = True,
    preserve_route: bool = False, expected_pos: Sequence[int] | None = None,
    excluded: Collection[Cell] = (),
) -> Generator[dict, None, Optional[list[int]]]:
    """Choose an adjacent supported spot, optionally reserving routes and excluding prior refusals."""
    found = _find_adjacent_table_spot(
        ex, state, st, clear_cover=clear_cover, preserve_route=preserve_route, expected_pos=expected_pos,
        excluded=excluded,
    )
    if found is None:
        return None
    pos, spot = found
    if spot in PASSABLE_COVER:
        dug = ex.dig(pos, collect=False)
        dim = bare(st.get("dimension")).strip().lower() or "overworld"
        voxel_cache_for(state).invalidate(pos, dimension=dim)
        yield rec("dig", dug, pos=pos, reason="clear_crafting_table_spot")
        _, cur, _ = _cur_status(ex, state)
        if overlaps_player_aabb(cur, pos) or _probe_name(ex, pos) not in AIR:
            return None
    return pos


def carve_crafting_table_recess(
    ex: Executor, state: State, st: dict, *, check_safety: Callable[[], None],
) -> Generator[dict, None, Optional[list[int]]]:
    """Open one backed side cell, leaving the standing floor and staircase intact."""
    origin = st.get("pos") or state.pos
    stance = block_cell(origin)
    x, y, z = stance
    dim, *_ = scope = state.world_scope()
    memo = memo_for(state)

    def backing_is_solid(blocks: dict, cells: tuple[Cell, ...]) -> bool:
        for cell in cells:
            block = blocks.get(cell, {})
            if (bare(block.get("name")) not in _TABLE_RECESS_BACKING
                    or str((block.get("properties") or {}).get("waterlogged")).lower() == "true"):
                return False
        return True

    def checked_stance() -> dict:
        check_safety()
        now = state.snapshot()
        if state.world_scope() != scope or block_cell(now.get("pos")) != stance:
            raise Replan("工作台凹位开挖期间站位变化")
        return now

    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cell = (x + dx, y, z + dz)
        if overlaps_player_aabb(origin, cell) or is_protected_cell(cell) or memo.is_blocked(cell, dimension=dim):
            continue
        # All faces except the player's dry cell must stay closed and provide a solid floor.
        sides = tuple((cell[0] + ox, y + oy, cell[2] + oz)
                      for ox, oy, oz in _BLOCK_FACES if (ox, oy, oz) != (-dx, 0, -dz))
        probe = (cell, *sides)
        blocks = get_cached_blocks(ex, probe, state=state, dimension=dim, force=True)
        block = blocks.get(cell, {})
        if (bare(block.get("name")) not in _TABLE_RECESS_ROCK or block.get("diggable") is False
                or not backing_is_solid(blocks, sides)):
            continue
        now = checked_stance()
        if (overlaps_player_aabb(now["pos"], cell)
                or not can_reach_block(ex, now, cell, reach=DIG_EYE_REACH, cache=blocks)):
            continue
        pos = list(cell)
        dug = ex.dig(pos, collect=False, stop_on=("hurt", "death"))
        yield rec("dig", dug, pos=pos, reason="carve_crafting_table_recess")
        if cause := dug.get("interrupted_by"):
            raise Replan(f"工作台凹位开挖中断：{cause}")
        now = checked_stance()
        blocks = get_cached_blocks(ex, probe, state=state, dimension=dim, force=True)
        if (bare(blocks.get(cell, {}).get("name")) in AIR and backing_is_solid(blocks, sides)
                and not overlaps_player_aabb(now["pos"], cell)
                and can_reach_block(ex, now, cell, reach=STATION_EYE_REACH, cache=blocks)):
            return pos
        return None
    return None


def _place_local_crafting_table(
    ex: Executor, state: State, *, clear_cover: bool = True,
) -> Generator[dict, None, Optional[list[int]]]:
    st, _, dim = _cur_status(ex, state)
    memo = memo_for(state)
    vc = voxel_cache_for(state)
    try:
        pos = yield from prepare_crafting_table_spot(ex, state, st, clear_cover=clear_cover)
    except Replan as err:
        code, _ = failure(err)
        if _is_preemption(err) or code not in _STEP_DIG_ERRORS:
            raise
        yield rec("dig", error_code=code, reason="clear_crafting_table_spot")
        return None
    if pos is None and best_pickaxe(state) in STONE_OR_BETTER_PICKS:
        cur = state.pos
        x, y, z = block_cell(cur)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cand = [x + dx, y, z + dz]
            if overlaps_player_aabb(cur, cand):
                continue
            sup = _probe_name(ex, (cand[0], y - 1, cand[2]))
            roof = _probe_name(ex, (cand[0], y + 2, cand[2]))
            b0 = _probe_name(ex, cand)
            b1 = _probe_name(ex, (cand[0], y + 1, cand[2]))
            if sup in SOLID_SUPPORT and roof in SOLID_SUPPORT and b0 in (AIR | SOLID_SUPPORT) and b1 in (AIR | SOLID_SUPPORT):
                for cell in ([cand[0], y + 1, cand[2]], cand):
                    if _probe_name(ex, cell) not in AIR:
                        yield from prepare_mining_pick(ex, state)
                        dug = ex.dig(cell, collect=True)
                        vc.invalidate(cell, dimension=dim)
                        yield rec("dig", dug, pos=cell, reason="carve_table_niche")
                _, cur, _ = _cur_status(ex, state)
                if overlaps_player_aabb(cur, cand):
                    continue
                if _probe_name(ex, cand) in AIR:
                    pos = cand
                break
    if pos is None:
        return None
    try:
        placed = ex.place("crafting_table", pos=pos)
    except Replan as err:
        if _is_preemption(err):
            raise
        yield rec("place", item="crafting_table", pos=pos, error_code=failure(err)[0])
        return None
    vc.invalidate(pos, dimension=dim)
    yield rec("place", placed, item="crafting_table", pos=pos, reason="temp_crafting_table")
    state.refresh_inventory(ex.client)
    if _probe_name(ex, pos) == "crafting_table":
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
        if eye_to_block_dist(st, table) > 96.0:
            continue
        pos = list(table)
        if can_reach_block(ex, st, pos, reach=STATION_EYE_REACH):
            if _probe_name(ex, pos, force=True) == "crafting_table":
                return pos
            verify_or_prune_station(ex, state, "crafting_table", pos, dimension=dim)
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
            moved = _bounded_move_to(ex, pos, rng=2, timeout=30.0)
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


def ensure_crafting_table_ready(
    ex: Executor,
    state: State,
    *,
    reserve_planks: int = 0,
    skip_nearby_scan: bool = False,
    local_only: bool = False,
) -> Generator[dict, None, Optional[list[int]]]:
    """确保工作台可用；local_only 只允许使用眼距内的台或就地放台，不调用返表。"""
    st, _, dim = _cur_status(ex, state)
    observed = {}
    if not skip_nearby_scan:
        observed = ex.client.find_blocks(types=["crafting_table"], radius=16, limit=5) or {}
    routes = None
    if local_only:
        for block in observed.get("blocks") or ():
            if (pos := block.get("pos")) and can_reach_block(ex, st, pos, reach=STATION_EYE_REACH):
                return pos
    else:
        routes = _table_route_failures(state)
        _require_table_route_scope(state, st, routes)
        nearby = [block_cell(pos) for block in observed.get("blocks") or ()
                  if isinstance(pos := block.get("pos"), list) and len(pos) == 3]
        if nearby:
            pos = yield from _approach_crafting_tables(ex, state, st, nearby, routes)
            if pos is not None:
                return pos

    underground = not local_only and is_underground_in_mine(ex, state)
    memo = memo_for(state)
    camp = None if local_only else memo.get_camp(dimension=dim)
    known_tables = set() if local_only else set(memo.stations("crafting_table", dimension=dim))
    if isinstance(camp, Mapping) and isinstance(camp.get("crafting_table"), (list, tuple)) and len(camp["crafting_table"]) >= 3:
        known_tables.add(block_cell(camp["crafting_table"]))

    # 1. 若背包已有工作台，或扣除目标配方所需木板后仍有 >=4 木板等价木材，优先就地合成并放置登记
    state.refresh_inventory(ex.client)
    table_planks = 4 + max(0, int(reserve_planks))
    can_make_local = state.count("crafting_table") >= 1 or _plank_stock(state, include_inputs=True) >= table_planks
    if not underground and not known_tables and not can_make_local:
        return None
    if can_make_local:
        if state.count("crafting_table") < 1:
            yield from _make_local_planks(ex, state, table_planks)
            yield from craft_recipe(ex, state, "crafting_table", goal_qty=1)
        if state.count("crafting_table") >= 1:
            placed_pos = yield from _place_local_crafting_table(ex, state, clear_cover=not local_only)
            if placed_pos is not None:
                if routes is None:
                    return placed_pos
                st, _, _ = _cur_status(ex, state)
                _require_table_route_scope(state, st, routes)
                if (can_reach_block(ex, st, placed_pos, reach=STATION_EYE_REACH)
                        and _probe_name(ex, placed_pos, force=True) == "crafting_table"):
                    return placed_pos
    if routes is None:
        return None

    # 2. 无法就地放台时：先沿共享主矿井/阶梯返回地表，再走向营地/已知工作台
    if underground:
        yield from return_to_surface_from_mine(ex, state)
    st, _, _ = _cur_status(ex, state)
    _require_table_route_scope(state, st, routes)
    return (yield from _approach_crafting_tables(ex, state, st, known_tables, routes))
