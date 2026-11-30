"""地下矿道回地表/营地与就地临时工作台 L2 原语。

遵守 AGENTS.md §9 全部约束：
- 纯 L2 原语，禁止 `@register`、禁止继承 `Skill`、禁止导入 `mcagent.loop`；
- 每次阻塞动作立即 `yield rec(...)`，复用 `skills.sightline` 与 `voxel_cache`。
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median
from time import monotonic
from typing import Any, Optional
from weakref import WeakKeyDictionary

from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import failure, rec
from .items import (
    AIR,
    NAV_FAIL_CODES,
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
from .mining import SOLID_SUPPORT, MiningToolUnavailable, prepare_mining_pick
from .nav import overlaps_player_aabb
from .nav_control import available as control_available, control_climb_stair
from .observations import refresh_inventory as _fresh_inventory
from .ore_ledger import pickaxe_for_ore, record_ore_observations, required_picks_for_ore
from .recipes import RECIPES, _ingredient_items, craft_recipe
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .voxel_cache import get_block_snapshot, get_cached_blocks, has_batch_get_blocks, voxel_cache_for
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
_UNSAFE_CLIMB: frozenset[str] = frozenset({
    "water", "lava", "flowing_water", "flowing_lava", "bedrock", "obsidian", "crying_obsidian", "crafting_table", "chest", "furnace",
})
_FALLING_ROOF: frozenset[str] = frozenset({"sand", "red_sand", "gravel", "water", "lava", "flowing_water", "flowing_lava"})
_LAVA_FLUIDS: frozenset[str] = frozenset({"lava", "flowing_lava"})
_BLOCK_FACES: tuple[Cell, ...] = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_ROUTE_ERRS: frozenset[str] = frozenset((*NAV_FAIL_CODES, "timeout"))
_STEP_PLACE_ERRORS = frozenset({"place_failed", "no_support", "occupied", "blocked_by_self", "out_of_reach", "protected_region"})
_STEP_DIG_ERRORS = frozenset({"dig_unconfirmed", "undiggable", "out_of_reach", "protected_region"})
_NATURAL_MINE_CEILING = (_SOFT_HAND_DIG | SOLID_SUPPORT | {"bedrock"}) - {
    "cobblestone", "cobbled_deepslate", "mossy_cobblestone", "stone_bricks",
}
_MAX_CLIMB_ABOVE_TARGET = 16
_SURFACE_ANCHOR_RADIUS = 96.0  # 水平距离，井深不影响地表锚点是否在附近。
_CEILING_SIDES = ((2, 0), (-2, 0), (0, 2), (0, -2))
_TRAIL_MOVE_TIMEOUT_S = 10.0
_TRAIL_ENTRY_COOLDOWN_S = 30.0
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


def _probe_name(ex: Executor, pos: Sequence[int], vc=None, dim: str = "overworld", *, force: bool = False) -> str:
    try:
        cell = list(pos)
        blk = (vc.get_block(ex.client, cell, dimension=dim) if vc is not None
               else get_block_snapshot(ex.client, cell, force=force))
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


def _step_touches_lava(ex: Executor, cells: Sequence[Cell], vc=None, dim: str = "overworld") -> bool:
    """检查待挖阶梯方块的六邻面是否紧邻岩浆，避免向上开阶时挖破隐蔽岩浆池。"""
    checked: set[Cell] = set()
    for cx, cy, cz in cells:
        for ox, oy, oz in _BLOCK_FACES:
            nb = (cx + ox, cy + oy, cz + oz)
            if nb in checked:
                continue
            checked.add(nb)
            if _probe_name(ex, nb, vc=vc, dim=dim) in _LAVA_FLUIDS:
                return True
    return False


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


def _recover_climb_pick(ex: Executor, state: State) -> Generator[dict, None, str | None]:
    """就地补镐；不能合成时返回原因，绝不为找工作台再次尝试返表。"""
    state.refresh_inventory(ex.client)
    if best_pickaxe(state) is not None:
        return None
    stone_tag, stone_needed = RECIPES["stone_pickaxe"].ingredients[0]
    stone_pick = sum(state.count(n) for n in _ingredient_items(stone_tag)) >= stone_needed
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
    yield from craft_recipe(ex, state, pick, table_pos=table)
    return None


def _blocked_without_pick(reason: str) -> EnvBlocked:
    return EnvBlocked(
        f"返表失镐：{reason}，不可徒手或持杂物凿石",
        missing_predicate="mine_exit_pickaxe",
        searched_volume="当前背包和站位、四向阶梯",
        wake_on="cell_or_inventory_changed",
    )


def _record_preserved_ore(state: State, cell: Sequence[int], name: str, dim: str, st: dict) -> None:
    record_ore_observations(state, ({"name": name, "pos": cell},), dimension=dim, origin=st)


def _climb_out_stairs(
    ex: Executor,
    state: State,
    *,
    target_y: float | None = None,
    reference_y: float | None = None,
    shaft_entry: Sequence[int] | None = None,
    max_steps: int = 64,
) -> Generator[dict, None, bool]:
    """在既有矿道不通时开凿有界 1×2 阶梯；失镐则先尝试就地补镐。"""
    vc = voxel_cache_for(state)
    failed_steps: set[tuple[Cell, Cell]] = set()
    no_rise_streak = 0
    last_dir: Optional[tuple[int, int]] = None
    interrupted_by_pick_loss: str | None = None
    min_target_y = target_y - 2.0 if target_y is not None else None
    limit_ref = target_y if target_y is not None else reference_y
    max_y = math.floor((limit_ref if limit_ref is not None else 62.0) + _MAX_CLIMB_ABOVE_TARGET)

    def at_surface(pos: Sequence[float]) -> bool:
        return _surface_reached(ex, pos, reference_y, min_target_y=min_target_y, shaft_entry=shaft_entry)

    for _ in range(max(1, int(max_steps))):
        st, cur, dim = _cur_status(ex, state)
        if st.get("alive") is False:
            return False
        if at_surface(cur):
            return True
        if cur[1] >= max_y:
            return False
        state.refresh_inventory(ex.client)
        pick_blocker = None
        if best_pickaxe(state) is None:
            pick_blocker = yield from _recover_climb_pick(ex, state)
            if pick_blocker is None:
                st, cur, craft_dim = _cur_status(ex, state)
                if st.get("alive") is False or craft_dim != dim:
                    return False
                interrupted_by_pick_loss = None
                if at_surface(cur):
                    return True
        can_place = total_placeable(state) >= 1
        stance = ix, fy, iz = block_cell(cur)
        failed_control = getattr(state, "_mine_control_failed_edge", None)
        if failed_control is not None and failed_control[:2] != (dim, stance):
            state._mine_control_failed_edge = failed_control = None
        chosen: Optional[tuple[Cell, bool]] = None  # (台阶承重格, 需垫块)
        ore_step: Optional[tuple[Cell, bool]] = None
        blocked_by_rock = False

        dir_order: list[tuple[int, int]] = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        if last_dir in dir_order:
            dir_order.remove(last_dir)
            dir_order.insert(0, last_dir)

        # 一次性并发预取当前阶梯四向探测与防岩浆邻面体素，把 35~45 次串行 get_block 压成 1 次批查
        if has_batch_get_blocks(getattr(ex, "client", None)):
            probe_cells: set[Cell] = {
                (ix, fy + 2, iz),
                (ix, fy + 3, iz),
                (ix + 1, fy + 2, iz), (ix - 1, fy + 2, iz),
                (ix, fy + 2, iz + 1), (ix, fy + 2, iz - 1),
            }
            for dx, dz in dir_order:
                nx, nz = ix + dx, iz + dz
                for ky in (-1, 0, 1, 2, 3):
                    probe_cells.add((nx, fy + ky, nz))
                for cy in (fy + 1, fy + 2):
                    for ox, oy, oz in _BLOCK_FACES:
                        probe_cells.add((nx + ox, cy + oy, nz + oz))
            vc.get_blocks_batch(ex.client, sorted(probe_cells), dimension=dim)

        # 不动矿优先；同类候选仍按实心台阶、垫块、原方向顺序选。
        for need_place in (False, True) if can_place else (False,):
            for dx, dz in dir_order:
                nx, nz = ix + dx, iz + dz
                step = (nx, fy, nz)
                if (stance, step) in failed_steps or vc.is_unreachable(
                    "mine_return_step", step, dimension=dim, stance_cell=stance,
                ):
                    continue
                floor_n = _probe_name(ex, (nx, fy, nz), vc=vc, dim=dim)
                if need_place:
                    if not floor_n or not is_clear_space(floor_n):
                        continue
                    sub_n = _probe_name(ex, (nx, fy - 1, nz), vc=vc, dim=dim)
                    if not is_safe_solid_floor(sub_n) or sub_n in _UNSAFE_CLIMB:
                        continue
                else:
                    # 必须校验实心立足地面（过滤 leaf_litter/short_grass/花草等地被覆盖物），避免误当台阶原地反复横跳
                    if not is_safe_solid_floor(floor_n) or floor_n in _UNSAFE_CLIMB:
                        continue
                head_n = _probe_name(ex, (ix, fy + 2, iz), vc=vc, dim=dim)
                s1_n = _probe_name(ex, (nx, fy + 1, nz), vc=vc, dim=dim)
                s2_n = _probe_name(ex, (nx, fy + 2, nz), vc=vc, dim=dim)
                roof_n = _probe_name(ex, (nx, fy + 3, nz), vc=vc, dim=dim)
                names = (head_n, s1_n, s2_n)
                if roof_n in _FALLING_ROOF or any(not n or n in _UNSAFE_CLIMB for n in names):
                    continue
                dig_cells = ((ix, fy + 2, iz), (nx, fy + 1, nz), (nx, fy + 2, nz))
                if _step_touches_lava(ex, dig_cells, vc=vc, dim=dim):
                    continue
                cuts_ore = blocked_cut = False
                for cell, name in zip(dig_cells, names):
                    is_ore = bool(required_picks_for_ore(name))
                    if is_ore and pickaxe_for_ore(state, name) is None:
                        fresh = _probe_name(ex, cell, force=True)
                        is_ore = bool(required_picks_for_ore(fresh))
                        if is_ore and (fresh == name or pickaxe_for_ore(state, fresh) is None):
                            _record_preserved_ore(state, cell, fresh, dim, st)
                            blocked_cut = True
                        name = fresh
                    cuts_ore |= is_ore
                    if not name or name in _UNSAFE_CLIMB:
                        blocked_cut = True
                    elif pick_blocker is not None and name not in _SOFT_HAND_DIG and not is_clear_space(name):
                        blocked_by_rock = blocked_cut = True
                if blocked_cut:
                    continue
                if cuts_ore:
                    if ore_step is None:
                        ore_step = (step, need_place)
                    continue
                chosen = (step, need_place)
                break
            if chosen is not None:
                break
        if chosen is None:
            chosen = ore_step
        if chosen is None:
            if blocked_by_rock and pick_blocker is not None:
                raise _blocked_without_pick(pick_blocker)
            return False
        step, need_place = chosen
        nx, _, nz = step
        edge = (stance, step)
        if need_place:
            step_cell = list(step)
            blk = pick_placeable(state)
            if not blk:
                return False
            try:
                pres = ex.place(blk, pos=step_cell)
            except Replan as err:
                if _is_preemption(err) or failure(err)[0] not in _STEP_PLACE_ERRORS:
                    raise
                yield rec("place", item=blk, pos=step_cell, error_code=failure(err)[0], reason="mine_return_climb")
                failed_steps.add(edge)
                continue
            vc.invalidate(step_cell, dimension=dim); state.refresh_inventory(ex.client)
            yield rec("place", pres, item=blk, pos=step_cell, reason="mine_return_climb")
        # 只挖非空块，并核对原地视线，避免 dig 自动寻路踏入半成品台阶。
        for cell in ([ix, fy + 2, iz], [nx, fy + 1, nz], [nx, fy + 2, nz]):
            ready = recovered = equip_attempted = False
            equipped_pick = None
            while True:
                bn = _probe_name(ex, cell, force=True)
                if is_clear_space(bn):
                    ready = True
                    break
                if not bn or bn in _UNSAFE_CLIMB or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
                    failed_steps.add(edge)
                    break
                if bn in _SOFT_HAND_DIG:
                    ready = True
                    break
                inv = _fresh_inventory(ex, state)
                is_ore = bool(required_picks_for_ore(bn))
                pick = pickaxe_for_ore(state, bn) if is_ore else best_pickaxe(state)
                if pick is None:
                    if is_ore:
                        _record_preserved_ore(state, cell, bn, dim, st)
                        failed_steps.add(edge)
                        break  # 镐级不足不补镐，保留矿块并换边。
                    if recovered:
                        interrupted_by_pick_loss = "合成后仍无镐"
                        break
                    blocker = yield from _recover_climb_pick(ex, state)
                    if blocker is not None:
                        interrupted_by_pick_loss = blocker
                        break  # 重选台阶，允许软块/空通道。
                    st, after_craft, craft_dim = _cur_status(ex, state)
                    if st.get("alive") is False or craft_dim != dim:
                        return False
                    if block_cell(after_craft) != stance:
                        break  # 合成后站位变化，重新选台阶。
                    recovered = True
                    continue
                held = bare((inv.get("held", st.get("held")) or {}).get("name"))
                if held == pick or ("held" not in inv and equipped_pick == pick):
                    ready = True
                    break
                if equip_attempted:
                    failed_steps.add(edge)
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
            if is_clear_space(bn):
                continue
            try:
                res = ex.dig(cell, collect=False)
            except Replan as err:
                if _is_preemption(err) or failure(err)[0] not in _STEP_DIG_ERRORS:
                    raise
                yield rec("dig", pos=cell, error_code=failure(err)[0], reason="mine_return_climb")
                failed_steps.add(edge)
                break
            vc.invalidate(cell, dimension=dim)
            yield rec("dig", res, pos=cell, reason="mine_return_climb")
        else:
            up = [nx + 0.5, float(fy + 1), nz + 0.5]
            direction = (nx - ix, nz - iz)
            control_edge = (dim, stance, step)
            if control_available(ex) and failed_control != control_edge:
                climbed = yield from control_climb_stair(ex, state, direction, start_cell=stance)
                if state.st.get("alive") is False:
                    return False
                if climbed:
                    last_dir = direction
                    no_rise_streak = 0
                    interrupted_by_pick_loss = None
                    continue
                if climbed is False:
                    # A failed press is local to this edge; rejections before pressing aren't stalls.
                    state._mine_control_failed_edge = control_edge
            _, after = yield from _try_move_wp(ex, state, up, reason="mine_return_climb", rng=0.4, timeout=20.0)
            # 以实测落点判定；失败或假成功时不从同一站位重试同一阶。
            if block_cell(after) == (nx, fy + 1, nz):
                last_dir = direction
                no_rise_streak = 0
                interrupted_by_pick_loss = None
            else:
                failed_steps.add(edge)
                vc.mark_unreachable("mine_return_step", step, dimension=dim, stance_cell=stance)
                no_rise_streak += 1
                if no_rise_streak >= 3:
                    return False
    st, cur_end, _ = _cur_status(ex, state)
    if st.get("alive") is False:
        return False
    if at_surface(cur_end):
        return True
    if interrupted_by_pick_loss is not None:
        raise _blocked_without_pick(interrupted_by_pick_loss)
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


def _unseal_shaft_from_inside(
    ex: Executor, state: State, dim: str, cur: Sequence[float],
) -> Generator[dict, None, tuple[bool, list[float]]]:
    """若主矿井井口已被封堵，从矿道内侧靠近封堵下方并拆开封堵后再继续返程。"""
    from .mine_shaft import unseal_shaft_entrance

    memo = memo_for(state)
    shaft = memo.get_mine_shaft(dimension=dim)
    if not isinstance(shaft, Mapping) or not shaft.get("sealed") or not shaft.get("seal_cells"):
        return False, list(cur)
    seal_cells = [block_cell(c) for c in shaft["seal_cells"]]
    lowest_seal = min(seal_cells, key=lambda c: c[1])
    if math.dist(cur, lowest_seal) > 96.0:
        return False, list(cur)
    raw_h = shaft.get("heading") or (1, 0)
    hx, hz = int(raw_h[0]), int(raw_h[1])
    candidates = (
        (lowest_seal[0], lowest_seal[1] - 1, lowest_seal[2]),
        (lowest_seal[0] + hx, lowest_seal[1] - 1, lowest_seal[2] + hz),
        (lowest_seal[0] + hx, lowest_seal[1] - 2, lowest_seal[2] + hz),
    )
    vc = voxel_cache_for(state)
    approach_cell = next(
        (c for c in candidates if _probe_name(ex, c, vc=vc, dim=dim) in AIR),
        candidates[0],
    )
    underside = [approach_cell[0] + 0.5, float(approach_cell[1]), approach_cell[2] + 0.5]
    st_now, cur_now, _ = _cur_status(ex, state)
    stance_now = st_now if st_now.get("pos") is not None else cur_now
    if eye_to_block_dist(stance_now, lowest_seal) > DIG_EYE_REACH:
        for wp in _shaft_return_waypoints(cur_now, underside):
            ok, cur_now = yield from _try_move_wp(ex, state, wp, reason="approach_shaft_seal")
            if not ok:
                break
    dug = yield from unseal_shaft_entrance(ex, state, dimension=dim, shaft=shaft)
    return dug > 0, _cur_status(ex, state)[1]


def _return_via_anchors(
    ex: Executor, state: State, cur: list[float], dim: str, at_surface: Callable[[Sequence[float]], bool],
) -> Generator[dict, None, bool]:
    memo = memo_for(state)
    vc = voxel_cache_for(state)
    shaft_init = memo.get_mine_shaft(dimension=dim)

    if (
        isinstance(shaft_init, Mapping)
        and shaft_init.get("sealed")
        and shaft_init.get("seal_cells")
        and isinstance(shaft_init.get("entry"), (list, tuple))
        and len(shaft_init["entry"]) >= 3
        and not _entry_cooling(state, shaft_init["entry"])
        and not vc.is_unreachable("mine_return_anchor", shaft_init["entry"], dimension=dim)
        and float(cur[1]) < float(shaft_init["entry"][1]) - 0.5
        and math.dist(cur, shaft_init["entry"]) <= 96.0
    ):
        unsealed, cur = yield from _unseal_shaft_from_inside(ex, state, dim, cur)
        if unsealed:
            entry_dest = [float(shaft_init["entry"][0]) + 0.5, float(shaft_init["entry"][1]), float(shaft_init["entry"][2]) + 0.5]
            _, cur = yield from _try_move_wp(ex, state, entry_dest, reason="return_primary_mine_shaft")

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
            ok, cur = yield from _try_move_wp(ex, state, wp, reason=f"return_{label}")
            if ok:
                if at_surface(cur):
                    return True
                continue
            if label == "primary_mine_shaft":
                shaft_now = memo.get_mine_shaft(dimension=dim)
                if isinstance(shaft_now, Mapping) and shaft_now.get("sealed") and shaft_now.get("seal_cells"):
                    unsealed_a, cur = yield from _unseal_shaft_from_inside(ex, state, dim, cur)
                    if unsealed_a:
                        ok_retry, cur = yield from _try_move_wp(ex, state, wps[-1], reason=f"return_{label}_direct")
                        if ok_retry and at_surface(cur):
                            return True
            if idx < len(wps) - 1 and math.dist(cur, anchor) <= 64.0:
                ok2, cur = yield from _try_move_wp(ex, state, wps[-1], reason=f"return_{label}_direct")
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
    """回溯有效矿道，首败后直走局部阶梯。"""
    st, cur, dim = _cur_status(ex, state)
    scope = state.world_scope()
    trail = _return_trail(state, cur)
    if st.get("alive") is False:
        return False
    if dim != "overworld":
        return True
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
            ok, cur = yield from _try_move_wp(ex, state, wp, reason="return_mine_trail", trail=trail)
            if state.world_scope() != scope or state.st.get("alive") is False:
                _trail_log(state)
                return False
            if not ok:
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

    # 3. 若既有矿道不可通行且仍处地下，尝试安全向上开凿有界阶梯。
    if max_climb_steps > 0 and (trail_failed or is_underground_in_mine(ex, state)):
        if (yield from _climb_out_stairs(
            ex,
            state,
            target_y=target_y,
            reference_y=ref_y,
            shaft_entry=shaft_entry,
            max_steps=max_climb_steps,
        )):
            return True
    st, cur_final, _ = _cur_status(ex, state)
    return st.get("alive") is not False and _at_surface(cur_final)


def _find_adjacent_table_spot(ex: Executor, state: State, st: dict) -> Optional[tuple[list[int], str]]:
    cur = st.get("pos") or state.pos
    x, y, z = block_cell(cur)
    probe = [[x + dx, y + dy, z + dz] for dy in (-1, 0, 1) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    if has_batch_get_blocks(getattr(ex, "client", None)):
        snap = get_cached_blocks(ex, probe, state=state, dimension=st.get("dimension"))
    else:
        snap = {}

    def observed_name(cell: Cell) -> str:
        return bare(snap[cell].get("name")) if snap.get(cell) else _probe_name(ex, cell)

    cover = None
    for dy in (0, 1):
        py = y + dy
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pos = [x + dx, py, z + dz]
            if overlaps_player_aabb(cur, pos):
                continue
            spot = observed_name((pos[0], py, pos[2]))
            if spot not in _TABLE_OPEN_CELLS or (cover is not None and spot not in AIR):
                continue
            support = observed_name((pos[0], py - 1, pos[2]))
            if support not in _VALID_TABLE_SUPPORTS and not any(
                observed_name((pos[0] + ox, py + oy, pos[2] + oz)) in _VALID_TABLE_SUPPORTS
                for ox, oy, oz in _BLOCK_FACES if oy != -1
            ):
                continue
            if not can_reach_block(ex, st, pos, passable=_TABLE_OPEN_CELLS):
                continue
            if spot in AIR:
                return pos, spot
            cover = (pos, spot)
    return cover


def prepare_crafting_table_spot(
    ex: Executor, state: State, st: dict, *, clear_cover: bool = True,
) -> Generator[dict, None, Optional[list[int]]]:
    """优先选有支撑的空气格；只有地被时清理并复查，再把坐标交给放置方。"""
    found = _find_adjacent_table_spot(ex, state, st)
    if found is None:
        return None
    pos, spot = found
    if spot in PASSABLE_COVER:
        if not clear_cover:
            return None
        dug = ex.dig(pos, collect=False)
        dim = bare(st.get("dimension")).strip().lower() or "overworld"
        voxel_cache_for(state).invalidate(pos, dimension=dim)
        yield rec("dig", dug, pos=pos, reason="clear_crafting_table_spot")
        _, cur, _ = _cur_status(ex, state)
        if overlaps_player_aabb(cur, pos) or _probe_name(ex, pos) not in AIR:
            return None
    return pos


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


def ensure_crafting_table_ready(
    ex: Executor,
    state: State,
    *,
    reserve_planks: int = 0,
    skip_nearby_scan: bool = False,
    local_only: bool = False,
) -> Generator[dict, None, Optional[list[int]]]:
    """确保工作台可用；local_only 只允许使用眼距内的台或就地放台，不调用返表。"""
    st, cur, dim = _cur_status(ex, state)
    if not skip_nearby_scan:
        observed = ex.client.find_blocks(types=["crafting_table"], radius=16, limit=5) or {}
        if local_only:
            for block in observed.get("blocks") or ():
                if (pos := block.get("pos")) and can_reach_block(ex, st, pos, reach=STATION_EYE_REACH):
                    return pos
        elif observed.get("blocks"):
            return None

    from .workstations import verify_or_prune_station

    underground = not local_only and is_underground_in_mine(ex, state)
    memo = memo_for(state)
    camp = None if local_only else memo.get_camp(dimension=dim)
    known_tables: list[list[int]] = []
    if isinstance(camp, Mapping) and isinstance(camp.get("crafting_table"), (list, tuple)) and len(camp["crafting_table"]) >= 3:
        c_camp = [int(v) for v in camp["crafting_table"][:3]]
        if verify_or_prune_station(ex, state, "crafting_table", c_camp, dimension=dim) or tuple(c_camp) in memo.stations("crafting_table", dimension=dim):
            known_tables.append(c_camp)
    for spos in () if local_only else memo.stations("crafting_table", dimension=dim):
        c = [int(v) for v in spos[:3]]
        if c in known_tables:
            continue
        if verify_or_prune_station(ex, state, "crafting_table", spos, dimension=dim) or tuple(c) in memo.stations("crafting_table", dimension=dim):
            known_tables.append(c)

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
                return placed_pos
    if local_only:
        return None

    # 2. 无法就地放台时：先沿共享主矿井/阶梯返回地表，再走向营地/已知工作台
    if underground:
        yield from return_to_surface_from_mine(ex, state)
        st, cur, dim = _cur_status(ex, state)

    for tpos in sorted(known_tables, key=lambda p: eye_to_block_dist(st, p)):
        if math.dist(cur, tpos) > 96.0:
            continue
        if not verify_or_prune_station(ex, state, "crafting_table", tpos, dimension=dim) and tuple(tpos) not in memo.stations("crafting_table", dimension=dim):
            continue
        if can_reach_block(ex, st, tpos, reach=STATION_EYE_REACH):
            return tpos
        try:
            moved = _bounded_move_to(ex, tpos, rng=2, timeout=30.0)
        except Replan as err:
            if _is_preemption(err) or failure(err)[0] not in _ROUTE_ERRS:
                raise
            yield rec("move_to", pos=tpos, error_code=failure(err)[0], reason="return_camp_table")
            continue
        yield rec("move_to", moved, pos=tpos, reason="return_camp_table")
        st, cur, dim = _cur_status(ex, state)
        if can_reach_block(ex, st, tpos, reach=STATION_EYE_REACH) or eye_to_block_dist(st, tpos) <= 16.0:
            return tpos
    return None
