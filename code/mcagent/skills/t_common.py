"""Shared T2–T4 observations and action primitives; no registered skills."""
from __future__ import annotations

import math
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from typing import Any, ParamSpec, TypeVar

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, EnvironmentWake, Executor, Replan, State
from .base import failure, rec
from .field import _NEW_MINE_SUPPORT, _PASSABLE, _cell, _is_safe_support, _standable_cell, _state_dim
from .interaction import _clear_posture
from .items import SkillTerrain, bare, standing_cells
from .observations import observation_state
from .reach_check import move_or_fallback
from .sightline import (
    DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH, Cell, Point3, block_cell,
    can_reach_block, eye_to_block_dist, eye_to_point_dist, feet_pos,
)
from .voxel_cache import voxel_cache_for
from .workstations import record_placed_station

DimensionSource = State | Mapping[str, object]
P = ParamSpec("P")
T = TypeVar("T")

_MELEE_WEAPONS = (
    "netherite_sword", "diamond_sword", "iron_sword", "stone_sword",
    "netherite_axe", "diamond_axe", "iron_axe", "stone_axe", "mace", "wooden_sword",
)
_MELEE_WITH_TRIDENT = ("trident", *_MELEE_WEAPONS)


def _dimension_value(source: DimensionSource) -> object:
    st = source if isinstance(source, Mapping) else getattr(source, "st", None)
    return st.get("dimension") if st is not None else None


def raw_skill_dim(source: DimensionSource) -> str:
    """Preserve the raw /status key for namespace-sensitive consumers."""
    return str(_dimension_value(source) or "overworld")


def normalized_skill_dim(source: DimensionSource) -> str:
    """Strip the namespace, trim and lowercase without rewriting aliases."""
    return bare(_dimension_value(source)).strip().lower() or "overworld"


def skill_dim(state_or_dict: DimensionSource, *, canonical_nether: bool = False) -> str:
    """Read a bare dimension key, or normalize it and fold the Nether alias."""
    if not canonical_nether:
        return bare(_dimension_value(state_or_dict)) or "overworld"
    dim = normalized_skill_dim(state_or_dict)
    if dim == "nether":
        card_hit("C-620", "共用维度辅助归一化下界别名")
        return "the_nether"
    return dim


def portal_skill_dim(source: DimensionSource) -> str:
    """Dimension identity for skills which historically folded both aliases."""
    dim = skill_dim(source, canonical_nether=True)
    if dim == "end":
        card_hit("C-620", "共用维度辅助归一化末地别名")
        return "the_end"
    return dim


def cell_point(cell: Cell) -> Point3:
    """Stand at the horizontal center of the cell, at foot height."""
    return (cell[0] + 0.5, float(cell[1]), cell[2] + 0.5)  # card_hit: 无（纯坐标转换）


def cell_overlaps(cell: Cell, pos_or_st: Sequence[float] | Mapping[str, object]) -> bool:
    """Check the player's column within one vertical block of their feet."""
    pos = feet_pos(pos_or_st) if isinstance(pos_or_st, Mapping) else pos_or_st
    x, y, z = block_cell(pos)
    return cell[0] == x and cell[2] == z and abs(cell[1] - y) <= 1  # card_hit: 无（原几何判定不变）


def require_scan_ready(scan: dict) -> dict:
    if scan.get("ready") is False:
        card_hit("C-620", "共用扫描检查在未就绪时重规划")
        raise Replan("世界加载尚未就绪（ready=false）")
    return scan


def gate_ready(
    state: State, ok: bool, msg: str, *, guard: Callable[[State], str] | None = None,
) -> str:
    if not state.ready:
        card_hit("C-885", "共用门禁拒绝未就绪世界")
        return "世界尚未就绪（ready=false）"
    if guard is not None and (reason := guard(state)):
        card_hit("C-885", "共用门禁保留技能特定止损原因")
        return reason
    if not ok:
        card_hit("C-885", "共用门禁返回原技能前置缺失原因")
        return msg
    return ""


def is_preemption(exc: BaseException) -> bool:
    if failure(exc)[0] in ("replan", "interrupted") or "抢占" in str(exc):
        card_hit("C-750", "共用判断识别技能抢占")
        return True
    return False


def obs_call(fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    try:
        result = fn(*args, **kwargs)
    except ApiError as exc:
        if exc.code in ("not_ready", "not_loaded"):
            card_hit("C-750", "共用观察将未加载错误转为重规划")
            raise Replan("世界加载尚未就绪（not_ready）") from exc
        raise
    if isinstance(result, Mapping) and result.get("ready") is False:
        card_hit("C-750", "共用观察拒绝未就绪回执")
        raise Replan("世界加载尚未就绪（ready=false）")
    return result


def scan_blocks(ex: Executor, types: Sequence[str], *, radius: int, limit: int) -> list[dict]:
    result = obs_call(ex.client.find_blocks, types=[bare(t) for t in types], radius=radius, limit=limit)
    rows = result.get("blocks") if isinstance(result, Mapping) else result
    if isinstance(rows, Mapping):
        card_hit("C-750", "共用方块扫描解析摘要")
        return [{"name": bare(k), "pos": list(block_cell(v["nearest"])), "dist": v.get("dist")}
                for k, v in rows.items() if isinstance(v, Mapping) and v.get("nearest")]
    blocks = [{**b, "name": bare(b.get("name")), "pos": list(block_cell(b["pos"]))}
              for b in (rows or ()) if isinstance(b, Mapping) and b.get("pos")]
    if blocks:
        card_hit("C-750", "共用方块扫描解析明细")
    return blocks


def scan_entities(
    ex: Executor, *, radius: int, types: Sequence[str] | None = None, server_filter: bool = True,
) -> list[dict]:
    """Keep local filtering even for callers that also pass types to the server."""
    if server_filter:
        wanted_types = [bare(t) for t in types] if types else None
        rows = obs_call(ex.client.get_entities, radius=radius, types=wanted_types).get("entities")
        wanted = set(wanted_types) if wanted_types else None
    else:
        result = obs_call(ex.client.get_entities, radius=radius)
        rows = result.get("entities") if isinstance(result, Mapping) else result
        wanted = {bare(t) for t in types} if types else None
    entities = [dict(e) for e in (rows or ()) if isinstance(e, Mapping) and type(e.get("id")) is int
                and e.get("pos") and (not wanted or bare(e.get("name")) in wanted or bare(e.get("type")) in wanted)]
    if entities:
        card_hit("C-750", "共用实体扫描筛出有效目标")
    return entities


def _inventory_rows(state: State, *, include_armor: bool = False) -> Iterator[Any]:
    inv = state.inventory or {}
    armor = inv.get("armor") if include_armor else None
    return chain(inv.get("items") or (), (inv.get("held"), inv.get("offhand")),
                 armor.values() if isinstance(armor, Mapping) else ())


def inv_entries(state: State, *, include_armor: bool = False) -> Iterator[Mapping[str, Any]]:
    """Iterate named, positive stacks, in inventory/hand/offhand/armor order."""
    rows = (r for r in _inventory_rows(state, include_armor=include_armor)
            if isinstance(r, Mapping) and bare(r.get("name")) and (r.get("count", 1) or 0) >= 1)
    if (first := next(rows, None)) is not None:
        card_hit("C-750", "共用背包遍历取出有效堆叠")
        yield first
        yield from rows


def inv_dict_entries(state: State) -> list[dict]:
    """Raw inventory/hand dictionaries for callers that count by name themselves."""
    entries = [r for r in _inventory_rows(state) if isinstance(r, dict)]
    if entries:
        card_hit("C-750", "共用背包遍历保留考古原始字典")
    return entries


def inv_names(state: State, *, dict_only: bool = False) -> list[str]:
    row_type = dict if dict_only else Mapping
    names = list(dict.fromkeys(n for row in _inventory_rows(state)
                               if isinstance(row, row_type) and (n := bare(row.get("name")))))
    if names:
        card_hit("C-750", "共用背包遍历按首次出现顺序去重物品名")
        if dict_only:
            card_hit("C-811", "速成技能复用按原有字典口径去重的背包物品名")
    return names


def pick_melee(
    state: State, *, allow_trident: bool = False, normalized_stacks: bool = False,
) -> str | None:
    """Prefer ranked weapons; ominous combat falls back to normalized positive stacks."""
    ranked = _MELEE_WITH_TRIDENT if allow_trident else _MELEE_WEAPONS
    for name in ranked:
        if state.count(name) >= 1:
            card_hit("C-885", "共用近战选择命中原武器优先表")
            return name
    rows = list(inv_entries(state)) if normalized_stacks else inv_dict_entries(state)
    for row in rows:
        name = bare(row.get("name"))
        if normalized_stacks:
            name = name.lower()
        elif not name or state.count(name) < 1:
            continue
        if name.endswith(("_sword", "_axe")) or name == "mace" or (allow_trident and name == "trident"):
            card_hit("C-885", "共用近战选择按原堆叠口径找到备用武器")
            return name
    return None


def stack_ench_level(stack: Mapping[str, Any], ench_id: str) -> int:
    target, enchants = bare(ench_id).lower(), stack.get("enchantments")
    if isinstance(enchants, Mapping):
        for key, level in enchants.items():
            if bare(key).lower() == target and type(level) is int:
                card_hit("C-750", "共用附魔读取键值等级")
                return level
    elif isinstance(enchants, Iterable) and not isinstance(enchants, (str, bytes)):
        for row in enchants:
            if not isinstance(row, Mapping):
                continue
            level = row.get("level") if row.get("level") is not None else row.get("lvl")
            if bare(row.get("name") or row.get("id")).lower() == target and type(level) is int:
                card_hit("C-750", "共用附魔读取记录等级")
                return level
    return 0


def reset_posture(
    ex: Executor, state: State, *, force: bool = False, release_jump: bool = False,
    update_status: bool = True, suppress_errors: bool = True,
) -> None:
    """Release only the caller's keys, with its existing snapshot/error policy."""
    st = state.st or {}
    if not (force or st.get("sneaking") or st.get("blocking") or (release_jump and st.get("jumping"))):
        return
    card_hit("C-750", "共用姿态收尾实际释放按键")
    try:
        _clear_posture(ex, state, sneak=False, shield=False, jump=False if release_jump else None)
        if update_status and (not suppress_errors or isinstance(state.st, dict)):
            if release_jump:
                state.st.update(sneaking=False, blocking=False, jumping=False)
            else:
                state.st.update(sneaking=False, blocking=False)
    except Exception:
        if not suppress_errors:
            raise


def _nearby_cells(center: Cell, radius: int, heights: tuple[int, ...]) -> Iterator[Cell]:
    x, y, z = center
    return ((x + dx, y + dy, z + dz) for dy in heights
            for dx in range(-radius, radius + 1) for dz in range(-radius, radius + 1))


_STAND_HEIGHTS = (0, -1, 1, -2, 2)
_BLOCK_STAND_ROUTE = "t_common_block_approach"
_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def section_standable_cell(ex: Executor, terrain: SkillTerrain, cell: Cell) -> bool:
    x, y, z = cell
    if (state := observation_state(ex)) is not None:
        dim = _state_dim(state)
        if state.is_known_fire_cell(cell, dim) or state.is_known_fire_cell((x, y + 1, z), dim):
            # A remembered fire landing must be actively rechecked, not read from the section.
            return _standable_cell(ex, cell)
    floor = terrain.name((x, y - 1, z))
    if not _is_safe_support(floor) or not all(terrain.geometry_name((x, y + dy, z)) in _PASSABLE for dy in (0, 1)):
        return False
    if floor in _NEW_MINE_SUPPORT:
        card_hit("C-442", "局部站位通过新增地下岩石承重与净空检查")
    return True


def find_retreat(
    ex: Executor, state_or_st: State | Mapping[str, Any], away_from: Sequence[float],
) -> Point3 | list[float] | None:
    """Find a same-level cardinal retreat; only a State input requests fresh status."""
    from_snapshot = isinstance(state_or_st, Mapping)
    st = state_or_st if from_snapshot else state_or_st.refresh_status(ex.client, max_age_s=0)
    dest = find_level_retreat(ex, st["pos"], away_from)
    return list(dest) if from_snapshot and dest is not None else dest


def find_level_retreat(ex: Executor, pos: Sequence[float], away_from: Sequence[float]) -> Point3 | None:
    """Select a supported same-height neighbor from an already observed position."""
    ox, oy, oz = start = _cell(pos)
    candidates = [(ox + dx, oy, oz + dz) for dx, dz in _CARDINALS]
    candidates.sort(key=lambda c: math.dist(cell_point(c), away_from), reverse=True)
    # A same-level cardinal step visits exactly the start and destination, with no corner cells.
    terrain = SkillTerrain(ex, standing_cells((start, *candidates)))
    dest = None
    if section_standable_cell(ex, terrain, start):
        dest = next((cell_point(c) for c in candidates if section_standable_cell(ex, terrain, c)), None)
    if terrain.used_section:
        card_hit("C-489", "同高撤离使用分节地形复核起点与相邻站位")
    if dest is not None:
        card_hit("C-885", "共用撤退选点确认同高安全站位")
    return dest


def _block_approach_cells(ex: Executor, target: Cell, *, reach: float, section_hit: str) -> list[Cell]:
    tx, ty, tz = target
    cells = [c for c in _nearby_cells(target, 3, _STAND_HEIGHTS)
             if not (c[0] == tx and c[2] == tz and abs(c[1] - ty) <= 1)]
    terrain = SkillTerrain(ex, standing_cells(cells))
    stands = [c for c in cells if terrain.is_standable(c)
              and can_reach_block(ex, cell_point(c), target, reach=reach)]
    if stands:
        card_hit("C-750", "共用方块接近筛出承重站位")
        if terrain.used_section:
            card_hit("C-489", section_hit)
    return stands


def find_block_approach_cell(
    ex: Executor, target: Cell, st: Mapping[str, Any], *, reach: float, section_hit: str,
) -> Cell | None:
    """Find the nearest supported stand within eye reach and line of sight."""
    origin = feet_pos(st)
    return min(_block_approach_cells(ex, target, reach=reach, section_hit=section_hit),
               key=lambda c: math.dist(cell_point(c), origin), default=None)


def standable_near(ex: Executor, target: Sequence[float], origin: Sequence[float], radius: int = 3) -> Cell | None:
    """For moving entities or lure waypoints, prefer the stand nearest the observed point."""
    cells = list(_nearby_cells(block_cell(target), radius, _STAND_HEIGHTS))
    terrain = SkillTerrain(ex, standing_cells(cells))

    def rank(cell: Cell) -> tuple[float, float]:
        point = cell_point(cell)
        return math.dist(point, target), math.dist(point, origin)

    stand = min((c for c in cells if terrain.is_standable(c)), key=rank, default=None)
    if stand is not None:
        card_hit("C-811", "群系或速成技能复用实体站位筛选")
        if terrain.used_section:
            card_hit("C-489", "区块段筛选实体接近或引诱路点")
    return stand


def find_place_cell(
    ex: Executor, st: dict, *, radius: int = 3, height: int = 1, want_side_air: bool = False,
    prefer_station_reach: bool = False,
) -> Cell | None:
    """Find a supported placement column; quick skills prioritize station reach and optional side air."""
    origin = st["pos"]
    cells = [c for c in _nearby_cells(block_cell(origin), radius, (0, -1, 1))
             if not cell_overlaps(c, origin)]
    footprint = ((x, y + h, z) for x, y, z in cells for h in range(-1, height))
    sides = ((x + dx, y, z + dz) for x, y, z in cells for dx, dz in _CARDINALS) if want_side_air else ()
    terrain = SkillTerrain(ex, chain(footprint, sides))
    reach_limits = (STATION_EYE_REACH, DIG_EYE_REACH) if prefer_station_reach else (DIG_EYE_REACH,)
    for reach in reach_limits:
        best, best_rank = None, None
        for c in cells:
            x, y, z = c
            if not terrain.is_floor((x, y - 1, z)) or not all(
                terrain.is_air(at) and not cell_overlaps(at, origin) for at in ((x, y + h, z) for h in range(height))
            ):
                continue
            if not can_reach_block(ex, st, c, reach=reach):
                continue
            if height > 1 and not can_reach_block(ex, st, (x, y + height - 1, z), reach=DIG_EYE_REACH):
                continue
            side_blocked = want_side_air and not any(terrain.is_air((x + dx, y, z + dz)) for dx, dz in _CARDINALS)
            # Biome skills kept scan order on ties; quick skills used coordinate order.
            rank = (side_blocked, eye_to_block_dist(st, c), c if prefer_station_reach else ())
            if best_rank is None or rank < best_rank:
                best, best_rank = c, rank
        if best is not None:
            card_hit("C-811", "群系或速成技能复用有承重和净空的放置位")
            if terrain.used_section:
                card_hit("C-489", "区块段筛选速成技能放置位" if prefer_station_reach
                         else "群系技能放置点使用分节地形筛选")
            return best
    return None


def approach_block_cell(
    ex: Executor, state: State, cell: Cell, *, reach: float = STATION_EYE_REACH,
) -> Generator[dict, None, dict]:
    return (yield from _approach_block(ex, state, cell, reach=reach))


def approach_interaction_block(
    ex: Executor, state: State, cell: Cell, *, reach: float = STATION_EYE_REACH,
) -> Generator[dict, None, dict]:
    """Biome/quick interaction contract: dig-range fallback and EnvBlocked on missing stands."""
    return (yield from _approach_block(ex, state, cell, reach=reach, fallback_reach=DIG_EYE_REACH))


def _approach_block(
    ex: Executor, state: State, cell: Cell, *, reach: float, fallback_reach: float | None = None,
) -> Generator[dict, None, dict]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if can_reach_block(ex, st, cell, reach=reach) and not cell_overlaps(cell, st):
        return st
    cache, dim = voxel_cache_for(state), raw_skill_dim(st)
    attempted: set[Cell] = set()
    last_error = None
    reach_limits = (reach, fallback_reach) if fallback_reach is not None and fallback_reach > reach else (reach,)

    def reached(status: dict) -> bool:
        if fallback_reach is not None:
            return eye_to_block_dist(status, cell) <= fallback_reach
        return not cell_overlaps(cell, status) and can_reach_block(ex, status, cell, reach=reach)

    for reach_limit in reach_limits:
        stands = _block_approach_cells(ex, cell, reach=reach_limit, section_hit="区块段筛选方块接近站位")
        origin = feet_pos(state.st)
        for stand in sorted(stands, key=lambda c: math.dist(cell_point(c), origin)):
            if stand in attempted:
                continue
            stance = block_cell(state.pos)
            if cache.is_unreachable(_BLOCK_STAND_ROUTE, stand, dimension=dim, stance_cell=stance):
                card_hit("C-811", "跳过当前脚格上已冷却的方块接近站位")
                continue
            attempted.add(stand)
            card_hit("C-811", "方块接近改走有界导航，不开凿或垫高")
            result = yield from move_or_fallback(
                ex, state, cell_point(stand), purpose=_BLOCK_STAND_ROUTE, rng=1,
                allow_edits=False, reached=reached,
            )
            if result["ok"]:
                st = state.st
                if reached(st):
                    return st
                msg = "后仍超出眼距" if fallback_reach is not None else "后仍不可达"
                last_error = Replan(f"接近目标方块 {list(cell)} {msg}")
            else:
                last_error = result["error"]
            cache.mark_unreachable(_BLOCK_STAND_ROUTE, stand, dimension=dim, stance_cell=stance)
            card_hit("C-811", "接近未成功，冷却此站位并继续筛选其他站位")
    if last_error is not None:
        raise last_error
    if fallback_reach is not None:
        raise chunk_env_blocked(f"目标方块 {list(cell)} 附近无安全可达站位", "standable_approach", "目标附近 3 格")
    card_hit("C-750", "共用方块接近拒绝无承重站位")
    raise Replan(f"目标方块 {list(cell)} 附近无实心承重站位，防坠落中止接近")


def approach_entity(
    ex: Executor, state: State, ent: Mapping[str, Any], *, reach: float = ENTITY_EYE_REACH,
    stand_radius: int | None = None, wide: bool = False,
) -> Generator[dict, None, dict]:
    st = state.refresh_status(ex.client, max_age_s=0)
    distance = eye_to_point_dist(st, ent["pos"])
    if distance <= reach:
        return st
    stand = standable_near(ex, ent["pos"], st["pos"], stand_radius) if stand_radius is not None else None
    if wide and distance > 32:
        if stand is None:
            raise Replan("远距实体附近未确认安全站位")
        card_hit("C-1081", "扩大搜索后沿已观察航点接近远距实体")
        moved = yield from move_or_fallback(
            ex, state, cell_point(stand), purpose="wide_entity_approach", rng=1, allow_edits=False,
            max_direct_dy=4, reached=lambda s: eye_to_point_dist(s, ent["pos"]) <= reach,
        )
        if not moved["ok"]:
            raise moved["error"]
        return state.st
    dest = list(cell_point(stand)) if stand is not None else [float(v) for v in ent["pos"]]
    card_hit("C-750", "共用实体接近发出一次移动")
    yield rec("move_to", ex.move_to(pos=dest, rng=2), pos=dest)
    return state.refresh_status(ex.client, max_age_s=0)


def chunk_env_blocked(msg: str, pred: str, vol: str, *, wake_on: EnvironmentWake = "chunk_moved") -> EnvBlocked:
    blocked = EnvBlocked(msg, missing_predicate=pred, searched_volume=vol, wake_on=wake_on)
    card_hit("C-620", "共用辅助生成环境阻塞证据")  # card_hit 在入口：仅在技能已判定环境阻塞时调用
    return blocked


def equip_hand_if_needed(ex: Executor, state: State, item: str) -> Generator[dict, None, None]:
    held = (state.inventory or {}).get("held") or (state.st or {}).get("held") or {}
    name = bare(item)
    if bare(held.get("name")) != name:
        card_hit("C-620", "共用手持辅助实际换装")
        yield rec("equip", ex.equip(name, "hand"), item=name, slot="hand")


def place_station_cell(
    ex: Executor, state: State, item: str, cell: Cell, *,
    dimension_of: Callable[[State], str] = skill_dim, record_station: bool = True,
    retries: int | None = None, stop_on: tuple[str, ...] | None = None,
) -> Generator[dict, None, None]:
    """Place once, invalidate the caller's cache key, and optionally record the station."""
    options = {}
    if retries is not None:
        options["retries"] = retries
    if stop_on is not None:
        options["stop_on"] = stop_on
    receipt = ex.place(item, list(cell), **options)
    dim = dimension_of(state)
    voxel_cache_for(state).invalidate(cell, dimension=dim)
    if record_station:
        record_placed_station(state, item, cell, dimension=dim)
    card_hit("C-620", "共用放置：缓存失效并走工作站记账" if record_station else "共用放置：仅做缓存失效")
    yield rec("place", receipt, item=item, pos=list(cell))
