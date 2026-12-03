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
from .interaction import _clear_posture
from .items import SkillTerrain, bare, standing_cells
from .sightline import (
    ENTITY_EYE_REACH, STATION_EYE_REACH, Cell, Point3, block_cell,
    can_reach_block, eye_to_point_dist, feet_pos,
)
from .voxel_cache import voxel_cache_for
from .workstations import record_placed_station

DimensionSource = State | Mapping[str, object]
P = ParamSpec("P")
T = TypeVar("T")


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


def inv_names(state: State) -> list[str]:
    names = list(dict.fromkeys(n for row in _inventory_rows(state)
                               if isinstance(row, Mapping) and (n := bare(row.get("name")))))
    if names:
        card_hit("C-750", "共用背包遍历按首次出现顺序去重物品名")
    return names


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


def find_block_approach_cell(
    ex: Executor, target: Cell, st: Mapping[str, Any], *, reach: float, section_hit: str,
) -> Cell | None:
    """Find the nearest supported stand within eye reach and line of sight."""
    tx, ty, tz = target
    cells = [(tx + dx, ty + dy, tz + dz) for dy in (0, -1, 1, -2, 2)
             for dx in range(-3, 4) for dz in range(-3, 4)
             if not (dx == 0 and dz == 0 and abs(dy) <= 1)]
    terrain = SkillTerrain(ex, standing_cells(cells))
    origin = feet_pos(st)
    best = min((c for c in cells if terrain.is_standable(c)
                and can_reach_block(ex, cell_point(c), target, reach=reach)),
               key=lambda c: math.dist(cell_point(c), origin), default=None)
    if best is not None:
        card_hit("C-750", "共用方块接近筛出承重站位")
        if terrain.used_section:
            card_hit("C-489", section_hit)
    return best


def approach_block_cell(
    ex: Executor, state: State, cell: Cell, *, reach: float = STATION_EYE_REACH,
) -> Generator[dict, None, dict]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if can_reach_block(ex, st, cell, reach=reach) and not cell_overlaps(cell, st):
        return st
    best = find_block_approach_cell(ex, cell, st, reach=reach, section_hit="区块段筛选高处接近站位")
    if best is None:
        card_hit("C-750", "共用方块接近拒绝无承重站位")
        raise Replan(f"目标方块 {list(cell)} 附近无实心承重站位，防坠落中止接近")
    dest = list(cell_point(best))
    yield rec("move_to", ex.move_to(pos=dest, rng=1), pos=dest)
    return state.refresh_status(ex.client, max_age_s=0)


def approach_entity(
    ex: Executor, state: State, ent: Mapping[str, Any], *, reach: float = ENTITY_EYE_REACH,
) -> Generator[dict, None, dict]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if eye_to_point_dist(st, ent["pos"]) <= reach:
        return st
    dest = [float(v) for v in ent["pos"]]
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
