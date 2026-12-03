"""Shared T2–T4 observations and action primitives; no registered skills."""
from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence

from ..cardhit import card_hit
from ..runtime import EnvBlocked, EnvironmentWake, Executor, Replan, State
from .base import rec
from .items import bare
from .sightline import Cell, Point3, block_cell, feet_pos
from .voxel_cache import voxel_cache_for
from .workstations import record_placed_station

DimensionSource = State | Mapping[str, object]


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
