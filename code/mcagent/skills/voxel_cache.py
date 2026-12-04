"""短时程体素观测缓存与目标级不可达黑名单（按 State 隔离）。

职责：
1. 吸收 `find_blocks` 返回的方块快照，供后续 `get_block` / 树干下探 / 视线清理直接命中，减少重复 RPC；
2. 自动对齐客户端方块观测版本；能归因到单次挖放时局部失效，否则丢弃旧观测；
3. 维护带 TTL 的目标级不可达黑名单（支持绑定站位格，玩家移动 >= `min_dist` 后自动清空站位黑名单）。
"""
from __future__ import annotations

import copy
import math
import threading
import time
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Optional

from ..cardhit import card_hit
from ..client import ApiError, Client, _block_update_radius, _is_falling_block, _is_local_block_error, _neighbor_cells
from .terrain_view import block_name_ttl
from .items import bare, norm_dim

Cell = tuple[int, int, int]
_MAX_CACHE_ENTRIES = 2048
_Entry = tuple[float, Optional[int], dict, bool, float]  # expiry, generation, block, full snapshot, observed_at


def _observation_ttl(block: dict, ttl: float, client_backed: bool) -> float:
    # Client's section and per-block TTLs govern live reads. This copy is only for
    # cached observation consumers (peek/observed_positions and edit attribution).
    return min(ttl, block_name_ttl(bare(block.get("name")))) if client_backed else ttl


def _counter(value: Any) -> Optional[int]:
    return value if issubclass(type(value), int) and type(value) is not bool else None


def _client_revision(client: Any) -> int:
    revision = _counter(getattr(client, "_block_cache_revision", None))
    return revision if revision is not None else _counter(getattr(client, "_block_cache_gen", None)) or 0


def _norm_dim(dimension: Any) -> str:
    # Namespaced cache keys must stay distinct from bare keys.
    return norm_dim(dimension, strip_namespace=False)


def _norm_cell(pos: Any) -> Optional[Cell]:
    if not isinstance(pos, Sequence) or isinstance(pos, (str, bytes)) or len(pos) < 3:
        return None
    out: list[int] = []
    for axis in pos[:3]:
        if isinstance(axis, bool) or not isinstance(axis, (int, float)):
            return None
        fval = float(axis)
        if not math.isfinite(fval):
            return None
        out.append(math.floor(fval))
    return (out[0], out[1], out[2])


def _norm_point3(pos: Any) -> Optional[tuple[float, float, float]]:
    if not isinstance(pos, Sequence) or isinstance(pos, (str, bytes)) or len(pos) < 3:
        return None
    out: list[float] = []
    for axis in pos[:3]:
        if isinstance(axis, bool) or not isinstance(axis, (int, float)):
            return None
        fval = float(axis)
        if not math.isfinite(fval):
            return None
        out.append(fval)
    return (out[0], out[1], out[2])


class VoxelCache:
    """线程安全的单会话体素缓存与不可达黑名单。"""

    def __init__(self, *, default_ttl_s: float = 15.0, clock=time.monotonic) -> None:
        self._default_ttl_s = max(0.0, float(default_ttl_s))
        self._clock = clock
        self._lock = threading.RLock()
        self._blocks: dict[tuple[str, int, int, int], _Entry] = {}
        self._last_client_gen: Optional[int] = None
        # key: (skill_name, dim, bx, by, bz) -> (expires_at, stance_cell_or_None)
        self._blacklist: dict[tuple[str, str, int, int, int], tuple[float, Optional[Cell]]] = {}
        self._hits: int = 0
        self._misses: int = 0
        self._ingested: int = 0

    def _sync_client_gen_locked(self, client: Any) -> int:
        gen = _client_revision(client)
        if self._last_client_gen is None:
            self._last_client_gen = gen
            # 将此前尚未绑定 gen 的 ingest 条目标记为当前代次，后续代次变化时可一并失效
            for key, (exp, tag, blk, full, at) in self._blocks.items():
                if tag is None:
                    self._blocks[key] = (exp, gen, blk, full, at)
        elif gen != self._last_client_gen:
            # 丢弃所有旧代次缓存；保留代次变化后新 ingest 的未绑定条目并绑定至新代次
            kept: dict[tuple[str, int, int, int], _Entry] = {}
            for key, (exp, tag, blk, full, at) in self._blocks.items():
                if tag is None:
                    kept[key] = (exp, gen, blk, full, at)
            self._blocks = kept
            self._last_client_gen = gen
        return gen

    def _evict_if_needed_locked(self, now: float) -> None:
        if len(self._blocks) <= _MAX_CACHE_ENTRIES:
            return
        expired = [k for k, entry in self._blocks.items() if now >= entry[0]]
        for k in expired:
            self._blocks.pop(k, None)
        while len(self._blocks) > _MAX_CACHE_ENTRIES:
            self._blocks.pop(next(iter(self._blocks)))

    def ingest_find_blocks(
        self,
        found: dict,
        *,
        dimension: str = "overworld",
        ttl_s: Optional[float] = None,
        client: Any = None,
    ) -> int:
        """吸收 `/find_blocks` 返回结果（兼容列表形态与摘要字典形态），返回入库条数。"""
        if not isinstance(found, Mapping):
            return 0
        raw_blocks = found.get("blocks")
        if not raw_blocks:
            return 0

        entries: list[dict] = []
        if isinstance(raw_blocks, Mapping):
            for name, summary in raw_blocks.items():
                if isinstance(summary, Mapping) and summary.get("nearest") is not None:
                    entries.append({"name": name, "pos": summary.get("nearest"), "dist": summary.get("dist")})
        elif isinstance(raw_blocks, Sequence) and not isinstance(raw_blocks, (str, bytes)):
            entries = [e for e in raw_blocks if isinstance(e, Mapping)]

        dim = _norm_dim(dimension)
        eff_ttl = self._default_ttl_s if ttl_s is None else max(0.0, float(ttl_s))
        if eff_ttl <= 0:
            return 0

        now = self._clock()
        expires_at = now + eff_ttl
        count = 0
        with self._lock:
            gen_tag: Optional[int] = self._sync_client_gen_locked(client) if client is not None else None
            for item in entries:
                cell = _norm_cell(item.get("pos"))
                name = bare(item.get("name"))
                if cell is None or not name:
                    continue
                payload = dict(item)
                payload["name"] = name
                payload["pos"] = list(cell)
                self._blocks[(dim, *cell)] = (expires_at, gen_tag, copy.deepcopy(payload), False, now)
                count += 1
            if count:
                self._ingested += count
                self._evict_if_needed_locked(now)
        return count

    def peek_block(self, pos, *, dimension: str, require_snapshot: bool = False,
                   max_age_s: float | None = None) -> dict:
        """Inspect live cache evidence only; max_age_s can further limit its age."""
        cell = _norm_cell(pos)
        if cell is None:
            return {}
        with self._lock:
            entry = self._blocks.get((_norm_dim(dimension), *cell))
            now = self._clock()
            if (entry is not None and now < entry[0] and (entry[3] or not require_snapshot)
                    and (max_age_s is None or now - entry[4] <= max_age_s)):
                return copy.deepcopy(entry[2])
        return {}

    def observed_positions(self, names, *, dimension: str, origin, radius: float, after: float) -> list[Cell]:
        dim, now = _norm_dim(dimension), self._clock()
        with self._lock:
            return [
                (x, y, z) for (edim, x, y, z), (expiry, _, block, _, observed_at) in self._blocks.items()
                if edim == dim and observed_at > after and expiry > now and bare(block.get("name")) in names
                and math.dist(origin, (x, y, z)) <= radius
            ]

    def get_block(
        self,
        client: Any,
        pos: Any,
        *,
        dimension: str = "overworld",
        ttl_s: float = 15.0,
        force: bool = False,
        require_snapshot: bool = False,
        name_only: bool = False,
    ) -> dict:
        """Use a cached block or fetch it; require_snapshot excludes partial find_blocks rows."""
        name_only = name_only and not require_snapshot
        cell = _norm_cell(pos)
        if cell is None:
            return get_block_snapshot(client, pos, force=force, name_only=name_only, dimension=dimension)

        dim = _norm_dim(dimension)
        key = (dim, cell[0], cell[1], cell[2])
        eff_ttl = max(0.0, float(ttl_s))
        client_backed = issubclass(type(client), Client)
        now = self._clock()

        with self._lock:
            gen_before = self._sync_client_gen_locked(client)
            if not force and eff_ttl > 0:
                entry = self._blocks.get(key)
                if entry is not None:
                    expires_at, _, cached, full, _ = entry
                    if now < expires_at:
                        if (not client_backed and full) or (not full and not require_snapshot
                                and (name_only or not cached.get("partial"))):
                            self._hits += 1
                            return copy.deepcopy(cached)
                    else:
                        self._blocks.pop(key, None)
            self._misses += 1

        res = get_block_snapshot(client, list(cell), force=force, name_only=name_only, dimension=dim)
        if eff_ttl > 0 and isinstance(res, dict) and bare(res.get("name")):
            stored_at = self._clock()
            with self._lock:
                cur_gen = _client_revision(client)
                if cur_gen == gen_before:
                    expiry = stored_at + _observation_ttl(res, eff_ttl, client_backed)
                    self._blocks[key] = (expiry, cur_gen, copy.deepcopy(res), not res.get("partial"), stored_at)
                    self._evict_if_needed_locked(stored_at)
        return copy.deepcopy(res) if isinstance(res, dict) else res

    def get_blocks_batch(
        self, client: Any, positions: Sequence[Any], *, dimension: str = "overworld",
        ttl_s: float = 15.0, force: bool = False, max_workers: int = 8,
        require_snapshot: bool = False,
        name_only: bool = False,
    ) -> dict[Cell, dict]:
        """批量查块并缓存有效快照；整批读取失败时不返回部分结果。"""
        name_only = name_only and not require_snapshot
        cells = list(dict.fromkeys(c for p in positions if (c := _norm_cell(p)) is not None))
        if not cells:
            return {}
        dim, eff_ttl, now = _norm_dim(dimension), max(0.0, float(ttl_s)), self._clock()
        client_backed = issubclass(type(client), Client)
        out, missing = {}, []
        with self._lock:
            gen_before = self._sync_client_gen_locked(client)
            for cell in cells:
                key = (dim, cell[0], cell[1], cell[2])
                if not force and eff_ttl > 0 and (entry := self._blocks.get(key)) is not None:
                    if now < entry[0]:
                        if (not client_backed and entry[3]) or (not entry[3] and not require_snapshot
                                and (name_only or not entry[2].get("partial"))):
                            self._hits += 1
                            out[cell] = copy.deepcopy(entry[2])
                            continue
                    else:
                        self._blocks.pop(key, None)
                self._misses += 1
                missing.append(cell)
        if not missing:
            return out
        fetched = client_get_blocks_batch(
            client, missing, max_workers=max_workers, use_cache=not force, name_only=name_only, dimension=dim,
        )
        stored_at = self._clock()
        with self._lock:
            cur_gen = _client_revision(client)
            for cell in missing:
                res = fetched.get(cell, {})
                out[cell] = copy.deepcopy(res) if isinstance(res, dict) else {}
                if eff_ttl > 0 and cur_gen == gen_before and isinstance(res, dict) and bare(res.get("name")):
                    expiry = stored_at + _observation_ttl(res, eff_ttl, client_backed)
                    self._blocks[(dim, *cell)] = (
                        expiry, cur_gen, copy.deepcopy(res), not res.get("partial"), stored_at,
                    )
            if eff_ttl > 0 and cur_gen == gen_before:
                self._evict_if_needed_locked(stored_at)
        return out

    def note_local_mutation(
        self, client: Any, pos: Any, *, kind: str = "dig", dimension: str = "overworld",
        gen_before: Optional[int] = None, ex: Any = None, actions_before: Optional[int] = None,
    ) -> None:
        """Attribute one successful write before the next cache read sees its revision."""
        cell = _norm_cell(pos)
        dim = _norm_dim(dimension)
        with self._lock:
            gen = _client_revision(client)
            base = self._last_client_gen
            actions = _counter(getattr(ex, "n_actions", None))
            self._last_client_gen = gen
            if (cell is None or base is None or gen != base + 1
                    or (gen_before is not None and gen_before != base)
                    or (actions_before is not None and actions is not None and actions - actions_before != 1)):
                self._blocks.clear()
                return

            x, y, z = cell
            above = self._blocks.get((dim, x, y + 1, z))
            name = bare(above[2].get("name")) if above is not None and self._clock() < above[0] else ""
            radius = 2 if kind == "fluid" else max(
                (_block_update_radius(entry[2]) for neighbor in _neighbor_cells(cell, 1)
                 if (entry := self._blocks.get((dim, *neighbor))) is not None),
                default=0,
            )
            height = 8 if not name or _is_falling_block(name) else 0
            if issubclass(type(client), Client):
                bounds = client._extend_block_invalidation(cell, gen, radius=radius, above=height)
                if bounds is None:
                    self._blocks.clear()
                    return
                radius, height = bounds
            self._invalidate_radius_locked(dim, cell, radius)
            for dy in range(radius + 1, height + 1):
                self._blocks.pop((dim, x, y + dy, z), None)

            for key, (exp, _, blk, full, at) in self._blocks.items():
                self._blocks[key] = (exp, gen, blk, full, at)

    def invalidate(self, pos: Any, *, dimension: str = "overworld") -> None:
        """使单格缓存立即失效。"""
        cell = _norm_cell(pos)
        if cell is None:
            return
        dim = _norm_dim(dimension)
        with self._lock:
            self._blocks.pop((dim, cell[0], cell[1], cell[2]), None)

    def invalidate_radius(self, pos: Any, radius: int = 1, *, dimension: str = "overworld") -> None:
        """使 `pos` 周围切比雪夫半径 `radius` 内的全部体素缓存失效。"""
        cell = _norm_cell(pos)
        if cell is None:
            return
        r = max(0, int(radius))
        dim = _norm_dim(dimension)
        with self._lock:
            self._invalidate_radius_locked(dim, cell, r)

    def _invalidate_radius_locked(self, dim: str, cell: Cell, r: int) -> None:
        bx, by, bz = cell
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    self._blocks.pop((dim, bx + dx, by + dy, bz + dz), None)

    def mark_unreachable(
        self,
        skill_name: str,
        pos: Any,
        *,
        dimension: str = "overworld",
        stance_cell: Any = None,
        ttl_s: float = 120.0,
    ) -> None:
        """将目标方块记入技能级不可达黑名单（可选绑定当前站位格）。"""
        cell = _norm_cell(pos)
        if cell is None:
            return
        eff_ttl = max(0.0, float(ttl_s))
        if eff_ttl <= 0:
            return
        dim = _norm_dim(dimension)
        stance = _norm_cell(stance_cell) if stance_cell is not None else None
        key = (str(skill_name), dim, cell[0], cell[1], cell[2])
        with self._lock:
            self._blacklist[key] = (self._clock() + eff_ttl, stance)

    def is_unreachable(
        self,
        skill_name: str,
        pos: Any,
        *,
        dimension: str = "overworld",
        stance_cell: Any = None,
    ) -> bool:
        """检查目标是否在当前有效不可达黑名单内。"""
        cell = _norm_cell(pos)
        if cell is None:
            return False
        dim = _norm_dim(dimension)
        key = (str(skill_name), dim, cell[0], cell[1], cell[2])
        now = self._clock()
        with self._lock:
            entry = self._blacklist.get(key)
            if entry is None:
                return False
            expires_at, recorded_stance = entry
            if now >= expires_at:
                self._blacklist.pop(key, None)
                return False
            if stance_cell is not None and recorded_stance is not None:
                queried = _norm_cell(stance_cell)
                if queried is not None and queried != recorded_stance:
                    return False
            return True

    def clear_stance_blacklist_if_moved(self, cur_pos: Any, *, min_dist: float = 6.0) -> bool:
        """当玩家距站位黑名单记录点移动达到 `min_dist` 格时，清理对应站位黑名单条目。"""
        pt = _norm_point3(cur_pos)
        if pt is None:
            return False
        threshold = max(0.0, float(min_dist))
        now = self._clock()
        removed = False
        with self._lock:
            for key, (expires_at, recorded_stance) in list(self._blacklist.items()):
                if now >= expires_at:
                    self._blacklist.pop(key, None)
                    continue
                if recorded_stance is None:
                    continue
                stance_pt = (recorded_stance[0] + 0.5, float(recorded_stance[1]), recorded_stance[2] + 0.5)
                if math.dist(pt, stance_pt) >= threshold:
                    self._blacklist.pop(key, None)
                    removed = True
        return removed

    def stats(self) -> dict[str, int]:
        """返回缓存命中/未命中/吸收与当前有效黑名单统计。"""
        now = self._clock()
        with self._lock:
            expired = [k for k, (exp, _) in self._blacklist.items() if now >= exp]
            for k in expired:
                self._blacklist.pop(k, None)
            return {
                "hits": self._hits,
                "misses": self._misses,
                "ingested": self._ingested,
                "blacklisted": len(self._blacklist),
            }


def has_batch_get_blocks(client: Any) -> bool:
    """判断 client 是否显式提供可用的 get_blocks_batch（自动过滤未配置的 Mock 子属性）。"""
    if client is None:
        return False
    if hasattr(client, "_mock_children") and "get_blocks_batch" not in getattr(client, "__dict__", {}) and "get_blocks_batch" not in getattr(client, "_mock_children", {}):
        return False
    return callable(getattr(client, "get_blocks_batch", None))


def get_block_snapshot(
    client: Any, pos: Any, *, force: bool = False, name_only: bool = False, dimension: str | None = None,
) -> dict:
    if issubclass(type(client), Client):
        return client.get_block(pos, max_age_s=0 if force else None, name_only=name_only, dimension=dimension)
    return client.get_block(pos)


def client_get_blocks_batch(
    client: Any, positions: Sequence[Any], *, max_workers: int = 8, use_cache: bool = True,
    name_only: bool = False, dimension: str | None = None,
) -> dict[Cell, dict]:
    """统一批量查块入口；无批量接口时串行读取，单格错误才返回空条目。"""
    cells = list(dict.fromkeys(c for p in positions if (c := _norm_cell(p)) is not None))
    if not cells:
        return {}
    if issubclass(type(client), Client):
        return client.get_blocks_batch(cells, max_workers=max_workers, use_cache=use_cache,
                                       name_only=name_only, dimension=dimension)
    if has_batch_get_blocks(client):
        try:
            raw = client.get_blocks_batch(cells, max_workers=max_workers, use_cache=use_cache)
        except TypeError:
            raw = client.get_blocks_batch(cells)
        if isinstance(raw, Mapping):
            out = {nk: (dict(v) if isinstance(v, Mapping) else {}) for k, v in raw.items() if (nk := _norm_cell(k)) is not None}
            return {cell: out.get(cell, {}) for cell in cells}
    out: dict[Cell, dict] = {}
    for cell in cells:
        try:
            res = get_block_snapshot(client, list(cell), force=not use_cache, name_only=name_only, dimension=dimension)
            out[cell] = dict(res) if isinstance(res, Mapping) else {}
        except ApiError as err:
            if not _is_local_block_error(err):
                card_hit("C-288", "串行查块上抛批次错误，不返回空方块")
                raise
            out[cell] = {}
    return out


_REGISTRY_LOCK = threading.Lock()
_CACHES: weakref.WeakKeyDictionary[Any, VoxelCache] = weakref.WeakKeyDictionary()
_FALLBACK_CACHE: Optional[VoxelCache] = None


def voxel_cache_for(state: Any) -> VoxelCache:
    """获取与指定 `State` 绑定的 `VoxelCache` 实例；同一 `state` 始终返回同一对象。"""
    global _FALLBACK_CACHE
    with _REGISTRY_LOCK:
        if state is None:
            if _FALLBACK_CACHE is None:
                _FALLBACK_CACHE = VoxelCache()
            return _FALLBACK_CACHE
        try:
            cache = _CACHES.get(state)
            if cache is None:
                cache = VoxelCache()
                _CACHES[state] = cache
            return cache
        except TypeError:
            if _FALLBACK_CACHE is None:
                _FALLBACK_CACHE = VoxelCache()
            return _FALLBACK_CACHE


def get_cached_blocks(
    ex: Any, positions: Sequence[Any], *, state: Any = None, dimension: Optional[str] = None, force: bool = False,
) -> dict[Cell, dict]:
    """Read full snapshots from the current session and dimension."""
    client = getattr(ex, "client", None)
    if client is None:
        return {}
    if state is None:
        state = getattr(ex, "state", None)
    status = getattr(state, "st", None)
    if not isinstance(status, Mapping):
        # Stateless adapters cannot share observations safely.
        return client_get_blocks_batch(client, positions, use_cache=not force)
    return voxel_cache_for(state).get_blocks_batch(
        client, positions, dimension=dimension or status.get("dimension") or "overworld",
        force=force, require_snapshot=True,
    )


@contextmanager
def track_local_mutation(
    ex: Any, state: Any, pos: Any, *, kind: str = "dig", dimension: str = "overworld",
) -> Iterator[None]:
    """Bracket one Executor action; failed actions resynchronize on the next cache read."""
    client = ex.client
    actions_before = _counter(getattr(ex, "n_actions", None))
    gen_before = _client_revision(client)
    yield
    voxel_cache_for(state).note_local_mutation(
        client, pos, kind=kind, dimension=dimension,
        gen_before=gen_before, ex=ex, actions_before=actions_before,
    )


def reset_all_voxel_caches() -> None:
    """清空所有已注册的 `VoxelCache`（主要用于单测隔离与新一局重置）。"""
    global _FALLBACK_CACHE
    with _REGISTRY_LOCK:
        _CACHES.clear()
        _FALLBACK_CACHE = None
