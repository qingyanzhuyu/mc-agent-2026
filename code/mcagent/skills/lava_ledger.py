"""Dimension-local clusters of observed lava; the ledger never reads terrain."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import product
import math
from typing import Any

from ..cardhit import card_hit
from .items import norm_dim
from .sightline import Cell, Point3


LAVA_BLOCKS = frozenset({"lava", "lava_cauldron"})
LAVA_CATEGORIES = frozenset({"lava", "lava_source"})
ROUTE_KINDS = frozenset({"surface", "mine", "stairs", "nether", "cave"})
_POOL_RADIUS = 8
_NEIGHBORS = tuple(product((-1, 0, 1), repeat=3))
_STATUS_RANK = {"good": 0, "confirmed": 1, "untested": 2, "bad": 3, "depleted": 4}
_LEAD, _SOURCE, _GONE = range(3)


def is_lava_bucket_source(name: str, properties: Any) -> bool:
    """Only lava level 0 or a full lava cauldron supports empty-bucket interaction."""
    return name == "lava_cauldron" or (
        name == "lava" and isinstance(properties, Mapping) and str(properties.get("level")) == "0"
    )


@dataclass(frozen=True, slots=True)
class LavaPool:
    pos: Cell
    status: str
    source_count: int
    sources: tuple[Cell, ...]
    stance: Cell | None
    route_kind: str | None
    route: tuple[Cell, ...]
    confirmed_at: float | None
    successes: int
    sky: bool | None
    seen_at: float


@dataclass(slots=True)
class _Sighting:
    name: str
    kind: int
    dist: float | None = None


@dataclass(frozen=True, slots=True)
class _Access:
    source: Cell
    stance: Cell
    kind: str | None
    route: tuple[Cell, ...]
    at: float


@dataclass(eq=False, slots=True)
class _Pool:
    key: Cell
    seen_at: float
    cells: dict[Cell, _Sighting] = field(default_factory=dict)
    sources: set[Cell] = field(default_factory=set)
    had_source: bool = False
    confirmed_at: float | None = None
    successes: int = 0
    failures: int = 0
    bad_until: float = 0.0
    access: _Access | None = None
    sky: bool | None = None

    def status(self, now: float) -> str:
        if not self.sources and (self.had_source or all(s.kind == _GONE for s in self.cells.values())):
            return "depleted"
        if self.failures >= 3 and now < self.bad_until:
            return "bad"
        if self.successes and self.sources:
            return "good"
        if self.confirmed_at is not None and self.sources:
            return "confirmed"
        return "untested"

    def set_kind(self, cell: Cell, sighting: _Sighting, kind: int) -> None:
        sighting.kind = kind
        if kind == _SOURCE:
            self.sources.add(cell)
            self.had_source = True
        else:
            self.sources.discard(cell)


def _bucket(cell: Cell) -> Cell:
    return cell[0] // _POOL_RADIUS, cell[1] // _POOL_RADIUS, cell[2] // _POOL_RADIUS


@dataclass(slots=True)
class _Area:
    pools: dict[Cell, _Pool] = field(default_factory=dict)
    grid: dict[Cell, dict[Cell, _Pool]] = field(default_factory=dict)

    def at(self, cell: Cell) -> _Pool | None:
        return self.grid.get(_bucket(cell), {}).get(cell)

    def nearby(self, cell: Cell) -> set[_Pool]:
        bx, by, bz = _bucket(cell)
        neighbors = set()
        for dx, dy, dz in _NEIGHBORS:
            for other, pool in self.grid.get((bx + dx, by + dy, bz + dz), {}).items():
                if pool not in neighbors and math.dist(cell, other) <= _POOL_RADIUS:
                    neighbors.add(pool)
        return neighbors

    def add(self, cell: Cell, hit: _Sighting, now: float) -> _Pool:
        neighbors = self.nearby(cell)
        if neighbors:
            pool = min(neighbors, key=lambda p: (-len(p.cells), p.key))
            for other in neighbors - {pool}:
                self.merge(pool, other)
            if len(neighbors) > 1:
                card_hit("C-1232", "相邻扫描格把岩浆簇连接成一处")
        else:
            pool = self.pools[cell] = _Pool(cell, now)
            card_hit("C-1232", "按维度登记一处岩浆簇，不再逐格登记通用资源")
        self.grid.setdefault(_bucket(cell), {})[cell] = pool
        pool.cells[cell] = hit
        pool.set_kind(cell, hit, hit.kind)
        return pool

    def merge(self, pool: _Pool, other: _Pool) -> None:
        for cell in other.cells:
            self.grid[_bucket(cell)][cell] = pool
        del self.pools[other.key]
        pool.cells.update(other.cells)
        pool.sources.update(other.sources)
        pool.had_source |= other.had_source
        pool.successes += other.successes
        pool.failures = max(pool.failures, other.failures)
        pool.bad_until = max(pool.bad_until, other.bad_until)
        if other.confirmed_at is not None and (pool.confirmed_at is None or other.confirmed_at > pool.confirmed_at):
            pool.confirmed_at = other.confirmed_at
        if other.access is not None and (pool.access is None or other.access.at > pool.access.at):
            pool.access = other.access
        if other.sky is not None and (pool.sky is None or other.seen_at > pool.seen_at):
            pool.sky = other.sky
        pool.seen_at = max(pool.seen_at, other.seen_at)


def _position_rank(origin: Point3 | None, cell: Cell) -> tuple[bool, float]:
    if origin is None:
        return False, 0.0
    x, y, z = cell
    return abs(origin[1] - y - 0.5) > _POOL_RADIUS, math.dist(origin, (x + 0.5, y + 0.5, z + 0.5))


class LavaLedger:
    """Used under the world memo lock. Checkpoints store pool metadata once per cluster."""

    def __init__(self) -> None:
        self.areas: dict[str, _Area] = {}

    def observe(self, dim: str, cell: Cell, name: str, properties: Any, now: float, *,
                fresh: bool = False, sky: bool | None = None, dist: float | None = None,
                legacy_source: bool = False, legacy_depleted: bool = False, legacy_anchor: bool = False) -> bool:
        if name not in LAVA_BLOCKS:
            if fresh and name not in ("", "occluded", "unknown", "unloaded"):
                return self.invalidate(dim, cell, now, legacy_anchor=legacy_anchor)
            return False
        source = legacy_source or is_lava_bucket_source(name, properties)
        kind = (_GONE if legacy_depleted or (fresh and not source and isinstance(properties, Mapping)
                                             and properties.get("level") is not None)
                else _SOURCE if source else _LEAD)
        area = self.areas.get(dim)
        if area is None:
            area = self.areas[dim] = _Area()
        pool = area.at(cell)
        if pool is None:
            pool = area.add(cell, _Sighting(name, kind, dist), now)
            changed = True
        else:
            hit = pool.cells[cell]
            # A cached scan cannot undo consumption, fresh disproof, or a known source.
            if hit.kind == _GONE and not (fresh and source):
                return False
            changed = kind != _LEAD and kind != hit.kind
            if changed:
                pool.set_kind(cell, hit, kind)
            if hit.name != name and (fresh or kind == _SOURCE):
                hit.name = name
                changed = True
            if dist is not None:
                hit.dist = dist
        if kind == _GONE and changed:
            card_hit("C-1232", "实读否定旧岩浆源，只移除这一格")
        if fresh and source and pool.confirmed_at != now:
            if pool.confirmed_at is None:
                card_hit("C-1232", "一次实读确认岩浆源格")
            pool.confirmed_at = now
            changed = True
        if sky is not None and sky != pool.sky:
            pool.sky = sky
            changed = True
        if kind == _SOURCE and pool.seen_at != now:
            changed = True
        if changed:
            pool.seen_at = now
        return changed

    def invalidate(self, dim: str, cell: Cell, now: float, *, legacy_anchor: bool = False) -> bool:
        area = self.areas.get(dim)
        pool = area.at(cell) if area else None
        if pool is None and legacy_anchor:
            pool = self._pool_for_attempt(dim, cell, now)
        if pool is None or (hit := pool.cells[cell]).kind == _GONE:
            return False
        pool.set_kind(cell, hit, _GONE)
        pool.seen_at = now
        card_hit("C-1232", "实读否定旧岩浆源，只移除这一格")
        return True

    def _pool_for_attempt(self, dim: str, cell: Cell, now: float) -> _Pool:
        area = self.areas.get(dim)
        if area is None:
            area = self.areas[dim] = _Area()
        return area.at(cell) or area.add(cell, _Sighting("lava", _LEAD), now)

    def stance(self, dim: str, cell: Cell, stance: Cell, kind: str | None, route: tuple[Cell, ...],
               sky: bool | None, now: float) -> bool:
        pool = self._pool_for_attempt(dim, cell, now)
        access = pool.access
        changed = access is None or (access.source, access.stance, access.kind, access.route) != (cell, stance, kind, route)
        if changed:
            pool.access = _Access(cell, stance, kind, route, now)
            card_hit("C-1232", "记住已验证的岩浆站位和来路")
        if sky is not None and sky != pool.sky:
            pool.sky = sky
            changed = True
        return changed

    def success(self, dim: str, cell: Cell, now: float) -> None:
        pool = self._pool_for_attempt(dim, cell, now)
        hit = pool.cells[cell]
        pool.set_kind(cell, hit, _GONE)
        pool.had_source = True
        pool.successes += 1
        pool.failures = 0
        pool.bad_until = 0.0
        pool.seen_at = now
        card_hit("C-1232", "岩浆作业成功，仅消耗取用源格，保留池及其余来源")

    def failure(self, dim: str, cell: Cell, now: float, cooldown: float) -> bool:
        pool = self._pool_for_attempt(dim, cell, now)
        if pool.cells[cell].kind == _GONE or pool.status(now) in ("bad", "depleted"):
            return False
        pool.failures = 1 if pool.failures >= 3 else pool.failures + 1
        if pool.failures == 3:
            pool.bad_until = now + cooldown
            card_hit("C-1232", "同一岩浆池第三次路线或站位失败，整池冷却")
        return True

    def cooling(self, dim: str, cell: Cell, now: float) -> bool:
        area = self.areas.get(dim)
        if area is None:
            return False
        if (pool := area.at(cell)) is not None:
            return pool.status(now) == "bad"
        return any(pool.status(now) == "bad" for pool in area.nearby(cell))

    def suppresses_legacy(self, dim: str, cell: Cell, now: float) -> bool:
        """Do not expose spent cells or anchors that would bypass a pool's cooldown."""
        area = self.areas.get(dim)
        if area is None:
            return False
        if (pool := area.at(cell)) is not None:
            return (pool.status(now) in ("bad", "depleted") or pool.cells[cell].kind == _GONE)
        return any(p.status(now) in ("bad", "depleted") for p in area.nearby(cell))

    def tracks(self, dim: str, cell: Cell) -> bool:
        area = self.areas.get(dim)
        return area is not None and area.at(cell) is not None

    def known_covered(self, dim: str, cell: Cell) -> bool:
        area = self.areas.get(dim)
        return area is not None and (pool := area.at(cell)) is not None and pool.sky is False

    def _ranked(self, dim: str, now: float, origin: Point3 | None, include_unavailable: bool = False):
        area = self.areas.get(dim)
        if area is None:
            return []
        ranked = []
        for pool in area.pools.values():
            status = pool.status(now)
            if not include_unavailable and status in ("bad", "depleted"):
                continue
            def rank(cell: Cell):
                dist = pool.cells[cell].dist
                return (*_position_rank(origin, cell), dist if dist is not None and origin is None else math.inf, cell)

            sources = tuple(sorted(pool.sources, key=rank))
            if sources:
                pos = sources[0]
                if origin is None and pool.access and pool.access.source in pool.sources:
                    pos = pool.access.source
            else:
                pos = min((cell for cell, s in pool.cells.items() if s.kind == _LEAD), key=rank, default=pool.key)
            ranked.append((pool, status, pos, sources))
        ranked.sort(key=lambda row: (_STATUS_RANK[row[1]], row[1] == "untested" and not row[3],
                                     *_position_rank(origin, row[2]), -row[0].seen_at, row[2]))
        if origin is not None:
            source = next((pos for _, status, pos, sources in ranked if status == "untested" and sources), None)
            lead = next((pos for _, status, pos, sources in ranked if status == "untested" and not sources), None)
            if source is not None and lead is not None and _position_rank(origin, lead) < _position_rank(origin, source):
                card_hit("C-1616", "静止源池排在更近的无源岩浆池之前")
        return ranked

    def snapshots(self, dim: str, now: float, origin: Point3 | None, include_unavailable: bool) -> list[LavaPool]:
        return [LavaPool(pos, status, len(sources), sources, pool.access.stance if pool.access else None,
                         pool.access.kind if pool.access else None, pool.access.route if pool.access else (),
                         pool.confirmed_at, pool.successes, pool.sky, pool.seen_at)
                for pool, status, pos, sources in self._ranked(dim, now, origin, include_unavailable)]

    def candidates(self, dim: str, now: float, origin: Point3 | None, *, sources_only: bool = False
                   ) -> Iterator[tuple[Cell, _Sighting, float, bool]]:
        for pool, _, pos, sources in self._ranked(dim, now, origin):
            for cell in sources or (() if sources_only else (pos,)):
                is_stance_source = pool.access is not None and pool.access.source == cell
                yield cell, pool.cells[cell], pool.seen_at, is_stance_source

    def checkpoint(self, now: float, wall: float) -> dict:
        return {dim: [
            {"pos": p.key, "cells": [(cell, s.name, s.kind, s.dist) for cell, s in p.cells.items()],
             "seen_at": wall + p.seen_at - now, "sky": p.sky, "had_source": p.had_source,
             "confirmed_at": wall + p.confirmed_at - now if p.confirmed_at is not None else None,
             "successes": p.successes, "failures": p.failures,
             "bad_until": wall + p.bad_until - now if p.failures >= 3 else None,
             "access": (p.access.source, p.access.stance, p.access.kind, p.access.route,
                        wall + p.access.at - now) if p.access else None}
            for p in area.pools.values()]
            for dim, area in self.areas.items()}

    @classmethod
    def from_checkpoint(cls, raw: Any, now: float, wall: float) -> LavaLedger:
        def cell(value: Any) -> Cell:
            if not isinstance(value, list) or len(value) != 3 or any(type(axis) is not int for axis in value):
                raise ValueError("invalid lava cell")
            return tuple(value)

        def number(value: Any) -> float:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid lava number")
            return float(value)

        def timestamp(value: Any) -> float:
            return now + min(0.0, number(value) - wall)

        out = cls()
        if not isinstance(raw, Mapping):
            raise ValueError("invalid lava ledger")
        for raw_dim, rows in raw.items():
            if not isinstance(rows, list) or (dim := norm_dim(raw_dim)) in out.areas:
                raise ValueError("invalid lava dimension")
            area = out.areas[dim] = _Area()
            for row in rows:
                key = cell(row["pos"])
                p = _Pool(key, timestamp(row["seen_at"]))
                p.sky, p.had_source = row["sky"], row["had_source"]
                p.successes, p.failures = row["successes"], row["failures"]
                if ((p.sky is not None and type(p.sky) is not bool) or type(p.had_source) is not bool
                        or type(p.successes) is not int or p.successes < 0
                        or type(p.failures) is not int or not 0 <= p.failures <= 3):
                    raise ValueError("invalid lava pool metadata")
                if (confirmed := row["confirmed_at"]) is not None:
                    p.confirmed_at = timestamp(confirmed)
                if p.failures >= 3:
                    p.bad_until = now + (number(row["bad_until"]) - wall)
                for raw_cell, name, kind, dist in row["cells"]:
                    pos = cell(raw_cell)
                    if name not in LAVA_BLOCKS or type(kind) is not int or kind not in (_LEAD, _SOURCE, _GONE) or area.at(pos):
                        raise ValueError("invalid lava sighting")
                    p.cells[pos] = _Sighting(name, kind, number(dist) if dist is not None else None)
                    if kind == _SOURCE:
                        p.sources.add(pos)
                    area.grid.setdefault(_bucket(pos), {})[pos] = p
                if key not in p.cells or (p.sources and not p.had_source):
                    raise ValueError("invalid lava pool membership")
                if row["access"] is not None:
                    source, stance, kind, route, at = row["access"]
                    source = cell(source)
                    if source not in p.cells or (kind is not None and kind not in ROUTE_KINDS):
                        raise ValueError("invalid lava route")
                    p.access = _Access(source, cell(stance), kind, tuple(map(cell, route)), timestamp(at))
                area.pools[key] = p
        return out
