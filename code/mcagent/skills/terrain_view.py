"""Per-session terrain evidence from official v1.3.27 §3.4.1.

A visible name is known. ``occluded`` is opaque solid geometry (floor/wall/roof),
never a named block or evidence for/against any ore. Only normal observations
of exposed blocks can provide a name; this view never probes hidden identities.
Out of range, unloaded, invalid responses and exhausted request budget are unknown.

Cells are integer (x, y, z). Predicate negatives may mean unknown: in particular
``not is_solid`` is not proof of open space. ``is_passable`` requires known empty
collision boxes and no known hazard at both feet and head. This is name-level
geometry, not precise collision shapes or fluid detection for waterlogged blocks.
``block`` returns {} for unknown identity; partial=True means some /get_block
fields are unavailable. ``need_props=True`` excludes cells with unknown properties.
Client callers requesting complete snapshots fall back to ordinary /get_block.
"""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field

from ..cardhit import card_hit
from ..client import (
    ApiError, Client, _AIR_BLOCKS, _BLOCK_CACHE_AIR_TTL, _BLOCK_CACHE_STATIC_TTL,
    _BLOCK_CACHE_VOLATILE_TTL, _block_update_radius,
)
from .block_table import BLOCK_TABLE

Cell = tuple[int, int, int]
_Key = tuple[str, Cell]
_SIZE = 4096
_CAPACITY = 96
_SECTION_TOKENS = 15  # Each token is returned 1s after issue; max 15 in any rolling second.
_SECTION_WINDOW_S = 1.0
_STATUS_TTL = 2.0
_UNKNOWN_NAMES = frozenset({None, 'occluded', 'unknown'})
_DYNAMIC_NAMES = frozenset(
    name for name, info in BLOCK_TABLE.items()
    if info.dynamic_state or info.fluid or info.falling or _block_update_radius({'name': name})
)


def block_name_ttl(name: str) -> float:
    if name in _AIR_BLOCKS:
        return _BLOCK_CACHE_AIR_TTL
    if name in _DYNAMIC_NAMES or name == 'unknown':
        return _BLOCK_CACHE_VOLATILE_TTL
    return _BLOCK_CACHE_STATIC_TTL


def _section(cell: Cell) -> Cell:
    x, y, z = cell
    return x >> 4, y >> 4, z >> 4


def _index(cell: Cell) -> int:
    x, y, z = cell
    return ((y & 15) << 8) | ((z & 15) << 4) | (x & 15)


def _decode(section: Cell, result: object) -> list[str | None] | None:
    if (not isinstance(result, dict) or result.get('origin') != [v * 16 for v in section]
            or result.get('order') != 'yzx' or result.get('encoding') != 'rle'):
        return None
    palette, runs = result.get('palette'), result.get('data')
    if (not isinstance(palette, list) or not 0 < len(palette) <= _SIZE
            or any(not isinstance(n, str) or not n for n in palette)
            or not isinstance(runs, list) or not 0 < len(runs) <= _SIZE):
        return None
    names = []
    for run in runs:
        if not isinstance(run, list) or len(run) != 2:
            return None
        idx, count = run
        if (type(idx) is not int or not 0 <= idx < len(palette)
                or type(count) is not int or not 0 < count <= _SIZE - len(names)):
            return None
        names.extend([palette[idx]] * count)
    return names if len(names) == _SIZE else None


@dataclass(slots=True)
class _Snapshot:
    names: list[str | None]
    sampled_at: float
    edits: dict[int, float] = field(default_factory=dict)

    def name(self, index: int, now: float, since: float) -> str | None:
        name = self.names[index]
        if name is None:
            return None
        at = self.edits.get(index, self.sampled_at)
        return name if at >= since and now < at + block_name_ttl(name) else None


@dataclass(slots=True)
class _Flight:
    done: threading.Event = field(default_factory=threading.Event)
    invalidated: bool = False
    published: bool = False


class TerrainView:
    """One view shared by the session's State, Client and safety reader."""

    def __init__(self, client: Client, *, clock=time.monotonic):
        self._client = client
        self.now = clock
        self._lock = threading.Lock()
        self._sections: OrderedDict[_Key, _Snapshot] = OrderedDict()
        self._pending: dict[_Key, _Flight] = {}
        self._dimension = 'overworld'
        self._scope_epoch = 0
        self._position: tuple[float, float, float] | None = None
        self._position_at = float('-inf')
        self._ready = True  # A standalone batch can read air/bedrock without status.
        self._issued: deque[float] = deque()
        self._backoff_until = float('-inf')
        self._sections_read = self._saved = self._fallback = 0

    def note_status(self, status: dict, *, elapsed: float) -> None:
        dim = status.get('dimension') or 'overworld'
        pos = status.get('pos')
        with self._lock:
            if self._dimension != dim:
                self._clear_locked()
                self._dimension = dim
            self._ready = status.get('ready') is not False and status.get('alive') is not False
            self._position = (tuple(pos) if self._ready and self._client._block_cache_key(pos) is not None
                              else None)
            self._position_at = self.now() - elapsed

    def _clear_locked(self) -> None:
        self._scope_epoch += 1
        self._sections.clear()
        for flight in self._pending.values():
            flight.invalidated = True
        self._position = None
        self._position_at = float('-inf')

    def clear(self) -> None:
        with self._lock:
            self._clear_locked()

    def _fresh_position(self, now: float):
        return self._position if now - self._position_at < _STATUS_TTL else None

    def _in_range(self, section: Cell, now: float) -> bool:
        pos = self._fresh_position(now)
        return self._ready and (pos is None or max(abs(section[0] - math.floor(pos[0] / 16)),
                                                   abs(section[2] - math.floor(pos[2] / 16))) <= 8)

    def _take_token(self, now: float) -> bool:
        if now < self._backoff_until:
            return False
        while self._issued and now >= self._issued[0] + _SECTION_WINDOW_S:
            self._issued.popleft()
        if len(self._issued) >= _SECTION_TOKENS:
            return False
        self._issued.append(now)
        return True

    def _load(self, key: _Key, indexes: Iterable[int], since: float, *, force: bool,
              record_recent_reuse: bool = False, token_wait_until: float | None = None,
              on_token_wait: Callable[[], None] | None = None,
              on_token_timeout: Callable[[], None] | None = None) -> bool:
        waiting_epoch = None
        while True:
            with self._lock:
                now = self.now()
                if (key[0] != self._dimension or not self._in_range(key[1], now)
                        or (waiting_epoch is not None and waiting_epoch != self._scope_epoch)):
                    return False
                snap = self._sections.get(key)
                if not force and snap is not None and all(snap.name(i, now, since) is not None for i in indexes):
                    self._sections.move_to_end(key)
                    if record_recent_reuse:
                        card_hit('C-547', '只读地形检查复用近期区块段，省去强刷')
                    return True
                flight = self._pending.get(key)
                leader = flight is None
                if not leader:
                    break
                if self._client.supports('get_section') is False:
                    return False
                if self._take_token(now):
                    flight = self._pending[key] = _Flight()
                    break
                if token_wait_until is None or now < self._backoff_until:
                    return False
                ready_at = self._issued[0] + _SECTION_WINDOW_S
                if ready_at > token_wait_until:
                    if on_token_timeout is not None:
                        on_token_timeout()
                    return False
                waiting_epoch = self._scope_epoch
            # Wait only on local token denial, never on a gateway error or under the view lock.
            if on_token_wait is None:
                card_hit('C-632', '天空列区块段令牌耗尽，短等最早归还的令牌')
            else:
                on_token_wait()
            time.sleep(ready_at - now)
        if not leader:
            flight.done.wait()
            return flight.published

        names = None
        try:
            names = _decode(key[1], self._client.get_section(section=key[1]))
        except ApiError as err:
            if err.code == 'rate_limited':
                retry_ms = err.extra.get('retry_after_ms')
                delay = (max(0.001, retry_ms / 1000) if type(retry_ms) in (int, float)
                         and math.isfinite(retry_ms) else 1.0)
                with self._lock:
                    self._backoff_until = max(self._backoff_until, self.now() + delay)
                card_hit('C-485', '整段接口限流按 retry_after_ms 退避')
        except Exception:
            # This optimization never owns the caller's error policy; try /get_block.
            pass
        finally:
            with self._lock:
                if names is not None:
                    self._sections_read += 1
                    if not flight.invalidated:
                        self._sections[key] = _Snapshot(names, now)
                        flight.published = True
                        self._sections.move_to_end(key)
                        if len(self._sections) > _CAPACITY:
                            self._sections.popitem(last=False)
                del self._pending[key]
                flight.done.set()
        return flight.published

    @staticmethod
    def _groups(cells: Iterable[Cell]) -> dict[Cell, dict[int, Cell]]:
        groups: dict[Cell, dict[int, Cell]] = {}
        for cell in cells:
            groups.setdefault(_section(cell), {})[_index(cell)] = cell
        return groups

    def prefetch(self, cells: Iterable[Cell]) -> None:
        """Load each distinct section once, within the shared request budget."""
        with self._lock:
            dim = self._dimension
        for section, indexes in self._groups(cells).items():
            self._load((dim, section), indexes, float('-inf'), force=False)

    def _names(self, *cells: Cell) -> list[str | None]:
        self.prefetch(cells)
        with self._lock:
            now = self.now()
            return [snap.name(_index(cell), now, float('-inf'))
                    if self._in_range(sec := _section(cell), now)
                    and (snap := self._sections.get((self._dimension, sec))) is not None else None
                    for cell in cells]

    def name(self, cell: Cell) -> str | None:
        name, = self._names(cell)
        return None if name in _UNKNOWN_NAMES else name

    def is_air(self, cell: Cell) -> bool:
        return self.name(cell) in _AIR_BLOCKS

    def is_solid(self, cell: Cell) -> bool:
        name, = self._names(cell)
        info = BLOCK_TABLE.get(name)
        return name == 'occluded' or (info is not None and info.collision == 'block')

    def is_passable(self, cell: Cell) -> bool:
        x, y, z = cell
        return all((info := BLOCK_TABLE.get(name)) is not None and info.collision == 'empty' and not info.danger
                   for name in self._names(cell, (x, y + 1, z)))

    def is_fluid(self, cell: Cell) -> bool:
        info = BLOCK_TABLE.get(self.name(cell))
        return info is not None and info.fluid

    def is_danger(self, cell: Cell) -> bool:
        info = BLOCK_TABLE.get(self.name(cell))
        return info is not None and info.danger

    @staticmethod
    def _payload(cell: Cell, name: str | None, pos, need_props: bool | Callable[[str], bool],
                 need_harvest: bool) -> dict:
        info = BLOCK_TABLE.get(name)
        if info is None or (info.has_states and (need_props(name) if callable(need_props) else need_props)):
            return {}
        harvest = None if info.diggable else False
        if info.diggable and pos is not None:
            x, y, z = cell
            dx, dy, dz = x + .5 - pos[0], y + .5 - (pos[1] + 1.65), z + .5 - pos[2]
            dist_sq = dx * dx + dy * dy + dz * dz
            if dist_sq <= 4.8 ** 2:
                harvest = True
            elif dist_sq >= 5.4 ** 2:
                harvest = False
        if need_harvest and harvest is None:
            return {}
        result = {'name': name, 'pos': list(cell), 'diggable': info.diggable, 'hardness': info.hardness}
        if not info.has_states:
            result['properties'] = {}
        if harvest is not None:
            result['harvest_tool_ok'] = harvest
        if harvest is None or info.has_states:
            result['partial'] = True
        return result

    def blocks(self, cells: Iterable[Cell], *, need_props: bool | Callable[[str], bool] = True,
               need_harvest: bool = True, solid_only: Collection[Cell] = (),
               max_age_s: float | None = None, sampled_since: float | None = None,
               dimension: str | None = None) -> dict[Cell, dict]:
        """Prefetch and return evidence; only ``solid_only`` cells may expose an opaque geometry marker.

        A ``need_props`` predicate selects named blocks that require authoritative properties.
        Callers must use a point read for cells omitted from this snapshot.
        """
        with self._lock:
            dim = self._dimension
        if dimension is not None and dim != dimension:
            return {}
        force = max_age_s is not None and max_age_s <= 0
        since = sampled_since if sampled_since is not None else float('-inf')
        if max_age_s is not None and not force:
            since = max(since, self.now() - max_age_s)
        if force:
            since = max(since, self.now())
        out = {}
        for section, group in self._groups(cells).items():
            key = dim, section
            loaded = self._load(key, group, since, force=force)
            if force and not loaded:
                continue
            with self._lock:
                now = self.now()
                snap = self._sections.get(key)
                if dim != self._dimension or snap is None or not self._in_range(section, now):
                    continue
                pos = self._fresh_position(now)
                for i, cell in group.items():
                    name = snap.name(i, now, since)
                    if name == 'occluded' and cell in solid_only:
                        out[cell] = {'name': 'occluded'}
                    elif block := self._payload(cell, name, pos, need_props, need_harvest):
                        out[cell] = block
        if out:
            with self._lock:
                self._saved += len(out)
            if any(b.get('harvest_tool_ok') is not None and b['diggable'] and not b.get('partial') for b in out.values()):
                card_hit('C-485', '从区块段复原可挖方块的完整逐格回执')
        return out

    def block(self, cell: Cell, need_props: bool = False) -> dict:
        return self.blocks((cell,), need_props=need_props, need_harvest=False).get(cell, {})

    def prefetch_names(
        self, cells: Iterable[Cell], *, force: bool = False, dimension: str | None = None,
        opaque: Collection[Cell] | bool = (), max_age_s: float | None = None,
        token_wait_until: float | None = None,
        on_token_wait: Callable[[], None] | None = None,
        on_token_timeout: Callable[[], None] | None = None,
        cache_only: bool = False,
    ) -> dict[Cell, str]:
        """Read a name snapshot without reconstructing /get_block fields.

        Pass selected geometry-only cells or True for all cells. Failed or
        stale section reads never yield an opaque solid marker.
        A bounded age tightens per-cell TTLs; force still requires a new sample.
        With cache_only, neither fetch nor wait for an in-flight section.
        token_wait_until uses the view clock and bounds waiting for a local token only.
        on_token_wait, if supplied, records the actual wait outside the view lock.
        on_token_timeout only records expiry; it runs under the view lock.
        """
        with self._lock:
            dim, epoch = self._dimension, self._scope_epoch
        if dimension is not None and dim.removeprefix('minecraft:') != dimension.removeprefix('minecraft:'):
            return {}
        force = force or (max_age_s is not None and max_age_s <= 0)
        now = self.now() if force or max_age_s is not None else float('-inf')
        since = now - max_age_s if not force and max_age_s is not None else now
        out = {}
        for section, group in self._groups(cells).items():
            key = dim, section
            if not cache_only and not self._load(
                key, group, since, force=force, record_recent_reuse=not force and max_age_s is not None,
                token_wait_until=token_wait_until, on_token_wait=on_token_wait, on_token_timeout=on_token_timeout,
            ):
                continue
            with self._lock:
                if epoch != self._scope_epoch:
                    return {}
                now = self.now()
                snap = self._sections.get(key)
                if snap is None or not self._in_range(section, now):
                    continue
                for i, cell in group.items():
                    name = snap.name(i, now, since)
                    if name not in _UNKNOWN_NAMES or (
                        name == 'occluded' and (opaque is True or (opaque is not False and cell in opaque))
                    ):
                        out[cell] = name
        with self._lock:
            if epoch != self._scope_epoch or not self._ready:
                return {}
            self._saved += len(out)
            return out

    def section_snapshot(self, section: Cell, *, dimension: str, max_age_s: float,
                         cache_only: bool = False) -> list[str | None]:
        """Copy one recent §3.4.1 geometry sample, retaining opaque and unknown cells."""
        with self._lock:
            dim, epoch = self._dimension, self._scope_epoch
        if dim.removeprefix('minecraft:') != dimension.removeprefix('minecraft:'):
            return []
        key = dim, section
        since = self.now() - max_age_s
        if not cache_only and not self._load(key, range(_SIZE), since, force=False):
            return []
        with self._lock:
            snap = self._sections.get(key)
            if (epoch != self._scope_epoch or not self._in_range(section, self.now())
                    or snap is None or snap.sampled_at < since):
                return []
            return snap.names.copy()

    def invalidate(self, cell: Cell, radius: int, above: int = 0, *, edit: bool = False,
                   replacement: str | None = None) -> None:
        """Invalidate intersecting reads; edits also invalidate visibility and falling columns."""
        x, y, z = cell
        # A neighboring block can go from visible to masked or vice versa after an edit.
        radius = max(radius, 1) if edit else radius
        with self._lock:
            if edit:
                # A dig receipt confirms removal, not what subsequently occupies a
                # waterlogged cell or the base of a falling column.
                if replacement == 'air':
                    old = BLOCK_TABLE.get(self._known_name_locked(cell))
                    over = BLOCK_TABLE.get(self._known_name_locked((x, y + 1, z)))
                    if (old is not None and (old.fluid or old.dynamic_state)
                            or over is not None and over.falling):
                        replacement = None
                for neighbor in ((x - 1, y, z), (x + 1, y, z), (x, y - 1, z), (x, y + 1, z),
                                 (x, y, z - 1), (x, y, z + 1)):
                    info = BLOCK_TABLE.get(self._known_name_locked(neighbor))
                    if info is not None and info.fluid:
                        radius = max(radius, 2)
                        if replacement == 'air':
                            replacement = None
                        break
            target = self._sections.get((self._dimension, _section(cell)))
            for key in self._sections.keys() | self._pending.keys():
                dim, (sx, sy, sz) = key
                if dim != self._dimension:
                    continue
                ox, oy, oz = sx << 4, sy << 4, sz << 4
                lo_x, hi_x = max(ox, x - radius), min(ox + 15, x + radius)
                lo_y, hi_y = max(oy, y - radius), min(oy + 15, y + radius)
                lo_z, hi_z = max(oz, z - radius), min(oz + 15, z + radius)
                local = lo_x <= hi_x and lo_y <= hi_y and lo_z <= hi_z
                # A fall may propagate beyond the first section; don't assume an unseen column is stable.
                top = oy + 15 if edit else min(oy + 15, y + above)
                column = ox <= x <= ox + 15 and oz <= z <= oz + 15 and max(oy, y + 1) <= top
                if not (local or column):
                    continue
                if (flight := self._pending.get(key)) is not None:
                    flight.invalidated = True
                if (snap := self._sections.get(key)) is None:
                    continue
                if local:
                    for by in range(lo_y, hi_y + 1):
                        for bz in range(lo_z, hi_z + 1):
                            i = _index((lo_x, by, bz))
                            snap.names[i:i + hi_x - lo_x + 1] = [None] * (hi_x - lo_x + 1)
                if column:
                    for by in range(max(oy, y + 1), top + 1):
                        snap.names[_index((x, by, z))] = None
            if target is not None and replacement in BLOCK_TABLE:
                index = _index(cell)
                target.names[index] = replacement
                target.edits[index] = self.now()
                card_hit('C-485', '挖放回执更新区块段并失效受影响体素')

    def _known_name_locked(self, cell: Cell) -> str | None:
        snap = self._sections.get((self._dimension, _section(cell)))
        return snap.names[_index(cell)] if snap is not None else None

    def note_fallback(self) -> None:
        with self._lock:
            self._fallback += 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {'sections': self._sections_read, 'saved_block_reads': self._saved,
                    'fallback_block_reads': self._fallback}
