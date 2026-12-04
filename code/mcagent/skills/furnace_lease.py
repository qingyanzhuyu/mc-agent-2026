"""Non-blocking furnace lease primitives, fuel selection, and per-state lease book."""

from __future__ import annotations

import math
import threading
import time
import weakref
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from mcagent.cardhit import card_hit

from ..client import ApiError
from ..runtime import Executor, Replan, State
from .action_cell_backoff import attempt_cell_action
from .base import failure, rec
from .furnace import _take_with_space, load_furnace
from .items import bare
from .items import norm_dim as _norm_dim
from .recipes import craft_recipe
from .sightline import Cell, Point3, block_cell
from .windows import _output_take_scope, _positive_count, _put, _take, window_amount, window_section, window_view
from .world_memo import _parse_cell, memo_for

SMELTING_STATIONS: tuple[str, ...] = ("furnace", "blast_furnace", "smoker")
STATION_SECONDS_PER_ITEM: dict[str, float] = {"furnace": 10.0, "blast_furnace": 5.0, "smoker": 5.0}
IRON_LEASE_PICKUP_LEAD_S = 2.0
IRON_LEASE_RADIUS = 48.0
IRON_LEASE_RETRY_RADIUS = 24.0
_CHECKPOINT_MAX_AGE_S = 2 * 60 * 60
_IRON_LEASE_MAX_PICKUP_FAILURES = 2
_IRON_WINDOW_RETRY_S = 60.0
_IRON_WINDOW_REPEAT_RETRY_S = 120.0
_IRON_APPROACH_RETRY_S = 120.0
_IRON_APPROACH_ANY_ORIGIN_RETRY_S = 60.0
_IRON_APPROACH_ORIGIN_RADIUS = 6.0
_WOODS = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "cherry", "mangrove", "pale_oak")
LOG_TO_PLANK_FUEL: dict[str, str] = {
    **{f"{w}_log": f"{w}_planks" for w in _WOODS},
    **{f"stripped_{w}_log": f"{w}_planks" for w in _WOODS},
    **{f"{w}_wood": f"{w}_planks" for w in _WOODS},
    **{f"stripped_{w}_wood": f"{w}_planks" for w in _WOODS},
    "bamboo_block": "bamboo_planks",
    "stripped_bamboo_block": "bamboo_planks",
}
RAW_LOG_FUELS: frozenset[str] = frozenset(LOG_TO_PLANK_FUEL)
_COAL_FUELS: frozenset[str] = frozenset({"coal", "charcoal"})
EXTENDED_FUEL_BURNS: dict[str, float] = {
    "lava_bucket": 100.0, "coal_block": 80.0, "dried_kelp_block": 20.0, "blaze_rod": 12.0,
    "coal": 8.0, "charcoal": 8.0, "bamboo_planks": 1.5, "bamboo_mosaic": 1.5, "bamboo_block": 1.5,
    "leaf_litter": 0.5, "stick": 0.5,
    **{f"{w}_planks": 1.5 for w in _WOODS},
    **{f"{w}_log": 1.5 for w in _WOODS},
}
_SMELT_OUTPUTS: dict[str, str] = {
    "raw_iron": "iron_ingot", "iron_ore": "iron_ingot", "deepslate_iron_ore": "iron_ingot",
    "raw_gold": "gold_ingot", "gold_ore": "gold_ingot", "deepslate_gold_ore": "gold_ingot",
    "nether_gold_ore": "gold_ingot", "raw_copper": "copper_ingot", "copper_ore": "copper_ingot",
    "deepslate_copper_ore": "copper_ingot", "ancient_debris": "netherite_scrap",
    "cobblestone": "stone", "cobbled_deepslate": "deepslate", "stone": "smooth_stone",
    "sand": "glass", "red_sand": "glass", "netherrack": "nether_brick", "clay_ball": "brick",
    "clay": "terracotta", "beef": "cooked_beef", "porkchop": "cooked_porkchop",
    "chicken": "cooked_chicken", "mutton": "cooked_mutton", "rabbit": "cooked_rabbit",
    "cod": "cooked_cod", "salmon": "cooked_salmon", "potato": "baked_potato",
    "kelp": "dried_kelp", "chorus_fruit": "popped_chorus_fruit", "wet_sponge": "sponge",
    "cactus": "green_dye", "sea_pickle": "lime_dye",
}


def _norm_pos(pos: Any) -> tuple[int, int, int]:
    if not isinstance(pos, Sequence) or isinstance(pos, (str, bytes)) or len(pos) != 3:
        raise Replan(f"非法熔炉坐标: {pos!r}")
    for axis in pos:
        if isinstance(axis, bool) or not isinstance(axis, (int, float)) or not math.isfinite(float(axis)):
            raise Replan(f"非法熔炉坐标轴: {pos!r}")
    return (int(pos[0]), int(pos[1]), int(pos[2]))


def smelt_seconds_per_item(station_kind: str) -> float:
    """Return nominal seconds per smelted item for a valid station kind."""
    kind = bare(station_kind).strip()
    if kind not in SMELTING_STATIONS:
        raise Replan(f"不支持的熔炼工作站类型: {station_kind!r}")
    return STATION_SECONDS_PER_ITEM[kind]


def smelt_output_for(input_item: str, expected_output: str | None = None) -> str:
    """Resolve expected smelted output item name from `input_item` or `expected_output`."""
    explicit = bare(expected_output).strip() if expected_output is not None else ""
    if explicit:
        return explicit
    raw = bare(input_item).strip()
    if raw in _SMELT_OUTPUTS:
        return _SMELT_OUTPUTS[raw]
    if raw.endswith(("_log", "_wood")):
        return "charcoal"
    raise Replan(f"未知熔炼输入物品的产物映射: {input_item!r}")


def best_fuel_for(
    state: State, items_needed: int, *, allow_lava_bucket: bool = True, allow_logs: bool = True,
) -> tuple[str, int] | None:
    """Pick the single owned fuel item for `items_needed` items.

    Priority tiers: coal/charcoal first -> other non-log fuels (planks, sticks, etc. minimizing waste)
    -> raw logs as last resort when `allow_logs=True`.
    """
    if type(items_needed) is not int or items_needed <= 0:
        return None
    best_key: tuple[int, float, int, int, str] | None = None
    best_choice: tuple[str, int] | None = None
    for name, burn in EXTENDED_FUEL_BURNS.items():
        if name == "lava_bucket" and not allow_lava_bucket:
            continue
        is_log = name in RAW_LOG_FUELS
        if is_log and not allow_logs:
            continue
        needed = math.ceil(round(items_needed / burn, 12))
        if state.count(name) < needed:
            continue
        tier = 0 if name in _COAL_FUELS else (2 if is_log else 1)
        key = (tier, round(needed * burn - items_needed, 9), 1 if name == "lava_bucket" else 0, needed, name)
        if best_key is None or key < best_key:
            best_key, best_choice = key, (name, needed)
    return best_choice


def queued_fuel_capacity(view: dict) -> tuple[str, int] | None:
    """Return a witnessed stack and its reusable capacity (zero for incompatible fuel)."""
    slots = window_section(view, "fuel")
    if len(slots) != 1:
        return None
    item, count = bare(slots[0].get("name")), slots[0].get("count")
    if not item or type(count) is not int or count < 1:
        return None
    # This path does not need a bucket-return lease; use normal replacement for buckets.
    burn = EXTENDED_FUEL_BURNS.get(item, 0) if item != "lava_bucket" else 0
    return item, math.floor(count * burn)


def ensure_plank_fuel(
    ex: Executor,
    state: State,
    items_needed: int,
    *,
    allow_lava_bucket: bool = True,
) -> Generator[dict, None, int]:
    """Convert owned burnable logs into planks before smelting when non-log fuel cannot cover `items_needed`.

    Returns the number of log/wood blocks crafted into planks. Stops cleanly on `inventory_full`
    so callers can still fall back if the bag has no free slot for a new plank stack.
    """
    if type(items_needed) is not int or items_needed <= 0:
        return 0
    converted = 0
    max_crafts = max(1, math.ceil(items_needed / 3.0))
    for _ in range(max_crafts):
        if best_fuel_for(state, items_needed, allow_lava_bucket=allow_lava_bucket, allow_logs=False) is not None:
            break
        log_item = next(
            (lg for lg, pl in LOG_TO_PLANK_FUEL.items() if state.count(lg) >= 1 and state.count(pl) >= 1),
            None,
        ) or next((lg for lg in LOG_TO_PLANK_FUEL if state.count(lg) >= 1), None)
        if log_item is None:
            break
        plank_item = LOG_TO_PLANK_FUEL[log_item]
        before = state.count(plank_item)
        try:
            yield from craft_recipe(ex, state, plank_item, goal_qty=before + 1)
        except Replan as exc:
            if failure(exc)[0] == "inventory_full":
                break
            raise
        if state.count(plank_item) <= before:
            break
        converted += 1
    return converted


class IronWindowDeferred(Replan):
    """Window pickup is already throttled by the lease book, not by skill goal."""


_WorldScope = tuple[str, int, int]
_WindowRetryMode = Literal["normal", "in_place", "deferred"]


@dataclass
class _IronWindowBackoff:
    until: float
    stances: dict[Cell, float]
    scope: _WorldScope


@dataclass
class FurnaceLease:
    """Active lease representing an unattended smelting batch in a station."""

    pos: tuple[int, int, int]
    dimension: str
    station_kind: str
    input_item: str
    expected_output: str
    count: int
    started_at: float
    ready_at: float
    consumer: str
    returns_empty_bucket: bool = False
    pickup_failures: int = 0
    approach_failures: int = 0
    food_approach_backoff: tuple[float, Point3] | None = field(default=None, repr=False, compare=False)
    _window_retry_at: float | None = field(default=None, repr=False, compare=False)
    burn_fuel: str | None = None  # Transient hint; a restored lease can still be collected.
    newly_placed: bool = False  # Only live placement evidence authorizes optional reclamation.


class FurnaceLeaseBook:
    """Thread-safe registry of active furnace leases keyed by `(dimension, cell)`."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.RLock()
        self._leases: dict[tuple[str, tuple[int, int, int]], FurnaceLease] = {}
        self._iron_window_backoffs: dict[tuple[str, Cell], _IronWindowBackoff] = {}
        # Route failures outlive lease release; starting in another area does not erase them.
        self._iron_approach_failures: dict[tuple[str, Cell, Cell | None], float] = {}

    def register_lease(
        self, pos: Sequence[int | float], *, dimension: str = "overworld",
        station_kind: str = "furnace", input_item: str, expected_output: str | None = None,
        count: int, started_at: float | None = None, ready_at: float | None = None,
        consumer: str = "", returns_empty_bucket: bool = False, reservation_book: Any = None,
        state: State | None = None, fuel_item: str | None = None, fuel_count: int = 0,
        burn_fuel: str | None = None,
        newly_placed: bool = False,
    ) -> FurnaceLease:
        """Validate, register, and optionally transfer stock reservations into transit."""
        cell, dim = _norm_pos(pos), _norm_dim(dimension)
        kind = bare(station_kind).strip()
        sec_per_item = smelt_seconds_per_item(kind)
        _positive_count(count)
        raw_input = bare(input_item).strip()
        if not raw_input:
            raise Replan("熔炼输入物品不能为空")
        exp_out = smelt_output_for(raw_input, expected_output)
        started = float(self._clock()) if started_at is None else float(started_at)
        ready = started + count * sec_per_item if ready_at is None else float(ready_at)
        lease = FurnaceLease(
            pos=cell, dimension=dim, station_kind=kind, input_item=raw_input,
            expected_output=exp_out, count=count, started_at=started, ready_at=ready,
            consumer=str(consumer), returns_empty_bucket=bool(returns_empty_bucket),
            burn_fuel=burn_fuel, newly_placed=newly_placed,
        )
        with self._lock:
            self._leases[(dim, cell)] = lease
            self._iron_window_backoffs.pop((dim, cell), None)
        if reservation_book is not None and state is not None and consumer:
            reservation_book.move_to_container(state, consumer, raw_input, count)
            if fuel_item and type(fuel_count) is int and fuel_count >= 1:
                reservation_book.move_to_container(state, consumer, bare(fuel_item), fuel_count)
        return lease

    def checkpoint_signature(self) -> tuple[tuple, ...]:
        """Identify persisted batches without treating pickup backoff as progress."""
        with self._lock:
            if not self._leases:
                return ()
            return tuple(
                (lease.dimension, lease.pos, lease.station_kind, lease.input_item, lease.expected_output,
                 lease.count, lease.started_at, lease.consumer, lease.returns_empty_bucket)
                for lease in self._leases.values()
            )

    def export_leases(self, wall_now: float | None = None) -> list[dict[str, Any]]:
        """Snapshot active batches using wall-clock timestamps portable across processes."""
        with self._lock:
            if not self._leases:
                return []
            wall = time.time() if wall_now is None else wall_now
            mono = self._clock()
            return [
                {
                    "dimension": lease.dimension,
                    "pos": list(lease.pos),
                    "station_kind": lease.station_kind,
                    "input_item": lease.input_item,
                    "expected_output": lease.expected_output,
                    "count": lease.count,
                    "started_at_wall": wall + (lease.started_at - mono),
                    "ready_at_wall": wall + (lease.ready_at - mono),
                    "consumer": lease.consumer,
                    "returns_empty_bucket": lease.returns_empty_bucket,
                }
                for lease in self._leases.values()
            ]

    def import_leases(self, items: object, wall_now: float | None = None) -> int:
        """Merge recent batches from a checkpoint, ignoring invalid rows individually."""
        if not isinstance(items, (list, tuple)) or not items:
            return 0
        wall = time.time() if wall_now is None else wall_now
        mono = self._clock()
        restored: dict[tuple[str, Cell], FurnaceLease] = {}
        for row in items:
            if not isinstance(row, dict):
                continue
            cell = _parse_cell(row.get("pos"))
            if cell is None or not all(-(2**31) <= axis < 2**31 for axis in cell):
                continue
            names = (row.get("dimension"), row.get("station_kind"), row.get("input_item"), row.get("expected_output"))
            if not all(isinstance(name, str) for name in names):
                continue
            dim, kind, raw, output = (bare(name).strip() for name in names)
            if kind not in SMELTING_STATIONS or not (dim and raw and output):
                continue
            count = row.get("count")
            bucket = row.get("returns_empty_bucket", False)
            consumer = row.get("consumer", "")
            if type(count) is not int or type(bucket) is not bool or count < int(not bucket):
                continue
            if not isinstance(consumer, str):
                continue
            start, ready = row.get("started_at_wall"), row.get("ready_at_wall")
            if type(start) not in (int, float) or type(ready) not in (int, float):
                continue
            try:
                age, remaining = wall - float(start), float(ready) - wall
            except (TypeError, OverflowError):
                continue
            if not (0.0 <= age <= _CHECKPOINT_MAX_AGE_S and -age <= remaining <= _CHECKPOINT_MAX_AGE_S):
                continue
            restored[(dim, cell)] = FurnaceLease(
                pos=cell, dimension=dim, station_kind=kind, input_item=raw, expected_output=output,
                count=count, started_at=mono - age, ready_at=mono + max(0.0, remaining),
                consumer=consumer, returns_empty_bucket=bucket,
            )
        if restored:
            with self._lock:
                for key, lease in restored.items():
                    self._leases[key] = lease
                    self._iron_window_backoffs.pop(key, None)
        return len(restored)

    def _list_leases(
        self, *, dimension: str | None = None, now: float | None = None, lead_s: float = 0.0,
    ) -> list[FurnaceLease]:
        dim = _norm_dim(dimension) if dimension is not None else None
        cutoff = now + lead_s if now is not None else math.inf
        with self._lock:
            out = [
                lease for (ldim, _), lease in self._leases.items()
                if (dim is None or ldim == dim) and (now is None or (
                    lease.ready_at <= cutoff and (lease._window_retry_at is None or lease._window_retry_at <= now)
                ))
            ]
        out.sort(key=lambda item: (item.ready_at, item.pos))
        return out

    def ready_leases(
        self, *, now: float | None = None, dimension: str | None = None, lead_s: float = 0.0,
    ) -> list[FurnaceLease]:
        """Return due leases; lead time applies to maturity, not window backoff."""
        now = float(self._clock()) if now is None else float(now)
        return self._list_leases(dimension=dimension, now=now, lead_s=lead_s)

    def active_leases(self, *, dimension: str | None = None) -> list[FurnaceLease]:
        """Return all active leases, sorted by `(ready_at, pos)`."""
        return self._list_leases(dimension=dimension)

    def get_lease(self, pos: Sequence[int | float], *, dimension: str = "overworld") -> Optional[FurnaceLease]:
        """Return the active lease at `(dimension, pos)` if present."""
        with self._lock:
            return self._leases.get((_norm_dim(dimension), _norm_pos(pos)))

    def complete_lease(self, pos: Sequence[int | float], *, dimension: str = "overworld") -> Optional[FurnaceLease]:
        """Pop and return the active lease at `(dimension, pos)` if present."""
        key = (_norm_dim(dimension), _norm_pos(pos))
        with self._lock:
            self._iron_window_backoffs.pop(key, None)
            return self._leases.pop(key, None)

    def iron_approach_deferred(
        self, pos: Sequence[int | float], *, dimension: str, origin: Cell | None = None,
    ) -> bool:
        dim, cell = _norm_dim(dimension), _norm_pos(pos)
        with self._lock:
            now = self._clock()
            return any(
                dim == ldim and cell == target and now < until
                and (start is None or origin is None or math.dist(origin, start) < _IRON_APPROACH_ORIGIN_RADIUS)
                for (ldim, target, start), until in self._iron_approach_failures.items()
            )

    def record_iron_approach_failure(
        self, pos: Sequence[int | float], *, dimension: str, origin: Cell | None,
        retry_s: float = _IRON_APPROACH_RETRY_S,
    ) -> None:
        with self._lock:
            now = self._clock()
            failures = self._iron_approach_failures
            for key in [key for key, until in failures.items() if until <= now]:
                del failures[key]
            key = (_norm_dim(dimension), _norm_pos(pos), origin)
            failures[key] = max(failures.get(key, now), now + retry_s)

    def record_iron_pickup_failure(self, lease: FurnaceLease, *, origin: Cell | None) -> None:
        """Defer pickup from the failed origin, or from anywhere if origin is None."""
        key = (lease.dimension, lease.pos)
        with self._lock:
            if self._leases.get(key) is not lease:
                return
            lease.pickup_failures += 1
            if origin is None:
                retry_s = _IRON_APPROACH_ANY_ORIGIN_RETRY_S
                card_hit("C-901", "铁炉接近超时或跨层失败，按炉位跨站位退避 60 秒")
            else:
                retry_s = _IRON_APPROACH_RETRY_S * 2 ** (lease.pickup_failures - 1)
            self.record_iron_approach_failure(lease.pos, dimension=lease.dimension, origin=origin, retry_s=retry_s)
            if lease.pickup_failures >= _IRON_LEASE_MAX_PICKUP_FAILURES:
                self.complete_lease(lease.pos, dimension=lease.dimension)
                card_hit("C-759", "两次接近失败后释放铁炉租约，保留路线退避")

    def iron_window_deferred(self, lease: FurnaceLease) -> bool:
        with self._lock:
            return lease._window_retry_at is not None and self._clock() < lease._window_retry_at

    def iron_pickup_deferred(self, lease: FurnaceLease) -> bool:
        """Whether a failed pickup has a live route backoff, regardless of origin."""
        with self._lock:
            return lease.pickup_failures > 0 and self.iron_approach_deferred(lease.pos, dimension=lease.dimension)

    def record_iron_window_timeout(self, lease: FurnaceLease) -> float:
        """Back off from the failure receipt; zero means the lease is no longer active."""
        with self._lock:
            if self._leases.get((lease.dimension, lease.pos)) is not lease:
                return 0
            delay = _IRON_WINDOW_RETRY_S if lease._window_retry_at is None else _IRON_WINDOW_REPEAT_RETRY_S
            lease._window_retry_at = self._clock() + delay
            return delay

    def unleased_iron_window_retry_mode(
        self, pos: Sequence[int | float], origin: Cell, *, scope: _WorldScope,
    ) -> _WindowRetryMode:
        with self._lock:
            retry = self._iron_window_backoffs.get((scope[0], _norm_pos(pos)))
            now = self._clock()
            if retry is None or retry.scope != scope or retry.until <= now:
                return "normal"
            return "deferred" if retry.stances.get(origin, now) > now else "in_place"

    def record_unleased_iron_window_timeout(
        self, pos: Sequence[int | float], origin: Cell, *, scope: _WorldScope,
    ) -> bool:
        key = (scope[0], _norm_pos(pos))
        with self._lock:
            if key in self._leases:
                return False
            now = self._clock()
            backoffs = self._iron_window_backoffs
            for stale in [k for k, retry in backoffs.items() if retry.scope != scope or retry.until <= now]:
                del backoffs[stale]
            prior = backoffs.get(key)
            until = now + _IRON_WINDOW_REPEAT_RETRY_S
            stances = {cell: end for cell, end in prior.stances.items() if end > now} if prior else {}
            stances[origin] = until
            backoffs[key] = _IronWindowBackoff(until, stances, scope)
            return True

    def clear_iron_window_backoff(self, lease: FurnaceLease) -> None:
        with self._lock:
            if self._leases.get((lease.dimension, lease.pos)) is lease:
                lease._window_retry_at = None

    def clear_unleased_iron_window_backoff(self, pos: Sequence[int | float], *, scope: _WorldScope) -> None:
        key = (scope[0], _norm_pos(pos))
        with self._lock:
            if (retry := self._iron_window_backoffs.get(key)) is not None and retry.scope == scope:
                del self._iron_window_backoffs[key]

    def update_after_pickup(
        self, lease: FurnaceLease, *, count: int, wait_for_bucket: bool, batch_done: bool,
    ) -> None:
        with self._lock:
            lease.count = count
            lease.returns_empty_bucket = wait_for_bucket
            key = (lease.dimension, lease.pos)
            if self._leases.get(key) is not lease:
                return
            lease.pickup_failures = 0
            if batch_done and not wait_for_bucket:
                del self._leases[key]
            elif lease.expected_output == "iron_ingot":
                # If we arrived just before the last item, yield back to the planner
                # instead of dispatching the same pickup again on the next tick.
                lease.ready_at = max(lease.ready_at, self._clock() + IRON_LEASE_PICKUP_LEAD_S + 1.0)

    def clear(self) -> None:
        """Remove all active leases and open backoffs."""
        with self._lock:
            self._leases.clear()
            self._iron_window_backoffs.clear()


_REGISTRY_LOCK = threading.Lock()
_LEASE_BOOKS: weakref.WeakKeyDictionary[Any, FurnaceLeaseBook] = weakref.WeakKeyDictionary()
_FALLBACK_BOOK: Optional[FurnaceLeaseBook] = None


def lease_book_for(state: Any) -> FurnaceLeaseBook:
    """Return the per-`State` `FurnaceLeaseBook`, with a shared fallback for unweakrefable states."""
    global _FALLBACK_BOOK
    with _REGISTRY_LOCK:
        if state is not None:
            try:
                book = _LEASE_BOOKS.get(state)
                if book is None:
                    book = FurnaceLeaseBook()
                    _LEASE_BOOKS[state] = book
                return book
            except TypeError:
                pass
        if _FALLBACK_BOOK is None:
            _FALLBACK_BOOK = FurnaceLeaseBook()
        return _FALLBACK_BOOK


def has_active_furnace_lease(state: State, pos: Sequence[float]) -> bool:
    """Protect only the exact leased cell in the player's current dimension."""
    return lease_book_for(state).get_lease(
        block_cell(pos), dimension=state.st.get("dimension"),
    ) is not None


def _forget_smelting_station(state: State, pos: Sequence[float], dimension: str) -> None:
    lease_book_for(state).complete_lease(pos, dimension=dimension)
    memo_for(state).remove_station("furnace", pos, dimension=dimension)


@contextmanager
def checked_smelting_station(
    ex: Executor, state: State, pos: Sequence[float], *, dimension: str | None = None,
    expected_kind: str | None = None,
) -> Generator[None, None, None]:
    """Verify the block before opening, and prune it if it disappears before the open."""
    # field imports reach -> nav, which queries this module's lease book.
    from .field import _fresh_block

    dim = _norm_dim(state.st.get("dimension"))
    if dimension is not None and dim != _norm_dim(dimension):
        raise Replan(f"熔炼工作站 {pos} 不在当前维度")
    name = bare(_fresh_block(ex, pos).get("name")).strip()
    if not name:
        raise Replan(f"暂无法确认熔炼工作站 {pos} 的方块")
    if name not in SMELTING_STATIONS:
        _forget_smelting_station(state, pos, dim)
        raise Replan(f"熔炼工作站 {pos} 已不存在：{name}")
    if expected_kind is not None and name != expected_kind:
        raise Replan(f"熔炼工作站 {pos} 已变为 {name}，不再是 {expected_kind}")
    try:
        yield
    except Replan as exc:
        cause = exc.__cause__
        if (
            isinstance(cause, ApiError) and str(exc) == str(cause)
            and cause.code == "bad_args" and "containerToOpen is neither a block nor an entity" in cause.message
        ):
            _forget_smelting_station(state, pos, dim)
        raise


def reset_all_furnace_leases() -> None:
    """Clear all per-state furnace lease books (primarily for test isolation)."""
    global _FALLBACK_BOOK
    with _REGISTRY_LOCK:
        _LEASE_BOOKS.clear()
        _FALLBACK_BOOK = None


def load_and_lease(
    ex: Executor, state: State, pos: Sequence[int | float], *, input_item: str,
    count: int, fuel_item: str | None, fuel_count: int = 1, station_kind: str = "furnace",
    expected_output: str | None = None, consumer: str = "", reservation_book: Any = None,
    view: dict | None = None, replace_fuel: bool = False,
    check_safety: Callable[[], None] | None = None,
    burn_fuel: str | None = None,
) -> Generator[dict, None, FurnaceLease]:
    """Prefer enough queued fuel on an empty batch; use carried fuel as a fallback.

    Explicit replace_fuel forces the carried-fuel path. None fuel_item requires
    enough queued fuel and never withdraws or deposits fuel.
    """
    kind = bare(station_kind).strip()
    smelt_seconds_per_item(kind)
    raw, fuel = bare(input_item).strip(), bare(fuel_item).strip()
    if not raw or (fuel_item is not None and not fuel):
        raise Replan("熔炉装料需要有效的输入物品与燃料物品")
    exp_out, cell = smelt_output_for(raw, expected_output), _norm_pos(pos)
    target = {"pos": list(cell)}
    dim = _norm_dim(state.snapshot().get("dimension"))
    book = lease_book_for(state)
    if book.get_lease(cell, dimension=dim) is not None:
        raise Replan(f"熔炉 {cell} 已有活跃租约，停止装料")
    if view is None:
        if check_safety is not None:
            check_safety()
        view = yield from window_view(ex, target)
    if bare(view.get("window")).strip() not in (kind, "furnace"):
        raise Replan(f"目标窗口 {view.get('window')!r} 与预期工作站 {kind} 不符")
    _positive_count(count)
    auto_fuel = (fuel_item is None or not replace_fuel) and bool(window_section(view, "fuel"))
    if auto_fuel and (window_section(view, "input") or window_section(view, "output")):
        raise Replan(f"熔炉 {cell} 仍有原料或成品，先处理已有炉批")
    queued = queued_fuel_capacity(view) if auto_fuel else None
    if queued is not None and queued[1] >= count:
        if check_safety is not None:
            check_safety()
        yield from _put(ex, state, target, {"op": "put", "item": raw, "count": count, "to": "input"})
        fuel, fuel_count, burn_fuel = "", 0, queued[0]
        card_hit("C-747", f"续烧 {count} 个 {raw}，租约记录槽内燃料 {burn_fuel}")
        card_hit("C-746", f"复用炉内 {burn_fuel}，仅投入 {count} 个 {raw}")
    elif fuel_item is None:
        raise Replan(f"熔炉 {cell} 未确认有足够槽内燃料，停止装料")
    else:
        yield from load_furnace(
            ex, state, target, raw_item=raw, raw_count=count, fuel_item=fuel, fuel_count=fuel_count,
            view=view, replace_fuel=replace_fuel or auto_fuel, output_item=exp_out, check_safety=check_safety,
        )
        if auto_fuel:
            card_hit("C-747", f"槽内燃料不足或不兼容，已换成 {fuel} 并投入 {count} 个 {raw}")
    try:
        rec_fn = getattr(memo_for(state), "record_station", None)
        if callable(rec_fn):
            rec_fn(kind, cell, dimension=dim)
    except Exception:
        pass
    return book.register_lease(
        cell, dimension=dim, station_kind=kind, input_item=raw, expected_output=exp_out,
        count=count, consumer=consumer, returns_empty_bucket=(fuel == "lava_bucket"),
        reservation_book=reservation_book, state=state, fuel_item=fuel, fuel_count=fuel_count,
        burn_fuel=burn_fuel,
    )


def window_open_timeout(exc: Replan) -> ApiError | None:
    cause = exc.__cause__
    if not isinstance(cause, ApiError) or str(exc) != str(cause):
        return None  # e.g. Executor preemption wrapping a late window_timeout.
    extra = cause.extra
    if (extra.get("interrupted_by") or extra.get("dimension_changed")
            or extra.get("cause") in ("hurt", "death", "server_changed")):
        return None
    if cause.code == "no_window":
        card_hit("C-575", "已核验熔炉未打开界面，纳入开窗恢复")
        return cause
    if cause.code == "window_timeout" or (
        cause.code in ("timeout", "bad_args") and "windowopen" in cause.message.lower()
        and "did not fire within timeout" in cause.message.lower()
    ):
        return cause
    return None


def view_iron_lease(
    ex: Executor, target: dict, book: FurnaceLeaseBook, lease: FurnaceLease, *, state: State | None = None,
) -> Generator[dict, None, dict]:
    """Open a checked station, retrying a transient no_window once before deferring."""
    if book.iron_window_deferred(lease):
        raise IronWindowDeferred(f"熔炉 {lease.pos} 开窗暂缓")
    state = ex.state if state is None else state
    origin, hp = state.st.get("pos"), state.hp
    scope, epoch, hurt_at = state.world_scope(), ex._preempt_epoch, state.last_hurt_at

    def context_changed() -> bool:
        intent = state.safety_intent or {}
        return (state.world_scope() != scope or ex._preempt_epoch != epoch
                or state.last_hurt_at != hurt_at or state.hp < hp or state.in_safe_mode
                or (intent.get("severity") == "urgent" and time.monotonic() < intent.get("expires_at", math.inf)))

    for attempt in range(2):
        try:
            view = attempt_cell_action(state, "window_view", lease.pos, lambda: ex.window_view(target, retries=0))
        except Replan as exc:
            cause = window_open_timeout(exc)
            if cause is None or context_changed():
                raise
            if attempt == 0 and cause.code == "no_window":
                yield rec("window_view", target=target, error_code=cause.code, error_msg=str(exc))
                time.sleep(0.3)
                if context_changed():
                    raise
                current = state.refresh_status(ex.client, max_age_s=0)
                if (not origin or current.get("pos") != origin or current.get("alive") is False
                        or current.get("ready") is False or context_changed()):
                    raise Replan("铁炉复开前站位或安全状态已变化") from None
                card_hit("C-1053", "铁炉租约遇 no_window，原地复核安全后重开一次")
                continue
            if delay := book.record_iron_window_timeout(lease):
                card_hit("C-188", "活跃铁锭租约开窗超时，按炉位与维度退避")
                yield rec("iron_lease_window_deferred", pos=list(lease.pos), dimension=lease.dimension,
                          backoff_s=delay, error_code=cause.code)
                raise IronWindowDeferred(str(exc)) from cause
            raise
        break
    observed = isinstance(view.get("sections"), dict)
    station_window = bare(view.get("window")).strip() in SMELTING_STATIONS
    if observed and station_window:
        book.clear_iron_window_backoff(lease)
    yield rec("window_view", view, target=target)
    if not observed:
        raise Replan("窗口观察未提供 sections，无法确认槽位")
    if not station_window:
        raise Replan(f"目标窗口 {view.get('window')!r} 不是有效熔炼工作站")
    return view


def collect_leased(
    ex: Executor, state: State, lease: FurnaceLease, *, view: dict | None = None,
    check_safety: Callable[[], None] | None = None,
) -> Generator[dict, None, int]:
    """Collect the witnessed output, including an early partial batch."""
    target = {"pos": list(lease.pos)}
    book = lease_book_for(state)
    with checked_smelting_station(ex, state, lease.pos, dimension=lease.dimension):
        if view is None:
            if check_safety is not None:
                check_safety()
            if lease.expected_output == "iron_ingot":
                view = yield from view_iron_lease(ex, target, book, lease, state=state)
            else:
                view = yield from window_view(ex, target)
        if bare(view.get("window")).strip() not in SMELTING_STATIONS:
            raise Replan(f"目标窗口 {view.get('window')!r} 不是有效熔炼工作站")
        out_item = bare(lease.expected_output).strip()
        available = window_amount(view, "output", out_item)
        collected = 0
        if available > 0:
            scope = _output_take_scope(ex, state)
            try:
                _, collected, _ = yield from _take_with_space(
                    ex, state, target, view, "output", out_item, available, check_safety=check_safety,
                    on_recovered=lambda: card_hit("C-735", f"满包清槽后取回熔炉租约产物 {out_item}"),
                )
            except Replan as exc:
                cause = exc.__cause__
                if not isinstance(cause, ApiError) or cause.code != "no_output" or str(exc) != str(cause):
                    raise
                extra = cause.extra
                if (scope is None or _output_take_scope(ex, state) != scope
                        or extra.get("interrupted_by") or extra.get("dimension_changed")
                        or extra.get("cause") in ("hurt", "death", "server_changed")):
                    raise
                yield rec("window_act", target=target, error_code=cause.code, error=extra)
                if check_safety is not None:
                    check_safety()
                if _output_take_scope(ex, state) != scope:
                    raise
                fresh = yield from window_view(ex, target, retries=0)
                sections = fresh["sections"]
                if (_output_take_scope(ex, state) != scope or fresh.get("interrupted_by")
                        or fresh.get("dimension_changed") or bare(fresh.get("window")) != lease.station_kind
                        or sections.get("input") != [] or sections.get("output") != []
                        or lease.returns_empty_bucket):
                    raise
                book.update_after_pickup(lease, count=lease.count, wait_for_bucket=False, batch_done=True)
                card_hit("C-1199", "熔炉取物报 no_output，复核原料和产物槽皆空后结清租约")
                # The rejected action dirtied the inventory; reclaim needs current bag space.
                state.refresh_inventory(ex.client)
                return 0
        remaining = max(0, lease.count - collected)
        batch_done = remaining == 0 or not window_section(view, "input")
        wait_for_bucket = lease.returns_empty_bucket
        bucket_avail = window_amount(view, "fuel", "bucket") if batch_done and wait_for_bucket else 0
        if bucket_avail > 0:
            # Commit confirmed output before another interruptible window action.
            book.update_after_pickup(lease, count=remaining, wait_for_bucket=True, batch_done=batch_done)
            if check_safety is not None:
                check_safety()
            _, bucket_gained, _ = yield from _take(
                ex, state, target, "fuel", "bucket", bucket_avail, allow_partial_on_full=True,
            )
            wait_for_bucket = bucket_gained < bucket_avail
        book.update_after_pickup(lease, count=remaining, wait_for_bucket=wait_for_bucket, batch_done=batch_done)
    return collected
