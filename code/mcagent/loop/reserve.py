"""Material reservations over inventory snapshots, with explicit settlement."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import threading
from typing import Any, Literal, Optional
import weakref

from ..cardhit import card_hit
from ..runtime import Replan, State
from ..skills.items import bare
from ..skills.pick_budget import (
    IRON_PICK_INGOTS, IRON_PICK_STICKS, _MIN_TOTAL_USES,
    iron_pick_entries, iron_pick_reserve,
)

ReservationMode = Literal["consume", "borrow", "in_transit"]
StockMode = Literal["consume", "borrow"]
_BUCKETS = frozenset((
    "bucket", "water_bucket", "lava_bucket", "milk_bucket", "powder_snow_bucket",
    "cod_bucket", "salmon_bucket", "pufferfish_bucket", "tropical_fish_bucket",
    "axolotl_bucket", "tadpole_bucket",
))
_STICK_RESERVE_PICKS = frozenset(("wooden_pickaxe", "stone_pickaxe", "copper_pickaxe"))


def _spare_stick_capacity(state: State, spend_sticks: int, *, wooden_picks: int = 0) -> int:
    """Count remaining sticks plus complete, same-wood batches craftable on hand."""
    from ..skills.recipes import RECIPES, _ingredient_items

    left = state.count("stick") - spend_sticks
    stick_recipe = RECIPES["stick"]
    plank_tag, batch_cost = stick_recipe.ingredients[0]
    plank_cost = wooden_picks * RECIPES["wooden_pickaxe"].ingredients[0][1]
    batches = lost_batches = 0
    for plank in _ingredient_items(plank_tag):
        recipe = RECIPES[plank]
        stock = state.count(plank) + recipe.output * sum(
            state.count(source) for source in _ingredient_items(recipe.ingredients[0][0])
        )
        batches += stock // batch_cost
        if plank_cost and stock >= plank_cost:
            # The gateway chooses the wood type for the pickaxe; budget for the worst choice.
            lost_batches = max(lost_batches, stock // batch_cost - (stock - plank_cost) // batch_cost)
    if plank_cost and not lost_batches:
        return left
    return left + (batches - lost_batches) * stick_recipe.output


@dataclass(frozen=True)
class Reservation:
    consumer: str
    item: str
    count: int
    mode: ReservationMode
    for_pick: bool = False


class ReservationBook:
    """Single scheduling loop owns this book. Entries in transit are outside inventory."""

    def __init__(self, safety_floor: Mapping[str, int] | None = None):
        self._safety_floor = {bare(item): count for item, count in (safety_floor or {}).items()}
        if any(type(count) is not int or count < 0 for count in self._safety_floor.values()):
            raise ValueError("安全底线须为非负整数")
        self._entries: dict[tuple[str, str, ReservationMode], Reservation] = {}
        self._scope: tuple[str | None, object, float | None] | None = None
        self.stale = False

    @property
    def entries(self) -> tuple[Reservation, ...]:
        return tuple(self._entries.values())

    @staticmethod
    def _state_scope(state: State, status: dict) -> tuple[str | None, object, float | None]:
        dimension = status.get("dimension")
        reported = (status.get("last_death") or {}).get("t")
        try:
            latest_seen = state.deaths[-1]
        except IndexError:
            latest_seen = None
        return bare(dimension) or None, reported, latest_seen

    def observe(self, state: State) -> bool:
        """Detect native death evidence or a known dimension transition, without any API I/O."""
        status = state.snapshot()
        actual = self._state_scope(state, status)
        if status.get("alive") is False:
            self.stale = True
        if self._scope is not None:
            old_dimension, old_reported, old_seen = self._scope
            dimension, reported, seen = actual
            if ((dimension is not None and old_dimension is not None and dimension != old_dimension)
                    or (reported is not None and reported != old_reported) or seen != old_seen):
                self.stale = True
            actual = dimension or old_dimension, reported if reported is not None else old_reported, seen
        self._scope = actual
        return not self.stale

    def reset(self, state: State) -> None:
        """Discard old allocations after the caller has reconciled current stock and windows."""
        self._entries.clear()
        self._scope = None
        self.stale = False
        self.observe(state)

    def _available(self, state: State, item: str, reserved: tuple[Reservation, ...]) -> int:
        exact = state.count(item) - self._safety_floor.get(item, 0)
        exact -= sum(entry.count for entry in reserved if entry.item == item)
        if item not in _BUCKETS:
            return max(0, exact)
        # A bucket held for one goal remains reserved when it becomes a different bucket variant.
        shared = sum(max(0, state.count(name) - self._safety_floor.get(name, 0)) for name in _BUCKETS)
        shared -= sum(entry.count for entry in reserved if entry.item in _BUCKETS)
        return max(0, min(exact, shared))

    @staticmethod
    def _pick_floor(state: State, item: str, reserved: Iterable[Reservation]) -> int:
        floor = iron_pick_reserve(state, item)
        if not floor:
            return 0
        return max(0, floor - sum(r.count for r in reserved if r.for_pick and r.item == item))

    @classmethod
    def _fits_pick_floor(cls, state: State, item: str, count: int, available: int,
                        reserved: Iterable[Reservation] = (), *, craft_item: str | None = None) -> bool:
        if available < count:
            return False
        floor = cls._pick_floor(state, item, reserved)
        if (item == "iron_ingot" and not floor and available - count < IRON_PICK_INGOTS
                and iron_pick_reserve(state, item) == 0):
            card_hit("C-611", "已有铁级镐，允许消耗原本留给备用镐的铁锭")
        if available - floor < count:
            if item == "iron_ingot" and craft_item == "iron_boots":
                from ..skills.iron_gear import opening_iron_armor

                # Respect explicit allocations, and permit only the first-pick floor exception.
                if opening_iron_armor(state) == (craft_item, count):
                    card_hit("C-1343", "原 C-1298：未取得首镐，使用可用铁锭制作首件铁靴")
                    return True
            if item == "stick" and craft_item in _STICK_RESERVE_PICKS:
                from ..skills.mine_return import mine_exit_recovery_active

                if mine_exit_recovery_active(state):
                    if craft_item == "copper_pickaxe":
                        card_hit("C-545", "返表补铜镐允许动用备用铁镐的木棍")
                    return True
                wooden_picks = (count + IRON_PICK_STICKS - 1) // IRON_PICK_STICKS if craft_item == "wooden_pickaxe" else 0
                unavailable = state.count("stick") - available
                if _spare_stick_capacity(state, count + unavailable, wooden_picks=wooden_picks) >= IRON_PICK_STICKS:
                    card_hit("C-545", f"余木能补回备用铁镐的木棍，放行 {craft_item}")
                    return True
                if craft_item != "wooden_pickaxe" and any(
                    name in ("iron_pickaxe", "diamond_pickaxe") and left is not None and left >= _MIN_TOTAL_USES
                    for name, _, left in iron_pick_entries(state)
                ):
                    card_hit("C-545", f"有耐久充足的铁镐或钻镐，放行 {craft_item} 分担磨损")
                    return True
            card_hit("C-328", f"首把铁镐预留挡住 {item}×{count}，可用库存 {available}")
            return False
        return True

    def available(self, state: State, item: str, consumer: str | None = None) -> int:
        if not self.observe(state) or state.inventory_dirty:
            return 0
        reserved = tuple(entry for entry in self.entries
                         if entry.mode != "in_transit" and entry.consumer != consumer)
        item = bare(item)
        available = self._available(state, item, reserved)
        if any(r.for_pick and r.consumer == consumer and r.item == item for r in self._entries.values()):
            return available
        return max(0, available - self._pick_floor(state, item, reserved))

    def reserve(self, state: State, consumer: str, item: str, count: int, *,
                mode: StockMode = "consume") -> bool:
        """Set the requested amount on one consumer/item/mode key, atomically on success."""
        item = bare(item)
        if not consumer or not item or type(count) is not int or count < 1 or mode not in ("consume", "borrow"):
            raise ValueError("预留需要消费者、物品、正整数数量与有效模式")
        if not self.observe(state) or state.inventory_dirty:
            return False
        key = consumer, item, mode
        other = tuple(entry for other_key, entry in self._entries.items()
                      if other_key != key and entry.mode != "in_transit")
        if not self._fits_pick_floor(state, item, count, self._available(state, item, other), other):
            return False
        self._entries[key] = Reservation(consumer, item, count, mode)
        return True

    def _plan_entries(self, state: State, consumer: str, requirements: Iterable[tuple[str, int, StockMode]],
                      *, for_pick: bool, craft_item: str | None) -> dict[tuple[str, str, ReservationMode], Reservation] | None:
        amounts: dict[tuple[str, StockMode], int] = {}
        for item, count, mode in requirements:
            item = bare(item)
            if not item or type(count) is not int or count < 1 or mode not in ("consume", "borrow"):
                raise ValueError("物资计划需要物品、正整数数量与有效模式")
            key = (item, mode)
            amounts[key] = amounts.get(key, 0) + count
        if not consumer:
            raise ValueError("物资计划需要消费者")
        if amounts and (not self.observe(state) or state.inventory_dirty):
            return None
        held = [entry for entry in self.entries if entry.consumer != consumer and entry.mode != "in_transit"]
        planned = {}
        for (item, mode), count in amounts.items():
            available = self._available(state, item, tuple(held))
            if available < count or (not for_pick and not self._fits_pick_floor(
                state, item, count, available, held, craft_item=craft_item,
            )):
                return None
            entry = Reservation(consumer, item, count, mode, for_pick)
            planned[(consumer, item, mode)] = entry
            held.append(entry)
        return planned

    def can_reserve_plan(self, state: State, consumer: str, requirements: Iterable[tuple[str, int, StockMode]],
                         *, for_pick: bool = False, craft_item: str | None = None) -> bool:
        """Check the whole plan against other consumers and its own combined requests."""
        return self._plan_entries(state, consumer, requirements, for_pick=for_pick, craft_item=craft_item) is not None

    def reserve_plan(self, state: State, consumer: str, requirements: Iterable[tuple[str, int, StockMode]],
                     *, for_pick: bool = False, craft_item: str | None = None) -> bool:
        """Atomically replace this consumer's stock plan, keeping existing container entries."""
        planned = self._plan_entries(state, consumer, requirements, for_pick=for_pick, craft_item=craft_item)
        if planned is None:
            return False
        self.release(consumer, mode="consume")
        self.release(consumer, mode="borrow")
        self._entries.update(planned)
        return True

    def move_to_container(
        self, state: State, consumer: str, item: str, count: int, *, from_mode: StockMode = "consume",
    ) -> bool:
        """Transfer a witnessed departure from stock into a window entry."""
        item = bare(item)
        if type(count) is not int or count < 1 or from_mode not in ("consume", "borrow"):
            raise ValueError("移动到容器需要已确认的正整数数量和库存预留模式")
        if not self.observe(state):
            return False
        key = consumer, item, from_mode
        prior = self._entries.get(key)
        if prior is None or prior.count < count:
            return False
        transit_key = consumer, item, "in_transit"
        transit = self._entries.get(transit_key)
        self._entries[transit_key] = Reservation(
            consumer, item, count + (transit.count if transit else 0), "in_transit",
        )
        if prior.count == count:
            del self._entries[key]
        else:
            self._entries[key] = Reservation(consumer, item, prior.count - count, from_mode, prior.for_pick)
        return True

    def release(self, consumer: str, item: str | None = None, *,
                mode: ReservationMode | None = None) -> None:
        """Release all matching entries after cancellation, consumption or confirmed recovery."""
        for key, entry in tuple(self._entries.items()):
            if (entry.consumer == consumer and (item is None or entry.item == bare(item))
                    and (mode is None or entry.mode == mode)):
                del self._entries[key]

    def trim_background_shelter_stock(self) -> None:
        """Keep at most one stack of blast blocks for deferred shelter work."""
        remaining = 64
        for key, entry in tuple(self._entries.items()):
            if (entry.mode == "in_transit" or entry.item not in ("cobblestone", "cobbled_deepslate")
                    or not (entry.consumer == "build_spawn_shelter"
                            or entry.consumer.startswith("camp:shelter:")
                            or ":camp:shelter:" in entry.consumer)):
                continue
            keep = min(entry.count, remaining)
            remaining -= keep
            if keep < entry.count:
                if keep:
                    self._entries[key] = replace(entry, count=keep)
                else:
                    del self._entries[key]
                card_hit("C-1059", f"背包紧张，暂缓避难所预留 {entry.item} ×{entry.count - keep}")


_BOOK_LOCK = threading.RLock()
_STATE_BOOKS: weakref.WeakKeyDictionary[Any, ReservationBook] = weakref.WeakKeyDictionary()


def bind_reservation_book(state: Any, book: Optional[ReservationBook]) -> None:
    """将活跃的 `ReservationBook` 绑定到 `State`（供存箱等技能查询预留物资）。"""
    if state is None:
        return
    with _BOOK_LOCK:
        try:
            if book is None:
                _STATE_BOOKS.pop(state, None)
            else:
                _STATE_BOOKS[state] = book
        except TypeError:
            pass


def reservation_book_for(state: Any) -> Optional[ReservationBook]:
    """查询绑定到 `State` 的 `ReservationBook`（优先读取 `state.reservations` 属性）。"""
    if state is None:
        return None
    direct = getattr(state, "reservations", None)
    if isinstance(direct, ReservationBook):
        return direct
    with _BOOK_LOCK:
        try:
            return _STATE_BOOKS.get(state)
        except TypeError:
            return None


def reserved_item_counts(state: Any, book: Optional[ReservationBook] = None) -> dict[str, int]:
    """统计当前在背包中被预留（非 `in_transit`）的各物品总量。"""
    resolved = book if book is not None else reservation_book_for(state)
    if resolved is None:
        return {}
    counts: dict[str, int] = {}
    for entry in resolved.entries:
        if entry.mode == "in_transit" or entry.count <= 0:
            continue
        name = bare(entry.item)
        if name:
            counts[name] = counts.get(name, 0) + int(entry.count)
    for item in ("iron_ingot", "stick"):
        held = min(state.count(item), resolved._pick_floor(state, item, (
            entry for entry in resolved.entries if entry.mode != "in_transit"
        )))
        if held:
            counts[item] = counts.get(item, 0) + held
    return counts


PORTAL_OBSIDIAN_HOLD = 10
ENCHANT_OBSIDIAN_HOLD = 4


def goal_deposit_hold(state: State, item: str, carried: int = 0) -> int:
    """C-1526: stock the next mainline build consumes is not bankable surplus.

    This is a deposit-time hold, not a ``ReservationBook`` entry: a booking would also hide the
    obsidian from ``BuildAndEnterPortal.material_plan`` and block the very skill it feeds.
    """
    name = bare(item)
    qty = int(carried) if carried else state.count(name)
    if name != "obsidian" or qty <= 0:
        return 0
    snap = state.snapshot()
    if bare(snap.get("dimension") or "overworld") != "overworld":
        return 0
    from ..skills.nether_site import portal_igniter
    from ..skills.world_memo import memo_for

    if memo_for(state).has_active_portal(dimension="overworld"):
        return 0
    if portal_igniter(state) is not None or (state.count("flint") >= 1 and state.count("iron_ingot") >= 1):
        return min(qty, PORTAL_OBSIDIAN_HOLD)
    if (not state.count("enchanting_table") and state.count("lapis_lazuli") >= 1
            and state.count("diamond") >= 2):
        return min(qty, ENCHANT_OBSIDIAN_HOLD)
    return 0


def check_craft_pick_reserve(state: State, item: str, count: int, client: Any) -> None:
    """Protect the same stock when a skill crafts internally without a material plan."""
    from ..skills.recipes import RECIPES

    item = bare(item)
    if item in ("iron_pickaxe", "diamond_pickaxe"):
        return
    recipe = RECIPES.get(item)
    ingredients = recipe.ingredients if recipe is not None else (("iron_ingot", 9),) if item == "iron_block" else ()
    for name, cost in ingredients:
        if name not in ("iron_ingot", "stick") or reservation_book_for(state) is None:
            continue
        if state.inventory_dirty:
            state.refresh_inventory(client)
        if name == "stick" and item in ("stone_pickaxe", "wooden_pickaxe"):
            from ..skills.iron import _IRON_BRANCH_MAX_Y

            # At the iron layer, keep a working pick for cutting and returning.
            if (pos := state.st.get("pos")) and pos[1] <= _IRON_BRANCH_MAX_Y and state.world_scope()[0] == "overworld":
                continue
        available, needed = state.count(name), cost * count
        if available >= needed and not ReservationBook._fits_pick_floor(
            state, name, needed, available, craft_item=item,
        ):
            raise Replan(f"合成 {item} 不能动用首把铁镐预留的 {name}")
