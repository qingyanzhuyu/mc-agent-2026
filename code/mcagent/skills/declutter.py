"""Relieve inventory pressure in place without spending useful or reserved stock."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from math import dist
from time import monotonic
from typing import NamedTuple, TYPE_CHECKING
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import Replan
from .base import Skill, rec
from .camp_plan import empty_slot_count
from .items import bare
from .observations import refresh_inventory
from .registry import register
from .sightline import Point3, feet_pos

if TYPE_CHECKING:
    from ..loop.reserve import ReservationBook
    from ..runtime import Executor, State

_DROP_ALL = frozenset({
    "oak_leaves", "spruce_leaves", "birch_leaves", "jungle_leaves", "acacia_leaves",
    "dark_oak_leaves", "mangrove_leaves", "cherry_leaves", "pale_oak_leaves",
    "azalea_leaves", "flowering_azalea_leaves", "leaf_litter", "dead_bush", "short_grass",
    "tall_grass", "fern", "large_fern", "vine", "diorite", "granite", "andesite", "tuff",
    "calcite", "dripstone_block",
})
_KEEP_FOUR = frozenset({
    "oak_sapling", "spruce_sapling", "birch_sapling", "jungle_sapling", "acacia_sapling",
    "dark_oak_sapling", "cherry_sapling", "pale_oak_sapling", "mangrove_propagule",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "red_tulip",
    "orange_tulip", "white_tulip", "pink_tulip", "oxeye_daisy", "cornflower",
    "lily_of_the_valley", "wither_rose", "torchflower", "sunflower", "lilac", "rose_bush",
    "peony", "pitcher_plant", "pink_petals", "wildflowers", "open_eyeblossom", "closed_eyeblossom",
    "spore_blossom",
})
_MINING_BYPRODUCT_KEEP = {"raw_copper": 64, "gravel": 32, "flint": 16}
_KEEP = {**dict.fromkeys(_DROP_ALL, 0), **dict.fromkeys(_KEEP_FOUR, 4),
         "dirt": 64, "sand": 64, "rotten_flesh": 8, **_MINING_BYPRODUCT_KEEP}
_AGGRESSIVE_KEEP = {**_KEEP, **dict.fromkeys(_KEEP_FOUR, 0),
                    "dirt": 16, "raw_copper": 16, "rotten_flesh": 0}
_POST_IRON_RAW_COPPER_KEEP = 16
_BRIDGE_STONE = ("cobblestone", "cobbled_deepslate")
_PLAIN_FIELDS = frozenset({"name", "count", "slot"})
PRESSURE_SLOTS = 2
_TARGET_SLOTS = 4
_PICKUP_BACKOFF_S = 25.0
_PICKUP_BACKOFF_CAP_S = 300.0
_PICKUP_BACKOFF_MAX_HITS = 4  # 25s * 2**4 reaches the cap.
_PICKUP_BACKOFF_RADIUS = 3.0


_WorldScope = tuple[str, int, int]


class _RecentDrop(NamedTuple):
    scope: _WorldScope
    pos: Point3
    remaining: dict[str, int]  # Expected inventory counts after each drop.
    hits: int
    dropped_at: float
    until: float | None  # None until the current drop's first suspected pickup.


_RECENT_DROPS: WeakKeyDictionary[State, _RecentDrop] = WeakKeyDictionary()


def _observed_pos(state: State) -> Point3 | None:
    try:
        return feet_pos(state.st)
    except Replan:
        return None


def _nearby_drop(state: State, scope: _WorldScope, pos: Point3) -> _RecentDrop | None:
    recent = _RECENT_DROPS.get(state)
    if recent is not None and (
        recent.scope != scope or dist(pos, recent.pos) >= _PICKUP_BACKOFF_RADIUS
    ):
        del _RECENT_DROPS[state]
        return None
    return recent


def _remember_drop(state: State, scope: _WorldScope, pos: Point3, item: str, remaining: int) -> None:
    recent = _nearby_drop(state, scope, pos)
    now = monotonic()
    if recent is None:
        _RECENT_DROPS[state] = _RecentDrop(scope, pos, {item: remaining}, 0, now, None)
        return
    # Keep the original location as the anchor; shuffling within 3m cannot reset it.
    hits = recent.hits if item in recent.remaining else 0
    if hits < recent.hits:
        card_hit("C-580", "丢弃本站位的新杂物，重置吸回退避级别")
    recent.remaining[item] = remaining
    _RECENT_DROPS[state] = recent._replace(hits=hits, dropped_at=now, until=None)


def _pickup_backoff(state: State, plan: list[tuple[str, int]], *, aggressive: bool = False) -> list[tuple[str, int]]:
    """Filter same-site repeat drops; new junk can still free slots during backoff."""
    if not plan or state not in _RECENT_DROPS or (pos := _observed_pos(state)) is None:
        return plan
    recent = _nearby_drop(state, state.world_scope(), pos)
    if recent is None:
        return plan
    # A lower quota can spend retained stock, but not stock that reappeared after a drop.
    fresh = [row for row in plan if row[0] not in recent.remaining
             or (aggressive and state.count(row[0]) <= recent.remaining[row[0]])]
    if fresh:
        return fresh

    now = monotonic()
    until = recent.until
    if until is None:
        if now - recent.dropped_at >= _PICKUP_BACKOFF_CAP_S:
            return plan  # Too late to infer pickup from this drop.
        # One hit per actual drop round, not per planner/menu check.
        hits = min(recent.hits + 1, _PICKUP_BACKOFF_MAX_HITS)
        delay = min(_PICKUP_BACKOFF_CAP_S, _PICKUP_BACKOFF_S * 2**hits)
        until = now + delay
        _RECENT_DROPS[state] = recent._replace(hits=hits, until=until)
        card_hit("C-580", f"同位再次满包且仅有已丢杂物，退避 {delay:g} 秒")
    if now < until:
        card_hit("C-402", "近站位满包且疑似吸回刚丢的杂物，暂缓再次清包")
        return []
    return plan


def select_junk(
    state: State, reservations: ReservationBook | None = None, *, aggressive: bool = False,
) -> list[tuple[str, int]]:
    """Return name-addressed drops within the explicit allowlist and carry quotas."""
    from ..loop.reserve import reserved_item_counts

    reserved = reserved_item_counts(state, reservations)
    quotas = _AGGRESSIVE_KEEP if aggressive else _KEEP
    inv = state.inventory
    totals: dict[str, int] = {}
    protected = set()
    for stack in inv.get("items") or ():
        if not isinstance(stack, Mapping):
            continue
        item = bare(stack.get("name"))
        if item not in quotas and item not in _BRIDGE_STONE:
            continue
        count = stack.get("count")
        if stack.keys() <= _PLAIN_FIELDS and type(count) is int and count > 0:
            totals[item] = totals.get(item, 0) + count
        else:
            # §4.13 cannot choose which same-name stack to drop.
            protected.add(item)
    for slot in ("held", "offhand"):
        stack = inv.get(slot)
        if isinstance(stack, Mapping) and (slot == "offhand" or not stack.keys() <= _PLAIN_FIELDS):
            protected.add(bare(stack.get("name")))

    free = {item: total - reserved.get(item, 0) for item, total in totals.items() if item not in protected}
    plan = []
    for item, qty in free.items():
        carry = quotas.get(item)
        if carry is None:
            continue
        if not aggressive and item == "raw_copper" and qty > _POST_IRON_RAW_COPPER_KEEP:
            from .iron_gear import has_outgrown_copper  # iron_gear also uses select_junk.

            if has_outgrown_copper(state):
                carry = _POST_IRON_RAW_COPPER_KEEP
        if qty > carry:
            plan.append((item, qty - carry))
    keep = 64 if aggressive else 4 * 64
    for item in _BRIDGE_STONE:
        qty = max(0, free.get(item, 0))
        retained = min(qty, keep)
        keep -= retained
        if qty > retained:
            plan.append((item, qty - retained))
    # Prefer clearing whole item names over partial drops which may not free a slot.
    plan.sort(key=lambda row: (row[1] != totals[row[0]], row[1]))
    return plan


class DropUnconfirmed(Replan):
    """A drop returned, but the bag did not confirm losing the requested items."""


def drop_junk_in_place(
    ex: Executor, state: State, *, target_slots: int, protected: Collection[str] = (), aggressive: bool = False,
):
    """Drop surplus using the requested quotas, preserving reservations and pickup backoff."""
    scope, epoch = state.world_scope(), ex._preempt_epoch
    refresh_inventory(ex, state)
    slots = empty_slot_count(state)
    if slots is None or slots > PRESSURE_SLOTS:
        return
    attempted = set()
    while slots is not None and slots < target_slots:
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("就地清包被安全状态或世界变更中断")
        plan = _pickup_backoff(
            state, [row for row in select_junk(state, aggressive=aggressive)
                    if row[0] not in attempted and row[0] not in protected],
            aggressive=aggressive,
        )
        if not plan:
            return
        item, count = plan[0]
        attempted.add(item)
        before = state.count(item)
        pos = _observed_pos(state)
        receipt = ex.drop(item, count)
        # A confirmed action can outlive this generator if Safety aborts at the yield.
        if (pos is not None and not receipt.get("interrupted_by")
                and state.world_scope() == scope and ex._preempt_epoch == epoch):
            _remember_drop(state, scope, pos, item, before - count)
        yield rec("drop", receipt, item=item, count=count)
        if receipt.get("interrupted_by") or state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("就地清包被安全状态或世界变更中断")
        state.refresh_inventory(ex.client)
        remaining = state.count(item)
        if before - remaining < count:
            raise DropUnconfirmed(f"丢弃 {item} 后背包未确认减少 {count} 个")
        if not aggressive and item == "raw_copper":
            from .iron_gear import has_outgrown_copper

            if has_outgrown_copper(state):
                card_hit("C-832", f"铁后清包确认丢弃富余粗铜 {count} 个，剩余 {remaining} 个")
        if aggressive:
            card_hit("C-837", f"按紧急配额清包，已丢弃 {item}")
        elif item in _MINING_BYPRODUCT_KEEP:
            card_hit("C-837", f"按新增矿副产物配额清包，已丢弃多余 {item}")
        slots = empty_slot_count(state)


@register
class DropJunk(Skill):
    name, goal = "drop_junk", "inventory:declutter"
    description = "背包将满时就地丢白名单杂物，保留配额、预留与特殊物品"

    @classmethod
    def blocked(cls, state: State) -> str:
        slots = empty_slot_count(state)
        if slots is None or slots > PRESSURE_SLOTS:
            return "背包未确认将满"
        plan = select_junk(state)
        if not plan:
            return "没有可安全丢弃的杂物"
        return "" if _pickup_backoff(state, plan) else "疑似在原地吸回刚丢的杂物，暂缓重复清包"

    def run(self, ex: Executor, state: State):
        yield from drop_junk_in_place(ex, state, target_slots=_TARGET_SLOTS)
