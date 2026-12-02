"""Relieve inventory pressure in place without spending useful or reserved stock."""
from __future__ import annotations

from collections.abc import Mapping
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
from .sightline import Cell, Point3, block_cell, feet_pos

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
_KEEP = {**dict.fromkeys(_DROP_ALL, 0), **dict.fromkeys(_KEEP_FOUR, 4),
         "dirt": 64, "sand": 64, "rotten_flesh": 8}
_BRIDGE_STONE = ("cobblestone", "cobbled_deepslate")
_PLAIN_FIELDS = frozenset({"name", "count", "slot"})
PRESSURE_SLOTS = 2
_TARGET_SLOTS = 4
_PICKUP_BACKOFF_S = 25.0
_PICKUP_BACKOFF_RADIUS = 3.0


class _RecentDrop(NamedTuple):
    until: float
    pos: Point3
    items: set[str]


_WorldScope = tuple[str, int, int]
_RECENT_DROPS: WeakKeyDictionary[State, dict[tuple[_WorldScope, Cell], _RecentDrop]] = WeakKeyDictionary()


def _observed_pos(state: State) -> Point3 | None:
    try:
        return feet_pos(state.st)
    except Replan:
        return None


def _remember_drop(state: State, scope: _WorldScope, pos: Point3, item: str) -> None:
    sites = _RECENT_DROPS.setdefault(state, {})
    site = (scope, block_cell(pos))
    now = monotonic()
    recent = sites.get(site)
    items = recent.items if recent is not None and now < recent.until else set()
    items.add(item)
    sites[site] = _RecentDrop(now + _PICKUP_BACKOFF_S, pos, items)


def _pickup_backoff(state: State, plan: list[tuple[str, int]]) -> str:
    sites = _RECENT_DROPS.get(state)
    if not sites or (pos := _observed_pos(state)) is None:
        return ""
    scope, now = state.world_scope(), monotonic()
    picked_back_up = False
    for site, recent in list(sites.items()):
        if site[0] != scope or now >= recent.until or dist(pos, recent.pos) >= _PICKUP_BACKOFF_RADIUS:
            del sites[site]
        elif not picked_back_up and any(item in recent.items for item, _ in plan):
            picked_back_up = True
    if picked_back_up:
        card_hit("C-402", "近站位满包且疑似吸回刚丢的杂物，暂缓再次清包")
        return "疑似在原地吸回刚丢的杂物，暂缓重复清包"
    return ""


def select_junk(state: State, reservations: ReservationBook | None = None) -> list[tuple[str, int]]:
    """Return name-addressed drops within the explicit allowlist and carry quotas."""
    from ..loop.reserve import reserved_item_counts

    reserved = reserved_item_counts(state, reservations)
    inv = state.inventory
    totals: dict[str, int] = {}
    protected = set()
    for stack in inv.get("items") or ():
        if not isinstance(stack, Mapping):
            continue
        item = bare(stack.get("name"))
        if item not in _KEEP and item not in _BRIDGE_STONE:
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
    plan = [(item, excess) for item, qty in free.items()
            if item in _KEEP and (excess := qty - _KEEP[item]) > 0]
    keep = 4 * 64
    for item in _BRIDGE_STONE:
        qty = max(0, free.get(item, 0))
        retained = min(qty, keep)
        keep -= retained
        if qty > retained:
            plan.append((item, qty - retained))
    # Prefer clearing whole item names over partial drops which may not free a slot.
    plan.sort(key=lambda row: (row[1] != totals[row[0]], row[1]))
    return plan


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
        return _pickup_backoff(state, plan)

    def run(self, ex: Executor, state: State):
        scope, epoch = state.world_scope(), ex._preempt_epoch
        refresh_inventory(ex, state)
        slots = empty_slot_count(state)
        if slots is None or slots > PRESSURE_SLOTS:
            return
        attempted = set()
        while slots is not None and slots < _TARGET_SLOTS:
            if state.world_scope() != scope or ex._preempt_epoch != epoch:
                raise Replan("就地清包被安全状态或世界变更中断")
            plan = [row for row in select_junk(state) if row[0] not in attempted]
            if not plan or _pickup_backoff(state, plan):
                return
            item, count = plan[0]
            attempted.add(item)
            before = state.count(item)
            pos = _observed_pos(state)
            receipt = ex.drop(item, count)
            # A confirmed action can outlive this generator if Safety aborts at the yield.
            if (pos is not None and not receipt.get("interrupted_by")
                    and state.world_scope() == scope and ex._preempt_epoch == epoch):
                _remember_drop(state, scope, pos, item)
            yield rec("drop", receipt, item=item, count=count)
            if receipt.get("interrupted_by") or state.world_scope() != scope or ex._preempt_epoch != epoch:
                raise Replan("就地清包被安全状态或世界变更中断")
            state.refresh_inventory(ex.client)
            if before - state.count(item) < count:
                raise Replan(f"丢弃 {item} 后背包未确认减少 {count} 个")
            slots = empty_slot_count(state)
