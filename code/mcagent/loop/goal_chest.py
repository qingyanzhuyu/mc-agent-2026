"""Treat verified camp-chest stock as a material source for the current goal chain.

C-1526: the vault ledger already knew the bot had banked obsidian / blaze rods / diamonds,
but goal planning only counted the bag.  A goal (or one of its prerequisites) that lacked an
item would therefore re-mine or re-cast it while the same item sat in a chest a few blocks
away.  This module answers one question without any world I/O:

    Does this goal chain need an item that a confirmed chest within 64 blocks already holds?

The caller turns the returned ``(item, target_bag_count, goal_id)`` into the ordinary
``manage_camp_chest`` withdraw dispatch, so access, window layout and ledger reconciliation
all stay in the existing skill instead of being duplicated here.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from ..cardhit import card_hit
from ..runtime import Replan, State
from ..skills.items import bare
from ..skills.world_memo import memo_for

GOAL_CHEST_RADIUS = 64.0

# Goal output materials whose need is not always spelled out in ``prereq_items``.
# Ordered alternatives keep the first concrete item the chest can actually supply.
_GOAL_CHEST_ITEMS: dict[str, tuple[str, ...]] = {
    "enter_the_nether": ("obsidian>=10", "flint|flint_and_steel|fire_charge>=1"),
    "form_obsidian": ("obsidian>=10",),
    "enchant_item": ("obsidian>=4", "diamond>=2", "book>=1", "lapis_lazuli>=1"),
    "obtain_blaze_rod": ("blaze_rod>=2",),
    "brew_potion": ("blaze_rod>=1",),
}
# Re-mining targets are already served by the vault diamond withdrawal; keep this module on
# non-diamond materials to avoid two planners racing for the same stock.
_SKIP_GOALS = frozenset({"mine_diamond"})


def _status(state: State) -> Mapping[str, Any]:
    snap = state.snapshot() if hasattr(state, "snapshot") else getattr(state, "st", None)
    return snap if isinstance(snap, Mapping) else {}


def _cell(value: Any) -> tuple[float, float, float] | None:
    try:
        x, y, z = value
        return float(x), float(y), float(z)
    except (TypeError, ValueError):
        return None


def chest_stock(
    state: State, *, dimension: Optional[str] = None, max_dist: float = GOAL_CHEST_RADIUS,
) -> dict[str, int]:
    """Aggregate confirmed chest contents reachable within ``max_dist`` eye blocks."""
    snap = _status(state)
    origin = _cell(snap.get("pos"))
    if origin is None:
        return {}  # Without a position this bot cannot prove the chest is nearby.
    dim = bare(dimension or snap.get("dimension") or "overworld") or "overworld"
    memo = memo_for(state)
    stock: dict[str, int] = {}
    for row in memo.chest_records(dimension=dim, origin=origin, max_dist=max_dist):
        if not row.get("valid") or not row.get("items_known", True):
            continue
        distance = row.get("distance")
        if distance is not None and distance > max_dist:
            continue
        for raw_name, raw_count in (row.get("items") or {}).items():
            name = bare(raw_name)
            try:
                count = int(raw_count)
            except (TypeError, ValueError):
                continue
            if name and count > 0:
                stock[name] = stock.get(name, 0) + count
    if stock:
        return stock
    # Older checkpoints carry only the camp aggregate. Use it while no per-chest row exists.
    camp = memo.get_camp(dimension=dim)
    if not isinstance(camp, Mapping) or not (camp.get("chest") or camp.get("chests")):
        return stock
    camp_pos = _cell(camp.get("pos") or camp.get("chest"))
    if camp_pos is None or math.dist(origin, camp_pos) > max_dist:
        return stock
    for raw_name, raw_count in (camp.get("stored_items") or {}).items():
        name = bare(raw_name)
        try:
            count = int(raw_count)
        except (TypeError, ValueError):
            continue
        if name and count > 0:
            stock[name] = stock.get(name, 0) + count
    return stock


def chest_has_item(state: State, item: str, count: int = 1) -> bool:
    name = bare(item)
    return bool(name) and chest_stock(state).get(name, 0) >= count


def _goal_expressions(goal: Any, state: State) -> tuple[str, ...]:
    if goal.id in _SKIP_GOALS:
        return ()
    snap = _status(state)
    dim = bare(snap.get("dimension") or "overworld") or "overworld"
    if goal.id in ("enter_the_nether", "form_obsidian") and dim != "overworld":
        return ()
    if goal.id == "enter_the_nether" and memo_for(state).has_active_portal(dimension="overworld"):
        return ()
    exprs = list(_GOAL_CHEST_ITEMS.get(goal.id, ()))
    exprs.extend(goal.prereq_items)
    exprs.extend(expr for expr, _, _ in goal.gather_fallbacks)
    return tuple(dict.fromkeys(exprs))


def goal_chest_fill(
    state: State, goal: Any, *, stock: Optional[Mapping[str, int]] = None,
) -> Optional[tuple[str, int, str]]:
    """Return ``(item, target_bag_count, goal_id)`` for one chest-served material, or None.

    ``target_bag_count`` is the "需随身持有的数量" argument of ``manage_camp_chest``.
    Only a bag shortage that a confirmed chest can cover is returned; unreachable chests are
    filtered later by ``withdraw_targets``.
    """
    if state.inventory_dirty:
        return None
    inventory = stock if stock is not None else chest_stock(state)
    if not inventory:
        return None
    from .chest_supply import material_requests

    for expr in _goal_expressions(goal, state):
        try:
            requests = material_requests(state, expr)
        except (Replan, KeyError, TypeError, ValueError):
            continue
        for raw_item, wanted in requests.items():
            name = bare(raw_item)
            if not name or not name.isidentifier() or name.startswith("@"):
                continue
            carried = state.count(name)
            if wanted <= carried or carried >= 64:
                continue
            available = inventory.get(name, 0)
            if available <= 0:
                continue
            take = min(available, wanted - carried, 64 - carried)
            if take <= 0:
                continue
            card_hit("C-1526", f"{goal.id} 缺 {name}，营地箱有 {available}，先取 {take} 再推进")
            return name, carried + take, goal.id
    return None


def chain_chest_fill(
    state: State, chain: Sequence[Any],
) -> Optional[tuple[str, int, str]]:
    """Check the whole unmet goal chain, deepest step first, sharing one ledger scan."""
    if state.inventory_dirty:
        return None
    stock = chest_stock(state)
    if not stock:
        return None
    for goal in chain:
        fill = goal_chest_fill(state, goal, stock=stock)
        if fill is not None:
            return fill
    return None
