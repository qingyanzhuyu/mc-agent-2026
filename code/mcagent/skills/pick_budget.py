"""Stock and wear policy for picks capable of harvesting diamonds."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .items import bare

if TYPE_CHECKING:
    from ..runtime import State


IRON_PICK_INGOTS = 3
IRON_PICK_STICKS = 2
_IRON_PICK_TIER = frozenset({"iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"})


def _pick_stock(state: State) -> tuple[int, int | None]:
    """§3.2: durability[0] is remaining durability; held mirrors a hotbar slot."""
    inv = state.inventory or {}
    offhand = inv.get("offhand") or {}
    offhand_slot = offhand.get("slot")
    count, remaining = 0, None
    for row in inv.get("items") or ():
        if not isinstance(row, dict):
            continue
        if offhand_slot is not None and row.get("slot") == offhand_slot:
            offhand = {}
        if bare(row.get("name")) in _IRON_PICK_TIER:
            durability = row.get("durability")
            left = durability[0] if durability else None
            if left != 0 and (qty := row.get("count", 0)) > 0:
                count += qty
                remaining = left
    if bare(offhand.get("name")) in _IRON_PICK_TIER:
        durability = offhand.get("durability")
        left = durability[0] if durability else None
        if left != 0 and (qty := offhand.get("count", 0)) > 0:
            count += qty
            remaining = left
    return count, remaining


def iron_pick_count(state: State) -> int:
    return _pick_stock(state)[0]


def iron_pick_status(state: State) -> Literal["ok", "low", "none"]:
    count, remaining = _pick_stock(state)
    if count == 0:
        return "none"
    if count == 1 and remaining is not None and remaining < 100:
        return "low"
    return "ok"


def iron_pick_reserve(state: State, item: str) -> int:
    if item not in ("iron_ingot", "stick"):
        return 0
    count = iron_pick_count(state)
    if count >= 2:
        return 0
    if item == "iron_ingot":
        return IRON_PICK_INGOTS
    # Cold start: leave sticks usable for the wooden/stone tools that acquire iron.
    return IRON_PICK_STICKS if count or state.count("iron_ingot") >= IRON_PICK_INGOTS else 0


def iron_pick_restock(state: State, completed_advancements) -> bool:
    if state.count("iron_ingot") < IRON_PICK_INGOTS:
        return False
    count = iron_pick_count(state)
    return count == 1 or (count == 0 and "minecraft:story/iron_tools" in completed_advancements)


def stone_budget_limited(state: State, cobble: int) -> bool:
    return cobble >= 32 and iron_pick_status(state) != "ok"
