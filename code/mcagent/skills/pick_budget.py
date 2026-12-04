"""Portable wood and pickaxe budgets for mining."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Literal

from ..cardhit import card_hit
from .items import PICKAXE_ORDER, bare, stack_remaining_durability
from .world_memo import ALL_LOG_BLOCKS

if TYPE_CHECKING:
    from ..runtime import State


IRON_PICK_INGOTS = 3
IRON_PICK_STICKS = 2
IRON_ARMOR_ORDER = ("iron_helmet", "iron_boots", "iron_chestplate", "iron_leggings")
_IRON_PICK_QUARTER_USES = 63  # Vanilla iron pick: 250 uses; 62 is below a quarter.
BUCKET_KIT_ITEMS = ("bucket", "water_bucket", "lava_bucket")
BUCKET_KIT_SIZE = 2
DEEP_DESCENT_TARGET_Y = -54
_IRON_PICK_TIER = frozenset({"iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"})
_BACKUP_PICKS = frozenset(PICKAXE_ORDER) - _IRON_PICK_TIER
_MIN_TOTAL_USES = 100
PRE_MINE_LOG_EQUIV = 10
_PRE_MINE_PLANKS = tuple(log.removesuffix("_log") + "_planks" for log in ALL_LOG_BLOCKS)


def pre_mine_wood_equivalent(count: Callable[[str], int]) -> int:
    return sum(map(count, ALL_LOG_BLOCKS)) + sum(map(count, _PRE_MINE_PLANKS)) // 4 + count("stick") // 8


def iron_pick_entries(state: State, *, include_offhand: bool = True) -> Iterator[tuple[str, int, int | None]]:
    """§3.2: durability[0] is remaining durability; held mirrors a hotbar slot."""
    inv = state.inventory or {}
    offhand = (inv.get("offhand") or {}) if include_offhand else {}
    offhand_slot = offhand.get("slot")

    def pick(row):
        if not isinstance(row, dict) or (name := bare(row.get("name"))) not in _IRON_PICK_TIER:
            return None
        qty = row.get("count", 0)
        if type(qty) is not int or qty <= 0:
            return None
        durability = row.get("durability")
        left = (durability[0] if isinstance(durability, (list, tuple)) and len(durability) == 2
                and type(durability[0]) is int else None)
        return (name, qty, left) if left is None or left > 0 else None

    for row in inv.get("items") or ():
        if isinstance(row, dict) and offhand_slot is not None and row.get("slot") == offhand_slot:
            offhand = {}
        if entry := pick(row):
            yield entry
    if entry := pick(offhand):
        yield entry


def _pick_stock(state: State) -> tuple[int, int | None]:
    count, total_remaining = 0, 0
    known = True
    for _, qty, left in iron_pick_entries(state):
        count += qty
        if left is None:
            known = False
        else:
            total_remaining += left * qty
    return count, total_remaining if known else None


def total_iron_pick_durability(state: State) -> int:
    return sum(qty * left for _, qty, left in iron_pick_entries(state) if left is not None)


def deep_descent_pick_deficit(state: State, current_y: float, target_y: int = DEEP_DESCENT_TARGET_Y) -> bool:
    """Allow at most two iron picks; count only confirmed wear toward the estimate."""
    need = max(180, max(0, int(current_y) - target_y) * 3 + 60)
    count = total = 0
    for name, qty, left in iron_pick_entries(state):
        count += qty
        if name != "iron_pickaxe" or count >= 2:
            return False
        total += qty * (left or 0)
    return total < need


def iron_pick_count(state: State) -> int:
    return _pick_stock(state)[0]


def bucket_kit_count(state: State) -> int:
    return sum(map(state.count, BUCKET_KIT_ITEMS))


def _worn_iron_picks(state: State) -> int | None:
    """None if at least one primary pick is still healthy."""
    worn = 0
    for name, qty, left in iron_pick_entries(state):
        if name != "iron_pickaxe" or left is None or left >= _IRON_PICK_QUARTER_USES:
            return None
        worn += qty
    return worn


def _has_backup_pick(state: State) -> bool:
    def usable(row):
        return (isinstance(row, dict) and row.get("count", 0) > 0 and bare(row.get("name")) in _BACKUP_PICKS
                and (stack_remaining_durability(row) or 0) > 0)

    inv = state.inventory
    return usable(inv.get("offhand")) or any(map(usable, inv.get("items") or ()))


def iron_pick_replacement_urgent(state: State) -> bool:
    worn = _worn_iron_picks(state)
    return worn == 0 or (worn == 1 and not _has_backup_pick(state))


def bucket_kit_priority(state: State) -> bool:
    return bucket_kit_count(state) < BUCKET_KIT_SIZE and not iron_pick_replacement_urgent(state)


def iron_pick_replacement_due(state: State) -> bool:
    worn = _worn_iron_picks(state)
    return worn is not None and (
        worn == 0 or (worn == 1 and not _has_backup_pick(state))
        or (bucket_kit_count(state) >= BUCKET_KIT_SIZE and bool(state.count("shield")))
    )


def permits_iron_pick_replacement(state: State) -> bool:
    if iron_pick_replacement_due(state):
        return True
    if state.count("iron_ingot") >= IRON_PICK_INGOTS and bucket_kit_priority(state):
        card_hit("C-1084", "留铁做桶跳过备用镐")
    return False


def iron_pick_status(state: State) -> Literal["ok", "low", "none"]:
    count, remaining = _pick_stock(state)
    if count == 0:
        return "none"
    if remaining is not None and remaining < _MIN_TOTAL_USES:
        if count > 1:
            card_hit("C-387", "多把铁级镐合计剩余耐久不足 100，进入补镐保护")
        return "low"
    return "ok"


def iron_pick_stock_covered(state: State) -> bool:
    return _stock_covered(*_pick_stock(state))


def _stock_covered(count: int, remaining: int | None) -> bool:
    return count >= 2 and (remaining is None or remaining >= _MIN_TOTAL_USES)


def iron_pick_reserve(state: State, item: str) -> int:
    if item not in ("iron_ingot", "stick"):
        return 0
    if not iron_pick_replacement_urgent(state):
        return 0
    if item == "iron_ingot":
        return IRON_PICK_INGOTS
    # Cold start: leave sticks usable for the wooden/stone tools that acquire iron.
    return IRON_PICK_STICKS if state.count("iron_ingot") >= IRON_PICK_INGOTS else 0


def iron_pick_restock(state: State, completed_advancements) -> bool:
    return (state.count("iron_ingot") >= IRON_PICK_INGOTS and permits_iron_pick_replacement(state)
            and (iron_pick_count(state) > 0 or "minecraft:story/iron_tools" in completed_advancements))


def stone_budget_limited(state: State, cobble: int) -> bool:
    return cobble >= 32 and iron_pick_status(state) != "ok"
