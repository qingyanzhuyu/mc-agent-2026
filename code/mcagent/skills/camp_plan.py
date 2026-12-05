"""营地三区仓库配额、存/取计划、预留与存仓熔断状态（无世界 I/O）。"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Optional
from weakref import WeakKeyDictionary, WeakSet

from ..cardhit import card_hit
from ..runtime import Replan
from .items import AXE_ORDER, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, bare, best_pickaxe
from .pick_budget import PRE_MINE_LOG_EQUIV, iron_pick_reserve, pre_mine_wood_equivalent
from .recipes import RECIPES, _ingredient_items
from .sightline import Cell, STATION_EYE_REACH, block_cell, point3
from .world_memo import ALL_LOG_BLOCKS, memo_for

if TYPE_CHECKING:
    from ..loop.reserve import ReservationBook
    from ..runtime import State
    from .camp_access import ChestGeometry


def _reserved_item_counts(state: "State", reservations: Optional["ReservationBook"]) -> Mapping[str, int]:
    from ..loop.reserve import reserved_item_counts
    return reserved_item_counts(state, reservations)


def _goal_deposit_hold(state: "State", item: str, carried: int) -> int:
    from ..loop.reserve import goal_deposit_hold
    return goal_deposit_hold(state, item, carried)


INTERACT_EYE_REACH: float = STATION_EYE_REACH
CAMP_CHEST_ACCESS = "camp_chest_access"
_DEPOSIT_FAILURE_LIMIT = 2


@dataclass(slots=True)
class _DepositFailure:
    count: int
    geometry: ChestGeometry | None
    check_after: float = 0.0


_DEPOSIT_FAILURES: WeakKeyDictionary[State, tuple[tuple[str, int, int], dict[Cell, _DepositFailure]]] = WeakKeyDictionary()


def _deposit_failures(state: State) -> dict[Cell, _DepositFailure] | None:
    entry = _DEPOSIT_FAILURES.get(state)
    return entry[1] if entry is not None and entry[0] == state.world_scope() else None


def deposit_chest_fused(state: State, cell: Cell) -> bool:
    records = _deposit_failures(state)
    return records is not None and cell in records and records[cell].count >= _DEPOSIT_FAILURE_LIMIT


def fused_deposit_chests(state: State):
    if records := _deposit_failures(state):
        yield from ((cell, row) for cell, row in records.items() if row.count >= _DEPOSIT_FAILURE_LIMIT)


def clear_deposit_failure(state: State, cell: Cell) -> None:
    if (records := _deposit_failures(state)) is not None:
        records.pop(cell, None)


def record_deposit_failure(state: State, cell: Cell, geometry: ChestGeometry | None) -> None:
    records = _deposit_failures(state)
    if records is None:
        records = {}
        _DEPOSIT_FAILURES[state] = state.world_scope(), records
    prev = records.get(cell)
    if prev is None or (geometry is not None and prev.geometry is not None and geometry != prev.geometry):
        records[cell] = _DepositFailure(1, geometry)
    else:
        prev.count += 1
        if geometry is not None:
            prev.geometry = geometry


def observe_fused_deposit_geometry(state: State, cell: Cell, geometry: ChestGeometry) -> None:
    if (records := _deposit_failures(state)) is None or (row := records.get(cell)) is None:
        return
    if row.geometry is not None and geometry != row.geometry and geometry.openable:
        clear_deposit_failure(state, cell)
    else:
        # Unknown geometry is not evidence of replacement; a broken box must be restored first.
        row.geometry = geometry


SWORD_ORDER = ("netherite_sword", "diamond_sword", "iron_sword", "copper_sword", "stone_sword", "golden_sword", "wooden_sword")
STONE_OR_BETTER_SWORDS = frozenset({"stone_sword", "copper_sword", "iron_sword", "diamond_sword", "netherite_sword"})
ARMOR_SLOTS = ("helmet", "chestplate", "leggings", "boots")
ARMOR_EQUIP_SLOT: dict[str, str] = {"helmet": "head", "chestplate": "torso", "leggings": "legs", "boots": "feet"}
ARMOR_BY_SLOT: dict[str, tuple[str, ...]] = {
    "helmet": ("netherite_helmet", "diamond_helmet", "iron_helmet", "turtle_helmet", "copper_helmet", "chainmail_helmet", "golden_helmet", "leather_helmet"),
    **{s: tuple(f"{t}_{s}" for t in ("netherite", "diamond", "iron", "copper", "chainmail", "golden", "leather")) for s in ARMOR_SLOTS[1:]},
}
COOKED_FOOD_ORDER = ("golden_carrot", "cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_salmon", "cooked_chicken", "cooked_cod", "cooked_rabbit", "baked_potato", "bread")
EDIBLE_FOODS = frozenset(COOKED_FOOD_ORDER) | frozenset({
    "apple", "carrot", "melon_slice", "sweet_berries", "glow_berries", "pumpkin_pie", "cookie",
    "golden_apple", "enchanted_golden_apple", "beetroot", "beetroot_soup", "mushroom_stew",
    "rabbit_stew", "honey_bottle", "dried_kelp",
})
PLANK_ITEMS = tuple(item for item in RECIPES if item.endswith("_planks"))
HIGH_VALUE_ITEMS = frozenset({
    "diamond", "obsidian", "iron_ingot", "raw_iron", "gold_ingot", "raw_gold", "shield",
    "blaze_rod", "ender_pearl", "ender_eye", "totem_of_undying", "wither_skeleton_skull",
    "ancient_debris", "netherite_scrap", "netherite_ingot", "netherite_upgrade_smithing_template",
    "emerald", "lapis_lazuli", "redstone", "crying_obsidian", "enchanted_book", "nether_star",
})
VAULT_ITEMS = HIGH_VALUE_ITEMS - {"shield"}
GEAR_SUFFIX = ("_pickaxe", "_sword", "_helmet", "_chestplate", "_leggings", "_boots")
BULK_QUOTAS: tuple[tuple[str, int], ...] = (
    ("cobblestone", 64), ("cobbled_deepslate", 64), ("dirt", 32), ("gravel", 16), ("sand", 16),
    ("coal", 8), ("charcoal", 8), ("torch", 16), ("string", 8), ("bone", 8), ("leather", 8),
)
VAULT_QUOTAS: tuple[tuple[str, int], ...] = (
    ("iron_ingot", 4), ("diamond", 0), ("obsidian", 0), ("raw_iron", 6), ("gold_ingot", 0),
    ("blaze_rod", 0), ("ender_pearl", 2), ("totem_of_undying", 1), ("wither_skeleton_skull", 0),
    ("ancient_debris", 0), ("netherite_scrap", 0), ("netherite_ingot", 0),
    ("netherite_upgrade_smithing_template", 0), ("lapis_lazuli", 0), ("redstone", 0), ("emerald", 0),
)
_PLAIN_STACK_FIELDS = frozenset({"name", "count", "slot"})
_WORKING_PICKS = ("copper_pickaxe", "stone_pickaxe")
_DIAMOND_PICKS = frozenset(("diamond_pickaxe", "netherite_pickaxe"))
_IRON_GRADE_PICKS = _DIAMOND_PICKS | {"iron_pickaxe"}
_SHINY_GEAR_CONFIRMED: WeakSet[State] = WeakSet()


def observe_camp_advancements(state: State, completed: Collection[str]) -> None:
    # Sync server evidence instead of treating loss of the armor on death as lost advancement.
    if "minecraft:story/shiny_gear" in completed:
        _SHINY_GEAR_CONFIRMED.add(state)
    else:
        _SHINY_GEAR_CONFIRMED.discard(state)


def _diamond_carry_target(state: State) -> int:
    pick = best_pickaxe(state)
    if pick not in _IRON_GRADE_PICKS:
        return 0
    if pick == "iron_pickaxe":  # Still needs the diamond pick, even if shiny_gear is done.
        return 4
    if state not in _SHINY_GEAR_CONFIRMED:
        from .diamond import DIAMOND_ARMOR_ORDER, _already_has_gear

        if not any(_already_has_gear(item, state) for item in DIAMOND_ARMOR_ORDER):
            return 4
    return 0


def _diamond_deposit_hold(state: State, carried: int) -> int:
    return min(carried, _diamond_carry_target(state)) if carried else 0


def deposit_material_plan(state: State) -> tuple[tuple[str, int, str], ...]:
    # Borrow only while the deposit is selected. A permanent hold would block the craft it feeds.
    hold = _diamond_deposit_hold(state, state.count("diamond"))
    if hold and (qty := hold - _reserved_item_counts(state, None).get("diamond", 0)) > 0:
        return (("diamond", qty, "borrow"),)
    return ()


def _diamond_withdraw_count(state: State, stored: int) -> int:
    return max(0, min(stored, _diamond_carry_target(state) - state.count("diamond"))) if stored else 0


def needs_camp_diamonds(state: State) -> bool:
    camp = memo_for(state).get_camp(dimension=state_dim(state)) or {}
    return bool(_diamond_withdraw_count(state, (camp.get("stored_items") or {}).get("diamond", 0)))


def state_snap(state: Any) -> Mapping[str, Any]:
    snap = state.snapshot() if hasattr(state, "snapshot") else getattr(state, "st", None)
    return snap if isinstance(snap, Mapping) else {}


def state_dim(state: Any) -> str:
    return bare(state_snap(state).get("dimension") or "overworld").strip() or "overworld"


def deposit_limits(inventory: Mapping[str, Any], view: dict, item: str, slots: int) -> tuple[int, int]:
    """Return (bag quantity, room) for a vanilla item from the camp deposit plan."""
    bag_count, plain = 0, True
    for stack in inventory.get("items") or ():
        if isinstance(stack, Mapping) and bare(stack.get("name")) == item:
            bag_count += int(stack["count"])
            plain = plain and stack.keys() <= _PLAIN_STACK_FIELDS
    stacks = view["sections"]["container"]  # §4.9: one row per occupied slot.
    empty = max(0, slots - len(stacks))
    if not plain:
        # Different item components may prevent stacks from merging, even into one new slot.
        return bag_count, empty
    if item in ("shield", "totem_of_undying") or item.endswith(GEAR_SUFFIX):
        return bag_count, empty
    size = 16 if item == "ender_pearl" else 64
    room = empty * size + sum(
        max(0, size - int(stack["count"])) for stack in stacks
        if bare(stack.get("name")) == item and stack.keys() <= _PLAIN_STACK_FIELDS
    )
    return bag_count, room

def empty_slot_count(state: "State") -> Optional[int]:
    inv = getattr(state, "inventory", None)
    if not isinstance(inv, Mapping):
        return None
    val = inv.get("empty_slots")
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def full_without_pickup_stack(state: "State", items: Collection[str]) -> bool:
    """Whether a confirmed full bag has no plain, partially filled 64-stack for these drops."""
    return empty_slot_count(state) == 0 and not any(
        isinstance(stack, Mapping) and bare(stack.get("name")) in items
        and stack.keys() <= _PLAIN_STACK_FIELDS
        and type(stack.get("count")) is int and 0 < stack["count"] < 64
        for stack in state.inventory.get("items") or ()
    )


def classify_chest_role(item: str) -> str:
    """按 docs/15 §四 将物品归入 `kit`（应急热备）/ `vault`（战略金库）/ `bulk`（建材杂物）。"""
    name = bare(item).strip().lower()
    if not name:
        return "bulk"
    if name in VAULT_ITEMS:
        return "vault"
    if name == "shield" or name == "turtle_helmet" or name in COOKED_FOOD_ORDER or name in ("water_bucket", "torch") or name.endswith(GEAR_SUFFIX):
        return "kit"
    return "bulk"


def armor_equip_slot_for(item: str) -> Optional[str]:
    """返回护甲/盾牌对应的 `ex.equip` 槽位名（`head`/`torso`/`legs`/`feet`/`off-hand`）。"""
    name = bare(item).strip().lower()
    if name == "shield":
        return "off-hand"
    for suffix, slot in ARMOR_EQUIP_SLOT.items():
        if name.endswith(f"_{suffix}"):
            return slot
    return None


def _excess_best_one(
    state: "State", order: Sequence[str], eligible: Optional[Collection[str]] = None, *, reserved: Mapping[str, int] = (),
) -> list[tuple[str, int]]:
    best = next((it for it in order if state.count(it) >= 1), None)
    out: list[tuple[str, int]] = []
    for it in order:
        if eligible is not None and it not in eligible:
            continue
        keep = (1 if it == best else 0) + int(reserved.get(it, 0))
        if (ex_qty := state.count(it) - keep) > 0:
            out.append((it, ex_qty))
    return out


_RESTART_PICKS = ("stone_pickaxe", "wooden_pickaxe")
_RESTART_MATERIALS = (("stick", 2), ("cobblestone", 3))
_STONE_INPUTS = _ingredient_items("#stone_crafting_materials")
_TABLE_WOOD = {p: _ingredient_items(RECIPES[p].ingredients[0][0]) for p in PLANK_ITEMS}


def restart_chest(camp: Mapping) -> Cell | None:
    primary = (camp.get("chests") or {}).get("kit") or camp.get("chest")
    return block_cell(primary) if primary is not None else None


def restart_kit_for(camp: Mapping, cell: Cell | None = None) -> Mapping | None:
    kit = camp.get("restart_kit")
    if kit and (tagged := block_cell(kit["cell"])) == restart_chest(camp) and (cell is None or tagged == cell):
        return kit
    return None


def _restart_recipe(plank: str | None) -> tuple[tuple[str, int], ...]:
    # Put the table materials first. A partial write cannot then look like a finished table-less kit.
    return ((plank, 4), *_RESTART_MATERIALS) if plank else _RESTART_MATERIALS


def _restart_contents(stored: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    if pick := next((p for p in _RESTART_PICKS if stored.get(p, 0) >= 1), None):
        return ((pick, 1),)
    recipe = _restart_recipe(next((p for p in PLANK_ITEMS if stored.get(p, 0)), None))
    return recipe if all(stored.get(item, 0) >= qty for item, qty in recipe) else ()


def _usable_bag_picks(state: State, item: str, min_uses: int) -> int:
    total = 0
    for stack in state.inventory.get("items") or ():
        if not isinstance(stack, Mapping) or bare(stack.get("name")) != item:
            continue
        wear = stack.get("durability")
        if wear is None or (isinstance(wear, (tuple, list)) and wear and type(wear[0]) is int and wear[0] >= min_uses):
            total += int(stack["count"])
    return total


def _restart_deposit(state: State, reserved: Mapping[str, int], stored: Mapping[str, int], table_ready: bool):
    if (state_dim(state) != "overworld" or state.inventory_dirty
            or best_pickaxe(state) != "stone_pickaxe" or _restart_contents(stored)):
        return []
    stone = _usable_bag_picks(state, "stone_pickaxe", 32) - reserved.get("stone_pickaxe", 0)
    if stone < 1:
        return []
    stick_hold = max(reserved.get("stick", 0), iron_pick_reserve(state, "stick"))

    def avail(item):
        return max(0, state.count(item) - (stick_hold if item == "stick" else reserved.get(item, 0)))

    def keeps_spare(plan, picks):
        if picks >= 2:
            return True

        def left(item):
            return avail(item) - plan.get(item, 0)

        return (picks >= 1 and sum(left(p) for p in _STONE_INPUTS) >= 3 and left("stick") >= 2
                and (left("crafting_table") >= 1 or any(
                    left(p) + 4 * sum(map(left, logs)) >= 4 for p, logs in _TABLE_WOOD.items()
                )))

    if not stored:
        if keeps_spare({}, stone - 1):
            return [("stone_pickaxe", 1)]
        if _usable_bag_picks(state, "wooden_pickaxe", 8) > reserved.get("wooden_pickaxe", 0) and keeps_spare({}, stone):
            return [("wooden_pickaxe", 1)]
    tagged_wood = next((p for p in PLANK_ITEMS if stored.get(p, 0)), None)
    choices = (tagged_wood,) if tagged_wood else ((None,) if table_ready else PLANK_ITEMS)
    wood_floor = min(PRE_MINE_LOG_EQUIV, pre_mine_wood_equivalent(avail))
    for plank in choices:
        plan = {p: short for p, n in _restart_recipe(plank) if (short := n - stored.get(p, 0)) > 0}
        if (all(avail(p) >= n for p, n in plan.items()) and keeps_spare(plan, stone)
                and pre_mine_wood_equivalent(lambda p: avail(p) - plan.get(p, 0)) >= wood_floor):
            return list(plan.items())
    return []


def restart_withdraw_plan(state: State, stored: Mapping[str, int], kit: Mapping | None) -> tuple[tuple[str, int], ...]:
    if (not kit or not state.death_epoch or state_dim(state) != "overworld"
            or state.inventory_dirty or best_pickaxe(state)):
        return ()
    death = memo_for(state).get_last_death(dimension="overworld")
    if (not death or death["recorded_at"] <= kit["stocked_at"]
            or not death["lost_pickaxe"]):
        return ()
    package = _restart_contents(kit["items"])
    return package if all(stored.get(p, 0) >= n for p, n in package) else ()


def _pick_deposit_plan(state: State, reserved: Mapping[str, int]) -> list[tuple[str, int]]:
    if best_pickaxe(state) in _IRON_GRADE_PICKS:
        for pick in _WORKING_PICKS:
            if not (usable := _usable_bag_picks(state, pick, 1)):
                continue
            # Window put selects by name, prioritizing the best plain tool (§4.9).
            # Limit what can leave so even the worst selection cannot remove every usable copy.
            keep = state.count(pick) - usable + 1
            if keep > reserved.get(pick, 0):
                reserved = {**reserved, pick: keep}
                card_hit("C-578", f"存仓清单保留掘道备镐 {pick}")
            break
    return _excess_best_one(state, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, reserved=reserved)


def compute_deposit_plan(
    state: State, *, reservations: ReservationBook | None = None, include_bulk: bool | None = None,
    restart_stock: Mapping[str, int] | None = None, restart_table: bool = False,
) -> list[tuple[str, int]]:
    """按随身配额计算应存入营地箱的富余物资清单 `[(item, qty), ...]`，严格尊重 `ReservationBook` 预留。"""
    reserved = _reserved_item_counts(state, reservations)
    if restart_stock is not None:
        return _restart_deposit(state, reserved, restart_stock, restart_table)
    plan = _pick_deposit_plan(state, reserved)
    plan.extend(_excess_best_one(state, SWORD_ORDER, STONE_OR_BETTER_SWORDS, reserved=reserved))
    if (shields := state.count("shield") - (1 + reserved.get("shield", 0))) > 0:
        plan.append(("shield", shields))
    for slot in ARMOR_SLOTS:
        plan.extend(_excess_best_one(state, ARMOR_BY_SLOT[slot], reserved=reserved))
    keep_food = 12
    for food in COOKED_FOOD_ORDER:
        if (cnt := state.count(food)) > 0:
            kept = min(cnt, keep_food)
            keep_food -= kept
            avail = cnt - kept - reserved.get(food, 0)
            if avail > 0:
                plan.append((food, avail))
    for item, quota in VAULT_QUOTAS:
        carried = state.count(item)
        keep = reserved.get(item, 0)
        if item == "diamond" and (hold := _diamond_deposit_hold(state, carried)):
            keep = max(keep, hold)
            card_hit("C-578", f"存仓清单保留 {hold} 颗钻石供钻石护体或钻石镐")
        if item == "obsidian" and (hold := _goal_deposit_hold(state, item, carried)):
            keep = max(keep, hold)
            card_hit("C-1526", f"存仓清单保留 {hold} 块黑曜石给下界门或附魔台")
        avail = carried - quota - keep
        if avail > 0:
            plan.append((item, avail))
    es = empty_slot_count(state)
    want_bulk = (es is not None and es <= 4) if include_bulk is None else bool(include_bulk)
    if want_bulk:
        for item, quota in BULK_QUOTAS:
            avail = state.count(item) - quota - reserved.get(item, 0)
            if avail > 0:
                plan.append((item, avail))
        logs_keep = 8
        for log in ALL_LOG_BLOCKS:
            if (cnt := state.count(log)) > 0:
                kept = min(cnt, logs_keep)
                logs_keep -= kept
                avail = cnt - kept - reserved.get(log, 0)
                if avail > 0:
                    plan.append((log, avail))
    return plan


_FIELD_MISC = frozenset({
    "andesite", "diorite", "granite", "tuff", "calcite", "dripstone_block",
    "basalt", "smooth_basalt", "polished_basalt", "blackstone", "gravel",
    "stone_bricks", "mossy_stone_bricks", "cracked_stone_bricks", "chiseled_stone_bricks",
    "deepslate_bricks", "deepslate_tiles", "mossy_cobblestone",
    "dirt", "coarse_dirt", "sand", "red_sand", "flint", "bone",
})


def compute_field_deposit_plan(state: State) -> list[tuple[str, int]]:
    """Only replaceable/surplus stock; the main camp's banking quotas do not apply."""
    reserved = _reserved_item_counts(state, None)
    contents: dict[str, int] = {}
    protected = set()
    for stack in state.inventory.get("items") or ():
        item = bare(stack.get("name"))
        contents[item] = contents.get(item, 0) + int(stack.get("count", 0))
        if stack.keys() - (_PLAIN_STACK_FIELDS | {"durability", "durability_used", "max_durability"}):
            protected.add(item)  # Name-addressed put must not select a custom or enchanted copy.
    plan = []

    def store(item: str, keep: int = 0) -> None:
        qty = contents.get(item, 0) - max(keep, reserved.get(item, 0))
        if qty > 0 and item not in protected:
            plan.append((item, qty))

    pick_keep = contents.get("stone_pickaxe", 0) - _usable_bag_picks(state, "stone_pickaxe", 1) + 1
    if best_pickaxe(state) in STONE_OR_BETTER_PICKS:
        store("wooden_pickaxe")
        store("golden_pickaxe")
        store("stone_pickaxe", pick_keep)
    for order in (SWORD_ORDER, AXE_ORDER):
        best = next((i for i, item in enumerate(order) if contents.get(item) and item not in protected), len(order))
        for item in order[max(best + 1, 3):]:
            store(item)
    for item in ("lapis_lazuli", "redstone"):
        store(item, 64)
    for item in ("raw_gold", "raw_copper"):
        if not reserved.get(item):
            store(item)
    # A bread batch is a food reserve even before it has been scheduled.
    store("wheat", 3 if sum(state.count(item) for item in EDIBLE_FOODS) < 6 else 0)
    for item in contents:
        if item in _FIELD_MISC or item.endswith(("_stairs", "_slab")):
            store(item)
    for items in (("cobblestone", "cobbled_deepslate"), (*ALL_LOG_BLOCKS, *PLANK_ITEMS)):
        remaining = 64
        for item in items:
            keep = min(remaining, contents.get(item, 0))
            remaining -= keep
            store(item, keep)
    # Entire names clear slots; partial 64-stack surpluses go after them.
    plan.sort(key=lambda row: row[1] != contents[row[0]])
    return plan


def has_surplus_for_deposit(state: "State", *, reservations: Optional["ReservationBook"] = None) -> bool:
    """判断当前是否携带足够触发营地存箱的未预留高价值/满包/富余物资。"""
    reserved = _reserved_item_counts(state, reservations)
    def unres(item):
        carried = state.count(item)
        keep = reserved.get(item, 0)
        if item == "diamond":
            keep = max(keep, _diamond_deposit_hold(state, carried))
        if item == "obsidian":
            keep = max(keep, _goal_deposit_hold(state, item, carried))
        return max(0, carried - keep)
    if (
        unres("iron_ingot") >= 8
        or unres("raw_iron") >= 12
        or unres("diamond") >= 2
        or unres("obsidian") >= 4
        or unres("blaze_rod") >= 2
        or unres("ender_pearl") >= 4
        or unres("totem_of_undying") >= 2
    ):
        return True
    es = empty_slot_count(state)
    plan = compute_deposit_plan(state, reservations=reservations)
    if es is not None and es <= 4 and bool(plan):
        return True
    return sum(q for _, q in plan) >= 4 and any(bare(i) in HIGH_VALUE_ITEMS or bare(i).endswith(GEAR_SUFFIX) for i, _ in plan)


def _take_if_missing(state: "State", stored: Mapping[str, int], order: Sequence[str], owned: Optional[Collection[str]] = None) -> Optional[str]:
    if any(state.count(x) >= 1 for x in (owned or order)):
        return None
    pick = next((x for x in order if (owned is None or x in owned) and stored.get(x, 0) >= 1), None)
    if pick is not None or owned is None or any(state.count(x) >= 1 for x in order):
        return pick
    return next((x for x in order if stored.get(x, 0) >= 1), None)


def compute_withdraw_plan(
    state: State, stored_items: Mapping[str, int], *, restart_kit: Mapping | None = None, allow_restart: bool = True,
) -> list[tuple[str, int]]:
    """根据身上缺口与箱内已知存货计算应取出的补给清单（成品优先，缺成品时取基础料室内快造）。"""
    stored: dict[str, int] = {}
    for raw_k, raw_v in (stored_items or {}).items():
        if (name := bare(raw_k)) and isinstance(raw_v, int) and not isinstance(raw_v, bool) and raw_v > 0:
            stored[name] = stored.get(name, 0) + raw_v
    if restart_kit:
        if allow_restart and (restart := restart_withdraw_plan(state, stored, restart_kit)):
            return list(restart)
        for item, qty in restart_kit["items"].items():
            stored[item] = max(0, stored.get(item, 0) - qty)
    slots = ((PICKAXE_ORDER, STONE_OR_BETTER_PICKS), (SWORD_ORDER, None), (("shield",), None), *((ARMOR_BY_SLOT[s], None) for s in ARMOR_SLOTS))
    plan = [(item, 1) for order, owned in slots if (item := _take_if_missing(state, stored, order, owned))]
    if sum(state.count(f) for f in EDIBLE_FOODS) < 6:
        need = max(0, 8 - sum(state.count(f) for f in COOKED_FOOD_ORDER))
        for food in COOKED_FOOD_ORDER:
            if need <= 0:
                break
            if (avail := stored.get(food, 0)) > 0:
                take = min(avail, need)
                plan.append((food, take))
                need -= take

    planned_names = {it for it, _ in plan}
    has_pick = any(state.count(p) >= 1 or p in planned_names for p in STONE_OR_BETTER_PICKS)
    has_sword = any(state.count(s) >= 1 or s in planned_names for s in SWORD_ORDER)
    has_armor = any(state.count(a) >= 1 or a in planned_names for s in ARMOR_SLOTS for a in ARMOR_BY_SLOT[s])
    if not (has_pick and has_sword and has_armor):
        if (need_iron := max(0, 6 - state.count("iron_ingot"))) > 0 and stored.get("iron_ingot", 0) > 0:
            plan.append(("iron_ingot", min(need_iron, stored["iron_ingot"])))
        elif (need_raw := max(0, 6 - state.count("iron_ingot") - state.count("raw_iron"))) > 0 and stored.get("raw_iron", 0) > 0:
            plan.append(("raw_iron", min(need_raw, stored["raw_iron"])))
        if (not has_pick or not has_sword) and (need_cob := max(0, 12 - state.count("cobblestone"))) > 0 and stored.get("cobblestone", 0) > 0:
            plan.append(("cobblestone", min(need_cob, stored["cobblestone"])))
        cur_planks = sum(state.count(p) for p in PLANK_ITEMS)
        if (need_planks := max(0, 8 - cur_planks)) > 0:
            for pitem in PLANK_ITEMS:
                if need_planks <= 0:
                    break
                if (avail := stored.get(pitem, 0)) > 0:
                    take = min(avail, need_planks)
                    plan.append((pitem, take))
                    need_planks -= take
        if (need_coal := max(0, 4 - state.count("coal") - state.count("charcoal"))) > 0 and stored.get("coal", 0) > 0:
            plan.append(("coal", min(need_coal, stored["coal"])))
    if take := _diamond_withdraw_count(state, stored.get("diamond", 0)):
        plan.append(("diamond", take))
        card_hit("C-578", f"取箱清单补回 {take} 颗钻石，随身最多四颗")
    return plan


def needs_camp_withdraw(state: "State") -> bool:
    """检查当前维度营地箱记录的存货是否能补齐角色当前装备/食物/基础料缺口。"""
    camp = memo_for(state).get_camp(dimension=state_dim(state))
    has_any_chest = isinstance(camp, Mapping) and (bool(camp.get("chest")) or bool(camp.get("chests")))
    stored = camp.get("stored_items") if has_any_chest else None
    return bool(stored and compute_withdraw_plan(state, stored, restart_kit=restart_kit_for(camp)))


def is_near_camp(state: "State", max_dist: float = 48.0) -> bool:
    """判断角色当前是否位于本维度营地 `max_dist` 格欧氏距离内。"""
    camp = memo_for(state).get_camp(dimension=state_dim(state))
    target = camp.get("pos") or camp.get("chest") if isinstance(camp, Mapping) else None
    raw_pos = state_snap(state).get("pos")
    if target is None or raw_pos is None:
        return False
    try:
        return math.dist(point3(raw_pos, label="当前坐标"), point3(target, label="营地坐标")) <= max_dist
    except Replan:
        return False


def has_chest_or_materials(state: "State") -> bool:
    return state.count("chest") >= 1 or sum(state.count(p) for p in PLANK_ITEMS) + sum(state.count(l) for l in ALL_LOG_BLOCKS) * 4 >= 8


def is_protected_cell(pos: Sequence[int]) -> bool:
    try:
        from ..loop.starter_skills import _is_protected
        return bool(_is_protected(pos, radius=6.0))
    except Exception:
        return False


def record_protected_cell(pos: Sequence[int], memo: Any, dim: str) -> None:
    try:
        from ..loop.starter_skills import _mark_protected
        _mark_protected(pos)
    except Exception:
        pass
    try:
        memo.mark_protected(pos, dimension=dim)
    except Exception:
        pass


def adjacent_to_any_chest(cand: tuple[int, int, int], existing: Sequence[tuple[int, int, int]]) -> bool:
    cx, cy, cz = cand
    return any(ey == cy and abs(ex - cx) + abs(ez - cz) <= 1 for ex, ey, ez in existing)


def aggregate_container(view: Mapping[str, Any]) -> dict[str, int]:
    from .windows import window_section
    counts: dict[str, int] = {}
    for entry in window_section(dict(view), "container"):
        if isinstance(entry, Mapping) and (name := bare(entry.get("name"))) and (qty := int(entry.get("count", 0) or 0)) > 0:
            counts[name] = counts.get(name, 0) + qty
    return counts


def sync_camp_memo(
    memo: Any, dim: str, chest_cell: Cell, *, role: str, shelter_tier: Optional[int] = None,
) -> None:
    camp = memo.get_camp(dimension=dim)
    camp_pos = list(camp["pos"]) if isinstance(camp, Mapping) and camp.get("pos") else list(chest_cell)
    stations = {k: list(min(near, key=lambda c: math.dist(chest_cell, c)))
                for k in ("bed", "furnace", "crafting_table")
                if (near := [c for c in memo.stations(k, dimension=dim) if math.dist(chest_cell, c) <= 16.0])}
    memo.set_camp(camp_pos, dimension=dim, chest=list(chest_cell), chest_role=role, shelter_tier=shelter_tier, **stations)
