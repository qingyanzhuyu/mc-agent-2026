"""T1 单配方原语。配方来自 Mojang Java 1.21.11 原版服务端 JAR。

发布页 https://www.minecraft.net/en-us/article/minecraft-java-edition-1-21-11
JAR SHA-1 64bb6d763bed0a9f1d632ec347938594144943ed。内嵌
`META-INF/versions/1.21.11/server-1.21.11.jar` 的 `data/minecraft/recipe`
与 `data/minecraft/tags/item` 分别固定产量、原料与可替换材料。
数据保留工作台直制配方，染色床和切石机走各自的专用路线。
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Generator, Sequence
from dataclasses import dataclass, field
import math
import time
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import CraftSlotUnavailable, failure, rec
from .items import bare, block_name
from .observations import refresh_inventory
from .pick_budget import BUCKET_KIT_SIZE, bucket_kit_count, iron_pick_replacement_urgent
from .sightline import Cell, TEMP_STATION_REACH, block_cell, can_reach_block, eye_to_block_dist
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for


@dataclass(frozen=True)
class Recipe:
    ingredients: tuple[tuple[str, int], ...]
    output: int = 1
    requires_table: bool = True


_LOG_WOODS = (
    "oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "pale_oak", "mangrove", "cherry",
)
_STEM_WOODS = ("crimson", "warped")
_WOODS = (*_LOG_WOODS, *_STEM_WOODS, "bamboo")
WOODEN_SLAB_PLANKS = {f"{wood}_slab": f"{wood}_planks" for wood in _WOODS}
SIGN_PLANKS = {f"{wood}_sign": f"{wood}_planks" for wood in _WOODS}
_BED_COLORS = (
    "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
    "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black",
)
_WOOD_INPUTS = {
    **{
        f"#{wood}_logs": (f"{wood}_log", f"{wood}_wood", f"stripped_{wood}_log", f"stripped_{wood}_wood")
        for wood in _LOG_WOODS
    },
    **{
        f"#{wood}_stems": (f"{wood}_stem", f"{wood}_hyphae", f"stripped_{wood}_stem", f"stripped_{wood}_hyphae")
        for wood in _STEM_WOODS
    },
}
_INGREDIENT_TAGS = {
    "#planks": tuple(f"{wood}_planks" for wood in _WOODS),
    "#wooden_slabs": tuple(WOODEN_SLAB_PLANKS),
    "#stone_crafting_materials": ("cobblestone", "blackstone", "cobbled_deepslate"),
    **_WOOD_INPUTS,
    "#logs": tuple(item for items in _WOOD_INPUTS.values() for item in items),
    "#coals": ("coal", "charcoal"),
    "#bamboo_blocks": ("bamboo_block", "stripped_bamboo_block"),
}
BOAT_PLANKS = {**{f"{wood}_boat": f"{wood}_planks" for wood in _LOG_WOODS},
               "bamboo_raft": "bamboo_planks"}
# 每个键对应同名原版 recipe JSON。单项标签 iron_tool_materials 和
# diamond_tool_materials 已展开，wooden_tool_materials 引用的标签为 planks。
RECIPES: dict[str, Recipe] = {
    "stick": Recipe((("#planks", 2),), output=4, requires_table=False),
    "torch": Recipe((("#coals", 1), ("stick", 1)), output=4, requires_table=False),
    **{f"{wood}_planks": Recipe(((f"#{wood}_logs", 1),), output=4, requires_table=False) for wood in _LOG_WOODS},
    **{f"{wood}_planks": Recipe(((f"#{wood}_stems", 1),), output=4, requires_table=False) for wood in _STEM_WOODS},
    "bamboo_planks": Recipe((("#bamboo_blocks", 1),), output=2, requires_table=False),
    **{slab: Recipe(((planks, 3),), output=6) for slab, planks in WOODEN_SLAB_PLANKS.items()},
    **{sign: Recipe(((planks, 6), ("stick", 1)), output=3) for sign, planks in SIGN_PLANKS.items()},
    "crafting_table": Recipe((("#planks", 4),), requires_table=False),
    **{boat: Recipe(((planks, 5),)) for boat, planks in BOAT_PLANKS.items()},
    "pumpkin_seeds": Recipe((("pumpkin", 1),), output=4, requires_table=False),
    "furnace": Recipe((("#stone_crafting_materials", 8),)),
    "smithing_table": Recipe((("iron_ingot", 2), ("#planks", 4))),
    "brewing_stand": Recipe((("blaze_rod", 1), ("#stone_crafting_materials", 3))),
    "blaze_powder": Recipe((("blaze_rod", 1),), output=2, requires_table=False),
    "ender_eye": Recipe((("blaze_powder", 1), ("ender_pearl", 1)), requires_table=False),
    "campfire": Recipe((("stick", 3), ("#logs", 3), ("#coals", 1))),
    "glass_bottle": Recipe((("glass", 3),), output=3),
    "sugar": Recipe((("sugar_cane", 1),), requires_table=False),
    "fermented_spider_eye": Recipe((("spider_eye", 1), ("brown_mushroom", 1), ("sugar", 1)), requires_table=False),
    "copper_block": Recipe((("copper_ingot", 9),)),
    "wooden_pickaxe": Recipe((("#planks", 3), ("stick", 2))),
    "stone_pickaxe": Recipe((("#stone_crafting_materials", 3), ("stick", 2))),
    "wooden_axe": Recipe((("#planks", 3), ("stick", 2))),
    "stone_axe": Recipe((("#stone_crafting_materials", 3), ("stick", 2))),
    "wooden_sword": Recipe((("#planks", 2), ("stick", 1))),
    "stone_sword": Recipe((("#stone_crafting_materials", 2), ("stick", 1))),
    # Java 1.21.11 copper equipment uses the 3×3 window.
    "copper_pickaxe": Recipe((("copper_ingot", 3), ("stick", 2))),
    "copper_axe": Recipe((("copper_ingot", 3), ("stick", 2))),
    "copper_helmet": Recipe((("copper_ingot", 5),)),
    "copper_chestplate": Recipe((("copper_ingot", 8),)),
    "copper_leggings": Recipe((("copper_ingot", 7),)),
    "copper_boots": Recipe((("copper_ingot", 4),)),
    "iron_pickaxe": Recipe((("iron_ingot", 3), ("stick", 2))),
    "iron_helmet": Recipe((("iron_ingot", 5),)),
    "iron_chestplate": Recipe((("iron_ingot", 8),)),
    "iron_leggings": Recipe((("iron_ingot", 7),)),
    "iron_boots": Recipe((("iron_ingot", 4),)),
    "bucket": Recipe((("iron_ingot", 3),)),
    "shield": Recipe((("#planks", 6), ("iron_ingot", 1))),
    "iron_sword": Recipe((("iron_ingot", 2), ("stick", 1))),
    "flint_and_steel": Recipe((("iron_ingot", 1), ("flint", 1)), requires_table=False),
    "shears": Recipe((("iron_ingot", 2),), requires_table=False),
    "gold_ingot": Recipe((("gold_nugget", 9),)),
    "golden_boots": Recipe((("gold_ingot", 4),)),
    "golden_helmet": Recipe((("gold_ingot", 5),)),
    "compass": Recipe((("iron_ingot", 4), ("redstone", 1))),
    "diamond_boots": Recipe((("diamond", 4),)),
    "diamond_chestplate": Recipe((("diamond", 8),)),
    "diamond_leggings": Recipe((("diamond", 7),)),
    "diamond_helmet": Recipe((("diamond", 5),)),
    "diamond_pickaxe": Recipe((("diamond", 3), ("stick", 2))),
    "wooden_hoe": Recipe((("#planks", 2), ("stick", 2))),
    "white_wool": Recipe((("string", 4),), requires_table=False),
    **{f"{color}_bed": Recipe(((f"{color}_wool", 3), ("#planks", 3))) for color in _BED_COLORS},
    "fishing_rod": Recipe((("stick", 3), ("string", 2))),
    "saddle": Recipe((("leather", 3), ("iron_ingot", 1))),
    "leather_boots": Recipe((("leather", 4),)),
    "warped_fungus_on_a_stick": Recipe((("fishing_rod", 1), ("warped_fungus", 1)), requires_table=False),
    "bow": Recipe((("stick", 3), ("string", 3))),
    "arrow": Recipe((("flint", 1), ("stick", 1), ("feather", 1)), output=4),
    "brush": Recipe((("feather", 1), ("copper_ingot", 1), ("stick", 1))),
    "spyglass": Recipe((("copper_ingot", 2), ("amethyst_shard", 1))),
    "crossbow": Recipe((("stick", 3), ("iron_ingot", 1), ("string", 2), ("tripwire_hook", 1))),
    "tripwire_hook": Recipe((("iron_ingot", 1), ("stick", 1), ("#planks", 1)), output=2),
    "book": Recipe((("paper", 3), ("leather", 1)), requires_table=False),
    "paper": Recipe((("sugar_cane", 3),), output=3),
    "enchanting_table": Recipe((("book", 1), ("diamond", 2), ("obsidian", 4))),
    "chest": Recipe((("#planks", 8),)),
    "chiseled_bookshelf": Recipe((("#planks", 6), ("#wooden_slabs", 3))),
    "stonecutter": Recipe((("iron_ingot", 1), ("stone", 3))),
    "dropper": Recipe((("cobblestone", 7), ("redstone", 1))),
    "hopper": Recipe((("iron_ingot", 5), ("chest", 1))),
    "crafter": Recipe((("iron_ingot", 5), ("crafting_table", 1), ("redstone", 2), ("dropper", 1))),
    "lever": Recipe((("cobblestone", 1), ("stick", 1)), requires_table=False),
    "redstone_torch": Recipe((("redstone", 1), ("stick", 1)), requires_table=False),
    "comparator": Recipe((("stone", 3), ("redstone_torch", 3), ("quartz", 1))),
    "stone_button": Recipe((("stone", 1),), requires_table=False),
    "stone_bricks": Recipe((("stone", 4),), output=4, requires_table=False),
    "stone_brick_slab": Recipe((("stone_bricks", 3),), output=6),
    "chiseled_stone_bricks": Recipe((("stone_brick_slab", 2),), requires_table=False),
    "lodestone": Recipe((("chiseled_stone_bricks", 8), ("iron_ingot", 1))),
    "hay_block": Recipe((("wheat", 9),)),
    "target": Recipe((("redstone", 4), ("hay_block", 1))),
    "resin_block": Recipe((("resin_clump", 9),)),
    "creaking_heart": Recipe((("resin_block", 1), ("pale_oak_log", 2))),
    "glowstone": Recipe((("glowstone_dust", 4),), requires_table=False),
    "respawn_anchor": Recipe((("crying_obsidian", 6), ("glowstone", 3))),
}

# stick_from_bamboo_item.json；后端可在两个分支都有材料时自行选配方。
_BAMBOO_STICK = Recipe((("bamboo", 2),), requires_table=False)
# 调用方自备材料的 2×2 配方；只登记窗口，不把它们加入 T1 备料规划。
_OTHER_INVENTORY_CRAFTS = frozenset({
    "wheat", "wind_charge",
    *(f"{wood}_button" for wood in _WOODS),
    *(f"{color}_{kind}" for color in _BED_COLORS for kind in ("dye", "wool")),
})
_TABLE_RADIUS = 16
_TABLE_LIMIT = 5
_TABLE_REACH = TEMP_STATION_REACH
_MAX_BATCHES = 64
CRAFT_EMPTY_RETRIES = 2
_CRAFT_SLOT_CLEAR_ROUNDS = 2
_CRAFT_EMPTY_POLL_DELAYS_S = (0.05, 0.1, 0.15)
_CRAFT_WINDOW_BACKOFF_S = (30.0, 120.0, 300.0)


@dataclass
class _CraftWindowBackoff:
    scope: tuple[str, int, int]
    connection_epoch: int | None = None  # Only the inventory window can latch for the session.
    failures: int = 0
    deadline: float = 0.0
    debit_chunks: set[tuple[int, int]] = field(default_factory=set)

    @property
    def debit_latched(self) -> bool:
        return self.connection_epoch is not None and len(self.debit_chunks) >= 2

    def debit_recovery(self) -> str:
        if self.debit_latched:
            return "2×2 跨区块扣料无成品，本会话停用，待重连后再试"
        return "请换区块再试"


_CRAFT_WINDOW_DEADLINES: WeakKeyDictionary[State, dict[str, _CraftWindowBackoff]] = WeakKeyDictionary()
KNOWN_TABLES: list[tuple[float, float, float]] = []
EDIBLE_FOODS: tuple[str, ...] = (
    "rabbit_stew", "cooked_beef", "cooked_porkchop", "golden_carrot",
    "cooked_mutton", "cooked_salmon", "pumpkin_pie", "cooked_chicken", "mushroom_stew", "beetroot_soup",
    "cooked_rabbit", "cooked_cod", "bread", "baked_potato", "honey_bottle", "carrot", "apple",
    "beef", "porkchop", "melon_slice", "mutton", "rabbit", "salmon", "cod",
    "tropical_fish", "sweet_berries", "glow_berries", "cookie", "potato", "beetroot", "dried_kelp", "chicken",
)
EMERGENCY_HEAL_FOODS = ("golden_apple", "enchanted_golden_apple")
LAST_RESORT_FOODS = ("rotten_flesh",)

_CRAFT_EXTRA_DROP_RESERVES = {
    "birch_leaves": 0, "spruce_leaves": 0, "jungle_leaves": 0, "acacia_leaves": 0,
    "dark_oak_leaves": 0, "mangrove_leaves": 0, "pale_oak_leaves": 0, "mangrove_roots": 0,
    "mud": 64, "sand": 64,
}
_CRAFT_DROP_RESERVES = {
    "leaf_litter": 0, "oak_leaves": 0, "wheat_seeds": 0,
    "diorite": 0, "granite": 0, "andesite": 0,
    "dirt": None, "cobblestone": None,  # Use declutter's building surplus, not an independent floor.
    **_CRAFT_EXTRA_DROP_RESERVES,
}
# §3.2 不返回堆叠上限；这里只确认已登记的 1.21.11 产物，余者按需空槽处理。
_STACKABLE_CRAFT_OUTPUTS = frozenset({
    "stick", "crafting_table", "pumpkin_seeds", "furnace", "compass", "arrow",
    "tripwire_hook", "book", "paper", "enchanting_table", "stone_bricks",
    "stone_brick_slab", "chiseled_stone_bricks", "lodestone", "hay_block", "target",
    "chest", "stonecutter", "dropper", "hopper", "crafter", "lever", "redstone_torch", "stone_button",
    "gold_ingot", "campfire", "glass_bottle", "copper_block",
    "sugar", "fermented_spider_eye",
    "smithing_table", "brewing_stand", "blaze_powder", "ender_eye",
    "resin_block", "creaking_heart", "white_wool",
    "comparator", "chiseled_bookshelf", *WOODEN_SLAB_PLANKS,
})


def _ingredient_items(ingredient: str) -> tuple[str, ...]:
    return _INGREDIENT_TAGS.get(ingredient, (ingredient,))


def _recipe_variants(item: str, recipe: Recipe) -> tuple[Recipe, ...]:
    return (recipe, _BAMBOO_STICK) if item == "stick" else (recipe,)


def _craft_capacity(recipe: Recipe, counts: dict[str, int]) -> int:
    return min(
        sum(counts.get(name, 0) for name in _ingredient_items(ingredient)) // needed
        for ingredient, needed in recipe.ingredients
    )


def has_craft_materials(item: str, stock: dict[str, int]) -> bool:
    recipe = RECIPES.get(item)
    return recipe is not None and any(_craft_capacity(variant, stock) for variant in _recipe_variants(item, recipe))


def _craft_needs_empty_slot(item: str, inv: dict) -> bool:
    if type(inv.get("empty_slots")) is not int or inv["empty_slots"] != 0:
        return False
    item = bare(item)
    recipe = RECIPES.get(item)
    if recipe is None:
        return True
    variants = _recipe_variants(item, recipe)
    stack_limit = 16 if item == "bucket" or item in SIGN_PLANKS else (
        64 if item in _STACKABLE_CRAFT_OUTPUTS or item.endswith("_planks") else 0
    )
    max_output = max(variant.output for variant in variants)
    stock: dict[str, int] = {}
    for row in inv.get("items") or ():
        if not isinstance(row, dict) or type(count := row.get("count")) is not int or count <= 0:
            continue
        name = bare(row.get("name"))
        if (name == item and count + max_output <= stack_limit
                and not any(row.get(key) for key in ("custom_name", "enchantments", "durability"))):
            return False
        stock[name] = stock.get(name, 0) + count

    # 网关选择配方与供料槽；某个小栈碰巧等于用量并不能证明服务器会从该栈扣料。
    affordable = False
    for variant in variants:
        if _craft_capacity(variant, stock):
            affordable = True
            if not any(sum(stock.get(name, 0) for name in _ingredient_items(ingredient)) == qty
                       for ingredient, qty in variant.ingredients):
                return True
    return not affordable


def _craft_drop_stack(
    rows: list[dict], recent_pickups: set[str], building_surplus: dict[str, int],
) -> tuple[str, int] | None:
    fallback = None
    for name, reserve in _CRAFT_DROP_RESERVES.items():
        stacks = [row for row in rows if bare(row.get("name")) == name]
        if not stacks or any(
            row.get("custom_name") or row.get("enchantments")
            or type(row.get("count")) is not int or row["count"] <= 0
            for row in stacks
        ):
            continue
        sizes = sorted(row["count"] for row in stacks)
        count = sizes[-1]
        # /drop 按名称而非槽位选物品（§4.13）。最大栈数量足够清一格，
        # 但若它也能清掉两组最小的栈，则不能保证只腾一格。
        surplus = building_surplus.get(name, 0) if reserve is None else sum(sizes) - reserve
        if count <= surplus and (len(sizes) == 1 or count < sizes[0] + sizes[1]):
            if name not in recent_pickups:
                return name, count
            if fallback is None:
                fallback = name, count
    return fallback


def _craft_declutter_stack(
    state: State, rows: list[dict], recent_pickups: set[str], protected: set[str],
) -> tuple[str, int] | None:
    from .declutter import select_junk

    for name, surplus in select_junk(state, aggressive=True):
        if name in recent_pickups or name in protected:
            continue
        # Drop at most one stack's worth, and only if it can clear a slot
        # regardless of which same-name stack the gateway takes from first.
        largest = max((row["count"] for row in rows if bare(row.get("name")) == name), default=0)
        if 0 < largest <= surplus:
            return name, largest
    return None


def _craft_junk_pickups(inv: dict, counts_before: dict) -> set[str]:
    """Defer junk whose observed count grew since the last action's baseline."""
    counts: dict[str, int] = {}
    for row in inv.get("items") or ():
        if (isinstance(row, dict) and (name := bare(row.get("name")))
                and type(count := row.get("count")) is int and count > 0):
            counts[name] = counts.get(name, 0) + count
    return {name for name, count in counts.items()
            if type(previous := counts_before.get(name, 0)) is int and count > previous}


def ensure_craft_slot(
    ex: Executor, state: State, inv: dict, check_safety: Callable[[], None] | None, *,
    item: str, target_slots: int = 1, recent_pickups: set[str] | None = None, protected: Collection[str] = (),
) -> Generator[dict, None, dict | None]:
    """Best-effort buffer; stop at the first action that produces no net slot."""
    slots = inv.get("empty_slots")
    if type(slots) is not int or slots < 0:
        return None
    if slots >= target_slots:
        return inv

    from .declutter import BULK_BUILDING, bulk_slot_drop, select_junk

    item = bare(item)
    recipe = RECIPES.get(item)
    keep = {item, *protected}
    no_drop = keep.copy()
    if recipe is not None:
        keep.update(name for variant in _recipe_variants(item, recipe)
                    for ingredient, _ in variant.ingredients for name in _ingredient_items(ingredient))

    recent = set(recent_pickups or ())
    scope, epoch = state.world_scope(), ex._preempt_epoch
    aimed = False
    while slots < target_slots:
        rows = [row for row in inv.get("items") or () if isinstance(row, dict)]
        food = next(
            (
                name for row in rows
                if (name := bare(row.get("name"))) in EDIBLE_FOODS
                # Stews and honey leave a container in the slot; raw chicken risks hunger.
                and name not in {"chicken", "rabbit_stew", "mushroom_stew", "beetroot_soup", "honey_bottle"}
                and name not in keep and row.get("count") == 1 and state.count(row["name"]) == 1
                and not row.get("custom_name") and not row.get("enchantments")
            ),
            None,
        ) if slots == 0 else None
        if food is not None:
            hunger = state.refresh_status(ex.client, max_age_s=0).get("food")
            if type(hunger) not in (int, float) or not 0 <= hunger < 20:
                food = None

        aggressive = False
        bulk = None
        if food is None:
            building_surplus = {}
            for name, count in select_junk(state):
                if name in BULK_BUILDING and name not in no_drop:
                    if name in keep:
                        # Requests craft one batch. Leave a full stack of a bulk ingredient
                        # rather than relying on the gateway choosing another recipe variant.
                        count = min(count, state.count(name) - 64)
                    building_surplus[name] = count
            bulk = bulk_slot_drop((name, count) for name, count in building_surplus.items() if name not in recent)
            stack = bulk or _craft_drop_stack(rows, recent, building_surplus)
            if stack is None and (recipe is not None or protected):
                stack = _craft_declutter_stack(state, rows, recent, keep)
                aggressive = stack is not None
            if stack is None:
                break
        if check_safety is not None:
            check_safety()
        if food is not None:
            result = ex.use_item(food)
            yield rec("use_item", result, item=food)
        else:
            if not aimed:
                from .declutter import aim_open_throw_direction

                aimed = True
                state.refresh_status(ex.client, max_age_s=0)
                if (yield from aim_open_throw_direction(ex, state, scope=scope, epoch=epoch)):
                    card_hit("C-1045", "合成腾格抛投改朝开阔走廊，已等待视角同步")
                    inv = refresh_inventory(ex, state)
                    slots = inv.get("empty_slots")
                    if type(slots) is not int or slots < 0:
                        return None
                    continue  # Re-select against the bag after the turn, and recheck safety before dropping.
            name, count = stack
            if aggressive:
                from .declutter import note_emergency_drop

                note_emergency_drop(state, name, count)
            result = ex.drop(name, count)
            if bulk is not None:
                card_hit("C-1059", f"合成 {item} 前一次清除大宗建材 {name} ×{count}")
            elif aggressive:
                card_hit("C-961", f"合成 {item} 紧急腾格，丢弃富余 {name} {count} 个")
            else:
                if name in building_surplus:
                    card_hit("C-1059", f"合成 {item} 前按建材配额丢弃 {name} ×{count}")
                card_hit("C-309", "满包合成时丢弃一格低价值物品")
            if not aggressive and name in _CRAFT_EXTRA_DROP_RESERVES:
                card_hit("C-360", f"腾格丢弃新增允许项 {name}")
            if slots > 0:
                card_hit("C-754", "已有一格后再丢一组低价值物品，预留拾取余量")
            yield rec("drop", result, item=name, count=count)

        if cause := result.get("interrupted_by"):
            raise Replan(f"就地作业中断：{cause}")
        if result.get("dimension_changed") or state.world_scope() != scope:
            raise Replan("合成腾格期间切换了世界或会话")
        inv = state.refresh_inventory(ex.client)
        new_slots = inv.get("empty_slots")
        if type(new_slots) is not int or new_slots <= slots:
            if target_slots > 1:
                card_hit("C-754", "尝试预留两格时空槽未净增，停止原地清槽")
            return inv if type(new_slots) is int and new_slots > 0 else None
        if food is None and aggressive:
            from .declutter import SURPLUS_MASONRY

            if name in SURPLUS_MASONRY:
                card_hit("C-1120", f"合成 {item} 前清理富余砌块 {name} 后确认腾格")
        slots = new_slots
        if slots < target_slots and isinstance(reported := result.get("inventory"), dict):
            recent.update(_craft_junk_pickups(inv, reported))

    return inv if slots > 0 else None


def craft_slot_error(item: str, state: State) -> Replan:
    message = f"合成 {item} 前背包已满（inventory_full），未能安全腾出空槽，请先清理杂物"
    if not state.inventory_dirty and type(slots := state.inventory.get("empty_slots")) is int and slots == 0:
        card_hit("C-1103", f"合成 {item} 未能腾出任何空槽，挂起直至背包变化")
        return CraftSlotUnavailable(message)
    return Replan(message)


def clear_craft_slot_before_request(
    ex: Executor, state: State, item: str, inv: dict, *, can_clear: bool,
    check_safety: Callable[[], None] | None = None,
    target_slots: int | None = None, recent_pickups: set[str] | None = None,
    protected: Collection[str] = (),
) -> Generator[dict, None, dict]:
    if can_clear:
        if target_slots is None:
            from .mine_return import is_in_known_mine

            target_slots = 2 if state.world_scope()[0] == "overworld" and is_in_known_mine(state, state.pos) else 1
        inventory = yield from ensure_craft_slot(
            ex, state, inv, check_safety, item=item, target_slots=target_slots, recent_pickups=recent_pickups,
            protected=protected,
        )
        if inventory is not None:
            card_hit("C-360", f"合成 {item} 前确认已腾出空槽")
            return inventory
    # 实测网关可能返回 gained=0 并扣光整批材料，不能以 /craft 试探满包。
    card_hit("C-360", f"合成 {item} 前无法安全腾格，保留材料")
    raise craft_slot_error(item, state)


def craft_bag_counts(state: State, inventory: dict) -> dict[str, int]:
    names = dict.fromkeys(
        stack["name"] for stack in inventory.get("items") or () if isinstance(stack, dict) and stack.get("name")
    )
    offhand = inventory.get("offhand")
    if isinstance(offhand, dict) and offhand.get("name"):
        names[offhand["name"]] = None
    return {name: state.count(name) for name in names}


def _record_craft_consumption(consumed: dict[str, int], bag_before: dict[str, int], state: State) -> None:
    for name, previous in bag_before.items():
        if (used := previous - state.count(name)) > 0:
            consumed[name] = consumed.get(name, 0) + used


def is_empty_craft_receipt(receipt: dict) -> bool:
    """Executor 已解包 ok=True；缺失 gained 或其它回执不能证明空合成。"""
    return type(receipt.get("gained")) is int and receipt["gained"] == 0


class EmptyCraftReceipt(Replan):
    """A guarded craft reported zero output and must be settled without resubmitting."""

    def __init__(self, item: str, inputs_before: dict[str, int], reported_inventory: dict):
        super().__init__(f"合成 {item} 的回执为零，成品尚未确认")
        self.inputs_before = inputs_before
        self.reported_consumed = {
            name: before - after for name, before in inputs_before.items()
            if type(after := reported_inventory.get(name)) is int and 0 <= after < before
        }

    def observed_consumed(self, state: State) -> dict[str, int]:
        return {name: used for name, before in self.inputs_before.items()
                if (used := before - state.count(name)) > 0}


def _craft_window(item: str) -> str:
    # §4.8 /craft 不接收工作台坐标或窗口 ID，按配方使用的窗口类型共享退避。
    recipe = RECIPES.get(item)
    return "2×2" if item in _OTHER_INVENTORY_CRAFTS or (recipe is not None and not recipe.requires_table) else "3×3"


def _craft_chunk(state: State) -> tuple[int, int]:
    x, _, z = block_cell(state.pos)
    return x // 16, z // 16


def _window_backoff(state: State, window: str) -> _CraftWindowBackoff | None:
    windows = _CRAFT_WINDOW_DEADLINES.get(state)
    entry = windows.get(window) if windows else None
    if entry is not None:
        if entry.connection_epoch is not None and entry.connection_epoch != state.connection_epoch:
            return None
        if entry.debit_latched or entry.scope == state.world_scope():
            return entry
    return None


def _record_window_failure(
    state: State, window: str, *, debit_chunk: tuple[int, int] | None = None, station_only: bool = False,
) -> _CraftWindowBackoff:
    entry = _window_backoff(state, window)
    if entry is None:
        entry = _CraftWindowBackoff(
            state.world_scope(), state.connection_epoch if window == "2×2" else None,
        )
        _CRAFT_WINDOW_DEADLINES.setdefault(state, {})[window] = entry
    entry.failures += 1
    if debit_chunk is not None:
        entry.debit_chunks.add(debit_chunk)
        card_hit("C-406", "2×2 合成扣料无成品，隔离请求区块")
        if entry.debit_latched:
            card_hit("C-433", "2×2 已在两个区块扣料无成品，锁存至连接会话变化")
            return entry
    if not station_only or entry.failures > 1:
        delay = _CRAFT_WINDOW_BACKOFF_S[min(entry.failures, len(_CRAFT_WINDOW_BACKOFF_S)) - 1]
        entry.deadline = time.monotonic() + delay
        if entry.failures > 1:
            card_hit("C-406", f"{window} 连续合成窗故障，升级至 {delay:.0f}s 退避")
    return entry


def confirm_craft_window(state: State, item: str, scope: tuple[str, int, int]) -> None:
    if (windows := _CRAFT_WINDOW_DEADLINES.get(state)) is not None and state.world_scope() == scope:
        windows.pop(_craft_window(item), None)
        if not windows:
            del _CRAFT_WINDOW_DEADLINES[state]


def craft_window_backoff_reason(state: State, item: str) -> str:
    window = _craft_window(item)
    if (entry := _window_backoff(state, window)) is None:
        return ""
    if entry.debit_latched:
        return f"合成 {item} 暂缓：{entry.debit_recovery()}"
    debit_blocked = entry.debit_chunks and _craft_chunk(state) in entry.debit_chunks
    remaining = entry.deadline - time.monotonic()
    if remaining > 0:
        next_step = "，请换区块再试" if debit_blocked else ""
        return f"合成 {item} 暂缓：{window} 槽位确认故障退避（剩余 {remaining:.1f}s）{next_step}"
    # §4.8 没有参数能强制小配方走 3×3；放台不能视为修好了背包窗口。
    if debit_blocked:
        card_hit("C-406", "2×2 退避到期仍在扣料区块，拒绝盲试")
        return f"合成 {item} 暂缓：{window} 扣料无成品，请换区块再试"
    return ""


def check_craft_window_backoff(state: State, item: str) -> None:
    if reason := craft_window_backoff_reason(state, item):
        raise Replan(reason)


class CraftWindowFault(Replan):
    """合成窗故障已核对背包并锁存退避，提交结果仍未确认。"""


def _is_craft_window_timeout(exc: Replan) -> bool:
    # Executor 的安全抢占也可能以 window_timeout 为 cause；只认原样透传的网关错误。
    error = exc.__cause__
    return isinstance(error, ApiError) and str(exc) == str(error) and (
        error.code == "window_timeout" or (
            error.code == "bad_args"
            and any(token in error.message.lower() for token in ("updateslot", "did not fire within timeout"))
        )
    )


def craft_table_cooling(state: State, pos: Sequence[float]) -> bool:
    return memo_for(state).is_blocked(
        pos, dimension=state.world_scope()[0], category="station", error_code="window_timeout",
    )


def _cool_craft_table(state: State, cell: Cell, dimension: str) -> None:
    memo_for(state).mark_unreachable(
        cell, dimension=dimension, category="station", error_code="window_timeout", block="crafting_table",
    )
    KNOWN_TABLES[:] = [pos for pos in KNOWN_TABLES if block_cell(pos) != cell]


def _cool_no_window_tables(
    state: State, table_pos: Sequence[int] | None, error: ApiError, dimension: str,
) -> None:
    # §4.8: the server chooses the table. Cool both the attempted worksite and
    # the table actually clicked if the server reports a different one.
    candidate = block_cell(table_pos) if table_pos is not None else None
    try:
        clicked = block_cell(error.extra.get("table"))
    except Replan:
        clicked = None
    if candidate is None and clicked is None:
        return
    vc = voxel_cache_for(state)
    for cell in (candidate, clicked if clicked != candidate else None):
        if cell is not None:
            _cool_craft_table(state, cell, dimension)
            vc.invalidate(cell, dimension=dimension)
    card_hit("C-768", "工作台返回 no_window，冷却失败台位并移出已知工作台")


def craft_once(
    ex: Executor, state: State, item: str, before: int, bag_before: dict[str, int], *,
    table_pos: Sequence[int] | None = None,
) -> dict:
    """统一提交合成；超时或空回执先核对背包，再决定是否退避。"""
    check_craft_window_backoff(state, item)
    scope = state.world_scope()
    window = _craft_window(item)
    inventory_window = window == "2×2"
    connection_epoch = state.connection_epoch
    chunk = _craft_chunk(state) if inventory_window else None
    if not inventory_window and table_pos is not None and craft_table_cooling(state, table_pos):
        card_hit("C-307", "拒绝对仍在冷却的指定工作台发合成请求")
        raise crafting_table_unavailable()

    try:
        receipt = ex.craft(item, 1)
    except Replan as exc:
        error = exc.__cause__
        if isinstance(error, ApiError) and error.code == "no_window" and str(exc) == str(error):
            state.refresh_status(ex.client, max_age_s=0)
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
            if (not inventory_window and state.world_scope() == scope
                    and state.connection_epoch == connection_epoch):
                _cool_no_window_tables(state, table_pos, error, scope[0])
            raise
        if not _is_craft_window_timeout(exc):
            raise
        try:
            gained, spent = _poll_craft_inventory(ex, state, item, before, bag_before, scope, (0.05,) * 6)
        except ApiError:
            if state.world_scope() == scope and state.connection_epoch == connection_epoch:
                _record_window_failure(state, window)
            raise
        if state.world_scope() != scope or state.connection_epoch != connection_epoch:
            raise
        if gained > 0:
            confirm_craft_window(state, item, scope)
            return {"crafted": item, "gained": gained, "recovered": True}
        station_only = not spent and not inventory_window and table_pos is not None
        entry = _record_window_failure(
            state, window, debit_chunk=chunk if spent else None, station_only=station_only,
        )
        if station_only:
            _cool_craft_table(state, block_cell(table_pos), scope[0])
            card_hit("C-307", "工作台合成超时且无库存变化，冷却该台坐标")
        detail = "背包材料减少但成品未确认" if spent else "未观测到扣料或产出，但无法确认动作未提交"
        if spent and inventory_window:
            detail += f"，{entry.debit_recovery()}"
        raise CraftWindowFault(f"{exc}；{detail}") from exc

    if receipt.get("interrupted_by"):
        return receipt
    if type(receipt.get("gained")) is int and receipt["gained"] > 0:
        confirm_craft_window(state, item, scope)
    elif is_empty_craft_receipt(receipt):
        gained, spent = _poll_craft_inventory(ex, state, item, before, bag_before, scope, _CRAFT_EMPTY_POLL_DELAYS_S)
        if state.world_scope() != scope or state.connection_epoch != connection_epoch:
            raise Replan("核对空合成时切换了世界或会话，停止补发")
        if gained > 0:
            confirm_craft_window(state, item, scope)
            if not inventory_window:
                card_hit("C-439", f"3×3 合成 {item} 空回执后确认成品入包")
            return {**receipt, "crafted": item, "gained": gained, "recovered": True}
        if inventory_window and spent:
            entry = _record_window_failure(state, window, debit_chunk=chunk)
            raise CraftWindowFault(f"合成 {item} 后 gained=0 且背包材料减少，{entry.debit_recovery()}")
    return receipt


def _poll_craft_inventory(
    ex: Executor, state: State, item: str, before: int, bag_before: dict[str, int],
    scope: tuple[str, int, int], delays: tuple[float, ...],
) -> tuple[int, bool]:
    spent = False
    for delay in (0.0, *delays):
        if delay:
            time.sleep(delay)
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        if state.world_scope() != scope:
            break
        if (gained := state.count(item) - before) > 0:
            return gained, spent
        spent = spent or any(state.count(name) < qty for name, qty in bag_before.items())
    return 0, spent


def craft_item_verified(
    ex: Executor, state: State, item: str, *, table_pos: Sequence[int] | None = None, count: int = 1,
    slot_clear_protected: Collection[str] | None = None,
) -> Generator[dict, None, int]:
    """逐批确认实收，不补发；调用方可声明需保留的材料以启用合成前腾格。"""
    inventory = state.refresh_inventory(ex.client)
    gained = 0
    for _ in range(count):
        if slot_clear_protected is not None and _craft_needs_empty_slot(item, inventory):
            check_craft_window_backoff(state, item)
            inventory = yield from clear_craft_slot_before_request(
                ex, state, item, inventory, can_clear=True, protected=slot_clear_protected,
            )
        before = state.count(item)
        receipt = craft_once(ex, state, item, before, craft_bag_counts(state, inventory), table_pos=table_pos)
        if receipt.get("recovered") and receipt.get("crafted") == item:
            card_hit("C-458", f"迁移后的 {item} 合成经库存核对确认迟到产物")
        yield rec("craft", receipt, item=item, count=1)
        if cause := receipt.get("interrupted_by"):
            raise Replan(f"合成 {item} 中断：{cause}")
        if receipt.get("dimension_changed"):
            raise Replan(f"合成 {item} 时切换维度")
        inventory = state.refresh_inventory(ex.client)
        if (delta := state.count(item) - before) <= 0:
            break
        gained += delta
    return gained


def _is_table_block(ex: Executor, pos: list[int]) -> bool:
    try:
        return block_name(ex, pos) == "crafting_table"
    except ApiError as exc:
        if exc.code != "not_loaded":
            raise
        return False


def _at_table(ex: Executor, state: State, pos: list[int]) -> bool:
    if eye_to_block_dist(state.st, pos) > _TABLE_REACH:
        return False
    if not _is_table_block(ex, pos):
        return False
    from .workstations import TEMP_STATION_PASSABLE

    return can_reach_block(ex, state.st, pos, reach=_TABLE_REACH, passable=TEMP_STATION_PASSABLE)


def recheck_empty_craft(
    ex: Executor, state: State, item: str, before: int, bag_before: dict[str, int], *,
    scope: tuple[str, int, int], table: list[int] | None,
) -> tuple[dict, int, bool]:
    """craft_once 已等过迟到产物，补发前再验站位和库存。"""
    window = _craft_window(item)
    connection_epoch = state.connection_epoch
    status = state.refresh_status(ex.client, max_age_s=0)
    state.invalidate_inventory()
    inventory = state.refresh_inventory(ex.client)
    after = state.count(item)
    if (after != before or status.get("alive") is False or status.get("ready") is False
            or state.world_scope() != scope or state.connection_epoch != connection_epoch):
        return inventory, after, False
    remaining = craft_bag_counts(state, inventory)
    if any(remaining.get(name, 0) < qty for name, qty in bag_before.items()):
        if window == "2×2":
            entry = _record_window_failure(state, window, debit_chunk=_craft_chunk(state))
            raise CraftWindowFault(f"合成 {item} 后 gained=0 且背包材料减少，{entry.debit_recovery()}")
        return inventory, after, False
    if not has_craft_materials(item, remaining):
        return inventory, after, False
    if table is not None:
        # 退避期间工作台可能被移除或遮挡；不用上一次到台时的方块缓存。
        invalidate = getattr(ex.client, "invalidate_block_cache", None)
        if callable(invalidate):
            invalidate()
        if not _at_table(ex, state, table):
            return inventory, after, False
    return inventory, after, True


def crafting_table_unavailable(*, supplies_can_wake: bool = False) -> EnvBlocked:
    return EnvBlocked(
        "没有找到已核实可达的工作台，请先在安全位置放工作台或换区块找台",
        missing_predicate="station_ready:crafting_table",
        searched_volume=f"半径 {_TABLE_RADIUS} 格内最多 {_TABLE_LIMIT} 个暴露工作台",
        wake_on="cell_or_inventory_changed" if supplies_can_wake else "chunk_moved",
    )


def _table_position(ex: Executor, state: State, *, local_only: bool = False) -> Generator[dict, None, list[int]]:
    from .nav import _wet
    from .reach_check import DIRECT_SEGMENT_RETRY_RANGE, move_or_fallback

    observed = ex.client.find_blocks(types=["crafting_table"], radius=_TABLE_RADIUS, limit=_TABLE_LIMIT)
    candidates = [
        block["pos"] for block in (observed.get("blocks") or [])[:_TABLE_LIMIT]
        if isinstance(block.get("pos"), list) and len(block["pos"]) == 3
    ]
    for pos in sorted(candidates, key=lambda pos: eye_to_block_dist(state.st, pos)):
        if craft_table_cooling(state, pos):
            card_hit("C-307", "配方选台跳过仍在冷却的工作台")
            continue
        if _at_table(ex, state, pos):
            return pos
        if local_only:
            continue
        if eye_to_block_dist(state.st, pos) <= _TABLE_REACH and not _is_table_block(ex, pos):
            continue
        status = state.snapshot()
        dimension = status.get("dimension")
        origin = status["pos"]
        direct_retry = (status.get("on_ground") is True and not _wet(status)
                        and abs(pos[1] - origin[1]) <= 6 and math.dist(origin, pos) <= DIRECT_SEGMENT_RETRY_RANGE)
        yield from move_or_fallback(
            ex, state, pos, purpose="craft_table", rng=2, allow_direct_after_segments=direct_retry,
            on_near_retry=lambda: card_hit("C-961", "工作台干地近距分段受阻，尝试有界直达"),
        )
        current = state.refresh_status(ex.client, max_age_s=0)
        if current.get("dimension") != dimension or current.get("alive") is False:
            raise Replan("接近工作台时角色死亡或切换维度，需重新核实")
        if _at_table(ex, state, pos):
            return pos

    raise crafting_table_unavailable()


def craft_recipe(
    ex: Executor, state: State, item: str, *, goal_qty: int = 1, shelter_only: bool = False,
    table_pos: Sequence[int] | None = None,
    empty_retries: int = CRAFT_EMPTY_RETRIES,
    guard_nonstackable_output: bool = False,
    allow_slot_clear: bool = True,
    check_request: Callable[[], None] | None = None,
) -> Generator[dict, None, dict]:
    """指定工作台只核验不寻路；保护模式要求空位且不重发零产出回执。"""
    from .night_shelter import shelter_at_stance

    item = bare(item)
    recipe = RECIPES.get(item)
    if recipe is None:
        raise Replan(f"不支持的 T1 合成物品 {item}，请选择已登记的成品 ID")
    if type(goal_qty) is not int or goal_qty < 1:
        raise Replan(f"合成 {item} 的目标数量必须为正整数")

    state.invalidate_inventory()
    inventory = state.refresh_inventory(ex.client)
    before = current = state.count(item)
    gained = 0
    consumed: dict[str, int] = {}
    variants = _recipe_variants(item, recipe)
    input_items = tuple(dict.fromkeys(
        name for variant in variants for ingredient, _ in variant.ingredients for name in _ingredient_items(ingredient)
    ))
    table = None
    table_dimension = None
    batches = 0
    slot_clear_rounds = 0
    while current < goal_qty:
        if batches >= _MAX_BATCHES:
            raise Replan(f"合成 {item} 已用完 {_MAX_BATCHES} 批的本轮预算，请按已实收数量重新规划")
        stock = {name: state.count(name) for name in input_items}
        capacity = {variant: _craft_capacity(variant, stock) for variant in variants}
        # 木板木棍与竹子木棍的原料不重叠，合并后才是完整的生产额度。
        if current + sum(variant.output * batches for variant, batches in capacity.items()) < goal_qty:
            requirements = " 或 ".join(
                "、".join(f"{ingredient} ×{needed}" for ingredient, needed in variant.ingredients)
                for variant in variants
            )
            raise Replan(f"合成 {item} 缺材料：还需 {goal_qty - current} 件成品，每批需要 {requirements}")

        check_craft_window_backoff(state, item)

        if recipe.requires_table or shelter_only or state.get_sealed_shelter() is not None:
            current_status = state.refresh_status(ex.client, max_age_s=0)
            if current_status.get("ready") is False or current_status.get("alive") is False:
                raise Replan(f"角色未就绪，暂停合成 {item}")
            shelter_only = shelter_only or shelter_at_stance(state, current_status) is not None
            if recipe.requires_table and table is None and table_pos is not None:
                table = list(table_pos)
                if craft_table_cooling(state, table):
                    card_hit("C-307", "拒绝使用仍在冷却的指定工作台")
                    raise crafting_table_unavailable()
                table_dimension = current_status.get("dimension")
            if recipe.requires_table and table is None:
                from .home_room import active_home, ensure_home_fixture
                from .workstations import TempStationUnavailable, temp_station

                if shelter_only:
                    from .shelter_work import require_shelter_worksite, shelter_crafting_table

                    current_status, _ = require_shelter_worksite(ex, state)
                    table = shelter_crafting_table(ex, state, current_status)
                if table is None:
                    reserve = max(
                        (count * math.ceil((goal_qty - current) / variant.output)
                         for variant in variants for name, count in variant.ingredients if name == "#planks"),
                        default=0,
                    )
                    if not shelter_only and (room := active_home(state, current_status)):
                        if check_request is not None:
                            check_request()
                        home_table = yield from ensure_home_fixture(ex, state, room, "crafting_table",
                                                                   reserve_planks=reserve)
                        if home_table is None:
                            raise crafting_table_unavailable(supplies_can_wake=True)
                        return (yield from craft_recipe(
                            ex, state, item, goal_qty=goal_qty, table_pos=home_table,
                            empty_retries=empty_retries, guard_nonstackable_output=guard_nonstackable_output,
                            allow_slot_clear=allow_slot_clear, check_request=check_request,
                        ))
                    reserve_inputs = tuple(
                        (ingredient, count * math.ceil((goal_qty - current) / recipe.output))
                        for ingredient, count in recipe.ingredients if ingredient != "#planks"
                    )

                    def craft_at(pos):
                        return (yield from craft_recipe(
                            ex, state, item, goal_qty=goal_qty, shelter_only=shelter_only, table_pos=pos,
                            empty_retries=empty_retries, guard_nonstackable_output=guard_nonstackable_output,
                            allow_slot_clear=allow_slot_clear, check_request=check_request,
                        ))

                    try:
                        return (yield from temp_station(
                            ex, state, current_status, work=craft_at, check=check_request, reserve_planks=reserve,
                            reuse=not shelter_only, reserve_inputs=reserve_inputs,
                        ))
                    except TempStationUnavailable as exc:
                        if shelter_only or exc.nearby_hostile:
                            raise
                        try:
                            table = yield from _table_position(ex, state)
                        except EnvBlocked:
                            if exc.missing_supplies:
                                raise
                            raise exc from None
                table_dimension = state.snapshot().get("dimension")
                state.invalidate_inventory()
                inventory = state.refresh_inventory(ex.client)
                current = state.count(item)
                continue
            if shelter_only:
                from .shelter_work import require_shelter_worksite

                current_status, _ = require_shelter_worksite(ex, state)
            if recipe.requires_table and (current_status.get("dimension") != table_dimension
                                          or not _at_table(ex, state, table)):
                raise Replan(f"合成 {item} 的工作台已不在当前可达范围，需重新核实")

        if guard_nonstackable_output:
            # Copper gear owns slot clearing; input consumption does not prove room for output.
            slots = inventory.get("empty_slots")
            if state.inventory_dirty or type(slots) is not int or slots <= 0:
                raise Replan(f"合成 {item} 前无法确认背包空位（empty_slots={slots}）")
        elif _craft_needs_empty_slot(item, inventory):
            inventory = yield from clear_craft_slot_before_request(
                ex, state, item, inventory, can_clear=allow_slot_clear and slot_clear_rounds < _CRAFT_SLOT_CLEAR_ROUNDS,
                check_safety=check_request,
            )
            slot_clear_rounds += 1
            current = state.count(item)
            continue  # 腾格后重新验证工作台和避难所站位。

        # 服务端按产物 ID 选配方。即使走未建模的替代路线，也记录背包实际净减少的材料。
        bag_before = craft_bag_counts(state, inventory)
        expected = min(variant.output for variant, available in capacity.items() if available > 0)
        for retry in range(empty_retries + 1):
            # §4.8 没写 count 的精确单位。统一每次请求 1，再读背包核对一份产出。
            scope = state.world_scope()
            connection_epoch = state.connection_epoch
            if check_request is not None:
                check_request()
            try:
                receipt = craft_once(ex, state, item, current, bag_before, table_pos=table)
            except Replan as exc:
                code, extra = failure(exc)
                if code == "inventory_full" and str(exc) == str(exc.__cause__):
                    inventory = state.refresh_inventory(ex.client)
                    after = state.count(item)
                    if after > current and after >= goal_qty:
                        yield rec(
                            "craft", {"crafted": item, "gained": gained + after - current, "inventory_full": True},
                            item=item, count=1, retry=retry,
                        )
                        break
                    yield rec("craft", item=item, count=1, retry=retry, error_code=code)
                    reported_gain = extra.get("gained")
                    slots_before = inventory.get("empty_slots")
                    if (allow_slot_clear and not guard_nonstackable_output
                            and slot_clear_rounds < _CRAFT_SLOT_CLEAR_ROUNDS and after == current
                            and state.world_scope() == scope
                            and type(slots_before) is int
                            and not (type(reported_gain) is int and reported_gain > 0)):
                        inventory = yield from clear_craft_slot_before_request(
                            ex, state, item, inventory, can_clear=True, check_safety=check_request,
                            target_slots=2, recent_pickups=_craft_junk_pickups(inventory, bag_before),
                        )
                        slots = inventory["empty_slots"]
                        reported_slots = extra.get("empty_slots")
                        if slots > slots_before or (type(reported_slots) is int and slots > reported_slots):
                            # §4.8 原料会留在背包；实测合成格退料可能晚于腾格回执。
                            for poll in range(6):
                                if all(
                                    state.count(name) >= bag_before[name]
                                    for name in input_items if name in bag_before
                                ):
                                    break
                                if poll == 0:
                                    card_hit("C-828", f"合成 {item} 满包腾格后等待材料退回")
                                time.sleep(0.4)
                                if check_request is not None:
                                    check_request()
                                state.invalidate_inventory()
                                inventory = state.refresh_inventory(ex.client)
                                if state.world_scope() != scope or state.connection_epoch != connection_epoch:
                                    raise Replan(f"等待合成 {item} 材料退回时切换了世界或会话") from exc
                            card_hit("C-754", "背包满合成失败后复核空槽净增，原地补发合成")
                            slot_clear_rounds += 1
                            after = None
                            break
                    if allow_slot_clear and not guard_nonstackable_output and slots_before == 0:
                        raise craft_slot_error(item, state) from exc
                    raise Replan(
                        f"合成 {item} 时背包已满（inventory_full，现持 {after}/{goal_qty}），请先清理杂物"
                    ) from exc
                yield rec("craft", item=item, count=1, retry=retry, error_code=code)
                if code == "no_window" and str(exc) == str(exc.__cause__):
                    hint = "请换用可达工作台" if table is not None else "请重新核实合成窗口"
                    raise Replan(
                        f"合成 {item} 时窗口未打开（no_window，eye_dist={extra.get('eye_dist')}），{hint}"
                    ) from exc
                raise
            yield rec("craft", receipt, item=item, count=1, retry=retry)
            if guard_nonstackable_output:
                if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                    raise Replan(f"合成 {item} 被安全状态或世界变更中断")
                if is_empty_craft_receipt(receipt):
                    # craft_once already polled for late output. Do not reach recheck_empty_craft.
                    raise EmptyCraftReceipt(item, stock, receipt.get("inventory") or {})
            inventory = state.refresh_inventory(ex.client)
            after = state.count(item)
            if after - current < expected:
                for _ in range(5):
                    time.sleep(0.05)
                    state.invalidate_inventory()
                    inventory = state.refresh_inventory(ex.client)
                    after = state.count(item)
                    if after - current >= expected:
                        break
            if after - current >= expected:
                break
            if retry < empty_retries and after == current and is_empty_craft_receipt(receipt):
                inventory, after, can_retry = recheck_empty_craft(
                    ex, state, item, current, bag_before, scope=scope, table=table,
                )
                if after - current >= expected:
                    break
                if can_retry:
                    if shelter_only:
                        require_shelter_worksite(ex, state)
                    # 退避期间的库存变化可能影响服务端选用的配方与产量。
                    bag_before = craft_bag_counts(state, inventory)
                    expected = min(variant.output for variant in variants if _craft_capacity(variant, bag_before))
                    continue
            raise Replan(f"合成 {item} 后背包仅增加 {after - current} 件，预期至少 {expected} 件")
        if after is None:
            current = state.count(item)
            continue  # 重验配方库存、避难所和工作台，再补发。
        confirm_craft_window(state, item, scope)
        batches += 1
        gained += after - current
        if item == "bucket" and after > current and not iron_pick_replacement_urgent(state):
            kit_after = bucket_kit_count(state)
            kit_before = kit_after - (after - current)
            if kit_before == 0:
                card_hit("C-1084", "有主镐后铁先做桶")
            if kit_before < BUCKET_KIT_SIZE <= kit_after:
                card_hit("C-1084", "凑齐两只桶")
        _record_craft_consumption(consumed, bag_before, state)
        current = after
        slot_clear_rounds = 0

    if gained > 0 and item in SIGN_PLANKS:
        card_hit("C-1374", "同种木板与木棍在工作台合成告示牌")
    return {"item": item, "before": before, "after": current, "gained": gained, "consumed": consumed}
