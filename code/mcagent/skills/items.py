"""物品与方块的选择器：选哪把镐、拿什么垫脚、这一格是不是空气。

纯读取（背包快照 + `get_block` 观察），不发任何动作。L2 原语和 L3 技能共用，
免得每个技能各写一份"最好的镐"。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import chain
from math import floor
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..runtime import Replan

if TYPE_CHECKING:
    from ..runtime import Executor, State

AIR = frozenset({"air", "cave_air", "void_air"})
OPEN_AIR = AIR - {"void_air"}

#: 局部移动与矿梯共用的整块承重岩土和矿石；也用于开挖白名单，不收仅能站的方块。
SOLID_SUPPORT = frozenset({
    "stone", "cobblestone", "deepslate", "cobbled_deepslate",
    "dirt", "coarse_dirt", "grass_block", "andesite", "diorite", "granite", "tuff",
    "calcite", "dripstone_block", "clay", "smooth_basalt", "amethyst_block",
    "moss_block",
    "sandstone", "red_sandstone", "terracotta", "mossy_cobblestone", "stone_bricks",
    "coal_ore", "deepslate_coal_ore", "copper_ore", "deepslate_copper_ore",
    "lapis_ore", "deepslate_lapis_ore", "gold_ore", "deepslate_gold_ore",
    "redstone_ore", "deepslate_redstone_ore",
    "diamond_ore", "deepslate_diamond_ore", "emerald_ore", "deepslate_emerald_ore",
    "iron_ore", "deepslate_iron_ore", "raw_iron_block", "raw_copper_block",
})

#: 整格工位可作矿道承重，但不加入开挖名单。
MINE_WORKSTATION_FLOORS = frozenset({"crafting_table", "furnace", "blast_furnace", "smoker"})

#: 寻路常见失败状态码
NAV_FAIL_CODES: tuple[str, ...] = ("path_not_found", "unreachable", "move_timeout", "stalled", "unreachable_recent")

#: 常见无害、不阻挡通行的地被植物与覆盖物（25种）
PASSABLE_COVER: frozenset[str] = frozenset({
    "short_grass", "tall_grass", "fern", "large_fern",
    "short_dry_grass", "tall_dry_grass", "dead_bush", "bush",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet",
    "oxeye_daisy", "cornflower", "lily_of_the_valley", "leaf_litter",
    "pink_petals", "wildflowers", "moss_carpet", "pale_moss_carpet",
    "brown_mushroom", "red_mushroom", "glow_lichen", "vine",
})

#: 危险或非实体液体/伤害性方块（不可作为安全立足地面）
_UNSAFE_FLOOR_BLOCKS: frozenset[str] = frozenset({
    "water", "lava", "flowing_water", "flowing_lava", "bubble_column",
    "powder_snow", "cactus", "magma_block", "sweet_berry_bush",
    "fire", "soul_fire", "campfire", "soul_campfire",
    "wither_rose", "cobweb", "seagrass", "tall_seagrass",
    "kelp", "kelp_plant",
})

#: 可以拿来垫脚/铺桥的常见整块方块
PLACEABLE_BLOCKS: tuple[str, ...] = (
    "cobblestone", "dirt", "stone", "cobbled_deepslate", "netherrack",
    "oak_planks", "birch_planks", "spruce_planks", "jungle_planks",
    "acacia_planks", "dark_oak_planks", "cherry_planks", "mangrove_planks",
    "sandstone", "andesite", "diorite", "granite", "pale_oak_planks", "tuff",
)
#: 从好到差
PICKAXE_ORDER: tuple[str, ...] = (
    "netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe",
    "copper_pickaxe", "stone_pickaxe", "golden_pickaxe", "wooden_pickaxe",
)
AXE_ORDER: tuple[str, ...] = (
    "netherite_axe", "diamond_axe", "iron_axe", "copper_axe", "stone_axe", "golden_axe", "wooden_axe",
)
STONE_OR_BETTER_PICKS = frozenset({
    "stone_pickaxe", "copper_pickaxe", "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe",
})

# Vanilla Java 1.21.11 item components (minecraft:max_damage):
# https://github.com/misode/mcmeta/blob/1.21.11-summary/item_components/data.json
_MAX_DURABILITY = {
    **{
        f"{material}_{tool}": maximum
        for material, maximum in (
            ("wooden", 59), ("stone", 131), ("copper", 190), ("iron", 250),
            ("golden", 32), ("diamond", 1561), ("netherite", 2031),
        )
        for tool in ("axe", "hoe", "pickaxe", "shovel", "spear", "sword")
    },
    **{
        f"{material}_{piece}": maximum
        for material, maxima in (
            ("leather", (55, 80, 75, 65)), ("golden", (77, 112, 105, 91)),
            ("chainmail", (165, 240, 225, 195)), ("copper", (121, 176, 165, 143)),
            ("iron", (165, 240, 225, 195)), ("diamond", (363, 528, 495, 429)),
            ("netherite", (407, 592, 555, 481)),
        )
        for piece, maximum in zip(("helmet", "chestplate", "leggings", "boots"), maxima)
    },
    "bow": 384, "brush": 64, "carrot_on_a_stick": 25, "crossbow": 465, "elytra": 432,
    "fishing_rod": 64, "flint_and_steel": 64, "mace": 500, "shears": 238, "shield": 336,
    "trident": 250, "turtle_helmet": 275, "warped_fungus_on_a_stick": 100, "wolf_armor": 64,
}


def bare(name: object) -> str:
    """去掉 `minecraft:` 前缀。"""
    return str(name or "").removeprefix("minecraft:")


def is_open_air_block(
    block: dict, *, allow_void_air: bool = False, is_wet: Callable[[dict], bool] | None = None,
) -> bool:
    """Check the air name; callers may also apply their existing wet-block rule."""
    names = AIR if allow_void_air else OPEN_AIR
    return bare(block.get("name")) in names and (is_wet is None or not is_wet(block))  # card_hit: 无（C-1210 仅收拢等价空气判定）


_STANDABLE_TOPS = SOLID_SUPPORT | MINE_WORKSTATION_FLOORS | {
    "dirt_path", "farmland", "hay_block", "packed_mud", "mud_bricks", "mud", "podzol",
    "snow_block", "smooth_stone", "glass", "packed_ice", "blue_ice", "bricks",
    "chest", "trapped_chest", "barrel", "composter", "smithing_table",
    "cartography_table", "fletching_table", "loom",
}
_STANDABLE_TOP_SUFFIXES = (
    "sandstone", "_terracotta", "_planks", "_log", "_wood", "_bricks",
    "_slab", "_stairs", "_concrete", "_wool",
)


def is_standable_top(name: str) -> bool:
    """按方块名判断上表面是否可作落脚点；净空、可达性和开挖需另外核验。"""
    name = bare(name)
    return (name in _STANDABLE_TOPS or name.startswith("stripped_")
            or name.endswith(_STANDABLE_TOP_SUFFIXES))


def norm_dim(dim: Any, *, strip_namespace: bool = True) -> str:
    """Trim a dimension key and default to overworld without changing its case."""
    raw = str(dim or "")
    name = raw.removeprefix("minecraft:") if strip_namespace else raw
    key = name.strip() or "overworld"
    if key != raw:
        card_hit("C-535", "共用维度归一化处理非原样键")
    return key


def _remaining_from_used(stack: Mapping, maximum: int) -> int:
    try:
        used = int(stack.get("durability_used") or 0)
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, maximum - used) if used >= 0 else 0


def stack_remaining_durability(stack: Mapping) -> int | None:
    """Read remaining uses from either gateway format; None means unknown."""
    if "durability" in stack:
        life = stack["durability"]
        if isinstance(life, (list, tuple)) and len(life) == 2 and type(life[0]) is int:
            return life[0]
        return None
    maximum = _MAX_DURABILITY.get(bare(stack.get("name")))
    return _remaining_from_used(stack, maximum) if maximum is not None else None


def normalize_inventory_durability(inv: dict) -> None:
    """Normalize an owned /inventory snapshot in place; leave legacy pairs untouched."""
    armor = inv.get("armor")
    armor_stacks = armor.values() if isinstance(armor, dict) else ()
    normalized = False
    for stack in chain(inv.get("items") or (), (inv.get("held"), inv.get("offhand")), armor_stacks):
        if not isinstance(stack, dict) or "durability" in stack:
            continue
        if (maximum := _MAX_DURABILITY.get(bare(stack.get("name")))) is not None:
            # v1.3.27 omits durability_used when the stack is undamaged.
            stack["durability"] = [_remaining_from_used(stack, maximum), maximum]
            normalized = True
    if normalized:
        card_hit("C-493", "背包耐久缺失，按 durability_used 和原版上限补齐")


def first_armor_trim_template(state: "State") -> Optional[str]:
    """按背包顺序选第一张盔甲纹饰模板（不含下界合金升级模板）。"""
    for row in (state.inventory or {}).get("items") or ():
        if isinstance(row, Mapping) and int(row.get("count", 0)) >= 1:
            name = bare(row.get("name"))
            if name.endswith("_armor_trim_smithing_template"):
                return name
    return None


def block_name(ex: "Executor", pos) -> str:
    """观察一格方块的名字（不占动作锁）。"""
    cell = tuple(map(floor, pos))
    return SkillTerrain(ex, (cell,), direct=True).name(cell)


def _extract_block_name(block: object) -> str:
    """从方块字典或名称字符串提取规整后的无前缀方块名。"""
    if isinstance(block, str):
        raw_name = block
    elif isinstance(block, Mapping):
        raw_name = block.get("name")
    else:
        return ""
    return bare(raw_name).strip()


def is_clear_space(block: object) -> bool:
    """判断方块是否为可通行的空旷空间（空气、地被植物或 <=2 层的顶层雪）。"""
    name = _extract_block_name(block)
    if not name:
        return False

    if name in AIR or name in PASSABLE_COVER:
        return True

    if name == "snow":
        props = block.get("properties") if isinstance(block, Mapping) else None
        raw_layers = props.get("layers", 1) if isinstance(props, Mapping) else 1
        if isinstance(raw_layers, bool):
            return False
        if isinstance(raw_layers, int):
            layers = raw_layers
        elif isinstance(raw_layers, str) and raw_layers.strip().isdigit():
            layers = int(raw_layers.strip())
        else:
            return False
        return 1 <= layers <= 2

    return False


def is_safe_solid_floor(block: object) -> bool:
    """判断方块是否为可安全踩踏的实体地面（排除空气、地被、液体与伤害性方块）。"""
    name = _extract_block_name(block)
    if not name or is_clear_space(block):
        return False
    return name not in _UNSAFE_FLOOR_BLOCKS


def standing_cells(candidates):
    """Floor, feet and head cells for a standability scan."""
    return ((x, y + dy, z) for x, y, z in candidates for dy in (-1, 0, 1))


class SkillTerrain:
    """One read phase; don't retain across moves or edits.

    Keep skill-specific predicates: the generic collision table isn't a
    substitute for e.g. the existing snow or support-whitelist rules.
    """

    def __init__(self, ex, cells, *, fresh=False, direct=False, fallback=None):
        from .terrain_view import TerrainView

        self._ex, self._fresh, self._direct, self._fallback = ex, fresh, direct, fallback
        view = getattr(getattr(ex, "client", None), "terrain_view", None)
        self._view = view if isinstance(view, TerrainView) else None
        self.used_section = False
        self._names = {}
        self._blocks = {}
        if self._view is not None:
            cells = tuple(dict.fromkeys(tuple(cell) for cell in cells))
            if fresh:
                self._names = {cell: block["name"] for cell, block in view.blocks(
                    cells, need_props=False, need_harvest=False, max_age_s=0,
                ).items()}
            else:
                # C-485's batch-prefetch + local name reader also retains the
                # mask. Per-cell name()/is_solid() would retry failed sections.
                self._names = dict(zip(cells, view._names(*cells)))

    def block(self, cell):
        """Legacy evidence for a miss or a stateful predicate; never retry a section."""
        key = tuple(cell)
        if key not in self._blocks:
            self._blocks[key] = self._read_block(key)
        return self._blocks[key]

    def _read_block(self, cell):
        if self._view is not None:
            self._view.note_fallback()
        pos = list(cell)
        if self._fallback is not None:
            return self._fallback(pos)
        force = self._fresh or self._view is not None
        if self._direct:
            from .voxel_cache import get_block_snapshot

            return get_block_snapshot(self._ex.client, pos, force=force)
        from .observations import observe_block

        return observe_block(self._ex, pos, force=force)

    def _name(self, cell, *, geometry=False):
        name = self._names.get(tuple(cell))
        if name in (None, "unknown") or (name == "occluded" and not geometry):
            return None
        if not self.used_section:
            self.used_section = True
            card_hit("C-489", "计分技能用区块段证据替代逐格观察")
        return bare(name)

    def name(self, cell):
        name = self._name(cell)
        if name is None:
            name = _extract_block_name(self.block(cell))
        return "" if name in ("occluded", "unknown") else name

    def geometry(self, cell):
        """Legacy predicate input; masked cells are solid without a known name."""
        name = self._name(cell, geometry=True)
        return self.block(cell) if name in (None, "snow") else name

    def geometry_name(self, cell):
        """Name-level geometry token, including the anonymous solid mask."""
        name = self._name(cell, geometry=True)
        return _extract_block_name(self.block(cell)) if name is None else name

    def is_air(self, cell):
        return self.geometry_name(cell) in AIR

    def is_clear(self, cell):
        return is_clear_space(self.geometry(cell))

    def is_floor(self, cell):
        return is_safe_solid_floor(self.geometry(cell))

    def is_standable(self, cell):
        x, y, z = cell
        return self.is_floor((x, y - 1, z)) and self.is_clear(cell) and self.is_clear((x, y + 1, z))


def best_pickaxe(state: "State") -> Optional[str]:
    for p in PICKAXE_ORDER:
        if state.count(p) >= 1:
            return p
    return None


_CONSERVE_DIAMOND_PICK_ORDER = (
    "stone_pickaxe", "copper_pickaxe", "iron_pickaxe",
    "wooden_pickaxe", "golden_pickaxe", "diamond_pickaxe", "netherite_pickaxe",
)


def lowest_usable_pick(inv: Mapping, allowed) -> tuple[str | None, bool]:
    """Prefer stone/copper/iron, then other adequate picks before diamond/netherite."""
    held = inv.get("held") or {}
    held_name = bare(held.get("name"))
    offhand_slot = (inv.get("offhand") or {}).get("slot")
    usable = set()
    for stack in chain(inv.get("items") or (), (held,)):
        if not isinstance(stack, Mapping) or (stack is not held and offhand_slot is not None
                                              and stack.get("slot") == offhand_slot):
            continue
        pick = bare(stack.get("name"))
        if pick in PICKAXE_ORDER and (stack_remaining_durability(stack) or 0) > 0:
            usable.add(pick)
    # A named /dig retains the current instance if it matches (§4.2).
    if held_name in usable and stack_remaining_durability(held) == 0:
        usable.discard(held_name)
    pick = next((pick for pick in _CONSERVE_DIAMOND_PICK_ORDER if pick in usable and pick in allowed), None)
    return pick, len(usable) > 1


def best_axe(state: "State") -> Optional[str]:
    return next((axe for axe in AXE_ORDER if state.count(axe) >= 1), None)


def total_placeable(state: "State", preferred: Optional[str] = None) -> int:
    if preferred:
        return state.count(preferred)
    return sum(state.count(b) for b in PLACEABLE_BLOCKS)


def pick_placeable(state: "State", preferred: Optional[str] = None) -> str:
    """挑一种垫块：指定了就用指定的，否则用背包里最多的那种。没有就 Replan。"""
    if preferred:
        if state.count(preferred) >= 1:
            return preferred
        raise Replan(f"缺少指定垫块 {preferred}")
    best_name, best_cnt = "", 0
    for b in PLACEABLE_BLOCKS:
        cnt = state.count(b)
        if cnt > best_cnt:
            best_name, best_cnt = b, cnt
    if best_cnt < 1:
        raise Replan("背包没有可放置的方块")
    return best_name
