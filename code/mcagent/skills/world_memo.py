"""共享世界资源台账：按维度、类别与整数格坐标缓存暴露方块及可达性状态。

遵守 `AGENTS.md` §9（一文件一职责、零阻塞动作、零 HTTP 调用、导入不触发 `@register`）：
- 坐标经 `skills.sightline.block_cell` 规整为整数角点 `(bx, by, bz)`；
- 兼容 `/find_blocks` 明细与摘要模式；普通黑曜石只记资源，哭泣黑曜石另记废弃传送门指纹；
- 常规技能复用已返回的扫描结果与状态快照采集地标、资源和工作站，不发额外观察请求；
- 状态粘性：`protected`/`depleted` 永久保留，`reachable` 不被 `untested` 降级，
  `unreachable` 在冷却窗（默认 120s，可注入单调时钟）内不被重扫洗白；
- 按 `State` 弱引用隔离台账；`summarize()`/`format_memo_summary()` 绝不输出三维坐标（J17）。
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import cache
from itertools import pairwise
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Optional
import weakref

from ..cardhit import card_hit
from ..runtime import RECENT_MOVE_STALL_S, Replan
from .animal_husbandry import ANIMAL_RADIUS, FLOCK_TAGS, baby, live_parent
from .items import bare
from .items import norm_dim as _norm_dim
from .lava_ledger import LAVA_BLOCKS, LAVA_CATEGORIES, ROUTE_KINDS, LavaLedger, LavaPool, is_lava_bucket_source
from .portal_frame import PORTAL_FRAME_SIZE, Frame
from .scout_breakout import ScoutBreakout
from .sightline import Cell, Point3, block_cell, block_center, eye_pos, eye_to_block_dist, point3
from .stronghold import PORTAL_SCAN_BLOCKS, discard_legacy_surface_strongholds, record_stronghold

ALL_LOG_BLOCKS: tuple[str, ...] = (
    "oak_log", "birch_log", "spruce_log", "jungle_log", "acacia_log",
    "dark_oak_log", "cherry_log", "mangrove_log", "pale_oak_log",
)


def is_tree_support(name: str) -> bool:
    """Classify a bare block name for surface landing and camp placement."""
    return name.endswith("_leaves") or name in ALL_LOG_BLOCKS


BED_BLOCKS: tuple[str, ...] = tuple(
    f"{c}_bed" for c in ("white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
                         "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black")
)
SIGN_BLOCKS: tuple[str, ...] = tuple(
    f"{wood}_{kind}"
    for wood in (*(log.removesuffix("_log") for log in ALL_LOG_BLOCKS), "bamboo", "crimson", "warped")
    for kind in ("sign", "wall_sign", "hanging_sign", "wall_hanging_sign")
)
PUMPKIN_BLOCKS = ("pumpkin", "carved_pumpkin")
CATEGORY_BLOCKS: dict[str, tuple[str, ...]] = {
    "wood": ALL_LOG_BLOCKS,
    "water": ("water",),
    "lava": ("lava", "lava_cauldron"),
    "sign": SIGN_BLOCKS,
    "pumpkin": PUMPKIN_BLOCKS,
    "iron_ore": ("iron_ore", "deepslate_iron_ore", "raw_iron_block"),
    "coal_ore": ("coal_ore", "deepslate_coal_ore"),
    "copper_ore": ("copper_ore", "deepslate_copper_ore", "raw_copper_block"),
    "lapis_ore": ("lapis_ore", "deepslate_lapis_ore"),
    "gold_ore": ("gold_ore", "deepslate_gold_ore", "nether_gold_ore", "raw_gold_block"),
    "redstone_ore": ("redstone_ore", "deepslate_redstone_ore"),
    "diamond_ore": ("diamond_ore", "deepslate_diamond_ore"),
    "emerald_ore": ("emerald_ore", "deepslate_emerald_ore"),
    "quartz_ore": ("nether_quartz_ore",),
    "ancient_debris": ("ancient_debris",),
    "obsidian": ("obsidian", "crying_obsidian"),
    "station": (
        "crafting_table", "furnace", "blast_furnace", "smoker", "enchanting_table",
        "anvil", "chipped_anvil", "damaged_anvil",
        "smithing_table", "jukebox", "note_block", "crafter", "beacon",
        "brewing_stand", "stonecutter", "chest", "trapped_chest", "barrel", "ender_chest",
        "campfire", "soul_campfire", "respawn_anchor", "bell", "grindstone", "loom",
        "cartography_table", "fletching_table", "composter", "lectern",
        *BED_BLOCKS,
    ),
}
PALE_GARDEN_DENSE_FINGERPRINTS = ("pale_oak_log", "pale_moss_block")
_TRIAL_CHAMBER_COPPER_BULB = "waxed_oxidized_copper_bulb"
_TRIAL_CHAMBER_TUFF = "chiseled_tuff_bricks"
_BEE_NEST_BLOCKS = ("bee_nest", "beehive")
STRUCTURE_FINGERPRINTS: dict[str, tuple[str, ...]] = {
    "village": ("hay_block", "bell", "composter", "lectern", "blast_furnace", "smoker", "smithing_table", "grindstone"),
    "stronghold": PORTAL_SCAN_BLOCKS,
    "ruined_portal": ("crying_obsidian", "gold_block"),
    "bee_nest": _BEE_NEST_BLOCKS,
    "trial_chambers": ("trial_spawner", "vault", _TRIAL_CHAMBER_COPPER_BULB, _TRIAL_CHAMBER_TUFF),
    "deep_dark": ("sculk_catalyst", "sculk_shrieker"),
    "archaeology": ("suspicious_sand", "suspicious_gravel"),
    "powder_snow": ("powder_snow",),
    "nether_fortress": ("nether_bricks", "nether_brick_fence", "nether_brick_stairs", "nether_wart"),
    "bastion_remnant": ("polished_blackstone_bricks", "gilded_blackstone", "cracked_polished_blackstone_bricks", "chiseled_polished_blackstone"),
    "end_city": ("purpur_block", "purpur_pillar", "end_stone_bricks"),
    "lush_caves": ("moss_block", "azalea", "flowering_azalea", "glow_berries", "cave_vines", "spore_blossom"),
    "amethyst_geode": ("amethyst_block", "budding_amethyst", "calcite"),
    "pale_garden": (*PALE_GARDEN_DENSE_FINGERPRINTS, "creaking_heart"),
    "pillager_outpost": ("white_banner", "white_wall_banner"),
    "dried_ghast": ("dried_ghast",),
    "swamp": ("lily_pad", "blue_orchid"),
    "mangrove_swamp": ("mangrove_log", "mangrove_roots", "muddy_mangrove_roots", "mangrove_propagule"),
    "cold_biome": ("packed_ice", "blue_ice", "snow_block"),
    "trial_vault_ominous": ("vault", "trial_spawner", _TRIAL_CHAMBER_TUFF),
}
_STRUCTURE_DIMENSIONS: dict[str, tuple[str, ...]] = {
    "ruined_portal": ("overworld", "the_nether"),
    "nether_fortress": ("the_nether",),
    "bastion_remnant": ("the_nether",),
    "dried_ghast": ("the_nether",),
    "end_city": ("the_end",),
}
BIOME_BLOCK_FINGERPRINTS: dict[str, tuple[str, ...]] = {
    "savanna": ("acacia_log",),
    "badlands": ("terracotta", "red_sand"),
    "jungle": ("jungle_log", "bamboo", "cocoa"),
    "warm_ocean_ruins": ("suspicious_sand",),
    "desert": ("cactus", "chiseled_sandstone"),
    "taiga": ("spruce_log", "podzol", "sweet_berry_bush"),
    "cherry_grove": ("cherry_log",),
    "sunflower_plains": ("sunflower",),
    "snowy_plains": ("snow_block",),
    "ice_spikes": ("packed_ice", "blue_ice"),
    "dark_forest": ("dark_oak_log",),
    "birch_forest": ("birch_log",),
}
_RADAR_EXPLORATION_TAGS = frozenset(BIOME_BLOCK_FINGERPRINTS) | {
    "village", "ruined_portal", "pillager_outpost", "bee_nest", "stronghold",
    "trial_chambers", "nether_fortress", "bastion_remnant", "end_city",
    "lush_caves", "pale_garden", "swamp", "mangrove_swamp", "cold_biome",
}
ENTITY_LANDMARK_TAGS: dict[str, tuple[str, ...]] = {
    "villager": ("village",),
    "iron_golem": ("village",),
    "pillager": ("pillager_outpost",),
    "allay": ("pillager_outpost",),
    "breeze": ("trial_chambers",),
    "blaze": ("nether_fortress",),
    "wither_skeleton": ("nether_fortress",),
    "piglin_brute": ("bastion_remnant",),
    "shulker": ("end_city",),
    "axolotl": ("lush_caves",),
    "armadillo": ("savanna",),
    "wolf": ("wolf",),
    "parrot": ("jungle",),
    "goat": ("goat",),
    "tadpole": ("swamp",),
    "frog": ("swamp",),
    "sheep": ("sheep_flock",),
}
SCULK_LANDMARKS = {
    "sculk_sensor": "sculk_sensor",
    "calibrated_sculk_sensor": "sculk_sensor",
    "sculk_catalyst": "sculk_catalyst",
    "sculk_shrieker": "sculk_shrieker",
}
_EXACT_SCULK_LANDMARKS = frozenset(SCULK_LANDMARKS.values())
# 下界回程路标与门核验记录按精确格登记：8 格合并会把整条返程路标压成一个点。
_EXACT_MEMORY_LANDMARKS = frozenset({"nether_trail", "portal_verified"})
_PASSIVE_BLOCK_LANDMARKS = {
    "bee_nest": "bee_nest",
    "beehive": "bee_nest",
    **dict.fromkeys(STRUCTURE_FINGERPRINTS["ruined_portal"], "ruined_portal"),
    "cobweb": "mineshaft",
    "rail": "mineshaft",
    **SCULK_LANDMARKS,
}
_LAVA_LANDMARKS = ("lava_source", "surface_lava", "lava")
# A cast recheck says this one anchor is not castable now, not that the pool is gone.
_CAST_ANCHOR = "cast_anchor"
CAST_ANCHOR_COOLDOWN_S = 1200.0
_PASSIVE_RESOURCE_CATEGORIES = {
    "hay_block": "structure",
    **dict.fromkeys(PUMPKIN_BLOCKS, "pumpkin"),
    "sugar_cane": "sugar_cane",
    "bookshelf": "bookshelf",
    "crying_obsidian": "obsidian",
    "water": "water",
}
_WATER_UNDERGROUND_Y = 50
_WATER_PER_CHUNK_LAYER = 2
_WATER_FAILURE_LIMIT = 3
_WATER_ACCESS = ("surface", "mine", "local")


def _water_cluster(cell: Cell) -> tuple[int, int, int, bool]:
    x, y, z = cell
    return x // 8, y // 8, z // 8, y < _WATER_UNDERGROUND_Y


def _water_chunk_layer(cluster: tuple[int, int, int, bool]) -> tuple[int, int, bool]:
    x, _, z, deep = cluster
    return x // 2, z // 2, deep


def _water_kind(cells: Collection[Cell], *, underground: bool) -> str:
    if underground:
        return "aquifer" if len(cells) >= 4 else "groundwater"
    if len(cells) >= 24:
        return "sea"
    if len(cells) >= 4:
        x, _, z = zip(*cells)
        width, depth = max(x) - min(x), max(z) - min(z)
        if max(width, depth) >= 2 * (1 + min(width, depth)):
            return "river"
    return "lake"


_PASSIVE_STATIONS = frozenset({
    "crafting_table", "furnace", "blast_furnace", "enchanting_table", "brewing_stand", "lodestone", "stonecutter",
})
_PASSIVE_ENTITY_LANDMARKS = {"armadillo": ENTITY_LANDMARK_TAGS["armadillo"][0], "bee": "bee_sighting"}
_PASSIVE_BIOMES = frozenset({
    "badlands", "wooded_badlands", "eroded_badlands",
    "savanna", "savanna_plateau", "windswept_savanna",
})

VALID_STATUSES: tuple[str, ...] = ("untested", "reachable", "unreachable", "protected", "depleted")
_STALL_COOLDOWNS_S = (120.0, 300.0, 900.0)
SPIRAL_RING_RADII: tuple[int, ...] = (48, 96, 160, 240, 320)
BARREN_MIGRATION_RANGE = 400
_BARREN_AREA_RADIUS_SQ = 96 ** 2
_BARREN_AREA_LIMIT = 32
_BARREN_PREDICATES = frozenset({"exposed_log", "food_source", "wood_across_water"})
_SURVEY_SPIRAL_ESCAPE_DIST = 32.0
_SURVEY_SPIRAL_INITIAL_COOLDOWN_S = 120.0
_SURVEY_SPIRAL_MAX_COOLDOWN_S = 240.0
_BIOME_DWELL_S = 5.0
_BIOME_MAX_SAMPLE_GAP_S = 2.0
_BIOME_ENTITY_RADIUS = 96.0

_BLOCK_TO_CATEGORY: dict[str, str] = {b: c for c, bs in CATEGORY_BLOCKS.items() for b in bs}
_CATEGORY_LABELS: dict[str, str] = {
    "wood": "原木", "water": "水源", "lava": "熔岩", "coal_ore": "煤矿",
    "copper_ore": "铜矿", "iron_ore": "铁矿", "lapis_ore": "青金石矿",
    "gold_ore": "金矿", "redstone_ore": "红石矿", "diamond_ore": "钻石矿",
    "emerald_ore": "绿宝石矿", "quartz_ore": "下界石英矿", "ancient_debris": "远古残骸",
    "obsidian": "黑曜石", "station": "工作站", "structure": "结构",
}
_STATUS_LABELS: dict[str, str] = {"untested": "未探测", "reachable": "已确认可达", "unreachable": "可重探"}
_FALLBACK_CAT = "_pos"
_CAMP_STATIONS: tuple[str, ...] = ("chest", "bed", "furnace", "crafting_table")
_EDIBLE_RECOVERY_FOODS: frozenset[str] = frozenset({
    "cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken",
    "cooked_rabbit", "cooked_cod", "cooked_salmon", "bread", "baked_potato",
    "golden_carrot", "golden_apple", "enchanted_golden_apple", "apple",
    "carrot", "melon_slice", "sweet_berries", "glow_berries", "pumpkin_pie",
    "cookie", "beetroot", "beetroot_soup", "mushroom_stew", "rabbit_stew",
    "honey_bottle", "dried_kelp", "beef", "porkchop", "mutton", "chicken",
    "cod", "salmon",
})
_UNRECOVERABLE_DEATH_CAUSE_KEYWORDS: tuple[str, ...] = (
    "lava", "void", "out_of_world", "out of the world", "in_fire", "on_fire", "magma",
    "burned to death", "burnt to death", "in flames", "into a fire", "into fire", "on fire",
    "burned to a crisp", "burnt to a crisp",
)
_CORPSE_VALUABLE_ITEMS: frozenset[str] = frozenset({
    "obsidian", "shield", "flint_and_steel", "lava_bucket", "water_bucket",
    "bucket", "enchanting_table", "bow", "crossbow", "ender_pearl", "blaze_rod",
})
CORPSE_LOAD_RADIUS = 128.0
CORPSE_DESPAWN_S = 300.0
_DEATH_LEDGER_LIMIT = 8


def ledger_dimension(state: Any, dimension: str | None) -> str:
    """Ore and station keys lowercase the override or observed dimension, without folding aliases."""
    if not dimension:
        snapshot = getattr(state, "snapshot", None)
        st = snapshot() if callable(snapshot) else None
        if not isinstance(st, Mapping):
            st = getattr(state, "st", None)
        dimension = st.get("dimension") if isinstance(st, Mapping) else None
    key = _norm_dim(dimension).lower()
    if key != dimension:
        card_hit("C-885", "矿点与工作站台账共用原始维度键归一化")
    return key


def _finite_float(value: Any) -> Optional[float]:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _parse_cell(value: Any) -> Optional[Cell]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        return None
    return (int(value[0]), int(value[1]), int(value[2]))


def _horizontal_dist_sq(a: Cell, b: Cell) -> int:
    return (a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2


def _respawn_bed_record(pos: Any, foot: Any, bed: Any, dim: str, bound_at: Any) -> dict[str, Any] | None:
    head_cell, foot_cell = _parse_cell(pos), _parse_cell(foot)
    name, timestamp = bare(bed), _finite_float(bound_at)
    if (head_cell is None or foot_cell is None or name not in BED_BLOCKS
            or timestamp is None or timestamp < 0 or head_cell[1] != foot_cell[1]
            or abs(head_cell[0] - foot_cell[0]) + abs(head_cell[2] - foot_cell[2]) != 1):
        return None
    return {"pos": head_cell, "foot": foot_cell, "bed": name, "dimension": dim, "bound_at": timestamp}


def _parse_pair2(value: Any) -> Optional[tuple[int, int]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        return None
    return (int(value[0]), int(value[1]))


def _parse_home_room(entry: Any, door: Any, forward: Any, route: Any) -> dict[str, Any] | None:
    top, threshold, facing = _parse_cell(entry), _parse_cell(door), _parse_pair2(forward)
    if (top is None or threshold is None or facing is None or sum(map(abs, facing)) != 1
            or not 1 <= top[1] - threshold[1] <= 12 or not isinstance(route, (list, tuple))):
        return None
    if route:
        anchor = threshold[0] - facing[0], threshold[1], threshold[2] - facing[1]
        cells = _parse_shaft_route(route, top)
        if cells is None or cells[-1] != anchor or len(set(cells)) != len(cells) or any(
            abs(a[0] - b[0]) + abs(a[2] - b[2]) != 1 or a[1] - b[1] not in (0, 1) for a, b in pairwise(cells)
        ):
            return None
    else:
        cells = ()
    return {"entry": list(top), "door": list(threshold), "forward": list(facing),
            "route": [list(cell) for cell in cells]}


def _copy_home_room(home: Mapping[str, Any]) -> dict[str, Any]:
    return {"entry": list(home["entry"]), "door": list(home["door"]), "forward": list(home["forward"]),
            "route": [list(cell) for cell in home["route"]]}


def _extract_xz(pos: Any) -> tuple[float, float]:
    if not isinstance(pos, Sequence) or isinstance(pos, (str, bytes, bytearray)) or len(pos) not in (2, 3):
        raise ValueError(f"非法平面坐标: {pos!r}")
    x = _finite_float(pos[0])
    z = _finite_float(pos[-1])
    if x is None or z is None:
        raise ValueError(f"非法平面坐标: {pos!r}")
    return (x, z)


def _normalize_stored_items(items: Optional[Mapping[str, Any]]) -> dict[str, int]:
    if not isinstance(items, Mapping):
        return {}
    out: dict[str, int] = {}
    for raw_name, raw_count in items.items():
        if not isinstance(raw_name, str):
            continue
        name = bare(raw_name).strip().lower()
        if not name:
            continue
        if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count > 0:
            out[name] = out.get(name, 0) + int(raw_count)
    return out


def _validate_strict_items(items: Any) -> Optional[dict[str, int]]:
    if not isinstance(items, Mapping):
        return None
    out: dict[str, int] = {}
    for raw_name, raw_count in items.items():
        if not isinstance(raw_name, str):
            return None
        name = bare(raw_name).strip().lower()
        if not name:
            return None
        if not isinstance(raw_count, int) or isinstance(raw_count, bool) or raw_count <= 0:
            return None
        out[name] = out.get(name, 0) + int(raw_count)
    return out


@dataclass(frozen=True, slots=True)
class _ChestStock:
    cells: tuple[Cell, ...]
    role: str
    items: dict[str, int]
    items_known: bool = False
    updated_at: float = 0.0  # Wall clock, stable across checkpoints.
    source: str = "observed"
    stand: Cell | None = None
    underground: bool | None = None
    mine_entry: Cell | None = None
    sealed_shelter: bool = False
    invalid_reason: str = ""
    placed_at: float | None = None  # Session monotonic clock for the field placement cooldown.

    def describe(self, dim: str, distance: float | None = None) -> dict[str, Any]:
        return {
            "pos": list(self.cells[0]), "cells": [list(cell) for cell in self.cells],
            "dimension": dim, "role": self.role, "items": self.items.copy(), "items_known": self.items_known,
            "updated_at": self.updated_at, "source": self.source, "distance": distance,
            "stand": list(self.stand) if self.stand is not None else None, "underground": self.underground,
            "mine_entry": list(self.mine_entry) if self.mine_entry is not None else None,
            "sealed_shelter": self.sealed_shelter, "valid": not self.invalid_reason,
            "invalid_reason": self.invalid_reason,
        }

    @classmethod
    def from_checkpoint(cls, row: Mapping[str, Any], wall: float, now: float) -> _ChestStock:
        cells = tuple(_parse_cell(cell) for cell in row["cells"])
        items = _validate_strict_items(row["items"])
        stamp = _finite_float(row["updated_at"])
        placed = _finite_float(row.get("placed_at_wall"))
        if (not 1 <= len(cells) <= 2 or None in cells or tuple(sorted(set(cells))) != cells
                or cells[0] != _parse_cell(row["pos"]) or (len(cells) == 2 and not _chest_adjacent(*cells))
                or items is None or stamp is None or not isinstance(row["role"], str) or not row["role"]
                or row["source"] not in ("deposit", "withdraw", "observed")
                or type(row["items_known"]) is not bool or type(row["sealed_shelter"]) is not bool
                or (row["underground"] is not None and type(row["underground"]) is not bool)
                or not isinstance(row["invalid_reason"], str) or row["valid"] is not (not row["invalid_reason"])):
            raise ValueError("invalid chest ledger row")
        stand, entry = (_parse_cell(row[k]) for k in ("stand", "mine_entry"))
        if (row["stand"] is not None and stand is None) or (row["mine_entry"] is not None and entry is None):
            raise ValueError("invalid chest access location")
        return cls(cells, row["role"], items, row["items_known"], stamp, row["source"], stand, row["underground"],
                   entry, row["sealed_shelter"], row["invalid_reason"],
                   now - max(0.0, wall - placed) if placed is not None else None)


def _chest_adjacent(a: Cell, b: Cell) -> bool:
    return a[1] == b[1] and abs(a[0] - b[0]) + abs(a[2] - b[2]) == 1


def _camp_chest_snapshots(camp: Mapping[str, Any]):
    chests = camp["chests"] or ({"kit": camp["chest"]} if camp["chest"] else {})
    only_cell = len({tuple(pos) for pos in chests.values()}) == 1
    buckets = camp["chest_items"]
    for role, pos in chests.items():
        yield role, tuple(pos), buckets.get(role, camp["stored_items"] if only_cell and not buckets else None)


_CAMP_CHEST_ROLES: tuple[str, ...] = ("kit", "vault", "bulk")
_CAMP_OVERFLOW_PREFIX = "overflow_"


def _is_camp_chest_role(role: Optional[str]) -> bool:
    if role in _CAMP_CHEST_ROLES:
        return True
    return bool(role and role.startswith(_CAMP_OVERFLOW_PREFIX)
                and role.removeprefix(_CAMP_OVERFLOW_PREFIX).isdecimal())


def _camp_primary_chest(camp: Mapping[str, Any]) -> list[int] | None:
    return camp["chests"].get("kit") or camp["chest"]


def _camp_role_cell(camp: Mapping[str, Any], role: str | None) -> list[int] | None:
    chests = camp["chests"]
    if not chests and role == "kit":
        return camp["chest"]
    return chests.get(role)


def _subtract_stored_items(stock: dict[str, int], removed: Mapping[str, int]) -> None:
    for name, count in removed.items():
        if (remaining := stock.get(name, 0) - count) > 0:
            stock[name] = remaining
        else:
            stock.pop(name, None)


def _clear_replaced_restart_kit(camp: dict[str, Any], previous: Mapping[str, Any]) -> None:
    kit = camp.pop("restart_kit")
    cell, tagged = kit["cell"], kit["items"]
    removed: dict[str, int] = {}
    for role in tuple(camp["chest_items"]):
        if _camp_role_cell(previous, role) != cell:
            continue
        if _camp_role_cell(camp, role) == cell:
            stock = camp["chest_items"][role]
            deduction = {name: min(count, stock[name]) for name, count in tagged.items() if name in stock}
            _subtract_stored_items(stock, deduction)
        else:
            # The new box has not been read; this role's old snapshot cannot follow it.
            deduction = camp["chest_items"].pop(role)
        for name, count in deduction.items():
            removed[name] = removed.get(name, 0) + count
    # Legacy saves may have only an aggregate snapshot, not a per-role one.
    for name, count in tagged.items():
        removed[name] = max(count, removed.get(name, 0))
    _subtract_stored_items(camp["stored_items"], removed)


def _new_camp(pos: Cell) -> dict[str, Any]:
    return {
        "pos": list(pos),
        "chest": None,
        "bed": None,
        "furnace": None,
        "crafting_table": None,
        "stored_items": {},
        "shelter_tier": 0,
        "chests": {},
        "chest_items": {},
        "mine_entry": None,
        "kit_depleted": False,
    }


def _copy_camp(camp: Mapping[str, Any]) -> dict[str, Any]:
    chests_raw = camp.get("chests") if isinstance(camp.get("chests"), Mapping) else {}
    chests = {
        str(role): list(pos)
        for role, pos in chests_raw.items()
        if _is_camp_chest_role(str(role)) and pos is not None
    }
    chest_items_raw = camp.get("chest_items") if isinstance(camp.get("chest_items"), Mapping) else {}
    chest_items = {
        str(role): dict(items)
        for role, items in chest_items_raw.items()
        if _is_camp_chest_role(str(role)) and isinstance(items, Mapping)
    }
    copied = {
        "pos": list(camp["pos"]),
        "chest": list(camp["chest"]) if camp.get("chest") is not None else None,
        "bed": list(camp["bed"]) if camp.get("bed") is not None else None,
        "furnace": list(camp["furnace"]) if camp.get("furnace") is not None else None,
        "crafting_table": list(camp["crafting_table"]) if camp.get("crafting_table") is not None else None,
        "stored_items": dict(camp.get("stored_items", {})),
        "shelter_tier": int(camp.get("shelter_tier", 0) or 0),
        "chests": chests,
        "chest_items": chest_items,
        "mine_entry": list(camp["mine_entry"]) if camp.get("mine_entry") is not None else None,
        "kit_depleted": bool(camp.get("kit_depleted", False)),
    }
    if (home := camp.get("home_room")) is not None:
        copied["home_room"] = _copy_home_room(home)
    if (kit := camp.get("restart_kit")) is not None:
        copied["restart_kit"] = {
            "cell": list(kit["cell"]),
            "items": dict(kit["items"]),
            "stocked_at": kit["stocked_at"],
        }
    return copied


def _copy_death(death: Mapping[str, Any]) -> dict[str, Any]:
    copied = {**death, "pos": list(death["pos"]), "lost_items": dict(death["lost_items"]),
              "recovered_items": dict(death["recovered_items"])}
    if route := death.get("mine_route"):
        copied["mine_route"] = [list(cell) for cell in route]
    return copied


def corpse_loaded(pos: Point3, death_pos: Sequence[float]) -> bool:
    # Simulation distance is horizontal; height does not unload a chunk.
    return math.hypot(pos[0] - death_pos[0], pos[2] - death_pos[2]) <= CORPSE_LOAD_RADIUS


def corpse_rejection(death, pos, now, max_dist):
    if death["status"] != "pending":
        return death["status"]
    cause = death["cause"]
    if cause == "fire" or any(kw in cause for kw in _UNRECOVERABLE_DEATH_CAUSE_KEYWORDS):
        return "unrecoverable_cause"
    if not death["lost_items"]:
        return "no_valuable_items"
    if now < death.get("recovery_retry_at", 0):
        return "recovery_deferred"
    if math.dist(pos, death["pos"]) > max_dist:
        return "too_far"
    return ""


_CARDINAL_HEADINGS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _require_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"非法{label}: {value!r}")
    return int(value)


def _parse_heading(value: Any) -> Optional[list[int]]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        return None
    dx, dz = int(value[0]), int(value[1])
    return [dx, dz] if (dx, dz) in _CARDINAL_HEADINGS else None


def _parse_shaft_route(value: Sequence[Any], entry: Cell) -> tuple[Cell, ...] | None:
    cells: list[Cell] = []
    for item in value:
        cell = _parse_cell(item)
        if cell is None:
            return None
        cells.append(cell)
    return tuple(cells) if len(cells) > 1 and cells[0] == entry else None


def _parse_death_entry(row: Any) -> dict[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    cell = _parse_cell(row.get("pos"))
    cause = row.get("cause", "")
    items = _validate_strict_items(row.get("lost_items", {}))
    recorded_at = _finite_float(row.get("recorded_at"))
    loaded_s = _finite_float(row.get("loaded_s", 0))
    death_id = row.get("id", 1)
    status = row.get("status", "pending")
    recovered = _validate_strict_items(row.get("recovered_items", {}))
    if (cell is None or not isinstance(cause, str) or items is None or recorded_at is None
            or type(death_id) is not int or death_id < 1 or recovered is None
            or loaded_s is None or not 0 <= loaded_s <= CORPSE_DESPAWN_S
            or status not in ("pending", "recovered", "expired", "abandoned")
            or (status == "expired") != (loaded_s == CORPSE_DESPAWN_S)):
        return None
    lost_items = {name: count for name, count in items.items() if _is_valuable_lost_item(name)}
    lost_pickaxe = row.get("lost_pickaxe", any(name.endswith("_pickaxe") for name in items))
    if (type(lost_pickaxe) is not bool or any(n > lost_items.get(k, 0) for k, n in recovered.items())
            or (status == "recovered") != (bool(lost_items) and recovered == lost_items)):
        return None
    entry = {"id": death_id, "pos": cell, "cause": cause.strip().lower(), "lost_items": lost_items,
             "lost_pickaxe": lost_pickaxe, "recorded_at": recorded_at, "loaded_s": loaded_s,
             "status": status, "recovered_items": recovered}
    if "mine_route" in row:
        cells = row["mine_route"]
        route = _parse_shaft_route(cells, _parse_cell(cells[0])) if isinstance(cells, list) and cells else None
        if route is None or route[-1] != cell:
            return None
        entry["mine_route"] = route
    if "deferred_reason" in row:
        if not isinstance(row["deferred_reason"], str):
            return None
        entry["deferred_reason"] = row["deferred_reason"]
    if "recovery_retry_at" in row:
        if (retry_at := _finite_float(row["recovery_retry_at"])) is None:
            return None
        entry["recovery_retry_at"] = retry_at
    for key in ("respawn_at", "pickup_s", "pickup_dist"):
        if key in row:
            value = _finite_float(row[key])
            if value is None or value < 0:
                return None
            entry[key] = value
    return entry


def _parse_diamond_spine(value: Sequence[Any], bottom: Cell) -> tuple[Cell, ...] | None:
    route = _parse_shaft_route(value, bottom)
    if (route is None or len(set(route)) != len(route)
            or any(y != by or abs(x - bx) + abs(z - bz) != 1
                   for (x, y, z), (bx, by, bz) in zip(route, route[1:]))):
        return None
    return route


def _copy_shaft(shaft: Mapping[str, Any]) -> dict[str, Any]:
    raw_bi = shaft.get("branch_index")
    branch_index = {str(k): int(v) for k, v in raw_bi.items()} if isinstance(raw_bi, Mapping) else {}
    out = {
        "entry": [int(v) for v in shaft["entry"]],
        "lowest_y": int(shaft["lowest_y"]),
        "lowest_pos": [int(v) for v in shaft["lowest_pos"]],
        "heading": [int(v) for v in shaft["heading"]],
        "branch_index": branch_index,
    }
    if route := shaft.get("route"):
        out["route"] = [list(cell) for cell in route]
    if spine := shaft.get("diamond_spine"):
        out["diamond_spine"] = [list(cell) for cell in spine]
    if face := shaft.get("diamond_face"):
        out["diamond_face"] = [list(cell) for cell in face]
    return out


# A mine network keeps every walked descent/branch, not only the primary shaft.
_MINE_NETWORK_LIMIT = 8
_MINE_DIAMOND_Y = 0
_MINE_SEGMENT_STAGES = ("surface", "entry", "inside_water", "inside_lava", "inside")


def _copy_mine_segment(segment: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "entry": [int(v) for v in segment["entry"]],
        "lowest_y": int(segment["lowest_y"]),
        "lowest_pos": [int(v) for v in segment["lowest_pos"]],
        "walked_at": float(segment.get("walked_at", 0.0)),
        "diamond": bool(segment.get("diamond", int(segment["lowest_y"]) <= _MINE_DIAMOND_Y)),
        "wet": bool(segment.get("wet", False)),
        "blocked_stage": str(segment.get("blocked_stage") or ""),
        "blocked_until": float(segment.get("blocked_until", 0.0)),
    }
    if route := segment.get("route"):
        out["route"] = [list(cell) for cell in route]
    return out


def _parse_checkpoint_mine_segment(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    entry, lowest = _parse_cell(raw.get("entry")), _parse_cell(raw.get("lowest_pos"))
    lowest_y, walked_at = raw.get("lowest_y"), _finite_float(raw.get("walked_at", 0.0))
    stage = raw.get("blocked_stage", "")
    blocked_until = _finite_float(raw.get("blocked_until", 0.0))
    wet = raw.get("wet", False)
    if (entry is None or lowest is None or type(lowest_y) is not int or walked_at is None
            or stage not in ("", *_MINE_SEGMENT_STAGES) or blocked_until is None or type(wet) is not bool):
        return None
    route: tuple[Cell, ...] = ()
    if raw.get("route") is not None:
        if (route := _parse_shaft_route(raw["route"], entry) or ()) and route[-1] != lowest:
            return None
        if not route:
            return None
    if route:
        # Trust the walked treads over a stale depth anchor.
        lowest_y = min(cell[1] for cell in route)
    return {
        "entry": entry, "lowest_y": lowest_y, "lowest_pos": lowest,
        "route": route, "walked_at": walked_at,
        "diamond": lowest_y <= _MINE_DIAMOND_Y, "wet": wet,
        "blocked_stage": stage, "blocked_until": blocked_until,
    }


def _segment_connected(segment: Mapping[str, Any], entry: Cell, route: tuple[Cell, ...]) -> bool:
    """Two walked segments belong to one mine when they share a tread or an end tread."""
    old_entry = tuple(segment["entry"])
    old_route = tuple(tuple(cell) for cell in segment.get("route") or ())
    if entry == old_entry:
        return True
    if not route or not old_route:
        return False
    if entry in old_route or old_entry in route:
        return True
    if set(route).intersection(old_route):
        return True
    return any(
        abs(a[0] - b[0]) + abs(a[2] - b[2]) <= 1 and abs(a[1] - b[1]) <= 1
        for a in (route[0], route[-1]) for b in (old_route[0], old_route[-1])
    )


def _merge_mine_segment(
    segment: Mapping[str, Any], entry: Cell, route: tuple[Cell, ...],
) -> dict[str, Any] | None:
    """Join a newly walked shaft/tunnel to a connected one; `None` means keep them apart."""
    old_entry = tuple(segment["entry"])
    old_route = tuple(tuple(cell) for cell in segment.get("route") or ())
    merged: tuple[Cell, ...]
    if not old_route:
        merged = route
    elif not route:
        merged = old_route
    elif entry == old_entry:
        merged = route if route[-1][1] <= old_route[-1][1] else old_route
    elif entry in old_route:
        # Reopened a recorded tread mid-shaft: keep the earlier shaft and the new descent.
        merged = old_route[:old_route.index(entry) + 1] + route[1:]
    elif old_entry in route and old_entry in old_route:
        # A new well broke into the old mouth from another direction: keep both descents.
        merged = route[:route.index(old_entry) + 1] + old_route[1:]
    else:
        common = set(route).intersection(old_route)
        if not common:
            return None
        join = next(cell for cell in route if cell in common)
        if int(entry[1]) >= int(old_entry[1]):
            merged = route[:route.index(join) + 1] + old_route[old_route.index(join) + 1:]
        else:
            merged = old_route[:old_route.index(join) + 1] + route[route.index(join) + 1:]
    if not merged:
        return None
    deepest = min(merged, key=lambda cell: cell[1])
    return {
        "entry": list(merged[0]),
        "lowest_y": int(min(int(segment["lowest_y"]), deepest[1])),
        "lowest_pos": list(merged[-1]),
        "route": merged,
        "walked_at": max(float(segment.get("walked_at", 0.0)), time.time()),
        "diamond": bool(int(segment["lowest_y"]) <= _MINE_DIAMOND_Y or deepest[1] <= _MINE_DIAMOND_Y),
        "wet": bool(segment.get("wet", False)),
        "blocked_stage": str(segment.get("blocked_stage") or ""),
        "blocked_until": float(segment.get("blocked_until", 0.0)),
    }


def _trim_mine_network(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep diamond shafts long-term; age out the rest beyond eight segments."""
    if len(segments) <= _MINE_NETWORK_LIMIT:
        return segments
    diamonds = [seg for seg in segments if seg.get("diamond")]
    others = [seg for seg in segments if not seg.get("diamond")]
    diamonds.sort(key=lambda seg: int(seg["lowest_y"]))
    others.sort(key=lambda seg: float(seg.get("walked_at", 0.0)), reverse=True)
    keep = diamonds[: _MINE_NETWORK_LIMIT] if len(diamonds) >= _MINE_NETWORK_LIMIT else [*diamonds, *others]
    keep_ids = {id(seg) for seg in keep}
    return [seg for seg in segments if id(seg) in keep_ids][:_MINE_NETWORK_LIMIT]


_DIAMOND_CAMP_STATIONS = ("crafting_table", "furnace")
_DIAMOND_CAMP_MIN_Y, _DIAMOND_CAMP_MAX_Y = -64, 0


def _camp_cells(
    value: Any, *, level: int | None = None, stair: bool = False,
) -> tuple[Cell, ...] | None:
    """Parse a unique cell chain; consecutive cells step once horizontally (optionally one down)."""
    if not isinstance(value, (list, tuple)):
        return None
    cells: list[Cell] = []
    for item in value:
        cell = _parse_cell(item)
        if cell is None:
            return None
        cells.append(cell)
    if len(set(cells)) != len(cells):
        return None
    if level is not None and any(cell[1] != level for cell in cells):
        return None
    for (x, y, z), (bx, by, bz) in zip(cells, cells[1:]):
        if abs(x - bx) + abs(z - bz) != 1 or y != by and not (stair and y - by == 1):
            return None
    return tuple(cells)


def _copy_diamond_camp(camp: Mapping[str, Any]) -> dict[str, Any]:
    entry = camp.get("shaft_entry")
    stations = camp.get("stations") if isinstance(camp.get("stations"), Mapping) else {}
    return {
        "pos": list(camp["pos"]),
        "depth": int(camp["depth"]),
        "shaft_entry": list(entry) if entry is not None else None,
        "heading": [int(v) for v in camp["heading"]],
        "route": [list(cell) for cell in camp.get("route") or ()],
        "tunnel": [list(cell) for cell in camp.get("tunnel") or ()],
        "stations": {
            str(kind): list(cell) for kind, cell in stations.items() if kind in _DIAMOND_CAMP_STATIONS
        },
        "sealed": bool(camp.get("sealed", True)),
        "created_at": float(camp.get("created_at", 0.0)),
        "updated_at": float(camp.get("updated_at", 0.0)),
    }


def _camp_station_cells(stations: Optional[Mapping[str, Any]]) -> dict[str, Cell]:
    if not isinstance(stations, Mapping):
        return {}
    cells: dict[str, Cell] = {}
    for raw_kind, raw_cell in stations.items():
        kind = str(raw_kind).strip().lower()
        cell = _parse_cell(raw_cell)
        if kind in _DIAMOND_CAMP_STATIONS and cell is not None:
            cells[kind] = cell
    return cells


def _build_diamond_camp(
    pos: Cell, *, depth: int, heading: list[int], shaft_entry: Cell | None, route: tuple[Cell, ...],
    tunnel: tuple[Cell, ...], stations: Mapping[str, Cell], sealed: bool,
    created_at: float, updated_at: float,
) -> dict[str, Any]:
    return {
        "pos": list(pos),
        "depth": int(depth),
        "shaft_entry": list(shaft_entry) if shaft_entry is not None else None,
        "heading": list(heading),
        "route": [list(cell) for cell in route],
        "tunnel": [list(cell) for cell in tunnel],
        "stations": {str(kind): list(cell) for kind, cell in stations.items()},
        "sealed": bool(sealed),
        "created_at": float(created_at),
        "updated_at": float(updated_at),
    }


def _is_recovery_kit_item(name: str) -> bool:
    b = bare(name).strip().lower()
    if not b:
        return False
    return (
        b == "shield"
        or b == "turtle_helmet"
        or b in _EDIBLE_RECOVERY_FOODS
        or any(
            len(b) > len(sfx) and b.endswith(sfx)
            for sfx in ("_pickaxe", "_sword", "_helmet", "_chestplate", "_leggings", "_boots")
        )
    )


def _is_valuable_lost_item(name: str) -> bool:
    b = bare(name).strip().lower()
    if not b:
        return False
    return b.startswith(("iron_", "diamond", "netherite_")) or b in _CORPSE_VALUABLE_ITEMS


def _origin_dist(origin: Any, cell: Cell) -> float:
    """复用 `sightline` 计算玩家/参考坐标到方块几何中心的欧氏距离。"""
    if isinstance(origin, Mapping) or hasattr(origin, "snapshot"):
        return eye_to_block_dist(origin.snapshot() if hasattr(origin, "snapshot") else origin, cell)
    return math.dist(point3(origin, label="参考坐标"), block_center(cell))


def _lava_origin(origin: Any) -> Point3 | None:
    if origin is None:
        return None
    if hasattr(origin, "snapshot"):
        origin = origin.snapshot()
    return eye_pos(origin) if isinstance(origin, Mapping) else point3(origin, label="岩浆参考坐标")


def classify_block(name: str) -> Optional[str]:
    """将方块名映射到核心资源类别（兼容 `minecraft:` 前缀与全部 `*_bed`）。"""
    b = bare(name).strip().lower()
    if not b:
        return None
    return _BLOCK_TO_CATEGORY[b] if b in _BLOCK_TO_CATEGORY else ("station" if len(b) > 4 and b.endswith("_bed") else None)


@cache
def structure_fingerprints_for(dimension: str) -> Mapping[str, tuple[str, ...]]:
    """Only fingerprints native to this dimension; unlisted tags are Overworld-only."""
    dim = _norm_dim(dimension).lower()
    if dim != dimension:
        card_hit("C-885", "世界台账的结构指纹筛选复用维度归一化")
    dim = {"nether": "the_nether", "end": "the_end"}.get(dim, dim)
    return {
        tag: blocks for tag, blocks in STRUCTURE_FINGERPRINTS.items()
        if dim in _STRUCTURE_DIMENSIONS.get(tag, ("overworld",))
    }


def structure_tags_for(names: Iterable[str], *, dimension: str | None = None) -> dict[str, list[str]]:
    """Return matching structure tags; omit dimension only for unscoped classification."""
    seen = {bare(n).strip().lower() for n in names}
    if not seen:
        return {}
    fingerprints = STRUCTURE_FINGERPRINTS if dimension is None else structure_fingerprints_for(dimension)
    return {tag: matches for tag, blocks in fingerprints.items() if (matches := [b for b in blocks if b in seen])}


def entity_landmark_tags(entity_name: str) -> tuple[str, ...]:
    """根据实体名称映射对应的规范结构/群系地标标签（单点真相源，供 survey 与 roadside 共用）。"""
    ename = bare(entity_name).strip().lower() if isinstance(entity_name, str) else ""
    if ename == "goat":
        card_hit("C-337", "山羊目击不再推断草甸")
    return ENTITY_LANDMARK_TAGS.get(ename, ()) if ename else ()


def _biome_tag_matches(alt: str, candidate: str) -> bool:
    """支持精确群系/地标名与子变种前缀/后缀匹配（如 savanna -> windswept_savanna / savanna_plateau）。"""
    c = bare(candidate).strip().lower()
    a = bare(alt).strip().lower()
    if not c or not a:
        return False
    return c == a or c.startswith(f"{a}_") or c.endswith(f"_{a}") or f"_{a}_" in c


@dataclass(frozen=True, slots=True)
class RadarDirection:
    kind: str
    pos: Cell
    direction: tuple[float, float]  # Unit vector (x, z) toward the observed block center.


@dataclass
class ShelterWork:
    """Trial-confirmed blueprint, not a usable camp."""

    center: Cell
    direction: tuple[int, int]
    confirmed: set[Cell]
    stand: Cell
    foundation_ready: bool = False


@dataclass(slots=True)
class _BarrenArea:
    evidence: dict[str, Cell]
    arrival: Cell | None = None

    @property
    def confirmed(self) -> bool:
        return len(self.evidence) == len(_BARREN_PREDICATES)


@dataclass
class ResourceEntry:
    """台账中的单格资源记录。"""

    category: str
    block: str
    pos: tuple[int, int, int]
    dimension: str
    status: str = "untested"
    error_code: str = ""
    last_dist: Optional[float] = None
    attempts: int = 0
    updated_at: float = 0.0
    tag: Optional[str] = None
    stall_streak: int = 0  # Segment-local; never serialized.
    stall_cooldown_s: float = 0.0
    water_access: str | None = None
    water_confirmed_at: float | None = None  # Epoch time, independent of route cooldown.
    ore_confirmed_at: float | None = None  # Epoch time, independent of reachability.
    cave_adjacent: bool | None = None  # Most recent observed adjacency, if known.


GoalEnvScope = tuple[str, str, str]  # server, username, dimension; checkpoint scopes the episode
_GoalEnvEvidence = frozenset[tuple[str, Cell | None]]


class GoalEnvRank(IntEnum):
    NORMAL = 0
    RETRY_LAST = 1
    BLOCKED = 2


@dataclass(frozen=True, slots=True)
class _GoalEnvMiss:
    failures: int
    retry_at: float
    kinds: tuple[str, ...]
    evidence: _GoalEnvEvidence
    legacy_parts: bool = False  # Only read from old checkpoints; no runtime writer.

    @classmethod
    def from_checkpoint(cls, row: Mapping[str, Any]) -> _GoalEnvMiss:
        failures, retry_at, kinds, parts = (row[k] for k in ("failures", "retry_at", "kinds", "parts"))
        if (type(failures) is not int or not 1 <= failures <= 3 or _finite_float(retry_at) is None
                or not isinstance(kinds, list) or not kinds or not all(isinstance(k, str) and k for k in kinds)
                or type(parts) is not bool or not isinstance(row["evidence"], list)):
            raise ValueError("invalid goal environment record")
        evidence = set()
        for key, raw_cell in row["evidence"]:
            cell = _parse_cell(raw_cell)
            if not isinstance(key, str) or (cell is None and raw_cell is not None):
                raise ValueError("invalid goal environment evidence")
            evidence.add((key, cell))
        return cls(failures, retry_at, tuple(kinds), frozenset(evidence), parts)


@cache
def _goal_env_names(kinds: tuple[str, ...]) -> tuple[frozenset[str], frozenset[str]]:
    tags = set(kinds)
    blocks = set(kinds)
    for kind in kinds:
        tags.update(entity_landmark_tags(kind))
        for tag, fingerprints in STRUCTURE_FINGERPRINTS.items():
            if kind == tag or kind in fingerprints:
                tags.add(tag)
            if kind == tag:
                blocks.update(fingerprints)
    if "resin_clump" in kinds:
        tags.add("pale_garden")
        blocks.add("creaking_heart")
    return frozenset(tags), frozenset(blocks)


def _parse_checkpoint_camp(raw: Any, dim: str) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or (pos := _parse_cell(raw.get("pos"))) is None:
        return None
    camp: dict[str, Any] = {"pos": list(pos)}
    for field in (*_CAMP_STATIONS, "mine_entry"):
        value = raw.get(field)
        cell = _parse_cell(value)
        if value is not None and cell is None:
            return None
        camp[field] = list(cell) if cell is not None else None
    items = _validate_strict_items(raw.get("stored_items", {}))
    tier, depleted = raw.get("shelter_tier", 0), raw.get("kit_depleted", False)
    if items is None or type(tier) is not int or tier not in (0, 1, 2) or type(depleted) is not bool:
        return None
    camp.update(stored_items=items, shelter_tier=tier, kit_depleted=depleted)
    chests, chest_items = raw.get("chests", {}), raw.get("chest_items", {})
    if not isinstance(chests, Mapping) or not isinstance(chest_items, Mapping):
        return None
    camp["chests"] = {}
    for role, raw_cell in chests.items():
        cell = _parse_cell(raw_cell)
        if not _is_camp_chest_role(role) or cell is None:
            return None
        camp["chests"][role] = list(cell)
    if not camp["chests"] and camp["chest"] is not None:
        camp["chests"]["kit"] = list(camp["chest"])
    camp["chest_items"] = {}
    for role, raw_items in chest_items.items():
        items = _validate_strict_items(raw_items)
        if not _is_camp_chest_role(role) or items is None:
            return None
        camp["chest_items"][role] = items
    if "restart_kit" in raw:
        kit = raw["restart_kit"]
        if dim != "overworld" or not isinstance(kit, Mapping):
            return None
        cell = _parse_cell(kit.get("cell"))
        kit_items = _validate_strict_items(kit.get("items"))
        stocked_at = _finite_float(kit.get("stocked_at"))
        if cell is None or list(cell) != _camp_primary_chest(camp) or not kit_items or stocked_at is None:
            return None
        camp["restart_kit"] = {"cell": list(cell), "items": kit_items, "stocked_at": stocked_at}
    if "home_room" in raw:
        raw_home = raw["home_room"]
        if dim != "overworld" or not isinstance(raw_home, Mapping):
            return None
        home = _parse_home_room(
            raw_home.get("entry"), raw_home.get("door"), raw_home.get("forward"), raw_home.get("route", ()),
        )
        if home is None or home["entry"] != camp["pos"]:
            return None
        camp["home_room"] = home
    return camp


def _parse_checkpoint_shaft(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    entry, lowest = _parse_cell(raw.get("entry")), _parse_cell(raw.get("lowest_pos"))
    lowest_y, heading = raw.get("lowest_y"), _parse_heading(raw.get("heading"))
    branches = raw.get("branch_index", {})
    if entry is None or lowest is None or type(lowest_y) is not int or heading is None or not isinstance(branches, Mapping):
        return None
    for level, count in branches.items():
        try:
            if str(int(level)) != level or type(count) is not int or count < 0:
                return None
        except ValueError:
            return None
    shaft: dict[str, Any] = {"entry": list(entry), "lowest_y": lowest_y, "lowest_pos": list(lowest),
                             "heading": heading, "branch_index": dict(branches)}
    # Legacy lowest_pos may be deeper than the verified staircase.
    for field, anchor, parse in (("route", entry, _parse_shaft_route), ("diamond_spine", lowest, _parse_diamond_spine)):
        if field in raw:
            trail = raw[field]
            if not isinstance(trail, list) or (route := parse(trail, anchor)) is None:
                return None
            shaft[field] = route
    if "diamond_face" in raw:
        spine = shaft.get("diamond_spine", (lowest,))
        face = raw["diamond_face"]
        if (not isinstance(face, list) or (route := _parse_diamond_spine(face, spine[-1])) is None
                or set(spine[:-1]).intersection(route)):
            return None
        shaft["diamond_face"] = route
    return shaft


def _parse_checkpoint_diamond_camp(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    pos, depth, heading = _parse_cell(raw.get("pos")), raw.get("depth"), _parse_heading(raw.get("heading"))
    if (pos is None or type(depth) is not int or depth != pos[1] or heading is None
            or not _DIAMOND_CAMP_MIN_Y <= depth <= _DIAMOND_CAMP_MAX_Y):
        return None
    entry = None
    if raw.get("shaft_entry") is not None:
        if (entry := _parse_cell(raw["shaft_entry"])) is None:
            return None
    route: tuple[Cell, ...] = ()
    if raw.get("route") is not None:
        if (route := _camp_cells(raw["route"], stair=True) or ()) and route[-1] != pos:
            return None
        if route and entry is not None and route[0] != entry:
            return None
        if route:
            entry = route[0]
    tunnel: tuple[Cell, ...] = ()
    if raw.get("tunnel") is not None:
        if (tunnel := _camp_cells(raw["tunnel"], level=pos[1]) or ()) and tunnel[0] != pos:
            return None
    stations = _camp_station_cells(raw.get("stations"))
    sealed = raw.get("sealed", True)
    created = _finite_float(raw.get("created_at", 0.0))
    updated = _finite_float(raw.get("updated_at", 0.0))
    if type(sealed) is not bool or created is None or updated is None:
        return None
    return _build_diamond_camp(
        pos, depth=depth, heading=heading, shaft_entry=entry, route=route, tunnel=tunnel,
        stations=stations, sealed=sealed, created_at=created, updated_at=updated,
    )


@dataclass(frozen=True)
class PartialPortal:
    frame: Frame
    cells: frozenset[Cell]
    stand: Cell


class WorldResourceMemo:
    """单会话世界资源台账：按 `(dimension, category, pos)` 存储并执行状态粘性与容量裁剪。"""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, max_per_bucket: int = 256,
                 unreachable_cooldown_s: float = 120.0, state_ref=None) -> None:
        if max_per_bucket < 1:
            raise ValueError("max_per_bucket 必须 >= 1")
        self._clock, self._max_per_bucket, self._default_cooldown_s = clock, int(max_per_bucket), float(unreachable_cooldown_s)
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str, Cell], ResourceEntry] = {}
        self._lava = LavaLedger()
        # Keep the segment veto even when capacity eviction drops the observation.
        self._stall_blacklist: dict[tuple[str, str, Cell], str] = {}
        # Live strike count for water banks; the persisted attempts only size the cooldown.
        self._water_strikes: dict[tuple[str, Cell], int] = {}
        self._stations: dict[tuple[str, str], list[Cell]] = {}
        self._station_meta: dict[tuple[str, str, Cell], dict[str, Any]] = {}
        self._chests: dict[tuple[str, Cell], _ChestStock] = {}
        self._state_ref = state_ref
        self._landmarks: dict[tuple[str, str], list[tuple[Cell, dict[str, Any]]]] = {}
        self._portals: dict[str, list[Cell]] = {}
        self._partial_portals: dict[str, dict[Frame, PartialPortal]] = {}
        self._nether_landings: list[dict[str, Any]] = []
        self._blocked_regions: dict[tuple[str, tuple[int, ...]], float] = {}
        self._scout_stalls: deque[tuple[float, str, Point3, int]] = deque(maxlen=32)
        self._scout_breakout: dict[str, ScoutBreakout] = {}
        self.visited_biomes: dict[str, set[str]] = {}
        self._confirmed_biomes: dict[str, set[str]] = {}
        self._biome_progress: dict[tuple[str, str], tuple[float, tuple[int, int]]] = {}
        self._last_biome_sample: tuple[tuple[str, str], float] | None = None
        self.survey_sectors_done: dict[str, set[int]] = {}
        self._camps: dict[str, dict[str, Any]] = {}
        self._barren_areas: dict[Cell, _BarrenArea] = {}
        self._active_barren_origin: Cell | None = None
        self.startup_wood_checked = False
        self.startup_wood_plan: tuple[Point3, Cell] | None = None
        self._shelter_work: dict[tuple[str, str | None, Cell], ShelterWork] = {}
        self._mine_shafts: dict[str, dict[str, Any]] = {}
        self._mine_network: dict[str, list[dict[str, Any]]] = {}
        self._diamond_camps: dict[str, dict[str, Any]] = {}
        self._mine_shelter_exit: tuple[tuple[str, int, int], Cell, tuple[Cell, ...]] | None = None
        self._death_ledger: dict[str, list[dict[str, Any]]] = {}
        self._diamond_pick_seen = False
        self._death_position: tuple[str, Point3, float] | None = None
        self._spawn_pos: dict[str, Cell] = {}
        self._respawn_beds: dict[str, dict[str, Any]] = {}
        self._visited_grid: dict[str, set[tuple[int, int]]] = {}
        self._spiral_cursor: dict[str, dict[str, int]] = {}
        self._spiral_rings_completed: dict[str, int] = {}
        self._survey_spiral_blocks: dict[str, tuple[Point3, float, float]] = {}
        # A retry of the same cursor can fail again after its spatial block is pruned.
        self._survey_spiral_failed_cursors: dict[str, tuple[int, int]] = {}
        self._void_edges: dict[str, dict[tuple[int, int], bool]] = {}  # XZ -> verified by the current survey rules
        self._objective_entities: tuple[tuple[str, int, int], float, tuple[dict, ...]] | None = None
        self._goal_env_misses: dict[tuple[GoalEnvScope, str], _GoalEnvMiss] = {}
        self.checkpoint_revision = 0  # Durable changes that need saves between goal completions.
        self.landmark_version: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._lava = LavaLedger()
            self._stall_blacklist.clear()
            self._water_strikes.clear()
            self._stations.clear()
            self._station_meta.clear()
            self._chests.clear()
            self._landmarks.clear()
            self._portals.clear()
            self._partial_portals.clear()
            self._nether_landings.clear()
            self._blocked_regions.clear()
            self._scout_stalls.clear()
            self._scout_breakout.clear()
            self.visited_biomes.clear()
            self._confirmed_biomes.clear()
            self._biome_progress.clear()
            self._last_biome_sample = None
            self.survey_sectors_done.clear()
            self._camps.clear()
            self._barren_areas.clear()
            self._active_barren_origin = None
            self.startup_wood_checked = False
            self.startup_wood_plan = None
            self._shelter_work.clear()
            self._mine_shafts.clear()
            self._mine_network.clear()
            self._diamond_camps.clear()
            self._mine_shelter_exit = None
            self._death_ledger.clear()
            self._diamond_pick_seen = False
            self._death_position = None
            self._spawn_pos.clear()
            self._respawn_beds.clear()
            self._visited_grid.clear()
            self._spiral_cursor.clear()
            self._spiral_rings_completed.clear()
            self._survey_spiral_blocks.clear()
            self._survey_spiral_failed_cursors.clear()
            self._void_edges.clear()
            self._objective_entities = None
            self._goal_env_misses.clear()
            self.checkpoint_revision += 1
            self.landmark_version = 0

    def set_spawn(self, pos: Any, *, dimension: str = "overworld", overwrite: bool = False) -> list[int]:
        """锚定指定维度的首次出生点坐标（单局默认不覆盖），供保护区外缘选址与重生测距使用。"""
        dim = _norm_dim(dimension)
        cell = block_cell(pos)
        with self._lock:
            if overwrite or dim not in self._spawn_pos:
                self._spawn_pos[dim] = cell
            return list(self._spawn_pos[dim])

    def get_spawn(self, *, dimension: str = "overworld") -> Optional[list[int]]:
        """返回指定维度已锚定的出生点坐标副本，未记录时返回 `None`。"""
        dim = _norm_dim(dimension)
        with self._lock:
            cell = self._spawn_pos.get(dim)
            return list(cell) if cell is not None else None

    @property
    def spawn_pos(self) -> Optional[list[int]]:
        """主世界已锚定的出生点坐标副本。"""
        return self.get_spawn(dimension="overworld")

    def set_respawn_bed(self, pos: Cell, foot: Cell, bed: str, *, dimension: str = "overworld") -> None:
        """Record a confirmed bed binding separately from the original spawn anchor."""
        dim = _norm_dim(dimension)
        record = _respawn_bed_record(pos, foot, bed, dim, time.time())
        if record is None:
            raise ValueError("重生床须为有效颜色的两个同高相邻方块")
        with self._lock:
            self._respawn_beds[dim] = record
            self.checkpoint_revision += 1

    def get_respawn_bed(self, *, dimension: str = "overworld") -> dict[str, Any] | None:
        """Return a copy of the last confirmed binding; callers revalidate its live geometry."""
        dim = _norm_dim(dimension)
        with self._lock:
            record = self._respawn_beds.get(dim)
            return record.copy() if record is not None else None

    def clear_respawn_bed(self, *, dimension: str = "overworld") -> None:
        with self._lock:
            if self._respawn_beds.pop(_norm_dim(dimension), None) is not None:
                self.checkpoint_revision += 1

    def is_respawn_bed_cell(self, pos: Any, *, dimension: str = "overworld") -> bool:
        """Protect only the remembered head and foot in that dimension."""
        dim = _norm_dim(dimension)
        with self._lock:
            if (record := self._respawn_beds.get(dim)) is None:
                return False
            cell = block_cell(pos)
            return cell == record["pos"] or cell == record["foot"]

    def _cooldown(self, override: Optional[float]) -> float:
        return self._default_cooldown_s if override is None else float(override)

    @staticmethod
    def _is_entry_blocked(entry: ResourceEntry, now: float, cooldown_s: float) -> bool:
        return entry.status in ("protected", "depleted") or (
            entry.status == "unreachable" and now - entry.updated_at < (entry.stall_cooldown_s or cooldown_s)
        )

    def _is_stall_blacklisted(self, dim: str, cat: str, cell: Cell) -> bool:
        return bool(self._stall_blacklist) and (
            (dim, cat, cell) in self._stall_blacklist or (dim, _FALLBACK_CAT, cell) in self._stall_blacklist
        )

    def _clear_stall_blacklist(self, dim: str, category: Optional[str], cell: Cell) -> None:
        if category is None:
            for key in [k for k in self._stall_blacklist if k[0] == dim and k[2] == cell]:
                del self._stall_blacklist[key]
        else:
            self._stall_blacklist.pop((dim, category, cell), None)
            self._stall_blacklist.pop((dim, _FALLBACK_CAT, cell), None)

    def _put(self, entry: ResourceEntry) -> ResourceEntry:
        dim, cat = entry.dimension, entry.category
        self._entries[(dim, cat, entry.pos)] = entry
        bucket = [k for k in self._entries if k[0] == dim and k[1] == cat]
        while len(bucket) > self._max_per_bucket:
            victim = min(bucket, key=lambda k: (self._entries[k].status == "protected", self._entries[k].updated_at))
            self._entries.pop(victim, None)
            bucket.remove(victim)
        return replace(entry)

    def _upsert_seen(self, category: str, block: str, cell: Cell, dim: str, dist_val: Optional[float], tag: Optional[str], status: str, drop_fb: bool) -> ResourceEntry:
        now = float(self._clock())
        prev = self._entries.get((dim, category, cell))
        used_fb = prev is None and category != _FALLBACK_CAT and (prev := self._entries.get((dim, _FALLBACK_CAT, cell))) is not None
        if status == "reachable":
            self._clear_stall_blacklist(dim, category, cell)
            if not used_fb and category != _FALLBACK_CAT:
                fallback = self._entries.get((dim, _FALLBACK_CAT, cell))
                if fallback is not None and (fallback.stall_streak or fallback.stall_cooldown_s):
                    self._entries.pop((dim, _FALLBACK_CAT, cell))
        if prev is None:
            return self._put(ResourceEntry(category, block, cell, dim, status, "", dist_val, 0, now, tag))
        next_status, next_err, next_at = status, ("" if status in ("untested", "reachable") else prev.error_code), now
        stall_streak, stall_cooldown_s = 0, 0.0
        if status == "untested":
            stall_streak = prev.stall_streak
            if self._is_entry_blocked(prev, now, self._default_cooldown_s):
                next_status, next_err, next_at = prev.status, prev.error_code, prev.updated_at
                stall_cooldown_s = prev.stall_cooldown_s
            elif prev.status == "reachable":
                next_status, next_err = "reachable", ""
        elif status == "unreachable" and prev.status == "protected":
            next_status, next_at = "protected", prev.updated_at
        saved = self._put(ResourceEntry(
            category, block or prev.block, cell, dim, next_status, next_err,
            dist_val if dist_val is not None else prev.last_dist, prev.attempts, next_at, tag if tag is not None else prev.tag,
            stall_streak=stall_streak, stall_cooldown_s=stall_cooldown_s,
            water_access=prev.water_access, water_confirmed_at=prev.water_confirmed_at,
            ore_confirmed_at=prev.ore_confirmed_at, cave_adjacent=prev.cave_adjacent,
        ))
        if used_fb and drop_fb:
            self._entries.pop((dim, _FALLBACK_CAT, cell), None)
        return saved

    def record_seen(self, category: str, block: str, pos: Any, *, dimension: str = "overworld", dist: Optional[float] = None, tag: Optional[str] = None, status: str = "untested") -> ResourceEntry:
        """记录观察到的资源方块，并按状态粘性规则合并已有条目。"""
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"非法资源类别: {category!r}")
        if status not in VALID_STATUSES:
            raise ValueError(f"非法状态 {status!r}，必须属于 {VALID_STATUSES}")
        name, cell, dim, distance = bare(block).strip(), block_cell(pos), _norm_dim(dimension), _finite_float(dist)
        with self._lock:
            prev = self._entries.get((dim, category, cell)) if category == name == "obsidian" else None
            if prev is not None and prev.status == "depleted":
                # A fresh dry survey or a new pour can recreate a previously mined block.
                del self._entries[(dim, category, cell)]
                prev = None
            saved = self._upsert_seen(category, name, cell, dim, distance, tag, status, True)
            if category == name == "obsidian" and (prev is None or prev.block != name):
                self.checkpoint_revision += 1
            if category in LAVA_CATEGORIES and name in LAVA_BLOCKS and saved.status != "protected":
                if self._lava.observe(dim, cell, name, None, self._clock(), dist=distance,
                                      legacy_source=category == "lava_source", legacy_depleted=saved.status == "depleted"):
                    self.checkpoint_revision += 1
            return saved

    def record_exposed_ore(
        self, category: str, block: str, cell: Cell, *, dimension: str = "overworld",
        cave_adjacent: bool | None = None, dist: float | None = None,
    ) -> ResourceEntry:
        """C-1259: confirm an exposed ore without changing its route state or cooldown."""
        dim, pos, name = _norm_dim(dimension), block_cell(cell), bare(block).strip()
        confirmed_at, distance = time.time(), _finite_float(dist)
        with self._lock:
            entry = self._entries.get((dim, category, pos))
            if entry is None:
                self.checkpoint_revision += 1
                return self._put(ResourceEntry(
                    category, name, pos, dim, last_dist=distance, updated_at=self._clock(),
                    ore_confirmed_at=confirmed_at, cave_adjacent=cave_adjacent,
                ))
            if (entry.ore_confirmed_at is None or entry.ore_confirmed_at // 60 != confirmed_at // 60
                    or entry.block != name or (cave_adjacent is not None and cave_adjacent != entry.cave_adjacent)):
                self.checkpoint_revision += 1
            entry.block = name
            entry.ore_confirmed_at = confirmed_at
            if cave_adjacent is not None:
                entry.cave_adjacent = cave_adjacent
            if distance is not None:
                entry.last_dist = distance
            return replace(entry)

    def _water_entries(self, dim: str):
        return (e for (d, cat, _), e in self._entries.items()
                if d == dim and cat == "water" and e.water_confirmed_at is not None)

    def record_water_scan(self, rows: Iterable[tuple[Any, Any, Any]], *, dimension: str) -> int:
        """Record one source per 8³ cluster; a scan does not prove a route."""
        dim = _norm_dim(dimension)
        groups: dict[tuple[int, int, int, bool], dict[Cell, float | None]] = {}
        for pos, props, dist in rows:
            if is_water_bucket_source("water", props) and (cell := _parse_cell(pos)) is not None:
                groups.setdefault(_water_cluster(cell), {})[cell] = _finite_float(dist)
        if not groups:
            return 0
        now = time.time()
        recorded = 0
        with self._lock:
            clusters = {_water_cluster(e.pos): e for e in self._water_entries(dim)}
            counts: dict[tuple[int, int, bool], int] = {}
            for cluster in clusters:
                chunk = _water_chunk_layer(cluster)
                counts[chunk] = counts.get(chunk, 0) + 1
            for cluster, cells in groups.items():
                entry = clusters.get(cluster)
                deep = cluster[-1] or (entry is not None and entry.water_access == "mine")
                kind = _water_kind(cells.keys(), underground=deep)
                if entry is not None:
                    if entry.pos not in cells or entry.status == "depleted":
                        continue  # A neighbor does not reconfirm the representative.
                    old_kind, last_seen = entry.tag, entry.water_confirmed_at
                    if kind == "sea" or old_kind in (None, "lake", "groundwater"):
                        entry.tag = kind
                    if entry.tag != old_kind or now // 60 != last_seen // 60:
                        self.checkpoint_revision += 1
                    entry.water_confirmed_at = now
                else:
                    chunk = _water_chunk_layer(cluster)
                    if counts.get(chunk, 0) >= _WATER_PER_CHUNK_LAYER:
                        continue
                    cell = next(iter(cells))
                    self._put(ResourceEntry("water", "water", cell, dim, last_dist=cells[cell],
                                            updated_at=self._clock(), tag=kind, water_confirmed_at=now))
                    counts[chunk] = counts.get(chunk, 0) + 1
                    self.checkpoint_revision += 1
                    card_hit("C-1193", f"自然静水簇入账：{kind}")
                recorded += 1
        return recorded

    def _water_cluster_entry(self, cell: Cell, dim: str) -> ResourceEntry | None:
        cluster = _water_cluster(cell)
        return next((e for e in self._water_entries(dim) if _water_cluster(e.pos) == cluster), None)

    def water_source_blocked(self, pos: Cell, *, dimension: str) -> bool:
        dim = _norm_dim(dimension)
        with self._lock:
            entry = self._water_cluster_entry(pos, dim)
            return entry is not None and (
                self._is_stall_blacklisted(dim, "water", entry.pos)
                or self._is_entry_blocked(entry, self._clock(), self._default_cooldown_s)
            )

    def confirm_water_source(self, pos: Cell, *, dimension: str = "overworld", access: str) -> None:
        """Promote the exact cell scooped, not an adjacent scan representative."""
        dim, cluster = _norm_dim(dimension), _water_cluster(pos)
        with self._lock:
            entry = self._water_cluster_entry(pos, dim)
            self._clear_stall_blacklist(dim, "water", pos)
            self._water_strikes.pop((dim, pos), None)
            if entry is not None:
                self._clear_stall_blacklist(dim, "water", entry.pos)
                self._water_strikes.pop((dim, entry.pos), None)
            if entry is None:
                chunk = _water_chunk_layer(cluster)
                peers = [e for e in self._water_entries(dim) if _water_chunk_layer(_water_cluster(e.pos)) == chunk]
                if len(peers) >= _WATER_PER_CHUNK_LAYER:
                    victim = min((e for e in peers if e.status != "depleted"),
                                 key=lambda e: (e.status == "reachable", e.water_confirmed_at), default=None)
                    if victim is None:
                        return
                    del self._entries[(dim, "water", victim.pos)]
            elif entry.pos != pos:
                del self._entries[(dim, "water", entry.pos)]
            if access == "local" and entry is not None and entry.pos == pos and entry.water_access is not None:
                access = entry.water_access
            kind = entry.tag if entry else None
            if access == "mine" and kind not in ("aquifer", "groundwater"):
                kind = "groundwater"
            self._put(ResourceEntry("water", "water", pos, dim, status="reachable",
                                    updated_at=self._clock(), tag=kind or _water_kind((pos,), underground=cluster[-1]),
                                    water_access=access, water_confirmed_at=time.time()))
            self.checkpoint_revision += 1
            card_hit("C-1193", "舀水确认自然水可达，刷新水源台账")

    def fail_water_source(self, pos: Cell, *, dimension: str = "overworld") -> None:
        """Cool a tried cluster; a route miss retires it for this session, not forever.

        A water source block is infinite, so a failed route is not evidence that the
        cluster is gone. After the third miss keep it blacklisted for this run while
        persisting a finite cooldown, so a later segment can retry the route.
        """
        dim = _norm_dim(dimension)
        with self._lock:
            entry = self._water_cluster_entry(pos, dim)
            now = self._clock()
            if entry is None or self._is_entry_blocked(entry, now, self._default_cooldown_s):
                return
            strike_key = (dim, entry.pos)
            strikes = self._water_strikes.get(strike_key, 0) + 1
            self._water_strikes[strike_key] = strikes
            entry.attempts += 1
            entry.status = "unreachable"
            entry.updated_at = now
            entry.error_code = "water_route_blocked"
            entry.stall_cooldown_s = _STALL_COOLDOWNS_S[min(strikes, len(_STALL_COOLDOWNS_S)) - 1]
            self.checkpoint_revision += 1
            if strikes >= _WATER_FAILURE_LIMIT:
                self._stall_blacklist.setdefault((dim, "water", entry.pos), entry.error_code)
                card_hit("C-1497", "水源路线三次受阻，本段淘汰该簇，下一段按有限冷却重试")
            card_hit("C-1193", "自然水源路线受阻，冷却该簇")

    def forget_seen(self, category: str, pos: Any, *, dimension: str = "overworld") -> None:
        """Remove an observation disproved by a fresh block read."""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            removed = self._entries.pop((dim, category, cell), None)
            if removed is not None and (removed.water_confirmed_at is not None or removed.ore_confirmed_at is not None):
                self.checkpoint_revision += 1
            if category in LAVA_CATEGORIES and self._lava.invalidate(dim, cell, self._clock()):
                self.checkpoint_revision += 1

    def _update_status(
        self, pos: Any, status: str, *, dimension: str, category: Optional[str], block: Optional[str] = None,
        error_code: Optional[str] = None, count_attempt: bool = True, reason: Optional[str] = None,
        cooldown_s: Optional[float] = None,
    ) -> ResourceEntry:
        dim, cell, bname = _norm_dim(dimension), block_cell(pos), bare(block).strip() if block else ""
        recent = status == "unreachable" and "unreachable_recent" in (reason, error_code)
        with self._lock:
            now = float(self._clock())
            cats = [category] if category is not None else (sorted(k[1] for k in self._entries if k[0] == dim and k[2] == cell) or [(classify_block(bname) if bname else None) or _FALLBACK_CAT])
            fb = self._entries.get((dim, _FALLBACK_CAT, cell))
            if status == "reachable":
                self._clear_stall_blacklist(dim, category, cell)
                if category is not None and category != _FALLBACK_CAT:
                    self._entries.pop((dim, _FALLBACK_CAT, cell), None)
            last_saved: Optional[ResourceEntry] = None
            for cat in cats:
                prev = self._entries.get((dim, cat, cell))
                if recent:
                    # No request was sent: don't refresh an active cooldown or count another stall.
                    entry = prev or ResourceEntry(cat, bname, cell, dim)
                    if (self._is_stall_blacklisted(dim, cat, cell)
                            or any(e is not None and self._is_entry_blocked(e, now, self._default_cooldown_s)
                                   for e in (prev, fb))):
                        last_saved = replace(entry)
                        continue
                    last_saved = self._put(replace(
                        entry, status="unreachable", error_code="unreachable_recent", updated_at=now,
                        stall_cooldown_s=RECENT_MOVE_STALL_S,
                    ))
                    card_hit("C-404", "缓存未发移动，为同路线的未冷却资源记一次短避让")
                    continue
                prot = (prev is not None and prev.status == "protected") or (fb is not None and fb.status == "protected")
                eff = "protected" if (status == "unreachable" and prot) else status
                err = "" if eff == "reachable" else (str(error_code) if error_code is not None else (prev.error_code if prev else ""))
                stall_streak, stall_cooldown_s = 0, cooldown_s or 0.0
                if eff == "unreachable" and reason in ("stalled", "stalled_early"):
                    previous = prev or fb
                    stall_streak = min((previous.stall_streak if previous else 0) + 1, len(_STALL_COOLDOWNS_S))
                    stall_cooldown_s = _STALL_COOLDOWNS_S[stall_streak - 1]
                    key = (dim, cat, cell)
                    if stall_streak == len(_STALL_COOLDOWNS_S) and key not in self._stall_blacklist:
                        self._stall_blacklist[key] = err
                        card_hit("C-381", "资源连续三次接近卡停，本段暂不再选")
                last_saved = self._put(ResourceEntry(
                    cat, bname or (prev.block if prev else ""), cell, dim, eff, err, prev.last_dist if prev else None,
                    (prev.attempts if prev else 0) + (1 if count_attempt else 0), now, prev.tag if prev else None,
                    stall_streak=stall_streak, stall_cooldown_s=stall_cooldown_s,
                    water_access=prev.water_access if prev else None,
                    water_confirmed_at=prev.water_confirmed_at if prev else None,
                    ore_confirmed_at=prev.ore_confirmed_at if prev else None,
                    cave_adjacent=prev.cave_adjacent if prev else None,
                ))
                if cat == "obsidian" and eff == "depleted" and prev is not None and prev.status != "depleted":
                    self.checkpoint_revision += 1
            assert last_saved is not None
            return last_saved

    def mark_reachable(self, pos: Any, *, dimension: str = "overworld", category: Optional[str] = None, block: Optional[str] = None) -> ResourceEntry:
        return self._update_status(pos, "reachable", dimension=dimension, category=category, block=block)

    def mark_unreachable(
        self, pos: Any, *, dimension: str = "overworld", category: Optional[str] = None, error_code: str = "",
        block: Optional[str] = None, reason: Optional[str] = None, cooldown_s: Optional[float] = None,
    ) -> ResourceEntry:
        """Mark unreachable with an optional non-stall cooldown; explicit stall reasons keep their own schedule."""
        return self._update_status(
            pos, "unreachable", dimension=dimension, category=category, block=block,
            error_code=error_code or reason or "", reason=reason,
            cooldown_s=cooldown_s,
        )

    def mark_protected(self, pos: Any, *, dimension: str = "overworld", category: Optional[str] = None, block: Optional[str] = None) -> ResourceEntry:
        return self._update_status(pos, "protected", dimension=dimension, category=category, block=block)

    def mark_depleted(self, pos: Any, *, dimension: str = "overworld", category: Optional[str] = None) -> ResourceEntry:
        return self._update_status(pos, "depleted", dimension=dimension, category=category, count_attempt=False)

    def is_blocked(
        self, pos: Any, *, dimension: str = "overworld", category: Optional[str] = None,
        unreachable_cooldown_s: Optional[float] = None, error_code: Optional[str] = None,
        repeated_unreachable_cooldown_s: Optional[float] = None,
    ) -> bool:
        """Check a cell, optionally using a longer cooldown after multiple attempts."""
        dim, cell, cd = _norm_dim(dimension), block_cell(pos), self._cooldown(unreachable_cooldown_s)
        repeat_cd = cd if repeated_unreachable_cooldown_s is None else self._cooldown(repeated_unreachable_cooldown_s)
        with self._lock:
            now = float(self._clock())
            if category is None:
                if any(d == dim and p == cell and (error_code is None or code == error_code)
                       for (d, _, p), code in self._stall_blacklist.items()):
                    return True
            elif any((code := self._stall_blacklist.get(key)) is not None and (error_code is None or code == error_code)
                     for key in ((dim, category, cell), (dim, _FALLBACK_CAT, cell))):
                return True
            entries = ([e for k, e in self._entries.items() if k[0] == dim and k[2] == cell] if category is None
                       else [e for k in ((dim, category, cell), (dim, _FALLBACK_CAT, cell)) if (e := self._entries.get(k)) is not None])
            return any(
                (error_code is None or e.error_code == error_code)
                and self._is_entry_blocked(e, now, repeat_cd if e.attempts >= 2 else cd)
                for e in entries
            )

    def _observe_lava_locked(self, dim: str, cell: Cell, name: str, properties: Any, *,
                            fresh: bool = False, sky: bool | None = None, dist: float | None = None) -> bool:
        legacy_anchor = fresh and name not in LAVA_BLOCKS and any(
            pos == cell for kind in _LAVA_LANDMARKS for pos, _ in self._landmarks.get((dim, kind), ())
        )
        changed = self._lava.observe(dim, cell, name, properties, self._clock(), fresh=fresh,
                                     sky=sky, dist=dist, legacy_anchor=legacy_anchor)
        if changed:
            self.checkpoint_revision += 1
        if fresh and changed and name not in LAVA_BLOCKS:
            self.forget_landmarks(_LAVA_LANDMARKS, {cell}, dimension=dim)
        elif sky is False:
            self.forget_landmarks(("surface_lava",), {cell}, dimension=dim)
        return changed

    def observe_lava(self, pos: Any, block: Any, *, dimension: str = "overworld",
                     fresh: bool = False, sky: bool | None = None) -> bool:
        """Ingest one existing observation; only a fresh read can invalidate or confirm a source."""
        name = bare(block.get("name") if isinstance(block, Mapping) else block).strip()
        properties = block.get("properties") if isinstance(block, Mapping) else None
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            return self._observe_lava_locked(dim, cell, name, properties, fresh=fresh,
                                             sky=sky if type(sky) is bool else None)

    def record_lava_stance(self, source: Any, stance: Any, *, dimension: str = "overworld",
                           sky: bool | None = None, route_kind: str | None = None, route: Iterable[Cell] = ()) -> None:
        """Remember the caller's already verified footing and route; neither authorizes movement."""
        if route_kind is not None and route_kind not in ROUTE_KINDS:
            raise ValueError(f"非法岩浆路线: {route_kind!r}")
        dim, source_cell, stance_cell = _norm_dim(dimension), block_cell(source), block_cell(stance)
        cells = tuple(block_cell(p) for p in route)
        with self._lock:
            if self._lava.stance(dim, source_cell, stance_cell, route_kind, cells,
                                 sky if type(sky) is bool else None, self._clock()):
                self.checkpoint_revision += 1
            if sky is False:
                self.forget_landmarks(("surface_lava",), {source_cell}, dimension=dim)

    def record_lava_success(self, source: Any, *, dimension: str = "overworld") -> None:
        dim, cell = _norm_dim(dimension), block_cell(source)
        with self._lock:
            self._lava.success(dim, cell, self._clock())
            self.checkpoint_revision += 1

    def record_lava_failure(self, source: Any, *, dimension: str = "overworld") -> None:
        dim, cell = _norm_dim(dimension), block_cell(source)
        with self._lock:
            if self._lava.failure(dim, cell, self._clock(), self._default_cooldown_s):
                self.checkpoint_revision += 1

    def cool_lava_source(self, pos: Any, *, dimension: str = "overworld", cooldown_s: float) -> None:
        """A bucket approach miss says nothing about the other cells in a lava pool."""
        self.mark_unreachable(pos, dimension=dimension, category="landmark",
                              error_code="no_safe_lava_access", cooldown_s=cooldown_s)

    def _lava_source_cooling(self, dim: str, cell: Cell, now: float) -> bool:
        entry = self._entries.get((dim, "landmark", cell))
        return (entry is not None and entry.error_code in ("no_safe_lava_access", "route_blocked")
                and self._is_entry_blocked(entry, now, self._default_cooldown_s))

    def lava_cooling(self, pos: Any, *, dimension: str = "overworld") -> bool:
        """Whether this exact source or its pool is cooling, not whether it is depleted."""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            now = self._clock()
            return self._lava_source_cooling(dim, cell, now) or self._lava.cooling(dim, cell, now)

    def cool_cast_anchor(self, pos: Any, *, dimension: str = "overworld", reason: str = "") -> None:
        """An in-world cast recheck failed here; keep other cells of the pool eligible.

        A new lava cell is a different anchor and a fresh confirmation of another source is
        unaffected, so exploration still lifts the whole pool out of the cast slump.
        """
        dim, cell = _norm_dim(dimension), block_cell(pos)
        self.mark_unreachable(cell, dimension=dim, category=_CAST_ANCHOR,
                              error_code="cast_source_unavailable", cooldown_s=CAST_ANCHOR_COOLDOWN_S)
        card_hit("C-1507", f"浇铸复查失败，锚点冷却 {CAST_ANCHOR_COOLDOWN_S / 60:g} 分钟：{reason}")

    def cast_anchor_cooling(self, pos: Any, *, dimension: str = "overworld") -> bool:
        """Only cast dispatch consults this; bucket scooping and landmark travel keep their own ledgers."""
        return self.is_blocked(pos, dimension=dimension, category=_CAST_ANCHOR,
                               error_code="cast_source_unavailable")

    def lava_pools(self, *, dimension: str = "overworld", origin: Any = None,
                   include_unavailable: bool = False) -> list[LavaPool]:
        dim, reference = _norm_dim(dimension), _lava_origin(origin)
        with self._lock:
            return self._lava.snapshots(dim, self._clock(), reference, include_unavailable)

    def _lava_route_blocked(self, dim: str, cell: Cell, now: float, cd: float) -> bool:
        # Route failures live in resources, separately from the observed pool cells.
        for category, reason in (("landmark", "no_safe_lava_access"), ("lava_expedition", "deep_lava_route_miss")):
            entry = self._entries.get((dim, category, cell))
            if entry is not None and entry.error_code == reason and self._is_entry_blocked(entry, now, cd):
                card_hit("C-1334", "岩浆源格仍在路线冷却，不返回候选")
                return True
        return False

    def _lava_entry_blocked(self, dim: str, cell: Cell, now: float, cd: float, *,
                            categories: Collection[str] = LAVA_CATEGORIES, include_unreachable: bool = False) -> bool:
        for cat in (*categories, _FALLBACK_CAT):
            if (dim, cat, cell) in self._stall_blacklist:
                return True
            entry = self._entries.get((dim, cat, cell))
            if entry is not None and (entry.status in ("protected", "depleted")
                    or ((cat == _FALLBACK_CAT or not include_unreachable) and self._is_entry_blocked(entry, now, cd))):
                return True
        return False

    def lava_candidates(self, *, dimension: str = "overworld", origin: Any = None,
                        include_landmarks: bool = True) -> list[Cell]:
        """All eligible static sources first, then no-source pools and legacy hints."""
        dim, reference = _norm_dim(dimension), _lava_origin(origin)
        with self._lock:
            now, cd = self._clock(), self._default_cooldown_s
            out = [cell for cell, _, _, _ in self._lava.candidates(dim, now, reference)
                   if not self._lava_entry_blocked(dim, cell, now, cd)
                   and not self._lava_source_cooling(dim, cell, now)]
            if not include_landmarks:
                return out
            legacy = dict.fromkeys(
                cell for kind in _LAVA_LANDMARKS
                for cell, _ in self._landmarks.get((dim, kind), ())
                if not self._lava.tracks(dim, cell) and not self._lava.suppresses_legacy(dim, cell, now)
                and not self._lava_entry_blocked(dim, cell, now, cd)
            )
        if reference is not None:
            return out + sorted(legacy, key=lambda cell: _origin_dist(reference, cell))
        out.extend(legacy)
        return out

    def query(self, category: str, *, dimension: str = "overworld", origin: Any = None, include_unreachable: bool = False, unreachable_cooldown_s: Optional[float] = None) -> list[ResourceEntry]:
        """Return candidates, excluding protected, depleted, and segment-blacklisted resources."""
        dim, cd = _norm_dim(dimension), self._cooldown(unreachable_cooldown_s)
        is_lava = category in LAVA_CATEGORIES
        reference = _lava_origin(origin) if is_lava else None
        with self._lock:
            now = float(self._clock())
            out = [
                replace(e) for (edim, ecat, cell), e in self._entries.items()
                if edim == dim and ecat == category and e.status not in ("protected", "depleted")
                and not self._is_stall_blacklisted(dim, category, cell)
                and not ((fb := self._entries.get((dim, _FALLBACK_CAT, cell))) is not None and category != _FALLBACK_CAT and self._is_entry_blocked(fb, now, cd))
                and (include_unreachable or not self._is_entry_blocked(e, now, cd))
            ]
            if is_lava:
                # Direct callers retain their explicit ResourceEntry metadata. Scans are
                # projected on demand from pools, never stored as generic rows.
                out = [e for e in out if not self._lava.suppresses_legacy(dim, e.pos, now)
                       and not self._lava_route_blocked(dim, e.pos, now, cd)]
                seen = {e.pos for e in out}
                for cell, hit, seen_at, has_stance in self._lava.candidates(
                    dim, now, reference, sources_only=category == "lava_source",
                ):
                    if (cell in seen or self._lava_route_blocked(dim, cell, now, cd)
                            or self._lava_entry_blocked(dim, cell, now, cd, categories=(category,),
                                                        include_unreachable=include_unreachable)):
                        continue
                    old = self._entries.get((dim, _FALLBACK_CAT, cell))
                    status = "reachable" if has_stance or (old and old.status == "reachable") else "untested"
                    out.append(ResourceEntry(category, hit.name, cell, dim, status,
                                             last_dist=hit.dist, updated_at=seen_at))
        out.sort(key=(lambda e: (_origin_dist(origin, e.pos), -e.updated_at)) if origin is not None else (lambda e: (e.last_dist if e.last_dist is not None else math.inf, -e.updated_at)))
        return out

    def nearest_iron_for_mine_tail(
        self, tail: Point3, *, dimension: str, radius: float, excluded: Collection[Cell] = (),
        reopen_from: Point3 | None = None, min_gain: float = 0.0,
    ) -> tuple[Cell, float] | None:
        """Find an observed, unspent ore; a failed walk from another stance is not depletion."""
        dim = _norm_dim(dimension)
        best = None
        with self._lock:
            for (edim, category, cell), entry in self._entries.items():
                if edim != dim or category != "iron_ore" or cell in excluded:
                    continue
                if self._is_stall_blacklisted(dim, category, cell):
                    continue
                fallback = self._entries.get((dim, _FALLBACK_CAT, cell))
                if entry.status in ("protected", "depleted") or (
                    fallback is not None and fallback.status in ("protected", "depleted")
                ):
                    continue
                center = block_center(cell)
                distance = math.dist(tail, center)
                if distance >= radius or (reopen_from is not None and math.dist(reopen_from, center) - distance < min_gain):
                    continue
                if best is None or (distance, cell) < best:
                    best = distance, cell
        return (best[1], best[0]) if best is not None else None

    @staticmethod
    def _station_kind_matches(stored_kind: str, query_kind: str) -> bool:
        return (
            stored_kind == query_kind
            or (query_kind == "bed" and stored_kind.endswith("_bed"))
            or (query_kind == "furnace" and stored_kind in ("blast_furnace", "smoker"))
            or (query_kind == "anvil" and stored_kind in ("chipped_anvil", "damaged_anvil"))
            or (query_kind == "chest" and stored_kind in ("trapped_chest", "barrel"))
        )

    def _is_near_camp_locked(self, cell: Cell, dim: str, *, radius: float = 10.0) -> bool:
        camp = self._camps.get(dim)
        if not isinstance(camp, Mapping):
            return False
        cpos = camp.get("pos")
        if isinstance(cpos, (list, tuple)) and len(cpos) >= 3:
            try:
                if math.dist(cell, (float(cpos[0]), float(cpos[1]), float(cpos[2]))) <= radius:
                    return True
            except (TypeError, ValueError):
                pass
        for field_k in ("chest", "bed", "furnace", "crafting_table"):
            fpos = camp.get(field_k)
            if isinstance(fpos, (list, tuple)) and len(fpos) >= 3:
                try:
                    if math.dist(cell, (float(fpos[0]), float(fpos[1]), float(fpos[2]))) <= 1.5:
                        return True
                except (TypeError, ValueError):
                    pass
        return False

    def _record_station_locked(
        self, kind: str, cell: Cell, dim: str, *, scope: Optional[str] = None, status: str = "active",
    ) -> None:
        k = bare(kind).strip().lower()
        if not k:
            raise ValueError(f"非法工作站类型: {kind!r}")
        now = float(self._clock())
        cells = self._stations.setdefault((dim, k), [])
        target_cell = cell
        for existing in cells:
            if (existing == cell if k == "chest" else math.dist(cell, existing) <= 1.5):
                target_cell = existing
                break
        else:
            cells.append(cell)
        meta_key = (dim, k, target_cell)
        prev = self._station_meta.get(meta_key)
        inferred_scope = (
            scope
            if scope in ("camp", "field")
            else ("camp" if (prev and prev.get("scope") == "camp") or self._is_near_camp_locked(target_cell, dim) else "field")
        )
        self._station_meta[meta_key] = {
            "scope": inferred_scope,
            "placed_at": float(prev["placed_at"]) if (prev and "placed_at" in prev) else now,
            **({"role": prev["role"]} if prev and "role" in prev else {}),
            "verified_at": now,
            "status": str(status or "active"),
        }

    def _record_landmark_locked(self, kind: str, cell: Cell, dim: str, meta: Optional[Mapping[str, Any]] = None) -> bool:
        k = bare(kind).strip().lower()
        if not k:
            raise ValueError(f"非法地标类型: {kind!r}")
        items = self._landmarks.setdefault((dim, k), [])
        # Each block has its own vibration exclusion radius, unlike coarse biome anchors.
        merge_radius = 0 if k in _EXACT_SCULK_LANDMARKS or k in _EXACT_MEMORY_LANDMARKS else 8
        for existing_cell, existing_meta in items:
            if math.dist(cell, existing_cell) <= merge_radius:
                if isinstance(meta, Mapping):
                    existing_meta.update(meta)
                return False
        items.append((cell, dict(meta) if isinstance(meta, Mapping) else {}))
        self.landmark_version += 1
        if k == "trial_chambers" and meta and meta.get("block") == _TRIAL_CHAMBER_TUFF:
            card_hit("C-1159", "由雕纹凝灰岩砖登记试炼密室锚点")
        return True

    def record_station(
        self, kind: str, pos: Any, *, dimension: str = "overworld", scope: Optional[str] = None,
    ) -> None:
        """记录工作站坐标与核验时间；箱子按精确坐标登记，其余同类站点在 1.5 格内去重。"""
        k = bare(kind).strip().lower()
        if not k:
            raise ValueError(f"非法工作站类型: {kind!r}")
        if scope is not None and scope not in ("camp", "field"):
            raise ValueError(f"非法工作站作用域: {scope!r}")
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            self._record_station_locked(k, cell, dim, scope=scope)

    def _chest_at_locked(self, dim: str, cell: Cell) -> _ChestStock | None:
        row = self._chests.get((dim, cell))
        if row is not None:
            return row
        return next((r for (d, _), r in self._chests.items() if d == dim and cell in r.cells), None)

    def record_chest(self, pos: Any, *, dimension: str = "overworld", role: str | None = None,
                     items: Mapping[str, int] | None = None, source: str = "observed", partner: Cell | None = None,
                     stand: Cell | None = None, underground: bool | None = None, mine_entry: Cell | None = None,
                     sealed_shelter: bool = False, placed: bool = False) -> None:
        """Record one physical container. Both halves of a confirmed double chest share one snapshot."""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            old = self._chest_at_locked(dim, cell)
            if partner is not None and _chest_adjacent(cell, partner):
                cells = tuple(sorted((cell, partner)))
            else:
                cells = old.cells if items is None and not placed and old else (cell,)
            covered = [r for (d, _), r in self._chests.items() if d == dim and any(c in r.cells for c in cells)]
            camp = self._camps.get(dim)
            camp_roles = [r for r, c, _ in _camp_chest_snapshots(camp) if c in cells] if camp else []
            role = (role if role in camp_roles else next(iter(camp_roles), None)) or role or (old.role if old else "field")
            if camp_roles and (kit := camp.get("restart_kit")) and tuple(kit["cell"]) in cells:
                role = next(r for r in camp_roles if _camp_role_cell(camp, r) == kit["cell"])
            stock = _normalize_stored_items(items) if items is not None else (old.items if old and not placed else {})
            known = items is not None or bool(old and old.items_known and not placed)
            if old and source == "observed" and old.items_known == known and old.items == stock and not old.invalid_reason:
                source = old.source
            placement_times = [r.placed_at for r in covered if r.placed_at is not None]
            if placed and role == "field":
                placement_times.append(self._clock())
            use_old_location = stand is None and old is not None and not placed
            row = _ChestStock(cells, role, stock, known, old.updated_at if old else 0.0, source,
                              old.stand if use_old_location else stand,
                              old.underground if use_old_location else underground,
                              old.mine_entry if use_old_location else mine_entry,
                              old.sealed_shelter if use_old_location else sealed_shelter,
                              "" if items is not None or placed or not old else old.invalid_reason,
                              max(placement_times, default=None))
            if row != old or len(covered) != 1:
                now = time.time()
                for previous in covered:
                    del self._chests[dim, previous.cells[0]]
                    for former_half in set(previous.cells).difference(cells):
                        self._chests[dim, former_half] = replace(previous, cells=(former_half,), updated_at=now,
                                                               invalid_reason="chest_shape_changed")
                self._chests[dim, cells[0]] = replace(row, updated_at=now)
                self.checkpoint_revision += 1
                if placed:
                    card_hit("C-1143", f"放置时登记空箱 {dim}:{cells[0]}，站位 {stand}，井口 {mine_entry}")
                if source in ("deposit", "withdraw") and (old is None or old.items != stock):
                    before = old.items if old else {}
                    delta = {name: stock.get(name, 0) - before.get(name, 0) for name in stock.keys() | before.keys()
                             if stock.get(name, 0) != before.get(name, 0)}
                    card_hit("C-1143", f"{source} 箱 {dim}:{cells[0]} 实读台账更新，数量变化 {delta}")
            for half in cells:
                self._record_station_locked("chest", half, dim, scope="camp" if camp_roles or role == "camp" else "field")
                if role == "field":
                    self._station_meta[dim, "chest", half]["role"] = "field"
            if camp_roles and known and not row.invalid_reason:
                for other in camp_roles:
                    if other != role:
                        camp["chest_items"].pop(other, None)
                self._update_camp_stored_locked(camp, stock, role)

    def _seed_camp_chests_locked(self, dim: str, camp: Mapping[str, Any]) -> None:
        for role, cell, items in _camp_chest_snapshots(camp):
            row = self._chest_at_locked(dim, cell)
            if row is None:
                self._chests[dim, cell] = _ChestStock((cell,), role, _normalize_stored_items(items),
                                                     bool(items), time.time())
                self.checkpoint_revision += 1
            elif row.role == "camp":
                self._chests[dim, row.cells[0]] = replace(row, role=role)
                self.checkpoint_revision += 1

    def _invalidate_chest_locked(self, dim: str, cell: Cell, reason: str) -> bool:
        row = self._chest_at_locked(dim, cell)
        if row is None or row.invalid_reason == reason:
            return False
        self._chests[dim, row.cells[0]] = replace(row, updated_at=time.time(), invalid_reason=reason)
        self.checkpoint_revision += 1
        if reason == "missing_block" and (camp := self._camps.get(dim)):
            for role, pos, _ in tuple(_camp_chest_snapshots(camp)):
                if pos in row.cells:
                    self._update_camp_stored_locked(camp, {}, role)
                    camp["chests"].pop(role, None)
                    camp["chest_items"].pop(role, None)
            if camp["chest"] is not None and tuple(camp["chest"]) in row.cells:
                camp["chest"] = camp["chests"].get("kit") or next(iter(camp["chests"].values()), None)
        card_hit("C-1143", f"箱 {dim}:{row.cells[0]} 已从可取台账失效：{reason}")
        return True

    def invalidate_chest(self, pos: Any, *, dimension: str = "overworld", reason: str) -> bool:
        """Retain the last observed stock and position, but don't offer it as supply."""
        with self._lock:
            return self._invalidate_chest_locked(_norm_dim(dimension), block_cell(pos), reason)

    def chest_record(self, pos: Any, *, dimension: str = "overworld") -> dict[str, Any] | None:
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            row = self._chest_at_locked(dim, cell)
            return row.describe(dim) if row else None

    def _chest_origin(self, origin: Any, dimension: str | None) -> tuple[Point3 | None, str]:
        if origin is None and self._state_ref is not None and (state := self._state_ref()) is not None:
            snap = state.snapshot()
            origin = snap.get("pos")
            dimension = dimension or snap.get("dimension")
        return (point3(origin) if origin is not None else None), _norm_dim(dimension or "overworld")

    def _nearby_chests_locked(self, origin: Point3 | None, dim: str, max_dist: float | None, include_invalid: bool):
        for (d, _), row in self._chests.items():
            if d == dim and (include_invalid or not row.invalid_reason):
                distance = (min(math.dist(origin, block_center(cell)) for cell in row.cells)
                            if origin is not None else None)
                if max_dist is None or distance is None or distance <= max_dist:
                    yield row, distance

    def chest_records(self, *, dimension: str | None = None, origin: Any = None, max_dist: float | None = None,
                      include_invalid: bool = False) -> list[dict[str, Any]]:
        """Physical storage list for deterministic planning/audit, not the coordinate-free model summary."""
        at, dim = (point3(origin) if origin is not None else None), _norm_dim(dimension or "overworld")
        with self._lock:
            rows = sorted(self._nearby_chests_locked(at, dim, max_dist, include_invalid),
                          key=lambda pair: (pair[1] or 0.0, pair[0].cells[0]))
            return [row.describe(dim, distance) for row, distance in rows]

    def chest_has(self, item: str, *, dimension: str | None = None, origin: Any = None,
                  max_dist: float = 64.0) -> list[tuple[Cell, int, float | None]]:
        at, dim = self._chest_origin(origin, dimension)
        name = bare(item)
        with self._lock:
            return sorted(((row.cells[0], count, distance)
                           for row, distance in self._nearby_chests_locked(at, dim, max_dist, False)
                           if (count := row.items.get(name, 0)) > 0),
                          key=lambda result: (result[2] or 0.0, result[0]))

    def has_chest_stock(self, *, dimension: str = "overworld") -> bool:
        dim = _norm_dim(dimension)
        with self._lock:
            return any(d == dim and row.items_known and row.items and not row.invalid_reason
                       for (d, _), row in self._chests.items())

    def chest_total(self, item: str, *, dimension: str | None = None, origin: Any = None,
                    max_dist: float = 64.0) -> int:
        at, dim = self._chest_origin(origin, dimension)
        name = bare(item)
        with self._lock:
            return sum(row.items.get(name, 0)
                       for row, _ in self._nearby_chests_locked(at, dim, max_dist, False))

    def update_chest_items(self, pos: Any, items: Mapping[str, int], *, dimension: str, source: str) -> None:
        """Reconcile another view of the just-opened chest, retaining its verified geometry."""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            row = self._chest_at_locked(dim, cell)
            if row is not None:
                partner = next((c for c in row.cells if c != cell), None)
                self.record_chest(cell, dimension=dim, role=row.role, items=items, partner=partner, source=source)

    def record_field_chest(self, pos: Any, *, dimension: str = "overworld", **location: Any) -> None:
        """Register a successfully placed, empty field chest at its exact cell."""
        self.record_chest(pos, dimension=dimension, role="field", items={}, placed=True, **location)

    def update_field_chest(self, pos: Any, stock: Mapping[str, int], *, dimension: str = "overworld") -> bool:
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            row = self._chest_at_locked(dim, cell)
            if row is None or row.role != "field" or row.invalid_reason:
                return False
            self.record_chest(cell, dimension=dim, role="field", items=stock,
                              partner=next((c for c in row.cells if c != cell), None))
            return True

    def field_chests(self, *, dimension: str = "overworld") -> dict[Cell, dict[str, int]]:
        """Copy the confirmed stock of each active field chest, including empty chests."""
        dim = _norm_dim(dimension)
        with self._lock:
            return {cell: row.items.copy() for (d, cell), row in self._chests.items()
                    if d == dim and row.role == "field" and not row.invalid_reason}

    def recent_field_chest(
        self, pos: Any, *, dimension: str = "overworld", radius: float = 32.0, window_s: float = 600.0,
    ) -> bool:
        """Check successful placements within a 3-D radius, including removed chests."""
        dim, origin = _norm_dim(dimension), point3(pos)
        with self._lock:
            now = float(self._clock())
            return any(d == dim and row.placed_at is not None and 0.0 <= now - row.placed_at < window_s
                       and math.dist(origin, cell) <= radius for (d, cell), row in self._chests.items())

    def remove_station(
        self, kind: Optional[str], pos: Any, *, dimension: str = "overworld", exact: bool = False,
    ) -> bool:
        """注销工作站；exact 仅注销已确认移除的方块，不清理附近去重记录。"""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        radius = 0.0 if exact else 1.5
        k = bare(kind).strip().lower() if kind is not None else None
        if kind is not None and not k:
            return False
        removed = False
        with self._lock:
            if k is None or k == "chest":
                removed = self._invalidate_chest_locked(dim, cell, "missing_block")
            for (d, sk) in list(self._stations.keys()):
                if d != dim:
                    continue
                if k is not None and not self._station_kind_matches(sk, k):
                    continue
                cells = self._stations.get((d, sk)) or []
                kept: list[Cell] = []
                for existing in cells:
                    if math.dist(cell, existing) <= radius:
                        meta_key = (d, sk, existing)
                        meta = self._station_meta.get(meta_key)
                        if meta is not None and meta.get("role") == "field" and existing != cell:
                            kept.append(existing)
                            continue
                        removed = True
                        self._station_meta.pop(meta_key, None)
                    else:
                        kept.append(existing)
                if kept:
                    self._stations[(d, sk)] = kept
                else:
                    self._stations.pop((d, sk), None)
            # 若普通资源台账 _entries 中也登记了该位置的工作站，一并标为 depleted 防脏复访
            entry = self._entries.get((dim, "station", cell))
            if entry is not None:
                entry.status = "depleted"
                entry.updated_at = float(self._clock())
            # 同步清理 camp 中与被拆床位/工作站完全一致的坐标字段
            camp = self._camps.get(dim)
            if isinstance(camp, dict):
                for field_k, family in (("bed", "bed"), ("furnace", "furnace"), ("crafting_table", "crafting_table")):
                    fpos = camp.get(field_k)
                    if (
                        isinstance(fpos, (list, tuple))
                        and len(fpos) >= 3
                        and (k is None or self._station_kind_matches(k, family) or self._station_kind_matches(family, k))
                        and math.dist(cell, (float(fpos[0]), float(fpos[1]), float(fpos[2]))) <= radius
                    ):
                        camp[field_k] = None
        return removed

    def get_station_meta(
        self, kind: Optional[str], pos: Any, *, dimension: str = "overworld",
    ) -> Optional[dict[str, Any]]:
        """查询工作站元数据副本；显式野外箱只按精确坐标匹配。"""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        k = bare(kind).strip().lower() if kind is not None else None
        with self._lock:
            if k in (None, "chest"):
                exact_meta = self._station_meta.get((dim, "chest", cell))
                if exact_meta is not None and exact_meta.get("role") == "field":
                    return dict(exact_meta)
            for (d, sk, scell), meta in self._station_meta.items():
                if d != dim:
                    continue
                if k is not None and not self._station_kind_matches(sk, k):
                    continue
                if meta.get("role") != "field" and math.dist(cell, scell) <= 1.5:
                    return dict(meta)
        return None

    def is_camp_station(self, kind: Optional[str], pos: Any, *, dimension: str = "overworld") -> bool:
        """判断指定工作站是否属于基地，显式野外箱不受基地邻近推断影响。"""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            meta = self.get_station_meta(kind, cell, dimension=dim)
            if meta is not None:
                if meta.get("role") == "field":
                    return False
                if meta.get("scope") == "camp":
                    return True
            return self._is_near_camp_locked(cell, dim)

    def has_station(self, kind: str, *, dimension: str = "overworld") -> bool:
        """判断指定维度是否存在指定类型的工作站。"""
        return bool(self.stations(kind, dimension=dimension))

    def stations(self, kind: Optional[str] = None, *, dimension: str = "overworld") -> list[tuple[int, int, int]]:
        """查询指定维度（及可选工作站类型）已记录的工作站整数格坐标列表。"""
        dim = _norm_dim(dimension)
        k = bare(kind).strip().lower() if kind is not None else None
        if kind is not None and not k:
            return []
        with self._lock:
            out: list[tuple[int, int, int]] = []
            seen: set[Cell] = set()
            for (d, sk), cells in self._stations.items():
                if d != dim:
                    continue
                if k is not None and not self._station_kind_matches(sk, k):
                    continue
                for cell in cells:
                    if cell not in seen:
                        seen.add(cell)
                        out.append(tuple(cell))
            return out

    def _goal_env_evidence(self, dim: str, kinds: tuple[str, ...]) -> _GoalEnvEvidence:
        tags, blocks = _goal_env_names(kinds)
        evidence = {
            ("landmark:" + kind, cell)
            for (d, kind), rows in self._landmarks.items()
            if d == dim and (kind in tags or any(_biome_tag_matches(t, kind) for t in tags))
            for cell, _ in rows
        }
        evidence.update(("biome:" + biome, None) for biome in self.visited_biomes.get(dim, ())
                        if any(_biome_tag_matches(t, biome) for t in tags))
        evidence.update(("block:" + e.block, e.pos) for e in self._entries.values()
                        if e.dimension == dim and e.block in blocks and e.category not in LAVA_CATEGORIES
                        and e.status not in ("depleted", "protected"))
        if blocks & LAVA_BLOCKS:
            evidence.update(("block:" + e.block, e.pos) for e in self.query("lava", dimension=dim) if e.block in blocks)
        evidence.update(("block:" + kind, cell) for (d, kind), cells in self._stations.items()
                        if d == dim and kind in blocks for cell in cells)
        if "nether_portal" in blocks:
            evidence.update(("block:nether_portal", cell) for cell in self._portals.get(dim, ()))
        return frozenset(evidence)

    def goal_env_rank(self, scope: GoalEnvScope, goal_id: str) -> GoalEnvRank:
        key = scope, goal_id
        with self._lock:
            miss = self._goal_env_misses.get(key)
            if miss is None:
                return GoalEnvRank.NORMAL
            # Old crafter preflight stored the crafter_parts predicate as bare item names.
            legacy_crafter_parts = goal_id == "crafters_crafting_crafters" and miss.legacy_parts
            if legacy_crafter_parts or self._goal_env_evidence(scope[2], miss.kinds) - miss.evidence:
                del self._goal_env_misses[key]
                self.checkpoint_revision += 1
                if legacy_crafter_parts:
                    card_hit("C-1194", "清除旧存档的合成器链缺料退避")
                return GoalEnvRank.NORMAL
            if miss.failures < 2:
                return GoalEnvRank.NORMAL
            if miss.failures == 2 and time.time() >= miss.retry_at:
                return GoalEnvRank.RETRY_LAST
            return GoalEnvRank.BLOCKED

    def record_goal_env_miss(self, scope: GoalEnvScope, goal_id: str, kinds: tuple[str, ...] = ()) -> bool:
        """Return whether the goal owns the hold. Empty kinds only consume the final retry."""
        key = scope, goal_id
        with self._lock:
            now = time.time()
            previous = self._goal_env_misses.get(key)
            if previous and (previous.failures == 3 or previous.failures == 2 and now < previous.retry_at):
                return bool(kinds)
            if not kinds and (previous is None or previous.failures != 2):
                return False
            failures = 1 if previous is None else previous.failures + 1
            if kinds:
                self._goal_env_misses[key] = _GoalEnvMiss(
                    failures, now + 1800.0 if failures == 2 else 0.0, kinds,
                    self._goal_env_evidence(scope[2], kinds),
                )
            elif previous is not None:
                self._goal_env_misses[key] = replace(previous, failures=failures, retry_at=0.0)
            self.checkpoint_revision += 1
            if failures >= 2:
                card_hit("C-643", f"{goal_id} 缺环境：{'冷却 30 分钟后末位重试' if failures == 2 else '本局停选直到发现新证据'}")
                return True
            return False

    def record_landmark(self, kind: str, pos: Any, *, dimension: str = "overworld", meta: Optional[dict] = None) -> bool:
        """记录地标，通常按同类 8 格去重；幽匿按精确方块格登记。"""
        k = bare(kind).strip().lower()
        if not k:
            raise ValueError(f"非法地标类型: {kind!r}")
        dim, cell = _norm_dim(dimension), block_cell(pos)
        if meta and meta.get("entity"):
            # Persist age across runs; monotonic timestamps cannot be compared after a reboot.
            meta = {**meta, "entity_seen_at": time.time()}
        with self._lock:
            return self._record_landmark_locked(k, cell, dim, meta)

    def forget_landmarks(self, kinds: Collection[str], cells: set[Cell], *, dimension: str = "overworld") -> None:
        """Remove exact landmark cells invalidated by a fresh observation."""
        self._remove_landmarks(kinds, cells.__contains__, dimension=dimension)

    def remove_landmarks(
        self, kinds: Collection[str], pos: Any, *, dimension: str = "overworld", radius: float = 16.0,
    ) -> None:
        """Remove landmarks of the given kinds within an inclusive radius of a cell."""
        center = block_cell(pos)
        self._remove_landmarks(kinds, lambda cell: math.dist(center, cell) <= radius, dimension=dimension)

    def _remove_landmarks(
        self, kinds: Collection[str], matches: Callable[[Cell], bool], *, dimension: str,
    ) -> None:
        dim = _norm_dim(dimension)
        with self._lock:
            changed = False
            for kind in kinds:
                key = dim, bare(kind).strip().lower()
                items = self._landmarks.get(key)
                if not items:
                    continue
                kept = [(cell, meta) for cell, meta in items if not matches(cell)]
                if len(kept) == len(items):
                    continue
                if kept:
                    self._landmarks[key] = kept
                else:
                    del self._landmarks[key]
                changed = True
            if changed:
                self.landmark_version += 1
                self.checkpoint_revision += 1

    def has_landmark(self, kind: Optional[str] = None, *, dimension: str = "overworld") -> bool:
        """判断指定维度是否已记录（指定类型的）地标。"""
        dim = _norm_dim(dimension)
        k = bare(kind).strip().lower() if kind is not None else None
        if kind is not None and not k:
            return False
        with self._lock:
            if k is None:
                return any(bool(items) for (d, _), items in self._landmarks.items() if d == dim)
            return bool(self._landmarks.get((dim, k)))

    def landmarks(
        self, kind: Optional[str] = None, *, dimension: str = "overworld", visited_only: bool = False,
    ) -> list[tuple[int, int, int]]:
        """查询地标整数格坐标；visited_only 排除只有指纹、没有到访记录的锚点。"""
        dim = _norm_dim(dimension)
        k = bare(kind).strip().lower() if kind is not None else None
        if kind is not None and not k:
            return []
        with self._lock:
            if k is None:
                return [
                    tuple(cell)
                    for (d, _), items in self._landmarks.items()
                    if d == dim
                    for cell, meta in items if not visited_only or meta.get("visited") is True
                ]
            return [tuple(cell) for cell, meta in self._landmarks.get((dim, k), ())
                    if not visited_only or meta.get("visited") is True]

    def landmarks_with_block(self, kind: str, *, dimension: str = "overworld") -> list[tuple[Cell, str]]:
        """Snapshot landmark cells and their recorded block fingerprint, if any."""
        key = (_norm_dim(dimension), bare(kind).strip().lower())
        with self._lock:
            return [(cell, bare(meta.get("block"))) for cell, meta in self._landmarks.get(key, ())]

    def landmark_entries(self, kind: str, *, dimension: str = "overworld") -> list[tuple[Cell, dict[str, Any]]]:
        """防御性副本：指定类型地标的坐标与元数据（返程路标顺序、门核验时间都在这）。"""
        key = (_norm_dim(dimension), bare(kind).strip().lower())
        with self._lock:
            return [(cell, dict(meta)) for cell, meta in self._landmarks.get(key, ())]

    def landmark_accesses(
        self, kind: str, *, dimension: str = "overworld",
    ) -> list[tuple[Cell, tuple[Cell, ...], bool]]:
        """Return (fingerprint, entry-to-room route, completed) snapshots from landmark metadata."""
        key = (_norm_dim(dimension), bare(kind).strip().lower())
        routes = []
        with self._lock:
            for cell, meta in self._landmarks.get(key, ()):
                raw = meta.get("access_route")
                if not isinstance(raw, (list, tuple)):
                    continue
                route = tuple(_parse_cell(p) for p in raw)
                if route and all(p is not None for p in route):
                    routes.append((cell, route, meta.get("access_complete") is True))
        return routes

    def query_unvisited_radar_direction(
        self, origin: Any, *, dimension: str = "overworld", kinds: Collection[str] = _RADAR_EXPLORATION_TAGS,
        accept: Callable[[Cell], bool] | None = None,
    ) -> Optional[RadarDirection]:
        """Nearest unvisited radar hint accepted by a read-only cell filter, not a proven route."""
        ox, oz = _extract_xz(origin)
        dim = _norm_dim(dimension)
        origin_grid = (math.floor(ox) // 32, math.floor(oz) // 32)
        best = None
        best_sq = math.inf
        with self._lock:
            visited = self._visited_grid.get(dim, ())
            biomes = self.visited_biomes.get(dim, ())
            for (d, kind), anchors in self._landmarks.items():
                if d != dim or kind not in kinds:
                    continue
                if any(_biome_tag_matches(kind, biome) for biome in biomes):
                    continue
                for cell, meta in anchors:
                    if not meta.get("radar"):
                        continue
                    grid = (cell[0] // 32, cell[2] // 32)
                    if grid == origin_grid or grid in visited:
                        continue
                    dx, dz = cell[0] + 0.5 - ox, cell[2] + 0.5 - oz
                    dist_sq = dx * dx + dz * dz
                    # Exclude stale directions left behind by long-distance travel.
                    if 0 < dist_sq <= 128 * 128 and dist_sq < best_sq and (accept is None or accept(cell)):
                        best_sq = dist_sq
                        best = kind, cell, dx, dz
        if best is None:
            return None
        kind, cell, dx, dz = best
        distance = math.sqrt(best_sq)
        return RadarDirection(kind, cell, (dx / distance, dz / distance))

    def record_active_portal(self, pos: Any, *, dimension: str = "overworld") -> None:
        """记录已激活传送门坐标，同维度 2.0 格内去重。"""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            partials = self._partial_portals.get(dim)
            if partials:
                for frame in tuple(partials):
                    if cell in frame.inside:
                        del partials[frame]
            cells = self._portals.setdefault(dim, [])
            if any(math.dist(cell, existing) <= 2.0 for existing in cells):
                return
            cells.append(cell)

    def has_active_portal(self, *, dimension: str = "overworld") -> bool:
        """判断指定维度是否存在已激活传送门。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return bool(self._portals.get(dim))

    def active_portals(self, *, dimension: str = "overworld") -> tuple[Cell, ...]:
        """Return the recorded coordinates for the requested dimension only."""
        with self._lock:
            return tuple(self._portals.get(_norm_dim(dimension), ()))

    def record_partial_portal(self, dimension: str, base: Cell, axis: str, placed_cells: Iterable[Cell],
                              *, stand: Cell) -> None:
        """Record witnessed obsidian; an empty fresh observation retires that frame."""
        dim, frame = _norm_dim(dimension), Frame(base, axis)
        cells = frozenset(placed_cells).intersection(frame.ring)
        with self._lock:
            partials = self._partial_portals.setdefault(dim, {})
            partials.pop(frame, None)
            if cells:
                partials[frame] = PartialPortal(frame, cells, stand)
                if len(partials) > 8:
                    del partials[next(iter(partials))]

    def partial_portals(self, *, dimension: str) -> tuple[PartialPortal, ...]:
        with self._lock:
            return tuple(self._partial_portals.get(_norm_dim(dimension), {}).values())

    def portal_obsidian_target(self, *, dimension: str = "overworld") -> int:
        """Dispatch estimate only: construction must re-read the frame."""
        with self._lock:
            return PORTAL_FRAME_SIZE - max(
                (len(row.cells) for row in self._partial_portals.get(_norm_dim(dimension), {}).values()), default=0)

    def record_nether_landing(self, survey: Mapping[str, Any]) -> None:
        """Deduplicate by the Nether and Overworld portal pair; retain the last eight."""
        row = dict(survey)
        for key in ("portal", "source_portal"):
            cell = _parse_cell(row.get(key))
            row[key] = list(cell) if cell is not None else None
        with self._lock:
            kept = [old for old in self._nether_landings
                    if (old.get("portal"), old.get("source_portal")) != (row["portal"], row["source_portal"])]
            kept.append(row)
            self._nether_landings = kept[-8:]

    def nether_landings(self) -> tuple[dict[str, Any], ...]:
        """Return surveyed landings from oldest to newest."""
        with self._lock:
            return tuple(dict(row) for row in self._nether_landings)

    def _observe_biome_locked(self, dim: str, biome: str, cell: Cell, now: float) -> bool:
        """Promote a biome once, from short same-biome sample intervals or two observed chunks."""
        key = (dim, biome)
        prev = self._last_biome_sample
        if prev is not None and now <= prev[1]:
            return False  # Cached or out-of-order status; its position may have been patched by an action.
        self._last_biome_sample = (key, now)
        if biome in self._confirmed_biomes.get(dim, ()):
            return False
        chunk = (cell[0] // 16, cell[2] // 16)
        elapsed, first_chunk = self._biome_progress.get(key, (0.0, chunk))
        if prev is not None and prev[0] == key and now - prev[1] <= _BIOME_MAX_SAMPLE_GAP_S:
            elapsed += now - prev[1]
        if elapsed >= _BIOME_DWELL_S or chunk != first_chunk:
            self._confirmed_biomes.setdefault(dim, set()).add(biome)
            self._biome_progress.pop(key, None)
            return True
        self._biome_progress[key] = (elapsed, first_chunk)
        return False

    def record_biome(
        self, biome: str, *, pos: Any = None, dimension: str = "overworld", observed_at: float | None = None,
        count_sample: bool = True,
    ) -> bool:
        """Return whether the biome is newly seen; count_sample=False records only a navigation sighting."""
        b = bare(biome).strip().lower() if isinstance(biome, str) else ""
        if not b:
            return False
        dim = _norm_dim(dimension)
        cell: Optional[Cell] = None
        if pos is not None:
            try:
                cell = block_cell(pos)
            except Exception:
                cell = None
        with self._lock:
            biomes = self.visited_biomes.setdefault(dim, set())
            is_new = b not in biomes
            if is_new:
                biomes.add(b)
            confirmed_now = False
            if cell is not None:
                items = self._landmarks.setdefault((dim, b), [])
                if len(items) < 4 and not any(math.dist(cell, existing_cell) <= 32.0 for existing_cell, _ in items):
                    items.append((cell, {"biome": b, "source": "biome"}))
                if count_sample:
                    now = _finite_float(self._clock() if observed_at is None else observed_at)
                    if now is not None:
                        confirmed_now = self._observe_biome_locked(dim, b, cell, now)
            if is_new or confirmed_now:
                self.landmark_version += 1
            return is_new

    def biomes(self, *, dimension: str = "overworld") -> set[str]:
        """返回指定维度已访问生物群系集合的副本。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return set(self.visited_biomes.get(dim, ()))

    def confirmed_biome_tags(self, tags: Iterable[str], *, dimension: str = "overworld") -> set[str]:
        """Match base biome tags against actual visits (including confirmed variants)."""
        with self._lock:
            biomes = self._confirmed_biomes.get(_norm_dim(dimension))
            return {tag for tag in tags if any(_biome_tag_matches(tag, b) for b in biomes)} if biomes else set()

    def landmark_features(self) -> tuple[
        frozenset[tuple[str, str, int]], frozenset[tuple[str, str]], frozenset[tuple[str, str]],
    ]:
        """Coordinate-free signature of the observations that advance landmark_version."""
        with self._lock:
            return (
                frozenset((dim, kind, len(anchors)) for (dim, kind), anchors in self._landmarks.items()),
                frozenset((dim, biome) for dim, biomes in self.visited_biomes.items() for biome in biomes),
                frozenset((dim, biome) for dim, biomes in self._confirmed_biomes.items() for biome in biomes),
            )

    def record_breeding_flocks(self, entities: Iterable[Mapping[str, Any]], *, dimension: str) -> set[str]:
        """Persist co-observed livestock, not lone sightings from different scans."""
        groups: dict[str, dict[int, Point3]] = {}
        found = set()
        if _norm_dim(dimension) != "overworld":
            return found
        for row in entities:
            if not isinstance(row, Mapping) or type(row.get("id")) is not int or not live_parent(row, FLOCK_TAGS) or baby(row):
                continue
            try:
                pos = point3(row.get("pos"))
            except Replan:
                continue
            name, eid = bare(row.get("name")), row["id"]
            group = groups.setdefault(name, {})
            peer = next((other for other_id, other in group.items() if other_id != eid
                         and math.dist(pos, other) <= ANIMAL_RADIUS), None)
            if peer is not None:
                tag = FLOCK_TAGS[name]
                if self.record_landmark(tag, peer, dimension=dimension, meta={"entity": name}):
                    found.add(tag)
                    if name != "sheep":
                        card_hit("C-1251", f"登记可供繁殖搜索的 {name} 群地标")
            group[eid] = pos
        return found


    def record_objective_entities(self, scope: tuple[str, int, int], entities: Iterable[Mapping[str, Any]]) -> None:
        """Keep one bounded §3.5 roadside observation, never persisted in a checkpoint."""
        observed_at = self._clock()
        rows = []
        for entity in entities:
            if not isinstance(entity, Mapping) or type(entity.get("id")) is not int:
                continue
            try:
                pos = point3(entity.get("pos"))
            except Replan:
                continue
            rows.append({**entity, "pos": pos})
            if len(rows) == 40:  # §3.5 response cap
                break
        self.record_breeding_flocks(rows, dimension=scope[0])
        with self._lock:
            self._objective_entities = scope, observed_at, tuple(rows)

    def recent_objective_entities(self, scope: tuple[str, int, int], *, max_age_s: float) -> tuple[dict, ...]:
        """Read-only view for goal screening, not evidence to target an entity."""
        with self._lock:
            sample = self._objective_entities
        if sample is not None and sample[0] == scope and self._clock() - sample[1] <= max_age_s:
            return sample[2]
        return ()

    def biome_or_landmark_positions(self, req: str, *, dimension: str = "overworld") -> list[tuple[int, int, int]]:
        """按地标或群系表达（支持 `a|b` 与群系子变种前缀/后缀匹配）查询已记录锚点坐标。"""
        alts = [bare(a).strip().lower() for a in str(req).split("|") if bare(a).strip()]
        if not alts:
            return []
        dim = _norm_dim(dimension)
        with self._lock:
            out: list[tuple[int, int, int]] = []
            seen: set[Cell] = set()
            for (d, lk), items in self._landmarks.items():
                if d != dim:
                    continue
                if any(_biome_tag_matches(alt, lk) for alt in alts):
                    for cell, _ in items:
                        if cell not in seen:
                            seen.add(cell)
                            out.append(tuple(cell))
            return out

    def entity_search_anchors(
        self, req: str, species: Collection[str], *, dimension: str,
    ) -> list[tuple[str, Cell, bool]]:
        """Return matching anchors with a flag for stale or undated entity-only sightings."""
        dim = _norm_dim(dimension)
        tags = tuple(bare(tag).strip().lower() for tag in req.split("|"))
        # Only biome/structure names admit variants; entity names match the live scan.
        variant_tags = tuple(tag for tag in tags if tag not in species)
        cutoff = time.time() - 1200
        with self._lock:
            anchors = []
            for (d, tag), items in self._landmarks.items():
                if d != dim:
                    continue
                if tag not in tags and not any(_biome_tag_matches(alt, tag) for alt in variant_tags):
                    if tag == "zombie_villager" and "villager" in tags and "villager" in species:
                        card_hit("C-1214", "交易寻路排除不匹配的僵尸村民地标")
                    continue
                for cell, meta in items:
                    entity_only = (tag in species or meta.get("entity")) and not (
                        meta.get("biome") or meta.get("block") or meta.get("visited")
                    )
                    seen = _finite_float(meta.get("entity_seen_at"))
                    anchors.append((tag, cell, bool(entity_only and (seen is None or seen < cutoff))))
        return anchors

    def entity_landmark_positions(self, species: tuple[str, ...], *, dimension: str) -> list[Cell]:
        """Exact entity anchors, not biome visits or block fingerprints."""
        dim = _norm_dim(dimension)
        with self._lock:
            return list(dict.fromkeys(
                cell for (d, kind), items in self._landmarks.items() if d == dim
                for cell, meta in items if kind in species or meta.get("entity") in species
            ))

    def has_biome_evidence(
        self, req: str, *, dimension: str = "overworld", pos: Any = None, entities: tuple[str, ...] = (),
    ) -> bool:
        """A confirmed visit, or both a matching anchor and a relevant entity within 96 blocks."""
        alts = [bare(a).strip().lower() for a in req.split("|") if bare(a).strip()]
        dim = _norm_dim(dimension)
        with self._lock:
            if any(_biome_tag_matches(alt, b) for b in self._confirmed_biomes.get(dim, ()) for alt in alts):
                return True
            if pos is None or not entities:
                return False
            try:
                origin = point3(pos)
            except Replan:
                return False
            near_biome = near_entity = False
            for (d, tag), items in self._landmarks.items():
                if d != dim:
                    continue
                biome_tag = not near_biome and any(_biome_tag_matches(alt, tag) for alt in alts)
                for cell, meta in items:
                    key_entity = not near_entity and meta.get("entity") in entities
                    if (biome_tag or key_entity) and math.dist(origin, cell) <= _BIOME_ENTITY_RADIUS:
                        near_biome |= biome_tag
                        near_entity |= key_entity
                        if near_biome and near_entity:
                            return True
            return False

    def is_island_survey_exhausted(self, *, dimension: str = "overworld") -> bool:
        """判断指定维度虚空岛是否已探尽（完成全部螺旋环，或已在 >=6 个方位扇区触达虚空边界且至少完成 4 个扇区）。"""
        dim = _norm_dim(dimension)
        with self._lock:
            rings_done = int(self._spiral_rings_completed.get(dim, (self._spiral_cursor.get(dim) or {}).get("ring", 0)))
            if rings_done >= len(SPIRAL_RING_RADII):
                return True
            edges = self._void_edges.get(dim, ())
            sectors_done = self.survey_sectors_done.get(dim, ())
            if len(edges) >= 6 and (len(sectors_done) >= 4 or rings_done >= 1):
                sp = self._spawn_pos.get(dim)
                sx, sz = (float(sp[0]), float(sp[2])) if sp is not None else (0.0, 0.0)
                octants = {
                    int(((math.atan2(ez - sz, ex - sx) + math.pi) / (2.0 * math.pi)) * 8.0) % 8
                    for ex, ez in edges
                }
                if len(octants) >= 6:
                    return True
            return False

    def mark_sector_done(self, sector_idx: int, *, dimension: str = "overworld") -> None:
        """标记指定维度的已勘查扇区索引（必须为非布尔非负整数）。"""
        if not isinstance(sector_idx, int) or isinstance(sector_idx, bool) or sector_idx < 0:
            raise ValueError(f"非法扇区索引: {sector_idx!r}")
        dim = _norm_dim(dimension)
        with self._lock:
            self.survey_sectors_done.setdefault(dim, set()).add(int(sector_idx))

    def done_sectors(self, *, dimension: str = "overworld") -> set[int]:
        """返回指定维度已勘查扇区索引集合的副本。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return set(self.survey_sectors_done.get(dim, ()))

    def mark_grid_visited(self, pos: Any, *, dimension: str = "overworld") -> tuple[int, int]:
        """将给定坐标所在的 32×32 粗网格单元标记为已访问并返回单元索引 `(gx, gz)`。"""
        dim = _norm_dim(dimension)
        x, z = _extract_xz(pos)
        cell = (math.floor(x) // 32, math.floor(z) // 32)
        with self._lock:
            self._visited_grid.setdefault(dim, set()).add(cell)
            return cell

    def visited_grid_cells(self, *, dimension: str = "overworld") -> set[tuple[int, int]]:
        """返回指定维度已访问 32×32 粗网格单元集合的防御性副本。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return set(self._visited_grid.get(dim, ()))

    def is_grid_visited(self, pos: Any, *, dimension: str = "overworld") -> bool:
        """判断给定坐标所在的 32×32 粗网格单元在指定维度是否已访问。"""
        dim = _norm_dim(dimension)
        x, z = _extract_xz(pos)
        cell = (math.floor(x) // 32, math.floor(z) // 32)
        with self._lock:
            return cell in self._visited_grid.get(dim, ())

    def arm_scout_breakout(self, *, dimension: str) -> None:
        with self._lock:
            self._scout_breakout.setdefault(_norm_dim(dimension), ScoutBreakout())

    def get_scout_breakout(self, *, dimension: str) -> ScoutBreakout | None:
        with self._lock:
            return self._scout_breakout.get(_norm_dim(dimension))

    def set_scout_breakout(self, breakout: ScoutBreakout | None, *, dimension: str) -> None:
        dim = _norm_dim(dimension)
        with self._lock:
            if breakout is None:
                self._scout_breakout.pop(dim, None)
            else:
                self._scout_breakout[dim] = breakout

    @staticmethod
    def _offset_spiral_cursor(ring: int, sector: int, sectors_per_ring: int, steps: int) -> tuple[int, int, int]:
        completed, sector = divmod(min(sector, sectors_per_ring - 1) + steps, sectors_per_ring)
        return min(ring + completed, len(SPIRAL_RING_RADII) - 1), sector, completed

    def get_spiral_cursor(self, *, dimension: str = "overworld", sectors_ahead: int = 0) -> dict[str, int]:
        """读取指定维度的螺旋游标；可预览后续扇区，不改变探索进度。"""
        dim = _norm_dim(dimension)
        with self._lock:
            cur = self._spiral_cursor.get(dim) or {}
            ring = int(cur.get("ring", 0))
            sector = int(cur.get("sector", 0))
            if sectors_ahead > 0:
                ring, sector, _ = self._offset_spiral_cursor(ring, sector, 8, sectors_ahead)
            return {"ring": ring, "sector": sector, "radius": SPIRAL_RING_RADII[ring]}

    def advance_spiral_cursor(
        self, *, dimension: str = "overworld", sectors_per_ring: int = 8, steps: int = 1,
    ) -> dict[str, int]:
        """提交指定维度的扇区进度，跨越环末时递增已完成环数。"""
        dim = _norm_dim(dimension)
        n_sec = max(1, int(sectors_per_ring))
        with self._lock:
            cur = self._spiral_cursor.get(dim) or {}
            ring = int(cur.get("ring", 0))
            sector = int(cur.get("sector", 0))
            next_ring, sector, completed = self._offset_spiral_cursor(ring, sector, n_sec, steps)
            if completed:
                self._spiral_rings_completed[dim] = max(self._spiral_rings_completed.get(dim, ring), ring) + completed
            self._spiral_cursor[dim] = {"ring": next_ring, "sector": sector}
            return {"ring": next_ring, "sector": sector, "radius": SPIRAL_RING_RADII[next_ring]}

    def spiral_rings_completed(self, *, dimension: str = "overworld") -> int:
        """返回指定维度已完成的螺旋环数。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return int(self._spiral_rings_completed.get(dim, (self._spiral_cursor.get(dim) or {}).get("ring", 0)))

    def record_survey_spiral_block(self, pos: Point3, *, dimension: str) -> bool:
        """记录外扩受阻并按站位退避；返回本次是否与上次受阻的提交游标相同。"""
        dim = _norm_dim(dimension)
        with self._lock:
            delay = _SURVEY_SPIRAL_INITIAL_COOLDOWN_S
            previous = self._survey_spiral_blocks.get(dim)
            if previous is not None:
                origin, _, old_delay = previous
                if math.hypot(pos[0] - origin[0], pos[2] - origin[2]) < _SURVEY_SPIRAL_ESCAPE_DIST:
                    delay = min(2 * old_delay, _SURVEY_SPIRAL_MAX_COOLDOWN_S)
            self._survey_spiral_blocks[dim] = (pos, self._clock() + delay, delay)
            cur = self._spiral_cursor.get(dim)
            cursor = (cur["ring"], cur["sector"]) if cur is not None else (0, 0)
            repeated = self._survey_spiral_failed_cursors.get(dim) == cursor
            self._survey_spiral_failed_cursors[dim] = cursor
            return repeated

    def is_survey_spiral_blocked(self, pos: Any, *, dimension: str, prune: bool = True) -> bool:
        """同维度水平离开 32 格解禁；只读检查不清记录，原地到期保留退避。"""
        dim = _norm_dim(dimension)
        with self._lock:
            blocked = self._survey_spiral_blocks.get(dim)
            if blocked is None:
                return False
            blocked_pos, until, _ = blocked
            try:
                current_pos = point3(pos)
            except Replan:
                current_pos = None
            if current_pos is not None:
                dx, dz = current_pos[0] - blocked_pos[0], current_pos[2] - blocked_pos[2]
                if math.hypot(dx, dz) >= _SURVEY_SPIRAL_ESCAPE_DIST:
                    if prune:
                        del self._survey_spiral_blocks[dim]
                    return False
            active = self._clock() < until
            if active and prune and current_pos is not None and math.dist(current_pos, blocked_pos) >= 6.0:
                card_hit("C-306", "已达到旧六格解封门槛，水平未离开32格，继续挂起体检")
            return active

    def clear_survey_spiral_block(self, *, dimension: str) -> None:
        dim = _norm_dim(dimension)
        with self._lock:
            self._survey_spiral_blocks.pop(dim, None)
            self._survey_spiral_failed_cursors.pop(dim, None)

    def record_void_edge(self, pos: Any, *, dimension: str = "overworld") -> bool:
        """记录虚空/悬崖边界点（每维度上限 64 点，12 格内去重）。"""
        dim = _norm_dim(dimension)
        x, z = _extract_xz(pos)
        pt = (math.floor(x), math.floor(z))
        with self._lock:
            edges = self._void_edges.setdefault(dim, {})
            if pt in edges:
                # An exact observation upgrades a legacy hint without inserting a duplicate.
                edges[pt] = True
                return False
            if len(edges) >= 64 or any(math.hypot(pt[0] - ex, pt[1] - ez) <= 12.0 for ex, ez in edges):
                return False
            edges[pt] = True
            return True

    def prune_void_edges_near(self, pos: Any, *, dimension: str = "overworld", radius: float = 10.0) -> None:
        """Prune nearby legacy hints; verified void needs solid evidence in the same column."""
        dim = _norm_dim(dimension)
        x, z = _extract_xz(pos)
        column = (math.floor(x), math.floor(z))
        with self._lock:
            if not (edges := self._void_edges.get(dim)):
                return
            kept = {
                pt: verified for pt, verified in edges.items()
                if (verified and pt != column) or math.hypot(x - pt[0], z - pt[1]) > radius
            }
            if len(kept) == len(edges):
                return
            self._void_edges[dim] = kept
        card_hit("C-366", "实地观测清除附近虚空误标")

    def void_edges(self, *, dimension: str = "overworld") -> list[tuple[int, int]]:
        """返回指定维度已记录虚空边界点列表的防御性副本。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return list(self._void_edges.get(dim, ()))

    def is_near_void_edge(self, pos: Any, *, dimension: str = "overworld", margin: float = 12.0) -> bool:
        """判断给定平面位置是否靠近已记录的虚空边界点。"""
        try:
            x, z = _extract_xz(pos)
        except ValueError:
            return False
        dim = _norm_dim(dimension)
        lim = float(margin)
        with self._lock:
            return any(math.hypot(x - ex, z - ez) < lim for ex, ez in self._void_edges.get(dim, ()))

    def crosses_void_edge(self, start: Point3, end: Point3, *, margin: float = 8) -> bool:
        """Check the whole Overworld bearing against known edge points, not just its endpoint."""
        x, _, z = start
        dx, dz = end[0] - x, end[2] - z
        length_sq = dx * dx + dz * dz
        with self._lock:
            for ex, ez in self._void_edges.get("overworld", ()):
                rx, rz = ex + 0.5 - x, ez + 0.5 - z
                t = max(0, min(1, (rx * dx + rz * dz) / length_sq)) if length_sq else 0
                if (rx - t * dx) ** 2 + (rz - t * dz) ** 2 < margin ** 2:
                    return True
        return False

    def record_blocked_region(self, skill_name: str, chunk: tuple, *, ttl_s: float = 120.0) -> None:
        """记录指定技能在目标区块上的临时受阻标记（带 TTL 冷却）。"""
        key = (str(skill_name).strip(), tuple(int(v) for v in chunk))
        with self._lock:
            self._blocked_regions[key] = float(self._clock()) + max(0.0, float(ttl_s))

    def is_region_blocked(self, skill_name: str, chunk: tuple) -> bool:
        """判断指定技能在目标区块的受阻冷却是否仍有效；过期则清理并返回 `False`。"""
        key = (str(skill_name).strip(), tuple(int(v) for v in chunk))
        with self._lock:
            expires_at = self._blocked_regions.get(key)
            if expires_at is None:
                return False
            if float(self._clock()) >= expires_at:
                self._blocked_regions.pop(key, None)
                return False
            return True

    def record_scout_stall(self, origin: Sequence[float], heading: int, *, dimension: str) -> None:
        """只在本次会话中冷却早停航向，不写检查点。"""
        dim, pos = _norm_dim(dimension), point3(origin)
        with self._lock:
            self._scout_stalls.append((self._clock() + 60.0, dim, pos, heading))

    def scout_stalled_headings(self, origin: Sequence[float], *, dimension: str) -> set[int]:
        x, y, z = point3(origin)
        dim = _norm_dim(dimension)
        with self._lock:
            now = self._clock()
            while self._scout_stalls and self._scout_stalls[0][0] <= now:
                self._scout_stalls.popleft()
            # 下滑几格仍可能在同一崖坡；不把局部失败扩散到远处或另一维度。
            return {
                heading for _, d, (sx, sy, sz), heading in self._scout_stalls
                if d == dim and abs(y - sy) <= 5.0 and math.hypot(x - sx, z - sz) <= 6.0
            }

    def _camp_has_recovery_kit_locked(self, dim: str) -> bool:
        camp = self._camps.get(dim)
        if camp is None or (camp.get("chest") is None and not camp.get("chests")):
            return False
        kit = camp.get("restart_kit")
        tagged = kit["items"] if kit is not None else {}
        if any(count > tagged.get(name, 0) and _is_recovery_kit_item(name)
               for name, count in camp["stored_items"].items()):
            return True
        for role, items in camp["chest_items"].items():
            reserved = tagged if kit is not None and _camp_role_cell(camp, role) == kit["cell"] else {}
            if any(count > reserved.get(name, 0) and _is_recovery_kit_item(name) for name, count in items.items()):
                return True
        return False

    def shelter_works(self, *, dimension: str, server: str | None) -> tuple[ShelterWork, ...]:
        scope = (_norm_dim(dimension), server)
        with self._lock:
            return tuple(replace(work, confirmed=work.confirmed.copy())
                         for (dim, host, _), work in self._shelter_work.items()
                         if (dim, host) == scope)

    def record_shelter_work(self, work: ShelterWork, *, dimension: str, server: str | None) -> None:
        with self._lock:
            self._shelter_work[_norm_dim(dimension), server, work.center] = replace(
                work, confirmed=work.confirmed.copy(),
            )

    def confirm_shelter_cell(self, center: Cell, cell: Cell, *, dimension: str, server: str | None) -> None:
        with self._lock:
            self._shelter_work[_norm_dim(dimension), server, center].confirmed.add(cell)

    def clear_shelter_work(self, center: Cell, *, dimension: str, server: str | None) -> None:
        with self._lock:
            self._shelter_work.pop((_norm_dim(dimension), server, center), None)

    def record_mine_shelter_exit(
        self, scope: tuple[str, int, int], center: Cell, plugs: tuple[Cell, ...], *, reopened: bool = False,
    ) -> None:
        """Keep the current shelter's removable uphill plugs scoped to this life and dimension."""
        with self._lock:
            if plugs or reopened:
                self._mine_shelter_exit = scope, center, plugs
            elif (saved := self._mine_shelter_exit) is not None and saved[:2] == (scope, center):
                self._mine_shelter_exit = None

    def mine_shelter_exit(self, scope: tuple[str, int, int], center: Cell) -> tuple[Cell, ...]:
        with self._lock:
            saved = self._mine_shelter_exit
            return saved[2] if saved is not None and saved[:2] == (scope, center) else ()

    def mine_shelter_reopened(self, scope: tuple[str, int, int], center: Cell) -> bool:
        with self._lock:
            return self._mine_shelter_exit == (scope, center, ())

    def _nearby_barren_areas_locked(self, pos: Cell) -> Iterable[tuple[int, Cell, _BarrenArea]]:
        for origin, area in self._barren_areas.items():
            dist_sq = _horizontal_dist_sq(pos, origin)
            # A completed migration should not send the player away from the new shore.
            if dist_sq <= _BARREN_AREA_RADIUS_SQ and (
                area.arrival is None or dist_sq <= _horizontal_dist_sq(pos, area.arrival)
            ):
                yield dist_sq, origin, area

    def _add_barren_area_locked(self, origin: Cell) -> _BarrenArea:
        if len(self._barren_areas) >= _BARREN_AREA_LIMIT:
            # Evict the oldest partial area first; never evict the in-flight source.
            oldest = min(
                (cell for cell in self._barren_areas if cell != self._active_barren_origin),
                key=lambda cell: self._barren_areas[cell].confirmed,
            )
            del self._barren_areas[oldest]
        area = self._barren_areas[origin] = _BarrenArea({})
        return area

    def record_barren_evidence(self, pos: Any, predicate: str) -> bool:
        """Record one Overworld miss; return True only when it confirms a new area."""
        if predicate not in _BARREN_PREDICATES:
            return False
        cell = block_cell(pos)
        with self._lock:
            nearest: _BarrenArea | None = None
            best_dist_sq = _BARREN_AREA_RADIUS_SQ + 1
            for dist_sq, _, area in self._nearby_barren_areas_locked(cell):
                if area.confirmed:
                    return False
                if dist_sq < best_dist_sq and all(
                    _horizontal_dist_sq(cell, sample) <= _BARREN_AREA_RADIUS_SQ
                    for sample in area.evidence.values()
                ):
                    nearest, best_dist_sq = area, dist_sq
            if nearest is None:
                nearest = self._add_barren_area_locked(cell)
            if predicate in nearest.evidence:
                return False
            nearest.evidence[predicate] = cell
            self.checkpoint_revision += 1
            return nearest.confirmed

    def barren_migration_origin(self, pos: Any) -> Cell | None:
        """Resume an Overworld migration in range, otherwise find a confirmed local source."""
        cell = block_cell(pos)
        with self._lock:
            active = self._active_barren_origin
            if active is not None and _horizontal_dist_sq(cell, active) <= BARREN_MIGRATION_RANGE ** 2:
                return active
            nearest = min(
                ((dist_sq, origin) for dist_sq, origin, area in self._nearby_barren_areas_locked(cell)
                 if area.confirmed),
                default=None,
            )
            return nearest[1] if nearest is not None else None

    def barren_migration_arrival(self, origin: Cell) -> Cell | None:
        """A prior dry arrival is a useful bearing after respawning at the source."""
        with self._lock:
            area = self._barren_areas.get(origin)
            return area.arrival if area is not None else None

    def start_barren_migration(self, origin: Any) -> None:
        """Persist the in-flight Overworld source before leaving it."""
        cell = block_cell(origin)
        with self._lock:
            area = self._barren_areas.get(cell)
            if area is not None and area.confirmed and self._active_barren_origin != cell:
                self._active_barren_origin = cell
                self.checkpoint_revision += 1

    def finish_barren_migration(self, origin: Any, pos: Any) -> None:
        """Commit a caller-verified dry Overworld landing for the current migration."""
        source, arrival = block_cell(origin), block_cell(pos)
        with self._lock:
            if source != self._active_barren_origin:
                return
            area = self._barren_areas[source]
            camp = self._camps.get("overworld")
            if camp is not None and math.dist(camp["pos"], arrival) <= 16:
                camp["pos"] = list(arrival)
            else:
                # Change the camp profile, not the station ledger or the bound respawn bed.
                self._camps["overworld"] = _new_camp(arrival)
            area.arrival = arrival
            self._active_barren_origin = None
            self.checkpoint_revision += 1

    def finish_startup_wood_migration(self, pos: Point3 | None = None) -> None:
        """Clear the opening trip; adopt a verified landing without changing the respawn anchor."""
        with self._lock:
            self.startup_wood_plan = None
            if pos is not None and "overworld" not in self._camps:
                self._camps["overworld"] = _new_camp(block_cell(pos))
                self.checkpoint_revision += 1

    def set_home_room(self, entry: Cell, door: Cell, forward: tuple[int, int], *, route: Sequence[Cell] = ()) -> None:
        """Publish a verified Overworld room; only the builder decides when to replace it."""
        home = _parse_home_room(entry, door, forward, route)
        if home is None:
            raise ValueError(f"非法地下据点：{entry!r}, {door!r}, {forward!r}")
        with self._lock:
            existing = self._camps.get("overworld")
            previous = existing.get("home_room") if existing is not None else None
            if previous is not None and all(previous[key] == home[key] for key in ("entry", "door", "forward")):
                if not previous["route"] and home["route"]:
                    existing["home_room"] = home
                    self.checkpoint_revision += 1
                return
            camp = _new_camp(tuple(home["entry"]))
            camp["mine_entry"] = list(home["entry"])
            camp["home_room"] = home
            self._camps["overworld"] = camp
            self.checkpoint_revision += 1
        card_hit("C-1241", "固定地下据点及其地表井口已记入主营地")

    def get_home_room(self) -> dict[str, Any] | None:
        """Return a defensive copy of the active Overworld room geometry."""
        with self._lock:
            home = self._camps.get("overworld", {}).get("home_room")
            return _copy_home_room(home) if home is not None else None

    def set_camp(
        self,
        pos: Any,
        *,
        dimension: str = "overworld",
        chest: Any = None,
        bed: Any = None,
        furnace: Any = None,
        crafting_table: Any = None,
        stored_items: Optional[Mapping[str, int]] = None,
        shelter_tier: Optional[int] = None,
        chests: Optional[Mapping[str, Any]] = None,
        mine_entry: Any = None,
        kit_depleted: Optional[bool] = None,
        chest_role: Optional[str] = None,
    ) -> dict[str, Any]:
        """创建或更新指定维度的主营地档案（兼容旧单箱与三区仓库），同步登记非空工作站并返回防御性副本。"""
        dim = _norm_dim(dimension)
        pos_cell = block_cell(pos)
        station_updates: dict[str, Cell] = {}
        for kind, raw_val in (
            ("chest", chest),
            ("bed", bed),
            ("furnace", furnace),
            ("crafting_table", crafting_table),
        ):
            if raw_val is not None:
                station_updates[kind] = block_cell(raw_val)
        chest_updates: dict[str, Cell] = {}
        if isinstance(chests, Mapping):
            for role, raw_pos in chests.items():
                rname = str(role).strip().lower()
                if _is_camp_chest_role(rname) and raw_pos is not None:
                    chest_updates[rname] = block_cell(raw_pos)
        norm_role = str(chest_role).strip().lower() if chest_role else None
        if _is_camp_chest_role(norm_role) and "chest" in station_updates:
            chest_updates[norm_role] = station_updates["chest"]
        mine_cell = block_cell(mine_entry) if mine_entry is not None else None
        if shelter_tier is not None and (isinstance(shelter_tier, bool) or int(shelter_tier) not in (0, 1, 2)):
            raise ValueError(f"shelter_tier 必须为 0/1/2；收到 {shelter_tier!r}")
        with self._lock:
            existing = self._camps.get(dim)
            home = existing.get("home_room") if existing is not None else None
            if home is not None and list(pos_cell) != home["entry"]:
                # Keep the active room's geometry, fixtures and stock, but retain a
                # verified shelter tier upgrade from an explicit remote update.
                if shelter_tier is not None and (tier := int(shelter_tier)) > existing["shelter_tier"]:
                    existing["shelter_tier"] = tier
                    self.checkpoint_revision += 1
                    card_hit("C-1360", "保留远端验收的避难所等级升级，不覆盖室内据点")
                return _copy_camp(existing)
            camp = _copy_camp(existing) if existing is not None else _new_camp(pos_cell)
            camp["pos"] = list(pos_cell)
            for kind, cell in station_updates.items():
                camp[kind] = list(cell)
                self._record_station_locked(kind, cell, dim, scope="camp")
            for rname, cell in chest_updates.items():
                camp["chests"][rname] = list(cell)
                self._record_station_locked("chest", cell, dim, scope="camp")
            if "chest" in station_updates and "kit" not in camp["chests"] and norm_role is None:
                camp["chests"]["kit"] = list(station_updates["chest"])
            if existing is not None and (kit := existing.get("restart_kit")) is not None:
                old_cell = kit["cell"]
                if ("chest" in station_updates and norm_role is None and "kit" not in chest_updates
                        and existing["chest"] == existing["chests"].get("kit") == old_cell):
                    # An unlabeled replacement of the legacy primary also moves its kit role.
                    camp["chests"]["kit"] = list(station_updates["chest"])
                elif "chest" not in station_updates and existing["chest"] == old_cell:
                    if "kit" in chest_updates:
                        camp["chest"] = list(chest_updates["kit"])
                    elif "kit" not in camp["chests"] and old_cell not in camp["chests"].values():
                        # If the fallback primary's role moved, follow its new coordinate.
                        for role, cell in chest_updates.items():
                            if _camp_role_cell(existing, role) == old_cell:
                                camp["chest"] = list(cell)
                                break
                if _camp_primary_chest(camp) != old_cell:
                    _clear_replaced_restart_kit(camp, existing)
            if camp["chest"] is None and camp["chests"]:
                primary = camp["chests"].get("kit") or next(iter(camp["chests"].values()))
                camp["chest"] = list(primary)
            if existing is not None:
                for role, old_cell, _ in _camp_chest_snapshots(existing):
                    if (new_cell := _camp_role_cell(camp, role)) is not None and tuple(new_cell) != old_cell:
                        if removed := camp["chest_items"].pop(role, None):
                            _subtract_stored_items(camp["stored_items"], removed)
                        elif len(existing["chests"]) == 1 and not existing["chest_items"]:
                            camp["stored_items"] = {}
            if shelter_tier is not None:
                camp["shelter_tier"] = max(int(camp.get("shelter_tier", 0)), int(shelter_tier))
            if mine_cell is not None:
                camp["mine_entry"] = list(mine_cell)
            if kit_depleted is not None:
                camp["kit_depleted"] = bool(kit_depleted)
            if stored_items is not None:
                normalized = _normalize_stored_items(stored_items)
                if _is_camp_chest_role(norm_role):
                    camp["chest_items"][norm_role] = normalized
                    merged: dict[str, int] = {}
                    for bucket in camp["chest_items"].values():
                        for k, v in bucket.items():
                            merged[k] = merged.get(k, 0) + v
                    camp["stored_items"] = merged
                else:
                    camp["stored_items"] = normalized
            self._camps[dim] = camp
            if home is not None:
                if "kit" in chest_updates and (old := self._chest_at_locked(dim, chest_updates["kit"])):
                    if old.invalid_reason == "missing_block":
                        # A newly confirmed chest at the fixed slot has no known stock.
                        del self._chests[dim, old.cells[0]]
                if camp != existing:
                    self.checkpoint_revision += 1
            self._seed_camp_chests_locked(dim, camp)
            if stored_items is not None and _is_camp_chest_role(norm_role):
                self.update_camp_stored(stored_items, dimension=dim, role=norm_role)
            return _copy_camp(camp)

    def get_camp(self, *, dimension: str = "overworld") -> Optional[dict[str, Any]]:
        """返回指定维度主营地档案的防御性副本，不存在时返回 `None`。"""
        dim = _norm_dim(dimension)
        with self._lock:
            camp = self._camps.get(dim)
            return _copy_camp(camp) if camp is not None else None

    def update_camp_stored(
        self,
        stored_items: Mapping[str, int],
        *,
        dimension: str = "overworld",
        role: Optional[str] = None,
        source: str = "observed",
    ) -> None:
        """更新指定维度主营地的箱内存储物品清单，按仓位聚合。"""
        dim = _norm_dim(dimension)
        normalized = _normalize_stored_items(stored_items)
        norm_role = str(role).strip().lower() if role else None
        with self._lock:
            camp = self._camps.get(dim)
            if camp is None:
                return
            roles = list(_camp_chest_snapshots(camp))
            if norm_role is None and len({cell for _, cell, _ in roles}) == 1:
                norm_role = roles[0][0]
            cell = _camp_role_cell(camp, norm_role)
            if cell is not None:
                cell = tuple(cell)
                row = self._chest_at_locked(dim, cell)
                partner = next((c for c in row.cells if c != cell), None) if row else None
                self.record_chest(cell, dimension=dim, role=norm_role, items=normalized, partner=partner, source=source)
            else:
                self._update_camp_stored_locked(camp, normalized, norm_role)

    @staticmethod
    def _update_camp_stored_locked(camp, normalized: dict[str, int], role: str | None) -> None:
        if not _is_camp_chest_role(role):
            camp["stored_items"] = normalized
            return
        camp["chest_items"][role] = normalized
        merged: dict[str, int] = {}
        for bucket in camp["chest_items"].values():
            for name, count in bucket.items():
                merged[name] = merged.get(name, 0) + count
        camp["stored_items"] = merged
        if (kit := camp.get("restart_kit")) is not None and _camp_role_cell(camp, role) == kit["cell"]:
            clamped = {name: min(count, normalized[name]) for name, count in kit["items"].items()
                       if name in normalized}
            if clamped:
                kit["items"] = clamped
            else:
                camp.pop("restart_kit")

    def update_camp_restart_kit(self, cell: Cell, items: Mapping[str, int]) -> None:
        """Replace the reservation for the primary Overworld box with confirmed stock."""
        parsed_cell = _parse_cell(cell)
        if parsed_cell is None:
            return
        normalized = _normalize_stored_items(items)
        target = list(parsed_cell)
        with self._lock:
            camp = self._camps.get("overworld")
            if camp is None or _camp_primary_chest(camp) != target:
                return
            if normalized:
                camp["restart_kit"] = {"cell": target, "items": normalized, "stocked_at": float(self._clock())}
            else:
                camp.pop("restart_kit", None)

    def set_camp_kit_depleted(self, depleted: bool, *, dimension: str = "overworld") -> None:
        """设置指定维度营地热备是否耗尽标记。"""
        dim = _norm_dim(dimension)
        with self._lock:
            camp = self._camps.get(dim)
            if camp is not None:
                camp["kit_depleted"] = bool(depleted)

    def camp_has_recovery_kit(self, *, dimension: str = "overworld") -> bool:
        """判断指定维度主营地箱子中是否存有基础恢复物资（镐/剑/盾/护甲/可食用食物）。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return self._camp_has_recovery_kit_locked(dim)

    def get_mine_shaft(self, *, dimension: str = "overworld") -> Optional[dict[str, Any]]:
        """返回指定维度主矿井档案的防御性副本，未记录时返回 `None`。"""
        dim = _norm_dim(dimension)
        with self._lock:
            shaft = self._mine_shafts.get(dim)
            return _copy_shaft(shaft) if shaft is not None else None

    def mine_network(self, *, dimension: str = "overworld") -> list[dict[str, Any]]:
        """返回该维度所有实走矿道段（下阶/横巷/深井）的防御性副本。"""
        dim = _norm_dim(dimension)
        with self._lock:
            return [_copy_mine_segment(seg) for seg in self._mine_network.get(dim, ())]

    def remember_mine_segment(
        self, entry: Any, *, dimension: str = "overworld", lowest_pos: Any = None,
        lowest_y: Optional[int] = None, route: Sequence[Sequence[int]] = (),
        wet: bool = False, now: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """记录一段实走干阶/横巷；与已有段相接时合并成一张矿道网。"""
        dim = _norm_dim(dimension)
        entry_cell = block_cell(entry)
        cells = tuple(block_cell(cell) for cell in route)
        if cells and cells[0] != entry_cell:
            cells = (entry_cell, *cells)
        terminal = cells[-1] if cells else (
            block_cell(lowest_pos) if lowest_pos is not None else entry_cell
        )
        depth = (_require_int(lowest_y, "最低Y坐标") if lowest_y is not None
                 else min(cell[1] for cell in cells) if cells else terminal[1])
        if len(cells) < 2 and depth >= entry_cell[1]:
            return None
        wall = time.time() if now is None else float(now)
        with self._lock:
            segments = self._mine_network.setdefault(dim, [])
            for index, old in enumerate(segments):
                if not _segment_connected(old, entry_cell, cells):
                    continue
                merged = _merge_mine_segment(old, entry_cell, cells)
                if merged is None and tuple(old["entry"]) == entry_cell:
                    # Two entry-only records of the same shaft: keep one, prefer the deeper anchor.
                    merged = dict(old)
                    if cells:
                        merged["route"] = cells
                        merged["lowest_pos"] = terminal
                    elif depth <= int(old["lowest_y"]):
                        merged["lowest_pos"] = terminal
                    merged["lowest_y"] = min(int(old["lowest_y"]), depth)
                if merged is None:
                    continue
                merged["walked_at"] = wall
                merged["wet"] = bool(old.get("wet") or wet)
                merged["lowest_y"] = min(int(merged["lowest_y"]), depth)
                merged["diamond"] = merged["lowest_y"] <= _MINE_DIAMOND_Y
                merged["blocked_stage"], merged["blocked_until"] = "", 0.0
                segments[index] = merged
                if tuple(old["entry"]) != entry_cell:
                    card_hit("C-1509", "新井与旧矿道踏格相接，合并成一张可复用矿道网")
                return _copy_mine_segment(merged)
            segment = {
                "entry": entry_cell, "lowest_y": int(depth), "lowest_pos": terminal,
                "route": cells, "walked_at": wall, "diamond": int(depth) <= _MINE_DIAMOND_Y,
                "wet": bool(wet), "blocked_stage": "", "blocked_until": 0.0,
            }
            segments.append(segment)
            self._mine_network[dim] = _trim_mine_network(segments)
            return _copy_mine_segment(segment)

    def touch_mine_segment(
        self, entry: Any, *, dimension: str = "overworld", now: Optional[float] = None,
    ) -> bool:
        """标记这一段刚被实走通过，并解除其段级受阻冷却。"""
        dim, cell = _norm_dim(dimension), block_cell(entry)
        wall = time.time() if now is None else float(now)
        with self._lock:
            for segment in self._mine_network.get(dim, ()):
                if tuple(segment["entry"]) == cell:
                    segment["walked_at"] = wall
                    segment["blocked_stage"], segment["blocked_until"] = "", 0.0
                    return True
            return False

    def mark_mine_segment_blocked(
        self, entry: Any, *, dimension: str = "overworld", stage: str = "surface",
        ttl_s: float = 120.0, now: Optional[float] = None,
    ) -> bool:
        """只冷却受阻的那一段：地表路线 / 井口塌了 / 井内有水或岩浆。"""
        if stage not in _MINE_SEGMENT_STAGES:
            raise ValueError(f"非法矿道受阻段: {stage!r}")
        dim, cell = _norm_dim(dimension), block_cell(entry)
        wall = time.time() if now is None else float(now)
        with self._lock:
            for segment in self._mine_network.get(dim, ()):
                if tuple(segment["entry"]) == cell:
                    segment["blocked_stage"] = stage
                    segment["blocked_until"] = wall + max(0.0, float(ttl_s))
                    segment["wet"] = segment.get("wet", False) or stage.startswith("inside_water")
                    return True
            return False

    def mine_tread_recorded(self, pos: Any, *, dimension: str = "overworld") -> bool:
        """快速判断一格是否属于任一实走矿道段（不复制整张网）。"""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        with self._lock:
            for segment in self._mine_network.get(dim, ()):
                if int(segment["entry"][1]) - cell[1] < 6:
                    continue  # The top few treads are still the entrance, not a deep mine.
                if cell in (segment.get("route") or ()):
                    return True
                if int(segment["lowest_y"]) <= cell[1] and block_cell(segment["lowest_pos"]) == cell:
                    return True
            return False

    def select_mine_shaft(
        self, pos: Any, *, dimension: str = "overworld", max_distance: float = 256.0,
        include_blocked: bool = False, now: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """挑一段已实走的矿道：先按 64 格距离分桶，越深越好，同深优先最近走通。"""
        dim, cell = _norm_dim(dimension), block_cell(pos)
        wall = time.time() if now is None else float(now)
        with self._lock:
            candidates: list[tuple[tuple[float, int, float, float], dict[str, Any]]] = []
            for segment in self._mine_network.get(dim, ()):
                route = segment.get("route") or ()
                if len(route) < 2 and int(segment["lowest_y"]) >= segment["entry"][1]:
                    continue  # An entry-only marker is not a usable descent.
                if not include_blocked and float(segment.get("blocked_until", 0.0)) > wall:
                    continue
                entry = segment["entry"]
                distance = math.dist(cell, (entry[0] + 0.5, entry[1], entry[2] + 0.5))
                if distance > float(max_distance):
                    continue
                key = (distance // 64.0, int(segment["lowest_y"]),
                       -float(segment.get("walked_at", 0.0)), distance)
                candidates.append((key, segment))
            if not candidates:
                return None
            return _copy_mine_segment(min(candidates, key=lambda row: row[0])[1])

    def get_diamond_camp(self, *, dimension: str = "overworld") -> Optional[dict[str, Any]]:
        """返回已核验的钻石层营地（位置、井道、来路、横巷），未登记时 `None`。"""
        dim = _norm_dim(dimension)
        with self._lock:
            camp = self._diamond_camps.get(dim)
            return _copy_diamond_camp(camp) if camp is not None else None

    def set_diamond_camp(
        self, pos: Any, *, dimension: str = "overworld", shaft_entry: Any = None,
        depth: Optional[int] = None, heading: Sequence[int] = (1, 0),
        route: Sequence[Sequence[int]] = (), tunnel: Sequence[Sequence[int]] = (),
        stations: Optional[Mapping[str, Any]] = None, sealed: bool = True,
    ) -> dict[str, Any]:
        """创建/覆盖钻石层营地；路线必须把井口连到营地，横巷必须在同一层连通。"""
        dim = _norm_dim(dimension)
        cell = block_cell(pos)
        depth_y = _require_int(depth, "营地深度") if depth is not None else int(cell[1])
        if not _DIAMOND_CAMP_MIN_Y <= depth_y <= _DIAMOND_CAMP_MAX_Y:
            raise ValueError(f"钻石层营地深度须在 {_DIAMOND_CAMP_MIN_Y}..{_DIAMOND_CAMP_MAX_Y}；收到 {depth_y!r}")
        if depth_y != cell[1]:
            raise ValueError(f"营地深度 {depth_y!r} 与位置 Y={cell[1]!r} 不符")
        head = _parse_heading(heading)
        if head is None:
            raise ValueError(f"非法营地朝向: {heading!r}")
        entry = block_cell(shaft_entry) if shaft_entry is not None else None
        route_cells = _camp_cells(list(route), stair=True)
        if route:
            if route_cells is None or len(route_cells) < 2 or route_cells[-1] != cell:
                raise ValueError("营地来路必须是一条连到营地落脚格的唯一格链")
            if entry is not None and route_cells[0] != entry:
                raise ValueError("营地来路须从登记的井口开始")
            entry = route_cells[0] if entry is None else entry
            if len(set(route_cells)) != len(route_cells):
                raise ValueError("营地来路存在重复格")
        tunnel_cells = _camp_cells(list(tunnel), level=cell[1])
        if tunnel and (tunnel_cells is None or tunnel_cells[0] != cell):
            raise ValueError("营地横巷须从营地落脚格开始，且保持同层连通")
        station_cells = _camp_station_cells(stations)
        now = time.time()
        record = _build_diamond_camp(
            cell, depth=depth_y, heading=head, shaft_entry=entry, route=route_cells or (),
            tunnel=tunnel_cells or (), stations=station_cells, sealed=bool(sealed),
            created_at=now, updated_at=now,
        )
        with self._lock:
            existing = self._diamond_camps.get(dim)
            if existing is not None:
                record["created_at"] = float(existing.get("created_at", now))
            self._diamond_camps[dim] = record
            if entry is not None and route_cells:
                # The camp and its descent route live in the same mine network.
                self.remember_mine_segment(
                    entry, dimension=dim, lowest_y=depth_y, lowest_pos=cell, route=route_cells,
                )
            self.checkpoint_revision += 1
            return _copy_diamond_camp(record)

    def update_diamond_camp(
        self, *, dimension: str = "overworld", pos: Any = None, depth: Optional[int] = None,
        heading: Optional[Sequence[int]] = None, route: Optional[Sequence[Sequence[int]]] = None,
        tunnel: Optional[Sequence[Sequence[int]]] = None, stations: Optional[Mapping[str, Any]] = None,
        sealed: Optional[bool] = None,
    ) -> Optional[dict[str, Any]]:
        """增量更新营地落脚、来路或横巷；未登记时返回 `None`。"""
        dim = _norm_dim(dimension)
        with self._lock:
            existing = self._diamond_camps.get(dim)
            if existing is None:
                return None
            cell = block_cell(pos) if pos is not None else block_cell(existing["pos"])
            depth_y = _require_int(depth, "营地深度") if depth is not None else int(existing["depth"])
            if depth_y != cell[1] or not _DIAMOND_CAMP_MIN_Y <= depth_y <= _DIAMOND_CAMP_MAX_Y:
                raise ValueError("营地深度须等于落脚格 Y 且在允许的钻石层范围")
            head = _parse_heading(heading) if heading is not None else list(existing["heading"])
            if head is None:
                raise ValueError(f"非法营地朝向: {heading!r}")
            route_cells = (_camp_cells(list(route), stair=True) if route is not None
                           else tuple(map(tuple, existing["route"])))
            if route_cells is None or (route_cells and (len(route_cells) < 2 or route_cells[-1] != cell)):
                raise ValueError("营地来路必须是一条连到营地落脚格的唯一格链")
            tunnel_cells = (_camp_cells(list(tunnel), level=cell[1]) if tunnel is not None
                            else tuple(map(tuple, existing["tunnel"])))
            if tunnel is not None and (not tunnel_cells or tunnel_cells[0] != cell):
                raise ValueError("营地横巷须从营地落脚格开始，且保持同层连通")
            stations_cells = (_camp_station_cells(stations) if stations is not None
                              else {str(k): tuple(v) for k, v in (existing.get("stations") or {}).items()})
            record = _build_diamond_camp(
                cell, depth=depth_y, heading=head, shaft_entry=existing.get("shaft_entry"),
                route=route_cells or (), tunnel=tunnel_cells or (), stations=stations_cells,
                sealed=existing.get("sealed", True) if sealed is None else bool(sealed),
                created_at=float(existing.get("created_at", 0.0)), updated_at=time.time(),
            )
            self._diamond_camps[dim] = record
            self.checkpoint_revision += 1
            return _copy_diamond_camp(record)

    @property
    def primary_mine_shaft(self) -> Optional[dict[str, Any]]:
        """主世界主矿井档案的防御性副本，未记录时返回 `None`。"""
        return self.get_mine_shaft(dimension="overworld")

    def remember_diamond_spine(
        self, entry: Cell, route: Sequence[Cell], *, face: Sequence[Cell] = (), dimension: str = "overworld",
    ) -> bool:
        """Save confirmed level treads without moving the shaft's bottom anchor."""
        with self._lock:
            shaft = self._mine_shafts.get(_norm_dim(dimension))
            if shaft is None or tuple(shaft["entry"]) != entry:
                return False
            bottom = tuple(shaft["lowest_pos"])
            spine = _parse_diamond_spine(route, bottom) if len(route) > 1 else None
            if spine is None and tuple(route) != (bottom,):
                return False
            if face:
                tail = _parse_diamond_spine(face, route[-1])
                if tail is None or set(route[:-1]).intersection(tail):
                    return False
                shaft["diamond_face"] = tail
            else:
                shaft.pop("diamond_face", None)
            if spine:
                shaft["diamond_spine"] = spine
            return True

    def set_mine_shaft(
        self,
        entry: Any,
        *,
        dimension: str = "overworld",
        lowest_y: Optional[int] = None,
        lowest_pos: Any = None,
        heading: Sequence[int] = (1, 0),
        branch_index: Optional[Mapping[str, int]] = None,
        route: Sequence[Sequence[int]] = (),
        promote: bool = False,
    ) -> dict[str, Any]:
        """登记一段实走矿井；主井只在更深（或显式 `promote`）时被替换。"""
        dim = _norm_dim(dimension)
        entry_cell = block_cell(entry)
        low_cell = block_cell(lowest_pos) if lowest_pos is not None else entry_cell
        low_y = _require_int(lowest_y, "最低Y坐标") if lowest_y is not None else int(low_cell[1])
        head = _parse_heading(heading)
        if head is None:
            raise ValueError(f"非法矿井朝向: {heading!r}")
        norm_branches: dict[str, int] = {}
        if branch_index is not None:
            if not isinstance(branch_index, Mapping):
                raise ValueError(f"非法支道索引映射: {branch_index!r}")
            for raw_k, raw_v in branch_index.items():
                if isinstance(raw_k, bool) or isinstance(raw_k, float):
                    raise ValueError(f"非法支道层键: {raw_k!r}")
                try:
                    lvl = int(raw_k)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"非法支道层键: {raw_k!r}") from exc
                cnt = _require_int(raw_v, "支道计数")
                if cnt < 0:
                    raise ValueError(f"非法支道计数: {raw_v!r}")
                norm_branches[str(lvl)] = cnt
        shaft: dict[str, Any] = {
            "entry": list(entry_cell),
            "lowest_y": low_y,
            "lowest_pos": list(low_cell),
            "heading": head,
            "branch_index": norm_branches,
        }
        if route:
            cells = _parse_shaft_route(route, entry_cell)
            if cells is None or cells[-1] != low_cell:
                raise ValueError("矿井路线必须连接井口与实走最低点")
            shaft["route"] = cells
        with self._lock:
            self.remember_mine_segment(
                entry_cell, dimension=dim, lowest_y=low_y, lowest_pos=low_cell,
                route=shaft.get("route", ()),
            )
            existing = self._mine_shafts.get(dim)
            record = shaft
            if existing is None or promote:
                self._mine_shafts[dim] = shaft
            elif tuple(existing["entry"]) == entry_cell:
                merged = dict(existing)
                if low_y <= int(existing["lowest_y"]):
                    merged["lowest_y"], merged["lowest_pos"] = low_y, list(low_cell)
                    if cells := shaft.get("route"):
                        merged["route"] = cells
                        merged.pop("diamond_spine", None)
                        merged.pop("diamond_face", None)
                elif shaft.get("route") and (
                    not existing.get("route") or shaft["route"][-1][1] < existing["route"][-1][1]
                ):
                    merged["route"] = shaft["route"]
                merged["heading"] = head
                if branch_index is not None:
                    merged["branch_index"] = norm_branches
                self._mine_shafts[dim] = merged
                record = merged
            elif low_y <= int(existing["lowest_y"]):
                # Only a same-depth or deeper walked shaft displaces the recorded primary.
                self._mine_shafts[dim] = shaft
            self.checkpoint_revision += 1
            return _copy_shaft(record)

    def update_mine_shaft(
        self,
        *,
        dimension: str = "overworld",
        lowest_y: Optional[int] = None,
        lowest_pos: Any = None,
        heading: Optional[Sequence[int]] = None,
        branch_level: Optional[int] = None,
        branch_idx: Optional[int] = None,
        route: Sequence[Sequence[int]] = (),
    ) -> Optional[dict[str, Any]]:
        """增量更新主矿井的最低点、朝向或支道进度，不存在时返回 `None`。"""
        dim = _norm_dim(dimension)
        new_low_y = _require_int(lowest_y, "最低Y坐标") if lowest_y is not None else None
        lp = block_cell(lowest_pos) if lowest_pos is not None else None
        parsed_heading: Optional[list[int]] = None
        if heading is not None:
            parsed_heading = _parse_heading(heading)
            if parsed_heading is None:
                raise ValueError(f"非法矿井朝向: {heading!r}")
        parsed_branch_level: Optional[int] = None
        parsed_branch_idx: Optional[int] = None
        if branch_level is not None and branch_idx is not None:
            parsed_branch_level = _require_int(branch_level, "支道层Y坐标")
            parsed_branch_idx = _require_int(branch_idx, "支道索引")
            if parsed_branch_idx < 0:
                raise ValueError(f"非法支道索引: {branch_idx!r}")
        with self._lock:
            existing = self._mine_shafts.get(dim)
            if existing is None:
                return None
            if route:
                cells = _parse_shaft_route(route, tuple(existing["entry"]))
                if cells is None or cells[-1] != lp:
                    raise ValueError("矿井路线必须连接井口与实走最低点")
                saved = existing.get("route")
                if not saved or cells[-1][1] < saved[-1][1]:
                    existing["route"] = cells
            old_bottom = tuple(existing["lowest_pos"])
            if new_low_y is not None and new_low_y < int(existing["lowest_y"]):
                existing["lowest_y"] = new_low_y
                if lp is not None:
                    existing["lowest_pos"] = list(lp)
            elif lp is not None and lp[1] < min(int(existing["lowest_y"]), int(existing["lowest_pos"][1])):
                existing["lowest_pos"] = list(lp)
                existing["lowest_y"] = int(lp[1])
            elif lp is not None and lp[1] < int(existing["lowest_pos"][1]):
                existing["lowest_pos"] = list(lp)
            if lp is not None and old_bottom != tuple(existing["lowest_pos"]):
                existing.pop("diamond_spine", None)
                existing.pop("diamond_face", None)
            if parsed_heading is not None:
                existing["heading"] = parsed_heading
            if parsed_branch_level is not None and parsed_branch_idx is not None:
                existing["branch_index"][str(parsed_branch_level)] = parsed_branch_idx
            self.remember_mine_segment(
                existing["entry"], dimension=dim, lowest_y=int(existing["lowest_y"]),
                lowest_pos=existing["lowest_pos"], route=existing.get("route", ()),
            )
            return _copy_shaft(existing)

    def next_mine_branch(self, level_y: int, *, dimension: str = "overworld") -> int:
        """分配并递增指定层高的下一个支道索引，若矿井档案不存在则自动初始化默认档案。"""
        lvl = _require_int(level_y, "矿井层高")
        dim = _norm_dim(dimension)
        key = str(lvl)
        with self._lock:
            shaft = self._mine_shafts.get(dim)
            if shaft is None:
                shaft = {
                    "entry": [0, lvl, 0],
                    "lowest_y": lvl,
                    "lowest_pos": [0, lvl, 0],
                    "heading": [1, 0],
                    "branch_index": {},
                }
                self._mine_shafts[dim] = shaft
            idx = int(shaft["branch_index"].get(key, 0))
            shaft["branch_index"][key] = idx + 1
            return idx

    def record_death(
        self,
        pos: Any,
        *,
        cause: str = "",
        lost_items: Optional[Mapping[str, int]] = None,
        dimension: str = "overworld",
        now: Optional[float] = None,
        mine_route: Sequence[Cell] = (),
    ) -> dict[str, Any]:
        """Add a death, preserving the latest eight entries in this dimension."""
        dim = _norm_dim(dimension)
        cell = block_cell(pos)
        items = _normalize_stored_items(lost_items or {})
        with self._lock:
            raw_time = self._clock() if now is None else now
            recorded_at = _finite_float(raw_time)
            if recorded_at is None:
                raise ValueError(f"非法死亡时间戳: {raw_time!r}")
            ledger = self._death_ledger.setdefault(dim, [])
            death = {
                "id": ledger[0]["id"] + 1 if ledger else 1,
                "pos": cell,
                "cause": str(cause or "").strip().lower(),
                "lost_items": {name: count for name, count in items.items() if _is_valuable_lost_item(name)},
                "lost_pickaxe": any(name.endswith("_pickaxe") for name in items),
                "recorded_at": recorded_at,
                "loaded_s": 0.0,
                "status": "pending",
                "recovered_items": {},
            }
            route = tuple(map(tuple, mine_route))
            if not route and (shaft := self._mine_shafts.get(dim)):
                route = shaft.get("route", ())
                spine = shaft.get("diamond_spine", ())
                if route and spine and route[-1] == spine[0]:
                    route = (*route, *spine[1:])
                route = route[:route.index(cell) + 1] if cell in route[1:] else ()
            if len(route) > 1 and route[-1] == cell:
                death["mine_route"] = route
            ledger.insert(0, death)
            del ledger[_DEATH_LEDGER_LIMIT:]
            if self._death_position is not None and self._death_position[2] < recorded_at:
                self._death_position = None
            self.checkpoint_revision += 1
            card_hit("C-1102", f"死亡#{death['id']}入账 {dim} {cell}: {death['lost_items']}")
            return _copy_death(death)

    def record_diamond_pick(self) -> None:
        with self._lock:
            if not self._diamond_pick_seen:
                self._diamond_pick_seen = True
                self.checkpoint_revision += 1

    def has_diamond_pick_history(self) -> bool:
        with self._lock:
            return self._diamond_pick_seen or any(
                row["lost_items"].get("diamond_pickaxe") or row["lost_items"].get("netherite_pickaxe")
                for ledger in self._death_ledger.values() for row in ledger
            )

    def death_ledger(self, *, dimension: str = "overworld") -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(map(_copy_death, self._death_ledger.get(_norm_dim(dimension), ())))

    def get_last_death(self, *, dimension: str = "overworld") -> Optional[dict[str, Any]]:
        with self._lock:
            ledger = self._death_ledger.get(_norm_dim(dimension))
            return _copy_death(ledger[0]) if ledger else None

    def observe_death_position(self, pos, *, dimension="overworld", now=None) -> None:
        """Count observed loaded intervals, not gaps through unload, logout or world changes."""
        with self._lock:
            previous = self._death_position
            dim = _norm_dim(dimension)
            if pos is None or dim not in self._death_ledger:
                self._death_position = None
                return
            seen = self._clock() if now is None else now
            here = point3(pos)
            self._death_position = dim, here, seen
            if previous is None or previous[0] != dim:
                return
            _, before, since = previous
            for death in self._death_ledger[dim]:
                if (death["status"] != "pending" or not corpse_loaded(here, death["pos"])
                        or not corpse_loaded(before, death["pos"])):
                    continue
                elapsed = seen - since
                if elapsed <= 0:
                    continue
                old = death["loaded_s"]
                death["loaded_s"] = min(CORPSE_DESPAWN_S, old + elapsed)
                if death["loaded_s"] >= CORPSE_DESPAWN_S:
                    death["status"] = "expired"
                    card_hit("C-1102", f"死亡#{death['id']}掉落累计加载300秒，已过期")
                # Periodic saves and the final checkpoint retain timer progress without saving every sample.
                if int(old // 10) != int(death["loaded_s"] // 10):
                    self.checkpoint_revision += 1

    def corpse_status(self, dimension, death_id) -> str | None:
        with self._lock:
            death = self._death(dimension, death_id)
            return death["status"] if death else None

    def corpse_remaining(self, dimension, death_id) -> float | None:
        """Seconds of loaded despawn budget left, without copying the whole ledger."""
        with self._lock:
            death = self._death(dimension, death_id)
            return None if death is None else max(0.0, CORPSE_DESPAWN_S - death["loaded_s"])

    def _death(self, dim, death_id):
        return next((d for d in self._death_ledger.get(_norm_dim(dim), ()) if d["id"] == death_id), None)

    def abandon_corpse_approach(self, dimension, death_id, *, cutoff, deadline_reached=False):
        """Record a stop-loss separately from actual item despawn."""
        with self._lock:
            death = self._death(dimension, death_id)
            if death is None or death["status"] != "pending":
                return False
            if not deadline_reached and CORPSE_DESPAWN_S - death["loaded_s"] >= cutoff:
                return False
            death["status"] = "abandoned"
            death["deferred_reason"] = f"距掉落过期不足{cutoff}秒仍未到达，放弃回收"
            self.checkpoint_revision += 1
            card_hit("C-1344", death["deferred_reason"] + "（C-1323）")
            return True

    def note_corpse_respawn(self, dimension, death_id, *, now) -> None:
        """Stamp the first respawn-priority planning pass for the pickup-time audit."""
        with self._lock:
            death = self._death(dimension, death_id)
            if death is None or death["status"] != "pending" or "respawn_at" in death:
                return
            death["respawn_at"] = now
            self.checkpoint_revision += 1

    def defer_corpse_recovery(self, dimension, death_id, reason, *, now, cooldown_s=0) -> None:
        with self._lock:
            death = self._death(dimension, death_id)
            if not death or death["status"] != "pending":
                return
            if cooldown_s:
                death["recovery_retry_at"] = max(death.get("recovery_retry_at", 0), now + cooldown_s)
            if cooldown_s or "deferred_reason" not in death:
                death["deferred_reason"] = reason
                self.checkpoint_revision += 1
                card_hit("C-1102", f"死亡#{death_id}延后: {reason}")

    def record_corpse_pickup(self, dimension, death_id, gained, *, now=None, distance=None) -> bool:
        with self._lock:
            death = self._death(dimension, death_id)
            if not death or death["status"] != "pending":
                return False
            recovered = death["recovered_items"]
            counts = {name: count for name, total in death["lost_items"].items()
                      if (count := min(gained.get(name, 0), total - recovered.get(name, 0))) > 0}
            if not counts:
                return False
            for name, count in counts.items():
                recovered[name] = recovered.get(name, 0) + count
            pickup_at = _finite_float(self._clock() if now is None else now)
            if pickup_at is not None and "pickup_s" not in death:
                started = _finite_float(death.get("respawn_at", death["recorded_at"]))
                if started is not None:
                    death["pickup_s"] = max(0.0, pickup_at - started)
            walked = _finite_float(distance)
            if walked is not None and walked >= 0 and "pickup_dist" not in death:
                death["pickup_dist"] = walked
            if recovered == death["lost_items"]:
                death["status"] = "recovered"
            self.checkpoint_revision += 1
            card_hit("C-1102", f"死亡#{death_id}捡回: {counts}")
            if "pickup_s" in death:
                card_hit("C-1538", f"死亡#{death_id}从重生存档到捡到 {death['pickup_s']:.1f} 秒，写入台账")
            return True

    def should_attempt_corpse_recovery(
        self, cur_pos, *, dimension="overworld", now=None, max_dist=160.0,
    ) -> tuple[bool, str]:
        death = self.get_last_death(dimension=dimension)
        if death is None:
            return False, "no_death_record"
        reason = corpse_rejection(death, point3(cur_pos), self._clock() if now is None else now, max_dist)
        return not reason, reason or "eligible"

    def ingest_find_blocks(
        self, response: Any, *, dimension: str = "overworld", origin: Any = None, category: Optional[str] = None,
        radar_tags: Optional[Mapping[str, tuple[str, ...]]] = None, discoveries: Optional[set[str]] = None,
    ) -> int:
        """吸收 `find_blocks` 明细或摘要响应；同时记录资源分类与结构指纹标签。"""
        if not isinstance(response, Mapping):
            return 0
        payload = response.get("result") if "blocks" not in response and isinstance(response.get("result"), Mapping) else response
        blocks = payload.get("blocks")
        rows = ([(r.get("name"), r.get("pos"), r.get("dist"), r.get("properties"), r.get("sky"))
                 for r in blocks if isinstance(r, Mapping)] if isinstance(blocks, list) else
                [(n, i.get("nearest") if i.get("nearest") is not None else i.get("pos"), i.get("dist"), None, i.get("sky"))
                 for n, i in blocks.items() if isinstance(i, Mapping)] if isinstance(blocks, Mapping) else None)
        if rows is None:
            return 0
        dim, ingested = _norm_dim(dimension), 0
        lava_cells: set[Cell] = set()
        with self._lock:
            if category in (None, "water") and (radar_tags is None or "water" in radar_tags):
                ingested += self.record_water_scan(
                    ((pos, props, dist) for name, pos, dist, props, _ in rows if bare(name) == "water"),
                    dimension=dim,
                )
            prot_depl_cells = {
                ec for (ed, _, ec), e in self._entries.items()
                if ed == dim and e.status in ("protected", "depleted")
            }
            for raw_name, raw_pos, raw_dist, properties, sky in rows:
                bname = bare(raw_name).strip()
                try:
                    cell = block_cell(raw_pos)
                except Exception:
                    continue
                if not bname or bname == "water":
                    continue
                if bname in LAVA_BLOCKS:
                    dist_val = _finite_float(raw_dist)
                    if dist_val is None and origin is not None:
                        dist_val = _origin_dist(origin, cell)
                    self._observe_lava_locked(dim, cell, bname, properties,
                                              dist=dist_val, sky=sky if type(sky) is bool else None)
                    lava_cells.add(cell)
                    continue
                if radar_tags is not None and bname not in radar_tags:
                    continue
                if (
                    bname in _BEE_NEST_BLOCKS
                    and isinstance(properties, Mapping) and "honey_level" in properties
                    and not is_ripe_bee_nest(bname, properties)
                ):
                    card_hit("C-374", "扫描已知蜂巢未满蜜，不登记可采集地标")
                    continue
                if bname == "nether_portal":
                    self.record_active_portal(cell, dimension=dim)
                    ingested += 1
                    continue
                dist_val = _finite_float(raw_dist)
                if dist_val is None and origin is not None:
                    dist_val = _origin_dist(origin, cell)
                tags = radar_tags[bname] if radar_tags is not None else tuple(structure_tags_for((bname,), dimension=dim))
                ptag = tags[0] if tags else None
                targets = ([(category, ptag if category == "structure" else None)] if category is not None
                           else ([(c, ptag)] if (c := classify_block(bname)) is not None else []) + [("structure", t) for t in tags])
                for cat, tag in targets:
                    saved = self._upsert_seen(cat, bname, cell, dim, dist_val, tag, "untested", False)
                    if saved.status not in ("protected", "depleted") and cell not in prot_depl_cells:
                        if cat == "station":
                            self._record_station_locked(bname, cell, dim)
                        elif cat == "structure" and tag and tag != "stronghold":
                            meta = {"block": bname}
                            if radar_tags is not None:
                                meta["radar"] = True
                            if self._record_landmark_locked(tag, cell, dim, meta) and discoveries is not None:
                                discoveries.add(tag)
                                if radar_tags is not None:
                                    if bname == _TRIAL_CHAMBER_COPPER_BULB:
                                        card_hit("C-332", "稀有雷达由涂蜡氧化铜灯登记试炼密室")
                                    elif bname in PALE_GARDEN_DENSE_FINGERPRINTS:
                                        card_hit("C-332", "次级雷达由苍白橡木或苔藓登记苍白之园")
                if targets:
                    self._entries.pop((dim, _FALLBACK_CAT, cell), None)
                    ingested += 1
            # Excluding lookalikes also requires landmarks found in this same scan.
            record_stronghold(self, ((name, pos, props) for name, pos, _, props, _ in rows),
                              dimension=dim, discoveries=discoveries, radar=radar_tags is not None)
        return ingested + len(lava_cells)

    def summarize(self, dimension: str = "overworld", origin: Any = None, categories: Optional[Iterable[str]] = None, max_items: int = 6, *, unreachable_cooldown_s: Optional[float] = None) -> str:
        """生成绝对不含任何原始三维坐标的脱敏一行资源摘要（遵守 J17）。"""
        if max_items <= 0:
            return ""
        dim = _norm_dim(dimension)
        with self._lock:
            cat_order = tuple(categories) if categories is not None else (*_CATEGORY_LABELS, *sorted({k[1] for k in self._entries if k[0] == dim and k[1] != _FALLBACK_CAT and k[1] not in _CATEGORY_LABELS}))
        segments: list[str] = []
        for cat in cat_order:
            if len(segments) >= max_items:
                break
            entries = self.query(cat, dimension=dim, origin=origin, unreachable_cooldown_s=unreachable_cooldown_s)
            if not entries:
                continue
            by_tag: dict[Optional[str], ResourceEntry] = {}
            for e in (entries if cat == "structure" else entries[:1]):
                by_tag.setdefault(e.tag if cat == "structure" else None, e)
            label = _CATEGORY_LABELS.get(cat, cat)
            for e in list(by_tag.values())[: max_items - len(segments)]:
                d = _origin_dist(origin, e.pos) if origin is not None else e.last_dist
                dist_part = f" 约{max(0, round(d))}格" if d is not None else ""
                name = f"{e.tag}({e.block or cat})" if (cat == "structure" and e.tag) else (e.block or cat)
                segments.append(f"{label}: {name}{dist_part}({_STATUS_LABELS.get(e.status, e.status)})")
        return " | ".join(segments)

    def summary_for_context(self, *, dimension: str = "overworld") -> dict[str, Any]:
        """生成绝对不含坐标与实体 ID 的上下文摘要字典。"""
        dim = _norm_dim(dimension)
        with self._lock:
            now = float(self._clock())
            cd = self._default_cooldown_s
            stations_ready = sorted({
                ("bed" if sk.endswith("_bed") else sk)
                for (d, sk), cells in self._stations.items()
                if d == dim and cells
            })
            landmark_kinds: set[str] = {
                lk for (d, lk), items in self._landmarks.items()
                if d == dim and items
            }
            resource_counts: dict[str, int] = {}
            for (edim, ecat, cell), e in self._entries.items():
                if edim != dim or ecat == _FALLBACK_CAT or ecat in LAVA_CATEGORIES:
                    continue
                fb = self._entries.get((dim, _FALLBACK_CAT, cell))
                if (self._is_stall_blacklisted(dim, ecat, cell) or self._is_entry_blocked(e, now, cd)
                        or (fb is not None and self._is_entry_blocked(fb, now, cd))):
                    continue
                if ecat == "structure":
                    if e.tag:
                        landmark_kinds.add(e.tag)
                else:
                    resource_counts[ecat] = resource_counts.get(ecat, 0) + 1
            for category in LAVA_CATEGORIES:
                if count := len(self.query(category, dimension=dim)):
                    resource_counts[category] = count
            summary: dict[str, Any] = {
                "dimension": dim,
                "stations_ready": stations_ready,
                "landmarks_discovered": sorted(landmark_kinds),
                "active_portal": bool(self._portals.get(dim)),
                "resource_counts": dict(sorted(resource_counts.items())),
                "landmark_version": int(self.landmark_version),
            }
            if bs := self.visited_biomes.get(dim):
                summary["visited_biomes"] = sorted(bs)
            if ss := self.survey_sectors_done.get(dim):
                summary["survey_sectors_done"] = sorted(ss)
            if dim in self._spawn_pos:
                summary["has_spawn_anchor"] = True
            if camp := self._camps.get(dim):
                summary["has_camp"] = True
                summary["camp_has_chest"] = camp.get("chest") is not None or bool(camp.get("chests"))
                summary["camp_has_recovery_kit"] = self._camp_has_recovery_kit_locked(dim)
                summary["camp_stored_count"] = sum(camp["stored_items"].values())
                summary["camp_shelter_tier"] = int(camp.get("shelter_tier", 0) or 0)
                if camp.get("chests"):
                    summary["camp_chest_roles"] = sorted(camp["chests"].keys())
                if camp.get("kit_depleted"):
                    summary["camp_kit_depleted"] = True
            if shaft := self._mine_shafts.get(dim):
                summary["has_mine_shaft"] = True
                summary["mine_shaft_lowest_y"] = int(shaft["lowest_y"])
            if grid := self._visited_grid.get(dim):
                summary["visited_grid_count"] = len(grid)
            if (cursor := self._spiral_cursor.get(dim)) and int(cursor.get("ring", 0)) > 0:
                summary["spiral_ring"] = int(cursor["ring"])
            if edges := self._void_edges.get(dim):
                summary["void_edges_count"] = len(edges)
            if self.is_island_survey_exhausted(dimension=dim):
                summary["island_survey_exhausted"] = True
            return summary

    def save_checkpoint(
        self, path: str | os.PathLike[str], *, furnace_leases: list[dict[str, Any]] | None = None,
    ) -> None:
        """原子保存台账和可选熔炉租约为 UTF-8 JSON（`schema_version=1`）。"""
        target = Path(path)
        with self._lock:
            stations_out: dict[str, dict[str, list[list[int]]]] = {}
            for (dim, kind), cells in self._stations.items():
                if cells:
                    stations_out.setdefault(dim, {})[kind] = [list(c) for c in cells]
            station_meta_out: list[dict[str, Any]] = [
                {
                    "dimension": dim,
                    "kind": kind,
                    "pos": list(cell),
                    "scope": str(meta.get("scope") or "field"),
                    "placed_at": float(meta.get("placed_at", 0.0)),
                    "verified_at": float(meta.get("verified_at", 0.0)),
                    "status": str(meta.get("status") or "active"),
                }
                for (dim, kind, cell), meta in self._station_meta.items()
            ]
            landmarks_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for (dim, kind), items in self._landmarks.items():
                if items:
                    landmarks_out.setdefault(dim, {})[kind] = [
                        {"pos": list(cell), "meta": dict(meta)} for cell, meta in items
                    ]
            portals_out: dict[str, list[list[int]]] = {
                dim: [list(c) for c in cells]
                for dim, cells in self._portals.items()
                if cells
            }
            resources_out = [
                {
                    "category": e.category,
                    "block": e.block,
                    "pos": list(e.pos),
                    "dimension": e.dimension,
                    "status": e.status,
                    "error_code": e.error_code,
                    "last_dist": e.last_dist,
                    "attempts": e.attempts,
                    "updated_at": e.updated_at,
                    "tag": e.tag,
                    **({"stall_cooldown_s": e.stall_cooldown_s} if e.stall_cooldown_s else {}),
                    **({"water_confirmed_at": e.water_confirmed_at, "water_access": e.water_access}
                       if e.water_confirmed_at is not None else {}),
                    **({"ore_confirmed_at": e.ore_confirmed_at, "cave_adjacent": e.cave_adjacent}
                       if e.ore_confirmed_at is not None else {}),
                }
                for e in self._entries.values()
            ]
            payload = {
                "schema_version": 1,
                "landmark_version": int(self.landmark_version),
                "stations": stations_out,
                "station_meta": station_meta_out,
                "landmarks": landmarks_out,
                "portals": portals_out,
                "partial_portals": [
                    {"dimension": dim, "base": row.frame.base, "axis": row.frame.axis,
                     "cells": sorted(row.cells), "stand": row.stand}
                    for dim, partials in self._partial_portals.items() for row in partials.values()
                ],
                "resources": resources_out,
                "lava_pools": self._lava.checkpoint(self._clock(), time.time()),
                "visited_biomes": {dim: sorted(bs) for dim, bs in self.visited_biomes.items() if bs},
                "confirmed_biomes": {dim: sorted(bs) for dim, bs in self._confirmed_biomes.items()},
                "survey_sectors_done": {dim: sorted(ss) for dim, ss in self.survey_sectors_done.items() if ss},
                "camps": {dim: _copy_camp(camp) for dim, camp in self._camps.items()},
                "primary_mine_shafts": {dim: _copy_shaft(s) for dim, s in self._mine_shafts.items()},
                "mine_networks": {
                    dim: [_copy_mine_segment(seg) for seg in segments]
                    for dim, segments in self._mine_network.items() if segments
                },
                "diamond_camps": {dim: _copy_diamond_camp(c) for dim, c in self._diamond_camps.items()},
                "death_ledger": {dim: [_copy_death(death) for death in entries]
                                 for dim, entries in self._death_ledger.items()},
                "spawn_positions": {dim: list(cell) for dim, cell in self._spawn_pos.items()},
                "respawn_beds": self._respawn_beds.copy(),
                "visited_grid": {dim: [list(c) for c in sorted(cells)] for dim, cells in self._visited_grid.items() if cells},
                "scout_breakout": {
                    dim: {"heading": route.heading, "blocked_hops": route.blocked_hops}
                    for dim, route in self._scout_breakout.items()
                },
                "spiral_cursor": {
                    dim: {"ring": int(cur["ring"]), "sector": int(cur["sector"])}
                    for dim, cur in self._spiral_cursor.items()
                },
                "void_edges": {dim: [list(pt) for pt in edges] for dim, edges in self._void_edges.items() if edges},
                "verified_overworld_void_edges": [
                    list(pt) for pt, verified in self._void_edges.get("overworld", {}).items() if verified
                ],
            }
            if self._diamond_pick_seen:
                payload["diamond_pick_seen"] = True
            if self._barren_areas:
                payload["barren_areas"] = [
                    {"origin": origin, "evidence": area.evidence.copy(), "arrival": area.arrival}
                    for origin, area in self._barren_areas.items()
                ]
            if self._active_barren_origin is not None:
                payload["barren_migration_origin"] = self._active_barren_origin
            if self._chests:
                wall, now = time.time(), self._clock()
                payload["chests"] = []
                for (dim, _), row in self._chests.items():
                    stored = row.describe(dim)
                    del stored["distance"]
                    if row.placed_at is not None:
                        stored["placed_at_wall"] = wall + (row.placed_at - now)
                    payload["chests"].append(stored)
            if self._goal_env_misses:
                payload["goal_env_misses"] = [
                    {"scope": scope, "goal": goal, "failures": miss.failures, "retry_at": miss.retry_at,
                     "kinds": miss.kinds, "evidence": tuple(miss.evidence), "parts": miss.legacy_parts}
                    for (scope, goal), miss in self._goal_env_misses.items()
                ]
        if furnace_leases is not None:
            payload["furnace_leases"] = furnace_leases
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def load_checkpoint(
        self, path: str | os.PathLike[str], *, furnace_leases_out: list[Any] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> bool:
        """原子替换 v1 台账；损坏的条目/分区跳过，文件或版本不可读时保留当前台账。"""
        target = Path(path)
        logger = logging.getLogger(__name__)
        info, warn = (logger.info, logger.warning) if log is None else (log, log)

        def failed(reason: str) -> bool:
            warn(f"[memo] 检查点载入失败 ({target}): {reason}")
            card_hit("C-1253", "检查点整体不可读，保留当前台账")
            return False

        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError:
            info(f"[memo] 检查点不存在 ({target})，从新台账开始")
            return False
        except (OSError, ValueError, RecursionError) as exc:
            return failed(f"无法读取 UTF-8 JSON: {exc}")
        if not isinstance(data, dict):
            return failed("JSON 根节点不是对象")
        schema_ver = data.get("schema_version")
        if type(schema_ver) is not int or schema_ver != 1:
            return failed("不支持的 schema_version（需要整数 1）")

        skipped: Counter[str] = Counter()

        def mapping(field: str) -> dict:
            value = data.get(field, {})
            if isinstance(value, dict):
                return value
            skipped[f"{field} 不是对象"] += 1
            return {}

        def rows(field: str) -> list:
            value = data.get(field, [])
            if isinstance(value, list):
                return value
            skipped[f"{field} 不是列表"] += 1
            return []

        lv = data.get("landmark_version", 0)
        if type(lv) is not int or lv < 0:
            skipped["landmark_version 非法"] += 1
            lv = 0
        diamond_pick_seen = data.get("diamond_pick_seen", False)
        if type(diamond_pick_seen) is not bool:
            skipped["diamond_pick_seen 非法"] += 1
            diamond_pick_seen = False

        new_stations: dict[tuple[str, str], list[Cell]] = {}
        for raw_dim, kind_map in mapping("stations").items():
            if not isinstance(kind_map, dict):
                skipped["stations 维度不是对象"] += 1
                continue
            dim = _norm_dim(raw_dim)
            for raw_kind, cells in kind_map.items():
                kind = bare(raw_kind).strip().lower()
                if not kind or not isinstance(cells, list):
                    skipped["stations 工作站类型或列表非法"] += 1
                    continue
                for raw_cell in cells:
                    if (cell := _parse_cell(raw_cell)) is None:
                        skipped["stations 坐标非法"] += 1
                        continue
                    new_stations.setdefault((dim, kind), []).append(cell)

        new_landmarks: dict[tuple[str, str], list[tuple[Cell, dict[str, Any]]]] = {}
        for raw_dim, kind_map in mapping("landmarks").items():
            if not isinstance(kind_map, dict):
                skipped["landmarks 维度不是对象"] += 1
                continue
            dim = _norm_dim(raw_dim)
            for raw_kind, items in kind_map.items():
                kind = bare(raw_kind).strip().lower()
                if not kind or not isinstance(items, list):
                    skipped["landmarks 地标类型或列表非法"] += 1
                    continue
                for item in items:
                    if (not isinstance(item, dict) or (cell := _parse_cell(item.get("pos"))) is None
                            or not isinstance(meta := item.get("meta", {}), dict)):
                        skipped["landmarks 坐标或元数据非法"] += 1
                        continue
                    if kind == "meadow" and (meta.get("block") == "allium" or meta.get("entity") == "goat"):
                        card_hit("C-337", "恢复台账时淘汰旧版误报的草甸锚点")
                        continue
                    new_landmarks.setdefault((dim, kind), []).append((cell, meta))
        lv += discard_legacy_surface_strongholds(new_landmarks)

        new_portals: dict[str, list[Cell]] = {}
        for raw_dim, cells in mapping("portals").items():
            if not isinstance(cells, list):
                skipped["portals 维度不是列表"] += 1
                continue
            dim = _norm_dim(raw_dim)
            for raw_cell in cells:
                if (cell := _parse_cell(raw_cell)) is None:
                    skipped["portals 坐标非法"] += 1
                    continue
                new_portals.setdefault(dim, []).append(cell)
        new_partial_portals: dict[str, dict[Frame, PartialPortal]] = {}
        for row in rows("partial_portals"):
            if (not isinstance(row, dict) or not isinstance(row.get("dimension"), str)
                    or row.get("axis") not in ("x", "z") or (base := _parse_cell(row.get("base"))) is None
                    or (stand := _parse_cell(row.get("stand"))) is None or not isinstance(row.get("cells"), list)):
                skipped["partial_portals 记录非法"] += 1
                continue
            frame = Frame(base, row["axis"])
            cells = frozenset(filter(None, map(_parse_cell, row["cells"]))).intersection(frame.ring)
            if not cells:
                continue
            partials = new_partial_portals.setdefault(_norm_dim(row["dimension"]), {})
            partials[frame] = PartialPortal(frame, cells, stand)
            if len(partials) > 8:
                del partials[next(iter(partials))]

        new_entries: dict[tuple[str, str, Cell], ResourceEntry] = {}
        custom_cooldown_seen = False
        for item in rows("resources"):
            if not isinstance(item, dict):
                skipped["resources 条目不是对象"] += 1
                continue
            cat, block = item.get("category"), item.get("block", "")
            cell, raw_dim = _parse_cell(item.get("pos")), item.get("dimension", "overworld")
            if (not isinstance(cat, str) or not cat.strip() or not isinstance(block, str)
                    or cell is None or not isinstance(raw_dim, str)):
                skipped["resources 类别、方块、坐标或维度非法"] += 1
                continue
            status, error_code, tag = item.get("status", "untested"), item.get("error_code", ""), item.get("tag")
            attempts = item.get("attempts", 0)
            last_dist_raw = item.get("last_dist")
            last_dist = _finite_float(last_dist_raw)
            updated_at = _finite_float(item.get("updated_at", 0.0))
            if (status not in VALID_STATUSES or not isinstance(error_code, str)
                    or (tag is not None and not isinstance(tag, str))
                    or type(attempts) is not int or attempts < 0
                    or (last_dist_raw is not None and last_dist is None) or updated_at is None):
                skipped["resources 状态、距离、时间或尝试次数非法"] += 1
                continue
            stall_cooldown_s = _finite_float(item.get("stall_cooldown_s", 0.0))
            if stall_cooldown_s is None or stall_cooldown_s < 0:
                skipped["resources.stall_cooldown_s 不是有限非负数"] += 1
                continue
            access = item.get("water_access")
            confirmed_raw = item.get("water_confirmed_at")
            confirmed_at = _finite_float(confirmed_raw)
            if ((access is not None and access not in _WATER_ACCESS)
                    or (confirmed_raw is not None and (confirmed_at is None or confirmed_at < 0))):
                skipped["resources 水源访问或确认时间非法"] += 1
                continue
            ore_confirmed_raw = item.get("ore_confirmed_at")
            ore_confirmed_at = _finite_float(ore_confirmed_raw)
            cave_adjacent = item.get("cave_adjacent")
            if ((ore_confirmed_raw is not None and (ore_confirmed_at is None or ore_confirmed_at < 0))
                    or (cave_adjacent is not None and (type(cave_adjacent) is not bool or ore_confirmed_at is None))):
                skipped["resources 矿石确认时间或临洞标记非法"] += 1
                continue
            if cat == "water" and status == "depleted":
                # Legacy water retirement came from route misses, not from the block
                # disappearing; keep the finite cooldown so a later segment can retry.
                status = "unreachable"
                error_code = error_code or "water_route_blocked"
                stall_cooldown_s = max(stall_cooldown_s, _STALL_COOLDOWNS_S[-1])
                card_hit("C-1497", "旧台账被淘汰的水源恢复为有限冷却，下一趟可重试")
            if not custom_cooldown_seen and stall_cooldown_s not in (0.0, RECENT_MOVE_STALL_S, *_STALL_COOLDOWNS_S):
                card_hit("C-1253", f"接受旧白名单外的检查点冷却 {stall_cooldown_s:g}s")
                custom_cooldown_seen = True
            dim = _norm_dim(raw_dim)
            new_entries[(dim, cat, cell)] = ResourceEntry(
                cat, bare(block).strip(), cell, dim, status, error_code, last_dist, attempts, updated_at, tag,
                stall_cooldown_s=stall_cooldown_s,
                water_access=access, water_confirmed_at=confirmed_at,
                ore_confirmed_at=ore_confirmed_at, cave_adjacent=cave_adjacent,
            )

        lava_now = self._clock()
        if "lava_pools" in data:
            try:
                new_lava = LavaLedger.from_checkpoint(mapping("lava_pools"), lava_now, time.time())
            except (KeyError, TypeError, ValueError, OverflowError):
                skipped["lava_pools 岩浆台账非法"] += 1
                new_lava = LavaLedger()
        else:
            new_lava = LavaLedger()
            for key, entry in list(new_entries.items()):
                if entry.category not in LAVA_CATEGORIES or entry.block not in LAVA_BLOCKS:
                    continue
                if entry.status != "protected":
                    new_lava.observe(entry.dimension, entry.pos, entry.block, None, lava_now, dist=entry.last_dist,
                                     legacy_source=entry.category == "lava_source",
                                     legacy_depleted=entry.status == "depleted")
                if (entry.status == "untested" and not
                        (entry.attempts or entry.tag or entry.error_code or entry.stall_cooldown_s)):
                    del new_entries[key]

        biome_sets: dict[str, dict[str, set[str]]] = {"visited_biomes": {}, "confirmed_biomes": {}}
        for field, biome_map in biome_sets.items():
            for raw_dim, biomes in mapping(field).items():
                if not isinstance(biomes, list):
                    skipped[f"{field} 维度不是列表"] += 1
                    continue
                dim = _norm_dim(raw_dim)
                for raw_b in biomes:
                    if not isinstance(raw_b, str) or not (name := bare(raw_b).strip().lower()):
                        skipped[f"{field} 群系名非法"] += 1
                        continue
                    biome_map.setdefault(dim, set()).add(name)

        new_sectors: dict[str, set[int]] = {}
        for raw_dim, sectors in mapping("survey_sectors_done").items():
            if not isinstance(sectors, list):
                skipped["survey_sectors_done 维度不是列表"] += 1
                continue
            dim = _norm_dim(raw_dim)
            for sector in sectors:
                if type(sector) is not int or sector < 0:
                    skipped["survey_sectors_done 扇区编号非法"] += 1
                    continue
                new_sectors.setdefault(dim, set()).add(sector)

        new_camps = {}
        for raw_dim, raw_camp in mapping("camps").items():
            dim = _norm_dim(raw_dim)
            if (camp := _parse_checkpoint_camp(raw_camp, dim)) is None:
                skipped["camps 营地记录非法"] += 1
                continue
            new_camps[dim] = camp

        new_barren_areas: dict[Cell, _BarrenArea] = {}
        for row in rows("barren_areas"):
            if not isinstance(row, dict):
                skipped["barren_areas 条目不是对象"] += 1
                continue
            if len(new_barren_areas) >= _BARREN_AREA_LIMIT:
                skipped["barren_areas 超过容量"] += 1
                continue
            origin = _parse_cell(row.get("origin"))
            evidence_raw = row.get("evidence")
            arrival_raw = row.get("arrival")
            arrival = _parse_cell(arrival_raw)
            if (origin is None or origin in new_barren_areas or not isinstance(evidence_raw, dict)
                    or not evidence_raw or (arrival_raw is not None and arrival is None)):
                skipped["barren_areas 原点、抵达格或证据非法"] += 1
                continue
            evidence: dict[str, Cell] = {}
            for predicate, sample_raw in evidence_raw.items():
                sample = _parse_cell(sample_raw)
                if (predicate not in _BARREN_PREDICATES or sample is None
                        or _horizontal_dist_sq(sample, origin) > _BARREN_AREA_RADIUS_SQ
                        or any(_horizontal_dist_sq(sample, p) > _BARREN_AREA_RADIUS_SQ for p in evidence.values())):
                    break
                evidence[predicate] = sample
            if len(evidence) != len(evidence_raw) or (arrival is not None and len(evidence) != len(_BARREN_PREDICATES)):
                skipped["barren_areas 证据非法"] += 1
                continue
            new_barren_areas[origin] = _BarrenArea(evidence, arrival)
        active_barren_origin = None
        if "barren_migration_origin" in data:
            origin = _parse_cell(data["barren_migration_origin"])
            active = new_barren_areas.get(origin)
            if active is not None and active.confirmed:
                active_barren_origin = origin
            else:
                skipped["barren_migration_origin 缺少有效证据"] += 1

        new_spawn_pos: dict[str, Cell] = {}
        for raw_dim, raw_sp in mapping("spawn_positions").items():
            if (cell := _parse_cell(raw_sp)) is None:
                skipped["spawn_positions 坐标非法"] += 1
                continue
            new_spawn_pos[_norm_dim(raw_dim)] = cell

        new_respawn_beds: dict[str, dict[str, Any]] = {}
        for raw_dim, row in mapping("respawn_beds").items():
            dim = _norm_dim(raw_dim)
            if not isinstance(row, dict) or dim in new_respawn_beds or bare(row.get("dimension")).strip() != dim:
                skipped["respawn_beds 条目或维度非法"] += 1
                continue
            record = _respawn_bed_record(row.get("pos"), row.get("foot"), row.get("bed"), dim, row.get("bound_at"))
            if record is None:
                skipped["respawn_beds 床记录非法"] += 1
                continue
            new_respawn_beds[dim] = record

        legacy = mapping("last_deaths")
        if data.get("death_ledger") is None:
            deaths_raw = {dim: [entry] for dim, entry in legacy.items()}
        else:
            deaths_raw = mapping("death_ledger")
            if legacy:
                skipped["last_deaths 与新版 death_ledger 重复"] += len(legacy)
        new_death_ledger: dict[str, list[dict[str, Any]]] = {}
        for raw_dim, deaths in deaths_raw.items():
            if not isinstance(deaths, list):
                skipped["death_ledger 维度不是列表"] += 1
                continue
            dim = _norm_dim(raw_dim)
            entries = []
            for row in deaths:
                entry = _parse_death_entry(row)
                if entry is None or (entries and entry["id"] >= entries[-1]["id"]):
                    skipped["death_ledger 死亡记录或顺序非法"] += 1
                    continue
                if len(entries) >= _DEATH_LEDGER_LIMIT:
                    skipped["death_ledger 超过容量"] += 1
                    continue
                entries.append(entry)
            if entries:
                new_death_ledger[dim] = entries

        new_mine_shafts = {}
        for raw_dim, raw_shaft in mapping("primary_mine_shafts").items():
            if (shaft := _parse_checkpoint_shaft(raw_shaft)) is None:
                skipped["primary_mine_shafts 矿井或连续路线非法"] += 1
                continue
            new_mine_shafts[_norm_dim(raw_dim)] = shaft

        new_mine_networks: dict[str, list[dict[str, Any]]] = {}
        for raw_dim, raw_segments in mapping("mine_networks").items():
            if not isinstance(raw_segments, list):
                skipped["mine_networks 维度不是列表"] += 1
                continue
            segments: list[dict[str, Any]] = []
            seen_entries: set[tuple[int, int, int]] = set()
            for raw_segment in raw_segments:
                segment = _parse_checkpoint_mine_segment(raw_segment)
                if segment is None or tuple(segment["entry"]) in seen_entries:
                    skipped["mine_networks 矿道段或入口重复非法"] += 1
                    continue
                seen_entries.add(tuple(segment["entry"]))
                segments.append(segment)
            if segments:
                new_mine_networks[_norm_dim(raw_dim)] = _trim_mine_network(segments)
        # Older checkpoints stored only one shaft per dimension: seed the network from it.
        for dim, shaft in new_mine_shafts.items():
            segments = new_mine_networks.setdefault(dim, [])
            if any(tuple(seg["entry"]) == tuple(shaft["entry"]) for seg in segments):
                continue
            segments.append({
                "entry": shaft["entry"], "lowest_y": int(shaft["lowest_y"]),
                "lowest_pos": shaft["lowest_pos"], "route": shaft.get("route", ()),
                "walked_at": 0.0, "diamond": int(shaft["lowest_y"]) <= _MINE_DIAMOND_Y,
                "wet": False, "blocked_stage": "", "blocked_until": 0.0,
            })
            new_mine_networks[dim] = _trim_mine_network(segments)

        new_diamond_camps = {}
        for raw_dim, raw_camp in mapping("diamond_camps").items():
            if (camp := _parse_checkpoint_diamond_camp(raw_camp)) is None:
                skipped["diamond_camps 营地或来路非法"] += 1
                continue
            new_diamond_camps[_norm_dim(raw_dim)] = camp

        new_station_meta: dict[tuple[str, str, Cell], dict[str, Any]] = {}
        for row in rows("station_meta"):
            if not isinstance(row, dict):
                skipped["station_meta 条目不是对象"] += 1
                continue
            raw_dim, raw_kind = row.get("dimension"), row.get("kind")
            cell, scope = _parse_cell(row.get("pos")), row.get("scope", "field")
            placed_at, verified_at = (_finite_float(row.get(field, 0.0)) for field in ("placed_at", "verified_at"))
            status = row.get("status", "active")
            if (not isinstance(raw_dim, str) or not isinstance(raw_kind, str)
                    or not (kind := bare(raw_kind).strip().lower()) or cell is None or scope not in ("camp", "field")
                    or placed_at is None or verified_at is None or not isinstance(status, str)):
                skipped["station_meta 工作站元数据非法"] += 1
                continue
            new_station_meta[(_norm_dim(raw_dim), kind, cell)] = {
                "scope": scope, "placed_at": placed_at, "verified_at": verified_at, "status": status or "active",
            }

        new_chests: dict[tuple[str, Cell], _ChestStock] = {}
        wall, now = time.time(), self._clock()
        seen: set[tuple[str, Cell]] = set()
        for raw in rows("chests"):
            if not isinstance(raw, dict) or not isinstance(raw.get("dimension"), str):
                skipped["chests 条目或维度非法"] += 1
                continue
            dim = _norm_dim(raw["dimension"])
            try:
                chest = _ChestStock.from_checkpoint(raw, wall, now)
            except (KeyError, TypeError, ValueError):
                skipped["chests 库存或站位非法"] += 1
                continue
            keys = {(dim, cell) for cell in chest.cells}
            if not keys.isdisjoint(seen):
                skipped["chests 箱位重复"] += 1
                continue
            seen.update(keys)
            new_chests[dim, chest.cells[0]] = chest
            if chest.role == "field":
                for cell in chest.cells:
                    if meta := new_station_meta.get((dim, "chest", cell)):
                        meta["role"] = "field"
        # Older variants stored the cooldown and field inventory in a separate section.
        for row in rows("field_chests"):
            if not isinstance(row, dict):
                skipped["field_chests 条目不是对象"] += 1
                continue
            raw_dim = row.get("dimension")
            cell = _parse_cell(row.get("pos"))
            placed_at_wall = _finite_float(row.get("placed_at_wall"))
            if not isinstance(raw_dim, str) or cell is None or placed_at_wall is None or "stock" not in row:
                skipped["field_chests 坐标、时间或库存非法"] += 1
                continue
            dim = _norm_dim(raw_dim)
            placed_at = now - max(0.0, wall - placed_at_wall)
            stock = None
            if row["stock"] is not None:
                stock = _validate_strict_items(row["stock"])
                meta = new_station_meta.get((dim, "chest", cell))
                if stock is None or meta is None or cell not in new_stations.get((dim, "chest"), ()):
                    skipped["field_chests 库存非法或缺少对应工作站"] += 1
                    continue
                verified_delay = meta["verified_at"] - meta["placed_at"]
                meta.update(scope="field", role="field", placed_at=placed_at,
                            verified_at=min(now, placed_at + verified_delay))
            new_chests.setdefault((dim, cell), _ChestStock(
                (cell,), "field", stock or {}, stock is not None, placed_at_wall,
                invalid_reason="missing_block" if stock is None else "", placed_at=placed_at,
            ))

        new_visited_grid: dict[str, set[tuple[int, int]]] = {}
        for raw_dim, cells in mapping("visited_grid").items():
            if not isinstance(cells, list):
                skipped["visited_grid 维度不是列表"] += 1
                continue
            dim = _norm_dim(raw_dim)
            for item in cells:
                if (pair := _parse_pair2(item)) is None:
                    skipped["visited_grid 坐标非法"] += 1
                    continue
                new_visited_grid.setdefault(dim, set()).add(pair)

        new_scout_breakout: dict[str, ScoutBreakout] = {}
        for raw_dim, route in mapping("scout_breakout").items():
            if not isinstance(route, dict) or "heading" not in route:
                skipped["scout_breakout 条目非法"] += 1
                continue
            heading, blocked = route["heading"], route.get("blocked_hops")
            if ((heading is not None and (type(heading) is not int or not 0 <= heading < 360))
                    or type(blocked) is not int or not 0 <= blocked < 3 or (heading is None and blocked)):
                skipped["scout_breakout 航向或受阻次数非法"] += 1
                continue
            new_scout_breakout[_norm_dim(raw_dim)] = ScoutBreakout(heading, blocked)

        new_spiral_cursor: dict[str, dict[str, int]] = {}
        new_rings_completed: dict[str, int] = {}
        for raw_dim, cursor in mapping("spiral_cursor").items():
            if not isinstance(cursor, dict):
                skipped["spiral_cursor 条目不是对象"] += 1
                continue
            ring, sector = cursor.get("ring"), cursor.get("sector")
            if (type(ring) is not int or not 0 <= ring < len(SPIRAL_RING_RADII)
                    or type(sector) is not int or sector < 0):
                skipped["spiral_cursor 圈数或扇区非法"] += 1
                continue
            dim = _norm_dim(raw_dim)
            new_spiral_cursor[dim] = {"ring": ring, "sector": sector}
            new_rings_completed[dim] = ring

        # Older checkpoints have only shallow overworld evidence.
        verified_overworld = set()
        for item in rows("verified_overworld_void_edges"):
            if (pair := _parse_pair2(item)) is None:
                skipped["verified_overworld_void_edges 坐标非法"] += 1
                continue
            verified_overworld.add(pair)
        new_void_edges: dict[str, dict[tuple[int, int], bool]] = {}
        for raw_dim, points in mapping("void_edges").items():
            if not isinstance(points, list):
                skipped["void_edges 维度不是列表"] += 1
                continue
            dim = _norm_dim(raw_dim)
            parsed_points = []
            for item in points:
                if (pair := _parse_pair2(item)) is None:
                    skipped["void_edges 坐标非法"] += 1
                    continue
                parsed_points.append(pair)
            if parsed_points:
                new_void_edges[dim] = {
                    pt: dim != "overworld" or pt in verified_overworld for pt in parsed_points[:64]
                }

        new_goal_env_misses = {}
        for row in rows("goal_env_misses"):
            if not isinstance(row, dict):
                skipped["goal_env_misses 条目不是对象"] += 1
                continue
            scope, goal = row.get("scope"), row.get("goal")
            if (not isinstance(scope, list) or len(scope) != 3 or not all(isinstance(p, str) for p in scope)
                    or not isinstance(goal, str) or not goal):
                skipped["goal_env_misses 作用域或目标非法"] += 1
                continue
            try:
                miss = _GoalEnvMiss.from_checkpoint(row)
            except (KeyError, TypeError, ValueError):
                skipped["goal_env_misses 失败记录或证据非法"] += 1
                continue
            new_goal_env_misses[(tuple(scope), goal)] = miss

        leases = rows("furnace_leases")
        with self._lock:
            self._entries = new_entries
            self._lava = new_lava
            self._stall_blacklist.clear()
            self._stations = new_stations
            self._station_meta = new_station_meta
            self._chests = new_chests
            self._landmarks = new_landmarks
            self._portals = new_portals
            self._partial_portals = new_partial_portals
            self.visited_biomes = biome_sets["visited_biomes"]
            self._confirmed_biomes = biome_sets["confirmed_biomes"]
            self._biome_progress.clear()
            self._last_biome_sample = None
            self.survey_sectors_done = new_sectors
            self._camps = new_camps
            self._barren_areas = new_barren_areas
            self._active_barren_origin = active_barren_origin
            # A resumed account must not repeat the first-segment site survey.
            self.startup_wood_checked = True
            self.startup_wood_plan = None
            for dim, camp in new_camps.items():
                self._seed_camp_chests_locked(dim, camp)
            self._shelter_work.clear()
            self._mine_shafts = new_mine_shafts
            self._mine_network = new_mine_networks
            self._diamond_camps = new_diamond_camps
            self._mine_shelter_exit = None
            self._death_ledger = new_death_ledger
            self._diamond_pick_seen = diamond_pick_seen
            self._death_position = None
            self._spawn_pos = new_spawn_pos
            self._respawn_beds = new_respawn_beds
            self._visited_grid = new_visited_grid
            self._scout_breakout = new_scout_breakout
            self._spiral_cursor = new_spiral_cursor
            self._spiral_rings_completed = new_rings_completed
            self._void_edges = new_void_edges
            self._goal_env_misses = new_goal_env_misses
            self.checkpoint_revision += 1
            self.landmark_version = lv
            if ("overworld", "trial_chambers") not in new_landmarks:
                # Earlier radars classified this exposed facade only as an ominous-vault clue.
                for cell, meta in new_landmarks.get(("overworld", "trial_vault_ominous"), ()):
                    if meta.get("block") == _TRIAL_CHAMBER_TUFF:
                        self._record_landmark_locked("trial_chambers", cell, "overworld", {"block": _TRIAL_CHAMBER_TUFF})
            landmark_count = sum(len(items) for items in new_landmarks.values())
        if furnace_leases_out is not None:
            furnace_leases_out[:] = leases
        if skipped:
            reasons = "；".join(f"{reason} ×{count}" for reason, count in skipped.items())
            warn(f"[memo] 检查点跳过 {skipped.total()} 条 ({target}): {reasons}")
            card_hit("C-1253", "跳过损坏条目，恢复检查点其余记录")
        info(f"[memo] 检查点 ({target}) 载入 {len(new_entries)} 条资源、{landmark_count} 条地标")
        return True


_STATE_MEMOS: weakref.WeakKeyDictionary[Any, WorldResourceMemo] = weakref.WeakKeyDictionary()
_DEFAULT_MEMO = WorldResourceMemo()
_MEMO_LOCK = threading.RLock()

def observe_death_status(state, pos, *, dimension, reset, now) -> None:
    """Observe live positions without creating a memo for unrelated State users."""
    with _MEMO_LOCK:
        memo = _STATE_MEMOS.get(state)
    if memo is not None:
        if reset:
            memo.observe_death_position(None)
        memo.observe_death_position(pos, dimension=dimension, now=now)



def memo_for(state: Any) -> WorldResourceMemo:
    """获取与指定 `State` 弱引用绑定的资源台账；不可弱引用或 `None` 时回退全局默认台账。"""
    if state is None:
        return _DEFAULT_MEMO
    with _MEMO_LOCK:
        try:
            if (memo := _STATE_MEMOS.get(state)) is None:
                memo = WorldResourceMemo(state_ref=weakref.ref(state))
                _STATE_MEMOS[state] = memo
            return memo
        except TypeError:
            return _DEFAULT_MEMO


def is_water_bucket_source(name: str, properties: Any) -> bool:
    """§4.4: only a source water block or a full cauldron can fill a bucket."""
    level = str(properties.get("level")) if isinstance(properties, Mapping) else None
    return (name == "water" and level == "0") or (name == "water_cauldron" and level == "3")


def is_proven_water_bank(entry: ResourceEntry) -> bool:
    return entry.status == "reachable" and entry.water_access in ("surface", "local")


def water_source_rank(entry: ResourceEntry, prefer_layer: float | None) -> tuple[int, bool] | None:
    """Access tier, then route proof; None is a lead outside the usable tiers."""
    proven = is_proven_water_bank(entry)
    if prefer_layer is not None and abs(entry.pos[1] - prefer_layer) <= 4:
        layer = 0
    elif entry.water_access == "surface" or (
        entry.pos[1] >= _WATER_UNDERGROUND_Y and (entry.water_access is None or proven)
    ):
        layer = 1
    elif entry.water_access == "mine":
        layer = 2
    else:
        return None
    if proven:
        card_hit("C-1590", "水源台账对已实证水岸采用同层级优先键")
    return layer, not proven


def nearest_water_source(
    memo: WorldResourceMemo, pos: Any, dim: str, prefer_layer: float | None,
    *, max_dist: float = math.inf,
) -> ResourceEntry | None:
    """Same layer, then surface leads, then mine access; proven banks beat scans within each."""
    best, best_key = None, ((3, True), math.inf)
    for entry in memo.query("water", dimension=dim):
        if entry.water_confirmed_at is None:
            continue
        distance = eye_to_block_dist(pos, entry.pos)
        if distance > max_dist or (rank := water_source_rank(entry, prefer_layer)) is None:
            continue
        key = rank, distance
        if key < best_key:
            best, best_key = entry, key
    return best


def is_ripe_bee_nest(name: str, properties: Any) -> bool:
    """Require explicit full honey; callers may still accept legacy scans with no honey level."""
    return (
        name in _BEE_NEST_BLOCKS
        and isinstance(properties, Mapping) and str(properties.get("honey_level")) == "5"
    )


def harvest_passive_landmarks(
    state: Any, *,
    blocks: Iterable[Mapping[str, Any]] | None = None,
    entities: Iterable[Mapping[str, Any]] | None = None,
    biome: str | None = None,
    snapshot: Mapping[str, Any] | None = None,
) -> None:
    """Record landmarks, resources and stations from existing hits in their scan dimension."""
    st = (state.st or {}) if snapshot is None else snapshot
    if st.get("ready") is False or st.get("alive") is False:
        return
    dim = st.get("dimension") or "overworld"
    lava_dim = _norm_dim(dim)
    fingerprints = structure_fingerprints_for(dim) if blocks is not None else ()
    memo = None
    water = []
    livestock = []
    for rows, tags, source in (
        (blocks, _PASSIVE_BLOCK_LANDMARKS, "block"),
        (entities, _PASSIVE_ENTITY_LANDMARKS, "entity"),
    ):
        is_block = source == "block"
        for row in rows or ():
            name = bare(row.get("name"))
            if not is_block and name in FLOCK_TAGS:
                livestock.append(row)
                continue
            if is_block and name in LAVA_BLOCKS:
                if memo is None:
                    memo = memo_for(state)
                try:
                    cell = block_cell(row.get("pos"))
                except (Replan, ValueError):
                    continue
                sky = row.get("sky")
                with memo._lock:
                    memo._observe_lava_locked(lava_dim, cell, name, row.get("properties"),
                                              sky=sky if type(sky) is bool else None,
                                              dist=_finite_float(row.get("dist")))
                    # A visible high-Y scan is only a surface routing hint, never
                    # sky evidence. Explicit cover suppresses even that hint.
                    if (name == "lava" and lava_dim == "overworld" and
                            (sky is True or (sky is not False and cell[1] >= 50
                                            and not memo._lava.known_covered(lava_dim, cell))) and
                            not memo._lava.suppresses_legacy(lava_dim, cell, memo._clock()) and
                            memo._record_landmark_locked("surface_lava", cell, lava_dim,
                                                         {"block": name, "source": "passive_scan"})):
                        memo.checkpoint_revision += 1
                continue
            tag = tags.get(name)
            category = _PASSIVE_RESOURCE_CATEGORIES.get(name) if is_block else None
            is_station = is_block and name in _PASSIVE_STATIONS
            bucket_cauldron = (is_block and name == "water_cauldron" and _norm_dim(dim) == "overworld"
                               and is_water_bucket_source(name, row.get("properties")))
            if tag is not None and (
                (tag in _EXACT_SCULK_LANDMARKS and _norm_dim(dim) != "overworld")
                or (is_block and tag in STRUCTURE_FINGERPRINTS and tag not in fingerprints)
            ):
                tag = None
            if tag is None and category is None and not is_station and not bucket_cauldron:
                continue
            pos = row.get("pos")
            if category == "water":
                water.append((pos, row.get("properties"), row.get("dist")))
                continue
            if memo is None:
                memo = memo_for(state)
            try:
                if category is not None:
                    memo.record_seen(category, name, pos, dimension=dim, status="untested",
                                     tag="village" if name == "hay_block" else None)
                    if name == "hay_block":
                        card_hit("C-1251", "登记实见干草块的坐标，不改村庄导航锚点")
                    else:
                        card_hit("C-1125", "复用扫描命中登记稀缺资源")
                if is_station:
                    memo.record_station(name, pos, dimension=dim)
                    if name in ("lodestone", "stonecutter"):
                        card_hit("C-1228", f"登记已观察的磁石绑定工作站 {name}")
                    card_hit("C-1125", "复用扫描命中登记工作站")
                if bucket_cauldron and memo.record_landmark("water_source", pos, dimension=dim,
                                                            meta={"block": name, "source": "passive_scan"}):
                    card_hit("C-1219", "复用已有扫描登记满水炼药锅")
                if tag is not None:
                    meta = {source: name, "source": "passive_scan"}
                    memo.record_landmark(tag, pos, dimension=dim, meta=meta)
                    if tag in _EXACT_SCULK_LANDMARKS:
                        memo.record_landmark("deep_dark", pos, dimension=dim, meta=meta)
            except (Replan, ValueError):
                continue  # Invalid coordinates must not interrupt the scan caller.

    if water:
        if memo is None:
            memo = memo_for(state)
        memo.record_water_scan(water, dimension=dim)

    if livestock:
        (memo if memo is not None else memo_for(state)).record_breeding_flocks(livestock, dimension=dim)

    if (name := bare(biome).strip().lower()) in _PASSIVE_BIOMES:
        if memo is None:
            memo = memo_for(state)
        # Cached status may contain a position patched by movement, not a fresh biome sample.
        memo.record_biome(name, pos=st.get("pos"), dimension=dim, count_sample=False)


def reset_all_world_memos() -> None:
    """清空全部按 `State` 隔离的弱引用台账与全局默认台账。"""
    with _MEMO_LOCK:
        for memo in list(_STATE_MEMOS.values()):
            memo.clear()
        _STATE_MEMOS.clear()
        _DEFAULT_MEMO.clear()


def format_memo_summary(state: Any, **kwargs: Any) -> str:
    """从 `State` 提取维度与参考位置后返回脱敏资源摘要。"""
    snap = state.snapshot() if hasattr(state, "snapshot") else (getattr(state, "st", None) if isinstance(getattr(state, "st", None), Mapping) else (state if isinstance(state, Mapping) else {}))
    opts = dict(kwargs)
    if "dimension" not in opts:
        opts["dimension"] = (snap.get("dimension") if isinstance(snap, Mapping) else None) or "overworld"
    if "origin" not in opts and isinstance(snap, Mapping) and isinstance(pos := snap.get("pos"), (list, tuple)) and len(pos) == 3 and all(_finite_float(v) is not None for v in pos):
        opts["origin"] = snap
    return memo_for(state).summarize(**opts)


__all__ = [
    "ALL_LOG_BLOCKS", "BED_BLOCKS", "BIOME_BLOCK_FINGERPRINTS", "CATEGORY_BLOCKS", "ENTITY_LANDMARK_TAGS",
    "BARREN_MIGRATION_RANGE", "SIGN_BLOCKS", "SPIRAL_RING_RADII", "STRUCTURE_FINGERPRINTS", "VALID_STATUSES",
    "LavaPool", "ResourceEntry", "WorldResourceMemo", "classify_block", "entity_landmark_tags",
    "structure_fingerprints_for", "structure_tags_for", "harvest_passive_landmarks",
    "memo_for", "nearest_water_source", "reset_all_world_memos", "format_memo_summary",
]
