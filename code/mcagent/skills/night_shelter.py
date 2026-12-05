"""夜间/黄昏快速挖洞封口避险与天亮安全出坑 L3 技能（`NightShelter`）。

已站在有记录的矿道内时，先尝试就地封堵；破晓沿原路拆除封口，受险时仅打开撤离侧。

优先预检封闭避难所（按区块段读取地形，按原顺序验证各方案；
铁镐预算紧张时优先选不需开凿岩层的方案）：
1. `alcove`（1×2×2 侧坡壁龛）：向山坡/岩壁水平挖入两格并封堵入口 2 格；
2. `dig3_fill1`（经典挖三填一）：脚下垂直挖深 3 格、头顶 `y-1` 封 1 块非重力实体方块，并预检可用阶梯出口；
3. `dig2_anchor_fill1`（浅层锚点封口兜底）：当 `y-3` 为硬石且无镐时，下挖 2 格并在邻格立锚点后于 `y` 封顶。
4. `surface_box`（地表围盒）：复用本格或邻格已有的墙壁和顶盖，补齐开口，破晓只拆自放方块出盒。
两种竖坑都要求站位脚、头两层的四向侧壁均由已确认的实心整块封闭。
地表无可建围盒时，先沿实测干燥、有顶板的旧矿梯退避，再考虑露天站点。

出生点两格内不下挖；外迁无解时可在距出生格至少两格处用侧龛或围盒。
沙柱与天然岩壁是露天临时避险，不视为封口避难所；沙子只作有支撑的脚下垫块。
缺少封顶块时先短等首格掉落；未入包仅在复核安全后再挖第二格取料，仍不足可原地合一批木板。
Y≤63 时，只有水线附近的四向邻格均已核验无水才允许垂直下挖。
低位临水站位不能竖挖时，优先退向预检通过的高处干地；到位后复检再建造。
脚下实底之下有水且无现成围盒时，可就地补承重、围墙和屋顶，保留一侧干燥出口。
树冠/悬空站位无可用方案时，有界预检干地后限落差移位（残血至多 3 格，其余至多 4 格）；无可用短路则尝试逐格下树，站稳重探后才开挖。

严格遵守 `AGENTS.md` §9.2：每发一个阻塞动作（`dig` / `place` / `move_to` / `equip` / `use_item`）精确 `yield rec(...)` 一次；
洞内等待期间每轮轮询让出 `rec("shelter_wait", ...)` 以便主循环检查预算与死亡状态。
"""
from __future__ import annotations

import math
import time
from collections.abc import Container, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Any, Callable, Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import (
    EnvBlocked, Replan, SHELTER_DAWN_TICK, _move_position, _same_hostile, has_equipped_armor,
    is_mine_night_window, is_night_shelter_window,
)
from . import nav_control
from .base import Param, Skill, failure, rec
from .camp_plan import COOKED_FOOD_ORDER, EDIBLE_FOODS, is_protected_cell, record_protected_cell, state_dim, state_snap
from .combat_eval import _RELOG_THROUGH_COVER_MOBS, evaluate_combat_power
from .escape import _RANGED_HOSTILES
from .encounter import pillar_up
from .field import _drop_name, collect_drops
from .items import (
    AIR, PASSABLE_COVER, PICKAXE_ORDER, PLACEABLE_BLOCKS, bare, best_pickaxe, is_clear_space, is_safe_solid_floor,
    lowest_usable_pick,
)
from .nav import PLACE_REACH, PLAYER_HEIGHT, dig_with_recovery, overlaps_player_aabb
from .night_mine_threat import isolated_night_mine_hostiles
from .observations import WORKSITE_HOSTILE_Y_GAP, refresh_inventory, worksite_hostile_position
from .ore_ledger import DIAMOND_OR_BETTER_PICK_ORDER, required_picks_for_ore
from .pick_budget import iron_pick_status
from .recipes import EMERGENCY_HEAL_FOODS, LAST_RESORT_FOODS, RECIPES, _ingredient_items, craft_recipe
from .registry import register
from .shelter_site import camp_refuge_apron_footings
from .shelter_terrain import needs_dry_state, point_block, point_blocks, section_blocks, shelter_block, shelter_blocks
from .sightline import Cell, Point3, block_cell, can_reach_block, eye_pos, feet_pos, point3, voxel_line_cells
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

_CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
_BOX_FACES = tuple((dx, 0, dz) for dx, dz in _CARDINAL_DIRS) + ((0, -1, 0), (0, 1, 0))
_WORK_POLL_S = 15.0
_WORK_WAIT_MIN_S = 0.2
_HUNGRY_PIT_WAIT_S = 120.0
_HUNGRY_PIT_EXIT_S = 600.0  # Retain the handoff through the remaining night and into daylight.
_hungry_pit_exits: WeakKeyDictionary[State, tuple[tuple[str, int, int], float]] = WeakKeyDictionary()
_SHELTER_FOOD_RETRY_S = 45.0
_ShelterFoodKey = tuple[tuple[str, int, int], Cell, str]
_shelter_food_cooldowns: WeakKeyDictionary[State, dict[_ShelterFoodKey, float]] = WeakKeyDictionary()
_WORK_CREEPER_RADIUS = 8
_MINING_SAFE_SAMPLE_GAP_S = 4.0
DEEP_MINE_WORK_MAX_Y = 40
DEEP_MINE_WORK_MIN_HP = 8.0
DEEP_MINE_WORK_MIN_FOOD = 14
DEEP_MINE_NO_FOOD_MINE_FLOOR = 8
DEEP_MINE_WORK_CLEARANCE = 3.0
_SPAWN_PIT_RADIUS = 2
_SOIL_PIT_BLOCKS = frozenset({"grass_block", "dirt", "stone"})
_SHOVELS = tuple(f"{tier}_shovel" for tier in ("wooden", "stone", "iron", "golden", "diamond", "netherite"))
_LANDING_RADIUS = 6
_SOLID_LANDING_RADIUS = 12
_ROCK_SOFT_RADIUS = 16
_ROCK_HOSTILE_CLEARANCE = 8
_MINE_REFUGE_HOSTILE_RADIUS = 8
#: A creeper only swells at 3 blocks; keep the fuse out of reach even behind a verified wall.
_CREEPER_FACE_DIST = 3.5
_MINE_REFUGE_RECHECK_S = 4.0
#: C-1541: inside a sealed shelter a hostile this close without a solid wall between is a breach.
_WAIT_BREACH_HOSTILE_RANGE = 2.5
#: A health drop is blamed on a hostile only when one this near has an unobstructed ray.
_WAIT_DAMAGE_HOSTILE_RANGE = 16.0
#: Environmental damage is handled by shelter_hazard / the exit path, not by a wall-breach handoff.
_WAIT_ENV_HURTS = frozenset({"starve", "hunger", "in_wall", "suffocation", "fallingblock", "falling_anvil"})
#: C-1542: a hit taken inside a sealed pit must not be swallowed by the wait.
_WAIT_HURT_WINDOW_S = 20.0
_WAIT_HP_DROP = 0.5
_WAIT_MELEE_REACH = 2.5
_COASTAL_RADIUS = 16
_SPAWN_SURFACE_RADIUS = 12
_ROCK_SITE_RADIUS = 4
_ROCK_SITE_RETRY_S = 15.0
_ROCK_SITE_COOLDOWN_S = 75.0
_SHELTER_DIG_COOLDOWN_S = 120.0
_BOX_FALLBACK_MIN_STOCK = 10
_WATER_BOX_MIN_STOCK = 12
_WATER_BOX_FOOTING_TARGETS = AIR | {"water", "flowing_water"}
_SAND_TYPES = frozenset({"sand", "red_sand"})
_BOX_ICE_FLOORS = frozenset({"ice", "packed_ice", "blue_ice"})
_SAND_SUPPORT_DEPTH = 4
_SAND_PILLAR_HEIGHT = 3
_PILLAR_THREATS = tuple(sorted(_RANGED_HOSTILES | {
    "drowned", "witch", "blaze", "ghast", "phantom", "creeper",
    "spider", "cave_spider", "vex", "shulker", "breeze", "evoker",
}))
_FIRST_CAP_PICKUP_RADIUS = 2.5
_FIRST_CAP_SYNC_RETRIES = 3
_FIRST_CAP_SYNC_INTERVAL_S = 0.12
_LANDING_MAX_DESCENT = 8
_SOLID_LANDING_SCAN_RADIUS = math.ceil(math.hypot(_SOLID_LANDING_RADIUS, _LANDING_MAX_DESCENT + 1))
_LANDING_BUDGET_S = 12.0
_LANDING_MOVE_TIMEOUT_S = 5.0
_LANDING_PROBE_LIMIT = 3
_SHORT_DROP_RESERVE_S = 1.0
_ENTRY_MOVE_FAILURE_LIMIT = 2
_SHELTER_PATH_FAILURES = frozenset({"path_not_found", "stalled", "unreachable_recent"})
_ENTRY_EDGE_XZ = 0.3
_ENTRY_EDGE_Y = 0.6
_ENTRY_EDGE_HOLD_S = 30.0
_ENTRY_RESPAWN_SETTLE_S = 2.0
_ENTRY_FALL_SPEED = -5.0  # §3.1 blocks/s; INC-004 briefly reaches -4.611 before rebounding.
_ENTRY_STEP_MS = 200  # §4.16 one non-sprinting press; reserve one full block for travel and coast.
BURY_MODE = "emergency_barehand_bury"
_BURY_RADIUS = 12
_BURY_SWITCH_RADIUS = 6
_BURY_SITE_LIMIT = 3
_BURY_RETRY_S = 120.0
_DAWN_SAFE_HOSTILE_DIST = 12.0
_DAWN_UNDEAD_TRACK_DIST = 18
_DAWN_REROUTE_DIST = 16
_DAWN_WAIT_LIMIT_S = 25.0
_DAWN_UNDEAD = ("zombie", "skeleton", "drowned", "stray")
_DAWN_APPROACH_THREATS = frozenset((*_DAWN_UNDEAD, "spider", "cave_spider"))

# A failed block is shared across plans; an alcove direction belongs to its entrance.
_AlcoveDirection = tuple[Cell, tuple[int, int]]
_ShelterDigKey = Cell | _AlcoveDirection

_COASTAL_WATER = frozenset({
    "water", "flowing_water", "bubble_column", "kelp", "kelp_plant", "seagrass", "tall_seagrass",
})
_FLUIDS: frozenset[str] = _COASTAL_WATER | {"lava", "flowing_lava"}

_GRAVITY_BLOCKS: frozenset[str] = frozenset({
    "sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel",
    "anvil", "chipped_anvil", "damaged_anvil", "dragon_egg", "pointed_dripstone",
})

_FORBIDDEN_DIG_BLOCKS: frozenset[str] = frozenset({
    "bedrock", "obsidian", "crying_obsidian", "reinforced_deepslate",
    "end_portal_frame", "spawner", "trial_spawner", "vault",
    "chest", "trapped_chest", "ender_chest", "barrel",
    "furnace", "blast_furnace", "smoker", "crafting_table", "enchanting_table",
    "anvil", "chipped_anvil", "damaged_anvil", "brewing_stand", "beacon", "tnt",
    "nether_portal", "end_portal", "end_gateway",
    "magma_block", "cactus", "fire", "soul_fire", "campfire", "soul_campfire", "powder_snow",
}) | _FLUIDS

#: 无镐也可快速徒手挖掘的软方块（不含沙子/沙砾等重力方块，防塌方窒息）
_SOFT_DIG_BLOCKS: frozenset[str] = frozenset({
    "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mycelium",
    "mud", "muddy_mangrove_roots", "clay", "snow_block", "farmland",
    "dirt_path", "moss_block", "pale_moss_block", "soul_sand", "soul_soil",
})
_SOFT_GROUND_TYPES = tuple(sorted(_SOFT_DIG_BLOCKS))
_BURY_LOOSE_SOIL = _SAND_TYPES | {"gravel"}
_BURY_SOFT_GROUND_TYPES = (*_SOFT_GROUND_TYPES, *sorted(_BURY_LOOSE_SOIL))
# Known short landing surfaces (a foot on these is just below the next voxel).
_SHORT_SOFT_FLOORS = frozenset({"mud", "farmland", "dirt_path", "soul_sand"})

#: 有镐时允许挖掘的常见岩石/矿石方块
_HARD_DIG_BLOCKS: frozenset[str] = frozenset({
    "stone", "cobblestone", "deepslate", "cobbled_deepslate",
    "andesite", "diorite", "granite", "tuff",
    "sandstone", "red_sandstone", "terracotta", "calcite", "dripstone_block",
    *(f"{color}_terracotta" for color in (
        "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
        "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black",
    )),
    "coal_ore", "copper_ore", "iron_ore",
    "deepslate_coal_ore", "deepslate_copper_ore", "deepslate_iron_ore",
    "netherrack", "blackstone", "basalt",
})
# Box walls and temporary supports may use solids outside the excavation allowlist.
_PLACED_PICK_DIG_BLOCKS = frozenset({"end_stone", "stone_bricks", "bricks", "packed_mud", "obsidian"})
_SOLID_LANDING_DIG_BLOCKS = _SOFT_DIG_BLOCKS | _HARD_DIG_BLOCKS

#: C-1554: any solid log is a valid seal/cover block; vanilla logs are hand-breakable.
_LOG_CAP_BLOCKS: tuple[str, ...] = tuple(
    f"{wood}_{kind}"
    for wood in ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
                 "cherry", "pale_oak", "bamboo", "crimson", "warped")
    for kind in ("log", "wood", "stem", "hyphae")
)

#: 封口方块偏好顺序（严格排除沙子/沙砾/混凝土粉末/铁砧等重力方块）
_PREFERRED_CAP_BLOCKS: tuple[str, ...] = (
    "dirt", "cobblestone", "cobbled_deepslate", "stone",
    "andesite", "diorite", "granite", "tuff", "deepslate", "netherrack",
    "mud", "clay", "snow_block", "grass_block", "coarse_dirt", "rooted_dirt", "moss_block",
    "oak_planks", "spruce_planks", "birch_planks", "jungle_planks",
    "acacia_planks", "dark_oak_planks", "cherry_planks", "mangrove_planks",
    "bamboo_planks", "pale_oak_planks", "crimson_planks", "warped_planks",
    "sandstone", "red_sandstone", "terracotta", "calcite",
    "blackstone", "basalt", "end_stone", "stone_bricks", "bricks", "packed_mud",
    *sorted(_SOFT_DIG_BLOCKS - {"dirt_path", "farmland"}),
    *tuple(b for b in PLACEABLE_BLOCKS if b not in _GRAVITY_BLOCKS and not b.endswith("_concrete_powder")),
)
_CAP_BLOCK_ORDER: tuple[str, ...] = tuple(dict.fromkeys(_PREFERRED_CAP_BLOCKS))
_CAP_BLOCK_SET: frozenset[str] = frozenset(_CAP_BLOCK_ORDER)
_CAP_SIGHT_PASSABLE = AIR | PASSABLE_COVER | {"grass"}
# §3.4 不返回碰撞形状；泥巴是已知承重的矮地板，落地时另验脚底高度。
_LANDING_FLOORS = (_SOFT_DIG_BLOCKS | _HARD_DIG_BLOCKS | _CAP_BLOCK_SET) - (_SHORT_SOFT_FLOORS - {"mud"})
_LANDING_FLOOR_TYPES = tuple(sorted(_LANDING_FLOORS))

#: 挖掘后必然直接掉落可放置非重力方块（无需精准采集）的方块名
_GUARANTEED_CAP_DROPS: frozenset[str] = frozenset({
    "dirt", "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mycelium",
    "mud", "muddy_mangrove_roots", "moss_block", "pale_moss_block", "dirt_path", "farmland",
    "cobblestone", "stone", "cobbled_deepslate", "deepslate",
    "andesite", "diorite", "granite", "tuff", "netherrack",
    "sandstone", "red_sandstone", "terracotta", "calcite", "dripstone_block",
    "blackstone", "basalt",
})
_CAP_DROP_ALIASES = {
    **dict.fromkeys(("grass_block", "podzol", "mycelium", "dirt_path", "farmland"), "dirt"),
    "stone": "cobblestone",
    "deepslate": "cobbled_deepslate",
}

_BOX_STATIONS = ("crafting_table", "furnace", "smoker", "blast_furnace")
_BOX_FULL_BLOCKS = (_SOFT_DIG_BLOCKS | _HARD_DIG_BLOCKS | set(PLACEABLE_BLOCKS) | set(_LOG_CAP_BLOCKS)
                    | {"bedrock", *_BOX_STATIONS}) - {
    "farmland", "dirt_path", "soul_sand",
}
_NIGHT_MINE_FULL_BLOCKS = _BOX_FULL_BLOCKS - _SHORT_SOFT_FLOORS - _GRAVITY_BLOCKS - {"muddy_mangrove_roots"}

# Keep the skill's existing material, hazard and passability rules. Request
# state only for blocks that can affect waterlogging or snow-layer checks.
_terrain = partial(shelter_blocks, needs_state=needs_dry_state)
_terrain_cell = partial(shelter_block, needs_state=needs_dry_state)


def _terrain_reader(client, cells, *, dimension, reason, force=True):
    """Prefetch a read-only phase, keeping point fallback lazy and in candidate order."""
    snapshot = section_blocks(client, cells, dimension=dimension, force=force,
                              needs_state=needs_dry_state, reason=reason)

    def read(group):
        cells = tuple(dict.fromkeys(group))
        fetched = point_blocks(client, [p for p in cells if p not in snapshot], force=force)
        # Reuse resolved cells where candidate groups overlap, but let a later
        # group try again if the point read was locally unavailable.
        snapshot.update((p, blk) for p, blk in fetched.items() if _block_name(blk))
        return {p: snapshot[p] if p in snapshot else fetched.get(p, {}) for p in cells}

    return read


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_gravity_block(name: str) -> bool:
    b = bare(name).strip().lower()
    return b in _GRAVITY_BLOCKS or b.endswith("_concrete_powder")


def _is_waterlogged(blk: Any) -> bool:
    if not isinstance(blk, Mapping):
        return False
    props = blk.get("properties")
    return isinstance(props, Mapping) and props.get("waterlogged") in (True, "true")


def _block_name(blk: Any) -> str:
    raw = blk.get("name") if isinstance(blk, Mapping) else blk if isinstance(blk, str) else None
    name = bare(raw).strip().lower()
    return "" if name in ("occluded", "unknown") else name


def _is_coastal_water(blk: Any) -> bool:
    return _block_name(blk) in _COASTAL_WATER or _is_waterlogged(blk)


def _low_coastal_site(snap: Mapping[Cell, dict], origin: Cell) -> bool:
    x, y, z = origin
    return y <= 63 and any(
        _is_coastal_water(snap.get((x + dx, y + dy, z + dz)))
        for dx, dz in _CARDINAL_DIRS for dy in (0, -1)
    )


def _water_under_platform(snap, base: Cell) -> bool:
    x, y, z = base
    return _is_solid_non_fluid(snap.get((x, y - 1, z))) and any(
        _is_coastal_water(snap.get((x, y - d, z))) for d in (2, 3, 4)
    )


def _is_solid_non_fluid(blk: Any) -> bool:
    if not isinstance(blk, Mapping):
        return False
    name = _block_name(blk)
    if not name or name in _FLUIDS or _is_waterlogged(blk):
        return False
    return is_safe_solid_floor(blk)


def _is_solid_stable(blk: Any) -> bool:
    return _is_solid_non_fluid(blk) and not _is_gravity_block(_block_name(blk))


def _is_hazard_above(blk: Any) -> bool:
    """判断正上方方块是否为流体或重力方块（挖掘下方后会倾泻/塌落）。"""
    if not isinstance(blk, Mapping):
        return False
    name = _block_name(blk)
    return name in _FLUIDS or _is_gravity_block(name) or _is_waterlogged(blk)


def _can_dig_cell(blk: Any, *, has_pick: bool, allow_planks: bool = False) -> tuple[bool, bool]:
    """返回 `(是否可挖/已净空, 是否需要镐)`。对未知/未加载/流体/基岩/重力方块一律返回 False。"""
    if not isinstance(blk, Mapping) or blk.get("diggable") is False:
        return (False, False)
    name = _block_name(blk)
    if not name or _is_waterlogged(blk) or _is_gravity_block(name):
        return (False, False)
    if name in _FORBIDDEN_DIG_BLOCKS or name.endswith("_shulker_box") or name.endswith("_bed") or name == "bed":
        return (False, False)
    if is_clear_space(blk):
        return (True, False)
    if name in _SOFT_DIG_BLOCKS or name.endswith(("_leaves", "_log", "_wood", "_stem", "_hyphae")):
        return (True, False)  # C-1554: logs are a hand-breakable solid seal block
    if allow_planks and name.endswith("_planks"):
        return (True, False)
    if name in _HARD_DIG_BLOCKS:
        return (has_pick, True)
    return (False, False)


def _soil_pit_stock(state, has_pick, inv_caps):
    return inv_caps >= 2 and (has_pick or any(state.count(tool) for tool in _SHOVELS))


def _soil_pit_column(snap, origin, *, diggable=True):
    x, y, z = origin
    return all(
        _block_name(blk := snap.get((x, y - depth, z))) in _SOIL_PIT_BLOCKS
        and (not diggable or _can_dig_cell(blk, has_pick=True)[0]) for depth in (1, 2, 3)
    )


def _guaranteed_cap_drop(blk: Any, *, has_pick: bool) -> bool:
    if not isinstance(blk, Mapping):
        return False
    name = _block_name(blk)
    if name not in _GUARANTEED_CAP_DROPS:
        return False
    if name in _HARD_DIG_BLOCKS and not has_pick:
        return False
    if name == "muddy_mangrove_roots":
        card_hit("C-686", "预检计入徒手挖含泥红树根的封口材料")
    return True


def _short_floor_tread(pos: Sequence[float], here: Cell) -> Cell | None:
    x, floor_y, z = here
    y = floor_y + 1
    return (x, y, z) if pos[1] >= y - 0.15 else None


def _mud_treads(snap: Mapping[Cell, dict], cells: Sequence[Cell]) -> tuple[Cell, ...]:
    return tuple((x, y, z) for x, y, z in cells if _block_name(snap.get((x, y - 1, z))) == "mud")


def _is_usable_cap(name: str, *, has_pick: bool) -> bool:
    return (name in _CAP_BLOCK_SET or name.endswith("_planks")) and _can_dig_cell(
        {"name": name}, has_pick=has_pick, allow_planks=True,
    )[0]


def _inventory_cap_names(state: "State") -> list[str]:
    inv_items = ((getattr(state, "inventory", None) or {}).get("items") or ())
    extra: list[str] = []
    seen = set(_CAP_BLOCK_ORDER)
    for row in inv_items:
        if isinstance(row, Mapping):
            nm = bare(row.get("name")).strip().lower()
            if nm not in seen and nm.endswith("_planks"):
                seen.add(nm)
                extra.append(nm)
    return [*_CAP_BLOCK_ORDER, *extra]


def _count_cap_blocks(state: "State") -> int:
    has_pick = best_pickaxe(state) is not None
    return sum(state.count(name) for name in _inventory_cap_names(state)
               if _is_usable_cap(name, has_pick=has_pick))


def _pick_cap_block(state: "State", *, exclude: str | None = None) -> Optional[str]:
    has_pick = best_pickaxe(state) is not None
    return next((name for name in _inventory_cap_names(state)
                 if name != exclude and state.count(name)
                 and _is_usable_cap(name, has_pick=has_pick)), None)


def shelter_hunger_critical(st: Mapping[str, Any]) -> bool:
    return (is_night_shelter_window(st) and float(st.get("health", 20)) <= 8
            and float(st.get("food", 20)) < 18)


def recent_hungry_pit_exit(state: "State") -> bool:
    exit_record = _hungry_pit_exits.get(state)
    return (exit_record is not None and exit_record[0] == state.world_scope()
            and time.monotonic() < exit_record[1])


def hungry_pit_surface_safe(state: "State", st: Mapping[str, Any]) -> bool:
    return (st.get("on_ground") is True and not state.active_escape_intent
            and not state.support.get("risk") and state.get_in_wall() is None
            and not state.get_recent_hurt(max_age_s=5)
            and not _night_work_blocker(state, st, clear_dist=24, min_hp=0))


def _pick_edible_food(state: "State", *, emergency: bool = False) -> Optional[str]:
    if emergency:
        if item := next((food for food in EMERGENCY_HEAL_FOODS if state.count(food)), None):
            return item
    for food in COOKED_FOOD_ORDER:
        if state.count(food) >= 1:
            return food
    for food in sorted(EDIBLE_FOODS):
        if state.count(food) >= 1:
            return food
    if emergency:
        return next((food for food in LAST_RESORT_FOODS if state.count(food)), None)
    return None


def _eat_shelter_food(ex, state, st, item, *, hungry, site, cooldowns, stop_on):
    scope = state.world_scope()
    key = scope, site, item
    previous = cooldowns.get(key)
    if previous is not None and time.monotonic() < previous:
        return False

    epoch, hp, hurt_at = ex._preempt_epoch, state.hp, state.last_hurt_at

    def interrupted():
        return (ex._preempt_epoch != epoch or state.world_scope() != scope
                or state.last_hurt_at > hurt_at or state.hp < hp
                or st.get("dimension_changing") or state.st.get("dimension_changing"))

    yaw, pitch = st.get("yaw"), st.get("pitch")
    if (callable(look := getattr(ex, "look", None)) and _is_finite_num(yaw)
            and (not _is_finite_num(pitch) or abs(pitch) < 0.7)):
        # §4.17 uses Mineflayer radians: positive pitch looks up.
        try:
            turn = look(yaw=yaw, pitch=1.2)
        except ApiError as err:
            if err.code != "unsupported_api":
                raise
        else:
            card_hit("C-1182", "避难进食前上仰，避开正前方家具")
            yield rec("look", turn, yaw=yaw, pitch=1.2)
    if interrupted():
        raise Replan("避难进食被安全抢占或切维中断")

    if hungry:
        card_hit("C-969", "避难期间残血饥饿，立即吃随身食物（包括应急食物）")
    try:
        result = ex.use_item(item, stop_on=stop_on)
    except Replan as err:
        code, extra = failure(err)
        if (code != "timeout" or "抢占" in str(err) or interrupted()
                or extra.get("cause") not in (None, "stop")
                or extra.get("interrupted_by") not in (None, "stop")
                or extra.get("dimension_changed") or extra.get("dimension_changing")):
            raise
        if hungry and previous is None:
            # Signal the first critical failure, but remember it across redispatch.
            cooldowns[key] = time.monotonic()
            raise
        cooldowns[key] = time.monotonic() + _SHELTER_FOOD_RETRY_S
        card_hit("C-1182", "室内进食超时；同处同食物冷却 45 秒并继续守夜")
        yield rec("use_item", error_code=code, item=item)
    else:
        cooldowns.pop(key, None)
        yield rec("use_item", result, item=item)
        state.refresh_inventory(ex.client)
    return True


def _hostile_dist(hostile: Mapping[str, Any], player_pos: Any) -> Optional[float]:
    raw_dist = hostile.get("dist")
    if _is_finite_num(raw_dist):
        return float(raw_dist)
    hpos = hostile.get("pos")
    if (
        isinstance(player_pos, Sequence) and not isinstance(player_pos, (str, bytes)) and len(player_pos) >= 3
        and isinstance(hpos, Sequence) and not isinstance(hpos, (str, bytes)) and len(hpos) >= 3
        and all(_is_finite_num(v) for v in (*player_pos[:3], *hpos[:3]))
    ):
        return math.dist(
            (float(player_pos[0]), float(player_pos[1]), float(player_pos[2])),
            (float(hpos[0]), float(hpos[1]), float(hpos[2])),
        )
    return None


def _dawn_hostiles(ex: "Executor", radius: int, types: Sequence[str]) -> Sequence[Mapping[str, Any]]:
    try:
        return ex.client.get_entities(radius=radius, types=types).get("entities") or ()
    except ApiError:
        return ()


def _dawn_undead_window(st: Mapping[str, Any]) -> bool:
    tod = st.get("time_of_day")
    return _is_finite_num(tod) and 23500.0 <= tod % 24000.0 < 23900.0


def _dawn_should_wait(ex: "Executor", st: Mapping[str, Any]) -> bool:
    hostile = st.get("nearest_hostile")
    dist = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, Mapping) else None
    if dist is None:
        return False
    if dist < _DAWN_SAFE_HOSTILE_DIST:
        return True
    return (
        dist < _DAWN_UNDEAD_TRACK_DIST and _dawn_undead_window(st)
        and (bare(hostile.get("name")) in _DAWN_UNDEAD or any(
            (mob_dist := _hostile_dist(mob, st.get("pos"))) is not None and mob_dist < _DAWN_UNDEAD_TRACK_DIST
            for mob in _dawn_hostiles(ex, _DAWN_UNDEAD_TRACK_DIST, _DAWN_UNDEAD)
        ))
    )


def _dawn_exit_threat(
    ex: "Executor", st: Mapping[str, Any], *, locate: bool = False,
) -> tuple[Mapping[str, Any], bool]:
    hostile = st.get("nearest_hostile")
    if not isinstance(hostile, Mapping):
        return {}, False
    dist = _hostile_dist(hostile, st.get("pos"))
    if dist is None or dist > _DAWN_REROUTE_DIST:
        return {}, False
    # A surviving undead may be shaded or out of the sun; don't assume it will burn.
    arm = dist < _DAWN_SAFE_HOSTILE_DIST or bare(hostile.get("name")) in _DAWN_APPROACH_THREATS
    need_pos = locate and hostile.get("pos") is None
    if need_pos or not arm:
        # /status §3.1 reports id/name/dist; /get_entities §3.5 adds coordinates and other mobs.
        for entity in _dawn_hostiles(ex, _DAWN_REROUTE_DIST, ("hostile",)):
            if need_pos and entity.get("id") == hostile.get("id"):
                hostile = entity
                need_pos = False
            arm = arm or bare(entity.get("name")) in _DAWN_APPROACH_THREATS
            if arm and not need_pos:
                break
    return hostile, arm


def night_respawn_eligible(state: "State") -> bool:
    from .surface_return import has_usable_pick

    return (state.night_deaths_streak > 0 and is_night_shelter_window(state.st)
            and not has_equipped_armor(state) and not has_usable_pick(state))


def is_night_pickaxe_window(st: Mapping[str, Any]) -> bool:
    """补镐可以早于避难窗口；不要提前派发地表封洞。"""
    tod = st.get("time_of_day")
    if _is_finite_num(tod):
        return bare(st.get("dimension") or "overworld") == "overworld" and 11800 <= tod % 24000 < SHELTER_DAWN_TICK
    return is_night_shelter_window(st)


def hostile_clear(st: Mapping[str, Any], distance: float) -> bool:
    hostile = st.get("nearest_hostile")
    if not hostile:
        return True
    dist = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, Mapping) else None
    return dist is not None and dist >= distance


def _mine_refuge_hostiles_isolated(
    client, state: "State", st: Mapping[str, Any], landing: Cell, *, sealed=None, work_clear_dist: float | None = None,
) -> bool:
    working = work_clear_dist is not None
    radius = work_clear_dist if working else _MINE_REFUGE_HOSTILE_RADIUS
    min_dist = DEEP_MINE_WORK_CLEARANCE if working else WORKSITE_HOSTILE_Y_GAP
    hostile = st.get("nearest_hostile")
    if (state.get_recent_hurt(max_age_s=4.0) or not isinstance(hostile, Mapping)
            or type(hostile.get("id")) is not int):
        return False
    dist = _hostile_dist(hostile, st.get("pos"))
    if dist is None or dist < min_dist or not callable(getattr(client, "get_entities", None)):
        return False
    scope = state.world_scope()
    walled_creeper = False
    try:
        # §3.1 may omit coordinates and only shows the closest mob; another mob can be on our level.
        response = client.get_entities(radius=radius, types=["hostile"])
        mobs = response.get("entities")
        if response.get("ready") is False or not isinstance(mobs, list) or len(mobs) >= 40:
            return False
        matched = below = False
        px, player_y, pz = feet_pos(st)
        lateral_rays = []
        for mob in mobs:
            if not isinstance(mob, Mapping):
                return False
            name = bare(mob.get("name"))
            if name in _RELOG_THROUGH_COVER_MOBS:
                return False
            mx, my, mz = mob_pos = point3(mob.get("pos"))
            dy = my - player_y
            if sealed is not None and block_cell(mob_pos) in sealed.get("mine_cells", ()):
                return False
            if working and (not name or math.dist((px, player_y, pz), mob_pos) < min_dist):
                return False
            if abs(dy) < WORKSITE_HOSTILE_Y_GAP:
                # A rear-only seal is not a closed room. Keep waiting only if there
                # is separately observed cover, not just because the rear plug holds.
                if not working and sealed is None:
                    return False
                # A solid wall hides a creeper from contact but not from its own fuse.
                if name == "creeper":
                    if math.dist((px, player_y, pz), mob_pos) <= _CREEPER_FACE_DIST:
                        return False
                    walled_creeper = True
                if not working and name != "creeper" and math.dist((px, player_y, pz), mob_pos) < min_dist:
                    return False
                lateral_rays.extend((
                    voxel_line_cells((px, player_y + 0.5, pz), (mx, my + 0.5, mz))[1:-1],
                    voxel_line_cells(eye_pos(st), (mx, my + 1.5, mz))[1:-1],
                ))
            matched |= _same_hostile(hostile, mob) if working else mob.get("id") == hostile["id"]
            below |= dy < 0
        if not matched or (working and not lateral_rays):
            return False
        x, y, z = landing
        # Use the same two roof levels as the refuge entry check, but require a known intact block.
        if not any(_known_box_solid(point_block(client, (x, y + dy, z), force=True)) for dy in (2, 3)):
            return False
        if below and not _known_box_solid(point_block(client, (x, y - 1, z), force=True)):
            return False
        if lateral_rays:
            cover = _terrain(client, chain.from_iterable(lateral_rays), dimension=scope[0], force=True,
                             reason="复核矿道近敌的头身视线遮挡")
            if not all(any(_known_box_solid(cover[cell]) for cell in ray) for ray in lateral_rays):
                return False
    except (ApiError, Replan):
        return False

    latest = state.st
    nearest = latest.get("nearest_hostile")
    isolated = (
        state.world_scope() == scope and latest.get("pos") == st["pos"]
        and latest.get("ready") and latest.get("alive") and latest.get("on_ground")
        and (hostile_clear(latest, radius)
             or (isinstance(nearest, Mapping) and nearest.get("id") == hostile["id"]))
        and (not working or (not latest.get("in_vehicle") and hostile_clear(latest, min_dist)
                             and (state.safety_intent or {}).get("severity") != "urgent"))
        and not shelter_hazard(state, latest) and not state.get_recent_hurt(max_age_s=4.0)
    )
    if isolated:
        if walled_creeper:
            card_hit("C-1510", "隔墙苦力怕已超出 3.5 格贴脸距离且头身双射线被实心方块完全遮挡，继续夜间作业")
        elif working:
            card_hit("C-1202", "夜间矿务复核顶板和近敌头身双线隔墙后继续")
        elif lateral_rays:
            card_hit("C-1169", "封口矿梯旁近敌高差不足，复核头身双线隔墙后继续守候")
        else:
            card_hit("C-729", "近敌隔层且掩体完好，留在矿道避险")
    return isolated


def _unblocked_close_hostile(ex: "Executor", state: "State", st: Mapping[str, Any], *,
                             max_dist: float = _WAIT_BREACH_HOSTILE_RANGE) -> str:
    """Name a hostile within melee range with both eye and torso rays free of solid blocks."""
    hostile = st.get("nearest_hostile")
    client = getattr(ex, "client", None)
    if not isinstance(hostile, Mapping) or not callable(getattr(client, "get_entities", None)):
        return ""
    dist = _hostile_dist(hostile, st.get("pos"))
    if dist is None or dist > max_dist:
        return ""
    try:
        response = client.get_entities(radius=max(3, math.ceil(max_dist)), types=["hostile"])
    except (ApiError, TimeoutError):
        return ""
    mobs = response.get("entities") if isinstance(response, Mapping) else None
    if not isinstance(mobs, list) or not mobs or len(mobs) >= 40:
        return ""
    px, py, pz = feet_pos(st)
    eye, body = eye_pos(st), (px, py + 0.85, pz)
    rays: list[tuple[str, list[Cell], list[Cell]]] = []
    for mob in mobs:
        if not isinstance(mob, Mapping):
            continue
        name = bare(mob.get("name"))
        try:
            mx, my, mz = point3(mob.get("pos"))
        except Replan:
            continue
        if not name or math.dist((px, py, pz), (mx, my, mz)) > max_dist:
            continue
        rays.append((
            name,
            voxel_line_cells(eye, (mx, my + 1.5, mz))[1:-1],
            voxel_line_cells(body, (mx, my + 0.5, mz))[1:-1],
        ))
    if not rays:
        return ""
    cells = tuple(dict.fromkeys(chain.from_iterable(ray for _, head, torso in rays for ray in (head, torso))))
    try:
        observed = _terrain(client, cells, dimension=state.world_scope()[0], force=True,
                            reason="复核封口等待近敌是否被实心墙隔开")
    except (ApiError, Replan):
        return ""

    def blocked(ray: Sequence[Cell]) -> bool:
        # Adjacent entities have no intermediate cell; a solid ray is what keeps them out.
        return bool(ray) and all(_is_solid_stable(observed.get(cell, {})) for cell in ray)

    for name, head, torso in rays:
        if not blocked(head) and not blocked(torso):
            return name
    return ""


def wait_damage_reason(
    state: "State", st: Mapping[str, Any], hurt_at_entry: float, hp_ref: Optional[float],
) -> str:
    """Per-beat damage check for a sealed shelter wait.

    A surface pit (dig2_anchor_fill1 / dig3_fill1 / bury) has neither a work loop nor a seal
    recheck, so nothing noticed a mob at the pit mouth: ep-001019 waited through 25 spider hits
    (18.3 -> 0.69 hp) and died. Starvation ticks are excluded because the hungry pit has its own
    timed exit (C-969); an unexplained hp drop is only damage evidence together with an adjacent
    attacker, since the mining-safety sample uses bare hp drops for its own purpose.
    """
    from .mine_exit_steps import is_starvation_hurt

    hurt = state.get_recent_hurt(max_age_s=_WAIT_HURT_WINDOW_S)
    if hurt and state.last_hurt_at > hurt_at_entry and not is_starvation_hurt(hurt):
        return f"避难等待期间新受伤（{bare(hurt.get('source')) or '未知来源'}）"
    hp = st.get("health")
    if not (_is_finite_num(hp) and hp_ref is not None and hp < hp_ref - _WAIT_HP_DROP
            and float(st.get("food", 20)) > 0):
        return ""
    hostile = st.get("nearest_hostile")
    dist = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, Mapping) and hostile else None
    if dist is not None and dist <= _WAIT_MELEE_REACH:
        return f"避难等待期间血量下降且 {dist:.1f}m 内有敌怪"
    return ""


def _shelter_wait_breach(ex: "Executor", state: "State", st: Mapping[str, Any], *,
                         hp_guard: Optional[float]) -> str:
    hurt = state.get_recent_hurt(max_age_s=2.5)
    if hurt:
        source = bare(hurt.get("source")).strip().lower()
        if source not in _WAIT_ENV_HURTS:
            return f"受击({source or 'unknown'})"
    hp = st.get("health")
    dropped = (_is_finite_num(hp) and _is_finite_num(hp_guard) and hp < hp_guard - 0.05)
    hostile = st.get("nearest_hostile")
    dist = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, Mapping) else None
    close = dist is not None and dist <= _WAIT_BREACH_HOSTILE_RANGE
    # A health drop with no hostile near the sealed stance is starvation/mining damage,
    # not proof that something climbed in; the food and hazard paths already cover it.
    if not (dropped or close):
        return ""
    name = _unblocked_close_hostile(
        ex, state, st, max_dist=_WAIT_DAMAGE_HOSTILE_RANGE if dropped else _WAIT_BREACH_HOSTILE_RANGE,
    )
    if not name:
        return ""
    if dropped:
        return f"掉血 {float(hp_guard):.1f}->{float(hp):.1f} 且 {name} 无实心墙隔开"
    return f"近身 {name} 未被实心墙隔开"


def _guard_shelter_excavation(state: "State", st: Mapping[str, Any]) -> None:
    hostile = st.get("nearest_hostile")
    dist = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, Mapping) else None
    if (dist is not None and dist <= 8.0 and
            (state.hp <= 14.0 or state.get_recent_hurt(max_age_s=3.0))):
        why = f"避难开挖暂停：{bare(hostile.get('name'))} 距离 {dist:.1f}m，交回反击/脱险"
        if not state.safety_intent and not shelter_hazard(state, st) and state.get_in_wall() is None:
            state.set_safety_intent({"kind": "flee", "why": why, "expires_at": time.monotonic() + 3.0})
        card_hit("C-615", "低血或刚受击且有八格内敌怪，停止露天开挖并交回安全层")
        raise Replan(why)


def _night_work_blocker(
    state: "State", st: Mapping[str, Any], *, clear_dist: float | None, min_hp: float,
    ignore_recent_hurt: bool = False, hurt_window_s: float = 3.0,
) -> str:
    if st.get("ready") is False:
        return "not_ready"
    if st.get("alive") is False:
        return "not_alive"
    if state.in_safe_mode:
        return "safe_mode"
    hp = st.get("health", 20.0)
    if not _is_finite_num(hp) or hp < min_hp:
        return "health"
    if clear_dist is not None and not hostile_clear(st, clear_dist):
        return "hostile_clearance"
    for field in ("in_water", "submerged", "on_fire", "in_lava", "in_vehicle"):
        if st.get(field):
            return field
    if not ignore_recent_hurt and state.get_recent_hurt(max_age_s=hurt_window_s):
        return "recent_hurt"
    return ""


def worksite_hostile_on_other_layer(state: "State", st: Mapping[str, Any], *, clear_dist: float, client=None) -> bool:
    """Use only at a covered site. Missing evidence leaves the ordinary distance guard in force."""
    hostile, pos = st.get("nearest_hostile"), st.get("pos")
    if not isinstance(hostile, Mapping) or not _move_position(pos):
        return False
    dist = _hostile_dist(hostile, pos)
    if (dist is None or not WORKSITE_HOSTILE_Y_GAP <= dist < clear_dist
            or state.get_recent_hurt(max_age_s=4.0)):
        return False
    mob_pos = _night_work_hostile_position(state, st, hostile, dist, clear_dist, client)
    return (mob_pos is not None and abs(mob_pos[1] - pos[1]) >= WORKSITE_HOSTILE_Y_GAP
            and not state.get_recent_hurt(max_age_s=4.0))


def _night_work_hostile_position(state, st, hostile, dist, clear_dist, client):
    pos = st["pos"]
    direct = _move_position(hostile.get("pos"))
    if not direct and not bare(hostile.get("name")):
        return None
    mob_pos = worksite_hostile_position(st, hostile, state, client, radius=clear_dist)
    return mob_pos if mob_pos is not None and (direct or abs(math.dist(pos, mob_pos) - dist) <= 0.5) else None


def _covered_night_stance(state: "State", st: Mapping[str, Any], client) -> bool:
    from .mine_return import _NATURAL_MINE_CEILING, is_in_known_mine

    pos = st.get("pos")
    if (st.get("on_ground") is not True or not _move_position(pos)
            or bare(st.get("dimension") or "overworld") != "overworld"):
        return False
    if (shelter := shelter_at_stance(state, st)) is not None:
        return bool(shelter.get("cap") and not shelter.get("opening")
                    and shelter.get("kind") not in ("surface_box", "spawn_shelter"))
    if is_in_known_mine(state, pos, require_record=True):
        return True
    # Low elevation alone can be an exposed ravine. Require known rock overhead.
    if pos[1] > 55:
        return False
    x, y, z = block_cell(pos)
    cells = ((x, y + 2, z), (x, y + 3, z))  # A descending stair can have three blocks of headroom.
    cache = voxel_cache_for(state)
    if any(bare(cache.peek_block(cell, dimension="overworld").get("name")) in _NATURAL_MINE_CEILING
           for cell in cells):
        return True
    if client is None:
        return False
    try:
        roofs = shelter_blocks(client, cells, dimension="overworld", reason="核实低层夜间作业站位顶板")
    except ApiError:
        return False
    return any(bare(roof.get("name")) in _NATURAL_MINE_CEILING for roof in roofs.values())


def _landmark_mine_at_stance(state: "State", st: Mapping[str, Any]) -> bool:
    return (st.get("on_ground") is True and is_mine_night_window(st)
            and (shelter := shelter_at_stance(state, st)) is not None
            and shelter.get("kind") == "mine" and bool(shelter.get("cap")))


def covered_landmark_mine(state: "State", st: Mapping[str, Any]) -> bool:
    return state.is_in_sealed_shelter() and _landmark_mine_at_stance(state, st)


def _deep_mine_shelter_at_stance(state: "State", st: Mapping[str, Any]) -> bool:
    pos = st.get("pos")
    return _move_position(pos) and pos[1] < DEEP_MINE_WORK_MAX_Y and _landmark_mine_at_stance(state, st)


def deep_sealed_mine(state: "State", st: Mapping[str, Any]) -> bool:
    pos = st.get("pos")
    return _move_position(pos) and pos[1] < DEEP_MINE_WORK_MAX_Y and covered_landmark_mine(state, st)


def night_work_safety(
    state: "State", st: Mapping[str, Any], *, clear_dist: float, min_hp: float, client=None,
    ignore_recent_hurt: bool = False, sealed_work: bool = False,
    verified_tread: Cell | None = None, verify_isolation: bool = False,
) -> tuple[str, bool]:
    """Return the blocker and vertical exemption. Sealed work checks supplies separately."""
    mine_clearance = None if verify_isolation else DEEP_MINE_WORK_CLEARANCE
    if not sealed_work and deep_sealed_mine(state, st):
        food = st.get("food")
        if not _is_finite_num(food):
            return "food", False
        if food < DEEP_MINE_WORK_MIN_FOOD:
            if food < DEEP_MINE_NO_FOOD_MINE_FLOOR or _pick_edible_food(state) is not None:
                return "food", False
            if not _is_finite_num(st.get("health")):
                return "health", False
            reason = _night_work_blocker(
                state, st, clear_dist=mine_clearance, min_hp=10.0, hurt_window_s=4.0,
                ignore_recent_hurt=ignore_recent_hurt,
            )
            if not reason and verify_isolation:
                reason = _night_mine_hostile_blocker(state, st, client, clear_dist)
            if not reason:
                card_hit("C-1023", "深层封口矿道无粮，饱食至少八且安全，放行夜间矿务")
            return reason, False
        reason = _night_work_blocker(state, st, clear_dist=mine_clearance, min_hp=DEEP_MINE_WORK_MIN_HP,
                                     ignore_recent_hurt=ignore_recent_hurt)
        if not reason and verify_isolation:
            reason = _night_mine_hostile_blocker(state, st, client, clear_dist)
        if not reason and (st.get("health", 20.0) < min_hp
                           or (not verify_isolation and not hostile_clear(st, clear_dist))):
            card_hit("C-967", "深层封口矿道饱食达标，降低血量或原敌情距离门槛")
        return reason, False
    # A recent hit invalidates sealed state; don't fall through to the shorter open-site guard.
    if (not ignore_recent_hurt and _is_finite_num(food := st.get("food")) and food < DEEP_MINE_WORK_MIN_FOOD
            and state.get_recent_hurt(max_age_s=4.0) and _deep_mine_shelter_at_stance(state, st)):
        return "recent_hurt", False
    if sealed_work and not _is_finite_num(st.get("health")):
        return "health", False
    reason = _night_work_blocker(state, st, clear_dist=None, min_hp=min_hp,
                                 hurt_window_s=4.0 if sealed_work else 3.0, ignore_recent_hurt=ignore_recent_hurt)
    if reason:
        return reason, False
    if verify_isolation:
        return _night_mine_hostile_blocker(state, st, client, clear_dist, verified_tread), False
    hostile = st.get("nearest_hostile")
    if not hostile:
        return "", False
    dist = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, Mapping) else None
    if dist is not None and dist >= clear_dist:
        return "", False
    if (dist is not None and dist >= DEEP_MINE_WORK_CLEARANCE and _move_position(st.get("pos"))
            and not state.get_recent_hurt(max_age_s=4.0)):
        here = block_cell(st["pos"])
        if (covered := _covered_night_stance(state, st, client)) or (
            st.get("on_ground") is True and verified_tread == here
            and bare(st.get("dimension")) == "overworld"
        ):
            mob_pos = _night_work_hostile_position(state, st, hostile, dist, clear_dist, client)
            if mob_pos is not None:
                dy = abs(mob_pos[1] - st["pos"][1])
                if (covered and dy >= WORKSITE_HOSTILE_Y_GAP and dist >= WORKSITE_HOSTILE_Y_GAP
                        and not state.get_recent_hurt(max_age_s=4.0)):
                    return "", True
                if dy < WORKSITE_HOSTILE_Y_GAP and _mine_refuge_hostiles_isolated(
                    client, state, st, here, sealed=shelter_at_stance(state, st), work_clear_dist=clear_dist,
                ):
                    return "", False  # Only the vertical exemption counts toward C-588.
    return "hostile_clearance", False


def _night_mine_hostile_blocker(state, st, client, clear_dist, verified_tread=None):
    if hostile_clear(st, clear_dist):
        return ""
    pos = st.get("pos")
    if (state.get_recent_hurt(max_age_s=4.0) or st.get("on_ground") is not True or not _move_position(pos)
            or not (_covered_night_stance(state, st, client)
                    or (bare(st.get("dimension")) == "overworld" and block_cell(pos) == verified_tread))):
        return "hostile_clearance"
    # A one-block wall hides a mob from the distance field, not from a closed component:
    # trust the observed seal even for a mob inside the old three-metre ring.
    if isolated_night_mine_hostiles(client, state, st, radius=clear_dist, min_dist=0.0,
                                    full_blocks=_NIGHT_MINE_FULL_BLOCKS):
        nearest = st.get("nearest_hostile")
        dist = _hostile_dist(nearest, pos) if isinstance(nearest, Mapping) else None
        if dist is not None and dist < DEEP_MINE_WORK_CLEARANCE:
            card_hit("C-1510", f"封口矿道 {dist:.1f}m 敌怪已由封闭连通域证实隔绝，继续夜间作业")
        else:
            card_hit("C-1299", "区块段已确认封闭连通域且无八格内可见敌怪，继续夜矿")
        return ""
    return "hostile_clearance"


def safe_for_night_work(
    state: "State", st: Mapping[str, Any], *, clear_dist: float, min_hp: float = 14.0, client=None,
    ignore_recent_hurt: bool = False, sealed_work: bool = False,
    verified_tread: Cell | None = None, verify_isolation: bool = False,
) -> bool:
    reason, waived = night_work_safety(state, st, clear_dist=clear_dist, min_hp=min_hp, client=client,
                                       ignore_recent_hurt=ignore_recent_hurt, sealed_work=sealed_work,
                                       verified_tread=verified_tread, verify_isolation=verify_isolation)
    if waived:
        card_hit("C-588", "已知覆盖站位的夜间作业放行高差至少四格的近敌")
    return not reason


def shelter_work_blocker(state: "State", st: Mapping[str, Any]) -> str:
    if not is_night_shelter_window(st):
        return "daylight"
    hostile = st.get("nearest_hostile")
    clear_dist = 8.0 if isinstance(hostile, Mapping) and bare(hostile.get("name")) == "creeper" else 5.0
    reason = _night_work_blocker(state, st, clear_dist=clear_dist, min_hp=14.0)
    if reason:
        return reason
    if not state.is_in_sealed_shelter():
        # State keeps a separate four-second hurt guard for a sealed shelter.
        return "recent_hurt" if state.get_recent_hurt(max_age_s=4.0) else "sealed_state"
    return ""


def safe_for_shelter_work(state: "State", st: Mapping[str, Any]) -> bool:
    return not shelter_work_blocker(state, st)


def shelter_at_stance(state: "State", st: Mapping[str, Any]) -> Optional[dict]:
    """定位当前避难站位，不把受伤或进水误判为已经出洞。"""
    info = state.get_sealed_shelter()
    if (not info or st.get("ready") is False or st.get("alive") is False
            or bare(st.get("dimension") or "overworld") != info.get("dim", "overworld")
            or not st.get("pos") or not info.get("pos")):
        return None
    here = block_cell(st["pos"])
    if info.get("kind") == "mine":
        return info if info.get("scope") == state.world_scope() and here in info.get("mine_cells", ()) else None
    if st.get("on_ground") is True and (tread := _short_floor_tread(st["pos"], here)) in info.get("mud_treads", ()):
        here = tread
    x, y, z = block_cell(info["pos"])
    if here == (x, y, z):
        return info
    if info.get("opening"):
        if here in info.get("exit_cells", ()) or (info.get("kind") != "alcove" and here == (x, y + 1, z)):
            return info
    return None


def mine_side_trip_seals(state, st: Mapping[str, Any]) -> tuple:
    """Keep these plugs protected after a side trip walks out of its starting stance."""
    info = shelter_at_stance(state, st)
    if info is None or info.get("kind") != "mine" or not info.get("cap"):
        return ()
    return (tuple(info["cap"]), *info.get("exit_plan", {}).get("seal_cells", ()), *info.get("breach_plugs", ()))


def shelter_hazard(state: "State", st: Mapping[str, Any]) -> bool:
    if any(st.get(k) for k in ("in_water", "submerged", "on_fire", "in_lava")):
        return True
    hurt = state.get_recent_hurt(max_age_s=3.0) or {}
    source = bare(hurt.get("source")).replace("_", "").lower()
    return source in ("inwall", "suffocation", "fallingblock", "fallinganvil")


def _dawn_reached(st: Mapping[str, Any]) -> bool:
    tod = st.get("time_of_day")
    if not _is_finite_num(tod):
        return st.get("is_day") is True
    tod_mod = tod % 24000.0
    return tod_mod >= SHELTER_DAWN_TICK or not is_night_shelter_window(st)


def stalled_cover_recovery_pending(state, st, info):
    return (info.get("stalled_recovery") and not info.get("opening") and state.is_in_sealed_shelter()
            and state.hp <= max(6, state.config.hp_crit)
            and (st.get("food", 20) >= 18 or _pick_edible_food(state, emergency=True)
                 or not hostile_clear(st, 6.0)))


def should_open_shelter(state: "State", st: Mapping[str, Any]) -> bool:
    """派发出窖技能；黎明敌怪净空由技能在封口内轮询。"""
    if shelter_hazard(state, st):
        return True
    info = shelter_at_stance(state, st)
    if info is not None and stalled_cover_recovery_pending(state, st, info):
        return False
    if info is not None and info.get("food_cover") and not hostile_clear(st, 16.0):
        card_hit("C-1515", "残血无粮封口保留到周边 16 格净空")
        return False
    mine = info is not None and info.get("kind") == "mine"
    day = not is_mine_night_window(st) if mine else _dawn_reached(st)
    if not state.in_safe_mode and day:
        return True
    if mine:
        from .mine_shelter import mine_shelter_hazard

        return mine_shelter_hazard(state, st, info)
    return False


def shelter_exit_needs_pick(state: "State", info: Mapping[str, Any]) -> bool:
    if (info.get("kind") in (BURY_MODE, "mine", "surface_box", "spawn_shelter")
            or info.get("walk_only_exit") or not info.get("exit_plan")):
        return False
    # Once opening begins, the entry-time budget may count rock already removed or
    # on a replaced stair. Only a hard cut actually reached can block that route again.
    return bool(info.get("exit_pick_blocked", info.get("exit_pick_uses"))) and best_pickaxe(state) is None


def shelter_exit_pick_work_safe(state: "State", st: Mapping[str, Any]) -> bool:
    return (
        st.get("on_ground") is True and not st.get("in_vehicle") and not state.in_safe_mode
        and state.hp >= 14.0 and not state.get_in_wall() and not state.get_recent_hurt(max_age_s=4.0)
        and not shelter_hazard(state, st) and hostile_clear(st, _WORK_CREEPER_RADIUS)
    )


def shelter_static_allowed(state: "State", st: Mapping[str, Any], info: Mapping[str, Any]) -> bool:
    """State-only gate; observations must also confirm the seal and creeper clearance."""
    if info.get("kind") == BURY_MODE:
        return False  # Neither the walls nor the reserved fill are available for night work.
    hp = st.get("health")
    hostile = st.get("nearest_hostile")
    if isinstance(hostile, Mapping) and bare(hostile.get("name")) == "creeper":
        dist = _hostile_dist(hostile, st.get("pos"))
        if dist is None or dist <= _WORK_CREEPER_RADIUS:
            return False
    return (
        bool(info.get("cap")) and not info.get("opening")
        and st.get("ready") is not False and st.get("alive") is not False
        and st.get("on_ground") is not False and not st.get("in_vehicle")
        and not state.in_safe_mode and is_night_shelter_window(st) and not _dawn_reached(st)
        and _is_finite_num(hp) and hp >= 4.0
        and not shelter_hazard(state, st) and not state.get_recent_hurt(max_age_s=5.0)
    )


def _shelter_precondition_reason(state: "State", *, relocation_only: bool = False) -> str:
    st = state_snap(state)
    if st.get("ready") is False:
        return "世界加载尚未就绪"
    if st.get("alive") is False:
        return "角色未存活，无法挖洞避险"
    dim = state_dim(state)
    if dim != "overworld":
        return f"维度 {dim} 不支持夜间挖洞避险"
    if st.get("in_water") or st.get("in_lava") or st.get("submerged") or st.get("in_vehicle"):
        return "当前处于液体或载具中，无法原地挖洞避险"
    pos = st.get("pos")
    if not (
        isinstance(pos, Sequence) and not isinstance(pos, (str, bytes)) and len(pos) >= 3
        and all(_is_finite_num(v) for v in pos[:3])
    ):
        return "缺少有效的当前三维坐标"
    fx, fy, fz = block_cell(pos[:3])
    if fy < 50:
        return f"当前高度 y={fy} 低于 50，禁止原地挖洞避险"
    if not relocation_only and is_protected_cell((fx, fy, fz)):
        return "当前位于保护区内，禁止原地挖洞"
    hostile = st.get("nearest_hostile")
    if isinstance(hostile, Mapping) and hostile:
        hname = bare(hostile.get("name")).strip().lower()
        hdist = _hostile_dist(hostile, pos)
        if hdist is not None:
            if hname == "creeper" and hdist < 7.5:
                return f"附近苦力怕距离 {hdist:.1f}m < 7.5m，需先拉开距离"
            if hdist < 6.0:
                return f"附近敌对生物距离 {hdist:.1f}m < 6.0m，需先拉开距离"
    return ""


def _spawn_soil_relocation_allowed(state):
    x, _, z = block_cell(state.pos)
    spawn = memo_for(state).get_spawn(dimension=state_dim(state))
    return (spawn is not None and _spawn_xz_dist(x, z, spawn) <= _SPAWN_PIT_RADIUS
            and _soil_pit_stock(state, best_pickaxe(state) is not None, _count_cap_blocks(state)))


def can_dig_night_shelter(state: "State") -> bool:
    """供 `policy.py` 调用的环境/安全前置检查（主世界、非液体/保护区、y>=50、无贴脸敌对）。"""
    return _shelter_precondition_reason(state) == ""


def _collect_core_probe_cells(fx: int, fy: int, fz: int, *, allow_vertical: bool) -> list[tuple[int, int, int]]:
    """总是查脚下四格；允许竖挖时同时预取两种坑的侧壁、净空与出口承重。"""
    if not allow_vertical:
        return [
            *((fx, fy - depth, fz) for depth in range(1, 5)),
            *((fx + dx, fy + dy, fz + dz) for dx, dz in _CARDINAL_DIRS for dy in (-1, 0)),
        ]
    cells: set[tuple[int, int, int]] = {(fx, fy + dy, fz) for dy in range(-4, 3)}
    # -3/-2 是深坑侧壁，-2/-1 是浅坑侧壁；0 用于锚点和低位临水检查。
    for dx, dz in _CARDINAL_DIRS:
        for dy in (-3, -2, -1, 0):
            cells.add((fx + dx, fy + dy, fz + dz))
    return sorted(cells)


def _collect_alcove_cells_for_dir(fx: int, fy: int, fz: int, dx: int, dz: int) -> list[tuple[int, int, int]]:
    cells: set[tuple[int, int, int]] = {
        (fx + dx, fy + 1, fz + dz), (fx + dx, fy + 2, fz + dz),
        (fx + 2 * dx, fy - 1, fz + 2 * dz), (fx + 2 * dx, fy, fz + 2 * dz),
        (fx + 2 * dx, fy + 1, fz + 2 * dz), (fx + 2 * dx, fy + 2, fz + 2 * dz),
        (fx + 3 * dx, fy, fz + 3 * dz), (fx + 3 * dx, fy + 1, fz + 3 * dz),
    }
    for rx, rz in ((-dz, dx), (dz, -dx)):
        for dy in (0, 1):
            cells.add((fx + dx + rx, fy + dy, fz + dz + rz))
            cells.add((fx + 2 * dx + rx, fy + dy, fz + 2 * dz + rz))
    return sorted(cells)


def _collect_exit_cells_for_dir(fx: int, fy: int, fz: int, dx: int, dz: int) -> list[tuple[int, int, int]]:
    cells: set[tuple[int, int, int]] = {
        (fx + dx, fy + 1, fz + dz), (fx + dx, fy + 2, fz + dz),
    }
    for dy in range(-2, 3):
        cells.add((fx + 2 * dx, fy + dy, fz + 2 * dz))
        cells.add((fx + 3 * dx, fy + dy, fz + 3 * dz))
    return sorted(cells)


def _plan_alcove(
    snap: Mapping[tuple[int, int, int], dict],
    fx: int, fy: int, fz: int,
    *,
    has_pick: bool,
    inv_caps: int,
    failed_entries: Sequence[tuple[int, int, int]],
    spawn: Sequence[int] | None,
    cooling: Container[_ShelterDigKey] = (),
    reject: Callable[[str, str], None] | None = None,
) -> Optional[dict[str, Any]]:
    def declined(why):
        if reject is not None:
            reject("alcove", why)

    if not _is_solid_non_fluid(snap.get((fx, fy - 1, fz))):
        return declined("unsafe_neighbor")
    for dx, dz in _CARDINAL_DIRS:
        c1_0 = (fx + dx, fy, fz + dz)
        c1_1 = (fx + dx, fy + 1, fz + dz)
        c2_0 = (fx + 2 * dx, fy, fz + 2 * dz)
        c2_1 = (fx + 2 * dx, fy + 1, fz + 2 * dz)
        if c2_0 in failed_entries:
            declined("reach")
            continue
        dig_cells = (c1_0, c1_1, c2_0, c2_1)
        if ((fx, fy, fz), (dx, dz)) in cooling or any(c in cooling for c in dig_cells):
            card_hit("C-994", "跳过挖掘未确认仍在冷却的壁龛方向")
            declined("budget")
            continue
        if any(is_protected_cell(c) or _in_spawn_column(c, spawn) for c in dig_cells):
            declined("protected")
            continue
        if not (_is_solid_non_fluid(snap.get((fx + dx, fy - 1, fz + dz)))
                and _is_solid_non_fluid(snap.get((fx + 2 * dx, fy - 1, fz + 2 * dz)))):
            declined("unsafe_neighbor")
            continue
        # 顶盖：内室上方必须稳定实体，入口上方禁止液体/重力方块
        if _is_hazard_above(snap.get((fx + dx, fy + 2, fz + dz))):
            declined("unsafe_neighbor")
            continue
        if not _is_solid_stable(snap.get((fx + 2 * dx, fy + 2, fz + 2 * dz))):
            declined("headroom")
            continue
        # 内室后墙与左右侧壁必须为稳定非流体实心方块；入口两侧不可有流体/落沙
        if not (_is_solid_stable(snap.get((fx + 3 * dx, fy, fz + 3 * dz)))
                and _is_solid_stable(snap.get((fx + 3 * dx, fy + 1, fz + 3 * dz)))):
            declined("unsafe_neighbor")
            continue
        walls_ok = True
        for rx, rz in ((-dz, dx), (dz, -dx)):
            for dy in (0, 1):
                if _is_hazard_above(snap.get((fx + dx + rx, fy + dy, fz + dz + rz))):
                    walls_ok = False
                    break
                if not _is_solid_stable(snap.get((fx + 2 * dx + rx, fy + dy, fz + 2 * dz + rz))):
                    walls_ok = False
                    break
            if not walls_ok:
                break
        if not walls_ok:
            declined("unsafe_neighbor")
            continue

        dig_ok = True
        guaranteed_drops = 0
        for c in dig_cells:
            blk = snap.get(c)
            ok, _ = _can_dig_cell(blk, has_pick=has_pick)
            if not ok:
                dig_ok = False
                break
            if not is_clear_space(blk) and _guaranteed_cap_drop(blk, has_pick=has_pick):
                guaranteed_drops += 1
        if not dig_ok or inv_caps + guaranteed_drops < 2:
            declined("no_cap_block" if dig_ok else "no_tool_or_dig")
            continue
        return {
            "mode": "alcove",
            "dir": (dx, dz),
            "dig_cells": dig_cells,
            "seal_cells": (c1_0, c1_1),
            "inner_cell": (fx + 2 * dx, fy, fz + 2 * dz),
            "cap_cell": c1_1,
            "stand_y": fy,
        }
    return None


def _can_clear_exit_column(
    snap: Mapping[tuple[int, int, int], dict],
    x: int,
    z: int,
    bottom: int,
    top: int,
    *,
    has_pick: bool,
    cooling: Container[_ShelterDigKey] = (),
) -> bool:
    """检查出口列净空与顶上流体/落沙。"""
    above = snap.get((x, top + 1, z))
    if _is_hazard_above(above):
        return False
    for y in range(bottom, top + 1):
        cell = (x, y, z)
        if cell in cooling:
            card_hit("C-994", "跳过挖掘未确认仍在冷却的避难出口格")
            return False
        blk = snap.get(cell)
        if is_clear_space(blk):
            continue
        if (is_protected_cell(cell) or (y == top and not _block_name(above))
                or not _can_dig_cell(blk, has_pick=has_pick)[0]):
            return False
    return True


def _stair_exit_y(
    snap: Mapping[tuple[int, int, int], dict],
    fx: int, fy: int, fz: int, dx: int, dz: int,
    *, depth: int, has_pick: bool,
    cooling: Container[_ShelterDigKey] = (),
) -> Optional[int]:
    for step in range(1, depth + 1):
        x, z = fx + step * dx, fz + step * dz
        y = fy - depth + step
        if step == depth and not _is_solid_non_fluid(snap.get((x, y - 1, z))):
            y -= 1  # 地表比入口低一格
        if not _is_solid_non_fluid(snap.get((x, y - 1, z))):
            return None
        top = fy + 1 if step == 1 else y + 1  # 第一跳需要额外净空。
        if not _can_clear_exit_column(snap, x, z, y, top, has_pick=has_pick, cooling=cooling):
            return None
    return y


def _stair_route(
    fx: int, fy: int, fz: int, dx: int, dz: int, *, depth: int, exit_y: int,
) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (fx + step * dx, exit_y if step == depth else fy - depth + step, fz + step * dz)
        for step in range(1, depth + 1)
    )


def _plan_dig3_fill1(
    snap: Mapping[tuple[int, int, int], dict],
    fx: int, fy: int, fz: int,
    *,
    has_pick: bool,
    inv_caps: int,
    cooling: Container[_ShelterDigKey] = (),
    reject: Callable[[str, str], None] | None = None,
) -> Optional[dict[str, Any]]:
    d1 = (fx, fy - 1, fz)
    d2 = (fx, fy - 2, fz)
    d3 = (fx, fy - 3, fz)
    floor = (fx, fy - 4, fz)
    pit_cells = (d1, d2, d3)
    foot = (fx, fy, fz)
    cover = snap.get(foot)

    def declined(why, mode="pit"):
        if reject is not None:
            reject(mode, why)

    if _block_name(cover) == "snow" and (
        foot in cooling or is_protected_cell(foot) or not _can_dig_cell(cover, has_pick=False)[0]
    ):
        card_hit("C-1066", "挖三填一跳过不能清除脚下顶层雪的站点")
        return declined("headroom")
    if any(c in cooling for c in pit_cells):
        card_hit("C-994", "挖三填一跳过未确认的冷却挖掘格")
        return declined("budget")
    if any(is_protected_cell(c) for c in pit_cells):
        return declined("protected")
    if not _is_solid_non_fluid(snap.get(floor)):
        return declined("unsafe_neighbor")

    guaranteed_drops = 0
    for c in pit_cells:
        blk = snap.get(c)
        if is_clear_space(blk):
            return declined("unsafe_neighbor")  # 不挖入空洞/地下洞穴
        ok, _ = _can_dig_cell(blk, has_pick=has_pick)
        if not ok:
            return declined("no_tool_or_dig")
        if _guaranteed_cap_drop(blk, has_pick=has_pick):
            guaranteed_drops += 1

    if inv_caps + guaranteed_drops < 1:
        return declined("no_cap_block")

    # y-1 是封顶放置的支撑层；其下两层是坑内头、脚的侧壁。
    has_ref_support = False
    for ndx, ndz in _CARDINAL_DIRS:
        for dy in (-1, -2, -3):
            nb = snap.get((fx + ndx, fy + dy, fz + ndz))
            if _is_hazard_above(nb):
                return declined("unsafe_neighbor")
            if dy == -1:
                has_ref_support = has_ref_support or _is_solid_non_fluid(nb)
            elif not _known_box_solid(nb):
                card_hit("C-659", "挖三填一坑的头脚侧壁未封严，拒绝下挖")
                return declined("unsafe_neighbor")
    if not has_ref_support:
        return declined("no_anchor")

    if not _can_clear_exit_column(snap, fx, fz, fy, fy + 1, has_pick=has_pick, cooling=cooling):
        return declined("headroom", "stair")

    # 检查至少存在一个可挖出地表阶梯出口方向
    for edx, edz in _CARDINAL_DIRS:
        exit_y = _stair_exit_y(snap, fx, fy, fz, edx, edz, depth=3, has_pick=has_pick, cooling=cooling)
        if exit_y is None:
            continue
        return {
            "mode": "dig3_fill1",
            "dig_cells": pit_cells,
            "cap_cell": d1,
            "stand_y": fy - 3,
            "exit_dir": (edx, edz),
            "exit_y": exit_y,
        }
    declined("no_exit")
    return declined("reach", "stair")


def _plan_dig2_anchor_fill1(
    snap: Mapping[tuple[int, int, int], dict],
    fx: int, fy: int, fz: int,
    *,
    has_pick: bool,
    inv_caps: int,
    cooling: Container[_ShelterDigKey] = (),
    soil_fallback: bool = False,
    spawn: Sequence[int] | None = None,
    reject: Callable[[str, str], None] | None = None,
) -> Optional[dict[str, Any]]:
    d1 = (fx, fy - 1, fz)
    d2 = (fx, fy - 2, fz)
    floor = (fx, fy - 3, fz)
    cap = (fx, fy, fz)

    def declined(why, mode="pit"):
        if reject is not None:
            reject(mode, why)

    if any(c in cooling for c in (d1, d2, cap)):
        card_hit("C-994", "挖二锚点坑跳过未确认的冷却挖掘格或封口格")
        return declined("budget")
    if any(is_protected_cell(c) for c in (d1, d2, cap)):
        return declined("protected")
    cover = snap.get(cap)
    if not is_clear_space(cover):
        return declined("entity_overlap")
    if _block_name(cover) == "snow" and not _can_dig_cell(cover, has_pick=False)[0]:
        card_hit("C-1066", "挖二锚点坑跳过不能清除脚下顶层雪的站点")
        return declined("headroom")
    if not _is_solid_non_fluid(snap.get(floor)):
        return declined("unsafe_neighbor")
    if not _can_clear_exit_column(snap, fx, fz, fy + 1, fy + 1, has_pick=has_pick, cooling=cooling):
        return declined("headroom", "stair")

    guaranteed_drops = 0
    for c in (d1, d2):
        blk = snap.get(c)
        if is_clear_space(blk):
            return declined("unsafe_neighbor")
        ok, _ = _can_dig_cell(blk, has_pick=has_pick)
        if not ok:
            return declined("no_tool_or_dig")
        if _guaranteed_cap_drop(blk, has_pick=has_pick):
            guaranteed_drops += 1

    if inv_caps + guaranteed_drops < 2:
        return declined("no_cap_block")

    for ndx, ndz in _CARDINAL_DIRS:
        for dy in (-1, -2):
            nb = snap.get((fx + ndx, fy + dy, fz + ndz))
            if _is_hazard_above(nb):
                return declined("unsafe_neighbor")
            if not _known_box_solid(nb):
                card_hit("C-659", "挖二锚点坑的头脚侧壁未封严，拒绝下挖")
                return declined("unsafe_neighbor")

    anchors: list[tuple[int, int] | None] = []
    for adx, adz in _CARDINAL_DIRS:
        acell = (fx + adx, fy, fz + adz)
        if soil_fallback and _known_box_solid(snap.get(acell)):
            if None not in anchors:
                anchors.insert(0, None)
            continue
        if is_protected_cell(acell) or _in_spawn_column(acell, spawn):
            continue
        # 该锚点下方就是上面已核验的整块侧壁。
        if is_clear_space(snap.get(acell)) and not _is_hazard_above(snap.get((fx + adx, fy + 1, fz + adz))):
            anchors.append((adx, adz))
    if not anchors:
        return declined("no_anchor")

    for anchor in anchors:
        # 优先选择与锚点不同的方向作为天亮出坑阶梯。
        ordered_exits = [d for d in _CARDINAL_DIRS if d != anchor]
        if anchor is not None:
            ordered_exits.append(anchor)
        for edx, edz in ordered_exits:
            exit_y = _stair_exit_y(snap, fx, fy, fz, edx, edz, depth=2, has_pick=has_pick, cooling=cooling)
            if exit_y is None:
                continue
            return {
                "mode": "dig2_anchor_fill1",
                "dig_cells": (d1, d2),
                "anchor_cell": (fx + anchor[0], fy, fz + anchor[1]) if anchor is not None else None,
                "cap_cell": cap,
                "stand_y": fy - 2,
                "exit_dir": (edx, edz),
                "exit_y": exit_y,
            }
    declined("no_exit")
    return declined("reach", "stair")


def _known_box_solid(blk: Any) -> bool:
    name = _block_name(blk)
    solid = (name in _BOX_FULL_BLOCKS or name.endswith("_planks")) and _is_solid_stable(blk)
    if solid and name in ("mud", "muddy_mangrove_roots"):
        card_hit("C-686", "泥巴或含泥红树根通过围壁、锚面或承重验证")
    return solid


def _bury_full(blk) -> bool:
    name = _block_name(blk)
    if name in ("grass_block", "dirt"):
        return not _is_waterlogged(blk)
    if name == "snow_block":
        # C-1554: a full snow block is a solid full block; C-959's blanket veto cost a shelter.
        card_hit("C-1554", "雪块按实心方块放行封口与承重（原 C-959 保守拒绝）")
    return name not in _SHORT_SOFT_FLOORS and _known_box_solid(blk)


def _bury_bearing(snap, cell) -> bool:
    """C-1554: a gravity block counts as bearing while a solid block covers the cell above."""
    if _bury_full(snap.get(cell)):
        return True
    if _block_name(snap.get(cell)) in _GRAVITY_BLOCKS and not _is_waterlogged(snap.get(cell)):
        above = (cell[0], cell[1] + 1, cell[2])
        if _bury_full(snap.get(above)):
            card_hit("C-1554", "沙/沙砾上方有实心块，按速埋承重放行")
            return True
    return False


def _bury_cuttable(snap, cell, cuts) -> bool:
    """C-1554: a dry gravity block may be dug when nothing above it can fall on the bot."""
    blk = snap.get(cell)
    name = _block_name(blk)
    above = (cell[0], cell[1] + 1, cell[2])
    if above not in cuts and _is_hazard_above(snap.get(above)):
        return False
    if name in _SOFT_DIG_BLOCKS:
        return _bury_full(blk) and _can_dig_cell(blk, has_pick=False)[0]
    if (name in _BURY_LOOSE_SOIL and not _is_waterlogged(blk)
            and blk.get("diggable") is not False):
        card_hit("C-1554", "速埋要挖的沙/沙砾上方无塌落源，按可挖放行")
        return True
    return False


def _bury_drop(name: str) -> str | None:
    if name.endswith(("_log", "_wood", "_stem", "_hyphae")):
        return name if _bury_full({"name": name}) else None
    if name.endswith("_planks") or (name in _GUARANTEED_CAP_DROPS and name in _SOFT_DIG_BLOCKS):
        item = _CAP_DROP_ALIASES.get(name, name)
        if _bury_full({"name": item}):
            return item
    return None


def _bury_stock(state: "State") -> dict[str, int]:
    stock = {name: count for name in _inventory_cap_names(state)
             if (count := state.count(name)) > 0 and _bury_full({"name": name})}
    # C-1554: a carried log is a usable solid seal, tried only after every preferred cap.
    for name in _LOG_CAP_BLOCKS:
        if (count := state.count(name)) > 0 and name not in stock:
            stock[name] = count
    return stock


def _bury_credit(stock, blk):
    if item := _bury_drop(_block_name(blk)):
        stock[item] = stock.get(item, 0) + 1


def _bury_materials(stock, *, anchor_stock=None, installed_anchor=None, exit_height=2):
    """Return a removable cap and an anchor, keeping enough blocks for dawn."""
    total = sum(stock.values())
    needs_anchor = anchor_stock is not None
    reclaim = None
    for cap in stock:
        if stock[cap] <= 0 or not (cap in _LOG_CAP_BLOCKS
                                   or _can_dig_cell({"name": cap}, has_pick=False, allow_planks=True)[0]):
            continue
        for anchor in anchor_stock if needs_anchor else (installed_anchor,):
            if needs_anchor and (not anchor_stock[anchor] or stock[anchor] <= int(cap == anchor)):
                continue
            exit_stock = total - 1 - needs_anchor + bool(_bury_drop(cap))
            if exit_stock >= exit_height:
                if cap in _LOG_CAP_BLOCKS:
                    card_hit("C-1554", "无其他封口方块，原木按实心封口放行")
                return cap, anchor
            if exit_stock == exit_height - 1 and anchor and _bury_drop(anchor):
                if cap in _LOG_CAP_BLOCKS:
                    card_hit("C-1554", "无其他封口方块，原木按实心封口放行")
                reclaim = cap, anchor
    return reclaim


def _bury_cells(cap: Cell, *, height=2):
    x, y, z = cap
    return (*((x, y + dy, z) for dy in range(-height - 1, 3)),
            *((x + dx, y + dy, z + dz) for dx, dz in _CARDINAL_DIRS for dy in range(-height, 2)))


def _bury_mouth_dry(snap, cap: Cell) -> bool:
    x, y, z = cap
    return all(
        (name := _block_name(blk := snap.get((x + dx, y + dy, z + dz))))
        and name not in ("powder_snow", "fire", "soul_fire")
        and not _is_hazard_above(blk)
        for dx, dz in _CARDINAL_DIRS for dy in (0, 1)
    )


def _bury_stepouts(ex, cap: Cell, dim: str) -> tuple[Cell, ...]:
    """Dry one-block jumps from the topmost foothold inside the shaft."""
    x, y, z = cap
    targets = tuple((x + dx, y, z + dz) for dx, dz in _CARDINAL_DIRS)
    snap = _terrain(ex.client, ((sx, y + dy, sz) for sx, _, sz in targets for dy in (-1, 0, 1, 2)),
                    dimension=dim, force=True, reason="速埋侧向出坑前核验实底及起跳净空")
    return tuple(
        cell for cell in targets for floor, feet, head in (_landing_cells(cell),)
        if _bury_bearing(snap, floor) and _has_dry_clearance(snap.get(feet), snap.get(head))
        and _block_name(snap.get((cell[0], y + 2, cell[2]))) in AIR
        and not (is_protected_cell(feet) or is_protected_cell(head))
    )


def _bury_exit_hostiles_isolated(ex, state, st, info) -> bool:
    """The seal itself is not cover: assess the mouth after dismantling."""
    nearest = st.get("nearest_hostile")
    if not isinstance(nearest, Mapping) or state.get_recent_hurt(max_age_s=4.0):
        return False
    scope = state.world_scope()
    x, y, z = info["entrance"]
    feet = feet_pos(st)
    mouth = (feet[0], y, feet[2])
    eye = eye_pos({"pos": mouth})
    anchor = info["exit_plan"]["anchor_cell"]
    early = _dawn_undead_window(st)
    rays = []
    matched = False
    try:
        # The 18-block scan covers both the pit and its mouth, two blocks higher.
        rows = ex.client.get_entities(radius=_DAWN_UNDEAD_TRACK_DIST, types=["hostile"])
        mobs = rows.get("entities")
        if rows.get("ready") is False or not isinstance(mobs, list) or len(mobs) >= 40:
            return False
        for mob in mobs:
            if not isinstance(mob, Mapping) or not (name := bare(mob.get("name"))):
                return False
            mx, my, mz = target = point3(mob.get("pos"))
            matched |= _same_hostile(nearest, mob)
            if min(math.dist(feet, target), math.dist(mouth, target)) >= _DAWN_SAFE_HOSTILE_DIST:
                if not (early and name in _DAWN_UNDEAD):
                    continue
            if y - my < WORKSITE_HOSTILE_Y_GAP or name in _RELOG_THROUGH_COVER_MOBS:
                return False
            for offset in (0.5, 1.5):
                rays.append(tuple(c for c in voxel_line_cells(eye, (mx, my + offset, mz))[1:-1]
                                  if c[::2] != (x, z) and c != anchor))
        if not matched:
            return False
        cover = _terrain(ex.client, chain.from_iterable(rays), dimension=scope[0], force=True,
                         reason="复核速埋出口拆顶后的近敌遮挡")
    except (ApiError, Replan):
        return False
    latest = state.snapshot()
    current = latest.get("nearest_hostile")
    return (
        all(any(_known_box_solid(cover.get(c)) for c in ray) for ray in rays)
        and state.world_scope() == scope and latest.get("pos") == st.get("pos")
        and latest.get("ready") and latest.get("alive")
        and (not current or (isinstance(current, Mapping) and _same_hostile(nearest, current)))
        and not state.get_recent_hurt(max_age_s=4.0)
    )


def _bury_walls(cap: Cell, height: int = 2):
    x, y, z = cap
    return ((x + dx, y - d, z + dz) for d in range(1, height + 1) for dx, dz in _CARDINAL_DIRS)


def _bury_shell(snap, cap: Cell, depth: int, *, height=2) -> bool:
    x, y, z = cap
    cuts = tuple((x, y - d, z) for d in range(1, height + 1))
    for d in range(1, height + 1):
        cell = x, y - d, z
        blk = snap.get(cell)
        name = _block_name(blk)
        if d <= depth:
            if name not in AIR or is_protected_cell(cell):
                return False
        elif not _bury_cuttable(snap, cell, cuts) or is_protected_cell(cell):
            return False
    return (
        _bury_bearing(snap, (x, y - height - 1, z)) and _bury_mouth_dry(snap, cap)
        and all(_bury_bearing(snap, cell) for cell in _bury_walls(cap, height))
        and all(_block_name(snap.get((x, y + dy, z))) in AIR for dy in (0, 1, 2))
    )


def _plan_emergency_barehand_bury(snap, fx: int, fy: int, fz: int, *, stock=None):
    """Prove a closed two-deep shaft and vertical exit, without surveying stairs."""
    cap = (fx, fy, fz)
    if is_protected_cell(cap) or not _bury_shell(snap, cap, 0):
        return None
    mouths = tuple((fx + dx, fy, fz + dz) for dx, dz in _CARDINAL_DIRS)
    support = next((cell for cell in mouths if _bury_full(snap.get(cell))), None)
    anchor = None
    if support is None:
        # _bury_shell proved the full block directly below each possible anchor.
        anchor = next((cell for cell in mouths
                       if _block_name(snap.get(cell)) in AIR and not is_protected_cell(cell)), None)
        if anchor is None:
            return None
        support = anchor
    d1, d2 = (fx, fy - 1, fz), (fx, fy - 2, fz)
    first = {name: count for name, count in (stock or {}).items() if count > 0 and _bury_full({"name": name})}
    _bury_credit(first, snap[d1])
    projected = first.copy()
    _bury_credit(projected, snap[d2])
    if _bury_materials(projected, anchor_stock=first if anchor else None) is None:
        return None
    return {"mode": BURY_MODE, "dig_cells": (d1, d2), "support": support, "anchor_cell": anchor}


def _plan_bury_repair(snap, cap: Cell, stock):
    """Budget the complete repair and dawn exit before committing any blocks."""
    if not stock:
        return None
    patched = snap.copy()
    remaining = stock.copy()
    # Use hard blocks for permanent walls first; leave a hand-removable cap.
    items = sorted(stock, key=lambda name: name in _LOG_CAP_BLOCKS
                   or _can_dig_cell({"name": name}, has_pick=False, allow_planks=True)[0])
    repair = []
    for cell in _bury_walls(cap):
        if _bury_bearing(patched, cell):
            continue
        if not _box_replaceable(snap.get(cell)) or is_protected_cell(cell):
            return None
        item = next((name for name in items if remaining[name] > 0), None)
        if item is None:
            return None
        remaining[item] -= 1
        patched[cell] = {"name": item}
        repair.append((cell, item))
    # Close lower gaps first, before the upper wall can occlude the target.
    repair.sort(key=lambda row: row[0][1])
    if _plan_emergency_barehand_bury(patched, *cap, stock=remaining) is not None:
        return repair or None

    # Ordinary anchor installation handles open mouths after the first cut.
    # If ground cover prevents that plan, try a permanent attachment before digging.
    x, y, z = cap
    mouths = tuple((x + dx, y, z + dz) for dx, dz in _CARDINAL_DIRS)
    if not any(_bury_full(snap.get(cell)) for cell in mouths) and _bury_mouth_dry(snap, cap):
        cell = next((c for c in mouths if _box_replaceable(snap.get(c)) and not is_protected_cell(c)), None)
        if cell is not None:
            for item in items:
                if not remaining[item]:
                    continue
                remaining[item] -= 1
                patched[cell] = {"name": item}
                if _plan_emergency_barehand_bury(patched, *cap, stock=remaining) is not None:
                    return [*repair, (cell, item)]
                remaining[item] += 1
    return None


def _box_solid(blk: Any) -> bool:
    """Check wall or roof closure, without asserting the material of a masked cell."""
    return (isinstance(blk, Mapping) and blk.get("name") == "occluded") or _known_box_solid(blk)


def _box_replaceable(blk: Any) -> bool:
    return (is_clear_space(blk) or _block_name(blk) == "grass") and not _is_waterlogged(blk)


def _box_wall_matches(placed: str, observed: str) -> bool:
    # Grass can spread to exposed dirt or die under a cover while the bot waits.
    # Preserve ownership only for that in-place change, not other dirt-dropping blocks.
    return placed == observed or (placed in ("dirt", "grass_block") and observed in ("dirt", "grass_block"))


def _box_neighbors(cell):
    x, y, z = cell
    return ((x + dx, y + dy, z + dz) for dx, dy, dz in _BOX_FACES)


def _box_shell(base):
    x, y, z = base
    return ((x, y + 2, z), *((x + dx, y + dy, z + dz) for dx, dz in _CARDINAL_DIRS for dy in (0, 1)))


def _box_probe_cells(base, *, shore=False):
    x, y, z = base
    targets = (*_box_shell(base), *((x + dx, y + 2, z + dz) for dx, dz in _CARDINAL_DIRS))
    cells = {(x, y + dy, z) for dy in range(-1, 4)}
    cells.update(c for target in targets for c in (target, *_box_neighbors(target)))
    cells.update((x + dx, y - 2, z + dz) for dx, dz in _CARDINAL_DIRS)
    if shore:
        for dx, dz in ((0, 0), *_CARDINAL_DIRS):
            cells.update((x + dx, y - d, z + dz) for d in range(2, _SAND_SUPPORT_DEPTH + 3))
    return sorted(cells)


def _box_exits(snap, base, removable, *, allow_ice=False):
    x, y, z = base
    roof = (x, y + 2, z)
    # 下坡时身体先水平跨出盒；上坡时先给盒内跳跃净空。
    for rise in (0, -1, 1):
        ice_routes = []
        for dx, dz in _CARDINAL_DIRS:
            sx, sz = x + dx, z + dz
            floor = (sx, y + rise - 1, sz)
            above = snap.get((sx, y + max(2, rise + 2), sz))
            if (not _surface_footing(snap, floor, allow_ice=allow_ice)
                    or not _block_name(above) or _is_hazard_above(above)):
                continue
            path = [(sx, y + dy, sz) for dy in range(1 + max(0, rise), min(0, rise) - 1, -1)]
            if rise > 0:
                above_roof = snap.get((x, y + 3, z))
                if not _block_name(above_roof) or _is_hazard_above(above_roof):
                    continue
                path.insert(0, roof)
            if all(c in removable or _box_replaceable(snap.get(c)) for c in path):
                route = (sx, y + rise, sz), tuple(c for c in path if c in removable)
                if allow_ice and _dry_box_ice(snap.get(floor)):
                    ice_routes.append(route)
                else:
                    yield route
        yield from ice_routes


def _plan_surface_box(snap, base, materials, reusable, *, reject=None):
    def declined(why):
        if reject is not None:
            reject("box", why)

    x, y, z = base
    roof, *walls = _box_shell(base)
    base_floor = (x, y - 1, z)
    ice_box = _dry_box_ice(snap.get(base_floor))
    if not _surface_footing(snap, base_floor, allow_ice=ice_box):
        return declined("unsafe_neighbor")
    if not all(_box_replaceable(snap.get((x, y + dy, z))) for dy in (0, 1)):
        return declined("headroom")
    solid = {cell for cell, block in snap.items() if _known_box_solid(block)}
    # These footings can anchor a wall from below, but are never part of the shell.
    for dx, dz in _CARDINAL_DIRS:
        floor = (x + dx, y - 1, z + dz)
        block = snap.get(floor)
        if ((ice_box and _dry_box_ice(block))
                or (_block_name(block) in _SAND_TYPES and _surface_footing(snap, floor))):
            solid.add(floor)
    pending = [cell for cell in (roof, *walls) if cell not in solid]
    if len(pending) > materials:
        return declined("no_cap_block")
    if any(is_protected_cell(cell) for cell in pending):
        return declined("protected")
    if any(not _box_replaceable(snap.get(cell)) for cell in pending):
        return declined("unsafe_neighbor")
    exits = tuple(_box_exits(snap, base, set(pending), allow_ice=ice_box))
    if not exits:
        return declined("reach")

    def supported_order(cells, supports):
        ordered = []
        while cells:
            if (cell := next((c for c in cells if any(n in supports for n in _box_neighbors(c))), None)) is None:
                return None
            ordered.append(cell)
            cells = [c for c in cells if c != cell]
            supports = supports | {cell}
        return ordered

    order = supported_order(pending, solid)
    if order is not None:
        return {"mode": "surface_box", "stand_y": y, "cap_cell": roof, "order": order, "exit": exits[0][0]}
    if roof in pending and materials > len(pending):
        for dx, dz in _CARDINAL_DIRS:
            support = (x + dx, y + 2, z + dz)
            if _box_replaceable(snap.get(support)) and not is_protected_cell(support):
                order = supported_order([roof, support, *(c for c in pending if c != roof)], solid)
                supported_exits = tuple(_box_exits(
                    {**snap, support: {"name": "cobblestone"}}, base, set(pending), allow_ice=ice_box,
                ))
                if order is not None and supported_exits:
                    return {"mode": "surface_box", "stand_y": y, "cap_cell": roof, "order": order,
                            "exit": supported_exits[0][0]}
    # 开阔平地的屋顶需要面邻接支撑。只有九块时，从同高出口借一块可徒手回收的临时支柱。
    prop = (x, y + 1, z)
    if roof in pending and reusable and not is_protected_cell(prop):
        for exit_cell, _ in exits:
            if exit_cell[1] != y:
                continue
            stages = [()]
            for dx, dz in _CARDINAL_DIRS:
                if (x + dx, z + dz) == exit_cell[::2]:
                    continue
                lo, hi = (x + dx, y, z + dz), (x + dx, y + 1, z + dz)
                if hi in pending:
                    stages.append((hi,))
                    if lo in pending:
                        stages.append((lo, hi))
            for stage in stages:
                supports = solid | set(stage)
                if not any(cell in supports for cell in _box_neighbors(prop)):
                    continue
                if (before_prop := supported_order(stage, solid)) is None:
                    continue
                order = supported_order([c for c in pending if c != roof and c not in stage], supports | {roof})
                if order is not None:
                    return {"mode": "surface_box", "stand_y": y, "cap_cell": roof, "order": order,
                            "exit": exit_cell, "prop": reusable, "before_prop": before_prop}
    return declined("no_anchor")


def _plan_box_stations(snap, base, plan, state):
    """Reserve only supported non-exit wall cells already in the construction order."""
    exit_column = plan["exit"][::2]
    walls = tuple(cell for cell in _box_shell(base)[1:] if cell[::2] != exit_column)
    stations = {kind: cell for cell in walls if (kind := _block_name(snap.get(cell))) in _BOX_STATIONS}
    slots = iter(cell for cell in plan["order"] if cell in walls and cell[1] == base[1]
                 and _block_name(snap.get(cell)) in AIR
                 and _known_box_solid(snap.get((cell[0], cell[1] - 1, cell[2]))))
    for kind in _BOX_STATIONS:
        if kind not in stations and state.count(kind):
            if (cell := next(slots, None)) is None:
                break
            stations[kind] = cell
    return stations

def _pickless_box_stock(state, *, allow_rock=False):
    items = tuple(item for item in _inventory_cap_names(state) if state.count(item)
                  and _is_usable_cap(item, has_pick=allow_rock) and _known_box_solid({"name": item}))
    return items, sum(state.count(item) for item in items)


def _plan_pickless_box(snap, base, state, items, count, *, spawn, reject=None):
    reusable = next((i for i in items if i in ("dirt", "coarse_dirt") or i.endswith("_planks")), None)
    plan = _plan_surface_box(snap, base, count, reusable, reject=reject)
    if plan is not None:
        if any(_in_spawn_column(cell, spawn) for cell in (*plan["order"], *plan.get("before_prop", ()))):
            if reject is not None:
                reject("box", "protected")
            return None
        plan["items"] = items
        plan["wall_stations"] = _plan_box_stations(snap, base, plan, state)
        if _dry_box_ice(snap.get((base[0], base[1] - 1, base[2]))):
            plan["ice_box"] = True
            card_hit("C-1158", "原地围盒以干燥冰面承重，墙顶和出口通过预检")
    return plan


def _plan_water_platform_box(snap, base: Cell, items, count, *, spawn):
    """Extend solid supports without cutting the platform or stepping into water."""
    x, y, z = base
    floor_block = snap.get((x, y - 1, z))
    ice_box = _dry_box_ice(floor_block)
    if (count < _WATER_BOX_MIN_STOCK or not _water_under_platform(snap, base)
            or not (ice_box or _known_box_solid(floor_block))
            or not all(_block_name(snap.get((x, y + dy, z))) in AIR for dy in range(4))):
        return None

    def writable(cell):
        return not (is_protected_cell(cell) or _in_spawn_column(cell, spawn))

    roof, *walls = _box_shell(base)
    pending = {cell for cell in (roof, *walls) if not _known_box_solid(snap.get(cell))}
    if any(not writable(cell) or _block_name(snap.get(cell)) not in AIR for cell in pending):
        return None

    floors = {lower: (lower[0], y - 1, lower[2]) for lower in walls[::2]}
    fillable = {floor for floor in floors.values() if writable(floor)
                and _block_name(snap.get(floor)) in _WATER_BOX_FOOTING_TARGETS}
    support = {"name": items[0]}
    exits = tuple(
        cell for cell, _ in _box_exits(
            {**snap, **dict.fromkeys(fillable, support)}, base, pending, allow_ice=ice_box,
        )
        if cell[1] == y and (
            floors[cell] in fillable or _known_box_solid(snap.get(floors[cell]))
            or (ice_box and _dry_box_ice(snap.get(floors[cell])))
        )
    )
    if not exits:
        return None
    exit_cell = min(exits, key=lambda cell: floors[cell] in fillable)
    exit_floor = floors[exit_cell]
    exit_pad = (exit_floor,) if exit_floor in fillable else ()
    unbraced = tuple(lower for lower, floor in floors.items()
                     if lower in pending and (lower[0], y + 1, lower[2]) in pending
                     and not (_surface_footing(snap, floor, allow_ice=ice_box) or floor == exit_floor))

    def plan_with(pads, raised):
        projected = {**snap, **dict.fromkeys((*pads, *raised), support)}
        plan = _plan_surface_box(projected, base, count - len(pads) - len(raised) - bool(raised), None)
        if plan is None or any(not writable(cell) for cell in plan["order"]):
            return None
        if ice_box:
            plan["ice_box"] = True
            card_hit("C-1158", "孤立冰面围盒通过预检，借助非冰垫块保留承重和出口")
        return {**plan, "exit": exit_cell, "items": items, "wall_stations": {},
                "water_box_footings": pads, "water_box_raised": raised}

    if all(floors[lower] in fillable for lower in unbraced):
        if (plan := plan_with((*exit_pad, *(floors[lower] for lower in unbraced)), ())) is not None:
            return plan
    # With only twelve blocks on an isolated platform, one temporary center
    # block can anchor three lower walls instead of extending all four sides.
    # Ice is verified for stationary loads here, not for the generic jump-and-place primitive.
    if unbraced and not ice_box and writable(base):
        return plan_with(exit_pad, unbraced)
    return None


def _protect_spawn_column(snap: dict[Cell, dict], spawn: Sequence[int] | None) -> None:
    if spawn is not None:
        for cell, blk in snap.items():
            if _in_spawn_column(cell, spawn) and not is_clear_space(blk):
                snap[cell] = {**blk, "diggable": False}


def _probe_shelter(
    ex: "Executor", state: "State", origin: tuple[int, int, int], *,
    dim: str, has_pick: bool, inv_caps: int, allow_vertical: bool, spawn: Optional[Sequence[int]],
    failed_entries: Sequence[Cell], fresh_landing: bool = False,
    landing_snapshot: Mapping[Cell, dict] | None = None, deadline: float | None = None,
    soft_landing: bool = False, prefer_pit: bool = False, bed_status: Mapping[str, Any] | None = None,
    reject: Callable[[str, str], None] | None = None, prefer_soil: bool = False,
) -> tuple[Optional[dict[str, Any]], dict[Cell, dict], bool]:
    """Return the plan, its observations, and whether a failed plan needs coastal relocation."""
    fx, fy, fz = origin

    def declined(mode, why):
        if reject is not None:
            reject(mode, why)

    def decline_all(why):
        for mode in ("pit", "alcove", "stair", "box"):
            declined(mode, why)

    landing = _landing_cells(origin)
    snap = {} if landing_snapshot is None else {c: landing_snapshot[c] for c in landing}
    apron = camp_refuge_apron_footings(state, dimension=dim)

    def keep_apron(observed):
        for cell in apron:
            if (block := observed.get(cell)) and not is_clear_space(block) and block.get("diggable") is not False:
                card_hit("C-1257", "避难所选址保留既有营地门外踏格承重")
                observed[cell] = {**block, "diggable": False}

    keep_apron(snap)
    force = fresh_landing or landing_snapshot is not None
    if deadline is not None and time.monotonic() >= deadline:
        decline_all("budget")
        return None, snap, False
    soil_stock = _soil_pit_stock(state, has_pick, inv_caps)
    core = _collect_core_probe_cells(fx, fy, fz, allow_vertical=allow_vertical)
    pit_core = _collect_core_probe_cells(fx, fy, fz, allow_vertical=True) if soil_stock and not allow_vertical else ()
    alcoves = {}
    if not soft_landing and len(failed_entries) < _ENTRY_MOVE_FAILURE_LIMIT:
        alcoves = {(dx, dz): _collect_alcove_cells_for_dir(fx, fy, fz, dx, dz) for dx, dz in _CARDINAL_DIRS}
    exits = {}
    if allow_vertical or soil_stock:
        exits = {(dx, dz): _collect_exit_cells_for_dir(fx, fy, fz, dx, dz) for dx, dz in _CARDINAL_DIRS}
    box_cells = _box_probe_cells(origin) if not soft_landing or (allow_vertical and has_pick) else ()
    groups = (landing if fresh_landing or soft_landing else (), core, pit_core,
              *alcoves.values(), *exits.values(), box_cells)
    read = _terrain_reader(
        ex.client, (c for group in groups for c in group if c not in snap),
        dimension=dim, force=force, reason="避难洞口预取四向壁龛、阶梯与承重",
    )

    def _fetch_missing(cells: Sequence[Cell]) -> bool:
        if deadline is not None and time.monotonic() >= deadline:
            return False
        missing = [c for c in cells if c not in snap]
        if missing:
            fetched = read(missing)
            _protect_spawn_column(fetched, spawn)
            keep_apron(fetched)
            snap.update(fetched)
        return deadline is None or time.monotonic() < deadline

    if fresh_landing or soft_landing:
        if not _fetch_missing(landing):
            decline_all("budget")
            return None, snap, False
        if not _is_dry_landing(snap, origin, soft=soft_landing):
            decline_all("protected" if is_protected_cell(origin) else "unsafe_neighbor")
            return None, snap, False
    if not _fetch_missing(core):
        decline_all("budget")
        return None, snap, False
    if is_protected_cell(origin):
        decline_all("protected")
        return None, snap, False
    # The ordinary planner avoids the memoized spawn ring. This does not
    # establish server protection for every cell in the ring.
    coastal_blocked = not allow_vertical and _low_coastal_site(snap, origin)
    cooling = _active_dig_misses(state, _entry_scope(state, state.st), time.monotonic()) or ()
    soil_column = soil_stock and not _in_spawn_column(origin, spawn) and _soil_pit_column(snap, origin)
    below_soil = snap.get((fx, fy - 4, fz))
    soil = soil_column and _is_solid_stable(below_soil)

    def _probe_alcove(*, has_pick: bool):
        for (dx, dz), cells in alcoves.items():
            adj0 = snap.get((fx + dx, fy, fz + dz))
            if adj0 and not is_clear_space(adj0) and not _is_hazard_above(adj0):
                if not _fetch_missing(cells):
                    declined("alcove", "budget")
                    return None
                if (plan := _plan_alcove(
                    snap, fx, fy, fz, has_pick=has_pick, inv_caps=inv_caps,
                    failed_entries=failed_entries, spawn=spawn, cooling=cooling,
                    reject=reject,
                )) is not None:
                    return plan
        return declined("alcove", "headroom" if alcoves else "budget")

    def _probe_pit(*, has_pick: bool):
        nonlocal coastal_blocked
        if _bury_failed_site(state, origin)[1] >= 2:
            declined("stair", "bury_site_exhausted")
            return declined("pit", "bury_site_exhausted")
        if soil_column and (_block_name(below_soil) in AIR or _is_hazard_above(below_soil)):
            declined("stair", "unsafe_neighbor")
            return declined("pit", "unsafe_neighbor")

        if not allow_vertical and not soil:
            declined("stair", "near_spawn")
            return declined("pit", "near_spawn")
        if soil and not _fetch_missing(pit_core):
            declined("stair", "budget")
            return declined("pit", "budget")
        prefer_shallow = soil and (prefer_soil or not allow_vertical)

        def shallow():
            for cells in exits.values():
                if not _fetch_missing(cells):
                    declined("stair", "budget")
                    return declined("pit", "budget")
                if (plan := _plan_dig2_anchor_fill1(
                    snap, fx, fy, fz, has_pick=has_pick, inv_caps=inv_caps, cooling=cooling,
                    soil_fallback=soil, spawn=spawn, reject=reject,
                )) is not None:
                    if soil and (prefer_shallow or plan["anchor_cell"] is None):
                        plan["soil_fallback"] = True
                    return plan
            return None

        # Both plans still require a verified shell and dry underfoot.
        if all(
            not is_clear_space(blk := snap.get((fx, fy - d, fz))) and _can_dig_cell(blk, has_pick=has_pick)[0]
            for d in (1, 2)
        ):
            if fy <= 63:
                for dx, dz in _CARDINAL_DIRS:
                    for dy in (0, -1):
                        blk = snap.get((fx + dx, fy + dy, fz + dz))
                        name = _block_name(blk)
                        if name in ("water", "flowing_water", "bubble_column") or _is_waterlogged(blk):
                            card_hit("C-379", "低位站点侧邻有水，禁用竖挖避难方案")
                            coastal_blocked = True
                            declined("pit", "unsafe_neighbor")
                            declined("stair", "unsafe_neighbor")
                            return None
                        if not name or name == "void_air" or name in _FLUIDS:
                            card_hit("C-367", "低处四邻未核验或有流体，禁用竖挖避难")
                            coastal_blocked = _low_coastal_site(snap, origin)
                            declined("pit", "unsafe_neighbor")
                            declined("stair", "unsafe_neighbor")
                            return None
            if prefer_shallow and (plan := shallow()) is not None:
                return plan
            # 区块段已预取，只补读当前方向缺失的证据。
            for (dx, dz), cells in exits.items():
                if not _is_solid_non_fluid(snap.get((fx + dx, fy - 3, fz + dz))):
                    continue
                if not _fetch_missing(cells):
                    declined("pit", "budget")
                    declined("stair", "budget")
                    return None
                if (plan := _plan_dig3_fill1(
                    snap, fx, fy, fz, has_pick=has_pick, inv_caps=inv_caps, cooling=cooling,
                    reject=reject,
                )) is not None:
                    return plan
            if not prefer_shallow:
                return shallow()
            return None
        declined("stair", "unsafe_neighbor")
        return declined("pit", "unsafe_neighbor")

    def _probe_excavation(*, has_pick: bool):
        nonlocal snap
        if not (prefer_soil or prefer_pit and allow_vertical):
            return _probe_alcove(has_pick=has_pick) or _probe_pit(has_pick=has_pick)

        # Missing pit-only exit observations must not invalidate a safe alcove.
        base_snap, snap = snap, snap.copy()
        if (pit := _probe_pit(has_pick=has_pick)) is not None:
            return pit
        pit_snap, snap = snap, base_snap
        if (alcove := _probe_alcove(has_pick=has_pick)) is not None:
            return alcove
        snap.update(pit_snap)
        return None

    excavation = _probe_excavation(has_pick=has_pick)
    conserve_pick = has_pick and iron_pick_status(state) != "ok"
    if bed_status is not None:
        from .night_bed_box import bed_shelter_start_safe, plan_bed_shelter

        pit = excavation if (excavation and excavation["mode"] == "dig3_fill1" and not (
            conserve_pick and any(_can_dig_cell(snap[cell], has_pick=True)[1] for cell in excavation["dig_cells"])
        )) else None
        if (room := plan_bed_shelter(ex, state, bed_status, origin, pit, dim=dim,
                                     spawn=spawn, allow_vertical=allow_vertical)) is not None:
            plan, room_snapshot = room
            fresh = state.refresh_status(ex.client, max_age_s=0)
            if (fresh.get("on_ground") is not True or state_dim(state) != dim
                    or block_cell(fresh["pos"]) != origin or _shelter_precondition_reason(state)
                    or not is_night_shelter_window(fresh)):
                raise Replan("睡床围盒预检期间落脚或避难窗口已变化")
            if bed_shelter_start_safe(state, fresh, plan["mode"]) and not _dawn_reached(fresh):
                _protect_spawn_column(room_snapshot, spawn)
                card_hit("C-681", f"{plan['mode']} 通过睡床围盒预检，改用三列方案")
                return plan, {**snap, **room_snapshot}, False
    excavation_snap = snap
    if excavation is not None:
        if not conserve_pick:
            return excavation, snap, False
        # Keep the already-verified fallback independent of incomplete optional probes.
        snap = snap.copy()
        if (soft_plan := _probe_excavation(has_pick=False)) is not None:
            if soft_plan == excavation:
                return excavation, excavation_snap, False
            soft_plan["pick_budget_saved"] = True
            return soft_plan, snap, False

    pickless_rock = not has_pick and _block_name(snap.get((fx, fy - 1, fz))) in _HARD_DIG_BLOCKS
    if allow_vertical and (pickless_rock or (conserve_pick and excavation is not None)):
        box_items, count = _pickless_box_stock(state)
        # C-286 保留原无镐起建门槛；已有镐时，借用天然墙顶可以只补少量开口。
        if count >= (4 if pickless_rock else 1) and _fetch_missing(box_cells):
            if (plan := _plan_pickless_box(snap, origin, state, box_items, count, spawn=spawn, reject=reject)) is not None:
                if conserve_pick:
                    plan["pick_budget_saved"] = True
                elif count < 9 or sum(state.count(i) for i in box_items if i in PLACEABLE_BLOCKS) < 9:
                    card_hit("C-286", "可徒手拆离的四块起建材通过原地围盒预检")
                return plan, snap, False
    # Apply the expanded box plan to the current grounded stance, not as a
    # reason to jump down onto a canopy relocation candidate.
    if (excavation is None and box_cells and landing_snapshot is None and (prefer_soil or not fresh_landing)
            and (allow_vertical or _water_under_platform(snap, origin))):
        # A hard block needs a pick to harvest, not to break at dawn (collect=False).
        items, count = _pickless_box_stock(state, allow_rock=True)
        if count >= _BOX_FALLBACK_MIN_STOCK:
            # A sand shore can be several blocks thick; confirm a stable anchor below it.
            shore = any(_block_name(snap.get((fx + dx, fy - 1, fz + dz))) in _SAND_TYPES
                        for dx, dz in ((0, 0), *_CARDINAL_DIRS))
            if shore:
                box_cells = _box_probe_cells(origin, shore=True)
            if _fetch_missing(box_cells):
                if allow_vertical and (plan := _plan_pickless_box(
                    snap, origin, state, items, count, spawn=spawn, reject=reject,
                )) is not None:
                    plan["expanded_surface_box"] = True
                    plan["shore_box"] = shore
                    return plan, snap, False
                if (plan := _plan_water_platform_box(snap, origin, items, count, spawn=spawn)) is not None:
                    if not allow_vertical:
                        card_hit("C-1151", "出生圈禁止竖挖，水上实底仍通过就地围盒预检")
                    return plan, snap, False
            else:
                declined("box", "budget")
        else:
            declined("box", "no_cap_block")
    elif excavation is None:
        declined("box", "near_spawn" if not allow_vertical else "budget")
    return excavation, excavation_snap, excavation is None and coastal_blocked


def _spawn_xz_dist(x: int, z: int, spawn: Sequence[int]) -> int:
    return max(abs(x - spawn[0]), abs(z - spawn[2]))


def _in_spawn_column(cell: Cell, spawn: Sequence[int] | None) -> bool:
    return spawn is not None and cell[::2] == (spawn[0], spawn[2])


def _dry_box_ice(blk: Any) -> bool:
    return _block_name(blk) in _BOX_ICE_FLOORS and not _is_waterlogged(blk)


def _surface_footing(snap: Mapping[Cell, dict], floor: Cell, *, allow_ice: bool = False) -> bool:
    # Ice is a direct box footing only, not a sand substrate or a diggable floor.
    if allow_ice and _dry_box_ice(snap.get(floor)):
        return True
    x, y, z = floor
    for depth in range(_SAND_SUPPORT_DEPTH + 1):
        blk = snap.get((x, y - depth, z))
        if _known_box_solid(blk):
            return True
        if _block_name(blk) not in _SAND_TYPES or _is_waterlogged(blk):
            return False
    return False


def _surface_cells(cell: Cell) -> tuple[Cell, ...]:
    x, y, z = cell
    return (*_landing_cells(cell), *((x, y - d, z) for d in range(2, _SAND_SUPPORT_DEPTH + 2)))


def _dry_surface(snap: Mapping[Cell, dict], cell: Cell) -> bool:
    floor, feet, head = _landing_cells(cell)
    return (not is_protected_cell(feet) and not is_protected_cell(head) and _surface_footing(snap, floor)
            and _box_replaceable(snap.get(feet)) and _box_replaceable(snap.get(head)))


def _dry_shore_route(ex, state, origin: Cell, target: Cell, dim: str) -> bool:
    """Witness a continuous dry corridor with at most a one-block rise/drop per step."""
    x, y, z = origin
    tx, ty, tz = target
    length = max(abs(tx - x), abs(tz - z))
    columns = [(x, z)]
    for i in range(1, length + 1):
        nx, nz = round(x + (tx - x) * i / length), round(z + (tz - z) * i / length)
        px, pz = columns[-1]
        if nx != px and nz != pz:
            columns.append((nx, pz))
        columns.append((nx, nz))
    low, high = min(y, ty), max(y, ty)
    snap = _terrain(
        ex.client, [(cx, cy, cz) for cx, cz in columns for cy in range(low - _SAND_SUPPORT_DEPTH - 1, high + 3)],
        dimension=dim, force=True, reason="临水撤离整段核验干燥走廊",
    )
    heights = {y} if _dry_surface(snap, origin) else set()
    for (px, pz), (nx, nz) in zip(columns, columns[1:]):
        heights = {
            ny for py in heights for ny in range(max(low, py - 1), min(high, py + 1) + 1)
            if _dry_surface(snap, (nx, ny, nz))
            and (ny == py or _box_replaceable(snap.get(
                (px, ny + 1, pz) if ny > py else (nx, py + 1, nz)
            )))
        }
        if not heights:
            return False
    return ty in heights


def _flat_surface_sites(ex, state, origin: Cell, dim: str, radius: int):
    """Yield landings along four uninterrupted, observed dry arms, nearest first."""
    x, y, z = origin
    headings = _CARDINAL_DIRS
    read = _terrain_reader(
        ex.client, (p for dx, dz in headings for n in range(1, radius + 1)
                    for p in _surface_cells((x + n * dx, y, z + n * dz))),
        dimension=dim, reason="出生圈四向地表整段扫描干地",
    )
    for start, stop in ((1, min(4, radius)), (5, radius)):
        if start > stop or not headings:
            break
        arms = [[(x + n * dx, y, z + n * dz) for n in range(start, stop + 1)] for dx, dz in headings]
        snap = read(p for arm in arms for c in arm for p in _surface_cells(c))
        sites, open_headings = [], []
        for heading, arm in zip(headings, arms):
            for cell in arm:
                if not _dry_surface(snap, cell):
                    break
                sites.append(cell)
            else:
                open_headings.append(heading)
        yield from sorted(sites, key=lambda c: (abs(c[0] - x) + abs(c[2] - z), c))
        headings = open_headings


def _landing_cells(cell: Cell) -> tuple[Cell, Cell, Cell]:
    x, y, z = cell
    return (x, y - 1, z), cell, (x, y + 1, z)


def _has_dry_clearance(feet: Any, head: Any) -> bool:
    return all(is_clear_space(blk) and not _is_coastal_water(blk) for blk in (feet, head))


def _is_dry_landing(snap: Mapping[Cell, dict], cell: Cell, *, soft: bool = False) -> bool:
    below, feet, head = _landing_cells(cell)
    floor = snap.get(below)
    name = _block_name(floor)
    solid = (name in _SOFT_DIG_BLOCKS and _can_dig_cell(floor, has_pick=False)[0]
             if soft else name in _LANDING_FLOORS and _is_solid_stable(floor))
    if not solid or not _has_dry_clearance(snap.get(feet), snap.get(head)):
        return False
    if not soft and name == "mud":
        card_hit("C-686", "干燥泥地与头脚净空通过落点预检")
    return True


def _solid_landing_cells(cell: Cell) -> tuple[Cell, ...]:
    x, y, z = cell
    return (*_landing_cells(cell), *((x, y - d, z) for d in range(2, 5)))


def _is_solid_excavation_site(snap: Mapping[Cell, dict], cell: Cell, *, has_pick: bool) -> bool:
    x, y, z = cell
    floor = snap.get((x, y - 1, z))
    return (_is_dry_landing(snap, cell)
            and _block_name(floor) in _SOLID_LANDING_DIG_BLOCKS and _can_dig_cell(floor, has_pick=has_pick)[0]
            and all(_known_box_solid(snap.get((x, y - d, z))) for d in range(2, 5)))


_EntryScope = tuple[tuple[str, int, int], str | None]
_EntryColumn = tuple[int, int]


def _entry_scope(state: "State", st: Mapping[str, Any]) -> _EntryScope:
    return state.world_scope(), st.get("server")


def _active_dig_misses(state: "State", scope: _EntryScope, now: float) -> dict[_ShelterDigKey, float] | None:
    saved = getattr(state, "_night_shelter_dig_misses", None)
    if saved is None:
        return None
    saved_scope, misses = saved
    if saved_scope != scope:
        state._night_shelter_dig_misses = None
        return None
    for key in [key for key, until in misses.items() if until <= now]:
        del misses[key]
    return misses


def _entry_position(st: Mapping[str, Any]) -> Point3 | None:
    try:
        return feet_pos(st)
    except Replan:
        return None


def _entry_column(pos: Point3) -> _EntryColumn:
    return math.floor(pos[0]), math.floor(pos[2])


def shelter_entry_in_column(x: float, z: float, column: _EntryColumn) -> bool:
    """Ignore Y and a slight overshoot of a block edge, including at negative coordinates."""
    cx, cz = column
    return cx - 0.2 < x < cx + 1.2 and cz - 0.2 < z < cz + 1.2


@dataclass(frozen=True)
class _EntryHold:
    scope: _EntryScope
    columns: tuple[_EntryColumn, ...]
    until: float
    was_grounded: bool = False
    move_spent: bool = False

    def waiting(self, st: Mapping[str, Any]) -> bool:
        return time.monotonic() < self.until and (self.was_grounded or st.get("on_ground") is not True)


def pending_shelter_entry(state: "State", st: Mapping[str, Any]) -> _EntryHold | None:
    hold = getattr(state, "_night_shelter_entry_hold", None)
    if hold is None:
        return None
    pos = _entry_position(st)
    if hold.scope != _entry_scope(state, st) or (
        pos is not None and hold.columns
        and not any(shelter_entry_in_column(pos[0], pos[2], col) for col in hold.columns)
    ):
        state._night_shelter_entry_hold = None
        return None
    return hold


def _entry_unsafe(ex: "Executor", state: "State", st: dict, scope: _EntryScope, hp: Any, epoch: int) -> bool:
    hostile = st.get("nearest_hostile") or {}
    clear = 8.0 if isinstance(hostile, Mapping) and bare(hostile.get("name")) == "creeper" else 6.5
    health = st.get("health")
    intent = state.safety_intent
    return (
        _entry_scope(state, st) != scope or ex._preempt_epoch != epoch
        or st.get("ready") is not True or st.get("alive") is not True
        or bare(st.get("dimension")) != scope[0][0]
        or _entry_position(st) is None or not _is_finite_num(health)
        or not _is_finite_num(hp) or health < hp
        or any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire",
                                   "busy", "held_controls", "jumping"))
        or state.has_contact_fire(st) or state.get_in_wall() is not None or state.get_active_escape()
        or state.get_recent_hurt(max_age_s=3.0) is not None or not hostile_clear(st, clear)
        or (isinstance(intent, Mapping) and intent.get("severity") == "urgent")
    )


def shelter_entry_falling(st: Mapping[str, Any]) -> bool:
    velocity = st.get("velocity")
    return (st.get("on_ground") is False and isinstance(velocity, (tuple, list)) and len(velocity) == 3
            and _is_finite_num(velocity[1]) and velocity[1] <= _ENTRY_FALL_SPEED)


def _entry_descending(samples: Sequence[dict]) -> bool:
    if samples[-1].get("on_ground") is not False:
        return False
    if any(shelter_entry_falling(sample) for sample in samples):
        return True
    ys = [pos[1] for sample in samples if (pos := _entry_position(sample)) is not None]
    return bool(ys) and (
        max(ys) > ys[-1] + _ENTRY_EDGE_Y
        or (len(ys) >= 4 and ys[-4] > ys[-3] > ys[-2] > ys[-1])
    )


def _edge_samples_fit(positions: Sequence[Point3]) -> bool:
    xs, ys, zs = zip(*positions)
    return (math.floor(min(xs)) == math.floor(max(xs)) and math.floor(min(zs)) == math.floor(max(zs))
            and math.hypot(max(xs) - min(xs), max(zs) - min(zs)) <= _ENTRY_EDGE_XZ
            and max(ys) <= min(ys) + _ENTRY_EDGE_Y)


def _entry_sweep(pos: Point3, dest: Point3) -> set[tuple[int, int]]:
    dx, dz, _ = nav_control._unit(pos, dest)
    return nav_control._sweep(pos, dx, dz, 1.0)


def _entry_edge_target(ex: "Executor", state: "State", positions: Sequence[Point3]):
    pos = positions[-1]
    x, _, z = block_cell(pos)
    low = min(at[1] for at in positions)
    high = max(at[1] for at in positions)
    # Confirm a tread at the oscillation's height or up to one block below it.
    bottom, top = max(50, math.ceil(high - 1.0)), math.floor(low + _ENTRY_EDGE_Y)
    if bottom > top:
        return None
    routes = []
    for dx, dz in _CARDINAL_DIRS:
        tx, tz = x + dx, z + dz
        dest = (tx + 0.5, pos[1], tz + 0.5)
        dist = math.hypot(pos[0] - dest[0], pos[2] - dest[2])
        if dist <= 1.0:
            routes.append((dist, tx, tz, set.union(*(_entry_sweep(at, dest) for at in positions))))
    if not routes:
        return None
    cols = set.union(*(swept for _, _, _, swept in routes))
    snap = _terrain(
        ex.client, [(cx, h, cz) for cx, cz in sorted(cols) for h in range(bottom - 2, top + 3)],
        dimension=state_dim(state), force=True, reason="悬边入场按扫掠范围核验短移",
    )

    def safe_column(cx: int, cz: int, y: int) -> bool:
        cell = (cx, y, cz)
        roof = snap.get((cx, y + 2, cz))
        roof_name = _block_name(roof)
        if (any(is_protected_cell((cx, h, cz)) for h in (y, y + 1))
                or roof_name in ("", "void_air") or _is_hazard_above(roof)
                or (high + PLAYER_HEIGHT > y + 2 and not is_clear_space(roof))
                or (roof_name in _FORBIDDEN_DIG_BLOCKS and roof_name != "bedrock")
                or any(_block_name(snap.get((cx, h, cz))) == "void_air" for h in (y, y + 1))):
            return False
        if _is_dry_landing(snap, cell):
            return True
        if (cx, cz) != (x, z):
            return False
        # The return tread may be one block lower, but the crossing must never span
        # a void or liquid. The upper two clear cells also preserve headroom to retreat.
        if _block_name(snap.get((cx, y - 1, cz))) not in ("air", "cave_air"):
            return False
        return (_is_dry_landing(snap, (cx, y - 1, cz))
                and is_clear_space(snap.get((cx, y + 1, cz)))
                and not _is_waterlogged(snap.get((cx, y + 1, cz))))

    for _, tx, tz, swept in sorted(routes):
        for y in range(top, bottom - 1, -1):
            if all(safe_column(cx, cz, y) for cx, cz in swept):
                return (tx + 0.5, float(y), tz + 0.5), swept
    return None


def _landing_distance_sq(cell: Cell, pos: Point3) -> float:
    return (cell[0] + 0.5 - pos[0]) ** 2 + (cell[2] + 0.5 - pos[2]) ** 2


def _safe_direct_drop(hp: float) -> int:
    return 3 if hp <= 4.0 else 4


def _landing_in_range(cell: Cell, here: Cell, pos: Point3, max_descent: int) -> bool:
    x, y, z = cell
    return (
        (x, z) != (here[0], here[2])
        and max(50, here[1] - max_descent) <= y <= here[1]
        and _landing_distance_sq(cell, pos) <= _LANDING_RADIUS ** 2
    )


def _landing_heading(here: Cell, target: Cell) -> tuple[int, int]:
    dx, dz = target[0] - here[0], target[2] - here[2]
    return (1 if dx > 0 else -1, 0) if abs(dx) >= abs(dz) else (0, 1 if dz > 0 else -1)


def _landing_outside_protection(cell: Cell, spawn: Optional[Sequence[int]]) -> bool:
    return not is_protected_cell(cell) and (
        spawn is None or _spawn_xz_dist(cell[0], cell[2], spawn) > _SPAWN_PIT_RADIUS
    )


def _entity_position(row: Any) -> Point3 | None:
    pos = row.get("pos") if isinstance(row, Mapping) else None
    if isinstance(pos, (tuple, list)) and len(pos) == 3 and all(_is_finite_num(v) for v in pos):
        return tuple(pos)
    return None


def _natural_cover(ex, state, cell: Cell, wall: tuple[int, int], dim: str, *, read=None) -> bool:
    cells = _natural_cover_cells(cell, wall)
    snap = (read(cells) if read is not None else _terrain(
        ex.client, cells, dimension=dim, force=True, reason="就位后整段复核天然岩壁遮挡",
    ))
    base, retreat, back, shoulders, roof, wall_top = _natural_cover_parts(cell, wall)
    return (_dry_surface(snap, base) and _dry_surface(snap, retreat)
            and all(_known_box_solid(snap.get(c)) for c in back)
            and (_known_box_solid(snap.get(roof))
                 or all(_known_box_solid(snap.get(c)) for c in (wall_top, *shoulders))))


def _natural_cover_parts(cell: Cell, wall: tuple[int, int]):
    x, y, z = cell
    dx, dz = wall
    retreat = (x - dx, y, z - dz)
    back = [(x + dx, y + dy, z + dz) for dy in (0, 1)]
    shoulders = [(x + dx - offset * dz, y + dy, z + dz + offset * dx)
                 for offset in (-1, 1) for dy in (0, 1)]
    roof, wall_top = (x, y + 2, z), (x + dx, y + 2, z + dz)
    return cell, retreat, back, shoulders, roof, wall_top


def _natural_cover_cells(cell, wall):
    base, retreat, back, shoulders, roof, wall_top = _natural_cover_parts(cell, wall)
    return (*_landing_cells(base), *_landing_cells(retreat), *back, *shoulders, roof, wall_top)


def _cover_anchor_batches(ex, origin: Cell, dim: str, deadline: float):
    ox, oy, oz = origin
    types, limit = tuple(sorted(_HARD_DIG_BLOCKS)), 500
    # §3.3 has no height filter. Narrow the sphere before paying for exact voxel reads.
    for radius in (_ROCK_SOFT_RADIUS, 9):
        if time.monotonic() >= deadline:
            return
        hits = ex.client.find_blocks(types=types, radius=radius, limit=limit).get("blocks") or ()
        if radius == _ROCK_SOFT_RADIUS:
            card_hit("C-416", "天然岩壁广扫使用网关允许的 500 条上限")
        else:
            card_hit("C-416", "天然岩壁广扫被低处方块占满，缩小半径补扫")
        anchors = [cell for hit in hits if (p := _entity_position(hit)) is not None
                   and oy + 1 <= (cell := block_cell(p))[1] <= oy + 5]
        if anchors:
            yield anchors
            return
        if len(hits) < limit:
            return

    # The near scan can also saturate. Read only the upper band, near-first.
    columns = sorted((dx * dx + dz * dz, ox + dx, oz + dz)
                     for dx in range(-6, 7) for dz in range(-6, 7) if dx * dx + dz * dz <= 36)
    if time.monotonic() >= deadline:
        return
    read = _terrain_reader(
        ex.client, ((x, y, z) for _, x, z in columns for y in range(oy + 1, oy + 6)),
        dimension=dim, reason="岩壁搜索饱和后整段读取上方露头",
    )
    for start in range(0, len(columns), 8):
        if time.monotonic() >= deadline:
            return
        card_hit("C-416", "近扫也被低处方块占满，批查水平 6 格内的上方候选")
        snap = read((x, y, z) for _, x, z in columns[start:start + 8] for y in range(oy + 1, oy + 6))
        yield [cell for cell, blk in snap.items() if _block_name(blk) in _HARD_DIG_BLOCKS]


def _find_natural_cover(ex, state, origin, pos, dim, safe, deadline):
    for anchors in _cover_anchor_batches(ex, origin, dim, deadline):
        candidates = set()
        for x, y, z in anchors:
            for dx, dz in _CARDINAL_DIRS:
                for cell in ((x - dx, y - 2, z - dz), (x, y - 2, z)):
                    if _landing_distance_sq(cell, pos) <= _ROCK_SOFT_RADIUS ** 2 and safe(cell, excavation=False):
                        candidates.add((cell, (dx, dz)))
        ranked = sorted(candidates, key=lambda c: (_landing_distance_sq(c[0], pos), abs(c[0][1] - origin[1]), c))
        if time.monotonic() >= deadline:
            return None
        read = _terrain_reader(
            ex.client, (p for cell, wall in ranked[:96] for p in _natural_cover_cells(cell, wall)),
            dimension=dim, reason="合并候选岩壁的落脚与遮挡扫描",
        )
        for start in range(0, min(len(ranked), 96), 16):
            if time.monotonic() >= deadline:
                return None
            batch = ranked[start:start + 16]
            snap = read(p for cell, _ in batch for p in _landing_cells(cell))
            for cell, wall in batch:
                if time.monotonic() >= deadline:
                    return None
                if _dry_surface(snap, cell) and _natural_cover(ex, state, cell, wall, dim, read=read):
                    return cell, {"mode": "natural_cover", "wall": wall}
    return None


def _spawn_surface_plan(ex, state, target, *, dim, spawn, deadline, prefer_pit=False):
    snap = _terrain(ex.client, _surface_cells(target), dimension=dim, force=True, reason="预检出生圈候选站位")
    if not _dry_surface(snap, target):
        return None, snap
    plan, snap, _ = _probe_shelter(
        ex, state, target, dim=dim, has_pick=best_pickaxe(state) is not None,
        inv_caps=_count_cap_blocks(state), allow_vertical=_landing_outside_protection(target, spawn),
        spawn=spawn, failed_entries=(), landing_snapshot=snap, deadline=deadline,
        prefer_pit=prefer_pit,
    )
    if plan is None and time.monotonic() < deadline:
        items, count = _pickless_box_stock(state)
        if count:
            snap = _terrain(
                ex.client, _box_probe_cells(target, shore=True), dimension=dim, force=True,
                reason="预检出生圈围盒及出口",
            )
            if (plan := _plan_pickless_box(snap, target, state, items, count, spawn=spawn)) is not None:
                plan["shore_box"] = True
    return plan, snap


def _pillar_threat_clear(ex, st) -> bool:
    nearest = st.get("nearest_hostile") or {}
    if isinstance(nearest, Mapping) and bare(nearest.get("name")) in _PILLAR_THREATS:
        if not hostile_clear(st, 16.0):
            return False
    mobs = ex.client.get_entities(radius=16, types=_PILLAR_THREATS).get("entities")
    return isinstance(mobs, list) and not mobs


def _sand_source_sides(source: Cell):
    x, y, z = source
    return tuple((x + dx, y, z + dz) for dx, dz in _CARDINAL_DIRS)


def _sand_source_ok(snap, source: Cell, item: str, spawn) -> bool:
    x, y, z = source
    blk = snap.get(source)
    # If collecting walks into this cell, there must be a one-block step back out.
    return (_block_name(blk) == item and not _is_waterlogged(blk) and blk.get("diggable") is not False
            and not _in_spawn_column(source, spawn) and not is_protected_cell(source)
            and _surface_footing(snap, (x, y - 1, z))
            and _box_replaceable(snap.get((x, y + 1, z))) and _box_replaceable(snap.get((x, y + 2, z)))
            and all((name := _block_name(side := snap.get(c))) and name not in _FLUIDS
                    and not _is_waterlogged(side) for c in _sand_source_sides(source)))


def _pillar_exit_cells(exit_cell: Cell):
    x, y, z = exit_cell
    return tuple((x, y + dy, z) for dy in range(2, _SAND_PILLAR_HEIGHT + 2))


def _sand_pillar_plan(ex, state, base: Cell, dim, spawn):
    x, y, z = base
    neighbors = [(x + dx, y, z + dz) for dx, dz in _CARDINAL_DIRS]
    column = [(x, y + dy, z) for dy in range(_SAND_PILLAR_HEIGHT + 3)]
    cells = {p for c in (base, *neighbors) for p in _surface_cells(c)}
    cells.update(column)
    cells.update(p for exit_cell in neighbors for p in _pillar_exit_cells(exit_cell))
    cells.update(p for sx, sy, sz in neighbors for p in _surface_cells((sx, sy - 1, sz)))
    cells.update(p for sx, sy, sz in neighbors for p in _sand_source_sides((sx, sy - 1, sz)))
    snap = _terrain(ex.client, sorted(cells), dimension=dim, force=True, reason="沙柱同时预检支撑、取料与退路")
    item = _block_name(snap.get((x, y - 1, z)))
    if (item not in _SAND_TYPES or not _dry_surface(snap, base) or _in_spawn_column(base, spawn)
            or any(_block_name(snap.get(c)) not in AIR or is_protected_cell(c) for c in column)):
        return None
    for exit_cell in neighbors:
        if not _dry_surface(snap, exit_cell) or not all(
            _box_replaceable(snap.get(c)) for c in _pillar_exit_cells(exit_cell)
        ):
            continue
        sources = [(sx, sy - 1, sz) for sx, sy, sz in neighbors if (sx, sy, sz) != exit_cell
                   and _sand_source_ok(snap, (sx, sy - 1, sz), item, spawn)]
        if len(sources) + state.count(item) >= _SAND_PILLAR_HEIGHT:
            return {"mode": "sand_pillar", "item": item, "sources": sources, "exit": exit_cell}
    return None


def _rock_miss_stock(state: "State", caps: int) -> int:
    box_stock = _pickless_box_stock(state, allow_rock=True)[1]
    return box_stock if box_stock >= _BOX_FALLBACK_MIN_STOCK else caps


def _near_rock_miss(state: "State", cell: Cell, caps: int) -> int:
    miss = getattr(state, "_night_shelter_rock_miss", None)
    if miss is None or best_pickaxe(state) is not None:
        return 0
    scope, origin, old_caps, until, misses = miss
    if (scope == state.world_scope() and time.monotonic() < until and _rock_miss_stock(state, caps) <= old_caps
            and max(abs(cell[0] - origin[0]), abs(cell[2] - origin[2])) <= _ROCK_SITE_RADIUS
            and abs(cell[1] - origin[1]) <= 2):
        return misses
    return 0


def _rock_fallback_site(ex, state, origin, pos, *, dim, spawn, deadline, shore=False, prefer_pit=False):
    """Preflight a neighbor box, soft soil or natural cover before moving."""
    # /status only describes the closest hostile, not necessarily the closest to the destination.
    scan = ex.client.get_entities(radius=_ROCK_SOFT_RADIUS + _ROCK_HOSTILE_CLEARANCE, types=("hostile",))
    hostiles = tuple(_entity_position(mob) for mob in scan.get("entities") or ())

    def safe(cell, *, excavation=True):
        x, y, z = cell
        return (y >= 50 and not is_protected_cell(cell) and not is_protected_cell((x, y + 1, z))
                and (not excavation or _landing_outside_protection(cell, spawn))
                and all(p is not None and math.dist(p, (x + 0.5, y, z + 0.5)) >= _ROCK_HOSTILE_CLEARANCE
                        for p in hostiles))

    box_items, count = _pickless_box_stock(state)
    fx, fy, fz = origin
    if not shore and count >= 4 and time.monotonic() < deadline:
        sites = [cell for dx, dz in _CARDINAL_DIRS if safe(cell := (fx + dx, fy, fz + dz))]
        read = _terrain_reader(ex.client, (p for cell in sites for p in _box_probe_cells(cell)),
                               dimension=dim, reason="合并四向岩面围盒预检")
        for cell in sites:
            if time.monotonic() >= deadline:
                break
            snap = read(_box_probe_cells(cell))
            if (plan := _plan_pickless_box(snap, cell, state, box_items, count, spawn=spawn)) is not None:
                return cell, plan

    hits = ex.client.find_blocks(types=_SOFT_GROUND_TYPES, radius=_ROCK_SOFT_RADIUS, limit=128)
    candidates: set[Cell] = set()
    for hit in hits.get("blocks") or ():
        if (p := _entity_position(hit)) is None:
            continue
        bx, by, bz = block_cell(p)
        cell = (bx, by + 1, bz)
        if ((bx, bz) != (fx, fz) and abs(cell[1] - fy) <= 4
                and _landing_distance_sq(cell, pos) <= _ROCK_SOFT_RADIUS ** 2 and safe(cell)):
            candidates.add(cell)

    nearby = sorted(candidates, key=lambda c: (_landing_distance_sq(c, pos), c))[:24]
    inv_caps = _count_cap_blocks(state)
    incomplete = False
    soft_deadline = deadline if shore else deadline - 2.0
    if nearby:
        cells = (p for c in nearby for p in _landing_cells(c)) if time.monotonic() < soft_deadline else ()
        read = _terrain_reader(ex.client, cells,
                               dimension=dim, reason="合并岩面撤离的软地落脚预检")
    for i in range(0, len(nearby), 8):
        if time.monotonic() >= soft_deadline:
            incomplete = True
            break
        batch = nearby[i:i + 8]
        observed = read(p for c in batch for p in _landing_cells(c))
        for cell in batch:
            if time.monotonic() >= soft_deadline:
                incomplete = True
                break
            if not _is_dry_landing(observed, cell, soft=True):
                incomplete |= any(not _block_name(observed.get(p)) for p in _landing_cells(cell))
                continue
            plan, snap, _ = _probe_shelter(
                ex, state, cell, dim=dim, has_pick=False, inv_caps=inv_caps, allow_vertical=True,
                spawn=spawn, failed_entries=(), landing_snapshot=observed, soft_landing=True, deadline=soft_deadline,
                prefer_pit=prefer_pit,
            )
            if any(not _block_name(blk) for blk in snap.values()):
                incomplete = True
                continue
            if plan is not None and (not shore or _dry_shore_route(ex, state, origin, cell, dim)):
                return cell, plan
    if not shore and time.monotonic() < deadline:
        if (cover := _find_natural_cover(ex, state, origin, pos, dim, safe, deadline)) is not None:
            return cover
    if shore and (incomplete or time.monotonic() >= deadline):
        raise Replan("扩距避险选址未取得完整观测")
    return None


def _observed_landing_cells(ex: "Executor", radius: int, *, limit: int, types=_LANDING_FLOOR_TYPES):
    hits = ex.client.find_blocks(types=types, radius=radius, limit=limit)
    for hit in hits.get("blocks") or ():
        if not isinstance(hit, Mapping):
            continue
        try:
            x, y, z = block_cell(hit.get("pos"))
        except Replan:
            continue
        yield x, y + 1, z


def _safe_relocation_landings(ex, cells, origin: Cell, spawn, *, scan_radius: int):
    if not cells:
        return
    scan = ex.client.get_entities(radius=scan_radius + _ROCK_HOSTILE_CLEARANCE, types=("hostile",))
    hostiles = tuple(_entity_position(mob) for mob in scan.get("entities") or ())
    for cell in cells:
        x, y, z = cell
        if ((x, z) != (origin[0], origin[2]) and y >= 50 and _landing_outside_protection(cell, spawn)
                and not is_protected_cell((x, y + 1, z))
                and all(p is not None and math.dist(p, (x + 0.5, y, z + 0.5)) >= _ROCK_HOSTILE_CLEARANCE
                        for p in hostiles)):
            yield cell


def _safe_surface_target(
    ex: "Executor", state: "State", origin: tuple[int, int, int], *,
    dim: str, spawn: Optional[Sequence[int]] = None,
) -> Optional[tuple[int, int, int]]:
    """外迁要查 3–4 格同高走廊，浅坑撤离只需一格邻地。"""
    fx, fy, fz = origin
    reach = 4 if spawn is not None else 1
    cells = [
        (fx + n * dx, fy + dy, fz + n * dz)
        for dx, dz in _CARDINAL_DIRS for n in range(1, reach + 1) for dy in (-1, 0, 1)
    ]
    headroom = (fx, fy + 1, fz)
    if spawn is None:
        cells.append(headroom)
    snap = _terrain(ex.client, cells, dimension=dim, reason="整段核验出生圈外迁或浅坑退路")
    if spawn is None and not is_clear_space(snap.get(headroom)):
        return None
    for dx, dz in _CARDINAL_DIRS:
        for n in range(1, reach + 1):
            x, z = fx + n * dx, fz + n * dz
            if not (_is_solid_stable(snap.get((x, fy - 1, z)))
                    and is_clear_space(snap.get((x, fy, z)))
                    and is_clear_space(snap.get((x, fy + 1, z)))):
                break
            if spawn is None or (
                n >= 3 and _spawn_xz_dist(x, z, spawn) > _SPAWN_PIT_RADIUS and not is_protected_cell((x, fy, z))
            ):
                return x, fy, z
    return None


class NightShelterSiteBlocked(EnvBlocked):
    """保留脚下方块及浅层水体证据，供夜间策略选择外迁。"""

    def __init__(
        self, message: str, *, floor: str, searched_volume: str, retry_after_s: float = 0.0,
        route_blocked: bool = False, water_underfoot: bool = False,
    ) -> None:
        self.floor = floor
        self.water_underfoot = water_underfoot
        super().__init__(
            message, missing_predicate="reachable_night_shelter_route" if route_blocked else "safe_night_shelter_site",
            searched_volume=searched_volume,
            wake_on="chunk_moved" if route_blocked else ("cooldown" if retry_after_s else "cell_or_inventory_changed"),
            retry_after_s=retry_after_s,
        )


class _CapStanceBlocked(Replan):
    """The current stance cannot reach a seal cell even with local adjustment."""


class BuryFailure(Replan):
    """The shaft or its exit could not be verified; count under one breakout cause."""


class _BuryLandingUnconfirmed(BuryFailure):
    def __init__(self):
        super().__init__("封口前未确认落在预定避难格")


def _bury_misses(state: "State", cell: Cell):
    miss = getattr(state, "_night_bury_miss", None)
    if miss is not None:
        scope, cap, count, until = miss
        if (scope == state.world_scope() and time.monotonic() < until
                and cell[::2] == cap[::2] and 0 <= cap[1] - cell[1] <= 3):
            return cap, count
    return cell, 0


def _bury_failed_site(state: State, cell: Cell):
    failures = state._night_bury_failures
    if (count := failures.get(cell)) is not None:
        return cell, count
    # A failed shaft can leave the bot standing one or more blocks below its cap.
    return next(((cap, count) for cap, count in tuple(failures.items())
                 if cell[::2] == cap[::2] and 0 < cap[1] - cell[1] <= 3), (cell, 0))


def _bury_site_budget_spent(state: State):
    return sum(count >= 2 for count in tuple(state._night_bury_failures.values())) >= _BURY_SITE_LIMIT


class NightShelterLandingBlocked(EnvBlocked):
    """No confirmed footing at ordinary entry; a fall has no usable column."""

    def __init__(self, reason: str, *, scope: tuple[str, int, int], column: _EntryColumn | None) -> None:
        self.scope = scope
        self.column = column
        wait = "等待落地" if column is None else f"挂起列 {column}"
        super().__init__(
            f"避难进场未确认安全落脚：{reason}（{wait}）",
            missing_predicate="confirmed_night_shelter_landing",
            searched_volume="短周期状态与相邻干地走廊", wake_on="night_shelter_landing",
        )


class ShelterExitBlocked(EnvBlocked):
    """No safe exit confirmed; keep the shelter and pending route."""


class DawnDepartureBlocked(EnvBlocked):
    """The shelter is open; offer one scout from the stance where departure failed."""

    def __init__(self, error: EnvBlocked, state: State) -> None:
        super().__init__(str(error), missing_predicate=error.missing_predicate,
                         searched_volume=error.searched_volume, wake_on=error.wake_on,
                         retry_after_s=error.retry_after_s)
        self.scope = state.world_scope()
        pos = state_snap(state).get("pos")
        self.cell = block_cell(pos) if _move_position(pos) else None
        self.scout_dispatched = False

    def can_scout(self, state: State, st: Mapping[str, Any]) -> bool:
        pos = st.get("pos")
        return (not self.scout_dispatched and self.scope[0] == "overworld" and state.world_scope() == self.scope
                and _move_position(pos) and block_cell(pos) == self.cell
                and st.get("on_ground") is True and not st.get("jumping") and not st.get("held_controls")
                and _dawn_reached(st) and not state.is_in_sealed_shelter()
                and not state.safety_intent and not state.active_escape_intent and state.get_in_wall() is None
                and not state.has_contact_fire(st)
                and not _night_work_blocker(state, st, min_hp=0, clear_dist=None))


class _ShelterExitPickBlocked(ShelterExitBlocked):
    def __init__(self):
        super().__init__("避难所出口缺少挖掘硬方块的镐", missing_predicate="shelter_exit_pickaxe",
                         searched_volume="当前避难所的记录出口与背包", wake_on="inventory_changed")


def _spawn_shelter_exit_scope(goal: str, state: "State", info: Mapping[str, Any]) -> str:
    return f"{goal}:camp_exit:{state.world_scope()}:{block_cell(info['pos'])}"


def _shelter_exit_pick_scope(goal: str, state: "State", info: Mapping[str, Any]) -> str:
    return f"{goal}:exit_pick:{state.world_scope()}:{block_cell(info['pos'])}"


class _BuryExitBlocked(ShelterExitBlocked):
    def __init__(self, stock: int, height: int) -> None:
        super().__init__(
            f"速埋可用垫脚块 {stock}/{height}，未确认安全侧阶出口",
            missing_predicate="barehand_bury_exit", searched_volume="速埋竖列与四向邻格",
            wake_on="cell_inventory_or_night_changed",
        )


def _entry_rejection(state: "State", st: dict, scope: _EntryScope, reason: str, *,
                     origin: _EntryColumn | None, move_spent: bool, falling: bool = False,
                     blocked_floor: str | None = None) -> Replan:
    message = f"避难进场未确认安全落脚：{reason}"
    if _entry_scope(state, st) != scope or st.get("ready") is not True or st.get("alive") is not True:
        return Replan(message)  # Session changes must not suspend the new life/world.
    grounded = st.get("on_ground") is True
    if grounded and blocked_floor is not None:
        # A fresh terrain veto on a settled stance won't clear by waiting for landing.
        state._night_shelter_entry_hold = None
        card_hit("C-495", f"已落地但脚下 {blocked_floor or '?'} 不宜封洞，交由夜间策略移位")
        return NightShelterSiteBlocked(message, floor=blocked_floor, searched_volume="当前落脚格与净空")
    column = origin
    if (pos := _entry_position(st)) is not None and (
        origin is None or not shelter_entry_in_column(pos[0], pos[2], origin)
    ):
        column = _entry_column(pos)
    if not grounded and (falling or shelter_entry_falling(st)):
        column = None
    # Keep the C-251 preflight/budget guard; strategy owns the durable airborne block.
    state._night_shelter_entry_hold = _EntryHold(
        scope, () if column is None else (column,), time.monotonic() + _ENTRY_EDGE_HOLD_S,
        was_grounded=grounded, move_spent=move_spent,
    )
    if not grounded:
        blocked = NightShelterLandingBlocked(reason, scope=scope[0], column=column)
        card_hit("C-250", str(blocked))
        return blocked
    card_hit("C-251", f"避难进场挂起：{reason}")
    return Replan(message)


class _LocalCoverSiteBlocked(EnvBlocked, BuryFailure):
    """就地封口失败：挂起当前站位，同时仍计入速埋失败的破局计数。"""

    def __init__(self, message: str, searched_volume: str) -> None:
        EnvBlocked.__init__(
            self, message, missing_predicate="safe_local_cover_site", searched_volume=searched_volume,
            wake_on="cell_or_inventory_changed", retry_after_s=60.0,
        )


def _local_cover_site_blocked(reason: str, searched_volume: str) -> EnvBlocked:
    card_hit("C-1392", f"就地封口不可用，挂起当前站位：{reason}")
    return _LocalCoverSiteBlocked(reason, searched_volume)


@register
class NightShelter(Skill):
    name = "night_shelter"
    description = "夜间/黄昏快速挖洞封口避险并在天亮后安全出坑"
    params = {
        "max_wait_s": Param(float, "洞内最大等待秒数，0 表示不等待", default=600, min=0, max=900),
        "poll_interval_s": Param(float, "洞内等待轮询间隔秒", default=2.0, min=0.0, max=10.0),
        "mine_refuge_only": Param(bool, "只沿已知的干燥矿井入口避险，不开挖", default=False, internal=True),
        "emergency_bury": Param(bool, "仅本夜确认死亡且无甲无可用镐时速埋", default=False, internal=True),
    }
    goal = "safety:night_shelter"
    verified = "live"
    cooldown_s = 15.0
    work_ready: Optional[Callable[["State", dict, float], Optional[str]]] = None
    prefer_pit = False  # Internal dispatch preference, not a model parameter.
    relocate_shallow_mine = False
    local_cover = False
    relog_cover = False
    hunger_cover = False  # 残血无粮就地封口：白天也允许挖，等到 16 格净空再开口。

    @classmethod
    def for_local_cover(cls, *, before_relog=False):
        skill = cls(max_wait_s=0)
        skill.local_cover = True
        skill.relog_cover = before_relog
        skill.goal = "safety:local_cover"
        return skill

    @classmethod
    def for_food_cover(cls):
        """C-1515：残血无粮时白天也先封口，不为省时间继续外出作业。"""
        skill = cls(max_wait_s=0)
        skill.local_cover = True
        skill.hunger_cover = True
        skill.goal = "safety:desperate_food_cover"
        return skill

    def _local_cover_ready(self, state, st, *, building=False):
        if (st.get("ready") is not True or st.get("alive") is not True or st.get("on_ground") is not True
                or state.world_scope()[0] != "overworld" or state.in_safe_mode or state.get_in_wall()
                or state.is_in_sealed_shelter() or shelter_hazard(state, st) or st.get("in_vehicle")
                or st.get("in_water") or st.get("is_sleeping") or state.get_support().get("risk")):
            return False
        if self.relog_cover and state.pos[1] < 58:
            from .items import total_placeable

            return total_placeable(state) >= 2 and not hostile_clear(st, 10)
        if not self.relog_cover and not self.hunger_cover and not building and _dawn_reached(st):
            card_hit("C-1409", "白天不新挖会立刻拆开的临时速埋坑")
            return False
        if not self.relog_cover and not self.hunger_cover and not building and not is_night_shelter_window(st):
            card_hit("C-1392", "非黄昏或夜间，不派普通就地封口")
            return False
        if _shelter_precondition_reason(state) or not hostile_clear(st, _ROCK_HOSTILE_CLEARANCE):
            return False
        return True

    def __init__(self, **args):
        super().__init__(**args)
        if self.args["mine_refuge_only"]:
            self.goal = "safety:night_mine_refuge"
        elif self.args["emergency_bury"]:
            self.goal = "safety:night_respawn_refuge"

    @property
    def attempted_scope(self) -> str:
        return getattr(self, "_refuge_wait_scope", self.goal)

    @classmethod
    def failure_scope(cls, goal: str, state: "State") -> str:
        if goal == cls.goal and (info := shelter_at_stance(state, state_snap(state))) is not None:
            if info.get("hunt_window"):
                return f"{goal}:hunt_window"
            if info.get("kind") == "spawn_shelter":
                return _spawn_shelter_exit_scope(goal, state, info)
            if info.get("exit_pick_blocked"):
                return _shelter_exit_pick_scope(goal, state, info)
        return goal

    def can_start(self, state: "State") -> bool:
        if self.local_cover:
            return self._local_cover_ready(state, state.st)
        if self.args["emergency_bury"]:
            return not self.args["mine_refuge_only"] and self._respawn_ready(state, state.st)
        if not self.args["mine_refuge_only"]:
            return not self._normal_blocked(state)
        from .night_refuge import mine_refuge_route

        st = state_snap(state)
        return (shelter_at_stance(state, st) is None and is_night_shelter_window(st)
                and bool(mine_refuge_route(state, st)))

    @staticmethod
    def _respawn_ready(state, st) -> bool:
        return (night_respawn_eligible(state) and st.get("ready") is True and st.get("alive") is True
                and _entity_position(st) is not None and state.get_in_wall() is None
                and not any(st.get(flag) for flag in (
                    "in_vehicle", "is_sleeping", "in_lava", "on_fire", "submerged", "dimension_changing",
                )) and (st.get("on_ground") is True or st.get("in_water") is True))

    @classmethod
    def blocked(cls, state: "State") -> str:
        return "" if cls._respawn_ready(state, state.st) else cls._normal_blocked(state)

    @staticmethod
    def _normal_blocked(state: "State") -> str:
        st = state_snap(state)
        if (info := shelter_at_stance(state, st)) is not None:
            if info.get("hunt_window") and not shelter_hazard(state, st):
                return ""
            if shelter_exit_needs_pick(state, info) and (info.get("opening") or should_open_shelter(state, st)):
                card_hit("C-1261", "启动检查拦下无镐的硬块出口")
                return "避难所出口需先补镐"
            return "" if info.get("exit_plan") else "缺少当前避难所的安全出口"
        if (hold := pending_shelter_entry(state, st)) is not None and hold.waiting(st):
            return "避难进场落脚未确认，同一台阶短期挂起"
        from .mine_shelter import can_seal_mine

        if can_seal_mine(state, st):
            return ""
        reason = _shelter_precondition_reason(state)
        if reason and (_shelter_precondition_reason(state, relocation_only=True)
                       or not _spawn_soil_relocation_allowed(state)):
            return reason
        if not is_night_shelter_window(state_snap(state)):
            return "当前非黄昏/夜间窗口，暂无需挖洞避险"
        if _near_rock_miss(state, block_cell(state.pos), _count_cap_blocks(state)) >= 2:
            from .night_refuge import mine_refuge_route

            if not mine_refuge_route(state, st):
                return "无镐岩面邻近站点正在冷却"
        return ""

    def _ensure_pickaxe(self, ex: "Executor", state: "State", block: str, *, required: bool):
        # Executor 在 dig 后使背包失效，即使 collect=False 也可能损耗或折断镐。
        inv = state.refresh_inventory(ex.client)
        allowed = (DIAMOND_OR_BETTER_PICK_ORDER if block == "obsidian"
                   else required_picks_for_ore(block) or PICKAXE_ORDER)
        pick, mixed = lowest_usable_pick(inv, allowed)
        if pick is None:
            if not required:
                return None
            if (info := shelter_at_stance(state, state.st)) is not None and info.get("opening"):
                state.set_sealed_shelter({**info, "exit_pick_blocked": True})
                self._refuge_wait_scope = _shelter_exit_pick_scope(self.goal, state, info)
                card_hit("C-1261", "出坑到达未清硬块但背包无镐，保留出口并挂起")
                raise _ShelterExitPickBlocked()
            raise Replan("缺少挖掘硬方块的镐")
        held = bare((inv.get("held") or {}).get("name"))
        if held != pick:
            st = state.refresh_status(ex.client, max_age_s=0)
            if shelter_at_stance(state, st) is None:
                _guard_shelter_excavation(state, st)
            yield rec("equip", ex.equip(pick, slot="hand", stop_on=("hurt", "death")), item=pick, slot="hand")
            inv = state.refresh_inventory(ex.client)
            if bare((inv.get("held") or {}).get("name")) != pick:
                raise Replan(f"挖掘硬方块前未确认手持 {pick}")
        return pick if mixed else None

    def _dig_cell(
        self, ex: "Executor", state: "State", cell: Cell, blk: Any, *, collect: bool, dim: str,
        alcove: _AlcoveDirection | None = None,
    ):
        if is_clear_space(blk):
            return
        ok, needs_pick = _can_dig_cell(blk, has_pick=True, allow_planks=True)
        if not ok:
            raise Replan(f"挖掘格 {list(cell)} 被不可挖掘方块 {_block_name(blk)} 阻挡")
        yield from self._dig_at(
            ex, state, cell, target_name=_block_name(blk), collect=collect, dim=dim, recenter=True,
            alcove=alcove, require_pick=needs_pick,
        )
        if needs_pick and not collect:
            # The last pick can break even when the dig wasn't collecting a cap.
            state.refresh_inventory(ex.client)

    def _dig_at(
        self, ex: "Executor", state: "State", cell: tuple[int, int, int], *,
        target_name: str, collect: bool, dim: str, recenter: bool = False,
        alcove: _AlcoveDirection | None = None, require_pick: bool = False,
        before_dig: Callable[[], None] | None = None,
    ):
        if _in_spawn_column(cell, memo_for(state).get_spawn(dimension=dim)):
            raise Replan("禁止挖掘精确出生柱")
        tool = None
        if target_name in _HARD_DIG_BLOCKS or target_name in _PLACED_PICK_DIG_BLOCKS:
            tool = yield from self._ensure_pickaxe(ex, state, target_name, required=require_pick)
        if before_dig is not None:
            before_dig()
        x, _, z = block_cell(state.pos)

        def check_stance(st: dict) -> None:
            stand = st.get("pos")
            if not stand or (math.floor(stand[0]), math.floor(stand[2])) != (x, z):
                raise Replan("避难所补挖前已离开预定站位列")
            if shelter_at_stance(state, st) is None:
                _guard_shelter_excavation(state, st)

        if shelter_at_stance(state, state.st) is None:
            check_stance(state.refresh_status(ex.client, max_age_s=0))

        scope, epoch = _entry_scope(state, state.st), ex._preempt_epoch

        if recenter:
            recovery_guard = scope, state.st.get("health"), epoch

        def resync_stance():
            # dig_with_recovery has freshly confirmed the original block is still present.
            st = state.st
            stand = self._ground_cell(ex, st)
            if stand is None or _entry_unsafe(ex, state, st, *recovery_guard):
                raise Replan("避难所补挖前站位或安全状态已变")
            check_stance(st)
            floor, feet, head = _landing_cells(stand)
            snap = _terrain(ex.client, (floor, feet, head), dimension=dim, force=True,
                            reason="避难所补挖回中前确认承重与净空")
            if not _is_solid_stable(snap.get(floor)) or not _has_dry_clearance(snap.get(feet), snap.get(head)):
                raise Replan("避难所补挖前未确认干燥承重与净空")
            if _entry_unsafe(ex, state, state.st, *recovery_guard) or self._ground_cell(ex, state.st) != stand:
                raise Replan("避难所补挖回中前站位或安全状态已变")
            sx, sy, sz = stand
            home = [sx + 0.5, float(sy), sz + 0.5]
            card_hit("C-617", "避难开挖未确认且目标仍在，先回安全脚格中心再补挖")
            if not (yield from self._try_shelter_move(
                ex, home, rng=0, timeout=2.5, stop_on=("hurt", "death"), phase="shelter_dig_resync",
            )):
                raise Replan("避难所补挖回中失败") from ApiError("dig_unconfirmed")
            fresh = state.refresh_status(ex.client, max_age_s=0)
            if (_entry_unsafe(ex, state, fresh, *recovery_guard) or self._ground_cell(ex, fresh) != stand
                    or math.dist(feet_pos(fresh), home) > 0.15
                    or not can_reach_block(ex, fresh, cell, reject_waterlogged=True)):
                raise Replan("避难所补挖回中后未确认安全落脚或挖掘目标不可达")
            check_stance(fresh)

        try:
            if tool is not None and tool != best_pickaxe(state):
                card_hit("C-1618", f"避难所开凿 {target_name} 改用够用的 {tool}")
            res = yield from dig_with_recovery(
                ex, state, list(cell), collect=collect, target_name=target_name, tool=tool,
                stop_on=("hurt", "death"), allow_step=False, check_stance=check_stance,
                before_retry=resync_stance if recenter else None,
            )
        except Replan as exc:
            code, _ = failure(exc)
            if code == "protected_region":
                record_protected_cell(cell, memo_for(state), dim)
            elif (code == "dig_unconfirmed" and "抢占" not in str(exc) and ex._preempt_epoch == epoch
                  and _entry_scope(state, state.st) == scope):
                now = time.monotonic()
                misses = _active_dig_misses(state, scope, now)
                if misses is None:
                    misses = {}
                    state._night_shelter_dig_misses = (scope, misses)
                misses[cell] = now + _SHELTER_DIG_COOLDOWN_S
                if alcove is not None:
                    misses[alcove] = misses[cell]
                card_hit("C-994", f"避难补挖仍未确认，短期避开挖掘格 {cell} 及所属壁龛方向")
            raise
        if (remaining := res.get("remaining_block")) and remaining not in AIR:
            raise Replan(f"避难所挖掘格 {cell} 被 {remaining} 补位")
        if (cause := res.get("interrupted_by")) in ("hurt", "death"):
            # §4: partial success still carries a safety interrupt for the main loop.
            raise Replan(f"避难所挖掘中断：{cause}") from ApiError("interrupted", extra=res)
        if collect:
            state.refresh_inventory(ex.client)

    def _cap_status(self, ex: "Executor", state: "State", stand_cell: tuple[int, int, int], dim: str) -> dict:
        st = self._settle(ex, state)
        if self._ground_cell(ex, st) != stand_cell or state_dim(state) != dim:
            raise Replan("封口前未确认落在预定避难格")
        return st

    @staticmethod
    def _can_place_cap(ex: "Executor", st: dict, cell: tuple[int, int, int]) -> bool:
        return not overlaps_player_aabb(feet_pos(st), cell) and can_reach_block(
            ex, st, cell, reach=PLACE_REACH, sneaking=True, passable=_CAP_SIGHT_PASSABLE,
        )

    def _clear_box_foot_snow(self, ex: "Executor", state: "State", stand: Cell, target: Cell, dim: str):
        x, y, z = stand
        if (target[1] != y or abs(target[0] - x) + abs(target[2] - z) != 1
                or is_protected_cell(stand) or _in_spawn_column(stand, memo_for(state).get_spawn(dimension=dim))):
            return False
        floor, feet, head = _landing_cells(stand)
        snap = _terrain(ex.client, (floor, feet, head), dimension=dim, force=True,
                        reason="围盒低墙受阻时鲜读脚下雪层、承重与净空")
        snow = snap[feet]
        if (_block_name(snow) != "snow" or str((snow.get("properties") or {}).get("layers")) != "1"
                or not _can_dig_cell(snow, has_pick=False)[0] or not _known_box_solid(snap[floor])
                or not _has_dry_clearance(snow, snap[head])):
            return False
        st = self._cap_status(ex, state, stand, dim)
        if not state.ready or shelter_hazard(state, st):
            raise Replan("围盒清雪前站位已不安全")
        guard = _entry_scope(state, st), st.get("health"), ex._preempt_epoch
        # Thin snow is walkable, but the low wall's sightline crosses the feet voxel.
        card_hit("C-1174", "围盒低墙视线被脚格薄雪占用，确认实底后先清一层雪")
        try:
            yield from self._dig_at(ex, state, feet, target_name="snow", collect=False, dim=dim)
        except Replan as exc:
            code, _ = failure(exc)
            if (code in ("dig_unconfirmed", "protected_region") and "抢占" not in str(exc)
                    and not _entry_unsafe(ex, state, state.st, *guard)):
                raise _CapStanceBlocked(f"围盒脚格 {feet} 清雪失败：{code}") from exc
            raise
        if _block_name(point_block(ex.client, feet, force=True)) not in AIR:
            raise _CapStanceBlocked(f"围盒脚格 {feet} 清雪后仍未净空")
        return True

    def _adjust_cap_stance(self, ex: "Executor", st: dict, stand_cell: tuple[int, int, int], *, retry: bool = False):
        x, y, z = stand_cell
        px, _, pz = feet_pos(st)
        cx, cz = x + 0.5, z + 0.5
        # 微调始终留在洞内同一格；不寻路到洞外，也不踩未确认的支撑。
        if retry and math.hypot(px - cx, pz - cz) <= 0.15:
            cx, cz = max(
                ((cx + dx, cz + dz) for dx, dz in ((0.2, 0), (-0.2, 0), (0, 0.2), (0, -0.2))),
                key=lambda p: math.hypot(px - p[0], pz - p[1]),
            )
        if math.hypot(px - cx, pz - cz) <= 0.15:
            raise _CapStanceBlocked("封口格不可原地触达，且无安全微调站位")
        floor, feet, head = _landing_cells(stand_cell)
        snap = section_blocks(ex.client, (floor, feet, head), dimension=st.get("dimension"),
                              needs_state=needs_dry_state, reason="封口微调同时确认承重与净空")

        def read(cell):
            return snap[cell] if cell in snap else point_block(ex.client, cell)

        if not _is_solid_stable(read(floor)) or not all(is_clear_space(read(cell)) for cell in (feet, head)):
            raise _CapStanceBlocked("封口格不可原地触达，且无安全微调站位")
        if not (yield from self._try_shelter_move(ex, [cx, float(y), cz], rng=0, timeout=2.0)):
            raise self._route_blocked("封口站位", (stand_cell,))

    def _place_cell(
        self, ex: "Executor", state: "State", item: str, cell: tuple[int, int, int], *,
        stand_cell: tuple[int, int, int], dim: str, shelter: Optional[dict] = None,
        box_items: Optional[Sequence[str]] = None, optional_station: bool = False,
        check_status: Optional[Callable[[dict], None]] = None,
        check_block: Optional[Callable[[dict], None]] = None,
        on_placed: Optional[Callable[[str], None]] = None,
        water_footing: bool = False,
    ):
        stop_on = ("hurt", "death") if box_items is not None else ("death",)
        st = self._cap_status(ex, state, stand_cell, dim)
        if check_status is not None:
            check_status(st)
        if not self._can_place_cap(ex, st, cell):
            cleared = box_items is not None and (yield from self._clear_box_foot_snow(ex, state, stand_cell, cell, dim))
            if cleared:
                st = self._cap_status(ex, state, stand_cell, dim)
            if not cleared or not self._can_place_cap(ex, st, cell):
                yield from self._adjust_cap_stance(ex, st, stand_cell)
                st = self._cap_status(ex, state, stand_cell, dim)
                if not self._can_place_cap(ex, st, cell):
                    why = "entity_overlap" if overlaps_player_aabb(feet_pos(st), cell) else "reach"
                    mode = "box" if box_items is not None else "alcove" if shelter and shelter["kind"] == "alcove" else "pit"
                    yield rec("shelter_reject", {"mode": mode, "why": why})
                    raise _CapStanceBlocked(f"封口格 {cell} 仍与自身重叠或不可原地触达")

        pos = list(cell)
        blk = section_blocks(ex.client, (cell,), dimension=dim, force=True,
                             reason="封口前鲜读确认空气格").get(cell)
        if _block_name(blk) not in AIR:
            # Clearing ground cover requires the actual diggable and waterlogged state.
            blk = point_block(ex.client, cell, force=True)
        if check_block is not None:
            check_block(blk)
        name = _block_name(blk)
        if water_footing and (name not in _WATER_BOX_FOOTING_TARGETS or is_protected_cell(cell)):
            raise Replan(f"水上围盒承重格 {cell} 已不可铺设")
        if name not in AIR and not water_footing:
            if (
                not (is_clear_space(blk) or name == "grass")
                or _is_waterlogged(blk) or blk.get("diggable") is False or is_protected_cell(cell)
            ):
                raise Replan(f"封口格 {cell} 被不可清理方块 {name} 占用")
            yield from self._dig_at(ex, state, cell, target_name=name, collect=False, dim=dim)
            if _block_name(shelter_block(
                ex.client, cell, dimension=dim, force=True, reason="清除地被后鲜读确认空气格",
            )) not in AIR:
                raise Replan(f"清除地被后封口格 {cell} 未净空")
            st = self._cap_status(ex, state, stand_cell, dim)
            if not self._can_place_cap(ex, st, cell):
                raise Replan(f"清除地被后无法原地触达封口格 {cell}")

        cache = voxel_cache_for(state)
        first_item = item

        def mark_sealed(placed: str) -> None:
            if shelter is not None:
                needed = shelter["exit_pick_uses"] + int(_can_dig_cell({"name": placed}, has_pick=True)[1])
                state.set_sealed_shelter({**shelter, "entered_at": time.monotonic(), "exit_pick_uses": needed})
            if on_placed is not None:
                on_placed(placed)

        for attempt in range(2):
            if check_status is not None:
                check_status(st)
            try:
                res = ex.place(item, pos=pos, stop_on=stop_on)
            except Replan as exc:
                cache.invalidate(cell, dimension=dim)
                code, _ = failure(exc)
                if code == "protected_region":
                    record_protected_cell(cell, memo_for(state), dim)
                if "抢占" in str(exc) or (code != "place_failed" and not (
                    optional_station and code in ("no_support", "use_window_api", "missing_item", "blocked_by_self")
                )):
                    raise
                # Failed placement can complete late; keep the direct, uncached reconciliation.
                placed = _block_name(ex.client.get_block(pos, use_cache=False))
                if placed in (first_item, item):
                    mark_sealed(placed)
                    item = placed
                    yield rec("place", {"placed": placed, "pos": pos}, item=placed, pos=pos, recovered=True)
                    break
                if attempt or placed not in AIR:
                    raise
                yield rec("place", item=item, pos=pos, error_code=code)

                if code == "place_failed":
                    fresh = state.refresh_status(ex.client, force_network=True)
                    hostile = fresh.get("nearest_hostile")
                    dist = _hostile_dist(hostile, fresh.get("pos")) if isinstance(hostile, Mapping) else None
                    if dist is not None and dist <= 2.5:
                        why = f"封口失败：{bare(hostile.get('name'))} 距离 {dist:.1f}m，交回反击/脱险"
                        if not state.safety_intent and not shelter_hazard(state, fresh) and state.get_in_wall() is None:
                            state.set_safety_intent({"kind": "flee", "why": why, "expires_at": time.monotonic() + 3.0})
                        card_hit("C-844", "封口失败后目标仍空且敌怪贴身，跳过补放并交回安全层")
                        raise Replan(why) from exc

                state.refresh_inventory(ex.client)
                backup = (_pick_cap_block(state, exclude=item) if box_items is None else
                          next((other for other in box_items if other != item and state.count(other)), None))
                if backup is None and state.count(item) == 0:
                    raise
                st = self._cap_status(ex, state, stand_cell, dim)
                can_place = self._can_place_cap(ex, st, cell)
                shifted = False
                if (backup is None or not can_place) and not optional_station:
                    before = feet_pos(st)
                    yield from self._adjust_cap_stance(ex, st, stand_cell, retry=True)
                    st = self._cap_status(ex, state, stand_cell, dim)
                    shifted = math.dist(before, feet_pos(st)) > 0.05
                    can_place = self._can_place_cap(ex, st, cell)
                # 上一步 yield 或微调期间，第一次放置仍可能迟到。
                placed = _block_name(ex.client.get_block(pos, use_cache=False))
                if placed == first_item:
                    mark_sealed(placed)
                    item = placed
                    yield rec("place_confirmed", {"placed": placed, "pos": pos}, item=placed, pos=pos)
                    break
                if placed not in AIR or not can_place or (backup is None and not shifted):
                    raise
                item = backup or item
            else:
                cache.invalidate(cell, dimension=dim)
                if box_items is not None and (cause := res.get("interrupted_by")):
                    if on_placed is not None and res.get("placed") == item and not res.get("dimension_changed"):
                        on_placed(item)
                    yield rec("place", res, item=item, pos=pos)
                    raise Replan(f"围盒放置中断：{cause}")
                record = rec("place", res, item=item, pos=pos)
                actual = bare(res.get("placed"))
                if actual and actual != item:
                    # An empty box_items tuple requires the exact planned block.
                    if box_items is None or actual not in box_items:
                        can_substitute = box_items is None or (
                            bool(box_items) and _known_box_solid({"name": actual})
                        )
                        if not can_substitute or not _is_usable_cap(actual, has_pick=best_pickaxe(state) is not None):
                            yield record
                            raise Replan(f"封口格 {cell} 请求放置 {item}，实际放置的 {actual} 不适用")
                    card_hit("C-1152", f"封口回执建材 {item} → {actual}，按实际材质登记")
                    item = actual
                mark_sealed(item)
                yield record
                break
        if box_items is None and item.endswith("_planks"):
            card_hit("C-286", "复用可徒手拆离的木板封口")
        state.refresh_inventory(ex.client)
        return item

    def _dig_if_solid(
        self, ex: "Executor", state: "State", cell: tuple[int, int, int], *, dim: str, first_stair: bool = False,
    ):
        try:
            blk = _terrain_cell(ex.client, cell, dimension=dim, reason="先按区块段判断出口格是否要挖")
        except ApiError as exc:
            if not first_stair and exc.code in ("not_loaded", "not_ready"):
                return
            raise
        if is_clear_space(blk):
            return
        if is_protected_cell(cell):
            raise Replan(f"避难所出口格 {cell} 位于保护区")
        collect = (
            first_stair and _guaranteed_cap_drop(blk, has_pick=True)
            and _pick_cap_block(state) is None
        )
        yield from self._dig_cell(ex, state, cell, blk, collect=collect, dim=dim)

    def _clear_jump_headroom(
        self, ex: "Executor", state: "State", cell: tuple[int, int, int], *, dim: str, optional: bool = False,
    ):
        x, y, z = cell
        top = (x, y + 1, z)
        snap = section_blocks(ex.client, (cell, top), dimension=dim,
                              needs_state=needs_dry_state, reason="阶梯清顶同时读取当前格与上方险情")
        blk = snap[cell] if cell in snap else point_block(ex.client, cell)
        if is_clear_space(blk):
            return False
        if optional:
            spawn = memo_for(state).get_spawn(dimension=dim)
            if spawn is not None and cell == (spawn[0], spawn[1] - 1, spawn[2]):
                return False
        above = snap[top] if top in snap else point_block(ex.client, top)
        if (not _block_name(above) or _is_hazard_above(above) or is_protected_cell(cell)
                or (optional and not _can_dig_cell(blk, has_pick=best_pickaxe(state) is not None)[0])):
            if optional:
                return False
            raise Replan(f"阶梯净空格 {list(cell)} 不可安全清理")
        st = state.refresh_status(ex.client, max_age_s=0)
        if not can_reach_block(ex, st, cell):
            if optional:
                return False
            raise Replan(f"阶梯净空格 {list(cell)} 不可原地触达")
        try:
            yield from self._dig_cell(ex, state, cell, blk, collect=False, dim=dim)
        except Replan as exc:
            code, _ = failure(exc)
            if (not optional or "抢占" in str(exc) or code not in
                    ("dig_unconfirmed", "protected_region", "out_of_reach", "nothing_to_dig", "undiggable")):
                raise
            yield rec("dig", pos=list(cell), error_code=code)
            return False
        return True

    @staticmethod
    def _settle(ex: "Executor", state: "State", *, initial=None, samples=None, polls=5) -> dict:
        st = initial if initial is not None else state.refresh_status(ex.client, max_age_s=0)
        if samples is not None:
            samples.append(st)
        for _ in range(polls):
            if st.get("on_ground") is not False or st.get("alive") is False:
                break
            time.sleep(0.08)
            st = state.refresh_status(ex.client, max_age_s=0)
            if samples is not None:
                samples.append(st)
        return st

    @staticmethod
    def _ground_cell(ex: "Executor", st: Mapping[str, Any]) -> Cell | None:
        if st.get("on_ground") is not True or st.get("alive") is False or not st.get("pos"):
            return None
        pos = feet_pos(st)
        here = block_cell(pos)
        if (tread := _short_floor_tread(pos, here)) is not None:
            floor = _terrain(ex.client, (here,), dimension=st.get("dimension"),
                             reason="确认低于格顶的避险泥地")[here]
            if _block_name(floor) == "mud" and _is_solid_stable(floor):
                card_hit("C-686", "已落地且脚底在泥巴格顶容差内，按上一格确认站位")
                return tread
        return here

    def _settle_entry(self, ex: "Executor", state: "State", st: dict, hold: _EntryHold | None):
        scope, hp, epoch = _entry_scope(state, st), st.get("health"), ex._preempt_epoch
        samples = []
        entry_pos = _entry_position(st)
        origin = _entry_column(entry_pos) if entry_pos is not None else None
        move_spent = hold is not None and hold.move_spent
        st = self._settle(ex, state, initial=st, samples=samples)
        falling = _entry_descending(samples)

        def reject(reason: str, *, blocked_floor: str | None = None):
            raise _entry_rejection(
                state, st, scope, reason, origin=origin, move_spent=move_spent, falling=falling,
                blocked_floor=blocked_floor,
            )

        def unsafe(status: dict) -> bool:
            return _entry_unsafe(ex, state, status, scope, hp, epoch)

        target = None
        expanded_route = False
        move_start = None
        if st.get("on_ground") is not True and state.deaths_in(_ENTRY_RESPAWN_SETTLE_S):
            raise Replan("未确认避难前已经落地")
        if falling:
            reject("持续下降，交给安全层")
        if any(unsafe(sample) for sample in samples):
            reject("会话、伤害或水火等安全状态变化，交给安全层")
        if st.get("on_ground") is not True:
            positions = [_entry_position(sample) for sample in samples]
            ys = [p[1] for p in positions]
            deltas = [b - a for a, b in zip(ys, ys[1:])]
            if (not all(sample.get("on_ground") is False for sample in samples)
                    or not _edge_samples_fit(positions)
                    or not (min(deltas, default=0) < 0 < max(deltas, default=0))):
                reject("短窗未见稳定台阶边缘")
            if move_spent:
                reject("同一台阶已尝试移位，等待自然落地或换位")
            card_hit("C-251", "短窗确认台阶边缘往复，鲜查相邻落脚格")
            if not is_night_shelter_window(st) or _shelter_precondition_reason(state):
                reject("当前不满足避难进场条件")
            if not nav_control.available(ex):
                reject("无可用的短程按键移位接口")
            route = _entry_edge_target(ex, state, positions)
            if route is None:
                reject("没有一格内可撤回的干燥落脚格")
            dest, swept = route
            st = state.refresh_status(ex.client, max_age_s=0)
            pos = _entry_position(st)
            samples.append(st)
            falling = _entry_descending(samples)
            if unsafe(st):
                reject("移位前安全状态变化")
            if st.get("on_ground") is not True:
                speed = st.get("speed")
                if (st.get("on_ground") is not False or falling or not _edge_samples_fit([*positions, pos])
                        or (_is_finite_num(speed) and speed > 1.0)
                        or pos[1] > max(max(ys), dest[1] + 2 - PLAYER_HEIGHT)
                        or pos[1] < dest[1] - _ENTRY_EDGE_Y
                        or nav_control._unit(pos, dest)[2] > 1.0 or not _entry_sweep(pos, dest) <= swept):
                    reject("移位前已偏离核验走廊")
                # Retain the budget even if Safety aborts this generator on the action yield.
                move_spent = True
                state._night_shelter_entry_hold = _EntryHold(
                    scope, (_entry_column(pos), _entry_column(dest)), time.monotonic() + _ENTRY_EDGE_HOLD_S,
                    move_spent=True,
                )
                card_hit("C-251", "向已鲜查的相邻台阶只尝试一次移位")
                expanded_route = max(ys) > min(ys) + 0.25 or dest[1] != round(ys[-1])
                if expanded_route:
                    card_hit("C-250", f"宽振幅或跨高度护栏内，只尝试一次相邻干地移位 {block_cell(dest)}")
                # §4.16 bypasses the pathfinder, which may dig or detour even for move_to range=0.
                move_start = pos
                dx, dz, _ = nav_control._unit(pos, dest)
                try:
                    moved = yield from nav_control._pulse(
                        ex, "shelter_entry_edge", forward=True, sprint=False, yaw=math.atan2(-dx, -dz),
                        ms=_ENTRY_STEP_MS, stop_on=("hurt", "death"),
                    )
                except (ApiError, Replan) as exc:
                    if failure(exc)[0] not in ("timeout", "stalled", "stalled_early") or "抢占" in str(exc):
                        raise
                    moved = False  # Do not retry the pulse; read the actual stance.
                samples.clear()
                st = self._settle(ex, state, samples=samples)
                falling = _entry_descending(samples) or (
                    st.get("on_ground") is False and (pos := _entry_position(st)) is not None
                    and pos[1] < dest[1] - _ENTRY_EDGE_Y
                )
                if not moved:
                    reject("单次移位未成功")
                target = block_cell(dest)

        pos = _entry_position(st)
        here = self._ground_cell(ex, st) if pos is not None else None
        if unsafe(st) or here is None or (target is not None and (
            here != target or nav_control._unit(move_start, pos)[2] > 1.0
            or not nav_control._sweep(pos) <= swept
        )):
            reject("未在核验格站稳或安全状态变化")
        below, feet, head = _landing_cells(here)
        snap = _terrain(
            ex.client, (below, feet, head), dimension=state_dim(state), force=True,
            reason="落脚后鲜读承重与头脚净空",
        )
        st = state.refresh_status(ex.client, max_age_s=0)
        pos = _entry_position(st)
        floor = snap.get(below)
        # Confirm current footing without using the stricter prospective landing checks.
        if unsafe(st) or pos is None or self._ground_cell(ex, st) != here:
            reject("未确认落脚格承重与净空")
        floor_name = _block_name(floor)
        floor_blocked = not _is_solid_non_fluid(floor) or floor_name.endswith("_leaves")
        if floor_blocked or not _has_dry_clearance(snap.get(feet), snap.get(head)):
            reject("未确认落脚格承重与净空", blocked_floor=floor_name if floor_blocked else None)
        if not _is_dry_landing(snap, here):
            card_hit("C-476", f"已站稳于 {floor_name}，继续避难选址")
        # Keep the entry guarded through the following preflight and its yield.
        state._night_shelter_entry_hold = _EntryHold(
            scope, (_entry_column(pos),), time.monotonic() + _ENTRY_EDGE_HOLD_S, move_spent=move_spent,
        )
        if target is not None or hold is not None:
            card_hit("C-251", "鲜读确认站稳及承重，恢复避难预检")
        if expanded_route:
            card_hit("C-250", f"短移后鲜读确认落点 {here}，继续避难预检")
        return st

    def _recover_first_stair(
        self, ex: "Executor", state: "State", pit: tuple[int, int, int], p1: list[float],
    ):
        # watchdog 可在跳起途中停步；先确认落脚格，不能对空中估出的脚格放块。
        here = self._ground_cell(ex, self._settle(ex, state))
        step = block_cell(p1)
        if here == step:
            return True
        if here != pit or is_protected_cell(pit) or _block_name(shelter_block(
            ex.client, pit, dimension=state_dim(state), reason="首阶恢复前确认坑底净空",
        )) not in AIR:
            return False
        state.refresh_inventory(ex.client)
        item = _pick_cap_block(state)
        if item is None:
            return False
        yield from pillar_up(ex, state, height=1, item=item)
        here = self._ground_cell(ex, self._settle(ex, state))
        if here == step:
            return True
        if here != (pit[0], step[1], pit[2]) or not _is_solid_stable(point_block(ex.client, pit, force=True)):
            return False
        yield from self._try_shelter_move(ex, p1)
        return self._ground_cell(ex, self._settle(ex, state)) == step

    @staticmethod
    def _route_blocked(stage: str, targets: Sequence[Cell], *, floor: str | None = None) -> EnvBlocked:
        message = f"{stage}寻路受阻，已排除落脚格 {list(targets)}"
        volume = "当前站位及避难所近场路线"
        if floor is not None:
            return NightShelterSiteBlocked(message, floor=floor, searched_volume=volume, route_blocked=True)
        return EnvBlocked(
            message,
            missing_predicate="reachable_night_shelter_route",
            searched_volume=volume,
            wake_on="chunk_moved",
        )

    @staticmethod
    def _try_shelter_move(
        ex: "Executor", pos: list[float], *, rng: float = 0.6, timeout: float = 8.0,
        stop_on: tuple[str, ...] = ("death",), phase: str | None = None,
        allow_timeout_fallback: bool = False,
    ):
        fields = {"pos": pos}
        if phase is not None:
            fields["phase"] = phase
        if allow_timeout_fallback:
            state = ex.state
            scope, hp, hurt_at = state.world_scope(), state.hp, state.last_hurt_at
            epoch = ex._preempt_epoch
        try:
            result = ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0, stop_on=stop_on)
        except Replan as exc:
            code, extra = failure(exc)
            timeout_fallback = allow_timeout_fallback and code == "timeout"
            if (not (code in _SHELTER_PATH_FAILURES or timeout_fallback) or "抢占" in str(exc)
                    or extra.get("cause") not in (None, "stop") or extra.get("dimension_changed")):
                raise
            if timeout_fallback:
                if (extra.get("interrupted_by") not in (None, "stop") or ex._preempt_epoch != epoch
                        or not state.ready or state.world_scope() != scope
                        or state.hp < hp or state.last_hurt_at > hurt_at):
                    raise
                # Executor 已尝试止动但未暴露回执；回退前再清理残留寻路。
                ex.stop(raise_on_error=False)
                card_hit("C-342", f"{phase or 'shelter_surface'} 移位超时，止动并回退")
            yield rec("move_to", error_code=code, **fields)
            return False
        yield rec("move_to", result, **fields)
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("避难所移动被中断，交回主循环") from ApiError("interrupted", extra=result)
        return True

    def _move_to_surface(self, ex: "Executor", target: tuple[int, int, int], *, failed_entries=()):
        x, y, z = target
        pos = [x + 0.5, float(y), z + 0.5]
        if not (yield from self._try_shelter_move(
            ex, pos, rng=0.4, timeout=5.0, stop_on=("hurt", "death"), allow_timeout_fallback=True,
        )):
            raise self._route_blocked("避难所选址移位", (*failed_entries, target))

    def _relocate_from_canopy(self, ex: "Executor", state: "State", st: dict, *,
                              dim: str, spawn: Optional[Sequence[int]], origin_snap, recheck_landing,
                              observe_landings: Callable[[], set[Cell]]):
        deadline = time.monotonic() + _LANDING_BUDGET_S
        scope, hp, hurt_at = state.world_scope(), state.hp, state.last_hurt_at
        safe_drop = _safe_direct_drop(hp)
        epoch = ex._preempt_epoch

        def check_safety():
            if state.world_scope() != scope:
                raise Replan("避难所移位期间会话状态已变")
            if ex._preempt_epoch != epoch:
                raise Replan("避难所移位期间控制权已变")
            if state.hp < hp or state.last_hurt_at > hurt_at:
                raise Replan("避难所移位期间受伤，交回安全层")
            reason = _shelter_precondition_reason(state)
            if reason or not is_night_shelter_window(state_snap(state)):
                raise Replan(reason or "挖洞避险窗口已结束")

        def observe_stance(expected: Cell | None = None) -> tuple[dict, Cell]:
            fresh = self._settle(ex, state)
            check_safety()
            here = self._ground_cell(ex, fresh)
            if here is None or (expected is not None and here != expected):
                raise Replan("避难所移位未确认站稳于预定格")
            return fresh, here

        probed: set[Cell] = set()
        incomplete = False

        def select_landing(candidates: Sequence[Cell], until: float) -> Cell | None:
            nonlocal incomplete
            # 两次移位和短降共用 3 次方案预检；只合并候选的地形采样。
            if not candidates or len(probed) >= _LANDING_PROBE_LIMIT or time.monotonic() >= until:
                return None
            check_safety()
            read = _terrain_reader(
                ex.client, (c for cell in candidates[:24] for c in _landing_cells(cell)),
                dimension=dim, reason="合并树冠撤离候选的落点扫描",
            )
            for i in range(0, min(len(candidates), 24), 8):
                if len(probed) >= _LANDING_PROBE_LIMIT or time.monotonic() >= until:
                    break
                if i:
                    check_safety()
                batch = candidates[i:i + 8]
                dry_snap = read(c for cell in batch for c in _landing_cells(cell))
                for cell in batch:
                    if len(probed) >= _LANDING_PROBE_LIMIT or time.monotonic() >= until:
                        return None
                    if not _is_dry_landing(dry_snap, cell):
                        incomplete |= any(not _block_name(dry_snap.get(c)) for c in _landing_cells(cell))
                        continue
                    check_safety()
                    probed.add(cell)
                    plan, snap, _ = _probe_shelter(
                        ex, state, cell, dim=dim, has_pick=best_pickaxe(state) is not None,
                        inv_caps=_count_cap_blocks(state), allow_vertical=True, spawn=spawn, failed_entries=(),
                        landing_snapshot=dry_snap, deadline=until,
                        prefer_pit=self.prefer_pit,
                    )
                    if time.monotonic() >= until or any(not _block_name(blk) for blk in snap.values()):
                        incomplete = True  # 本轮未确认，不当成无路证据。
                    elif plan is not None:
                        check_safety()
                        cells = _landing_cells(cell)
                        current = _terrain(ex.client, cells, dimension=dim, force=True, reason="树冠移位前鲜读候选格")
                        if _is_dry_landing(current, cell) and _landing_outside_protection(cell, spawn):
                            return cell
                        incomplete |= any(not _block_name(current.get(c)) for c in cells)
                        card_hit("C-277", f"跳过方案预检期间已失效的落脚格 {cell}")
                    else:
                        card_hit("C-277", f"跳过干地 {cell}：无可执行避难方案")
            return None

        here = self._ground_cell(ex, st)
        if here is None:
            st, here = observe_stance()
        start, start_pos = here, feet_pos(st)
        pos = start_pos
        proposals = {cell for cell in observe_landings()
                     if _landing_in_range(cell, start, start_pos, _LANDING_MAX_DESCENT)
                     and _landing_outside_protection(cell, spawn)}
        short_drop = nav_control.available(ex)
        move_deadline = deadline - (_SHORT_DROP_RESERVE_S if short_drop else 0)
        failed: list[Cell] = []
        failed_heading = None
        landing_rejected = False
        site, site_snap = start, origin_snap

        def confirm_landing(target: Cell):
            nonlocal site, site_snap, incomplete, landing_rejected
            plan, snap = recheck_landing(target, deadline)
            site, site_snap = target, snap
            if not snap or any(not _block_name(blk) for blk in snap.values()):
                incomplete = True
                plan = None
            yield rec("shelter_landing", pos=list(target), plan=None if plan is None else plan["mode"])
            st, _ = observe_stance(target)
            if plan is not None:
                return st, plan, snap
            landing_rejected = True
            card_hit("C-277", f"实际落脚格 {target} 复检不通过，不开挖")
            return None

        for _ in range(2):
            candidates = []
            excluded_drop = False
            for cell in proposals:
                if cell in probed or _landing_heading(here, cell) == failed_heading:
                    continue
                if _landing_in_range(cell, here, pos, safe_drop):
                    candidates.append(cell)
                elif _landing_in_range(cell, here, pos, _LANDING_MAX_DESCENT):
                    excluded_drop = True
            if excluded_drop:
                card_hit("C-903", f"树冠直走排除落差超过 {safe_drop} 格的候选")
            candidates.sort(key=lambda cell: (here[1] - cell[1], _landing_distance_sq(cell, pos), cell))
            target = select_landing(candidates, move_deadline)
            if target is None:
                break
            observe_stance(here)
            remaining = move_deadline - time.monotonic()
            if remaining <= 0:
                break
            heading = _landing_heading(here, target)
            x, y, z = target
            moved = yield from self._try_shelter_move(
                ex, [x + 0.5, float(y), z + 0.5], rng=0.4, timeout=min(_LANDING_MOVE_TIMEOUT_S, remaining),
                stop_on=("hurt", "death"), phase="shelter_relocate", allow_timeout_fallback=True,
            )
            st, here = observe_stance()
            if here == target:
                if (confirmed := (yield from confirm_landing(target))) is not None:
                    return confirmed
            elif moved:
                landing_rejected = True
                card_hit("C-277", f"移动回执到位但实际站位为 {here}，不在 {target} 开挖")
            failed.append(target)
            failed_heading = heading
            pos = feet_pos(st)

        # 保留两次寻路均失败时的既有短降兜底；已落地复检失败后只允许一次改向。
        if (short_drop and (not landing_rejected or len(failed) < 2)
                and deadline - time.monotonic() >= _SHORT_DROP_RESERVE_S):
            x, y, z = here
            steps = ((x + dx, y - 1, z + dz) for dx, dz in _CARDINAL_DIRS)
            candidates = [
                cell for cell in steps if cell not in probed
                and _landing_in_range(cell, start, start_pos, _LANDING_MAX_DESCENT)
                and _landing_in_range(cell, here, pos, 1) and _landing_outside_protection(cell, spawn)
                and (not landing_rejected or _landing_heading(here, cell) != failed_heading)
            ]
            target = select_landing(candidates, deadline)
            if target is not None:
                observe_stance(here)
                if deadline - time.monotonic() >= _SHORT_DROP_RESERVE_S:
                    x, y, z = target
                    # 既有原语复查整个扫掠路径的承重、净空与保护区；不盲跳。
                    yield from nav_control.control_step_to(
                        ex, state, (x + 0.5, y, z + 0.5), max_steps=1, protected_fn=is_protected_cell,
                    )
                    _, here = observe_stance()
                    if here == target:
                        if (confirmed := (yield from confirm_landing(target))) is not None:
                            return confirmed
                    else:
                        failed.append(target)

        def support_column(here: Cell) -> list[str]:
            x, y, z = here
            column = [_block_name(site_snap.get((x, y - d, z))) if site == here else "" for d in range(1, 5)]
            if not column[0]:
                support = (x, y - 1, z)
                column[0] = _block_name(_terrain(
                    ex.client, (support,), dimension=dim, force=True, reason="树冠移位受阻后确认实际脚下方块",
                ).get(support))
            return column

        _, here = observe_stance()
        column = support_column(here)
        if (column[0].endswith("_leaves") and time.monotonic() < deadline
                and _landing_outside_protection(here, spawn)):
            from .brake_remedies import leaf_descent  # The remedy uses hostile_clear from this module.

            card_hit("C-903", "树冠无可用短路，改用逐格下树")
            descended = yield from leaf_descent(ex, state, allow_cell=partial(_landing_outside_protection, spawn=spawn))
            st, actual = observe_stance()
            if actual != here:
                if descended:
                    return st, None, None  # 由选址循环按新站位重探。
                column = support_column(actual)
        if failed and not landing_rejected:
            card_hit("C-454", f"树冠移位受阻，记录实际站位的脚下方块 {column[0] or '?'}")
            raise self._route_blocked("树冠/悬空避难所移位", failed, floor=column[0])
        detail = "候选观测不全" if incomplete else "有界预检无可确认方案"
        raise NightShelterSiteBlocked(
            f"未确认可封口的避难落脚格：{detail}（脚下 y-1..y-4={','.join(b or '?' for b in column)}）",
            floor=column[0], searched_volume="水平 6 格内干地及至多 3 个落脚格的壁龛/阶梯/围盒出口",
        )

    @staticmethod
    def _side_exit(ex, state, origin, target, *, dim):
        """只选与原出口等高、已净空且有承重的侧面落脚格。"""
        x, y, z = origin
        tx, ty, tz = target
        if ty not in (y, y + 1):
            return None
        roof = (x, y + 2, z)
        sides = [(x + dx, ty, z + dz) for dx, dz in _CARDINAL_DIRS if dx * (tx - x) + dz * (tz - z) == 0]
        cells = [(sx, ty + dy, sz) for sx, _, sz in sides for dy in (-1, 0, 1)]
        if ty > y:
            cells.append(roof)
        snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="出洞侧向退路同时核验承重与净空")
        if ty > y and not is_clear_space(snap.get(roof)):
            return None
        for sx, _, sz in sides:
            body = ((sx, ty, sz), (sx, ty + 1, sz))
            if _is_solid_stable(snap.get((sx, ty - 1, sz))) and all(
                not is_protected_cell(cell) and not _is_waterlogged(snap.get(cell)) and is_clear_space(snap.get(cell))
                for cell in body
            ):
                return sx, ty, sz
        return None

    def _move_exit(self, ex, state, origin, target, *, dim, surface, armed=False, rng=0.6):
        x, y, z = target
        pos = [x + 0.5, float(y), z + 0.5]
        if (yield from self._try_shelter_move(ex, pos, rng=rng)):
            return
        st = self._settle(ex, state)
        here = self._ground_cell(ex, st)
        if st.get("ready") is False or st.get("alive") is False or state_dim(state) != dim:
            raise Replan("出洞寻路失败后会话状态已变")
        if here == target:
            return
        failed = [target]
        if here == origin:
            launch_roof = (here[0], here[1] + 2, here[2])
            state.refresh_inventory(ex.client)
            if y == here[1] + 1 and (yield from self._clear_jump_headroom(
                ex, state, launch_roof, dim=dim, optional=True,
            )):
                # 只有实际清出起跳空间才允许再试同一个落脚格。
                if armed:
                    yield from self._arm_dawn_exit(ex, state, state.refresh_status(ex.client, max_age_s=0))
                if (yield from self._try_shelter_move(ex, pos, rng=rng)):
                    return
                if self._ground_cell(ex, self._settle(ex, state)) == target and state_dim(state) == dim:
                    return
            elif surface and (side := self._side_exit(ex, state, here, target, dim=dim)) is not None:
                sx, sy, sz = side
                yield from self._try_shelter_move(ex, [sx + 0.5, float(sy), sz + 0.5])
                if self._ground_cell(ex, self._settle(ex, state)) == side and state_dim(state) == dim:
                    return
                failed.append(side)
        raise self._route_blocked("避难所出口", failed)

    def _wake_for_work(self, ex: "Executor", state: "State", st, info, now: float) -> bool:
        if info.get("kind") == "mine":
            from .mine_shelter import check_mine_seals

            if not check_mine_seals(ex, state, info) or self.work_ready is None:
                return False
            refresh_inventory(ex, state)
            return self.work_ready(state, info, now) is not None

        from .night_mine_entry import NightShelterDescent
        from .registry import make
        from .shelter_work import (
            clear_shelter_mining_safety_pause, observe_shelter_station_recess, observe_shelter_stations,
            refresh_shelter_mining_evidence, shelter_descent_ready, shelter_mining_allowed,
            shelter_mining_probe_due, shelter_mining_safety_pause, shelter_station_needs,
            shelter_surroundings_clear, shelter_work_candidates,
        )
        from .survival_camp import shelter_sleep_ready

        if not shelter_static_allowed(state, st, info):
            self._mining_safe_sample = None
            return False
        refresh_inventory(ex, state)
        mining_safe = shelter_mining_allowed(state, st, info)
        pause = shelter_mining_safety_pause(state, info) if mining_safe else None
        check_face = mining_safe and shelter_mining_probe_due(state, info, now=now)
        if not mining_safe:
            self._mining_safe_sample = None
        kinds = shelter_station_needs(state, info, now=now)
        sleep_ready = self.work_ready is not None and shelter_sleep_ready(
            state, st, read_block=ex.client.get_block,
        )
        if not (sleep_ready or kinds or pause or check_face
                or next(shelter_work_candidates(state, info, now=now), None)
                or (self.work_ready is not None and NightShelterDescent._ready(state, st, info, client=ex.client))
                or (self.work_ready is not None and shelter_descent_ready(state, st, info, client=ex.client))):
            return False
        if not shelter_surroundings_clear(ex, state, info):
            self._mining_safe_sample = None
            if info.pop("station_recess", None) is not None:
                state.set_sealed_shelter(info)
            return False
        previous_stations = info.get("work_stations", {})
        if check_face:
            refresh_shelter_mining_evidence(ex, state, st, info, now=now)
            if shelter_descent_ready(state, st, info, client=ex.client):
                kinds.update(shelter_station_needs(state, info, now=now))
        if kinds:
            info = observe_shelter_stations(ex, state, st, info, kinds)
            info = observe_shelter_station_recess(ex, state, st, info, kinds)
        if pause:
            sample = getattr(self, "_mining_safe_sample", None)
            if sample is None or sample[0] != pause or state.last_hurt_at > sample[1]:
                self._mining_safe_sample = (pause, now)
            elif now - sample[1] >= _MINING_SAFE_SAMPLE_GAP_S:
                clear_shelter_mining_safety_pause(state, info)
                self._mining_safe_sample = None
                card_hit("C-249", f"安全稳定后恢复洞内采石 {info['dim']}:{block_cell(info['pos'])}")
        if self.work_ready is not None:
            ready = self.work_ready(state, info, now)
        else:
            ready = next((
                name for name, args in shelter_work_candidates(state, info, now=now)
                if (skill := make(name, args)) is not None
                and not skill.is_cooling(state) and not skill.blocked(state) and skill.can_start(state)
            ), None)
        if ready == NightShelterDescent.name:
            card_hit("C-1338", "原封口内复查到可下探，不等天亮")
        if ready and ready != "mine_stone":
            if info["kind"] == "surface_box":
                card_hit("C-243", f"地表围盒唤醒 {ready}")
            elif not mining_safe:
                card_hit("C-243", f"放宽静态门槛后唤醒 {ready}")
            elif previous_stations != info.get("work_stations", {}):
                card_hit("C-243", f"发现本洞工位后唤醒 {ready}")
        elif (not ready and kinds and kinds.isdisjoint(info.get("work_stations", {}))
              and not getattr(self, "_no_station_wait", False)):
            self._no_station_wait = True
            card_hit("C-243", "没有可用室内工位，维持封口等待")
        return ready is not None

    def _night_food_exit_clear(self, ex, state, st, info):
        route = info.get("exit_cells") or ()
        if (not route or info.get("kind") in ("mine", "spawn_shelter") or state.in_safe_mode
                or state.get_recent_hurt(max_age_s=5) or state.active_escape_intent):
            return False
        distance = math.dist(feet_pos(st), route[-1])
        radius = 24 + math.ceil(distance)
        if distance > 10 or not hostile_clear(st, radius):
            return False
        try:
            rows = ex.client.get_entities(radius=radius, types=["hostile", "phantom"]).get("entities")
        except ApiError as exc:
            if exc.code in ("not_loaded", "not_ready", "timeout", "read_timeout"):
                return False
            raise
        return isinstance(rows, list) and not rows

    def _wait_inside(self, ex: "Executor", state: "State"):
        from .mine_shelter import mine_shelter_hazard
        from .night_mine_entry import NightShelterDescent
        from .shelter_work import next_shelter_lease_check, shelter_meal_ready
        from .survival_camp import shelter_sleep_ready

        now = time.monotonic()
        deadline = now + self.args["max_wait_s"]
        next_work_check = now + _WORK_POLL_S
        if self.work_ready is not None and shelter_sleep_ready(state, state.snapshot(), read_block=ex.client.get_block):
            next_work_check = now
            card_hit("C-679", "封口内床或同色床料就绪，首拍立即复核睡眠派发")
        elif self.work_ready is not None:
            st = state.snapshot()
            if NightShelterDescent._ready(state, st, shelter_at_stance(state, st)):
                next_work_check = now
        last_work_check = -math.inf
        lease_due = next_shelter_lease_check(state, state.get_sealed_shelter(), after=last_work_check)
        interval = self.args["poll_interval_s"]
        dawn_deadline: Optional[float] = None
        hungry_until = None
        cooldowns = _shelter_food_cooldowns.setdefault(state, {})
        self._mining_safe_sample = None
        hp_guard: Optional[float] = None
        # C-1542: surface pits had no damage guard, so a spider inside the mouth chewed through the
        # wait. Baseline the hurt time at entry so a hit taken on the way in cannot abort, and take
        # the hp baseline from the first fresh beat so a stale snapshot cannot fake a drop.
        hurt_at_entry = state.last_hurt_at
        hp_ref: Optional[float] = None
        while True:
            work_due = time.monotonic() >= min(next_work_check, lease_due)
            status_at = state.status_at
            st = state.refresh_status(
                ex.client, max_age_s=0 if work_due else min(1.0, interval * 0.5), force_network=work_due,
            )
            if work_due:
                card_hit("C-629", "洞内工位或炉批复核到期，绕过状态复用窗口")
            fresh_work_status = work_due and state.status_at > status_at
            if st.get("alive") is False:
                return "dead"
            info = shelter_at_stance(state, st)
            if info is None:
                raise Replan("未确认角色仍在避难站位")
            if shelter_hazard(state, st):
                return "emergency"
            mine = info.get("kind") == "mine"
            if mine and (info.get("opening") or mine_shelter_hazard(state, st, info)):
                return "emergency"
            gap = info.get("wall_gap") or info.get("seal_unverified")
            if gap:
                state.set_sealed_shelter(None)
                card_hit("C-1541", f"封口等待发现洞壁壁龛 {gap} 未回填，标记未封严并中止等待")
                raise Replan("封口避难所洞壁壁龛未回填，退出等待交回重封")
            if (damage := wait_damage_reason(state, st, hurt_at_entry, hp_ref)):
                card_hit("C-1542", f"封口坑内被打：{damage}")
                return "emergency"
            if _is_finite_num(st.get("health")):
                hp_ref = float(st["health"]) if hp_ref is None else max(hp_ref, float(st["health"]))
            if (damage := wait_damage_reason(state, st, hurt_at_entry, hp_ref)):
                # C-1542 与 C-1541 合并顺序：新受击先按"坑内被打"退出等待交还安全层，
                # 让封口坑不成为免费击杀箱；壁龛缺口与无受击的掉血+近敌仍走 C-1541。
                card_hit("C-1542", f"封口坑内被打：{damage}")
                return "emergency"
            if _is_finite_num(st.get("health")):
                hp_ref = float(st["health"]) if hp_ref is None else max(hp_ref, float(st["health"]))
            if (damage := wait_damage_reason(state, st, hurt_at_entry, hp_ref)):
                card_hit("C-1542", f"封口坑内被打：{damage}")
                return "emergency"
            if _is_finite_num(st.get("health")):
                hp_ref = float(st["health"]) if hp_ref is None else max(hp_ref, float(st["health"]))
            breach = _shelter_wait_breach(ex, state, st, hp_guard=hp_guard)
            if breach:
                state.set_sealed_shelter(None)
                card_hit("C-1541", f"封口等待中{breach}，标记洞壁未封严并中止纯等待")
                raise Replan(f"封口等待中{breach}，避难所已不封闭")
            if _is_finite_num(st.get("health")):
                hp_guard = float(st["health"])
            recovering = stalled_cover_recovery_pending(state, st, info)
            if info.get("stalled_recovery") and not state.is_in_sealed_shelter():
                return "emergency"
            dawn = not (state.in_safe_mode or recovering) and (
                not is_mine_night_window(st) if mine else _dawn_reached(st)
            )
            if self._mining_safe_sample and (
                dawn or not shelter_static_allowed(state, st, info) or not safe_for_shelter_work(state, st)
                or state.last_hurt_at > self._mining_safe_sample[1]
            ):
                self._mining_safe_sample = None
            wake_deadline = deadline
            bury = info.get("kind") == BURY_MODE
            food_hold = bool(info.get("food_cover")) and not hostile_clear(st, 16.0)
            if dawn and bury and food_hold and _bury_exit_hostiles_isolated(ex, state, st, info):
                # Reuse the hungry-pit handoff if the surface still fails the 16 m check.
                _hungry_pit_exits[state] = state.world_scope(), time.monotonic() + _HUNGRY_PIT_EXIT_S
                card_hit("C-1568", "残血无粮封口：天亮且坑口近敌经复核不构成威胁，解除等待")
                return "exit"
            if dawn and not food_hold:
                if (mine or not _dawn_should_wait(ex, st)
                        or (bury and _bury_exit_hostiles_isolated(ex, state, st, info))):
                    return "exit"
                if not bury:
                    now = time.monotonic()
                    if dawn_deadline is None:
                        dawn_deadline = now + _DAWN_WAIT_LIMIT_S
                    wake_deadline = min(deadline, dawn_deadline)
                    if now >= wake_deadline:
                        return "exit"
            hp, food = float(st.get("health", 20.0)), float(st.get("food", 20.0))
            hungry = shelter_hunger_critical(st)
            if (not (hungry or recovering) and self.work_ready is not None and shelter_static_allowed(state, st, info)
                    and shelter_meal_ready(state, st) and self.work_ready(state, info, time.monotonic()) == "eat_food"):
                return "stay"
            item = (_pick_edible_food(state, emergency=hungry or recovering)
                    if food < 18 or (hp < 18 and food < 20) else None)
            if item and (yield from _eat_shelter_food(
                ex, state, st, item, hungry=hungry, site=block_cell(info["pos"]), cooldowns=cooldowns,
                stop_on=("hurt", "death") if hungry else ("death",),
            )):
                continue

            now = time.monotonic()
            if not (dawn or recovering) and fresh_work_status:
                last_work_check = now
                lease_woke_early = lease_due < next_work_check
                next_work_check = now + _WORK_POLL_S
                if self._wake_for_work(ex, state, st, info, now):
                    if mine:
                        card_hit("C-967", "矿道封口仍完好，作业条件恢复后结束等待")
                    elif lease_woke_early:
                        card_hit("C-243", "本洞炉批到期早于例行拍，提前复核唤醒")
                    return "stay"
                if mine:
                    info = shelter_at_stance(state, st)
                    if info is None:
                        continue
                    if info.get("opening"):
                        return "emergency"
                now = time.monotonic()
            if recovering:
                next_work_check = now + _WORK_POLL_S
                lease_due = math.inf
            else:
                lease_due = next_shelter_lease_check(state, info, after=last_work_check) if not dawn else math.inf
            if hungry and not (dawn or mine or recovering):
                if hungry_until is None:
                    hungry_until = now + _HUNGRY_PIT_WAIT_S
                if now >= hungry_until:
                    state.refresh_inventory(ex.client)
                    if (new_item := _pick_edible_food(state, emergency=True)) and new_item != item:
                        continue
                    if self._night_food_exit_clear(ex, state, st, info):
                        card_hit("C-969", "残血饥饿等满 120 秒，浅坑出口无敌后出坑短搜")
                        return "food_exit"
                    card_hit("C-969", "残血饥饿等满 120 秒，无安全出口，交回避险调度")
                    return "stay"
                wake_deadline = min(wake_deadline, hungry_until)
            else:
                hungry_until = None
            remaining = wake_deadline - now
            if remaining <= 0:
                if dawn and bury:
                    card_hit("C-1396", "速埋近敌仍未证实隔开，等待到期保留顶盖")
                    return "stay"
                return "exit" if dawn else "stay"
            if not (dawn or recovering):
                until_work = min(next_work_check, lease_due) - now
                if until_work <= 0:
                    # Retire overdue wakeups; the retry still considers all ready leases.
                    last_work_check = now
                    lease_due = math.inf
                    next_work_check = now + _WORK_WAIT_MIN_S
                    card_hit("C-629", "到期复核未唤醒，推进炉批游标并短等后重试")
                remaining = min(remaining, max(_WORK_WAIT_MIN_S, until_work))
            if interval > 0:
                time.sleep(min(interval, remaining))
            yield rec("shelter_wait", {"mode": info["kind"], "tod": st.get("time_of_day"), "hp": hp})

    def _safer_stair_exit(
        self, ex: "Executor", state: "State", info: Mapping[str, Any], st: Mapping[str, Any],
        hostile: Mapping[str, Any],
    ) -> tuple[tuple[Cell, ...], tuple[Cell, ...]]:
        route, plan = info["exit_cells"], info["exit_plan"]
        mud_treads = info.get("mud_treads", ())
        pos = hostile.get("pos")
        if not (isinstance(pos, (list, tuple)) and len(pos) == 3 and all(_is_finite_num(v) for v in pos)):
            return route, mud_treads
        px, _, pz = feet_pos(st)
        hx, hz = pos[0] - px, pos[2] - pz

        def projection(direction: tuple[int, int]) -> float:
            return direction[0] * hx + direction[1] * hz

        original_projection = projection(plan["exit_dir"])
        if original_projection <= 0:
            return route, mud_treads
        fx, fy, fz = info["entrance"]
        stand_y = plan["stand_y"]
        depth = fy - stand_y
        state.refresh_inventory(ex.client)
        has_pick = best_pickaxe(state) is not None
        spawn = memo_for(state).get_spawn(dimension=info["dim"])

        def stair_cells(dx, dz):
            return [
                (fx + step * dx, y, fz + step * dz)
                for step in range(1, depth + 1)
                for y in range(stand_y + step - (2 if step == depth else 1),
                               fy + 3 if step == 1 else stand_y + step + 3)
            ]

        preserved_columns = {cell[::2] for cell in (*plan.get("bed_cells", ()), plan.get("bed_table")) if cell}
        directions = [(dx, dz) for dx, dz in sorted(_CARDINAL_DIRS, key=projection)
                      if projection((dx, dz)) < original_projection and (fx + dx, fz + dz) not in preserved_columns]
        reads = [(dx, dz, stair_cells(dx, dz)) for dx, dz in directions]
        read = _terrain_reader(ex.client, (cell for _, _, cells in reads for cell in cells),
                               dimension=info["dim"], reason="黎明同时扫描背敌的备选阶梯")
        for dx, dz, cells in reads:
            snap = read(cells)
            if not _is_solid_stable(snap.get((fx + dx, stand_y, fz + dz))) or any(
                not _block_name(snap.get(cell)) for cell in cells
            ):
                continue
            _protect_spawn_column(snap, spawn)
            exit_y = _stair_exit_y(snap, fx, fy, fz, dx, dz, depth=depth, has_pick=has_pick)
            if exit_y is not None:
                alternate = _stair_route(fx, fy, fz, dx, dz, depth=depth, exit_y=exit_y)
                return alternate, tuple(cell for cell in mud_treads if cell not in route) + _mud_treads(snap, alternate)
        return route, mud_treads

    def _arm_dawn_exit(self, ex: "Executor", state: "State", st: Mapping[str, Any]):
        state.refresh_inventory(ex.client)
        power = evaluate_combat_power(state, ())
        weapon = power.best_weapon or power.fallback_weapon
        if power.has_shield and bare((st.get("offhand") or {}).get("name")) != "shield":
            yield rec("equip", ex.equip("shield", slot="off-hand", stop_on=("death",)), item="shield", slot="off-hand")
        if weapon and bare((st.get("held") or {}).get("name")) != weapon:
            yield rec("equip", ex.equip(weapon, slot="hand", stop_on=("death",)), item=weapon, slot="hand")

    def _guard_surface_exit(self, ex: "Executor", state: "State", armed: bool):
        st = state.refresh_status(ex.client, max_age_s=0)
        armed = armed or _dawn_exit_threat(ex, st)[1]
        if armed:
            yield from self._arm_dawn_exit(ex, state, st)
        return armed

    def _box_move(self, ex: "Executor", state: "State", cell, dim: str):
        x, y, z = cell
        pos = [x + 0.5, float(y), z + 0.5]
        moved = ex.move_to(pos=pos, rng=0.15, timeout=4.0, retries=0, stop_on=("hurt", "death"))
        yield rec("move_to", moved, pos=pos)
        if cause := moved.get("interrupted_by"):
            raise Replan(f"围盒移动中断：{cause}")
        self._cap_status(ex, state, cell, dim)

    def _exit_box(self, ex: "Executor", state: "State", info, *, prepare: bool):
        dim, base = info["dim"], info["entrance"]
        plan = info["exit_plan"]
        placed = plan["placed"]
        snap = _terrain(
            ex.client, _box_probe_cells(base, shore=bool(plan.get("shore_box"))), dimension=dim, force=True,
            reason="整段复核围盒出口和可移除方块",
        )
        # 只拆本技能确认放下的块；若原出口塌落、进水或变高，重新从预检的邻格选路。
        removable = {cell for cell, item in placed.items()
                     if _box_wall_matches(item, _block_name(snap.get(cell))) and not is_protected_cell(cell)}
        bed_columns = {cell[::2] for cell in (*plan.get("bed_cells", ()), *info.get("bed_recess_air", ()))}
        exits = [route for route in _box_exits(snap, base, removable, allow_ice=bool(plan.get("ice_box")))
                 if route[0][::2] not in bed_columns]
        if not exits:
            raise Replan("围盒没有仍可安全拆出的近场出口")
        exit_cell, cut = min(
            exits, key=lambda route: (len(route[1]), route[0] != info["exit_cells"][-1]),
        )
        state.set_sealed_shelter({**info, "exit_cells": (exit_cell,), "opening": True, "dawn_exit": prepare})
        for cell in cut:
            st = self._cap_status(ex, state, base, dim)
            blk = point_block(ex.client, cell, force=True)
            if _box_replaceable(blk):
                continue
            name = _block_name(blk)
            if not _box_wall_matches(placed[cell], name) or not can_reach_block(ex, st, cell, passable=_CAP_SIGHT_PASSABLE):
                raise Replan("围盒出口方块已变化或不可原地触达")
            if name != placed[cell]:
                card_hit("C-561", f"拆除在泥土和草方块间自然转化的自放围盒块：{placed[cell]} → {name}")
            yield from self._dig_at(ex, state, cell, target_name=name, collect=False, dim=dim)
            if not _box_replaceable(point_block(ex.client, cell, force=True)):
                raise Replan("围盒出口拆除后未确认净空")
        if prepare:
            yield from self._guard_surface_exit(ex, state, False)
        yield from self._box_move(ex, state, exit_cell, dim)

    def _exit_shelter(self, ex: "Executor", state: "State", info: Mapping[str, Any], *, prepare: bool):
        if info.get("kind") == "spawn_shelter":
            from .spawn_shelter import leave_spawn_shelter

            self._refuge_wait_scope = _spawn_shelter_exit_scope(self.goal, state, info)
            yield from leave_spawn_shelter(ex, state, info, prepare=prepare)
            return
        dim, plan = info["dim"], info["exit_plan"]
        fx, fy, fz = info["entrance"]
        here = self._ground_cell(ex, state_snap(state)) or block_cell(state.pos)
        route = info["exit_cells"]
        if info.get("walk_only_exit"):
            yield from self._walk_damaged_stair(ex, state, info, prepare=prepare)
            return
        if here == route[-1]:
            return
        mode = plan["mode"]
        if mode == BURY_MODE:
            return (yield from self._exit_bury(ex, state, info, prepare=prepare))
        if mode == "surface_box":
            yield from self._exit_box(ex, state, info, prepare=prepare)
            return
        opening = info.get("opening")
        armed = False
        mud_treads = info.get("mud_treads", ())
        if prepare:
            st = state.refresh_status(ex.client, max_age_s=0)
            locate = not opening and mode != "alcove"
            hostile, armed = _dawn_exit_threat(ex, st, locate=locate)
            if locate and hostile:
                route, mud_treads = self._safer_stair_exit(ex, state, info, st, hostile)
            if armed:
                yield from self._arm_dawn_exit(ex, state, st)
        if not opening:
            # Commit the actual route before digging so a new skill can resume it after interruption.
            state.set_sealed_shelter({**info, "exit_cells": route, "mud_treads": mud_treads,
                                      "opening": True, "dawn_exit": prepare, "exit_pick_blocked": False})
        elif info.get("exit_pick_blocked"):
            # Recompute from the next actual cut if the replacement pick also breaks.
            state.set_sealed_shelter({**info, "exit_pick_blocked": False})
        if mode == "alcove":
            c1_0, c1_1 = plan["seal_cells"]
            yield from self._dig_if_solid(ex, state, c1_1, dim=dim)
            yield from self._dig_if_solid(ex, state, c1_0, dim=dim)
            if prepare:
                yield from self._guard_surface_exit(ex, state, armed)
            yield from self._move_exit(ex, state, here, route[-1], dim=dim, surface=True, rng=0.5)
            return

        if here not in route:
            if not (yield from self._exit_first_stair(ex, state, plan, fx, fy, fz, route[0], dim=dim)):
                yield from self._walk_damaged_stair(ex, state, info, prepare=prepare, rebuild=route)
                return
        start = route.index(here) + 1 if here in route else 1
        for i in range(start, len(route)):
            x, y, z = route[i]
            guard_surface = prepare and i == len(route) - 1
            if guard_surface:
                armed = yield from self._guard_surface_exit(ex, state, armed)
            yield from self._dig_if_solid(ex, state, (x, y + 1, z), dim=dim)
            yield from self._dig_if_solid(ex, state, (x, y, z), dim=dim)
            if guard_surface:
                # If a hard block needed the pickaxe, restore the weapon before surfacing.
                armed = yield from self._guard_surface_exit(ex, state, armed)
            yield from self._move_exit(
                ex, state, route[i - 1], route[i], dim=dim, surface=i == len(route) - 1,
                armed=guard_surface and armed,
            )

    def _exit_first_stair(self, ex, state, plan, fx, fy, fz, first, *, dim):
        nx, step_y, nz = first
        stand_y = plan["stand_y"]
        yield from self._dig_if_solid(ex, state, plan["cap_cell"], dim=dim, first_stair=True)
        yield from self._dig_if_solid(ex, state, (nx, step_y + 1, nz), dim=dim, first_stair=True)
        yield from self._dig_if_solid(ex, state, first, dim=dim, first_stair=True)
        # 挖三填一还需打开 y 层，才能够到顶格且给第一跳留足净空。
        if plan["mode"] == "dig3_fill1":
            yield from self._clear_jump_headroom(ex, state, (fx, fy, fz), dim=dim)
            yield from self._clear_jump_headroom(ex, state, (nx, fy, nz), dim=dim)
        yield from self._clear_jump_headroom(ex, state, (fx, fy + 1, fz), dim=dim)
        yield from self._clear_jump_headroom(ex, state, (nx, fy + 1, nz), dim=dim)
        if not _is_solid_stable(_terrain_cell(
            ex.client, (nx, stand_y, nz), dimension=dim, force=True, reason="登出坑第一阶前鲜读承重",
        )):
            return False  # The seal is open; check whether the exposed lower treads still lead out.
        p1 = [nx + 0.5, float(step_y), nz + 0.5]
        if not (yield from self._try_shelter_move(ex, p1)) and not (
            yield from self._recover_first_stair(ex, state, (fx, stand_y, fz), p1)
        ):
            raise self._route_blocked("避难所第一阶", (first,))
        return True

    @staticmethod
    def _damaged_stair_edge(snap, here: Cell, target: Cell) -> bool:
        x, y, z = here
        tx, ty, tz = target
        return (
            abs(tx - x) + abs(tz - z) == 1 and ty - y in (0, 1)
            and _is_dry_landing(snap, here) and _is_dry_landing(snap, target)
            and (ty == y or _has_dry_clearance(snap.get((x, y + 2, z)), snap.get((tx, ty + 2, tz))))
        )

    def _walk_damaged_stair(self, ex, state, info, *, prepare, rebuild=()):
        dim = info["dim"]
        scope = state.world_scope()

        def grounded():
            st = self._settle(ex, state)
            if (st.get("ready") is False or state.world_scope() != scope or state_dim(state) != dim
                    or st.get("in_vehicle") or shelter_hazard(state, st)
                    or (cell := self._ground_cell(ex, st)) is None):
                raise Replan("受损避难阶梯复核时站位或安全状态已变")
            return cell

        here = grounded()
        route = info["exit_cells"]
        if rebuild:
            # Only reuse the old corridor and its original surface landing. No cuts or placements.
            columns = tuple(((x, y, z), (x, y - 1, z)) for x, y, z in rebuild[:-1]) + ((rebuild[-1],),)
            cells = (here, *chain.from_iterable(columns))
            snap = _terrain(ex.client, ((x, y + dy, z) for x, y, z in cells for dy in (-1, 0, 1, 2)),
                            dimension=dim, force=True, reason="首阶失去承重后重查原出口的低一格台阶")
            path = []
            current = here
            for candidates in columns:
                target = next((cell for cell in candidates if self._damaged_stair_edge(snap, current, cell)), None)
                if target is None:
                    card_hit("C-1201", "首阶失去承重且无核验可走路线，解除已打开避难所的优先派发")
                    raise self._route_blocked("受损避难阶梯", candidates)
                path.append(target)
                current = target
            route = tuple(path)
            state.set_sealed_shelter({
                **info, "exit_cells": route, "opening": True, "dawn_exit": prepare, "walk_only_exit": True,
                "mud_treads": tuple(cell for cell in info.get("mud_treads", ()) if cell not in rebuild)
                + _mud_treads(snap, route),
            })
            card_hit("C-1201", "首阶失去承重，改走鲜读验证的低阶路线")

        start = route.index(here) + 1 if here in route else 0
        for target in route[start:]:
            if prepare and target == route[-1]:
                yield from self._guard_surface_exit(ex, state, False)
                if grounded() != here:
                    raise Replan("受损避难阶梯起步位置已变")
            snap = _terrain(
                ex.client, (*_landing_cells(here), *_landing_cells(target),
                            (here[0], here[1] + 2, here[2]), (target[0], target[1] + 2, target[2])),
                dimension=dim, force=True, reason="走受损阶梯前复核双侧承重和起跳净空",
            )
            if not self._damaged_stair_edge(snap, here, target):
                raise self._route_blocked("受损避难阶梯", (target,))
            x, y, z = target
            yield from self._try_shelter_move(
                ex, [x + 0.5, float(y), z + 0.5], rng=0.25, timeout=4.0, stop_on=("hurt", "death"),
                phase="damaged_shelter_stair",
            )
            if grounded() != target:
                raise self._route_blocked("受损避难阶梯", (target,))
            here = target

    @staticmethod
    def _shelter_info(plan, snap, fx, fy, fz, dim):
        mode = plan["mode"]
        if mode == "alcove":
            route = ((fx, fy, fz),)
            exit_digs = ()
        elif mode == "surface_box":
            route, exit_digs = (plan["exit"],), ()
        else:
            dx, dz = plan["exit_dir"]
            route = _stair_route(fx, fy, fz, dx, dz, depth=fy - plan["stand_y"], exit_y=plan["exit_y"])
            nx, step_y, nz = route[0]
            exit_digs = (
                *((x, y + dy, z) for x, y, z in route for dy in (0, 1)),
                *((x, y, z) for x, z in ((fx, fz), (nx, nz)) for y in range(step_y + 2, fy + 2)),
            )
        stand = plan.get("inner_cell", (fx, plan["stand_y"], fz))
        return {
            "kind": mode, "dim": dim, "pos": list(stand),
            "mud_treads": _mud_treads(snap, (stand, *route)),
            "cap": list(plan["cap_cell"]), "entrance": (fx, fy, fz), "exit_plan": plan,
            "exit_cells": route,
            "exit_pick_uses": sum(_block_name(snap.get(cell)) in _HARD_DIG_BLOCKS for cell in exit_digs),
        }

    def _prepare_water_box(self, ex, state, base, dim, plan, pick_box_stock):
        pads, raised = plan["water_box_footings"], plan["water_box_raised"]
        card_hit("C-1042", "水上实底就地围盒：临时中心支撑" if raised else "水上实底就地围盒：补齐侧面承重")
        for cell in pads:
            item, materials = pick_box_stock()
            if item is None:
                raise Replan("水上围盒缺少侧面承重块")
            yield from self._place_cell(
                ex, state, item, cell, stand_cell=base, dim=dim, box_items=materials, water_footing=True,
            )
        placed = {}
        if raised:
            item, _ = pick_box_stock()
            if item is None:
                raise Replan("水上围盒缺少临时支撑块")
            self._cap_status(ex, state, base, dim)
            yield from pillar_up(ex, state, height=1, item=item)
            x, y, z = base
            high = (x, y + 1, z)
            self._cap_status(ex, state, high, dim)
            state.refresh_inventory(ex.client)
            for cell in raised:
                wall, materials = pick_box_stock()
                if wall is None:
                    raise Replan("水上围盒缺少侧壁方块")
                placed[cell] = yield from self._place_cell(
                    ex, state, wall, cell, stand_cell=high, dim=dim, box_items=materials,
                )
            fresh = _terrain(
                ex.client, (base, (x, y - 1, z)), dimension=dim, force=True, reason="拆水上围盒临时支撑前复核原地承重",
            )
            if _block_name(fresh[base]) != item or not _known_box_solid(fresh[x, y - 1, z]):
                raise Replan("水上围盒临时支撑或原平台已变化")
            yield from self._dig_at(ex, state, base, target_name=item, collect=False, dim=dim)
            self._cap_status(ex, state, base, dim)
        return placed

    def _build_box(self, ex: "Executor", state: "State", info, materials):
        dim, base = info["dim"], info["entrance"]
        plan = info["exit_plan"]
        x, y, z = base
        station_cells = {cell: kind for kind, cell in plan["wall_stations"].items()}
        bed_room = plan.get("bed_cells")
        st = self._cap_status(ex, state, base, dim)
        px, _, pz = feet_pos(st)
        if max(abs(px - (x + 0.5)), abs(pz - (z + 0.5))) > 0.18:
            yield from self._box_move(ex, state, base, dim)

        def check_bed_build(fresh=None):
            if fresh is None:
                fresh = self._cap_status(ex, state, base, dim)
            if not safe_for_night_work(state, fresh, clear_dist=10.0) or _dawn_reached(fresh):
                raise Replan("睡床围盒未完工，露天施工窗口已不安全")

        if plan.get("make_bed_table"):
            from .survival_camp import prepare_shelter_bed_table

            yield from prepare_shelter_bed_table(ex, state, check_safety=check_bed_build)
        reserve = None
        if plan.get("preserve_bed_planks"):
            from .survival import _PLANKS

            reserve = max(_PLANKS, key=state.count)

        soft_items = (frozenset(item for item in materials if _is_usable_cap(item, has_pick=False))
                      if best_pickaxe(state) is None else frozenset())
        exit_cell = plan["exit"]
        exit_y = exit_cell[1]
        # A roof brace above the opening is not part of the exit cut.
        exit_slots = {cell for cell in plan["order"] if cell[::2] == exit_cell[::2]
                      and min(y, exit_y) <= cell[1] <= max(y, exit_y) + 1}

        def pick_box_stock(candidates=materials, *, cell=None, keep_prop=None):
            def stock(item):
                return state.count(item) - 3 * (item == reserve) - (item == keep_prop)

            item = next((name for name in candidates if stock(name) > 0), None)
            if not exit_slots or not soft_items or item is None:
                return item, candidates
            soft = tuple(name for name in candidates if name in soft_items)
            hard = tuple(name for name in candidates if name not in soft_items)
            if not soft or not hard:
                return item, candidates
            if cell in exit_slots:
                candidates = soft + hard
            elif sum(max(0, stock(name)) for name in soft) <= len(exit_slots) and any(stock(name) > 0 for name in hard):
                # Keep scarce soft stock out of wall/roof/pad placements, including retries.
                candidates = hard
            else:
                return item, candidates
            preferred = next((name for name in candidates if stock(name) > 0), None)
            if preferred != item:
                card_hit("C-1171", "无镐围盒优先用软块封出口" if cell in exit_slots else "硬块补围盒，软块留给出口")
            return preferred, candidates

        placed = {}
        water_box = "water_box_footings" in plan
        if water_box:
            placed = yield from self._prepare_water_box(ex, state, base, dim, plan, pick_box_stock)
        if prop := plan.get("prop"):
            for cell in plan["before_prop"]:
                available = tuple(item for item in materials if state.count(item) > int(item == prop))
                wall, available = pick_box_stock(available, keep_prop=prop)
                if wall is None:
                    raise Replan("围盒缺少临时支柱的侧面支撑")
                placed[cell] = yield from self._place_cell(
                    ex, state, wall, cell, stand_cell=base, dim=dim, box_items=available,
                )
            outside = plan["exit"]
            prop_cell = (x, y + 1, z)
            yield from self._box_move(ex, state, outside, dim)
            yield from self._place_cell(ex, state, prop, prop_cell, stand_cell=outside, dim=dim, box_items=())
            roof_item, roof_items = pick_box_stock()
            if roof_item is None:
                raise Replan("围盒缺少封顶方块")
            roof = plan["cap_cell"]
            placed[roof] = yield from self._place_cell(
                ex, state, roof_item, roof, stand_cell=outside, dim=dim, box_items=roof_items,
            )
            st = self._cap_status(ex, state, outside, dim)
            before = state.count(prop)
            if not can_reach_block(ex, st, prop_cell):
                raise Replan("围盒临时支柱不可原地回收")
            yield from self._dig_at(ex, state, prop_cell, target_name=prop, collect=True, dim=dim)
            if state.count(prop) <= before:
                raise Replan("未回收围盒临时支柱")
            yield from self._box_move(ex, state, base, dim)

        build_guard = check_bed_build if bed_room else None
        closing_cell = plan["order"][-1] if (bed_room or water_box or plan.get("ice_box")) and plan["order"] else None

        def finish_box(item):
            # Register the confirmed exit before yielding the last placement to Safety.
            placed[closing_cell] = item
            self._record_built_box(ex, state, info, placed, station_cells)

        for cell in plan["order"]:
            on_placed = finish_box if cell == closing_cell else None
            if bed_room:
                if cell in station_cells:
                    if not state.count(station_cells[cell]):
                        raise Replan("睡床围盒缺少预留的嵌壁工作台")
                    placed[cell] = yield from self._place_cell(
                        ex, state, station_cells[cell], cell, stand_cell=base, dim=dim,
                        box_items=(), check_status=build_guard, on_placed=on_placed,
                    )
                    continue
                materials_now = tuple(item for item in materials if item != reserve or state.count(item) > 3)
            else:
                materials_now = materials
            item, materials_now = pick_box_stock(materials_now, cell=cell)
            exit_slots.discard(cell)
            if item is None:
                raise Replan("围盒剩余建材不足")
            station = station_cells.get(cell)
            optional = (
                station is not None and state.count(station)
                and self._can_place_cap(ex, self._cap_status(ex, state, base, dim), cell)
                and _block_name(point_block(ex.client, cell, force=True)) in AIR
            )
            placed[cell] = yield from self._place_cell(
                ex, state, station if optional else item, cell, stand_cell=base, dim=dim,
                box_items=materials_now, optional_station=optional, check_status=build_guard, on_placed=on_placed,
            )
        if closing_cell is None:
            self._record_built_box(ex, state, info, placed, station_cells)

    def _record_built_box(self, ex, state, info, placed, station_cells):
        dim, base, plan = info["dim"], info["entrance"], info["exit_plan"]
        bed_room = plan.get("bed_cells")
        shell = plan["seal_cells"] if bed_room else _box_shell(base)
        # The plan already checked these existing pieces as stable full blocks.
        # Here masking can confirm only that they still close the shell.
        natural_shell = set(shell) - placed.keys() - station_cells.keys()
        water_box = "water_box_footings" in plan
        ice_box = bool(plan.get("ice_box"))
        x, y, z = base
        floor_cells = ((x, y - 1, z),) if water_box or ice_box else ()
        if water_box:
            sx, sy, sz = plan["exit"]
            floor_cells += ((sx, sy - 1, sz),)
        snap = _terrain(
            ex.client, (*shell, *floor_cells), dimension=dim, force=True, reason="围盒完工整段验收墙顶",
            solid_only=natural_shell,
        )
        if (not all((_box_solid if cell in natural_shell else _known_box_solid)(snap[cell]) for cell in shell)
                or any(cell in shell and _block_name(snap.get(cell)) != item for cell, item in placed.items())):
            raise Replan("未确认围盒四壁与屋顶封闭")
        if floor_cells:
            st = self._cap_status(ex, state, base, dim)
            if shelter_hazard(state, st) or not all(
                _surface_footing(snap, cell, allow_ice=ice_box) for cell in floor_cells
            ):
                raise Replan("未确认水上围盒站位干燥、地板与出口承重")
            shell = (*shell, floor_cells[0])
        st = self._cap_status(ex, state, base, dim) if station_cells else None
        stations = {
            kind: cell for cell, kind in station_cells.items()
            if _block_name(snap.get(cell)) == kind and can_reach_block(ex, st, cell, cache=snap)
        }
        if stations:
            card_hit("C-243", "围盒非出口侧壁确认可用工位")
        # Alternate dawn exits may use other walls, but must never dismantle a workstation.
        removable = {cell: item for cell, item in placed.items() if item not in _BOX_STATIONS}
        state.set_sealed_shelter({
            **info, "entered_at": time.monotonic(), "work_stations": stations,
            "exit_plan": {**plan, "placed": removable, "seal_cells": shell},
        })
        if bed_room and station_cells and "crafting_table" not in stations:
            raise Replan("围盒完工后未确认壁内工作台可原地触达")
        if bed_room:
            card_hit("C-681", "三列睡床围盒的墙、顶、承重和室内工位已验收")
        if plan.get("expanded_surface_box"):
            card_hit("C-615", "无法开挖的干地用实体建材补齐四墙和顶盖，并保留可拆出口")

    def _build_pit_bed_room(self, ex, state, info, snap):
        from .survival_camp import prepare_shelter_bed_table

        dim, plan = info["dim"], info["exit_plan"]
        stand = tuple(info["pos"])
        table = plan["bed_table"]
        cut_table = table is not None and _block_name(snap[table]) != "crafting_table"

        def check_safety():
            fresh = self._cap_status(ex, state, stand, dim)
            if not safe_for_night_work(state, fresh, clear_dist=10.0) or _dawn_reached(fresh):
                raise Replan("封口内扩凿床位的安全窗已结束")
            return fresh

        check_safety()
        if plan["make_bed_table"]:
            yield from prepare_shelter_bed_table(ex, state, check_safety=check_safety)
        cuts = (*plan["bed_digs"], table) if cut_table else plan["bed_digs"]
        shell = plan["seal_cells"]
        cells = (*cuts, *shell, *(_box_neighbors(table) if cut_table else ()))
        fresh = _terrain(ex.client, cells, dimension=dim, force=True, reason="封顶后复核扩凿床位、承重及嵌台背墙")
        if any(not _known_box_solid(fresh[cell]) for cell in (*cuts, *shell)):
            return
        if cut_table and any(not _known_box_solid(fresh[cell]) for cell in _box_neighbors(table) if cell != stand):
            return
        if any(_block_name(fresh[cell]) != _block_name(snap[cell]) or
               not _can_dig_cell(fresh[cell], has_pick=False)[0] for cell in cuts):
            return
        for cell in cuts:
            st = check_safety()
            if not can_reach_block(ex, st, cell, reject_waterlogged=True):
                return
            yield from self._dig_at(ex, state, cell, target_name=_block_name(fresh[cell]), collect=False, dim=dim)
        if cut_table:
            yield from self._place_cell(ex, state, "crafting_table", table, stand_cell=stand, dim=dim, box_items=())
        st = check_safety()
        fresh = _terrain(ex.client, (*shell, *plan["bed_digs"]), dimension=dim, force=True,
                         reason="验收扩凿床位净空及完整封口")
        if (not all(_known_box_solid(fresh[cell]) for cell in shell)
                or not all(_block_name(fresh[cell]) in AIR for cell in plan["bed_digs"])
                or (table is not None and (_block_name(fresh[table]) != "crafting_table"
                                           or not can_reach_block(ex, st, table)))):
            return
        current = state.get_sealed_shelter()
        state.set_sealed_shelter({
            **current, "exit_plan": plan, "work_stations": {"crafting_table": table} if table else {},
        })
        card_hit("C-681", "挖三填一封顶后扩出两格床位，保留原安全阶梯")

    def _entry_status(self, ex, state, guard, *, relocation_only=False):
        st = self._settle(ex, state)
        scope, hp, hurt_at = guard
        if state.world_scope() != scope or state.hp < hp or state.last_hurt_at > hurt_at:
            raise Replan("避难所入场期间会话变化或受伤，交回安全层")
        reason = _shelter_precondition_reason(state, relocation_only=relocation_only)
        if reason or state.in_safe_mode or st.get("on_fire"):
            raise Replan(reason or "当前状态不宜继续挖洞避险")
        return st

    def _enter_fallback_site(self, ex, state, origin, site, *, dim, spawn, guard, shore=False):
        target, proposed = site
        fresh = self._entry_status(ex, state, guard)
        if self._ground_cell(ex, fresh) != origin or not is_night_shelter_window(fresh):
            raise Replan("避险预检后站位或时段已变")
        if target != origin:
            x, y, z = target
            yield from self._try_shelter_move(
                ex, [x + 0.5, float(y), z + 0.5], rng=0.15, timeout=_LANDING_MOVE_TIMEOUT_S,
                stop_on=("hurt", "death"), phase="shelter_relocate", allow_timeout_fallback=True,
            )
            if self._ground_cell(ex, self._entry_status(ex, state, guard)) == origin:
                return None
        state.refresh_inventory(ex.client)
        mode = proposed["mode"]
        snap = {}
        if mode == "natural_cover":
            plan = proposed if _natural_cover(ex, state, target, proposed["wall"], dim) else None
        elif mode == "sand_pillar":
            plan = _sand_pillar_plan(ex, state, target, dim, spawn)
        elif shore:
            plan, snap = _spawn_surface_plan(
                ex, state, target, dim=dim, spawn=spawn, deadline=time.monotonic() + _LANDING_BUDGET_S,
                prefer_pit=self.prefer_pit,
            )
        elif mode == "surface_box":
            snap = _terrain(
                ex.client, _box_probe_cells(target), dimension=dim, force=True,
                reason="移动至岩面候选后鲜读围盒及出口",
            )
            items, count = _pickless_box_stock(state)
            plan = _plan_pickless_box(snap, target, state, items, count, spawn=spawn) if count >= 4 else None
        else:
            plan, snap, _ = _probe_shelter(
                ex, state, target, dim=dim, has_pick=False, inv_caps=_count_cap_blocks(state),
                allow_vertical=True, spawn=spawn, failed_entries=(), fresh_landing=True, soft_landing=True,
                deadline=time.monotonic() + _LANDING_BUDGET_S, prefer_pit=self.prefer_pit,
            )
        fresh = self._entry_status(ex, state, guard)
        here = self._ground_cell(ex, fresh)
        x, y, z = target
        # 泥巴等软地的碰撞面略低于格顶，允许该地板的正常脚底高度。
        short_floor = _block_name(snap.get((x, y - 1, z))) in _SHORT_SOFT_FLOORS
        arrived = here == target or (short_floor and here == (x, y - 1, z)
                                     and _short_floor_tread(feet_pos(fresh), here) == target)
        if (plan is None or not arrived or not hostile_clear(fresh, _ROCK_HOSTILE_CLEARANCE)
                or not is_night_shelter_window(fresh)):
            raise Replan("移位后未确认站稳于安全且可用的避险格")
        if mode == "sand_pillar" and not _pillar_threat_clear(ex, fresh):
            raise Replan("沙柱站点 16 格内出现远程或可越柱敌怪")
        return fresh, target, plan, snap

    def _relocate_from_rock(self, ex, state, st, origin, *, dim, spawn):
        guard = state.world_scope(), state.hp, state.last_hurt_at
        pos = feet_pos(st)
        site = _rock_fallback_site(
            ex, state, origin, pos, dim=dim, spawn=spawn,
            deadline=time.monotonic() + _LANDING_BUDGET_S, prefer_pit=self.prefer_pit,
        )
        if site is None:
            return None
        result = yield from self._enter_fallback_site(ex, state, origin, site, dim=dim, spawn=spawn, guard=guard)
        if result is not None:
            state._night_shelter_rock_miss = None
            target, plan = site
            if plan["mode"] == "natural_cover":
                card_hit("C-355", "无镐岩面采用经落地复检的天然岩壁遮挡")
            elif plan["mode"] == "surface_box":
                card_hit("C-286", "无镐岩面移至邻格建立可徒手拆离的围盒")
            elif _landing_distance_sq(target, pos) > 12 ** 2 or abs(origin[1] - target[1]) > 1:
                card_hit("C-355", "无镐岩面采用经落地复检的扩距软土避难方案")
            else:
                card_hit("C-286", "无镐岩面移至十二格内可下挖的干燥软地")
        return result

    def _relocate_spawn_soil(self, ex, state, origin, *, dim, spawn):
        """Precheck a dry three-step corridor, including one-block terrain changes."""
        x, y, z = origin
        arms = [[(x + n * dx, z + n * dz) for n in range(1, 4)] for dx, dz in _CARDINAL_DIRS]
        deadline = time.monotonic() + _LANDING_BUDGET_S
        columns = {(x, z), *(column for arm in arms for column in arm)}
        terrain = _terrain(ex.client, ((cx, cy, cz) for cx, cz in sorted(columns)
                                      for cy in range(y - 4, y + 5)),
                           dimension=dim, force=True, reason="出生圈短移核验一格高差和干燥走廊")
        sites = []
        for arm in arms:
            heights = {y}
            px, pz = x, z
            for n, (cx, cz) in enumerate(arm, 1):
                heights = {
                    ny for py in heights for ny in (py, py - 1, py + 1)
                    if ny >= 50 and _is_solid_stable(terrain.get((cx, ny - 1, cz)))
                    and _has_dry_clearance(terrain.get((cx, ny, cz)), terrain.get((cx, ny + 1, cz)))
                    and (ny == py or _box_replaceable(terrain.get(
                        (px, ny + 1, pz) if ny > py else (cx, py + 1, cz)
                    )))
                }
                if not heights:
                    break
                for ny in sorted(heights):
                    cell = (cx, ny, cz)
                    if not _in_spawn_column(cell, spawn) and not any(
                        is_protected_cell((cx, ny + dy, cz)) for dy in (0, 1)
                    ):
                        sites.append((not _landing_outside_protection(cell, spawn), n, abs(ny - y), cell))
                px, pz = cx, cz

        def probe(cell, until):
            return _probe_shelter(
                ex, state, cell, dim=dim, has_pick=best_pickaxe(state) is not None,
                inv_caps=_count_cap_blocks(state), allow_vertical=_landing_outside_protection(cell, spawn),
                spawn=spawn, failed_entries=(), fresh_landing=True, deadline=until, prefer_soil=True,
            )[:2]

        guard = state.world_scope(), state.hp, state.last_hurt_at
        epoch = ex._preempt_epoch
        attempts = 0
        for _, _, _, cell in sorted(sites):
            if time.monotonic() >= deadline or attempts >= _ENTRY_MOVE_FAILURE_LIMIT:
                break
            plan, _ = probe(cell, deadline)
            if plan is None:
                continue
            st = self._entry_status(ex, state, guard, relocation_only=True)
            if (ex._preempt_epoch != epoch or self._ground_cell(ex, st) != origin
                    or not is_night_shelter_window(st)):
                raise Replan("出生圈短移前站位、时段或控制权已变化")
            cx, cy, cz = cell
            attempts += 1
            moved = yield from self._try_shelter_move(
                ex, [cx + 0.5, float(cy), cz + 0.5], rng=0.15, timeout=_LANDING_MOVE_TIMEOUT_S,
                stop_on=("hurt", "death"), phase="shelter_spawn_soil",
            )
            st = self._entry_status(ex, state, guard, relocation_only=not moved)
            if not moved and self._ground_cell(ex, st) == origin:
                continue
            if ex._preempt_epoch != epoch or self._ground_cell(ex, st) != cell or not is_night_shelter_window(st):
                raise Replan("出生圈短移后未确认预检落脚格")
            state.refresh_inventory(ex.client)
            plan, snap = probe(cell, time.monotonic() + _LANDING_BUDGET_S)
            st = self._entry_status(ex, state, guard)
            if (plan is None or ex._preempt_epoch != epoch or self._ground_cell(ex, st) != cell
                    or not is_night_shelter_window(st)):
                raise Replan("出生圈短移后站位或避难预检已失效")
            return st, plan, snap
        return None

    def _relocate_from_spawn(self, ex, state, st, origin, *, dim, spawn, bare_sand):
        guard = state.world_scope(), state.hp, state.last_hurt_at
        deadline = time.monotonic() + _LANDING_BUDGET_S
        sites = (origin, *_flat_surface_sites(ex, state, origin, dim, _SPAWN_SURFACE_RADIUS))
        eligible = [cell for cell in sites if _spawn_xz_dist(cell[0], cell[2], spawn) >= _SPAWN_PIT_RADIUS]
        rejected = 0
        for outside in (True, False):
            group = [cell for cell in eligible if _landing_outside_protection(cell, spawn) == outside]
            for cell in group[:8]:
                if rejected >= _ENTRY_MOVE_FAILURE_LIMIT or time.monotonic() >= deadline:
                    break
                plan, _ = _spawn_surface_plan(
                    ex, state, cell, dim=dim, spawn=spawn, deadline=deadline, prefer_pit=self.prefer_pit,
                )
                if plan is None:
                    continue
                result = yield from self._enter_fallback_site(
                    ex, state, origin, (cell, plan), dim=dim, spawn=spawn, guard=guard, shore=True,
                )
                if result is not None:
                    card_hit("C-355", "出生圈横撤无解，采用已复检的岛内干地避险方案")
                    return result
                rejected += 1
        if not bare_sand:
            return None
        soft = _rock_fallback_site(
            ex, state, origin, feet_pos(st), dim=dim, spawn=spawn, shore=True,
            deadline=time.monotonic() + _LANDING_BUDGET_S, prefer_pit=self.prefer_pit,
        )
        if soft is not None:
            result = yield from self._enter_fallback_site(ex, state, origin, soft, dim=dim, spawn=spawn, guard=guard)
            if result is not None:
                card_hit("C-355", "沙洲经连续干路抵达软土高地并复检封口方案")
                return result
        if not _pillar_threat_clear(ex, self._entry_status(ex, state, guard)):
            return None
        for cell in eligible:
            if _landing_distance_sq(cell, feet_pos(st)) <= 4 ** 2:
                if (plan := _sand_pillar_plan(ex, state, cell, dim, spawn)) is not None:
                    return (yield from self._enter_fallback_site(
                        ex, state, origin, (cell, plan), dim=dim, spawn=spawn, guard=guard,
                    ))
        return None

    def _record_rock_miss(self, ex, state, origin, dim, caps):
        misses = _near_rock_miss(state, origin, caps) + 1
        state._night_shelter_rock_miss = (state.world_scope(), origin, _rock_miss_stock(state, caps),
                                         time.monotonic() + _ROCK_SITE_COOLDOWN_S, misses)
        if misses < 2:
            return
        card_hit("C-355", "同一无镐岩面区域两次避险无解，暂停重派 75 秒")
        guard = state.world_scope(), state.hp, state.last_hurt_at
        st = self._entry_status(ex, state, guard)
        if self._ground_cell(ex, st) == origin and hostile_clear(st, 12.0):
            sites = tuple(_flat_surface_sites(ex, state, origin, dim, 2))
            if sites:
                x, y, z = sites[-1]
                yield from self._try_shelter_move(
                    ex, [x + 0.5, float(y), z + 0.5], rng=0.15, timeout=3.0,
                    stop_on=("hurt", "death"), phase="shelter_rock_backoff", allow_timeout_fallback=True,
                )
                if self._ground_cell(ex, self._entry_status(ex, state, guard)) == (x, y, z):
                    card_hit("C-355", "岩面避险冷却开始，短移至已确认实底的干地")
        raise Replan("同一无镐岩面区域两次避险预检无解，暂缓重复选址")

    def _relocate_to_solid_ground(self, ex, state, st, origin, *, dim, spawn, observe_landings, canopy_miss,
                                  from_station=False):
        guard = state.world_scope(), state.hp, state.last_hurt_at
        epoch = ex._preempt_epoch
        deadline = time.monotonic() + _LANDING_BUDGET_S
        pos = feet_pos(st)
        safe_drop = _safe_direct_drop(guard[1])

        def candidate_groups():
            if from_station:
                x, y, z = origin
                # Point-observed near terrain is useful even when the broad exposed-block scan has no hit.
                yield {
                    (x + dx, fy, z + dz) for dx in range(-2, 3) for dz in range(-2, 3)
                    if 0 < dx * dx + dz * dz <= 4 for fy in (y, y - 1)
                }, True
            if time.monotonic() < deadline:
                nearby = set()
                excluded_drop = False
                for cell in observe_landings():
                    # Widen the canopy search without restarting its budget for nearby candidates.
                    if (not origin[1] - _LANDING_MAX_DESCENT <= cell[1] <= origin[1] + 1
                            or _landing_distance_sq(cell, pos) > _SOLID_LANDING_RADIUS ** 2
                            or (canopy_miss and _landing_in_range(cell, origin, pos, _LANDING_MAX_DESCENT))):
                        continue
                    if origin[1] - cell[1] > safe_drop:
                        excluded_drop = True
                    else:
                        nearby.add(cell)
                if excluded_drop:
                    card_hit("C-903", f"实心地直走排除落差超过 {safe_drop} 格的候选")
                yield nearby, False

        def observed_sites():
            for candidates, station_step in candidate_groups():
                nearby = sorted(
                    _safe_relocation_landings(
                        ex, candidates, origin, spawn, scan_radius=3 if station_step else _SOLID_LANDING_SCAN_RADIUS,
                    ),
                    key=lambda cell: (_landing_distance_sq(cell, pos), abs(cell[1] - pos[1]), cell),
                )
                if not nearby or time.monotonic() >= deadline:
                    continue
                read = _terrain_reader(ex.client, (c for cell in nearby for c in _solid_landing_cells(cell)),
                                       dimension=dim, reason="扫查夜间移位候选的干燥地基")
                for i in range(0, len(nearby), 8):
                    if time.monotonic() >= deadline:
                        return
                    batch = nearby[i:i + 8]
                    observed = read(c for cell in batch for c in _solid_landing_cells(cell))
                    for target in batch:
                        yield target, observed, station_step

        def check_stance(expected: Cell):
            fresh = self._entry_status(ex, state, guard)
            if (ex._preempt_epoch != epoch or self._ground_cell(ex, fresh) != expected
                    or not is_night_shelter_window(fresh)):
                raise Replan("实心地移位期间站位、避险时段或控制权已变")
            return fresh

        def probe(target: Cell, observed=None):
            has_pick = best_pickaxe(state) is not None
            plan, snap, _ = _probe_shelter(
                ex, state, target, dim=dim, has_pick=has_pick, inv_caps=_count_cap_blocks(state),
                allow_vertical=True, spawn=spawn, failed_entries=(), fresh_landing=True,
                landing_snapshot=observed, deadline=deadline, prefer_pit=self.prefer_pit,
            )
            if (plan is None or any(not _block_name(blk) for blk in snap.values())
                    or _low_coastal_site(snap, target)
                    or not _is_solid_excavation_site(snap, target, has_pick=has_pick)):
                return None, snap
            return plan, snap

        has_pick = best_pickaxe(state) is not None
        for target, observed, station_step in observed_sites():
            if (not _is_solid_excavation_site(observed, target, has_pick=has_pick)
                    or probe(target, observed)[0] is None):
                continue
            fresh = _terrain(ex.client, _solid_landing_cells(target), dimension=dim, force=True,
                             reason="实心地移位前鲜读承重和净空")
            if not _is_solid_excavation_site(fresh, target, has_pick=has_pick):
                continue
            if station_step and not _dry_shore_route(ex, state, origin, target, dim):
                continue
            current = check_stance(origin)
            if station_step:
                _guard_shelter_excavation(state, current)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            x, y, z = target
            if station_step:
                card_hit("C-617", "脚下工作站不可挖，短移至近邻已预检的干燥土石柱")
            else:
                card_hit("C-684", "原站位不能封洞，定向移至最近通过预检的实心地")
            if _block_name(fresh.get((x, y - 1, z))) == "snow_block":
                card_hit("C-959", "移向已通过避难方案预检的雪块地基")
            if not (yield from self._try_shelter_move(
                ex, [x + 0.5, float(y), z + 0.5], rng=0.4, timeout=min(_LANDING_MOVE_TIMEOUT_S, remaining),
                stop_on=("hurt", "death"), phase="shelter_solid_relocate", allow_timeout_fallback=True,
            )):
                card_hit("C-1554", "实心地移位寻路受阻，换下一个候选而不是放弃避险")
                continue
            check_stance(target)
            state.refresh_inventory(ex.client)
            plan, snap = probe(target)
            st = check_stance(target)
            if plan is None or not hostile_clear(st, _ROCK_HOSTILE_CLEARANCE):
                raise Replan("实心地移位后未确认干燥且安全的避难方案")
            return st, plan, snap
        return None

    def _relocate_from_coast(self, ex, state, st, origin, *, dim, spawn):
        guard = state.world_scope(), state.hp, state.last_hurt_at
        deadline = time.monotonic() + _LANDING_BUDGET_S
        pos = feet_pos(st)
        cells = set(_observed_landing_cells(ex, _COASTAL_RADIUS, limit=500))

        def check_stance():
            fresh = self._entry_status(ex, state, guard)
            if not is_night_shelter_window(fresh):
                raise Replan("临水避险移位期间避险窗口已结束")
            return fresh

        incomplete = False

        def probe(cell, observed=None):
            nonlocal incomplete
            plan, snap, _ = _probe_shelter(
                ex, state, cell, dim=dim, has_pick=best_pickaxe(state) is not None,
                inv_caps=_count_cap_blocks(state), allow_vertical=True, spawn=spawn,
                failed_entries=(), fresh_landing=True, landing_snapshot=observed, deadline=deadline,
                prefer_pit=self.prefer_pit,
            )
            unknown = any(not _block_name(blk) for blk in snap.values())
            incomplete |= unknown
            if plan is None or unknown or _low_coastal_site(snap, cell) or time.monotonic() >= deadline:
                return None, snap
            return plan, snap

        nearby = sorted(
            _safe_relocation_landings(ex, cells, origin, spawn, scan_radius=_COASTAL_RADIUS),
            key=lambda cell: (cell[1] <= 63, _landing_distance_sq(cell, pos) + (cell[1] - pos[1]) ** 2, cell),
        )[:24]
        failed: list[Cell] = []
        for i in range(0, len(nearby), 8):
            if time.monotonic() >= deadline:
                break
            batch = nearby[i:i + 8]
            observed = _terrain(ex.client, [p for c in batch for p in _landing_cells(c)],
                                dimension=dim, force=True, reason="临水移位前整批筛查干地")
            for target in batch:
                if probe(target, observed)[0] is None:
                    continue
                if self._ground_cell(ex, check_stance()) != origin:
                    raise Replan("临水避险预检后已离开原站位")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                x, y, z = target
                card_hit("C-389", "临水禁挖后改向已通过避难预检的干地")
                yield from self._try_shelter_move(
                    ex, [x + 0.5, float(y), z + 0.5], rng=0.4, timeout=min(_LANDING_MOVE_TIMEOUT_S, remaining),
                    stop_on=("hurt", "death"), phase="shelter_coast_relocate", allow_timeout_fallback=True,
                )
                here = self._ground_cell(ex, check_stance())
                if here == target:
                    state.refresh_inventory(ex.client)
                    plan, snap = probe(target)
                    fresh = check_stance()
                    if (plan is None or self._ground_cell(ex, fresh) != target
                            or not hostile_clear(fresh, _ROCK_HOSTILE_CLEARANCE)):
                        raise Replan("临水避险移位后未确认站稳于安全且可建造的目标格")
                    return fresh, plan, snap
                if here != origin:
                    raise Replan("临水避险移位未站稳于目标格")
                failed.append(target)
                if len(failed) >= _ENTRY_MOVE_FAILURE_LIMIT:
                    raise self._route_blocked("临水避难所移位", failed)
        if failed:
            raise self._route_blocked("临水避难所移位", failed)
        if incomplete or time.monotonic() >= deadline:
            raise Replan("临水避险选址未完成干地及避难方案预检")
        return None

    def _recover_first_cap(self, ex, state, origin, dug_name, *, dim, guard):
        x, y, z = origin
        pit = (x, y - 1, z)
        alias = _CAP_DROP_ALIASES.get(dug_name)
        expected = (dug_name, alias)
        has_pick = best_pickaxe(state) is not None
        retries = _FIRST_CAP_SYNC_RETRIES if (
            dug_name in _GUARANTEED_CAP_DROPS and _is_usable_cap(alias or dug_name, has_pick=has_pick)
        ) else 0
        for attempt in range(retries + 1):
            st = self._entry_status(ex, state, guard)
            if self._ground_cell(ex, st) not in (origin, pit):
                raise Replan("首格下挖后未站稳在浅坑附近")
            if attempt:
                refresh_inventory(ex, state)
                if _pick_cap_block(state) is not None:
                    break
            if not (is_night_shelter_window(st) and hostile_clear(st, _ROCK_HOSTILE_CLEARANCE + _FIRST_CAP_PICKUP_RADIUS)):
                break
            pos = feet_pos(st)
            drops = ex.client.get_entities(radius=_FIRST_CAP_PICKUP_RADIUS, types=("item",))
            for drop in drops.get("entities") or ():
                target = _entity_position(drop)
                if target is None or type(drop.get("id")) is not int or math.dist(pos, target) > _FIRST_CAP_PICKUP_RADIUS:
                    continue
                cell = block_cell(target)
                item = _drop_name(drop)
                if (cell[1] not in (y - 1, y) or is_protected_cell(cell) or item not in expected
                        or not _is_usable_cap(item, has_pick=has_pick)):
                    continue
                # The observed target passed the 2.5-block check; the helper takes an integer budget.
                # Entity movement uses the Client's hurt/death stops (§4).
                gained = yield from collect_drops(
                    ex, state, item, radius=math.ceil(_FIRST_CAP_PICKUP_RADIUS), max_targets=1, observed=(drop,),
                )
                if gained > 0:
                    card_hit("C-286", "浅坑近场主动捡回首格封顶块")
                break
            else:
                if attempt < retries:
                    if attempt == 0:
                        card_hit("C-450", "首格掉落尚不可拾取，短等后复查背包与近场实体")
                    time.sleep(_FIRST_CAP_SYNC_INTERVAL_S)
                    continue
            break  # One pickup movement at most; only observations are retried.

        if _pick_cap_block(state) is None:
            refresh_inventory(ex, state)
        st = self._entry_status(ex, state, guard)
        if _pick_cap_block(state) is None:
            return False
        if self._ground_cell(ex, st) != pit:
            cells = _landing_cells(pit)
            snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="拾封口块后复核浅坑退路")
            if not (_is_solid_stable(snap.get(cells[0])) and all(
                is_clear_space(snap.get(c)) and not _is_waterlogged(snap.get(c)) for c in cells[1:]
            )):
                raise Replan("拾取封顶块后浅坑已不能安全返回")
            yield from self._move_to_surface(ex, pit)
            if self._ground_cell(ex, self._entry_status(ex, state, guard)) != pit:
                raise Replan("拾取封顶块后未站稳在原浅坑，停止加深")
        return True

    def _recover_second_cap(self, ex, state, info, snap, *, guard):
        """Try the already planned second cut, without committing to the third without a cap."""
        plan, origin, dim = info["exit_plan"], info["entrance"], info["dim"]
        x, y, z = cell = plan["dig_cells"][1]
        pit, floor = (x, y + 1, z), (x, y - 1, z)
        walls = tuple((x + dx, wy, z + dz) for dx, dz in _CARDINAL_DIRS for wy in (y, y + 1))
        observed = _terrain(
            ex.client, (cell, floor, *walls), dimension=dim, force=True,
            reason="补封口料前鲜读第二格、周壁及地板",
        )
        blk = observed[cell]
        has_pick = best_pickaxe(state) is not None
        diggable, needs_pick = _can_dig_cell(blk, has_pick=has_pick)
        drop = _block_name(blk)
        shallow = plan["mode"] == "dig2_anchor_fill1"
        place_anchor = shallow and plan["anchor_cell"] is not None
        st = self._entry_status(ex, state, guard)
        if not (
            self._ground_cell(ex, st) == pit and is_night_shelter_window(st) and not is_protected_cell(cell)
            and diggable and _guaranteed_cap_drop(blk, has_pick=has_pick)
            and _is_usable_cap(_CAP_DROP_ALIASES.get(drop, drop), has_pick=has_pick)
            and all(_known_box_solid(observed[pos]) for pos in (floor, *walls))
            and (shallow or _can_dig_cell(observed[floor], has_pick=has_pick)[0])
            and can_reach_block(ex, st, cell, cache=observed, reject_waterlogged=True)
        ):
            yield from self._leave_shallow_pit(ex, state, origin, dim=dim)
            raise Replan("首格未取得封顶块，第二格未通过安全取料检查，停止加深")

        def before_dig():
            if needs_pick:
                st = self._entry_status(ex, state, guard)
                if self._ground_cell(ex, st) != pit or not is_night_shelter_window(st):
                    raise Replan("第二格挖掘前站位或时段已变，停止加深")
            card_hit("C-479", "首格未拾到封顶块，复核干燥实底后下挖第二格取料")

        yield from self._dig_at(ex, state, cell, target_name=drop, collect=True, dim=dim,
                                require_pick=needs_pick, before_dig=before_dig)
        snap[floor] = observed[floor]

        def check_stance():
            if self._ground_cell(ex, self._entry_status(ex, state, guard)) != cell:
                raise Replan("第二格下挖后未站稳于预定格，停止挖放")

        check_stance()
        if place_anchor:
            # 浅坑的头部占据 y-1；只在 y 层已有真实贴面时才能省掉人工锚点。
            cap = plan["cap_cell"]
            refs = tuple(pos for pos in _box_neighbors(cap) if pos != pit)
            supports = _terrain(ex.client, refs, dimension=dim, force=True,
                                reason="下到第二格后整批确认可作封顶锚点的贴面")
            place_anchor = not any(_known_box_solid(supports[pos]) for pos in refs)
            if not place_anchor:
                card_hit("C-479", "浅坑封顶格已有实体贴面，无需另放锚点")
        required = 2 if place_anchor else 1
        for _ in range(_FIRST_CAP_SYNC_RETRIES):
            if _count_cap_blocks(state) >= required:
                return place_anchor
            time.sleep(_FIRST_CAP_SYNC_INTERVAL_S)
            check_stance()
            refresh_inventory(ex, state)

        if _count_cap_blocks(state) < required:
            for planks in _ingredient_items("#planks"):
                recipe = RECIPES[planks]
                if recipe.output != 4 or not any(
                    state.count(log) for log in _ingredient_items(recipe.ingredients[0][0])
                ):
                    continue

                def craft_guard():
                    check_stance()
                    card_hit("C-479", "第二格取料仍不足，原地用一根原木合四块封顶木板")

                yield from craft_recipe(
                    ex, state, planks, goal_qty=state.count(planks) + recipe.output,
                    empty_retries=0, allow_slot_clear=False, check_request=craft_guard,
                )
                check_stance()
                break
            if _count_cap_blocks(state) < required:
                # 出口已经过竖坑预检；走原阶梯，但不登记一个未封顶的避难所。
                yield from self._exit_shelter(ex, state, {**info, "opening": True}, prepare=False)
                raise Replan("第二格下挖后封顶材料仍不足，已沿预检阶梯退出")
        return place_anchor

    def _leave_shallow_pit(self, ex: "Executor", state: "State", origin: tuple[int, int, int], *, dim: str):
        fx, fy, fz = origin
        st = self._settle(ex, state)
        if _shelter_precondition_reason(state) or self._ground_cell(ex, st) not in (origin, (fx, fy - 1, fz)):
            return  # 不在预期位置或已遇险，交主循环重新选择避险动作。
        target = _safe_surface_target(ex, state, origin, dim=dim)
        if target is None:
            raise EnvBlocked(
                "首格下挖后无非重力封顶方块，且无可安全移至的邻格，停止加深",
                missing_predicate="safe_night_shelter_site",
                searched_volume="浅坑四向地表邻格",
                wake_on="cell_or_inventory_changed",
            )
        yield from self._move_to_surface(ex, target)

    def _build_sand_pillar(self, ex, state, base, plan, *, dim, guard):
        x, y, z = base
        item = plan["item"]
        spawn = memo_for(state).get_spawn(dimension=dim)
        for source in plan["sources"]:
            if state.count(item) >= _SAND_PILLAR_HEIGHT:
                break
            st = self._entry_status(ex, state, guard)
            sx, sy, sz = source
            cells = (*_surface_cells(base), *_surface_cells(source), (sx, sy + 2, sz), *_sand_source_sides(source))
            snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="逐次取沙前鲜读站位和取料侧邻")
            if (self._ground_cell(ex, st) != base or not _pillar_threat_clear(ex, st)
                    or not _dry_surface(snap, base) or not _sand_source_ok(snap, source, item, spawn)
                    or not can_reach_block(ex, st, source, cache=snap, reject_waterlogged=True)):
                raise Replan("沙洲取料条件已变，停止开挖")
            yield from self._dig_at(ex, state, source, target_name=item, collect=True, dim=dim)
            here = self._ground_cell(ex, self._entry_status(ex, state, guard))
            if here != base:
                if here != source or not _dry_shore_route(ex, state, here, base, dim):
                    raise Replan("捡沙后没有已确认的近场原路退回")
                yield from self._box_move(ex, state, base, dim)

        st = self._entry_status(ex, state, guard)
        replanned = _sand_pillar_plan(ex, state, base, dim, spawn)
        if (self._ground_cell(ex, st) != base or state.count(item) < _SAND_PILLAR_HEIGHT
                or replanned is None or not _pillar_threat_clear(ex, st)):
            raise Replan("未确认沙柱材料、站位或退路")
        plan["exit"] = replanned["exit"]
        px, _, pz = feet_pos(st)
        if max(abs(px - x - 0.5), abs(pz - z - 0.5)) > 0.18:
            yield from self._box_move(ex, state, base, dim)
            st = self._entry_status(ex, state, guard)
        old_jump, old_sneak = bool(st.get("jumping")), bool(st.get("sneaking"))
        try:
            ex.posture(jump=True)
            for dy in range(_SAND_PILLAR_HEIGHT):
                target, support = (x, y + dy, z), (x, y + dy - 1, z)
                for attempt in range(2):
                    st = state.refresh_status(ex.client, max_age_s=0)
                    if (state.world_scope() != guard[0] or state.hp < guard[1] or state.last_hurt_at > guard[2]
                            or st.get("ready") is False or st.get("alive") is False or shelter_hazard(state, st)
                            or block_cell(feet_pos(st))[::2] != base[::2]
                            or feet_pos(st)[1] < target[1] - 0.1 or not _pillar_threat_clear(ex, st)):
                        raise Replan("沙柱搭建时站位、敌情或会话变化")
                    snap = _terrain(
                        ex.client, (*_surface_cells(base), support, *((x, target[1] + n, z) for n in range(4))),
                        dimension=dim, force=True, reason="逐次垫沙前核验地板、承重和净空",
                    )
                    if (is_protected_cell(target) or not _surface_footing(snap, (x, y - 1, z))
                            or any(_block_name(snap.get((x, target[1] + n, z))) not in AIR for n in range(4))
                            or _block_name(snap.get(support)) != item
                            or not can_reach_block(ex, st, support, reach=PLACE_REACH, cache=snap)):
                        raise Replan("沙柱只能在有支撑的脚下净空搭建")
                    try:
                        receipt = ex.place(item, pos=list(target), stop_on=("hurt", "death"))
                    except Replan as exc:
                        if attempt or failure(exc)[0] != "blocked_by_self":
                            raise
                        yield rec("place", error_code="blocked_by_self", item=item, pos=list(target), phase="sand_pillar")
                        time.sleep(0.15)
                        continue
                    yield rec("place", receipt, item=item, pos=list(target), phase="sand_pillar")
                    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                        raise Replan("沙柱搭建被中断") from ApiError("interrupted", extra=receipt)
                    break
        finally:
            try:
                latest = state.refresh_status(ex.client, max_age_s=0)
                if latest.get("ready") and latest.get("alive") and state.world_scope() == guard[0]:
                    ex.posture(jump=old_jump, sneak=old_sneak)
            except (ApiError, Replan):
                pass  # Safety/session recovery owns posture after losing control.
        top = x, y + _SAND_PILLAR_HEIGHT, z
        if (self._ground_cell(ex, self._entry_status(ex, state, guard)) != top
                or _block_name(point_block(ex.client, (x, top[1] - 1, z), force=True)) != item):
            raise Replan("未确认沙柱顶站稳")
        card_hit("C-355", "三块沙仅在脚下搭成避险柱，站稳且保留干燥退路")
        return top

    def _wait_exposed(self, ex, state, base, plan, *, dim, wait_s):
        scope, hp, hurt_at = guard = state.world_scope(), state.hp, state.last_hurt_at
        pillar = plan["mode"] == "sand_pillar"
        stand = (yield from self._build_sand_pillar(ex, state, base, plan, dim=dim, guard=guard)) if pillar else base
        deadline = time.monotonic() + wait_s
        while True:
            st = state.refresh_status(ex.client, max_age_s=0)
            if (self._ground_cell(ex, st) != stand or not st.get("ready") or state.world_scope() != scope
                    or state.hp < hp or state.last_hurt_at > hurt_at or shelter_hazard(state, st)
                    or (not pillar and not hostile_clear(st, _ROCK_HOSTILE_CLEARANCE))
                    or (pillar and not _pillar_threat_clear(ex, st))):
                raise Replan("露天避险条件已变化，交回安全层")
            if _dawn_reached(st) and (not pillar or hostile_clear(st, _ROCK_HOSTILE_CLEARANCE)):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Replan("露天避险已到等待上限")
            time.sleep(min(self.args["poll_interval_s"], remaining))
            yield rec("shelter_wait", {"mode": plan["mode"], "tod": st.get("time_of_day"), "hp": state.hp})
        if pillar:
            target = plan["exit"]
            above = _pillar_exit_cells(target)
            snap = _terrain(
                ex.client, [*_surface_cells(target), *above], dimension=dim, force=True,
                reason="破晓整段复核沙柱下降落点",
            )
            if not _dry_surface(snap, target) or not all(_box_replaceable(snap.get(c)) for c in above):
                raise Replan("破晓时沙柱退路已失效，不盲跳")
            yield from self._move_to_surface(ex, target)
            if self._ground_cell(ex, self._entry_status(ex, state, guard)) != target:
                raise Replan("未确认从沙柱降至干地")
        self._completed_safely = True

    def _finish_mine_refuge(self, ex, state):
        st = state_snap(state)
        if (info := shelter_at_stance(state, st)) is not None and info.get("kind") == "mine":
            yield from self._finish_mine_shelter(ex, state, st, info)
        else:
            yield from self._wait_mine_refuge(ex, state)

    def _wait_mine_refuge(self, ex, state, *, sealed=None):
        from .mine_shelter import check_mine_seals, mine_work_scope

        # A safe miner can continue on the existing night work path. Without
        # tools or with low HP, stay covered rather than immediately returning up.
        deadline = time.monotonic() + self.args["max_wait_s"]
        hungry_until = None
        scope = state.world_scope()
        landing = sealed["pos"] if sealed else self._ground_cell(ex, state_snap(state))
        cooldowns = _shelter_food_cooldowns.setdefault(state, {})
        while True:
            st = state.refresh_status(ex.client, max_age_s=0)
            unsafe = (state.world_scope() != scope or not st.get("ready") or not st.get("alive")
                      or landing is None or self._ground_cell(ex, st) != landing or shelter_hazard(state, st))
            if sealed is not None and shelter_at_stance(state, st) is not None:
                if should_open_shelter(state, st) or not check_mine_seals(ex, state, sealed):
                    return True
            close_hostile = not hostile_clear(st, _MINE_REFUGE_HOSTILE_RADIUS)
            isolated = not unsafe and close_hostile and _mine_refuge_hostiles_isolated(
                ex.client, state, st, landing, sealed=sealed,
            )
            if not isolated:
                if not unsafe and close_hostile and sealed is not None:
                    self._refuge_wait_scope = mine_work_scope(NightShelter.goal, sealed)
                    card_hit("C-1169", "矿梯近敌隔离未确认，暂停同址重派并交安全层复核")
                    raise EnvBlocked("矿梯封口仍在，但未确认近敌被隔开", missing_predicate="mine_refuge_cover",
                                     searched_volume=f"矿梯落脚点及 {_MINE_REFUGE_HOSTILE_RADIUS} 格内敌怪",
                                     wake_on="cooldown", retry_after_s=_MINE_REFUGE_RECHECK_S)
                _guard_shelter_excavation(state, st)
                if unsafe or close_hostile:
                    raise Replan("矿道避险处境已变，交回安全层")
            if _dawn_reached(st) or (sealed is None and best_pickaxe(state)
                                     and safe_for_night_work(state, st, clear_dist=12.0)):
                break
            hp, food = state.hp, float(st.get("food", 20))
            hungry = shelter_hunger_critical(st)
            if (food < 18 or (hp < 18 and food < 20)) and (item := _pick_edible_food(state, emergency=hungry)):
                if (yield from _eat_shelter_food(
                    ex, state, st, item, hungry=hungry, site=block_cell(landing), cooldowns=cooldowns,
                    stop_on=("hurt", "death"),
                )):
                    continue
            now = time.monotonic()
            if hungry:
                if hungry_until is None:
                    hungry_until = now + _HUNGRY_PIT_WAIT_S
                remaining = min(deadline, hungry_until) - now
                if remaining <= 0:
                    card_hit("C-969", "矿道无可食补给，120 秒内交回避险调度")
            else:
                hungry_until = None
                remaining = deadline - now
            if remaining <= 0:
                break
            time.sleep(min(self.args["poll_interval_s"], remaining))
            mode = "sealed_mine_refuge" if sealed else "mine_refuge"
            yield rec("shelter_wait", {"mode": mode, "tod": st.get("time_of_day"), "hp": hp})
        self._completed_safely = True
        return False

    def _bury_stand(self, ex, state, cell, dim, scope, *, allow_lower=False):
        st = self._settle(ex, state)
        if (state.world_scope() != scope or state_dim(state) != dim
                or not st.get("ready") or not st.get("alive") or shelter_hazard(state, st)):
            raise Replan("速埋前资格、站位或水火险情已变化")
        _guard_shelter_excavation(state, st)
        if not hostile_clear(st, _ROCK_HOSTILE_CLEARANCE):
            raise Replan("速埋前出现近敌")
        here = self._ground_cell(ex, st)
        lower = (cell[0], cell[1] - 1, cell[2])
        if here != cell and not (allow_lower and here == lower):
            raise _BuryLandingUnconfirmed()
        # Dawn prevents dispatch, not completion once the bot is down the shaft.
        ready = self._local_cover_ready(state, st, building=True) if self.local_cover else self._respawn_ready(state, st)
        if not ready:
            raise Replan("速埋前资格、站位或水火险情已变化")
        return st, here

    def _bury_dig(self, ex, state, snap, cell, st, dim):
        if not can_reach_block(ex, st, cell, cache=snap, reject_waterlogged=True):
            raise BuryFailure("速埋软土不能原地触达")
        name = _block_name(snap[cell])
        yield from self._dig_at(ex, state, cell, target_name=name, collect=bool(_bury_drop(name)), dim=dim)

    def _bury_patch_stand(self, ex, state, st, cap, cell, dim, check_status):
        if self._can_place_cap(ex, st, cell):
            return cap
        # A lower gap may be hidden by the upper wall. Look from a dry step
        # outside that wall rather than opening the shaft to gain sight.
        x, y, z = cap
        dx, dz = cell[0] - x, cell[2] - z
        spawn = memo_for(state).get_spawn(dimension=dim)
        columns = ((x + 2 * dx, z + 2 * dz),
                   (x + dx - 2 * dz, z + dz + 2 * dx),
                   (x + dx + 2 * dz, z + dz - 2 * dx))
        targets = tuple((sx, y + dy, sz) for sx, sz in columns for dy in (-1, 0, -2))
        for stand in _safe_relocation_landings(ex, targets, cap, spawn, scan_radius=3):
            sx, sy, sz = stand
            look = {**st, "pos": (sx + 0.5, sy, sz + 0.5)}
            if not self._can_place_cap(ex, look, cell) or not _dry_shore_route(ex, state, stand, cap, dim):
                continue
            check_status(self._cap_status(ex, state, cap, dim))
            yield from self._box_move(ex, state, stand, dim)
            return stand
        raise BuryFailure("速埋井壁缺口无可达干地补墙站位")

    def _seal_bury(self, ex, state, cap, dim, scope):
        previous, misses = _bury_misses(state, cap)
        guard = _entry_scope(state, state.st), state.hp, ex._preempt_epoch
        try:
            yield from self._build_bury(ex, state, cap, dim, scope)
        except Replan as exc:
            if isinstance(exc, _BuryLandingUnconfirmed):
                state._night_bury_miss = scope, previous, misses + 1, time.monotonic() + _BURY_RETRY_S
            elif misses:
                state._night_bury_miss = None
            code, _ = failure(exc)
            if not (isinstance(exc, (BuryFailure, _CapStanceBlocked)) or code in (
                    "no_support", "place_failed", "dig_unconfirmed", "protected_region", "blocked_by_self",
                    "path_not_found", "unreachable", "stalled",
            )):
                raise
            st = state.refresh_status(ex.client, max_age_s=0)
            if _dawn_reached(st) or _entry_unsafe(ex, state, st, *guard):
                raise
            site, count = _bury_failed_site(state, cap)
            state._night_bury_failures[site] = count + 1
            if count == 0 or self._ground_cell(ex, st) != cap:
                raise
            return False  # Still safely standing at the cap: rotate in this dispatch.
        if misses:
            state._night_bury_miss = None
        yield from self._finish_inside(ex, state, state.get_sealed_shelter())
        return True

    def _build_bury(self, ex, state, cap, dim, scope):
        cells = _bury_cells(cap)
        st, _ = self._bury_stand(ex, state, cap, dim, scope)
        x, _, z = cap
        px, _, pz = feet_pos(st)
        if max(abs(px - x - 0.5), abs(pz - z - 0.5)) > 0.15:
            yield from self._box_move(ex, state, cap, dim)
            st, _ = self._bury_stand(ex, state, cap, dim, scope)
        snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="速埋前复核承重及四壁")
        stock = _bury_stock(state)
        plan = _plan_emergency_barehand_bury(snap, *cap, stock=stock)
        if plan is None:
            # C-1554: a failed precheck re-reads once before giving up; the terrain may have changed.
            snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="速埋预检失效后重读一次再挖")
            plan = _plan_emergency_barehand_bury(snap, *cap, stock=stock)
            if plan is not None:
                card_hit("C-1554", "速埋承重/壁面预检失效，重读一次后放行开挖")
        if plan is None and (repair := _plan_bury_repair(snap, cap, stock)):
            guard = _entry_scope(state, st), state.hp, ex._preempt_epoch

            def check_status(fresh):
                if _entry_unsafe(ex, state, fresh, *guard):
                    raise Replan("速埋补墙前站位或敌情已变化")

            def check_block(block):
                if not _box_replaceable(block):
                    raise BuryFailure("速埋补墙格鲜读后不再可替换")

            def repaired(_item):
                card_hit("C-1583", "速埋前用随身方块补墙")

            for cell, item in repair:
                stand = yield from self._bury_patch_stand(ex, state, st, cap, cell, dim, check_status)
                # _place_cell reads the target fresh and refuses solids, fluids or waterlogged cover.
                yield from self._place_cell(ex, state, item, cell, stand_cell=stand, dim=dim,
                                            box_items=(), check_status=check_status, check_block=check_block,
                                            on_placed=repaired)
                if stand != cap:
                    check_status(self._cap_status(ex, state, stand, dim))
                    if not _dry_shore_route(ex, state, stand, cap, dim):
                        raise BuryFailure("补墙后无可确认的干路返回速埋站位")
                    yield from self._box_move(ex, state, cap, dim)
                    st = self._cap_status(ex, state, cap, dim)
            st, _ = self._bury_stand(ex, state, cap, dim, scope)
            check_status(st)
            snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="速埋补墙后复核完整井壁和材料")
            plan = _plan_emergency_barehand_bury(snap, *cap, stock=_bury_stock(state))
        if plan is None:
            reason = "速埋开挖前承重、壁面或材料预检已失效"
            if self.local_cover:
                raise _local_cover_site_blocked(reason, "脚下两层及四壁、封顶点和背包")
            raise BuryFailure(reason)
        d1, d2 = plan["dig_cells"]
        support, anchor = plan["support"], plan["anchor_cell"]
        card_hit("C-664", "竖向预检通过，不查水平阶梯，开始两格速埋")
        if self.local_cover:
            card_hit("C-1343", "原 C-1315：外迁或重连前预检通过，原地速埋两格")
        yield from self._bury_dig(ex, state, snap, d1, st, dim)

        st, _ = self._bury_stand(ex, state, d1, dim, scope)
        snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="速埋加深前复核承重及封顶点")
        if not _bury_shell(snap, cap, 1):
            raise BuryFailure("速埋坑承重、四壁或净空已变化，停止加深")
        stock = _bury_stock(state)
        projected = stock.copy()
        _bury_credit(projected, snap[d2])
        material = _bury_materials(projected, anchor_stock=stock if anchor else None)
        if material is None:
            raise BuryFailure("首格实收不足以封顶并垫出两格，停止加深")
        anchor_item = material[1]
        # The bury plan relies on recovering the specific anchor and cap at dawn.
        if anchor is not None:
            if _block_name(snap.get(anchor)) not in AIR or is_protected_cell(anchor):
                raise BuryFailure("速埋锚点已不可放")
            yield from self._place_cell(ex, state, anchor_item, anchor, stand_cell=d1, dim=dim,
                                        box_items=())
            st, _ = self._bury_stand(ex, state, d1, dim, scope)
            snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="速埋放锚后复核实块及余料")
            projected = _bury_stock(state)
            _bury_credit(projected, snap[d2])
            if (not _bury_shell(snap, cap, 1) or not _bury_full(snap.get(anchor))
                    or not _box_wall_matches(anchor_item, _block_name(snap[anchor]))
                    or _bury_materials(projected, installed_anchor=anchor_item) is None):
                raise BuryFailure("放锚后速埋坑地形或剩余材料不足，停止加深")
        elif not _bury_full(snap.get(support)):
            raise BuryFailure("天然封顶支撑已失效")
        yield from self._bury_dig(ex, state, snap, d2, st, dim)

        st, stand = self._bury_stand(ex, state, d2, dim, scope, allow_lower=True)
        height = cap[1] - stand[1]
        deeper = stand != d2
        if deeper:
            cells = _bury_cells(cap, height=height)
        snap = _terrain(ex.client, cells, dimension=dim, force=True, reason="入坑后复核封顶附着及四壁")
        if not _bury_shell(snap, cap, height, height=height) or not _bury_full(snap.get(support)):
            if deeper:
                raise _BuryLandingUnconfirmed()
            raise BuryFailure("入坑后承重、四壁或封顶附着已变化")
        if anchor_item and not _box_wall_matches(anchor_item, _block_name(snap[support])):
            raise BuryFailure("速埋锚块已变化")
        material = _bury_materials(_bury_stock(state), installed_anchor=anchor_item, exit_height=height)
        if material is None:
            if deeper:
                raise _BuryLandingUnconfirmed()
            raise BuryFailure("速埋实收材料不足以封顶并垫出两格")
        cap_item = material[0]
        if deeper:
            if not self._can_place_cap(ex, st, cap):
                raise _BuryLandingUnconfirmed()
            plan = {**plan, "dig_cells": (d1, d2, stand)}
            card_hit("C-1409", "实落低一格，核实干燥四壁、实底、顶盖视线和三格退路后按实际脚格封口")
        info = {
            "kind": BURY_MODE, "dim": dim, "pos": stand, "cap": cap, "entrance": cap,
            "exit_plan": {**plan, "cap_item": cap_item, "anchor_item": anchor_item},
            "exit_cells": (*plan["dig_cells"][:-1], cap), "exit_pick_uses": 0,
            "food_cover": self.hunger_cover,
        }
        yield from self._place_cell(ex, state, cap_item, cap, stand_cell=stand, dim=dim,
                                    shelter=info, box_items=())
        sealed = state.get_sealed_shelter()
        if sealed is not None:
            card_hit("C-664", "已封顶，保留垫脚材料等天亮")

    @staticmethod
    @contextmanager
    def _refuge_jump(ex, state, st):
        scope = state.world_scope()
        try:
            ex.posture(jump=True)
            yield
        finally:
            try:
                latest = state.refresh_status(ex.client, max_age_s=0)
                if state.world_scope() == scope and latest.get("ready") and latest.get("alive"):
                    ex.posture(jump=bool(st.get("jumping")), sneak=bool(st.get("sneaking")))
            except (ApiError, Replan):
                pass  # Safety/session recovery owns posture after losing control.

    def _bury_pillar_step(self, ex, state, target, clearance, dim, scope):
        hp, hurt_at, epoch = state.hp, state.last_hurt_at, ex._preempt_epoch
        st = self._cap_status(ex, state, target, dim)
        x, y, z = target
        floor = x, y - 1, z
        item = next(iter(_bury_stock(state)), None)
        with self._refuge_jump(ex, state, st):
            for attempt in range(2):
                st = state.refresh_status(ex.client, max_age_s=0)
                snap = _terrain(ex.client, (floor, *clearance), dimension=dim, force=True,
                                reason="逐格垫出前复核承重和净空")
                if (not item or state.world_scope() != scope or not st.get("ready") or not st.get("alive")
                        or block_cell(feet_pos(st))[::2] != target[::2] or feet_pos(st)[1] < y - 0.1
                        or is_protected_cell(target) or not _bury_full(snap.get(floor))
                        or any(_block_name(snap.get(c)) not in AIR for c in clearance)
                        or not can_reach_block(ex, st, floor, reach=PLACE_REACH, cache=snap)):
                    raise Replan("速埋垫脚材料、站位、承重或净空已变化")
                try:
                    result = ex.place(item, pos=list(target), stop_on=("hurt", "death"))
                except Replan as exc:
                    if attempt or failure(exc)[0] != "blocked_by_self":
                        raise
                    yield rec("place", item=item, pos=list(target), error_code="blocked_by_self")
                    time.sleep(0.15)
                    continue
                record = rec("place", result, item=item, pos=list(target), phase=BURY_MODE)
                if result.get("interrupted_by") or result.get("dimension_changed"):
                    yield record
                    raise Replan("速埋垫脚被中断") from ApiError("interrupted", extra=result)
                break
        # Release jump before yielding the successful receipt. A second jump can
        # already be in flight before /posture takes effect on the server.
        yield record
        landed = self._settle(ex, state)
        delayed = landed.get("on_ground") is False and landed.get("alive") is True
        if delayed:
            landed = self._settle(ex, state, initial=landed, polls=7)
        if (state.world_scope() != scope or state.hp < hp or state.last_hurt_at > hurt_at
                or ex._preempt_epoch != epoch or not landed.get("ready") or shelter_hazard(state, landed)):
            raise Replan("速埋垫脚后站位、会话或险情已变化")
        if self._ground_cell(ex, landed) != (x, y + 1, z):
            raise BuryFailure("速埋垫脚后未确认落在新承重格")
        if not _box_wall_matches(item, _block_name(point_block(ex.client, target, force=True))):
            raise BuryFailure("未确认速埋垫脚块实际落地")
        if delayed:
            card_hit("C-1409", "释放跳跃后延长落地复核，确认新垫脚格可继续出坑")
        state.refresh_inventory(ex.client)

    def _exit_bury(self, ex, state, info, *, prepare):
        dim, plan = info["dim"], info["exit_plan"]
        cap, anchor = info["entrance"], plan["anchor_cell"]
        scope = state.world_scope()
        st = self._settle(ex, state)
        here = self._ground_cell(ex, st)
        if here not in plan["dig_cells"] or state_dim(state) != dim:
            raise Replan("未确认仍在速埋坑内")
        x, y, z = cap
        height = y - here[1]
        column = tuple((x, cy, z) for cy in range(here[1], y + 3))
        snap = _terrain(ex.client, _bury_cells(cap, height=height), dimension=dim, force=True,
                        reason="拆顶前复核整列净空和承重")
        if (not _bury_full(snap.get((x, here[1] - 1, z))) or not _bury_mouth_dry(snap, cap)
                or any(_block_name(snap.get(c)) not in AIR or is_protected_cell(c)
                       for c in column if c != cap)):
            raise Replan("速埋坑承重或黎明垫出列不再安全")

        def reclaimable(blk, item):
            return item and _bury_full(blk) and _box_wall_matches(item, _block_name(blk))

        state.refresh_inventory(ex.client)
        available = sum(_bury_stock(state).values())
        for cell, item in ((cap, plan["cap_item"]), (anchor, plan["anchor_item"])):
            if reclaimable(snap.get(cell), item) and not is_protected_cell(cell):
                available += bool(_bury_drop(_block_name(snap[cell])))
        if available < height and (available < height - 1 or not _bury_stepouts(ex, cap, dim)):
            card_hit("C-1115", "速埋拆顶前缺料且无安全侧阶，挂起同坑出路")
            raise _BuryExitBlocked(available, height)
        if prepare and not info.get("opening"):
            st = state.refresh_status(ex.client, force_network=True)
            if state.world_scope() != scope or self._ground_cell(ex, st) != here:
                raise Replan("拆顶前速埋站位已变化")
            if _dawn_should_wait(ex, st):
                if not _bury_exit_hostiles_isolated(ex, state, st, info):
                    card_hit("C-1396", "速埋拆顶前复核发现近敌仍可威胁出口，保留顶盖")
                    return False
                card_hit("C-1396", "确认速埋出口的下层近敌双线隔墙，沿原竖列出坑")
            else:
                yield from self._guard_surface_exit(ex, state, False)
        state.set_sealed_shelter({**info, "opening": True, "dawn_exit": prepare})

        def remove(cell, item):
            st = self._cap_status(ex, state, here, dim)
            blk = point_block(ex.client, cell, force=True)
            name = _block_name(blk)
            if name in AIR:
                return
            if (state.world_scope() != scope or not reclaimable(blk, item) or is_protected_cell(cell)
                    or not _can_dig_cell(blk, has_pick=False, allow_planks=True)[0]
                    or not can_reach_block(ex, st, cell, reject_waterlogged=True)):
                raise Replan("速埋封顶或锚块已变化，不能安全拆除")
            yield from self._dig_at(ex, state, cell, target_name=name, collect=bool(_bury_drop(name)), dim=dim)

        yield from remove(cap, plan["cap_item"])
        stock = sum(_bury_stock(state).values())
        if stock < height and _bury_drop(plan["anchor_item"] or ""):
            yield from remove(anchor, plan["anchor_item"])
            card_hit("C-664", "拆顶后垫脚料不足，只回收自放锚块")
            stock = sum(_bury_stock(state).values())
        side_exit = stock < height
        if side_exit:
            if stock < height - 1 or not _bury_stepouts(ex, cap, dim):
                card_hit("C-1115", "速埋拆封未实收足量垫脚块且无安全侧阶，挂起同坑出路")
                raise _BuryExitBlocked(stock, height)
            card_hit("C-1115", "速埋少一块垫脚料，改从最高垫脚位侧跳出坑")
        for i in range(height - side_exit):
            yield from self._bury_pillar_step(ex, state, column[i], column[i:], dim, scope)
        if side_exit:
            yield from self._jump_out_of_bury(ex, state, cap, dim, scope)
        else:
            card_hit("C-664", "确认沿原速埋竖列垫回地表")

    def _jump_out_of_bury(self, ex, state, cap, dim, scope):
        x, y, z = cap
        origin = (x, y - 1, z)
        for target in _bury_stepouts(ex, cap, dim):
            st = self._cap_status(ex, state, origin, dim)
            if state.world_scope() != scope or not st.get("ready") or shelter_hazard(state, st):
                raise Replan("速埋侧跳前会话或险情已变化")
            sx, sy, sz = target
            yield from self._try_shelter_move(
                ex, [sx + 0.5, float(sy), sz + 0.5], rng=0.15, timeout=4.0,
                stop_on=("hurt", "death"), phase="bury_side_exit",
            )
            st = self._settle(ex, state)
            here = self._ground_cell(ex, st)
            if state.world_scope() != scope or not st.get("ready") or shelter_hazard(state, st):
                raise Replan("速埋侧跳后会话或险情已变化")
            if here == target:
                return
            if here != origin:
                raise Replan("速埋侧跳后未确认安全落脚")
        card_hit("C-1115", "未落到任何安全侧阶，保留速埋出路记录并挂起")
        raise _BuryExitBlocked(0, 1)

    @staticmethod
    def _respawn_targets(ex, pos, types, *, rise=0):
        hits = ex.client.find_blocks(types=types, radius=_BURY_RADIUS, limit=48)
        cells = set()
        for hit in hits.get("blocks") or ():
            if (seen := _entity_position(hit)) is not None:
                x, y, z = block_cell(seen)
                cell = x, y + rise, z
                if _landing_distance_sq(cell, pos) <= _BURY_RADIUS ** 2:
                    cells.add(cell)
        return sorted(cells, key=lambda c: (_landing_distance_sq(c, pos), c))

    @staticmethod
    def _deep_refuge(ex, cell):
        x, y, z = cell
        below, head = (x, y - 1, z), (x, y + 1, z)
        snap = point_blocks(ex.client, (below, cell, head), force=True)
        return _block_name(snap.get(head)) in AIR and all(
            _block_name(snap.get(c)) == "water"
            and (snap[c].get("properties") or {}).get("level") in (0, "0") for c in (cell, below)
        )

    def _water_refuge(self, ex, state, st, scope):
        if (state.night_water_reentry_locked() or not hostile_clear(st, _ROCK_HOSTILE_CLEARANCE)
                or state.get_recent_hurt(max_age_s=3)):
            return False
        threats = ex.client.get_entities(radius=_BURY_RADIUS + 16, types=_PILLAR_THREATS).get("entities")
        if not isinstance(threats, list) or threats:
            return False
        pos = feet_pos(st)
        origin = block_cell(pos)
        for cell in self._respawn_targets(ex, pos, ("water",)):
            if not self._deep_refuge(ex, cell):
                continue
            if not st.get("in_water") or origin[::2] != cell[::2] or abs(pos[1] - cell[1]) > 1:
                x, y, z = cell
                if not (yield from self._try_shelter_move(
                    ex, [x + 0.5, float(y), z + 0.5], rng=0.6, timeout=5,
                    stop_on=("hurt", "death"), phase="night_respawn_water",
                )):
                    return False
                st = state.refresh_status(ex.client, max_age_s=0)
            if state.world_scope() != scope or not self._respawn_ready(state, st) or not st.get("in_water"):
                return False
            deadline = time.monotonic() + self.args["max_wait_s"]
            with self._refuge_jump(ex, state, st):
                first_poll = True
                while True:
                    st = state.refresh_status(ex.client, max_age_s=0)
                    oxygen = st.get("oxygen")
                    if (state.world_scope() != scope or not st.get("ready") or not st.get("alive")
                            or not st.get("in_water") or block_cell(feet_pos(st))[::2] != cell[::2]
                            or abs(feet_pos(st)[1] - cell[1]) > 1 or st.get("in_lava") or st.get("on_fire")
                            or not _is_finite_num(oxygen) or oxygen <= state.config.oxygen_warn
                            or not hostile_clear(st, _ROCK_HOSTILE_CLEARANCE) or state.get_recent_hurt(max_age_s=3)
                            or not _pillar_threat_clear(ex, st) or not self._deep_refuge(ex, cell)):
                        raise Replan("深水避险的氧气、水层或敌情不再安全")
                    if _dawn_reached(st) or (remaining := deadline - time.monotonic()) <= 0:
                        self._completed_safely = True
                        return True
                    if first_poll:
                        card_hit("C-664", "确认双层静水与净空后踩水避险")
                        first_poll = False
                    time.sleep(min(self.args["poll_interval_s"], remaining))
                    yield rec("shelter_wait", {"mode": "water_refuge", "tod": st.get("time_of_day"), "hp": state.hp})
        return False

    def _switch_bury_site(self, ex, state, st, origin, dim, scope, spawn):
        tried = set()
        guard = _entry_scope(state, st), state.hp, ex._preempt_epoch
        while len(tried) < _BURY_SITE_LIMIT and not _bury_site_budget_spent(state):
            pos = feet_pos(st)
            targets = [
                cell for cell in _observed_landing_cells(
                    ex, _BURY_SWITCH_RADIUS + 1, limit=500, types=_BURY_SOFT_GROUND_TYPES,
                )
                if cell not in tried and _bury_failed_site(state, cell)[1] < 2
                and -_safe_direct_drop(state.hp) <= cell[1] - origin[1] <= 1
                and 3 ** 2 <= _landing_distance_sq(cell, pos) <= _BURY_SWITCH_RADIUS ** 2
            ]
            candidates = tuple(dict.fromkeys(_safe_relocation_landings(
                ex, targets, origin, spawn, scan_radius=_BURY_SWITCH_RADIUS,
            )))
            if not candidates:
                return False
            cells = {cell: _bury_cells(cell) for cell in candidates}
            snap = _terrain(ex.client, chain.from_iterable(cells.values()), dimension=dim,
                            reason="速埋换点批量核验实底和井壁")
            stock = _bury_stock(state)
            ranked = []
            for cell in candidates:
                site = {p: snap[p] for p in cells[cell]}
                if (_plan_emergency_barehand_bury(site, *cell, stock=stock) is not None
                        or _plan_bury_repair(site, cell, stock)):
                    walls = sum(_bury_bearing(site, p) for p in _bury_walls(cell))
                    ranked.append((-walls, _landing_distance_sq(cell, pos), cell))
            if not ranked:
                return False
            _, _, cell = min(ranked)
            tried.add(cell)
            st = state.refresh_status(ex.client, max_age_s=0)
            if (_dawn_reached(st) or _entry_unsafe(ex, state, st, *guard)
                    or self._ground_cell(ex, st) != origin):
                raise Replan("速埋换点前落脚或险情已变化")
            x, y, z = cell
            card_hit("C-1583", "速埋同点失败两次，换点")
            moved = yield from self._try_shelter_move(
                ex, [x + 0.5, float(y), z + 0.5], rng=0, timeout=5,
                stop_on=("hurt", "death"), phase="night_bury_switch",
            )
            st = self._settle(ex, state)
            here = self._ground_cell(ex, st)
            if _dawn_reached(st) or _entry_unsafe(ex, state, st, *guard) or here is None:
                raise Replan("速埋换点后落脚或险情已变化")
            origin = here
            if moved and here == cell and (yield from self._seal_bury(ex, state, cell, dim, scope)):
                return True
        return False

    def _run_respawn_refuge(self, ex, state, st):
        from .night_refuge import retreat_to_mine

        dim, scope = state_dim(state), state.world_scope()
        spawn = memo_for(state).get_spawn(dimension=dim)
        if not st.get("in_water") and hostile_clear(st, _ROCK_HOSTILE_CLEARANCE):
            origin = self._ground_cell(ex, st)
            if origin is None:
                raise Replan("未确认速埋前的干地落脚")
            rotating = _bury_failed_site(state, origin)[1] >= 2 or _bury_site_budget_spent(state)
            stock = _bury_stock(state)

            def viable(cell):
                if not _landing_outside_protection(cell, spawn) or _bury_failed_site(state, cell)[1] >= 2:
                    return False
                snap = _terrain(ex.client, _bury_cells(cell), dimension=dim, reason="速埋站位核验")
                return (_plan_emergency_barehand_bury(snap, *cell, stock=stock) is not None
                        or _plan_bury_repair(snap, cell, stock) is not None)

            if not rotating and viable(origin):
                if (yield from self._seal_bury(ex, state, origin, dim, scope)):
                    return True
                rotating = True
            targets = () if rotating else self._respawn_targets(ex, feet_pos(st), _BURY_SOFT_GROUND_TYPES, rise=1)
            attempts = 0
            for cell in _safe_relocation_landings(ex, targets, origin, spawn, scan_radius=_BURY_RADIUS):
                if not viable(cell):
                    continue
                x, y, z = cell
                attempts += 1
                moved = yield from self._try_shelter_move(
                    ex, [x + 0.5, float(y), z + 0.5], rng=0, timeout=5, stop_on=("hurt", "death"),
                    phase="night_respawn_soil",
                )
                st = self._settle(ex, state)
                if state.world_scope() != scope or not self._respawn_ready(state, st):
                    raise Replan("夜死避险移位期间条件已变化")
                if moved and self._ground_cell(ex, st) == cell:
                    card_hit("C-664", "原地无解，短移至已预检且确认落地的软土")
                    if (yield from self._seal_bury(ex, state, cell, dim, scope)):
                        return True
                    origin, rotating = cell, True
                    break
                if attempts == 3:
                    break
            if rotating:
                st = state_snap(state)
                if (yield from self._switch_bury_site(ex, state, st, origin, dim, scope, spawn)):
                    return True
                st = state_snap(state)
                here = self._ground_cell(ex, st)
                if here is not None and (yield from self._retreat_after_bury_misses(ex, state, st, here)):
                    return True
            if (yield from retreat_to_mine(ex, state, st)):
                card_hit("C-664", "速埋无解，沿已复核的旧矿梯避险")
                yield from self._finish_mine_refuge(ex, state)
                return True
            if rotating:
                return False  # Continue through the ordinary non-bury refuge plans.
        if (yield from self._water_refuge(ex, state, st, scope)):
            return True
        raise EnvBlocked(
            "夜死重生：未确认可用的速埋、旧矿梯或安全深水",
            missing_predicate="night_respawn_refuge", searched_volume="原地和 12 格近场及已知矿梯",
            wake_on="cell_inventory_or_night_changed",
        )

    def _retreat_after_bury_misses(self, ex, state, st, cell):
        from .night_refuge import retreat_to_mine

        if _bury_misses(state, cell)[1] < 2 or not (yield from retreat_to_mine(ex, state, st)):
            return False
        card_hit("C-1409", "同列两次未确认封口落脚，改沿已复核的干燥矿梯避险")
        yield from self._finish_mine_refuge(ex, state)
        return True

    def run(self, ex: "Executor", state: "State"):
        from .night_refuge import mine_refuge_route, retreat_to_mine

        self._completed_safely = False
        st = state.refresh_status(ex.client, max_age_s=0)
        if self.local_cover:
            refresh_inventory(ex, state)
            if not self._local_cover_ready(state, st):
                raise Replan("原地封口的落脚或敌情已变化")
            dim, scope = state_dim(state), state.world_scope()
            if self.relog_cover and state.pos[1] < 58:
                from .escape import _try_seal_underground_tunnel
                from .safety_escape import _observed_threat

                threat = _observed_threat(ex, st.get("nearest_hostile") or {})
                if (yield from _try_seal_underground_tunnel(ex, state, st, threat, voxel_cache_for(state), dim)):
                    card_hit("C-1343", "原 C-1315：已封矿道两格，再复核是否仍须清怪重连")
                    self._completed_safely = True
                    return
                raise Replan("无可确认的狭窄矿道，交回逃生或重连复核")
            cap = self._ground_cell(ex, st)
            if cap is None or not _landing_outside_protection(cap, memo_for(state).get_spawn(dimension=dim)):
                # C-1554: an unconfirmed footing gets one more settle and read before giving up.
                st = self._settle(ex, state)
                cap = self._ground_cell(ex, st)
                if cap is None or not _landing_outside_protection(cap, memo_for(state).get_spawn(dimension=dim)):
                    raise _local_cover_site_blocked("未确认保护区外的干地封口站位", "当前脚格与已知出生保护区")
                card_hit("C-1554", "就地封口站位未确认，落地重读一次后确认可封口")
            if (_bury_failed_site(state, cap)[1] < 2 and not _bury_site_budget_spent(state)
                    and _bury_misses(state, cap)[1] < 2
                    and (yield from self._seal_bury(ex, state, cap, dim, scope))):
                return
            st = state_snap(state)
            if _dawn_reached(st):
                raise Replan("速埋避险换点窗口已结束")
            if (yield from self._switch_bury_site(
                    ex, state, st, cap, dim, scope, memo_for(state).get_spawn(dimension=dim))):
                return
            st = state_snap(state)
            here = self._ground_cell(ex, st)
            if here is not None and (yield from self._retreat_after_bury_misses(ex, state, st, here)):
                return
        if self.args["emergency_bury"]:
            refresh_inventory(ex, state)
            if not self.can_start(state):
                raise Replan("紧急速埋仅限本夜确认死亡后、无甲无可用镐且可安全起步")
        if (info := shelter_at_stance(state, st)) is not None:
            if info.get("hunt_window") and not shelter_hazard(state, st):
                from .first_hunt import reclose_hunt_window

                yield from reclose_hunt_window(ex, state, info)
                self._completed_safely = True
                return
            if not info.get("exit_plan"):
                raise Replan("缺少当前避难所的安全出口")
            if info.get("kind") == "mine":
                yield from self._finish_mine_shelter(ex, state, st, info)
            else:
                yield from self._finish_inside(ex, state, info)
            return
        if self.args["emergency_bury"]:
            if (yield from self._run_respawn_refuge(ex, state, st)):
                return
            st = state_snap(state)
        if is_night_shelter_window(st):
            _guard_shelter_excavation(state, st)
        if self.args["mine_refuge_only"]:
            if not is_night_shelter_window(st):
                raise Replan("当前非黄昏/夜间窗口，暂无需沿矿梯避险")
            if not (yield from retreat_to_mine(ex, state, st)):
                card_hit("C-1389", "只沿矿梯避险落空，挂起专用目标 60 秒")
                raise EnvBlocked(
                    "附近没有可复核干燥和顶板的已知矿梯",
                    missing_predicate="dry_mine_refuge_route", searched_volume="已知矿井入口及前段矿梯",
                    wake_on="cooldown", retry_after_s=60,
                )
            yield from self._finish_mine_refuge(ex, state)
            return
        state.refresh_inventory(ex.client)
        hold = pending_shelter_entry(state, st)
        if hold is not None and hold.waiting(st):
            raise Replan("避难进场落脚未确认，同一台阶短期挂起")
        entry_recheck = hold is not None or st.get("on_ground") is not True
        entry_guard = None
        if entry_recheck:
            st = yield from self._settle_entry(ex, state, st, hold)
            entry_guard = (_entry_scope(state, st), st.get("health"), ex._preempt_epoch)
        from .mine_shelter import MineSealUnavailable, can_seal_mine, seal_mine

        if can_seal_mine(state, st):
            seal_guard = (_entry_scope(state, st), st.get("health"), ex._preempt_epoch)
            try:
                yield from seal_mine(ex, state, st)
            except MineSealUnavailable as err:
                from .mine_return import has_open_mine_ceiling, is_underground_in_mine

                # Seal preflight can backtrack before rejecting a different tread.
                st = state.refresh_status(ex.client, max_age_s=0)
                if _entry_unsafe(ex, state, st, *seal_guard) or st.get("on_ground") is not True:
                    raise Replan("矿道封口落空后站位或险情已变化") from err
                if is_underground_in_mine(ex, state) and not has_open_mine_ceiling(ex, st["pos"]):
                    if (yield from retreat_to_mine(ex, state, st)):
                        card_hit("C-1389", "原矿阶不可封，转入已复核的旧矿梯避险")
                        yield from self._finish_mine_refuge(ex, state)
                        return
                    card_hit("C-1389", "地下断面不可封且无可用矿梯，等待站位或背包变化")
                    raise EnvBlocked(
                        str(err), missing_predicate="safe_mine_seal", searched_volume="当前矿道断面",
                        wake_on="cell_or_inventory_changed",
                    ) from err
                card_hit("C-1389", "露天矿阶不可封，继续常规避难所预检")
            else:
                self._completed_safely = True
                return
        if not is_night_shelter_window(st):
            raise Replan("当前非黄昏/夜间窗口，暂无需挖洞避险")
        reason = _shelter_precondition_reason(state)
        if reason and (_shelter_precondition_reason(state, relocation_only=True)
                       or not _spawn_soil_relocation_allowed(state)):
            raise Replan(reason)
        if _near_rock_miss(state, block_cell(state.pos), _count_cap_blocks(state)) >= 2:
            if (yield from retreat_to_mine(ex, state, st)):
                yield from self._finish_mine_refuge(ex, state)
                return
            raise Replan("无镐岩面邻近站点正在冷却")

        dim = state_dim(state)
        spawn = memo_for(state).get_spawn(dimension=dim)
        failed_entries: list[tuple[int, int, int]] = []
        searched_landing = searched_rock = searched_coast = searched_mine = searched_solid = False
        searched_spawn_soil = False
        fresh_landing = entry_recheck

        def recheck_landing(target: Cell, deadline: float):
            state.refresh_inventory(ex.client)
            plan, snap, _ = _probe_shelter(
                ex, state, target, dim=dim, has_pick=best_pickaxe(state) is not None,
                inv_caps=_count_cap_blocks(state), allow_vertical=_landing_outside_protection(target, spawn),
                spawn=spawn, failed_entries=(), fresh_landing=True, deadline=deadline,
                prefer_pit=self.prefer_pit,
            )
            return plan, snap

        landings: set[Cell] | None = None

        def observe_landings() -> set[Cell]:
            nonlocal landings
            if landings is None:
                landings = set(_observed_landing_cells(ex, _SOLID_LANDING_SCAN_RADIUS, limit=500))
            return landings

        rejects: dict[tuple[Cell, str, str], None] = {}

        def reject(mode, why):
            rejects[origin, mode, why] = None

        def audit_rejections():
            if rejects:
                card_hit("C-1076", "避难方案被拒原因已记录")
            for cell, mode, why in rejects:
                yield rec("shelter_reject", {"mode": mode, "why": why}, pos=list(cell))

        landing = None
        while True:
            px, _, pz = feet_pos(st)
            origin = self._ground_cell(ex, st)
            if origin is None:
                raise Replan("避难预检前未确认落地")
            fx, fy, fz = origin
            landings = None

            has_pick = best_pickaxe(state) is not None
            inv_caps = _count_cap_blocks(state)
            near_spawn = spawn is not None and _spawn_xz_dist(fx, fz, spawn) <= _SPAWN_PIT_RADIUS
            if landing is None:
                plan, snap, coastal_blocked = _probe_shelter(
                    ex, state, origin, dim=dim, has_pick=has_pick, inv_caps=inv_caps,
                    allow_vertical=not near_spawn, spawn=spawn, failed_entries=failed_entries,
                    prefer_pit=self.prefer_pit, bed_status=st, reject=reject,
                )
            else:
                plan, snap = landing
                landing = None
                coastal_blocked = False
            if fresh_landing:
                fresh_landing = False
                yield rec("shelter_landing", pos=list(origin), plan=None if plan is None else plan["mode"])
                if entry_guard is not None:
                    fresh = state.refresh_status(ex.client, max_age_s=0)
                    if (_entry_unsafe(ex, state, fresh, *entry_guard)
                            or self._ground_cell(ex, fresh) != origin):
                        pending = pending_shelter_entry(state, fresh)
                        raise _entry_rejection(
                            state, fresh, entry_guard[0], "避难预检后未确认安全站位，停止挖放",
                            origin=(origin[0], origin[2]), move_spent=pending is not None and pending.move_spent,
                        )
                    st = fresh
                    state._night_shelter_entry_hold = None
                    entry_guard = None
            if plan is not None and plan.pop("pick_budget_saved", False):
                card_hit("C-328", f"耐久预算紧张，采用免开凿岩层的夜间避难方案 {plan['mode']}")
            if plan is not None and plan["mode"] == "alcove":
                for cell in plan["dig_cells"]:
                    yield from self._dig_cell(
                        ex, state, cell, snap[cell], collect=_count_cap_blocks(state) < 2,
                        dim=dim, alcove=(origin, plan["dir"]),
                    )
                inner = plan["inner_cell"]
                ix, iy, iz = inner
                if (yield from self._try_shelter_move(ex, [ix + 0.5, float(iy), iz + 0.5], rng=0.4)):
                    break
                failed_entries.append(inner)
                st = self._settle(ex, state)
                here = self._ground_cell(ex, st)
                if st.get("ready") is False or st.get("alive") is False or state_dim(state) != dim:
                    raise Replan("进洞寻路失败后会话状态已变")
                if here == inner:
                    break
                if here != origin:
                    raise self._route_blocked("避难所入口", failed_entries)
                reason = _shelter_precondition_reason(state)
                if reason or not is_night_shelter_window(st):
                    raise Replan(reason or "挖洞避险窗口已结束")
                state.refresh_inventory(ex.client)
                continue
            if plan is not None:
                break
            if (near_spawn and not failed_entries and not searched_spawn_soil
                    and _soil_pit_stock(state, has_pick, inv_caps)
                    and _soil_pit_column(snap, origin, diggable=False)
                    and _is_solid_stable(snap.get((fx, fy - 4, fz)))):
                searched_spawn_soil = True
                site = yield from self._relocate_spawn_soil(ex, state, origin, dim=dim, spawn=spawn)
                if site is not None:
                    st, plan, snap = site
                    landing = plan, snap
                    card_hit("C-1076", "出生柱或保护区内不可挖，短移至预检并复核的邻格")
                    continue
            if is_protected_cell(origin):
                yield from audit_rejections()
                raise Replan("出生点保护区内未找到可安全短移的挖洞站位")
            if not searched_mine and mine_refuge_route(state, st):
                searched_mine = True
                fresh = state.refresh_status(ex.client, max_age_s=0)
                _guard_shelter_excavation(state, fresh)
                if self._ground_cell(ex, fresh) == origin and (yield from retreat_to_mine(ex, state, fresh)):
                    yield from self._finish_mine_refuge(ex, state)
                    return
            if coastal_blocked and not searched_coast:
                searched_coast = True
                coast_site = yield from self._relocate_from_coast(ex, state, st, origin, dim=dim, spawn=spawn)
                if coast_site is not None:
                    st, plan, snap = coast_site
                    failed_entries.clear()
                    landing = plan, snap
                    continue
            floor = _block_name(snap.get((fx, fy - 1, fz)))
            rock_floor = not has_pick and floor in _HARD_DIG_BLOCKS
            sand = spawn is not None and floor in _SAND_TYPES and _spawn_xz_dist(fx, fz, spawn) <= _LANDING_RADIUS
            if rock_floor and not searched_rock:
                searched_rock = True
                rock_site = yield from self._relocate_from_rock(ex, state, st, origin, dim=dim, spawn=spawn)
                if rock_site is not None:
                    st, origin, plan, snap = rock_site
                    fx, fy, fz = origin
                    px, _, pz = feet_pos(st)
                    failed_entries.clear()
                    break
            canopy_miss = None
            if not (sand or rock_floor or searched_landing) and any(
                (name := _block_name(snap.get((fx, fy - depth, fz)))) in AIR or name.endswith("_leaves")
                for depth in range(1, 5)
            ):
                searched_landing = True
                try:
                    st, plan, snap = yield from self._relocate_from_canopy(
                        ex, state, st, dim=dim, spawn=spawn, origin_snap=snap, recheck_landing=recheck_landing,
                        observe_landings=observe_landings,
                    )
                except NightShelterSiteBlocked as exc:
                    st = state_snap(state)
                    if exc.wake_on == "chunk_moved" or self._ground_cell(ex, st) != origin:
                        raise
                    canopy_miss = exc
                else:
                    failed_entries.clear()
                    fresh_landing = plan is None
                    landing = (plan, snap) if plan is not None else None
                    continue
            target = (_safe_surface_target(ex, state, origin, dim=dim, spawn=spawn)
                      if near_spawn and not sand and not searched_landing and len(failed_entries) < _ENTRY_MOVE_FAILURE_LIMIT
                      else None)
            if target is not None:
                yield from self._move_to_surface(ex, target, failed_entries=failed_entries)
                st = state.refresh_status(ex.client, max_age_s=0)
                reason = _shelter_precondition_reason(state)
                if reason:
                    raise Replan(reason)
                if self._ground_cell(ex, st) != target:
                    raise Replan("出生点外迁后未站稳于预检的安全格，取消挖坑")
                failed_entries.clear()
                continue
            if canopy_miss is None and not failed_entries and (near_spawn or sand):
                site = yield from self._relocate_from_spawn(
                    ex, state, st, origin, dim=dim, spawn=spawn, bare_sand=sand and not has_pick and not inv_caps,
                )
                if site is not None:
                    st, origin, plan, snap = site
                    if plan["mode"] == "alcove":
                        landing = plan, snap
                        continue
                    fx, fy, fz = origin
                    px, _, pz = feet_pos(st)
                    break
            column = [snap.get((fx, fy - d, fz)) for d in range(1, 5)]
            if not searched_solid and len(failed_entries) < _ENTRY_MOVE_FAILURE_LIMIT and (
                # An unsealable snow column still needs the nearby-site fallback.
                (floor and not rock_floor and (
                    floor == "snow_block" or floor not in _SOLID_LANDING_DIG_BLOCKS or _is_waterlogged(column[0])
                ))
                or any(_block_name(blk) in AIR or _is_coastal_water(blk) for blk in column[1:])
            ):
                searched_solid = True
                solid_site = yield from self._relocate_to_solid_ground(
                    ex, state, st, origin, dim=dim, spawn=spawn, observe_landings=observe_landings,
                    canopy_miss=canopy_miss is not None,
                    from_station=floor in _BOX_STATIONS,
                )
                if solid_site is not None:
                    st, plan, snap = solid_site
                    failed_entries.clear()
                    landing = plan, snap
                    continue
            if canopy_miss is not None:
                raise canopy_miss
            if rock_floor and searched_rock and not failed_entries:
                yield from self._record_rock_miss(ex, state, origin, dim, inv_caps)
            break

        if plan is None:
            yield from audit_rejections()
            if failed_entries:
                raise self._route_blocked("避难所入口", failed_entries)
            if any(not _block_name(blk) for blk in snap.values()):
                raise Replan("挖洞避险预检未完成：缺少部分方块观测")
            column = [snap[(fx, fy - depth, fz)] for depth in range(1, 5)]
            water_underfoot = _water_under_platform(snap, origin)
            retry_after_s = _ROCK_SITE_RETRY_S if rock_floor and searched_rock else 0.0
            if retry_after_s:
                card_hit("C-355", "无镐岩面首次未确认避险方案，允许同格短暂退避后复检")
            raise NightShelterSiteBlocked(
                f"当前站位没有通过预检的避难所（脚下 y-1..y-4={','.join(map(_block_name, column))}，有镐={has_pick}，封口块={inv_caps}）",
                floor=_block_name(column[0]), water_underfoot=water_underfoot,
                searched_volume=("脚下四格及四向壁龛/阶梯/围盒出口"
                                 + ("、水平 6 格内干地" if searched_landing else "")
                                 + ("、12 格内岛内干地" if near_spawn or sand else "")
                                 + ("、16 格内软土/天然岩壁" if searched_rock or sand else "")
                                 + ("、水平 12 格内实心地" if searched_solid else "")
                                 + ("、16 格内干地" if searched_coast else "")),
                retry_after_s=retry_after_s,
            )

        mode = plan["mode"]
        if self.prefer_pit and mode in ("dig3_fill1", "dig2_anchor_fill1"):
            card_hit("C-783", f"临时避险优先采用已通过预检的竖坑封口方案 {mode}")
        if mode in ("natural_cover", "sand_pillar"):
            wait_s = self.args["max_wait_s"]
            if (wait_s == 0 and mode == "sand_pillar" and self.local_cover
                    and not (self.relog_cover or self.hunger_cover)):
                wait_s = self.params["max_wait_s"].default
            if wait_s == 0:
                raise Replan("仅封口避险，跳过需等待天亮的露天方案")
            yield from self._wait_exposed(ex, state, origin, plan, dim=dim, wait_s=wait_s)
            yield from audit_rejections()
            return
        info = self._shelter_info(plan, snap, fx, fy, fz, dim)
        if self.hunger_cover:
            info["food_cover"] = True

        if mode == "alcove":
            stand_cell = plan["inner_cell"]
            c1_0, c1_1 = plan["seal_cells"]
            for sc in (c1_0, c1_1):
                cap_item = _pick_cap_block(state)
                if cap_item is None:
                    raise Replan("缺少非重力封口方块")
                yield from self._place_cell(
                    ex, state, cap_item, sc, stand_cell=stand_cell, dim=dim,
                    shelter=info if sc == c1_1 else None,
                )
                if sc == c1_0:
                    actual = point_block(ex.client, sc, force=True)
                    info["exit_pick_uses"] += int(_can_dig_cell(actual, has_pick=True)[1])
        elif mode == "surface_box":
            try:
                yield from self._build_box(ex, state, info, plan["items"])
            except _CapStanceBlocked as exc:
                st = self._settle(ex, state)
                stand = self._ground_cell(ex, st)
                if stand is None or state_dim(state) != dim or state.is_in_sealed_shelter():
                    raise
                floor = point_block(ex.client, _landing_cells(stand)[0], force=True)
                card_hit("C-1174", "围盒封口站位仍不可用，交夜间策略尝试换址")
                raise NightShelterSiteBlocked(
                    str(exc), floor=_block_name(floor), searched_volume="围盒当前脚格及同格封口微调",
                ) from exc
        else:
            # 垂直下挖前若脚底偏移格心过多，先居中防卡边导致 blocked_by_self
            if abs(float(px) - (fx + 0.5)) > 0.2 or abs(float(pz) - (fz + 0.5)) > 0.2:
                if len(failed_entries) >= _ENTRY_MOVE_FAILURE_LIMIT or not (
                    yield from self._try_shelter_move(ex, [fx + 0.5, float(fy), fz + 0.5], rng=0.2, timeout=4.0)
                ):
                    raise self._route_blocked("避难所入口", (*failed_entries, origin))
            if plan.get("soil_fallback"):
                card_hit("C-1076", "泥土柱原地下挖封顶")

            place_anchor = mode == "dig2_anchor_fill1" and plan["anchor_cell"] is not None
            req_caps = 2 if place_anchor else 1
            recover_second = False
            for depth, cell in enumerate(plan["dig_cells"], 1):
                if depth == 2 and recover_second:
                    place_anchor = yield from self._recover_second_cap(ex, state, info, snap, guard=guard)
                    continue
                need_collect = _count_cap_blocks(state) < req_caps
                if depth == 1:
                    # Thin snow is walkable but still blocks the dig ray to y-1.
                    if _block_name(snap[origin]) == "snow":
                        card_hit("C-1066", f"{mode} 下挖前先清除脚下顶层雪")
                        yield from self._dig_at(ex, state, origin, target_name="snow", collect=False, dim=dim)
                    guard = state.world_scope(), state.hp, state.last_hurt_at
                yield from self._dig_cell(ex, state, cell, snap[cell], collect=need_collect, dim=dim)
                # 挖掘成功不代表入包；硬块挖完也可能已经没有镐可拆岩石封口。
                if depth == 1 and _pick_cap_block(state) is None:
                    recover_second = not (yield from self._recover_first_cap(
                        ex, state, origin, _block_name(snap[cell]), dim=dim, guard=guard,
                    ))

            stand_cell = (fx, int(plan["stand_y"]), fz)

            if place_anchor:
                anchor_item = _pick_cap_block(state)
                if anchor_item is None:
                    raise Replan("缺少锚点方块")
                yield from self._place_cell(ex, state, anchor_item, plan["anchor_cell"], stand_cell=stand_cell, dim=dim)
                sx, sy, sz = info["exit_cells"][0]
                if plan["anchor_cell"] == (sx, sy + 1, sz):
                    actual = point_block(ex.client, plan["anchor_cell"], force=True)
                    info["exit_pick_uses"] += int(_can_dig_cell(actual, has_pick=True)[1])

            bed_cap = plan.get("bed_cap_item")
            cap_item = bed_cap if bed_cap and state.count(bed_cap) else _pick_cap_block(state)
            if cap_item is None:
                refresh_inventory(ex, state)
                cap_item = _pick_cap_block(state)
            if cap_item is None:
                raise Replan("缺少非重力封顶方块")
            seal_info = info
            if bed_cap:
                legacy_plan = {k: v for k, v in plan.items() if k not in ("bed_cells", "seal_cells")}
                seal_info = {**info, "exit_plan": legacy_plan}
            yield from self._place_cell(
                ex, state, cap_item, plan["cap_cell"], stand_cell=stand_cell, dim=dim, shelter=seal_info,
            )
            if bed_cap and cap_item == bed_cap:
                yield from self._build_pit_bed_room(ex, state, info, snap)
        sealed = state.get_sealed_shelter()
        if sealed and sealed["exit_plan"].get("bed_cells"):
            # The normal sealed-shelter priority selects SleepInBed before other work.
            self._completed_safely = True
        else:
            yield from self._finish_inside(ex, state, sealed)
        yield from audit_rejections()

    def _finish_mine_shelter(self, ex, state, st, info):
        from .mine_shelter import (
            check_mine_seals, mine_shelter_hazard, open_mine_shelter, repair_mine_cut, shallow_mine_exit_ready,
        )

        state.refresh_inventory(ex.client)
        retreat = shelter_hazard(state, st) or mine_shelter_hazard(state, st, info)
        if info.get("pending_cut") and not (info.get("opening") or info.get("retreat") or retreat):
            # Resolve even at dawn; failed repair marks retreat before unwinding.
            yield from repair_mine_cut(ex, state, info)
            st = state.refresh_status(ex.client, max_age_s=0)
            if st.get("alive") is False:
                return
            info = shelter_at_stance(state, st)
            if info is None or info.get("kind") != "mine":
                raise Replan("补封后未确认角色仍在矿道避难站位")
            retreat = shelter_hazard(state, st) or mine_shelter_hazard(state, st, info)

        retreat = retreat or bool(info.get("building") or info.get("retreat"))
        if not (retreat or info.get("opening") or (not state.in_safe_mode and not is_mine_night_window(st))):
            if info.get("refuge_only"):
                if not (yield from self._wait_mine_refuge(ex, state, sealed=info)):
                    return
                st = state_snap(state)
                retreat = shelter_hazard(state, st) or mine_shelter_hazard(state, st, info)
            elif not check_mine_seals(ex, state, info):
                retreat = True
            elif self.relocate_shallow_mine:
                if not shallow_mine_exit_ready(state, st, info):
                    raise Replan("矿道浅停撤离前安全条件已变化")
                yield from open_mine_shelter(ex, state, info, shallow_exit=True)
                self._completed_safely = True
                return
            else:
                if self.work_ready is not None and (ready := self.work_ready(state, info, time.monotonic())) is not None:
                    card_hit("C-967", f"矿道封口复核后已有 {ready} 可派，直接交还调度")
                    self._completed_safely = True
                    return
                outcome = "stay" if self.args["max_wait_s"] == 0 else (yield from self._wait_inside(ex, state))
                if outcome == "dead":
                    state.set_sealed_shelter(None)
                    return
                if outcome == "stay":
                    self._completed_safely = True
                    return
                retreat = outcome == "emergency"

        info = shelter_at_stance(state, state_snap(state))
        if info is None or info.get("kind") != "mine":
            raise Replan("矿道避难状态已失效，不能拆除旧封口")
        if retreat:
            info["retreat"] = True
        surface = yield from open_mine_shelter(ex, state, info)
        if surface is not None:
            if retreat or info.get("retreat"):
                surface.update(opening=True, dawn_exit=False)
                state.set_sealed_shelter(surface)
            yield from self._finish_inside(ex, state, surface)
            return
        self._completed_safely = True

    def _finish_inside(self, ex, state, info):
        if info is None:
            raise Replan("避难状态已失效")
        if info.get("opening"):
            outcome = "exit"
        elif self.args["max_wait_s"] == 0:
            st = state.refresh_status(ex.client, max_age_s=0)
            if st.get("alive") is False:
                outcome = "dead"
            elif shelter_at_stance(state, st) is None:
                raise Replan("未确认角色仍在避难站位")
            else:
                outcome = "emergency" if shelter_hazard(state, st) else "stay"
        else:
            outcome = yield from self._wait_inside(ex, state)
        if outcome == "dead":
            state.set_sealed_shelter(None)
            return
        if outcome in ("exit", "emergency", "food_exit"):
            prepare = info["dawn_exit"] if info.get("opening") else outcome in ("exit", "food_exit")
            # Mine exits, the respawn pillar, ice boxes and offshore pads have their own arrival checks.
            dawn_surface = (outcome == "exit" and prepare and info.get("kind") not in ("spawn_shelter", BURY_MODE)
                            and "water_box_footings" not in info["exit_plan"]
                            and not info["exit_plan"].get("ice_box")
                            and info["entrance"][1] > DEEP_MINE_WORK_MAX_Y)
            try:
                if (yield from self._exit_shelter(ex, state, info, prepare=prepare)) is False:
                    self._completed_safely = True  # A last-moment veto left the bury cap intact.
                    return
            except ShelterExitBlocked:
                # No exit confirmed; keep the shelter record for the next verified attempt.
                raise
            except EnvBlocked as error:
                # 出口已打开，解除避难优先派发，交还常规安全/脱困策略。
                state.set_sealed_shelter(None)
                if dawn_surface and state_dim(state) == "overworld" and _dawn_reached(state_snap(state)):
                    raise DawnDepartureBlocked(error, state) from error
                raise
            state.set_sealed_shelter(None)
            if dawn_surface and state_dim(state) == "overworld" and _dawn_reached(state_snap(state)):
                from .surface_departure import recover_surface_departure

                try:
                    if (yield from recover_surface_departure(ex, state, shelter_exit=True)):
                        card_hit("C-1139", "破晓拆封后再脱离局部坑口，确认露天干路")
                except EnvBlocked as error:
                    raise DawnDepartureBlocked(error, state) from error
            if outcome == "food_exit":
                from .food_forage import collect_visible_drops, forage_surface_stride

                st = state.refresh_status(ex.client, max_age_s=0)
                scope = state.world_scope()
                if scope[0] == "overworld" and hungry_pit_surface_safe(state, st):
                    deadline = time.monotonic() + 6
                    yield from collect_visible_drops(
                        ex, state, {*EDIBLE_FOODS, *EMERGENCY_HEAL_FOODS, *LAST_RESORT_FOODS},
                        radius=8, max_targets=1, deadline=deadline,
                    )
                    if not _pick_edible_food(state, emergency=True):
                        yield from forage_surface_stride(ex, state, deadline=deadline, recovery=True)
                    if state.world_scope() == scope:
                        # Exiting or striding dirties inventory; confirm any passive pickup before dispatch.
                        state.invalidate_inventory()
                        state.refresh_inventory(ex.client)
                        _hungry_pit_exits[state] = scope, time.monotonic() + _HUNGRY_PIT_EXIT_S
        self._completed_safely = True

    def verify_done(self, state: "State", before_counts: Optional[dict[str, int]] = None) -> str:
        if state_snap(state).get("alive") is False:
            return "角色在避难期间未存活"
        return "" if getattr(self, "_completed_safely", False) else "未确认安全留洞或出洞"
