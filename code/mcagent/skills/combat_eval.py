"""双方战力评估、躲避可行性与有界自卫反击。"""
from __future__ import annotations

import math
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..client import FATAL, ApiError, Client
from ..runtime import (
    Replan, _EDIBLE_FOODS, _same_hostile, has_equipped_armor, lower_melee_out_of_reach,
    needs_lower_melee_observation, safety_counter_veto, safety_flee_required, safety_mob_screened,
    safety_proximity_hostile,
)
from .base import rec
from .block_table import BLOCK_TABLE
from .camp_plan import EDIBLE_FOODS, GEAR_SUFFIX, HIGH_VALUE_ITEMS
from .encounter import wait_attack_cooldown, weapon_cooldown_s
from .items import (
    AIR, SOLID_SUPPORT, SkillTerrain, bare, best_pickaxe, is_clear_space, is_safe_solid_floor, standing_cells,
)
from .mining import WATER_BLOCKS, matches_fluid
from .sightline import Cell, block_cell, eye_pos, feet_pos, point3, voxel_line_cells
from .terrain_scan import OCCLUDED, READ_ONLY_TERRAIN_MAX_AGE_S, WATERLOGGABLE_OR_SNOW_PROPS, terrain_blocks
from .voxel_cache import voxel_cache_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

PRIMARY_WEAPONS: tuple[tuple[str, float], ...] = (
    ("netherite_sword", 8.0), ("diamond_sword", 7.0), ("iron_sword", 6.0), ("stone_sword", 5.0),
    ("netherite_axe", 7.2), ("diamond_axe", 6.5), ("iron_axe", 5.8), ("stone_axe", 5.2),
    ("wooden_sword", 4.0), ("golden_sword", 4.0), ("wooden_axe", 4.2),
)
EMERGENCY_TOOLS: tuple[tuple[str, float], ...] = (
    ("netherite_pickaxe", 4.5), ("diamond_pickaxe", 4.0), ("iron_pickaxe", 3.5), ("stone_pickaxe", 3.0),
)
NEVER_MELEE_MOBS: frozenset[str] = frozenset({
    "creeper", "warden", "ravager", "wither", "ender_dragon", "evoker", "vindicator", "piglin_brute",
    "witch", "blaze", "ghast", "enderman", "elder_guardian", "guardian", "shulker", "phantom",
    "vex", "hoglin", "zoglin", "breeze", "creaking",
})
RANGED_MOBS: frozenset[str] = frozenset({"skeleton", "stray", "bogged", "pillager", "parched"})
FAST_PURSUIT_MOBS: frozenset[str] = frozenset({"spider", "cave_spider", *RANGED_MOBS})
_STALLED_MELEE = frozenset({
    "zombie", "husk", "drowned", "zombie_villager", "spider", "cave_spider", "slime", "magma_cube",
    "silverfish", "endermite",
})
_LEVEL_BOUND_MELEE = (_STALLED_MELEE - {"drowned", "spider", "cave_spider"}) | {
    "vindicator", "ravager", "piglin_brute", "zombified_piglin", "iron_golem", "wolf",
}
STALLED_FLEE_CONTACT_RANGE = 3.0
STALLED_FLEE_STRIKE_RANGE = 3.2
STALLED_FLEE_COUNTER_DETECT_RANGE = 4.5
STALLED_FLEE_TRACK_RANGE = 5.5
_STALLED_WEAPONS = tuple(sorted(
    (*PRIMARY_WEAPONS, ("copper_sword", 4.8), ("copper_axe", 4.7), ("golden_axe", 4.2)),
    key=lambda weapon: weapon[1], reverse=True,
))
_MOB_BASE_THREAT: dict[str, tuple[float, float]] = {
    "zombie": (20.0, 3.2), "husk": (20.0, 3.4), "drowned": (20.0, 3.4), "zombie_villager": (20.0, 3.2),
    "spider": (16.0, 3.0), "cave_spider": (12.0, 4.2), "slime": (16.0, 3.0),
    "silverfish": (8.0, 2.0), "endermite": (8.0, 2.2),
    "skeleton": (20.0, 4.2), "stray": (20.0, 4.4), "bogged": (16.0, 4.4),
    "pillager": (24.0, 4.8), "parched": (20.0, 4.2),
}
_ARMOR_POINTS: dict[str, float] = {
    "leather": 0.06, "golden": 0.09, "chainmail": 0.11, "iron": 0.15, "diamond": 0.22, "netherite": 0.25,
}
_HAZARD_BLOCKS: frozenset[str] = frozenset({
    "lava", "flowing_lava", "fire", "soul_fire", "magma_block",
    "water", "flowing_water", "sweet_berry_bush", "cactus",
})
_COUNTERATTACK_WATER = WATER_BLOCKS | {"seagrass", "tall_seagrass", "kelp", "kelp_plant"}
_COUNTERATTACK_REACH = 3.2
_EQUIPPED_COUNTER_MOBS = frozenset({"zombie", "spider", "skeleton", "husk", "drowned"})
_EQUIPPED_COUNTER_SWORDS = PRIMARY_WEAPONS[:3]
_EQUIPPED_COUNTER_SCAN = 16.0
_EQUIPPED_OUTER_THREATS = RANGED_MOBS | {"creeper"}

RELOG_HOSTILE_RADIUS = 14
RELOG_ESCAPE_RADIUS = 10.0
_RELOG_MIN_WIN_RATIO = 0.90
_RELOG_CREEPER_RANGE = 7.0
_RELOG_STOCK_SUFFIX = (*GEAR_SUFFIX, "_axe", "_shovel", "_hoe", "_bucket",
                       "_log", "_wood", "_stem", "_hyphae", "_planks", "_ore", "_ingot")
_RELOG_STOCK_ITEMS = EDIBLE_FOODS | _EDIBLE_FOODS | HIGH_VALUE_ITEMS | {
    "bow", "crossbow", "trident", "mace", "shears", "fishing_rod", "flint_and_steel",
    "brush", "spyglass", "bucket", "bamboo_block", "stripped_bamboo_block",
    "raw_copper", "raw_copper_block", "raw_iron_block", "raw_gold_block", "coal", "quartz",
    "cod", "salmon", "tropical_fish", "pufferfish", "chorus_fruit", "suspicious_stew",
    "rotten_flesh", "spider_eye", "poisonous_potato",
}
_RELOG_NEUTRAL_MOBS = frozenset({"enderman", "zombified_piglin"})
_RELOG_ORDINARY_MOBS = frozenset({"zombie", "skeleton", "drowned"})
_RAID_MOBS = frozenset({"pillager", "vindicator", "ravager", "evoker", "vex", "witch"})
_RELOG_THROUGH_COVER_MOBS = frozenset({"vex", "warden", "wither", "ender_dragon"})
_RELOG_ROCK_COVER = SOLID_SUPPORT | {OCCLUDED}
_RELOG_GOAL_TARGETS = {
    "kill_a_mob": frozenset({"zombie", "husk", "drowned", "spider", "slime", "silverfish", "endermite"}),
    "deflect_arrow": RANGED_MOBS,
    "sniper_duel": frozenset({"skeleton"}),
    "cure_zombie_villager": frozenset({"zombie_villager"}),
    "obtain_blaze_rod": frozenset({"blaze"}),
    "get_wither_skull": frozenset({"wither_skeleton"}),
    "prep_wither_3_skulls": frozenset({"wither_skeleton"}),
    "summon_wither": frozenset({"wither"}),
    "prep_nether_star": frozenset({"wither"}),
    "kill_dragon": frozenset({"ender_dragon"}),
    "free_the_end": frozenset({"ender_dragon"}),
    "levitate": frozenset({"shulker"}),
    "obtain_crying_obsidian": frozenset({"piglin"}),
    "distract_piglin": frozenset({"piglin"}),
    "whos_the_pillager_now": frozenset({"pillager"}),
    "who_needs_rockets": frozenset({"breeze"}),
    "voluntary_exile": frozenset({"pillager", "vindicator"}),
    "prep_ominous_bottle": frozenset({"pillager", "vindicator"}),
    "hero_of_the_village": _RAID_MOBS,
    "totem_of_undying": _RAID_MOBS,
    "return_to_sender": frozenset({"ghast"}),
    "uneasy_alliance": frozenset({"ghast"}),
    "spyglass_at_ghast": frozenset({"ghast"}),
}


@dataclass(frozen=True)
class HostileRelog:
    reason: str
    hostiles: list[dict[str, Any]]
    threat: str = ""


@dataclass(frozen=True)
class CombatPowerAssessment:
    self_power: float
    enemy_power: float
    win_ratio: float
    best_weapon: Optional[str]
    fallback_weapon: Optional[str]
    has_shield: bool
    enemy_count: int
    force_flee: bool
    reason: str


@dataclass(frozen=True)
class EvasionAssessment:
    can_evade: bool
    evasion_score: float
    open_dirs: int
    can_sprint: bool
    reason: str


@dataclass(frozen=True)
class TacticalDecision:
    action: str  # "fight" | "flee"
    weapon: Optional[str]
    target: Optional[dict[str, Any]]
    power: CombatPowerAssessment
    evasion: EvasionAssessment
    reason: str


def _num(val: Any, default: float) -> float:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) else default


def _state_snapshot(state: "State") -> dict[str, Any]:
    snap = state.snapshot() if hasattr(state, "snapshot") else getattr(state, "st", {})
    return dict(snap) if isinstance(snap, Mapping) else {}


def _armor_multiplier(st: Mapping[str, Any]) -> float:
    bonus = 0.0
    armor = st.get("armor")
    if isinstance(armor, Mapping):
        for piece in armor.values():
            name = bare(piece.get("name") if isinstance(piece, Mapping) else str(piece or ""))
            for tier, val in _ARMOR_POINTS.items():
                if name.startswith(f"{tier}_"):
                    bonus += val
                    break
    elif isinstance(armor, (int, float)) and not isinstance(armor, bool):
        bonus = min(0.8, max(0.0, float(armor) * 0.035))
    return 1.0 + min(1.0, bonus)


def _has_shield(state: "State", st: Mapping[str, Any]) -> bool:
    if hasattr(state, "count") and state.count("shield") >= 1:
        return True
    for src in (st.get("offhand"), (getattr(state, "inventory", None) or {}).get("offhand")):
        if isinstance(src, Mapping) and bare(src.get("name")) == "shield":
            return True
    return False


def _best_owned(state: "State", st: Mapping[str, Any], table: Sequence[tuple[str, float]]) -> tuple[Optional[str], float]:
    held_name = bare((st.get("held") or {}).get("name")) if isinstance(st.get("held"), Mapping) else ""
    for item, dps in table:
        if (hasattr(state, "count") and state.count(item) >= 1) or held_name == item:
            return item, dps
    return None, 0.0


def best_melee_weapon(state: "State", st: Mapping[str, Any]) -> str | None:
    return _best_owned(state, st, _STALLED_WEAPONS)[0]


def stalled_flee_kind(target: Mapping[str, Any], *, radius: float = STALLED_FLEE_CONTACT_RANGE) -> str:
    if type(target.get("id")) is not int or not 0.0 <= _num(target.get("dist"), math.inf) <= radius:
        return ""
    name = bare(target.get("name")).strip().lower()
    return "creeper" if name == "creeper" else "melee" if name in _STALLED_MELEE else ""


def evaluate_combat_power(state: "State", hostiles: Sequence[Mapping[str, Any]]) -> CombatPowerAssessment:
    """估算双方战力比（>=1.25 显著占优，<0.75 明显劣势）。"""
    st = _state_snapshot(state)
    hp = _num(st.get("health"), 20.0)
    weapon, weapon_dps = _best_owned(state, st, PRIMARY_WEAPONS)
    fb_weapon, fb_dps = _best_owned(state, st, EMERGENCY_TOOLS)
    shield = _has_shield(state, st)
    effective_dps = weapon_dps if weapon is not None else (fb_dps if fb_weapon is not None else 1.0)
    self_power = round(max(0.0, hp) * _armor_multiplier(st) * (1.25 if shield else 1.0) * effective_dps, 2)

    if not hostiles:
        return CombatPowerAssessment(self_power, 0.0, 99.0, weapon, fb_weapon, shield, 0, False, "周边无敌对生物")

    force_flee, force_reason, raw_enemy = False, "", 0.0
    for mob in hostiles:
        name = bare(mob.get("name")).strip().lower()
        dist = _num(mob.get("dist"), 4.0)
        if name in NEVER_MELEE_MOBS:
            force_flee, force_reason = True, f"高危敌怪 {name} 禁止近战硬刚"
        elif name in RANGED_MOBS and (not shield or len(hostiles) > 1 or dist > 6.5):
            force_flee, force_reason = True, f"远程敌怪 {name}（无盾/远距/多怪）优先规避"
        default_hp, base_dps = _MOB_BASE_THREAT.get(name, (20.0, 4.0))
        raw_enemy += max(4.0, _num(mob.get("health"), default_hp)) * base_dps

    enemy_power = round(raw_enemy * (1.0 + 0.65 * max(0, len(hostiles) - 1)), 2)
    win_ratio = round(self_power / max(1.0, enemy_power), 3)
    reason = (
        force_reason if force_flee else
        f"无盾面对 {len(hostiles)} 只敌怪群殴（战力比 {win_ratio:.2f}）" if len(hostiles) >= 2 and not shield else
        f"我方战力 {self_power:.1f} vs 敌方 {enemy_power:.1f}（比值 {win_ratio:.2f}）"
    )
    return CombatPowerAssessment(self_power, enemy_power, win_ratio, weapon, fb_weapon, shield, len(hostiles), force_flee, reason)


def _cell_passable(terrain: SkillTerrain, cell: tuple[int, int, int]) -> bool:
    x, y, z = cell
    return (terrain.is_air(cell) and terrain.is_air((x, y + 1, z))
            and (floor := terrain.geometry_name((x, y - 1, z))) not in AIR
            and bool(floor) and floor not in _HAZARD_BLOCKS)


def evaluate_evasion_feasibility(ex: "Executor", state: "State", hostiles: Sequence[Mapping[str, Any]]) -> EvasionAssessment:
    """评估当前环境与生理状态下能否成功甩脱敌对生物。"""
    st = _state_snapshot(state)
    can_sprint = _num(st.get("food"), 20.0) > 6.0
    pos = st.get("pos")
    dim = str(st.get("dimension") or "overworld")
    client = getattr(ex, "client", None)

    open_dirs = 0
    if isinstance(pos, (list, tuple)) and len(pos) >= 3 and client is not None and hasattr(client, "get_block"):
        fx, fy, fz = math.floor(float(pos[0])), math.floor(float(pos[1])), math.floor(float(pos[2]))
        directions = [[(fx + dx, fy + dy, fz + dz) for dy in (0, 1, -1)]
                      for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        cache = voxel_cache_for(state)
        terrain = SkillTerrain(
            ex, standing_cells(chain.from_iterable(directions)),
            fallback=lambda cell: cache.get_block(client, cell, dimension=dim,
                                                  force=issubclass(type(client), Client)),
        )
        open_dirs = sum(any(_cell_passable(terrain, cell) for cell in direction) for direction in directions)
        if terrain.used_section:
            card_hit("C-489", "撤离评估一次读取四向三层站位")
    else:
        open_dirs = 2

    has_fast = any(bare(m.get("name")).strip().lower() in FAST_PURSUIT_MOBS for m in hostiles)
    in_water = bool(st.get("in_water") or st.get("submerged"))
    score = round(max(0.0, min(1.0, (0.55 if open_dirs >= 2 else (0.30 if open_dirs == 1 else 0.0))
                               + (0.35 if can_sprint else 0.0) + (0.15 if not has_fast else 0.0)
                               - (0.35 if in_water else 0.0))), 2)

    if open_dirs == 0:
        return EvasionAssessment(False, score, open_dirs, can_sprint, "四周无干地退路（矿洞死角或墙体围堵）")
    if not can_sprint and has_fast:
        return EvasionAssessment(False, score, open_dirs, can_sprint, "饱食度<=6无法疾跑且遭遇高速/远程怪难甩脱")
    if in_water and has_fast:
        return EvasionAssessment(False, score, open_dirs, can_sprint, "水中移速受限且遭遇高速怪难甩脱")
    return EvasionAssessment(True, score, open_dirs, can_sprint, f"存在 {open_dirs} 条干地退路且可脱离（评分 {score:.2f}）")


def observe_nearby_hostiles(
    ex: "Executor", state: "State", *, radius: float = 10.0, require_entities: bool = False,
) -> list[dict[str, Any]]:
    return _observe_nearby_hostiles(getattr(ex, "client", None), state, radius=radius,
                                   require_entities=require_entities)


def _observe_nearby_hostiles(client, state: "State", *, radius: float, require_entities: bool):
    """只读采集半径内敌对生物，缺失实体接口时退化使用 `/status.nearest_hostile`。"""
    st = _state_snapshot(state)
    pos = st.get("pos")
    origin = (float(pos[0]), float(pos[1]), float(pos[2])) if isinstance(pos, (list, tuple)) and len(pos) >= 3 else (0.0, 0.0, 0.0)
    out: list[dict[str, Any]] = []
    nearest = st.get("nearest_hostile")
    filtered_nearest = False
    if client is not None and hasattr(client, "get_entities"):
        cache_scan = require_entities and needs_lower_melee_observation(st)
        if cache_scan:
            scope, observed_at = state.world_scope(), time.monotonic()
        try:
            resp = (client.get_entities(radius=math.ceil(radius), types=["hostile"]) if require_entities
                    else client.get_entities(radius=math.ceil(radius)))
        except Exception:
            if require_entities:
                raise
            resp = None
        entities = resp.get("entities") if isinstance(resp, Mapping) else None
        if require_entities and not isinstance(entities, list):
            raise ApiError("internal", "缺少实体扫描结果")
        if cache_scan and resp.get("ready") is not False:
            state.record_entity_observation(scope, observed_at, pos, radius, ("hostile",), entities)
        if entities:
            for ent in entities:
                if not isinstance(ent, Mapping) or ent.get("type") != "hostile":
                    continue
                health = ent.get("health")
                if isinstance(health, (int, float)) and not isinstance(health, bool) and health <= 0:
                    continue
                epos = ent.get("pos")
                dist = (math.dist(origin, (float(epos[0]), float(epos[1]), float(epos[2])))
                        if isinstance(epos, (list, tuple)) and len(epos) >= 3 else _num(ent.get("dist"), 99.0))
                if dist <= radius:
                    if lower_melee_out_of_reach(state, st, ent, max_hurt_age_s=30.0 if require_entities else 4.0):
                        card_hit("C-481", "清怪扫描排除脚下纯近战怪" if require_entities else "战术评估排除脚下纯近战怪")
                        if isinstance(nearest, Mapping) and ent.get("id") is not None:
                            filtered_nearest |= ent["id"] == nearest.get("id")
                        continue
                    out.append({**ent, "dist": dist if require_entities else round(dist, 2)})
    elif require_entities:
        raise ApiError("internal", "实体接口不可用")
    if not out and not require_entities and not filtered_nearest:
        if isinstance(nearest, Mapping) and nearest.get("name") and _num(nearest.get("dist"), 99.0) <= radius:
            if lower_melee_out_of_reach(state, st, nearest):
                card_hit("C-481", "无扫描结果时也排除已知在脚下的近战怪")
            else:
                out.append(dict(nearest))
    out.sort(key=lambda e: _num(e.get("dist"), 99.0))
    return out


def _relog_is_day(state: "State") -> Optional[bool]:
    st = state.st
    is_day = st.get("is_day")
    if isinstance(is_day, bool):
        return is_day
    if (tod := _num(st.get("time_of_day"), -1)) >= 0:
        return not (state.config.night_start <= tod % 24000 < state.config.night_end)
    return None


def melee_height_separated(name: str, origin, target) -> bool:
    # Ranged, climbing and flying mobs can threaten across an open height difference.
    return name in _LEVEL_BOUND_MELEE and abs(origin[1] - target[1]) > 2.5


def _contact_cover_rays(st: Mapping, target) -> list[list[Cell]]:
    x, y, z = point3(target)
    eye = eye_pos(st)
    return [voxel_line_cells(eye, (x, y + offset, z))[1:-1] for offset in (0.5, 1.5)]


def contact_threat_behind_cover(client, state: "State", st: dict, mob: Mapping) -> bool:
    if (bare(mob.get("name")) in _RELOG_THROUGH_COVER_MOBS
            or not callable(getattr(client, "get_block", None))):
        return False
    try:
        rays = _contact_cover_rays(st, mob.get("pos"))
        if not all(rays):
            return False
        blocks = terrain_blocks(
            client, chain.from_iterable(rays), reason="复核近敌与站位之间的整块地形",
            cache=voxel_cache_for(state), dimension=str(st.get("dimension") or "overworld"),
            max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S,
        )
    except Replan:
        return False
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return False
    return all(any(bare(blocks.get(cell, {}).get("name")) in _RELOG_ROCK_COVER for cell in ray) for ray in rays)


def _relog_hostile_blocked(ex: "Executor", st: Mapping, mob: Mapping, *, reopened_mine: bool = False) -> bool:
    name = mob["name"]
    if name in _RELOG_THROUGH_COVER_MOBS:
        return False
    if name == "creeper" and mob["dist"] <= 4.5:
        return False
    try:
        _, y, _ = point3(mob.get("pos"))
        dy = y - feet_pos(st)[1]
        if abs(dy) < 4.0 and not (reopened_mine and dy <= -3.0):
            return False
        rays = _contact_cover_rays(st, mob.get("pos"))
    except Replan:
        return False
    # Only known whole-block cover counts. A missing block read is not cover.
    terrain = SkillTerrain(ex, chain.from_iterable(rays))
    blocked = all(any(terrain.geometry_name(cell) in _RELOG_ROCK_COVER for cell in ray) for ray in rays)
    if blocked and abs(dy) < 4.0:
        card_hit("C-646", "矿道拆封完成，双视线隔岩的下层敌怪不触发重连")
    return blocked


def observe_active_relog_hostiles(
    ex: "Executor", state: "State", *, reopened_mine: bool = False,
) -> list[dict[str, Any]]:
    """清场前后都要求实体查询成功；nearest_hostile 和 likely_attacker 均不能证明中立怪已激怒。"""
    hostiles = observe_nearby_hostiles(ex, state, radius=RELOG_HOSTILE_RADIUS, require_entities=True)
    st = state.st
    is_day = _relog_is_day(state)
    attacker = state.confirmed_hurt_entity(max_age_s=30.0)
    active = []
    for mob in hostiles:
        name = mob["name"] = bare(mob.get("name")).strip().lower()
        if not (attacker and _same_hostile(mob, attacker)):
            if name in _RELOG_NEUTRAL_MOBS or (name == "spider" and is_day is not False):
                continue
            if _relog_hostile_blocked(ex, st, mob, reopened_mine=reopened_mine):
                if name in NEVER_MELEE_MOBS:
                    card_hit("C-717", "异层高危怪被整块地形遮挡，不计入重连威胁")
                else:
                    card_hit("C-868", "异层敌怪的双视线均被整块地形遮挡，不计入重连威胁")
                continue
        if (type(mob.get("id")) is int and state.flee_threat_held((name, mob["id"]), time.monotonic())
                and not safety_flee_required(state, st, ex.client, rows=hostiles)):
            continue
        active.append(mob)
    return active


def _has_relog_stock(ex: "Executor", state: "State") -> bool:
    inv = state.refresh_inventory(ex.client) if state.inventory_dirty else state.inventory
    for item in chain(inv.get("items") or (), (inv.get("armor") or {}).values(),
                      (inv.get("held"), inv.get("offhand"))):
        if not isinstance(item, Mapping) or _num(item.get("count"), 1.0) <= 0:
            continue
        name = bare(item.get("name"))
        if name in _RELOG_STOCK_ITEMS or name.endswith(_RELOG_STOCK_SUFFIX):
            return True
    return False


def should_relog_clear_hostiles(
    ex: "Executor", state: "State", target_goal_id: Optional[str], *, target_mob: str = "",
    escape_failed: bool = False, stalled_flee: bool = False,
) -> Optional[HostileRelog]:
    """Only spend a reconnect to protect useful stock or avoid a close creeper."""
    from .mine_shelter import mine_transition_relog_protected, on_reopened_mine_tread

    if state.is_in_sealed_shelter() or mine_transition_relog_protected(state, state.st):
        return None
    hostiles = observe_active_relog_hostiles(ex, state, reopened_mine=on_reopened_mine_tread(state, state.st))
    if any(mob["name"] == "phantom" for mob in hostiles):
        # 盘旋中的幻翼不参与任何重连门槛，包括合围和逃生失败。
        hurt = state.get_recent_hurt() or {}
        attacker = hurt.get("source_entity") or {}
        attacker_id = attacker.get("id") if bare(attacker.get("name")) == "phantom" else None
        player_y = state.pos[1]
        active = []
        for mob in hostiles:
            if mob["name"] == "phantom" and (attacker_id is None or mob.get("id") != attacker_id):
                pos = mob.get("pos") or ()
                if not (mob["dist"] <= 6.0 and len(pos) >= 3 and pos[1] - player_y <= 3.0):
                    card_hit("C-338", "未近身且未致伤的幻翼不计入重连威胁")
                    continue
            active.append(mob)
        hostiles = active

    trigger = _choose_hostile_relog(ex, state, hostiles, target_goal_id, target_mob, escape_failed,
                                    stalled_flee=stalled_flee)
    if (trigger is not None and 0 < len(hostiles) <= 2 and state.hp >= 12
            and all(mob["name"] in _EQUIPPED_COUNTER_MOBS for mob in hostiles)
            and (state.count("iron_sword") or bare((state.inventory.get("held") or {}).get("name")) == "iron_sword")
            and has_equipped_armor(state)):
        card_hit("C-1343", "原 C-1315：铁剑和护甲齐备，1–2 只普通怪留在游戏内处置")
        return None
    if trigger is not None and not escape_failed and equipped_counterattack(ex.client, state) is not None:
        return None  # The safety dispatcher can handle these hostiles without reconnecting.
    if trigger is not None and not any(
        mob["name"] == "creeper" and mob["dist"] <= _RELOG_CREEPER_RANGE for mob in hostiles
    ) and not _has_relog_stock(ex, state):
        card_hit("C-391", f"无值得保全的物资且无近身苦力怕，跳过重连清怪 ({trigger.reason})")
        return None
    return trigger


def _choose_hostile_relog(
    ex: "Executor", state: "State", hostiles: list[dict[str, Any]], target_goal_id: Optional[str],
    target_mob: str, escape_failed: bool, *, stalled_flee: bool,
) -> Optional[HostileRelog]:
    """目标怪仍计入原有宽域合围，个体与近距双怪触发只看非目标怪。"""
    if len(hostiles) >= 3:
        px, _, pz = state.pos
        quadrants = set()
        for mob in hostiles:
            pos = mob.get("pos")
            if pos:
                dx, dz = pos[0] - px, pos[2] - pz
                if dx or dz:
                    quadrants.add((dx >= 0, dz >= 0))
        return HostileRelog("surrounded" if len(quadrants) >= 3 else "hostile_count", hostiles)

    if len(hostiles) == 1:
        only = hostiles[0]
        if (only["name"] in _RELOG_ORDINARY_MOBS and only["dist"] > 8.0
                and state.hp >= 12.0 and _relog_is_day(state) is True):
            return None

    goals = (target_goal_id or "").split(",")
    threats = [
        mob for mob in hostiles
        if mob["name"] != target_mob
        and not any(mob["name"] in _RELOG_GOAL_TARGETS.get(gid.strip(), ()) for gid in goals)
    ]
    if escape_failed:
        for mob in threats:
            if mob["dist"] <= RELOG_ESCAPE_RADIUS:
                return HostileRelog("escape_failed", hostiles, mob["name"])
    if stalled_flee and 0 < state.hp <= state.config.hp_crit:
        for mob in threats:
            if mob["name"] in RANGED_MOBS and RELOG_ESCAPE_RADIUS < mob["dist"] <= RELOG_HOSTILE_RADIUS:
                card_hit("C-343", "残血同格脱敌两败，已复核 10–14m 主动远程威胁，允许重连清场")
                return HostileRelog("escape_failed", hostiles, mob["name"])

    if threats and state.hp <= 10.0:
        recently_hurt = state.get_recent_hurt(max_age_s=15.0)
        for mob in threats:
            name = mob["name"]
            if mob["dist"] <= (10.0 if name in RANGED_MOBS else 6.0):
                if recently_hurt:
                    return HostileRelog("low_hp_hostile", hostiles, name)
                power = evaluate_combat_power(state, (mob,))
                if power.force_flee or power.win_ratio < _RELOG_MIN_WIN_RATIO:
                    return HostileRelog("low_hp_hostile", hostiles, name)

    if len(threats) >= 2:
        close_mobs = [mob for mob in threats if mob["dist"] <= 8.0]
        if len(close_mobs) >= 2:
            power = evaluate_combat_power(state, close_mobs)
            if power.force_flee or power.win_ratio < _RELOG_MIN_WIN_RATIO:
                return HostileRelog("hostile_count", hostiles)

    close_threat = ""
    for mob in threats:
        name, dist = mob["name"], mob["dist"]
        if name in NEVER_MELEE_MOBS and (name != "creeper" or dist <= _RELOG_CREEPER_RANGE):
            return HostileRelog("unwinnable_hostile", hostiles, name)
        if dist <= 8.0:
            power = evaluate_combat_power(state, (mob,))
            if power.force_flee or power.win_ratio < _RELOG_MIN_WIN_RATIO:
                close_threat = name
    if close_threat and not evaluate_evasion_feasibility(ex, state, hostiles).can_evade:
        return HostileRelog("unwinnable_hostile", hostiles, close_threat)
    return None


def _offhand_name(state: "State", st: Mapping[str, Any]) -> str:
    offhand = st["offhand"] if "offhand" in st else (state.inventory or {}).get("offhand")
    return bare(offhand.get("name")) if isinstance(offhand, Mapping) else ""


def _set_shield_posture(ex: "Executor", state: "State", active: bool) -> bool:
    """§4.11 不占动作锁的盾牌举盾/收盾；死亡或旧网关不支持时静默降级。"""
    posture = getattr(ex, "posture", None)
    if (not active and _state_snapshot(state).get("alive") is False) or not callable(posture):
        return False
    try:
        res = posture(shield=active)
        return bool(res.get("blocking", active)) if isinstance(res, Mapping) else active
    except (ApiError, Replan, AttributeError):
        return False


def _look_at_mob(ex: "Executor", target: Mapping[str, Any]) -> None:
    look = getattr(ex, "look", None)
    if not callable(look):
        return
    try:
        if target.get("id") is not None:
            look(entity_id=target["id"])
        elif isinstance(target.get("pos"), (list, tuple)) and len(target["pos"]) >= 3:
            epos = target["pos"]
            look(pos=[float(epos[0]), float(epos[1]) + 0.9, float(epos[2])])
    except (ApiError, Replan, AttributeError):
        pass


def recent_hurt_attacker_id(state: "State") -> Optional[int]:
    """从最近事件流提取最新一次受击的攻击者实体 ID（遇到 spawn/death 即止）。"""
    events = getattr(state, "events", None)
    if not events:
        return None
    for idx, ev in enumerate(reversed(events)):
        if idx >= 20 or not isinstance(ev, Mapping):
            break
        etype = ev.get("type")
        if etype in ("spawn", "death"):
            break
        if etype == "hurt":
            for key in ("source_entity", "likely_attacker"):
                src = ev.get(key)
                if isinstance(src, Mapping) and isinstance(src.get("id"), int) and not isinstance(src.get("id"), bool):
                    return int(src["id"])
            return None
    return None


def shield_guard_yaw(
    player_pos: Any,
    hostiles: Sequence[Mapping[str, Any]],
    *,
    preferred_attacker_id: Optional[int] = None,
) -> Optional[float]:
    """计算面向敌群的最优举盾 yaw（多怪取威胁加权角平分线，前后夹击时锁定最高危目标/偷袭者）。"""
    if not isinstance(player_pos, (list, tuple)) or len(player_pos) < 3:
        return None
    px, pz = float(player_pos[0]), float(player_pos[2])
    wx, wz = 0.0, 0.0
    best_weight, best_vec = 0.0, None

    for mob in hostiles:
        if not isinstance(mob, Mapping):
            continue
        epos = mob.get("pos")
        if not isinstance(epos, (list, tuple)) or len(epos) < 3:
            continue
        dx, dz = float(epos[0]) - px, float(epos[2]) - pz
        d = math.hypot(dx, dz)
        if d < 1e-6:
            continue
        name = bare(mob.get("name")).strip().lower()
        if name == "creeper" and d <= 7.0:
            w = 5.0 / max(1.0, d)
        elif name in RANGED_MOBS and d <= 16.5:
            w = 3.5 / max(1.5, d)
        elif d <= 8.5:
            w = 2.0 / max(1.0, d)
        else:
            continue
        if preferred_attacker_id is not None and mob.get("id") == preferred_attacker_id:
            w *= 2.5
        ux, uz = dx / d, dz / d
        wx += ux * w
        wz += uz * w
        if w > best_weight:
            best_weight, best_vec = w, (ux, uz)

    if best_vec is None:
        return None
    # 前后 180° 夹击导致向量抵消时，放弃指向空侧方，改锁最高威胁单目标确保 100% 格挡主威胁
    if math.hypot(wx, wz) < 0.25 * best_weight:
        wx, wz = best_vec
    return math.atan2(-wx, -wz)


def _look_for_shield(
    ex: "Executor",
    player_pos: Any,
    hostiles: Sequence[Mapping[str, Any]],
    fallback_target: Mapping[str, Any],
    *,
    preferred_attacker_id: Optional[int] = None,
) -> None:
    if len(hostiles) > 1 or preferred_attacker_id is not None:
        yaw = shield_guard_yaw(player_pos, hostiles, preferred_attacker_id=preferred_attacker_id)
        if yaw is not None and callable(getattr(ex, "look", None)):
            try:
                ex.look(yaw=yaw, pitch=0.0)
                return
            except (ApiError, Replan, AttributeError):
                pass
    _look_at_mob(ex, fallback_target)


def _split_hostile_rings(
    all_hostiles: Sequence[dict[str, Any]], *, melee_radius: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    near = [e for e in all_hostiles if _num(e.get("dist"), 99.0) <= melee_radius]
    outer_ranged = [
        e for e in all_hostiles
        if _num(e.get("dist"), 99.0) > melee_radius and bare(e.get("name")).strip().lower() in RANGED_MOBS
    ]
    return near, outer_ranged


def _refresh_st(ex: "Executor", state: "State") -> dict[str, Any]:
    return state.refresh_status(ex.client, max_age_s=0) if hasattr(state, "refresh_status") else _state_snapshot(state)


def _dry_fight_floor(block: dict) -> bool:
    info = BLOCK_TABLE.get(bare(block.get("name")))
    return (info is not None and info.collision == "block" and not info.fluid and not info.danger
            and is_safe_solid_floor(block) and not matches_fluid(block, _COUNTERATTACK_WATER))


def _dry_close_gap(columns: Sequence[Cell], start_y: int, target_y: int, top_y: int,
                   blocks: dict[Cell, dict]) -> bool:
    """Check a direct corridor, not an assumed detour by the gateway pathfinder."""
    def clear(cell: Cell) -> bool:
        block = blocks.get(cell, {})
        return is_clear_space(block) and not matches_fluid(block, _COUNTERATTACK_WATER)

    y = start_y
    for x, _, z in columns:
        if not clear((x, y + 1, z)):
            return False
        if not clear((x, y, z)):
            if (y >= top_y or not _dry_fight_floor(blocks.get((x, y, z), {}))
                    or not clear((x, y + 2, z))):
                return False
            y += 1
            continue
        # Scan down through clear space only; a pool or a >2-block drop is not a tread.
        for next_y in range(y, max(y - 2, start_y - 2) - 1, -1):
            floor = (x, next_y - 1, z)
            if _dry_fight_floor(blocks.get(floor, {})):
                y = next_y
                break
            if not clear(floor):
                return False
        else:
            return False
    return y == target_y


def _counterattack_terrain_blocked(
    client, state: "State", st: dict, target: Mapping[str, Any], *, fresh: bool = False,
    equipped: bool = False,
) -> str:
    """Return the reason to refuse a melee counterattack, or empty if terrain permits it."""
    try:
        start, end = feet_pos(st), point3(target.get("pos"), label="敌怪脚底坐标")
    except Replan:
        return "反击缺少可靠的双方站位"
    sx, sy, sz = block_cell(start)
    tx, ty, tz = block_cell(end)
    start_cell, target_cell = (sx, sy, sz), (tx, ty, tz)
    endpoints = tuple(standing_cells((start_cell, target_cell)))
    approach = _num(target.get("dist"), 3.0) > _COUNTERATTACK_REACH and (
        not equipped or bare(target.get("name")) == "skeleton"
    )
    deep_drop = start[1] - end[1] > 2.0
    columns = voxel_line_cells(start, (end[0], start[1], end[2]))[1:] if approach and not deep_drop else ()
    top_y = max(sy, ty) + 1
    corridor = ((x, y, z) for x, _, z in columns for y in range(sy - 3, top_y + 2))
    rim = ((sx + dx, y, sz + dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
           for y in range(sy - 3, sy + 1)) if equipped else ()
    rays = (
        [voxel_line_cells(eye_pos(st), (end[0], end[1] + dy, end[2]))[1:-1] for dy in (0.5, 0.8)]
        if equipped and not approach else ()
    )
    if not callable(getattr(client, "get_block", None)):
        return "反击缺少可靠的地形观测"
    blocks = terrain_blocks(
        client, chain(endpoints, corridor, rim, chain.from_iterable(rays)), cache=voxel_cache_for(state),
        dimension=str(st.get("dimension") or "overworld"),
        reason="反击前核验双方站位与近战接近路线", need_props=WATERLOGGABLE_OR_SNOW_PROPS,
        force=fresh, max_age_s=0 if fresh else READ_ONLY_TERRAIN_MAX_AGE_S, opaque=False,
    )
    if any(matches_fluid(blocks.get(cell), _COUNTERATTACK_WATER) for cell in endpoints):
        return "反击站位有水，留在干地规避"
    target_floor = blocks.get((tx, ty - 1, tz), {})
    if equipped:
        if not _dry_fight_floor(blocks.get((sx, sy - 1, sz), {})) or any(
            not any(_dry_fight_floor(blocks.get((sx + dx, sy - drop, sz + dz), {}))
                    for drop in (0, 1, 2, 3))
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ):
            return "反击站位临崖或未确认承重"
        if not _dry_fight_floor(target_floor) or deep_drop:
            return "敌怪未在可反击的干燥实底上"
        if rays and not any(all(is_clear_space(blocks.get(cell, {})) for cell in ray) for ray in rays):
            return "敌怪与反击站位之间没有通视"
    if (not equipped and bare(target.get("name")) == "drowned"
            and (end[1] < 63.0 or not _dry_fight_floor(target_floor))):
        return "溺尸低于海平面或未站在干燥实底上"
    if any(bare(blocks.get(cell, {}).get("name")) in ("", OCCLUDED, "unknown") for cell in endpoints):
        return "反击缺少可靠的地形观测"
    if approach and (deep_drop or not _dry_fight_floor(blocks.get((sx, sy - 1, sz), {}))
                     or not _dry_close_gap(columns, sy, ty, top_y, blocks)):
        return "近战接近路线未证实干燥可站，或存在超过两格的落差"
    return ""


def equipped_counter_sword(state: "State", st: Mapping[str, Any]) -> str | None:
    if _num(st.get("armor_points"), -1.0) == 0 or not has_equipped_armor(state):
        return None
    return _best_owned(state, st, _EQUIPPED_COUNTER_SWORDS)[0]


def _equipped_counter_ready(state: "State", st: Mapping[str, Any], *, hp_floor: float) -> bool:
    intent = state.safety_intent
    kind = intent.get("kind") if isinstance(intent, Mapping) else intent
    return (
        st.get("ready") is not False and st.get("alive") is not False and st.get("on_ground") is True
        and _num(st.get("health"), 0.0) >= hp_floor and not state.in_safe_mode
        and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle", "is_sleeping"))
        and not state.has_contact_fire(st) and state.get_in_wall() is None
        and kind != "void_risk" and not state.support.get("risk")
    )


def _engaging_hostiles(all_hostiles: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [h for h in all_hostiles if _num(h.get("dist"), math.inf) <= 10.0
            or bare(h.get("name")) in _EQUIPPED_OUTER_THREATS]


def _equipped_counter_group(hostiles: Sequence[Mapping[str, Any]]) -> bool:
    return 1 <= len(hostiles) <= 2 and all(
        type(h.get("id")) is int and bare(h.get("name")) in _EQUIPPED_COUNTER_MOBS for h in hostiles
    )


def _scan_counter_hostiles(client, state: "State") -> list[dict[str, Any]] | None:
    if not callable(getattr(client, "get_entities", None)):
        return None
    try:
        return _observe_nearby_hostiles(client, state, radius=_EQUIPPED_COUNTER_SCAN, require_entities=True)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return None


def equipped_counterattack(client, state: "State", *, fresh: bool = False,
                           continuing: bool = False) -> TacticalDecision | None:
    """Dispatch only on an observed small group and a dry, supported fighting position."""
    st = state.snapshot()
    if not _equipped_counter_ready(state, st, hp_floor=8 if continuing else 10) or not (
        sword := equipped_counter_sword(state, st)
    ):
        return None
    seen = _scan_counter_hostiles(client, state)
    if seen is None:
        return None
    hostiles = [mob for mob in _engaging_hostiles(seen) if not safety_mob_screened(state, st, mob, client=client)]
    threat = safety_proximity_hostile(state, st, client=client)
    if not _equipped_counter_group(hostiles) or (threat and not any(_same_hostile(h, threat) for h in hostiles)):
        return None
    target = next((mob for mob in hostiles if mob["dist"] <= _COUNTERATTACK_REACH), hostiles[0])
    if target["dist"] > 7.0 or _counterattack_terrain_blocked(client, state, st, target, fresh=fresh, equipped=True):
        return None
    return TacticalDecision(
        "fight", sword, target, evaluate_combat_power(state, hostiles),
        EvasionAssessment(False, 0.0, 0, False, "装备齐备的近敌自卫"),
        "铁剑或更好、已穿甲，反击一至两只常见敌怪",
    )


def decide_combat_or_flee(
    ex: "Executor", state: "State", *, radius: float = 10.0, stalled: bool = False,
    locked_target_id: int | None = None,
) -> TacticalDecision:
    """综合双方战力与躲避可行性，决定当下反杀 (`fight`) 或躲避 (`flee`)。"""
    st = _state_snapshot(state)
    if stalled:
        radius = STALLED_FLEE_STRIKE_RANGE if locked_target_id is None else STALLED_FLEE_TRACK_RANGE
        seen = [mob for mob in observe_nearby_hostiles(ex, state, radius=6.0, require_entities=True)
                if not safety_mob_screened(state, st, mob, client=ex.client)]
        close = [mob for mob in seen if mob["dist"] <= STALLED_FLEE_STRIKE_RANGE]
        target = next((mob for mob in seen
                       if stalled_flee_kind(mob, radius=STALLED_FLEE_TRACK_RANGE) == "creeper"), None)
        if target is None:
            target = next((mob for mob in seen if mob.get("id") == locked_target_id
                           and stalled_flee_kind(mob, radius=radius) == "melee"), None)
        if target is None:
            target = next((mob for mob in close if stalled_flee_kind(mob, radius=STALLED_FLEE_STRIKE_RANGE)
                           == "melee"), None)
            if target is not None and target["dist"] > STALLED_FLEE_CONTACT_RANGE:
                card_hit("C-1303", "实测近战怪已在有界自保射程，不因旧 3 格门槛跳过")
        power = evaluate_combat_power(state, close)
        evasion = EvasionAssessment(False, 0.0, 0, False, "连续两次撤离未产生有效位移")
        # A stalled retreat waives the win-ratio floor, not hard danger vetoes.
        if (target is not None and stalled_flee_kind(target, radius=radius) == "melee"
                and not power.force_flee and not safety_counter_veto(state, st, ex.client, rows=seen)
                and (weapon := best_melee_weapon(state, st) or best_pickaxe(state)) is not None):
            card_hit("C-1514", f"撤退停滞后用 {weapon} 反击单只近战怪")
            return TacticalDecision("fight", weapon, target, power, evasion, evasion.reason)
        return TacticalDecision("flee", None, target, power, evasion, evasion.reason)
    all_hostiles = [mob for mob in observe_nearby_hostiles(ex, state, radius=max(radius, 16.0))
                    if not safety_mob_screened(state, st, mob, client=ex.client)]
    hostiles, outer_ranged = _split_hostile_rings(all_hostiles, melee_radius=radius)
    outer_creepers = [
        e for e in all_hostiles
        if _num(e.get("dist"), 99.0) > radius and bare(e.get("name")).strip().lower() == "creeper"
    ]
    power = evaluate_combat_power(state, hostiles)
    evasion = evaluate_evasion_feasibility(ex, state, hostiles)
    target, hp = (hostiles[0] if hostiles else None), _num(st.get("health"), 20.0)

    if target is None or target.get("id") is None:
        return TacticalDecision("flee", None, target, power, evasion, "未获取可锁定敌怪实体 ID，执行规避")
    if st.get("in_lava") or st.get("submerged") or st.get("in_water"):
        return TacticalDecision("flee", None, target, power, evasion, "身处岩浆或水域，优先上岸脱险")
    if getattr(state, "in_safe_mode", False):
        return TacticalDecision("flee", None, target, power, evasion, "处于安全模式冷却期，禁止恋战")
    if hp < 10.0:
        return TacticalDecision("flee", None, target, power, evasion, f"血量偏低 (hp={hp:.1f}<10)，优先撤离")
    # The legacy tactic must not override the equipped path's terrain and scan vetoes.
    if len(hostiles) >= 3 or equipped_counter_sword(state, st):
        return TacticalDecision("flee", None, target, power, evasion, "多怪或未通过持剑穿甲反击核验")
    if power.force_flee:
        return TacticalDecision("flee", None, target, power, evasion, power.reason)
    if outer_ranged and not power.has_shield:
        r0 = outer_ranged[0]
        return TacticalDecision("flee", None, target, power, evasion,
                                f"16 格内存在远程敌怪 {bare(r0.get('name')) or 'ranged'}({_num(r0.get('dist'), 16.0):.1f}m) 且无盾，禁止原地对砍")
    if outer_creepers and not power.has_shield:
        c0 = outer_creepers[0]
        return TacticalDecision("flee", None, target, power, evasion,
                                f"16 格内存在苦力怕({_num(c0.get('dist'), 16.0):.1f}m) 且无盾，禁止近战恋战防偷袭引爆")

    proactive_hp_floor = 12.0 if (power.has_shield or _armor_multiplier(st) > 1.0) else 14.0
    proactive = (power.best_weapon is not None and hp >= proactive_hp_floor and power.win_ratio >= 1.25
                 and (power.enemy_count == 1 or (power.enemy_count == 2 and power.has_shield)))
    defense_weapon = power.best_weapon or power.fallback_weapon
    defensive = not evasion.can_evade and defense_weapon is not None and power.win_ratio >= 0.75
    if proactive or defensive:
        if blocked := _counterattack_terrain_blocked(getattr(ex, "client", None), state, st, target):
            card_hit("C-1039", f"战术评估拒绝反杀：{blocked}")
            return TacticalDecision("flee", None, target, power, evasion, blocked)
        if proactive:
            return TacticalDecision("fight", power.best_weapon, target, power, evasion,
                                    f"战力占优主动反杀：{power.best_weapon} ({power.reason})")
        return TacticalDecision("fight", defense_weapon, target, power, evasion,
                                f"退路受阻被迫反击（{evasion.reason}；{power.reason}）")

    return TacticalDecision("flee", None, target, power, evasion, f"选择规避：{power.reason}；{evasion.reason}")


def counterattack_hostile(
    ex: "Executor", state: "State", decision: TacticalDecision, *, max_rounds: int = 5, equipped: bool = False,
) -> Generator[dict, None, bool]:
    """有界反击：持盾则在冷却期格挡；按实测失血与战果止损。"""
    if decision.action != "fight" or not decision.weapon or not decision.target or not hasattr(ex, "attack"):
        return False
    target_id = decision.target.get("id")
    if target_id is None:
        return False

    st = state.snapshot() if equipped else _refresh_st(ex, state)
    scope = state.world_scope(), state.connection_epoch
    start_hp = _num(st.get("health"), math.nan)
    if equipped and not _equipped_counter_ready(state, st, hp_floor=8):
        return False
    held_name = bare((st.get("held") or {}).get("name")) if isinstance(st.get("held"), Mapping) else ""
    if held_name != decision.weapon and hasattr(ex, "equip"):
        try:
            yield rec("equip", ex.equip(decision.weapon, "hand"), item=decision.weapon, tactical="counterattack")
        except (ApiError, Replan):
            return False

    offhand = _offhand_name(state, st)
    has_shield = offhand == "shield"
    if not has_shield and offhand != "totem_of_undying" and hasattr(ex, "equip") and (
        decision.power.has_shield or _has_shield(state, st)
    ):
        try:
            receipt = ex.equip("shield", "off-hand")
            has_shield = True
            yield rec("equip", receipt, item="shield", slot="off-hand", tactical="counterattack")
        except (ApiError, Replan):
            pass

    target_name = bare(decision.target.get("name")).strip().lower()
    target_is_ranged = target_name in RANGED_MOBS
    target_is_fast_melee = target_name in ("spider", "cave_spider")
    weapon = bare(decision.weapon)
    cooldown_s = weapon_cooldown_s(weapon)
    shield_raised, last_hit_at = False, 0.0
    older_hp = last_hp = last_target_hp = math.nan
    last_swings = 0.0

    try:
        for round_idx in range(max_rounds):
            can_finish = False
            # 先查已发生的失血，未触发撤离再等冷却并复查。
            checks = (False, True) if round_idx else (True,)
            for ready_to_swing in checks:
                if ready_to_swing and round_idx:
                    wait_attack_cooldown(last_hit_at, max(cooldown_s, 0.85) if (shield_raised and target_is_ranged) else cooldown_s)
                st = _refresh_st(ex, state)
                if "offhand" in st:
                    has_shield = _offhand_name(state, st) == "shield"
                hp_now = _num(st.get("health"), math.nan)
                hard_hp_floor = 8.0 if equipped else (6.0 if round_idx >= 1 and target_is_fast_melee else 10.0)
                if equipped and (scope != (state.world_scope(), state.connection_epoch)
                                 or not _equipped_counter_ready(state, st, hp_floor=hard_hp_floor)
                                 or not equipped_counter_sword(state, st)):
                    return False
                if st.get("alive") is False or hp_now < hard_hp_floor or any(
                    st.get(flag) for flag in ("in_lava", "submerged", "in_water")
                ):
                    return False
                round_loss = last_hp - hp_now
                # 十进制 HP 阈值可能因浮点减法略低于门槛。
                damage_limit = not equipped and (
                    round_loss >= 4.5 - 1e-9 or start_hp - hp_now >= 6.0 - 1e-9
                )
                heavy_loss = not equipped and not has_shield and round_loss >= 3.0 - 1e-9
                two_round_loss = not equipped and not has_shield and older_hp - hp_now >= 4.0 - 1e-9
                if not (ready_to_swing or damage_limit or heavy_loss or two_round_loss):
                    continue

                all_hostiles = (_scan_counter_hostiles(ex.client, state) if equipped
                                else observe_nearby_hostiles(ex, state, radius=16.0))
                if all_hostiles is None:
                    return False
                hostiles, outer_ranged = _split_hostile_rings(all_hostiles, melee_radius=10.0)
                if equipped:
                    hostiles = _engaging_hostiles(all_hostiles)
                    if not _equipped_counter_group(hostiles):
                        return False
                if not hostiles:
                    return True
                if (len(hostiles) >= 3 or (outer_ranged and not has_shield)
                        or any(bare(h.get("name")).strip().lower() == "creeper" and _num(h.get("dist"), 99.0) <= 6.5 for h in hostiles)):
                    return False
                # 落单高速蜘蛛且无远程支援时，保留 6..10 HP 的补刀窗口。
                if not equipped and hp_now < 10.0 and not (
                    round_idx >= 1 and target_is_fast_melee and len(hostiles) == 1 and not outer_ranged
                ):
                    return False

                cur_target = next((h for h in hostiles if h.get("id") == target_id), None)
                if cur_target is None:
                    return not equipped and _num(hostiles[0].get("dist"), 99.0) >= 6.0
                target_hp = _num(cur_target.get("health"), math.nan)
                if not has_shield or damage_limit:
                    damage = last_target_hp - target_hp
                    progress = target_hp > 0 and damage > 0
                    # §4.6 的 hits 是挥击次数；用同一目标实测掉血估算每次挥击伤害。
                    can_finish = (progress and last_swings > 0 and target_hp * last_swings <= damage
                                  and len(hostiles) == 1 and _num(cur_target.get("dist"), 99.0) <= 3.2)
                    if (heavy_loss and not progress) or (two_round_loss and not can_finish):
                        return False
                    if damage_limit and not can_finish:
                        card_hit("C-757", "反杀达到单轮或累计失血上限且未到补刀窗口，转撤离")
                        return False

            dist = _num(cur_target.get("dist"), 3.0)
            if dist > 7.0:
                return False
            if blocked := _counterattack_terrain_blocked(ex.client, state, st, cur_target, fresh=True, equipped=equipped):
                card_hit("C-1039", f"执行反击前复核拒绝追击：{blocked}")
                return False
            if dist > _COUNTERATTACK_REACH and (not equipped or target_is_ranged):
                if not hasattr(ex, "move_to"):
                    return False
                if has_shield and target_is_ranged and not shield_raised:
                    _look_for_shield(ex, st.get("pos"), all_hostiles, cur_target,
                                     preferred_attacker_id=recent_hurt_attacker_id(state))
                    shield_raised = _set_shield_posture(ex, state, True)
                elif shield_raised and not target_is_ranged:
                    shield_raised = _set_shield_posture(ex, state, False)
                tpos = list(cur_target["pos"])  # 已由地形复核确认坐标有效
                try:
                    try:
                        mv = ex.move_to(pos=tpos, rng=2, timeout=4.0, retries=0, stop_on=("death",))
                    except TypeError:
                        mv = ex.move_to(pos=tpos, rng=2)
                    if equipped:
                        card_hit("C-1305", "沿已核验干路贴近骷髅，再走原地挥击")
                    yield rec("move_to", mv, tactical="close_gap")
                except (ApiError, Replan):
                    return False
                if equipped:
                    continue  # Refresh the full group and the arrived stance before swinging.
                st = _refresh_st(ex, state)
                if st.get("alive") is False or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava")):
                    return False

            if shield_raised:
                shield_raised = _set_shield_posture(ex, state, False)

            single_swing = has_shield and (target_is_ranged or weapon.endswith("_axe"))
            if (has_shield and not single_swing and not can_finish and weapon.endswith("_sword")
                    and _num(st.get("armor_points"), 0.0) <= 0):
                single_swing = True
                card_hit("C-757", "无甲持盾以剑反击近战怪，单击后即可重新举盾")
            hit_limit = 1 if equipped or can_finish or single_swing else 2
            try:
                # §4.6 默认追怪并追捡掉落，会绕过上面的接近路线核验。
                res = ex.attack(entity_id=target_id, timeout_ms=1500, max_hits=hit_limit,
                                chase=False, stop_on=("death",), weapon=weapon if equipped else None)
            except (ApiError, Replan) as exc:
                if equipped and (isinstance(exc, ApiError) and exc.kind == FATAL or "抢占" in str(exc)):
                    raise
                if equipped:
                    return False
                msg = str(exc).lower()
                return "not_found" in msg or "gone" in msg or "invalid" in msg
            last_hit_at = time.monotonic()
            if equipped:
                card_hit("C-1305", f"持 {weapon} 穿甲反击 {target_name}，不再直线撤逃")
            yield rec("attack", res, entity_id=target_id, weapon=decision.weapon, reason=decision.reason)
            if isinstance(res, Mapping) and res.get("killed"):
                if equipped:
                    return True  # Caller rechecks and, when needed, engages the second mob.
                nh = _refresh_st(ex, state).get("nearest_hostile")
                return not isinstance(nh, Mapping) or _num(nh.get("dist"), 99.0) >= 6.0
            older_hp, last_hp, last_target_hp = last_hp, hp_now, target_hp
            last_swings = _num(res.get("hits"), 0.0) if isinstance(res, Mapping) else 0.0

            if has_shield:
                _look_for_shield(ex, st.get("pos"), all_hostiles, cur_target,
                                 preferred_attacker_id=recent_hurt_attacker_id(state))
                shield_raised = _set_shield_posture(ex, state, True)
    finally:
        if shield_raised:
            _set_shield_posture(ex, state, False)
    return False


def counterattack_equipped(ex: "Executor", state: "State") -> Generator[dict, None, bool]:
    """Revalidate dispatch and clear at most two targets without chasing melee mobs."""
    scope = state.world_scope(), state.connection_epoch
    for index in range(2):
        decision = equipped_counterattack(ex.client, state, fresh=True, continuing=index > 0)
        if decision is None or not (yield from counterattack_hostile(ex, state, decision, max_rounds=6, equipped=True)):
            return False
        st = _refresh_st(ex, state)
        if scope != (state.world_scope(), state.connection_epoch):
            return False
        threat = safety_proximity_hostile(state, st, filter_neutral=False)
        if (not threat or (_num(threat.get("dist"), 0.0) > 10.0
                           and bare(threat.get("name")) not in _EQUIPPED_OUTER_THREATS)):
            seen = _scan_counter_hostiles(ex.client, state)
            if seen is not None and not _engaging_hostiles(seen):
                return True
    return False
