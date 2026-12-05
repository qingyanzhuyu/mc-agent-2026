"""战略与战术选目标时的运行时门槛；技能执行前仍会重新观测。"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Collection, Mapping, Sequence

from ..cardhit import card_hit
from ..runtime import Replan, is_night_shelter_window
from ..skills.animal_husbandry import ANIMAL_RADIUS as _ANIMAL_RADIUS, FEEDS as _FEEDS, breedable_parent
from ..skills.archaeology_sniffer import _sherd_count
from ..skills.camp_access import withdraw_requests
from ..skills.combat import (
    DeflectSkeletonArrow, HuntMob, ShootMob, _allowed_vanilla_hostiles, _day_shot_candidate, solo_hunt_seen,
)
from ..skills.combat_materials import ARROWS, SWORDS, carried_sword, craftable_arrow_ready, crossbow_shot_ready, ranged_plan
from ..skills.combat_scene import (
    KILL_MOB, MIN_COMBAT_HEALTH, SKELETONS, _aim, _hostile_pack_size, _hostiles_near, _hostiles_near_target, _live_hostile,
    _open_retreat, gate_reason, has_open_field_kit,
)
from ..skills.enchant import _enchant_crafts, _enchant_input, known_enchanting_table
from ..skills.enchant_lapis import enchant_lapis_ores
from ..skills.first_hunt import first_hunt_hint
from ..skills.iron import SmeltIron
from ..skills.iron_gear import first_pick_and_armor_funded, opening_iron_armor
from ..skills.iron_lava import FillLavaBucket
from ..skills.items import AIR, bare
from ..skills.landmark_nav import SURFACE_LAVA_MIN_Y
from ..skills.lodestone import AttuneLodestone, lodestone_chest_supply, lodestone_inputs_ready
from ..skills.mine_return import _ceiling_cells, is_in_known_mine
from ..skills.nether_mining import _durable_pick
from ..skills.nether_portal import cast_scaffold
from ..skills.nether_site import portal_igniter
from ..skills.night_shelter import safe_for_night_work
from ..skills.observations import CachedTerrain
from ..skills.ore_ledger import query_harvestable_memo_ores
from ..skills.portal_frame import PORTAL_FRAME_SIZE
from ..skills.pick_budget import iron_pick_count, iron_pick_reserve
from ..skills.sightline import block_cell, block_center, feet_pos
from ..skills.surface_return import is_underground
from ..skills.deep_dark import GOALS as DEEP_DARK_GOALS, KILL_GOAL, mining_detour_target
from ..skills.survival_camp import SleepInBed, _held_bed, _sleep_window, _wool_bed, dusk_bed_target, nearby_village_bed
from ..skills.survival_farm import (
    BreedAnimal, PlantSeed, breeding_flock_anchor, can_feed_species, local_breeding_supply_radius,
)
from ..skills.t2_overworld import (
    HIVE_OPPORTUNITY_RADIUS, TACTICAL_FISHING_RADIUS, TAMING_ENTITY_TYPES, CatchAquaticMob, HarvestHoneyAndWax,
    MakeSignGlow, SniperDuel, SummonIronGolem, _FISH_SPECIES, _can_craft_campfire, _can_craft_glass_bottle,
    _can_craft_sticks, _count_logs, _count_planks, _has_campfire, observed_taming_target, waxed_copper_nearby,
)
from ..skills.t2_workstations import TrimArmor
from ..skills.t3_biomes import tadpole_source_ready
from ..skills.target import bullseye_kit_ready
from ..skills.t4_quick_exploits import CrafterChain
from ..skills.voxel_cache import voxel_cache_for
from .diamond_push import (
    HIVE_GOALS, IMMEDIATE_OPPORTUNITY_GOALS, LAVA_FOLLOWUP_GOALS, NATURAL_OPPORTUNITY_GOALS,
    READY_SCORE_OPPORTUNITY_GOALS, _surface_blocked,
    hive_opportunity_reason, side_target_confirmed_reachable, tactical_fishing_opportunity_reason,
    diamond_milestone_reached, diamond_pick_available, side_landmark_travel,
)
from .side_goal_prep import dynamic_supplies, lodestone_redstone_available
from .subgoals import tool_ready

if TYPE_CHECKING:
    from ..runtime import State
    from ..skills.world_memo import WorldResourceMemo
    from .goals import GoalSpec


# Piggyback on the existing overworld roadside read, not on menu construction.
OBJECTIVE_ENTITY_TYPES = ("hostile", "spider", "frog", "tadpole", "glow_squid",
                          *TAMING_ENTITY_TYPES, *_FEEDS, *_FISH_SPECIES)
BREED_PAIR_MISSING = "附近没观察到成对动物"
LAVA_OPPORTUNITY_GOALS = LAVA_FOLLOWUP_GOALS | {"lava_bucket"}
DIAMOND_BEFORE_LAVA_GOALS = frozenset({"mine_diamond", "shiny_gear", "prep_diamond_pickaxe"})
SHINY_GEAR_ADVANCEMENT = "minecraft:story/shiny_gear"

# 仅登记使用 combat_scene.gate_reason 默认生命下限的叶技能。
_COMBAT_ACTIONS = {
    "deflect_skeleton_arrow": "挡箭",
    "hunt_mob": "猎怪",
    "shoot_mob": "射箭",
    "fire_crossbow": "弩射",
}

_ARROW_OPPORTUNITY_MOBS = SKELETONS | {"stray", "bogged"}
_DEFLECT_RADIUS = 12  # DeflectSkeletonArrow.run's encounter range.
_BOTTLE_SOURCE_MOBS = frozenset({"pillager", "vindicator"})
_BOTTLE_MOB_RADIUS = 32  # SweepOutpostCaptain's initial entity scan.
_BOTTLE_MOB_MAX_AGE_S = 20
_OUTPOST_RADIUS = 48
_SNIPER_SIGHTING_MAX_AGE_S = 12.0
_SNIPER_CLEARANCE = 13.0  # SniperDuel stops on any hostile within 12 blocks.
_SNIPER_MIN_TARGET_DIST = 16.0  # Leave room to establish the firing stance before the skeleton closes in.
_SNIPER_MAX_HEIGHT_GAP = 8.0
_DIAMOND_LAYER_Y = 20  # C-1529: below this the mine memo already has confirmed lava sources.


def bullseye_opportunity_ready(state: State, status: Mapping[str, Any], memo: WorldResourceMemo) -> bool:
    return bool(iron_pick_count(state)) and bullseye_kit_ready(state, status, memo)


def sniper_opportunity_ready(
    goal: GoalSpec, state: State, status: Mapping[str, Any], memo: WorldResourceMemo,
) -> bool:
    if (state.inventory_dirty or state.world_scope()[0] != "overworld"
            or state.safety_intent or state.active_escape_intent
            or gate_reason(state, status)
            or not safe_for_night_work(state, status, clear_dist=_SNIPER_CLEARANCE)):
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    if state.is_in_sealed_shelter() or is_in_known_mine(state, origin, recorded_only=True):
        return False
    if SniperDuel.blocked(state) and not dynamic_supplies(goal.id, state, memo):
        return False

    radius = goal.args_dict.get("radius", SniperDuel.params["radius"].default)
    rows = memo.recent_objective_entities(state.world_scope(), max_age_s=_SNIPER_SIGHTING_MAX_AGE_S)
    seen = False
    for row in rows:
        if not _live_hostile(row):
            continue
        dist = math.dist(origin, row["pos"])
        if dist < _SNIPER_CLEARANCE:
            return False
        if (bare(row.get("name")) == "skeleton"
                and _SNIPER_MIN_TARGET_DIST <= dist <= radius
                and abs(row["pos"][1] - origin[1]) <= _SNIPER_MAX_HEIGHT_GAP
                and math.hypot(row["pos"][0] - origin[0], row["pos"][2] - origin[2]) <= SniperDuel._max_range):
            seen = True
    if seen:
        # Entity observations don't prove a projectile lane; SniperDuel verifies that live.
        card_hit("C-812", "近场近期实见活骷髅且无近敌，放行狙击")
        return True
    if not (is_night_shelter_window(status) and has_open_field_kit(state)):
        return False
    cache = voxel_cache_for(state)
    terrain = CachedTerrain(cache, "overworld")
    if (all(bare(cache.peek_block(cell, dimension=terrain.dimension).get("name")) in AIR
            for cell in _ceiling_cells(*block_cell(origin)))
            and _open_retreat(terrain, status, origin) is not None):
        card_hit("C-812", "夜间已观察到开阔站位和有承重的短退路，放行就地狙击扫描")
        return True
    return False


def objective_opportunity_reason(goal: GoalSpec, status: Mapping[str, Any]) -> str:
    action = _COMBAT_ACTIONS.get(goal.skill)
    if action is None:
        return ""
    health = status.get("health")
    if type(health) in (int, float) and math.isfinite(health) and health < MIN_COMBAT_HEALTH:
        card_hit("C-316", f"低血量挂起 {goal.id}，不展开其前置")
        return f"当前生命不足 {MIN_COMBAT_HEALTH:g} 点，暂不切入{action}"
    return ""


def _has_hive_opportunity(goal: GoalSpec, state: State, status: Mapping[str, Any], memo: WorldResourceMemo) -> bool:
    return not hive_opportunity_reason(goal, state, status, memo)


def nearby_hostile_observed(
    state: State, status: Mapping[str, Any], memo: WorldResourceMemo, *,
    names: Collection[str], radius: float,
) -> bool:
    """Reuse a near-field hint; the eventual skill acquires its own target."""
    nearest = status.get("nearest_hostile")
    if isinstance(nearest, Mapping) and bare(nearest.get("name")) in names:
        dist = nearest.get("dist")
        if type(dist) in (float, int) and 0 <= dist <= radius:
            return True
    rows = memo.recent_objective_entities(state.world_scope(), max_age_s=20)
    if not rows:
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    return any(_live_hostile(row) and bare(row.get("name")) in names
               and math.dist(origin, row["pos"]) <= radius for row in rows)


def _observed_breeding_species(rows, origin, requested, radius, *, species_radius=None):
    """Yield species with two distinct adult observations within the player's scan radius."""
    peers: dict[str, set[int]] = {}
    for row in rows:
        name = bare(row.get("name"))
        if ((requested != "auto" and name != requested) or not breedable_parent(row)
                or math.dist(origin, row["pos"]) > (species_radius(name) if species_radius else radius)):
            continue
        group = peers.setdefault(name, set())
        if len(group) < 2 and row["id"] not in group:
            group.add(row["id"])
            if len(group) == 2:
                yield name


def _breeding_opportunity_ready(state, status, memo, animal):
    scope = state.world_scope()
    if (scope[0] != "overworld" or status.get("is_day") is not True or status.get("ready") is not True
            or status.get("on_ground") is not True or type(status.get("health")) not in (int, float)
            or status.get("is_sleeping") or state.safety_intent or state.inventory_dirty
            or not safe_for_night_work(state, status, clear_dist=8, min_hp=12)):
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    if _surface_blocked(state, scope[0], origin):
        return False
    rows = memo.recent_objective_entities(scope, max_age_s=30)

    def local_radius(species):
        return local_breeding_supply_radius(state, species)

    for species in _observed_breeding_species(rows, origin, animal, _ANIMAL_RADIUS, species_radius=local_radius):
        card_hit("C-1390", f"实见近场成对 {species}，用随身干草或补一份种子兑现繁殖")
        return True

    if any(can_feed_species(state, status, species)
           for species in _observed_breeding_species(rows, origin, animal, _ANIMAL_RADIUS)):
        if not memo.recent_objective_entities(scope, max_age_s=12):
            card_hit("C-1295", "复用十二至三十秒前实见的可喂双亲")
        return True
    if breeding_flock_anchor(state, status, animal, memo, max_dist=_ANIMAL_RADIUS) is not None:
        return True
    if breeding_flock_anchor(state, status, animal, memo, max_dist=64, carried_feed_only=True) is not None:
        card_hit("C-1295", "携带匹配饲料，放行三十二至六十四格内的已知畜群")
        return True
    return False


def _local_table_supply(state, memo, site, *, reserve_logs=0, sticks=0):
    dim = "overworld"
    if state.count("crafting_table") or any(
        math.dist(site, block_center(pos)) <= 16
        and not memo.is_blocked(pos, dimension=dim, category="station")
        for pos in memo.stations("crafting_table", dimension=dim)
    ):
        return True
    # Campfire setup asks the field-table builder to leave 12 planks. Budget
    # those planks separately: the builder may convert logs to reach that stock.
    table_planks = 4 + 4 * reserve_logs
    return (
        _count_planks(state) + 4 * (_count_logs(state) - reserve_logs) >= table_planks
        and _can_craft_sticks(state, sticks, reserve_logs=reserve_logs, reserve_planks=table_planks)
    )


def _natural_opportunity_ready(goal_id, state, status, memo):
    from .context import is_daytime

    scope = state.world_scope()
    dim = scope[0]
    if (
        dim != "overworld" or is_daytime(state) is not True or is_night_shelter_window(status)
        or status.get("ready") is not True or status.get("on_ground") is not True or status.get("is_sleeping")
        or type(status.get("health")) not in (int, float) or state.safety_intent or state.inventory_dirty
        or f"minecraft:husbandry/{goal_id}" in state.completed_advancements
        or not safe_for_night_work(state, status, clear_dist=8, min_hp=12)
    ):
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    if _surface_blocked(state, dim, origin):
        return False

    if goal_id == "wax_on":
        return bool(state.count("honeycomb") and (
            state.count("copper_block")
            or (state.count("copper_ingot") >= 9 and _local_table_supply(state, memo, origin))
        ))
    if goal_id == "safely_harvest_honey":
        if not _can_craft_glass_bottle(state) or not _can_craft_campfire(state):
            return False
        has_bottle = bool(state.count("glass_bottle"))
        if not has_bottle and not _local_table_supply(state, memo, origin):
            return False
        has_fire = _has_campfire(state)
        for pos in memo.landmarks("bee_nest", dimension=dim):
            center = block_center(pos)
            height = abs(pos[1] - origin[1])
            distance = math.dist(origin, center)
            if (height > 12 or distance > HIVE_OPPORTUNITY_RADIUS or memo.is_blocked(pos, dimension=dim)
                    or memo.is_region_blocked(f"nest_campfire:{dim}", pos)):
                continue
            # A new campfire needs a table at the nest; bottles are crafted before the approach.
            if not (has_fire or _local_table_supply(state, memo, center, reserve_logs=3, sticks=3)):
                continue
            if not has_bottle or height > 8 or distance > 32:
                card_hit("C-1374", "允许用玻璃备瓶，或放行 48 格及高差 12 格内的蜂巢")
            return True
        return False
    return bool(state.count("water_bucket") or state.count("bucket")) and tadpole_source_ready(state, status, memo)


_XP_ORES = ("coal_ore", "lapis_ore", "redstone_ore", "diamond_ore", "emerald_ore", "quartz_ore")


def enchant_preparation_ready(state: State, status: Mapping[str, Any]) -> bool:
    return not state.inventory_dirty and state.count("lapis_lazuli") >= 1 and (
        (status.get("xp_level") or 0) >= 1 or bool(status.get("pos") and query_harvestable_memo_ores(
            state, _XP_ORES, origin=status,
        ))
    )


def enchant_goal_blocker(state: State, status: Mapping[str, Any], memo: WorldResourceMemo) -> str:
    if enchant_preparation_ready(state, status):
        return ""
    if state.inventory_dirty:
        return "附魔前需核对背包"
    if state.count("lapis_lazuli"):
        return "没有附魔经验且附近未观察到可采的经验矿"
    if (memo.has_chest_stock(dimension=state.world_scope()[0])
            and next(withdraw_requests(state, {"lapis_lazuli": 1}), None)):
        card_hit("C-1236", "缺青金石时保留已知箱存补料链")
        return ""
    if ((status.get("xp_level") or 0) >= 1
            and (diamond_pick_available(state) or state.count("diamond") >= 2)
            and enchant_lapis_ores(state, status)):
        card_hit("C-1236", "钻石阶段已有经验和近场可采青金石，开放顺采前置")
        return ""
    return "没有青金石或可取用的已知青金石库存"


def enchant_inputs_ready(state: State, status: Mapping[str, Any]) -> bool:
    """Enough supplies to enchant using a nearby or newly crafted station."""
    if state.inventory_dirty or not state.count("lapis_lazuli") or (status.get("xp_level") or 0) < 1:
        return False
    item = _enchant_input(state)
    # If a book is the target, it must be available after any table recipe consumes one.
    return item is not None and not _enchant_crafts(state, item, make_station=not known_enchanting_table(state)).missing


def lodestone_goal_blocker(state: State, status: Mapping[str, Any], memo: WorldResourceMemo) -> str:
    if state.inventory_dirty:
        return "绑定磁石前需核对背包"
    if lodestone_inputs_ready(state, status, memo):
        return ""
    if (state.count("redstone") >= 1 and state.count("iron_ingot") >= 5
            and _ready_score_site(state, status)):
        return ""  # A safe iron/redstone budget is an opportunity, not a ready-to-bind recipe.
    if lodestone_chest_supply(state, status, memo):
        return ""
    if lodestone_redstone_available(state, status, memo):
        return ""
    return "磁石缺铁锭、红石或石材，且没有可用的已成磁石与指南针"


def _ready_score_site(state: State, status: Mapping[str, Any]) -> bool:
    return (not state.safety_intent and status.get("ready") is True and status.get("on_ground") is True
            and not status.get("is_sleeping") and safe_for_night_work(state, status, clear_dist=8, min_hp=10))


def has_surface_lava_lead(memo: WorldResourceMemo, dimension: str) -> bool:
    # Unverified flows in lava_candidates are not surface-pool evidence on their own.
    return memo.has_landmark("surface_lava", dimension=dimension) or any(
        pool.sky is True for pool in memo.lava_pools(dimension=dimension)
    )


def _lava_lead_available(memo: WorldResourceMemo, dim: str, pos: tuple[int, int, int]) -> bool:
    return (not memo.lava_cooling(pos, dimension=dim)
            and not memo.is_blocked(pos, dimension=dim, category="landmark"))


def _surface_lava_distance(memo: WorldResourceMemo, status: Mapping[str, Any], origin: Sequence[float]) -> float:
    """Distance to an available surface routing lead, not a verified bucket stance."""
    dim = "overworld"
    candidates = memo.lava_candidates(dimension=dim, origin=status)
    if not candidates:
        return math.inf
    surface = set(memo.landmarks("surface_lava", dimension=dim))
    for pool in memo.lava_pools(dimension=dim, origin=status):
        cells = pool.sources or (pool.pos,)
        if pool.sky is False or pool.route_kind in ("mine", "stairs", "cave"):
            surface.difference_update(cells)
        elif pool.sky is True:
            surface.update(cells)
        else:
            # High Y is only a routing hint, and an unclassified flow alone isn't a pool.
            surface.update(cell for cell in pool.sources if cell[1] >= SURFACE_LAVA_MIN_Y)
    return min((
        math.hypot(pos[0] + 0.5 - origin[0], pos[2] + 0.5 - origin[2])
        for pos in candidates if pos in surface and _lava_lead_available(memo, dim, pos)
    ), default=math.inf)


def first_diamond_precedes_lava(state: State, memo: WorldResourceMemo, completed_advs: Collection[str]) -> bool:
    """Reserve portal prep until both the armor score and a usable diamond pick are secured."""
    return (state.world_scope()[0] == "overworld"
            and state.count("obsidian") < PORTAL_FRAME_SIZE
            and not (shiny_gear_completed(state, completed_advs) and diamond_pick_available(state))
            and not memo.has_active_portal(dimension="overworld"))


def shiny_gear_completed(state: State, completed_advs: Collection[str]) -> bool:
    return SHINY_GEAR_ADVANCEMENT in completed_advs or SHINY_GEAR_ADVANCEMENT in state.completed_advancements


def _lava_opportunity_ready(
    goal_id: str, state: State, status: Mapping[str, Any], memo: WorldResourceMemo, completed_advs: Collection[str],
) -> bool:
    if state.inventory_dirty:
        return False
    dim = state.world_scope()[0]
    if goal_id == "lava_bucket":
        if not (state.count("bucket") or state.count("water_bucket")):
            return False
    elif dim != "overworld" or not state.count("water_bucket") or not (
        state.count("lava_bucket") or "minecraft:story/lava_bucket" in completed_advs
        or "minecraft:story/lava_bucket" in state.completed_advancements
    ):
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    underground = dim == "overworld" and (state.is_in_sealed_shelter() or is_underground(state))
    if goal_id == "lava_bucket":
        if dim == "overworld" and not underground:
            distance = _surface_lava_distance(memo, status, origin)
            if distance <= 64:
                if distance > 16:
                    card_hit("C-1366", "16 至 64 格内有未冷却地表岩浆线索，开放单桶近场机会")
                return True
        if dim == "overworld" and not tool_ready(state, "pickaxe", "stone"):
            return False
        if dim == "overworld" and underground and block_cell(origin)[1] < _DIAMOND_LAYER_Y:
            # C-1529: the diamond layer already remembers confirmed level-0 sources within
            # one enclosed tunnel; open the bucket opportunity without a fresh wide scan.
            from ..skills.lava_opportunity import diamond_layer_lava_opportunity
            if diamond_layer_lava_opportunity(state, status) is not None:
                card_hit("C-1529", "钻石层 24 格内已有静止岩浆源和桶，开放顺路装桶机会")
                return True
        radius = 32 if dim == "overworld" else 16
        for entry in memo.query("lava_source", dimension=dim, origin=status):
            distance = math.dist(origin, block_center(entry.pos))
            if distance <= radius and _lava_lead_available(memo, dim, entry.pos):
                if distance > 16:
                    card_hit("C-1366", "32 格内有未冷却地下岩浆源且有可用镐，开放装桶机会")
                return True
        return False

    if goal_id == "form_obsidian":
        if not _durable_pick(state):
            return False
    elif not (portal_igniter(state) or (state.count("flint") and state.count("iron_ingot"))):
        return False
    elif underground and not cast_scaffold(state):
        return False
    return bool(state.count("lava_bucket")) or _surface_lava_distance(memo, status, origin) <= 64


def _shoot_arrow_opportunity_ready(state: State, status: Mapping[str, Any], memo: WorldResourceMemo) -> bool:
    scope = state.world_scope()
    if (state.inventory_dirty or scope[0] != "overworld" or status.get("is_day") is not True
            or state.active_escape_intent or state.safety_intent
            or not (state.count("bow") or state.count("crossbow"))
            or not (any(state.count(arrow) for arrow in ARROWS) or craftable_arrow_ready(state))
            or gate_reason(state, status)
            or not (_ready_score_site(state, status) or safe_for_night_work(state, status, clear_dist=6, min_hp=12))):
        return False
    try:
        origin = feet_pos(status)
        allowed_hostiles = _allowed_vanilla_hostiles()
    except Replan:
        return False
    if _surface_blocked(state, scope[0], origin):
        return False

    rows = memo.recent_objective_entities(scope, max_age_s=12)
    for row in rows:
        distance = math.dist(origin, _aim(row))
        if row.get("alive") is False or not 2 <= distance <= 14:
            continue
        if not (_day_shot_candidate(row) and distance >= 4
                or _live_hostile(row) and bare(row.get("name")) in allowed_hostiles):
            continue
        if _hostiles_near(rows, row["id"], origin) or _hostiles_near_target(rows, row):
            continue
        # Do not count a bow-preparation-only plan as a shot.
        plan = ranged_plan(state, crossbow_only=False, allow_bow_prep=True)
        if plan is None or plan.ammo is None or not state.count(plan.weapon) or ShootMob.blocked(state):
            return False
        card_hit("C-1407", "白天地表弓弩和真箭已备且实见近场目标，开放射箭机会")
        return True
    return False


def immediate_opportunity_ready(
    goal_id: str, state: State, status: Mapping[str, Any], memo: WorldResourceMemo, *, animal: str = "auto",
    completed_advs: Collection[str] = (),
) -> bool:
    if goal_id == SleepInBed.name:
        early = dusk_bed_target(state, status, memo=memo) is not None
        try:
            _sleep_window(status, travelling=early)
            origin = feet_pos(status)
        except Replan:
            return False
        return early or bool(_held_bed(state) or _wool_bed(state) or nearby_village_bed(state)) or any(
            math.dist(origin, block_center(pos)) <= 6
            and not memo.is_blocked(pos, dimension="overworld", category="station")
            for pos in memo.stations("bed", dimension="overworld")
        )
    if goal_id in DEEP_DARK_GOALS:
        if (goal_id == KILL_GOAL and "minecraft:adventure/avoid_vibration" not in completed_advs
                and "minecraft:adventure/avoid_vibration" not in state.completed_advancements):
            return False
        return mining_detour_target(state, status, memo, goal_id) is not None
    if goal_id not in IMMEDIATE_OPPORTUNITY_GOALS:
        return False
    if goal_id == "tactical_fishing":
        return not tactical_fishing_opportunity_reason(state, status, memo)
    if goal_id == "breed_an_animal":
        return _breeding_opportunity_ready(state, status, memo, animal)
    if goal_id == "shoot_arrow":
        return _shoot_arrow_opportunity_ready(state, status, memo)
    if goal_id in NATURAL_OPPORTUNITY_GOALS:
        return _natural_opportunity_ready(goal_id, state, status, memo)
    if goal_id in READY_SCORE_OPPORTUNITY_GOALS:
        if state.inventory_dirty or not _ready_score_site(state, status):
            return False
        if goal_id == "use_lodestone":
            return lodestone_inputs_ready(state, status, memo)
        if goal_id == "crafters_crafting_crafters":
            return not CrafterChain.blocked(state)
        if goal_id == "make_sign_glow":
            return bool(state.count("glow_ink_sac")) and not MakeSignGlow.blocked(state)
        if goal_id == "wax_off":
            return HarvestHoneyAndWax._can_wax_off(state) and waxed_copper_nearby(state, status, memo)
        if goal_id == "summon_iron_golem":
            try:
                origin = feet_pos(status)
            except Replan:
                return False
            return not _surface_blocked(state, state.world_scope()[0], origin) and not SummonIronGolem.blocked(
                state, memo=memo,
            )
        if goal_id == "ol_betsy":
            return (state.world_scope()[0] == "overworld" and status.get("is_day") is True
                    and not gate_reason(state, status) and not state.count("firework_rocket")
                    and crossbow_shot_ready(state, reserve_iron=iron_pick_reserve(state, "iron_ingot")))
        if goal_id == "trim_with_any_armor_pattern":
            return TrimArmor.opportunity_ready(state)
        return enchant_inputs_ready(state, status)
    if goal_id == "deflect_arrow":
        return bool(state.count("shield") and nearby_hostile_observed(
            state, status, memo, names=_ARROW_OPPORTUNITY_MOBS, radius=_DEFLECT_RADIUS,
        ))
    if goal_id == "tame_an_animal":
        return observed_taming_target(state, status, memo, radius=24) is not None
    if goal_id in LAVA_OPPORTUNITY_GOALS:
        return _lava_opportunity_ready(goal_id, state, status, memo, completed_advs)
    return False


def has_ominous_bottle_source(state: State, status: Mapping[str, Any], memo: WorldResourceMemo) -> bool:
    if not status.get("ready") or status.get("alive") is False:
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    scope = state.world_scope()
    dim = scope[0]
    if any(
        math.dist(origin, block_center(pos)) <= _OUTPOST_RADIUS
        and not memo.is_blocked(pos, dimension=dim, category="landmark")
        for pos in memo.landmarks("pillager_outpost", dimension=dim)
    ):
        return True
    return any(
        bare(row.get("name")) in _BOTTLE_SOURCE_MOBS and _live_hostile(row)
        and math.dist(origin, row["pos"]) <= _BOTTLE_MOB_RADIUS
        for row in memo.recent_objective_entities(scope, max_age_s=_BOTTLE_MOB_MAX_AGE_S)
    )


def local_opportunity_reason(
    goal: GoalSpec, state: State, status: Mapping[str, Any], memo: WorldResourceMemo, *, completed_advs=(),
) -> str:
    if goal.id in HIVE_GOALS and not _has_hive_opportunity(goal, state, status, memo):
        if (diamond_milestone_reached(state, completed_advs)
                and status.get("alive") is not False and state.world_scope()[0] == "overworld"
                and side_landmark_travel(goal, state, status, memo) is not None):
            card_hit("C-1082", f"{goal.id} 按记忆蜂巢展开长距离导航")
            return ""
        card_hit("C-387", f"{goal.id} 缺少近场可达蜂巢，暂不派发")
        return "未观测到可用蜂巢（距离、高差、不可达冷却或身处地下矿道/封口洞）"
    if goal.id == "lava_bucket" and goal.skill == FillLavaBucket.name:
        dim = state.world_scope()[0]
        resource = (state.count("lava_bucket") or bool(memo.query("lava_source", dimension=dim))
                    or has_surface_lava_lead(memo, dim))
        # C-1529: the diamond-layer scan registers confirmed level-0 cells in the lava
        # ledger only; without this a target with hundreds of remembered cells stayed
        # suspended as "尚未观测到岩浆源".
        ledger = any(pool.sources for pool in memo.lava_pools(dimension=dim))
        if not (resource or ledger):
            card_hit("C-335", "无岩浆观测，挂起 lava_bucket")
            return "尚未观测到岩浆源，待探明岩浆后再舀"
        if ledger and not resource:
            card_hit("C-1529", "台账已有静止岩浆源格，lava_bucket 不再因缺资源条目挂起")
        return ""
    if goal.id == "deflect_arrow" and goal.skill == DeflectSkeletonArrow.name:
        health = status.get("health")
        if (type(health) in (int, float) and math.isfinite(health) and health >= MIN_COMBAT_HEALTH
                and not nearby_hostile_observed(
                    state, status, memo, names=_ARROW_OPPORTUNITY_MOBS, radius=_DEFLECT_RADIUS,
                )):
            card_hit("C-335", "未观察到骷髅，挂起 deflect_arrow")
            if not state.count("shield"):
                card_hit("C-721", "无盾且未观察到骷髅，挂起 deflect_arrow")
            return "附近未观察到骷髅，暂不切入挡箭"
        return ""

    if goal.id == "prep_ominous_bottle":
        if state.count("ominous_bottle") or "minecraft:adventure/voluntary_exile" in completed_advs:
            return ""
        if has_ominous_bottle_source(state, status, memo):
            return ""
        card_hit("C-690", "缺少近场未冷却前哨站及近期掠夺者观测，暂缓不祥之瓶前置")
        return "48 格内无未冷却的掠夺者前哨站，且近期未观察到附近掠夺者或卫道士"

    if goal.id == "craft_decorated_pot_using_only_sherds":
        dim = state.world_scope()[0]
        if (memo.has_landmark("trial_chambers", dimension=dim)
                and not memo.has_landmark("archaeology", dimension=dim)
                and _sherd_count(state) < 4
                and not any(
                    not memo.is_blocked(pos, dimension=dim, category="landmark")
                    for pos in memo.landmarks("trial_chambers", dimension=dim, visited_only=True)
                )):
            card_hit("C-512", "四陶片仅有试炼密室线索，缺少走通的入口，暂缓派发")
            return "尚未登记走通的试炼密室入口；待确认入口、发现考古点或备齐四片陶片后再做"
        return ""

    if goal.id == "enchant_item":
        return enchant_goal_blocker(state, status, memo)

    if goal.id == "use_lodestone" and goal.skill == AttuneLodestone.name:
        return lodestone_goal_blocker(state, status, memo)
    if goal.id == "crafters_crafting_crafters" and goal.skill == CrafterChain.name:
        if not _ready_score_site(state, status):
            return "当前站位不适合安全备料或搭建合成器"
        if state.ready and CrafterChain.blocked(state) and not dynamic_supplies(goal.id, state, memo):
            # An inventory deficit is not a failed visit and must not poison the site.
            card_hit("C-1254", "合成器缺料只挂起候选，不写永久环境失败")
            return "缺少红石或合成器前置组件，待备料后再做"
        return ""

    if goal.id == "sleep_in_bed" and goal.skill == SleepInBed.name:
        from .goals import day_bed_prep_ready

        if day_bed_prep_ready(state, status, completed_advs):
            return ""  # Supplies may be offered; the sleep skill still checks the clock.
        if reason := SleepInBed.blocked(state):
            return reason
        if status.get("is_sleeping") is not True:
            try:
                _sleep_window(status, travelling=dusk_bed_target(state, status, memo=memo) is not None)
            except Replan as exc:
                return str(exc)
        return ""

    if goal.id == "tame_an_animal":
        if reason := side_target_confirmed_reachable(goal, state, status, memo):
            card_hit("C-524", f"驯服机会不足，跳过目标链：{reason}")
        return reason

    if goal.id == "tactical_fishing" and goal.skill == CatchAquaticMob.name:
        return tactical_fishing_opportunity_reason(
            state, status, memo, radius=goal.args_dict.get("radius", TACTICAL_FISHING_RADIUS),
        )

    breed = goal.id == "breed_an_animal" and goal.skill == BreedAnimal.name
    hunt = goal.id == "kill_a_mob" and goal.skill == HuntMob.name
    if not (breed or hunt):
        return ""

    origin = None
    if status.get("ready") is True and status.get("alive") is not False:
        try:
            origin = feet_pos(status)
        except Replan:
            pass
    rows = memo.recent_objective_entities(state.world_scope(), max_age_s=12 if hunt else 50) if origin else ()
    if breed:
        species = goal.args_dict.get("animal", "auto")
        has_pair = False
        for name in _observed_breeding_species(rows, origin, species, _ANIMAL_RADIUS):
            has_pair = True
            if can_feed_species(state, status, name):
                if _FEEDS[name][0] == "wheat" and state.count("wheat") < 2:
                    card_hit("C-698", "繁殖目标接受干草块或成熟小麦作为饲料来源")
                return ""
        if breeding_flock_anchor(state, status, species, memo) is not None:
            card_hit("C-698", "繁殖目标接受可前往备料的畜群地标")
            return ""
        return "附近的成对动物缺少对应饲料" if has_pair else BREED_PAIR_MISSING

    target = bare(goal.args_dict.get("target", "any"))
    if solo_hunt_seen(state, status, requested=target) or first_hunt_hint(state, status, target):
        return ""
    nearest = status.get("nearest_hostile") or {}
    dist = nearest.get("dist")
    if origin is None or type(dist) not in (int, float) or not 0 <= dist <= 10.5:
        return "附近没观察到落单的敌对生物"
    try:
        allowed = _allowed_vanilla_hostiles()
    except Replan as exc:
        return str(exc)

    def allowed_name(name: str) -> bool:
        return name in allowed and (name != "creeper" if target == "any" else name == target)

    for row in rows:
        if (_live_hostile(row) and allowed_name(bare(row.get("name")))
                and 2 <= math.dist(origin, _aim(row)) <= 10
                and not _hostiles_near(rows, row["id"], origin)
                and not _hostiles_near_target(rows, row)
                and _hostile_pack_size(rows, row["pos"]) < 3):
            return ""
    # /status provides a coarse candidate between scans; only the live skill can
    # confirm isolation and a safe retreat when full entity evidence is missing.
    if not rows and 2 <= dist <= 10 and allowed_name(bare(nearest.get("name"))):
        return ""
    return "附近没观察到落单的敌对生物"


OPENING_SCORE_GOALS = frozenset({"obtain_armor", "kill_a_mob", "plant_seed", "sleep_in_bed", "deflect_arrow"})


def opening_iron_nearby(state):
    return SmeltIron.has_iron_input(state) or bool(query_harvestable_memo_ores(state, ("iron_ore",), max_dist=16))


def opening_score_ready(goal, step, state, status, memo, completed_advs):
    """Prefer a bounded, actionable scoring step over a first diamond trip, never wait for one."""
    gid = goal.id
    if gid not in OPENING_SCORE_GOALS or step.id != gid or state.inventory_dirty:
        return False
    if gid == "kill_a_mob" and (KILL_MOB in completed_advs or KILL_MOB in state.completed_advancements):
        return False
    diamond = diamond_milestone_reached(state, completed_advs)
    if (gid == "kill_a_mob" and goal.skill == HuntMob.name
            and solo_hunt_seen(state, status, requested=bare(goal.args_dict.get("target", "any")))):
        if diamond:
            card_hit("C-1617", "钻石里程碑后保留近场落单首杀的计分优先级")
        return True
    if diamond:
        return False
    if gid == "obtain_armor":
        armor = opening_iron_armor(state, completed_advs)
        return (goal.skill == "craft_iron_gear" and armor is not None
                and not first_pick_and_armor_funded(state, armor[1])
                and (state.count("iron_ingot") >= armor[1] or opening_iron_nearby(state)))
    if gid == "kill_a_mob" and first_hunt_hint(state, status, bare(goal.args_dict.get("target", "any"))):
        return True
    if not iron_pick_count(state):
        return False
    if gid == "plant_seed":
        return (bare(status.get("dimension")) == "overworld" and not is_underground(state)
                and not is_night_shelter_window(status)
                and safe_for_night_work(state, status, clear_dist=12) and not PlantSeed.blocked(state))
    if gid == "kill_a_mob" and (
        goal.skill != HuntMob.name or carried_sword(state) not in SWORDS[:-2] or HuntMob.blocked(state)
    ):
        return False
    if gid == "deflect_arrow" and (goal.skill != DeflectSkeletonArrow.name or gate_reason(state, status)):
        return False
    return not local_opportunity_reason(goal, state, status, memo, completed_advs=completed_advs)


def chain_opportunity_reason(
    chain: Sequence[GoalSpec], state: State, status: Mapping[str, Any], memo: WorldResourceMemo, *, completed_advs=(),
) -> tuple[str, str] | None:
    """返回阻塞节点 id 和诊断；库存缺口不是环境失败。"""
    for node in reversed(chain):
        reason = objective_opportunity_reason(node, status) or local_opportunity_reason(
            node, state, status, memo, completed_advs=completed_advs,
        )
        if reason:
            root = chain[-1]
            if node is root:
                return node.id, f"{root.id}: {reason}"
            return node.id, f"{root.id}: 前置「{node.title}」：{reason}"
    return None
