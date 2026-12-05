"""Stage 2 Overworld T2 Quick Wins L3 技能（7 项）。"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
import math
import os
import time

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan, effective_hostile_flee_dist, is_night_shelter_window, safety_proximity_hostile
from .aquatic_swim import catch_from_water, shore_reachable, swim_site
from .axolotl_hunt import AXOLOTL_LANDMARKS, axolotl_capture_blocked, live_axolotl
from .base import Param, Skill, failure, rec
from .block_table import BLOCK_TABLE
from .buried_landmark import filter_cave_targets
from .camp_plan import is_protected_cell
from .combat_control import entity_dead, world_stamp
from .deep_dark import (
    AVOID_GOAL, SENSORS, covered_avoid_ready, deep_dark_target_blocked,
    deep_dark_approach_anchor,
    entry_block as deep_dark_entry_block, mining_context, underground_trip,
)
from .enchant import _craft_plan
from .encounter import _ARROWS, _completed, _hp_critical, _retreat_clear, shoot_projectile, verify_shot_lane
from .entity_search import WIDE_ENTITY_RADIUS, search_entities
from .field import (
    DropPickupUnconfirmed, LocalMoveMiss, _PASSABLE, _cell, _grounded, _is_safe_support, _standable_cell, _support_cells,
    approach_move_limit, collect_drops, equip_item, move_local, place_block, scan_blocks, scan_entities,
)
from .furnace import collect_furnace, load_furnace
from .furnace_lease import ensure_plank_fuel, lease_book_for, smelt_seconds_per_item
from .interaction import _clear_posture, use_item_on
from .items import AIR, PLACEABLE_BLOCKS, STONE_OR_BETTER_PICKS, SkillTerrain, bare, best_pickaxe, standing_cells
from .landmark_nav import (
    LandmarkRouteBlocked, goto_known_landmark_or_biome, landmark_travel_ready, pending_landmark_route,
    select_landmark_anchor, walk_to_landmark_anchor,
)
from .mine_return import _local_crafting_table, ensure_crafting_table_ready, is_in_known_mine
from .mining import CARDINALS
from .nav import PLACE_REACH, NavRouteBlocked, overlaps_player_aabb
from .nether_gold import in_nether
from .night_shelter import hostile_clear, safe_for_night_work, shelter_at_stance
from .observations import completed_advancements, observe_block, refresh_inventory
from .pick_budget import IRON_PICK_INGOTS, iron_pick_count, iron_pick_reserve, iron_pick_status, iron_pick_stock_covered
from .reach_check import move_or_fallback
from .recipes import RECIPES, SIGN_PLANKS, craft_item_verified, craft_recipe
from .registry import register
from .sightline import (
    API_DIG_EYE_REACH, DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH,
    block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist, eye_to_point_dist, feet_pos,
    foot_center, ray_clear_to_point,
)
from .surface_return import is_underground
from .t_common import cell_point, find_level_retreat, find_retreat, section_standable_cell
from .voxel_cache import voxel_cache_for
from .windows import window_amount, window_section, window_view
from .world_memo import PUMPKIN_BLOCKS, SIGN_BLOCKS, is_water_bucket_source, memo_for
from .workstations import find_known_station, require_temp_station_clear, temp_station

_OVERWORLD_WOODS = ("oak", "birch", "spruce", "jungle", "acacia", "dark_oak", "cherry", "mangrove", "pale_oak")
_STEM_WOODS = ("crimson", "warped")
_LOG_TO_PLANK = {
    **{f"{w}_log": f"{w}_planks" for w in _OVERWORLD_WOODS},
    **{f"stripped_{w}_log": f"{w}_planks" for w in _OVERWORLD_WOODS},
    **{f"{w}_wood": f"{w}_planks" for w in _OVERWORLD_WOODS},
    **{f"stripped_{w}_wood": f"{w}_planks" for w in _OVERWORLD_WOODS},
    **{f"{w}_stem": f"{w}_planks" for w in _STEM_WOODS},
    **{f"stripped_{w}_stem": f"{w}_planks" for w in _STEM_WOODS},
    **{f"{w}_hyphae": f"{w}_planks" for w in _STEM_WOODS},
    **{f"stripped_{w}_hyphae": f"{w}_planks" for w in _STEM_WOODS},
}
_LOG_ITEMS = tuple(_LOG_TO_PLANK.keys())
_PLANK_ITEMS = tuple(dict.fromkeys((*_LOG_TO_PLANK.values(), "bamboo_planks")))
_SIGN_RADIUS = 8
GLOW_SQUID_RADIUS = 24
_CAMPFIRES = ("campfire", "soul_campfire")
HIVE_OPPORTUNITY_RADIUS = 48
_NEST_SMOKE_DEPTH = 5
_NEST_SURFACE_COVER = frozenset({
    "dirt", "grass_block", "podzol", "coarse_dirt", "moss_block", "mud", "sand", "gravel",
})
_NEST_PAD_ITEMS = tuple(dict.fromkeys((*PLACEABLE_BLOCKS, *_PLANK_ITEMS)))
_NEST_PAD_BUDGET = 2
_NEST_FIRE_COOLDOWN_S = 600.0
_NEST_RESCAN_S = 60.0
_UNRIPE_NEST_COOLDOWN_S = 120.0
_NEST_PATROL_LANDMARKS = ("bee_nest", "flower_forest|meadow")
_UNRIPE_HONEY_LEVELS = ("0", "1", "2", "3", "4")
_UNWAXED_COPPER = ("copper_block", "exposed_copper", "weathered_copper", "oxidized_copper", "cut_copper",
                   "exposed_cut_copper", "weathered_cut_copper", "oxidized_cut_copper", "chiseled_copper", "copper_grate", "copper_bulb")
_WAXED_COPPER = tuple(f"waxed_{c}" for c in _UNWAXED_COPPER)
_COPPER_ORES = ("copper_ore", "deepslate_copper_ore")
_FISH_SPECIES = ("cod", "salmon", "pufferfish", "tropical_fish")
_FISH_BUCKETS = tuple(f"{s}_bucket" for s in _FISH_SPECIES)
TACTICAL_FISHING_RADIUS = 20
FISHING_TARGET_MISSING = "fish_at_water"
_FISH_LANDMARK_RADIUS = 96
_FISH_WATER_LANDMARKS = "water|river|ocean"
_FISH_WATER_MIN_Y = 55
_BUCKET_INGOTS = dict(RECIPES["bucket"].ingredients)["iron_ingot"]
_SHEARS_INGOTS = dict(RECIPES["shears"].ingredients)["iron_ingot"]
_WATER_PASSABLE = AIR | {"water", "flowing_water"}
_FISH_BUCKET_EYE_REACH = 4.5
_BUCKET_FILL_COOLDOWN_S = 15.0
_BUCKET_FILL_PREDICATE = "bucket_fill:water"
_FISH_SWIM_COOLDOWN_S = 30.0
_FISH_SWIM_PREDICATE = "fishing_stance:swim"
# C-1531：岸上没有干地时，在水面垫一格当站位；目标游走 4 格以上时再跟进一步。
_FISH_CHASE_RADIUS = 10.0
_FISH_BANK_SCAN_RADIUS = 8
_FISH_BANK_ITEMS = ("cobblestone", "stone", "cobbled_deepslate", "dirt", "andesite", "diorite",
                    "granite", "tuff")
_BURNABLE_PLANK_ITEMS = tuple(f"{w}_planks" for w in _OVERWORLD_WOODS) + ("bamboo_planks",)
_BURNABLE_LOG_ITEMS = tuple(
    n for w in _OVERWORLD_WOODS for n in (f"{w}_log", f"stripped_{w}_log", f"{w}_wood", f"stripped_{w}_wood")
)
_SMELT_FUELS: tuple[tuple[str, float], ...] = (
    ("coal", 8.0),
    ("charcoal", 8.0),
    ("coal_block", 80.0),
    *((p, 1.5) for p in _BURNABLE_PLANK_ITEMS),
    ("stick", 0.5),
    *((lg, 1.5) for lg in _BURNABLE_LOG_ITEMS),
)
_GOLEM_LOCAL_PUMPKIN_RADIUS = 32
_GOLEM_PUMPKIN_RADIUS = 64
_GOLEM_STOP_ON = ("hurt", "death")
_GOLEM_IRON_RESERVES = tuple(
    (dict(RECIPES[item].ingredients)["iron_ingot"], names) for item, names in (
        ("shield", ("shield",)),
        ("bucket", ("bucket", "water_bucket", "lava_bucket")),
        ("iron_helmet", ("iron_helmet", "diamond_helmet", "netherite_helmet")),
    )
)
_GOLEM_CORE_GEAR = (
    "diamond_pickaxe", "netherite_pickaxe",
    "iron_chestplate", "diamond_chestplate", "netherite_chestplate",
    "iron_leggings", "diamond_leggings", "netherite_leggings",
)


def _obs(ex, pos) -> str: return SkillTerrain(ex, (pos,)).name(pos)
def _is_air(ex, pos) -> bool: return SkillTerrain(ex, (pos,)).is_air(pos)
def _hdist(a, b) -> float: return math.hypot(a[0] - b[0], a[2] - b[2])


def _dim(state) -> str:
    raw = bare((state.st or {}).get("dimension") or "overworld").strip().lower()
    if raw in ("nether", "the_nether"):
        return "the_nether"
    if raw in ("end", "the_end"):
        return "the_end"
    return raw or "overworld"


def _blocked(msg: str, pred: str, vol: str) -> EnvBlocked:
    return EnvBlocked(msg, missing_predicate=pred, searched_volume=vol, wake_on="chunk_moved")


def _inv_item(state, pred) -> str | None:
    return next((n for r in (state.inventory or {}).get("items") or ()
                 if (n := bare(r.get("name"))) and pred(n) and state.count(n) >= 1), None)


def _count_logs(state) -> int: return sum(state.count(n) for n in _LOG_ITEMS)
def _count_planks(state) -> int: return sum(state.count(n) for n in _PLANK_ITEMS)
def _has_campfire(state) -> bool: return any(state.count(item) >= 1 for item in _CAMPFIRES)


def _can_craft_sticks(state, need: int, *, reserve_logs: int = 0, reserve_planks: int = 0) -> bool:
    if state.count("stick") >= need:
        return True
    deficit = need - state.count("stick")
    if state.count("bamboo") >= deficit * 2:
        return True
    batches = math.ceil(deficit / 4)
    avail_planks = _count_planks(state) + max(0, _count_logs(state) - reserve_logs) * 4 - reserve_planks
    return avail_planks >= batches * 2


def _can_craft_campfire(state) -> bool:
    if _has_campfire(state):
        return True
    if state.count("coal") + state.count("charcoal") < 1 or _count_logs(state) < 3:
        return False
    return _can_craft_sticks(state, 3, reserve_logs=3)


def _can_craft_glass_bottle(state) -> bool:
    return state.count("glass_bottle") >= 1 or state.count("glass") >= 3


def waxed_copper_nearby(state, status, memo) -> bool:
    if not status.get("pos"):
        return False
    dim = state.world_scope()[0]
    origin = feet_pos(status)
    return any(
        math.dist(origin, block_center(pos)) <= HIVE_OPPORTUNITY_RADIUS
        and not memo.is_blocked(pos, dimension=dim)
        for pos in memo.landmarks("waxed_copper", dimension=dim)
    )


def _can_craft_wooden_axe(state) -> bool:
    if _inv_item(state, lambda n: n.endswith("_axe")) is not None:
        return True
    avail_planks = _count_planks(state) + _count_logs(state) * 4
    if avail_planks < 3:
        return False
    return _can_craft_sticks(state, 2, reserve_planks=3)


def _can_craft_brush(state) -> bool:
    if state.count("brush") >= 1:
        return True
    return state.count("copper_ingot") >= 1 and state.count("feather") >= 1 and _can_craft_sticks(state, 1)


def _has_leather_boots(state) -> bool:
    feet = bare((((state.inventory or {}).get("armor") or {}).get("feet") or {}).get("name"))
    return state.count("leather_boots") >= 1 or feet == "leather_boots"


def _can_get_leather_boots(state) -> bool:
    return _has_leather_boots(state) or state.count("leather") >= 4


def _can_craft_dried_ghast(state) -> bool:
    return state.count("soul_sand") >= 1 and state.count("ghast_tear") >= 8


def carried_dried_ghast_ready(state) -> bool:
    return (not state.inventory_dirty and state.world_scope()[0] == "overworld"
            and state.count("dried_ghast") >= 1)


def _can_craft_crossbow(state) -> bool:
    if state.count("crossbow") >= 1:
        return True
    if state.count("string") < 2:
        return False
    if state.count("tripwire_hook") >= 1:
        return state.count("iron_ingot") >= 1 and _can_craft_sticks(state, 3)
    if state.count("iron_ingot") < 2:
        return False
    avail_planks = _count_planks(state) + _count_logs(state) * 4
    return avail_planks >= 1 and _can_craft_sticks(state, 4, reserve_planks=1)


def _stance_cells(pt, *, target_block=None):
    tx, ty, tz = _cell(target_block if target_block is not None else pt)
    return ((tx + dx, ty + dy, tz + dz) for dy in (0, -1, 1, 2) for dx in range(-3, 4) for dz in range(-3, 4)
            if target_block is None or not (dx == 0 and dz == 0 and abs(dy) <= 1))


def _standable_near(ex, pt, origin, reach: float = STATION_EYE_REACH, *,
                    target_block=None, passable=_PASSABLE, terrain=None, entity_passable=None):
    cells = list(_stance_cells(pt, target_block=target_block))
    if terrain is None:
        terrain = SkillTerrain(ex, standing_cells(cells))
    cands = []
    for cell in cells:
        if not section_standable_cell(ex, terrain, cell):
            continue
        cand = cell_point(cell)
        ok = (can_reach_block(ex, cand, target_block, reach=reach, passable=passable)
              if target_block is not None else eye_to_point_dist(cand, pt) <= reach)
        if ok:
            cands.append(cand)
    if cands and terrain.used_section:
        card_hit("C-489", "主世界接近站位使用分节地形筛选")
    if entity_passable is not None:
        cands.sort(key=lambda p: math.dist(p, origin))
        return next((p for p in cands if ray_clear_to_point(ex, eye_pos(p), pt, passable=entity_passable)), None)
    dest = min(cands, key=lambda p: math.dist(p, origin)) if cands else None
    if (dest is not None and target_block is not None and passable is _PASSABLE
            and os.getenv("MCAGENT_CARD_HITS")
            and not can_reach_block(ex, dest, target_block, reach=reach, passable=AIR)):
        card_hit("C-625", "地被不再遮挡选中的安全站位")
    return dest


def _approach_points(st, target_pos, reach, dist):
    if reach > 4.0:
        mid = tuple(a + (b - a) * (max(0.0, dist - min(reach - 2.0, 18.0)) / dist)
                    for a, b in zip(st["pos"], target_pos))
        yield mid, ENTITY_EYE_REACH, True
    yield target_pos, min(reach, ENTITY_EYE_REACH), False


def _entity_stances(ex, st, rows, reach, *, for_los=False):
    def cells():
        for row in rows:
            target = row["pos"]
            if for_los:
                yield from standing_cells(_stance_cells(target))
                continue
            dist = eye_to_point_dist(st, target)
            if dist > reach:
                for pt, _, _ in _approach_points(st, target, reach, dist):
                    yield from standing_cells(_stance_cells(pt))

    return SkillTerrain(ex, cells())


def _entity_in_reach(ex, st, pos, reach, passable):
    return eye_to_point_dist(st, pos) <= reach and ray_clear_to_point(ex, eye_pos(st), pos, passable=passable)


def _reach_dest(ex, st, target_pos, reach: float, *, is_block: bool = False, passable=_PASSABLE, terrain=None,
                entity_passable=None):
    if is_block:
        if can_reach_block(ex, st, target_pos, reach=reach, passable=passable):
            if (passable is _PASSABLE and os.getenv("MCAGENT_CARD_HITS")
                    and not can_reach_block(ex, st, target_pos, reach=reach, passable=AIR)):
                card_hit("C-625", "视线穿过地被，原地可触达目标")
            return False, None
        return True, _standable_near(ex, block_center(target_pos), st["pos"], min(reach, DIG_EYE_REACH),
                                     target_block=target_pos, passable=passable)
    if entity_passable is not None:
        if _entity_in_reach(ex, st, target_pos, reach, entity_passable):
            return False, None
        return True, _standable_near(ex, target_pos, st["pos"], reach, terrain=terrain,
                                     entity_passable=entity_passable)
    dist = eye_to_point_dist(st, target_pos)
    if dist <= reach:
        return False, None
    points = tuple(_approach_points(st, target_pos, reach, dist))
    if terrain is None:
        terrain = SkillTerrain(ex, (c for pt, _, _ in points for c in standing_cells(_stance_cells(pt))))
    for pt, stance_reach, check_target in points:
        dest = _standable_near(ex, pt, st["pos"], stance_reach, terrain=terrain)
        if not check_target or (dest is not None and eye_to_point_dist(dest, target_pos) <= reach):
            return True, dest


def _approach(ex, state, target_pos, *, reach: float = STATION_EYE_REACH, max_distance: int = 32,
              is_block: bool = False, passable=_PASSABLE, rng: float = 1, entity_passable=None):
    st = state.refresh_status(ex.client, max_age_s=0)
    need, dest = _reach_dest(ex, st, target_pos, reach, is_block=is_block, passable=passable,
                             entity_passable=entity_passable)
    if need:
        if dest is None:
            raise _blocked("目标附近无安全站位", "standable_approach", "目标附近")
        # The scan bounds the target, not its safe stance or drift since the scan.
        if not is_block:
            origin = feet_pos(st)
            max_distance = max(max_distance, min(WIDE_ENTITY_RADIUS, math.ceil(math.dist(origin, target_pos))))
            distance = math.dist(origin, dest)
            if distance > 64:  # move_local has a hard 64-block bound.
                if distance > approach_move_limit(max_distance, reach=reach, cap=math.inf):
                    raise LocalMoveMiss("目标超出已观察实体的接近范围")
                card_hit("C-1081", "宽扫实体超过近场移动上限，改走有界分段路线")

                def reached(status):
                    if entity_passable is not None:
                        return _entity_in_reach(ex, status, target_pos, reach, entity_passable)
                    return eye_to_point_dist(status, target_pos) <= reach

                moved = yield from move_or_fallback(
                    ex, state, dest, purpose="overworld_entity_approach", rng=0.5, allow_edits=False,
                    reached=reached,
                )
                if not moved["ok"]:
                    raise moved["error"]
                if not _grounded(ex, state.st, force=True) or not reached(state.st):
                    raise LocalMoveMiss("分段移动后未确认可触达实体的安全站位")
                return
        move_limit = int(approach_move_limit(max_distance, reach=reach))
        check_start = None
        if move_limit > max_distance and os.getenv("MCAGENT_CARD_HITS"):
            def check_start(st):
                if max_distance < math.dist(feet_pos(st), dest) <= move_limit:
                    card_hit("C-918", "局部距离闸放行原上限外的安全站位")
                    card_hit("C-939", "主世界接近使用共用裕度放行原半径外站位")
        yield from move_local(ex, state, dest, rng=rng, max_distance=move_limit, check_start=check_start)


def _select_entity(ex, st, hits, radius, *, reach, filt, priority=None, entity_passable=None,
                   reposition_for_los=False):
    targets = sorted(
        (e for e in hits if not entity_dead(e) and (filt is None or filt(e))),
        key=lambda e: eye_to_point_dist(st, e["pos"]),
    )
    if priority is not None:
        targets.sort(key=priority)
    if not targets:
        return None

    def usable(stance, ent):
        return entity_passable is None or (
            math.dist(st["pos"], ent["pos"]) <= radius
            and math.dist(st["pos"], feet_pos(stance)) <= radius
            and ray_clear_to_point(ex, eye_pos(stance), ent["pos"], passable=entity_passable)
        )

    for ent in targets if reposition_for_los else (targets[0],):
        if eye_to_point_dist(st, ent["pos"]) <= reach and usable(st, ent):
            return ent
    terrain = _entity_stances(ex, st, targets, reach, for_los=reposition_for_los)
    for ent in targets:
        need, dest = _reach_dest(ex, st, ent["pos"], reach, terrain=terrain,
                                 entity_passable=entity_passable if reposition_for_los else None)
        if (stance := dest if need else st) is not None and usable(stance, ent):
            return ent
    return None


def _scan_req(ex, state, types, radius: int, msg: str, pred: str, *, entity: bool = False,
              reach: float = ENTITY_EYE_REACH, filt=None, priority=None, wake_on="chunk_moved",
              buried_kind: str | None = None, entity_passable=None):
    scan = scan_entities(ex, state, types, radius=radius) if entity else scan_blocks(ex, state, types, radius=radius, limit=12)
    if scan.get("ready") is False:
        raise Replan("世界加载尚未就绪")
    st = state.refresh_status(ex.client, max_age_s=0)
    hits = scan["entities" if entity else "blocks"]
    if buried_kind is not None:
        filtered = filter_cave_targets(ex, st, buried_kind, hits, entity=entity)
        if buried_kind == "trial_chambers" and len(filtered) != len(hits):
            card_hit("C-1184", "刮蜡跳过隔层铜块，使用试炼密室地下通路")
        hits = filtered
    if not entity:
        if not hits:
            raise EnvBlocked(msg, missing_predicate=pred, searched_volume=f"半径 {radius} 格", wake_on=wake_on)
        return sorted(hits, key=lambda b: eye_to_block_dist(st, b["pos"]))
    ent = _select_entity(ex, st, hits, radius, reach=reach, filt=filt, priority=priority, entity_passable=entity_passable)
    if ent is not None:
        return ent
    raise EnvBlocked(msg, missing_predicate=pred, searched_volume=f"半径 {radius} 格实体", wake_on=wake_on)


def _scan_req_or_landmark(ex, state, types, radius: int, msg: str, pred: str, *,
                          landmark: str | Sequence[str] | None = None, entity: bool = False,
                          reach: float = ENTITY_EYE_REACH, filt=None, buried_kind: str | None = None,
                          allow_excavate: bool = False, wake_on="chunk_moved", resume_key: str | None = None):
    if entity:
        def select(rows, scan_radius):
            st = state.st
            if buried_kind is not None:
                rows = filter_cave_targets(ex, st, buried_kind, rows, entity=True)
            ent = _select_entity(ex, st, rows, scan_radius, reach=reach, filt=filt)
            return [ent] if ent is not None else []

        landmarks = landmark if isinstance(landmark, str) else "|".join(landmark or ())
        hits = yield from search_entities(
            ex, state, types, radius, msg, pred, landmarks=landmarks, select=select,
            wake_on=wake_on, allow_excavate=allow_excavate,
            strict_cave_entry=buried_kind is not None,
        )
        return hits[0]

    def nearby():
        return _scan_req(ex, state, types, radius, msg, pred, buried_kind=buried_kind, wake_on=wake_on)

    if landmark and pending_landmark_route(state, resume_key, landmark):
        yield from goto_known_landmark_or_biome(
            ex, state, landmark, resume_key=resume_key, strict_cave_entry=buried_kind is not None,
        )
        return nearby()
    try:
        return nearby()
    except EnvBlocked:
        if not landmark or not (yield from goto_known_landmark_or_biome(
            ex, state, landmark, allow_excavate=allow_excavate, resume_key=resume_key,
            strict_cave_entry=buried_kind is not None,
        )):
            raise
        return nearby()


def _ready_crafting_table(ex, state, item: str, *, reserve_planks: int = 0, local_only: bool = False):
    st = state.refresh_status(ex.client, max_age_s=0)
    scan = scan_blocks(ex, state, "crafting_table", radius=16, limit=5)
    if not scan["blocks"]:
        table_stock = 4 + reserve_planks
        if (local_only and not state.count("crafting_table")
                and _count_planks(state) < table_stock <= _count_planks(state) + 4 * _count_logs(state)):
            yield from _ensure_planks(ex, state, table_stock)
        tpos = yield from ensure_crafting_table_ready(
            ex, state, reserve_planks=reserve_planks, skip_nearby_scan=True, local_only=local_only,
        )
        if tpos is not None:
            return tpos
    else:
        dim = _dim(state)
        memo = memo_for(state)
        for candidate in sorted(scan["blocks"], key=lambda b: eye_to_block_dist(st, b["pos"])):
            tpos = tuple(candidate["pos"])
            if memo.is_blocked(tpos, dimension=dim, category="station"):
                continue
            if can_reach_block(ex, st, tpos, reach=STATION_EYE_REACH):
                return tpos
            moved = yield from move_or_fallback(
                ex, state, tpos, purpose="station:crafting_table", rng=2, allow_edits=False,
                reached=lambda status: can_reach_block(ex, status, tpos, reach=STATION_EYE_REACH),
            )
            st = state.st
            if moved["ok"] and SkillTerrain(ex, (tpos,)).name(tpos) == "crafting_table" and can_reach_block(
                ex, st, tpos, reach=STATION_EYE_REACH,
            ):
                return tpos
            memo.mark_unreachable(
                tpos, dimension=dim, category="station", block="crafting_table",
                reason="unreachable" if moved["ok"] else moved["reason"],
            )
            card_hit("C-404", "工作台接近未确认，暂缓该坐标并尝试其余候选")
    raise _blocked(f"合成 {item} 附近缺少可用工作台", "station_ready:crafting_table", "半径 16 格")


def _craft_with_table(ex, state, item: str, err_msg: str, *, require_table: bool = True,
                      reserve_planks: int = 0, local_only: bool = False):
    table_pos = None
    if require_table:
        table_pos = yield from _ready_crafting_table(ex, state, item, reserve_planks=reserve_planks, local_only=local_only)
    if not (yield from craft_item_verified(ex, state, item, table_pos=table_pos)):
        raise Replan(err_msg)


def _ensure_planks(ex, state, need_planks: int, *, reserve_logs: int = 0):
    while _count_planks(state) < need_planks:
        if _count_logs(state) <= reserve_logs:
            raise Replan("木板不足且保留原木后无法继续分解木板")
        log = next((lg for lg in _LOG_ITEMS if state.count(lg) >= 1), None)
        if log is None:
            raise Replan("背包缺少可分解的原木")
        plank = _LOG_TO_PLANK[log]
        yield from _craft_with_table(ex, state, plank, f"合成 {plank} 未增加数量", require_table=False)


def _ensure_sticks(ex, state, need_sticks: int, *, reserve_logs: int = 0, reserve_planks: int = 0):
    while state.count("stick") < need_sticks:
        if state.count("bamboo") < 2 and _count_planks(state) < 2 + reserve_planks:
            yield from _ensure_planks(ex, state, 2 + reserve_planks, reserve_logs=reserve_logs)
        yield from _craft_with_table(ex, state, "stick", "合成木棍未增加数量", require_table=False)


def _clear_floor_site(ex, state, radius: int = 3):
    st = state.refresh_status(ex.client, max_age_s=0)
    ox, oy, oz = _cell(st["pos"])
    cands = sorted(((ox + dx, oy + dy, oz + dz) for dy in (0, 1, -1) for dx in range(-radius, radius + 1)
                    for dz in range(-radius, radius + 1) if (ox + dx, oz + dz) != (ox, oz)),
                   key=lambda p: eye_to_block_dist(st, p))
    terrain = SkillTerrain(ex, ((x, y + dy, z) for x, y, z in cands for dy in (0, -1)))
    site = next((p for p in cands if terrain.is_air(p) and _is_safe_support(terrain.name((p[0], p[1] - 1, p[2])))
                 and can_reach_block(ex, st, p, reach=DIG_EYE_REACH)), None)
    if terrain.used_section:
        card_hit("C-489", "主世界放置点使用分节地形筛选")
    return site


def _use_check(ex, state, target, item: str, check, err_msg: str):
    ev = yield from use_item_on(ex, state, target, item)
    if not check(ev):
        raise Replan(err_msg)


def _water_cells(ex, state, hits: Sequence[dict], *, allow_non_source=False):
    ox, oy, oz = _cell(state.st["pos"])
    # _scan_req orders hits by eye distance; keep that order within each group.
    cells = dict.fromkeys(tuple(hit["pos"]) for hit in hits)
    ordered = sorted(cells, key=lambda p: p[0] == ox and p[2] == oz and abs(p[1] - oy) <= 1)
    fallback = []
    for pos in ordered:
        block = observe_block(ex, pos)
        if bare(block.get("name")) == "water" and is_water_bucket_source("water", block.get("properties")):
            yield pos
        elif allow_non_source:
            fallback.append(pos)
        else:
            card_hit("C-1281", "装桶选址排除未确认 level=0 的水格")
    yield from fallback


def _fill_water_bucket(ex, state, radius: int, *, wake_on="chunk_moved", for_fishing=False):
    if state.count("water_bucket") >= 1:
        return
    if state.count("bucket") < 1:
        raise Replan("背包缺少水桶或空桶")
    radius = min(radius, 32)
    hits = _scan_req(ex, state, "water", radius, "附近未找到水源，无法装水桶",
                     "visible_block:water", wake_on=wake_on)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    cache = voxel_cache_for(state)
    cooling = False
    approach_block = None
    for wpos in _water_cells(ex, state, hits):
        if cache.is_unreachable(_BUCKET_FILL_PREDICATE, wpos, dimension=scope[0]):
            cooling = True
            continue
        if for_fishing:
            _require_fishing_stance(state, state.st)
        try:
            yield from _approach(ex, state, wpos, reach=STATION_EYE_REACH, max_distance=radius,
                                 is_block=True, passable=_WATER_PASSABLE)
        except EnvBlocked as err:
            approach_block = err
            continue
        st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or ex._preempt_epoch != epoch or not state.ready:
            raise Replan("靠近水源时世界未就绪、已变化或被抢占")
        if for_fishing:
            _require_fishing_stance(state, st)
        if not can_reach_block(ex, st, wpos, reach=DIG_EYE_REACH, passable=_WATER_PASSABLE):
            approach_block = _blocked("接近水源后仍超出眼距或视线受阻", "standable_approach", "水源附近")
            continue
        ev = yield from use_item_on(ex, state, wpos, "bucket")
        receipt = ev["receipt"]
        if (receipt.get("interrupted_by") or receipt.get("dimension_changed") or not state.ready
                or state.world_scope() != scope or ex._preempt_epoch != epoch):
            raise Replan("装水交互已中断或世界已变化")
        if state.count("water_bucket") >= 1:
            return
        cache.mark_unreachable(_BUCKET_FILL_PREDICATE, wpos, dimension=scope[0], ttl_s=_BUCKET_FILL_COOLDOWN_S)
        card_hit("C-1281", "装水后背包无水桶，短冷却该水格并跳过")
        cooling = True
        if state.count("bucket") < 1:
            break
    if cooling:
        raise EnvBlocked("装水后未确认获得水桶，可用水格已试尽或正在冷却",
                         missing_predicate=_BUCKET_FILL_PREDICATE, searched_volume=f"半径 {radius} 格",
                         wake_on="cooldown", retry_after_s=_BUCKET_FILL_COOLDOWN_S)
    if approach_block is not None:
        raise approach_block
    raise EnvBlocked("附近未核验到静止水源，无法装水桶", missing_predicate="visible_block:water",
                     searched_volume=f"半径 {radius} 格", wake_on=wake_on)


def fish_observation_types():
    return _FISH_SPECIES


def live_fish(entity):
    hp = entity.get("health")
    return bare(entity.get("name")) in _FISH_SPECIES and (
        hp is None or (type(hp) in (int, float) and math.isfinite(hp) and hp > 0)
    )


def _fishing_anchor_region(dim, pos):
    return f"fishing_water:{dim}", (pos[0] // 16, pos[2] // 16)


def _fishing_anchors(state, memo, dim):
    if dim != "overworld":
        return
    sources = {entry.pos: entry for entry in memo.query("water", dimension=dim, include_unreachable=True)}
    anchors = memo.entity_search_anchors(_FISH_WATER_LANDMARKS, _FISH_SPECIES, dimension=dim)
    anchors.extend(("water", cell, False) for cell in sources
                   if not memo.is_blocked(cell, dimension=dim, category="water"))
    for kind, cell, stale in anchors:
        source = sources.get(cell)
        if (cell[1] < _FISH_WATER_MIN_Y or is_in_known_mine(state, cell, recorded_only=True)
                or (source is not None and (source.water_access == "mine"
                                            or source.tag in ("aquifer", "groundwater")))):
            card_hit("C-1285", "地表捞鱼候选排除低层或已登记的地下水域")
            continue
        if cell[1] < 58:
            card_hit("C-1343", "原 C-1291：捞鱼接受已观测的 Y55–57 非地下水点")
        yield kind, cell, stale


def fishing_water_anchor_seen(state, st, memo):
    dim = state.world_scope()[0]

    def available(pos):
        return (
            eye_to_block_dist(st, pos) <= _FISH_LANDMARK_RADIUS
            and not memo.is_blocked(pos, dimension=dim, category="landmark")
            and not memo.is_region_blocked(*_fishing_anchor_region(dim, pos))
        )

    return any(available(cell) for _, cell, _ in _fishing_anchors(state, memo, dim))


def _shallow_wading(st) -> bool:
    """C-1531：脚在一格浅水里、头仍在水面之上，可以原地举桶。"""
    return (st.get("in_water") is True and not st.get("submerged")
            and not st.get("in_lava") and not st.get("on_fire"))


def _point_blank_hostile(st) -> bool:
    """C-1561：只有真贴身的敌怪才打断捞鱼；距离未知不当作敌情证据。"""
    hostile = st.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, dict) else None
    if type(dist) not in (int, float) or not math.isfinite(dist):
        return False
    return dist < 3.0


def _roofed_bank(state, st) -> bool:
    """C-1561：已知矿道、封口掩体或头顶已观测的实体方块，都算夜间可以钓的“有顶岸边”。"""
    try:
        x, y, z = block_cell(feet_pos(st))
    except Replan:
        return False
    if shelter_at_stance(state, st) is not None or is_in_known_mine(state, (x, y, z)):
        return True
    cache = voxel_cache_for(state)
    dim = state.world_scope()[0]
    for cell in ((x, y + 2, z), (x, y + 3, z)):
        name = bare(cache.peek_block(cell, dimension=dim).get("name"))
        if name and name not in AIR:
            return True
    return False


def fishing_stance_safe(state, st):
    """C-1561：只挡真危险。白天任何脚下实心的岸边都行；夜里只要求有顶或已知矿道。"""
    wading = _shallow_wading(st)
    hp = st.get("health")
    if (bare(st.get("dimension") or "overworld") != "overworld"
            or st.get("ready") is not True or st.get("alive") is False
            or st.get("submerged") or st.get("in_lava") or st.get("on_fire")
            or (st.get("on_ground") is not True and not wading)
            or any(st.get(k) for k in ("is_sleeping", "dimension_changing", "held_controls"))
            or type(hp) not in (int, float) or not math.isfinite(hp) or hp < 6
            or state.get_in_wall() or state.has_contact_fire(st)):
        return False
    if _point_blank_hostile(st):
        return False
    if st.get("is_day") is not True and not _roofed_bank(state, st):
        card_hit("C-1561", "夜间捞鱼只接受已知矿道或有顶的水边岸位")
        return False
    card_hit("C-1561", "脚下实心的干岸或矿道水边即放行捞鱼，不再要求六格清场")
    if _shallow_wading(st):
        card_hit("C-1240", "白天在未浸没的水边继续捞鱼")
        card_hit("C-1531", "白天站在一格浅水里（头在水面之上）举桶捞鱼")
    return True


def _require_fishing_stance(state, st):
    if not fishing_stance_safe(state, st):
        raise Replan("捞鱼站位不是脚下实心的岸边，或贴身有敌怪")
    if _shallow_wading(st):
        card_hit("C-1240", "白天在未浸没的水边继续捞鱼")
        card_hit("C-1531", "白天站在一格浅水里（头在水面之上）举桶捞鱼")


def _require_fishing_travel(state, st):
    """C-1531：出发只拦硬风险（白天、站立、血量与近敌）；「已经站在捞鱼岸位」留到到场后复核。

    之前的实现把捞鱼岸位当成出行前置，机器人站在自家矿道/避难所里就 0 秒 Replan，
    连去水域的路都走不了（ep-000907 等 84 次）。
    """
    if fishing_stance_safe(state, st):
        return  # 已站在白天安全岸位，出发本身就不需要额外放行。
    if st.get("submerged") or st.get("in_lava"):
        raise Replan("捞鱼前往水域时已沉入水中或踩入岩浆")
    if st.get("is_day") is not True:
        raise EnvBlocked(
            "捞鱼前往水域只在白天；夜间先等天亮", missing_predicate="daylight_fishing_travel",
            searched_volume="捞鱼出行门槛", wake_on="day",
        )
    night = is_night_shelter_window(st)
    if not landmark_travel_ready(state, st, night=night):
        raise EnvBlocked(
            "捞鱼前往水域的出行条件不足（需站稳、血量与近敌安全）",
            missing_predicate="safe_landmark_travel", searched_volume="捞鱼出行门槛",
            wake_on="day" if night else "health_or_clear_area",
        )
    try:
        origin = feet_pos(st)
    except Replan:
        return
    if shelter_at_stance(state, st) is not None or is_in_known_mine(state, origin):
        card_hit("C-1531", "从矿道或避难所出发去水域，捞鱼站位留到到场复核")


def _cave_aquatic_stance(state, st) -> bool:
    """C-1531：繁茂洞穴里的美西螈允许从已知矿道/封闭隧道边的干地或浅水直接捞，不要求露天。"""
    wading = _shallow_wading(st)
    hp = st.get("health")
    return (bare(st.get("dimension") or "overworld") == "overworld"
            and st.get("ready") is not False and st.get("alive") is not False
            and (st.get("on_ground") is True or wading)
            and not any(st.get(k) for k in ("submerged", "in_lava", "on_fire", "in_vehicle",
                                            "dimension_changing", "is_sleeping"))
            and type(hp) in (int, float) and math.isfinite(hp) and hp >= 8
            and hostile_clear(st, 6) and not state.get_in_wall()
            and safe_for_night_work(state, {**st, "in_water": False} if wading else st,
                                    clear_dist=6, min_hp=8))


def _fishing_swim_allowed(state, st) -> bool:
    """C-1412: only a daytime, healthy, hostile-clear stance may fall back to swimming."""
    hp = st.get("health")
    return (bare(st.get("dimension") or "overworld") == "overworld"
            and st.get("is_day") is True and st.get("ready") is not False
            and st.get("alive") is not False
            and type(hp) in (int, float) and math.isfinite(hp) and hp >= 8
            and hostile_clear(st, 6))


def _cool_fishing_water(state, pos) -> None:
    """C-1412: park one scanned water anchor so the next round does not retry it immediately."""
    memo_for(state).record_blocked_region(*_fishing_anchor_region(_dim(state), _cell(pos)),
                                          ttl_s=_FISH_SWIM_COOLDOWN_S)


def _nearest_live_fish(st, rows):
    return min(rows, key=lambda row: eye_to_point_dist(st, row["pos"]), default=None)


def _reachable_live_fish(ex, st, rows):
    """C-1412: prefer any other fish the current stance can already take."""
    for row in sorted(rows, key=lambda row: eye_to_point_dist(st, row["pos"])):
        if _entity_in_reach(ex, st, row["pos"], _FISH_BUCKET_EYE_REACH, _WATER_PASSABLE):
            return row
        if shore_reachable(ex, st, row):
            return row
    return None


def _fish_bank_item(state):
    return next((item for item in _FISH_BANK_ITEMS if state.count(item) >= 1), None)


def _fish_bank_site(ex, state, st, ent):
    """C-1531：选一格可放垫块的水面，站上去后眼睛能到目标。返回 (水面格, 站立格)。"""
    if _fish_bank_item(state) is None:
        return None
    target = (ent or {}).get("pos")
    if not target:
        return None
    scan = scan_blocks(ex, state, "water", radius=_FISH_BANK_SCAN_RADIUS, limit=16)
    if scan.get("ready") is False:
        return None
    waters = [tuple(row["pos"]) for row in scan.get("blocks") or ()]
    if not waters:
        return None
    cells = []
    for x, y, z in waters:
        cells.extend(((x, y + 1, z), (x, y + 2, z),
                      *((x + dx, y + dy, z + dz) for dy in (0, 1, 2) for dx, dz in CARDINALS)))
    terrain = SkillTerrain(ex, cells)
    origin = feet_pos(st)
    solid = AIR | {"water", "flowing_water", "lava", "flowing_lava", ""}
    sites = []
    for wx, wy, wz in waters:
        pad, top = (wx, wy, wz), (wx, wy + 1, wz)
        if (terrain.name(pad) != "water" or is_protected_cell(pad)
                or not terrain.is_air(top) or not terrain.is_air((wx, wy + 2, wz))
                or not any(terrain.name((wx + dx, wy + dy, wz + dz)) not in solid
                           for dx, dz in CARDINALS for dy in (0, 1))):
            continue
        pad_status = {**st, "pos": [wx + 0.5, wy + 1.0, wz + 0.5]}
        if eye_to_point_dist(pad_status, target) > _FISH_BUCKET_EYE_REACH:
            continue
        for dx, dz in CARDINALS:
            stand = next((cell for sy in (wy + 1, wy, wy + 2)
                          if terrain.is_standable(cell := (wx + dx, sy, wz + dz))
                          and math.dist(foot_center(cell), block_center(pad)) <= PLACE_REACH), None)
            if stand is not None:
                sites.append((math.dist(origin, foot_center(stand)),
                              eye_to_point_dist(pad_status, target), pad, stand))
                break
    if not sites:
        return None
    _, _, pad, stand = min(sites)
    return pad, stand


def _build_fish_bank(ex, state, ent):
    """C-1531：岸边没有干地时在水面放一格垫块，站上去再捞；成不了就回 None 走原兜底。"""
    st = state.refresh_status(ex.client, max_age_s=0)
    site = _fish_bank_site(ex, state, st, ent)
    if site is None:
        return None
    item = _fish_bank_item(state)
    pad, stand = site
    if math.dist(feet_pos(st), foot_center(stand)) > 0.9:
        try:
            yield from move_local(ex, state, foot_center(stand), rng=0.5,
                                  max_distance=_FISH_BANK_SCAN_RADIUS * 2)
        except (EnvBlocked, LocalMoveMiss):
            return None
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _grounded(ex, st, force=True) or math.dist(feet_pos(st), foot_center(stand)) > 1.2:
            return None
    if not can_reach_block(ex, st, pad, reach=PLACE_REACH, passable=_WATER_PASSABLE):
        return None
    receipt = ex.place(item, pos=list(pad), stop_on=("hurt", "death"), retries=0)
    yield rec("place", receipt, item=item, pos=list(pad), purpose="fishing_bank_step")
    voxel_cache_for(state).invalidate(pad, dimension=_dim(state))
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        raise Replan("岸边垫块放置被打断或切换维度")
    refresh_inventory(ex, state)
    if bare(observe_block(ex, pad, force=True).get("name")) != item:
        return None
    try:
        yield from move_local(ex, state, foot_center((pad[0], pad[1] + 1, pad[2])), rng=0.5, max_distance=4)
    except (EnvBlocked, LocalMoveMiss):
        return None
    st = state.refresh_status(ex.client, max_age_s=0)
    if not (st.get("on_ground") is True and not st.get("in_water") and not st.get("submerged")):
        return None
    card_hit("C-1531", f"岸边无干地：在水面 {pad} 垫一格 {item} 并站上去")
    if not fishing_stance_safe(state, st):
        return None
    rows = scan_entities(ex, state, bare(ent["name"]), radius=math.ceil(_FISH_CHASE_RADIUS) + 2)["entities"]
    same = next((row for row in rows if row.get("id") == ent["id"] and live_fish(row)), None)
    if same is not None and _entity_in_reach(ex, st, same["pos"], _FISH_BUCKET_EYE_REACH, _WATER_PASSABLE):
        return same
    return next((row for row in rows if live_fish(row)
                 and _entity_in_reach(ex, st, row["pos"], _FISH_BUCKET_EYE_REACH, _WATER_PASSABLE)), None)


def _chase_live_fish(ex, state, ent, radius, *, live=live_fish, reach=_FISH_BUCKET_EYE_REACH):
    """C-1531：目标游出交互距离时只跟进一步再复核，不整趟放弃。"""
    st = state.refresh_status(ex.client, max_age_s=0)
    if not ent or not live(ent):
        return None
    distance = eye_to_point_dist(st, ent["pos"])
    if distance > _FISH_CHASE_RADIUS:
        return None
    card_hit("C-1531", f"目标游到 {distance:.1f} 格外，跟进一步再捞")
    try:
        yield from _approach(ex, state, ent["pos"], reach=reach, max_distance=radius,
                             rng=0, entity_passable=_WATER_PASSABLE)
    except (EnvBlocked, LocalMoveMiss):
        return None
    st = state.refresh_status(ex.client, max_age_s=0)
    scan = scan_entities(ex, state, bare(ent["name"]), radius=math.ceil(_FISH_CHASE_RADIUS) + 2)
    if scan.get("ready") is False:
        return None
    same = next((row for row in scan["entities"] if row.get("id") == ent["id"] and live(row)), None)
    if same is not None and _entity_in_reach(ex, st, same["pos"], reach, _WATER_PASSABLE):
        return same
    return next((row for row in scan["entities"] if live(row)
                 and _entity_in_reach(ex, st, row["pos"], reach, _WATER_PASSABLE)), None)


def _fish_cooldown_blocked(state, pos, message) -> EnvBlocked:
    """C-1412: park the scanned water anchor and give the loop a 30s wake instead of a 0s Replan."""
    _cool_fishing_water(state, pos)
    card_hit("C-1412", f"{message}，冷却当前水域 30 秒")
    return EnvBlocked(message, missing_predicate=_FISH_SWIM_PREDICATE, searched_volume="半径 8 格",
                      wake_on="cooldown", retry_after_s=_FISH_SWIM_COOLDOWN_S)


def _can_spend_bucket_iron(state):
    from ..loop.reserve import reservation_book_for

    if state.inventory_dirty or not iron_pick_count(state):
        return False
    # C-611 removed the global spare-pick floor after the first pick. Fishing still keeps it.
    reserve = 0 if iron_pick_stock_covered(state) else IRON_PICK_INGOTS
    book = reservation_book_for(state)
    if book is None:
        return state.count("iron_ingot") - reserve >= _BUCKET_INGOTS
    reserved_for_pick = sum(entry.count for entry in book.entries
                            if entry.for_pick and entry.item == "iron_ingot" and entry.mode != "in_transit")
    return book.available(state, "iron_ingot") - max(0, reserve - reserved_for_pick) >= _BUCKET_INGOTS


def fishing_bucket_ready(state, st, memo):
    """Planning evidence only; run verifies the actual table and remaining iron."""
    if state.inventory_dirty:
        return False
    if state.count("bucket") or state.count("water_bucket"):
        return True
    if not _can_spend_bucket_iron(state):
        return False
    if state.count("crafting_table"):
        return True
    dim = state.world_scope()[0]
    try:
        return any(eye_to_block_dist(st, pos) <= STATION_EYE_REACH
                   and not memo.is_blocked(pos, dimension=dim, category="station")
                   for pos in memo.stations("crafting_table", dimension=dim))
    except Replan:
        return False


def bucket_fish_seen(terrain, status, rows, radius):
    targets = []
    for ent in rows:
        health = ent.get("health")
        if (bare(ent.get("name")) not in _FISH_SPECIES
                or (type(health) in (int, float) and health <= 0)
                or math.dist(status["pos"], ent["pos"]) > radius):
            continue
        if eye_to_point_dist(status, ent["pos"]) <= _FISH_BUCKET_EYE_REACH:
            return True
        targets.append(ent)
    stances = _entity_stances(terrain, status, targets, _FISH_BUCKET_EYE_REACH)
    for ent in targets:
        need, dest = _reach_dest(terrain, status, ent["pos"], _FISH_BUCKET_EYE_REACH, terrain=stances)
        if not need or (dest is not None and math.dist(status["pos"], dest) <= radius):
            return True
    return False


def _ensure_campfire(ex, state) -> str:
    if state.count("campfire") >= 1:
        return "campfire"
    if state.count("soul_campfire") >= 1:
        return "soul_campfire"
    if not _can_craft_campfire(state):
        raise Replan("背包缺少营火或合成材料（3原木+3木棍+1煤炭/木炭）")
    yield from _ensure_sticks(ex, state, 3, reserve_logs=3)
    table = yield from _ready_crafting_table(ex, state, "campfire", reserve_planks=12)
    result = yield from craft_recipe(ex, state, "campfire", table_pos=table)
    if result["gained"] > 0:
        card_hit("C-697", "使用原木、木棍和煤或木炭合成营火")
    return "campfire"


def _lit_campfire(block: dict) -> bool:
    return (bare(block.get("name")) in _CAMPFIRES
            and (block.get("properties") or {}).get("lit") in (True, "true"))


def _nest_fire_support(name):
    return _is_safe_support(name) or name in _LOG_TO_PLANK or name in _PLANK_ITEMS or name == "moss_block"


def _dry_nest_fire_support(block):
    return (_nest_fire_support(bare(block.get("name")))
            and (block.get("properties") or {}).get("waterlogged") not in (True, "true"))


def _dry_nest_platform_support(block):
    name = bare(block.get("name"))
    info = BLOCK_TABLE.get(name)
    # The existing footing whitelist includes mud, which is not a full cube.
    return (info is not None and info.collision == "block" and not info.falling
            and not info.danger and name != "mud" and _dry_nest_fire_support(block))


def _clearable_nest_cover(block, *, soil):
    name = bare(block.get("name"))
    return ((name in _NEST_SURFACE_COVER if soil else name.endswith("_leaves"))
            and block.get("diggable") is not False
            and (block.get("properties") or {}).get("waterlogged") not in (True, "true"))


def _nest_fire_site(ex, npos):
    # Java checks only the nest's vertical column. Read at most two cells past
    # the normal floor to allow a short pedestal.
    nx, ny, nz = npos
    depth = _NEST_SMOKE_DEPTH
    column = [(nx, ny - dy, nz) for dy in range(1, depth + _NEST_PAD_BUDGET + 2)]
    terrain = SkillTerrain(ex, column)
    leaves = []
    for i, pos in enumerate(column):
        name = terrain.name(pos)
        if name in AIR:
            continue
        if name.endswith("_leaves"):
            leaves.append((pos, False))
            continue
        if i < depth and name in _CAMPFIRES and _lit_campfire(terrain.block(pos)):
            return pos, leaves[::-1], [], True, None
        if i < 2 and name in _NEST_SURFACE_COVER:
            for j in range(i + 1, i + 3):
                if terrain.name(column[j]) in _NEST_SURFACE_COVER:
                    continue
                if (_dry_nest_fire_support(terrain.block(column[j]))
                        and all(_clearable_nest_cover(terrain.block(p), soil=True) for p in column[i:j])):
                    # Dig soil top-down so a sand/gravel layer can't fall into the next target.
                    clear = [(p, True) for p in column[i:j]] + leaves[::-1]
                    return column[j - 1], clear, [], False, None
                break
        if i == 0 or not _nest_fire_support(name):
            return None
        if terrain.used_section:
            card_hit("C-489", "蜂巢下使用分节地形筛选营火放置点")
        return column[min(i, depth) - 1], leaves[::-1], column[depth:i][::-1], False, None
    return _nest_platform_site(ex, column[:depth], leaves)


def _nest_platform_site(ex, smoke_column, leaves):
    # Only an otherwise suspended column reaches this branch. A cantilever
    # may have at most two non-falling blocks, at the same height as its anchor.
    layers = [((x, y, z), (x, y - 1, z)) for x, y, z in reversed(smoke_column)]
    terrain = SkillTerrain(ex, (
        (x + dx, y, z + dz) for _, (x, y, z) in layers
        for dx in range(-_NEST_PAD_BUDGET, _NEST_PAD_BUDGET + 1)
        for dz in range(-_NEST_PAD_BUDGET + abs(dx), _NEST_PAD_BUDGET - abs(dx) + 1)
    ), fresh=True)

    def neighbors(pos):
        x, y, z = pos
        return ((x + dx, y, z + dz) for dx, dz in CARDINALS)

    def is_anchor(pos):
        return (_nest_fire_support(terrain.name(pos)) and not is_protected_cell(pos)
                and _dry_nest_platform_support(terrain.block(pos)))

    two_pad_site = None
    for fire, pad in layers:
        clear = [(pos, soil) for pos, soil in reversed(leaves) if pos[1] >= fire[1]]
        if (terrain.name(pad) not in AIR or is_protected_cell(pad) or is_protected_cell(fire)
                or any(is_protected_cell(pos) or not _clearable_nest_cover(terrain.block(pos), soil=soil)
                       for pos, soil in clear)):
            continue
        for side in neighbors(pad):
            if is_anchor(side):
                return fire, clear, [pad], False, side
            if two_pad_site is None and terrain.name(side) in AIR and not is_protected_cell(side):
                for anchor in neighbors(side):
                    if anchor != pad and is_anchor(anchor):
                        two_pad_site = fire, clear, [side, pad], False, anchor
                        break
    return two_pad_site


def _nest_pad_supplies(ex, state, npos, required):
    refresh_inventory(ex, state)
    supplies = []
    for item in _NEST_PAD_ITEMS:
        supplies.extend([item] * min(state.count(item), required - len(supplies)))
        if len(supplies) == required:
            return supplies
    raise _nest_fire_blocked(state, npos, f"高挂蜂巢需要至少 {required} 块不受重力影响的垫块")


def _nest_fire_blocked(state, npos, reason):
    memo_for(state).record_blocked_region(f"nest_campfire:{_dim(state)}", npos, ttl_s=_NEST_FIRE_COOLDOWN_S)
    card_hit("C-785", f"蜂巢 {npos} 缺少安全营火位置，冷却 600 秒")
    return EnvBlocked(f"{reason}（蜂巢 {npos}）", missing_predicate="campfire_site:bee_nest",
                      searched_volume="蜂巢正下方 5 格", wake_on="cooldown", retry_after_s=_NEST_RESCAN_S)


def _approach_nest_fire(ex, state, npos, pos):
    try:
        st = state.refresh_status(ex.client, max_age_s=0)
        if overlaps_player_aabb(st["pos"], pos):
            dest = _standable_near(ex, block_center(pos), st["pos"], DIG_EYE_REACH, target_block=pos)
            if dest is None:
                raise _blocked("营火位置附近无安全站位", "standable_approach", "营火附近")
            yield from move_local(ex, state, dest, rng=0)
            card_hit("C-785", f"移到烟柱旁站位以腾出蜂巢 {npos} 的营火操作格")
        else:
            yield from _approach(ex, state, pos, reach=DIG_EYE_REACH, max_distance=16, is_block=True)
    except (EnvBlocked, LocalMoveMiss) as exc:
        raise _nest_fire_blocked(state, npos, "营火位置附近无可达站位") from exc
    st = state.refresh_status(ex.client, max_age_s=0)
    if (not _grounded(ex, st) or overlaps_player_aabb(st["pos"], pos)
            or not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, passable=_PASSABLE,
                                   reject_waterlogged=True)):
        raise _nest_fire_blocked(state, npos, "未确认可安全操作营火位置")
    return st


def _nest_platform_reachable(ex, source, pos, support):
    return (not overlaps_player_aabb(feet_pos(source), pos)
            and all(can_reach_block(ex, source, target, reach=PLACE_REACH, sneaking=True, passable=_PASSABLE,
                                    reject_waterlogged=True) for target in (pos, support)))


def _place_nest_platform_block(ex, state, npos, pos, item, support, anchor, *, lighting=False):
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _nest_platform_reachable(ex, st, pos, support):
        cells = tuple(_stance_cells(block_center(pos), target_block=pos))
        terrain = SkillTerrain(ex, standing_cells(cells))
        dest = min((p for cell in cells if section_standable_cell(ex, terrain, cell)
                    and _nest_platform_reachable(ex, p := cell_point(cell), pos, support)),
                   key=lambda p: math.dist(p, st["pos"]), default=None)
        if dest is None:
            raise _nest_fire_blocked(state, npos, "侧接营火平台附近无可达站位")
        try:
            yield from move_local(ex, state, dest, rng=0)
        except LocalMoveMiss as exc:
            raise _nest_fire_blocked(state, npos, "侧接营火平台附近无可达站位") from exc

    def check_status(now):
        if not _grounded(ex, now, force=True) or not _nest_platform_reachable(ex, now, pos, support):
            raise _nest_fire_blocked(state, npos, "未确认可安全操作侧接营火平台")
        if any(is_protected_cell(cell) for cell in (pos, support, anchor)):
            raise _nest_fire_blocked(state, npos, "侧接营火平台涉及受保护位置")
        if (not _dry_nest_platform_support(observe_block(ex, support, force=True))
                or (anchor != support and not _dry_nest_platform_support(observe_block(ex, anchor, force=True)))):
            raise _nest_fire_blocked(state, npos, "侧接营火平台缺少干燥整块支撑")
        if lighting and not _nest_smoke_clear(ex, npos, pos):
            raise _nest_fire_blocked(state, npos, "点燃前烟路未确认净空")

    return (yield from place_block(ex, state, item, pos, check_status=check_status))


def _nest_smoke_clear(ex, npos, cpos):
    smoke_cells = [(npos[0], y, npos[2]) for y in range(cpos[1] + 1, npos[1])]
    terrain = SkillTerrain(ex, smoke_cells, fresh=True)
    return all(terrain.name(pos) in AIR for pos in smoke_cells)


def _ensure_campfire_under_nest(ex, state, npos: tuple[int, int, int]):
    site = _nest_fire_site(ex, npos)
    if site is None:
        raise _nest_fire_blocked(state, npos, "蜂巢正下方缺少安全营火位置")
    cpos, clear, pads, existing, anchor = site
    excavate = any(soil for _, soil in clear)
    floor = (cpos[0], cpos[1] - 1, cpos[2])
    if not existing:
        campfire_item = yield from _ensure_campfire(ex, state)
    # C-955 deliberately reserves two blocks for a vertical pedestal. The
    # lateral platform needs precisely the chosen cantilever's length.
    pad_items = _nest_pad_supplies(ex, state, npos, len(pads) if anchor else _NEST_PAD_BUDGET) if pads else ()
    for pos, soil in clear:
        st = yield from _approach_nest_fire(ex, state, npos, pos)
        block = observe_block(ex, pos, force=True)
        name = bare(block.get("name"))
        if name in AIR:
            continue
        if (not _clearable_nest_cover(block, soil=soil)
                or pos in _support_cells(st["pos"])
                or (anchor is not None and is_protected_cell(pos))
                or (soil and not _dry_nest_fire_support(observe_block(ex, floor, force=True)))):
            raise _nest_fire_blocked(state, npos, "营火烟路覆土或树叶不可安全清理")
        receipt = ex.dig(list(pos), collect=False, stop_on=("hurt", "death"))
        voxel_cache_for(state).invalidate(pos, dimension=_dim(state))
        if not soil:
            card_hit("C-785", f"为蜂巢 {npos} 清理营火烟路树叶 {pos}")
        yield rec("dig", receipt, pos=list(pos))
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("清理营火烟路中断")
        if bare(observe_block(ex, pos, force=True).get("name")) not in AIR:
            raise _nest_fire_blocked(state, npos, "清理后未确认营火烟路净空")
        if soil:
            card_hit("C-955", f"清除蜂巢 {npos} 下方浅层覆土 {pos}")
    support = anchor
    for pos, item in zip(pads, pad_items):
        if anchor is not None:
            yield from _place_nest_platform_block(ex, state, npos, pos, item, support, anchor)
            support = pos
            continue
        yield from _approach_nest_fire(ex, state, npos, pos)
        if not _dry_nest_fire_support(observe_block(ex, (pos[0], pos[1] - 1, pos[2]), force=True)):
            raise _nest_fire_blocked(state, npos, "营火垫块下方缺少干燥实心支撑")
        yield from place_block(ex, state, item, pos)
        card_hit("C-955", f"为高悬蜂巢 {npos} 放置营火底座 {pos}")
    if not existing:
        if anchor is not None:
            fire = yield from _place_nest_platform_block(ex, state, npos, cpos, campfire_item, floor, anchor,
                                                        lighting=True)
        else:
            yield from _approach_nest_fire(ex, state, npos, cpos)
            if not _dry_nest_fire_support(observe_block(ex, floor, force=True)):
                raise _nest_fire_blocked(state, npos, "营火下方缺少干燥实心支撑")
            fire = yield from place_block(ex, state, campfire_item, cpos)
        if not _lit_campfire(fire):
            raise _nest_fire_blocked(state, npos, "放置后未确认营火点燃")
    if (pads or excavate) and not _nest_smoke_clear(ex, npos, cpos):
        raise _nest_fire_blocked(state, npos, "营火点燃后烟路未确认净空")
    if anchor is not None:
        card_hit("C-1184", f"为悬空蜂巢 {npos} 侧接 {len(pads)} 格营火平台并确认点燃")
    elif npos[1] - cpos[1] >= 4:
        card_hit("C-785", f"使用蜂巢正下方第 {npos[1] - cpos[1]} 格的营火")


def _approach_full_nest(ex, state, npos, radius):
    try:
        yield from _approach(ex, state, npos, reach=STATION_EYE_REACH, max_distance=radius, is_block=True)
    except Replan as err:
        code, detail = failure(err)
        if (not (isinstance(err, LocalMoveMiss) or code in ("path_not_found", "stalled"))
                or detail.get("cause") or detail.get("interrupted_by") or detail.get("dimension_changed")):
            raise
        st = state.refresh_status(ex.client, max_age_s=0)
        need, dest = _reach_dest(ex, st, npos, STATION_EYE_REACH, is_block=True)
        if not need:
            return
        if dest is None or math.dist(feet_pos(st), dest) > approach_move_limit(radius, reach=STATION_EYE_REACH):
            raise
        memo = memo_for(state)
        if memo.is_blocked(npos, dimension=_dim(state), category="landmark"):
            raise
        card_hit("C-1184", "近场蜂巢普通接近失败，改走可修路的精确站位")
        yield from walk_to_landmark_anchor(ex, state, st, npos, label="bee_nest", rng=0, approach=block_cell(dest))
        if not can_reach_block(ex, state.st, npos, reach=STATION_EYE_REACH, passable=_PASSABLE):
            raise Replan("地标修路后仍未确认可触及蜂巢")


def _prepare_smoked_nest(ex, state, npos, radius):
    harvest_pos = tuple(state.pos)
    yield from _ensure_campfire_under_nest(ex, state, npos)
    st = state.refresh_status(ex.client, max_age_s=0)
    if (tuple(st["pos"]) != harvest_pos
            and not can_reach_block(ex, st, npos, reach=STATION_EYE_REACH, passable=_PASSABLE)
            and _standable_cell(ex, harvest_pos)
            and can_reach_block(ex, harvest_pos, npos, reach=STATION_EYE_REACH, passable=_PASSABLE)):
        move_limit = int(approach_move_limit(radius, reach=STATION_EYE_REACH))
        check_start = None
        if move_limit > radius and os.getenv("MCAGENT_CARD_HITS"):
            def check_start(start):
                if radius < math.dist(feet_pos(start), harvest_pos) <= move_limit:
                    card_hit("C-939", "共用裕度放行原半径外的蜂巢采集站位")
        yield from move_local(ex, state, harvest_pos, rng=0, max_distance=move_limit, check_start=check_start)
        card_hit("C-785", f"营火就绪后返回蜂巢 {npos} 的可采集站位")
    yield from _approach_full_nest(ex, state, npos, radius)


def _pick_smelt_fuel(state, need_items: int) -> tuple[str, int, int] | None:
    for item, rate in _SMELT_FUELS:
        avail = state.count(item)
        if avail < 1:
            continue
        batch = min(need_items, int(avail * rate))
        if batch >= 1:
            return item, math.ceil(batch / rate), batch
    return None


def _mine_raw_copper(ex, state, target_total: int, radius: int):
    while state.count("copper_ingot") + state.count("raw_copper") < target_total:
        pick = best_pickaxe(state)
        if pick not in STONE_OR_BETTER_PICKS:
            return
        scan = scan_blocks(ex, state, _COPPER_ORES, radius=radius, limit=8)
        if scan.get("ready") is False or not scan["blocks"]:
            return
        st = state.refresh_status(ex.client, max_age_s=0)
        ox, oy, oz = _cell(st["pos"])
        cands = [tuple(b["pos"]) for b in sorted(scan["blocks"], key=lambda b: eye_to_block_dist(st, b["pos"]))
                 if not (b["pos"][0] == ox and b["pos"][2] == oz and b["pos"][1] < oy)]
        if not cands:
            return
        opos = cands[0]
        yield from _approach(ex, state, opos, reach=DIG_EYE_REACH, max_distance=radius, is_block=True)
        yield from equip_item(ex, state, pick, "hand")
        st = state.refresh_status(ex.client, max_age_s=0)
        if not can_reach_block(ex, st, opos, reach=API_DIG_EYE_REACH):
            return
        before_raw = state.count("raw_copper")
        receipt = ex.dig(list(opos), collect=True)
        voxel_cache_for(state).invalidate(opos, dimension=_dim(state))
        yield rec("dig", receipt, pos=list(opos))
        refresh_inventory(ex, state)
        if state.count("raw_copper") <= before_raw:
            try:
                yield from collect_drops(ex, state, "raw_copper", count=1, radius=6, max_targets=2)
            except EnvBlocked:
                pass
            refresh_inventory(ex, state)
            if state.count("raw_copper") <= before_raw:
                return


def _smelt_copper_ingots(ex, state, target_ingots: int, radius: int):
    if state.count("copper_ingot") >= target_ingots:
        return
    need = target_ingots - state.count("copper_ingot")
    if state.count("raw_copper") < need:
        yield from _mine_raw_copper(ex, state, target_ingots, radius)
    need = target_ingots - state.count("copper_ingot")
    if need <= 0 or state.count("raw_copper") < need:
        return
    book = lease_book_for(state)
    dim = bare(state.st.get("dimension") or "overworld")
    scan = scan_blocks(ex, state, ("blast_furnace", "furnace"), radius=16, limit=6)
    fpos = None
    station_kind = "furnace"
    stations = [
        b for b in scan["blocks"] if book.get_lease(b["pos"], dimension=dim) is None
    ] if scan.get("ready") is not False else []
    if stations:
        st = state.refresh_status(ex.client, max_age_s=0)
        best = min(stations, key=lambda b: eye_to_block_dist(st, b["pos"]))
        fpos = tuple(best["pos"])
        station_kind = bare(best.get("name")) or "furnace"
    elif (
        (known := find_known_station(ex, state, "furnace", max_dist=16.0)) is not None
        and book.get_lease(known, dimension=dim) is None
    ):
        fpos = known
    temporary = fpos is None
    if temporary:
        bag_furnace = next((kind for kind in ("blast_furnace", "furnace") if state.count(kind)), None)
        if bag_furnace is None:
            return
        station_kind = bag_furnace
    yield from ensure_plank_fuel(ex, state, need, allow_lava_bucket=False)
    fuel_choice = _pick_smelt_fuel(state, need)
    if fuel_choice is None:
        return
    fuel_item, fuel_count, batch = fuel_choice
    if batch < need:
        return

    def smelt(pos):
        target = {"pos": list(pos)}
        scope, epoch = state.world_scope(), ex._preempt_epoch
        origin, hp, hurt_at = tuple(state.pos), state.hp, state.last_hurt_at

        def check_stance():
            now = state.refresh_status(ex.client, max_age_s=0)
            if (state.world_scope() != scope or ex._preempt_epoch != epoch or tuple(state.pos) != origin
                    or not now.get("alive", True) or not now.get("ready", True)
                    or state.hp < hp or state.last_hurt_at > hurt_at
                    or (state.safety_intent or {}).get("severity") == "urgent"):
                raise Replan("铜炉作业被安全调度抢占或站位已变化")
            if temporary:
                require_temp_station_clear(now)

        if temporary:
            check_stance()
            card_hit("C-1086", f"用已放置的临时 {station_kind} 熔炼涂蜡用铜锭")
        view = yield from window_view(ex, target)
        if bare(view.get("window")) not in ("furnace", "blast_furnace"):
            return
        if ready_out := window_amount(view, "output", "copper_ingot"):
            yield from collect_furnace(ex, state, target, item="copper_ingot", count=ready_out,
                                       view=view, inspect_after=False)
            if state.count("copper_ingot") >= target_ingots:
                return
            view = yield from window_view(ex, target)
        if not window_section(view, "input"):
            yield from load_furnace(
                ex, state, target, raw_item="raw_copper", raw_count=need,
                fuel_item=fuel_item, fuel_count=fuel_count, view=view, output_item="copper_ingot",
                check_safety=check_stance if temporary else None,
            )

        # Give a portable furnace time to empty its whole batch before reclamation.
        interval = 2.0 if temporary else 0.5
        polls = math.ceil((need * smelt_seconds_per_item(station_kind) + 5.0) / interval) + 1 if temporary else 16
        reopened = False
        for attempt in range(polls):
            if attempt:
                time.sleep(interval)
            if temporary:
                check_stance()
            try:
                view = yield from window_view(ex, target, retries=0)
            except Replan as exc:
                code, extra = failure(exc)
                if (reopened or code != "no_window" or str(exc) != str(exc.__cause__)
                        or extra.get("interrupted_by") or extra.get("dimension_changed")
                        or extra.get("cause") in ("hurt", "death", "server_changed")):
                    raise
                yield rec("window_view", target=target, error_code=code)
                check_stance()
                if bare(observe_block(ex, pos, force=True).get("name")) != station_kind:
                    raise
                reopened = True
                card_hit("C-1086", "铜炉轮询遇 no_window，复核原炉后重开一次")
                view = yield from window_view(ex, target, retries=0)
            if temporary:
                check_stance()
            if ready_out := window_amount(view, "output", "copper_ingot"):
                yield from collect_furnace(ex, state, target, item="copper_ingot", count=ready_out,
                                           view=view, inspect_after=False)
                if state.count("copper_ingot") >= target_ingots:
                    return
            elif not window_section(view, "input"):
                return

    if temporary:
        yield from temp_station(
            ex, state, state.st, station_kind, work=smelt, reuse=False,
            available=lambda pos: book.get_lease(pos, dimension=dim) is None,
        )
    else:
        yield from _approach(ex, state, fpos, reach=STATION_EYE_REACH, max_distance=16, is_block=True)
        yield from smelt(fpos)


class _OverworldSkill(Skill):
    verified, _done_msg = "offline", "未确认技能完成"

    def _begin(self, ex, state, *, check_start=True):
        self._done = False
        refresh_inventory(ex, state)
        if reason := self.blocked(state):
            raise Replan(reason)
        if check_start and not self.can_start(state):
            raise Replan(f"{self.name} 当前条件不满足")

    def verify_done(self, state, before_counts=None) -> str:
        ok = getattr(self, "_done", False) or (bool(before_counts) and self._delta_done(state, before_counts))
        return "" if ok else self._done_msg

    def _delta_done(self, state, before: dict) -> bool: return False


@register
class SummonIronGolem(_OverworldSkill):
    name, description, goal = "summon_iron_golem", "用 4 个铁块与南瓜召唤铁傀儡，普通南瓜先雕刻", "t2:iron_golem"
    verified = "live"
    _done_msg = "未确认铁傀儡召唤"

    @staticmethod
    def _pumpkin_targets(state, memo=None):
        st = state.st
        if not st.get("pos"):
            return
        memo = memo_for(state) if memo is None else memo
        travel_ready = None
        for row in memo.query("pumpkin", origin=st["pos"]):
            distance = eye_to_block_dist(st, row.pos)
            if distance <= _GOLEM_LOCAL_PUMPKIN_RADIUS:
                yield row
            elif distance <= _GOLEM_PUMPKIN_RADIUS:
                if travel_ready is None:
                    travel_ready = landmark_travel_ready(state, st, night=is_night_shelter_window(st))
                if travel_ready:
                    yield row

    @classmethod
    def pumpkin_material(cls, state, memo=None):
        if state.count("carved_pumpkin"):
            return "carved_pumpkin"
        plain = bool(state.count("pumpkin"))
        for row in cls._pumpkin_targets(state, memo):
            if row.block == "carved_pumpkin":
                return row.block
            plain |= row.block == "pumpkin"
        return "pumpkin" if plain else None

    @staticmethod
    def _legacy_iron_reserve(state):
        pick_reserve = 0 if iron_pick_status(state) == "ok" else IRON_PICK_INGOTS
        return pick_reserve + sum(
            cost for cost, names in _GOLEM_IRON_RESERVES if not any(state.count(name) for name in names)
        )

    @classmethod
    def iron_shortfall(cls, state, *, carve=False):
        cost = 9 * max(0, 4 - state.count("iron_block"))
        if carve and not state.count("shears"):
            cost += _SHEARS_INGOTS
        if not cost:
            return 0  # Finished materials need no additional iron spend or reserve funding.
        ingots = state.count("iron_ingot")
        if ("minecraft:story/shiny_gear" in state.completed_advancements
                or any(map(state.count, _GOLEM_CORE_GEAR))):
            reserve = iron_pick_reserve(state, "iron_ingot")
            if (cost + reserve <= ingots and os.getenv("MCAGENT_CARD_HITS")
                    and ingots < cost + cls._legacy_iron_reserve(state)):
                card_hit("C-1390", "铁傀儡成熟装备只保留补镐铁锭，解锁合成")
        else:
            reserve = cls._legacy_iron_reserve(state)
        return max(0, cost + reserve - ingots)

    @classmethod
    def _can_carve(cls, state):
        return not cls.iron_shortfall(state, carve=True)

    @staticmethod
    def site_blocker(state) -> str:
        if _dim(state) != "overworld" or state.is_in_sealed_shelter():
            return "铁傀儡需要主世界开阔站位"
        if best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
            return "缺少失败时能回收铁块的镐"
        return ""

    @classmethod
    def blocked(cls, state, *, memo=None) -> str:
        if reason := cls.site_blocker(state):
            return reason
        if cls.iron_shortfall(state):
            return "缺少 4 个铁块或其等量铁锭"
        head = cls.pumpkin_material(state, memo)
        if not head:
            return "未持有或观测到可安全接近的南瓜"
        if head == "pumpkin" and not cls._can_carve(state):
            return "需雕刻南瓜，或普通南瓜加剪刀／合成铁块后富余的 2 个铁锭"
        return ""

    def _collect_known_pumpkin(self, ex, state):
        memo = memo_for(state)
        can_carve = self._can_carve(state)
        for row in self._pumpkin_targets(state, memo):
            if row.block == "pumpkin" and not can_carve:
                continue
            pos = row.pos
            st = state.refresh_status(ex.client, max_age_s=0)
            if eye_to_block_dist(st, pos) > _GOLEM_LOCAL_PUMPKIN_RADIUS:
                card_hit("C-1390", "铁傀儡已观测南瓜超过近场，沿分段地标路线采集")
                try:
                    yield from walk_to_landmark_anchor(ex, state, st, pos, label="pumpkin", cool_on_failure=False)
                except (LandmarkRouteBlocked, NavRouteBlocked):
                    memo.mark_unreachable(pos, category="pumpkin", block=row.block, reason="unreachable")
                    continue
            try:
                yield from _approach(ex, state, pos, reach=DIG_EYE_REACH,
                                     max_distance=_GOLEM_LOCAL_PUMPKIN_RADIUS, is_block=True)
            except (EnvBlocked, LocalMoveMiss):
                memo.mark_unreachable(pos, category="pumpkin", block=row.block, reason="unreachable")
                continue
            name = bare(observe_block(ex, pos, force=True).get("name"))
            if name not in PUMPKIN_BLOCKS:
                if name:
                    memo.mark_depleted(pos, category="pumpkin")
                continue
            if name == "pumpkin" and not can_carve:
                continue
            st = state.refresh_status(ex.client, max_age_s=0)
            if not self._can_dig(ex, st, pos):
                memo.mark_unreachable(pos, category="pumpkin", block=name, reason="unreachable")
                continue
            card_hit("C-644", "采集雷达已记录且现场复核可挖的南瓜")
            yield from self._dig(ex, state, pos)
            if bare(observe_block(ex, pos, force=True).get("name")) in AIR:
                memo.mark_depleted(pos, category="pumpkin")
            refresh_inventory(ex, state)
            if state.count(name):
                return
        raise _blocked("没有可采集并带回的已知南瓜", "reachable:pumpkin", f"半径 {_GOLEM_PUMPKIN_RADIUS} 格")

    def _find_t_shape(self, ex, state):
        st = state.refresh_status(ex.client, max_age_s=0)
        ox, oy, oz = _cell(st["pos"])
        offsets = sorted(((dx, dz) for dx in range(-3, 4) for dz in range(-3, 4) if dx or dz),
                         key=lambda d: d[0] ** 2 + d[1] ** 2)
        sites = [(ox + dx, y, oz + dz) for y in (oy, oy - 1, oy + 1) for dx, dz in offsets]

        def footprint(base, levels):
            bx, by, bz = base
            return ((bx + dx, by + dy, bz + dz)
                    for dx in (-1, 0, 1) for dz in (-1, 0, 1) for dy in levels)

        terrain = SkillTerrain(ex, (cell for base in sites for cell in footprint(base, range(-1, 3))))

        def read_cell(cell):
            return {"name": terrain.name(cell)}

        for base in sites:
            if not all(_is_safe_support(terrain.name(p)) for p in footprint(base, (-1,))):
                continue
            if not all(terrain.is_air(p) for p in footprint(base, (0, 1, 2))):
                continue
            bx, by, bz = base
            axes = ((1, 0), (0, 1)) if abs(bz - oz) >= abs(bx - ox) else ((0, 1), (1, 0))
            for ax, az in axes:
                pts = (base, (bx, by + 1, bz), (bx + ax, by + 1, bz + az),
                       (bx - ax, by + 1, bz - az), (bx, by + 2, bz))
                if any(overlaps_player_aabb(st["pos"], p) for p in pts):
                    continue
                if not all(can_reach_block(ex, st, p, reach=STATION_EYE_REACH, read_block=read_cell) for p in pts):
                    continue
                if terrain.used_section:
                    card_hit("C-489", "铁傀儡使用分节地形筛选 T 字净空")
                card_hit("C-644", "找到有平整支撑且三层净空的 3×3 铁傀儡工位")
                return pts
        return None

    @staticmethod
    def _can_dig(ex, st, pos):
        return (pos not in _support_cells(st["pos"])
                and _grounded(ex, st, force=True)
                and can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, passable=_PASSABLE))

    @staticmethod
    def _dig(ex, state, pos):
        receipt = ex.dig(list(pos), collect=True, stop_on=_GOLEM_STOP_ON)
        voxel_cache_for(state).invalidate(pos, dimension=_dim(state))
        yield rec("dig", receipt, pos=list(pos))
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("铁傀儡材料挖掘中断")

    @staticmethod
    def _summoned(ex, state, shape, before_head):
        refresh_inventory(ex, state)
        return state.count("carved_pumpkin") < before_head and all(
            bare(observe_block(ex, pos, force=True).get("name")) in AIR for pos in shape
        )

    def _reclaim(self, ex, state, placed, check_status):
        refresh_inventory(ex, state)
        before = state.count("iron_block")
        expected = sum(item == "iron_block" for item, _ in placed)
        for item, pos in reversed(placed):
            if bare(observe_block(ex, pos, force=True).get("name")) != item:
                continue
            st = state.refresh_status(ex.client, max_age_s=0)
            check_status(st)
            if self._can_dig(ex, st, pos):
                card_hit("C-644", "放置失败后拆回本趟确认摆放的材料")
                yield from self._dig(ex, state, pos)
        refresh_inventory(ex, state)
        if state.count("iron_block") < before + expected:
            raise Replan("失败建筑的铁块未全部安全回收入包")

    def run(self, ex, state):
        self._begin(ex, state)
        if not state.count("carved_pumpkin") and not (state.count("pumpkin") and self._can_carve(state)):
            yield from self._collect_known_pumpkin(ex, state)
        scope, hurt_at = state.world_scope(), state.last_hurt_at

        def check_status(st):
            if (state.world_scope() != scope or state.last_hurt_at > hurt_at or st.get("alive") is False
                    or st.get("on_ground") is not True or state.safety_intent
                    or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire"))):
                raise Replan("铁傀儡施工站位或安全条件已变化")
            if reason := self.site_blocker(state):
                raise Replan(reason)

        carve = state.count("carved_pumpkin") < 1
        if state.count("iron_block") < 4:
            yield from _ready_crafting_table(ex, state, "iron_block")
        if (shape := self._find_t_shape(ex, state)) is None:
            raise _blocked("附近缺少有承重和净空的 3×3 铁傀儡工位", "clear_t_shape:iron_golem", "半径 3 格")
        check_status(state.st)
        if carve and state.count("shears") < 1:
            yield from _craft_with_table(ex, state, "shears", "合成剪刀未增加数量", require_table=False)
        while state.count("iron_block") < 4:
            yield from _craft_with_table(ex, state, "iron_block", "合成铁块未增加数量", require_table=False)
        if carve:
            base = shape[0]
            before_carve = state.st["pos"]
            yield from place_block(ex, state, "pumpkin", base, check_status=check_status)
            st = state.refresh_status(ex.client, max_age_s=0)
            check_status(st)
            if not can_reach_block(ex, st, base, reach=STATION_EYE_REACH):
                raise Replan("南瓜放置后不在可见、可雕刻的范围内")
            carved = yield from use_item_on(ex, state, base, "shears", stop_on=_GOLEM_STOP_ON, verify=lambda ev: (
                bare(ev["before"]["block"].get("name")) == "pumpkin"
                and bare(ev["after"]["block"].get("name")) == "carved_pumpkin"
            ))
            if carved["receipt"].get("interrupted_by") or carved["receipt"].get("dimension_changed"):
                raise Replan("雕刻南瓜中断")
            card_hit("C-644", "剪刀雕刻后验确认，准备拾取南瓜作为 T 字结构的头")
            st = state.refresh_status(ex.client, max_age_s=0)
            check_status(st)
            if not self._can_dig(ex, st, base):
                raise Replan("雕刻南瓜不在可见、可挖掘的范围内")
            before = state.count("carved_pumpkin")
            yield from self._dig(ex, state, base)
            refresh_inventory(ex, state)
            if state.count("carved_pumpkin") <= before or not _is_air(ex, base):
                raise Replan("挖掘后未收回雕刻南瓜或底座未清空")
            # /dig collect can move to the pickup; don't build into the new stance.
            st = state.refresh_status(ex.client, max_age_s=0)
            if st["pos"] != before_carve and (shape := self._find_t_shape(ex, state)) is None:
                raise _blocked("拾取南瓜后缺少 3×3 铁傀儡工位", "clear_t_shape:iron_golem", "半径 3 格")

        placed = []

        def place(item, pos):
            n = len(placed)
            yield from place_block(ex, state, item, pos, check_status=check_status,
                                   on_confirmed=lambda cell, _: placed.append((item, cell)))
            if len(placed) == n:
                raise Replan(f"铁傀儡工位 {pos} 已被占用")

        before_head = None
        try:
            for pos in shape[:-1]:
                yield from place("iron_block", pos)
            refresh_inventory(ex, state)
            before_head = state.count("carved_pumpkin")
            yield from place("carved_pumpkin", shape[-1])
            if not self._summoned(ex, state, shape, before_head):
                raise Replan("完整 T 字结构未触发铁傀儡召唤")
        except Replan as exc:
            code, detail = failure(exc)
            if (code in ("interrupted", "dimension_changed", "dead", "not_connected", "not_ready")
                    or detail.get("interrupted_by") or detail.get("dimension_changed") or "抢占" in str(exc)):
                raise
            check_status(state.refresh_status(ex.client, max_age_s=0))
            # The game can consume the pattern before /place ever observes the head.
            if (before_head is not None and code in ("place_failed", "timeout", "read_timeout")
                    and self._summoned(ex, state, shape, before_head)):
                self._done = True
                return
            if placed:
                yield from self._reclaim(ex, state, placed, check_status)
            raise
        self._done = True


@register
class SniperDuel(_OverworldSkill):
    name, description, goal = "sniper_duel", "在 50 格外用弓或弩补射骷髅直至击杀", "t2:sniper_duel"
    verified = "live"
    params = {"radius": Param(int, "搜索骷髅半径", default=64, min=32, max=64)}
    _done_msg = "未确认远距骷髅击杀或狙击手对决进度"
    _advancement = "minecraft:adventure/sniper_duel"
    _min_range = 51
    _max_range = 60

    @staticmethod
    def loadout_plan(state):
        weapon = "crossbow" if state.count("crossbow") and not state.count("bow") else "bow"
        required = {weapon: 1}
        need = 4 - sum(state.count(item) for item in _ARROWS if item != "arrow")
        if need > 0:
            required["arrow"] = need
        return _craft_plan(state, required, {"bow", "arrow"})

    @classmethod
    def blocked(cls, state) -> str:
        if state.count("crossbow") and not state.count("bow") and state.count("firework_rocket"):
            return "无法确认弩的弹药选择，请移除烟花"
        return "缺弓弩、四支箭或对应合成材料" if cls.loadout_plan(state).missing else ""

    def _step_back_site(self, ex, st, target_pos, *, short):
        px, py, pz = st["pos"]
        dx, dz = px - target_pos[0], pz - target_pos[2]
        norm = math.hypot(dx, dz)
        ux, uz = (dx / norm, dz / norm) if norm > 1e-6 else (1.0, 0.0)
        candidates = []
        for dist in (52.0, 51.0, 54.0, 56.0, 58.0, 60.0):
            for deg in (0, 15, -15, 30, -30):
                rad = math.radians(deg)
                rx, rz = ux * math.cos(rad) - uz * math.sin(rad), ux * math.sin(rad) + uz * math.cos(rad)
                for dy in (0, 1, -1):
                    cell = (math.floor(target_pos[0] + rx * dist), math.floor(py) + dy, math.floor(target_pos[2] + rz * dist))
                    dest = cell_point(cell)
                    if (self._min_range <= _hdist(dest, target_pos) <= self._max_range
                            and math.dist(st["pos"], dest) <= (6 if short else 64)):
                        candidates.append((cell, dest))
        terrain = SkillTerrain(ex, standing_cells(c for c, _ in candidates))
        dest = next((p for c, p in candidates if section_standable_cell(ex, terrain, c)
                     and (not short or _retreat_clear(ex, st["pos"], p))), None)
        if terrain.used_section:
            card_hit("C-489", "狙击后退使用分节地形筛选远距安全站位")
        return dest

    @staticmethod
    def _check_safety(state, st, scope, hp, started):
        if st.get("ready") is False or st.get("alive") is False or world_stamp(st) != scope:
            raise Replan("狙击期间生命或世界状态已变化")
        if _hp_critical(state, st) or state.hp < hp or state.last_hurt_at > started:
            card_hit("C-614", "狙击受伤或残血，停止射击")
            raise Replan("狙击受伤或血量不足，交还安全层")
        dist = (st.get("nearest_hostile") or {}).get("dist")
        if type(dist) in (int, float) and dist <= 12:
            card_hit("C-614", "狙击发现 12 格内近敌，停止射击")
            raise Replan("狙击出现近敌，交还安全层")

    @staticmethod
    def _scan_skeletons(ex, state, radius):
        scan = scan_entities(ex, state, "skeleton", radius=radius)
        if not scan["ready"]:
            raise Replan("世界加载尚未就绪")
        return scan["entities"]

    def run(self, ex, state):
        self._done = _completed(ex, self._advancement)
        if self._done:
            return
        self._begin(ex, state)
        radius = self.args["radius"]
        started = time.monotonic()
        st = state.refresh_status(ex.client, max_age_s=0)
        scope, hp = world_stamp(st), state.hp
        targets = self._scan_skeletons(ex, state, radius)
        st = state.st
        self._check_safety(state, st, scope, hp, started)
        candidates = [e for e in targets if not entity_dead(e) and _hdist(st["pos"], e["pos"]) <= self._max_range]
        if not candidates:
            raise _blocked(f"半径 {radius} 格内没有射程内的活骷髅", "visible_entity:skeleton", f"半径 {radius} 格实体")
        target = min(candidates, key=lambda e: (max(0, self._min_range - _hdist(st["pos"], e["pos"])),
                                                abs(_hdist(st["pos"], e["pos"]) - 52)))
        if (loadout := self.loadout_plan(state)).steps:
            yield from loadout.run(ex, state)
            card_hit("C-1254", "确认远处骷髅后就地补齐狙击弓箭")
            st = state.refresh_status(ex.client, max_age_s=0)
            self._check_safety(state, st, scope, hp, started)
        eid = target["id"]
        weapon = "bow" if state.count("bow") else "crossbow"

        def tracked_target():
            return next((e for e in self._scan_skeletons(ex, state, 64) if e["id"] == eid), None)

        def check_safety(status):
            self._check_safety(state, status, scope, hp, started)

        for shot in range(6):
            if _hdist(st["pos"], target["pos"]) < self._min_range:
                dest = self._step_back_site(ex, st, target["pos"], short=shot > 0)
                if dest is None or not _grounded(ex, st):
                    raise _blocked("无法找到 51 格以上安全后退站位", "sniper_range:>=51", f"半径 {radius} 格")
                yield from move_local(ex, state, dest, rng=0, max_distance=6 if shot else 64,
                                      stop_on=("hurt", "death"), check_start=check_safety)
                target = tracked_target()
                st = state.st
                check_safety(st)
                if shot and (_completed(ex, self._advancement) or (target is not None and entity_dead(target))):
                    self._done = True
                    return
                if target is None or entity_dead(target) or _hdist(st["pos"], target["pos"]) < self._min_range:
                    raise Replan("后退后未观测到足够射距的活骷髅")
                if shot:
                    card_hit("C-614", "骷髅靠近后短退，重新核实至少 51 格射距")
            if _hdist(st["pos"], target["pos"]) > self._max_range:
                raise Replan("骷髅已超出狙击射距")
            refresh_inventory(ex, state)
            if not state.count(weapon) or not any(state.count(a) for a in _ARROWS):
                raise Replan("狙击已没有可用弓弩或箭矢")
            for check in range(2):
                checked_pos = target["pos"]
                x, y, z = checked_pos
                retreat = find_level_retreat(ex, st["pos"], checked_pos)
                lane = verify_shot_lane(ex, state, (x, y + 0.5, z), retreat_pos=retreat,
                                        min_horizontal=self._min_range, max_distance=64)
                if lane["status"] != "clear":
                    raise Replan(lane["reason"])
                target = tracked_target()
                st = state.st
                check_safety(st)
                if target is None or entity_dead(target):
                    if shot and ((target is not None and entity_dead(target)) or _completed(ex, self._advancement)):
                        self._done = True
                        return
                    raise Replan("射道复核期间失去活骷髅，未确认击杀")
                horizontal = _hdist(st["pos"], target["pos"])
                if not self._min_range <= horizontal <= self._max_range:
                    card_hit("C-614", "射道复核时骷髅移出 51–60 格，取消发射")
                    raise Replan("射道复核后骷髅已离开 51–60 格射距")
                if (math.dist(checked_pos, target["pos"]) <= 0.5
                        and math.dist(lane["origin"], st["pos"]) <= 0.25):
                    if check:
                        card_hit("C-614", "骷髅或站位移动后重新核实射道")
                    break
            else:
                raise Replan("射道复核期间实体或站位持续移动")
            receipt = ex.shoot(entity_id=eid, weapon=weapon, charge_ms=1100, stop_on=("hurt", "death"))
            yield rec("shoot", receipt, entity_id=eid, weapon=weapon, horizontal=horizontal)
            if receipt.get("interrupted_by") or receipt.get("dimension_changed") or receipt.get("fired") is not True:
                raise Replan("狙击发射被中断或未确认")
            if shot:
                card_hit("C-614", "远距骷髅仍存活，发射补箭")
            elif weapon == "crossbow":
                card_hit("C-614", "使用弩发起远距狙击")

            ticks = (receipt.get("aim") or {}).get("flight_ticks")
            delay = min(2.2, max(1.5, ticks / 20 + 0.2)) if type(ticks) in (int, float) else 1.8
            for _ in range(4):
                check_safety(state.refresh_status(ex.client, max_age_s=0))
                time.sleep(delay / 4)
            target = tracked_target()
            st = state.st
            check_safety(st)
            if _completed(ex, self._advancement) or (target is not None and entity_dead(target)):
                self._done = True
                return
            if target is None:
                raise Replan("骷髅已离开观测范围，未确认击杀或进度")
        raise Replan(self._done_msg)


def _safe_glow_squid_stance(state, status):
    pos = status.get("pos")
    deep = _dim(state) == "overworld" and pos and pos[1] < 30
    clear_dist, min_hp = (10, 10) if deep else (GLOW_SQUID_RADIUS, 12)
    if not (status.get("ready") is True and status.get("on_ground") is True
            and not status.get("is_sleeping") and not status.get("in_water") and not status.get("submerged")
            and not state.safety_intent and not state.active_escape_intent
            and hostile_clear(status, clear_dist)
            and safe_for_night_work(state, status, min_hp=min_hp, clear_dist=clear_dist)):
        return False
    if deep and (status.get("health", 20) < 12 or not hostile_clear(status, GLOW_SQUID_RADIUS)):
        card_hit("C-1407", "深洞干岸按 10 格敌距与 10 点生命放行采集荧光墨囊")
    return True


def _live_glow_squid(entity):
    return bare(entity.get("name")) == "glow_squid" and not entity_dead(entity)


def glow_squid_opportunity(state, status, memo) -> bool:
    scope = state.world_scope()
    if (scope[0] != "overworld" or state.inventory_dirty or state.count("glow_ink_sac")
            or not _safe_glow_squid_stance(state, status) or not status.get("pos")):
        return False
    origin = feet_pos(status)
    return any(
        _live_glow_squid(row) and math.dist(origin, row["pos"]) <= GLOW_SQUID_RADIUS
        and not memo.is_blocked(row["pos"], dimension=scope[0])
        for row in memo.recent_objective_entities(scope, max_age_s=30)
    )


@register
class GatherGlowInk(_OverworldSkill):
    name, description, goal = "gather_glow_ink", "从安全岸边获取附近发光鱿鱼的荧光墨囊", "t2:glow_ink"
    verified = "offline"
    _done_msg = "未确认获得荧光墨囊"

    @classmethod
    def blocked(cls, state):
        return "" if glow_squid_opportunity(state, state.st, memo_for(state)) else "未实见安全近场发光鱿鱼"

    def _delta_done(self, state, before):
        return state.count("glow_ink_sac") > before.get("glow_ink_sac", 0)

    def run(self, ex, state):
        self._begin(ex, state)
        scope = state.world_scope()
        scanned = scan_entities(ex, state, "glow_squid", radius=GLOW_SQUID_RADIUS)["entities"]
        target = _select_entity(
            ex, state.st, scanned, GLOW_SQUID_RADIUS, reach=ENTITY_EYE_REACH, filt=_live_glow_squid,
            entity_passable=_WATER_PASSABLE, reposition_for_los=True,
        )
        if target is None:
            raise _blocked("岸边未见可触达的发光鱿鱼", "visible_entity:glow_squid", "半径 24 格")
        yield from _approach(
            ex, state, target["pos"], reach=ENTITY_EYE_REACH, max_distance=GLOW_SQUID_RADIUS,
            entity_passable=_WATER_PASSABLE,
        )
        current = scan_entities(ex, state, "glow_squid", radius=5)["entities"]
        st = state.st
        if (state.world_scope() != scope or not _safe_glow_squid_stance(state, st)
                or not _grounded(ex, st, force=True)):
            raise Replan("发光鱿鱼岸边站位已不安全")
        if not any(row["id"] == target["id"] and _live_glow_squid(row)
                   and _entity_in_reach(ex, st, row["pos"], ENTITY_EYE_REACH, _WATER_PASSABLE)
                   for row in current):
            raise Replan("发光鱿鱼已离开岸边可达范围")
        card_hit("C-1374", "近场实见发光鱿鱼，从干燥岸边站桩获取墨囊")
        yield rec("attack", ex.attack(target["id"], timeout_ms=4500, chase=False, stop_on=("hurt", "death")),
                  entity_id=target["id"])
        st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or not _safe_glow_squid_stance(state, st):
            raise Replan("拾取荧光墨囊前站位已不安全")
        refresh_inventory(ex, state)
        if not state.count("glow_ink_sac"):
            yield from collect_drops(ex, state, "glow_ink_sac", radius=6, max_targets=1)
        self._done = state.count("glow_ink_sac") > 0


_SIGN_SPOT_RADIUS = 3


def _sign_stock(state):
    """A carried sign, or the matching planks/logs and stick needed to craft one."""
    for sign in SIGN_PLANKS:
        if state.count(sign) >= 1:
            return sign
    for sign, planks in SIGN_PLANKS.items():
        count = state.count(planks)
        # 6 planks for the sign plus 2 more for a stick when none is carried.
        if count >= 6 and (state.count("stick") >= 1 or count >= 8):
            return sign
        if sum(state.count(log) for log, made in _LOG_TO_PLANK.items() if made == planks) >= 2:
            return sign
    return None


def _nearby_sign_spot(ex, state):
    """Empty cell above dry solid ground within 3m, outside protected cells."""
    spot = _clear_floor_site(ex, state, radius=_SIGN_SPOT_RADIUS)
    return None if spot is None or is_protected_cell(spot) else spot


@register
class MakeSignGlow(_OverworldSkill):
    name, description, goal = "make_sign_glow", "对现有或就地放置的告示牌使用荧光墨囊", "t2:glow_sign"
    verified = "live"
    _done_msg = "未确认对告示牌使用荧光墨囊"

    @staticmethod
    def _nearby_sign(state):
        st = state.st
        if st.get("pos"):
            signs = memo_for(state).query("sign", dimension=_dim(state), origin=st)
            if signs and eye_to_block_dist(st, signs[0].pos) <= _SIGN_RADIUS:
                return signs[0].pos
        return None

    @classmethod
    def blocked(cls, state) -> str:
        if state.count("glow_ink_sac") < 1:
            return "背包缺少荧光墨囊"
        if cls._nearby_sign(state) is not None or _sign_stock(state) is not None:
            return ""
        return "附近未扫描到告示牌，背包也没有可自造告示牌的木料"

    def _delta_done(self, state, before: dict) -> bool: return state.count("glow_ink_sac") < before.get("glow_ink_sac", 0)

    def _smear(self, ex, state, sign_pos):
        before_ink = state.count("glow_ink_sac")
        yield from _use_check(ex, state, sign_pos, "glow_ink_sac", lambda ev: state.count("glow_ink_sac") < before_ink or ev["receipt"].get("changed") is True, "未确认荧光墨囊生效")
        self._done = True

    def _craft_sign(self, ex, state, sign):
        planks = SIGN_PLANKS[sign]
        need = 6 + (2 if state.count("stick") < 1 else 0)
        if state.count(planks) < need:
            logs = tuple(log for log, made in _LOG_TO_PLANK.items() if made == planks)
            batches = (need - state.count(planks) + 3) // 4
            if sum(state.count(log) for log in logs) < batches:
                raise Replan(f"缺少 {planks} 或可拆分的对应原木")
            yield from craft_recipe(ex, state, planks, goal_qty=need)
            card_hit("C-1407", f"无现成告示牌：把对应原木拆成 {planks}")
        if state.count("stick") < 1:
            yield from craft_recipe(ex, state, "stick")
        table = yield from _ready_crafting_table(ex, state, sign, reserve_planks=6, local_only=True)
        yield from craft_recipe(ex, state, sign, table_pos=table)
        if state.count(sign) < 1:
            raise Replan(f"合成 {sign} 后背包未确认成品")
        card_hit("C-1407", f"就地合成 {sign} 并准备放置点亮")

    def run(self, ex, state):
        self._begin(ex, state)
        dim = _dim(state)
        if (sign_pos := self._nearby_sign(state)) is not None:
            yield from _approach(ex, state, sign_pos, reach=STATION_EYE_REACH, max_distance=16, is_block=True)
            if _dim(state) != dim:
                raise Replan("靠近告示牌时维度已变化")
            block = SkillTerrain(ex, (sign_pos,), fresh=True).name(sign_pos)
            if block not in SIGN_BLOCKS:
                if block:
                    memo_for(state).forget_seen("sign", sign_pos, dimension=dim)
                raise Replan("未能复核已扫描到的告示牌")
            yield from self._smear(ex, state, sign_pos)
            return

        sign = _sign_stock(state)
        if sign is None:
            raise Replan("附近未扫描到现有告示牌，背包也没有可自造告示牌的木料")
        if state.count(sign) < 1:
            yield from self._craft_sign(ex, state, sign)
        if (spot := _nearby_sign_spot(ex, state)) is None:
            raise _blocked("脚边 3 格内没有可放置告示牌的干燥实心表面", "clear_site:sign", "半径 3 格平面")
        yield from place_block(ex, state, sign, spot)
        card_hit("C-1407", "自造告示牌已放置在脚边空地上，涂抹荧光墨囊")
        if _dim(state) != dim:
            raise Replan("放置告示牌时维度已变化")
        yield from self._smear(ex, state, spot)


@register
class CatchAquaticMob(_OverworldSkill):
    name, description, goal = "catch_aquatic_mob", "靠近鱼类或美西螈并用水桶捕捉", "t2:aquatic_{target}"
    verified = "live"
    params = {"target": Param(str, "目标水生生物", default="fish", choices=("fish", "axolotl")), "radius": Param(int, "搜索半径", default=32, min=8, max=64)}
    _done_msg = "未确认捕获目标水生生物"

    @classmethod
    def blocked(cls, state) -> str:
        return "" if fishing_bucket_ready(state, state.st, memo_for(state)) else "缺水桶或空桶，也没有富余铁锭和近场工作台造桶"

    def can_start(self, state) -> bool:
        if not state.inventory_dirty and (state.count("water_bucket") or state.count("bucket")):
            return self.args["target"] == "fish" or not axolotl_capture_blocked(
                state, state.st, memo_for(state), self.args["radius"],
            )
        return self.args["target"] == "fish" and fishing_stance_safe(state, state.st) and not self.blocked(state)

    def _craft_fishing_bucket(self, ex, state):
        def check():
            if not fishing_stance_safe(state, state.st) or not _can_spend_bucket_iron(state):
                raise Replan("就地造桶条件已变化：站位不安全或富余铁锭不足")

        check()
        table, reason = yield from _local_crafting_table(
            ex, state, can_supply=bool(state.count("crafting_table")), allow_walk=False,
        )
        if table is None:
            raise _blocked(reason, "station_ready:crafting_table", "当前站位交互距离")
        card_hit("C-780", "鲜见可达鱼且保留备镐铁料，使用就地工作台造桶")
        yield from craft_recipe(ex, state, "bucket", table_pos=table, check_request=check)

    def _delta_done(self, state, before: dict) -> bool:
        buckets = _FISH_BUCKETS if self.args["target"] == "fish" else ("axolotl_bucket",)
        return sum(state.count(b) for b in buckets) > sum(before.get(b, 0) for b in buckets)

    @staticmethod
    def _select_aquatic(ex, state, rows, radius, live, *, buried_kind=None):
        st = state.st
        targets = sorted((row for row in rows if live(row)), key=lambda row: eye_to_point_dist(st, row["pos"]))
        if _cave_aquatic_stance(state, st):
            if ent := _select_entity(ex, st, targets, radius, reach=ENTITY_EYE_REACH, filt=None,
                                     entity_passable=_WATER_PASSABLE):
                card_hit("C-1531", "繁茂洞穴干地或浅水站位可直接捞美西螈，不强制走地表路线")
                return ent
        if not (st.get("in_water") or st.get("submerged")) and st.get("on_ground") is True:
            if ent := next((row for row in targets if shore_reachable(ex, st, row)), None):
                return ent
        if ent := next((row for row in targets if swim_site(ex, state, st, row) is not None), None):
            return ent
        if buried_kind is not None:
            targets = filter_cave_targets(ex, st, buried_kind, targets, entity=True)
        return _select_entity(ex, st, targets, radius, reach=ENTITY_EYE_REACH, filt=None)

    def _find_fish(self, ex, state, radius, msg, *, for_crafting=False):
        via_swim = False

        def select(rows, scan_radius):
            nonlocal via_swim
            st = state.st
            if for_crafting or fishing_stance_safe(state, st):
                ent = _select_entity(
                    ex, st, rows, min(radius, scan_radius) if for_crafting else scan_radius,
                    reach=_FISH_BUCKET_EYE_REACH, filt=live_fish, entity_passable=_WATER_PASSABLE,
                    reposition_for_los=not for_crafting,
                )
                if ent is not None or for_crafting:
                    return [ent] if ent is not None else []
            targets = sorted((row for row in rows if live_fish(row)), key=lambda row: eye_to_point_dist(st, row["pos"]))
            # C-1252 already permits immediate dry-bank catches without the travel guard.
            if st.get("on_ground") is True and not (st.get("in_water") or st.get("submerged")):
                if ent := next((row for row in targets if shore_reachable(ex, st, row)), None):
                    return [ent]
            if ent := next((row for row in targets if swim_site(ex, state, st, row) is not None), None):
                via_swim = True
                return [ent]
            # C-1531：10 格内的活鱼先交给接近/垫块/追一步，别把整片水域判空。
            near = next((row for row in targets
                         if eye_to_point_dist(st, row["pos"]) <= _FISH_CHASE_RADIUS), None)
            if near is not None:
                card_hit("C-1531", "近场活鱼先接近或垫块再捞，不把水域直接判空")
                return [near]
            return []

        hits = yield from search_entities(
            ex, state, _FISH_SPECIES, radius, msg, FISHING_TARGET_MISSING,
            anchors=_fishing_anchors(state, memo_for(state), state.world_scope()[0]), select=select,
            wake_on="entity_seen", before_travel=lambda st: _require_fishing_travel(state, st),
            stance_ready=lambda st: fishing_stance_safe(state, st),
            max_distance=_FISH_LANDMARK_RADIUS, empty_anchor_region=_fishing_anchor_region,
        )
        return hits[0], via_swim

    def _swim_or_cool_fish(self, ex, state, ent, message="捞鱼站位不安全且附近没有已核验的安全水路，暂缓该水域"):
        """C-1412: retry a bad water stance as a verified swim, else cool that water for 30s."""
        st = state.refresh_status(ex.client, max_age_s=0)
        if _fishing_swim_allowed(state, st):
            site = swim_site(ex, state, st, ent)
            if site is not None:
                card_hit("C-1412", "捞鱼站位不安全或目标游走，改走已核验的安全水路兜底捕捞")
                yield from catch_from_water(ex, state, site, ent, _FISH_SPECIES, live_fish, _FISH_BUCKETS)
                return True
        raise _fish_cooldown_blocked(state, ent["pos"], message)

    def _approach_fish(self, ex, state, ent, radius):
        st = state.refresh_status(ex.client, max_age_s=0)
        if (st.get("on_ground") is True
                and not (st.get("in_water") or st.get("submerged")) and shore_reachable(ex, st, ent)):
            return ent  # Existing C-1252 direct dry-bank catch.
        if not fishing_stance_safe(state, st):
            # C-1531: 先试水边垫块，再走 C-1412 的已核验水路；不烧 0 秒 Replan。
            banked = yield from _build_fish_bank(ex, state, ent)
            if banked is not None:
                return banked
            yield from self._swim_or_cool_fish(ex, state, ent)
            return None
        _require_fishing_stance(state, st)
        moved = not _entity_in_reach(ex, st, ent["pos"], _FISH_BUCKET_EYE_REACH, _WATER_PASSABLE)
        if moved:
            scope, epoch = state.world_scope(), ex._preempt_epoch
            attempted = True
            try:
                yield from _approach(ex, state, ent["pos"], reach=_FISH_BUCKET_EYE_REACH, max_distance=radius,
                                     rng=0, entity_passable=_WATER_PASSABLE)
            except EnvBlocked:
                attempted = False  # C-1531: 没有可站的岸边，直接转垫块/水路。
            except LocalMoveMiss:
                pass
            # Recheck the same fish after movement; its previous point is no longer evidence.
            nearby = scan_entities(ex, state, bare(ent["name"]), radius=8)
            st = state.st
            if not nearby["ready"] or state.world_scope() != scope or ex._preempt_epoch != epoch:
                raise Replan("靠近鱼时世界未就绪、已变化或被抢占")
            targets = [row for row in nearby["entities"]
                       if row.get("alive") is not False and live_fish(row)]
            if not fishing_stance_safe(state, st):
                # C-1412: the approach can itself leave the bot submerged or off the ground.
                target = next((row for row in targets if row["id"] == ent["id"]), None)
                target = target or _nearest_live_fish(st, targets)
                if target is None:
                    raise _fish_cooldown_blocked(state, ent["pos"], "靠近鱼后站位不安全且近场已无活鱼")
                banked = yield from _build_fish_bank(ex, state, target)
                if banked is not None:
                    return banked
                yield from self._swim_or_cool_fish(ex, state, target)
                return None
            _require_fishing_stance(state, st)
            target = next((row for row in targets if row["id"] == ent["id"]), None)
            if target is not None and not _entity_in_reach(
                    ex, st, target["pos"], _FISH_BUCKET_EYE_REACH, _WATER_PASSABLE):
                target = None
            if target is None:
                target = _reachable_live_fish(ex, st, targets)
            if target is not None:
                if target["id"] == ent["id"]:
                    card_hit("C-1240", "移动到安全岸边站位后复核同一条鱼可触达")
                else:
                    card_hit("C-1412", "原目标鱼游出交互距离，改捞近场另一条可触达活鱼")
                return target
            nearest = _nearest_live_fish(st, targets)
            if nearest is not None and attempted:
                # C-1531: 目标游走先跟进一步，仍够不到再垫块/水路。
                chased = yield from _chase_live_fish(ex, state, nearest, radius)
                if chased is not None:
                    return chased
            # C-1531: 岸边没有可站的位置时在水面垫一格再捞。
            banked = yield from _build_fish_bank(ex, state, nearest or ent)
            if banked is not None:
                return banked
            if nearest is not None:
                # C-1412: every remaining fish drifted; take the nearest through a verified swim.
                yield from self._swim_or_cool_fish(
                    ex, state, nearest, "鱼已离开当前站位的交互距离或视线，暂缓该水域")
                return None
            raise _fish_cooldown_blocked(state, ent["pos"], "鱼已离开当前站位的交互距离或视线，暂缓该水域")
        elif (eye_to_point_dist(st, ent["pos"]) > ENTITY_EYE_REACH
              or (os.getenv("MCAGENT_CARD_HITS") and not ray_clear_to_point(ex, eye_pos(st), ent["pos"]))):
            card_hit("C-1240", "按透水视线和 4.5 格眼距直接用桶捕捞")
        return ent

    def _find_bucket_fish(self, ex, state, radius, msg):
        fill_radius = radius
        if not (state.count("bucket") or state.count("water_bucket")):
            # Do not spend iron on a landmark alone; require a fresh local fish after travel.
            fill_radius = min(radius, TACTICAL_FISHING_RADIUS)
            yield from self._find_fish(ex, state, fill_radius, msg, for_crafting=True)
            yield from self._craft_fishing_bucket(ex, state)

        def fill_bucket():
            return _fill_water_bucket(ex, state, fill_radius, wake_on="site_seen", for_fishing=True)

        if not state.count("water_bucket"):
            try:
                yield from fill_bucket()
            except EnvBlocked as err:
                if err.missing_predicate not in ("visible_block:water", "standable_approach"):
                    raise
                # No local fill stance: retain the landmark/wide search and verified swim fallback.
            else:
                card_hit("C-1240", "近场空桶先装水再搜索捕捞目标")

        ent, via_swim = yield from self._find_fish(ex, state, radius, msg)
        if not via_swim and not state.count("water_bucket"):
            try:
                yield from fill_bucket()
            except EnvBlocked as err:
                if (err.missing_predicate != "visible_block:water"
                        or math.dist(feet_pos(state.st), ent["pos"]) <= min(fill_radius, 32)):
                    raise
                buckets_before = sum(state.count(item) for item in _FISH_BUCKETS)
                yield from self._approach_fish(ex, state, ent, radius)
                if sum(state.count(item) for item in _FISH_BUCKETS) > buckets_before:
                    return None  # C-1412: the swim fallback already caught the fish.
                yield from fill_bucket()
            ent, via_swim = yield from self._find_fish(ex, state, radius, msg)
        if via_swim:
            st = state.refresh_status(ex.client, max_age_s=0)
            if (site := swim_site(ex, state, st, ent)) is None:
                raise Replan("没有已核验的安全捞鱼水路，请先回干岸")
            yield from catch_from_water(ex, state, site, ent, _FISH_SPECIES, live_fish, _FISH_BUCKETS)
            return None
        return (yield from self._approach_fish(ex, state, ent, radius))

    def run(self, ex, state):
        target, radius = self.args["target"], self.args["radius"]
        fish = target == "fish"
        # A fresh scan can find a local axolotl absent from the planning cache.
        self._begin(ex, state, check_start=fish)
        if not fish and not (state.count("water_bucket") or state.count("bucket")):
            raise Replan("捕捉美西螈需要已备好的水桶或空桶")
        buckets = _FISH_BUCKETS if fish else ("axolotl_bucket",)
        msg = f"未找到可达的 {target}"
        if fish:
            ent = yield from self._find_bucket_fish(ex, state, radius, msg)
        else:
            ent = yield from self._find_bucket_axolotl(ex, state, radius, msg, buckets)
        if ent is not None:
            before_b = sum(state.count(b) for b in buckets)
            yield from _use_check(ex, state, ent["id"], "water_bucket", lambda _: sum(state.count(b) for b in buckets) > before_b, "捕捉水生生物后未确认获得对应生物桶")
        self._done = True

    def _find_bucket_axolotl(self, ex, state, radius, msg, buckets):
        species = ("axolotl",)

        def find_target():
            hits = yield from search_entities(
                ex, state, species, radius, msg, "visible_entity:axolotl",
                landmarks="|".join(AXOLOTL_LANDMARKS),
                select=lambda rows, distance: [ent] if (ent := self._select_aquatic(
                    ex, state, rows, distance, live_axolotl, buried_kind="lush_caves")) is not None else [],
                strict_cave_entry=True, allow_excavate=True,
            )
            return hits[0]

        ent = yield from find_target()
        st = state.refresh_status(ex.client, max_age_s=0)
        shore_catch = (st.get("on_ground") is True and not (st.get("in_water") or st.get("submerged"))
                       and shore_reachable(ex, st, ent))
        if (not shore_catch and _cave_aquatic_stance(state, st)
                and _entity_in_reach(ex, st, ent["pos"], ENTITY_EYE_REACH, _WATER_PASSABLE)):
            # C-1531：繁茂洞穴的干地或浅水站位直接捞，不走游泳或地表路线。
            card_hit("C-1531", "繁茂洞穴干地或浅水站位直接捞美西螈，不走地表路线")
            return ent
        if not shore_catch and (site := swim_site(ex, state, st, ent)) is not None:
            yield from catch_from_water(ex, state, site, ent, species, live_axolotl, buckets)
            return None
        if (st.get("in_water") or st.get("submerged")) and not _cave_aquatic_stance(state, st):
            raise Replan("没有已核验的安全捞鱼水路，请先回干岸")
        if state.count("water_bucket") < 1:
            try:
                yield from _fill_water_bucket(ex, state, radius)
            except EnvBlocked as err:
                # A wide entity hit can be beside water outside the local block scan.
                if (err.missing_predicate != "visible_block:water"
                        or math.dist(feet_pos(state.st), ent["pos"]) <= min(radius, 32)):
                    raise
                yield from _approach(ex, state, ent["pos"], reach=ENTITY_EYE_REACH, max_distance=radius)
                yield from _fill_water_bucket(ex, state, radius)
            ent = yield from find_target()
        try:
            yield from _approach(ex, state, ent["pos"], reach=ENTITY_EYE_REACH, max_distance=radius)
        except (EnvBlocked, LocalMoveMiss):
            pass
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _entity_in_reach(ex, st, ent["pos"], ENTITY_EYE_REACH, _WATER_PASSABLE):
            # C-1531：美西螈游开时跟进一步再复核，不整趟放弃。
            chased = yield from _chase_live_fish(ex, state, ent, radius, live=live_axolotl,
                                                 reach=ENTITY_EYE_REACH)
            if chased is not None:
                ent = chased
                st = state.refresh_status(ex.client, max_age_s=0)
        if (not _cave_aquatic_stance(state, st)
                or not _entity_in_reach(ex, st, ent["pos"], ENTITY_EYE_REACH, _WATER_PASSABLE)):
            raise Replan("水边未能安全触及水生生物")
        return ent


_TAME_FOOD = {"wolf": ("bone",), "cat": ("cod", "salmon")}
_TAME_MOUNTS = ("horse", "donkey", "llama", "trader_llama")
TAMING_ENTITY_TYPES = (*_TAME_FOOD, *_TAME_MOUNTS)
TAMING_RADIUS = 32
_TAME_ADVANCEMENT = "husbandry/tame_an_animal"
_MOUNT_POLL_S = 0.25
_MOUNT_VERIFY_S = 1.5
_MOUNT_BUDGET_S = 30.0


def _taming_food(state, name):
    return next((item for item in _TAME_FOOD.get(name, ()) if state.count(item)), None)


def _untamed(entity):
    # §3.5 does not guarantee age/taming metadata. Skip known babies and pets;
    # if metadata is absent, require an explicit outcome before claiming success.
    hp = entity.get("health")
    return not (
        entity.get("tamed") or entity.get("baby") or entity.get("is_baby")
        or (isinstance(hp, (int, float)) and hp <= 0)
    )


def _taming_hazard(state, status):
    if (status.get("ready") is not True or status.get("alive") is False or state.hp <= 0
            or any(status.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "is_sleeping"))):
        return True
    hostile = safety_proximity_hostile(state, status)
    dist = hostile.get("dist")
    return isinstance(dist, (int, float)) and dist <= effective_hostile_flee_dist(state, bare(hostile.get("name")))


def _taming_site(state, status):
    if (state.world_scope()[0] != "overworld" or status.get("on_ground") is not True or status.get("in_vehicle")
            or state.is_in_sealed_shelter() or _taming_hazard(state, status)):
        return None
    try:
        origin = feet_pos(status)
    except Replan:
        return None
    return None if is_in_known_mine(state, origin) else origin


def _empty_taming_hand(state, status):
    # §4.4 omitting item leaves the main hand unchanged; §4.10 cannot equip an empty slot.
    return not status.get("held", state.inventory.get("held"))


def observed_taming_target(state, status, memo, *, radius=TAMING_RADIUS):
    """Use only recent roadside evidence; skill execution independently rechecks the entity."""
    scope = state.world_scope()
    rows = memo.recent_objective_entities(scope, max_age_s=20)
    if not rows or (origin := _taming_site(state, status)) is None:
        return None
    mounts = _TAME_MOUNTS if _empty_taming_hand(state, status) else ()
    for row in rows:
        name = bare(row.get("name"))
        if ((name in mounts or _taming_food(state, name)) and _untamed(row)
                and math.dist(origin, row["pos"]) <= radius and not memo.is_blocked(row["pos"], dimension=scope[0])):
            return name
    return None


def _current_taming_target(ex, entity, radius=8):
    rows = ex.client.get_entities(radius=radius, types=[bare(entity["name"])]).get("entities") or ()
    return next((row for row in rows if row.get("id") == entity["id"] and row.get("pos")), None)


def _tame_advancement_done(ex):
    return hasattr(ex.client, "advancements") and _TAME_ADVANCEMENT in completed_advancements(ex)


def _taming_confirmed(ex, fresh, *, advancement_was_done):
    return bool(fresh and fresh.get("tamed") is True) or (not advancement_was_done and _tame_advancement_done(ex))


def _riding(status, entity_id):
    return (status.get("in_vehicle") or {}).get("id") == entity_id


def _dismount_taming(ex):
    try:
        return ex.dismount(stop_on=["death"])
    except (ApiError, Replan) as exc:
        if failure(exc)[0] != "not_in_vehicle":
            raise
        return {"dismounted": False}  # Bucked between status and action.


def _watch_taming_ride(ex, state, entity, receipt, hp, hurt_at, deadline, *, advancement_was_done):
    entity_id = entity["id"]
    mounted = _riding(receipt, entity_id)
    check_at = time.monotonic() + _MOUNT_VERIFY_S
    while True:
        st = state.refresh_status(ex.client, max_age_s=0)
        if _taming_hazard(state, st) or state.hp < hp or state.last_hurt_at > hurt_at:
            return st, False, False, True
        mounted |= _riding(st, entity_id)
        bucked = mounted and not st.get("in_vehicle") and st.get("on_ground") is True
        now = time.monotonic()
        if receipt.get("tamed") is True:
            return st, True, False, False
        if bucked or now >= min(check_at, deadline):
            fresh = _current_taming_target(ex, entity)
            if _taming_confirmed(ex, fresh, advancement_was_done=advancement_was_done):
                return st, True, False, False
            if bucked or now >= deadline or not mounted:
                return st, False, bucked, False
            check_at = now + _MOUNT_VERIFY_S
        time.sleep(max(0.0, min(_MOUNT_POLL_S, check_at - now, deadline - now)))
        yield rec("observe_mount")


@register
class TameAnimal(_OverworldSkill):
    name, description, goal = "tame_animal", "用骨头或生鱼驯服狼猫，或骑乘驯服马、驴与羊驼", "t2:tame"
    verified = "offline"
    params = {"radius": Param(int, "搜索动物半径", default=TAMING_RADIUS, min=8, max=64)}
    _done_msg = "未确认动物驯服完成"

    @classmethod
    def blocked(cls, state) -> str:
        if any(_taming_food(state, name) for name in _TAME_FOOD):
            return ""
        if _empty_taming_hand(state, state.st) and _taming_site(state, state.st) is not None:
            return ""
        return "缺驯服食物，且未在安全干地空手站立"

    @classmethod
    def menu_entry(cls, state):
        if reason := cls.blocked(state):
            return reason, cls.params
        observed = observed_taming_target(state, state.st, memo_for(state))
        return ("" if observed else "附近未实见可驯服动物"), cls.params

    def run(self, ex, state):
        state.refresh_status(ex.client, max_age_s=0)
        self._begin(ex, state)
        if _taming_site(state, state.st) is None:
            raise Replan("未确认安全地表站位，暂缓驯服")
        radius = self.args["radius"]
        hp, hurt_at = state.hp, state.last_hurt_at
        feedable = tuple(name for name in _TAME_FOOD if _taming_food(state, name))
        mounts = _TAME_MOUNTS if _empty_taming_hand(state, state.st) else ()
        ent = _scan_req(
            ex, state, (*feedable, *mounts), radius, "附近未找到可驯服的坐骑或有对应食物的狼猫",
            "visible_entity:tameable", entity=True, filt=_untamed,
            priority=(lambda row: bare(row["name"]) in _TAME_MOUNTS) if feedable and mounts else None,
        )
        advancement_was_done = _tame_advancement_done(ex)
        st = state.refresh_status(ex.client, max_age_s=0)
        if _taming_site(state, st) is None or state.hp < hp or state.last_hurt_at > hurt_at:
            raise Replan("搜索动物时出现危险，暂缓驯服")
        if bare(ent["name"]) in _TAME_MOUNTS:
            yield from self._ride_mount(ex, state, ent, radius, advancement_was_done=advancement_was_done)
        else:
            yield from self._feed_animal(ex, state, ent, radius, advancement_was_done=advancement_was_done)

    def _approach_live_taming_target(self, ex, state, entity, radius, verify_safe, *, rounds=3):
        scan_radius = max(8, min(radius, 24))
        target = entity
        for step in range(rounds):
            yield from _approach(ex, state, target["pos"], reach=ENTITY_EYE_REACH, max_distance=radius)
            fresh = _current_taming_target(ex, entity, radius=scan_radius)
            st = state.refresh_status(ex.client, max_age_s=0)
            verify_safe(st)
            if not fresh or not _untamed(fresh):
                break
            if self._in_entity_reach(ex, st, fresh):
                return st, fresh
            if step + 1 < rounds and fresh["pos"] != target["pos"]:
                card_hit("C-1166", "同一只动物移出交互范围，追向复扫坐标")
            target = fresh
        raise Replan("未重见触手可及的同一只可驯服动物")

    def _feed_animal(self, ex, state, entity, radius, *, advancement_was_done):
        hp, hurt_at = state.hp, state.last_hurt_at
        species = bare(entity["name"])
        scan_radius = max(8, min(radius, 24))
        food_count = sum(state.count(item) for item in _TAME_FOOD[species])

        def verify_safe(st):
            if _taming_site(state, st) is None or state.hp < hp or state.last_hurt_at > hurt_at:
                raise Replan("靠近狼猫时出现危险，停止投喂")

        for attempt in range(min(8, max(4, food_count))):
            if (food := _taming_food(state, species)) is None:
                break
            if attempt:
                st = state.refresh_status(ex.client, max_age_s=0)
                verify_safe(st)
                if not fresh or not _untamed(fresh):
                    raise Replan("投喂前未重见同一只可驯服狼猫")
                if not self._in_entity_reach(ex, st, fresh):
                    card_hit("C-1166", "投喂间动物移出交互范围，尝试追近一次")
                    yield from self._approach_live_taming_target(ex, state, fresh, radius, verify_safe, rounds=1)
            else:
                yield from self._approach_live_taming_target(ex, state, entity, radius, verify_safe)
                card_hit("C-613", f"安全近场实见 {species}，使用匹配食物驯服")
            if attempt == 4:
                card_hit("C-1166", "有剩余驯服食物，继续第五次投喂")
            ev = yield from use_item_on(ex, state, entity["id"], food)
            if ev["receipt"].get("tamed") is True:
                self._done = True
                return
            fresh = _current_taming_target(ex, entity, radius=scan_radius)
            if _taming_confirmed(ex, fresh, advancement_was_done=advancement_was_done):
                self._done = True
                return
        raise Replan("投喂后未确认驯服")

    @staticmethod
    def _in_entity_reach(ex, st, entity):
        target = entity["pos"]
        return (eye_to_point_dist(st, target) <= ENTITY_EYE_REACH
                and ray_clear_to_point(ex, eye_pos(st), target, passable=_PASSABLE))

    def _ride_mount(self, ex, state, entity, radius, *, advancement_was_done):
        entity_id = entity["id"]
        scope = state.world_scope()
        hp, hurt_at = state.hp, state.last_hurt_at
        engaged = False
        deadline = time.monotonic() + _MOUNT_BUDGET_S

        def verify_safe(st):
            if (_taming_site(state, st) is None or not _grounded(ex, st)
                    or state.hp < hp or state.last_hurt_at > hurt_at):
                raise Replan("试乘前未确认安全干地或已受击")
            if not _empty_taming_hand(state, st):
                raise Replan("主手未空，不能继续骑乘驯服")
            if time.monotonic() >= deadline:
                raise Replan("试乘预算耗尽或未成功上马，未确认驯服")

        try:
            for attempt in range(10):
                if time.monotonic() >= deadline:
                    break
                st, fresh = yield from self._approach_live_taming_target(ex, state, entity, radius, verify_safe)
                if time.monotonic() >= deadline:
                    break
                if st.get("sneaking") or st.get("blocking"):
                    _clear_posture(ex, state, sneak=False, shield=False)
                engaged = True
                card_hit("C-613", "被甩下后重试零材料骑乘" if attempt else "尝试零材料骑乘驯服")
                receipt = ex.interact(entity_id=entity_id)
                yield rec("interact", receipt, entity_id=entity_id)
                st, tamed, bucked, danger = yield from _watch_taming_ride(
                    ex, state, fresh, receipt, hp, hurt_at, deadline, advancement_was_done=advancement_was_done,
                )
                if _riding(st, entity_id) and st.get("alive") is not False:
                    yield rec("dismount", _dismount_taming(ex))
                engaged = False
                if danger:
                    card_hit("C-613", "骑乘中受击或遇险，停止驯服并交还避险")
                    raise Replan("骑乘中受击或遇险，停止驯服并交还避险")
                if tamed:
                    land_by = time.monotonic() + _MOUNT_VERIFY_S
                    while True:
                        st = state.refresh_status(ex.client, max_age_s=0)
                        if _taming_hazard(state, st) or state.hp < hp or state.last_hurt_at > hurt_at:
                            raise Replan("下马时出现危险，交还避险")
                        if not st.get("in_vehicle") and _grounded(ex, st):
                            break
                        if time.monotonic() >= land_by:
                            raise Replan("坐骑已驯服，但未确认安全落地")
                        time.sleep(_MOUNT_POLL_S)
                        yield rec("observe_mount")
                    self._done = True
                    return
                if not bucked:
                    break
                entity = _current_taming_target(ex, fresh, radius)
                if not entity or not _untamed(entity):
                    raise Replan("被甩下后未重见同一只可驯服坐骑")
        finally:
            # GeneratorExit cannot yield. Never release a different vehicle/session.
            if engaged:
                with suppress(ApiError, Replan):
                    st = state.refresh_status(ex.client, max_age_s=0)
                    if state.world_scope() == scope and st.get("alive") is not False and _riding(st, entity_id):
                        _dismount_taming(ex)
        raise Replan("试乘预算耗尽或未成功上马，未确认驯服")


@register
class HarvestHoneyAndWax(_OverworldSkill):
    name, description, goal = "harvest_honey_wax", "安全放置营火采蜜或为铜方块涂蜡/刮蜡", "t2:bee_{mode}"
    verified = "live"
    params = {"mode": Param(str, "蜂巢与涂蜡模式", default="honey", choices=("honey", "wax_on", "wax_off")), "radius": Param(int, "搜索半径", default=32, min=8, max=64)}
    _done_msg = "未确认蜂巢采蜜或铜块涂/刮蜡完成"

    @classmethod
    def _can_honey(cls, state) -> bool:
        return _can_craft_campfire(state) and _can_craft_glass_bottle(state)

    @classmethod
    def wax_on_supplied(cls, state) -> bool:
        from ..loop.reserve import reservation_book_for

        if state.count("honeycomb") or state.count("shears"):
            return True
        ingots = state.count("iron_ingot")
        if ingots < _SHEARS_INGOTS:
            return False
        first_pick_due = ("minecraft:story/iron_tools" not in state.completed_advancements
                          and not iron_pick_count(state))
        reserve = IRON_PICK_INGOTS if first_pick_due else 0
        if not reserve and reservation_book_for(state) is not None:
            # The craft guard can still reserve iron for an urgent replacement after the first pick.
            reserve = iron_pick_reserve(state, "iron_ingot")
        if ingots - reserve < _SHEARS_INGOTS:
            card_hit("C-1313", "铁镐预留外不足 2 铁锭，暂不派发合剪刀涂蜡")
            return False
        return True

    @classmethod
    def _can_wax_off(cls, state) -> bool:
        return _can_craft_wooden_axe(state)

    @classmethod
    def blocked(cls, state) -> str:
        ok = cls._can_honey(state) or cls.wax_on_supplied(state) or cls._can_wax_off(state)
        return "" if ok else "缺少蜂巢采蜜或涂蜡/刮蜡所需物品或合成材料"

    def can_start(self, state) -> bool:
        m = self.args["mode"]
        if m == "honey":
            return self._can_honey(state)
        if m == "wax_on":
            return self.wax_on_supplied(state)
        return self._can_wax_off(state)

    def _find_full_nest(self, ex, state, radius: int):
        traveled = False
        for landmark in _NEST_PATROL_LANDMARKS:
            if pending_landmark_route(state, self.goal, landmark):
                yield from goto_known_landmark_or_biome(
                    ex, state, landmark, allow_excavate=False, resume_key=self.goal,
                )
                traveled = True
                break

        memo = memo_for(state)
        volume = f"半径 {radius} 格"
        while True:
            try:
                scanned = _scan_req(ex, state, ("bee_nest", "beehive"), radius,
                                    "未找到蜂巢或蜂箱", "visible_block:bee_nest")
            except EnvBlocked as err:
                scanned, miss = (), err
            dimension = _dim(state)
            fire_region = f"nest_campfire:{dimension}"
            if scanned:
                hits = []
                skipped_cooling = False
                for hit in scanned:
                    pos = hit["pos"]
                    if memo.is_region_blocked(fire_region, pos):
                        card_hit("C-785", f"跳过营火位置仍在冷却的蜂巢 {pos}")
                    elif memo.is_blocked(pos, dimension=dimension):
                        card_hit("C-1237", f"跳过坐标仍在冷却的蜂巢 {pos}")
                        skipped_cooling = True
                    else:
                        hits.append(hit)
                if not hits and not skipped_cooling:
                    raise EnvBlocked("附近蜂巢的营火位置仍在冷却", missing_predicate="campfire_site:bee_nest",
                                     searched_volume=volume, wake_on="cooldown", retry_after_s=_NEST_RESCAN_S)
                unknown_level = False
                for idx, hit in enumerate(hits):
                    pos = hit["pos"]
                    level = str((hit.get("properties") or {}).get("honey_level"))
                    if level != "5" and level not in _UNRIPE_HONEY_LEVELS and idx < 3:
                        observed = observe_block(ex, pos, force=True)
                        if bare(observed.get("name")) in ("bee_nest", "beehive"):
                            level = str((observed.get("properties") or {}).get("honey_level"))
                            if level == "5" or level in _UNRIPE_HONEY_LEVELS:
                                card_hit("C-697", f"鲜读确认扫描缺失的蜂巢蜜量：{level}")
                    if level == "5":
                        memo.record_landmark("bee_nest", pos, dimension=dimension)
                        if idx > 0:
                            card_hit("C-308", "跳过较近的未确认满巢，改为接近满巢")
                        return tuple(pos)
                    if level in _UNRIPE_HONEY_LEVELS:
                        memo.mark_unreachable(pos, dimension=dimension, category="bee_nest",
                                              error_code="unripe_nest", cooldown_s=_UNRIPE_NEST_COOLDOWN_S)
                        card_hit("C-1237", f"确认蜂巢 {pos} 未满，冷却坐标 120 秒")
                    else:
                        unknown_level = True

                if hits:
                    memo.record_landmark("bee_nest", hits[0]["pos"], dimension=dimension)
                if unknown_level:
                    reason = "附近蜂巢蜜量未知，未确认满巢(honey_level=5)"
                    card_hit("C-308", f"{reason}，不寻路，冷却 60 秒")
                    raise EnvBlocked(reason, missing_predicate="full_honey_nest", searched_volume=volume,
                                     wake_on="cooldown", retry_after_s=_NEST_RESCAN_S)
                reason = ("附近蜂巢尚未蓄满(honey_level<5)" if hits else "附近蜂巢仍在坐标冷却")
                miss = EnvBlocked(reason, missing_predicate="full_honey_nest", searched_volume=volume,
                                  wake_on="cooldown", retry_after_s=_NEST_RESCAN_S)

            if not traveled:
                # Prefer a known nest; a biome is a fallback when the local nests are unripe.
                for landmark in _NEST_PATROL_LANDMARKS if scanned else ("bee_nest",):
                    excluded = {
                        pos for pos in memo.biome_or_landmark_positions(landmark, dimension=dimension)
                        if memo.is_blocked(pos, dimension=dimension) or memo.is_region_blocked(fire_region, pos)
                    }
                    anchor = select_landmark_anchor(state, state.st, landmark, excluded=excluded, memo=memo)
                    if anchor is None:
                        continue
                    if scanned:
                        card_hit("C-1237", f"本地无满巢，前往 {landmark} 锚点 {anchor[1]} 再扫一次")
                    traveled = yield from goto_known_landmark_or_biome(
                        ex, state, landmark, only_anchor=anchor[1], allow_excavate=False, resume_key=self.goal,
                    )
                    if traveled:
                        break
                if traveled:
                    continue
            if scanned:
                card_hit("C-308", f"{miss}，本轮未确认满巢，冷却 60 秒")
            raise miss

    def _shear_honeycomb_from_nest(self, ex, state, radius: int):
        if state.count("honeycomb") >= 1:
            return
        if state.count("shears") < 1:
            card_hit("C-829", "涂蜡仅凭铁锭开工，改为先探巢再合剪刀")
        npos = yield from self._find_full_nest(ex, state, radius)
        yield from _approach_full_nest(ex, state, npos, radius)
        if state.count("shears") < 1:
            if not can_reach_block(ex, state.st, npos, reach=STATION_EYE_REACH, passable=_PASSABLE):
                raise _blocked("合剪刀前未确认可触及蜂巢", "standable_approach", "目标附近")
            nest = observe_block(ex, npos, force=True)
            if (bare(nest.get("name")) not in ("bee_nest", "beehive")
                    or str((nest.get("properties") or {}).get("honey_level")) != "5"):
                raise EnvBlocked("合剪刀前未确认满巢(honey_level=5)",
                                 missing_predicate="full_honey_nest", searched_volume=f"半径 {radius} 格",
                                 wake_on="cooldown", retry_after_s=60.0)
            result = yield from craft_recipe(ex, state, "shears")
            if result["gained"] > 0:
                card_hit("C-697", "用 2 个铁锭就地合剪刀以采蜜脾")
        yield from _prepare_smoked_nest(ex, state, npos, radius)
        before_hc = state.count("honeycomb")
        yield from use_item_on(ex, state, npos, "shears")
        awaiting_pickup = state.count("honeycomb") <= before_hc
        time.sleep(0.35)
        refresh_inventory(ex, state)
        if state.count("honeycomb") > before_hc:
            if awaiting_pickup:
                card_hit("C-1237", "剪巢后等待落地，刷新背包确认蜜脾已拾取")
            return
        card_hit("C-1237", "等待后仍无蜜脾，改扫半径 8 格内的最多 4 个拾取目标")
        with suppress(EnvBlocked, DropPickupUnconfirmed):
            yield from collect_drops(ex, state, "honeycomb", count=1, radius=8, max_targets=4)
        refresh_inventory(ex, state)
        if state.count("honeycomb") <= before_hc:
            raise Replan("剪取蜂巢后未确认获得蜜脾")

    def _obtain_unwaxed_copper(self, ex, state, radius: int) -> tuple[int, int, int]:
        landmarks = ("trial_chambers", "bee_nest")
        resume = pending_landmark_route(state, self.goal, landmarks)
        while True:
            scan = scan_blocks(ex, state, _UNWAXED_COPPER, radius=radius, limit=12)
            if scan.get("ready") is False:
                raise Replan("世界加载尚未就绪")
            if scan["blocks"]:
                st = state.refresh_status(ex.client, max_age_s=0)
                cpos = tuple(min(scan["blocks"], key=lambda b: eye_to_block_dist(st, b["pos"]))["pos"])
                if resume:
                    card_hit("C-1313", "已扫到近场铜块，不续走涂蜡地标")
                yield from _approach(ex, state, cpos, reach=STATION_EYE_REACH, max_distance=radius, is_block=True)
                return cpos
            bag_copper = next((c for c in _UNWAXED_COPPER if state.count(c) >= 1), None)
            if not resume or bag_copper is not None or state.count("copper_ingot") >= 9:
                break
            yield from goto_known_landmark_or_biome(ex, state, landmarks, resume_key=self.goal)
            resume = None
        if resume:
            card_hit("C-1313", "背包铜料足够，跳过地标续走并就地准备铜块")
        if bag_copper is None:
            if state.count("copper_ingot") < 9:
                yield from _smelt_copper_ingots(ex, state, 9, radius)
            if state.count("copper_ingot") >= 9:
                table = yield from _ready_crafting_table(ex, state, "copper_block")
                result = yield from craft_recipe(ex, state, "copper_block", table_pos=table)
                if result["gained"] > 0:
                    card_hit("C-697", "用 9 个铜锭合成待涂蜡的铜块")
                bag_copper = "copper_block"
        if bag_copper is not None:
            if (cpos := _clear_floor_site(ex, state, 3)) is None:
                raise _blocked("附近缺少放置铜方块的空地", "clear_site:copper_block", "半径 3 格平面")
            yield from place_block(ex, state, bag_copper, cpos)
            return cpos
        if (yield from goto_known_landmark_or_biome(ex, state, landmarks, resume_key=self.goal)):
            hits = _scan_req(ex, state, _UNWAXED_COPPER, radius, "附近未找到可涂蜡的铜方块", "visible_block:copper_block")
            cpos = tuple(hits[0]["pos"])
            yield from _approach(ex, state, cpos, reach=STATION_EYE_REACH, max_distance=radius, is_block=True)
            return cpos
        raise _blocked("附近未找到可涂蜡的铜方块", "visible_block:copper_block", f"半径 {radius} 格")

    def _craft_axe(self, ex, state, *, local_only=False):
        yield from _ensure_sticks(ex, state, 2, reserve_planks=3)
        yield from _ensure_planks(ex, state, 3)
        yield from _craft_with_table(
            ex, state, "wooden_axe", "合成木斧未增加数量", reserve_planks=3, local_only=local_only,
        )

    def _scrape_wax(self, ex, state, pos, axe: str):
        yield from _use_check(
            ex, state, pos, axe,
            lambda ev: bare(ev["after"]["block"].get("name")) in _UNWAXED_COPPER
            or ev["receipt"].get("changed") is True,
            "刮蜡后未确认铜块脱蜡",
        )
        memo_for(state).forget_landmarks(("waxed_copper",), {tuple(pos)}, dimension=_dim(state))

    def run(self, ex, state):
        self._begin(ex, state); mode, radius = self.args["mode"], self.args["radius"]
        if mode == "honey":
            if state.count("glass_bottle") < 1:
                if state.count("glass") < 3:
                    raise Replan("背包缺少玻璃瓶或 3 块玻璃")
                table = yield from _ready_crafting_table(ex, state, "glass_bottle")
                result = yield from craft_recipe(ex, state, "glass_bottle", table_pos=table)
                if result["gained"] > 0:
                    card_hit("C-697", "把 3 块玻璃合成为一批采蜜用玻璃瓶")
                    card_hit("C-1254", "采蜜前把备料链回收的玻璃合成瓶")
            npos = yield from self._find_full_nest(ex, state, radius)
            yield from _approach_full_nest(ex, state, npos, radius)
            yield from _prepare_smoked_nest(ex, state, npos, radius)
            before_hb = state.count("honey_bottle")
            yield from _use_check(ex, state, npos, "glass_bottle", lambda ev: state.count("honey_bottle") > before_hb or ev["receipt"].get("changed") is True, "采蜜后未确认获得蜂蜜瓶")
        elif mode == "wax_on":
            if state.count("honeycomb") < 1:
                yield from self._shear_honeycomb_from_nest(ex, state, radius)
            cpos = yield from self._obtain_unwaxed_copper(ex, state, radius)
            before_hc = state.count("honeycomb")
            yield from _use_check(ex, state, cpos, "honeycomb", lambda ev: state.count("honeycomb") < before_hc or _obs(ex, cpos).startswith("waxed_") or ev["receipt"].get("changed") is True, "涂蜡后未确认生效")
            if (axe := _inv_item(state, lambda n: n.endswith("_axe"))) is not None:
                yield from self._scrape_wax(ex, state, cpos, axe)
                card_hit("C-697", "用随身斧立即刮掉同一铜块的蜡")
            else:
                memo_for(state).record_landmark("waxed_copper", cpos, dimension=_dim(state))
                if _can_craft_wooden_axe(state):
                    # Wax is already confirmed; a failed optional scrape leaves the anchor for wax_off.
                    with suppress(Replan):
                        yield from self._craft_axe(ex, state, local_only=True)
                        yield from _approach(ex, state, cpos, reach=STATION_EYE_REACH, max_distance=16, is_block=True)
                        yield from self._scrape_wax(ex, state, cpos, "wooden_axe")
                        card_hit("C-1374", "涂蜡后现做木斧并给同一铜件刮蜡")
        else:
            axe = _inv_item(state, lambda n: n.endswith("_axe"))
            if axe is None:
                yield from self._craft_axe(ex, state)
                axe = "wooden_axe"
            try:
                hits = yield from _scan_req_or_landmark(
                    ex, state, _WAXED_COPPER, radius, "未找到已涂蜡铜方块", "visible_block:waxed_copper",
                    landmark=("waxed_copper", "bee_nest", "trial_chambers"), resume_key=self.goal,
                    buried_kind="trial_chambers", allow_excavate=True,
                )
                wpos = tuple(hits[0]["pos"])
                yield from _approach(ex, state, wpos, reach=STATION_EYE_REACH, max_distance=radius, is_block=True)
            except EnvBlocked:
                if pending_landmark_route(state, self.goal, ("waxed_copper", "bee_nest", "trial_chambers")):
                    raise
                bag_waxed = next((c for c in _WAXED_COPPER if state.count(c) >= 1), None)
                if bag_waxed is None or (wpos := _clear_floor_site(ex, state, 3)) is None:
                    raise
                yield from place_block(ex, state, bag_waxed, wpos)
            yield from self._scrape_wax(ex, state, wpos, axe)
        self._done = True


@register
class BiomeQuickAction(_OverworldSkill):
    name, description, goal = "biome_quick_action", "执行潜行避震、刷犰狳、踩细雪、浸水恶魂或弩杀掠夺者", "t2:biome_{action}"
    verified = "live"
    params = {"action": Param(str, "群系顺手任务", default="avoid_vibration", choices=("avoid_vibration", "brush_armadillo", "powder_snow", "dried_ghast", "crossbow_pillager")), "radius": Param(int, "搜索半径", default=32, min=8, max=64)}
    _done_msg = "未确认群系顺手动作完成"

    @classmethod
    def blocked(cls, state) -> str:
        items = [r for r in ((state.inventory or {}).get("items") or ()) if isinstance(r, dict) and int(r.get("count", 0)) >= 1]
        dim = _dim(state)
        memo = memo_for(state)
        if (
            items
            or _has_leather_boots(state)
            or in_nether(state.st)
            or memo.has_landmark("deep_dark", dimension=dim)
            or "deep_dark" in memo.biomes(dimension=dim)
            or memo.has_landmark("dried_ghast", dimension=dim)
            or memo.has_landmark("soul_sand_valley", dimension=dim)
        ):
            return ""
        if state.count("dried_ghast") >= 1:
            card_hit("C-1416", "主物品栏为空时凭随身干涸恶魂块放行群系技能")
            return ""
        return "起步空包且未发现深暗/群系前置，暂不启动群系顺手任务"

    def can_start(self, state) -> bool:
        a = self.args["action"]
        if a == "avoid_vibration":
            return not deep_dark_target_blocked(state, state.st, memo_for(state), AVOID_GOAL, self.args["radius"])
        if a == "powder_snow":
            return _can_get_leather_boots(state)
        if a == "brush_armadillo":
            return _can_craft_brush(state)
        if a == "dried_ghast":
            return state.count("dried_ghast") >= 1 or _can_craft_dried_ghast(state) or in_nether(state.st)
        return _can_craft_crossbow(state) and sum(state.count(k) for k in _ARROWS) >= 2

    def _delta_done(self, state, before: dict) -> bool:
        a = self.args["action"]
        if a == "brush_armadillo":
            return state.count("armadillo_scute") > before.get("armadillo_scute", 0)
        if a == "dried_ghast":
            return state.count("dried_ghast") != before.get("dried_ghast", 0)
        if a == "crossbow_pillager":
            return sum(state.count(k) for k in _ARROWS) < sum(before.get(k, 0) for k in _ARROWS)
        return False

    def _avoid_vibration(self, ex, state, radius: int):
        state.refresh_status(ex.client, max_age_s=0)
        if reason := deep_dark_entry_block(state, allow_covered=True):
            raise Replan(reason)
        if mining_context(state, state.st, memo_for(state)):
            yield from underground_trip(ex, state, AVOID_GOAL, radius=radius, detour=True)
            return
        if is_underground(state) or covered_avoid_ready(state):
            yield from underground_trip(ex, state, AVOID_GOAL, radius=48)
            return
        if deep_dark_approach_anchor(state, state.st, memo_for(state)) is not None:
            card_hit("C-1265", "地表已有深暗地标，先交共用跨层通路而非局部感测体搜索")
            yield from underground_trip(ex, state, AVOID_GOAL, radius=radius, cut_allowed=lambda: False)
            return
        yield from _scan_req_or_landmark(
            ex, state, SENSORS, radius, "未找到幽匿感测体", "visible_block:sculk_sensor",
            landmark="deep_dark", buried_kind="deep_dark", allow_excavate=True,
        )
        yield from underground_trip(ex, state, AVOID_GOAL, radius=radius, cut_allowed=lambda: False)

    def _powder_snow(self, ex, state, radius: int):
        if not _has_leather_boots(state):
            if state.count("leather") < 4:
                raise Replan("背包缺少皮革靴或 4 块皮革")
            yield from craft_recipe(ex, state, "leather_boots")
            card_hit("C-1254", "用备齐的四份皮革合成细雪皮靴")
        yield from equip_item(ex, state, "leather_boots", slot="feet")
        hits = yield from _scan_req_or_landmark(ex, state, "powder_snow", radius, "未找到细雪方块", "visible_block:powder_snow", landmark="powder_snow")
        memo_for(state).record_landmark("powder_snow", hits[0]["pos"], dimension=_dim(state))
        cells = [tuple(b["pos"]) for b in hits]
        terrain = SkillTerrain(ex, ((x, y + dy, z) for x, y, z in cells for dy in (1, 2)))
        ps = next((c for c in cells if all(terrain.is_air((c[0], c[1] + dy, c[2])) for dy in (1, 2))), None)
        if terrain.used_section:
            card_hit("C-489", "细雪使用分节地形查找上方净空")
        if ps is None: raise _blocked("细雪上方净空不足", "clear_above:powder_snow", f"半径 {radius} 格")
        top = [ps[0] + 0.5, ps[1] + 1.0, ps[2] + 0.5]
        st = state.refresh_status(ex.client, max_age_s=0)
        if math.dist(st["pos"], top) > 3.5:
            dest = _standable_near(ex, top, st["pos"], ENTITY_EYE_REACH)
            if dest is None or math.dist(st["pos"], dest) > radius:
                raise _blocked("细雪旁无安全落点", "standable_approach", f"半径 {radius} 格")
            if math.dist(st["pos"], dest) > 1.09 or not _grounded(ex, st):
                moved = yield from move_or_fallback(ex, state, dest, purpose="powder_snow_approach", allow_edits=False)
                if not moved["ok"] or not _grounded(ex, state.st):
                    card_hit("C-404", "未到细雪旁的安全站位，挂起细雪动作")
                    raise _blocked("未到达细雪旁安全落点", "reachable:powder_snow", f"半径 {radius} 格")
        moved = yield from move_or_fallback(
            ex, state, top, purpose="powder_snow", allow_edits=False,
            reached=lambda status: math.dist(status["pos"], top) <= 1.65,
        )
        if not moved["ok"] or math.dist(state.st["pos"], top) > 1.65:
            card_hit("C-404", "未确认踏上细雪，挂起细雪动作")
            raise _blocked("移动后未确认踏上细雪", "reachable:powder_snow", f"半径 {radius} 格")

    def _harvest_dried_ghast_in_nether(self, ex, state, radius: int):
        if _can_craft_dried_ghast(state):
            yield from _craft_with_table(ex, state, "dried_ghast", "合成干涸恶魂块未增加数量")
            return
        hits = yield from _scan_req_or_landmark(
            ex, state, "dried_ghast", radius, "下界灵魂沙峡谷附近未找到干涸恶魂块",
            "visible_block:dried_ghast", landmark="dried_ghast|soul_sand_valley",
        )
        dg_pos = tuple(hits[0]["pos"])
        memo_for(state).record_landmark("dried_ghast", dg_pos, dimension=_dim(state))
        yield from _approach(ex, state, dg_pos, reach=DIG_EYE_REACH, max_distance=radius, is_block=True)
        st = state.refresh_status(ex.client, max_age_s=0)
        ox, oy, oz = _cell(st["pos"])
        if dg_pos[0] == ox and dg_pos[2] == oz and dg_pos[1] < oy:
            raise Replan("干涸恶魂块位于脚下支撑格，停止直接下挖")
        if not can_reach_block(ex, st, dg_pos, reach=API_DIG_EYE_REACH):
            raise Replan("接近干涸恶魂块后仍超出挖掘眼距或视线受阻")
        before_dg = state.count("dried_ghast")
        receipt = ex.dig(list(dg_pos), collect=True)
        voxel_cache_for(state).invalidate(dg_pos, dimension=_dim(state))
        yield rec("dig", receipt, pos=list(dg_pos))
        refresh_inventory(ex, state)
        if state.count("dried_ghast") <= before_dg:
            try:
                yield from collect_drops(ex, state, "dried_ghast", count=1, radius=6, max_targets=2)
            except EnvBlocked:
                pass
            refresh_inventory(ex, state)
        if state.count("dried_ghast") <= before_dg:
            raise Replan("挖掘干涸恶魂块后背包未确认获得 dried_ghast")

    def _dried_ghast(self, ex, state, radius: int):
        dim = _dim(state)
        if in_nether(state.st):
            if state.count("dried_ghast") >= 1:
                raise _blocked("已持有干涸恶魂块，下界无法放水，请返回主世界再浸水", "dimension:overworld", "the_nether")
            yield from self._harvest_dried_ghast_in_nether(ex, state, radius)
            return
        if state.count("dried_ghast") < 1:
            if not _can_craft_dried_ghast(state):
                raise _blocked("主世界背包无干涸恶魂块且缺合成材料（1灵魂沙+8恶魂之泪），需先在下界灵魂沙峡谷采集", "item:dried_ghast", dim)
            yield from _craft_with_table(ex, state, "dried_ghast", "合成干涸恶魂块未增加数量")
        try:
            hits = _scan_req(ex, state, "water", radius, "附近未找到水源", "visible_block:water")
            wpos = next(_water_cells(ex, state, hits, allow_non_source=True))
        except EnvBlocked:
            if state.count("water_bucket") < 1 or (site := _clear_floor_site(ex, state, 3)) is None:
                raise
            yield from _use_check(ex, state, (site[0], site[1] - 1, site[2]), "water_bucket",
                                  lambda ev: _obs(ex, site) == "water" or ev["receipt"].get("changed") is True, "倒水后未确认生成水源")
            wpos = site
        yield from _approach(ex, state, wpos, reach=DIG_EYE_REACH, max_distance=radius, is_block=True, passable=_WATER_PASSABLE)
        st = state.refresh_status(ex.client, max_age_s=0)
        if not can_reach_block(ex, st, wpos, reach=DIG_EYE_REACH, passable=_WATER_PASSABLE):
            raise Replan("接近水源后仍超出放置眼距或视线受阻")
        before_dg = state.count("dried_ghast")
        receipt = ex.place("dried_ghast", pos=list(wpos))
        voxel_cache_for(state).invalidate(wpos, dimension=dim)
        yield rec("place", receipt, item="dried_ghast", pos=list(wpos))
        refresh_inventory(ex, state)
        if state.count("dried_ghast") >= before_dg and _obs(ex, wpos) != "dried_ghast":
            raise Replan("放置干涸恶魂入水未确认")

    def _brush_armadillo(self, ex, state, radius: int):
        needs_brush = state.count("brush") < 1
        if needs_brush and not _can_craft_brush(state):
            raise Replan("背包缺少刷子或合成材料（1铜锭+1羽毛+1木棍）")
        try:
            ent = yield from _scan_req_or_landmark(
                ex, state, "armadillo", radius, "未找到可达犰狳", "visible_entity:armadillo",
                landmark="armadillo|savanna|badlands", entity=True,
            )
        except EnvBlocked:
            if needs_brush:
                card_hit("C-321", "未找到可达犰狳，跳过备料和合成刷子")
            raise
        if needs_brush:
            yield from _ensure_sticks(ex, state, 1)
            table = yield from _ready_crafting_table(ex, state, "brush")
            result = yield from craft_recipe(ex, state, "brush", table_pos=table)
            if result["gained"] > 0:
                card_hit("C-321", "共享配方流程确认刷子已入包")
            # Crafting can move the bot to a table while the original target moves away.
            ent = yield from _scan_req_or_landmark(
                ex, state, "armadillo", radius, "合成刷子后未找到可达犰狳",
                "visible_entity:armadillo", entity=True,
            )
        yield from _approach(ex, state, ent["pos"], reach=ENTITY_EYE_REACH, max_distance=radius)
        before_sc = state.count("armadillo_scute")
        yield from _use_check(ex, state, ent["id"], "brush", lambda ev: state.count("armadillo_scute") > before_sc or ev["receipt"].get("changed") is True, "刷犰狳后未确认掉落或交互成功")

    def _crossbow_pillager(self, ex, state, radius: int):
        if state.count("crossbow") < 1:
            if not _can_craft_crossbow(state):
                raise Replan("背包缺少弩或合成材料")
            if state.count("tripwire_hook") < 1:
                yield from _ensure_sticks(ex, state, 4, reserve_planks=1)
                yield from _ensure_planks(ex, state, 1)
                yield from _craft_with_table(ex, state, "tripwire_hook", "合成绊线钩未增加数量", reserve_planks=1)
            else:
                yield from _ensure_sticks(ex, state, 3)
            yield from _craft_with_table(ex, state, "crossbow", "合成弩未增加数量")
        ent = yield from _scan_req_or_landmark(ex, state, "pillager", radius, "未找到可达掠夺者", "visible_entity:pillager", landmark="pillager_outpost", entity=True, reach=24.0)
        yield from _approach(ex, state, ent["pos"], reach=24.0, max_distance=radius)
        if (retreat := find_retreat(ex, state, ent["pos"])) is None: raise Replan("缺少同高水平撤离格")
        yield from shoot_projectile(ex, state, entity=ent, weapon="crossbow", charge_ms=1300, retreat_pos=retreat, max_distance=32)

    def run(self, ex, state):
        action, radius = self.args["action"], self.args["radius"]
        # A fresh scan can find a local sensor absent from the planning cache.
        self._begin(ex, state, check_start=action != "avoid_vibration")
        yield from getattr(self, f"_{action}")(ex, state, radius)
        self._done = True
