"""T2 工作站与实体交互技能：村民交易、盔甲纹饰、下界合金锄、酿造药水与治疗僵尸村民。"""
from __future__ import annotations

import math
import os
import time
from typing import Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan, State
from .base import Param, Skill, failure, rec
from .brewing_water import fill_brewing_bottle, water_available
from .combat_control import entity_dead
from .entity_search import WIDE_ENTITY_RADIUS, search_entities
from .field import (
    LocalMoveMiss, _cell, _grounded, _observed_block, _standable_cell,
    approach_move_limit, move_local, place_block, scan_blocks, scan_entities,
)
from .interaction import use_item, use_item_on
from .items import AIR, PASSABLE_COVER, SkillTerrain, bare, first_armor_trim_template, standing_cells
from .landmark_nav import goto_known_landmark_or_biome
from .nav import NavRouteBlocked, UnsafeSegmentedRoute, move_segmented
from .observations import refresh_inventory
from .reach_check import move_or_fallback, within_dry_segment_retry
from .recipes import (
    RECIPES, _ingredient_items, craft_bag_counts, craft_item_verified,
    craft_recipe, crafting_table_unavailable, has_craft_materials,
)
from .registry import register
from .sightline import (
    API_DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH, block_center, can_reach_block, eye_pos,
    eye_to_block_dist, eye_to_point_dist, feet_pos, foot_center, point3, ray_clear_to_point,
)
from .survival import _on_ground, _stand_for, _standing_floor
from .terrain_scan import terrain_blocks
from .voxel_cache import voxel_cache_for
from .trade_smith_brew import TradeUnavailable, brew_batch, smith_once, trade_once
from .village_run import (
    VILLAGE_RUN_BLOCKED, VILLAGE_RUN_DISTANCE, VILLAGE_RUN_HP_FLOOR, VILLAGE_TRAVEL_RADIUS,
    VillageDeparturePaused, VillageRun, safe_village_run, village_plan_ready, village_run_anchor,
)
from .village_supplies import TRADE_HAY_RADIUS, VILLAGE_RADIUS, VILLAGE_WORK_MIN_HP, VillageSupplies, safe_village_work
from .world_memo import memo_for
from .windows import is_storage_window, take_container_item, window_section, window_view
from .workstations import TempStationUnavailable, reclaim_field_station, verify_or_prune_station

_ADJACENT = ((1, 0), (-1, 0), (0, 1), (0, -1))
_TRIM_MATERIALS = ("iron_ingot", "copper_ingot", "gold_ingot", "lapis_lazuli", "emerald", "diamond", "redstone", "quartz", "amethyst_shard", "netherite_ingot")
_ARMOR_SUFFIXES = ("_helmet", "_chestplate", "_leggings", "_boots")
_TRIM_BOOTS = ("iron_boots", "golden_boots", "leather_boots")
_BREW_INGREDIENTS = {"mundane": "redstone", "weakness": "fermented_spider_eye", "weakness_splash": "fermented_spider_eye"}
_MERCHANTS = ("villager", "wandering_trader")
_MERCHANT_LABEL = "村民或流浪商人"
_RANGED_TRADE_ITEMS = ("crossbow", "bow", "arrow", "fishing_rod")
_MERCHANT_RECHECK_RADIUS = 8
# 12 × landmark_nav's 28m leg cap > the 320m directed village radius.
_VILLAGE_ROUTE_LEGS = 12
_MERCHANT_RETRY_S = 45.0
_MERCHANT_NO_WINDOW_RETRY_S = 120.0
# 到村民的接近路线：最多 3 个站位，每次站位允许开门/挖一格墙后重试。
_MERCHANT_STANCES = 3
_MERCHANT_CHASES = 4
_MERCHANT_STATION_WAIT_S = 15.0
_MERCHANT_STATION_POLL_S = 0.5
_MERCHANT_STATION_POLLS = 30
_MERCHANT_ROUTE_LEG_REACH = 3.5
_MERCHANT_ROUTE_SCAN_REACH = 5.5
_VILLAGER_STATIONS = (
    "lectern", "composter", "cartography_table", "fletching_table", "smithing_table",
    "grindstone", "stonecutter", "loom", "barrel", "blast_furnace", "smoker", "cauldron",
)
_MERCHANT_ROUTE_FLUIDS = frozenset({
    "water", "flowing_water", "bubble_column", "lava", "flowing_lava", "powder_snow",
})
_VILLAGE_WALL_MATERIALS = frozenset({
    "cobblestone", "mossy_cobblestone", "glass", "hay_block", "dirt", "coarse_dirt", "rooted_dirt",
    "stone", "andesite", "diorite", "granite", "stone_bricks", "mossy_stone_bricks", "mud", "clay",
    "grass_block", "podzol", "sandstone", "cut_sandstone", "terracotta",
})
_UNAVAILABLE_MERCHANT_UNTIL: WeakKeyDictionary[State, dict[tuple[tuple[str, int, int], int], float]] = WeakKeyDictionary()


def _find_adjacent_stand(ex, pos, *, origin=None, max_dist: Optional[float] = None, stand_filter=None):
    bx, by, bz = _cell(pos)
    for dy in (0, -1, 1):
        for dx, dz in _ADJACENT:
            cand = (bx + dx, by + dy, bz + dz)
            feet = (cand[0] + 0.5, cand[1], cand[2] + 0.5)
            if origin is not None and max_dist is not None and math.dist(origin, feet) > max_dist:
                continue
            if _standable_cell(ex, cand) and (stand_filter is None or stand_filter(feet)):
                return cand
    return None


def _approach_station(ex, state, status, station, pos, *, dim, max_distance):
    if can_reach_block(ex, status, pos, reach=STATION_EYE_REACH):
        return True

    stand = _find_adjacent_stand(ex, pos)
    target = (stand[0] + 0.5, stand[1], stand[2] + 0.5) if stand is not None else pos
    reason = "unreachable"
    if stand is None or math.dist(feet_pos(status), target) <= max_distance:
        moved = yield from move_or_fallback(
            ex, state, target, purpose=f"station:{station}", rng=1 if stand is not None else 2,
            allow_edits=False, reached=lambda st: can_reach_block(ex, st, pos, reach=STATION_EYE_REACH),
            allow_direct_after_segments=within_dry_segment_retry(status, target),
            near_direct_only=True,
            on_near_retry=lambda: card_hit("C-960", "接近 T2 工作站时分段受阻，尝试近距干地直达"),
        )
        status = state.st
        if moved["ok"] and (stand is None or _grounded(ex, status)) and (
            bare(_observed_block(ex, pos).get("name")) == station
            and (can_reach_block(ex, status, pos, reach=STATION_EYE_REACH)
                 or eye_to_block_dist(status, pos) <= STATION_EYE_REACH + 1.0)
        ):
            return True
        if not moved["ok"]:
            reason = moved["reason"]
    memo_for(state).mark_unreachable(pos, dimension=dim, category="station", block=station, reason=reason)
    card_hit("C-404", "工作站接近未确认，暂缓该坐标并尝试其余候选")
    return False


def _find_station_nearby(ex, state, station: str, radius: int, *, skill_name: str = ""):
    status = state.refresh_status(ex.client, max_age_s=0)
    if status.get("ready") is False:
        raise Replan("世界区块和实体加载尚未就绪（not_ready），请等 ready=true 后再试")
    dim = str(status.get("dimension") or "overworld")
    scan = scan_blocks(ex, state, (station,), radius=radius, limit=8, skill_name=skill_name)
    if scan.get("ready") is False:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描工作站")
    memo = memo_for(state)
    for block in sorted(scan.get("blocks") or (), key=lambda b: eye_to_block_dist(status, b["pos"])):
        pos = tuple(block["pos"])
        if memo.is_blocked(pos, dimension=dim, category="station"):
            continue
        if (yield from _approach_station(
            ex, state, status, station, pos, dim=dim, max_distance=min(max(radius, 16), 64),
        )):
            memo.record_station(station, pos, dimension=dim)
            return list(pos)
        status = state.st
    return None


def _known_station_candidates(state, station, status):
    if not status.get("pos"):
        return
    dim = str(status.get("dimension") or "overworld")
    memo = memo_for(state)
    origin = feet_pos(status)
    for pos in memo.stations(station, dimension=dim):
        distance = math.dist(origin, block_center(pos))
        if distance <= 16.0 and not memo.is_blocked(pos, dimension=dim, category="station"):
            yield distance, pos


def _find_existing_station(ex, state, station, radius, *, skill_name):
    if (found := (yield from _find_station_nearby(ex, state, station, radius, skill_name=skill_name))) is not None:
        return found
    status = state.refresh_status(ex.client, max_age_s=0)
    dim = str(status.get("dimension") or "overworld")
    for _, known in sorted(_known_station_candidates(state, station, status)):
        if not verify_or_prune_station(ex, state, station, known, dimension=dim):
            continue
        if (yield from _approach_station(
            ex, state, status, station, known, dim=dim, max_distance=min(max(radius, 16), 64),
        )):
            return list(known)
        status = state.st
    return None


def _field_station_sites(ex, status):
    px, py, pz = _cell(status.get("pos"))
    for dx, dz in _ADJACENT:
        cand = (px + dx, py, pz + dz)
        if _standable_cell(ex, cand):
            yield cand


def _place_field_station(ex, state, station, *, craft_missing=False):
    status = state.refresh_status(ex.client, max_age_s=0)
    if (cand := next(_field_station_sites(ex, status), None)) is None:
        return None
    if craft_missing and not state.count(station):
        yield from craft_recipe(ex, state, station, allow_slot_clear=False)
    yield from place_block(ex, state, station, cand)
    dim = str(status.get("dimension") or "overworld")
    memo_for(state).record_station(station, cand, dimension=dim)
    return list(cand)


def _station_unavailable(station, radius):
    return EnvBlocked(
        f"{radius} 格内未找到可达的 {station}，且缺少可放置工作站或安全落点",
        missing_predicate=f"station_ready:{station}", searched_volume=f"半径 {radius} 格 {station}",
        wake_on="chunk_moved",
    )


def _ensure_station_tracked(
    ex, state, station: str, radius: int, *, skill_name: str = "",
    landmark: Optional[str] = None, reserve_item: Optional[str] = None,
):
    if (found := (yield from _find_existing_station(ex, state, station, radius, skill_name=skill_name))) is not None:
        return found, False
    inventory = refresh_inventory(ex, state)
    if not state.count(station) and station in ("smithing_table", "brewing_stand"):
        stock = craft_bag_counts(state, inventory)
        if reserve_item and stock.get(reserve_item, 0):
            stock[reserve_item] -= 1
        if has_craft_materials(station, stock):
            try:
                yield from craft_recipe(ex, state, station)
            except TempStationUnavailable as exc:
                if not landmark or exc.nearby_hostile:
                    raise
            except EnvBlocked as exc:
                if not landmark or exc.missing_predicate != "station_ready:crafting_table":
                    raise
            else:
                card_hit("C-652", f"缺少可达及随身工作站，就地合成 {station}")
    if state.count(station) >= 1:
        if (pos := (yield from _place_field_station(ex, state, station))) is not None:
            return pos, True
    if landmark and (yield from goto_known_landmark_or_biome(ex, state, landmark)):
        if (found := (yield from _find_station_nearby(ex, state, station, radius, skill_name=skill_name))) is not None:
            return found, False
    raise _station_unavailable(station, radius)


def _ensure_station(ex, state, station: str, radius: int, *, skill_name: str = "", landmark: Optional[str] = None):
    pos, _ = yield from _ensure_station_tracked(ex, state, station, radius, skill_name=skill_name, landmark=landmark)
    return pos


def _approach_entity(ex, state, entity: dict, *, reach: float = ENTITY_EYE_REACH, max_distance: int = 64, scope=None):
    status = state.refresh_status(ex.client, max_age_s=0)
    if status.get("ready") is False:
        raise Replan("世界实体加载尚未就绪（not_ready），请稍后再试")
    if scope is not None and state.world_scope() != scope:
        raise Replan("接近实体前世界已变化")
    pos = entity["pos"]
    if eye_to_point_dist(status, pos) <= reach:
        return True
    stand = _find_adjacent_stand(ex, pos, origin=feet_pos(status), max_dist=max_distance)
    target = (stand[0] + 0.5, stand[1], stand[2] + 0.5) if stand is not None else pos
    moved = yield from move_or_fallback(
        ex, state, target, purpose="workstation_entity", rng=1 if stand is not None else 2,
        allow_edits=False, move_fields={"entity_id": entity["id"]},
        reached=lambda st: eye_to_point_dist(st, pos) <= reach,
        allow_direct_after_segments=within_dry_segment_retry(status, target),
        near_direct_only=True,
        on_near_retry=lambda: card_hit("C-960", "接近 T2 交互实体时分段受阻，尝试近距干地直达"),
    )
    if moved["ok"] and (stand is None or _grounded(ex, state.st)) and eye_to_point_dist(state.st, pos) <= reach + 1.5:
        return True
    card_hit("C-404", "未安全接近实体，跳过该目标")
    return False


def _got_items(got) -> dict[str, int]:
    counts: dict[str, int] = {}
    if isinstance(got, str) and (name := bare(got)):
        counts[name] = 1
    elif isinstance(got, dict):
        pairs = [(got.get("name") or got.get("item"), got.get("count", 1))] if ("name" in got or "item" in got) else list(got.items())
        for raw, qty in pairs:
            if name := bare(raw):
                counts[name] = counts.get(name, 0) + int(qty or 1)
    elif isinstance(got, (list, tuple)):
        for entry in got:
            for k, v in _got_items(entry).items():
                counts[k] = counts.get(k, 0) + v
    return counts


def _trim_inputs(state) -> tuple[Optional[str], Optional[str], Optional[str]]:
    # §3.2 separates the bag from equipped armor; smithing takes from the bag.
    template = first_armor_trim_template(state)
    armor = next((
        name for row in (state.inventory or {}).get("items") or ()
        if isinstance(row, dict) and int(row.get("count", 0)) >= 1
        and (name := bare(row.get("name"))).endswith(_ARMOR_SUFFIXES)
    ), None)
    return template, armor, next((m for m in _TRIM_MATERIALS if state.count(m) >= 1), None)


def _trim_station_supplied(state, station):
    return state.count(station) >= 1 or next(_known_station_candidates(state, station, state.st), None) is not None


def _trim_budget_after_stations(state, *, crafting_ready: bool, smithing_ready: bool) -> Optional[dict[str, int]]:
    budget = {material: state.count(material) for material in _TRIM_MATERIALS}
    if not smithing_ready:
        budget["iron_ingot"] -= 2
        if budget["iron_ingot"] < 0:
            return None
    if not crafting_ready or not smithing_ready:
        planks = [state.count(item) for item in _ingredient_items("#planks")]
        plank_budget = 4 * (int(not crafting_ready) + int(not smithing_ready))
        if sum(planks) < plank_budget or (not crafting_ready and max(planks) < 4):
            return None
    return budget


def _trim_craft_candidate(state, *, crafting_ready: bool, smithing_ready: bool) -> Optional[str]:
    # 预留工作站后，合成盔甲仍必须至少留一份可放入 addition 的矿物。
    budget = _trim_budget_after_stations(state, crafting_ready=crafting_ready, smithing_ready=smithing_ready)
    if budget is None:
        return None

    equipped = (state.inventory or {}).get("armor") or {}
    candidates = ("iron_helmet", *_TRIM_BOOTS) if equipped.get("feet") and not equipped.get("head") else _TRIM_BOOTS
    budget["leather"] = state.count("leather")
    for item in candidates:
        (ingredient, cost), = RECIPES[item].ingredients
        if budget[ingredient] >= cost and any(
            budget[material] > (cost if material == ingredient else 0) for material in _TRIM_MATERIALS
        ):
            return item
    return None


def _potion_rows(rows, item):
    return (row for row in rows if isinstance(row, dict) and bare(row.get("name")) == item
            and row.get("count", 0) >= 1)


def _weakness(row):
    return "weakness" in bare(row.get("potion")).lower()


def _has_weakness_splash(inventory) -> bool:
    return any(_weakness(row) for row in _potion_rows((inventory or {}).get("items") or (), "splash_potion"))


def _drinkable_base(state, kind):
    rows = (state.inventory or {}).get("items") or ()
    unspecified = False
    for row in _potion_rows(rows, "potion"):
        potion = bare(row.get("potion"))
        if potion == kind or kind == "weakness" and _weakness(row):
            return potion
        unspecified |= not potion
    return "" if unspecified and kind == "water" else None


def brewing_bottle_supplied(state) -> bool:
    return _drinkable_base(state, "water") is not None or state.count("glass_bottle") >= 1 or state.count("glass") >= 3


def _fermented_eye_supplied(state):
    return state.count("fermented_spider_eye") >= 1 or (
        state.count("spider_eye") >= 1 and state.count("brown_mushroom") >= 1
        and (state.count("sugar") >= 1 or state.count("sugar_cane") >= 1)
    )


def _can_craft_golden_apple(state) -> bool:
    return state.count("gold_ingot") >= 8 and state.count("apple") >= 1


def _golden_apple_supplied(state):
    return state.count("golden_apple") >= 1 or _can_craft_golden_apple(state)


def _zombie_villager_seen(state, radius=32, memo=None):
    st = state.st
    near = st.get("nearest_hostile") or {}
    if (bare(near.get("name")) == "zombie_villager" and type(near.get("dist")) in (float, int)
            and 0 <= near["dist"] <= radius):
        return True
    if not st.get("pos"):
        return False
    memo = memo_for(state) if memo is None else memo
    return any(bare(row.get("name")) == "zombie_villager" and not entity_dead(row)
               and math.dist(st["pos"], row["pos"]) <= radius
               for row in memo.recent_objective_entities(state.world_scope(), max_age_s=20))


def _loot_cure_supplies(ex, state, scope):
    scan = scan_blocks(ex, state, ("chest", "trapped_chest", "brewing_stand"), radius=6, limit=6)
    if not scan["ready"] or state.world_scope() != scope:
        raise Replan("搜索治疗物资时世界未就绪或已变化")
    for row in scan["blocks"]:
        want_splash = not _has_weakness_splash(state.inventory)
        want_apple = not state.count("golden_apple")
        if not want_splash and not want_apple:
            break
        pos, block = row["pos"], row["name"]
        st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or not _on_ground(st):
            raise Replan("取治疗物资前站位或世界已变化")
        if math.dist(feet_pos(st), pos) > 3.5 or not can_reach_block(ex, st, pos, reach=STATION_EYE_REACH):
            continue  # A window call must not implicitly path into a room or toward a hostile.
        target = {"pos": pos}
        try:
            view = yield from window_view(ex, target, retries=0)
        except Replan as exc:
            if failure(exc)[0] not in ("no_window", "out_of_reach", "out_of_range"):
                raise
            continue
        section = "bottles" if block == "brewing_stand" else "container"
        if section == "bottles":
            if bare(view.get("window")) != "brewing_stand" or (view.get("info") or {}).get("brew_time_left", 0):
                continue
        elif not is_storage_window(view, block):
            continue
        rows = window_section(view, section)
        # §4.9 take selects by item name, not potion subtype. Do not take from a mixed section.
        splashes = tuple(_potion_rows(rows, "splash_potion")) if want_splash else ()
        if splashes and all(_weakness(r) for r in splashes):
            if state.world_scope() != scope:
                raise Replan("打开治疗物资窗口后世界已变化")
            taken = yield from take_container_item(ex, state, target, section, "splash_potion", 1, view=view, view_retries=0)
            if _has_weakness_splash(state.inventory):
                card_hit("C-1415", f"就地从 {block} 取出并确认虚弱喷溅药水")
            view = taken["view"]
            rows = window_section(view, section)
        if want_apple and section == "container" and any(_potion_rows(rows, "golden_apple")):
            if state.world_scope() != scope:
                raise Replan("打开治疗物资窗口后世界已变化")
            yield from take_container_item(ex, state, target, section, "golden_apple", 1, view=view, view_retries=0)
            card_hit("C-1415", "就地从箱内取出并确认金苹果")


def _is_villager(entity):
    return "villager" in (bare(entity.get("name")), bare(entity.get("type")))


def _merchant_visible(ex, status, entity):
    if entity.get("alive") is False:
        return False
    x, y, z = point3(entity["pos"])
    aim = (x, y + 1, z)
    return (math.dist(feet_pos(status), (x, y, z)) <= 3.5  # Prevent implicit pathing in window actions.
            and eye_to_point_dist(status, aim) <= ENTITY_EYE_REACH
            and ray_clear_to_point(ex, eye_pos(status), aim, passable=AIR | PASSABLE_COVER, reject_waterlogged=True))


def _check_merchant_stance(state, status, scope):
    if state.world_scope() != scope or not _on_ground(status):
        raise Replan("村民交互前世界已变化或尚未确认安全落脚")


def _find_merchant(ex, state, eid, scope, radius):
    scan = scan_entities(ex, state, _MERCHANTS, radius=radius)
    status = state.snapshot()
    _check_merchant_stance(state, status, scope)
    if not scan["ready"]:
        raise Replan("重新观察村民时世界尚未就绪")
    entity = next((row for row in scan["entities"] if row["id"] == eid and row.get("alive") is not False), None)
    if entity is None:
        raise TradeUnavailable("商人已离开可见范围")
    return status, entity


def _is_openable_door(name: str) -> bool:
    return bool(name) and not name.startswith("iron_") and name.endswith(("_door", "_fence_gate"))


def _is_village_wall_block(name: str) -> bool:
    """村庄房屋墙体；床、工作站、箱子一律不挖。"""
    if not name or name in ("air", "cave_air", "void_air"):
        return False
    if name.endswith(("_bed", "_chest", "_shulker_box")):
        return False
    if name in _VILLAGER_STATIONS or name in (
        "bell", "crafting_table", "furnace", "bookshelf", "chiseled_bookshelf", "anvil", "flower_pot",
    ):
        return False
    return name in _VILLAGE_WALL_MATERIALS or name.endswith(("_planks", "glass_pane", "_bricks", "_terracotta"))


def _merchant_stances(ex, status, merchant, max_distance):
    """村民另一侧仍可站立且眼距/视线合格的交互站位，按离当前站位由近到远。"""
    if not _on_ground(status):
        return []
    cell = _cell(merchant["pos"])
    here = feet_pos(status)
    offsets = (0, 1, -1)
    candidates = [(cell[0] + dx, cell[1] + dy, cell[2] + dz) for dx, dz in _ADJACENT for dy in offsets]
    candidates.sort(key=lambda pos: (offsets.index(pos[1] - cell[1]), math.dist(here, foot_center(pos))))
    terrain = SkillTerrain(ex, standing_cells(tuple(candidates)))
    out = []
    for pos in candidates:
        spot = foot_center(pos)
        if math.dist(here, spot) > max_distance:
            continue
        if not _standing_floor(ex, pos, terrain=terrain):
            continue
        if not _merchant_visible(ex, {**status, "pos": list(spot)}, merchant):
            continue
        if not _standable_cell(ex, pos):
            continue
        out.append(spot)
    out.sort(key=lambda spot: math.dist(here, spot))
    return out


def _merchant_route_cells(status, stand):
    """眼睛到站位走廊上脚/头两层的候选格，外加门柱常见的左右各一格。"""
    start = feet_pos(status)
    dx, dz = stand[0] - start[0], stand[2] - start[2]
    length = math.hypot(dx, dz)
    if length < 0.5:
        return ()
    px, pz = -dz / length, dx / length
    steps = max(1, min(16, int(math.ceil(length * 2))))
    cells = [(math.floor(stand[0]), math.floor(stand[1]), math.floor(stand[2])),
             (math.floor(stand[0]), math.floor(stand[1]) + 1, math.floor(stand[2]))]
    for i in range(1, steps + 1):
        t = i / steps
        fx, fz = start[0] + dx * t, start[2] + dz * t
        fy = start[1] + (stand[1] - start[1]) * t
        for lat in (0.0, 1.0, -1.0):
            cx, cz = math.floor(fx + px * lat), math.floor(fz + pz * lat)
            cy = math.floor(fy)
            for dy in (0, 1):
                cell = (cx, cy + dy, cz)
                if math.dist(start, (cx + 0.5, cy + dy + 0.5, cz + 0.5)) <= _MERCHANT_ROUTE_SCAN_REACH:
                    cells.append(cell)
    return tuple(dict.fromkeys(cells))


def _merchant_route_hazard(status, stand, blocks):
    if status.get("in_lava"):
        return "lava"
    hostile = status.get("nearest_hostile") or {}
    dist = hostile.get("dist") if isinstance(hostile, dict) else None
    if type(dist) in (int, float) and dist <= 3:
        return "hostile"
    if abs(float(stand[1]) - feet_pos(status)[1]) >= 4:
        return "drop"
    if any(bare((block or {}).get("name")) in _MERCHANT_ROUTE_FLUIDS for block in blocks.values()):
        return "fluid"
    return ""


def _merchant_route_target(ex, status, cells, blocks, skip):
    doors, walls = [], []
    for cell in cells:
        if cell in skip:
            continue
        name = bare((blocks.get(cell) or {}).get("name"))
        if _is_openable_door(name) and can_reach_block(ex, status, cell, reach=ENTITY_EYE_REACH):
            doors.append((eye_to_block_dist(status, cell), cell))
        elif _is_village_wall_block(name) and can_reach_block(ex, status, cell, reach=API_DIG_EYE_REACH):
            walls.append((eye_to_block_dist(status, cell), cell))
    if doors:
        return "door", min(doors)[1]
    if walls:
        return "wall", min(walls)[1]
    return None


def _merchant_route_step(ex, status, cells):
    here = feet_pos(status)
    best = None
    for cell in cells:
        foot = (cell[0] + 0.5, float(cell[1]), cell[2] + 0.5)
        distance = math.dist(here, foot)
        if not 1.5 <= distance <= _MERCHANT_ROUTE_LEG_REACH:
            continue
        if best is not None and distance <= best[0]:
            continue
        if _standable_cell(ex, cell):
            best = (distance, foot)
    return best[1] if best else None


def _clear_merchant_route(ex, state, stand, *, skip):
    """开门或挖掉一格村庄墙体，够不到时先沿村民方向短走一格。

    返回 True（已有动作）、False（本次站位无安全可做的事）或 "hazard"
    （路线上读到岩浆、深水、四格以上落差或三格内敌怪，按原逻辑放弃）。
    """
    acted = False
    for _ in range(2):
        status = state.refresh_status(ex.client, max_age_s=0)
        cells = _merchant_route_cells(status, stand)
        if not cells:
            return acted
        blocks = terrain_blocks(
            ex.client, cells, cache=voxel_cache_for(state),
            dimension=str(status.get("dimension") or "overworld"),
            reason="交易接近路线上的门与村庄墙体", need_props=False, opaque=False,
        )
        if _merchant_route_hazard(status, stand, blocks):
            return "hazard"
        choice = _merchant_route_target(ex, status, cells, blocks, skip)
        if choice is not None:
            kind, cell = choice
            skip.add(cell)
            if kind == "door":
                receipt = ex.interact(pos=list(cell), stop_on=("hurt", "death"))
                yield rec("interact", receipt, pos=list(cell), reason="trade_villager_route_door")
                card_hit("C-1567", "交易路线开门接近村民")
            else:
                receipt = ex.dig(list(cell))
                yield rec("dig", receipt, pos=list(cell), reason="trade_villager_route_wall")
                card_hit("C-1567", "交易路线挖开一格村庄墙体接近村民")
            return True
        step = _merchant_route_step(ex, status, cells)
        if step is None:
            return acted
        try:
            yield from move_local(ex, state, step, rng=1, retries=0,
                                  max_distance=int(_MERCHANT_ROUTE_LEG_REACH) + 1,
                                  stop_on=("hurt", "death"))
        except LocalMoveMiss:
            return acted
        acted = True
        card_hit("C-1567", "交易路线走不通，先沿村民方向靠近一格再找门")
    return acted


def _station_beside_merchant(ex, state, merchant, status):
    cell = _cell(merchant["pos"])
    cells = [(cell[0] + dx, cell[1] + dy, cell[2] + dz)
             for dx in range(-2, 3) for dz in range(-2, 3) for dy in (-1, 0, 1) if (dx, dz) != (0, 0)]
    blocks = terrain_blocks(
        ex.client, cells, cache=voxel_cache_for(state),
        dimension=str(status.get("dimension") or "overworld"),
        reason="村民身边的工作站", need_props=False, opaque=False,
    )
    here = feet_pos(status)
    found = [(math.dist(here, (pos[0] + 0.5, pos[1], pos[2] + 0.5)), pos)
             for pos, block in blocks.items() if bare(block.get("name")) in _VILLAGER_STATIONS]
    return min(found)[1] if found else None


def _wait_at_merchant_station(ex, state, merchant, scope, status, check, stand_limit):
    """白天村民在工作站附近时，去工作站旁边等它回到可见交互距离（最多 15 秒）。"""
    from ..loop.context import is_daytime

    if is_daytime(state) is not True:
        return None
    if _merchant_visible(ex, status, merchant):
        return status, merchant
    station = _station_beside_merchant(ex, state, merchant, status)
    if station is None:
        return None
    stand = _find_adjacent_stand(ex, station, origin=feet_pos(status), max_dist=stand_limit)
    if stand is None:
        return None
    point = (stand[0] + 0.5, float(stand[1]), stand[2] + 0.5)
    if math.dist(feet_pos(status), point) > 0.5:
        try:
            yield from move_local(ex, state, point, rng=0.5, retries=0,
                                  max_distance=int(approach_move_limit(stand_limit)), check_start=check)
        except LocalMoveMiss:
            return None
        card_hit("C-1567", "工作日白天先到村民工作站旁等它现身")
    deadline = time.monotonic() + _MERCHANT_STATION_WAIT_S
    for _ in range(_MERCHANT_STATION_POLLS):
        time.sleep(_MERCHANT_STATION_POLL_S)
        try:
            st, current = _find_merchant(ex, state, merchant["id"], scope, _MERCHANT_RECHECK_RADIUS)
        except TradeUnavailable:
            return None
        check(st)
        if _merchant_visible(ex, st, current):
            card_hit("C-1567", "工作站旁等到村民重新进入可见交互距离")
            return st, current
        if time.monotonic() >= deadline:
            break
    return None


def _move_merchant_stand(ex, state, merchant, stand, *, scan_radius, stand_limit, segmented, check, on_start=None):
    status = state.refresh_status(ex.client, max_age_s=0)
    if on_start is not None:
        on_start(status)
    else:
        check(status)
    if tuple(status["pos"]) == tuple(stand):
        return status
    across_village = math.dist(feet_pos(status), stand) > scan_radius
    if segmented or across_village:
        def reached(st):
            check(st)
            return _merchant_visible(ex, st, merchant)

        departure = state.refresh_status(ex.client, max_age_s=0)
        check(departure)
        if math.dist(feet_pos(departure), stand) > approach_move_limit(stand_limit, cap=stand_limit + 4):
            raise LocalMoveMiss("远距商人站位已超出搜索范围")
        try:
            if across_village:
                card_hit("C-1096", "分段接近超出原扫描半径的已知村民站位")
            yield from move_segmented(ex, state, stand, rng=0.5, max_hops=16, hop_timeout=8,
                                      shore_on_wet=False, reached=reached)
        except UnsafeSegmentedRoute:
            raise
        except NavRouteBlocked as exc:
            fresh = state.refresh_status(ex.client, max_age_s=0)
            check(fresh)
            raise LocalMoveMiss(str(exc)) from exc
    else:
        def check_start(start):
            check(start)
            if on_start is not None:
                on_start(start)

        yield from move_local(ex, state, stand, rng=0.5, retries=0,
                              max_distance=int(approach_move_limit(scan_radius)),
                              check_start=check_start, stop_on=("hurt", "death"))
    return state.st


def _approach_merchant(ex, state, entity, radius, scope, *, guard, segmented=False, max_distance=None):
    def check(status):
        _check_merchant_stance(state, status, scope)
        guard(status)

    def stand_for(st, merchant, distance):
        return _stand_for(ex, st, merchant["pos"], max_distance=distance,
                          clear=lambda pos: _merchant_visible(ex, {**st, "pos": pos}, merchant))

    status = state.refresh_status(ex.client, max_age_s=0)
    check(status)
    stand_limit = radius if max_distance is None else max_distance
    stand = stand_for(status, entity, stand_limit)
    if stand is None:
        waited = yield from _wait_at_merchant_station(ex, state, entity, scope, status, check, stand_limit)
        if waited is not None:
            return waited
        raise TradeUnavailable("未确认村民身边安全、可见的交互站位")

    def start_check(start):
        check(start)
        move_limit = int(approach_move_limit(radius))
        if os.getenv("MCAGENT_CARD_HITS") and radius < math.dist(feet_pos(start), stand) <= move_limit:
            card_hit("C-939", "共用裕度放行原半径外的商人交互站位")

    tried, edited, last_miss, moved_ok = {tuple(stand)}, set(), None, False
    for attempt in range(_MERCHANT_STANCES):
        if attempt:
            fresh = state.refresh_status(ex.client, max_age_s=0)
            check(fresh)
            candidates = [spot for spot in _merchant_stances(ex, fresh, entity, stand_limit)
                          if tuple(spot) not in tried]
            if not candidates:
                break
            stand = candidates[0]
            tried.add(tuple(stand))
        try:
            yield from _move_merchant_stand(
                ex, state, entity, stand, scan_radius=radius, stand_limit=stand_limit,
                segmented=(segmented if attempt == 0 else False), check=check,
                on_start=start_check if attempt == 0 else None,
            )
        except LocalMoveMiss as exc:
            if failure(exc)[0] != "path_not_found":
                raise
            last_miss = exc
            outcome = yield from _clear_merchant_route(ex, state, stand, skip=edited)
            if outcome == "hazard":
                raise
            if not outcome:
                continue
            try:
                yield from _move_merchant_stand(
                    ex, state, entity, stand, scan_radius=radius, stand_limit=stand_limit,
                    segmented=False, check=check,
                )
            except LocalMoveMiss as retry:
                if failure(retry)[0] != "path_not_found":
                    raise
                last_miss = retry
                continue
        moved_ok = True
        status, current = _find_merchant(ex, state, entity["id"], scope, _MERCHANT_RECHECK_RADIUS)
        check(status)
        if _merchant_visible(ex, status, current):
            if attempt:
                card_hit("C-1567", "换到村民另一侧站位后接近成功")
            return status, current
        break

    if not moved_ok:
        status, current = _find_merchant(ex, state, entity["id"], scope, _MERCHANT_RECHECK_RADIUS)
        check(status)
        if _merchant_visible(ex, status, current):
            return status, current
        if last_miss is not None:
            raise last_miss
        raise TradeUnavailable("未确认村民身边安全、可见的交互站位")

    move_limit = int(approach_move_limit(_MERCHANT_RECHECK_RADIUS))
    for chase in range(_MERCHANT_CHASES):
        if chase:
            status, current = _find_merchant(ex, state, entity["id"], scope, _MERCHANT_RECHECK_RADIUS)
            check(status)
        if _merchant_visible(ex, status, current):
            if chase:
                card_hit("C-1567", f"村民挪开后第 {chase} 次追近重新确认可见交互距离")
            else:
                card_hit("C-1100", "商人挪开后追近一次，重新确认可见交互距离")
            return status, current
        if math.dist(feet_pos(status), current["pos"]) > _MERCHANT_RECHECK_RADIUS:
            raise TradeUnavailable("未确认商人仍在可见的交互距离")
        waited = yield from _wait_at_merchant_station(ex, state, current, scope, status, check, stand_limit)
        if waited is not None:
            return waited
        stand = stand_for(status, current, move_limit)
        if stand is None:
            continue
        try:
            yield from move_local(ex, state, stand, rng=0.5, retries=0, max_distance=move_limit,
                                  check_start=check, stop_on=("hurt", "death"))
        except (TradeUnavailable, LocalMoveMiss):
            card_hit("C-1100", "近处商人挪开，这次追近未恢复可见交互距离")
            continue
        if chase:
            card_hit("C-1567", f"村民挪开后已第 {chase + 1} 次追近")
    status, current = _find_merchant(ex, state, entity["id"], scope, _MERCHANT_RECHECK_RADIUS)
    check(status)
    if _merchant_visible(ex, status, current):
        card_hit("C-1567", f"村民挪开后第 {_MERCHANT_CHASES} 次追近重新确认可见交互距离")
        return status, current
    raise TradeUnavailable(f"追近 {_MERCHANT_CHASES} 次后，商人仍不在可见的交互距离")


@register
class TradeVillager(Skill):
    name, goal, verified = "trade_villager", "trade:villager", "live"
    description = "白天赴已知村庄交易、取物资和登记床位"
    params = {"radius": Param(int, "找村民半径", default=32, min=8, max=64)}
    _trade_result: Optional[dict] = None

    @classmethod
    def blocked(cls, state) -> str:
        status = state.snapshot()
        if (anchor := village_run_anchor(state, status, max_distance=VILLAGE_TRAVEL_RADIUS)) is not None:
            return "" if village_plan_ready(state, status, anchor) else VILLAGE_RUN_BLOCKED
        if any(isinstance(row, dict) and int(row.get("count", 0)) >= 1
               for row in (state.inventory or {}).get("items") or ()):
            return ""
        return "背包为空且附近没有可用村庄，缺少可用于交易的物资"

    def run(self, ex, state):
        self._trade_result, radius = None, self.args["radius"]
        status = state.refresh_status(ex.client, max_age_s=0)
        scope = state.world_scope()
        last_miss, visit, run, guided = None, None, None, False
        scan_radius = radius
        villages = ()
        if scope[0] == "overworld" and status.get("pos"):
            cells = [cell for cell in memo_for(state).landmarks("village")
                     if eye_to_block_dist(status, cell) <= VILLAGE_TRAVEL_RADIUS]
            villages = tuple(block_center(cell) for cell in cells)
            far_village = any(eye_to_block_dist(status, cell) > VILLAGE_RUN_DISTANCE for cell in cells)
        else:
            far_village = False
        cooled_local = village_run_anchor(state, status, include_blocked=True)
        if cooled_local is not None and (
            eye_to_block_dist(status, cooled_local) > VILLAGE_RADIUS
            or not memo_for(state).is_blocked(cooled_local, category="landmark", error_code="entity_search_empty")
        ):
            cooled_local = None

        def before_travel(st):
            if state.world_scope() != scope:
                raise Replan("赴村途中世界已变化")
            if not safe_village_run(state, st):
                card_hit("C-1214", "赴村安全条件暂未满足，挂起交易而非计失败")
                raise VillageDeparturePaused(st)
            if not _grounded(ex, st, force=True):
                card_hit("C-1214", "赴村未确认干燥承重，挂起交易而非计失败")
                raise VillageDeparturePaused(st, "赴村前未确认脚下干燥承重")

        marked_departure = False

        def on_travel_leg(kind, before):
            nonlocal marked_departure
            if (not marked_departure and kind == "village"
                    and VILLAGE_RUN_HP_FLOOR < before["health"] < VILLAGE_WORK_MIN_HP):
                marked_departure = True
                card_hit("C-1184", "低于原血量门槛，安全白天走上已知村庄路线")

        unavailable_until = _UNAVAILABLE_MERCHANT_UNTIL.setdefault(state, {})
        now = time.monotonic()
        for key, deadline in tuple(unavailable_until.items()):
            if key[0] != scope or deadline <= now:
                del unavailable_until[key]

        def select(rows, distance):
            nonlocal scan_radius
            scan_radius = distance
            st = state.snapshot()
            return sorted(rows, key=lambda row: eye_to_point_dist(st, row["pos"]))

        def at_empty_anchor(kind, cell):
            nonlocal run, guided, scan_radius
            if kind != "village":
                return []
            candidate = VillageRun(ex, state, block_center(cell))
            rows, used_guides = (yield from candidate.within_budget(candidate.scout_merchants())) or ([], False)
            if rows:
                run, guided, scan_radius = candidate, used_guides, candidate.radius
                return rows
            yield from candidate.finish_checklist()
            return []

        try:
            if far_village:
                card_hit("C-1517", "交易技能向远征航程内的已知远村直接出发")
            ordered = yield from search_entities(
                ex, state, _MERCHANTS, radius, f"未发现{_MERCHANT_LABEL}", "villager",
                landmarks="village|villager|wandering_trader", max_distance=VILLAGE_TRAVEL_RADIUS,
                select=select, before_travel=before_travel, at_empty_anchor=at_empty_anchor,
                on_travel_leg=on_travel_leg, max_legs=_VILLAGE_ROUTE_LEGS,
            )
        except EnvBlocked as err:
            # Cool an empty merchant destination, not supplies in a village we already occupy.
            if (err.missing_predicate != "villager" or cooled_local is None
                    or eye_to_block_dist(state.st, cooled_local) > VILLAGE_RADIUS):
                raise
            before_travel(state.st)
            ordered = yield from at_empty_anchor("village", cooled_local)
            if not ordered:
                raise
        if state.world_scope() != scope:
            raise Replan("观察商人时世界已变化")

        def start_visit(st, origin):
            nonlocal run
            if run is not None or origin is None:
                return
            candidate = VillageRun(ex, state, origin)
            if candidate.contains(st):
                candidate.witnessed = any(
                    _is_villager(row) and math.dist(origin, row["pos"]) <= candidate.radius for row in ordered
                )
                run = candidate

        wide = scan_radius == WIDE_ENTITY_RADIUS

        attempts_left = 6
        for entity in ordered:
            if attempts_left == 0 or (run is not None and run.expired()):
                break
            eid = entity["id"]
            key = (scope, eid)
            if key in unavailable_until:
                card_hit("C-665", "接近前跳过仍在冷却的商人")
                continue
            pos = point3(entity["pos"])
            if run is not None and math.dist(run.origin, pos) > run.radius:
                continue
            origin = run.origin if run is not None else min(
                (origin for origin in villages if math.dist(origin, pos) <= VillageRun.radius),
                key=lambda origin: math.dist(origin, pos), default=None,
            )

            def guard(st):
                if run is not None:
                    run._check(st)
                    if run.expired():
                        raise TradeUnavailable("本次村内寻找与交易已达时间上限")
                if origin is not None or wide:
                    before_travel(st)

            start_visit(state.snapshot(), origin)
            attempts_left -= 1

            def check_start():
                st, current = _find_merchant(ex, state, eid, scope, _MERCHANT_RECHECK_RADIUS)
                guard(st)
                if not _merchant_visible(ex, st, current):
                    raise TradeUnavailable("商人已离开可见的交互距离")

            try:
                stand_limit = max(scan_radius, 2 * VillageRun.radius) if run is not None or wide else scan_radius
                approach = _approach_merchant(ex, state, entity, scan_radius, scope, guard=guard,
                                              segmented=wide, max_distance=stand_limit)
                landed = yield from (run.within_budget(approach) if run is not None else approach)
                if landed is None:
                    break
                status, current = landed
                start_visit(status, origin)
                village = _is_villager(current) and bare(status.get("dimension")) == "overworld"
                if run is None and wide and village and safe_village_run(state, status):
                    # start_visit already used the remembered origin if it covered the landing.
                    visit_origin = point3(current["pos"])
                    memo_for(state).record_landmark("village", visit_origin)
                    run = VillageRun(ex, state, visit_origin)
                    run.witnessed = True
                    card_hit("C-1122", "宽扫抵达村民处，启用完整村庄清单")
                local_visit = run
                if run is None and village and safe_village_work(state, status):
                    if visit is None:
                        visit_origin = point3(current["pos"])
                        memo_for(state).record_landmark("village", visit_origin)
                        visit = VillageSupplies(ex, state, visit_origin)
                        visit.register_beds()
                    if visit.contains(status):
                        local_visit = visit

                def prepare(sales):
                    payment = local_visit.prepare_emerald(sales)
                    yield from (local_visit.within_budget(payment) if run is None else payment)
                    local_radius = 2 * local_visit.radius
                    if not local_visit.contains(state.snapshot()):
                        local_radius = 2 * TRADE_HAY_RADIUS
                        card_hit("C-1123", "扩距补齐交易原料后重新定位村民")
                    st, current = _find_merchant(ex, state, eid, scope, local_radius)
                    guard(st)
                    if not _merchant_visible(ex, st, current):
                        yield from _approach_merchant(ex, state, current, local_radius, scope, guard=guard)

                preferred = missing_ranged = ()
                if village:
                    state.refresh_inventory(ex.client)
                    funded = state.count("emerald") > 0
                    if funded or local_visit is not None:
                        missing_ranged = tuple(item for item in _RANGED_TRADE_ITEMS if not state.count(item))
                    # The fresh quote decides whether the emerald stack covers a purchase.
                    preferred = (*missing_ranged, "emerald") if funded else ("emerald", *missing_ranged)
                transaction = trade_once(ex, state, eid, preferred_items=preferred,
                                         check_start=check_start, prepare_emerald=prepare if local_visit else None)
                result = yield from (run.within_budget(transaction) if run is not None else transaction)
                if result is None:
                    break
            except (TradeUnavailable, LocalMoveMiss) as exc:
                code, info = failure(exc)
                if info.get("interrupted_by") or info.get("dimension_changed") or info.get("cause") in ("hurt", "death", "stop"):
                    raise
                if isinstance(exc, TradeUnavailable):
                    delay = _MERCHANT_NO_WINDOW_RETRY_S if code == "no_window" else _MERCHANT_RETRY_S
                    unavailable_until[key] = time.monotonic() + delay
                    card_hit("C-665", f"商人不可交易，暂缓该实体 {delay:g} 秒")
                last_miss = exc
                continue
            self._trade_result = result
            if run is not None:
                if guided:
                    card_hit("C-988", "进村沿钟与小路找到村民交易")
                card_hit("C-988", "进村交易一笔")
            if village and "emerald" in result["got"]:
                card_hit("C-258", "核实村庄交易换得绿宝石")
            if any(item in result["got"] for item in missing_ranged):
                card_hit("C-1208", "村民报价可支付，核实缺少的弓弩、箭或钓竿入包")
            yield rec("trade_evidence", result, entity_id=eid, option=result["option"])
            break

        status = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope:
            raise Replan("村庄补给前世界已变化")
        if run is not None:
            finished = yield from run.finish_checklist()
            if finished and self._trade_result is not None:
                card_hit("C-988", "进村清单整趟完成")
        elif safe_village_work(state, status) and visit is not None and visit.contains(status):
            refresh_inventory(ex, state)
            yield from visit.stock_bread(self._trade_result["got"] if self._trade_result else {})
        if self._trade_result is None:
            message = f"附近商人暂不可交易：{last_miss}" if last_miss else "附近商人均在冷却中"
            card_hit("C-665", "没有可交易的商人，按冷却挂起交易")
            raise EnvBlocked(
                message, missing_predicate="tradable_villager",
                searched_volume=f"半径 {scan_radius} 格{_MERCHANT_LABEL}",
                wake_on="cooldown", retry_after_s=_MERCHANT_RETRY_S,
            ) from last_miss

    def verify_done(self, state, before_counts=None) -> str:
        items = _got_items(self._trade_result.get("got")) if isinstance(self._trade_result, dict) else {}
        if not items:
            return "尚未完成有效的村民交易"
        for item, qty in items.items():
            cur = state.count(item)
            if cur < qty:
                return f"交易后背包未确认收到 {item}"
            if before_counts is not None and cur <= before_counts.get(item, 0):
                return f"交易后背包中 {item} 数量未增加"
        return ""


@register
class TrimArmor(Skill):
    name, goal, verified = "trim_armor", "smith:trim", "live"
    description = "用锻造模板和矿物在锻造台为一件盔甲添加纹饰"
    params = {"radius": Param(int, "找锻造台半径", default=24, min=8, max=64)}
    _smith_result: Optional[dict] = None

    @classmethod
    def blocked(cls, state) -> str:
        template, armor, material = _trim_inputs(state)
        if not template:
            return "背包缺少盔甲纹饰锻造模板"
        if not material:
            return "背包缺少可用的纹饰矿物材料"
        if not armor and not _trim_craft_candidate(
            state,
            crafting_ready=_trim_station_supplied(state, "crafting_table"),
            smithing_ready=_trim_station_supplied(state, "smithing_table"),
        ):
            return "背包没有待锻造的盔甲，也不能合成盔甲并预留锻造台与纹饰材料"
        return ""

    @classmethod
    def opportunity_ready(cls, state) -> bool:
        """Use cached station and stock evidence; run still verifies access and placement."""
        template, armor, material = _trim_inputs(state)
        if not (template and material):
            return False
        smithing_ready = _trim_station_supplied(state, "smithing_table")
        if armor and smithing_ready:
            return True
        crafting_ready = _trim_station_supplied(state, "crafting_table")
        if armor:
            budget = _trim_budget_after_stations(
                state, crafting_ready=crafting_ready, smithing_ready=smithing_ready,
            )
            return budget is not None and any(budget.values())
        return _trim_craft_candidate(
            state, crafting_ready=crafting_ready, smithing_ready=smithing_ready,
        ) is not None

    def run(self, ex, state):
        self._smith_result = None
        refresh_inventory(ex, state)
        template, armor, material = _trim_inputs(state)
        if not (template and material):
            raise Replan(self.blocked(state))
        radius = self.args["radius"]
        table_pos, table_new = None, False
        if not armor:
            if reason := self.blocked(state):
                raise Replan(reason)
            smith_pos = yield from _find_existing_station(ex, state, "smithing_table", radius, skill_name=self.name)
            table_pos = yield from _find_existing_station(ex, state, "crafting_table", radius, skill_name=self.name)
            refresh_inventory(ex, state)
            template, _, material = _trim_inputs(state)
            if not (template and material):
                raise Replan(self.blocked(state))
            armor = _trim_craft_candidate(
                state,
                crafting_ready=table_pos is not None or state.count("crafting_table") > 0,
                smithing_ready=smith_pos is not None or state.count("smithing_table") > 0,
            )
            if not armor:
                raise Replan("核实工作站后，无法合成盔甲并预留锻造台与纹饰材料")
            if smith_pos is None:
                # The crafting table stays placed until smithing is done, so it needs a separate site.
                sites = _field_station_sites(ex, state.st)
                if table_pos is None and next(sites, None) is None:
                    raise crafting_table_unavailable(supplies_can_wake=True)
                if next(sites, None) is None:
                    raise _station_unavailable("smithing_table", radius)
            if table_pos is None:
                table_pos = yield from _place_field_station(ex, state, "crafting_table", craft_missing=True)
                if table_pos is None:
                    raise crafting_table_unavailable(supplies_can_wake=True)
                table_new = True
            # count() 包括装备栏：同名已装备盔甲不能算成 /window/act 的背包输入。
            craft = yield from craft_recipe(
                ex, state, armor, table_pos=table_pos, goal_qty=state.count(armor) + 1, allow_slot_clear=False,
            )
            if craft["gained"]:
                card_hit("C-1390", f"缺少背包盔甲，合成 {armor} 用于纹饰锻造")
            _, _, material = _trim_inputs(state)
            if material is None:
                raise Replan("锻造前背包缺少可用的纹饰矿物材料")
        # 合台可以用掉铁锭，但没有替代矿物时要保留最后一枚作纹饰。
        iron_only = material == "iron_ingot" and not any(
            state.count(m) for m in _TRIM_MATERIALS if m != material
        )
        pos, newly_placed = yield from _ensure_station_tracked(
            ex, state, "smithing_table", radius, skill_name=self.name,
            reserve_item="iron_ingot" if iron_only else None,
        )
        if state.count(material) < 1:
            _, _, material = _trim_inputs(state)
            if material is None:
                raise Replan("锻造前背包缺少可用的纹饰矿物材料")
        res = yield from smith_once(ex, state, pos, template=template, base=armor, addition=material, expected_output=armor)
        self._smith_result = res
        yield rec("trim_armor_evidence", res, template=template, armor=armor, material=material)
        yield from reclaim_field_station(ex, state, "smithing_table", pos, newly_placed=newly_placed)
        if table_new:
            yield from reclaim_field_station(ex, state, "crafting_table", table_pos, newly_placed=True)

    def verify_done(self, state, before_counts=None) -> str:
        res = self._smith_result
        if not isinstance(res, dict):
            return "尚未完成盔甲纹饰锻造"
        armor = bare(res.get("base") or res.get("output"))
        if not armor or state.count(armor) < 1:
            return "纹饰锻造后背包未确认目标盔甲"
        if before_counts is not None:
            for key in ("template", "addition"):
                item = bare(res.get(key))
                if item and item in before_counts and state.count(item) >= before_counts[item]:
                    return f"纹饰锻造后材料 {item} 未确认消耗"
        return ""


@register
class SmithNetheriteHoe(Skill):
    name, goal, verified = "smith_netherite_hoe", "smith:netherite_hoe", "live"
    description = "用下界合金升级模板与锭将钻石锄升级为下界合金锄"
    params = {"radius": Param(int, "找锻造台半径", default=24, min=8, max=64)}

    @classmethod
    def blocked(cls, state) -> str:
        if state.count("netherite_hoe") >= 1:
            return ""
        if state.count("netherite_upgrade_smithing_template") < 1:
            return "背包缺少下界合金升级锻造模板"
        if state.count("netherite_ingot") < 1:
            return "背包缺少下界合金锭"
        if state.count("diamond_hoe") < 1 and not (state.count("diamond") >= 2 and state.count("stick") >= 2):
            return "背包缺少钻石锄（或 2 颗钻石与 2 根木棍）"
        return ""

    def run(self, ex, state):
        refresh_inventory(ex, state)
        if state.count("netherite_hoe") >= 1:
            return
        if reason := self.blocked(state):
            raise Replan(reason)
        radius = self.args["radius"]
        if state.count("diamond_hoe") < 1:
            if "diamond_hoe" in RECIPES:
                yield from craft_recipe(ex, state, "diamond_hoe", goal_qty=1)
            else:
                table_pos, table_new = yield from _ensure_station_tracked(ex, state, "crafting_table", radius, skill_name=self.name)
                yield from craft_item_verified(ex, state, "diamond_hoe", table_pos=table_pos)
                if state.count("diamond_hoe") < 1:
                    raise Replan("合成 diamond_hoe 后背包未确认产出")
                yield from reclaim_field_station(ex, state, "crafting_table", table_pos, newly_placed=table_new)
        pos, newly_placed = yield from _ensure_station_tracked(ex, state, "smithing_table", radius, skill_name=self.name)
        res = yield from smith_once(ex, state, pos, template="netherite_upgrade_smithing_template", base="diamond_hoe", addition="netherite_ingot", expected_output="netherite_hoe")
        yield rec("netherite_hoe_evidence", res, output="netherite_hoe")
        yield from reclaim_field_station(ex, state, "smithing_table", pos, newly_placed=newly_placed)

    def verify_done(self, state, before_counts=None) -> str:
        return "" if state.count("netherite_hoe") >= 1 else "背包未确认下界合金锄 netherite_hoe"


@register
class BrewPotion(Skill):
    name, goal, verified = "brew_potion", "brew:{recipe}", "live"
    description = "在酿造台放入药水与原料酿造平凡药水、虚弱药水或虚弱喷溅药水"
    params = {"recipe": Param(str, "酿造配方", default="mundane", choices=("mundane", "weakness", "weakness_splash")), "radius": Param(int, "找酿造台半径", default=24, min=8, max=64)}
    _max_polls, _poll_sleep_s, _sleep_fn = 48, 0.5, staticmethod(time.sleep)
    _brew_result: Optional[dict] = None
    _primary_ingredient: Optional[str] = None

    @classmethod
    def blocked(cls, state) -> str:
        if not ((_drinkable_base(state, "weakness") is not None and state.count("gunpowder"))
                or cls._water_base_available(state)):
            return "背包缺少可用水瓶，且不能用玻璃瓶在主世界就地取水"
        if (state.count("redstone") or _fermented_eye_supplied(state)
                or (_drinkable_base(state, "weakness") is not None and state.count("gunpowder"))):
            return ""
        return "背包缺少红石粉、发酵蛛眼或可喷溅化火药"

    @staticmethod
    def _water_base_available(state):
        return (_drinkable_base(state, "water") is not None
                or (brewing_bottle_supplied(state) and water_available(state)))

    def can_start(self, state) -> bool:
        recipe = self.args["recipe"]
        if recipe == "weakness_splash":
            return state.count("gunpowder") >= 1 and (
                _drinkable_base(state, "weakness") is not None
                or (_fermented_eye_supplied(state) and self._water_base_available(state))
            )
        supplied = state.count("redstone") >= 1 if recipe == "mundane" else _fermented_eye_supplied(state)
        return supplied and self._water_base_available(state)

    def run(self, ex, state):
        self._brew_result = self._primary_ingredient = None
        recipe, radius = self.args["recipe"], self.args["radius"]
        ing = _BREW_INGREDIENTS[recipe]
        refresh_inventory(ex, state)
        kw = dict(max_polls=self._max_polls, poll_sleep_s=self._poll_sleep_s, sleep_fn=self._sleep_fn)
        already_weak = recipe == "weakness_splash" and _drinkable_base(state, "weakness") is not None
        supplied = state.count("redstone") >= 1 if recipe == "mundane" else _fermented_eye_supplied(state)
        if (recipe == "weakness_splash" and not state.count("gunpowder")) or (not already_weak and not supplied):
            raise Replan(f"缺少酿造 {recipe} 所需的原料")
        if not already_weak and _drinkable_base(state, "water") is None:
            if not brewing_bottle_supplied(state):
                raise Replan("缺少水瓶、空玻璃瓶或 3 块玻璃")
            yield from fill_brewing_bottle(ex, state)
        water = _drinkable_base(state, "water") if not already_weak else None
        pos, newly_placed = yield from _ensure_station_tracked(
            ex, state, "brewing_stand", radius, skill_name=self.name, landmark="village",
            reserve_item="blaze_rod" if not state.count("blaze_powder") else None,
        )
        if recipe != "mundane" and not already_weak and not state.count(ing):
            if not state.count("sugar"):
                yield from craft_recipe(ex, state, "sugar")
            yield from craft_recipe(ex, state, ing)
            card_hit("C-1415", "从背包原料合成发酵蛛眼以配制虚弱药水")
        if not state.count("blaze_powder") and state.count("blaze_rod"):
            yield from craft_recipe(ex, state, "blaze_powder", goal_qty=2)
            card_hit("C-652", "缺酿造燃料，用烈焰棒合成烈焰粉")
        if recipe == "weakness_splash":
            if not already_weak:
                yield from brew_batch(ex, state, pos, bottle_item="potion", ingredient="fermented_spider_eye",
                                      bottle_potion=water or None, **kw)
                refresh_inventory(ex, state)
            weakness = _drinkable_base(state, "weakness")
            if state.count("gunpowder") < 1 or weakness is None:
                raise Replan("酿造虚弱喷溅药水缺少火药或已确认种类的虚弱药水")
            res = yield from brew_batch(ex, state, pos, bottle_item="potion", ingredient="gunpowder",
                                        bottle_potion=weakness, **kw)
            refresh_inventory(ex, state)
            if not _has_weakness_splash(state.inventory):
                raise Replan("酿造虚弱喷溅药水后未确认产出 splash_potion")
            self._brew_result, self._primary_ingredient = res, ("gunpowder" if already_weak else "fermented_spider_eye")
            yield rec("brew_potion_evidence", res, recipe=recipe, output=res["output"], potion=res.get("potion"))
            yield from reclaim_field_station(ex, state, "brewing_stand", pos, newly_placed=newly_placed)
            return
        res = yield from brew_batch(ex, state, pos, bottle_item="potion", ingredient=ing, bottle_potion=water or None, **kw)
        if recipe == "weakness":
            refresh_inventory(ex, state)
            if state.count("gunpowder") and (weakness := _drinkable_base(state, "weakness")) is not None:
                res = yield from brew_batch(ex, state, pos, bottle_item="potion", ingredient="gunpowder",
                                            bottle_potion=weakness, **kw)
        self._brew_result, self._primary_ingredient = res, ing
        yield rec("brew_potion_evidence", res, recipe=recipe, output=res["output"], potion=res.get("potion"))
        yield from reclaim_field_station(ex, state, "brewing_stand", pos, newly_placed=newly_placed)

    def verify_done(self, state, before_counts=None) -> str:
        res = self._brew_result
        if not isinstance(res, dict) or not res.get("output"):
            return "尚未完成药水酿造"
        out = bare(res["output"])
        if state.count(out) < 1:
            return f"酿造后背包未确认产出 {out}"
        if self.args["recipe"] == "weakness_splash" and not _has_weakness_splash(state.inventory):
            return "酿造后背包未确认虚弱喷溅药水（splash_potion）"
        ing = self._primary_ingredient
        if before_counts is not None and ing and ing in before_counts and state.count(ing) >= before_counts[ing]:
            return f"酿造后原料 {ing} 未确认消耗"
        return ""


@register
class CureZombieVillager(Skill):
    name, goal, verified = "cure_zombie_villager", "cure:zombie_villager", "live"
    description = "向附近僵尸村民投掷虚弱喷溅药水并喂食金苹果进行治疗"
    params = {"radius": Param(int, "找僵尸村民半径", default=32, min=8, max=64)}
    _cured: bool = False
    _crafted_golden_apple: bool = False

    @classmethod
    def opportunity_ready(cls, state, memo=None):
        return not state.inventory_dirty and (
            (_has_weakness_splash(state.inventory) and _golden_apple_supplied(state))
            or (state.world_scope()[0] == "overworld" and _zombie_villager_seen(state, memo=memo))
        )

    @classmethod
    def blocked(cls, state) -> str:
        return "" if cls.opportunity_ready(state) else "缺治疗物资，且近场未实见僵尸村民"

    def run(self, ex, state):
        self._cured, self._crafted_golden_apple, radius = False, False, self.args["radius"]
        refresh_inventory(ex, state)
        brewing = BrewPotion(recipe="weakness_splash")
        kit = _has_weakness_splash(state.inventory) and _golden_apple_supplied(state)
        scope = state.world_scope()
        scan_radius = radius

        def select(rows, distance):
            nonlocal scan_radius
            scan_radius = distance
            st = state.snapshot()
            return sorted(rows, key=lambda row: eye_to_point_dist(st, row["pos"]))
        local = scan_entities(ex, state, ("zombie_villager",), radius=min(radius, 32))
        if not local["ready"] or state.world_scope() != scope:
            raise Replan("扫描僵尸村民时世界未就绪或已变化")
        if rows := [row for row in local["entities"] if not entity_dead(row)]:
            ordered = select(rows, min(radius, 32))
            if not memo_for(state).has_landmark("village", dimension=scope[0]):
                card_hit("C-1415", "没有村庄地标，直接接近实见的近场僵尸村民")
        elif not kit:
            raise Replan("缺治疗物资，且近场未实见僵尸村民")
        else:
            ordered = yield from search_entities(
                ex, state, ("zombie_villager",), radius, "未发现僵尸村民", "zombie_villager",
                landmarks="village", select=select, wake_on="night",
            )

        for zv in ordered:
            if (yield from _approach_entity(ex, state, zv, max_distance=scan_radius, scope=scope)):
                if state.world_scope() != scope:
                    raise Replan("接近僵尸村民时世界已变化")
                break
        else:
            raise EnvBlocked(
                f"{scan_radius} 格内没有可达的僵尸村民", missing_predicate="zombie_villager",
                searched_volume=f"半径 {scan_radius} 格实体", wake_on="night",
            )
        if not kit:
            yield from _loot_cure_supplies(ex, state, scope)
        if not _golden_apple_supplied(state):
            raise EnvBlocked("僵尸村民近场未找到金苹果或合成原料", missing_predicate="cure_golden_apple",
                             searched_volume="近场可触达容器", wake_on="chunk_moved")
        if not _has_weakness_splash(state.inventory):
            if not (brewing.can_start(state) and (state.count("blaze_rod") or state.count("blaze_powder"))):
                raise EnvBlocked("近场未找到虚弱喷溅药水，且不能就地酿造", missing_predicate="cure_weakness_splash",
                                 searched_volume="近场可触达容器及背包", wake_on="chunk_moved")
            card_hit("C-1415", "治疗前以剩余烈焰粉和随身原料从水瓶酿造虚弱喷溅药水")
            yield from brewing.run(ex, state)
        if state.count("golden_apple") < 1:
            table_pos, table_new = yield from _ensure_station_tracked(ex, state, "crafting_table", radius, skill_name=self.name)
            if not (yield from craft_item_verified(ex, state, "golden_apple", table_pos=table_pos)):
                raise Replan("合成 golden_apple 后背包未确认产出")
            self._crafted_golden_apple = True
            yield from reclaim_field_station(ex, state, "crafting_table", table_pos, newly_placed=table_new)
        # Reacquire the target after opening windows, brewing, or moving to a table.
        fresh = scan_entities(ex, state, ("zombie_villager",), radius=8)
        if (not fresh["ready"] or state.world_scope() != scope
                or not any(row["id"] == zv["id"] and not entity_dead(row)
                           and eye_to_point_dist(state.st, row["pos"]) <= ENTITY_EYE_REACH
                           for row in fresh["entities"])):
            raise Replan("治疗交互前未确认同一僵尸村民仍在触达范围")
        if not all(_weakness(row) for row in _potion_rows(state.inventory.get("items") or (), "splash_potion")):
            raise Replan("背包混有其他喷溅药水，按名称使用无法确认投掷虚弱药水")
        splash_before = state.count("splash_potion")
        yield from use_item(ex, state, "splash_potion", target={"entity_id": zv["id"]}, verify=lambda _ev: state.count("splash_potion") < splash_before)
        apple_before = state.count("golden_apple")
        yield from use_item_on(ex, state, {"entity_id": zv["id"]}, "golden_apple", verify=lambda _ev: state.count("golden_apple") < apple_before)
        self._cured = True
        yield rec("cure_zombie_villager_evidence", None, entity_id=zv["id"], golden_apple_consumed=True, crafted_golden_apple=self._crafted_golden_apple)

    def verify_done(self, state, before_counts=None) -> str:
        if not self._cured:
            return "尚未完成僵尸村民治疗交互"
        if before_counts is not None:
            if not self._crafted_golden_apple and before_counts.get("golden_apple", 0) > 0 and state.count("golden_apple") >= before_counts["golden_apple"]:
                return "治疗后金苹果未确认消耗"
            if self._crafted_golden_apple and before_counts.get("gold_ingot", 0) >= 8 and state.count("gold_ingot") >= before_counts["gold_ingot"]:
                return "合成并治疗后金锭未确认消耗"
        return ""
