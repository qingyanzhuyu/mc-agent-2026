"""按原版放置、繁殖判据组织一次有界的农牧操作。"""
from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass, field
from itertools import combinations
from time import monotonic

from ..cardhit import card_hit
from ..runtime import RECENT_MOVE_STALL_S, EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import state_dim
from .combat_control import check_preempted, hostile_near
from .field import (
    SOLID_SURFACE_STANCE, LocalMoveMiss, _drop_name, _ground_support, _grounded, _same_support_stance,
    _standable_cell, _support_cells, clear_placement_cover, is_placement_space, move_local,
    place_block, scan_blocks, scan_entities, settle_local_status,
)
from .interaction import use_item_on
from .items import AIR, NAV_FAIL_CODES, SkillTerrain, bare
from .mine_return import is_in_known_mine, is_underground_in_mine
from .nav import overlaps_player_aabb
from .observations import observe_block
from .recipes import RECIPES, _ingredient_items, craft_recipe, craft_window_backoff_reason
from .registry import register
from .sightline import (
    DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH, block_cell, block_center, can_reach_block, eye_to_block_dist,
)
from .survival import (
    _BREED_PROGRESS, _PASSABLE, _PLANKS, _PLANT_PROGRESS, _SUPPORT, _above, _approach, _block,
    _can_reach, _cell, _center, _fresh_inventory, _has_progress, _neighbors, _on_ground,
    _plank_plan, _require_ready, _site_missing, _stand_for,
)
from .surface_return import confirmed_surface
from .voxel_cache import voxel_cache_for
from .workstations import reclaim_field_station


# criteria-1.21.11.json husbandry/plant_seed，物品映射到本次必须观察到的作物方块。
_CROPS = {
    "wheat_seeds": "wheat", "beetroot_seeds": "beetroots", "pumpkin_seeds": "pumpkin_stem",
    "melon_seeds": "melon_stem", "nether_wart": "nether_wart", "torchflower_seeds": "torchflower_crop",
    "pitcher_pod": "pitcher_crop",
}
_WHEAT = "wheat_seeds"
_PUMPKIN_SEEDS = "pumpkin_seeds"
_HOES = ("netherite_hoe", "diamond_hoe", "iron_hoe", "copper_hoe", "stone_hoe", "wooden_hoe", "golden_hoe")
_TILLABLE = ("dirt", "grass_block")
_GRASS = ("short_grass", "tall_grass", "fern", "large_fern")
_BLOCK_RADIUS, _BLOCK_LIMIT = 12, 10
_FOOD_WHEAT_BATCH = 3
_ANIMAL_RADIUS = 32
_GRASS_RADIUS, _GRASS_LIMIT, _GRASS_BATCH = 20, 32, 6
MAX_APPROACH_FAILS = 3
_SEED_MISS_TTL_S = 120
_SEED_WAKE_DISTANCE = 12
_SEED_STOP_ON = ("hurt", "death")
_SEED_WAKE = "wheat_seed_search_ready"
_PUMPKIN_RADIUS = 16
_FEEDS = {
    "chicken": (_WHEAT,), "cow": ("wheat",), "sheep": ("wheat",),
    "pig": ("carrot", "potato", "beetroot"),
}


def _find_seed(state):
    return next((seed for seed in _CROPS if state.count(seed) >= 1), None)


def _held_hoe(state):
    return next((item for item in _HOES if state.count(item)), None)


def _total_planks(state) -> int:
    return sum(state.count(item) for item in _PLANKS)


def _raw_wood_plank_potential(state) -> int:
    total = 0
    for plank in _PLANKS:
        recipe = RECIPES[plank]
        for ing, needed in recipe.ingredients:
            stock = sum(state.count(name) for name in _ingredient_items(ing))
            total += (stock // needed) * recipe.output
    return total


def _hoe_planks_needed(state) -> int:
    return 2 + (2 if state.count("stick") < 2 else 0)


def _has_farm_tools(state):
    if _held_hoe(state):
        return True
    return _total_planks(state) + _raw_wood_plank_potential(state) >= _hoe_planks_needed(state)


def _hoe_craft_backoff(state) -> str:
    if reason := craft_window_backoff_reason(state, "wooden_hoe"):
        return reason
    planks = _total_planks(state)
    if planks < _hoe_planks_needed(state) and (reason := craft_window_backoff_reason(state, "oak_planks")):
        if planks >= 2:
            card_hit("C-406", "播种木板够木锄但不够同时做棍，退避中跳过原木加工")
        return reason
    if state.count("stick") < 2 and (reason := craft_window_backoff_reason(state, "stick")):
        return reason
    if (reason := craft_window_backoff_reason(state, "crafting_table")) and state.count("crafting_table") < 1:
        from ..loop.starter_skills import has_known_table

        if not has_known_table(state.pos):
            card_hit("C-348", "木锄需要新制工作台，2×2 槽位退避中不派发播种")
            return reason
    return ""


def _craft_planks_from_logs(ex, state, needed_planks: int):
    while _total_planks(state) < needed_planks:
        crafted_any = False
        for plank in _PLANKS:
            recipe = RECIPES[plank]
            if all(
                sum(state.count(name) for name in _ingredient_items(ing)) >= needed
                for ing, needed in recipe.ingredients
            ):
                yield from craft_recipe(ex, state, plank, goal_qty=state.count(plank) + recipe.output)
                crafted_any = True
                break
        if not crafted_any:
            break


def _safe_table_spot(ex, stance, pos, *, terrain=None):
    if overlaps_player_aabb(stance["pos"], pos):
        return False
    floor = _above(pos, -1)
    if terrain is None:
        terrain = SkillTerrain(ex, (floor,), fresh=True)
    return (terrain.name(floor) in _SUPPORT
            and can_reach_block(ex, stance, pos, reach=STATION_EYE_REACH, reject_waterlogged=True))


def _place_local_table(ex, state):
    stance = state.refresh_status(ex.client, max_age_s=0)
    if not _on_ground(stance):
        raise Replan("未确认安全落地，暂停放置工作台")
    cover = None
    candidates = _neighbors(_cell(stance["pos"]))
    terrain = SkillTerrain(ex, (*candidates, *(_above(p, -1) for p in candidates)), fresh=True)
    for pos in candidates:
        name = terrain.geometry_name(pos)
        if name not in AIR and (cover is not None or name != "leaf_litter" or not is_placement_space(terrain.block(pos))):
            continue
        if not _safe_table_spot(ex, stance, pos, terrain=terrain):
            continue
        if terrain.used_section:
            card_hit("C-489", "农牧工作台用新取区块段复核四邻候选")
        if name in AIR:
            break
        cover = pos
    else:
        if cover is None:
            raise EnvBlocked(
                "当前站位四邻无安全工作台放置位，请换站位",
                missing_predicate="safe_placement_site:crafting_table",
                searched_volume="当前站位同高四邻",
                wake_on="cell_or_inventory_changed",
            )
        pos = cover
        yield from clear_placement_cover(ex, state, pos, stance)
        after = state.refresh_status(ex.client, max_age_s=0)
        if (not _on_ground(after) or after.get("dimension") != stance.get("dimension")
                or not _safe_table_spot(ex, after, pos)):
            raise Replan("清理地被后工作台放置位已不安全，请重新观察")

    newly_placed = False
    for record in place_block(ex, state, "crafting_table", pos):
        newly_placed |= record["op"] == "place"
        yield record
    return pos, newly_placed


def _craft_wooden_hoe(ex, state):
    if reason := _hoe_craft_backoff(state):
        raise Replan(reason)
    planks_needed = _hoe_planks_needed(state)
    if _total_planks(state) + _raw_wood_plank_potential(state) >= planks_needed:
        yield from _craft_planks_from_logs(ex, state, planks_needed)
        if state.count("stick") < 2 and _total_planks(state) >= 2:
            yield from craft_recipe(ex, state, "stick", goal_qty=2)
    try:
        yield from craft_recipe(ex, state, "wooden_hoe", goal_qty=1)
        return
    except EnvBlocked as exc:
        if exc.missing_predicate != "station_ready:crafting_table":
            raise
        if state.count("crafting_table") < 1:
            if _total_planks(state) + _raw_wood_plank_potential(state) < 6:
                raise
            yield from _craft_planks_from_logs(ex, state, 6)
            yield from craft_recipe(ex, state, "crafting_table", goal_qty=1)
    tpos, newly_placed = yield from _place_local_table(ex, state)
    yield from craft_recipe(ex, state, "wooden_hoe", goal_qty=1, table_pos=tpos)
    yield from reclaim_field_station(ex, state, "crafting_table", tpos, newly_placed=newly_placed)


def _seed_scope(state, status):
    return status.get("server"), state.world_scope()


@dataclass
class _SeedRoutes:
    scope: tuple
    misses: dict[tuple[int, int, int], float] = field(default_factory=dict)
    pause: tuple[tuple[float, float, float], float] | None = None

    def paused_at(self, pos, now):
        if self.pause is None:
            return False
        origin, deadline = self.pause
        return now < deadline and math.hypot(pos[0] - origin[0], pos[2] - origin[2]) < _SEED_WAKE_DISTANCE


def _seed_routes(state, status):
    scope = _seed_scope(state, status)
    routes = getattr(state, "_seed_routes", None)
    if routes is None or routes.scope != scope:
        routes = state._seed_routes = _SeedRoutes(scope)
    now = monotonic()
    for cell, deadline in tuple(routes.misses.items()):
        if deadline <= now:
            del routes.misses[cell]
    return routes


def wheat_seed_search_ready(state):
    """Read-only planner wake check; crossing a chunk boundary is not an escape."""
    status = state.snapshot()
    if not _on_ground(status) or not status.get("pos"):
        return False
    if not state.inventory_dirty and (_find_seed(state) or state.count("pumpkin")):
        return True
    routes = getattr(state, "_seed_routes", None)
    return (routes is None or routes.scope != _seed_scope(state, status)
            or not routes.paused_at(status["pos"], monotonic()))


def _seed_baseline(state, status):
    return _seed_scope(state, status), state.last_hurt_at, status.get("health", 20)


def _require_seed_stance(ex, state, status, before=None, *, force=False, farmland=False):
    if before is not None:
        scope, hurt_at, hp = _seed_baseline(state, status)
        if scope != before[0] or hurt_at > before[1] or hp < before[2]:
            raise Replan("采种期间世界已变化或角色受伤，停止采种")
    if _on_ground(status):
        if _grounded(ex, status, force=force):
            return status
        # A collect=True dig may leave us on farmland, which is solid but
        # not a full-height landing block for the generic movement helpers.
        if farmland and any(
            bare(observe_block(ex, pos, force=force).get("name")) == "farmland"
            for pos in _support_cells(status["pos"])
        ):
            return status
    raise Replan("采种前未确认安全落地和脚下支撑，停止采种")


def _dig_seed_source(ex, state, pos, *, collect, food=False):
    try:
        if food:
            card_hit("C-701", "补粮收割已复核成熟的小麦")
            dug = ex.dig(pos, collect=collect, stop_on=_SEED_STOP_ON, retries=0)
        else:
            dug = ex.dig(pos, collect=collect, stop_on=_SEED_STOP_ON)
    except Replan as exc:
        code, extra = failure(exc)
        if (code not in {"dig_unconfirmed", "out_of_reach", "protected_region", "nothing_to_dig", "not_loaded"}
                or "抢占" in str(exc) or extra.get("dimension_changed")
                or extra.get("interrupted_by") or extra.get("cause") in _SEED_STOP_ON):
            raise
        yield rec("dig", pos=pos, error_code=code, error=extra)
        return False
    voxel_cache_for(state).invalidate(pos, dimension=state_dim(state))
    yield rec("dig", dug, pos=pos)
    if dug.get("interrupted_by"):
        raise Replan(f"采种中断：{dug['interrupted_by']}")
    if dug.get("dimension_changed"):
        raise Replan("挖掘种源时发生维度变化，停止采种")
    return True


def _move_to_seed_patch(ex, state, status, stand, max_distance, routes, *, entity_id=None) -> bool:
    before = _seed_baseline(state, status)

    def check_start(current):
        _require_seed_stance(ex, state, current, before)

    move_reported = False
    try:
        for step in move_local(ex, state, stand, rng=1, retries=0, max_distance=max_distance,
                               require_move=True, entity_id=entity_id, stop_on=_SEED_STOP_ON, check_start=check_start,
                               avoid_recent_stalls=entity_id is None):
            move_reported = True
            yield step
    except Replan as exc:
        code, extra = failure(exc)
        local_miss = isinstance(exc, LocalMoveMiss)
        unloaded = code == "not_loaded" or (local_miss and extra.get("target_unloaded") is True)
        if "抢占" in str(exc) or (not local_miss and not unloaded):
            raise
        if not local_miss:
            yield rec("move_to", pos=stand, entity_id=entity_id, error_code=code, error=extra)
            current = settle_local_status(ex, state)
        else:
            current = state.snapshot()  # move_local already settled after reporting the move.
        _require_seed_stance(ex, state, current, before, force=True)
        # A known stalled route is worth caching; a rejected stance, unloaded chunk or despawn is not.
        if move_reported and not unloaded and code != "no_such_entity":
            routes.misses[_cell(stand)] = monotonic() + _SEED_MISS_TTL_S
            if code == "unreachable_recent":
                card_hit("C-404", "采种跳过近期早停的路线，尝试其他站位或挂起")
        return False
    _require_seed_stance(ex, state, state.snapshot(), before, force=True)
    return True


def _harvest_pumpkin(ex, state):
    before = _seed_baseline(state, state.snapshot())
    scan = scan_blocks(ex, state, ("pumpkin", "carved_pumpkin"), radius=_PUMPKIN_RADIUS,
                       limit=_BLOCK_LIMIT, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描南瓜")
    if not scan["blocks"]:
        _require_seed_stance(ex, state, state.snapshot(), before)
        return False
    status = _require_seed_stance(ex, state, settle_local_status(ex, state), before, force=True)
    routes = _seed_routes(state, status)
    tried_stands = set()
    for row in scan["blocks"]:
        # Java 1.21.11 recipe/pumpkin_seeds.json only accepts an uncarved pumpkin.
        if row["name"] != "pumpkin":
            continue
        pos = tuple(row["pos"])
        here = tuple(status["pos"])
        now = monotonic()

        def clear(spot):
            cell = _cell(spot)
            return tuple(spot) == here or (not routes.paused_at(here, now) and cell not in tried_stands
                                           and routes.misses.get(cell, 0) <= now)

        stand = _stand_for(ex, status, reach=DIG_EYE_REACH, block_pos=pos, clear=clear)
        if stand is None:
            continue
        if stand != here:
            tried_stands.add(_cell(stand))
            yield from _move_to_seed_patch(ex, state, status, stand, _PUMPKIN_RADIUS, routes)
            status = state.snapshot()
        if _block(ex, pos) != "pumpkin" or not can_reach_block(ex, status, pos, passable=_PASSABLE):
            continue
        before = _seed_baseline(state, status)
        dug = yield from _dig_seed_source(ex, state, pos, collect=True)
        status = _require_seed_stance(ex, state, state.refresh_status(ex.client, max_age_s=0), before, force=True)
        if dug:
            _fresh_inventory(ex, state)
            return state.count("pumpkin") >= 1
    return False


def _sweep_wheat_seeds(ex, state, goal_qty, status, routes, tried_stands):
    _fresh_inventory(ex, state)
    budget = goal_qty - state.count(_WHEAT)
    if budget <= 0:
        return math.inf
    before = _seed_baseline(state, status)
    scan = scan_entities(ex, state, "item", radius=8)
    if not scan["ready"]:
        raise Replan("世界未就绪，暂无法扫种子掉落物")
    status = _require_seed_stance(ex, state, state.snapshot(), before)
    blocked_until = math.inf
    for drop in scan["entities"]:
        if _drop_name(drop) != _WHEAT:
            continue
        pos = drop["pos"]
        cell = _cell(pos)
        now = monotonic()
        if (until := routes.misses.get(cell, 0)) > now:
            blocked_until = min(blocked_until, until)
            continue
        if cell in tried_stands or not _standable_cell(ex, pos):
            continue
        tried_stands.add(cell)
        yield from _move_to_seed_patch(ex, state, status, pos, 8, routes, entity_id=drop["id"])
        if (until := routes.misses.get(cell, 0)) > now:
            blocked_until = min(blocked_until, until)
        status = state.snapshot()
        _fresh_inventory(ex, state)  # A failed approach may have picked up the drop en route.
        budget -= 1
        if state.count(_WHEAT) >= goal_qty or budget == 0:
            break
    return blocked_until


def _can_fast_dig(ex, status, pos):
    # The bridge auto-walks beyond 4.2 even with collect=False, using standing eye height.
    if status.get("sneaking") and eye_to_block_dist(status, pos, sneaking=False) > FAST_DIG_REACH:
        return False
    return can_reach_block(ex, status, pos, reach=FAST_DIG_REACH, passable=_PASSABLE)


def _gather_wheat(ex, state, goal_qty, *, radius=_GRASS_RADIUS, limit=_GRASS_LIMIT, planting=False):
    status = _require_seed_stance(ex, state, settle_local_status(ex, state), force=True)
    before = _seed_baseline(state, status)
    grass = scan_blocks(ex, state, _GRASS, radius=radius, limit=limit, verify=False)
    if not grass["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描草丛")
    status = _require_seed_stance(ex, state, state.snapshot(), before)
    pending = dict.fromkeys(tuple(row["pos"]) for row in grass["blocks"] if row["name"] in _GRASS)
    routes = _seed_routes(state, status)
    tried_anchors, tried_stands, failed_clusters = set(), set(), set()
    approach_fails = 0
    failure_origin = None
    failure_until = 0
    blocked_until = math.inf
    needs_sweep = True
    wake = _SEED_WAKE if planting else "chunk_moved"
    max_distance = min(radius, _GRASS_RADIUS)
    while True:
        batch_pos, sneaking = status["pos"], status.get("sneaking")
        cut = 0
        terrain = None
        for pos in tuple(pending):
            if abs(pos[1] - status["pos"][1]) > 6 or not _can_fast_dig(ex, status, pos):
                continue
            if terrain is None:
                terrain = SkillTerrain(ex, (c for c in pending if eye_to_block_dist(status, c) <= FAST_DIG_REACH))
            del pending[pos]
            if terrain.name(pos) not in _GRASS:
                continue
            if terrain.used_section:
                card_hit("C-489", "采种用区块段复核当前眼距内草丛")
            before = _seed_baseline(state, status)
            terrain = None
            cut += (yield from _dig_seed_source(ex, state, pos, collect=False))
            status = _require_seed_stance(ex, state, state.refresh_status(ex.client, max_age_s=0), before, force=True)
            if cut == _GRASS_BATCH or (status["pos"], status.get("sneaking")) != (batch_pos, sneaking):
                break
        if cut or needs_sweep:
            needs_sweep = False
            blocked_until = min(blocked_until, (yield from _sweep_wheat_seeds(
                ex, state, goal_qty, status, routes, tried_stands,
            )))
            if state.count(_WHEAT) >= goal_qty:
                routes.pause = None
                return
            status = state.snapshot()
        if cut == _GRASS_BATCH or (status["pos"], status.get("sneaking")) != (batch_pos, sneaking):
            continue
        now = monotonic()
        if routes.paused_at(status["pos"], now):
            raise _site_missing("附近草丛的寻路仍在冷却，请离开受阻区域或补种子",
                                "reachable_wheat_seeds", radius, limit, wake=wake)

        def cluster_rank(anchor):
            feet = _center(anchor)
            density = sum(eye_to_block_dist(feet, pos) <= FAST_DIG_REACH for pos in pending)
            return -density, eye_to_block_dist(status, anchor)

        here = _cell(status["pos"])

        def new_stand(spot):
            nonlocal blocked_until
            cell = _cell(spot)
            if cell == here or cell in tried_stands:
                return False
            if (until := routes.misses.get(cell, 0)) > now:
                blocked_until = min(blocked_until, until)
                return False
            return True

        for anchor in sorted(pending.keys() - tried_anchors, key=cluster_rank):
            x, y, z = anchor
            cluster = (x // 3, y // 2, z // 3)
            if abs(y - status["pos"][1]) > 6 or cluster in failed_clusters:
                continue
            stand = _stand_for(ex, status, reach=FAST_DIG_REACH, clear=new_stand,
                               block_pos=anchor, max_distance=max_distance)
            if stand is None:
                continue
            tried_anchors.add(anchor)
            cell = _cell(stand)
            tried_stands.add(cell)
            if (yield from _move_to_seed_patch(ex, state, status, stand, max_distance, routes)):
                approach_fails = 0
            elif (until := routes.misses.get(cell, 0)) > now:
                failed_clusters.add(cluster)
                if approach_fails == 0:
                    failure_origin = tuple(status["pos"])
                approach_fails += 1
                failure_until = until
                if approach_fails >= MAX_APPROACH_FAILS:
                    routes.pause = (failure_origin, failure_until)
                    raise _site_missing(f"连续 {approach_fails} 次未能接近草丛，请换观测区",
                                        "reachable_wheat_seeds", radius, limit, wake=wake)
            status = state.snapshot()
            break
        else:
            break
    if approach_fails:
        routes.pause = (failure_origin, failure_until)
    elif now < blocked_until < math.inf:
        routes.pause = (tuple(status["pos"]), blocked_until)
    else:
        wake = "site_seen" if planting else "chunk_moved"
    raise _site_missing(f"可达草丛未凑齐 {goal_qty} 粒小麦种子，请换观测区或补种子",
                        "reachable_wheat_seeds", radius, limit, wake=wake)


def planting_opportunity_seen(terrain, state, status, missing, after):
    if not _on_ground(status):
        return False
    if missing == "reachable_wheat_seeds":
        if not state.inventory_dirty and (_find_seed(state) or state.count("pumpkin")):
            return True
        names, radius = (*_GRASS, "pumpkin"), _GRASS_RADIUS
    else:
        base = missing.partition(":")[2]
        names = (base, *_TILLABLE) if base == "farmland" else (base,)
        radius = _BLOCK_RADIUS
    candidates = terrain.cache.observed_positions(
        names, dimension=terrain.dimension, origin=status["pos"], radius=radius, after=after,
    )
    if missing != "reachable_wheat_seeds":
        return any(_planting_stand(terrain, status, pos) is not None for pos in candidates)
    return any(
        abs(pos[1] - status["pos"][1]) <= 6
        and _stand_for(terrain, status, block_pos=pos, reach=FAST_DIG_REACH) is not None
        for pos in candidates
    )


def _planting_stand(ex, status, pos, *, for_food=False):
    if _block(ex, _above(pos)) in AIR:
        if for_food and _on_ground(status) and can_reach_block(ex, status, pos, reach=4, passable=_PASSABLE):
            return tuple(status["pos"])
        return _stand_for(ex, status, block_pos=pos)


def _planting_site(ex, state, seed, *, deadline=math.inf, for_food=False):
    base = "soul_sand" if seed == "nether_wart" else "farmland"
    types = (base,) if seed == "nether_wart" else (base, *_TILLABLE)
    scan = scan_blocks(ex, state, types, radius=_BLOCK_RADIUS, limit=_BLOCK_LIMIT)
    if scan.get("ready") is False:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描播种地块")
    candidates = scan["blocks"]
    candidates.sort(key=lambda row: row["name"] != base)
    status = state.refresh_status(ex.client, max_age_s=0)
    _require_ready(status)
    for row in candidates:
        if monotonic() >= deadline:
            return None
        pos = tuple(row["pos"])
        if for_food and overlaps_player_aabb(status["pos"], _above(pos)):
            continue  # Don't till the current footing into a shorter farmland block.
        if (stand := _planting_stand(ex, status, pos, for_food=for_food)) is not None:
            return base, pos, stand, status
    if monotonic() >= deadline:
        return None
    raise _site_missing("未观察到上方净空并且有安全站位的播种地块",
                        f"reachable_planting_site:{base}", _BLOCK_RADIUS, _BLOCK_LIMIT, wake="site_seen")


def _require_planting_ground(status):
    _require_ready(status)
    if not _on_ground(status):
        card_hit("C-357", "播种启动复核未干燥落地，挂起至干地落稳")
        raise EnvBlocked("等待干燥落地再播种", missing_predicate="dry_ground_stance",
                         searched_volume="当前角色站位", wake_on="dry_ground")


def _plant_crop(ex, state, seed, *, site=None, deadline=math.inf, check_stance=None):
    """Select/till a site and verify one seed debit and a new crop."""
    if monotonic() >= deadline:
        return False
    if site is None:
        site = _planting_site(ex, state, seed, deadline=deadline, for_food=check_stance is not None)
        if site is None:
            return False
    base, pos, stand, status = site
    if check_stance is not None:
        check_stance(status)
    hoe = None
    if base == "farmland" and _block(ex, pos) in _TILLABLE:
        hoe = _held_hoe(state)
        if hoe is None:
            if monotonic() >= deadline or (check_stance is not None and not _has_farm_tools(state)):
                return False
            yield from _craft_wooden_hoe(ex, state)
            if check_stance is not None:
                check_stance(state.refresh_status(ex.client, max_age_s=0))
            if monotonic() >= deadline:
                return False
            hoe = "wooden_hoe"
            site = _planting_site(ex, state, seed, deadline=deadline, for_food=check_stance is not None)
            if site is None:
                return False
            base, pos, stand, status = site
            if check_stance is not None:
                check_stance(status)
    if monotonic() >= deadline:
        return False
    before_approach = _seed_baseline(state, status)
    try:
        if check_stance is not None and tuple(status["pos"]) == stand:
            status = state.refresh_status(ex.client, max_age_s=0)
        else:
            status = yield from _approach(ex, state, status, stand, block_center(pos),
                                          block_pos=pos, avoid_recent_stalls=True)
    except LocalMoveMiss as exc:
        code, extra = failure(exc)
        if (code not in ("stalled", "unreachable_recent") or extra.get("dimension_changed")
                or any(extra.get(k) not in (None, "stop") for k in ("cause", "interrupted_by"))
                or "抢占" in str(exc)):
            raise
        if check_stance is None:
            _require_seed_stance(ex, state, state.snapshot(), before_approach, force=True)
        else:
            check_stance(state.snapshot())
        card_hit("C-404", "播种站位卡停或在冷却，挂起播种等待寻路冷却")
        raise EnvBlocked(
            "到播种地块的路线受阻，等待寻路冷却",
            missing_predicate=f"reachable_planting_site:{base}",
            searched_volume=f"半径 {_BLOCK_RADIUS} 格内选中的播种地块",
            wake_on="cooldown", retry_after_s=RECENT_MOVE_STALL_S,
        ) from exc
    if check_stance is not None:
        check_stance(status)
        if not can_reach_block(ex, status, pos, reach=4, passable=_PASSABLE):
            raise Replan("播种前未再次确认地块的交互距离和视线")
    crop_pos = _above(pos)
    if check_stance is not None and overlaps_player_aabb(status["pos"], crop_pos):
        return False
    terrain = SkillTerrain(ex, (pos, crop_pos), fresh=check_stance is not None)
    if terrain.name(crop_pos) not in AIR:
        raise Replan("播种前目标上方净空已变化，请换地块")
    current = terrain.name(pos)
    if current != base:
        if hoe is None or current not in _TILLABLE:
            raise Replan("地块已变化，请找空闲耕地或备相应的锄头")
        if monotonic() >= deadline:
            return False
        tilled = yield from use_item_on(ex, state, pos, hoe)
        if check_stance is not None:
            _check_food_crop_interaction(tilled, check_stance)
        terrain = SkillTerrain(ex, (pos, crop_pos), fresh=check_stance is not None)
        if terrain.name(pos) != base or terrain.name(crop_pos) not in AIR:
            raise Replan(f"耕作回执后未观察到可播种的 {base}")
    _fresh_inventory(ex, state)
    if monotonic() >= deadline:
        return False
    before = state.count(seed)
    if check_stance is not None:
        if before < 1:
            return False
        card_hit("C-701", "补粮在已复核净空的耕地播种小麦")
    planted = yield from use_item_on(ex, state, pos, seed)
    if check_stance is not None:
        _check_food_crop_interaction(planted, check_stance)
    crop = SkillTerrain(ex, (crop_pos,), fresh=check_stance is not None).name(crop_pos)
    if crop != _CROPS[seed] or before - state.count(seed) != 1:
        raise Replan("交互后未同时确认新作物和一粒种子的扣除，请检查基底与种子")
    return True


def _check_food_crop_interaction(evidence, check_stance):
    receipt = evidence["receipt"]
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        raise Replan("补粮播种交互中断或切换维度")
    check_stance(evidence["after"]["status"])


def _ripe_food_wheat(block):
    if bare(block.get("name")) != "wheat" or block.get("diggable") is False:
        return False
    age = (block.get("properties") or {}).get("age")
    if age is not None:
        return age in (7, "7")
    growth = block.get("growth")
    if growth is not None:
        return growth in ([7, 7], (7, 7))
    return block.get("mature") is True


def farm_food_wheat(ex, state, *, deadline: float) -> Generator[dict, None, bool]:
    """Harvest up to three local wheat crops; return whether a seed was planted.

    Wheat yield is measured in inventory, not from the dig receipt. Bread
    crafting and source cooldowns are the caller's responsibility.
    """
    if monotonic() >= deadline:
        return False
    epoch = ex._preempt_epoch
    status = state.refresh_status(ex.client, max_age_s=0)
    baseline = _seed_baseline(state, status)

    def check_stance(current):
        if hostile_near(current):
            raise Replan("近敌逼近，停止补粮农作")
        check_preempted(ex, state, epoch)
        return _require_seed_stance(ex, state, current, baseline, force=True, farmland=True)

    _require_ready(status)
    state.refresh_inventory(ex.client)
    before = state.count("wheat")
    if monotonic() >= deadline:
        return False
    # Keep immature rows as evidence to revisit this field after its cooldown.
    scan = scan_blocks(ex, state, ("wheat",), radius=_BLOCK_RADIUS, limit=_BLOCK_LIMIT, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描成熟小麦")
    if not scan["blocks"] and not state.count(_WHEAT):
        return False
    status = check_stance(state.snapshot())
    harvested = []
    attempts = 0
    candidates = dict.fromkeys(tuple(row["pos"]) for row in scan["blocks"] if row["name"] == "wheat")
    for pos in candidates:
        if attempts >= _FOOD_WHEAT_BATCH or monotonic() >= deadline:
            break
        if not _ripe_food_wheat(observe_block(ex, pos, force=True)):
            continue
        if not _can_fast_dig(ex, status, pos):
            stand = _stand_for(ex, status, reach=FAST_DIG_REACH, block_pos=pos)
            if stand is None or monotonic() >= deadline:
                continue
            try:
                status = yield from _approach(ex, state, status, stand, reach=FAST_DIG_REACH,
                                              block_pos=pos, avoid_recent_stalls=True)
            except LocalMoveMiss as exc:
                code, extra = failure(exc)
                if (code not in (*NAV_FAIL_CODES, "localmovemiss") or "抢占" in str(exc)
                        or extra.get("dimension_changed") or extra.get("interrupted_by")
                        or extra.get("cause") in _SEED_STOP_ON):
                    raise
                status = check_stance(state.snapshot())
                continue
            check_stance(status)
            if not _can_fast_dig(ex, status, pos) or not _ripe_food_wheat(observe_block(ex, pos, force=True)):
                continue
        if monotonic() >= deadline:
            break
        check_preempted(ex, state, epoch)
        attempts += 1
        if (yield from _dig_seed_source(ex, state, pos, collect=True, food=True)):
            harvested.append(_above(pos, -1))
        status = check_stance(state.refresh_status(ex.client, max_age_s=0))

    if attempts:
        _fresh_inventory(ex, state)
        if (gained := state.count("wheat") - before) > 0:
            yield rec("verify_harvest", item="wheat", gained=gained)

    planted = False
    for soil in harvested:
        if monotonic() >= deadline or not state.count(_WHEAT):
            break
        status = check_stance(state.refresh_status(ex.client, max_age_s=0))
        if _block(ex, soil) != "farmland" or (stand := _planting_stand(ex, status, soil, for_food=True)) is None:
            continue
        planted |= (yield from _plant_crop(ex, state, _WHEAT, site=("farmland", soil, stand, status),
                                           deadline=deadline, check_stance=check_stance))
    if planted or not state.count(_WHEAT) or monotonic() >= deadline:
        return planted
    for _ in range(_FOOD_WHEAT_BATCH - len(candidates) + len(harvested)):
        if not state.count(_WHEAT) or monotonic() >= deadline:
            break
        try:
            if not (yield from _plant_crop(ex, state, _WHEAT, deadline=deadline, check_stance=check_stance)):
                break
        except EnvBlocked as exc:
            if exc.missing_predicate != "reachable_planting_site:farmland" or exc.wake_on != "site_seen":
                raise
            check_stance(state.snapshot())
            break  # Includes an occupied/immature field with no suitable free soil.
        planted = True
    return planted


@register
class PlantSeed(Skill):
    name = "plant_seed"
    goal = "goal:plant_seed"
    description = "选可达地块并种下符合进度判据的种子"
    verified = "live"

    @classmethod
    def blocked(cls, state):
        status = state.snapshot()
        if status.get("ready") is False:
            return "世界正在加载区块和实体（ready=false），请稍候"
        if not _on_ground(status):
            card_hit("C-357", "播种候选未确认干燥落地，禁止派发")
            return "等待干燥落地再播种"
        if ((pos := status.get("pos")) and state.world_scope()[0] == "overworld"
                and not state.is_in_sealed_shelter()
                and ((surface := confirmed_surface(state)) is None or block_cell(pos) != surface)
                and is_in_known_mine(state, pos)):
            card_hit("C-583", "已知地下矿道内过滤播种候选")
            return "身处地下矿道，需先返回地表后再播种"
        seed = _find_seed(state)
        if not seed and not _has_farm_tools(state):
            return "先备种子、锄头或木锄原料"
        if not seed and state.count("pumpkin") and (reason := craft_window_backoff_reason(state, _PUMPKIN_SEEDS)):
            return reason
        # 未观察地块前按可能需要耕地处理；现成锄头、下界疣不走工具配方。
        return _hoe_craft_backoff(state) if seed != "nether_wart" and not _held_hoe(state) else ""

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        seed = _find_seed(state)
        plan = ((seed, 1, "consume"),) if seed else ()
        if seed is None and state.count("pumpkin"):
            plan = (("pumpkin", 1, "consume"),)
        if seed == "nether_wart":
            return plan
        if hoe := _held_hoe(state):
            return (*plan, (hoe, 1, "borrow"))
        if state.count("stick") >= 2 and (planks := _plank_plan(state, 2)):
            return (*plan, ("stick", 2, "consume"), *planks)
        return plan

    def run(self, ex, state):
        if _has_progress(ex, _PLANT_PROGRESS):
            return
        state.refresh_status(ex.client, max_age_s=0)
        if is_underground_in_mine(ex, state):
            raise EnvBlocked("身处地下矿道，请返回地表后播种", missing_predicate="surface_planting_site",
                             searched_volume="当前站位的矿道记录和地表证据",
                             wake_on="pit_exit_or_inventory_changed")
        _fresh_inventory(ex, state)
        status = state.snapshot()
        _require_planting_ground(status)
        if _ground_support(ex, status, force=True) is False:
            current = state.refresh_status(ex.client, max_age_s=0)
            _require_planting_ground(current)
            if (_seed_scope(state, status) != _seed_scope(state, current)
                    or status.get("dimension") != current.get("dimension")
                    or not _same_support_stance(status["pos"], current.get("pos"))):
                raise Replan("采种前未确认安全落地和脚下支撑，停止采种")
            card_hit("C-289", "播种起点已落地但无安全承重，挂起播种")
            raise EnvBlocked("采种前未确认安全落地和脚下支撑，停止采种",
                             missing_predicate=SOLID_SURFACE_STANCE, searched_volume="当前脚格的碰撞箱承重面",
                             wake_on="cell_or_inventory_changed")
        seed = _find_seed(state)
        if seed is None:
            if state.count("pumpkin") or (yield from _harvest_pumpkin(ex, state)):
                seed = _PUMPKIN_SEEDS
                crafted = yield from craft_recipe(ex, state, seed, goal_qty=4)
                if crafted["consumed"].get("pumpkin") != 1:
                    raise Replan("合成南瓜种子后未确认只消耗了一个南瓜")
            else:
                yield from _gather_wheat(ex, state, 1, planting=True)
                seed = _WHEAT
        yield from _plant_crop(ex, state, seed)
        yield rec("verify_crop", {"crop": _CROPS[seed],
                                 "advancement_confirmed": _has_progress(ex, _PLANT_PROGRESS)})


def _feeding_route(args, state):
    animal = args.get("animal", "auto")
    choices = _FEEDS if animal == "auto" else (animal,)
    for species in choices:
        for food in _FEEDS[species]:
            if state.count(food) >= 2:
                return species, food
    animal = "chicken" if animal == "auto" else animal
    return animal, _FEEDS[animal][0]


def _baby(entity):
    """§3.5 未承诺年龄字段，只接受明确的幼年布尔观测。"""
    return entity.get("baby") is True or entity.get("is_baby") is True


def _scan_live_animals(ex, state, query, allowed):
    scan = scan_entities(ex, state, query, radius=_ANIMAL_RADIUS)
    if scan.get("ready") is False:
        raise Replan(f"世界实体加载尚未就绪（not_ready），暂无法观察 {query or 'auto'}")
    return [entity for entity in scan["entities"] if _live_parent(entity, allowed)]


def _live_parent(entity, allowed):
    health = entity.get("health")
    return (entity.get("type") == "animal" and bare(entity.get("name")) in allowed
            and type(health) in (int, float) and health > 0)


def _animals(ex, state, species):
    return _scan_live_animals(ex, state, species, {species})


def _pair_missing(species):
    return _site_missing(f"未观察到可安全接触的同种 {species} 亲本两只",
                         f"reachable_pair:{species}", _ANIMAL_RADIUS, 40, wake="entity_seen")


def _scan_animal_pairs(ex, state, requested: str) -> tuple[str | None, tuple[dict, dict] | None]:
    allowed = set(_FEEDS) if requested == "auto" else {requested}
    animals = _scan_live_animals(ex, state, None if requested == "auto" else requested, allowed)
    status = state.refresh_status(ex.client, max_age_s=0)
    _require_ready(status)
    paired = _reachable_pairs(ex, status, animals)
    if not paired:
        return None, None
    if requested != "auto":
        return requested, paired[requested]
    sp = (next((s for s in _FEEDS if s in paired and any(state.count(f) >= 2 for f in _FEEDS[s])), None)
          or ("chicken" if "chicken" in paired else next(s for s in _FEEDS if s in paired)))
    return sp, paired[sp]


def _reachable_pairs(ex, status, animals):
    by_species: dict[str, dict[int, dict]] = {}
    for e in animals:
        if not _baby(e) and e.get("in_love") is not True and _stand_for(ex, status, e["pos"]) is not None:
            by_species.setdefault(bare(e.get("name")), {})[e["id"]] = e
    return {
        sp: p for sp, el in by_species.items()
        if (p := next(((a, b) for a, b in combinations(el.values(), 2) if math.dist(a["pos"], b["pos"]) <= 6), None))
    }


def pair_observation_types(requested):
    return tuple(_FEEDS) if requested == "auto" else (requested,)


def animal_pair_seen(terrain, state, status, rows, requested):
    allowed = tuple(
        species for species in pair_observation_types(requested)
        if species in _FEEDS and (
            any(state.count(feed) >= 2 for feed in _FEEDS[species])
            or (species == "chicken" and (state.count(_WHEAT) or _has_farm_tools(state)))
        )
    )
    if not allowed or not _on_ground(status):
        return False
    nearby = (e for e in rows if _live_parent(e, allowed) and math.dist(status["pos"], e["pos"]) <= _ANIMAL_RADIUS)
    return bool(_reachable_pairs(terrain, status, nearby))


def _recheck_pair(ex, state, species, ids):
    observed = _animals(ex, state, species)
    by_id = {animal["id"]: animal for animal in observed if not _baby(animal)}
    if not all(entity_id in by_id for entity_id in ids):
        raise _pair_missing(species)
    first, second = (by_id[entity_id] for entity_id in ids)
    if math.dist(first["pos"], second["pos"]) > 6:
        raise _pair_missing(species)
    return by_id, observed


def _new_baby(observed, baseline, parents):
    return any(row["id"] not in baseline and _baby(row)
               and all(math.dist(row["pos"], parent["pos"]) <= 6 for parent in parents)
               for row in observed)


@register
class BreedAnimal(Skill):
    name = "breed_animal"
    goal = "goal:breed_an_animal"
    description = "用两份匹配饲料繁殖一对可安全接触的动物"
    params = {"animal": Param(str, "动物种类，自动时优先选择已有饲料的种类",
                              default="auto", choices=("auto", *_FEEDS))}
    verified = "live"

    @classmethod
    def blocked(cls, state):
        if state.snapshot().get("ready") is False:
            return "世界正在加载区块和实体（ready=false），请稍候"
        has_food = state.count(_WHEAT) >= 1 or any(state.count(f) >= 2 for fs in _FEEDS.values() for f in fs)
        return "" if has_food or _has_farm_tools(state) else "先备两份匹配饲料，或准备搜集小麦种子"

    def can_start(self, state):
        _, food = _feeding_route(self.args, state)
        if food == _WHEAT:
            return bool(state.count(food) or _has_farm_tools(state))
        return state.count(food) >= 2

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        _, food = _feeding_route(args, state)
        held = min(2, state.count(food)) if food == _WHEAT else 2
        return ((food, held, "consume"),) if held else ()

    def run(self, ex, state):
        if _has_progress(ex, _BREED_PROGRESS):
            return
        _fresh_inventory(ex, state)
        requested = self.args["animal"]
        if requested != "auto":
            req_species, req_food = _feeding_route(self.args, state)
            if req_food != _WHEAT and state.count(req_food) < 2:
                raise Replan(f"繁殖 {req_species} 需要两份 {req_food}，请先备足饲料")
        species, parents = _scan_animal_pairs(ex, state, requested)
        if species is None or parents is None:
            raise _pair_missing(requested)
        food = next((f for f in _FEEDS[species] if state.count(f) >= 2), _FEEDS[species][0])
        if state.count(food) < 2:
            if food != _WHEAT:
                raise Replan(f"附近有成对 {species}，但需要两份 {food}，请先备足饲料")
            yield from _gather_wheat(ex, state, 2, radius=32, limit=48)
        ids = tuple(parent["id"] for parent in parents)
        baseline = set(ids)
        for remaining, parent_id in zip((2, 1), ids):
            pair, seen = _recheck_pair(ex, state, species, ids)
            baseline.update(row["id"] for row in seen)
            status = state.refresh_status(ex.client, max_age_s=0)
            target = pair[parent_id]["pos"]
            stand = _stand_for(ex, status, target)
            if stand is None:
                raise _pair_missing(species)
            status = yield from _approach(ex, state, status, stand, target)
            pair, seen = _recheck_pair(ex, state, species, ids)
            baseline.update(row["id"] for row in seen)
            if not _can_reach(status, pair[parent_id]["pos"], ENTITY_EYE_REACH):
                raise _pair_missing(species)
            _fresh_inventory(ex, state)
            before = state.count(food)
            if before < remaining:
                raise Replan(f"剩余 {food} 不足 {remaining} 份，暂停喂食")
            yield from use_item_on(ex, state, parent_id, food)
            if before - state.count(food) != 1:
                raise Replan(f"喂食后未确认本次仅消耗一份 {food}")
        for _ in range(3):
            if _has_progress(ex, _BREED_PROGRESS):
                yield rec("verify_breeding", {"advancement_confirmed": True})
                return
            if _new_baby(_animals(ex, state, species), baseline, pair.values()):
                yield rec("verify_breeding", {"advancement_confirmed": False, "observed_offspring": True})
                return
            yield rec("observe_breeding")
        raise Replan("两只亲本已喂食，但尚未观察到繁殖进度或新幼崽")
