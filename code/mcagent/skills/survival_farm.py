"""按原版放置、繁殖判据组织一次有界的农牧操作。"""
from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass, field, replace
from itertools import combinations
from time import monotonic

from ..cardhit import card_hit
from ..runtime import RECENT_MOVE_STALL_S, EnvBlocked, Replan
from . import nav
from .base import Param, Skill, failure, rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import state_dim
from .combat_control import check_preempted, hostile_near
from .field import (
    SOLID_SURFACE_STANCE, LocalMoveMiss, _KNOWN_SUPPORT, _drop_name, _ground_support, _grounded, _same_support_stance,
    _standable_cell, _support_cells, move_local, scan_blocks, scan_entities, settle_local_status,
)
from .interaction import use_item_on
from .items import AIR, NAV_FAIL_CODES, SkillTerrain, bare
from .landmark_nav import (
    _ROUTE_COOLDOWN_S, LandmarkRouteBlocked, _check_landmark_interruption, _landmark_region,
    _nearby_landmark_anchors, available_landmark_anchors, landmark_travel_ready, walk_to_landmark_anchor,
)
from .mine_return import is_in_known_mine, is_underground_in_mine
from .mining import dry_footing
from .nav import overlaps_player_aabb
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .observations import CachedTerrain, observe_block
from .recipes import RECIPES, _craft_needs_empty_slot, _ingredient_items, craft_recipe, craft_window_backoff_reason
from .registry import register
from .sightline import (
    DIG_EYE_REACH, ENTITY_EYE_REACH, block_cell, block_center, can_reach_block, eye_to_block_dist, feet_pos, foot_center,
)
from .survival import (
    _BREED_PROGRESS, _PASSABLE, _PLANKS, _PLANT_PROGRESS, _above, _approach, _block,
    _can_reach, _fresh_inventory, _has_progress, _on_ground,
    _plank_plan, _require_ready, _site_missing, _stand_for,
)
from .surface_return import confirmed_surface, is_underground
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for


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
_BREED_WHEAT_RADIUS, _BREED_WHEAT_LIMIT = 24, 16
_BREED_WHEAT_READS = 8
_BREED_RETRY_S = 30.0
_FLOCK_LANDMARKS = ("sheep_flock", "sheep")
_FLOCK_ROUTE = ",".join(_FLOCK_LANDMARKS)
_FLOCK_LOCAL_RESCAN_DIST = 20.0
_FLOCK_PRUNE_RADIUS = 8
_FLOCK_RETRY_S = 90.0
_FLOCK_MAX_CLUSTERS = 3
_EMPTY_FLOCK_COOLDOWN_S = 600.0
_GRASS_RADIUS, _GRASS_LIMIT, _GRASS_BATCH = 20, 32, 6
_PLANT_GRASS_RADIUS, _PLANT_GRASS_LIMIT = 32, 32
# Aim for a small reserve after planting one seed, without prolonging the search.
_PLANT_SEED_GOAL = 3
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


def _hoe_craft_backoff(state, *, check_table=True) -> str:
    if reason := craft_window_backoff_reason(state, "wooden_hoe"):
        return reason
    planks = _total_planks(state)
    if planks < _hoe_planks_needed(state) and (reason := craft_window_backoff_reason(state, "oak_planks")):
        if planks >= 2:
            card_hit("C-406", "播种木板够木锄但不够同时做棍，退避中跳过原木加工")
        return reason
    if state.count("stick") < 2 and (reason := craft_window_backoff_reason(state, "stick")):
        return reason
    if (check_table and not state.count("crafting_table")
            and (reason := craft_window_backoff_reason(state, "crafting_table"))):
        from ..loop.starter_skills import known_gear_table

        if not known_gear_table(state):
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


def _craft_wooden_hoe(ex, state):
    if reason := _hoe_craft_backoff(state, check_table=False):
        raise Replan(reason)
    planks_needed = _hoe_planks_needed(state)
    if _total_planks(state) + _raw_wood_plank_potential(state) >= planks_needed:
        yield from _craft_planks_from_logs(ex, state, planks_needed)
        if state.count("stick") < 2 and _total_planks(state) >= 2:
            yield from craft_recipe(ex, state, "stick", goal_qty=2)
    yield from craft_recipe(ex, state, "wooden_hoe")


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


class SeedWorkInterrupted(Replan):
    """Safety or world change invalidated the current seed work, not just the food source."""


def _require_seed_stance(ex, state, status, before=None, *, force=False, farmland=False):
    if (status.get("on_ground") is False and status.get("ready") is True and status.get("alive") is True
            and not any(status.get(key) for key in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))):
        if before is None:
            before = _seed_baseline(state, status)
        epoch = ex._preempt_epoch
        card_hit("C-810", "采种站位瞬时离地，先短等落稳再复核")
        status = settle_local_status(ex, state)
        check_preempted(ex, state, epoch)
    if before is not None:
        scope, hurt_at, hp = _seed_baseline(state, status)
        if scope != before[0] or hurt_at > before[1] or hp < before[2]:
            raise SeedWorkInterrupted("采种期间世界已变化或角色受伤，停止采种")
    if _on_ground(status) and (pos := status.get("pos")):
        if _grounded(ex, status, force=force):
            return status
        # A collect=True dig may leave us on farmland, which is solid but
        # not a full-height landing block for the generic movement helpers.
        if farmland and any(
            bare(observe_block(ex, support, force=force).get("name")) == "farmland"
            for support in _support_cells(pos)
        ):
            return status
        if dry_footing(ex, block_cell(pos), _KNOWN_SUPPORT, force=force, allow_cover=True):
            card_hit("C-810", "采种站位允许地被净空，已核实下方有干燥承重")
            return status
    card_hit("C-810", "采种站位仍不安全，短暂挂起而非立即重试")
    raise EnvBlocked("采种前未确认安全落地和脚下支撑，停止采种", missing_predicate="seed_stance",
                     searched_volume="当前脚格及承重面", wake_on="cooldown", retry_after_s=20)


def _dig_seed_source(ex, state, pos, *, collect, crop=False):
    try:
        if crop:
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
        raise SeedWorkInterrupted(f"采种中断：{dug['interrupted_by']}")
    if dug.get("dimension_changed"):
        raise SeedWorkInterrupted("挖掘种源时发生维度变化，停止采种")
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
            routes.misses[block_cell(stand)] = monotonic() + _SEED_MISS_TTL_S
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
    status = _require_seed_stance(ex, state, state.refresh_status(ex.client, max_age_s=0), before, force=True)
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
            cell = block_cell(spot)
            return tuple(spot) == here or (not routes.paused_at(here, now) and cell not in tried_stands
                                           and routes.misses.get(cell, 0) <= now)

        stand = _stand_for(ex, status, reach=DIG_EYE_REACH, block_pos=pos, clear=clear)
        if stand is None:
            continue
        if stand != here:
            tried_stands.add(block_cell(stand))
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
        cell = block_cell(pos)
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
    status = _require_seed_stance(ex, state, state.refresh_status(ex.client, max_age_s=0), force=True)
    before = _seed_baseline(state, status)
    grass = scan_blocks(ex, state, _GRASS, radius=radius, limit=limit, verify=False)
    if not grass["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描草丛")
    status = _require_seed_stance(ex, state, state.snapshot(), before)
    pending = dict.fromkeys(tuple(row["pos"]) for row in grass["blocks"] if row["name"] in _GRASS)
    far_origin = grass["origin"] if planting and radius > _GRASS_RADIUS else None
    routes = _seed_routes(state, status)
    tried_anchors, tried_stands, failed_clusters = set(), set(), set()
    approach_fails = 0
    failure_origin = None
    failure_until = 0
    blocked_until = math.inf
    needs_sweep = True
    wake = _SEED_WAKE if planting else "chunk_moved"
    max_distance = radius if planting else min(radius, _GRASS_RADIUS)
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
            dug = yield from _dig_seed_source(ex, state, pos, collect=False)
            cut += dug
            status = _require_seed_stance(ex, state, state.refresh_status(ex.client, max_age_s=0), before, force=True)
            if dug and far_origin is not None and math.dist(far_origin, pos) > _GRASS_RADIUS:
                card_hit("C-1234", "为播种采集原 20 格范围外的草丛")
                far_origin = None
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
            missing = "附近草丛的寻路仍在冷却，请离开受阻区域或补种子"
            break

        def cluster_rank(anchor):
            feet = foot_center(anchor)
            density = sum(eye_to_block_dist(feet, pos) <= FAST_DIG_REACH for pos in pending)
            return -density, eye_to_block_dist(status, anchor)

        here = block_cell(status["pos"])

        def new_stand(spot):
            nonlocal blocked_until
            cell = block_cell(spot)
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
            cell = block_cell(stand)
            tried_stands.add(cell)
            if (yield from _move_to_seed_patch(ex, state, status, stand, max_distance, routes)):
                approach_fails = 0
            elif (until := routes.misses.get(cell, 0)) > now:
                failed_clusters.add(cluster)
                if approach_fails == 0:
                    failure_origin = tuple(status["pos"])
                approach_fails += 1
                failure_until = until
            status = state.snapshot()
            break
        else:
            if approach_fails:
                routes.pause = (failure_origin, failure_until)
            elif now < blocked_until < math.inf:
                routes.pause = (tuple(status["pos"]), blocked_until)
            else:
                wake = "site_seen" if planting else "chunk_moved"
            missing = f"可达草丛未凑齐 {goal_qty} 粒小麦种子，请换观测区或补种子"
            break
        if approach_fails >= MAX_APPROACH_FAILS:
            routes.pause = (failure_origin, failure_until)
            missing = f"连续 {approach_fails} 次未能接近草丛，请换观测区"
            break
    if planting:
        if state.inventory_dirty:
            _fresh_inventory(ex, state)
        if state.count(_WHEAT) > 0:
            return  # Safe, bounded exhaustion: one verified seed still suffices for planting.
    raise _site_missing(missing, "reachable_wheat_seeds", radius, limit, wake=wake)


def planting_opportunity_seen(terrain, state, status, missing, after):
    if not _on_ground(status):
        return False

    def observed(names, radius):
        return terrain.cache.observed_positions(
            names, dimension=terrain.dimension, origin=status["pos"], radius=radius, after=after,
        )

    if missing == "reachable_wheat_seeds":
        if not state.inventory_dirty and (_find_seed(state) or state.count("pumpkin")):
            return True
        return any(
            abs(pos[1] - status["pos"][1]) <= 6
            and _stand_for(terrain, status, block_pos=pos, reach=FAST_DIG_REACH, max_distance=radius) is not None
            for names, radius in ((_GRASS, _PLANT_GRASS_RADIUS), (("pumpkin",), _PUMPKIN_RADIUS))
            for pos in observed(names, radius)
        )
    base = missing.partition(":")[2]
    names = (base, *_TILLABLE) if base == "farmland" else (base,)
    return any(_planting_stand(terrain, status, pos) is not None for pos in observed(names, _BLOCK_RADIUS))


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
        status = check_stance(status)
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
                status = check_stance(status)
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
        status = check_stance(status)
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
        raise SeedWorkInterrupted("补粮播种交互中断或切换维度")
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


def _wheat_work_guard(ex, state, status):
    epoch = ex._preempt_epoch
    baseline = _seed_baseline(state, status)

    def check_stance(current):
        if hostile_near(current):
            raise SeedWorkInterrupted("近敌逼近，停止小麦农作")
        check_preempted(ex, state, epoch)
        landed = _require_seed_stance(ex, state, current, baseline, force=True, farmland=True)
        if landed is not current and hostile_near(landed):
            raise SeedWorkInterrupted("近敌逼近，停止小麦农作")
        return landed

    return check_stance


def _harvest_wheat_crops(ex, state, candidates, status, check_stance, *, deadline=math.inf,
                         need=None, max_distance=16):
    """Recheck the crop at the action boundary, not just in the scan."""
    epoch = ex._preempt_epoch
    harvested = []
    attempts = 0
    for pos in candidates:
        if attempts >= _FOOD_WHEAT_BATCH or monotonic() >= deadline:
            break
        if need is not None and state.count("wheat") >= need:
            break
        if not _ripe_food_wheat(observe_block(ex, pos, force=True)):
            continue
        if not _can_fast_dig(ex, status, pos):
            stand = _stand_for(ex, status, reach=FAST_DIG_REACH, block_pos=pos, max_distance=max_distance)
            if stand is None or monotonic() >= deadline:
                continue
            try:
                if need is None:
                    status = yield from _approach(ex, state, status, stand, reach=FAST_DIG_REACH,
                                                  block_pos=pos, avoid_recent_stalls=True)
                else:
                    status = yield from move_local(ex, state, stand, max_distance=max_distance,
                                                   require_move=True, retries=0, avoid_recent_stalls=True,
                                                   stop_on=_SEED_STOP_ON, check_start=check_stance)
            except LocalMoveMiss as exc:
                code, extra = failure(exc)
                if (code not in (*NAV_FAIL_CODES, "localmovemiss") or "抢占" in str(exc)
                        or extra.get("dimension_changed") or extra.get("interrupted_by")
                        or extra.get("cause") in _SEED_STOP_ON):
                    raise
                status = check_stance(state.snapshot())
                continue
            status = check_stance(status)
            if not _can_fast_dig(ex, status, pos) or not _ripe_food_wheat(observe_block(ex, pos, force=True)):
                continue
        if monotonic() >= deadline:
            break
        check_preempted(ex, state, epoch)
        attempts += 1
        if need is None:
            card_hit("C-701", "补粮收割已复核成熟的小麦")
        else:
            card_hit("C-698", "就近收割成熟小麦作为羊或牛饲料")
        if (yield from _dig_seed_source(ex, state, pos, collect=True, crop=True)):
            harvested.append(_above(pos, -1))
        status = check_stance(state.refresh_status(ex.client, max_age_s=0))
        if need is not None:
            _fresh_inventory(ex, state)
    return harvested, attempts


def _replant_harvested_wheat(ex, state, soils, check_stance, *, deadline=math.inf):
    planted = False
    for soil in soils:
        if monotonic() >= deadline or not state.count(_WHEAT):
            break
        status = check_stance(state.refresh_status(ex.client, max_age_s=0))
        if _block(ex, soil) != "farmland" or (stand := _planting_stand(ex, status, soil, for_food=True)) is None:
            continue
        planted |= (yield from _plant_crop(ex, state, _WHEAT, site=("farmland", soil, stand, status),
                                           deadline=deadline, check_stance=check_stance))
    return planted


def farm_food_wheat(ex, state, *, deadline: float) -> Generator[dict, None, tuple[bool, bool]]:
    """Harvest local wheat; return (planted_seed, observed_field)."""
    if monotonic() >= deadline:
        return False, False
    status = state.refresh_status(ex.client, max_age_s=0)
    _require_ready(status)
    check_stance = _wheat_work_guard(ex, state, status)
    state.refresh_inventory(ex.client)
    before = state.count("wheat")
    if monotonic() >= deadline:
        return False, False
    # Keep immature rows as evidence to revisit this field after its cooldown.
    scan = scan_blocks(ex, state, ("wheat",), radius=_BLOCK_RADIUS, limit=_BLOCK_LIMIT, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描成熟小麦")
    if not scan["blocks"] and not state.count(_WHEAT):
        return False, False
    status = check_stance(state.snapshot())
    candidates = dict.fromkeys(tuple(row["pos"]) for row in scan["blocks"] if row["name"] == "wheat")
    harvested, attempts = yield from _harvest_wheat_crops(
        ex, state, candidates, status, check_stance, deadline=deadline,
    )

    if attempts:
        _fresh_inventory(ex, state)
        if (gained := state.count("wheat") - before) > 0:
            yield rec("verify_harvest", item="wheat", gained=gained)

    planted = yield from _replant_harvested_wheat(ex, state, harvested, check_stance, deadline=deadline)
    if planted or not state.count(_WHEAT) or monotonic() >= deadline:
        return planted, bool(candidates)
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
    return planted, bool(candidates)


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
                yield from _gather_wheat(ex, state, _PLANT_SEED_GOAL, radius=_PLANT_GRASS_RADIUS,
                                         limit=_PLANT_GRASS_LIMIT, planting=True)
                if state.count(_WHEAT) >= _PLANT_SEED_GOAL:
                    card_hit("C-1234", "播种前实收至少三粒小麦种子")
                else:
                    card_hit("C-1234", "有界采种不足三粒，使用已实收种子继续播种")
                seed = _WHEAT
        yield from _plant_crop(ex, state, seed)
        yield rec("verify_crop", {"crop": _CROPS[seed],
                                 "advancement_confirmed": _has_progress(ex, _PLANT_PROGRESS)})


def _wheat_equivalent(state):
    return state.count("wheat") + 9 * state.count("hay_block")


def _available_feed(state, species):
    for food in _FEEDS[species]:
        if (state.count(food) if food != "wheat" else _wheat_equivalent(state)) >= 2:
            return food
    return None


def _feeding_route(args, state):
    return next((food for species in pair_observation_types(args.get("animal", "auto"))
                 if (food := _available_feed(state, species))), None)


def _scan_ripe_wheat(ex, state, radius):
    scan = scan_blocks(ex, state, "wheat", radius=radius, limit=_BREED_WHEAT_LIMIT, mature=True, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描成熟小麦")
    status = state.snapshot()
    rows = sorted((row for row in scan["blocks"] if row["name"] == "wheat"),
                  key=lambda row: eye_to_block_dist(status, row["pos"]))
    candidates = {}
    reads = 0
    for row in rows:
        pos = tuple(row["pos"])
        if pos in candidates:
            continue
        age = (row.get("properties") or {}).get("age")
        if age is None:
            if reads >= _BREED_WHEAT_READS:
                continue
            reads += 1
            if not _ripe_food_wheat(observe_block(ex, pos, force=True)):
                continue
        elif age not in (7, "7"):
            continue
        candidates[pos] = None
    return tuple(candidates)


def _harvest_mature_wheat(ex, state, need=2, radius=_BREED_WHEAT_RADIUS, *, candidates=None):
    if candidates is None:
        candidates = _scan_ripe_wheat(ex, state, radius)
    status = state.refresh_status(ex.client, max_age_s=0)
    check_stance = _wheat_work_guard(ex, state, status)
    harvested, _ = yield from _harvest_wheat_crops(
        ex, state, candidates, check_stance(status), check_stance, need=need, max_distance=radius,
    )
    yield from _replant_harvested_wheat(ex, state, harvested, check_stance)


def _cached_wheat_feed(state, status, terrain=None):
    if not _on_ground(status) or not status.get("pos"):
        return False
    if terrain is None:
        terrain = CachedTerrain(voxel_cache_for(state), status.get("dimension") or "overworld")
    needed = 2 - state.count("wheat")
    if needed <= 0:
        return True
    for pos in terrain.cache.observed_positions(
        ("wheat",), dimension=terrain.dimension, origin=status["pos"], radius=_BREED_WHEAT_RADIUS, after=0,
    ):
        if _ripe_food_wheat(observe_block(terrain, pos, require_snapshot=False)):
            needed -= 1
            if needed == 0:
                return True
    return False


def _can_gather_seeds(state):
    return bool(state.count(_WHEAT) or _has_farm_tools(state))


def can_feed_species(state, status, species, *, terrain=None):
    """Read-only evidence for dispatch/wake; actions re-observe crops and parents."""
    if _available_feed(state, species):
        return True
    if species == "chicken":
        return _can_gather_seeds(state)
    return _FEEDS[species][0] == "wheat" and _cached_wheat_feed(state, status, terrain)


def breeding_flock_anchor(state, status, requested, memo, *, max_dist=math.inf, excluded=()):
    """Use the same nearby, uncooled flock target for planning and execution."""
    if (requested not in ("auto", "sheep") or _wheat_equivalent(state) < 2
            or status.get("ready") is not True or status.get("alive") is False):
        return None
    try:
        origin = feet_pos(status)
    except Replan:
        return None
    dim = state.world_scope()[0]
    if dim != "overworld":
        return None
    key, chunk = _landmark_region(state, status, _FLOCK_ROUTE)
    if memo.is_region_blocked(key, chunk):
        return None
    best = None
    cells = memo.biome_or_landmark_positions("|".join(_FLOCK_LANDMARKS), dimension=dim)
    for cell in available_landmark_anchors(memo, cells, dimension=dim):
        if cell in excluded:
            continue
        x, y, z = cell
        dist = math.dist(origin, (x + 0.5, y, z + 0.5))
        if dist <= max_dist and (best is None or dist < best[0]):
            best = dist, cell
    if best is None:
        return None
    if (state.safety_intent or state.is_in_sealed_shelter()
            or not landmark_travel_ready(state, status, night=is_night_shelter_window(status))
            or is_in_known_mine(state, origin)):
        card_hit("C-698", "已有可用羊群地标，但矿井、封口或出行风险阻止导航")
        return None
    return dim, best[1]


def _unpack_breeding_hay(ex, state):
    # This base has no reverse hay recipe in RECIPES. Submit the vanilla
    # inventory craft once (as village supplies does), then check both deltas.
    inv = _fresh_inventory(ex, state)
    wheat, hay = state.count("wheat"), state.count("hay_block")
    if _craft_needs_empty_slot("wheat", inv):
        raise Replan("拆干草块前背包已满，保留材料")
    card_hit("C-698", "拆一块干草为羊或牛准备小麦")
    receipt = ex.craft("wheat", 1, stop_on=_SEED_STOP_ON)
    yield rec("craft", receipt, item="wheat", count=1)
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        raise Replan("拆干草块中断或切换维度")
    _fresh_inventory(ex, state)
    if state.count("wheat") - wheat < 9 or hay - state.count("hay_block") != 1:
        raise Replan("拆干草块后未确认消耗一块干草并获得九份小麦")


def _baby(entity):
    """§3.5 未承诺年龄字段，只接受明确的幼年布尔观测。"""
    return entity.get("baby") is True or entity.get("is_baby") is True


def _scan_breeding_entities(ex, state, query):
    scan = scan_entities(ex, state, query, radius=_ANIMAL_RADIUS)
    if scan.get("ready") is False:
        raise Replan(f"世界实体加载尚未就绪（not_ready），暂无法观察 {query or 'auto'}")
    return scan["entities"]


def _live_parent(entity, allowed):
    health = entity.get("health")
    return (entity.get("type") == "animal" and bare(entity.get("name")) in allowed
            and type(health) in (int, float) and health > 0)


def _animals(ex, state, species):
    return [entity for entity in _scan_breeding_entities(ex, state, species) if _live_parent(entity, {species})]


def _pair_missing(species):
    return _site_missing(f"未观察到可安全接触的同种 {species} 亲本两只",
                         f"reachable_pair:{species}", _ANIMAL_RADIUS, 40, wake="entity_seen")


def _select_animal_pair(ex, state, requested, animals):
    allowed = pair_observation_types(requested)
    parents = (entity for entity in animals if _live_parent(entity, allowed))
    status = state.refresh_status(ex.client, max_age_s=0)
    _require_ready(status)
    paired = _reachable_pairs(ex, status, parents)
    if not paired:
        return None, None, None, ()
    # Treat nearby ripe crops as a feed route before falling back to gathering seeds.
    species = sorted(paired, key=lambda sp: max(math.dist(status["pos"], e["pos"]) for e in paired[sp]))
    crops = None
    for sp in species:
        if food := _available_feed(state, sp):
            if (requested == "auto" and len(paired) > 1
                    and sp != next((s for s in _FEEDS if s in paired and _available_feed(state, s)), None)):
                card_hit("C-698", f"自动选更近的成对 {sp}，不沿固定物种顺序")
            return sp, paired[sp], food, ()
        if _FEEDS[sp][0] == "wheat":
            if crops is None:
                crops = _scan_ripe_wheat(ex, state, _BREED_WHEAT_RADIUS)
            if state.count("wheat") + len(crops) >= 2:
                return sp, paired[sp], "wheat", crops
    if "chicken" in paired and _can_gather_seeds(state):
        return "chicken", paired["chicken"], _WHEAT, ()
    # Keep the actual unfed pair for diagnostics and look for a feedable flock.
    sp = species[0]
    return sp, paired[sp], None, ()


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
    if not _on_ground(status):
        return False
    allowed = pair_observation_types(requested)
    nearby = (e for e in rows if _live_parent(e, allowed) and math.dist(status["pos"], e["pos"]) <= _ANIMAL_RADIUS)
    return any(can_feed_species(state, status, species, terrain=terrain)
               for species in _reachable_pairs(terrain, status, nearby))


def _recheck_pair(ex, state, species, ids, *, requested):
    observed = _animals(ex, state, species)
    by_id = {animal["id"]: animal for animal in observed if not _baby(animal)}
    if not all(entity_id in by_id for entity_id in ids):
        raise _pair_missing(requested)
    first, second = (by_id[entity_id] for entity_id in ids)
    if math.dist(first["pos"], second["pos"]) > 6:
        raise _pair_missing(requested)
    return by_id, observed


def _new_baby(observed, baseline, parents):
    return any(row["id"] not in baseline and _baby(row)
               and all(math.dist(row["pos"], parent["pos"]) <= 6 for parent in parents)
               for row in observed)


def _breeding_safety_blocker(state, status):
    if state.world_scope()[0] != "overworld":
        reason = "只在主世界地表繁殖动物"
    elif is_night_shelter_window(status):
        reason = "夜间避难时段，等天亮再繁殖动物"
    elif state.is_in_sealed_shelter() or is_underground(state):
        reason = "仍在封口避难所或地下矿道，先安全返表"
    elif state.safety_intent or not safe_for_night_work(state, status, clear_dist=8, min_hp=12):
        reason = "先恢复至至少 12 点生命值并确认近场安全，再繁殖动物"
    else:
        return ""
    card_hit("C-938", reason)
    return reason


def _find_breeding_flock(ex, state, requested):
    memo = memo_for(state)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    tried = set()
    query = pair_observation_types(requested)

    def check(status):
        _check_landmark_interruption(ex, state, scope, epoch, lambda: Replan("繁殖地标行程被抢占"))
        _require_ready(status)
        if reason := _breeding_safety_blocker(state, status):
            raise Replan(reason)

    for attempt in range(_FLOCK_MAX_CLUSTERS):
        status = state.snapshot()
        anchor = breeding_flock_anchor(state, status, requested, memo, excluded=tried)
        if anchor is None:
            break
        dim, pos = anchor
        tried.add(pos)
        tried.update(_nearby_landmark_anchors(state, _FLOCK_LANDMARKS, pos, dimension=dim))
        if attempt:
            card_hit("C-1205", f"上一羊群未获可喂双亲，改查第 {attempt + 1} 簇 {pos}")
        card_hit("C-698", "原地无可喂双亲，带小麦饲料前往已知羊群")
        if eye_to_block_dist(status, pos) <= _FLOCK_PRUNE_RADIUS:
            card_hit("C-824", "原地未见可喂双亲，复查八格内羊群锚点")
        try:
            yield from walk_to_landmark_anchor(
                ex, state, status, pos, label=_FLOCK_ROUTE, check_status=check, cool_on_failure=False,
            )
        except (LandmarkRouteBlocked, nav.NavRouteBlocked):
            check(state.snapshot())
        else:
            for scan in range(2):
                check(state.snapshot())
                # The final scan also checks for animals outside the requested species before pruning.
                animals = _scan_breeding_entities(ex, state, ("animal",) if scan else query)
                pair = _select_animal_pair(ex, state, requested, animals)
                current = state.snapshot()
                check(current)
                if pair[2] is not None:
                    return pair
                if not _on_ground(current):
                    break
                distance = eye_to_block_dist(current, pos)
                if distance > _FLOCK_LOCAL_RESCAN_DIST:
                    break
                if scan == 0:
                    if distance > _FLOCK_PRUNE_RADIUS:
                        card_hit("C-1238", f"羊群 {pos} 停靠在八格外、二十格内，继续复扫")
                    yield rec("observe_breeding")
            else:
                if animals:
                    card_hit("C-1238", f"羊群 {pos} 未见可喂双亲但仍有动物，保留地标并试下一簇")
                    continue
                memo.remove_landmarks(_FLOCK_LANDMARKS, pos, dimension=dim, radius=_FLOCK_PRUNE_RADIUS)
                memo.mark_unreachable(pos, dimension=dim, category="landmark",
                                      error_code="empty_flock_anchor", cooldown_s=_EMPTY_FLOCK_COOLDOWN_S)
                card_hit("C-1205", f"羊群 {pos} 连续两次近扫无可喂双亲，清理并冷却 600 秒")
                continue
        memo.mark_unreachable(pos, dimension=dim, category="landmark",
                              error_code="route_blocked", cooldown_s=_ROUTE_COOLDOWN_S)
    if tried:
        raise EnvBlocked("羊群地标附近未观察到可喂的成对亲本",
                         missing_predicate=f"reachable_pair:{requested}",
                         searched_volume=f"最多 {_FLOCK_MAX_CLUSTERS} 簇羊群地标及周围 {_ANIMAL_RADIUS} 格",
                         wake_on="cooldown", retry_after_s=_FLOCK_RETRY_S)
    return None


@register
class BreedAnimal(Skill):
    name = "breed_animal"
    goal = "goal:breed_an_animal"
    description = "用两份匹配饲料繁殖一对可安全接触的动物"
    params = {"animal": Param(str, "动物种类，自动时优先选择有饲料的近场亲本",
                              default="auto", choices=("auto", *_FEEDS))}
    verified = "live"

    @classmethod
    def blocked(cls, state):
        status = state.snapshot()
        if status.get("ready") is False:
            return "世界正在加载区块和实体（ready=false），请稍候"
        if _feeding_route({}, state) or _can_gather_seeds(state) or _cached_wheat_feed(state, status):
            return _breeding_safety_blocker(state, status)
        return "先备两份匹配饲料，或找到成熟小麦"

    @classmethod
    def menu_entry(cls, state) -> tuple[str, dict[str, Param]]:
        if reason := cls.blocked(state):
            return reason, cls.params
        status = state.snapshot()
        valid_choices = ("auto", *(species for species in _FEEDS if can_feed_species(state, status, species)))
        animal = cls.params["animal"]
        if valid_choices == animal.choices:
            return "", cls.params
        card_hit("C-1197", "按可用饲料路线收窄繁殖动物菜单")
        return "", {"animal": replace(animal, choices=valid_choices)}

    def can_start(self, state):
        status = state.snapshot()
        if status.get("ready") is False:
            return False
        requested = self.args["animal"]
        return bool(
            (_feeding_route(self.args, state)
             or (requested in ("auto", "chicken") and _can_gather_seeds(state))
             or (requested in ("auto", "sheep", "cow") and _cached_wheat_feed(state, status)))
            and not _breeding_safety_blocker(state, status)
        )

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        food = _feeding_route(args, state)
        if food == "wheat" and state.count("wheat") < 2:
            return (("hay_block", 1, "consume"),)
        if food is None:
            requested = args.get("animal", "auto")
            food = _WHEAT if requested == "auto" else _FEEDS[requested][0]
        held = min(2, state.count(food))
        return ((food, held, "consume"),) if held else ()

    def run(self, ex, state):
        if _has_progress(ex, _BREED_PROGRESS):
            return
        _fresh_inventory(ex, state)
        requested = self.args["animal"]
        animals = _scan_breeding_entities(ex, state, pair_observation_types(requested))
        species, parents, food, crops = _select_animal_pair(ex, state, requested, animals)
        if food is None and (pair := (yield from _find_breeding_flock(ex, state, requested))) is not None:
            species, parents, food, crops = pair
        if parents is None:
            raise _pair_missing(requested)
        if food is None:
            food = _FEEDS[species][0]
        if state.count(food) < 2:
            if food == "wheat" and state.count("hay_block"):
                yield from _unpack_breeding_hay(ex, state)
            elif food == "wheat" and crops:
                yield from _harvest_mature_wheat(ex, state, candidates=crops)
            elif food == _WHEAT and _can_gather_seeds(state):
                yield from _gather_wheat(ex, state, 2, radius=32, limit=48)
            if state.count(food) < 2:
                card_hit("C-698", f"已确认成对 {species} 但缺饲料，短暂退避")
                raise EnvBlocked(f"附近有成对 {species}，但需要两份 {food}，请先备足饲料",
                                 missing_predicate=f"breeding_feed:{food}", searched_volume="背包与附近农田",
                                 wake_on="cooldown", retry_after_s=_BREED_RETRY_S)
        ids = tuple(parent["id"] for parent in parents)
        baseline = set(ids)
        for remaining, parent_id in zip((2, 1), ids):
            pair, seen = _recheck_pair(ex, state, species, ids, requested=requested)
            baseline.update(row["id"] for row in seen)
            status = state.refresh_status(ex.client, max_age_s=0)
            target = pair[parent_id]["pos"]
            stand = _stand_for(ex, status, target)
            if stand is None:
                raise _pair_missing(requested)
            status = yield from _approach(ex, state, status, stand, target)
            pair, seen = _recheck_pair(ex, state, species, ids, requested=requested)
            baseline.update(row["id"] for row in seen)
            if not _can_reach(status, pair[parent_id]["pos"], ENTITY_EYE_REACH):
                raise _pair_missing(requested)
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
