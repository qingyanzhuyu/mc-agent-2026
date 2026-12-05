"""按原版放置、繁殖判据组织一次有界的农牧操作。"""
from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass, field, replace
from itertools import combinations
from time import monotonic, sleep, time

from ..cardhit import card_hit
from ..runtime import RECENT_MOVE_STALL_S, EnvBlocked, Replan
from . import nav
from .animal_husbandry import (
    ANIMAL_RADIUS as _ANIMAL_RADIUS, FEEDS as _FEEDS, FLOCK_TAGS, baby as _baby,
    BREED_PROGRESS as _BREED_PROGRESS,
    breedable_parent, live_parent as _live_parent,
)
from .base import Param, Skill, failure, rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import state_dim
from .combat_control import check_interrupted, check_preempted, hostile_near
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
    DIG_EYE_REACH, ENTITY_EYE_REACH, block_cell, block_center, can_reach_block, cardinal_neighbors,
    eye_pos, eye_to_block_dist, feet_pos, foot_center, ray_clear_to_point,
)
from .survival import (
    _PASSABLE, _PLANKS, _PLANT_PROGRESS, _above, _approach, _block,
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
_FOOD_WHEAT_FIELD = "food_wheat_field"
_FOOD_WHEAT_FIELD_MAX = 9
_FOOD_WHEAT_CAMP_RADIUS = 16
_FOOD_WHEAT_REVISIT_S = 20 * 60
_FOOD_WHEAT_RETURN_RADIUS = 96
_BREED_WHEAT_RADIUS, _BREED_WHEAT_LIMIT = 24, 16
_BREED_WHEAT_READS = 8
_BREED_RETRY_S = 30.0
_BREED_HAY_RADIUS = 96
_PARENT_CONTACT = 3
_LURE_STEP = 2.5
_LURE_STEPS = 22
_LURE_WAIT_POLLS = 5
_FLOCK_LOCAL_RESCAN_DIST = 8
_FLOCK_WIDE_RESCAN_RADIUS = 48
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


def _planting_stand(ex, status, pos, *, for_food=False, clear=None):
    if _block(ex, _above(pos)) in AIR:
        if (for_food and _on_ground(status) and (clear is None or clear(status["pos"]))
                and can_reach_block(ex, status, pos, reach=4, passable=_PASSABLE)):
            return tuple(status["pos"])
        return _stand_for(ex, status, block_pos=pos, clear=clear)


def _planting_site(ex, state, seed, *, deadline=math.inf, for_food=False, camp=None, exclude=()):
    base = "soul_sand" if seed == "nether_wart" else "farmland"
    types = (base,) if seed == "nether_wart" else (base, *_TILLABLE)
    scan = scan_blocks(ex, state, types, radius=_BLOCK_RADIUS, limit=48 if camp is not None else _BLOCK_LIMIT)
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
        if _above(pos) in exclude or (camp is not None and not _camp_wheat_cell(camp, _above(pos))):
            continue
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


def _plant_crop(ex, state, seed, *, site=None, deadline=math.inf, check_stance=None, camp=None,
                irrigated=False, exclude=()):
    """Select/till a site and verify one seed debit and a new crop."""
    if monotonic() >= deadline:
        return False
    if site is None:
        site = _planting_site(ex, state, seed, deadline=deadline, for_food=check_stance is not None,
                              camp=camp, exclude=exclude)
        if site is None:
            return False
    base, pos, stand, status = site
    if check_stance is not None:
        status = check_stance(status)
    hoe = None
    if base == "farmland" and _block(ex, pos) in _TILLABLE:
        hoe = _held_hoe(state)
        if hoe is None:
            if irrigated or monotonic() >= deadline or (check_stance is not None and not _has_farm_tools(state)):
                return False
            yield from _craft_wooden_hoe(ex, state)
            if check_stance is not None:
                check_stance(state.refresh_status(ex.client, max_age_s=0))
            if monotonic() >= deadline:
                return False
            hoe = "wooden_hoe"
            site = _planting_site(ex, state, seed, deadline=deadline, for_food=check_stance is not None,
                                  camp=camp, exclude=exclude)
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
    water_cells = cardinal_neighbors(pos) if irrigated else ()
    terrain = SkillTerrain(ex, (pos, crop_pos, *water_cells), fresh=check_stance is not None)
    if irrigated and not any(terrain.name(cell) == "water" for cell in water_cells):
        return False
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
        terrain = SkillTerrain(ex, (pos, crop_pos, *water_cells), fresh=check_stance is not None)
        if terrain.name(pos) != base or terrain.name(crop_pos) not in AIR:
            raise Replan(f"耕作回执后未观察到可播种的 {base}")
        if irrigated and not any(terrain.name(cell) == "water" for cell in water_cells):
            return False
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
                         need=None, max_distance=16, limit=_FOOD_WHEAT_BATCH, clear=None):
    """Recheck the crop at the action boundary, not just in the scan."""
    epoch = ex._preempt_epoch
    harvested = []
    attempts = 0
    for pos in candidates:
        if attempts >= limit or monotonic() >= deadline:
            break
        if need is not None and state.count("wheat") >= need:
            break
        if not _ripe_food_wheat(observe_block(ex, pos, force=True)):
            continue
        if not _can_fast_dig(ex, status, pos):
            stand = _stand_for(ex, status, reach=FAST_DIG_REACH, block_pos=pos,
                               max_distance=max_distance, clear=clear)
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


def _replant_harvested_wheat(ex, state, soils, check_stance, *, deadline=math.inf, clear=None):
    planted = False
    for soil in soils:
        if monotonic() >= deadline or not state.count(_WHEAT):
            break
        status = check_stance(state.refresh_status(ex.client, max_age_s=0))
        if _block(ex, soil) != "farmland" or (stand := _planting_stand(
                ex, status, soil, for_food=True, clear=clear)) is None:
            continue
        planted |= (yield from _plant_crop(ex, state, _WHEAT, site=("farmland", soil, stand, status),
                                           deadline=deadline, check_stance=check_stance,
                                           irrigated=clear is not None))
    return planted


def _camp_wheat_cell(camp, cell):
    distance = math.hypot(camp[0] - cell[0], camp[2] - cell[2])
    return 3 <= distance <= 10 and abs(camp[1] - cell[1]) <= 2


def _food_wheat_near(camp, pos):
    return abs(camp[1] - pos[1]) <= 4 and math.dist(camp, pos) <= _FOOD_WHEAT_CAMP_RADIUS


def _food_wheat_cell(camp, cell):
    return (math.hypot(camp[0] - cell[0], camp[2] - cell[2]) >= 3
            and abs(camp[1] - cell[1]) <= 2 and math.dist(camp, cell) <= _FOOD_WHEAT_CAMP_RADIUS)


def food_wheat_camp(state, status):
    """Return the actual nearby Overworld camp anchor, without observations or mutations."""
    if bare(status.get("dimension") or "overworld") != "overworld" or not _on_ground(status):
        return None
    camp = memo_for(state).get_camp(dimension="overworld")
    try:
        pos = feet_pos(status)
    except Replan:
        return None
    if camp is not None and _food_wheat_near(camp["pos"], pos):
        return tuple(camp["pos"])
    return None


def _wheat_field_cells(meta):
    # JSON restores tuples as lists. Do not act on malformed checkpoint metadata.
    cells = meta.get("cells")
    if not isinstance(cells, (list, tuple)):
        return ()
    return tuple(tuple(cell) for cell in cells[:_FOOD_WHEAT_FIELD_MAX]
                 if isinstance(cell, (list, tuple)) and len(cell) == 3 and all(type(v) is int for v in cell))


def _wheat_field(memo, camp):
    for anchor, meta in memo.landmark_entries(_FOOD_WHEAT_FIELD):
        if meta.get("camp") in (camp, list(camp)):
            cells = tuple(cell for cell in _wheat_field_cells(meta) if _food_wheat_cell(camp, cell))
            return anchor, cells, meta.get("revisit_at")
    return None, (), None


def _wheat_revisit_due(revisit_at):
    return type(revisit_at) in (int, float) and 0 < revisit_at <= time()


def food_wheat_due(state, status) -> bool:
    """Read-only dispatch evidence for a due field in the current safe camp area."""
    camp = food_wheat_camp(state, status)
    if camp is None or hostile_near(status) or (state.safety_intent or {}).get("severity") == "urgent":
        return False
    _, cells, revisit_at = _wheat_field(memo_for(state), camp)
    return _wheat_revisit_due(revisit_at) and any(
        math.dist(status["pos"], cell) <= _FOOD_WHEAT_CAMP_RADIUS for cell in cells
    )


def food_wheat_return_anchor(state, status):
    """Offer a due field's camp as a bounded return trip, using memo only."""
    if (bare(status.get("dimension") or "overworld") != "overworld" or not _on_ground(status)
            or not status.get("pos") or hostile_near(status)):
        return None
    memo = memo_for(state)
    if (camp := memo.get_camp(dimension="overworld")) is None:
        return None
    anchor = tuple(camp["pos"])
    if math.dist(status["pos"], anchor) > _FOOD_WHEAT_RETURN_RADIUS:
        return None
    _, cells, revisit_at = _wheat_field(memo, anchor)
    return anchor if cells and _wheat_revisit_due(revisit_at) else None


def _record_wheat_field(memo, anchor, camp, cells, revisit_at):
    # One landmark retains the exact crop cells despite the memo's 8-block merge.
    # A wall-clock deadline survives a process restart via the usual memo checkpoint.
    memo.record_landmark(_FOOD_WHEAT_FIELD, anchor, meta={
        "camp": camp, "cells": tuple(cells), "revisit_at": revisit_at,
    })
    memo.checkpoint_revision += 1  # A metadata-only update also needs a checkpoint.


def _record_food_wheat_gain(ex, state, attempts, before):
    if attempts:
        _fresh_inventory(ex, state)
        if (gained := state.count("wheat") - before) > 0:
            yield rec("verify_harvest", item="wheat", gained=gained)


def _camp_wheat_soils(ex, state, status, camp):
    # Start from observed water instead of burning the scan limit on ordinary dry soil.
    scan = scan_blocks(ex, state, "water", radius=_FOOD_WHEAT_CAMP_RADIUS, limit=32, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法查找营地麦田水源")
    soils = {soil for row in scan["blocks"] if row["name"] == "water"
             for soil in cardinal_neighbors(row["pos"]) if _food_wheat_cell(camp, _above(soil))}
    return sorted(soils, key=lambda soil: (math.dist(status["pos"], soil), soil))


def _farm_camp_wheat(ex, state, status, check_stance, camp, deadline):
    if (bare(status.get("dimension") or "overworld") != "overworld" or not status.get("pos")
            or not _food_wheat_near(camp, status["pos"])):
        return False, False
    memo = memo_for(state)
    anchor, cells, revisit_at = _wheat_field(memo, camp)
    within_camp = lambda pos: _food_wheat_near(camp, pos)
    wheat_guard = check_stance

    def check_stance(current):
        current = wheat_guard(current)
        if not within_camp(current["pos"]):
            raise SeedWorkInterrupted("营地麦田作业已离开营地范围")
        return current

    planted = False
    field_seen = bool(cells)
    if _wheat_revisit_due(revisit_at):
        near = [cell for cell in cells
                if math.dist(status["pos"], cell) <= _FOOD_WHEAT_CAMP_RADIUS]
        if near:
            status = check_stance(status)
            field_seen = False
            ripe = []
            for cell in near:
                if monotonic() >= deadline:
                    return False, field_seen
                block = observe_block(ex, cell, force=True)
                field_seen |= bare(block.get("name")) == "wheat"
                if _ripe_food_wheat(block):
                    ripe.append(cell)
            before = state.count("wheat")
            harvested, attempts = yield from _harvest_wheat_crops(
                ex, state, ripe, status, check_stance, deadline=deadline, limit=_FOOD_WHEAT_FIELD_MAX,
                clear=within_camp,
            )
            yield from _record_food_wheat_gain(ex, state, attempts, before)
            planted = yield from _replant_harvested_wheat(
                ex, state, harvested, check_stance, deadline=deadline, clear=within_camp,
            )
            if harvested:
                card_hit("C-1586", "复访已记营地麦田并收割确认成熟的小麦")
            if monotonic() < deadline:
                revisit_at = time() + _FOOD_WHEAT_REVISIT_S
                _record_wheat_field(memo, anchor, camp, cells, revisit_at)

    if (len(cells) >= _FOOD_WHEAT_FIELD_MAX or not state.count(_WHEAT) or not _has_farm_tools(state)
            or monotonic() >= deadline):
        return planted, field_seen

    soils = _camp_wheat_soils(ex, state, state.snapshot(), camp)
    status = check_stance(state.snapshot())
    terrain = SkillTerrain(ex, soils)
    occupied = set(cells)
    other_fields = [pos for pos in memo.landmarks(_FOOD_WHEAT_FIELD) if pos != anchor]
    for soil in soils:
        if len(occupied) >= _FOOD_WHEAT_FIELD_MAX or not state.count(_WHEAT) or monotonic() >= deadline:
            break
        crop = _above(soil)
        if (crop in occupied or (anchor is None and any(math.dist(crop, p) <= 8 for p in other_fields))
                or terrain.name(soil) not in ("farmland", *_TILLABLE)):
            continue
        clear = lambda pos: within_camp(pos) and not overlaps_player_aabb(pos, crop)
        if (stand := _planting_stand(ex, status, soil, for_food=True, clear=clear)) is None:
            continue
        if not _held_hoe(state):
            yield from _craft_wooden_hoe(ex, state)
            status = check_stance(state.refresh_status(ex.client, max_age_s=0))
            if (stand := _planting_stand(ex, status, soil, for_food=True, clear=clear)) is None:
                continue
        if (yield from _plant_crop(ex, state, _WHEAT, site=("farmland", soil, stand, status),
                                   deadline=deadline, check_stance=check_stance, irrigated=True)):
            planted = True
            if anchor is None:
                anchor, revisit_at = crop, time() + _FOOD_WHEAT_REVISIT_S
            cells += (crop,)
            occupied.add(crop)
            _record_wheat_field(memo, anchor, camp, cells, revisit_at)
            card_hit("C-1343", "原 C-1316：确认营地外缘一格新麦芽和种子扣减")
            card_hit("C-1586", "确认水边耕地的麦芽及种子扣减，记录田块和复访时间")
        status = check_stance(state.snapshot())
    return planted, field_seen


def farm_food_wheat(ex, state, *, deadline: float, camp=None) -> Generator[dict, None, tuple[bool, bool]]:
    """Tend an irrigated camp plot or forage local wheat; return (planted_seed, observed_field)."""
    if monotonic() >= deadline:
        return False, False
    status = state.refresh_status(ex.client, max_age_s=0)
    _require_ready(status)
    check_stance = _wheat_work_guard(ex, state, status)
    state.refresh_inventory(ex.client)
    if monotonic() >= deadline:
        return False, False
    if camp is not None:
        return (yield from _farm_camp_wheat(ex, state, status, check_stance, block_cell(camp), deadline))
    before = state.count("wheat")
    fields = memo_for(state).landmark_entries(_FOOD_WHEAT_FIELD, dimension=state_dim(state))
    marked = {cell for _, meta in fields for cell in _wheat_field_cells(meta)}
    # Once reserved, these crops are revisited by coordinate, never by the generic wheat search.
    scan = scan_blocks(ex, state, ("wheat",), radius=_BLOCK_RADIUS, limit=_BLOCK_LIMIT,
                       mature=True if marked else None, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描成熟小麦")
    if not scan["blocks"] and not state.count(_WHEAT):
        return False, False
    status = check_stance(state.snapshot())
    candidates = {tuple(row["pos"]): None for row in scan["blocks"]
                  if row["name"] == "wheat" and tuple(row["pos"]) not in marked}
    harvested, attempts = yield from _harvest_wheat_crops(
        ex, state, candidates, status, check_stance, deadline=deadline,
    )

    yield from _record_food_wheat_gain(ex, state, attempts, before)

    planted = yield from _replant_harvested_wheat(ex, state, harvested, check_stance, deadline=deadline)
    if planted or not state.count(_WHEAT) or monotonic() >= deadline:
        return planted, bool(candidates)
    for _ in range(_FOOD_WHEAT_BATCH - len(candidates) + len(harvested)):
        if not state.count(_WHEAT) or monotonic() >= deadline:
            break
        try:
            if not (yield from _plant_crop(ex, state, _WHEAT, deadline=deadline,
                                           check_stance=check_stance, exclude=marked)):
                break
        except EnvBlocked as exc:
            if exc.missing_predicate != "reachable_planting_site:farmland" or exc.wake_on != "site_seen":
                raise
            check_stance(state.snapshot())
            break  # Includes an occupied/immature field with no suitable free soil.
        planted = True
    return planted, bool(candidates)


def _camp_anchor(state):
    """营地锚点；C-1515 小田只在营地外缘 3~10 格内选地。"""
    camp = memo_for(state).get_camp(dimension="overworld")
    if not isinstance(camp, dict) or not camp.get("pos"):
        return None
    try:
        return block_cell(camp["pos"])
    except Replan:
        return None


@register
class PlantSeed(Skill):
    name = "plant_seed"
    goal = "goal:plant_seed"
    description = "选可达地块并种下符合进度判据的种子"
    params = {
        "camp_field": Param(bool, "只种在营地水源旁的小田", default=False, internal=True),
    }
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
        camp = None
        if self.args.get("camp_field"):
            camp = _camp_anchor(state)
            if camp is None:
                raise Replan("营地台账未记录，无法定位营地小田")
            card_hit("C-1515", "按营地台账在营地外缘小田播种")
        yield from _plant_crop(ex, state, seed, camp=camp)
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


def _can_gather_seeds(state, status):
    if state.count(_WHEAT) or _has_farm_tools(state):
        return True
    return _on_ground(status) and bool(voxel_cache_for(state).observed_positions(
        _GRASS, dimension=state_dim(state), origin=status["pos"], radius=_GRASS_RADIUS, after=0,
    ))


def _hay_sources(state, status, memo):
    if not _on_ground(status) or not status.get("pos") or state_dim(state) != "overworld":
        return (), ()
    origin = feet_pos(status)

    def available(cell):
        return math.dist(origin, foot_center(cell)) <= _BREED_HAY_RADIUS and not memo.is_blocked(
            cell, dimension="overworld", category="breeding_hay",
        )

    exact = {entry.pos for entry in memo.query("structure", dimension="overworld")
             if entry.block == "hay_block" and entry.status not in ("depleted", "protected") and available(entry.pos)}
    villages = [cell for cell in memo.landmarks("village", dimension="overworld")
                if cell not in exact and available(cell)]
    return (sorted(exact, key=lambda p: eye_to_block_dist(status, p)),
            sorted(villages, key=lambda p: eye_to_block_dist(status, p)))


def local_breeding_supply_radius(state, species):
    """Shortcuts funded by carried hay or one seed, not by distant forage leads."""
    if species in ("cow", "sheep") and state.count("wheat") < 2 and state.count("hay_block"):
        return 16
    if species == "chicken" and state.count(_WHEAT) == 1:
        return 12
    return 0


def can_feed_species(state, status, species, *, terrain=None):
    """Read-only evidence for dispatch/wake; actions re-observe crops and parents."""
    if _available_feed(state, species):
        return True
    if species == "chicken":
        return _can_gather_seeds(state, status)
    return _FEEDS[species][0] == "wheat" and (
        _cached_wheat_feed(state, status, terrain) or any(_hay_sources(state, status, memo_for(state)))
    )


def breeding_flock_anchor(state, status, requested, memo, *, max_dist=math.inf, excluded=(), carried_feed_only=False):
    """Use the same available, feedable flock target for planning and execution."""
    anchor = _breeding_flock(
        state, status, requested, memo, max_dist=max_dist, excluded=excluded, carried_feed_only=carried_feed_only,
    )
    return anchor[:2] if anchor else None


def _flock_kinds(species):
    return FLOCK_TAGS[species], species


def _breeding_flock(state, status, requested, memo, *, max_dist=math.inf, excluded=(), carried_feed_only=False):
    if status.get("ready") is not True or status.get("alive") is False:
        return None
    try:
        origin = feet_pos(status)
    except Replan:
        return None
    dim = state.world_scope()[0]
    if dim != "overworld":
        return None
    best = None
    for species in pair_observation_types(requested):
        cells = tuple(cell for kind in _flock_kinds(species) for cell in memo.landmarks(kind, dimension=dim))
        if not cells:
            continue
        food = _available_feed(state, species)
        if not food and (carried_feed_only or not can_feed_species(state, status, species)):
            continue
        label = ",".join(_flock_kinds(species))
        key, chunk = _landmark_region(state, status, label)
        if memo.is_region_blocked(key, chunk):
            continue
        rank = 0 if species == "chicken" and food else 1 if food else 2
        for cell in available_landmark_anchors(memo, cells, dimension=dim):
            if cell in excluded or (species, cell) in excluded:
                continue
            distance = math.dist(origin, foot_center(cell))
            score = rank, distance
            if distance <= max_dist and (best is None or score < best[0]):
                best = score, cell, species
    if best is None:
        return None
    if (state.safety_intent or state.is_in_sealed_shelter()
            or is_night_shelter_window(status) or not landmark_travel_ready(state, status, night=False)
            or is_in_known_mine(state, origin)):
        card_hit("C-698", "已有可用畜群地标，但矿井、封口或出行风险阻止导航")
        return None
    return dim, best[1], best[2]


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


def _scan_live_animals(ex, state, query, allowed, *, radius=_ANIMAL_RADIUS):
    scan = scan_entities(ex, state, query, radius=radius)
    if scan.get("ready") is False:
        raise Replan(f"世界实体加载尚未就绪（not_ready），暂无法观察 {query or 'auto'}")
    return [entity for entity in scan["entities"] if _live_parent(entity, allowed)]


def _animals(ex, state, species, *, radius=_ANIMAL_RADIUS):
    return _scan_live_animals(ex, state, species, {species}, radius=radius)


def _pair_missing(species):
    return _site_missing(f"没找到成对亲本：32 格内未观察到同种 {species} 的两只成年动物",
                         f"reachable_pair:{species}", _ANIMAL_RADIUS, 40, wake="entity_seen")


def _scan_animal_pairs(ex, state, requested, *, radius=_ANIMAL_RADIUS):
    allowed = pair_observation_types(requested)
    animals = _scan_live_animals(ex, state, allowed, allowed, radius=radius)
    return _select_animal_pair(ex, state, animals, radius=radius)


def _select_animal_pair(ex, state, animals, *, radius=_ANIMAL_RADIUS):
    status = state.refresh_status(ex.client, max_age_s=0)
    _require_ready(status)
    paired = _reachable_pairs(status, animals, radius=radius)
    if not paired:
        return None, None, None, ()
    if "chicken" in paired and (food := _available_feed(state, "chicken")):
        if len(paired) > 1:
            card_hit("C-1251", "有种子时优先繁殖鸡，而不是其他同场成对动物")
        return "chicken", paired["chicken"], food, ()
    species = sorted(paired, key=lambda sp: max(math.dist(status["pos"], e["pos"]) for e in paired[sp]))
    for sp in species:
        if food := _available_feed(state, sp):
            return sp, paired[sp], food, ()
    if "chicken" in paired and (local_radius := local_breeding_supply_radius(state, "chicken")):
        origin = feet_pos(status)
        if all(math.dist(origin, parent["pos"]) <= local_radius for parent in paired["chicken"]):
            return "chicken", paired["chicken"], _WHEAT, ()
    crops = None
    for sp in species:
        if _FEEDS[sp][0] == "wheat":
            if crops is None:
                crops = _scan_ripe_wheat(ex, state, _BREED_WHEAT_RADIUS)
            if state.count("wheat") + len(crops) >= 2:
                return sp, paired[sp], "wheat", crops
            if any(_hay_sources(state, status, memo_for(state))):
                return sp, paired[sp], "wheat", ()
    if "chicken" in paired and _can_gather_seeds(state, status):
        return "chicken", paired["chicken"], _WHEAT, ()
    # Keep the actual unfed pair for diagnostics while looking for another flock.
    sp = species[0]
    return sp, paired[sp], None, ()


def _reachable_pairs(status, animals, *, radius=_ANIMAL_RADIUS):
    by_species: dict[str, dict[int, dict]] = {}
    origin = feet_pos(status)
    for entity in animals:
        if breedable_parent(entity) and math.dist(origin, entity["pos"]) <= radius:
            by_species.setdefault(bare(entity.get("name")), {})[entity["id"]] = entity
    return {
        sp: min(combinations(group.values(), 2), key=lambda p: math.dist(p[0]["pos"], p[1]["pos"]))
        for sp, group in by_species.items() if len(group) >= 2
    }


def pair_observation_types(requested):
    return tuple(_FEEDS) if requested == "auto" else (requested,)


def animal_pair_seen(terrain, state, status, rows, requested):
    if not _on_ground(status):
        return False
    allowed = pair_observation_types(requested)
    nearby = (e for e in rows if _live_parent(e, allowed) and math.dist(status["pos"], e["pos"]) <= _ANIMAL_RADIUS)
    return any(can_feed_species(state, status, species, terrain=terrain)
               for species in _reachable_pairs(status, nearby))


def _recheck_pair(ex, state, species, ids, *, radius=_ANIMAL_RADIUS):
    observed = _animals(ex, state, species, radius=radius)
    by_id = {animal["id"]: animal for animal in observed if animal["id"] in ids and not _baby(animal)}
    if not all(entity_id in by_id for entity_id in ids):
        raise _lure_missing(species)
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


def _breeding_guard(ex, state):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hp, hurt_at = state.hp, state.last_hurt_at

    def check(status):
        _check_landmark_interruption(ex, state, scope, epoch, lambda: Replan("繁殖作业被抢占"))
        _require_ready(status)
        if state.hp < hp or state.last_hurt_at > hurt_at:
            raise Replan("繁殖作业期间受击，交回安全层")
        if reason := _breeding_safety_blocker(state, status):
            raise Replan(reason)

    return check


def _flock_scan_covers(origin, anchor, radius):
    return math.dist(origin, foot_center(anchor)) <= radius - _FLOCK_LOCAL_RESCAN_DIST


def _find_breeding_flock(ex, state, requested, check, unfed_pair):
    memo = memo_for(state)
    tried = set()
    allowed = pair_observation_types(requested)
    for attempt in range(_FLOCK_MAX_CLUSTERS):
        status = state.snapshot()
        anchor = _breeding_flock(state, status, requested, memo, excluded=tried)
        if anchor is None:
            break
        dim, pos, species = anchor
        kinds = _flock_kinds(species)
        cluster = {pos, *_nearby_landmark_anchors(state, kinds, pos, dimension=dim)}
        tried.update((species, cell) for cell in cluster)
        if attempt:
            card_hit("C-1251", f"前一畜群未找到可喂亲本，改查第 {attempt + 1} 簇 {species}")
        if species != "sheep":
            card_hit("C-1251", f"前往已登记的 {species} 群复扫亲本")
        else:
            card_hit("C-698", "原地无可喂双亲，前往已知羊群")
            if eye_to_block_dist(status, pos) <= _FLOCK_LOCAL_RESCAN_DIST:
                card_hit("C-824", "原地未见可喂双亲，复查八格内羊群锚点")
        arrived = True
        try:
            yield from walk_to_landmark_anchor(
                ex, state, status, pos, label=",".join(kinds), check_status=check, cool_on_failure=False,
            )
        except (LandmarkRouteBlocked, nav.NavRouteBlocked):
            arrived = False
        current = state.snapshot()
        check(current)
        near = _on_ground(current) and _flock_scan_covers(feet_pos(current), pos, _ANIMAL_RADIUS)
        if arrived or near:
            animals = _scan_live_animals(ex, state, allowed, allowed)
            pair = _select_animal_pair(ex, state, animals)
            current = state.snapshot()
            check(current)
            if pair[2] is not None:
                return pair
            if pair[1] is not None:
                unfed_pair = pair
            if _on_ground(current) and _flock_scan_covers(origin := feet_pos(current), pos, _ANIMAL_RADIUS):
                single_parent = len({
                    e["id"] for e in animals if bare(e.get("name")) == species and breedable_parent(e)
                    and math.dist(origin, e["pos"]) <= _ANIMAL_RADIUS
                }) == 1
                yield rec("observe_breeding")
                radius = _FLOCK_WIDE_RESCAN_RADIUS if single_parent else _ANIMAL_RADIUS
                if single_parent:
                    card_hit("C-1295", f"{species} 群仅见一只可繁殖成体，扩大至四十八格复扫")
                pair = _scan_animal_pairs(ex, state, requested, radius=radius)
                check(state.snapshot())
                if pair[2] is not None:
                    return pair
                if pair[1] is not None:
                    unfed_pair = pair
                # Only retire sightings whose neighborhood was actually covered by an uncapped scan.
                types = frozenset(allowed)
                observed = next((scan for scan in state.recent_entity_observations(after=0) if scan.types == types), None)
                empty = (observed is not None and len(observed.rows) < 40
                         and _flock_scan_covers(observed.origin, pos, observed.radius)
                         and not any(_live_parent(e, (species,))
                                     and math.dist(e["pos"], foot_center(pos)) <= _FLOCK_LOCAL_RESCAN_DIST
                                     for e in observed.rows))
                if empty:
                    memo.remove_landmarks(kinds, pos, dimension=dim, radius=_FLOCK_LOCAL_RESCAN_DIST)
                for cell in cluster:
                    memo.mark_unreachable(cell, dimension=dim, category="landmark",
                                          error_code="empty_flock_anchor", cooldown_s=_EMPTY_FLOCK_COOLDOWN_S)
                card_hit("C-1251", f"{species} 群两次近扫未获可喂双亲，冷却同簇地标")
                continue
        for cell in cluster:
            memo.mark_unreachable(cell, dimension=dim, category="landmark",
                                  error_code="route_blocked", cooldown_s=_ROUTE_COOLDOWN_S)
    if tried and unfed_pair is None:
        raise EnvBlocked("没找到成对亲本：已知畜群无可喂双亲或路线受阻",
                         missing_predicate=f"reachable_pair:{requested}",
                         searched_volume=(f"最多 {_FLOCK_MAX_CLUSTERS} 簇地标及周围 {_ANIMAL_RADIUS} 格"
                                          f"（仅见单亲本时复扫至 {_FLOCK_WIDE_RESCAN_RADIUS} 格）"),
                         wake_on="cooldown", retry_after_s=_FLOCK_RETRY_S)
    return unfed_pair


def _feed_missing(species, food):
    return EnvBlocked(f"缺饲料：附近有成对 {species}，但需要两份 {food}",
                      missing_predicate=f"breeding_feed:{food}", searched_volume="背包、附近农田和已知村庄干草",
                      wake_on="cooldown", retry_after_s=_BREED_RETRY_S)


def _lure_missing(species):
    return EnvBlocked(f"引不过来：没能把两只 {species} 引到同一处安全喂食站位",
                      missing_predicate=f"breeding_lure:{species}", searched_volume="已观察亲本及安全跟随路线",
                      wake_on="cooldown", retry_after_s=_BREED_RETRY_S)


def _take_breeding_hay(ex, state, pos, status, check):
    stand = _stand_for(ex, status, reach=DIG_EYE_REACH, block_pos=pos)
    if stand is None:
        return False
    try:
        if tuple(status["pos"]) != stand:
            status = yield from move_local(ex, state, stand, rng=0.5, retries=0, stop_on=_SEED_STOP_ON,
                                           check_start=check)
    except LocalMoveMiss:
        return False
    check(status)
    if (not _on_ground(status) or pos in _support_cells(status["pos"])
            or not can_reach_block(ex, status, pos, reach=DIG_EYE_REACH, passable=_PASSABLE, reject_waterlogged=True)):
        return False
    if bare(observe_block(ex, pos, force=True).get("name")) != "hay_block":
        memo_for(state).forget_seen("structure", pos)
        return False
    before = state.count("hay_block")
    card_hit("C-1251", "背包小麦不足，收取已复核的干草块用于繁殖")
    if not (yield from _dig_seed_source(ex, state, pos, collect=True)):
        return False
    check(state.refresh_status(ex.client, max_age_s=0))
    _fresh_inventory(ex, state)
    memo_for(state).forget_seen("structure", pos)
    return state.count("hay_block") > before


def _gather_breeding_hay(ex, state, check):
    memo = memo_for(state)
    exact, villages = _hay_sources(state, state.snapshot(), memo)
    tried = set()
    for anchors, rescan in ((exact[:3], False), (villages[:2], True)):
        for anchor in anchors:
            status = state.refresh_status(ex.client, max_age_s=0)
            check(status)
            if eye_to_block_dist(status, anchor) > 14:
                try:
                    yield from walk_to_landmark_anchor(
                        ex, state, status, anchor, label="village", check_status=check, cool_on_failure=False,
                    )
                except (LandmarkRouteBlocked, nav.NavRouteBlocked):
                    memo.mark_unreachable(anchor, category="breeding_hay", cooldown_s=_ROUTE_COOLDOWN_S)
                    continue
                status = state.refresh_status(ex.client, max_age_s=0)
                check(status)
            if rescan:
                scan = scan_blocks(ex, state, "hay_block", radius=16, limit=8, verify=False)
                if not scan["ready"]:
                    raise Replan("世界未就绪，暂无法复扫村庄干草块")
                cells = sorted((tuple(row["pos"]) for row in scan["blocks"]),
                               key=lambda p: eye_to_block_dist(status, p))[:3]
            else:
                cells = (anchor,)
            for cell in cells:
                if cell in tried:
                    continue
                tried.add(cell)
                if (yield from _take_breeding_hay(ex, state, cell, state.snapshot(), check)):
                    return True
            memo.mark_unreachable(anchor, category="breeding_hay", cooldown_s=_ROUTE_COOLDOWN_S)
    return False


def _parents_together(pair):
    first, second = pair
    return math.dist(first["pos"], second["pos"]) <= _PARENT_CONTACT


def _visible_parent(ex, status, point):
    aim = (point[0], point[1] + 0.5, point[2])
    return ray_clear_to_point(ex, eye_pos(status), aim, passable=_PASSABLE, reject_waterlogged=True)


def _lure_pair(ex, state, species, ids, food, check, *, radius=_ANIMAL_RADIUS, deadline=math.inf):
    status = state.refresh_status(ex.client, max_age_s=0)
    check(status)
    card_hit("C-1251", f"两只 {species} 仍相隔超过三格，装备 {food} 引第二只靠拢")
    equipped = ex.equip(food, "hand", stop_on=_SEED_STOP_ON)
    yield rec("equip", equipped, item=food)
    check_interrupted(equipped)
    deadline = min(deadline, monotonic() + 30)
    polls = 0
    engaged = False
    for _ in range(_LURE_STEPS):
        if monotonic() >= deadline:
            break
        pair, _ = _recheck_pair(ex, state, species, ids, radius=2 * radius + 4)
        status = state.refresh_status(ex.client, max_age_s=0)
        check(status)
        first, second = (pair[parent_id]["pos"] for parent_id in ids)
        if _parents_together(pair.values()):
            return
        here = feet_pos(status)
        if not engaged:
            stand = _stand_for(ex, status, second, reach=ENTITY_EYE_REACH, max_distance=radius + 2,
                               clear=lambda pos: _visible_parent(ex, {**status, "pos": pos}, second))
            if stand is None:
                break
            engaged = True
            limit = radius + 2
        elif math.dist(here, second) <= 4.5:
            # Aim just past the first parent; followers stop a few blocks from the player.
            gap = math.hypot(first[0] - second[0], first[2] - second[2])
            meet = ((first[0] + (first[0] - second[0]) / gap, first[1],
                     first[2] + (first[2] - second[2]) / gap) if gap else first)
            distance = math.dist(here, meet)
            if distance <= 0.75:
                if polls >= _LURE_WAIT_POLLS:
                    break
                polls += 1
                yield rec("observe_breeding", entity_id=ids[1])
                sleep(0.25)
                continue
            step = min(1, _LURE_STEP / distance)
            waypoint = tuple(a + (b - a) * step for a, b in zip(here, meet))
            stand = _stand_for(ex, status, waypoint, max_distance=4,
                               clear=lambda pos: math.dist(here, pos) >= 0.75 and math.dist(waypoint, pos) <= 1.5
                               and math.dist(pos, meet) < distance)
            if stand is None:
                break
            limit = 4
        else:
            if polls >= _LURE_WAIT_POLLS:
                break
            polls += 1
            yield rec("observe_breeding", entity_id=ids[1])
            sleep(0.25)
            continue
        polls = 0
        if math.dist(here, stand) > 0.25:
            try:
                yield from move_local(ex, state, stand, max_distance=limit, rng=0.5, retries=0,
                                      stop_on=_SEED_STOP_ON, check_start=check)
            except LocalMoveMiss:
                break
    raise _lure_missing(species)


def _feed_pair(ex, state, species, parents, food, check, *, radius, deadline=math.inf,
               verify_advancement=False):
    ids = tuple(parent["id"] for parent in parents)
    if not _parents_together(parents):
        yield from _lure_pair(ex, state, species, ids, food, check, radius=radius, deadline=deadline)
    baseline = set(ids)
    for remaining, parent_id in zip((2, 1), ids):
        if monotonic() >= deadline:
            return False
        pair, seen = _recheck_pair(ex, state, species, ids, radius=radius)
        baseline.update(row["id"] for row in seen)
        status = state.snapshot()
        check(status)
        target = pair[parent_id]["pos"]
        here = feet_pos(status)
        stand = _stand_for(ex, status, target, reach=ENTITY_EYE_REACH, max_distance=radius + 2,
                           clear=lambda pos: _visible_parent(ex, {**status, "pos": pos}, target))
        if stand is None:
            raise _lure_missing(species)
        if stand != here:
            if math.dist(stand, here) > 16:
                card_hit("C-1251", "已在同处的双亲距玩家超过十六格，走到安全喂食位置")
            try:
                yield from move_local(ex, state, stand, max_distance=radius + 2, rng=0.5,
                                      stop_on=_SEED_STOP_ON, check_start=check, retries=0,
                                      avoid_recent_stalls=True)
            except LocalMoveMiss as exc:
                raise _lure_missing(species) from exc
        pair, seen = _recheck_pair(ex, state, species, ids, radius=radius)
        baseline.update(row["id"] for row in seen)
        status = state.snapshot()
        check(status)
        target = pair[parent_id]["pos"]
        if (not _grounded(ex, status) or not _parents_together(pair.values())
                or not _can_reach(status, target, ENTITY_EYE_REACH) or not _visible_parent(ex, status, target)):
            raise _lure_missing(species)
        _fresh_inventory(ex, state)
        if monotonic() >= deadline:
            return False
        before = state.count(food)
        if before < remaining:
            raise _feed_missing(species, food)
        evidence = yield from use_item_on(ex, state, parent_id, food, stop_on=_SEED_STOP_ON)
        check_interrupted(evidence["receipt"])
        check(evidence["after"]["status"])
        if before - state.count(food) != 1:
            raise Replan(f"喂食后未确认本次仅消耗一份 {food}")
    for poll in range(3):
        if poll:
            # Vanilla can take about 60 ticks after feeding to spawn the offspring.
            if monotonic() + 1.6 >= deadline:
                return False
            sleep(1.6)
            check(state.refresh_status(ex.client, max_age_s=0))
        if verify_advancement and _has_progress(ex, _BREED_PROGRESS):
            state.completed_advancements.add(_BREED_PROGRESS)
            yield rec("verify_breeding", {"advancement_confirmed": True})
            return True
        if _new_baby(_animals(ex, state, species, radius=radius), baseline, pair.values()):
            yield rec("verify_breeding", {"advancement_confirmed": False, "observed_offspring": True})
            return True
        if poll < 2:
            if poll == 0:
                card_hit("C-1251", "双亲均已确认吃下饲料，留出原版繁殖等待时间")
            yield rec("observe_breeding")
    return False


def breed_food_herd(ex, state, target, observed, *, deadline):
    """Return None for a lone adult, or whether its observed pair produced an offspring."""
    species = bare(target.get("name"))
    if species not in _FEEDS:
        return None
    if not _live_parent(target, _FEEDS) or _baby(target):
        return False
    mates = (row for row in observed if row.get("id") != target["id"] and row.get("pos")
             and bare(row.get("name")) == species and _live_parent(row, _FEEDS) and not _baby(row)
             and math.dist(row["pos"], target["pos"]) <= _ANIMAL_RADIUS)
    mate = min(mates, key=lambda row: math.dist(row["pos"], target["pos"]), default=None)
    if mate is None:
        return None
    food = next((item for item in _FEEDS[species] if state.count(item) >= 2), None)
    status = state.refresh_status(ex.client, max_age_s=0)
    if (not food or not breedable_parent(target) or not breedable_parent(mate)
            or _breeding_safety_blocker(state, status)):
        return False
    check = _breeding_guard(ex, state)
    try:
        bred = yield from _feed_pair(ex, state, species, (target, mate), food, check,
                                    radius=_FLOCK_WIDE_RESCAN_RADIUS, deadline=deadline)
    except EnvBlocked as exc:
        if exc.missing_predicate not in {f"breeding_lure:{species}", f"breeding_feed:{food}"}:
            raise
        return False
    if bred:
        card_hit("C-1586", f"确认远处 {species} 畜群繁殖出幼崽，才允许猎取一只亲本")
    return bred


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
        if any(can_feed_species(state, status, species) for species in _FEEDS):
            return _breeding_safety_blocker(state, status)
        return "缺饲料：先备两份匹配饲料，或找到成熟小麦、村庄干草"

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
        return (any(can_feed_species(state, status, species) for species in pair_observation_types(self.args["animal"]))
                and not _breeding_safety_blocker(state, status))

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
            state.completed_advancements.add(_BREED_PROGRESS)
            return
        _fresh_inventory(ex, state)
        requested = self.args["animal"]
        check = _breeding_guard(ex, state)
        pair = _scan_animal_pairs(ex, state, requested)
        if pair[2] is None:
            fallback = pair if pair[1] is not None else None
            pair = (yield from _find_breeding_flock(ex, state, requested, check, fallback)) or pair
        species, parents, food, crops = pair
        if parents is None:
            raise _pair_missing(requested)
        if food is None:
            raise _feed_missing(species, _FEEDS[species][0])
        status = state.snapshot()
        check(status)
        feeding_origin = feet_pos(status)
        # Carry the wider observation through approach, without extending feeding reach.
        pair_radius = (_FLOCK_WIDE_RESCAN_RADIUS
                       if any(math.dist(feeding_origin, parent["pos"]) > _ANIMAL_RADIUS for parent in parents)
                       else _ANIMAL_RADIUS)
        if state.count(food) < 2:
            local_radius = local_breeding_supply_radius(state, species)
            if food == "wheat":
                if crops:
                    yield from _harvest_mature_wheat(ex, state, candidates=crops)
                if state.count(food) < 2 and (
                    state.count("hay_block") or (yield from _gather_breeding_hay(ex, state, check))
                ):
                    yield from _unpack_breeding_hay(ex, state)
            elif food == _WHEAT:
                local = local_radius and all(
                    math.dist(feeding_origin, parent["pos"]) <= local_radius for parent in parents
                )
                if local:
                    card_hit("C-1390", "近场成对鸡已有一份种子，就地补第二份后喂食")
                try:
                    yield from _gather_wheat(ex, state, 2, radius=local_radius if local else 32,
                                             limit=48)
                except EnvBlocked as exc:
                    if exc.missing_predicate != "reachable_wheat_seeds":
                        raise
            if state.count(food) < 2:
                raise _feed_missing(species, food)
            status = state.refresh_status(ex.client, max_age_s=0)
            check(status)
            here = feet_pos(status)
            if (math.dist(here, feeding_origin) > 16
                    or any(math.dist(here, parent["pos"]) > pair_radius for parent in parents)):
                try:
                    yield from walk_to_landmark_anchor(
                        ex, state, status, block_cell(feeding_origin), label="breeding_return",
                        check_status=check, cool_on_failure=False,
                    )
                except (LandmarkRouteBlocked, nav.NavRouteBlocked) as exc:
                    raise _lure_missing(species) from exc
                _, parents, _, _ = _scan_animal_pairs(ex, state, species, radius=pair_radius)
                if parents is None:
                    raise _pair_missing(species)
        if not (yield from _feed_pair(ex, state, species, parents, food, check, radius=pair_radius,
                                      verify_advancement=True)):
            raise Replan("两只亲本已喂食，但尚未观察到繁殖进度或新幼崽")
