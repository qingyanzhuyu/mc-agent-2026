"""Choose a natural pool sill or a dry, bucket-fed portal worksite."""
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .field import scan_blocks
from .iron_lava import observe_lava_source
from .items import best_pickaxe
from .landmark_nav import LandmarkRouteBlocked
from .mine_return import ensure_crafting_table_ready
from .nether_cast_access import UnstableLavaBank, approach_lava_pool, lava_anchors
from .nether_mining import _work_standing
from .nether_portal import _cast_portal_frame_from_lava, build_shaped_portal
from .nether_portal_site import local_portal_anchors, portal_failure
from .nether_site import _cell, _pos, _standing
from .recipes import RECIPES, craft_recipe

_selection_failures = WeakKeyDictionary()
_SITE_TRIES_BEFORE_PREPARING = 2


def _distance_squared(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _selection_area(state, start):
    scope = state.world_scope()
    if (record := _selection_failures.get(state)) is None or record[0] != scope:
        record = scope, {}
        _selection_failures[state] = record
    misses = record[1]
    anchor = next((p for p in misses if abs(p[1] - start[1]) <= 2
                   and _distance_squared(p, start) <= 64), start)
    return misses, anchor


def prepare_portal_buckets(ex, state):
    # Keep the local single-bucket reservoir available if iron or a table is missing.
    count = sum(state.count(item) for item in ("bucket", "water_bucket", "lava_bucket"))
    iron_per_bucket = RECIPES["bucket"].ingredients[0][1]
    craft = min(2, state.count("iron_ingot") // iron_per_bucket)
    if count != 1 or not craft:
        return
    table = yield from ensure_crafting_table_ready(ex, state, local_only=True)
    if table is None:
        return
    goal = state.count("bucket") + craft
    yield from craft_recipe(ex, state, "bucket", goal_qty=goal, table_pos=table, allow_slot_clear=False)
    if state.count("bucket") < goal:
        raise Replan("铸门补做的空桶未确认入包")
    card_hit("C-1322", f"铸门前用 {iron_per_bucket * craft} 铁锭补做 {craft} 个桶")


def _nearby_sources(ex, state, start):
    # Cached leads pin the search radius, but do not prove that a pool is still there.
    leads = [p for p in lava_anchors(state, include_cooling=True) if _distance_squared(p, start) <= 144][:32]
    hits = scan_blocks(ex, state, "lava", radius=12, limit=32, properties={"level": "0"}, verify=False)["blocks"]
    return tuple(p for p in dict.fromkeys((*leads, *(tuple(row["pos"]) for row in hits)))
                 if observe_lava_source(ex, state, p))


def _natural_cast(ex, state, start, **kwargs):
    try:
        return (yield from _cast_portal_frame_from_lava(ex, state, start, **kwargs))
    except EnvBlocked as err:
        if err.missing_predicate != "portal_lava_sources":
            raise
        return None


def cast_portal(ex, state, start, *, recover_standing, unstable_start=False):
    misses, anchor = _selection_area(state, start)
    result = yield from _natural_cast(ex, state, start, ruins_only=True)
    if result is not None:
        misses.pop(anchor, None)
        return result
    start = _cell(_pos(state.st))
    reshape = misses.get(anchor, 0) >= _SITE_TRIES_BEFORE_PREPARING
    hauling = bool((state.count("lava_bucket") or state.count("bucket")) and best_pickaxe(state))
    camps = local_portal_anchors(state, start)
    pool_near = any(_distance_squared(start, p) <= 64 for p in lava_anchors(state))

    if reshape and hauling and (sources := _nearby_sources(ex, state, start)):
        result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=True, sources=sources)
        if result is not None:
            misses.pop(anchor, None)
            return result
    open_rear = bool(hauling and (unstable_start or reshape or (camps and not pool_near)))
    if not open_rear:
        result = yield from _natural_cast(ex, state, start, pool_only=True)
        if result is not None:
            misses.pop(anchor, None)
            return result
        start = _cell(_pos(state.st))
    result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=open_rear)
    if result is not None:
        misses.pop(anchor, None)
        return result

    departure = start
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hurt_at, health = state.last_hurt_at, state.hp
    unstable_bank = route_blocked = None
    if not (state.count("lava_bucket") and pool_near):
        try:
            start = yield from approach_lava_pool(ex, state, start)
        except UnstableLavaBank as err:
            unstable_bank = err
        except LandmarkRouteBlocked as err:
            route_blocked = err
        except Replan as err:
            raise portal_failure("站位不稳", err) from err
    status = state.refresh_status(ex.client, max_age_s=0)
    if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.last_hurt_at > hurt_at
            or state.hp < health or state.safety_intent or state.get_active_escape()):
        raise Replan("站位不稳：接近岩浆池时受伤、被抢占或世界状态变化，交由避险") from route_blocked
    start = _cell(_pos(status))
    # A supported gravity block may be the unchanged departure tile, not a pour or scoop stance.
    local_departure = route_blocked is None and start == departure and _standing(ex, status)
    if unstable_bank is not None or (not local_departure and not _work_standing(ex, status, force=True)):
        if hauling:
            status = yield from recover_standing(ex, state, status)
            if status is not None:
                start = _cell(_pos(status))
                result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=True)
                if result is not None:
                    misses.pop(anchor, None)
                    return result
        if unstable_bank is not None:
            raise unstable_bank
        raise Replan("站位不稳：接近岩浆池后未确认安全干地和可用桶运工位，交由避险") from route_blocked
    if route_blocked is not None:
        card_hit("C-1204", "岩浆池路线受阻，在鲜查干地尝试用携带桶和近场源铸门")
    try:
        result = yield from _cast_portal_frame_from_lava(ex, state, start)
    except EnvBlocked as err:
        if err.missing_predicate == "safe_portal_site":
            # When the search moved to a different bank, retry around that bank next time.
            new_anchor = _selection_area(state, start)[1]
            misses[new_anchor] = max(misses.get(new_anchor, 0), misses.pop(anchor, 0)) + 1
            if misses[new_anchor] <= _SITE_TRIES_BEFORE_PREPARING:
                raise EnvBlocked(str(portal_failure("没找到平地", err)), missing_predicate=err.missing_predicate,
                                 searched_volume=err.searched_volume, wake_on="cooldown", retry_after_s=30) from err
            raise portal_failure("没找到平地", err) from err
        if route_blocked is not None and err.missing_predicate == "portal_lava_sources":
            card_hit("C-1204", "无可达岩浆池且近场缺岩浆，提示采黑曜石补门框")
            raise EnvBlocked(f"站位不稳：{route_blocked}；近场和随身岩浆不足，可用 mine_obsidian 补齐门框",
                             missing_predicate=err.missing_predicate, searched_volume=err.searched_volume,
                             wake_on="cell_or_inventory_changed") from err
        raise
    else:
        misses.pop(anchor, None)
        return result
