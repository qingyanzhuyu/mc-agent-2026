"""Choose a natural pool sill or a dry, bucket-fed portal worksite."""

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .field import scan_blocks
from .iron_lava import observe_lava_source
from .items import best_pickaxe
from .landmark_nav import LandmarkRouteBlocked, _ROUTE_COOLDOWN_S
from .mine_return import ensure_crafting_table_ready
from .nether_cast_access import UnstableLavaBank, approach_lava_pool, lava_anchors
from .nether_mining import _obsidian_underground, _work_standing
from .nether_portal import _cast_portal_frame_from_lava, build_shaped_portal
from .nether_portal_site import local_portal_anchors, portal_failure
from .nether_site import _cell, _pos, _standing
from .recipes import RECIPES, craft_recipe


def _distance_squared(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def prepare_portal_buckets(ex, state):
    # Keep the local single-bucket reservoir available if iron or a table is missing.
    count = sum(state.count(item) for item in ("bucket", "water_bucket", "lava_bucket"))
    iron_per_bucket = RECIPES["bucket"].ingredients[0][1]
    craft = min(2, 4 - count, state.count("iron_ingot") // iron_per_bucket)
    if count < 1 or craft <= 0:
        return
    table = yield from ensure_crafting_table_ready(ex, state, local_only=True)
    if table is None:
        return
    goal = state.count("bucket") + craft
    yield from craft_recipe(ex, state, "bucket", goal_qty=goal, table_pos=table, allow_slot_clear=False)
    if state.count("bucket") < goal:
        raise Replan("铸门补做的空桶未确认入包")
    card_hit("C-1322", f"铸门前用 {iron_per_bucket * craft} 铁锭补做 {craft} 个桶")
    if count > 1:
        card_hit("C-1350", f"已有 {count} 个桶，铸门前再补 {craft} 个空桶")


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
    result = yield from _natural_cast(ex, state, start, ruins_only=True)
    if result is not None:
        return result
    start = _cell(_pos(state.st))
    hauling = bool((state.count("lava_bucket") or state.count("bucket")) and best_pickaxe(state))
    camp_near = bool(local_portal_anchors(state, start))
    pool_near = any(_distance_squared(start, p) <= 64 for p in lava_anchors(state))

    open_rear = hauling and (unstable_start or (camp_near and not pool_near))
    if not open_rear:
        result = yield from _natural_cast(ex, state, start, pool_only=True)
        if result is not None:
            return result
        start = _cell(_pos(state.st))
    result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=open_rear)
    if result is not None:
        return result

    tried_open = open_rear
    if hauling and not tried_open:
        sources = _nearby_sources(ex, state, start)
        # If only a remote pool is known, go there before choosing an open site.
        if sources or state.count("lava_bucket"):
            tried_open = True
            card_hit("C-1350", "原地背墙门位未找到，首轮转试露背门位")
            result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=True,
                                                    sources=sources or None)
            if result is not None:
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
    sources = None
    if route_blocked is not None and not state.count("lava_bucket"):
        sources = _nearby_sources(ex, state, start)
    can_cast_locally = route_blocked is None or bool(sources or state.count("lava_bucket"))
    if unstable_bank is not None or (not local_departure and not _work_standing(ex, status, force=True)):
        if hauling and can_cast_locally:
            status = yield from recover_standing(ex, state, status)
            if status is not None:
                start = _cell(_pos(status))
                result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=True)
                if result is not None:
                    return result
        if unstable_bank is not None:
            raise unstable_bank
        raise Replan("站位不稳：接近岩浆池后未确认安全干地和可用桶运工位，交由避险") from route_blocked
    if route_blocked is not None:
        if not can_cast_locally and _obsidian_underground(ex, state):
            card_hit("C-1377", "地下矿道赴池受阻且无近场或随身岩浆，挂起铸门而不在半路选址")
            raise EnvBlocked(f"{route_blocked}；近场和随身岩浆不足，可用 mine_obsidian 补齐门框",
                             missing_predicate="portal_lava_sources",
                             searched_volume=f"{route_blocked.searched_volume}及近场 12 格岩浆源",
                             wake_on="cooldown", retry_after_s=_ROUTE_COOLDOWN_S) from route_blocked
        if can_cast_locally:
            card_hit("C-1204", "岩浆池路线受阻，在鲜查干地尝试用携带桶和近场源铸门")
    try:
        return (yield from _cast_portal_frame_from_lava(ex, state, start))
    except EnvBlocked as err:
        if err.missing_predicate == "safe_portal_site":
            if hauling and can_cast_locally and (start != departure or not tried_open):
                if sources is None:
                    sources = _nearby_sources(ex, state, start)
                card_hit("C-1350", "池岸天然门位未找到，首轮在已核验干地试露背门位"
                         if sources else "无近场岩浆源，首轮在已核验干地试露背桶运门位")
                result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=True,
                                                        sources=sources or None)
                if result is not None:
                    return result
            raise portal_failure("没找到平地", err) from err
        if route_blocked is not None and err.missing_predicate == "portal_lava_sources":
            card_hit("C-1204", "无可达岩浆池且近场缺岩浆，提示采黑曜石补门框")
            raise EnvBlocked(f"站位不稳：{route_blocked}；近场和随身岩浆不足，可用 mine_obsidian 补齐门框",
                             missing_predicate=err.missing_predicate, searched_volume=err.searched_volume,
                             wake_on="cell_or_inventory_changed") from err
        raise
