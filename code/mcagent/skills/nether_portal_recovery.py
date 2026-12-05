"""Choose a natural pool sill or a dry, bucket-fed portal worksite."""

from math import dist

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .field import LocalMoveMiss, move_local, scan_blocks
from .iron_lava import observe_lava_source
from .items import best_pickaxe
from .landmark_nav import LandmarkRouteBlocked, _ROUTE_COOLDOWN_S
from .mine_return import ensure_crafting_table_ready
from .nether_cast import _HURT, cast_supplied
from .nether_cast_access import MIN_LAVA_APPROACH_HP, UnstableLavaBank, approach_lava_pool, lava_anchors
from .nether_mining import _obsidian_underground, _work_standing
from .nether_portal import _cast_portal_frame_from_lava, build_shaped_portal, cast_leveled_foundation
from .nether_portal_gallery import gallery_exhausted
from .nether_portal_site import local_portal_anchors, portal_failure
from .nether_site import OBSIDIAN, _above, _cell, _center, _hazard, _pos, _standable, _standing
from .recipes import RECIPES, craft_recipe
from .surface_return import is_underground
from .world_memo import memo_for

_CAST_SITE_RADIUS = 24
_CAST_SITE_MIN_SOURCE = 8.0
_CAST_SITE_LIMIT = 3
# Level natural ground only; gravity blocks and fluids must not carry the frame.
_CAST_SITE_GROUND = frozenset({
    "grass_block", "dirt", "coarse_dirt", "rooted_dirt", "podzol", "moss_block", "stone",
    "andesite", "diorite", "granite", "tuff", "calcite", "deepslate", "snow_block", "mud", "clay",
    "sandstone", "red_sandstone", "terracotta",
})


def _distance_squared(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def needs_surface_portal_cast(state) -> bool:
    """Whether the current underground portal job must finish on the surface.

    Under ten obsidian there is no sill to pour on inside a closed mine, so the cast is
    made at a pool reached from the surface (C-1502).  With a full stack of obsidian the
    gallery is tried in place first; only after every adjacent face is rejected does the
    surface worksite search take over (C-1527, four orientations since C-1553).
    """
    if memo_for(state).has_active_portal(dimension="overworld"):
        return False
    if state.count(OBSIDIAN) >= 10:
        if not is_underground(state) or not gallery_exhausted(state):
            return False
        card_hit("C-1527", "黑曜石已够但地下门厅两面墙都不合格，先返地表建门")
        return True
    if not is_underground(state) or not cast_supplied(state):
        return False
    pos = state.st.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return False
    if any(_distance_squared(anchor, pos) <= _CAST_SITE_RADIUS ** 2 for anchor in lava_anchors(state)):
        return False
    card_hit("C-1502", "无黑曜石门框且近场无岩浆，建门前先返地表")
    return True


def dry_cast_sites(ex, state, sources, *, limit=_CAST_SITE_LIMIT):
    """Level dry stances 8–24 m off a known pool, nearest first, for a bucket-fed frame."""
    origin = _pos(state.st)
    found = scan_blocks(ex, state, tuple(_CAST_SITE_GROUND), radius=_CAST_SITE_RADIUS, limit=64)["blocks"]
    candidates = []
    for row in found:
        stand = _above(_cell(row["pos"]))
        if (abs(stand[1] - origin[1]) > 2
                or any(_distance_squared(stand, source) <= _CAST_SITE_MIN_SOURCE ** 2 for source in sources)):
            continue
        candidates.append(stand)
    sites, probes = [], 0
    for stand in sorted(dict.fromkeys(candidates), key=lambda cell: dist(origin, _center(cell))):
        if probes >= 12 or len(sites) >= limit:
            break
        probes += 1
        if not _standable(ex, stand):
            continue
        if not _work_standing(ex, {**state.st, "pos": _center(stand)}, force=True):
            continue
        sites.append(stand)
    return sites


def cast_from_dry_site(ex, state, sources):
    """Carry remembered lava to a level dry stance when the steep shore has no sill frame."""
    sources = tuple(sources) or tuple(lava_anchors(state))
    for stand in dry_cast_sites(ex, state, sources):
        before = state.refresh_status(ex.client, max_age_s=0)
        health, hurt_at = before.get("health", 20), state.last_hurt_at
        try:
            yield from move_local(ex, state, _center(stand), rng=0, max_distance=_CAST_SITE_RADIUS,
                                  require_move=True, stop_on=("hurt", "death"))
        except (LocalMoveMiss, Replan):
            continue
        after = state.refresh_status(ex.client, max_age_s=0)
        if (_cell(_pos(after)) != stand or after.get("health", 20) < health
                or state.last_hurt_at > hurt_at or state.safety_intent or state.get_active_escape()
                or not _work_standing(ex, after, force=True)):
            continue
        result = yield from build_shaped_portal(ex, state, stand, cast=True, open_rear=True, sources=None)
        if result is not None:
            card_hit("C-1502", f"池岸八格内无门位，移到 {stand} 干地桶运岩浆铸门")
            return result
    return None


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
    arrival_hp = state.hp
    status = state.refresh_status(ex.client, max_age_s=0)
    if (state.world_scope() != scope or ex._preempt_epoch != epoch or _hazard(status)
            or state.hp < MIN_LAVA_APPROACH_HP or arrival_hp - state.hp >= _HURT
            or state.safety_intent or state.get_active_escape()):
        raise Replan("站位不稳：接近岩浆池时受伤、被抢占或世界状态变化，交由避险") from route_blocked
    if state.last_hurt_at > hurt_at or state.hp < health:
        card_hit("C-1589", "赴池小伤未触发避险，仍复核施工站位")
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
            if hauling and can_cast_locally:
                if sources is None:
                    sources = _nearby_sources(ex, state, start)
                if start != departure or not tried_open:
                    card_hit("C-1350", "池岸天然门位未找到，首轮在已核验干地试露背门位"
                             if sources else "无近场岩浆源，首轮在已核验干地试露背桶运门位")
                    result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=True,
                                                            sources=sources or None)
                    if result is not None:
                        return result
                if sources:
                    # C-1502: the eight-block sill window rejected every frame; the same dry
                    # shore may still carry a bucket-fed frame farther from the lava.
                    result = yield from build_shaped_portal(ex, state, start, cast=True, open_rear=True,
                                                            sources=None)
                    if result is not None:
                        card_hit("C-1502", "池岸八格内无门位，改在近场干地桶运岩浆铸门")
                        return result
                    result = yield from cast_from_dry_site(ex, state, sources)
                    if result is not None:
                        return result
            # C-1576: every flat and prepared site failed.  Level a 4×1 footing from the
            # current stance and hand it back to the casting loop instead of giving up.
            start = _cell(_pos(state.refresh_status(ex.client, max_age_s=0)))
            leveled = yield from cast_leveled_foundation(ex, state, start)
            if leveled is not None:
                return leveled
            raise portal_failure("没找到平地", err) from err
        if route_blocked is not None and err.missing_predicate == "portal_lava_sources":
            card_hit("C-1204", "无可达岩浆池且近场缺岩浆，提示采黑曜石补门框")
            raise EnvBlocked(f"站位不稳：{route_blocked}；近场和随身岩浆不足，可用 mine_obsidian 补齐门框",
                             missing_predicate=err.missing_predicate, searched_volume=err.searched_volume,
                             wake_on="cell_or_inventory_changed") from err
        raise
