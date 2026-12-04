"""Reach a recorded lava pool on dry footing, without routing into the source."""
from __future__ import annotations

from math import dist

from ..cardhit import card_hit
from ..runtime import Replan
from .items import bare
from .landmark_nav import (
    _MAX_ANCHOR_CLUSTERS, SURFACE_LAVA_MIN_Y, LandmarkRouteBlocked, _cool_landmark_route, _landmark_region,
    _nearby_landmark_anchors,
    available_landmark_anchors, walk_to_landmark_anchor,
)
from .lava_mine_route import walk_recorded_lava_route
from .mining_terrain import mining_block
from .nav import NavRouteBlocked
from .nether_mining import _work_standing
from .nether_site import _center, _hazard
from .sightline import block_cell, eye_to_block_dist, feet_pos
from .world_memo import is_lava_bucket_source, memo_for

_LAVA = "lava_source"
_POOL_REACH = 4.0


def lava_anchors(state, *, include_cooling=False):
    memo, dim = memo_for(state), state.world_scope()[0]
    cells = dict.fromkeys(memo.landmarks(_LAVA, dimension=dim))
    cells.update(dict.fromkeys(entry.pos for entry in memo.query(
        _LAVA, dimension=dim, include_unreachable=include_cooling,
    ) if entry.block == "lava"))
    return cells if include_cooling else {
        cell: None for cell in cells if not memo.is_blocked(cell, dimension=dim, category=_LAVA)
        and not memo.is_blocked(cell, dimension=dim, category="landmark")
    }


def _work_cells(anchor, cur):
    x, y, z = anchor
    cells = ((x + dx, y + dy, z + dz) for dx in range(-3, 4) for dz in range(-3, 4)
             if dx or dz for dy in range(-4, 3))
    return sorted((cell for cell in cells if eye_to_block_dist(_center(cell), anchor) <= _POOL_REACH),
                  key=lambda cell: dist(cur, _center(cell)))


def _at_pool(st, here, anchor):
    return here[::2] != anchor[::2] and eye_to_block_dist(st, anchor) <= _POOL_REACH


def _visible_source(ex, anchor):
    block = mining_block(ex, anchor, force=True)
    return is_lava_bucket_source(bare(block.get("name")), block.get("properties"))


def approach_lava_pool(ex, state, start):
    """Try dry surface banks first; change layers only on the recorded mine network."""
    dim = state.world_scope()[0]
    memo = memo_for(state)
    sources = lava_anchors(state, include_cooling=True)
    if not sources:
        return start  # Use carried lava or the ordinary local caster.
    st = state.refresh_status(ex.client, max_age_s=0)
    key, chunk = _landmark_region(state, st, _LAVA)
    cooling = memo.is_region_blocked(key, chunk)
    has_underground = any(p[1] < SURFACE_LAVA_MIN_Y for p in sources)
    join_cache = {}
    hurt_at = state.last_hurt_at

    def check_hazard(status):
        if _hazard(status) or state.last_hurt_at > hurt_at:
            raise Replan("岩浆池接近时进入危险状态或已受伤，交由避险")

    def confirm_bank(status, here):
        if not _work_standing(ex, status, force=True):
            raise Replan("岩浆池边施工位未确认干燥实底，停止浇铸")
        return here

    blocked = None
    for attempt in range(_MAX_ANCHOR_CLUSTERS):
        check_hazard(st)
        surface, underground = [], []
        for p in available_landmark_anchors(
            memo, (p for p in sources if not memo.is_blocked(p, dimension=dim, category=_LAVA)), dimension=dim,
        ):
            (underground if p[1] < SURFACE_LAVA_MIN_Y else surface).append(p)
        here = block_cell(feet_pos(st))
        if any(_at_pool(st, here, p) and _visible_source(ex, p) for p in surface):
            return confirm_bank(st, here)
        # Reserve the last cluster attempt for the mine if surface alternatives keep failing.
        buried = bool(underground and (cooling or not surface or attempt == _MAX_ANCHOR_CLUSTERS - 1))
        if buried:
            if any(_at_pool(st, here, p) and _visible_source(ex, p) for p in underground):
                return confirm_bank(st, here)
            anchor = min(underground, key=lambda p: (eye_to_block_dist(st, p), p))
            reached = yield from walk_recorded_lava_route(
                ex, state, anchor, check_status=check_hazard, join_cache=join_cache,
            )
            st = state.st
            check_hazard(st)
            here = block_cell(feet_pos(st))
            if reached and _at_pool(st, here, anchor) and _visible_source(ex, anchor):
                card_hit("C-1204", "沿已登记矿道抵达地下岩浆池岸")
                return confirm_bank(st, here)
        elif surface and not cooling:
            anchor = min(surface, key=lambda p: (eye_to_block_dist(st, p), p))
        else:
            break

        def check_transit(status):
            check_hazard(status)
            # Waypoints use the travel safety rules, not the casting footing whitelist.
            if status["pos"] != st["pos"] and not _at_pool(status, block_cell(feet_pos(status)), anchor):
                card_hit("C-1173", "岩浆池航段通过避险检查，不以施工站位拦截途中落点")

        # Keep the existing dry-bank travel for players already on the pool's level.
        # Never aim a surface pathfinder at a deep coordinate to descend.
        if not buried or (here[1] < SURFACE_LAVA_MIN_Y and abs(here[1] - anchor[1]) <= 2):
            try:
                card_hit("C-984", "走到已登记岩浆池边铸门")
                yield from walk_to_landmark_anchor(
                    ex, state, st, anchor, label=_LAVA, final_stands=lambda cur: _work_cells(anchor, cur),
                    check_status=check_transit, cool_on_failure=False,
                )
            except (LandmarkRouteBlocked, NavRouteBlocked):
                st = state.st
            else:
                st = state.st
                check_hazard(st)
                here = block_cell(feet_pos(st))
                if _at_pool(st, here, anchor) and _visible_source(ex, anchor):
                    return confirm_bank(st, here)
            blocked = _cool_landmark_route(state, st, anchor, dim, _LAVA, underground_lava=buried)
            cooling = False  # A new cooldown suppresses the next trip, not in-trip alternates.
        else:
            card_hit("C-1204", "地下岩浆未接通矿道，跳过跨层地表寻路")
        sources.pop(anchor)
        for neighbor in _nearby_landmark_anchors(state, _LAVA, anchor, dimension=dim, underground_lava=buried):
            sources.pop(neighbor, None)
    if has_underground:
        raise LandmarkRouteBlocked(_LAVA, reason="地下岩浆未确认可通行矿道及干燥池岸")
    raise blocked or LandmarkRouteBlocked(_LAVA, cooling=True)
