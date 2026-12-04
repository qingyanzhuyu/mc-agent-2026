"""Reach a recorded lava pool on dry footing, without routing into the source."""
from __future__ import annotations

from math import dist

from ..cardhit import card_hit
from ..runtime import Replan
from .items import bare
from .landmark_nav import (
    _MAX_ANCHOR_CLUSTERS, LandmarkRouteBlocked, _cool_landmark_route, _landmark_region, _nearby_landmark_anchors,
    available_landmark_anchors, walk_to_landmark_anchor,
)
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
    """Validate the exact bank on arrival; apply the shared three-cluster route budget."""
    dim = state.world_scope()[0]
    memo = memo_for(state)
    sources = lava_anchors(state, include_cooling=True)
    if not sources:
        return start  # Use carried lava or the ordinary local caster.
    st = state.refresh_status(ex.client, max_age_s=0)
    key, chunk = _landmark_region(state, st, _LAVA)
    cooling = memo.is_region_blocked(key, chunk)
    hurt_at = state.last_hurt_at

    def check_hazard(status):
        if _hazard(status) or state.last_hurt_at > hurt_at:
            raise Replan("岩浆池接近时进入危险状态或已受伤，交由避险")

    def confirm_bank(status, here):
        if not _work_standing(ex, status, force=True):
            raise Replan("岩浆池边施工位未确认干燥实底，停止浇铸")
        return here

    blocked = None
    for _ in range(_MAX_ANCHOR_CLUSTERS):
        check_hazard(st)
        available = list(available_landmark_anchors(
            memo, (p for p in sources if not memo.is_blocked(p, dimension=dim, category=_LAVA)), dimension=dim,
        ))
        here = block_cell(feet_pos(st))
        if any(_at_pool(st, here, p) and _visible_source(ex, p) for p in available):
            return confirm_bank(st, here)
        if cooling or not available:
            raise blocked or LandmarkRouteBlocked(_LAVA, cooling=True)
        anchor = min(available, key=lambda p: (eye_to_block_dist(st, p), p))

        def check_transit(status):
            check_hazard(status)
            # Waypoints use the travel safety rules, not the casting footing whitelist.
            if status["pos"] != st["pos"] and not _at_pool(status, block_cell(feet_pos(status)), anchor):
                card_hit("C-1173", "岩浆池航段通过避险检查，不以施工站位拦截途中落点")

        try:
            card_hit("C-984", "走到已登记岩浆池边铸门")
            yield from walk_to_landmark_anchor(
                ex, state, st, anchor, label=_LAVA, final_stands=lambda cur: _work_cells(anchor, cur),
                check_status=check_transit,
            )
        except LandmarkRouteBlocked as err:
            blocked = err
        except NavRouteBlocked:
            blocked = _cool_landmark_route(state, state.st, anchor, dim, _LAVA, underground_lava=True)
        else:
            st = state.st
            check_hazard(st)
            here = block_cell(feet_pos(st))
            if _at_pool(st, here, anchor) and _visible_source(ex, anchor):
                return confirm_bank(st, here)
            blocked = _cool_landmark_route(state, st, anchor, dim, _LAVA, underground_lava=True)
        sources.pop(anchor)
        for neighbor in _nearby_landmark_anchors(state, _LAVA, anchor, dimension=dim, underground_lava=True):
            sources.pop(neighbor, None)
        st = state.st
        cooling = False  # The region cooldown suppresses the next trip, not in-trip alternates.
    raise blocked
