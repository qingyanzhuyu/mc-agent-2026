"""Reach a recorded lava pool on dry footing, without routing into the source."""
from __future__ import annotations

from math import dist

from ..cardhit import card_hit
from ..runtime import Replan
from .iron_lava import observe_lava_source, remember_lava_stance, visit_lava_bank
from .landmark_nav import (
    _MAX_ANCHOR_CLUSTERS, SURFACE_LAVA_MIN_Y, LandmarkRouteBlocked, _cool_landmark_route, _landmark_region,
    _nearby_landmark_anchors,
    available_landmark_anchors, walk_to_landmark_anchor,
)
from .lava_mine_route import walk_recorded_lava_route
from .lava_source_trace import trace_lava_source
from .nav import NavRouteBlocked
from .nether_mining import _work_standing
from .nether_site import _center, _hazard
from .sightline import block_cell, eye_to_block_dist, feet_pos
from .world_memo import memo_for

_LAVA = "lava_source"
_POOL_REACH = 4.0
MIN_LAVA_APPROACH_HP = 12.0


class UnstableLavaBank(Replan):
    """The approach ended by the pool but did not certify a casting stance."""


def lava_anchors(state, *, include_cooling=False):
    memo, dim = memo_for(state), state.world_scope()[0]
    cells = dict.fromkeys(memo.lava_candidates(dimension=dim, origin=state.st))
    if include_cooling:
        cells.update(dict.fromkeys(entry.pos for entry in memo.query(
            _LAVA, dimension=dim, include_unreachable=True,
        ) if entry.block == "lava" and memo.is_blocked(entry.pos, dimension=dim, category="landmark")))
        return cells
    usable = {cell: None for cell in cells if not memo.is_blocked(cell, dimension=dim, category=_LAVA)
              and not memo.is_blocked(cell, dimension=dim, category="landmark")}
    if cooled := [cell for cell in usable if memo.cast_anchor_cooling(cell, dimension=dim)]:
        card_hit("C-1507", f"浇铸复查失败后冷却中的 {len(cooled)} 个岩浆锚点不再算可浇铸证据")
        for cell in cooled:
            usable.pop(cell, None)
    return usable


def _work_cells(anchor, cur):
    x, y, z = anchor
    cells = ((x + dx, y + dy, z + dz) for dx in range(-3, 4) for dz in range(-3, 4)
             if dx or dz for dy in range(-4, 3))
    return sorted((cell for cell in cells if eye_to_block_dist(_center(cell), anchor) <= _POOL_REACH),
                  key=lambda cell: dist(cur, _center(cell)))


def _at_pool(st, here, anchor):
    return here[::2] != anchor[::2] and eye_to_block_dist(st, anchor) <= _POOL_REACH


def approach_lava_pool(ex, state, start):
    """Try verified banks first, then dry landmark approaches and recorded mine routes."""
    dim = state.world_scope()[0]
    memo = memo_for(state)
    sources = lava_anchors(state, include_cooling=True)
    if not sources:
        return start  # Use carried lava or the ordinary local caster.
    st = state.refresh_status(ex.client, max_age_s=0)
    key, chunk = _landmark_region(state, st, _LAVA)
    cooling = memo.is_region_blocked(key, chunk)
    pools = memo.lava_pools(dimension=dim, origin=st)
    pool_keys = {p: pool.pos for pool in pools for p in (pool.sources or (pool.pos,))}
    covered = {p for pool in pools if pool.route_kind in ("cave", "mine", "stairs") or pool.sky is False
               for p in (pool.sources or (pool.pos,))}
    has_underground = any(p in covered or p[1] < SURFACE_LAVA_MIN_Y for p in sources)
    misses = {}
    join_cache = {}
    hurt_at = state.last_hurt_at

    def check_hazard(status, *, surface=False):
        hurt = (status.get("health", 20) < MIN_LAVA_APPROACH_HP if surface
                else state.last_hurt_at > hurt_at)
        if _hazard(status) or hurt:
            raise Replan("岩浆池接近时进入危险状态或已受伤，交由避险")

    def confirm_bank(status, here, anchor, *, route=(), source=None):
        if not _work_standing(ex, status, force=True):
            raise UnstableLavaBank("站位不稳：岩浆池边施工位未确认干燥实底")
        # A failed saved-bank approach and its fallback are one pool attempt.
        misses.pop(pool_keys.get(anchor, anchor), None)
        for missed in misses.values():
            memo.record_lava_failure(missed, dimension=dim)
        remember_lava_stance(ex, state, status, source or anchor, route=route)
        return here

    def surface_bank(status, here, anchor):
        if not _at_pool(status, here, anchor):
            return None
        if observe_lava_source(ex, state, anchor):
            return confirm_bank(status, here, anchor)
        if (source := trace_lava_source(ex, state, anchor)) is not None:
            # This is a dry arrival by the pool, not an assertion that the new source
            # is scoopable from here. The source-route planner verifies that separately.
            return confirm_bank(status, here, anchor, source=source)
        return None

    for pool in pools[:4]:
        if pool.stance is None:
            continue
        anchor = min((p for p in pool.sources if p in sources
                      and not memo.is_blocked(p, dimension=dim, category="landmark")
                      and not memo.is_blocked(p, dimension=dim, category=_LAVA)),
                     key=lambda p: eye_to_block_dist(_center(pool.stance), p), default=None)
        if anchor is None:
            continue
        check_hazard(st)
        reached = yield from visit_lava_bank(ex, state, pool, anchor)
        st = state.st
        check_hazard(st)
        here = block_cell(feet_pos(st))
        if reached and _at_pool(st, here, anchor):
            if observe_lava_source(ex, state, anchor):
                card_hit("C-1232", "铸门先回到岩浆台账的核验站位")
                return confirm_bank(st, here, anchor, route=pool.route)
        else:
            misses[pool.pos] = anchor

    blocked = None
    for attempt in range(_MAX_ANCHOR_CLUSTERS):
        surface, underground = [], []
        for p in available_landmark_anchors(
            memo, (p for p in sources if not memo.is_blocked(p, dimension=dim, category=_LAVA)), dimension=dim,
        ):
            (underground if p in covered or p[1] < SURFACE_LAVA_MIN_Y else surface).append(p)
        here = block_cell(feet_pos(st))
        if surface:
            check_hazard(st, surface=True)
        for anchor in surface:
            if (bank := surface_bank(st, here, anchor)) is not None:
                return bank
        # Reserve the last cluster attempt for the mine if surface alternatives keep failing.
        buried = bool(underground and (cooling or not surface or attempt == _MAX_ANCHOR_CLUSTERS - 1))
        if buried:
            check_hazard(st)
            if (source := next((p for p in underground if _at_pool(st, here, p)
                                and observe_lava_source(ex, state, p)), None)) is not None:
                return confirm_bank(st, here, source)
            anchor = underground[0]
            reached = yield from walk_recorded_lava_route(
                ex, state, anchor, check_status=check_hazard, join_cache=join_cache,
            )
            st = state.st
            check_hazard(st)
            here = block_cell(feet_pos(st))
            if reached and _at_pool(st, here, anchor) and observe_lava_source(ex, state, anchor):
                card_hit("C-1204", "沿已登记矿道抵达地下岩浆池岸")
                return confirm_bank(st, here, anchor)
        elif surface and not cooling:
            anchor = surface[0]
        else:
            break

        def check_transit(status):
            check_hazard(status, surface=not buried)
            # Waypoints use the travel safety rules, not the casting footing whitelist.
            if status["pos"] != st["pos"] and not _at_pool(status, block_cell(feet_pos(status)), anchor):
                card_hit("C-1173", "岩浆池航段通过避险检查，不以施工站位拦截途中落点")

        # Keep the existing dry-bank travel for players already on the pool's level.
        # Never aim a surface pathfinder at a deep coordinate to descend.
        if not buried or abs(here[1] - anchor[1]) <= 2:
            try:
                health = state.hp
                card_hit("C-984", "走到已登记岩浆池边铸门")
                yield from walk_to_landmark_anchor(
                    ex, state, st, anchor, label=_LAVA, final_stands=lambda cur: _work_cells(anchor, cur),
                    # A surface leg uses C-1080's bounded hurt retry. Check its
                    # dry-land guard before moving without opting into strict stop-on-hurt handling.
                    before_leg=None if buried else lambda: check_transit(state.st),
                    check_status=check_transit if buried else None, cool_on_failure=False,
                )
            except (LandmarkRouteBlocked, NavRouteBlocked):
                st = state.st
                check_hazard(st, surface=not buried)
            else:
                st = state.st
                check_hazard(st, surface=not buried)
                here = block_cell(feet_pos(st))
                if buried:
                    if _at_pool(st, here, anchor) and observe_lava_source(ex, state, anchor):
                        return confirm_bank(st, here, anchor)
                elif (bank := surface_bank(st, here, anchor)) is not None:
                    if state.hp < health or state.last_hurt_at > hurt_at:
                        card_hit("C-1589", "地表赴池航段小伤后继续走到干燥池岸")
                    return bank
            blocked = _cool_landmark_route(state, st, anchor, dim, _LAVA, underground_lava=buried)
            cooling = False  # A new cooldown suppresses the next trip, not in-trip alternates.
        else:
            card_hit("C-1204", "地下岩浆未接通矿道，跳过跨层地表寻路")
            _cool_landmark_route(state, st, anchor, dim, _LAVA, underground_lava=True)
        misses[pool_keys.get(anchor, anchor)] = anchor
        sources.pop(anchor)
        for neighbor in _nearby_landmark_anchors(state, _LAVA, anchor, dimension=dim, underground_lava=buried):
            sources.pop(neighbor, None)
    for source in misses.values():
        memo.record_lava_failure(source, dimension=dim)
    if has_underground:
        raise LandmarkRouteBlocked(_LAVA, reason="地下岩浆未确认可通行矿道及干燥池岸")
    raise blocked or LandmarkRouteBlocked(_LAVA, cooling=True)
