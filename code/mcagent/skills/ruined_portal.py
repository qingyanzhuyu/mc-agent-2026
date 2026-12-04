"""Daylight supply trips to known Overworld ruined portals."""
from __future__ import annotations

from functools import partial
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import nav, sightline
from .base import failure, rec
from .field import place_block
from .items import AIR, bare
from .landmark_nav import LandmarkRouteBlocked, pending_landmark_route, walk_to_landmark_anchor
from .structure_loot import RUINED_PORTAL_CHEST_LOOTED, _LootTrip, _Site, _adjacent, _local_miss, _portal_loot_sites, _surface
from .voxel_cache import get_cached_blocks
from .world_memo import memo_for

_KIND = "ruined_portal"
_RANGE = 160
_MAX_SURFACE_DROP = 32
_CHEST_PRIORITY = ("obsidian", "flint_and_steel", "fire_charge", "flint", "gold_ingot", "gold_block", "golden_apple")
_HOT = {"lava", "flowing_lava", "magma_block"}
_SUPPORT = (nav._HOP_SUPPORT | {"snow_block"}) - {"netherrack", "magma_block"}
_CAP_BLOCKS = ("cobblestone", "cobbled_deepslate", "stone", "dirt", "andesite", "granite", "diorite", "tuff")


def ruined_portal_site(state, st=None, *, need_chest=True, need_frame=False):
    if not (need_chest or need_frame):
        return None
    st = state.snapshot() if st is None else st
    if not _surface(state, st, ruined_portal=True):
        return None
    memo = memo_for(state)
    looted = _portal_loot_sites(memo, include_chests=not need_frame)
    saved = pending_landmark_route(state, _KIND, _KIND)
    nearest, distance = None, _RANGE
    for cell in memo.landmarks(_KIND):
        # Radar can register a deep cave portal from above the surface.
        if st["pos"][1] - cell[1] > _MAX_SURFACE_DROP:
            continue
        if any(_Site(_KIND, cell).same_area(prior) for prior in looted) or memo.is_blocked(cell, category="landmark"):
            continue
        reach = sightline.eye_to_block_dist(st, cell)
        if saved is not None and cell == saved.anchor and reach <= _RANGE:
            return cell
        if reach <= distance:
            nearest, distance = cell, reach
    return nearest


def _dry_floor(ex, st):
    cell = sightline.block_cell(st["pos"])
    blocks = get_cached_blocks(ex, nav._hop_stance(cell), force=True)
    return nav._dry_stance(blocks, cell, support=_SUPPORT)


def _cap_chest_lava(trip, chest):
    """Cover adjacent hot cells from a dry stance, without placing into unreconciled liquid."""
    ex, state = trip.ex, trip.state
    st = trip.status()
    if not _dry_floor(ex, st):
        return False
    x, y, z = chest
    sides = _adjacent(chest)[2:]
    hot_candidates = (*sides, *((nx, y - 1, nz) for nx, _, nz in sides), (x, y - 1, z))
    blocks = get_cached_blocks(ex, hot_candidates, force=True)
    names = {p: bare(blocks.get(p, {}).get("name")) for p in hot_candidates}
    if not all(names.values()):
        return False
    covers = set()
    for cell, name in names.items():
        if name not in _HOT:
            continue
        hx, hy, hz = cell
        cover = hx, hy + 1, hz
        if cover != chest:  # The chest itself already covers the block directly below it.
            covers.add(cover)
    for cover in sorted(covers):
        neighbors = _adjacent(cover)
        blocks = get_cached_blocks(ex, (cover, *neighbors), force=True)
        name = bare(blocks.get(cover, {}).get("name"))
        if name in _SUPPORT and not nav._wet_block(blocks[cover]):
            continue
        if name in _HOT and (cover[0], cover[1] + 1, cover[2]) in covers:
            continue  # Two hot blocks in the same column only need a cover at the top.
        st = trip.status()
        item = next((item for item in _CAP_BLOCKS if state.count(item)), None)
        if (not item or name not in AIR - {"void_air"} or nav.overlaps_player_aabb(st["pos"], cover)
                or sightline.eye_to_block_dist(st, cover) > sightline.STATION_EYE_REACH
                or not any((bare((block := blocks.get(p, {})).get("name")) in _SUPPORT
                            or (p == chest and bare(block.get("name")) == "chest"))
                           and not nav._wet_block(block)
                           and trip.reach(st, p, sightline.STATION_EYE_REACH) for p in neighbors)):
            return False
        yield from place_block(ex, state, item, cover, check_status=trip.check_status)
        card_hit("C-989", "开废弃门箱前盖住邻侧岩浆或岩浆块")
    return trip.reach(trip.status(), chest, sightline.STATION_EYE_REACH)


def visit_ruined_portal(ex, state, *, need_chest=True, need_frame=False):
    """Travel to a site, search its chests if needed, and return the guarded work site."""
    st = state.refresh_status(ex.client, max_age_s=0)
    cell = ruined_portal_site(state, st, need_chest=need_chest, need_frame=need_frame)
    if cell is None:
        return None
    site = _Site(_KIND, cell)
    trip = _LootTrip(ex, state, site, st, support=_SUPPORT)
    trip.deadline = monotonic() + 105
    memo = memo_for(state)
    chest_already_searched = need_frame and any(
        site.same_area(prior) for prior in _portal_loot_sites(memo, include_chests=True, include_frames=False)
    )
    if need_chest and not chest_already_searched:
        card_hit("C-989", "去已知废弃门开箱取料")
    try:
        saved = pending_landmark_route(state, _KIND, _KIND)
        resuming = saved is not None and saved.anchor == cell
        if resuming or sightline.eye_to_block_dist(st, cell) > 4 or not _dry_floor(ex, st):
            if resuming:
                card_hit("C-1351", "废弃门避险结束后续走同一锚点")
            # Let LandmarkTravelPaused reach the loop; None would start fallback work in danger.
            yield from walk_to_landmark_anchor(ex, state, st, cell, label=_KIND, surface=True, resume_key=_KIND,
                                              surface_support=_SUPPORT,
                                              follow_surface_grade=True,
                                              check_status=partial(trip.check_status, grounded=False))
    except (LandmarkRouteBlocked, nav.NavRouteBlocked) as exc:
        after = trip.status()  # Do not cool a route or fall through when hurt/preempted.
        if not isinstance(exc, LandmarkRouteBlocked):
            memo.mark_unreachable(cell, category="landmark", error_code="ruined_portal_route", cooldown_s=120)
        yield rec("ruined_portal_route_blocked", cell=list(cell), from_pos=list(st["pos"]),
                  dist=round(sightline.eye_to_block_dist(after, cell), 1), error=repr(exc),
                  cause=repr(exc.__cause__) if exc.__cause__ is not None else None)
        return None
    trip.deadline = monotonic() + 120  # Allow time for diamond-tier frame mining as well as the chest.
    if not _dry_floor(ex, trip.status()):
        raise Replan("废弃门附近未确认安全干燥落脚")
    if chest_already_searched:
        card_hit("C-1104", "回到搜过箱的废弃门，只检查门框")
        return trip
    if not need_chest:
        return trip

    chests = trip.scan(("chest",), 24, radius=16)
    drained = True
    for chest in chests:
        if trip.owned(chest, "chest"):
            continue
        try:
            empty, full = yield from trip.loot_chest(chest, priority=_CHEST_PRIORITY,
                                                     prepare=partial(_cap_chest_lava, trip))
            drained &= empty
            if full:
                break
        except (ApiError, Replan) as exc:
            if not _local_miss(exc):
                raise
            drained = False
            yield rec("loot_chest_skip", pos=list(chest), error_code=failure(exc)[0])
    if drained and len(chests) < 24:
        memo.record_landmark(RUINED_PORTAL_CHEST_LOOTED, cell)
        card_hit("C-1104", "箱子已搜完或未发现，只标记搜箱完成")
    else:
        memo.mark_unreachable(cell, category="landmark", error_code="ruined_portal_chest_pending", cooldown_s=120)
    return trip
