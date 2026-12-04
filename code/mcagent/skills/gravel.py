"""Observed gravel faces, bounded flint recycling and on-route mining supplies."""
from __future__ import annotations

from math import cos, dist, sin
from time import monotonic, sleep

from ..cardhit import card_hit
from ..runtime import Replan
from .base import failure, rec
from .camp_plan import empty_slot_count
from .combat_control import check_preempted
from .field import _has_silk_touch, _slot_item, equip_item
from .food_forage import collect_visible_drops
from .items import AIR, bare
from .mining_terrain import mining_block, section_mining_blocks
from .nav import overlaps_player_aabb
from .nether_site import (
    FLUID, _above, _approach, _cell, _dimension, _flag, _ground, _grounded_status, _neighbors,
    _pos, _stable_block, _standing, _walk,
)
from .sightline import can_reach_block, eye_to_block_dist
from .t_common import scan_blocks
from .voxel_cache import track_local_mutation
from .world_memo import memo_for

_STOP = ("hurt", "death")
_DIG_MISS = {"dig_unconfirmed", "out_of_reach", "protected_region", "nothing_to_dig"}
_PLACE_MISS = {"no_support", "blocked_by_self", "target_occupied", "out_of_reach", "protected_region", "place_unconfirmed"}
_WET = FLUID | {"flowing_water", "flowing_lava"}
_REACH = 3.75
_RESERVE = 16
_ROLLS = 30


def has_ignition_material(state):
    return bool(state.count("flint") or state.count("flint_and_steel"))


def _fresh_inventory(ex, state):
    state.invalidate_inventory()
    return state.refresh_inventory(ex.client)


def _gravel_hand(row):
    # A non-tool item mines like an empty hand; leave the staircase pick's wear alone.
    return not _has_silk_touch(row) and (
        not row.get("durability") or bare(row.get("name")).endswith("_shovel")
    )


def _prepare_hand(ex, state):
    inv = state.refresh_inventory(ex.client)
    held = _slot_item(inv, "hand")
    if _gravel_hand(held):
        return True
    # /equip selects by name; don't select a name with an ambiguous Silk Touch instance.
    rows = [row for row in inv.get("items", ()) if row.get("count", 0) > 0]
    silk_names = {bare(row.get("name")) for row in rows if _has_silk_touch(row)}
    items = [name for row in rows if _gravel_hand(row)
             and (name := bare(row.get("name"))) and name not in silk_names]
    item = next((name for name in items if name.endswith("_shovel")), items[0] if items else None)
    if item is None:
        return False
    yield from equip_item(ex, state, item)
    return _gravel_hand(_slot_item(state.inventory, "hand"))


def _safe_pose(ex, state, before, result=None):
    after = state.refresh_status(ex.client, max_age_s=0)
    if ((result and (result.get("interrupted_by") or result.get("dimension_changed")))
            or _dimension(after) != _dimension(before) or not _standing(ex, after)
            or after.get("health", 20) < before.get("health", 20)
            or dist(_pos(after), _pos(before)) > 4):
        raise Replan("砾石作业后站位或安全状态变化，停止作业")
    return after


def gravel_face(ex, status, pos):
    """Side/bottom of a stack is work, not footing; check the six flood faces."""
    if (_cell(_pos(status))[::2] == pos[::2]
            or eye_to_block_dist(status, pos) > _REACH):
        return False
    faces = (*_neighbors(pos), _ground(pos), _above(pos))
    evidence = section_mining_blocks(ex, (pos, *faces), force=True)
    target = mining_block(ex, pos, force=True, snapshot=evidence)
    if bare(target.get("name")) != "gravel" or target.get("diggable") is False:
        return False
    for cell in faces:
        block = mining_block(ex, cell, force=True, snapshot=evidence)
        if not (name := bare(block.get("name"))) or name in _WET or _flag(block, "waterlogged"):
            return False
    return can_reach_block(ex, status, pos, reach=_REACH, reject_waterlogged=True, cache=evidence)


def dig_gravel(ex, state, status, pos, *, purpose, collect=True):
    """Return whether the server confirmed a break; the caller checks actual drops."""
    # Recheck both pose and terrain after any equipment step.
    if not (yield from _prepare_hand(ex, state)):
        return False
    current = _safe_pose(ex, state, status)
    if _cell(_pos(current)) != _cell(_pos(status)) or not gravel_face(ex, current, pos):
        return False
    try:
        with track_local_mutation(ex, state, pos, dimension=_dimension(status)):
            # §4.2: hand means KEEP the observed main hand, never auto-equip a Silk Touch shovel.
            result = ex.dig(list(pos), collect=collect, tool="hand", stop_on=_STOP, retries=0)
    except Replan as err:
        code, extra = failure(err)
        if code not in _DIG_MISS or "抢占" in str(err):
            raise
        yield rec("dig", pos=list(pos), purpose=purpose, error_code=code, error=extra)
        _safe_pose(ex, state, status)
        return False
    yield rec("dig", result, pos=list(pos), purpose=purpose)
    _safe_pose(ex, state, status, result)
    _fresh_inventory(ex, state)
    return bare(result.get("dug")) == "gravel" and not result.get("warning")


def _recycle_site(ex, status, cell):
    floor, head = _ground(cell), _above(cell)
    evidence = section_mining_blocks(ex, (floor, cell, head), force=True)
    return (not overlaps_player_aabb(_pos(status), cell)
            and all(bare(mining_block(ex, p, force=True, snapshot=evidence).get("name")) in AIR
                    for p in (cell, head))
            and _stable_block(mining_block(ex, floor, force=True, snapshot=evidence), stance=True)
            and can_reach_block(ex, status, floor, reach=_REACH, reject_waterlogged=True, cache=evidence))


def recycle_gravel(ex, state, dimension, *, remaining):
    """Consume an attempt per placement; only recycle a site if its drop was collected."""
    rejected = set()
    site = None
    while remaining and state.count("gravel") and not has_ignition_material(state):
        if not (yield from _prepare_hand(ex, state)):
            break
        st = state.refresh_status(ex.client, max_age_s=0)
        if _dimension(st) != dimension or not _standing(ex, st):
            raise Replan("没有安全的砾石放置站位")
        x, y, z = origin = _cell(_pos(st))
        yaw = st.get("yaw") or 0.0
        neighbors = sorted(_neighbors(origin), key=lambda p: (p[0] - x) * sin(yaw) + (p[2] - z) * cos(yaw))
        if site in neighbors:
            neighbors.remove(site)
            neighbors.insert(0, site)
        site = next((p for p in neighbors if p not in rejected and _recycle_site(ex, st, p)), None)
        if site is None:
            break
        before = state.count("gravel")
        remaining -= 1
        try:
            with track_local_mutation(ex, state, site, kind="place", dimension=dimension):
                result = ex.place("gravel", list(site), stop_on=_STOP, retries=0)
        except Replan as err:
            code, extra = failure(err)
            if code not in _PLACE_MISS or "抢占" in str(err):
                raise
            yield rec("place", pos=list(site), item="gravel", error_code=code, error=extra)
            _safe_pose(ex, state, st)
            _fresh_inventory(ex, state)
            rejected.add(site)
            continue
        yield rec("place", result, pos=list(site), item="gravel")
        current = _safe_pose(ex, state, st, result)
        _fresh_inventory(ex, state)
        if (state.count("gravel") < before and not has_ignition_material(state)
                and (yield from dig_gravel(ex, state, current, site, purpose="gather_flint"))):
            if state.count("flint"):
                card_hit("C-983", "背包砾石放下挖起刷出燧石")
                break
            if state.count("gravel") >= before:
                continue
        rejected.add(site)
    return remaining


def _pick_up_on_route(ex, state, status, before):
    """Allow one level pickup within three steps, then retrace to the mining stance."""
    epoch = ex._preempt_epoch
    origin = _cell(_pos(status))

    def approach(drop):
        cell = _cell(drop)
        if cell[1] != origin[1] or abs(cell[0] - origin[0]) + abs(cell[2] - origin[2]) > 3:
            return False
        route = _approach(ex, origin, cell)
        if route is None:
            return False
        check_preempted(ex, state, epoch)
        for step in _walk(ex, state, route, "overworld"):
            yield {**step, "reason": "gravel_pickup"}
        return True

    yield from collect_visible_drops(ex, state, {"gravel", "flint"}, deadline=monotonic() + 4,
                                     radius=4, max_targets=1, approach=approach)
    here = _cell(_pos(_safe_pose(ex, state, status)))
    if (state.count("gravel"), state.count("flint")) == before:
        # Vanilla drops may not be collectible for the first 10 ticks.
        check_preempted(ex, state, epoch)
        sleep(0.5)
        check_preempted(ex, state, epoch)
        _fresh_inventory(ex, state)
    if here != origin:
        route = _approach(ex, here, origin)
        if route is None:
            raise Replan("顺采砾石拾取后未确认回到原矿道的干燥路线")
        for step in _walk(ex, state, route, "overworld"):
            yield {**step, "reason": "gravel_pickup"}


class GravelSweep:
    """Per mining trip: inspect each landing once, never pursue gravel away from the route."""

    def __init__(self, *, for_obsidian=False):
        self._scanned = set()
        self._remaining = _RESERVE
        self._for_obsidian = for_obsidian
        self._last_scan = None

    def collect(self, ex, state, status, *, excluded=()):
        if _dimension(status) != "overworld" or not _grounded_status(status) or not status.get("pos") or state.in_safe_mode:
            return
        if self._for_obsidian and state.count("flint") and not state.count("flint_and_steel") and _standing(ex, status):
            yield from self._craft_on_route(ex, state)
        if (not self._remaining or has_ignition_material(state) or state.count("fire_charge")
                or state.count("gravel") >= _RESERVE or empty_slot_count(state) == 0):
            return
        origin = _cell(_pos(status))
        if self._for_obsidian and self._last_scan is not None and dist(self._last_scan, origin) < 3:
            return  # Neighboring treads share most of the scan volume.
        if origin in self._scanned:
            return
        self._scanned.add(origin)
        self._last_scan = origin
        hits = [hit for hit in scan_blocks(ex, ("gravel",), radius=3, limit=_RESERVE) if hit["name"] == "gravel"]
        if not hits:
            return
        status = state.st
        if _cell(_pos(status)) != origin or not _standing(ex, status):
            return
        memo = memo_for(state)
        for hit in hits:
            pos = tuple(hit["pos"])
            memo.record_seen("gravel", "gravel", pos, dimension="overworld", dist=hit.get("dist"))
        for hit in hits:
            if not self._remaining or has_ignition_material(state) or state.count("gravel") >= _RESERVE:
                break
            pos = tuple(hit["pos"])
            if pos in excluded or not origin[1] <= pos[1] <= origin[1] + 1:
                continue
            # No pickup into lower pockets or across an unverified gap in the return route.
            drop = (pos[0], origin[1], pos[2])
            if not _stable_block(mining_block(ex, _ground(drop), force=True), stance=True):
                continue
            self._remaining -= 1
            before = state.count("gravel"), state.count("flint")
            purpose = "obsidian_gravel" if self._for_obsidian else "mining_gravel"
            if (yield from dig_gravel(ex, state, status, pos, purpose=purpose, collect=False)):
                if (state.count("gravel"), state.count("flint")) == before:
                    yield from _pick_up_on_route(ex, state, status, before)
                if (state.count("gravel"), state.count("flint")) != before:
                    card_hit("C-983", "下矿途中顺手留砾石")
                    if self._for_obsidian:
                        card_hit("C-1077", "浇铸黑曜石途中顺手挖沙砾并拾取")
            status = state.st
            if state.count("flint") > before[1]:
                yield from self._craft_on_route(ex, state)

    def _craft_on_route(self, ex, state):
        before = state.count("flint_and_steel")
        yield from craft_igniter(ex, state)
        if self._for_obsidian and state.count("flint_and_steel") > before:
            card_hit("C-1077", "黑曜石途中用燧石与铁锭合成打火石")


def craft_igniter(ex, state):
    if not state.count("flint_and_steel") and state.count("flint") and state.count("iron_ingot"):
        from .iron_gear import CraftIronGear
        from ..loop.reserve import reservation_book_for

        craft = CraftIronGear(item="flint_and_steel")
        book = reservation_book_for(state)
        if book is not None and not book.can_reserve_plan(
            state, craft.goal, craft.material_plan(craft.args, state), craft_item="flint_and_steel",
        ):
            return
        if craft.can_start(state):
            yield from craft.run(ex, state)
            if state.count("flint_and_steel"):
                card_hit("C-983", "燧石到手立即合打火石")
