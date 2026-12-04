"""Short, reversible bucket-fishing swims. Never follow a fish under a roof."""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError, RequestDeadlineExceeded, request_deadline
from ..runtime import Replan
from . import nav_control as nav
from .base import failure, rec
from .escape import _find_dry_shore, escape_water_to_shore
from .field import scan_blocks, scan_entities
from .items import bare
from .night_shelter import _hostile_dist, is_night_pickaxe_window
from .sightline import (DIG_EYE_REACH, ENTITY_EYE_REACH, Cell, block_cell, can_reach_block,
                        eye_pos, eye_to_point_dist, ray_clear_to_point)
from .voxel_cache import voxel_cache_for

_MAX_SWIM = 10.0  # From a confirmed low shore, not from the last fish sighting.
_SEARCH_S = 60.0
_SWIM_REACH = 3.0  # Reserve a margin for drifting entities and native bucket interaction.
_DIVE_S = 5.0
_STOP = ("hurt", "death")
_WATER_SIGHT = nav._SWIM_CLEAR - {"bubble_column"}
_CAPTURE_MISS = {"no_such_entity", "out_of_reach", "cannot_interact"}


def _safe(state, st):
    hp = st.get("health")
    hostile = st.get("nearest_hostile")
    dist = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, dict) else None
    return (bare(st.get("dimension") or "overworld") == "overworld"
            and st.get("ready") is True and st.get("alive") is not False
            and st.get("is_day") is True and not is_night_pickaxe_window(st)
            and type(hp) in (int, float) and math.isfinite(hp) and hp >= 14
            and (not hostile or (dist is not None and dist > 16))
            and not any(st.get(k) for k in ("in_lava", "on_fire", "in_vehicle", "dimension_changing", "is_sleeping"))
            and not state.in_safe_mode and not state.safety_intent and not state.is_in_sealed_shelter()
            and not state.get_recent_hurt(max_age_s=6) and state.get_in_wall() is None)


@dataclass(slots=True)
class _Swim:
    scope: tuple[str, int, int]
    connection: int
    until: float
    dive_until: float
    active: bool = True


def fishing_surface_override(state, st) -> bool | None:
    """None leaves ordinary water policy alone; False is a live, breathable fishing swim."""
    swim = getattr(state, "_aquatic_swim", None)
    if swim is None or (swim.scope, swim.connection) != (state.world_scope(), state.connection_epoch):
        return None
    if not nav._wet(st):
        if not swim.active and st.get("on_ground") is True:
            del state._aquatic_swim
        return None
    now = monotonic()
    oxygen = st.get("oxygen")
    if (not swim.active or now >= swim.until or not _safe(state, st)
            or (type(oxygen) in (float, int) and oxygen <= max(6, state.config.oxygen_warn))):
        return True
    if st.get("submerged") and (now >= swim.dive_until or type(oxygen) not in (int, float)
                                or not math.isfinite(oxygen)):
        return True
    return False


@dataclass(frozen=True, slots=True)
class SwimSite:
    shore: Cell
    water_y: int


def _water_target(ex, site, target, dimension):
    x, y, z = block_cell(target)
    if nav._unit(site.shore, target)[2] > _MAX_SWIM or not site.water_y - 2 <= y <= site.water_y:
        return False
    # Check the column from the fish to its waterline. No following it into a deeper pocket.
    cells = [(x, h, z) for h in range(y, site.water_y + 2)]
    names = {}
    nav._read_names(ex, cells, names, dimension=dimension, opaque=False)
    return names[cells[-1]] in nav._OPEN and all(names[c] in nav._SURFACE_WATER for c in cells[:-1])


def _lane(ex, origin, target, site, dimension):
    dx, dz, distance = nav._unit(origin, target)
    return nav._surface_lane(ex, origin, dx, dz, distance, site.water_y, {}, dimension=dimension)[0]


def _dip_clear(ex, pos, dimension):
    y = math.floor(pos[1])
    cells = [(x, h, z) for x, z in nav._sweep(pos) for h in (y - 1, y)]
    names = {}
    nav._read_names(ex, cells, names, dimension=dimension, opaque=False)
    return all(names[c] in nav._SURFACE_WATER for c in cells)


def swim_site(ex, state, st, entity):
    if (not nav.available(ex) or not _safe(state, st)
            or not (state.count("bucket") or state.count("water_bucket"))):
        return None
    origin, target = st.get("pos"), entity["pos"]
    if not origin or nav._unit(origin, target)[2] > _MAX_SWIM or st.get("submerged"):
        return None
    dim = state.world_scope()[0]
    if nav.on_dry_ground(ex, st):
        shore = block_cell(origin)
    elif st.get("in_water") is True and st.get("submerged") is False:
        # Route travel can end with wet feet; only take over if a dry exit already exists.
        shore = _find_dry_shore(ex, st, voxel_cache_for(state), dim, set(), max_radius=4)
        if shore is None:
            return None
    else:
        return None
    launch = (shore[0] + 0.5, shore[1], shore[2] + 0.5)
    for water_y in (shore[1] - 1, shore[1] - 2):
        site = SwimSite(shore, water_y)
        if (_water_target(ex, site, target, dim) and _lane(ex, origin, target, site, dim)
                and (tuple(origin) == launch or (_lane(ex, launch, target, site, dim)
                                                  and _lane(ex, origin, launch, site, dim)))):
            return site
    return None


def shore_reachable(ex, st, entity, *, reach=ENTITY_EYE_REACH):
    target = entity["pos"]
    return (eye_to_point_dist(st, target) <= reach
            and ray_clear_to_point(ex, eye_pos(st), target, passable=_WATER_SIGHT))


def _nearby_source(ex, state, st):
    hits = scan_blocks(ex, state, "water", radius=4, limit=12)["blocks"]
    col = block_cell(st["pos"])[::2]
    return next((p for hit in hits if (p := tuple(hit["pos"]))[::2] != col
                 and (hit.get("properties") or {}).get("level") in (None, 0, "0")
                 and can_reach_block(ex, st, p, reach=DIG_EYE_REACH, passable=_WATER_SIGHT)), None)


def catch_from_water(ex, state, site, entity, species, live, buckets):
    """Own intentional entry until a dry landing; cancellation merely hands back to Safety."""
    started = monotonic()
    deadline = started + _SEARCH_S
    scope, connection, epoch = state.world_scope(), state.connection_epoch, ex._preempt_epoch
    swim = _Swim(scope, connection, deadline + 20, started + _DIVE_S)
    before = sum(state.count(item) for item in buckets)
    captured = False
    landed = False
    target_id = entity["id"]
    stop_reason = "水中目标超出已核验的近岸区域或已离开"

    def same_world():
        return (scope, connection, epoch) == (state.world_scope(), state.connection_epoch, ex._preempt_epoch)

    def still_safe(st):
        latest = state.st
        return (same_world() and _safe(state, latest) and latest.get("pos") is not None
                and math.dist(latest["pos"], st["pos"]) <= 0.25
                and latest.get("submerged") == st.get("submerged"))

    def interact(limit, item, **target):
        try:
            with request_deadline(limit, monotonic):
                receipt = ex.interact(item=item, stop_on=_STOP, retries=0, **target)
        except (ApiError, Replan, RequestDeadlineExceeded) as exc:
            code = "deadline" if isinstance(exc, RequestDeadlineExceeded) else failure(exc)[0]
            yield rec("interact", item=item, error_code=code, **target)
            raise
        yield rec("interact", receipt, item=item, **target)
        return receipt

    def chase():
        nonlocal captured, stop_reason
        stalled = 0
        previous = None
        while monotonic() < deadline:
            st, pos = nav._observe(ex, state)
            if not same_world() or pos is None or not _safe(state, st):
                return
            now = monotonic()
            if now >= deadline:
                break
            submerged = bool(st.get("submerged"))
            oxygen = st.get("oxygen")
            if not submerged:
                swim.dive_until = now + _DIVE_S
            elif (type(oxygen) not in (int, float) or not math.isfinite(oxygen)
                  or oxygen <= max(6, state.config.oxygen_warn) or now >= swim.dive_until):
                return  # Safety owns low oxygen or an expired dive.
            breathe = submerged and (oxygen <= 10 or now + 1.5 >= swim.dive_until)
            if not breathe:
                rows = scan_entities(ex, state, species, radius=math.ceil(_MAX_SWIM + 4))["entities"]
                ent = next((row for row in rows if row.get("id") == target_id and live(row)), None)
                if ent is None or not _water_target(ex, site, ent["pos"], scope[0]):
                    return
                if (state.count("water_bucket") and nav._wet(st)
                        and math.dist(pos, ent["pos"]) <= _SWIM_REACH
                        and shore_reachable(ex, st, ent, reach=_SWIM_REACH)):
                    if not still_safe(st):
                        return
                    if previous == (tuple(pos), tuple(ent["pos"])):
                        return  # Do not spam an unchanged failed interaction.
                    previous = (tuple(pos), tuple(ent["pos"]))
                    limit = min(deadline, swim.dive_until - 1) if submerged else deadline
                    try:
                        with request_deadline(limit, monotonic):
                            ex.look(entity_id=target_id)
                        if not still_safe(st):
                            return
                        receipt = yield from interact(limit, "water_bucket", entity_id=target_id)
                    except (ApiError, Replan) as exc:
                        code, extra = failure(exc)
                        if code not in _CAPTURE_MISS or extra.get("cause") or not same_world():
                            raise
                    else:
                        state.refresh_inventory(ex.client)
                        captured = sum(state.count(item) for item in buckets) > before
                        if captured or receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                            return
                    continue
                if not state.count("water_bucket") and not submerged and (source := _nearby_source(ex, state, st)):
                    if not still_safe(st):
                        return
                    receipt = yield from interact(deadline, "bucket", pos=list(source))
                    state.refresh_inventory(ex.client)
                    if not state.count("water_bucket") or receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                        return
                    continue
                dx, dz, distance = nav._unit(pos, ent["pos"])
                if distance < 1.25:
                    if (not nav._wet(st) or pos[1] < site.water_y - 1 or type(oxygen) not in (int, float)
                            or oxygen <= 10 or not _dip_clear(ex, pos, scope[0])
                            or not nav._can_surface_jump(ex, pos, _WATER_SIGHT, dimension=scope[0])):
                        breathe = submerged
                        if not breathe:
                            return
                    else:
                        # Dip in place, never advance deeper under the surface.
                        keys = dict(sneak=True, ms=300)
                elif submerged:
                    breathe = True
                else:
                    keys = dict(forward=True, jump=nav._wet(st), yaw=math.atan2(-dx, -dz), ms=350)
                    if not nav._surface_lane(ex, pos, dx, dz, 2.2, site.water_y, {}, dimension=scope[0])[0]:
                        return
            if breathe:
                if not nav._can_surface_jump(ex, pos, _WATER_SIGHT, dimension=scope[0]):
                    return
                keys = dict(jump=True, ms=400)
            if monotonic() + keys["ms"] / 1000 >= min(deadline, swim.dive_until if submerged else deadline):
                break
            if not still_safe(st):
                return
            if keys.get("sneak"):
                card_hit("C-1252", "目标眼距仍不足，在已核验水柱内原地短潜")
            if not (yield from nav._pulse(ex, "aquatic_fishing", stop_on=_STOP, **keys)):
                return
            after_st, after = nav._observe(ex, state)
            if not nav._wet(st) and nav._wet(after_st):
                card_hit("C-1252", "白天从有可核验退路的近岸主动下水捞取水生生物")
            stalled = stalled + 1 if after is None or math.dist(pos, after) < 0.08 else 0
            if stalled >= 2:
                return
        if monotonic() >= deadline - 0.4:
            stop_reason = "水中捕捉达到 60 秒预算"

    state._aquatic_swim = swim
    try:
        if nav._wet(state.st):
            card_hit("C-1252", "白天从已有干岸退路的可呼吸浅水接管捞取")
        try:
            yield from chase()
        except RequestDeadlineExceeded:
            stop_reason = "水中捕捉达到动作截止时间"
        except (ApiError, Replan) as exc:
            if not same_world() or failure(exc)[0] not in ("network", "timeout"):
                raise
            stop_reason = "水中操作回执丢失"
        if not same_world():
            raise Replan("水中捞取已被抢占或世界已变化")
        st, _ = nav._observe(ex, state)
        # Finish a short dive vertically before handing off to the nearest-bank routine.
        for _ in range(3):
            if not same_world() or not st.get("submerged"):
                break
            pos = st.get("pos")
            if (not pos or st.get("in_lava") or state.get_in_wall() is not None
                    or not nav._can_surface_jump(ex, pos, _WATER_SIGHT, dimension=scope[0])):
                break
            if not (yield from nav._pulse(ex, "aquatic_fishing_breathe", jump=True, ms=400, stop_on=_STOP)):
                break
            st, _ = nav._observe(ex, state)
        if same_world() and nav._wet(st):
            card_hit("C-1252", "水中已捕捉或停止追踪，立即寻最近干岸")
            yield from escape_water_to_shore(ex, state, max_steps=12)
        landed = same_world() and nav.on_dry_ground(ex, state.st)
        if not landed:
            raise Replan("主动捞鱼后未确认登岸，交由安全脱险")
        if not captured:
            raise Replan(stop_reason)
    finally:
        swim.active = False
        if landed and getattr(state, "_aquatic_swim", None) is swim:
            del state._aquatic_swim
