"""Daylight migration from a confirmed barren coast to an observed resource shore."""
from __future__ import annotations

import math
from time import monotonic

from ..cardhit import card_hit
from ..runtime import Replan, safety_proximity_hostile
from .base import Skill, failure, rec
from .items import standing_cells
from .nav_control import _sweep, on_dry_ground
from .night_shelter import hostile_clear, is_night_shelter_window, safe_for_night_work
from .ocean_departure import (
    _DIRECTIONS, _MISS_CODES, _STOP, _isolated_waterline_log, _landed, _lane, _position, _route, _rows,
    _standable, _threats, _wet,
)
from .ocean_surface import SEA_SURFACE_Y, deep_ocean_surface_keys
from .registry import register
from .scout_terrain import bridge_water_gap, dry_land_waypoint
from .sightline import block_cell
from .surface_return import is_underground
from .world_memo import ALL_LOG_BLOCKS, BARREN_MIGRATION_RANGE, is_tree_support, memo_for

_MIN_MOVE = 12
_MAX_TIME_S = 180
_ROUTE = "barren_migration"
_GRASS = ("grass_block",)


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _center(cell):
    return cell[0] + 0.5, cell[1], cell[2] + 0.5


def _safe(state, st, *, in_progress=False):
    from ..loop.wood_migration import _daytime, can_swim

    if (_daytime(state) is not True or is_night_shelter_window(st) or state.in_safe_mode
            or state.safety_intent or state.active_escape_intent or state.get_in_wall() is not None
            or state.is_in_sealed_shelter() or state.get_recent_hurt(max_age_s=3)
            or st.get("ready") is not True or st.get("alive") is False or state.hp <= 0
            or any(st.get(k) for k in ("in_lava", "in_vehicle", "on_fire", "is_sleeping", "dimension_changing"))):
        return False
    if _wet(st):
        return can_swim(state, st, in_progress=in_progress)
    if st.get("on_ground") is not True:
        return False
    if st.get("food", 20) >= 18 and state.hp < 10:
        return False  # Keep the existing wait-for-regeneration opportunity.
    hostile = safety_proximity_hostile(state, st)
    return (safe_for_night_work(state, st, clear_dist=12, min_hp=0)
            and (not hostile or hostile_clear({**st, "nearest_hostile": hostile}, 12)))


def startup_wood_safe(state, st, *, in_progress=False):
    return (state.hp >= 14 and (in_progress or not _wet(st))
            and _safe(state, st, in_progress=in_progress))


def _dry_lane(view, pos, dx, dz, reach):
    """Require dry footing and headroom across the whole swept strip, not just the endpoint."""
    y = math.floor(pos[1])
    columns = _sweep(pos, dx, dz, reach)
    cells = [(x, y + dy, z) for x, z in columns for dy in (0, -1, 1)]
    names = view.prefetch_names(standing_cells(cells))
    return all(any(_standable(names, (x, y + dy, z)) for dy in (0, -1, 1)) for x, z in columns)


def _select_lead(client, view, memo, pos, source):
    from ..loop.wood_migration import remembered_wood

    origin = _center(source)

    def eligible(cell, minimum, min_y):
        dist = _distance(origin, _center(cell))
        return (cell[1] >= min_y and minimum <= dist < BARREN_MIGRATION_RANGE
                and not memo.is_blocked(cell, category=_ROUTE))

    logs = (block_cell(p) for row in _rows(client, ALL_LOG_BLOCKS, 128, 64) if (p := _position(row)) is not None)
    known = (cell for cell in remembered_wood(memo, pos) if _distance(pos, cell) > 64)
    trees = {cell for cells in (logs, known) for cell in cells if eligible(cell, _MIN_MOVE, SEA_SURFACE_Y)}
    for cell in sorted(trees, key=lambda cell: (_distance(pos, _center(cell)), cell)):
        if cell[1] > SEA_SURFACE_Y + 2 or not _isolated_waterline_log(view, cell[0], cell[2]):
            return _center(cell)
    if (arrival := memo.barren_migration_arrival(source)) is not None and eligible(arrival, _MIN_MOVE, SEA_SURFACE_Y):
        return _center(arrival)
    grass = (block_cell(p) for row in _rows(client, _GRASS, 128, 32) if (p := _position(row)) is not None)
    return min((_center(cell) for cell in grass if eligible(cell, 96, SEA_SURFACE_Y - 1)),
               key=lambda p: (_distance(pos, p), p), default=None)


def _dry_landing(view, pos):
    if not _landed(view, pos):
        return None
    x, y, z = block_cell(pos)
    floor = view.prefetch_names(((x, y - 1, z),)).get((x, y - 1, z))
    return floor if floor and not is_tree_support(floor) else None


def _resource_landing(client, view, pos, origin):
    if _distance(pos, origin) < _MIN_MOVE or not (floor := _dry_landing(view, pos)):
        return False
    for row in _rows(client, ALL_LOG_BLOCKS, 16, 16):
        if (p := _position(row)) is None or p[1] < SEA_SURFACE_Y:
            continue
        target = _center(block_cell(p))
        d = _distance(pos, target)
        if abs(p[1] - pos[1]) <= 8 and (d <= 1.5 or _dry_lane(
            view, pos, (target[0] - pos[0]) / d, (target[2] - pos[2]) / d, max(0.5, d - 1.5),
        )):
            return True
    return floor == "grass_block" and _distance(pos, origin) >= 96


def _course(view, pos, dx, dz, left, threats, *, wet, swim, pulse, exploring, segment_clear=None):
    def guarded(lane):
        if segment_clear is None:
            return lane
        return lambda view, pos, a, b, reach: (
            segment_clear(pos, (pos[0] + a * reach, pos[1], pos[2] + b * reach))
            and lane(view, pos, a, b, reach)
        )

    dry_lane, swim_lane = guarded(_dry_lane), guarded(_lane)
    # Prefer an advancing dry route; don't parallel an entire shore if a verified crossing exists.
    side_offsets = (2, -2, 3, -3, 4) if exploring else (2, -2)
    for offsets in ((0, 1, -1), side_offsets):
        if not wet:
            for length in ((3.0,) if pulse else (10.0, 6.0, 3.0)):
                reach = min(length, left)
                if (route := _route(view, pos, dx, dz, reach, threats, offsets=offsets, lane=dry_lane)) is not None:
                    return *route, reach, False
        if swim:
            for length in ((3.0,) if pulse else (24.0, 8.0, 3.0)):
                reach = min(length, left)
                if (route := _route(view, pos, dx, dz, reach, threats, offsets=offsets, lane=swim_lane)) is not None:
                    return *route, reach, True
    return None


@register
class RelocateBarrenArea(Skill):
    name = "relocate_barren_area"
    description = "白天离开缺木缺粮的旧海岸，在安全资源岸建立新据点"
    goal = "explore:barren_migration"
    cooldown_s = 25.0

    @classmethod
    def blocked(cls, state):
        st = state.st
        if (state.terrain_view is None or state.world_scope()[0] != "overworld" or state.inventory_dirty
                or (pos := _position(st)) is None):
            return "未确认需要搬离的贫瘠区"
        memo = memo_for(state)
        if (startup := memo.startup_wood_plan) is not None:
            from ..loop.wood_migration import STARTUP_WOOD_RANGE

            if (memo.get_camp() is not None or not startup_wood_safe(state, st)
                    or is_underground(state)):
                return "开局选址需要安全白天、未建营的干地"
            if _distance(pos, startup[0]) >= STARTUP_WOOD_RANGE - 1 or memo.crosses_void_edge(pos, _center(startup[1])):
                return "开局密林方向超距或经过已知虚空边缘"
            return ""
        if (origin := memo.barren_migration_origin(pos)) is None:
            return "未确认需要搬离的贫瘠区"
        if not _safe(state, st) or (not _wet(st) and is_underground(state)):
            return "搬家需要白天、安全干地或可安全续游的水面"
        if _distance(pos, _center(origin)) >= BARREN_MIGRATION_RANGE - 1:
            return "已达到本次搬家的水平距离上限"
        return ""

    def run(self, ex, state):
        memo = memo_for(state)
        startup = memo.startup_wood_plan
        try:
            yield from self._travel(ex, state, memo, startup)
        finally:
            if startup is not None:
                memo.finish_startup_wood_migration()

    def _travel(self, ex, state, memo, startup):
        from ..loop.wood_migration import (
            STARTUP_WOOD_MIN_LOGS, STARTUP_WOOD_RANGE, Waterline, can_swim, startup_wood_logs,
        )

        st = state.refresh_status(ex.client, max_age_s=0)
        if reason := self.blocked(state):
            raise Replan(reason)
        view = state.terrain_view
        pos = _position(st)
        if startup is None:
            source = memo.barren_migration_origin(pos)
            origin = _center(source)
            memo.start_barren_migration(source)
            max_range, lead, safe = BARREN_MIGRATION_RANGE, None, _safe
        else:
            origin, lead_cell = startup
            max_range, lead, safe = STARTUP_WOOD_RANGE, _center(lead_cell), startup_wood_safe

        def land_segment_clear(here, target):
            return _distance(origin, target) < max_range and not memo.crosses_void_edge(here, target)
        scope, epoch = state.world_scope(), ex._preempt_epoch
        start = pos
        limit = monotonic() + _MAX_TIME_S
        scan_at = progress = last_density_scan = 0.0
        stalls = 0
        pulse = False
        waterline = Waterline(ex, state, scope[0], radius=14)
        missed_dry_hops = set()

        def check():
            if state.world_scope() != scope or ex._preempt_epoch != epoch or not safe(state, st, in_progress=True):
                raise Replan("搬家遇险或已入夜，保留路线待安全后续行")

        while monotonic() < limit and progress < max_range:
            check()
            wet = _wet(st)
            if startup is not None:
                if not land_segment_clear(pos, lead):
                    raise Replan("密林方向经过已知虚空边缘或超出开局搬家范围")
                if not wet and progress >= last_density_scan + 1:
                    last_density_scan = progress
                    logs = startup_wood_logs(ex.client, pos)
                    nearby = sum(not memo.crosses_void_edge(pos, _center(cell)) for cell in logs)
                    if nearby >= STARTUP_WOOD_MIN_LOGS and _dry_landing(view, pos):
                        check()
                        memo.finish_startup_wood_migration(pos)
                        card_hit("C-1168", "复查干地周围32格的原木密度达标，登记开局据点")
                        return
            elif not wet and (lead is None or _distance(pos, lead) <= 16) and _resource_landing(ex.client, view, pos, origin):
                check()
                memo.finish_barren_migration(source, pos)
                card_hit("C-1149", "核验资源岸干地，完成迁移并将落脚地登记为新据点")
                return
            left = max_range - max(_distance(pos, origin), progress) - (0.5 if startup is not None else 0)
            if left < 1:
                break
            if startup is None and progress >= scan_at:
                lead = _select_lead(ex.client, view, memo, pos, source)
                scan_at = progress + 24
                if lead is not None:
                    card_hit("C-1149", "按当前观测与台账选择最近林岸或草地航向")
            dry_fallback = False

            if st.get("submerged"):
                keys = deep_ocean_surface_keys(view, pos)
                if keys is None:
                    raise Replan("搬家途中潜水，交回上浮避险")
                op, args = "control", dict(keys)
            else:
                target = lead if lead is not None else pos
                dx, dz = target[0] - pos[0], target[2] - pos[2]
                distance = math.hypot(dx, dz)
                if distance < 1:
                    dx, dz = pos[0] - origin[0], pos[2] - origin[2]
                    norm = math.hypot(dx, dz)
                    dx, dz = (dx / norm, dz / norm) if norm > 1 else _DIRECTIONS[0]
                else:
                    dx, dz = dx / distance, dz / distance
                    left = min(left, max(3, distance))
                swim = (wet or pos[1] <= SEA_SURFACE_Y + 2) and can_swim(state, st)
                course = _course(view, pos, dx, dz, left, _threats(ex.client), wet=wet, swim=swim, pulse=pulse,
                                 exploring=lead is None and _distance(start, pos) < 2,
                                 segment_clear=land_segment_clear if startup is not None else None)
                if course is None:
                    waypoint = None
                    if not wet and on_dry_ground(ex, st):
                        waypoint = dry_land_waypoint(
                            ex, state, pos, (dx, dz), waterline, left=min(left, 11),
                            excluded=missed_dry_hops, segment_clear=land_segment_clear,
                        )
                        if waypoint is None:
                            waypoint = yield from bridge_water_gap(
                                ex, state, pos, (dx, dz), segment_clear=land_segment_clear,
                            )
                            st = state.refresh_status(ex.client, max_age_s=0)
                            check()
                    if waypoint is None:
                        if lead is not None and swim:
                            memo.mark_unreachable(block_cell(lead), category=_ROUTE, error_code="no_verified_lane")
                        raise Replan("没有已核验的安全岸路或可航水道")
                    card_hit("C-1587", "搬家无已核验岸路，改向短程已观察干地落点寻路")
                    dry_fallback = True
                    op, args = "move_to", dict(pos=waypoint, rng=0, allow_partial=True, retries=0)
                else:
                    a, b, reach, swimming = course
                    if swimming and not wet and startup is None:
                        card_hit("C-1149", "干路不通且通过涉水安全门槛，沿已核验航道离岸")
                    if pulse:
                        op, args = "control", dict(forward=True, jump=True, yaw=math.atan2(-a, -b), pitch=0,
                                                   ms=min(600, int((reach - 0.15) * 150)))
                    else:
                        op, args = "move_to", dict(x=pos[0] + reach * a, z=pos[2] + reach * b,
                                                   rng=0, allow_partial=True, retries=0)

            check()
            remaining = limit - monotonic()
            if remaining < 0.05:
                break
            if op == "move_to":
                args["timeout"] = min(6, remaining)
            else:
                args["ms"] = min(args["ms"], int(remaining * 1000))
            miss = False
            try:
                result = getattr(ex, op)(**args, stop_on=_STOP)
            except Replan as err:
                code, _ = failure(err)
                if op != "move_to" or code not in _MISS_CODES:
                    raise
                miss = True
                yield rec(op, error_code=code, **args)
            else:
                yield rec(op, result, **args)
                if result.get("interrupted_by") or result.get("dimension_changed"):
                    raise Replan("搬家动作被安全层中断")
            before = st
            st = state.refresh_status(ex.client, max_age_s=0)
            check()
            after = _position(st)
            if after is None or st.get("health", 20) < before.get("health", 20):
                raise Replan("没有可信的安全搬家落点")
            moved = _distance(pos, after)
            if startup is not None and (progress + moved > max_range or not land_segment_clear(pos, after)):
                raise Replan("开局搬家落点超距或接近已知虚空边缘")
            if dry_fallback and (not land_segment_clear(pos, after) or _wet(st) or not _dry_landing(view, after)):
                raise Replan("陆路外迁未确认安全干地落脚")
            if dry_fallback and (miss or moved < 0.3):
                missed_dry_hops.add(block_cell(waypoint))
            toward = lead is None or _distance(after, lead) < _distance(pos, lead) - 0.2
            surfaced = before.get("submerged") and (not st.get("submerged") or after[1] > pos[1] + 0.2)
            stalls = 0 if surfaced or (moved >= 0.3 and toward) else stalls + 1
            if stalls >= 3:
                if lead is not None:
                    memo.mark_unreachable(block_cell(lead), category=_ROUTE, error_code="no_migration_progress")
                raise Replan("搬家连续三步未接近资源岸，暂避当前路线")
            progress += moved
            pos = after
            pulse = op == "move_to" and (miss or moved < 0.3)
        if startup is not None:
            raise Replan("开局搬家达到时间或距离上限，回到常规开局")
        raise Replan("搬家达到本次时间或距离预算，保留已知贫瘠区")
