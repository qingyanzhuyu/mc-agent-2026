"""Long-range dry access to remembered Overworld lava, shared by bucket and casting work."""
from __future__ import annotations

from math import dist, hypot
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure
from .items import NAV_FAIL_CODES, SOLID_SUPPORT, bare, total_placeable
from .lava_mine_route import walk_recorded_lava_route
from .lava_tunnel import lava_underground
from .mine_return import is_underground_in_mine, record_mine_trail, recorded_mine_waypoints
from .mine_shaft import (
    horizontal_step, navigate_to_shaft, plug_descent_fluids, safe_horizontal_cell, saved_shaft_route, shaft_waypoints,
)
from .mine_shelter import _picks
from .mining import CARDINALS, MineStepUnsafe, _mine_column_cells, dry_footing, mine_step, safe_mine_column
from .mining_terrain import mining_block
from .nav import NavRouteBlocked
from .night_shelter import is_night_shelter_window, mine_side_trip_seals, safe_for_night_work, shelter_at_stance
from .reach_check import _protected
from .sightline import block_cell, can_reach_block
from .world_memo import is_lava_bucket_source, memo_for

_CATEGORY = "lava_expedition"
_COOLDOWN = 600.0
_RADIUS = 128
_MAX_SECONDS = 175.0
_DETOUR_STEPS = 8
_MIN_HP = 14
_MIN_FOOD = 6
_SEAL_RESERVE = 2
_ROUTE_FAILURES = frozenset(NAV_FAIL_CODES) | {"protected_region", "dig_unconfirmed", "out_of_reach"}
_RECENT_MISSES = WeakKeyDictionary()


class _RouteMiss(Replan):
    pass


def expedition_cooling(memo, source):
    return memo.is_blocked(source, category=_CATEGORY, error_code="deep_lava_cooldown",
                           unreachable_cooldown_s=_COOLDOWN)


def _memo_sources(memo, here):
    for category in ("lava_source", "lava"):
        for entry in memo.query(category):
            pos = entry.pos
            if (entry.block == "lava" and -64 <= pos[1] <= 0
                    and hypot(here[0] - pos[0], here[2] - pos[2]) <= _RADIUS
                    and not expedition_cooling(memo, pos)):
                yield pos, category != "lava_source"


def has_memo_lava_expedition(state, status):
    return (bare(status.get("dimension")) == "overworld" and bool(_picks(state, _SEAL_RESERVE + 1))
            and next(_memo_sources(memo_for(state), block_cell(status["pos"])), None) is not None)


def _saved_route(state, memo):
    shaft = memo.get_mine_shaft()
    return saved_shaft_route(shaft) or (shaft_waypoints(state, shaft, target_y=-64) if shaft else [])


def _leads(state, status, excluded):
    here = block_cell(status["pos"])
    memo = memo_for(state)
    route = _saved_route(state, memo)
    tails = [block_cell(trail[-1]) for trail in recorded_mine_waypoints(state) if trail]
    leads = {}
    for pos, tentative in _memo_sources(memo, here):
        if pos not in excluded:
            leads.setdefault(pos, tentative)
    if not leads:
        return [], route
    # Prefer a short new cut from a reached mine depth over raw distance from the surface.
    starts = [here, *tails, *route]
    return sorted(leads, key=lambda p: (leads[p], min(dist(t, p) for t in starts), dist(here, p), p)), route


def _underground(ex, state):
    return lava_underground(state, ex) or is_underground_in_mine(ex, state)


def _night(status):
    return status.get("is_day") is False or is_night_shelter_window(status)


def can_depart_for_memo_lava(ex, state, st):
    return not _night(st) or _underground(ex, state)


def _ready(state, st, ex):
    return (bare(st.get("dimension")) == "overworld" and st.get("pos") and st.get("ready") is True
            and st.get("on_ground") is True and st.get("food", 0) >= _MIN_FOOD and st.get("health", 0) >= _MIN_HP
            and not state.safety_intent and safe_for_night_work(state, st, clear_dist=8.0, min_hp=_MIN_HP,
                                                               client=ex.client))


def _pause(reason, *, delay=2.0):
    return EnvBlocked(reason, missing_predicate="deep_lava_route", searched_volume="128 格内的地下岩浆台账",
                      wake_on="cooldown", retry_after_s=delay)


def _miss(memo, source, reason):
    recent = _RECENT_MISSES.setdefault(memo, {})
    now = monotonic()
    times = [t for t in recent.get(source, ()) if now - t < _COOLDOWN]
    times.append(now)
    cooled = len(times) >= 3
    if cooled:
        recent.pop(source, None)
        card_hit("C-1218", f"岩浆路线 {source} 在 600 秒内三次失败，冷却并换源")
    else:
        recent[source] = times
    if len(times) == 1:
        memo.forget_seen(_CATEGORY, source)
    memo.mark_unreachable(source, category=_CATEGORY, block="lava",
                          error_code="deep_lava_cooldown" if cooled else "deep_lava_route_miss")
    card_hit("C-1140", f"放弃岩浆 {source}（{len(times)}/3）：{reason}" + ("；冷却 600 秒" if cooled else ""))
    return cooled


class _Expedition:
    def __init__(self, ex, state, status):
        self.ex, self.state = ex, state
        self.scope, self.epoch = state.world_scope(), ex._preempt_epoch
        self.hp = status["health"]
        self.underground = _underground(ex, state)
        self.deadline = monotonic() + _MAX_SECONDS
        self.seals = set(mine_side_trip_seals(state, status))
        self.exit_uses = max(_SEAL_RESERVE, (shelter_at_stance(state, status) or {}).get("exit_pick_uses", 0))

    def check(self, st, here=None):
        if (self.state.world_scope() != self.scope or self.ex._preempt_epoch != self.epoch
                or not _ready(self.state, st, self.ex) or st["health"] < self.hp
                or (here is not None and block_cell(st["pos"]) != here)):
            raise Replan("地下岩浆远征站位、安全状态或维度变化")
        if _night(st) and not self.underground:
            self.underground = _underground(self.ex, self.state)
            if not self.underground:
                raise _pause("天黑后不从地面出发去地下岩浆", delay=30.0)
        if monotonic() >= self.deadline:
            raise _pause("地下岩浆远征达到本趟预算，保留已走通路供续挖")

    def route(self, start, source, saved, *, bypass=None):
        ex, state = self.ex, self.state
        target_y = source[1] + 1
        here = start
        if saved and bypass is None:
            endpoint = min(saved, key=lambda p: (abs(p[1] - target_y), dist(p, source)))
            entry = saved[0]
            if (abs(here[1] - target_y) > abs(endpoint[1] - target_y)
                    and hypot(entry[0] - here[0], entry[2] - here[2]) <= _RADIUS):
                if ((here in saved and saved.index(here) <= saved.index(endpoint))
                        or (not self.underground and not _night(state.st))):
                    card_hit("C-1140", f"沿登记矿井 {entry} 下到 Y={endpoint[1]}")
                    try:
                        yield from navigate_to_shaft(ex, state, target_y=endpoint[1], max_dist=_RADIUS,
                                                     travel_guard=self.check)
                    except NavRouteBlocked:
                        pass  # Fall back to a fresh staircase from the last confirmed dry tread.
                elif self.underground:
                    yield from walk_recorded_lava_route(ex, state, source, approach_y=target_y,
                                                        check_status=self.check)
                here = block_cell(state.st["pos"])
                if here != start:
                    self.underground = self.underground or here in saved[1:] or _underground(ex, state)
        if here[1] < source[1]:
            raise _RouteMiss("当前站位低于源格，未找到可复走的上行矿道")
        # A saved mine one tread above the planned layer is a usable bank; no need to cut out its end.
        layer = here[1] if here in saved and here[1] == target_y + 1 else max(source[1], min(target_y, here[1]))
        trail = [here]
        visited = {here}
        supports = {(here[0], here[1] - 1, here[2])}
        supports.update((x, y - 1, z) for x, y, z in saved)
        if bypass is not None:
            supports.update((x, y - 1, z) for x, y, z in bypass.retreat)
        surface = not self.underground
        best_gap, detour_steps = abs(here[0] - source[0]) + abs(here[2] - source[2]), 0
        if here[1] > layer:
            card_hit("C-1140", f"从 {here} 安全新挖下阶到 Y={layer}")
        try:
            while True:
                x, y, z = here = trail[-1]
                status = state.refresh_status(ex.client, max_age_s=0)
                self.check(status, here)
                if y == layer and dist(here, source) <= 3:
                    block = mining_block(ex, source, force=True)
                    if bare(block.get("name")) != "lava" or not is_lava_bucket_source("lava", block.get("properties")):
                        raise _RouteMiss("近场复查未确认记忆源格仍是静止岩浆")
                    if (can_reach_block(ex, status, source, reach=3.75, reject_waterlogged=True)
                            and dry_footing(ex, here, SOLID_SUPPORT)):
                        card_hit("C-1140", f"抵达可工作干燥站位 {here}，重新确认岩浆源 {source}")
                        return
                descending = y > layer
                candidates = [(x + dx, y - descending, z + dz) for dx, dz in CARDINALS]
                # Save the last two columns near the source for the flat working approach.
                candidates.sort(key=lambda p: (max(0, 3 - hypot(p[0] - source[0], p[2] - source[2])) if descending else 0,
                                               hypot(p[0] - source[0], p[2] - source[2])))
                candidates = [p for p in candidates if p not in visited and p[::2] != source[::2]]
                if bypass is not None and here in bypass.edge:
                    candidates = [p for p in candidates if p not in bypass.edge]
                surface_cut = surface and len(trail) <= 3

                def safe(p):
                    return (safe_mine_column(ex, p, force=True, surface=surface_cut) if descending
                            else safe_horizontal_cell(ex, p, require_observed=True, force=True))

                def protected(p):
                    return p in supports or p in self.seals or p == source or _protected(state, p)

                def before_action(st, cut):
                    self.check(st, here)
                    if cut is not None and (protected(cut) or not _picks(state, self.exit_uses + 1, allowed)):
                        raise MineStepUnsafe("cut", "开凿会破坏回程支撑或耗尽出口耐久")

                def before_dig(_):
                    yield from ()
                    return total_placeable(state) >= _SEAL_RESERVE

                landing = None
                repairs = []
                for repair, steps in ((False, candidates), (True, repairs)):
                    for step in steps:
                        cells = [(step[0], step[1] + dy, step[2]) for dy in range(3 if descending else 2)]
                        if any(protected(c) for c in cells):
                            continue
                        if not safe(step):
                            if not repair:
                                repairs.append(step)
                                continue
                            if total_placeable(state) <= _SEAL_RESERVE:
                                continue
                            envelope = _mine_column_cells(step)
                            keep = {*self.seals, *supports, source, *(c for c in envelope if _protected(state, c))}
                            yield from plug_descent_fluids(
                                ex, state, here, step, protected=keep, max_blocks=1, allow_scoop=False,
                                guard=lambda st, _: self.check(st, here) is None,
                            )
                            if not safe(step):
                                continue
                        state.refresh_inventory(ex.client)
                        if total_placeable(state) < _SEAL_RESERVE or not (allowed := _picks(state, self.exit_uses + 1)):
                            raise _pause("地下岩浆远征保留封口材料和出口镐耐久", delay=30.0)
                        try:
                            if descending:
                                yield from mine_step(ex, state, step, allowed_picks=allowed, before_action=before_action,
                                                     before_dig=before_dig, collect_ores=(), plug_caves=False,
                                                     strict=True, explicit_pick=True, surface=surface_cut)
                            else:
                                yield from horizontal_step(ex, state, step, allowed_picks=allowed, before_action=before_action,
                                                           before_dig=before_dig, avoid_caves=False, plug_caves=False)
                        except MineStepUnsafe as err:
                            if err.stage != "cut" or block_cell(state.st["pos"]) != here:
                                raise
                            continue
                        landing = step
                        break
                    if landing is not None:
                        break
                if landing is None:
                    raise _RouteMiss(f"{here} 周围没有可逆、干燥的开凿落点")
                if block_cell(state.st["pos"]) != landing:
                    raise _RouteMiss(f"未确认抵达落点 {landing}")
                trail.append(landing)
                visited.add(landing)
                supports.add((landing[0], landing[1] - 1, landing[2]))
                if descending:
                    self.underground = True if not surface_cut else self.underground or _underground(ex, state)
                    best_gap = abs(landing[0] - source[0]) + abs(landing[2] - source[2])
                else:
                    gap = abs(landing[0] - source[0]) + abs(landing[2] - source[2])
                    if gap < best_gap:
                        best_gap, detour_steps = gap, 0
                    else:
                        detour_steps += 1
                        if detour_steps > _DETOUR_STEPS:
                            raise _RouteMiss(f"{landing} 附近绕行未能继续接近岩浆")
                if len(trail) >= 384:
                    raise _RouteMiss("地下岩浆通路达到最大安全长度")
        finally:
            record_mine_trail(state, trail, scope=self.scope, extend=True, dry_descent=True, surface_entry=surface,
                              saved_route=saved, allow_level=True)


def _try_route(trip, source, saved, *, bypass=None):
    state = trip.state
    start = block_cell(state.st["pos"])
    memo = memo_for(state)
    try:
        yield from trip.route(start, source, saved, bypass=bypass)
    except Replan as err:
        code, detail = failure(err)
        if (not isinstance(err, (_RouteMiss, MineStepUnsafe, NavRouteBlocked)) and code not in _ROUTE_FAILURES
                or detail.get("interrupted_by") or detail.get("dimension_changed")):
            raise
        trip.check(state.st)
        if _miss(memo, source, str(err)):
            return False
        raise _pause(f"记忆岩浆 {source} 暂不可达，将重试") from err
    memo.forget_seen(_CATEGORY, source)
    if recent := _RECENT_MISSES.get(memo):
        recent.pop(source, None)
    return True


def bypass_memo_lava_edge(ex, state, source, stall):
    """Start the safe cut at the verified landing, without entering the shaft again."""
    st = state.st
    if not _ready(state, st, ex):
        raise Replan("岩浆矿道旁路未确认安全状态")
    trip = _Expedition(ex, state, st)
    return (yield from _try_route(trip, source, _saved_route(state, memo_for(state)), bypass=stall))


def visit_memo_lava(ex, state, work, *, excluded=()):
    """Try the highest-ranked memo source after near-field work; hand off only after a fresh reach check."""
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _ready(state, st, ex) or not state.count("bucket") or not _picks(state, _SEAL_RESERVE + 1):
        return False
    leads, saved = _leads(state, st, excluded)
    if not leads:
        return False
    trip = _Expedition(ex, state, st)
    if _night(st) and not trip.underground:
        return False
    cooled = False
    for source in leads[:3]:
        st = state.refresh_status(ex.client, max_age_s=0)
        trip.check(st)
        start = block_cell(st["pos"])
        distance = hypot(start[0] - source[0], start[2] - source[2])
        if source in excluded or distance > _RADIUS:
            continue
        card_hit("C-1140", f"选择记忆岩浆 {source}，水平距 {distance:.1f} 格，Y={source[1]}")
        if not (yield from _try_route(trip, source, saved)):
            cooled = True
            continue
        if (yield from work(source)):
            return True
        card_hit("C-1140", f"已到 {source}，现有装桶/浇铸安全检查未产出")
    if cooled and any(p not in excluded for p in leads[3:]):
        raise _pause("本趟已复核三处地下岩浆，稍后继续其他台账线索")
    if cooled:
        raise _pause("当前地下岩浆备选已耗尽，等待源格冷却", delay=_COOLDOWN)
    return False
