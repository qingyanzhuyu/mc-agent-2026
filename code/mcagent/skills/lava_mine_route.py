"""Dry travel along the primary shaft and recorded mine branches, not excavation."""
from __future__ import annotations

from collections import deque
from heapq import heappop, heappush
from itertools import pairwise
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan, safety_proximity_hostile
from . import nav_control
from .base import failure
from .field import settle_local_status
from .items import NAV_FAIL_CODES, bare
from .landmark_nav import LandmarkRouteBlocked, walk_to_landmark_anchor
from .lava_tunnel import lava_tunnel_range, lava_underground
from .mine_return import iron_reentry_stance_safe, recorded_mine_waypoints
from .mine_shaft import saved_shaft_route, shaft_waypoints
from .mining import CARDINALS
from .nav import NavRouteBlocked
from .ore_ledger import _dry_edge, _interrupted
from .sightline import block_cell, eye_to_block_dist, feet_pos
from .world_memo import memo_for

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from ..runtime import Executor, State

Cell = tuple[int, int, int]
_JoinCache = dict[tuple[tuple[str, int, int], Cell, Cell, bool], list[Cell] | None]
_STOP_ON = ("hurt", "death")
_MOVE_MISS = frozenset(NAV_FAIL_CODES) | {"timeout", "read_timeout"}
_JOIN_STEPS = 24
_JOIN_EXPANSIONS = 96
_ROUTE_STEPS = 384


def _center(cell):
    x, y, z = cell
    return x + 0.5, float(y), z + 0.5


def _steps_lower_bound(a, b):
    return max(abs(a[0] - b[0]) + abs(a[2] - b[2]), abs(a[1] - b[1]))


def _shaft_graph(state, shaft):
    # Use explicit shaft treads or the walked entrance recovered from the live trails.
    # Never interpolate a straight shaft from its entry and lowest point alone.
    spine = () if shaft is None else (
        saved_shaft_route(shaft) or shaft_waypoints(state, shaft, target_y=shaft["lowest_y"])
    )
    entry = spine[0] if spine else None
    graph = {entry: {}} if entry is not None else {}
    for trail in (spine, *((shaft or {}).get(key, ()) for key in ("diamond_spine", "diamond_face")),
                  *recorded_mine_waypoints(state)):
        for a, b in pairwise(map(block_cell, trail)):
            if abs(a[0] - b[0]) + abs(a[2] - b[2]) == 1 and abs(a[1] - b[1]) <= 1:
                graph.setdefault(a, {})[b] = None
                graph.setdefault(b, {})[a] = None
    return entry, graph


def _reachable(graph, start):
    parents = {start: None}
    pending = deque((start,))
    while pending:
        here = pending.popleft()
        for step in graph[here]:
            if step not in parents:
                parents[step] = here
                pending.append(step)
    return parents


def _path(parents, end):
    path = []
    while parents[end] is not None:
        path.append(end)
        end = parents[end]
    path.reverse()
    return path


def _join_path(ex, pos, goals, check_context):
    """A small, read-only search; the only possible destination is a recorded tread."""
    start = block_cell(pos)
    goals = {cell for cell in goals if _steps_lower_bound(start, cell) <= _JOIN_STEPS}
    if not goals:
        return None

    def estimate(cell):
        return min(_steps_lower_bound(cell, dest) for dest in goals)

    pending = [(estimate(start), 0, start)]
    depth = {start: 0}
    parents = {start: None}
    evidence = {}
    for _ in range(_JOIN_EXPANSIONS):
        if not pending:
            break
        _, cost, here = heappop(pending)
        if cost != depth[here]:
            continue
        if here in goals:
            return _path(parents, here)
        check_context()
        x, y, z = here
        if here == start:
            card_hit("C-1144", "接回矿网展开非强刷探路，迈步前再鲜查")
        for dx, dz in CARDINALS:
            for dy in (0, -1, 1):
                step = x + dx, y + dy, z + dz
                if cost + 1 >= depth.get(step, _JOIN_STEPS + 1):
                    continue
                bound = cost + 1 + estimate(step)
                if bound > _JOIN_STEPS:
                    continue
                if _dry_edge(ex, pos if here == start else _center(here), _center(step), evidence,
                             force=False, single_step=True) is not None:
                    parents[step] = here
                    depth[step] = cost + 1
                    heappush(pending, (bound, cost + 1, step))
    return None


def lava_work_threat_status(state: State, status: dict) -> dict:
    """Resolve a raw Enderman sighting using the safety layer's attack evidence."""
    raw = status.get("nearest_hostile")
    if not isinstance(raw, dict) or bare(raw.get("name")) != "enderman":
        return status
    threat = safety_proximity_hostile(state, status)
    return status if threat is raw else {**status, "nearest_hostile": threat}


def walk_recorded_lava_route(
    ex: Executor, state: State, source: Sequence[float] | None, *,
    on_waypoint: Callable[[dict], Generator[dict, None, object]] | None = None,
    approach_y: int | None = None, check_status: Callable[[dict], None] | None = None,
    join_cache: _JoinCache | None = None,
) -> Generator[dict, None, bool]:
    """Reach the closest usable recorded tread in the local work envelope.

    The caller supplies an observed lava or water source and rechecks it before
    local work. A route miss returns False; unsafe displacement or interruption
    replans. The callback gets a fresh landing, and must leave us on that tread.
    With no source, reverse the shaft to its recorded entrance without digging.
    With approach_y, prefer a tread closer to that depth even outside the short tunnel envelope.
    Candidate loops may share a join cache for this trip, never across skills.
    """
    scope, epoch = state.world_scope(), ex._preempt_epoch
    if scope[0] != "overworld" or not nav_control.available(ex):
        return False
    shaft = memo_for(state).get_mine_shaft(dimension=scope[0])
    source = block_cell(source) if source is not None else None
    entry, graph = _shaft_graph(state, shaft)
    if len(graph) < 2:
        return False
    current = block_cell(feet_pos(state.st))
    root = (entry if entry is not None else current if current in graph
            else min(graph, key=lambda cell: _steps_lower_bound(current, cell)))
    component = _reachable(graph, root)
    if source is None:
        endpoints = {entry: 0.0} if entry in component else {}
    else:
        def work_endpoints(treads):
            if approach_y is None:
                return {cell: eye_to_block_dist(_center(cell), source)
                        for cell in treads if lava_tunnel_range(cell, source)}
            return {cell: (abs(cell[1] - approach_y), _steps_lower_bound(cell, source))
                    for cell in treads if cell != entry
                    and abs(cell[1] - approach_y) < abs(current[1] - approach_y)}

        endpoints = work_endpoints(component)
        if not endpoints and current in graph and current not in component:
            root = current
            component = _reachable(graph, root)
            endpoints = work_endpoints(component)
    if not endpoints:
        return False

    health, hurt_at = state.hp, state.last_hurt_at

    def check_context():
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.last_hurt_at > hurt_at
                or state.hp < health or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("复走矿道被安全层中断或世界状态变化")

    def standing(*, settle=False):
        check_context()
        status = settle_local_status(ex, state) if settle else state.refresh_status(ex.client, max_age_s=0)
        check_context()
        if not iron_reentry_stance_safe(status):
            checked = lava_work_threat_status(state, status)
            if checked is status or not iron_reentry_stance_safe(checked):
                raise Replan("复走矿道未确认安全干燥落脚")
            card_hit("C-1156", "干燥矿道站位仅被未激怒末影人误挡，复核实际威胁后继续")
        if check_status is not None:
            check_status(status)
        return status, block_cell(feet_pos(status))

    def plan_join(status, here, *, entry_only):
        key = scope, here, root, entry_only
        if join_cache is not None and key in join_cache:
            card_hit("C-1144", "同一落脚格和矿网复用接回搜索结果，不为下个源重搜")
            return join_cache[key]
        goals = (entry,) if entry_only else component
        path = _join_path(ex, feet_pos(status), goals, check_context)
        if join_cache is not None:
            join_cache[key] = path
        return path

    def stop_on():
        check_context()
        return _STOP_ON

    def checked_actions(actions):
        for action in actions:
            yield action
            check_context()
            result = action.get("result") or {}
            if result.get("interrupted_by") or result.get("dimension_changed"):
                raise Replan("复走矿道动作中断或切换维度")

    def walk_edge(here, step):
        status, actual = standing()
        if actual != here:
            raise Replan("复走矿道前偏离已确认踏格")
        # The tread geometry certifies the stair. Guarded controls additionally
        # check the swept volume from the actual, possibly off-center stance.
        origin = feet_pos(status) if here[1] == step[1] else _center(here)
        safe = _dry_edge(ex, origin, _center(step), {}, force=True, single_step=True)
        check_context()
        if safe is None:
            return None
        # move_to is not safe here: some gateways let its pathfinder dig.
        try:
            yield from checked_actions(
                nav_control.control_step_to(ex, state, _center(step), max_steps=2, stop_on=stop_on)
            )
        except (ApiError, Replan) as err:
            code, detail = failure(err)
            if code not in _MOVE_MISS or _interrupted(err, code, detail):
                raise
        status, actual = standing(settle=True)
        if actual == here:
            return None
        if actual != step or _dry_edge(ex, _center(step), _center(step), {}, force=True) is None:
            raise Replan("复走矿道未到达预定干燥踏格")
        check_context()
        return status

    def waypoint(status, cell):
        if on_waypoint is not None:
            yield from checked_actions(on_waypoint(status))
            status, actual = standing()
            if actual != cell or _dry_edge(ex, _center(cell), _center(cell), {}, force=True) is None:
                raise Replan("矿道顺手采集后未确认原踏格安全")
            check_context()

    status, here = standing()
    if here not in component:
        # Surface starts must approach the actual entrance. Underground we can
        # rejoin the same shaft network at a nearby, verified side tread.
        join = plan_join(status, here, entry_only=entry is not None and here[1] >= entry[1])
        if (join is None and source is not None and entry is not None
                and _steps_lower_bound(here, entry) > _JOIN_STEPS
                and not lava_underground(state, ex)
                and not memo_for(state).is_blocked(entry, category="landmark", dimension=scope[0])):
            try:
                yield from checked_actions(walk_to_landmark_anchor(
                    ex, state, status, entry, label="primary_mine_shaft", surface=True,
                    follow_surface_grade=True,
                ))
            except (LandmarkRouteBlocked, NavRouteBlocked):
                return False
            status, here = standing()
            join = [] if here == entry else plan_join(status, here, entry_only=True)
            if join is None:
                return False
            card_hit("C-1077", "从地表接近主井入口后复走旧矿道")
        check_context()
        if join is None:
            return False
        for step in join:
            status = yield from walk_edge(here, step)
            if status is None:
                return False
            here = step
        if len(join) > 6:
            card_hit("C-1077", f"复核并走过 {len(join)} 个干燥踏格后接回主井")
        yield from waypoint(status, here)

    remaining = _ROUTE_STEPS
    hit = False
    while True:
        parents = _reachable(graph, here)
        end = min((cell for cell in parents if cell in endpoints), key=endpoints.__getitem__, default=None)
        if end is None:
            return False
        path = _path(parents, end)
        for step in path:
            if remaining == 0:
                return False
            remaining -= 1
            status = yield from walk_edge(here, step)
            if status is None:
                # A stale blocked edge does not invalidate the source or the
                # other recorded paths to useful landings.
                del graph[here][step]
                del graph[step][here]
                break
            here = step
            if source is not None and not hit:
                card_hit("C-1077", "沿鲜查的主井及旧矿道踏格接近已记忆水源或岩浆")
                if approach_y is not None:
                    card_hit("C-1140", f"接上已登记矿道，先复走到较接近岩浆层的 {end}")
                hit = True
            yield from waypoint(status, here)
        else:
            _, actual = standing()
            usable = actual == here and _dry_edge(ex, _center(here), _center(here), {}, force=True) is not None
            check_context()
            return usable
