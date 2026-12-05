"""Verified travel and one-column approach cuts for underground lava."""
from __future__ import annotations

from collections import deque
from heapq import heappop, heappush
from itertools import chain, pairwise
from math import dist
from time import sleep
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import (
    EnvBlocked,
    Replan,
    _move_coordinate,
    _move_position,
    _same_hostile,
    needs_lower_melee_observation,
    safety_proximity_hostile,
)
from . import nav_control
from .base import failure, rec
from .combat_eval import _RELOG_ROCK_COVER, _RELOG_THROUGH_COVER_MOBS
from .field import settle_local_status
from .items import AIR, NAV_FAIL_CODES, SOLID_SUPPORT, SkillTerrain, bare
from .landmark_nav import LandmarkRouteBlocked, walk_to_landmark_anchor
from .lava_tunnel import _dry, lava_tunnel_range, lava_underground
from .mine_return import iron_reentry_stance_safe, recorded_mine_waypoints
from .mine_shaft import _cut_reachable, _dig_and_record, _horizontal_cells, saved_shaft_route, shaft_waypoints
from .mining import CARDINALS, _cut_allowed_picks, _prepare_cut_pick, _require_mining_pick, dry_footing, matches_fluid
from .mining_terrain import mining_block, mining_blocks
from .nav import NavRouteBlocked, overlaps_player_aabb
from .observations import worksite_hostile_position
from .ore_ledger import _allowed_lava_source, _dry_edge, _edge_geometry, _interrupted, _neighbors
from .sightline import block_cell, can_reach_block, eye_pos, eye_to_block_dist, feet_pos, voxel_line_cells
from .voxel_cache import get_block_snapshot, track_local_mutation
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
_DRY_AIR = AIR - {"void_air"}
_PLUG_ITEMS = ("cobblestone", "cobbled_deepslate")
_FLOWING_NAMES = {"lava", "flowing_lava", "water", "flowing_water"}
_PLUG_MISS = _MOVE_MISS | {"no_support", "no_los", "los_blocked", "out_of_reach", "protected_region", "blocked_by_self"}


class LavaTreadBlocked(Replan):
    """A verified dry landing from which a caller can bypass a stalled edge."""

    def __init__(self, here: Cell, step: Cell, retreat: set[Cell]):
        super().__init__(f"复走矿道两次未到达踏格 {step}")
        self.edge = here, step
        self.retreat = retreat


def _center(cell):
    x, y, z = cell
    return x + 0.5, float(y), z + 0.5


def dry_lava_retreat(ex, here, previous, *, allowed_sources=()):
    return _dry_edge(ex, _center(here), _center(previous), {}, force=True, single_step=True,
                     allowed_lava_sources=allowed_sources) is not None


def lava_cut_plan(ex, here, step, *, allowed_sources=()):
    """Inspect one flat cut or an uphill bank; None never authorizes an edit."""
    roof = None
    if here[1] == step[1]:
        column, fringe = _horizontal_cells(step)
        floor, feet, head, roof = column
        floors, body, shell = {floor}, (head, feet), set(fringe) - set(column)
        shell.add(roof)
    else:
        swept, floors, shell = _edge_geometry(_center(here), _center(step), single_step=True)
        body = sorted(swept, key=lambda p: (-p[1], p[::2] != here[::2]))
    blocks = mining_blocks(ex, (*floors, *body, *shell), force=True)
    if any(bare(blocks.get(p, {}).get("name")) not in SOLID_SUPPORT or not _dry(blocks[p]) for p in floors):
        return None
    cuts, flows = [], []
    for p in body:
        block = blocks.get(p) or {}
        name = bare(block.get("name"))
        if matches_fluid(block):
            flows.append(p)
        elif name not in _DRY_AIR:
            if not _dry(block) or name not in SOLID_SUPPORT or block.get("diggable") is False:
                return None
            cuts.append(p)
    for p in sorted(shell):
        block = blocks.get(p) or {}
        if matches_fluid(block):
            if p != roof and p not in body and p not in floors and _allowed_lava_source(ex, p, block, allowed_sources):
                card_hit("C-1244", "岩浆开凿只豁免位于通路外壳的目标静止源格")
                continue
            flows.append(p)
        elif not _dry(block) or (p == roof and bare(block.get("name")) not in SOLID_SUPPORT
                                 and bare(block.get("name")) not in _DRY_AIR):
            return None
    return cuts, flows


def seal_tunnel_flow(ex, state, here, cell, check):
    """Plug only a positively identified flow from the dry side; never cut the plug."""
    status = state.refresh_status(ex.client, max_age_s=0)
    check(status, here)
    block = get_block_snapshot(ex.client, cell, force=True)
    name = bare(block.get("name"))
    level = str((block.get("properties") or {}).get("level", ""))
    if (name not in _FLOWING_NAMES or not level.isdecimal() or int(level) == 0
            or overlaps_player_aabb(status["pos"], cell)
            or not dry_footing(ex, here, SOLID_SUPPORT)
            or not can_reach_block(ex, status, cell, passable=_DRY_AIR, reject_waterlogged=True)):
        return False
    x, y, z = cell
    # As with in-place bucket work, don't dam lava dangling over open space.
    anchors = ((x, y - 1, z),) if name in ("lava", "flowing_lava") else _neighbors(cell)
    if not any(_dry(b) and bare(b.get("name")) in SOLID_SUPPORT
               for b in mining_blocks(ex, anchors, force=True).values()):
        return False
    state.refresh_inventory(ex.client)
    item = next((name for name in _PLUG_ITEMS if state.count(name)), None)
    if item is None:
        return False
    check(state.refresh_status(ex.client, max_age_s=0), here)
    try:
        with track_local_mutation(ex, state, cell, kind="fluid"):
            result = ex.place(item, list(cell), stop_on=_STOP_ON, retries=0)
    except Replan as err:
        code, detail = failure(err)
        if code not in _PLUG_MISS or _interrupted(err, code, detail):
            raise
        yield rec("place", pos=cell, item=item, error_code=code)
        return False
    yield rec("place", result, pos=cell, item=item, reason="lava_tunnel_flow")
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("地下岩浆封堵被中断或切换维度")
    check(state.refresh_status(ex.client, max_age_s=0), here)
    if bare(mining_block(ex, cell, force=True).get("name")) != item:
        return False
    card_hit("C-1220", "在干燥矿道上封住横巷流体后复核落点")
    return True


def cut_lava_bank_step(ex, state, here, step, cuts, allowed, before_action, check, *, allowed_sources=()):
    """Rise onto a retained rock sill, leaving a dry, swept step back down."""
    for cell in cuts:
        before_action(state.refresh_status(ex.client, max_age_s=0), cell)
        name = bare(mining_block(ex, cell, force=True).get("name"))
        picks = _cut_allowed_picks(state, name, cell, allowed, state.st)
        tool, receipt = yield from _prepare_cut_pick(ex, state, name, picks, guarded=True)
        status = state.refresh_status(ex.client, max_age_s=0)
        before_action(status, cell)
        plan = lava_cut_plan(ex, here, step, allowed_sources=allowed_sources)
        block = get_block_snapshot(ex.client, cell, force=True)
        if (plan is None or plan[1] or cell not in plan[0] or bare(block.get("name")) != name
                or block.get("diggable") is False or block.get("harvest_tool_ok") is False
                or not dry_footing(ex, here, SOLID_SUPPORT) or not _cut_reachable(ex, status, cell)):
            return False
        _require_mining_pick(ex, state, status, picks, receipt)
        if (yield from _dig_and_record(ex, state, list(cell), collect=False, dim=state.world_scope()[0],
                                       tool=tool, guarded_picks=picks)) is not None:
            return False
        check(state.refresh_status(ex.client, max_age_s=0), here)
        if bare(mining_block(ex, cell, force=True).get("name")) not in _DRY_AIR:
            return False
    if not dry_lava_retreat(ex, step, here, allowed_sources=allowed_sources):
        return False
    before_action(state.refresh_status(ex.client, max_age_s=0), None)
    result = ex.move_to(pos=list(_center(step)), rng=0, timeout=3.0, retries=0, stop_on=_STOP_ON)
    yield rec("move_to", result, pos=step)
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("地下岩浆登岸被中断或切换维度")
    status = settle_local_status(ex, state)
    if block_cell(status["pos"]) == here:
        check(status, here)
        return False
    check(status, step)
    if not dry_lava_retreat(ex, step, here, allowed_sources=allowed_sources):
        raise Replan("地下岩浆登岸后未确认干燥退路")
    card_hit("C-1220", "登上保留岩坎，从岩浆上方接近源格")
    return True


def _steps_lower_bound(a, b):
    return max(abs(a[0] - b[0]) + abs(a[2] - b[2]), abs(a[1] - b[1]))


def _shaft_graph(state, shaft, extra_treads=()):
    # Use explicit shaft treads or the walked entrance recovered from the live trails.
    # Never interpolate a straight shaft from its entry and lowest point alone.
    spine = () if shaft is None else (
        saved_shaft_route(shaft) or shaft_waypoints(state, shaft, target_y=shaft["lowest_y"])
    )
    entry = spine[0] if spine else None
    graph = {entry: {}} if entry is not None else {}
    for trail in (spine, *((shaft or {}).get(key, ()) for key in ("diamond_spine", "diamond_face")),
                  *recorded_mine_waypoints(state), extra_treads):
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


def lava_work_threat_status(ex: Executor, state: State, status: dict) -> dict:
    """Use local threat evidence without changing the shared status or safety intent."""
    raw = status.get("nearest_hostile")
    if not isinstance(raw, dict) or not raw:
        return status
    threat = safety_proximity_hostile(state, status)
    distance = threat.get("dist")
    origin = status.get("pos")
    if _move_position(origin) and _move_coordinate(distance) and 0 <= distance <= 8:
        attacker = state.confirmed_hurt_entity()
        if not (attacker and _same_hostile(threat, attacker)):
            # §3.1 reports distance rounded to tenths; §3.5 supplies position.
            pos = worksite_hostile_position(status, threat, state, ex.client, radius=9)
            if pos is not None and abs(dist(origin, pos) - distance) <= 0.5:
                if threat is raw and needs_lower_melee_observation(status):
                    observed = {**raw, "pos": pos}
                    filtered = safety_proximity_hostile(state, {**status, "nearest_hostile": observed})
                    if filtered is not observed:
                        threat = filtered
                        pos = threat.get("pos")
                if (pos is not None and threat["dist"] <= 8
                        and _lava_work_rock_cover(ex, state, status, threat, pos)):
                    card_hit("C-1276", "岩浆作业近敌的两条视线均被整格岩体隔断")
                    return {**status, "nearest_hostile": {}}
    if threat is raw:
        return status
    if bare(raw.get("name")) != "enderman" and (not threat or threat["dist"] > 8):
        card_hit("C-1276", "岩浆作业沿用安全层过滤未致伤中立怪或低层纯近战怪")
    return {**status, "nearest_hostile": threat}


def _lava_work_rock_cover(ex, state, status, threat, pos):
    name = bare(threat.get("name"))
    if name in _RELOG_THROUGH_COVER_MOBS or (name == "creeper" and threat["dist"] <= 4.5):
        return False
    attacker = state.confirmed_hurt_entity()
    if attacker and _same_hostile(threat, attacker):
        return False
    eye = eye_pos(status)
    x, y, z = pos
    rays = [voxel_line_cells(eye, (x, y + offset, z))[1:-1] for offset in (0.5, 1.5)]
    try:
        terrain = SkillTerrain(ex, chain.from_iterable(rays))
        return all(any(terrain.geometry_name(cell) in _RELOG_ROCK_COVER for cell in ray) for ray in rays)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return False


def _shaft_entry_stance_ready(state):
    """C-1529: reaching an enclosed mine shaft is not a surface landmark trip.

    The landmark gate demanded `landmark_travel_ready` for the shaft entrance, so a
    hungry or lightly hurt bot at the shaft mouth reported "地标安全出行条件不足"
    although the actual route only descends its own covered treads. Keep the basic
    stance, health floor and preemption checks, and drop only the surface travel gate.
    """

    def ready(st):
        # Deliberately not `landmark_travel_ready`: that gate adds hostile clearance and
        # hunger thresholds meant for open-surface travel; this route only reaches its own
        # covered shaft entrance and descends verified treads.
        allowed = (st.get("on_ground") is not False and st.get("alive") is not False
                   and st.get("ready") is not False and not state.safety_intent
                   and st.get("health", 0.0) >= 6.0
                   and not any(st.get(flag) for flag in
                               ("in_lava", "in_water", "submerged", "on_fire", "in_vehicle")))
        if allowed:
            card_hit("C-1529", "地下岩浆走封口矿道，主井入口不再套地表出行门槛")
        return allowed

    return ready


def walk_recorded_lava_route(
    ex: Executor, state: State, source: Sequence[float] | None, *,
    on_waypoint: Callable[[dict], Generator[dict, None, object]] | None = None,
    approach_y: int | None = None, check_status: Callable[[dict], None] | None = None,
    join_cache: _JoinCache | None = None,
    report_stall: bool = False,
    extra_treads: Sequence[Cell] = (),
) -> Generator[dict, None, bool]:
    """Reach the closest usable recorded tread in the local work envelope.

    The caller supplies an observed lava or water source and rechecks it before
    local work. A route miss returns False; unsafe displacement or interruption
    replans. The callback gets a fresh landing, and must leave us on that tread.
    With no source, reverse the shaft to its recorded entrance without digging.
    With approach_y, prefer a tread closer to that depth even outside the short tunnel envelope.
    Candidate loops may share a join cache for this trip, never across skills.
    With report_stall, a twice-missed tread hands off a local bypass, not a new shaft entry.
    """
    scope, epoch = state.world_scope(), ex._preempt_epoch
    if scope[0] != "overworld" or not nav_control.available(ex):
        return False
    shaft = memo_for(state).get_mine_shaft(dimension=scope[0])
    source = block_cell(source) if source is not None else None
    entry, graph = _shaft_graph(state, shaft, extra_treads)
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

    health, hurt_at, connection = state.hp, state.last_hurt_at, state.connection_epoch

    def check_context():
        if (state.world_scope() != scope or state.connection_epoch != connection
                or ex._preempt_epoch != epoch or state.last_hurt_at > hurt_at
                or state.hp < health or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("复走矿道被安全层中断或世界状态变化")

    def standing(*, settle=False, resync=False):
        check_context()
        if resync:
            status = state.refresh_status(ex.client, max_age_s=0, force_network=True)
        else:
            status = settle_local_status(ex, state) if settle else state.refresh_status(ex.client, max_age_s=0)
        check_context()
        if not iron_reentry_stance_safe(status):
            checked = lava_work_threat_status(ex, state, status)
            check_context()
            if checked is status or not iron_reentry_stance_safe(checked):
                raise Replan("复走矿道未确认安全干燥落脚")
            if bare(status["nearest_hostile"].get("name")) == "enderman":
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

    misses = {}
    traversed = set() if report_stall else None

    def landed(pos):
        dry = _dry_edge(ex, pos, pos, {}, force=True) is not None
        check_context()
        return dry

    def move(step, **kwargs):
        try:
            yield from checked_actions(nav_control.control_step_to(
                ex, state, _center(step), max_steps=2, stop_on=stop_on, **kwargs,
            ))
        except (ApiError, Replan) as err:
            code, detail = failure(err)
            if code not in _MOVE_MISS or _interrupted(err, code, detail):
                raise

    def walk_edge(here, step):
        if traversed is not None:
            traversed.add(here)
        status, actual = standing()
        if actual != here:
            raise Replan("复走矿道前偏离已确认踏格")
        perched = False
        for attempt in range(2):
            # Certify the tread geometry; guarded controls also check the actual sweep.
            origin = feet_pos(status) if here[1] == step[1] else _center(here)
            if _dry_edge(ex, origin, _center(step), {}, force=True, single_step=True) is None:
                if perched:
                    raise Replan("复走矿道擦边后原台阶不再安全")
                return None
            check_context()
            if attempt:
                card_hit("C-1218", "重同步并复查踏格后补走一次")
            # move_to is not safe here: some gateways let its pathfinder dig.
            yield from move(step, **({"descent_from": here} if perched else {}))
            status, actual = standing(settle=True)
            if actual == step and landed(_center(step)):
                misses.pop(step, None)
                return status, step

            # A server position correction can arrive after the control receipt (§3.1).
            sleep(0.3)
            status, actual = standing(resync=True)
            if actual == step and landed(_center(step)):
                card_hit("C-1218", "延迟位置复核确认已落到目标踏格，继续复走")
                misses.pop(step, None)
                return status, step
            perched = step[1] == here[1] - 1 and actual == (step[0], here[1], step[2])
            if not perched and (min(_steps_lower_bound(actual, c) for c in (here, step)) > 1
                                or not landed(feet_pos(status))):
                raise Replan("复走矿道偏移后未确认邻近干燥踏格")
            misses[step] = misses.get(step, 0) + 1
            if misses[step] >= 2:
                if perched:
                    # Recover the higher support before letting the caller cut.
                    if _dry_edge(ex, _center(here), _center(step), {}, force=True, single_step=True) is None:
                        raise Replan("复走矿道擦边后原台阶不再安全")
                    yield from move(here)
                    status, actual = standing(settle=True)
                    if actual != here or not landed(feet_pos(status)):
                        raise Replan("复走矿道擦边后未能退回已核验踏格")
                if report_stall:
                    if actual not in traversed:
                        origin = feet_pos(status) if actual[1] == here[1] else _center(actual)
                        if _dry_edge(ex, origin, _center(here), {}, force=True, single_step=True) is None:
                            raise Replan("复走矿道偏移后未确认旁路起点的退路")
                        check_context()
                    card_hit("C-1218", f"踏格 {step} 两次未到，标坏边并从 {actual} 尝试旁路")
                    raise LavaTreadBlocked(here, step, traversed.union(graph))
                if actual != here:
                    raise Replan("复走矿道两次未到且偏离原踏格")
                return None
            if not perched and actual != here:
                card_hit("C-1218", f"重同步落在邻格 {actual}，从实测位置重新接走")
                return status, actual
        return None

    def waypoint(status, cell):
        # C-1550: an on-route sweep can step off the tread while chasing a drop.
        # Re-anchor on any verified tread it reached; otherwise walk back once.
        if on_waypoint is None:
            return status, cell
        yield from checked_actions(on_waypoint(status))
        status, actual = standing()
        if actual == cell:
            if _dry_edge(ex, _center(cell), _center(cell), {}, force=True) is None:
                raise Replan("矿道顺手采集后未确认原踏格安全")
            check_context()
            return status, cell
        known = actual in graph or (traversed is not None and actual in traversed)
        if known and _dry_edge(ex, _center(actual), _center(actual), {}, force=True) is not None:
            card_hit("C-1550", f"顺手采集偏到已登记踏格 {actual}，改从实测格续走")
            check_context()
            return status, actual
        yield from move(cell)
        status, actual = standing(settle=True)
        if actual == cell and _dry_edge(ex, _center(cell), _center(cell), {}, force=True) is not None:
            card_hit("C-1550", f"顺手采集偏离原踏格，退回 {cell} 后继续复走")
            check_context()
            return status, cell
        raise Replan("矿道顺手采集后未确认原踏格安全")

    remaining = _ROUTE_STEPS

    def walk_join(status, here, join, goals):
        nonlocal remaining
        while join is not None:
            for step in join:
                if not remaining:
                    return None
                remaining -= 1
                landing = yield from walk_edge(here, step)
                if landing is None:
                    return None
                status, here = landing
                if here != step:
                    # Do not reuse a speculative join from before the correction.
                    join = _join_path(ex, feet_pos(status), goals, check_context)
                    break
            else:
                return status, here
        return None

    status, here = standing()
    if here not in component:
        # Surface starts must approach the actual entrance. Underground we can
        # rejoin the same shaft network at a nearby, verified side tread.
        entry_only = entry is not None and here[1] >= entry[1]
        join = plan_join(status, here, entry_only=entry_only)
        if (join is None and source is not None and entry is not None
                and _steps_lower_bound(here, entry) > _JOIN_STEPS
                and not lava_underground(state, ex)
                and not memo_for(state).is_blocked(entry, category="landmark", dimension=scope[0])):
            try:
                yield from checked_actions(walk_to_landmark_anchor(
                    ex, state, status, entry, label="primary_mine_shaft", surface=True,
                    follow_surface_grade=True, stance_ready=_shaft_entry_stance_ready(state),
                ))
            except (LandmarkRouteBlocked, NavRouteBlocked):
                return False
            except EnvBlocked as err:
                if err.missing_predicate != "walkable_surface_departure":
                    raise
                # A deep start in a stair well has no surface pocket to leave; let the
                # caller's expedition take the same shaft instead of aborting the goal.
                card_hit("C-1486", "复走矿道从地下起脚时地表离坑检查失败只记路线未达，交给远征续挖")
                return False
            status, here = standing()
            entry_only = True
            join = [] if here == entry else plan_join(status, here, entry_only=True)
            if join is None:
                return False
            card_hit("C-1077", "从地表接近主井入口后复走旧矿道")
        check_context()
        if join is None:
            return False
        landing = yield from walk_join(status, here, join, (entry,) if entry_only else component)
        if landing is None:
            return False
        status, here = landing
        if len(join) > 6:
            card_hit("C-1077", f"复核并走过 {len(join)} 个干燥踏格后接回主井")
        status, here = yield from waypoint(status, here)
        if here not in graph:
            # C-1550: the sweep left us on a verified off-graph tread; rejoin first.
            join = _join_path(ex, feet_pos(status), component, check_context)
            landing = yield from walk_join(status, here, join, component)
            if landing is None:
                return False
            status, here = landing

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
            landing = yield from walk_edge(here, step)
            if landing is None:
                # A stale blocked edge does not invalidate the source or the
                # other recorded paths to useful landings.
                del graph[here][step]
                del graph[step][here]
                break
            status, here = landing
            if here != step:
                if here not in graph:
                    join = _join_path(ex, feet_pos(status), parents, check_context)
                    landing = yield from walk_join(status, here, join, parents)
                    if landing is None:
                        return False
                    status, here = landing
                break
            if source is not None and not hit:
                card_hit("C-1077", "沿鲜查的主井及旧矿道踏格接近已记忆水源或岩浆")
                if approach_y is not None:
                    card_hit("C-1140", f"接上已登记矿道，先复走到较接近岩浆层的 {end}")
                hit = True
            status, here = yield from waypoint(status, here)
            if here != step:
                # C-1550: the sweep moved onto another verified tread; the planned
                # edge started from `step`, so replan the remaining path from here.
                if here not in graph:
                    join = _join_path(ex, feet_pos(status), parents, check_context)
                    landing = yield from walk_join(status, here, join, parents)
                    if landing is None:
                        return False
                    status, here = landing
                break
        else:
            _, actual = standing()
            usable = actual == here and _dry_edge(ex, _center(here), _center(here), {}, force=True) is not None
            check_context()
            return usable
