"""Short hostile retreats to a remembered, re-observed refuge (C-1305)."""
from __future__ import annotations

import math
from contextlib import closing
from itertools import pairwise

from ..cardhit import card_hit
from ..client import FATAL, ApiError, Client
from ..runtime import Replan, effective_hostile_flee_dist
from .base import failure, rec
from .camp_plan import is_protected_cell
from .encounter import pillar_up
from .escape import _RANGED_HOSTILES, _is_preemption, _valid_vec3, creeper_flee_clearance, is_dry_landing
from .items import NAV_FAIL_CODES, OPEN_AIR, bare, is_clear_space, is_safe_solid_floor
from .nav_control import _full, _sweep, _unit
from .reach import settle_dry_landing
from .sightline import block_cell, eye_pos, foot_center, offset_cell, voxel_line_cells
from .terrain_scan import OCCLUDED, WATERLOGGABLE_OR_SNOW_PROPS, terrain_blocks
from .tunnel_seal import protected_tunnel_seal
from .world_memo import memo_for

_MAX_ROUTE = 5.0
_MIN_CLEAR = 3.5
_PILLAR_START_CLEAR = 4.5
_PILLAR_MOBS = frozenset({"zombie", "husk", "zombie_villager"})  # Not climbers, tall mobs, or drowned (§3.5 exposes no weapon).
_MAX_THREATS = 8
_LOOKUP_RADIUS = 18


def _dry_position(state, st):
    intent = state.safety_intent
    kind = intent.get("kind") if isinstance(intent, dict) else intent
    if (not is_dry_landing(st) or st.get("dimension_changing") or kind == "void_risk"
            or state.get_in_wall() is not None or state.has_contact_fire(st) or state.get_support().get("risk")):
        return None
    return _valid_vec3(st.get("pos"))


def _threats(ex, st):
    query = getattr(ex.client, "get_entities", None)
    if not callable(query):
        return None
    try:
        options = {"timeout": 1.5} if isinstance(ex.client, Client) else {}
        reply = query(radius=_LOOKUP_RADIUS, types=["hostile"], **options)
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return None
    rows = reply.get("entities") if isinstance(reply, dict) else None
    if not isinstance(rows, list) or len(rows) > _MAX_THREATS:
        return None
    threats = {}
    for mob in rows:
        if (not isinstance(mob, dict) or type(mob.get("id")) is not int
                or (pos := _valid_vec3(mob.get("pos"))) is None or not (name := bare(mob.get("name")))):
            return None
        threats[mob["id"]] = (name, pos)
    if (near := st.get("nearest_hostile")) and near.get("id") not in threats:
        pos = _valid_vec3(near.get("pos"))
        if pos is None or not (name := bare(near.get("name"))):
            return None
        threats[near.get("id")] = (name, pos)
    return tuple(threats.values())


def _known_routes(state, st, dim):
    from .home_room import active_home
    from .mine_shaft import saved_shaft_route

    if (room := active_home(state, st)) is not None:
        yield "shelter", (room.anchor, room.door, room.stand)
    if ((info := state.get_sealed_shelter()) and bare(info.get("dim") or "overworld") == dim
            and (shelter := _valid_vec3(info.get("pos"))) is not None):
        yield "shelter", (block_cell(shelter),)
    memo = memo_for(state)
    camp = memo.get_camp(dimension=dim)
    if camp and camp["shelter_tier"]:
        yield "shelter", (block_cell(camp["pos"]),)
    if shaft := memo.get_mine_shaft(dimension=dim):
        route = saved_shaft_route(shaft)
        if route:
            # Take the first tread, not a commitment to descend the whole mine.
            yield "mine", tuple(route[:2])
        yield "mine", (block_cell(shaft["entry"]),)
    if camp and camp["mine_entry"] is not None:
        yield "mine", (block_cell(camp["mine_entry"]),)


def _route_points(pos, route):
    start = block_cell(pos)
    if start in route:
        route = route[route.index(start) + 1:]
    points = tuple(foot_center(cell) for cell in route)
    return points if points and sum(math.dist(a, b) for a, b in pairwise((pos, *points))) <= _MAX_ROUTE else ()


def _safe_segment(state, start, end, threats):
    for name, pos in threats:
        clearance = creeper_flee_clearance(state) if name == "creeper" else _MIN_CLEAR
        if math.dist(start, pos) < clearance:
            return False
        # Nonnegative slopes keep both horizontal and true distance from
        # shrinking anywhere on the leg, even going down into a mine.
        away = (end[0] - start[0]) * (start[0] - pos[0]) + (end[2] - start[2]) * (start[2] - pos[2])
        if away < 0 or away + (end[1] - start[1]) * (start[1] - pos[1]) < 0:
            return False
    return True


def _treads(start, end):
    dx, dz, dist = _unit(start, end)
    src, dst = block_cell(start), block_cell(end)
    height = dst[1] - src[1]
    if abs(height) > 1 or (height and abs(dst[0] - src[0]) + abs(dst[2] - src[2]) != 1):
        return ()
    swept = _sweep(start, dx, dz, dist, half_width=0.35)
    if height and swept != {src[::2], dst[::2]}:
        return ()
    return tuple((x, dst[1] if (x, z) == dst[::2] else src[1], z) for x, z in sorted(swept))


def _observe(ex, state, cells):
    try:
        return terrain_blocks(ex.client, cells, dimension=state.world_scope()[0], force=True, opaque=False,
                              need_props=WATERLOGGABLE_OR_SNOW_PROPS, reason="撤退掩体复核脚格、地形与遮挡")
    except ApiError as err:
        if err.kind == FATAL:
            raise
        return {}


def _dry_name(block):
    return "" if (block.get("properties") or {}).get("waterlogged") in (True, "true") else bare(block.get("name"))


def _solid(block):
    name = _dry_name(block)
    return name != OCCLUDED and _full(name) and is_safe_solid_floor(block)


def _clear(block):
    name = _dry_name(block)
    return bool(name and name != "void_air" and is_clear_space(block))


def _check_receipt(receipt):
    if receipt and (receipt.get("interrupted_by") or receipt.get("stop_reason") == "interrupted"):
        raise Replan("掩体撤退被中断") from ApiError("interrupted", str(receipt.get("interrupted_by") or "stop"))


def _verified_refuge(ex, state, pos, points, threats):
    floors, clear = set(), set()
    segments = pairwise((pos, *points)) if points else ((pos, pos),)
    for start, end in segments:
        treads = _treads(start, end)
        if not treads or (points and not _safe_segment(state, start, end, threats)):
            return False
        for cell in treads:
            floors.add(offset_cell(cell, -1))
            clear.update((cell, offset_cell(cell, 1)))
            if end[1] > start[1]:
                clear.add(offset_cell(cell, 2))
                if cell == block_cell(start):
                    clear.add(offset_cell(cell, 3))
            elif math.floor(start[1]) > cell[1]:
                clear.add(offset_cell(cell, 2))
    if floors & clear or ((seal := protected_tunnel_seal(state)) is not None and not clear.isdisjoint(seal.cells)):
        return False
    pos = points[-1] if points else pos
    here = block_cell(pos)
    roof = (offset_cell(here, 2), offset_cell(here, 3))
    rays = []
    for name, threat in threats:
        # A full wall buys cover against a shooter, not isolation from a ground
        # mob that can follow an open route. Require clearance from the latter.
        clearance = (_MIN_CLEAR if name in _RANGED_HOSTILES else creeper_flee_clearance(state) if name == "creeper"
                     else effective_hostile_flee_dist(state, name))
        if math.dist(pos, threat) < clearance:
            return False
        rays.append(voxel_line_cells(eye_pos(pos), eye_pos(threat))[1:-1])
        rays.append(voxel_line_cells((pos[0], pos[1] + 0.5, pos[2]),
                                     (threat[0], threat[1] + 0.5, threat[2]))[1:-1])
    blocks = _observe(ex, state, (*sorted(floors), *sorted(clear), *roof, *(cell for ray in rays for cell in ray)))
    return (all(_solid(blocks.get(cell, {})) for cell in floors)
            and all(_clear(blocks.get(cell, {})) for cell in clear)
            and any(_solid(blocks.get(cell, {})) for cell in roof)
            and all(any(_solid(blocks.get(cell, {})) for cell in ray) for ray in rays))


def _pillar_site(ex, state, pos):
    x, y, z = base = block_cell(pos)
    if math.dist(foot_center(base), pos) > 0.16 or state.st.get("jumping"):
        return False
    if any(is_protected_cell(offset_cell(base, dy)) for dy in (0, 1)):
        return False
    floors = [(i, y - 1, j) for i in range(x - 1, x + 2) for j in range(z - 1, z + 2)]
    air = [offset_cell(base, dy) for dy in range(4)]
    air.extend((i, y + dy, j) for i, _, j in floors if (i, j) != (x, z) for dy in range(3))
    # No adjacent cliff, fluid, or climbable first step onto the column.
    blocks = _observe(ex, state, (*floors, *air))
    return (all(_solid(blocks.get(cell, {})) for cell in floors)
            and all(_dry_name(blocks.get(cell, {})) in OPEN_AIR for cell in air))


def try_escape_refuge(ex, state, st, hostile, *, ranged):
    """True is verified cover; False refreshes the existing fallback, None declines new actions."""
    pos = _dry_position(state, st)
    distance = hostile.get("dist")
    nearest = bare(hostile.get("name"))
    if (pos is None or not nearest or type(distance) not in (int, float) or not math.isfinite(distance)
            or distance < _MIN_CLEAR or (nearest == "creeper" and distance < creeper_flee_clearance(state))):
        return None
    epoch = getattr(ex, "_preempt_epoch", None)
    if epoch is None:
        return None  # No preemption token to guard multi-step refuge actions.
    world = state.world_scope(), state.connection_epoch, epoch
    hp, hurt_seq = state.hp, state.last_hurt_seq
    routes = [(kind, points) for kind, route in _known_routes(state, st, world[0][0])
              if (points := _route_points(pos, route))]
    pillar = (not ranged and nearest in _PILLAR_MOBS and distance >= _PILLAR_START_CLEAR
              and state.count("cobblestone") >= 2)
    if not routes and not pillar:
        return None
    threats = _threats(ex, st)
    if not threats or not _safe_segment(state, pos, pos, threats) or (ranged and not any(
            name in _RANGED_HOSTILES for name, _ in threats)):
        return None

    def current_world():
        if (state.world_scope(), state.connection_epoch, ex._preempt_epoch) != world:
            raise Replan("掩体撤退被抢占或会话已变化")
        return state.hp >= hp and state.last_hurt_seq == hurt_seq

    def current(*, grounded=True, settle=False):
        latest = settle_dry_landing(ex, state) if settle else state.refresh_status(ex.client, max_age_s=0)
        if not current_world():
            return latest, None
        return latest, _dry_position(state, latest) if grounded else _valid_vec3(latest.get("pos"))

    for kind, points in routes:
        if not _verified_refuge(ex, state, pos, points, threats):
            continue
        latest, before = st, pos
        for index, target in enumerate(points):
            if index:
                fresh = _threats(ex, latest)
                if fresh is None or not _verified_refuge(ex, state, before, points[index:], fresh):
                    return False
            if not current_world() or _dry_position(state, state.st) != before:
                return False
            card_hit("C-1305", "沿已观测的干燥短路线退入已知避难所或矿道")
            try:
                result = ex.move_to(pos=list(target), rng=0, timeout=1.8, retries=0, stop_on=("death",))
            except Replan as err:
                code, _ = failure(err)
                if _is_preemption(err) or code not in (*NAV_FAIL_CODES, "timeout", "busy"):
                    raise
                yield rec("move_to", pos=target, refuge=kind, error_code=code)
                return False
            yield rec("move_to", result, pos=target, refuge=kind)
            _check_receipt(result)
            latest, before = current(settle=target[1] != before[1])
            if before is None or math.dist(before, target) > 0.4 or block_cell(before) != block_cell(target):
                return False
        fresh = _threats(ex, latest)
        if (fresh is not None and _verified_refuge(ex, state, before, (), fresh)
                and current_world() and _dry_position(state, state.st) == before):
            card_hit("C-1305", "撤入后复核实底、顶板及最新敌位遮挡")
            yield rec("hold_escape_refuge", refuge=kind, pos=before)
            return True
        return False

    if not pillar or not all(name in _PILLAR_MOBS and math.dist(pos, ent) >= _PILLAR_START_CLEAR
                             for name, ent in threats) or not _pillar_site(ex, state, pos):
        return None
    latest, before = current()
    fresh = _threats(ex, latest) if before == pos else None
    if not fresh or not all(name in _PILLAR_MOBS and math.dist(pos, ent) >= _PILLAR_START_CLEAR for name, ent in fresh):
        return False
    base = block_cell(pos)
    card_hit("C-1305", "仅地面近战威胁且四周干燥实底，原地搭两格圆石柱")
    with closing(flow := pillar_up(ex, state, height=2, item="cobblestone")):
        while True:
            try:
                step = next(flow)
            except StopIteration as finished:
                if not finished.value:
                    return False
                break
            yield step
            _check_receipt(step.get("result"))
            latest, now = current(grounded=False)
            fresh = _threats(ex, latest) if now is not None else None
            if (now is None or latest.get("alive") is False or latest.get("ready") is False
                    or any(latest.get(flag) for flag in ("on_fire", "in_water", "submerged", "in_lava", "in_vehicle"))
                    or block_cell(now)[::2] != base[::2] or fresh is None or not all(
                        name in _PILLAR_MOBS and math.dist(now, ent) >= _MIN_CLEAR for name, ent in fresh)):
                return False
    latest, landing = current(settle=True)
    top = offset_cell(base, 2)
    if landing is None or block_cell(landing) != top or math.dist(landing, foot_center(top)) > 0.16:
        return False
    stack = (base, offset_cell(base, 1))
    blocks = _observe(ex, state, (*stack, top, offset_cell(top, 1)))
    fresh = _threats(ex, latest)
    if (fresh is not None and all(name in _PILLAR_MOBS and landing[1] - ent[1] >= 2.0
                                  and math.dist(landing, ent) >= _MIN_CLEAR for name, ent in fresh)
            and all(_dry_name(blocks.get(cell, {})) == "cobblestone" for cell in stack)
            and all(_clear(blocks.get(cell, {})) for cell in (top, offset_cell(top, 1)))
            and current_world() and _dry_position(state, state.st) == landing):
        card_hit("C-1305", "复核两层圆石和柱顶落脚，敌怪仍在柱下")
        yield rec("hold_escape_refuge", refuge="pillar", pos=landing)
        return True
    return False
