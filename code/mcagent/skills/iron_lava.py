"""Fill an empty bucket only from a freshly observed, safely reachable source."""
from __future__ import annotations

import math
from collections.abc import Mapping
from heapq import heappop, heappush
from itertools import chain, islice
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan, State
from .base import Skill, failure, rec
from . import nav_control
from .block_table import BLOCK_TABLE
from .camp_plan import empty_slot_count
from .combat_control import check_interrupted
from .declutter import drop_junk_in_place
from .expedition_water import cross_water, water_crossing_width
from .field import LocalMoveMiss, _support_cells, move_local, scan_blocks
from .interaction import use_item_on
from .items import (
    AIR, NAV_FAIL_CODES, PASSABLE_COVER, PLACEABLE_BLOCKS, STONE_OR_BETTER_PICKS,
    bare, best_pickaxe, total_placeable,
)
from .landmark_nav import (
    SURFACE_LAVA_MIN_Y, LandmarkRouteBlocked, available_landmark_anchors,
    walk_to_landmark_anchor,
)
from .lava_expedition import can_depart_for_memo_lava, expedition_cooling, has_memo_lava_expedition, visit_memo_lava
from .lava_ledger import LAVA_BLOCKS
from .lava_mine_route import lava_work_threat_status, walk_recorded_lava_route
from .lava_roof import open_covered_source
from .lava_safety import retreat_from_lava
from .lava_source_scan import scan_bucket_sources
from .lava_tunnel import LavaTunnel, LavaTunnelMiss, lava_tunnel_range, lava_underground, underground_lava_sources
from .mine_return import is_underground_in_mine, recorded_mine_waypoints
from .mine_shaft import saved_shaft_route
from .mine_shelter import mine_seals_intact, mine_shelter_at_stance
from .mining import MINE_FLUIDS, SOLID_SUPPORT, WATER_BLOCKS, _thin_snow, matches_fluid
from .mining_terrain import MINING_PROBE_MAX_AGE_S, mining_block, mining_blocks, mining_name, section_mining_blocks
from .nav import NavRouteBlocked, overlaps_player_aabb
from .night_shelter import is_night_shelter_window, mine_side_trip_seals, safe_for_night_work
from .observations import completed_advancements, observe_block
from .reach import settle_dry_landing
from .registry import register
from .sightline import (
    DIG_EYE_REACH, block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist, feet_pos,
    voxel_line_cells,
)
from .surface_return import _MissingVoxels, _sky_obstruction, is_underground
from .terrain_scan import OCCLUDED, WATERLOGGABLE_OR_SNOW_PROPS, has_terrain_view
from .world_memo import is_lava_bucket_source, memo_for


_RADIUS = 32
_MEMO_RANGE = 160
_MEMO_MAX_VERTICAL_GAP = 12
_MIN_LAVA_ASCENT_Y = 24
_LIMIT = 32
_MAX_ROUTE = 8
_SURFACE_BANK_RANGE = 64
_MAX_BANK_DROP = 4
_PREFERRED_TUNNEL_DROP = 7  # Three digs per descending column leaves room in the 24-dig budget.
_MAX_SLOPE_STEPS = 12
_MAX_SLOPE_PROBES = 64
_ROUTE_COOLDOWN_S = 300.0
# A far walk that fails before the bank says nothing about the other source cells of the
# same pool; retrying each one re-walks the same blocked approach for 0.1 s each.
_FAR_ROUTE_MIN_DIST = 16.0
_FAR_CLUSTER_RADIUS = 12.0
_FAR_CLUSTER_HEIGHT = 6
_BUCKET_EYE_REACH = 3.75
_MINE_LAVA_RADIUS = 24
_MINE_LAVA_RISE = 6
_PLAYER_HALF_WIDTH = 0.3
_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_NEIGHBOR_STEPS = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))
_SOURCE_OFFSETS = tuple(
    (dx, dz) for dx in range(-3, 4) for dz in range(-3, 4) if 1 <= dx * dx + dz * dz <= 9
)
_LOW_SUPPORT = frozenset({"mud", "soul_sand", "farmland", "dirt_path"})
_SUPPORT = SOLID_SUPPORT | set(PLACEABLE_BLOCKS) | _LOW_SUPPORT | {"bedrock", "obsidian", "blackstone"}
_DAM_BLOCKS = tuple(p for p in PLACEABLE_BLOCKS if not p.endswith("_planks"))
_BANK_CUT = SOLID_SUPPORT | {"netherrack"}
_FEET_CLEAR = AIR | PASSABLE_COVER
# Only the latest local miss matters; crossing into a new region permits a fresh scan.
_LOCAL_MISS: WeakKeyDictionary[State, tuple[tuple, float]] = WeakKeyDictionary()


def _observe(ex, pos, *, force=False):
    return observe_block(ex, list(pos), force=force)


def _lava_source(block):
    return is_lava_bucket_source(bare(block.get("name")), block.get("properties"))


def observe_lava_source(ex, state, source, *, sky=None, cool_depleted=False):
    scope = state.world_scope()
    block = _observe(ex, source, force=True)
    if state.world_scope() != scope:
        return False
    memo = memo_for(state)
    changed = memo.observe_lava(source, block, dimension=scope[0], fresh=True, sky=sky)
    available = _lava_source(block)
    if cool_depleted and changed and not available:
        properties = block.get("properties")
        # An incomplete lava snapshot is not proof the source is gone.
        if (bare(block.get("name")) not in LAVA_BLOCKS
                or isinstance(properties, Mapping) and properties.get("level") is not None):
            memo.cool_lava_source(source, dimension=scope[0], cooldown_s=_ROUTE_COOLDOWN_S)
            card_hit("C-1402", "实读确认远岸源格已失效，单格冷却后继续候选")
    return available


def remember_lava_stance(ex, state, status, source, *, route=()):
    """Only record a real observed bank, not a hypothetical pathfinder landing."""
    dim = state.world_scope()[0]
    stance = block_cell(status["pos"])
    if (stance[::2] == source[::2] or not _dry_stance(ex, stance)
            or not _mine_source_in_reach(ex, status, source, reach=DIG_EYE_REACH)
            or lava_at_stance_edge(ex, status, except_source=source)):
        return
    memo = memo_for(state)
    sky = None
    if dim == "overworld":
        bank = next((p for p in memo.lava_pools(dimension=dim, origin=status)
                     if p.stance is not None and (source == p.pos or source in p.sources)), None)
        if bank is not None:
            sky = bank.sky
        if sky is None:
            try:
                # A real roof is sufficient; open sky needs evidence up to the build limit.
                if _sky_obstruction(ex, (source[0], source[1] - 1, source[2]), force=False, max_rise=5):
                    sky = False
                elif has_terrain_view(ex.client):
                    sky = _sky_obstruction(ex, (source[0], source[1] - 1, source[2]), force=False) is None
            except _MissingVoxels:
                pass
    buried = dim == "overworld" and (
        sky is False or source[1] < SURFACE_LAVA_MIN_Y or lava_underground(state, ex))
    if buried:
        trails = recorded_mine_waypoints(state)
        shaft = saved_shaft_route(memo.get_mine_shaft(dimension=dim))
        for path in (*trails, shaft):
            cells = tuple(map(block_cell, path))
            if stance in cells:
                route = cells[:cells.index(stance) + 1]
                break
    if dim == "the_nether" or dim == "nether":
        kind, sky = "nether", False
    elif route and buried:
        kind = "stairs" if any(p[1] != stance[1] for p in route) else "mine"
    elif buried:
        kind = "cave"
    else:
        kind = "surface"
    memo.record_lava_stance(source, stance, dimension=dim, sky=sky, route_kind=kind, route=route)


def survey_lava_stance(ex, state, status):
    """Opportunistic roadside verification: at most one fresh source per survey."""
    if (status.get("on_ground") is not True or status.get("health", 0) < 8
            or state.safety_intent or not status.get("pos")):
        return
    dim = state.world_scope()[0]
    for pool in memo_for(state).lava_pools(dimension=dim, origin=status):
        if pool.stance is not None:
            continue
        for source in pool.sources or (pool.pos,):
            if (not _mine_source_in_reach(ex, status, source)
                    or not _dry_stance(ex, block_cell(status["pos"]))
                    or lava_at_stance_edge(ex, status, except_source=source)):
                continue
            if observe_lava_source(ex, state, source):
                remember_lava_stance(ex, state, status, source)
                card_hit("C-1232", "路过岩浆源时一次实读，登记已核验岸边站位")
            return


def _stance_cells(cell):
    x, y, z = cell
    return (x, y - 1, z), cell, (x, y + 1, z)


def _dry_support(block):
    name = bare(block.get("name"))
    info = BLOCK_TABLE.get(name)
    return (not matches_fluid(block) and (name in _SUPPORT
            or (name != "ice" and info is not None and info.collision == "block"
                and not (info.dynamic_state or info.danger or info.fluid or info.falling))))


def _clear_feet(ex, cell, *, force=False, snapshot):
    _, feet, head = _stance_cells(cell)
    block = mining_block(ex, feet, force=force, snapshot=snapshot)
    name = bare(block.get("name"))
    if ((name in _FEET_CLEAR or (name == "snow" and _thin_snow(block)))
            and not matches_fluid(block)
            and mining_name(ex, head, force=force, snapshot=snapshot) in AIR):
        return name
    return ""


def _dry_stance(ex, cell, *, force=False, snapshot=None):
    floor, _, _ = _stance_cells(cell)
    if snapshot is None:
        snapshot = _stance_snapshot(ex, (cell,), force=force)
    if not _dry_support(mining_block(ex, floor, force=force, snapshot=snapshot)):
        return False
    if not (feet := _clear_feet(ex, cell, force=force, snapshot=snapshot)):
        return False
    if feet not in AIR:
        card_hit("C-933", "确认干燥地被脚格、承重和头部净空")
    return True


def _grounded_cell(ex, status):
    if (status.get("on_ground") is not True or status.get("alive") is False
            or any(status.get(flag) for flag in ("in_lava", "in_water", "submerged", "on_fire", "in_vehicle"))):
        raise Replan("先脱离液体或危险状态，再装岩浆")
    pos = feet_pos(status)
    x, y, z = cell = block_cell(pos)
    if 0.70 <= pos[1] - y < 1.0:
        raised = (x, y + 1, z)
        snapshot = _stance_snapshot(ex, (cell, raised))
        if (mining_name(ex, cell, snapshot=snapshot) in _LOW_SUPPORT
                and _dry_stance(ex, raised, snapshot=snapshot)):
            card_hit("C-933", "脚底落在矮块顶面，向上规整岩浆站位")
            return raised
    else:
        snapshot = _stance_snapshot(ex, (cell,))
    if _dry_stance(ex, cell, snapshot=snapshot):
        return cell

    # The centre still needs clearance when the supporting column is over the edge.
    floor = mining_block(ex, (x, y - 1, z), snapshot=snapshot)
    if (floor.get("name") and bare(floor["name"]) not in _SUPPORT and not matches_fluid(floor)
            and _clear_feet(ex, cell, snapshot=snapshot)):
        width = _PLAYER_HALF_WIDTH
        neighbors = [(nx, y, nz)
                     for nx in range(math.floor(pos[0] - width), math.ceil(pos[0] + width))
                     for nz in range(math.floor(pos[2] - width), math.ceil(pos[2] + width))
                     if (nx, nz) != (x, z)]
        snapshot = _stance_snapshot(ex, neighbors)
        supports = [p for p in neighbors if _dry_support(mining_block(ex, _stance_cells(p)[0], snapshot=snapshot))]
        candidate = min(
            (p for p in supports if _clear_feet(ex, p, snapshot=snapshot)),
            key=lambda p: (p[0] + 0.5 - pos[0]) ** 2 + (p[2] + 0.5 - pos[2]) ** 2,
            default=None,
        )
        if candidate is not None:
            if len(supports) > 1:
                card_hit("C-956", "脚框跨多个干实底，采用最近且有净空的站位")
            else:
                card_hit("C-933", "格边落地且净空，采用脚框覆盖的唯一干实心承重点")
            return candidate
        if status["dimension"] == "overworld":
            # Settled sand is a departure point, not an eligible working bank.
            if bare(floor["name"]) == "sand":
                card_hit("C-1217", "已落地的沙岸可作为取浆起点，仍另验装桶实底")
                return cell
            if bare(floor["name"]) == "ice" and mining_name(ex, (x, y - 2, z)) in WATER_BLOCKS:
                card_hit("C-1217", "脚下冰层盖水，挂起取浆并保留岩浆记忆")
                raise EnvBlocked("当前站在冰盖水面，离开冰面后再取浆",
                                 missing_predicate="lava_dry_shore", searched_volume="当前脚下两层",
                                 wake_on="chunk_moved")
    if status.get("on_ground") is True and _relaxed_lava_floor(ex, cell, snapshot=snapshot) \
            and _lava_gap_clear(ex, status, cell):
        # C-1561: the server already confirms standing on a solid block; only a point-blank
        # lava cell or a solid head still blocks the scoop.
        card_hit("C-1561", "脚下由服务端确认落地且与岩浆隔一格，承重/净空读不全也去装桶")
        return cell
    raise Replan("当前脚下承重和净空未确认，先退到干燥平台")


def _relaxed_lava_floor(ex, cell, *, snapshot=None) -> bool:
    """C-1561：脚下不是流体也不是会化水的冰层。"""
    name = bare(mining_block(ex, _stance_cells(cell)[0], snapshot=snapshot).get("name"))
    return name not in MINE_FLUIDS and name not in ("ice", "frosted_ice", "packed_ice", "blue_ice")


def _lava_gap_clear(ex, status, cell=None) -> bool:
    """C-1561：脚格/头格没有岩浆，贴身四向也与岩浆隔一格；头格实心会窒息。"""
    if cell is None:
        try:
            x, y, z = block_cell(status["pos"])
        except (KeyError, Replan):
            return False
        probe = status
    else:
        x, y, z = cell
        probe = {**status, "pos": [x + 0.5, float(y), z + 0.5]}
    feet = mining_block(ex, (x, y, z), force=True)
    head = mining_block(ex, (x, y + 1, z), force=True)
    if bare(feet.get("name")) in LAVA_BLOCKS or bare(head.get("name")) in LAVA_BLOCKS:
        return False
    info = BLOCK_TABLE.get(bare(head.get("name")))
    if info is not None and info.collision == "block":
        return False
    return not lava_at_stance_edge(ex, probe)


def _leave_water_for_lava(ex, state, status):
    """Only a short move to a witnessed dry shore; leave emergency swimming to Safety."""
    scope, epoch, hp = state.world_scope(), ex._preempt_epoch, status.get("health", 0)
    hurt = state.last_hurt_at

    def safe(pose):
        return (state.world_scope() == scope and ex._preempt_epoch == epoch and hp >= 8
                and pose.get("ready") is True and pose.get("alive") is not False
                and pose.get("health", 0) >= hp and state.last_hurt_at <= hurt
                and not state.safety_intent and not state.get_active_escape()
                and not any(pose.get(k) for k in ("in_lava", "on_fire", "in_vehicle")))

    pos = status.get("pos")
    if not pos or not safe(status):
        raise Replan("先脱离液体或危险状态，再装岩浆")
    x, y, z = block_cell(pos)
    candidates = sorted(((x + dx, y + dy, z + dz)
                         for dx, dz in _SOURCE_OFFSETS for dy in (0, 1)),
                        key=lambda p: (math.dist(pos, _foot_center(p)), p))
    for shore in candidates:
        center = _foot_center(shore)
        if math.dist(pos, center) > 3:
            break
        if not _dry_stance(ex, shore, force=True):
            continue
        dx, dz = center[0] - pos[0], center[2] - pos[2]
        distance = math.hypot(dx, dz)
        cols = nav_control._sweep(pos, dx / distance, dz / distance, distance)
        lane = tuple((cx, cy, cz) for cx, cz in cols for cy in range(y - 1, shore[1] + 2))
        landing_floor = _stance_cells(shore)[0]
        blocks = mining_blocks(ex, lane, force=True)

        def passable(cell, block):
            name = bare(block.get("name"))
            if name in WATER_BLOCKS:
                return True
            if cell[1] == y - 1 or cell == landing_floor:
                return _dry_support(block)
            return name in _FEET_CLEAR - {"void_air"} and not matches_fluid(block)

        if (not all(passable(cell, blocks.get(cell, {})) for cell in lane)
                or lava_at_stance_edge(ex, {**status, "pos": center})):
            continue
        fresh = state.refresh_status(ex.client, max_age_s=0)
        if not safe(fresh) or not fresh.get("pos") or block_cell(fresh["pos"]) != (x, y, z):
            break
        card_hit("C-1304", "从水中短移到最近已核验的干岸，再继续装桶")
        climbed = yield from nav_control.control_shore_climb(ex, state, shore)
        if climbed is None:
            try:
                fresh = yield from move_local(ex, state, center, rng=0, max_distance=3,
                                              require_move=True, retries=0, stop_on=("hurt", "death"))
            except LocalMoveMiss:
                break
        else:
            fresh = state.refresh_status(ex.client, max_age_s=0)
        if safe(fresh) and stationary_lava_footing(ex, fresh) and block_cell(fresh["pos"]) == shore:
            return fresh
        break
    raise Replan("先脱离液体或危险状态，再装岩浆：三格内未确认干岸落地")


def _stance_needs_props(name):
    # A fluid name already rules out the stance; only potentially dry blocks need state.
    return name not in MINE_FLUIDS and WATERLOGGABLE_OR_SNOW_PROPS(name)


def _stance_snapshot(ex, stances, *, force=False, extra=()):
    cells, floors = set(extra), set()
    for cell in stances:
        floor, feet, head = _stance_cells(cell)
        floors.add(floor)
        cells.update((floor, feet, head))
    return section_mining_blocks(ex, cells, force=force, opaque=cells - floors, need_props=_stance_needs_props)


def _step_clear(ex, start, end, snapshot, *, force=False):
    if not _dry_stance(ex, end, snapshot=snapshot, force=force):
        return False
    if start[1] == end[1]:
        return True
    x, y, z = min((start, end), key=lambda p: p[1])
    # A one-block step also sweeps the block above the lower stance's head.
    return mining_name(ex, (x, y + 2, z), snapshot=snapshot, force=force) in AIR


def _horizontal_steps(start, end):
    return abs(start[0] - end[0]) + abs(start[2] - end[2])


def _observed_route(ex, start, end, *, waypoints=None, max_rise=None):
    """Verify a short cardinal path; bank callers also collect its step-by-step route."""
    if start == end:
        return True
    if max_rise is None:
        max_rise = 2 if waypoints is not None else 1
    if abs(start[1] - end[1]) > max_rise:
        return False
    low, high = sorted((start[1], end[1]))
    ys = range(low, high + 1)
    dy = 1 if end[1] > start[1] else -1
    columns = [(x, z) for x in range(min(start[0], end[0]), max(start[0], end[0]) + 1)
               for z in range(min(start[2], end[2]), max(start[2], end[2]) + 1)]
    roofs = ((x, y + 2, z) for x, z in columns for y in range(low, high))
    snapshot = _stance_snapshot(ex, ((x, y, z) for x, z in columns for y in ys), extra=roofs)
    pending, previous = [start], {start: None}
    while pending:
        cell = pending.pop()
        x, y, z = cell
        for dx, dz in _CARDINALS:
            nx, nz = x + dx, z + dz
            if _horizontal_steps((nx, y, nz), end) >= _horizontal_steps(cell, end):
                continue
            for ny in ((y, y + dy) if y != end[1] else (y,)):
                step = (nx, ny, nz)
                if step not in previous and _step_clear(ex, cell, step, snapshot):
                    previous[step] = cell
                    if step == end:
                        if waypoints is not None:
                            while step != start:
                                waypoints.append(step)
                                step = previous[step]
                            waypoints.reverse()
                        return True
                    pending.append(step)
    return False


def _retreat_safe(ex, source, stance, *, force=False):
    x, y, z = stance
    sx, _, sz = source
    retreats = [(x + dx, y + dy, z + dz)
                for dx, dz in _CARDINALS if (x - sx) * dx + (z - sz) * dz >= 0
                for dy in (0, 1, -1)]
    roofs = ((cx, cy + 2, cz) for cx, cy, cz in (*retreats, stance))
    snapshot = _stance_snapshot(ex, (stance, *retreats), force=force, extra=roofs)
    return (_dry_stance(ex, stance, force=force, snapshot=snapshot)
            and any(_step_clear(ex, stance, retreat, snapshot, force=force) for retreat in retreats))


def _foot_center(stance):
    x, y, z = stance
    return x + 0.5, y, z + 0.5


def _in_local_range(status, stance):
    return math.dist(status["pos"], _foot_center(stance)) <= _MAX_ROUTE



def _surface_memo_banks(memo, status, dimension):
    banks = []
    for pool in memo.lava_pools(dimension=dimension, origin=status):
        if (pool.stance is None or pool.sky is False or pool.route_kind not in (None, "surface")
                or (pool.sky is None and pool.route_kind is None and pool.pos[1] < SURFACE_LAVA_MIN_Y)):
            continue
        distance = math.dist(status["pos"], _foot_center(pool.stance))
        if (_MAX_ROUTE < distance <= _SURFACE_BANK_RANGE
                and any(not memo.lava_cooling(source, dimension=dimension) for source in pool.sources)):
            banks.append((distance, pool))
    banks.sort(key=lambda bank: bank[0])
    return [pool for _, pool in banks]

def _choose_approach(ex, status, start, sources, *, rescan=False, local_only=False):
    options = []
    local_only = local_only or is_night_shelter_window(status)
    for source in sources:
        if local_only and not _in_local_range(status, source):
            continue
        x, y, z = source
        rise = start[1] - y
        if -1 <= rise <= 2:
            steps, max_gap = (0, 1, -1), 2
        elif not rescan and 3 <= rise <= _MAX_BANK_DROP and _in_local_range(status, source):
            steps, max_gap = (0, -1, -2), 3
        else:
            continue
        options.extend((source, (x + dx, start[1] + dy, z + dz))
                       for dx, dz in _SOURCE_OFFSETS for dy in steps if -1 <= rise + dy <= max_gap)
    options.sort(key=lambda option: math.dist(start, option[1]))
    for source, stance in options:
        if rescan and stance == start:
            continue
        local = _in_local_range(status, stance)
        down_bank = start[1] - source[1] > 2
        if not local and (rescan or down_bank or local_only):
            continue
        pose = status if stance == start else {**status, "pos": _foot_center(stance)}
        if not ((rescan or can_reach_block(ex, pose, source)) and _retreat_safe(ex, source, stance)):
            continue
        route = []
        if not local or _observed_route(ex, start, stance, waypoints=route if down_bank else None):
            return source, stance, route
    return None


def underground_lava_site(ex, state, status):
    """Don't classify a surface bot as underground just because the anchor is low."""
    return (bare(status.get("dimension")) == "overworld"
            and status["pos"][1] < SURFACE_LAVA_MIN_Y + _MINE_LAVA_RISE
            and (is_underground(state) or is_underground_in_mine(ex, state)
                 or mine_shelter_at_stance(state, status) is not None))


def _mine_source_near(start, source):
    return (source[1] < SURFACE_LAVA_MIN_Y and abs(source[1] - start[1]) <= _MINE_LAVA_RISE
            and math.hypot(source[0] - start[0], source[2] - start[2]) <= _MINE_LAVA_RADIUS)


def nearby_mine_lava(state, status, sources):
    """Merge current sightings and memo candidates; neither authorizes an action."""
    start = block_cell(status["pos"])
    memo = memo_for(state)
    cells = {entry.pos for entry in memo.query("lava_source", dimension="overworld", origin=status)
             if entry.block == "lava" and _mine_source_near(start, entry.pos)}
    cells.update(cell for cell in sources if _mine_source_near(start, cell))
    return sorted(cells, key=lambda cell: eye_to_block_dist(status, cell))[:12]


def mine_lava_worksite(ex, state, status):
    if (bare(status.get("dimension")) != "overworld" or status.get("ready") is not True
            or status.get("alive") is False
            or status.get("on_ground") is not True or status.get("health", 0) < 12
            or state.safety_intent or not total_placeable(state)
            or any(status.get(flag) for flag in ("in_lava", "in_water", "submerged", "on_fire", "in_vehicle"))
            or not safe_for_night_work(state, status, clear_dist=8.0, min_hp=12.0)):
        return False
    if is_night_shelter_window(status):
        info = mine_shelter_at_stance(state, status)
        if (not info or info.get("building") or info.get("opening") or info.get("retreat")
                or not state.is_in_sealed_shelter() or not mine_seals_intact(ex, info, state=state)):
            return False
    _, y, _ = block_cell(status["pos"])
    return all(_mine_bank(ex, (x, y, z)) for x, _, z in _support_cells(status["pos"]))


def _mine_bank(ex, stance):
    """The footing must not be a block hung over lava or an unobserved drop."""
    if not _dry_stance(ex, stance, force=True):
        return False
    x, y, z = stance
    below = (x, y - 2, z)
    return _dry_support(mining_block(ex, below, force=True))


def mine_lava_lane(ex, stance, source):
    """No cut, descent, gap or lava between the dry stance and the source lip."""
    x, y, z = stance
    sx, sy, sz = source
    if stance[::2] == source[::2] or not 0 <= y - sy <= 1:
        return False
    lane = voxel_line_cells(_foot_center((x, y, z)), _foot_center((sx, y, sz)))
    between = [p for p in lane if p not in (stance, (sx, y, sz))]
    back = [(x + dx, y, z + dz) for dx, dz in _CARDINALS if (x - sx) * dx + (z - sz) * dz > 0]
    terrain = _stance_snapshot(ex, (*between, *back), force=True)
    return (all(_dry_stance(ex, p, force=True, snapshot=terrain) for p in between)
            and any(_mine_bank(ex, p) for p in back if _dry_stance(ex, p, force=True, snapshot=terrain)))


def mine_lava_approaches(ex, status, source):
    """Yield in-place or short, fully observed dry routes, never a walk to the lava itself."""
    start = block_cell(status["pos"])
    x, y, z = source
    candidates = sorted({start, *((x + dx, sy, z + dz) for dx, dz in _SOURCE_OFFSETS for sy in (y, y + 1))},
                        key=lambda cell: (math.dist(start, cell), cell))
    for stance in candidates:
        pose = status if stance == start else {**status, "pos": _foot_center(stance)}
        if not _mine_source_in_reach(ex, pose, source) or not mine_lava_lane(ex, stance, source):
            continue
        route = []
        if (_observed_route(ex, start, stance, waypoints=route, max_rise=_MINE_LAVA_RISE)
                and all(_mine_bank(ex, step) for step in route)):
            yield pose, route


def walk_mine_lava_route(ex, state, status, route):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    here = block_cell(status["pos"])
    health = status["health"]
    for step in route:
        status = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or status["health"] < health or block_cell(status["pos"]) != here
                or not mine_lava_worksite(ex, state, status)
                or not _step_clear(ex, here, step, None, force=True) or not _mine_bank(ex, step)):
            raise _blocked("safe_lava_access")
        status = yield from move_local(ex, state, _foot_center(step), rng=0, max_distance=_MAX_ROUTE,
                                       require_move=True, retries=0, stop_on=("hurt", "death"))
        if (block_cell(status["pos"]) != step or state.world_scope() != scope or ex._preempt_epoch != epoch
                or status["health"] < health):
            raise Replan("岩浆岸边移动被打断或站位变化")
        here = step
    return status


def return_to_mine_lava_stance(ex, state, stance, *, scope, epoch):
    status = state.st
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("采集黑曜石期间世界状态变化或安全抢占")
    here = block_cell(status["pos"])
    if here == stance:
        return
    route = []
    if not _observed_route(ex, here, stance, waypoints=route):
        raise Replan("拾取黑曜石后未确认回到原站位的干路")
    yield from walk_mine_lava_route(ex, state, status, route)


def visit_lava_bank(ex, state, pool, source, *, local_only=False):
    """Reuse the stored bank via existing walkers, then verify the actual landing."""
    status = state.st
    stance = pool.stance
    if stance is None:
        return False
    here = block_cell(status["pos"])
    if here != stance:
        buried = pool.route_kind in ("mine", "stairs", "cave")
        if (not local_only and buried and (pool.route or not _in_local_range(status, stance))
                and can_depart_for_memo_lava(ex, state, status)):
            yield from walk_recorded_lava_route(ex, state, stance, extra_treads=pool.route)
            status = state.st
            here = block_cell(status["pos"])
        try:
            if here != stance and _in_local_range(status, stance):
                route = []
                if not _observed_route(ex, here, stance, waypoints=route):
                    return False
                yield from _move_down_bank(ex, state, here, route)
            elif here != stance and not local_only and not buried and not is_night_shelter_window(status):
                yield from _move_to_approach(ex, state, status, source, stance)
        except (LocalMoveMiss, NavRouteBlocked, LandmarkRouteBlocked):
            return False
    status = state.refresh_status(ex.client, max_age_s=0)
    return (block_cell(status["pos"]) == stance and stationary_lava_footing(ex, status))


def _remembered_approach(ex, state, status, start, entries):
    dim = status["dimension"]
    memo = memo_for(state)
    covered = {p for pool in memo.lava_pools(dimension=dim) if pool.sky is False
               for p in (pool.sources or (pool.pos,))}
    nearby = (p for p in entries if (dim != "overworld" or p[1] >= SURFACE_LAVA_MIN_Y and p not in covered)
              and eye_to_block_dist(status, p) <= _MAX_ROUTE and not memo.lava_cooling(p, dimension=dim))
    repair_sources = []
    for source in islice(nearby, 12):
        if not observe_lava_source(ex, state, source):
            continue
        if choice := _choose_approach(ex, status, start, (source,), local_only=True):
            card_hit("C-152", "优先核对附近台账源格的干燥站位，免宽域岩浆扫描")
            return choice, ()
        repair_sources.append(source)
    return None, repair_sources


def _move_down_bank(ex, state, start, route, *, guard=None):
    here = start

    def check_start(pose):
        guard(pose)
        if _grounded_cell(ex, pose) != here:
            raise Replan("下坡接近有顶岩浆时偏离已核验干路")

    for step in route:
        if not _step_clear(ex, here, step, None, force=True):
            raise _blocked("safe_lava_access")
        arrived = yield from move_local(ex, state, _foot_center(step), rng=0, max_distance=_MAX_ROUTE,
                                        require_move=True, stop_on=("hurt", "death"),
                                        check_start=check_start if guard is not None else None,
                                        retries=0 if guard is not None else None)
        if guard is not None:
            guard(arrived)
        if _grounded_cell(ex, arrived) != step:
            raise _blocked("safe_lava_access")
        here = step


def _move_to_approach(ex, state, status, source, stance):
    if _in_local_range(status, stance):
        yield from move_local(ex, state, _foot_center(stance), rng=0, max_distance=_MAX_ROUTE,
                              require_move=True, stop_on=("hurt", "death"))
    else:
        card_hit("C-621", "岩浆超出原地短路范围，改走已复核的干燥落点")
        yield from walk_to_landmark_anchor(ex, state, status, source, label="lava", rng=0, approach=stance)


def _scan_lava(ex, state):
    sources, scan = scan_bucket_sources(ex, state, radius=_RADIUS, limit=_LIMIT)
    if scan.get("ready") is False:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描岩浆源")
    status = state.refresh_status(ex.client, max_age_s=0)
    if status.get("dimension") != scan["dimension"]:
        raise Replan("维度变化后应重新搜索岩浆源")
    memo = memo_for(state)
    sources = [source for source in sources if not memo.lava_cooling(source, dimension=status["dimension"])]
    return sources, scan["blocks"], status, block_cell(status["pos"])


def _lava_anchors(memo, dimension):
    sources = {entry.pos for entry in memo.query("lava_source", dimension=dimension)}
    known_surface = set(memo.landmarks("surface_lava", dimension=dimension))
    covered = {p for pool in memo.lava_pools(dimension=dimension) if pool.sky is False
               for p in (pool.sources or (pool.pos,))}
    cells = memo.lava_candidates(dimension=dimension)
    anchors = {p: ("lava_source" if p in sources else "memo_lava") for p in cells}
    return anchors, {p for p in cells if p not in covered and (p in known_surface or p[1] >= SURFACE_LAVA_MIN_Y)}


def _night_lava_bank_ready(memo, status, anchors, surface_anchors):
    nearby = (cell for cell in anchors if _in_local_range(status, cell)
              and (anchors[cell] == "lava_source" or cell in surface_anchors))
    dim = status.get("dimension") or "overworld"
    return next(available_landmark_anchors(memo, nearby, dimension=dim), None) is not None


def surface_lava_waits_for_dawn(state):
    """A known lead that needs travel is not a reason for blind nighttime exploration."""
    st = state.st
    if (state.inventory_dirty or not state.count("bucket") or not st.get("pos")
            or not is_night_shelter_window(st) or is_underground(state)):
        return False
    memo = memo_for(state)
    dim = state.world_scope()[0]
    anchors, surface_anchors = _lava_anchors(memo, dim)
    leads = (cell for cell in anchors if eye_to_block_dist(st, cell) <= _MEMO_RANGE)
    return (next(available_landmark_anchors(memo, leads, dimension=dim), None) is not None
            and not _night_lava_bank_ready(memo, st, anchors, surface_anchors))


def _scan_region(state, status):
    x, y, z = block_cell(status["pos"])
    return (state.world_scope(), x // 16, y // 16, z // 16)


def _cool_lava_anchor(memo, anchor, dimension, *, error_code="route_blocked"):
    memo.mark_unreachable(anchor, dimension=dimension, category="landmark",
                          error_code=error_code, cooldown_s=_ROUTE_COOLDOWN_S)
    if error_code == "route_blocked":
        card_hit("C-933", "岩浆锚点路线确认受阻，冷却 300 秒")


def _same_lava_cluster(left, right):
    """One pool bank: close horizontally and within a short drop, not another level's lava."""
    return (abs(left[1] - right[1]) <= _FAR_CLUSTER_HEIGHT
            and math.hypot(left[0] - right[0], left[2] - right[2]) <= _FAR_CLUSTER_RADIUS)


def _cross_lava_gap(ex, state, status, anchor):
    """Board only from at most three dry steps away and with a checked landing."""
    scope, epoch, hp = state.world_scope(), ex._preempt_epoch, status.get("health", 20)

    approach_steps = 3

    def safe(pose):
        return (state.world_scope() == scope and ex._preempt_epoch == epoch
                and not state.safety_intent and not state.get_active_escape()
                and not is_night_shelter_window(pose) and pose.get("health", 20) >= hp
                and safe_for_night_work(state, {**pose, "in_vehicle": None}, clear_dist=8.0, min_hp=12.0))

    if scope[0] != "overworld" or state.night_water_reentry_locked() or not safe(status):
        return False
    start = _grounded_cell(ex, status)
    sx, sy, sz = start
    offsets = range(-approach_steps, approach_steps + 1)
    nearby = ((sx + dx, sy + dy, sz + dz) for dx in offsets for dz in offsets
              if abs(dx) + abs(dz) <= approach_steps for dy in offsets)
    snapshot = _stance_snapshot(ex, nearby)
    parents = {start: None}
    pending = [(start, 0)]
    ax, _, az = anchor
    closer_than = math.hypot(ax - sx, az - sz)
    for here, depth in pending:
        x, y, z = here
        for direction in _CARDINALS:
            dx, dz = direction
            if (ax - x) * dx + (az - z) * dz <= 0:
                continue
            if (width := water_crossing_width(ex, state, here, direction)) is None:
                continue
            if math.hypot(ax - x - (width + 1) * dx, az - z - (width + 1) * dz) >= closer_than:
                continue
            path, cell = [], here
            while cell != start:
                path.append(cell)
                cell = parents[cell]
            current = start
            for step in reversed(path):
                pose = state.refresh_status(ex.client, max_age_s=0)
                if not safe(pose) or _grounded_cell(ex, pose) != current:
                    raise Replan("赴岩浆岸边时安全状态或站位已变化")
                if not _step_clear(ex, current, step, None, force=True):
                    return False
                yield from move_local(ex, state, _foot_center(step), rng=0, max_distance=3,
                                      require_move=True, retries=0, stop_on=("hurt", "death"))
                current = step
            if _grounded_cell(ex, state.st) != here:
                return False
            if (yield from cross_water(ex, state, direction, safe=safe)):
                card_hit("C-1131", "地表岩浆干路被水截断，经双岸复核的短水道乘船抵达对岸")
                return True
            return False
        if depth < approach_steps:
            for dx, dz in _CARDINALS:
                for dy in (0, -1, 1):
                    step = x + dx, y + dy, z + dz
                    if step not in parents and _step_clear(ex, here, step, snapshot):
                        parents[step] = here
                        pending.append((step, depth + 1))
    return False


def _rescan_landmark(ex, state, status, start, observed):
    """Visit a landmark only from outside underground lava worksites."""
    if lava_underground(state, ex):
        return None
    _LOCAL_MISS[state] = (_scan_region(state, status), monotonic())
    memo = memo_for(state)
    dimension = status["dimension"]
    anchors, surface_anchors = _lava_anchors(memo, dimension)
    # Underground anchors are handled by the expedition, not surface navigation.
    candidates = (cell for cell in anchors if eye_to_block_dist(status, cell) <= _MEMO_RANGE
                  and (dimension != "overworld" or cell in surface_anchors or _in_local_range(status, cell)))
    last_blocked = None
    failed_clusters = []
    ordered = sorted(candidates, key=lambda cell: (anchors[cell] != "lava_source", eye_to_block_dist(status, cell)))
    for anchor in available_landmark_anchors(memo, ordered, dimension=dimension):
        surface = anchor in surface_anchors
        gap = abs(anchor[1] - start[1])
        if gap > _MEMO_MAX_VERTICAL_GAP and not surface:
            card_hit("C-798", "跳过隔层岩浆锚点，不冷却路线")
            continue
        local = _in_local_range(status, anchor) and (not surface or gap <= 6)
        if not local and (is_night_shelter_window(status) or dimension == "overworld" and not surface):
            continue
        far_route = not local and eye_to_block_dist(status, anchor) > _FAR_ROUTE_MIN_DIST
        if far_route and any(_same_lava_cluster(anchor, blocked) for blocked in failed_clusters):
            card_hit("C-1434", f"远距路线已在同簇受阻，跳过相邻岩浆锚点 {anchor}，不逐格重走")
            continue
        if local:
            if anchor in observed or (approach := _choose_approach(ex, status, start, (anchor,), rescan=True)) is None:
                continue
            _, stance, _ = approach
        if last_blocked is not None:
            card_hit("C-798", "岩浆地标路线受阻后改试未冷却的备选锚点")
        if anchors[anchor] == "lava_source":
            card_hit("C-706", "选中已确认源格地标，优先于普通岩浆锚点")
        elif anchors[anchor] == "memo_lava":
            card_hit("C-798", "选用资源台账中未登记为地标的地表岩浆")
        card_hit("C-621", "近场未见可装桶源格，走向未冷却地标旁的干燥站位复扫")
        try:
            if local:
                yield from _move_to_approach(ex, state, status, anchor, stance)
            else:
                card_hit("C-706", "远距岩浆地标交给分段导航，到干燥站位后再查源格与高差")
                if surface:
                    yield from walk_to_landmark_anchor(
                        ex, state, status, anchor, label="surface_lava", rng=5, surface=True,
                        cross_gap=lambda pose: _cross_lava_gap(ex, state, pose, anchor),
                    )
                else:
                    yield from walk_to_landmark_anchor(ex, state, status, anchor, label="lava_source", rng=4)
        except LandmarkRouteBlocked as err:
            # The direct walker reports fresh terrain failures; cooling=True is only
            # raised by the higher-level goto_known_landmark_or_biome entry point.
            if lava_underground(state, ex):
                return None
            if far_route:
                failed_clusters.append(anchor)
                card_hit("C-1434", f"远距岩浆路线在 {anchor} 受阻，本簇不再逐格重走，只冷却该代表格")
            _cool_lava_anchor(memo, anchor, dimension)
            card_hit("C-1304", "地标路线受阻仅冷却所选岩浆格，继续找备选")
            last_blocked = err
            current = state.st
            if current["pos"] != status["pos"]:
                start = _grounded_cell(ex, current)
                observed = ()
            status = current
            continue
        except Replan as err:
            code, extra = failure(err)
            if not extra.get("target_unloaded") and code != "unreachable_recent" and (
                isinstance(err, (NavRouteBlocked, LocalMoveMiss)) or code in NAV_FAIL_CODES
            ):
                if lava_underground(state, ex):
                    return None
                if far_route:
                    failed_clusters.append(anchor)
                    card_hit("C-1434", f"远距岩浆接近在 {anchor} 失败，本簇不再逐格重走，只冷却该代表格")
                _cool_lava_anchor(memo, anchor, dimension)
                card_hit("C-1304", "岩浆接近失败仅冷却目标格")
                last_blocked = err
                status = state.st
                start = _grounded_cell(ex, status)
                observed = ()
                continue
            raise
        return anchor
    if last_blocked is not None:
        raise last_blocked
    return None


def _blocked(missing):
    return EnvBlocked(
        "未确认岩浆源格，请到新区域重新观察" if missing == "lava_source"
        else "发现岩浆源，但未确认可站稳、挡住流浆并够到源格，请换观察位置",
        missing_predicate=missing,
        searched_volume=f"当前视点半径 {_RADIUS} 格内最多 {_LIMIT} 个暴露岩浆候选",
        wake_on="chunk_moved",
    )


def _surface_lava_wait(state, status):
    """C-991 leaves ascent to the main loop; classify an off-level surface lead."""
    if not is_underground(state):
        return None
    memo = memo_for(state)
    dimension = status["dimension"]
    anchors, surface_anchors = _lava_anchors(memo, dimension)
    y = status["pos"][1]
    exits = [trail[0] for trail in recorded_mine_waypoints(state)]
    if shaft := memo.get_mine_shaft(dimension=dimension):
        exits.append(_foot_center(shaft["entry"]))
    candidates = (cell for cell in anchors
                  if cell in surface_anchors and abs(cell[1] - y) > _MEMO_MAX_VERTICAL_GAP
                  and (eye_to_block_dist(status, cell) <= _MEMO_RANGE
                       or any(eye_to_block_dist(exit_pos, cell) <= _MEMO_RANGE for exit_pos in exits)))
    if next(available_landmark_anchors(memo, candidates, dimension=dimension), None) is None:
        return None
    night = is_night_shelter_window(status)
    deep = y < _MIN_LAVA_ASCENT_Y
    card_hit("C-956", "深井不为地表岩浆启动返表" if deep and not night
             else "返表条件未就绪，挂起地表取浆")
    return EnvBlocked(
        "已知岩浆在地表，等待安全或出井后再取浆",
        missing_predicate="surface_lava_exit_ready",
        searched_volume="地下矿道状态",
        wake_on="day" if night else "chunk_moved",
    )


def _fill_expedition(ex, state, *, only_source=None):
    if not state.count("bucket"):
        return False

    def fill(source):
        if (yield from try_fill_mine_lava(ex, state, state.st, sources=(source,), reach=DIG_EYE_REACH,
                                        bucket_attempt=True)):
            card_hit("C-1140", f"地下远征在 {source} 装到岩浆桶")
            return True
        return False

    return (yield from visit_memo_lava(ex, state, fill, bucket=True, only_source=only_source))


def _fill_underground(ex, state, sources=None, *, covered_only=False):
    """Use recorded treads before cutting, then share one short-tunnel budget."""
    if bare(state.st["dimension"]) != "overworld":
        return False
    tunnel = None
    tunnel_spent = False
    found = False
    tried = set()
    tunnel_misses = set()

    def bucket_site(pose, source):
        if _lava_source(_observe(ex, source, force=True)) and _mine_source_in_reach(
                ex, pose, source, reach=DIG_EYE_REACH):
            return True
        return None

    def fill_from_tunnel(source):
        nonlocal tunnel, tunnel_spent
        if tunnel_spent or memo.lava_cooling(source):
            return False
        if (not covered_only and -64 <= source[1] <= 0
                and source[1] - block_cell(state.st["pos"])[1] >= 2):
            # Let C-1220 rise on intact rock before a short cut undercuts the climbing treads.
            card_hit("C-1232", "台账岩浆高出两格，保留岩坎交给地下远征登岸")
            return False
        if tunnel is None:
            tunnel = LavaTunnel(ex, state, state.st)
        try:
            arrival = yield from tunnel.approach(source, bucket_site, require_retreat=False)
        except LavaTunnelMiss:
            tunnel_spent = True
            tunnel_misses.add(source)
            return False
        if arrival is None:
            tunnel_misses.add(source)
            return False
        pose, _ = arrival
        if (yield from try_fill_mine_lava(ex, state, pose, sources=(source,), reach=DIG_EYE_REACH,
                                        bucket_attempt=True)):
            card_hit("C-991", "地下短巷道末端就地装到岩浆桶")
            return True
        tunnel_misses.add(source)
        return False

    if state.count("bucket") > 1 and not state.count("water_bucket"):
        from .nether_mining import _try_memo_cast_water  # nether_mining also uses this module's lava helpers.

        if (yield from _try_memo_cast_water(ex, state, local_only=True)):
            card_hit("C-1193", "前往地下岩浆前顺路装水，保留一个空桶装浆")

    memo = memo_for(state)
    entries = (memo.query("lava_source", dimension="overworld", origin=state.st)
               if not covered_only and can_depart_for_memo_lava(ex, state, state.st) else ())
    join_cache = {}
    for entry in entries:
        source = entry.pos
        if (entry.block != "lava" or source[1] >= SURFACE_LAVA_MIN_Y
                or expedition_cooling(memo, source) or memo.lava_cooling(source)):
            continue
        if not (yield from walk_recorded_lava_route(ex, state, source, join_cache=join_cache)):
            continue
        if not _observed_mine_source(ex, source):
            continue
        found = True
        if (yield from try_fill_mine_lava(ex, state, state.st, sources=(source,), reach=DIG_EYE_REACH,
                                        bucket_attempt=True)):
            card_hit("C-1077", "沿已记录矿道抵达地下岩浆源并装桶")
            return True
        tried.add(source)
        if not tunnel_spent:
            card_hit("C-1077", "先沿旧矿道接近已记忆的岩浆，再尝试最后短段")
            if (yield from fill_from_tunnel(source)):
                return True

    if sources is None:
        return False  # Caller is still evaluating surface options.
    candidates = sources if covered_only else underground_lava_sources(ex, state, state.st, sources, allow_cauldron=True)
    for source in candidates:
        found = True
        if source not in tried and (yield from fill_from_tunnel(source)):
            return True
    if not covered_only and (yield from _fill_expedition(ex, state)):
        return True
    for source in tunnel_misses:
        if not memo.lava_cooling(source):
            memo.cool_lava_source(source, cooldown_s=_ROUTE_COOLDOWN_S)
            card_hit("C-1304", "短巷未能接通，只冷却尝试的源格")
    _LOCAL_MISS[state] = (_scan_region(state, state.st), monotonic())
    if not found and (pause := _surface_lava_wait(state, state.st)) is not None:
        raise pause
    raise _blocked("safe_lava_access" if found else "lava_source")


def _covered_lava_source(ex, source, *, record_cover=False):
    x, y, z = source
    roof = _observe(ex, (x, y + _MAX_BANK_DROP, z), force=True)
    if not _dry_support(roof) and (record_cover or bare(roof.get("name")) != OCCLUDED):
        return False
    return observe_lava_source(ex, ex.state, source, sky=False if record_cover else None)


def _covered_lava_slope(ex, start, source):
    """Prefer a dry start that leaves dig budget; keep the first in-range fallback."""
    parents = {start: None}
    pending = [(start[1], 0, start)]
    target = None
    for _ in range(_MAX_SLOPE_PROBES):
        if not pending:
            break
        y, depth, here = heappop(pending)
        if lava_tunnel_range(here, source):
            if abs(y - source[1]) <= _PREFERRED_TUNNEL_DROP:
                if target is not None:
                    card_hit("C-1200", "找到高差至多 7 格的干燥坡点，跳过高差 8–10 格的开挖点")
                target = here
                break
            if target is None:
                target = here
        if depth == _MAX_SLOPE_STEPS:
            continue
        x, _, z = here
        candidates = [(x + dx, y + dy, z + dz) for dx, dz in _CARDINALS for dy in (-1, 0)
                      if (x + dx, y + dy, z + dz) not in parents]
        if not candidates:
            continue
        roofs = ((sx, sy + 2, sz) for sx, sy, sz in candidates)
        snapshot = _stance_snapshot(ex, candidates, extra=roofs)
        for step in candidates:
            if _step_clear(ex, here, step, snapshot):
                parents[step] = here
                heappush(pending, (step[1], depth + 1, step))
    route = []
    while target is not None and target != start:
        route.append(target)
        target = parents[target]
    return route[::-1]


def _start_covered_lava_from_slope(ex, state, status, start, anchor):
    if start[1] - anchor[1] <= _PREFERRED_TUNNEL_DROP or not _covered_lava_source(ex, anchor):
        return False
    scope, epoch, health = state.world_scope(), ex._preempt_epoch, status.get("health", 20)

    def guard(pose):
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent
                or state.get_active_escape() or pose.get("health", 20) < health or is_night_shelter_window(pose)
                or not safe_for_night_work(state, pose, clear_dist=8.0, min_hp=12.0)):
            raise Replan("下坡接近有顶岩浆时安全状态变化，交还避险")

    if not (route := _covered_lava_slope(ex, start, anchor)):
        return False
    yield from _move_down_bank(ex, state, start, route, guard=guard)
    card_hit("C-1131", "到达有顶岩浆下探限额内的干燥低坡")
    return True


def _fill_covered_lava(ex, state, status, start, sources, *, anchor=None):
    """An exposed scan hit can still be under solid rock at a surface-like Y."""
    if (status["dimension"] != "overworld" or state.safety_intent
            or not any(state.count(tool) for tool in STONE_OR_BETTER_PICKS)):
        return False
    if is_night_shelter_window(status):
        # A confirmed roof is a daylight-only approach, not evidence of an impassable pool.
        if any(start[1] - source[1] > _MAX_BANK_DROP and _covered_lava_source(ex, source)
               for source in chain(sources, (anchor,) if anchor is not None else ())):
            card_hit("C-1217", "抵达有顶岩浆后入夜，待天亮再查坡道，不冷却泉眼")
            raise EnvBlocked("已确认有顶岩浆源，等待天亮后沿干燥坡道接近",
                             missing_predicate="safe_landmark_travel", searched_volume="已观测岩浆源上方",
                             wake_on="day")
        return False
    if not safe_for_night_work(state, status, clear_dist=8.0, min_hp=12.0):
        return False
    covered = [source for source in sources if start[1] - source[1] > _MAX_BANK_DROP
               and lava_tunnel_range(start, source) and _covered_lava_source(ex, source)]
    covered.sort(key=lambda cell: eye_to_block_dist(status, cell))
    slope_source = covered[0] if covered else anchor
    if (slope_source is not None
            and (yield from _start_covered_lava_from_slope(ex, state, status, start, slope_source))):
        status = state.st
        start = block_cell(status["pos"])
        covered = [source for source in sources
                   if lava_tunnel_range(start, source) and _covered_lava_source(ex, source)]
        covered.sort(key=lambda cell: eye_to_block_dist(status, cell))
        if covered and covered[0] != slope_source:
            card_hit("C-1200", "下坡后按新站位复核源格，优先下探更近的岩浆源")
        if (slope_source not in sources and lava_tunnel_range(start, slope_source)
                and _covered_lava_source(ex, slope_source)):
            covered.append(slope_source)
    if not covered:
        # A surface waypoint locates the column, not the source's actual floor.
        # If the short slope/tunnel cannot reach it, use the bounded dry stairs.
        if (anchor is not None and anchor[1] >= SURFACE_LAVA_MIN_Y
                and _horizontal_steps(start, anchor) <= 6  # Surface waypoints offset up to 3 on each axis.
                and start[1] - anchor[1] > _MAX_BANK_DROP and not lava_tunnel_range(start, anchor)
                and _covered_lava_source(ex, anchor, record_cover=True)):
            return (yield from _fill_expedition(ex, state, only_source=anchor))
        return False
    card_hit("C-1131", "现场见到浅层有顶岩浆源，复用限额下探巷道而非地表取浆")
    return (yield from _fill_underground(ex, state, covered, covered_only=True))


def mine_lava_sources(ex, state, status, *, radius=5, limit=12):
    """Observe and record source blocks independently of whether we can work them."""
    start = block_cell(status["pos"])
    sources, scan = scan_bucket_sources(ex, state, radius=radius, limit=limit)
    if (not scan["ready"] or bare(scan["dimension"]) != "overworld" or not scan["origin"]
            or block_cell(scan["origin"]) != start):
        return []
    if any(pos[1] < SURFACE_LAVA_MIN_Y for pos in sources):
        card_hit("C-982", "地下静止岩浆登记进台账")
    return sources


def _observed_mine_source(ex, source):
    return observe_lava_source(ex, ex.state, source)


def _bank_terrain(ex, status, cells, *, force=False, max_age_s=None):
    """One section snapshot covering every ray a reach check can walk (C-1525).

    Per-cell ``/get_block`` was issued for each sightline sample; one §3.4.1
    snapshot answers the whole guard, growing the lane so face fallbacks stay inside.
    """
    here = block_cell(status["pos"])
    lane = {here}
    for cell in cells:
        lane.add(cell)
        lane.update(voxel_line_cells(eye_pos(status), block_center(cell)))
    grown = {(x + dx, y + dy, z + dz) for x, y, z in lane for dx, dy, dz in _NEIGHBOR_STEPS}
    terrain = section_mining_blocks(ex, grown, force=force, opaque=grown, need_props=True, max_age_s=max_age_s)
    if terrain:
        card_hit('C-1525', '岩浆岸边视线与站位复核改读一次区块段快照，不再逐格 /get_block')
    return terrain


def _bank_block(ex, terrain, cell, *, force=False):
    """Name from the shared snapshot; only a masked cell still needs its own read."""
    block = terrain.get(block_cell(cell))
    if block is not None and bare(block.get("name")) != OCCLUDED:
        return block
    return _observe(ex, cell, force=force)


def _mine_source_in_reach(ex, status, source, *, reach=_BUCKET_EYE_REACH, snapshot=None):
    terrain = snapshot if snapshot is not None else _bank_terrain(ex, status, (source,))
    return can_reach_block(ex, status, source, reach=reach, reject_waterlogged=True,
                           read_block=lambda pos: mining_block(ex, pos, snapshot=terrain))


def stationary_lava_footing(ex, status):
    """Validate the actual solid footing and body, not a second layer or a retreat."""
    if (not status.get("pos") or status.get("ready") is not True or status.get("alive") is False
            or status.get("on_ground") is not True or any(status.get(flag) for flag in
                ("in_lava", "in_water", "submerged", "on_fire", "in_vehicle"))):
        return False
    cell = block_cell(status["pos"])
    return _dry_stance(ex, cell, force=True)


def lava_at_stance_edge(ex, status, *, except_source=None):
    """Lava at foot/head height in an adjacent column can flow into the working cell."""
    x, y, z = block_cell(status["pos"])
    cells = [(x + dx, y + dy, z + dz) for dx, dz in _CARDINALS for dy in (0, 1)
             if (x + dx, y + dy, z + dz) != except_source]
    snapshot = section_mining_blocks(ex, cells, force=True, opaque=cells, need_props=False)
    return [p for p in cells if mining_name(ex, p, snapshot=snapshot) in ("lava", "flowing_lava")]


def _work_guard(ex, state, status):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    at, hp, hurt = block_cell(status["pos"]), max(8, status.get("health", 0)), state.last_hurt_at

    def valid(pose):
        return (state.world_scope() == scope and ex._preempt_epoch == epoch
                and pose.get("pos") and block_cell(pose["pos"]) == at
                and pose.get("on_ground") is True and pose.get("ready") is True
                and pose.get("alive") is not False and pose.get("health", 0) >= hp
                and state.last_hurt_at <= hurt and not state.safety_intent
                and not any(pose.get(k) for k in ("in_lava", "in_water", "submerged", "on_fire", "in_vehicle")))

    return valid


def _safe_bank_cut(ex, status, cell):
    terrain = _bank_terrain(ex, status, (cell,), force=True)
    block = _bank_block(ex, terrain, cell, force=True)
    if (bare(block.get("name")) not in _BANK_CUT or not block.get("diggable")
            or cell in mine_side_trip_seals(ex.state, status)
            or matches_fluid(block) or overlaps_player_aabb(status["pos"], cell)
            or not can_reach_block(ex, status, cell, reach=_BUCKET_EYE_REACH,
                                   read_block=lambda pos: mining_block(ex, pos, snapshot=terrain))):
        return False
    x, y, z = cell
    for p in ((x, y + 1, z), *((x + dx, y, z + dz) for dx, dz in _CARDINALS)):
        neighbor = _bank_block(ex, terrain, p, force=True)
        name = bare(neighbor.get("name"))
        if not name or name == OCCLUDED or matches_fluid(neighbor):
            return False
        if p[1] > y and (info := BLOCK_TABLE.get(name)) and info.falling:
            return False
    return True


def _dam_stock(state):
    return sum(state.count(p) for p in _DAM_BLOCKS)


def _restock_dam_blocks(ex, state, status, valid):
    if _dam_stock(state):
        return True
    pick = best_pickaxe(state)
    if not pick or not valid(status):
        return False
    rocks = ("netherrack",) if state.world_scope()[0] in ("the_nether", "nether") else ("stone", "deepslate")
    scan = scan_blocks(ex, state, rocks, radius=4, limit=32, verify=False)
    stance = block_cell(status["pos"])
    for row in scan["blocks"]:
        cell = tuple(row["pos"])
        pose = state.refresh_status(ex.client, max_age_s=0)
        if not valid(pose):
            return False
        if cell[1] < stance[1] or not _safe_bank_cut(ex, pose, cell):
            continue
        card_hit("C-1232", "手头没有挡流块，从干地先补圆石")
        receipt = ex.dig(list(cell), collect=True, tool=pick, stop_on=("hurt", "death"), retries=0)
        yield rec("dig", receipt, pos=list(cell), reason="lava_dam_stock")
        check_interrupted(receipt)
        state.refresh_inventory(ex.client)
        if _dam_stock(state) >= 16:
            return True
    return False


def _place_bank_block(ex, state, status, cell):
    if overlaps_player_aabb(status["pos"], cell) or not _mine_source_in_reach(ex, status, cell):
        return False
    state.refresh_inventory(ex.client)
    item = next((p for p in _DAM_BLOCKS if state.count(p)), None)
    if item is None:
        return False
    receipt = ex.place(item, list(cell), stop_on=("hurt", "death"), retries=0)
    yield rec("place", receipt, item=item, pos=list(cell))
    check_interrupted(receipt)
    return bare(_observe(ex, cell, force=True).get("name")) == item


def plug_lava_flows(ex, state, status, source, valid=None, *, landing=None):
    valid = valid or _work_guard(ex, state, status)
    if not valid(status) or not stationary_lava_footing(ex, status):
        return False
    incoming = set(lava_at_stance_edge(ex, status, except_source=source))
    landing_flows = (lava_at_stance_edge(ex, landing, except_source=source) if landing is not None else ())
    incoming.update(landing_flows)
    x, y, z = source
    rim = [(x + dx, y, z + dz) for dx, dz in _CARDINALS]
    sx, _, sz = block_cell(status["pos"])
    lane = voxel_line_cells(_foot_center((sx, y, sz)), _foot_center(source))
    rim.extend(p for p in lane if p != source)
    snapshot = section_mining_blocks(ex, rim, force=True, opaque=rim, need_props=False)
    cells = incoming | {p for p in rim if mining_name(ex, p, snapshot=snapshot) in ("lava", "flowing_lava")}
    # One section read answers every reach ray and footing probe below; it may reuse the
    # stance/rim samples above, so lava still gets its own fresh per-cell read in the loop.
    terrain = _bank_terrain(ex, status, (*cells, source), max_age_s=MINING_PROBE_MAX_AGE_S)
    flows = []
    for cell in sorted(cells):
        block = _observe(ex, cell, force=True)
        if bare(block.get("name")) not in ("lava", "flowing_lava"):
            continue
        level = str((block.get("properties") or {}).get("level", ""))
        if not level.isdecimal() or int(level) == 0:
            if cell in incoming:
                return False
            continue
        if not _mine_source_in_reach(ex, status, cell, snapshot=terrain):
            if cell in incoming:
                return False
            continue
        if not _dry_support(mining_block(ex, _stance_cells(cell)[0], snapshot=terrain)):
            return False
        flows.append(cell)
    if len(flows) > 2:
        return False
    if flows and not (yield from _restock_dam_blocks(ex, state, status, valid)):
        return False
    if _dam_stock(state) < len(flows):
        return False
    for cell in flows:
        status = state.refresh_status(ex.client, max_age_s=0)
        if not valid(status):
            return False
        block = _observe(ex, cell, force=True)
        if bare(block.get("name")) not in ("lava", "flowing_lava"):
            continue
        level = str((block.get("properties") or {}).get("level", ""))
        if not level.isdecimal() or int(level) == 0:
            return False
        if not (yield from _place_bank_block(ex, state, status, cell)):
            return False
        card_hit("C-1232", "堵住脚边或源格旁的流浆后复核")
        card_hit("C-1077", "就地用挡流块堵住流动岩浆")
        if cell in landing_flows:
            card_hit("C-1304", "进入新岸格前先用圆石挡住将流入站位的岩浆")
    return True


def build_lava_bank(ex, state, status, source, *, bucket=False):
    """Repair one adjacent tread while staying on the verified original floor."""
    here = block_cell(status["pos"])
    valid = _work_guard(ex, state, status)
    if (not valid(status) or not stationary_lava_footing(ex, status)
            or not safe_for_night_work(state, status, clear_dist=8.0, min_hp=8.0)):
        return False
    x, y, z = here
    reach = DIG_EYE_REACH if bucket else _BUCKET_EYE_REACH
    heights = (0, 1) if bucket else (0,)
    stands = sorted(((x + dx, y + dy, z + dz) for dx, dz in _CARDINALS for dy in heights),
                    key=lambda p: (_horizontal_steps(p, source), p[1]))
    for stand in stands:
        if (stand[::2] == source[::2] or _horizontal_steps(stand, source) >= _horizontal_steps(here, source)
                or eye_to_block_dist(_foot_center(stand), source) > reach):
            continue
        floor, *body = _stance_cells(stand)
        terrain = _bank_terrain(ex, status, (floor, source, stand, *body, (x, y + 2, z)),
                                max_age_s=MINING_PROBE_MAX_AGE_S)
        support = _bank_block(ex, terrain, floor)
        fill = bare(support.get("name")) in AIR - {"void_air"}
        side_brace = False
        if fill:
            below = _bank_block(ex, terrain, (floor[0], floor[1] - 1, floor[2]), force=True)
            if not _dry_support(below):
                # A level extension can attach to our current solid tread, not to
                # a liquid, an unloaded cell, or a block in the player's body.
                if not bucket or stand[1] != y or bare(below.get("name")) not in AIR - {"void_air"}:
                    continue
                side_brace = True
        elif not _dry_support(support):
            continue
        cuts = [p for p in reversed(body) if bare(_bank_block(ex, terrain, p, force=True).get("name")) not in AIR]
        target_pose = {**status, "pos": _foot_center(stand)}
        landing_flows = lava_at_stance_edge(ex, target_pose, except_source=source)
        if landing_flows and not bucket:
            continue
        if not (fill or cuts or landing_flows):
            continue
        pick = best_pickaxe(state)
        if (cuts and not pick
                or stand[1] > y and bare(_bank_block(ex, terrain, (x, y + 2, z), force=True).get("name")) not in AIR
                or not can_reach_block(ex, target_pose, source, reach=reach,
                                       read_block=lambda p: ({"name": "air"} if p in cuts
                                                             else mining_block(ex, p, snapshot=terrain)))):
            continue
        if fill and not (yield from _restock_dam_blocks(ex, state, status, valid)):
            return False
        if landing_flows and not (yield from plug_lava_flows(ex, state, status, source, valid, landing=target_pose)):
            continue
        for cell in cuts:
            status = state.refresh_status(ex.client, max_age_s=0)
            if not valid(status) or not _safe_bank_cut(ex, status, cell):
                return False
            receipt = ex.dig(list(cell), collect=False, tool=pick, stop_on=("hurt", "death"), retries=0)
            yield rec("dig", receipt, pos=list(cell), reason="lava_bank_clearance")
            check_interrupted(receipt)
            card_hit("C-1232", "从干地清出岩浆岸边两格净空")
        if fill:
            status = state.refresh_status(ex.client, max_age_s=0)
            if (not valid(status) or not (yield from _place_bank_block(ex, state, status, floor))):
                return False
            card_hit("C-1232", "从实底补齐一格坑的岩浆岸边承重")
            if side_brace:
                card_hit("C-1304", "从原干地侧挂圆石，给斜向装桶岸格补承重")
        status = state.refresh_status(ex.client, max_age_s=0)
        if (not valid(status) or not _step_clear(ex, here, stand, None, force=True)
                or lava_at_stance_edge(ex, target_pose, except_source=source)
                or (bucket and not _mine_source_in_reach(ex, target_pose, source, reach=reach))):
            return False
        arrived = yield from move_local(ex, state, _foot_center(stand), rng=0, max_distance=2,
                                        require_move=True, retries=0, stop_on=("hurt", "death"))
        if block_cell(arrived["pos"]) != stand or not stationary_lava_footing(ex, arrived):
            raise _blocked("safe_lava_access")
        if stand[1] > y:
            card_hit("C-1304", "踏上复核后的高一格岸位，由上方够到岩浆源")
        return True
    return False


def try_fill_mine_lava(ex, state, status, *, sources=None, reserve_for_water=False,
                      reach=_BUCKET_EYE_REACH, bucket_attempt=False, cool_depleted=False):
    """Fill in place from a visible source; do not require an escape lane."""
    if not state.count("bucket") or state.count("lava_bucket"):
        return
    if reserve_for_water and state.count("bucket") == 1 and not state.count("water_bucket"):
        card_hit("C-1084", "顺路遇岩浆时留最后一只空桶装水")
        return
    scope = state.world_scope()
    guard = _work_guard(ex, state, status)
    memo = memo_for(state)

    def valid(pose):
        return guard(pose) and stationary_lava_footing(ex, pose)

    if sources is None:
        sources = mine_lava_sources(ex, state, status)
    for source in sources:
        if (memo.lava_cooling(source, dimension=scope[0])
                or eye_to_block_dist(state.st, source) > reach):
            continue
        fresh = state.refresh_status(ex.client, max_age_s=0)
        if not valid(fresh):
            return
        distance = eye_to_block_dist(fresh, source)
        if distance > reach or not observe_lava_source(ex, state, source, cool_depleted=cool_depleted):
            continue
        if not safe_for_night_work(state, fresh, clear_dist=8.0, min_hp=8.0):
            checked = lava_work_threat_status(ex, state, fresh)
            if checked is fresh or not safe_for_night_work(state, checked, clear_dist=8.0, min_hp=8.0):
                return
            if bare(fresh["nearest_hostile"].get("name")) == "enderman":
                card_hit("C-1156", "实见可达岩浆源，排除未激怒末影人误报后放行装桶")
        if state.count("bucket") > 1 and empty_slot_count(state) == 0:
            yield from drop_junk_in_place(ex, state, target_slots=1)
            fresh = state.refresh_status(ex.client, max_age_s=0)
            if empty_slot_count(state) == 0 or not valid(fresh):
                return
        if not (yield from plug_lava_flows(ex, state, fresh, source, valid)):
            if not bucket_attempt:
                memo.record_lava_failure(source, dimension=scope[0])
            continue
        fresh = state.refresh_status(ex.client, max_age_s=0)
        if not valid(fresh):
            return
        if lava_at_stance_edge(ex, fresh, except_source=source):
            continue
        if not _mine_source_in_reach(ex, fresh, source, reach=reach):
            # C-1556: a level-0 source one block under a stone roof has no sightline
            # from the dry ledge; open that single cover block once, then re-check.
            if not (yield from open_covered_source(
                ex, state, fresh, source, reach=reach,
                protected=lambda cell: any(cell == seal for seal in mine_side_trip_seals(state, fresh)),
            )):
                if not bucket_attempt:
                    memo.record_lava_failure(source, dimension=scope[0])
                continue
            fresh = state.refresh_status(ex.client, max_age_s=0)
            if (not valid(fresh) or lava_at_stance_edge(ex, fresh, except_source=source)
                    or not _mine_source_in_reach(ex, fresh, source, reach=reach)):
                if not bucket_attempt:
                    memo.record_lava_failure(source, dimension=scope[0])
                continue
        remember_lava_stance(ex, state, fresh, source)
        if distance > _BUCKET_EYE_REACH:
            card_hit("C-1304", "新岸位通过 4.5 格眼距与体素视线复核后装桶")
        yield from _fill_source(ex, state, source, opportunistic=True)
        if not valid(state.refresh_status(ex.client, max_age_s=0)):
            raise Replan("就地装桶后站位或安全状态变化")
        if state.count("lava_bucket"):
            card_hit("C-1077", "实心脚底就地装到岩浆，不要求额外退路")
            return source


def _fill_underground_lava(ex, state, status, sources):
    if not mine_lava_worksite(ex, state, status):
        return False
    for source in nearby_mine_lava(state, status, sources):
        if memo_for(state).lava_cooling(source, dimension=status["dimension"]) or not _observed_mine_source(ex, source):
            continue
        approach = next(mine_lava_approaches(ex, status, source), None)
        if approach is None:
            continue
        _, route = approach
        status = yield from walk_mine_lava_route(ex, state, status, route)
        yield from try_fill_mine_lava(ex, state, status, sources=(source,), reach=DIG_EYE_REACH, bucket_attempt=True)
        if state.count("lava_bucket"):
            return True
    return False


def _fill_source(ex, state, source, *, opportunistic=False, expanded_approach=False):
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    lava_before, empty_before = state.count("lava_bucket"), state.count("bucket")
    if lava_before or not empty_before:
        return bool(lava_before)
    memo, scope = memo_for(state), state.world_scope()
    epoch = ex._preempt_epoch

    def reject(reason):
        if state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent:
            raise Replan("岩浆装桶期间世界或安全状态变化")
        memo.cool_lava_source(source, dimension=scope[0], cooldown_s=_ROUTE_COOLDOWN_S)
        card_hit("C-1616", f"仅冷却装桶失败格，继续寻找静止源：{reason}")
        return False

    if not observe_lava_source(ex, state, source):
        return reject("复读不是静止岩浆源")
    if expanded_approach:
        card_hit("C-152", "复核眼距、视线和退路后，从非直线两格或新高差站位装岩浆")
        card_hit("C-621", "从新增高差、缓阶或斜向干燥站位装岩浆")
    try:
        evidence = yield from use_item_on(ex, state, source, "bucket", stop_on=("hurt", "death"))
    except Replan as exc:
        code, detail = failure(exc)
        if code == "cannot_interact" and not (
            detail.get("interrupted_by") or detail.get("dimension_changed") or detail.get("cause")
        ):
            yield rec("interact", item="bucket", pos=list(source), error_code=code)
            return reject(code)
        raise
    check_interrupted(evidence["receipt"])
    if state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent:
        raise Replan("岩浆装桶期间世界或安全状态变化")
    if state.count("lava_bucket") <= lava_before or state.count("bucket") >= empty_before:
        observe_lava_source(ex, state, source)  # Discard stale source evidence if the liquid changed.
        return reject("逐格交互后未确认岩浆桶入包")
    # Inventory confirms a scoop even if the gateway's block-change snapshot lagged.
    memo.record_lava_success(source, dimension=scope[0])
    card_hit("C-1232", "装桶实收入包，登记岩浆处成功并扣除该源格")
    if opportunistic:
        card_hit("C-611", "采矿途中未离开当前承重站位，舀到静止岩浆源")
        if source[1] < SURFACE_LAVA_MIN_Y:
            card_hit("C-982", "地下从实心脚底站位装桶")
    yield rec("lava_bucket_evidence", inventory_confirmed=True,
              advancement_confirmed="story/lava_bucket" in completed_advancements(ex))
    return True


def _fill_repaired_bank(ex, state, status, sources):
    for source in sources[:4]:
        if ((yield from build_lava_bank(ex, state, status, source, bucket=True))
                and (yield from try_fill_mine_lava(ex, state, state.st, sources=(source,),
                                                  reach=DIG_EYE_REACH, bucket_attempt=True))):
            return True
        status = state.st
    return False


def _fill_memo_banks(ex, state, pools, *, local_only=False, surface_trip=False):
    memo = memo_for(state)
    dim = state.st["dimension"]
    for pool in islice(pools, 4):
        if pool.stance is None or not pool.sources:
            continue
        sources = sorted((p for p in pool.sources if not memo.lava_cooling(p, dimension=dim)),
                         key=lambda p: eye_to_block_dist(_foot_center(pool.stance), p))[:4]
        if not sources or not (yield from visit_lava_bank(ex, state, pool, sources[0], local_only=local_only)):
            continue
        if surface_trip:
            card_hit("C-1402", "沿已核验地表岩浆岸位抵达远池，原地复核装桶")
        if (yield from try_fill_mine_lava(ex, state, state.st, sources=sources, reach=DIG_EYE_REACH,
                                        bucket_attempt=True, cool_depleted=surface_trip)):
            card_hit("C-1232", "复用台账里的已验证站位装桶，跳过宽扫")
            return True
    return False


@register
class FillLavaBucket(Skill):
    name = "fill_lava_bucket"
    description = "从可触达的岩浆源装桶，就地用圆石堵流"
    goal = "acq:lava_bucket"
    verified = "live"

    @classmethod
    def blocked(cls, state, *, underground=None):
        if state.count("lava_bucket"):
            return ""
        status = state.st
        if not status.get("pos"):
            return ""
        if not state.count("bucket"):
            # C-1529: only the diamond layer may pour a spare water bucket or craft on the
            # spot; a surface dispatch keeps asking the planner to fund a bucket first.
            from .lava_opportunity import OPPORTUNITY_MAX_Y
            kit = (status["pos"][1] < OPPORTUNITY_MAX_Y
                   and (state.count("water_bucket") or state.count("iron_ingot") >= 3))
            if not kit:
                return "先制作一个空桶"
        night = is_night_shelter_window(status)
        dimension = status.get("dimension") or "overworld"
        if underground is None:
            # Dispatch has no terrain reader; run confirms whether the low stance has a roof.
            underground = is_underground(state) or (not night and dimension == "overworld" and status["pos"][1] < 40)
        if underground:
            memo = memo_for(state)
            entries = memo.query("lava_source", dimension=dimension, origin=status)
            if night and has_memo_lava_expedition(state, status):
                return ""
            # C-1529: a confirmed pool cell within one short tunnel is enough at night;
            # the old check only counted resource entries and a recorded shaft.
            from .lava_opportunity import OPPORTUNITY_MAX_Y, diamond_layer_lava_opportunity
            ledger_ready = (status["pos"][1] < OPPORTUNITY_MAX_Y
                            and diamond_layer_lava_opportunity(state, status) is not None)
            if ledger_ready:
                card_hit("C-1529", "夜间钻石层已有 24 格内台账源格，放行顺路装桶")
            if night and not (
                ledger_ready
                or any(_in_local_range(status, e.pos) for e in entries)
                or (any(e.pos[1] < SURFACE_LAVA_MIN_Y for e in entries)
                    and (memo.get_mine_shaft(dimension=dimension) or any(recorded_mine_waypoints(state))))
            ):
                card_hit("C-798", "夜间没有近场岩浆线索，派发前跳过远行取浆")
                return "夜间暂不远行寻访岩浆地标，待天亮后再取岩浆"
            return ""
        if not night:
            miss = _LOCAL_MISS.get(state)
            if (status.get("ready") is not True or miss is None or miss[0] != _scan_region(state, status)
                    or monotonic() - miss[1] >= _ROUTE_COOLDOWN_S):
                return ""
        memo = memo_for(state)
        anchors, surface_anchors = _lava_anchors(memo, dimension)
        if night:
            if not _night_lava_bank_ready(memo, status, anchors, surface_anchors):
                card_hit("C-798", "夜间没有近场岩浆线索，派发前跳过远行取浆")
                return "夜间暂不远行寻访岩浆地标，待天亮后再取岩浆"
        # 12-05 赛后：C-1616 起冷却中的源格不再出现在 lava_candidates 里；把已知岩浆地标一并算上，
        # 否则「地标全冷却 → 挂起等新岩浆」这道闸门在候选为空时永远不触发，调度会反复派注定失败的取浆
        elif ((leads := dict.fromkeys((*anchors, *memo.landmarks("surface_lava", dimension=dimension))))
              and all(memo.is_blocked(cell, dimension=dimension, category="landmark")
                      or memo.lava_cooling(cell, dimension=dimension) for cell in leads)
              and not any(entry.updated_at > miss[1] and math.dist(status["pos"], block_center(entry.pos)) <= _RADIUS
                          for entry in memo.query("lava_source", dimension=dimension))):
            card_hit("C-933", "近场复核未见可用岩浆且地标全冷却，派发前挂起")
            return "已知岩浆地标路线冷却中，等待发现新岩浆或换区块"
        return ""

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        return () if state.count("lava_bucket") else (("bucket", 1, "borrow"),)

    def run(self, ex, state):
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        if state.count("lava_bucket"):
            return
        if not state.count("bucket"):
            # C-1529: a spare water bucket can be poured out, or three ingots crafted here.
            from .lava_opportunity import ensure_opportunity_bucket
            if not (yield from ensure_opportunity_bucket(ex, state)):
                raise Replan("没有空桶：附近无法安全倒水，也没有工作台合桶")
        scope = state.world_scope(), state.connection_epoch
        yield from self._fill(ex, state)
        if state.count("lava_bucket") and (state.world_scope(), state.connection_epoch) == scope:
            st = state.refresh_status(ex.client, max_age_s=0)
            if not st.get("on_fire") and (state.world_scope(), state.connection_epoch) == scope:
                yield from retreat_from_lava(ex, state, st, reason="post_fill_lava", stop_on=("hurt", "death"))

    def _fill(self, ex, state):
        status = state.refresh_status(ex.client, max_age_s=0)
        if status.get("ready") is False:
            raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描岩浆源")
        if state.count("bucket") and (status.get("in_water") or status.get("submerged")):
            status = yield from _leave_water_for_lava(ex, state, status)
        elif state.count("bucket") and status.get("on_ground") is not True:
            unsafe_flags = ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle")
            if (not status.get("pos") or status.get("alive") is False or state.safety_intent
                    or any(status.get(flag) for flag in unsafe_flags)):
                raise Replan("先脱离液体或危险状态，再装岩浆")
            scope = state.world_scope(), state.connection_epoch, ex._preempt_epoch
            hp, hurt_at = state.hp, state.last_hurt_at
            x, y, z = block_cell(status["pos"])
            landings = ((x, y, z), (x, y - 1, z))
            terrain = _stance_snapshot(ex, landings, force=True)
            if not any(_dry_stance(ex, cell, force=True, snapshot=terrain) for cell in landings):
                # C-1561: a solid dry floor with at least one cell of lava gap is enough to land and scoop.
                landing = next((cell for cell in landings
                                if _dry_support(mining_block(ex, _stance_cells(cell)[0], snapshot=terrain))
                                and _lava_gap_clear(ex, status, cell)), None)
                if landing is None:
                    raise Replan("当前脚下承重和净空未确认，先退到干燥平台")
                card_hit("C-1561", "下方是实心干底且与岩浆隔一格，落地后直接装桶")
            status = settle_dry_landing(ex, state)
            if ((state.world_scope(), state.connection_epoch, ex._preempt_epoch) != scope
                    or state.safety_intent or state.hp < hp or state.last_hurt_at > hurt_at
                    or status.get("ready") is not True or status.get("alive") is False
                    or status.get("on_ground") is not True or any(status.get(flag) for flag in unsafe_flags)):
                raise Replan("先脱离液体或危险状态，再装岩浆")
            card_hit("C-1333", "装桶起步短等干燥落地后继续复核")
            card_hit("C-1308", "确认下方干燥实底后等到落地，继续装桶")
        underground = lava_underground(state, ex)
        if reason := self.blocked(state, underground=underground):
            if underground and (pause := _surface_lava_wait(state, status)) is not None:
                raise pause
            raise Replan(reason)
        memo = memo_for(state)
        dim = status["dimension"]
        start = block_cell(status["pos"]) if underground else _grounded_cell(ex, status)
        initial_pos = status["pos"]
        pools = memo.lava_pools(dimension=dim, origin=status)
        local_banks = pools
        if not underground:
            if any(p.stance is not None and p.sources and not _in_local_range(status, p.stance)
                   for p in islice(pools, 4)):
                card_hit("C-1341", "远距台账岸位延后，先检查近场岩浆")
            local_banks = (p for p in pools if p.stance is not None and _in_local_range(status, p.stance))
        if (yield from _fill_memo_banks(ex, state, local_banks, local_only=not underground)):
            return
        status = state.st
        underground = lava_underground(state, ex)
        entries = memo.lava_candidates(dimension=dim, origin=status, include_landmarks=underground)
        nearby = (source for source in entries if eye_to_block_dist(status, source) <= DIG_EYE_REACH)
        if (yield from try_fill_mine_lava(ex, state, status, sources=islice(nearby, 12), reach=DIG_EYE_REACH,
                                        bucket_attempt=True)):
            if underground:
                card_hit("C-152", "实读地下台账源格，确认干燥承重和视线后就地装桶，跳过宽扫")
            else:
                card_hit("C-1341", "地表就地复核台账岩浆源并装桶，未触发远行脱离")
            return
        # Preserve in-place scoops before leaving for a verified bank.
        if pools and dim == "overworld" and not underground and not is_night_shelter_window(state.st):
            banks = _surface_memo_banks(memo, state.st, dim)
            if banks:
                if (yield from _fill_memo_banks(ex, state, banks, local_only=False, surface_trip=True)):
                    return
                status = state.st
                underground = lava_underground(state, ex)
                entries = memo.lava_candidates(dimension=dim, origin=status, include_landmarks=underground)
        choice = None
        if not underground:
            status = state.st
            if status["pos"] != initial_pos:
                start = _grounded_cell(ex, status)
            choice, remembered = _remembered_approach(ex, state, status, start, entries)
            if choice is None and (yield from _fill_repaired_bank(ex, state, status, remembered)):
                card_hit("C-1341", "宽扫或远行前，从台账岩浆源修好近岸并装桶")
                return
        sources = ()
        while choice is None:
            sources, blocks, status, start = _scan_lava(ex, state)
            dimension = status["dimension"]
            if (yield from try_fill_mine_lava(ex, state, status, sources=sources, bucket_attempt=True)):
                return
            if (yield from _fill_repaired_bank(ex, state, status, sources)):
                return
            status = state.st
            start = block_cell(status["pos"])
            if underground or lava_underground(state, ex):
                yield from _fill_underground(ex, state, sources)
                return
            if (underground_lava_site(ex, state, status)
                    and (yield from _fill_underground_lava(ex, state, status, sources))):
                return
            sources = [cell for cell in sources if dimension != "overworld" or cell[1] >= SURFACE_LAVA_MIN_Y]
            status = state.st
            start = _grounded_cell(ex, status)
            choice = _choose_approach(ex, status, start, sources)
            if choice is None and (yield from try_fill_mine_lava(
                    ex, state, status, sources=sources, reach=DIG_EYE_REACH, bucket_attempt=True)):
                return
            anchor = None
            access_miss = False
            if choice is None:
                if (yield from _fill_covered_lava(ex, state, status, start, sources)):
                    return
                status = state.st
                travel_banks = (
                    p for p in memo.lava_pools(dimension=dimension, origin=status)
                    if p.stance is not None and (not _in_local_range(status, p.stance)
                                                or p.route and p.route_kind in ("mine", "stairs", "cave"))
                )
                if (yield from _fill_memo_banks(ex, state, travel_banks)):
                    return
                before = status["pos"]
                if (yield from _fill_underground(ex, state)):
                    return
                status = state.st
                if status["pos"] != before and lava_underground(state, ex):
                    underground = True
                    continue
                if (yield from _fill_expedition(ex, state)):
                    return
                if lava_underground(state, ex):
                    underground = True
                    continue
                status = state.st
                start = _grounded_cell(ex, status)
                anchor = yield from _rescan_landmark(ex, state, status, start, {tuple(b["pos"]) for b in blocks})
                if anchor is None and lava_underground(state, ex):
                    underground = True
                    continue
                if anchor is not None:
                    sources, blocks, status, start = _scan_lava(ex, state)
                    if status["dimension"] != dimension:
                        raise Replan("接近岩浆地标时维度变化，应重新搜索")
                    if lava_underground(state, ex):
                        yield from _fill_underground(ex, state, sources)
                        return
                    sources = [cell for cell in sources if dimension != "overworld" or cell[1] >= SURFACE_LAVA_MIN_Y]
                    choice = _choose_approach(ex, status, start, sources)
                    if choice is None:
                        if (yield from _fill_repaired_bank(ex, state, status, sources)):
                            return
                        status = state.st
                        start = _grounded_cell(ex, status)
                        if (yield from try_fill_mine_lava(
                                ex, state, status, sources=sources, reach=DIG_EYE_REACH, bucket_attempt=True)):
                            return
                        try:
                            if (yield from _fill_covered_lava(ex, state, status, start, sources, anchor=anchor)):
                                return
                        except LocalMoveMiss:
                            access_miss = True  # The verified slope became inaccessible.
                        except EnvBlocked as err:
                            if err.missing_predicate != "safe_lava_access":
                                raise
                            access_miss = True
            if choice is None:
                if anchor is not None:
                    _LOCAL_MISS[state] = (_scan_region(state, state.st), monotonic())
                    memo = memo_for(state)
                    memo.cool_lava_source(anchor, dimension=dimension, cooldown_s=_ROUTE_COOLDOWN_S)
                    card_hit("C-1304", "接近后未确认可工作岸位，只冷却本次地标格")
                raise _blocked("safe_lava_access" if access_miss or sources else "lava_source")
        tried = set()
        scope, epoch = state.world_scope(), ex._preempt_epoch
        rescanned = False
        for _ in range(4):
            source = choice[0]
            tried.add(source)
            try:
                miss = yield from self._fill_at_bank(ex, state, status, start, choice)
            except (LocalMoveMiss, NavRouteBlocked, LandmarkRouteBlocked):
                miss = "safe_lava_access"
            if miss is None:
                return
            if state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent:
                raise Replan("接近岩浆岸位期间世界或安全状态变化")
            dimension = status["dimension"]
            if miss == "safe_lava_access":
                memo.cool_lava_source(source, dimension=dimension, cooldown_s=_ROUTE_COOLDOWN_S)
                card_hit("C-1304", "岸位复核失败只冷却本次岩浆源格")
            status = state.st
            start = _grounded_cell(ex, status)
            if miss == "lava_source" and not rescanned:
                rescanned = True
                sources, _, status, start = _scan_lava(ex, state)
                card_hit("C-1616", "原源格失效后在当前岸位复扫其他静止源")
                if (yield from try_fill_mine_lava(ex, state, status, sources=sources,
                                                reach=DIG_EYE_REACH, bucket_attempt=True)):
                    return
            remaining = dict.fromkeys((*sources, *memo.lava_candidates(dimension=dimension, origin=status)))
            alternatives = (p for p in remaining if p not in tried and not memo.lava_cooling(p, dimension=dimension)
                            and (dimension != "overworld" or p[1] >= SURFACE_LAVA_MIN_Y)
                            and _in_local_range(status, p))
            choice = _choose_approach(ex, status, start, alternatives)
            if choice is None:
                break
            card_hit("C-1304", "到岸后首个源格失效，改试附近其他源格")
        raise _blocked(miss)

    def _fill_at_bank(self, ex, state, status, start, choice):
        dimension = status["dimension"]
        source, stance, route = choice
        if start[1] - source[1] > 2:
            card_hit("C-706", "源格低 3–4 格，采用已复核干燥退路的近场岸边站位")
        if route:
            yield from _move_down_bank(ex, state, start, route)
        elif stance != start:
            yield from _move_to_approach(ex, state, status, source, stance)
        status = state.refresh_status(ex.client, max_age_s=0)
        if status.get("dimension") != dimension or _grounded_cell(ex, status) != stance:
            raise Replan("未到达预先核对的岩浆装桶站位")
        if not safe_for_night_work(state, lava_work_threat_status(ex, state, status), clear_dist=8.0, min_hp=8.0):
            raise _blocked("safe_lava_access")
        # Fluid can change while moving even though the client generation did not advance.
        if not observe_lava_source(ex, state, source):
            return "lava_source"
        guard = _work_guard(ex, state, status)
        if not (yield from plug_lava_flows(ex, state, status, source, guard)):
            return "safe_lava_access"
        status = state.refresh_status(ex.client, max_age_s=0)
        if not guard(status) or not stationary_lava_footing(ex, status):
            raise Replan("挡流后站位或安全状态变化")
        if (lava_at_stance_edge(ex, status, except_source=source)
                or not _mine_source_in_reach(ex, status, source, reach=DIG_EYE_REACH)):
            return "safe_lava_access"
        remember_lava_stance(ex, state, state.st, source, route=route)
        sx, sy, sz = source
        x, y, z = stance
        expanded_approach = (start[1] != y or not 0 <= y - sy <= 1 or _horizontal_steps(stance, source) != 2
                             or (sx != x and sz != z))
        if eye_to_block_dist(state.st, source) > _BUCKET_EYE_REACH:
            card_hit("C-1304", "干燥岸位在 3.75 至 4.5 格间通过视线复核")
        if not (yield from _fill_source(ex, state, source, expanded_approach=expanded_approach)):
            return "lava_source"

    def verify_done(self, state, before_counts):
        return "" if state.count("lava_bucket") else "背包未确认岩浆桶"
