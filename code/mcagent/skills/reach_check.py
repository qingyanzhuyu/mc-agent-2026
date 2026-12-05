"""Bounded approach and local movement recovery for observed targets (API §4.1, §4.16)."""
from __future__ import annotations

import math
from itertools import chain, islice
from time import monotonic, sleep
from typing import Literal

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import nav, nav_control
from .action_cell_backoff import attempt_cell_action
from .base import failure, rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import is_protected_cell
from .escape import escape_water_to_shore
from .furnace_lease import has_active_furnace_lease
from .items import AIR, NAV_FAIL_CODES, PICKAXE_ORDER, bare, best_pickaxe, is_clear_space, pick_placeable, total_placeable
from .mining import CARDINALS, MineStepUnsafe, MiningToolUnavailable, mine_step, safe_mine_column
from .observations import fire_landing_blocked, observe_block
from .sightline import block_cell, can_reach_block, eye_to_block_dist, foot_center, sight_envelope
from .terrain_scan import OCCLUDED, WATERLOGGABLE_OR_SNOW_PROPS, section_block, section_names, terrain_block, terrain_blocks
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_ROUTE_ERRORS = frozenset(NAV_FAIL_CODES) | {"timeout", "read_timeout", "target_solid", "target_unloaded"}
_EDIT_ERRORS = _ROUTE_ERRORS | {"protected_region", "dig_unconfirmed", "out_of_reach", "no_support", "place_failed",
                                 "blocked_by_self", "missing_item", "inventory_full"}
_OPEN = AIR - {"void_air"}
_FILL = {"dirt", "grass_block", "stone", "cobblestone", "andesite", "diorite", "granite", "tuff"}
_STOP = ("hurt", "death")
_STEP_RANGE = 3.05
_CLIMB_APPROACH_RANGE = 6.5
_CLIMB_RANGE = 7.5
DIRECT_SEGMENT_RETRY_RANGE = 16.0
_MANGROVE_ROOTS = frozenset({"mangrove_roots", "muddy_mangrove_roots"})
_WOOD_STANCE_SUPPORT = nav._HOP_SUPPORT | _MANGROVE_ROOTS
_WOOD_STANCE_OFFSETS = tuple((dx, dz) for dx in range(-2, 3) for dz in range(-2, 3) if dx or dz)


def within_dry_segment_retry(st, dest):
    """Cheap grounded, dry starting pose and three-dimensional range check."""
    origin = st.get("pos")
    return (st.get("on_ground") is True and not nav._wet(st) and origin is not None
            and abs(dest[1] - origin[1]) <= 6 and math.dist(origin, dest) <= DIRECT_SEGMENT_RETRY_RANGE)


def _dry_retry_corridor(ex, state, st, dest):
    if not hasattr(ex.client, "find_blocks"):
        return False
    from ..loop.wood_migration import Waterline

    dim = str(st.get("dimension") or "overworld")
    return Waterline(ex, state, dim, radius=math.ceil(DIRECT_SEGMENT_RETRY_RANGE) + 1).toward(st["pos"], dest) is None


def allow_near_dry_segment_retry(ex, state, st, dest):
    """Opt in only from dry ground and without observed open water between the endpoints."""
    return within_dry_segment_retry(st, dest) and _dry_retry_corridor(ex, state, st, dest)


def reach_hint(state, target, *, target_block=None, known_stairs=None) -> Literal["ok", "too_high", "too_low", "wet"]:
    """Cheap target-foot-cell hint. Callers may pass the block they already observed."""
    if nav._wet(state.st):
        return "wet"
    origin = state.st.get("pos")
    if target_block is None:
        dim = str(state.st.get("dimension") or "overworld")
        target_block = voxel_cache_for(state).peek_block(block_cell(target), dimension=dim)
    if nav._wet_block(target_block):
        return "wet"
    dy = block_cell(target)[1] - block_cell(origin)[1] if origin else 0
    if dy > 2 and not (known_stair_route(state, target) if known_stairs is None else known_stairs):
        return "too_high"
    return "too_low" if dy < -3 else "ok"


def _horizontal(pos, dest):
    return math.hypot(dest[0] - pos[0], dest[2] - pos[2])


def _fits(pos, dest, rng):
    if rng < 1:
        return block_cell(pos) == block_cell(dest) and math.dist(pos, dest) <= max(0.16, rng)
    return math.dist(pos, dest) <= rng or math.dist(block_cell(pos), block_cell(dest)) <= rng


def _read_receipts(state, ex, cells):
    """Dig eligibility and post-action evidence require real per-block receipts."""
    return terrain_blocks(
        ex.client, cells, names={}, reason="逐格核验破障回执",
        cache=voxel_cache_for(state), dimension=str(state.st.get("dimension") or "overworld"), force=True,
    )


def log_base_stance(ex, state, log, *, protected):
    """Find safe footing with a cuttable view of the observed trunk or its lower base."""
    x, y, z = target = block_cell(log)
    dim = str(state.st.get("dimension") or "overworld")
    cur = state.pos
    reason = "批量核验木材目标旁的站位和承重"
    cache = voxel_cache_for(state)
    column = [(x, y - drop, z) for drop in range(7)]
    blocks = terrain_blocks(ex.client, column, dimension=dim, cache=cache, reason="批量核验目标下方的树干列")
    name = bare(blocks[target].get("name"))
    if not name:
        return None
    if not nav.is_resource_wood(name):
        # move_or_fallback also uses this for generic solid targets.
        candidates = [(x + dx, y + dy, z + dz) for dy in (0, -1, -2, 1, -3)
                      for dx, dz in CARDINALS if not protected((x + dx, y + dy, z + dz))]
        candidates.sort(key=lambda c: (abs(y - c[1]) > 2, abs(c[1] - cur[1]) > 2, math.dist(cur, foot_center(c))))
        return nav._stand_waypoint(ex, state, dim, candidates, reason=reason)

    base = target
    for cell in column[1:]:
        if not bare(blocks[cell].get("name")).endswith("_log") or protected(cell):
            break
        base = cell
    base_y = base[1]
    targets = (target, base) if base != target else (target,)
    # Below the first two layers, keep probing two more for mud or dry root tops
    # under a mangrove arch. The cut target remains the log, never a root.
    reachable = {}
    for dy in (0, -1, -2, -3, -4, 1):
        for dx, dz in _WOOD_STANCE_OFFSETS:
            cell = (x + dx, base_y + dy, z + dz)
            stance = foot_center(cell)
            cuts = tuple(cut for cut in targets if eye_to_block_dist(stance, cut) <= FAST_DIG_REACH)
            if cuts and not protected(cell):
                reachable[cell] = cuts
    candidates = sorted(reachable, key=lambda c: (
        max(abs(x - c[0]), abs(z - c[2])) == 2, abs(base_y - c[1]) > 2, math.dist(cur, foot_center(c)),
    ))
    names = nav._stance_sections(ex, dim, candidates, reason=reason)
    while candidates:
        stance = nav._stand_waypoint(ex, state, dim, candidates, support=_WOOD_STANCE_SUPPORT,
                                     names=names, reason=reason)
        if stance is None:
            return None
        cell = block_cell(stance)
        for cut in reachable[cell]:
            missing = [p for p in sight_envelope(stance, cut) if p not in blocks]
            blocks.update(terrain_blocks(ex.client, missing, dimension=dim, cache=cache,
                                         reason="批量核验站位到原木的视线"))
            if can_reach_block(ex, stance, cut, reach=FAST_DIG_REACH, passable=_OPEN, cache=blocks):
                if cut != target or not -3 <= cell[1] - y <= 1:
                    card_hit("C-533", "下探原木基部或更低站位后确认可砍")
                if abs(x - cell[0]) + abs(z - cell[2]) > 1:
                    card_hit("C-533", "扩展至斜向或第二圈后确认可砍站位")
                floor = terrain_block(ex.client, (cell[0], cell[1] - 1, cell[2]), dimension=dim, cache=cache,
                                      names=names, reason=reason, opaque=False)
                if bare(floor.get("name")) in _MANGROVE_ROOTS:
                    card_hit("C-533", "确认干燥红树林根顶可站且能砍到原木")
                return stance
        candidates = candidates[candidates.index(cell) + 1:]
    return None


def known_stair_route(state, target):
    """A contiguous recorded staircase must reach the target or a nearby stance."""
    from .mine_return import recorded_mine_waypoints

    start, end = block_cell(state.pos), block_cell(target)
    near = False
    for trail in recorded_mine_waypoints(state):
        cells = list(map(block_cell, trail))
        try:
            i = cells.index(start)
        except ValueError:
            continue
        if start == end:
            return True
        for step in (-1, 1):
            previous = start
            for j in range(i + step, -1 if step < 0 else len(cells), step):
                x, y, z = cells[j]
                if abs(y - previous[1]) > 1 or abs(x - previous[0]) + abs(z - previous[2]) != 1:
                    break
                if cells[j] == end:
                    return True
                near |= abs(x - end[0]) + abs(y - end[1]) + abs(z - end[2]) <= 2
                previous = cells[j]
    if near:
        card_hit("C-409", "目标两格内接入已记录的连续矿梯")
    return near


def _protected(state, cell):
    dim = str(state.st.get("dimension") or "overworld")
    memo = memo_for(state)
    spawn = memo.get_spawn(dimension=dim)
    return (is_protected_cell(cell) or has_active_furnace_lease(state, cell)
            or (spawn is not None and max(abs(cell[0] - spawn[0]), abs(cell[2] - spawn[2])) <= 16)
            or memo.is_near_void_edge(cell, dimension=dim, margin=2.0))


def _checked(result):
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("接近目标时动作被打断或切换维度")
    return result


def _reported_failure(exc, codes):
    code, extra = failure(exc)
    watchdog = code == "stalled" and "stalled_early" in str(exc)
    if ("抢占" in str(exc) or extra.get("dimension_changed")
            or any(extra.get(k) not in ((None, "stop") if watchdog else (None,)) for k in ("cause", "interrupted_by"))):
        raise exc
    if code in codes or isinstance(exc, (nav.NavRouteBlocked, MineStepUnsafe, MiningToolUnavailable)):
        return exc
    raise exc


def _soft_obstacle_name(name):
    return name.endswith("_leaves") or name in ("vine", "cobweb", "snow")


def _dry_soft_obstacle(block):
    return (_soft_obstacle_name(bare(block.get("name"))) and block.get("diggable") is not False
            and not nav._wet_block(block))


def _dry_leaf(block):
    return bare(block.get("name")).endswith("_leaves") and _dry_soft_obstacle(block)


def _safe_soft_roof(block):
    name = bare(block.get("name"))
    return name and name not in (OCCLUDED, "void_air") and not nav._wet_block(block) and name not in nav._UNSAFE_ROOF_BLOCKS


def _soft_step(ex, state, landing, check, allow_edits, *, unstick=True, arrived=None, leaf_cells=None):
    if not nav_control.available(ex) or not landing:
        return False
    if (yield from nav_control.control_step_to(ex, state, landing, max_steps=2)):
        return True
    st = check()
    if st.get("on_ground") is not True or nav._wet(st) or (arrived is not None and arrived(st)):
        return False
    x, y, z = block_cell(st["pos"])
    tx, ty, tz = block_cell(landing)
    if allow_edits and abs(tx - x) + abs(tz - z) == 1 and ty in (y, y + 1):
        origin = (x, y, z)
        leaf_only = leaf_cells is not None
        if leaf_only and ty != y:
            return False
        edits = leaf_cells if leaf_only else ((tx, ty + 1, tz), (tx, ty, tz), (x, y + 2, z))
        dim = str(st.get("dimension") or "overworld")
        reason = "短步破障前扫描候选软障及顶板"
        names = None
        for i, cell in enumerate(edits):
            if _protected(state, cell):
                if leaf_only:
                    return False
                continue
            if block_cell(st["pos"]) != origin or st.get("on_ground") is not True or nav._wet(st):
                return False
            cx, cy, cz = cell
            roof_cell = (cx, cy + 1, cz)
            if names is None:
                names = section_names(ex.client, (p for a, b, c in edits[i:] for p in ((a, b, c), (a, b + 1, c))),
                                      reason=reason, dimension=dim, force=True)
            if not leaf_only and (name := names.get(cell)) and name != OCCLUDED and not _soft_obstacle_name(name):
                continue
            roof = terrain_block(ex.client, roof_cell, names=names, need_props=True, opaque=False,
                                 force=True, dimension=dim, reason=reason)
            if not _safe_soft_roof(roof):
                if leaf_only:
                    return False
                continue
            b = observe_block(ex, cell, force=True)
            if leaf_only and bare(b.get("name")) in _OPEN and not nav._wet_block(b):
                continue  # Another actor already cleared it; do not edit the replacement.
            if not (_dry_leaf(b) if leaf_only else _dry_soft_obstacle(b)) or not can_reach_block(ex, st, cell, reach=4.2):
                if leaf_only:
                    return False
                continue
            if leaf_only:
                card_hit("C-457", "短控无可走候选，清除已核验的平地邻格树叶")
            result = ex.dig(list(cell), collect=False, retries=0, stop_on=_STOP)
            yield rec("dig", result, pos=list(cell), reason="reach_soft_step")
            _checked(result)
            names = None
            st = check()
        if (yield from nav_control.control_step_to(ex, state, landing, max_steps=2)):
            return True
        st = check()
        if st.get("on_ground") is not True or nav._wet(st) or (arrived is not None and arrived(st)):
            return False
    if unstick:
        yield from nav_control.control_unstick(ex, state, landing)
    return False


def _cardinal_neighbor(a, b):
    return abs(a[0] - b[0]) + abs(a[2] - b[2]) == 1


def _step_waypoints(ex, state, dim, candidates, sides):
    reason = "短步兜底批量核验沿目标走廊和可进步侧格的落点"
    names = None
    for side_step, pending in ((False, candidates), (True, sides)):
        while pending:
            if names is None:
                cells = pending if side_step else chain(pending, sides)
                names = nav._stance_sections(ex, dim, cells, reason=reason)
            waypoint = nav._stand_waypoint(ex, state, dim, pending, names=names, reason=reason)
            if waypoint is None:
                break
            yield waypoint, side_step
            names = None  # The caller tried a control step before asking for another landing.
            pending = pending[pending.index(block_cell(waypoint)) + 1:]


def _leaf_waypoint(ex, state, dim, origin, candidates, sides):
    for group in (candidates, sides):
        for cell in group:
            if (cell[1] != origin[1] or not _cardinal_neighbor(origin, cell)
                    or nav.is_hop_cluster_blocked(state, cell, dimension=dim)
                    or fire_landing_blocked(ex, state, cell, dim)):
                continue
            feet, head, floor = nav._hop_stance(cell)
            blocks = _read_receipts(state, ex, (feet, head, floor))
            leaves = tuple(p for p in (head, feet) if _dry_leaf(blocks[p]))
            if not leaves or any(_protected(state, p) for p in leaves):
                continue
            # Qualify the landing only when removing these leaves restores a dry stance.
            for p in leaves:
                blocks[p] = {"name": "air"}
            if (nav._dry_stance(blocks, cell) and bare(blocks[head].get("name")) in _OPEN
                    and bare(blocks[feet].get("name")) in nav_control._WALK_CLEAR):
                return foot_center(cell), leaves
    return None, ()


def _step_approach(ex, state, goal, check, allow_edits, *, arrived, deadline):
    if not nav_control.available(ex):
        return
    target = block_cell(goal)
    for hop in range(4):
        st = check()
        remaining = deadline - monotonic()
        if remaining <= 0:
            return
        if hop == 0 and st.get("on_ground") is False and not nav._wet(st):
            sleep(min(0.25, remaining))
            st = check()
            if st.get("on_ground") is True and not nav._wet(st) and monotonic() < deadline:
                card_hit("C-457", "短控进场离地，单次短等后确认已干燥落地")
        if monotonic() >= deadline or st.get("on_ground") is not True or nav._wet(st) or arrived(st):
            return
        pos = st["pos"]
        origin = x, y, z = block_cell(pos)
        far = _horizontal(pos, goal) > _STEP_RANGE
        non_cardinal = y != target[1] and not _cardinal_neighbor(origin, target)
        if not (far or non_cardinal):
            if hop:
                yield from nav_control.control_step_to(ex, state, goal, max_steps=2)
            else:
                yield from _soft_step(ex, state, goal, check, allow_edits, arrived=arrived)
            return

        dim = str(st.get("dimension") or "overworld")
        center = foot_center(origin)
        candidates = nav._corridor_waypoints(center, goal, 2.5, grade=(-1, 1))
        candidates = [c for c in candidates if c != origin and (c[1] == y or _cardinal_neighbor(origin, c))
                      and abs(c[1] - target[1]) <= 1 and _horizontal(pos, foot_center(c)) <= _STEP_RANGE]
        candidates.sort(key=lambda c: not _cardinal_neighbor(origin, c))
        sides = []
        if y == target[1]:
            sides = [(x + dx, y, z + dz) for dx, dz in CARDINALS]
            distance = math.dist(center, goal)
            sides = [c for c in sides if c not in candidates and math.dist(foot_center(c), goal) < distance]
            sides.sort(key=lambda c: math.dist(foot_center(c), goal))

        waypoints = _step_waypoints(ex, state, dim, candidates, sides)
        for attempt, (waypoint, side_step) in enumerate(islice(waypoints, 3)):
            if monotonic() >= deadline:
                return
            if attempt:
                card_hit("C-457", "短控首个落点未走通，改试下一已验干燥落点")
            elif far and not hop and not side_step:
                card_hit("C-405", "近水平寻路失败且目标超出短控范围，先短控到已确认的近格")
            if side_step:
                card_hit("C-422", "平地走廊无可用短控路径，改走朝向目标的可站四邻格")
            elif non_cardinal or hop or waypoint[1] != y:
                card_hit("C-422", "短控先走已确认的中间格，落地后重算下一步")
            if (yield from nav_control.control_step_to(ex, state, waypoint, max_steps=2)):
                break
            st = check()
            if st.get("on_ground") is not True or nav._wet(st) or arrived(st):
                return
            if block_cell(st["pos"]) != origin:
                break  # A partial move changed the origin; replan from the observed footing.
        else:
            if not allow_edits or monotonic() >= deadline:
                return
            landing, leaves = _leaf_waypoint(ex, state, dim, origin, candidates, sides)
            if landing is None or monotonic() >= deadline:
                return
            if not (yield from _soft_step(ex, state, landing, check, allow_edits=True, unstick=False,
                                          arrived=arrived, leaf_cells=leaves)):
                return


def _collect_fill(ex, state, check, deadline, *, max_cuts):
    """Take only reachable, dry side blocks; don't dig support, overhead or a protected cell."""
    origin = x, y, z = block_cell(state.pos)
    cells = [(x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in (1, 0)]
    cells = [cell for cell in cells if not _protected(state, cell)]
    dim = str(state.st.get("dimension") or "overworld")
    reason = "采踏步材料前扫描侧格、顶板及天然踏面"
    names = None
    geometry = {}
    natural_treads = None

    def surroundings(cell):
        cx, cy, cz = cell
        return ((cx, cy + 1, cz), (cx, cy + 2, cz), *((cx + dx, cy, cz + dz) for dx, dz in CARDINALS))

    def read_geometry(cells):
        geometry.update(terrain_blocks(
            ex.client, (p for p in cells if p not in geometry), names=names, force=True,
            need_props=True, opaque=False, dimension=dim, reason=reason,
        ))

    def candidate(cell, i):
        nonlocal names, geometry, natural_treads
        if names is None:
            volume = [p for c in cells[i:] for p in (c, *surroundings(c))]
            names = section_names(ex.client, volume, dimension=dim, force=True, reason=reason)
            geometry = {} if names else _read_receipts(state, ex, volume)
        if natural_treads is None:
            # Protect the natural steps that existed before this pass, not ledges
            # exposed by its own first cut. Recheck hazards and dig eligibility below.
            floors = [c for c in cells[i:] if c[1] == y and names.get(c) in (_FILL | {None, OCCLUDED})]
            read_geometry((a, b + h, c) for a, b, c in floors for h in (0, 1, 2))
            natural_treads = {c for c in floors if nav._dry_stance(geometry, (c[0], y + 1, c[2]))}
        if cell in natural_treads:
            return ""
        if (name := names.get(cell)) and name != OCCLUDED and name not in _FILL:
            return ""
        # A block may also have been read as a neighbor; only exact receipts
        # establish diggability, even when its section name cannot have states.
        b = _read_receipts(state, ex, (cell,))[cell] if names else geometry[cell]
        name = bare(b.get("name"))
        if name not in _FILL or b.get("diggable") is False or nav._wet_block(b):
            return ""
        roof, _, *sides = surroundings(cell)
        read_geometry((roof, *sides))
        geometry[cell] = b
        if any(not bare(geometry[p].get("name")) or nav._wet_block(geometry[p])
               or bare(geometry[p].get("name")) in ("lava", "flowing_lava") for p in sides):
            return ""
        roof_name = bare(geometry[roof].get("name"))
        return name if roof_name and roof_name not in nav._UNSAFE_ROOF_BLOCKS else ""

    picks = best_pickaxe(state)
    cuts = 0
    for i, cell in enumerate(cells):
        st = check()
        if (cuts >= max_cuts or total_placeable(state) >= 4 or monotonic() >= deadline
                or block_cell(st["pos"]) != origin):
            break
        name = candidate(cell, i)
        if (not name or (name not in ("dirt", "grass_block") and not picks)
                or not can_reach_block(ex, st, cell, reach=4.2)
                or st.get("on_ground") is not True or nav._wet(st)):
            continue
        picks = best_pickaxe(state)
        if name not in ("dirt", "grass_block") and not picks:
            continue
        if name not in ("dirt", "grass_block") and bare((st.get("held") or {}).get("name")) != picks:
            result = ex.equip(picks, stop_on=_STOP)
            yield rec("equip", result, item=picks)
            _checked(result)
            names = None
            st = check()
            if block_cell(st["pos"]) != origin or not can_reach_block(ex, st, cell, reach=4.2):
                break
            if candidate(cell, i) != name:
                continue
        result = ex.dig(list(cell), collect=True, retries=0, stop_on=_STOP)
        cuts += 1
        names = None
        yield rec("dig", result, pos=list(cell), reason="reach_fill_material")
        _checked(result)
        state.refresh_inventory(ex.client)
    return cuts


def _clear_climb_obstacles(ex, state, obstacles, origin, check, deadline):
    for cell, roof in obstacles:
        st = check()
        if (monotonic() >= deadline or block_cell(st["pos"]) != origin
                or st.get("on_ground") is not True or nav._wet(st)):
            return False
        dim = str(st.get("dimension") or "overworld")
        reason = "登阶破障前重读障碍及顶板，才允许下一次挖掘"
        names = section_names(ex.client, (cell, roof), force=True, dimension=dim, reason=reason)
        if names:
            # An empty cell can be skipped; an actual edit still requires a diggable receipt.
            b = section_block(names, cell, need_props=True, opaque=False)
            if not b or bare(b.get("name")) not in _OPEN:
                b = _read_receipts(state, ex, (cell,))[cell]
        else:
            blocks = _read_receipts(state, ex, (cell, roof))
            b = blocks[cell]
        if bare(b.get("name")) in _OPEN and not nav._wet_block(b):
            continue  # An earlier cut may already have removed the cover.
        roof_block = (terrain_block(ex.client, roof, names=names, force=True, need_props=True,
                                    opaque=False, dimension=dim, reason=reason) if names else blocks[roof])
        if (_protected(state, cell) or not _dry_soft_obstacle(b) or not _safe_soft_roof(roof_block)
                or not can_reach_block(ex, st, cell, reach=4.2)):
            return False
        card_hit("C-423", "登阶前清除已核验的干燥软障")
        result = ex.dig(list(cell), collect=False, retries=0, stop_on=_STOP)
        yield rec("dig", result, pos=list(cell), reason="reach_climb_obstacle")
        _checked(result)
    return True


def _climb_steps(ex, state, origin, dest, directions, *, allow_edits, placed, dimension):
    x, y, z = origin
    floor = (x, y - 1, z)
    takeoff_head = (x, y + 2, z)
    origin_dist = math.dist(foot_center(origin), dest)
    candidates = []
    for dx, dz in directions:
        tread = (x + dx, y, z + dz)
        land = (tread[0], y + 1, tread[2])
        distance = math.dist(foot_center(land), dest)
        if distance >= origin_dist:  # Never build away from the approach corridor.
            continue
        lower = (tread[0], y - 1, tread[2])
        head = (tread[0], y + 2, tread[2])
        candidates.append(((dx, dz), distance, tread, lower, land, head))
    reason = "登阶前批量观察相邻踏面、头格与上方顶板"
    section = section_names(
        ex.client, (c for _, _, tread, lower, land, head in candidates
                    for c in (tread, lower, land, head, floor, takeoff_head, (head[0], head[1] + 1, head[2]))),
        reason=reason, dimension=dimension, force=True,
    )
    blocks = {}
    reread = set()
    cache = voxel_cache_for(state)

    def read(cells):
        blocks.update(terrain_blocks(
            ex.client, (c for c in cells if c not in blocks), names=section, cache=cache,
            dimension=dimension, reason=reason, force=True, need_props=True, opaque=False,
        ))

    steps = []
    for direction, distance, tread, lower, land, head in candidates:
        cells = (tread, lower, land, head, floor, takeoff_head)
        read(cells)
        names = {c: bare(blocks[c].get("name")) for c in cells}
        if any(nav._wet_block(blocks[c]) for c in cells) or not nav_control._full(names[floor]):
            continue
        obstacles = tuple((p, (p[0], p[1] + 1, p[2])) for p in (takeoff_head, land, head) if names[p] not in _OPEN)
        if obstacles:
            if not allow_edits or any(not _soft_obstacle_name(names[p]) for p, _ in obstacles):
                continue
            exact = [p for p, _ in obstacles if p not in reread and section_block(section, p, need_props=True, opaque=False)]
            blocks.update(_read_receipts(state, ex, exact))
            reread.update(exact)
            if any(not _dry_soft_obstacle(blocks[p]) or _protected(state, p) for p, _ in obstacles):
                continue
            read(roof for _, roof in obstacles)
            if any(not _safe_soft_roof(blocks[roof]) for _, roof in obstacles):
                continue
        if nav_control._full(names[tread]):
            fill = ()
        elif names[tread] in _OPEN and nav_control._full(names[lower]):
            fill = (tread,)
        elif names[tread] in _OPEN and names[lower] in _OPEN:
            # Anchor one cell sideways into the existing takeoff's floor.
            fill = (lower, tread)
        else:
            continue
        if fill and (not allow_edits or placed + len(fill) > 6 or any(_protected(state, p) for p in fill)):
            continue
        steps.append((len(fill), distance, direction, fill, obstacles))
    return steps


def _ascending(ex, state, dest, arrived, check, allow_edits, deadline, *, st):
    if not nav_control.available(ex):
        return False
    placed = 0
    cuts_left = 4
    climbed = flat_steps = 0
    visited = set()
    dest_y = block_cell(dest)[1]
    while True:
        if monotonic() >= deadline or st.get("on_ground") is not True or nav._wet(st):
            break
        origin = x, y, z = block_cell(st["pos"])
        if arrived(st):
            return True
        if y >= dest_y:
            if y == dest_y:
                horizontal = _horizontal(st["pos"], dest)
                if horizontal <= _STEP_RANGE:
                    card_hit("C-423", "已爬到目标高度，补一次水平短步")
                    yield from _soft_step(ex, state, dest, check, allow_edits, unstick=False, arrived=arrived)
                elif horizontal <= _CLIMB_APPROACH_RANGE:
                    card_hit("C-440", "到达目标高度但超出单次短控距离，限时续走")
                    yield from _step_approach(ex, state, dest, check, allow_edits, arrived=arrived,
                                              deadline=min(deadline, monotonic() + 4.0))
            break
        if climbed == 6:
            break
        visited.add(origin)
        dim = str(st.get("dimension") or "overworld")
        steps = _climb_steps(ex, state, origin, dest, CARDINALS, allow_edits=allow_edits, placed=placed, dimension=dim)
        steps.sort()
        moved = False
        plans = {step[2]: step for step in steps}
        stale = False
        for i, (_, _, direction, _, _) in enumerate(steps):
            if stale:
                refreshed = _climb_steps(
                    ex, state, origin, dest, (step[2] for step in steps[i:]),
                    allow_edits=allow_edits, placed=placed, dimension=dim,
                )
                plans = {step[2]: step for step in refreshed}
                stale = False
            if direction not in plans:
                continue
            _, _, _, fill, obstacles = plans[direction]
            if obstacles:
                stale = True
                if not (yield from _clear_climb_obstacles(ex, state, obstacles, origin, check, deadline)):
                    continue
            if fill:
                state.refresh_inventory(ex.client)
                if total_placeable(state) < len(fill) and cuts_left:
                    stale = True
                    cuts_left -= (yield from _collect_fill(ex, state, check, deadline, max_cuts=cuts_left))
                if total_placeable(state) < len(fill):
                    continue
                for p in fill:
                    st = check()
                    b = terrain_block(ex.client, p, force=True, dimension=dim, need_props=True,
                                      reason="放置登阶踏步前重新核实该格为空气")
                    if (monotonic() >= deadline or block_cell(st["pos"]) != origin or nav._wet(st)
                            or st.get("on_ground") is not True or _protected(state, p) or nav._wet_block(b)
                            or bare(b.get("name")) not in _OPEN or nav.overlaps_player_aabb(st["pos"], p)
                            or eye_to_block_dist(st, p) > nav.PLACE_REACH):
                        return False
                    item = pick_placeable(state)
                    result = ex.place(item, list(p), stop_on=_STOP)
                    placed += 1
                    card_hit("C-381", "高差路线放置有支撑的非重力踏步")
                    yield rec("place", result, item=item, pos=list(p), reason="reach_tread")
                    _checked(result)
                    state.refresh_inventory(ex.client)
            if monotonic() >= deadline:
                return False
            st = check()
            if block_cell(st["pos"]) != origin or st.get("on_ground") is not True or nav._wet(st):
                return False
            result = yield from nav_control.control_climb_stair(ex, state, direction, start_cell=origin, narrow=bool(fill))
            if result:
                moved = True
                break
            if fill:
                break  # Don't start building another tread after a failed built step.
            if result is False and i + 1 < len(steps):
                stale = True
                st = check()
                if block_cell(st["pos"]) != origin or st.get("on_ground") is not True or nav._wet(st):
                    return False
                card_hit("C-423", "天然阶梯跳跃失败且回到起跳格，换一个方向")
        if moved:
            climbed += 1
        else:
            if flat_steps == 2:
                break
            # A break in the slope can leave an observed flat cell before the next riser.
            remaining = _horizontal(foot_center(origin), dest)
            neighbors = ((x + dx, y, z + dz) for dx, dz in CARDINALS)
            ranked = sorted((_horizontal(foot_center(c), dest), c) for c in neighbors if c not in visited)
            candidates = [cell for distance, cell in ranked if distance < remaining]
            tried = False
            st = check()
            for cell in candidates[:2]:
                if (monotonic() >= deadline or block_cell(st["pos"]) != origin
                        or st.get("on_ground") is not True or nav._wet(st)):
                    return False
                dim = str(st.get("dimension") or "overworld")
                landing = nav._stand_waypoint(ex, state, dim, [cell])
                if landing is None:
                    continue
                if monotonic() >= deadline:
                    return False
                if tried:
                    card_hit("C-440", "首个同层落脚格短控受阻，改试第二个已验站位")
                if (yield from _soft_step(ex, state, landing, check, False, unstick=False)):
                    flat_steps += 1
                    card_hit("C-440", "登阶受阻，走到更近的干燥同层格再找下一阶")
                    break
                tried = True
                st = check()  # Only try the next candidate from the same grounded cell.
            else:
                break
        st = check()
    st = check()
    return st.get("on_ground") is True and not nav._wet(st) and arrived(st)


def _short_climb_approach(ex, state, goal, check, deadline):
    """Advance at most two observed adjacent stances without terrain edits."""
    st = check()
    horizontal = _horizontal(st["pos"], goal)
    advanced = False
    for _ in range(2):
        if (monotonic() >= deadline or not 0 < horizontal <= 8.5
                or st.get("on_ground") is not True or nav._wet(st)):
            break
        x, _, z = block_cell(st["pos"])
        corridor = nav._corridor_waypoints(st["pos"], goal, 2.5, grade=(-1, 1))
        candidates = [p for p in corridor if abs(p[0] - x) + abs(p[2] - z) == 1]
        landing = nav._stand_waypoint(
            ex, state, str(st.get("dimension") or "overworld"), candidates, reason="登阶近接核验前方相邻站位",
        )
        if landing is None or monotonic() >= deadline:
            break
        card_hit("C-423", "分段无路点，短控靠近已观测的干地廊道")
        if not (yield from _soft_step(ex, state, landing, check, False, unstick=False)):
            break
        st = check()
        remaining = _horizontal(st["pos"], goal)
        if remaining >= horizontal:
            break
        advanced = True
        horizontal = remaining
        if horizontal <= _CLIMB_RANGE:
            break
    return advanced


def _descending(ex, state, dest, arrived, check, allow_edits, deadline):
    visited = set()
    dest_y = block_cell(dest)[1]
    state.refresh_inventory(ex.client)
    for _ in range(6):
        st = check()
        if monotonic() >= deadline or st.get("on_ground") is not True or nav._wet(st):
            break
        x, y, z = origin = block_cell(st["pos"])
        if arrived(st):
            return True
        visited.add(origin)
        if y < dest_y:
            break
        heights = (-1, 0) if y > dest_y else (0,)
        edges = [(x + dx, y + dy, z + dz) for dy in heights for dx, dz in CARDINALS]
        edges = [c for c in edges if c not in visited
                 and math.dist(foot_center(c), dest) <= math.dist(foot_center(origin), dest) + 0.8]
        edges.sort(key=lambda c: (c[1] == y, math.dist(foot_center(c), dest)))
        dim = str(state.st.get("dimension") or "overworld")
        reason = "逐级下坡沿近邻批量观察低一级与同层站位"
        names = None
        moved = False
        for cell in edges:
            if monotonic() >= deadline:
                return False
            if names is None:
                names = nav._stance_sections(ex, dim, edges, reason=reason)
            if not nav._stand_waypoint(ex, state, dim, [cell], names=names, reason=reason):
                continue
            if (yield from nav_control.control_step_to(ex, state, foot_center(cell), max_steps=2)):
                card_hit("C-405", "下坡优先走已确认的下一级或同层旁格，不先挖路")
                moved = True
                break
            names = None
            st = check()
            if block_cell(st["pos"]) != origin or st.get("on_ground") is not True or nav._wet(st):
                return False
        if moved:
            continue
        if not (allow_edits and best_pickaxe(state)):
            break
        for cell in edges:
            if cell[1] == y or monotonic() >= deadline:
                break
            st = check()
            if block_cell(st["pos"]) != origin or st.get("on_ground") is not True or nav._wet(st):
                return False
            cx, cy, cz = cell
            if any(_protected(state, (cx, cy + dy, cz)) for dy in range(3)) or not safe_mine_column(ex, cell):
                continue

            def time_left():
                check()
                if False:
                    yield
                return "budget" if monotonic() >= deadline else None

            card_hit("C-381", "低处目标通过逐级查承重的探矿阶梯接近")
            tread, _ = yield from mine_step(ex, state, cell, allowed_picks=frozenset(PICKAXE_ORDER),
                                            collect_ores=(), after_dig=time_left)
            moved = tread is not None
            break
        if not moved:
            break
    st = check()
    return st.get("on_ground") is True and not nav._wet(st) and arrived(st)


def move_or_fallback(
    ex, state, target, *, purpose, rng=1, timeout=None, allow_edits=True, reached=None, move_fields=None,
    allow_direct_after_segments=False, prefer_segmented_ascent=False, shore_on_wet=True, track_move_cells=False,
    deadline: float | None = None, max_direct_dy: float | None = None,
    on_near_retry=None, near_direct_only=False, relaxed_waypoints: bool = False,
):
    """One bounded approach; an explicit deadline is shared by all recovery stages.

    near_direct_only limits the opt-in and checks for open water before the retry.
    on_near_retry reports an attempted bounded direct move, not eligibility for one.
    """
    cell = block_cell(target)
    move_fields = move_fields or {}
    segmented_options = {"track_move_cells": True} if track_move_cells else {}
    dest = tuple(v + 0.5 if i != 1 and v == cell[i] else v for i, v in enumerate(target))
    scope, hp, hurt, epoch = state.world_scope(), state.hp, state.last_hurt_at, ex._preempt_epoch

    def check():
        st = nav._nav_status(ex, state)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.last_hurt_at > hurt or state.hp < hp
                or (state.safety_intent or {}).get("severity") == "urgent"
                or any(st.get(k) for k in ("in_lava", "on_fire", "in_vehicle"))):
            raise Replan("接近目标被安全状态或会话变化抢占")
        return st

    def arrived(st):
        return _fits(st["pos"], dest, rng) and (reached is None or reached(st))

    def direct_grade_ok(st):
        return max_direct_dy is None or abs(dest[1] - st["pos"][1]) <= max_direct_dy

    def fallback_result(st, goal):
        if goal != dest and not _fits(st["pos"], goal, 0.4):
            card_hit("C-422", "实心目标已满足原距离和到达条件，不强求指定邻格")
        return {"ok": True, "pos": st["pos"]}

    def settled(st):
        if st.get("on_ground") is not False or nav._wet(st):
            return st
        for _ in range(2):
            sleep(0.25)
            st = check()
            if nav._wet(st):
                break
            if st.get("on_ground") is True:
                card_hit("C-405", "短暂离地后已落地，用新脚位判定到达和兜底")
                break
        return st

    def event(stage, ok, start, reason):
        if ex.on_reach_fallback is not None:
            ex.on_reach_fallback({
                "purpose": purpose, "stage": stage, "ok": bool(ok), "ms": round((monotonic() - start) * 1000),
                "reason": reason, "target": list(target),
            })

    def shore():
        nonlocal shore_attempted
        shore_attempted = True
        start = monotonic()
        card_hit("C-381", "涉水起点交给已有限步登岸，不发长距寻路")
        landed = hasattr(ex.client, "find_blocks") and (yield from nav.escape_water_to_dry_shore(ex, state))
        if allow_edits and not landed and (deadline is None or monotonic() < deadline):
            landed = yield from escape_water_to_shore(ex, state, max_steps=3)
        st = check()
        ok = landed and nav_control.on_dry_ground(ex, st)
        event("shore", ok, start, "dry_ground" if ok else "no_dry_shore")
        return ok

    def failed(err):
        code, _ = failure(err)
        return {"ok": False, "msg": code, "reason": code, "detail": str(err), "error": err}

    def unreachable(reason):
        err = Replan(reason)
        err.__cause__ = ApiError("unreachable", reason)
        return err

    start = monotonic()
    if deadline is not None and start >= deadline:
        return failed(unreachable("接近目标耗尽时间预算"))
    st = check()
    wet_start = nav._wet(st)
    shore_attempted = False
    err = None
    if wet_start and (not shore_on_wet or not (yield from shore())):
        if not shore_on_wet:
            card_hit("C-435", "涉水起点交给调用方处理，不启动自动登岸")
        err = unreachable("未登上干岸")
    st = check()
    if err is not None:
        event("unreachable", False, start, str(err))
        return failed(err)
    reason = "近接选路前核验目标格的液体、含水和净空"
    dim = str(st.get("dimension") or "overworld")
    b = terrain_block(ex.client, cell, cache=voxel_cache_for(state), dimension=dim,
                      reason=reason, need_props=True, opaque=False)
    if (nav._wet_block(b) or bare(b.get("name")) in ("lava", "flowing_lava")
            or fire_landing_blocked(ex, state, cell, dim)):
        err = unreachable("目标为流体或火格")
        event("unreachable", False, start, str(err))
        return failed(err)
    if shore_attempted and arrived(st):
        return {"ok": True, "pos": st["pos"]}

    known = known_stair_route(state, dest)
    hint = reach_hint(state, dest, target_block=b, known_stairs=known)
    distance = math.dist(st["pos"], dest)
    budget = min(24.0, timeout if timeout is not None else max(6.0, 4.0 + distance / 1.8))
    began = monotonic()
    path_deadline = began + budget if deadline is None else min(deadline, began + budget)
    if path_deadline <= began:
        return failed(unreachable("接近目标耗尽时间预算"))
    result = {}
    long_move = distance > 12
    dy = dest[1] - st["pos"][1]
    steep_segment = not long_move and ((hint == "too_low" and dy < -6) or (hint == "too_high" and dy > 6))
    if near_direct_only and allow_direct_after_segments:
        allow_direct_after_segments = within_dry_segment_retry(st, dest)
    step_rise = cell[1] - block_cell(st["pos"])[1]
    manual_ascent = (not steep_segment and hint == "too_high" and step_rise <= 6
                     and nav_control.available(ex))
    local_high = not long_move and manual_ascent
    segment_needed = long_move or steep_segment or (hint != "ok" and distance > 6 and abs(dy) <= 6)
    short_ascent = (prefer_segmented_ascent and hint == "too_high" and step_rise <= 6
                    and not long_move and st.get("on_ground") is True)
    direct_grade = direct_grade_ok(st)
    segmented = short_ascent or (segment_needed and not local_high) or not direct_grade
    if local_high and not segmented and segment_needed:
        card_hit("C-405", "目标高差可局部爬升，跳过对高处终点的分段寻路")
    elif long_move and manual_ascent:
        card_hit("C-692", "远距高差目标不走局部爬升，改用远距分段寻路")
    try_pathfinder = segmented or hint == "ok" or known
    bounded_retry = False
    if try_pathfinder:
        try:
            remaining = budget if deadline is None else path_deadline - began
            if segmented:
                if short_ascent:
                    max_hops = 4
                    card_hit("C-598", "租约炉高差不超过六格，沿已观察落脚点短跳回炉")
                else:
                    max_hops = max(3, min(12, math.ceil(distance / 3.0))) if long_move else 3
                if long_move and max_hops > 3:
                    card_hit("C-409", "远距分段寻路使用按距离放宽的跳数上限")
                if steep_segment:
                    card_hit("C-410", f"近场高差超过六格（{hint}），尝试沿已观察缓坡分段")
                try:
                    segment_status = yield from nav.move_segmented(
                        ex, state, dest, rng=rng, max_hops=max_hops, hop_timeout=min(8.0, budget),
                        # A full-length hop samples past the first usable treads of a steep stair.
                        max_hop=4.0 if short_ascent else 10.0,
                        deadline=path_deadline,
                        grade=(-6, 6) if known and not steep_segment else (-3, 2),
                        shore_on_wet=False, reached=reached, relaxed_waypoints=relaxed_waypoints,
                        **segmented_options,
                    )
                    result = {"pos": segment_status["pos"]}
                except nav.NavRouteBlocked as exc:
                    _reported_failure(exc, _ROUTE_ERRORS)
                    legacy_direct = (not steep_segment and isinstance(exc, nav.NoObservedWaypoint)
                                     and (hint == "ok" or known))
                    near_retry = (not legacy_direct and allow_direct_after_segments
                                  and distance <= DIRECT_SEGMENT_RETRY_RANGE
                                  and isinstance(exc, (nav.NoObservedWaypoint, nav.SegmentedRouteLimit)))
                    # Keep the established long lease and known-stair recovery outside the new near retry.
                    long_retry = long_move and (known or isinstance(exc, nav.SegmentedRouteLimit)
                                                or (allow_direct_after_segments and distance > DIRECT_SEGMENT_RETRY_RANGE))
                    if (not direct_grade or not (legacy_direct or near_retry or long_retry) or wet_start
                            or isinstance(exc, nav.UnsafeSegmentedRoute) or failure(exc)[0] == "unreachable_recent"):
                        raise
                    retry_st = check()
                    if nav._wet(retry_st) or not direct_grade_ok(retry_st):
                        raise
                    if near_retry:
                        if (steep_segment or not within_dry_segment_retry(retry_st, dest)
                                or nav.is_hop_cluster_blocked(state, cell, dimension=dim)
                                or (near_direct_only and not _dry_retry_corridor(ex, state, retry_st, dest))):
                            raise
                        blocks = terrain_blocks(
                            ex.client, nav._hop_stance(cell), cache=voxel_cache_for(state), dimension=dim,
                            reason="近距直达重试核验目标脚格、头格和承重无流体",
                            need_props=WATERLOGGABLE_OR_SNOW_PROPS, opaque=rng >= 1,
                        )
                        if (any(nav._wet_block(block) or bare(block.get("name")) in
                                ("", "void_air", "lava", "flowing_lava") for block in blocks.values())
                                or (rng < 1 and not nav._dry_stance(blocks, cell))):
                            raise
                    remaining = path_deadline - monotonic()
                    if remaining <= 0:
                        raise
                    if long_retry and (steep_segment or abs(dest[1] - retry_st["pos"][1]) > 6):
                        card_hit("C-927", "远距分段受阻且高差超限，保留分段失败，不直达")
                        raise
                    if remaining > 10.0:
                        remaining = 10.0
                        card_hit("C-927", "分段受阻后的网关直达超时缩至十秒")
                    bounded_retry = near_retry
                    if not legacy_direct and not bounded_retry:
                        card_hit("C-409", "干地分段受阻且尚有时间，改走一次网关直达")
                    segmented = False
            elif not known and distance > 6.0 and remaining > 10.0:
                remaining = 10.0
                card_hit("C-1247", "六格外无已知阶梯的非分段直达超时缩至十秒")
            if not segmented:
                def move():
                    return ex.move_to(pos=list(target), rng=rng, timeout=remaining, retries=0,
                                      stop_on=_STOP, avoid_recent_stalls=True)

                result = attempt_cell_action(state, "move_to", cell, move) if track_move_cells else move()
                yield rec("move_to", result, pos=list(target), **move_fields)
                _checked(result)
        except Replan as exc:
            err = _reported_failure(exc, _ROUTE_ERRORS)
            code, _ = failure(exc)
            if code == "unreachable_recent":
                card_hit("C-404", "已冷却寻路未发请求，继续检查近场恢复")
            if bounded_retry and code != "unreachable_recent":
                card_hit("C-807", "干地近距分段受阻，已尝试一次有界网关直达")
                if on_near_retry is not None:
                    on_near_retry()
            if not isinstance(exc, nav.NavRouteBlocked):
                yield rec("move_to", pos=list(target), error_code=code, error_msg=str(exc), **move_fields)
        else:
            if bounded_retry:
                card_hit("C-807", "干地近距分段受阻，已尝试一次有界网关直达")
                if on_near_retry is not None:
                    on_near_retry()
        st = settled(check())
        ok = (err is None and st.get("on_ground") is not False and not nav._wet(st)
              and (_fits(st["pos"], dest, rng) or (reached is not None and reached(st))))
        event("pathfinder", ok, began, "arrived" if ok else str(err or "position_not_reached"))
        if ok:
            return {**result, "ok": True, "pos": st["pos"]}
    else:
        card_hit("C-381", "根据脚格高差跳过近场盲目寻路，先检查手动阶梯")
        err = unreachable(hint)
        event("pathfinder", False, began, hint)
        st = settled(check())

    if not nav._wet(st):
        goal = dest
        if rng >= 1 and try_pathfinder:
            b = terrain_block(ex.client, cell, dimension=dim, force=True, need_props=True, opaque=False,
                              reason="寻路后重新核验目标净空以决定是否改走旁格")
        if rng >= 1 and not is_clear_space(b) and b.get("name"):
            stance = log_base_stance(ex, state, cell, protected=lambda _: False)
            if stance is not None and _fits(stance, dest, rng):
                goal = stance
        if st.get("on_ground") is True and arrived(st):
            return fallback_result(st, goal)
        for stage in ("climb_approach", "step", "ascend", "descend"):
            if nav._wet(st):
                break
            if stage != "ascend" and st.get("on_ground") is not True:
                continue
            dy = block_cell(goal)[1] - block_cell(st["pos"])[1]
            horizontal = _horizontal(st["pos"], goal)
            if stage == "climb_approach" and not (local_high and 1 <= dy <= 6 and horizontal > _CLIMB_APPROACH_RANGE):
                continue
            if stage == "step" and not (abs(dy) <= 1 and horizontal <= _CLIMB_APPROACH_RANGE):
                continue
            if stage == "ascend":
                if not (1 <= dy <= 6 and horizontal <= _CLIMB_RANGE):
                    continue
                st = check()  # The preceding approach can end on a transient grounded sample.
                if st.get("on_ground") is False and not nav._wet(st):
                    st = settled(st)
                    if st.get("on_ground") is True and not nav._wet(st):
                        card_hit("C-440", "登阶前短等离地状态，落地后重算起跳格")
                if st.get("on_ground") is not True or nav._wet(st):
                    break
                dy = block_cell(goal)[1] - block_cell(st["pos"])[1]
                horizontal = _horizontal(st["pos"], goal)
                if not (1 <= dy <= 6 and horizontal <= _CLIMB_RANGE) and not arrived(st):
                    continue
            if stage == "descend" and not (dy <= -2 and horizontal <= 7 and (not long_move or dy >= -6)):
                continue
            began = monotonic()
            if deadline is not None and began >= deadline:
                break
            stage_deadline = min(deadline, began + budget) if deadline is not None else began + budget
            stairs_deadline = min(deadline, began + 20.0) if deadline is not None else began + 20.0
            try:
                if stage == "climb_approach":
                    card_hit("C-405", "高差目标超出手动爬升范围，先向已观察的干燥路点分段近接")
                    hop_y = block_cell(st["pos"])[1]

                    def in_climb_range(s):
                        nonlocal hop_y
                        next_y = block_cell(s["pos"])[1]
                        if next_y < hop_y - 1:
                            card_hit("C-423", "分段近接走过允许的两至三格下坡")
                        hop_y = next_y
                        return _horizontal(s["pos"], goal) <= _CLIMB_RANGE and block_cell(goal)[1] - next_y <= 6

                    try:
                        yield from nav.move_segmented(
                            ex, state, goal, rng=0, max_hop=6, max_hops=3, hop_timeout=min(6, budget),
                            deadline=stage_deadline, grade=(-3, 2), shore_on_wet=False, reached=in_climb_range,
                            relaxed_waypoints=relaxed_waypoints, **segmented_options,
                        )
                    except nav.NoObservedWaypoint:
                        if not (yield from _short_climb_approach(ex, state, goal, check, stage_deadline)):
                            raise
                elif stage == "step":
                    yield from _step_approach(ex, state, goal, check, allow_edits, arrived=arrived,
                                              deadline=stage_deadline)
                elif stage == "ascend":
                    if dy == 1 and nav_control.available(ex):
                        card_hit("C-405", "短控未到达，允许手动上一个台阶")
                    if horizontal > _CLIMB_APPROACH_RANGE:
                        card_hit("C-423", "水平距超过旧门槛，进入放宽后的手动登阶")
                    yield from _ascending(ex, state, goal, arrived, check, allow_edits, stairs_deadline, st=st)
                else:
                    if dy >= -3:
                        card_hit("C-405", "两到三格浅高差进入逐格下坡兜底")
                    elif dy < -6:
                        card_hit("C-410", "近场深落差进入最多六步的逐格下坡兜底")
                    yield from _descending(ex, state, goal, arrived, check, allow_edits, stairs_deadline)
                reason = "position_not_reached"
            except Replan as exc:
                stage_error = _reported_failure(exc, _EDIT_ERRORS)
                err = err or stage_error
                reason = str(stage_error)
            st = settled(check())
            grounded = st.get("on_ground") is True and not nav._wet(st)
            ok = grounded and arrived(st)
            if stage == "climb_approach" and not ok:
                remaining = _horizontal(st["pos"], goal)
                in_range = (grounded and remaining < horizontal and remaining <= _CLIMB_RANGE
                            and 1 <= block_cell(goal)[1] - block_cell(st["pos"])[1] <= 6)
                event(stage, in_range, began, "climb_range" if in_range else reason)
                continue
            event(stage, ok, began, "arrived" if ok else reason)
            if ok:
                if stage == "step":
                    card_hit("C-381", "寻路失败后短控到达已确认落点")
                return fallback_result(st, goal)
    if not shore_attempted and nav._wet(state.st) and (deadline is None or monotonic() < deadline):
        if not shore_on_wet:
            card_hit("C-435", "近接误入水后交给调用方处理，不启动自动登岸")
        elif (yield from shore()) and _fits(state.pos, dest, rng):
            return {"ok": True, "pos": state.pos}
    if err is None:
        err = unreachable("未确认到达安全落脚点")
    elif isinstance(err, nav.NavRouteBlocked) and failure(err)[0] not in _ROUTE_ERRORS:
        if isinstance(err, (nav.SegmentedRouteLimit, nav.NoObservedWaypoint)):
            # Preserve the route subtype for callers while retaining the public failure code.
            err.__cause__ = ApiError("unreachable", str(err))
        else:
            err = unreachable(str(err))
    event("unreachable", False, start, str(err))
    return failed(err)
