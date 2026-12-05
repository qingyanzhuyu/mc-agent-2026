"""Short, bounded approach to iron reported by the current find_blocks scan."""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Generator, Iterator, Sequence
from itertools import combinations, pairwise, product
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..runtime import Replan
from .base import rec
from .batch_dig import FAST_DIG_REACH
from .camp_plan import is_protected_cell
from .items import AIR, SOLID_SUPPORT, STONE_OR_BETTER_PICKS, bare
from .mine_return import record_mine_trail, recorded_mine_waypoints
from .mining import CONSERVATION_PICKS, _prepare_cut_pick, matches_fluid, prepare_mining_pick, under_feet
from .mining_terrain import mining_blocks, mining_name
from .ore_ledger import (
    _dry_edge, _edge_geometry, _floor, _near_ore_pickup, _neighbors, _walk_edge,
    mine_reachable_ores_and_record, pickaxe_for_ore, walk_dry_ore_route,
)
from .sightline import block_cell, block_center, can_reach_block, eye_pos, feet_pos, foot_center, voxel_line_cells
from .voxel_cache import Cell, track_local_mutation, voxel_cache_for
from .world_memo import memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

SHORT_ORE_RADIUS = 30
VISIBLE_SHORT_ORE_RADIUS = 8  # Far exposed ores keep the normal approach; ledger targets get the full range.
SHORT_ORE_DY = 3
SHORT_IRON_ORES = ("iron_ore", "deepslate_iron_ore")
_MAX_CUTS = 8  # Four complete two-block-high wall columns.
_AIR = AIR - {"void_air"}
_DRY = SOLID_SUPPORT | _AIR
_ROCK = frozenset({"stone", "deepslate", "andesite", "diorite", "granite", "tuff", "dirt",
                   "cobblestone", "cobbled_deepslate"})
_STOP = ("hurt", "death")


class OreTunnelInterrupted(Replan):
    """Do not resume blind descent after a short approach loses its safety proof."""


def _up(cell: Cell, dy: int) -> Cell:
    x, y, z = cell
    return x, y + dy, z


def _probes(cells: Collection[Cell]) -> set[Cell]:
    return {p for c in cells for p in (c, _up(c, -2), _up(c, -3), *_neighbors(c))}


def _name(blocks: dict[Cell, dict], cell: Cell) -> str:
    block = blocks.get(cell, {})
    return "" if matches_fluid(block) else bare(block.get("name"))


def _supported(blocks: dict[Cell, dict], cell: Cell, *, depth_limit: int = 2) -> bool:
    for depth in range(1, depth_limit + 1):
        below = _name(blocks, _up(cell, -depth))
        if below not in _AIR:
            return below in SOLID_SUPPORT
    return False


def _dry_shell(blocks: dict[Cell, dict], cell: Cell) -> bool:
    # Unknown, fluids, void, bedrock and gravity blocks are never accepted.
    return all(_name(blocks, p) in _DRY for p in _neighbors(cell))


def _cuttable(blocks: dict[Cell, dict], cell: Cell, protected: Collection[Cell]) -> bool:
    return (cell not in protected and _name(blocks, cell) in _ROCK
            and blocks[cell].get("diggable") is not False and not is_protected_cell(cell)
            and _supported(blocks, cell, depth_limit=3) and _dry_shell(blocks, cell))


def _ray(st: dict, cell: Cell) -> Iterator[Cell]:
    line = voxel_line_cells(eye_pos(st), block_center(cell))
    yield line[0]
    for a, b in pairwise(line):
        # Include both sides of exact diagonal crossings, as sightline does.
        yield from (p for p in product(*((x,) if x == y else (x, y) for x, y in zip(a, b))) if p not in (a, b))
        yield b


def _reachable(ex: Executor, st: dict, cell: Cell, blocks: dict[Cell, dict]) -> bool:
    return can_reach_block(ex, st, cell, reach=FAST_DIG_REACH, passable=_AIR,
                           reject_waterlogged=True, cache=blocks)


def _mineable_face(ex: Executor, st: dict, cell: Cell, name: str, blocks: dict[Cell, dict]) -> bool:
    return (_name(blocks, cell) == name and blocks[cell].get("diggable") is not False
            and not under_feet(st["pos"], cell) and not is_protected_cell(cell)
            and all(_supported(blocks, p) and _dry_shell(blocks, p) for p in _ray(st, cell))
            and _reachable(ex, st, cell, blocks))


def _horizontal_prefix(line: list[Cell], *, z_first: bool) -> list[Cell]:
    path = [line[0]]
    for a, b in pairwise(line):
        if a[0] != b[0] and a[2] != b[2]:
            path.append((a[0], a[1], b[2]) if z_first else (b[0], a[1], a[2]))
        path.append(b)
    return path


def _plan(ex: Executor, st: dict, target: Cell, name: str | None, protected: set[Cell], dim: str):
    origin = block_cell(st["pos"])
    start = feet_pos(st)
    pickup_only = name is None
    max_cuts = 2 if pickup_only else _MAX_CUTS
    line = voxel_line_cells(foot_center(origin), foot_center((target[0], origin[1], target[2])))
    prefixes = [_horizontal_prefix(line, z_first=True)]
    if len(prefixes[0]) != len(line):
        prefixes.append(_horizontal_prefix(line, z_first=False))
    blocks: dict[Cell, dict] = {}

    def cut(view: dict[Cell, dict], here: dict, cell: Cell, keep: set[Cell]) -> bool:
        if (not _cuttable(view, cell, keep) or under_feet(here["pos"], cell)
                or not _reachable(ex, here, cell, view)):
            return False
        view[cell] = {"name": "air"}
        return True

    def plans(paths: list[list[Cell]]) -> list[tuple[str, Cell]] | None:
        stances = {cell: st if cell == origin else {**st, "pos": foot_center(cell)}
                   for path in paths for cell in path}
        rays = {} if pickup_only else {cell: tuple(_ray(here, target)) for cell, here in stances.items()
                                       if _near_ore_pickup(cell, target)}
        edges = {(a, b): _edge_geometry(start if a == origin else foot_center(a), foot_center(b), single_step=True)
                 for path in paths for a, b in pairwise(path)}
        cuts_and_rays = {target, *(p for ray in rays.values() for p in ray)}
        cells = set()
        for geo in edges.values():
            if geo is not None:
                body, floor, shell = geo
                cuts_and_rays.update(body)
                cells.update(floor | shell)
        cells.update(_probes(cuts_and_rays))
        blocks.update(mining_blocks(ex, cells - blocks.keys(), dimension=dim))
        if ((_name(blocks, target) not in _AIR if pickup_only else _name(blocks, target) != name)
                or _dry_edge(ex, start, start, blocks) is None):
            return None

        for path in paths:
            view = blocks.copy()
            keep = protected | _floor(start)
            actions: list[tuple[str, Cell]] = []
            used = 0
            for i, cell in enumerate(path):
                here = stances[cell]
                if i:
                    previous = path[i - 1]
                    edge = edges[previous, cell]
                    if edge is None:
                        break
                    body, floor, shell = edge
                    if ((not pickup_only and target in floor) or any(_name(view, p) not in SOLID_SUPPORT for p in floor)
                            or any(_name(view, p) not in _DRY for p in shell)):
                        break
                    keep.update(floor)
                    blocked = sorted((p for p in body if _name(view, p) not in _AIR), key=lambda p: (-p[1], p))
                    if used + len(blocked) > max_cuts or not all(
                        cut(view, stances[previous], p, keep) for p in blocked
                    ):
                        break
                    actions.extend(("dig", p) for p in blocked)
                    actions.append(("move_to", cell))
                    used += len(blocked)
                if pickup_only:
                    if cell == target:
                        return actions
                    continue
                # Never end at a peephole from which the drop cannot be picked up.
                if target in keep or not (ray := rays.get(cell)):
                    continue
                if used and _mineable_face(ex, here, target, name, view):
                    return actions
                finish = view.copy()
                opening: list[tuple[str, Cell]] = []
                for obstacle in ray[:-1]:
                    if _name(finish, obstacle) in _AIR:
                        continue
                    if used + len(opening) >= _MAX_CUTS or not cut(finish, here, obstacle, keep):
                        break
                    opening.append(("dig", obstacle))
                    if _mineable_face(ex, here, target, name, finish):
                        return actions + opening
        return None

    flat = plans(prefixes)
    if flat is not None or target[1] == origin[1]:
        return flat
    dy = 1 if target[1] > origin[1] else -1
    if pickup_only:
        # A lower drop is not a landing: every descending edge must prove a one-block stair.
        height = abs(target[1] - origin[1])
        return plans([
            [_up(cell, dy * sum(riser <= i for riser in risers)) for i, cell in enumerate(prefix)]
            for prefix in prefixes for risers in combinations(range(1, len(prefix)), height)
        ])
    return plans([prefix[:i] + [_up(p, dy) for p in prefix[i:]]
                  for prefix in prefixes for i in range(1, len(prefix))])


def _safe(st: dict) -> bool:
    hostile = st.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, dict) else None
    return (st.get("ready") is True and st.get("alive") is True and bool(st.get("pos"))
            and st.get("on_ground") is True
            and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
            and (not hostile or (type(dist) in (float, int) and 8 < dist < math.inf)))


def clear_iron_drop_route(
    ex: Executor, state: State, pos: Sequence[float], *, epoch: int, scope: tuple[str, int, int],
    hp: float, hurt_at: float, excluded: Collection[Cell],
    budget: Callable[[int], Generator[dict, None, bool]],
) -> Generator[dict, None, None]:
    """After a failed pickup move, prove a route with at most two wall cuts."""
    dim = scope[0]
    st = state.refresh_status(ex.client, max_age_s=0)
    if (not _safe(st) or state.safety_intent or state.in_safe_mode
            or state.hp < hp or state.last_hurt_at > hurt_at
            or math.dist(st["pos"], pos) > 6):
        return
    origin, target = block_cell(st["pos"]), block_cell(pos)

    def check_context() -> None:
        if (ex._preempt_epoch != epoch or state.world_scope() != scope or state.safety_intent
                or state.in_safe_mode or state.hp < hp or state.last_hurt_at > hurt_at):
            raise OreTunnelInterrupted("补捡粗铁时受击、被抢占或世界变化")

    def stance(expected: Cell) -> dict:
        status = state.refresh_status(ex.client, max_age_s=0)
        check_context()
        if not _safe(status) or block_cell(status["pos"]) != expected:
            raise OreTunnelInterrupted("补捡粗铁时站位或敌情不安全")
        return status

    protected = set(excluded)
    for route in recorded_mine_waypoints(state):
        for point in route:
            protected.update(_floor(feet_pos(point)))
    path = _plan(ex, st, target, None, protected, dim)
    cuts_left = sum(op == "dig" for op, _ in path or ())
    if not cuts_left:
        return

    waypoints = [feet_pos(st)]
    expected = origin
    try:
        for op, cell in path:
            st = stance(expected)
            if op == "dig":
                if not (yield from budget(cuts_left)):
                    return
                name = mining_name(ex, cell, dimension=dim, force=True)
                if name not in _ROCK:
                    return
                tool, _ = yield from _prepare_cut_pick(ex, state, name, STONE_OR_BETTER_PICKS, guarded=True)
                st = stance(expected)
                here = feet_pos(st)
                blocks = mining_blocks(ex, _probes(tuple(_ray(st, cell))), dimension=dim, force=True)
                if (_name(blocks, cell) != name or not _cuttable(blocks, cell, protected | _floor(here))
                        or not _reachable(ex, st, cell, blocks)
                        or _dry_edge(ex, here, here, blocks, force=True) is None):
                    return
                check_context()
                with track_local_mutation(ex, state, cell, dimension=dim):
                    result = ex.dig(list(cell), collect=False, tool=tool, retries=0, stop_on=_STOP)
                yield rec("dig", result, pos=list(cell), reason="iron_drop_wall", collect=False)
                if (result.get("warning") or bare(result.get("dug")) != name
                        or result.get("interrupted_by") or result.get("dimension_changed")):
                    raise OreTunnelInterrupted("补捡粗铁未确认安全清除岩块")
                card_hit("C-1613", "寻路失败后清开近场粗铁掉落和干燥矿道之间的挡路岩块")
                cuts_left -= 1
            else:
                if _dry_edge(ex, feet_pos(st), foot_center(cell), {}, single_step=True, force=True) is None:
                    return
                check_context()
                floor = yield from _walk_edge(
                    ex, state, feet_pos(st), foot_center(cell), dim=dim, scope=scope, epoch=epoch,
                    reason="iron_drop_wall", single_step=True,
                )
                if floor is None:
                    return
                st = stance(cell)
                protected.update(floor)
                waypoints.append(feet_pos(st))
                expected = cell
    finally:
        if len(waypoints) > 1:
            record_mine_trail(state, waypoints, scope=scope, extend=True, dry_descent=True, allow_level=True)


def approach_short_ore(
    ex: Executor, state: State, target: Cell, name: str, *, excluded: Collection[Cell], max_mine: int = 12,
    budget: Callable[[int], Generator[dict, None, None]] | None = None,
    on_landing: Callable[[Cell, Cell], None] | None = None,
) -> Generator[dict, None, int]:
    """Prefer a dry route to pickup range; otherwise cut a supported corridor."""
    st = state.refresh_status(ex.client, max_age_s=0)
    epoch, scope, hp, hurt_at = ex._preempt_epoch, state.world_scope(), state.hp, state.last_hurt_at
    dim = scope[0]
    if not _safe(st) or state.safety_intent or state.in_safe_mode:
        return 0
    origin = block_cell(st["pos"])
    if (name not in SHORT_IRON_ORES or target in excluded or abs(target[1] - origin[1]) > SHORT_ORE_DY
            or math.dist(st["pos"], block_center(target)) > SHORT_ORE_RADIUS or under_feet(st["pos"], target)
            or is_protected_cell(target) or memo_for(state).is_blocked(target, dimension=dim, category="iron_ore")):
        return 0

    def check_context() -> None:
        if (ex._preempt_epoch != epoch or state.world_scope() != scope or state.safety_intent
                or state.in_safe_mode or state.hp < hp or state.last_hurt_at > hurt_at):
            raise OreTunnelInterrupted("短隧期间受击、被抢占或世界变化")

    def stance(expected: Cell | None = None) -> dict:
        status = state.refresh_status(ex.client, max_age_s=0)
        check_context()
        if not _safe(status) or (expected is not None and block_cell(status["pos"]) != expected):
            raise OreTunnelInterrupted("短隧站位或敌情不安全")
        return status

    protected = set(excluded)
    for route in recorded_mine_waypoints(state):
        for pos in route:
            protected.update(_floor(feet_pos(pos)))
    protected.update(_floor(feet_pos(st)))
    if target in protected or max_mine <= 0 or pickaxe_for_ore(state, name) is None:
        return 0
    waypoints = [feet_pos(st)]

    def landed(src: Cell, dst: Cell) -> None:
        waypoints.append(foot_center(dst))
        if on_landing is not None:
            on_landing(src, dst)

    walked = yield from walk_dry_ore_route(
        ex, state, target, reach=FAST_DIG_REACH, max_radius=SHORT_ORE_RADIUS,
        floor_guard=protected, require_pickup=True, on_landing=landed,
    )
    expected = block_cell(stance()["pos"])
    used_tunnel = False
    restore_ore_pick = False
    try:
        if not walked:
            st = stance(origin)
            path = _plan(ex, st, target, name, protected, dim)
            check_context()
            if path is None:
                voxel_cache_for(state).mark_unreachable(
                    "short_ore_tunnel", target, dimension=dim, stance_cell=origin, ttl_s=30,
                )
                return 0
            cuts_left = sum(op == "dig" for op, _ in path)
            for op, cell in path:
                if budget is not None:
                    yield from budget(cuts_left + 1)
                st = stance(expected)
                if op == "dig":
                    cut_name = mining_name(ex, cell, dimension=dim)
                    tool, receipt_pick = yield from _prepare_cut_pick(
                        ex, state, cut_name, STONE_OR_BETTER_PICKS, guarded=True,
                    )
                    st = stance(expected)
                    blocks = mining_blocks(ex, _probes(tuple(_ray(st, cell))), dimension=dim, force=True)
                    actual = _name(blocks, cell)
                    if (_dry_edge(ex, feet_pos(st), feet_pos(st), blocks, force=True) is None
                            or not _cuttable(blocks, cell, protected) or under_feet(st["pos"], cell)
                            or actual != cut_name
                            or not _reachable(ex, st, cell, blocks) or pickaxe_for_ore(state, name) is None):
                        raise OreTunnelInterrupted("短隧开挖前岩体、支撑、视线或镐已变化")
                    check_context()
                    with track_local_mutation(ex, state, cell, dimension=dim):
                        result = ex.dig(list(cell), collect=False, tool=tool, retries=0, stop_on=_STOP)
                    yield rec("dig", result, pos=list(cell), reason="short_ore_tunnel", collect=False)
                    used = bare(result.get("tool"))
                    if (result.get("warning") or bare(result.get("dug")) != actual
                            or (used and used != tool)
                            or result.get("interrupted_by") or result.get("dimension_changed")):
                        raise OreTunnelInterrupted("短隧未确认清除岩体")
                    restore_ore_pick = tool != receipt_pick
                    if tool in CONSERVATION_PICKS and used == tool:
                        card_hit("C-814", f"铁矿短隧确认用 {tool} 开凿岩体，保留铁级镐耐久")
                    if not used_tunnel:
                        card_hit("C-298", "干燥短隧切开通向已探明铁矿的首格岩体")
                        used_tunnel = True
                    cuts_left -= 1
                else:
                    here, dest = feet_pos(st), foot_center(cell)
                    edge = _edge_geometry(here, dest, single_step=True)
                    if edge is None:
                        raise OreTunnelInterrupted("短隧移动前站位偏离已核验短步")
                    body, floor, shell = edge
                    blocks = mining_blocks(ex, body | floor | shell, dimension=dim, force=True)
                    if (any(_name(blocks, p) not in _AIR for p in body)
                            or any(_name(blocks, p) not in SOLID_SUPPORT for p in floor)
                            or any(_name(blocks, p) not in _DRY for p in shell)):
                        raise OreTunnelInterrupted("短隧移动前承重、净空或干燥条件已变化")
                    check_context()
                    floor = yield from _walk_edge(ex, state, here, dest, dim=dim, scope=scope,
                                                  epoch=epoch, reason="short_ore_tunnel", forbidden_floor=target,
                                                  single_step=True)
                    if floor is None:
                        raise OreTunnelInterrupted("短隧移动未确认落点")
                    stance(cell)
                    protected.update(floor)
                    landed(expected, cell)
                    expected = cell
                    if used_tunnel and block_cell(here) == origin:
                        card_hit("C-298", "短隧切开站立净空并确认步行靠近铁矿")
    finally:
        if len(waypoints) > 1:
            record_mine_trail(state, waypoints, scope=scope, extend=True, dry_descent=True)

    def guard(cell: Cell, ore: str) -> bool:
        st = stance()
        strict_ray = used_tunnel and cell == target
        probes = tuple(_ray(st, cell)) if strict_ray else (cell,)
        blocks = mining_blocks(ex, _probes(probes), dimension=dim, force=True)
        safe = (_name(blocks, cell) == ore and not is_protected_cell(cell)
                and _supported(blocks, cell) and _dry_shell(blocks, cell))
        if strict_ray:
            safe = safe and _mineable_face(ex, st, cell, ore, blocks)
        check_context()
        return safe

    def before_dig(_: Cell) -> Generator[dict, None, bool]:
        nonlocal restore_ore_pick
        stance()
        if budget is not None:
            yield from budget(1)
        if restore_ore_pick:
            # A named cut can leave the cheap pick in hand. The vein sweep
            # expects its chosen hand pick to match the gateway's automatic dig.
            stance()
            yield from prepare_mining_pick(ex, state)
            restore_ore_pick = False
        return True

    mined = yield from mine_reachable_ores_and_record(
        ex, state, blocks=({"pos": target, "name": name},), dimension=dim, excluded=protected,
        max_mine=max_mine, allow_step=True, eligible_ores=SHORT_IRON_ORES,
        before_dig=before_dig, dig_guard=guard, dig_reason="short_ore_vein" if used_tunnel else "opportunistic_ore",
        collect_on_dig="raw_iron",
    )
    stance(expected)
    if not mined and (used_tunnel or expected != origin):
        raise OreTunnelInterrupted("短隧到达后没有可安全采集的铁矿")
    return mined
