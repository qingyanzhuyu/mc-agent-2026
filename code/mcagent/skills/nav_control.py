"""Guarded short /control movements (API §4.16); no pathfinder or blind presses."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Generator, Sequence
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import CONTACT_FIRE_BLOCKS, Replan
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, bare, is_clear_space, is_safe_solid_floor
from .mining import SOLID_SUPPORT
from .sightline import block_cell
from .terrain_scan import OCCLUDED, READ_ONLY_TERRAIN_MAX_AGE_S, has_terrain_view, section_names, terrain_blocks

if TYPE_CHECKING:
    from ..runtime import Executor, State

Pos = Sequence[float]
Cell = tuple[int, int, int]
Protect = Callable[[list[int]], bool] | None
StopOn = Callable[[], tuple[str, ...]] | None
Flow = Generator[dict, None, bool]
_CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAG = math.sqrt(0.5)
_DIRECTIONS = (*_CARDINAL, (_DIAG, _DIAG), (_DIAG, -_DIAG), (-_DIAG, _DIAG), (-_DIAG, -_DIAG))
_FULL = SOLID_SUPPORT.union(PLACEABLE_BLOCKS, {
    "bedrock", "obsidian", "netherrack", "soul_soil", "moss_block", "podzol", "grass_block",
    "rooted_dirt", "mycelium", "snow_block", "glass", "smooth_stone", "sand", "red_sand", "gravel",
})
_OPEN = AIR - {"void_air"}
_SURFACE_WATER = {"water", "flowing_water"}
_WATER = _SURFACE_WATER | {"bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant"}
_SWIM_CLEAR = _OPEN | _WATER
_LAVA_CLEAR = _OPEN | {"lava", "flowing_lava"}
_WALK_CLEAR = _OPEN | PASSABLE_COVER
_HALF_WIDTH = 0.31
_BODY_HALF_WIDTH = 0.30 - 1e-9  # A tangent block face does not intersect the body.
_STAIR_BACKOFF_MIN_FACE = 0.18
_STAIR_TAKEOFF_MARGIN = 0.48
_SHORT_STAIR_MS = 250
_SHORT_STAIR_REACH = 1.18


def _needs_state(name: str) -> bool:
    # Fluid level is irrelevant here. Other visible blocks may carry waterlogging or snow layers.
    return name != OCCLUDED and name not in _SWIM_CLEAR and name not in _LAVA_CLEAR


def available(ex: Executor) -> bool:
    client = getattr(ex, "client", None)
    if not callable(getattr(type(client), "control", None)) or not callable(getattr(ex, "control", None)):
        return False
    supports = getattr(client, "supports", None)
    return not callable(supports) or supports("control") is not False


def _observe(ex: Executor, state: State) -> tuple[dict, Pos | None]:
    st = state.refresh_status(ex.client, max_age_s=0)
    pos = st.get("pos")
    if (st.get("alive") is False or st.get("ready") is False or st.get("in_vehicle")
            or not isinstance(pos, (list, tuple)) or len(pos) != 3
            or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in pos)):
        return st, None
    return st, pos


def _wet(st: dict) -> bool:
    return bool(st.get("in_water") or st.get("submerged"))


def _dry(st: dict) -> bool:
    return not (_wet(st) or st.get("in_lava"))


def is_water_block(name: str) -> bool:
    return name in _WATER


def _unit(pos: Pos, target: Pos) -> tuple[float, float, float]:
    dx, dz = target[0] - pos[0], target[2] - pos[2]
    dist = math.hypot(dx, dz)
    return (dx / dist, dz / dist, dist) if dist else (0.0, 0.0, 0.0)


def _sweep(pos: Pos, dx: float = 0, dz: float = 0, reach: float = 0, *,
           half_width: float = _HALF_WIDTH) -> set[tuple[int, int]]:
    """Conservative swept player footprint, including cells beside diagonal crossings."""
    x, _, z = pos
    cols = set()
    n = max(1, math.ceil(reach * 4))
    for i in range(n):
        a, b = reach * i / n, reach * (i + 1) / n
        x0, x1 = sorted((x + dx * a, x + dx * b))
        z0, z1 = sorted((z + dz * a, z + dz * b))
        cols.update((ix, iz) for ix in range(math.floor(x0 - half_width), math.floor(x1 + half_width) + 1)
                    for iz in range(math.floor(z0 - half_width), math.floor(z1 + half_width) + 1))
    return cols


def _read_names(ex: Executor, cells: list[Cell], names: dict[Cell, str],
                snapshot: dict[Cell, str] | None = None, *, dimension: str | None = None,
                opaque: bool = True) -> None:
    missing = [c for c in cells if c not in names]
    if not missing:
        return
    reason = "短控扫掠体积直接读取区块段，保留含水方块复查"
    if snapshot is None:
        snapshot = section_names(ex.client, missing, max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S,
                                 reason=reason, dimension=dimension)
    exact = []
    for cell in missing:
        name = snapshot.get(cell)
        info = BLOCK_TABLE.get(name)
        if (name and (opaque or name != OCCLUDED)
                and (not _needs_state(name) or (info is not None and not info.has_states))):
            names[cell] = name
        else:
            exact.append(cell)
    for cell, block in terrain_blocks(ex.client, exact, force=True, names={}, reason=reason,
                                      dimension=dimension).items():
        waterlogged = (block.get("properties") or {}).get("waterlogged") in (True, "true")
        names[cell] = "" if waterlogged else bare(block.get("name"))


def _scan_sweeps(ex, pos, lanes, heights, *, half_width=_HALF_WIDTH, reason, dimension=None):
    if not has_terrain_view(ex.client):
        return {}
    cols = set()
    for dx, dz, reach in lanes:
        cols.update(_sweep(pos, dx, dz, reach, half_width=half_width))
    y = math.floor(pos[1])
    return section_names(ex.client, ((x, y + h, z) for x, z in sorted(cols) for h in heights),
                         max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, reason=reason, dimension=dimension)


def on_dry_ground(ex: Executor, st: dict) -> bool:
    """Verify actual dry support, not a midair status sample or a move receipt."""
    pos = st.get("pos")
    if (_wet(st) or st.get("in_lava") or st.get("on_ground") is not True or st.get("in_vehicle")
            or st.get("alive") is False or st.get("ready") is False
            or not isinstance(pos, (list, tuple)) or len(pos) != 3
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pos)):
        return False
    if st.get("in_water") is not False or st.get("submerged") is not False:
        card_hit("C-367", "缺少明确干燥状态，不确认登岸")
        return False
    x, y, z = feet = block_cell(pos)
    floor = (x, math.floor(pos[1] - 1e-3), z)
    if floor == feet:
        return False
    head = (x, y + 1, z)
    blocks = terrain_blocks(ex.client, (feet, head, floor), max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, opaque=False,
                            need_props=_needs_state, dimension=st.get("dimension"),
                            reason="登岸用区块段核验支撑与净空，含水和雪层仍查状态")
    if not all(bare(block.get("name")) for block in blocks.values()):
        card_hit("C-367", "脚格、头格或承重未观测，不确认登岸")
        return False
    return (
        is_safe_solid_floor(blocks[floor])
        and all(is_clear_space(blocks[cell]) and bare(blocks[cell].get("name")) != "void_air"
                for cell in (feet, head))
        and not any(is_water_block(bare(block.get("name")))
                    or (block.get("properties") or {}).get("waterlogged") in (True, "true")
                    for block in blocks.values())
    )


def _full(name: str) -> bool:
    # §3.4 offers no collision shape: don't infer a full floor from unknown/slab blocks.
    return (name == OCCLUDED or name in _FULL
            or name.endswith(("_log", "_wood", "_leaves", "_wool", "_planks", "_concrete")))


def _guard(ex: Executor, pos: Pos, dx: float, dz: float, reach: float, *,
           landing: Cell | None = None, swim: bool = False, jump: bool = False,
           unstick: bool = False, protected_fn: Protect = None, seen: dict[Cell, str] | None = None,
           leaving_fire: frozenset[Cell] = frozenset(), dry_runout: bool = False,
           snapshot: dict[Cell, str] | None = None, descent_from: Cell | None = None,
           shallow_shore: bool = False) -> bool:
    ix, y, iz = block_cell(pos)
    tx, ty, tz = landing if landing is not None else (ix, y, iz)
    sx, sz = (tx - descent_from[0], tz - descent_from[2]) if descent_from is not None else (tx - ix, tz - iz)
    swept = _sweep(pos, dx, dz, reach)
    names = {} if seen is None else seen
    shallow_side_floors: list[Cell] = []
    top = max(y + 4, ty + 4) if dry_runout else y + (4 if jump else 2)
    flat_walk = ty == y and not (jump or swim)
    lower = 2 if unstick or ty != y else 1
    if snapshot is None:
        bottom = y - (2 if flat_walk else lower)
        snapshot = section_names(ex.client, ((x, h, z) for x, z in sorted(swept) for h in range(bottom, top)),
                                 max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, reason="短控扫掠体积与候选下层支撑批量扫描")
    _read_names(ex, [(x, h, z) for x, z in sorted(swept) for h in range(y - lower, top)], names, snapshot)
    if dry_runout:
        # Solidity alone does not certify the dry runway's safe floor material.
        opaque_floors = [(x, ty - 1, z) for x, z in sorted(swept)
                         if ((x, z) == (tx, tz) or (x - tx) * sx + (z - tz) * sz > 0)
                         and names[x, ty - 1, z] == OCCLUDED]
        for cell in opaque_floors:
            names.pop(cell)
        _read_names(ex, opaque_floors, names, {})
    start_cols = _sweep(pos) if flat_walk or unstick or ty < y else ()
    left_side_obstacle = False
    for x, z in swept:
        tread = landing is not None and (x, z) == (tx, tz)
        past = (x - tx) * sx + (z - tz) * sz > 0
        lip = tread or past
        fy = ty if lip else y
        floor, feet, head = (names[x, h, z] for h in (fy - 1, fy, fy + 1))
        if protected_fn and (x, z) != (ix, iz) and any(protected_fn([x, h, z]) for h in (fy, fy + 1)):
            return False
        leaving_side = (not lip and (x, z) in start_cols
                        and ((ix - x) * dx > 0 or (iz - z) * dz > 0))
        if ((unstick or ty < y) and leaving_side and _full(feet) and head in _OPEN
                and (not jump or names[x, y + 2, z] in _OPEN)):
            # Leaving an already-overlapped solid side (e.g. the leaf that held an
            # off-center stance). The footprint moves monotonically away from it.
            continue
        if dry_runout and lip and (not _full(floor) or not is_safe_solid_floor(floor)
                                  or any(names[x, h, z] not in _OPEN for h in range(fy, fy + 4))):
            return False
        # The next full riser can stop the pulse but cannot replace the intended landing.
        backstop = past and ty != y and _full(floor) and _full(feet)
        if jump:
            upper, roof = names[x, y + 2, z], names[x, y + 3, z]
            clear = _SWIM_CLEAR if swim and not lip else (_WALK_CLEAR if shallow_shore and tread else _OPEN)
            if upper not in clear and not ((backstop or unstick) and _full(upper)):
                return False
            if roof not in clear and (dry_runout or not _full(roof)):
                return False
        if swim and not lip:
            if not ((_full(floor) or floor in _WATER) and feet in _SWIM_CLEAR and head in _SWIM_CLEAR):
                return False
        elif backstop:
            if head not in _OPEN and not _full(head):
                return False
        else:
            # Air above a verified one-block-lower floor is not a pit; never look through fluid.
            shallow = (unstick or (ty < y and not lip) or (past and ty == y + 1 and not swim)) and (
                floor in _OPEN and _full(names[x, fy - 2, z])
            )
            feet_clear = feet in (_WALK_CLEAR if not jump or (shallow_shore and tread) else _OPEN) or (
                feet in CONTACT_FIRE_BLOCKS and (x, fy, z) in leaving_fire
            )
            head_clear = head in (_WALK_CLEAR if shallow_shore and tread else _OPEN) or (
                head in CONTACT_FIRE_BLOCKS and (x, fy + 1, z) in leaving_fire
            )
            if (flat_walk and not unstick and leaving_side and floor in _OPEN
                    and feet_clear and head_clear):
                # Check the lower supports in one batch after the rest of the sweep passes.
                shallow_side_floors.append((x, y - 2, z))
                shallow = True
            if not (_full(floor) or shallow):
                return False
            if not (feet_clear and head_clear):
                # Ignore only known solid occupancy being left behind, not the
                # support, fluids or unknown blocks in the swept footprint.
                if not (flat_walk and leaving_side
                        and (feet_clear or _full(feet) or feet == "crafting_table")
                        and (head_clear or _full(head) or head == "crafting_table")):
                    return False
                left_side_obstacle = True
            if ty < y and lip and names[x, y + 1, z] not in _OPEN:
                return False
    if shallow_side_floors:
        _read_names(ex, shallow_side_floors, names, snapshot)
        if not all(_full(names[cell]) for cell in shallow_side_floors):
            return False
        card_hit("C-462", "平地短控远离擦边侧格，已确认低一格实底")
    if left_side_obstacle:
        card_hit("C-457", "平地短控离开起点擦边实体格，仍核验扫过区承重")
    return True


def _pulse(ex: Executor, reason: str, **keys) -> Generator[dict, None, bool]:
    try:
        result = ex.control(**keys)  # Blocking is the default even before v1.3.14.
    except (ApiError, Replan) as err:
        code, _ = failure(err)
        yield rec("control", reason=reason, error_code=code, **keys)
        if code == "unsupported_api" and "抢占" not in str(err):
            return False
        raise
    yield rec("control", result, reason=reason, **keys)
    if result.get("interrupted_by"):
        raise Replan("/control 被中断") from ApiError("interrupted", str(result["interrupted_by"]))
    return True


def _release(ex: Executor) -> Generator[dict, None, None]:
    # Blocking control releases its keys even on abort. Clear residual holds on v1.3.14+;
    # never send a cleanup action from a cancelled generator over the safety owner.
    try:
        result = ex.control(wait=False)
    except (ApiError, Replan) as err:
        code, _ = failure(err)
        yield rec("control", wait=False, error_code=code)
        if code not in ("bad_args", "unsupported_api") or "抢占" in str(err):
            raise
    else:
        yield rec("control", result, wait=False)
        if result.get("interrupted_by"):
            raise Replan("/control 松键被中断") from ApiError("interrupted", str(result["interrupted_by"]))


def _after_jump(ex: Executor, state: State, pos: Pos) -> tuple[dict, Pos | None]:
    st, after = _observe(ex, state)
    if after and st.get("on_ground") in (False, 0) and _unit(pos, after)[2] >= 0.25:
        # A shortened pulse may end midair. Observe once more after falling onto the tread.
        time.sleep(0.25)
        return _observe(ex, state)
    return st, after


def stair_face_distance(pos: Pos, start: Cell, direction: tuple[int, int]) -> float:
    dx, dz = direction
    return 0.5 - dx * (pos[0] - start[0] - 0.5) - dz * (pos[2] - start[2] - 0.5)


def _rise_heading(pos: Pos, target: Cell, *, swim: bool = False,
                  min_face_distance: float = _HALF_WIDTH) -> tuple[float, float] | None:
    start = block_cell(pos)
    tx, ty, tz = target
    sx, sz = tx - start[0], tz - start[2]
    if abs(sx) + abs(sz) != 1:
        return None
    dx, dz, dist = _unit(pos, (tx + 0.5, ty, tz + 0.5))
    if dist > 1.65 or (not swim and stair_face_distance(pos, start, (sx, sz)) < min_face_distance):
        return None
    return dx, dz


def _rise_direction(ex: Executor, pos: Pos, target: Cell, *, swim: bool = False, sneak: bool = False,
                    protected_fn: Protect = None, seen: dict[Cell, str] | None = None,
                    reach: float | None = None, min_face_distance: float = _HALF_WIDTH,
                    snapshot: dict[Cell, str] | None = None) -> tuple[float, float] | None:
    heading = _rise_heading(pos, target, swim=swim, min_face_distance=min_face_distance)
    distance = reach if reach is not None else (1.6 if sneak else 2.0)
    if heading is None or not _guard(ex, pos, *heading, distance, landing=target, swim=swim, jump=True,
                                    protected_fn=protected_fn, seen=seen, snapshot=snapshot):
        return None
    return heading


def stair_recenter_target(ex: Executor, pos: Pos, target: Cell) -> tuple[float, float, float] | None:
    """Try the same-cell walk only if both it and the centered takeoff are safe."""
    x, y, z = block_cell(pos)
    center = (x + 0.5, float(y), z + 0.5)
    dx, dz, dist = _unit(pos, center)
    names: dict[Cell, str] = {}
    if target[1] != y + 1 or dist <= 0.15:
        return None
    rise_dx, rise_dz = target[0] - x, target[2] - z
    if abs(rise_dx) + abs(rise_dz) != 1:
        return None
    cols = _sweep(pos, dx, dz, dist, half_width=_BODY_HALF_WIDTH)
    snapshot = {}
    if has_terrain_view(ex.client):
        takeoff = _sweep(center, rise_dx, rise_dz, 2.0)
        cells = ((sx, h, sz) for sx, sz in sorted(takeoff | cols)
                 for h in (range(y - 2, y + 4) if (sx, sz) in takeoff else (y - 1, y, y + 1)))
        snapshot = section_names(ex.client, cells, max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S,
                                 reason="回中走廊及居中起跳踏面合并扫描")
    if _rise_direction(ex, center, target, seen=names, snapshot=snapshot) is None:
        return None
    # The centered footprint is entirely in (x, z). Moving straight inward
    # cannot enter a new outer column; keep checking body clearance in all of them.
    _read_names(ex, [(sx, h, sz) for sx, sz in sorted(cols) for h in (y - 1, y, y + 1)], names, snapshot)
    leaving_unsupported_edge = False
    for sx, sz in cols:
        if names[sx, y, sz] not in _OPEN or names[sx, y + 1, sz] not in _OPEN:
            return None
        if _full(names[sx, y - 1, sz]):
            continue
        # The current cell still needs full support. An outer column may lack it
        # only when the movement is strictly inward on every axis it overlaps.
        if ((sx, sz) == (x, z)
                or (sx != x and (sx - x) * dx >= 0)
                or (sz != z and (sz - z) * dz >= 0)):
            return None
        leaving_unsupported_edge = True
    if leaving_unsupported_edge:
        card_hit("C-386", "保留本格承重和净空，允许远离悬空边回中")
    return center


def _rise(ex: Executor, state: State, pos: Pos, target: Cell, *, reason: str, ms: int,
          swim: bool = False, sneak: bool = False, protected_fn: Protect = None,
          can_press: Callable[[Pos], bool] | None = None,
          confirm_landing: Callable[[], bool] | None = None,
          reach: float | None = None, short_fallback: bool = False,
          stop_on: StopOn = None) -> Generator[dict, None, bool | None]:
    """None: no safe press. False: attempted, but no verified landing."""
    # Scoped, recorded stairs keep their existing recentering and landing checks.
    min_face = _STAIR_BACKOFF_MIN_FACE if confirm_landing is None else _HALF_WIDTH
    initial_heading = _rise_heading(pos, target, swim=swim, min_face_distance=min_face)
    if initial_heading is None:
        return None
    start = x, y, z = block_cell(pos)
    sx, sz = direction = (target[0] - x, target[2] - z)
    face = stair_face_distance(pos, start, direction)
    distance = reach if reach is not None else (1.6 if sneak else 2.0)
    lanes = [(*initial_heading, distance)]
    if short_fallback:
        lanes.append((*initial_heading, _SHORT_STAIR_REACH))
    if not swim and face < _STAIR_TAKEOFF_MARGIN:
        lanes.append((-sx, -sz, 0.45 if face < _HALF_WIDTH else 0.35))
    snapshot = _scan_sweeps(ex, pos, lanes, range(-2, 4), dimension=state.st.get("dimension"),
                            reason="登阶前合并起跳路径和可能用到的微退路径")
    seen: dict[Cell, str] = {}
    heading = _rise_direction(ex, pos, target, swim=swim, sneak=sneak, protected_fn=protected_fn,
                              reach=reach, min_face_distance=min_face, seen=seen, snapshot=snapshot)
    shortened = heading is None and short_fallback
    if shortened:
        reach, ms = _SHORT_STAIR_REACH, _SHORT_STAIR_MS
        heading = _rise_direction(ex, pos, target, swim=swim, sneak=sneak, protected_fn=protected_fn,
                                  reach=reach, min_face_distance=min_face, seen=seen, snapshot=snapshot)
    if heading is None or (can_press is not None and not can_press(pos)):
        return None
    if not swim:
        if face < _STAIR_TAKEOFF_MARGIN:
            scope = state.world_scope()
            yaw = math.atan2(-sx, -sz)
            for attempt in range(2):
                # Sneak may overhang a verified lower tread; the current cell still needs full support.
                flush = face < _HALF_WIDTH
                backoff_ms, backoff_reach = (240, 0.45) if flush else (150, 0.35)
                seen.clear()
                if attempt:
                    snapshot = _scan_sweeps(ex, pos, ((-sx, -sz, backoff_reach),), range(-2, 2),
                                            dimension=st.get("dimension"), reason="微退后重新观察第二次微退路径")
                if (not _guard(ex, pos, -sx, -sz, backoff_reach, unstick=True,
                               protected_fn=protected_fn, seen=seen, snapshot=snapshot)
                        or not _full(seen[x, y - 1, z])):
                    return False if attempt else None
                if flush:
                    card_hit("C-440", "核验贴面退路后用 240ms 潜行拉开起跳距离")
                if attempt:
                    if can_press is not None and not can_press(pos):
                        return False
                    card_hit("C-440", "首次微退有进展但仍贴阶，复核退路后补退一次")
                card_hit("C-408", "贴近干地台阶，先沿已核验的退路潜行微退")
                if not (yield from _pulse(ex, "stair_backoff", back=True, sneak=True,
                                          yaw=yaw, ms=backoff_ms,
                                          stop_on=stop_on() if stop_on is not None else ("hurt", "death"))):
                    return False
                st, pos = _observe(ex, state)
                if (pos is None or state.world_scope() != scope or not st.get("on_ground") or not _dry(st)
                        or block_cell(pos) != start):
                    return False
                next_face = stair_face_distance(pos, start, direction)
                if next_face >= _STAIR_TAKEOFF_MARGIN:
                    break
                if confirm_landing is not None or next_face < _HALF_WIDTH or next_face <= face:
                    return False
                face = next_face
            else:
                return False
            heading = _rise_direction(ex, pos, target, sneak=sneak, protected_fn=protected_fn, reach=reach)
            if heading is None or (can_press is not None and not can_press(pos)):
                return False
    dx, dz = heading
    stop = {"stop_on": stop_on()} if stop_on is not None else {"stop_on": ("death",)} if swim else {}
    if shortened:
        card_hit("C-440", "默认登阶扫区受阻，核验较短扫区后用 250ms 登阶")
    if not (yield from _pulse(ex, reason, forward=True, jump=True, yaw=math.atan2(-dx, -dz), sneak=sneak, ms=ms, **stop)):
        return False
    yield from _release(ex)
    if confirm_landing is not None:
        if not confirm_landing():
            return False
        x, y, z = target
        floor, head = (x, y - 1, z), (x, y + 1, z)
        names: dict[Cell, str] = {}
        cells = [floor, target, head]
        snapshot = section_names(ex.client, cells, max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S,
                                 dimension=state.st.get("dimension"),
                                 reason="登阶松键后重新核验落点承重和净空")
        _read_names(ex, cells, names, snapshot)
        return _full(names[floor]) and names[target] in _OPEN and names[head] in _OPEN
    st, after = _after_jump(ex, state, pos)
    return bool(after and st.get("on_ground") and _dry(st) and block_cell(after) == target)


def _unstick_heading(ex, pos, dest, dimension, protected_fn, *, walk_only):
    ux, uz, _ = _unit(pos, dest) if dest is not None else (0, 0, 0)
    seen: dict[Cell, str] = {}
    directions = sorted(_DIRECTIONS, key=lambda d: -(d[0] * ux + d[1] * uz)) if dest is not None else _DIRECTIONS
    heights = range(-2, 2) if walk_only else range(-2, 4)
    snapshot = _scan_sweeps(ex, pos, ((dx, dz, 2.15) for dx, dz in directions), heights,
                            reason="批量核验脱困方向的扫掠区", dimension=dimension)
    return next(((dx, dz) for dx, dz in directions
                 if _guard(ex, pos, dx, dz, 2.15, jump=not walk_only, unstick=not walk_only,
                           protected_fn=protected_fn, seen=seen, snapshot=snapshot)), None)


def can_walk_unstick(ex: Executor, st: dict, *, protected_fn: Protect = None) -> bool:
    return available(ex) and _unstick_heading(
        ex, st["pos"], None, st.get("dimension"), protected_fn, walk_only=True,
    ) is not None


def control_unstick(ex: Executor, state: State, dest: Pos | None = None, *, protected_fn: Protect = None,
                    walk_only: bool = False) -> Flow:
    if not available(ex):
        return False
    st, pos = _observe(ex, state)
    if pos is None or not _dry(st) or (walk_only and not st.get("on_ground")):
        return False
    heading = _unstick_heading(ex, pos, dest, st.get("dimension"), protected_fn, walk_only=walk_only)
    if heading is None:
        return False
    dx, dz = heading
    if not (yield from _pulse(ex, "unstick", forward=True, jump=not walk_only,
                              yaw=math.atan2(-dx, -dz), ms=350)):
        return False
    yield from _release(ex)
    st, after = _observe(ex, state) if walk_only else _after_jump(ex, state, pos)
    return bool(after and st.get("on_ground") and _dry(st) and _unit(pos, after)[2] >= 0.30)


def control_step_to(ex: Executor, state: State, target_pos: Pos, *, sneak: bool = False,
                    max_steps: int = 4, protected_fn: Protect = None, stop_on: StopOn = None,
                    descent_from: Cell | None = None) -> Flow:
    if not available(ex):
        return False
    st, pos = _observe(ex, state)
    target = block_cell(target_pos)
    pressed = False
    for _ in range(max_steps):
        if pos is None or not st.get("on_ground") or not _dry(st):
            break
        current = block_cell(pos)
        height = target[1] - current[1]
        dx, dz, dist = _unit(pos, target_pos)
        perched = descent_from is not None and height == -1 and current[::2] == target[::2]
        if perched:
            # The center has crossed the lip but the body still overlaps the upper support.
            # Complete the press along the verified stair axis with a checked downhill runout.
            dx, dz = target[0] - descent_from[0], target[2] - descent_from[2]
            columns = {descent_from[::2], target[::2]}
            if descent_from[1] != current[1] or abs(dx) + abs(dz) != 1 or _sweep(pos) != columns:
                break
        if not height and dist <= 0.4:
            break
        if not pressed and height == 1:
            return bool((yield from _rise(ex, state, pos, target, reason="step_up", ms=375,
                                          sneak=sneak or bool(st.get("sneaking")), protected_fn=protected_fn,
                                          stop_on=stop_on)))
        if height not in (-1, 0) or dist > 3.05 or dist < 0.05:
            break
        if height == -1 and not perched and abs(target[0] - current[0]) + abs(target[2] - current[2]) != 1:
            break  # No diagonal drop or descent across multiple columns.
        slow = sneak or bool(st.get("sneaking"))
        seen: dict[Cell, str] = {}
        landing = target if height == -1 else None
        ms = 200 if perched else 300
        if height and slow:
            break  # Sneak would stop us at the upper edge.
        distances = (1.15,) if perched else (0.9, 0.65) if slow else (1.75, 1.15) if height else (1.75, 0.9, 0.65)
        snapshot = _scan_sweeps(ex, pos, ((dx, dz, max(dist, d)) for d in distances), range(-2, 2),
                                reason="同一步的快慢脉冲和下层支撑合并扫描", dimension=st.get("dimension"))
        if perched:
            if not _guard(ex, pos, dx, dz, 1.15, landing=landing,
                          protected_fn=protected_fn, seen=seen, snapshot=snapshot, descent_from=descent_from):
                break
        elif not slow and not _guard(ex, pos, dx, dz, max(dist, 1.75), landing=landing,
                                     protected_fn=protected_fn, seen=seen, snapshot=snapshot):
            if height:
                # Shorter press when the verified lower tread has limited runout.
                ms = 200
                if not _guard(ex, pos, dx, dz, max(dist, 1.15), landing=landing,
                              protected_fn=protected_fn, seen=seen, snapshot=snapshot):
                    break
            else:
                slow = True
        if slow and not _guard(ex, pos, dx, dz, max(dist, 0.9), protected_fn=protected_fn, seen=seen, snapshot=snapshot):
            ms = 200
            if not _guard(ex, pos, dx, dz, max(dist, 0.65), protected_fn=protected_fn, seen=seen, snapshot=snapshot):
                break
        before = pos
        stop = {"stop_on": stop_on()} if stop_on is not None else {}
        if not (yield from _pulse(ex, "step", forward=True, sneak=slow, yaw=math.atan2(-dx, -dz), ms=ms, **stop)):
            return False
        pressed = True
        st, pos = _observe(ex, state)
        if height or pos is None or _unit(pos, target_pos)[2] >= dist - 0.08:
            break
    if pressed:
        yield from _release(ex)
        st, pos = _after_jump(ex, state, before)
    return bool(pos and st.get("on_ground") and _dry(st) and block_cell(pos) == target
                and _unit(pos, target_pos)[2] <= 0.4)


def control_leave_fire(ex: Executor, state: State, st: dict, scope: tuple,
                       burning: frozenset[Cell]) -> Flow:
    """At most one press; only the already-overlapped fire is traversable."""
    if not available(ex) or not _dry(st) or st.get("in_vehicle"):
        return False
    pos = st["pos"]
    x, y, z = block_cell(pos)
    sides = sorted(((x + dx, y, z + dz) for dx, dz in _CARDINAL),
                   key=lambda c: math.hypot(c[0] + 0.5 - pos[0], c[2] + 0.5 - pos[2]))
    seen: dict[Cell, str] = {}
    headings = [(cell, *_unit(pos, (cell[0] + 0.5, y, cell[2] + 0.5))) for cell in sides]
    reaches = (1.1,) if st.get("sneaking") else (1.75, 1.1)
    snapshot = _scan_sweeps(ex, pos, ((dx, dz, max(dist, reach)) for _, dx, dz, dist in headings for reach in reaches),
                            range(-2, 2), reason="脱离接触火的四邻及快慢跑道合并扫描", dimension=st.get("dimension"))
    # Prefer normal walking with verified runout; sneak can stop at the edge of a narrow ledge.
    for sneak, ms, reach in ((False, 300, 1.75), (True, 450, 1.1)):
        if not sneak and st.get("sneaking"):
            continue
        for cell, dx, dz, dist in headings:
            tx, _, tz = cell
            if not _guard(ex, pos, dx, dz, max(dist, reach), seen=seen, leaving_fire=burning, snapshot=snapshot):
                continue
            if seen[cell] in CONTACT_FIRE_BLOCKS or seen[tx, y + 1, tz] in CONTACT_FIRE_BLOCKS:
                continue
            if not state.claim_fire_exit(scope, pos, cell):
                continue
            card_hit("C-227", "已核验干燥实底侧格后发送一次防坠短控")
            return (yield from _pulse(ex, "contact_fire", forward=True, sneak=sneak,
                                      yaw=math.atan2(-dx, -dz), ms=ms, stop_on=("death",)))
    return False


def control_climb_stair(ex: Executor, state: State, step_dir: tuple[int, int], *, steps: int = 1,
                        start_cell: Cell | None = None, can_press: Callable[[Pos], bool] | None = None,
                        confirm_landing: Callable[[], bool] | None = None,
                        narrow: bool = False, stop_on: StopOn = None) -> Generator[dict, None, bool | None]:
    """True on verified ascent, None on rejected takeoff, False on failed control.

    Known stairs may supply a scoped post-release observation and a pre-press gate.
    """
    if not available(ex) or step_dir not in _CARDINAL or steps < 1:
        return False
    dx, dz = step_dir
    for _ in range(steps):
        st, pos = _observe(ex, state)
        if pos is None or not st.get("on_ground") or not _dry(st):
            return None
        ix, y, iz = block_cell(pos)
        if start_cell is not None and (ix, y, iz) != start_cell:
            return None
        start_cell = None
        # Built treads always use the short pulse; natural treads shorten only
        # when the usual takeoff envelope is blocked, before issuing control.
        result = yield from _rise(
            ex, state, pos, (ix + dx, y + 1, iz + dz), reason="climb_stair", ms=_SHORT_STAIR_MS if narrow else 375,
            can_press=can_press, confirm_landing=confirm_landing, reach=_SHORT_STAIR_REACH if narrow else None,
            short_fallback=not narrow, stop_on=stop_on,
        )
        if result is not True:
            return result
    return True


def _shore_approach(ex: Executor, pos: Pos, shore: Cell, protected_fn: Protect, seen: dict[Cell, str], *,
                    runouts: tuple[float, ...], dimension: str | None):
    x, y, z = block_cell(pos)
    tx, ty, tz = shore
    if ty - y not in (0, 1) or max(abs(tx - x), abs(tz - z)) != 1:
        return None
    dx, dz, dist = _unit(pos, (tx + 0.5, ty, tz + 0.5))
    if dist > 1.85:
        return None
    near = min(dist + 0.35, 1.7)
    top = 5 if 7.5 in runouts and ty > y else 4
    snapshot = _scan_sweeps(ex, pos, ((dx, dz, r) for r in (near, *runouts)), range(-2, top),
                            reason="合并近岸前跳路径与候选的岸上延伸跑道", dimension=dimension)
    if not _guard(ex, pos, dx, dz, near, landing=shore, swim=True, jump=True,
                  protected_fn=protected_fn, seen=seen, snapshot=snapshot):
        return None
    return dx, dz, snapshot


def control_shore_climb(ex: Executor, state: State, shore_cell: Cell, *, protected_fn: Protect = None,
                        inland: bool = False) -> Generator[dict, None, bool | None]:
    """Shore is the dry feet cell. None means no control action was sent."""
    if not available(ex):
        return None
    st, pos = _observe(ex, state)
    if pos is None or not _wet(st) or st.get("in_lava") or st.get("dimension_changing"):
        return None
    scope = state.world_scope()
    seen: dict[Cell, str] = {}
    needs_float = pos[1] < shore_cell[1] - 0.35
    if needs_float and shore_cell[1] == math.floor(pos[1]) + 1 and shallow_water_cell(ex, st) is not None:
        # A grounded swimmer can push into the bank during the jump. Waiting
        # for the float receipt first can miss the entire window above the lip.
        return (yield from _jump_to_shallow_bank(ex, state, pos, shore_cell, protected_fn=protected_fn))
    runouts = (7.5, 4.5) if inland else (4.5,)
    approach = _shore_approach(ex, pos, shore_cell, protected_fn, seen,
                              runouts=() if needs_float else runouts, dimension=st.get("dimension"))
    if approach is None:
        return None
    if needs_float:
        if (not _can_surface_jump(ex, pos, _SWIM_CLEAR, half_width=_BODY_HALF_WIDTH,
                                  snapshot=approach[2], seen=seen)
                or state.world_scope() != scope):
            return None
        card_hit("C-365", "登岸脚位偏低，先只按跳上浮 450ms")
        if not (yield from _pulse(ex, "shore_float", jump=True, ms=450, stop_on=("death",))):
            return False
        st, raised = _observe(ex, state)
        if (raised is None or raised[1] <= pos[1] or state.world_scope() != scope
                or st.get("in_lava") or st.get("dimension_changing")):
            return False
        pos = raised
        seen.clear()
        approach = _shore_approach(ex, pos, shore_cell, protected_fn, seen,
                                  runouts=runouts, dimension=st.get("dimension"))
        if approach is None:
            return False
    dx, dz, snapshot = approach
    # Bound the longer press (and coast after release) by an observed dry runway.
    if inland and _guard(ex, pos, dx, dz, 7.5, landing=shore_cell, swim=True, jump=True,
                         protected_fn=protected_fn, seen=seen, dry_runout=True, snapshot=snapshot):
        ms = 1250
        card_hit("C-367", "已核验岸内连续净空与实底，持续前跳 1.25 秒")
    elif _guard(ex, pos, dx, dz, 4.5, landing=shore_cell, swim=True, jump=True,
                protected_fn=protected_fn, seen=seen, snapshot=snapshot):
        ms = 850
        card_hit("C-379", "确认岸内净空及承重后延长前跳")
    else:
        ms = 500
    if state.world_scope() != scope:
        return False if needs_float else None
    x, _, z = block_cell(pos)
    if x != shore_cell[0] and z != shore_cell[2]:
        card_hit("C-365", "已核验对角相邻岸格和两侧净空，向岸前跳")
    if not (yield from _pulse(ex, "shore_climb", forward=True, jump=True, yaw=math.atan2(-dx, -dz),
                              ms=ms, stop_on=("death",))):
        return False
    yield from _release(ex)
    st, after = _after_jump(ex, state, pos)
    if (after is None or state.world_scope() != scope or st.get("dimension_changing")
            or (not inland and block_cell(after) != shore_cell) or not on_dry_ground(ex, st)):
        return False
    if _unit(pos, after)[2] < 0.05 or after[1] < shore_cell[1]:
        card_hit("C-365", "干地水平位移或高度不足，不确认登岸")
        return False
    return True


def _swim_lane(ex: Executor, pos: Pos, dx: float, dz: float, reach: float, *,
               seen: dict[Cell, str] | None = None, snapshot: dict[Cell, str] | None = None) -> bool:
    y = math.floor(pos[1])
    cols = _sweep(pos, dx, dz, reach, half_width=_BODY_HALF_WIDTH)
    names = {} if seen is None else seen
    _read_names(ex, [(x, h, z) for x, z in sorted(cols) for h in range(y - 1, y + 3)], names, snapshot)
    for x, z in cols:
        floor, feet, head, upper = (names[x, h, z] for h in range(y - 1, y + 3))
        # Stay in observed water, including when the jumper's feet briefly clear the surface.
        if not ((floor in _WATER and feet in _SWIM_CLEAR) or (_full(floor) and feet in _WATER)):
            return False
        if head not in _SWIM_CLEAR or upper not in _SWIM_CLEAR:
            return False
    return True


def control_shore_slide(ex: Executor, state: State, blocked_shore: Cell) -> Generator[dict, None, bool | None]:
    """One guarded side swim. None means no press, False means no verified slide."""
    if not available(ex):
        return None
    st, pos = _observe(ex, state)
    if (pos is None or not st.get("in_water") or st.get("submerged")
            or st.get("in_lava") or st.get("dimension_changing")):
        return None
    x, y, z = blocked_shore
    ux, uz, dist = _unit(pos, (x + 0.5, y, z + 0.5))
    if dist < 0.05:
        return None
    tx, tz = -uz, ux
    scope = state.world_scope()
    seen: dict[Cell, str] = {}
    directions = (
        (tx, tz, 1), (-tx, -tz, -1),
        ((tx - ux) * _DIAG, (tz - uz) * _DIAG, 1),
        ((-tx - ux) * _DIAG, (-tz - uz) * _DIAG, -1),
    )
    snapshot = _scan_sweeps(ex, pos, ((dx, dz, 2.5) for dx, dz, _ in directions), range(-1, 3),
                            half_width=0.30 - 1e-9, reason="登岸换向的候选水道合并扫描", dimension=st.get("dimension"))
    for dx, dz, side in directions:
        if not _swim_lane(ex, pos, dx, dz, 2.5, seen=seen, snapshot=snapshot):
            continue
        if state.world_scope() != scope:
            return None
        card_hit("C-365", "沿已核验的切向或外斜水道短移换岸")
        if not (yield from _pulse(ex, "shore_slide", forward=True, jump=True, yaw=math.atan2(-dx, -dz),
                                  ms=700, stop_on=("hurt", "death"))):
            return False
        st, after = _observe(ex, state)
        if after is None or state.world_scope() != scope or st.get("in_lava") or st.get("dimension_changing"):
            return False
        lateral = (after[0] - pos[0]) * tx + (after[2] - pos[2]) * tz
        return side * lateral >= 0.4
    return None


def control_swim_along_shore(
    ex: Executor, state: State, shore_cell: Cell, *, max_steps: int,
) -> Generator[dict, None, tuple[int, bool]]:
    """Swim to the next bank segment; return pulses spent and verified lateral progress."""
    if not available(ex):
        return 0, False
    st, start = _observe(ex, state)
    if start is None or not _wet(st) or st.get("in_lava"):
        return 0, False
    x, _, z = block_cell(start)
    sx, sz = shore_cell[0] - x, shore_cell[2] - z
    tangents = ((0, -1), (0, 1)) if abs(sx) >= abs(sz) else ((-1, 0), (1, 0))
    snapshot = _scan_sweeps(ex, start, ((dx, dz, 12.0) for dx, dz in tangents), range(-1, 3),
                            half_width=0.30 - 1e-9, reason="换岸段的双向水道合并扫描", dimension=st.get("dimension"))
    seen: dict[Cell, str] | None = {} if snapshot else None
    heading = next(((dx, dz) for dx, dz in tangents
                    if _swim_lane(ex, start, dx, dz, 12.0, seen=seen, snapshot=snapshot)), None)
    if heading is None:
        return 0, False
    dx, dz = heading
    yaw = math.atan2(-dx, -dz)
    dim, pos, progress = st.get("dimension"), start, 0.0
    for used in range(1, max_steps + 1):
        ms, reach = (1500, 5.0) if progress < 8.0 else (750, 2.5)
        if used > 1 and not _swim_lane(ex, pos, dx, dz, reach):
            return used - 1, False
        if used == 1:
            card_hit("C-379", "两次未登岸，沿已观测水道切线换岸段")
        if not (yield from _pulse(ex, "shore_tangent", forward=True, jump=True, yaw=yaw,
                                  ms=ms, stop_on=("death",))):
            return used, False
        st, pos = _observe(ex, state)
        if pos is None or st.get("dimension") != dim or not _wet(st) or st.get("in_lava"):
            return used, False
        advanced = (pos[0] - start[0]) * dx + (pos[2] - start[2]) * dz
        if 10.0 <= advanced <= 15.0:
            card_hit("C-367", "实测侧游 10–15 格，改从新岸段登岸")
            return used, True
        if advanced - progress < 0.2 or advanced > 15.0:
            return used, False
        progress = advanced
    return max_steps, False


def _surface_bank_rise(floor: str, lip: str, head: str) -> int:
    if floor == OCCLUDED or not (_full(floor) and is_safe_solid_floor(floor)):
        return 0
    if lip in _WALK_CLEAR and head in _OPEN:
        return 1
    # A raised bank needs a solid base at the waterline, not a shelf one
    # block above open water that an ordinary swimmer cannot climb back onto.
    if lip != OCCLUDED and _full(lip) and is_safe_solid_floor(lip) and head in _WALK_CLEAR:
        return 2
    return 0


def _surface_lane(ex: Executor, pos: Pos, dx: float, dz: float, reach: float, water_y: int,
                  seen: dict[Cell, str], *, dimension: str | None) -> tuple[bool, bool]:
    """Check the entire footprint for open surface water or a supported low bank."""
    cols = _sweep(pos, dx, dz, reach)
    heights = range(water_y, water_y + 5)
    _read_names(ex, [(x, y, z) for x, z in sorted(cols) for y in heights], seen,
                dimension=dimension, opaque=False)
    bank_ahead = False
    for x, z in cols:
        floor, lip, head, above, roof = (seen[x, y, z] for y in heights)
        if above not in _OPEN or roof not in _OPEN:
            return False, False
        if floor in _SURFACE_WATER and lip in _OPEN and head in _OPEN:
            continue
        if not _surface_bank_rise(floor, lip, head):
            return False, False
        bank_ahead |= (x + 0.5 - pos[0]) * dx + (z + 0.5 - pos[2]) * dz > 0
    return True, bank_ahead


def control_coastal_swim(ex: Executor, state: State, target: Pos, water_y: int, *,
                         permitted: Callable[..., bool], segments: int) -> Flow:
    """Cross a verified short lane to dry ground; retreat is never crossing success."""
    if not available(ex) or segments < 1:
        return False
    epoch = ex._preempt_epoch
    st, origin = _observe(ex, state)
    scope, server, dimension = state.world_scope(), st.get("server"), st.get("dimension")

    def check_context(snapshot: dict) -> None:
        if (ex._preempt_epoch != epoch or state.world_scope() != scope
                or snapshot.get("server") != server):
            raise Replan("渡水被抢占或世界已变化")

    def allowed(snapshot: dict, *, in_progress: bool, retreat: bool) -> bool:
        check_context(snapshot)
        return (
            snapshot.get("alive") is not False and snapshot.get("ready") is not False
            and not any(snapshot.get(k) for k in ("in_lava", "in_vehicle", "dimension_changing"))
            and permitted(snapshot, in_progress=in_progress, retreat=retreat)
        )

    if origin is None or not allowed(st, in_progress=False, retreat=False):
        return False
    started_wet = _wet(st)
    if not started_wet:
        dry_launch = water_y + 1 <= origin[1] <= water_y + 2 and on_dry_ground(ex, st)
        check_context(state.st)
        if not dry_launch:
            return False

    dx, dz, distance = _unit(origin, target)
    tx, ty, tz = block_cell(target)
    if not 0.45 <= distance <= 16 or ty - water_y not in (1, 2):
        return False
    preflight: dict[Cell, str] = {}
    safe, _ = _surface_lane(ex, origin, dx, dz, distance, water_y, preflight, dimension=dimension)
    check_context(state.st)
    if (not safe or _surface_bank_rise(*(preflight[tx, water_y + h, tz] for h in range(3))) != ty - water_y
            or not any(name in _SURFACE_WATER for (x, y, z), name in preflight.items() if y == water_y)):
        card_hit("C-435", "未确认完整短渡走廊与有支撑的低岸，不下水")
        return False

    pos = origin
    entered = started_wet
    marked_transient = False
    trail: list[Pos] = []

    def travel(*, retreat: bool) -> Generator[dict, None, bool | None]:
        nonlocal st, pos, entered, marked_transient
        reason = "coastal_return" if retreat else "coastal_swim"
        first_press = True
        still = lifts = 0
        for _ in range(segments):
            if pos is None:
                return False
            segment_start = pos
            for _ in range(24):
                if (pos is None or not water_y - 1.8 <= pos[1] <= water_y + 2
                        or not allowed(st, in_progress=entered, retreat=retreat)):
                    return False
                remaining = 20 - _unit(segment_start, pos)[2]
                if remaining < 1.7:
                    break
                if not entered and _unit(origin, pos)[2] >= 8:
                    return False
                wet = _wet(st)
                transient = entered and not wet and st.get("on_ground") is not True
                needs_lift = bool(st.get("submerged")) or pos[1] < water_y - 0.1
                lift = needs_lift
                # Prefer actual outbound positions, but validate the lane again in reverse.
                if retreat:
                    while trail and _unit(pos, trail[-1])[2] < 2.7:
                        trail.pop()
                dest = (trail[-1] if trail else origin) if retreat else target
                dx, dz, dist = _unit(pos, dest)
                bank = False
                if not lift:
                    reach, ms = (4.7, 900) if entered and remaining >= 4.7 else (2.7, 350)
                    if reach > remaining:
                        reach, ms = 1.7, 200
                    if dist < 0.45:
                        return False
                    seen = preflight if first_press and not retreat else {}
                    safe, bank = _surface_lane(ex, pos, dx, dz, reach, water_y, seen, dimension=dimension)
                    if not safe and reach > 1.7:
                        safe, bank = _surface_lane(ex, pos, dx, dz, 1.7, water_y, seen, dimension=dimension)
                        ms = 200
                    if not safe:
                        if retreat and trail:
                            trail.clear()  # Next try the direct heading to launch, also guarded.
                            continue
                        return False
                    ms = min(ms, 350) if bank else ms
                    lift = entered and bank and still == 1 and lifts == 0
                if lift:
                    if lifts >= 2 or not _can_surface_jump(ex, pos, _SWIM_CLEAR, dimension=dimension):
                        return False
                    ms = 450
                yaw = math.atan2(-dx, -dz)
                if not allowed(state.st, in_progress=entered, retreat=retreat):
                    return False
                before = pos
                if first_press:
                    if retreat:
                        card_hit("C-435", "渡水失败后执行已核实的回撤控制")
                    else:
                        card_hit("C-435", "核实水面走廊后跳跃离岸或续游")
                    first_press = False
                if not marked_transient and (transient or needs_lift):
                    card_hit("C-435", "短时沉水或浮空后继续上浮渡水")
                    marked_transient = True
                try:
                    if not (yield from _pulse(ex, reason, forward=not lift, jump=True, sneak=False,
                                              yaw=yaw, pitch=0, stop_on=("hurt", "death"), ms=ms)):
                        return None  # Unsupported /control cannot retreat either.
                except (ApiError, Replan) as err:
                    check_context(state.st)
                    if failure(err)[0] not in ("timeout", "network"):
                        raise  # Injury, death and preemption belong to Safety.
                    # Executor has stopped the ambiguous press. Reobserve, never reissue it.
                    st, pos = _observe(ex, state)
                    check_context(st)
                    if pos is None or (not entered and not _wet(st) and st.get("on_ground") is True):
                        raise
                    entered |= _wet(st)
                    card_hit("C-435", "渡水短控回执丢失，按实测站位中止前进并尝试回撤")
                    return False
                check_context(state.st)
                st, pos = _observe(ex, state)
                check_context(st)
                if pos is None:
                    return False
                if not entered and not _wet(st) and st.get("on_ground") is False and pos[1] > water_y + 2:
                    # A launch jump can be sampled above the water window before touching water.
                    st, pos = _after_jump(ex, state, before)
                    check_context(st)
                    if pos is None:
                        return False
                entered |= _wet(st)
                if entered and not _wet(st) and st.get("on_ground") is True:
                    return (retreat or _unit(pos, target)[2] < distance / 2) and on_dry_ground(ex, st)
                if not retreat and not started_wet and _unit(trail[-1] if trail else origin, pos)[2] >= 2.7:
                    trail.append(pos)
                if lift:
                    lifts += 1
                elif dist - _unit(pos, dest)[2] >= 0.12:
                    still = lifts = 0
                else:
                    still += 1
                    if still >= (3 if bank else 2):
                        return False
        return False

    crossed = yield from travel(retreat=False)
    check_context(state.st)
    if crossed:
        return True
    if crossed is False and not _wet(st) and st.get("on_ground") is False:
        from .reach import settle_dry_landing  # reach imports nav, which imports this module.

        st = settle_dry_landing(ex, state)
        check_context(st)
        pos = st.get("pos")
        if not entered and _wet(st):
            entered = True
            card_hit("C-435", "离岸时一度报干，确认随后落水再按水中状态回撤")
    if (crossed is False and not started_wet and entered and pos is not None
            and (_wet(st) or st.get("on_ground") is not True)):
        yield from travel(retreat=True)
        check_context(state.st)
    return False


def control_flee_burst(ex: Executor, state: State, threat_pos: Pos, *, steps: int = 2,
                       direction: tuple[float, float] | None = None) -> Flow:
    if not available(ex):
        return False
    st, pos = _observe(ex, state)
    pressed = progressed = False
    for _ in range(steps):
        if pos is None or not st.get("on_ground") or not _dry(st) or st.get("blocking") or st.get("sneaking"):
            break
        ux, uz, dist = _unit(pos, threat_pos)
        seen: dict[Cell, str] = {}
        candidates = sorted(
            (d for d in _DIRECTIONS if d[0] * ux + d[1] * uz < -0.01
             and (direction is None or d[0] * direction[0] + d[1] * direction[1] >= 0.7)),
            key=lambda d: d[0] * ux + d[1] * uz,
        )
        snapshot = _scan_sweeps(ex, pos, ((dx, dz, 4.5) for dx, dz in candidates), range(-1, 4),
                                reason="撤离候选的冲刺跳跑道合并扫描", dimension=st.get("dimension"))
        for dx, dz in candidates:
            # Sprint-jump can coast beyond the first two cells after releasing the keys.
            if _guard(ex, pos, dx, dz, 4.5, jump=True, seen=seen, snapshot=snapshot):
                break
        else:
            break
        if not (yield from _pulse(ex, "flee", forward=True, sprint=True, jump=True, ms=450,
                                  yaw=math.atan2(-dx, -dz), stop_on=("death",))):
            return False
        pressed = True
        st, pos = _after_jump(ex, state, pos)
        if pos is None or not _dry(st):
            progressed = False
            break
        if _unit(pos, threat_pos)[2] < dist + 0.5:
            break
        progressed = True
    if pressed:
        yield from _release(ex)
        st, _ = _observe(ex, state)
    return progressed and st.get("alive") is not False and _dry(st)


def _surface_side_wall(pos: Pos, foot: Cell, read_name: Callable[[Cell], str]) -> bool:
    """A continuous bank beyond the nominal body, not a roof over open space."""
    x, y, z = foot
    return (x, z) not in _sweep(pos, half_width=_BODY_HALF_WIDTH) and all(
        _full(read_name((x, h, z))) for h in range(y, y + 4)
    )


def _can_surface_jump(ex: Executor, pos: Pos, allowed: set[str], *, half_width: float = _HALF_WIDTH,
                      allow_bank: bool = False, dimension: str | None = None,
                      snapshot: dict[Cell, str] | None = None,
                      seen: dict[Cell, str] | None = None) -> bool:
    y = block_cell(pos)[1]
    cols = sorted(_sweep(pos, half_width=half_width))
    heights = range(y, y + 4)
    cells = [(x, h, z) for x, z in cols for h in heights]
    names = {} if seen is None else seen
    if snapshot is None:
        snapshot = section_names(ex.client, cells, max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S,
                                 dimension=dimension, reason="流体上浮前核验四层头顶净空")
    _read_names(ex, cells, names, snapshot)
    bank = False
    for x, z in cols:
        if all(names[x, h, z] in allowed for h in heights):
            continue
        if not allow_bank or not _surface_side_wall(pos, (x, y, z), names.__getitem__):
            return False
        bank = True
    if bank:
        card_hit("C-482", "上浮净空通过：仅安全余量擦到整列实心岸墙")
    return True


def _shallow_floor(name: str) -> bool:
    return name != OCCLUDED and _full(name) and is_safe_solid_floor(name)


def shallow_water_cell(ex: Executor, st: dict) -> Cell | None:
    """A grounded, breathing swimmer on a verified one-block-deep bottom."""
    pos = st.get("pos")
    if (not isinstance(pos, (list, tuple)) or len(pos) != 3
            or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in pos)
            or st.get("in_water") is not True or st.get("on_ground") is not True
            or any(st.get(flag) for flag in ("submerged", "in_lava", "in_vehicle", "dimension_changing"))
            or st.get("ready") is False or st.get("alive") is False):
        return None
    x, y, z = cell = block_cell(pos)
    if pos[1] > y + 0.05:
        return None
    names: dict[Cell, str] = {}
    _read_names(ex, [(x, h, z) for h in range(y - 1, y + 3)], names,
                dimension=st.get("dimension"), opaque=False)
    if (_shallow_floor(names[x, y - 1, z]) and names[cell] in _SURFACE_WATER
            and all(names[x, h, z] in _WALK_CLEAR for h in (y + 1, y + 2))):
        return cell
    return None


def shallow_banks(ex: Executor, st: dict, water: Cell) -> dict[Cell, int]:
    """Dry feet cells on the four neighboring banks, with their height above the pool."""
    x, y, z = water
    columns = [(x + dx, z + dz) for dx, dz in _CARDINAL]
    names: dict[Cell, str] = {}
    _read_names(ex, [(a, h, b) for a, b in columns for h in range(y, y + 4)], names,
                dimension=st.get("dimension"), opaque=False)
    banks = {}
    for a, b in columns:
        if not _shallow_floor(names[a, y, b]):
            continue
        rise = 2 if _shallow_floor(names[a, y + 1, b]) else 1
        if all(names[a, y + rise + dh, b] in _WALK_CLEAR for dh in (0, 1)):
            banks[a, y + rise, b] = rise
    return banks


def _jump_to_shallow_bank(ex: Executor, state: State, pos: Pos, shore: Cell, *,
                          protected_fn: Protect = None) -> Generator[dict, None, bool | None]:
    from .reach import settle_dry_landing

    heading = _rise_heading(pos, shore, swim=True)
    if heading is None:
        return None
    x, y, z = shore
    seen: dict[Cell, str] = {}
    _read_names(ex, [(x, y - 1, z)], seen, dimension=state.st.get("dimension"), opaque=False)
    if not _shallow_floor(seen[x, y - 1, z]):
        return None
    dx, dz = heading
    distance = math.hypot(x + 0.5 - pos[0], z + 0.5 - pos[2])
    scope = state.world_scope(), state.connection_epoch
    if not _guard(ex, pos, dx, dz, distance, landing=shore, swim=True, jump=True,
                  protected_fn=protected_fn, seen=seen, shallow_shore=True):
        return None
    if (state.world_scope(), state.connection_epoch) != scope:
        return None
    card_hit("C-1598", "浅水朝岸边跳上岸")
    if not (yield from _pulse(ex, "shallow_shore_jump", forward=True, jump=True, yaw=math.atan2(-dx, -dz),
                              ms=450, stop_on=("death",))):
        return False
    st = settle_dry_landing(ex, state)
    return ((state.world_scope(), state.connection_epoch) == scope and on_dry_ground(ex, st)
            and st["pos"][1] >= y and _unit(pos, st["pos"])[2] >= 0.05)


def control_shallow_bank(
    ex: Executor, state: State, pos: Pos, banks: dict[Cell, int],
) -> Generator[dict, None, bool | None]:
    if not available(ex):
        return None
    shores = sorted((cell for cell, rise in banks.items() if rise == 1),
                    key=lambda c: math.hypot(c[0] + 0.5 - pos[0], c[2] + 0.5 - pos[2]))
    for shore in shores:
        result = yield from _jump_to_shallow_bank(ex, state, pos, shore)
        if result is not None:
            return result
    return None


def control_surface_jump(ex: Executor, state: State) -> Generator[dict, None, bool | None]:
    """None: no pulse; False: no confirmed shallow landing or vertical rise."""
    if not available(ex):
        return None
    st, pos = _observe(ex, state)
    if pos is None or _dry(st):
        return None
    if (water := shallow_water_cell(ex, st)) is not None:
        # This swimmer needs a horizontal exit or a step, not air.
        return (yield from control_shallow_bank(ex, state, pos, shallow_banks(ex, st, water)))
    in_lava = st.get("in_lava")
    allowed = _LAVA_CLEAR if in_lava else _SWIM_CLEAR
    if not _can_surface_jump(ex, pos, allowed, allow_bank=not in_lava, dimension=st.get("dimension")):
        return None
    if not (yield from _pulse(ex, "surface_jump", jump=True, ms=500, stop_on=("death",))):
        return False
    yield from _release(ex)
    after_st, after = _observe(ex, state)
    return bool(after and (_dry(after_st) or after[1] >= pos[1] + 0.2))
