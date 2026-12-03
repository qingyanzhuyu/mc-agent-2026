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
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, bare, is_clear_space, is_safe_solid_floor
from .mining import SOLID_SUPPORT
from .sightline import block_cell
from .voxel_cache import client_get_blocks_batch

if TYPE_CHECKING:
    from ..runtime import Executor, State

Pos = Sequence[float]
Cell = tuple[int, int, int]
Protect = Callable[[list[int]], bool] | None
Flow = Generator[dict, None, bool]
_CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAG = math.sqrt(0.5)
_DIRECTIONS = (*_CARDINAL, (_DIAG, _DIAG), (_DIAG, -_DIAG), (-_DIAG, _DIAG), (-_DIAG, -_DIAG))
_FULL = SOLID_SUPPORT.union(PLACEABLE_BLOCKS, {
    "bedrock", "obsidian", "netherrack", "soul_soil", "moss_block", "podzol", "grass_block",
    "rooted_dirt", "mycelium", "snow_block", "glass", "smooth_stone", "sand", "red_sand", "gravel",
})
_OPEN = AIR - {"void_air"}
_WATER = {"water", "flowing_water", "bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant"}
_SWIM_CLEAR = _OPEN | _WATER
_LAVA_CLEAR = _OPEN | {"lava", "flowing_lava"}
_WALK_CLEAR = _OPEN | PASSABLE_COVER
_HALF_WIDTH = 0.31
_STAIR_BACKOFF_MIN_FACE = 0.18
_STAIR_TAKEOFF_MARGIN = 0.48
_SHORT_STAIR_MS = 250
_SHORT_STAIR_REACH = 1.18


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


def _read_names(ex: Executor, cells: list[Cell], names: dict[Cell, str]) -> None:
    missing = [c for c in cells if c not in names]
    for cell, block in client_get_blocks_batch(ex.client, missing, use_cache=False).items():
        waterlogged = (block.get("properties") or {}).get("waterlogged") in (True, "true")
        names[cell] = "" if waterlogged else bare(block.get("name"))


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
    blocks = client_get_blocks_batch(ex.client, [feet, head, floor], use_cache=False)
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
    return name in _FULL or name.endswith(("_log", "_wood", "_leaves", "_wool", "_planks", "_concrete"))


def _guard(ex: Executor, pos: Pos, dx: float, dz: float, reach: float, *,
           landing: Cell | None = None, swim: bool = False, jump: bool = False,
           unstick: bool = False, protected_fn: Protect = None, seen: dict[Cell, str] | None = None,
           leaving_fire: frozenset[Cell] = frozenset(), dry_runout: bool = False) -> bool:
    ix, y, iz = block_cell(pos)
    tx, ty, tz = landing if landing is not None else (ix, y, iz)
    sx, sz = tx - ix, tz - iz
    swept = _sweep(pos, dx, dz, reach)
    names = {} if seen is None else seen
    shallow_side_floors: list[Cell] = []
    top = max(y + 4, ty + 4) if dry_runout else y + (4 if jump else 2)
    _read_names(ex, [(x, h, z) for x, z in sorted(swept)
                     for h in range(y - (2 if unstick or ty != y else 1), top)], names)
    flat_walk = ty == y and not (jump or swim)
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
            clear = _SWIM_CLEAR if swim and not lip else _OPEN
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
            feet_clear = feet in (_OPEN if jump else _WALK_CLEAR) or (
                feet in CONTACT_FIRE_BLOCKS and (x, fy, z) in leaving_fire
            )
            head_clear = head in _OPEN or (head in CONTACT_FIRE_BLOCKS and (x, fy + 1, z) in leaving_fire)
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
        _read_names(ex, shallow_side_floors, names)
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


def _rise_direction(ex: Executor, pos: Pos, target: Cell, *, swim: bool = False, sneak: bool = False,
                    protected_fn: Protect = None, seen: dict[Cell, str] | None = None,
                    reach: float | None = None, min_face_distance: float = _HALF_WIDTH) -> tuple[float, float] | None:
    start = block_cell(pos)
    tx, ty, tz = target
    sx, sz = tx - start[0], tz - start[2]
    if abs(sx) + abs(sz) != 1:
        return None
    dx, dz, dist = _unit(pos, (tx + 0.5, ty, tz + 0.5))
    if dist > 1.65 or (not swim and stair_face_distance(pos, start, (sx, sz)) < min_face_distance):
        return None
    if not _guard(ex, pos, dx, dz, reach if reach is not None else (2.0 if not sneak else 1.6), landing=target,
                  swim=swim, jump=True, protected_fn=protected_fn, seen=seen):
        return None
    return dx, dz


def stair_recenter_target(ex: Executor, pos: Pos, target: Cell) -> tuple[float, float, float] | None:
    """Try the same-cell walk only if both it and the centered takeoff are safe."""
    x, y, z = block_cell(pos)
    center = (x + 0.5, float(y), z + 0.5)
    dx, dz, dist = _unit(pos, center)
    names: dict[Cell, str] = {}
    if target[1] != y + 1 or dist <= 0.15 or _rise_direction(ex, center, target, seen=names) is None:
        return None
    # The centered footprint is entirely in (x, z). Moving straight inward
    # cannot enter a new outer column; keep checking body clearance in all of them.
    cols = _sweep(pos, dx, dz, dist, half_width=0.30 - 1e-9)
    _read_names(ex, [(sx, h, sz) for sx, sz in sorted(cols) for h in (y - 1, y, y + 1)], names)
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
          reach: float | None = None, short_fallback: bool = False) -> Generator[dict, None, bool | None]:
    """None: no safe press. False: attempted, but no verified landing."""
    # Scoped, recorded stairs keep their existing recentering and landing checks.
    min_face = _STAIR_BACKOFF_MIN_FACE if confirm_landing is None else _HALF_WIDTH
    seen: dict[Cell, str] = {}
    heading = _rise_direction(ex, pos, target, swim=swim, sneak=sneak, protected_fn=protected_fn,
                              reach=reach, min_face_distance=min_face, seen=seen)
    shortened = heading is None and short_fallback
    if shortened:
        reach, ms = _SHORT_STAIR_REACH, _SHORT_STAIR_MS
        heading = _rise_direction(ex, pos, target, swim=swim, sneak=sneak, protected_fn=protected_fn,
                                  reach=reach, min_face_distance=min_face, seen=seen)
    if heading is None or (can_press is not None and not can_press(pos)):
        return None
    if not swim:
        start = block_cell(pos)
        x, y, z = start
        sx, sz = direction = (target[0] - x, target[2] - z)
        face = stair_face_distance(pos, start, direction)
        if face < _STAIR_TAKEOFF_MARGIN:
            scope = state.world_scope()
            yaw = math.atan2(-sx, -sz)
            for attempt in range(2):
                # Sneak may overhang a verified lower tread; the current cell still needs full support.
                flush = face < _HALF_WIDTH
                backoff_ms, backoff_reach = (240, 0.45) if flush else (150, 0.35)
                seen.clear()
                if (not _guard(ex, pos, -sx, -sz, backoff_reach, unstick=True,
                               protected_fn=protected_fn, seen=seen)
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
                                          yaw=yaw, ms=backoff_ms, stop_on=("hurt", "death"))):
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
    stop = {"stop_on": ("death",)} if swim else {}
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
        _read_names(ex, [floor, target, head], names)
        return _full(names[floor]) and names[target] in _OPEN and names[head] in _OPEN
    st, after = _after_jump(ex, state, pos)
    return bool(after and st.get("on_ground") and _dry(st) and block_cell(after) == target)


def control_unstick(ex: Executor, state: State, dest: Pos | None = None, *, protected_fn: Protect = None) -> Flow:
    if not available(ex):
        return False
    st, pos = _observe(ex, state)
    if pos is None or not _dry(st):
        return False
    ux, uz, _ = _unit(pos, dest) if dest is not None else (0, 0, 0)
    seen: dict[Cell, str] = {}
    for dx, dz in sorted(_DIRECTIONS, key=lambda d: -(d[0] * ux + d[1] * uz)):
        if not _guard(ex, pos, dx, dz, 2.15, jump=True, unstick=True, protected_fn=protected_fn, seen=seen):
            continue
        if not (yield from _pulse(ex, "unstick", forward=True, jump=True, yaw=math.atan2(-dx, -dz), ms=350)):
            return False
        yield from _release(ex)
        st, after = _after_jump(ex, state, pos)
        return bool(after and st.get("on_ground") and _dry(st) and _unit(pos, after)[2] >= 0.30)
    return False


def control_step_to(ex: Executor, state: State, target_pos: Pos, *, sneak: bool = False,
                    max_steps: int = 4, protected_fn: Protect = None) -> Flow:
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
        if not height and dist <= 0.4:
            break
        if not pressed and height == 1:
            return bool((yield from _rise(ex, state, pos, target, reason="step_up", ms=375,
                                          sneak=sneak or bool(st.get("sneaking")), protected_fn=protected_fn)))
        if height not in (-1, 0) or dist > 3.05 or dist < 0.05:
            break
        if height == -1 and abs(target[0] - current[0]) + abs(target[2] - current[2]) != 1:
            break  # No diagonal drop or descent across multiple columns.
        slow = sneak or bool(st.get("sneaking"))
        seen: dict[Cell, str] = {}
        landing = target if height == -1 else None
        ms = 300
        if height and slow:
            break  # Sneak would stop us at the upper edge.
        if not slow and not _guard(ex, pos, dx, dz, max(dist, 1.75), landing=landing,
                                   protected_fn=protected_fn, seen=seen):
            if height:
                # Shorter press when the verified lower tread has limited runout.
                ms = 200
                if not _guard(ex, pos, dx, dz, max(dist, 1.15), landing=landing,
                              protected_fn=protected_fn, seen=seen):
                    break
            else:
                slow = True
        if slow and not _guard(ex, pos, dx, dz, max(dist, 0.9), protected_fn=protected_fn, seen=seen):
            ms = 200
            if not _guard(ex, pos, dx, dz, max(dist, 0.65), protected_fn=protected_fn, seen=seen):
                break
        before = pos
        if not (yield from _pulse(ex, "step", forward=True, sneak=slow, yaw=math.atan2(-dx, -dz), ms=ms)):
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
    # Prefer normal walking with verified runout; sneak can stop at the edge of a narrow ledge.
    for sneak, ms, reach in ((False, 300, 1.75), (True, 450, 1.1)):
        if not sneak and st.get("sneaking"):
            continue
        for cell in sides:
            tx, _, tz = cell
            dx, dz, dist = _unit(pos, (tx + 0.5, y, tz + 0.5))
            if not _guard(ex, pos, dx, dz, max(dist, reach), seen=seen, leaving_fire=burning):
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
                        narrow: bool = False) -> Generator[dict, None, bool | None]:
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
            short_fallback=not narrow,
        )
        if result is not True:
            return result
    return True


def _shore_direction(ex: Executor, pos: Pos, shore: Cell, protected_fn: Protect,
                     seen: dict[Cell, str]) -> tuple[float, float] | None:
    x, y, z = block_cell(pos)
    tx, ty, tz = shore
    if ty - y not in (0, 1) or max(abs(tx - x), abs(tz - z)) != 1:
        return None
    dx, dz, dist = _unit(pos, (tx + 0.5, ty, tz + 0.5))
    if dist > 1.85 or not _guard(ex, pos, dx, dz, min(dist + 0.35, 1.7),
                                landing=shore, swim=True, jump=True, protected_fn=protected_fn, seen=seen):
        return None
    return dx, dz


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
    heading = _shore_direction(ex, pos, shore_cell, protected_fn, seen)
    if heading is None:
        return None
    needs_float = pos[1] < shore_cell[1] - 0.35
    if needs_float:
        if (not _can_surface_jump(ex, pos, _SWIM_CLEAR, half_width=0.30 - 1e-9)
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
        heading = _shore_direction(ex, pos, shore_cell, protected_fn, seen)
        if heading is None:
            return False
    dx, dz = heading
    # Bound the longer press (and coast after release) by an observed dry runway.
    if inland and _guard(ex, pos, dx, dz, 7.5, landing=shore_cell, swim=True, jump=True,
                         protected_fn=protected_fn, seen=seen, dry_runout=True):
        ms = 1250
        card_hit("C-367", "已核验岸内连续净空与实底，持续前跳 1.25 秒")
    elif _guard(ex, pos, dx, dz, 4.5, landing=shore_cell, swim=True, jump=True,
                protected_fn=protected_fn, seen=seen):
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
               seen: dict[Cell, str] | None = None) -> bool:
    y = math.floor(pos[1])
    cols = _sweep(pos, dx, dz, reach, half_width=0.30 - 1e-9)
    names = {} if seen is None else seen
    _read_names(ex, [(x, h, z) for x, z in sorted(cols) for h in range(y - 1, y + 3)], names)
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
    for dx, dz, side in (
        (tx, tz, 1), (-tx, -tz, -1),
        ((tx - ux) * _DIAG, (tz - uz) * _DIAG, 1),
        ((-tx - ux) * _DIAG, (-tz - uz) * _DIAG, -1),
    ):
        if not _swim_lane(ex, pos, dx, dz, 2.5, seen=seen):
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
    heading = next(((dx, dz) for dx, dz in tangents if _swim_lane(ex, start, dx, dz, 12.0)), None)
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
        candidates = sorted(_DIRECTIONS, key=lambda d: d[0] * ux + d[1] * uz)
        for dx, dz in candidates:
            if dx * ux + dz * uz >= -0.01:
                continue
            if direction is not None and dx * direction[0] + dz * direction[1] < 0.7:
                continue
            # Sprint-jump can coast beyond the first two cells after releasing the keys.
            if _guard(ex, pos, dx, dz, 4.5, jump=True, seen=seen):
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


def _can_surface_jump(ex: Executor, pos: Pos, allowed: set[str], *, half_width: float = _HALF_WIDTH) -> bool:
    y = block_cell(pos)[1]
    names: dict[Cell, str] = {}
    _read_names(ex, [(x, h, z) for x, z in sorted(_sweep(pos, half_width=half_width)) for h in range(y, y + 4)], names)
    return all(name in allowed for name in names.values())


def control_surface_jump(ex: Executor, state: State) -> Flow:
    """Emergency vertical pulse in fluid, only under an observed open column."""
    if not available(ex):
        return False
    st, pos = _observe(ex, state)
    if pos is None or _dry(st):
        return False
    allowed = _LAVA_CLEAR if st.get("in_lava") else _SWIM_CLEAR
    if not _can_surface_jump(ex, pos, allowed):
        return False
    if not (yield from _pulse(ex, "surface_jump", jump=True, ms=500, stop_on=("death",))):
        return False
    yield from _release(ex)
    after_st, after = _observe(ex, state)
    return bool(after and (_dry(after_st) or after[1] >= pos[1] + 0.2))
