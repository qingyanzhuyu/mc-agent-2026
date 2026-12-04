"""One local dry retreat for ScoutIsland's safety-only dispatch (§3.4.1, §4.1)."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
import math
import time

from ..client import ApiError, RequestDeadlineExceeded, request_deadline
from ..runtime import Executor, Replan, State, safety_proximity_hostile
from .base import rec
from .block_table import BLOCK_TABLE, NAV_STATE_BLOCKS
from .escape import is_dry_landing
from .items import bare, is_clear_space, is_safe_solid_floor, standing_cells
from .mining import CARDINALS, matches_fluid
from .safety_escape import _is_number, _observed_threat, _valid_pos
from .sightline import Cell, block_cell
from .terrain_scan import READ_ONLY_TERRAIN_MAX_AGE_S, WATERLOGGABLE_OR_SNOW_PROPS, has_terrain_view, terrain_blocks

_PREFLIGHT_S = 0.4
_MAX_STEPS = 3


def scout_has_close_hostile(st: Mapping) -> bool:
    hostile = st.get("nearest_hostile") or {}
    return isinstance(hostile, Mapping) and _is_number(dist := hostile.get("dist")) and 0 <= dist <= 6


def _standable(blocks: Mapping[Cell, dict], cell: Cell) -> bool:
    x, y, z = cell
    floor = blocks.get((x, y - 1, z), {})
    name = bare(floor.get("name"))
    info = BLOCK_TABLE.get(name)
    # A masked, partial-height or waterlogged block cannot prove a walkable floor.
    if (info is None or info.collision != "block" or name in NAV_STATE_BLOCKS
            or not is_safe_solid_floor(floor) or matches_fluid(floor)):
        return False
    for part in (cell, (x, y + 1, z)):
        block = blocks.get(part, {})
        if bare(block.get("name")) == "void_air" or not is_clear_space(block) or matches_fluid(block):
            return False
    return True


def _local_landing(ex: Executor, st: dict, pos: tuple[float, float, float],
                   threat: tuple[float, float, float]) -> list[float] | None:
    x, y, z = block_cell(pos)
    hx, _, hz = threat
    initial = math.hypot(pos[0] - hx, pos[2] - hz)
    lanes = []
    for dx, dz in CARDINALS:
        lane = []
        clearance = initial
        for step in range(1, _MAX_STEPS + 1):
            cell = x + dx * step, y, z + dz * step
            distance = math.hypot(cell[0] + 0.5 - hx, cell[2] + 0.5 - hz)
            if distance <= clearance:
                break  # Don't approach the threat on the way to a better endpoint.
            lane.append((cell, distance - initial))
            clearance = distance
        if lane:
            lanes.append(lane)
    cells = tuple(standing_cells(cell for lane in lanes for cell, _ in lane))
    dim = st.get("dimension")
    client = ex.client
    # Reuse loaded evidence without waiting for a section fill. Only missing
    # proof for these immediate corridors may go to the batched point reader.
    names = (client.terrain_view.prefetch_names(cells, dimension=dim, cache_only=True,
                                               max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S)
             if has_terrain_view(client) else {})
    blocks = terrain_blocks(client, cells, names=names, dimension=dim, reason="脱敌探路短走廊",
                            need_props=WATERLOGGABLE_OR_SNOW_PROPS, max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S)
    best, rank = None, (True, 0, 0.0)
    for lane in lanes:
        for step, (cell, gain) in enumerate(lane, 1):
            if not _standable(blocks, cell):
                break  # A dry endpoint beyond a gap isn't a reachable retreat.
            key = (gain < 2, step if gain >= 2 else 0, -gain)
            if key < rank:
                best, rank = cell, key
    return [best[0] + 0.5, float(best[1]), best[2] + 0.5] if best is not None else None


def scout_escape_step(ex: Executor, state: State) -> Iterator[dict]:
    scope = state.world_scope()
    try:
        with request_deadline(time.monotonic() + _PREFLIGHT_S):
            st = state.refresh_status(ex.client, max_age_s=0.2, timeout_s=_PREFLIGHT_S)
            pos = _valid_pos(st.get("pos"))
            if pos is None or not is_dry_landing(st) or state.get_in_wall() is not None:
                raise Replan("脱敌探路未确认干燥站位，交还安全调度")
            hostile = safety_proximity_hostile(state, st, filter_neutral=False)
            threat = _observed_threat(ex, hostile)
            if threat is None:
                raise Replan("脱敌探路未确认敌怪方向，交还安全调度")
            dest = _local_landing(ex, st, pos, threat)
    except (RequestDeadlineExceeded, TimeoutError) as err:
        raise Replan("脱敌探路近场确认超时，交还安全调度") from err

    current = state.snapshot()
    current_pos = _valid_pos(current.get("pos"))
    if (dest is None or state.world_scope() != scope or not is_dry_landing(current)
            or current_pos is None or block_cell(current_pos) != block_cell(pos)):
        raise Replan("脱敌探路无已核验干地短退路线，交还安全调度")
    result = ex.move_to(pos=dest, rng=0.4, timeout=1.5, retries=0, stop_on=("hurt", "death"))
    yield rec("move_to", result, pos=dest, reason="scout_escape_only")
    if interrupted := result.get("interrupted_by"):
        raise Replan(f"脱敌探路被中断: {interrupted}") from ApiError("interrupted", str(interrupted))
    landed = _valid_pos(result.get("pos"))
    if (landed is None or math.hypot(landed[0] - threat[0], landed[2] - threat[2])
            < math.hypot(pos[0] - threat[0], pos[2] - threat[2]) + 0.35):
        raise Replan("脱敌探路未拉开敌距，交还安全调度")
