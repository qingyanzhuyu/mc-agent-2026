"""Local alternatives to a failed shallow-water bank jump."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan, State
from . import nav_control
from .base import failure, rec
from .escape import _is_preemption, _move_to_error, _standable_shores, _water_place_reachable
from .items import standing_cells
from .reach import settle_dry_landing
from .sightline import block_cell
from .terrain_scan import section_names
from .tunnel_seal import protected_tunnel_seal
from .voxel_cache import voxel_cache_for

_RETRY_LIMIT = 2
_RADIUS = 8
_STOP = ("hurt", "death")


@dataclass
class ShallowAttempt:
    scope: tuple[tuple[str, int, int], int]
    cell: nav_control.Cell
    misses: int = 0
    step_tried: bool = False
    tried_shores: set[nav_control.Cell] = field(default_factory=set)
    recheck_at: float = 0.0

    @property
    def switch(self) -> bool:
        return self.misses >= _RETRY_LIMIT

    def same_site(self, state: State, st: dict) -> bool:
        if (_scope(state) != self.scope or not st.get("pos") or st.get("alive") is False
                or st.get("dimension_changing") or st.get("submerged")):
            return False
        x, y, z = block_cell(st["pos"])
        ox, oy, oz = self.cell
        # An airborne sample can still be the top of a jump from this very pit.
        return (x, z) == (ox, oz) and (
            y == oy or (st.get("on_ground") is False and oy < y <= oy + 2)
        )


_ATTEMPTS: WeakKeyDictionary[State, ShallowAttempt] = WeakKeyDictionary()


def _scope(state: State) -> tuple[tuple[str, int, int], int]:
    return state.world_scope(), state.connection_epoch


def shallow_attempt(ex, state: State, st: dict) -> ShallowAttempt | None:
    if (cell := nav_control.shallow_water_cell(ex, st)) is None:
        _ATTEMPTS.pop(state, None)
        return None
    attempt = _ATTEMPTS.get(state)
    if attempt is None or attempt.cell != cell or attempt.scope != _scope(state):
        attempt = _ATTEMPTS[state] = ShallowAttempt(_scope(state), cell)
    return attempt


def note_shallow_outcome(state: State, st: dict, attempt: ShallowAttempt, *, failed: bool) -> None:
    if failed and attempt.same_site(state, st):
        attempt.misses = min(_RETRY_LIMIT, attempt.misses + 1)
    else:
        _ATTEMPTS.pop(state, None)


def shallow_recheck_pending(state: State, st: dict) -> bool:
    if (attempt := _ATTEMPTS.get(state)) is None:
        return False
    if not attempt.same_site(state, st) or st.get("in_water") is not True:
        _ATTEMPTS.pop(state, None)
        return False
    return time.monotonic() < attempt.recheck_at


def _place_step(ex, state: State, st: dict, attempt: ShallowAttempt, bank: nav_control.Cell):
    cell = attempt.cell
    seal = protected_tunnel_seal(state)
    if (attempt.step_tried or not nav_control.available(ex) or (seal is not None and cell in seal.cells)
            or not nav_control._can_surface_jump(ex, st["pos"], nav_control._SWIM_CLEAR,
                                                half_width=nav_control._BODY_HALF_WIDTH,
                                                dimension=attempt.scope[0][0])):
        return None
    state.refresh_inventory(ex.client)
    item = next((item for item in ("cobblestone", "dirt") if state.count(item)), None)
    if item is None:
        return None
    attempt.step_tried = True
    if attempt.switch:
        card_hit("C-1598", "同坑两次失败，换垫台阶/走到干地")
    # In a single-column pit there is no empty adjacent tread. Lift first to
    # clear the hitbox, then replace the shallow water over its solid bottom.
    card_hit("C-1598", "相邻两格高岸，起跳腾出水格后放一块垫脚")
    if not (yield from nav_control._pulse(ex, "shallow_step_takeoff", jump=True, ms=450, stop_on=_STOP)):
        return False
    latest = state.refresh_status(ex.client, max_age_s=0)
    pos = latest.get("pos")
    if (not attempt.same_site(state, latest) or not pos or pos[1] < cell[1] + 1
            or latest.get("in_lava") or latest.get("in_vehicle") or latest.get("ready") is False
            or not _water_place_reachable(ex, latest, pos, cell)):
        return False
    try:
        result = ex.place(item, pos=list(cell), retries=0, stop_on=_STOP)
    except (ApiError, Replan) as err:
        code, _ = failure(err)
        yield rec("place", item=item, pos=cell, error_code=code)
        if _is_preemption(err) or code not in {"blocked_by_self", "no_support", "occupied", "place_failed",
                                              "protected_region", "missing_item", "out_of_reach"}:
            raise
        return False
    yield rec("place", result, item=item, pos=cell, reason="shallow_shore_step")
    latest = settle_dry_landing(ex, state)
    if _scope(state) != attempt.scope or not nav_control.on_dry_ground(ex, latest):
        return False
    x, y, z = cell
    if block_cell(latest["pos"]) == (x, y + 1, z):
        yield from nav_control.control_climb_stair(
            ex, state, (bank[0] - x, bank[2] - z), start_cell=(x, y + 1, z), stop_on=lambda: _STOP,
        )
    return _scope(state) == attempt.scope and nav_control.on_dry_ground(ex, state.snapshot())


def _move_to_dry_shore(ex, state: State, st: dict, attempt: ShallowAttempt, *, low_only: bool):
    x, y, z = attempt.cell
    px, py, pz = st["pos"]
    cells = sorted(
        (((a + 0.5 - px)**2 + (h - py)**2 + (b + 0.5 - pz)**2, cell)
         for a in range(x - _RADIUS, x + _RADIUS + 1) for b in range(z - _RADIUS, z + _RADIUS + 1)
         for h in range(y - 1, y + (2 if low_only else 3))
         if (a, b) != (x, z) and (cell := (a, h, b)) not in attempt.tried_shores),
    )
    candidates = [cell for dist_sq, cell in cells if dist_sq <= _RADIUS**2]
    dim = attempt.scope[0][0]
    cache = voxel_cache_for(state)
    names = section_names(ex.client, standing_cells(candidates), dimension=dim,
                          reason="浅水坑重试换用最近的已验证干地")
    for i in range(0, len(candidates), 24):
        shore = next(_standable_shores(ex, cache, dim, candidates[i:i + 24], names), None)
        if shore is None:
            continue
        if _scope(state) != attempt.scope:
            return False
        a, h, b = shore
        target = [a + 0.5, float(h), b + 0.5]
        # GoalNear at range 1 can already be satisfied while still in the pool.
        rng = 0.4 if math.dist(st["pos"], target) <= 1 else 1
        attempt.tried_shores.add(shore)
        if attempt.switch:
            card_hit("C-1598", "同坑两次失败，换垫台阶/走到干地")
        else:
            card_hit("C-1598", "没有可跳的一格岸，改寻路到最近低岸")
        yield from _move_to_error(ex, target, rng=rng, timeout=4.0, stop_on=_STOP,
                                  retry_busy=lambda: False, intent="surface")
        latest = settle_dry_landing(ex, state)
        return _scope(state) == attempt.scope and nav_control.on_dry_ground(ex, latest)
    return None


def recover_shallow_shore(ex, state: State, st: dict, attempt: ShallowAttempt, *, fallback: bool = False):
    """None leaves normal shore handling in charge; False requires dry-landing replan."""
    banks = nav_control.shallow_banks(ex, st, attempt.cell)
    if not attempt.switch and 1 in banks.values():
        result = yield from nav_control.control_shallow_bank(ex, state, st["pos"], banks)
        if result is not None or not fallback:
            return result
    high = next((cell for cell, rise in banks.items() if rise == 2), None)
    if high is not None and 1 not in banks.values():
        result = yield from _place_step(ex, state, st, attempt, high)
        if result is not None:
            return result
    if attempt.switch or high is not None or fallback:
        result = yield from _move_to_dry_shore(ex, state, st, attempt, low_only=not attempt.switch)
        if result is not None:
            return result
    if attempt.switch:
        # Do not spend one action/dispatch on the same failed jump or path.
        attempt.recheck_at = time.monotonic() + 15.0
        return False
    return None
