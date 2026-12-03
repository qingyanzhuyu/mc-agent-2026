"""Dispatch guards for stalled retreats and confirmed hostile isolation."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import State, _move_position
from ..skills.escape import FLEE_MIN_HORIZONTAL_PROGRESS, ranged_hold_isolated
from ..skills.sightline import block_cell
from ..skills.tunnel_seal import tunnel_hostile_isolated

_FLEE_FAILURE_WINDOW_S = 30.0
_FLEE_BACKOFF_S = 15.0
_STALL_REASONS = ("水平位移不足", "未找到可确认的安全退路")
_Scope = tuple[str, int, int]
_Cell = tuple[int, int, int]
_Point = tuple[float, float, float]


@dataclass(frozen=True)
class _FleeStall:
    scope: _Scope
    cell: _Cell
    until: float
    cooling: bool


_stalls: WeakKeyDictionary[State, _FleeStall] = WeakKeyDictionary()


def flee_hostile_isolated(state: State, st: dict, client) -> bool:
    # A verified barrier permits other work; C-343's unverified stall only
    # defers escape retries and keeps its existing scout / relog fallbacks.
    if tunnel_hostile_isolated(state, st, client):
        card_hit("C-633", "近期封道仍隔开同一敌怪且无新增受击，不重派逃生")
        return True
    return ranged_hold_isolated(state, st, client)


def flee_stall_active(state: State) -> bool:
    stall = _stalls.get(state)
    if stall is None:
        return False
    pos = state.st.get("pos")
    if (time.monotonic() >= stall.until or state.world_scope() != stall.scope
            or not _move_position(pos) or block_cell(pos) != stall.cell):
        _stalls.pop(state, None)
        return False
    return stall.cooling


def record_flee_result(state: State, scope: _Scope, start: _Point | None, reason: str) -> None:
    pos = state.st.get("pos")
    if (not any(marker in reason for marker in _STALL_REASONS) or start is None or not _move_position(pos)
            or state.world_scope() != scope
            or math.hypot(pos[0] - start[0], pos[2] - start[2]) >= FLEE_MIN_HORIZONTAL_PROGRESS
            or (cell := block_cell(pos)) != block_cell(start)):
        _stalls.pop(state, None)
        return
    now = time.monotonic()
    previous = _stalls.get(state)
    if previous is not None and previous.scope == scope and previous.cell == cell and now < previous.until:
        if not previous.cooling:
            _stalls[state] = _FleeStall(scope, cell, now + _FLEE_BACKOFF_S, cooling=True)
            card_hit("C-343", "同格连续两次脱敌无位移，启动 15 秒逃生退避")
    else:
        _stalls[state] = _FleeStall(scope, cell, now + _FLEE_FAILURE_WINDOW_S, cooling=False)
