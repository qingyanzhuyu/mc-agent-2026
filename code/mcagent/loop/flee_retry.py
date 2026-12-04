"""Dispatch guards for stalled or oscillating retreats and confirmed hostile isolation."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import State, _move_coordinate, _move_position, effective_hostile_flee_dist, safety_proximity_hostile
from ..skills.escape import FLEE_MIN_HORIZONTAL_PROGRESS, flee_progress_start_dist, ranged_hold_isolated
from ..skills.items import bare
from ..skills.sightline import block_cell
from ..skills.tunnel_seal import tunnel_hostile_isolated

_FLEE_FAILURE_WINDOW_S = 30.0
_FLEE_BACKOFF_S = 15.0
_FLEE_REGION_RADIUS = 6.0
_FLEE_REGION_FAILURES = 3
_FAR_STALL_REASON = "远距撤退未产生"
_PATH_STALL_REASON = "path_not_found"
_STALL_REASONS = ("水平位移不足", "未找到可确认的安全退路", _FAR_STALL_REASON, _PATH_STALL_REASON)
_CLOSE_THREAT_FAILURE = "脱离未完成：敌对生物仍处于近战威胁距离"
_EXTENDED_THREAT_FAILURES = (
    "脱离未完成：" + _FAR_STALL_REASON,
    "脱离未完成：远程敌怪仍在有效逃生距离内",
)
_Scope = tuple[tuple[str, int, int], int]
_Cell = tuple[int, int, int]
_Point = tuple[float, float, float]


@dataclass(frozen=True)
class _FleeStall:
    scope: _Scope
    cell: _Cell
    until: float
    cooling: bool


@dataclass
class _FleeOscillation:
    scope: _Scope
    threat: tuple[str, int]
    attempts: deque[tuple[float, _Point]]
    extended_range: bool = False
    until: float = 0.0
    hurt_seq: int = 0
    hp: float = 0.0


_stalls: WeakKeyDictionary[State, _FleeStall] = WeakKeyDictionary()
_oscillations: WeakKeyDictionary[State, _FleeOscillation] = WeakKeyDictionary()
_fast_stalls: WeakKeyDictionary[State, tuple[_Scope, _Cell]] = WeakKeyDictionary()


def flee_hostile_isolated(state: State, st: dict, client) -> bool:
    # A verified barrier permits other work; C-343's unverified stall only
    # defers escape retries and keeps its existing scout / relog fallbacks.
    if tunnel_hostile_isolated(state, st, client):
        card_hit("C-633", "近期封道仍隔开同一敌怪且无新增受击，不重派逃生")
        return True
    return ranged_hold_isolated(state, st, client)


def flee_retry_scope(state: State) -> _Scope:
    return state.world_scope(), state.connection_epoch


def clear_flee_retry(state: State) -> None:
    _stalls.pop(state, None)
    _oscillations.pop(state, None)
    _fast_stalls.pop(state, None)


def mark_fast_flee_stall(state: State) -> None:
    pos = state.st.get("pos")
    if _move_position(pos):
        _fast_stalls[state] = (flee_retry_scope(state), block_cell(pos))


def take_fast_flee_stall(state: State) -> bool:
    """Offer the planner one alternative dispatch, not a new flee cooldown."""
    stall = _fast_stalls.pop(state, None)
    pos = state.st.get("pos")
    return stall is not None and _move_position(pos) and stall == (flee_retry_scope(state), block_cell(pos))


def _uncleared_threat(state: State, st: dict, *, extended_range: bool) -> tuple[str, int] | None:
    if not st.get("ready") or st.get("alive") is False or state.hp <= 0:
        return None
    hostile = safety_proximity_hostile(state, st, filter_neutral=False)
    name, entity_id, dist = bare(hostile.get("name")), hostile.get("id"), hostile.get("dist")
    # Never hold the regional cooldown at striking/fuse range.
    if not (name and type(entity_id) is int and _move_coordinate(dist) and dist > 3.5):
        return None
    clearance = flee_progress_start_dist(state, name)
    if extended_range:
        clearance = max(clearance, effective_hostile_flee_dist(state, name))
    return (name, entity_id) if dist < clearance else None


def _recent_oscillation(state: State, scope: _Scope, now: float) -> _FleeOscillation | None:
    history = _oscillations.get(state)
    if history is None:
        return None
    st = state.st
    pos = st.get("pos")
    if not history.until:
        while history.attempts and now - history.attempts[0][0] >= _FLEE_FAILURE_WINDOW_S:
            history.attempts.popleft()
    if (history.scope != scope or not history.attempts or not _move_position(pos)
            or math.dist(pos, history.attempts[0][1]) > _FLEE_REGION_RADIUS
            or history.threat != _uncleared_threat(state, st, extended_range=history.extended_range)
            or (history.until and (now >= history.until or state.hp < history.hp
                                   or state.last_hurt_seq != history.hurt_seq))):
        _oscillations.pop(state, None)
        return None
    return history


def flee_oscillation_active(state: State) -> bool:
    if state not in _oscillations:
        return False
    history = _recent_oscillation(state, flee_retry_scope(state), time.monotonic())
    return history is not None and bool(history.until)


def _record_flee_oscillation(state: State, scope: _Scope, start: _Point, reason: str, now: float) -> None:
    extended_range = reason.startswith(_EXTENDED_THREAT_FAILURES)
    threat = (_uncleared_threat(state, state.st, extended_range=extended_range)
              if extended_range or reason.startswith(_CLOSE_THREAT_FAILURE) else None)
    if threat is None or math.dist(start, state.st["pos"]) > _FLEE_REGION_RADIUS:
        _oscillations.pop(state, None)
        return
    history = _recent_oscillation(state, scope, now)
    if history is None or math.dist(start, history.attempts[0][1]) > _FLEE_REGION_RADIUS:
        history = _oscillations[state] = _FleeOscillation(scope, threat, deque())
    if history.until:
        return
    history.extended_range |= extended_range
    history.attempts.append((now, start))
    if len(history.attempts) >= _FLEE_REGION_FAILURES:
        history.until = now + _FLEE_BACKOFF_S
        history.hurt_seq = state.last_hurt_seq
        history.hp = state.hp
        card_hit("C-764", "同区域三次未拉开敌距，启动 15 秒逃生退避")
        if history.extended_range:
            card_hit("C-834", "远距撤退或远程敌距反复未通过验收，启动区域退避")


def flee_stall_active(state: State) -> bool:
    if flee_oscillation_active(state):
        return True
    stall = _stalls.get(state)
    if stall is None:
        return False
    pos = state.st.get("pos")
    if (time.monotonic() >= stall.until or flee_retry_scope(state) != stall.scope
            or not _move_position(pos) or block_cell(pos) != stall.cell):
        _stalls.pop(state, None)
        return False
    return stall.cooling


def record_flee_result(state: State, scope: _Scope, start: _Point | None, reason: str) -> None:
    _fast_stalls.pop(state, None)
    pos = state.st.get("pos")
    if start is None or not _move_position(pos) or flee_retry_scope(state) != scope:
        clear_flee_retry(state)
        return
    now = time.monotonic()
    _record_flee_oscillation(state, scope, start, reason, now)
    if (not any(marker in reason for marker in _STALL_REASONS)
            or math.hypot(pos[0] - start[0], pos[2] - start[2]) >= FLEE_MIN_HORIZONTAL_PROGRESS
            or (cell := block_cell(pos)) != block_cell(start)):
        _stalls.pop(state, None)
        return
    if _PATH_STALL_REASON in reason:
        card_hit("C-900", "原始寻路失败且同格无进展，纳入逃生停滞统计")
    previous = _stalls.get(state)
    if previous is not None and previous.scope == scope and previous.cell == cell and now < previous.until:
        if not previous.cooling:
            _stalls[state] = _FleeStall(scope, cell, now + _FLEE_BACKOFF_S, cooling=True)
            card_hit("C-343", "同格连续两次脱敌无位移，启动 15 秒逃生退避")
            if _FAR_STALL_REASON in reason:
                card_hit("C-834", "远距撤退连续同格停滞，启动同格退避")
    else:
        _stalls[state] = _FleeStall(scope, cell, now + _FLEE_FAILURE_WINDOW_S, cooling=False)
