"""Dispatch guards for stalled or oscillating retreats and confirmed hostile isolation."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import (
    State, _move_coordinate, _move_position, effective_hostile_flee_dist, safety_counter_veto,
    safety_flee_required, safety_hostiles_overwhelming, safety_proximity_hostile,
)
from ..skills.combat_eval import (
    STALLED_FLEE_CONTACT_RANGE, STALLED_FLEE_COUNTER_DETECT_RANGE, STALLED_FLEE_STRIKE_RANGE,
    STALLED_FLEE_TRACK_RANGE, best_melee_weapon, contact_threat_behind_cover, stalled_flee_kind,
)
from ..skills.escape import FLEE_MIN_HORIZONTAL_PROGRESS, flee_progress_start_dist, ranged_hold_isolated
from ..skills.items import bare, best_pickaxe, total_placeable
from ..skills.sightline import block_cell
from ..skills.stalled_defense import can_defend_from_stance
from ..skills.tunnel_seal import tunnel_hostile_isolated

_FLEE_FAILURE_WINDOW_S = 30.0
_FLEE_BACKOFF_S = 15.0
_FLEE_REGION_RADIUS = 6.0
_FLEE_REGION_FAILURES = 3
_CLOSE_MELEE_WINDOW_S = 10.0
_CLOSE_MELEE_FAILURES = 3
_CLOSE_MELEE_RETRY_RANGE = STALLED_FLEE_COUNTER_DETECT_RANGE
_CLOSE_MELEE_BACKOFF_S = 5.0
_STALLED_COUNTER_WINDOW_S = 60.0
_STALLED_COUNTER_FAILURES = 2
_STALLED_COUNTER_HURT_FAILURES = 1
_STALLED_COUNTER_HURT_HP = 6.0
_COMPLETED_CHASE_FAILURES = 3
_COMPLETED_CHASE_WINDOW_S = 25.0
_COMPLETED_CHASE_CLEAR_RANGE = 12.0
_COMPLETED_CHASE_CONTACT_S = 4.0
_QUIET_FLEE_FAILURES = 5
_QUIET_FLEE_HOLD_S = 120.0
CLOSE_FLEE_MOVE_FAILURES = {"path_not_found", "stalled"}
_FAR_STALL_REASON = "远距撤退未产生"
_PATH_STALL_REASON = "path_not_found"
_NO_ROUTE_REASON = "未找到可确认的安全退路"
_SHORT_STALL_REASON = "水平位移不足"
_STALL_REASONS = (_SHORT_STALL_REASON, _NO_ROUTE_REASON, _FAR_STALL_REASON, _PATH_STALL_REASON)
_NO_ROUTE_FAILURE = "脱离未完成：" + _NO_ROUTE_REASON
_FAR_STALL_FAILURE = "脱离未完成：" + _FAR_STALL_REASON
_CLOSE_THREAT_FAILURE = "脱离未完成：敌对生物仍处于近战威胁距离"
_EXTENDED_THREAT_FAILURES = (
    "脱离未完成：" + _FAR_STALL_REASON,
    "脱离未完成：远程敌怪仍在有效逃生距离内",
)
_Scope = tuple[tuple[str, int, int], int]
_Cell = tuple[int, int, int]
_Point = tuple[float, float, float]
_Threat = tuple[str, int]
_UNOBSERVED_COUNTER_TARGET: tuple[()] = ()


@dataclass(frozen=True, slots=True)
class _FleeCandidate:
    threat: _Threat | None
    event_seq: int


@dataclass(frozen=True, slots=True)
class _HeldMelee:
    pos: _Point
    threat: tuple[str, int]
    dist: float
    hp: float
    hurt_seq: int


@dataclass(frozen=True)
class _FleeStall:
    scope: _Scope
    cell: _Cell
    until: float
    cooling: bool
    melee: _HeldMelee | None = None
    fast_context: tuple[_Threat | None, int] | None = None


@dataclass
class _FleeOscillation:
    scope: _Scope
    threat: tuple[str, int]
    attempts: deque[tuple[float, _Point]]
    saw_extended_failure: bool = False
    local_fast: bool = False
    until: float = 0.0
    hurt_seq: int = 0
    hp: float = 0.0


@dataclass(frozen=True, slots=True)
class _CloseStall:
    scope: _Scope
    end: _Point
    at: float
    count: int
    completed: bool = False


@dataclass(slots=True)
class _MeleeFailures:
    scope: _Scope
    start: _Point
    threat: tuple[str, int]
    hurt_interrupted: bool
    reason: str
    attempts: deque[float]


@dataclass(slots=True)
class _CompletedChase:
    scope: _Scope
    threat: _Threat
    attempts: deque[tuple[float, _Point]]
    contact_at: float = -math.inf


@dataclass(slots=True)
class _StalledCounterFailures:
    scope: _Scope
    attempts: dict[_Threat, deque[float]]
    completed: _CompletedChase | None = None


@dataclass(slots=True)
class _QuietFleeFailures:
    scope: _Scope
    damage_epoch: int
    attempts: dict[_Threat, deque[float]]


_stalls: WeakKeyDictionary[State, _FleeStall] = WeakKeyDictionary()
_oscillations: WeakKeyDictionary[State, _FleeOscillation] = WeakKeyDictionary()
_fast_stalls: WeakKeyDictionary[State, tuple[_Scope, _Cell, tuple[str, int] | None, str]] = WeakKeyDictionary()
_close_stalls: WeakKeyDictionary[State, _CloseStall] = WeakKeyDictionary()
_melee_failures: WeakKeyDictionary[State, _MeleeFailures] = WeakKeyDictionary()
_stalled_counter_failures: WeakKeyDictionary[State, _StalledCounterFailures] = WeakKeyDictionary()
_completed_flee_chases: WeakKeyDictionary[State, _CompletedChase] = WeakKeyDictionary()
_quiet_flee_failures: WeakKeyDictionary[State, _QuietFleeFailures] = WeakKeyDictionary()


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
    """Clear legacy retry state without consuming a still-valid counter history."""
    _stalls.pop(state, None)
    _oscillations.pop(state, None)
    _fast_stalls.pop(state, None)
    _close_stalls.pop(state, None)
    _melee_failures.pop(state, None)
    _completed_flee_chases.pop(state, None)
    counter = _stalled_counter_failures.get(state)
    if counter is not None and counter.scope != flee_retry_scope(state):
        _stalled_counter_failures.pop(state, None)


def mark_fast_flee_stall(
    state: State, *, threat: tuple[str, int] | None = None, reason: str = "撤退连续三次快失败",
) -> None:
    pos = state.st.get("pos")
    if _move_position(pos):
        _fast_stalls[state] = (flee_retry_scope(state), block_cell(pos), threat, reason)


def take_flee_fallback_reason(state: State) -> str:
    """Offer the planner one alternative dispatch, not a new flee cooldown."""
    stall = _fast_stalls.pop(state, None)
    pos = state.st.get("pos")
    if stall is None or not _move_position(pos):
        return ""
    scope, cell, threat, reason = stall
    if scope != flee_retry_scope(state) or cell != block_cell(pos):
        return ""
    if threat is None or threat == _melee_key(close_melee_stall(
        state, state.st, pos, radius=_CLOSE_MELEE_RETRY_RANGE,
    )):
        return reason
    return ""


def _local_flee_stall(start: _Point | None, pos) -> bool:
    return (start is not None and _move_position(pos)
            and abs(pos[1] - start[1]) < FLEE_MIN_HORIZONTAL_PROGRESS
            and math.hypot(pos[0] - start[0], pos[2] - start[2]) < FLEE_MIN_HORIZONTAL_PROGRESS)


def close_melee_stall(
    state: State, st: dict, start: _Point | None, *, radius: float = STALLED_FLEE_STRIKE_RANGE, client=None,
) -> dict:
    if _local_flee_stall(start, st.get("pos")) and can_defend_from_stance(state, st):
        hostile = safety_proximity_hostile(state, st, client=client)
        if hostile.get("type") != "player" and stalled_flee_kind(hostile, radius=radius) == "melee":
            return hostile
    return {}


def _melee_key(hostile: dict) -> tuple[str, int] | None:
    return (bare(hostile["name"]), hostile["id"]) if hostile else None


def _observed_counter_threat(
    state: State, st: dict, client=None, *, allow_creeper: bool = False,
) -> tuple[_Threat, float] | None:
    hostile = safety_proximity_hostile(state, st, client=client, close_contact=True)
    kind = stalled_flee_kind(hostile, radius=math.inf)
    if hostile.get("type") not in (None, "hostile") or not (kind == "melee" or allow_creeper and kind == "creeper"):
        return None
    pos, hostile_pos = st.get("pos"), hostile.get("pos")
    has_geometry = _move_position(pos) and _move_position(hostile_pos)
    if has_geometry and (abs(pos[1] - hostile_pos[1]) > 2.5
                         or contact_threat_behind_cover(client, state, st, hostile)):
        return None
    dist = math.dist(pos, hostile_pos) if has_geometry else hostile.get("dist")
    if not _move_coordinate(dist) or dist < 0:
        return None
    return (bare(hostile["name"]).strip().lower(), hostile["id"]), dist


def _current_flee_threat(state: State, client) -> _Threat | None:
    mob = safety_proximity_hostile(state, state.st, client=client, close_contact=True)
    name = bare(mob.get("name")).strip().lower()
    entity_id = mob.get("id")
    return (name, entity_id) if name and type(entity_id) is int and mob.get("type") != "player" else None


def flee_threat_candidate(state: State, client=None) -> _FleeCandidate:
    """Snapshot the threat and event cursor before dispatch; the engine passes them back unchanged."""
    return _FleeCandidate(_current_flee_threat(state, client), state.last_seq)


def _record_quiet_flee(
    state: State, scope: _Scope, target: _Threat | None, now: float, damage_epoch: int, client,
) -> None:
    if target is None or damage_epoch != state.damage_epoch:
        return
    history = _quiet_flee_failures.get(state)
    if history is None or history.scope != scope or history.damage_epoch != damage_epoch:
        history = _quiet_flee_failures[state] = _QuietFleeFailures(scope, damage_epoch, {})
    for identity, attempts in tuple(history.attempts.items()):
        while attempts and now - attempts[0] >= _STALLED_COUNTER_WINDOW_S:
            attempts.popleft()
        if not attempts:
            del history.attempts[identity]
    attempts = history.attempts.setdefault(target, deque(maxlen=_QUIET_FLEE_FAILURES))
    attempts.append(now)
    if (len(attempts) == _QUIET_FLEE_FAILURES and not safety_flee_required(state, state.st, client)
            and state.hold_flee_threat(target, now + _QUIET_FLEE_HOLD_S, damage_epoch, now)):
        del history.attempts[target]
        card_hit("C-1346", "同一敌怪六十秒内五次撤退失败且未掉血，暂不按其距离打断作业")


def _recent_completed_chase(state: State, scope: _Scope, now: float) -> _CompletedChase | None:
    chase = _completed_flee_chases.get(state)
    if chase is not None and chase.scope == scope:
        while chase.attempts and now - chase.attempts[0][0] >= _COMPLETED_CHASE_WINDOW_S:
            chase.attempts.popleft()
        if chase.attempts:
            return chase
    _completed_flee_chases.pop(state, None)
    return None


def _counter_threshold_met(attempts, hp: float) -> bool:
    """Two stationary retreats, or a single one when a hit or two can kill us."""
    return len(attempts) >= _STALLED_COUNTER_FAILURES or (
        len(attempts) >= _STALLED_COUNTER_HURT_FAILURES and hp <= _STALLED_COUNTER_HURT_HP
    )


def _completed_chase_ready(chase: _CompletedChase, target: _Threat, dist: float, now: float) -> bool:
    return (len(chase.attempts) >= _COMPLETED_CHASE_FAILURES and chase.threat == target
            and (dist <= STALLED_FLEE_COUNTER_DETECT_RANGE
                 or dist <= STALLED_FLEE_TRACK_RANGE and now - chase.contact_at <= _COMPLETED_CHASE_CONTACT_S))


def _arm_completed_cover(state: State, scope: _Scope, pos: _Point, now: float) -> bool:
    if not total_placeable(state):
        return False
    cover = _recent_close_stall(state, scope, pos, now)
    if cover is None or not cover.completed:
        _close_stalls[state] = _CloseStall(scope, tuple(pos), now, 2, completed=True)
        card_hit("C-1378", "同一敌怪连续三次撤退完成仍追击，转原地垫高或封口")
    return True


def _completed_contact_at(state: State, target: _Threat, start_seq: int, now: float) -> float:
    # Completion can clear the recent-hurt latch before reporting the result. Use the
    # retained event and require a new confirmed hit rather than trusting likely_attacker.
    seq = state.last_hurt_seq
    if seq is None or seq <= start_seq:
        return -math.inf
    for event in reversed(list(state.events)):
        if event.get("seq") != seq:
            continue
        damage, source = event.get("damage"), event.get("source_entity")
        if (event.get("type") != "hurt" or bare(event.get("source")) != "mob_attack"
                or not _move_coordinate(damage) or damage <= 0 or not isinstance(source, dict)
                or (bare(source.get("name")).strip().lower(), source.get("id")) != target):
            break
        at_ms = event.get("t")
        age = max(0.0, time.time() - at_ms / 1000) if _move_coordinate(at_ms) else 0.0
        return now - age
    return -math.inf


def _record_completed_chase(
    state: State, scope: _Scope, pos: _Point, now: float, *,
    candidate: _FleeCandidate | _Threat | tuple[()] | None, damage_epoch: int | None, client,
) -> bool:
    st = state.st
    observed = (_observed_counter_threat(state, st, client, allow_creeper=True)
                if st.get("ready") and st.get("alive") is not False and state.hp > 0
                and not state.is_in_sealed_shelter() else None)
    if observed is None or observed[1] > _COMPLETED_CHASE_CLEAR_RANGE:
        _completed_flee_chases.pop(state, None)
        return False
    target, dist = observed
    chase = _recent_completed_chase(state, scope, now)
    if chase is not None and chase.threat != target:
        _completed_flee_chases.pop(state, None)
        chase = None
    start_threat = candidate.threat if isinstance(candidate, _FleeCandidate) else candidate
    if start_threat not in (_UNOBSERVED_COUNTER_TARGET, None, target):
        return False
    hurt = damage_epoch is not None and state.damage_epoch > damage_epoch
    if dist > STALLED_FLEE_TRACK_RANGE and not hurt:
        return False  # A temporary gap does not add a chase observation or erase recent ones.
    if chase is None:
        chase = _completed_flee_chases[state] = _CompletedChase(
            scope, target, deque(maxlen=_COMPLETED_CHASE_FAILURES),
        )
    if hurt and isinstance(candidate, _FleeCandidate):
        chase.contact_at = max(chase.contact_at, _completed_contact_at(state, target, candidate.event_seq, now))
    chase.attempts.append((now, tuple(pos)))
    if len(chase.attempts) < _COMPLETED_CHASE_FAILURES:
        return False
    creeper = target[0] == "creeper"
    if not creeper:
        history = _recent_stalled_counter(state, scope, now)
        if history is None:
            history = _stalled_counter_failures[state] = _StalledCounterFailures(scope, {})
        history.completed = chase
    if not can_defend_from_stance(state, st) or not _completed_chase_ready(chase, target, dist, now):
        return False
    if creeper or safety_counter_veto(state, st, client):
        if not creeper:
            card_hit("C-1514", "撤退仍被追击，但苦力怕、群怪或无遮挡远程仍保留掩护")
        return _arm_completed_cover(state, scope, pos, now)
    return True


def _recent_stalled_counter(state: State, scope: _Scope, now: float) -> _StalledCounterFailures | None:
    history = _stalled_counter_failures.get(state)
    if history is None:
        return None
    if history.scope == scope:
        for target in tuple(history.attempts):
            attempts = history.attempts[target]
            while attempts and now - attempts[0] >= _STALLED_COUNTER_WINDOW_S:
                attempts.popleft()
            if not attempts:
                del history.attempts[target]
        if history.completed is not None:
            chase = _recent_completed_chase(state, scope, now)
            if chase is not history.completed or len(chase.attempts) < _STALLED_COUNTER_FAILURES:
                history.completed = None
        if history.attempts or history.completed is not None:
            return history
    _stalled_counter_failures.pop(state, None)
    return None


def stalled_counter_target(state: State, client=None) -> tuple[str, int] | None:
    """Return the current melee threat with three qualifying failed or completed retreats."""
    if state not in _stalled_counter_failures:
        return None
    now = time.monotonic()
    history = _recent_stalled_counter(state, flee_retry_scope(state), now)
    st = state.st
    if (history is None or not _move_position(st.get("pos")) or not can_defend_from_stance(state, st)
            or state.is_in_sealed_shelter()):
        return None
    observed = _observed_counter_threat(state, st, client)
    chase = history.completed
    if chase is not None and (
        observed is None or observed[0] != chase.threat or observed[1] > _COMPLETED_CHASE_CLEAR_RANGE
    ):
        _completed_flee_chases.pop(state, None)
        history.completed = chase = None
    if observed is None:
        return None
    target, dist = observed
    failed = (dist <= STALLED_FLEE_COUNTER_DETECT_RANGE
              and _counter_threshold_met(history.attempts.get(target, ()), state.hp))
    completed = chase is not None and _completed_chase_ready(chase, target, dist, now)
    if failed or completed:
        if failed and state.hp <= _STALLED_COUNTER_HURT_HP:
            card_hit("C-1514", "残血且同一近战怪仍贴身，单只普通近战怪不再保留撤退")
        if safety_counter_veto(state, st, client):
            card_hit("C-1514", "已达反击门槛，仅苦力怕、群怪或无遮挡远程保留撤退或掩护")
            return None
        if failed:
            card_hit("C-1514", "两次水平位移不足 0.35m 或残血一次即达反击门槛")
        if completed and not failed:
            card_hit("C-1378", "同一近战怪连续三次撤退完成仍追击，锁定反击")
        if failed and dist > STALLED_FLEE_STRIKE_RANGE:
            card_hit("C-1347", "三次撤退停滞后锁定旧挥击圈外的同一近战怪")
        return target
    return None


def stalled_counter_mode(state: State, st: dict) -> str:
    """'attack' with any melee tool (sword > axe > pickaxe); 'cover' with empty hands."""
    return "attack" if best_melee_weapon(state, st) or best_pickaxe(state) else "cover"


def clear_stalled_counter(state: State, target: tuple[str, int]) -> None:
    """Consume only this entity's failures after confirmed defeat or protective cover."""
    chase = _completed_flee_chases.get(state)
    if chase is not None and chase.threat == target:
        _completed_flee_chases.pop(state, None)
    if state not in _stalled_counter_failures:
        return
    history = _recent_stalled_counter(state, flee_retry_scope(state), time.monotonic())
    if history is not None:
        history.attempts.pop(target, None)
        if not history.attempts and history.completed is None:
            _stalled_counter_failures.pop(state, None)


def _record_stalled_counter(
    state: State, scope: _Scope, start: _Point, pos: _Point, now: float, *, failed: bool,
    candidate: _Threat | tuple[()] | None, client,
) -> bool:
    history = _recent_stalled_counter(state, scope, now)
    if (not failed or candidate is None
            or math.hypot(pos[0] - start[0], pos[2] - start[2]) >= FLEE_MIN_HORIZONTAL_PROGRESS):
        return False
    st = state.st
    if (observed := _observed_counter_threat(state, st, client)) is None:
        return False
    target, dist = observed
    if candidate != _UNOBSERVED_COUNTER_TARGET and candidate != target:
        return False
    if history is None:
        history = _stalled_counter_failures[state] = _StalledCounterFailures(scope, {})
    attempts = history.attempts.get(target)
    if attempts is None:
        attempts = history.attempts[target] = deque(maxlen=_STALLED_COUNTER_FAILURES)
    attempts.append(now)
    if not _counter_threshold_met(attempts, state.hp) or dist > STALLED_FLEE_COUNTER_DETECT_RANGE:
        return False
    card_hit("C-1514", "同一近战怪再次无位移撤退，已达反击门槛")
    return True


def close_flee_failure_reason(reason: str, code: str = "") -> str:
    if code in CLOSE_FLEE_MOVE_FAILURES:
        return code
    if reason.startswith((_CLOSE_THREAT_FAILURE, _NO_ROUTE_FAILURE)):
        return reason
    if _PATH_STALL_REASON in reason:
        return _PATH_STALL_REASON
    return ""


def _record_melee_failure(
    state: State, scope: _Scope, start: _Point, threat: tuple[str, int], reason: str, now: float,
    *, hurt_interrupted: bool,
) -> bool:
    history = _melee_failures.get(state)
    if (history is None or history.scope != scope or history.threat != threat
            or history.hurt_interrupted != hurt_interrupted
            or math.dist(start, history.start) >= FLEE_MIN_HORIZONTAL_PROGRESS):
        history = _melee_failures[state] = _MeleeFailures(scope, start, threat, hurt_interrupted, reason, deque())
    while history.attempts and now - history.attempts[0] >= _CLOSE_MELEE_WINDOW_S:
        history.attempts.popleft()
    if history.attempts and history.reason != reason:
        card_hit("C-1264", "同一贴身威胁下，撤退失败文案切换仍累计")
    history.reason = reason
    history.attempts.append(now)
    if len(history.attempts) < _CLOSE_MELEE_FAILURES:
        return False
    _melee_failures.pop(state, None)
    detail = f"贴身撤退 10 秒内连败三次：{history.reason}"
    mark_fast_flee_stall(state, threat=threat, reason=detail)
    card_hit("C-1230", f"{detail}，申请改走既有脱险兜底")
    return True


def _recent_close_stall(state: State, scope: _Scope, position: _Point, now: float) -> _CloseStall | None:
    previous = _close_stalls.get(state)
    if previous is not None and (previous.scope != scope or now - previous.at >= _FLEE_FAILURE_WINDOW_S
                                 or math.dist(position, previous.end) >= FLEE_MIN_HORIZONTAL_PROGRESS):
        _close_stalls.pop(state, None)
        return None
    return previous


def _close_defense_kind(hostile: dict) -> str:
    radius = STALLED_FLEE_TRACK_RANGE if bare(hostile.get("name")) == "creeper" else STALLED_FLEE_CONTACT_RANGE
    return stalled_flee_kind(hostile, radius=radius)


def stalled_flee_ready(state: State, client=None) -> bool:
    """Legacy pre-dispatch defense for creepers and repeated hurt interruptions."""
    st = state.st
    pos = st.get("pos")
    if (state not in _close_stalls and state not in _completed_flee_chases
            or not _move_position(pos) or not can_defend_from_stance(state, st)):
        return False
    scope, now = flee_retry_scope(state), time.monotonic()
    chase = _recent_completed_chase(state, scope, now)
    if chase is not None and not state.is_in_sealed_shelter():
        observed = _observed_counter_threat(state, st, client, allow_creeper=True)
        if observed is None or observed[0] != chase.threat or observed[1] > _COMPLETED_CHASE_CLEAR_RANGE:
            _completed_flee_chases.pop(state, None)
        elif (_completed_chase_ready(chase, *observed, now)
              and (chase.threat[0] == "creeper" or safety_counter_veto(state, st, client))):
            return _arm_completed_cover(state, scope, pos, now)
    prior = _recent_close_stall(state, scope, pos, now)
    if prior is None or prior.completed or prior.count < 2:
        return False
    kind = _close_defense_kind(safety_proximity_hostile(state, st, client=client))
    return bool(kind and (total_placeable(state) or (
        kind == "melee" and not state.in_safe_mode and best_melee_weapon(state, st)
    )))


def consume_close_flee_stalls(state: State) -> None:
    prior = _close_stalls.pop(state, None)
    if prior is not None and prior.completed:
        _completed_flee_chases.pop(state, None)


def _uncleared_threat(state: State, st: dict, *, extended_range: bool, local_fast: bool = False) -> _Threat | None:
    if not st.get("ready") or st.get("alive") is False or state.hp <= 0:
        return None
    hostile = safety_proximity_hostile(state, st, filter_neutral=False)
    name, entity_id, dist = bare(hostile.get("name")), hostile.get("id"), hostile.get("dist")
    # Never hold the regional cooldown at striking/fuse range.
    minimum = _CLOSE_MELEE_RETRY_RANGE
    if local_fast:
        minimum = 4.0 if name == "creeper" else STALLED_FLEE_STRIKE_RANGE
    if not (name and type(entity_id) is int and _move_coordinate(dist) and dist > minimum):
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
            or history.threat != _uncleared_threat(state, st, extended_range=True, local_fast=history.local_fast)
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


def _record_flee_oscillation(
    state: State, scope: _Scope, start: _Point, reason: str, now: float, *, local_fast: bool = False,
) -> None:
    extended_failure = reason.startswith(_EXTENDED_THREAT_FAILURES)
    close_failure = reason.startswith(_CLOSE_THREAT_FAILURE)
    no_route = reason.startswith(_NO_ROUTE_FAILURE)
    st = state.st
    threat = (_uncleared_threat(state, st, extended_range=True, local_fast=local_fast)
              if local_fast or extended_failure or close_failure or no_route else None)
    if threat is None or math.dist(start, st["pos"]) > _FLEE_REGION_RADIUS:
        _oscillations.pop(state, None)
        return
    history = _recent_oscillation(state, scope, now)
    if history is None or math.dist(start, history.attempts[0][1]) > _FLEE_REGION_RADIUS:
        history = _oscillations[state] = _FleeOscillation(scope, threat, deque())
    if history.until:
        return
    history.saw_extended_failure |= extended_failure
    history.local_fast |= local_fast
    history.attempts.append((now, start))
    if no_route or (close_failure and _uncleared_threat(state, st, extended_range=False) is None):
        card_hit("C-1048", "无安全退路或旧敌距外的撤退停滞计入区域退避")
    if len(history.attempts) >= _FLEE_REGION_FAILURES:
        history.until = now + _FLEE_BACKOFF_S
        history.hurt_seq = state.last_hurt_seq
        history.hp = state.hp
        if history.local_fast:
            card_hit("C-1347", "原位快失败计入区域连败，启动 15 秒退避")
        card_hit("C-764", "同区域三次未拉开敌距，启动 15 秒逃生退避")
        if history.saw_extended_failure:
            card_hit("C-834", "远距撤退或远程敌距反复未通过验收，启动区域退避")


def flee_stall_active(state: State) -> bool:
    if flee_oscillation_active(state):
        return True
    stall = _stalls.get(state)
    if stall is None:
        return False
    st = state.st
    pos = st.get("pos")
    if (time.monotonic() >= stall.until or flee_retry_scope(state) != stall.scope
            or not _move_position(pos) or block_cell(pos) != stall.cell):
        _stalls.pop(state, None)
        if stall.melee is not None:
            _fast_stalls.pop(state, None)
        return False
    if (hold := stall.melee) is not None:
        hostile = close_melee_stall(state, st, hold.pos, radius=_CLOSE_MELEE_RETRY_RANGE)
        if (_melee_key(hostile) != hold.threat or hostile["dist"] < hold.dist
                or state.hp < hold.hp or state.last_hurt_seq != hold.hurt_seq):
            _stalls.pop(state, None)
            _fast_stalls.pop(state, None)
            return False
    if (context := stall.fast_context) is not None and (
        context != (_uncleared_threat(state, st, extended_range=True, local_fast=True), state.damage_epoch)
        or (context[0] is None and st.get("nearest_hostile"))
    ):
        _stalls.pop(state, None)
        return False
    return stall.cooling


def record_flee_result(
    state: State, scope: _Scope, start: _Point | None, reason: str, *,
    fast: bool = False, hurt_interrupted: bool = False, error_code: str = "",
    counter_candidate: _FleeCandidate | _Threat | tuple[()] | None = _UNOBSERVED_COUNTER_TARGET,
    damage_epoch: int | None = None, client=None,
) -> bool:
    """Record progress and return whether a close-retreat ledger owns this retry.

    A known start threat must match the result. An explicitly absent start
    threat can seed a completed chase from the result, but not a failed counter.
    """
    _fast_stalls.pop(state, None)
    pos = state.st.get("pos")
    if start is None or not _move_position(pos) or flee_retry_scope(state) != scope:
        clear_flee_retry(state)
        return False
    now = time.monotonic()
    if not (reason or error_code or hurt_interrupted):
        _stalls.pop(state, None)
        _oscillations.pop(state, None)
        _close_stalls.pop(state, None)
        _melee_failures.pop(state, None)
        return _record_completed_chase(
            state, scope, pos, now, candidate=counter_candidate, damage_epoch=damage_epoch, client=client,
        )
    if isinstance(counter_candidate, _FleeCandidate):
        counter_candidate = counter_candidate.threat
    local = _local_flee_stall(start, pos)
    failure_reason = close_flee_failure_reason(reason, error_code)
    close_reason = "贴身受击中断" if hurt_interrupted else failure_reason
    # Count far-retreat text only here, not in the skill's immediate defense path.
    far_stall = not close_reason and reason.startswith(_FAR_STALL_FAILURE)
    if not hurt_interrupted and (reason or error_code):
        current = _current_flee_threat(state, client)
        if counter_candidate == _UNOBSERVED_COUNTER_TARGET or counter_candidate == current:
            _record_quiet_flee(state, scope, current, now,
                               state.damage_epoch if damage_epoch is None else damage_epoch, client)
    counter_ready = _record_stalled_counter(
        state, scope, start, pos, now, candidate=counter_candidate, client=client,
        failed=hurt_interrupted or bool(failure_reason or far_stall or _SHORT_STALL_REASON in reason),
    )
    radius = STALLED_FLEE_CONTACT_RANGE if hurt_interrupted else _CLOSE_MELEE_RETRY_RANGE
    melee = close_melee_stall(state, state.st, start, radius=radius, client=client) if close_reason or far_stall else {}
    threat = _melee_key(melee)
    stalled = any(marker in reason for marker in _STALL_REASONS)
    local_fast = fast and local and (
        reason.startswith((_CLOSE_THREAT_FAILURE, _NO_ROUTE_FAILURE, _FAR_STALL_FAILURE))
        or _PATH_STALL_REASON in reason or error_code == _PATH_STALL_REASON
    )
    if (local_fast and threat is not None and melee["dist"] > STALLED_FLEE_STRIKE_RANGE
            and safety_hostiles_overwhelming(state, state.st, client)):
        threat = None  # The nearest mob is not a valid counter when the group vetoes it.
        counter_ready = False
    if (local and (hurt_interrupted or (threat is None and (stalled or failure_reason)))
            and (kind := _close_defense_kind(hostile := safety_proximity_hostile(state, state.st, client=client)))
            and (kind == "creeper" or hurt_interrupted)):
        previous = _recent_close_stall(state, scope, start, now)
        _close_stalls[state] = _CloseStall(scope, tuple(pos), now, min(2, previous.count + 1) if previous else 1)
        if (kind == "creeper" and hostile["dist"] > STALLED_FLEE_CONTACT_RANGE
                and previous is not None and previous.count == 1):
            card_hit("C-1347", "旧贴身圈外苦力怕连续两次阻住撤退，开放垫高或封口")
    else:
        _close_stalls.pop(state, None)
    if threat is not None:
        _stalls.pop(state, None)
        _oscillations.pop(state, None)
        if far_stall:
            card_hit("C-1264", "贴身零位移的远距撤退失败纳入三败统计")
        exhausted = _record_melee_failure(state, scope, start, threat, close_reason or reason, now,
                                          hurt_interrupted=hurt_interrupted)
        if exhausted and melee["dist"] > STALLED_FLEE_CONTACT_RANGE:
            hold = _HeldMelee(tuple(pos), threat, melee["dist"], state.hp, state.last_hurt_seq)
            _stalls[state] = _FleeStall(scope, block_cell(pos), now + _CLOSE_MELEE_BACKOFF_S, True, hold)
            card_hit("C-1303", "近战怪未贴身且同位连败，允许探路兜底或短等新证据")
        return True
    _melee_failures.pop(state, None)
    if counter_ready and (not local_fast or not safety_flee_required(state, state.st, client)):
        return True
    _record_flee_oscillation(state, scope, start, "" if fast and not local_fast else reason, now,
                             local_fast=local_fast)
    fast_context = None
    if local_fast:
        fast_threat = _uncleared_threat(state, state.st, extended_range=True, local_fast=True)
        if fast_threat is not None or not state.st.get("nearest_hostile"):
            fast_context = (fast_threat, state.damage_epoch)
    if ((fast_context is None and (not stalled or fast))
            or math.hypot(pos[0] - start[0], pos[2] - start[2]) >= FLEE_MIN_HORIZONTAL_PROGRESS
            or (cell := block_cell(pos)) != block_cell(start)):
        _stalls.pop(state, None)
        return False
    if _PATH_STALL_REASON in reason:
        card_hit("C-900", "原始寻路失败且同格无进展，纳入逃生停滞统计")
    previous = _stalls.get(state)
    if (previous is not None and previous.scope == scope and previous.cell == cell
            and previous.fast_context == fast_context and now < previous.until):
        if not previous.cooling:
            _stalls[state] = _FleeStall(scope, cell, now + _FLEE_BACKOFF_S, cooling=True, fast_context=fast_context)
            if local_fast:
                card_hit("C-1347", "同格保留两次无位移快失败，启动 15 秒退避")
            card_hit("C-343", "同格连续两次脱敌无位移，启动 15 秒逃生退避")
            if _FAR_STALL_REASON in reason:
                card_hit("C-834", "远距撤退连续同格停滞，启动同格退避")
    else:
        _stalls[state] = _FleeStall(scope, cell, now + _FLEE_FAILURE_WINDOW_S, cooling=False,
                                    fast_context=fast_context)
    return False
