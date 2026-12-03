"""Per-character, per-world-epoch failure history; no world reads or actions."""
from __future__ import annotations

import math
import re
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ..cardhit import card_hit

if TYPE_CHECKING:
    from ..runtime import State

_WINDOW_S = 900.0
_RADIUS_SQ = 12.0 ** 2
RELOCATION_DISTANCE = 24.0
_ALWAYS_EXEMPT = frozenset({"emergency_escape", "night_shelter", "eat_food"})
_UNCOUNTED = frozenset({"completed", "safety_preempted", "session_interrupted"})
_NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
_TRIPLE = rf"{_NUMBER}\s*,\s*{_NUMBER}\s*,\s*{_NUMBER}"
_DYNAMIC_DETAIL = re.compile(rf"\(\s*{_TRIPLE}\s*\)|\[\s*{_TRIPLE}\s*\]|{_TRIPLE}|{_NUMBER}")

Point = tuple[float, float]
Scope = tuple[tuple[str, int, int], str | None, str | None]
Remedy = tuple[str, dict[str, Any]]


def remedy_for(skill_name: str, reason: str, error: BaseException | Mapping | None) -> Remedy | None:
    """Return a semantic dispatch offer, not a guarantee that terrain permits it."""
    detail = error if isinstance(error, Mapping) else {}
    pred = detail.get("missing_predicate") or getattr(error, "missing_predicate", "")
    code = str(detail.get("code") or getattr(error, "code", "")).lower()
    if code in ("interrupted", "dead", "not_connected", "server_changed") or "抢占" in reason:
        return None
    if skill_name == "build_spawn_shelter" and "平坦" in reason and "地基" in reason:
        condition = "pit"
    elif skill_name == "descend_canopy" and ("树冠脱困短阶" in reason or "安全落点" in reason):
        condition = "leaves"
    elif (any(text in reason for text in ("落点不稳", "干燥实底", "站立承重"))
          or "未确认" in reason and "承重" in reason):
        condition = "footing"
    elif pred in ("station_ready:crafting_table", "station_ready:furnace"):
        condition = pred.removeprefix("station_ready:")
    elif "工作台" in reason:
        condition = "crafting_table"
    elif "空炉" in reason or "放炉位" in reason:
        condition = "furnace"
    else:
        return None
    return "remedy_condition", {"condition": condition}


def _scope(state: State, status: dict) -> Scope:
    return state.world_scope(), status.get("server"), status.get("username")


def position(status: dict) -> Point | None:
    pos = status.get("pos")
    if isinstance(pos, (tuple, list)) and len(pos) == 3:
        x, _, z = pos
        if isinstance(x, (int, float)) and isinstance(z, (int, float)) and math.isfinite(x) and math.isfinite(z):
            return x, z
    return None


def _distance_sq(a: Point, b: Point) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _exempt(name: str, safety_return: bool) -> bool:
    return name in _ALWAYS_EXEMPT or (name == "return_to_surface" and safety_return)


@dataclass(frozen=True, slots=True)
class _Failure:
    code: str
    reason: str
    pos: Point
    at: float


@dataclass(frozen=True, slots=True)
class Response:
    skill: str
    reason: str
    n: int
    action: Literal["remedy", "area_ban", "relocate"]
    until: float
    center: Point
    remedy: Remedy | None = None

    def payload(self) -> dict:
        return {"skill": self.skill, "reason": self.reason, "n": self.n, "action": self.action, "until": self.until}


@dataclass(frozen=True, slots=True)
class Relocation:
    scope: Scope
    origin: Point
    center: Point

    @classmethod
    def start(cls, state: State, center: Point) -> Relocation | None:
        status = state.st
        origin = position(status)
        return None if origin is None else cls(_scope(state, status), origin, center)

    def confirmed(self, state: State) -> bool:
        st = state.st
        pos = position(st)
        # Verify the landing, not the requested waypoint or its move receipt.
        return (pos is not None and _scope(state, st) == self.scope and st.get("on_ground") is True
                and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire"))
                and _distance_sq(pos, self.origin) >= RELOCATION_DISTANCE ** 2
                and _distance_sq(pos, self.center) > _RADIUS_SQ)


class _Ledger:
    def __init__(self, scope: Scope) -> None:
        self.scope = scope
        self.failures: dict[str, deque[_Failure]] = {}
        self.bans: dict[str, dict[tuple[str, str, Point], float]] = {}
        self.pending: dict[str, Response] = {}


def record_failure(
    state: State, name: str, outcome: str, code: str, message: str, error: BaseException | None,
    *, now: float, safety_return: bool = False, main_path: bool = False,
) -> Response | None:
    if outcome in _UNCOUNTED:
        return None
    status = state.st
    pos = position(status)
    if pos is None:
        return None
    scope = _scope(state, status)
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is None or ledger.scope != scope:
        state._brake_ledger = ledger = _Ledger(scope)
    reason = " ".join(_DYNAMIC_DETAIL.sub("", message).split())[:60]
    failures = ledger.failures.setdefault(name, deque())
    while failures and now - failures[0].at > _WINDOW_S:
        failures.popleft()
    n = 1
    center = pos
    for entry in reversed(failures):
        if entry.code == code and entry.reason == reason and _distance_sq(entry.pos, pos) <= _RADIUS_SQ:
            n += 1
            center = entry.pos
    failures.append(_Failure(code, reason, pos, now))

    if n == 2 and (remedy := remedy_for(name, reason, error)) is not None:
        response = Response(name, reason, n, "remedy", now + _WINDOW_S, pos, remedy)
        ledger.pending["remedy"] = response
        card_hit("C-782", "同地同因第二次失败转补救")
        return response
    if n < 3 or _exempt(name, safety_return):
        return None
    until = now + (600 if n == 3 else 1200 if n == 4 else 1800)
    bans = ledger.bans.setdefault(name, {})
    for key, expiry in tuple(bans.items()):
        if expiry <= now:
            del bans[key]
    bans[code, reason, center] = until
    if n == 3:
        card_hit("C-782", "同地同因第三次失败区域禁用")
    if main_path:
        ledger.pending["relocate"] = Response(name, reason, n, "relocate", until, center)
    return Response(name, reason, n, "area_ban", until, center)


def defer_relocation(state: State, response: Response) -> None:
    state._brake_ledger.pending["relocate"] = response


def area_banned(name: str, state: State, *, now: float | None = None, safety_return: bool = False) -> bool:
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is None or _exempt(name, safety_return) or not (bans := ledger.bans.get(name)):
        return False
    status = state.st
    pos = position(status)
    now = time.monotonic() if now is None else now
    return pos is not None and ledger.scope == _scope(state, status) and any(
        until > now and _distance_sq(center, pos) <= _RADIUS_SQ for (_, _, center), until in bans.items()
    )


def take_response(state: State, *, now: float) -> Response | None:
    ledger = getattr(state, "_brake_ledger", None)
    if ledger is None or not ledger.pending:
        return None
    status = state.st
    pos = position(status)
    if pos is None or ledger.scope != _scope(state, status):
        return None
    for action in ("remedy", "relocate"):
        response = ledger.pending.pop(action, None)
        if response is not None and now < response.until and _distance_sq(response.center, pos) <= _RADIUS_SQ:
            return response
    return None
