"""Stance-local route failures for logs below a canopy, not resource depletion."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from weakref import WeakKeyDictionary

from ..runtime import EnvBlocked, State

_RETRY_S = 120.0
Point = tuple[float, float, float]
Cell = tuple[int, int, int]
Scope = tuple[str, int, int]


def same_canopy(origin: Point, pos: Point) -> bool:
    return math.hypot(pos[0] - origin[0], pos[2] - origin[2]) <= 3.0 and origin[1] - pos[1] < 2.0


def dry_landed(status: dict) -> bool:
    pos = status.get("pos")
    return (
        status.get("on_ground") is True and status.get("ready") is not False
        and status.get("alive") is not False and isinstance(pos, (list, tuple)) and len(pos) == 3
        and all(type(n) in (int, float) and math.isfinite(n) for n in pos)
        and not any(status.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
    )


@dataclass(frozen=True)
class _FailedCluster:
    origin: Point
    target: Cell
    expires_at: float

    def covers(self, pos: Cell) -> bool:
        return abs(pos[0] - self.target[0]) <= 2 and abs(pos[2] - self.target[2]) <= 2 and abs(pos[1] - self.target[1]) <= 4


_failures: WeakKeyDictionary[State, tuple[Scope, deque[_FailedCluster]]] = WeakKeyDictionary()


def active_stalls(state: State, pos: Point) -> tuple[_FailedCluster, ...]:
    entry = _failures.get(state)
    if entry is None or entry[0] != state.world_scope():
        return ()
    now = time.monotonic()
    return tuple(failure for failure in entry[1] if failure.expires_at > now and same_canopy(failure.origin, pos))


def remember_stall(state: State, origin: Point, target: Cell, landing: Point) -> Point | None:
    prior = next((failure.origin for failure in active_stalls(state, landing)
                  if same_canopy(failure.origin, origin) and not failure.covers(target)), None)
    scope = state.world_scope()
    entry = _failures.get(state)
    if entry is None or entry[0] != scope:
        entry = _failures[state] = (scope, deque(maxlen=16))
    entry[1].append(_FailedCluster(origin, target, time.monotonic() + _RETRY_S))
    return prior


class CanopyLogRouteBlocked(EnvBlocked):
    def __init__(self, state: State, origin: Point) -> None:
        super().__init__(
            "同一树冠内两个树簇寻路卡停或超时，交给 scout_island 安全下树",
            missing_predicate="reachable_log_route", searched_volume="同冠两个原木簇与近场恢复路线",
            wake_on="cooldown", retry_after_s=_RETRY_S,
        )
        self.scope = state.world_scope()
        self.origin = origin

    def landed_outside(self, state: State, status: dict) -> bool:
        return state.world_scope() == self.scope and dry_landed(status) and not same_canopy(self.origin, status["pos"])
