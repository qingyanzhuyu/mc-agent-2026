"""Stance-local route failures for logs below a canopy, not resource depletion."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..runtime import EnvBlocked, State
from ..skills.canopy_escape import canopy_candidate
from ..skills.items import bare, is_safe_solid_floor
from ..skills.nav_control import _full
from ..skills.sightline import block_cell
from ..skills.terrain_scan import terrain_blocks
from ..skills.world_memo import is_tree_support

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
    def __init__(self, state: State, origin: Point, *, local_exit: bool = False) -> None:
        super().__init__(
            "同一树冠内两次原木寻路受阻，交给 scout_island 安全下树",
            missing_predicate="reachable_log_route", searched_volume="同冠原木候选与近场恢复路线",
            wake_on="cooldown", retry_after_s=_RETRY_S,
        )
        self.scope = state.world_scope()
        self.origin = origin
        self.local_exit = local_exit
        self.local_exit_attempted = False

    def landed_outside(self, state: State, status: dict) -> bool:
        if state.world_scope() != self.scope or not dry_landed(status):
            return False
        pos = status["pos"]
        if self.local_exit:
            # C-1040 on non-tree support identifies a failed foot cell, not an entire crown.
            return block_cell(pos) != block_cell(self.origin)
        return not same_canopy(self.origin, pos)


def block_after_path_misses(ex, state: State, status: dict) -> CanopyLogRouteBlocked | None:
    """Keep disconnected tree stances out of the remaining wood route search."""
    if state.world_scope()[0] != "overworld":
        return None
    high_perch = False
    if dry_landed(status):
        x, y, z = block_cell(status["pos"])
        column = [(x, y - d, z) for d in range(1, 7)]
        blocks = terrain_blocks(ex.client, column, dimension="overworld", force=True, opaque=False,
                                reason="补木连续无路后核对脚下树冠与高度")
        floor, below, deeper, *lower = (bare(blocks.get(p, {}).get("name")) for p in column)
        if is_tree_support(floor):
            return CanopyLogRouteBlocked(state, tuple(status["pos"]))
        air = ("air", "cave_air")
        if _full(floor) and is_safe_solid_floor(floor) and below in air and deeper in air:
            # Require an observed lower surface, not just missing/empty voxels below the tread.
            ground = next((name for name in lower if name not in air), "")
            high_perch = _full(ground) and is_safe_solid_floor(ground)
    # The incident was on grass, but adjacent leaves closed off the local exits.
    if high_perch or canopy_candidate(ex, state, status):
        card_hit("C-1344", "C-1188：树叶围困或高离地站位连续无路，交接相邻短步脱困")
        return CanopyLogRouteBlocked(state, tuple(status["pos"]), local_exit=True)
    return None
