"""Outpost approach backoff for allay delivery, separate from observed-entity actions."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import Executor, Replan, State
from .base import failure, rec
from .field import scan_entities
from .landmark_nav import select_landmark_anchor, walk_to_landmark_anchor
from .mine_return import has_open_mine_ceiling, is_in_known_mine, is_underground_in_mine, return_to_surface_from_mine
from .sightline import Cell, Point3, block_cell, point3

OUTPOST = "pillager_outpost"
ALLAY_RADIUS = 24
_BACKOFF_S = 120.0
_START_RADIUS_SQ = 8.0 ** 2
_RECHECK_S = 5.0


class AllayApproachDeferred(Replan):
    """Only the approach is paused; a fresh entity sighting can still justify delivery."""


@dataclass(frozen=True, slots=True)
class _FailedApproach:
    anchor: tuple[str, Cell]
    origin: Point3
    underground: bool
    until: float

    def matches(self, anchor: tuple[str, Cell], pos: Point3, now: float) -> bool:
        return (now < self.until and self.anchor == anchor
                and (pos[0] - self.origin[0]) ** 2 + (pos[2] - self.origin[2]) ** 2 <= _START_RADIUS_SQ)


@dataclass(slots=True)
class _Approaches:
    failures: list[_FailedApproach] = field(default_factory=list)
    probe_site: tuple[tuple[str, int, int], Cell] | None = None
    probe_until: float = 0.0
    saw_allay: bool = False
    open_ceiling: bool = False


_approaches: WeakKeyDictionary[State, _Approaches] = WeakKeyDictionary()


def _current_probe(approaches: _Approaches, state: State, pos: Point3, now: float) -> bool:
    return now < approaches.probe_until and approaches.probe_site == (state.world_scope(), block_cell(pos))


def _left_mine(failed: _FailedApproach, pos: Point3, open_ceiling: bool) -> bool:
    return failed.underground and open_ceiling and block_cell(pos) != block_cell(failed.origin)


def _at_mine_exit(ex: Executor, state: State, pos: Point3, failures: list[_FailedApproach]) -> bool:
    return (
        state.st.get("on_ground") is True
        and any(f.underground and block_cell(f.origin) != block_cell(pos) for f in failures)
        and not state.is_in_sealed_shelter() and not is_in_known_mine(state, pos)
        and has_open_mine_ceiling(ex, pos)
    )


def allay_approach_blocked(state: State) -> str:
    """Read only; the loop samples changed terrain and nearby allays before selecting skills."""
    approaches = _approaches.get(state)
    if not approaches or (anchor := select_landmark_anchor(state, state.st, OUTPOST)) is None:
        return ""
    pos, now = point3(state.st.get("pos")), monotonic()
    probed = _current_probe(approaches, state, pos, now)
    blocked = any(f.matches(anchor, pos, now) and not _left_mine(f, pos, probed and approaches.open_ceiling)
                  for f in approaches.failures)
    if blocked and not (probed and approaches.saw_allay):
        card_hit("C-200", "同前哨站同起步区暂避，不派发无悦灵的接近")
        return f"前哨站 {anchor[1]} 从当前区域不可达，暂缓寻找悦灵"
    return ""


def observe_allay_approach(ex: Executor, state: State) -> None:
    approaches = _approaches.get(state)
    if not approaches or not state.ready:
        return
    now = monotonic()
    approaches.failures[:] = [f for f in approaches.failures if now < f.until]
    if not approaches.failures:
        _approaches.pop(state, None)
        return
    if (anchor := select_landmark_anchor(state, state.st, OUTPOST)) is None:
        return
    pos = point3(state.st.get("pos"))
    if now < approaches.probe_until:
        return
    matching = [f for f in approaches.failures if f.matches(anchor, pos, now)]
    if not matching:
        return
    site = (state.world_scope(), block_cell(pos))
    approaches.probe_until = now + _RECHECK_S
    approaches.probe_site = None
    try:
        scan = scan_entities(ex, state, "allay", radius=ALLAY_RADIUS)
        if not scan["ready"] or site != (state.world_scope(), block_cell(state.pos)):
            return
        approaches.saw_allay = bool(scan["entities"])
        approaches.open_ceiling = not approaches.saw_allay and _at_mine_exit(ex, state, pos, matching)
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return
    approaches.probe_site = site
    if approaches.saw_allay:
        card_hit("C-200", "新观察到附近悦灵，恢复交付派发")
    elif approaches.open_ceiling:
        card_hit("C-200", "核实已离开矿道顶板，恢复前哨站接近")


def approach_allay_outpost(ex: Executor, state: State):
    """Called only after a ready local entity scan found no allay."""
    st = state.st
    if (anchor := select_landmark_anchor(state, st, OUTPOST)) is None:
        return False
    pos, now = point3(st.get("pos")), monotonic()
    approaches = _approaches.get(state)
    if approaches is not None:
        matching = [f for f in approaches.failures if f.matches(anchor, pos, now)]
        open_ceiling = (
            approaches.open_ceiling if _current_probe(approaches, state, pos, now)
            else _at_mine_exit(ex, state, pos, matching)
        )
        if any(not _left_mine(f, pos, open_ceiling) for f in matching):
            card_hit("C-200", "复扫未见悦灵，跳过暂避中的前哨站移动")
            raise AllayApproachDeferred(f"前哨站 {anchor[1]} 从当前区域暂不可达")
    scope, epoch, hp = state.world_scope(), ex._preempt_epoch, state.hp
    dim, cell = anchor
    try:
        receipt = yield from walk_to_landmark_anchor(ex, cell, label=OUTPOST)
    except Replan as err:
        code, extra = failure(err)
        watchdog = code == "stalled" and str(err) == "stalled_early"
        cause = extra.get("cause") or extra.get("interrupted_by")
        if (not (code == "path_not_found" or watchdog) or (cause and not (watchdog and cause == "stop"))
                or extra.get("target_unloaded") or extra.get("dimension_changed")):
            raise
        state.refresh_status(ex.client, max_age_s=0)

        def safe_context() -> bool:
            return (state.world_scope() == scope and ex._preempt_epoch == epoch
                    and state.ready and state.st.get("alive") is not False and state.hp >= hp)

        if not safe_context():
            raise
        same_cell = block_cell(pos) == block_cell(state.pos)
        in_mine = dim == "overworld" and is_underground_in_mine(ex, state)
        if not safe_context():
            raise
        approaches = _approaches.setdefault(state, _Approaches())
        approaches.probe_site = None
        now = monotonic()
        approaches.failures[:] = [f for f in approaches.failures if now < f.until]
        approaches.failures.append(_FailedApproach(
            anchor, pos, dim == "overworld" and (is_in_known_mine(state, pos) or (same_cell and in_mine)),
            now + _BACKOFF_S,
        ))
        card_hit("C-200", f"{code} 暂避: {dim} {cell} 起步 {block_cell(pos)}")
        if in_mine:
            # The failed move already used this step's action slot. Give Safety a turn before recovering.
            yield rec("move_to", error_code=code, reason="allay_outpost_approach", landmark=OUTPOST)
            if safe_context():
                card_hit("C-200", "地下前哨站寻路已失败，交已有矿道返表")
                yield from return_to_surface_from_mine(ex, state, max_climb_steps=0)
        raise AllayApproachDeferred(str(err)) from err
    if (reason := receipt.get("interrupted_by")) or receipt.get("dimension_changed"):
        raise Replan("前哨站接近被中断") from ApiError("interrupted", "前哨站接近被中断", {"cause": reason})
    return True
