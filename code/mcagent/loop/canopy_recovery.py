"""Admit at most one canopy recovery per cell per 45 seconds of repeated stalls."""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..cardhit import card_hit
from ..client import ApiError, FATAL
from ..planner.skill_choice import meets_verification
from ..skills.canopy_escape import DescendCanopy, canopy_candidate
from ..skills.sightline import Cell, Point3, block_cell
from .policy import CampaignPlanner, PlanDecision

_STALLS = {"stalled", "stalled_early", "path_not_found"}
_Context = tuple[tuple[str, int, int], int | None]


def _near(origin: Point3, pos: Point3) -> bool:
    return math.hypot(pos[0] - origin[0], pos[2] - origin[2]) < 1.5


@dataclass(slots=True)
class _Streak:
    context: _Context
    origin: Point3
    count: int = 1


class CanopyRecovery:
    def __init__(self):
        self._streak: _Streak | None = None
        self._retry_after: dict[Cell, float] = {}

    def reset(self) -> None:
        self._streak = None

    @staticmethod
    def context(state, executor) -> _Context:
        return state.world_scope(), getattr(executor, "_preempt_epoch", None)

    def sample(self, loop, start: Point3, receipt=None) -> Point3 | None:
        for snap in (loop.state.st, receipt):
            if not isinstance(snap, dict) or (pos := loop._pos_tuple(snap)) is None:
                continue
            if self._streak is not None and not _near(self._streak.origin, pos):
                self.reset()
            if not _near(start, pos):
                return None
        return start

    def record_failure(self, loop, context: _Context, start: Point3 | None, code: str, detail: str) -> None:
        state = loop.state
        end = loop._pos_tuple(state.st)
        if (start is None or end is None or not _near(start, end)
                or context[0][0] != "overworld" or context[1] is None or context != self.context(state, loop.executor)
                or state.safety_intent or state.in_safe_mode or state.get_active_escape()
                or not (code in _STALLS or detail in _STALLS or "未确认安全落地" in detail)):
            self.reset()
            return
        streak = self._streak
        if streak and streak.context == context and _near(streak.origin, start) and _near(streak.origin, end):
            streak.count = min(streak.count + 1, 3)
        else:
            self._streak = _Streak(context, start)

    def choose(self, loop, pos: Point3 | None) -> PlanDecision | None:
        if (streak := self._streak) is None:
            return None
        state, ex, planner = loop.state, loop.executor, loop.planner
        if (pos is None or not _near(streak.origin, pos) or streak.context != self.context(state, ex)
                or not meets_verification(DescendCanopy, getattr(planner, "min_verified", "live"))):
            self.reset()
            return None
        if streak.count < 3 or self._retry_after.get(block_cell(pos), 0.0) > loop._clock():
            return None
        try:
            st = state.refresh_status(ex.client, max_age_s=0)
            pos = loop._pos_tuple(st)
            if (pos is None or not _near(streak.origin, pos) or loop.safety.check(state) is not None
                    or not canopy_candidate(ex, state, st, dispatch=True)):
                self.reset()
                return None
            # Leave the normal planner in charge of urgent-skill selection and bookkeeping.
            if isinstance(planner, CampaignPlanner) and planner.rules.choose_urgent_survival_or_safe_mode(state) is not None:
                self.reset()
                return None
        except ApiError as err:
            if err.kind == FATAL:
                raise
            self.reset()
            return None
        self.reset()
        now, cell = loop._clock(), block_cell(pos)
        if streak.context != self.context(state, ex) or self._retry_after.get(cell, 0.0) > now:
            return None
        self._retry_after = {site: until for site, until in self._retry_after.items() if until > now}
        self._retry_after[cell] = now + 45.0
        card_hit("C-359", "同位连续三次寻路卡停，插入树冠脱困")
        return PlanDecision(DescendCanopy(), "rule", "跨技能同位卡停，先脱离树冠")
