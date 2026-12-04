"""Try canopy recovery at session arrival or after repeated same-place stalls."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..client import ApiError, FATAL
from ..planner.skill_choice import meets_verification
from ..skills.canopy_escape import DescendCanopy, can_rework_canopy, canopy_candidate
from ..skills.sightline import Cell, Point3, block_cell

if TYPE_CHECKING:
    from .policy import PlanDecision, RulePlanner

_STALLS = {"stalled", "stalled_early", "path_not_found"}
_RETRY_RADIUS_SQ = 4 ** 2
_Context = tuple[tuple[str, int, int], int | None]


def _near(origin: Point3, pos: Point3) -> bool:
    return math.hypot(pos[0] - origin[0], pos[2] - origin[2]) < 1.5


def choose_night_canopy_descent(rules: RulePlanner, state, st, shelter_goal: str) -> PlanDecision | None:
    """Spend one local descent attempt per failed shelter site before settling for a night hold."""
    from .policy import PlanDecision

    block = rules._environment_blocks.get(shelter_goal)
    site = block.active_failure if block is not None else None
    if (site is None or site.relocation_attempted or not can_rework_canopy(state, st)
            or rules.registry.get(DescendCanopy.name) is not DescendCanopy
            or not meets_verification(DescendCanopy, rules.min_verified)
            or rules.brake_blocks(DescendCanopy.name, state)):
        return None
    # The failed shelter plus unavailable scouting is new evidence after the initial descent.
    block.mark_relocation_attempted(site, rules._env_recovery_cell(state))
    card_hit("C-997", "夜间树冠封洞与探路均不可派发，先试一次近场下树")
    return PlanDecision(DescendCanopy(), "rule", "夜间树冠受阻，驻留前先尝试安全下树",
                        objective_deferred=True)


def reopen_shelter_after_canopy_descent(rules: RulePlanner, skill_name: str, shelter_goal: str) -> None:
    if skill_name != DescendCanopy.name:
        return
    block = rules._environment_blocks.get(shelter_goal)
    site = block.active_failure if block is not None else None
    if site is not None and site.relocation_attempted:
        # The prior rejection describes the crown, not the newly verified landing.
        block.release_active()
        card_hit("C-997", "树冠短降完成，释放旧站位的封洞挂起")


@dataclass(slots=True)
class _Streak:
    context: _Context
    origin: Point3
    count: int = 1


class CanopyRecovery:
    def __init__(self):
        self._streak: _Streak | None = None
        self._arrival: tuple[_Context, Cell] | None = None
        self._retry_after: dict[Cell, float] = {}

    def reset(self) -> None:
        self._streak = None
        self._arrival = None

    def mark_arrival(self, loop) -> None:
        """Arm one check for the ready foot cell, without clearing its cooldown."""
        self.reset()
        pos = loop._pos_tuple(loop.state.st)
        self._arrival = (self.context(loop.state, loop.executor), block_cell(pos)) if pos is not None else None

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
        scout_pit = code in ("envblocked", "env_blocked") and detail.startswith("探索反复落在同一凹坑")
        if (start is None or end is None or not _near(start, end)
                or context[0][0] != "overworld" or context[1] is None or context != self.context(state, loop.executor)
                or state.safety_intent or state.in_safe_mode or state.get_active_escape()
                or not (scout_pit or code in _STALLS or detail in _STALLS or "未确认安全落地" in detail)):
            self.reset()
            return
        streak = self._streak
        if streak and streak.context == context and _near(streak.origin, start) and _near(streak.origin, end):
            streak.count = min(streak.count + 1, 3)
        else:
            self._streak = _Streak(context, start)
        if scout_pit:
            card_hit("C-997", "同位反复落坑的探路环境失败计入树冠卡停")

    def _cooling_down(self, cell: Cell, now: float) -> bool:
        if self._retry_after.get(cell, 0.0) > now:
            return True
        x, y, z = cell
        for (sx, sy, sz), until in self._retry_after.items():
            if until > now and sy == y and (sx - x) ** 2 + (sz - z) ** 2 <= _RETRY_RADIUS_SQ:
                card_hit("C-762", "同层四格内已尝试树冠脱困，沿用冷却")
                return True
        return False

    def choose(self, loop, pos: Point3 | None) -> PlanDecision | None:
        arrival, self._arrival = self._arrival, None
        streak = self._streak
        if arrival is None and streak is None:
            return None
        from .policy import CampaignPlanner, PlanDecision

        state, ex, planner = loop.state, loop.executor, loop.planner
        context = self.context(state, ex)
        if pos is None or not meets_verification(DescendCanopy, getattr(planner, "min_verified", "live")):
            self.reset()
            return None
        cell = block_cell(pos)
        on_arrival = arrival == (context, cell)
        if not on_arrival:
            if streak is None or streak.context != context or not _near(streak.origin, pos):
                self.reset()
                return None
            if streak.count < 3:
                return None
        if self._cooling_down(cell, loop._clock()):
            return None
        try:
            st = state.refresh_status(ex.client, max_age_s=0)
            pos = loop._pos_tuple(st)
            if pos is None or loop.safety.check(state) is not None:
                self.reset()
                return None
            if on_arrival:
                same_site = st.get("on_ground") is True and block_cell(pos) == cell
            else:
                same_site = _near(streak.origin, pos)
            if not same_site or not canopy_candidate(ex, state, st, dispatch=True):
                self.reset()
                return None
            # At arrival the Safety gate still wins, but routine night shelter
            # selection must not send the bot off the crown before descent.
            if (not on_arrival and isinstance(planner, CampaignPlanner)
                    and (urgent := planner.rules.choose_urgent_survival_or_safe_mode(state)) is not None):
                self.reset()
                # The night guard can itself select a bounded canopy retry.
                return urgent if isinstance(urgent.skill, DescendCanopy) else None
        except ApiError as err:
            if err.kind == FATAL:
                raise
            self.reset()
            return None
        self.reset()
        now, cell = loop._clock(), block_cell(pos)
        if context != self.context(state, ex) or self._cooling_down(cell, now):
            return None
        if not on_arrival and isinstance(planner, CampaignPlanner) and planner.rules.brake_blocks(DescendCanopy.name, state):
            return None
        self._retry_after = {site: until for site, until in self._retry_after.items() if until > now}
        self._retry_after[cell] = now + 45.0
        if on_arrival:
            card_hit("C-560", "会话就绪落脚树冠，首拍先派发安全下树")
            return PlanDecision(DescendCanopy(), "rule", "会话就绪落脚树冠，先安全下树")
        card_hit("C-359", "同位连续三次寻路卡停，插入树冠脱困")
        return PlanDecision(DescendCanopy(), "rule", "跨技能同位卡停，先脱离树冠")
