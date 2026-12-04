"""Session-local yield after an expensive or repeated automatic daytime shelter failure."""
from __future__ import annotations

from collections.abc import Callable, Collection
from math import floor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..skills.spawn_shelter import BuildSpawnShelter
from ..skills.night_refuge import mine_refuge_route
from ..skills.world_memo import memo_for
from .goals import GoalSpec, is_goal_achieved

if TYPE_CHECKING:
    from ..runtime import State
    from ..skills.base import Skill
    from .policy import PlanDecision


@dataclass(frozen=True)
class _Hold:
    state: State
    until: float
    advancements: frozenset[str]
    achieved_goals: frozenset[str]


class DayShelterYield:
    def __init__(self, clock: Callable[[], float]):
        self._clock = clock
        self._hold: _Hold | None = None
        self._last_failure: tuple[State, float, bool] | None = None
        self.attempt: tuple[BuildSpawnShelter, State, tuple] | None = None
        self._site_missed_once: set[tuple] = set()
        self._site_holds: dict[tuple, float] = {}

    @staticmethod
    def _site(state: State) -> tuple:
        x, _, z = state.pos
        return state, state.world_scope(), floor(x / 16), floor(z / 16)

    def begin(self, skill: BuildSpawnShelter, state: State) -> None:
        self.attempt = skill, state, self._site(state)

    def suspended(self, state: State) -> bool:
        if state.st.get("pos") is None:
            return False
        if (memo_for(state).get_respawn_bed() is not None
                or mine_refuge_route(state, state.st, radius=64)):
            card_hit("C-1343", "并入 C-1271：已有绑定床或 64 格内有可用旧矿道，白天不再造棚")
            return True
        site = self._site(state)
        if (until := self._site_holds.get(site)) is not None:
            if self._clock() < until:
                card_hit("C-1343", "并入 C-1271：同区建棚连败，300 秒内让位于生产作业")
                return True
            del self._site_holds[site]
        return False

    def active(self, state: State, advancements: Collection[str]) -> bool:
        hold = self._hold
        if hold is None or hold.state is not state:
            return False
        if self._clock() >= hold.until or not hold.advancements.issuperset(advancements):
            self._hold = None
            return False
        return True

    def finish_attempt(
        self, skill_name: str, ok: bool, elapsed_s: float, advancements: Collection[str],
        goals: Collection[GoalSpec], *, skill: Skill | None = None, session_interrupted: bool = False,
    ) -> None:
        attempt, self.attempt = self.attempt, None
        if attempt is None:
            return
        built, state, site = attempt
        if skill_name != built.name or (skill is not None and skill is not built):
            return
        if session_interrupted and built.near_complete_only:
            return
        if ok:
            self._site_missed_once.discard(site)
            self._site_holds.pop(site, None)
        elif site in self._site_missed_once:
            self._site_missed_once.remove(site)
            self._site_holds[site] = self._clock() + 300
        else:
            self._site_missed_once.add(site)
        if ok:
            self._last_failure = None
            return
        if self.active(state, advancements):
            return
        now = self._clock()
        expensive_failure = elapsed_s > 45.0 and built.started_new_tier1
        includes_interruption = session_interrupted
        if not expensive_failure:
            last = self._last_failure
            # Leave dispatch time after the shelter site's own 180-second cooldown.
            if last is None or last[0] is not state or (gap := now - last[1]) > 240.0:
                self._last_failure = state, now, session_interrupted
                return
            includes_interruption |= last[2]
            if not includes_interruption:
                if gap > 180.0:
                    card_hit("C-879", "接住超过 180 秒的白天建棚连败，让位 240 秒")
                else:
                    card_hit("C-838", "180 秒内同一会话两次白天自动建棚失败，让位 240 秒")
        self._last_failure = None
        self._hold = _Hold(
            state, now + 240.0, frozenset(advancements),
            frozenset(g.id for g in goals if is_goal_achieved(g, state, advancements)),
        )
        if includes_interruption:
            card_hit("C-1263", "日间完整建棚会话中断触发 240 秒施工让位窗口")

    def confirm_goal(self, goal: GoalSpec, skill_name: str, advancements: Collection[str]) -> None:
        hold = self._hold
        if (hold is not None and goal.skill == skill_name and skill_name not in ("gather_wood", BuildSpawnShelter.name)
                and goal.id not in hold.achieved_goals and self.active(hold.state, advancements)
                and not hold.state.inventory_dirty and is_goal_achieved(goal, hold.state, advancements)):
            self._hold = None


def record_shelter_yield(choice: PlanDecision) -> PlanDecision:
    if choice.skill is not None and choice.skill.name != BuildSpawnShelter.name:
        card_hit("C-274", f"日间完整建棚长失败后让位，改派 {choice.skill.name}")
    return choice
