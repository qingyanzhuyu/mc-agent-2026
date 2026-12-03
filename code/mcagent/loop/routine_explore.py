"""Bound consecutive campaign fallback surveys and scouts without new evidence."""
from __future__ import annotations

from ..cardhit import card_hit
from ..runtime import State
from ..skills.world_memo import memo_for

ROUTINE_EXPLORE_WAKE = "routine_explore_backoff"
_DRY_ATTEMPT_LIMIT = 4
_RETRY_DELAY_S = 45.0


class RoutineExploreBudget:
    def __init__(self) -> None:
        self._evidence: tuple[tuple[str, int, int], int] | None = None
        self.reset()

    def reset(self) -> None:
        self._attempts = 0
        self._retry_at: float | None = None

    def admit(self, state: State, now: float) -> float | None:
        """Consume one dispatch or return seconds until one more probe is allowed."""
        evidence = state.world_scope(), memo_for(state).landmark_version
        if evidence != self._evidence:
            self._evidence = evidence
            self.reset()
        if self._attempts < _DRY_ATTEMPT_LIMIT:
            self._attempts += 1
            return None
        if self._retry_at is None:
            self._retry_at = now + _RETRY_DELAY_S
            card_hit("C-657", "常规探图未发现新地标且未推进目标，暂停交替派发")
        if now < self._retry_at:
            return self._retry_at - now
        self._retry_at = None  # One trial, not a new burst, unless evidence changes.
        return None
