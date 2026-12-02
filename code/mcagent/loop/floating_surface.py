"""Dispatch budget for precautionary surfacing while already afloat."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..cardhit import card_hit

if TYPE_CHECKING:
    from ..runtime import State


@dataclass
class FloatingSurfaceBudget:
    _scope: tuple[str, int, int] | None = None
    _attempts: int = 0
    _resume_at: float | None = None

    def observe(self, state: State, st: dict) -> None:
        if self._scope is not None and (
            (st.get("in_water") is False and st.get("on_ground") is True)
            or st.get("submerged") or state.world_scope() != self._scope
        ):
            self._scope = self._resume_at = None
            self._attempts = 0

    def dispatch(self, state: State) -> None:
        self._scope = state.world_scope()
        self._attempts += 1

    def defers(self, now: float) -> bool:
        if self._attempts < 2:
            return False
        if self._resume_at is None:
            self._resume_at = now + 20.0
            card_hit("C-367", "两次上浮后仍漂在水面，20 秒内交给探图寻岸")
        if now < self._resume_at:
            return True
        self._attempts = 0
        self._resume_at = None
        return False
