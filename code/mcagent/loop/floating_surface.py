"""Per-foot-cell dispatch budget for shore attempts while already afloat."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..cardhit import card_hit
from ..runtime import Replan
from ..skills.ocean_surface import SEA_SURFACE_Y, surface_wave_pos
from ..skills.sightline import Cell, block_cell

if TYPE_CHECKING:
    from ..runtime import State

_BACKOFF_S = (20.0, 60.0, 180.0)


def _foot_cell(st: dict) -> Cell | None:
    try:
        return block_cell(st.get("pos"))
    except Replan:
        return None


@dataclass
class FloatingSurfaceBudget:
    _scope: tuple[str, int, int] | None = None
    _cell: Cell | None = None
    _attempts: int = 0
    _resume_at: float | None = None

    @property
    def attempted(self) -> bool:
        return self._attempts > 0

    def observe(self, state: State, st: dict) -> None:
        if self._scope is None:
            return
        cell = _foot_cell(st) if st.get("in_water") is True else None
        swell = surface_wave_pos(st, min_oxygen=12) is not None
        changed_cell = self._cell is not None and cell is not None and cell != self._cell
        vertical_only = (changed_cell and swell and cell[::2] == self._cell[::2]
                         and SEA_SURFACE_Y - 2 <= self._cell[1] <= SEA_SURFACE_Y)
        if (
            (st.get("in_water") is False and st.get("on_ground") is True)
            or (st.get("submerged") and not swell) or state.world_scope() != self._scope
            or (changed_cell and not vertical_only)
        ):
            self._scope = self._cell = self._resume_at = None
            self._attempts = 0
        elif cell is not None:
            if swell and (st.get("submerged") or vertical_only):
                card_hit("C-852", "同一海面脚列短暂起伏，保留登岸退避")
            self._cell = cell

    def dispatch(self, state: State) -> None:
        self._scope = state.world_scope()
        if (cell := _foot_cell(state.st)) is not None:
            self._cell = cell
        self._attempts += 1
        self._resume_at = None  # A new delay starts after this attempt, not during it.

    def defers(self, now: float, *, max_delay_s: float = _BACKOFF_S[-1]) -> bool:
        if self._attempts < 2:
            return False
        if self._resume_at is None:
            delay = _BACKOFF_S[min(self._attempts - 2, len(_BACKOFF_S) - 1)]
            if delay > max_delay_s:
                delay = max_delay_s
                card_hit("C-737", "有顶水路换气后限制同格复查等待")
            self._resume_at = now + delay
            if self._attempts == 2:
                card_hit("C-367", "两次登岸后仍漂在水面，先暂缓 20 秒")
            card_hit("C-445", f"同一水格登岸未果，安全复核 {delay:g} 秒，不改派探图重复登岸")
        return now < self._resume_at
