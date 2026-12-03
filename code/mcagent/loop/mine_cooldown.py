"""Short tactical retries worth waiting out on the underground mainline."""
from __future__ import annotations

import math

from ..runtime import State
from ..skills.mine_return import is_in_known_mine
from ..skills.world_memo import memo_for
from .goals import CORE_MAINLINE_GOALS

MINE_RETRY_WAKE = "cooldown_expired"
MineRetry = tuple[str, float]  # tactical goal ID, seconds until its skill is ready


def earlier_mine_retry(current: MineRetry | None, goal_id: str, skill: str, remaining: float | None) -> MineRetry | None:
    if remaining is None or not 0 < remaining <= 30 or (current is not None and current[1] <= remaining):
        return current
    # A downstream goal may be waiting for ore through a supply step, e.g. iron_tools -> smelt_iron.
    if ((goal_id in CORE_MAINLINE_GOALS or goal_id == "shiny_gear") and skill in ("smelt_iron", "mine_diamond")
            or goal_id == "shiny_gear" and skill == "craft_diamond_gear"):
        return goal_id, remaining
    return current


def in_mine_retry_location(state: State) -> bool:
    st = state.snapshot()
    dim = str(st.get("dimension") or "overworld").strip().lower().removeprefix("minecraft:")
    pos = st.get("pos")
    if (dim != "overworld" or not isinstance(pos, (list, tuple)) or len(pos) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in pos)):
        return False
    if is_in_known_mine(state, pos):
        return True
    shaft = memo_for(state).get_mine_shaft(dimension=dim)
    return shaft is not None and pos[1] < shaft["entry"][1] - 6
