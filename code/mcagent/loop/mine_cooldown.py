"""Short tactical retries worth waiting out on the underground mainline."""
from __future__ import annotations

import math

from mcagent.cardhit import card_hit

from ..runtime import State, is_mine_night_window
from ..skills.mine_return import is_in_known_mine
from ..skills.night_mine_branch import covered_mine_stair_cooling
from ..skills.sightline import block_cell
from ..skills.surface_return import has_surface_exemption
from ..skills.world_memo import memo_for
from .goals import CORE_MAINLINE_GOALS

MINE_RETRY_WAKE = "cooldown_expired"
MineRetry = tuple[str, float]  # tactical goal ID, seconds until its skill is ready


def earlier_mine_retry(
    current: MineRetry | None, goal_id: str, skill: str, remaining: float | None, *, state: State,
) -> MineRetry | None:
    if remaining is None or not 0 < remaining <= 30 or (current is not None and current[1] <= remaining):
        return current
    # A downstream goal may be waiting for ore through a supply step, e.g. iron_tools -> smelt_iron.
    if ((goal_id in CORE_MAINLINE_GOALS or goal_id == "shiny_gear") and skill in ("smelt_iron", "mine_diamond")
            or goal_id == "shiny_gear" and skill == "craft_diamond_gear"
            or goal_id == skill == "night_mine_branch"):
        st = state.st
        if (not is_mine_night_window(st) and not state.is_in_sealed_shelter()
                and covered_mine_stair_cooling(state, st)):
            card_hit("C-1224", "同一失败矿梯脚格仍在冷却，不以矿务短等待阻止换位")
            return current
        return goal_id, remaining
    return current


def in_mine_retry_location(state: State) -> bool:
    st = state.snapshot()
    dim = str(st.get("dimension") or "overworld").strip().lower().removeprefix("minecraft:")
    pos = st.get("pos")
    if (dim != "overworld" or not isinstance(pos, (list, tuple)) or len(pos) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) for v in pos)):
        return False
    shaft = memo_for(state).get_mine_shaft(dimension=dim)
    x, y, z = pos
    # Shallow recorded treads are still part of the entrance, not a costly descent.
    if shaft is not None and y > shaft["entry"][1] - 6:
        return False
    if has_surface_exemption(state, block_cell(pos)):
        return False
    if is_in_known_mine(state, pos, recorded_only=True):
        card_hit("C-318", "已走入登记的深矿道，可保护主线续探")
        return True
    if shaft is not None:
        for key in ("entry", "lowest_pos"):
            ax, _, az = shaft[key]
            if math.hypot(x - ax - 0.5, z - az - 0.5) <= 48:
                card_hit("C-318", "深于井口至少六格且距矿井锚点48格内，保护偏离矿梯的支道")
                return True
    return False
