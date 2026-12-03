"""Live pick/food constraints shared by tactical and strategic goal ranking."""
import math

from ..cardhit import card_hit
from ..skills.items import bare
from ..skills.mine_return import is_in_known_mine
from ..skills.pick_budget import (
    IRON_PICK_INGOTS, deep_descent_pick_deficit, iron_pick_count, iron_pick_status, total_iron_pick_durability,
)
from ..skills.survival_food import cooked_food_count
from .subgoals import tool_ready

SMALL_GOALS = frozenset({
    "lava_bucket", "wax_on", "breed_an_animal", "tame_an_animal", "plant_seed",
    "tactical_fishing", "sleep_in_bed",
})
DIAMOND_READINESS_GOALS = frozenset({"mine_diamond", "prep_diamond_pickaxe"})
_MIN_PICK_USES = 80
_DIAMONDS_REQUIRED = {"mine_diamond": 1, "shiny_gear": 4, "prep_diamond_pickaxe": 3}


def diamond_survival_ready(state, hp):
    return hp >= 14 and cooked_food_count(state) >= 4


def diamond_goal_needs_pick(goal_id, state):
    needed = _DIAMONDS_REQUIRED.get(goal_id)
    if needed and state.count("diamond") < needed and not tool_ready(state, "pickaxe", "iron"):
        card_hit("C-330", "缺采钻镐且钻石不足，不从钻石目标回派炼铁")
        return True
    return False


def diamond_push_ready(state, is_day):
    st = state.st
    hp = st.get("health")
    pos = st.get("pos")
    if not (bare(st.get("dimension") or "overworld") == "overworld"
            and not state.inventory_dirty
            and (iron_pick_status(state) == "ok" or tool_ready(state, "pickaxe", "iron", _MIN_PICK_USES))
            and type(hp) in (int, float) and math.isfinite(hp) and diamond_survival_ready(state, hp)
            and (is_day is True or (pos and is_in_known_mine(state, pos)))):
        return False
    if (state.count("iron_ingot") >= IRON_PICK_INGOTS and isinstance(pos, (list, tuple)) and len(pos) == 3
            and type(pos[1]) in (int, float) and math.isfinite(pos[1])
            and total_iron_pick_durability(state) > 0
            and deep_descent_pick_deficit(state, pos[1])):
        from .starter_skills import CraftGear

        # The existing core-gear pass already dispatches this restock before armor and goal expansion.
        spare = CraftGear(item="iron_pickaxe")
        if spare.can_start(state) and not spare.is_cooling(state):
            card_hit("C-413", "深钻耐久不足且可补铁镐，暂不加权直推采钻")
            return False
    return True


def diamond_priority_roi(roi, side_roi):
    """Boost just enough to beat side goals, even if their measured costs are very low."""
    if 0 < roi <= side_roi:
        card_hit("C-330", "持健康铁级镐，挖钻 ROI 提到小目标前")
        return roi * ((side_roi + 1e-6) / roi)
    return roi


def has_spare_pick(state):
    return (not state.inventory_dirty and iron_pick_count(state) >= 2
            and tool_ready(state, "pickaxe", "iron", _MIN_PICK_USES))
