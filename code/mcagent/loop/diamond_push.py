"""Live constraints and equipment upgrades for the iron-to-diamond line."""
import math

from ..cardhit import card_hit
from ..skills.diamond import DIAMOND_ARMOR_ORDER, _already_has_gear, diamond_gear_inputs_ready
from ..skills.iron_gear import _affordable
from ..skills.items import bare
from ..skills.mine_return import is_in_known_mine
from ..skills.pick_budget import (
    IRON_ARMOR_ORDER, IRON_PICK_INGOTS, core_iron_gear_reserve, deep_descent_pick_deficit,
    iron_pick_count, iron_pick_status, total_iron_pick_durability,
)
from ..skills.recipes import RECIPES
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


def _diamond_push_context_ready(state, is_day):
    st = state.st
    hp = st.get("health")
    pos = st.get("pos")
    return (bare(st.get("dimension") or "overworld") == "overworld"
            and not state.inventory_dirty
            and (iron_pick_status(state) == "ok" or tool_ready(state, "pickaxe", "iron", _MIN_PICK_USES))
            and type(hp) in (int, float) and math.isfinite(hp) and diamond_survival_ready(state, hp)
            and (is_day is True or (pos and is_in_known_mine(state, pos))))


def _deep_descent_deficit_with_iron(state):
    pos = state.st.get("pos")
    return (state.count("iron_ingot") >= IRON_PICK_INGOTS and isinstance(pos, (list, tuple)) and len(pos) == 3
            and type(pos[1]) in (int, float) and math.isfinite(pos[1])
            and total_iron_pick_durability(state) > 0
            and deep_descent_pick_deficit(state, pos[1]))


def deep_descent_restock_needed(state, is_day):
    return _deep_descent_deficit_with_iron(state) and _diamond_push_context_ready(state, is_day)


def diamond_push_ready(state, is_day):
    if not _diamond_push_context_ready(state, is_day):
        return False
    if _deep_descent_deficit_with_iron(state):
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


_IRON_UPGRADES = tuple((item, dict(RECIPES[item].ingredients)["iron_ingot"]) for item in ("shield", *IRON_ARMOR_ORDER))
_SHINY_GEAR = "minecraft:story/shiny_gear"
_OBTAIN_ARMOR = "minecraft:story/obtain_armor"


def next_core_gear_upgrade(state, completed_advs) -> tuple[str, dict, str, str | None] | None:
    """Choose an in-bag upgrade; callers still enforce safety, worksite and cooldown."""
    if state.inventory_dirty:
        return None
    diamonds = state.count("diamond")
    if diamonds >= 3:
        if not _already_has_gear("diamond_pickaxe", state):
            if diamond_gear_inputs_ready("diamond_pickaxe", state):
                return ("craft_diamond_gear", {"item": "diamond_pickaxe"},
                        "钻石与木料已齐，先升级钻石镐", "prep_diamond_pickaxe")
        else:
            for item in DIAMOND_ARMOR_ORDER:
                if _already_has_gear(item, state):
                    continue
                # Save up for the next priority slot instead of spending 5 on a helmet first.
                if diamond_gear_inputs_ready(item, state):
                    gid = "shiny_gear" if item == "diamond_boots" and _SHINY_GEAR not in completed_advs else None
                    return "craft_diamond_gear", {"item": item}, f"钻石已足，补齐 {item}", gid
                break

    ingots = state.count("iron_ingot")
    if ingots < 1 or (surplus := ingots - core_iron_gear_reserve(state)) <= 0:
        return None
    for item, cost in _IRON_UPGRADES:
        if surplus < cost or state.count(item):
            continue
        if item == "shield":
            if not _affordable(item, state):
                continue
        elif _already_has_gear("diamond_" + item.removeprefix("iron_"), state):
            continue
        gid = "obtain_armor" if item != "shield" and _OBTAIN_ARMOR not in completed_advs and not any(
            state.count(piece) for piece in IRON_ARMOR_ORDER
        ) else None
        return "craft_iron_gear", {"item": item}, f"用富余铁锭补齐 {item}", gid
    return None
