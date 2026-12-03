"""Post-iron progression, equipment upgrades and shared side-target evidence."""
from __future__ import annotations

from itertools import chain
import math

from ..cardhit import card_hit
from ..runtime import Replan
from ..skills.diamond import DIAMOND_ARMOR_ORDER, _already_has_gear, diamond_gear_inputs_ready
from ..skills.iron_gear import _affordable
from ..skills.items import bare
from ..skills.mine_return import is_in_known_mine
from ..skills.pick_budget import (
    IRON_ARMOR_ORDER, IRON_PICK_INGOTS, core_iron_gear_reserve, deep_descent_pick_deficit,
    iron_pick_count, iron_pick_status, total_iron_pick_durability,
)
from ..skills.recipes import RECIPES
from ..skills.sightline import block_center, feet_pos
from ..skills.survival_farm import _FEEDS
from ..skills.survival_food import cooked_food_count, inventory_food_restore
from .subgoals import tool_ready

DIAMOND_DEFERRED_GOALS = frozenset({
    "wax_on", "breed_an_animal", "tame_an_animal", "plant_seed", "tactical_fishing",
    "heart_transplanter", "safely_harvest_honey", "crafters_crafting_crafters",
    "brush_armadillo", "tadpole_in_a_bucket", "leash_all_frog_variants", "axolotl_in_a_bucket",
    "ride_a_boat_with_a_goat", "spyglass_at_parrot",
})
SMALL_GOALS = DIAMOND_DEFERRED_GOALS | {"lava_bucket", "sleep_in_bed"}
DIAMOND_READINESS_GOALS = frozenset({"mine_diamond", "prep_diamond_pickaxe"})
_MIN_PICK_USES = 80
_DIAMONDS_REQUIRED = {"mine_diamond": 1, "shiny_gear": 4, "prep_diamond_pickaxe": 3}


POST_IRON_CORE_ORDER = (
    "iron_tools", "obtain_armor", "mine_diamond", "prep_diamond_pickaxe",
    "shiny_gear", "form_obsidian", "enter_the_nether",
)
POST_IRON_CORE_GOALS = frozenset((*POST_IRON_CORE_ORDER, "smelt_iron"))
_CORE_PRIORITY = {goal: priority for priority, goal in enumerate(
    reversed((*POST_IRON_CORE_ORDER, "smelt_iron")), start=1,
)}
IMMEDIATE_OPPORTUNITY_GOALS = frozenset({"sleep_in_bed", "deflect_arrow", "lava_bucket"})
HIVE_GOALS = frozenset({"wax_on", "safely_harvest_honey"})
_ANIMAL_TARGETS = {
    "brush_armadillo": ("armadillo",),
    "tadpole_in_a_bucket": ("tadpole",),
    "axolotl_in_a_bucket": ("axolotl",),
    "ride_a_boat_with_a_goat": ("goat",),
    "spyglass_at_parrot": ("parrot",),
    "leash_all_frog_variants": ("frog", "tadpole"),
    "tame_an_animal": ("wolf", "cat"),
    "breed_an_animal": tuple(_FEEDS),
}
EXACT_SIDE_TARGET_GOALS = frozenset((*_ANIMAL_TARGETS, "heart_transplanter"))
_SURFACE_GOALS = (frozenset(_ANIMAL_TARGETS) - {"axolotl_in_a_bucket"}) | HIVE_GOALS | {
    "heart_transplanter", "plant_seed",
}
_SURFACE_LANDMARKS = frozenset({
    "bee_nest", "village", "pillager_outpost", "meadow", "powder_snow",
    "savanna", "badlands", "swamp", "mangrove_swamp", "jungle", "goat", "jagged_peaks",
    "frozen_peaks", "snowy_slopes", "pale_garden", "warm_ocean", "warm_ocean_ruins",
})


def post_iron_core_active(state, completed_advs):
    return "minecraft:story/enter_the_nether" not in completed_advs and (
        "minecraft:story/smelt_iron" in completed_advs
        or state.count("iron_ingot") > 0 or state.count("iron_pickaxe") > 0
    )


def post_iron_core_priority(goal_id):
    return _CORE_PRIORITY.get(goal_id, 0)


def _near_unblocked(memo, dim, origin, pos, radius, *, height=None, block=False):
    x, _, z = block_center(pos) if block else pos
    return (
        (height is None or abs(pos[1] - origin[1]) <= height)
        and math.hypot(x - origin[0], z - origin[2]) <= radius
        and not memo.is_blocked(pos, dimension=dim)
    )


def _surface_blocked(state, dim, origin):
    return state.is_in_sealed_shelter() or (dim == "overworld" and is_in_known_mine(state, origin))


def hive_opportunity_reason(goal, state, status, memo):
    dim = state.world_scope()[0]
    try:
        origin = feet_pos(status)
    except Replan:
        return "未观测到可用蜂巢（缺少当前位置）"
    if status.get("alive") is False or dim != "overworld" or _surface_blocked(state, dim, origin):
        return "未观测到可用蜂巢（不在可前往蜂巢的地表，或身处地下矿道/封口洞）"
    if goal.id == "wax_on" and state.count("honeycomb"):
        return ""
    if any(_near_unblocked(memo, dim, origin, pos, 48, height=10, block=True)
           for pos in memo.landmarks("bee_nest", dimension=dim)):
        return ""
    return "未观测到可用蜂巢（需水平 48 格、高差 10 格内且未处于不可达冷却）"


def side_target_confirmed_reachable(goal, state, status, memo) -> str:
    """Require observed, nearby candidates; the skill still checks actual paths and line of sight."""
    gid = goal.id
    if gid in POST_IRON_CORE_GOALS:
        return ""
    if gid in HIVE_GOALS:
        return hive_opportunity_reason(goal, state, status, memo)
    species = _ANIMAL_TARGETS.get(gid)
    if species is None and gid not in _SURFACE_GOALS and not goal.requires_landmarks:
        return ""
    scope = state.world_scope()
    dim = scope[0]
    try:
        origin = feet_pos(status)
    except Replan:
        return "缺少当前位置，无法确认支线目标在近场"
    surface = gid in _SURFACE_GOALS or (
        dim == "overworld" and any(
            set(req.split("|")) <= _SURFACE_LANDMARKS for req in goal.requires_landmarks
        )
    )
    if surface and _surface_blocked(state, dim, origin):
        return "身处地下矿道或封口洞，暂缓纯地表目标"
    if gid == "heart_transplanter":
        # Exact resource cells survive coalescing of pale-garden landmark anchors.
        observed = (e.pos for e in memo.query("structure", dimension=dim) if e.block == "creaking_heart")
        if any(_near_unblocked(memo, dim, origin, pos, 32, height=12, block=True)
               for pos in chain(memo.landmarks("creaking_heart", dimension=dim), observed)):
            return ""
        return "附近未实见可达嘎枝之心，仅有苍白之园线索不足"
    if species is not None:
        if gid == "tame_an_animal":
            species = (("wolf",) if state.count("bone") else ()) + (
                ("cat",) if state.count("cod") or state.count("salmon") else ()
            )
        elif gid == "breed_an_animal" and (animal := goal.args_dict.get("animal", "auto")) != "auto":
            species = (animal,)
        for row in memo.recent_objective_entities(scope, max_age_s=50):
            health = row.get("health")
            if bare(row.get("name")) not in species or (isinstance(health, (int, float)) and health <= 0):
                continue
            if gid == "tame_an_animal" and row.get("tamed"):
                continue
            if _near_unblocked(memo, dim, origin, row["pos"], 48):
                return ""
        if any(_near_unblocked(memo, dim, origin, pos, 48, block=True)
               for pos in memo.entity_landmark_positions(species, dimension=dim)):
            return ""
        return "附近未观察到可达的成对动物" if gid == "breed_an_animal" else "附近未实见可达的对应动物"
    for req in goal.requires_landmarks:
        if not any(_near_unblocked(memo, dim, origin, pos, 48, block=True)
                   for pos in memo.biome_or_landmark_positions(req, dimension=dim)):
            return f"附近没有已记录且未受阻的目标地标：{req}"
    return ""


def diamond_survival_ready(state, hp):
    if hp < 14:
        return False
    if cooked_food_count(state) >= 4:
        return True
    if inventory_food_restore(state) >= 16 or (hp >= 18 and (state.st.get("food") or 0) >= 18):
        card_hit("C-387", "熟食不足四份时凭食物储备或当前血饱放行采钻")
        return True
    return False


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
