"""Discretionary dusk and mine-departure food work, based on carried supplies."""
from math import dist, inf, isfinite

from ..cardhit import card_hit
from ..runtime import Replan
from ..skills.camp_plan import EDIBLE_FOODS
from ..skills.field import _drop_name
from ..skills.night_shelter import is_night_shelter_window, safe_for_night_work
from ..skills.sightline import feet_pos
from ..skills.survival_food import (
    FOOD_RESTORE, FOOD_SOURCE_SCAN_RADIUS, PASSIVE_FOOD_MOBS,
    _FOOD_LANDMARK_KEY, _STATIC_FOOD_KEY, _STATIC_FOOD_RADIUS, _is_food_prey,
    food_hunt_stance_ready, has_ready_food_lease, leased_food_restore, raw_meat_count,
)
from ..skills.voxel_cache import voxel_cache_for
from ..skills.world_memo import memo_for
from .context import is_daytime

_FOOD_PREP_RESERVE = 16
_KNOWN_FOOD_LANDMARKS = (*PASSIVE_FOOD_MOBS, "sheep_flock")
_READY_FOOD_RESTORE = tuple((item, points) for item, points in FOOD_RESTORE.items() if item in EDIBLE_FOODS)


def in_dusk_food_window(st) -> bool:
    tick = st.get("time_of_day")
    return type(tick) in (int, float) and isfinite(tick) and 10500 <= tick % 24000 <= 12400


def _nearby_food_seen(state, origin) -> bool:
    for scan in state.recent_entity_observations(after=-inf):
        for row in scan.rows:
            if _is_food_prey(row) and dist(origin, row["pos"]) <= FOOD_SOURCE_SCAN_RADIUS:
                return True
            if _drop_name(row) in FOOD_RESTORE and dist(origin, row["pos"]) <= _STATIC_FOOD_RADIUS:
                return True
    dim = "overworld"
    cache = voxel_cache_for(state)
    if any(not cache.is_unreachable(_STATIC_FOOD_KEY, pos, dimension=dim) for pos in cache.observed_positions(
        ("hay_block", "sweet_berry_bush"), dimension=dim, origin=origin, radius=_STATIC_FOOD_RADIUS, after=-inf,
    )):
        return True
    memo = memo_for(state)
    return any(
        dist(origin, pos) <= FOOD_SOURCE_SCAN_RADIUS
        and not cache.is_unreachable(_FOOD_LANDMARK_KEY, pos, dimension=dim)
        for kind in _KNOWN_FOOD_LANDMARKS for pos in memo.landmarks(kind, dimension=dim)
    )


def choose_food_prep(rules, state, st, *, dusk: bool):
    from .policy import PlanDecision, _at_overworld_mine_surface, _is_urgent_escape_hazard

    if (state.inventory_dirty or st.get("is_sleeping") or state.active_escape_intent
            or not food_hunt_stance_ready(st) or not safe_for_night_work(state, st, clear_dist=12, min_hp=0)
            or state.get_in_wall() is not None or _is_urgent_escape_hazard(state)
            or not _at_overworld_mine_surface(state, st)):
        return None
    try:
        origin = feet_pos(st)
    except Replan:
        return None

    # Only ready-to-eat supplies in the bag count; raw ingredients and fuelled leases do not.
    reserve = sum(state.count(item) * points for item, points in _READY_FOOD_RESTORE)
    phase = "黄昏前" if dusk else "下矿前"
    if dusk and reserve and float(st.get("food", 20)) < 18:
        if (eat := rules._try_make("eat_food", {}, state)) is not None:
            reason = "黄昏前先吃随身食物，补足饱食度"
            card_hit("C-615", reason)
            return PlanDecision(eat, "rule", reason, objective_deferred=True)
    args = {"target_restore": _FOOD_PREP_RESERVE, "cook": True, "hunt": False}
    if reserve < _FOOD_PREP_RESERVE and (raw_meat_count(state) or has_ready_food_lease(state)):
        if (cook := rules._try_make("gather_food", args, state)) is not None:
            reason = f"{phase}随身食物底仓不足 ({reserve}/{_FOOD_PREP_RESERVE})，先烹煮或取回熟食"
            card_hit("C-615", reason)
            return PlanDecision(cook, "rule", reason, objective_deferred=True)

    if (reserve < _FOOD_PREP_RESERVE and not is_night_shelter_window(st)
            and (dusk or is_daytime(state) is True) and _nearby_food_seen(state, origin)):
        # GatherFood's hunt target includes output that is still in the furnace.
        # Offset that credit so it does not satisfy the carried-supplies target.
        args.update(hunt=True, target_restore=min(64, _FOOD_PREP_RESERVE + leased_food_restore(state)))
        if (gather := rules._try_make("gather_food", args, state)) is not None:
            reason = f"{phase}随身食物底仓不足 ({reserve}/{_FOOD_PREP_RESERVE})，补充已知近场食源"
            card_hit("C-615", reason)
            return PlanDecision(gather, "rule", reason, objective_deferred=True)
    return None
