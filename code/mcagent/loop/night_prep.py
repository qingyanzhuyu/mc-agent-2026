"""Discretionary dusk and mine-departure food work, based on carried supplies."""
from dataclasses import replace
from math import dist, inf, isfinite

from ..cardhit import card_hit
from ..runtime import Replan
from ..skills.camp_plan import EDIBLE_FOODS
from ..skills.field import _drop_name
from ..skills.night_shelter import is_night_shelter_window, safe_for_night_work
from ..skills.recipes import EDIBLE_FOODS as ALL_ORDINARY_FOODS, EMERGENCY_HEAL_FOODS, LAST_RESORT_FOODS
from ..skills.sightline import feet_pos
from ..skills.surface_return import is_underground
from ..skills.survival_food import (
    FOOD_RESERVE_LOW_WATER, FOOD_RESTORE, FOOD_SOURCE_SCAN_RADIUS, PASSIVE_FOOD_MOBS, TWO_DAY_FOOD_RESTORE,
    _FOOD_LANDMARK_KEY, _STATIC_FOOD_KEY, _STATIC_FOOD_RADIUS, _is_food_prey,
    effective_food_restore, food_hunt_stance_ready, has_ready_food_lease, leased_food_restore, local_food_seen,
    raw_meat_count,
)
from ..skills.voxel_cache import voxel_cache_for
from ..skills.world_memo import memo_for
from .context import is_daytime

_CARRIED_FOODS = (*ALL_ORDINARY_FOODS, *EMERGENCY_HEAL_FOODS, *LAST_RESORT_FOODS)
_TRAVEL_SKILLS = frozenset({
    "survey_island", "overworld_expedition", "discover_structure", "decorated_pot_sherds",
    "biome_quick_action", "build_and_enter_portal", "enter_the_end", "enter_end_gateway",
})
_KNOWN_FOOD_LANDMARKS = (*PASSIVE_FOOD_MOBS, "sheep_flock")
_READY_FOOD_RESTORE = tuple((item, points) for item, points in FOOD_RESTORE.items() if item in EDIBLE_FOODS)
_FOOD_SCOUT_BACKOFF_S = 60.0
FOOD_RECHECK_S = 20.0
FOOD_RECHECK_WAKE = "food_recheck"


def in_dusk_food_window(st) -> bool:
    tick = st.get("time_of_day")
    return type(tick) in (int, float) and isfinite(tick) and 10500 <= tick % 24000 <= 12400


def food_sensitive_departure(skill, state, *, critical=False) -> bool:
    if skill.name == "smelt_iron":
        from ..skills.iron import SmeltIron

        # With raw ore on hand, a regular iron order can still start a long mining trip.
        return not skill.args.get("collect_only") and (critical or not SmeltIron.has_furnace_work(state))
    if skill.name == "scout_island":
        return skill.args["radius"] > (24 if critical else 12)
    return skill.name.startswith("mine_") or skill.name in _TRAVEL_SKILLS


def critical_food_shortage(state) -> bool:
    return state.hp <= 10 and not any(state.count(item) for item in _CARRIED_FOODS)


def choose_food_scout(rules, state, st):
    from .policy import _is_urgent_escape_hazard

    scope = state.world_scope()
    if (scope[0] != "overworld" or is_daytime(state) is not True or is_night_shelter_window(st)
            or state.is_in_sealed_shelter() or is_underground(state) or state.active_escape_intent
            or not food_hunt_stance_ready(st) or state.get_in_wall() is not None
            or not safe_for_night_work(state, st, clear_dist=12, min_hp=0)
            or _is_urgent_escape_hazard(state)):
        return None
    now = rules._clock()
    if (last := rules._food_scout_retry) is not None and scope == last[0] and now < last[1]:
        return None
    scout = rules._try_make("scout_island", {"radius": 12}, state)
    if scout is not None:
        rules._food_scout_retry = scope, now + _FOOD_SCOUT_BACKOFF_S
        card_hit("C-701", "残血无近场食源，白天派发 12 格寻粮短探")
    return scout


def choose_critical_food(rules, state):
    from .policy import PlanDecision, _night_shelter_reason

    st = state.snapshot()
    if (prep := choose_food_prep(rules, state, st, dusk=in_dusk_food_window(st), critical=True)) is not None:
        return prep
    if reason := _night_shelter_reason(state):
        night = rules._night_surface_guard(state, st, reason)
        if night is not None and (night.skill is not None or night.safety_escape):
            if night.skill is not None:
                card_hit("C-701", "残血无粮，沿夜间避险顺序派发避难")
            return replace(night, objective_deferred=True)
    if (scout := choose_food_scout(rules, state, st)) is not None:
        return PlanDecision(scout, "rule", "残血无近场食源，短程外迁寻粮",
                            objective_deferred=True, environment_recovery=True)
    return PlanDecision(None, "idle", "残血且本地补给或短迁受阻，短期复核",
                        objective_deferred=True, idle_wake_on=FOOD_RECHECK_WAKE, env_stalled=True,
                        blocked_goal_id="gather_food", cooldown_remaining_s=FOOD_RECHECK_S)


def _nearby_food_seen(state, origin) -> bool:
    if local_food_seen(state, origin):
        return True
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


def choose_food_prep(rules, state, st, *, dusk: bool, critical=False, departing=False, stable_only=False):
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

    # Near dusk prioritize edible inventory over uncooked stock and pending furnace output.
    carried = sum(state.count(item) * points for item, points in _READY_FOOD_RESTORE)
    reserve = carried if dusk else effective_food_restore(state)
    phase = "黄昏前" if dusk else "白天行前"
    if dusk and carried and float(st.get("food", 20)) < 18:
        if (eat := rules._try_make("eat_food", {}, state)) is not None:
            reason = "黄昏前先吃随身食物，补足饱食度"
            card_hit("C-615", reason)
            return PlanDecision(eat, "rule", reason, objective_deferred=True)
    args = {"target_restore": FOOD_RESERVE_LOW_WATER, "cook": True, "hunt": False}
    if (not stable_only and carried < FOOD_RESERVE_LOW_WATER
            and (raw_meat_count(state) or state.count("kelp") or has_ready_food_lease(state))):
        if (cook := rules._try_make("gather_food", args, state)) is not None:
            reason = f"{phase}随身即食不足 ({carried}/{FOOD_RESERVE_LOW_WATER})，先烹煮或取回熟食"
            card_hit("C-615", reason)
            return PlanDecision(cook, "rule", reason, objective_deferred=True)

    if (not is_night_shelter_window(st) and (dusk or is_daytime(state) is True)
            and (critical or reserve < FOOD_RESERVE_LOW_WATER and (
                departing or (local_food_seen(state, origin, stable_only=True) if stable_only else _nearby_food_seen(state, origin))
            ))):
        args.update(hunt=True, target_restore=(
            min(64, FOOD_RESERVE_LOW_WATER + leased_food_restore(state)) if dusk else TWO_DAY_FOOD_RESTORE
        ))
        if (gather := rules._try_make("gather_food", args, state)) is not None:
            reason = ("残血无随身食物，先补粮" if critical else
                      f"{phase}食物底仓不足 ({reserve}/{FOOD_RESERVE_LOW_WATER})，先补粮")
            card_hit("C-701", reason)
            return PlanDecision(gather, "rule", reason, objective_deferred=True)
    return None
