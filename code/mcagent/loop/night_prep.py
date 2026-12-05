"""Discretionary dusk and mine-departure food work, based on carried supplies."""
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import dist, floor, inf
from time import monotonic

from ..cardhit import card_hit
from ..runtime import Replan, in_dusk_food_window
from ..skills.base import rec
from ..skills.breakout import BreakoutTravel
from ..skills.field import _drop_name
from ..skills.night_shelter import (
    DawnDepartureBlocked, NightShelter, hostile_clear, hungry_pit_surface_safe, is_night_shelter_window,
    night_work_safety, recent_hungry_pit_exit, safe_for_night_work, shelter_hunger_critical,
)
from ..skills.recipes import EDIBLE_FOODS as ALL_ORDINARY_FOODS, EMERGENCY_HEAL_FOODS, LAST_RESORT_FOODS
from ..skills.sightline import feet_pos
from ..skills.surface_return import is_underground
from ..skills.survey import SurveyIsland
from ..skills.survival_food import (
    FOOD_RESERVE_LOW_WATER, FOOD_RESTORE, FOOD_SOURCE_SCAN_RADIUS, PASSIVE_FOOD_MOBS, TWO_DAY_FOOD_RESTORE, GatherFood,
    _FOOD_LANDMARK_KEY, _STATIC_FOOD_KEY, _STATIC_FOOD_RADIUS, _is_food_prey,
    effective_food_restore, food_hunt_stance_ready, has_ready_food_lease, leased_food_restore, local_food_seen,
    raw_meat_count, ready_food_restore,
)
from ..skills.voxel_cache import voxel_cache_for
from ..skills.world_memo import memo_for
from .breakout_control import chunk_of
from .context import is_daytime

_CARRIED_FOODS = (*ALL_ORDINARY_FOODS, *EMERGENCY_HEAL_FOODS, *LAST_RESORT_FOODS)
_TRAVEL_SKILLS = frozenset({
    "survey_island", "overworld_expedition", "discover_structure", "decorated_pot_sherds",
    "biome_quick_action", "build_and_enter_portal", "enter_the_end", "enter_end_gateway",
})
_KNOWN_FOOD_LANDMARKS = (*PASSIVE_FOOD_MOBS, "sheep_flock")
_FOOD_SCOUT_BACKOFF_S = 60.0
_FOOD_SCOUT_REPEAT_BACKOFF_S = 180.0
_FOOD_SURVEY_BACKOFF_S = 180.0
_FOOD_SURVEY_FAILURE_WINDOW_S = 600.0
_FOOD_SURVEY_FAILURE_LIMIT = 3
_FOOD_SURVEY_STALLED_RETRY_S = 60.0
_RELOCATE_NONE_LOG_INTERVAL_S = 15.0
FOOD_RECHECK_S = 20.0
FOOD_RECHECK_WAKE = "food_recheck"
FOOD_RELOCATION_DISTANCE = 32
FOOD_REGION_SIZE = 64
FOOD_REGION_COOLDOWN_S = 600.0
FOOD_REGION_URGENT_FOOD = 8.0


def food_region(pos) -> tuple[int, int]:
    """Aligned 64-block food-search region; the cooldown follows the bot, not the world."""
    return floor(pos[0] / FOOD_REGION_SIZE), floor(pos[2] / FOOD_REGION_SIZE)


def _day_stamp(st) -> int | None:
    tod = st.get("time_of_day")
    if st.get("is_day") is not True or not isinstance(tod, (int, float)) or isinstance(tod, bool):
        return None
    return int(tod) // 24000


def _food_input_counts(state) -> tuple[int, ...]:
    """Counts whose increase means new edible/plantable stock could change the answer."""
    return (
        sum(state.count(item) for item in _CARRIED_FOODS),
        state.count("wheat"), state.count("wheat_seeds"), state.count("kelp"),
        state.count("string"), state.count("stick"), state.count("hay_block"),
    )


def food_sensitive_departure(skill, state, *, critical=False) -> bool:
    if skill.name == "survey_island" and getattr(skill, "minimum_distance", 0):
        return False  # This departure is already the food recovery, not a competing objective.
    if skill.name == "smelt_iron":
        from ..skills.iron import SmeltIron

        # With raw ore on hand, a regular iron order can still start a long mining trip.
        return not skill.args.get("collect_only") and (critical or not SmeltIron.has_furnace_work(state))
    if skill.name == "scout_island":
        return skill.args["radius"] > (24 if critical else 12)
    return skill.name.startswith("mine_") or skill.name in _TRAVEL_SKILLS


def critical_food_shortage(state) -> bool:
    return state.hp <= 10 and not any(state.count(item) for item in _CARRIED_FOODS)


@dataclass(slots=True)
class FoodSearchBudget:
    """Shared by the campaign and its per-objective tactical planners."""

    scout_retry: tuple[str, float] | None = None
    scout_attempts: int = 0
    survey_retry: tuple[str, float] | None = None
    survey_retry_sector: int | None = None
    survey_shortfalls: deque[float] = field(default_factory=deque)
    long_relocation_used: bool = False
    on_relocate_none: Callable[[dict], None] | None = None
    ordinary_food_misses: tuple[tuple[str, int, int], int] | None = None
    preempted_wide_scope: tuple[str, int, int] | None = None
    region_misses: tuple[tuple[str, int, int], int] | None = None
    region_cooldown: tuple[tuple[str, int, int], float, tuple[int, ...], int | None] | None = None
    _relocate_none_log_after: dict[tuple[str, str, str | None], float] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )
    # Last dispatcher verdict per relocation skill: the staged-food fallback must know that the
    # ordinary scout/survey paths were offered and rejected, not only that they have a cooldown.
    relocation_none: dict[str, tuple[str, str | None]] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )

    def needs_wide_search(self, state) -> bool:
        scope = state.world_scope()
        return self.preempted_wide_scope == scope or self.ordinary_food_misses == (scope, 2)

    def record_food_region_miss(self, state) -> None:
        scope, region = state.world_scope(), food_region(state.pos)
        previous = self.region_misses
        misses = 2 if previous is not None and previous[0] == (scope[0], *region) else 1
        self.region_misses = ((scope[0], *region), misses)
        if misses >= 2:
            self.region_cooldown = (
                (scope[0], *region), monotonic() + FOOD_REGION_COOLDOWN_S,
                _food_input_counts(state), _day_stamp(state.snapshot()),
            )
            card_hit("C-1515", f"同区域连续 {misses} 次未见食源，该区域补粮冷却 {int(FOOD_REGION_COOLDOWN_S)} 秒")

    def region_search_blocked(self, state) -> bool:
        """One foodless area must not keep dispatching blind searches; the 8-point line still forces it."""
        cooldown = self.region_cooldown
        if cooldown is None:
            return False
        (dim, rx, rz), until, inputs, day_stamp = cooldown
        if monotonic() >= until:
            return False
        if state.world_scope()[0] != dim or food_region(state.pos) != (rx, rz):
            return False
        if any(current > old for current, old in zip(_food_input_counts(state), inputs)):
            return False  # New edible or plantable stock can change the answer.
        stamp = _day_stamp(state.snapshot())
        if stamp is not None and stamp != day_stamp:
            return False  # A new day is a fresh search.
        return float(state.st.get("food", 20)) > FOOD_REGION_URGENT_FOOD

    def record_gather_result(self, state, skill, *, missing_food: bool) -> None:
        if isinstance(skill, GatherFood) and skill.local_search:
            return  # A missed opportunistic top-up does not call for a wider search.
        if isinstance(skill, GatherFood) and skill.wide_search:
            self.preempted_wide_scope = None
        elif skill.attempted_scope != GatherFood.goal:
            return
        if not missing_food:
            self.ordinary_food_misses = None
            self.region_misses = None
            return
        if not isinstance(skill, GatherFood):
            return
        self.record_food_region_miss(state)
        if skill.wide_search:
            return  # A wide miss does not also raise the ordinary-to-wide escalation count.
        scope = state.world_scope()
        previous = self.ordinary_food_misses
        self.ordinary_food_misses = scope, 2 if previous and previous[0] == scope else 1

    def record_none(self, source: str, why: str, **details) -> None:
        self.relocation_none[source] = (why, details.get("blocker"))
        emit = self.on_relocate_none
        if emit is None:
            return
        # Countdown and diagnostic text are payload, not reasons to bypass the throttle.
        key = (source, why, details.get("blocker"))
        now = monotonic()
        if now < self._relocate_none_log_after.get(key, -inf):
            card_hit("C-1137", "节流同因重复的 relocate_none 日志")
            return
        self._relocate_none_log_after[key] = now + _RELOCATE_NONE_LOG_INTERVAL_S
        emit(rec("relocate_none", {"source": source, "why": why, **details}))
        if source == "factory":
            card_hit("C-1055", "外迁工厂返回空时记录拦截原因")

    def clear_none(self, source: str) -> None:
        self.relocation_none.pop(source, None)

    def record_survey_result(self, now: float, next_sector: int | None) -> None:
        self.survey_retry_sector = next_sector
        if next_sector is not None:
            self.survey_shortfalls.append(now)

    def observe(self, state):
        cooldown = self.region_cooldown
        if cooldown is not None:
            (dim, rx, rz), until, _inputs, _stamp = cooldown
            if (monotonic() >= until or state.world_scope()[0] != dim
                    or food_region(state.pos) != (rx, rz)):
                self.region_cooldown = None
                self.region_misses = None
        if self.ordinary_food_misses is None and self.preempted_wide_scope is None and not self.scout_attempts:
            return
        has_food = not state.inventory_dirty and any(state.count(item) for item in _CARRIED_FOODS)
        if has_food or float(state.st.get("food", 20)) >= 18:
            self.ordinary_food_misses = None
            self.preempted_wide_scope = None
        if self.scout_attempts and has_food:
            self.scout_attempts = 0
            self.scout_retry = None
            self.long_relocation_used = False


def _food_search_blocker(state, st, dim) -> str:
    from .policy import _is_urgent_escape_hazard

    if dim != "overworld":
        return "dimension"
    if is_daytime(state) is not True or is_night_shelter_window(st):
        return "night_window"
    if st.get("is_sleeping"):
        return "sleeping"
    if state.is_in_sealed_shelter():
        return "sealed_shelter"
    if is_underground(state):
        return "underground"
    if state.active_escape_intent:
        return "escape_intent"
    if not food_hunt_stance_ready(st):
        return "hunt_stance"
    if state.get_in_wall() is not None:
        return "in_wall"
    reason, waived = night_work_safety(state, st, clear_dist=12, min_hp=0)
    if waived:
        card_hit("C-588", "已知覆盖站位的夜间作业放行高差至少四格的近敌")
    return reason or ("urgent_escape" if _is_urgent_escape_hazard(state) else "")


def choose_dawn_departure_scout(rules, state):
    from .policy import PlanDecision

    block = rules.environment_block(NightShelter.goal)
    if not isinstance(block, DawnDepartureBlocked) or not block.can_scout(state, state.snapshot()):
        return None
    # Ordinary exploration cooldown doesn't cover a one-shot departure; keep the brake and safety gates.
    scout = rules._try_make("scout_island", {}, state, ignore_environment=True, ignore_cooldown=True)
    if scout is None:
        return None
    block.scout_dispatched = True
    reason = "破晓已拆封但近场出坑受阻，优先派探路脱困"
    card_hit("C-1325", reason)
    return PlanDecision(scout, "rule", reason, environment_recovery=True)


def try_relocation_skill(rules, state, name, args):
    budget = rules._food_search

    def blocked(why, detail=""):
        if (why == "can_start" and name == SurveyIsland.name and "retry_sector" not in args
                and memo_for(state).is_island_survey_exhausted(dimension=state.world_scope()[0])):
            why = "survey_exhausted"
        budget.record_none(name, "try_make_none", blocker=why, detail=detail)

    return rules._try_make(name, args, state, on_blocked=blocked)


def day_food_opportunistic(state, st) -> bool:
    return state.hp >= 18 and 12 <= float(st.get("food", 20)) < 18


def _daytime_food_window(state, st, *, force_wide) -> bool:
    return (state.world_scope()[0] == "overworld" and is_daytime(state) is True
            and not is_night_shelter_window(st) and not state.in_safe_mode
            and float(st.get("food", 20)) < 18
            and (state.hp >= 6 or force_wide or recent_hungry_pit_exit(state)))


def daytime_food_shortage(state, st, *, force_wide=False) -> bool:
    from .starter_skills import best_food

    return _daytime_food_window(state, st, force_wide=force_wide) and (
        not day_food_opportunistic(state, st)
        or (not state.inventory_dirty and best_food(state) is not None)
        or _day_food_seen(state, st)
    )


def _day_food_seen(state, st) -> bool:
    try:
        origin = feet_pos(st)
    except Replan:
        return False
    if _nearby_food_seen(state, origin, allow_landmarks=False):
        return True
    card_hit("C-1380", "白天血量至少 18、饱食 12 至 17 且未实见食源，跳过盲搜")
    return False


def day_food_handoff_due(rules, state, st) -> bool:
    force_wide = rules._food_search.needs_wide_search(state)
    return (force_wide or (state.hp <= 8 and recent_hungry_pit_exit(state))) and daytime_food_shortage(
        state, st, force_wide=force_wide,
    )


def _choose_food_water_surface(rules, state, st):
    from .policy import PlanDecision

    if (not (st.get("in_water") or st.get("submerged")) or food_hunt_stance_ready(st)
            or state.world_scope()[0] != "overworld" or is_night_shelter_window(st)
            or state.in_safe_mode or state.is_in_sealed_shelter() or is_underground(state)):
        return None
    if (ocean := rules._choose_ocean_departure(state, allow_islet_recovery=True)) is not None:
        return ocean
    if (not rules.brake_blocks("emergency_escape", state)
            and (surf := rules._try_make("emergency_escape", {"intent": "surface"}, state)) is not None):
        card_hit("C-992", "白天湿态阻断寻粮，派发上岸")
        return PlanDecision(surf, "rule", "浅水阻断寻粮，先上岸站稳再补给",
                            objective_deferred=True, environment_recovery=True)
    return None


def choose_day_food(rules, state, st):
    from .policy import PlanDecision, _is_urgent_escape_hazard

    force_wide = rules._food_search.needs_wide_search(state)
    if (not _daytime_food_window(state, st, force_wide=force_wide) or state.inventory_dirty
            or state.is_in_sealed_shelter() or is_underground(state) or state.active_escape_intent
            or state.get_in_wall() is not None):
        return None
    opportunistic = day_food_opportunistic(state, st)
    if not food_hunt_stance_ready(st):
        return None if opportunistic else _choose_food_water_surface(rules, state, st)
    if _is_urgent_escape_hazard(state):
        return None
    if (eat := rules._try_make("eat_food", {}, state)) is not None:
        card_hit("C-969", "白天饱食不足 18，先吃随身食物")
        return PlanDecision(eat, "rule", "白天先吃到回血饱食线", objective_deferred=True)
    region_cooled = rules._food_search.region_search_blocked(state)
    if region_cooled:
        card_hit("C-1515", "同区域两次未见食源，冷却期内 food>8 不盲派补粮")
    if opportunistic and not _day_food_seen(state, st):
        return None
    low_hp = state.hp < 6
    if (not region_cooled and safe_for_night_work(state, st, clear_dist=12, min_hp=0 if low_hp else 6)
            and not rules.brake_blocks(GatherFood.name, state) and not GatherFood.blocked(state)):
        resume = rules._food_search.preempted_wide_scope == state.world_scope()
        candidate = (GatherFood.for_local_search() if opportunistic
                     else GatherFood.for_wide_search(allow_low_hp=low_hp, resume=resume))
        if (gather := rules._ready_restricted_work(candidate, state)) is not None:
            if opportunistic:
                card_hit("C-1380", "白天血食足且实见食源，仅派近场补粮")
                return PlanDecision(gather, "rule", "白天顺手获取近场食物", objective_deferred=True)
            if resume:
                card_hit("C-969", "脱险后复扫刚见到的活食源，跳过旧地标")
            elif force_wide:
                card_hit("C-969", "普通补粮连续两次缺食源，改派 8 点宽域补粮")
            elif state.hp <= 8 and recent_hungry_pit_exit(state):
                card_hit("C-969", "残血出坑短搜后仍缺食，白天派发宽域补粮")
            else:
                card_hit("C-969", "白天饱食不足 18，先派发宽域补粮")
            return PlanDecision(gather, "rule", "白天优先补粮至回血饱食线", objective_deferred=True)
    if opportunistic:
        return None  # No speculative hunting or relocation for a top-up.
    zombie = st.get("nearest_hostile") or {}
    distance = zombie.get("dist")
    if (str(zombie.get("name", "")).removeprefix("minecraft:") == "zombie"
            and type(distance) in (int, float) and 6 < distance <= 10
            and not state.get_recent_hurt(max_age_s=4)
            and (hunt := rules._try_make("hunt_mob", {"target": "zombie", "drop": "rotten_flesh"}, state)) is not None):
        card_hit("C-969", "常规补粮未能派发，复用安全战斗流程获取腐肉")
        return PlanDecision(hunt, "rule", "食源不足，尝试安全获取腐肉", objective_deferred=True)
    if (ocean := rules._choose_ocean_departure(state, allow_islet_recovery=True)) is not None:
        return ocean
    if (scout := choose_food_scout(rules, state, st)) is not None:
        card_hit("C-969", "当地备选食源挂起，换站位继续寻找食物")
        return PlanDecision(scout, "rule", "食源受阻，换站位寻粮",
                            objective_deferred=True, environment_recovery=True)
    if (survey := choose_food_survey(rules, state, st)) is not None:
        return PlanDecision(survey, "rule", "寻粮短探不可用，扇区外迁寻粮",
                            objective_deferred=True, environment_recovery=True)
    return None


def choose_hungry_pit_handoff(rules, state, st):
    from .policy import PlanDecision

    if not (shelter_hunger_critical(st) and recent_hungry_pit_exit(state) and hungry_pit_surface_safe(state, st)):
        return None
    if (eat := rules._try_make("eat_food", {}, state)) is not None:
        eat.night_recovery = True
        card_hit("C-969", "残血出坑后先吃随身食物，不再入坑等待")
        return PlanDecision(eat, "rule", "残血出坑，原地进食回血", objective_deferred=True)
    card_hit("C-969", "夜间出坑短搜无粮，跳过再次挖坑，复核天亮或危险")
    return PlanDecision(None, "idle", "出坑短搜后等待白天宽域补粮，持续复核近敌",
                        objective_deferred=True, idle_wake_on=FOOD_RECHECK_WAKE,
                        cooldown_remaining_s=FOOD_RECHECK_S)


def choose_food_scout(rules, state, st):
    dim = state.world_scope()[0]
    budget = rules._food_search
    if blocker := _food_search_blocker(state, st, dim):
        return budget.record_none("scout_island", "cant_search", blocker=blocker)
    now = rules._clock()
    if (last := budget.scout_retry) is not None and dim == last[0] and now < last[1]:
        card_hit("C-931", "同维度寻粮短探仍冷却，换脚格也不重派")
        return budget.record_none("scout_island", "scout_retry", remaining_s=last[1] - now)
    scout = try_relocation_skill(rules, state, "scout_island", {"radius": 12})
    if scout is not None:
        budget.scout_attempts += 1
        budget.clear_none("scout_island")
        backoff = _FOOD_SCOUT_BACKOFF_S
        if budget.scout_attempts >= 2:
            backoff = _FOOD_SCOUT_REPEAT_BACKOFF_S
            card_hit("C-931", "连续短探无粮，寻粮退避升至 180 秒")
        budget.scout_retry = dim, now + backoff
        budget.long_relocation_used = False
        if critical_food_shortage(state):
            card_hit("C-701", "残血无近场食源，白天派发 12 格寻粮短探")
    return scout


def choose_food_survey(rules, state, st):
    dim = state.world_scope()[0]
    budget = rules._food_search
    if blocker := _food_search_blocker(state, st, dim):
        return budget.record_none(SurveyIsland.name, "cant_search", blocker=blocker)
    now = rules._clock()
    critical = critical_food_shortage(state)
    shortfalls = budget.survey_shortfalls
    while shortfalls and now - shortfalls[0] >= _FOOD_SURVEY_FAILURE_WINDOW_S:
        shortfalls.popleft()
    capped = critical and len(shortfalls) >= _FOOD_SURVEY_FAILURE_LIMIT
    # Retry the next bearing, not the stalled one, and only after a full minute
    # without another shortfall. Leave the rest of the failure history intact.
    retry_bearing = capped and now - shortfalls[-1] >= _FOOD_SURVEY_STALLED_RETRY_S
    if capped and not retry_bearing:
        return budget.record_none(SurveyIsland.name, "survey_shortfall_limit",
                                  remaining_s=shortfalls[-1] + _FOOD_SURVEY_STALLED_RETRY_S - now)
    if not retry_bearing and (last := budget.survey_retry) is not None and dim == last[0] and now < last[1]:
        return budget.record_none(SurveyIsland.name, "survey_retry", remaining_s=last[1] - now)

    args = {"minimum_distance": FOOD_RELOCATION_DISTANCE}
    if critical and budget.survey_retry_sector is not None:
        args["retry_sector"] = budget.survey_retry_sector
    survey = try_relocation_skill(rules, state, SurveyIsland.name, args)
    if survey is not None:
        budget.clear_none(SurveyIsland.name)
        if retry_bearing:
            shortfalls.popleft()
            card_hit("C-1406", "C-1405：扇区连败停滞一分钟后，按下一方向重试寻粮")
        budget.long_relocation_used = False
        budget.survey_retry = dim, now + _FOOD_SURVEY_BACKOFF_S
        if critical and isinstance(survey, SurveyIsland):
            survey.on_relocation_result = lambda sector: budget.record_survey_result(rules._clock(), sector)
        card_hit("C-931", "寻粮短探不可用，派发 32 格扇区外迁")
    return survey


def choose_stalled_food_relocation(rules, state, minimum_distance: float):
    """Permit one independent trip until the ordinary food search can dispatch again."""
    budget = rules._food_search
    dim, now = state.world_scope()[0], rules._clock()
    scout, survey = budget.scout_retry, budget.survey_retry
    # Both ordinary routes must be demonstrably unavailable this tick. A survey that was blocked
    # before it ever reserved a retry (env/terrain on the first attempt) records no survey_retry,
    # and the old gate then never permitted the breakout trip.
    scout_blocked = (
        (scout is not None and scout[0] == dim and now < scout[1])
        or "scout_island" in budget.relocation_none
        or (rules.breakout is not None and rules.breakout.skill_held("scout_island", chunk_of(state), now))
    )
    survey_blocked = (
        (survey is not None and survey[0] == dim and now < survey[1])
        or len(budget.survey_shortfalls) >= _FOOD_SURVEY_FAILURE_LIMIT
        or SurveyIsland.name in budget.relocation_none
    )
    if budget.long_relocation_used or not scout_blocked or not survey_blocked:
        return None
    st = state.snapshot()
    if _food_search_blocker(state, st, dim) or not hostile_clear(st, 12.0):
        return None
    skill = BreakoutTravel(minimum=max(FOOD_RELOCATION_DISTANCE, minimum_distance))
    if (skill.is_cooling(state) or rules.environment_block(skill.cooldown_key(state)) is not None
            or rules.brake_blocks(skill.name, state)
            or (rules.breakout is not None and rules.breakout.skill_held(skill.name, chunk_of(state), now))):
        return None
    budget.long_relocation_used = True
    if survey is None or survey[0] != dim or now >= survey[1]:
        card_hit("C-1549", "扇区外迁未写下冷却（首次派发即被地形/环境拦住），短探与扇区都不可用，单次外迁脱困")
    else:
        card_hit("C-1406", "C-1405：两条寻粮路线均在冷却，单次派发至少 32 格的干地外迁")
    return skill


def choose_critical_food(rules, state, *, local_work=None):
    from .policy import PlanDecision, _night_shelter_reason

    st = state.snapshot()
    if daytime_food_shortage(state, st, force_wide=rules._food_search.needs_wide_search(state)):
        if (food := choose_day_food(rules, state, st)) is not None:
            return food
    elif (prep := choose_food_prep(rules, state, st, dusk=in_dusk_food_window(st), critical=True)) is not None:
        return prep
    if reason := _night_shelter_reason(state):
        night = rules._night_surface_guard(state, st, reason)
        if night is not None and (night.skill is not None or night.safety_escape):
            if night.skill is not None:
                card_hit("C-701", "残血无粮，沿夜间避险顺序派发避难")
            return replace(night, objective_deferred=True)
    if (surface := _choose_food_water_surface(rules, state, st)) is not None:
        return surface
    if (scout := choose_food_scout(rules, state, st)) is not None:
        return PlanDecision(scout, "rule", "残血无近场食源，短程外迁寻粮",
                            objective_deferred=True, environment_recovery=True)
    if (survey := choose_food_survey(rules, state, st)) is not None:
        return PlanDecision(survey, "rule", "残血短探不可用，扇区外迁寻粮",
                            objective_deferred=True, environment_recovery=True)
    from .hunger_guard import choose_low_food_work, low_food_work_release

    if local_work is not None and low_food_work_release(state, st):
        card_hit("C-1570", f"残血无粮且补粮/外迁受阻：放行本地 {local_work.skill.name} 先做工具，不再换成 food_recheck")
        return replace(local_work, low_food_local_work=True)
    if (work := choose_low_food_work(rules, state, st)) is not None:
        card_hit("C-1555", f"补粮与外迁都受阻：白天 16 格无敌，改派 {work.name} 而不是 food_recheck 空等")
        return PlanDecision(work, "rule", f"残血无粮但白天无敌：先做 {work.name}，不做空等",
                            objective_deferred=True, low_food_local_work=True)
    return PlanDecision(None, "idle", "残血且本地补给和外迁受阻，短期复核",
                        objective_deferred=True, idle_wake_on=FOOD_RECHECK_WAKE, env_stalled=True,
                        blocked_goal_id="gather_food", cooldown_remaining_s=FOOD_RECHECK_S)


def _nearby_food_seen(state, origin, *, allow_landmarks=True) -> bool:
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
    if not allow_landmarks:
        return False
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
    if not dusk and daytime_food_shortage(state, st):
        return None  # The dedicated hunger dispatch has already tried the local and wide sources.
    try:
        origin = feet_pos(st)
    except Replan:
        return None

    # Near dusk prioritize edible inventory over uncooked stock and pending furnace output.
    carried = ready_food_restore(state)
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
            and (dusk or not day_food_opportunistic(state, st))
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
