"""Time-sensitive bed work in the planner's existing proactive priority order."""

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from ..skills.night_shelter import safe_for_night_work
from ..skills.survival_camp import (
    BED_DUSK_TICK, BED_NIGHT_START, SleepInBed, _can_sleep_now, _sleep_window, bed_day_tick, dusk_bed_target,
    daytime_sleep_denial, has_existing_bed, nearby_village_bed, plan_wool_dyeing, same_color_wool_count,
)
from ..skills.survival_food import TWO_DAY_FOOD_RESTORE, has_ready_food_lease
from .goals import check_item_expr, first_iron_can_sleep, is_goal_achieved, is_goal_stopped_out


class BedWindowPause(EnvBlocked):
    """Wait on world time, not a wall-clock failure budget."""

    @staticmethod
    def phase(status):
        if (status.get("ready") is not True or status.get("alive") is not True
                or status.get("dimension") not in ("overworld", "minecraft:overworld")):
            return None
        can_sleep = _can_sleep_now(status)
        if can_sleep is True:
            return "open"
        if (tick := bed_day_tick(status)) is not None and BED_DUSK_TICK <= tick < BED_NIGHT_START:
            return "dusk"
        return "day" if can_sleep is False else None


def bed_window_pause(skill_name, error, status):
    if skill_name != SleepInBed.name or (detail := daytime_sleep_denial(error)) is None:
        return None
    # In twilight we've already passed the departure threshold; wait for sleep itself.
    wake_on = "night" if BedWindowPause.phase(status) == "dusk" else "bed_dusk"
    card_hit("C-645", f"白天拒睡，挂起到 {wake_on}，不计技能失败")
    return BedWindowPause(detail, missing_predicate="sleep_at_night",
                          searched_volume="当前主世界 /status 昼夜快照", wake_on=wake_on)


def choose_bed_priority(rules, state, st, *, collect_food_first, first_iron=False):
    from .policy import PlanDecision, _supplies

    goal = rules.ledger_map.get("sleep_in_bed")
    if (goal is None or goal not in rules.active_goals or goal.id in rules._abandoned_goals
            or state.inventory_dirty or st.get("dimension") not in ("overworld", "minecraft:overworld")):
        return None
    repeat = is_goal_achieved(goal, state, rules.completed_advancements)
    if not repeat and is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed):
        return None
    if (
        safe_for_night_work(state, st, clear_dist=12.0)
        and (first_iron_can_sleep(state) if first_iron else (
            has_existing_bed(state) or (
                check_item_expr(state, "@bed_wood>=3")
                and (same_color_wool_count(state) >= 3 or plan_wool_dyeing(state) is not None)
            )
        ))
    ):
        try:
            _sleep_window(st, travelling=dusk_bed_target(state, st) is not None)
        except Replan:
            pass  # Before dusk, consider preparation rather than binding a spawn point.
        else:
            if (skill := rules._try_make(goal.skill, {**goal.args_dict, "repeat": repeat}, state)) is not None:
                if collect_food_first and has_ready_food_lease(state):
                    pickup = rules._try_make("gather_food", {"target_restore": TWO_DAY_FOOD_RESTORE, "hunt": False}, state)
                    if pickup is not None:
                        return PlanDecision(pickup, "rule", "熟食租约已就绪，先取回再睡")
                rules._last_selected_goal_id = None if repeat else goal.id
                if _can_sleep_now(st) is False:
                    return PlanDecision(skill, "rule", "按路程在黄昏提前前往已登记床位")
                card_hit("C-023", "原版睡眠窗口开启，优先派发已有床或床料齐全的睡眠")
                if nearby_village_bed(state):
                    card_hit("C-258", "夜间派发借用村内登记床位")
                    return PlanDecision(skill, "rule", "借用附近村庄的已登记床位")
                return PlanDecision(skill, "rule", "安全入睡跳过黑夜并绑定重生点")
    if not repeat:
        for requirement, name, args in _supplies(goal, state, completed_advs=rules.completed_advancements):
            if first_iron:
                card_hit("C-372", f"首镐前跳过备床料 {requirement}")
                return None
            if (skill := rules._try_make(name, args, state)) is not None:
                rules._last_selected_goal_id = goal.id
                card_hit("C-023", f"站位安全且有备料机会，优先处理床料 {requirement}")
                return PlanDecision(skill, "rule", f"白天优先备床料（{requirement}）")
    return None
