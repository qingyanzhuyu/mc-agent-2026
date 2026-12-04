"""Time-sensitive bed work in the planner's existing proactive priority order."""

import math
from dataclasses import dataclass
from time import time

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Replan, State, _move_position
from ..skills.home_room import active_home, pending_home_open
from ..skills.home_room_bed import home_bed_ready
from ..skills.home_room_build import BuildHomeRoom
from ..skills.night_shelter import safe_for_night_work
from ..skills.pick_budget import IRON_PICK_INGOTS, iron_pick_replacement_urgent
from ..skills.sightline import Cell, Point3, block_cell, block_center, feet_pos
from ..skills.sleep_safety import WakeTimedOutSleeper
from ..skills.spawn_bed import BindSpawnBed
from ..skills.survival_camp import (
    BED_DUSK_TICK, BED_NIGHT_START, SleepInBed, _BED_RADIUS, _BEDS, _CAMP_BED_RADIUS, _can_sleep_now, _held_bed,
    _local_sleep_beds_only, _sleep_window, bed_day_tick, bed_preparation, bed_reclaim_ready, daytime_sleep_denial,
    defer_sleep_skip, dusk_bed_target, known_bed_for_sleep, nearby_village_bed, plan_wool_dyeing, same_color_wool_count,
    shelter_sleep_ready, sleep_clearance, sleep_skip_deferred,
)
from ..skills.survival_food import TWO_DAY_FOOD_RESTORE, has_ready_food_lease
from ..skills.village_run import village_bed_source
from ..skills.wool_surface import WOOL_DIRECT_LANDMARK_RADIUS, flock_stance, nearby_shearable_sheep, wool_opportunity
from ..skills.world_memo import memo_for
from .diamond_push import IMMEDIATE_OPPORTUNITY_GOALS
from .goals import (
    check_item_expr, first_iron_can_sleep, is_goal_achieved, is_goal_stopped_out, is_prereq_satisfied, normalize_goal_ids,
)
from .objective_opportunities import immediate_opportunity_ready


_MAX_SLEEP_WAIT_S = 20.0
_SLEEP_SKIP_FAILED_S = 15.0
# §3.1 gives time of day, not elapsed player ticks. Use two nominal days at 20 TPS.
_RECENT_BED_TOUCH_S = 2 * 24000 / 20
_SLEEP_MOVE_DIST = 2.0
_SLEEP_BED_RADIUS = 4


@dataclass(slots=True)
class _SleepEpisode:
    scope: tuple[State, tuple[str, int, int], int]
    started_at: float
    origin: Point3 | None = None
    bed: Point3 | None = None
    clicked_bed: Cell | None = None
    confirmed: bool = False
    rejected: str = ""
    timed_out: bool = False
    wake_pending: bool = False


class SleepWait:
    """Bound the dispatch pause without rewriting the raw §3.1 status."""

    def __init__(self, clock):
        self._clock = clock
        self._episode: _SleepEpisode | None = None
        self._skip_failed = set()
        self._last_sleep_at = {}

    @staticmethod
    def _bed_history_key(state, st):
        # Keep match evidence across relogs, deaths and dimension changes, not across servers.
        return state, st.get("server"), st.get("username")

    def repeat_skip_reason(self, state, st, bound):
        key = self._bed_history_key(state, st)
        if key in self._skip_failed:
            return "本局曾确认入睡超过 15 秒仍未跳夜"
        last_touch = max(bound["bound_at"], self._last_sleep_at.get(key, 0.0))
        if time() - last_touch < _RECENT_BED_TOUCH_S:
            return "距上次确认点床不足两个标称游戏日"
        return ""

    @staticmethod
    def _scope(state):
        return state, state.world_scope(), state.connection_epoch

    def observe(self, state, st):
        sleep_skip_deferred(state, st)  # Clear the same-night backoff on a confirmed closed window.
        if st.get("is_sleeping") is not True:
            self._episode = None
            return
        scope, now = self._scope(state), self._clock()
        episode = self._episode
        if episode is None or episode.scope != scope:
            episode = self._episode = _SleepEpisode(scope, now)
        if (not episode.timed_out and now - episode.started_at > _SLEEP_SKIP_FAILED_S
                and self._live_sleep_window(st, episode)
                and (episode.confirmed or state.has_live_sleep_event())):
            self._skip_failed.add(self._bed_history_key(state, st))
        # A rejected true streak never re-arms through moving back or another night.
        if episode.rejected:
            return
        if scope[1][0] != "overworld" or _can_sleep_now(st) is not True:
            episode.rejected = "不在主世界睡眠时段"
        else:
            try:
                pos = feet_pos(st)
            except Replan:
                episode.rejected = "缺少有效位置"
                return
            if episode.origin is None:
                episode.origin = pos
            elif math.dist(episode.origin, pos) >= _SLEEP_MOVE_DIST:
                episode.rejected = "睡眠标志出现后已位移至少 2 格"

    def observe_step(self, state, step):
        self.observe(state, state.st)
        receipt = step.get("result") if step and step.get("op") == "interact" else None
        if not isinstance(receipt, dict):
            return
        slept, woke = receipt.get("slept"), receipt.get("woke") is True
        if not isinstance(slept, bool) and not woke:
            return
        # §4.4 receipt can precede the first post-interaction status frame.
        if self._episode is None:
            self._episode = _SleepEpisode(self._scope(state), self._clock())
        if woke or slept is False or receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            self._episode.rejected = "点床回执未确认仍在睡眠"
        else:
            self._episode.confirmed = True
            pos = step.get("pos")
            self._episode.clicked_bed = block_cell(pos) if _move_position(pos) else None
            self._last_sleep_at[self._bed_history_key(state, state.st)] = time()

    @staticmethod
    def _find_bed(client):
        find_blocks = getattr(client, "find_blocks", None)
        if find_blocks is not None:
            try:
                rows = find_blocks(types=list(_BEDS), radius=_SLEEP_BED_RADIUS, limit=1).get("blocks") or ()
                if rows:
                    return block_center(rows[0].get("pos"))
            except ApiError as exc:
                if exc.kind == FATAL:
                    raise
            except Replan:
                pass
        return None

    def waiting(self, st, client):
        episode = self._episode
        if episode is None or st.get("is_sleeping") is not True:
            return False
        state = episode.scope[0]
        if self._clock() - episode.started_at >= _MAX_SLEEP_WAIT_S:
            if not episode.timed_out:
                episode.timed_out = True
                if (self._live_sleep_window(st, episode)
                        and (episode.confirmed or state.has_live_sleep_event())):
                    defer_sleep_skip(state, st)
                    episode.wake_pending = True
                    card_hit("C-1061", "确认入睡满 20 秒未跳夜，结束等待并暂停本夜重睡")
            return False
        if not episode.rejected and not episode.confirmed:
            if episode.bed is None:
                episode.bed = self._find_bed(client)
            if episode.bed is None or math.dist(st["pos"], episode.bed) > _SLEEP_BED_RADIUS:
                episode.rejected = "4 格内未确认有床"
        if episode.rejected:
            # Within the deadline, a live event can still corroborate a disputed status flag.
            if self._live_sleep_window(st, episode) and state.has_live_sleep_event():
                card_hit("C-985", "等待上限内，同会话 sleep 事件可覆盖位置漂移")
                return True
            card_hit("C-772", f"忽略残留 is_sleeping，恢复派发：{episode.rejected}")
            return False
        return True

    @staticmethod
    def _live_sleep_window(st, episode):
        return (st.get("ready") is True and st.get("alive") is True
                and episode.scope[1][0] == "overworld" and _can_sleep_now(st) is True)

    def take_timeout_wake(self):
        if (episode := self._episode) is not None and episode.wake_pending:
            episode.wake_pending = False
            return WakeTimedOutSleeper(episode.scope[1:], episode.clicked_bed)

    def awaiting_wake_confirmation(self, st):
        episode = self._episode
        return (episode is not None and episode.timed_out and st.get("is_sleeping") is True
                and self._live_sleep_window(st, episode) and episode.scope[0].has_live_sleep_event())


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


def choose_sleep_priority(
    rules, state, st, *, collect_food_first=False, first_iron=False, sealed_stance=False,
):
    from .policy import PlanDecision

    if bed_reclaim_ready(state, st):
        if (skill := rules._try_make("sleep_in_bed", {"reclaim": True}, state)) is not None:
            return PlanDecision(skill, "rule", "醒后回收仍在安全触达范围内的临时床")
    dusk = dusk_bed_target(state, st)
    if st.get("is_sleeping") or (_can_sleep_now(st) is not True and dusk is None):
        return None
    goal = rules.ledger_map.get("sleep_in_bed")
    if (goal is None or goal not in rules.active_goals or goal.id in rules._abandoned_goals
            or state.inventory_dirty or st.get("dimension") not in ("overworld", "minecraft:overworld")):
        return None
    repeat = is_goal_achieved(goal, state, rules.completed_advancements)
    if not repeat and is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed):
        return None
    memo = memo_for(state)
    bound = memo.get_respawn_bed()
    sheltered = sealed_stance or state.is_in_sealed_shelter()
    if (room := active_home(state, st)) is not None and not sheltered:
        if _can_sleep_now(st) is not True or not home_bed_ready(state, room):
            return None
        if repeat and bound is not None and rules._sleep_wait.repeat_skip_reason(state, st, bound):
            return None
        if skill := rules._try_make(goal.skill, {**goal.args_dict, "repeat": repeat}, state):
            rules._last_selected_goal_id = None if repeat else goal.id
            return PlanDecision(skill, "rule", "返回矿井旁室内据点封门睡觉")
        return None
    held = _held_bed(state)
    local_only = held is None and (sheltered or _local_sleep_beds_only(state, st.get("pos")))
    if bound is not None:
        if not st.get("pos") or (bound_dist := math.dist(st["pos"], block_center(bound["pos"]))) > _CAMP_BED_RADIUS:
            return None
        if sealed_stance and bound_dist > 6:
            card_hit("C-865", "封口洞内跳过 6 格外的已绑定重生床")
            return None
        if local_only and (bound_dist > _BED_RADIUS or memo.is_blocked(bound["pos"], category="station")):
            card_hit("C-974", "矿道或封口不为超距或被阻断的绑定床派睡眠")
            return None
    info = state.get_sealed_shelter() if sheltered else None
    mine = info is not None and info.get("kind") == "mine"
    if mine and repeat:
        return None
    if sheltered:
        ready = shelter_sleep_ready(
            state, st, read_block=rules._read_block,
            existing_only=mine and not info.get("exit_plan", {}).get("bed_cells"),
        )
        if not ready and bound is not None:
            card_hit("C-860", "封口内绑定床超出交互眼距或无法确认无遮挡，留在避难所")
        if (not ready and not repeat and bound is None and info is not None and not info.get("pending_cut")
                and (prep := bed_preparation(state, st)) is not None and prep[2]["bed_source"] == "string"
                and (skill := rules._try_make(prep[1], prep[2], state)) is not None):
            rules._last_selected_goal_id = goal.id
            card_hit("C-1343", "原 C-1298：封口内优先派发手搓线制床料")
            return PlanDecision(skill, "rule", "封口内原地将线手搓成床料", goal_work_for=goal.id)
    else:
        existing = held is not None or known_bed_for_sleep(state, memo=memo, local_only=local_only)
        ready = first_iron_can_sleep(state) if first_iron else existing or (
            check_item_expr(state, "@bed_wood>=3")
            and (same_color_wool_count(state) >= 3 or plan_wool_dyeing(state) is not None)
        )
    if ready and safe_for_night_work(state, st, clear_dist=sleep_clearance(state)):
        try:
            _sleep_window(st, state, travelling=dusk is not None)
        except Replan:
            return None
        else:
            if repeat and bound is not None and (reason := rules._sleep_wait.repeat_skip_reason(state, st, bound)):
                card_hit("C-1064", f"{reason}，跳过已得分且已绑床的重复睡眠")
                return None
            if (skill := rules._try_make(goal.skill, {**goal.args_dict, "repeat": repeat}, state)) is not None:
                if collect_food_first and has_ready_food_lease(state):
                    pickup = rules._try_make("gather_food", {"target_restore": TWO_DAY_FOOD_RESTORE, "hunt": False}, state)
                    if pickup is not None:
                        return PlanDecision(pickup, "rule", "熟食租约已就绪，先取回再睡")
                rules._last_selected_goal_id = None if repeat else goal.id
                if _can_sleep_now(st) is False:
                    return PlanDecision(skill, "rule", "按路程在黄昏提前前往已登记床位")
                if mine:
                    card_hit("C-1234", "封口矿道观察到可用床位，先尝试睡眠计分")
                if sheltered or not safe_for_night_work(state, st, clear_dist=12.0):
                    card_hit("C-510", "封口内或床边敌距放宽，改为优先入睡跳夜")
                card_hit("C-023", "原版睡眠窗口开启，优先派发已有床或床料齐全的睡眠")
                if bound is None and not sheltered and nearby_village_bed(state):
                    card_hit("C-258", "夜间派发借用村内登记床位")
                    return PlanDecision(skill, "rule", "借用附近村庄的已登记床位")
                return PlanDecision(skill, "rule", "安全入睡跳过黑夜并绑定重生点")
    return None


def choose_home_priority(rules, state, st):
    from .policy import PlanDecision

    room = active_home(state, st)
    if room is not None and not state.is_in_sealed_shelter():
        if (sleep := choose_sleep_priority(rules, state, st)) is not None:
            return sleep
        if room.contains(st["pos"]):
            if pending_home_open(state, room, read_block=rules._read_block):
                if skill := rules._try_make(BuildHomeRoom.name, {}, state, ignore_cooldown=True, ignore_environment=True):
                    return PlanDecision(skill, "rule", "醒后从内侧拆开据点封门")
            elif _can_sleep_now(st) is False:
                if skill := rules._try_make(BindSpawnBed.name, {}, state):
                    return PlanDecision(skill, "rule", "在自家地下据点设置重生点")
    elif room is None and (skill := rules._try_make(BuildHomeRoom.name, {}, state)):
        return PlanDecision(skill, "rule", "矿井侧壁开凿室内据点", work_budget_s=130.0)
    return None


def choose_spawn_bed_priority(rules, state):
    from .policy import PlanDecision

    skill = rules._try_make(BindSpawnBed.name, {}, state)
    if skill is None:
        return None
    st = state.snapshot()
    if st.get("is_day") is True and BedWindowPause.phase(st) == "day" and not state.safety_intent:
        # This existing accessor includes both the explicit focus and the live campaign objective.
        for gid in rules.copper_target_goals():
            if gid not in IMMEDIATE_OPPORTUNITY_GOALS:
                continue
            goal = rules.ledger_map.get(gid)
            if (goal is None or goal not in rules.active_goals or gid in rules._abandoned_goals
                    or is_goal_achieved(goal, state, rules.completed_advancements)
                    or is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed)):
                continue
            args = goal.for_state(state).args_dict
            if (immediate_opportunity_ready(gid, state, st, memo_for(state), animal=args.get("animal", "auto"))
                    and not rules.blocked_targets(state, gid, refresh=False)
                    and all(is_prereq_satisfied(parent, state, rules.completed_advancements)
                            for pid in goal.active_prereqs(state) if (parent := rules.ledger_map.get(pid)) is not None)
                    and rules._diagnose_goal_skill(goal, args, state)[0] is not None):
                card_hit("C-944", f"白天近场 {gid} 可立即执行，暂缓绑定或搬迁重生床")
                return None
    return PlanDecision(skill, "rule", "下矿前在安全工作点安放或搬迁重生床")


def choose_bed_priority(rules, state, st, *, collect_food_first, first_iron=False):
    from .policy import PlanDecision, _supplies

    if (decision := choose_sleep_priority(
        rules, state, st, collect_food_first=collect_food_first, first_iron=first_iron,
    )) is not None:
        return decision
    if (decision := choose_spawn_bed_priority(rules, state)) is not None:
        return decision
    goal = rules.ledger_map.get("sleep_in_bed")
    if (goal is None or goal not in rules.active_goals or goal.id in rules._abandoned_goals
            or is_goal_achieved(goal, state, rules.completed_advancements)
            or is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed)):
        return None
    for requirement, name, args in _supplies(goal, state, completed_advs=rules.completed_advancements):
        source = args.get("bed_source")
        if (source == "village" and (rules._autonomous_target or goal.id not in normalize_goal_ids(rules.target_goal))
                and village_bed_source(state, st, allow_discovery=False) is None):
            continue  # Keep speculative village exploration behind known work.
        if (not source and args.get("for_wool") and not state.count("shears")
                and state.count("iron_ingot") >= IRON_PICK_INGOTS and iron_pick_replacement_urgent(state)):
            card_hit("C-1272", "铁料先制作急用铁镐，暂不派捕羊备床")
            return None
        nearby_wool = not source and args.get("for_wool") and nearby_shearable_sheep(state, st, radius=12)
        far_flock = False
        if first_iron and not nearby_wool and source is None:
            opportunity = wool_opportunity(state, st, allow_landmark=True) if args.get("for_wool") else None
            if (opportunity is None or opportunity.flock is None
                    or math.dist(feet_pos(st), flock_stance(opportunity.flock)) <= WOOL_DIRECT_LANDMARK_RADIUS):
                card_hit("C-372", f"首镐前跳过备床料 {requirement}")
                return None
            far_flock = True
        if (skill := rules._try_make(name, args, state)) is not None:
            rules._last_selected_goal_id = goal.id
            if far_flock:
                card_hit("C-1343", "原 C-1298：首镐前白天派发 64 格外已记忆羊群路线")
            if source is not None:
                reason = "将可用线手搓成床料" if source == "string" else "白天向已知村庄安全取床"
                card_hit("C-1343", f"原 C-1298：派发{reason}")
                return PlanDecision(skill, "rule", reason, goal_work_for=goal.id)
            if name == "craft_iron_gear" and args.get("item") == "shears":
                card_hit("C-1272", "用两块余铁优先派发备床剪刀，不需工作台")
            if first_iron and nearby_wool:
                card_hit("C-1234", "首夜前有近场活羊，先收同色床料再推进首镐")
            card_hit("C-023", f"站位安全且有备料机会，优先处理床料 {requirement}")
            return PlanDecision(skill, "rule", f"白天优先备床料（{requirement}）", goal_work_for=goal.id)
    return None
