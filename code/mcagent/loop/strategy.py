"""战略层编排器：持有当前 `Objective`、触发检测、目标切换、战术展开、历史与遥测。

在目标级边界事件上切换并写遥测，再委托战术层选技能（生存补给与 `safe_mode` 始终置顶）。
无可执行的规则目标时，先尝试解冻；仍无法展开才退避重试。
"""
from __future__ import annotations

from collections import deque
import math
import os
from typing import TYPE_CHECKING, Callable, Collection, Optional, Sequence

from ..planner import objective
from ..planner.objective import Objective
from ..planner.scheduler import DecisionScheduler
from ..runtime import State
from ..skills.world_memo import memo_for
from .context import DecisionContext, ObjectiveRecord, build_decision_context, classify_failure_kind, is_daytime
from .goals import (
    GoalSpec, _locality_bonus_multiplier, is_goal_achieved, is_prereq_satisfied,
    normalize_goal_ids, survival_readiness_multiplier,
)
from .strategy_async import (
    dispatch_async_objective, dispatch_async_skill_fallback, invalidate_pending_async, poll_async_scheduler,
)

if TYPE_CHECKING:
    from .policy import CampaignPlanner, PlanDecision

DEFAULT_STRATEGY_REVIEW_S: float = 600.0
DEFAULT_LANDMARK_COOLDOWN_S: float = 15.0
_EMPTY_OBJECTIVE_RETRY_S = (5.0, 15.0, 30.0)
_EMPTY_OBJECTIVE_WAKE_DIST = 2.0
_STARTUP_MILESTONES = frozenset({"mine_stone", "upgrade_tools", "smelt_iron"})
_UTILITY_SURVIVAL_SKILLS: frozenset[str] = frozenset({
    "eat_food", "scout_island", "survey_island", "gather_food", "manage_camp_chest",
})
_NON_OBJECTIVE_BUDGET_SKILLS = _UTILITY_SURVIVAL_SKILLS | {
    "night_shelter", "emergency_escape", "build_spawn_shelter", "heal_up", "sleep_in_bed",
}


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        val = float(raw) if (raw and raw.strip()) else default
    except ValueError:
        return default
    return val if math.isfinite(val) and val >= 0.0 else default


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return default if (raw is None or not raw.strip()) else raw.strip().lower() in ("1", "true", "yes", "on")


class StrategyOrchestrator:
    """`CampaignPlanner` 在 `rule` / `llm` 战略模式下的有状态编排内核。"""

    def __init__(self, planner: "CampaignPlanner", *, clock: Callable[[], float]) -> None:
        self.planner, self.clock = planner, clock
        self.current_objective: Optional[Objective] = None
        self._tracked_objective: Optional[Objective] = None
        self._objective_skill_elapsed_s, self._last_objective_decision_at = 0.0, float("-inf")
        self._objective_step: Optional[GoalSpec] = None
        self._objective_skill_name: Optional[str] = None
        self._objective_advancement_count = 0
        self._reset_empty_retry()
        self.recent_objectives: deque[ObjectiveRecord] = deque(maxlen=10)
        self._consecutive_goal_fails: dict[str, int] = {}
        self._last_failure_kind, self._last_failure_detail = {}, {}
        self._deaths_initialized, self._last_deaths_marker = False, (0, None)
        self._last_is_day, self._deferred_trigger, self._seen_failure_str = None, None, ""
        self._landmark_initialized: bool = False
        self._last_landmark_version: int = 0
        self._last_landmark_trigger_at: float = float("-inf")
        self.landmark_cooldown_s: float = env_float("MC_LANDMARK_COOLDOWN_S", DEFAULT_LANDMARK_COOLDOWN_S)
        self.scheduler: Optional[DecisionScheduler] = (
            DecisionScheduler(lambda _s: None, require_iron=planner.require_iron, clock=self.clock) if planner.strategy == "llm" else None
        )

    def _poll_landmark_version(self, state: State, now: Optional[float] = None) -> bool:
        """检测 `WorldResourceMemo.landmark_version` 是否递增（发现新村庄/遗迹传送门/要塞/机会实体等地标）。"""
        memo = memo_for(state)
        cur_ver = int(getattr(memo, "landmark_version", 0) or 0)
        if not self._landmark_initialized:
            self._landmark_initialized = True
            self._last_landmark_version = cur_ver
            return False
        if cur_ver < self._last_landmark_version:
            self._last_landmark_version = cur_ver
            return False
        if cur_ver > self._last_landmark_version:
            t_now = self.clock() if now is None else float(now)
            if self.landmark_cooldown_s > 0.0 and (t_now - self._last_landmark_trigger_at) < self.landmark_cooldown_s:
                return False
            self._last_landmark_version = cur_ver
            return True
        return False

    def apply_objective(self, obj: Optional[Objective], *, now: Optional[float] = None) -> None:
        self.current_objective = obj
        self._reset_objective_tracking()
        if obj is not None:
            self._reset_empty_retry()
            self._last_objective_decision_at = self.clock() if now is None else float(now)

    def _reset_objective_tracking(self) -> None:
        self._tracked_objective = self.current_objective
        self._objective_skill_elapsed_s = 0.0
        self._objective_step = None
        self._objective_skill_name = None
        self._objective_advancement_count = len(self.planner.rules.completed_advancements)

    def set_objective(self, obj: Optional[Objective], *, now: Optional[float] = None) -> None:
        if self.scheduler is not None:
            self.scheduler.invalidate()
        self.apply_objective(obj, now=now)
        if obj is None:
            self._reset_empty_retry()

    def sync_external_objective(self) -> None:
        if self.current_objective is not self._tracked_objective:
            self._reset_objective_tracking()
            self._reset_empty_retry()
            if self.current_objective is not None and self._last_objective_decision_at == float("-inf"):
                self._last_objective_decision_at = self.current_objective.started_at

    def current_objective_elapsed(self, _now: float) -> float:
        """无进展窗口内的目标技能耗时，不含避险、空闲与规划墙钟。"""
        if self.current_objective is None or self.current_objective is not self._tracked_objective:
            return 0.0
        return self._objective_skill_elapsed_s

    def _observe_advancement_progress(self) -> None:
        # RulePlanner 累积服务端进度；重复同步同一集合不会续期。
        count = len(self.planner.rules.completed_advancements)
        if count > self._objective_advancement_count:
            self._objective_advancement_count = count
            self._objective_skill_elapsed_s = 0.0

    def is_iron_complete(self, state: State) -> bool:
        iron_goal = self.planner.rules.ledger_map.get("smelt_iron")
        if iron_goal is not None and is_goal_achieved(iron_goal, state, self.planner.rules.completed_advancements):
            return True
        return state.count("iron_ingot") >= 1 or state.count("iron_pickaxe") >= 1

    def rule_objective(
        self, state: State, *, exclude_goals: Collection[str] = (), now: Optional[float] = None,
        prefer_near_term: bool = False,
    ) -> Optional[Objective]:
        """独立比较可展开的根目标，避免共用首个战术步的短链被长链挤掉。"""
        p = self.planner
        rules = p.rules
        t_now = self.clock() if now is None else float(now)
        for gid in rules.refresh_environment_blocks(state):
            self._consecutive_goal_fails[gid] = 0
        candidates, _ = objective.collect_objective_candidates(
            state, ledger=rules.ledger, registry=p.registry, min_verified=p.min_verified,
            include_stages=rules.include_stages, focus_goals=p.target_goal, completed_advs=rules.completed_advancements,
            ep_goal_fails=rules.ep_goal_fails, ep_goal_elapsed=rules.ep_goal_elapsed, telemetry=rules.telemetry,
            environment_blocks=rules._environment_blocks, reservation_book=p.reservations,
            hub_suspensions=rules._hub_suspensions, abandoned_goals=rules._abandoned_goals,
            exclude_goals=exclude_goals,
        )
        if not candidates:
            return None

        focused = set(normalize_goal_ids(p.target_goal))
        memo = memo_for(state)
        defer_unscouted = prefer_near_term or objective.has_quick_iron_candidate(candidates)
        bootstrap = not self.is_iron_complete(state)

        def rank_key(c: objective.ObjectiveCandidate) -> tuple[bool, bool, bool, bool, float]:
            root = rules.ledger_map[c.goal_id]
            step = rules.ledger_map[c.missing_prereqs[0]] if c.missing_prereqs else root
            is_focused = root.id in focused
            mult = 1.0 if is_focused else survival_readiness_multiplier(
                step, root, state, rules.completed_advancements, active_goals_by_id=rules.ledger_map, memo=memo,
            ) * _locality_bonus_multiplier(root, state, memo)
            # 空手开局时，木石底座可复用于后续铁器路线。
            if bootstrap and step.id == "prep_wood" and root.id in _STARTUP_MILESTONES:
                mult *= 1.6
            return (
                is_focused,
                root.id == step.id == "sleep_in_bed" and mult >= 5.0,
                not (defer_unscouted and c.unscouted_resource),
                prefer_near_term and c.score > 0 and len(c.missing_prereqs) <= 1,
                (c.marginal_roi or 0.0) * mult,
            )

        best = max(candidates, key=rank_key)
        budget_s = max(best.default_budget_s, min(600.0, best.est_remaining_cost_s * 1.4))
        return Objective(
            goal_id=best.goal_id, budget_s=budget_s, source="rule", started_at=t_now,
            why=f"规则贴现 ROI={(best.marginal_roi or 0.0):.4f}（预计剩余{best.est_remaining_cost_s:.0f}s）",
        )

    def build_context(
        self, state: State, *, current_objective: Optional[Objective] = None,
        current_objective_elapsed_s: Optional[float] = None, now: Optional[float] = None,
    ) -> DecisionContext:
        p = self.planner
        t_now = self.clock() if now is None else float(now)
        obj = self.current_objective if current_objective is None else current_objective
        obj_elapsed = self.current_objective_elapsed(t_now) if current_objective_elapsed_s is None else float(current_objective_elapsed_s)
        return build_decision_context(
            state, ledger=p.rules.ledger, registry=p.registry, min_verified=p.min_verified,
            include_stages=p.rules.include_stages, focus_goals=p.target_goal,
            completed_advs=p.rules.completed_advancements, ep_goal_fails=p.rules.ep_goal_fails,
            ep_goal_elapsed=p.rules.ep_goal_elapsed, telemetry=p.rules.telemetry,
            environment_blocks=p.rules._environment_blocks, current_objective=obj,
            current_objective_elapsed_s=obj_elapsed, recent_objectives=tuple(self.recent_objectives),
            elapsed_match_s=max(0.0, t_now - p._started_mono), max_match_seconds=p.max_seconds,
            subgoal_predicates=p.subgoal_provider(state) if p.subgoal_provider is not None else None,
            reservations=p.reserve_provider(state) if p.reserve_provider is not None else None,
            reservation_book=p.reservations,
            hub_suspensions=p.rules._hub_suspensions,
            abandoned_goals=p.rules._abandoned_goals,
        )

    def emit_objective_telemetry(
        self, *, trigger: str, source: str, obj: Optional[Objective], ms: float,
        prompt_tokens: int = 0, completion_tokens: int = 0, errors: Sequence[str] = (),
        adopted: bool = True, replaced_goal_id: Optional[str] = None,
    ) -> None:
        p = self.planner
        if p.on_objective_telemetry is None:
            return
        total_tok = int(prompt_tokens) + int(completion_tokens)
        cum_p = int(p.llm.stats.get("prompt_tokens", 0)) if p.llm is not None else 0
        cum_c = int(p.llm.stats.get("completion_tokens", 0)) if p.llm is not None else 0
        p.on_objective_telemetry({
            "trigger": trigger, "source": source,
            "goal_id": obj.goal_id if obj is not None else None, "budget_s": obj.budget_s if obj is not None else None,
            "why": obj.why if obj is not None else "",
            "route_branch": getattr(obj, "route_branch", "") if obj is not None else "",
            "ms": round(float(ms), 1),
            "prompt_tokens": int(prompt_tokens), "completion_tokens": int(completion_tokens), "total_tokens": total_tok,
            "cumulative_prompt_tokens": cum_p, "cumulative_completion_tokens": cum_c, "cumulative_total_tokens": cum_p + cum_c,
            "errors": list(errors), "adopted": bool(adopted), "replaced_goal_id": replaced_goal_id,
        })

    def record_objective_history(self, obj: Objective, *, outcome: str, failure_kind: str, now: float, detail: str = "") -> None:
        self.recent_objectives.append(ObjectiveRecord(
            goal_id=obj.goal_id, outcome=outcome, failure_kind=failure_kind,
            elapsed_s=round(self.current_objective_elapsed(now), 1), detail=detail,
        ))

    def on_skill_outcome(self, skill_name: str, *, ok: bool, elapsed_s: float) -> None:
        self.sync_external_objective()
        if self.current_objective is None:
            return
        gid = self.current_objective.goal_id
        for_objective = skill_name == self._objective_skill_name
        self._objective_skill_name = None
        if for_objective:
            if ok:
                self._objective_skill_elapsed_s = 0.0
            elif elapsed_s > 0.0:
                self._objective_skill_elapsed_s += float(elapsed_s)
        self._observe_advancement_progress()

        if skill_name in _NON_OBJECTIVE_BUDGET_SKILLS and not for_objective:
            return
        if ok:
            self._consecutive_goal_fails[gid] = 0
        else:
            self._consecutive_goal_fails[gid] = self._consecutive_goal_fails.get(gid, 0) + 1
            self._last_failure_kind.setdefault(gid, "other_replan")

    def _reset_empty_retry(self) -> None:
        self._empty_retry_index = 0
        self._empty_retry_at = float("-inf")
        self._empty_retry_origin: Optional[tuple[str, Optional[tuple[float, ...]]]] = None

    @staticmethod
    def _retry_location(state: State) -> tuple[str, Optional[tuple[float, ...]]]:
        status = state.st
        dim = str(status.get("dimension") or "overworld")
        pos = status.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) == 3:
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos):
                return dim, tuple(pos)
        return dim, None

    def _empty_retry_due(self, state: State, now: float) -> bool:
        if now >= self._empty_retry_at or self._empty_retry_origin is None:
            return True
        dim, pos = self._retry_location(state)
        old_dim, old_pos = self._empty_retry_origin
        return dim != old_dim or (
            pos is not None and (old_pos is None or math.dist(pos, old_pos) >= _EMPTY_OBJECTIVE_WAKE_DIST)
        )

    def _detect_trigger(
        self,
        state: State,
        now: float,
        *,
        died_since_last: bool,
        day_night_flipped: bool,
        landmark_discovered: bool = False,
        async_was_pending: bool,
    ) -> Optional[tuple[str, str, str]]:
        p = self.planner
        if self._deferred_trigger and self._deferred_trigger != "landmark_opportunity":
            trig, self._deferred_trigger = self._deferred_trigger, None
            return trig, ("respawn" if trig == "respawn" else "switched"), ("combat_or_death" if trig == "respawn" else "none")
        if died_since_last:
            return "respawn", "respawn", "combat_or_death"
        if day_night_flipped:
            return "day_night_changed", "switched", "none"
        if async_was_pending:
            if landmark_discovered:
                self._deferred_trigger = "landmark_opportunity"
            landmark_discovered = False
        elif self._deferred_trigger == "landmark_opportunity":
            self._deferred_trigger = None
            return "landmark_opportunity", "switched", "none"
        if self.current_objective is None:
            if landmark_discovered and self._empty_retry_origin is not None:
                return "landmark_opportunity", "switched", "none"
            return ("initial", "none", "none") if self._empty_retry_due(state, now) else None
        spec = p.rules.ledger_map.get(self.current_objective.goal_id)
        if spec is None:
            return "no_tactical_skill", "no_skill", "missing_prereq"
        if is_goal_achieved(spec, state, p.rules.completed_advancements):
            return "goal_achieved", "achieved", "none"
        if spec.id in p.rules._abandoned_goals or spec.id in p.rules._hub_suspensions:
            return "goal_abandoned", "max_fails", self._last_failure_kind.get(spec.id, "other_replan")
        if p.rules.blocked_targets(state, spec.id, refresh=False):
            return "env_blocked", "env_blocked", "env_blocked"
        self._observe_advancement_progress()
        # 只认可先前未满足的前置现在已满足；单纯切换到旁支或回退不续期。
        step = self._objective_step
        if step is not None and is_prereq_satisfied(step, state, p.rules.completed_advancements):
            self._objective_skill_elapsed_s = 0.0
            self._objective_step = None
        if self.current_objective_elapsed(now) >= self.current_objective.budget_s:
            return "budget_exceeded", "budget_exceeded", "timeout"
        if spec.max_fails_per_ep > 0 and self._consecutive_goal_fails.get(spec.id, 0) >= spec.max_fails_per_ep:
            return "max_fails_reached", "max_fails", self._last_failure_kind.get(spec.id, "other_replan")
        if landmark_discovered:
            return "landmark_opportunity", "switched", "none"
        if p.review_interval_s > 0.0 and (now - self._last_objective_decision_at) >= p.review_interval_s:
            return "periodic_review", "switched", "none"
        return None

    def _switch_objective(self, state: State, *, trigger: str, old_outcome: str, failure_kind: str, now: float, exclude_goals: Collection[str] = ()) -> None:
        p = self.planner
        prev_obj, prev_elapsed = self.current_objective, self.current_objective_elapsed(now)
        replaced_gid = prev_obj.goal_id if prev_obj is not None else None
        excluded = set(exclude_goals)
        if prev_obj is not None:
            detail = self._last_failure_detail.get(prev_obj.goal_id, "") if failure_kind != "none" else ""
            self.record_objective_history(prev_obj, outcome=old_outcome, failure_kind=failure_kind, now=now, detail=detail)
            spec = p.rules.ledger_map.get(prev_obj.goal_id)
            if trigger in ("max_fails_reached", "goal_abandoned") and spec is not None:
                if p.rules.is_hub_goal(spec.id):
                    p.rules.suspend_hub_goal(spec.id, state=state, reason=trigger)
                elif spec.max_fails_per_ep > 0:
                    p.rules.ep_goal_fails[spec.id] = max(p.rules.ep_goal_fails.get(spec.id, 0), spec.max_fails_per_ep)
                excluded.add(spec.id)
                self._consecutive_goal_fails[spec.id] = 0
            elif trigger == "budget_exceeded" and spec is not None:
                p.rules.ep_goal_elapsed[spec.id] = max(p.rules.ep_goal_elapsed.get(spec.id, 0.0), prev_obj.budget_s)
                excluded.add(spec.id)

        timed_out = trigger == "budget_exceeded"
        rule_obj = self.rule_objective(state, exclude_goals=excluded, now=now, prefer_near_term=timed_out)
        if rule_obj is None and excluded and timed_out:
            rule_obj = self.rule_objective(state, now=now, prefer_near_term=True)
        if rule_obj is None:
            reopened = p.rules.recover_exhausted_goals(state, now=now, exclude_goals=excluded)
            if reopened is not None:
                self._consecutive_goal_fails.pop(reopened, None)
                rule_obj = self.rule_objective(state, exclude_goals=excluded, now=now, prefer_near_term=timed_out)
        self.apply_objective(rule_obj, now=now)
        if rule_obj is None:
            self._empty_retry_origin = self._retry_location(state)
            self._empty_retry_at = now + _EMPTY_OBJECTIVE_RETRY_S[self._empty_retry_index]
            self._empty_retry_index = min(self._empty_retry_index + 1, len(_EMPTY_OBJECTIVE_RETRY_S) - 1)
        self._last_objective_decision_at = now
        if trigger == "landmark_opportunity":
            self._last_landmark_trigger_at = now
        self.emit_objective_telemetry(
            trigger=trigger, source="rule", obj=rule_obj, ms=0.0,
            adopted=rule_obj is not None, replaced_goal_id=replaced_gid,
        )
        if p.strategy == "llm":
            dispatch_async_objective(self, state, trigger=trigger, prev_objective=prev_obj, prev_elapsed_s=prev_elapsed, now=now)

    def _try_expand_current(self, state: State, fired_trigger: Optional[str]) -> Optional["PlanDecision"]:
        from .policy import PlanDecision

        if self.current_objective is None:
            return None
        tactical = self.planner.rules.for_objective(self.current_objective.goal_id)
        dec = tactical.choose_for_objective(state)
        if dec.skill is None:
            return None
        if (step := tactical.ledger_map.get(tactical._last_selected_goal_id)) is not None:
            # 生存技能只有明确作为台账步骤本身派发时才记账（如睡觉进度）。
            if dec.skill.name not in _NON_OBJECTIVE_BUDGET_SKILLS or dec.skill.name == step.skill:
                self._objective_skill_name = dec.skill.name
            self._objective_step = (
                step if step.id != self.current_objective.goal_id
                and not is_prereq_satisfied(step, state, tactical.completed_advancements) else None
            )
        self.planner._last_selected_goal_id = tactical._last_selected_goal_id or self.current_objective.goal_id
        self.planner.rules._last_selected_goal_id = self.planner._last_selected_goal_id
        return PlanDecision(
            dec.skill, dec.source, f"[目标:{self.current_objective.goal_id}] {dec.reason}",
            environment_recovery=dec.environment_recovery, objective=self.current_objective,
            objective_source=self.current_objective.source, objective_trigger=fired_trigger,
            safety_escape=dec.safety_escape,
        )

    def select(self, state: State, recent_failures: list[str]) -> "PlanDecision":
        from .policy import PlanDecision

        p = self.planner
        self.sync_external_objective()
        self._objective_skill_name = None
        now = self.clock()
        woken_hubs = p.rules.refresh_environment_blocks(state)
        for gid in woken_hubs:
            self._consecutive_goal_fails[gid] = 0
        if woken_hubs and self.current_objective is None:
            self._empty_retry_at = now

        if recent_failures and recent_failures[-1] != self._seen_failure_str:
            self._seen_failure_str = recent_failures[-1]
            if self.current_objective is not None:
                gid = self.current_objective.goal_id
                self._last_failure_kind[gid] = classify_failure_kind("", self._seen_failure_str)
                self._last_failure_detail[gid] = self._seen_failure_str

        deaths_marker = (len(state.deaths), state.deaths[-1] if state.deaths else None)
        if not self._deaths_initialized:
            self._deaths_initialized, self._last_deaths_marker, died_since_last = True, deaths_marker, False
        else:
            died_since_last = deaths_marker != self._last_deaths_marker
            self._last_deaths_marker = deaths_marker

        cur_day = is_daytime(state)
        day_night_flipped = bool(cur_day is not None and self._last_is_day is not None and cur_day != self._last_is_day)
        if cur_day is not None:
            self._last_is_day = cur_day

        landmark_discovered = self._poll_landmark_version(state, now=now)

        if died_since_last:
            invalidate_pending_async(self, "respawn")
        elif day_night_flipped:
            invalidate_pending_async(self, "day_night_changed")

        if (urgent := p.rules.choose_urgent_survival_or_safe_mode(state)) is not None:
            if state.in_safe_mode:
                invalidate_pending_async(self, "safe_mode")
            if died_since_last:
                self._deferred_trigger = "respawn"
            elif day_night_flipped and self._deferred_trigger != "respawn":
                self._deferred_trigger = "day_night_changed"
            elif landmark_discovered and not self._deferred_trigger:
                self._deferred_trigger = "landmark_opportunity"
            p._last_selected_goal_id = None
            return PlanDecision(
                urgent.skill, urgent.source, urgent.reason, objective=self.current_objective,
                objective_source=self.current_objective.source if self.current_objective else None,
                safety_escape=urgent.safety_escape,
            )

        # 轮询前记录 pending（含已完成但未取走的结果），让模型目标先用于本拍。
        async_was_pending = (
            (landmark_discovered or self._deferred_trigger == "landmark_opportunity")
            and self.scheduler is not None
            and self.scheduler.has_pending()
        )
        fallback_skill_decision = poll_async_scheduler(self, state, now)
        fired_trigger: Optional[str] = None
        if (trig_info := self._detect_trigger(
            state, now,
            died_since_last=died_since_last,
            day_night_flipped=day_night_flipped,
            landmark_discovered=landmark_discovered,
            async_was_pending=async_was_pending,
        )) is not None:
            fired_trigger, old_outcome, f_kind = trig_info
            self._switch_objective(state, trigger=fired_trigger, old_outcome=old_outcome, failure_kind=f_kind, now=now)

        if (proactive := p.rules.choose_proactive_survival(state)) is not None:
            p._last_selected_goal_id = None
            return PlanDecision(
                proactive.skill, proactive.source, proactive.reason, objective=self.current_objective,
                objective_source=self.current_objective.source if self.current_objective else None,
                objective_trigger=fired_trigger,
                safety_escape=proactive.safety_escape,
            )

        if self.current_objective is not None:
            if (expanded := self._try_expand_current(state, fired_trigger)) is not None:
                return expanded
            failed_gid, fired_trigger = self.current_objective.goal_id, "no_tactical_skill"
            self._switch_objective(
                state, trigger="no_tactical_skill", old_outcome="no_skill",
                failure_kind="missing_prereq", now=now, exclude_goals={failed_gid},
            )
            if (expanded2 := self._try_expand_current(state, fired_trigger)) is not None:
                return expanded2

        base_dec = p.rules.choose(state)
        p._last_selected_goal_id = p.rules._last_selected_goal_id
        if base_dec.skill is not None or base_dec.stop_episode:
            return PlanDecision(
                base_dec.skill, base_dec.source, base_dec.reason,
                environment_recovery=base_dec.environment_recovery,
                stop_episode=base_dec.stop_episode,
                objective=self.current_objective,
                objective_source=self.current_objective.source if self.current_objective else None,
                objective_trigger=fired_trigger,
                cooldown_blocked=base_dec.cooldown_blocked,
                blocked_goal_id=base_dec.blocked_goal_id,
                safety_escape=base_dec.safety_escape,
            )

        if fallback_skill_decision is not None:
            return fallback_skill_decision
        if p.strategy == "llm":
            dispatch_async_skill_fallback(self, state, recent_failures)

        return PlanDecision(
            base_dec.skill, base_dec.source, base_dec.reason,
            environment_recovery=base_dec.environment_recovery,
            stop_episode=base_dec.stop_episode,
            objective=self.current_objective,
            objective_source=self.current_objective.source if self.current_objective else None,
            objective_trigger=fired_trigger,
            cooldown_blocked=base_dec.cooldown_blocked,
            blocked_goal_id=base_dec.blocked_goal_id,
            safety_escape=base_dec.safety_escape,
        )
