"""战略层编排器：持有当前 `Objective`、触发检测、目标切换、战术展开、历史与遥测。

在目标级边界事件上切换并写遥测，再委托战术层选技能（生存补给与 `safe_mode` 始终置顶）。
无可执行的规则目标时，先尝试解冻；仍无法展开才退避重试。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import os
import time
from typing import TYPE_CHECKING, Callable, Collection, Optional, Sequence

from mcagent.cardhit import card_hit

from ..planner import objective
from ..planner.objective import Objective
from ..planner.scheduler import DecisionScheduler
from ..runtime import State, _inv_fingerprint
from ..skills.base import _COOLDOWN
from ..skills.night_shelter import is_night_shelter_window
from ..skills.surface_return import ReturnToSurface
from ..skills.world_memo import memo_for
from .context import DecisionContext, ObjectiveRecord, build_decision_context, classify_failure_kind, is_daytime
from .diamond_push import DIAMOND_DEFERRED_GOALS, post_iron_core_active, post_iron_core_priority
from .goals import (
    CORE_MAINLINE_GOALS,
    GoalSpec, _locality_bonus_multiplier, goal_landmarks_satisfied, has_taming_items, is_goal_achieved,
    is_prereq_satisfied, normalize_goal_ids, survival_readiness_multiplier,
)
from .mine_cooldown import MINE_RETRY_WAKE, in_mine_retry_location
from .objective_opportunities import immediate_opportunity_ready
from .pick_restore import PICK_RESTORE_PRIORITY, iron_pick_restore_needed
from .routine_explore import ROUTINE_EXPLORE_WAKE
from .shelter_yield import record_shelter_yield
from .strategy_async import (
    SkillFallbackRetry,
    dispatch_async_objective, dispatch_async_skill_fallback, invalidate_pending_async, poll_async_scheduler,
)

if TYPE_CHECKING:
    from .policy import CampaignPlanner, PlanDecision, RulePlanner

DEFAULT_STRATEGY_REVIEW_S: float = 600.0
DEFAULT_LANDMARK_COOLDOWN_S: float = 15.0
_EMPTY_OBJECTIVE_RETRY_S = (5.0, 15.0, 30.0)
_STALLED_OBJECTIVE_RETRY_S = (*_EMPTY_OBJECTIVE_RETRY_S, 60.0, 120.0)
_EMPTY_OBJECTIVE_WAKE_DIST = 2.0
_EXPANSION_RETRY_S = 30.0
_POST_IRON_SIDE_RETRY_S = 300.0
_POST_IRON_SIDE_RETRY_DIST = 32.0
_EXPANSION_STATUS_KEYS = ("ready", "alive", "on_ground", "in_water", "submerged", "in_lava",
                          "on_fire", "is_sleeping", "health", "food")
_STARTUP_MILESTONES = frozenset({"mine_stone", "upgrade_tools", "smelt_iron"})
_UTILITY_SURVIVAL_SKILLS: frozenset[str] = frozenset({
    "eat_food", "scout_island", "survey_island", "gather_food", "manage_camp_chest",
    "drop_junk",
})
_NON_OBJECTIVE_BUDGET_SKILLS = _UTILITY_SURVIVAL_SKILLS | {
    "night_shelter", "emergency_escape", "build_spawn_shelter", "heal_up", "sleep_in_bed",
    "return_to_overworld",
    "loot_structure",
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


@dataclass(frozen=True)
class _LandmarkChange:
    observed: bool
    unlocked: frozenset[str]

    def merge(self, newer: _LandmarkChange) -> _LandmarkChange:
        return _LandmarkChange(self.observed or newer.observed, self.unlocked | newer.unlocked)


@dataclass(frozen=True)
class _ExpansionHold:
    retry_at: float
    site: tuple[object, ...]
    goal_ids: tuple[str, ...]
    skill_keys: frozenset[str]
    gates: tuple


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
        self._cooldown_stalled = False
        self._reset_empty_retry()
        self._expansion_holds: dict[str, _ExpansionHold] = {}
        self._side_retry_holds: dict[str, tuple[float, str, Optional[tuple[float, ...]]]] = {}
        self._expansion_inventory: Optional[dict] = None
        self._expansion_counts: Optional[dict[str, int]] = None
        self.recent_objectives: deque[ObjectiveRecord] = deque(maxlen=10)
        self._consecutive_goal_fails: dict[str, int] = {}
        self._last_failure_kind, self._last_failure_detail = {}, {}
        self._deaths_initialized, self._last_deaths_marker = False, (0, None)
        self._last_is_day, self._deferred_trigger, self._seen_failure_str = None, None, ""
        self._had_taming_items = False
        self._had_taming_opportunity = False
        self._last_landmark_version: Optional[int] = None
        self._landmark_features = None
        self._landmark_goals: frozenset[str] = frozenset()
        self._deferred_landmark: Optional[_LandmarkChange] = None
        self._last_landmark_trigger_at: float = float("-inf")
        self.landmark_cooldown_s: float = env_float("MC_LANDMARK_COOLDOWN_S", DEFAULT_LANDMARK_COOLDOWN_S)
        self.scheduler: Optional[DecisionScheduler] = (
            DecisionScheduler(lambda _s: None, require_iron=planner.require_iron, clock=self.clock) if planner.strategy == "llm" else None
        )
        self._skill_fallback_retry = SkillFallbackRetry()
        self.goal_revision = 0
        self._goal_changes: dict[str, tuple[int, str]] = {}
        if self.scheduler is not None:
            planner.rules._on_goal_unavailable = self._on_goal_unavailable

    def _poll_landmark_version(self, state: State, now: float) -> Optional[_LandmarkChange]:
        """Compare observations at each new version; accumulate discoveries during cooldown."""
        memo = memo_for(state)
        version, last_version = memo.landmark_version, self._last_landmark_version
        if last_version is not None:
            if version == last_version:
                return None
            if version > last_version and now - self._last_landmark_trigger_at < self.landmark_cooldown_s:
                return None
            if version < last_version:
                self._deferred_landmark = None

        features = memo.landmark_features()
        observed = features != self._landmark_features
        self._last_landmark_version = version
        unlocked: frozenset[str] = frozenset()
        if observed:
            satisfied = frozenset(
                g.id for g in self.planner.rules.active_goals
                if g.requires_landmarks and goal_landmarks_satisfied(g, memo, state=state)
            )
            unlocked = satisfied - self._landmark_goals
            self._landmark_features, self._landmark_goals = features, satisfied
        if last_version is not None and version > last_version:
            # A version-only notification (no recorded observation) retains its explicit wake-up semantics.
            return _LandmarkChange(observed, unlocked)
        return None

    def _note_goal_change(self, goal_id: str, reason: str) -> None:
        self.goal_revision += 1
        self._goal_changes[goal_id] = self.goal_revision, reason

    def _on_goal_unavailable(self, goal_id: str) -> None:
        self._note_goal_change(goal_id, "已被挂起或放弃")

    def stale_goal_reason(self, goal_id: str, request_revision: int, state: State) -> str:
        rules = self.planner.rules
        spec = rules.ledger_map.get(goal_id)
        if spec is not None and is_goal_achieved(spec, state, rules.completed_advancements):
            return "已达成"
        if (change := self._goal_changes.get(goal_id)) is not None and change[0] > request_revision:
            return change[1]
        if goal_id in rules._hub_suspensions or goal_id in rules._abandoned_goals:
            return "已被挂起或放弃"
        return ""

    def wake_after_stale_goal(self, goal_id: str) -> None:
        if self.current_objective is None or self.current_objective.goal_id == goal_id:
            self._reset_empty_retry()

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

    def _expansion_site(self, state: State) -> tuple[object, ...]:
        with state._lock:
            st, inv = state.st, state.inventory
            scope, (_, pos), day = state.world_scope(), self._retry_location(state), is_daytime(state)
            dirty = state.inventory_dirty
        if inv is not self._expansion_inventory:
            self._expansion_inventory, self._expansion_counts = inv, _inv_fingerprint(inv)
        return (
            scope, tuple(map(math.floor, pos)) if pos is not None else None,
            day, is_night_shelter_window(st), memo_for(state).landmark_version,
            tuple(st.get(key) for key in _EXPANSION_STATUS_KEYS),
            dirty, self._expansion_counts, self.planner.reservations.entries,
            len(self.planner.rules.completed_advancements),
        )

    def _expansion_gates(self, goal_ids: tuple[str, ...], skill_keys: frozenset[str], wall_now: float) -> tuple:
        rules = self.planner.rules
        return (
            tuple((rules._hub_suspensions.get(gid), gid in rules._abandoned_goals) for gid in goal_ids),
            tuple((rules.environment_block(key), _COOLDOWN.get(key, 0.0) > wall_now) for key in skill_keys),
        )

    def _hold_expansion(self, goal_id: str, tactical: RulePlanner, state: State, now: float) -> None:
        goal_ids = tuple(goal.id for goal in tactical.active_goals)
        skill_keys = frozenset(key for gid in goal_ids for key in tactical._goal_cooldown_keys(gid, state))
        self._expansion_holds[goal_id] = _ExpansionHold(
            now + _EXPANSION_RETRY_S, self._expansion_site(state), goal_ids, skill_keys,
            self._expansion_gates(goal_ids, skill_keys, time.time()),
        )
        if self.scheduler is not None:
            self._note_goal_change(goal_id, "在该请求发出后确认战术不可展开")
        card_hit("C-193", "记录战术不可展开根目标，暂避战略重选")

    def active_expansion_holds(self, state: State, now: float) -> Collection[str]:
        """Root-only exclusions. Never enter the shared tactical failure/stop-loss ledger."""
        holds = self._expansion_holds
        if holds:
            site, wall_now = self._expansion_site(state), time.time()
            released = [
                gid for gid, hold in holds.items()
                if now >= hold.retry_at or site != hold.site
                or self._expansion_gates(hold.goal_ids, hold.skill_keys, wall_now) != hold.gates
            ]
            for gid in released:
                del holds[gid]
            if released:
                self._empty_retry_at = now
                card_hit("C-193", "暂避条件变化或到期，立即复核战略目标")
        return holds.keys()

    @staticmethod
    def _taming_opportunity_ready(state: State) -> bool:
        return not state.inventory_dirty and immediate_opportunity_ready(
            "tame_an_animal", state, state.st, memo_for(state),
        )

    def _first_iron_exclusions(self, state: State) -> set[str]:
        excluded = self.planner.rules.first_iron_exclusions(state)
        if "tame_an_animal" in excluded and self._taming_opportunity_ready(state):
            excluded.remove("tame_an_animal")
        return excluded

    def rule_objective(
        self, state: State, *, exclude_goals: Collection[str] = (), now: Optional[float] = None,
        prefer_near_term: bool = False, direct_goal: Optional[str] = None,
    ) -> Optional[Objective]:
        """独立比较可展开的根目标，避免共用首个战术步的短链被长链挤掉。"""
        p = self.planner
        rules = p.rules
        t_now = self.clock() if now is None else float(now)
        for gid in rules.refresh_environment_blocks(state):
            self._consecutive_goal_fails[gid] = 0
        focus = p.target_goal
        if direct_goal is not None:
            if not any(g.id == direct_goal for g in rules.active_goals):
                return None
            if direct_goal in objective.campaign_tier_exclusions(state, rules.ledger_map, rules.completed_advancements):
                # Only probe this live, direct opportunity across the T2 stage gate;
                # don't put other pre-iron side goals in the campaign/model pool.
                focus = direct_goal
        candidates, _ = objective.collect_objective_candidates(
            state, ledger=rules.ledger, registry=p.registry, min_verified=p.min_verified,
            include_stages=rules.include_stages, focus_goals=focus, completed_advs=rules.completed_advancements,
            ep_goal_fails=rules.ep_goal_fails, ep_goal_elapsed=rules.ep_goal_elapsed, telemetry=rules.telemetry,
            environment_blocks=rules._environment_blocks, reservation_book=p.reservations,
            hub_suspensions=rules._hub_suspensions, abandoned_goals=rules._abandoned_goals,
            exclude_goals=set(exclude_goals) | self.active_expansion_holds(state, t_now) | self._first_iron_exclusions(state),
        )
        if not candidates:
            return None

        focused = set(normalize_goal_ids(p.target_goal))
        memo = memo_for(state)
        bootstrap = not self.is_iron_complete(state)
        core_active = not focused and post_iron_core_active(state, rules.completed_advancements)

        def rank_key(c: objective.ObjectiveCandidate) -> tuple[bool, bool, bool, int, bool, float]:
            root = rules.ledger_map[c.goal_id]
            step = rules.ledger_map[c.missing_prereqs[0]] if c.missing_prereqs else root
            is_focused = root.id in focused
            mult = 1.0 if is_focused else survival_readiness_multiplier(
                step, root, state, rules.completed_advancements, active_goals_by_id=rules.ledger_map, memo=memo,
            )
            if (
                not is_focused and c.prereqs_met and c.marginal_roi and root.requires_landmarks
                and all(
                    (parent := rules.ledger_map.get(pid)) is not None
                    and pid not in rules._hub_suspensions and pid not in rules._abandoned_goals
                    and not (rules._environment_blocks and rules._block_for_goal(parent, state))
                    for pid in root.prereq_goals
                )
            ):
                mult *= _locality_bonus_multiplier(root, state, memo)
            # 空手开局时，木石底座可复用于后续铁器路线。
            if bootstrap and step.id == "prep_wood" and root.id in _STARTUP_MILESTONES:
                mult *= 1.6
            return (
                not c.env_retry,
                is_focused,
                c.sleep_now,
                c.progression_priority or (post_iron_core_priority(root.id) if core_active else 0),
                prefer_near_term and c.score > 0 and len(c.missing_prereqs) <= 1,
                (c.marginal_roi or 0.0) * mult,
            )

        if direct_goal is None:
            best = max(candidates, key=rank_key)
        else:
            best = next((c for c in candidates if c.goal_id == direct_goal and c.prereqs_met), None)
            if best is None or any(c.sleep_now or c.progression_priority == PICK_RESTORE_PRIORITY for c in candidates):
                return None
            skill, _ = rules.for_objective(direct_goal).expand_objective_skill(state)
            if skill is None or skill.name != rules.ledger_map[direct_goal].skill:
                return None
        budget_s = max(best.default_budget_s, min(600.0, best.est_remaining_cost_s * 1.4))
        return Objective(
            goal_id=best.goal_id, budget_s=budget_s, source="rule", started_at=t_now,
            why=f"规则贴现 ROI={(best.marginal_roi or 0.0):.4f}（预计剩余{best.est_remaining_cost_s:.0f}s）",
        )

    def _take_taming_opportunity(self, state: State, now: float) -> Optional[str]:
        if self.planner.target_goal or state.inventory_dirty:
            return None
        held = has_taming_items(state)
        gained = held and not self._had_taming_items
        self._had_taming_items = held
        ready = self._taming_opportunity_ready(state)
        appeared = ready and not self._had_taming_opportunity
        self._had_taming_opportunity = ready
        previous = self.current_objective
        if not ready or not (gained or appeared) or (previous is not None and previous.goal_id == "tame_an_animal"):
            return None
        candidate = self.rule_objective(state, now=now, direct_goal="tame_an_animal")
        if candidate is None:
            return None
        if previous is not None:
            self.record_objective_history(previous, outcome="switched", failure_kind="none", now=now)
        trigger = "t2_inventory_opportunity" if gained else "t2_roadside_opportunity"
        card_hit("C-613", "及时发现可驯服动物，在技能边界切换到驯服")
        invalidate_pending_async(self, trigger)
        self.apply_objective(candidate, now=now)
        self.emit_objective_telemetry(
            trigger=trigger, source="rule", obj=candidate, ms=0.0, adopted=True,
            replaced_goal_id=previous.goal_id if previous is not None else None,
        )
        return trigger

    def build_context(
        self, state: State, *, current_objective: Optional[Objective] = None,
        current_objective_elapsed_s: Optional[float] = None, now: Optional[float] = None,
        exclude_goals: Collection[str] = (),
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
            exclude_goals=set(exclude_goals) | self.active_expansion_holds(state, t_now) | self._first_iron_exclusions(state),
        )

    def emit_objective_telemetry(
        self, *, trigger: str, source: str, obj: Optional[Objective], ms: float,
        prompt_tokens: int = 0, completion_tokens: int = 0, errors: Sequence[str] = (),
        adopted: bool = True, replaced_goal_id: Optional[str] = None,
        revalidated_for: Sequence[str] = (),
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
            **({"revalidated_for": list(revalidated_for)} if revalidated_for else {}),
        })

    def record_objective_history(self, obj: Objective, *, outcome: str, failure_kind: str, now: float, detail: str = "") -> None:
        self.recent_objectives.append(ObjectiveRecord(
            goal_id=obj.goal_id, outcome=outcome, failure_kind=failure_kind,
            elapsed_s=round(self.current_objective_elapsed(now), 1), detail=detail,
        ))

    def on_skill_outcome(
        self, skill_name: str, *, ok: bool, elapsed_s: float, count_for_stop_loss: bool = True,
    ) -> None:
        self.sync_external_objective()
        if self.current_objective is None:
            return
        gid = self.current_objective.goal_id
        for_objective = skill_name == self._objective_skill_name
        self._objective_skill_name = None
        if for_objective and count_for_stop_loss:
            if ok:
                self._objective_skill_elapsed_s = 0.0
            elif elapsed_s > 0.0:
                self._objective_skill_elapsed_s += float(elapsed_s)
        self._observe_advancement_progress()
        if not count_for_stop_loss:
            return

        if skill_name in _NON_OBJECTIVE_BUDGET_SKILLS and not for_objective:
            return
        if ok:
            self._consecutive_goal_fails[gid] = 0
        else:
            self._consecutive_goal_fails[gid] = self._consecutive_goal_fails.get(gid, 0) + 1
            self._last_failure_kind.setdefault(gid, "other_replan")

    def set_cooldown_stalled(self, stalled: bool) -> None:
        """延长无目标重规划退避，不改变战术选择或事件唤醒。"""
        self._cooldown_stalled = stalled
        if not stalled:
            self._reset_empty_retry()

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
        landmark: Optional[_LandmarkChange],
    ) -> Optional[tuple[str, str, str]]:
        p = self.planner
        if self._deferred_trigger:
            trig, self._deferred_trigger = self._deferred_trigger, None
            return trig, ("respawn" if trig == "respawn" else "switched"), ("combat_or_death" if trig == "respawn" else "none")
        if died_since_last:
            return "respawn", "respawn", "combat_or_death"
        if day_night_flipped:
            return "day_night_changed", "switched", "none"
        if self.current_objective is None:
            if landmark is not None and self._empty_retry_origin is not None:
                return "landmark_opportunity", "switched", "none"
            return ("initial", "none", "none") if self._empty_retry_due(state, now) else None
        spec = p.rules.ledger_map.get(self.current_objective.goal_id)
        if spec is None:
            return "no_tactical_skill", "no_skill", "missing_prereq"
        restoring_pick = spec.id == "iron_tools" and iron_pick_restore_needed(
            state, p.rules.active_goals, p.rules.completed_advancements, target_ids=normalize_goal_ids(p.target_goal),
        )
        if not restoring_pick and is_goal_achieved(spec, state, p.rules.completed_advancements):
            return "goal_achieved", "achieved", "none"
        if spec.id in self._first_iron_exclusions(state):
            card_hit("C-372", f"首镐主轴可推进，切换已持有的支线目标 {spec.id}")
            return "first_iron_rush", "switched", "none"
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
        if spec.max_fails_per_ep > 0 and max(
            self._consecutive_goal_fails.get(spec.id, 0), p.rules.ep_goal_fails.get(spec.id, 0),
        ) >= spec.max_fails_per_ep:
            return "max_fails_reached", "max_fails", self._last_failure_kind.get(spec.id, "other_replan")
        if landmark is not None:
            if spec.id in CORE_MAINLINE_GOALS and in_mine_retry_location(state):
                if landmark is not self._deferred_landmark:
                    self._deferred_landmark = landmark
                    card_hit("C-318", "深矿道主线优先，将新地标机会保留到出井后")
                return None
            return "landmark_opportunity", "switched", "none"
        if p.review_interval_s > 0.0 and (now - self._last_objective_decision_at) >= p.review_interval_s:
            return "periodic_review", "switched", "none"
        return None

    def _side_recovery_holds(self, state: State, now: float) -> Collection[str]:
        holds = self._side_retry_holds
        if holds:
            dim, pos = self._retry_location(state)
            for gid, (until, old_dim, old_pos) in tuple(holds.items()):
                if now >= until or dim != old_dim or (
                    pos is not None and old_pos is not None
                    and math.hypot(pos[0] - old_pos[0], pos[2] - old_pos[2]) >= _POST_IRON_SIDE_RETRY_DIST
                ):
                    del holds[gid]
        return holds.keys()

    def _switch_objective(
        self, state: State, *, trigger: str, old_outcome: str, failure_kind: str, now: float,
        failure_detail: Optional[str] = None,
        exclude_goals: Collection[str] = (), landmark: Optional[_LandmarkChange] = None, deferred: bool = False,
    ) -> bool:
        p = self.planner
        prev_obj, prev_elapsed = self.current_objective, self.current_objective_elapsed(now)
        replaced_gid = prev_obj.goal_id if prev_obj is not None else None
        held = self.active_expansion_holds(state, now)
        excluded = set(exclude_goals) | held
        if landmark is not None:
            fresh_llm = (
                deferred and prev_obj is not None and prev_obj.source == "llm"
                and now - prev_obj.started_at < max(5.0, self.landmark_cooldown_s)
            )
            rule_obj = None if fresh_llm else self.rule_objective(state, exclude_goals=excluded, now=now)
            unchanged = rule_obj is None or rule_obj.goal_id == replaced_gid
            if fresh_llm or (landmark.observed and unchanged):
                # Do not restart the budget or the tactical plan to review a new alternative.
                if landmark.unlocked and dispatch_async_objective(
                    self, state, trigger=trigger, prev_objective=prev_obj, prev_elapsed_s=prev_elapsed,
                    now=now, landmark_goals=landmark.unlocked, exclude_goals=excluded,
                ):
                    self._last_landmark_trigger_at = now
                return False

        if prev_obj is not None:
            if trigger == "goal_achieved" and self.scheduler is not None:
                self._note_goal_change(prev_obj.goal_id, "已达成")
            detail = self._last_failure_detail.get(prev_obj.goal_id, "") if failure_kind != "none" else ""
            if failure_detail is not None:
                detail = failure_detail
            self.record_objective_history(prev_obj, outcome=old_outcome, failure_kind=failure_kind, now=now, detail=detail)
            spec = p.rules.ledger_map.get(prev_obj.goal_id)
            if trigger in ("max_fails_reached", "goal_abandoned") and spec is not None:
                if p.rules.is_hub_goal(spec.id):
                    p.rules.suspend_hub_goal(spec.id, state=state, reason=trigger)
                    if spec.id in CORE_MAINLINE_GOALS:
                        self._consecutive_goal_fails[spec.id] = 0
                else:
                    p.rules.mark_goal_stopped_out(spec.id, state, now=now)
                    if (spec.max_fails_per_ep > 0 and not p.target_goal and spec.id in DIAMOND_DEFERRED_GOALS
                            and post_iron_core_active(state, p.rules.completed_advancements)):
                        dim, pos = self._retry_location(state)
                        self._side_retry_holds[spec.id] = now + _POST_IRON_SIDE_RETRY_S, dim, pos
                        card_hit("C-387", f"{spec.id} 达到失败上限，300 秒或水平移动 32 格前禁止解冻")
                excluded.add(spec.id)
            elif trigger == "budget_exceeded" and spec is not None:
                p.rules.ep_goal_elapsed[spec.id] = max(p.rules.ep_goal_elapsed.get(spec.id, 0.0), prev_obj.budget_s)
                excluded.add(spec.id)

        timed_out = trigger == "budget_exceeded"
        if landmark is None:
            rule_obj = self.rule_objective(state, exclude_goals=excluded, now=now, prefer_near_term=timed_out)
            if rule_obj is None and excluded and timed_out and replaced_gid in CORE_MAINLINE_GOALS:
                rule_obj = self.rule_objective(state, now=now, prefer_near_term=True)
                if rule_obj is not None:
                    excluded.clear()
                    card_hit("C-396", f"{replaced_gid} 核心主线超时且无替代目标，允许重选")
        if rule_obj is None:
            reopened = p.rules.recover_exhausted_goals(
                state, now=now,
                exclude_goals=excluded | self._side_recovery_holds(state, now) | self._first_iron_exclusions(state),
            )
            if reopened is not None:
                self._consecutive_goal_fails.pop(reopened, None)
                rule_obj = self.rule_objective(state, exclude_goals=excluded, now=now, prefer_near_term=timed_out)
        self.apply_objective(rule_obj, now=now)
        if rule_obj is None:
            delays = _STALLED_OBJECTIVE_RETRY_S if self._cooldown_stalled else _EMPTY_OBJECTIVE_RETRY_S
            self._empty_retry_origin = self._retry_location(state)
            self._empty_retry_at = now + delays[self._empty_retry_index]
            self._empty_retry_index = min(self._empty_retry_index + 1, len(delays) - 1)
        self._last_objective_decision_at = now
        if trigger == "landmark_opportunity":
            self._last_landmark_trigger_at = now
        self.emit_objective_telemetry(
            trigger=trigger, source="rule", obj=rule_obj, ms=0.0,
            adopted=rule_obj is not None, replaced_goal_id=replaced_gid,
        )
        if p.strategy == "llm":
            dispatch_async_objective(
                self, state, trigger=trigger, prev_objective=prev_obj, prev_elapsed_s=prev_elapsed,
                now=now, exclude_goals=excluded,
            )
        return True

    def _try_expand_current(self, state: State, fired_trigger: Optional[str], now: float) -> "PlanDecision":
        from .policy import PlanDecision

        assert self.current_objective is not None
        tactical = self.planner.rules.for_objective(self.current_objective.goal_id)
        dec = tactical.choose_for_objective(state)
        if dec.mine_recovery:
            return replace(dec, objective=self.current_objective, objective_source=self.current_objective.source,
                           objective_trigger=fired_trigger)
        if dec.skill is None:
            mine_wait = dec.idle_wake_on == MINE_RETRY_WAKE
            if mine_wait or dec.objective_deferred:
                if mine_wait:
                    card_hit("C-318", "井下采矿线仅短冷却，保留当前战略目标与预算")
                else:
                    card_hit("C-193", "避险或返表暂扣战术，保留原目标与预算")
                return replace(
                    dec, objective=self.current_objective, objective_source=self.current_objective.source,
                    objective_trigger=fired_trigger, objective_deferred=True,
                )
            self._hold_expansion(self.current_objective.goal_id, tactical, state, now)
            return dec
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
            goal_work_for=dec.goal_work_for,
        )

    def select(self, state: State, recent_failures: list[str]) -> "PlanDecision":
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
            if self.current_objective is not None and not self._seen_failure_str.startswith(
                f"{ReturnToSurface.name}:"
            ):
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

        landmark = self._poll_landmark_version(state, now)
        was_deferred = self._deferred_landmark is not None
        if self._deferred_landmark is not None:
            landmark = self._deferred_landmark if landmark is None else self._deferred_landmark.merge(landmark)

        if died_since_last:
            invalidate_pending_async(self, "respawn")
        elif day_night_flipped and self.scheduler is not None:
            if not self.scheduler.update_pending_meta("objective", revalidate_day_night=True):
                # 战术兜底仍不复用跨昼夜的结果。
                invalidate_pending_async(self, "day_night_changed")

        urgent = p.rules.choose_urgent_survival_or_safe_mode(state) or p.rules._required_surface_return(state)
        if urgent is not None:
            if state.in_safe_mode:
                invalidate_pending_async(self, "safe_mode")
            if died_since_last:
                self._deferred_trigger = "respawn"
            elif day_night_flipped and self._deferred_trigger != "respawn":
                self._deferred_trigger = "day_night_changed"
            self._deferred_landmark = landmark
            p._last_selected_goal_id = None
            return replace(
                urgent, objective=self.current_objective,
                objective_source=self.current_objective.source if self.current_objective else None,
            )

        self.active_expansion_holds(state, now)

        # 轮询前记录 pending（含已完成但未取走的结果），让模型目标先用于本拍。
        if landmark is not None and self.scheduler is not None and self.scheduler.has_pending():
            self._deferred_landmark, landmark = landmark, None
        before_poll = self.current_objective
        fallback_skill_decision = poll_async_scheduler(self, state, now)
        trig_info = self._detect_trigger(
            state, now,
            died_since_last=died_since_last,
            day_night_flipped=day_night_flipped,
            landmark=landmark,
        )
        fired_trigger = None
        if trig_info is None or trig_info[0] in ("initial", "periodic_review", "landmark_opportunity"):
            fired_trigger = self._take_taming_opportunity(state, now)
        if fired_trigger is None and trig_info is not None:
            trigger, old_outcome, f_kind = trig_info
            if landmark is not None:
                self._deferred_landmark = None
            # 本拍已按当前昼夜采纳模型目标，不再立即用规则覆盖它。
            if trigger == "day_night_changed" and self.current_objective is not before_poll:
                fired_trigger = trigger
            elif self._switch_objective(
                state, trigger=trigger, old_outcome=old_outcome, failure_kind=f_kind, now=now,
                landmark=landmark if trigger == "landmark_opportunity" else None, deferred=was_deferred,
            ):
                fired_trigger = trigger

        postponed_shelter: list[PlanDecision] = []
        proactive = p.rules._choose_proactive_dispatch(state, shelter_fallback=postponed_shelter)
        if proactive is not None:
            p._last_selected_goal_id = p.rules._last_selected_goal_id
            return replace(
                proactive, objective=self.current_objective,
                objective_source=self.current_objective.source if self.current_objective else None,
                objective_trigger=fired_trigger,
            )
        shelter_fallback = postponed_shelter[0] if postponed_shelter else None

        # Like the regular dispatch path, probe at most two objectives in one tick.
        for _ in range(2):
            if self.current_objective is None:
                break
            expanded = self._try_expand_current(state, fired_trigger, now)
            if expanded.skill is not None or expanded.objective_deferred:
                return record_shelter_yield(expanded) if shelter_fallback is not None else expanded
            failed_gid, fired_trigger = self.current_objective.goal_id, "no_tactical_skill"
            self._switch_objective(
                state, trigger=fired_trigger, old_outcome="no_skill", now=now, exclude_goals={failed_gid},
                failure_kind="none" if expanded.cooldown_blocked else classify_failure_kind("", expanded.reason),
                failure_detail=expanded.reason,
            )

        base_dec = (p.rules.choose(state) if shelter_fallback is None
                    else p.rules.choose(state, shelter_fallback=shelter_fallback))
        p._last_selected_goal_id = p.rules._last_selected_goal_id
        mine_wait = base_dec.idle_wake_on == MINE_RETRY_WAKE
        if mine_wait and fallback_skill_decision is not None:
            card_hit("C-318", "已有矿道恢复期限，不采纳异步兜底技能")
        explore_waiting = base_dec.idle_wake_on == ROUTINE_EXPLORE_WAKE
        if (
            fallback_skill_decision is not None
            and not base_dec.stop_episode
            and not base_dec.routine_goal_explore_exhausted
            and not base_dec.mine_recovery
            and not mine_wait
            and not (explore_waiting and fallback_skill_decision.skill.name in ("scout_island", "survey_island"))
            and (base_dec.skill is None or base_dec.routine_fallback)
        ):
            return p.rules._gate_surface_dispatch(state, fallback_skill_decision)
        if p.strategy == "llm" and not (
            base_dec.mine_recovery or explore_waiting or mine_wait or base_dec.routine_goal_explore_exhausted
        ):
            dispatch_async_skill_fallback(self, state, recent_failures, base_dec=base_dec)

        return replace(
            base_dec,
            objective=self.current_objective,
            objective_source=self.current_objective.source if self.current_objective else None,
            objective_trigger=fired_trigger,
        )
