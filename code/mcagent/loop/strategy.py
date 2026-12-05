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
from typing import TYPE_CHECKING, Callable, Collection, Mapping, Optional, Sequence

from mcagent.cardhit import card_hit

from ..planner import objective
from ..planner.objective import Objective
from ..planner.scheduler import DecisionScheduler
from ..runtime import State, _inv_fingerprint
from ..skills.base import _COOLDOWN
from ..skills.deep_dark import AVOID_GOAL, DIAMOND_DETOUR_GOALS, GOALS as DEEP_DARK_GOALS, KILL_GOAL
from ..skills.diamond_camp import trial_tunnel_objective_budget_s
from ..skills.night_shelter import is_night_shelter_window
from ..skills.surface_return import ReturnToSurface
from ..skills.world_memo import memo_for
from .context import (
    DEFAULT_MATCH_SECONDS, DecisionContext, ObjectiveRecord, build_decision_context, classify_failure_kind, is_daytime,
)
from .diamond_push import (
    DIAMOND_DEFERRED_GOALS, FULL_DIAMOND_ARMOR, POST_IRON_CORE_GOALS, diamond_armor_is_optional,
    post_iron_core_active, post_iron_core_priority,
    SIDE_TRIP_COOLDOWN_S, diamond_milestone_reached, side_trip_estimate,
)
from .goal_environment import absence_kinds
from .goal_success import (
    MAINLINE_STALL_S, STALLED_SIDE_MAX_BUDGET_S, STALLED_SIDE_MIN_BUDGET_S, STALLED_SIDE_ROTATE_S,
    GoalSuccessLedger, is_side_goal, stalled_side_ready,
)
from .goals import (
    CORE_MAINLINE_GOALS, PORTAL_OBSIDIAN_COUNT,
    GoalSpec, _locality_bonus_multiplier, end_entry_priority, eval_item_expr, goal_landmarks_satisfied,
    has_taming_items, is_goal_achieved, is_prereq_satisfied, normalize_goal_ids, survival_readiness_multiplier,
    portal_frame_supplied,
)
from .mine_cooldown import MINE_RETRY_WAKE, in_mine_retry_location
from .objective_opportunities import immediate_opportunity_ready
from .pick_restore import PICK_RESTORE_PRIORITY, iron_pick_restore_needed
from .routine_explore import ROUTINE_EXPLORE_WAKE
from .shelter_yield import record_shelter_yield
from .strategy_async import (
    SkillFallbackRetry, await_objective_decision,
    dispatch_async_objective, dispatch_async_skill_fallback, invalidate_pending_async, poll_async_scheduler,
)

if TYPE_CHECKING:
    from ..skills.base import Skill
    from .policy import CampaignPlanner, PlanDecision, RulePlanner, _EnvironmentFailure

DEFAULT_STRATEGY_REVIEW_S: float = 600.0
DEFAULT_LANDMARK_COOLDOWN_S: float = 15.0
_EMPTY_OBJECTIVE_RETRY_S = (5.0, 15.0, 30.0)
_STALLED_OBJECTIVE_RETRY_S = (*_EMPTY_OBJECTIVE_RETRY_S, 60.0, 120.0)
_EMPTY_OBJECTIVE_WAKE_DIST = 2.0
_EXPANSION_RETRY_S = 30.0
_POST_IRON_SIDE_RETRY_S = 300.0
_SIDE_TRIP_CORE_REVIEW_S = 5.0
_SIDE_TRIP_MIN_COMMIT_S = 60.0
_SIDE_CORE_MISS_WINDOW_S = 120.0
_SIDE_CORE_MISS_RADIUS = 48.0
_SIDE_TRIP_EXITS = frozenset({"side_trip_timeout", "side_trip_failed", "side_trip_core_resumed", "side_trip_unavailable"})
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
_REPEAT_ENV_BLOCK_LIMIT = 3
_REPEAT_ENV_HOLD_S = 1200.0
# C-1565：这些边界先把失败原因交给模型同步选目标（最多 6 秒），失败才回规则。
_SYNC_OBJECTIVE_TRIGGERS = _SIDE_TRIP_EXITS | {
    "initial", "goal_achieved", "respawn", "day_night_changed", "env_blocked", "no_tactical_skill",
}
_LLM_HOLD_RELEASE_TRIGGERS = frozenset({"goal_achieved", "respawn"})
_LLM_HOLD_ASK_TRIGGERS = frozenset({"no_tactical_skill", "day_night_changed"})
_NIGHT_MINE_SURFACE_DEFERRED = "night_mine_surface_deferred"
_LLM_OBJECTIVE_HOLD_S = 180.0
_OBJECTIVE_ASK_LIMIT = 60
_OBJECTIVE_ASK_WINDOW_S = 3600.0
# C-1537：主线停滞判定的目标集合与「失败」结局；支线轮换只在这些主线连败后介入。
_STALL_MAINLINE_GOALS = frozenset({
    FULL_DIAMOND_ARMOR, "shiny_gear", "prep_diamond_pickaxe", "mine_diamond",
    "lava_bucket", "enter_the_nether", "form_obsidian",
})
_STALL_FAIL_OUTCOMES = frozenset({"env_blocked", "max_fails", "budget_exceeded", "no_skill", "timeout"})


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


@dataclass(frozen=True)
class _SideCoreAttempt:
    step: GoalSpec
    skill: Skill
    started_at: float
    scope: tuple[str, int, int]
    previous_failure: _EnvironmentFailure | None


@dataclass(frozen=True)
class _SideCoreMiss:
    at: float
    scope: tuple[str, int, int]
    pos: tuple[float, float]
    predicate: str
    wake_on: str
    stock: tuple[tuple[str, int], ...]


def _material_count(state: State, expr: str) -> int:
    _, count, needed, _ = eval_item_expr(state, expr)
    return min(count, needed)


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
        self._side_trip_fails: dict[str, int] = {}
        self._side_trip_failed_once: dict[str, int] = {}
        self._side_env_fails: dict[str, tuple[str, int]] = {}
        self.side_trip_timeouts: set[str] = set()
        self._last_side_core_check = float("-inf")
        self._side_core_attempt: _SideCoreAttempt | None = None
        self._side_core_misses: dict[str, deque[_SideCoreMiss]] = {}
        self._side_core_miss_steps: set[str] = set()
        self._night_surface_deferred_goals: dict[str, tuple[tuple[str, int], object, float]] = {}
        self._last_post_diamond = False
        self._expansion_inventory: Optional[dict] = None
        self._expansion_counts: Optional[dict[str, int]] = None
        self.recent_objectives: deque[ObjectiveRecord] = deque(maxlen=10)
        self._consecutive_goal_fails: dict[str, int] = {}
        self._last_failure_kind, self._last_failure_detail = {}, {}
        # C-1537：目标退出时记一次「选中/拿到」，主线久滞时按它折算 ROI 并轮换支线。
        self.goal_success = GoalSuccessLedger()
        self._objective_gained = False
        self._last_score_gain_at = self.clock()
        self._stalled_side_picked: dict[str, float] = {}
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
        # C-1565：模型目标粘性、环境阻塞计数与每小时调用额度。
        self._llm_hold_until = float("-inf")
        self._llm_hold_goal: Optional[str] = None
        self._llm_env_block_streak = 0
        self._objective_ask_log: deque[float] = deque()
        if self.scheduler is not None:
            planner.rules._on_goal_unavailable = self._on_goal_unavailable

    def enable_background_skill_choice(self) -> None:
        if self.scheduler is None:
            self.scheduler = DecisionScheduler(lambda _s: None, require_iron=False, clock=self.clock)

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

    def objective_ask_allowed(self, state: State, now: float, *, ignore_interval: bool = False) -> bool:
        """C-1565：每小时最多 60 次目标调用，且两次调用间隔不小于 model_min_interval_s。"""
        log = self._objective_ask_log
        while log and now - log[0] >= _OBJECTIVE_ASK_WINDOW_S:
            log.popleft()
        if len(log) >= _OBJECTIVE_ASK_LIMIT:
            card_hit("C-1565", f"目标模型调用达到每小时 {_OBJECTIVE_ASK_LIMIT} 次上限，改回规则")
            return False
        if not ignore_interval and log and now - log[-1] < max(0.0, float(state.config.model_min_interval_s)):
            return False
        return True

    def note_objective_ask(self, now: float) -> None:
        self._objective_ask_log.append(float(now))

    def llm_objective_held(self, state: State, now: float) -> bool:
        """C-1565：模型选定的目标至少保持 3 分钟，规则不得替换。"""
        obj = self.current_objective
        if obj is None or obj.source != "llm" or self._llm_hold_goal != obj.goal_id:
            return False
        if now >= self._llm_hold_until:
            return False
        spec = self.planner.rules.ledger_map.get(obj.goal_id)
        return not (spec is not None and is_goal_achieved(spec, state, self.planner.rules.completed_advancements))

    def release_llm_hold(self) -> None:
        self._llm_hold_until = float("-inf")
        self._llm_hold_goal = None
        self._llm_env_block_streak = 0

    def apply_objective(self, obj: Optional[Objective], *, now: Optional[float] = None) -> None:
        self.current_objective = obj
        self._reset_objective_tracking()
        if obj is not None:
            self._reset_empty_retry()
            decided_at = self.clock() if now is None else float(now)
            self._last_objective_decision_at = decided_at
            if obj.source == "llm":
                self._llm_hold_until = decided_at + _LLM_OBJECTIVE_HOLD_S
                self._llm_hold_goal = obj.goal_id
                self._llm_env_block_streak = 0

    def _reset_objective_tracking(self) -> None:
        self._last_side_core_check = float("-inf")
        self._tracked_objective = self.current_objective
        self._objective_skill_elapsed_s = 0.0
        self._objective_step = None
        self._objective_skill_name = None
        self._objective_gained = False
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

    def remaining_match_s(self, now: float) -> float:
        p = self.planner
        return max(0.0, (p.max_seconds or DEFAULT_MATCH_SECONDS) - max(0.0, now - p._started_mono))

    def side_trip_holds(self, now: float) -> Collection[str]:
        holds = self.planner.rules._side_trip_holds
        if not holds:
            return holds.keys()
        for gid in [gid for gid, until in holds.items() if now >= until]:
            del holds[gid]
            self._empty_retry_at = now
        return holds.keys()

    def side_trip_fail_history(self) -> Mapping[str, int]:
        return self._side_trip_failed_once

    def _note_repeated_side_env_fail(self, goal_id: str, state: State, detail: str, now: float) -> bool:
        """同一条支线连续三次同因 env_blocked 就到点冷却，避免每段都重选一次。"""
        from .goals import CORE_MAINLINE_GOALS
        from .side_target_gate import MAINLINE_LANDMARK_GOALS

        spec = self.planner.rules.ledger_map.get(goal_id)
        if (spec is None or not spec.requires_landmarks or goal_id in CORE_MAINLINE_GOALS
                or goal_id in MAINLINE_LANDMARK_GOALS or state.world_scope()[0] != "overworld"):
            return False
        block = self.planner.rules.blocked_targets(state, goal_id, refresh=False).get(goal_id)
        reason = str(getattr(block, "missing_predicate", "") or "")
        if not reason:
            text = " ".join(str(detail or "").split()).split(":", 1)[-1].strip()
            reason = "".join("#" if ch.isdigit() or ch == "." else ch for ch in text)[:80]
        if not reason:
            return False
        previous = self._side_env_fails.get(goal_id)
        count = previous[1] + 1 if previous is not None and previous[0] == reason else 1
        self._side_env_fails[goal_id] = (reason, count)
        if count < _REPEAT_ENV_BLOCK_LIMIT:
            return False
        del self._side_env_fails[goal_id]
        self.planner.rules._side_trip_holds[goal_id] = now + _REPEAT_ENV_HOLD_S
        self._empty_retry_at = now
        card_hit("C-1530", f"{goal_id} 连续 {count} 次同因环境失败（{reason}），冷却 20 分钟换支线")
        return True

    def _side_trip(self) -> Optional[Objective]:
        obj = self.current_objective
        return obj if obj is not None and obj.side_trip_core_floor is not None else None

    def records_side_attempt(self, skill_name: str) -> bool:
        return self._side_trip() is not None and skill_name == self._objective_skill_name

    def _remember_side_core_miss(self, state: State) -> None:
        attempt, self._side_core_attempt = self._side_core_attempt, None
        if attempt is None:
            return
        step_id = attempt.step.id
        self._side_core_miss_steps.discard(step_id)
        block = self.planner.rules._environment_blocks.get(attempt.skill.attempted_scope)
        if (block is None or block.pending_since < attempt.started_at
                or (miss := block.pending) is None or miss is attempt.previous_failure
                or miss.error.wake_on not in ("chunk_moved", "cell_or_inventory_changed") or miss.position is None
                or state.world_scope() != attempt.scope):
            return
        cell, x, z = miss.position
        if cell[0].removeprefix("minecraft:") != attempt.scope[0]:
            return
        history = self._side_core_misses.setdefault(step_id, deque())
        while history and block.pending_since - history[0].at >= _SIDE_CORE_MISS_WINDOW_S:
            history.popleft()
        wake_on = miss.error.wake_on
        stock = miss.inventory_baseline
        if wake_on == "chunk_moved" and not state.inventory_dirty and state.inventory is not None:
            spec = attempt.step.for_state(state)
            expressions = (*spec.prereq_items, *spec.done_items, *spec.held_items,
                           *(expr for expr, _, _ in spec.gather_fallbacks), *absence_kinds(miss.error))
            if miss.error.missing_predicate == "safe_obsidian_source":
                count = attempt.skill.args["count"]
                expressions += (f"obsidian>={count}", "water_bucket", "lava_bucket",
                                "bucket|water_bucket|lava_bucket>=2")
            # Virtual predicates may change just by walking into range of a workstation.
            stock = tuple((expr, _material_count(state, expr)) for expr in dict.fromkeys(expressions)
                          if not expr.startswith("@"))
        history.append(_SideCoreMiss(block.pending_since, attempt.scope, (x, z),
                                     miss.error.missing_predicate, wake_on, stock))
        self._side_core_miss_steps.add(step_id)

    def _side_core_commitment_holds(self, step_id: str | None, trip: Objective, state: State, now: float) -> bool:
        if step_id not in self._side_core_miss_steps:
            return False
        history = self._side_core_misses[step_id]
        latest = history[-1]
        if now - latest.at >= _SIDE_CORE_MISS_WINDOW_S or state.world_scope() != latest.scope:
            return False
        committing = now - trip.started_at < _SIDE_TRIP_MIN_COMMIT_S
        if latest.wake_on == "cell_or_inventory_changed":
            # Movement can clear the block, but only a verified gain for this predicate
            # can cut the commitment short. The regional repeat hold is for chunk wakes.
            if committing and (state.inventory_dirty or not any(
                state.count(item) > before for item, before in latest.stock
            )):
                card_hit("C-1192", f"支线承诺期内未新增 {latest.predicate} 相关物资，不因换位抢断")
                return True
            return False
        _, pos = self._retry_location(state)
        repeated = (pos is not None
                    and math.hypot(pos[0] - latest.pos[0], pos[2] - latest.pos[1]) <= _SIDE_CORE_MISS_RADIUS
                    and any(
                        now - miss.at < _SIDE_CORE_MISS_WINDOW_S
                        and miss.wake_on == latest.wake_on and miss.scope == latest.scope
                        and miss.predicate == latest.predicate
                        and math.dist(miss.pos, latest.pos) <= _SIDE_CORE_MISS_RADIUS
                        for miss in reversed(history) if miss is not latest
                    ))
        if not committing and not repeated:
            return False
        gained = not state.inventory_dirty and any(
            _material_count(state, expr) > before for expr, before in latest.stock
        )
        if committing and not gained:
            card_hit("C-1145", "支线保护期内忽略仅由跨区块触发的核心目标恢复")
            return True
        if repeated and (committing or not gained):
            card_hit("C-1145", "同区核心重复缺环境，等待支线保护期结束且关键库存实增")
            return True
        return False

    def _side_trip_status(self, state: State, now: float, *, in_skill: bool = False) -> Optional[str]:
        if (trip := self._side_trip()) is None:
            return None
        if self._side_trip_fails.get(trip.goal_id, 0) >= 2:
            return "side_trip_failed"
        if now >= trip.started_at + trip.budget_s:
            return "side_trip_timeout"
        if in_skill and now - self._last_side_core_check < _SIDE_TRIP_CORE_REVIEW_S:
            return None
        # Reuse the latest mainline comparison until the next action-boundary refresh.
        self._last_side_core_check = now
        rules = self.planner.rules
        for gid in rules.refresh_environment_blocks(state):
            self._consecutive_goal_fails[gid] = 0
        spec = rules.ledger_map[trip.goal_id]
        memo = memo_for(state)
        chain = objective._remaining_chain(spec, state, rules.ledger_map, rules.completed_advancements, memo)
        estimate = side_trip_estimate(
            spec, chain, state, state.st, memo, telemetry=rules.telemetry,
            failed=trip.goal_id in self._side_trip_failed_once or rules.ep_goal_fails.get(trip.goal_id, 0),
            timed_out=trip.goal_id in self.side_trip_timeouts,
        )
        if isinstance(estimate, str):
            return "side_trip_unavailable"
        scope = state.world_scope()
        is_day_val = state.st.get("is_day")
        for gid, (d_scope, d_day, until) in tuple(self._night_surface_deferred_goals.items()):
            if now >= until or d_scope != scope or d_day != is_day_val:
                del self._night_surface_deferred_goals[gid]
        # Keep the winner's tactical step ID while preserving objective.current_core_roi's ordering.
        core = max(
            (candidate for candidate in self._rule_candidates(state, now, (), core_only=True)
             if candidate.core_step_roi is not None and not candidate.env_retry
             and candidate.goal_id not in self._night_surface_deferred_goals),
            key=lambda candidate: (candidate.progression_priority or post_iron_core_priority(candidate.goal_id),
                                   candidate.core_step_roi),
            default=None,
        )
        if (core is not None and core.core_step_roi > max(trip.side_trip_core_floor, estimate[0] if estimate else 0.0)
                and not self._side_core_commitment_holds(core.step_id, trip, state, now)):
            return "side_trip_core_resumed"
        return None

    def side_trip_interrupt(self, state: State, decision: PlanDecision) -> Optional[str]:
        trip = self._side_trip()
        if (trip is not None and decision.objective is trip and decision.skill is not None
                and self.records_side_attempt(decision.skill.name)):
            return self._side_trip_status(state, self.clock(), in_skill=True)
        return None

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
            self._objective_gained = True
            self._note_score_gain()

    def _note_score_gain(self) -> None:
        """记录最近一次涨分时刻；支线轮换名单随涨分清空。"""
        self._last_score_gain_at = self.clock()
        self._stalled_side_picked.clear()

    def _mainline_failure_streak(self) -> bool:
        """最近 3 次主线退出都失败，或当前主线已连续 3 次战术失败。"""
        recent = [record for record in self.recent_objectives if record.goal_id in _STALL_MAINLINE_GOALS][-3:]
        if len(recent) >= 3 and all(record.outcome in _STALL_FAIL_OUTCOMES for record in recent):
            return True
        obj = self.current_objective
        if obj is None or obj.goal_id not in _STALL_MAINLINE_GOALS:
            return False
        return max(
            self._consecutive_goal_fails.get(obj.goal_id, 0),
            self.planner.rules.ep_goal_fails.get(obj.goal_id, 0),
        ) >= 3

    def mainline_stall_active(self, state: State, now: float) -> bool:
        """白天、45 分钟没涨分且主线连败：战略层改选顺手支线。"""
        if self.planner.target_goal or self._side_trip() is not None:
            return False
        obj = self.current_objective
        if obj is not None and obj.goal_id in self._stalled_side_picked:
            return False  # 本轮轮换的支线还没做完，不再被地标/周期复核打断。
        if is_daytime(state) is not True:
            return False
        if now - self._last_score_gain_at < MAINLINE_STALL_S:
            return False
        return self._mainline_failure_streak()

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

    def _nether_portal_sticky(self, state: State) -> bool:
        """A buildable frame plus an igniter pins the strategic menu to the portal.

        Side trips used to win the menu while the bot carried a ready frame; after the
        first interrupted build it wandered into wax/trials/axolotl and never came back.
        Safety preemption stays outside this method.
        """
        rules = self.planner.rules
        spec = rules.ledger_map.get("enter_the_nether")
        if spec is None or self.planner.target_goal:
            return False
        if not str(state.st.get("dimension") or "overworld").endswith("overworld"):
            return False
        if (not portal_frame_supplied(state)
                or is_goal_achieved(spec, state, rules.completed_advancements)):
            return False
        if rules.breakout is not None and rules.breakout.goal_hold_remaining(spec.id, self.clock()) > 0:
            card_hit("C-1578", "下界门因回环挂起，不再锁住战略候选")
            return False
        return True

    @staticmethod
    def _portal_objective_candidates(
        candidates: Sequence[objective.ObjectiveCandidate],
    ) -> list[objective.ObjectiveCandidate]:
        nether = next((c for c in candidates if c.goal_id == "enter_the_nether"), None)
        if nether is None or not nether.prereqs_met:
            # C-1553: wait for the portal recheck rather than dispatching side trips.
            card_hit("C-1553", "黑曜石与点火物已齐：下界门暂挂，等复核而不改派支线")
            return []
        kept = [c for c in candidates if c.goal_id == "enter_the_nether" or c.sleep_now
                or c.progression_priority == PICK_RESTORE_PRIORITY]
        card_hit("C-1553", f"黑曜石与点火物已齐：锁住下界门，只保留 {len(kept)} 个候选")
        return kept

    def _first_iron_exclusions(self, state: State) -> set[str]:
        excluded = self.planner.rules.first_iron_exclusions(state)
        if "tame_an_animal" in excluded and self._taming_opportunity_ready(state):
            excluded.remove("tame_an_animal")
        return excluded

    def _held_goal_ids(self, now: float) -> set[str]:
        """同因回环挂起的目标在战略菜单里不可见，等待期满后才允许重新入选。"""
        breakout = self.planner.rules.breakout
        return set(breakout.held_goals(now)) if breakout is not None else set()

    def _rule_candidates(self, state: State, now: float, exclude_goals: Collection[str], *, core_only=False,
                         focus_goals=None):
        p = self.planner
        rules = p.rules
        excluded = (set(exclude_goals) | self.active_expansion_holds(state, now)
                    | self._first_iron_exclusions(state) | self._held_goal_ids(now))
        return objective.collect_objective_candidates(
            state, ledger=rules.ledger, registry=p.registry, min_verified=p.min_verified,
            include_stages=rules.include_stages, focus_goals=p.target_goal if focus_goals is None else focus_goals,
            completed_advs=rules.completed_advancements,
            ep_goal_fails=rules.ep_goal_fails, ep_goal_elapsed=rules.ep_goal_elapsed, telemetry=rules.telemetry,
            environment_blocks=rules._environment_blocks, reservation_book=p.reservations,
            hub_suspensions=rules._hub_suspensions, abandoned_goals=rules._abandoned_goals | self.side_trip_holds(now),
            exclude_goals=excluded,
            remaining_match_s=self.remaining_match_s(now), side_trip_fails=self.side_trip_fail_history(),
            side_trip_timeouts=self.side_trip_timeouts,
            core_only=core_only, goal_success=self.goal_success.rates(rules.telemetry),
        )[0]

    def rule_objective(
        self, state: State, *, exclude_goals: Collection[str] = (), now: Optional[float] = None,
        prefer_near_term: bool = False, direct_goal: Optional[str] = None, prefer_core: bool = False,
        underground_only: bool = False,
    ) -> Optional[Objective]:
        """独立比较可展开的根目标，避免共用首个战术步的短链被长链挤掉。"""
        p = self.planner
        rules = p.rules
        t_now = self.clock() if now is None else float(now)
        for gid in rules.refresh_environment_blocks(state):
            self._consecutive_goal_fails[gid] = 0
        focus = None
        if direct_goal is not None:
            if not any(g.id == direct_goal for g in rules.active_goals):
                return None
            if direct_goal in objective.campaign_tier_exclusions(state, rules.ledger_map, rules.completed_advancements):
                # Probe only the live opportunity across the campaign tier gate.
                focus = direct_goal
        candidates = self._rule_candidates(state, t_now, exclude_goals, focus_goals=focus)
        if prefer_core and (core := [c for c in candidates if c.core_step_roi is not None and not c.env_retry]):
            candidates = core
        if not candidates:
            return None
        if direct_goal is None and self._nether_portal_sticky(state):
            candidates = self._portal_objective_candidates(candidates)
            if not candidates:
                return None

        focused = set(normalize_goal_ids(p.target_goal))
        memo = memo_for(state)
        bootstrap = not self.is_iron_complete(state)
        core_active = not focused and post_iron_core_active(state, rules.completed_advancements)
        stalled = direct_goal is None and not prefer_core and self.mainline_stall_active(state, t_now)
        stalled_side: dict[str, bool] = {}
        if stalled:
            status = state.snapshot()
            for candidate in candidates:
                if (candidate.score <= 0 or not candidate.prereqs_met or candidate.env_retry
                        or not (candidate.side_trip or is_side_goal(candidate.goal_id))):
                    continue
                if t_now - self._stalled_side_picked.get(candidate.goal_id, float("-inf")) < STALLED_SIDE_ROTATE_S:
                    continue
                spec = rules.ledger_map.get(candidate.goal_id)
                if spec is None:
                    continue
                try:
                    ready = stalled_side_ready(spec, state, status, memo, registry=p.registry)
                except Exception:  # One skill's best-effort gate must not break the menu.
                    ready = False
                if ready:
                    stalled_side[candidate.goal_id] = True

        def rank_key(c: objective.ObjectiveCandidate) -> tuple:
            side_rank = 1 if c.goal_id in stalled_side else 0
            if c.side_trip and c.score > 0:
                return side_rank, not c.env_retry, False, False, False, True, 0, False, c.marginal_roi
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
            prio = c.progression_priority or (post_iron_core_priority(root.id) if core_active else 0)
            if (core_active and root.id == "lava_bucket"
                    and state.world_scope()[0] == "overworld"
                    and state.count("obsidian") < PORTAL_OBSIDIAN_COUNT
                    and not memo.has_active_portal(dimension="overworld")):
                prio = max(prio, post_iron_core_priority("enter_the_nether"))
            return (
                side_rank,
                not c.env_retry,
                is_focused,
                c.sleep_now,
                c.progression_priority == PICK_RESTORE_PRIORITY,
                False,
                prio,
                prefer_near_term and c.score > 0 and len(c.missing_prereqs) <= 1,
                (c.marginal_roi or 0.0) * mult,
            )

        if underground_only:
            # Probe in rank order; a merely eligible objective can still have no local tactical step.
            for best in sorted(candidates, key=rank_key, reverse=True):
                skill, _ = rules.for_objective(best.goal_id).expand_objective_skill(state)
                if skill is not None and rules._night_hold_local_step(state, skill, best.goal_id):
                    break
            else:
                return None
        elif direct_goal is None:
            best = max(candidates, key=rank_key)
        else:
            best = next((c for c in candidates if c.goal_id == direct_goal and c.prereqs_met), None)
            if best is None or any(c.sleep_now or c.progression_priority == PICK_RESTORE_PRIORITY for c in candidates):
                return None
            skill, _ = rules.for_objective(direct_goal).expand_objective_skill(state)
            if skill is None or skill.name != rules.ledger_map[direct_goal].skill:
                return None
        if best.side_trip:
            from .side_goal_prep import PREPARABLE_SIDE_GOALS

            if best.goal_id in PREPARABLE_SIDE_GOALS and not rules.ledger_map[best.goal_id].requires_landmarks:
                card_hit("C-1254", f"钻后按本地备料和操作性价比选择 {best.goal_id}")
            else:
                card_hit("C-1082", f"规则按记忆地标收益选择 {best.goal_id}，限时 {best.default_budget_s:g} 秒")
        budget_s = (best.default_budget_s if best.side_trip
                    else max(best.default_budget_s, min(600.0, best.est_remaining_cost_s * 1.4)))
        tunnel_budget = trial_tunnel_objective_budget_s(state, memo, best.goal_id)
        if tunnel_budget > budget_s:
            card_hit("C-1533", f"{best.goal_id} 改从矿道/营地修隧道，预算 {budget_s:g}s 放宽到 {tunnel_budget:g}s")
            budget_s = tunnel_budget
        if best.goal_id in stalled_side:
            budget_s = min(max(budget_s, STALLED_SIDE_MIN_BUDGET_S), STALLED_SIDE_MAX_BUDGET_S)
            self._stalled_side_picked[best.goal_id] = t_now
            card_hit("C-1537", f"主线 {MAINLINE_STALL_S / 60:.0f} 分钟没涨分且最近连败，轮支线 {best.goal_id}，限 {budget_s:g}s")
        stat = self.goal_success.stat(best.goal_id, rules.telemetry)
        rate_note = (f"成功率{best.success_rate:.2f}({stat.gained}/{stat.selected})" if stat.selected
                     else f"成功率{best.success_rate:.2f}(无历史)")
        if best.goal_id in stalled_side:
            rate_note += "，主线久滞轮支线"
        return Objective(
            goal_id=best.goal_id, budget_s=budget_s, source="rule", started_at=t_now,
            side_trip_core_floor=best.side_trip_core_floor if best.side_trip else None,
            why=f"规则贴现 ROI={(best.marginal_roi or 0.0):.4f}（预计剩余{best.est_remaining_cost_s:.0f}s，{rate_note}）",
        )

    def drop_held_objective(self, state: State, *, now: Optional[float] = None) -> bool:
        """同因回环挂起的当前目标不能占着战略位：清掉并改选未挂起目标。"""
        obj, breakout = self.current_objective, self.planner.rules.breakout
        if obj is None or breakout is None:
            return False
        t_now = self.clock() if now is None else float(now)
        if obj.goal_id not in breakout.held_goals(t_now):
            return False
        card_hit("C-1534", f"同因回环目标 {obj.goal_id} 暂挂起，战略层改选未挂起目标")
        self._switch_objective(state, trigger="goal_held", old_outcome="held", failure_kind="none", now=t_now)
        return True

    def reselect_held_loop(self, state: State, held: set[str], *, now: float) -> Optional["PlanDecision"]:
        self._switch_objective(state, trigger="goal_held", old_outcome="held", failure_kind="none",
                               exclude_goals=held, now=now)
        if self.current_objective is not None:
            return self._try_expand_current(state, "goal_held", now)
        return None

    def _take_taming_opportunity(self, state: State, now: float) -> Optional[str]:
        if (self.planner.target_goal or state.inventory_dirty
                or self._nether_portal_sticky(state) or self.llm_objective_held(state, now)):
            # C-1553: a carried frame outranks a roadside taming side trip too.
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

    def _take_deep_dark_opportunity(self, state: State, now: float) -> Optional[str]:
        previous = self.current_objective
        if (self.planner.target_goal or (previous is not None and (
                    previous.goal_id in DEEP_DARK_GOALS or state.deep_dark_mining_goal not in DIAMOND_DETOUR_GOALS))
                or self._nether_portal_sticky(state)):
            return None
        advs = self.planner.rules.completed_advancements
        goal = KILL_GOAL if "minecraft:adventure/avoid_vibration" in advs else AVOID_GOAL
        if (f"minecraft:adventure/{goal}" in advs
                or not immediate_opportunity_ready(goal, state, state.st, memo_for(state), completed_advs=advs)
                or (candidate := self.rule_objective(state, now=now, direct_goal=goal)) is None):
            return None
        if previous is not None:
            self.record_objective_history(previous, outcome="switched", failure_kind="none", now=now)
        trigger = "diamond_deep_dark_opportunity"
        state.deep_dark_mining_goal = state.deep_dark_mining_goal or "mine_diamond"
        self.release_llm_hold()
        invalidate_pending_async(self, trigger)
        self.apply_objective(candidate, now=now)
        self.emit_objective_telemetry(trigger=trigger, source="rule", obj=candidate, ms=0.0, adopted=True,
                                      replaced_goal_id=previous.goal_id if previous is not None else None)
        return trigger

    def build_context(
        self, state: State, *, current_objective: Optional[Objective] = None,
        current_objective_elapsed_s: Optional[float] = None, now: Optional[float] = None,
        exclude_goals: Collection[str] = (), failure_hint: str = "",
    ) -> DecisionContext:
        p = self.planner
        t_now = self.clock() if now is None else float(now)
        obj = self.current_objective if current_objective is None else current_objective
        obj_elapsed = self.current_objective_elapsed(t_now) if current_objective_elapsed_s is None else float(current_objective_elapsed_s)
        ctx = build_decision_context(
            state, ledger=p.rules.ledger, registry=p.registry, min_verified=p.min_verified,
            include_stages=p.rules.include_stages, focus_goals=p.target_goal,
            completed_advs=p.rules.completed_advancements, ep_goal_fails=p.rules.ep_goal_fails,
            ep_goal_elapsed=p.rules.ep_goal_elapsed, telemetry=p.rules.telemetry,
            environment_blocks=p.rules._environment_blocks, current_objective=obj,
            current_objective_elapsed_s=obj_elapsed, recent_objectives=tuple(self.recent_objectives),
            elapsed_match_s=max(0.0, t_now - p._started_mono), max_match_seconds=p.max_seconds,
            side_trip_fails=self.side_trip_fail_history(),
            side_trip_timeouts=self.side_trip_timeouts,
            subgoal_predicates=p.subgoal_provider(state) if p.subgoal_provider is not None else None,
            reservations=p.reserve_provider(state) if p.reserve_provider is not None else None,
            reservation_book=p.reservations,
            hub_suspensions=p.rules._hub_suspensions,
            abandoned_goals=p.rules._abandoned_goals | self.side_trip_holds(t_now),
            exclude_goals=(set(exclude_goals) | self.active_expansion_holds(state, t_now)
                           | self._first_iron_exclusions(state) | self._held_goal_ids(t_now)),
            goal_success=self.goal_success.rates(p.rules.telemetry),
            goal_failures=self._last_failure_detail,
            extra_fields={"当前目标最近失败": failure_hint} if failure_hint else None,
        )
        if ctx.eligible_goals and self._nether_portal_sticky(state):
            # The synchronous model path must honor the same carried-frame gate as rules.
            ctx = replace(ctx, eligible_goals=tuple(self._portal_objective_candidates(ctx.eligible_goals)))
        return ctx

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
        gained = outcome == "achieved" or self._objective_gained
        self.goal_success.record_outcome(obj.goal_id, gained=gained)
        if gained:
            self._note_score_gain()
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
        if self._side_trip() is not None:
            if for_objective:
                if ok:
                    self._side_trip_fails.pop(gid, None)
                else:
                    self._side_trip_failed_once[gid] = 1
                    self._side_trip_fails[gid] = self._side_trip_fails.get(gid, 0) + 1
            return

        if skill_name in _NON_OBJECTIVE_BUDGET_SKILLS and not for_objective:
            return
        if ok:
            self._side_env_fails.pop(gid, None)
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
            if trig != "day_night_changed" or self._side_trip() is None:
                return trig, ("respawn" if trig == "respawn" else "switched"), ("combat_or_death" if trig == "respawn" else "none")
        if died_since_last:
            return "respawn", "respawn", "combat_or_death"
        if day_night_flipped and self._side_trip() is None:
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
        if (spec.id in DEEP_DARK_GOALS and state.deep_dark_mining_goal is not None
                and not immediate_opportunity_ready(
                    spec.id, state, state.st, memo_for(state), completed_advs=p.rules.completed_advancements,
                )):
            return "diamond_detour_unavailable", "switched", "none"
        if self._side_trip() is not None:
            trip_status = self._side_trip_status(state, now)
            if trip_status == "side_trip_timeout":
                return trip_status, "budget_exceeded", "timeout"
            if trip_status == "side_trip_failed":
                return trip_status, "max_fails", self._last_failure_kind.get(spec.id, "other_replan")
            if trip_status == "side_trip_core_resumed":
                return trip_status, "switched", "none"
            if trip_status == "side_trip_unavailable":
                return trip_status, "env_blocked", "env_blocked"
            if p.rules.blocked_targets(state, spec.id, refresh=False):
                return "env_blocked", "env_blocked", "env_blocked"
            return None  # Landmark/periodic reviews must not restart the trip or extend its cap.
        if spec.id in self._first_iron_exclusions(state):
            card_hit("C-372", f"首镐主轴可推进，切换已持有的支线目标 {spec.id}")
            return "first_iron_rush", "switched", "none"
        if spec.id in p.rules._abandoned_goals or spec.id in p.rules._hub_suspensions:
            return "goal_abandoned", "max_fails", self._last_failure_kind.get(spec.id, "other_replan")
        if p.rules.blocked_targets(state, spec.id, refresh=False):
            return "env_blocked", "env_blocked", "env_blocked"
        if (spec.id == FULL_DIAMOND_ARMOR and not p.target_goal
                and diamond_armor_is_optional(state, p.rules.completed_advancements)):
            card_hit("C-1021", "结束战略全套钻甲，改由战术兜底处理")
            return "post_diamond_preparation", "switched", "none"
        if (spec.id == FULL_DIAMOND_ARMOR and not p.target_goal
                and diamond_milestone_reached(state, p.rules.completed_advancements)
                and (next_objective := self.rule_objective(state, now=now)) is not None
                and p.rules.ledger_map[next_objective.goal_id].score > 0):
            card_hit("C-943", f"中断兜底全套钻甲，转向正分目标 {next_objective.goal_id}")
            return "scoring_goal_available", "switched", "none"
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
        if (not p.target_goal and spec.id in POST_IRON_CORE_GOALS
                and diamond_milestone_reached(state, p.rules.completed_advancements)
                and now - self._last_side_core_check >= _SIDE_TRIP_CORE_REVIEW_S):
            self._last_side_core_check = now
            wall_now = time.time()
            if landmark is not None or any(
                _COOLDOWN.get(key, 0.0) > wall_now
                for gid in dict.fromkeys((spec.id, step.id if step is not None else spec.id))
                for key in p.rules._goal_cooldown_keys(gid, state)
            ):
                next_objective = self.rule_objective(state, now=now)
                if next_objective is not None and next_objective.side_trip_core_floor is not None:
                    return "side_trip_available", "switched", "none"
        if landmark is not None:
            portal_goal = p.rules.ledger_map.get("enter_the_end")
            if (spec.id in CORE_MAINLINE_GOALS and in_mine_retry_location(state) and not p.target_goal
                    and portal_goal in p.rules.active_goals
                    and end_entry_priority(state, memo_for(state))
                    and not is_goal_achieved(portal_goal, state, p.rules.completed_advancements)
                    and self.rule_objective(state, now=now, direct_goal="enter_the_end") is not None):
                card_hit("C-1078", "矿道内新地标机会可直接进末地，不推迟到返表")
                return "landmark_opportunity", "switched", "none"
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
        night_surface_deferred = trigger == _NIGHT_MINE_SURFACE_DEFERRED
        prev_obj, prev_elapsed = self.current_objective, self.current_objective_elapsed(now)
        replaced_gid = prev_obj.goal_id if prev_obj is not None else None
        if night_surface_deferred and replaced_gid is not None:
            self._night_surface_deferred_goals[replaced_gid] = (
                state.world_scope(), state.st.get("is_day"), now + 60.0,
            )
        leaving_trip = self._side_trip() is not None
        leaving_deep_dark = replaced_gid in DEEP_DARK_GOALS and state.deep_dark_mining_goal is not None
        prefer_core = leaving_trip and (trigger in _SIDE_TRIP_EXITS or trigger == "goal_achieved")
        held = self.active_expansion_holds(state, now)
        excluded = set(exclude_goals) | held | self._held_goal_ids(now)
        if leaving_deep_dark:
            excluded.add(replaced_gid)
            self.release_llm_hold()
        if landmark is not None:
            fresh_llm = (
                deferred and prev_obj is not None and prev_obj.source == "llm"
                and now - prev_obj.started_at < max(5.0, self.landmark_cooldown_s)
            )
            rule_obj = None if fresh_llm else self.rule_objective(state, exclude_goals=excluded, now=now)
            unchanged = rule_obj is None or rule_obj.goal_id == replaced_gid
            # C-1565：模型目标粘性期内，新地标机会交给模型复核，不让规则直接替换。
            llm_hold = self.llm_objective_held(state, now)
            review = (fresh_llm or (landmark.observed and (unchanged or llm_hold))
                      or (landmark.unlocked and llm_hold))
            if review:
                # Do not restart the budget or the tactical plan to review a new alternative.
                if landmark.unlocked and dispatch_async_objective(
                    self, state, trigger=trigger, prev_objective=prev_obj, prev_elapsed_s=prev_elapsed,
                    now=now, landmark_goals=frozenset() if llm_hold else landmark.unlocked,
                    exclude_goals=excluded,
                ):
                    self._last_landmark_trigger_at = now
                return False

        if prev_obj is not None and not night_surface_deferred:
            if trigger == "goal_achieved" and self.scheduler is not None:
                self._note_goal_change(prev_obj.goal_id, "已达成")
            detail = self._last_failure_detail.get(prev_obj.goal_id, "") if failure_kind != "none" else ""
            if failure_detail is not None:
                detail = failure_detail
            self.record_objective_history(prev_obj, outcome=old_outcome, failure_kind=failure_kind, now=now, detail=detail)
            spec = p.rules.ledger_map.get(prev_obj.goal_id)
            if (old_outcome == "env_blocked" and spec is not None
                    and self._note_repeated_side_env_fail(spec.id, state, detail, now)):
                excluded.add(spec.id)
            if trigger in ("side_trip_timeout", "side_trip_failed"):
                if trigger == "side_trip_timeout":
                    self.side_trip_timeouts.add(replaced_gid)
                    card_hit("C-1082", f"{replaced_gid} 超时：本局后续支线收益按四分之一计算")
                p.rules._side_trip_holds[replaced_gid] = now + SIDE_TRIP_COOLDOWN_S
                self._side_trip_fails.pop(replaced_gid, None)
                excluded.add(replaced_gid)
                card_hit("C-1082", f"{replaced_gid} {trigger}，冷却 30 分钟")
            elif trigger == "side_trip_core_resumed":
                self._side_trip_fails.pop(replaced_gid, None)
                excluded.add(replaced_gid)
                card_hit("C-1082", f"{replaced_gid} 收工，恢复更高收益的主线一步")
            elif trigger == "side_trip_unavailable":
                excluded.add(replaced_gid)
                card_hit("C-1082", f"{replaced_gid} 地标路线或前置已不可用，交回主线选择")
            elif trigger in ("max_fails_reached", "goal_abandoned") and spec is not None:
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

        # C-1565：模型目标粘性。规则不能在这 3 分钟内把它换掉；只有达成、连续两次环境阻塞、
        # 死亡重生或安全抢占（安全分支在 select 里先返回）才释放。
        # 夜间暂缓纯地表目标不是失败，也不需要再问模型。
        llm_held = not night_surface_deferred and self.llm_objective_held(state, now)
        if llm_held:
            if trigger == "env_blocked":
                self._llm_env_block_streak += 1
                if self._llm_env_block_streak < 2:
                    card_hit("C-1565", f"LLM 目标 {replaced_gid} 粘住：首次环境阻塞不换")
                    return False
                self.release_llm_hold()
                llm_held = False
            elif trigger in _LLM_HOLD_RELEASE_TRIGGERS:
                self.release_llm_hold()
                llm_held = False
            elif trigger not in _LLM_HOLD_ASK_TRIGGERS:
                card_hit("C-1565", f"LLM 目标 {replaced_gid} 粘住，规则不换（trigger={trigger}）")
                return False

        # C-1565：目标级边界先把失败原因交给模型，最多等 6 秒；失败或超时才用规则。
        asked_sync = False
        if not leaving_deep_dark and p.strategy == "llm" and trigger in _SYNC_OBJECTIVE_TRIGGERS:
            asked_sync = True
            ask_failure = (failure_detail if failure_detail is not None
                           else self._last_failure_detail.get(replaced_gid or "", ""))
            adopted = await_objective_decision(
                self, state, trigger=trigger, prev_objective=prev_obj, prev_elapsed_s=prev_elapsed,
                now=now, exclude_goals=excluded, failure_hint=ask_failure,
            )
            if adopted is not None:
                card_hit("C-1565", f"LLM 同步选目标被采纳 {adopted.goal_id}（trigger={trigger}）")
                return True
            if llm_held:
                card_hit("C-1565", f"LLM 未给出新目标，保留 {replaced_gid}")
                return False

        timed_out = trigger == "budget_exceeded"
        if landmark is None:
            rule_obj = None
        if leaving_deep_dark:
            # Finish the ordered pair, then go back to the interrupted mining stage.
            next_goal = KILL_GOAL if replaced_gid == AVOID_GOAL and trigger == "goal_achieved" else None
            resume = state.deep_dark_mining_goal
            for gid in (next_goal, resume):
                if gid is not None and (rule_obj := self.rule_objective(
                    state, exclude_goals=excluded, now=now, direct_goal=gid,
                )) is not None:
                    break
        if landmark is None and rule_obj is None:
            rule_obj = self.rule_objective(
                state, exclude_goals=excluded, now=now, prefer_near_term=timed_out, prefer_core=prefer_core,
                underground_only=night_surface_deferred,
            )
            if rule_obj is None and excluded and timed_out and replaced_gid in CORE_MAINLINE_GOALS:
                rule_obj = self.rule_objective(state, now=now, prefer_near_term=True)
                if rule_obj is not None:
                    excluded.clear()
                    card_hit("C-396", f"{replaced_gid} 核心主线超时且无替代目标，允许重选")
        if rule_obj is None and night_surface_deferred:
            return False  # Keep the objective and its budget when there is no replacement.
        if rule_obj is None:
            reopened = p.rules.recover_exhausted_goals(
                state, now=now,
                exclude_goals=(excluded | self._side_recovery_holds(state, now) | self.side_trip_holds(now)
                               | self._first_iron_exclusions(state)),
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
        if leaving_deep_dark or self._side_trip() is not None or leaving_trip:
            invalidate_pending_async(self, "landmark_side_trip")
        elif p.strategy == "llm" and not (asked_sync or night_surface_deferred):
            dispatch_async_objective(
                self, state, trigger=trigger, prev_objective=prev_obj, prev_elapsed_s=prev_elapsed,
                now=now, exclude_goals=excluded,
            )
        return True

    def _try_expand_current(self, state: State, fired_trigger: Optional[str], now: float) -> "PlanDecision":
        from .policy import PlanDecision

        assert self.current_objective is not None
        tactical = self.planner.rules.for_objective(self.current_objective.goal_id)
        side_trip = self._side_trip() is not None
        dec = tactical.choose_for_objective(state, side_trip=True) if side_trip else tactical.choose_for_objective(state)
        if dec.mine_recovery or (side_trip and dec.skill is not None and dec.objective_deferred):
            return replace(dec, objective=self.current_objective, objective_source=self.current_objective.source,
                           objective_trigger=fired_trigger)
        if dec.skill is None:
            if side_trip and dec.cooldown_blocked:
                return replace(dec, objective=self.current_objective, objective_source=self.current_objective.source,
                               objective_trigger=fired_trigger, objective_deferred=True)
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
                if self._last_post_diamond and self.current_objective.goal_id in POST_IRON_CORE_GOALS:
                    block = self.planner.rules._environment_blocks.get(dec.skill.attempted_scope)
                    self._side_core_attempt = _SideCoreAttempt(
                        step, dec.skill, now, state.world_scope(), block.pending if block is not None else None,
                    )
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
        if self.current_objective is not None and self.current_objective.goal_id not in DEEP_DARK_GOALS:
            state.deep_dark_mining_goal = next(
                (gid for gid in (self.current_objective.goal_id, getattr(self._objective_step, "id", None))
                 if gid in DIAMOND_DETOUR_GOALS), None,
            )
        # Keep the failure evidence before refresh can clear a positional wake.
        self._remember_side_core_miss(state)
        self._objective_skill_name = None
        now = self.clock()
        self.side_trip_holds(now)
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

        post_diamond = not p.target_goal and diamond_milestone_reached(state, p.rules.completed_advancements)
        survival = (p.rules.choose_urgent_survival_or_safe_mode(state, defer_mine_work=True)
                    if post_diamond else p.rules.choose_urgent_survival_or_safe_mode(state))
        urgent = (survival
                  or p.rules._required_surface_return(state)
                  or p.rules._choose_diamond_resume(state, sealed=state.is_in_sealed_shelter())
                  or p.rules._choose_brake_response(state))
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

        if (post_diamond and not self._last_post_diamond and self.current_objective is not None
                and self._side_trip() is None):
            self._deferred_trigger = self._deferred_trigger or "diamond_milestone"
        self._last_post_diamond = post_diamond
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
        if self._side_trip() is None and (trig_info is None or trig_info[0] in (
            "initial", "periodic_review", "landmark_opportunity",
        )):
            fired_trigger = self._take_deep_dark_opportunity(state, now) or self._take_taming_opportunity(state, now)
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
        if self._side_trip() is not None:
            proactive = p.rules._choose_proactive_dispatch(
                state, shelter_fallback=postponed_shelter, prefer_side_work=True,
            )
        else:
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
        missed_goals: set[str] = set()
        night_surface_hold: PlanDecision | None = None
        for _ in range(2):
            if self.current_objective is None:
                break
            expanded = self._try_expand_current(state, fired_trigger, now)
            if not p.target_goal and expanded.night_mine_surface_hold:
                night_surface_hold = night_surface_hold or expanded
                missed_goals.add(self.current_objective.goal_id)
                if self._switch_objective(
                    state, trigger=_NIGHT_MINE_SURFACE_DEFERRED, old_outcome="switched",
                    failure_kind="none", now=now, exclude_goals=missed_goals,
                ):
                    card_hit("C-1604", "战役夜间暂缓返表目标，改选地下目标")
                    fired_trigger = _NIGHT_MINE_SURFACE_DEFERRED
                    continue
                break
            if night_surface_hold is not None and p.rules._elective_mine_departure(state, expanded):
                break
            if expanded.skill is not None or expanded.objective_deferred:
                return record_shelter_yield(expanded) if shelter_fallback is not None else expanded
            if night_surface_hold is not None:
                break  # Probe the regular underground work queue before treating a miss as failure.
            failed_gid, fired_trigger = self.current_objective.goal_id, "no_tactical_skill"
            missed_goals.add(failed_gid)
            card_hit("C-1343", f"原 C-1315：{failed_gid} 无可执行步骤，同拍复核下一个目标")
            if not self._switch_objective(
                state, trigger=fired_trigger, old_outcome="no_skill", now=now, exclude_goals=missed_goals,
                failure_kind="none" if expanded.cooldown_blocked else classify_failure_kind("", expanded.reason),
                failure_detail=expanded.reason,
            ):
                # C-1565：模型目标仍在粘性期内且模型没有改选，保留它，不再用规则连撞。
                break

        if (night_surface_hold is None and self.current_objective is None and shelter_fallback is None
                and self._nether_portal_sticky(state)):
            # C-1553: the portal objective is only suspended (short environment block);
            # idle to the re-check instead of letting the generic menu pick a side trip.
            # A real night shelter keeps precedence through ``shelter_fallback``.
            from .policy import PlanDecision

            card_hit("C-1553", "下界门目标暂挂：空转到复核，不落入通用支线菜单")
            return PlanDecision(None, "idle", "黑曜石与点火物已齐，等待下界门环境复核",
                                idle_wake_on="cooldown", cooldown_remaining_s=15.0)

        if night_surface_hold is not None:
            base_dec = p.rules.choose(state, shelter_fallback=shelter_fallback, night_surface_hold=night_surface_hold)
        else:
            base_dec = (p.rules.choose(state) if shelter_fallback is None
                        else p.rules.choose(state, shelter_fallback=shelter_fallback))
        p._last_selected_goal_id = p.rules._last_selected_goal_id
        mine_wait = base_dec.idle_wake_on == MINE_RETRY_WAKE
        if night_surface_hold is not None:
            if p.rules._elective_mine_departure(state, base_dec) or (
                base_dec.skill is None and not (
                    mine_wait or base_dec.mine_recovery or base_dec.safety_escape or base_dec.brake_safety_return
                )
            ):
                p._last_selected_goal_id = p.rules._last_selected_goal_id = None
                return night_surface_hold
            return base_dec  # Do not let an asynchronous surface proposal replace underground work.
        if mine_wait and fallback_skill_decision is not None:
            card_hit("C-318", "已有矿道恢复期限，不采纳异步兜底技能")
        explore_waiting = base_dec.idle_wake_on == ROUTINE_EXPLORE_WAKE
        if base_dec.idle_wake_on == "day":
            # Leave any safe local work to the idle filler.
            if p.strategy == "llm":
                card_hit("C-882", "夜间驻留至天亮，跳过异步技能兜底")
        elif (
            fallback_skill_decision is not None
            and not base_dec.stop_episode
            and not base_dec.routine_goal_explore_exhausted
            and not base_dec.mine_recovery
            and not mine_wait
            and not (explore_waiting and fallback_skill_decision.skill.name in ("scout_island", "survey_island"))
            and (base_dec.skill is None or base_dec.routine_fallback)
        ):
            return p.rules._gate_surface_dispatch(state, fallback_skill_decision)
        elif p.strategy == "llm" and not (
            base_dec.mine_recovery or explore_waiting or mine_wait or base_dec.routine_goal_explore_exhausted
        ):
            dispatch_async_skill_fallback(self, state, recent_failures, base_dec=base_dec)

        return replace(
            base_dec,
            objective=self.current_objective,
            objective_source=self.current_objective.source if self.current_objective else None,
            objective_trigger=fired_trigger,
        )
