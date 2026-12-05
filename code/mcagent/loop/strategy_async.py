"""战略层异步预取与技能级模型选择实现（纯搬移自 policy.py，与主控制流解耦）。

包含两部分：
1. `--strategy llm` 下的非阻塞后台派发与边界轮询（`dispatch_async_objective`、`dispatch_async_skill_fallback`、
   `poll_async_scheduler`、`invalidate_pending_async`）；
2. 兼容 `--strategy rule --llm` 的同步技能菜单选择（`select_legacy_skill_llm`）。
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Collection, Optional

from mcagent.cardhit import card_hit

from ..planner import objective, skill_choice
from ..planner.llm import LLMError
from ..planner.objective import Objective
from ..runtime import State, _inv_fingerprint, _move_position
from ..skills import Skill
from ..skills.base import _COOLDOWN
from ..skills.copper_smelt import SmeltCopper
from ..skills.iron_gear import CraftCopperGear
from ..skills.night_shelter import is_night_shelter_window
from ..skills.ocean_departure import DepartOceanSpawn
from .breakout_control import chunk_of
from .context import is_daytime
from .goals import first_iron_can_sleep, first_iron_needs_food, is_goal_achieved

if TYPE_CHECKING:
    from .policy import CampaignPlanner, PlanDecision
    from .strategy import StrategyOrchestrator

_SHORT_RULE_COOLDOWN_S = 10.0
_SKILL_REJECTION_LIMIT = 2
_FIRST_IRON_TACTICAL_SKILLS = frozenset({
    "gather_wood", "mine_stone", "craft_gear", "craft_iron_gear", "smelt_iron", DepartOceanSpawn.name,
})


@dataclass(frozen=True)
class _SkillRecoveryContext:
    world_scope: tuple[str, int, int]
    cell: tuple[int, ...]
    daytime: bool
    shelter_window: bool
    inventory: dict[str, int]
    environment_keys: frozenset[str]


class SkillFallbackRetry:
    """仅战术模型兜底：传输退避按时间，连续校验拒绝按恢复条件唤醒。"""

    def __init__(self) -> None:
        self._inventory: Optional[dict] = None
        self._counts: dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self.last_at: Optional[float] = None
        self.fails = 0
        self.clear_rejections()

    def clear_rejections(self) -> None:
        self.context: Optional[_SkillRecoveryContext] = None
        self.rejections = 0
        self.cooling_goals: frozenset[str] = frozenset()
        self.rule_ready_at = math.inf

    def observe(self, planner: "CampaignPlanner", state: State) -> Optional[_SkillRecoveryContext]:
        with state._lock:
            st, inv = state.st, state.inventory
            if state.inventory_dirty or not isinstance(inv.get("items"), list):
                return None
            scope, day = state.world_scope(), is_daytime(state)
        pos = st.get("pos")
        if not (st.get("ready") and st.get("alive") is not False and st.get("dimension")
                and _move_position(pos) and day is not None):
            return None
        if inv is not self._inventory:
            self._counts = _inv_fingerprint(inv) or {}
            self._inventory = inv
        return _SkillRecoveryContext(
            scope, tuple(map(math.floor, pos)), day, is_night_shelter_window(st),
            self._counts, frozenset(key for key, block in planner.rules._environment_blocks.items()
                                    if block.error is not None),
        )

    def waiting(self, planner: "CampaignPlanner", state: State, now: float) -> bool:
        if self.rejections:
            current = self.observe(planner, state)
            if current is not None:
                wall_time = time.time()
                if (current != self.context or now >= self.rule_ready_at
                        or any(_COOLDOWN.get(key, 0.0) <= wall_time for key in self.cooling_goals)):
                    self.reset()
            if self.rejections >= _SKILL_REJECTION_LIMIT:
                return True
        if self.last_at is None:
            return False
        base_iv = max(20.0, float(state.config.model_min_interval_s))
        return now - self.last_at < min(240.0, base_iv * (2 ** min(self.fails, 4)))

    def fail(self, planner: "CampaignPlanner", state: State, meta: dict, *, rejected: bool = False,
             cooldown_key: Optional[str] = None) -> None:
        self.fails += 1
        dispatched = meta["recovery_context"]
        current = self.observe(planner, state) if rejected and dispatched is not None else None
        if current is None:
            self.clear_rejections()
        elif current != dispatched:
            # 迟到的校验拒绝不阻拦新条件下的恢复。
            self.reset()
        else:
            if self.context != dispatched:
                self.clear_rejections()
            self.context = dispatched
            self.rejections += 1
            self.cooling_goals |= meta["cooling_goals"]
            if cooldown_key is not None:
                self.cooling_goals |= {cooldown_key}
            self.rule_ready_at = min(self.rule_ready_at, meta["rule_ready_at"])


def _unblocked_registry(planner: "CampaignPlanner", state: State) -> dict[str, type[Skill]]:
    copper_managed_by_rules = bool(planner.rules.copper_target_goals())
    breakout = planner.rules.breakout
    if breakout is not None:
        scope, now = chunk_of(state), planner._clock()
    return {
        name: cls for name, cls in planner.registry.items()
        if (not copper_managed_by_rules or name not in (SmeltCopper.name, CraftCopperGear.name))
        and planner.rules.environment_block(cls.failure_scope(cls.goal, state)) is None
        and not planner.rules.brake_blocks(name, state)
        and (breakout is None or not breakout.skill_held(name, scope, now))
    }


def _first_iron_menu(planner: "CampaignPlanner", state: State, registry: dict[str, type[Skill]]) -> dict[str, type[Skill]]:
    if not planner.rules.first_iron_rush(state):
        return registry
    candidate = {name: cls for name, cls in registry.items() if name in _FIRST_IRON_TACTICAL_SKILLS}
    if "craft_iron_gear" in candidate and planner.rules._diagnose_skill(
        "craft_iron_gear", {"item": "iron_pickaxe"}, state,
    )[0] is None:
        del candidate["craft_iron_gear"]
    if first_iron_needs_food(float(state.st.get("food", 20)), state.hp) and "gather_food" in registry:
        candidate["gather_food"] = registry["gather_food"]
    if first_iron_can_sleep(state) and "sleep_in_bed" in registry:
        candidate["sleep_in_bed"] = registry["sleep_in_bed"]
    if candidate.keys() != registry.keys() and skill_choice.has_ready_skill(state, candidate, planner.min_verified):
        card_hit("C-372", "仍有可选首镐技能，战术菜单推迟支线")
        return candidate
    return registry


def _first_iron_skill_error(planner: "CampaignPlanner", state: State, skill: Skill) -> str:
    if (skill.name == "craft_iron_gear" and skill.args.get("item") != "iron_pickaxe"
            and planner.rules.first_iron_rush(state)):
        card_hit("C-372", "首镐前拒绝战术模型消耗铁锭制作其他装备")
        return "首把铁镐前优先保留铁锭"
    return ""


def _skill_menu_registry(
    planner: "CampaignPlanner", state: State, *, async_fallback: bool = False,
) -> dict[str, type[Skill]]:
    from .goals import check_item_expr, normalize_goal_ids
    from .starter_skills import total_cobble, total_logs, total_planks

    registry = _unblocked_registry(planner, state)
    ranked = planner.rules._rank(state) if planner.target_goal else ()
    if not async_fallback and not ranked:
        return _first_iron_menu(planner, state, registry)

    wanted: set[str] = set()
    if ranked:
        top = ranked[0].step_goal
        wanted.add(top.skill)
        wanted.update(
            planner.rules.ledger_map[gid].skill
            for gid in normalize_goal_ids(planner.target_goal)
            if gid in planner.rules.ledger_map
        )
        wanted.update(skill for expr, skill, _ in top.gather_fallbacks if not check_item_expr(state, expr))

    for name, saturated in (
        ("gather_wood", total_logs(state) * 4 + total_planks(state) >= 64),
        ("mine_stone", total_cobble(state) >= 48),
    ):
        if not saturated or name in wanted or name not in registry:
            continue
        if async_fallback:
            del registry[name]
        else:
            # 旧同步模式保留最后一个可选项。
            candidate = {n: cls for n, cls in registry.items() if n != name}
            if skill_choice.has_ready_skill(state, candidate, planner.min_verified):
                registry = candidate
    return _first_iron_menu(planner, state, registry)


def clone_state_for_worker(state: State) -> State:
    """为后台预取线程复制一份只读世界状态快照，避免与主线程技能步并发读写竞争。"""
    snap = State(state.config)
    snap.st = state.snapshot()
    snap.inventory = copy.deepcopy(state.inventory)
    snap.inventory_dirty = state.inventory_dirty
    snap.safe_mode_until = state.safe_mode_until
    snap.status_at = state.status_at
    snap.deaths = state.deaths.copy()
    snap.completed_advancements = state.completed_advancements.copy()
    snap._world_dimension, snap.death_epoch, snap._dimension_epoch = state.world_scope()
    snap._entity_observations.extend(reversed(state.recent_entity_observations(after=-math.inf)))
    # TerrainView belongs to the live session; terrain-dependent confirmation stays on the main thread.
    snap._snapshot_has_terrain_view = state.terrain_view is not None
    return snap


def invalidate_pending_async(orch: "StrategyOrchestrator", reason: str) -> None:
    if orch.scheduler is None:
        return
    old = orch.scheduler.invalidate()
    if old is not None and (old.get("meta") or {}).get("kind") == "objective":
        meta = old.get("meta") or {}
        orch.emit_objective_telemetry(
            trigger=str(meta.get("trigger") or "invalidated"),
            source="llm_fallback_rule",
            obj=orch.current_objective,
            ms=0.0,
            errors=[f"异步结果因状态突变作废: {reason}"],
            adopted=False,
            replaced_goal_id=None,
        )


def dispatch_async_objective(
    orch: "StrategyOrchestrator",
    state: State,
    *,
    trigger: str,
    prev_objective: Optional[Objective],
    prev_elapsed_s: float,
    now: float,
    landmark_goals: frozenset[str] = frozenset(),
    exclude_goals: Collection[str] = (),
    failure_hint: str = "",
) -> bool:
    p = orch.planner
    # A worker may finish after polling but before rule selection dispatches the next request.
    if orch.scheduler is None or p.llm is None or orch.scheduler.has_pending(kind="objective"):
        return False
    # C-1565：每号每小时最多 60 次目标调用，超了直接回规则；地标机会不受最小间隔限制。
    if not orch.objective_ask_allowed(state, now, ignore_interval=trigger == "landmark_opportunity"):
        return False
    orch.scheduler.config = state.config
    ctx = orch.build_context(
        state, current_objective=prev_objective, current_objective_elapsed_s=prev_elapsed_s,
        now=now, exclude_goals=exclude_goals, failure_hint=failure_hint,
    )
    if len(ctx.eligible_goals) <= 1:
        return False
    offered_budgets: dict[str, float] = {}
    rendered_ctx = ctx.render(offered_budgets=offered_budgets)
    if len(offered_budgets) <= 1 or (landmark_goals and not any(
        gid in landmark_goals and (prev_objective is None or gid != prev_objective.goal_id)
        for gid in offered_budgets
    )):
        return False
    timeout_budget = max(0.05, float(state.config.model_timeout_s))
    llm_client = p.llm

    def _worker_ask(prompt_text: str) -> dict[str, Any]:
        t0 = orch.clock()
        usage: dict[str, int] = {}
        chosen_obj, errs, used = objective.choose_objective(
            llm_client,
            prompt_text,
            offered_budgets=offered_budgets,
            attempts=1,  # One model call per slot in the rolling hourly quota.
            max_tokens=64,  # Allow long goal IDs while typical responses stay near 40 tokens.
            thinking=False,
            total_timeout=timeout_budget,
            usage_out=usage,
        )
        dt_ms = round(max(0.0, orch.clock() - t0) * 1000.0, 1)
        return {
            "raw_choice": (
                {
                    "goal_id": chosen_obj.goal_id,
                    "budget_s": chosen_obj.budget_s,
                    "why": chosen_obj.why,
                    **({"route_branch": chosen_obj.route_branch} if chosen_obj.route_branch else {}),
                }
                if chosen_obj is not None
                else None
            ),
            "errors": list(errs),
            "attempts": used,
            "ms": dt_ms,
            "usage": usage,
        }

    dispatched = orch.scheduler.notify(
        "objective",
        rendered_ctx,
        iron_complete=orch.is_iron_complete(state),
        meta={"kind": "objective", "trigger": trigger, "goal_revision": orch.goal_revision},
        ask_override=_worker_ask,
    )
    if dispatched:
        orch.note_objective_ask(now)
    return dispatched


def dispatch_async_skill_fallback(
    orch: "StrategyOrchestrator", state: State, recent_failures: list[str], *, base_dec: "PlanDecision",
    compatibility_menu: bool = False,
) -> bool:
    # The compatibility menu is preferred over ordinary rule work, not survival or mine recovery.
    from .policy import build_state_summary

    p = orch.planner
    if orch.scheduler is None or p.llm is None:
        return False
    if base_dec.stop_episode or (base_dec.skill is not None and not compatibility_menu) or orch.scheduler.has_pending():
        return False
    remaining = base_dec.cooldown_remaining_s
    if base_dec.cooldown_blocked and remaining is not None and remaining <= _SHORT_RULE_COOLDOWN_S:
        return False
    retry = orch._skill_fallback_retry
    now = orch.clock()
    if retry.waiting(p, state, now):
        return False
    ready_registry = _skill_menu_registry(p, state, async_fallback=not compatibility_menu)
    if not skill_choice.has_ready_skill(state, ready_registry, p.min_verified):
        return False
    orch.scheduler.config = state.config
    with state._lock:
        state_snap = clone_state_for_worker(state)
        # The worker State has no world memo; capture memo-dependent mode choices here.
        menu_text = skill_choice.menu(state, ready_registry, p.min_verified)
        summary = build_state_summary(state, goal_hint=p.rules.current_goal_hint(state))
        recovery_context = retry.observe(p, state)
    cooling_goals = skill_choice.cooling_menu_goals(state_snap, ready_registry, p.min_verified)
    fail_str = "\n".join(f"- {x}" for x in recent_failures[-5:])
    timeout_budget = max(0.05, float(state.config.model_timeout_s))
    llm_client = p.llm

    def _worker_skill(_prompt: str) -> dict[str, Any]:
        t0 = orch.clock()
        usage: dict[str, int] = {}
        errors: list[str] = []
        rejected_cooldowns: list[Optional[str]] = []
        used = 0
        chosen: Optional[Skill] = None
        try:
            chosen, errors, used = skill_choice.choose(
                llm_client, summary, state_snap, recent_failures=fail_str,
                registry=ready_registry, min_verified=p.min_verified,
                attempts=2 if compatibility_menu else 1, thinking=False,
                total_timeout=timeout_budget, usage_out=usage,
                rejected_cooldowns=rejected_cooldowns,
                menu_text=menu_text,
            )
        except LLMError as exc:
            errors = [f"LLMError: {exc}"]
            used = max(1, used)
        dt_ms = round(max(0.0, orch.clock() - t0) * 1000.0, 1)
        # The main thread revalidates this as model input, not as a bound Skill.
        args = {n: v for n, v in chosen.args.items() if not chosen.params[n].internal} if chosen else None
        return {
            "choice": {"skill": chosen.name, "args": args, "why": "战术兜底"} if chosen else None,
            "errors": list(errors),
            "rejected_cooldowns": rejected_cooldowns,
            "attempts": used,
            "ms": dt_ms,
            "usage": usage,
        }

    dispatched = orch.scheduler.notify(
        "uncovered",
        summary,
        iron_complete=orch.is_iron_complete(state),
        meta={
            "kind": "skill_fallback", "trigger": "no_tactical_skill", "recovery_context": recovery_context,
            "session": (state.world_scope(), is_daytime(state), state.connection_epoch) if compatibility_menu else None,
            "cooling_goals": cooling_goals,
            "rule_ready_at": now + remaining if base_dec.cooldown_blocked and remaining is not None else math.inf,
        },
        ask_override=_worker_skill,
    )
    if dispatched:
        retry.last_at = now
    return dispatched


def _apply_objective_poll(
    orch: "StrategyOrchestrator", state: State, polled: dict[str, Any], now: float,
    *, record_history: bool = True,
) -> Optional[Objective]:
    """校验并采纳一次已完成的目标模型结果（遥测在此写），返回采纳的 Objective 或 None。"""
    p = orch.planner
    meta = polled.get("meta") or {}
    trigger = str(meta.get("trigger") or "async")
    status = polled["status"]
    # At the first overdue boundary only already-completed work has a raw result.
    payload = polled["raw_value"] if status == "timeout" else polled["value"]
    if not isinstance(payload, dict):
        err_msg = polled.get("error") or f"异步目标决策未就绪 ({status})"
        orch.emit_objective_telemetry(
            trigger=trigger, source="llm_fallback_rule", obj=orch.current_objective,
            ms=float(polled.get("elapsed_ms") or 0.0), errors=[str(err_msg)], adopted=False,
        )
        return None

    usage = payload.get("usage") or {}
    p_tok = int(usage.get("prompt_tokens", 0))
    c_tok = int(usage.get("completion_tokens", 0))
    dt_ms = float(payload.get("ms") or polled.get("elapsed_ms") or 0.0)
    raw_choice = payload.get("raw_choice")
    if raw_choice is None:
        orch.emit_objective_telemetry(
            trigger=trigger, source="llm_fallback_rule", obj=orch.current_objective,
            ms=dt_ms, prompt_tokens=p_tok, completion_tokens=c_tok,
            errors=payload.get("errors") or ["模型未产出合法 Objective"], adopted=False,
        )
        return None

    revalidated_for = []
    if meta.get("revalidate_day_night"):
        revalidated_for.append("day_night_changed")
    if status == "timeout":
        revalidated_for.append("timeout")

    goal_id = raw_choice["goal_id"]
    stale_reason = orch.stale_goal_reason(goal_id, meta["goal_revision"], state)
    if goal_id in orch.active_expansion_holds(state, now):
        # Rejection is not evidence of recovery; keep the current empty-objective backoff.
        card_hit("C-193", "拒绝模型重选仍处于战术暂避的目标")
        validated, boundary_errs = None, [f"异步目标 {goal_id} 战术暂不可展开"]
    elif stale_reason:
        orch.wake_after_stale_goal(goal_id)
        validated, boundary_errs = None, [f"异步目标 {goal_id} {stale_reason}"]
    elif goal_id.strip() in p.rules.first_iron_exclusions(state):
        card_hit("C-372", f"首镐前拒绝异步模型支线目标 {goal_id}")
        validated, boundary_errs = None, [f"首把铁镐前推迟 {goal_id}"]
    else:
        validated, boundary_errs = objective.resolve_objective(
            raw_choice, state, ledger=p.rules.ledger, registry=p.registry,
            min_verified=p.min_verified, include_stages=p.rules.include_stages,
            focus_goals=p.target_goal, completed_advs=p.rules.completed_advancements,
            ep_goal_fails=p.rules.ep_goal_fails, ep_goal_elapsed=p.rules.ep_goal_elapsed,
            telemetry=p.rules.telemetry, environment_blocks=p.rules._environment_blocks,
            reservation_book=p.reservations,
            hub_suspensions=p.rules._hub_suspensions,
            abandoned_goals=p.rules._abandoned_goals | orch.side_trip_holds(now),
            exclude_goals=orch.side_trip_holds(now), remaining_match_s=orch.remaining_match_s(now),
            side_trip_fails=orch.side_trip_fail_history(),
            side_trip_timeouts=orch.side_trip_timeouts,
            source="llm", now=now,
            check_night_risk=bool(revalidated_for),
        )
    if validated is None:
        orch.emit_objective_telemetry(
            trigger=trigger, source="llm_fallback_rule", obj=orch.current_objective,
            ms=dt_ms, prompt_tokens=p_tok, completion_tokens=c_tok, errors=boundary_errs, adopted=False,
            revalidated_for=revalidated_for,
        )
        return None

    old_gid = orch.current_objective.goal_id if orch.current_objective is not None else None
    if trigger == "landmark_opportunity" and old_gid == validated.goal_id:
        orch.emit_objective_telemetry(
            trigger=trigger, source="llm", obj=validated, ms=dt_ms,
            prompt_tokens=p_tok, completion_tokens=c_tok, adopted=False,
            revalidated_for=revalidated_for,
        )
        return None
    if record_history and orch.current_objective is not None and old_gid != validated.goal_id:
        orch.record_objective_history(
            orch.current_objective, outcome="switched", failure_kind="none", now=now, detail="采纳模型目标"
        )
    orch.apply_objective(validated, now=now)
    if revalidated_for:
        card_hit("C-293", f"{trigger}: 复核采纳 {validated.goal_id} ({'+'.join(revalidated_for)})")
    card_hit("C-291", f"采纳模型目标 {validated.goal_id}")
    orch.emit_objective_telemetry(
        trigger=trigger, source="llm", obj=validated, ms=dt_ms,
        prompt_tokens=p_tok, completion_tokens=c_tok, adopted=True, replaced_goal_id=old_gid,
        revalidated_for=revalidated_for,
    )
    return validated


def await_objective_decision(
    orch: "StrategyOrchestrator", state: State, *, trigger: str,
    prev_objective: Optional[Objective], prev_elapsed_s: float, now: float,
    exclude_goals: Collection[str] = (), failure_hint: str = "",
) -> Optional[Objective]:
    """C-1565：边界上先派发，再最多等 `model_objective_wait_s`；超时本拍先用规则。"""
    p = orch.planner
    if orch.scheduler is None or p.llm is None:
        return None
    if not orch.objective_ask_allowed(state, now):
        return None
    dispatched = dispatch_async_objective(
        orch, state, trigger=trigger, prev_objective=prev_objective, prev_elapsed_s=prev_elapsed_s,
        now=now, exclude_goals=exclude_goals, failure_hint=failure_hint,
    )
    if not dispatched:
        return None
    wait_s = max(0.0, min(6.0, state.config.model_objective_wait_s, state.config.model_timeout_s))
    polled = orch.scheduler.wait_detailed(wait_s)
    if polled is None or polled["status"] == "running":
        # 超过等待上限：本拍先用规则；请求留在预取槽里，迟到结果仍按现场校验，不覆盖未验证选择。
        return None
    # 旧目标的历史已在 _switch_objective 记账，这里只采纳，避免重复记录。
    return _apply_objective_poll(orch, state, polled, orch.clock(), record_history=False)


def poll_async_scheduler(orch: "StrategyOrchestrator", state: State, now: float) -> Optional["PlanDecision"]:
    """在技能边界非阻塞检查 `DecisionScheduler` 是否已有完成的战略目标或兜底技能。"""
    from .policy import PlanDecision

    p = orch.planner
    if orch.scheduler is None:
        return None
    polled = orch.scheduler.poll_detailed()
    if polled is None or polled["status"] == "running":
        return None

    meta = polled.get("meta") or {}
    kind = meta.get("kind")
    status = polled["status"]

    if kind == "objective":
        _apply_objective_poll(orch, state, polled, now)
        return None

    if kind == "skill_fallback" and status == "ready" and isinstance(polled["value"], dict):
        session = meta.get("session")
        if session is not None and session != (state.world_scope(), is_daytime(state), state.connection_epoch):
            return None
        payload = polled["value"]
        usage = payload.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        dt_ms = float(payload.get("ms") or polled.get("elapsed_ms") or 0.0)
        choice_obj = payload.get("choice")
        chosen_skill: Optional[Skill] = None
        rejected_cooldowns = payload["rejected_cooldowns"]
        cooldown_key = rejected_cooldowns[-1] if rejected_cooldowns else None
        rejected = bool(rejected_cooldowns)
        errs: list[str] = list(payload.get("errors") or [])
        if isinstance(choice_obj, dict):
            registry = _first_iron_menu(p, state, _unblocked_registry(p, state))
            chosen_skill, v_errs, cooldown_key = skill_choice.resolve_choice(
                choice_obj, state, registry, p.min_verified,
            )
            errs.extend(v_errs)
            rejected = chosen_skill is None
        if chosen_skill is not None and (error := _first_iron_skill_error(p, state, chosen_skill)):
            errs.append(error)
            chosen_skill = None
            rejected = True
        if chosen_skill is not None and p.rules.stopped_focus_skill(chosen_skill, state):
            errs.append(f"{chosen_skill} 对应本轮已止损的定向目标")
            chosen_skill = None
            rejected = True
        # 注册表过滤的是类模板（如 craft:{item}）；采纳前还要检查实参绑定后的目标。
        if chosen_skill is not None and p.rules.environment_block(
            chosen_skill.cooldown_key(state)
        ):
            errs.append(f"{chosen_skill.goal} 环境条件尚未变化")
            chosen_skill = None
            rejected = True
        if chosen_skill is not None and not p.rules._materials_ready(chosen_skill, state):
            errs.append("技能所需物资不足、已被预留或库存待刷新")
            chosen_skill = None
            # 物资不足不按恢复条件暂停。
            rejected = False
        if isinstance(chosen_skill, DepartOceanSpawn):
            if reason := DepartOceanSpawn.confirmed_block(state):
                errs.append(reason)
                chosen_skill = None
                rejected = False
            else:
                card_hit("C-515", "后台模型选中的离岛远游通过现场地形确认")
        if p.on_llm_telemetry is not None:
            cum_p = int(p.llm.stats.get("prompt_tokens", 0)) if p.llm else 0
            cum_c = int(p.llm.stats.get("completion_tokens", 0)) if p.llm else 0
            p.on_llm_telemetry({
                "ms": dt_ms, "ok": chosen_skill is not None,
                "skill": chosen_skill.name if chosen_skill else None,
                "args": chosen_skill.args if chosen_skill else None,
                "attempts": int(payload.get("attempts") or 0), "errors": errs,
                "prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok,
                "cumulative_prompt_tokens": cum_p, "cumulative_completion_tokens": cum_c,
                "cumulative_total_tokens": cum_p + cum_c,
            })
        if chosen_skill is not None:
            p.rules.configure_dispatch(chosen_skill, state)
            retry = orch._skill_fallback_retry
            retry.fails = 0
            retry.clear_rejections()
            return PlanDecision(
                chosen_skill, "llm", f"战术层无技能，LLM 兜底选择 {chosen_skill}",
                dt_ms, int(payload.get("attempts") or 1), tuple(errs), p_tok, c_tok,
                objective=orch.current_objective,
                objective_source=orch.current_objective.source if orch.current_objective else None,
            )
        orch._skill_fallback_retry.fail(p, state, meta, rejected=rejected, cooldown_key=cooldown_key)
    elif kind == "skill_fallback":
        orch._skill_fallback_retry.fail(p, state, meta)
    return None


def select_background_skill_menu(
    orch: "StrategyOrchestrator", state: State, recent_failures: list[str],
) -> "PlanDecision":
    """Keep the compatibility menu, but never wait for its network reply in the bot loop."""
    p = orch.planner
    p.rules.refresh_environment_blocks(state)
    if (urgent := p.rules.choose_survival_or_safe_mode(state)) is not None:
        orch.scheduler.invalidate()
        p._last_selected_goal_id = p.rules._last_selected_goal_id
        return urgent
    base = p.rules.choose(state)
    p._last_selected_goal_id = p.rules._last_selected_goal_id
    if state.in_safe_mode or base.safety_escape or base.stop_episode or base.mine_recovery or base.idle_wake_on:
        orch.scheduler.invalidate()
        return base
    if (model := poll_async_scheduler(orch, state, orch.clock())) is not None:
        ranked = p.rules._rank(state)
        matched = _menu_goal(p, state, model.skill, ranked)
        p._last_selected_goal_id = p.rules._last_selected_goal_id = matched
        return model
    dispatch_async_skill_fallback(orch, state, recent_failures, base_dec=base, compatibility_menu=True)
    if orch.scheduler.has_pending() and base.skill is not None:
        card_hit("C-1343", "原 C-1315：兼容战术菜单后台等待期间先做规则工作")
        if base.skill.name in ("gather_wood", "mine_stone", "craft_gear", "craft_iron_gear"):
            return replace(base, work_budget_s=8.0)
    return base


def _menu_goal(planner, state, chosen, ranked):
    for step in ranked:
        goal = step.step_goal
        if ((goal.skill == chosen.name and (not goal.args_dict or goal.args_dict == chosen.args))
                or any(skill == chosen.name for _, skill, _ in goal.gather_fallbacks)):
            return goal.id
    return next((goal.id for goal in planner.rules.active_goals if goal.skill == chosen.name
                 and not is_goal_achieved(goal, state, planner.rules.completed_advancements)), None)


def select_legacy_skill_llm(planner: "CampaignPlanner", state: State, recent_failures: list[str]) -> "PlanDecision":
    """保留不接主循环的同步技能菜单调用。"""
    from .policy import PlanDecision, build_state_summary

    if planner.llm is None or state.in_safe_mode:
        dec = planner.rules.choose(state)
        planner._last_selected_goal_id = planner.rules._last_selected_goal_id
        return dec
    planner.rules.refresh_environment_blocks(state)
    if (urgent := planner.rules.choose_survival_or_safe_mode(state)) is not None:
        planner._last_selected_goal_id = planner.rules._last_selected_goal_id
        return urgent
    if planner.rules.targets_exhausted(state):
        planner._last_selected_goal_id = None
        return PlanDecision(
            None, "idle", f"聚焦目标 {planner.target_goal} 已触及本轮止损", stop_episode=True,
        )
    ready_registry = _skill_menu_registry(planner, state)
    if not skill_choice.has_ready_skill(state, ready_registry, planner.min_verified):
        dec = planner.rules.choose(state)
        planner._last_selected_goal_id = planner.rules._last_selected_goal_id
        return dec

    goal_hint = planner.rules.current_goal_hint(state)
    summary = build_state_summary(state, goal_hint=goal_hint)
    fail_str = "\n".join(f"- {x}" for x in recent_failures[-5:])
    t0 = time.monotonic()
    errors: list[str] = []
    used = 0
    chosen: Optional[Skill] = None
    usage: dict[str, int] = {}
    try:
        chosen, errors, used = skill_choice.choose(
            planner.llm, summary, state, recent_failures=fail_str,
            registry=ready_registry, min_verified=planner.min_verified,
            attempts=2, thinking=False, total_timeout=state.config.model_timeout_s * 2, usage_out=usage,
        )
    except LLMError as e:
        errors = [f"LLMError: {e}"]
        used = max(1, used)
    if chosen is not None:
        planner.rules.refresh_environment_blocks(state)
        if error := _first_iron_skill_error(planner, state, chosen):
            errors.append(error)
            chosen = None
    if chosen is not None and planner.rules.stopped_focus_skill(chosen, state):
        errors.append(f"{chosen} 对应本轮已止损的定向目标")
        chosen = None
    if chosen is not None and planner.rules.environment_block(chosen.cooldown_key(state)):
        errors.append(f"{chosen.goal} 环境条件尚未变化")
        chosen = None
    if chosen is not None and planner.rules.brake_blocks(chosen.name, state):
        errors.append(f"{chosen.name} 在当前区域因同因连撞暂不可用")
        chosen = None
    if chosen is not None and not planner.rules._materials_ready(chosen, state):
        errors.append("技能所需物资不足、已被预留或库存待刷新")
        chosen = None
    dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
    prompt_tok = int(usage.get("prompt_tokens", 0))
    comp_tok = int(usage.get("completion_tokens", 0))
    total_tok = int(usage.get("total_tokens", prompt_tok + comp_tok))
    cum_prompt = int(usage.get("cumulative_prompt_tokens", planner.llm.stats.get("prompt_tokens", 0)))
    cum_comp = int(usage.get("cumulative_completion_tokens", planner.llm.stats.get("completion_tokens", 0)))
    cum_total = int(usage.get("cumulative_total_tokens", cum_prompt + cum_comp))

    if planner.on_llm_telemetry is not None:
        planner.on_llm_telemetry({
            "ms": dt_ms, "ok": chosen is not None,
            "skill": chosen.name if chosen else None, "args": chosen.args if chosen else None,
            "attempts": used, "errors": list(errors),
            "prompt_tokens": prompt_tok, "completion_tokens": comp_tok, "total_tokens": total_tok,
            "cumulative_prompt_tokens": cum_prompt, "cumulative_completion_tokens": cum_comp,
            "cumulative_total_tokens": cum_total,
        })

    if chosen is not None:
        ranked = planner.rules._rank(state)
        planner._last_selected_goal_id = planner.rules._last_selected_goal_id = _menu_goal(planner, state, chosen, ranked)
        planner.rules.configure_dispatch(chosen, state)
        return PlanDecision(
            chosen, "llm", f"LLM 选择 {chosen}", dt_ms, used, tuple(errors), prompt_tok, comp_tok,
            environment_recovery=(
                chosen.name == "scout_island" and not ranked
                and bool(planner.rules.blocked_targets(state, planner.target_goal, refresh=False))
            ),
        )

    fallback = planner.rules.choose(state)
    planner._last_selected_goal_id = planner.rules._last_selected_goal_id
    return replace(
        fallback, source="llm_fallback_rule" if fallback.skill else "idle",
        reason=f"LLM 未产出合法选择（{'; '.join(errors[:2])}）-> 规则兜底: {fallback.reason}",
        llm_ms=dt_ms, llm_attempts=used, llm_errors=tuple(errors), prompt_tokens=prompt_tok, completion_tokens=comp_tok,
    )
