"""战略层目标选择契约：Objective 数据结构、目标菜单渲染、合法性校验与提示词。

职责边界（遵循 AGENTS.md §9 与 J11 / J17）：
- 战略层（规则或模型）统一输出 `Objective(goal_id, budget_s, why, source, started_at)`，两者可互换、可对照。
- 模型在这条路径上只选台账内的 `goal_id` 与时间预算，不接触坐标、实体 id 或写死科技顺序。
- 校验器强制核验：在台账内、stage 与战役科技阶段允许、本局未达成、未被环境挂起、
  `RulePlanner(target_goal=goal_id)` 可展开出至少一个可启动技能；不合法时回喂重问一次，仍不合法回退规则 `Objective`。
- 本文件只出战略决策，不调 `Executor`、不直接发动作 HTTP。
"""
from __future__ import annotations

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, field, replace
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping, Optional, Sequence

from ..cardhit import card_hit
from ..runtime import State
from ..skills.combat_scene import MIN_COMBAT_HEALTH
from ..skills.items import STONE_OR_BETTER_PICKS, best_pickaxe
from ..skills.world_memo import GoalEnvRank, memo_for
from .llm import LLMClient, LLMError

if TYPE_CHECKING:
    from ..loop.goals import GoalSpec
    from ..loop.reserve import ReservationBook
    from ..skills.world_memo import WorldResourceMemo

OBJECTIVE_SOURCES: tuple[str, ...] = ("rule", "llm")
MIN_BUDGET_S: float = 60.0
MAX_BUDGET_S: float = 1800.0
_FORBIDDEN_KEYS: frozenset[str] = frozenset({"pos", "x", "y", "z", "entity_id"})
_DISCOUNT_HORIZON_S = 600.0
_UNMET_PREREQ_DISCOUNT = 0.85
_PORTAL_SKILL_COOLDOWN = "portal_skill_cooldown"
_OPPORTUNITY_WAKE = {
    "safely_harvest_honey": ("site_seen:bee_nest", "bee_nest"),
    "wax_on": ("site_seen:bee_nest", "bee_nest"),
    "lava_bucket": ("site_seen:lava", "lava"),
    "deflect_arrow": ("entity_seen:skeleton", "skeleton"),
    "craft_decorated_pot_using_only_sherds": ("site_seen:trial_chambers_entrance", "trial_chambers_entrance"),
}
OBJECTIVE_MENU_HEADER = (
    "只选「可选目标」列表中的目标；「被挂起目标」说明它们现在为什么做不了。\n"
    "可选目标（只能从这里选 goal_id）："
)

OBJECTIVE_SYSTEM_PROMPT = """你是 Minecraft 8 小时生存赛的战略目标规划器。每次只输出一个单行 JSON 对象，不要输出任何额外文字，不要使用 Markdown 代码块。

格式必须严格是：
{"goal_id": "...", "budget_s": 180, "why": "..."}

要求（错一条就会被校验拒绝并重问）：
- goal_id：只能从「可选目标」清单里挑选一个未达成、未挂起的目标 id，禁止自创或选择挂起目标
- budget_s：分配给该目标的时间预算（秒，60 到 1800 之间的数字；可省略，省略时采用台账默认预算）
- why：一句话简短理由（30 字以内），禁止包含任何坐标或实体编号
- route_branch：可选，路线偏好标签（如 "iron_chain"、"surface_quick"、"diamond_nether"），可省略
- 前置自动展开：选定目标后，底层战术规则器会自动按依赖链补齐未完成的前置目标与原料，无需手排步骤；不要只选 0 分前置或当前正在自动推进的中间前置目标（异步返回时极易刚好完成而作废），优先直接选高分主目标
- 食物与主线节奏：有效食物底仓低于 14 点才考虑专程补粮；底仓够用时继续推进主线，但已经到达安全、富集的食源旁可以顺手多收，不必卡在 32 点
- 已拿过的成就不要再为它重造装备：本局已完成或已计入成就的目标不要重复选，也不要在缺装备时回头补做同一件已记分装备；从「最近目标结果」和「可选目标」里挑还没拿到的分
- 手上已有全部前置就直接做高分目标：例如已有 10 块黑曜石和打火石/火焰弹，就直接选 enter_the_nether；已有全部原料的其它高分目标同理，不要绕去先补前置
- 候选行的「物资=」「本号成功率」「最近失败」是当前实测证据：成功率低或最近失败的目标要谨慎，手里物资已够的目标优先
- 决策原则：综合剩余比赛时间、昼夜、当前背包物资、目标分值与预计剩余成本权衡性价比；避开近期连续失败或刚超时的目标"""


def clamp_budget(value: Any, default_budget_s: float = 180.0) -> float:
    """将时间预算夹紧在 [60, 1800] 秒区间；缺省取台账默认预算并同样夹紧。"""
    raw = default_budget_s if value is None else float(value)
    if not math.isfinite(raw):
        raw = default_budget_s
    return round(max(MIN_BUDGET_S, min(MAX_BUDGET_S, raw)), 1)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


@dataclass(frozen=True)
class Objective:
    """战略层输出的目标契约（规则战略与模型战略同构，可互换对照）。"""

    goal_id: str
    budget_s: float
    why: str = ""
    source: str = "rule"          # "rule" | "llm"
    started_at: float = field(default_factory=time.monotonic)
    route_branch: str = ""
    side_trip_core_floor: Optional[float] = None  # None for ordinary objectives.

    def __post_init__(self) -> None:
        if not isinstance(self.goal_id, str) or not self.goal_id.strip():
            raise ValueError("Objective.goal_id 必须是非空字符串")
        if self.source not in OBJECTIVE_SOURCES:
            raise ValueError(f"Objective.source 必须是 {OBJECTIVE_SOURCES} 之一；收到 {self.source!r}")
        if not isinstance(self.route_branch, str):
            raise ValueError("Objective.route_branch 必须是字符串")
        object.__setattr__(self, "budget_s", clamp_budget(self.budget_s))
        object.__setattr__(self, "route_branch", self.route_branch.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id, "budget_s": self.budget_s,
            "why": self.why, "source": self.source, "started_at": self.started_at,
            "route_branch": self.route_branch,
        }


@dataclass(frozen=True)
class ObjectiveCandidate:
    """目标菜单视图；边际 ROI 按剩余链路上每次得分的到手时点贴现。"""

    goal_id: str
    title: str
    score: int
    est_remaining_cost_s: float
    prereqs_met: bool
    missing_prereqs: tuple[str, ...] = ()
    default_budget_s: float = 180.0
    marginal_roi: Optional[float] = None
    unscouted_resource: bool = False
    progression_priority: int = 0
    sleep_now: bool = False
    env_retry: bool = False
    side_trip: bool = False
    step_id: str = ""
    core_step_roi: Optional[float] = None
    side_trip_core_floor: float = 0.0
    success_rate: float = 1.0  # C-1537：历史成功率折算系数，1.0 表示没有历史证据。
    last_failure: str = ""  # C-1565：本号该目标最近一次失败原因（脱敏后进模型菜单）。
    stock_note: str = ""  # C-1565：当前关键物资摘要（黑曜石/打火石/食物/方块/镐）。


@dataclass(frozen=True)
class SuspendedGoalInfo:
    """当前不可选的目标及其原因；不写回战术台账。"""

    goal_id: str
    title: str
    score: int
    wake_on: str
    missing_predicate: str
    message: str


def _loop_modules():
    from ..loop import goals as goals_mod
    from ..loop.policy import RulePlanner
    return goals_mod, RulePlanner


def effective_include_stages(
    min_verified: str = "offline", include_stages: Optional[Collection[str]] = None
) -> tuple[str, ...]:
    goals_mod, _ = _loop_modules()
    if include_stages is not None:
        return tuple(include_stages)
    return goals_mod.OFFICIAL_CAMPAIGN_STAGES if min_verified == "live" else goals_mod.DEFAULT_CAMPAIGN_STAGES


def _remaining_chain(
    goal: "GoalSpec", state: State, ledger_map: Mapping[str, "GoalSpec"],
    completed_advs: Collection[str], memo: WorldResourceMemo,
    *, gear_prereq: str | None = None,
) -> list["GoalSpec"]:
    """依赖优先；合流前置只计一次，已满足的前置连同其上游跳过。"""
    goals_mod, _ = _loop_modules()
    seen: set[str] = set()
    chain: list["GoalSpec"] = []

    if gear_prereq:
        prep = goals_mod.gear_preparation_view(ledger_map[gear_prereq], state, completed_advs)
        return [*_remaining_chain(prep, state, ledger_map, completed_advs, memo), goal]

    def _walk(node: "GoalSpec", *, is_root: bool = False) -> None:
        if node.id in seen:
            return
        seen.add(node.id)
        if not is_root and goals_mod.is_prereq_satisfied(node, state, completed_advs, memo=memo):
            return
        for pid in node.active_prereqs(state, completed_advs):
            if (parent := ledger_map.get(pid)) is not None:
                _walk(parent)
        chain.append(node.for_state(state, completed_advs))

    _walk(goal, is_root=True)
    return chain


def _discounted_chain_roi(
    chain: Sequence["GoalSpec"], state: State, completed_advs: Collection[str], memo: WorldResourceMemo,
    telemetry: Optional[Mapping[str, Mapping[str, Any]]],
) -> tuple[float, float]:
    goals_mod, _ = _loop_modules()
    elapsed_s = discounted_score = 0.0
    string_weight = 1.0
    for step in chain:
        elapsed_s += goals_mod.effective_goal_cost(step, telemetry, state=state)
        string_weight = min(string_weight, goals_mod.string_goal_weight(step.id, state, memo))
        # 阵亡后补做已记分工具仍耗时，但不会再次得分。
        if step.score and not goals_mod.is_goal_achieved(step, state, completed_advs, memo=memo):
            discounted_score += step.score * math.exp(-elapsed_s / _DISCOUNT_HORIZON_S)
    roi = discounted_score / elapsed_s * _UNMET_PREREQ_DISCOUNT ** (len(chain) - 1)
    return elapsed_s / string_weight, roi * string_weight


def _make_probe_planner(
    state: State, *, ledger: tuple["GoalSpec", ...], registry: Optional[dict],
    min_verified: str, include_stages: tuple[str, ...], completed_advs: Collection[str],
    ep_goal_fails: Optional[Mapping[str, int]], ep_goal_elapsed: Optional[Mapping[str, float]],
    telemetry: Optional[Mapping[str, Mapping[str, Any]]], environment_blocks: Optional[Mapping[str, Any]],
    reservation_book: Optional[ReservationBook],
    hub_suspensions: Optional[Mapping[str, Any]] = None,
    abandoned_goals: Collection[str] = (),
):
    _, RulePlanner = _loop_modules()
    probe = RulePlanner(
        registry=registry, ledger=ledger, include_stages=include_stages,
        telemetry=telemetry, min_verified=min_verified,
        # Reservation checks update freshness, but do not change reservation entries.
        reservations=copy(reservation_book) if reservation_book is not None else None,
    )
    probe.completed_advancements = set(completed_advs)
    probe.ep_goal_fails = dict(ep_goal_fails or {})
    probe.ep_goal_elapsed = dict(ep_goal_elapsed or {})
    if abandoned_goals or hub_suspensions:
        probe._abandoned_goals = set(abandoned_goals) | set(hub_suspensions or ())
    if environment_blocks:
        probe._environment_blocks = {key: block.copy() for key, block in environment_blocks.items()}
        probe.refresh_environment_blocks(state, probe=True)
    return probe


def _format_hub_suspension_info(goal: "GoalSpec", susp: Any) -> SuspendedGoalInfo:
    cooldown_s = float(getattr(susp, "cooldown_s", 180.0) or 180.0)
    restarts = int(getattr(susp, "restart_count", 0) or 0)
    return SuspendedGoalInfo(
        goal_id=goal.id,
        title=goal.title,
        score=goal.score,
        wake_on=f"move>=32m_or_{cooldown_s:.0f}s",
        missing_predicate="hub_retry_cooldown",
        message=f"枢纽目标临时挂起(第{restarts + 1}次)，离开>=32格或冷却{cooldown_s:.0f}s后自动唤醒",
    )


def _local_opportunity_suspension(
    goal: "GoalSpec", node: "GoalSpec", state: State, status: Mapping[str, Any], memo: WorldResourceMemo, *,
    completed_advs=(),
) -> Optional[SuspendedGoalInfo]:
    from ..loop.objective_opportunities import local_opportunity_reason

    if not (reason := local_opportunity_reason(
        node, state, status, memo, completed_advs=completed_advs,
    )):
        return None
    if node is not goal:
        reason = f"前置「{node.title}」：{reason}"
    wake_on, predicate = _OPPORTUNITY_WAKE.get(node.id, ("", "no_tactical_skill"))
    return SuspendedGoalInfo(goal.id, goal.title, goal.score, wake_on, predicate, reason)


def _side_target_suspension(goal, chain, state, status, memo, *, completed_advs) -> Optional[SuspendedGoalInfo]:
    from ..loop.diamond_push import diamond_milestone_reached, side_landmark_travel, side_target_confirmed_reachable

    post_diamond = diamond_milestone_reached(state, completed_advs)

    for node in reversed(chain):
        if reason := side_target_confirmed_reachable(node, state, status, memo, completed_advs=completed_advs):
            if post_diamond and side_landmark_travel(node, state, status, memo) is not None:
                card_hit("C-1082", f"{node.id} 记忆地标替代近场门槛")
                continue
            card_hit("C-387", f"战略菜单暂缓无近场目标证据的 {node.id}")
            if node.id != goal.id:
                reason = f"前置「{node.title}」：{reason}"
            wake_on, predicate = _OPPORTUNITY_WAKE.get(node.id, ("", "nearby_side_target"))
            return SuspendedGoalInfo(goal.id, goal.title, goal.score, wake_on, predicate, reason)
    return None


def _defer_until_core_stage(
    candidate, state, status, memo, priority, core_priority, diamond_active, *, core_roi: float,
    diamond_before_lava: bool,
) -> tuple[str, str] | None:
    from ..loop.diamond_push import (
        LAVA_FOLLOWUP_GOALS, NATURAL_OPPORTUNITY_GOALS, QUICK_OPPORTUNITY_PRIORITY,
        READY_SCORE_OPPORTUNITY_GOALS, quick_opportunity_goal, tactical_fishing_live_fish_seen,
    )
    from ..loop.objective_opportunities import LAVA_OPPORTUNITY_GOALS, immediate_opportunity_ready

    if diamond_before_lava and candidate.goal_id in LAVA_OPPORTUNITY_GOALS:
        card_hit("C-1608", "战略暂缓岩浆与铸门，先完成钻石护体和钻石镐")
        return "diamond_stage_blocked_or_done", "钻石护体或钻石镐仍可推进，暂缓岩浆与铸门"
    if diamond_before_lava and candidate.goal_id == "tactical_fishing" and (
        candidate.progression_priority != QUICK_OPPORTUNITY_PRIORITY
        or not tactical_fishing_live_fish_seen(state, status, memo)
    ):
        card_hit("C-1609", "地下或未见活鱼时禁止捞鱼切断钻石主线")
        return "diamond_stage_blocked_or_done", "钻石线推进中，未亲眼见到活鱼前暂缓捞鱼"

    if candidate.side_trip:
        if candidate.marginal_roi >= core_roi * 0.8:
            return None
        return "core_roi_changed", "支线性价比未达当前主线一步的 80%"

    if candidate.sleep_now or priority == core_priority:
        return None
    if (candidate.goal_id == "lava_bucket" and state.count("obsidian") < 10
            and not memo.has_active_portal(dimension="overworld")
            and "minecraft:story/lava_bucket" not in state.completed_advancements):
        return None
    if candidate.progression_priority == QUICK_OPPORTUNITY_PRIORITY:
        if candidate.goal_id == "breed_an_animal":
            card_hit("C-824", "铁后核心线可推进时，战略菜单仍保留已就绪的近场繁殖")
        elif candidate.goal_id == "tactical_fishing":
            card_hit("C-780", "钻石或铁后主线可推进时，仍保留已就绪的近岸捞鱼")
        elif candidate.goal_id in NATURAL_OPPORTUNITY_GOALS:
            card_hit("C-937", f"铁后核心可推进，战略菜单仍保留近场已就绪的 {candidate.goal_id}")
        elif candidate.goal_id in READY_SCORE_OPPORTUNITY_GOALS:
            card_hit("C-907", f"铁后核心线可推进时，战略保留齐料且安全的 {candidate.goal_id}")
        elif candidate.goal_id == "lava_bucket":
            card_hit("C-1359", "铁后核心线可推进，战略仍优先保留已就绪的岩浆桶")
        elif candidate.goal_id in LAVA_FOLLOWUP_GOALS:
            card_hit("C-1366", f"装桶后铸造物资和岩浆线索就绪，战略提前 {candidate.goal_id}")
        return None
    if diamond_active:
        return "diamond_stage_blocked_or_done", "有可推进的钻石阶段，暂缓其他目标"
    if priority:
        return "earlier_core_blocked_or_done", "更早的铁后核心线阶段仍可推进"
    if (not quick_opportunity_goal(candidate.goal_id, state) and candidate.prereqs_met
            and immediate_opportunity_ready(candidate.goal_id, state, status, memo)):
        return None
    return "core_blocked_or_nether_done", "铁后核心线仍可推进，暂缓支线"


def _unavailable_opportunity_suspension(
    goal: "GoalSpec", state: State, status: Mapping[str, Any], memo: WorldResourceMemo,
) -> Optional[SuspendedGoalInfo]:
    # These readiness checks run before the normal chain suspension pass.
    if goal.id in ("lava_bucket", "enchant_item", "use_lodestone"):
        return _local_opportunity_suspension(goal, goal, state, status, memo)
    if goal.id == "tadpole_in_a_bucket":
        return _side_target_suspension(goal, (goal,), state, status, memo, completed_advs=())
    return None


def _objective_suspension(
    probe, state: State, goal: "GoalSpec", chain: Sequence["GoalSpec"], memo: WorldResourceMemo,
    status: dict, hub_suspensions: Mapping[str, Any],
    *, focused: bool = False, gear_prereq: str | None = None,
) -> Optional[SuspendedGoalInfo]:
    from ..loop.objective_opportunities import objective_opportunity_reason

    for node in reversed(chain):
        if node.id in hub_suspensions:
            info = _format_hub_suspension_info(goal, hub_suspensions[node.id])
            if node.id != goal.id:
                return SuspendedGoalInfo(goal.id, goal.title, goal.score, info.wake_on,
                                         info.missing_predicate, f"前置「{node.title}」：{info.message}")
            return info
    if reason := objective_opportunity_reason(goal, status):
        return SuspendedGoalInfo(
            goal.id, goal.title, goal.score, f"health>={MIN_COMBAT_HEALTH:g}", "生命不足", reason,
        )
    probe._autonomous_target = not focused
    probe.target_goal = goal.id
    if (err := probe.blocked_targets(state, goal.id, refresh=False).get(goal.id)) is not None:
        return SuspendedGoalInfo(goal.id, goal.title, goal.score, err.wake_on, err.missing_predicate, str(err))

    def cannot_expand(reason: str) -> SuspendedGoalInfo:
        return SuspendedGoalInfo(goal.id, goal.title, goal.score, "", "no_tactical_skill", reason)

    for node in reversed(chain[:-1] if gear_prereq else chain):
        if info := _local_opportunity_suspension(
            goal, node, state, status, memo, completed_advs=probe.completed_advancements,
        ):
            return info

    goals_mod, _ = _loop_modules()
    probe.active_goals = goals_mod.resolve_active_goals(probe.ledger, include_stages=probe.include_stages, target_goal=goal.id)
    skill, reason = probe.expand_objective_skill(state)
    # A survival-only fallback is not a step that advances this objective.
    if skill is None or probe._last_selected_goal_id is None:
        cooldown = probe._last_expand_cooldown
        if (goal.id in goals_mod.PORTAL_CHAIN_GOALS and cooldown is not None
                and cooldown[0] in goals_mod.PORTAL_CHAIN_GOALS
                and 0 < cooldown[1] <= goals_mod.PORTAL_ARMOR_RETRY_S):
            return SuspendedGoalInfo(goal.id, goal.title, goal.score, "cooldown", _PORTAL_SKILL_COOLDOWN, reason)
        return cannot_expand(reason)
    return None


def _chain_required_landmarks(
    chain: Sequence["GoalSpec"], state: State, memo: WorldResourceMemo,
) -> dict[str, None]:
    """保留硬地标门；钻石由下探发现，不需要地表先验。"""
    from ..loop.diamond_push import EXACT_SIDE_TARGET_GOALS

    goals_mod, _ = _loop_modules()
    required: dict[str, None] = {}
    for node in chain:
        if node.id not in EXACT_SIDE_TARGET_GOALS:  # Exact local targets supersede biome priors.
            for req in goals_mod.unmet_required_landmarks(node, memo, state=state):
                required[req] = None
    return required


def campaign_tier_exclusions(
    state: State, ledger_map: Mapping[str, "GoalSpec"], completed_advs: Collection[str],
) -> dict[str, str]:
    """返回本拍战役不可选的战略根及原因；定向测试与战术展开不调用。"""
    from ..loop.goals import IRON_OR_BETTER_PICKS, end_goal_bypasses_iron, goal_landmarks_satisfied, goal_opportunity_available
    from ..skills.enchant import known_enchanting_table
    from ..skills.t2_overworld import MakeSignGlow

    pick = best_pickaxe(state)
    if (
        pick in IRON_OR_BETTER_PICKS
        or "minecraft:story/iron_tools" in completed_advs
        or state.count("diamond") > 0
        or state.count("obsidian") > 0
    ):
        return {}

    # 用完整台账反向走传递前置；判科技阶段不因中间节点已达成或未入菜单而跳过。
    dependents: dict[str, list[str]] = defaultdict(list)
    for goal in ledger_map.values():
        # An already-held bucket can be filled before the iron-pick phase.
        prereqs = goal.active_prereqs(state) if goal.id == "lava_bucket" else goal.prereq_goals
        for pid in prereqs:
            dependents[pid].append(goal.id)

    def downstream(*seeds: str) -> set[str]:
        seen = set(seeds)
        pending = list(seeds)
        while pending:
            for gid in dependents.get(pending.pop(), ()):
                if gid not in seen:
                    seen.add(gid)
                    pending.append(gid)
        return seen

    late = downstream("iron_tools", "mine_diamond", "form_obsidian", "enter_the_nether", "enchant_item")
    late.remove("iron_tools")  # 铁镐是阶段出口，不屏蔽它本身。
    blocked = dict.fromkeys(late, "铁器阶段未解锁（需铁及以上镐、铁镐进度、钻石或黑曜石）")
    before_stone = pick not in STONE_OR_BETTER_PICKS and "minecraft:story/upgrade_tools" not in completed_advs
    after_stone = downstream("upgrade_tools") if before_stone else ()
    for goal in ledger_map.values():
        if goal.id in blocked:
            continue
        if goal.tier not in ("T0_PREP", "T1"):
            if goal.id == "make_sign_glow" and not state.inventory_dirty and not MakeSignGlow.blocked(state):
                card_hit("C-546", "铁镐前放行持荧光墨囊且已知近场告示牌的直接机会")
                continue
            if goal.id == "summon_iron_golem" and goal_opportunity_available(
                goal, state, completed_advs=completed_advs,
            ):
                continue
            blocked[goal.id] = "铁器阶段未解锁（暂缓 T2–T4 支线）"
            card_hit("C-546", f"铁镐前按 tier 屏蔽 {goal.tier} 支线")
            if goal.id == "use_lodestone":
                card_hit("C-657", "铁镐前按 T2 排除磁石目标，不以其缺口驱动探图")
            if (not before_stone
                    and goal.id in ("minecraft_trials_edition", "craft_decorated_pot_using_only_sherds", "heart_transplanter")
                    and goal_landmarks_satisfied(goal, memo_for(state), state=state)):
                card_hit("C-512", f"石器期屏蔽已有地标的支线 {goal.id} 及其下游")
        elif goal.tier == "T1" and goal.id != "upgrade_tools" and goal.id in after_stone:
            blocked[goal.id] = "石器阶段未解锁（需石及以上镐或石镐进度）"
    if not state.inventory_dirty and (state.count("enchanting_table") or known_enchanting_table(state)):
        blocked.pop("enchant_item")
        card_hit("C-1195", "可复用附魔台，仅放行附魔目标，不展开铁器阶段")
    return {gid: reason for gid, reason in blocked.items() if not end_goal_bypasses_iron(gid, state)}


def current_core_roi(candidates: Sequence[ObjectiveCandidate]) -> float:
    from ..loop.diamond_push import post_iron_core_priority

    best = max(
        (c for c in candidates if c.core_step_roi is not None and not c.env_retry),
        key=lambda c: (c.progression_priority or post_iron_core_priority(c.goal_id), c.core_step_roi),
        default=None,
    )
    return best.core_step_roi if best is not None else 0.0


def collect_objective_candidates(
    state: State, *, ledger: Optional[Sequence["GoalSpec"]] = None, registry: Optional[dict] = None,
    min_verified: str = "offline", include_stages: Optional[Collection[str]] = None,
    focus_goals: Any = None, completed_advs: Collection[str] = (),
    ep_goal_fails: Optional[Mapping[str, int]] = None, ep_goal_elapsed: Optional[Mapping[str, float]] = None,
    telemetry: Optional[Mapping[str, Mapping[str, Any]]] = None, environment_blocks: Optional[Mapping[str, Any]] = None,
    reservation_book: Optional[ReservationBook] = None,
    hub_suspensions: Optional[Mapping[str, Any]] = None,
    abandoned_goals: Collection[str] = (),
    exclude_goals: Collection[str] = (),
    remaining_match_s: float = math.inf,
    side_trip_fails: Optional[Mapping[str, int]] = None,
    side_trip_timeouts: Collection[str] = (),
    core_only: bool = False,
    goal_success: Optional[Mapping[str, float]] = None,
    model_menu: bool = False,
) -> tuple[list[ObjectiveCandidate], list[SuspendedGoalInfo]]:
    """收集可展开的目标，按当前可行动的核心阶段挂起支线。"""
    from ..loop.context import is_daytime
    from ..loop.diamond_push import (
        FULL_DIAMOND_ARMOR, POST_IRON_CORE_GOALS, QUICK_OPPORTUNITY_PRIORITY,
        SIDE_TRIP_MAX_S, diamond_armor_is_optional, diamond_goal_priority, diamond_milestone_reached,
        diamond_push_ready, post_iron_core_active, post_iron_core_priority, quick_opportunity_goal,
        side_trip_estimate, tactical_fishing_live_fish_seen, underground_side_work,
    )
    from ..loop.gear_rebuild import earned_pick_target_redundant, focus_gear_prerequisite
    from ..loop.goal_environment import goal_env_scope
    from ..loop.goal_success import HUNGRY_SIDE_MIN_FOOD, hungry_without_food, is_side_goal
    from ..loop.objective_opportunities import (
        DIAMOND_BEFORE_LAVA_GOALS, first_diamond_precedes_lava, immediate_opportunity_ready, opening_score_ready,
    )
    from ..skills.deep_dark import GOALS as DEEP_DARK_GOALS
    from ..loop.pick_restore import PICK_RESTORE_PRIORITY, iron_pick_restore_needed, iron_pick_restore_spec
    from ..loop.side_target_gate import iron_tools_redundant, side_goal_entry_blocked

    goals_mod, _ = _loop_modules()
    all_goals: tuple["GoalSpec", ...] = tuple(goals_mod.GOALS if ledger is None else ledger)
    ledger_map = {g.id: g for g in all_goals}
    eff_stages = effective_include_stages(min_verified, include_stages)
    focus_ids = (
        {g.id for g in goals_mod.resolve_active_goals(
            all_goals, include_stages=eff_stages, target_goal=focus_goals, state=state,
        )}
        if focus_goals else None
    )
    if focus_ids is not None:
        active_pool = tuple(g for g in all_goals if g.id in focus_ids)
    else:
        tier_exclusions = campaign_tier_exclusions(state, ledger_map, completed_advs)
        allowed_stage_set = set(eff_stages)
        active_pool = tuple(g for g in all_goals if g.stage in allowed_stage_set and g.id not in tier_exclusions)
    memo = memo_for(state)
    scope = goal_env_scope(state)
    susp_hub_map = hub_suspensions or {}
    abandoned_set = set(abandoned_goals or ())
    focused = set(goals_mod.normalize_goal_ids(focus_goals))
    status = state.snapshot()
    hungry_sides = focus_ids is None and hungry_without_food(state, status)
    diamond_ready = focus_ids is None and diamond_push_ready(state, is_daytime(state))
    post_diamond = focus_ids is None and diamond_milestone_reached(state, completed_advs)
    armor_is_fallback = focus_ids is None and diamond_armor_is_optional(state, completed_advs)
    if core_only:
        active_pool = tuple(g for g in active_pool if g.id in POST_IRON_CORE_GOALS)
    direct_end_entry = goals_mod.end_entry_priority(state, memo)
    probe = _make_probe_planner(
        state, ledger=all_goals, registry=registry, min_verified=min_verified,
        include_stages=eff_stages, completed_advs=completed_advs, ep_goal_fails=ep_goal_fails,
        ep_goal_elapsed=ep_goal_elapsed, telemetry=telemetry, environment_blocks=environment_blocks,
        reservation_book=reservation_book, hub_suspensions=susp_hub_map, abandoned_goals=abandoned_set,
    )
    probe._allow_diamond_prereqs = bool(focus_goals)

    eligible: list[ObjectiveCandidate] = []
    suspended: list[SuspendedGoalInfo] = []
    dropped_done = dropped_unexpandable = 0
    restore_pick = iron_pick_restore_needed(state, active_pool, completed_advs, target_ids=focused, memo=memo)
    for g in active_pool:
        restoring = restore_pick and g.id == "iron_tools"
        if restoring:
            g = iron_pick_restore_spec(g, state)
        if g.id in exclude_goals:
            continue
        if g.id not in focused and earned_pick_target_redundant(g.id, state, completed_advs, memo):
            card_hit("C-1562", "已拿成就且有镐，不选 iron_tools" if g.id == "iron_tools"
                     else "已拿成就，跳过重造钻石镐")
            continue
        if goals_mod.is_goal_achieved(g, state, completed_advs, memo=memo):
            dropped_done += 1
            continue
        if g.id == "iron_tools" and iron_tools_redundant(state):
            card_hit("C-1530", "已有铁镐或钻石镐，iron_tools 不进入候选")
            continue
        gear = focus_gear_prerequisite(g, state, memo, completed_advs) if g.id in focused else None
        if gear not in ledger_map:
            gear = None
        if not gear and not goals_mod.goal_opportunity_available(
            g, state, memo=memo, completed_advs=completed_advs, allow_diamond_prereqs=bool(focus_goals),
        ):
            if info := _unavailable_opportunity_suspension(g, state, status, memo):
                suspended.append(info)
            continue
        if g.id not in focused and goals_mod.goal_defers_to_smelting(g, state, completed_advs):
            continue
        if g.id == "prep_diamond_pickaxe" and g.id in focused:
            g = goals_mod.gear_preparation_view(g, state, completed_advs)
        chain = _remaining_chain(g, state, ledger_map, completed_advs, memo, gear_prereq=gear)
        mining_detour = g.id in DEEP_DARK_GOALS and immediate_opportunity_ready(
            g.id, state, status, memo, completed_advs=completed_advs,
        )
        if armor_is_fallback and any(node.id == FULL_DIAMOND_ARMOR for node in chain):
            continue  # The tactical recovery queue owns optional armor, not a persistent objective.
        estimate = side_trip_estimate(
            g, chain, state, status, memo, telemetry=telemetry,
            failed=(side_trip_fails or {}).get(g.id, 0) or (ep_goal_fails or {}).get(g.id, 0),
            timed_out=g.id in side_trip_timeouts,
        ) if post_diamond and not mining_detour else None
        if isinstance(estimate, str):
            card_hit("C-1082", f"{g.id} 不进入支线菜单：{estimate}")
            suspended.append(SuspendedGoalInfo(g.id, g.title, g.score, "", "side_trip_not_ready", estimate))
            continue
        side_trip = estimate is not None
        if hungry_sides and not mining_detour and is_side_goal(g.id, side_trip=side_trip):
            card_hit("C-1537", f"饱食<{HUNGRY_SIDE_MIN_FOOD:g} 且无存粮，支线 {g.id} 不进入候选")
            suspended.append(SuspendedGoalInfo(
                g.id, g.title, g.score, "food>=14", "side_hungry",
                f"饱食<{HUNGRY_SIDE_MIN_FOOD:g} 且背包没有食物，先补粮再选支线",
            ))
            continue
        if not gear and (info := _side_target_suspension(g, chain, state, status, memo, completed_advs=completed_advs)):
            suspended.append(info)
            continue
        if any(not goals_mod.goal_opportunity_available(
            node, state, memo=memo, completed_advs=completed_advs, allow_diamond_prereqs=bool(focus_goals),
        ) for node in chain[:-1]):
            continue
        if focus_ids is None and _chain_required_landmarks(chain, state, memo):
            continue
        if focus_ids is None and (
            reason := side_goal_entry_blocked(
                g, state, status, memo, registry=registry, chain=chain, side_trip=estimate is not None,
            )
        ):
            card_hit("C-1530", f"支线 {g.id} 不进入候选：{reason}")
            suspended.append(SuspendedGoalInfo(g.id, g.title, g.score, "", "side_entry_not_ready", reason))
            continue
        if any(
            node.id not in susp_hub_map and (
                node.id in abandoned_set or goals_mod.is_goal_stopped_out(node, ep_goal_fails, ep_goal_elapsed)
            )
            for node in chain
        ):
            continue
        if (info := _objective_suspension(probe, state, g, chain, memo, status, susp_hub_map,
                                         focused=bool(focus_goals), gear_prereq=gear)) is not None:
            card_hit("C-291", g.id)
            if info.missing_predicate in ("no_tactical_skill", _PORTAL_SKILL_COOLDOWN):
                dropped_unexpandable += 1
            suspended.append(info)
            continue
        if (focus_ids is None and g.id == "enter_the_nether"
                and state.world_scope()[0] == "overworld"
                and state.count("obsidian") < goals_mod.PORTAL_OBSIDIAN_COUNT
                and not memo.has_active_portal(dimension="overworld")
                and not memo.lava_candidates(origin=status)
                and goals_mod.ruined_portal_site(state) is None
                and (obs_blocks := (
                    probe.blocked_targets(state, "form_obsidian", refresh=False)
                    or probe.blocked_targets(state, "enter_the_nether", refresh=False)
                ))):
            obs_err = next(iter(obs_blocks.values()))
            suspended.append(SuspendedGoalInfo(
                g.id, g.title, g.score, obs_err.wake_on, obs_err.missing_predicate, str(obs_err),
            ))
            continue

        if estimate is None:
            rem_cost, roi = _discounted_chain_roi(chain, state, completed_advs, memo, telemetry)
        else:
            roi, rem_cost = estimate
        success_rate = 1.0
        if goal_success:
            rate = goal_success.get(g.id)
            if isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(rate) and rate > 0.0:
                success_rate = min(1.0, float(rate))
                roi *= success_rate
                card_hit("C-1537", f"{g.id} 按历史成功率 {success_rate:.2f} 折算 ROI={roi:.4f}")
        missing = tuple(node.id for node in chain[:-1])
        prereqs_met = not missing and all(goals_mod.check_item_expr(state, expr) for expr in chain[-1].prereq_items)
        sleep_now = g.id == "sleep_in_bed" and prereqs_met and immediate_opportunity_ready(g.id, state, status, memo)
        progression_priority = (PICK_RESTORE_PRIORITY if restoring else
                                diamond_goal_priority(g.id, chain[0].id, state) if diamond_ready else 0)
        if (focus_ids is None and g.id == "lava_bucket"
                and not state.inventory_dirty and state.world_scope()[0] == "overworld"
                and state.count("obsidian") < goals_mod.PORTAL_OBSIDIAN_COUNT
                and not memo.has_active_portal(dimension="overworld")
                and "minecraft:story/lava_bucket" not in completed_advs
                and "minecraft:story/lava_bucket" not in state.completed_advancements):
            progression_priority = max(progression_priority, post_iron_core_priority("form_obsidian"))
        if restoring and focused == {"lava_bucket"}:
            card_hit("C-1085", "定向取岩浆缺桶且已丢铁镐，将补镐纳入可执行目标")
        if mining_detour or (prereqs_met and quick_opportunity_goal(g.id, state) and immediate_opportunity_ready(
            g.id, state, status, memo, animal=g.args_dict.get("animal", "auto"), completed_advs=completed_advs,
        )):
            if g.id == "tactical_fishing" and not tactical_fishing_live_fish_seen(state, status, memo):
                card_hit("C-1609", "地下或未见活鱼时禁止捞鱼切断钻石主线")
            else:
                progression_priority = QUICK_OPPORTUNITY_PRIORITY
        if focus_ids is None and opening_score_ready(g, chain[0], state, status, memo, completed_advs):
            progression_priority = QUICK_OPPORTUNITY_PRIORITY
            card_hit("C-1234", f"战略菜单保留首钻前可做的 {g.id} 及其就地补料")
        if direct_end_entry and g.id == "enter_the_end" and prereqs_met:
            progression_priority = QUICK_OPPORTUNITY_PRIORITY
            card_hit("C-1078", "战略菜单提前开放活动门或满眼门框的直接进末地目标")
        budget_s = g.budget_s
        if side_trip:
            step = ledger_map[probe._last_selected_goal_id].for_state(state, completed_advs)
            if (state.is_in_sealed_shelter() and is_daytime(state) is False
                    and not underground_side_work(g, step, state, status, memo)):
                suspended.append(SuspendedGoalInfo(
                    g.id, g.title, g.score, "day", "covered_side_work", "当前封口矿道不能安全派发该支线步骤",
                ))
                continue
            budget_s = min(budget_s, SIDE_TRIP_MAX_S)
            if remaining_match_s < 3600.0 and rem_cost > min(SIDE_TRIP_MAX_S, remaining_match_s):
                card_hit("C-1082", f"赛末过滤预计耗时过长的支线 {g.id}")
                continue
        core_step_roi = None
        if post_diamond and g.id in POST_IRON_CORE_GOALS:
            step = ledger_map[probe._last_selected_goal_id].for_state(state, completed_advs)
            score = 0 if goals_mod.is_goal_achieved(step, state, completed_advs, memo=memo) else step.score
            # 支线让位的阈值仍用核心步原始 ROI：成功率只决定「选谁」，不改已有承诺语义。
            core_step_roi = score / goals_mod.effective_goal_cost(step, telemetry, state=state)
        nether_obs_blocked = (
            focus_ids is None and g.id == "enter_the_nether"
            and state.world_scope()[0] == "overworld"
            and state.count("obsidian") < goals_mod.PORTAL_OBSIDIAN_COUNT
            and not memo.has_active_portal(dimension="overworld")
            and not goals_mod.cast_supplied(state) and goals_mod.ruined_portal_site(state) is None
            and (
                memo.goal_env_rank(scope, "form_obsidian") == GoalEnvRank.RETRY_LAST
                or memo.goal_env_rank(scope, "enter_the_nether") == GoalEnvRank.RETRY_LAST
                or (not memo.lava_candidates(origin=status) and not memo.query("obsidian", dimension="overworld"))
            )
        )
        eligible.append(ObjectiveCandidate(
            g.id, g.title, g.score, round(rem_cost, 1), prereqs_met, missing,
            clamp_budget(budget_s), marginal_roi=roi, sleep_now=sleep_now,
            progression_priority=progression_priority,
            env_retry=nether_obs_blocked or any(
                memo.goal_env_rank(scope, node.id) == GoalEnvRank.RETRY_LAST for node in chain
            ),
            side_trip=side_trip, core_step_roi=core_step_roi, step_id=probe._last_selected_goal_id,
            success_rate=success_rate,
        ))
    if model_menu and (dropped_done or dropped_unexpandable):
        card_hit("C-1565", f"模型候选排除：已达成 {dropped_done}，战术展不开 {dropped_unexpandable}")
    if focus_ids is None and state.world_scope()[0] == "overworld" and goals_mod.obsidian_pick_ready(state):
        cooling = any(info.missing_predicate == _PORTAL_SKILL_COOLDOWN for info in suspended)
        portal_ready = any(c.step_id in goals_mod.PORTAL_CHAIN_GOALS for c in eligible)
        if cooling or portal_ready:
            armor = next((c for c in eligible if c.goal_id == FULL_DIAMOND_ARMOR), None)
            if armor is not None:
                eligible.remove(armor)
                why = "下界链仅短冷却，暂不转挖全套钻甲" if cooling and not portal_ready else "优先推进黑曜石和下界门"
                suspended.append(SuspendedGoalInfo(
                    armor.goal_id, armor.title, armor.score, "portal_chain_changed", "portal_before_armor", why,
                ))
                card_hit("C-1077", why)
    golem_ready = any(c.goal_id == c.step_id == "summon_iron_golem"
                      and c.prereqs_met and not c.env_retry for c in eligible)
    if golem_ready:
        # Keep C-644's funded golem ahead of a portal cast, without suppressing other opportunities.
        eligible = [
            replace(c, progression_priority=0)
            if c.goal_id == "enter_the_nether" and c.progression_priority == QUICK_OPPORTUNITY_PRIORITY else c
            for c in eligible
        ]
    core_candidates = [
        c for c in eligible if c.progression_priority != QUICK_OPPORTUNITY_PRIORITY and not c.env_retry
        and not (direct_end_entry and c.goal_id == "enter_the_end")
    ]
    core_roi = current_core_roi(core_candidates) if post_diamond else 0.0
    diamond_active = diamond_ready and any(c.progression_priority for c in core_candidates)
    core_active = focus_ids is None and post_iron_core_active(state, completed_advs)
    diamond_before_lava = focus_ids is None and first_diamond_precedes_lava(state, memo, completed_advs) and any(
        c.goal_id in DIAMOND_BEFORE_LAVA_GOALS and c.step_id in DIAMOND_BEFORE_LAVA_GOALS
        and not c.env_retry for c in eligible
    )
    if diamond_active or core_active or restore_pick or post_diamond or diamond_before_lava:
        def priority(candidate):
            return candidate.progression_priority or (post_iron_core_priority(candidate.goal_id) if core_active else 0)

        core_priority = max((priority(c) for c in core_candidates
                             if c.progression_priority != PICK_RESTORE_PRIORITY), default=0)
        if core_active and golem_ready:
            # Its quick-score promotion must not reopen later core stages in the same menu.
            core_priority = max(core_priority, post_iron_core_priority("summon_iron_golem"))
        if core_priority or core_roi or diamond_before_lava:
            allowed = []
            for c in eligible:
                if c.progression_priority == PICK_RESTORE_PRIORITY:
                    allowed.append(c)
                    continue
                if hold := _defer_until_core_stage(
                    c, state, status, memo, priority(c), core_priority, diamond_active, core_roi=core_roi,
                    diamond_before_lava=diamond_before_lava,
                ):
                    if diamond_active and (c.goal_id == "obtain_armor" or not post_iron_core_priority(c.goal_id)):
                        card_hit("C-475", f"钻石阶段可推进，战略菜单暂缓 {c.goal_id}")
                    else:
                        card_hit("C-387", f"铁后核心线推进中，战略菜单暂缓 {c.goal_id}")
                    wake_on, reason = hold
                    suspended.append(SuspendedGoalInfo(
                        c.goal_id, c.title, c.score, wake_on, "post_iron_core_priority", reason,
                    ))
                else:
                    allowed.append(c)
            eligible = allowed
        if core_priority or restore_pick or any(c.progression_priority == QUICK_OPPORTUNITY_PRIORITY for c in eligible):
            eligible.sort(key=lambda c: (c.sleep_now, priority(c)), reverse=True)
    elif any(c.goal_id in DEEP_DARK_GOALS and c.progression_priority for c in eligible):
        eligible.sort(key=lambda c: (c.sleep_now, c.progression_priority), reverse=True)
    has_side_trip = post_diamond and any(c.side_trip and c.score > 0 for c in eligible)
    if post_diamond:
        # Preserve the admission margin without immediately recalling the same trip.
        eligible = [
            replace(c, side_trip_core_floor=core_roi if core_roi > c.marginal_roi else 0.0)
            if c.side_trip else c for c in eligible
            if not (has_side_trip and c.step_id == FULL_DIAMOND_ARMOR and c.goal_id != FULL_DIAMOND_ARMOR)
        ]
    if focus_ids is None and has_side_trip:
        for idx, candidate in enumerate(eligible):
            if candidate.goal_id == FULL_DIAMOND_ARMOR:
                eligible.pop(idx)
                suspended.append(SuspendedGoalInfo(
                    candidate.goal_id, candidate.title, candidate.score, "",
                    "scoring_goal_available", "仍有可推进的正分目标，暂缓全套钻甲",
                ))
                card_hit("C-943", "仍有可展开的正分目标，战略菜单不选全套钻甲")
                if post_diamond:
                    card_hit("C-1082", "正收益目标可推进，全套钻甲不进入目标菜单")
                break
    if any(c.env_retry for c in eligible):
        eligible.sort(key=lambda c: c.env_retry)
    if direct_end_entry:
        eligible.sort(key=lambda c: not c.env_retry and c.goal_id == "enter_the_end", reverse=True)
    # Keep recorded wake conditions ahead of transient checks in compact prompts.
    suspended.sort(key=lambda item: not item.wake_on)
    return eligible, suspended


def format_objective_candidate_line(item: ObjectiveCandidate) -> str:
    """将单个可选目标格式化为单行菜单文本（含 C-1565 成功率、最近失败与关键物资）。"""
    from ..loop.context import scrub_sensitive_text

    if item.prereqs_met:
        prereq_tag = "前置=已满足"
    elif item.missing_prereqs:
        short = ",".join(item.missing_prereqs[:2])
        more = f"+{len(item.missing_prereqs) - 2}" if len(item.missing_prereqs) > 2 else ""
        prereq_tag = f"前置=缺({short}{more})"
    else:
        prereq_tag = "前置=缺原料"
    retry_tag = " | 环境退避后末位复查" if item.env_retry else ""
    rate_tag = f" | 本号成功率{item.success_rate:.2f}" if item.success_rate < 0.999 else ""
    stock_tag = f" | 物资={item.stock_note}" if item.stock_note else ""
    fail_tag = f" | 最近失败={scrub_sensitive_text(item.last_failure)[:48]}" if item.last_failure else ""
    return (
        f"- {item.goal_id}: {item.title} | {item.score}分 | 预计剩余{item.est_remaining_cost_s:.0f}s "
        f"| 默认预算{item.default_budget_s:.0f}s | {prereq_tag}{retry_tag}{rate_tag}{stock_tag}{fail_tag}"
    )


def render_suspended_section(suspended: Sequence[SuspendedGoalInfo] = (), *, max_items: Optional[int] = None) -> str:
    """渲染被挂起目标段落（不含坐标或实体 id）。"""
    from ..loop.context import scrub_sensitive_text

    if not suspended:
        return "被挂起目标：无"
    shown = suspended if max_items is None else suspended[:max(1, int(max_items))]
    lines = ["被挂起目标（等待唤醒条件，当前不可选）："]
    for s in shown:
        reason = scrub_sensitive_text(s.message)
        wake = f" | 唤醒={scrub_sensitive_text(s.wake_on)}" if s.wake_on else ""
        lines.append(f"- {s.goal_id}: {s.title} | 原因={reason}{wake}")
    if max_items is not None and len(suspended) > len(shown):
        lines.append(f"- ...(其余 {len(suspended) - len(shown)} 项挂起略)")
    return "\n".join(lines)


def render_objective_menu(
    eligible: Sequence[ObjectiveCandidate], suspended: Sequence[SuspendedGoalInfo] = ()
) -> str:
    """渲染紧凑目标菜单（不含规则排名提示、不含坐标或实体 id）。"""
    lines = [OBJECTIVE_MENU_HEADER]
    if not eligible:
        lines.append("- （无可选目标）")
    else:
        for item in eligible:
            lines.append(format_objective_candidate_line(item))
    lines.append(render_suspended_section(suspended))
    return "\n".join(lines)


def resolve_objective(
    obj: Any, state: State, *, ledger: Optional[Sequence["GoalSpec"]] = None,
    registry: Optional[dict] = None, min_verified: str = "offline",
    include_stages: Optional[Collection[str]] = None, focus_goals: Any = None,
    completed_advs: Collection[str] = (), ep_goal_fails: Optional[Mapping[str, int]] = None,
    ep_goal_elapsed: Optional[Mapping[str, float]] = None,
    telemetry: Optional[Mapping[str, Mapping[str, Any]]] = None,
    environment_blocks: Optional[Mapping[str, Any]] = None,
    reservation_book: Optional[ReservationBook] = None,
    hub_suspensions: Optional[Mapping[str, Any]] = None,
    abandoned_goals: Collection[str] = (),
    exclude_goals: Collection[str] = (),
    remaining_match_s: float = math.inf,
    side_trip_fails: Optional[Mapping[str, int]] = None,
    side_trip_timeouts: Collection[str] = (),
    source: str = "llm", now: Optional[float] = None,
    check_night_risk: bool = False,
) -> tuple[Optional[Objective], list[str]]:
    """校验候选字典并构造 `Objective`；不合法返回 `(None, 错误原文列表)`。"""
    from ..loop.context import is_daytime
    from ..loop.diamond_push import (
        FULL_DIAMOND_ARMOR, diamond_armor_is_optional, diamond_milestone_reached, diamond_push_ready,
        post_iron_core_active,
    )
    from ..loop.gear_rebuild import earned_pick_target_redundant, focus_gear_prerequisite
    from ..loop.goal_success import HUNGRY_SIDE_MIN_FOOD, hungry_without_food, is_side_goal
    from ..loop.objective_opportunities import immediate_opportunity_ready
    from ..skills.deep_dark import GOALS as DEEP_DARK_GOALS
    from ..loop.pick_restore import iron_pick_restore_needed, iron_pick_restore_spec
    from ..loop.side_target_gate import iron_tools_redundant, side_goal_entry_blocked

    if errs := _choice_shape_errors(obj):
        return None, errs
    goal_id = obj["goal_id"].strip()
    goals_mod, _ = _loop_modules()
    all_goals: tuple["GoalSpec", ...] = tuple(goals_mod.GOALS if ledger is None else ledger)
    ledger_map = {g.id: g for g in all_goals}
    eff_stages = effective_include_stages(min_verified, include_stages)
    common_kw = dict(
        ledger=all_goals, registry=registry, min_verified=min_verified, include_stages=eff_stages,
        completed_advs=completed_advs, ep_goal_fails=ep_goal_fails, ep_goal_elapsed=ep_goal_elapsed,
        telemetry=telemetry, environment_blocks=environment_blocks, reservation_book=reservation_book,
        hub_suspensions=hub_suspensions, abandoned_goals=abandoned_goals,
    )

    goal = ledger_map.get(goal_id)
    if goal is None:
        eligible, _ = collect_objective_candidates(state, focus_goals=focus_goals, exclude_goals=exclude_goals, **common_kw)
        valid_ids = ", ".join(c.goal_id for c in eligible[:15]) or "（无）"
        return None, [f"目标 {goal_id!r} 不在目标台账内；当前可选目标: {valid_ids}"]
    if goal_id in exclude_goals:
        return None, [f"目标 {goal_id} 战术暂不可展开，请从可选目标内改选"]
    if focus_goals:
        focus_closure = goals_mod.resolve_active_goals(
            all_goals, include_stages=eff_stages, target_goal=focus_goals, state=state,
        )
        if goal_id not in {g.id for g in focus_closure}:
            return None, [f"目标 {goal_id} 不在本轮聚焦目标 {focus_goals!r} 的依赖闭包内"]
    if goal.stage not in set(eff_stages) and not focus_goals:
        return None, [f"目标 {goal_id} 的 stage={goal.stage!r} 不在当前允许阶段 {list(eff_stages)} 内（min_verified={min_verified}）"]
    if goal_id == "iron_tools" and iron_pick_restore_needed(
        state, focus_closure if focus_goals else (g for g in all_goals if g.stage in eff_stages),
        completed_advs, target_ids=goals_mod.normalize_goal_ids(focus_goals),
    ):
        goal = iron_pick_restore_spec(goal, state)
    if goals_mod.is_goal_achieved(goal, state, completed_advs):
        return None, [f"目标 {goal_id}（{goal.title}）在本局已达成，请换未达成的目标"]
    if (goal_id == "prep_diamond_pickaxe" and not focus_goals
            and earned_pick_target_redundant(goal_id, state, completed_advs, memo_for(state))):
        card_hit("C-1562", "已拿成就，跳过重造钻石镐")
        return None, [f"目标 {goal_id} 已取得过且手中镐仍可用，无需重建"]
    if goal_id == "iron_tools" and iron_tools_redundant(state):
        card_hit("C-1530", "拒绝已持有铁镐或钻石镐的 iron_tools 补镐选择")
        return None, [f"目标 {goal_id} 已持有铁镐或钻石镐，无需再补镐"]
    if not focus_goals:
        tier_reason = campaign_tier_exclusions(state, ledger_map, completed_advs).get(goal_id)
        if tier_reason:
            return None, [f"目标 {goal_id} 当前不可选：{tier_reason}"]
    memo = memo_for(state)
    status = state.snapshot()
    mining_detour = goal_id in DEEP_DARK_GOALS and immediate_opportunity_ready(
        goal_id, state, status, memo, completed_advs=completed_advs,
    )
    if (not focus_goals and not mining_detour
            and is_side_goal(goal_id, side_trip=diamond_milestone_reached(state, completed_advs))
            and hungry_without_food(state, status)):
        card_hit("C-1537", f"饱食<{HUNGRY_SIDE_MIN_FOOD:g} 且无存粮，拒绝模型选择支线 {goal_id}")
        return None, [f"目标 {goal_id} 是支线，但饱食 <{HUNGRY_SIDE_MIN_FOOD:g} 且背包没有食物，请先补粮再选"]
    goal = goal.for_state(state, completed_advs)
    focused = goal_id in goals_mod.normalize_goal_ids(focus_goals)
    if focused and goal_id == "prep_diamond_pickaxe":
        goal = goals_mod.gear_preparation_view(goal, state, completed_advs)
    gear = focus_gear_prerequisite(goal, state, memo, completed_advs) if focused else None
    if gear not in ledger_map:
        gear = None
    if not gear and not goals_mod.goal_opportunity_available(
        goal, state, memo=memo, completed_advs=completed_advs, allow_diamond_prereqs=bool(focus_goals),
    ):
        if info := _unavailable_opportunity_suspension(goal, state, status, memo):
            return None, [f"目标 {goal_id} 当前被挂起：{info.message}（唤醒条件={info.wake_on}）"]
        missing = f"触发物资 {list(goal.prereq_items)}" if goal.requires_prereq_items_to_plan else "启动机会或物资"
        return None, [f"目标 {goal_id} 尚缺{missing}，请改选其他目标"]
    chain = _remaining_chain(goal, state, ledger_map, completed_advs, memo, gear_prereq=gear)
    if (not focus_goals and diamond_armor_is_optional(state, completed_advs)
            and any(node.id == FULL_DIAMOND_ARMOR for node in chain)):
        return None, [f"目标 {goal_id} 需要零分钻甲，由战术兜底排序派发"]
    if not gear and (info := _side_target_suspension(goal, chain, state, status, memo, completed_advs=completed_advs)):
        return None, [f"目标 {goal_id} 当前被挂起：{info.message}（唤醒条件={info.wake_on}）"]
    if any(not goals_mod.goal_opportunity_available(
        node, state, memo=memo, completed_advs=completed_advs, allow_diamond_prereqs=bool(focus_goals),
    ) for node in chain[:-1]):
        return None, [f"目标 {goal_id} 的未完成前置尚缺启动机会或物资，请改选其他目标"]
    if not focus_goals and (unmet := _chain_required_landmarks(chain, state, memo)):
        return None, [f"目标 {goal_id} 依赖尚未探明的地标 {list(unmet)}，请先通过岛体检或探索发现后再选"]
    if not focus_goals and (
        reason := side_goal_entry_blocked(
            goal, state, status, memo, registry=registry, chain=chain,
            side_trip=diamond_milestone_reached(state, completed_advs),
        )
    ):
        card_hit("C-1530", f"拒绝选中不可达的支线 {goal_id}：{reason}")
        return None, [f"目标 {goal_id} 当前不可选：{reason}"]
    probe = _make_probe_planner(state, **common_kw)
    probe._allow_diamond_prereqs = bool(focus_goals)
    if info := _objective_suspension(
        probe, state, goal, chain, memo, status, hub_suspensions or {},
        focused=bool(focus_goals), gear_prereq=gear,
    ):
        from ..loop.context import scrub_sensitive_text

        reason = scrub_sensitive_text(info.message)
        if info.missing_predicate == "hub_retry_cooldown":
            return None, [f"目标 {goal_id} 当前处于枢纽临时挂起：{reason}"]
        if info.missing_predicate == "生命不足":
            return None, [f"目标 {goal_id} 当前被挂起：{reason}（唤醒条件={info.wake_on}）"]
        if info.missing_predicate == "no_tactical_skill":
            return None, [f"目标 {goal_id} 无法展开出可启动技能：{reason}"]
        return None, [f"目标 {goal_id} 当前被环境挂起：{reason}（唤醒条件={info.wake_on}）"]
    if check_night_risk and goals_mod.night_objective_is_risky(
        state, status, probe._last_selected_goal_id or goal_id, goal_id,
    ):
        return None, [f"目标 {goal_id} 当前夜间行动风险过高"]
    side_candidate = None
    if not focus_goals and (
        post_iron_core_active(state, completed_advs) or diamond_push_ready(state, is_daytime(state))
        or diamond_milestone_reached(state, completed_advs)
    ):
        # Revalidate the live menu: observations and the best core stage may change
        # while an asynchronous model decision is in flight.
        eligible, suspended = collect_objective_candidates(
            state, exclude_goals=exclude_goals, remaining_match_s=remaining_match_s,
            side_trip_fails=side_trip_fails, side_trip_timeouts=side_trip_timeouts, **common_kw,
        )
        candidate = next((c for c in eligible if c.goal_id == goal_id), None)
        if candidate is None:
            info = next((s for s in suspended if s.goal_id == goal_id), None)
            reason = info.message if info is not None else "目标未进入当前可选列表"
            return None, [f"目标 {goal_id} 当前不可选：{reason}"]
        if candidate.side_trip:
            side_candidate = candidate

    resolved = _build_objective(obj, goal_id, goal.budget_s, source=source, now=now)
    if side_candidate is not None:
        resolved = replace(resolved, budget_s=min(resolved.budget_s, side_candidate.default_budget_s),
                           side_trip_core_floor=side_candidate.side_trip_core_floor)
    return resolved, []


def _choice_shape_errors(obj: Any) -> list[str]:
    if not isinstance(obj, dict):
        return ["输出必须是 JSON object"]
    errs: list[str] = []
    forbidden = sorted(set(obj) & _FORBIDDEN_KEYS)
    if forbidden:
        errs.append(f"战略目标不允许包含坐标或实体字段: {forbidden}")
    if not isinstance(obj.get("goal_id"), str) or not obj["goal_id"].strip():
        errs.append("goal_id 必须是非空字符串")
    if obj.get("why") is not None and not isinstance(obj["why"], str):
        errs.append("why 必须是字符串")
    if obj.get("route_branch") is not None and not isinstance(obj["route_branch"], str):
        errs.append("route_branch 必须是字符串")
    if obj.get("budget_s") is not None and not _is_finite_number(obj["budget_s"]):
        errs.append("budget_s 必须是有限数字")
    return errs


def _build_objective(obj: dict, goal_id: str, default_budget_s: float, *, source: str, now: Optional[float]) -> Objective:
    return Objective(
        goal_id=goal_id,
        budget_s=clamp_budget(obj.get("budget_s"), default_budget_s=default_budget_s),
        why=(obj.get("why") or "").strip(),
        source=source,
        started_at=time.monotonic() if now is None else float(now),
        route_branch=(obj.get("route_branch") or "").strip(),
    )


def validate_objective(obj: Any, state: State, **kwargs: Any) -> tuple[bool, list[str]]:
    """校验模型的目标选择。返回 `(是否合法, 错误列表)`；错误原文可直接回喂重问。"""
    resolved, errs = resolve_objective(obj, state, source="llm", **kwargs)
    return resolved is not None, errs


def from_objective_choice(obj: Any, state: State, *, source: str = "llm", now: Optional[float] = None, **kwargs: Any) -> Objective:
    """校验通过后返回 `Objective`；不通过抛 `ValueError`。"""
    resolved, errs = resolve_objective(obj, state, source=source, now=now, **kwargs)
    if resolved is None:
        raise ValueError("目标选择不合法: " + " | ".join(errs))
    return resolved


def choose_objective(
    llm: LLMClient, decision_context: str, state: Optional[State] = None, *,
    menu_text: Optional[str] = None, attempts: int = 2, thinking: bool = False,
    total_timeout: Optional[float] = None, usage_out: Optional[dict[str, int]] = None,
    fallback: Optional[Callable[[], Optional[Objective]]] = None, now: Optional[float] = None,
    offered_budgets: Optional[Mapping[str, float]] = None,
    max_tokens: int = 900,
    **check_kwargs: Any,
) -> tuple[Optional[Objective], list[str], int]:
    """让模型根据决策上下文选一个战略 `Objective`（非法时回喂错误重问一次，仍非法回退 `fallback`）。"""
    if state is None and offered_budgets is None:
        raise ValueError("目标选择需要 State 或已渲染的可选目标")
    user = decision_context.strip()
    if menu_text is not None and menu_text.strip() and "可选目标" not in user:
        user = f"{user}\n\n{menu_text.strip()}"
    elif "可选目标" not in user and offered_budgets is None:
        assert state is not None
        elig, susp = collect_objective_candidates(state, **check_kwargs)
        user = f"{user}\n\n{render_objective_menu(elig, susp)}"

    def resolve(raw: Any) -> tuple[Optional[Objective], list[str]]:
        if offered_budgets is None:
            assert state is not None
            return resolve_objective(raw, state, source="llm", now=now, **check_kwargs)
        if errs := _choice_shape_errors(raw):
            return None, errs
        gid = raw["goal_id"].strip()
        if gid not in offered_budgets:
            return None, [f"目标 {gid} 不在本次可选列表，请只选「可选目标」中的 goal_id"]
        return _build_objective(raw, gid, offered_budgets[gid], source="llm", now=now), []

    def validate(raw: Any) -> tuple[bool, list[str]]:
        resolved, errs = resolve(raw)
        return resolved is not None, errs

    errors: list[str] = []
    used = 0
    raw_obj: Optional[dict] = None
    try:
        raw_obj, errors, used = llm.ask_json(
            OBJECTIVE_SYSTEM_PROMPT, user, validate,
            attempts=attempts, thinking=thinking, total_timeout=total_timeout, usage_out=usage_out,
            max_tokens=max_tokens,
        )
    except LLMError as exc:
        errors, used = [f"LLMError: {exc}"], max(1, used)

    if raw_obj is not None:
        resolved, final_errs = resolve(raw_obj)
        if resolved is not None:
            return resolved, [], used
        errors = final_errs

    return (fallback(), errors, used) if fallback is not None else (None, errors, used)
