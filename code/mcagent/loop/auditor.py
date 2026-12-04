"""挂在比赛主循环上的轻量观察者：预期核对 + 噪声收敛分流 + 进度曲线 + 去重取证包。

遵循评审修订 #1 / #4 / #5：
1. 只做观察者（`SoakObserver`），不接管主循环控制流；比赛当天同样可开启实时输出。
2. 记录主循环的技能后置验收结果；动作级只利用已有返回值做零额外 RTT 检查；
   姿态泄漏仅在**非死亡/非断线**结束时检查（规范 §4.11 死亡重生服务端自动复位姿态）。
3. 严格区分 `bug`（契约/安全缺陷）、`strategy`（策略弱/震荡卡死）与 `env_variance`（正常环境波动），
   普通单次 `Replan` 只进流水账不刷屏异常榜。
4. 每份异常包附 `git_commit`、`world_snapshot_id`、运行配置与 `http_tape` 切片，支持离线确定性回放。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from ..cardhit import card_hit
from ..runtime import EnvBlocked, State, _inv_fingerprint
from ..skills.furnace_lease import SMELTING_STATIONS
from ..skills.items import AIR, bare
from ..skills.world_memo import memo_for
from ..skills.mine_shelter import mine_shelter_at_stance
from ..skills.sightline import block_cell
from .draft_scores import ADVANCEMENT_SCORES_V2
from .goals import GOALS, GoalSpec, diagnose_goal_gap, is_goal_achieved, normalize_goal_ids
from .tape import TapeRecorder

# 本地靶场 /advancements 返回 0 时的背包里程碑代理判据（与服务端真实进度分列展示，绝不混同）
_ITEM_MILESTONES: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("story/mine_stone", ("cobblestone", "cobbled_deepslate"), 5),
    ("story/upgrade_tools", ("stone_pickaxe",), 5),
    ("story/smelt_iron", ("iron_ingot",), 5),
    ("story/iron_tools", ("iron_pickaxe",), 5),
    ("story/obtain_armor", ("iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots"), 5),
    ("story/lava_bucket", ("lava_bucket",), 15),
    ("story/form_obsidian", ("obsidian",), 15),
    ("story/mine_diamond", ("diamond",), 15),
    ("story/shiny_gear", ("diamond_helmet", "diamond_chestplate", "diamond_leggings", "diamond_boots"), 60),
)

_SEVERITY_RANK = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}
_DISPATCH_IDLE_STALL_S = 60.0

# 站位/工况前置未确认类环境变量：属于局部作业站位或本地前置准备问题，不等于真实资源枯竭（如 wood / exposed_iron / plantable_seed）
_STANCE_ONLY_ENV_PREDICATES: frozenset[str] = frozenset({
    "dry_work_stand",
    "unconfirmed_work_stand",
    "reachable_stone_mining_site",
    "safe_scout_stand",
    "planting_preparation",
    "reachable_planting_plot",
})

_MOB_COMBAT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("skeleton", ("skeleton",)),
    ("stray", ("stray",)),
    ("bogged", ("bogged",)),
    ("zombie", ("zombie",)),
    ("husk", ("husk",)),
    ("drowned", ("drowned",)),
    ("creeper", ("creeper",)),
    ("cave_spider", ("cave_spider", "cave spider")),
    ("spider", ("spider",)),
    ("enderman", ("enderman",)),
    ("witch", ("witch",)),
    ("slime", ("slime",)),
    ("phantom", ("phantom",)),
    ("pillager", ("pillager",)),
    ("vindicator", ("vindicator",)),
    ("blaze", ("blaze",)),
    ("ghast", ("ghast",)),
    ("piglin", ("piglin",)),
    ("hoglin", ("hoglin",)),
    ("wither", ("wither",)),
    ("guardian", ("guardian",)),
    ("magma", ("magma",)),
    ("silverfish", ("silverfish",)),
    ("arrow", ("arrow",)),
    ("fireball", ("fireball",)),
    ("explosion", ("explosion",)),
    ("magic", ("magic",)),
)


@dataclass(slots=True)
class _DispatchIdle:
    started: float
    scope: tuple[str, int]
    foot_cell: tuple[int, int, int]
    progress: tuple[int, int]
    inventory: Optional[dict]
    counts: Optional[dict[str, int]]
    hp: Optional[float]
    detail: dict
    incident: Optional[dict] = None


def _classify_death_incident(
    cause: str,
    state: State,
    active_skill: str,
    *,
    triggered_death_loop: bool,
) -> tuple[str, str, str, str, str]:
    """Classify a death event into (code, severity, category, bucket, custom_fingerprint)."""
    cause_str = (cause or "").strip()
    cause_low = cause_str.lower()
    skill_tag = (active_skill or "").strip() or "session"
    st = state.snapshot() if state is not None and hasattr(state, "snapshot") else {}

    bucket = ""
    is_env = False
    cleaned_drown = re.sub(r"\b(?:by|escape|fighting)\s+drowned\b", "", cause_low)
    if re.search(r"(?<![a-z])(?:world|void)", cause_low):
        bucket = "void"
        is_env = True
    elif re.search(r"(?<![a-z])lava", cause_low):
        bucket = "lava"
        is_env = True
    elif re.search(r"(?<![a-z])drown", cleaned_drown):
        bucket = "drown"
        is_env = True
    elif re.search(r"(?<![a-z])suffocat", cause_low):
        bucket = "suffocate"
        is_env = True
    elif any(
        p in cause_low
        for p in ("fell from a high", "fell off ", "fell while ", "hit the ground too hard", "fell too far")
    ) or bool(re.search(r"(?<![a-z])fall", cause_low)):
        bucket = "fall"
        is_env = True
    else:
        matched_mob = ""
        for kw, patterns in _MOB_COMBAT_KEYWORDS:
            if any(re.search(rf"(?<![a-z]){re.escape(pat)}", cause_low) for pat in patterns):
                matched_mob = kw
                break
        if matched_mob:
            bucket = f"mob:{matched_mob}"
            is_env = False
        else:
            is_generic = (not cause_low) or cause_low == "died" or cause_low.endswith(" died")
            raw_ox = st.get("oxygen")
            try:
                oxygen_val = float(20.0 if raw_ox is None else raw_ox)
            except (TypeError, ValueError):
                oxygen_val = 20.0
            underwater_distress = (st.get("submerged") is True) or (
                st.get("in_water") is True and (oxygen_val <= 0.0 or skill_tag == "surface_for_air")
            )
            if is_generic and underwater_distress:
                bucket = f"drown:{skill_tag}"
                is_env = True
            else:
                is_env = False
                if not cause_str:
                    bucket = f"unknown:{skill_tag}"
                elif cause_low == "died" or cause_low.endswith(" died"):
                    bucket = f"generic:{skill_tag}"
                else:
                    bucket = f"other:{hashlib.sha1(cause_low.encode('utf-8')).hexdigest()[:6]}"

    if triggered_death_loop:
        return ("DEATH_LOOP_TRIGGERED", "P0", "bug", bucket, f"DEATH_LOOP_TRIGGERED:{bucket}")
    if is_env:
        return ("FATAL_ENV_DEATH", "P0", "bug", bucket, f"FATAL_ENV_DEATH:{bucket}")
    return ("COMBAT_OR_MOB_DEATH", "P1", "strategy", bucket, f"COMBAT_OR_MOB_DEATH:{bucket}")

# 初赛公告参考额度口径与满场时长（用于报告额度占比与 8h 满场外推）
QUOTA_INPUT_TOKENS = 8_000_000
QUOTA_OUTPUT_TOKENS = 1_500_000
MATCH_DURATION_S = 8 * 3600


def _nonneg_float(val: Any) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) and x > 0.0 else 0.0


def _nonneg_int(val: Any) -> int:
    if isinstance(val, bool):
        return 0
    try:
        n = int(val)
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0


def compute_token_valuation(
    prompt_tokens: int,
    completion_tokens: int,
    elapsed_s: float,
    *,
    price_in_per_m: Optional[float] = None,
    price_out_per_m: Optional[float] = None,
) -> dict[str, Any]:
    """计算 token 花费的两种价值口径：初赛公告额度占比（含 8h 外推）与可选金额。"""
    p_tok = max(0, int(prompt_tokens))
    c_tok = max(0, int(completion_tokens))
    p_in = _nonneg_float(os.environ.get("LLM_PRICE_IN_PER_M", "0")) if price_in_per_m is None else max(0.0, price_in_per_m)
    p_out = _nonneg_float(os.environ.get("LLM_PRICE_OUT_PER_M", "0")) if price_out_per_m is None else max(0.0, price_out_per_m)

    in_quota_pct = p_tok / QUOTA_INPUT_TOKENS * 100.0
    out_quota_pct = c_tok / QUOTA_OUTPUT_TOKENS * 100.0

    has_8h = elapsed_s > 0.0
    scale_8h = (MATCH_DURATION_S / elapsed_s) if has_8h else 0.0
    proj_8h_in = round(p_tok * scale_8h) if has_8h else 0
    proj_8h_out = round(c_tok * scale_8h) if has_8h else 0
    proj_8h_in_pct = proj_8h_in / QUOTA_INPUT_TOKENS * 100.0
    proj_8h_out_pct = proj_8h_out / QUOTA_OUTPUT_TOKENS * 100.0

    has_price = (p_in > 0.0) or (p_out > 0.0)
    cost = (p_tok / 1_000_000.0) * p_in + (c_tok / 1_000_000.0) * p_out if has_price else 0.0
    proj_8h_cost = cost * scale_8h if (has_price and has_8h) else 0.0

    return {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": p_tok + c_tok,
        "in_quota_pct": in_quota_pct,
        "out_quota_pct": out_quota_pct,
        "has_8h": has_8h,
        "proj_8h_in": proj_8h_in,
        "proj_8h_out": proj_8h_out,
        "proj_8h_in_pct": proj_8h_in_pct,
        "proj_8h_out_pct": proj_8h_out_pct,
        "has_price": has_price,
        "price_in_per_m": p_in,
        "price_out_per_m": p_out,
        "cost": cost,
        "proj_8h_cost": proj_8h_cost,
    }


def _format_source_breakdown(counts: dict[str, int], unit: str) -> str:
    total = sum(counts.values())
    if total <= 0:
        return f"0 {unit}"
    ordered_keys = ["llm", "llm_fallback_rule", "rule"] + [
        k for k in sorted(counts) if k not in ("llm", "llm_fallback_rule", "rule") and counts[k] > 0
    ]
    parts = [
        f"`{k}` `{counts.get(k, 0)}` {unit} (`{counts.get(k, 0) / total * 100.0:.1f}%`)"
        for k in ordered_keys
    ]
    return f"共 `{total}` {unit}（" + " · ".join(parts) + "）"


def _skill_args_key(skill_name: str, args: Optional[Mapping[str, Any]]) -> str:
    return f"{skill_name}:{json.dumps(dict(args or {}), sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)}"


def git_provenance(cwd: Optional[str] = None) -> dict[str, Any]:
    work = cwd or os.path.dirname(os.path.abspath(__file__))
    info: dict[str, Any] = {"commit": "unknown", "branch": "unknown", "dirty": None}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=work, stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=work, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=work, stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["dirty"] = bool(dirty_out)
    except Exception:
        pass
    return info


class SoakObserver:
    """挂接在 `MainLoop` 上的运行记录与异常收敛核对器。"""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        tape: Optional[TapeRecorder] = None,
        world_snapshot_id: str = "unspecified",
        source: str = "local-target",
        sample_verify_rate: float = 0.0,
        stuck_steps: int = 12,
        replan_oscillation_threshold: int = 3,
        baseline_dir: Optional[str | Path] = None,
        run_meta: Optional[dict] = None,
        target_goal: Optional[str] = None,
        ledger: tuple[GoalSpec, ...] = GOALS,
    ):
        self.run_dir = Path(run_dir)
        self.incidents_dir = self.run_dir / "incidents"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.incidents_dir.mkdir(parents=True, exist_ok=True)
        self.timeline_path = self.run_dir / "timeline.jsonl"
        self.curve_path = self.run_dir / "progress_curve.jsonl"
        self.summary_path = self.run_dir / "summary.md"

        self.tape = tape
        self.world_snapshot_id = world_snapshot_id
        self.source = source
        self.sample_verify_rate = max(0.0, min(1.0, sample_verify_rate))
        self.stuck_steps = max(4, stuck_steps)
        self.replan_oscillation_threshold = max(2, replan_oscillation_threshold)
        self.baseline_dir = Path(baseline_dir) if baseline_dir else None
        self.git = git_provenance()
        self.run_meta = dict(run_meta or {})
        self.ledger: tuple[GoalSpec, ...] = tuple(ledger)
        self._ledger_map: dict[str, GoalSpec] = {g.id: g for g in self.ledger}
        meta_goal = self.run_meta.get("target_goal")
        # 聚焦目标可以是一个或多个（"a,b"）；多个表示同一轮一起追，每个未达成的目标各开一张 GOAL_MISS
        self.target_goals: tuple[str, ...] = normalize_goal_ids(
            target_goal if target_goal is not None else meta_goal
        )
        self.target_goal: Optional[str] = ",".join(self.target_goals) or None
        if self.target_goal is not None:
            self.run_meta.setdefault("target_goal", self.target_goal)
        self.started_at = time.time()
        self.started_mono = time.monotonic()

        self._recent_steps: deque[dict] = deque(maxlen=20)
        self._stuck_window: deque[tuple[list[float], dict[str, int]]] = deque(maxlen=self.stuck_steps)
        self._dispatch_idle: Optional[_DispatchIdle] = None
        self._goal_failures: dict[str, deque[float]] = {}
        self._session_interruptions: dict[tuple[str, str], deque[list[Any]]] = {}
        self._incidents: dict[str, dict] = {}
        self._incident_seq = 0
        self._skill_ctx: Optional[dict] = None
        self._last_skill_snapshots: dict[str, tuple[dict, list[dict]]] = {}
        self._last_replan: Optional[dict[str, Any]] = None
        self._decision_history: deque[dict[str, Any]] = deque(maxlen=30)
        self._pre_death_status: Optional[tuple[float, dict[str, Any]]] = None

        self.skill_stats: dict[str, dict[str, int]] = {}
        self.skill_elapsed_s: dict[str, float] = {}
        self.skill_arg_stats: dict[str, dict[str, Any]] = {}
        self.env_variance_counts: dict[str, int] = {}
        self.environment_blocked_goals: dict[str, dict[str, str]] = {}
        self.decision_sources: dict[str, int] = {}
        self.step_sources: dict[str, int] = {}
        self.objective_decisions: list[dict[str, Any]] = []
        self.objective_sources: dict[str, int] = {}
        self.objective_llm_latencies_ms: list[float] = []
        self.llm_latencies_ms: list[float] = []
        self.llm_fallbacks = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.deaths_count = 0
        self.respawn_ms_samples: list[float] = []
        self.keep_inventory_inferred: Optional[bool] = None

        self.server_advancements: dict[str, float] = {}
        self.inferred_milestones: dict[str, float] = {}
        self.goals_reached: dict[str, float] = {}
        self.curve_points: list[dict] = []

    def _elapsed_s(self) -> float:
        return round(time.monotonic() - self.started_mono, 1)

    def _append_jsonl(self, path: Path, row: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- 主循环生命周期钩子 --------------------------------------------
    def on_run_start(self, state: State) -> None:
        self._append_jsonl(self.timeline_path, {
            "event": "run_start",
            "t": round(time.time(), 3),
            "source": self.source,
            "git": self.git,
            "world_snapshot_id": self.world_snapshot_id,
            "meta": self.run_meta,
            "pos": state.pos,
        })
        self.on_progress_tick(state, client=None, force=True)
        self.write_summary()

    def _ensure_skill_arg_entry(self, skill_name: str, args_dict: dict[str, Any]) -> dict[str, Any]:
        arg_key = _skill_args_key(skill_name, args_dict)
        return self.skill_arg_stats.setdefault(arg_key, {
            "skill": skill_name,
            "args": copy.deepcopy(args_dict),
            "started": 0,
            "ok": 0,
            "replan": 0,
            "env_blocked": 0,
            "total_elapsed_s": 0.0,
        })

    def on_dispatch_idle(
        self, state: State, *, foot_cell: tuple[int, int, int], reason: str,
        goal_id: Optional[str], wake_on: Optional[str], deadline_mono: Optional[float],
        deadline_tod: Optional[int], environment: Optional[EnvBlocked],
    ) -> None:
        now = time.monotonic()
        if deadline_tod is not None or (wake_on == "safe_mode_elapsed" and deadline_mono is not None):
            self.end_dispatch_idle(state, wake_on or "scheduled_wait")
            return

        # Only existing observations count. Planner reason churn and a ticking cooldown are not progress.
        scope = state.world_scope()
        progress = len(self.goals_reached), len(self.server_advancements)
        inventory = None if state.inventory_dirty else state.inventory
        hp = state.hp if wake_on == "health_recovered" else None
        idle = self._dispatch_idle
        if idle is not None:
            if (
                scope != idle.scope or foot_cell != idle.foot_cell or progress != idle.progress
                or (hp is not None and idle.hp is not None and hp > idle.hp)
            ):
                self.end_dispatch_idle(state, "observed_progress")
                idle = None
            elif inventory is not None and inventory is not idle.inventory:
                counts = idle.counts if inventory == idle.inventory else _inv_fingerprint(inventory)
                if idle.counts is not None and counts != idle.counts:
                    self.end_dispatch_idle(state, "observed_progress")
                    idle = None
                else:
                    idle.inventory, idle.counts = inventory, counts

        if idle is None:
            self._dispatch_idle = _DispatchIdle(
                now, scope, foot_cell, progress, inventory, _inv_fingerprint(inventory), hp, {
                    "started_elapsed_s": round(now - self.started_mono, 1),
                    "dimension": scope[0],
                    "foot_cell": list(foot_cell),
                    "goal_id": goal_id,
                    "reason": reason,
                    "wake_on": wake_on,
                    "wait_until_elapsed_s": (
                        round(deadline_mono - self.started_mono, 1) if deadline_mono is not None else None
                    ),
                    "environment": environment.evidence() if environment is not None else None,
                },
            )
        elif idle.incident is None and now - idle.started >= _DISPATCH_IDLE_STALL_S:
            self._record_dispatch_idle_stall(idle, state, now)

    def _record_dispatch_idle_stall(
        self, idle: _DispatchIdle, state: State, now: float, end_reason: Optional[str] = None,
    ) -> None:
        idle.detail["duration_s"] = round(now - idle.started, 1)
        idle.detail["end_reason"] = end_reason
        if idle.incident is None:
            idle.incident = self._report_incident(
                code="DISPATCH_IDLE_STALL", severity="P1", category="strategy",
                title=f"连续 {_DISPATCH_IDLE_STALL_S:g}s 无技能派发且无可核验进展",
                detail=idle.detail, state=state, outcome="stuck",
                custom_fingerprint=f"DISPATCH_IDLE_STALL:{idle.started}",
                tape_slice=self.tape.recent(30) if self.tape is not None else None,
            )
            card_hit("C-257", "已连接且无派发无进展达到 60 秒，生成异常包")
        else:
            idle.incident["last_seen_s"] = round(now - self.started_mono, 1)
            Path(idle.incident["path"]).write_text(
                json.dumps(idle.incident, ensure_ascii=False, indent=2), encoding="utf-8",
            )

    def end_dispatch_idle(self, state: State, reason: str) -> None:
        idle, self._dispatch_idle = self._dispatch_idle, None
        if idle is not None:
            now = time.monotonic()
            if now - idle.started >= _DISPATCH_IDLE_STALL_S:
                self._record_dispatch_idle_stall(idle, state, now, end_reason=reason)

    def on_skill_start(self, skill, plan_source: str, reason: str, state: State) -> dict[str, int]:
        self.end_dispatch_idle(state, "skill_start")
        self._pre_death_status = None
        st = state.snapshot()
        inv = copy.deepcopy(state.inventory)
        fp = _inv_fingerprint(inv) or {}
        if self.tape is not None:
            self.tape.begin_skill_slice()
        args_dict = dict(getattr(skill, "args", None) or {})
        self._skill_ctx = {
            "skill": skill.name,
            "goal": skill.goal,
            "args": copy.deepcopy(args_dict),
            "plan_source": plan_source,
            "reason": reason,
            "started_elapsed_s": self._elapsed_s(),
            "initial_status": st,
            "initial_inventory": inv,
            "before_counts": fp,
            "pre_sneaking": bool(st.get("sneaking", False)),
            "pre_blocking": bool(st.get("blocking", False)),
            "steps": 0,
        }
        if skill.name == "mine_diamond" and (mine := mine_shelter_at_stance(state, st)) is not None:
            self._skill_ctx["sealed_mine_before"] = (mine["scope"], mine["pos"], len(mine["mine_cells"]))
        stat = self.skill_stats.setdefault(skill.name, {"started": 0, "ok": 0, "replan": 0, "budget_stopped": 0, "bug": 0})
        stat["started"] += 1
        arg_entry = self._ensure_skill_arg_entry(skill.name, args_dict)
        arg_entry["started"] += 1
        self.decision_sources[plan_source] = self.decision_sources.get(plan_source, 0) + 1
        chest_context = {}
        if skill.name == "manage_camp_chest" and st.get("pos"):
            chests = memo_for(state).chest_records(dimension=state.world_scope()[0], origin=st["pos"], max_dist=64.0)
            chest_context["nearby_chests"] = [
                {key: row[key] for key in ("pos", "cells", "dimension", "role", "distance", "items")}
                for row in chests
            ]
        self._append_jsonl(self.timeline_path, {
            "event": "skill_start",
            "elapsed_s": self._elapsed_s(),
            "skill": skill.name,
            "args": skill.args,
            "source": plan_source,
            "reason": reason,
            "pos": state.pos,
            **chest_context,
        })
        return fp

    def on_reach_fallback(self, record: dict) -> None:
        self._append_jsonl(self.timeline_path, {
            "event": "reach_fallback", "elapsed_s": self._elapsed_s(), **record,
        })

    def on_brake_response(self, record: dict) -> None:
        self._append_jsonl(self.timeline_path, {
            "event": "brake_response", "elapsed_s": self._elapsed_s(), **record["result"],
        })

    def on_idle_filler(self, record: dict) -> None:
        self._append_jsonl(self.timeline_path, {
            "event": record["op"], "elapsed_s": self._elapsed_s(), **record["result"],
        })

    def on_idle_reason(self, reason: str, detail: str) -> None:
        self._append_jsonl(self.timeline_path, {
            "event": "idle_reason", "elapsed_s": self._elapsed_s(), "reason": reason, "detail": detail,
        })

    def on_relocate_none(self, record: dict) -> None:
        self._append_jsonl(self.timeline_path, {
            "event": record["op"], "elapsed_s": self._elapsed_s(), **record["result"],
        })

    def on_step(self, skill, record: Optional[dict], state: State, client=None) -> None:
        if self._skill_ctx is not None:
            self._skill_ctx["steps"] += 1
        plan_source = str((self._skill_ctx or {}).get("plan_source") or "rule")
        self.step_sources[plan_source] = self.step_sources.get(plan_source, 0) + 1
        rec_copy = copy.deepcopy(record or {})
        step_row = {
            "event": "step",
            "elapsed_s": self._elapsed_s(),
            "skill": skill.name,
            "source": plan_source,
            "op": rec_copy.get("op"),
            "pos": state.pos,
            "hp": state.hp,
            "food": state.st.get("food"),
            "record": rec_copy,
        }
        self._recent_steps.append(step_row)
        self._append_jsonl(self.timeline_path, step_row)

        # 1) 零额外 RTT 动作返回值检查
        self._check_step_cheap(skill, rec_copy, state, client=client)

        # 2) 连续无进展卡死检测
        # 主动等待打断连续作业窗口，恢复行动后重新累计。
        if step_row["op"] == "shelter_wait":
            self._stuck_window.clear()
            card_hit("C-641", "避难所原地等待中断无进展计数")
            if skill.name == "night_shelter":
                card_hit("C-655", "夜间避险等待步跳过无进展检测并重置窗口")
            return
        if step_row["op"] == "window_view" and self._is_active_furnace_poll(step_row):
            self._stuck_window.clear()
            card_hit("C-641", "炉窗报告燃烧或同炉进展，中断无进展计数")
            return

        fp = _inv_fingerprint(state.inventory) or {}
        self._stuck_window.append((list(state.pos), fp))
        if len(self._stuck_window) >= self.stuck_steps:
            p0, fp0 = self._stuck_window[0]
            max_disp = max(math.dist(p0, px) for px, _ in self._stuck_window)
            inv_changed = any(fpx != fp0 for _, fpx in self._stuck_window)
            if max_disp < 0.8 and not inv_changed:
                self._stuck_window.clear()
                self._report_incident(
                    code="STUCK_NO_PROGRESS",
                    severity="P1",
                    category="strategy",
                    title=f"连续 {self.stuck_steps} 步位移 <0.8 格且背包无变化",
                    detail={"skill": skill.name, "pos": state.pos, "max_displacement": round(max_disp, 2)},
                    state=state,
                    outcome="stuck",
                )

    def _is_active_furnace_poll(self, step: dict) -> bool:
        record = step["record"]
        view = record.get("result")
        if not isinstance(view, dict):
            return False
        kind = bare(view.get("window"))
        if kind not in SMELTING_STATIONS:
            return False
        info = view.get("info")
        if isinstance(info, dict) and info.get("burning") is True:
            return True

        # §4.9: same position, adjacent polls within the same skill run.
        target = record.get("target")
        if not isinstance(target, dict) or not target.get("pos") or len(self._recent_steps) < 2:
            return False
        if self._skill_ctx is not None and self._skill_ctx["steps"] == 1:
            return False
        previous = self._recent_steps[-2]
        if previous["op"] != "window_view" or previous["skill"] != step["skill"]:
            return False
        prev_record = previous["record"]
        prev_view = prev_record.get("result")
        if (prev_record.get("target") != target or not isinstance(prev_view, dict)
                or bare(prev_view.get("window")) != kind):
            return False
        sections = view.get("sections")
        prev_sections = prev_view.get("sections")
        if not isinstance(sections, dict) or not isinstance(prev_sections, dict):
            return False

        prev_info = prev_view.get("info")
        if sections.get("input") and isinstance(info, dict) and isinstance(prev_info, dict):
            progress, prev_progress = info.get("progress"), prev_info.get("progress")
            if (type(progress) in (int, float) and type(prev_progress) in (int, float)
                    and progress > prev_progress):
                return True
            fuel, prev_fuel = info.get("fuel_left"), prev_info.get("fuel_left")
            if type(fuel) in (int, float) and type(prev_fuel) in (int, float) and 0 < fuel < prev_fuel:
                return True

        output, prev_output = sections.get("output"), prev_sections.get("output")
        if not isinstance(output, list) or not isinstance(prev_output, list):
            return False
        if (output and not isinstance(output[0], dict)) or (prev_output and not isinstance(prev_output[0], dict)):
            return False
        count = output[0].get("count") if output else 0
        prev_count = prev_output[0].get("count") if prev_output else 0
        return type(count) is int and type(prev_count) is int and count != prev_count

    def _check_step_cheap(self, skill, rec_obj: dict, state: State, client=None) -> None:
        op = rec_obj.get("op")
        res = rec_obj.get("result")
        if not isinstance(res, dict):
            return

        if op == "dig" and (warning := res.get("warning")):
            discard_warning = warning == "no proper tool: block drops nothing" and rec_obj.get("collect") is False
            dug = bare(res.get("dug"))
            ignored = False
            if discard_warning and dug in ("snow", "snow_block"):
                ignored = True
                if dug == "snow_block":
                    card_hit("C-1094", "清除雪块不拾取，免报无掉落的工具告警")
                else:
                    card_hit("C-876", "清雪不拾取，免报无掉落的工具告警")
            elif discard_warning and skill.name == "night_shelter" and dug and isinstance(pos := rec_obj.get("pos"), list):
                shelter = state.get_sealed_shelter()
                if (shelter and shelter.get("kind") == "surface_box" and shelter.get("opening")
                        and shelter["exit_plan"]["placed"].get(tuple(pos)) == dug):
                    ignored = True
                    card_hit("C-1171", "围盒拆除自放方块不拾取，免报无掉落的工具告警")
            if not ignored:
                self._report_incident(
                    code="DIG_TOOL_WARNING",
                    severity="P2",
                    category="strategy",
                    title=f"挖掘带服务端工具告警: {warning}",
                    detail={"pos": rec_obj.get("pos"), "dug": res.get("dug"), "warning": warning},
                    state=state,
                    outcome="running",
                )
                return

        if op == "move_to" and isinstance(rec_obj.get("pos"), list) and isinstance(res.get("pos"), list):
            tx, _, tz = rec_obj["pos"][0], rec_obj["pos"][1], rec_obj["pos"][2]
            rx, _, rz = res["pos"][0], res["pos"][1], res["pos"][2]
            horiz = math.hypot(rx - tx, rz - tz)
            if horiz > 6.0:
                self._report_incident(
                    code="MOVE_RANGE_SHORTFALL",
                    severity="P2",
                    category="bug",
                    title=f"move_to 返回成功但水平距目标仍差 {horiz:.1f} 格",
                    detail={"target": rec_obj.get("pos"), "actual": res.get("pos"), "horiz_err": round(horiz, 2)},
                    state=state,
                    outcome="running",
                )

        # 低频抽样复核（默认 0%，仅在显式开启 --sample-verify 时偶发调用 get_block）
        if (
            client is not None
            and self.sample_verify_rate > 0
            and op == "dig"
            and isinstance(rec_obj.get("pos"), list)
            and random.random() < self.sample_verify_rate
        ):
            try:
                bname = bare(client.get_block(rec_obj["pos"]).get("name", ""))
                if bname and bname not in AIR and bname not in ("water", "lava", "sand", "gravel"):
                    self._report_incident(
                        code="GHOST_DIG_ROLLBACK",
                        severity="P1",
                        category="bug",
                        title=f"dig 返回成功但抽样复核方块仍为 {bname}",
                        detail={"pos": rec_obj["pos"], "remaining_block": bname},
                        state=state,
                        outcome="running",
                    )
            except Exception:
                pass

    def on_skill_end(
        self,
        skill,
        outcome: str,
        state: State,
        *,
        error_code: str = "",
        error_msg: str = "",
        died_or_disconnected: bool = False,
        environment: Optional[EnvBlocked] = None,
        environment_recovery: bool = False,
    ) -> None:
        tape_slice = self.tape.end_skill_slice() if self.tape is not None else []
        had_start_ctx = self._skill_ctx is not None
        now_elapsed = self._elapsed_s()
        ctx = self._skill_ctx or {"skill": skill.name, "args": dict(skill.args), "before_counts": {}}
        ctx["outcome"] = outcome
        started_el = ctx.get("started_elapsed_s")
        skill_dt = max(0.0, round(now_elapsed - float(started_el), 2)) if started_el is not None else 0.0
        self.skill_elapsed_s[skill.name] = round(self.skill_elapsed_s.get(skill.name, 0.0) + skill_dt, 2)

        raw_args = ctx.get("args") if ctx.get("args") is not None else getattr(skill, "args", None)
        args_dict = dict(raw_args or {})
        arg_entry = self._ensure_skill_arg_entry(skill.name, args_dict)
        if not had_start_ctx:
            arg_entry["started"] += 1
        arg_entry["total_elapsed_s"] = round(float(arg_entry.get("total_elapsed_s", 0.0)) + skill_dt, 2)

        stat = self.skill_stats.setdefault(skill.name, {"started": 0, "ok": 0, "replan": 0, "budget_stopped": 0, "bug": 0})

        post_err = error_msg if outcome == "postcondition_failed" else ""

        self._decision_history.append({
            "elapsed_s": now_elapsed,
            "skill": skill.name,
            "args": copy.deepcopy(args_dict),
            "source": str(ctx.get("plan_source") or "rule"),
            "reason": str(ctx.get("reason") or ""),
            "outcome": outcome,
            "error_code": error_code,
            "error_msg": error_msg[:200],
            "steps": int(ctx.get("steps") or 0),
        })

        if outcome == "postcondition_failed":
            stat["bug"] += 1
            self._report_incident(
                code="SKILL_POSTCONDITION_FAIL",
                severity="P1",
                category="bug",
                title=post_err,
                detail={"skill": skill.name, "args": skill.args},
                state=state,
                outcome=outcome,
                skill_ctx=ctx,
                tape_slice=tape_slice,
            )
        elif outcome == "completed":
            stat["ok"] += 1
            arg_entry["ok"] += 1
            if (before := ctx.get("sealed_mine_before")) is not None:
                # A confirmed multi-tread extension is productive, not a repeated empty dispatch.
                if (block_cell(state.pos)[1] <= block_cell(ctx["initial_status"]["pos"])[1] - 2
                        and (mine := mine_shelter_at_stance(state)) is not None
                        and (mine["scope"], mine["pos"]) == before[:2]
                        and len(mine["mine_cells"]) >= before[2] + 2):
                    arg_entry["advancing_stair_batches"] = arg_entry.get("advancing_stair_batches", 0) + 1
                    card_hit("C-1154", "异常统计区分实推多阶采钻批次与重复空转")
            # 经后置判据确认的成功打断该目标的连续失败与断线累计，其他目标/技能历史保持不变。
            self._goal_failures.pop(skill.goal, None)
            for intr_key in [k for k in self._session_interruptions if k[0] == skill.name]:
                del self._session_interruptions[intr_key]
        elif outcome == "budget_stopped":
            # 外层运行预算只说明未继续执行，不能判定技能失败；保留流水与姿态核对。
            stat["budget_stopped"] += 1
        elif outcome == "action_busy":
            key = f"{skill.name}:{error_code or 'busy'}"
            self.env_variance_counts[key] = self.env_variance_counts.get(key, 0) + 1
        elif outcome == "safety_preempted" and error_code == "void_risk":
            key = f"{skill.name}:void_landing_interruption"
            self.env_variance_counts[key] = self.env_variance_counts.get(key, 0) + 1
        elif outcome == "session_interrupted":
            now_m = time.monotonic()
            err_tag = error_code or "session_interrupted"
            iq = self._session_interruptions.setdefault(
                (skill.name, err_tag),
                deque(maxlen=max(10, self.replan_oscillation_threshold)),
            )
            iq.append([now_m, False])
            recent_interrupts = [entry for entry in iq if now_m - entry[0] <= 180.0]
            if len(recent_interrupts) < self.replan_oscillation_threshold:
                key = f"{skill.name}:{err_tag}"
                self.env_variance_counts[key] = self.env_variance_counts.get(key, 0) + 1
            else:
                q = self._goal_failures.setdefault(
                    skill.goal, deque(maxlen=max(10, self.replan_oscillation_threshold))
                )
                for entry in recent_interrupts[:-1]:
                    if not entry[1]:
                        q.append(entry[0])
                        entry[1] = True
                recent_interrupts[-1][1] = True
                self._record_replan_failure(
                    skill, outcome, error_code, error_msg, state, ctx, tape_slice,
                    stat=stat, arg_entry=arg_entry, now_elapsed=now_elapsed,
                    environment_recovery=environment_recovery, now_m=now_m,
                )
        elif environment is not None:
            key = f"{skill.name}:env_blocked"
            self.env_variance_counts[key] = self.env_variance_counts.get(key, 0) + 1
            arg_entry["env_blocked"] += 1
            if environment.missing_predicate not in _STANCE_ONLY_ENV_PREDICATES:
                self._goal_failures.pop(skill.goal, None)
        else:
            self._record_replan_failure(
                skill, outcome, error_code, error_msg, state, ctx, tape_slice,
                stat=stat, arg_entry=arg_entry, now_elapsed=now_elapsed,
                environment_recovery=environment_recovery,
            )

        self._last_skill_snapshots[skill.name] = (copy.deepcopy(ctx), copy.deepcopy(tape_slice))

        # 姿态泄漏检查：仅在未死亡、未断线的正常结束或软中断时核对（规范 §4.11 重生自动复位姿态）
        if not died_or_disconnected and state.st.get("alive", True):
             leaked_sneak = bool(state.st.get("sneaking", False)) and not ctx.get("pre_sneaking", False)
             leaked_block = bool(state.st.get("blocking", False)) and not ctx.get("pre_blocking", False)
             if leaked_sneak or leaked_block:
                 stat["bug"] += 1
                 self._report_incident(
                     code="POSTURE_LEAK",
                     severity="P1",
                     category="bug",
                     title=f"技能 {skill.name} 结束后姿态未复位 (sneaking={leaked_sneak}, blocking={leaked_block})",
                     detail={"skill": skill.name, "outcome": outcome},
                     state=state,
                     outcome=outcome,
                     skill_ctx=ctx,
                     tape_slice=tape_slice,
                 )

        self._append_jsonl(self.timeline_path, {
            "event": "skill_end",
            "elapsed_s": self._elapsed_s(),
            "skill": skill.name,
            "outcome": outcome,
            "error_code": error_code,
            "error_msg": error_msg[:200],
            "postcondition_error": post_err,
            **({"environment": environment.evidence()} if environment is not None else {}),
            **({"environment_recovery": True} if environment_recovery else {}),
        })
        self._pre_death_status = (
            (now_elapsed, state.snapshot())
            if (died_or_disconnected or not state.st.get("alive", True))
            else None
        )
        self._skill_ctx = None
        self.write_summary()

    def _record_replan_failure(
        self,
        skill,
        outcome: str,
        error_code: str,
        error_msg: str,
        state: State,
        ctx: dict,
        tape_slice: list[dict],
        *,
        stat: dict[str, int],
        arg_entry: dict[str, Any],
        now_elapsed: float,
        environment_recovery: bool = False,
        now_m: Optional[float] = None,
    ) -> None:
        stat["replan"] += 1
        arg_entry["replan"] += 1
        if outcome in ("replan", "session_interrupted"):
            self._last_replan = {
                "skill": skill.name,
                "args": dict(skill.args),
                "error_code": error_code,
                "error_msg": error_msg[:200],
                "elapsed_s": now_elapsed,
            }
        self._classify_skill_failure(
            skill, outcome, error_code, error_msg, state, ctx, tape_slice,
            environment_recovery=environment_recovery, now_m=now_m,
        )

    def _classify_skill_failure(
        self,
        skill,
        outcome: str,
        error_code: str,
        error_msg: str,
        state: State,
        ctx: dict,
        tape_slice: list[dict],
        *,
        environment_recovery: bool = False,
        now_m: Optional[float] = None,
    ) -> None:
        if outcome in ("fatal", "unexpected_exception") or error_code in ("bad_args", "unknown_api"):
            self._report_incident(
                code="CONTRACT_OR_FATAL_ERROR",
                severity="P0",
                category="bug",
                title=f"{skill.name} 触发接口契约或致命异常 ({error_code or outcome})",
                detail={"error_code": error_code, "message": error_msg},
                state=state,
                outcome=outcome,
                api_error_code=error_code,
                skill_ctx=ctx,
                tape_slice=tape_slice,
            )
            return

        # 常见单次环境波动：记入波动计数，只有短时间反复撞同一目标才升级为震荡问题单
        variance_key = f"{skill.name}:{error_code or outcome}"
        self.env_variance_counts[variance_key] = self.env_variance_counts.get(variance_key, 0) + 1
        if environment_recovery and skill.name == "scout_island" and error_code in ("path_not_found", "stalled"):
            self._goal_failures.pop(skill.goal, None)
            return
        now_m = time.monotonic() if now_m is None else now_m
        q = self._goal_failures.setdefault(
            skill.goal, deque(maxlen=max(10, self.replan_oscillation_threshold))
        )
        q.append(now_m)
        recent_n = sum(1 for t in q if now_m - t <= 180.0)
        if recent_n >= self.replan_oscillation_threshold:
            self._report_incident(
                code="REPLAN_OSCILLATION",
                severity="P2",
                category="strategy",
                title=f"目标 {skill.goal} 在 180s 内连续失败 {recent_n} 次 ({error_code or error_msg[:60]})",
                detail={"goal": skill.goal, "recent_failures": recent_n, "last_error": error_msg},
                state=state,
                outcome=outcome,
                api_error_code=error_code,
                skill_ctx=ctx,
                tape_slice=tape_slice,
            )

    def _resolve_death_active_skill(self, respawn_ms: float) -> str:
        if self._skill_ctx:
            ctx_skill = str(self._skill_ctx.get("skill") or "").strip()
            if ctx_skill:
                return ctx_skill
        if self._decision_history:
            last = self._decision_history[-1]
            last_skill = str(last.get("skill") or "").strip()
            if last_skill:
                window_s = max(15.0, max(0.0, float(respawn_ms)) / 1000.0 + 10.0)
                if (self._elapsed_s() - float(last.get("elapsed_s") or 0.0)) <= window_s:
                    return last_skill
        return "session"

    def on_death_recovered(
        self,
        state: State,
        *,
        respawn_ms: float,
        cause: str,
        death_pos: Any,
        before_inv_fp: dict[str, int],
        after_inv_fp: dict[str, int],
        triggered_death_loop: bool = False,
    ) -> None:
        self.deaths_count += 1
        self.respawn_ms_samples.append(round(respawn_ms, 1))
        if before_inv_fp:
            kept = all(after_inv_fp.get(k, 0) >= v for k, v in before_inv_fp.items())
            self.keep_inventory_inferred = kept

        active_skill = self._resolve_death_active_skill(respawn_ms)
        pre_death = self._pre_death_status
        self._pre_death_status = None
        classify_state = state
        post_st = state.snapshot() if state is not None and hasattr(state, "snapshot") else {}
        if not (post_st.get("submerged") is True or post_st.get("in_water") is True) and pre_death is not None:
            pre_elapsed, pre_st = pre_death
            window_s = max(15.0, max(0.0, float(respawn_ms)) / 1000.0 + 10.0)
            if (self._elapsed_s() - pre_elapsed) <= window_s and (
                pre_st.get("submerged") is True or pre_st.get("in_water") is True
            ):
                classify_state = State(getattr(state, "config", None))
                classify_state.st = copy.deepcopy(pre_st)

        code, sev, cat, bucket, custom_fp = _classify_death_incident(
            cause,
            classify_state,
            active_skill,
            triggered_death_loop=triggered_death_loop,
        )

        self._append_jsonl(self.timeline_path, {
            "event": "death_recovered",
            "elapsed_s": self._elapsed_s(),
            "deaths_total": self.deaths_count,
            "respawn_ms": round(respawn_ms, 1),
            "cause": cause,
            "death_pos": death_pos,
            "respawn_pos": state.pos,
            "keep_inventory_inferred": self.keep_inventory_inferred,
            "in_safe_mode": state.in_safe_mode,
        })
        self._report_incident(
            code=code,
            severity=sev,
            category=cat,
            title=f"角色死亡并自愈重生: {cause or '原因未知'} (重生耗时 {respawn_ms:.0f}ms)",
            detail={
                "cause": cause,
                "cause_bucket": bucket,
                "active_skill": active_skill,
                "death_pos": death_pos,
                "respawn_pos": state.pos,
                "respawn_ms": round(respawn_ms, 1),
                "keep_inventory_inferred": self.keep_inventory_inferred,
                "deaths_in_60s": state.deaths_in(60),
            },
            state=state,
            outcome="death",
            custom_fingerprint=custom_fp,
        )
        self.write_summary()

    def on_relog_mob_clear(self, telemetry: dict) -> None:
        self._append_jsonl(self.timeline_path, {
            "event": "relog_mob_clear",
            "elapsed_s": self._elapsed_s(),
            **telemetry,
        })

    def on_llm_call(self, telemetry: dict) -> None:
        ms = float(telemetry.get("ms", 0.0))
        p_tok = _nonneg_int(telemetry.get("prompt_tokens"))
        c_tok = _nonneg_int(telemetry.get("completion_tokens"))
        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.llm_latencies_ms.append(ms)
        if not telemetry.get("ok"):
            self.llm_fallbacks += 1
            self._report_incident(
                code="LLM_INVALID_OR_TIMEOUT",
                severity="P3",
                category="strategy",
                title=f"LLM 未产出合法技能选择 ({ms:.0f}ms): {'; '.join(telemetry.get('errors') or [])[:100]}",
                detail=telemetry,
                state=State(),
                outcome="llm_fallback",
            )
        self._append_jsonl(self.timeline_path, {
            "event": "llm_call",
            "elapsed_s": self._elapsed_s(),
            **telemetry,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "cumulative_prompt_tokens": self.prompt_tokens,
            "cumulative_completion_tokens": self.completion_tokens,
            "cumulative_total_tokens": self.prompt_tokens + self.completion_tokens,
        })

    def on_objective_decision(self, telemetry: dict) -> None:
        src = str(telemetry.get("source") or "rule")
        ms = float(telemetry.get("ms", 0.0) or 0.0)
        p_tok = _nonneg_int(telemetry.get("prompt_tokens"))
        c_tok = _nonneg_int(telemetry.get("completion_tokens"))
        errors = [str(e) for e in (telemetry.get("errors") or [])]
        adopted = bool(telemetry.get("adopted", False))
        goal_id = telemetry.get("goal_id")
        replaced_goal_id = telemetry.get("replaced_goal_id")
        trigger = str(telemetry.get("trigger") or "unknown")

        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.objective_sources[src] = self.objective_sources.get(src, 0) + 1
        if src in ("llm", "llm_fallback_rule"):
            self.objective_llm_latencies_ms.append(ms)

        row = {
            "event": "objective_decision",
            "elapsed_s": self._elapsed_s(),
            "trigger": trigger,
            "source": src,
            "goal_id": goal_id,
            "budget_s": telemetry.get("budget_s"),
            "why": str(telemetry.get("why") or ""),
            "ms": round(ms, 1),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "cumulative_prompt_tokens": self.prompt_tokens,
            "cumulative_completion_tokens": self.completion_tokens,
            "cumulative_total_tokens": self.prompt_tokens + self.completion_tokens,
            "errors": errors,
            "adopted": adopted,
            "replaced_goal_id": replaced_goal_id,
        }
        if revalidated_for := telemetry.get("revalidated_for"):
            row["revalidated_for"] = list(revalidated_for)
        self.objective_decisions.append(row)
        self._append_jsonl(self.timeline_path, row)

    def update_goals_reached(self, state: State) -> dict[str, float]:
        elapsed = self._elapsed_s()
        for g in self.ledger:
            if g.id not in self.goals_reached and is_goal_achieved(g, state, self.server_advancements):
                self.goals_reached[g.id] = elapsed
        return self.goals_reached

    def on_progress_tick(self, state: State, client=None, *, force: bool = False) -> dict:
        self.update_goals_reached(state)
        elapsed = self._elapsed_s()
        if not force and self.curve_points and elapsed - self.curve_points[-1]["elapsed_s"] < 25.0:
            return self.curve_points[-1]

        if client is not None:
            try:
                adv = client.advancements(status="completed", include_recipes=False)
                for item in (adv.get("advancements") or []):
                    aid = item.get("id") if isinstance(item, dict) else None
                    if aid and aid not in self.server_advancements:
                        self.server_advancements[aid] = elapsed
            except Exception:
                pass

        self.update_goals_reached(state)

        for mid, items, _pts in _ITEM_MILESTONES:
            if mid not in self.inferred_milestones and any(state.count(it) >= 1 for it in items):
                self.inferred_milestones[mid] = elapsed

        srv_score = sum(ADVANCEMENT_SCORES_V2.get(aid, 0) for aid in self.server_advancements)
        inf_score = sum(pts for mid, _, pts in _ITEM_MILESTONES if mid in self.inferred_milestones)
        point = {
            "elapsed_s": elapsed,
            "deaths": self.deaths_count,
            "server_advancements": len(self.server_advancements),
            "server_score_v2": srv_score,
            "inferred_milestones": sorted(self.inferred_milestones),
            "inferred_score_v2": inf_score,
            "goals_reached": sorted(self.goals_reached),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
        self.curve_points.append(point)
        self._append_jsonl(self.curve_path, point)
        return point

    def _real_env_blocked_goals(self) -> dict[str, dict[str, str]]:
        """返回排除纯站位/工况未确认类环境变量后的真实环境阻塞目标映射。"""
        return {
            gid: ev
            for gid, ev in self.environment_blocked_goals.items()
            if isinstance(ev, Mapping) and ev.get("missing_predicate") not in _STANCE_ONLY_ENV_PREDICATES
        }

    def on_run_end(
        self, state: State, client=None, *, stop_reason: str = "",
        environment_blocked: Optional[Mapping[str, EnvBlocked]] = None,
    ) -> None:
        self.end_dispatch_idle(state, "run_end")
        self.on_progress_tick(state, client=client, force=True)
        self.update_goals_reached(state)
        reached_map = {gid: gid in self.goals_reached for gid in self.target_goals}
        target_reached = bool(self.target_goals) and all(reached_map.values())
        self.environment_blocked_goals = {
            gid: block.evidence() for gid, block in (environment_blocked or {}).items()
            if gid in reached_map and not reached_map[gid]
        }

        # 人工中断与接口长时间不可用都不是策略或代码问题，不派 GOAL_MISS 修单
        if stop_reason not in ("keyboard_interrupt", "transient_outage"):
            real_env_blocked = self._real_env_blocked_goals()
            for gid in self.target_goals:
                if not reached_map[gid] and gid not in real_env_blocked:
                    self._report_goal_miss(gid, state, stop_reason)
            self._report_proactive_anomalies(state, stop_reason)

        self._append_jsonl(self.timeline_path, {
            "event": "run_end",
            "elapsed_s": self._elapsed_s(),
            "stop_reason": stop_reason,
            "source": self.source,
            "deaths": self.deaths_count,
            "target_goal": self.target_goal,
            "target_goals": list(self.target_goals),
            "target_goals_reached": reached_map,
            "environment_blocked_goals": self.environment_blocked_goals,
            "target_goal_reached": target_reached,
            "target_goal_elapsed_s": (
                max(self.goals_reached[g] for g in self.target_goals) if target_reached else None
            ),
            "goals_reached": dict(self.goals_reached),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "decision_sources": dict(self.decision_sources),
            "step_sources": dict(self.step_sources),
            "objective_decisions": len(self.objective_decisions),
            "objective_sources": dict(self.objective_sources),
            "llm_calls": len(self.llm_latencies_ms),
            "llm_fallbacks": self.llm_fallbacks,
        })
        self.write_summary()

    def _report_goal_miss(self, gid: str, state: State, stop_reason: str) -> None:
        g = self._ledger_map.get(gid)
        gap = diagnose_goal_gap(g, state, self.server_advancements, self.ledger) if g is not None else None
        if g is not None and g.skill in self._last_skill_snapshots:
            saved_ctx, saved_tape = copy.deepcopy(self._last_skill_snapshots[g.skill])
        else:
            saved_ctx = {
                "skill": g.skill if g is not None else "session",
                "args": g.args_dict if g is not None else {},
                "initial_status": state.snapshot(),
                "initial_inventory": copy.deepcopy(state.inventory),
                "before_counts": _inv_fingerprint(state.inventory) or {},
            }
            saved_tape = []

        editable = list(g.editable_files) if g is not None else []
        co_targets = [x for x in self.target_goals if x != gid]
        budget_sum = sum(
            self._ledger_map[x].budget_s for x in self.target_goals if x in self._ledger_map
        )
        self._report_incident(
            code="GOAL_MISS",
            severity="P1",
            category="strategy",
            custom_fingerprint=f"GOAL_MISS:{gid}",
            title=f"目标 {gid}（{g.title if g else gid}）未在本轮预算内达成"
            + (f"（与 {', '.join(co_targets)} 同轮）" if co_targets else ""),
            detail={
                "goal_id": gid,
                "goal_title": g.title if g else gid,
                "tier": g.tier if g else "UNKNOWN",
                "score": g.score if g else 0,
                "budget_s": g.budget_s if g else 0.0,
                "elapsed_s": self._elapsed_s(),
                "stop_reason": stop_reason,
                # 同轮一起追的其他目标：缺口可能是互相抢材料/共享状态，而不是本目标技能本身
                "co_targets": co_targets,
                "co_targets_reached": [x for x in co_targets if x in self.goals_reached],
                "round_budget_sum_s": budget_sum,
                "completed_prereqs": gap["completed_prereqs"] if gap else [],
                "missing_prereqs": gap["missing_prereqs"] if gap else [],
                "bottleneck_goal_id": gap["bottleneck_goal_id"] if gap else gid,
                "bottleneck_skill": gap["bottleneck_skill"] if gap else (g.skill if g else None),
                "missing_items": gap["missing_items"] if gap else [],
                "summary": gap["summary"] if gap else f"未知目标 {gid}",
                "target_skill_started": bool(g and g.skill in self._last_skill_snapshots),
                "last_replan": copy.deepcopy(self._last_replan),
                "skill_stats": copy.deepcopy(self.skill_stats),
                "editable_files": editable,
            },
            extra_top_fields={
                "goal_id": gid,
                "editable_files": editable,
                "co_targets": co_targets,
            },
            state=state,
            outcome="goal_miss",
            skill_ctx=saved_ctx,
            tape_slice=saved_tape,
        )

    def _report_proactive_anomalies(self, state: State, stop_reason: str) -> None:
        if stop_reason in ("keyboard_interrupt", "transient_outage"):
            return

        tape_slice = self.tape.recent(30) if self.tape is not None else []
        real_env_blocked = self._real_env_blocked_goals()
        has_unreached_target = any(
            gid not in self.goals_reached and gid not in real_env_blocked
            for gid in self.target_goals
        )
        has_any_unreached_goal = any(
            gid not in self.goals_reached
            for gid in self.target_goals
        )

        # a) DISPATCH_STARVATION
        total_starts = sum(s["started"] for s in self.skill_stats.values())
        if self.target_goals and total_starts >= 10:
            llm_calls = len(self.llm_latencies_ms)
            fallback_rate = (self.llm_fallbacks / llm_calls) if llm_calls > 0 else 0.0
            for gid in self.target_goals:
                if gid in self.goals_reached or gid in real_env_blocked:
                    continue
                g = self._ledger_map.get(gid)
                target_skill = g.skill if g is not None else ""
                target_starts = self.skill_stats.get(target_skill, {}).get("started", 0) if target_skill else 0
                non_target_max = max(
                    (st["started"] for sname, st in self.skill_stats.items() if sname != target_skill),
                    default=0,
                )
                starved = (target_starts <= 2 or target_starts < total_starts * 0.15) and non_target_max >= 6
                llm_degraded = self.llm_fallbacks >= 5 and fallback_rate >= 0.35
                if starved or llm_degraded:
                    self._report_incident(
                        code="DISPATCH_STARVATION",
                        severity="P1",
                        category="strategy",
                        custom_fingerprint=f"DISPATCH_STARVATION:{gid}",
                        title=f"目标 {gid} 调度饥饿：主技能 {target_skill or 'unknown'} 启动 {target_starts}/{total_starts} 次",
                        detail={
                            "goal_id": gid,
                            "target_skill": target_skill,
                            "target_starts": target_starts,
                            "total_starts": total_starts,
                            "non_target_max_starts": non_target_max,
                            "llm_calls": llm_calls,
                            "llm_fallbacks": self.llm_fallbacks,
                            "fallback_rate": round(fallback_rate, 3),
                            "stop_reason": stop_reason,
                            "decision_sources": dict(self.decision_sources),
                            "skill_stats": copy.deepcopy(self.skill_stats),
                        },
                        extra_top_fields={"goal_id": gid, "editable_files": [], "proactive": True},
                        state=state,
                        outcome="dispatch_starvation",
                        skill_ctx={"skill": target_skill or "session", "args": {}},
                        tape_slice=tape_slice,
                    )

        # b) SKILL_SPAM_LOOP
        # 非物品配方参数类技能（如 gather_wood(count)、mine_stone(count)、scout_island(radius)）按技能名聚合，
        # 避免仅因数量/半径微调就把同一空转根因拆成多张慢速修单；合成类仍按 item 分开。
        spam_groups: dict[str, dict[str, Any]] = {}
        for entry in self.skill_arg_stats.values():
            sname = str(entry["skill"])
            args_dict = entry.get("args") or {}
            if sname in ("craft_gear", "craft_iron_gear", "craft_diamond_gear") and args_dict.get("item") is not None:
                group_key = _skill_args_key(sname, {"item": args_dict.get("item")})
                group_args: dict[str, Any] = copy.deepcopy(args_dict)
            else:
                group_key = sname
                group_args = copy.deepcopy(args_dict)
            grp = spam_groups.setdefault(group_key, {
                "skill": sname,
                "args": group_args,
                "args_variants": [],
                "started": 0,
                "ok": 0,
                "replan": 0,
                "env_blocked": 0,
                "total_elapsed_s": 0.0,
            })
            if args_dict and args_dict not in grp["args_variants"]:
                grp["args_variants"].append(copy.deepcopy(args_dict))
            advancing_stair_batches = int(entry.get("advancing_stair_batches", 0))
            grp["started"] += int(entry.get("started", 0)) - advancing_stair_batches
            grp["ok"] += int(entry.get("ok", 0)) - advancing_stair_batches
            grp["replan"] += int(entry.get("replan", 0))
            grp["env_blocked"] += int(entry.get("env_blocked", 0))
            grp["total_elapsed_s"] += float(entry.get("total_elapsed_s", 0.0))

        for group_key, entry in spam_groups.items():
            sname = str(entry["skill"])
            started = int(entry["started"])
            ok_count = int(entry["ok"])
            extreme_hard_floor = (
                (sname == "scout_island" and started >= 60)
                or (sname == "surface_for_air" and started >= 30)
            )
            # 只有真正多次成功却仍重复同技能/同物品调用（如 13 把石剑 / 129 原木）才算 SKILL_SPAM_LOOP，
            # 避免把“前置偶发失败重试 2~3 次后终于成功 1 次”的正常恢复流程误判为刷屏；
            # 但达到极端硬阈值（如 scout_island>=60 / surface_for_air>=30）时无论 ok 次数与 env_blocked 均触发。
            is_spam = (
                (sname == "craft_gear" and started >= 4 and ok_count >= 2)
                or (sname not in ("craft_gear", "scout_island") and started >= 8 and ok_count >= 2)
                or (sname == "scout_island" and started >= 20 and has_unreached_target)
                or extreme_hard_floor
            )
            if is_spam:
                item_sev = (
                    "P1"
                    if (has_unreached_target or (extreme_hard_floor and has_any_unreached_goal))
                    else "P2"
                )
                args_tag = hashlib.sha1(group_key.encode("utf-8")).hexdigest()[:6]
                variants = entry.get("args_variants") or []
                args_preview = json.dumps(
                    variants if len(variants) > 1 else entry["args"],
                    sort_keys=True,
                    ensure_ascii=False,
                )
                self._report_incident(
                    code="SKILL_SPAM_LOOP",
                    severity=item_sev,
                    category="strategy",
                    custom_fingerprint=f"SKILL_SPAM_LOOP:{sname}:{args_tag}",
                    title=f"技能 {sname} 重复空转 {started} 次 ({args_preview[:80]})",
                    detail={
                        "skill": sname,
                        "args": copy.deepcopy(entry["args"]),
                        "args_variants": copy.deepcopy(variants),
                        "started": started,
                        "ok": ok_count,
                        "replan": int(entry.get("replan", 0)),
                        "env_blocked": int(entry.get("env_blocked", 0)),
                        "total_elapsed_s": round(float(entry.get("total_elapsed_s", 0.0)), 2),
                        "has_unreached_target": has_unreached_target,
                        "stop_reason": stop_reason,
                    },
                    extra_top_fields={"editable_files": [], "proactive": True},
                    state=state,
                    outcome="skill_spam_loop",
                    skill_ctx={"skill": sname, "args": copy.deepcopy(entry["args"])},
                    tape_slice=tape_slice,
                )

        # c) API_BOTTLENECK_SLOW
        elapsed_now = self._elapsed_s()
        path_stats_fn = getattr(self.tape, "path_stats", None) if self.tape is not None else None
        if elapsed_now >= 60.0 and callable(path_stats_fn):
            raw_stats = path_stats_fn()
            if isinstance(raw_stats, Mapping):
                elapsed_ms = elapsed_now * 1000.0
                sorted_paths = sorted(
                    raw_stats.items(),
                    key=lambda kv: (-float(kv[1].get("total_ms", 0.0)), str(kv[0])),
                )
                for slow_path, st in sorted_paths:
                    total_ms = float(st.get("total_ms", 0.0))
                    ratio = total_ms / elapsed_ms
                    if total_ms >= 20_000.0 and ratio >= 0.30:
                        pct = round(ratio * 100.0, 1)
                        count = int(st.get("count", 0))
                        avg_ms = (
                            round(float(st["avg_ms"]), 1)
                            if "avg_ms" in st
                            else (round(total_ms / count, 1) if count > 0 else 0.0)
                        )
                        max_ms = round(float(st.get("max_ms", 0.0)), 1)
                        self._report_incident(
                            code="API_BOTTLENECK_SLOW",
                            severity="P2",
                            category="strategy",
                            custom_fingerprint=f"API_BOTTLENECK_SLOW:{slow_path}",
                            title=f"接口 /{str(slow_path).lstrip('/')} 累计耗时 {total_ms / 1000.0:.1f}s（占运行时长 {pct:.1f}%）",
                            detail={
                                "path": str(slow_path),
                                "count": count,
                                "ok": int(st.get("ok", 0)),
                                "errors": int(st.get("errors", 0)),
                                "total_ms": round(total_ms, 1),
                                "avg_ms": avg_ms,
                                "max_ms": max_ms,
                                "pct_of_elapsed": pct,
                                "elapsed_s": elapsed_now,
                                "stop_reason": stop_reason,
                            },
                            extra_top_fields={"editable_files": [], "proactive": True},
                            state=state,
                            outcome="api_bottleneck_slow",
                            skill_ctx={"skill": "session", "args": {}},
                            tape_slice=tape_slice,
                        )

    def build_episode_profile(self, state: Optional[State] = None) -> dict[str, Any]:
        """构建零额外 RTT 的全局运行剖面（深拷贝/只读安全）。"""
        elapsed_s = self._elapsed_s()

        skill_stats_copy: dict[str, dict[str, Any]] = {}
        for sname, st in self.skill_stats.items():
            row: dict[str, Any] = dict(st)
            row["elapsed_s"] = round(self.skill_elapsed_s.get(sname, 0.0), 2)
            skill_stats_copy[sname] = row

        repeated_candidates = [
            copy.deepcopy(entry)
            for entry in self.skill_arg_stats.values()
            if int(entry.get("started", 0)) >= 3
        ]
        repeated_candidates.sort(
            key=lambda entry: (
                -int(entry.get("started", 0)),
                -float(entry.get("total_elapsed_s", 0.0)),
                str(entry.get("skill", "")),
            )
        )
        repeated_skill_args = repeated_candidates[:8]

        http_stats: list[dict[str, Any]] = []
        path_stats_fn = getattr(self.tape, "path_stats", None) if self.tape is not None else None
        if callable(path_stats_fn):
            raw_stats = path_stats_fn()
            if isinstance(raw_stats, Mapping):
                for path, st in raw_stats.items():
                    count = int(st.get("count", 0))
                    total_ms_raw = float(st.get("total_ms", 0.0))
                    total_ms = round(total_ms_raw, 1)
                    avg_ms = (
                        round(float(st["avg_ms"]), 1)
                        if "avg_ms" in st
                        else (round(total_ms_raw / count, 1) if count > 0 else 0.0)
                    )
                    max_ms = round(float(st.get("max_ms", 0.0)), 1)
                    pct_of_elapsed = (
                        round(total_ms_raw / (elapsed_s * 1000.0) * 100.0, 1)
                        if elapsed_s > 0.0
                        else 0.0
                    )
                    http_stats.append({
                        "path": str(path),
                        "count": count,
                        "ok": int(st.get("ok", 0)),
                        "errors": int(st.get("errors", 0)),
                        "total_ms": total_ms,
                        "avg_ms": avg_ms,
                        "max_ms": max_ms,
                        "pct_of_elapsed": pct_of_elapsed,
                    })
                http_stats.sort(key=lambda item: (-item["total_ms"], -item["count"], item["path"]))
                http_stats = http_stats[:8]

        return {
            "elapsed_s": elapsed_s,
            "decision_sources": dict(self.decision_sources),
            "step_sources": dict(self.step_sources),
            "llm_calls": len(self.llm_latencies_ms),
            "llm_fallbacks": self.llm_fallbacks,
            "goals_reached": dict(self.goals_reached),
            "skill_stats": skill_stats_copy,
            "repeated_skill_args": repeated_skill_args,
            "http_stats": http_stats,
            "recent_decisions": copy.deepcopy(list(self._decision_history)[-15:]),
        }

    # ---- 去重立档与汇总看板 --------------------------------------------
    def _report_incident(
        self,
        *,
        code: str,
        severity: str,
        category: str,
        title: str,
        detail: dict,
        state: State,
        outcome: str,
        api_error_code: str = "",
        skill_ctx: Optional[dict] = None,
        tape_slice: Optional[list[dict]] = None,
        custom_fingerprint: Optional[str] = None,
        extra_top_fields: Optional[dict[str, Any]] = None,
    ) -> dict:
        ctx = skill_ctx or self._skill_ctx or {}
        skill_name = ctx.get("skill") or "session"
        if custom_fingerprint:
            fp = custom_fingerprint
        else:
            raw_fp = f"{code}|{category}|{skill_name}|{api_error_code}"
            fp = hashlib.sha1(raw_fp.encode("utf-8")).hexdigest()[:10]
        now_elapsed = self._elapsed_s()

        if fp in self._incidents:
            inc = self._incidents[fp]
            inc["count"] += 1
            inc["last_seen_s"] = now_elapsed
            inc["last_detail"] = detail
            inc["run_dir"] = str(self.run_dir)
            inc["episode_profile"] = self.build_episode_profile(state)
            if extra_top_fields:
                inc.update(extra_top_fields)
            Path(inc["path"]).write_text(json.dumps(inc, ensure_ascii=False, indent=2), encoding="utf-8")
            return inc

        self._incident_seq += 1
        inc_id = f"INC-{self._incident_seq:03d}"
        fname = f"{inc_id}-{severity}-{code.lower()}-{skill_name}.json"
        fpath = self.incidents_dir / fname
        tape_data = tape_slice
        if tape_data is None and self.tape is not None:
            tape_data = self.tape.current_skill_slice() or self.tape.recent(30)

        bundle: dict[str, Any] = {
            "id": inc_id,
            "incident_id": inc_id,
            "fingerprint": fp,
            "severity": severity,
            "category": category,  # "bug" | "strategy"
            "code": code,
            "skill": skill_name,
            "title": title,
            "count": 1,
            "first_seen_s": now_elapsed,
            "last_seen_s": now_elapsed,
            "source": self.source,
            "git": self.git,
            "world_snapshot_id": self.world_snapshot_id,
            "run_dir": str(self.run_dir),
            "run_meta": self.run_meta,
            "detail": detail,
            "last_detail": detail,
            "skill_context": {
                "skill": ctx.get("skill"),
                "args": ctx.get("args"),
                "outcome": outcome,
                "initial_status": ctx.get("initial_status"),
                "initial_inventory": ctx.get("initial_inventory"),
                "before_counts": ctx.get("before_counts"),
            },
            "state_snapshot": state.snapshot(),
            "inventory_fingerprint": _inv_fingerprint(state.inventory) or {},
            "recent_steps": list(self._recent_steps)[-15:],
            "recent_events": list(state.events)[-20:],
            "http_tape": tape_data or [],
            "episode_profile": self.build_episode_profile(state),
            "path": str(fpath),
        }
        if extra_top_fields:
            bundle.update(extra_top_fields)
        fpath.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
        self._incidents[fp] = bundle
        return bundle

    def _load_baseline_last_point(self) -> Optional[dict]:
        if not self.baseline_dir:
            return None
        p = self.baseline_dir / "progress_curve.jsonl"
        if not p.exists():
            return None
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return json.loads(lines[-1]) if lines else None

    def write_summary(self) -> str:
        last_pt = self.curve_points[-1] if self.curve_points else {}
        bugs = [x for x in self._incidents.values() if x["category"] == "bug"]
        strats = [x for x in self._incidents.values() if x["category"] == "strategy"]
        bugs.sort(key=lambda x: (_SEVERITY_RANK.get(x["severity"], 9), -x["count"]))
        strats.sort(key=lambda x: (_SEVERITY_RANK.get(x["severity"], 9), -x["count"]))

        reached_str = (
            "、".join(f"`{gid}` (`{t:.1f}s`)" for gid, t in self.goals_reached.items())
            if self.goals_reached
            else "暂无"
        )
        lines = [
            f"# 运行诊断与进度汇总（`{self.source}`）",
            "",
            f"- **Git 版本**：`{self.git['commit']}` (branch `{self.git['branch']}`, dirty=`{self.git['dirty']}`)",
            f"- **世界快照编号**：`{self.world_snapshot_id}` · **运行时长**：`{self._elapsed_s()}s`",
            f"- **死亡/重生**：`{self.deaths_count}` 次"
            + (f"（p50 重生耗时 `{statistics.median(self.respawn_ms_samples):.0f}ms`，推断 `keepInventory={self.keep_inventory_inferred}`）"
               if self.respawn_ms_samples else ""),
            f"- **服务端确认进度**：`{last_pt.get('server_advancements', 0)}` 项（v2 分值 `{last_pt.get('server_score_v2', 0)}`）",
            f"- **背包里程碑代理**：`{len(self.inferred_milestones)}` 项 `{sorted(self.inferred_milestones)}`（代理分值 `{last_pt.get('inferred_score_v2', 0)}`）",
            f"- **台账目标达成**：`{len(self.goals_reached)}` 项（{reached_str}）",
        ]
        for gid in self.target_goals:
            label = "本轮聚焦目标" if len(self.target_goals) == 1 else f"本轮聚焦目标（同轮 {len(self.target_goals)} 个）"
            if gid in self.goals_reached:
                lines.append(f"- 🎯 **{label}**：`{gid}` -> ✅ 已达成 (`{self.goals_reached[gid]}s`)")
            elif gid in self.environment_blocked_goals:
                block = self.environment_blocked_goals[gid]
                lines.append(f"- 🎯 **{label}**：`{gid}` -> 环境挂起（{block['message']}；恢复条件 `{block['wake_on']}`）")
            else:
                lines.append(f"- 🎯 **{label}**：`{gid}` -> ❌ 未达成")
        base_pt = self._load_baseline_last_point()
        if base_pt is not None:
            lines.append(
                f"- **基线对比（vs `{self.baseline_dir.name}`）**：服务端分 `{last_pt.get('server_score_v2', 0)} vs {base_pt.get('server_score_v2', 0)}`，"
                f"里程碑代理分 `{last_pt.get('inferred_score_v2', 0)} vs {base_pt.get('inferred_score_v2', 0)}`"
            )
        if self.llm_latencies_ms:
            s_lat = sorted(self.llm_latencies_ms)
            total_calls = len(s_lat)
            ok_calls = total_calls - self.llm_fallbacks
            ok_pct = ok_calls / total_calls * 100.0
            p95 = s_lat[min(len(s_lat) - 1, int(len(s_lat) * 0.95))]
            lines.append(
                f"- **LLM 决策遥测**：调用 `{total_calls}` 次，成功率 `{ok_calls}/{total_calls}` (`{ok_pct:.1f}%`)，"
                f"p50=`{statistics.median(s_lat):.0f}ms`，p95=`{p95:.0f}ms`，max=`{max(s_lat):.0f}ms`，"
                f"回退规则次数=`{self.llm_fallbacks}`"
            )
        if self.decision_sources or self.step_sources:
            lines.append(
                f"- **决策来源占比**：选技能 {_format_source_breakdown(self.decision_sources, '次')}；"
                f"动作步 {_format_source_breakdown(self.step_sources, '步')}"
            )
        if self.objective_sources:
            lines.append(
                f"- **战略目标决策**：{_format_source_breakdown(self.objective_sources, '次')}"
            )

        elapsed_now = self._elapsed_s()
        val = compute_token_valuation(self.prompt_tokens, self.completion_tokens, elapsed_now)
        budget_cfg = _nonneg_int(os.environ.get("LLM_TOKEN_BUDGET", "0"))
        lines += [
            "",
            "## Token 花费",
            f"- **累计用量**：输入 `{val['prompt_tokens']:,}` · 输出 `{val['completion_tokens']:,}` · "
            f"合计 `{val['total_tokens']:,}` tokens（`llm_call` `{len(self.llm_latencies_ms)}` 次）",
            f"- **初赛公告额度占比**（输入 ÷ 800 万 / 输出 ÷ 150 万）："
            f"输入 `{val['in_quota_pct']:.3f}%` · 输出 `{val['out_quota_pct']:.3f}%`",
        ]
        if val["has_8h"] and val["total_tokens"] > 0:
            lines.append(
                f"- **8 小时满场推算**（按当前 `{elapsed_now:.1f}s` 外推 28,800s）："
                f"预计输入 `{val['proj_8h_in']:,}`（占 800 万额度的 `{val['proj_8h_in_pct']:.1f}%`）· "
                f"预计输出 `{val['proj_8h_out']:,}`（占 150 万额度的 `{val['proj_8h_out_pct']:.1f}%`）"
            )
        else:
            lines.append("- **8 小时满场推算**：暂无非零速率样本（纯规则运行或时长为 0s）")
        if budget_cfg > 0:
            lines.append(
                f"- **预算上限（`LLM_TOKEN_BUDGET`）**：`{val['total_tokens']:,} / {budget_cfg:,}` tokens "
                f"(`{val['total_tokens'] / budget_cfg * 100.0:.1f}%`)"
            )
        else:
            lines.append("- **预算上限（`LLM_TOKEN_BUDGET`）**：`0`（仅记账、不熔断）")
        if val["has_price"]:
            price_line = (
                f"- **估算金额**（输入 `{val['price_in_per_m']:g}`/M · 输出 `{val['price_out_per_m']:g}`/M）："
                f"本轮 `¥{val['cost']:.4f}`"
            )
            if val["has_8h"] and val["total_tokens"] > 0:
                price_line += f" · 8 小时推算 `¥{val['proj_8h_cost']:.2f}`"
            lines.append(price_line)

        lines += ["", "## 一、代码与安全缺陷榜（`category = bug`，优先修）"]
        if not bugs:
            lines.append("- 暂无捕获的代码或安全契约缺陷。")
        for b in bugs:
            lines.append(f"- **[{b['severity']}] `{b['id']}` `{b['code']}`**（×{b['count']}）：{b['title']} → `{Path(b['path']).name}`")

        lines += ["", "## 二、策略瓶颈与震荡榜（`category = strategy`）"]
        if not strats:
            lines.append("- 暂无捕获的策略卡死或重复震荡。")
        for s in strats:
            lines.append(f"- **[{s['severity']}] `{s['id']}` `{s['code']}`**（×{s['count']}）：{s['title']} → `{Path(s['path']).name}`")

        lines += ["", "## 三、各技能执行统计", "", "| 技能 | 启动 | 完成 | Replan | 预算中止 | Bug |", "|---|---:|---:|---:|---:|---:|"]
        for sname, st in sorted(self.skill_stats.items()):
            lines.append(f"| `{sname}` | {st['started']} | {st['ok']} | {st['replan']} | {st['budget_stopped']} | {st['bug']} |")

        if self.env_variance_counts:
            lines += ["", "## 四、已知环境波动计数（仅统计，不入缺陷榜）"]
            for k, cnt in sorted(self.env_variance_counts.items(), key=lambda kv: -kv[1]):
                lines.append(f"- `{k}`: {cnt} 次")

        profile = self.build_episode_profile()
        http_stats = profile["http_stats"]
        repeated_args = profile["repeated_skill_args"]
        if http_stats or repeated_args:
            lines += ["", "## 五、接口耗时与高频行为剖析"]
            if http_stats:
                lines += [
                    "",
                    "### 接口耗时 Top（按总耗时）",
                    "",
                    "| 接口 | 次数 | 成功 | 失败 | 总耗时(ms) | 均耗(ms) | 最大(ms) | 占运行时长 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
                for row in http_stats:
                    lines.append(
                        f"| `/{row['path'].lstrip('/')}` | {row['count']} | {row['ok']} | {row['errors']} | "
                        f"{row['total_ms']:.1f} | {row['avg_ms']:.1f} | {row['max_ms']:.1f} | {row['pct_of_elapsed']:.1f}% |"
                    )
            if repeated_args:
                lines += ["", "### 高频同参数技能调用（`started >= 3`）"]
                for entry in repeated_args:
                    args_str = json.dumps(entry.get("args") or {}, ensure_ascii=False, sort_keys=True)
                    lines.append(
                        f"- `{entry['skill']}` `{args_str}`：启动 `{entry['started']}` 次，"
                        f"完成 `{entry['ok']}`，Replan `{entry['replan']}`，"
                        f"环境阻塞 `{entry['env_blocked']}`，累计耗时 `{float(entry.get('total_elapsed_s', 0.0)):.2f}s`"
                    )

        text = "\n".join(lines) + "\n"
        self.summary_path.write_text(text, encoding="utf-8")
        return text
