"""统一比赛主循环（兼顾 8 小时正式赛与赛前持续挂机压测）。

设计原则（评审修订 #1 / #4）：
- 测试循环就是正式赛主循环：`登录就绪 -> 选技能 -> 一步一动作推进 -> 死亡/断线自愈 -> 继续`，不维护两套代码。
- 死亡重生后不主动发 `POST /posture`（规范 §4.11 服务端自动复位，`Client.status()` 同步本地缓存）。
- 重生后的阶段衔接完全交给 `CampaignPlanner` 从刷新后的真实背包与环境推导。
- `SoakObserver` 通过观察者接口挂接，关闭时零额外开销，开启时实时产出流水、异常包与进度曲线。
"""
from __future__ import annotations

import math
import os
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from threading import Thread
from typing import Callable, Optional

from ..cardhit import card_hit
from ..match_handoff import write_record
from ..client import FATAL, ApiError, Client, RequestDeadlineExceeded, request_deadline
from ..runtime import (
    EnvBlocked, Executor, Fatal, Replan, Safety, SafetyMonitor, State,
    _accepts_keyword, _inv_fingerprint, has_equipped_armor, safety_proximity_hostile,
)
from ..skills import mine_exit_steps
from ..skills.allay_approach import AllayApproachDeferred, observe_allay_approach
from ..skills.base import Skill, failure, rec
from ..skills.breakout import BreakoutTerrain, _dry_at, spawn_column_exit_ready
from ..skills.camp_access import observe_camp_deposit_access, observe_camp_withdraw_access
from ..skills.canopy_escape import DescendCanopy
from ..skills.combat_eval import (
    RELOG_ESCAPE_RADIUS, RELOG_HOSTILE_RADIUS, HostileRelog, observe_active_relog_hostiles,
    should_relog_clear_hostiles,
)
from ..skills.diamond import MineDiamond, protects_diamond_trip
from ..skills.enchant import enchant_book_material_needs
from ..skills.furnace_lease import lease_book_for
from ..skills.iron import SmeltIron, SmeltSafetyInterrupted
from ..skills.items import STONE_OR_BETTER_PICKS, bare, best_pickaxe, is_safe_solid_floor
from ..skills.landmark_nav import SURFACE_LAVA_MIN_Y, LandmarkTravelPaused, pending_landmark_route
from ..skills.iron_lava import survey_lava_stance
from ..skills.mine_return import _natural_mine_roof, death_mine_route, is_in_known_mine, observe_mine_exit_recovery
from ..skills.mine_shelter import mine_transition_relog_protected
from ..skills.mining_terrain import mining_blocks
from ..skills.night_shelter import (
    SHELTER_DAWN_TICK, BuryFailure, NightShelter, is_night_pickaxe_window, is_night_shelter_window,
    _in_spawn_column, safe_for_night_work, shelter_at_stance,
)
from ..skills.ore_ledger import ores_for_dimension, record_ore_observations
from ..skills.pick_budget import iron_pick_count
from ..skills.safety_escape import EmergencyEscape
from ..skills.shelter_work import clear_shelter_mining_safety_pause
from ..skills.sightline import Cell, block_cell, block_center
from ..skills.spawn_shelter import BuildSpawnShelter
from ..skills.string_gather import mine_web_survey_needed
from ..skills.surface_return import (
    confirmed_surface, is_underground, observe_surface_return, reset_pending_return, surface_return_hold,
)
from ..skills.survival_food import GatherFood
from ..skills.t3_biomes import survey_pending_frogspawn
from ..skills.tunnel_seal import tunnel_hostile_isolated
from ..skills.voxel_cache import get_block_snapshot
from ..skills.world_memo import (
    BIOME_BLOCK_FINGERPRINTS, PALE_GARDEN_DENSE_FINGERPRINTS, PUMPKIN_BLOCKS, SIGN_BLOCKS,
    entity_landmark_tags, memo_for, structure_fingerprints_for,
)
from . import brake_ledger
from .breakout_control import HELD_LOOP_WAKE, BreakoutConfig, BreakoutControl, SkillWatchdog, chunk_of, failure_cause
from .draft_scores import ADVANCEMENT_SCORES_V2
from .idle_filler import (
    FILLER_BUDGET_S, FILLER_MIN_GAP_S, HEALTH_RECOVERY_WAKES, idle_filler_site, record_idle_filler_miss, safe_to_fill,
)
from .auditor import SoakObserver
from .bed_dispatch import bed_window_pause
from .canopy_recovery import CanopyRecovery
from .flee_retry import (
    clear_flee_retry, flee_oscillation_active, flee_retry_scope, flee_stall_active, flee_threat_candidate,
    mark_fast_flee_stall, record_flee_result, stalled_counter_target, stalled_flee_ready,
)
from .gear_table_wait import observe_gear_table_wait
from .goals import GOAL_MAP, PORTAL_CHAIN_GOALS, GoalSpec, is_goal_achieved, normalize_goal_ids
from .handoff import HandoffComplete, checkpoint_for_handoff, complete_handoff, handoff_between_skills, handoff_request
from .heartbeat import LoopHeartbeat
from .mine_cooldown import MINE_RETRY_WAKE
from .night_prep import FOOD_RECHECK_S, FOOD_RECHECK_WAKE, FOOD_RELOCATION_DISTANCE
from .objective_opportunities import OBJECTIVE_ENTITY_TYPES
from .policy import (
    MINE_RETURN_WAKE, CampaignPlanner, PlanDecision, RulePlanner, _is_urgent_escape_hazard, _requires_physical_escape,
    _NIGHT_RECHECK_S, _NIGHT_RECHECK_WAKE,
)
from .routine_explore import ROUTINE_EXPLORE_WAKE


@dataclass
class LoopConfig:
    mode: str = "campaign"
    max_steps: int = 0            # 0 = 不限步数（按时间或信号停止）
    max_seconds: float = 0.0      # 0 = 不限时（正式赛可设 28800 = 8h）
    max_deaths: int = 0           # 0 = 不限死亡次数（持续自愈重来）
    stop_on_death: bool = False   # True = 检测到真实死亡时记录死亡上下文并立即干净退出
    idle_sleep_s: float = 0.2
    respawn_poll_s: float = 0.1
    respawn_timeout_s: float = 90.0
    enable_monitor: bool = True
    disconnect_on_exit: bool = False
    target_goal: Optional[str] = None
    stop_on_goal: bool = False
    # 读状态遇到网关抖动（5xx / 网络 / 超时 / 服务端 internal 等非致命错误）时的自愈参数
    transient_retries: int = 3         # 单拍内重试次数，用尽则跳过这一拍
    transient_backoff_s: float = 1.0   # 首次退避秒数，此后翻倍
    transient_backoff_max_s: float = 15.0
    outage_limit_s: float = 600.0      # 连续故障超过此时长才停机；0 = 永不因此停机
    continuous_observe: bool = True
    async_observe_for_llm: bool = True
    checkpoint_path: Optional[str] = None
    match_run_dir: Path | None = None
    log_dir: Path | None = None
    breakout: BreakoutConfig = field(default_factory=BreakoutConfig)
    failure_cooldown_cap_s: Optional[float] = None
    enable_roadside_scan: bool = True
    roadside_scan_interval_s: float = 5.0
    roadside_scan_radius: int = 48
    roadside_scan_limit: int = 64
    roadside_scan_move_dist: float = 8.0
    radar_scan_radius: int = 128
    enable_mob_relog: bool = True
    continue_after_focus: bool = False  # Explicit --no-stop-on-goal; keep legacy stop-out for other callers.


_DEATH_CODES = frozenset({"dead", "death_loop_cooldown"})
# 会话级错误：交给 `_recover_session_or_respawn` 处理，而不是按瞬时故障退避
SESSION_CODES: frozenset[str] = _DEATH_CODES | {"not_connected", "wrong_server"}
_RELOG_COOLDOWN_S = 35.0
_RELOG_IDLE_SCAN_S = 1.5
_RELOG_ESCAPE_FAILURE_S = 15.0
_RELOG_CHUNK_BACKOFF_S = 180.0
_RELOG_PHANTOM_BACKOFF_S = 300.0
_RELOG_SPAWN_BACKOFF_S = 600.0
_RELOG_DEADLOCK_RETRY_S = 120.0
_RELOG_RETURN_IDLE_S = 45.0
_RECONNECT_RESET_HORIZONTAL = 12.0
_SPAWN_STALL_CONNECT_AFTER_S = 20.0
_SPAWN_STALL_DEADLINE_S = 35.0
_CHUNK_LOADING_CODES = frozenset({"not_loaded", "not_ready", "not_connected"})
_RADAR_CELL_SIZE = 32
_RADAR_Y_OFFSET = _RADAR_CELL_SIZE // 2  # Keep the usual surface band (Y=48..79) together.
_RadarCell = tuple[str, int, int, int]  # Dimension, X/Y/Z grids; the exploration map stays 2D.
_SAFETY_RECHECK_S = 0.25
_SEALED_IDLE_SLEEP_S = 1.0
_TIMED_IDLE_WAKES = ("cooldown", FOOD_RECHECK_WAKE, _NIGHT_RECHECK_WAKE, ROUTINE_EXPLORE_WAKE, HELD_LOOP_WAKE)
_IDLE_SLEEP_WAKES = (*_TIMED_IDLE_WAKES, "day", MINE_RETURN_WAKE)
_NIGHT_HOLD_RETRY_S = 10.0
_TIER3_MAX_ABANDONED_GOALS = 6
_TIER3_MAX_ABANDONED_PER_PREDICATE = 2
_TIER3_ESCAPE_IDLE_S = 20.0
_TIER3_ESCAPE_BACKOFF_S = 35.0
# FOOD_RECHECK_S(20s) vs the 15s idle observation beat: retry inside the beat so every recheck is
# preceded by a relocation probe, and let a persistent food idle escalate after 30s without Tier 2.
_FOOD_RECHECK_RELOCATE_S = 14.0
_FOOD_RECHECK_ESCALATE_S = 30.0


_ESCAPE_PROGRESS_SKILLS = frozenset({"scout_island", "survey_island", "emergency_escape"})
_WorldScope = tuple[tuple[str, int, int], Optional[str], Optional[str]]
_Pos = tuple[float, float, float]
_Chunk = tuple[str, int, int]
_SafetyPauseSlot = tuple[str, str, _Chunk]  # skill, target, chunk
_SafetyPauseStreak = tuple[tuple[str, str], int]  # (error code, reason), consecutive count


@dataclass(frozen=True, slots=True)
class _EscapeBaseline:
    scope: _WorldScope
    pos: _Pos
    counts: Optional[dict[str, int]]
    advancements: Optional[set[str]]


def _zero_health(reply: dict) -> bool:
    hp = reply.get("health")
    return isinstance(hp, (int, float)) and not isinstance(hp, bool) and hp <= 0


def _status_dead(st: dict) -> bool:
    if not st.get("alive", True):
        return True
    if _zero_health(st):
        card_hit("C-216", "状态血量为零且 alive 尚未同步，阻止派发并等待重生")
        return True
    return False


def _sealed_idle_sleep(idle_sleep_s: float, state) -> float:
    """A confirmed sealed shelter cannot change without an event; stop re-planning five times a second.

    Idle re-planning reads terrain blocks on every pass; inside our own plugged tread there is
    nothing to re-decide until the next timed wake, a hazard, or a death.
    """
    if idle_sleep_s <= 0 or _SEALED_IDLE_SLEEP_S <= idle_sleep_s or not state.is_in_sealed_shelter():
        return idle_sleep_s
    card_hit('C-1525', f'封好的洞里无技能可跑，空闲等待放慢到 {_SEALED_IDLE_SLEEP_S:g}s 再重排')
    return _SEALED_IDLE_SLEEP_S


@dataclass
class _PendingSessionRecovery:
    pre_death_inv: dict[str, int]
    death_confirmed: bool = False
    triggered_death_loop: bool = False
    waiting_for_spawn: bool = False
    awaiting_death_status: bool = False


# Dense fingerprints must not compete for the sparse structure lane's limit.
_RADAR_SECONDARY_STRUCTURES = frozenset({
    "powder_snow", "lush_caves", "swamp", "mangrove_swamp", "cold_biome", "amethyst_geode",
})
_RADAR_BIOME_TAGS = _RADAR_SECONDARY_STRUCTURES | frozenset(BIOME_BLOCK_FINGERPRINTS) | {"pale_garden"}
_RADAR_WATER_TAGS: dict[str, tuple[str, ...]] = {"water": ()}
_RADAR_LAVA_TAGS: dict[str, tuple[str, ...]] = {"lava": (), "lava_cauldron": ()}
_RADAR_COAL_TAGS: dict[str, tuple[str, ...]] = {"coal_ore": (), "deepslate_coal_ore": ()}

# 沿途低频增量扫描：高价值机会实体白名单
_ROADSIDE_OPPORTUNITY_ENTITIES: tuple[str, ...] = (
    "wandering_trader",
    "zombie_villager",
    "villager",
    "sheep",
    "cow",
    "pillager",
    "allay",
    "breeze",
    "axolotl",
    "goat",
    "tadpole",
    "frog",
    "armadillo",
    "wolf",
    "shulker",
    "parrot",
    "ghast",
    "blaze",
    "wither_skeleton",
    "piglin_brute",
)
_ROADSIDE_OPPORTUNITY_ENTITY_SET: frozenset[str] = frozenset(_ROADSIDE_OPPORTUNITY_ENTITIES)
_ROADSIDE_OVERWORLD_ENTITIES = tuple(dict.fromkeys((*_ROADSIDE_OPPORTUNITY_ENTITIES, *OBJECTIVE_ENTITY_TYPES)))


_NON_BLOCK_ROADSIDE_NAMES: dict[str, str] = {
    "glow_berries": "cave_vines_plant",
}


@cache
def _roadside_structure_blocks(dimension: str) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Return disjoint sparse-structure and secondary radar request types and tags."""
    overworld = dimension == "overworld"
    rare: dict[str, tuple[str, ...]] = {"nether_portal": ()} if overworld else {}
    secondary: dict[str, tuple[str, ...]] = dict.fromkeys(PUMPKIN_BLOCKS, ()) if overworld else {}
    ores = set(ores_for_dimension(dimension))
    for tag, names in structure_fingerprints_for(dimension).items():
        for name in names:
            if name not in ores:
                block = _NON_BLOCK_ROADSIDE_NAMES.get(name, name)
                lane = secondary if tag in _RADAR_SECONDARY_STRUCTURES or block in PALE_GARDEN_DENSE_FINGERPRINTS else rare
                lane[block] = (*lane.get(block, ()), tag)
    if overworld:
        for tag, names in BIOME_BLOCK_FINGERPRINTS.items():
            for name in names:
                if name in ores:
                    continue
                # Shared evidence (suspicious sand) keeps both tags in the sparse lane.
                lane = rare if name in rare else secondary
                lane[name] = (*lane.get(name, ()), tag)
    return rare, secondary


@dataclass
class RunResult:
    steps: int
    skills_completed: int
    skills_replan: int
    deaths_recovered: int
    elapsed_s: float
    stop_reason: str
    transient_faults: int = 0          # 因读状态瞬时故障而跳过的拍数


class MainLoop:
    """比赛与持续测试共用的核心控制循环。"""

    def __init__(
        self,
        client: Client,
        state: State,
        executor: Executor,
        planner: CampaignPlanner,
        *,
        config: Optional[LoopConfig] = None,
        observer: Optional[SoakObserver] = None,
        safety: Optional[Safety] = None,
        log=print,
        sleep: Optional[Callable[[float], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.client = client
        self.state = state
        self.executor = executor
        self.planner = planner
        if isinstance(planner, CampaignPlanner):
            planner.enable_background_skill_choice()
            planner.rules.station_client = client
            planner.rules._food_search.on_relocate_none = getattr(observer, "on_relocate_none", None)
        self.config = config or LoopConfig(mode=planner.mode)
        self.observer = observer
        if observer is not None and isinstance(executor, Executor):
            self.executor.on_reach_fallback = getattr(observer, "on_reach_fallback", None)
        self.safety = safety or Safety(state.config)
        self.log = log
        self.recent_failures: deque[str] = deque(maxlen=12)
        self._path_failures: dict[str, int] = {}
        self._seen_death_epoch = 0
        self._server_advancements: set[str] = set()
        self._server_score: int | None = None
        self._score_poll_at = -math.inf
        self._breakout_inventory = None
        self._breakout_counts = None
        self._heartbeat: LoopHeartbeat | None = None
        self._last_action_at: float | None = None
        self._breakout = BreakoutControl(self.config.breakout, self._breakout_incident)
        if isinstance(planner, CampaignPlanner):
            planner.rules.breakout = self._breakout
        self._custom_sleep = sleep
        self._sleep = self._do_sleep
        self._clock = clock
        self._outage_since: Optional[float] = None
        self._refresh_not_ready_streak = 0
        self._pending_session_recovery: Optional[_PendingSessionRecovery] = None
        self._last_ready_session_status: dict | None = None
        self._fast_fail_streak: Optional[tuple[tuple[str, str, str, str], int]] = None
        # 安全层反复暂停同一技能（<1s）时按技能/目标/区块冷却，避免 0 秒开停空转。
        self._safety_pause_streaks: dict[_SafetyPauseSlot, _SafetyPauseStreak] = {}
        self._safety_pause_cooldowns: dict[tuple[str, str, _Chunk], float] = {}
        self._canopy_recovery = CanopyRecovery()
        self.transient_faults = 0
        # 3 层同位冷却空转脱困状态机（normal -> local_retry -> relocate -> goal_abandoned）
        self._idle_spin_count: int = 0
        self._idle_spin_pos: Optional[tuple[float, float, float]] = None
        self._failure_tier: int = 0
        self._failure_tier_pos: Optional[_Pos] = None
        self._failure_tier_scope: Optional[_WorldScope] = None
        self.failure_tier_state: str = "normal"
        self.failure_escalations: list[str] = []
        self._relocated_cells: set[tuple[str, int, int]] = set()
        self._tier3_abandoned_goals: set[str] = set()
        self._tier3_rejected_night_goals: set[str] = set()
        self._night_mine_refuge_attempts: set[tuple[_WorldScope, Cell]] = set()
        self._night_scout_retry_scope: Optional[_WorldScope] = None
        self._night_hold_rechecks: Optional[tuple[tuple[_WorldScope, Cell], float, int]] = None
        # Keep site history across tier resets: completing a skill in place does not change the site.
        self._tier3_abandoned_by_site: dict[tuple[_WorldScope, Cell, str], set[str]] = {}
        self._tier3_env_idle_since: Optional[float] = None
        self._tier3_last_escape_at: float = -math.inf
        self._last_idle_reason: tuple[str, float] | None = None
        self._checkpoint_achieved_goals: set[str] = set()
        self._checkpoint_lease_signature: tuple[tuple, ...] = ()
        self._checkpoint_revision = 0
        self._checkpoint_needs_backup = False
        self._last_roadside_scan_at: float = float(self._clock())
        self._last_roadside_scan_pos: Optional[tuple[float, float, float]] = self._pos_tuple(self.state.st)
        self._last_roadside_scan_dim: Optional[str] = (
            str(self.state.st.get("dimension") or "overworld") if self.state.st else None
        )
        self._radar_pending: Future | None = None
        self._radar_scanned: tuple[set[_RadarCell], ...] = (set(), set(), set(), set(), set())
        self._radar_scope: tuple[str, int, int] | None = None
        self._radar_pos: tuple[float, float, float] | None = None
        self._radar_dist = 0.0
        self._radar_layer = 0
        self._radar_needs_panorama = True
        self._radar_retry: tuple[_RadarCell, float] | None = None
        self._unreleased_busy_streak: int = 0
        self._relog_cooldown_since = -math.inf
        self._relog_scan: tuple[float, tuple, float, float] | None = None
        self._relog_teleports_to_spawn = False
        self._relog_chunk_after: dict[tuple[str, int, int], float] = {}
        self._relog_phantom_after: dict[tuple[str, int, int], float] = {}
        self._relog_escape_chunk: Optional[tuple[str, int, int]] = None
        self._relog_escape_failure: Optional[tuple[float, tuple[str, int, int]]] = None
        self._relog_return_idle: tuple[tuple[tuple[str, int, int], int], float] | None = None
        self._relog_cover: Skill | None = None
        self._relog_cover_after: dict[tuple[str, int, int], float] = {}

    def _recover_stuck_busy_session(self) -> bool:
        """连续多次 /stop 仍未释放服务端 busy 锁时，执行 /disconnect + 重连自愈，防整场僵死。"""
        disconnect_fn = getattr(self.client, "disconnect", None)
        connect_fn = getattr(self.client, "connect", None)
        wait_fn = getattr(self.client, "wait_ready", None)
        if not (callable(disconnect_fn) and callable(connect_fn) and callable(wait_fn)):
            return False
        self._failure_tier_scope = None
        self.log(
            f"[loop] 连续 {self._unreleased_busy_streak} 次 /stop 未释放服务端 busy 锁，执行 /disconnect + 重连自愈..."
        )
        try:
            disconnect_fn()
        except Exception as e:
            self.log(f"[loop] 自愈断开忽略异常: {e}")
        try:
            connect_fn(timeout=20)
            st = wait_fn(timeout=60)
            if isinstance(st, dict) and st:
                self.state.set_status(st)
            self.state.invalidate_inventory()
            self.state.refresh_inventory(self.client)
            self.state.drain(self.client)
            self._canopy_recovery.mark_arrival(self)
            self._unreleased_busy_streak = 0
            self.log(f"[loop] busy 死锁重连自愈完成: pos={self.state.pos}")
            return True
        except ApiError as e:
            if e.kind == FATAL:
                raise
            self.log(f"[loop] busy 死锁重连失败，交由下一拍继续恢复: {e}")
            return False
        except Exception as e:
            self.log(f"[loop] busy 死锁重连异常，交由下一拍继续恢复: {e}")
            return False

    def _relog_chunk(self) -> Optional[tuple[str, int, int]]:
        pos = self._pos_tuple(self.state.st)
        if pos is None:
            return None
        return bare(self.state.st.get("dimension") or "overworld"), math.floor(pos[0] / 16), math.floor(pos[2] / 16)

    def _mark_relog_escape_failure(self) -> None:
        self._relog_escape_failure = (self._clock() + _RELOG_ESCAPE_FAILURE_S, self.state.world_scope())

    def _has_relog_footing(self, st: dict) -> bool:
        """Airborne near solid ground can be knockback; unknown support is not safe."""
        if st.get("on_ground") is not False:
            return True
        pos = self._pos_tuple(st)
        get_block = getattr(self.client, "get_block", None)
        if pos is None or not callable(get_block):
            return False
        x, y, z = map(math.floor, pos)
        uncached = _accepts_keyword(get_block, "use_cache")
        for depth in (1, 2):
            cell = [x, y - depth, z]
            block = get_block(cell, use_cache=False) if uncached else get_block(cell)
            if is_safe_solid_floor(block):
                return True
        return False

    def _maybe_relog_clear_hostiles(self, active_skill: Optional[Skill] = None) -> bool:
        now = self._clock()
        if not self.config.enable_mob_relog or self.state.get_in_wall() is not None:
            return False
        if self._breakout.flee_pending(now):
            return False  # Use the observed L5 response before a logout/rejoin workaround.
        if isinstance(active_skill, EmergencyEscape) and active_skill.defending_against_hostile:
            return False  # Do not relog between equipping, striking and taking cover.
        if isinstance(active_skill, NightShelter) and active_skill.local_cover:
            return False  # Never reconnect between an excavation and placing its cover.
        if active_skill is None and (stalled_counter_target(self.state, self.client) is not None
                                     or stalled_flee_ready(self.state, self.client)):
            escape_cls = self.planner.registry.get("emergency_escape")
            if escape_cls is not None and issubclass(escape_cls, EmergencyEscape):
                return False
        st = self.state.st
        nearest = st.get("nearest_hostile") or {}
        nearest_dist = nearest.get("dist", math.inf)
        escape_failed = False
        if self._relog_escape_failure is not None:
            until, scope = self._relog_escape_failure
            escape_failed = (
                now < until and st.get("ready") and nearest_dist <= RELOG_ESCAPE_RADIUS
                and scope == self.state.world_scope() and not self.state.is_in_sealed_shelter()
            )
            if not escape_failed:
                self._relog_escape_failure = None
        if not st.get("ready") or nearest_dist > RELOG_HOSTILE_RADIUS:
            return False
        spawn_backoff = self._relog_teleports_to_spawn
        elapsed = now - self._relog_cooldown_since
        in_backoff = elapsed < (_RELOG_SPAWN_BACKOFF_S if spawn_backoff else _RELOG_COOLDOWN_S)
        if in_backoff and (not spawn_backoff or elapsed < _RELOG_DEADLOCK_RETRY_S):
            return False
        burning_under_pressure = (st.get("on_fire") and bare(st.get("dimension")) in ("nether", "the_nether")
                                  and self.state.hp <= 10.0)
        if (st.get("in_lava") or st.get("submerged") or self.state.has_contact_fire(st)
                or (st.get("on_fire") and not burning_under_pressure)):
            return False  # Contact hazards still need in-world escape.
        chunk = self._relog_chunk()
        if chunk is None or now < self._relog_chunk_after.get(chunk, -math.inf):
            return False
        if self.state.is_in_sealed_shelter():
            return False
        if mine_transition_relog_protected(self.state, st):
            card_hit("C-646", "矿道拆封或待复核开凿时留在原矿段，跳过清怪重连")
            return False
        if self.state.tunnel_seal is not None and tunnel_hostile_isolated(self.state, st, self.client):
            card_hit("C-1343", "原 C-1315：双格封道已隔离敌怪，省去清怪重连")
            return False
        pos = self._pos_tuple(st)
        if pos is None:
            return False
        hostile_id = nearest.get("id")
        # A newly exhausted flee budget warrants a fresh scan, even with unchanged enemy and position.
        physical_hazard = _requires_physical_escape(st)
        oscillating_flee = not physical_hazard and flee_oscillation_active(self.state)
        return_stalled = False
        if not physical_hazard and active_skill is None and self._relog_return_idle is not None:
            scope, since = self._relog_return_idle
            return_stalled = (
                now - since >= _RELOG_RETURN_IDLE_S and scope == flee_retry_scope(self.state)
                and brake_ledger.area_banned("return_to_surface", self.state, now=now)
            )
        if in_backoff and (physical_hazard or not (escape_failed or oscillating_flee or return_stalled)):
            return False
        stalled_flee = not (physical_hazard or oscillating_flee) and flee_stall_active(self.state)
        key = (hostile_id, pos[0], round(pos[1], 1), pos[2], st.get("on_ground"),
               self.state.last_hurt_seq, self.state.world_scope(), self.state.connection_epoch,
               stalled_flee, oscillating_flee, return_stalled)
        hp = self.state.hp
        if self._relog_scan is not None and active_skill is None and not escape_failed and type(hostile_id) is int:
            last_at, last_key, last_dist, last_hp = self._relog_scan
            if (now - last_at < _RELOG_IDLE_SCAN_S and key == last_key and hp >= last_hp
                    and round(nearest_dist, 1) > round(last_dist - 1.0, 1)
                    and not (nearest_dist < 3.0 <= last_dist)):
                card_hit("C-525", "清怪重连空转且敌情未变，跳过重复实体查询")
                return False
        self._relog_scan = (now, key, nearest_dist, hp)
        goal = getattr(self.planner, "relog_target_goal", None) or self.config.target_goal
        target_mob = bare(active_skill.args.get("target")) if active_skill else ""
        if not target_mob and self.planner.mode == "focus":
            target_mob = bare(getattr(self.planner, "focus_args", {}).get("target"))
        try:
            trigger = should_relog_clear_hostiles(
                self.executor, self.state, goal, target_mob=target_mob,
                escape_failed=escape_failed or oscillating_flee or return_stalled,
                stalled_flee=stalled_flee,
            )
            if trigger is None:
                if escape_failed:
                    self._relog_escape_failure = None
                return False
            if not self._has_relog_footing(st):
                return False
            if trigger.threat == "phantom" and now < self._relog_phantom_after.get(chunk, -math.inf):
                card_hit("C-426", "同区块幻翼仍在退避期，跳过清怪重连")
                return False
            cover = None
            if (isinstance(self.planner, CampaignPlanner) and not physical_hazard
                    and now >= self._relog_cover_after.get(chunk, -math.inf)):
                cover = self.planner.plan_relog_cover(self.state)
            # Only called between synchronous Executor actions. /stop also releases held controls.
            self.executor.stop(raise_on_error=True)
        except ApiError as e:
            if e.kind == FATAL:
                raise
            return False  # No confirmed threat/lock release; leave existing safety policy in charge.

        if active_skill is not None:
            if isinstance(active_skill, MineDiamond):
                active_skill.remember_danger_interruption(self.state)
            active_skill.abort()
            self.planner.release_skill_materials()
            self._save_checkpoint_if_configured(only_if_leases_changed=True)
            if self.observer is not None:
                if self.state.st.get("sneaking") or self.state.st.get("blocking"):
                    try:
                        self.state.refresh_status(self.client, max_age_s=0)
                    except ApiError as e:
                        if e.kind == FATAL:
                            raise
                self.observer.on_skill_end(active_skill, "safety_preempted", self.state)
        if cover is not None:
            self._relog_cover_after[chunk] = now + _RELOG_COOLDOWN_S
            self._relog_cover = cover
            return True
        if oscillating_flee and not escape_failed and trigger.reason == "escape_failed":
            card_hit("C-764", "区域逃生退避期间复核敌情与落脚后启动清怪重连")
        if return_stalled and not (escape_failed or oscillating_flee) and trigger.reason == "escape_failed":
            card_hit("C-848", "返表区域禁用且连续 45 秒未派发，启动清怪重连")
        elif in_backoff:
            card_hit("C-848", f"逃生死锁提前结束出生点退避：{trigger.reason}")
        if burning_under_pressure:
            card_hit("C-1636", "下界残血着火且敌怪施压，触发清怪重连")
        self._relog_clear_hostiles(trigger, chunk)
        return True

    def _confirm_relog_disconnect(self) -> bool:
        """Acknowledge only a lost-ready status, not the asynchronous /disconnect reply."""
        deadline = self._clock() + 3.0
        saw_ready = False
        while (remaining := deadline - self._clock()) > 0:
            try:
                st = self.client.status(timeout=min(0.5, remaining))
            except ApiError as e:
                if e.code == "not_connected":
                    return True
                if e.kind == FATAL:
                    raise
            else:
                ready = st.get("ready")
                if ready is False:
                    return True
                if ready is True and not saw_ready:
                    card_hit("C-557", "断开应答后旧会话仍显示就绪，等待断线落地")
                    saw_ready = True
            pause = min(0.2, deadline - self._clock())
            if pause > 0:
                self._sleep(pause)
        return False

    def _relog_clear_hostiles(self, trigger: HostileRelog, chunk: tuple[str, int, int]) -> None:
        self._end_dispatch_idle("reconnect")
        self._failure_tier_scope = None
        self._fast_fail_streak = None
        self._safety_pause_streaks.clear()
        self._safety_pause_cooldowns.clear()
        self._canopy_recovery.reset()
        self._relog_cooldown_since = self._clock()
        self.log(f"[loop] relog_mob_clear: {trigger.reason} ({len(trigger.hostiles)} hostiles, threat={trigger.threat})")
        remaining = None
        backoff_s = 0.0
        teleported_to_spawn = False
        error_code = ""
        try:
            before = self._pos_tuple(self.state.st)
            request = handoff_request(self)
            can_handoff = bool(request) and checkpoint_for_handoff(self)
            self.client.disconnect()
            clear_shelter_mining_safety_pause(self.state)
            if not self._confirm_relog_disconnect():
                error_code = "timeout"
                # Let normal recovery timestamp the first observed not_connected, not the ack.
                self.client._last_disconnect_mono = None
                self.log("[loop] relog_mob_clear: 3s 内未确认断线，退避 1s 后交回常规会话恢复")
                card_hit("C-557", "断线确认超时，退避并跳过本次清怪重连")
                self._sleep(1.0)
                return
            clear_flee_retry(self.state)
            # API v1.3.21 §§2,7: enforce 31s from the observed disconnect, not its ack.
            self.client._last_disconnect_mono = self._clock()
            disconnected_at = time.time()
            if not request and (request := handoff_request(self)):
                # A release may have been published while /disconnect was settling.
                can_handoff = checkpoint_for_handoff(self)
            if can_handoff:
                complete_handoff(self, request, "relog", disconnected_at)
            self.client.ensure_connected(min_interval_s=31.0)
            ready = self.client.wait_ready(timeout=60)
            ready_at = self._clock()
            self.state.set_status(ready)
            after = self._pos_tuple(ready)
            self._observe_respawn_bed_arrival(ready, segment_start=False)
            displaced = (before is not None and after is not None
                         and (bare(ready.get("dimension")) or "overworld") == chunk[0]
                         and math.hypot(after[0] - before[0], after[2] - before[2]) >= _RECONNECT_RESET_HORIZONTAL)
            # The old attempt is stale even if an inventory read fails after the move.
            if displaced and reset_pending_return(self.state):
                card_hit("C-707", "清怪重连落点已偏离旧站位，清除残留返表")
            self._relog_escape_failure = None
            self.state.invalidate_inventory()
            self.state.refresh_inventory(self.client)
            self.state.drain(self.client)
            self._unreleased_busy_streak = 0
            if not self._is_dead_now():
                self._canopy_recovery.mark_arrival(self)
                if (displaced
                        and (spawn := memo_for(self.state).get_spawn(dimension=chunk[0])) is not None
                        and math.hypot(after[0] - spawn[0], after[2] - spawn[2]) <= 8.0):
                    teleported_to_spawn = self._relog_teleports_to_spawn = True
                    self._relog_cooldown_since = ready_at
                    card_hit("C-391", "重连返回出生点，清怪重连全局退避 600 秒")
                elif self._relog_teleports_to_spawn:
                    self._relog_teleports_to_spawn = False
                    card_hit("C-848", "活着重连且未回出生点，恢复常规清怪冷却")
                if trigger.threat == "phantom" and (landed_chunk := self._relog_chunk()) is not None:
                    # An empty scan after reconnect does not mean insomnia has reset.
                    self._relog_phantom_after = {
                        key: until for key, until in self._relog_phantom_after.items() if ready_at < until
                    }
                    self._relog_phantom_after[landed_chunk] = ready_at + _RELOG_PHANTOM_BACKOFF_S
                remaining = len(observe_active_relog_hostiles(self.executor, self.state))
                now = self._clock()
                self._relog_chunk_after = {key: until for key, until in self._relog_chunk_after.items() if now < until}
                if remaining and self._relog_chunk() == chunk:
                    backoff_s = _RELOG_CHUNK_BACKOFF_S
                    self._relog_chunk_after[chunk] = now + backoff_s
                    self._relog_escape_chunk = chunk
        except ApiError as e:
            error_code = e.code
            if e.kind == FATAL:
                raise
            self._note_outage(e)
            self.log(f"[loop] relog_mob_clear 未完成，交回常规状态与会话恢复: {e}")
        finally:
            if self.observer is not None:
                self.observer.on_relog_mob_clear({
                    "reason": trigger.reason,
                    "threat": trigger.threat,
                    "before_hostiles": trigger.hostiles,
                    "remaining_hostiles": remaining,
                    "chunk": chunk,
                    "chunk_backoff_s": backoff_s,
                    "teleported_to_spawn": teleported_to_spawn,
                    "error_code": error_code,
                })

    def _heartbeat_tick(self, skill: str | None = None, *, ready: bool | None = None) -> None:
        if self._heartbeat is not None:
            self._heartbeat.tick(self._clock(), time.time(), skill,
                                 ready=self.state.ready if ready is None else ready,
                                 last_action_at=self._last_action_at, score=self._server_score)

    def _breakout_incident(self, level: int, detail: dict) -> None:
        label = f"breakout_l{level}" if level else "skill_watchdog"
        self.log(f"[loop] {label}: {detail}")
        if isinstance(self.observer, SoakObserver):
            self.observer._report_incident(
                code=label.upper(), severity="P1", category=label, title=label,
                detail=detail, state=self.state, outcome="interrupted" if not level else "escalated",
            )
        elif (run_dir := self.config.log_dir or self.config.match_run_dir) is not None:
            wall_ns = time.time_ns()
            (run_dir / "incidents").mkdir(parents=True, exist_ok=True)
            write_record(run_dir / "incidents" / f"{label}-{wall_ns}.json",
                         {"time": wall_ns / 1e9, "incident": label, "detail": detail})

    def _observe_breakout(self, *, poll: bool = False, force: bool = False) -> None:
        now = self._clock()
        if force or (poll and now >= self._score_poll_at):
            self._score_poll_at = now + self.config.breakout.score_poll_s
            if isinstance(self.observer, SoakObserver):
                point = self.observer.on_progress_tick(self.state, client=self.client, force=force)
                self._server_score = point.get("server_score_v2")
            else:
                self._refresh_server_advancements()
        if not self.state.inventory_dirty and self.state.inventory is not self._breakout_inventory:
            self._breakout_inventory = self.state.inventory
            self._breakout_counts = _inv_fingerprint(self._breakout_inventory)
        self._breakout.observe(now, chunk_of(self.state), self._pos_tuple(self.state.st),
                               self._breakout_counts, self._server_score)

    def _confirm_breakout_progress(self) -> None:
        if self.state.inventory_dirty:
            try:
                self.state.refresh_inventory(self.client)
            except ApiError as error:
                if error.kind == FATAL:
                    raise
        self._observe_breakout(force=True)

    def _breakout_failure(self, skill, decision, goal, code, reason, start, *, error=None) -> None:
        if code == "envblocked" and skill.name == "breakout_terrain" and getattr(skill, "breakout_level", 0) == 4:
            self._breakout.hold_skill(self._clock(), skill.name, chunk_of(self.state),
                                      self.config.breakout.remedy_retry_s)
            card_hit("C-1353", "L4 未确认安全脱困，按区块冷却")
            return
        bury_failure = isinstance(error, BuryFailure)
        if decision.safety_escape and skill.name != "emergency_escape" and not bury_failure:
            return
        if skill.name == "breakout_travel":
            if (level := getattr(skill, "breakout_level", 0)) in (3, 6):
                self._breakout.retry_route(level, self._clock())
            return
        self._observe_breakout(poll=True)
        cause = failure_cause(code, reason)
        if bury_failure:
            goal, cause = NightShelter.goal, ("replan", "速埋失败")
            card_hit("C-1409", "速埋预检、封口落脚或垫出失败纳入同一破局计数")
        self._breakout.failure(self._clock(), goal, skill.name, cause,
                               confirm=self._confirm_breakout_progress)
        if "扇区外扩全部移动受阻" in reason:
            self._breakout.move(None, None, "blocked_sector", blocked=True)
        if skill.name == "emergency_escape" and skill.args.get("intent") == "surface" and self.state.st.get("in_water"):
            self._breakout.move(start, self._pos_tuple(self.state.st), "water_exit")
        if (skill.name == "emergency_escape" and skill.args.get("intent") == "flee"
                and not getattr(skill, "stalled_flee", False)):
            self._breakout.flee(self._clock(), start, self._pos_tuple(self.state.st), reason)

    def _harmless_void_interruption(self, previous_epoch) -> bool:
        sample = getattr(self.executor, "void_preempt", None)
        if sample is None or previous_epoch is None:
            return False
        epoch, at, hp, scope, connection = sample
        if epoch != previous_epoch + 1 or epoch != self.executor._preempt_epoch:
            return False
        cutoff = time.monotonic() + self.config.breakout.harmless_fall_wait_s
        while True:
            st = self.state.st
            if ((scope, connection) != (self.state.world_scope(), self.state.connection_epoch)
                    or epoch != self.executor._preempt_epoch or not self.state.ready or self._is_dead_now()
                    or self.state.has_contact_fire(st) or st.get("in_lava")):
                return False
            if self.state.status_at >= at and st.get("on_ground") is True:
                return (not (st.get("in_water") or st.get("submerged") or st.get("in_vehicle"))
                        and not self.state.get_support().get("risk")
                        and 0 < self.state.hp and hp - self.state.hp <= self.config.breakout.harmless_fall_hp_loss)
            if time.monotonic() >= cutoff:
                return False
            self._sleep(0.1)
            try:
                self.state.refresh_status(self.client, max_age_s=0)
            except ApiError as err:
                if err.kind == FATAL:
                    raise
                return False

    def _do_sleep(self, seconds: float) -> None:
        sleep = self._custom_sleep or time.sleep
        if self._heartbeat is None or self.config.breakout.heartbeat_timeout_s <= 0:
            sleep(seconds)
            return
        interval = min(30.0, self.config.breakout.heartbeat_timeout_s / 3)
        while seconds > interval:
            sleep(interval)
            self._heartbeat_tick()
            seconds -= interval
        sleep(seconds)

    @staticmethod
    def _pos_tuple(st: dict) -> Optional[tuple[float, float, float]]:
        pos = st.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            try:
                vals = (float(pos[0]), float(pos[1]), float(pos[2]))
                if all(math.isfinite(v) for v in vals):
                    return vals
            except (TypeError, ValueError):
                return None
        return None

    def _observe_respawn_bed_arrival(self, st: dict, *, segment_start: bool) -> None:
        if not st.get("ready") or (pos := self._pos_tuple(st)) is None:
            return
        dim = bare(st.get("dimension"))
        memo = memo_for(self.state)
        bed = memo.get_respawn_bed(dimension=dim)
        if not isinstance(bed, dict):
            return
        distance = math.dist(pos, block_center(bed["pos"]))
        self.log(f"[loop] respawn_bed_arrival distance={distance:.2f} segment_start={segment_start}")
        spawn = memo.get_spawn(dimension=dim)
        if distance <= 4 and spawn is not None and math.dist(pos, block_center(spawn)) > 8:
            card_hit("C-800", "换段开局在床边而非世界出生点" if segment_start else "重连落在已绑定床边")

    @classmethod
    def _cell_key(cls, state: State) -> tuple[str, int, int]:
        pos = cls._pos_tuple(state.st)
        dim = str(state.st.get("dimension") or "overworld")
        if pos is None:
            return dim, 0, 0
        return dim, math.floor(pos[0] / 4.0), math.floor(pos[2] / 4.0)

    def _set_cooldown_stalled(self, stalled: bool) -> None:
        if callable(notify := getattr(self.planner, "set_cooldown_stalled", None)):
            notify(stalled)

    def _reset_failure_tier(self, pos: Optional[tuple[float, float, float]] = None) -> None:
        if self._failure_tier == 3 or self._tier3_abandoned_goals:
            self._set_cooldown_stalled(False)
        self._idle_spin_count = 0
        self._idle_spin_pos = pos
        self._failure_tier = 0
        self._failure_tier_pos = pos
        self._failure_tier_scope = None
        self.failure_tier_state = "normal"
        self._tier3_abandoned_goals.clear()
        self._tier3_env_idle_since = None
        self._tier3_last_escape_at = -math.inf

    def _retry_tier3_relocation(self, decision: PlanDecision) -> PlanDecision:
        wake = getattr(decision, "idle_wake_on", None)
        food_recheck = wake == FOOD_RECHECK_WAKE
        # A food recheck also escalates without env_stalled: the pre-mine supply gate emits the
        # same 20s wait and used to reset the stall clock before any relocation could fire.
        if (getattr(decision, "routine_goal_explore_exhausted", False)
                or self.state.in_safe_mode or is_night_shelter_window(self.state.st)
                or (not getattr(decision, "env_stalled", False) and not food_recheck)):
            self._tier3_env_idle_since = None
            return decision
        now = self._clock()
        if self._tier3_env_idle_since is None:
            self._tier3_env_idle_since = now
        stalled_s = now - self._tier3_env_idle_since
        food_relocate = food_recheck and self.failure_tier_state == "food_relocate"
        backoff = FOOD_RECHECK_S if food_recheck else _TIER3_ESCAPE_BACKOFF_S
        if food_recheck:
            backoff = min(backoff, _FOOD_RECHECK_RELOCATE_S)
        food_escalated = food_recheck and stalled_s >= _FOOD_RECHECK_ESCALATE_S
        retry_gap = now - self._tier3_last_escape_at
        if (
            (self._failure_tier < 2 and not food_escalated)
            or (not food_relocate and stalled_s < _TIER3_ESCAPE_IDLE_S)
            or retry_gap < backoff
        ):
            return decision
        if food_escalated and self._failure_tier < 2:
            card_hit("C-1501", f"food_recheck 持续 {stalled_s:.1f}s，豁免 Tier<2 限制复核外迁")
        elif food_recheck and retry_gap < FOOD_RECHECK_S:
            card_hit("C-1501", "food_recheck 14 秒对齐重试，不等 20 秒错拍")

        self._tier3_last_escape_at = now  # No available skill also consumes this attempt.
        if food_recheck:
            card_hit("C-701", "残血补给受阻进入环境恢复，复核寻粮外迁")
        reason = f"Tier {self._failure_tier} 白天长停滞外迁"
        card_hit("C-471", f"{reason}：复核外迁候选，停滞 {now - self._tier3_env_idle_since:.1f} 秒")
        make_relocate = getattr(self.planner, "make_relocate_skill", None)
        # The factory owns the safety guards and relocation cooldown policy.
        if food_recheck and isinstance(self.planner, CampaignPlanner):
            skill = self.planner.make_relocate_skill(self.state, minimum_distance=FOOD_RELOCATION_DISTANCE)
        else:
            skill = make_relocate(self.state) if callable(make_relocate) else None
        self.log(f"[loop] {reason}: {skill if skill is not None else '仍无可用外迁'}")
        if skill is None:
            return decision
        return PlanDecision(skill, "rule", f"{reason}: {decision.reason}",
                            objective_deferred=food_recheck, environment_recovery=food_recheck)

    def _blocked_goal_environment(self, goal_id: Optional[str]) -> Optional[EnvBlocked]:
        blocked_targets = getattr(self.planner, "blocked_targets", None)
        if goal_id and callable(blocked_targets):
            return blocked_targets(self.state, goal_id, refresh=False).get(goal_id)
        return None

    def _try_abandon_tier3_goal(
        self, goal_id: Optional[str], pos: Optional[_Pos], idle_kind: str, *, env_stalled: bool,
    ) -> bool:
        if goal_id == "gather_food" and not (self.state.in_safe_mode or is_night_shelter_window(self.state.st)):
            # Tactical survival is not a ledger goal. Replan via the timed relocation factory
            # without clearing its food-scout or survey cooldowns.
            self._failure_tier = 2
            self.failure_tier_state = "food_relocate"
            card_hit("C-931", "Tier 3 寻粮挂起不走台账止损，转入定时外迁重规划")
            self.log(f"[loop] {idle_kind} -> 寻粮外迁重规划: target={goal_id}")
            return True
        if goal_id in self._tier3_abandoned_goals or len(self._tier3_abandoned_goals) >= _TIER3_MAX_ABANDONED_GOALS:
            return False

        # Attribute the stop-loss to the selected goal, not to the last failed scout.
        block = self._blocked_goal_environment(goal_id)
        key = None
        prior = None
        if block is not None and block.missing_predicate and pos is not None and (scope := self._escape_scope()) is not None:
            key = scope, block_cell(pos), block.missing_predicate
            prior = self._tier3_abandoned_by_site.get(key)
            if prior is not None and len(prior) >= _TIER3_MAX_ABANDONED_PER_PREDICATE:
                card_hit("C-471", f"同位前置 {block.missing_predicate} 已止损两项目标，保留 {goal_id} 并等候外迁")
                self._set_cooldown_stalled(True)
                self.log(f"[loop] {idle_kind} -> Tier 3 保留 {goal_id}: {block.missing_predicate} 同位止损额度已满")
                return False  # Remain in Tier 3 so the timed relocation path can run.

        abandon_fn = getattr(self.planner, "abandon_goal", None)
        abandoned = bool(goal_id and callable(abandon_fn) and abandon_fn(goal_id, state=self.state))
        if goal_id and callable(abandon_fn) and not abandoned and is_night_shelter_window(self.state.st):
            # A tactical key is not a ledger goal. Keep the night hold out of the escalation loop.
            self._tier3_rejected_night_goals.add(goal_id)
            self._reset_failure_tier(pos)
            card_hit("C-529", "夜间 Tier 3 拒绝非台账目标，解除停滞升级")
            self.log(f"[loop] {idle_kind} -> Tier 3 忽略非台账目标 {goal_id}，交还夜间避险")
            return False
        self.failure_escalations.append("goal_abandoned")
        # 保留其他技能冷却，让规划器正常切换候选。
        self._set_cooldown_stalled(True)
        self.log(f"[loop] {idle_kind} -> Tier 3 goal_abandoned: target={goal_id} abandoned={abandoned}")
        if not abandoned or not goal_id:
            return False
        self._tier3_abandoned_goals.add(goal_id)
        if key is not None:
            if prior is None:
                self._tier3_abandoned_by_site[key] = {goal_id}
            else:
                prior.add(goal_id)
        if len(self._tier3_abandoned_goals) < _TIER3_MAX_ABANDONED_GOALS:
            self._failure_tier = 2
            card_hit("C-443", f"已止损 {goal_id}，同位仍允许切换不同的挂起目标")
        if env_stalled:
            card_hit("C-340", f"Tier 3 止损环境挂起目标 {goal_id}")
        return True

    def _night_hold_site(self, st: dict) -> Optional[tuple[_WorldScope, Cell]]:
        if (
            bare(st.get("dimension") or "overworld") != "overworld" or not is_night_pickaxe_window(st)
            or st.get("on_ground") is not True
            or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
            or self.state.has_contact_fire(st) or self.state.get_in_wall() is not None
            or self.state.get_active_escape()
        ):
            return None
        scope = self._escape_scope()
        pos = self._pos_tuple(st)
        if scope is None or scope[0][0] != "overworld" or pos is None:
            return None
        return scope, block_cell(pos)

    def _night_route_safe(self, st: dict) -> bool:
        return (not (st.get("busy") or st.get("held_controls"))
                and safe_for_night_work(self.state, st, clear_dist=8.0, min_hp=0.0)
                and not _is_urgent_escape_hazard(self.state))

    def _observed_night_mine(self, cell: Cell) -> bool:
        if confirmed_surface(self.state) == cell or not is_in_known_mine(self.state, cell):
            return False
        try:
            blocks = mining_blocks(self.executor, mine_exit_steps.stance_cells(cell))
            return (mine_exit_steps.footing(cell, blocks)
                    and _natural_mine_roof(self.executor, cell) is True)
        except ApiError as exc:
            if exc.kind == FATAL:
                raise
            return False

    def _retry_exposed_night_hold(self, rules: RulePlanner, st: dict, scope: _WorldScope,
                                 reason: str) -> Optional[PlanDecision]:
        state = self.state
        if st.get("is_sleeping") or is_underground(state) or not safe_for_night_work(state, st, clear_dist=12.0):
            return None

        if (build := rules._try_make(BuildSpawnShelter.name, {"mode": "tier1_shelter"}, state)) is not None:
            choice = rules._gate_surface_dispatch(
                state, PlanDecision(build, "rule", f"夜间驻留超时，改派 Tier 1 避难所 ({reason})",
                                    objective_deferred=True),
            )
            if choice.skill is build:
                card_hit("C-1283", "持续露天驻留，复核安全后改派 Tier 1 避难所")
                return choice

        # Bypass only the short scout's failure cooldown once per night and world scope.
        # The environmental suspension, brake and departure checks still apply.
        if self._night_scout_retry_scope != scope and (scout := rules._try_make(
            "scout_island", {"radius": 12}, state, ignore_cooldown=True,
        )) is not None:
            choice = rules._gate_surface_dispatch(
                state, PlanDecision(scout, "rule", f"夜间驻留超时，短程外迁寻找避难站位 ({reason})",
                                    objective_deferred=True, environment_recovery=True),
            )
            if choice.skill is scout:
                self._night_scout_retry_scope = scope
                card_hit("C-1283", "避难所不可派发，单次越过探路冷却尝试 12 格外迁")
                return choice
        return None

    def _night_hold_pit(self, rules: RulePlanner, site: tuple[_WorldScope, Cell]) -> Optional[BreakoutTerrain]:
        state = self.state
        spawn = memo_for(state).get_spawn(dimension="overworld")
        leave_spawn = _in_spawn_column(site[1], spawn)
        skill = BreakoutTerrain(shelter_only=True, leave_spawn_column=leave_spawn)
        if (skill.is_cooling(state) or rules.environment_block(skill.cooldown_key(state)) is not None
                or self._breakout.skill_held(skill.name, chunk_of(state), self._clock())):
            return None
        try:
            dry = _dry_at(self.executor, state, site[1])
            if dry and leave_spawn:
                st = state.st
                dry = self._night_hold_site(st) == site and spawn_column_exit_ready(self.executor, state, st, spawn)
        except ApiError as exc:
            if exc.kind == FATAL:
                raise
            return None
        st = state.st  # The monitor can publish a different stance during the terrain read.
        if (dry and self._night_hold_site(st) == site and self._night_route_safe(st)
                and is_night_shelter_window(st) and not (st.get("is_sleeping") or state.in_safe_mode
                     or state.safety_intent or shelter_at_stance(state, st) is not None)):
            if leave_spawn:
                card_hit("C-1406", "C-1400：出生柱三次夜间复核后允许旁移封坑")
            return skill
        return None

    def _resolve_night_hold(self, decision: PlanDecision, *, retry_due: bool) -> PlanDecision:
        """Only label dawn as the wake condition when the current stance offers refuge."""
        state = self.state
        st = state.st
        previous, self._night_hold_rechecks = self._night_hold_rechecks, None
        recheck_s = _NIGHT_RECHECK_S
        if (site := self._night_hold_site(st)) is not None:
            if state.is_in_sealed_shelter() and shelter_at_stance(state, st):
                return replace(decision, idle_wake_on="day")
            if self._night_route_safe(st):
                covered = self._observed_night_mine(site[1])
                # Terrain reads can overlap a new status from the monitor.
                st = state.st
                if site == self._night_hold_site(st) and self._night_route_safe(st):
                    if covered:
                        return replace(decision, idle_wake_on="day")
                    if isinstance(self.planner, CampaignPlanner) and is_night_shelter_window(st):
                        rules = self.planner.rules
                        shelter, _, _ = rules._diagnose_skill(NightShelter.name, {}, state)
                        if shelter is not None:
                            card_hit("C-615", "夜间驻留点暴露，改派常规避难技能")
                            return PlanDecision(shelter, "rule", f"夜间驻留点暴露，先尝试封洞 ({decision.reason})",
                                                objective_deferred=True)
                        if site not in self._night_mine_refuge_attempts:
                            refuge, _, _ = rules._diagnose_skill(NightShelter.name, {"mine_refuge_only": True}, state)
                            if refuge is not None:
                                self._night_mine_refuge_attempts.add(site)
                                card_hit("C-615", "常规避难不可派发，单次尝试已知矿道避险")
                                return PlanDecision(refuge, "rule", f"夜间常规避难暂不可用，尝试已知矿道 ({decision.reason})",
                                                    objective_deferred=True)
                        if rules.environment_block(NightShelter.goal) is not None:
                            recovery = rules._night_surface_guard(state, st, decision.reason)
                            if recovery is not None and recovery.skill is not None:
                                card_hit("C-615", "围盒和矿道不可派发，沿用夜间预算寻找近处干地")
                                return replace(recovery, objective_deferred=True)
                        if retry_due and (recovery := self._retry_exposed_night_hold(
                            rules, st, site[0], decision.reason,
                        )) is not None:
                            return recovery
                        if not (state.in_safe_mode or state.safety_intent or st.get("is_sleeping")
                                or shelter_at_stance(state, st) is not None):
                            now = self._clock()
                            # Count completed 4s waits, not planner polls (normally every 0.2s).
                            due, count = previous[1:] if previous is not None and previous[0] == site else (
                                now + _NIGHT_RECHECK_S, 0)
                            if now >= due:
                                count = min(3, count + 1)
                                due = now + _NIGHT_RECHECK_S
                                if count == 3 and (pit := self._night_hold_pit(rules, site)) is not None:
                                    card_hit("C-1352", "同一露天干地三次复核仍无避难路线，派发两格速埋")
                                    where = "旁移出出生柱后速埋" if pit.leave_spawn_column else "尝试就地速埋"
                                    return PlanDecision(pit, "rule", f"连续夜间复核无可用避难路线，{where}",
                                                        objective_deferred=True)
                            self._night_hold_rechecks = site, due, count
                            recheck_s = due - now
        card_hit("C-615", "夜间未确认安全避难点，不以天亮为唤醒条件")
        return replace(decision, reason=f"夜间未确认安全避难点，下一拍复核 ({decision.reason})",
                       idle_wake_on=_NIGHT_RECHECK_WAKE, cooldown_remaining_s=min(
                           recheck_s, decision.cooldown_remaining_s or _NIGHT_RECHECK_S))

    def _escape_scope(self) -> Optional[_WorldScope]:
        st = self.state.st
        if self._status_unready(st) or self._is_dead_now() or st.get("dimension_changing"):
            return None
        return self.state.world_scope(), st.get("server"), st.get("username")

    @staticmethod
    def _escape_displacement(start: Optional[_Pos], end: Optional[_Pos]) -> bool:
        return start is not None and end is not None and (
            math.hypot(end[0] - start[0], end[2] - start[2]) >= 10.0 or end[1] - start[1] >= 4.0
        )

    def _escape_position(self) -> Optional[_Pos]:
        generation = self.state._status_generation
        st = self.state.refresh_status(self.client, max_age_s=0)
        scope = self._escape_scope()
        if scope != self._failure_tier_scope:
            self._failure_tier_scope = None
        if scope is not None and generation == self.state._status_generation:
            return self._pos_tuple(st)
        return None

    def _escape_probe_error(self, error: ApiError) -> None:
        if error.kind == FATAL:
            raise error
        if error.code in SESSION_CODES or error.code == "not_ready":
            self._failure_tier_scope = None

    def _observe_tier_anchor(self, pos: Optional[_Pos], monitor: Optional[SafetyMonitor]) -> None:
        if not self._failure_tier:
            return
        scope = self._escape_scope()
        if scope is None or getattr(monitor, "session_error", None):
            self._failure_tier_scope = None
            return
        anchoring = self._failure_tier_scope != scope or self._failure_tier_pos is None
        if not anchoring and not self._escape_displacement(self._failure_tier_pos, pos):
            return
        try:
            current = self._escape_position()
        except ApiError as error:
            self._escape_probe_error(error)
            return
        if getattr(monitor, "session_error", None):
            self._failure_tier_scope = None
        elif current is not None and scope == self._escape_scope():
            if anchoring:
                self._failure_tier_scope, self._failure_tier_pos = scope, current
            elif self._escape_displacement(self._failure_tier_pos, current):
                self._reset_failure_tier(current)

    def _escape_counts(self) -> Optional[dict[str, int]]:
        self.state.invalidate_inventory()  # Passive pickup need not dirty the cache.
        inv = self.state.refresh_inventory(self.client)
        if not self.state.inventory_dirty and inv.get("ready") is not False and isinstance(inv.get("items"), list):
            return _inv_fingerprint(inv)
        return None

    def _escape_advancements(self) -> Optional[set[str]]:
        if not callable(read := getattr(self.client, "advancements", None)):
            return None
        response = read(status="completed", include_recipes=False)
        rows = response.get("advancements")
        if response.get("ready") is not False and isinstance(rows, list):
            return {row["id"] for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)}
        return None

    def _escape_baseline(self) -> Optional[_EscapeBaseline]:
        try:
            scope = self._escape_scope()
            pos = self._escape_position()
            if pos is not None and scope is not None and scope == self._failure_tier_scope == self._escape_scope():
                counts, advancements = self._escape_counts(), self._escape_advancements()
                if scope == self._escape_scope():
                    return _EscapeBaseline(scope, pos, counts, advancements)
        except ApiError as error:
            self._escape_probe_error(error)
        return None

    def _observe_escape_progress(self, before: _EscapeBaseline, monitor: Optional[SafetyMonitor]) -> None:
        if getattr(monitor, "session_error", None):
            self._failure_tier_scope = None
            return
        try:
            end = self._escape_position()
            if end is None or before.scope != self._escape_scope() or before.scope != self._failure_tier_scope:
                return
            progressed = self._escape_displacement(before.pos, end) or self._escape_displacement(self._failure_tier_pos, end)
            if not progressed:
                if before.counts is not None and (counts := self._escape_counts()) is not None:
                    progressed = any(n > before.counts.get(item, 0) for item, n in counts.items())
                if not progressed and before.advancements is not None and (advs := self._escape_advancements()) is not None:
                    progressed = not advs.issubset(before.advancements)
                if progressed:
                    end = self._escape_position()
        except ApiError as error:
            self._escape_probe_error(error)
            return
        if getattr(monitor, "session_error", None):
            self._failure_tier_scope = None
        elif end is not None and before.scope == self._failure_tier_scope == self._escape_scope():
            if progressed:
                card_hit("C-105", "探索或逃生取得实质进展，重置失败层级")
                self._reset_failure_tier(end)
            else:
                card_hit("C-105", "探索或逃生无实质进展，保留失败层级")

    def _note_safety_pause(self, skill: Skill, cause: tuple[str, str], elapsed_s: float) -> float:
        """Count rapid safety pauses of one skill and cool it down after three.

        The safety layer pauses smelting/travel before the skill emits an action; treating
        that as an ordinary failure would charge the goal, so the loop used to clear the
        fast-fail streak and dispatch the same skill again immediately. That produced
        thousands of 0-second starts per minute in ep-000956. Keep the skill's materials
        untouched, but stop re-dispatching the same skill/target/chunk for 15..30 seconds.
        Counts are kept per skill/target/chunk (cause must repeat) so alternating paused
        skills cannot reset each other's streak, while a changing reason starts over.
        """
        target = skill.goal
        chunk = chunk_of(self.state)
        slot: _SafetyPauseSlot = (skill.name, target, chunk)
        streaks = self._safety_pause_streaks
        if elapsed_s >= 1.0:
            streaks.pop(slot, None)
            return 0.0
        previous = streaks.get(slot)
        streak = previous[1] + 1 if previous is not None and previous[0] == cause else 1
        streaks[slot] = (cause, streak)
        if len(streaks) > 32:
            self._safety_pause_streaks = {slot: (cause, streak)}
        if streak < 3:
            return 0.0
        cooldown_s = min(30.0, 15.0 + 5.0 * (streak - 3))
        skill.mark_failed(cooldown_s=cooldown_s)
        self._safety_pause_cooldowns[slot] = self._clock() + cooldown_s
        card_hit("C-1521", f"同一技能安全暂停秒败 ×{streak}：{skill.name} 按目标/区块冷却 {cooldown_s:g}s")
        self.log(f"[loop] 安全暂停秒败 {skill.name} ({cause[0]}/{cause[1]}) ×{streak}: 冷却 {cooldown_s:g}s")
        return cooldown_s

    def _clear_safety_pause_streaks(self, skill: Skill) -> None:
        """A successful run of this skill/target/chunk ends its rapid-pause streak."""
        target = skill.goal
        chunk = chunk_of(self.state)
        self._safety_pause_streaks.pop((skill.name, target, chunk), None)

    def _safety_pause_held(self, skill: Skill, now: float) -> bool:
        """Whether a recent safety-pause cooldown still blocks this skill/target/chunk."""
        key = (skill.name, skill.goal, chunk_of(self.state))
        until = self._safety_pause_cooldowns.get(key)
        if until is None:
            return False
        if until > now:
            return True
        self._safety_pause_cooldowns.pop(key, None)
        if len(self._safety_pause_cooldowns) > 16:
            self._safety_pause_cooldowns = {k: v for k, v in self._safety_pause_cooldowns.items() if v > now}
        return False

    def _finish_skill_attempt(
        self, skill: Skill, outcome: str, error_code: str, elapsed_s: float, *,
        path_streak: int = 0, ordinary_cooldown: bool = True, session_interrupted: bool = False,
        error_msg: str = "", error: BaseException | None = None, brake_outcome: str | None = None,
        main_path: bool = False, safety_return: bool = False, filler: bool = False,
        close_flee_retry: bool = False,
    ) -> float:
        """Preserve ordinary cooldowns and return the delay before the next dispatch."""
        if filler:
            return 0.0
        if outcome != "env_blocked" and not session_interrupted and isinstance(self.planner, CampaignPlanner):
            self.planner.rules.clear_observation_streak(skill.attempted_scope)
            if (brake_outcome != "safety_preempted" and error_code not in ("safety_preempted", "void_risk")
                    and isinstance(skill, GatherFood)):
                self.planner.rules._food_search.record_gather_result(self.state, skill, missing_food=False)
        if (ordinary_cooldown and not session_interrupted and isinstance(skill, GatherFood) and skill.wide_search
                and (brake_outcome == "safety_preempted" or error_code in ("safety_preempted", "void_risk"))):
            card_hit("C-969", "宽域补粮被安全层抢占，脱险后立即重新评估食源")
            if isinstance(self.planner, CampaignPlanner):
                self.planner.rules._food_search.preempted_wide_scope = self.state.world_scope()
            self._fast_fail_streak = None
            return 0.0
        temporary_worksite = brake_ledger.temporary_worksite_failure(error_msg, error)
        cooldown_s = None
        defense_acted = isinstance(skill, EmergencyEscape) and skill.stalled_flee_acted
        fast_failure = (not session_interrupted and outcome != "completed" and elapsed_s < 1.0
                        and self.state.get_in_wall() is None)
        fast_escape = fast_failure and skill.name == "emergency_escape"
        if defense_acted:
            clear_flee_retry(self.state)
            self._relog_escape_failure = None
            if fast_escape:
                card_hit("C-970", "已有实际攻防动作的快退出不累计探路退避")
        elif fast_escape and ordinary_cooldown and not close_flee_retry:
            card_hit("C-825", "应急技能快失败后不写入冷却")
        elif outcome != "completed" and ordinary_cooldown and not (temporary_worksite or close_flee_retry):
            cap = self.config.failure_cooldown_cap_s
            if path_streak >= 3:
                cooldown_s = 3 * skill.cooldown_s if cap is None else min(cap, 1.5 * skill.cooldown_s)
            else:
                cooldown_s = skill.cooldown_s if cap is None else min(cap, skill.cooldown_s)

        delay = 0.0
        if not fast_failure or defense_acted or close_flee_retry:
            self._fast_fail_streak = None
        elif skill.name == "emergency_escape" and error_code == "interrupted" and (
            (st := self.state.st).get("on_fire")
            or _requires_physical_escape(st, read_block=partial(get_block_snapshot, self.client, force=True))
        ):
            card_hit("C-362", "物理险情持续时，应急中断不计入快失败退避")
            self._fast_fail_streak = None
        else:
            key = (skill.name, skill.attempted_scope, "", "") if fast_escape else (
                skill.name, skill.attempted_scope, outcome, error_code
            )
            previous = self._fast_fail_streak
            streak = previous[1] + 1 if previous is not None and previous[0] == key else 1
            self._fast_fail_streak = (key, streak)
            if streak >= 3 and fast_escape:
                delay = 0.5
                if skill.args.get("intent") == "flee":
                    mark_fast_flee_stall(self.state)
                    card_hit("C-825", "连续快失败，允许下轮尝试一次逃生兜底但不封锁应急技能")
            elif streak >= 3:
                delay = 0.5 * 2 ** min(streak - 3, 4)
                if not temporary_worksite:
                    cooldown_s = max(cooldown_s or 0.0, skill.cooldown_s, min(30.0, 4.0 * streak))
                    self.log(f"[loop] 快失败退避 {skill.name} ({outcome}/{error_code}) ×{streak}: "
                             f"等待 {delay:g}s，冷却 {cooldown_s:g}s")
        if cooldown_s is not None:
            skill.mark_failed(cooldown_s=cooldown_s)
        if not session_interrupted:
            self._record_brake_result(skill, brake_outcome or outcome, error_code, error_msg, error,
                                      main_path=main_path, safety_return=safety_return)
        return delay

    def _record_brake_result(
        self, skill: Skill, outcome: str, code: str, message: str, error: BaseException | None = None,
        *, main_path: bool = False, safety_return: bool = False,
    ) -> None:
        response = brake_ledger.record_failure(
            self.state, skill.name, outcome, code, message, error, now=self._clock(),
            main_path=main_path, safety_return=safety_return,
            args=skill.args, client=self.client, shaft_redirect=skill.shaft_redirect,
        )
        if response is not None and self.observer is not None:
            self.observer.on_brake_response(rec("brake_response", response.payload()))

    @staticmethod
    def _count_for_stop_loss(skill: Skill) -> bool:
        return not isinstance(skill, DescendCanopy) and (
            not isinstance(skill, SmeltIron) or skill.attempted_scope != skill.goal
        )

    def _load_checkpoint_if_configured(self) -> None:
        path = self.config.checkpoint_path
        if not path:
            return
        self._checkpoint_needs_backup = True
        try:
            leases = []
            memo = memo_for(self.state)
            if not memo.load_checkpoint(path, furnace_leases_out=leases, log=self.log):
                return
            self._checkpoint_needs_backup = False
            self._checkpoint_revision = memo.checkpoint_revision
            if leases:
                book = lease_book_for(self.state)
                restored = book.import_leases(leases)
                if restored:
                    self._checkpoint_lease_signature = book.checkpoint_signature()
                    card_hit("C-260", "启动时从检查点恢复熔炉租约")
                if restored < len(leases):
                    self.log(f"[loop] 检查点跳过 {len(leases) - restored} 条 ({path}): 无效、过期或重复的熔炉租约")
                    card_hit("C-1253", "启动时报告未恢复的检查点熔炉租约")
        except Exception as e:
            self.log(f"[loop] 检查点载入失败 ({path}): {e}")
            card_hit("C-1253", "报告启动时恢复检查点的异常")

    def _save_checkpoint_if_configured(self, *, only_if_leases_changed: bool = False) -> bool:
        path = self.config.checkpoint_path
        if not path:
            return False
        try:
            book = lease_book_for(self.state)
            signature = book.checkpoint_signature()
            changed = signature != self._checkpoint_lease_signature
            memo = memo_for(self.state)
            revision = memo.checkpoint_revision
            if only_if_leases_changed and not changed and revision == self._checkpoint_revision:
                return False
            if self._checkpoint_needs_backup:
                target = Path(path)
                try:
                    original = target.resolve(strict=True)
                except FileNotFoundError:
                    pass  # First start: there is no original to preserve.
                else:
                    backup = target.with_name(f"{target.name}.bad-{time.time_ns()}")
                    # The checkpoint writer uses atomic replacement; the link keeps the original bytes.
                    os.link(original, backup)
                    self.log(f"[loop] 损坏检查点已备份: {backup}")
                    card_hit("C-1253", "保存新检查点前留底未能载入的原文件")
                self._checkpoint_needs_backup = False
            memo.save_checkpoint(path, furnace_leases=book.export_leases())
            self._checkpoint_revision = revision
            self._checkpoint_lease_signature = signature
            if changed:
                card_hit("C-260", "活跃熔炉租约变更已写入检查点")
            return True
        except Exception as e:
            self.log(f"[loop] 保存检查点失败 ({path}): {e}")
            return False

    def _maybe_save_checkpoint_on_progress(self, *, force: bool = False) -> None:
        if not self.config.checkpoint_path:
            return
        completed_advs = set(self._server_advancements)
        if self.observer is not None:
            completed_advs.update(self.observer.server_advancements)
        if hasattr(self.planner, "rules") and hasattr(self.planner.rules, "completed_advancements"):
            completed_advs.update(self.planner.rules.completed_advancements)
        active = getattr(getattr(self.planner, "rules", None), "active_goals", ()) or ()
        newly_achieved = False
        for g in active:
            if g.id not in self._checkpoint_achieved_goals and is_goal_achieved(g, self.state, completed_advs):
                self._checkpoint_achieved_goals.add(g.id)
                newly_achieved = True
        self._save_checkpoint_if_configured(only_if_leases_changed=not (force or newly_achieved))

    def _record_current_biome(self) -> Optional[str]:
        """零额外 HTTP 成本：直接从当前 `/status` 快照将脚下群系及锚点坐标写入 `WorldResourceMemo`。"""
        if not self.state.ready or self._is_dead_now():
            return None
        observed_at = self.state.status_at
        st = self.state.st or {}
        raw_biome = st.get("biome")
        if not isinstance(raw_biome, str) or not raw_biome.strip():
            return None
        dim = str(st.get("dimension") or "overworld")
        if observed_at != self.state.status_at:
            return None
        try:
            if memo_for(self.state).record_biome(raw_biome, pos=st.get("pos"), dimension=dim, observed_at=observed_at):
                return bare(raw_biome).strip().lower()
        except Exception:
            return None
        return None

    def _maybe_radar_scan(self, *, idle: bool = False) -> None:
        """Single-flight §3.3 panorama per 32-block XYZ cell; never wait on the action/safety path."""
        if not self.config.enable_roadside_scan:
            return
        find_blocks = getattr(self.client, "find_blocks", None)
        if not callable(find_blocks):
            return
        st = self.state.st
        scope = self.state.world_scope()
        dim = bare(st.get("dimension") or "overworld").strip().lower()
        if dim != scope[0] or not st.get("ready") or self._is_dead_now():
            return
        pos = self._pos_tuple(st)
        if pos is None:
            return

        gy = math.floor((pos[1] + _RADAR_Y_OFFSET) / _RADAR_CELL_SIZE)
        if scope != self._radar_scope:
            self._radar_scope = scope
            self._radar_pos = None
            self._radar_dist = 0.0
            self._radar_layer = gy
            self._radar_needs_panorama = True
        prev, self._radar_pos = self._radar_pos, pos
        displacement = math.hypot(pos[0] - prev[0], pos[2] - prev[2]) if prev is not None else 0.0
        self._radar_dist += displacement
        moved = self._radar_dist >= _RADAR_CELL_SIZE
        changed_layer = gy != self._radar_layer
        memo = memo_for(self.state)

        if (pending := self._radar_pending) is not None and pending.done():
            self._radar_pending = None
            observed_scope, origin, cell, scans, error = pending.result()
            if observed_scope == scope == self.state.world_scope():
                discoveries: set[str] = set()
                for lane, tags, payload in scans:
                    self._radar_scanned[lane].add(cell)
                    memo.ingest_find_blocks(payload, dimension=dim, origin=origin, radar_tags=tags, discoveries=discoveries)
                    if lane == 0 and discoveries:
                        card_hit("C-304", "独立稀有结构雷达用清洗后指纹登记地标")
                if discoveries:
                    card_hit("C-259", "雷达登记新结构或群系指纹")
                    self.log(f"[loop] 远距雷达发现新地标: {', '.join(sorted(discoveries))}")
            if error is not None:
                raise error

        if self.state.safety_intent or self.state.active_escape_intent:
            return
        if st.get("on_ground") is False and not ((moved or changed_layer) and st.get("in_water")):
            return
        gx, gz = memo.mark_grid_visited(pos, dimension=dim)
        cell = (dim, gx, gy, gz)
        panorama = self._radar_needs_panorama
        radius = max(1, min(128, int(self.config.radar_scan_radius)))
        lava_leads_without_access = False
        buried_lava_ignored = False
        lanes: tuple[dict[str, tuple[str, ...]] | None, ...] = _roadside_structure_blocks(dim)
        if dim == "overworld" and ((empty_bucket := self.state.count("bucket") > 0)
                                   or self.state.count("water_bucket") > 0):
            # Keep the water slot reserved so a water bucket alone can still use the same lava slot.
            lanes = (*lanes, _RADAR_WATER_TAGS if empty_bucket else None)
            if (cell not in self._radar_scanned[len(lanes)]
                    and not all(is_goal_achieved(GOAL_MAP[goal], self.state, self._server_advancements)
                                for goal in ("lava_bucket", "form_obsidian", "enter_the_nether"))):
                sources = memo.query("lava_source", dimension=dim)
                for entry in sources:
                    if (entry.status != "reachable" or math.dist(pos, block_center(entry.pos)) > radius
                            or memo.lava_cooling(entry.pos, dimension=dim)):
                        continue
                    # A verified underground bank is not evidence of surface access.
                    if pos[1] >= SURFACE_LAVA_MIN_Y > entry.pos[1]:
                        buried_lava_ignored = True
                        continue
                    break
                else:
                    lava_leads_without_access = bool(sources)
                    lanes = (*lanes, _RADAR_LAVA_TAGS)
        if (dim == "overworld" and not self.state.inventory_dirty
                and self.state.count("coal") + self.state.count("charcoal") < 2
                and best_pickaxe(self.state) in STONE_OR_BETTER_PICKS):
            lanes = (*lanes, *((None,) * (4 - len(lanes))), _RADAR_COAL_TAGS)
        if all(not tags or cell in scanned for tags, scanned in zip(lanes, self._radar_scanned)):
            if (
                prev is not None
                and math.floor(prev[1] / _RADAR_CELL_SIZE) != math.floor(pos[1] / _RADAR_CELL_SIZE)
                and math.floor((prev[1] + _RADAR_Y_OFFSET) / _RADAR_CELL_SIZE) == gy
                and prev[0] // _RADAR_CELL_SIZE == gx and prev[2] // _RADAR_CELL_SIZE == gz
            ):
                card_hit("C-374", "偏移 Y 层边界后复用同列已扫雷达格")
            self._radar_needs_panorama = False
            return
        if self._radar_pending is not None or not (panorama or moved or changed_layer or (idle and displacement == 0)):
            return
        now = self._clock()
        if self._radar_retry is not None and self._radar_retry[0] == cell and now < self._radar_retry[1]:
            return

        self._radar_needs_panorama = False
        self._radar_dist = 0.0
        self._radar_retry = (cell, now + max(1.0, self.config.roadside_scan_interval_s))
        if moved:
            self._record_current_biome()
        routes = []
        for lane, tags in enumerate(lanes):
            if not tags or cell in self._radar_scanned[lane]:
                continue
            if lane == 1 and (confirmed := memo.confirmed_biome_tags(_RADAR_BIOME_TAGS, dimension=dim)):
                filtered = {block: kinds for block, kinds in tags.items() if confirmed.isdisjoint(kinds)}
                if len(filtered) < len(tags):
                    card_hit("C-304", "次级雷达跳过同维度已实踩群系的指纹")
                tags = filtered
                if not tags:
                    self._radar_scanned[lane].add(cell)
                    continue
            routes.append((lane, tags))
        if not routes:
            return
        # Anchor to the last dispatch, not the last observation: landing or a pending scan can defer this one.
        self._radar_layer = gy
        if changed_layer:
            card_hit("C-332", "切换 Y 层后启动未扫网格的 128 格雷达")
        future = self._radar_pending = Future()
        coal_radius = min(radius, 48) if is_underground(self.state) else radius

        def scan() -> None:
            scans = []
            error = None
            try:
                for i, (lane, tags) in enumerate(routes):
                    if self.state.world_scope() != scope:
                        break
                    if lane == 2:
                        if self.state.count("bucket") <= 0:
                            continue
                        card_hit("C-1193", "携带空桶时独立扫描附近的天然水源")
                        payload = self._read_roadside_blocks(find_blocks, list(tags), min(radius, 48), 48)
                    elif tags is _RADAR_LAVA_TAGS:
                        if self.state.count("bucket") <= 0 and self.state.count("water_bucket") <= 0:
                            continue
                        card_hit("C-1296", "持桶且仍缺岩浆线进度与可用源格，后台远扫岩浆")
                        if lava_leads_without_access:
                            card_hit("C-1333", "已记岩浆没有近场可用岸位，继续远扫其他岩浆")
                        if buried_lava_ignored:
                            card_hit("C-1334", "深层已记站位不阻断地表岩浆远扫")
                        payload = self._read_roadside_blocks(find_blocks, list(tags), radius, 64)
                    elif tags is _RADAR_COAL_TAGS:
                        card_hit("C-1343", "原 C-1316：独立扫描煤矿并记入暴露矿石台账")
                        payload = self._read_roadside_blocks(find_blocks, list(tags), coal_radius, 48)
                    else:
                        if i:
                            card_hit("C-304", "同一后台雷达续发独立的次级请求")
                        elif dim != "overworld":
                            card_hit("C-304", "雷达只请求当前非主世界维度的结构指纹")
                        payload = self._read_roadside_blocks(find_blocks, list(tags), radius, 64)
                    if payload is not None:
                        scans.append((lane, tags, payload))
            except Exception as exc:
                error = exc  # Publish earlier successes before propagating a fatal error.
            future.set_result((scope, pos, cell, scans, error))

        if moved:
            card_hit("C-259", "行进累计32格补扫并登记脚下群系")
        else:
            card_hit("C-259", "落地或静止空档启动全景雷达")
        Thread(target=scan, name="world-radar", daemon=True).start()

    @staticmethod
    def _read_roadside_blocks(find_blocks, types: list[str], radius: int, limit: int) -> dict | None:
        try:
            response = find_blocks(types=types, radius=radius, limit=limit)
        except ApiError as e:
            if e.kind == FATAL:
                raise
            return None
        if not isinstance(response, dict):
            return None
        payload = response.get("result", response) if "blocks" not in response else response
        return payload if isinstance(payload, dict) and isinstance(payload.get("blocks"), (list, dict)) else None

    def _maybe_roadside_scan(self, force: bool = False) -> list[str]:
        """Retain the existing near-field cadence for ores, signs and opportunity entities."""
        if not self.config.enable_roadside_scan:
            return []
        if not self.state.ready or self._is_dead_now():
            return []
        now = float(self._clock())
        dim = str(self.state.st.get("dimension") or "overworld")
        cur_pos = self._pos_tuple(self.state.st)
        if self._last_roadside_scan_pos is None and cur_pos is not None:
            self._last_roadside_scan_pos = cur_pos
            self._last_roadside_scan_dim = dim
        move_dist = max(0.0, float(self.config.roadside_scan_move_dist))
        moved_trigger = False
        if move_dist > 0 and cur_pos is not None and self._last_roadside_scan_pos is not None:
            if self._last_roadside_scan_dim is not None and dim != self._last_roadside_scan_dim:
                moved_trigger = True
            elif math.dist(cur_pos, self._last_roadside_scan_pos) >= move_dist:
                moved_trigger = True
        interval_s = max(0.0, float(self.config.roadside_scan_interval_s))
        raw_rtt = getattr(self.client, "smoothed_rtt_s", 0.0)
        high_rtt = (float(raw_rtt) if isinstance(raw_rtt, (int, float)) and not isinstance(raw_rtt, bool) else 0.0) > 0.25
        if high_rtt:
            # 高 RTT 下原地未移动不靠 5s 定时白发 find_blocks + get_entities；放大静止间隔至 45s
            eff_interval_s = max(interval_s, 45.0)
        else:
            eff_interval_s = interval_s
        if not force and not moved_trigger and (now - self._last_roadside_scan_at) < eff_interval_s:
            return []
        self._last_roadside_scan_at = now
        self._last_roadside_scan_pos = cur_pos
        self._last_roadside_scan_dim = dim

        radius = max(1, int(self.config.roadside_scan_radius))
        limit = max(1, int(self.config.roadside_scan_limit))
        memo = memo_for(self.state)
        newly_recorded: list[str] = []
        if new_biome := self._record_current_biome():
            newly_recorded.append(new_biome)

        need_cane = 0
        if dim.removeprefix("minecraft:") == "overworld" and isinstance(self.planner, CampaignPlanner):
            rules = self.planner.rules
            enchant = rules.ledger_map.get("enchant_item")
            if (enchant in rules.active_goals and rules._post_diamond_quota(self.state) is not None
                    and not is_goal_achieved(enchant, self.state, rules.completed_advancements)
                    and cur_pos is not None and not is_in_known_mine(self.state, cur_pos)):
                _, need_cane = enchant_book_material_needs(self.state)

        find_blocks = getattr(self.client, "find_blocks", None)
        if callable(find_blocks):
            if ores := ores_for_dimension(dim):
                card_hit("C-259", "独立近距扫描裸露矿石")
                payload = self._read_roadside_blocks(find_blocks, list(ores), radius, limit)
                if payload is not None:
                    rows = payload["blocks"]
                    if isinstance(rows, dict):
                        rows = [{"name": name, "pos": info.get("nearest", info.get("pos")), "dist": info.get("dist")}
                                for name, info in rows.items() if isinstance(info, dict)]
                    record_ore_observations(self.state, rows, dimension=dim, origin=cur_pos)
            if dim == "overworld" and mine_web_survey_needed(self.state, memo):
                payload = self._read_roadside_blocks(find_blocks, ["cobweb"], min(radius, 24), 8)
                if payload is not None and memo.ingest_find_blocks(
                    payload, dimension=dim, origin=cur_pos, radar_tags={"cobweb": ("mineshaft",)},
                ):
                    card_hit("C-999", "井下沿途扫到蜘蛛网，登记为采线线索")
            has_lava_kit = self.state.count("bucket") or iron_pick_count(self.state)
            if has_lava_kit and (moved_trigger or (dim == "overworld"
                    and not is_goal_achieved(GOAL_MAP["lava_bucket"], self.state, self._server_advancements)
                    and not memo.query("lava_source", dimension=dim))):
                lava_scope = self.state.world_scope()
                payload = self._read_roadside_blocks(find_blocks, ["lava", "lava_cauldron"], min(radius, 16), 8)
                if payload is not None and self.state.world_scope() == lava_scope:
                    memo.ingest_find_blocks(payload, dimension=dim, origin=cur_pos)
            survey_lava_stance(self.executor, self.state, self.state.st)
            if need_cane:
                payload = self._read_roadside_blocks(find_blocks, ["sugar_cane"], min(radius, 24), 8)
                if payload is not None and memo.ingest_find_blocks(
                    payload, dimension=dim, origin=cur_pos, radar_tags={"sugar_cane": ("sugar_cane",)},
                ):
                    card_hit("C-1021", "沿途记录观察到的甘蔗，供附魔用书")
            if self.state.count("glow_ink_sac") >= 1:
                payload = self._read_roadside_blocks(find_blocks, list(SIGN_BLOCKS), radius, limit)
                if payload is not None:
                    memo.ingest_find_blocks(payload, dimension=dim, origin=cur_pos)
            survey_pending_frogspawn(self.executor, self.state)

        get_entities = getattr(self.client, "get_entities", None)
        if callable(get_entities):
            resp = None
            scope = self.state.world_scope()
            overworld = scope[0] == "overworld"
            base_types = _ROADSIDE_OVERWORLD_ENTITIES if overworld else _ROADSIDE_OPPORTUNITY_ENTITIES
            extra_types = self.planner.rules.roadside_opportunity_types() if isinstance(self.planner, CampaignPlanner) else ()
            types = tuple(dict.fromkeys((*base_types, *extra_types))) if extra_types else base_types
            record_entities = overworld or bool(extra_types) or "hostile" in types
            if record_entities:
                observed_at = time.monotonic()
            try:
                resp = get_entities(radius=radius, types=list(types))
            except ApiError as e:
                if e.kind == FATAL:
                    raise
            except Exception:
                resp = None
            if isinstance(resp, dict):
                payload = (
                    resp.get("result")
                    if "entities" not in resp and isinstance(resp.get("result"), dict)
                    else resp
                )
                entities = payload.get("entities")
                if isinstance(entities, list):
                    if record_entities and payload.get("ready") is not False:
                        self.state.record_entity_observation(scope, observed_at, cur_pos, radius, types, entities)
                    if overworld and self.state.world_scope() == scope:
                        memo.record_objective_entities(scope, entities)
                    for ent in entities:
                        if not isinstance(ent, dict):
                            continue
                        pos = ent.get("pos")
                        if pos is None:
                            continue
                        name = bare(ent.get("name")).strip().lower() if ent.get("name") else ""
                        etype = bare(ent.get("type")).strip().lower() if ent.get("type") else ""
                        kind = (
                            name if name in _ROADSIDE_OPPORTUNITY_ENTITY_SET
                            else (etype if etype in _ROADSIDE_OPPORTUNITY_ENTITY_SET else "")
                        )
                        if not kind:
                            continue
                        try:
                            if memo.record_landmark(
                                kind, pos, dimension=dim,
                                meta={"entity": kind, "source": "roadside_scan"},
                            ):
                                newly_recorded.append(kind)
                        except Exception:
                            continue
                        for mapped_tag in entity_landmark_tags(kind):
                            if mapped_tag == kind:
                                continue
                            try:
                                if memo.record_landmark(
                                    mapped_tag, pos, dimension=dim,
                                    meta={"entity": kind, "source": "roadside_scan"},
                                ):
                                    newly_recorded.append(mapped_tag)
                            except Exception:
                                continue

        if newly_recorded:
            self.log(f"[loop] 沿途增量扫描发现新地标: {', '.join(newly_recorded)}")
        return newly_recorded

    def _acknowledge_safety_intent(self, *, completed: bool) -> None:
        raw = getattr(self.state, "safety_intent", None)
        if raw is None:
            return
        should_clear = completed
        if not should_clear:
            st = self.state.snapshot()
            kind = (
                str(raw.get("kind") or raw.get("intent") or "").strip().lower()
                if isinstance(raw, dict)
                else (raw.strip().lower() if isinstance(raw, str) else "")
            )
            if kind in ("escape_lava", "lava") and not st.get("in_lava"):
                should_clear = True
            elif (kind == "douse" and not st.get("on_fire") and not st.get("in_lava")
                  and not self.state.has_contact_fire(st)):
                should_clear = True
            elif kind == "surface" and not st.get("in_water") and not st.get("submerged"):
                should_clear = True
        if should_clear:
            setter = getattr(self.state, "set_safety_intent", None)
            if callable(setter):
                setter(None)
            else:
                self.state.safety_intent = None
            if completed:
                clear_hurt = getattr(self.state, "clear_recent_hurt", None)
                if callable(clear_hurt):
                    clear_hurt()

    def _maybe_set_hurt_flee_intent(self, failed_name: str, extra: dict) -> None:
        """先拉取受击来源；排除窒息或接触火焰后才借敌情生成 flee 意图。"""
        if failed_name == "emergency_escape":
            return
        if extra.get("cause", extra.get("interrupted_by")) != "hurt":
            return
        if self.state.get_in_wall() is not None or self.state.has_contact_fire():
            return
        # A hurt receipt can arrive on a skipped /events frame. The closest
        # hostile or an earlier hurt event cannot establish this hit's source.
        try:
            self.state.drain(self.client)
        except ApiError as e:
            if e.kind == FATAL:
                raise
        if self.state.get_in_wall() is not None or self.state.has_contact_fire():
            return
        st = self.state.snapshot()
        hostile = extra.get("nearest_hostile") or st.get("nearest_hostile")
        hname = ""
        hdist = 99.0
        if isinstance(hostile, dict) and bare(hostile.get("name")).strip().lower() == "enderman":
            hostile = safety_proximity_hostile(self.state, {**st, "nearest_hostile": hostile})
            if not hostile:
                hit_flee = next((h for h in self.safety.hazards(self.state) if h.get("hurt_triggered")), None)
                if hit_flee is not None:
                    hname, hdist = hit_flee["hostile"], hit_flee["dist"]
                elif not self.state.get_recent_hurt():
                    hname, hdist = "hostile", 16.0  # The action receipt confirms hurt, not its attacker.
                else:
                    return
                card_hit("C-203", "受击中断不把未确认的最近末影人标为攻击者")
        if isinstance(hostile, dict) and hostile:
            try:
                raw_d = float(hostile.get("dist", 99.0))
                if math.isfinite(raw_d):
                    hdist = raw_d
            except (TypeError, ValueError):
                hdist = 99.0
            hname = bare(hostile.get("name") or "").strip().lower()
        if not math.isfinite(hdist) or hdist > 18.0:
            recent_hurt = self.state.get_recent_hurt(max_age_s=4.0) if hasattr(self.state, "get_recent_hurt") else None
            if isinstance(recent_hurt, dict):
                hurt_src = str(recent_hurt.get("source") or "").strip().lower()
                src_ent = recent_hurt.get("source_entity") if isinstance(recent_hurt.get("source_entity"), dict) else {}
                src_name = bare(src_ent.get("name") or "").strip().lower()
                if hurt_src == "arrow" or src_name:
                    hname = src_name or ("skeleton" if hurt_src == "arrow" else "hostile")
                    hdist = min(hdist, 16.0)
                else:
                    return
            else:
                return
        raw_hp = extra.get("health", st.get("health", 20.0))
        try:
            hp = float(raw_hp)
        except (TypeError, ValueError):
            hp = 20.0
        combat_skills = {"hunt_mob", "deflect_skeleton_arrow", "shoot_mob", "fire_crossbow", "sniper_duel"}
        if failed_name in combat_skills and hp > 12.0:
            return
        if has_equipped_armor(self.state) and hp > 16.0:
            return
        hname = hname or "hostile"
        now = time.monotonic()
        intent = {
            "kind": "flee",
            "why": f"受击应急脱险 {hname} 距离 {hdist:g}",
            "severity": "soft",
            "source": "hurt_interrupt",
            "hostile": hname,
            "dist": hdist,
            "at": now,
            "expires_at": now + 10.0,
        }
        setter = getattr(self.state, "set_safety_intent", None)
        if callable(setter):
            setter(intent)
        else:
            self.state.safety_intent = intent

    def _resolve_goal_spec(self, gid: str) -> Optional[GoalSpec]:
        if hasattr(self.planner, "rules") and hasattr(self.planner.rules, "ledger_map"):
            g = self.planner.rules.ledger_map.get(gid)
            if g is not None:
                return g
        if self.observer is not None and hasattr(self.observer, "_ledger_map"):
            g = self.observer._ledger_map.get(gid)
            if g is not None:
                return g
        return GOAL_MAP.get(gid)

    def _resolve_target_goal_specs(self) -> list[GoalSpec]:
        """本轮聚焦的全部目标（一个或多个，config.target_goal 可写成 "a,b"）。"""
        specs = [self._resolve_goal_spec(gid) for gid in normalize_goal_ids(self.config.target_goal)]
        return [g for g in specs if g is not None]

    def _refresh_server_advancements(self) -> bool:
        """Best-effort direct refresh when there is no observer."""
        try:
            adv = self.client.advancements(status="completed", include_recipes=False)
            for item in (adv.get("advancements") or []):
                aid = item.get("id") if isinstance(item, dict) else None
                if aid:
                    self._server_advancements.add(aid)
        except Exception:
            return False
        self._server_score = sum(ADVANCEMENT_SCORES_V2.get(aid, 0) for aid in self._server_advancements)
        return True

    def _release_target_goal(self, *, stopped_out: bool) -> bool:
        target = self.config.target_goal
        if not self.config.continue_after_focus or not target:
            return False
        self.planner.release_target_goal(self.state, stopped_out=stopped_out)
        self.config.target_goal = None  # The observer keeps its original target for scoring.
        if stopped_out:
            card_hit("C-1167", "定向目标止损后解除聚焦，继续战役")
            self.log(f"[loop] 定向目标止损，转自由玩: {target}")
        else:
            card_hit("C-1167", "定向目标达成后解除聚焦，继续战役")
            self.log(f"[loop] 定向目标达成，转自由玩: {target}")
        return True

    def _sync_and_check_target_goal(self) -> bool:
        completed_advs = set(self._server_advancements)
        if self.observer is not None:
            completed_advs.update(self.observer.server_advancements)
            self._server_advancements.update(completed_advs)
        self.state.completed_advancements = completed_advs
        if hasattr(self.planner, "rules") and hasattr(self.planner.rules, "completed_advancements"):
            self.planner.rules.completed_advancements.update(completed_advs)
        if self.observer is not None:
            self.observer.update_goals_reached(self.state)
        if self.config.target_goal:
            specs = self._resolve_target_goal_specs()
            if specs and all(is_goal_achieved(g, self.state, completed_advs) for g in specs):
                self._release_target_goal(stopped_out=False)
                return True
        return False

    def _budget_exceeded(self, started_mono: float, steps: int, deaths: int) -> Optional[str]:
        if self.config.max_steps > 0 and steps >= self.config.max_steps:
            return "max_steps_reached"
        if self.config.max_seconds > 0 and (time.monotonic() - started_mono) >= self.config.max_seconds:
            return "max_seconds_reached"
        if self.config.max_deaths > 0 and deaths >= self.config.max_deaths:
            return "max_deaths_reached"
        return None

    def _refresh_world_state(self, *, inventory_only: bool = False, force_status: bool = False,
                             force_network: bool = False) -> None:
        if not inventory_only:
            self.state.refresh_status(self.client, max_age_s=0 if force_status else None, force_network=force_network)
            self.state.drain(self.client)
        if self.state.inventory_dirty or not self.state.inventory:
            self.state.refresh_inventory(self.client)

    def _use_async_observation(self, monitor: Optional[SafetyMonitor]) -> bool:
        return bool(
            monitor is not None
            and self.config.async_observe_for_llm
            and self.state._status_booted
            and self.state._events_booted
            and not getattr(monitor, "session_error", None)
        )

    # ---- 瞬时故障自愈 -------------------------------------------------
    def _backoff_s(self, attempt: int) -> float:
        base = max(0.0, self.config.transient_backoff_s)
        return min(max(base, self.config.transient_backoff_max_s), base * (2 ** attempt))

    def _wait_chunk_loaded(self, timeout: float = 8.0, *, st: Optional[dict] = None) -> dict:
        """Probe the spawn column without cache (API §3.4); air is a valid result."""
        deadline = self._clock() + timeout
        delay = 0.25
        get_block = self.client.get_block
        uncached = _accepts_keyword(get_block, "use_cache")
        while True:
            try:
                if st is None:
                    st = self.client.status()
                if self._clock() >= deadline:
                    raise ApiError("not_ready", "脚下区块加载探测超时")
                pos = self._pos_tuple(st)
                if not st.get("ready") or _status_dead(st) or pos is None:
                    raise ApiError("not_ready", "没有可探测区块的存活角色坐标")
                x, y, z = pos
                below = [math.floor(x), math.floor(y) - 1, math.floor(z)]
                if uncached:
                    get_block(below, use_cache=False)
                else:
                    get_block(below)
                return st
            except ApiError as e:
                if e.code not in _CHUNK_LOADING_CODES:
                    raise
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise
                self._sleep(min(delay, remaining))
                if self._clock() >= deadline:
                    raise
                delay = min(1.0, delay * 2)
                st = None

    def _note_outage(self, e: ApiError) -> None:
        if self._outage_since is None:
            self._outage_since = self._clock()
        self.recent_failures.append(f"loop: 读状态瞬时故障 {e}")

    def _outage_exceeded(self) -> bool:
        limit = self.config.outage_limit_s
        return bool(limit > 0 and self._outage_since is not None
                    and self._clock() - self._outage_since >= limit)

    def _refresh_with_backoff(self, *, inventory_only: bool = False, force_status: bool = False,
                              force_network: bool = False) -> bool:
        """刷新状态；非致命、非会话类错误按指数退避重试。

        返回 True 表示刷新成功；False 表示重试用尽、本拍应跳过。
        会话类错误、状态异常或连续出现的 `not_ready`、致命错误原样抛出。
        """
        for attempt in range(max(0, self.config.transient_retries) + 1):
            try:
                self._refresh_world_state(inventory_only=inventory_only, force_status=force_status,
                                          force_network=force_network)
            except ApiError as e:
                self._end_dispatch_idle("observation_unavailable")
                self._log_idle_reason(f"observation:{e.code}")
                if e.code in SESSION_CODES or e.code == "not_ready":
                    self._failure_tier_scope = None
                if e.code == "not_ready":
                    self._refresh_not_ready_streak += 1
                    st = self.state.st
                    if (
                        self._refresh_not_ready_streak >= 2
                        or st.get("ready") is False
                        or st.get("alive") is False
                        or st.get("pos") == [0, 0, 0]
                    ):
                        raise
                else:
                    self._refresh_not_ready_streak = 0
                if e.kind == FATAL or e.code in SESSION_CODES:
                    raise
                self._note_outage(e)
                if attempt >= self.config.transient_retries:
                    self.transient_faults += 1
                    self.log(f"[loop] 读状态连续失败 {attempt + 1} 次（{e}），跳过本拍")
                    return False
                wait_s = self._backoff_s(attempt)
                self.log(f"[loop] 读状态瞬时故障（{e}），{wait_s:.1f}s 后重试 ({attempt + 1}/{self.config.transient_retries})")
                self._sleep(wait_s)
                continue
            self._refresh_not_ready_streak = 0
            self._outage_since = None
            return True
        return False

    def _recover_guarded(
        self,
        pre_inv_fp: dict[str, int],
        initial_err: Optional[ApiError] = None,
        *,
        death_signaled: bool = False,
    ) -> bool:
        """仅在真实死亡恢复后返回 True；非致命恢复失败留给下一拍。"""
        self._end_dispatch_idle("session_recovery")
        self._log_idle_reason(f"session_recovery:{initial_err.code if initial_err else 'pending'}")
        self._failure_tier_scope = None
        self._fast_fail_streak = None
        self._safety_pause_streaks.clear()
        self._safety_pause_cooldowns.clear()
        self._canopy_recovery.reset()
        try:
            recovered_death = self._recover_session_or_respawn(
                pre_inv_fp, initial_err=initial_err, death_signaled=death_signaled,
            )
        except ApiError as e:
            if e.kind == FATAL:
                raise
            if (pending := self._pending_session_recovery) is not None:
                pending.death_confirmed |= e.code in _DEATH_CODES
                pending.triggered_death_loop |= e.code == "death_loop_cooldown"
            self._note_outage(e)
            self.transient_faults += 1
            wait_s = self._backoff_s(self.config.transient_retries)
            self.log(f"[loop] 会话恢复未完成（{e}），{wait_s:.1f}s 后下一拍重试")
            self._sleep(wait_s)
            return False
        self._refresh_not_ready_streak = 0
        self._outage_since = None
        return recovered_death

    @staticmethod
    def _status_unready(st: dict) -> bool:
        # Without a ready flag, the login placeholder is not a usable position.
        ready = st.get("ready")
        return ready is False or (ready is None and st.get("pos") == [0, 0, 0])

    def _defer_unready_dispatch(self, pre_inv_fp: dict[str, int]) -> bool:
        dead = self._is_dead_now()
        if not dead and not self._status_unready(self.state.st):
            return False
        self._end_dispatch_idle("death" if dead else "not_ready")
        self._failure_tier_scope = None
        self._pending_session_recovery = _PendingSessionRecovery(
            pre_inv_fp, death_confirmed=dead, waiting_for_spawn=not dead,
        )
        return True

    def _wait_ready_guarded(self) -> Optional[dict]:
        """启动时等 ready 和脚下区块；超过停机上限返回 None。"""
        attempt = 0
        while True:
            try:
                st = self._wait_chunk_loaded(st=self.client.wait_ready(timeout=120))
            except ApiError as e:
                if e.kind == FATAL:
                    raise
                self._note_outage(e)
                if self._outage_exceeded():
                    return None
                wait_s = self._backoff_s(attempt)
                attempt += 1
                self.log(f"[loop] 启动就绪检查失败（{e}），{wait_s:.1f}s 后重试")
                self._sleep(wait_s)
                continue
            self._outage_since = None
            return st

    def _is_dead_now(self) -> bool:
        if _status_dead(self.state.st):
            return True
        if self.state.death_epoch > self._seen_death_epoch:
            return True
        return False

    def _abort_fatal_skill(self, skill: Optional[Skill], err: Exception) -> None:
        """中止遭遇致命错误的技能并记录收尾切片与 fatal 事件。"""
        if skill is None:
            return
        if self.observer is not None and self.observer.tape is not None:
            self.observer.tape.end_skill_slice()
        skill.abort()
        code, _ = failure(err)
        self._record_brake_result(skill, "fatal", code, str(err), err)
        if self.observer is not None:
            self.observer.on_skill_end(skill, "fatal", self.state, error_code=code, error_msg=str(err))

    def _remember_session_origin(self) -> None:
        if self.state.death_epoch > self._seen_death_epoch:
            return  # An already-respawned status is not the previous life's dimension.
        st = self.state.st
        pos = st.get("pos")
        # A loading placeholder can transiently claim ready without usable coordinates.
        if (st.get("ready") and st.get("alive") is not False and not st.get("dimension_changing")
                and isinstance(pos, (list, tuple)) and len(pos) >= 3 and (pos[0] or pos[1] or pos[2])):
            self._last_ready_session_status = st

    def _death_inventory(self, fallback: dict[str, int]) -> dict[str, int]:
        if (before := _inv_fingerprint(self.state.last_alive_inventory)) is not None:
            if before != fallback:
                card_hit("C-1155", "用最后存活背包替代死亡前后已变化的背包计数")
            return before
        return fallback

    def _recover_session_or_respawn(
        self,
        pre_death_inv: dict[str, int],
        *,
        initial_err: Optional[ApiError] = None,
        death_signaled: bool = False,
    ) -> bool:
        """等待会话 ready、背包可读和脚下区块；返回是否恢复了一次真实死亡。"""
        t0 = self._clock()
        deadline = t0 + self.config.respawn_timeout_s
        pending = self._pending_session_recovery
        if pending is None:
            self._remember_session_origin()
            pending = self._pending_session_recovery = _PendingSessionRecovery(pre_death_inv)
        self.state.pause_alive_inventory()
        before_st = self._last_ready_session_status
        # Hold dispatch even if ready or inventory times out before the chunk fence.
        pending.triggered_death_loop |= bool(initial_err and initial_err.code == "death_loop_cooldown")
        pending.death_confirmed |= (
            death_signaled or self._is_dead_now()
            or bool(initial_err and initial_err.code in _DEATH_CODES)
        )
        last_st = self.state.snapshot()
        pending.waiting_for_spawn |= bool(initial_err and initial_err.code == "not_ready")
        spawn_stalled_since: Optional[float] = None
        spawn_connect_attempted = False

        if initial_err is not None and initial_err.code == "death_loop_cooldown":
            rem = float(initial_err.extra.get("cooldown_remaining_seconds", 60) or 60)
            wait_s = min(310.0, max(1.0, rem + 2.0))
            self.log(f"[loop] 触发 death_loop_cooldown，冷却 {wait_s:.1f}s 后重连...")
            self._sleep(wait_s)
            deadline = max(deadline, self._clock() + max(60.0, self.config.respawn_timeout_s))
            self.client.connect(timeout=20)

        poll_s = max(0.01, self.config.respawn_poll_s)
        while self._clock() < deadline:
            not_ready = False
            try:
                st = self.client.status()
                self.state.set_status(st)
                last_st = st
                alive = not _status_dead(st)
                observed_death = not alive or self.state.death_epoch > self._seen_death_epoch
                pending.death_confirmed |= observed_death
                ready = alive and st.get("ready", False)
                if pending.awaiting_death_status and not observed_death:
                    # This status may predate the lethal hurt receipt. Sample again
                    # before accepting a live status, even if events now confirm death.
                    self.state.drain(self.client)
                    pending.awaiting_death_status = not self._is_dead_now()
                    self._sleep(max(0.0, min(poll_s, deadline - self._clock())))
                    continue
                pending.awaiting_death_status = False
                if not ready:
                    if st.get("pos") == [0, 0, 0] and (alive or pending.waiting_for_spawn):
                        not_ready = True
                    elif alive and not pending.waiting_for_spawn:
                        self.client.wait_ready(timeout=min(45.0, max(5.0, deadline - self._clock())))
            except ApiError as e:
                if e.kind == FATAL:
                    raise
                if e.code == "not_ready":
                    not_ready = True
                elif e.code == "not_connected":
                    if spawn_connect_attempted:
                        raise
                    last_st = {}
                    self.log("[loop] 断线恢复：按 ≥30s 间隔重连...")
                    try:
                        self.client.ensure_connected()
                    except ApiError as e2:
                        if e2.kind == FATAL:
                            raise
                        e = e2
                pending.death_confirmed |= e.code in _DEATH_CODES
                if e.code == "death_loop_cooldown":
                    pending.triggered_death_loop = True
                    rem = float(e.extra.get("cooldown_remaining_seconds", 60) or 60)
                    wait_s = min(310.0, max(1.0, rem + 2.0))
                    self.log(f"[loop] 触发 death_loop_cooldown，冷却 {wait_s:.1f}s 后重连...")
                    self._sleep(wait_s)
                    deadline = max(deadline, self._clock() + max(60.0, self.config.respawn_timeout_s))
                    self.client.connect(timeout=20)
                elif e.code == "wrong_server" and not spawn_connect_attempted:
                    self.client.wait_ready(timeout=45)
            else:
                if ready:
                    # 即使 status 声称已就绪，背包仍可能返回 not_ready。
                    self.state.invalidate_inventory()
                    try:
                        inv = self.state.refresh_inventory(self.client)
                    except ApiError as e:
                        if e.code != "not_ready":
                            raise
                        not_ready = True
                    else:
                        break

            pending.waiting_for_spawn |= not_ready
            if not_ready and last_st.get("pos") == [0, 0, 0]:
                now = self._clock()
                if spawn_stalled_since is None:
                    spawn_stalled_since = now
                if not spawn_connect_attempted and now - spawn_stalled_since >= _SPAWN_STALL_CONNECT_AFTER_S:
                    spawn_connect_attempted = True
                    deadline = min(deadline, spawn_stalled_since + _SPAWN_STALL_DEADLINE_S)
                    # wait_ready 会自行重复 /connect；这里显式请求一次后只轮询观察。
                    self.log("[loop] 出生就绪卡在零坐标，主动请求一次 /connect")
                    self.client.connect(timeout=20)
                    continue
            else:
                spawn_stalled_since = None
            self._sleep(max(0.0, min(poll_s, deadline - self._clock())))
        else:
            raise ApiError("not_ready", f"重生/会话恢复超时 ({self._clock() - t0:.1f}s)")

        loaded_st = self._wait_chunk_loaded(st=last_st)
        if loaded_st is not last_st:
            last_st = loaded_st
            self.state.set_status(last_st)
            self.state.invalidate_inventory()
            inv = self.state.refresh_inventory(self.client)
        self._observe_respawn_bed_arrival(last_st, segment_start=False)

        recovery_ms = (self._clock() - t0) * 1000.0
        self.state.drain(self.client)
        death_epoch = self.state.death_epoch
        pending.death_confirmed |= death_epoch > self._seen_death_epoch
        self._seen_death_epoch = death_epoch
        self._pending_session_recovery = None
        self._canopy_recovery.mark_arrival(self)
        self._last_ready_session_status = last_st
        if not pending.death_confirmed:
            self.state.resume_alive_inventory(death_epoch, inv, new_life=False)
            if (before_st is not None and (before := self._pos_tuple(before_st)) is not None
                    and (after := self._pos_tuple(last_st)) is not None
                    and (bare(before_st.get("dimension")) or "overworld") == (bare(last_st.get("dimension")) or "overworld")
                    and (after[1] - before[1] >= 8.0
                         or math.hypot(after[0] - before[0], after[2] - before[2]) >= _RECONNECT_RESET_HORIZONTAL)
                    and reset_pending_return(self.state)):
                card_hit("C-707", "会话恢复落点发生位移，清除残留返表")
            clear_shelter_mining_safety_pause(self.state)
            self.log(f"[loop] 会话恢复就绪 ({recovery_ms:.0f}ms) pos={self.state.pos}")
            return False

        if reset_pending_return(self.state):
            card_hit("C-707", "重生就绪，清除上一次生命的返表状态")
        self.state.set_safety_intent(None)
        self.state.clear_recent_hurt()
        if callable(reset := getattr(self.planner, "reset_close_fight", None)):
            reset()

        ld = (last_st.get("last_death") or {}) if isinstance(last_st, dict) else {}
        cause = str(ld.get("cause") or "")
        death_pos = ld.get("pos")
        after_fp = _inv_fingerprint(inv) or {}
        before_fp = self._death_inventory(pending.pre_death_inv)
        self.state.resume_alive_inventory(death_epoch, inv)
        self.state.respawn_corpse = None
        lost_items = {
            k: int(v) - int(after_fp.get(k, 0))
            for k, v in before_fp.items()
            if int(v) > int(after_fp.get(k, 0))
        }
        if isinstance(death_pos, (list, tuple)) and len(death_pos) >= 3:
            death_dim = bare((before_st or last_st).get("dimension")) or "overworld"
            try:
                death = memo_for(self.state).record_death(
                    death_pos,
                    cause=cause,
                    lost_items=lost_items,
                    dimension=death_dim,
                    now=self.state.deaths[-1] if self.state.deaths else None,
                    mine_route=death_mine_route(self.state, death_pos, death_dim),
                )
            except Exception:
                pass
            else:
                if any(name.startswith(("diamond", "iron_")) or name.endswith(("_pickaxe", "_bucket"))
                       or name in ("bucket", "flint_and_steel") for name in death["lost_items"]):
                    self.state.respawn_corpse = (death_epoch, death_dim, death["id"])
                self._save_checkpoint_if_configured(only_if_leases_changed=True)
        self.log(f"[loop] 重生就绪 ({recovery_ms:.0f}ms) pos={self.state.pos} cause={cause!r}")

        if self.observer is not None:
            self.observer.on_death_recovered(
                self.state,
                respawn_ms=recovery_ms,
                cause=cause,
                death_pos=death_pos,
                before_inv_fp=before_fp,
                after_inv_fp=after_fp,
                triggered_death_loop=pending.triggered_death_loop,
            )
        return True

    def _record_death_and_stop(
        self,
        pre_death_inv: dict[str, int],
        *,
        initial_err: Optional[ApiError] = None,
        cause_hint: str = "",
    ) -> None:
        """在 `--stop-on-death` 模式下记录完整死亡上下文（不等待重生），随后交给主循环干净退出。"""
        self.state.pause_alive_inventory()
        pre_death_inv = self._death_inventory(pre_death_inv)
        last_st = self.state.snapshot()
        try:
            st_now = self.client.status()
            if isinstance(st_now, dict) and st_now:
                self.state.set_status(st_now)
                last_st = st_now
        except Exception:
            pass
        try:
            self.state.drain(self.client)
        except Exception:
            pass
        self._seen_death_epoch = self.state.death_epoch

        ld = (last_st.get("last_death") or {}) if isinstance(last_st, dict) else {}
        ev_death = self.state.deaths[-1] if self.state.deaths else {}
        cause = str(
            ld.get("cause")
            or (ev_death.get("cause") if isinstance(ev_death, dict) else "")
            or cause_hint
            or (str(initial_err) if initial_err is not None else "")
        )
        death_pos = (
            ld.get("pos")
            or (ev_death.get("pos") if isinstance(ev_death, dict) else None)
            or last_st.get("pos")
            or self.state.pos
        )
        dim = str(last_st.get("dimension") or "overworld")
        triggered_death_loop = bool(initial_err is not None and initial_err.code == "death_loop_cooldown")

        if isinstance(death_pos, (list, tuple)) and len(death_pos) >= 3:
            try:
                memo_for(self.state).record_death(
                    death_pos,
                    cause=cause,
                    lost_items=dict(pre_death_inv or {}),
                    dimension=dim,
                    now=self.state.deaths[-1] if self.state.deaths else None,
                    mine_route=death_mine_route(self.state, death_pos, bare(dim)),
                )
            except Exception:
                pass
        self.log(
            f"[loop] 触发 --stop-on-death：检测到真实死亡，立即记录上下文并退出 "
            f"(pos={death_pos}, dim={dim}, hp={last_st.get('health')}, food={last_st.get('food')}, cause={cause!r})"
        )
        if self.observer is not None:
            self.observer.on_death_recovered(
                self.state,
                respawn_ms=0.0,
                cause=cause,
                death_pos=death_pos,
                before_inv_fp=pre_death_inv,
                after_inv_fp={},
                triggered_death_loop=triggered_death_loop,
            )

    def _track_relog_return_idle(self) -> None:
        if (self._relog_teleports_to_spawn
                and brake_ledger.area_banned("return_to_surface", self.state, now=(now := self._clock()))):
            scope = flee_retry_scope(self.state)
            if self._relog_return_idle is None or self._relog_return_idle[0] != scope:
                self._relog_return_idle = (scope, now)
        else:
            self._relog_return_idle = None

    def _end_dispatch_idle(self, reason: str) -> None:
        self._tier3_env_idle_since = None
        self._night_hold_rechecks = None
        if reason == "safety_escape":
            # Telemetry excludes safety waits, but they still have no dispatched skill.
            self._track_relog_return_idle()
        else:
            self._relog_return_idle = None
        if (finish := getattr(self.observer, "end_dispatch_idle", None)) is not None:
            finish(self.state, reason)

    def _log_idle_reason(self, reason: str, *, detail: str = "") -> None:
        now = self._clock()
        previous = self._last_idle_reason
        if previous is not None and previous[0] == reason and now - previous[1] < 15:
            return
        self._last_idle_reason = reason, now
        card_hit("C-1343", f"原 C-1315：无技能拍记录空转原因 {reason}")
        self.log(f"[loop] 空转原因 {reason}: {detail}")
        if (emit := getattr(self.observer, "on_idle_reason", None)) is not None:
            emit(reason, detail)

    def _observe_dispatch_idle(self, decision: PlanDecision, last_env_scope: Optional[str]) -> None:
        observe = getattr(self.observer, "on_dispatch_idle", None)
        if observe is None:
            return
        st = self.state.st
        pos = self._pos_tuple(st)
        if not st.get("ready") or self._is_dead_now() or pos is None:
            self._end_dispatch_idle("not_ready")
            return
        objective = getattr(decision, "objective", None) or getattr(self.planner, "current_objective", None)
        goal_id = (getattr(objective, "goal_id", None) or self.config.target_goal
                   or getattr(decision, "blocked_goal_id", None) or getattr(self.planner, "focus_skill", None))
        wake_on = getattr(decision, "idle_wake_on", None)
        if wake_on == HELD_LOOP_WAKE:
            goal_id = decision.blocked_goal_id
        deadline_mono = deadline_tod = None
        environment = None
        if self.state.in_safe_mode:
            wake_on = "safe_mode_elapsed"
            deadline_mono = self.state.safe_mode_until
        elif wake_on == "day":
            tod = st.get("time_of_day")
            if isinstance(tod, (int, float)) and math.isfinite(tod) and is_night_pickaxe_window(st):
                deadline_tod = SHELTER_DAWN_TICK
        elif wake_on == MINE_RETURN_WAKE:
            environment = surface_return_hold(self.state)
            if (remaining := decision.cooldown_remaining_s) is not None:
                deadline_mono = time.monotonic() + remaining
        elif wake_on == MINE_RETRY_WAKE:
            if (remaining := decision.cooldown_remaining_s) is not None:
                deadline_mono = time.monotonic() + remaining
        else:
            environment = self._blocked_goal_environment(goal_id)
            if environment is None and last_env_scope is not None:
                block_for_scope = getattr(getattr(self.planner, "rules", None), "environment_block", None)
                if block_for_scope is not None:
                    environment = block_for_scope(last_env_scope)
            if wake_on in _TIMED_IDLE_WAKES and decision.cooldown_remaining_s is not None:
                deadline_mono = time.monotonic() + decision.cooldown_remaining_s
                if wake_on == ROUTINE_EXPLORE_WAKE:
                    card_hit("C-1352", "探索退避的复查期限写入空转观测")
            elif environment is not None:
                wake_on = wake_on or environment.wake_on
            elif getattr(decision, "cooldown_blocked", False):
                wake_on = MINE_RETRY_WAKE
                if (remaining := getattr(decision, "cooldown_remaining_s", None)) is not None:
                    deadline_mono = time.monotonic() + remaining
        observe(self.state, foot_cell=block_cell(pos), reason=decision.reason, goal_id=goal_id,
                wake_on=wake_on, deadline_mono=deadline_mono, deadline_tod=deadline_tod,
                environment=environment)

    def run(self) -> RunResult:
        try:
            return self._run()
        finally:
            if self._heartbeat is not None:
                self._heartbeat.close()
                self._heartbeat = None

    def _run(self) -> RunResult:
        started_mono = time.monotonic()
        steps = 0
        skills_ok = 0
        skills_replan = 0
        deaths_recovered = 0
        stop_reason = "stopped"
        active_skill: Optional[Skill] = None
        last_env_scope: Optional[str] = None
        force_observation = False
        night_recheck_at: Optional[float] = None
        filled_gap = False
        last_work_end = self._clock()
        sleep_wait = self.planner.rules._sleep_wait if isinstance(self.planner, CampaignPlanner) else None

        monitor = (
            SafetyMonitor(
                self.client,
                self.state,
                self.executor,
                safety=self.safety,
                continuous=self.config.continuous_observe,
                refresh_inventory=self.config.continuous_observe,
            )
            if self.config.enable_monitor
            else None
        )
        run_dir = self.config.match_run_dir or self.config.log_dir
        if run_dir is not None:
            config = self.config.breakout
            self._heartbeat = LoopHeartbeat(run_dir, timeout_s=config.heartbeat_timeout_s,
                                            dump_interval_s=config.traceback_interval_s)
            self._heartbeat.start()
        try:
            self._heartbeat_tick(ready=False)
            # A readiness failure still runs the final save; load the previous state first.
            self._load_checkpoint_if_configured()
            st = self._wait_ready_guarded()
            if st is None:
                self.log(f"[loop] 启动后连续 {self.config.outage_limit_s:.0f}s 未就绪，停机")
                stop_reason = "transient_outage"
                return RunResult(0, 0, 0, 0, round(time.monotonic() - started_mono, 2),
                                 stop_reason, self.transient_faults)
            self.state.set_status(st)
            self._heartbeat_tick(ready=True)
            self._observe_respawn_bed_arrival(st, segment_start=True)
            if self._last_roadside_scan_pos is None:
                self._last_roadside_scan_pos = self._pos_tuple(st)
                self._last_roadside_scan_dim = str(self.state.st.get("dimension") or "overworld")
            try:
                self.state.refresh_inventory(self.client)
                self.state.drain(self.client)
            except ApiError as e:
                if e.kind == FATAL:
                    raise
                self.state.invalidate_inventory()  # 留给第一拍的刷新补读
                self._note_outage(e)
            self._seen_death_epoch = self.state.death_epoch
            self.state.resume_alive_inventory(self._seen_death_epoch, self.state.inventory)
            self._canopy_recovery.mark_arrival(self)
            if st.get("ready") and self._pos_tuple(st) is not None:
                try:
                    memo_for(self.state).set_spawn(
                        self.state.st["pos"],
                        dimension=str(self.state.st.get("dimension") or "overworld"),
                        overwrite=False,
                    )
                except Exception:
                    pass
            self.log(f"[loop] 启动完成: {self.state.summary()}")
            self._remember_session_origin()

            if monitor is not None:
                monitor.start()
            if self.observer is not None:
                self.observer.on_run_start(self.state)
                point = self.observer.on_progress_tick(self.state, client=self.client, force=True)
                self._server_score = point.get("server_score_v2") if isinstance(point, dict) else None
                if not self.config.target_goal and self.observer.server_advancements:
                    card_hit("C-434", "常规战役首拍规划前已同步服务端进度")
            elif self.client is not None:
                self._refresh_server_advancements()
                if self._server_advancements:
                    card_hit("C-434", "无观察者时首拍规划前已同步服务端进度")
            self._score_poll_at = self._clock() + self.config.breakout.score_poll_s

            if self._sync_and_check_target_goal():
                self._maybe_save_checkpoint_on_progress(force=True)
                if self.config.stop_on_goal:
                    stop_reason = "goal_reached"
            if stop_reason != "goal_reached" and self.state.count("glow_ink_sac") >= 1:
                self._maybe_roadside_scan(force=True)

            while stop_reason != "goal_reached":
                self._heartbeat_tick()
                budget = self._budget_exceeded(started_mono, steps, deaths_recovered)
                if budget:
                    stop_reason = budget
                    break
                prior_night_recheck_at, night_recheck_at = night_recheck_at, None

                pending = self._pending_session_recovery
                if pending is not None:
                    if self.config.stop_on_death and (pending.death_confirmed or self._is_dead_now()):
                        self._record_death_and_stop(pending.pre_death_inv, cause_hint="session_recovery")
                        stop_reason = "death_stopped"
                        break
                    if self._recover_guarded(pending.pre_death_inv):
                        deaths_recovered += 1
                    elif self._outage_exceeded():
                        stop_reason = "transient_outage"
                        break
                    continue

                night_retry_due = prior_night_recheck_at is not None and self._clock() >= prior_night_recheck_at
                # Keep the last ready frame while status reports a loading placeholder or no position.
                self._remember_session_origin()
                pre_inv_fp = _inv_fingerprint(self.state.inventory) or {}
                try:
                    if not (force_observation or night_retry_due) and self._use_async_observation(monitor):
                        if self.state.inventory_dirty or not self.state.inventory:
                            refreshed = self._refresh_with_backoff(inventory_only=True)
                        else:
                            refreshed = True
                    else:
                        if night_retry_due:
                            card_hit("C-1283", "夜间安全复核已持续 10 秒，强刷状态后重新选择避险")
                        refreshed = self._refresh_with_backoff(force_status=force_observation,
                                                               force_network=night_retry_due)
                        if refreshed:
                            force_observation = False
                except ApiError as e:
                    if e.code not in SESSION_CODES and e.code != "not_ready":
                        raise  # 只剩致命错误
                    if self.config.stop_on_death and (e.code in _DEATH_CODES or self._is_dead_now()):
                        self._record_death_and_stop(pre_inv_fp, initial_err=e, cause_hint=str(e))
                        stop_reason = "death_stopped"
                        break
                    if self._recover_guarded(pre_inv_fp, initial_err=e):
                        deaths_recovered += 1
                    elif self._outage_exceeded():
                        stop_reason = "transient_outage"
                        break
                    continue
                if not refreshed:
                    if self._outage_exceeded():
                        self.log(f"[loop] 连续 {self.config.outage_limit_s:.0f}s 读不到状态，停机")
                        stop_reason = "transient_outage"
                        break
                    continue

                if self._is_dead_now():
                    self._end_dispatch_idle("death")
                    if self.config.stop_on_death:
                        self._record_death_and_stop(pre_inv_fp, cause_hint="status_dead")
                        stop_reason = "death_stopped"
                        break
                    if self._recover_guarded(pre_inv_fp):
                        deaths_recovered += 1
                    elif self._outage_exceeded():
                        stop_reason = "transient_outage"
                        break
                    continue
                if self._defer_unready_dispatch(pre_inv_fp):
                    continue

                self._record_current_biome()

                if self._sync_and_check_target_goal():
                    self._maybe_save_checkpoint_on_progress(force=True)
                    if self.config.stop_on_goal:
                        stop_reason = "goal_reached"
                        break

                self._remember_session_origin()
                if sleep_wait is not None:
                    sleep_wait.observe(self.state, self.state.st)
                cur_pos = self._pos_tuple(self.state.st)
                self._observe_breakout(poll=True)
                self._observe_tier_anchor(cur_pos, monitor)
                observe_surface_return(self.executor, self.state)
                if ((self._night_mine_refuge_attempts or self._night_scout_retry_scope is not None)
                        and not is_night_shelter_window(self.state.st)):
                    self._night_mine_refuge_attempts.clear()
                    self._night_scout_retry_scope = None

                decision = None
                if self._relog_escape_chunk is not None:
                    chunk, self._relog_escape_chunk = self._relog_escape_chunk, None
                    if chunk == self._relog_chunk():
                        decision = self.planner.plan_relog_escape(self.state)
                elif self._relog_cover is not None:
                    cover, self._relog_cover = self._relog_cover, None
                    decision = PlanDecision(cover, "rule", "清怪重连前先尝试就地封口", safety_escape=True)
                elif self._maybe_relog_clear_hostiles():
                    force_observation = True
                    continue
                handoff_between_skills(self, monitor)
                # Startup, a new dimension and movement can all make a panorama due before planning.
                self._maybe_radar_scan()
                if decision is None:
                    decision = self._canopy_recovery.choose(self, cur_pos)
                if decision is None:
                    self._maybe_roadside_scan()
                    observe_camp_withdraw_access(self.executor, self.state)
                    observe_camp_deposit_access(self.executor, self.state)
                    observe_allay_approach(self.executor, self.state)
                    observe_gear_table_wait(self.executor, self.state)
                    decision = self.planner.select(self.state, list(self.recent_failures))
                    if (self.config.checkpoint_path and
                            memo_for(self.state).checkpoint_revision != self._checkpoint_revision):
                        self._save_checkpoint_if_configured(only_if_leases_changed=True)
                if decision.skill is None:
                    if decision.safety_escape:
                        self._end_dispatch_idle("safety_escape")
                        self._log_idle_reason("safety_wait", detail=decision.reason)
                        self._idle_spin_count = 0
                        if self.config.idle_sleep_s == 0:
                            stop_reason = f"idle:{decision.reason}"
                            break
                        self._sleep(_SAFETY_RECHECK_S)
                        force_observation = True
                        continue
                    if getattr(decision, "stop_episode", False):
                        if self.observer is not None:
                            self.observer.on_progress_tick(self.state, client=self.client)
                        if self._release_target_goal(stopped_out=True):
                            continue
                        self.log(f"[loop] 单目标止损退轮: {decision.reason}")
                        stop_reason = "goal_stopped_out"
                        break

                    current = decision.objective or getattr(self.planner, "current_objective", None)
                    portal_block = decision.blocked_goal_id or getattr(current, "goal_id", None)
                    rules = getattr(self.planner, "rules", self.planner)
                    if (portal_block in PORTAL_CHAIN_GOALS and decision.idle_wake_on != MINE_RETRY_WAKE
                            and (decision.cooldown_blocked or decision.env_stalled or "冷却" in decision.reason)
                            and isinstance(rules, RulePlanner) and not decision.brake_safety_return
                            and (local := rules.choose_local_obsidian_retry(
                                self.state, blocked_goal_id=portal_block)) is not None):
                        card_hit("C-1624", "下界目标井下仍有近场线索，留井短等或续采而不升级外迁")
                        decision = replace(local, objective=current, objective_source=decision.objective_source,
                                           objective_trigger=decision.objective_trigger)

                    decision = self._retry_tier3_relocation(decision)
                    env_stalled = getattr(decision, "env_stalled", False)
                    goal_explore_exhausted = getattr(decision, "routine_goal_explore_exhausted", False)
                    blocked_gid = getattr(decision, "blocked_goal_id", None)
                    target_gid = blocked_gid
                    if not target_gid and self._tier3_rejected_night_goals:
                        target_gid = getattr(getattr(self.planner, "current_objective", None), "goal_id", None)
                    night = is_night_shelter_window(self.state.st)
                    food_recheck = target_gid == "gather_food" and not night and decision.idle_wake_on == FOOD_RECHECK_WAKE
                    night_shelter_stall = night and target_gid == NightShelter.goal
                    night_hold = target_gid in self._tier3_rejected_night_goals and night
                    wake = decision.idle_wake_on
                    tier1_pending = False
                    is_cooldown_idle = (
                        not self.state.in_safe_mode
                        and not night_hold
                        and wake not in ("day", MINE_RETURN_WAKE, HELD_LOOP_WAKE) and wake not in HEALTH_RECOVERY_WAKES
                        and not (decision.objective_deferred and decision.objective is not None
                                 and decision.objective.side_trip_core_floor is not None)
                        and (
                            getattr(decision, "cooldown_blocked", False)
                            or env_stalled
                            or "冷却" in (decision.reason or "")
                        )
                    )
                    if is_cooldown_idle and wake == MINE_RETRY_WAKE:
                        card_hit("C-318", "执行层遵守矿道短等待，不强清冷却或升级外迁")
                        is_cooldown_idle = False
                    if is_cooldown_idle and self._failure_tier < 3:
                        if (
                            self._idle_spin_pos is not None
                            and cur_pos is not None
                            and math.dist(cur_pos, self._idle_spin_pos) < 2.0
                        ):
                            self._idle_spin_count += 1
                        else:
                            self._idle_spin_pos = cur_pos
                            self._idle_spin_count = 1
                        try_local_retry = self._failure_tier == 0 and not (night_shelter_stall or goal_explore_exhausted)
                        tier1_pending = try_local_retry and self._idle_spin_count == 1

                        if self._idle_spin_count >= 2 or goal_explore_exhausted:
                            idle_kind = "同位环境挂起空转" if env_stalled else "同位冷却空转"
                            if try_local_retry:
                                clear_fn = getattr(self.planner, "clear_tactical_cooldowns", None)
                                cleared = clear_fn(self.state, goal_id=blocked_gid, include_relocate=False) if callable(clear_fn) else []
                                if cleared:
                                    self._failure_tier = 1
                                    self.failure_tier_state = "local_retry"
                                    self.failure_escalations.append("local_retry")
                                    self._observe_tier_anchor(cur_pos, monitor)
                                    self.log(f"[loop] {idle_kind} -> Tier 1 local_retry: 清除战术冷却 {cleared}")
                                    self._breakout_incident(1, {"chunk": chunk_of(self.state), "cleared": cleared})
                                    self._idle_spin_count = 0
                                    continue
                            # Moving again cannot renew an exhausted cross-cell goal budget.
                            if self._failure_tier < 2 and not goal_explore_exhausted:
                                self._failure_tier = 2
                                self.failure_tier_state = "relocate"
                                self.failure_escalations.append("relocate")
                                if self._failure_tier_scope is None:
                                    self._observe_tier_anchor(cur_pos, monitor)
                                cell = self._cell_key(self.state)
                                reloc_skill = None
                                # This factory clears relocation cooldowns; keep the night planner's
                                # safety-gated scout budgets for a shelter stall.
                                if cell not in self._relocated_cells and not night_shelter_stall:
                                    self._relocated_cells.add(cell)
                                    make_reloc = getattr(self.planner, "make_relocate_skill", None)
                                    reloc_skill = make_reloc(self.state) if callable(make_reloc) else None
                                if reloc_skill is not None:
                                    self.log(f"[loop] {idle_kind} -> Tier 2 relocate: 派发单次脱困/外迁 {reloc_skill}")
                                    self._idle_spin_count = 0
                                    decision = PlanDecision(
                                        reloc_skill,
                                        "rule",
                                        f"{idle_kind} Tier 2 外迁脱困: {decision.reason}",
                                        objective_deferred=food_recheck,
                                        environment_recovery=food_recheck,
                                    )
                            if decision.skill is None and not (food_recheck and self.failure_tier_state == "food_relocate"):
                                self._failure_tier = 3
                                self.failure_tier_state = "goal_abandoned"
                                self._idle_spin_count = 0
                                if not target_gid:
                                    target_gid = getattr(getattr(self.planner, "current_objective", None), "goal_id", None)
                                if not target_gid and hasattr(self.planner, "rules"):
                                    ranked = self.planner.rules._rank(self.state)
                                    if ranked:
                                        target_gid = ranked[0].step_goal.id
                                if self._try_abandon_tier3_goal(target_gid, cur_pos, idle_kind, env_stalled=env_stalled):
                                    continue
                                night_hold = (
                                    target_gid in self._tier3_rejected_night_goals
                                    and is_night_shelter_window(self.state.st)
                                )
                                if not night_hold:
                                    exhausted_fn = getattr(getattr(self.planner, "rules", None), "targets_exhausted", None)
                                    if callable(exhausted_fn) and exhausted_fn(self.state):
                                        if self._release_target_goal(stopped_out=True):
                                            continue
                                        stop_reason = "goal_stopped_out"
                                        break
                                # 无目标可切：落入空闲等待，下一拍仍可派发保命或已恢复的技能。
                    else:
                        self._idle_spin_count = 0

                    if decision.skill is None:
                        wake_on = getattr(decision, "idle_wake_on", None)
                        if wake_on in ("day", _NIGHT_RECHECK_WAKE) or (night_hold and wake_on is None):
                            decision = self._resolve_night_hold(decision, retry_due=night_retry_due)
                        else:
                            self._night_hold_rechecks = None
                    if (decision.skill is None and not filled_gap and isinstance(self.planner, CampaignPlanner)
                            and self._clock() - last_work_end >= FILLER_MIN_GAP_S):
                        if tier1_pending:
                            card_hit("C-795", "同位冷却首拍先等 Tier 1 local_retry，不插入填充")
                        else:
                            decision = self.planner._choose_idle_filler(self.state, decision) or decision
                    if decision.skill is None:
                        self._track_relog_return_idle()
                        scheduler = getattr(self.planner, "scheduler", None)
                        wake = decision.idle_wake_on
                        reason = ("model_pending" if wake != HELD_LOOP_WAKE and scheduler and scheduler.has_pending()
                                  else wake or "no_dispatch")
                        self._log_idle_reason(reason, detail=decision.reason)
                        self._observe_dispatch_idle(decision, last_env_scope)
                        observe_mine_exit_recovery(self.executor, self.state)
                        self._maybe_radar_scan(idle=True)
                        idle_sleep_s = _sealed_idle_sleep(self.config.idle_sleep_s, self.state)
                        if wake == HELD_LOOP_WAKE:
                            idle_sleep_s = min(idle_sleep_s, 15.0)
                        if decision.idle_wake_on == _NIGHT_RECHECK_WAKE:
                            force_observation = True
                            now = self._clock()
                            night_recheck_at = prior_night_recheck_at
                            if night_recheck_at is None or night_retry_due:
                                night_recheck_at = now + _NIGHT_HOLD_RETRY_S
                            idle_sleep_s = min(idle_sleep_s, max(0.0, night_recheck_at - now))
                        if ((decision.idle_wake_on in _IDLE_SLEEP_WAKES
                             or (decision.idle_wake_on == MINE_RETRY_WAKE
                                 and decision.blocked_goal_id in PORTAL_CHAIN_GOALS))
                                and (remaining := decision.cooldown_remaining_s) is not None
                                and 0 < remaining < idle_sleep_s):
                            if decision.idle_wake_on == ROUTINE_EXPLORE_WAKE:
                                card_hit("C-1352", "空转休眠截在探索退避结束前")
                            idle_sleep_s = remaining
                        if idle_sleep_s > 0:
                            self._do_sleep(idle_sleep_s)
                        if self.observer is not None:
                            self.observer.on_progress_tick(self.state, client=self.client)
                        # 若在单次零等待测试中无技能可跑，防止紧凑忙等
                        if self.config.idle_sleep_s == 0:
                            stop_reason = f"idle:{decision.reason}"
                            break
                        continue
                self._tier3_env_idle_since = None
                self._night_hold_rechecks = None
                if (not decision.safety_escape
                        and self._breakout.skill_held(decision.skill.name, chunk_of(self.state), self._clock())):
                    if callable(release := getattr(self.planner, "release_skill_materials", None)):
                        release()
                    if self.config.idle_sleep_s == 0:
                        stop_reason = "idle:skill_watchdog"
                        break
                    self._sleep(self.config.idle_sleep_s)
                    continue
                if not decision.safety_escape and self._safety_pause_held(decision.skill, self._clock()):
                    card_hit("C-1521", f"安全暂停冷却中，拒绝秒派 {decision.skill.name}，交回规划换目标")
                    if callable(release := getattr(self.planner, "release_skill_materials", None)):
                        release()
                    if self.config.idle_sleep_s == 0:
                        stop_reason = "idle:safety_pause_cooldown"
                        break
                    self._sleep(self.config.idle_sleep_s)
                    continue
                # Selection can run while the monitor publishes a new status.
                if self._defer_unready_dispatch(pre_inv_fp):
                    if callable(release := getattr(self.planner, "release_skill_materials", None)):
                        release()
                    continue

                escape_intent = (
                    decision.skill.args.get("intent") if decision.skill.name == "emergency_escape" else None
                )
                in_wall_escape = escape_intent == "in_wall"
                fire_escape = escape_intent == "douse" or (
                    escape_intent in ("in_wall", "surface") and self.state.get_in_wall() is not None
                )
                if not fire_escape and self.state.has_contact_fire():
                    card_hit("C-227", "派发前发现接触火焰，撤销已选常规技能")
                    if callable(release := getattr(self.planner, "release_skill_materials", None)):
                        release()
                    continue

                recovery_filler = decision.filler and decision.idle_wake_on in HEALTH_RECOVERY_WAKES
                if decision.filler:
                    if not safe_to_fill(self.state, recovery_hold=recovery_filler):
                        continue
                    if recovery_filler:
                        card_hit("C-831", f"{decision.idle_wake_on} 安全驻留期间原地派发 {decision.skill.name}")
                filled_gap = decision.filler

                active_skill = decision.skill
                self._last_idle_reason = None
                self._relog_return_idle = None
                filler_site = idle_filler_site(self.state, active_skill) if decision.filler else None
                if active_skill.shaft_redirect:
                    brake_ledger.start_redirect(self.state, active_skill)
                if isinstance(self.planner, CampaignPlanner) and not decision.filler:
                    self.planner.rules.record_goal_skill_start(decision)
                main_path = bool(active_skill.shaft_redirect) or (
                    isinstance(self.planner, CampaignPlanner) and self.planner.brake_main_path(decision, self.state)
                )
                if decision.brake_relocation is not None:
                    response, _ = decision.brake_relocation
                    card_hit("C-782", "连撞后强制外迁 24 格")
                    if self.observer is not None:
                        self.observer.on_brake_response(rec("brake_response", response.payload()))
                failure_goal = (decision.goal_work_for or getattr(decision.objective, "goal_id", None)
                                or getattr(self.planner, "_last_selected_goal_id", None) or active_skill.goal)
                if not decision.filler:
                    last_env_scope = None
                escape_before = (
                    self._escape_baseline() if self._failure_tier and active_skill.name in _ESCAPE_PROGRESS_SKILLS
                    and not getattr(monitor, "session_error", None) else None
                )
                skill_start_pos = self._pos_tuple(self.state.st)
                canopy_context = self._canopy_recovery.context(self.state, self.executor)
                canopy_start = skill_start_pos if canopy_context[0][0] == "overworld" else None
                self.log(f"[loop] -> {active_skill} ({decision.source}: {decision.reason})")
                verifier = getattr(active_skill, "verify_done", None)
                before_counts = None
                if self.observer is not None:
                    before_counts = self.observer.on_skill_start(active_skill, decision.source, decision.reason, self.state)
                    if decision.filler and (record_filler := getattr(self.observer, "on_idle_filler", None)) is not None:
                        kind = active_skill.args.get("item", active_skill.name)
                        record_filler(rec("idle_filler", {"kind": kind, "gap_s": max(0.0, self._clock() - last_work_end)}))
                if callable(verifier) and before_counts is None:
                    before_counts = _inv_fingerprint(self.state.inventory) or {}
                steps_at_skill_start = steps
                stalled_defense = isinstance(active_skill, EmergencyEscape) and active_skill.stalled_flee
                flee = (active_skill.name == "emergency_escape" and active_skill.args.get("intent") == "flee"
                        and not stalled_defense)
                flee_scope = flee_retry_scope(self.state) if flee else None
                flee_damage_epoch = self.state.damage_epoch if flee else None
                counter_candidate = flee_threat_candidate(self.state, self.client) if flee else None
                relog_flee = flee and self.config.enable_mob_relog
                close_flee_retry = False
                escape_step_hp = None

                died_during_skill = False
                safety_preempted = False
                skill_t0 = self._clock()
                watchdog = SkillWatchdog(skill_t0, self.config.breakout.action_timeout_s)
                failed_move = getattr(self.executor, "last_failed_move", None)
                action_receipt = getattr(self.executor, "last_action_receipt", None)
                deadline = None
                if decision.filler:
                    remaining = decision.cooldown_remaining_s
                    filler_budget = min(FILLER_BUDGET_S, decision.work_budget_s or FILLER_BUDGET_S)
                    deadline = skill_t0 + (filler_budget if remaining is None else min(filler_budget, remaining))
                retry_delay = 0.0
                goal_reached_now = False
                skill_done = False
                try:
                    while True:
                        self._heartbeat_tick(active_skill.name)
                        if watchdog.expired(self._clock()):
                            raise RequestDeadlineExceeded("技能未收到动作回执")
                        budget = self._budget_exceeded(started_mono, steps, deaths_recovered)
                        if budget:
                            if self.observer is not None and self.observer.tape is not None:
                                self.observer.tape.end_skill_slice()
                            active_skill.abort()
                            if not decision.filler:
                                self._record_brake_result(active_skill, "budget_stopped", budget, budget,
                                                          safety_return=decision.brake_safety_return)
                            if self.observer is not None:
                                if self.state.st.get("sneaking") or self.state.st.get("blocking"):
                                    try:
                                        self.state.refresh_status(self.client, max_age_s=0)
                                    except ApiError as refresh_err:
                                        if refresh_err.kind == FATAL:
                                            raise
                                self.observer.on_skill_end(
                                    active_skill, "budget_stopped", self.state, died_or_disconnected=False
                                )
                            active_skill = None
                            stop_reason = budget
                            return RunResult(
                                steps, skills_ok, skills_replan, deaths_recovered,
                                round(time.monotonic() - started_mono, 2), stop_reason,
                                self.transient_faults,
                            )

                        if self._is_dead_now():
                            died_during_skill = True
                            raise Replan("角色已死亡，中断当前技能等待重生")
                        if not fire_escape and self.state.has_contact_fire():
                            card_hit("C-227", "动作边界终止仍在执行的常规技能")
                            safety_preempted = True
                            raise Replan("接触火焰，交由安全脱险")
                        if self.state.get_in_wall() is not None and not in_wall_escape and not (
                            decision.safety_escape and active_skill.name == "emergency_escape"
                            and active_skill.args.get("intent") in ("surface", "douse")
                        ):
                            card_hit("C-195", "未脱困，抢占普通技能的下一步动作")
                            safety_preempted = True
                            raise Replan("动作被方块窒息安全意图抢占")

                        if steps > steps_at_skill_start and self._maybe_relog_clear_hostiles(active_skill):
                            active_skill = None
                            force_observation = True
                            break

                        review = None
                        if decision.work_budget_s is not None and self._clock() >= skill_t0 + decision.work_budget_s:
                            review = "work_budget_exceeded"
                        elif (decision.objective is not None and decision.objective.side_trip_core_floor is not None
                              and isinstance(self.planner, CampaignPlanner)):
                            review = self.planner.side_trip_interrupt(self.state, decision)
                            if (review not in (None, "side_trip_timeout")
                                    and protects_diamond_trip(self.state, active_skill)):
                                card_hit("C-1343", f"原 C-1330：深井采钻未收工，推迟战略中断 {review}")
                                review = None
                        if review is not None:
                            if self.observer is not None and self.observer.tape is not None:
                                self.observer.tape.end_skill_slice()
                            active_skill.abort()
                            self.planner.release_skill_materials()
                            last_work_end = self._clock()
                            if self.observer is not None:
                                self.observer.on_skill_end(active_skill, "budget_stopped", self.state,
                                                           error_code=review, died_or_disconnected=False)
                            card_hit("C-1082", f"动作边界停止战略作业：{review}")
                            active_skill = None
                            force_observation = True
                            break

                        if relog_flee:
                            escape_step_hp = self.state.hp
                        self._remember_session_origin()
                        if deadline is not None:
                            if (canopy_context != self._canopy_recovery.context(self.state, self.executor)
                                    or not safe_to_fill(self.state, recovery_hold=recovery_filler)
                                    or (recovery_filler and self._pos_tuple(self.state.st) != skill_start_pos)):
                                safety_preempted = True
                                raise Replan("填充活交还安全层")
                        call_deadline = deadline if watchdog.timeout_s <= 0 else (
                            watchdog.deadline if deadline is None else min(deadline, watchdog.deadline)
                        )
                        step_origin = self._pos_tuple(self.state.st)
                        if call_deadline is None:
                            done = active_skill.step(self.executor, self.state)
                        else:
                            with request_deadline(call_deadline, self._clock, optional=deadline is not None):
                                done = active_skill.step(self.executor, self.state)
                        current_receipt = getattr(self.executor, "last_action_receipt", None)
                        if current_receipt is not None and current_receipt is not action_receipt:
                            name, result, self._last_action_at, move_start = current_receipt
                            action_receipt = current_receipt
                            watchdog.observe(self._clock(), name, result)
                            if name == "move_to" or self.state.inventory is not self._breakout_inventory:
                                self._observe_breakout()
                            if (name in ("move_to", "control")
                                    and not (decision.safety_escape or active_skill.name.startswith("breakout_"))
                                    and isinstance(result, dict) and not result.get("interrupted_by")):
                                failed_move = getattr(self.executor, "last_failed_move", None)
                                # control 回执没有 move_start：以本步开始时的坐标衡量短控位移。
                                start = (self._pos_tuple({"pos": move_start}) if move_start is not None
                                         else step_origin)
                                end = self._pos_tuple(result)
                                # 矿梯 dig+control 爬升后紧跟的同格居中 move_to 不是原地重复移动：
                                # control 推进了有效位移就先清零 L4 计数；小位移的 control 不计数。
                                if (name == "move_to"
                                        or (start is not None and end is not None
                                            and math.dist(start, end) >= self._breakout.config.small_move_distance)):
                                    if name == "control":
                                        card_hit("C-1505", "control 有效位移已清零 L4 原地移动计数")
                                    if self._breakout.move(start, end, name):
                                        raise Replan("破局 L4：停止无进展的重复移动")
                        if not done:
                            step = active_skill.last or {}
                            if not isinstance(self.executor, Executor) or step.get("op") in (
                                "shelter_wait", "death_cooldown_wait", "furnace_wait",
                            ):
                                watchdog.observe(self._clock(), step.get("op", ""), step.get("result"))
                        if (not decision.safety_escape
                                and (void := getattr(self.executor, "void_preempt", None)) is not None
                                and void[0] != canopy_context[1]):
                            safety_preempted = True
                            raise Replan("动作被安全层抢占: void_risk")
                        if watchdog.expired(self._clock()):
                            raise RequestDeadlineExceeded("技能未收到动作回执")
                        if sleep_wait is not None:
                            sleep_wait.observe_step(self.state, None if done else active_skill.last)
                        if not decision.filler:
                            self._maybe_radar_scan(idle=True)
                        if done:
                            skill_done = True
                            break
                        steps += 1
                        receipt = (active_skill.last or {}).get("result")
                        if isinstance(receipt, dict) and receipt.get("interrupted_by") == "hurt" and _zero_health(receipt):
                            raise ApiError("interrupted", "动作部分完成但受击后血量为零", receipt)
                        if canopy_start is not None:
                            step = active_skill.last or {}
                            move_receipt = (receipt or step.get("error")
                                            if step.get("op") in ("move_to", "control") else None)
                            canopy_start = self._canopy_recovery.sample(self, canopy_start, move_receipt)
                        if self.observer is not None:
                            self.observer.on_step(active_skill, active_skill.last, self.state, client=self.client)
                        if relog_flee:
                            # The generator may not refresh health until its next step, after this gate.
                            try:
                                st = self.state.refresh_status(self.client, max_age_s=0)
                            except ApiError as refresh_err:
                                if refresh_err.kind == FATAL:
                                    raise
                                st = self.state.st
                            if (self.state.hp < escape_step_hp
                                    and (st.get("nearest_hostile") or {}).get("dist", math.inf)
                                    <= RELOG_ESCAPE_RADIUS):
                                self._mark_relog_escape_failure()
                except (Replan, ApiError, RequestDeadlineExceeded) as e:
                    if isinstance(e, ApiError) and e.kind == FATAL:
                        self._abort_fatal_skill(active_skill, e)
                        active_skill = None
                        raise
                    if active_skill is not None:
                        skill_dt = max(0.0, self._clock() - skill_t0)
                        if not decision.filler:
                            last_work_end = self._clock()
                        failed_name = active_skill.name
                        if self.observer is not None and self.observer.tape is not None:
                            self.observer.tape.end_skill_slice()
                        active_skill.abort()
                        self._save_checkpoint_if_configured(only_if_leases_changed=True)
                        code, extra = failure(e)
                        interrupted_by = extra.get("cause", extra.get("interrupted_by")) if code == "interrupted" else None
                        lethal_hurt = interrupted_by == "hurt" and _zero_health(extra)
                        if lethal_hurt:
                            card_hit("C-216", "受击回执血量为零，在死亡事件同步之前封锁派发")
                            self._pending_session_recovery = _PendingSessionRecovery(
                                pre_inv_fp, awaiting_death_status=True,
                            )
                        is_real_death = (
                            died_during_skill
                            or code in _DEATH_CODES
                            or interrupted_by == "death"
                            or lethal_hurt
                            or self._is_dead_now()
                        )
                        if code == "death_loop_cooldown" and not isinstance(e, ApiError):
                            e = ApiError(code, str(e), extra)
                        needs_session_recovery = is_real_death or code == "not_connected"
                        recovery_err = e if isinstance(e, ApiError) else None
                        if not needs_session_recovery:
                            st = self.state.st
                            # API §5: a lone not_ready can be endpoint-specific. Check the
                            # session, not just the inventory cache left by the monitor.
                            try:
                                if not (code == "not_ready" and self._status_unready(st)
                                        and time.monotonic() - self.state.status_at <= self.state.config.status_ttl_s):
                                    st = self.state.refresh_status(self.client, max_age_s=0)
                                if self._status_unready(st):
                                    needs_session_recovery = True
                                    recovery_err = ApiError("not_ready", "状态确认会话尚未就绪")
                                elif code == "not_ready" and not self._is_dead_now():
                                    self.state.invalidate_inventory()
                                    self.state.refresh_inventory(self.client)
                            except ApiError as refresh_err:
                                if refresh_err.kind == FATAL:
                                    raise
                                # 会话类错误按死亡/断线恢复；网关抖动不算死亡，留给下一拍退避刷新
                                if refresh_err.code in SESSION_CODES or (code == refresh_err.code == "not_ready"):
                                    needs_session_recovery = True
                                    is_real_death = refresh_err.code in _DEATH_CODES
                                    recovery_err = refresh_err
                                else:
                                    self._note_outage(refresh_err)
                            is_real_death |= self._is_dead_now()
                            needs_session_recovery |= is_real_death
                        if not needs_session_recovery and self._harmless_void_interruption(canopy_context[1]):
                            card_hit("C-1342", "void_risk 抢占后低伤落地，不计技能失败")
                            if isinstance(self.planner, CampaignPlanner):
                                self.planner.retry_void_interruption(decision)
                            if callable(release := getattr(self.planner, "release_skill_materials", None)):
                                release()
                            if self.observer is not None:
                                self.observer.on_skill_end(
                                    active_skill, "safety_preempted", self.state, error_code="void_risk",
                                    error_msg=str(e), died_or_disconnected=False,
                                )
                            active_skill = None
                            force_observation = True
                            continue
                        if (not needs_session_recovery and watchdog.expired(self._clock())
                                and canopy_context[1] == getattr(self.executor, "_preempt_epoch", None)):
                            self._breakout.timed_out(self._clock(), failed_name, chunk_of(self.state))
                            if callable(release := getattr(self.planner, "release_skill_materials", None)):
                                release()
                            skills_replan += 1
                            if self.observer is not None:
                                self.observer.on_skill_end(
                                    active_skill, "replan", self.state, error_code="skill_watchdog",
                                    error_msg=str(e), died_or_disconnected=False,
                                )
                            active_skill = None
                            force_observation = True
                            continue
                        safety_paused = isinstance(e, (SmeltSafetyInterrupted, LandmarkTravelPaused)) or (
                            safety_preempted and pending_landmark_route(self.state, active_skill.goal) is not None
                        )
                        if (needs_session_recovery or decision.safety_escape or failed_name == "emergency_escape"
                                or isinstance(active_skill, DescendCanopy) or safety_paused
                                or ("抢占" in str(e) or (extra.get("cause") in ("hurt", "death", "stop")
                                                        and str(e) != "stalled_early"))):
                            self._canopy_recovery.reset()
                        elif not decision.filler:
                            if canopy_start is not None:
                                canopy_start = self._canopy_recovery.sample(self, canopy_start, extra)
                            self._canopy_recovery.record_failure(self, canopy_context, canopy_start, code, str(e))
                        if safety_paused and not needs_session_recovery:
                            self._unreleased_busy_streak = 0
                            self._fast_fail_streak = None  # 普通秒败计数不因安全暂停累计；下面单独计安全暂停
                            self._note_safety_pause(active_skill, failure_cause(code, str(e)), skill_dt)
                            self.planner.release_skill_materials()
                            self.log(f"[loop] 安全中断 {active_skill}: {e}")
                            if self.observer is not None:
                                self.observer.on_skill_end(
                                    active_skill, "safety_preempted", self.state,
                                    error_code="interrupted", error_msg=str(e), died_or_disconnected=False,
                                )
                            active_skill = None
                            continue
                        sleep_pause = (None if needs_session_recovery or code in SESSION_CODES or code == "interrupted"
                                       else bed_window_pause(failed_name, e, self.state.st))
                        if sleep_pause is None:
                            if not decision.filler:
                                self.recent_failures.append(f"{active_skill.name}: {e}")
                            self.log(f"[loop] 技能中断 {active_skill}: {e}")
                        else:
                            self.log(f"[loop] 等待睡眠窗口 {active_skill}: {sleep_pause}")
                        session_interrupted = needs_session_recovery and not is_real_death and (
                            code == "not_connected"
                            or (recovery_err is not None and recovery_err.code == "not_ready")
                        )
                        if session_interrupted and code == "not_connected":
                            card_hit("C-255", "丢弃断线技能，会话恢复后重新派发，不计目标失败")
                        if not needs_session_recovery and code in ("interrupted", "busy"):
                            stop_fn = getattr(self.executor, "stop", None)
                            if code == "busy":
                                busy_unreleased = False
                                if callable(stop_fn):
                                    try:
                                        stop_fn(raise_on_error=True)
                                    except TypeError:
                                        stop_fn()
                                    except ApiError as stop_err:
                                        if stop_err.code == "busy":
                                            busy_unreleased = True
                                    except Exception:
                                        pass
                                if busy_unreleased:
                                    self._unreleased_busy_streak += 1
                                    if self._unreleased_busy_streak >= 3:
                                        self._recover_stuck_busy_session()
                                else:
                                    self._unreleased_busy_streak = 0
                            else:
                                self._unreleased_busy_streak = 0
                                if callable(stop_fn):
                                    stop_fn(raise_on_error=False)
                                if interrupted_by == "hurt":
                                    if callable(record := getattr(self.planner, "record_close_hurt_receipt", None)):
                                        record(self.state, extra)
                                    self._maybe_set_hurt_flee_intent(failed_name, extra)
                        elif not needs_session_recovery:
                            self._unreleased_busy_streak = 0
                        if failed_name == "emergency_escape" or getattr(decision, "safety_escape", False):
                            self._acknowledge_safety_intent(completed=False)
                        safety_preempted |= canopy_context[1] != getattr(self.executor, "_preempt_epoch", None)
                        last_failed_move = getattr(self.executor, "last_failed_move", None)
                        if (not needs_session_recovery and not safety_preempted and not decision.safety_escape
                                and last_failed_move is not None and last_failed_move is not failed_move):
                            origin, move_code = last_failed_move
                            if move_code in ("stalled", "path_not_found", "timeout"):
                                self._breakout.move(self._pos_tuple({"pos": origin}),
                                                    self._pos_tuple(self.state.st), move_code)
                        if not (needs_session_recovery or safety_preempted or sleep_pause is not None):
                            self._breakout_failure(
                                active_skill, decision, failure_goal, code, str(e), skill_start_pos, error=e,
                            )
                        if flee_scope is not None and not (
                            isinstance(active_skill, EmergencyEscape) and active_skill.stalled_flee_acted
                        ):
                            count_failure = not (needs_session_recovery or safety_preempted)
                            close_flee_retry = record_flee_result(
                                self.state, flee_scope, skill_start_pos, str(e) if count_failure else "",
                                fast=skill_dt < 1.0, error_code=code if count_failure else "",
                                hurt_interrupted=not needs_session_recovery and interrupted_by == "hurt",
                                counter_candidate=counter_candidate, damage_epoch=flee_damage_epoch, client=self.client,
                            )
                        if relog_flee and not needs_session_recovery and not self._is_dead_now() and (
                            "脱离未完成" in str(e) or "未找到可确认的安全退路" in str(e)
                            or (escape_step_hp is not None and self.state.hp < escape_step_hp)
                        ):
                            self._mark_relog_escape_failure()
                        if needs_session_recovery or code in SESSION_CODES or code == "not_ready":
                            self._failure_tier_scope = None
                        elif escape_before is not None and code not in ("interrupted", "busy"):
                            self._observe_escape_progress(escape_before, monitor)
                        environment = e if isinstance(e, EnvBlocked) and not needs_session_recovery else None
                        if sleep_pause is not None:
                            environment = sleep_pause
                        route_deferred = isinstance(e, AllayApproachDeferred)
                        if isinstance(active_skill, GatherFood) and active_skill.wide_search and not needs_session_recovery:
                            intent = self.state.safety_intent or {}
                            if (safety_preempted or code in ("safety_preempted", "void_risk")
                                    or intent.get("severity") == "urgent"):
                                # An aborted scan is not evidence that this area has no food.
                                safety_preempted, environment = True, None
                        outcome = "env_blocked" if environment is not None else (
                            "session_interrupted" if session_interrupted else "replan"
                        )
                        scope = active_skill.attempted_scope
                        streak = 0
                        if decision.filler:
                            skills_replan += 1
                        elif environment is not None:
                            self._path_failures.pop(scope, None)
                            if isinstance(self.planner, CampaignPlanner):
                                self.planner.record_environment_block(active_skill, environment, self.state, elapsed_s=skill_dt)
                            else:
                                self.planner.record_environment_block(active_skill, environment, self.state)
                            last_env_scope = scope
                        else:
                            skills_replan += 1
                            if code in ("path_not_found", "stalled") and not needs_session_recovery and not route_deferred:
                                streak = self._path_failures.get(scope, 0) + 1
                                self._path_failures[scope] = streak
                            elif not session_interrupted:
                                self._path_failures.pop(scope, None)
                        brake_outcome = "safety_preempted" if safety_preempted else outcome
                        if decision.filler:
                            if not needs_session_recovery and not safety_preempted and code != "interrupted":
                                record_idle_filler_miss(self.state, filler_site, self._clock())
                                if isinstance(e, Replan) and not brake_ledger.temporary_worksite_failure(str(e), e):
                                    cooldown_s = max(60.0, active_skill.cooldown_s,
                                                     getattr(environment, "retry_after_s", 0.0) or 0.0)
                                    active_skill.mark_failed(cooldown_s=cooldown_s)
                                    card_hit("C-836", f"{failed_name} 失败，仅写入技能冷却 {cooldown_s:g} 秒")
                            retry_delay = 0.0
                        elif route_deferred or sleep_pause is not None:
                            self._fast_fail_streak = None
                            if route_deferred and not needs_session_recovery:
                                retry_after = getattr(e, "retry_after_s", 0.0) or 30.0
                                cooldown_s = min(60.0, max(15.0, retry_after))
                                active_skill.mark_failed(cooldown_s=cooldown_s)
                                retry_delay = 0.5
                                card_hit("C-1309", f"悦灵接近暂缓，技能冷却 {cooldown_s:g} 秒")
                            self._record_brake_result(
                                active_skill, brake_outcome, code, str(e), environment or e,
                                main_path=main_path, safety_return=decision.brake_safety_return,
                            )
                        else:
                            retry_delay = self._finish_skill_attempt(
                                active_skill, outcome, code, skill_dt, path_streak=streak,
                                ordinary_cooldown=environment is None and not session_interrupted and not (
                                    failed_name == "emergency_escape" and code == "busy"
                                ),
                                session_interrupted=needs_session_recovery or self._is_dead_now(),
                                close_flee_retry=close_flee_retry,
                                error_msg=str(e), error=environment or e, brake_outcome=brake_outcome,
                                main_path=main_path, safety_return=decision.brake_safety_return,
                            )
                        if self.observer is not None:
                            if not needs_session_recovery and (self.state.st.get("sneaking") or self.state.st.get("blocking")):
                                try:
                                    self.state.refresh_status(self.client, max_age_s=0)
                                except ApiError as refresh_err:
                                    if refresh_err.kind == FATAL:
                                        raise
                            self.observer.on_skill_end(
                                active_skill,
                                outcome,
                                self.state,
                                error_code="env_blocked" if environment is not None else code,
                                error_msg=str(e),
                                died_or_disconnected=needs_session_recovery,
                                **({"environment": environment} if environment is not None else {}),
                                **({"environment_recovery": True} if decision.environment_recovery and not needs_session_recovery else {}),
                            )
                        if session_interrupted:
                            if not decision.filler and isinstance(self.planner, CampaignPlanner):
                                self.planner.record_session_interruption(active_skill, elapsed_s=skill_dt)
                            if callable(release := getattr(self.planner, "release_skill_materials", None)):
                                release()
                        elif not decision.filler and environment is None and hasattr(self.planner, "record_skill_outcome"):
                            self.planner.record_skill_outcome(
                                failed_name,
                                ok=False,
                                elapsed_s=skill_dt,
                                count_for_stop_loss=(not route_deferred and self._count_for_stop_loss(active_skill)
                                                     and not brake_ledger.temporary_worksite_failure(str(e), e)),
                                completed_advs=(
                                    set(self.observer.server_advancements)
                                    if self.observer is not None
                                    else set(self._server_advancements)
                                ),
                            )
                        if (self.config.checkpoint_path and
                                memo_for(self.state).checkpoint_revision != self._checkpoint_revision):
                            self._save_checkpoint_if_configured(only_if_leases_changed=True)
                        active_skill = None
                        if needs_session_recovery:
                            if self.config.stop_on_death and (is_real_death or self._is_dead_now()):
                                self._record_death_and_stop(pre_inv_fp, initial_err=recovery_err, cause_hint=str(e))
                                stop_reason = "death_stopped"
                                break
                            if self._recover_guarded(
                                pre_inv_fp, initial_err=recovery_err, death_signaled=is_real_death,
                            ):
                                deaths_recovered += 1
                            elif self._outage_exceeded():
                                stop_reason = "transient_outage"
                                break
                            continue
                except Fatal as e:
                    self._abort_fatal_skill(active_skill, e)
                    active_skill = None
                    raise
                except KeyboardInterrupt:
                    stop_reason = "keyboard_interrupt"
                    break

                if skill_done and active_skill is not None:
                    self._canopy_recovery.reset()
                    self._unreleased_busy_streak = 0
                    skill_dt = max(0.0, self._clock() - skill_t0)
                    finished_skill = active_skill
                    active_skill = None
                    finished_name = finished_skill.name
                    if not decision.filler:
                        last_work_end = self._clock()
                        self._path_failures.pop(finished_skill.attempted_scope, None)
                    if self.observer is not None and self.observer.tape is not None:
                        self.observer.tape.end_skill_slice()
                    relocation_observed = True
                    try:
                        if monitor is not None and self.config.async_observe_for_llm:
                            if self.state.inventory_dirty:
                                self.state.refresh_inventory(self.client)
                            if (decision.brake_relocation is not None
                                    or self.state.st.get("sneaking") or self.state.st.get("blocking")):
                                self.state.refresh_status(self.client, max_age_s=0)
                        else:
                            relocation_observed = self._refresh_with_backoff(
                                force_status=decision.brake_relocation is not None,
                            )
                    except ApiError as refresh_err:
                        relocation_observed = False
                        self._escape_probe_error(refresh_err)
                    post_err = (verifier(self.state, before_counts) or "") if callable(verifier) else ""
                    environment = None
                    if not post_err and decision.brake_relocation is not None:
                        _, relocation = decision.brake_relocation
                        if not relocation_observed or not relocation.confirmed(self.state):
                            post_err = "连撞外迁未完成：未确认离开禁区并在至少 24 格外落地"
                            environment = EnvBlocked(
                                post_err, missing_predicate="brake_relocation_landing",
                                searched_volume="本次外迁尝试的落脚点", wake_on="cooldown",
                                retry_after_s=max(1.0, finished_skill.cooldown_s),
                            )
                            card_hit("C-835", "外迁未确认达标落地，按环境阻塞退避")
                            if isinstance(self.planner, CampaignPlanner):
                                self.planner.record_environment_block(
                                    finished_skill, environment, self.state, elapsed_s=skill_dt,
                                )
                            else:
                                self.planner.record_environment_block(finished_skill, environment, self.state)
                            last_env_scope = finished_skill.attempted_scope
                    ok = not post_err
                    if not in_wall_escape and (finished_name == "emergency_escape" or getattr(decision, "safety_escape", False)):
                        self._acknowledge_safety_intent(completed=ok)
                    if flee_scope is not None:
                        reason = "" if self._is_dead_now() else post_err
                        close_flee_retry = record_flee_result(
                            self.state, flee_scope, skill_start_pos, reason, fast=skill_dt < 1.0,
                            counter_candidate=counter_candidate, damage_epoch=flee_damage_epoch, client=self.client,
                        )
                        if ok:
                            self._breakout.flee(self._clock(), skill_start_pos, self._pos_tuple(self.state.st), "")
                    if relog_flee:
                        if ok:
                            self._relog_escape_failure = None
                        elif not self._is_dead_now():
                            self._mark_relog_escape_failure()
                    if escape_before is not None:
                        self._observe_escape_progress(escape_before, monitor)
                    if ok:
                        if getattr(finished_skill, "arrived", False) and finished_name == "breakout_travel":
                            released = self._breakout.arrived(chunk_of(self.state))
                            if isinstance(self.planner, CampaignPlanner):
                                for gid in released:
                                    self.planner.rules._clear_single_goal_cooldown(gid, self.state)
                                self.planner.set_objective(None)
                        if not decision.filler and finished_name not in _ESCAPE_PROGRESS_SKILLS:
                            self._reset_failure_tier(self._pos_tuple(self.state.st))
                        self._clear_safety_pause_streaks(finished_skill)  # 同一技能跑通即打断安全暂停连败
                        skills_ok += 1
                    else:
                        if not self._is_dead_now():
                            self._breakout_failure(finished_skill, decision, failure_goal,
                                                  "postcondition_failed", post_err, skill_start_pos)
                        skills_replan += 1
                        if not decision.filler:
                            self.recent_failures.append(f"{finished_name}: {post_err}")
                        label = "技能环境阻塞" if environment is not None else "技能后置验收失败"
                        self.log(f"[loop] {label} {finished_skill}: {post_err}")
                    outcome = "completed" if ok else ("env_blocked" if environment is not None else "postcondition_failed")
                    code = "" if ok else outcome
                    retry_delay = self._finish_skill_attempt(
                        finished_skill, outcome, code, skill_dt, session_interrupted=self._is_dead_now(),
                        ordinary_cooldown=environment is None, error_msg=post_err, error=environment,
                        close_flee_retry=close_flee_retry,
                        main_path=main_path, safety_return=decision.brake_safety_return, filler=decision.filler,
                    )
                    goal_specs = list(self._resolve_target_goal_specs())
                    active_rules_goals = getattr(getattr(self.planner, "rules", None), "active_goals", ()) or ()
                    counter_progress = (
                        isinstance(finished_skill, EmergencyEscape) and finished_skill.stalled_flee_progress_pending
                    )
                    if counter_progress:
                        card_hit("C-1328", "反击后收到击杀回执或不再观测到目标，立即查服务端进度")
                    force_tick = counter_progress or any(
                        g.skill == finished_name and g.done_advancements
                        for g in (*goal_specs, *active_rules_goals, *GOAL_MAP.values())
                    )
                    if self.observer is not None:
                        self.observer.on_skill_end(
                            finished_skill,
                            outcome,
                            self.state,
                            error_code=code,
                            error_msg=post_err,
                            **({"environment": environment, "environment_recovery": True} if environment is not None else {}),
                        )
                        self.observer.on_progress_tick(
                            self.state, client=self.client, force=force_tick
                        )
                    elif force_tick:
                        self._refresh_server_advancements()
                    completed_advs = set(self._server_advancements)
                    if self.observer is not None:
                        completed_advs.update(self.observer.server_advancements)
                    if not decision.filler and environment is None and hasattr(self.planner, "record_skill_outcome"):
                        self.planner.record_skill_outcome(
                            finished_name,
                            ok=ok,
                            elapsed_s=skill_dt,
                            completed_advs=completed_advs,
                            count_for_stop_loss=not isinstance(finished_skill, DescendCanopy)
                            and (ok or self._count_for_stop_loss(finished_skill)),
                        )
                    target_reached = self._sync_and_check_target_goal()
                    self._maybe_save_checkpoint_on_progress(force=target_reached)
                    if target_reached and self.config.stop_on_goal:
                        stop_reason = "goal_reached"
                        goal_reached_now = True

                if goal_reached_now:
                    break
                if active_skill is None:
                    handoff_between_skills(self, monitor, timeout_only=True)
                if retry_delay and not self._is_dead_now():
                    # No Executor lock is held: the monitor can still preempt during backoff.
                    if self.config.max_seconds > 0:
                        retry_delay = min(retry_delay, self.config.max_seconds - (time.monotonic() - started_mono))
                    if retry_delay > 0:
                        self._sleep(retry_delay)

        except HandoffComplete:
            stop_reason = "handoff"
        finally:
            self._end_dispatch_idle("run_end")
            if active_skill is not None and stop_reason != "handoff":
                active_skill.abort()
            release_materials = getattr(self.planner, "release_skill_materials", None)
            if release_materials is not None:
                release_materials()
            if stop_reason != "handoff":
                self._save_checkpoint_if_configured()
            if monitor is not None:
                monitor.close()
            if self.observer is not None:
                # 外迁最后一步可能耗尽预算。还未进入下一规划拍时，保留挂起证据。
                blocked = self.planner.blocked_targets(self.state, self.observer.target_goals, refresh=False)
                self.observer.on_run_end(
                    self.state, client=None if stop_reason == "handoff" else self.client, stop_reason=stop_reason,
                    **({"environment_blocked": blocked} if blocked else {}),
                )
            if self.config.disconnect_on_exit and stop_reason != "handoff":
                try:
                    self.client.disconnect()
                except Exception:
                    pass

        return RunResult(
            steps=steps,
            skills_completed=skills_ok,
            skills_replan=skills_replan,
            deaths_recovered=deaths_recovered,
            elapsed_s=round(time.monotonic() - started_mono, 2),
            stop_reason=stop_reason,
            transient_faults=self.transient_faults,
        )
