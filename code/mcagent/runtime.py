"""运行时：状态跟踪 / 安全闸 / 串行执行器 / 打点记录。

核心事实（来自 spec v1.3.1）：
- 动作互斥且同步阻塞，所以执行器必须是串行的单飞锁。
- /status、/events、/find_blocks 不占动作锁，动作进行中也能读。
- 60s 内死 3 次 -> 下线 5 分钟，这是唯一的一票否决，安全闸优先于任何计划。
"""
from __future__ import annotations

import contextlib
import inspect
import json
import copy
import math
from dataclasses import dataclass, field, fields
from functools import wraps
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

import requests

from .cardhit import card_hit
from .client import ApiError, FATAL, REPLAN, RETRY, Client, request_budget_active, request_deadline_active

if TYPE_CHECKING:
    from .skills.terrain_view import TerrainView
    from .skills.tunnel_seal import TunnelSeal


OXYGEN_FULL = 20  # API §3.1, Minecraft 1.21
_MAX_STATUS_COALESCE_S = 0.08
_NIGHT_WATER_REENTRY_S = 120.0
SHELTER_DAWN_TICK = 23500
_DUSK_FOOD_START_TICK = 10500


def in_dusk_food_window(st: Mapping[str, Any]) -> bool:
    tick = st.get("time_of_day")
    return _move_coordinate(tick) and _DUSK_FOOD_START_TICK <= tick % 24000 <= 12400


def is_mine_night_window(st: Mapping[str, Any]) -> bool:
    """Mines can seal from the start of dusk prep, without extending surface shelter hours."""
    dim = str(st.get("dimension") or "overworld").strip().removeprefix("minecraft:") or "overworld"
    tick = st.get("time_of_day")
    return dim == "overworld" and (
        _DUSK_FOOD_START_TICK <= tick % 24000 < SHELTER_DAWN_TICK
        if _move_coordinate(tick) else st.get("is_day") is False
    )


def is_night_shelter_window(st: Mapping[str, Any]) -> bool:
    """Overworld shelter window; an observed tick distinguishes dusk from daylight."""
    if not isinstance(st, Mapping):
        return False
    dim = str(st.get("dimension") or "overworld").strip().removeprefix("minecraft:") or "overworld"
    if dim != "overworld":
        return False
    tod = st.get("time_of_day")
    return (12600 <= tod % 24000 <= SHELTER_DAWN_TICK
            if _move_coordinate(tod) else st.get("is_day") is False)


class Replan(Exception):
    """前置条件不成立，当前任务作废，换一个目标。"""


EnvironmentWake = Literal[
    "chunk_moved", "day", "night", "inventory_changed", "cell_or_inventory_changed", "pit_exit_or_inventory_changed",
    "survey_spiral_ready", "cell_inventory_or_night_changed", "wheat_seed_search_ready", "shelter_hard_face",
    "shelter_resume_ready",
    "entity_seen", "site_seen", "food_lease_ready", "food_source_moved", "cooldown", "dry_ground", "health_or_clear_area",
    "night_shelter_landing", "bed_dusk",
]


class EnvBlocked(Replan):
    """已有环境观察证据，挂起当前技能，等待对应条件变化。"""

    def __init__(
        self, message: str, *, missing_predicate: str, searched_volume: str, wake_on: EnvironmentWake,
        retry_after_s: float = 0.0,
    ) -> None:
        super().__init__(message)
        if wake_on not in ("chunk_moved", "day", "night", "inventory_changed",
                           "cell_or_inventory_changed", "pit_exit_or_inventory_changed", "survey_spiral_ready",
                           "cell_inventory_or_night_changed", "wheat_seed_search_ready", "shelter_hard_face",
                           "shelter_resume_ready",
                           "entity_seen", "site_seen", "food_lease_ready", "food_source_moved", "cooldown", "dry_ground",
                           "health_or_clear_area", "night_shelter_landing", "bed_dusk"):
            raise ValueError(f"未知环境唤醒条件: {wake_on}")
        if wake_on == "cooldown" or (wake_on == "cell_or_inventory_changed" and retry_after_s != 0):
            if not (math.isfinite(retry_after_s) and retry_after_s > 0):
                raise ValueError("重试间隔必须是有限正数")
        elif retry_after_s != 0:
            raise ValueError("retry_after_s 只支持冷却或站位／背包变化唤醒")
        self.missing_predicate = missing_predicate
        self.searched_volume = searched_volume
        self.wake_on = wake_on
        self.retry_after_s = retry_after_s

    def evidence(self) -> dict[str, str]:
        evidence = {
            "message": str(self),
            "missing_predicate": self.missing_predicate,
            "searched_volume": self.searched_volume,
            "wake_on": self.wake_on,
        }
        if self.retry_after_s:
            evidence["retry_after_s"] = str(self.retry_after_s)
        return evidence


class Fatal(Exception):
    """认证/接口级错误，别继续硬跑。"""


@dataclass(frozen=True)
class RuntimeConfig:
    # 临时工程值，必须用官方 C1/寻路证据标定；不代表已验证的生存阈值。
    poll_safe_s: float = 0.8
    poll_risk_s: float = 0.25
    observer_min_interval_s: float = 0.15
    status_ttl_s: float = 0.2
    stop_cooldown_s: float = 10.0
    hp_crit: float = 8.0
    hp_risk: float = 14.0
    oxygen_warn: float = 6.0
    hostile_risk_dist: float = 16.0
    hostile_flee_dist: float = 6.0
    creeper_urgent_dist: float = 5.0
    food_warn: float = 6.0
    food_crit: float = 2.0
    night_start: float = 13000.0
    night_end: float = 23000.0
    support_ttl_s: float = 5.0
    void_fall_delta: float = 0.5
    void_fall_probe_depth: int = 16
    void_fall_min_hp: float = 8.0  # 低于此值记录受伤落地警告，不决定是否抢占。
    safe_cooldown_s: float = 65.0
    model_timeout_s: float = 8.0
    # C-1565：目标选择在边界上最多同步等模型这么久（6 秒），超时回规则。
    model_objective_wait_s: float = 6.0
    model_min_interval_s: float = 20.0
    model_review_s: float = 240.0
    model_failure_count: float = 2.0
    status_coalesce_s: float = _MAX_STATUS_COALESCE_S

    @classmethod
    def load(cls):
        values = {f.name: float(os.environ.get("MC_" + f.name.upper(), f.default)) for f in fields(cls)}
        if not 0 <= values["status_coalesce_s"] <= _MAX_STATUS_COALESCE_S:
            raise ValueError("MC_STATUS_COALESCE_S 必须在 [0, 0.08] 秒内")
        if any(not math.isfinite(v) or v <= 0 for key, v in values.items() if key != "status_coalesce_s"):
            raise ValueError("MC 运行时阈值必须为有限正数")
        if not values["void_fall_probe_depth"].is_integer():
            raise ValueError("MC_VOID_FALL_PROBE_DEPTH 必须为正整数")
        values["void_fall_probe_depth"] = int(values["void_fall_probe_depth"])
        # 兼容已有 .env 中按旧网关 300 刻度配置的阈值（旧默认值为 80）。
        if OXYGEN_FULL < values["oxygen_warn"] <= 300:
            values["oxygen_warn"] /= 15
        if values["oxygen_warn"] > OXYGEN_FULL:
            raise ValueError("MC_OXYGEN_WARN 必须使用 1.21 的 20 格氧气刻度")
        if values["poll_risk_s"] > values["poll_safe_s"] or values["hp_crit"] > values["hp_risk"]:
            raise ValueError("风险轮询不能比安全轮询慢，危急血量不能高于预警血量")
        if values["food_crit"] > values["food_warn"]:
            raise ValueError("危急饱食度不能高于预警饱食度")
        if values["safe_cooldown_s"] < 65:
            raise ValueError("死亡循环冷却不能低于 65 秒")
        return cls(**values)


def _locked(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


_SUPPORT_CACHE_TTL_S = 1.5
_SUPPORT_SECTION_REUSE_S = 0.35
_ACTIVE_RISK_ACTIONS = frozenset({"move_to", "control", "attack", "shoot", "dismount"})
CONTACT_FIRE_BLOCKS = frozenset({"fire", "soul_fire", "campfire", "soul_campfire"})
_CONTACT_FIRE_HURT_S = 4.0
_FIRE_CELL_TTL_S = 120.0
_IN_WALL_QUIET_S = 0.75
_ENTITY_OBSERVATION_TTL_S = 15.0
_SAFETY_ENTITY_TTL_S = 4.0
_FOOTING_HISTORY_S = 20.0


def _is_in_wall(source: object) -> bool:
    return str(source or "").strip().lower().removeprefix("minecraft:") in ("in_wall", "inwall")


@dataclass(frozen=True)
class InWallHurt:
    seq: int
    first_seq: int
    observed_at: float
    episode: int


@dataclass(frozen=True)
class EntityObservation:
    scope: tuple[str, int, int]
    observed_at: float
    origin: tuple[float, float, float]
    radius: float
    types: frozenset[str]
    rows: tuple[dict, ...]


def fire_contact_cells(pos):
    """Feet/body footprint including the floor cell and /status rounding (API §3.1).

    脚下格（站立承重格）也要看：岩浆块、营火这类伤害源常在被踩着的方块里，
    只查脚格+头格会漏掉它们（C-1558）。
    """
    if not _move_position(pos):
        return
    x, y, z = pos
    for bx in range(math.floor(x - 0.35), math.floor(x + 0.35) + 1):
        for bz in range(math.floor(z - 0.35), math.floor(z + 0.35) + 1):
            for by in range(math.floor(y) - 1, math.ceil(y + 1.8)):
                yield bx, by, bz


def _edit_near_support(target: tuple, under: tuple) -> bool:
    # Include neighboring collision cells and server-selected targets.
    return not target or all(abs(a - b) <= 1 for a, b in zip(target, under))


# ---------------------------------------------------------------- 状态
class State:
    #: 触发接近死亡循环（60s 内 ≥2 死）后的强制避险冷却时长（秒，留 5s 缓冲防窗口边界抖动）
    SAFE_COOLDOWN_S: float = 65.0

    def __init__(self, config: Optional[RuntimeConfig] = None):
        self.config = config or RuntimeConfig.load()
        self.SAFE_COOLDOWN_S = self.config.safe_cooldown_s
        self._lock = threading.RLock()
        self._status_fetch = threading.Lock()
        self._inventory_fetch = threading.Lock()
        self._event_fetch = threading.Lock()
        self.status_at = float("-inf")
        self.inventory_at = float("-inf")
        self.events_at = float("-inf")
        self.inventory_dirty = True
        self._inventory_generation = 0
        self._status_generation = 0
        self._action_epoch = 0
        self._status_mutations = 0
        self._coalescible_status: tuple[Client, int, float] | None = None
        self.safety_intent: Optional[dict] = None
        self.active_escape_intent: Optional[str] = None
        self._checked_mine_landing: tuple[tuple[int, int, int], tuple[str, int, int], int, float, float] | None = None
        self._night_water_escape: tuple[tuple[str, int, int], float | None] | None = None
        self.risk_context = {"near_water": False, "near_void": False, "void_guard": False}
        self.support: dict = {}
        self._support_site: tuple | None = None
        self._support_revision = 0
        self._support_edit: tuple | None = None  # () means an unknown target.
        self._safety_wake = threading.Event()
        self.st: dict = {}
        self.terrain_view: TerrainView | None = None
        self.last_seq: int = 0
        self.events: deque = deque(maxlen=400)
        self._sleep_event_scope: tuple[tuple[str, int, int], int] | None = None
        self.deaths: deque = deque(maxlen=20)  # 本机 monotonic 秒时间戳，免疫客户端/服务端时钟差
        self.death_epoch = 0  # 单调计数，不随近期死亡队列滚动。
        self.night_deaths_streak = 0
        self._night_bury_failures: dict[tuple[int, int, int], int] = {}
        self._night_bury_miss: tuple[tuple[str, int, int], tuple[int, int, int], int, float] | None = None
        self.connection_epoch = 0  # Observed disconnects and backend/character changes, not respawns.
        self._dimension_epoch = 0
        self._world_dimension = ""
        self.inventory: dict = {}
        self.last_alive_inventory: dict | None = None
        self._alive_inventory_epoch: int | None = self.death_epoch
        self.respawn_corpse: tuple[int, str, int] | None = None  # life epoch, dimension, ledger id
        self.completed_advancements: set[str] = set()
        self.safe_mode_until: float = 0.0
        self._status_booted: bool = False
        self._events_booted: bool = False
        self._seen_death_t_ms: set[int] = set()
        self._seen_death_seqs: set[int] = set()
        self._unlinked_alive_death_mono: Optional[float] = None
        self._totem_guard: Optional[dict[str, Any]] = None
        self.sealed_shelter: Optional[dict[str, Any]] = None
        self.tunnel_seal: TunnelSeal | None = None
        self.deep_dark_mining_goal: str | None = None
        self.breakout_barrier: tuple | None = None
        self.last_hurt_at: float = 0.0
        self.last_hurt_seq: int | None = None
        self.last_hurt_info: dict[str, Any] = {}
        self.damage_epoch = 0  # Status drops and confirmed damage events both invalidate flee backoff.
        self._flee_threat_holds: dict[tuple[str, int], tuple[float, tuple[tuple[str, int, int], int]]] = {}
        self._hurt_entity_at = -math.inf
        self._entity_evidence_since = -math.inf
        self._fire_hurt_at = -math.inf
        self._fire_contact_unverified = False
        self._fire_cells: dict[tuple[str, tuple[int, int, int]], float] = {}
        self._fire_exits_tried: set[tuple[int, int, int]] = set()
        self._in_wall: InWallHurt | None = None
        self._in_wall_attempted: InWallHurt | None = None
        self._in_wall_damage_at = -math.inf
        self._in_wall_episode = 0
        self._in_wall_cut_used = False
        self._events_have_more = False
        self._dry_footings: deque[tuple[tuple[int, int, int], float]] = deque(maxlen=8)
        self._entity_observations: deque[EntityObservation] = deque(maxlen=8)

    @_locked
    def bump_action_epoch(self) -> None:
        self._action_epoch += 1

    @_locked
    def _begin_status_mutation(self) -> None:
        self._status_mutations += 1
        self._action_epoch += 1

    @_locked
    def _end_status_mutation(self) -> None:
        self._action_epoch += 1
        self._status_mutations -= 1

    @contextlib.contextmanager
    def _status_mutation(self):
        # Concurrent /stop, /posture and session changes need a counter, not a busy flag.
        self._begin_status_mutation()
        try:
            yield
        finally:
            self._end_status_mutation()

    @contextlib.contextmanager
    def checked_mine_landing(self, cell: tuple[int, int, int] | None):
        """Expose one checked dry mining tread only while moving onto it."""
        if cell is None:
            yield
            return
        self._checked_mine_landing = (cell, self.world_scope(), self.connection_epoch, self.last_hurt_at, self.hp)
        try:
            yield
        finally:
            self._checked_mine_landing = None

    def mine_landing_y(self, st: dict) -> int | None:
        proof = self._checked_mine_landing
        if proof is None:
            return None
        cell, scope, connection, hurt_at, hp = proof
        pos, vel = st.get("pos"), st.get("velocity")
        if (not _move_position(pos) or st.get("ready") is not True or st.get("alive") is not True
                or any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire",
                                           "held_controls", "jumping", "is_sleeping"))
                or self.world_scope() != scope or self.connection_epoch != connection
                or self.last_hurt_at > hurt_at or _num_field(st, "health", 0) < hp):
            return None
        x, y, z = cell
        if (y <= pos[1] < y + 1 and abs(pos[0] - x - 0.5) <= 0.25 and abs(pos[2] - z - 0.5) <= 0.25
                and (st.get("on_ground") is True
                     or st.get("on_ground") is False and _move_position(vel) and vel[1] < 0)):
            return y
        return None

    @_locked
    def _record_death(
        self,
        mono_ts: Optional[float] = None,
        server_t_ms: Optional[int] = None,
        seq: Optional[int] = None,
        *,
        live: bool = True,
    ) -> bool:
        """去重记录一次真实死亡（融合 status.alive 翻转、status.last_death.t 与 events.death）。"""
        if seq is not None and seq in self._seen_death_seqs:
            return False
        if server_t_ms is not None:
            for seen_t in self._seen_death_t_ms:
                if abs(seen_t - server_t_ms) <= 2000:
                    if seq is not None:
                        self._seen_death_seqs.add(seq)
                    self._seen_death_t_ms.add(server_t_ms)
                    return False
            self._seen_death_t_ms.add(server_t_ms)
        if seq is not None:
            self._seen_death_seqs.add(seq)

        now_mono = time.monotonic()
        ts = now_mono if mono_ts is None else mono_ts

        # 若前一拍刚因 alive: True->False 先记了一次未绑定 server_t 的死亡，10s 内合并为同一次
        if (
            server_t_ms is not None
            and self._unlinked_alive_death_mono is not None
            and abs(ts - self._unlinked_alive_death_mono) <= 10.0
        ):
            self._unlinked_alive_death_mono = None
            return False

        self.deaths.append(ts)
        self.death_epoch += 1
        if live and is_night_shelter_window(self.st):
            self.night_deaths_streak += 1
        self.bump_action_epoch()
        self._entity_evidence_since = now_mono
        self.sealed_shelter = None
        self._clear_fire_contact()
        self._invalidate_support()
        self._reset_in_wall()
        self._wake_safety()
        if self.deaths_in(60) >= 2:
            self.safe_mode_until = max(self.safe_mode_until, now_mono + self.SAFE_COOLDOWN_S)
        return True

    def _observe_dimension(self, value: object) -> None:
        dim = str(value or "").strip().lower().removeprefix("minecraft:")
        if dim and dim != self._world_dimension:
            if self._world_dimension:
                self._dimension_epoch += 1
                self.bump_action_epoch()
                self._entity_evidence_since = time.monotonic()
                self._clear_fire_contact()
            self._world_dimension = dim
            self._reset_in_wall()

    @_locked
    def world_scope(self) -> tuple[str, int, int]:
        """维度、死亡计数、切维计数；切回原维度也改变 scope。"""
        return self._world_dimension or "overworld", self.death_epoch, self._dimension_epoch

    @_locked
    def record_entity_observation(self, scope, observed_at, origin, radius, types, rows) -> None:
        if scope != self.world_scope() or not _move_position(origin):
            return
        if len(rows) >= 40:
            tail = rows[-1]
            limit = tail.get("pos") if isinstance(tail, dict) else None
            radius = min(radius, math.dist(origin, limit)) if _move_position(limit) else 0.0
        known = tuple(copy.deepcopy(row) for row in rows
                      if isinstance(row, dict) and type(row.get("id")) is int and _move_position(row.get("pos")))
        query = frozenset(types or ())
        # Keep the newest result for a query, including a negative observation.
        for previous in self._entity_observations:
            if previous.types == query:
                if previous.observed_at > observed_at:
                    return
                self._entity_observations.remove(previous)
                break
        self._entity_observations.append(EntityObservation(scope, observed_at, tuple(origin), radius, query, known))

    @_locked
    def recent_entity_observations(self, *, after: float) -> tuple[EntityObservation, ...]:
        now = time.monotonic()
        scope = self.world_scope()
        return tuple(scan for scan in reversed(self._entity_observations)
                     if scan.scope == scope and scan.observed_at > after
                     and now - scan.observed_at <= _ENTITY_OBSERVATION_TTL_S)

    @_locked
    def hold_flee_threat(self, identity: tuple[str, int], until: float, damage_epoch: int, now: float) -> bool:
        if damage_epoch != self.damage_epoch:
            return False
        scope = self.world_scope(), self.connection_epoch
        for key, (expiry, old_scope) in tuple(self._flee_threat_holds.items()):
            if expiry <= now or old_scope != scope:
                del self._flee_threat_holds[key]
        self._flee_threat_holds[identity] = (until, scope)
        return True

    @_locked
    def flee_threat_held(self, identity: tuple[str, int], now: float) -> bool:
        expiry, scope = self._flee_threat_holds.get(identity, (0.0, None))
        return now < expiry and scope == (self.world_scope(), self.connection_epoch)


    def _reset_in_wall(self) -> None:
        self._in_wall = None
        self._in_wall_attempted = None
        self._in_wall_damage_at = -math.inf
        self._in_wall_cut_used = False
        self._dry_footings.clear()
        if isinstance(self.safety_intent, dict) and self.safety_intent.get("kind") == "in_wall":
            self.safety_intent = None

    # ---- 更新
    def _update_support_site(self) -> None:
        st = self.st
        pos = st.get("pos")
        site = None
        if _move_position(pos) and not (st.get("in_water") or st.get("in_vehicle") or not st.get("alive", True)):
            x, y, z = pos
            # A bottom slab shares the feet cell; keep both the feet Y and actual support Y.
            under = (math.floor(x), math.floor(y - 0.01), math.floor(z))
            site = (st.get("server"), st.get("dimension"), st.get("ready"),
                    st.get("on_ground"), st.get("in_lava"), math.floor(y), under)
        if site != self._support_site:
            self._support_site = site
            self._invalidate_support()

    def _invalidate_support(self) -> None:
        self._support_revision += 1
        self.support = {}

    @_locked
    def _wake_safety(self) -> None:
        self._safety_wake.set()

    @_locked
    def _take_safety_wake(self) -> bool:
        if not self._safety_wake.is_set():
            return False
        self._safety_wake.clear()
        return True

    @_locked
    def set_status(self, st: dict) -> None:
        self._coalescible_status = None
        was_booted = self._status_booted
        prev_alive = self.st.get("alive", True)
        hp = st.get("health", 20)
        prev_hp = self.st.get("health", 20)
        if _move_coordinate(hp) and _move_coordinate(prev_hp) and hp < prev_hp:
            self.damage_epoch += 1
            self._flee_threat_holds.clear()
            if self._in_wall is not None:
                self._in_wall_damage_at = time.monotonic()
            self.bump_action_epoch()
            self._wake_safety()
        session_changed = was_booted and (st.get("server"), st.get("username")) != (
            self.st.get("server"), self.st.get("username"))
        if session_changed:
            self.night_deaths_streak = 0
            self._night_bury_failures.clear()
            self._night_bury_miss = None
            self.connection_epoch += 1
            self._night_water_escape = None
            self.bump_action_epoch()
            self._entity_evidence_since = time.monotonic()
            self._reset_in_wall()
        self._observe_dimension(st.get("dimension"))
        if self.night_deaths_streak or self._night_bury_failures or self._night_bury_miss:
            previous, tick = self.st.get("time_of_day"), st.get("time_of_day")
            skipped_daylight = _move_coordinate(previous) and _move_coordinate(tick) and (
                tick % 24000 < previous % 24000 or tick - previous >= 24000
            )
            past_night = (
                (_move_coordinate(tick) or st.get("is_day") is True or self._world_dimension not in ("", "overworld"))
                and not is_night_shelter_window(st)
            )
            if skipped_daylight or past_night:
                self.night_deaths_streak = 0
            if (self._world_dimension in ("", "overworld") and (
                    skipped_daylight or past_night or (_move_coordinate(tick) and tick % 24000 == SHELTER_DAWN_TICK))):
                self._night_bury_failures.clear()
                self._night_bury_miss = None
        prev_pos, pos = self.st.get("pos"), st.get("pos")
        if (pos != prev_pos and _move_position(pos) and _move_position(prev_pos)
                and math.dist(pos, prev_pos) > 0.05):
            self.bump_action_epoch()
        if was_booted and (st.get("ready"), st.get("alive")) != (self.st.get("ready"), self.st.get("alive")):
            self.bump_action_epoch()
        if self.st.get("is_sleeping") is True and st.get("is_sleeping") is False:
            self._sleep_event_scope = None
        death_changed = st.get("last_death") != self.st.get("last_death")
        self.st = copy.deepcopy(st)
        self._update_support_site()
        self.status_at = time.monotonic()
        self._status_booted = True

        now_mono = time.monotonic()
        from .skills.world_memo import observe_death_status

        observe_death_status(
            self, pos if st.get("ready") and st.get("alive", True) and _move_position(pos) else None,
            dimension=self._world_dimension or "overworld", reset=session_changed or death_changed, now=now_mono,
        )
        ld = st.get("last_death") or {}
        raw_t = ld.get("t")
        ld_t_ms: Optional[int] = int(raw_t) if isinstance(raw_t, (int, float)) and raw_t > 0 else None

        alive_now = st.get("alive", True)
        if not alive_now and prev_alive:
            if ld_t_ms is not None and ld_t_ms not in self._seen_death_t_ms:
                self._record_death(mono_ts=now_mono, server_t_ms=ld_t_ms)
            else:
                # 死亡刚发生但服务端尚未刷新 last_death.t：先记一笔待合并的本地死亡
                if self._record_death(mono_ts=now_mono):
                    self._unlinked_alive_death_mono = now_mono
            return

        if ld_t_ms is not None and ld_t_ms not in self._seen_death_t_ms:
            if was_booted:
                # 运行期 last_death.t 变成新值 = 刚刚发生一次新死亡（完全不依赖本机/服务端时钟对齐）
                self._record_death(mono_ts=now_mono, server_t_ms=ld_t_ms)
            else:
                # 首次拉状态：标记该历史 last_death.t 已见，防后续轮询重复追加；
                # 若死亡刚在重启前不久发生（按墙钟 0~300s 内），按相对秒数折算进窗口以衔接崩溃恢复
                age_s = time.time() - (ld_t_ms / 1000.0)
                if -5.0 <= age_s <= 300.0:
                    self._record_death(mono_ts=now_mono - max(0.0, age_s), server_t_ms=ld_t_ms, live=False)
                else:
                    self._seen_death_t_ms.add(ld_t_ms)
        if self._night_water_escape is not None:
            scope, landed_at = self._night_water_escape
            if scope != self.world_scope():
                self._night_water_escape = None
            elif (landed_at is None and alive_now and st.get("ready") is True and st.get("on_ground") is True
                  and not any(st.get(flag) for flag in (
                      "in_water", "submerged", "in_lava", "in_vehicle", "dimension_changing",
                  ))):
                self._night_water_escape = (scope, now_mono)
                card_hit("C-435", "夜间落水后确认干地落稳，开始 120 秒禁止主动重入")
        if (
            (site := self._support_site) is not None and self._in_wall is None
            and st.get("ready") and st.get("on_ground") is True
            and not (st.get("submerged") or st.get("in_lava") or st.get("dimension_changing"))
        ):
            x, _, z = site[-1]
            cell = (x, site[-2], z)
            if self._dry_footings and self._dry_footings[-1][0] == cell:
                self._dry_footings[-1] = (cell, now_mono)
            else:
                self._dry_footings.append((cell, now_mono))

    @_locked
    def note_night_water_escape(self) -> None:
        st = self.st
        if st.get("alive", True) and not st.get("dimension_changing") and (st.get("in_water") or st.get("submerged")):
            self._night_water_escape = (self.world_scope(), None)

    @_locked
    def night_water_reentry_locked(self) -> bool:
        escape = self._night_water_escape
        return bool(escape is not None and escape[0] == self.world_scope() and escape[1] is not None
                    and time.monotonic() - escape[1] < _NIGHT_WATER_REENTRY_S)

    @_locked
    def set_inventory(self, inv: dict) -> None:
        from .skills.items import normalize_inventory_durability

        inv = copy.deepcopy(inv)
        normalize_inventory_durability(inv)
        self.inventory = inv
        self.inventory_at = time.monotonic()
        self.inventory_dirty = False
        if self._alive_inventory_epoch == self.death_epoch:
            self._remember_alive_inventory(inv)

    def _remember_alive_inventory(self, inv: dict) -> None:
        hp = self.st.get("health")
        if not (inv and self.st.get("ready") and self.st.get("alive", True) and _move_coordinate(hp) and hp > 0):
            return
        # /inventory can clear before /status or /events exposes the death.
        # Keep the prior frame until a nonempty read or a confirmed new life.
        armor = inv.get("armor")
        if (self.last_alive_inventory is None or inv.get("items") or inv.get("offhand")
                or (isinstance(armor, dict) and any(armor.values()))):
            self.last_alive_inventory = inv

    @_locked
    def pause_alive_inventory(self) -> None:
        self._alive_inventory_epoch = None

    @_locked
    def resume_alive_inventory(self, death_epoch: int, inv: dict, *, new_life: bool = True) -> None:
        if self.death_epoch == death_epoch:
            self._alive_inventory_epoch = death_epoch
            if new_life:
                self.last_alive_inventory = None
            self._remember_alive_inventory(inv)

    @_locked
    def invalidate_inventory(self) -> None:
        self.inventory_dirty = True
        self._inventory_generation += 1

    @_locked
    def patch_action(self, result: dict, *, action: str = "") -> None:
        # 动作返回只更新已知字段，不能把整份旧 status 冒充为新鲜状态。
        self._status_generation += 1
        self.bump_action_epoch()
        if isinstance(transition := result.get("dimension_changed"), dict):
            self._observe_dimension(transition.get("to"))
        for key in ("pos", "health", "food"):
            # 规范 §4.3：place.pos 是方块坐标；§4.12 的 dismount.pos 才是玩家坐标。
            if key == "pos" and action == "place":
                continue
            if key in result:
                previous = self.st.get(key)
                self.st = {**self.st, key: copy.deepcopy(result[key])}
                if key == "pos":
                    # 速度属于上一次 /status 的物理 tick，与新动作返回的坐标不能混用。
                    self.st.pop("speed", None)
                    self.st.pop("velocity", None)
                    self._update_support_site()
                    if _move_position(previous) and _move_position(result[key]) and math.dist(previous, result[key]) > 0.05:
                        self._wake_safety()
                elif key == "health" and _move_coordinate(result[key]) and result[key] < (previous if _move_coordinate(previous) else 20):
                    self._wake_safety()
                    if self._in_wall is not None:
                        self._in_wall_damage_at = time.monotonic()

    def refresh_status(
        self, client: Client, max_age_s: Optional[float] = None, *,
        timeout_s: float | None = None, force_network: bool = False,
    ) -> dict:
        """Read status; force_network bypasses both TTL caching and zero-TTL coalescing."""
        ttl = self.config.status_ttl_s if max_age_s is None else max_age_s
        window = min(self.config.status_coalesce_s, _MAX_STATUS_COALESCE_S)
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        # 锁内再次判断，合并主循环与 monitor 的并发补读。
        if not self._status_fetch.acquire(timeout=-1 if timeout_s is None else timeout_s):
            raise TimeoutError("status fetch is already in flight")
        try:
            with self._lock:
                if not force_network:
                    now = time.monotonic()
                    if ttl > 0 and self.st and now - self.status_at <= ttl:
                        return copy.deepcopy(self.st)
                    if max_age_s == 0 and window > 0 and self._can_coalesce_status(client, now, window):
                        card_hit("C-548", "复用 80ms 内无动作的安全落地状态，省去 /status")
                        return copy.deepcopy(self.st)
                generation = self._status_generation
                epoch = self._action_epoch
                self._coalescible_status = None
            if deadline is None:
                result = client.status()
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("no budget left for a fresh status read")
                result = client.status(timeout=remaining)
            received_at = time.monotonic()
            with self._lock:
                if generation == self._status_generation:
                    self.set_status(result)
                    # A read crossing either action boundary or a safety event cannot seed reuse.
                    if (window > 0 and epoch == self._action_epoch and not self._status_mutations
                            and issubclass(type(client), Client)):
                        self._coalescible_status = (client, epoch, received_at)
                # 读取途中有动作完成：丢弃可能过时的快照，下一次补读。
                return copy.deepcopy(self.st)
        except (ApiError, TimeoutError):
            from .skills.world_memo import observe_death_status

            observe_death_status(self, None, dimension="", reset=False, now=time.monotonic())
            raise
        finally:
            self._status_fetch.release()

    def _can_coalesce_status(self, client: Client, now: float, window: float) -> bool:
        stamp = self._coalescible_status
        if (stamp is None or stamp[0] is not client or stamp[1] != self._action_epoch
                or now - min(stamp[2], self.status_at) > window or self._status_mutations):
            return False
        st = self.st
        velocity = st.get("velocity")
        intent = self.safety_intent
        return (
            st.get("ready") is True and st.get("alive") is True and _dry_grounded(st)
            and not (st.get("on_fire") or st.get("dimension_changing") or st.get("busy")
                     or st.get("jumping") or st.get("held_controls") or st.get("speed"))
            and (velocity is None or (isinstance(velocity, (list, tuple)) and not any(velocity)))
            # /events is pull-only (§3.6); an unread page can hide a hurt event.
            and not (self._events_have_more or self._event_fetch.locked() or self._safety_wake.is_set()
                     or self.active_escape_intent or self._in_wall or self.support.get("risk"))
            and (not intent or (isinstance(intent, dict) and intent.get("severity") == "soft"))
            and not self.has_contact_fire(st)
            and client._can_coalesce_status()
        )

    def refresh_inventory(self, client: Client) -> dict:
        with self._inventory_fetch:
            with self._lock:
                if not self.inventory_dirty:
                    return copy.deepcopy(self.inventory)
                generation = self._inventory_generation
            result = client.inventory()
            with self._lock:
                self.set_inventory(result)
                self.inventory_dirty = generation != self._inventory_generation
                return copy.deepcopy(self.inventory)

    @_locked
    def set_risk_context(self, **flags: bool) -> None:
        if set(flags) - set(self.risk_context):
            raise ValueError("未知风险上下文")
        if any(value and not self.risk_context[key] for key, value in flags.items()):
            self._wake_safety()
        self.risk_context.update(flags)

    @_locked
    def get_risk_context(self) -> dict[str, bool]:
        return dict(self.risk_context)

    @_locked
    def get_support(self) -> dict:
        return copy.deepcopy(self.support)

    @_locked
    def set_support(self, evidence: dict) -> None:
        self.support = copy.deepcopy(evidence)

    @_locked
    def _publish_support(self, revision: int, evidence: dict) -> bool:
        # Do not publish a read racing with a block edit or a change of footing.
        if revision != self._support_revision:
            return False
        self.support = evidence
        return True

    @_locked
    def snapshot(self) -> dict:
        return copy.deepcopy(self.st)

    @_locked
    def set_safety_intent(self, hazard: Optional[dict]) -> None:
        self.safety_intent = copy.deepcopy(hazard)

    @_locked
    def set_active_escape(self, intent: Optional[str]) -> None:
        self.active_escape_intent = intent

    @_locked
    def get_active_escape(self) -> Optional[str]:
        return self.active_escape_intent

    @_locked
    def get_in_wall(self) -> InWallHurt | None:
        return self._in_wall if self.st.get("alive", True) else None

    @_locked
    def note_in_wall_attempt(self, hit: InWallHurt) -> None:
        if self._in_wall is hit:
            self._in_wall_attempted = hit

    @_locked
    def in_wall_attempted(self, hit: InWallHurt) -> bool:
        return self._in_wall_attempted is hit

    @_locked
    def in_wall_health_quiet(self, seconds: float) -> bool:
        return time.monotonic() >= self._in_wall_damage_at + seconds

    @_locked
    def permits_in_wall_action(self) -> bool:
        if self._in_wall is None or not self.st.get("alive", True):
            return True
        return (
            self.active_escape_intent == "in_wall"
            or (self.active_escape_intent == "surface" and (self.st.get("in_water") or self.st.get("submerged")))
            or (self.active_escape_intent == "douse" and self.st.get("in_lava"))
        )

    @_locked
    def claim_in_wall_cut(self, hit: InWallHurt) -> bool:
        if self._in_wall is None or self._in_wall.episode != hit.episode or self._in_wall_cut_used:
            return False
        self._in_wall_cut_used = True
        return True

    @_locked
    def recent_dry_footings(self) -> tuple[tuple[int, int, int], ...]:
        """Latest dry treads, relative to suffocation onset or to the current time."""
        before = self._in_wall.observed_at if self._in_wall is not None else time.monotonic()
        cutoff = before - _FOOTING_HISTORY_S
        return tuple(cell for cell, at in reversed(self._dry_footings) if at >= cutoff)

    @_locked
    def clear_in_wall(self, hit: InWallHurt, pos: tuple[float, float, float], *, quiet_hp_s: float = 0) -> bool:
        """A fresh clearance observation cannot consume a newer hurt or a changed stance."""
        if (
            self._in_wall is not hit or self._events_have_more
            or self.events_at < hit.observed_at + _IN_WALL_QUIET_S
            or (quiet_hp_s > 0 and (
                min(self.events_at, self.status_at) < self._in_wall_damage_at + quiet_hp_s
                or not _move_coordinate(self.st.get("health"))
            ))
            or not self.st.get("ready") or not self.st.get("alive", True) or self.st.get("on_ground") is not True
            or any(self.st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle"))
            or tuple(self.st.get("pos") or ()) != pos
        ):
            return False
        self._in_wall = None
        self._in_wall_attempted = None
        self._in_wall_damage_at = -math.inf
        self._in_wall_cut_used = False
        if _is_in_wall(self.last_hurt_info.get("source")):
            self.last_hurt_at = 0.0
            self.last_hurt_info = {}
        if isinstance(self.safety_intent, dict) and self.safety_intent.get("kind") == "in_wall":
            self.safety_intent = None
        return True

    def in_wall_quiet_remaining(self, hit: InWallHurt) -> float:
        return max(0.0, hit.observed_at + _IN_WALL_QUIET_S - time.monotonic())

    @_locked
    def clear_recent_hurt(self) -> None:
        self.last_hurt_at = 0.0
        self.last_hurt_info = {}

    @_locked
    def get_recent_hurt(self, max_age_s: float = 4.0) -> Optional[dict[str, Any]]:
        if self.last_hurt_at <= 0.0 or not self.last_hurt_info:
            return None
        if (time.monotonic() - self.last_hurt_at) > max_age_s:
            return None
        return copy.deepcopy(self.last_hurt_info)

    @_locked
    def confirmed_hurt_entity(
        self, max_age_s: float = _SAFETY_ENTITY_TTL_S, *, require_damage: bool = False,
    ) -> dict | None:
        """§3.6 的真实伤害来源，不使用 likely_attacker 或跨作用域的旧事件。"""
        if require_damage:
            damage = self.last_hurt_info.get("damage")
            if not _move_coordinate(damage) or damage <= 0:
                return None
        if (self._hurt_entity_at > self._entity_evidence_since
                and time.monotonic() - self._hurt_entity_at <= max_age_s):
            return copy.deepcopy(self.last_hurt_info.get("source_entity"))
        return None

    def _clear_fire_contact(self) -> None:
        self._fire_hurt_at = -math.inf
        self._fire_contact_unverified = False
        self._fire_exits_tried.clear()
        if isinstance(self.safety_intent, dict) and self.safety_intent.get("source") == "contact_fire":
            self.safety_intent = None

    @_locked
    def has_contact_fire(self, st: Optional[dict] = None) -> bool:
        st = self.st if st is None else st
        if st.get("alive") is False or st.get("ready") is False:
            return False
        now = time.monotonic()
        if self._fire_contact_unverified or now - self._fire_hurt_at <= _CONTACT_FIRE_HURT_S:
            return True
        dim = self._world_dimension or "overworld"
        return bool(self._fire_cells) and any(
            now < self._fire_cells.get((dim, cell), -math.inf) for cell in fire_contact_cells(st.get("pos"))
        )

    @_locked
    def is_known_fire_cell(self, cell: tuple[int, int, int], dimension: str) -> bool:
        key = (dimension.strip().lower().removeprefix("minecraft:"), cell)
        if time.monotonic() < self._fire_cells.get(key, -math.inf):
            return True
        self._fire_cells.pop(key, None)
        return False

    @_locked
    def note_fire_cell(self, cell: tuple[int, int, int], dimension: str, name: str) -> None:
        if not name:
            return
        key = (dimension.strip().lower().removeprefix("minecraft:"), cell)
        if name not in CONTACT_FIRE_BLOCKS:
            self._fire_cells.pop(key, None)
            return
        now = time.monotonic()
        for old, expiry in tuple(self._fire_cells.items()):
            if now >= expiry:
                del self._fire_cells[old]
        self._fire_cells[key] = now + _FIRE_CELL_TTL_S

    @_locked
    def note_fire_contact(self, scope, pos, names: dict, observed_at: float) -> bool | None:
        """Publish a fresh footprint scan only for the same player position and life."""
        if (scope != self.world_scope() or tuple(self.st.get("pos") or ()) != tuple(pos)
                or self.st.get("ready") is False or self.st.get("alive") is False):
            return None
        for cell, name in names.items():
            self.note_fire_cell(cell, scope[0], name)
        if any(name in CONTACT_FIRE_BLOCKS for name in names.values()):
            self._fire_contact_unverified = True
            return True
        if not names or not all(names.values()):
            return None
        if self._fire_hurt_at <= observed_at:
            self._clear_fire_contact()
        return False

    @_locked
    def claim_fire_exit(self, scope, pos, cell: tuple[int, int, int]) -> bool:
        if (scope != self.world_scope() or tuple(self.st.get("pos") or ()) != tuple(pos)
                or not self.has_contact_fire() or cell in self._fire_exits_tried):
            return False
        self._fire_exits_tried.add(cell)
        return True

    @_locked
    def has_live_sleep_event(self) -> bool:
        return self._sleep_event_scope == (self.world_scope(), self.connection_epoch)

    def drain(self, client: Client, limit: int = 200) -> list[dict]:
        """首次启动先追平历史积压（防数小时前旧 death 误计为实时死亡），运行期每拍读一页防挤占急停额度。"""
        with self._event_fetch:
            return self._drain(client, limit)

    def _drain(self, client: Client, limit: int) -> list[dict]:
        with self._lock:
            booting = not self._events_booted
            last_seq = self.last_seq
            scope = (self.world_scope(), self.connection_epoch)
        if not booting:
            result = client.events(since=last_seq, limit=limit)
            events = self._consume_events(result, observed_scope=scope)
            if issubclass(type(client), Client) and scope != (self.world_scope(), self.connection_epoch):
                client.invalidate_block_cache()
            return events

        combined: list[dict] = []
        still_more = False
        for _ in range(20):
            r = client.events(since=last_seq, limit=limit)
            evs = r.get("events") or []
            last_seq = r.get("last_seq", last_seq)
            combined.extend(evs)
            still_more = bool(r.get("has_more"))
            if not still_more or not evs:
                break
        return self._consume_events(
            {"events": combined, "last_seq": last_seq, "has_more": still_more}
        )

    @_locked
    def _consume_events(
        self, result: dict, *, observed_scope: tuple[tuple[str, int, int], int] | None = None,
    ) -> list[dict]:
        was_booted = self._events_booted
        out = result.get("events") or []
        previous_seq = self.last_seq
        self.last_seq = result.get("last_seq", self.last_seq)
        self.events.extend(out)
        self._events_have_more = bool(result.get("has_more"))
        if not self._events_have_more:
            self._events_booted = True
        self.events_at = time.monotonic()

        if out:
            now_mono = time.monotonic()
            now_wall = time.time()
            # 首批事件用同批最大服务端时间戳做相对年龄参照，彻底消除客户端时钟偏差
            ref_t_ms = max(
                (int(e["t"]) for e in out if isinstance(e.get("t"), (int, float))),
                default=None,
            )
            for ev in out:
                etype = ev.get("type")
                seq = ev.get("seq") if isinstance(ev.get("seq"), int) else None
                raw_t = ev.get("t")
                ev_t_ms = int(raw_t) if isinstance(raw_t, (int, float)) else None
                if etype in ("wake", "spawn"):
                    self._sleep_event_scope = None
                elif (etype == "sleep" and seq is not None and seq > previous_seq
                      and observed_scope == (self.world_scope(), self.connection_epoch)):
                    self._sleep_event_scope = observed_scope
                if etype == "pickup":
                    self.invalidate_inventory()
                if etype == "death":
                    self.invalidate_inventory()
                    self.last_hurt_at = 0.0
                    self.last_hurt_info = {}
                    self._clear_fire_contact()
                    self._reset_in_wall()
                    self.safety_intent = None
                    if was_booted:
                        self._record_death(mono_ts=now_mono, server_t_ms=ev_t_ms, seq=seq)
                    elif ev_t_ms is not None and ref_t_ms is not None:
                        age_s = max(0.0, (ref_t_ms - ev_t_ms) / 1000.0)
                        if age_s <= 300.0:
                            self._record_death(mono_ts=now_mono - age_s, server_t_ms=ev_t_ms, seq=seq, live=False)
                        else:
                            if seq is not None:
                                self._seen_death_seqs.add(seq)
                            self._seen_death_t_ms.add(ev_t_ms)
                    else:
                        self._record_death(mono_ts=now_mono, server_t_ms=ev_t_ms, seq=seq, live=False)
                elif etype == "spawn":
                    self.bump_action_epoch()
                    self.last_hurt_at = 0.0
                    self._entity_evidence_since = now_mono
                    self.last_hurt_info = {}
                    self._clear_fire_contact()
                    self._reset_in_wall()
                    if was_booted:
                        self._invalidate_support()
                        self._wake_safety()
                    self.safety_intent = None
                elif etype in ("kicked", "disconnected"):
                    self.connection_epoch += 1
                    self._night_water_escape = None
                    self.bump_action_epoch()
                    self._entity_evidence_since = now_mono
                    self._reset_in_wall()
                elif etype == "hurt" and was_booted:
                    self.bump_action_epoch()
                    if (self._in_wall is not None and seq is not None and seq > previous_seq
                            and observed_scope == (self.world_scope(), self.connection_epoch)):
                        self._in_wall_damage_at = now_mono
                    self.last_hurt_at = now_mono
                    self.last_hurt_seq = seq
                    if _move_coordinate(ev.get("damage")) and ev["damage"] > 0:
                        self.damage_epoch += 1
                        self._flee_threat_holds.clear()
                    self._wake_safety()
                    self.last_hurt_info = {
                        "source": ev.get("source"),
                        "source_entity": copy.deepcopy(ev.get("source_entity")),
                        "likely_attacker": copy.deepcopy(ev.get("likely_attacker")),
                        "damage": ev.get("damage"),
                        "health": ev.get("health"),
                    }
                    self._hurt_entity_at = -math.inf
                    if (
                        isinstance(ev.get("source_entity"), dict)
                        and observed_scope == (self.world_scope(), self.connection_epoch)
                        and seq is not None and seq > previous_seq
                    ):
                        age = 0.0 if ev_t_ms is None else max(
                            0.0, now_wall - ev_t_ms / 1000, (ref_t_ms - ev_t_ms) / 1000,
                        )
                        self._hurt_entity_at = now_mono - age
                    if str(ev.get("source") or "").removeprefix("minecraft:").lower() == "in_fire":
                        death_t = (self.st.get("last_death") or {}).get("t")
                        age = 0.0 if ev_t_ms is None else max(
                            0.0, now_wall - ev_t_ms / 1000.0, ((ref_t_ms or ev_t_ms) - ev_t_ms) / 1000.0,
                        )
                        if age <= _CONTACT_FIRE_HURT_S and not (
                            isinstance(death_t, (int, float)) and ev_t_ms is not None and ev_t_ms <= death_t
                        ):
                            self._fire_hurt_at = max(self._fire_hurt_at, now_mono - age)
                    if (
                        _is_in_wall(ev.get("source")) and self.st.get("ready") and self.st.get("alive", True)
                        and observed_scope == (self.world_scope(), self.connection_epoch)
                        and seq is not None and seq > previous_seq
                        and (ev_t_ms is None or ref_t_ms - ev_t_ms <= 4000)
                    ):
                        prior = self._in_wall
                        if prior is None:
                            self._in_wall_episode += 1
                            card_hit("C-195", "新鲜 in_wall 受伤锁存为独立物理险情")
                            card_hit("C-202", "同会话首个窒息事件抢占普通动作")
                        first_seq = prior.first_seq if prior is not None else seq
                        self._in_wall = InWallHurt(seq, first_seq, now_mono, self._in_wall_episode)
                        self._in_wall_damage_at = now_mono
                elif etype in ("vehicle", "server_confirmed"):
                    self.bump_action_epoch()
                elif etype == "death_loop":
                    self.safe_mode_until = max(self.safe_mode_until, now_mono + self.SAFE_COOLDOWN_S)
        return out

    # ---- 便捷读
    @property
    def pos(self) -> list[float]:
        return self.st.get("pos") or [0, 0, 0]

    @property
    def hp(self) -> float:
        return float(self.st.get("health", 20))

    @property
    def ready(self) -> bool:
        return bool(self.st.get("ready"))

    @property
    def in_safe_mode(self) -> bool:
        return time.monotonic() < self.safe_mode_until

    @property
    def safe_mode_remaining(self) -> float:
        return max(0.0, self.safe_mode_until - time.monotonic())

    @_locked
    def count(self, item: str) -> int:
        inv = self.inventory or {}
        total = 0
        seen_slots: set[int] = set()
        for it in (inv.get("items") or []):
            if not isinstance(it, dict):
                continue
            slot = it.get("slot")
            if isinstance(slot, int):
                seen_slots.add(slot)
            if it.get("name") == item:
                total += int(it.get("count", 0))
        # 穿在身上的护甲与副手盾牌不一定出现在 items 列表，按 slot 去重合并统计
        armor = inv.get("armor") or {}
        extra_slots = list(armor.values()) if isinstance(armor, dict) else []
        extra_slots.append(inv.get("offhand"))
        for eq in extra_slots:
            if not isinstance(eq, dict) or eq.get("name") != item:
                continue
            slot = eq.get("slot")
            if isinstance(slot, int) and slot in seen_slots:
                continue
            if isinstance(slot, int):
                seen_slots.add(slot)
            total += int(eq.get("count", 1))
        return total

    @_locked
    def deaths_in(self, window_s: float = 60) -> int:
        now = time.monotonic()
        return sum(1 for t in self.deaths if 0 <= now - t <= window_s)

    @_locked
    def set_sealed_shelter(self, info: Optional[dict[str, Any]]) -> None:
        """登记/清除当前已封顶封闭避难坑状态（用于屏蔽洞外怪引起的误逃生）。"""
        self.sealed_shelter = copy.deepcopy(info) if isinstance(info, dict) else None

    @_locked
    def get_sealed_shelter(self) -> Optional[dict[str, Any]]:
        return copy.deepcopy(self.sealed_shelter) if isinstance(self.sealed_shelter, dict) else None

    @_locked
    def is_in_sealed_shelter(self) -> bool:
        """确认角色当前仍安全位于已封口避难洞内且未受伤害/物理致命险情。"""
        info = self.sealed_shelter
        if not isinstance(info, dict) or info.get("opening"):
            return False
        st = self.st or {}
        if not st.get("alive", True):
            return False
        if st.get("in_water") or st.get("in_lava") or st.get("submerged") or st.get("on_fire"):
            return False
        s_dim = str(info.get("dim") or "overworld").removeprefix("minecraft:").strip().lower()
        cur_dim = str(st.get("dimension") or "overworld").removeprefix("minecraft:").strip().lower()
        if s_dim and cur_dim and s_dim != cur_dim:
            return False
        if info.get("kind") == "mine":
            cur_pos = st.get("pos")
            return (
                not any(info.get(flag) for flag in ("building", "pending_cut", "retreat", "refuge_only"))
                and info.get("scope") == self.world_scope()
                and _move_position(cur_pos)
                and tuple(map(math.floor, cur_pos)) in info.get("mine_cells", ())
                and not (0.0 < self.last_hurt_at and time.monotonic() - self.last_hurt_at <= 4.0)
            )
        s_pos = info.get("pos")
        cur_pos = st.get("pos")
        if (
            isinstance(s_pos, (list, tuple)) and len(s_pos) >= 3
            and isinstance(cur_pos, (list, tuple)) and len(cur_pos) >= 3
        ):
            try:
                if info.get("departed_for_mine") and any(
                    math.floor(float(a)) != math.floor(float(b)) for a, b in zip(s_pos[:3], cur_pos[:3])
                ):
                    return False
                if math.dist(
                    (float(s_pos[0]), float(s_pos[1]), float(s_pos[2])),
                    (float(cur_pos[0]), float(cur_pos[1]), float(cur_pos[2])),
                ) > 2.2:
                    return False
            except (TypeError, ValueError):
                return False
        entered_at = float(info.get("entered_at") or 0.0)
        now = time.monotonic()
        if self.last_hurt_at > 0.0 and self.last_hurt_at >= entered_at + 0.5 and (now - self.last_hurt_at) <= 4.0:
            return False
        return True

    @_locked
    def last_hurt_source(self) -> Optional[str]:
        for event in reversed(self.events):
            if not isinstance(event, dict):
                continue
            if event.get("type") in ("spawn", "death"):
                break
            if event.get("type") == "hurt":
                source = event.get("source")
                return source if isinstance(source, str) and source else None
        return None

    def summary(self) -> str:
        st = self.st
        return (
            f"pos={st.get('pos')} hp={st.get('health')} food={st.get('food')} "
            f"dim={st.get('dimension')} held={(st.get('held') or {}).get('name')} "
            f"nearest_hostile={st.get('nearest_hostile')}"
        )

    @_locked
    def is_totem_trigger_armed(self) -> bool:
        """返回受控图腾触发守卫是否处于已布防、未失效且未超时状态。"""
        guard = self._totem_guard
        if not (isinstance(guard, dict) and guard.get("active") and not guard.get("consumed")):
            return False
        expires_at = guard.get("expires_at")
        if isinstance(expires_at, (int, float)) and time.monotonic() > expires_at:
            return False
        return True

    @_locked
    def consume_totem_trigger_suppression(self) -> bool:
        """锁内二次核验条件并在受控坠落窗口内支持多拍抑制（直到落地/消耗/超时/撤防）。"""
        guard = self._totem_guard
        if not (isinstance(guard, dict) and guard.get("active") and not guard.get("consumed")):
            return False
        expires_at = guard.get("expires_at")
        if isinstance(expires_at, (int, float)) and time.monotonic() > expires_at:
            guard["active"] = False
            return False
        st = self.st or {}
        inv = self.inventory or {}
        if self.in_safe_mode or st.get("in_lava") or st.get("submerged") or not st.get("alive", True):
            return False
        if st.get("on_ground") is False:
            guard["saw_airborne"] = True
        if guard.get("saw_airborne") and st.get("on_ground") is True:
            guard["consumed"] = True
            guard["active"] = False
            return False
        if not _has_offhand_totem(inv, st):
            guard["consumed"] = True
            guard["active"] = False
            return False
        if guard.get("allow_armored"):
            armor_ok, _, _, _, _ = assess_totem_armor(inv, st)
            if not armor_ok:
                return False
        elif not _is_armor_stripped(inv, st):
            return False
        guard["suppression_count"] = int(guard.get("suppression_count", 0)) + 1
        return True

    def controlled_totem_trigger(
        self,
        client: Any,
        *,
        drop_height: int = 25,
        landing_col: Any = None,
        min_drop: int = 23,
        max_duration_s: float = 3.5,
        allow_armored: bool = False,
    ):
        """受控图腾触发（Postmortal）坠落全过程安全抑制上下文管理器。"""
        return controlled_totem_trigger(
            self,
            client,
            drop_height=drop_height,
            landing_col=landing_col,
            min_drop=min_drop,
            max_duration_s=max_duration_s,
            allow_armored=allow_armored,
        )


# ---------------------------------------------------------------- 受控图腾触发守卫
_TOTEM_UNSAFE_LANDING_BLOCKS: frozenset[str] = frozenset({
    "lava", "flowing_lava", "water", "flowing_water", "bubble_column",
    "fire", "soul_fire", "powder_snow", "magma_block", "cobweb",
    "slime_block", "hay_block", "sweet_berry_bush", "honey_block",
})
_TOTEM_PASSABLE_BLOCKS: frozenset[str] = frozenset({
    "short_grass", "tall_grass", "fern", "large_fern",
    "short_dry_grass", "tall_dry_grass", "dead_bush",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet",
    "oxeye_daisy", "cornflower", "lily_of_the_valley",
})
_TOTEM_AIR_BLOCKS: frozenset[str] = frozenset({"air", "cave_air", "void_air"})
_TOTEM_ARMOR_SLOTS: tuple[str, ...] = ("head", "chest", "legs", "feet")


def _is_unsafe_totem_landing_block(bname: str) -> bool:
    return bname in _TOTEM_UNSAFE_LANDING_BLOCKS or bname == "bed" or bname.endswith("_bed")


def _is_totem_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    name = str(item.get("name", "")).removeprefix("minecraft:")
    if name != "totem_of_undying":
        return False
    raw_count = item.get("count", 1)
    if raw_count is None or isinstance(raw_count, bool):
        return False
    try:
        return int(raw_count) >= 1
    except (TypeError, ValueError):
        return False


def _has_offhand_totem(inv: Any, st: Any) -> bool:
    inv_off = inv.get("offhand") if isinstance(inv, dict) else None
    st_off = st.get("offhand") if isinstance(st, dict) else None
    if isinstance(inv_off, dict) and inv_off and not _is_totem_item(inv_off):
        return False
    if isinstance(st_off, dict) and st_off and not _is_totem_item(st_off):
        return False
    return _is_totem_item(inv_off) or _is_totem_item(st_off)


def _is_armor_stripped(inv: Any, st: Any) -> bool:
    armor = inv.get("armor") if isinstance(inv, dict) else None
    if isinstance(armor, dict):
        for slot in (*_TOTEM_ARMOR_SLOTS, "torso"):
            piece = armor.get(slot)
            if isinstance(piece, dict):
                if piece and (piece.get("name") or int(piece.get("count", 0) or 0) > 0):
                    return False
            elif piece:
                return False
    elif armor:
        return False
    raw_ap = st.get("armor_points", 0) if isinstance(st, dict) else 0
    if isinstance(raw_ap, bool):
        return False
    try:
        return float(raw_ap or 0) == 0.0
    except (TypeError, ValueError):
        return False


def _iter_piece_enchants(piece: dict[str, Any]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    sources: list[Any] = [piece]
    for key in ("components", "nbt", "metadata", "meta"):
        sub = piece.get(key)
        if isinstance(sub, dict):
            sources.append(sub)
    for src in sources:
        ench = src.get("enchantments")
        if isinstance(ench, dict):
            for k, v in ench.items():
                if isinstance(v, int) and not isinstance(v, bool):
                    out.append((str(k).removeprefix("minecraft:").strip().lower(), v))
        elif isinstance(ench, (list, tuple)):
            for row in ench:
                if not isinstance(row, dict):
                    continue
                ename = str(row.get("name") or row.get("id") or "").removeprefix("minecraft:").strip().lower()
                lvl = row.get("level") if row.get("level") is not None else row.get("lvl", 1)
                if ename and isinstance(lvl, int) and not isinstance(lvl, bool):
                    out.append((ename, lvl))
    return out


def assess_totem_armor(inv: Any, st: Any) -> tuple[bool, str, int, int, bool]:
    """评估当前护甲附魔与减伤情况：返回 (可否执行, 拒绝原因, 所需坠落高度, min_drop, 是否带甲)。"""
    armor = inv.get("armor") if isinstance(inv, dict) else None
    occupied = 0
    prot_epf = 0
    seen_slots: set[str] = set()
    if isinstance(armor, dict):
        for slot in (*_TOTEM_ARMOR_SLOTS, "torso"):
            norm_slot = "chest" if slot == "torso" else slot
            if norm_slot in seen_slots:
                continue
            piece = armor.get(slot)
            if not isinstance(piece, dict) or not piece:
                continue
            if not (piece.get("name") or int(piece.get("count", 0) or 0) > 0):
                continue
            seen_slots.add(norm_slot)
            occupied += 1
            for ename, lvl in _iter_piece_enchants(piece):
                if ename == "feather_falling" and lvl >= 1:
                    return (
                        False,
                        "totem_feather_falling_armor_cannot_unequip: 穿戴摔落保护靴子且无脱甲接口，禁止受控坠落",
                        0,
                        0,
                        False,
                    )
                if ename == "protection" and lvl >= 1:
                    prot_epf += lvl

    raw_ap = st.get("armor_points", 0) if isinstance(st, dict) else 0
    if isinstance(raw_ap, bool):
        return False, "护甲值 armor_points 格式无效，禁止受控坠落", 0, 0, False
    try:
        armor_points = float(raw_ap or 0)
    except (TypeError, ValueError):
        return False, "护甲值 armor_points 解析失败，禁止受控坠落", 0, 0, False

    if occupied == 0 and armor_points == 0.0:
        return True, "ok", 25, 23, False

    if prot_epf >= 12:
        return (
            False,
            f"totem_high_protection_armor_cannot_unequip: 护甲保护总等级过高(prot_epf={prot_epf})且无脱甲接口，禁止受控坠落",
            0,
            0,
            False,
        )

    reduction = min(0.80, 0.04 * prot_epf)
    needed_height = math.ceil(3.0 + 24.0 / (1.0 - reduction))
    needed_height = max(needed_height, 28) if prot_epf == 0 else max(needed_height + 2, 30)
    return True, "ok_armored", needed_height, needed_height - 2, True


def validate_controlled_totem_conditions(
    state: State,
    client: Any,
    *,
    drop_height: int = 25,
    landing_col: Any = None,
    min_drop: int = 23,
    allow_armored: bool = False,
) -> tuple[bool, str, Optional[dict[str, Any]]]:
    """严格校验受控图腾触发（Postmortal）的全部安全前置条件与落点列连续净空。"""
    if isinstance(drop_height, bool) or not isinstance(drop_height, int) or drop_height < 1:
        return False, "drop_height 必须为正整数", None
    if isinstance(min_drop, bool) or not isinstance(min_drop, int) or min_drop < 1:
        return False, "min_drop 必须为正整数", None

    with state._lock:
        st = state.snapshot()
        inv = copy.deepcopy(state.inventory)
        inv_dirty = bool(state.inventory_dirty)
        in_safe_mode = state.in_safe_mode

    # (a) 存活 & 就绪 & 不在 safe_mode & 不在岩浆/水/溺水/着火中
    if not isinstance(st, dict) or not st:
        return False, "缺少 /status 状态快照，无法校验受控图腾触发条件", None
    if not st.get("alive", True):
        return False, "角色当前未存活，禁止受控图腾触发", None
    if not st.get("ready"):
        return False, "角色当前未就绪(ready=False)，禁止受控图腾触发", None
    if in_safe_mode:
        return False, "当前处于死亡循环避险冷却(safe_mode)，禁止受控图腾触发", None
    if st.get("in_lava"):
        return False, "角色当前处于岩浆中，禁止受控图腾触发", None
    if st.get("in_water") or st.get("submerged"):
        return False, "角色当前处于水中/溺水状态，禁止受控图腾触发", None
    if st.get("on_fire"):
        return False, "角色当前处于着火状态，禁止受控图腾触发", None

    # (b) 背包快照新鲜且副手确认持有 totem_of_undying
    if inv_dirty:
        return False, "背包快照未刷新(inventory_dirty=True)，无法确认副手图腾与护甲状态", None
    if not _has_offhand_totem(inv, st):
        return False, "副手未确认持有不死图腾(totem_of_undying)", None

    # (c) 无护甲或满足无摔落保护/低减伤且抬高落差要求
    if allow_armored:
        armor_ok, armor_reason, req_height, req_min_drop, _ = assess_totem_armor(inv, st)
        if not armor_ok:
            return False, armor_reason, None
        if drop_height < req_height or min_drop < req_min_drop:
            return False, f"穿戴护甲时坠落高度不足（需 drop_height>={req_height}, min_drop>={req_min_drop}）", None
    elif not _is_armor_stripped(inv, st):
        return False, "角色仍穿戴护甲或 armor_points 不为 0，必须先脱甲或按护甲减伤抬高落差再触发图腾", None

    # (d) 落点列向下连续至少 min_drop 格空气/非致命阻挡后落到安全实心方块
    pos = st.get("pos")
    if (
        not isinstance(pos, (list, tuple))
        or len(pos) < 3
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in pos[:3]
        )
    ):
        return False, "缺少有效玩家坐标 pos，无法校验安全落点", None

    get_block = getattr(client, "get_block", None)
    if not callable(get_block):
        return False, "缺少 client.get_block，无法校验安全落点", None

    fx, fy, fz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
    if landing_col is not None:
        if (
            not isinstance(landing_col, (list, tuple))
            or len(landing_col) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in landing_col)
        ):
            return False, "landing_col 必须为有效的 (x, z) 坐标", None
        lx, lz = math.floor(landing_col[0]), math.floor(landing_col[1])
    else:
        lx, lz = fx, fz

    supports_use_cache = _accepts_keyword(get_block, "use_cache")

    def _read_bname(probe: list[int]) -> str:
        blk = get_block(probe, use_cache=False) if supports_use_cache else get_block(probe)
        raw = blk.get("name") if isinstance(blk, dict) else None
        return str(raw).removeprefix("minecraft:") if isinstance(raw, str) else ""

    if (lx, lz) != (fx, fz):
        for head_dy in (0, 1):
            try:
                head_name = _read_bname([lx, fy + head_dy, lz])
            except ApiError as e:
                return False, f"查询落点列起步空间失败 ({e.code}): {e.message}", None
            if head_name and head_name not in _TOTEM_AIR_BLOCKS and head_name not in _TOTEM_PASSABLE_BLOCKS:
                return False, f"落点列 ({lx}, {lz}) 起步空间受阻 ({head_name})", None

    max_probe = max(drop_height, min_drop) + 2
    for dy in range(1, max_probe + 1):
        probe_pos = [lx, fy - dy, lz]
        try:
            bname = _read_bname(probe_pos)
        except ApiError as e:
            return False, f"查询落点列方块失败 ({e.code}): {e.message}", None
        if not bname or bname in _TOTEM_AIR_BLOCKS or bname in _TOTEM_PASSABLE_BLOCKS:
            continue
        if _is_unsafe_totem_landing_block(bname):
            return False, f"落点列 ({lx}, {lz}) 存在岩浆/水/缓冲/床等危险方块 ({bname})", None
        drop_blocks = dy - 1
        if drop_blocks < min_drop:
            return False, f"落点列 ({lx}, {lz}) 坠落高度不足（仅 {drop_blocks} 格 < {min_drop} 格即遇 {bname}）", None
        return True, "ok", {
            "landing_pos": probe_pos,
            "landing_block": bname,
            "drop_blocks": drop_blocks,
            "landing_col": [lx, lz],
        }

    return False, f"落点列 ({lx}, {lz}) 下方 {max(drop_height, min_drop)} 格内无实心安全落点（疑似虚空）", None


@contextlib.contextmanager
def controlled_totem_trigger(
    state: State,
    client: Any,
    *,
    drop_height: int = 25,
    landing_col: Any = None,
    min_drop: int = 23,
    max_duration_s: float = 3.5,
    allow_armored: bool = False,
):
    """受控图腾触发守卫：严格核验前置条件后在持续窗口内布防，退出必恢复。"""
    if isinstance(max_duration_s, bool) or not isinstance(max_duration_s, (int, float)) or not math.isfinite(max_duration_s) or max_duration_s <= 0:
        raise Replan("受控图腾触发守卫拒绝放行: max_duration_s 必须为正有限数")
    ok, reason, meta = validate_controlled_totem_conditions(
        state,
        client,
        drop_height=drop_height,
        landing_col=landing_col,
        min_drop=min_drop,
        allow_armored=allow_armored,
    )
    if not ok:
        raise Replan(f"受控图腾触发守卫拒绝放行: {reason}")
    now = time.monotonic()
    guard: dict[str, Any] = {
        "active": True,
        "consumed": False,
        "allow_armored": bool(allow_armored),
        "saw_airborne": False,
        "suppression_count": 0,
        "max_duration_s": float(max_duration_s),
        **(meta or {}),
        "armed_at": now,
        "expires_at": now + float(max_duration_s),
    }
    with state._lock:
        state._totem_guard = guard
    try:
        yield meta
    finally:
        with state._lock:
            state._totem_guard = None


# ---------------------------------------------------------------- 安全闸
_EDIBLE_FOODS: frozenset[str] = frozenset({
    "cooked_beef", "cooked_porkchop", "cooked_mutton", "cooked_chicken", "cooked_cod",
    "cooked_salmon", "cooked_rabbit", "bread", "baked_potato", "golden_carrot",
    "golden_apple", "enchanted_golden_apple", "pumpkin_pie", "apple", "carrot",
    "melon_slice", "sweet_berries", "glow_berries", "beef", "porkchop", "mutton",
    "chicken", "rabbit", "potato", "beetroot", "dried_kelp", "cookie",
    "mushroom_stew", "beetroot_soup", "rabbit_stew",
})


def _has_edible_food(s: State) -> bool:
    return any(s.count(food) >= 1 for food in _EDIBLE_FOODS)


_ARMOR_SLOTS: frozenset[str] = frozenset({
    "head", "chest", "torso", "legs", "feet",
    "helmet", "chestplate", "leggings", "boots",
})


def _is_equipped_armor_piece(piece: Any) -> bool:
    """判断单个槽位条目是否为有效已穿戴护甲件。"""
    if isinstance(piece, str):
        name = piece.removeprefix("minecraft:").strip().lower()
        return bool(name) and name not in ("air", "none")
    if isinstance(piece, dict):
        name = str(piece.get("name") or "").removeprefix("minecraft:").strip().lower()
        if not name or name in ("air", "none"):
            return False
        raw_count = piece.get("count", 1)
        if raw_count is None:
            return True
        if isinstance(raw_count, bool) or not isinstance(raw_count, (int, float)) or not math.isfinite(raw_count):
            return False
        return float(raw_count) > 0
    return False


def _has_armor_in_container(container: Any, *, filter_slots: bool = False, allow_numeric: bool = False) -> bool:
    if allow_numeric and isinstance(container, (int, float)) and not isinstance(container, bool):
        return math.isfinite(container) and float(container) > 0
    if isinstance(container, dict):
        for slot, piece in container.items():
            if filter_slots and str(slot).strip().lower() not in _ARMOR_SLOTS:
                continue
            if _is_equipped_armor_piece(piece):
                return True
        return False
    if isinstance(container, (list, tuple)) and not filter_slots:
        return any(_is_equipped_armor_piece(piece) for piece in container)
    return False


def has_equipped_armor(state: State) -> bool:
    """判断角色当前是否穿戴了任意部位护甲（背包未穿戴不计入）。"""
    st = state.snapshot() if hasattr(state, "snapshot") else (getattr(state, "st", None) or {})
    if not isinstance(st, dict):
        st = {}
    inv = getattr(state, "inventory", None) or {}
    if not isinstance(inv, dict):
        inv = {}

    armor_points = st.get("armor_points")
    if (
        isinstance(armor_points, (int, float))
        and not isinstance(armor_points, bool)
        and math.isfinite(armor_points)
        and armor_points > 0
    ):
        return True
    if _has_armor_in_container(st.get("armor"), allow_numeric=True):
        return True
    if _has_armor_in_container(st.get("equipment"), filter_slots=True):
        return True
    if _has_armor_in_container(inv.get("armor"), allow_numeric=False):
        return True
    if _has_armor_in_container(inv.get("equipment"), filter_slots=True):
        return True
    return False


def effective_hostile_flee_dist(state: State, hostile_name: str = "") -> float:
    """无甲或低血量时扩大非苦力怕敌怪预警逃跑半径（骷髅 10m、其余 9m）。"""
    cfg = getattr(state, "config", None)
    raw_base = getattr(cfg, "hostile_flee_dist", 6.0)
    base = (
        float(raw_base)
        if isinstance(raw_base, (int, float)) and not isinstance(raw_base, bool) and math.isfinite(raw_base) and raw_base > 0
        else 6.0
    )
    raw_hp_risk = getattr(cfg, "hp_risk", 14.0)
    hp_risk = (
        float(raw_hp_risk)
        if isinstance(raw_hp_risk, (int, float)) and not isinstance(raw_hp_risk, bool) and math.isfinite(raw_hp_risk) and raw_hp_risk > 0
        else 14.0
    )

    st = state.snapshot() if hasattr(state, "snapshot") else (getattr(state, "st", None) or {})
    if not isinstance(st, dict):
        st = {}
    raw_hp = st.get("health", 20)
    if isinstance(raw_hp, (int, float)) and not isinstance(raw_hp, bool) and math.isfinite(raw_hp):
        hp = float(raw_hp)
    else:
        hp = 20.0

    if (not has_equipped_armor(state)) or hp < hp_risk:
        norm = str(hostile_name or "").removeprefix("minecraft:").strip().lower()
        ranged_names = ("skeleton", "stray", "bogged", "pillager", "parched")
        hp_crit = float(getattr(cfg, "hp_crit", 6.0) or 6.0)
        if not has_equipped_armor(state) and hp <= hp_crit and norm in ranged_names:
            return max(base, 14.0)
        if norm in ranged_names:
            return max(base, 10.0)
        return max(base, 9.0)
    return base


def _creeper_urgent_distance(s: State, st: dict, config: RuntimeConfig) -> float:
    base = float(config.creeper_urgent_dist)
    pos = st.get("pos")
    if _move_position(pos) and pos[1] < 56.0 and not has_equipped_armor(s):
        offhand = st.get("offhand")
        if (not isinstance(offhand, dict) or _mob_name(offhand) != "shield") and s.count("shield") < 1:
            # 困难模式地下无甲无盾时，贴爆可满血秒杀。
            return max(base, 7.5)
    return base


def _mob_name(entity: Mapping) -> str:
    return str(entity.get("name") or "").strip().lower().removeprefix("minecraft:")


# §3.5 doesn't expose mob equipment: drowned and piglins can carry ranged weapons.
_GROUND_MELEE_MOBS = frozenset({
    "creeper", "zombie", "husk", "zombie_villager", "vindicator", "piglin_brute", "zombified_piglin",
})
_MELEE_VERTICAL_GAP = 3.0
_MINE_LANDING_CREEPER_GAP = 5.0
_MELEE_SCAN_AGE_S = 0.75
_STILL_LOWER_MELEE_SCAN_AGE_S = 1.5
_STILL_LOWER_MELEE_GAP = 3.5
_MELEE_OBSERVATION_RADIUS = 14


def _same_hostile(left: Mapping, right: Mapping) -> bool:
    return (type(left.get("id")) is int and type(right.get("id")) is int and left["id"] == right["id"]
            and _mob_name(left) == _mob_name(right))


def _dry_grounded(st: dict) -> bool:
    return (st.get("on_ground") is True and not st.get("in_water") and not st.get("submerged")
            and not st.get("in_lava") and not st.get("in_vehicle"))


def lower_melee_out_of_reach(
    state: State, st: dict, mob: Mapping, *, max_hurt_age_s: float = _SAFETY_ENTITY_TTL_S,
) -> bool:
    """Do not treat a ground-only mob as an immediate threat from its current level."""
    if _mob_name(mob) not in _GROUND_MELEE_MOBS or not _dry_grounded(st):
        return False
    pos, mob_pos = st.get("pos"), mob.get("pos")
    if not (_move_position(pos) and _move_position(mob_pos) and pos[1] - mob_pos[1] >= _MELEE_VERTICAL_GAP):
        return False
    confirmed_hurt = getattr(state, "confirmed_hurt_entity", None)
    attacker = confirmed_hurt(max_hurt_age_s) if callable(confirmed_hurt) else None
    return not (attacker and _same_hostile(mob, attacker))


def needs_lower_melee_observation(st: dict, *, landing_y: int | None = None) -> bool:
    """§3.1 nearest_hostile normally lacks the §3.5 position needed for this decision."""
    raw = st.get("nearest_hostile")
    if not isinstance(raw, dict) or _mob_name(raw) not in _GROUND_MELEE_MOBS:
        return False
    if not (_dry_grounded(st) or (landing_y is not None and _mob_name(raw) == "creeper")):
        return False
    dist = raw.get("dist")
    return (_move_coordinate(dist) and _MELEE_VERTICAL_GAP <= dist <= _MELEE_OBSERVATION_RADIUS
            and not _move_position(raw.get("pos")) and type(raw.get("id")) is int
            and _move_position(st.get("pos")))


def _current_melee_scan(s: State, st: dict, dist: float) -> EntityObservation | None:
    now = time.monotonic()
    pos = st["pos"]
    with s._lock:
        scans = s.recent_entity_observations(after=max(
            s._entity_evidence_since, now - _STILL_LOWER_MELEE_SCAN_AGE_S,
        ))
        hurt_at = s.last_hurt_at
    scan = max(
        (scan for scan in scans if (not scan.types or "hostile" in scan.types)
         and scan.radius >= dist and math.dist(pos, scan.origin) <= 0.5),
        key=lambda scan: scan.observed_at, default=None,
    )
    if scan is None or now - scan.observed_at < _MELEE_SCAN_AGE_S:
        return scan
    # The extra lifetime is only evidence for the same lower mob from the same footing.
    velocity = st.get("velocity")
    if (tuple(pos) != scan.origin or hurt_at > scan.observed_at or st.get("held_controls")
            or st.get("jumping") or st.get("speed") not in (0, None)
            or (velocity is not None and (not _move_position(velocity) or any(velocity)))):
        return None
    nearest = st["nearest_hostile"]
    nearest_dist = nearest.get("dist")
    if not _move_coordinate(nearest_dist) or nearest_dist < _STILL_LOWER_MELEE_GAP:
        return None
    for row in scan.rows:
        if _same_hostile(nearest, row):
            if (pos[1] - row["pos"][1] >= _STILL_LOWER_MELEE_GAP
                    and nearest_dist > round(math.dist(pos, row["pos"]) - 1.0, 1)
                    and lower_melee_out_of_reach(s, st, row)):
                return scan
            break
    return None


_SAFETY_NEUTRAL_MOBS = frozenset({
    "enderman", "zombified_piglin", "piglin", "wolf", "bee", "iron_golem", "llama",
    "trader_llama", "polar_bear", "goat", "panda", "dolphin",
})


def _potentially_neutral(name: str, st: dict, cfg: RuntimeConfig) -> bool:
    if name != "spider":
        return name in _SAFETY_NEUTRAL_MOBS
    day = st.get("is_day")
    tod = st.get("time_of_day")
    if not isinstance(day, bool) and _move_coordinate(tod):
        day = not (cfg.night_start <= tod % 24000 < cfg.night_end)
    return day is not False


def confirmed_safety_attacker(state: State) -> dict | None:
    return state.confirmed_hurt_entity(max_age_s=10.0, require_damage=True)


def safety_hostile_rows(state: State, st: dict, client, radius: float) -> tuple[dict, ...]:
    """Reuse a fresh §3.5 scan from this stance, or fill the gap left by coordinate-free /status."""
    pos = st.get("pos")
    if not _move_position(pos):
        return ()
    now = time.monotonic()
    scans = state.recent_entity_observations(after=max(state._entity_evidence_since, now - _MELEE_SCAN_AGE_S))
    for scan in scans:
        if (not scan.types or "hostile" in scan.types) and scan.radius >= radius and math.dist(pos, scan.origin) <= 0.5:
            return scan.rows
    observe = getattr(client, "get_entities", None)
    if not callable(observe):
        return ()
    scope = state.world_scope()
    try:
        payload = observe(radius=math.ceil(radius), types=["hostile"], **(
            {"timeout": _MELEE_SCAN_AGE_S} if _accepts_keyword(observe, "timeout") else {}
        ))
    except ApiError:
        return ()
    rows = payload.get("entities") if isinstance(payload, dict) and payload.get("ready") is not False else None
    if not isinstance(rows, list) or scope != state.world_scope():
        return ()
    state.record_entity_observation(scope, now, pos, radius, ("hostile",), rows)
    return tuple(row for row in rows if isinstance(row, dict) and type(row.get("id")) is int
                 and _move_position(row.get("pos")))


def safety_mob_screened(
    state: State, st: dict, mob: Mapping, *, client=None,
) -> bool:
    name, dist = _mob_name(mob), mob.get("dist")
    if _move_coordinate(mob.get("health")) and mob["health"] <= 0:
        return True
    if name in _SAFETY_NEUTRAL_MOBS:
        if not ((source := confirmed_safety_attacker(state)) and _same_hostile(mob, source)):
            if _move_coordinate(dist) and dist < effective_hostile_flee_dist(state, name):
                card_hit("C-1346", "中立怪无十秒内确认致伤，不参与近敌派发")
            return True
    if not _dry_grounded(st) or (name == "creeper" and _move_coordinate(dist) and dist <= 4.0):
        return False
    pos, target = st.get("pos"), mob.get("pos")
    if not (_move_position(pos) and _move_position(target)):
        return False
    from .skills.combat_eval import contact_threat_behind_cover, melee_height_separated

    # A tactical seal has its own stronger checks for recent hurt and other routes.
    seal = state.tunnel_seal
    seal_stance = seal is not None and tuple(map(math.floor, pos)) == seal.stance

    if melee_height_separated(name, pos, target) or (
        client is not None and not seal_stance
        and _move_coordinate(dist) and dist <= _MELEE_OBSERVATION_RADIUS
        and contact_threat_behind_cover(client, state, st, mob)
    ):
        if (source := confirmed_safety_attacker(state)) and _same_hostile(mob, source):
            return False  # Real damage still needs a response, even without a current strike lane.
        card_hit("C-1346", "分层或整块地形隔开的实体不参与近敌派发")
        return True
    return False


def safety_flee_required(state: State, st: dict, client, *, rows=None) -> bool:
    """Conditions that veto an attack or a harmless-retreat hold."""
    if (state.hp < 8 or state.in_safe_mode or not _dry_grounded(st) or state.get_support().get("risk")
            or st.get("on_fire")
            or state.has_contact_fire(st) or state.get_in_wall() is not None):
        return True
    return safety_hostiles_overwhelming(state, st, client, rows=rows)


def safety_counter_veto(state: State, st: dict, client, *, rows=None) -> bool:
    """Hard vetoes that still forbid a stationary counter after a stalled close retreat.

    A single ordinary melee mob never vetoes: low HP is why this branch exists, not a
    reason to keep backpedalling into it. Creepers, groups and an unoccluded ranged
    threat keep the retreat.
    """
    if (state.in_safe_mode or not _dry_grounded(st) or state.get_support().get("risk")
            or st.get("on_fire")
            or state.has_contact_fire(st) or state.get_in_wall() is not None):
        return True
    if safety_hostiles_overwhelming(state, st, client, rows=rows):
        return True
    pos = st.get("pos")
    if not _move_position(pos):
        return True
    from .skills.combat_eval import RANGED_MOBS

    seen = safety_hostile_rows(state, st, client, 6.0) if rows is None else rows
    for row in seen:
        name = _mob_name(row)
        if name not in RANGED_MOBS or not _move_position(row.get("pos")):
            continue
        if safety_mob_screened(state, st, row, client=client):
            continue
        if math.dist(pos, row["pos"]) <= max(6.0, effective_hostile_flee_dist(state, name)):
            card_hit("C-1514", f"无遮挡远程敌怪 {name} 仍在射程，保留撤退")
            return True
    return False


def safety_hostiles_overwhelming(state: State, st: dict, client, *, rows=None) -> bool:
    pos = st.get("pos")
    if not _move_position(pos):
        return False
    raw = st.get("nearest_hostile") or {}
    if _mob_name(raw) == "creeper" and _move_coordinate(raw.get("dist")) and raw["dist"] <= 4.0:
        return True
    count = 0
    for row in safety_hostile_rows(state, st, client, 6.0) if rows is None else rows:
        if row.get("type") != "hostile" or not _move_position(row.get("pos")):
            continue
        dist = math.dist(pos, row["pos"])
        if dist > 6.0:
            continue
        if _mob_name(row) == "creeper" and dist <= 4.0:
            return True
        if not safety_mob_screened(state, st, {**row, "dist": dist}, client=client):
            count += 1
            if count >= 3:
                return True
    return False


def safety_proximity_hostile(
    s: State, st: dict, *, config: RuntimeConfig | None = None, filter_neutral: bool = True,
    client=None, close_contact: bool = False,
) -> dict:
    """近距威胁：融合状态、受击与短时实体观测，允许只读客户端补齐地形。"""
    raw = st.get("nearest_hostile")
    if not isinstance(raw, dict) or not raw:
        return {}
    raw_name = _mob_name(raw)
    pos = st.get("pos")
    cfg = config or s.config
    landing_airborne = False
    proof = getattr(s, "breakout_barrier", None)
    isolated = False
    if isinstance(proof, tuple):
        blocked, origin, scope, connection, revision, hurt_at, hp, expires = proof
        isolated = (
            _same_hostile(blocked, raw) and _dry_grounded(st) and pos == origin
            and s.world_scope() == scope and s.connection_epoch == connection
            and s._support_revision == revision and s.last_hurt_at == hurt_at and s.hp >= hp
            and _move_coordinate(distance := raw.get("dist")) and distance >= 2
            and time.monotonic() < expires
        )
    if isolated:
        with s._lock:
            scans = s.recent_entity_observations(after=max(
                s._entity_evidence_since, time.monotonic() - _SAFETY_ENTITY_TTL_S,
            ))
    elif filter_neutral and _potentially_neutral(raw_name, st, cfg) and (not close_contact or raw_name != "spider"):
        # §3.1 / §3.5 不提供攻击目标；hostile 类别与 likely_attacker 均不足以确认激怒。
        attacker = confirmed_safety_attacker(s)
        if attacker and _same_hostile(raw, attacker):
            return raw
        dist = raw.get("dist")
        if _move_coordinate(dist) and dist < max(6.0, effective_hostile_flee_dist(s, raw_name)):
            card_hit("C-1346", "状态中的中立怪无十秒内确认致伤，不参与近敌派发")
            if raw_name == "enderman":
                card_hit("C-203", "近距末影人无对本玩家攻击证据，不按距离派发逃生")
            else:
                card_hit("C-1128", f"近距 {raw_name} 未确认致伤，改查已有实体观测")
        if (client is not None and st.get("ready") and _dry_grounded(st)
                and _move_coordinate(dist) and dist <= _MELEE_OBSERVATION_RADIUS):
            safety_hostile_rows(s, st, client, _MELEE_OBSERVATION_RADIUS)
        with s._lock:
            scans = s.recent_entity_observations(after=max(
                s._entity_evidence_since, time.monotonic() - _SAFETY_ENTITY_TTL_S,
            ))
    else:
        observed = raw
        scan = None
        landing_y = s.mine_landing_y(st) if raw_name == "creeper" else None
        landing_airborne = landing_y is not None and not _dry_grounded(st)
        if landing_airborne:
            dist = raw.get("dist")
            if not _move_coordinate(dist) or dist < max(_MINE_LANDING_CREEPER_GAP, cfg.creeper_urgent_dist):
                return raw
        if needs_lower_melee_observation(st, landing_y=landing_y):
            scan = _current_melee_scan(s, st, raw["dist"])
            if scan is not None:
                observed = next((row for row in scan.rows if _same_hostile(raw, row)), raw)
        if (client is not None and st.get("ready") and scan is None and _dry_grounded(st)
                and not _move_position(raw.get("pos"))
                and type(raw.get("id")) is int and _move_coordinate(raw.get("dist"))
                and raw["dist"] <= _MELEE_OBSERVATION_RADIUS):
            rows = safety_hostile_rows(s, st, client, _MELEE_OBSERVATION_RADIUS)
            observed = next((row for row in rows if _same_hostile(raw, row)), raw)
        if observed is not raw:
            observed = {**observed, "dist": raw["dist"]}
        if landing_airborne:
            mob_pos = observed.get("pos")
            if (not _move_position(mob_pos)
                    or landing_y - mob_pos[1] < max(_MINE_LANDING_CREEPER_GAP, cfg.creeper_urgent_dist)
                    or abs(math.dist(pos, mob_pos) - dist) > 1.0
                    or ((source := s.confirmed_hurt_entity()) and _same_hostile(observed, source))):
                return raw
            card_hit("C-1118", "地下矿梯正在落入核验脚格，苦力怕在落脚层至少五格以下")
        elif lower_melee_out_of_reach(s, st, observed):
            card_hit("C-481", "安全抢占跳过干地脚下至少三格且未致伤的纯近战怪")
        elif not filter_neutral:
            return raw  # Already-dispatched escape preserves its raw threat and landing checks.
        elif not safety_mob_screened(s, st, observed, client=client):
            if (not s._flee_threat_holds or not s.flee_threat_held((raw_name, raw.get("id")), time.monotonic())
                    or safety_flee_required(s, st, client)):
                return observed
        if scan is None:
            scan = _current_melee_scan(s, st, 0.0) if _move_position(pos) else None
        if scan is None and filter_neutral and client is not None and st.get("ready") and _dry_grounded(st):
            safety_hostile_rows(s, st, client, _MELEE_OBSERVATION_RADIUS)
            scan = _current_melee_scan(s, st, 0.0)
        scans = (scan,) if scan is not None else ()
    if not _move_position(pos):
        return {}
    best, best_rank = None, (True, True, 24.0)
    seen = set()
    for scan in sorted(scans, key=lambda scan: scan.observed_at, reverse=True):
        for row in scan.rows:
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            health = row.get("health")
            if row.get("type") != "hostile" or (_move_coordinate(health) and health <= 0):
                continue
            name = _mob_name(row)
            if (isolated or landing_airborne) and _same_hostile(raw, row):
                continue
            dist = math.dist(pos, row["pos"])
            if dist >= 24.0:
                continue
            if _potentially_neutral(name, st, cfg) and (not close_contact or name != "spider"):
                if not ((source := confirmed_safety_attacker(s)) and _same_hostile(row, source)):
                    continue
            if (lower_melee_out_of_reach(s, st, row)
                    or filter_neutral and safety_mob_screened(s, st, {**row, "dist": dist}, client=client)):
                continue
            if (s._flee_threat_holds and s.flee_threat_held((name, row["id"]), time.monotonic())
                    and not safety_flee_required(s, st, client)):
                continue
            urgent_creeper = name == "creeper" and dist < _creeper_urgent_distance(s, st, cfg)
            rank = not urgent_creeper, dist >= effective_hostile_flee_dist(s, name), dist
            if rank < best_rank:
                best, best_rank = row, rank
    if best is not None:
        if (not best_rank[1] or not best_rank[0]) and raw_name == "enderman":
            card_hit("C-203", "复用已有实体观测，分流被中立末影人遮挡的主动敌怪")
        return {**best, "dist": best_rank[2]}
    return {}


def _num_field(st: dict, key: str, default: float) -> float:
    value = st.get(key, default)
    if isinstance(value, (int, float)):
        return float(value)
    card_hit("C-581", f"/status {key} 非数值，安全监控使用缺省值")
    return default


class Safety:
    """纯判断：urgent 抢占，soft 留给执行层在动作边界切换技能。"""

    def __init__(self, config: Optional[RuntimeConfig] = None):
        self.config = config or RuntimeConfig.load()

    def hazards(self, s: State, *, client=None) -> list[dict]:
        st = s.snapshot()
        if not st:
            return [{"kind": "no_status", "severity": "soft"}]
        if not st.get("alive", True):
            return [{"kind": "wait_respawn", "severity": "soft"}]
        out = []

        def add(kind: str, why: str, severity: str = "urgent", **extra: Any) -> None:
            out.append({"kind": kind, "why": why, "severity": severity, **extra})

        # 致命物理险情（岩浆/缺氧/失重坠落/近身苦力怕）必须排在 safe_mode 之前，避免 65s 避险锁存遮蔽当前逃生意图
        if st.get("in_lava"):
            add("escape_lava", "在岩浆里")
        hit = s.get_in_wall()
        oxygen = st.get("oxygen")
        if hit is not None and (st.get("submerged") or st.get("in_water")):
            add("surface", "方块窒息且处于水中")
        elif st.get("submerged") and oxygen is not None and float(oxygen) < self.config.oxygen_warn:
            add("surface", f"氧气 {oxygen}")
        support = s.get_support()
        if hit is not None:
            add("in_wall", f"方块窒息 hurt(source=in_wall, seq={hit.seq})", hurt_seq=hit.seq, episode=hit.episode)
        if (
            support.get("risk")
            and time.monotonic() - support.get("at", 0) <= self.config.support_ttl_s
            and support.get("status_pos") == st.get("pos")
        ):
            add("void_risk", support["risk"])
        # Do not let a second urgent stop interrupt an active in_wall retreat.
        if hit is None and s.has_contact_fire(st):
            card_hit("C-227", "接触火焰或同生命新鲜 in_fire 优先 urgent douse")
            add("douse", "in_fire：接触火焰", source="contact_fire")
            return out  # Nearby mobs and hunger must not preempt the guarded fire retreat.
        hostile = safety_proximity_hostile(s, st, config=self.config, client=None if out else client)
        hostile_name = _mob_name(hostile)
        raw_dist = hostile.get("dist", 99.0) if hostile else 99.0
        if isinstance(raw_dist, (int, float)) and not isinstance(raw_dist, bool) and math.isfinite(raw_dist):
            hostile_dist = float(raw_dist)
        else:
            hostile_dist = 99.0
        creeper_urgent_thresh = _creeper_urgent_distance(s, st, self.config) if hostile_name == "creeper" else 0.0
        # 若角色已处于确认封口的挖洞避难所内且未受伤/未入水火岩浆，屏蔽洞外敌怪触发的误逃生（防挖开自封顶送死）
        in_sealed_shelter = bool(hasattr(s, "is_in_sealed_shelter") and s.is_in_sealed_shelter())
        creeper_urgent = (not in_sealed_shelter) and hostile_name == "creeper" and hostile_dist < creeper_urgent_thresh
        if creeper_urgent:
            add(
                "flee",
                f"近身苦力怕 距离 {hostile.get('dist')}",
                "urgent",
                hostile="creeper",
                dist=hostile.get("dist"),
                creeper=True,
            )
        if hit is not None:
            return out  # No starvation/heal/safe-mode dispatch over an unresolved collision.
        close_hostile_threshold = max(6.0, float(self.config.hostile_flee_dist))
        close_non_creeper = (not in_sealed_shelter) and (not creeper_urgent) and bool(hostile) and hostile_dist < close_hostile_threshold
        emitted_flee = bool(creeper_urgent)
        if s.in_safe_mode:
            suppress_safe_mode_urgent = bool(s.get_active_escape()) or close_non_creeper or in_sealed_shelter
            if close_non_creeper:
                add(
                    "flee",
                    f"{hostile.get('name')} 距离 {hostile.get('dist')}",
                    "soft",
                    hostile=hostile.get("name"),
                    dist=hostile.get("dist"),
                )
                emitted_flee = True
            add(
                "safe_mode",
                f"接近死亡循环，锁存避险剩 {s.safe_mode_remaining:.0f}s",
                "soft" if suppress_safe_mode_urgent else "urgent",
                remaining_s=round(s.safe_mode_remaining, 1),
            )
        hp = _num_field(st, "health", 20.0)
        if hp <= self.config.hp_crit:
            add("heal", f"血量 {hp}", "soft")
        raw_food = st.get("food")
        if isinstance(raw_food, (int, float)) and not isinstance(raw_food, bool):
            food = float(raw_food)
            if food <= self.config.food_warn:
                can_eat = _has_edible_food(s)
                sev = "urgent" if (food <= self.config.food_crit and can_eat) else "soft"
                add("eat", f"低饱食度 {food:g}", sev, food=food, has_food=can_eat)
        flee_threshold = effective_hostile_flee_dist(s, hostile_name)
        if (not in_sealed_shelter) and not emitted_flee and hostile and hostile_dist < flee_threshold:
            ranged_urgent_names = ("skeleton", "stray", "bogged", "pillager", "parched", "witch", "blaze", "ghast")
            lethal_proximity_urgent = (
                not s.get_active_escape()
                and not has_equipped_armor(s)
                and hp <= self.config.hp_crit
                and (
                    hostile_dist <= 4.5
                    or (hostile_name in ranged_urgent_names and hostile_dist <= 8.0)
                )
            )
            add(
                "flee",
                f"{hostile.get('name')} 距离 {hostile.get('dist')}",
                "urgent" if lethal_proximity_urgent else "soft",
                hostile=hostile.get("name"),
                dist=hostile.get("dist"),
            )
            emitted_flee = True
        recent_hurt = s.get_recent_hurt(max_age_s=4.0) if hasattr(s, "get_recent_hurt") else None
        if isinstance(recent_hurt, dict) and not _is_in_wall(recent_hurt.get("source")):
            hurt_src = str(recent_hurt.get("source") or "").strip().lower().removeprefix("minecraft:")
            src_ent = recent_hurt.get("source_entity")
            att_ent = recent_hurt.get("likely_attacker")
            src_name = _mob_name(src_ent) if isinstance(src_ent, dict) else ""
            if _potentially_neutral(src_name, st, self.config) and not s.confirmed_hurt_entity():
                if src_name != "enderman":
                    card_hit("C-1128", f"不采信未经确认的 {src_name} 受击来源")
                src_name = ""
            if not src_name and isinstance(att_ent, dict):
                att_name = _mob_name(att_ent)
                if not _potentially_neutral(att_name, st, self.config):
                    src_name = att_name
                elif att_name != "enderman":
                    card_hit("C-1128", f"不把附近的 {att_name} 推定为攻击者")
            is_arrow_or_ranged = hurt_src in ("arrow", "trident") or src_name in (
                "skeleton", "stray", "bogged", "pillager", "parched", "witch", "blaze", "ghast", "drowned",
            )
            damage = recent_hurt.get("damage")
            unknown_hit = hurt_src in ("", "unknown") and _move_coordinate(damage) and damage > 0
            is_mob_attack = hurt_src in ("mob_attack", "mob_projectile", "indirect_magic") or bool(src_name) or unknown_hit
            if (is_arrow_or_ranged or is_mob_attack) and (not has_equipped_armor(s) or hp < self.config.hp_risk):
                sev = "urgent" if (hp <= self.config.hp_crit and not s.get_active_escape()) else "soft"
                if not emitted_flee:
                    add(
                        "flee",
                        f"受击应急脱险 {src_name or hurt_src or 'hostile'}",
                        sev,
                        hostile=src_name or hostile_name or "hostile",
                        dist=hostile_dist if hostile else 16.0,
                        hurt_triggered=True,
                    )
                    emitted_flee = True
                elif sev == "urgent":
                    for item in out:
                        if item.get("kind") == "flee":
                            item["severity"] = "urgent"
                            item["hurt_triggered"] = True
                            break
        if st.get("on_fire") and not st.get("in_water"):
            add("douse", "着火", "soft")
        return out

    def check(self, s: State) -> Optional[dict]:
        hazards = self.hazards(s)
        return hazards[0] if hazards else None


# 响应丢失时不可盲目重发的非幂等动作（可能再次消耗材料、弹药或耐久）
NON_IDEMPOTENT_ACTIONS: frozenset[str] = frozenset({
    "craft", "window/act", "window_act", "use_item", "place", "interact", "drop", "shoot",
})
_NO_REPLAY_ON_DISCONNECT_ACTIONS: frozenset[str] = NON_IDEMPOTENT_ACTIONS | frozenset({
    "dig", "move_to", "attack", "control", "window/view",
})
# 执行前需确保背包快照新鲜，以便断流后按产物/消耗做确定性判重的动作（避免搭桥 place 等每步多发一次 GET /inventory）
SNAPSHOT_INVENTORY_ACTIONS: frozenset[str] = frozenset({
    "craft", "window/act", "window_act", "use_item",
})
# 超时或网络中断后需主动发 /stop 清理服务端持续寻路/按键/挖掘/追击的动作
STOP_ON_TIMEOUT_ACTIONS: frozenset[str] = frozenset({
    "move_to", "control", "dig", "attack", "use_item",
})
# 单次尝试耗时已达到该阈值再触发 timeout 时不再无谓原地重试，直接清理并 Replan
_NO_RETRY_TIMEOUT_ELAPSED_S = 20.0
_MOVE_DEFAULT_MAX_S = 22.0
_MOVE_EXPLICIT_MAX_S = 30.0
_MOVE_STARTUP_GRACE_S = 4.5  # v1.3.21 寻路启动期 thinkTimeout=4s
_MOVE_STILL_WINDOW_S = 4.0
_WATER_MOVE_STARTUP_GRACE_S = 7.0
_WATER_MOVE_STILL_WINDOW_S = 5.0
_MOVE_STILL_DIST = 0.35
RECENT_MOVE_STALL_S = 60.0


class LongMoveTimeout(float):
    """显式长途预算（秒）；作为 Executor.move_to(timeout=...) 的值绕过 30s 上限。"""


def _move_coordinate(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _move_position(pos: Any) -> bool:
    return isinstance(pos, (list, tuple)) and len(pos) == 3 and all(map(_move_coordinate, pos))


def _move_budget(origin, x, y, z, pos, entity_id, timeout) -> float:
    if timeout:
        return float(timeout) if isinstance(timeout, LongMoveTimeout) else min(timeout, _MOVE_EXPLICIT_MAX_S)
    if entity_id is not None or not _move_position(origin):
        return _MOVE_DEFAULT_MAX_S
    if pos is not None:
        if not _move_position(pos):
            return _MOVE_DEFAULT_MAX_S
        dist = math.dist(origin, pos)
    elif _move_coordinate(x) and _move_coordinate(z) and (y is None or _move_coordinate(y)):
        dy = 0.0 if y is None else y - origin[1]
        dist = math.hypot(x - origin[0], dy, z - origin[2])
    else:
        return _MOVE_DEFAULT_MAX_S
    return min(_MOVE_DEFAULT_MAX_S, max(6.0, 4.0 + dist / 1.8))


def _move_stall_key(status, x, y, z, pos, entity_id):
    origin = status.get("pos")
    if entity_id is not None or status.get("in_vehicle") or not _move_position(origin):
        return None
    if pos is not None:
        if not _move_position(pos):
            return None
        dest = tuple(map(math.floor, pos))
    elif _move_coordinate(x) and _move_coordinate(z) and (y is None or _move_coordinate(y)):
        dest = (math.floor(x), None if y is None else math.floor(y), math.floor(z))
    else:
        return None
    dim = str(status.get("dimension") or "overworld").removeprefix("minecraft:")
    return dim, dest, tuple(math.floor(v) // 4 for v in origin)


@dataclass(slots=True)
class _MoveAttempt:
    started_at: float
    samples: deque[tuple[float, list[float]]] = field(default_factory=deque)
    stop_pending: bool = False
    stopped: Optional[bool] = None  # None: watchdog 尚未尝试 /stop
    surface_water: bool = False
    water_grace_blocked: bool = False
    wet_stop_deferred: bool = False

    def note_water(self, st: dict) -> None:
        oxygen = st.get("oxygen")
        if st.get("submerged") or (_move_coordinate(oxygen) and oxygen <= 12):
            # A dive or low air permanently disqualifies this attempt from the surface allowance.
            self.water_grace_blocked = True
        elif st.get("in_water") and st.get("submerged") is False:
            self.surface_water = True

    def observe(self, at: float, pos: Optional[list[float]], st: dict) -> bool:
        samples = self.samples
        if at <= self.started_at or (samples and at <= samples[-1][0]):
            return False  # 旧动作或缓存的状态，不计入观察窗口
        if st.get("ready"):
            self.note_water(st)
        if not _move_position(pos):
            samples.clear()
            return False
        if samples and at - samples[-1][0] >= _MOVE_STILL_WINDOW_S:
            samples.clear()  # 两个相距过远的观测不能证明连续静止
        samples.append((at, pos))
        surface_grace = self.surface_water and not self.water_grace_blocked
        grace = _WATER_MOVE_STARTUP_GRACE_S if surface_grace else _MOVE_STARTUP_GRACE_S
        window = _WATER_MOVE_STILL_WINDOW_S if surface_grace else _MOVE_STILL_WINDOW_S
        cutoff = at - window
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()
        oldest, previous_pos = samples[0]
        elapsed = at - self.started_at
        stalled = (
            elapsed >= grace
            and oldest <= cutoff
            and math.dist(previous_pos, pos) < _MOVE_STILL_DIST
        )
        if surface_grace and not stalled and not self.wet_stop_deferred and elapsed >= _MOVE_STARTUP_GRACE_S:
            for sample_at, sample_pos in reversed(samples):
                if sample_at <= at - _MOVE_STILL_WINDOW_S:
                    if math.dist(sample_pos, pos) < _MOVE_STILL_DIST:
                        self.wet_stop_deferred = True
                        card_hit("C-365", "水面移动延后陆地看门狗早停")
                    break
        return stalled


class _EarlyMoveStall(ApiError):
    def __init__(self, extra: dict):
        # 保留 stalled 分类，现有 nav.recover_move 分支无需识别一个新错误码。
        super().__init__("stalled", "stalled_early", extra)


def _inv_fingerprint(inv: Optional[dict]) -> Optional[dict[str, int]]:
    if not isinstance(inv, dict):
        return None
    tmp = State()
    tmp.set_inventory(inv)
    names: set[str] = set()
    for it in (inv.get("items") or []):
        if isinstance(it, dict) and it.get("name"):
            names.add(it["name"])
    armor = inv.get("armor") or {}
    if isinstance(armor, dict):
        for eq in armor.values():
            if isinstance(eq, dict) and eq.get("name"):
                names.add(eq["name"])
    off = inv.get("offhand")
    if isinstance(off, dict) and off.get("name"):
        names.add(off["name"])
    return {n: tmp.count(n) for n in names if tmp.count(n) > 0}


# ---------------------------------------------------------------- 执行器
class Executor:
    """串行执行动作：可抢占单飞锁 + 错误分类 + 非幂等超时判重 + 超时兜底 /stop + 打点。"""

    def __init__(self, client: Client, state: State, log_path: Optional[str] = None, log=print):
        self.client = client
        self.state = state
        if issubclass(type(client), Client):
            state.terrain_view = client.terrain_view
            client._status_mutation = state._status_mutation
        self.log = log
        self.log_path = log_path
        self.n_actions = 0
        self.n_errors = 0
        self._cond = threading.Condition()
        self._busy = False
        self.active_action: Optional[str] = None
        self._owner_tid: Optional[int] = None
        self._emergency_pending = 0
        self._emergency_tid: Optional[int] = None
        self._preempt_epoch = 0
        self._preempt_reason = ""
        self.void_preempt: tuple | None = None
        self.last_action_receipt: tuple | None = None
        self.last_failed_move: tuple | None = None
        self._in_flight_move: Optional[_MoveAttempt] = None
        self._recent_move_stalls = OrderedDict()
        self.on_reach_fallback: Optional[Callable[[dict], None]] = None

    def _record(self, row: dict) -> None:
        if not self.log_path:
            return
        parent = os.path.dirname(self.log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _snapshot_before_non_idempotent(self, name: str) -> Optional[dict[str, int]]:
        if name not in NON_IDEMPOTENT_ACTIONS:
            return None
        if name in SNAPSHOT_INVENTORY_ACTIONS:
            try:
                self.state.refresh_inventory(self.client)
            except Exception:
                return None
        elif self.state.inventory_dirty or not self.state.inventory:
            return None
        return _inv_fingerprint(self.state.inventory)

    def _check_ambiguous_effect(
        self,
        name: str,
        before_fp: Optional[dict[str, int]],
        verify_done: Optional[Callable[[dict[str, int], dict[str, int]], bool]],
        busy_polls: int = 3,
        busy_interval_s: float = 0.1,
    ) -> tuple[str, Optional[dict]]:
        """网络超时/断流后核实服务端状态：先等 busy 结束，再比对背包确认副作用是否已发生。"""
        still_busy = request_budget_active()  # If the timeout consumed the budget, stop without waiting for another poll.
        for _ in range(busy_polls):
            try:
                st = self.client.status()
                self.state.set_status(st)
                if not st.get("busy"):
                    still_busy = False
                    break
                still_busy = True
            except Exception:
                break
            time.sleep(busy_interval_s)

        if still_busy or name in STOP_ON_TIMEOUT_ACTIONS:
            self.stop()

        if name not in NON_IDEMPOTENT_ACTIONS:
            return "unchanged", None

        try:
            after_inv = self.client.inventory()
            self.state.set_inventory(after_inv)
        except Exception:
            return "unknown", None

        after_fp = _inv_fingerprint(after_inv) or {}
        base_fp = before_fp or {}
        if verify_done is not None and before_fp is not None and verify_done(base_fp, after_fp):
            return "done", {"recovered": True, "inventory": after_inv}
        if before_fp is not None and after_fp != base_fp:
            return "changed", None
        return "unchanged", None

    def _recover_session_if_needed(self, e: ApiError, backoff: float, attempt: int) -> Optional[float]:
        """处理会话态错误（掉线/切服大厅/死亡冷却/限流），返回还需额外 sleep 的秒数（None 表示已处置完毕）。"""
        if e.code == "wrong_server":
            self.log("  [session] wrong_server（在代理大厅），等待 ready...")
            self.client.wait_ready(timeout=45)
            return 0.0
        if e.code == "not_connected":
            self.log("  [session] not_connected，按 ≥30s 间隔重连并等待 ready...")
            self.client.ensure_connected()
            self.client.wait_ready(timeout=60)
            return 0.0
        if e.code == "death_loop_cooldown":
            rem = float(e.extra.get("cooldown_remaining_seconds", 60) or 60)
            wait_s = min(310.0, max(1.0, rem + 2.0))
            self.log(f"  [session] death_loop_cooldown，休眠 {wait_s:.1f}s 后重连")
            time.sleep(wait_s)
            self.client.connect(timeout=20)
            self.client.wait_ready(timeout=60)
            return 0.0
        if e.code == "rate_limited":
            ra = e.extra.get("retry_after_s")
            if isinstance(ra, (int, float)) and ra > 0:
                return float(ra)
        wait = backoff * (2 ** (attempt - 1))
        if e.code == "dead":
            wait = min(15.0, wait * 3)
        return wait

    def _invalidate_support_cache(self, target: tuple, *, editing: bool) -> None:
        state = self.state
        with state._lock:
            state._support_edit = target if editing else None
            site = state._support_site
            if site is None or _edit_near_support(target, site[-1]):
                state._invalidate_support()
                state._wake_safety()

    def emergency(self, reason: str, escape_fn: Optional[Callable[["Executor"], Any]] = None) -> Any:
        """安全层最高优先级抢占：挂起后续普通动作 -> 立即 POST /stop -> 独占执行逃生动作序列。"""
        tid = threading.get_ident()
        self.state._begin_status_mutation()
        with self._cond:
            self._emergency_pending += 1
            self._preempt_epoch += 1
            self._preempt_reason = reason
            if reason.startswith("void_risk:") and "; " not in reason:
                self.void_preempt = (self._preempt_epoch, time.monotonic(), self.state.hp,
                                     self.state.world_scope(), self.state.connection_epoch)
            else:
                self.void_preempt = None
            prev_em_tid = self._emergency_tid
            self._emergency_tid = tid
        self.state._wake_safety()
        try:
            self.log(f"  [safety] 紧急抢占 ({reason}) -> /stop")
            self.stop(raise_on_error=True)
            if escape_fn is not None:
                return escape_fn(self)
            return None
        finally:
            with self._cond:
                self._emergency_tid = prev_em_tid
                self._emergency_pending -= 1
                self._cond.notify_all()
            self.state._end_status_mutation()

    def _run_move_attempt(self, fn: Callable[[], dict], started_at: float, epoch: int) -> dict:
        move = _MoveAttempt(started_at)
        move.note_water(self.state.st)
        with self._cond:
            self._in_flight_move = move
        self.state._wake_safety()
        try:
            try:
                result = fn()
            finally:
                with self._cond:
                    self._in_flight_move = None
                    # /stop 无目标参数。发出后须等回执再释放单飞锁，不能误停下一个动作。
                    while move.stop_pending:
                        self._cond.wait()
                    stopped = move.stopped and self._preempt_epoch == epoch
        except ApiError as err:
            if stopped and err.code == "interrupted" and err.extra.get("cause") in (None, "stop"):
                raise _EarlyMoveStall(err.extra) from err
            raise
        if stopped and isinstance(result, dict) and result.get("interrupted_by") == "stop":
            raise _EarlyMoveStall(result)
        return result

    def _stop_stalled_move(
        self, move: _MoveAttempt, at: float, pos: Optional[list[float]], st: dict,
    ) -> None:
        with self._cond:
            if (
                self._in_flight_move is not move or self._emergency_pending
                or move.stop_pending or move.stopped is not None
                or not move.observe(at, pos, st)
            ):
                return
            move.stop_pending = True
        stopped = False
        try:
            self.stop(raise_on_error=True)
            stopped = True
        except Exception:
            # stop() 已记录失败；保留原移动回执或 HTTP 超时，不重复发送 watchdog /stop。
            pass
        finally:
            with self._cond:
                move.stopped = stopped
                move.stop_pending = False
                self._cond.notify_all()

    def _invalidate_block_world(self) -> None:
        invalidate = getattr(self.client, "invalidate_block_cache", None)
        if callable(invalidate):
            invalidate(full=True)

    def act(
        self,
        name: str,
        fn: Callable[[], dict],
        retries: int = 2,
        backoff: float = 0.6,
        *,
        verify_done: Optional[Callable[[dict[str, int], dict[str, int]], bool]] = None,
        priority: str = "normal",
        _block_pos=None,
        _allow_respawn_bed: bool = False,
    ) -> dict:
        tid = threading.get_ident()
        with self._cond:
            eff_priority = "emergency" if tid == self._emergency_tid else priority
            if self._busy and self._owner_tid == tid:
                raise RuntimeError(f"动作互斥：同一线程重入动作 {name}")
            if eff_priority == "emergency":
                while self._busy:
                    self._cond.wait()
            else:
                if self._emergency_pending > 0:
                    while self._emergency_pending > 0 or self._busy:
                        self._cond.wait()
                elif self._busy:
                    raise RuntimeError(f"动作互斥：上一个动作还没结束就想发 {name}")
            self._busy = True
            self.active_action = name
            self._owner_tid = tid
            start_epoch = self._preempt_epoch

        t0 = time.time()
        attempt = 0
        self.state._begin_status_mutation()
        try:
            bed_memo = None
            if name in ("dig", "place"):
                block_target = tuple(map(math.floor, _block_pos)) if _move_position(_block_pos) else ()
                if block_target and not (name == "dig" and _allow_respawn_bed):
                    from .skills.world_memo import memo_for

                    bed_memo = memo_for(self.state)
                self._invalidate_support_cache(block_target, editing=True)
            if name in _ACTIVE_RISK_ACTIONS and (name != "move_to" or eff_priority == "emergency"):
                self.state._wake_safety()
            before_fp = self._snapshot_before_non_idempotent(name)
            while True:
                if eff_priority != "emergency" and self._preempt_epoch != start_epoch:
                    raise Replan(f"动作被安全层抢占: {self._preempt_reason}")
                if eff_priority != "emergency" and not self.state.permits_in_wall_action():
                    card_hit("C-202", "锁存窒息时拒绝下一条普通动作")
                    raise Replan("动作被方块窒息安全意图抢占")
                if bed_memo is not None:
                    dim = self.state.st.get("dimension") or self.state.world_scope()[0]
                    if bed_memo.is_respawn_bed_cell(block_target, dimension=dim):
                        card_hit("C-800", f"{name} 拒绝改动已绑定重生床格")
                        raise Replan(f"{name} 不得改动已绑定重生床格 {block_target}")
                attempt += 1
                attempt_started = time.monotonic()
                move_start = self.state.st.get("pos") if name == "move_to" else None
                try:
                    if name == "move_to" and eff_priority != "emergency":
                        result = self._run_move_attempt(fn, attempt_started, start_epoch)
                    else:
                        result = fn()
                    # §4/§4.1: lifecycle changes can arrive before the next status poll.
                    if isinstance(result, dict) and (
                        result.get("dimension_changed") or result.get("interrupted_by") == "death"
                    ):
                        self._invalidate_block_world()
                    if isinstance(result, dict) and result.get("interrupted_by") in ("hurt", "death"):
                        self.state._wake_safety()
                    self.n_actions += 1
                    if eff_priority != "emergency":
                        self.last_action_receipt = (name, result, time.time(), move_start)
                    self._record({
                        "t": round(t0, 3), "name": name, "ms": round((time.time() - t0) * 1000),
                        "ok": True, "attempt": attempt, "result": _shrink(result),
                    })
                    if (name in ("dig", "place") and block_target and isinstance(result, dict)
                            and result.get("dug" if name == "dig" else "placed")
                            and not result.get("interrupted_by")):
                        self._invalidate_nearby_move_stalls(block_target)
                    if isinstance(result, dict) and any(k in result for k in ("pos", "health", "food")):
                        self.state.patch_action(result, action=name)
                    return result
                except ApiError as e:
                    if name == "move_to" and eff_priority != "emergency":
                        self.last_failed_move = (move_start, e.code)
                    if e.code == "dead" or e.extra.get("cause") == "death" or e.extra.get("dimension_changed"):
                        self._invalidate_block_world()
                    if e.code == "dead" or (e.code == "interrupted" and e.extra.get("cause") in ("hurt", "death")):
                        self.state._wake_safety()
                    if (
                        name == "craft"
                        and e.code == "bad_args"
                        and any(tok in e.message.lower() for tok in ("updateslot", "did not fire within timeout"))
                    ):
                        e = ApiError("window_timeout", e.message, e.extra)
                    attempt_elapsed = time.monotonic() - attempt_started
                    self.n_errors += 1
                    self._record({
                        "t": round(t0, 3), "name": name, "ms": round((time.time() - t0) * 1000),
                        "ok": False, "attempt": attempt, "code": e.code, "msg": e.message,
                        "kind": e.kind, "extra": _shrink(e.extra),
                    })
                    if eff_priority != "emergency" and self._preempt_epoch != start_epoch:
                        raise Replan(f"动作被安全层抢占: {self._preempt_reason}") from e
                    if e.kind == FATAL:
                        raise Fatal(str(e)) from e

                    # 规范 §5：动作途中断开也返回 not_connected，副作用和旧站位都不能假定。
                    # 把原错误交给主循环，退出单飞锁后再恢复会话和重新选目标。
                    if e.code == "not_connected" and name in _NO_REPLAY_ON_DISCONNECT_ACTIONS:
                        self._invalidate_block_world()
                        if name in ("dig", "place", "move_to"):
                            card_hit("C-255", f"{name} 断线，丢弃旧空间动作并交回主循环")
                        else:
                            card_hit("C-344", f"{name} 断线，失效方块缓存并交回主循环，未重发")
                        raise Replan(str(e)) from e

                    # 超时 / 网络断流：先止动 /stop，再核对非幂等动作是否已在服务端生效。
                    # 规范 §5：`timeout` =「寻路失败 / 超时」，服务端可能已执行完副作用，
                    # 故非幂等动作的 timeout 与 network 走同一判重路径（只有确认背包未变才重发）；
                    # use_item 同时在 STOP_ON_TIMEOUT_ACTIONS 中，判重路径内部仍会先 /stop。
                    ambiguous = e.code == "network" or (
                        e.code == "timeout" and name in NON_IDEMPOTENT_ACTIONS
                    )
                    if not ambiguous and e.code == "timeout" and name in STOP_ON_TIMEOUT_ACTIONS:
                        self.stop()
                    elif ambiguous:
                        status_tag, recovered = self._check_ambiguous_effect(name, before_fp, verify_done)
                        if status_tag == "done" and recovered is not None:
                            self.n_actions += 1
                            if eff_priority != "emergency":
                                self.last_action_receipt = (name, recovered, time.time(), move_start)
                            self._record({
                                "t": round(t0, 3), "name": name, "ms": round((time.time() - t0) * 1000),
                                "ok": True, "attempt": attempt, "recovered": True,
                            })
                            return recovered
                        if status_tag == "changed":
                            raise Replan(f"{name} 响应丢失但服务端背包已变化，停止重试防重复消耗") from e
                        if name in NON_IDEMPOTENT_ACTIONS and (status_tag == "unknown" or before_fp is None):
                            raise Replan(f"{name} 响应丢失且无法可靠判重，停止重试") from e

                    # 窗口查看可能自动靠近目标；响应丢失时也不在锁内盲重开。
                    if name == "window/view" and e.code == "network":
                        raise Replan(str(e)) from e
                    retryable = e.kind == RETRY and not (
                        e.code in ("timeout", "window_timeout") and attempt_elapsed >= _NO_RETRY_TIMEOUT_ELAPSED_S
                    ) and not (e.code == "window_timeout" and name in NON_IDEMPOTENT_ACTIONS)
                    if e.code == "death_loop_cooldown" and request_deadline_active():
                        raise Replan(str(e)) from e  # Heartbeating session recovery owns this intentional wait.
                    if retryable and attempt <= retries and not request_budget_active():
                        try:
                            wait_s = self._recover_session_if_needed(e, backoff, attempt)
                        except ApiError as rec_err:
                            if rec_err.kind == FATAL:
                                raise Fatal(str(rec_err)) from rec_err
                            raise Replan(f"会话恢复失败: {rec_err}") from rec_err
                        if wait_s and wait_s > 0:
                            self.log(f"  [{name}] {e} -> {wait_s:.1f}s 后重试 ({attempt}/{retries})")
                            time.sleep(wait_s)
                        continue
                    raise Replan(e.message if isinstance(e, _EarlyMoveStall) else str(e)) from e
        finally:
            self.state._end_status_mutation()
            if name in ("dig", "place"):
                self._invalidate_support_cache(block_target, editing=False)
            if name in NON_IDEMPOTENT_ACTIONS or name in ("dig", "attack", "equip"):
                self.state.invalidate_inventory()
            with self._cond:
                self.active_action = None
                self._busy = False
                self._owner_tid = None
                self._cond.notify_all()

    # ---- 常用包装（顺便统一超时/参数与非幂等判重） --------------------
    def move_to(
        self,
        x=None,
        z=None,
        y=None,
        entity_id=None,
        rng=1,
        pos=None,
        timeout=None,
        *,
        allow_partial=None,
        retries=2,
        stop_on=None,
        avoid_recent_stalls: bool = False,
    ) -> dict:
        """执行有界寻路：默认按距离使用 6–22s，无可用距离时使用 22s。

        显式预算上限为 30s；长途可传 LongMoveTimeout(seconds)，仍受零位移早停保护。
        只有能处理不可达（切换候选或本地恢复）的调用方才开启 avoid_recent_stalls。
        """
        if retries is None:
            retries = 2

        extra: dict = {}
        if allow_partial is not None:
            extra["allow_partial"] = allow_partial

        call = self.client.move_to
        # 旧离线替身没有 HTTP 预算参数；真实 Client 及其继承者直接走快路径。
        supports_timeout = getattr(call, "__func__", None) is Client.move_to or _accepts_keyword(call, "timeout")

        stall_key = None

        def _call() -> dict:
            nonlocal stall_key
            status = self.state.st
            if threading.get_ident() != self._emergency_tid:
                stall_key = _move_stall_key(status, x, y, z, pos, entity_id)
                if stall_key is not None:
                    expires = self._recent_move_stalls.get(stall_key)
                    if expires is not None and time.monotonic() < expires:
                        if avoid_recent_stalls:
                            card_hit("C-381", "同维度同起点区刚早停过，跳过重复寻路")
                            raise Replan("unreachable_recent") from ApiError(
                                "unreachable_recent", "该目标从同一起点区寻路刚早停",
                            )
                        card_hit("C-404", "未接管寻路恢复的调用保留真实移动，不抛缓存拒绝")
            if supports_timeout:
                extra["timeout"] = _move_budget(status.get("pos"), x, y, z, pos, entity_id, timeout)
            try:
                return call(x, z, y=y, entity_id=entity_id, rng=rng, pos=pos, stop_on=stop_on, **extra)
            except requests.ReadTimeout as err:
                raise ApiError("timeout", str(err)) from err
            except ApiError as err:
                if err.code == "network" and isinstance(err.__cause__, requests.ReadTimeout):
                    raise ApiError("timeout", err.message, err.extra) from err
                raise

        try:
            return self.act("move_to", _call, retries=retries)
        except Replan as err:
            cause = err.__cause__
            if (stall_key is not None and isinstance(cause, ApiError)
                    and cause.code == "stalled" and cause.message == "stalled_early"
                    and "抢占" not in str(err)):
                now = time.monotonic()
                with self._cond:
                    cache = self._recent_move_stalls
                    while cache and next(iter(cache.values())) <= now:
                        cache.popitem(last=False)
                    cache[stall_key] = now + RECENT_MOVE_STALL_S
                    cache.move_to_end(stall_key)
                    if len(cache) > 256:
                        cache.popitem(last=False)
            raise

    def _invalidate_nearby_move_stalls(self, changed) -> None:
        if not self._recent_move_stalls:
            return
        dim = str(self.state.st.get("dimension") or "overworld").removeprefix("minecraft:")
        cluster = tuple(v // 4 for v in changed)
        with self._cond:
            for key in tuple(self._recent_move_stalls):
                world, dest, start = key
                if world == dim and (start == cluster or all(
                    d is None or abs(d - c) <= 1 for d, c in zip(dest, changed)
                )):
                    del self._recent_move_stalls[key]

    def dig(
        self, pos, collect: bool = True, *, tool: str | None = None, stop_on=None, retries: int = 2,
        allow_respawn_bed: bool = False,
    ) -> dict:
        options = {} if tool is None else {"tool": tool}
        return self.act("dig", lambda: self.client.dig(pos, collect=collect, stop_on=stop_on, **options),
                        retries=retries, _block_pos=pos, _allow_respawn_bed=allow_respawn_bed)

    def place(self, item, pos=None, *, stop_on=None, retries: int = 2) -> dict:
        return self.act("place", lambda: self.client.place(item, pos, stop_on=stop_on),
                        retries=retries, _block_pos=pos)

    def interact(self, pos=None, entity_id=None, item=None, *, stop_on=None, retries: int = 2) -> dict:
        return self.act("interact", lambda: self.client.interact(pos, entity_id, item, stop_on=stop_on),
                        retries=retries)

    def use_item(self, item, target=None, ms=None, timeout_ms=None, source=None, *, stop_on=None) -> dict:
        return self.act(
            "use_item",
            lambda: self.client.use_item(
                item, target=target, ms=ms, timeout_ms=timeout_ms, source=source, stop_on=stop_on
            ),
        )

    def craft(self, item, count=1, *, stop_on=None) -> dict:
        from .loop.reserve import check_craft_pick_reserve

        check_craft_pick_reserve(self.state, item, count, self.client)
        return self.act(
            "craft",
            lambda: self.client.craft(item, count, stop_on=stop_on),
            verify_done=lambda before, after: after.get(item, 0) > before.get(item, 0),
        )

    def attack(self, entity_id, timeout_ms=20000, *, max_hits=None, interval_ms=None,
               chase=None, feedback=None, weapon=None, stop_on=None) -> dict:
        # 限次攻击 / 原地守点挥刀（chase=False）断流重发会多打，故不重试
        extra: dict = {}
        if chase is not None:
            extra["chase"] = chase
        if feedback is not None:
            extra["feedback"] = feedback
        if weapon is not None:
            extra["weapon"] = weapon
        return self.act(
            "attack",
            lambda: self.client.attack(
                entity_id, timeout_ms, max_hits=max_hits, interval_ms=interval_ms,
                stop_on=stop_on, **extra,
            ),
            retries=0 if (max_hits is not None or chase is False) else 2,
        )

    def control(self, **keys) -> dict:
        """§4.16 底层按键。断流后走过的距离和出手次数都不可知，不重试，交上层重新观察。

        当前部署没有 /control 时抛 Replan（unsupported_api），不会 Fatal。
        """
        try:
            return self.act("control", lambda: self.client.control(**keys), retries=0)
        finally:
            if keys.get("hit"):
                self.state.invalidate_inventory()  # 挥击会掉武器耐久

    def look(self, yaw=None, pitch=None, *, pos=None, entity_id=None) -> dict:
        """§4.17 转向，不占动作锁。不支持时抛 ApiError(unsupported_api)，kind 为 REPLAN。"""
        return self._act_without_lock(
            "look", lambda: self.client.look(yaw=yaw, pitch=pitch, pos=pos, entity_id=entity_id),
        )

    def shoot(self, entity_id=None, pos=None, weapon="bow", charge_ms=1100, *, stop_on=None) -> dict:
        return self.act(
            "shoot",
            lambda: self.client.shoot(
                entity_id=entity_id, pos=pos, weapon=weapon, charge_ms=charge_ms, stop_on=stop_on
            ),
        )

    def window_view(self, target, *, stop_on=None, retries: int = 2) -> dict:
        return self.act("window/view", lambda: self.client.window_view(target, stop_on=stop_on), retries=retries)

    def window_act(self, target, ops, *, stop_on=None, retries: int = 2) -> dict:
        return self.act("window/act", lambda: self.client.window_act(target, ops, stop_on=stop_on),
                        retries=retries)

    def equip(self, item, slot="hand", *, stop_on=None) -> dict:
        return self.act("equip", lambda: self.client.equip(item, slot, stop_on=stop_on))

    def posture(self, sneak=None, shield=None, *, jump=None) -> dict:
        # 规范 §4.11：/posture 不占动作锁，可在动作阻塞中途调用
        jump_opts = {} if jump is None else {"jump": jump}
        if jump:
            self.state._wake_safety()
        return self._act_without_lock(
            "posture", lambda: self.client.posture(sneak=sneak, shield=shield, **jump_opts),
        )

    def _act_without_lock(self, name: str, call: Callable[[], dict]) -> dict:
        t0 = time.time()
        with self.state._status_mutation():
            res = call()
        self._record({
            "t": round(t0, 3), "name": name, "ms": round((time.time() - t0) * 1000),
            "ok": True, "attempt": 1, "result": _shrink(res),
        })
        return res

    def dismount(self, *, stop_on=None) -> dict:
        return self.act("dismount", lambda: self.client.dismount(stop_on=stop_on))

    def drop(self, item, count=1, *, stop_on=None) -> dict:
        return self.act("drop", lambda: self.client.drop(item, count, stop_on=stop_on))

    def chat(self, message, *, stop_on=None) -> dict:
        return self.act("chat", lambda: self.client.chat(message, stop_on=stop_on))

    def stop(self, *, raise_on_error: bool = False) -> None:
        try:
            with self.state._status_mutation():
                res = self.client.stop()
            if isinstance(res, dict) and res.get("released") is False:
                raise ApiError("busy", "/stop 等待后动作仍未退出", res)
        except Exception as e:
            self.log(f"  [stop] 失败: {e}")
            if raise_on_error:
                raise


# ---------------------------------------------------------------- 后台监控与抢占闭环
def _accepts_keyword(fn: Any, keyword: str) -> bool:
    """检查方法（或测试替身）是否接受可选关键字参数。"""
    side_effect = getattr(fn, "side_effect", None)
    target = side_effect if callable(side_effect) and not isinstance(side_effect, type) else fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get(keyword)
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


STALLED_COUNTER_ESCAPE = "stalled_counter"


def _same_escape_kind(active_escape: Optional[str], hazard_kind: str) -> bool:
    """避免后台 SafetyMonitor 重复 /stop 打断正在执行的同类紧急脱险（如 flee 被 flee 抢占）。"""
    if not active_escape or not active_escape.strip():
        return False
    a = active_escape.strip().lower()
    h = hazard_kind.strip().lower()
    if h == "safe_mode":
        return True
    if a == h:
        return True
    if a == "fight" and h == "flee":
        return True  # Counterattack handles the hostile, but must not mask a fall.
    if a == STALLED_COUNTER_ESCAPE and h == "heal":
        card_hit("C-1328", "锁敌反击接管血量止损，普通低血警报不抢占单次挥击")
        return True
    douse_group = {"douse", "escape_lava"}
    surface_group = {"surface", "escape_water"}
    flee_group = {"flee", "void_risk"}
    return (
        (a in douse_group and h in douse_group)
        or (a in surface_group and h in surface_group)
        or (a in flee_group and h in flee_group)
    )


_VOID_LAVA = frozenset({"lava", "flowing_lava"})
_VOID_NON_SOLID = _VOID_LAVA | {"air", "cave_air", "void_air"}
_FALL_WATER = frozenset({"water", "flowing_water", "bubble_column"})
_LEGACY_FALL_PROBE_DEPTH = 4
# Inside a confirmed sealed shelter with no action in flight nothing can change between beats,
# so one status plus every other frame's events is enough (C-1525).
_SEALED_IDLE_INTERVAL_S = 1.0


def _sleeping_overworld(st: dict) -> bool:
    return (st.get("is_sleeping") is True
            and str(st.get("dimension") or "").removeprefix("minecraft:") == "overworld"
            and st.get("ready") is True and st.get("alive") is not False
            and _move_position(st.get("pos")))


class SafetyMonitor:
    """唯一定时 status/events 读取者；持续危险一次抢占，软危险只发布意图。"""

    def __init__(self, client: Client, state: State, executor: Executor,
                 safety: Optional[Safety] = None,
                 on_hazard: Optional[Callable[[dict, Executor, State], None]] = None,
                 interval_s: Optional[float] = None,
                 continuous: bool = False,
                 refresh_inventory: bool = False):
        self.client, self.state, self.executor = client, state, executor
        self.config = state.config
        self.safety = safety or Safety(self.config)
        self.on_hazard = on_hazard
        self.interval_s = interval_s
        self.continuous = continuous
        self.refresh_inventory = refresh_inventory
        self._fall_frame: tuple[float, dict, tuple[str, int, int, int], bool, bool] | None = None
        self._fall_start_y: float | None = None
        self._fall_landing_logged = False
        self._get_block_key: Optional[tuple] = None
        self._get_block_supports_use_cache: Optional[bool] = None
        self._active: set[str] = set()
        self._triggered: dict[str, float] = {}
        self._in_wall_stopped_episode: int | None = None
        self._last_y: Optional[float] = None
        self.session_error: Optional[str] = None
        self._last_err_msg: str = ""
        self._lower_melee_scan_at = -math.inf
        self._lower_melee_scan_cell: tuple[int, int, int] | None = None
        self._bed_wake_at = -math.inf
        self._err_repeat: int = 0
        self._last_frame: tuple | None = None
        self._quiet_frames = 0
        self._tick_no = 0
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _is_risk_state(self, st: dict) -> bool:
        cfg = self.config
        tod = _num_field(st, "time_of_day", 0.0) % 24000
        raw_food = st.get("food")
        low_food = (
            isinstance(raw_food, (int, float))
            and not isinstance(raw_food, bool)
            and float(raw_food) <= cfg.food_warn
        )
        return bool(
            not st.get("ready")
            or not st.get("alive", True)
            or not st.get("pos")
            or (cfg.night_start <= tod <= cfg.night_end and not self.state.is_in_sealed_shelter())
            or "nether" in (st.get("dimension") or "")
            or _num_field(st, "health", 20.0) <= cfg.hp_risk
            or low_food
            or st.get("nearest_hostile")  # /status reports hostiles within 24 blocks (§3.1).
            or _sleeping_overworld(st)
            or st.get("in_water")
            or st.get("submerged")
            or st.get("in_lava")
            or st.get("on_fire")
            or self.state.has_contact_fire(st)
            or st.get("on_ground") is not True
            or st.get("in_vehicle")
            or st.get("held_controls")
            or st.get("jumping")
            or st.get("busy") in _ACTIVE_RISK_ACTIONS
            or self.executor.active_action in _ACTIVE_RISK_ACTIONS
            or self.state.get_active_escape()
            or self.state.get_in_wall() is not None
            or self.state.in_safe_mode
            or self.state.support.get("risk")
            or any(self.state.get_risk_context().values())
        )

    def _update_pacing(self, wake: bool) -> None:
        st = self.state.st
        pos = st.get("pos")
        hp = _num_field(st, "health", 20.0)
        world = st.get("server"), st.get("dimension")
        prev = self._last_frame
        self._last_frame = (pos, hp, world)
        changed = prev is not None and (
            hp < prev[1] or world != prev[2]
            or (_move_position(pos) and _move_position(prev[0]) and math.dist(pos, prev[0]) > 0.05)
        )
        if wake or changed or self._is_risk_state(st):
            self._quiet_frames = 0
        else:
            self._quiet_frames += 1

    def _sealed_idle(self) -> bool:
        """Sealed shelter with nothing in flight: no skill action, no escape, no urgent intent."""
        return (self.executor.active_action not in _ACTIVE_RISK_ACTIONS
                and not self.state.get_active_escape()
                and (self.state.safety_intent or {}).get("severity") != "urgent"
                and self.state.is_in_sealed_shelter())

    def next_interval(self) -> float:
        if self.interval_s is not None:
            return self.interval_s
        if self._sealed_idle():
            card_hit('C-1525', '封好的洞里没有动作在跑，监视线程放慢到秒级并把取事件减半')
            return max(_SEALED_IDLE_INTERVAL_S, self.config.observer_min_interval_s)
        risky = self._quiet_frames < 2 or self._is_risk_state(self.state.st)
        return max(self.config.observer_min_interval_s,
                   self.config.poll_risk_s if risky else self.config.poll_safe_s)

    def _poll_events(self) -> bool:
        """Pull /events on this beat; a sealed idle shell halves the call rate (C-1525)."""
        if not self.state._events_booted:
            return True
        if self._sealed_idle():
            return self._tick_no % 2 == 0
        return self._quiet_frames < 2 or self._quiet_frames % 2 == 0

    def _get_block_uncached(self, pos: list[int], *, support_since: float | None = None) -> dict:
        if support_since is not None and (view := self.state.terrain_view) is not None:
            cell = tuple(pos)
            if block := view.blocks((cell,), need_harvest=False, sampled_since=support_since).get(cell):
                card_hit("C-485", "脚下支撑检查复用本拍区块段")
                return block
            view.note_fallback()
        fn = self.client.get_block
        if hasattr(fn, "_mock_calls"):
            supports_use_cache = _accepts_keyword(fn, "use_cache")
        else:
            key = (getattr(fn, "__func__", fn), getattr(fn, "__self__", None))
            if self._get_block_key != key or self._get_block_supports_use_cache is None:
                self._get_block_key = key
                self._get_block_supports_use_cache = _accepts_keyword(fn, "use_cache")
            supports_use_cache = self._get_block_supports_use_cache
        return fn(pos, use_cache=False) if supports_use_cache else fn(pos)

    @staticmethod
    def _support_corners(pos, under: list[int]):
        # 0.3 格半宽 + /status 一位小数的 0.05 舍入容差。中心格已单查。
        x, _, z = pos
        cx, by, cz = under
        for bx in range(math.floor(x - 0.35), math.floor(x + 0.35) + 1):
            for bz in range(math.floor(z - 0.35), math.floor(z + 0.35) + 1):
                if (bx, bz) != (cx, cz):
                    yield (bx, by, bz)

    def _reset_fall(self) -> None:
        self._fall_frame = None
        self._fall_start_y = None
        self._fall_landing_logged = False

    def _observe_fall(self, st: dict, at: float, vy: float | None, *, scope: tuple[str, int, int, int]) -> bool:
        if st.get("ready") is False or st.get("dimension_changing") or st.get("submerged"):
            self._reset_fall()
            return False
        previous = self._fall_frame
        y = st["pos"][1]
        last_y = y
        was_descending = False
        if previous is not None:
            last_at, last, last_scope, descending, confirmed = previous
            if scope != last_scope:
                self._reset_fall()
            elif at == last_at:
                # 缓存状态和动作回执不是新样本；不按监控循环次数累计。
                return st == last and confirmed
            else:
                last_y = last["pos"][1]
                was_descending = descending
        drop = last_y - y
        descending = st.get("on_ground") is False and (vy < 0 if vy is not None else drop > 0)
        ascending = vy > 0 if vy is not None else drop < -0.05
        if st.get("on_ground") is not False or ascending:
            self._fall_start_y = None
            self._fall_landing_logged = False
        elif descending and self._fall_start_y is None:
            self._fall_start_y = max(last_y, y)
        # §3.1: velocity 为格/秒，缺失时沿用相邻真实状态间的大幅落差兜底。
        fast = vy <= -0.25 if vy is not None else drop >= self.config.void_fall_delta
        confirmed = descending and (fast or was_descending)
        self._fall_frame = (at, st, scope, descending, confirmed)
        return confirmed

    def _check_fall_footprint(
        self, evidence: dict, name: str, *, world_bottom: bool, hp: object, support_since: float | None,
    ) -> None:
        from .skills.block_table import BLOCK_TABLE
        from .skills.items import is_clear_space
        from .skills.voxel_cache import has_batch_get_blocks

        if name == "void_air":
            evidence["risk"] = "脚下虚空空气(void_air)：疑似坠入虚空"
            return
        if name in _VOID_LAVA:
            evidence["risk"] = "下落路径有岩浆"
            return
        if world_bottom:
            evidence["risk"] = "接近世界底部(y<=-60)且脚下无实心支撑：疑似坠入虚空"
            return
        under, pos = evidence["pos"], evidence["status_pos"]
        unloaded_low = "接近虚空(y<=8)且未确认落点：疑似坠入虚空"
        if not name and pos[1] <= 8:
            evidence["risk"] = unloaded_low
            return
        columns = (tuple(under), *self._support_corners(pos, under))
        batch_supported = len(columns) > 1 and has_batch_get_blocks(self.client)
        incomplete = False
        checked: list[dict] = []
        if len(columns) > 1:
            evidence["aabb_checked"] = checked
        for dy in range(self.config.void_fall_probe_depth):
            # 每层先核对整个脚底覆盖范围内的危险，再接受支撑。
            cells = [(x, y - dy, z) for x, y, z in columns] if dy else columns
            to_read = cells if dy else cells[1:]
            batch = None
            if len(to_read) > 1 and batch_supported:
                if support_since is not None:
                    batch = self.client.get_blocks_batch(to_read, use_cache=False, support_since=support_since)
                else:
                    batch = self.client.get_blocks_batch(to_read, use_cache=False)
            if dy == 1:
                checked = evidence["below_checked"] = []
            landing = None
            for i, cell in enumerate(cells):
                try:
                    if not dy and not i:
                        block = evidence["block"]
                    else:
                        block = (self._get_block_uncached(list(cell), support_since=support_since)
                                 if batch is None else batch.get(cell, {}))
                except ApiError as err:
                    if err.code != "not_loaded":
                        raise
                    evidence["error"] = err.code
                    block = {}
                bname = str(block.get("name") or "").removeprefix("minecraft:")
                if dy or i:
                    checked.append({"pos": list(cell), "name": bname})
                if bname == "void_air" or bname in _VOID_LAVA:
                    evidence["risk"] = ("下落路径有虚空空气(void_air)" if bname == "void_air" else "下落路径有岩浆")
                    return
                props = block.get("properties") or {}
                info = BLOCK_TABLE.get(bname)
                if bname == "powder_snow":
                    height = 1.0  # Defer acceptance until the whole footprint has been checked.
                elif props.get("waterlogged") in (True, "true") or (info is not None and info.danger):
                    evidence["risk"] = f"下落路径有危险方块({bname})"
                    return
                elif bname in _FALL_WATER:
                    height = 1.0  # 保留水面缓冲；含水实体不是水面。
                elif info is None:
                    if pos[1] <= 8:
                        evidence["risk"] = unloaded_low
                        return
                    incomplete = True
                    continue
                elif (info.collision != "block" or is_clear_space(block)
                      or bname.endswith("_door") or props.get("open") in (True, "true")):
                    continue
                elif bname.endswith("_slab") and props.get("type") not in ("top", "double"):
                    height = 0.5
                else:
                    height = 1.0
                if landing is None:
                    landing = cell, bname, height
                    if not dy and i:
                        evidence["aabb_support"] = checked[-1]
            if landing is None:
                continue
            if incomplete:
                return  # An unobserved cell above the apparent landing can hide a hazard.
            cell, bname, height = landing
            if bname in _FALL_WATER:
                bx, by, bz = cell
                for above in range(dy + 1, 3):
                    cap = self._get_block_uncached([bx, by + above, bz], support_since=support_since)
                    if str(cap.get("name") or "").removeprefix("minecraft:") not in ("air", "cave_air"):
                        evidence["risk"] = "下落路径水面上方没有已确认的净空"
                        return
            start_y = max(pos[1], self._fall_start_y) if self._fall_start_y is not None else pos[1]
            drop = max(start_y - (cell[1] + height), 0.0)
            cushioned = False
            if bname == "powder_snow":
                armor = (self.state.inventory or {}).get("armor")
                feet = armor.get("feet") if isinstance(armor, Mapping) else None
                cushioned = (drop > 2.5 or not isinstance(feet, Mapping)
                             or str(feet.get("name") or "").removeprefix("minecraft:") != "leather_boots")
                if not cushioned:
                    card_hit("C-1392", "穿皮靴浅落细雪，按完整方块落点结算")
            damage = 0.0 if cushioned else max(drop - 3, 0.0)
            if not _move_coordinate(hp) or hp <= 0:
                if not cushioned:
                    evidence["risk"] = "血量未知，无法确认下落安全"
                    return
                health_after = None
            else:
                health_after = hp - damage
            evidence["fall_landing"] = {"pos": list(cell), "name": bname, "layers": dy + 1,
                                        "drop": drop, "damage": damage, "health_after": health_after}
            if cushioned:
                card_hit("C-1392", "确认细雪缓冲落差，不触发坠落抢占")
                card_hit("C-1375", "细雪落点无摔伤，不触发坠落抢占")
            elif damage > 0 and health_after <= 2:
                evidence["risk"] = f"预计落差 {drop:g} 格、落地后血量 {health_after:g}，不能安全落地"
            elif damage == 0 and health_after < self.config.void_fall_min_hp:
                card_hit("C-1375", "残血下落无摔伤，允许落到已确认的落点")
            return
        if not incomplete:
            evidence["risk"] = "脚下连续空气且正在下落：疑似坠落/深坑"

    def _check_support(self) -> None:
        s = self.state
        with s._lock:
            st, site, revision = s.st, s._support_site, s._support_revision
            at = s.status_at
            scope = (*s.world_scope(), s.connection_epoch)
            cached, edit = s.support, s._support_edit
            rc = s.risk_context
            guard = rc["void_guard"] or rc["near_void"]
        pos = st.get("pos")
        if site is None:
            self._last_y = None
            self._reset_fall()
            s._publish_support(revision, {})
            return
        y = float(pos[1])
        prev_y = self._last_y
        on_ground = st.get("on_ground")
        velocity = st.get("velocity")
        if isinstance(velocity, (list, tuple)) and len(velocity) == 3 and all(
            isinstance(component, (float, int)) and not isinstance(component, bool) and math.isfinite(component)
            for component in velocity
        ):
            # 落地所在 tick 仍可能有负的垂直位移。
            falling = on_ground is not True and velocity[1] < 0
            ascending = velocity[1] > 0
        else:
            velocity = None
            # 旧版本与传送后的空值仍可用相邻位置样本判断。
            falling = prev_y is not None and prev_y - y >= self.config.void_fall_delta
            ascending = prev_y is not None and y - prev_y > 0.05
        self._last_y = y
        confirmed_fall = self._observe_fall(st, at, velocity[1] if velocity is not None else None, scope=scope)
        # 潜行且仍在地面上（如搭桥探边准备放下一块）受原版潜行防坠保护，不把待放空气格误判为坠落
        if on_ground is True and st.get("sneaking") and not falling:
            s._publish_support(revision, {
                "pos": list(site[-1]),
                "status_pos": pos,
                "at": time.monotonic(),
                "sneak_edge": True,
            })
            return
        # 高风险区正常起跳上升瞬间（刚离地），不把起跳前的空气格误判为失重悬空
        if guard and on_ground is False and ascending:
            s._publish_support(revision, {})
            return
        if not guard and on_ground is not False:
            s._publish_support(revision, {})
            return
        # y-epsilon 正确处理整格顶面与半砖；空气只表示这一格无支撑，非“证明无限虚空”。
        under = list(site[-1])
        evidence: dict[str, Any] = {"pos": under, "status_pos": pos}
        # The bridge can report on_ground=False for stationary bots. Do not reuse
        # under an airborne bot if either position or physical velocity shows motion.
        still = not any(velocity or ()) and cached.get("status_pos") == pos
        if ((on_ground is True or still) and cached.get("pos") == under
                and (edit is None or not _edit_near_support(edit, site[-1]))):
            block = cached.get("block") or {}
            name = str(block.get("name", "")).removeprefix("minecraft:")
            if (name and name not in _VOID_NON_SOLID and name not in ("water", "flowing_water")
                    and not cached.get("risk") and not cached.get("error")
                    and time.monotonic() - cached.get("at", float("-inf")) < _SUPPORT_CACHE_TTL_S):
                evidence.update(block=block, at=cached["at"])
                s._publish_support(revision, evidence)
                return
        # Guard and confirmed falls reuse sections only within this probe.
        # Ordinary airborne probes can reuse a recent section; edits still invalidate it.
        view = s.terrain_view
        support_since = None
        if view is not None and self.client.cfg.block_cache_ttl_s > 0:
            support_since = view.now()
            if not guard and not confirmed_fall:
                support_since -= _SUPPORT_SECTION_REUSE_S
                card_hit("C-565", "常规离地支撑复查启用 0.35 秒区块段复用窗")
        try:
            try:
                block = self._get_block_uncached(under, support_since=support_since)
            except ApiError as err:
                if guard or err.code != "not_loaded" or y > 8:
                    raise
                evidence["error"] = err.code
                block = {}
            evidence["block"] = block
            name = str(block.get("name") or "").removeprefix("minecraft:")
            if guard and not confirmed_fall:
                if name in ("air", "cave_air", "void_air"):
                    # 玩家水平碰撞箱 0.6×0.6（半宽 0.3，叠加上 /status 一位小数四舍五入容差 0.05 → ±0.35）：
                    # 非潜行走过单格桥/窄边且服务端物理判定 on_ground=True 时，中心点可能落在相邻空气格，
                    # 需核对碰撞箱四角是否存在实心承重块，避免把正常贴边行走误判为悬空并误发 /stop。
                    has_aabb_support = False
                    if on_ground is True and not falling:
                        corners = self._support_corners(pos, under)
                        aabb_checked = []
                        for cx, cy, cz in corners:
                            cpos = [cx, cy, cz]
                            cb = self._get_block_uncached(cpos, support_since=support_since)
                            cname = str(cb.get("name", "")).removeprefix("minecraft:")
                            aabb_checked.append({"pos": cpos, "name": cname})
                            if cname and cname not in _VOID_NON_SOLID:
                                has_aabb_support = True
                                evidence["aabb_support"] = {"pos": cpos, "name": cname}
                                break
                        if aabb_checked:
                            evidence["aabb_checked"] = aabb_checked
                    if not has_aabb_support:
                        evidence["risk"] = "脚下空气：疑似无支撑/坠落，尚不能证明是虚空"
                elif not name:
                    evidence["risk"] = "高风险路径脚下方块未知"
            if not evidence.get("risk") and on_ground is False:
                world_bottom = y <= -60 and name in ("air", "cave_air", "") and not ascending
                if confirmed_fall or name == "void_air" or name in _VOID_LAVA or world_bottom:
                    self._check_fall_footprint(evidence, name, world_bottom=world_bottom,
                                               hp=st.get("health"), support_since=support_since)
                    if guard and not (evidence.get("risk") or evidence.get("fall_landing")):
                        evidence["risk"] = "高风险路径下落未确认安全落点"
        except ApiError as e:
            evidence["error"] = e.code
            if guard:
                evidence["risk"] = "高风险路径支撑查询失败，不能按安全处理"
        # 在 get_block 返回后打时间戳，防官方慢 RTT 下刚返回即超过 support_ttl_s
        evidence["at"] = time.monotonic()
        if (s._publish_support(revision, evidence) and not self._fall_landing_logged
                and not evidence.get("risk") and (landing := evidence.get("fall_landing"))
                and (health_after := landing["health_after"]) is not None):
            low_hp = health_after < self.config.void_fall_min_hp
            if low_hp and landing["damage"] > 0:
                label = "受伤后低血量落点"
                card_hit("C-1375", "落点已确认且摔伤后血量大于 2，记录警告而不抢占")
            elif not low_hp and (guard or landing["layers"] > _LEGACY_FALL_PROBE_DEPTH):
                label = "确认安全落点"
            else:
                return
            self._fall_landing_logged = True
            message = f"{label} {landing['pos']}，预计落差 {landing['drop']:g} 格、落地后血量 {landing['health_after']:g}"
            if not low_hp:
                card_hit("C-1342", message)
            self.executor.log(f"  [safety] {message}，不抢占")

    def _observe_lower_melee(self, st: dict) -> None:
        s = self.state
        landing_y = s.mine_landing_y(st)
        if not st.get("ready") or not needs_lower_melee_observation(st, landing_y=landing_y):
            return
        raw = st["nearest_hostile"]
        if not _dry_grounded(st) and raw["dist"] < max(_MINE_LANDING_CREEPER_GAP, self.config.creeper_urgent_dist):
            return  # Close threats must not wait for this extra scan.
        now = time.monotonic()
        cell = tuple(map(math.floor, st["pos"]))
        within_cooldown = now - self._lower_melee_scan_at < _MELEE_SCAN_AGE_S
        new_landing = landing_y is not None and _mob_name(raw) == "creeper" and cell != self._lower_melee_scan_cell
        if within_cooldown and not new_landing:
            return
        if s.get_in_wall() or s.has_contact_fire(st) or s.get_support().get("risk"):
            return
        if scan := _current_melee_scan(s, st, raw["dist"]):
            if now - scan.observed_at >= _MELEE_SCAN_AGE_S:
                card_hit("C-525", "静止且同一近战怪确认在脚下至少 3.5 格，监控延后复扫")
            return
        observe = getattr(self.client, "get_entities", None)
        if not callable(observe):
            return
        self._lower_melee_scan_at = now
        self._lower_melee_scan_cell = cell
        if within_cooldown:
            card_hit("C-1118", "新矿梯脚格不复用上一格的敌情观测节流")
        scope = s.world_scope()
        try:
            if _accepts_keyword(observe, "timeout"):
                payload = observe(radius=_MELEE_OBSERVATION_RADIUS, types=["hostile"], timeout=_MELEE_SCAN_AGE_S)
            else:
                payload = observe(radius=_MELEE_OBSERVATION_RADIUS, types=["hostile"])
        except ApiError:
            return  # Keep the original distance guard when geometry is unknown.
        rows = payload.get("entities") if isinstance(payload, dict) and payload.get("ready") is not False else None
        if isinstance(rows, list):
            s.record_entity_observation(scope, now, st["pos"], _MELEE_OBSERVATION_RADIUS, ("hostile",), rows)

    def _wake_threatened_sleeper(self) -> Optional[dict]:
        s = self.state
        st = s.st
        if not _sleeping_overworld(st):
            self._bed_wake_at = -math.inf
            return None
        if time.monotonic() - self._bed_wake_at < 1.0:
            return None
        from .skills.sleep_safety import find_occupied_bed, observe_bed_threat, wake_and_retreat

        sleeping_pos = tuple(st["pos"])
        scope = s.world_scope(), s.connection_epoch
        try:
            threat = observe_bed_threat(self.client, st)
            bed = find_occupied_bed(self.client, sleeping_pos) if threat else None
        except ApiError as exc:
            if exc.kind == FATAL:
                raise
            return None  # Don't suppress the ordinary status-based safety path.
        if bed is None:
            return None
        name, dist, pos = threat
        reason = f"卧床期间 {name} 逼近至 {dist:g} 格"

        def after_stop(ex):
            try:
                for _ in wake_and_retreat(ex, s, sleeping_pos, scope, bed, pos):
                    pass  # Executor records each emergency action.
            finally:
                end = s.st
                if ((s.world_scope(), s.connection_epoch) == scope
                        and end.get("ready") is True and end.get("alive") is not False):
                    if end.get("is_sleeping") is False:
                        self._bed_wake_at = time.monotonic()
                    elif end.get("is_sleeping") is True:
                        card_hit("C-1024", "尚未确认下床，下一安全轮询可继续唤醒")

        self.executor.emergency(reason, after_stop)
        return {"kind": "flee", "severity": "urgent", "why": reason, "hostile": name, "dist": dist}

    def tick(self, *, force_status: Optional[bool] = None) -> Optional[dict]:
        wake = self.state._take_safety_wake()
        self._tick_no += 1
        force = (self.continuous or wake) if force_status is None else force_status
        move = (
            getattr(self.executor, "_in_flight_move", None)
            if self.executor.active_action == "move_to" else None
        )
        self.state.refresh_status(self.client, force_network=force)
        self._observe_lower_melee(self.state.st)
        if move is not None:
            with self.state._lock:
                st = self.state.st
                at = self.state.status_at
                pos = st.get("pos") if st.get("ready") and st.get("busy") == "move_to" else None
        # 先处理致命状态，再查支撑与事件，避免慢请求延误已观察到的岩浆/缺氧抢占。
        hazard = self._dispatch(reconcile=False, inspect_sleep=True)
        self._check_support()
        hazard = self._dispatch(reconcile=True) or hazard
        self._update_pacing(wake)
        after_events = None
        # /events is pull-only (§3.6); keep the cursor unchanged on skipped frames.
        if self._poll_events():
            booted = self.state._events_booted
            events = self.state.drain(self.client)
            if booted and any(event.get("type") in ("hurt", "death", "spawn") for event in events):
                self._quiet_frames = 0
            after_events = self._dispatch(reconcile=False)
        hazard = after_events or hazard
        if move is not None:
            if (hazard and hazard["severity"] == "urgent") or self.state.get_active_escape():
                pos = None
            self.executor._stop_stalled_move(move, at, pos, st)
        if (self.refresh_inventory or self.continuous) and (self.state.inventory_dirty or not self.state.inventory):
            self.state.refresh_inventory(self.client)
        return hazard

    def _dispatch(self, reconcile: bool = True, *, inspect_sleep: bool = False) -> Optional[dict]:
        hazards = self.safety.hazards(self.state, client=self.client)
        if inspect_sleep and not any(
            h["kind"] in ("escape_lava", "surface", "in_wall", "void_risk", "douse") and h["severity"] == "urgent"
            for h in hazards
        ):
            if (wake_hazard := self._wake_threatened_sleeper()) is not None:
                return wake_hazard
        for hazard in hazards:
            if (
                hazard["kind"] == "heal"
                and self.executor.active_action in ("attack", "shoot")
                and not (getattr(self.state, "foraging_passive", False) and not _has_edible_food(self.state))
            ):
                hazard["severity"] = "urgent"
            elif (
                hazard["kind"] == "eat"
                and hazard.get("has_food")
                and self.executor.active_action in ("attack", "shoot")
            ):
                hazard["severity"] = "urgent"
        if hazards:
            self.state.set_safety_intent(hazards[0])
        else:
            cur_intent = getattr(self.state, "safety_intent", None)
            keep_event_intent = (
                isinstance(cur_intent, dict)
                and cur_intent.get("source") == "hurt_interrupt"
                and isinstance(cur_intent.get("expires_at"), (int, float))
                and time.monotonic() < float(cur_intent["expires_at"])
            )
            if not keep_event_intent:
                self.state.set_safety_intent(None)
        active_escape = self.state.get_active_escape()
        urgent = [
            h for h in hazards
            if h["severity"] == "urgent" and not _same_escape_kind(active_escape, h["kind"])
        ]
        keys = {h["kind"] for h in urgent if h["kind"] != "in_wall"}
        # 持续存在的危险不重新触发；解除后也要过冷静期，防止阈值抖动。
        if reconcile:
            self._active.intersection_update(keys)
        now = time.monotonic()
        fresh = [
            h for h in urgent
            if (
                h["episode"] != self._in_wall_stopped_episode if h["kind"] == "in_wall"
                else h["kind"] not in self._active
                and now - self._triggered.get(h["kind"], float("-inf")) >= self.config.stop_cooldown_s
            )
        ]
        if fresh:
            if (
                all(h["kind"] in ("void_risk", "heal") for h in fresh)
                and self.state.is_totem_trigger_armed()
                and self.state.consume_totem_trigger_suppression()
            ):
                return hazards[0] if hazards else None
            hazard = fresh[0]
            reason = "; ".join(f"{h['kind']}: {h.get('why', '')}" for h in fresh)
            def after_stop(ex):
                # 在成功 stop 后、逃生回调前锁存；逃生失败也不能重新循环急停。
                for h in fresh:
                    if h["kind"] == "in_wall":
                        self._in_wall_stopped_episode = h["episode"]
                    else:
                        self._active.add(h["kind"])
                        self._triggered[h["kind"]] = now
                if self.on_hazard:
                    return self.on_hazard(hazard, ex, self.state)
            self.executor.emergency(reason, after_stop)
        return hazards[0] if hazards else None

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            started = time.monotonic()
            session_backoff = 0.0
            try:
                bg_obs = getattr(self.client, "background_observation", None)
                ctx = bg_obs() if callable(bg_obs) else None
                if ctx is None or not (hasattr(type(ctx), "__enter__") and hasattr(type(ctx), "__exit__")):
                    ctx = contextlib.nullcontext()
                with ctx:
                    self.tick()
                self.session_error = None
                self._last_err_msg = ""
                self._err_repeat = 0
            except Exception as e:
                self._quiet_frames = 0
                code = e.code if isinstance(e, ApiError) else ""
                if code in ("not_connected", "death_loop_cooldown", "wrong_server"):
                    self.session_error = code
                    session_backoff = 3.0
                msg = str(e)
                if msg == self._last_err_msg:
                    self._err_repeat += 1
                    if self._err_repeat % 10 == 0:
                        self.executor.log(f"  [monitor] 轮询异常（重复×{self._err_repeat}）: {msg}")
                else:
                    self._last_err_msg = msg
                    self._err_repeat = 1
                    self.executor.log(f"  [monitor] 轮询异常: {msg}")
            # Start-to-start pacing, with no catch-up bursts after slow requests.
            wait_s = max(0.0, self.next_interval() - (time.monotonic() - started))
            if session_backoff or self.interval_s is not None:
                self._stop_ev.wait(max(wait_s, session_backoff))
            elif self.state._safety_wake.wait(wait_s):
                self._stop_ev.wait(max(0.0, self.config.observer_min_interval_s - (time.monotonic() - started)))

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, name="mcagent-safety-monitor", daemon=True)
        self._thread.start()

    def close(self, timeout: float = 3.0) -> None:
        self._stop_ev.set()
        self.state._wake_safety()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)


def _shrink(obj: Any, depth: int = 0) -> Any:
    """日志别把整包背包写进去。"""
    if depth > 3:
        return "..."
    if isinstance(obj, dict):
        return {k: _shrink(v, depth + 1) for k, v in list(obj.items())[:12]}
    if isinstance(obj, list):
        return [_shrink(v, depth + 1) for v in obj[:6]]
    if isinstance(obj, str) and len(obj) > 120:
        return obj[:120] + "…"
    return obj
