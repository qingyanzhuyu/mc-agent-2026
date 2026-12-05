"""Match loop circuit breaker: observations, scoped holds, and escalation signals."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields
from math import dist, floor, inf, isfinite
from os import environ
from re import compile as regex

from ..cardhit import card_hit
from ..skills.declutter import _DROP_ALL

Chunk = tuple[str, int, int]
Point = tuple[float, float, float]

_RECEIPTS = frozenset({'move_to', 'dig', 'place', 'craft', 'attack', 'equip', 'window_act', 'window/act',
                       'interact', 'use_item', 'control', 'shoot', 'dismount', 'drop'})
_WAIT = frozenset({'shelter_wait', 'furnace_wait', 'death_cooldown_wait'})
# Ignore empty slot placeholders and routine byproducts the inventory policy always discards.
_NOT_ITEMS = _DROP_ALL | {'', 'air', 'cave_air', 'void_air'}


_CAUSE_NUMBER = regex(r"(?<![a-zA-Z_])-?\d+(?:\.\d+)?")
_MAX_LOOP_HOLD_S = 180.0
HELD_LOOP_WAKE = "held_loop"


def chunk_of(state) -> Chunk:
    dim = state.world_scope()[0]
    pos = state.st.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return dim, 0, 0
    return dim, floor(pos[0] / 16), floor(pos[2] / 16)


def failure_cause(code: str, reason: str) -> tuple[str, str]:
    return code, _CAUSE_NUMBER.sub("#", reason or code)


@dataclass(frozen=True, slots=True)
class BreakoutConfig:
    action_timeout_s: float = 90
    skill_hold_s: float = 300
    heartbeat_timeout_s: float = 180
    traceback_interval_s: float = 300
    failure_window_s: float = 300
    cycle_length: int = 6
    cycle_rounds: int = 4
    progress_distance: float = 16
    goal_hold_s: float = 600
    repeat_cycle_s: float = 600
    score_relocate_s: float = 1200
    score_landmark_s: float = 2700
    score_poll_s: float = 25
    relief_distance: int = 48
    relocate_min: int = 64
    relocate_max: int = 128
    route_budget_s: float = 90
    remedy_retry_s: float = 60
    isolation_s: float = 1
    edge_margin: int = 16
    small_moves: int = 3
    small_move_distance: float = 0.5
    flee_window_s: float = 30
    flee_count: int = 5
    melee_distance: float = 3
    retreat_hp: float = 6
    harmless_fall_hp_loss: float = 4
    harmless_fall_wait_s: float = 2

    @classmethod
    def load(cls) -> BreakoutConfig:
        values = {}
        for setting in fields(cls):
            key = f"MC_BREAKOUT_{setting.name.upper()}"
            parser = int if setting.type == "int" else float
            value = parser(environ.get(key, setting.default))
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{key} 必须为有限正数")
            values[setting.name] = value
        result = cls(**values)
        if not result.relief_distance <= result.relocate_min <= result.relocate_max <= 128:
            raise ValueError("破局距离必须按填充外迁、白天远迁下限、上限排序，最大 128 格")
        return result


class SkillWatchdog:
    def __init__(self, now: float, timeout_s: float):
        self.deadline = now + timeout_s
        self.timeout_s = timeout_s

    def observe(self, now: float, op: str, receipt: dict | None) -> None:
        if op in _WAIT or (op in _RECEIPTS and isinstance(receipt, dict)
                           and not receipt.get('interrupted_by') and receipt.get('ok', True) is not False):
            self.deadline = now + self.timeout_s

    def expired(self, now: float) -> bool:
        return self.timeout_s > 0 and now >= self.deadline


class BreakoutControl:
    def __init__(self, config: BreakoutConfig, incident):
        self.config = config
        self.incident = incident
        self._scope: Chunk | None = None
        self._anchor: Point | None = None
        self._flee_attempts: deque[float] = deque(maxlen=config.flee_count)
        self._flee_until = -inf
        self._flee_retry_after = -inf
        self._counts: dict[str, int] | None = None
        self._score: int | None = None
        self._score_at: float | None = None
        self._history = deque(maxlen=config.cycle_rounds * config.cycle_length)
        self._holds: dict[tuple[str, Chunk], float] = {}
        self._skills: dict[tuple[str, Chunk], float] = {}
        self._last_cycle = -inf
        self._pending: set[int] = set()
        self._plateau: set[int] = set()
        self._retry_after: dict[int, float] = {}
        self._repeat_relocate = False
        self._moves = 0

    def observe(self, now: float, scope: Chunk, pos: Point | None,
                counts: dict[str, int] | None, score: int | None) -> None:
        score_grew = score is not None and (self._score is None or score > self._score)
        if score_grew:
            self._score, self._score_at = score, now
            self._pending.discard(6)
            if not self._repeat_relocate:
                self._pending.discard(3)
            self._plateau.clear()
        new_item = counts is not None and self._counts is not None and any(
            name not in _NOT_ITEMS and count > self._counts.get(name, 0) for name, count in counts.items()
        )
        if (self._scope is None or scope[0] != self._scope[0]
                or (pos is not None and (self._anchor is None
                                         or dist(pos, self._anchor) >= self.config.progress_distance))):
            self._anchor = pos
            self._history.clear()
            self._moves = 0
            self._flee_attempts.clear()
            self._flee_until = -inf
            self._flee_retry_after = -inf
        self._scope = scope
        if counts is not None:
            self._counts = counts
        if score_grew or new_item:
            self._history.clear()
        if self._score_at is not None:
            for level, threshold in ((3, self.config.score_relocate_s), (6, self.config.score_landmark_s)):
                if threshold > 0 and level not in self._plateau and now - self._score_at >= threshold:
                    self._plateau.add(level)
                    self._raise(level, {'score': self._score, 'score_flat_s': now - self._score_at})

    def failure(self, now: float, goal: str, skill: str, cause: tuple[str, str], *, confirm=None) -> None:
        if self._scope is None or self._anchor is None:
            return
        c = self.config
        while self._history and now - self._history[0][0] > c.failure_window_s:
            self._history.popleft()
        if skill == 'night_shelter':
            # The same failed shelter route can be attempted under several strategic goals.
            goal = skill
        self._history.append((now, (goal, skill, cause)))
        entries = tuple(self._history)
        for length in range(1, min(c.cycle_length, len(self._history) // c.cycle_rounds) + 1):
            tail = [key for _, key in entries[-length * c.cycle_rounds:]]
            cycle = tail[:length]
            if tail != cycle * c.cycle_rounds:
                continue
            if confirm is not None:
                confirm()
                if tuple(self._history) != entries:
                    return  # Progress arrived after the previous sample.
            hold_s = min(c.goal_hold_s, _MAX_LOOP_HOLD_S)
            for gid, name, _ in cycle:
                if name == 'night_shelter':
                    self.hold_skill(now, name, self._scope, hold_s)
                    card_hit('C-1578', '避难回环只冷却 night_shelter，不挂起战略目标')
                else:
                    self._holds[gid, self._scope] = now + hold_s
            detail = {'chunk': self._scope, 'cycle': cycle, 'rounds': c.cycle_rounds}
            self._raise(2, detail)
            if now - self._last_cycle <= c.repeat_cycle_s:
                self._repeat_relocate = True
                self._raise(3, detail)
            self._last_cycle = now
            self._history.clear()
            return

    def move(self, start: Point | None, end: Point | None, op: str, *, blocked: bool = False) -> bool:
        if blocked:
            self._moves = self.config.small_moves
        elif start is not None and end is not None:
            self._moves = self._moves + 1 if dist(start, end) < self.config.small_move_distance else 0
        if self._moves >= self.config.small_moves:
            raised = 4 not in self._pending
            self._raise(4, {'chunk': self._scope, 'moves': self._moves, 'source': op})
            self._moves = 0
            return raised
        return False

    def flee(self, now: float, start: Point | None, end: Point | None, reason: str) -> None:
        if start is None or end is None or dist(start[::2], end[::2]) >= self.config.small_move_distance:
            self._flee_attempts.clear()
            self._flee_until = -inf
            return
        if now < self._flee_retry_after:
            return
        if ("水平位移不足" not in reason and "未找到可确认的安全退路" not in reason
                and "远距撤退未产生" not in reason):
            return
        window = self.config.flee_window_s
        while self._flee_attempts and now - self._flee_attempts[0] > window:
            self._flee_attempts.popleft()
        self._flee_attempts.append(now)
        if len(self._flee_attempts) >= self.config.flee_count and now >= self._flee_until:
            self._flee_until = now + window
            card_hit('C-1342', '破局阶梯 L5：同地逃跑反复无水平位移')
            self.incident(5, {'chunk': self._scope, 'attempts': len(self._flee_attempts)})

    def clear_flee(self, now: float, cooldown_s: float = 15.0) -> None:
        self._flee_attempts.clear()
        self._flee_until = -inf
        self._flee_retry_after = now + cooldown_s

    def flee_pending(self, now: float) -> bool:
        return now < self._flee_until


    def _raise(self, level: int, detail: dict) -> None:
        if level == 2 or level not in self._pending:
            card_hit('C-1342', f'破局阶梯 L{level} 触发')
            self.incident(level, detail)
        self._pending.add(level)

    def pending_level(self, now: float = inf, *, allow_landmark: bool = True) -> int | None:
        return next((level for level in (4, 6, 3, 2) if level in self._pending
                     and (level != 6 or allow_landmark) and now >= self._retry_after.get(level, -inf)), None)

    def retry_route(self, level: int, now: float) -> None:
        self._pending.add(level)
        self._retry_after[level] = now + self.config.remedy_retry_s

    def dispatched(self, level: int) -> None:
        self._pending.discard(level)
        self._retry_after.pop(level, None)
        if level in (3, 6):
            self._repeat_relocate = False
            self._pending.discard(2)
        if level == 6:
            self._pending.discard(3)

    def hold_skill(self, now: float, name: str, scope: Chunk, duration_s: float) -> None:
        key = name, scope
        self._skills[key] = max(self._skills.get(key, -inf), now + duration_s)

    def timed_out(self, now: float, name: str, scope: Chunk) -> None:
        self.hold_skill(now, name, scope, self.config.skill_hold_s)
        card_hit('C-1342', f'技能 {name} 无动作超时，按区块冷却')
        self.incident(0, {'skill': name, 'chunk': scope, 'timeout_s': self.config.action_timeout_s})

    def held_goals(self, now: float) -> set[str]:
        if not self._holds:
            return set()
        self._holds = {key: until for key, until in self._holds.items() if until > now}
        return {gid for gid, _ in self._holds}

    def goal_hold_remaining(self, goal_id: str, now: float) -> float:
        return max((until - now for (gid, _), until in self._holds.items() if gid == goal_id), default=0.0)

    def skill_held(self, name: str, scope: Chunk, now: float) -> bool:
        key = name, scope
        if self._skills.get(key, -inf) > now:
            return True
        self._skills.pop(key, None)
        return False

    def arrived(self, scope: Chunk) -> set[str]:
        released = {gid for gid, chunk in self._holds if chunk != scope}
        self._holds = {key: until for key, until in self._holds.items() if key[1] == scope}
        return released.difference(gid for gid, _ in self._holds)
