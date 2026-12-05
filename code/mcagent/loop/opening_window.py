"""开局前 10 分钟：先把原木→工作台→木镐→石镐走完，夜里也给补木让路。

依据（C-1555）：12-04 多开新号，hs9_38705 夜里开局第 8 秒补木失败后躲夜 270 秒，
天亮再补木已不是"开局窗口"里的第一优先；新号 10 分钟内拿不到木镐/石镐就是 0 分。
本模块只做只读判定与一次性重试记账，派发仍走 policy 的 gather_wood / craft_gear。
"""
from __future__ import annotations

from collections.abc import Mapping
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..skills.items import best_pickaxe
from ..skills.night_shelter import hostile_clear, safe_for_night_work

OPENING_PLAY_S = 600.0
OPENING_LOGS = 4
OPENING_NIGHT_CLEARANCE = 16.0
RETRY_GAP_S = 30.0
MAX_NIGHT_ATTEMPTS = 2

_STARTED: WeakKeyDictionary = WeakKeyDictionary()
_NIGHT_WOOD: WeakKeyDictionary = WeakKeyDictionary()


def played_s(state) -> float:
    """本号本次进程的累计在役秒数（新号 = 从连上开始计）。"""
    start = _STARTED.get(state)
    if start is None:
        start = _STARTED[state] = monotonic()
    return max(0.0, monotonic() - start)


def opening_window(state) -> bool:
    return played_s(state) < OPENING_PLAY_S


def _short_of_first_pick(state) -> bool:
    from .starter_skills import total_logs

    return best_pickaxe(state) is None and total_logs(state) < OPENING_LOGS


def record_night_wood_attempt(state) -> None:
    record = _NIGHT_WOOD.get(state)
    if record is None or record.get("scope") != state.world_scope():
        record = _NIGHT_WOOD[state] = {"scope": state.world_scope(), "at": monotonic(), "count": 0}
    record["at"] = monotonic()
    record["count"] = int(record.get("count", 0)) + 1


def night_wood_retry(state, st: Mapping) -> bool:
    """夜里第一次近场补木失败后，开局窗口内只要 16 格无敌怪就再试一次。

    只在真的派发过 gather_wood 之后成立（有记录、间隔 ≥30s、总数不超过 2 次），
    不改变"没有尝试过就不去砍树"的原有夜间避险优先级。
    """
    record = _NIGHT_WOOD.get(state)
    if record is None or record.get("scope") != state.world_scope() or not opening_window(state):
        return False
    if int(record.get("count", 0)) >= MAX_NIGHT_ATTEMPTS:
        return False
    if monotonic() - float(record.get("at", 0.0)) < RETRY_GAP_S:
        return False
    if not _short_of_first_pick(state) or state.is_in_sealed_shelter():
        return False
    if st.get("on_ground") is False or not hostile_clear(st, OPENING_NIGHT_CLEARANCE):
        return False
    if not safe_for_night_work(state, st, clear_dist=OPENING_NIGHT_CLEARANCE):
        return False
    card_hit("C-1555", "开局 10 分钟内夜间补木失败后 16 格无敌，允许再砍一次原木")
    return True
