"""选目标的历史成功率与主线停滞时的支线轮换（只读判定，不改战术台账）。

规则战略原先只用「分数 / 预计耗时」比较目标，同一批做不成的支线每段都被重新选中
（近 400 段里 tactical_fishing 选 382 次、wax_on 选 220 次，失败大头是中途找吃的）。
本模块给战略层补三件事：

1. `GoalSuccessLedger`：按目标累计「选中次数 / 拿到次数」，用拉普拉斯平滑估计成功率，
   连败目标自然下沉。数据来自本局目标退出记录，可叠加 `goal_cost_table.json` 这类
   跨轮遥测（`episodes` / `hits`）；没有历史的目标准入率保持 1.0，不惩罚没试过的目标。
2. `is_side_goal` / `hungry_without_food`：支线分类与「饱食 <14 且无存粮」禁选支线。
3. `stalled_side_ready`：主线久滞时只轮换「能启动且所需地标 64 格内」的顺手支线。

本文件不调 `Executor`、不写文件、不产生动作；预算与轮换由 `StrategyOrchestrator` 记账。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

# 拉普拉斯平滑：未观测的 0 选 0 成不是 0% 也不是 100%，先验记 1 成 1 败。
LAPLACE_WINS = 1.0
LAPLACE_FAILS = 1.0
# 只有 ≥2 次完整退出记录才折算，单次失败不足以把目标钉死。
MIN_SELECTIONS = 2
# 主线停滞后的支线轮换参数。
MAINLINE_STALL_S = 45 * 60.0
STALLED_SIDE_LANDMARK_M = 64.0
STALLED_SIDE_MIN_BUDGET_S = 300.0
STALLED_SIDE_MAX_BUDGET_S = 480.0
STALLED_SIDE_ROTATE_S = 10 * 60.0
# 饱食低于此值且背包没有可吃食物时，不选任何支线。
HUNGRY_SIDE_MIN_FOOD = 14.0


@dataclass(frozen=True)
class SuccessStat:
    """单个目标的历史选中 / 拿到次数。"""

    selected: int = 0
    gained: int = 0

    @property
    def rate(self) -> float:
        return (self.gained + LAPLACE_WINS) / (self.selected + LAPLACE_WINS + LAPLACE_FAILS)


class GoalSuccessLedger:
    """本局目标退出台账：每次目标退出记一次选中，拿到分数/进度才记拿到。"""

    def __init__(self) -> None:
        self._selected: dict[str, int] = {}
        self._gained: dict[str, int] = {}

    def __bool__(self) -> bool:
        return bool(self._selected)

    def record_outcome(self, goal_id: str, *, gained: bool) -> None:
        if not goal_id:
            return
        self._selected[goal_id] = self._selected.get(goal_id, 0) + 1
        if gained:
            self._gained[goal_id] = self._gained.get(goal_id, 0) + 1

    def stat(self, goal_id: str, telemetry: Optional[Mapping[str, Any]] = None) -> SuccessStat:
        """本局记录 + 跨轮遥测（episodes/hits）合并后的计数。"""
        selected, gained = self._selected.get(goal_id, 0), self._gained.get(goal_id, 0)
        row = (telemetry or {}).get(goal_id)
        if isinstance(row, Mapping):
            selected += _as_count(row.get("episodes"))
            gained += _as_count(row.get("hits"))
        return SuccessStat(selected, min(gained, selected))

    def rates(self, telemetry: Optional[Mapping[str, Any]] = None) -> dict[str, float]:
        """返回有足够历史的目标成功率；样本不足的目标不出现，准入率按 1.0 处理。"""
        rates: dict[str, float] = {}
        for goal_id in dict.fromkeys((*self._selected, *(telemetry or {}))):
            stat = self.stat(goal_id, telemetry)
            if stat.selected >= MIN_SELECTIONS:
                rates[goal_id] = stat.rate
        return rates


def _as_count(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return max(0, value)
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    return 0


def is_side_goal(goal_id: str, *, side_trip: bool = False) -> bool:
    """得分支线（可选加分目标）；主线/核心/终局链不算。"""
    if side_trip:
        return True
    return goal_id not in _mainline_progression()


def _mainline_progression() -> frozenset[str]:
    from .diamond_push import POST_IRON_CORE_GOALS
    from .goals import CORE_MAINLINE_GOALS

    return CORE_MAINLINE_GOALS | POST_IRON_CORE_GOALS | frozenset({
        "obtain_armor", "sleep_in_bed", "lava_bucket",
        # 终局/下界推进不按「顺手支线」禁食，避免卡住正式通关链。
        "enter_the_end", "enter_end_gateway", "find_end_city", "follow_ender_eye",
        "find_fortress", "find_bastion", "obtain_blaze_rod", "loot_bastion",
        "obtain_ancient_debris",
    })


def hungry_without_food(state, status: Optional[Mapping[str, Any]] = None) -> bool:
    """饱食 <14 且背包没有任何可吃食物：此时支线必然被「找吃的」打断。"""
    st = state.st if status is None else status
    food = st.get("food")
    if type(food) not in (int, float) or not math.isfinite(float(food)):
        return False
    if float(food) >= HUNGRY_SIDE_MIN_FOOD:
        return False
    from .hunger_guard import carried_food

    return not carried_food(state)


def stalled_side_ready(
    goal, state, status: Mapping[str, Any], memo, *, registry: Optional[dict] = None,
) -> bool:
    """主线久滞时可轮的支线：技能能启动，且所需地标/路线在 64 格内。"""
    from .side_target_gate import _cannot_start, _in_hand_evidence, _route_blocked

    if _cannot_start(goal, state, registry):
        return False
    if _in_hand_evidence(goal, state, memo):
        return True
    return not _route_blocked(goal, state, status, memo, distance_cap=True)
