"""战略根目标中不能靠展开补料步骤解决的运行时门槛。"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping

from ..cardhit import card_hit
from ..skills.combat_scene import MIN_COMBAT_HEALTH

if TYPE_CHECKING:
    from .goals import GoalSpec

# 仅登记使用 combat_scene.gate_reason 默认生命下限的叶技能。
_COMBAT_ACTIONS = {
    "deflect_skeleton_arrow": "挡箭",
    "hunt_mob": "猎怪",
    "shoot_mob": "射箭",
    "fire_crossbow": "弩射",
}


def objective_opportunity_reason(goal: GoalSpec, status: Mapping[str, Any]) -> str:
    action = _COMBAT_ACTIONS.get(goal.skill)
    if action is None:
        return ""
    health = status.get("health")
    if type(health) in (int, float) and math.isfinite(health) and health < MIN_COMBAT_HEALTH:
        card_hit("C-316", f"低血量挂起 {goal.id}，不展开其前置")
        return f"当前生命不足 {MIN_COMBAT_HEALTH:g} 点，暂不切入{action}"
    return ""
