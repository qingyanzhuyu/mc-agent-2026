"""战略与战术选目标时的运行时门槛；技能执行前仍会重新观测。"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from ..cardhit import card_hit
from ..runtime import Replan
from ..skills.combat import HuntMob, _allowed_vanilla_hostiles
from ..skills.combat_scene import (
    MIN_COMBAT_HEALTH, _aim, _hostile_pack_size, _hostiles_near, _hostiles_near_target, _live_hostile,
)
from ..skills.items import bare
from ..skills.sightline import feet_pos
from ..skills.survival_camp import SleepInBed, _sleep_window
from ..skills.survival_farm import BreedAnimal, _ANIMAL_RADIUS, _FEEDS, _WHEAT, _baby
from ..skills.t2_overworld import CatchAquaticMob, _FISH_SPECIES

if TYPE_CHECKING:
    from ..runtime import State
    from ..skills.world_memo import WorldResourceMemo
    from .goals import GoalSpec


# Piggyback on the existing overworld roadside read, not on menu construction.
OBJECTIVE_ENTITY_TYPES = ("hostile", *_FEEDS, *_FISH_SPECIES)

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


def local_entity_or_sleep_reason(
    goal: GoalSpec, state: State, status: Mapping[str, Any], memo: WorldResourceMemo,
) -> str:
    if goal.id == "sleep_in_bed" and goal.skill == SleepInBed.name:
        if reason := SleepInBed.blocked(state):
            return reason
        if status.get("is_sleeping") is not True:
            try:
                _sleep_window(status)
            except Replan as exc:
                return str(exc)
        return ""

    breed = goal.id == "breed_an_animal" and goal.skill == BreedAnimal.name
    fish = goal.id == "tactical_fishing" and goal.skill == CatchAquaticMob.name
    hunt = goal.id == "kill_a_mob" and goal.skill == HuntMob.name
    if not (breed or fish or hunt):
        return ""

    origin = None
    if status.get("ready") is True and status.get("alive") is not False:
        try:
            origin = feet_pos(status)
        except Replan:
            pass
    rows = memo.recent_objective_entities(state.world_scope(), max_age_s=12 if hunt else 50) if origin else ()
    if breed:
        species = goal.args_dict.get("animal", "auto")
        by_species: dict[str, list[dict]] = {}
        has_unfed_pair = False
        for row in rows:
            name = bare(row.get("name"))
            if (name not in _FEEDS or (species != "auto" and name != species) or row.get("type") != "animal"
                    or _baby(row) or row.get("in_love") is True
                    or type(row.get("health")) not in (int, float) or row["health"] <= 0
                    or math.dist(origin, row["pos"]) > _ANIMAL_RADIUS):
                continue
            peers = by_species.setdefault(name, [])
            if any(peer["id"] != row["id"] and math.dist(peer["pos"], row["pos"]) <= 6 for peer in peers):
                foods = _FEEDS[name]
                if foods[0] == _WHEAT or any(state.count(food) >= 2 for food in foods):
                    return ""  # Only the seed route can gather its own feed after finding the pair.
                has_unfed_pair = True
            peers.append(row)
        return "附近的成对动物缺少对应饲料" if has_unfed_pair else "附近没观察到成对动物"
    if fish:
        radius = goal.args_dict.get("radius", CatchAquaticMob.params["radius"].default)
        if any(bare(row.get("name")) in _FISH_SPECIES and math.dist(origin, row["pos"]) <= radius for row in rows):
            return ""
        return "附近没有观察到可捞的鱼"

    nearest = status.get("nearest_hostile") or {}
    dist = nearest.get("dist")
    if origin is None or type(dist) not in (int, float) or not 0 <= dist <= 10.5:
        return "附近没观察到落单的敌对生物"
    try:
        allowed = _allowed_vanilla_hostiles()
    except Replan as exc:
        return str(exc)
    target = bare(goal.args_dict.get("target", "any"))

    def allowed_name(name: str) -> bool:
        return name in allowed and (name != "creeper" if target == "any" else name == target)

    for row in rows:
        if (_live_hostile(row) and allowed_name(bare(row.get("name")))
                and 2 <= math.dist(origin, _aim(row)) <= 10
                and not _hostiles_near(rows, row["id"], origin)
                and not _hostiles_near_target(rows, row)
                and _hostile_pack_size(rows, row["pos"]) < 3):
            return ""
    # /status provides a coarse candidate between scans; only the live skill can
    # confirm isolation and a safe retreat when full entity evidence is missing.
    if not rows and 2 <= dist <= 10 and allowed_name(bare(nearest.get("name"))):
        return ""
    return "附近没观察到落单的敌对生物"


def chain_opportunity_reason(
    chain: Sequence[GoalSpec], state: State, status: Mapping[str, Any], memo: WorldResourceMemo,
) -> str:
    """检查尚未满足的前置和根目标，不将瞬时机会缺失写入失败台账。"""
    for node in reversed(chain):
        reason = objective_opportunity_reason(node, status) or local_entity_or_sleep_reason(node, state, status, memo)
        if reason:
            root = chain[-1]
            if node is root:
                return f"{root.id}: {reason}"
            return f"{root.id}: 前置「{node.title}」：{reason}"
    return ""
