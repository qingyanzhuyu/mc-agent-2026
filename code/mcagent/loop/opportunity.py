"""Wake predicates for missing encounters and work sites. No API reads here."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

from ..cardhit import card_hit
from ..skills.combat import hunt_encounter_seen, solo_hunt_seen
from ..skills.combat_scene import KILL_MOB, SOLO_HUNT_DISTANCE
from ..skills.first_hunt import first_hunt_hint, tunnel_hunt_seen
from ..skills.items import bare
from ..skills.mine_return import mine_exit_recovery_active, mine_exit_pick_recovery_cooling
from ..skills.observations import CachedTerrain
from ..skills.survival_farm import animal_pair_seen, pair_observation_types, planting_opportunity_seen
from ..skills.survival_fish import cast_water_seen
from ..skills.surface_return import return_pending
from ..skills.t2_overworld import (
    FISHING_TARGET_MISSING, bucket_fish_seen, fish_observation_types, fishing_stance_safe, fishing_water_anchor_seen,
)
from ..skills.voxel_cache import voxel_cache_for
from ..skills.world_memo import memo_for
from .goals import is_goal_achieved, is_goal_stopped_out, normalize_goal_ids

OBSERVATION_WAKES = ("entity_seen", "site_seen")


def choose_open_hunt_priority(rules, state, status, *, night_only=False, max_distance=SOLO_HUNT_DISTANCE):
    from .policy import PlanDecision

    if (state.inventory_dirty or status.get("food", 20) <= 14 or state.get_recent_hurt(max_age_s=3.0)
            or return_pending(state) or mine_exit_recovery_active(state) or mine_exit_pick_recovery_cooling(state)
            or not solo_hunt_seen(state, status, night_only=night_only, max_distance=max_distance)):
        return None
    target = bare((status.get("nearest_hostile") or {}).get("name"))
    goals = ("deflect_arrow", "kill_a_mob") if night_only and target == "skeleton" and state.count("shield") else (
        "kill_a_mob",
    )
    for gid in goals:
        goal = rules.ledger_map.get(gid)
        if (goal is None or goal not in rules.active_goals or gid in rules._abandoned_goals
                or gid in rules._hub_suspensions or rules._block_for_goal(goal, state)
                or is_goal_achieved(goal, state, rules.completed_advancements)
                or is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed)):
            continue
        args = goal.args_dict
        if gid == "kill_a_mob":
            if KILL_MOB in state.completed_advancements or bare(args.get("target", "any")) not in ("any", target):
                continue
            args.update(solo_only=True, solo_range=max_distance, target=target)
        if skill := rules._try_make(goal.skill, args, state):
            rules._last_selected_goal_id = gid
            if gid == "kill_a_mob":
                card_hit("C-1617", f"派发 {target} 落单首杀，进场复核 {status['nearest_hostile']['dist']:g} 格目标")
            if night_only:
                card_hit("C-1234", f"安全层未判紧急，先复核夜间近场 {gid}")
            else:
                card_hit("C-510", "新鲜实体观测提示落单近战怪，先验证安全迎击再考虑夜间避险")
            return PlanDecision(skill, "rule", "就地复核首次战斗机会，不追击群怪", goal_work_for=gid)
    return None


def guarded_hunt_skill(rules, state, status, *, tunnel=False):
    gid = "kill_a_mob"
    goal = rules.ledger_map.get(gid)
    if (goal is None or goal not in rules.active_goals or gid in rules._abandoned_goals
            or gid in rules._hub_suspensions or state.inventory_dirty
            or (rules.target_goal and not rules._autonomous_target and gid not in normalize_goal_ids(rules.target_goal))
            or not first_hunt_hint(state, status, bare(goal.args_dict.get("target", "any")))
            or (tunnel and not tunnel_hunt_seen(state, status))
            or rules._block_for_goal(goal, state)
            or is_goal_achieved(goal, state, rules.completed_advancements)
            or is_goal_stopped_out(goal, rules.ep_goal_fails, rules.ep_goal_elapsed)):
        return None
    return rules._try_make(goal.skill, {**goal.args_dict, "guarded_only": True}, state)


def choose_guarded_hunt(rules, state, status, *, tunnel=False):
    from .policy import PlanDecision

    if skill := guarded_hunt_skill(rules, state, status, tunnel=tunnel):
        rules._last_selected_goal_id = "kill_a_mob"
        card_hit("C-1343", "原 C-1298：派发安全原地首杀现场复核")
        return PlanDecision(skill, "rule", "复核封口窗口、矿道单敌或白天燃烧僵尸", goal_work_for="kill_a_mob")
    return None


def _landmarks(state, target):
    memo, dim = memo_for(state), state.world_scope()[0]
    return frozenset((kind, cell) for kind in target.split("|") if kind
                     for cell in memo.landmarks(kind, dimension=dim))


@dataclass(frozen=True)
class OpportunityWait:
    missing: str
    radius: int
    after: float
    first_kill: bool = False
    landmark_baseline: frozenset[tuple[str, tuple[int, int, int]]] | None = None
    solo_range: int | None = None

    @classmethod
    def for_failure(cls, error, skill, state):
        kind, _, target = error.missing_predicate.partition(":")
        return cls(error.missing_predicate, skill.args.get("radius", 32), time.monotonic(),
                   first_kill=skill.name == "hunt_mob" and skill.args.get("drop") == "none",
                   solo_range=skill.args["solo_range"] if skill.name == "hunt_mob" and skill.args.get("solo_only") else None,
                   landmark_baseline=_landmarks(state, target) if kind == "landmark" else None)

    def entity_types(self):
        kind, _, target = self.missing.partition(":")
        if kind == "safe_hostile":
            return ("hostile",)
        if kind == "reachable_pair":
            return pair_observation_types(target)
        if self.missing in (FISHING_TARGET_MISSING, "visible_block:water"):
            return fish_observation_types()
        return ()

    def is_ready(self, state, status):
        origin = status.get("pos")
        if (status.get("ready") is not True or status.get("alive") is not True
                or not isinstance(origin, (list, tuple)) or len(origin) != 3
                or not all(type(v) in (int, float) and math.isfinite(v) for v in origin)):
            return False
        kind, _, target = self.missing.partition(":")
        if self.landmark_baseline is not None:
            fresh = bool(_landmarks(state, target) - self.landmark_baseline)
            if fresh:
                card_hit("C-1078", "新末地门证据解除原地缺环境挂起")
            return fresh
        if (self.missing == FISHING_TARGET_MISSING and fishing_stance_safe(state, status)
                and fishing_water_anchor_seen(state, status, memo_for(state))):
            card_hit("C-1205", "未冷却水域线索解除战术捞鱼的观察挂起")
            return True
        terrain = CachedTerrain(voxel_cache_for(state), status.get("dimension") or "overworld")
        if self.missing == "reachable_open_water":
            return cast_water_seen(terrain, status, self.after)
        if kind in ("reachable_wheat_seeds", "reachable_planting_site"):
            return planting_opportunity_seen(terrain, state, status, self.missing, self.after)
        if self.missing == "visible_block:water":
            # This is the missing bucket fill input, not the rod skill's open-water predicate.
            has_source = not state.inventory_dirty and state.count("water_bucket") > 0
            if not has_source:
                has_source = bool(terrain.cache.observed_positions(
                    ("water",), dimension=terrain.dimension, origin=origin, radius=min(self.radius, 32), after=self.after,
                ))
            if not has_source:
                return False
        types = self.entity_types()
        if not types:
            return False
        for scan in state.recent_entity_observations(after=self.after):
            if scan.types and scan.types.isdisjoint(types) and not (kind == "reachable_pair" and "animal" in scan.types):
                continue
            # Never merge sightings from different requests into a pair or a pack.
            if kind == "safe_hostile":
                return hunt_encounter_seen(terrain, state, status, scan, target, first_kill=self.first_kill,
                                           solo_range=self.solo_range)
            if kind == "reachable_pair":
                return animal_pair_seen(terrain, state, status, scan.rows, target)
            return bucket_fish_seen(terrain, status, scan.rows, self.radius)
        return False
