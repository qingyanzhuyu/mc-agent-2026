"""Classify objective-level absence, independently of local route/cooldown failures."""
from __future__ import annotations

from ..runtime import EnvBlocked, State
from ..skills.items import bare
from ..skills.t4_quick_exploits import CrafterChain
from ..skills.world_memo import STRUCTURE_FINGERPRINTS, GoalEnvRank, GoalEnvScope, WorldResourceMemo, memo_for
from .side_goal_prep import CRAFTER, dynamic_supplies

_ABSENCE_PREFIXES = {"visible_block", "visible_entity", "landmark", "biome", "structure"}
# Older skills report some scan misses as bare predicates, rather than visible_block/entity.
_ABSENCE_ALIASES = {
    "ancient_debris": "ancient_debris",
    "bastion_chest": "bastion_remnant",
    "decorated_pot": "decorated_pot",
    "end_ship_item_frame": "end_city|item_frame",
    "meadow_biome": "meadow",
    "nether_portal": "nether_portal",
    "piglin": "piglin",
    "blaze": "blaze",
    "wither_skeleton": "wither_skeleton",
}


def goal_env_scope(state: State) -> GoalEnvScope:
    # /status §3.1 supplies server + username. A death, reconnect, or round trip
    # between dimensions doesn't turn an already visited dimension into a fresh world.
    st = state.st
    dim = state.world_scope()[0]
    return str(st.get("server") or ""), str(st.get("username") or ""), dim


def absence_kinds(error: EnvBlocked) -> tuple[str, ...]:
    prefix, _, value = error.missing_predicate.partition(":")
    if prefix == "crafter_parts":
        names = value if error.wake_on == "inventory_changed" else ""
    elif error.wake_on in ("chunk_moved", "entity_seen", "site_seen"):
        names = value if prefix in _ABSENCE_PREFIXES else _ABSENCE_ALIASES.get(error.missing_predicate, "")
        if not names and error.missing_predicate in STRUCTURE_FINGERPRINTS:
            names = error.missing_predicate
    else:
        return ()
    return tuple(dict.fromkeys(bare(name) for name in names.split("|") if name))


def goal_env_rank(memo: WorldResourceMemo, scope: GoalEnvScope, goal_id: str, state: State) -> GoalEnvRank:
    return memo.goal_env_rank(scope, goal_id, supplied=lambda: (
        not state.inventory_dirty and (
            not CrafterChain.blocked(state)
            or goal_id == CRAFTER and bool(dynamic_supplies(goal_id, state, memo))
        )
    ))


def record_goal_env_failure(goal_id: str, state: State, error: EnvBlocked | None = None) -> bool:
    kinds = absence_kinds(error) if error is not None else ()
    return memo_for(state).record_goal_env_miss(
        goal_env_scope(state), goal_id, kinds, parts=bool(error and error.wake_on == "inventory_changed"),
    )


def goal_env_hold(goal_id: str, state: State) -> EnvBlocked | None:
    if goal_env_rank(memo_for(state), goal_env_scope(state), goal_id, state) != GoalEnvRank.BLOCKED:
        return None
    return EnvBlocked(
        "本局目标缺环境，等待退避结束或发现对应地标/方块",
        missing_predicate="goal_env_backoff", searched_volume="本局世界记忆", wake_on="site_seen",
    )
