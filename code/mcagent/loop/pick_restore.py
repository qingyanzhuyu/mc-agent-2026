"""Inventory recovery for a previously earned iron-pick milestone."""
from dataclasses import replace

from ..cardhit import card_hit
from ..skills.iron import carried_iron_input_count
from ..skills.iron_gear import iron_pick_lost
from ..skills.pick_budget import IRON_PICK_INGOTS
from ..skills.world_memo import memo_for
from .diamond_push import DIAMOND_READINESS_GOALS, REINFORCE_IRON_ARMOR

IRON_TOOLS_ADVANCEMENT = "minecraft:story/iron_tools"
PICK_RESTORE_PRIORITY = 100  # Ahead of the post-iron and diamond phase priorities.
_PICK_CONSUMERS = DIAMOND_READINESS_GOALS | {"obtain_armor", "lava_bucket", "deflect_arrow"}


def iron_pick_restore_needed(state, goals, completed_advs, *, target_ids=(), memo=None):
    if not iron_pick_lost(state, completed_advs):
        return False
    if "iron_tools" in target_ids:
        return True

    from .gear_rebuild import campaign_rebuild_goal
    from .goals import _resolve_is_day, check_item_expr, is_goal_achieved

    for goal in goals:
        gid = goal.id
        if gid == REINFORCE_IRON_ARMOR and not target_ids and campaign_rebuild_goal(
            state, memo if memo is not None else memo_for(state), completed_advs, _resolve_is_day(state),
        ) == "iron_tools":
            return True
        if gid not in _PICK_CONSUMERS or is_goal_achieved(goal, state, completed_advs, memo=memo):
            continue
        if gid == "mine_diamond":
            return True  # The in-inventory diamond proxy was already checked above.
        if gid in DIAMOND_READINESS_GOALS:
            if any(skill == "mine_diamond" and not check_item_expr(state, requirement)
                   for requirement, skill, _ in goal.for_state(state).gather_fallbacks):
                return True
        elif gid == "obtain_armor" and goal.skill == "craft_iron_gear":
            card_hit("C-1343", "原 C-1298：已取得的铁镐损失，先补镐再制甲")
            return True
        elif gid == "deflect_arrow" and not state.count("shield") and state.count("iron_ingot") <= IRON_PICK_INGOTS:
            return True
        elif gid == "lava_bucket" and not state.count("bucket"):
            world = memo if memo is not None else memo_for(state)
            if world.query("lava_source", dimension=state.world_scope()[0]):
                return True
    return False


def iron_pick_restore_spec(goal, state):
    """A planning view of iron_tools: restore the held item, don't award the score twice."""
    missing = IRON_PICK_INGOTS - state.count("iron_ingot")
    prereqs = ()
    if missing > 0:
        raw_ready = carried_iron_input_count(state) >= missing
        prereqs = ("prep_furnace",) if raw_ready else ("upgrade_tools", "prep_furnace")
    return replace(
        goal, score=0, done_advancements=(), done_items=goal.held_items,
        prereq_goals=prereqs,
        gather_fallbacks=tuple(
            (need, skill, (("count", missing), ("async_lease", False))) if skill == "smelt_iron" else (need, skill, args)
            for need, skill, args in goal.gather_fallbacks if skill != "smelt_iron" or missing > 0
        ),
    )
