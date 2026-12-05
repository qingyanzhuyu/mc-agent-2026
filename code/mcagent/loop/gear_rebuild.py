"""Live equipment deficits and preparation views of the existing goal ledger."""
from dataclasses import replace
from weakref import WeakSet

from ..cardhit import card_hit
from ..runtime import is_night_shelter_window
from ..skills.camp_access import withdraw_requests
from ..skills.iron_gear import IRON_ARMOR, next_rebuild_armor
from ..skills.pick_budget import IRON_PICK_INGOTS, iron_pick_count, iron_pick_reserve
from ..skills.recipes import RECIPES
from ..skills.world_memo import memo_for
from .diamond_push import REINFORCE_IRON_ARMOR, diamond_milestone_reached, diamond_pick_available, diamond_pick_earned
from .objective_opportunities import first_diamond_precedes_lava, shiny_gear_completed
from .pick_restore import IRON_TOOLS_ADVANCEMENT
from .subgoals import effective_armor_points

GEAR_LABELS = {"iron_tools": "铁级镐", REINFORCE_IRON_ARMOR: "护甲", "prep_diamond_pickaxe": "钻石镐",
               "prep_spyglass": "望远镜"}
TRIAL_ENTRY = "minecraft_trials_edition"
_ARMOR_REBUILDING = WeakSet()


def trial_gear_gated(goal):
    return "trial_chambers" in goal.requires_landmarks and (
        goal.id == TRIAL_ENTRY or TRIAL_ENTRY in goal.prereq_goals
    )


def armor_rebuild_funded(state, item) -> bool:
    """C-1562: equip a carried piece, or craft only from iron already in the bag."""
    if state.count(item):
        return True
    cost = RECIPES[item].ingredients[0][1] + iron_pick_reserve(state, "iron_ingot")
    return state.count("iron_ingot") >= cost


def diamond_pick_rebuild_needed(state, completed, memo) -> bool:
    """C-1562: rebuild a diamond pick only when the next scoring step truly needs one."""
    from ..skills.nether_cast import cast_supplied
    from .goals import GOAL_MAP, PORTAL_OBSIDIAN_COUNT, is_goal_achieved, portal_frame_supplied

    if portal_frame_supplied(state):
        return False  # Frame stock and an igniter already open the nether.
    nether_done = is_goal_achieved(GOAL_MAP["enter_the_nether"], state, completed, memo=memo)
    if not nether_done and not memo.has_active_portal(dimension="overworld"):
        # mine_obsidian still needs a diamond-tier pick unless a witnessed cast route is stocked.
        return state.count("obsidian") < PORTAL_OBSIDIAN_COUNT and (
            first_diamond_precedes_lava(state, memo, completed) or not cast_supplied(state)
        )
    for gid in ("obtain_ancient_debris", "netherite_armor"):
        goal = GOAL_MAP[gid]
        if (not is_goal_achieved(goal, state, completed, memo=memo)
                and "prep_diamond_pickaxe" in goal.active_prereqs(state, completed)):
            return True
    return False


def earned_pick_target_redundant(goal_id, state, completed, memo=None) -> bool:
    """C-1562: an earned pick milestone is not a target while a working pick is in hand."""
    if state.inventory_dirty:
        return False
    if goal_id == "iron_tools":
        return IRON_TOOLS_ADVANCEMENT in completed and iron_pick_count(state) > 0
    if goal_id == "prep_diamond_pickaxe":
        world = memo if memo is not None else memo_for(state)
        earned = ("minecraft:story/mine_diamond" in completed or diamond_pick_earned(completed, world))
        if not earned or not iron_pick_count(state):
            return False
        if not diamond_pick_available(state) and first_diamond_precedes_lava(state, world, completed):
            card_hit("C-1608", "铁镐不能替代下界门前的钻石镐阶段")
            return False
        return True
    return False


def campaign_rebuild_goal(state, memo, completed, is_day):
    if (state.inventory_dirty or state.world_scope()[0] != "overworld" or is_day is not True
            or is_night_shelter_window(state.st)):
        return None
    had_diamond_pick = diamond_pick_earned(completed, memo)
    had_iron_armor = "minecraft:story/obtain_armor" in completed
    if not iron_pick_count(state):
        if state.death_epoch or IRON_TOOLS_ADVANCEMENT in completed or had_iron_armor or had_diamond_pick:
            return "iron_tools"
        return None
    armor = effective_armor_points(state)
    lost_armor = state.death_epoch or (had_iron_armor and not armor and not any(map(state.count, IRON_ARMOR)))
    armor_item = next_rebuild_armor(state)
    if armor_item is not None and state in _ARMOR_REBUILDING:
        return REINFORCE_IRON_ARMOR
    if armor_item is not None and lost_armor and armor < 6:
        if armor_rebuild_funded(state, armor_item):
            return REINFORCE_IRON_ARMOR
        card_hit("C-1562", "铁锭不够，重建不专门挖铁补甲")
    if not diamond_pick_available(state):
        craft_now = (armor >= 6 and (
            state.count("diamond") == 3
            or (memo.has_chest_stock(dimension="overworld")
                and any(available == 3 - state.count("diamond")
                        for _, _, _, available in withdraw_requests(state, {"diamond": 3})))))
        if (had_diamond_pick or craft_now) and diamond_pick_rebuild_needed(state, completed, memo):
            if first_diamond_precedes_lava(state, memo, completed) and not shiny_gear_completed(state, completed):
                card_hit("C-1608", "铁镐仍可用，保留钻石先做护体而不是先补钻石镐")
                return None
            return "prep_diamond_pickaxe"
        if had_diamond_pick:
            card_hit("C-1562", "已拿成就，跳过重造钻石镐")
    return None


def focus_gear_prerequisite(goal, state, memo, completed):
    if state.inventory_dirty:
        return None
    from .goals import GOAL_MAP, PORTAL_OBSIDIAN_COUNT, _trial_tunnel_opportunity, goal_landmarks_satisfied

    if goal.id == "enter_the_nether" and first_diamond_precedes_lava(state, memo, completed):
        return None  # Expand the normal armor-then-pick chain, not the standalone recovery view.

    if trial_gear_gated(goal):
        if goal.id == TRIAL_ENTRY and _trial_tunnel_opportunity(state, memo):
            return None  # Keep the verified short, covered detour.
        if not iron_pick_count(state):
            return "iron_tools"
        if effective_armor_points(state) < 6 and next_rebuild_armor(state):
            if (goal.id == TRIAL_ENTRY and state.world_scope()[0] == "overworld"
                    and diamond_milestone_reached(state, completed)
                    and goal_landmarks_satisfied(goal, memo, state=state)):
                return None  # Known noncombat entry (C-1159).
            return REINFORCE_IRON_ARMOR
    if goal.id in ("form_obsidian", "enter_the_nether") and not diamond_pick_available(state):
        if "prep_diamond_pickaxe" in goal.active_prereqs(state):
            return "prep_diamond_pickaxe"
        if ("form_obsidian" in goal.active_prereqs(state) and state.count("obsidian") < PORTAL_OBSIDIAN_COUNT
                and "prep_diamond_pickaxe" in GOAL_MAP["form_obsidian"].active_prereqs(state)):
            return "prep_diamond_pickaxe"
    if goal.id == "spyglass_at_parrot" and not state.count("spyglass"):
        return "prep_spyglass"
    return None


def rebuild_armor_spec(goal, state):
    item = next_rebuild_armor(state)
    if item is None:
        return goal
    cost = RECIPES[item].ingredients[0][1] + iron_pick_reserve(state, "iron_ingot")
    need = f"{item}>=1" if state.count(item) else f"iron_ingot>={cost}"
    missing = cost - state.count("iron_ingot")
    return replace(goal, skill_args=(("item", item), ("reinforce", True)), rebuild_armor=True,
                   prereq_goals=() if state.count(item) or missing <= 0 else ("prep_furnace",),
                   prereq_items=(need,), gather_fallbacks=(
                       (need, "smelt_iron", (("count", max(1, missing)), ("async_lease", False))),
                   ))


def recovery_stock_ready(goal, state):
    return (memo_for(state).has_chest_stock(dimension=state.world_scope()[0])
            and next(withdraw_requests(state, recovery_stock_requests(goal, state)), None) is not None)


def recovery_stock_requests(goal, state):
    """Finished gear first, then consumable stock; named withdrawals preserve restart-kit reserves."""
    if goal.id == "iron_tools":
        return {"iron_pickaxe": state.count("iron_pickaxe") + 1, "diamond_pickaxe": 1, "iron_ingot": IRON_PICK_INGOTS}
    if goal.id == REINFORCE_IRON_ARMOR and (item := next_rebuild_armor(state)):
        return {item: 1, "iron_ingot": RECIPES[item].ingredients[0][1] + iron_pick_reserve(state, "iron_ingot")}
    if goal.id == "prep_diamond_pickaxe":
        return {"diamond_pickaxe": state.count("diamond_pickaxe") + 1, "diamond": 3}
    if goal.id == "prep_spyglass":
        return {"spyglass": 1, "amethyst_shard": 1, "copper_ingot": 2}
    return {}


def record_rebuild_dispatch(state, gid):
    if gid == REINFORCE_IRON_ARMOR:
        _ARMOR_REBUILDING.add(state)


def observe_armor_rebuild(state):
    if state in _ARMOR_REBUILDING and not state.inventory_dirty and next_rebuild_armor(state) is None:
        _ARMOR_REBUILDING.discard(state)
