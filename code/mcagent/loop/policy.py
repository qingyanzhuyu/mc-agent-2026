"""规划层入口：`PlanDecision`、`RulePlanner`（性价比排序与战术展开器）与薄分派 `CampaignPlanner`。

战略编排与异步预取已拆分至 `strategy.py` 与 `strategy_async.py`；`CampaignPlanner.select()` 按 `mode` 与 `strategy` 分派。
"""
from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cache
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterator, Mapping, Optional

from ..cardhit import card_hit
from ..planner import skill_choice
from ..planner.llm import LLMClient
from ..planner.objective import Objective, campaign_tier_exclusions
from ..planner.scheduler import DecisionScheduler
from ..runtime import (
    OXYGEN_FULL, EnvBlocked, Replan, Safety, State, _inv_fingerprint,
    effective_hostile_flee_dist, has_equipped_armor, in_dusk_food_window, is_mine_night_window, safety_proximity_hostile,
)
from ..skills import REGISTRY, Skill, bind_args, make
from ..skills import base as skill_base
from ..skills import camp_plan as _camp_plan
from ..skills.aquatic_swim import fishing_surface_override
from ..skills.brake_remedies import RemedyCondition
from ..skills.camp_access import restart_deposit_site, withdraw_requests, withdraw_targets
from ..skills.camp_base import NETHER_BACKUP_MODE
from ..skills.camp_field import FIELD_STASH_MODE, field_work_blocker, inventory_full_recent, inventory_pressure
from ..skills.combat import HuntMob, HuntStanceBlocked
from ..skills.combat_scene import SOLO_HUNT_DISTANCE
from ..skills.combat_scene import gate_reason as combat_gate_reason, has_new_ground_support
from ..skills.copper_smelt import copper_work_candidates
from ..skills.corpse_recovery import defer_corpse_for_safety
from ..skills.declutter import PRESSURE_SLOTS
from ..skills.deep_dark import GOALS as DEEP_DARK_GOALS
from ..skills.diamond_branch import can_resume_primary_diamond_branch
from ..skills.diamond_camp import at_camp, camp_kit_block, diamond_camp
from ..skills.diamond import (
    DIAMOND_ARMOR_ORDER, MineDiamond, _already_has_gear, diamond_craft_hold_released,
    diamond_stance_retry_remaining, nearby_deep_diamond_shaft,
    pending_diamond_retry,
)
from ..skills.expedition import VILLAGE_HANDOFF, OverworldExpedition, village_lead
from ..skills.escape import (
    CoveredWaterRetreat, covered_water_recovery_pending, open_water_shore_available, open_water_surface_cooling,
    review_in_wall_retry, shore_flee_deferred,
)
from ..skills.field import SOLID_SURFACE_STANCE
from ..skills.furnace_lease import FurnaceLease, best_fuel_for
from ..skills.iron import (
    SmeltIron, departure_iron_lease, has_active_iron_lease, has_ready_iron_lease,
    mine_fuel_log_shortfall, mine_fuel_stock_requests,
)
from ..skills.iron_gear import EARLY_IRON_GEAR, IRON_ARMOR, CraftIronGear, iron_pick_lost, opening_iron_armor
from ..skills.iron_lava import surface_lava_waits_for_dawn
from ..skills.items import AIR, PICKAXE_ORDER, PLACEABLE_BLOCKS, bare, best_axe, best_pickaxe
from ..skills.landmark_nav import (
    SURFACE_LAVA_MIN_Y, LandmarkRouteBlocked, landmark_route_cooling, landmark_travel_ready,
)
from ..skills.mine_return import (
    is_in_known_mine, mine_exit_pick_backoff_remaining, mine_exit_pick_recovery_cooling,
    mine_exit_pick_request, mine_exit_recovery_active, remember_mine_exit_block,
    mine_pick_prep_item,
)
from ..skills.mine_shelter import (
    KIND as MINE_SHELTER, MINE_WORK_MIN_FOOD, can_seal_mine, mine_needs_dusk_resupply, mine_night_site,
    mine_shelter_retreat, mine_work_candidates, mine_work_scope, shallow_mine_exit_ready,
)
from ..skills.mine_spider import close_spider_candidate
from ..skills.mining import WATER_BLOCKS, night_mine_pick_ready
from ..skills.nether import BuildAndEnterPortal, MineObsidian
from ..skills import nether_open
from ..skills.nether_mining import obsidian_cast_missing_buckets, obsidian_work_hint, underground_obsidian_lead
from ..skills.nether_portal import (
    NETHER_BLAST_BLOCK_MIN, NETHER_FOOD_MIN, NETHER_FOOD_REQUIREMENT,
    first_touch_entry_ready, nether_blast_block_shortfall, nether_entry_achieved,
    nether_block_requirement, nether_optional_gear_missing, nether_preflight_item, nether_preflight_missing,
    nether_preflight_ready,
)
from ..skills.nether_portal_recovery import needs_surface_portal_cast
from ..skills.nether_cast import cast_supplied
from ..skills.nether_return import NetherBail, ReturnToOverworld, overworld_resupply_needed, overworld_return_needed
from ..skills.night_furnace import NightFurnaceFailure, held_iron_furnaces, local_iron_furnaces
from ..skills.night_mine_branch import COVERED_MINE_STAIR, NEARBY_BRANCH_ORE, NightMineBranch
from ..skills.night_mine_entry import (
    SURFACE_MINE_ENTRY_DIRECTION, NightMineEntry, NightShelterDescent, pending_night_diamond,
)
from ..skills.barren_migration import RelocateBarrenArea
from ..skills.breakout import BreakoutTerrain
from ..skills.night_shelter import (
    BURY_MODE, NightShelter, NightShelterLandingBlocked, NightShelterSiteBlocked, hostile_clear,
    DEEP_MINE_WORK_CLEARANCE, deep_sealed_mine,
    is_night_pickaxe_window, is_night_shelter_window, night_respawn_eligible,
    pending_shelter_entry, safe_for_night_work,
    shelter_at_stance, shelter_entry_falling, shelter_entry_in_column, shelter_hazard, shelter_hunger_critical,
    shelter_exit_needs_pick, shelter_exit_pick_work_safe,
    should_open_shelter, stalled_cover_recovery_pending,
    _CAP_BLOCK_ORDER,
)
from ..skills.ocean_departure import DepartOceanSpawn, OceanDepartureBlocked
from ..skills.pick_budget import (
    IRON_PICK_INGOTS, PRE_MINE_LOG_EQUIV, bucket_kit_priority, iron_pick_count, iron_pick_entries,
    iron_pick_replacement_due, iron_pick_replacement_urgent, iron_pick_restock, iron_pick_status,
    pre_mine_wood_equivalent,
)
from ..skills.safety_escape import BlockReader, EmergencyEscape, surface_escape_required
from ..skills.recipes import RECIPES, _ingredient_items
from ..skills.scout_recovery import SCOUT_EXIT_LIMIT, scout_pit_recovery_available, scout_trapped
from ..skills.shelter_descent import COVERED_MINING_STAIR, deep_covered_mine_entry
from ..skills.shelter_site import ShelterTerrainBlocked
from ..skills.shelter_work import (
    NIGHT_FALLBACK_COBBLE_CAP,
    night_pickaxe_target, shelter_descent_ready, shelter_furnace_craft_ready, shelter_mining_allowed,
    shelter_mining_safety_pause, shelter_mining_spent, shelter_mining_suspended, shelter_score_craft_candidates,
    shelter_work_candidates,
)
from ..skills.sightline import STATION_EYE_REACH, block_cell, eye_to_block_dist, feet_pos
from ..skills.spawn_shelter import (
    BuildSpawnShelter, near_complete_shelter_offer, near_complete_shelter_ready, nearby_spawn_refuge,
    shelter_resume_paused,
)
from ..skills.surface_return import (
    ReturnToSurface, can_make_local_pick, has_usable_pick, is_underground, remember_underground, return_pending,
    defer_pending_return, landing_retry_remaining, return_deferred, route_retry_remaining, safety_retry_remaining,
    confirmed_surface, surface_confirmation,
)
from ..skills.survival_camp import SleepInBed, bed_preparation, bed_reclaim_ready, has_existing_bed
from ..skills.string_gather import GatherString
from ..skills.survey import SurveyIsland
from ..skills.survival import _on_ground
from ..skills.survival_farm import _feeding_route, wheat_seed_search_ready
from ..skills.survival_food import (
    COOK_ONLY_COOLDOWN_KEY,
    FOOD_RESERVE_LOW_WATER,
    FOOD_RESTORE,
    FOOD_SOURCE_SCAN_RADIUS,
    FOOD_SOURCE_STARTUP_WINDOW_S,
    PASSIVE_FOOD_MOBS,
    TWO_DAY_FOOD_RESTORE,
    FoodSourceWait,
    GatherFood,
    can_prepare_food_furnace,
    cooked_food_count,
    cooked_food_restore,
    effective_food_restore,
    food_hunt_stance_ready,
    food_reserve_label,
    has_ready_food_lease,
    inventory_food_restore,
    raw_meat_count,
)
from ..skills.t4_quick_exploits import DecoratedPotSherds
from ..skills.village_run import VillageDeparturePaused, village_departure_hold
from ..skills.wool_hunt import bed_shears_funded, nearby_wool_top_up
from ..skills.world_memo import ALL_LOG_BLOCKS, format_memo_summary, memo_for
from ..skills.canopy_escape import can_rework_canopy
from . import subgoals as subgoals_mod
from . import brake_ledger
from .canopy_recovery import choose_night_canopy_descent, reopen_shelter_after_canopy_descent
from .idle_filler import FILLER_MIN_COOLDOWN_S, HEALTH_RECOVERY_WAKES, choose_held_loop_work, choose_idle_work
from .bed_dispatch import (
    BedWindowPause, SleepWait, choose_bed_priority, choose_home_priority, choose_sleep_priority, choose_spawn_bed_priority,
)
from .chest_supply import material_requests, smelting_requests, wood_requests
from .context import DecisionContext, ObjectiveRecord, count_pending_landmark_goals, is_daytime
from .diamond_push import (
    DIAMOND_GEAR_PHASES, FULL_DIAMOND_ARMOR, REINFORCE_IRON_ARMOR, SMALL_GOALS,
    POST_IRON_CORE_GOALS, diamond_milestone_reached, underground_side_work,
    diamond_departure_supply, diamond_pick_available, diamond_pick_earned, golem_opportunity_ready,
    diamond_push_ready, diamond_stock_quota, diamond_survival_ready, iron_armor_earned, iron_armor_upgrade,
    is_protection_upgrade,
    next_core_gear_upgrade,
    observe_diamond_pick,
)
from .breakout_control import HELD_LOOP_WAKE, BreakoutControl, chunk_of
from .breakout_dispatch import choose_breakout, choose_breakout_defense, choose_breakout_pit_work, isolated_breakout_hostile
from .flee_retry import (
    flee_hostile_isolated, flee_stall_active, stalled_counter_mode, stalled_counter_target, stalled_flee_ready,
    take_flee_fallback_reason,
)
from .floating_surface import FloatingSurfaceBudget
from .gear_rebuild import (GEAR_LABELS, campaign_rebuild_goal, diamond_pick_rebuild_needed, earned_pick_target_redundant,
                           focus_gear_prerequisite, observe_armor_rebuild,
                           record_rebuild_dispatch, recovery_stock_requests)
from .gear_table_wait import GearTableBlocked, gear_table_block
from .goal_chest import chain_chest_fill, goal_chest_fill
from .goal_environment import goal_env_hold, record_goal_env_failure
from .goals import (
    CORE_MAINLINE_GOALS, FIRST_IRON_GOALS, FIRST_IRON_TERMINAL_GOALS,
    DEFAULT_CAMPAIGN_STAGES, GOALS, GOAL_MAP, HUB_DOWNSTREAM_THRESHOLD, OFFICIAL_CAMPAIGN_STAGES,
    IRON_OR_BETTER_PICKS,
    PICKAXE_PREP_GOAL, PORTAL_ARMOR_RETRY_S, PORTAL_CHAIN_GOALS, PORTAL_OBSIDIAN_COUNT,
    STONE_OR_BETTER_PICKS, GoalPlanStep, GoalSpec,
    check_item_expr, compute_hub_goal_ids, day_bed_prep_ready, diagnose_goal_gap, effective_goal_cost,
    end_entry_priority, end_goal_bypasses_iron, eval_item_expr,
    first_iron_can_sleep, first_iron_needs_food,
    gear_preparation_view,
    goal_opportunity_available,
    is_goal_achieved, is_goal_stopped_out, is_prereq_satisfied, normalize_goal_ids, rank_actionable_goals,
    obsidian_pick_ready, portal_cast_needs_ignition, portal_frame_supplied, resolve_active_goals,
)
from .hunger_guard import choose_carried_food, choose_hunger_guard
from .mine_cooldown import MINE_RETRY_WAKE, MineRetry, earlier_mine_retry, in_mine_retry_location
from . import opening_window
from .night_mine_work import _pending as _night_mine_goal_pending, mine_supply_candidates
from .night_prep import (
    FOOD_RECHECK_S, FOOD_RECHECK_WAKE, FoodSearchBudget, choose_critical_food, choose_dawn_departure_scout,
    choose_day_food, choose_food_prep, choose_food_scout, choose_food_survey, choose_hungry_pit_handoff,
    choose_stalled_food_relocation, critical_food_shortage, day_food_handoff_due, day_food_opportunistic,
    daytime_food_shortage, food_sensitive_departure, try_relocation_skill,
)
from .objective_opportunities import (
    BREED_PAIR_MISSING, chain_opportunity_reason, enchant_inputs_ready, first_diamond_precedes_lava,
    lodestone_chest_supply, lodestone_inputs_ready, opening_iron_nearby,
)
from .opportunity import (
    OBSERVATION_WAKES, OpportunityWait, choose_guarded_hunt, choose_open_hunt_priority, guarded_hunt_skill,
)
from .pick_restore import iron_pick_restore_needed
from .post_diamond import (
    ENCHANT_TABLE_OBSIDIAN_COUNT, choose_post_diamond_preparation, needs_enchanting_table,
    obsidian_work_evidence, post_diamond_daytime_recheck, post_diamond_field_ready,
)
from .surface_stock import SurfaceWoodRefill
from .side_goal_prep import DYNAMIC_SUPPLY_SKILLS
from .reserve import ReservationBook, bind_reservation_book
from .routine_explore import ROUTINE_EXPLORE_WAKE, RoutineExploreBudget
from .shelter_yield import DayShelterYield, record_shelter_yield
from .side_iron import furnace_worksite
from .subgoals import item_available, tool_ready
from .starter_skills import (
    CRAFT_TABLE_WORKSITE, NIGHT_LOCAL_FURNACE_WORKSITE, NIGHT_LOCAL_PICK_WORKSITE,
    CraftGear, CraftTableStanceBlocked,
    GatherWood, MineStone, NightStarterStoneBlocked, ScoutIsland, StoneSiteBlocked,
    PROTECTED_ZONES, best_food, can_afford_gear, eat_threat_reason, has_known_table, total_cobble, total_logs, total_planks,
    has_starter_axe, missing_starter_kit, same_scout_recovery_area, starter_kit_stone_shortfall,
    starter_pick_wood_ready,
)
from .wood_canopy import CanopyLogRouteBlocked
from .wood_migration import can_swim, choose_barren_migration, record_barren_failure, water_entry_locked, wooded_radar

if TYPE_CHECKING:
    from .strategy import StrategyOrchestrator

STRATEGIES: tuple[str, ...] = ("legacy", "rule", "llm")
_SAFETY_INTENT_DEFAULT_TTL_S: float = 15.0
_ESCAPE_INTENT_KINDS = frozenset({"flee", "douse", "escape_lava", "lava", "void_risk"})
_CLOSE_HOSTILE_DIST = 6.0
_CRITICAL_ESCAPE_HP = 4.0
_HURT_RECEIPT_TTL_S = 1.0
_SURVIVAL_SWORDS: tuple[str, ...] = ("stone_sword", "iron_sword", "diamond_sword", "netherite_sword")
_PRE_MINE_WOOD_SKILLS = frozenset({"mine_stone", "smelt_iron", "mine_diamond"})
_NIGHT_RESPAWN_EXPOSED_SKILLS = frozenset({"gather_wood", "scout_island", "survey_island", "mine_stone"})
_LOW_FOOD_LOCAL_WORK = frozenset({"mine_stone"})
_PICKUP_STACK_ITEMS = {
    "smelt_iron": ("raw_iron",),
    "mine_diamond": ("diamond",),
    "mine_stone": ("cobblestone", "cobbled_deepslate"),
    "gather_wood": ALL_LOG_BLOCKS,
}
_ORE_PICKUP_SPACE_PREDICATES = frozenset({"iron_pickup_space", "inventory:space", "inventory_full"})
_GATHER_FOOD_SPACE_SCOPE = "survival:gather_food:inventory_space"
_PRE_MINE_WOOD_MAX_BACKOFF_S = 30.0
_LOW_HP_SHIELD_THRESHOLD = 12.0
_FIRST_IRON_SURVEY_AFTER = 2
_FIRST_IRON_RELOCATE_BACKOFF_S = 30.0
_NIGHT_DIAMOND_IRON_WAIT_S = 12.0
_NIGHT_RECHECK_WAKE = "night_safety_recheck"
_NIGHT_RECHECK_S = 4.0
_IDLE_RECHECK_S = 15.0  # Short wake so a bare idle re-enters selection within one 15s observation beat.
_SURFACE_IRON_WAIT_S = 25.0
_IRON_LEASE_WAKE = "iron_lease_ready"
_IRON_RESERVE_COSTS = {
    item: dict(RECIPES[item].ingredients)["iron_ingot"] for item in (*IRON_ARMOR, "shield")
}
_OBSIDIAN_CAST_BUCKETS = "obsidian_cast_buckets"
_BUCKET_INGOTS = dict(RECIPES["bucket"].ingredients)["iron_ingot"]
DEFAULT_HUB_COOLDOWN_S: float = 180.0
DEFAULT_HUB_WAKE_MOVE_DIST: float = 32.0
DEFAULT_HUB_MAX_RESTARTS: int = 8
_CORE_HUB_GOALS = frozenset({"prep_wood", "mine_stone", "upgrade_tools", "smelt_iron"})
_FAST_RECOVERY_GOALS = _CORE_HUB_GOALS | CORE_MAINLINE_GOALS
_SIDE_REVIVE_DELAY_S = 600.0
_SIDE_REVIVE_MOVE_DIST = 48.0
_CORE_HUB_COOLDOWN_S = 60.0
# Former thresholds; used only to mark when C-148 avoids a stop that would have fired.
_C148_OLD_FAILURE_LIMITS = {
    "smelt_iron": 4, "iron_tools": 3, "mine_diamond": 4, "prep_diamond_pickaxe": 3,
    "form_obsidian": 3, "enter_the_nether": 2,
}
_C148_OLD_HARD_BUDGETS = {"mine_diamond": 420.0, "form_obsidian": 240.0, "enter_the_nether": 120.0}
DEFAULT_RECON_INTERVAL_S: float = 900.0
DEFAULT_RECON_INITIAL_DELAY_S: float = 300.0
_WOOD_STOCK_RETRY_S = 90.0
_WOOD_STOCK_RETRY_MOVE = 16.0
_WOOD_STOCK_RETRY_ASCENT = 8.0
_ENV_BLOCK_WAKE_DIST = 24.0
_ENV_BLOCK_TTL_S = 120.0
_FOCUSED_ENV_RELOCATION_LIMIT = 8
_AUTONOMOUS_ENV_RELOCATION_LIMIT = 6
_PIT_FOOD_WAKE_ITEMS = (*FOOD_RESTORE, "kelp", "hay_block", "wheat")
_ROUTINE_EXPLORE_PER_GOAL_CELL = 2
_ROUTINE_EXPLORE_GOAL_STREAK_LIMIT = 6
_IDLE_UNSTICK_WAKES = frozenset({"chunk_moved", "cell_or_inventory_changed", "pit_exit_or_inventory_changed"})
_IDLE_UNSTICK_AFTER_S = 45.0
_IDLE_UNSTICK_WINDOW_S = 300.0
_ENV_BLOCK_MAX_CELLS = 16
_OBSERVATION_COOLDOWN_S = 600.0
_SMALL_GOAL_ENV_FAIL_LIMIT = 2
_SMALL_GOAL_ENV_COOLDOWN_S = 300.0
_HUNT_GOAL_PREFIX = HuntMob.goal.partition("{")[0]
_SURFACE_TRIP_SKILLS = frozenset({"brush_archaeology", OverworldExpedition.name, "catch_aquatic_mob"})
_SURFACE_SKILLS = frozenset({
    "gather_wood", "scout_island", "survey_island", "gather_food", "plant_seed", "breed_animal",
    "build_spawn_shelter", "night_shelter", "sleep_in_bed", "manage_camp_chest", "catch_fish",
    "tame_animal", "harvest_honey_wax", "trade_villager", "gather_enchant_book_material",
    DepartOceanSpawn.name, RelocateBarrenArea.name,
    *_SURFACE_TRIP_SKILLS,
})
_OUTWARD_EXPLORATION = frozenset({ScoutIsland.name, SurveyIsland.name, OverworldExpedition.name})
MINE_RETURN_WAKE = "mine_exit_route_changed"

# These failures rule out the current stance, not the entire chunk.
_LOCAL_ENV_PREDICATES = frozenset({"mine_exit_route", "safe_night_shelter_site"})
# Newer stance/worksite recovery paths keep their existing cell and inventory wake.
_STANCE_ENV_PREDICATES = frozenset({
    "safe_scout_route", "reachable_log_route", "safe_placement_site:crafting_table",
    "dry_wood_shore", "wood_across_water",
    "shelter_pick_durability", "covered_mining_face", "covered_station:crafting_table",
    "covered_station:furnace", "station_ready:furnace",
    COVERED_MINING_STAIR, NIGHT_LOCAL_PICK_WORKSITE,
    SOLID_SURFACE_STANCE, NEARBY_BRANCH_ORE,
    _camp_plan.CAMP_CHEST_ACCESS,
})
_ENV_WAKE_ITEMS = {
    "exposed_iron": ("raw_iron", "raw_iron_block", "iron_ingot"),
    "mine_exit_route": (*PICKAXE_ORDER, *PLACEABLE_BLOCKS),
    "safe_night_shelter_site": (*PICKAXE_ORDER, *_CAP_BLOCK_ORDER, *_camp_plan.PLANK_ITEMS),
    "station_ready:crafting_table": (
        "chest", "crafting_table", *_camp_plan.PLANK_ITEMS,
        *(item for plank in _camp_plan.PLANK_ITEMS
          for item in _ingredient_items(RECIPES[plank].ingredients[0][0])),
    ),
    _OBSIDIAN_CAST_BUCKETS: ("bucket", "water_bucket", "lava_bucket", "iron_ingot", "obsidian"),
}
_NIGHT_PICK_WORKSITE_ITEMS = (
    "crafting_table", "stick", "bamboo", "cobblestone", "cobbled_deepslate", "blackstone",
    *ALL_LOG_BLOCKS, *_camp_plan.PLANK_ITEMS,
)


@dataclass
class PlanDecision:
    skill: Optional[Skill]
    source: str          # "rule" | "llm" | "llm_fallback_rule" | "focus" | "idle" | "idle_filler"
    reason: str
    llm_ms: Optional[float] = None
    llm_attempts: int = 0
    llm_errors: tuple[str, ...] = ()
    prompt_tokens: int = 0
    completion_tokens: int = 0
    environment_recovery: bool = False
    stop_episode: bool = False
    objective: Optional[Objective] = None
    objective_source: Optional[str] = None
    objective_trigger: Optional[str] = None
    cooldown_blocked: bool = False
    blocked_goal_id: Optional[str] = None
    safety_escape: bool = False
    cooldown_remaining_s: Optional[float] = None
    routine_fallback: bool = False
    objective_deferred: bool = False  # 避险、返表或有明确唤醒条件的等待；不记为战术展开失败。
    idle_wake_on: Optional[str] = None
    env_stalled: bool = False
    routine_goal_explore_exhausted: bool = False
    goal_work_for: str | None = None
    brake_safety_return: bool = False
    brake_relocation: tuple[brake_ledger.Response, brake_ledger.Relocation] | None = None
    filler: bool = False
    work_budget_s: Optional[float] = None
    focused_env_relocation: bool = False
    low_food_local_work: bool = False
    night_mine_surface_hold: bool = False  # Elective surface trip deferred; not a shelter/safety hold.

    @property
    def mine_recovery(self) -> bool:
        return self.idle_wake_on in (MINE_RETURN_WAKE, _IRON_LEASE_WAKE) or (
            self.skill is not None and self.skill.name == ReturnToSurface.name
        )


def _safe_mode_idle(state: State, reason: str) -> PlanDecision:
    remaining = min(10.0, max(2.0, state.safe_mode_remaining))
    card_hit("C-1352", "safe_mode 驻留按剩余冷却短期复核")
    return PlanDecision(None, "idle", reason, idle_wake_on="cooldown", cooldown_remaining_s=remaining)


def _mine_retry_decision(retry: MineRetry) -> PlanDecision:
    gid, remaining = retry
    return PlanDecision(
        None, "idle", f"留在矿道等待 {gid} 采矿线短冷却",
        cooldown_blocked=True, blocked_goal_id=gid, cooldown_remaining_s=remaining,
        idle_wake_on=MINE_RETRY_WAKE,
    )


def _wait_for_mine_retry(state: State, retry: Optional[MineRetry]) -> Optional[PlanDecision]:
    return _mine_retry_decision(retry) if retry is not None and in_mine_retry_location(state) else None


@dataclass
class _CloseFight:
    dimension: Optional[str]
    hp: float
    attempted_escape: bool = False
    retry_pending: bool = False
    retry_used: bool = False


def _close_hostile(hostile: Any) -> bool:
    dist = hostile.get("dist") if isinstance(hostile, Mapping) else None
    return isinstance(dist, (int, float)) and not isinstance(dist, bool) and 0 <= dist <= _CLOSE_HOSTILE_DIST


def _flee_intent_disproved(state: State, st: dict, hostile: dict, raw) -> bool:
    reported = st.get("nearest_hostile")
    if (not isinstance(reported, Mapping) or not reported or state.get_support().get("risk")
            or state.get_recent_hurt(max_age_s=4.0)
            or isinstance(raw, Mapping) and (raw.get("hurt_triggered") or raw.get("source") == "hurt_interrupt")):
        return False
    if not hostile:
        return True
    # Screening may uncover a different, distant entity rather than return an empty snapshot.
    if (reported.get("id"), reported.get("name")) == (hostile.get("id"), hostile.get("name")):
        return False
    name = bare(hostile.get("name"))
    dist = hostile.get("dist")
    return type(dist) in (int, float) and dist >= max(_CLOSE_HOSTILE_DIST, effective_hostile_flee_dist(state, name))


def _reports_unreturned_underground(message: str) -> bool:
    return "underground_not_returned" in message or ("地下" in message and any(reason in message for reason in (
        "未返表", "未能返表", "未确认返表", "未回到地表", "无可通行的返程路线", "未沿主矿井返回地表",
    )))


def _needs_surface_food(food: float, hp: float) -> bool:
    return food <= 14.0 or hp < 16.0


def _clear_state_safety_intent(state: State) -> None:
    setter = getattr(state, "set_safety_intent", None)
    if callable(setter):
        setter(None)
    else:
        state.safety_intent = None


def _armor_points_of(state: State) -> float:
    raw = state.snapshot().get("armor_points", 0.0)
    status_armor = 0.0
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        status_armor = max(0.0, float(raw))

    # Only count confirmed equipment (§3.2); chest and torso denote the same slot.
    armor = None if state.inventory_dirty else state.inventory.get("armor")
    inventory_armor = 0.0
    if isinstance(armor, Mapping):
        for piece in (armor.get("head"), armor.get("chest") or armor.get("torso"),
                      armor.get("legs"), armor.get("feet")):
            if isinstance(piece, Mapping):
                count = piece.get("count", 1)
                if type(count) in (int, float) and count >= 1:
                    inventory_armor += subgoals_mod._armor_points_for_item(piece.get("name"))
    if inventory_armor > status_armor:
        card_hit("C-461", f"穿戴护甲值补足状态缺报（{status_armor:g}→{inventory_armor:g}）")
    return max(status_armor, inventory_armor)


def _at_overworld_mine_surface(state: State, st: Mapping[str, Any]) -> bool:
    dim = str(st.get("dimension") or "overworld").removeprefix("minecraft:").strip().lower() or "overworld"
    pos = st.get("pos")
    if dim != "overworld" or not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return False
    y = pos[1]
    return (
        isinstance(y, (int, float)) and 58.0 <= y < math.inf
        and not state.is_in_sealed_shelter() and not is_underground(state)
    )


def _night_recovery_allowed(state: State, st: Mapping[str, Any]) -> bool:
    return (is_night_shelter_window(st) and st.get("on_ground") is True and best_food(state) is not None
            and safe_for_night_work(state, st, clear_dist=12.0, min_hp=10.0))


def _night_shelter_reason(state: State) -> Optional[str]:
    """返回地表避险原因；贴脸敌怪和液体险情先交给逃生层。"""
    st = state.snapshot()
    if st.get("ready") is False or st.get("alive") is False:
        return None
    if not is_night_shelter_window(st):
        return None
    if any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire")):
        return None
    if state.is_in_sealed_shelter() or is_underground(state):
        return None
    pos = st.get("pos")
    if isinstance(pos, (list, tuple)) and len(pos) >= 2:
        try:
            if float(pos[1]) < 50.0:
                return None
        except (TypeError, ValueError):
            pass
    hostile = st.get("nearest_hostile") or {}
    if isinstance(hostile, Mapping) and hostile:
        hname = str(hostile.get("name") or "").removeprefix("minecraft:").strip().lower()
        try:
            hdist = float(hostile.get("dist", 99.0))
        except (TypeError, ValueError):
            hdist = 99.0
        min_clear = 8.0 if hname == "creeper" else 6.5
        if math.isfinite(hdist) and hdist < min_clear:
            return None
    hp = float(st.get("health", 20.0))
    if state.in_safe_mode:
        return "safe_mode 夜间挖洞避险"
    if hp < 10.0:
        return f"低血量夜间避险(hp={hp:.1f})"
    if not hostile_clear(st, 12.0):
        return "近处敌怪，夜间挖洞避险"
    if state.get_recent_hurt(max_age_s=3.0):
        return "最近受伤，夜间挖洞避险"
    if hp < 14.0 and best_food(state) is None:
        return "夜间血量偏低且无可食用补给"
    armor = _armor_points_of(state)
    if (state.count("shield") or armor >= 6.0) and any(state.count(s) for s in _SURVIVAL_SWORDS):
        return None
    return f"缺少夜间防卫装备(armor={armor:.0f})"


def _exposed_mine_stance(state: State) -> bool:
    # is_underground includes known mine stances, but not confirmed surface cells.
    return not state.is_in_sealed_shelter() and not is_underground(state)


def _night_open_mine_blocked(skill: Skill, state: State) -> bool:
    if (
        (skill.name == SmeltIron.name and not skill.args.get("collect_only")
         or skill.name == MineStone.name and not skill.args.get("night_start"))
        and is_night_shelter_window(state.st) and _exposed_mine_stance(state)
    ):
        card_hit("C-826", f"夜间露天拦截可开新阶梯的 {skill.name}")
        return True
    return False


def _low_oxygen(st: Mapping[str, Any], threshold: float) -> bool:
    oxygen = st.get("oxygen")
    return type(oxygen) in (int, float) and math.isfinite(oxygen) and oxygen <= threshold


def _extract_escape_intent(
    state: State, *, physical_only: bool = False, read_block: BlockReader | None = None,
    hostile_isolated: bool = False, record_night_water: bool = True, client=None,
) -> Optional[tuple[str, str]]:
    """提取需要立即脱险的安全意图（兼容 dict/str 格式的 `state.safety_intent` 及直读物理险情）。"""
    st = state.snapshot()
    night_water = bool(st.get("in_water") or st.get("submerged")) and is_daytime(state) is False
    shallow_night_water = False
    water_hostile = None
    if (night_water and st.get("in_water") and not st.get("in_vehicle") and not st.get("submerged")
            and not st.get("in_lava")
            and type(oxygen := st.get("oxygen")) in (int, float) and math.isfinite(oxygen) and oxygen >= 12
            and (pos := st.get("pos")) and (pos[1] < 50 or is_underground(state))
            and not state.get_recent_hurt(max_age_s=6.0)):
        water_hostile = {} if hostile_isolated else safety_proximity_hostile(state, st, client=client)
        distance = water_hostile.get("dist")
        shallow_night_water = not water_hostile or (
            type(distance) in (int, float) and math.isfinite(distance) and distance > 12)
    if night_water and not shallow_night_water and record_night_water:
        state.note_night_water_escape()
    if (hit := state.get_in_wall()) is not None:
        if st.get("in_lava"):
            return "escape_lava", "in_lava"
        if st.get("submerged") or st.get("in_water"):
            return "surface", "方块窒息且处于水中"
        return "in_wall", f"hurt(source=in_wall, seq={hit.seq})"
    raw = None if physical_only else getattr(state, "safety_intent", None)
    kind = ""
    why = ""
    if isinstance(raw, Mapping):
        now = time.monotonic()
        expires_at = raw.get("expires_at")
        if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool) and now >= float(expires_at):
            _clear_state_safety_intent(state)
            raw = None
        else:
            at_ts = raw.get("at")
            if isinstance(at_ts, (int, float)) and not isinstance(at_ts, bool):
                if now - float(at_ts) > _SAFETY_INTENT_DEFAULT_TTL_S:
                    _clear_state_safety_intent(state)
                    raw = None
        if isinstance(raw, Mapping):
            kind = str(raw.get("kind") or raw.get("intent") or "").strip().lower()
            why = str(raw.get("why") or kind)
    elif isinstance(raw, str):
        kind = raw.strip().lower()
        why = kind

    if state.has_contact_fire(st):
        if st.get("in_lava"):
            return "escape_lava", "in_lava"
        return "douse", "in_fire：接触火焰"
    if isinstance(raw, Mapping) and raw.get("source") == "contact_fire":
        kind = ""  # A monitor message can lag behind the verified retreat.
    if st.get("in_lava"):
        return "escape_lava", "in_lava"
    if surface_escape_required(st, read_block, state=state):
        if st.get("submerged"):
            return "surface", "submerged"
        if fishing_surface_override(state, st) is True:
            card_hit("C-1252", "水面捞鱼已失去安全许可，交给登岸脱险")
            return "surface", "主动捞取已停止，未确认干岸"
        card_hit("C-367", "氧气≤6且观察到头格为水，立即上浮")
        return "surface", f"in_water oxygen={st['oxygen']:g}"
    if kind == "surface" or _low_oxygen(st, 10.0 if st.get("in_water") else 6.0):
        card_hit("C-367", "没有头部浸水证据，不按旧氧量或旧意图上浮")

    hostile = {}
    if not (hostile_isolated or physical_only):
        hostile = water_hostile if water_hostile is not None else safety_proximity_hostile(state, st, client=client)
    if kind == "flee" and _flee_intent_disproved(state, st, hostile, raw):
        kind = ""
    if kind in _ESCAPE_INTENT_KINDS and not (kind == "flee" and hostile_isolated):
        norm = "escape_lava" if kind in ("escape_lava", "lava") else ("flee" if kind == "void_risk" else kind)
        return norm, why or norm
    if kind == "heal":
        if isinstance(hostile, Mapping) and hostile:
            hname = str(hostile.get("name") or "").removeprefix("minecraft:").strip().lower()
            flee_dist = effective_hostile_flee_dist(state, hname)
            if float(hostile.get("dist", 99.0)) < flee_dist:
                return "flee", f"{why} + {hostile.get('name')} 距离 {hostile.get('dist')}"

    # 直接物理险情兜底（即使后台 monitor 未启动或尚未刷出 safety_intent）
    if isinstance(hostile, Mapping) and hostile:
        hname = str(hostile.get("name") or "").removeprefix("minecraft:").strip().lower()
        creeper_dist = float(getattr(state.config, "creeper_urgent_dist", 5.0))
        flee_dist = effective_hostile_flee_dist(state, hname)
        try:
            hdist = float(hostile.get("dist", 99.0))
        except (TypeError, ValueError):
            hdist = 99.0
        if hname == "creeper" and math.isfinite(hdist) and hdist < creeper_dist:
            return "flee", f"近身苦力怕 距离 {hdist:g}"
        if math.isfinite(hdist) and hdist < flee_dist:
            return "flee", f"{hname or 'hostile'} 距离 {hdist:g}"
    if st.get("on_fire") and not st.get("in_water"):
        return "douse", "on_fire"
    if st.get("in_water") and not st.get("in_vehicle"):
        if state.get_recent_hurt(max_age_s=6.0):
            return "surface", "in_water_recent_hurt"
        if night_water:
            if not shallow_night_water:
                return "surface", "in_water_night"
            if st.get("on_ground") is True:
                card_hit("C-1625", "地下夜间浅水站立，氧气充足且无伤无近敌，不派登岸")
            elif record_night_water:
                card_hit("C-1630", "地下夜间浅水轻浮且呼吸安全，不派登岸")
        elif isinstance(hostile, Mapping) and hostile:
            try:
                hdist_w = float(hostile.get("dist", 99.0))
            except (TypeError, ValueError):
                hdist_w = 99.0
            if math.isfinite(hdist_w) and hdist_w <= 18.0:
                if fishing_surface_override(state, st) is False:
                    card_hit("C-1252", "水面捞鱼时 16–18 格外圈警戒不强制登岸")
                    return None
                return "surface", f"in_water_hostile({hdist_w:g})"
    # A real hit can still require evasive action without any confirmed close mob.
    raw_hostile = st.get("nearest_hostile")
    if (not hostile_isolated and isinstance(raw_hostile, dict)
            and bare(raw_hostile.get("name")).strip().lower() == "enderman" and state.get_recent_hurt()):
        for hazard in Safety(state.config).hazards(state):
            if hazard.get("hurt_triggered") and (not physical_only or hazard["severity"] == "urgent"):
                card_hit("C-203", "末影人近距证据不足，仍按真实受击派发逃生")
                return "flee", hazard["why"]
    return None


def _requires_physical_escape(
    st: Mapping[str, Any], *, read_block: BlockReader | None = None, state: State | None = None,
) -> bool:
    return bool(st.get("in_lava") or surface_escape_required(st, read_block, state=state))


def _wait_for_physical_escape(why: str) -> PlanDecision:
    card_hit("C-362", "物理险情未解除且无可派发退路，暂停普通作业")
    return PlanDecision(None, "idle", f"物理险情未解除，等待下一拍复核退路 ({why})", safety_escape=True)


def _is_urgent_escape_hazard(
    state: State, *, read_block: BlockReader | None = None, hostile_isolated: bool = False, client=None,
) -> bool:
    """判断当前是否存在应优先于进食与 safe_mode 的致命/贴脸敌怪抢占险情。"""
    st = state.snapshot()
    if _requires_physical_escape(st, read_block=read_block, state=state) or state.has_contact_fire(st):
        return True
    hostile = {} if hostile_isolated else safety_proximity_hostile(state, st, client=client)
    if isinstance(hostile, Mapping) and hostile:
        hname = str(hostile.get("name") or "").removeprefix("minecraft:").strip().lower()
        creeper_dist = float(getattr(state.config, "creeper_urgent_dist", 5.0))
        flee_dist = float(getattr(state.config, "hostile_flee_dist", 6.0))
        try:
            hdist = float(hostile.get("dist", 99.0))
        except (TypeError, ValueError):
            hdist = 99.0
        if hname == "creeper" and math.isfinite(hdist) and hdist < creeper_dist:
            return True
        # safe_mode 期间或敌怪处于 1.6s 站桩进食致死半径内（常态 <6 格；残血 <=8 或无甲 <12 时 <9~10 格）：
        # 必须先脱险拉开安全距再进食，禁止残血原地啃肉 1.6s 被追上秒杀
        raw_hp = st.get("health", 20.0)
        hp_val = float(raw_hp) if isinstance(raw_hp, (int, float)) and not isinstance(raw_hp, bool) and math.isfinite(raw_hp) else 20.0
        eff_flee = effective_hostile_flee_dist(state, hname)
        eat_unsafe_dist = (
            eff_flee
            if (hp_val <= 8.0 or (hp_val < 12.0 and not has_equipped_armor(state)))
            else flee_dist
        )
        if math.isfinite(hdist) and (
            (state.in_safe_mode and hdist < flee_dist) or hdist < eat_unsafe_dist
        ):
            return True
    raw = getattr(state, "safety_intent", None)
    if isinstance(raw, Mapping):
        if raw.get("source") == "contact_fire":
            return False
        now = time.monotonic()
        expires_at = raw.get("expires_at")
        if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool) and now >= float(expires_at):
            return False
        at_ts = raw.get("at")
        if isinstance(at_ts, (int, float)) and not isinstance(at_ts, bool) and now - float(at_ts) > _SAFETY_INTENT_DEFAULT_TTL_S:
            return False
        kind = str(raw.get("kind") or raw.get("intent") or "").strip().lower()
        sev = str(raw.get("severity") or "").strip().lower()
        if sev == "urgent" and kind in _ESCAPE_INTENT_KINDS and not (
            kind == "flee" and (hostile_isolated or _flee_intent_disproved(state, st, hostile, raw))
        ):
            return True
    return False


def _material_plan(skill: Skill, state: State):
    plan = getattr(type(skill), "material_plan", None)
    return plan(skill.args, state) if callable(plan) else ()


def _mining_or_craft_skill(name: str) -> bool:
    return name.startswith(("mine_", "craft_", "smelt_"))


def _uses_pick_reserve(skill: Skill) -> bool:
    return (
        skill.args.get("item") == "iron_pickaxe" and skill.name in ("craft_gear", "craft_iron_gear")
        or skill.args.get("item") == "diamond_pickaxe" and skill.name == "craft_diamond_gear"
    )


def _supplies(goal: GoalSpec, state: State, *, completed_advs=()):
    if goal.id == "sleep_in_bed":
        st = state.snapshot()
        if (prep := bed_preparation(state, st)) is not None:
            yield prep
            return
        if (not state.inventory_dirty and not bed_shears_funded(state)
                and nearby_wool_top_up(state, st) is not None):
            yield "same_color_wool", "gather_food", {"for_wool": True, "cook": False}
            return
        # Daylight can fund a bed, but a supply fallback must never click one.
        if not day_bed_prep_ready(state, st, completed_advs):
            return
    for requirement, name, args in goal.gather_fallbacks:
        if not check_item_expr(state, requirement):
            if requirement.startswith("@diamond_pick_ready:") and state.count("diamond"):
                card_hit("C-226", f"{goal.id} 缺钻且无可用镐，进入回补候选 {name}")
            supply_args = dict(args)
            if (goal.id == "lava_bucket" and name == SmeltIron.name
                    and is_night_pickaxe_window(state.st) and state.count("iron_pickaxe")
                    and has_equipped_armor(state) and (shortfall := 3 - state.count("iron_ingot")) > 0):
                supply_args["count"] = shortfall
                card_hit("C-846", f"岩浆桶夜间补铁候选仅补缺少的 {shortfall} 锭")
            yield requirement, name, supply_args
            if not goal.gather_when_blocked:
                return


def _goal_uses_skill(goal: GoalSpec, skill_name: str) -> bool:
    return (
        goal.skill == skill_name
        or (goal.id == "form_obsidian" and skill_name == SmeltIron.name)  # Cast-kit iron supply.
        or (skill_name in DYNAMIC_SUPPLY_SKILLS.get(goal.id, ()) and bool(goal.prereq_items))
        or any(fallback == skill_name for _, fallback, _ in goal.gather_fallbacks)
    )


def _can_prep_iron_table(goal: GoalSpec, state: State, block: EnvBlocked | None) -> bool:
    return (goal.id == "iron_tools" and goal.skill == CraftIronGear.name
            and block is not None and block.missing_predicate == "station_ready:crafting_table"
            and not state.inventory_dirty and not state.count("crafting_table")
            and can_afford_gear(state, "crafting_table"))


def _nether_blast_blocks(state: State) -> int:
    """Count blast-resistant blocks usable for a Nether portal bunker."""
    return total_cobble(state) + state.count("stone_bricks") + state.count("blackstone")


_Chunk = tuple[str, int, int]
_ChunkPosition = tuple[_Chunk, float, float]

@dataclass
class _GoalEnvRecovery:
    attempts: int = 0
    materials: dict[str, int] = field(default_factory=dict)


def _environment_position(status: dict) -> Optional[_ChunkPosition]:
    pos = status.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return None
    x, _, z = pos
    if not all(isinstance(n, (int, float)) and math.isfinite(n) for n in (x, z)):
        return None
    dim = str(status.get("dimension") or "overworld")
    return (dim, math.floor(x / 16), math.floor(z / 16)), x, z


def _uses_stance_wake(error: EnvBlocked) -> bool:
    return error.missing_predicate in _STANCE_ENV_PREDICATES or (
        error.wake_on == "cell_or_inventory_changed" and error.retry_after_s > 0
    )


def _local_environment_observation(error: EnvBlocked, state: State, status: dict) -> Any:
    wake_on = error.wake_on
    if wake_on == "inventory_changed":
        if state.inventory_dirty:
            return None
        stock = _inv_fingerprint(state.inventory)
        if error.missing_predicate in _ORE_PICKUP_SPACE_PREDICATES:
            return _camp_plan.empty_slot_count(state), stock
        return stock
    if wake_on in (
        "wheat_seed_search_ready", "shelter_hard_face", "dry_ground", "health_or_clear_area", "shelter_resume_ready",
    ):
        return None  # Each of these owns its own wake evidence.
    if wake_on == "survey_spiral_ready":
        return status.get("dimension") or "overworld"
    if wake_on in ("day", "night"):
        is_day = status.get("is_day")
        return is_day if isinstance(is_day, bool) else None
    pos = status.get("pos")
    if (not isinstance(pos, (list, tuple)) or len(pos) != 3
            or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in pos)):
        return None
    dim = status.get("dimension")
    if wake_on == "pit_exit_or_inventory_changed":
        inv = None if error.missing_predicate == "food_source" and state.inventory_dirty else _inv_fingerprint(state.inventory)
        return dim, tuple(pos), inv
    cell = tuple(map(math.floor, pos))
    if wake_on == "cell_inventory_or_night_changed":
        return state.world_scope(), cell, _inv_fingerprint(state.inventory), is_night_shelter_window(status)
    if error.missing_predicate == NIGHT_LOCAL_PICK_WORKSITE:
        return state.world_scope(), cell, tuple(state.count(name) for name in _NIGHT_PICK_WORKSITE_ITEMS)
    if error.missing_predicate == "dry_wood_shore":
        landed = status.get("on_ground") is True and not (status.get("in_water") or status.get("submerged"))
        return dim, cell, _inv_fingerprint(state.inventory), landed
    if error.missing_predicate == "wood_across_water":
        return (state.world_scope(), state.connection_epoch, cell,
                _inv_fingerprint(state.inventory), water_entry_locked(state))
    if _uses_stance_wake(error):
        return dim, cell, _inv_fingerprint(state.inventory)
    return str(dim or "overworld"), cell


@dataclass(frozen=True)
class _EnvironmentFailure:
    error: EnvBlocked
    regional: bool
    position: Optional[_ChunkPosition]
    observation: Any
    inventory_baseline: tuple[tuple[str, int], ...] = ()
    relocation_attempted: bool = False

    @classmethod
    def observe(
        cls, error: EnvBlocked, state: State, status: dict, *, now: float, startup: bool = False,
    ) -> _EnvironmentFailure:
        if isinstance(error, BedWindowPause):
            return cls(error, False, None, error.phase(status))
        if error.wake_on == "cooldown":
            return cls(error, False, None, now + error.retry_after_s)
        if error.wake_on == "food_source_moved":
            # 只记最后一次补粮失败的位置，不继承通用区块黑名单。
            return cls(error, False, _environment_position(status),
                       FoodSourceWait.observe(error, state, now=now, startup=startup))
        if isinstance(error, NightShelterLandingBlocked):
            return cls(error, False, None, None)  # The exception owns the observed column and world.
        predicate = error.missing_predicate
        if isinstance(error, GearTableBlocked):
            return cls(error, False, None, None)
        if predicate == "mine_exit_pickaxe":
            # A fallback that already hit the same blocker during handoff must not loop on the same cell.
            site = (state.world_scope(), block_cell(state.pos)) if mine_exit_pick_recovery_cooling(state) else None
            return cls(error, False, None, site)
        combined = error.wake_on == "cell_or_inventory_changed" and not _uses_stance_wake(error)
        regional = error.wake_on == "chunk_moved" or (combined and predicate not in _LOCAL_ENV_PREDICATES)
        pos = _environment_position(status) if regional or combined else None
        observation = None if regional else _local_environment_observation(error, state, status)
        baseline = cls.observe_inventory(error, state) if combined else ()
        return cls(error, regional, pos, observation, baseline)

    @property
    def combined_wake(self) -> bool:
        return (self.error.wake_on == "cell_or_inventory_changed"
                and not _uses_stance_wake(self.error))

    def left_combined_site(self, current: _ChunkPosition, *, read_only: bool) -> bool:
        origin = self.position
        if origin is None:
            return False
        if origin[0][0] != current[0][0]:
            return True
        distance = math.hypot(current[1] - origin[1], current[2] - origin[2])
        if 0.0 < distance < 8.0 and not read_only:
            card_hit("C-782", "挂起唤醒要求位移 8 格或物品变化")
        return distance >= 8.0

    @staticmethod
    def observe_inventory(error: EnvBlocked, state: State) -> tuple[tuple[str, int], ...]:
        if state.inventory is None:
            return ()
        predicate = error.missing_predicate
        items = _ENV_WAKE_ITEMS.get(predicate, (predicate.removeprefix("minecraft:"),))
        return tuple((item, state.count(item)) for item in items)

    def update_inventory(self, state: State) -> Optional[_EnvironmentFailure]:
        if not self.combined_wake or state.inventory_dirty or state.inventory is None:
            return self
        if not self.inventory_baseline:
            return replace(self, inventory_baseline=self.observe_inventory(self.error, state))
        if any(state.count(item) != count for item, count in self.inventory_baseline):
            return None
        return self


@dataclass
class _EnvironmentBlock:
    clock: Callable[[], float]
    pending: Optional[_EnvironmentFailure] = None
    blocked_cells: dict[_Chunk, float] = field(default_factory=dict)
    blocked_sites: dict[_Chunk, _EnvironmentFailure] = field(default_factory=dict)
    returned_cell: Optional[_Chunk] = None
    pending_in_scope: bool = True
    observation_goal_id: str = ""
    observation_cooldown_until: float = 0.0
    pending_since: float = 0.0
    last_food_chunk: Optional[_Chunk] = None

    @property
    def active_failure(self) -> Optional[_EnvironmentFailure]:
        failure = self.pending if self.pending_in_scope else None
        if failure is None and self.returned_cell is not None:
            failure = self.blocked_sites[self.returned_cell]
        return failure

    @property
    def error(self) -> Optional[EnvBlocked]:
        failure = self.active_failure
        return failure.error if failure is not None else None

    def active_since(self) -> float:
        if self.pending_in_scope and self.pending is not None:
            return self.pending_since
        return self.blocked_cells[self.returned_cell]

    def release_active(self) -> None:
        failure = self.active_failure
        if failure is self.pending:
            self.pending = None
        if failure is not None and failure.regional and failure.position is not None:
            cell = failure.position[0]
            if cell in self.blocked_cells:
                self._forget(cell)

    def mark_relocation_attempted(self, site: _EnvironmentFailure, cell: _Chunk) -> None:
        updated = replace(site, relocation_attempted=True)
        if self.pending is site:
            self.pending = updated
        if self.blocked_sites.get(cell) is site:
            self.blocked_sites[cell] = updated

    def copy(self) -> _EnvironmentBlock:
        # The evidence records are immutable; only the maps and active state are owned by the planner.
        return replace(self, blocked_cells=self.blocked_cells.copy(), blocked_sites=self.blocked_sites.copy())

    def _forget(self, cell: _Chunk) -> None:
        del self.blocked_cells[cell]
        del self.blocked_sites[cell]
        if self.returned_cell == cell:
            self.returned_cell = None

    def _expire(self, now: float) -> None:
        # Insertion order is the order of observed failures, not visits.
        while self.blocked_cells:
            oldest = next(iter(self.blocked_cells))
            if now - self.blocked_cells[oldest] < _ENV_BLOCK_TTL_S:
                break
            self._forget(oldest)

    def record(self, failure: _EnvironmentFailure) -> None:
        self.pending = failure
        self.pending_in_scope = True
        self.returned_cell = None
        now = self.pending_since = self.clock()
        if failure.error.wake_on == "food_source_moved":
            self.last_food_chunk = failure.position[0] if failure.position is not None else None
        if failure.regional and failure.position is not None:
            self._expire(now)
            cell = failure.position[0]
            if cell in self.blocked_cells:
                self._forget(cell)
            elif len(self.blocked_cells) >= _ENV_BLOCK_MAX_CELLS:
                self._forget(next(iter(self.blocked_cells)))
            self.blocked_cells[cell] = now
            self.blocked_sites[cell] = failure

    def _left_region(self, origin: _ChunkPosition, current: _ChunkPosition) -> bool:
        cell, x, z = current
        if cell == origin[0] or cell in self.blocked_cells:
            return False

        def far_enough(pos: _ChunkPosition) -> bool:
            other, px, pz = pos
            return other[0] != cell[0] or math.hypot(x - px, z - pz) >= _ENV_BLOCK_WAKE_DIST

        return far_enough(origin) and all(
            far_enough(site.position) for site in self.blocked_sites.values() if site.position is not None
        )

    def _refresh_pending(
        self, failure: _EnvironmentFailure, state: State, status: dict,
        current: Optional[_ChunkPosition], *, read_only: bool,
    ) -> Optional[_EnvironmentFailure]:
        if failure.regional:
            if current is None:
                return failure
            if failure.position is None:
                return replace(failure, position=current)
            if failure.combined_wake:
                return None if failure.left_combined_site(current, read_only=read_only) else failure
            return None if self._left_region(failure.position, current) else failure
        error, previous = failure.error, failure.observation
        if isinstance(error, BedWindowPause):
            phase = error.phase(status)
            if (phase == "open" and previous != "open") or (phase == "dusk" and error.wake_on == "bed_dusk"):
                return None
            # An explicit denial can disagree with /status. Do not retry
            # within the same apparent open window without a phase change.
            return replace(failure, observation=phase) if phase is not None and phase != previous else failure
        wake_on = error.wake_on
        if isinstance(error, OceanDepartureBlocked):
            self.pending_in_scope = error.covers(state, status)
            return None if error.expired() else failure
        if isinstance(error, CanopyLogRouteBlocked):
            if error.landed_outside(state, status):
                if not read_only:
                    card_hit("C-209", "确认站稳并离开旧树冠，提前重开补木")
                return None
            if state.world_scope() != error.scope:
                return None
        if isinstance(error, NightShelterLandingBlocked):
            if state.world_scope() != error.scope:
                reason = "世界代次变化"
            elif status.get("ready") is not True or status.get("alive") is not True:
                return failure
            elif status.get("on_ground") is True:
                reason = "首次确认落地"
            elif (error.column is not None and current is not None and not shelter_entry_falling(status)
                  and not shelter_entry_in_column(current[1], current[2], error.column)):
                reason = "离开挂起落脚列"
            else:
                return failure
            if not read_only:
                card_hit("C-250", f"{reason}，解除避难进场挂起（原列 {error.column}，当前 {status.get('pos')}）")
            return None
        if wake_on == "cooldown":
            return None if self.clock() >= previous else failure
        if error.retry_after_s and self.clock() >= self.pending_since + error.retry_after_s:
            return None  # A timed stance hold can also wake earlier on a change below.
        if wake_on == "dry_ground":
            if not _on_ground(status):
                return failure
            if not read_only:
                card_hit("C-357", "已在干地落稳，解除播种站位挂起")
            return None
        if wake_on == "health_or_clear_area" or (wake_on == "day" and error.missing_predicate == "safe_landmark_travel"):
            night = is_night_shelter_window(status)
            ready = not night if wake_on == "day" else (
                not state.safety_intent and landmark_travel_ready(state, status, night=night)
            )
            if not status or not ready:
                return failure
            if not read_only:
                card_hit("C-417", f"地标出行挂起解除：{wake_on}")
            return None
        if wake_on == "food_source_moved":
            if state.world_scope() != previous.scope:
                return None
            if current is None:
                return failure
            if failure.position is None:
                return replace(failure, position=current)
            cell, x, z = current
            _, origin_x, origin_z = failure.position
            if math.hypot(x - origin_x, z - origin_z) >= FOOD_SOURCE_SCAN_RADIUS:
                return None
            if reason := previous.wake_reason(state, status, now=self.clock(), read_only=read_only):
                if not read_only:
                    card_hit("C-385", reason)
                return None
            if cell != self.last_food_chunk and not read_only:
                self.last_food_chunk = cell
                if cell != failure.position[0]:
                    card_hit("C-115", "已跨区块但距补粮失败点不足 48 格，保持挂起")
                    card_hit("C-385", "保持补粮挂起日志只在换区块时记录")
            return failure
        if wake_on in OBSERVATION_WAKES:
            if previous.is_ready(state, status):
                if not read_only:
                    card_hit("C-292", f"{self.observation_goal_id}: 看到符合条件的新观测，解封")
                return None
            if current is not None and failure.position is not None and current[0] != failure.position[0]:
                if not read_only:
                    reason = "冷却中且无新证据" if self.clock() < self.observation_cooldown_until else "换区块但无新证据"
                    card_hit("C-292", f"{self.observation_goal_id}: {reason}，保持挂起")
                return replace(failure, position=None)
            # A deadline is not proof of a target. Even after the backoff,
            # only a qualifying observation can release this suspension.
            return failure
        if isinstance(error, GearTableBlocked):
            return failure if gear_table_block(state, error.item) is error else None
        if isinstance(error, CraftTableStanceBlocked) and self.clock() >= error.retry_at:
            return None
        if error.missing_predicate == "wood_across_water" and self.clock() - self.pending_since >= _ENV_BLOCK_TTL_S:
            if not read_only:
                card_hit("C-435", "隔水原木路线挂起满 120 秒，允许重新核验")
            return None
        if (isinstance(error, NightShelterSiteBlocked) and wake_on != "chunk_moved"
                and not is_night_shelter_window(status)):
            return None
        if isinstance(error, NightStarterStoneBlocked) and shelter_at_stance(state, status) is not None:
            return None  # The exposed scan does not describe a newly sealed worksite.
        if wake_on == "wheat_seed_search_ready":
            return None if wheat_seed_search_ready(state) else failure
        if wake_on == "shelter_hard_face":
            return None if not shelter_mining_suspended(shelter_at_stance(state, status)) else failure
        if wake_on == "shelter_resume_ready":
            return failure if shelter_resume_paused(state, observe=not read_only) else None
        if wake_on == "survey_spiral_ready":
            dim = status.get("dimension") or "overworld"
            ready = dim != previous or not memo_for(state).is_survey_spiral_blocked(
                status.get("pos"), dimension=dim, prune=not read_only,
            )
            return None if ready else failure
        if isinstance(error, HuntStanceBlocked):
            # A different dimension neither inherits nor clears this observation.
            dim = status.get("dimension")
            self.pending_in_scope = not dim or dim == error.dimension
            if dim != error.dimension or combat_gate_reason(state, status):
                return failure
            pos = status.get("pos")
            if (not isinstance(pos, (list, tuple)) or len(pos) != 3
                    or not all(type(n) in (int, float) and math.isfinite(n) for n in pos)):
                return failure
            if tuple(map(math.floor, pos)) != error.cell:
                if not read_only:
                    card_hit("C-206", "同维度落地换格，恢复猎怪候选")
                return None
            if not state.inventory_dirty and previous is not None and _inv_fingerprint(state.inventory) != previous[2]:
                if not read_only:
                    card_hit("C-289", "背包变化后恢复猎怪候选，重新复核站位")
                return None
            if has_new_ground_support(state, status, after=error.observed_at):
                if not read_only:
                    card_hit("C-206", "同格取得新的安全承重证据，恢复猎怪候选")
                return None
            return failure

        if failure.combined_wake:
            if current is None:
                return failure
            if failure.position is None:
                return replace(failure, position=current)
            return None if failure.left_combined_site(current, read_only=read_only) else failure

        obs = _local_environment_observation(error, state, status)
        if obs is None or obs == previous:
            return failure
        if wake_on == "pit_exit_or_inventory_changed" and previous is not None:
            dim, pos, inv = obs
            blocked_dim, blocked_pos, blocked_inv = previous
            if dim == blocked_dim and same_scout_recovery_area(pos, blocked_pos):
                if inv == blocked_inv:
                    return failure
                if error.missing_predicate == "food_source":
                    if inv is None:
                        return failure
                    if blocked_inv is None or not any(
                        inv.get(item, 0) > blocked_inv.get(item, 0) for item in _PIT_FOOD_WAKE_ITEMS
                    ):
                        if blocked_inv is not None and not read_only:
                            card_hit("C-649", "背包变化但未新增食物或原料，保留矿道补粮挂起")
                        return replace(failure, observation=(blocked_dim, blocked_pos, inv))
        ready = obs is (wake_on == "day") if wake_on in ("day", "night") else previous is not None
        return None if ready else replace(failure, observation=obs)

    def refresh(self, state: State, status: dict, current: Optional[_ChunkPosition], *, read_only: bool = False) -> None:
        self._expire(self.clock())
        for cell, site in tuple(self.blocked_sites.items()):
            if diamond_craft_hold_released(site.error, state, status):
                if not read_only:
                    card_hit("C-827", "已入避难所或离开夜间窗口，原区块恢复钻装合成资格")
                self._forget(cell)
                continue
            updated = site.update_inventory(state)
            if updated is None:
                self._forget(cell)
            elif updated is not site:
                self.blocked_sites[cell] = updated
        if self.pending is not None and diamond_craft_hold_released(self.pending.error, state, status):
            self.pending = None
        elif self.pending is not None and self.pending.error.missing_predicate == "mine_exit_pickaxe":
            cooling_site = mine_exit_pick_recovery_cooling(state) and self.pending.observation == (
                state.world_scope(), block_cell(state.pos),
            )
            if not mine_exit_recovery_active(state, prune=not read_only) and not cooling_site:
                self.pending = None
        elif self.pending is not None:
            pending = self.pending.update_inventory(state)
            self.pending = None if pending is None else self._refresh_pending(
                pending, state, status, current, read_only=read_only,
            )

        if current is None:
            return
        cell = current[0]
        site = self.blocked_sites.get(cell)
        if site is not None and (
            not site.combined_wake or not site.left_combined_site(current, read_only=read_only)
        ):
            self.returned_cell = cell
        elif self.returned_cell is not None:
            previous = self.blocked_sites[self.returned_cell]
            origin = previous.position
            if origin is not None and (previous.left_combined_site(current, read_only=read_only)
                                       if previous.combined_wake else self._left_region(origin, current)):
                self.returned_cell = None


@dataclass
class _HubSuspension:
    """枢纽通常按位移、切维或冷却唤醒；同一条命的井下采钻挂起要求先返表外迁。"""

    goal_id: str
    dimension: str
    x: float
    z: float
    suspended_at: float
    cooldown_s: float
    restart_count: int = 0
    reason: str = ""
    prospecting_iron: bool = False
    surface_scope: tuple[str, int, int] | None = None
    surface_anchored: bool = False

    def requires_surface_relocation(self, state: State) -> bool:
        return self.surface_scope is not None and self.surface_scope == state.world_scope()

    def _surface_wake(self, state: State, move_dist: float) -> Optional[str]:
        st = state.snapshot()
        if not _on_ground(st) or st.get("dimension_changing") or is_underground(state):
            return None
        try:
            pos = feet_pos(st)
        except Replan:
            return None
        px, _, pz = pos
        if not self.surface_anchored:
            exit_cell = confirmed_surface(state)
            if exit_cell is not None and block_cell(pos) != exit_cell:
                # The first planner tick can already be past the verified exit.
                self.x, self.z = exit_cell[0] + 0.5, exit_cell[2] + 0.5
            else:
                self.x, self.z = px, pz
            self.surface_anchored = True
            card_hit("C-1573", "采钻返表后以露天出口重置外迁锚点")
        if math.hypot(px - self.x, pz - self.z) >= move_dist:
            card_hit("C-1573", "离开采钻出口达到地表位移阈值，恢复目标")
            return "moved"
        return None

    def should_wake(self, state: State, *, now: float, move_dist: float = DEFAULT_HUB_WAKE_MOVE_DIST) -> Optional[str]:
        if self.requires_surface_relocation(state):
            return self._surface_wake(state, move_dist)
        if self.cooldown_s >= 0.0 and (now - self.suspended_at) >= self.cooldown_s:
            return "cooldown"
        st = state.snapshot()
        dim = str(st.get("dimension") or "overworld")
        if dim != self.dimension:
            return "dimension_changed"
        pos = st.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) == 3:
            try:
                px, pz = float(pos[0]), float(pos[2])
                if math.isfinite(px) and math.isfinite(pz) and math.hypot(px - self.x, pz - self.z) >= move_dist:
                    return "moved"
            except (TypeError, ValueError):
                pass
        return None


@dataclass(frozen=True)
class _WoodStockSite:
    pos: tuple[float, float, float]
    server: Optional[str]
    last_death: Optional[float]

    @classmethod
    def observe(cls, state: State) -> Optional[_WoodStockSite]:
        st = state.st
        pos = st.get("pos")
        if bare(st.get("dimension")).strip().lower() != "overworld" or not (
            isinstance(pos, (list, tuple)) and len(pos) == 3
            and all(isinstance(n, (int, float)) and math.isfinite(n) for n in pos)
        ):
            return None
        return cls(tuple(pos), st.get("server"), state.deaths[-1] if state.deaths else None)

    def left_for(self, current: _WoodStockSite, entry: Optional[list[int]]) -> bool:
        x, y, z = current.pos
        px, py, pz = self.pos
        if (
            current.server != self.server or current.last_death != self.last_death
            or math.hypot(x - px, z - pz) >= _WOOD_STOCK_RETRY_MOVE
            or y - py >= _WOOD_STOCK_RETRY_ASCENT
        ):
            return True
        if entry is None:
            return False
        sx, sy, sz = entry
        return py < sy <= y and math.hypot(x - sx - 0.5, z - sz - 0.5) <= 2.0


@dataclass(frozen=True)
class _WoodStockFailures:
    site: _WoodStockSite
    count: int
    retry_at: float


def _nether_gate_sheltered(state: State) -> bool:
    """C-1557: a mining-shaft gate hall does not wait for daylight (y<50 or a known mine)."""
    pos = (state.st or {}).get("pos")
    if isinstance(pos, (list, tuple)) and len(pos) >= 2:
        y = pos[1]
        if isinstance(y, (int, float)) and not isinstance(y, bool) and y < 50:
            return True
    return is_underground(state)


def build_state_summary(state: State, *, goal_hint: str = "") -> str:
    """给技能级模型选择（兼容 `--llm`）的一屏状态摘要（遵守 J17）。战略层上下文见 `loop/context.py`。"""
    st = state.snapshot()
    pick = best_pickaxe(state) or "无"
    eff_food = effective_food_restore(state)
    food_tag = food_reserve_label(eff_food)
    lines = [
        f"位置={st.get('pos')} 维度={st.get('dimension', 'overworld')} 昼夜={'白天' if st.get('is_day', True) else '夜晚'}({st.get('time_of_day')})",
        f"血量={st.get('health', 20)} 饱食={st.get('food', 20)} 氧气={st.get('oxygen', OXYGEN_FULL)} 安全模式={state.in_safe_mode}",
        f"最近敌对={ (st.get('nearest_hostile') or {}).get('name', '无') } 距离={ (st.get('nearest_hostile') or {}).get('dist', '-') }",
        f"物资：最优镐={pick} 食物有效={eff_food}({food_tag}) 原木={total_logs(state)} 木板={total_planks(state)} 木棍={state.count('stick')} "
        f"工作台={state.count('crafting_table')} 圆石={total_cobble(state)} 熔炉={state.count('furnace')} 石剑={state.count('stone_sword')}",
    ]
    if PROTECTED_ZONES:
        lines.append(f"已发现保护区点位数={len(PROTECTED_ZONES)}（需远离）")
    memo_summary = format_memo_summary(state)
    if memo_summary:
        lines.append(f"已知环境资源：{memo_summary}")
    if goal_hint:
        lines.append(f"当前目标指引：{goal_hint}")
    return "\n".join(lines)


class RulePlanner:
    """基于目标台账（`goals.py`）与当拍真实 `State` 的科技树性价比派生器与战术展开器。"""

    def __init__(
        self,
        registry: Optional[dict[str, type[Skill]]] = None,
        ledger: tuple[GoalSpec, ...] = GOALS,
        include_stages: Optional[Collection[str]] = None,
        target_goal: Optional[str] = None,
        telemetry: Optional[Mapping[str, Mapping[str, Any]]] = None,
        min_verified: str = "offline",
        reservations: Optional[ReservationBook] = None,
        hub_min_downstream: int = HUB_DOWNSTREAM_THRESHOLD,
        hub_cooldown_s: float = DEFAULT_HUB_COOLDOWN_S,
        hub_wake_dist: float = DEFAULT_HUB_WAKE_MOVE_DIST,
        hub_max_restarts: int = DEFAULT_HUB_MAX_RESTARTS,
        recon_interval_s: float = DEFAULT_RECON_INTERVAL_S,
        recon_initial_delay_s: float = DEFAULT_RECON_INITIAL_DELAY_S,
        clock: Callable[[], float] = time.monotonic,
        gate_campaign_tiers: bool = False,
        gate_first_iron: bool = False,
        read_block: BlockReader | None = None,
        station_client=None,
    ):
        self.registry = REGISTRY if registry is None else registry
        self.min_verified = min_verified
        self.reservations = reservations
        self.station_client = station_client
        self.ledger: tuple[GoalSpec, ...] = tuple(ledger)
        self.ledger_map: dict[str, GoalSpec] = {g.id: g for g in self.ledger}
        default_stages = OFFICIAL_CAMPAIGN_STAGES if min_verified == "live" else DEFAULT_CAMPAIGN_STAGES
        self.include_stages: tuple[str, ...] = tuple(default_stages if include_stages is None else include_stages)
        self.target_goal: Optional[str] = target_goal
        self._autonomous_target = False
        self._post_diamond_survey_until = float("-inf")
        self._campaign_copper_targets: Callable[[], tuple[str, ...]] | None = None
        self._gate_campaign_tiers = gate_campaign_tiers
        self._set_first_iron_gate(gate_first_iron)
        self._first_iron_obtained = False
        self._allow_diamond_prereqs = bool(target_goal)
        self.telemetry: dict[str, Any] = dict(telemetry) if telemetry else {}
        self.active_goals: tuple[GoalSpec, ...] = resolve_active_goals(
            self.ledger,
            include_stages=self.include_stages,
            target_goal=self.target_goal,
        )
        self._night_work_goals = self.active_goals
        self.completed_advancements: set[str] = set()
        self.ep_goal_fails: dict[str, int] = {}
        self._side_stopped_meta: dict[str, tuple[float, _ChunkPosition | None]] = {}
        self._side_trip_holds: dict[str, float] = {}
        self.breakout: BreakoutControl | None = None
        self._strategic_landmark_work = False
        self.ep_goal_elapsed: dict[str, float] = {}
        self._last_selected_goal_id: Optional[str] = None
        self._nether_backup_attempt: tuple[State, tuple[str, int, int]] | None = None
        self._nether_optional_gear_attempt: Optional[tuple[str, int, int]] = None
        self._nether_bail = NetherBail()
        # Outcome callbacks run after the skill; read the latest status, not its dispatch position.
        self._observed_state: State | None = None
        self._environment_blocks: dict[str, _EnvironmentBlock] = {}
        self._night_furnace_failures: deque[tuple[bool, NightFurnaceFailure]] = deque(maxlen=8)
        self._observation_misses: dict[str, int] = {}
        self._quick_env_fails: dict[str, int] = {}
        self._abandoned_goals: set[str] = set()
        self._stopped_focus_goals: set[str] = set()
        self._recovery_cooldown_keys: Collection[str] = ()
        self._last_expand_cooldown: Optional[tuple[str, float]] = None
        self._last_expand_mine_retry: Optional[MineRetry] = None
        self._last_expand_supply_goal_id: str | None = None
        self._close_fight: Optional[_CloseFight] = None
        self._close_hurt_receipt: Optional[tuple[float, Optional[str], dict]] = None
        self._env_recovery_counts: dict[tuple[str, int, int], int] = {}
        self._focused_env_relocations = 0
        self._focused_relocation_start: tuple[str, tuple[str, int, int], _ChunkPosition] | None = None
        self._goal_env_recovery_streak: dict[tuple[str, str], _GoalEnvRecovery] = {}
        self._goal_env_work_for: str | None = None
        self._first_iron_relocate_until: dict[tuple[str, int, int], float] = {}
        self._routine_explore_counts: dict[tuple[_Chunk, str], int] = {}
        self._goal_routine_explore_streak: dict[str, int] = {}
        self._night_medium_scout_cells: set[tuple[str, int, int]] = set()
        self._env_recovery_death_epoch = 0
        self._max_env_recovery_per_cell: int = 4
        self._clock: Callable[[], float] = clock
        self._food_search = FoodSearchBudget()
        self._sleep_wait = SleepWait(clock)
        self._day_shelter = DayShelterYield(clock)
        self._surface_wood = SurfaceWoodRefill()
        self._read_block = read_block
        self._floating_surface = FloatingSurfaceBudget()
        self._first_ready_at: Optional[float] = None
        self._idle_unstick_since: Optional[tuple[tuple[str, int, int, int], float]] = None
        self._idle_unstick_attempts: dict[tuple[str, int, int, int], deque[float]] = {}
        self.hub_cooldown_s: float = max(0.0, float(hub_cooldown_s))
        self.hub_wake_dist: float = max(1.0, float(hub_wake_dist))
        self.hub_max_restarts: int = max(0, int(hub_max_restarts))
        self.hub_goal_ids = compute_hub_goal_ids(self.ledger, min_downstream=hub_min_downstream).union(
            CORE_MAINLINE_GOALS & self.ledger_map.keys()
        )
        self._hub_suspensions: dict[str, _HubSuspension] = {}
        self._on_goal_unavailable: Optional[Callable[[str], None]] = None
        self._hub_restart_counts: dict[str, int] = {}
        self._last_observed_pos: tuple[str, float, float] = ("overworld", 0.0, 0.0)
        self._fallback_explore_turn: int = 0
        self._routine_explore = RoutineExploreBudget()
        self._iron_pick_explore = RoutineExploreBudget(iron_pick=True)
        self._routine_explore_candidate: tuple[Skill, str] | None = None
        self._night_wood_attempted = False
        self._night_diamond_wait_until: float | None = None
        self._surface_iron_wait: tuple[FurnaceLease, float] | None = None
        self._wood_stock_pending: Optional[tuple[Skill, State]] = None
        self._wood_stock_failures: Optional[_WoodStockFailures] = None
        self.recon_interval_s: float = max(0.0, float(recon_interval_s))
        self.recon_initial_delay_s: float = max(0.0, float(recon_initial_delay_s))
        self._recon_started_at: float = float(self._clock())
        self._last_recon_at: Optional[float] = None

    def _set_first_iron_gate(self, enabled: bool) -> None:
        self._gate_first_iron = enabled and all(
            gid in self.ledger_map and self.ledger_map[gid].stage in self.include_stages for gid in FIRST_IRON_GOALS
        )

    def release_target_goal(self, state: State, *, stopped_out: bool) -> None:
        """Return to the campaign ledger without losing observations or stop-loss accounting."""
        if stopped_out:
            now = self._clock()
            pos = _environment_position(state.st)
            for gid in normalize_goal_ids(self.target_goal):
                spec = self.ledger_map[gid]
                if is_goal_achieved(spec, state, self.completed_advancements):
                    continue
                self._stopped_focus_goals.add(gid)
                self._abandoned_goals.add(gid)
                self._hub_suspensions.pop(gid, None)
                if gid not in _FAST_RECOVERY_GOALS and gid not in self._side_stopped_meta:
                    # A focused stop-out used to be permanent for the rest of the 8h run,
                    # so a lead that only needed a new chunk (<2 min into the segment) was
                    # never retried. Keep the stop site and let the ordinary side-goal gate
                    # (600s and 48 horizontal blocks) hand it back to the campaign.
                    self._side_stopped_meta[gid] = (now, pos)
                    card_hit("C-1459", f"定向止损 {gid} 记下失败现场，冷却且换区块后交回战役复评")
        self.target_goal = None
        self._allow_diamond_prereqs = False
        self.active_goals = self._night_work_goals = resolve_active_goals(
            self.ledger, include_stages=self.include_stages,
        )
        self._last_selected_goal_id = None

    def stopped_focus_skill(self, skill: Skill, state: State) -> bool:
        """Skill-only model choices must not bypass the retired objective."""
        for gid in self._stopped_focus_goals:
            goal = self.ledger_map[gid].for_state(state)
            if goal.skill == skill.name and all(skill.args.get(key) == value for key, value in goal.skill_args):
                card_hit("C-1167", f"拒绝模型重派本段已止损目标 {gid}")
                return True
        return False

    def is_hub_goal(self, goal_id: Optional[str]) -> bool:
        """主线固定保护；其他枢纽按台账 DAG 下游闭包识别。"""
        return bool(goal_id and goal_id in self.hub_goal_ids)

    def _extract_pos(self, state: Optional[State]) -> tuple[str, float, float]:
        if state is None:
            return self._last_observed_pos
        st = state.snapshot()
        dim = str(st.get("dimension") or "overworld")
        pos = st.get("pos")
        if isinstance(pos, (list, tuple)) and len(pos) == 3:
            try:
                px, pz = float(pos[0]), float(pos[2])
                if math.isfinite(px) and math.isfinite(pz):
                    self._last_observed_pos = (dim, px, pz)
                    return self._last_observed_pos
            except (TypeError, ValueError):
                pass
        return self._last_observed_pos

    def _next_hub_cooldown(self, restart_count: int) -> float:
        scale = min(3.0, 1.0 + (2.0 / 3.0) * max(0, int(restart_count)))
        return round(self.hub_cooldown_s * scale, 1)

    def _goal_cooldown_keys(self, goal_id: str, state: State) -> Iterator[str]:
        spec = self.ledger_map.get(goal_id)
        if spec is None:
            return
        for sname, sargs in ((spec.skill, spec.args_dict), *((fb_s, dict(fb_a)) for _, fb_s, fb_a in spec.gather_fallbacks)):
            cls = self.registry.get(sname)
            if cls is None:
                continue
            bound, errs = bind_args(cls, sargs or {})
            if not errs:
                yield cls(**bound).cooldown_key(state)
                if sname == spec.skill and issubclass(cls, CraftGear):
                    if goal_id == PICKAXE_PREP_GOAL:
                        yield cls._PICKAXE_PREP_KEY
                    elif goal_id == "upgrade_tools":
                        yield cls._STONE_PICK_PREP_KEY

    def _clear_single_goal_cooldown(self, goal_id: str, state: State) -> None:
        for key in self._goal_cooldown_keys(goal_id, state):
            skill_base._COOLDOWN.pop(key, None)

    def mark_goal_stopped_out(
        self, goal_id: str, state: State | None, *, now: float | None = None,
    ) -> None:
        """Keep the first stop site until this failure budget is reopened."""
        spec = self.ledger_map[goal_id]
        if spec.max_fails_per_ep > 0:
            self.ep_goal_fails[goal_id] = max(self.ep_goal_fails.get(goal_id, 0), spec.max_fails_per_ep)
        if goal_id not in _FAST_RECOVERY_GOALS and goal_id not in self._side_stopped_meta:
            pos = _environment_position(state.st) if state is not None else None
            self._side_stopped_meta[goal_id] = (self._clock() if now is None else now, pos)
            card_hit("C-396", f"{goal_id} 支线止损，记录冷却与位移起点")

    def _side_goal_ready_to_revive(self, goal_id: str, state: State, now: float) -> bool:
        meta = self._side_stopped_meta.get(goal_id)
        if meta is None:
            return False
        stopped_at, stopped_pos = meta
        if now - stopped_at < _SIDE_REVIVE_DELAY_S or stopped_pos is None:
            return False
        current = _environment_position(state.st)
        return (
            current is not None and current[0][0] == stopped_pos[0][0]
            and math.hypot(current[1] - stopped_pos[1], current[2] - stopped_pos[2]) >= _SIDE_REVIVE_MOVE_DIST
        )

    def suspend_hub_goal(self, goal_id: str, *, state: Optional[State] = None, reason: str = "") -> bool:
        """挂起枢纽；只有主线之外的枢纽可耗尽累计重启额度。"""
        if (not goal_id or goal_id not in self.ledger_map or goal_id in self._stopped_focus_goals
                or not self.is_hub_goal(goal_id)):
            return False
        if self._on_goal_unavailable is not None:
            self._on_goal_unavailable(goal_id)
        now = self._clock()
        core = goal_id in _CORE_HUB_GOALS
        mainline = goal_id in CORE_MAINLINE_GOALS
        if goal_id in self._hub_suspensions:
            if self._last_selected_goal_id == goal_id:
                self._last_selected_goal_id = None
            return True
        restarts = self._hub_restart_counts.get(goal_id, 0)
        restart_cap = 0 < self.hub_max_restarts <= restarts
        if restart_cap and mainline and not core:
            card_hit("C-148", f"{goal_id} 达到枢纽重启上限，仍只临时挂起")
        if restart_cap and not mainline:
            self._abandoned_goals.add(goal_id)
            self.mark_goal_stopped_out(goal_id, state, now=now)
            if self._last_selected_goal_id == goal_id:
                self._last_selected_goal_id = None
            return False
        dim, px, pz = self._extract_pos(state)
        self._hub_suspensions[goal_id] = _HubSuspension(
            goal_id=goal_id,
            dimension=dim,
            x=px,
            z=pz,
            suspended_at=now,
            cooldown_s=min(self.hub_cooldown_s, _CORE_HUB_COOLDOWN_S) if core else self._next_hub_cooldown(restarts),
            restart_count=restarts,
            reason=reason,
            prospecting_iron=goal_id == "smelt_iron" and (state is None or not SmeltIron.has_furnace_work(state)),
            surface_scope=state.world_scope() if (
                goal_id == MineDiamond.name and state is not None and is_underground(state)
            ) else None,
        )
        if not mainline:
            self._abandoned_goals.add(goal_id)
        self.mark_goal_stopped_out(goal_id, state, now=now)
        if self._last_selected_goal_id == goal_id:
            self._last_selected_goal_id = None
        return True

    def _wake_hub(
        self, goal_id: str, suspension: _HubSuspension, state: State, *, reset_elapsed: bool = True,
    ) -> None:
        del self._hub_suspensions[goal_id]
        self._abandoned_goals.discard(goal_id)
        self.ep_goal_fails[goal_id] = 0
        self._side_stopped_meta.pop(goal_id, None)
        if reset_elapsed and goal_id in self.ep_goal_elapsed:
            self.ep_goal_elapsed[goal_id] = 0.0
        self._hub_restart_counts[goal_id] = suspension.restart_count + 1
        # A phase switch is not evidence that either iron failure has cleared.
        phase_changed = goal_id == "smelt_iron" and suspension.prospecting_iron == SmeltIron.has_furnace_work(state)
        if not phase_changed:
            self._clear_single_goal_cooldown(goal_id, state)

    def record_environment_block(
        self, skill: Skill, error: EnvBlocked, state: State, *, elapsed_s: Optional[float] = None,
    ) -> None:
        self._day_shelter.finish_attempt(
            skill.name, False, elapsed_s or 0.0, self.completed_advancements, self.active_goals, skill=skill,
        )
        self._extract_pos(state)
        if brake_ledger.temporary_worksite_failure(str(error), error):
            card_hit("C-981", "临时工位旧环境失败不写目标冷却")
            self._last_selected_goal_id = None
            return
        self._food_search.record_gather_result(state, skill, missing_food=error.missing_predicate == "food_source")
        record_barren_failure(state, skill, error)
        if isinstance(skill, ReturnToSurface) or (
            skill.name == "gather_wood" and error.missing_predicate == "mine_exit_route"
        ):
            if not isinstance(skill, ReturnToSurface):
                remember_underground(state)
            self._wood_stock_pending = self._last_selected_goal_id = None
            return
        if error.missing_predicate == "mine_exit_pickaxe":
            remember_mine_exit_block(state)
        key = skill.attempted_scope
        gid = self._last_selected_goal_id
        if (gid not in CORE_MAINLINE_GOALS and (goal := self.ledger_map.get(gid)) is not None
                and _goal_uses_skill(goal.for_state(state), skill.name) and record_goal_env_failure(gid, state, error)):
            # The goal owns the retry deadline; a second local block must not mask it.
            self._environment_blocks.pop(key, None)
            self._environment_blocks.pop(f"goal:{gid}:fast_env", None)
            self._quick_env_fails.pop(gid, None)
            self.clear_observation_streak(key)
            self._last_selected_goal_id = None
            return
        if (not isinstance(error, BedWindowPause) and gid in SMALL_GOALS and elapsed_s is not None
                and _goal_uses_skill(self.ledger_map[gid], skill.name)):
            if elapsed_s < 1.0:
                misses = self._quick_env_fails.get(gid, 0) + 1
                if misses >= _SMALL_GOAL_ENV_FAIL_LIMIT:
                    self._quick_env_fails.pop(gid, None)
                    cooldown = EnvBlocked(
                        "连续两次快速环境失败，暂停目标 300 秒",
                        missing_predicate="small_goal_stop_loss", searched_volume=error.searched_volume,
                        wake_on="cooldown", retry_after_s=_SMALL_GOAL_ENV_COOLDOWN_S,
                    )
                    block = self._environment_blocks[f"goal:{gid}:fast_env"] = _EnvironmentBlock(self._clock)
                    block.record(_EnvironmentFailure.observe(cooldown, state, state.snapshot(), now=self._clock()))
                else:
                    self._quick_env_fails[gid] = misses
            else:
                self._quick_env_fails.pop(gid, None)
        if error.wake_on in OBSERVATION_WAKES:
            misses = min(2, self._observation_misses.get(key, 0) + 1)
            self._observation_misses[key] = misses
            block = self._environment_blocks.get(key)
            if block is None:
                block = self._environment_blocks[key] = _EnvironmentBlock(self._clock)
            block.blocked_cells.clear()
            block.blocked_sites.clear()
            block.record(_EnvironmentFailure(
                error, False, _environment_position(state.snapshot()), OpportunityWait.for_failure(error, skill, state),
            ))
            block.observation_goal_id = self._last_selected_goal_id or {
                "acq:combat:any:none": "kill_a_mob", "t2:aquatic_fish": "tactical_fishing",
            }.get(key, key.removeprefix("goal:"))
            block.observation_cooldown_until = self._clock() + _OBSERVATION_COOLDOWN_S if misses >= 2 else 0.0
            reason = "连续缺目标，冷却 600 秒" if misses >= 2 else "缺目标证据，换区块也不解封"
            card_hit("C-292", f"{block.observation_goal_id}: {reason}")
            self._last_selected_goal_id = None
            return
        self.clear_observation_streak(key)
        if (error.wake_on == "food_lease_ready" or isinstance(error, ShelterTerrainBlocked)
                or error.missing_predicate in (COVERED_MINE_STAIR, SURFACE_MINE_ENTRY_DIRECTION)):
            # The skill owns wake conditions; a generic block would outlive them.
            self._last_selected_goal_id = None
            return
        night_craft = isinstance(skill, CraftGear) and key == CraftGear.night_furnace_scope
        if ((night_craft and error.missing_predicate == NIGHT_LOCAL_FURNACE_WORKSITE)
                or (isinstance(skill, SmeltIron) and skill.night_furnace and not skill.args["collect_only"]
                    and error.missing_predicate == "station_ready:furnace")):
            if (miss := NightFurnaceFailure.observe(state, state.snapshot())) is not None:
                self._night_furnace_failures.append((night_craft, miss))
                card_hit("C-285", "夜间炉具或合炉工位确认不可用，挂起同一工作区")
            self._last_selected_goal_id = None
            return
        now = self._clock()
        startup = self._first_ready_at is not None and now - self._first_ready_at < FOOD_SOURCE_STARTUP_WINDOW_S
        failure = _EnvironmentFailure.observe(error, state, state.snapshot(), now=now, startup=startup)

        def record(goal: str) -> None:
            block = self._environment_blocks.get(goal)
            if block is None:
                block = self._environment_blocks[goal] = _EnvironmentBlock(self._clock)
            block.record(failure)

        if isinstance(error, HuntStanceBlocked):
            record(HuntMob.goal)
        elif skill.name == "craft_gear" and error.missing_predicate == CRAFT_TABLE_WORKSITE:
            # Different recipes cannot change the same missing 3×3 worksite.
            cls = type(skill)
            for item in cls.params["item"].choices:
                if item != "stick":
                    record(cls.goal.format(item=item))
            if skill.goal in (CraftGear._PICKAXE_PREP_KEY, CraftGear._STONE_PICK_PREP_KEY):
                record(skill.attempted_scope)
        elif (getattr(skill, "covered_mining", False)
              and error.missing_predicate in (COVERED_MINING_STAIR, "shelter_pick_durability")):
            record(f"covered:{skill.name}")
        elif (isinstance(skill, GatherFood) and error.missing_predicate == "inventory:space"
              and error.wake_on == "inventory_changed"):
            # Preserve each mode's other holds; this one depends only on the shared bag.
            record(_GATHER_FOOD_SPACE_SCOPE)
            record(key)
        else:
            record(skill.attempted_scope)
        self._finish_wood_stock_attempt(skill.name, ok=False, skill=skill)
        self._last_selected_goal_id = None

    def clear_observation_streak(self, goal_key: str) -> None:
        self._observation_misses.pop(goal_key, None)

    def roadside_opportunity_types(self) -> tuple[str, ...]:
        def entity_types(failure: _EnvironmentFailure) -> tuple[str, ...]:
            if failure.error.wake_on == "food_source_moved":
                return PASSIVE_FOOD_MOBS
            return failure.observation.entity_types() if failure.error.wake_on in OBSERVATION_WAKES else ()

        return tuple(dict.fromkeys(
            name for block in self._environment_blocks.values()
            if block.pending is not None for name in entity_types(block.pending)
        ))

    def refresh_environment_blocks(self, state: State, *, probe: bool = False) -> list[str]:
        """Refresh owned block records; a probe never prunes world evidence or changes hub state."""
        if not probe:
            self._observed_state = state
            self._food_search.observe(state)
            observe_diamond_pick(state)
            observe_armor_rebuild(state)
            if self._first_ready_at is None and state.ready:
                self._first_ready_at = self._clock()
        self._extract_pos(state)
        if self._environment_blocks:
            status = state.snapshot()
            current = _environment_position(status)
            for key, block in list(self._environment_blocks.items()):
                block.refresh(state, status, current, read_only=probe)
                if block.pending is None and not block.blocked_cells:
                    del self._environment_blocks[key]
        if probe:
            return []

        for gid in tuple(self._goal_routine_explore_streak):
            if not is_goal_achieved(self.ledger_map[gid].for_state(state), state, self.completed_advancements):
                continue
            if gid == "iron_tools" and iron_pick_restore_needed(
                state, self.active_goals, self.completed_advancements, target_ids=normalize_goal_ids(self.target_goal),
            ):
                continue  # An old advancement does not complete a live pick-replacement step.
            del self._goal_routine_explore_streak[gid]

        now = self._clock()
        woken_hubs: list[str] = []
        for gid, susp in list(self._hub_suspensions.items()):
            furnace_work = susp.prospecting_iron and (SmeltIron.has_iron_input(state) or has_ready_iron_lease(state))
            if furnace_work or susp.should_wake(state, now=now, move_dist=self.hub_wake_dist) is not None:
                if gid not in _FAST_RECOVERY_GOALS and not self._side_goal_ready_to_revive(gid, state, now):
                    card_hit("C-396", f"{gid} 枢纽常规唤醒仍须满足支线冷却与位移")
                    continue
                if furnace_work:
                    card_hit("C-148", "已有粗铁或可回收租约，提前解除探矿挂起")
                self._wake_hub(gid, susp, state)
                woken_hubs.append(gid)

        woken_set = set(woken_hubs)
        for gid in self.hub_goal_ids:
            if gid in self._hub_suspensions or gid in woken_set or gid in self._stopped_focus_goals:
                continue
            spec = self.ledger_map.get(gid)
            if spec is None or is_goal_achieved(spec, state, self.completed_advancements):
                continue
            if spec.max_fails_per_ep > 0 and int(self.ep_goal_fails.get(gid, 0)) >= spec.max_fails_per_ep:
                self.suspend_hub_goal(gid, state=state, reason="max_fails")
        return woken_hubs

    def environment_block(self, goal_key: str) -> Optional[EnvBlocked]:
        if goal_key.startswith(_HUNT_GOAL_PREFIX):
            stance = self._environment_blocks.get(HuntMob.goal)
            if stance is not None and (error := stance.error) is not None:
                card_hit("C-206", "未离开坏站位也无新承重证据，跳过猎怪")
                return error
        block = self._environment_blocks.get(goal_key)
        if block is not None and (error := block.error) is not None:
            return error
        if goal_key in (GatherFood.goal, GatherFood.hay_scope, "survival:gather_food_wide"):
            shared = self._environment_blocks.get(_GATHER_FOOD_SPACE_SCOPE)
            if shared is not None and (error := shared.error) is not None:
                card_hit("C-1153", f"{goal_key} 继承同一背包的补粮满包挂起")
                return error
        return None

    def _choose_mine_exit_pick_recovery(self, state: State) -> Optional[PlanDecision]:
        if state.in_safe_mode:
            return None
        due, item = mine_exit_pick_request(state)
        if due:
            cls = self.registry.get("craft_gear")
            if cls is not None and issubclass(cls, CraftGear) and skill_choice.meets_verification(cls, self.min_verified):
                skill = cls.for_mine_exit(item)
                if not skill.is_cooling():
                    card_hit("C-165", "返表失镐，派发就地补镐或沿已知退路换位")
                    return PlanDecision(skill, "rule", "返表失镐，核实就地补镐或沿已知退路换位")
        elif (remaining := mine_exit_pick_backoff_remaining(state)) > 0:
            # This bounded wait is not an ordinary skill cooldown or a stuck-goal escalation.
            return PlanDecision(None, "idle", "返表补镐短暂退避", cooldown_remaining_s=remaining,
                                idle_wake_on="mine_exit_pick_backoff")
        return None

    def _env_recovery_cell(self, state: State) -> tuple[str, int, int]:
        death_epoch = state.death_epoch
        if death_epoch != self._env_recovery_death_epoch:
            self._env_recovery_counts.clear()
            self._goal_env_recovery_streak.clear()
            self._first_iron_relocate_until.clear()
            self._routine_explore_counts.clear()
            self._night_medium_scout_cells.clear()
            self._env_recovery_death_epoch = death_epoch
        st = state.snapshot()
        pos = st.get("pos") or [0.0, 64.0, 0.0]
        try:
            cx, cz = math.floor(float(pos[0]) / 16.0), math.floor(float(pos[2]) / 16.0)
        except (TypeError, ValueError, IndexError):
            cx, cz = 0, 0
        return str(st.get("dimension") or "overworld"), cx, cz

    def abandon_goal(self, goal_id: Optional[str], *, state: Optional[State] = None) -> bool:
        """将反复空转失败的目标挂起或放弃：核心枢纽转为可恢复挂起，非枢纽叶目标按原规则本轮止损。"""
        if not goal_id or goal_id not in self.ledger_map:
            return False
        if self.is_hub_goal(goal_id):
            self.suspend_hub_goal(goal_id, state=state, reason="abandoned")
            return True
        if self._on_goal_unavailable is not None:
            self._on_goal_unavailable(goal_id)
        self._abandoned_goals.add(goal_id)
        self.mark_goal_stopped_out(goal_id, state)
        if self._last_selected_goal_id == goal_id:
            self._last_selected_goal_id = None
        return True

    def recover_exhausted_goals(
        self, state: State, *, now: Optional[float] = None, exclude_goals: Collection[str] = (),
    ) -> Optional[str]:
        """优先解冻核心枢纽；支线只有冷却并离开失败现场后才可重新评估。"""
        t_now = self._clock() if now is None else now
        candidates: list[tuple[int, float, str]] = []
        for goal in self.active_goals:
            gid = goal.id
            if gid in exclude_goals or gid in DEEP_DARK_GOALS:
                continue
            focused_stop = gid in self._stopped_focus_goals
            if focused_stop and (
                self._hub_suspensions.get(gid) is not None
                or not self._side_goal_ready_to_revive(gid, state, t_now)
            ):
                # A focused stop-out only stays retired while the bot is still at the
                # failure site; once it has cooled down and left, the goal is ordinary
                # side-goal material and may be re-evaluated by the campaign.
                continue
            suspension = self._hub_suspensions.get(gid)
            if suspension is not None and suspension.requires_surface_relocation(state):
                card_hit("C-1573", "无替代目标也不提前解冻尚未完成地表外迁的采钻")
                continue
            if gid in _CORE_HUB_GOALS and suspension is not None:
                remaining = max(0.0, suspension.suspended_at + suspension.cooldown_s - t_now)
                candidates.append((0, remaining, gid))
            elif gid in _FAST_RECOVERY_GOALS and suspension is not None:
                candidates.append((1, effective_goal_cost(goal, self.telemetry, state=state), gid))
            elif not self.target_goal and (
                gid in self._abandoned_goals or is_goal_stopped_out(goal, self.ep_goal_fails)
            ) and not is_goal_stopped_out(goal, ep_goal_elapsed=self.ep_goal_elapsed):
                if gid not in _FAST_RECOVERY_GOALS and not self._side_goal_ready_to_revive(gid, state, t_now):
                    card_hit("C-396", f"{gid} 未满足 600 秒与同维度水平位移 48 格，保留支线止损")
                    continue
                candidates.append((1, effective_goal_cost(goal, self.telemetry, state=state), gid))

        # 只在标准排序与战术展开都通过后提交解冻；探测不清除全局技能冷却。
        for priority, _, gid in sorted(candidates):
            suspension = self._hub_suspensions.get(gid)
            reset_elapsed = priority == 0
            trial = copy(self)
            trial._abandoned_goals = self._abandoned_goals - {gid}
            trial._hub_suspensions = dict(self._hub_suspensions)
            trial._hub_suspensions.pop(gid, None)
            trial.ep_goal_fails = dict(self.ep_goal_fails)
            trial.ep_goal_fails.pop(gid, None)
            if reset_elapsed and gid in self.ep_goal_elapsed:
                trial.ep_goal_elapsed = dict(self.ep_goal_elapsed)
                trial.ep_goal_elapsed.pop(gid)
            trial._recovery_cooldown_keys = frozenset(self._goal_cooldown_keys(gid, state))
            if trial.first_expandable_step(state, exclude_goals=exclude_goals, required_goal=gid) is None:
                continue
            if suspension is not None:
                self._wake_hub(gid, suspension, state, reset_elapsed=reset_elapsed)
                if gid in CORE_MAINLINE_GOALS and gid not in _CORE_HUB_GOALS:
                    card_hit("C-396", f"{gid} 无可展开替代目标，恢复已挂起的核心主线")
            else:
                self._abandoned_goals.discard(gid)
                self.ep_goal_fails.pop(gid, None)
                self._clear_single_goal_cooldown(gid, state)
                self._side_stopped_meta.pop(gid, None)
            if gid in self._stopped_focus_goals:
                self._stopped_focus_goals.discard(gid)
                card_hit("C-1459", f"定向止损的 {gid} 已冷却且离开失败现场，交回战役重新评估")
            if gid not in _FAST_RECOVERY_GOALS:
                card_hit("C-396", f"{gid} 冷却与位移均满足且可展开，恢复支线")
            return gid
        return None

    def clear_tactical_cooldowns(
        self,
        state: State,
        goal_id: Optional[str] = None,
        *,
        include_relocate: bool = False,
    ) -> list[str]:
        """清除导致原地冷却空转的战术技能冷却键；`include_relocate=True` 时一并解除外迁/逃生技能冷却。"""
        relocate_skills = {"scout_island", "emergency_escape"}
        keys: set[str] = set()

        def _collect_skill_key(name: str, args: Optional[dict]) -> None:
            if not include_relocate and name in relocate_skills:
                return
            cls = self.registry.get(name)
            if cls is None:
                return
            bound, errs = bind_args(cls, args or {})
            if not errs:
                keys.add(cls(**bound).cooldown_key(state))

        if goal_id and goal_id in self.ledger_map:
            g = self.ledger_map[goal_id]
            _collect_skill_key(g.skill, g.args_dict)
            for _, fb_skill, fb_args in g.gather_fallbacks:
                _collect_skill_key(fb_skill, dict(fb_args))

        for step in self._rank(state):
            g = step.step_goal
            _collect_skill_key(g.skill, g.args_dict)
            for _, fb_skill, fb_args in g.gather_fallbacks:
                _collect_skill_key(fb_skill, dict(fb_args))

        if include_relocate:
            for rname in ("scout_island", "emergency_escape"):
                cls = self.registry.get(rname)
                if cls is not None:
                    bound, errs = bind_args(cls, {})
                    if not errs:
                        keys.add(cls.goal.format(**bound))
                    elif "{" not in cls.goal:
                        keys.add(cls.goal)
                    intent_param = cls.params.get("intent")
                    if intent_param is not None and intent_param.choices:
                        for choice in intent_param.choices:
                            b2, e2 = bind_args(cls, {"intent": choice})
                            if not e2:
                                keys.add(cls.goal.format(**b2))

        # 回炉/仅烹煮失败不妨碍目标推进，不能用原地解冻逻辑重派。
        keys.discard(COOK_ONLY_COOLDOWN_KEY)
        cleared: list[str] = []
        for k in sorted(keys):
            if k in skill_base._COOLDOWN:
                skill_base._COOLDOWN.pop(k, None)
                cleared.append(k)

        if not cleared and skill_base._COOLDOWN:
            reloc_goals: set[str] = set()
            for rname in relocate_skills:
                cls = self.registry.get(rname)
                if cls is not None:
                    if "{" not in cls.goal:
                        reloc_goals.add(cls.goal)
                    intent_param = cls.params.get("intent")
                    if intent_param is not None and intent_param.choices:
                        for choice in intent_param.choices:
                            b2, e2 = bind_args(cls, {"intent": choice})
                            if not e2:
                                reloc_goals.add(cls.goal.format(**b2))
            for k in list(skill_base._COOLDOWN):
                if k == COOK_ONLY_COOLDOWN_KEY or (not include_relocate and k in reloc_goals):
                    continue
                skill_base._COOLDOWN.pop(k, None)
                cleared.append(k)
        return cleared

    def _build_emergency_escape(
        self, intent: str, state: State, *, confirmed: bool = False, ignore_cooldown: bool = False,
    ) -> Optional[Skill]:
        cls = self.registry.get("emergency_escape")
        if cls is None and self.registry is REGISTRY:
            try:
                from ..skills import safety_escape as _safety_escape  # noqa: F401
                cls = self.registry.get("emergency_escape")
            except Exception:
                cls = None
        if cls is None or not skill_choice.meets_verification(cls, self.min_verified) or (not confirmed and cls.blocked(state)):
            return None
        args: dict[str, Any] = {}
        intent_param = cls.params.get("intent")
        if intent == "in_wall" and (intent_param is None or intent not in (intent_param.choices or ())):
            return None  # Physical suffocation must never fall back to hostile escape.
        if intent_param is not None:
            choices = tuple(intent_param.choices or ())
            if choices:
                if intent in choices:
                    args["intent"] = intent
                elif intent == "escape_lava" and "douse" in choices:
                    args["intent"] = "douse"
                elif "flee" in choices:
                    args["intent"] = "flee"
            else:
                args["intent"] = "douse" if intent == "escape_lava" else intent
        if confirmed:
            # A fresh scan after reconnect establishes the hazard even beyond the normal 12-block start gate.
            return cls(**args)
        return self._try_make("emergency_escape", args, state, ignore_cooldown=ignore_cooldown)

    def _surface_dispatch_deferred(self, state: State, *, safety_return: bool = False) -> bool:
        return return_deferred(state, safety_return=safety_return) or (
            brake_ledger.area_banned(ReturnToSurface.name, state, now=self._clock(), safety_return=safety_return)
            and is_underground(state)
        )

    def choose_local_obsidian_retry(self, state: State, *, blocked_goal_id: str | None = None) -> Optional[PlanDecision]:
        st = state.st
        if (not is_underground(state) or return_pending(state) or state.in_safe_mode
                or state.hp < 12 or st.get("food", 20) < 6 or self._mine_food_return_needed(state, st)
                or not diamond_pick_available(state) or mine_shelter_retreat(state, st)
                or safety_retry_remaining(state) is not None
                or _extract_escape_intent(state, record_night_water=False) is not None):
            return None
        completed = self.completed_advancements | state.completed_advancements
        memo = memo_for(state)
        for gid, count in (("enter_the_nether", memo.portal_obsidian_target()), ("form_obsidian", 1)):
            goal = self.ledger_map.get(gid)
            if (goal not in self.active_goals or gid in self._abandoned_goals or gid in self._hub_suspensions
                    or is_goal_achieved(goal, state, completed)
                    or (gid == "enter_the_nether" and memo.has_active_portal(dimension="overworld"))
                    or state.count("obsidian") >= count):
                continue
            if not underground_obsidian_lead(state):
                return None
            owner = blocked_goal_id or ("form_obsidian" if state.count("obsidian") == 0
                                        and "minecraft:story/form_obsidian" not in completed else gid)
            if gid == "enter_the_nether" and count == PORTAL_OBSIDIAN_COUNT:
                count = self._portal_obsidian_gather_count(state)
            args = {"count": count}
            skill, _, remaining = self._diagnose_skill(MineObsidian.name, args, state)
            if skill is not None:
                return self._goal_decision(skill, "留井开采已知黑曜石或复核岩浆岸", for_goal_id=owner)
            if remaining is None:
                scope = MineObsidian(**args).cooldown_key(state)
                if (error := self.environment_block(scope)) is not None:
                    remaining = self._env_cooldown_remaining(error)
            return PlanDecision(None, "idle", "留井等待黑曜石作业冷却", objective_deferred=True,
                                blocked_goal_id=owner, cooldown_blocked=True, idle_wake_on=MINE_RETRY_WAKE,
                                cooldown_remaining_s=min(15.0, remaining) if remaining and remaining > 0 else 5.0)
        return None

    def _choose_surface_return(
        self, state: State, reason: str, *, safety_return: bool = False, recheck_mine_work: bool = False,
    ) -> PlanDecision:
        if (retreat := safety_retry_remaining(state)) is not None:
            # The safety stop was recorded inside the skill; do not hand the
            # ascent straight back to the same nearby mob.
            card_hit("C-1544", "返表连续近敌中断，短退避优先于立即重派")
            return PlanDecision(None, "idle", f"返表近敌短暂退避：{reason}", objective_deferred=True,
                                idle_wake_on=MINE_RETURN_WAKE, cooldown_blocked=True,
                                cooldown_remaining_s=retreat, brake_safety_return=safety_return)
        if not safety_return and (local := self.choose_local_obsidian_retry(state)) is not None:
            card_hit("C-1624", "已知矿下黑曜石或岩浆池，取代非安全返表")
            return local
        if self._surface_dispatch_deferred(state, safety_return=safety_return):
            remaining = brake_ledger.area_ban_remaining(
                ReturnToSurface.name, state, now=self._clock(), safety_return=safety_return,
            )
            if remaining > 0:
                # MINE_RETURN_WAKE bypasses same-position idle escalation in the loop.
                card_hit("C-1572", "返表区域禁用，改交同位停滞升级并短期复核")
                return PlanDecision(None, "idle", f"地下返表区域暂禁：{reason}",
                                    objective_deferred=True, env_stalled=True, idle_wake_on="cooldown",
                                    cooldown_remaining_s=min(remaining, _IDLE_RECHECK_S))
            retry_after = route_retry_remaining(state)
            if not safety_return and retry_after is None and has_usable_pick(state):
                card_hit("C-1344", "返表缺少唤醒期限，标为环境受阻（C-886）")
                card_hit("C-1406", "C-1400：无退避期限的返表挂起改为十秒复核")
                return PlanDecision(None, "idle", f"当前矿道返表暂缓：{reason}",
                                    objective_deferred=True, env_stalled=True, idle_wake_on=MINE_RETURN_WAKE,
                                    cooldown_remaining_s=10.0)
            card_hit("C-1049", "返表暂缓时等待矿道重查期限或证据变化")
            cooldown_blocked = retry_after is not None
            if not safety_return and (retry_after is None or recheck_mine_work):
                retry_after = min(15.0, max(5.0, retry_after or 0.0))
                card_hit("C-1340", "常规返表暂缓，限时复检矿道作业")
            return PlanDecision(None, "idle", f"当前矿道返表暂缓：{reason}", objective_deferred=True,
                                idle_wake_on=MINE_RETURN_WAKE, cooldown_blocked=cooldown_blocked,
                                cooldown_remaining_s=retry_after, brake_safety_return=safety_return)
        self._last_selected_goal_id = self._wood_stock_pending = None
        skill, _, remaining = self._diagnose_skill(ReturnToSurface.name, {}, state, safety_return=safety_return)
        if skill is not None:
            if safety_return and isinstance(skill, ReturnToSurface):
                skill.safety_return = True
            card_hit("C-105", reason)
            return PlanDecision(skill, "rule", f"地下矿道先返表：{reason}", objective_deferred=True,
                                brake_safety_return=safety_return)
        if remaining is None:
            remaining = landing_retry_remaining(state) or route_retry_remaining(state)
        if remaining is not None and remaining > 0:
            card_hit("C-539", "返表按冷却或落点重查期限恢复，不必等矿道变化")
            return PlanDecision(None, "idle", f"地下返表短暂退避：{reason}", objective_deferred=True,
                                idle_wake_on=MINE_RETURN_WAKE, cooldown_blocked=True, cooldown_remaining_s=remaining,
                                brake_safety_return=safety_return)
        if not safety_return and has_usable_pick(state):
            card_hit("C-1344", "返表无定时重试，释放常规派工（C-886）")
            return PlanDecision(None, "idle", f"地下矿道等待返表条件：{reason}",
                                objective_deferred=True, env_stalled=True)
        if not safety_return:
            card_hit("C-1340", "返表暂不可派且无冷却期限，短等后复检")
        return PlanDecision(None, "idle", f"地下矿道等待返表条件：{reason}", objective_deferred=True,
                            idle_wake_on=MINE_RETURN_WAKE, cooldown_remaining_s=None if safety_return else 5.0,
                            brake_safety_return=safety_return)

    def _required_surface_return(self, state: State, *, allow_pickaxe_prep: bool = True) -> Optional[PlanDecision]:
        if is_underground(state) and not return_deferred(state):
            if return_pending(state):
                safety_return = (not (has_usable_pick(state) or can_make_local_pick(state))
                                 or critical_food_shortage(state))
                if not safety_return and self.brake_blocks(ReturnToSurface.name, state):
                    defer_pending_return(state)
                    card_hit("C-1344", "同因连撞封禁返表，放行地下作业（C-886）")
                    card_hit("C-1002", "返表区域禁用，解除挂起优先级并放行地下作业")
                    return None
                choice = self._choose_surface_return(state, "继续已开始的返表任务", safety_return=safety_return)
                if not safety_return and choice.env_stalled and has_usable_pick(state):
                    return None
                return choice
            if not has_usable_pick(state) and not can_make_local_pick(state):
                if (replacement := self._choose_brake_response(state, pick_only=True)) is not None:
                    return replacement
                # A viable goal-local attempt may make mining possible without an ascent.
                if (allow_pickaxe_prep and mine_pick_prep_item(state) is not None
                        and (goal := self.ledger_map.get(PICKAXE_PREP_GOAL)) is not None
                        and goal in self.active_goals
                        and self._diagnose_goal_skill(goal, goal.args_dict, state)[0] is not None):
                    return None
                return self._choose_surface_return(state, "无可用镐且无法原地补镐", safety_return=True)
        return None

    @staticmethod
    def _requires_surface_skill(name: str, state: State, args: Mapping | None = None) -> bool:
        if name == "build_and_enter_portal":
            return needs_surface_portal_cast(state)
        if name == "manage_camp_chest" and args:
            mode = args.get("mode")
            if (mode == FIELD_STASH_MODE or (mode == "withdraw" and args.get("item", "auto") != "auto")
                    or (mode == "deposit" and inventory_pressure(state))):
                return False
        if name == "gather_food" and args and args.get("bed_source") == "string":
            return False
        if name == DecoratedPotSherds.name:
            return (DecoratedPotSherds.archaeology_pending(state)
                    and not DecoratedPotSherds.has_underground_pot_route(state))
        return name in _SURFACE_SKILLS and (
            name != NightShelter.name or not (shelter_at_stance(state, state.st) or can_seal_mine(state, state.st))
        )

    def _mine_departure_skill(self, state: State, skill: Skill) -> bool:
        return skill.name == ReturnToSurface.name or self._requires_surface_skill(skill.name, state, skill.args)

    def _night_hold_local_step(self, state: State, skill: Skill, root_id: str) -> bool:
        # Don't start a new mining trip solely to fund zero-score armor.
        return (not self._mine_departure_skill(state, skill)
                and not (root_id == FULL_DIAMOND_ARMOR and skill.name == MineDiamond.name))

    def _elective_mine_departure(self, state: State, choice: PlanDecision) -> bool:
        return (choice.skill is not None and not (choice.brake_safety_return or choice.safety_escape)
                and self._mine_departure_skill(state, choice.skill))

    def _focused_lava_chain_dawn_wait(self, state: State) -> Optional[PlanDecision]:
        if (self.target_goal == "lava_bucket" and not self._autonomous_target
                and (goal := self.ledger_map.get("lava_bucket")) is not None
                and not is_goal_achieved(goal, state, self.completed_advancements)
                and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                and surface_lava_waits_for_dawn(state)):
            card_hit("C-1398", "已知岩浆远行等天亮，保留定向目标且不派夜间盲探")
            return PlanDecision(None, "idle", "等待天亮后赴已知岩浆点",
                                objective_deferred=True, idle_wake_on="day")
        if (self.target_goal == "enter_the_nether"
                and (goal := self.ledger_map.get("enter_the_nether")) is not None
                and not is_goal_achieved(goal, state, self.completed_advancements)
                and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                and not state.count("iron_ingot") and is_night_shelter_window(state.st)
                and _exposed_mine_stance(state) and portal_cast_needs_ignition(state)
                and not first_diamond_precedes_lava(state, memo_for(state), self.completed_advancements)
                and not memo_for(state).has_active_portal(dimension="overworld")):
            card_hit("C-1579", "夜间露天缺点火铁锭，保留铸门目标，不改派采黑曜石")
            if (reason := _night_shelter_reason(state)) and (shelter := self._try_make("night_shelter", {}, state)):
                return PlanDecision(shelter, "rule", reason, objective_deferred=True)
            return PlanDecision(None, "idle", "等待天亮后补铸门点火用铁锭",
                                objective_deferred=True, idle_wake_on="day")
        return None

    @staticmethod
    def _at_diamond_camp(state: State) -> bool:
        camp = diamond_camp(state)
        return camp is not None and at_camp(state.st, camp) and not camp_kit_block(state)

    @staticmethod
    def _needs_night_diamond_prep(state: State) -> bool:
        return (not state.inventory_dirty and state.count("diamond") < 3
                and not state.count("diamond_pickaxe") and not diamond_pick_available(state)
                and is_underground(state))

    def _resume_night_diamond_prep(self, state: State) -> Optional[PlanDecision]:
        if not self._needs_night_diamond_prep(state):
            return None
        mine = self._try_make(MineDiamond.name, {"count": 3}, state)
        if mine is None and not self.environment_block("covered:mine_diamond"):
            covered_mine = MineDiamond(count=3)
            covered_mine.covered_mining = True
            covered_mine.start_from_shelter = shelter_at_stance(state, state.st) is not None
            if (mine := self._ready_restricted_work(covered_mine, state)) is not None:
                self.configure_dispatch(mine, state)
                card_hit("C-1622", "普通采钻未就绪，夜间从已知覆盖矿道续挖第三颗钻")
        if mine is None:
            return None
        self._last_selected_goal_id = "prep_diamond_pickaxe"
        card_hit("C-1619", "夜间暂缓地表任务，在井下续挖至三钻补首把钻镐")
        return PlanDecision(mine, "rule", "夜间留井续挖三钻以备钻石镐",
                            objective_deferred=True, goal_work_for="prep_diamond_pickaxe")

    def _night_mine_surface_wait(
        self, state: State, skill_name: str, *, food_return: bool, resume_diamond: bool = True,
    ) -> Optional[PlanDecision]:
        st = state.st
        pos = st.get("pos")
        known_mine = pos is not None and is_in_known_mine(state, pos)
        camp_hold = pos is not None and not known_mine and self._at_diamond_camp(state)
        if ((not self.target_goal or self._autonomous_target) and not return_pending(state)
                and is_mine_night_window(st) and not food_return
                and best_pickaxe(state) in STONE_OR_BETTER_PICKS
                and pos
                and (known_mine or camp_hold)
                and safe_for_night_work(state, st, clear_dist=12.0)):
            if self._active_portal_night_crossing_ready(state):
                card_hit("C-1634", "已有活动门，夜间矿道不再挂起常规目标至天亮")
                return None
            self._last_selected_goal_id = None
            if (shelter := shelter_at_stance(state, st)) is not None:
                return self._choose_shelter_work(state, st, shelter)
            if (seal := self._choose_dusk_mine_seal(state, st)) is not None:
                return seal
            if is_night_shelter_window(st):
                if resume_diamond and (mine := self._resume_night_diamond_prep(state)) is not None:
                    return mine
                if (resume_diamond and known_mine and self._needs_night_diamond_prep(state)
                        and is_in_known_mine(state, pos, require_record=True)
                        and (work := self._choose_night_mining_skill(
                            state, covered=True, shelter=shelter,
                        )) is not None):
                    card_hit("C-1622", "三钻批次未就绪，改派已记录矿道内可执行的夜间矿务")
                    return replace(work, objective_deferred=True)
                if camp_hold:
                    card_hit("C-1508", "夜间把已核验钻石层营地视作已知矿道，不派返表")
                card_hit("C-894", f"安全矿道夜间推迟 {skill_name} 返表至天亮")
                return PlanDecision(None, "idle", f"夜间留在安全矿道待命，不为 {skill_name} 冒夜返表",
                                    objective_deferred=True, idle_wake_on="day", night_mine_surface_hold=True)
        return None

    def _gate_surface_dispatch(self, state: State, choice: PlanDecision) -> PlanDecision:
        skill = choice.skill
        if skill is None or choice.mine_recovery:
            return choice
        if choice.source == "llm" and (quota := self._post_diamond_quota(state)) is not None:
            if isinstance(skill, MineDiamond) and (skill.args["count"] > quota or state.count("diamond") >= quota):
                skill, reason, _ = self._diagnose_skill(skill.name, skill.args, state)
                if skill is None:
                    return replace(choice, skill=None, source="idle", reason=reason)
                choice = replace(choice, skill=skill)
            if (skill.name == "craft_diamond_gear" and (item := skill.args["item"]) in DIAMOND_ARMOR_ORDER
                    and not _already_has_gear(item, state)):
                card_hit("C-1021", "模型提出零分钻甲合成，留给计分准备后的战术兜底")
                return replace(choice, skill=None, source="idle", reason="零分钻甲仅由战术兜底派发")
        if isinstance(skill, MineDiamond):
            skill.deep_dark_goals = frozenset(
                goal.id for goal in self.active_goals if goal.id in DEEP_DARK_GOALS
            )
        if (not choice.safety_escape and skill.name in _NIGHT_RESPAWN_EXPOSED_SKILLS
                and night_respawn_eligible(state) and shelter_at_stance(state, state.st) is None):
            card_hit("C-664", f"夜死重生拦截已生成的露天任务 {skill.name}")
            refuge = self.choose_urgent_survival_or_safe_mode(state) or self._choose_respawn_refuge(state)
            return replace(refuge, objective=choice.objective, objective_source=choice.objective_source,
                           objective_trigger=choice.objective_trigger)
        if (not choice.safety_escape and critical_food_shortage(state)
                and food_sensitive_departure(skill, state, critical=True)):
            if (skill.name in ("mine_diamond", "smelt_iron") and deep_sealed_mine(state, state.st)
                    and safe_for_night_work(state, state.st, clear_dist=12.0)):
                card_hit("C-967", "深层封口内采矿不是离站，低血无余粮仍保留已可派作业")
            else:
                if is_underground(state) and not return_deferred(state):
                    gated = self._choose_surface_return(state, "残血无粮，先返地表补给", safety_return=True)
                else:
                    gated = choose_critical_food(
                        self, state, local_work=choice if skill.name in _LOW_FOOD_LOCAL_WORK else None,
                    )
                if gated.skill is not skill:
                    return replace(gated, objective=choice.objective, objective_source=choice.objective_source,
                                   objective_trigger=choice.objective_trigger)
                choice = gated
        if self._requires_surface_skill(skill.name, state, skill.args) and is_underground(state):
            if skill.name in _SURFACE_TRIP_SKILLS or skill.name == DecoratedPotSherds.name:
                card_hit("C-1161", f"地下暂不派发地表任务 {skill.name}，交由返表门控")
            food_return = self._mine_food_return_needed(state, state.st)
            gated = (None if choice.safety_escape or food_return else self.choose_local_obsidian_retry(state))
            if gated is not None:
                card_hit("C-1624", f"留井续采黑曜石，阻止 {skill.name} 抢占")
            elif not choice.safety_escape:
                gated = self._night_mine_surface_wait(state, skill.name, food_return=food_return)
            if gated is None:
                gated = self._choose_surface_return(state, f"{skill.name} 需要地表站位",
                                                    safety_return=food_return or choice.safety_escape)
        elif choice.source == "llm":
            # 模型结果可以跨拍；采纳具体技能前重新核实是否已进入返表处境。
            gated = self._required_surface_return(state)
        else:
            gated = None
        if (gated is None and not choice.safety_escape and skill.name in _OUTWARD_EXPLORATION
                and not (isinstance(skill, ScoutIsland) and skill._idle_recovery is not None)
                and (hold := self._hold_diamond_shaft(state)) is not None):
            return replace(hold, objective=choice.objective, objective_source=choice.objective_source,
                           objective_trigger=choice.objective_trigger)
        if gated is None and isinstance(skill, MineDiamond):
            st = state.st
            if (not is_underground(state) and is_mine_night_window(st)
                    and (entry := NightMineEntry.remembered_diamond_entry(state, skill.args["count"])) is not None
                    and self._ready_restricted_work(entry, state) is not None):
                card_hit("C-1343", "并入 C-1275：夜间去已记钻石井，先沿井下行并封住外侧")
                return replace(choice, skill=entry, objective_deferred=True, reason="旧井夜间先入井封口")
            if st.get("pos") and st["pos"][1] <= 16 and is_underground(state):
                return choice  # The active deep mining trip owns local pickup-space recovery.
        if gated is None:
            drops = _PICKUP_STACK_ITEMS.get(skill.name)
            if (drops is None or choice.safety_escape or state.in_safe_mode
                    or not _camp_plan.full_without_pickup_stack(state, drops)
                    or (skill.name == "smelt_iron"
                        and (skill.args.get("collect_only") or SmeltIron.has_furnace_work(state)))
                    or (skill.name == "mine_diamond" and state.count("diamond") >= skill.args["count"])
                    or not _on_ground(state.st) or not hostile_clear(state.st, 12.0)
                    or (storage := self._choose_inventory_storage(state)) is None):
                return choice
            self._last_selected_goal_id = None
            card_hit("C-739", f"满包且掉落无可堆叠槽，先清包再派发 {skill.name}")
            gated = storage
        return replace(
            choice, skill=gated.skill, source=gated.source, reason=gated.reason,
            objective_deferred=gated.objective_deferred, env_stalled=gated.env_stalled,
            routine_fallback=False, environment_recovery=False, idle_wake_on=gated.idle_wake_on,
            cooldown_blocked=gated.cooldown_blocked, cooldown_remaining_s=gated.cooldown_remaining_s,
            blocked_goal_id=gated.blocked_goal_id or choice.blocked_goal_id,
            goal_work_for=gated.goal_work_for, brake_safety_return=gated.brake_safety_return,
            night_mine_surface_hold=gated.night_mine_surface_hold,
        )

    def _post_diamond_quota(self, state: State) -> int | None:
        if not self._allow_diamond_prereqs and (not self.target_goal or self._autonomous_target):
            return diamond_stock_quota(state, self.completed_advancements)
        return None

    def _diamond_relocation_blocks(self, name: str, state: State) -> bool:
        if name == MineDiamond.name and (
            (suspension := self._hub_suspensions.get(name)) is not None
            and suspension.requires_surface_relocation(state)
        ):
            card_hit("C-1573", "地表外迁未完成，拦截绕过目标排序的采钻派发")
            return True
        return False

    def _hold_diamond_shaft(self, state: State) -> Optional[PlanDecision]:
        if self._post_diamond_quota(state) is not None:
            return None  # An optional diamond refill does not keep the bot at the old shaft.
        failure_delay = skill_base._COOLDOWN.get(MineDiamond.goal, 0.0) - time.time()
        remaining = max(failure_delay if failure_delay <= MineDiamond.cooldown_s else 0.0,
                        diamond_stance_retry_remaining(state))
        env = self.environment_block(MineDiamond.goal)
        if env is not None and env.wake_on == "cooldown" and env.retry_after_s <= MineDiamond.cooldown_s:
            remaining = max(remaining, self._env_cooldown_remaining(env) or 0.0)
        if remaining <= 0.0 or not nearby_deep_diamond_shaft(state):
            return None
        suspension = self._hub_suspensions.get(MineDiamond.name)
        if suspension is not None and suspension.requires_surface_relocation(state):
            card_hit("C-1573", "待地表外迁时不因旧井短冷却留守井口")
            return None
        # Scout/survey radii bound scans, not landings; they cannot promise to stay within 64 blocks.
        card_hit("C-867", "采钻短冷却且附近有深井，暂停非紧急外迁")
        return PlanDecision(None, "idle", "保留已登记深井，等待采钻冷却",
                            blocked_goal_id=MineDiamond.name, cooldown_blocked=True,
                            cooldown_remaining_s=remaining, idle_wake_on=MINE_RETRY_WAKE)

    def make_relocate_skill(self, state: State, *, minimum_distance: float = 0.0) -> Optional[Skill]:
        """构造单次外迁：常规探路、同坑挂起后的近场脱困或扇区换向、应急撤退。"""
        budget = self._food_search
        if night_respawn_eligible(state):
            card_hit("C-664", "夜死重生阻止通用外迁，改走生存避险")
            choice = self.choose_urgent_survival_or_safe_mode(state) or self._choose_respawn_refuge(state)
            if choice.skill is None:
                budget.record_none("factory", "night_respawn", detail=choice.reason)
            return choice.skill
        if is_underground(state):
            choice = (self.choose_urgent_survival_or_safe_mode(state)
                      or self._choose_surface_return(state, "地下不能用地表外迁技能"))
            if choice.skill is None:
                budget.record_none("factory", "underground", detail=choice.reason)
            return choice.skill
        if mine_exit_recovery_active(state):
            card_hit("C-165", "返表失镐，禁止通用外迁兜底")
            return budget.record_none("factory", "mine_exit")
        if (migration := choose_barren_migration(self, state)) is not None:
            return migration.skill
        food_search = critical_food_shortage(state)
        if food_search:
            if is_night_shelter_window(state.st) or state.in_safe_mode:
                return budget.record_none("factory", "safe_mode" if state.in_safe_mode else "night_window")
            sc = choose_food_scout(self, state, state.snapshot())
        else:
            if self._hold_diamond_shaft(state) is not None:
                if not minimum_distance and safety_proximity_hostile(state, state.snapshot(), filter_neutral=False):
                    if (escape := self._build_emergency_escape("flee", state)) is not None:
                        return escape
                    budget.record_none("factory", "escape_unavailable")
                    return self._choose_local_cover(state)
                return budget.record_none("factory", "hold_diamond_shaft")
            if not minimum_distance:
                self.clear_tactical_cooldowns(state, include_relocate=True)
            sc_radius = 32 if best_pickaxe(state) not in STONE_OR_BETTER_PICKS else 36
            sc = try_relocation_skill(self, state, "scout_island", {"radius": sc_radius})
        if sc is not None:
            if minimum_distance and isinstance(sc, ScoutIsland):
                sc.chunk_wake_distance = minimum_distance
                sc.brake_relocation_distance = minimum_distance
            return sc
        if minimum_distance and not food_search:
            survey = try_relocation_skill(self, state, SurveyIsland.name, {
                "dimension": state.world_scope()[0], "sectors": 2, "radius": sc_radius,
            })
            if survey is None:
                budget.record_none("factory", "survey_unavailable")
            return survey
        blocked = self.environment_block(ScoutIsland.goal)
        pit_blocked = (blocked is not None and blocked.missing_predicate == "safe_scout_route"
                       and blocked.wake_on == "pit_exit_or_inventory_changed")
        if pit_blocked:
            if (recovery := self._choose_idle_unstick(state, None, pit_block=blocked)) is not None:
                if recovery.skill is None:
                    budget.record_none("factory", "pit_recovery", detail=recovery.reason)
                return recovery.skill
            st = state.snapshot()
            if (not food_search and not safety_proximity_hostile(state, st, filter_neutral=False)
                    and _on_ground(st) and not state.in_safe_mode and not state.is_in_sealed_shelter()):
                survey = try_relocation_skill(self, state, SurveyIsland.name, {"sectors": 2, "radius": sc_radius})
                if isinstance(survey, SurveyIsland):
                    survey.require_relocation = True
                    card_hit("C-630", "同坑探路挂起且无敌怪，改派必须确认位移的扇区换向")
                    return survey
        if food_search and (survey := choose_food_survey(self, state, state.snapshot())) is not None:
            card_hit("C-931", "外迁工厂在寻粮短探不可用时放行扇区外迁")
            return survey
        if food_search and minimum_distance:
            if (relocation := choose_stalled_food_relocation(self, state, minimum_distance)) is not None:
                return relocation
        if pit_blocked:
            card_hit("C-631", "同坑探路仍挂起且无新的近场外迁，不用逃敌技能填补 Tier 2/3")
            return budget.record_none("factory", "pit_blocked")
        if safety_proximity_hostile(state, state.snapshot(), filter_neutral=False):
            if (escape := self._build_emergency_escape("flee", state)) is not None:
                return escape
            budget.record_none("factory", "escape_unavailable")
            return self._choose_local_cover(state)
        budget.record_none("factory", "food_search" if food_search else "no_candidate")
        return None if food_search else self._choose_local_cover(state)

    def _choose_local_cover(self, state: State, *, before_relog: bool = False) -> Optional[Skill]:
        cover = self._ready_restricted_work(NightShelter.for_local_cover(before_relog=before_relog), state)
        if cover is not None:
            card_hit("C-1343", "原 C-1315：外迁无解或即将重连，改派就地封口")
        return cover

    def _choose_inventory_storage(self, state: State, *, brake_remedy: bool = False) -> Optional[PlanDecision]:
        if not inventory_pressure(state):
            return None
        for mode, reason in (
            ("deposit", "背包将满，先用附近已登记的箱子"),
            (FIELD_STASH_MODE, "背包将满，就地建野外箱存放富余物资"),
        ):
            if (skill := self._try_make("manage_camp_chest", {"mode": mode}, state, brake_remedy=brake_remedy)) is not None:
                return PlanDecision(skill, "rule", reason)
        if hostile_clear(state.st, 12.0) and (
            junk := self._try_make("drop_junk", {}, state, brake_remedy=brake_remedy)
        ) is not None:
            card_hit("C-329", "背包将满且无可派发的营地存仓或野外箱，改为就地清包")
            return PlanDecision(junk, "rule", "不能存箱，就地丢白名单杂物")
        return None

    def _choose_brake_response(self, state: State, *, pick_only: bool = False) -> Optional[PlanDecision]:
        if not pick_only and (scout := choose_dawn_departure_scout(self, state)) is not None:
            return scout
        while (response := brake_ledger.take_response(state, now=self._clock(), pick_only=pick_only)) is not None:
            if response.remedy is not None:
                name, args = response.remedy
                if name == "drop_junk" and inventory_pressure(state):
                    if (storage := self._choose_inventory_storage(state, brake_remedy=True)) is not None:
                        return storage
                    continue
                if response.pick_replacement:
                    cls = self.registry.get(name)
                    skill = cls.for_mining_pick_restock(args["item"]) if (
                        cls is not None and issubclass(cls, CraftGear)
                        and skill_choice.meets_verification(cls, self.min_verified)
                        and not self.brake_blocks(name, state)
                    ) else None
                    if (skill is not None and skill.can_start(state) and not skill.is_cooling(state)
                            and self._materials_ready(skill, state)):
                        return PlanDecision(skill, "rule", f"采掘工具不足，就地补镐：{response.skill}")
                    continue
                if (skill := self._try_make(name, args, state, brake_remedy=True)) is not None:
                    return PlanDecision(skill, "rule", f"同地同因连撞，补条件：{response.skill}")
                continue
            if response.action == "shaft_redirect":
                brake_ledger.defer_redirect(state, response)
                skill = self._try_make(response.skill, response.args, state, ignore_cooldown=True,
                                       retry_error=response.retry_error)
                if skill is not None:
                    skill.shaft_redirect = response.n
                    return PlanDecision(skill, "rule", f"原井底换向续挖：{response.skill}")
                return None
            if state.is_in_sealed_shelter():
                brake_ledger.defer_relocation(state, response)
                return None
            skill = self.make_relocate_skill(state, minimum_distance=brake_ledger.RELOCATION_DISTANCE)
            if is_underground(state):
                brake_ledger.defer_relocation(state, response, returning=skill is not None)
                if skill is not None:
                    return PlanDecision(skill, "rule", "连撞外迁前先安全返表", objective_deferred=True)
                return None
            if skill is not None and (landing := brake_ledger.Relocation.start(state, response.center)) is not None:
                return PlanDecision(skill, "rule", f"同地同因连撞，外迁至少 24 格：{response.skill}",
                                    environment_recovery=True, brake_relocation=(response, landing))
        return None

    def record_close_hurt_receipt(self, state: State, extra: dict) -> None:
        if _close_hostile(extra.get("nearest_hostile")):
            state.tunnel_seal = None  # A live hurt receipt can precede the /events update.
            self._close_hurt_receipt = (time.monotonic(), state.st.get("dimension"), extra)

    def reset_close_fight(self) -> None:
        self._close_fight = None
        self._close_hurt_receipt = None

    def _observe_close_fight(self, state: State) -> Optional[_CloseFight]:
        st = state.snapshot()
        dimension = st.get("dimension")
        hostile = safety_proximity_hostile(state, st, client=self.station_client, close_contact=True)
        status_hp = hp = float(st.get("health", 20))
        receipt = self._close_hurt_receipt
        hurt = None
        if receipt is not None:
            at, receipt_dimension, extra = receipt
            reported_hp = extra.get("health")
            status_hostile_id = (st.get("nearest_hostile") or {}).get("id")
            damage_not_visible = (
                type(reported_hp) in (int, float) and reported_hp < status_hp and status_hostile_id is not None
                and status_hostile_id == (extra.get("nearest_hostile") or {}).get("id")
            )
            if (state.status_at > at and not damage_not_visible
                    or dimension != receipt_dimension or time.monotonic() - at > _HURT_RECEIPT_TTL_S):
                self._close_hurt_receipt = receipt = None
            else:
                hurt = extra
        if hurt is None and state.last_hurt_at >= state.status_at:
            hurt = state.get_recent_hurt(max_age_s=_HURT_RECEIPT_TTL_S)
        if hurt is not None and _close_hostile(hurt.get("nearest_hostile") or hurt.get("likely_attacker")):
            from ..runtime import safety_mob_screened

            receipt_hostile = hurt.get("nearest_hostile") or hurt.get("likely_attacker")
            if not safety_mob_screened(state, st, receipt_hostile, client=self.station_client):
                # Do not replace a screened status mob by its coordinate-free receipt.
                status_hostile = st.get("nearest_hostile") or {}
                if (receipt is not None or hostile or not status_hostile
                        or status_hostile.get("id") != receipt_hostile.get("id")):
                    hostile = receipt_hostile
            hurt_hp = hurt.get("health")
            if isinstance(hurt_hp, (int, float)) and not isinstance(hurt_hp, bool) and 0 < hurt_hp < hp:
                hp = hurt_hp

        fight = self._close_fight
        if not _close_hostile(hostile):
            if fight is not None:
                self._close_fight = None
                raw = state.safety_intent
                # Clear only a displaced/removed enemy, not generic hurt escape or physical hazards.
                name = bare(hostile.get("name") or "")
                dist = hostile.get("dist")
                if (raw == "flee" or isinstance(raw, Mapping) and raw.get("kind") == "flee") and (
                    _flee_intent_disproved(state, st, hostile, raw) or not st.get("nearest_hostile") and dist is None
                    or isinstance(dist, (int, float)) and dist >= effective_hostile_flee_dist(state, name)
                ):
                    _clear_state_safety_intent(state)
            return None
        if fight is None or fight.dimension != dimension:
            fight = self._close_fight = _CloseFight(dimension, hp, retry_pending=status_hp > _CRITICAL_ESCAPE_HP >= hp)
        elif not fight.retry_used:
            fight.retry_pending |= fight.hp > _CRITICAL_ESCAPE_HP >= hp or (fight.attempted_escape and hp < fight.hp)
        fight.hp = hp
        return fight

    def _choose_safety_escape(
        self, state: State, *, relog_reason: Optional[str] = None, close_only: bool = False,
        read_block: BlockReader | None = None, allow_scout: bool = True,
        hostile_isolated: bool | None = None,
    ) -> Optional[PlanDecision]:
        """派发应急或地形脱困；近敌或致命物理险情未解除时不派普通作业。"""
        if hostile_isolated is None:
            hostile_isolated = flee_hostile_isolated(state, state.st, self.station_client)
            hostile_isolated = hostile_isolated or isolated_breakout_hostile(self, state, state.st)
        if hostile_isolated:
            self._close_fight = None
        fight = None if hostile_isolated else self._observe_close_fight(state)
        if read_block is None:
            read_block = self._read_block
        physical_hazard = _requires_physical_escape(state.st, read_block=read_block, state=state)
        open_water_backoff = not physical_hazard and open_water_surface_cooling(
            state, state.st, read_block=read_block,
        )
        stall_backoff = not physical_hazard and (shore_flee_deferred(state) or flee_stall_active(state))
        if (not physical_hazard and state.st.get("in_water") and not state.st.get("submerged")
                and (unstick := choose_breakout(self, state, wet_escape=True)) is not None):
            return unstick
        if not (physical_hazard or hostile_isolated or relog_reason or state.get_in_wall()
                or state.st.get("is_sleeping")):
            if (defense := choose_breakout_defense(self, state)) is not None:
                return defense
        counter_target = None if physical_hazard or hostile_isolated else stalled_counter_target(state, self.station_client)
        defend = counter_target is not None or (
            not (physical_hazard or hostile_isolated) and stalled_flee_ready(state, self.station_client)
        )
        if close_only and fight is None and not physical_hazard and not stall_backoff and not defend:
            return None
        mine_wait = is_underground(state) or mine_exit_recovery_active(state)
        covered_recovery = mine_wait and covered_water_recovery_pending(state)
        urgent = mine_wait and _is_urgent_escape_hazard(
            state, read_block=read_block, hostile_isolated=hostile_isolated, client=self.station_client,
        )
        continue_ocean = not (
            physical_hazard or mine_wait or fight or relog_reason or state.in_safe_mode
            or state.get_in_wall() is not None
        )
        physical = _extract_escape_intent(
            state, physical_only=True, read_block=read_block, hostile_isolated=hostile_isolated,
        ) if urgent else None
        extracted = physical or _extract_escape_intent(
            state, read_block=read_block, hostile_isolated=hostile_isolated,
            record_night_water=not continue_ocean, client=self.station_client,
        )
        if extracted is None and relog_reason is not None:
            extracted = "flee", relog_reason
        if counter_target is not None and (extracted is None or extracted[0] == "flee") and relog_reason is None:
            extracted = "flee", (
                "无近战武器且贴身，改下挖两格封顶"
                if stalled_counter_mode(state, state.st) == "cover"
                else "同一近战怪两次撤退无位移，锁定反击"
            )
        if extracted is None and fight is not None:
            extracted = "flee", "状态或受击确认近敌"
        resume_covered = extracted is None and covered_recovery and not close_only
        if resume_covered:
            extracted = "surface", "有顶水路仍未脱水"
        if extracted is None and open_water_backoff and continue_ocean and not close_only:
            extracted = "surface", "in_water_shore_backoff"
        if extracted is None:
            return _wait_for_physical_escape("等待复核水或岩浆险情") if physical_hazard else None
        intent, why = extracted
        if (hit := state.get_in_wall()) is not None:
            if intent == "in_wall" and state.in_wall_attempted(hit):
                retry = review_in_wall_retry(self.station_client, state, hit)
                if retry is False:
                    return None
                if retry is None:
                    card_hit("C-1148", f"不按已处理的窒息 seq={hit.seq} 重派，等待新伤害或净空复核")
                    return PlanDecision(None, "idle", "窒息未解除，等待新伤害或净空复核", safety_escape=True)
                why = "脚或头格实测仍有实心阻挡"
            esc = self._build_emergency_escape(intent, state, confirmed=True)
            if esc is None or esc.is_cooling(state):
                if physical_hazard:
                    return _wait_for_physical_escape(why)
                return PlanDecision(None, "idle", f"窒息未解除，暂停其他作业 ({why})")
            return PlanDecision(esc, "rule", f"方块窒息应急脱险 ({why})", safety_escape=True)
        if state.st.get("is_sleeping") is True and not physical_hazard and not state.has_contact_fire():
            card_hit("C-1024", "卧床期间暂停普通脱险，先由安全监控唤醒")
            return PlanDecision(None, "idle", "卧床遇险，等待安全监控唤醒")
        # Preserve mine-exit handling for physical hazards, not unlimited retries against a close hostile.
        confirmed = relog_reason is not None or (urgent and (fight is None or intent != "flee"))
        floating = intent == "surface" and not physical_hazard and (
            covered_recovery or why in ("in_water_night", "in_water_shore_backoff")
            or why.startswith("in_water_hostile(")
        )
        after_drowning = (intent == "surface" and why == "in_water_recent_hurt"
                          and bare((state.get_recent_hurt(max_age_s=6.0) or {}).get("source")) == "drown")
        if (floating or after_drowning) and continue_ocean:
            if (ocean := self._choose_ocean_departure(state)) is not None:
                card_hit("C-505", "计划内浮水续航，不折返海中出生石台")
                if after_drowning:
                    card_hit("C-515", "确认已浮出水面，旧溺水伤害不再触发折返登岸")
                return ocean
        # Verified ocean continuation is not an emergency retreat; do not arm its next landing.
        if (continue_ocean and (state.st.get("in_water") or state.st.get("submerged"))
                and is_daytime(state) is False):
            state.note_night_water_escape()
        defer_surface = floating and (
            self._floating_surface.defers(self._clock(), max_delay_s=20.0) if covered_recovery
            else self._floating_surface.defers(self._clock())
        )
        if open_water_backoff and (floating or after_drowning):
            if continue_ocean and open_water_shore_available(state, read_block):
                if (shore := self._build_emergency_escape("surface", state)) is not None:
                    card_hit("C-852", "海面退避中发现近岸落脚或垫脚机会")
                    return PlanDecision(shore, "rule", "开阔水域退避中尝试已观察的近岸", safety_escape=True)
            if state.st.get("submerged"):
                card_hit("C-852", "已核验海面净空与氧量，波浪下沉不抢占上浮")
            return PlanDecision(None, "idle", "开阔水域无可达干岸，浮面等待复查", safety_escape=True)
        if intent == "flee" and counter_target is None and not (physical_hazard or hostile_isolated or relog_reason):
            from ..skills.combat_eval import equipped_counterattack

            if (self.registry.get("emergency_escape") is EmergencyEscape
                    and (counter := equipped_counterattack(self.station_client, state)) is not None
                    and (esc := self._build_emergency_escape("fight", state)) is not None):
                return PlanDecision(esc, "rule", counter.reason, safety_escape=True)
        if (intent == "flee" and relog_reason is None and not physical_hazard and not hostile_isolated
                and counter_target is None
                and self.registry.get(GatherString.name) is GatherString
                and skill_choice.meets_verification(GatherString, self.min_verified)
                and close_spider_candidate(self.station_client, state, state.snapshot()) is not None):
            return PlanDecision(GatherString(defend=True), "rule", "井下单只蜘蛛已贴近，原地防守")
        stalled_flee = intent == "flee" and stall_backoff
        esc = None
        if intent == "fight" and counter_target is not None and self.registry.get("emergency_escape") is EmergencyEscape:
            esc = self._build_emergency_escape("fight", state, confirmed=True)
            if esc is not None:
                esc.counter_target = counter_target
                card_hit("C-1346", "三次撤退无位移，直接派发 fight 锁敌反击")
        elif intent == "flee" and defend:
            esc = self._build_emergency_escape(intent, state, ignore_cooldown=True)
            if isinstance(esc, EmergencyEscape):
                esc.stalled_flee = True
                if counter_target is not None:
                    esc.counter_target = counter_target
                    card_hit("C-1514", "已达门槛，锁敌后原地反击或下挖封顶")
            else:
                esc = None
        defending = esc is not None
        if not defending and not (defer_surface or stalled_flee):
            esc = self._build_emergency_escape(intent, state, confirmed=confirmed)
        if covered_recovery and intent == "surface" and fight is None and relog_reason is None and (
            not physical_hazard or (esc is not None and esc.is_cooling(state))
        ):
            if (step := CoveredWaterRetreat.choose(state, read_block)) is not None:
                return PlanDecision(step, "rule", "有顶水路冷却期间尝试已核验短步", safety_escape=True)
        can_scout = not mine_wait and allow_scout and (physical_hazard or not night_respawn_eligible(state))
        wet_escape = intent in ("surface", "flee") and bool(state.st.get("in_water") or state.st.get("submerged"))
        flee_fallback_reason = (
            take_flee_fallback_reason(state) if intent == "flee" and not (physical_hazard or defending)
            and (can_scout or wet_escape) else ""
        )
        if wet_escape and intent == "flee" and (esc is None or flee_fallback_reason):
            if (shore := self._build_emergency_escape("surface", state)) is not None:
                if fight is not None:
                    fight.attempted_escape = True
                card_hit("C-1033", "水中脱敌无可用撤退，改派上浮登岸而非探路")
                return PlanDecision(shore, "rule", f"水中脱敌改试上浮登岸 ({why})", safety_escape=True)
        fallback_scout = None
        if flee_fallback_reason and not wet_escape:
            fallback_scout = self._try_make("scout_island", {"radius": 24}, state)
        if esc is not None and fallback_scout is None:
            if floating:
                self._floating_surface.dispatch(state)
            if resume_covered:
                card_hit("C-737", "井下仍涉水，恢复有界脱险复查而非无限驻留")
            if fight is not None:
                fight.attempted_escape = True
            if defending and counter_target is not None:
                card_hit("C-1328", "同一近战怪 60 秒内两次撤退无位移，派发锁定自保")
                reason = "同一近战怪两次撤退无位移，改用锁定反击或下挖封顶"
            else:
                reason = "两次撤退无位移，改用有界近距自保" if defending else f"安全意图应急脱险 ({intent}: {why})"
            return PlanDecision(esc, "rule", reason, safety_escape=True)
        if floating and self._floating_surface.attempted:
            # ScoutIsland can call the same shore primitive; wait instead of bypassing the budget.
            return PlanDecision(None, "idle", f"浮水登岸退避中 ({why})", safety_escape=True)
        if state.has_contact_fire():
            if physical_hazard:
                return _wait_for_physical_escape(why)
            return PlanDecision(None, "idle", "接触火焰未解除，等待安全短控")
        if intent in ("douse", "escape_lava") and (state.st.get("on_fire") or state.st.get("in_lava")):
            card_hit("C-1230", "燃烧未解除且应急技能暂不可派发，不用自由寻路探路兜底")
            return _wait_for_physical_escape(why)
        if can_scout and wet_escape:
            card_hit("C-1033", "仍在水中，禁止探路充当安全兜底")
        if can_scout and not wet_escape:  # Scout may recurse into the mine exit or edit blocks on an unverified stance.
            # 应急技能不可用或在冷却：优先换 scout 的地形脱困路线。
            radius = 16 if intent in ("surface", "douse", "escape_lava") else 24
            sc = fallback_scout or self._try_make("scout_island", {"radius": radius}, state)
            if sc is not None:
                if intent == "flee" and isinstance(sc, ScoutIsland):
                    sc.escape_only = True
                    card_hit("C-1028", "将脱敌兜底探路标为仅执行近场撤离")
                if fallback_scout is not None:
                    card_hit("C-825", "连续撤退失败后改派一次可用的探路脱险")
                if stalled_flee:
                    card_hit("C-343", "同格逃生退避期间改派安全探路脱险")
                if fight is not None:
                    fight.attempted_escape = True
                reason = (f"{flee_fallback_reason}，改派有界探路脱险" if fallback_scout is not None
                          else f"安全意图兜底脱险 ({intent}: {why})")
                return PlanDecision(sc, "rule", reason, safety_escape=True)
        if fight is not None:
            if intent == "flee" and not stalled_flee and fight.retry_pending and not fight.retry_used:
                esc = self._build_emergency_escape(intent, state, ignore_cooldown=True)
                if esc is not None:
                    fight.retry_used = fight.attempted_escape = True
                    card_hit("C-216", "同一近敌处境首次残血或新掉血，绕过一次应急技能冷却")
                    return PlanDecision(esc, "rule", f"受击后重建应急脱险 ({why})", safety_escape=True)
            card_hit("C-216", "近敌仍在且无法派发逃生，暂停普通作业")
            return PlanDecision(None, "idle", "近敌仍在，等待下一拍复核退路", safety_escape=True)
        if stalled_flee:
            return PlanDecision(None, "idle", "脱敌无位移且无安全兜底，等待下一拍复核退路", safety_escape=True)
        if wet_escape and not physical_hazard:
            return PlanDecision(None, "idle", f"仍在水中，等待复核退路 ({why})", safety_escape=True)
        return _wait_for_physical_escape(why) if physical_hazard else None

    def _block_for_goal(self, goal: GoalSpec, state: State) -> Optional[EnvBlocked]:
        hold = self._environment_blocks.get(f"goal:{goal.id}:fast_env") if goal.id in SMALL_GOALS else None
        if hold is not None and (error := hold.error) is not None:
            card_hit("C-330", f"{goal.id} 被连续秒退的 300 秒目标冷却挡住")
            return error
        goal = goal.for_state(state, self.completed_advancements)
        name, args = goal.skill, goal.args_dict
        pickaxe_prep, stone_plus = goal.id == PICKAXE_PREP_GOAL, goal.id == "upgrade_tools"
        local_prep = (pickaxe_prep or stone_plus) and mine_pick_prep_item(state, stone_plus=stone_plus) is not None
        if local_prep and is_night_pickaxe_window(state.st):
            if (blocked := self.environment_block(CraftGear.night_pick_scope)) is not None:
                return blocked
        table_wait = (
            gear_table_block(state, args.get("item", CraftGear.params["item"].default))
            if name == "craft_gear" and not local_prep else None
        )
        if not all(check_item_expr(state, expr) for expr in goal.prereq_items):
            for expression, fallback, fallback_args in goal.gather_fallbacks:
                if not check_item_expr(state, expression):
                    if table_wait is not None and fallback not in self.registry:
                        return table_wait
                    name, args = fallback, dict(fallback_args)
                    table_wait = None  # Rank the supply step, not the suspended craft.
                    break
            else:
                return table_wait
        if table_wait is not None:
            return table_wait
        cls = self.registry.get(name)
        if cls is None:
            return None
        bound, errors = bind_args(cls, args)
        if errors:
            return None
        inst = (cls.for_pickaxe_prep(**bound, local=local_prep, stone_plus=stone_plus)
                if (pickaxe_prep or local_prep) and name == goal.skill and issubclass(cls, CraftGear)
                else cls(**bound))
        block = self.environment_block(inst.cooldown_key(state))
        if name == MineObsidian.name and not args.get("fill_bucket") and self._obsidian_cast_iron_need(state):
            return None  # The observed bucket shortage can dispatch a supply step.
        # A failed 3×3 worksite does not rule out making the table in the 2×2 grid.
        if name == goal.skill and _can_prep_iron_table(goal, state, block):
            return None
        return block

    def blocked_targets(self, state: State, target_goals: Any, *, refresh: bool = True) -> dict[str, EnvBlocked]:
        if refresh:
            self.refresh_environment_blocks(state)
        focused = () if self._autonomous_target else normalize_goal_ids(self.target_goal)

        def blocked_branch(goal: GoalSpec, seen: set[str]) -> Optional[EnvBlocked]:
            if goal.id in seen:
                return None
            seen.add(goal.id)
            if (goal.id in focused
                    and (prep := focus_gear_prerequisite(goal, state, memo_for(state), self.completed_advancements))
                    and (parent := self.ledger_map.get(prep)) is not None):
                return blocked_branch(gear_preparation_view(parent, state, self.completed_advancements), seen)
            if (goal.id == "trade" and goal.id in focused and goal.id not in self._abandoned_goals
                    and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                    and (hold := village_departure_hold(state)) is not None):
                return hold
            for key in goal.active_prereqs(state, self.completed_advancements):
                prereq = self.ledger_map.get(key)
                if prereq and not is_prereq_satisfied(prereq, state, self.completed_advancements):
                    block = blocked_branch(prereq, seen)
                    if block is not None:
                        return block
            if block := goal_env_hold(goal.id, state) or (
                self._block_for_goal(goal, state) if self._environment_blocks else None
            ):
                return block
            if (goal.id == "lava_bucket" and goal.id in focused and not state.inventory_dirty
                    and state.count("bucket") and goal.id not in self._abandoned_goals
                    and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                    and not goal_opportunity_available(goal, state)):
                card_hit("C-1217", "定向取浆已有空桶，缺岩浆观测转环境探索而非止损")
                return EnvBlocked("已携空桶，待探索发现岩浆源", missing_predicate="lava_source",
                                  searched_volume="当前维度世界记忆", wake_on="chunk_moved")
            return None

        targets = {}
        for gid in normalize_goal_ids(target_goals):
            goal = self.ledger_map.get(gid)
            if goal is not None and not is_goal_achieved(goal, state, self.completed_advancements):
                block = blocked_branch(goal, set())
                if block is not None:
                    targets[gid] = block
        return targets

    def _focused_relocation_stop(self) -> Optional[PlanDecision]:
        if not self.target_goal or self._autonomous_target:
            return None
        if self._focused_env_relocations < _FOCUSED_ENV_RELOCATION_LIMIT:
            return None
        reason = f"聚焦目标 {self.target_goal} 环境外迁已达 {_FOCUSED_ENV_RELOCATION_LIMIT} 次，本轮止损"
        card_hit("C-1179", reason)
        return PlanDecision(None, "idle", reason, stop_episode=True)

    def _mark_focused_relocation(self, decision: PlanDecision) -> PlanDecision:
        decision.focused_env_relocation = bool(self.target_goal and not self._autonomous_target)
        return decision

    def targets_exhausted(self, state: State) -> bool:
        """聚焦目标尚未全部达成、当前无可执行步骤且未因环境条件挂起时判定为本轮止损。"""
        if not self.target_goal or state.inventory_dirty:
            return False
        target_ids = normalize_goal_ids(self.target_goal)
        if not target_ids or any(gid not in self.ledger_map for gid in target_ids):
            return False
        target_specs = [self.ledger_map[gid] for gid in target_ids]
        if all(is_goal_achieved(g, state, self.completed_advancements) for g in target_specs):
            return False
        if self._rank(state):
            # The ranked step can be a live gear prerequisite, not a step of the scored goal itself.
            return False
        if self._hub_suspensions.keys() & CORE_MAINLINE_GOALS and self._rank(state, ignore_mainline_suspensions=True):
            return False
        return not self.blocked_targets(state, self.target_goal, refresh=False)


    def _choose_iron_pick_wood(self, state: State, st: Mapping[str, Any]) -> Optional[Skill]:
        if (
            state.count("iron_ingot") >= IRON_PICK_INGOTS
            and state.count("stick") < 2
            and total_planks(state) < 2
            and not total_logs(state)
            and iron_pick_replacement_due(state)
            and safe_for_night_work(state, st, clear_dist=12.0)
            and _at_overworld_mine_surface(state, st)
        ):
            if stored := self._chest_prerequisite(state, ("stick>=2",)):
                return stored
            return self._try_make("gather_wood", {"count": 1, "night_start": is_night_shelter_window(st)}, state)
        return None

    def _opening_kit_step(self, goal_id: str, state: State, *, night: bool = False) -> Optional[Skill]:
        if (goal_id not in ("prep_stone_sword", "prep_furnace", "smelt_iron")
                or best_pickaxe(state) not in STONE_OR_BETTER_PICKS
                or (goal_id == "smelt_iron" and SmeltIron.has_furnace_work(state))):
            return None
        furnace_ready = check_item_expr(state, "@furnace_ready>=1")
        shortfall = starter_kit_stone_shortfall(state, furnace_ready=furnace_ready)
        if shortfall > 0:
            if stored := self._chest_prerequisite(state, (
                f"cobblestone|cobbled_deepslate>={total_cobble(state) + shortfall}",
            )):
                return stored
            args = {"count": shortfall}
            if night:
                args["night_fallback"] = True
            if (mine := self._try_make("mine_stone", args, state)) is not None:
                return mine
        if night:
            for item in missing_starter_kit(state, furnace_ready=furnace_ready):
                if goal_id == "smelt_iron" and item == "furnace":
                    continue  # Ordinary night smelting owns the stationary furnace gate.
                if (craft := self._try_make("craft_gear", {"item": item}, state)) is not None:
                    return craft
        elif goal_id == "smelt_iron" and not has_starter_axe(state):
            return self._try_make("craft_gear", {"item": "stone_axe"}, state)
        return None

    def configure_dispatch(self, inst: Skill, state: State) -> None:
        if isinstance(inst, NightShelter):
            inst.work_ready = self._shelter_work_ready
        elif isinstance(inst, (CraftGear, MineStone)):
            inst.opening_kit = self._first_iron_phase(state)
        elif isinstance(inst, SleepInBed):
            inst.ready_materials_only = self.first_iron_rush(state)
        elif (isinstance(inst, BuildAndEnterPortal) and not inst.args["build_only"]
              and not nether_entry_achieved(state)):
            # Model-selected portal skills do not go through the rule preflight.
            dim = bare(state.st.get("dimension") or "overworld").strip().lower()
            ready = nether_preflight_ready(state)
            if dim == "overworld" and ready:
                inst.args.update(first_touch=False, auto_bunker=True)
                card_hit("C-1634", "首次进下界已符合行前要求，直接建碉堡并留驻做下界成就")
            elif (not ready and not inst.args["first_touch"]
                  and (dim in ("the_nether", "nether") or (dim == "overworld" and first_touch_entry_ready(state)))):
                inst.args.update(first_touch=True, strict_preflight=False, auto_bunker=False)
                card_hit("C-1564", "首次摸门：跳过行前物资直接进")

    def _camp_shelter_resume_only(
        self, state: State, camp: Mapping | None, *, has_bed: bool | None = None, night: bool = False,
    ) -> bool:
        return (
            camp is not None and int(camp.get("shelter_tier", 0)) >= 0
            and (state.count("shield") > 0 or _armor_points_of(state) >= 6
                 or any(state.count(piece) for piece in IRON_ARMOR))
            and ("minecraft:adventure/sleep_in_bed" in self.completed_advancements
                 or (night and state.is_in_sealed_shelter())
                 or (has_existing_bed(state) if has_bed is None else has_bed))
        )

    def _try_make(
        self, name: str, args: Optional[dict], state: State, *, ignore_cooldown: bool = False,
        brake_remedy: bool = False,
        retry_error: EnvBlocked | None = None,
        ignore_environment: bool = False,
        on_blocked: Callable[..., None] | None = None,
    ) -> Optional[Skill]:
        if self._diamond_relocation_blocks(name, state):
            if on_blocked is not None:
                on_blocked("blocked", "采钻挂起，先完成地表外迁")
            return None
        if (self.breakout is not None and name != "emergency_escape"
                and self.breakout.skill_held(name, chunk_of(state), self._clock())):
            if on_blocked is not None:
                on_blocked("skill_cooldown")
            return None
        if self._requires_surface_skill(name, state, args) and self._surface_dispatch_deferred(state):
            if on_blocked is not None:
                on_blocked("surface_deferred")
            return None
        cls = self.registry.get(name)
        if cls is None:
            if on_blocked is not None:
                on_blocked("unregistered")
            return None
        # C-782 may dispatch this internal repair even though the model menu must not.
        internal_remedy = brake_remedy and cls is RemedyCondition
        if not internal_remedy:
            if not skill_choice.meets_verification(cls, self.min_verified):
                if on_blocked is not None:
                    on_blocked("verification", cls.verified)
                return None
            if blocked := cls.blocked(state):
                if on_blocked is not None:
                    on_blocked("blocked", blocked)
                return None
        if self.brake_blocks(name, state):
            if on_blocked is not None:
                on_blocked("brake", "同因连撞退避")
            return None
        inst = cls(**(args or {}))
        block = None if ignore_environment else self.environment_block(inst.cooldown_key(state))
        if block is not None and block is not retry_error:
            if on_blocked is not None:
                on_blocked("environment", str(block))
            return None
        if not ignore_cooldown and inst.is_cooling(state):
            reason = "skill_cooldown"
        elif not internal_remedy and not inst.can_start(state):
            reason = "can_start"
        elif not self._materials_ready(inst, state):
            reason = "materials"
        elif _night_open_mine_blocked(inst, state):
            reason = "night_open_mine"
        else:
            # 夜间驻留超时也走 _try_make，不能绕过营地新建限制。
            if (isinstance(inst, BuildSpawnShelter) and is_night_shelter_window(state.st)
                    and self._camp_shelter_resume_only(state, memo_for(state).get_camp(), night=True)):
                if not near_complete_shelter_ready(state):
                    card_hit("C-1319", "营地、防具与床或避险洞齐备，夜间跳过新建 5×5 避难所")
                    if on_blocked is not None:
                        on_blocked("blocked", "夜间营地仅续建近完工避难所")
                    return None
                inst.near_complete_only = True
                card_hit("C-1319", "夜间仅允许续建近完工避难所，不得另选地基")
            self.configure_dispatch(inst, state)
            return inst
        if on_blocked is not None:
            on_blocked(reason)
        return None

    def brake_blocks(self, name: str, state: State, *, safety_return: bool = False) -> bool:
        now = self._clock()
        if brake_ledger.skill_cooling(name, state, now=now):
            if name == CraftIronGear.name:
                card_hit("C-1337", "矿道工位冷却中，跳过所有铁器配方，继续选择其他作业")
            else:
                card_hit("C-1314", f"{name} 同因冷却生效，不因换区块或短时复查重派")
            return True
        if brake_ledger.area_banned(name, state, now=now, safety_return=safety_return):
            card_hit("C-782", "区域禁用期内拦下同技能")
            return True
        return False

    def _materials_ready(self, inst: Skill, state: State) -> bool:
        if (inst.name == "craft_iron_gear" and inst.args.get("item") == "bucket"
                and not state.count("bucket") and not iron_pick_count(state)):
            card_hit("C-330", "拦下会占用首把铁镐资源的空桶合成")
            return False
        plan = _material_plan(inst, state)
        return not plan or (self.reservations or ReservationBook()).can_reserve_plan(
            state, f"candidate:{inst.goal}", plan, for_pick=_uses_pick_reserve(inst),
            craft_item=inst.args["item"] if inst.name == "craft_iron_gear" else None,
        )

    def _diagnose_goal_skill(
        self, goal: GoalSpec, args: dict, state: State, *, probe: bool = False,
    ) -> tuple[Optional[Skill], str, Optional[float]]:
        if overworld_return_needed(goal, state):
            return self._diagnose_skill(ReturnToOverworld.name, {}, state)
        if goal.id == "use_lodestone":
            memo = memo_for(state)
            if not lodestone_inputs_ready(state, state.st, memo):
                if (item := lodestone_chest_supply(state, state.st, memo)) and (
                    stored := self._chest_supply(state, {item: 1})
                ):
                    card_hit("C-1228", f"从已知箱藏取 {item} 补齐磁石绑定配方")
                    return stored, f"从附近箱子补齐磁石绑定物资 {item}", None
                return None, "磁石绑定物资未齐，暂不派发", None
        if goal.skill == SmeltIron.name and (stored := self._chest_smelting_input(state, args)):
            return stored, "从附近箱子补齐冶炼物资", None
        if goal.id == "prep_wood" and (stored := self._chest_prerequisite(state, goal.done_items)):
            return stored, "从附近箱子补齐开局木料", None
        if goal.id == "prep_furnace" and not SmeltIron.has_iron_input(state) and has_active_iron_lease(state):
            card_hit("C-554", "铁料已经入炉，跳过台账直接派发的备用熔炉")
            return None, "铁料已经入炉，无需合成备用熔炉", None
        if goal.id == PICKAXE_PREP_GOAL:
            return self._diagnose_skill(goal.skill, args, state, pickaxe_prep=True)
        if goal.id == "upgrade_tools":
            return self._diagnose_skill(goal.skill, args, state, stone_plus=True)
        if (goal.id == "iron_tools" and goal.skill == CraftIronGear.name
                and (block := self.environment_block(CraftIronGear.goal.format(item="iron_pickaxe"))) is not None
                and block.missing_predicate == "station_ready:crafting_table"
                and not state.count("crafting_table") and not can_afford_gear(state, "crafting_table")):
            if stored := self._chest_prerequisite(state, ("crafting_table>=1", "@gear_ready:crafting_table>=1")):
                return stored, "从附近箱子补齐工作台或木料", None
        if goal.id == "iron_tools" and _can_prep_iron_table(
            goal, state, self.environment_block(CraftIronGear.goal.format(item="iron_pickaxe")),
        ):
            table, reason, remaining = self._diagnose_skill("craft_gear", {"item": "crafting_table"}, state)
            if table is not None:
                return table, "craft_iron_gear 缺可达工作台，先合成工作台", None
            return None, f"craft_iron_gear 缺可达工作台；补台受阻：{reason}", remaining
        if goal.skill == "build_and_enter_portal":
            if (first_diamond_precedes_lava(state, memo_for(state), self.completed_advancements)
                    and not portal_frame_supplied(state)):
                card_hit("C-1608", "跳过浇筑捷径，等待钻石护体进度与钻石镐")
                return None, "先完成钻石护体和钻石镐，再准备下界门", None
            # 12-05 赛后：C-1630 的「先补齐 14 块再建门」只管挖黑曜石建门这条路。包里黑曜石还不够一扇门、
            # 但已能带桶就地浇筑（C-1607/C-1616 的岩浆捷径）时，交给浇筑流程，附魔台的 4 块之后再补。
            if (goal.id == "enter_the_nether" and not args.get("build_only")
                    and state.world_scope()[0] == "overworld"
                    and not (memo := memo_for(state)).has_active_portal(dimension="overworld")
                    and not (state.count("obsidian") < memo.portal_obsidian_target() and cast_supplied(state))):
                need = self._portal_obsidian_gather_count(state)
                effective = self._effective_portal_obsidian(state)
                stock = state.count("obsidian")
                if effective < need and (effective == stock or not needs_surface_portal_cast(state)):
                    count = stock + need - effective
                    supply, why, remaining = self._diagnose_skill(MineObsidian.name, {"count": count}, state)
                    if supply is not None:
                        reason = f"建门前先补齐 {need} 块黑曜石"
                        if not probe and count < need:
                            card_hit("C-1635", f"已放置黑曜石折算后只补包内至 {count} 块")
                        if not probe and need > PORTAL_OBSIDIAN_COUNT:
                            card_hit("C-1630", "建门前有附魔台缺口，先补齐 14 块黑曜石再造门")
                        return supply, reason, None
                    if stock < memo.portal_obsidian_target():
                        return None, why, remaining
                    if (memo.query("obsidian", include_unreachable=True) or memo.lava_candidates()
                            or any(pool.status == "bad" for pool in memo.lava_pools(include_unavailable=True))):
                        if not probe and remaining is not None:
                            card_hit("C-1631", "仍有黑曜石或岩浆线索，等待补满 14 块的采集冷却")
                        return None, why, remaining
                elif not probe and stock < need <= effective:
                    card_hit("C-1635", "半成品门框计入备料上限，跳过建门前额外采矿")
            supply, reason, args = self._apply_nether_preflight(state, goal.skill, args, probe=probe)
            if supply is not None:
                return supply, reason, None
        if (goal.id == "form_obsidian" and args.get("count", 1) == 1 and not args.get("fill_bucket")
                and self._portal_stock_pending(state) and obsidian_pick_ready(state)):
            count = self._portal_obsidian_gather_count(state) + state.count("obsidian") - self._effective_portal_obsidian(state)
            args = {**args, "count": count}
            if not probe:
                card_hit("C-1077", f"黑曜石首趟直取 {PORTAL_OBSIDIAN_COUNT} 块门框用料")
                if count > PORTAL_OBSIDIAN_COUNT:
                    card_hit("C-1620", f"首次黑曜石采集目标提高到 {count} 块，同时备门框和附魔台")
        if (goal.id == "enchant_item" and self._post_diamond_quota(state) is not None
                and is_daytime(state) is True and not is_night_shelter_window(state.st)):
            supply, _, _ = self._diagnose_skill("gather_enchant_book_material", {}, state)
            if supply is not None:
                return supply, "附魔用书先收集近场已观测的缺料", None
        if goal.rebuild_armor:
            return self._diagnose_skill(goal.skill, args, state, rebuild_armor=True)
        return self._diagnose_skill(goal.skill, args, state)

    def _choose_ocean_departure(self, state: State, *, allow_islet_recovery: bool = False) -> Optional[PlanDecision]:
        skill = self._try_make(DepartOceanSpawn.name, {}, state)
        if skill is not None and not DepartOceanSpawn.confirmed_block(state, allow_islet_recovery=allow_islet_recovery):
            if (blocked := DepartOceanSpawn.repeated_dispatch_block(state)) is not None:
                block = self._environment_blocks[skill.attempted_scope] = _EnvironmentBlock(self._clock)
                block.record(_EnvironmentFailure.observe(blocked, state, state.snapshot(), now=self._clock()))
                return None  # Keep evaluating the existing land work and exploration alternatives.
            return PlanDecision(skill, "rule", "确认海上落脚点或未完成航程，离岛寻岸", environment_recovery=True)
        return None

    def _diagnose_skill(self, name: str, args: Optional[dict], state: State, *,
                        ignore_environment: bool = False,
                        report_environment_cooldown: bool = True,
                        pickaxe_prep: bool = False, stone_plus: bool = False,
                        rebuild_armor: bool = False,
                        safety_return: bool = False) -> tuple[Optional[Skill], str, Optional[float]]:
        """检查单个技能，只有失败冷却是唯一阻塞时才返回剩余秒数。"""
        if self._diamond_relocation_blocks(name, state):
            return None, "采钻挂起，先完成地表外迁", None
        if self._requires_surface_skill(name, state, args) and self._surface_dispatch_deferred(state):
            return None, "当前矿道返表暂缓，此技能需要地表", None
        cls = self.registry.get(name)
        if cls is None:
            return None, f"技能 {name!r} 未在 REGISTRY 注册", None
        if not skill_choice.meets_verification(cls, self.min_verified):
            return None, f"技能 {name} 验证等级为 {cls.verified}，低于要求 {self.min_verified}", None
        if self.brake_blocks(name, state, safety_return=safety_return):
            # Do not feed a ledger brake into tactical cooldown clearing or stop-loss.
            return None, f"技能 {name} 因同因连撞暂不可用", None
        pickaxe_prep = pickaxe_prep and issubclass(cls, CraftGear)
        local_prep = (pickaxe_prep or (stone_plus and issubclass(cls, CraftGear))) and mine_pick_prep_item(
            state, stone_plus=stone_plus,
        ) is not None
        rebuild_armor = rebuild_armor and issubclass(cls, CraftIronGear)
        bound, arg_errs = bind_args(cls, args or {})
        if arg_errs:
            return None, f"技能 {name} 参数非法（{' | '.join(arg_errs)}）", None
        # Fill-only uses its own can_start check; the class gate is for mining obsidian.
        fill_only = name == MineObsidian.name and bound["fill_bucket"]
        if not (local_prep or rebuild_armor or fill_only):
            # The village-only loadout gate depends on the bound destination.
            blocker = (cls.blocked(state, destination=bound["destination"])
                       if cls is OverworldExpedition else cls.blocked(state))
            if blocker:
                return None, f"技能 {name} 前置受阻（{blocker}）", None
        if name == MineDiamond.name and (quota := self._post_diamond_quota(state)) is not None:
            if state.count("diamond") >= quota:
                card_hit("C-1021", f"钻石已达计分和备用镐预算 {quota}，不派采钻")
                return None, "钻石已达计分与备用镐预算", None
            bound["count"] = min(bound["count"], quota)
        if (name == MineObsidian.name and not fill_only and state.world_scope()[0] == "overworld"
                and self._post_diamond_quota(state) is not None and state.count("obsidian") < bound["count"]
                and not obsidian_work_evidence(state)
                and not (is_underground(state) and underground_obsidian_lead(state))):
            return None, "先确认现成黑曜石或带水桶赴已知岩浆点", None
        if pickaxe_prep or local_prep:
            inst = cls.for_pickaxe_prep(**bound, local=local_prep, stone_plus=stone_plus)
        elif rebuild_armor:
            inst = cls.for_rebuild(**bound)
        else:
            inst = cls(**bound)
        env_blk = None if ignore_environment else self.environment_block(inst.cooldown_key(state))
        if local_prep and not ignore_environment and is_night_pickaxe_window(state.st):
            env_blk = env_blk or self.environment_block(CraftGear.night_pick_scope)
        if env_blk is not None:
            remaining = None
            if report_environment_cooldown and self._first_iron_phase(state) and (
                name == "smelt_iron" or name == "craft_iron_gear" and bound.get("item") == "iron_pickaxe"
            ):
                remaining = self._env_cooldown_remaining(env_blk)
            return None, f"技能目标 {inst.goal} 被环境挂起（{env_blk}）", remaining
        if not inst.can_start(state):
            return None, f"技能 {name}({bound}) 当前不可启动（can_start=False）", None
        if not self._materials_ready(inst, state):
            return None, f"技能 {name} 的物资被预留、数量不足或库存待刷新", None
        if _night_open_mine_blocked(inst, state):
            return None, "夜间露天开矿前先避险", None
        cooldown_key = inst.cooldown_key(state)
        if cooldown_key not in self._recovery_cooldown_keys:
            remaining = skill_base._COOLDOWN.get(cooldown_key, 0.0) - time.time()
            if remaining > 0.0:
                return None, f"技能 {name}（{inst.goal}）处于失败冷却期", remaining
        self.configure_dispatch(inst, state)
        return inst, "", None

    def _obsidian_cast_iron_need(self, state: State) -> int:
        if state.inventory_dirty or state.count("obsidian") >= PORTAL_OBSIDIAN_COUNT:
            return 0
        block = self.environment_block(MineObsidian.goal)
        if block is None or block.missing_predicate != _OBSIDIAN_CAST_BUCKETS:
            return 0
        return max(0, obsidian_cast_missing_buckets(state) * _BUCKET_INGOTS - state.count("iron_ingot"))

    def _portal_obsidian_gather_count(self, state: State) -> int:
        enchant = self.ledger_map.get("enchant_item")
        if (enchant is not None and enchant.id not in self._abandoned_goals
                and not is_goal_stopped_out(enchant, self.ep_goal_fails, self.ep_goal_elapsed)
                and not is_goal_achieved(enchant, state, self.completed_advancements)
                and needs_enchanting_table(state)):
            return PORTAL_OBSIDIAN_COUNT + ENCHANT_TABLE_OBSIDIAN_COUNT
        return PORTAL_OBSIDIAN_COUNT

    @staticmethod
    def _effective_portal_obsidian(state: State) -> int:
        return state.count("obsidian") + sum(
            len(row.cells) for row in memo_for(state).partial_portals(dimension="overworld")
        )

    def _night_portal_obsidian_need(self, state: State, *, underground_only: bool = False) -> int | None:
        if self._post_diamond_quota(state) is None or not _night_mine_goal_pending(self, state, "enter_the_nether"):
            return None
        need = self._portal_obsidian_gather_count(state)
        stock = state.count("obsidian")
        effective = self._effective_portal_obsidian(state)
        if effective >= need:
            if stock < need:
                card_hit("C-1635", "半成品门框已补足备料上限，夜间不再补采黑曜石")
            return None
        count = stock + need - effective  # MineObsidian takes a carried inventory target.
        if not underground_only and obsidian_work_hint(state):
            return count
        return count if is_underground(state) and underground_obsidian_lead(state) else None

    def _try_night_portal_obsidian(self, state: State, need: int) -> Optional[Skill]:
        if ((state.hp >= 12.0 or is_underground(state))
                and (obs := self._try_make(MineObsidian.name, {"count": need}, state)) is not None):
            card_hit("C-1632", f"夜间避难所优先补齐{need}块黑曜石，不再抢派采钻")
            return obs
        return None

    def _goal_supplies(self, goal: GoalSpec, state: State):
        waiting_at_gate = (
            goal.id == "enter_the_nether" and memo_for(state).has_active_portal(dimension="overworld")
            and bool(nether_preflight_missing(state))
        )
        if not waiting_at_gate and goal.id in PORTAL_CHAIN_GOALS and (count := self._obsidian_cast_iron_need(state)) > 0:
            card_hit("C-1077", f"观测到浇铸缺桶，为补桶冶炼 {count} 块缺少的铁锭")
            yield f"iron_ingot>={state.count('iron_ingot') + count}", SmeltIron.name, {"count": count}
        for requirement, name, args in _supplies(goal, state, completed_advs=self.completed_advancements):
            if name == MineObsidian.name:
                if waiting_at_gate:
                    card_hit("C-1117", "主世界已有活动门，等待远征物资时不再补采门框")
                    continue
                if (goal.id == "enter_the_nether" and args.get("count") == PORTAL_OBSIDIAN_COUNT
                        and not args.get("fill_bucket")
                        and (count := self._portal_obsidian_gather_count(state)) > PORTAL_OBSIDIAN_COUNT):
                    args = {**args, "count": count}
                    card_hit("C-1620", f"下界门补料采集目标提高到 {count} 块，同时备附魔台")
            yield requirement, name, args

    def _chest_supply(self, state: State, requests: Mapping[str, int]) -> Optional[Skill]:
        if not state.inventory_dirty:
            for item, count, _, _ in withdraw_requests(state, requests):
                if skill := self._try_make("manage_camp_chest", {"mode": "withdraw", "item": item, "count": count}, state):
                    return skill
        return None

    def _rebuild_stock(self, step: GoalPlanStep, state: State) -> Optional[Skill]:
        if step.gear_prereq and state.world_scope()[0] == "overworld":
            gear = self.ledger_map[step.gear_prereq]
            if stored := self._chest_supply(state, recovery_stock_requests(gear, state)):
                self._last_selected_goal_id = gear.id
                return stored
        return None

    def _gear_reason(self, step: GoalPlanStep, reason: str) -> str:
        if not step.gear_prereq:
            return reason
        if not self._autonomous_target and self.target_goal and step.gear_prereq != step.root_goal.id:
            prefix = f"定向目标 {step.root_goal.id} 缺{GEAR_LABELS[step.gear_prereq]}，先补{GEAR_LABELS[step.gear_prereq]}"
        else:
            prefix = f"重建核心装备：先补{GEAR_LABELS[step.gear_prereq]}"
        return f"{prefix}：{reason}"

    def _chest_prerequisite(self, state: State, requirements: Collection[str]) -> Optional[Skill]:
        if (not requirements or state.inventory_dirty
                or not memo_for(state).has_chest_stock(dimension=state.world_scope()[0])):
            return None
        requests = {}
        for requirement in requirements:
            for item, count in material_requests(state, requirement).items():
                if 0 < count <= 64:
                    requests[item] = max(count, requests.get(item, 0))
        return self._chest_supply(state, requests)

    def _chest_smelting_input(self, state: State, args: Mapping[str, Any]) -> Optional[Skill]:
        # A live lease already owns the furnace. Otherwise, check stock before collecting inputs.
        if (args.get("collect_only") or args.get("stock_only") or state.inventory_dirty
                or not memo_for(state).has_chest_stock(dimension=state.world_scope()[0]) or has_active_iron_lease(state)):
            return None
        for requests in smelting_requests(state, args.get("count", 3)):
            if stored := self._chest_supply(state, requests):
                return stored
        return None

    def _diagnose_supply(
        self, goal: GoalSpec, requirement: str, name: str, args: dict, state: State,
    ) -> tuple[Optional[Skill], str, Optional[float], str]:
        if not args.get("stock_only") and (skill := self._chest_prerequisite(state, (requirement,))):
            return skill, f"从附近箱子补齐 {requirement}", None, goal.id
        if name == SmeltIron.name and (skill := self._chest_smelting_input(state, args)):
            return skill, "从附近箱子补齐冶炼物资", None, goal.id
        inst, reason, remaining = self._diagnose_skill(name, args, state)
        if inst is None:
            return None, reason, remaining, goal.id
        if name == "smelt_iron" and goal.id == "iron_tools" and not goal.done_advancements:
            # Restoration is mainline work; the prerequisite chain already checks furnace readiness.
            inst.allow_copper_handoff = False
            card_hit("C-688", f"补铁镐只派发缺少的 {inst.args['count']} 块铁锭")
            return inst, "为补造铁镐冶炼缺少的铁锭", None, goal.id
        if name == "smelt_iron" and not inst.args.get("collect_only") and not has_ready_iron_lease(state):
            if not SmeltIron.has_iron_input(state) and has_active_iron_lease(state):
                card_hit("C-554", f"{goal.id} 补铁只需等待已有租约，不另开炉")
                return None, "铁料已经入炉，无需合成备用熔炉", None, goal.id
            prep = self.ledger_map.get("prep_furnace")
            can_prepare = (
                prep is not None and prep.stage in self.include_stages
                and prep.id not in self._abandoned_goals and prep.id not in self._hub_suspensions
                and not is_goal_stopped_out(prep, self.ep_goal_fails, self.ep_goal_elapsed)
            )
            furnace_ready, can_craft_locally = furnace_worksite(state, self.station_client, check_table=can_prepare)
            if not furnace_ready:
                if prep is not None and can_craft_locally:
                    craft, reason, remaining = self._diagnose_skill(prep.skill, prep.args_dict, state)
                    if craft is not None:
                        card_hit("C-191", f"{goal.id} 补铁前先在近场合炉")
                        return craft, f"为目标 {goal.id} 补铁前先推进 {prep.id}", None, prep.id
                    card_hit("C-191", f"{goal.id} 的就地合炉当前受阻，推迟补铁")
                    return None, reason, remaining, prep.id
                card_hit("C-191", f"{goal.id} 无可交互铁炉或就地合炉方案，推迟补铁")
                return None, "补铁前未确认可用熔炉，且无法就地合炉", None, goal.id
        if goal.id == "ol_betsy" and name == CraftGear.name and args.get("item") == "arrow":
            card_hit("C-1345", "弩射未能连同配方执行，先派发随身材料合箭")
        if goal.id == "shoot_arrow" and name == "hunt_mob" and args.get("drop") == "arrow":
            card_hit("C-949", "瞄准目标缺弹药，派发骷髅补箭")
            if state.count("firework_rocket"):
                card_hit("C-1227", "射箭缺真箭，背包虽有烟花仍派发补箭")
        if goal.id == "sleep_in_bed" and name == CraftIronGear.name and args.get("item") == "shears":
            card_hit("C-1272", "备床目标缺羊毛，以余铁先派发剪刀")
        if goal.id == "brew_potion" and name in ("gather_redstone", "gather_sand", "smelt_glass"):
            card_hit("C-1415", f"为制水瓶与酿造派发缺料步骤 {name}")
        return inst, f"为目标 {goal.id} 补齐前置材料（{requirement}）", None, goal.id

    def _recover_blocked_skill_prereq(
        self,
        skill_name: str,
        state: State,
        seen_goals: Optional[set[str]] = None,
    ) -> tuple[Optional[Skill], str]:
        """当技能（或补料技能）因 `cls.blocked(state)` 受阻时，回溯对应目标的未满足前置工具/工作站链。"""
        cls = self.registry.get(skill_name)
        if cls is None or not cls.blocked(state):
            return None, ""
        seen = seen_goals if seen_goals is not None else set()
        providers = [g for g in self.active_goals if g.skill == skill_name and g.prereq_goals]
        for prov in providers:
            if prov.id in seen:
                continue
            seen.add(prov.id)
            inst, why = self._expand_unmet_prereq_chain(prov, state, seen)
            if inst is not None:
                return inst, why
        return None, ""

    def _expand_unmet_prereq_chain(
        self,
        goal: GoalSpec,
        state: State,
        seen: set[str],
    ) -> tuple[Optional[Skill], str]:
        """深度优先展开 `goal` 未满足的 `prereq_goals`（工具/工作站耗尽或死后丢失时自动补造）。"""
        if not goal_opportunity_available(goal, state, completed_advs=self.completed_advancements,
                                          allow_diamond_prereqs=self._allow_diamond_prereqs):
            return None, ""
        for pid in goal.active_prereqs(state, self.completed_advancements):
            parent = self.ledger_map.get(pid)
            if parent is None or parent.id in seen:
                continue
            if is_prereq_satisfied(parent, state, self.completed_advancements):
                continue
            if not goal_opportunity_available(parent, state, completed_advs=self.completed_advancements,
                                              allow_diamond_prereqs=self._allow_diamond_prereqs):
                continue
            if goal_env_hold(parent.id, state):
                continue
            parent = parent.for_state(state, self.completed_advancements)
            seen.add(parent.id)
            inst, why = self._expand_unmet_prereq_chain(parent, state, seen)
            if inst is not None:
                return inst, why
            if (fill := goal_chest_fill(state, parent)) is not None:
                if (stored := self._chest_supply(state, {fill[0]: fill[1]})) is not None:
                    self._last_selected_goal_id = parent.id
                    return stored, f"从营地箱取回 {fill[0]} 补齐 {parent.id}"
            ready = all(check_item_expr(state, expr) for expr in parent.prereq_items)
            if not ready and (stored := self._chest_prerequisite(state, parent.prereq_items)) is not None:
                self._last_selected_goal_id = parent.id
                return stored, f"从附近箱子补齐 {parent.id} 的前置物资"
            if ready:
                cand, _, _ = self._diagnose_goal_skill(parent, parent.args_dict, state)
                if cand is not None:
                    self._last_selected_goal_id = parent.id
                    return cand, f"恢复受阻技能前置 {parent.id}（{parent.title}）"
                rec_inst, rec_why = self._recover_blocked_skill_prereq(parent.skill, state, seen)
                if rec_inst is not None:
                    return rec_inst, rec_why
            if not ready or parent.gather_when_blocked:
                for req_expr, fb_skill, fb_args in self._goal_supplies(parent, state):
                    cand, why, _, owner = self._diagnose_supply(parent, req_expr, fb_skill, fb_args, state)
                    if cand is not None:
                        self._last_selected_goal_id = owner
                        return cand, why
                    rec_inst, rec_why = self._recover_blocked_skill_prereq(fb_skill, state, seen)
                    if rec_inst is not None:
                        return rec_inst, rec_why
        return None, ""

    def _apply_nether_preflight(
        self,
        state: State,
        skill_name: str,
        args: Optional[Mapping[str, Any]],
        *, probe: bool = False,
    ) -> tuple[Optional[Skill], str, dict[str, Any]]:
        """Use the expedition route when prepared; otherwise allow a short first touch."""
        eff_args = dict(args or {})
        if skill_name != "build_and_enter_portal" or eff_args.get("build_only"):
            return None, "", eff_args
        st = state.snapshot()
        dim = str(st.get("dimension") or "overworld").removeprefix("minecraft:").strip().lower() or "overworld"

        cls = self.registry.get("build_and_enter_portal")
        cls_params = getattr(cls, "params", {}) or {} if cls is not None else {}
        if dim != "overworld":
            if dim in ("nether", "the_nether") and "first_touch" in cls_params and not nether_entry_achieved(state):
                if not nether_preflight_ready(state):
                    # Still in the short first crossing after a replan: return through the gate.
                    eff_args.update(first_touch=True, build_only=False, strict_preflight=False, auto_bunker=False)
                elif not probe:
                    card_hit("C-1634", "首次跨门后重规划且物资齐备，不强制原路折返")
            return None, "", eff_args
        missing = nether_preflight_missing(state)
        if missing and first_touch_entry_ready(state):
            eff_args.update(build_only=False, strict_preflight=False, auto_bunker=False)
            if "first_touch" in cls_params:
                eff_args["first_touch"] = True
            if not probe:
                card_hit("C-1564", "首次摸门：跳过行前物资直接进")
            return None, "", eff_args

        if "auto_bunker" in cls_params:
            eff_args["auto_bunker"] = True
        if "strict_preflight" in cls_params:
            eff_args["strict_preflight"] = True

        if not missing and "first_touch" in cls_params and not nether_entry_achieved(state):
            eff_args["first_touch"] = False
        food_item = nether_preflight_item(state, "nether_food>=")
        block_item = nether_preflight_item(state, "cobblestone>=")
        weapon_item = nether_preflight_item(state, "weapon>=")
        needed_blocks = nether_block_requirement(state)
        if missing and not probe:
            if block_item is not None and not block_item.ok and needed_blocks > NETHER_BLAST_BLOCK_MIN:
                card_hit("C-1566", f"按侦察结果加严清单：方块要 {needed_blocks}")
            elif weapon_item is not None and weapon_item.code in missing:
                card_hit("C-1566", "按侦察结果加严清单：先补石剑以上的武器")
            elif "health>=16" in missing:
                card_hit("C-1566", "按侦察结果加严清单：血不满 16 不进")
        if not missing:
            if (not probe and block_item is not None and needed_blocks <= NETHER_BLAST_BLOCK_MIN
                    and not block_item.reason.startswith("没有落点侦察记录")):
                card_hit("C-1566", "按侦察结果放宽清单：落点安全，16 块方块即可")
            if nether_optional_gear_missing(state):
                scope = state.world_scope()
                if self._nether_optional_gear_attempt != scope:
                    if (gear := self._optional_nether_gear(state)) is not None:
                        if not probe:
                            self._nether_optional_gear_attempt = scope
                            card_hit("C-1557", "下界行前只缺盾牌/铁甲，持铁锭顺手合一次")
                        return gear, "下界行前检查：顺手持铁锭补一次盾牌/铁甲，合不成不拦", eff_args
                # C-1557: shield/iron armor stay advisory; never stage a build-only gate for them.
                eff_args["build_only"] = False
                eff_args["strict_preflight"] = False
                if not probe:
                    card_hit("C-1557", "行前检查只缺盾牌/铁甲，直接铸门进下界")
            attempt = state, state.world_scope()
            if self._nether_backup_attempt != attempt and cls is not None and not cls.blocked(state):
                cand, _, _ = self._diagnose_skill("manage_camp_chest", {"mode": NETHER_BACKUP_MODE}, state)
                if cand is not None:
                    if not probe:
                        self._nether_backup_attempt = attempt
                        card_hit("C-592", "下界行前已有可原地开的营地箱，仅一次存富余")
                    return cand, "下界行前：就近存一次富余物资，不建箱", eff_args
            return None, "", eff_args

        if "flint_and_steel" in missing:
            cand, _, _ = self._diagnose_skill("gather_flint", {"portal_only": True}, state)
            if cand is not None:
                return cand, "下界行前检查：先到已知废弃门取点火物", eff_args
            if state.count("iron_ingot") >= 1 and state.count("flint") >= 1:
                cand, _, _ = self._diagnose_skill("craft_iron_gear", {"item": "flint_and_steel"}, state)
                if cand is not None:
                    return cand, "下界行前检查：先合成打火石", eff_args
            elif state.count("flint") < 1:
                cand, _, _ = self._diagnose_skill("gather_flint", {}, state)
                if cand is not None:
                    return cand, "下界行前检查：先采掘砂砾补齐燧石", eff_args

        if NETHER_FOOD_REQUIREMENT in missing:
            if is_daytime(state) is not False:
                cand, _, _ = self._diagnose_skill("gather_food", {"target_cooked": NETHER_FOOD_MIN}, state)
                if cand is not None:
                    if not probe:
                        card_hit("C-592", "按熟食份数派发下界补粮")
                    reason_text = food_item.reason if food_item is not None else f"行前 {NETHER_FOOD_MIN} 份食物"
                    return cand, f"下界行前检查：{reason_text}", eff_args

        if block_item is not None and not block_item.ok:
            if best_pickaxe(state) in STONE_OR_BETTER_PICKS:
                shortfall = nether_blast_block_shortfall(state)
                cand, _, _ = self._diagnose_skill("mine_stone", {"count": min(32, shortfall)}, state)
                if cand is not None:
                    if not probe:
                        card_hit("C-592", f"按下界建材缺额补挖 {shortfall} 块圆石")
                    return cand, f"下界行前检查：{block_item.reason}，补挖 {shortfall} 块圆石", eff_args

        if weapon_item is not None and not weapon_item.ok:
            cand, _, _ = self._diagnose_skill("craft_gear", {"item": "stone_sword"}, state)
            if cand is not None:
                if not probe:
                    card_hit("C-1566", "按侦察结果加严清单：先合石剑再进下界")
                return cand, f"下界行前检查：{weapon_item.reason}，先补一把石剑", eff_args

        sheltered_gate = _nether_gate_sheltered(state)
        if ("build_only" in cls_params and "flint_and_steel" not in missing
                and (is_daytime(state) is True or sheltered_gate)
                and not memo_for(state).has_active_portal(dimension="overworld")):
            build_args = {**eff_args, "build_only": True, "strict_preflight": False}
            cand, _, _ = self._diagnose_skill(skill_name, build_args, state)
            if cand is not None:
                if not probe:
                    if sheltered_gate and is_daytime(state) is not True:
                        card_hit("C-1557", "地下矿道建门不看昼夜，夜里也派发 build_only 门厅")
                    card_hit("C-1117", "补齐下界行前物资受阻，先派发主世界建门点火")
                return cand, "下界行前物资暂缺，先建门点火，不进下界", build_args

        return None, "", eff_args

    def _optional_nether_gear(self, state: State) -> Optional[Skill]:
        """C-1557: one opportunistic shield/armor craft; a failure must not stop crossing."""
        gaps = nether_optional_gear_missing(state)
        if "shield" in gaps and (total_planks(state) + total_logs(state) * 4) >= 6:
            cand, _, _ = self._diagnose_skill("craft_iron_gear", {"item": "shield"}, state)
            if cand is not None:
                return cand
        if "iron_armor" in gaps:
            for piece in IRON_ARMOR:
                if state.count("iron_ingot") >= _IRON_RESERVE_COSTS[piece]:
                    cand, _, _ = self._diagnose_skill("craft_iron_gear", {"item": piece}, state)
                    if cand is not None:
                        return cand
        return None

    def expand_objective_skill(self, state: State, *,
                               rebuild_goal: Optional[str] = None) -> tuple[Optional[Skill], str]:
        """针对 `target_goal` 展开下一个可启动技能；无法展开时返回 `(None, 明确原因)`。"""
        self._last_selected_goal_id = None
        self._last_expand_cooldown = self._last_expand_mine_retry = None
        self._last_expand_supply_goal_id = None
        target_ids = normalize_goal_ids(self.target_goal)
        if len(target_ids) == 1 and (goal := self.ledger_map.get(target_ids[0])) is not None:
            if self.breakout is not None and goal.id in self.breakout.held_goals(self._clock()):
                return None, f"目标 {goal.id} 同因回环挂起"
            restoring_pick = goal.id == "iron_tools" and iron_pick_restore_needed(
                state, (), self.completed_advancements, target_ids=target_ids,
            )
            if not restoring_pick and is_goal_achieved(goal, state, self.completed_advancements):
                return None, f"目标 {goal.id} 已达成"
            if not rebuild_goal and (
                self._autonomous_target or not focus_gear_prerequisite(goal, state, memo_for(state), self.completed_advancements)
            ) and not goal_opportunity_available(goal, state, completed_advs=self.completed_advancements,
                                                 allow_diamond_prereqs=self._allow_diamond_prereqs):
                return None, f"目标 {goal.id} 尚缺现场机会或物资"
            # Pull these direct supplies before expanding acquisition prerequisites: lapis otherwise sends
            # enchanting back to the diamond chain, and a lost pick otherwise sends us back to mining.
            if goal.id in ("enchant_item", "iron_tools") and (
                goal.id not in self._hub_suspensions and goal.id not in self._abandoned_goals
                and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                and not goal_env_hold(goal.id, state) and not overworld_return_needed(goal, state)
            ):
                need = ("lapis_lazuli>=1",) if goal.id == "enchant_item" else goal.prereq_items
                if stored := self._chest_prerequisite(state, need):
                    self._last_selected_goal_id = goal.id
                    return stored, f"从附近箱子补齐 {goal.id} 的前置物资"
        opportunity_reasons: list[tuple[str, str]] = []
        ranked = self._rank(state, opportunity_reasons=opportunity_reasons, rebuild_goal=rebuild_goal)
        if not ranked:
            if opportunity_reasons:
                return None, "；".join(reason for _, reason in opportunity_reasons[:3])
            if self.target_goal:
                blocked = self.blocked_targets(state, self.target_goal, refresh=False)
                if blocked:
                    first_err = next(iter(blocked.values()))
                    return None, f"目标链被环境挂起（{first_err}，唤醒={first_err.wake_on}）"
                for g in self.active_goals:
                    if not is_goal_achieved(g, state, self.completed_advancements) and is_goal_stopped_out(
                        g, self.ep_goal_fails, self.ep_goal_elapsed
                    ):
                        return None, f"目标链节点 {g.id} 已触及本轮失败或时间止损上限"
                return None, f"目标 {self.target_goal} 已达成或无未完成步骤"
            return None, "当前台账无未完成目标"

        reasons: list[str] = []
        cooling = mine_retry = None
        iron_rush = self.first_iron_rush(state)
        for step in ranked:
            g = step.step_goal
            if rebuild_goal and step.root_goal.id != rebuild_goal:
                continue
            if (fill := chain_chest_fill(state, step.chain)) is not None:
                if (stored := self._chest_supply(state, {fill[0]: fill[1]})) is not None:
                    self._last_selected_goal_id = fill[2]
                    return stored, self._gear_reason(step, f"从营地箱取回 {fill[0]} 补齐 {fill[2]}")
            if stored := self._rebuild_stock(step, state):
                return stored, self._gear_reason(step, f"从已知箱子取 {stored.args['item']}")
            if iron_rush and (kit := self._opening_kit_step(g.id, state)) is not None:
                self._last_selected_goal_id = g.id
                card_hit("C-372", "采铁前一次补齐石器与熔炉")
                return kit, self._gear_reason(step, "一次备齐开局石器与熔炉")
            ready = all(check_item_expr(state, expr) for expr in g.prereq_items)
            needs_return = overworld_return_needed(g, state)
            if ready or needs_return:
                if g.id == "prep_wood" and (ocean := self._choose_ocean_departure(state)) is not None:
                    return ocean.skill, ocean.reason
                inst, why_not, remaining = self._diagnose_goal_skill(g, g.args_dict, state)
                if inst is not None:
                    self._last_selected_goal_id = g.id
                    if inst.name == ReturnToOverworld.name:
                        return inst, f"先经下界门返回主世界，再推进 {g.id}"
                    return inst, self._gear_reason(step, why_not or f"推进目标 {g.id}（{g.title}）")
                if remaining is None and not needs_return:
                    rec_inst, rec_why = self._recover_blocked_skill_prereq(g.skill, state)
                    if rec_inst is not None:
                        return rec_inst, self._gear_reason(step, rec_why)
                reasons.append(f"{g.id}: {why_not}")
                if remaining is not None and cooling is None:
                    cooling = g.id, remaining
                mine_retry = earlier_mine_retry(mine_retry, g.id, g.skill, remaining, state=state)
            if not needs_return and (not ready or g.gather_when_blocked):
                if not ready and (stored := self._chest_prerequisite(state, g.prereq_items)) is not None:
                    self._last_selected_goal_id = g.id
                    return stored, self._gear_reason(step, f"从附近箱子补齐 {g.id} 的前置物资")
                matched_fb = False
                for req_expr, fb_skill, fb_args in self._goal_supplies(g, state):
                    matched_fb = True
                    inst, why_not, remaining, owner = self._diagnose_supply(g, req_expr, fb_skill, fb_args, state)
                    if inst is not None:
                        self._last_selected_goal_id = owner
                        self._last_expand_supply_goal_id = g.id
                        return inst, self._gear_reason(step, why_not)
                    if remaining is None:
                        rec_inst, rec_why = self._recover_blocked_skill_prereq(fb_skill, state)
                        if rec_inst is not None:
                            return rec_inst, self._gear_reason(step, rec_why)
                    reasons.append(f"{g.id}({req_expr}): {why_not}")
                    if remaining is not None and cooling is None:
                        cooling = owner, remaining
                    if owner == g.id:
                        mine_retry = earlier_mine_retry(mine_retry, g.id, fb_skill, remaining, state=state)
                if not ready and not matched_fb:
                    unmet = [expr for expr in g.prereq_items if not check_item_expr(state, expr)]
                    reasons.append(f"{g.id}: 缺少前置物资 {unmet} 且无补料技能")

        if cooling is not None:
            self._last_expand_cooldown = cooling
            self._last_expand_mine_retry = mine_retry
            cooling_step_id, _ = cooling
            if (ns_why := _night_shelter_reason(state)) is not None:
                ns = self._try_make("night_shelter", {}, state)
                if ns is not None:
                    return ns, f"夜间目标 {cooling_step_id} 冷却，禁止地表外迁改为挖洞避险 ({ns_why})"

        return None, "；".join(reasons[:3]) or f"目标 {ranked[0].step_goal.id} 无可启动技能"

    def _choose_nether_landing_bunker(self, state: State) -> Optional[PlanDecision]:
        """Prioritize building a 3x3 blast-resistant portal bunker immediately after Nether arrival."""
        st = state.snapshot()
        dim = str(st.get("dimension") or "overworld").removeprefix("minecraft:").strip().lower() or "overworld"
        if dim not in ("the_nether", "nether"):
            return None
        hostile = st.get("nearest_hostile") or {}
        hdist = 99.0
        if isinstance(hostile, Mapping) and hostile:
            try:
                raw_hdist = float(hostile.get("dist", 99.0))
                if math.isfinite(raw_hdist):
                    hdist = raw_hdist
            except (TypeError, ValueError):
                pass
        if hdist < 12.0:
            return None
        nether_camp = memo_for(state).get_camp(dimension="the_nether")
        nether_tier = int(nether_camp.get("shelter_tier", 0)) if isinstance(nether_camp, Mapping) else 0
        if nether_tier < 1 and _nether_blast_blocks(state) >= 20:
            nb_sk = self._try_make("build_spawn_shelter", {"mode": "nether_bunker"}, state)
            if nb_sk is not None:
                if dim == "nether":
                    card_hit("C-609", "nether 维度别名正确派发下界落点碉堡")
                return PlanDecision(nb_sk, "rule", "刚入下界尚未建防恶魂碉堡，优先在传送门周圈建 3×3 圆石碉堡与应急箱")
        if not self.target_goal and nether_open.scan_due(state, st=st):
            scan_sk = self._try_make(nether_open.NetherOpening.name, {}, state)
            if scan_sk is not None:
                card_hit("C-1520", "碉堡已建：先做门边大范围要塞/堡垒/资源指纹扫描再远行")
                return PlanDecision(scan_sk, "rule", "进下界固定第二步：门边碉堡里 96~128 格扫描要塞/堡垒/资源指纹写台账")
        return None

    def _nether_bail_reason(self, state: State, st: Optional[dict] = None) -> str:
        """下界避险回门触发线（跨拍累计），空串表示不需要回门。"""
        return self._nether_bail.reason(state, st if st is not None else state.snapshot())

    def _choose_unsettled_shelter(
        self, state: State, st: dict, *, read_block: BlockReader | None, allow_entry: bool = True,
    ) -> Optional[PlanDecision]:
        landing_block = None
        block = self._environment_blocks.get(NightShelter.goal)
        if block is not None and isinstance(block.error, NightShelterLandingBlocked):
            # Mine-exit/safety routing can enter here before the normal planner refresh.
            block.refresh(state, st, _environment_position(st))
            landing_block = block.error
        hold = pending_shelter_entry(state, st)
        airborne = st.get("on_ground") is False
        night = is_night_shelter_window(st)
        waiting = hold is not None and (airborne or night) and hold.waiting(st)
        physical = airborne and (
            shelter_entry_falling(st) or _requires_physical_escape(st, read_block=read_block, state=state)
            or state.get_in_wall() is not None or state.has_contact_fire(st) or st.get("on_fire")
            or ((night or landing_block is not None or waiting) and shelter_hazard(state, st))
        )
        try_entry = allow_entry and (
            (hold is not None and (st.get("on_ground") is not True or night))
            or (airborne and not mine_exit_recovery_active(state) and _night_shelter_reason(state) is not None)
        )
        if not (physical or landing_block is not None or waiting or try_entry):
            return None
        if physical:
            card_hit("C-250", "悬空坠落或水火等险情优先交给安全层")
        if (escape := self._choose_safety_escape(state, read_block=read_block, allow_scout=False)) is not None:
            return escape
        if physical:
            return PlanDecision(None, "idle", "等待安全层确认悬空险情解除", safety_escape=True)
        if landing_block is not None:
            return PlanDecision(None, "idle", str(landing_block), idle_wake_on=landing_block.wake_on)
        if try_entry and not waiting:
            if (entry := self._try_make("night_shelter", {}, state)) is not None:
                return PlanDecision(entry, "rule", "避难进场先确认安全落脚")
        if hold is not None:
            card_hit("C-251", "同台阶暂不重派避难或普通作业，等待落脚证据")
        return PlanDecision(None, "idle", "避难进场未确认安全落脚，暂停普通作业")

    def _choose_respawn_refuge(self, state: State) -> PlanDecision:
        if (skill := self._try_make("night_shelter", {"emergency_bury": True}, state)) is not None:
            card_hit("C-664", "本夜确认死亡且无甲无可用镐，派发紧急速埋避险")
            return PlanDecision(skill, "rule", "夜死重生无甲无镐，优先紧急避险", objective_deferred=True)
        card_hit("C-1352", "夜死重生暂无可用避难技能，四秒后复核")
        return PlanDecision(None, "idle", "夜死重生等待可用避险条件，不派露天作业", objective_deferred=True,
                            idle_wake_on=_NIGHT_RECHECK_WAKE, cooldown_remaining_s=_NIGHT_RECHECK_S)

    @staticmethod
    def _corpse_recovery_decision(state: State, corpse: Skill) -> PlanDecision:
        route = corpse.corpse_plan
        if not route.delayed and (not any(state.count(s) for s in _SURVIVAL_SWORDS)
                                  or inventory_food_restore(state) < 4):
            card_hit("C-987", "死后不要求随身剑粮即去捡尸")
        card_hit("C-1102", f"派出{'延后' if route.delayed else '当场'}回收死亡#{route.death_id}，{route.dist:.0f}格")
        return PlanDecision(corpse, "rule", "优先回收死亡台账中的待回收装备")

    def choose_urgent_survival_or_safe_mode(
        self, state: State, *, defer_mine_work: bool = False,
    ) -> Optional[PlanDecision]:
        """在一切目标之上的致命抢占脱险、生存补给、`safe_mode` 避险与软安全意图处理。"""
        self._last_selected_goal_id = None
        st = state.snapshot()
        defer_corpse_for_safety(state, st)
        self._sleep_wait.observe(state, st)
        self._floating_surface.observe(state, st)
        read_block = self._read_block
        if read_block is not None and (st.get("submerged") or (st.get("in_water") and _low_oxygen(st, 6.0))):
            read_block = cache(read_block)  # Share the head/sea-column observation within this decision.
        shelter = shelter_at_stance(state, st)
        if shelter is None:
            if (entry := self._choose_unsettled_shelter(state, st, read_block=read_block)) is not None:
                return entry
        if state.get_in_wall() is not None and (escape := self._choose_safety_escape(state)) is not None:
            return escape
        if state.has_contact_fire(st):
            card_hit("C-227", "接触火焰期间拦截补粮补木等常规派发")
            return self._choose_safety_escape(state) or PlanDecision(None, "idle", "等待确认已脱离火格")
        if _requires_physical_escape(st, read_block=read_block, state=state):
            return self._choose_safety_escape(state, read_block=read_block)
        if shelter is not None and shelter_hazard(state, st):
            return self._choose_shelter_work(state, st, shelter)
        underground = shelter is None and is_underground(state)
        # 真实近敌（含受击回执）与致命物理险情先于进食及 safe_mode 普通作业。
        hostile_isolated = flee_hostile_isolated(state, st, self.station_client) if shelter is None else False
        if not hostile_isolated and shelter is None:
            hostile_isolated = isolated_breakout_hostile(self, state, st)
        respawn = state.respawn_corpse
        respawn_recovery = None
        if shelter is None:
            urgent = _is_urgent_escape_hazard(
                state, read_block=read_block, hostile_isolated=hostile_isolated, client=self.station_client,
            )
            if (respawn is not None and respawn[:2] == (state.death_epoch, state.world_scope()[0])
                    and not urgent and not state.in_safe_mode
                    and not return_pending(state) and not mine_exit_recovery_active(state)
                    and (corpse := self._try_make("manage_camp_chest", {"mode": "recover_corpse"}, state,
                                                  ignore_cooldown=True))
                    and corpse.corpse_plan.death_id == respawn[2]
                    and (not corpse.corpse_plan.delayed or corpse.corpse_plan.valuable_rush)):
                if corpse.corpse_plan.valuable_rush and corpse.corpse_plan.delayed:
                    card_hit("C-1538", f"重生首拍按剩余时间预算回收延后的贵重掉落，{corpse.corpse_plan.dist:.0f}格")
                if corpse.corpse_plan.must_recover:
                    card_hit("C-1516", "重生第一拍优先回收钻石镐/黑曜石/钻石掉落，夜里也去")
                respawn_recovery = corpse
            sleep_pending = (self._sleep_wait.waiting(st, self.station_client)
                             or self._sleep_wait.awaiting_wake_confirmation(st))
            if not sleep_pending and (hunger := choose_hunger_guard(self, state, st=st, shelter=None)) is not None:
                return hunger
            if (not underground and respawn_recovery is None and not night_respawn_eligible(state)
                    and not urgent and not hostile_isolated and not sleep_pending
                    and (not self.target_goal or self._autonomous_target)
                    and (hunt := choose_open_hunt_priority(self, state, st, night_only=True, max_distance=10)) is not None):
                return hunt
            if (respawn_recovery is None and not hostile_isolated and not night_respawn_eligible(state)
                    and not covered_water_recovery_pending(state) and (underground or st.get("is_day") is True)
                    and (hunt := choose_guarded_hunt(self, state, st, tunnel=underground)) is not None):
                return hunt
            urgent_escape = self._choose_safety_escape(
                state, close_only=not urgent, read_block=read_block, hostile_isolated=hostile_isolated,
            )
            if urgent_escape is not None:
                return urgent_escape
            if (underground and not urgent and not sleep_pending and not hostile_isolated
                    and respawn_recovery is None and not covered_water_recovery_pending(state)
                    and (not self.target_goal or self._autonomous_target)
                    and has_usable_pick(state)
                    and (hunt := choose_open_hunt_priority(self, state, st, max_distance=10)) is not None):
                return hunt
            if urgent and (underground or mine_exit_recovery_active(state)):
                return PlanDecision(None, "idle", "紧急险情未解除，暂停井下作业")

        if self._sleep_wait.waiting(st, self.station_client):
            return PlanDecision(None, "idle", "已入睡，等服务端唤醒")
        if (wake := self._sleep_wait.take_timeout_wake()) is not None:
            return PlanDecision(wake, "rule", "跳夜超时，原地点床下床")
        if self._sleep_wait.awaiting_wake_confirmation(st):
            card_hit("C-1186", "跳夜超时后仍有本会话睡眠证据，暂停封口和普通作业")
            return PlanDecision(None, "idle", "跳夜超时，等待确认下床")
        mine = shelter is not None and shelter.get("kind") == MINE_SHELTER
        if shelter is not None:
            if (shelter.get("opening") or shelter.get("pending_cut")
                    or shelter.get("hunt_window") or should_open_shelter(state, st)):
                return self._choose_shelter_work(state, st, shelter)
            portal_night = ((is_mine_night_window(st) or is_night_shelter_window(st))
                            and self._active_portal_night_crossing_ready(state))
            if not mine and not portal_night:
                return self._choose_shelter_work(state, st, shelter)

        hp = float(st.get("health", 20))
        food = float(st.get("food", 20))
        low_night_hp = hp < 14.0 and is_night_shelter_window(st)
        raw_intent = getattr(state, "safety_intent", None)
        intent_kind = (
            str(raw_intent.get("kind") or raw_intent.get("intent") or "").strip().lower()
            if isinstance(raw_intent, Mapping)
            else (raw_intent.strip().lower() if isinstance(raw_intent, str) else "")
        )
        mine_needs_food = mine and food < MINE_WORK_MIN_FOOD
        deep_mine = mine and deep_sealed_mine(state, st)
        mine_meal_safe = not deep_mine or hostile_clear(st, DEEP_MINE_WORK_CLEARANCE)

        # 没有可派发的逃生技能时，也不能在残血近敌期退回进食。
        if (respawn_recovery is None and mine_meal_safe and (mine or not low_night_hp or _night_recovery_allowed(state, st))
                and not eat_threat_reason(st) and (
                    food <= 14 or (hp < 18 and food < 20) or (intent_kind in ("heal", "eat") and food < 20)
                    or mine_needs_food)):
            eat = self._try_make("eat_food", {}, state)
            if eat is not None:
                if mine_needs_food and food > 14 and hp >= 18 and intent_kind not in ("heal", "eat"):
                    card_hit("C-646", "封口矿道原地吃到可继续采矿的饱食线")
                if low_night_hp and not mine:
                    eat.night_recovery = True
                    card_hit("C-285", "夜间中低血且周边安全，先吃食回血")
                return PlanDecision(eat, "rule", f"生存补给 hp={hp} food={food}")
        if shelter is not None:
            if portal_night:
                card_hit("C-1634", "已有活动门，封口内补给完成后放行常规目标")
                return None
            defer_corpse_for_safety(state, st, "封口避难和开口撤离优先")
            if mine and defer_mine_work and not state.in_safe_mode and not state.safety_intent:
                if (hunt := choose_guarded_hunt(self, state, st)) is not None:
                    return hunt
                return None  # After food, let strategic work use the covered work slot.
            return self._choose_shelter_work(state, st, shelter)
        respawn_refuge = not underground and night_respawn_eligible(state)
        if underground:
            if (covered_water_recovery_pending(state) or state.in_safe_mode
                    or _extract_escape_intent(state, read_block=read_block, hostile_isolated=hostile_isolated,
                                              client=self.station_client) is not None):
                return self._choose_safety_escape(
                    state, read_block=read_block, hostile_isolated=hostile_isolated,
                ) or PlanDecision(
                    None, "idle", "地下避险驻留",
                )
            if not return_pending(state) and mine_exit_recovery_active(state) and can_make_local_pick(state):
                if (recovery := self._choose_mine_exit_pick_recovery(state)) is not None:
                    return recovery
            retreat = mine_shelter_retreat(state, st)
            if not retreat and is_mine_night_window(st) and self._mine_food_return_needed(state, st):
                resupply = self._choose_surface_return(state, "矿道无粮且饱食不足，先返表补给", safety_return=True)
                if resupply.skill is not None and not is_night_shelter_window(st):
                    card_hit("C-986", "黄昏饱食不足且无粮，先沿矿道返表补给")
                return resupply
            if not retreat and (seal := self._choose_dusk_mine_seal(state, st)) is not None:
                return seal
            if retreat or mine_night_site(state, st, shaft_only=True) is not None:
                reason = "矿道破口无法封住" if retreat else "夜间矿道无法安全就地封口"
                deep_healthy_mine = (
                    isinstance(st.get("pos"), (list, tuple)) and len(st["pos"]) >= 2
                    and float(st["pos"][1]) < 16.0
                    and float(st.get("health", 20.0)) >= 12.0
                    and iron_pick_count(state) > 0
                    and not self._mine_food_return_needed(state, st)
                )
                defer_surface = deep_healthy_mine or self._surface_dispatch_deferred(state)
                if (not defer_surface and float(st.get("health", 20.0)) >= 12.0
                        and food >= 6
                        and not self._mine_food_return_needed(state, st)
                        and self._night_portal_obsidian_need(state, underground_only=True) is not None):
                    card_hit("C-1632", "地下有黑曜石作业线索，暂缓因矿道无法封口返表")
                    defer_surface = True
                if defer_surface:
                    card_hit("C-1049", "夜间撤离暂缓，继续矿道补给和作业候选")
                    card_hit("C-1046", f"{reason}，返表已暂缓，交还地下调度")
                else:
                    if not retreat:
                        # Breadcrumb-only sites retain their existing night work and furnace pickup options.
                        card_hit("C-646", "已验证矿井不能就地封口，沿原返表流程撤离")
                    choice = self._choose_surface_return(state, reason)
                    if not choice.env_stalled or not has_usable_pick(state):
                        return choice
        elif not respawn_refuge and mine_exit_recovery_active(state):
            recovery = (self._choose_safety_escape(state, read_block=read_block, hostile_isolated=hostile_isolated)
                        or self._choose_mine_exit_pick_recovery(state))
            if recovery is not None:
                return recovery
        if respawn is not None:
            state.respawn_corpse = None  # Ordinary ledger dispatch owns later retries.
            if respawn_recovery is not None:
                if (escape := self._choose_safety_escape(
                    state, read_block=read_block, hostile_isolated=hostile_isolated,
                )) is not None:
                    return escape
                if respawn_recovery.corpse_plan.rush:
                    card_hit("C-1344", "安全重生后优先抢回时限内的关键装备（C-1323）")
                card_hit("C-1305", "安全重生后先派五分钟内的失装回收，再做普通作业")
                card_hit("C-1155", f"重生后先派失装回收#{respawn[2]}，{respawn_recovery.corpse_plan.dist:.0f}格")
                return self._corpse_recovery_decision(state, respawn_recovery)
        if respawn_refuge:
            defer_corpse_for_safety(state, st, "夜死重生先紧急避险")
            return self._choose_respawn_refuge(state)

        if state.in_safe_mode:
            if not self.target_goal and is_night_shelter_window(st):
                if (reason := _night_shelter_reason(state)) is not None:
                    if (decision := self._night_surface_guard(state, st, reason)) is not None:
                        if decision.skill is not None or decision.safety_escape:
                            return decision
                        return _safe_mode_idle(state, decision.reason)
                return (self._choose_safety_escape(state, read_block=read_block, hostile_isolated=hostile_isolated)
                        or _safe_mode_idle(state, "safe_mode 夜间避险驻留"))
            for item in ("stone_sword", "stone_pickaxe", "wooden_pickaxe"):
                if state.count(item) < 1 and can_afford_gear(state, item, assume_no_table=True):
                    c = self._try_make("craft_gear", {"item": item}, state)
                    if c is not None:
                        return PlanDecision(c, "rule", f"safe_mode 期间原地合成 {item}")
            return _safe_mode_idle(state, f"safe_mode 避险驻留中（剩 {state.safe_mode_remaining:.0f}s）")

        if not urgent and not underground:
            migration = choose_barren_migration(self, state, opening=not self.target_goal or self._autonomous_target)
            if migration is not None:
                return migration

        if day_food_handoff_due(self, state, st) and (food_handoff := choose_day_food(self, state, st)) is not None:
            return food_handoff

        if not underground and not urgent and (not self.target_goal or self._autonomous_target):
            iron_rush = self.first_iron_rush(state)
            if not self.target_goal and not safe_for_night_work(state, st, clear_dist=12.0):
                if (sleep := choose_sleep_priority(self, state, st, first_iron=iron_rush)) is not None:
                    return sleep
            if (shelter is None and not hostile_isolated
                    and (hunt := choose_open_hunt_priority(
                        self, state, st, max_distance=10 if iron_rush else SOLO_HUNT_DISTANCE,
                    )) is not None):
                return hunt

        # 夜间/黄昏怪多且敌怪在 6.5m+（苦力怕 8m+）缓冲外时，优先就地挖洞封口而非反复盲跑拉怪
        if not self.target_goal and not state.get_recent_hurt(max_age_s=2.0) and (ns_why := _night_shelter_reason(state)):
            st_cur = state.snapshot()
            hostile_cur = st_cur.get("nearest_hostile") or {}
            if isinstance(hostile_cur, Mapping) and hostile_cur:
                hname_cur = str(hostile_cur.get("name") or "").removeprefix("minecraft:").strip().lower()
                try:
                    hdist_cur = float(hostile_cur.get("dist", 99.0))
                except (TypeError, ValueError):
                    hdist_cur = 99.0
                if math.isfinite(hdist_cur) and hdist_cur < effective_hostile_flee_dist(state, hname_cur):
                    ns = self._try_make("night_shelter", {}, state)
                    if ns is not None:
                        return PlanDecision(ns, "rule", f"夜间怪群压近优先挖洞封口避险 ({ns_why})")

        escape = self._choose_safety_escape(state, read_block=read_block, hostile_isolated=hostile_isolated)
        if escape is not None:
            return escape
        if (not urgent and not return_pending(state) and not mine_exit_recovery_active(state)
                and (corpse := self._try_make("manage_camp_chest", {"mode": "recover_corpse"}, state))):
            return self._corpse_recovery_decision(state, corpse)
        if not self.target_goal and bed_reclaim_ready(state, st):
            if (sleep := choose_sleep_priority(self, state, st, first_iron=self.first_iron_rush(state))) is not None:
                return sleep
        if not urgent and not self.target_goal and (home := choose_home_priority(self, state, st)) is not None:
            return home
        if not self.target_goal and is_night_shelter_window(st):
            if (food < 14 and best_food(state) is None
                    and (fish := self._ready_restricted_work(GatherFood.for_covered_fishing(), state)) is not None):
                return PlanDecision(fish, "rule", "夜间缺粮，去已观察到的有顶干岸钓鱼")
            if (craft := self._choose_night_mine_pick(state, st)) is not None:
                return craft
            if not safe_for_night_work(state, st, clear_dist=12.0):
                if (work := self._choose_night_idle_work(state, st, underground=underground)) is not None:
                    return work
                if not underground:
                    return self._choose_night_shelter_fallback(state, st)
        bunker = self._choose_nether_landing_bunker(state)
        if bunker is not None:
            return bunker
        # 濒死低血量且饱食度支持自然回血（food>=18）且周边 16 格无敌怪时，先短暂原地回血避免残血直冲怪区
        regen_hp_floor = 10.0 if not has_equipped_armor(state) else 8.0
        if (
            not self.target_goal
            and food >= 18.0
            and hp < regen_hp_floor
            and not any(state.st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire"))
        ):
            hostile = state.st.get("nearest_hostile") or {}
            hdist = 99.0
            if isinstance(hostile, Mapping) and hostile:
                try:
                    raw_d = float(hostile.get("dist", 99.0))
                    if math.isfinite(raw_d):
                        hdist = raw_d
                except (TypeError, ValueError):
                    pass
            if hdist >= 16.0:
                return PlanDecision(None, "idle", f"低血量自然回血驻留 (hp={hp:.1f}, food={food:.0f})",
                                    idle_wake_on="health_recovered")
        return None

    def _first_iron_phase(self, state: State) -> bool:
        if not self._gate_first_iron or self._first_iron_obtained:
            return False
        self._first_iron_obtained = (
            "minecraft:story/iron_tools" in self.completed_advancements
            or best_pickaxe(state) in IRON_OR_BETTER_PICKS
        )
        return (
            not self._first_iron_obtained
            and not self._abandoned_goals.intersection(FIRST_IRON_TERMINAL_GOALS)
            and FIRST_IRON_GOALS.isdisjoint(self._hub_suspensions)
        )

    def _env_cooldown_remaining(self, error: EnvBlocked) -> Optional[float]:
        if error.wake_on == "cooldown":
            for block in self._environment_blocks.values():
                failure = block.active_failure
                if failure is not None and failure.error is error:
                    return max(0.0, failure.observation - self._clock())
        return None

    def _first_iron_cooldown(self, state: State) -> Optional[tuple[str, float]]:
        if not self._environment_blocks:
            return None
        cooling = [
            (gid, remaining)
            for gid, error in self.blocked_targets(state, FIRST_IRON_TERMINAL_GOALS, refresh=False).items()
            if (remaining := self._env_cooldown_remaining(error)) is not None and remaining > 0
        ]
        return min(cooling, key=lambda entry: entry[1], default=None)

    def _first_iron_owns_idle(self, state: State, cooldown: Optional[float]) -> bool:
        """choose() attaches the first-iron deadline to wake-less idles; keep that signal exact."""
        return (cooldown is None and self._first_iron_phase(state)
                and self._first_iron_cooldown(state) is not None)

    def first_iron_rush(self, state: State) -> bool:
        if not self._first_iron_phase(state):
            return False
        if self._first_iron_cooldown(state) is None:
            return True
        # A terminal timer can mask the whole chain in the ledger. Check actual runnable
        # opening work, not just whether a goal or a skill class remains listed.
        for step in self._rank(state, opportunity_reasons=[], probe_first_iron=True):
            goal = step.step_goal
            if self._opening_kit_step(goal.id, state) is not None:
                return True
            ready = all(check_item_expr(state, expr) for expr in goal.prereq_items)
            if not ready and self._chest_prerequisite(state, goal.prereq_items) is not None:
                return True
            if ready and self._diagnose_goal_skill(goal, goal.args_dict, state)[0] is not None:
                return True
            if (not ready or goal.gather_when_blocked) and any(
                self._diagnose_supply(goal, expr, name, args, state)[0] is not None
                for expr, name, args in self._goal_supplies(goal, state)
            ):
                return True
        return False

    def first_iron_exclusions(self, state: State) -> set[str]:
        if not self.first_iron_rush(state):
            return set()
        deferred = {gid for gid in self.ledger_map.keys() - FIRST_IRON_GOALS if not end_goal_bypasses_iron(gid, state)}
        if first_iron_can_sleep(state):
            deferred.discard("sleep_in_bed")
        if self._first_armor_pending(state):
            deferred.discard("obtain_armor")
        if portal_frame_supplied(state):
            deferred.discard("enter_the_nether")  # A looted frame and igniter do not require a first pick.
        if "summon_iron_golem" in deferred and golem_opportunity_ready(state):
            deferred.remove("summon_iron_golem")
            card_hit("C-1390", "铁傀儡物资齐备且站位安全，不等首把铁镐")
        return deferred

    def _has_first_iron(self, state: State) -> bool:
        return is_goal_achieved(GOAL_MAP["smelt_iron"], state, self.completed_advancements)

    def _portal_stock_pending(self, state: State) -> bool:
        portal = self.ledger_map.get("enter_the_nether")
        pending = (
            portal is not None and state.world_scope()[0] == "overworld"
            and portal.id not in self._abandoned_goals and portal.id not in self._hub_suspensions
            and state.count("obsidian") < PORTAL_OBSIDIAN_COUNT
            and ((not self.target_goal or self._autonomous_target) and portal.stage in self.include_stages
                 or portal.id in normalize_goal_ids(self.target_goal))
            and not is_goal_achieved(portal, state, self.completed_advancements)
            and not memo_for(state).has_active_portal(dimension="overworld")
        )
        if pending and self._effective_portal_obsidian(state) >= PORTAL_OBSIDIAN_COUNT:
            card_hit("C-1635", "已放置门框计入备料，不扩大发现黑曜石的派工数量")
            return False
        return pending

    def _portal_step_cooling(self, goal: GoalSpec, state: State) -> bool:
        ready = all(check_item_expr(state, expr) for expr in goal.prereq_items)
        retry = False
        if ready:
            skill, _, remaining = self._diagnose_goal_skill(goal, goal.args_dict, state, probe=True)
            if skill is not None:
                return False
            retry = remaining is not None and 0 < remaining <= PORTAL_ARMOR_RETRY_S
        if not ready or goal.gather_when_blocked:
            for req, name, args in self._goal_supplies(goal, state):
                skill, _, remaining, _ = self._diagnose_supply(goal, req, name, args, state)
                if skill is not None:
                    return False
                retry |= remaining is not None and 0 < remaining <= PORTAL_ARMOR_RETRY_S
        return retry

    def _defer_local_full_diamond_armor(self, state: State) -> bool:
        if self._post_diamond_quota(state) is not None:
            return True  # Only the deterministic fallback may use surplus for optional armor.
        if (self._strategic_landmark_work and not self.target_goal
                and diamond_milestone_reached(state, self.completed_advancements)):
            card_hit("C-1082", "封口及就地直推不抢派全套钻甲，交给战略排序")
            return True
        if self.target_goal or state.world_scope()[0] != "overworld" or not obsidian_pick_ready(state):
            return False
        pending = tuple(goal for goal in self.active_goals if goal.id in PORTAL_CHAIN_GOALS
                        and goal.id not in self._hub_suspensions and goal.id not in self._abandoned_goals
                        and goal.id not in self._side_trip_holds
                        and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                        and not is_goal_achieved(goal, state, self.completed_advancements)
                        and not self.blocked_targets(state, goal.id, refresh=False))
        if not pending:
            return False
        if not is_night_shelter_window(state.st):
            return True
        # Don't displace productive covered mining at night for a blind source search.
        memo = memo_for(state)
        return (state.count("obsidian") >= memo.portal_obsidian_target()
                or memo.has_active_portal(dimension="overworld")
                or any(e.pos[1] < SURFACE_LAVA_MIN_Y and e.block == "lava" for e in memo.query("lava_source"))
                or bool(memo.query("obsidian"))
                or any(self._portal_step_cooling(goal.for_state(state, self.completed_advancements), state)
                       for goal in pending))

    def _priority_diamond_work(self, state: State) -> Optional[tuple[Skill, Optional[str]]]:
        if self._post_diamond_quota(state) is not None:
            return None  # Post-diamond work, including a pending obsidian trip, owns this slot.
        st = state.st
        night = is_night_shelter_window(st)
        if (st.get("on_ground") is not True
                or not safe_for_night_work(state, st, clear_dist=12.0, client=self.station_client if night else None,
                                           verify_isolation=night)
                or not diamond_push_ready(state, is_daytime(state))):
            return None
        for gid in (*DIAMOND_GEAR_PHASES, "mine_diamond"):
            goal = self.ledger_map.get(gid)
            if goal not in self.active_goals or is_goal_achieved(goal, state, self.completed_advancements):
                continue
            if (gid == "prep_diamond_pickaxe" and not self.target_goal
                    and earned_pick_target_redundant(
                        gid, state, self.completed_advancements, memo_for(state),
                    )):
                card_hit("C-1562", "已拿成就，跳过重造钻石镐")
                continue
            if gid == FULL_DIAMOND_ARMOR and self._defer_local_full_diamond_armor(state):
                card_hit("C-1077", "黑曜石或下界尚待推进，全套钻甲交还目标排序")
                break
            tactical = self.for_objective(gid)
            skill, _ = tactical.expand_objective_skill(state)
            if skill is not None and skill.name in ("mine_diamond", "craft_diamond_gear") and not skill.is_cooling(state):
                return skill, tactical._last_selected_goal_id
            # If the current phase is blocked, let unrelated work proceed, not a later diamond phase.
            break
        return None

    def _sealed_diamond_quota(self, state: State, count: int) -> int:
        if (count > 3 and not state.inventory_dirty
                and (not self.target_goal or self._autonomous_target or self.target_goal == "prep_diamond_pickaxe")
                and "minecraft:story/shiny_gear" in self.completed_advancements and not diamond_pick_available(state)
                and diamond_pick_rebuild_needed(state, self.completed_advancements, memo_for(state))):
            return 3
        return count

    def _choose_diamond_resume(self, state: State, *, sealed: bool = False) -> Optional[PlanDecision]:
        if state.in_safe_mode or return_pending(state) or (state.safety_intent and not sealed):
            return None
        night_count = pending_night_diamond(state) if sealed else None
        count = night_count if night_count is not None else pending_diamond_retry(state)
        resumed_count = count
        if sealed and count is not None:
            count = self._sealed_diamond_quota(state, count)
        if count is None or state.count("diamond") >= count:
            return None
        if sealed:
            mine = MineDiamond(count=count)
            mine.covered_mining = mine.start_from_shelter = True
            mine = self._ready_restricted_work(mine, state)
        else:
            mine = self._try_make(MineDiamond.name, {"count": count}, state)
        if mine is not None:
            if count != resumed_count:
                card_hit("C-1584", "恢复旧井封口采钻，以三颗钻石镐配额接替原配额")
            self._last_selected_goal_id = MineDiamond.name
            if night_count is not None:
                card_hit("C-1343", "并入 C-1275：确认已在旧井封口内，按原配额继续采钻")
            else:
                card_hit("C-1343", "原 C-1330：危险解除后先恢复原采钻行程")
            return PlanDecision(mine, "rule", "恢复已记录的钻石井作业", goal_work_for=MineDiamond.name)

    def _dispatch_diamond_work(self, phase: tuple[Skill, Optional[str]], *, sealed: bool = False) -> PlanDecision:
        skill, self._last_selected_goal_id = phase
        site = "封口避难所" if sealed else "夜间已知矿道"
        card_hit("C-475", f"{site}派发钻石阶段 {skill.name} {skill.args}")
        return PlanDecision(skill, "rule", f"在{site}推进当前钻石阶段", goal_work_for=self._last_selected_goal_id)

    def _enchant_before_pick_upgrade(self, state: State) -> bool:
        if (self.ledger_map.get("enchant_item") not in self.active_goals
                or not enchant_inputs_ready(state, state.st)):
            return False
        skill, _ = self.for_objective("enchant_item").expand_objective_skill(state)
        return skill is not None and skill.name == "enchant_item"

    def _first_armor_pending(self, state: State) -> bool:
        goal = self.ledger_map.get("obtain_armor")
        return (goal in self.active_goals and goal.id not in self._abandoned_goals
                and goal.id not in self._hub_suspensions
                and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                and not diamond_milestone_reached(state, self.completed_advancements)
                and opening_iron_armor(state, self.completed_advancements) is not None
                and not self._block_for_goal(goal.for_state(state), state))


    def _choose_ready_score_craft(
        self, state: State, *, local_table: bool, night_mining: bool = False, diamond: Optional[Skill] = None,
        restore_pick: bool = False, armor_only: bool = False,
    ) -> Optional[PlanDecision]:
        """先补急用镐，首件铁甲有料即做，后续装备按原配额推进。"""
        if restore_pick:
            tactical = self.for_objective("iron_tools")
            skill, reason = tactical.expand_objective_skill(state)
            if skill is not None:
                self._last_selected_goal_id = tactical._last_selected_goal_id
                card_hit("C-688", f"生存检查后优先派发补镐步骤 {skill.name}")
                return self._goal_decision(skill, reason, for_goal_id=tactical._last_expand_supply_goal_id)
        upgrade = next_core_gear_upgrade(state, self.completed_advancements, first_armor=self._first_armor_pending(state))
        if upgrade is not None and upgrade[3] == FULL_DIAMOND_ARMOR and self._defer_local_full_diamond_armor(state):
            card_hit("C-1077", "暂停就地合成零分全套钻甲，先走黑曜石与下界门")
            upgrade = None
        armor_upgrade = is_protection_upgrade(upgrade)
        has_worktable = local_table or night_mining or (
            upgrade is not None and upgrade[1].get("item") == "bucket"
            and can_afford_gear(state, "crafting_table")
        )
        if (armor_only and not armor_upgrade) or (not has_worktable and not armor_upgrade):
            upgrade = None
        pick_first = iron_pick_replacement_urgent(state)
        if upgrade is not None and upgrade[3] == "obtain_armor" and not iron_pick_count(state):
            pick_first = False  # The scoring gear choice already checked the pick budget.
        if not armor_only and pick_first and (pick := self._choose_funded_iron_pick(state, local_table, night_mining)) is not None:
            return pick
        if upgrade is not None and upgrade[3] != "obtain_armor" and self.first_iron_rush(state):
            card_hit("C-372", "首镐前推迟非铁镐装备升级")
            return None if pick_first or armor_only else self._choose_funded_iron_pick(state, local_table, night_mining)
        if (not armor_upgrade and diamond is not None and upgrade is not None
                and (upgrade[0], upgrade[1]) != (diamond.name, diamond.args)
                and upgrade[1].get("item") not in EARLY_IRON_GEAR):
            card_hit("C-475", f"钻石阶段可推进，暂不合成 {upgrade[1]['item']}")
            upgrade = None
        if (upgrade is not None and upgrade[3] == "prep_diamond_pickaxe" and not pick_first
                and self._enchant_before_pick_upgrade(state)):
            card_hit("C-1195", "附魔可立即派发，零分钻镐升级交还目标排序")
            upgrade = None
        if upgrade is not None:
            candidates = (upgrade,)
            if armor_upgrade and upgrade[0] == "craft_diamond_gear":
                if fallback := iron_armor_upgrade(state, earned=iron_armor_earned(state, self.completed_advancements)):
                    candidates += (fallback,)
            for name, args, reason, gid in candidates:
                if not has_worktable and not (
                    state.count(args["item"]) or can_afford_gear(state, "crafting_table")
                ):
                    continue
                if (skill := self._try_make(name, args, state)) is not None:
                    card_hit("C-397", f"材料已齐，派发核心装备 {args['item']}")
                    if gid == "obtain_armor" and not iron_pick_count(state):
                        card_hit("C-1343", f"原 C-1298：首镐前用现有铁料合成 {args['item']}")
                    if armor_upgrade and name == "craft_diamond_gear" and (
                        gid is None or (diamond is not None and diamond.name == "mine_diamond")
                    ):
                        card_hit("C-971", "优先派发钻石靴，先于下矿或回补已拿过的进度")
                    self._last_selected_goal_id = gid if gid in self.ledger_map else None
                    if armor_upgrade and is_night_shelter_window(state.st) and _armor_points_of(state) < 6:
                        card_hit("C-971", f"夜间低于六点护甲，先穿 {args['item']} 再出发")
                    return self._goal_decision(skill, reason)
        return None if pick_first or armor_only else self._choose_funded_iron_pick(state, local_table, night_mining)

    def _choose_funded_iron_pick(self, state: State, local_table: bool, night_mining: bool) -> Optional[PlanDecision]:
        restock = iron_pick_restock(state, self.completed_advancements)
        if night_mining:
            if (wood := self._choose_iron_pick_wood(state, state.snapshot())) is not None:
                return PlanDecision(wood, "rule", "夜间挖矿前先短程补木制作铁镐")
            if state.count("iron_ingot") >= IRON_PICK_INGOTS and (restock or not iron_pick_count(state)):
                gear = self._try_make(
                    "craft_gear" if restock else "craft_iron_gear", {"item": "iron_pickaxe"}, state,
                )
                if gear is not None:
                    if restock:
                        card_hit("C-328", "夜间派发铁镐补货，补回第一把或制作备用第二把")
                    return PlanDecision(gear, "rule", "夜间下矿前先用现有铁锭合成铁镐")
            return None

        gid = "iron_tools"
        goal = self.ledger_map.get(gid)
        if goal is None or goal.stage not in self.include_stages:
            return None
        if restock:
            if (skill := self._try_make("craft_gear", {"item": "iron_pickaxe"}, state)) is not None:
                card_hit("C-328", "派发铁镐补货，补回第一把或制作备用第二把")
                self._last_selected_goal_id = None
                return PlanDecision(skill, "rule", "用现有铁料补造铁镐")
            return None
        if (not local_table or gid in self._abandoned_goals or gid in self._hub_suspensions
                or is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
                or is_prereq_satisfied(goal, state, self.completed_advancements)):
            return None
        if any(
            (parent := self.ledger_map.get(pid)) is not None
            and not is_prereq_satisfied(parent, state, self.completed_advancements)
            for pid in goal.prereq_goals
        ):
            return None
        if stored := self._chest_prerequisite(state, goal.prereq_items):
            self._last_selected_goal_id = gid
            return self._goal_decision(stored, "从附近箱子补齐铁镐所需物资")
        if (skill := self._try_make(goal.skill, goal.args_dict, state)) is not None:
            self._last_selected_goal_id = gid
            return PlanDecision(skill, "rule", f"就地合成，推进目标 {gid}（{goal.title}）", goal_work_for=gid)
        return None

    def choose_proactive_survival(
        self, state: State, *, shelter_fallback: Optional[list[PlanDecision]] = None, prefer_side_work: bool = False,
    ) -> Optional[PlanDecision]:
        postponed: list[PlanDecision] = []
        choice = (self._choose_proactive_survival(state, postponed, prefer_side_work=True)
                  if prefer_side_work else self._choose_proactive_survival(state, postponed))
        if not postponed:
            return choice
        shelter = postponed[0]
        if choice is not None:
            return record_shelter_yield(choice)
        if shelter_fallback is not None:
            shelter_fallback.append(shelter)
            return None
        choice = self._gate_surface_dispatch(
            state, self._choose_goal_or_fallback(state, None, shelter_fallback=shelter),
        )
        return record_shelter_yield(choice)

    def _nether_portal_sticky(self, state: State) -> bool:
        """C-1553: a carried frame plus igniter outranks routine supply top-ups."""
        return (not self.target_goal
                and str(state.st.get("dimension") or "overworld").endswith("overworld")
                and portal_frame_supplied(state)
                and "minecraft:story/enter_the_nether" not in self.completed_advancements)

    def _active_portal_night_crossing_ready(self, state: State) -> bool:
        st = state.st
        return (
            state.world_scope()[0] == "overworld"
            and memo_for(state).has_active_portal(dimension="overworld")
            and not state.in_safe_mode
            and not getattr(state, "safety_intent", None)
            and state.hp >= 14.0 and float(st.get("food", 20.0)) >= 6.0
            and not _is_urgent_escape_hazard(state)
            and (first_touch_entry_ready(state) or nether_preflight_ready(state))
            and self._try_make("build_and_enter_portal", {}, state) is not None
        )

    def _choose_proactive_survival(
        self, state: State, postponed: list[PlanDecision], *, prefer_side_work: bool = False,
    ) -> Optional[PlanDecision]:
        """Sprint 1.4 主动生存策略层（营地存取、受控捡尸、食物底仓、夜宿跳过、铁盾补齐）。"""
        if not self.target_goal and (bunker := self._choose_nether_landing_bunker(state)) is not None:
            return bunker

        st = state.snapshot()
        shelter = shelter_at_stance(state, st)
        if ((is_mine_night_window(st) or is_night_shelter_window(st))
                and (shelter is None or not (
                    shelter.get("opening") or shelter.get("pending_cut") or shelter.get("hunt_window")
                    or shelter_hazard(state, st) or should_open_shelter(state, st)
                ))
                and self._active_portal_night_crossing_ready(state)):
            card_hit("C-1634", "已有活动门，跳过夜间睡眠和避难优先级，交还常规调度")
            return None
        if shelter is not None:
            if prefer_side_work and shelter.get("kind") == MINE_SHELTER:
                return None
            return self._choose_shelter_work(state, st, shelter)
        night = is_night_shelter_window(st)
        if not night:
            self._night_wood_attempted = False
        night_safe = night and safe_for_night_work(state, st, clear_dist=12.0)
        iron_rush = self.first_iron_rush(state)
        if not self.target_goal and not state.in_safe_mode:
            underground = is_underground(state)
            if not underground and night and not night_safe:
                if (sleep := choose_sleep_priority(self, state, st, first_iron=iron_rush)) is not None:
                    return sleep
            if ((not underground or has_usable_pick(state) or can_make_local_pick(state))
                    and not _is_urgent_escape_hazard(state)
                    and (hunt := choose_open_hunt_priority(
                        self, state, st, max_distance=10 if underground or iron_rush else SOLO_HUNT_DISTANCE,
                    )) is not None):
                return hunt
        if night and not self.target_goal:
            if (craft := self._choose_night_mine_pick(state, st)) is not None:
                return craft
            if not night_safe:
                underground = is_underground(state)
                if (work := self._choose_night_idle_work(state, st, underground=underground)) is not None:
                    return work
                if not underground:
                    return self._choose_safety_escape(state) or self._choose_night_shelter_fallback(state, st)
        if (not state.in_safe_mode and st.get("on_ground") is not False
                and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire"))
                and mine_exit_pick_recovery_cooling(state)):
            scout = self._try_make("scout_island", {"radius": 32}, state)
            if scout is not None:
                card_hit("C-326", "补镐等待释放后，交给探路技能优先尝试安全返表")
                return PlanDecision(scout, "rule", "返表补镐暂缓，优先沿安全路线撤离")
        hp = float(st.get("health", 20))

        hostile = st.get("nearest_hostile") or {}
        hdist = 99.0
        if isinstance(hostile, Mapping) and hostile:
            try:
                raw_hdist = float(hostile.get("dist", 99.0))
                if math.isfinite(raw_hdist):
                    hdist = raw_hdist
            except (TypeError, ValueError):
                pass
        safe_10 = hdist >= 10.0
        safe_12 = hdist >= 12.0
        safe_gt_12 = hdist > 12.0

        wood_block = self.environment_block(GatherWood.goal)
        if (isinstance(wood_block, CanopyLogRouteBlocked) and wood_block.local_exit
                and not wood_block.local_exit_attempted and can_rework_canopy(state, st)):
            scout = self._try_make("scout_island", {"radius": 12}, state, ignore_cooldown=True,
                                   ignore_environment=True)
            if isinstance(scout, ScoutIsland):
                scout.goal = "survive:wood_canopy_exit"
                scout.wood_descent = wood_block
                card_hit("C-1344", "补木确认树叶围困或悬空，先派短降而非冶炼（C-1188）")
                return PlanDecision(scout, "rule", "补木受阻，先清叶短降", environment_recovery=True)

        lease_hp_ok = hp >= 10.0 or has_equipped_armor(state)
        # The shared readiness gate excludes leases in pickup backoff or already released.
        if safe_12 and lease_hp_ok and not state.in_safe_mode and has_ready_iron_lease(state):
            pickup = self._try_make("smelt_iron", {"collect_only": True}, state)
            if pickup is not None:
                return PlanDecision(pickup, "rule", "附近铁锭熔炉租约即将到期，优先回炉取铁")
        # Fixed objectives may resupply after death or top up the current diamond craft nearby.
        _camp_plan.observe_camp_advancements(state, self.completed_advancements)
        focused_diamonds = (
            self.target_goal in ("shiny_gear", "prep_diamond_pickaxe") and _camp_plan.needs_camp_diamonds(state)
        )
        if not self.target_goal or (
            (focused_diamonds or (
                state.death_epoch > 0
                and (not best_pickaxe(state)
                     or (not has_equipped_armor(state) and not any(state.count(s) for s in _camp_plan.SWORD_ORDER)))
            ))
            and withdraw_targets(state, max_eye_dist=24.0)
        ):
            wd = self._try_make("manage_camp_chest", {"mode": "withdraw"}, state)
            if wd is not None:
                self._last_selected_goal_id = None
                if focused_diamonds:
                    return PlanDecision(wd, "rule", "从附近营地金库补齐当前目标的钻石")
                if self.target_goal:
                    card_hit("C-432", "重生缺装且近处有可取补给，保留目标并优先取箱")
                return PlanDecision(wd, "rule", "重生/缺装回营地箱取装备")
        bail = ""
        if overworld_resupply_needed(state, st) or (bail := self._nether_bail_reason(state, st)):
            if (return_skill := self._try_make(ReturnToOverworld.name, {}, state)) is not None:
                card_hit("C-609", "下界缺补给且主世界营地有存货，先派发返门")
                if bail:
                    card_hit("C-1520", f"下界避险回门触发：{bail}")
                return PlanDecision(return_skill, "rule",
                                    f"下界避险回门：{bail}" if bail else "先经下界门返回主世界营地补给")
        if not state.in_safe_mode and state.world_scope()[0] == "overworld" and not is_underground(state):
            corpse_trip = nether_open.nether_corpse_decision(state, st=st)
            if corpse_trip is not None and corpse_trip["action"] == "recover":
                if best_pickaxe(state) or any(state.count(s) for s in _camp_plan.SWORD_ORDER):
                    if (trip := self._try_make("build_and_enter_portal", {}, state)) is not None:
                        # The Nether pickup planner reads this same ledger. Let portal
                        # skill failures, not a corpse cooldown, throttle repeated dispatch.
                        card_hit("C-1636", "地表已备剑或镐，优先过门且保留落地回收窗口")
                        return PlanDecision(trip, "rule", f"先过门回收下界尸体 #{corpse_trip['id']}")
                else:
                    card_hit("C-1636", "空手重生先补剑或镐，保留下界回收窗口")
        if (not night or night_safe) and isinstance(wood_block, CanopyLogRouteBlocked) and not wood_block.local_exit:
            scout = self._try_make("scout_island", {"radius": 12}, state)
            if isinstance(scout, ScoutIsland):
                scout.wood_descent = wood_block
                card_hit("C-209", "同冠两簇受阻，交给 ScoutIsland 安全短降")
                return PlanDecision(scout, "rule", "补木受阻，从旧树冠安全短降", environment_recovery=True)
        if not self.target_goal:
            if self._nether_portal_sticky(state):
                # C-1553: this exact refill used to consume the post-ascent tick while
                # ten obsidian + igniter were waiting; leave the tick to the portal.
                returned = surface_confirmation(state)
                if (returned is not None and self._surface_wood.last_refill != returned
                        and not state.inventory_dirty and total_logs(state) < 16
                        and is_daytime(state) is True and not is_night_shelter_window(st)
                        and st.get("on_ground") is True and safe_for_night_work(state, st, clear_dist=12)):
                    card_hit("C-1553", "门框与点火物已齐：原本返表补木的这一拍改留给建门")
            elif (wood := self._surface_wood.take(self, state)) is not None:
                return PlanDecision(wood, "rule", "返表后顺路补足原木库存")
        if (self.environment_block(_GATHER_FOOD_SPACE_SCOPE) is not None and not state.inventory_dirty
                and _camp_plan.empty_slot_count(state) == 0 and st.get("on_ground") is True
                and not is_underground(state) and not field_work_blocker(state, st) and hostile_clear(st, 12)):
            junk = self._try_make("drop_junk", {}, state)
            storage = PlanDecision(junk, "rule", "先就地清包再补粮") if junk else self._choose_inventory_storage(state)
            if storage is not None:
                card_hit("C-1343", "并入 C-1248：补粮因满包挂起，先安全就地腾格")
                return storage
        if (carried := choose_carried_food(self, state, st)) is not None:
            return carried
        if (meal := choose_day_food(self, state, st)) is not None:
            return meal
        # Inventory recovery is shared with focused objectives, which skip routine camp banking.
        # A focused iron run can load already-carried inputs, or prospect until its pickup gate.
        if (inventory_pressure(state) and not field_work_blocker(state, st)
                and (self.target_goal != "smelt_iron" or inventory_full_recent(state))):
            if (storage := self._choose_inventory_storage(state)) is not None:
                return storage
        # 聚焦时只推进当前链；有床且在激活目标内时，仍优先执行即时睡眠。
        if self.target_goal:
            if night_safe and _armor_points_of(state) < 6 and (armor := self._choose_ready_score_craft(
                state, local_table=False, night_mining=True, armor_only=True,
            )) is not None:
                return armor
            if (diamond := self._priority_diamond_work(state)) is not None:
                if is_night_pickaxe_window(st):
                    return (choose_bed_priority(self, state, st, collect_food_first=lease_hp_ok)
                            or self._dispatch_diamond_work(diamond))
                return None  # The focused daytime goal expands through the normal tactical path.
            return self._choose_copper_work(state, st)

        food = float(st.get("food", 20))
        defer_food = iron_rush and not first_iron_needs_food(food, hp)
        dim = str(st.get("dimension") or "overworld").removeprefix("minecraft:").strip().lower() or "overworld"
        day = is_daytime(state)
        memo = memo_for(state)

        if (bed_work := choose_bed_priority(
            self, state, st, collect_food_first=lease_hp_ok, first_iron=iron_rush,
        )) is not None:
            return bed_work
        rebuild = None if iron_rush else campaign_rebuild_goal(state, memo, self.completed_advancements, day)
        if (rebuild == "prep_diamond_pickaxe" and not diamond_pick_earned(self.completed_advancements, memo)
                and not iron_pick_replacement_urgent(state) and self._enchant_before_pick_upgrade(state)):
            card_hit("C-1195", "可立即附魔，首次钻镐不走装备重建直派")
            rebuild = None
        if (rebuild in self.ledger_map and self.ledger_map[rebuild] in self.active_goals
                and safe_12 and hp >= 12.0 and not state.in_safe_mode and not state.get_recent_hurt(max_age_s=2.0)
                and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire"))):
            tactical = self.for_objective(rebuild)
            skill, reason = tactical.expand_objective_skill(state, rebuild_goal=rebuild)
            if skill is not None:
                record_rebuild_dispatch(state, rebuild)
                self._last_selected_goal_id = tactical._last_selected_goal_id
                return self._goal_decision(skill, reason, for_goal_id=tactical._last_expand_supply_goal_id)
        diamond = None if prefer_side_work else self._priority_diamond_work(state)
        restore_pick = (
            (pick_goal := self.ledger_map.get("iron_tools")) is not None and pick_goal in self.active_goals
            and iron_pick_restore_needed(state, self.active_goals, self.completed_advancements, memo=memo)
        )

        if (safe_12 and hp >= 12.0 and not state.in_safe_mode and not state.inventory_dirty
                and (restore_pick or state.count("iron_ingot") >= 1 or state.count("diamond") >= 3)
                and not state.get_recent_hurt(max_age_s=2.0)
                and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire"))):
            local_table = state.count("crafting_table") >= 1
            if not local_table:
                try:
                    local_table = any(
                        eye_to_block_dist(st, pos) <= STATION_EYE_REACH
                        and not memo.is_blocked(pos, dimension=dim, category="station")
                        for pos in memo.stations("crafting_table", dimension=dim)
                    )
                except Replan:
                    pass  # 无有效玩家坐标时，不能确认是近场工作台。
            defer_spare = (
                not local_table and is_night_pickaxe_window(st) and iron_pick_status(state) == "ok"
                and (night_safe or safe_for_night_work(state, st, clear_dist=12.0))
            )
            if (choice := self._choose_ready_score_craft(
                state, local_table=local_table, diamond=diamond[0] if diamond else None,
                restore_pick=restore_pick and not defer_spare, armor_only=defer_spare,
            )) is not None:
                return choice

        if (choice := self._choose_copper_work(state, st)) is not None:
            if diamond is None:
                return choice
            card_hit("C-475", "钻石阶段可推进，跳过可派发的铜器作业")

        # 6.5 Tier 0 Cold-Start Auto Camp Setup (石镐 + 熔炉 + 造箱木料且营地尚无箱时自动建营)
        camp = memo.get_camp(dimension=dim)
        has_camp_chest = isinstance(camp, Mapping) and bool(camp.get("chest") or camp.get("chests"))
        has_furnace_ready = state.count("furnace") >= 1 or memo.has_station("furnace", dimension=dim)
        has_table_or_12 = (
            state.count("chest") >= 1
            or state.count("crafting_table") >= 1
            or (total_planks(state) + total_logs(state) * 4 >= 12)
        )
        if not has_table_or_12:
            # 只把近场缓存作为派发线索；技能仍须现场核验工作台及视线。
            try:
                has_table_or_12 = any(
                    eye_to_block_dist(st, pos) <= STATION_EYE_REACH
                    for pos in memo.stations("crafting_table", dimension=dim)
                )
            except Replan:
                pass  # 无有效玩家坐标时，缓存不能证明工作台在近场。
        cur_pos_y = None
        if isinstance(st.get("pos"), (list, tuple)) and len(st["pos"]) >= 2:
            try:
                cur_pos_y = float(st["pos"][1])
            except (TypeError, ValueError):
                cur_pos_y = None
        shaft = memo.get_mine_shaft(dimension=dim) if dim == "overworld" else None
        shaft_entry_y = None
        if isinstance(shaft, Mapping) and isinstance(shaft.get("entry"), (list, tuple)) and len(shaft["entry"]) >= 2:
            try:
                shaft_entry_y = float(shaft["entry"][1])
            except (TypeError, ValueError):
                shaft_entry_y = None
        near_surface_for_camp = cur_pos_y is None or (
            cur_pos_y >= 52.0 and (shaft_entry_y is None or cur_pos_y >= shaft_entry_y - 6.0)
        )
        if (
            dim == "overworld"
            and safe_12
            and near_surface_for_camp
            and not has_camp_chest
            and best_pickaxe(state) in STONE_OR_BETTER_PICKS
            and has_furnace_ready
            and _camp_plan.has_chest_or_materials(state)
            and has_table_or_12
        ):
            if iron_rush:
                card_hit("C-372", "首镐前推迟冷启动营地箱")
            elif (setup_sk := self._try_make("manage_camp_chest", {"mode": "setup"}, state)) is not None:
                return PlanDecision(setup_sk, "rule", "冷启动石镐与熔炉就绪，自动建出生点营地箱(Tier 0)")

        has_existing_or_held_bed = dim == "overworld" and has_existing_bed(state)

        # 6.6 白天优先炼铁；黄昏无床时可提前建，条件齐备的营地昼夜都只续建近完工原址。
        shelter_tier = int(camp.get("shelter_tier", 0)) if isinstance(camp, Mapping) else 0
        daytime_build = day is True and not night
        shelter_suspended = (daytime_build and dim == "overworld" and shelter_tier < 1
                             and self._day_shelter.suspended(state))
        yielding = daytime_build and self._day_shelter.active(state, self.completed_advancements)
        if (yielding and not shelter_suspended and dim == "overworld" and safe_12
                and near_surface_for_camp and shelter_tier < 1
                and near_complete_shelter_offer(state)):
            if iron_rush:
                card_hit("C-372", "首镐前推迟近完工 5x5 避难所续建")
            elif isinstance(
                resume := self._try_make(BuildSpawnShelter.name, {"mode": "tier1_shelter"}, state),
                BuildSpawnShelter,
            ):
                resume.near_complete_only = True
                card_hit("C-274", "施工让位期间仅派发可接近的近完工原址，不允许另选地基")
                return PlanDecision(resume, "rule", "原址避难所只差少量结构格，优先收口")
        if (
            dim == "overworld"
            and safe_12
            and near_surface_for_camp
            and shelter_tier < 1
            and not shelter_suspended
            and (
                (resume_ready := near_complete_shelter_ready(state))
                or (total_cobble(state) >= 48 and (
                    (night and (day is False or not has_existing_or_held_bed))
                    or "minecraft:story/smelt_iron" in self.completed_advancements
                    or state.count("iron_pickaxe") >= 1
                    or state.count("shield") >= 1
                ))
            )
        ):
            if iron_rush:
                card_hit("C-372", "首镐前推迟 5x5 避难所，保留夜间挖洞")
            else:
                resume_only = daytime_build and self._camp_shelter_resume_only(
                    state, camp, has_bed=has_existing_or_held_bed,
                )
                if resume_only and not resume_ready:
                    card_hit("C-881", "营地、床和防具齐备，白天跳过新建 5×5 避难所")
                    sh_sk = None
                else:
                    sh_sk = self._try_make("build_spawn_shelter", {"mode": "tier1_shelter"}, state)
                if daytime_build and isinstance(sh_sk, BuildSpawnShelter):
                    sh_sk.near_complete_only = resume_only
                    self._day_shelter.begin(sh_sk, state)
                    if yielding:
                        postponed.append(PlanDecision(sh_sk, "rule", "无其它可推进事项，继续建造出生点 Tier 1 避难所"))
                        sh_sk = None
                if sh_sk is not None:
                    return PlanDecision(sh_sk, "rule", "建造或续建出生点 5x5 圆石防爆避难所 (Tier 1)")

        # 7. Food Reserve Gate & Ready Food Lease Retrieval
        # 床料/剪毛仍由前面的备床分支派发；这里仅派补粮，已知食源由技能在近场搜空后处理。
        if safe_12 and lease_hp_ok and has_ready_food_lease(state):
            gf_lease = self._try_make("gather_food", {"target_restore": TWO_DAY_FOOD_RESTORE, "cook": True, "hunt": False}, state)
            if gf_lease is not None:
                return PlanDecision(gf_lease, "rule", "熟食熔炉租约已就绪，回炉取回熟肉防遗弃")
        if day is True and not night and safe_12:
            if (wheat := self._ready_restricted_work(GatherFood.for_wheat_revisit(), state)) is not None:
                return PlanDecision(wheat, "rule", "营地麦田已到复查时间，收成熟麦做面包")
        if dim == "overworld" and in_dusk_food_window(st):
            if (prep := choose_food_prep(self, state, st, dusk=True)) is not None:
                return prep
        if dim == "overworld" and day is True and not night and safe_12 and not is_underground(state):
            if (hay := self._try_make("gather_food", {"hay_only": True, "hunt": False, "cook": False}, state)) is not None:
                return PlanDecision(hay, "rule", "白天顺手收已观测的近场干草，不外出寻粮")
        trade_goal = self.ledger_map.get("trade")
        if (
            diamond is None and day is True and not night and safe_for_night_work(state, st, clear_dist=12)
            and trade_goal in self.active_goals and "trade" not in self._abandoned_goals
            and not (self._strategic_landmark_work and diamond_milestone_reached(state, self.completed_advancements))
            and not is_goal_achieved(trade_goal, state, self.completed_advancements, memo=memo)
            and not is_goal_stopped_out(trade_goal, self.ep_goal_fails, self.ep_goal_elapsed)
            and (village := village_lead(state, st, memo)) is not None
            and eye_to_block_dist(st, village) <= VILLAGE_HANDOFF
        ):
            if iron_rush:
                card_hit("C-372", "首镐前推迟近场交易")
            elif (village_trade := self._try_make(trade_goal.skill, trade_goal.args_dict, state)) is not None:
                self._last_selected_goal_id = trade_goal.id
                card_hit("C-258", "村庄已在近场，优先收割村内物资并交易")
                return self._goal_decision(village_trade, "兑现近场村庄物资、床位与交易机会")
        if day is True and not night and (prep := choose_food_prep(self, state, st, dusk=False, stable_only=True)) is not None:
            return prep
        has_sword = any(state.count(s) for s in _SURVIVAL_SWORDS)
        if (
            near_surface_for_camp and day is True and not night and safe_12
            and (_needs_surface_food(food, hp) or (
                diamond is None and self._has_first_iron(state)
                and (food <= 17.0 or (hp < 18.0 and food < 14.0)
                     or (has_sword and not (self._hub_suspensions and not self._rank(state))))
            ))
            and not self._food_search.region_search_blocked(state)
            and not daytime_food_shortage(state, st, force_wide=self._food_search.needs_wide_search(state))
            and not day_food_opportunistic(state, st)
            and (eff_restore := effective_food_restore(state)) < FOOD_RESERVE_LOW_WATER
        ):
            if defer_food:
                card_hit("C-372", "首镐前血食达标，不主动狩猎囤粮")
            elif not food_hunt_stance_ready(st):
                card_hit("C-357", "补粮底仓不足，但站位未干燥落地，跳过主动狩猎")
            else:
                gf = self._try_make("gather_food", {"target_restore": TWO_DAY_FOOD_RESTORE, "cook": True, "hunt": True}, state)
                if gf is not None:
                    reason = f"食物底仓不足(有效={eff_restore}<{FOOD_RESERVE_LOW_WATER})，白天补粮"
                    if eff_restore >= 14:  # Previously the proactive floor was 14.
                        card_hit("C-701", "白天将食物底仓提高至一天量")
                    return PlanDecision(gf, "rule", reason)
        if (
            (raw_meat_count(state) > 0 or state.count("kelp") > 0)
            and cooked_food_restore(state) < TWO_DAY_FOOD_RESTORE
            and best_fuel_for(state, 1, allow_lava_bucket=False) is not None
            and (has_furnace_ready or can_prepare_food_furnace(state, st))
            and safe_12
        ):
            if defer_food:
                card_hit("C-372", "首镐前血食达标，不主动烹食")
            elif (gf_cook := self._try_make("gather_food", {
                "target_restore": TWO_DAY_FOOD_RESTORE, "cook": True, "hunt": False,
            }, state)) is not None:
                if near_surface_for_camp or _needs_surface_food(food, hp) or not is_underground(state):
                    return PlanDecision(gf_cook, "rule", "有可用熔炉或就地造炉材料，仅烹煮食物(不狩猎)")
                card_hit("C-584", "井下血量与饱食充足，推迟仅烹煮，不为生肉返表")
        if (not self.target_goal and "gather_food" in self.registry
                and not day_food_opportunistic(state, st)
                and not self._food_search.region_search_blocked(state)
                and (stock := self._ready_restricted_work(GatherFood.for_surface_stock(), state)) is not None):
            card_hit("C-1343", "原 C-1316：白天用可确认食源补足十份熟食")
            return PlanDecision(stock, "rule", "补齐十份随身熟食")

        if (craft := self._choose_night_pickaxe(state, st)) is not None:
            return craft

        # 8.2 无床夜间：先补开局工具，已有石镐再走地下采矿线。
        mine_window = is_night_pickaxe_window(st)
        late_dusk_surface = (mine_window and not night and st["time_of_day"] % 24000 >= 12000
                             and _exposed_mine_stance(state))
        dusk_mining = None
        if not mine_window:
            self._night_diamond_wait_until = None
        if best_pickaxe(state) not in STONE_OR_BETTER_PICKS:
            if night_safe and (starter := self._choose_night_starter(
                    state, allow_wood=near_surface_for_camp, st=st)) is not None:
                return starter
        elif mine_window and (night_safe or safe_for_night_work(state, st, clear_dist=12.0)):
            if night and diamond is None and _exposed_mine_stance(state):
                card_hit("C-843", "夜间露天跳过采矿优先分支，交给地表避险")
            elif not (prefer_side_work and is_underground(state, recorded_only=True)) and (
                mining := self._choose_night_mining_skill(state, diamond=diamond)
            ) is not None:
                if not (late_dusk_surface and mining.skill is not None
                        and mining.skill.name in (MineStone.name, SmeltIron.name)):
                    return mining
                dusk_mining = mining

        # 8.5 无掩护不能开新阶梯；即使已经有防卫装备，也先去避险。
        if night:
            reason = _night_shelter_reason(state)
            if (reason is None and night_safe and best_pickaxe(state) in STONE_OR_BETTER_PICKS
                    and _exposed_mine_stance(state)):
                reason = "夜间露天开矿前先避险"
                card_hit("C-826", "夜间有防卫装备仍先避险，不以盾甲替代掩护")
            if reason is not None:
                return self._night_surface_guard(state, st, reason)

        # 9. 背包无紧急压力时继续沿用营地存仓和重启包配额。
        if safe_12:
            if not iron_rush and restart_deposit_site(state, reservations=self.reservations) is not None:
                if (dep := self._try_make("manage_camp_chest", {"mode": "deposit_restart"}, state)) is not None:
                    return PlanDecision(dep, "rule", "白天经过可开营地箱，存一份开荒重启包")
            pressured = inventory_pressure(state)
            if (
                has_camp_chest
                and _camp_plan.has_surplus_for_deposit(state, reservations=self.reservations)
            ):
                if iron_rush and not pressured:
                    card_hit("C-372", "背包有余量，首镐前推迟存仓")
                elif (dep := self._try_make("manage_camp_chest", {"mode": "deposit"}, state)) is not None:
                    return PlanDecision(dep, "rule", "已确认营地箱可顺路接触，存放随身富余物资")
            if pressured and field_work_blocker(state, st):
                if (storage := self._choose_inventory_storage(state)) is not None:
                    return storage

        # Give camp deposits and a dry mine refuge priority over ordinary exposed mining.
        if (late_dusk_surface and nearby_spawn_refuge(state, st) is None
                and (entry := self._choose_dusk_mine_entry(state)) is not None):
            card_hit("C-986", "黄昏末段补给和存仓让行后才派发下井")
            return entry
        if dusk_mining is not None:
            return dusk_mining

        if (wood := self._choose_iron_pick_wood(state, st)) is not None:
            return PlanDecision(wood, "rule", "铁锭已够铁镐，先补木料制作木棍")

        # 10. 盾牌只用桶和紧急补镐之外的库存。
        if (
            state.count("shield") < 1
            and state.count("iron_ingot") >= _IRON_RESERVE_COSTS["shield"]
            and total_planks(state) + total_logs(state) * 4 >= 6
            and safe_12
            and (hp < _LOW_HP_SHIELD_THRESHOLD or not has_active_iron_lease(state))
        ):
            if iron_rush and hp >= _LOW_HP_SHIELD_THRESHOLD:
                card_hit("C-372", "首镐前推迟非紧急补盾")
            elif (sh := self._try_make("craft_iron_gear", {"item": "shield"}, state)) is not None:
                return PlanDecision(sh, "rule", "铁器底座补齐盾牌防身")

        if (loot := self._try_make("loot_structure", {}, state)) is not None:
            self._last_selected_goal_id = None
            card_hit("C-305", "安全地表顺路派发未搜刮的近场结构")
            return PlanDecision(loot, "rule", "顺路搜刮村庄或废弃传送门")

        far_village = not prefer_side_work and self._far_village_to_trade(state, st, memo)
        # 11. 周期勘探沿用同一调度优先级；铁后优先远征，其他情况仍可近场体检。
        if (
            not prefer_side_work and self.recon_interval_s > 0.0
            and dim == "overworld"
            and day is True
            and safe_gt_12
            and hp >= 16.0
            and inventory_food_restore(state) >= 14
            and has_sword
            and (has_equipped_armor(state) or state.count("shield") >= 1)
            and not state.in_safe_mode
        ):
            now_recon = float(self._clock())
            recon_due = (
                (now_recon - self._recon_started_at) >= self.recon_initial_delay_s
                if self._last_recon_at is None
                else (now_recon - self._last_recon_at) >= self.recon_interval_s
            )
            if iron_rush and (recon_due or far_village):
                card_hit("C-372", "首镐前推迟周期性岛屿勘探")
                return None
            if recon_due or far_village:
                pending_lm = count_pending_landmark_goals(
                    self.active_goals, state, self.completed_advancements, memo
                )
                if far_village or pending_lm > 0:
                    args = {"destination": "village"} if far_village else {}
                    expedition = self._try_make(OverworldExpedition.name, args, state)
                    if expedition is not None:
                        if not is_underground(state):
                            self._last_recon_at = now_recon
                        else:
                            card_hit("C-1161", "周期远征改为先返表，不消耗本次勘探机会")
                        card_hit("C-258", "周期勘探派发铁后主世界定向远征")
                        return PlanDecision(expedition, "rule", "周期性主世界远征，解锁群系与结构目标")
                if recon_due and pending_lm > 0 and not memo.is_island_survey_exhausted(dimension=dim):
                    survey_args: dict[str, Any] = {"sectors": 2, "radius": 48}
                    survey_cls = self.registry.get("survey_island")
                    if survey_cls is not None and "dimension" in getattr(survey_cls, "params", {}):
                        survey_args["dimension"] = dim
                    recon_sk = self._try_make("survey_island", survey_args, state)
                    if recon_sk is not None:
                        if not is_underground(state):
                            self._last_recon_at = now_recon
                        return PlanDecision(
                            recon_sk,
                            "rule",
                            f"周期性群系与结构外扩勘探（待解锁地标目标={pending_lm}项）",
                        )

        return None

    def _far_village_to_trade(self, state: State, st: Mapping[str, Any], memo) -> bool:
        goal = self.ledger_map.get("trade")
        return (
            goal in self.active_goals and "trade" not in self._abandoned_goals
            and not is_goal_achieved(goal, state, self.completed_advancements, memo=memo)
            and not is_goal_stopped_out(goal, self.ep_goal_fails, self.ep_goal_elapsed)
            and (village := village_lead(state, st, memo)) is not None
            and eye_to_block_dist(st, village) > VILLAGE_HANDOFF
        )

    def _choose_proactive_dispatch(
        self, state: State, *, shelter_fallback: Optional[list[PlanDecision]] = None, prefer_side_work: bool = False,
    ) -> Optional[PlanDecision]:
        choice = (self.choose_proactive_survival(state, shelter_fallback=shelter_fallback, prefer_side_work=True)
                  if prefer_side_work else self.choose_proactive_survival(state, shelter_fallback=shelter_fallback))
        if choice is None:
            return None
        gated = self._gate_surface_dispatch(state, choice)
        # A deferred exit must not let a proactive surface proposal mask local objectives.
        if (gated is not choice and gated.skill is None and not gated.brake_safety_return
                and (gated.env_stalled or (gated.idle_wake_on == MINE_RETURN_WAKE
                     and self._surface_dispatch_deferred(state)))):
            return None
        return gated

    def choose_survival_or_safe_mode(self, state: State) -> Optional[PlanDecision]:
        return (self.choose_urgent_survival_or_safe_mode(state) or self._required_surface_return(state)
                or self._choose_diamond_resume(state, sealed=state.is_in_sealed_shelter())
                or self._choose_brake_response(state) or self._choose_proactive_dispatch(state))

    def choose_for_objective(self, state: State, *, side_trip: bool = False) -> PlanDecision:
        """战术层入口：先处理生存补给与 `safe_mode`，再针对 `target_goal` 展开下一技能。"""
        self._last_selected_goal_id = None
        self.refresh_environment_blocks(state)
        urgent = (self.choose_urgent_survival_or_safe_mode(state, defer_mine_work=True)
                  or self._required_surface_return(state)
                  or self._choose_diamond_resume(state, sealed=state.is_in_sealed_shelter())
                  or self._choose_brake_response(state)
                  or self._choose_proactive_dispatch(state, prefer_side_work=True)) if side_trip else (
                      self.choose_survival_or_safe_mode(state)
                  )
        if urgent is not None:
            return replace(urgent, objective_deferred=True) if urgent.skill is None else urgent
        inst, reason = self.expand_objective_skill(state)
        if inst is not None:
            if side_trip and self._last_selected_goal_id and (shelter := shelter_at_stance(state, state.st)) is not None:
                step = self.ledger_map[self._last_selected_goal_id]
                if not underground_side_work(self.ledger_map[self.target_goal], step, state, state.st, memo_for(state)):
                    self._last_selected_goal_id = None
                    return replace(self._choose_shelter_work(state, state.st, shelter), objective_deferred=True)
                card_hit("C-1082", f"封口矿道工作位派发地下支线步骤 {step.id}")
            if inst.name == ReturnToOverworld.name:
                card_hit("C-609", "主世界战役目标先执行返门，保留原目标")
            if (inst.name == "mine_diamond"
                    or (inst.name == "smelt_iron" and not inst.args.get("collect_only")
                        and not SmeltIron.has_furnace_work(state))):
                if (bed_work := choose_spawn_bed_priority(self, state)) is not None:
                    return bed_work
            return self._gate_surface_dispatch(
                state, self._goal_decision(inst, reason, for_goal_id=self._last_expand_supply_goal_id),
            )
        # 繁殖的技能门控先于地表派发，夜间矿道仍保留既有的目标挂起语义。
        if (self.target_goal == "breed_an_animal" and is_underground(state)
                and (wait := self._night_mine_surface_wait(
                    state, "breed_animal", food_return=self._mine_food_return_needed(state, state.st),
                )) is not None):
            card_hit("C-938", "繁殖门控先于派发，夜间安全矿道仍保留目标至天亮")
            return wait
        if (wait := _wait_for_mine_retry(state, self._last_expand_mine_retry)) is not None:
            return wait
        if (wait := self._focused_lava_chain_dawn_wait(state)) is not None:
            return wait
        if is_underground(state) and self.blocked_targets(state, self.target_goal, refresh=False):
            return self._choose_surface_return(state, "聚焦目标挂起，地下不能外迁探索")
        gid, remaining = self._last_expand_cooldown or (None, None)
        portal_wait = (
            self._autonomous_target and self.target_goal in PORTAL_CHAIN_GOALS and gid in PORTAL_CHAIN_GOALS
            and remaining is not None and 0 < remaining <= PORTAL_ARMOR_RETRY_S
            and state.world_scope()[0] == "overworld" and obsidian_pick_ready(state)
        )
        if portal_wait:
            card_hit("C-1077", "下界链短冷却，保留正在推进的战略目标和预算")
        return PlanDecision(
            None,
            "idle",
            reason,
            cooldown_blocked=remaining is not None,
            blocked_goal_id=gid,
            cooldown_remaining_s=remaining,
            objective_deferred=portal_wait,
        )

    def for_objective(self, goal_id: str) -> RulePlanner:
        """战术规划器与战略层共享台账和物资预留，但分别记录所选技能。"""
        tactical = RulePlanner(
            self.registry, ledger=self.ledger, include_stages=self.include_stages,
            target_goal=goal_id, telemetry=self.telemetry, min_verified=self.min_verified,
            reservations=self.reservations, hub_cooldown_s=self.hub_cooldown_s,
            hub_wake_dist=self.hub_wake_dist, hub_max_restarts=self.hub_max_restarts, clock=self._clock,
            gate_first_iron=self._gate_first_iron,
            read_block=self._read_block,
            station_client=self.station_client,
        )
        # Tactical target_goal narrows the ledger; it is not necessarily an explicit focus.
        tactical._autonomous_target = self._autonomous_target or not self.target_goal
        tactical._campaign_copper_targets = self.copper_target_goals
        tactical._night_work_goals = self._night_work_goals
        tactical._allow_diamond_prereqs = self._allow_diamond_prereqs
        tactical._first_iron_obtained = self._first_iron_obtained
        tactical._sleep_wait = self._sleep_wait
        tactical._floating_surface = self._floating_surface
        tactical._food_search = self._food_search
        tactical.hub_goal_ids = self.hub_goal_ids
        tactical.completed_advancements = self.completed_advancements
        tactical.ep_goal_fails, tactical.ep_goal_elapsed = self.ep_goal_fails, self.ep_goal_elapsed
        tactical._side_stopped_meta = self._side_stopped_meta
        tactical._environment_blocks = self._environment_blocks
        tactical._night_furnace_failures = self._night_furnace_failures
        tactical._abandoned_goals = self._abandoned_goals
        tactical._stopped_focus_goals = self._stopped_focus_goals
        tactical._side_trip_holds = self._side_trip_holds
        tactical.breakout = self.breakout
        tactical._hub_suspensions = self._hub_suspensions
        tactical._hub_restart_counts = self._hub_restart_counts
        tactical._on_goal_unavailable = self._on_goal_unavailable
        tactical._last_observed_pos = self._last_observed_pos
        tactical._recovery_cooldown_keys = self._recovery_cooldown_keys
        return tactical

    def first_expandable_step(
        self, state: State, *, exclude_goals: Collection[str] = (), required_goal: Optional[str] = None,
    ) -> Optional[GoalPlanStep]:
        seen_roots = set(exclude_goals)
        for step in self._rank(state):
            gid = step.root_goal.id
            if gid in seen_roots:
                continue
            if required_goal is not None and not any(goal.id == required_goal for goal in step.chain):
                continue
            seen_roots.add(gid)
            if self.for_objective(gid).expand_objective_skill(state)[0] is not None:
                return step
        return None

    def _rank(
        self, state: State, *, ignore_mainline_suspensions: bool = False,
        opportunity_reasons: Optional[list[tuple[str, str]]] = None,
        probe_first_iron: bool = False,
        rebuild_goal: Optional[str] = None,
    ) -> list[GoalPlanStep]:
        self._extract_pos(state)
        active_goals = self.active_goals
        if probe_first_iron:
            armor_ready = self._first_armor_pending(state)
            active_goals = tuple(g for g in active_goals
                                 if g.id in FIRST_IRON_GOALS or (armor_ready and g.id == "obtain_armor"))
        elif not state.inventory_dirty and state.count("bucket") and "lava_bucket" in normalize_goal_ids(self.target_goal):
            pruned = resolve_active_goals(active_goals, target_goal=self.target_goal, state=state)
            lava = self.ledger_map["lava_bucket"]
            if (not self._autonomous_target and len(pruned) < len(active_goals)
                    and not is_goal_achieved(lava, state, self.completed_advancements)):
                kept_ids = {g.id for g in pruned}
                if any(g.id in lava.prereq_goals and g.id not in kept_ids
                       and not is_prereq_satisfied(g, state, self.completed_advancements) for g in active_goals):
                    card_hit("C-1260", "定向取浆持空桶，裁掉尚未满足的炼铁或铁镐前置")
            active_goals = pruned
        elif ("obtain_armor" in normalize_goal_ids(self.target_goal) and "iron_tools" in self.ledger_map
              and iron_pick_lost(state, self.completed_advancements)):
            active_goals = resolve_active_goals(self.ledger, target_goal=f"{self.target_goal},iron_tools", state=state)
        elif self._gate_campaign_tiers and not self.target_goal:
            excluded = campaign_tier_exclusions(state, self.ledger_map, self.completed_advancements)
            if excluded:
                active_goals = tuple(g for g in active_goals if g.id not in excluded)
        strategic_landmarks = self._strategic_landmark_work and not self.target_goal and diamond_milestone_reached(
            state, self.completed_advancements,
        )
        held_hubs = set(self._hub_suspensions)
        if ignore_mainline_suspensions:
            held_hubs.difference_update(CORE_MAINLINE_GOALS)
        suspended = self._abandoned_goals | held_hubs | self._side_trip_holds.keys()
        if self.breakout is not None:
            suspended.update(self.breakout.held_goals(self._clock()))
        if self.target_goal and self._post_diamond_quota(state) is not None:
            suspended.add(FULL_DIAMOND_ARMOR)
        if self._environment_blocks:
            checked = {g.id for g in active_goals}
            checked.update(pid for g in active_goals if g.requires_landmarks for pid in g.prereq_goals)
            if self.target_goal and not self._autonomous_target:
                world = memo_for(state)
                for gid in normalize_goal_ids(self.target_goal):
                    if (goal := self.ledger_map.get(gid)) is not None and (
                        prep := focus_gear_prerequisite(goal, state, world, self.completed_advancements)
                    ) in self.ledger_map:
                        checked.discard(gid)  # The leaf hold does not block refitting at the current site.
            suspended.update(
                gid for gid in checked
                if (goal := self.ledger_map.get(gid)) is not None and self._block_for_goal(goal, state)
            )
        chain_available = None
        if opportunity_reasons is not None or strategic_landmarks:
            status, memo = state.snapshot(), memo_for(state)

            def chain_available(chain):
                root = chain[-1]
                if strategic_landmarks and root.score > 0 and root.requires_landmarks and root.id not in POST_IRON_CORE_GOALS:
                    return False  # The strategic menu owns these trips and their budgets.
                if opportunity_reasons is None:
                    return True
                if miss := chain_opportunity_reason(
                    chain, state, status, memo, completed_advs=self.completed_advancements,
                ):
                    card_hit("C-314", f"规则战术跳过 {miss[1]}")
                    opportunity_reasons.append(miss)
                    return False
                return True

        return rank_actionable_goals(
            state,
            active_goals,
            completed_advs=self.completed_advancements,
            target_goal=self.target_goal,
            ep_goal_fails=self.ep_goal_fails,
            ep_goal_elapsed=self.ep_goal_elapsed,
            telemetry=self.telemetry,
            suspended_goals=suspended,
            allow_diamond_prereqs=self._allow_diamond_prereqs,
            chain_available=chain_available,
            first_iron_only=not probe_first_iron and self.first_iron_rush(state),
            portal_step_cooling=(lambda goal: self._portal_step_cooling(goal, state)) if skill_base._COOLDOWN else None,
            focused_gear=not self._autonomous_target,
            armor_rebuild_goal=self.ledger_map.get(REINFORCE_IRON_ARMOR),
            rebuild_goal=rebuild_goal,
        )

    def current_goal_hint(self, state: State) -> str:
        """返回当前最高性价比目标步的一行指引与缺口诊断，供技能级模型选择使用。"""
        ranked = self._rank(state)
        if not ranked:
            return ""
        top = ranked[0]
        step_g = top.step_goal
        root_g = top.root_goal
        gap = diagnose_goal_gap(step_g, state, self.completed_advancements, self.ledger)
        if step_g.id != root_g.id:
            return (
                f"优先推进 {step_g.id}（{step_g.title}，服务于 {root_g.id} 链路 {top.path_score}分/预计{top.path_cost:.0f}s）"
                f" | {gap['summary']}"
            )
        return (
            f"优先推进 {step_g.id}（{step_g.title}，链路 {top.path_score}分/预计{top.path_cost:.0f}s）"
            f" | {gap['summary']}"
        )

    def record_goal_skill_start(self, decision: PlanDecision) -> None:
        """Record actual dispatch, not a candidate the strategy or safety gates can replace."""
        skill = decision.skill
        self._goal_env_work_for = None
        self._focused_relocation_start = None
        if skill is None:
            return
        if (decision.focused_env_relocation and decision.environment_recovery and skill.name in _OUTWARD_EXPLORATION
                and (state := self._observed_state) is not None
                and (origin := _environment_position(state.st)) is not None):
            self._focused_relocation_start = skill.name, state.world_scope(), origin
        if decision.goal_work_for is not None and skill.name not in _OUTWARD_EXPLORATION:
            self._goal_env_work_for = decision.goal_work_for
            self._goal_routine_explore_streak.pop(decision.goal_work_for, None)
            if decision.goal_work_for == "iron_tools":
                self._iron_pick_explore.reset()

    def record_skill_outcome(
        self,
        skill_name: str,
        *,
        ok: bool,
        elapsed_s: float = 0.0,
        completed_advs: Collection[str] = (),
        count_for_stop_loss: bool = True,
    ) -> Optional[str]:
        """同步服务端已达成进度，并将本轮技能耗时与失败次数记入对应目标以支持单轮止损。"""
        relocation, self._focused_relocation_start = self._focused_relocation_start, None
        work_goal, self._goal_env_work_for = self._goal_env_work_for, None
        if (state := self._observed_state) is not None:
            if relocation is not None and relocation[0] == skill_name:
                if (ok and state.world_scope() == relocation[1]
                        and (arrival := _environment_position(state.st)) is not None
                        and arrival[1:] != relocation[2][1:]):
                    self._focused_env_relocations += 1
                    if self._focused_env_relocations == _FOCUSED_ENV_RELOCATION_LIMIT:
                        card_hit("C-1385", "聚焦外迁累计八次成功水平位移，耗尽止损预算")
                else:
                    card_hit("C-1385", "聚焦外迁未成功完成水平位移，不扣跨区块预算")
            if ok and skill_name not in _OUTWARD_EXPLORATION and (goal_id := work_goal or self._last_selected_goal_id):
                self._goal_env_recovery_streak.pop((state.world_scope()[0], goal_id), None)
        if ok:
            reopen_shelter_after_canopy_descent(self, skill_name, NightShelter.goal)
        if completed_advs:
            self.completed_advancements.update(completed_advs)
        self._day_shelter.finish_attempt(skill_name, ok, elapsed_s, self.completed_advancements, self.active_goals)
        if ok and (goal := self.ledger_map.get(self._last_selected_goal_id)) is not None:
            self._day_shelter.confirm_goal(goal, skill_name, self.completed_advancements)
        self._finish_wood_stock_attempt(skill_name, ok=ok)
        if (selected := self._last_selected_goal_id) in SMALL_GOALS:
            if _goal_uses_skill(self.ledger_map[selected], skill_name):
                self._quick_env_fails.pop(selected, None)
        if not count_for_stop_loss:
            if skill_name == SmeltIron.name:
                card_hit("C-148", "探矿中断不计入目标整局停损")
            self._last_selected_goal_id = None
            return None

        # A dispatched ledger step (including its supply fallbacks) takes precedence
        # over another goal that happens to use the same skill.
        matched_goal = self.ledger_map.get(selected) if selected else None
        gid = selected if matched_goal is not None and _goal_uses_skill(matched_goal, skill_name) else None
        if (ok and gid in DEEP_DARK_GOALS and matched_goal.done_advancements
                and not any(adv in self.completed_advancements for adv in matched_goal.done_advancements)):
            ok = False  # The action receipt alone cannot prove a scoring detour succeeded.
        if (not ok and gid is not None and gid not in CORE_MAINLINE_GOALS and self._observed_state is not None
                and record_goal_env_failure(gid, self._observed_state)):
            self._last_selected_goal_id = None
            return gid  # The probe used its final retry, not a second independent stop-loss budget.

        if gid is None:
            for g in self.active_goals:
                if g.skill == skill_name and not is_goal_stopped_out(g, self.ep_goal_fails, self.ep_goal_elapsed):
                    if g.done_advancements and any(a in self.completed_advancements for a in g.done_advancements):
                        continue
                    gid = g.id
                    break

        if ok and gid is not None and skill_name not in (SurveyIsland.name, ScoutIsland.name):
            self._routine_explore.reset()

        if gid is not None:
            spec = self.ledger_map.get(gid)
            if elapsed_s > 0.0:
                previous_elapsed = self.ep_goal_elapsed.get(gid, 0.0)
                total_elapsed = previous_elapsed + float(elapsed_s)
                self.ep_goal_elapsed[gid] = total_elapsed
                budget = _C148_OLD_HARD_BUDGETS.get(gid)
                if budget is not None and previous_elapsed < budget <= total_elapsed and spec and not spec.stop_loss:
                    card_hit("C-148", f"{gid} 达到旧时间上限，保留主线重试")
            if not ok:
                self.ep_goal_fails[gid] = self.ep_goal_fails.get(gid, 0) + 1
                if self.ep_goal_fails[gid] == _C148_OLD_FAILURE_LIMITS.get(gid) and spec and not spec.max_fails_per_ep:
                    card_hit("C-148", f"{gid} 达到旧失败上限，保留主线重试")
                if spec is not None and is_goal_stopped_out(spec, self.ep_goal_fails):
                    if self.is_hub_goal(gid):
                        self.suspend_hub_goal(gid, state=self._observed_state, reason="max_fails")
                    else:
                        self.mark_goal_stopped_out(gid, self._observed_state)

        self._last_selected_goal_id = None
        return gid

    def copper_target_goals(self) -> tuple[str, ...]:
        targets = normalize_goal_ids(self.target_goal)
        if self._campaign_copper_targets is not None:
            targets += tuple(goal for goal in self._campaign_copper_targets() if goal not in targets)
        return targets

    def _copper_candidates(self, state: State, st: Mapping[str, Any]):
        candidates = copper_work_candidates(state, st, target_goals=self.copper_target_goals())
        for name, args in candidates:
            if self.first_iron_rush(state):
                card_hit("C-372", "首镐前推迟铜炉与铜器")
                return
            yield name, args

    def _choose_copper_work(self, state: State, st: Mapping[str, Any]) -> Optional[PlanDecision]:
        for name, args in self._copper_candidates(state, st):
            if (skill := self._try_make(name, args, state)) is not None:
                return PlanDecision(skill, "rule", "安全时补铜器或就地处理铜炉")
        return None

    def _select_shelter_work(
        self, state: State, st: Mapping[str, Any], info: dict, *, now: Optional[float] = None,
    ) -> Optional[tuple[Skill, Optional[str]]]:
        if (need := self._night_portal_obsidian_need(state)) is not None:
            obs = self._try_night_portal_obsidian(state, need)
            return (obs, "enter_the_nether") if obs is not None else None
        if info.get("kind") == MINE_SHELTER:
            choice = self._choose_night_mining_skill(state, covered=True, shelter=info)
            if choice is not None:
                return choice.skill, choice.goal_work_for
            return self._shelter_declutter(state, st, info)

        upgrade = next_core_gear_upgrade(state, self.completed_advancements, first_armor=self._first_armor_pending(state))
        protection = (upgrade[:2],) if is_protection_upgrade(upgrade) else ()
        diamond = None

        def diamond_candidates():
            nonlocal diamond
            diamond = self._priority_diamond_work(state)
            if diamond is not None:
                skill, _ = diamond
                if skill.name != "craft_diamond_gear" or not info.get("craft_worksite_blocked"):
                    yield skill.name, skill.args
                else:
                    diamond = None

        iron_rush = self.first_iron_rush(state)
        candidates = shelter_work_candidates(
            state, info, now=now, extra_work=diamond_candidates(), first_iron=iron_rush,
            protection_work=protection, armor_earned=iron_armor_earned(state, self.completed_advancements),
            defer_food=iron_rush and not first_iron_needs_food(float(st.get("food", 20)), state.hp),
            client=self.station_client,
        )
        for name, args in candidates:
            if diamond is not None and name == diamond[0].name:
                return diamond
            if (skill := self._try_make(name, args, state)) is not None:
                if name == "eat_food":
                    skill.shelter_only = True
                if name == CraftIronGear.name and args["item"] in ("flint_and_steel", "shears", "bucket", "fishing_rod", "compass"):
                    card_hit("C-1343", f"并入 C-1226：避难所齐料就地制作 {args['item']}")
                return skill, upgrade[3] if (name, args) in protection else None
        if (info.get("kind") in ("spawn_shelter", "surface_box")
                and is_night_shelter_window(st) and hostile_clear(st, 12.0)
                and not diamond_milestone_reached(state, self.completed_advancements)
                and (entry := NightMineEntry.remembered_diamond_entry(state, 4, from_shelter=True)) is not None
                and self._ready_restricted_work(entry, state) is not None):
            return entry, None
        if shelter_descent_ready(state, st, info, client=self.station_client):
            choice = self._choose_night_mining_skill(state, covered=True, shelter=info, diamond=diamond)
            if choice is not None and choice.skill is not None:
                return choice.skill, diamond[1] if diamond is not None and diamond[0] is choice.skill else None
        for name, args in self._copper_candidates(state, st):
            if (skill := self._try_make(name, args, state)) is not None:
                return skill, None
        if (NightShelterDescent._ready(state, st, info, client=self.station_client)
                and (descent := self._try_make(NightShelterDescent.name, {}, state)) is not None):
            return descent, None
        return self._shelter_declutter(state, st, info)

    def _shelter_declutter(self, state: State, st: Mapping[str, Any], info: dict) -> Optional[tuple[Skill, None]]:
        if (state.is_in_sealed_shelter() and not info.get("pending_cut")
                and inventory_pressure(state) and safe_for_night_work(state, st, clear_dist=12.0)
                and (junk := self._try_make("drop_junk", {}, state)) is not None):
            card_hit("C-1338", "封口内背包将满，保持站位就地清包")
            return junk, None

    def _shelter_work_ready(self, state: State, info: dict, now: float) -> Optional[str]:
        if self._environment_blocks:
            self.refresh_environment_blocks(state)
        if (info.get("kind") != BURY_MODE and not info.get("pending_cut") and not info.get("opening")
                and (not self.target_goal or "sleep_in_bed" in normalize_goal_ids(self.target_goal))
                and (sleep := choose_sleep_priority(
                    self, state, state.snapshot(), first_iron=self.first_iron_rush(state), sealed_stance=True,
                )) is not None):
            return sleep.skill.name
        if (not (info.get("opening") or info.get("pending_cut"))
                and (hunt := guarded_hunt_skill(self, state, state.snapshot())) is not None):
            return hunt.name
        work = self._select_shelter_work(state, state.snapshot(), info, now=now)
        if work is not None:
            return work[0].name
        return NightShelter.name if shallow_mine_exit_ready(state, state.st, info) else None

    def _choose_shelter_work(self, state: State, st: Mapping[str, Any], info: dict) -> PlanDecision:
        if not shelter_hazard(state, st) and stalled_cover_recovery_pending(state, st, info):
            if (wait := self._try_make(NightShelter.name, {}, state, ignore_cooldown=True,
                                       ignore_environment=True)) is not None:
                card_hit("C-1328", "残血受保护，留在已封四壁的避难盒内恢复")
                return PlanDecision(wait, "rule", "保留应急封口，原地恢复血量", safety_escape=True)
            return PlanDecision(None, "idle", "保留应急封口，等待恢复血量", safety_escape=True)
        opening = info.get("opening") or should_open_shelter(state, st)
        mine = info.get("kind") == MINE_SHELTER
        pending_cut = info.get("pending_cut")
        if info.get("hunt_window") and not shelter_hazard(state, st):
            if (repair := self._try_make(NightShelter.name, {}, state)) is not None:
                return PlanDecision(repair, "rule", "优先补封被抢占的战斗窗口")
            return PlanDecision(None, "idle", "战斗窗口尚未补封，暂缓其余洞内作业")
        if (info.get("kind") != BURY_MODE and not info.get("opening")
                and (not self.target_goal or "sleep_in_bed" in normalize_goal_ids(self.target_goal))
                and (not mine or not (opening or pending_cut)) and not shelter_hazard(state, st)):
            if (sleep := choose_sleep_priority(
                self, state, st, first_iron=self.first_iron_rush(state), sealed_stance=True,
            )) is not None:
                return sleep
        if not (opening or pending_cut) and (hunt := choose_guarded_hunt(self, state, st)) is not None:
            return hunt
        need_exit_pick = (opening or pending_cut) and shelter_exit_needs_pick(state, info)
        if need_exit_pick and shelter_exit_pick_work_safe(state, st):
            for item in ("iron_pickaxe", "stone_pickaxe", "wooden_pickaxe"):
                if (can_afford_gear(state, item, assume_no_table=False)
                        and (pick := self._try_make(CraftGear.name, {"item": item}, state)) is not None):
                    pick.shelter_exit_pick = True
                    card_hit("C-1261", f"硬块出口无镐，先派 {item} 原地补镐")
                    return PlanDecision(pick, "rule", "避难所硬块出口前就地补镐")
        if opening or pending_cut:
            if (leave := self._try_make(NightShelter.name, {}, state, ignore_cooldown=mine,
                                       ignore_environment=mine)) is not None:
                reason = "先复核刚开凿的矿道格" if not opening else "从已记录的避难所出口出坑"
                return PlanDecision(leave, "rule", reason)
            if shelter_hazard(state, st) and (escape := self._choose_safety_escape(state)) is not None:
                return escape
            if need_exit_pick:
                card_hit("C-1261", "硬块出口仍无可用镐或安全补镐条件，驻留等待")
                return PlanDecision(None, "idle", "避难所硬块出口缺镐，等待补镐条件", idle_wake_on="inventory_changed")
        elif info.get("kind") == BURY_MODE:
            if not shelter_hazard(state, st) and (work := choose_breakout_pit_work(self, state, info)) is not None:
                return work
            if (wait := self._try_make("night_shelter", {}, state)) is not None:
                return PlanDecision(wait, "rule", "速埋坑保留垫脚块，封口等天亮")
        else:
            if (work := self._select_shelter_work(state, st, info)) is not None:
                skill, goal_id = work
                if isinstance(skill, NightMineEntry):
                    card_hit("C-1607", "首钻未成时夜间避难所安全转入已知钻石井")
                    return PlanDecision(skill, "rule", "旧井夜间先入井封口", objective_deferred=True)
                if mine:
                    card_hit("C-646", f"封口矿道独立派发 {skill.name}，不继承外部探矿挂起")
                    if (deep_sealed_mine(state, st)
                            and (skill.name == "smelt_shelter_iron" or state.hp < 14.0
                                 or st.get("food", 20) < MINE_WORK_MIN_FOOD or not hostile_clear(st, 12.0))):
                        card_hit("C-967", f"深层封口矿道优先派发 {skill.name} 而不等天亮")
                    if skill.name in ("craft_iron_gear", "craft_gear", "gather_food", "smelt_shelter_iron"):
                        card_hit("C-1338", f"封口矿道内派发室内作业 {skill.name}")
                if goal_id in (REINFORCE_IRON_ARMOR, "obtain_armor"):
                    self._last_selected_goal_id = goal_id
                    return self._goal_decision(skill, "封口内先就地补甲，再继续夜间作业")
                if skill.name in ("mine_diamond", "craft_diamond_gear") and not getattr(skill, "covered_mining", False):
                    return self._dispatch_diamond_work(work, sealed=True)
                if skill.name == "craft_gear" and skill.args.get("item") == "iron_pickaxe":
                    card_hit("C-328", "封口避难所内派发备用铁镐")
                if skill.name == "eat_food":
                    card_hit("C-285", "封口避难所内优先进食回血")
                elif getattr(skill, "covered_mining", False):
                    self._last_selected_goal_id = goal_id
                    card_hit("C-285", "浅洞采石已耗尽，派深层矿务并保留封口")
                if skill.name in ("night_mine_branch", "night_mine_materials", "gather_redstone"):
                    if goal_id is not None:
                        card_hit("C-986", "封口矿道内按计分缺口派夜活")
                    else:
                        card_hit("C-986", "封口矿道内无计分缺口，开有界同层支道")
                    return PlanDecision(skill, "rule", f"封口矿道作业：{skill.name} {skill.args.get('item', skill.args)}",
                                        objective_deferred=True, goal_work_for=goal_id)
                if mine:
                    return PlanDecision(skill, "rule", f"封口矿道作业：{skill.name} {skill.args}", goal_work_for=goal_id)
                return PlanDecision(skill, "rule", "夜间留在封口避难所就地作业",
                                    goal_work_for=goal_id if skill.name == MineObsidian.name else None)
            if mine:
                if info.get("refuge_only") and self.environment_block(mine_work_scope(NightShelter.goal, info)):
                    return self._choose_safety_escape(state) or PlanDecision(
                        None, "idle", "保留矿梯封口，短等复核近敌与掩体", safety_escape=True,
                    )
                stalled = best_pickaxe(state) is None or info.get("mining_exhausted")
                if (wait := self._try_make(NightShelter.name, {}, state, ignore_cooldown=True,
                                           ignore_environment=True)) is not None:
                    if shallow_mine_exit_ready(state, st, info):
                        wait.relocate_shallow_mine = True
                        card_hit("C-1279", "封口内无其他就地作业，派发浅停撤离而非等待天亮")
                        return PlanDecision(wait, "rule", "封口矿道浅层下探受阻，沿已记录上行出口撤离")
                    if info.get("shallow_descent_blocked"):
                        return PlanDecision(wait, "rule", "封口矿道浅层下探受阻，等待安全撤离条件")
                    if stalled:
                        return PlanDecision(wait, "rule", "封口内无可用镐或矿面，等炉务、补给或天亮")
                    return PlanDecision(wait, "rule", "封口矿道内等待安全作业或天亮")
                return PlanDecision(None, "idle", "封口矿道内暂无安全可派作业，等待天亮或条件恢复",
                                    idle_wake_on="day")
            if (self._night_portal_obsidian_need(state) is None
                    and NightShelterDescent._ready(state, st, info, client=self.station_client)
                    and (descent := self._try_make(NightShelterDescent.name, {}, state)) is not None):
                card_hit("C-1522", "封口洞无其他作业且满足满血石镐圆石，派向洞底开封闭阶梯继续挖钻/炼铁")
                return PlanDecision(descent, "rule", "地面封口洞就地转矿道，继续下挖")
            if (wait := self._try_make(NightShelter.name, {}, state)) is not None:
                if pause := shelter_mining_safety_pause(state, info):
                    card_hit("C-249", "派发封口等待，采石须重新确认安全")
                    return PlanDecision(wait, "rule", f"洞内采石暂挂，等待安全稳定 ({pause[1]})")
                if shelter_mining_spent(info):
                    return PlanDecision(wait, "rule", "剥土预算已用尽，封口等待新石面或天亮")
                if (shelter_mining_allowed(state, st, info)
                        and best_pickaxe(state) in STONE_OR_BETTER_PICKS
                        and total_cobble(state) >= NIGHT_FALLBACK_COBBLE_CAP):
                    card_hit("C-242", "封口洞内圆石已足，派发等待")
                    return PlanDecision(wait, "rule", "洞内圆石库存已足，封口等待可采矿石、室内作业或天亮")
                return PlanDecision(wait, "rule", "封口等待安全作业或天亮")
        hungry = shelter_hunger_critical(st)
        if hungry or opening or pending_cut:
            if hungry:
                card_hit("C-969", "夜间残血饥饿且避难技能暂不可用，下一拍重新规划")
            card_hit("C-1406", "C-1400：封口开挖待确认或残血缺粮，十秒后复核")
            reason = "原地暂停，复核夜间残血补给" if hungry else "封口避难所内驻留，复核开挖或出口"
            return PlanDecision(None, "idle", reason, idle_wake_on="cooldown", cooldown_remaining_s=10.0)
        return PlanDecision(None, "idle", "封口避难所内驻留，等待安全作业或天亮", idle_wake_on="day")

    def _choose_night_shelter_fallback(self, state: State, st: Mapping[str, Any]) -> Optional[PlanDecision]:
        wait_reason = "夜间险情，停止推进"
        if (reason := _night_shelter_reason(state)) is not None:
            choice = self._night_surface_guard(state, st, reason)
            if choice is None or choice.skill is not None or choice.safety_escape:
                return choice
            wait_reason = choice.reason
        elif not state.is_in_sealed_shelter() and (shelter := self._try_make(NightShelter.name, {}, state)) is not None:
            card_hit("C-1340", "夜间无可派逃生和夜工，改派可用封洞")
            return PlanDecision(shelter, "rule", "夜间险情，先就地避难")
        card_hit("C-1340", "夜间停步时带四秒复检期限，不无期限驻留")
        return PlanDecision(None, "idle", wait_reason, objective_deferred=True,
                            cooldown_remaining_s=_NIGHT_RECHECK_S, idle_wake_on="day")

    def _night_surface_guard(self, state: State, st: Mapping[str, Any], reason: str) -> Optional[PlanDecision]:
        if not state.is_in_sealed_shelter() and (ocean := self._choose_ocean_departure(state)) is not None:
            card_hit("C-515", "夜间无木海上落脚点已确认，离岛优先于尝试封洞")
            return ocean
        if (camp := self._try_make("enter_spawn_shelter", {}, state)) is not None:
            if self.first_iron_rush(state) and (entry := self._choose_dusk_mine_entry(state)) is not None:
                card_hit("C-1229", "首铁镐前先派安全下矿，不为等天亮返回营地")
                return entry
            card_hit("C-472", "安全夜间站位优先返回附近 Tier 1+ 营地避难所")
            return PlanDecision(camp, "rule", f"回营地入室避险 ({reason})")
        if (entry := self._choose_dusk_mine_entry(state)) is not None:
            return entry
        if (handoff := choose_hungry_pit_handoff(self, state, st)) is not None:
            return handoff
        if (shelter := self._try_make("night_shelter", {}, state)) is not None:
            return PlanDecision(shelter, "rule", f"夜间/黄昏主动挖洞封口避险 ({reason})")
        if (recovery := self._choose_stone_canopy_recovery(state)) is not None:
            return recovery
        blocked_site = self.environment_block(NightShelter.goal)
        site_block = blocked_site if isinstance(blocked_site, NightShelterSiteBlocked) else None
        floor = site_block.floor if site_block is not None else ""
        water_underfoot = site_block is not None and site_block.water_underfoot
        sealed = state.is_in_sealed_shelter()
        canopy_route_blocked = blocked_site is not None and str(blocked_site).startswith("树冠/悬空避难所移位")
        canopy_site = floor in AIR or floor.endswith("_leaves") or (not floor and canopy_route_blocked)
        # Plain EnvBlocked carries no floor; the spawn-specific failure still identifies the exposed stance.
        spawn_exposed = blocked_site is not None and str(blocked_site).startswith("出生点附近禁止垂直挖坑")
        exposed_ground = spawn_exposed or floor in ("sand", "red_sand", "gravel")
        exposed_site = not sealed and (canopy_site or exposed_ground)
        # A plain EnvBlocked carries no floor, so a blocked seal route still proves dry solid
        # ground; treat it like a known dry floor instead of requiring full health to move.
        breakout_terrain_blocked = (
            self.environment_block("recovery:breakout_terrain") is not None
            or self.environment_block("recovery:breakout_night_shelter") is not None
        )
        route_or_terrain_blocked = (
            blocked_site is not None and not sealed and not exposed_site and not water_underfoot
            and st.get("ready") is not False and st.get("alive") is not False
            and st.get("on_ground") is True and not st.get("in_water")
            and (site_block is None or blocked_site.missing_predicate == "reachable_night_shelter_route"
                 or breakout_terrain_blocked)
        )
        # A known dry floor whose shelter preflight failed need not be on a material allowlist.
        blocked_ground = not sealed and (
            (bool(floor) and floor not in WATER_BLOCKS and not exposed_site) or route_or_terrain_blocked
        )
        shore_site = (
            floor in WATER_BLOCKS
            and st.get("on_ground") is True
            and isinstance(self.environment_block(MineStone.goal), NightStarterStoneBlocked)
        )
        relocation_safe = (
            blocked_site is not None and not sealed and st.get("on_ground") is not False
            and safe_for_night_work(
                state, st, clear_dist=10.0 if route_or_terrain_blocked else 12.0,
                min_hp=0.0 if exposed_site or blocked_ground else 16.0,
            )
        )
        short_budget_exhausted = False
        scout_unavailable = False
        if relocation_safe:
            cell = self._env_recovery_cell(state)
            attempts = self._env_recovery_counts.get(cell, 0)
            # Exposed sites can still use the short scout, subject to its own route suspension and cooldown.
            extra_shore_scout = shore_site and attempts == 1
            scout_limit = self._max_env_recovery_per_cell if blocked_ground else 1
            if water_underfoot:
                scout_limit = 2
            wide_scout = water_underfoot and attempts == 1
            short_budget_exhausted = not (attempts < scout_limit or extra_shore_scout
                                          or (exposed_site and not water_underfoot))
            if wide_scout and cell in self._night_medium_scout_cells:
                short_budget_exhausted = True
            if not short_budget_exhausted:
                if (scout := self._try_make("scout_island", {"radius": 24 if wide_scout else 12}, state)) is not None:
                    if wide_scout:
                        self._env_recovery_counts[cell] = 2
                        self._night_medium_scout_cells.add(cell)
                        card_hit("C-508", "短迁后脚下浅层仍有水，派发半径 24 格的外迁")
                    elif extra_shore_scout:
                        self._env_recovery_counts[cell] = 2
                        card_hit("C-364", "新站位脚下是水且无法采石封洞，用一次额外短程外迁")
                    elif blocked_ground:
                        self._env_recovery_counts[cell] = attempts + 1
                        if route_or_terrain_blocked:
                            card_hit("C-1413", "避难路线受阻的实心地，残血按区块预算派发 12 格外迁")
                        if st.get("health", 20.0) < 16.0:
                            card_hit("C-418", f"脚下 {floor} 未通过封洞预检，残血时按区块预算派发 12 格外迁")
                        elif attempts > 0:
                            card_hit("C-483", f"脚下 {floor} 仍无法封洞，健康时继续用区块预算短程外迁")
                    else:
                        self._env_recovery_counts.setdefault(cell, 1)
                    if exposed_ground and not canopy_site and (state.hp < 16.0 or (attempts > 0 and not extra_shore_scout)):
                        site = "出生点禁挖" if spawn_exposed else f"脚下 {floor}"
                        card_hit("C-352", f"{site} 无遮蔽，继续派发 12 格短程外迁")
                    if canopy_route_blocked and (state.hp < 16.0 or (not floor and attempts > 0)):
                        card_hit("C-454", "树冠移位挂起后，派发 12 格短程外迁")
                    return PlanDecision(scout, "rule", "当前站位无法安全封洞，尝试外迁到附近陆地")
                scout_unavailable = True
            elif cell not in self._night_medium_scout_cells:
                if (scout := self._try_make("scout_island", {"radius": 24}, state)) is not None:
                    self._night_medium_scout_cells.add(cell)
                    card_hit("C-529", "夜间短程外迁额度已用尽，派发一次 24 格探路")
                    return PlanDecision(scout, "rule", "夜间短程外迁额度已用尽，尝试寻找可封洞的干地")
                scout_unavailable = True
        if canopy_site and relocation_safe:
            if (descent := choose_night_canopy_descent(self, state, st, NightShelter.goal)) is not None:
                return descent
        if exposed_site and relocation_safe:
            # A safe exposed stance may use regular planning and bounded recovery, even at low HP.
            if canopy_site and (canopy_route_blocked or state.hp < 14.0):
                card_hit("C-454", "树冠短程外迁未能派发，交还常规规划与近场脱困")
            return None
        if route_or_terrain_blocked and not state.in_safe_mode:
            close_hostile = not hostile_clear(st, math.nextafter(8.0, math.inf))
            # The seal route, the short budget and the medium scout are all blocked: seal a
            # local pit once instead of idling in the open until dawn.
            if (not close_hostile and not st.get("in_lava") and not st.get("on_fire")
                    and not st.get("submerged")
                    and (not relocation_safe or short_budget_exhausted or scout_unavailable
                         or self.environment_block(ScoutIsland.goal) is not None)):
                terrain = BreakoutTerrain(shelter_only=True)
                if (skill_choice.meets_verification(BreakoutTerrain, self.min_verified)
                        and not terrain.is_cooling(state)
                        and self.environment_block(terrain.cooldown_key(state)) is None
                        and not (self.breakout is not None and self.breakout.skill_held(
                            terrain.name, chunk_of(state), self._clock()))
                        and not self.brake_blocks(terrain.name, state)):
                    card_hit("C-1413", "避难路线与短程外迁均受阻，就地试封两格竖坑")
                    return PlanDecision(terrain, "rule", f"夜间避难路线与外迁受阻，尝试就地封口 ({reason})",
                                        objective_deferred=True)
                card_hit("C-1413", "避难、外迁与就地封口均受阻，驻留至天亮而非四秒复核")
                return PlanDecision(None, "idle", f"夜间避险驻留 ({reason})", idle_wake_on="day")
        if (
            blocked_site is not None and not sealed and not state.in_safe_mode and not relocation_safe
            and blocked_site.missing_predicate == "reachable_night_shelter_route"
            and not st.get("in_water") and hostile_clear(st, math.nextafter(8.0, math.inf))
        ):
            if (escape := self._choose_safety_escape(state, allow_scout=False)) is not None:
                card_hit("C-529", "夜间避难路线与外迁受阻，交安全层处理险情")
                return escape
            card_hit("C-529", "夜间避难路线受阻，外迁不安全但无贴身敌怪，驻留至天亮")
            return PlanDecision(None, "idle", f"夜间避险驻留 ({reason})", idle_wake_on="day")
        if (
            blocked_site is not None and not sealed and not shore_site and not short_budget_exhausted
            and st.get("on_ground") is True and self.environment_block(ScoutIsland.goal) is not None
            and safe_for_night_work(state, st, clear_dist=12.0)
        ):
            # Let normal goals run first, then the bounded same-stance recovery.
            # Keep the scout suspension so fallback cannot retry the same long route.
            card_hit("C-436", "封洞和短程外迁均挂起，交还常规规划与近场脱困")
            return None
        if blocked_site is not None and not sealed and not state.in_safe_mode:
            if relocation_safe or (shore_site and safe_for_night_work(state, st, clear_dist=12.0, min_hp=0.0)):
                if relocation_safe and (not shore_site or short_budget_exhausted):
                    card_hit("C-529", "夜间封洞与外迁均不可派发，驻留至天亮")
                return PlanDecision(None, "idle", f"夜间避险驻留 ({reason})", idle_wake_on="day")
            # Tier 2 can dispatch a longer scout; don't let it bypass the night safety gate.
            card_hit("C-483", "封洞受阻且外迁不安全，下一拍复核险情")
            return PlanDecision(None, "idle", f"夜间封洞受阻，等待复核站位与险情 ({reason})", safety_escape=True)
        return PlanDecision(None, "idle", f"夜间避险驻留 ({reason})")

    @staticmethod
    def _mine_food_return_needed(state: State, st: Mapping[str, Any]) -> bool:
        food = st.get("food", 20)
        return (mine_needs_dusk_resupply(state, st)
                or (food < MINE_WORK_MIN_FOOD and critical_food_shortage(state))
                or (food <= 0 and best_food(state) is None))

    def _choose_dusk_mine_entry(self, state: State) -> Optional[PlanDecision]:
        if is_mine_night_window(state.st) and not is_underground(state):
            if self._active_portal_night_crossing_ready(state):
                card_hit("C-1634", "已有活动门，黄昏不进矿井避难")
                return None
            if (skill := self._try_make("night_mine_entry", {}, state)) is None:
                return None
            skill.prepare_home = True
            return PlanDecision(skill, "rule", "黄昏优先沿旧井或新干燥斜梯下矿封口", objective_deferred=True)
        return None

    def _choose_dusk_mine_seal(self, state: State, st: Mapping[str, Any]) -> Optional[PlanDecision]:
        if not return_pending(state) and shelter_at_stance(state, st) is None and can_seal_mine(state, st):
            if self._active_portal_night_crossing_ready(state):
                card_hit("C-1634", "已有活动门，暂缓黄昏或夜间封矿道")
                return None
            skill = self._try_make(NightShelter.name, {}, state, ignore_cooldown=True, ignore_environment=True)
            if skill is None:
                return None
            if not is_night_shelter_window(st):
                card_hit("C-986", "黄昏在地下不再返表")
            return PlanDecision(skill, "rule", "黄昏/夜间就地封住已记录的矿道，随后继续矿务",
                                objective_deferred=True)
        return None

    def _choose_mine_supply(
        self, state: State, shelter: Optional[dict], *, score_chain_only: bool = False,
    ) -> Optional[PlanDecision]:
        for goal, name, args in mine_supply_candidates(
            self, state, shelter, score_chain_only=score_chain_only, covered_descent=shelter is not None,
        ):
            if shelter is not None and name == NightMineBranch.name and args.get("item") == "prospect":
                for craft_name, craft_args in shelter_score_craft_candidates(state, shelter):
                    if (craft := self._try_make(craft_name, craft_args, state)) is not None:
                        card_hit("C-1343", f"并入 C-1226：封口内齐料就地制作 {craft_args['item']}")
                        return PlanDecision(craft, "rule", "封口内先兑现已齐料的计分前置")
            if (skill := self._try_make(name, args, state)) is not None:
                if shelter is not None and name == NightMineBranch.name and args.get("item") == "prospect":
                    card_hit("C-1343", "并入 C-1226：采钻不可派发，留在覆盖支道顺采铁金红石青金石")
                if score_chain_only:
                    card_hit("C-1021", f"封口矿道内改派计分准备 {name} {args}")
                return PlanDecision(skill, "rule", "留在矿道就地补料或开凿同层支道",
                                    objective_deferred=True, goal_work_for=goal)
        return None

    def _choose_night_mine_pick(self, state: State, st: Mapping[str, Any]) -> Optional[PlanDecision]:
        if (not return_pending(state) and night_mine_pick_ready(state, st)
                and (craft := self._ready_restricted_work(CraftGear.for_night_mine_pick(), state)) is not None):
            card_hit("C-285", "已知矿道夜间断镐，派发原地补石镐")
            return PlanDecision(craft, "rule", "夜间井下原地补石镐")
        return None

    def _choose_night_idle_work(
        self, state: State, st: Mapping[str, Any], *, underground: bool,
    ) -> Optional[PlanDecision]:
        if return_pending(state):
            return None
        if state.hp < 14.0 and _night_recovery_allowed(state, st) and (pos := st.get("pos")):
            recorded = is_in_known_mine(state, pos, require_record=True)
            if recorded or deep_covered_mine_entry(state, pos):
                if work := self._choose_night_mining_skill(state, covered=True, covered_diamond_only=not recorded):
                    card_hit("C-285", "夜间中低血且有食，继续已知覆盖矿道作业")
                    if not recorded:
                        card_hit("C-1623", "夜间低血分派覆盖采钻，未因深层末端缺档转入等待")
                    return work
        return None if underground else self._choose_night_pickaxe(state, st)

    def _ready_restricted_work(self, skill: Skill, state: State) -> Optional[Skill]:
        if self._diamond_relocation_blocks(skill.name, state):
            return None
        if (self.registry.get(skill.name) is type(skill)
                and skill_choice.meets_verification(type(skill), self.min_verified)
                and not self.environment_block(skill.cooldown_key(state)) and not skill.is_cooling(state)
                and skill.can_start(state) and self._materials_ready(skill, state)):
            return skill
        return None

    def _choose_night_pickaxe(self, state: State, st: Mapping[str, Any]) -> Optional[PlanDecision]:
        if (not is_night_pickaxe_window(st) or st.get("on_ground") is False
                or not safe_for_night_work(state, st, clear_dist=10.0)):
            return None
        if (item := night_pickaxe_target(state, assume_no_table=False)) is not None:
            if item == "stone_pickaxe" and (night_mine_pick_ready(state, st)
                                            or self.environment_block(CraftGear.night_pick_scope)):
                return None
            upgrade = self.ledger_map.get("upgrade_tools")
            if (item == "stone_pickaxe" and upgrade in self.active_goals
                    and mine_pick_prep_item(state, stone_plus=True) is not None):
                craft, _, _ = self._diagnose_goal_skill(upgrade, upgrade.args_dict, state)
                if craft is not None:
                    self._last_selected_goal_id = upgrade.id
            else:
                craft = self._try_make("craft_gear", {"item": item}, state)
            if craft is not None:
                if not can_afford_gear(state, item):
                    card_hit("C-212", "安全夜间站位允许一次近场确认现有工作台")
                return PlanDecision(craft, "rule", f"黄昏/夜间先就地合成 {item}，再转地下作业")
        return None

    def _choose_night_starter(self, state: State, *, allow_wood: bool, st: Mapping | None = None) -> Optional[PlanDecision]:
        st = state.st if st is None else st
        wooden_pick_ready = can_afford_gear(state, "wooden_pickaxe")
        if not any(state.count(sword) for sword in _SURVIVAL_SWORDS) and can_afford_gear(state, "stone_sword"):
            if (craft := self._try_make("craft_gear", {"item": "stone_sword"}, state)) is not None:
                return PlanDecision(craft, "rule", "夜间安全就地合成 stone_sword")
        pick = best_pickaxe(state)
        if pick == "wooden_pickaxe" and total_cobble(state) < 16:
            if (mine := self._try_make("mine_stone", {"count": 12, "night_start": True}, state)) is not None:
                return PlanDecision(mine, "rule", "夜间安全采集开局圆石")
        retry = opening_window.night_wood_retry(state, st)
        if pick is None and not wooden_pick_ready and (allow_wood or retry) and (
                not self._night_wood_attempted or retry):
            count = opening_window.OPENING_LOGS if retry else 3
            if (wood := self._try_make("gather_wood", {"count": count, "night_start": True}, state)) is not None:
                choice = self._gate_surface_dispatch(state, PlanDecision(wood, "rule", "夜间安全短程补木"))
                if choice.skill is wood and not is_underground(state):
                    self._night_wood_attempted = True
                    opening_window.record_night_wood_attempt(state)
                return choice
        return None

    def _choose_mine_inventory_recovery(self, state: State) -> Optional[PlanDecision]:
        if (not self._environment_blocks or state.inventory_dirty or _camp_plan.empty_slot_count(state) != 0
                or state.in_safe_mode or state.st.get("on_ground") is not True or not state.is_in_sealed_shelter()):
            return None
        for cls in (SmeltIron, NightMineBranch, MineDiamond):
            block = self.environment_block(cls.failure_scope(cls.goal, state))
            if block is not None and block.missing_predicate in _ORE_PICKUP_SPACE_PREDICATES:
                if (junk := self._try_make("drop_junk", {}, state)) is not None:
                    card_hit("C-1129", f"封口矿道内 {cls.name} 因满包挂起，就地清包")
                    return PlanDecision(junk, "rule", "封口矿道内清包腾格，恢复采矿")
                break
        return None

    def _choose_night_mining_skill(
        self, state: State, *, diamond: Optional[tuple[Skill, Optional[str]]] = None,
        covered: bool = False, shelter: Optional[dict] = None,
        covered_diamond_only: bool = False,
    ) -> Optional[PlanDecision]:
        """通过夜间安全检查后，先兑现就地铁甲，再推进已知矿道的钻石阶段。"""
        if (need := self._night_portal_obsidian_need(state)) is not None:
            if (obs := self._try_night_portal_obsidian(state, need)) is not None:
                return PlanDecision(obs, "rule", "夜间优先补下界门和附魔台黑曜石", goal_work_for="enter_the_nether")
            return None
        quota = self._post_diamond_quota(state)
        armor_iron, armor_item = None, "iron_helmet"
        if self._first_armor_pending(state) and (armor := opening_iron_armor(state, self.completed_advancements)):
            armor_item, required = armor
            armor_iron = max(0, required - state.count("iron_ingot"))
            if armor_iron and not opening_iron_nearby(state):
                armor_iron = None
        if covered and shelter is not None and shelter.get("kind") == MINE_SHELTER:
            if (resume := self._choose_diamond_resume(state, sealed=True)) is not None:
                return resume
            if (recovery := self._choose_mine_inventory_recovery(state)) is not None:
                return recovery
            diamond_goal = self.ledger_map.get("mine_diamond", GOAL_MAP["mine_diamond"])
            needs_gear, shield_iron = self._night_iron_need(state)
            requested_diamonds = diamond_goal.args_dict["count"]
            diamond_count = self._sealed_diamond_quota(state, requested_diamonds) if quota is None else quota
            if quota is not None and state.count("diamond") >= quota:
                card_hit("C-1021", "封口矿道内钻石够用，停止采钻并尝试计分准备")
            for name, args in mine_work_candidates(
                state, state.st, shelter, diamond_count=diamond_count,
                iron_count=8 if needs_gear else shield_iron, bucket_prep_only=quota is not None,
                first_iron=self._first_iron_phase(state),
                armor_iron_count=armor_iron, armor_item=armor_item,
                client=self.station_client,
                lava_bucket_pending=quota is not None and _night_mine_goal_pending(self, state, "lava_bucket"),
            ):
                if (skill := self._try_make(name, args, state)) is not None:
                    if name == MineDiamond.name and quota is None and diamond_count < requested_diamonds:
                        card_hit("C-1584", "封口采钻按钻石镐配额，够三颗不再追加开挖")
                    if name == CraftIronGear.name and args["item"] == "iron_pickaxe":
                        card_hit("C-1229", "炉后留在原矿道用已核验工位合成首把铁镐")
                    if armor_iron == 0 and name == CraftIronGear.name and args.get("item") == armor_item:
                        self._last_selected_goal_id = "obtain_armor"
                        card_hit("C-1234", "封口矿道内先就地合成首件铁甲")
                        if not iron_pick_count(state):
                            card_hit("C-1343", f"原 C-1298：矿道内首镐前合成 {armor_item}")
                        return self._goal_decision(skill, f"封口矿道内先合 {armor_item} 再下钻")
                    if quota is None and armor_iron and name == SmeltIron.name and args.get("count") == armor_iron:
                        self._last_selected_goal_id = "obtain_armor"
                        card_hit("C-1234", f"封口矿道内先为 {armor_item} 补 {armor_iron} 铁锭")
                        return self._goal_decision(skill, f"先为 {armor_item} 开短铁批，再继续采钻")
                    if quota is not None and name != MineDiamond.name:
                        card_hit("C-1021", f"封口矿道内补桶套件：{name} {args}")
                        if name == SmeltIron.name:
                            card_hit("C-1615", f"缺取浆桶，封口矿道先补 {args['count']} 铁锭再考虑附魔备钻")
                            return PlanDecision(skill, "rule", "封口矿道内先补取浆桶所需铁锭", goal_work_for="lava_bucket")
                    return PlanDecision(skill, "rule", "封口矿道内采钻或补基础铁器")
            return self._choose_mine_supply(state, shelter, score_chain_only=quota is not None)
        if (not covered and _armor_points_of(state) < 6 and (
            choice := self._choose_ready_score_craft(state, local_table=False, night_mining=True, armor_only=True)
        ) is not None):
            return choice
        if not covered and diamond is not None:
            if (diamond[0].name == MineDiamond.name and armor_iron
                    and (iron := self._try_make(SmeltIron.name, {"count": armor_iron}, state)) is not None
                    and (work := self._night_iron_work(iron, state, state.snapshot(), covered=False, shelter=None))):
                self._last_selected_goal_id = "obtain_armor"
                card_hit("C-1234", f"夜间采钻前，先派发 {armor_item} 补料 {work.skill.name}")
                return replace(work, goal_work_for="obtain_armor")
            if diamond[0].name == "mine_diamond" and self._hold_night_diamond_for_iron(state):
                return PlanDecision(
                    None, "idle", f"近炉铁锭即将出炉，深钻出发前最多等 {_NIGHT_DIAMOND_IRON_WAIT_S:g} 秒",
                )
            return self._dispatch_diamond_work(diamond)
        if not covered and (choice := self._choose_ready_score_craft(state, local_table=False, night_mining=True)) is not None:
            return choice
        st = state.snapshot()

        pick = best_pickaxe(state)
        if pick is None or (covered and pick not in STONE_OR_BETTER_PICKS):
            return None

        if (not covered and self.first_iron_rush(state)
                and (kit := self._opening_kit_step("smelt_iron", state, night=True)) is not None):
            card_hit("C-372", "夜间安全时补齐开局石器与熔炉")
            return PlanDecision(kit, "rule", "夜间就地补齐开局石器与熔炉")

        if covered and not self.environment_block("covered:mine_diamond"):
            if diamond is not None and diamond[0].name == "mine_diamond":
                mine = diamond[0]
            else:
                goal = self.ledger_map.get("mine_diamond") or GOAL_MAP["mine_diamond"]
                count = goal.args_dict["count"] if quota is None else quota
                mine = MineDiamond(count=count) if state.count("diamond") < count else None
            if mine is not None:
                mine.covered_mining = True
                mine.start_from_shelter = shelter is not None
                if self._ready_restricted_work(mine, state) is not None:
                    return PlanDecision(mine, "rule", "保留封口，从覆盖矿道继续采钻")

        if not covered_diamond_only and pick in STONE_OR_BETTER_PICKS and not (
            covered and (has_active_iron_lease(state) or self.environment_block("covered:smelt_iron"))
        ):
            needs_gear, shortfall = self._night_iron_need(state)
            if needs_gear:
                iron_goal = self.ledger_map.get("smelt_iron") or GOAL_MAP["smelt_iron"]
                args = iron_goal.args_dict
            else:
                args = {"count": shortfall} if shortfall else None
            if args is None and (state.count("iron_ingot") < 12 or not state.count("shield")):
                card_hit("C-846", "已有铁镐和穿戴护甲，且无可合盾的铁料缺口，跳过夜间采铁兜底")
            if args is not None and (iron := self._try_make("smelt_iron", args, state)) is not None:
                if (work := self._night_iron_work(iron, state, st, covered=covered, shelter=shelter)) is not None:
                    if not needs_gear and work.skill is iron:
                        card_hit("C-846", "夜间只补合盾缺少的 1 铁锭")
                    return work

        if covered:
            return None

        remaining = NIGHT_FALLBACK_COBBLE_CAP - total_cobble(state)
        if remaining <= 0:
            card_hit("C-242", "夜间圆石已足，跳过兜底采石")
            return None

        mine, _, _ = self._diagnose_skill(
            "mine_stone", {"count": min(12, remaining), "night_fallback": True}, state,
        )
        if mine is not None:
            if mine.is_cooling(state):  # Keep the ordinary cooldown even during a recovery probe.
                return None
            if remaining < 12:
                card_hit("C-242", "夜间兜底采石仅补到圆石库存上限")
            return PlanDecision(mine, "rule", "夜间无睡眠，转入矿道采石")

        return self._choose_stone_canopy_recovery(state)

    @staticmethod
    def _night_iron_need(state: State) -> tuple[bool, int]:
        needs_gear = iron_pick_replacement_urgent(state) or not has_equipped_armor(state)
        if bucket_kit_priority(state):
            return needs_gear, 0  # Do not open an iron batch just for a deferred shield.
        if not state.count("shield") and total_planks(state) + 4 * total_logs(state) >= 6:
            return needs_gear, max(0, _IRON_RESERVE_COSTS["shield"] - state.count("iron_ingot"))
        return needs_gear, 0

    def _choose_stone_canopy_recovery(self, state: State) -> Optional[PlanDecision]:
        block = self._environment_blocks.get(MineStone.goal)
        site = block.active_failure if block is not None else None
        if (site is not None and not site.relocation_attempted and site.position is not None
                and isinstance(site.error, StoneSiteBlocked)
                and site.error.is_canopy_at(state.snapshot().get("pos")) and not is_underground(state)):
            cell = self._env_recovery_cell(state)
            if cell == site.position[0]:
                decision = self._choose_explore_fallback(
                    state, scout_radius=12, scout_reason="当前树冠无法安全采石，尝试外迁到附近陆地",
                    nearby_land_only=True,
                )
                if decision.skill is not None:
                    block.mark_relocation_attempted(site, cell)
                    self._env_recovery_counts.setdefault(cell, 1)
                    card_hit("C-125", "夜间采石因树冠挂起，派发一次短程陆地探图")
                    return replace(decision, environment_recovery=True)
        return None

    def _night_iron_work(
        self, iron: SmeltIron, state: State, st: Mapping[str, Any], *, covered: bool, shelter: Optional[dict],
    ) -> Optional[PlanDecision]:
        held = held_iron_furnaces(state)
        # A furnace installed in the room is left to smelt_shelter_iron; descent brings its own.
        local = local_iron_furnaces(state, st) if shelter is None else frozenset()
        failures = {craft for craft, miss in self._night_furnace_failures if miss.blocks(state, st, local, held)}
        if not failures and (held or local):
            if stored := self._chest_smelting_input(state, iron.args):
                return PlanDecision(stored, "rule", "从附近箱子补齐夜间冶炼物资")
            iron.night_furnace = True
            iron.covered_mining = covered
            iron.start_from_shelter = shelter is not None
            return PlanDecision(iron, "rule", "夜间无睡眠，转入矿道采铁冶炼")

        if (not held and True not in failures and st.get("on_ground") is True
                and not has_active_iron_lease(state)):
            craft = None
            if shelter is not None:
                if shelter_furnace_craft_ready(state, st, shelter):
                    craft = self._try_make("craft_gear", {"item": "furnace"}, state)
            else:
                craft = self._ready_restricted_work(CraftGear.for_night_furnace(read_block=self._read_block), state)
            if craft is not None:
                card_hit("C-285", "夜间缺炉，先派发原地合成熔炉")
                return PlanDecision(craft, "rule", "夜间炼铁前就地合成熔炉")
        if failures:
            card_hit("C-285", "原工作区无新增熔炉证据，维持夜间熔炉缺位锁")
        else:
            card_hit("C-285", "夜间无就绪炉具或安全合炉工位，跳过普通炼铁")
        return None

    def _iron_furnace_dispatchable(self) -> bool:
        smelt = self.registry.get(SmeltIron.name)
        return (
            smelt is not None and skill_choice.meets_verification(smelt, self.min_verified)
            and self.environment_block(SmeltIron.furnace_scope) is None
            and time.time() >= skill_base._COOLDOWN.get(SmeltIron.furnace_scope, 0.0)
        )

    def _wait_for_iron_before_surface(self, state: State) -> Optional[PlanDecision]:
        lease = departure_iron_lease(state, max_eta_s=_SURFACE_IRON_WAIT_S)
        if lease is None:
            return None
        st = state.snapshot()
        min_hp = 0.0 if has_equipped_armor(state) else 10.0
        if (not safe_for_night_work(state, st, clear_dist=12.0, min_hp=min_hp)
                or not self._iron_furnace_dispatchable()):
            return None
        if has_ready_iron_lease(state):
            if (pickup := self._try_make(SmeltIron.name, {"collect_only": True}, state)) is not None:
                card_hit("C-554", "地下探索兜底前先收取近场已到期铁锭")
                return PlanDecision(pickup, "rule", "地下近炉已到期，先收铁再决定是否返表")
            return None
        now = self._clock()
        hold = self._surface_iron_wait
        if hold is None or hold[0] is not lease:
            self._surface_iron_wait = hold = (lease, now + _SURFACE_IRON_WAIT_S)
        if now >= hold[1]:
            return None
        card_hit("C-554", "地下探索兜底让位于近场铁炉租约，暂不返表")
        return PlanDecision(None, "idle", "地下近炉即将出锭，原地等候收铁",
                            objective_deferred=True, idle_wake_on=_IRON_LEASE_WAKE)

    def _hold_night_diamond_for_iron(self, state: State) -> bool:
        if (not self._iron_furnace_dispatchable()
                or departure_iron_lease(state, max_eta_s=_NIGHT_DIAMOND_IRON_WAIT_S) is None):
            self._night_diamond_wait_until = None
            return False
        now = self._clock()
        if self._night_diamond_wait_until is None:
            self._night_diamond_wait_until = now + _NIGHT_DIAMOND_IRON_WAIT_S
        if now >= self._night_diamond_wait_until:
            return False
        card_hit("C-210", "夜间深钻让位给即将出炉的近场铁锭，规则层等待上限 12 秒")
        return True

    def _wait_for_underground_cooldown(self, state: State) -> Optional[PlanDecision]:
        if ((self.target_goal and not self._autonomous_target) or return_pending(state)
                or not (in_mine_retry_location(state) or is_underground(state, recorded_only=True))):
            return None
        # Recheck on every idle decision; completed advancements can hide work the miner still needs.
        retry = None
        quota = self._post_diamond_quota(state)
        if quota is None or state.count("diamond") < quota:
            args = {} if quota is None else {"count": quota}
            _, _, remaining = self._diagnose_skill(MineDiamond.name, args, state, report_environment_cooldown=False)
            retry = earlier_mine_retry(retry, MineDiamond.name, MineDiamond.name, remaining, state=state)
        for name in (SmeltIron.name, NightMineBranch.name):
            _, _, remaining = self._diagnose_skill(name, {}, state, report_environment_cooldown=False)
            retry = earlier_mine_retry(retry, name, name, remaining, state=state)
        if retry is None:
            return None
        card_hit("C-817", f"地下等待复核 {retry[0]} 仅短冷却，留井待恢复")
        return _mine_retry_decision(retry)

    def _release_local_diamond_hold(self, state: State) -> bool:
        key = MineDiamond.failure_scope(MineDiamond.goal, state)
        block = self._environment_blocks.get(key)
        failure = block.active_failure if block is not None else None
        current = _environment_position(state.st)
        if (failure is None or failure.error.wake_on != "chunk_moved"
                or failure.error.missing_predicate != "reachable_diamond"
                or failure.position is None or current is None or failure.position[0] != current[0]):
            return False
        block.release_active()
        if block.pending is None and not block.blocked_cells:
            del self._environment_blocks[key]
        card_hit("C-1621", "井下首镐缺钻，解除本区采钻换区块挂起")
        return True

    def _choose_explore_fallback(
        self,
        state: State,
        *,
        scout_radius: int,
        scout_reason: str,
        survey_reason: str = "",
        scout_first: bool = False,
        nearby_land_only: bool = False,
        iron_rush: bool = False,
        chunk_wake: bool = False,
        defer_expedition: bool = False,
        night_surface_hold: Optional[PlanDecision] = None,
    ) -> PlanDecision:
        """常规交替探图；首镐前仅为活动的区域挂起选择跨区外迁。"""
        self._routine_explore_candidate = None
        if is_underground(state):
            prior = self.choose_urgent_survival_or_safe_mode(state) or self._wait_for_iron_before_surface(state)
            if prior is not None:
                if prior.skill is not None and (
                    prior.skill.name in ("night_mine_branch", "night_mine_materials")
                    or prior.skill.name == NightShelter.name and not is_night_shelter_window(state.st)
                ):
                    card_hit("C-986", "地下无事时先地下活再返表")
                return prior
            local_mine_ready = not return_pending(state) and not self._mine_food_return_needed(state, state.st)
            retain_shaft = (
                local_mine_ready and state.count("diamond_pickaxe") == 0 and state.count("diamond") < 3
                and state.hp >= 12 and state.st.get("food", 20) >= 6
                and any(left is not None and left >= 15 for _, _, left in iron_pick_entries(
                    state, include_offhand=False,
                ))
            )
            released_diamond_hold = retain_shaft and self._release_local_diamond_hold(state)
            if released_diamond_hold:
                if (mine := self._try_make(MineDiamond.name, {"count": 3}, state)) is not None:
                    card_hit("C-1621", "解除同区挂起后原井续挖首镐缺钻")
                    return PlanDecision(mine, "rule", "同区采钻挂起解除，原井续挖", objective_deferred=True)
            if not return_pending(state) and can_resume_primary_diamond_branch(state):
                if self.target_goal:
                    mine, _ = self.expand_objective_skill(state)
                    selected = self._last_selected_goal_id
                else:
                    mine, selected = self._priority_diamond_work(state) or (None, None)
                if isinstance(mine, MineDiamond) and state.count("diamond") < mine.args["count"]:
                    self._last_selected_goal_id = selected
                    card_hit("C-968", "地下探索兜底改为回主井继续当前采钻配额")
                    return self._goal_decision(mine, "地下留在主井续挖鱼骨支道")
            wait = self._wait_for_underground_cooldown(state)
            if (not retain_shaft and wait is not None and night_surface_hold is None
                    and not self._surface_dispatch_deferred(state)):
                return wait
            if local_mine_ready:
                shelter = shelter_at_stance(state, state.st) if retain_shaft else None
                if (work := self._choose_mine_supply(state, shelter)) is not None:
                    if wait is not None:
                        card_hit("C-1340", "返表暂缓且主矿务冷却，先派可用的矿内补料")
                        if retain_shaft:
                            card_hit("C-1621", "首镐缺钻，优先派矿内补料而非等待")
                    card_hit("C-986", "地下无事时先地下活再返表")
                    if night_surface_hold is not None:
                        card_hit("C-1604", "夜间矿道暂缓返表，改派井下补料或支道")
                    return work
            if retain_shaft:
                if wait is not None or night_surface_hold is not None:
                    card_hit("C-1621", "首镐缺钻，留井等待矿务恢复而非地表兜底")
                    return wait or night_surface_hold
                if not released_diamond_hold and (mine := self._try_make(MineDiamond.name, {"count": 3}, state)) is not None:
                    card_hit("C-1621", "地表探索兜底改为原井补齐首镐钻石")
                    return PlanDecision(mine, "rule", "原井续挖首镐缺钻", objective_deferred=True)
                card_hit("C-1621", "首镐缺钻且矿务暂不可派，留井短等而非返表")
                return PlanDecision(None, "idle", "留井复核采钻或支道", idle_wake_on=MINE_RETRY_WAKE,
                                    cooldown_remaining_s=15.0, cooldown_blocked=True, objective_deferred=True)
            return wait or night_surface_hold or self._choose_surface_return(
                state, "地下不能用地表探索兜底", recheck_mine_work=True,
            )

        st_snap = state.snapshot()
        if nearby_land_only:
            if st_snap.get("on_ground") is False or not safe_for_night_work(
                state, st_snap, clear_dist=12.0, min_hp=16.0,
            ):
                return PlanDecision(None, "idle", "")
            scout, _, cooling = self._diagnose_skill("scout_island", {"radius": scout_radius}, state)
            return (PlanDecision(scout, "rule", scout_reason) if scout is not None
                    else PlanDecision(None, "idle", "", cooldown_remaining_s=cooling))

        raw_dim = str((state.st or {}).get("dimension") or "overworld").removeprefix("minecraft:").strip().lower()
        survey_dim = raw_dim if raw_dim in ("overworld", "the_nether", "the_end") else "overworld"
        survey_cls = self.registry.get("survey_island")
        survey_args: dict[str, Any] = {"sectors": 2, "radius": 32}
        if survey_cls is not None and "dimension" in getattr(survey_cls, "params", {}):
            survey_args["dimension"] = survey_dim

        pos_snap = st_snap.get("pos")
        cur_y = None
        if isinstance(pos_snap, (list, tuple)) and len(pos_snap) >= 2:
            try:
                cur_y = float(pos_snap[1])
            except (TypeError, ValueError):
                cur_y = None
        if (shelter := shelter_at_stance(state, st_snap)) is not None:
            return self._choose_shelter_work(state, st_snap, shelter)
        # 弱装或危险时禁止定向任务冷却兜底改去夜间探图。
        if survey_dim == "overworld" and (cur_y is None or cur_y >= 50.0) and is_night_shelter_window(st_snap):
            reason = _night_shelter_reason(state)
            if reason is not None:
                ns, _, cooling = self._diagnose_skill("night_shelter", {}, state)
                return PlanDecision(ns, "rule" if ns is not None else "idle",
                                    f"夜间禁止地表盲探图 ({reason})", cooldown_remaining_s=cooling)
            if not safe_for_night_work(state, st_snap, clear_dist=12.0):
                return PlanDecision(None, "idle", "")
        if iron_rush:
            if not chunk_wake:
                scout, _, cooling = self._diagnose_skill("scout_island", {"radius": 12}, state)
                return (PlanDecision(scout, "rule", scout_reason) if scout is not None
                        else PlanDecision(None, "idle", "", cooldown_remaining_s=cooling))
            cell = self._env_recovery_cell(state)
            attempts = self._env_recovery_counts.get(cell, 0)
            if cell in self._first_iron_relocate_until or attempts > _FIRST_IRON_SURVEY_AFTER:
                return PlanDecision(None, "idle", "")
            if attempts == _FIRST_IRON_SURVEY_AFTER:
                if survey_dim == "overworld" and cur_y is not None and cur_y < 58.0:
                    return PlanDecision(None, "idle", "")  # Keep low-pit safety limits.
                survey_args["radius"] = 48
                survey, _, cooling = self._diagnose_skill("survey_island", survey_args, state)
                return (PlanDecision(survey, "rule", survey_reason) if survey is not None
                        else PlanDecision(None, "idle", "", cooldown_remaining_s=cooling))
            scout, _, cooling = self._diagnose_skill("scout_island", {"radius": 36 if attempts else 32}, state)
            if isinstance(scout, ScoutIsland):
                scout.chunk_wake_distance = _ENV_BLOCK_WAKE_DIST
            return (PlanDecision(scout, "rule", scout_reason) if scout is not None
                    else PlanDecision(None, "idle", "", cooldown_remaining_s=cooling))
        # 未确认为矿道的低位凹坑仍使用原有脱困路径。
        if survey_dim == "overworld" and cur_y is not None and cur_y < 58.0:
            sc_inst, _, sc_cool = self._diagnose_skill("scout_island", {"radius": scout_radius}, state)
            if sc_inst is not None:
                return PlanDecision(sc_inst, "rule", scout_reason)
            return PlanDecision(None, "idle", "", cooldown_remaining_s=sc_cool)

        survey_turn = self._fallback_explore_turn % 2 == int(scout_first)
        scout_preference = ""
        if survey_turn and survey_dim == "overworld":
            if st_snap.get("in_water") and can_swim(state, st_snap):
                scout_preference = "白昼浮水时优先寻岸而不是通用扇区体检"
            elif (cur_y is not None and not total_logs(state) and _environment_position(st_snap) is not None
                  and wooded_radar(memo_for(state), pos_snap, survey_dim) is not None):
                scout_preference = "缺木且有林地方向时，探陆外迁先于通用扇区体检"
        order = (
            (("survey_island", survey_args, survey_reason), ("scout_island", {"radius": scout_radius}, scout_reason))
            if survey_turn and not scout_preference
            else (("scout_island", {"radius": scout_radius}, scout_reason), ("survey_island", survey_args, survey_reason))
        )
        if survey_dim == "overworld" and not self.target_goal and not defer_expedition:
            args = {"destination": "village"} if self._far_village_to_trade(state, st_snap, memo_for(state)) else {}
            order = ((OverworldExpedition.name, args, "近场推进受阻，沿未探方位远征"), *order)
        shortest_cooldown = None
        for name, args, reason in order:
            inst, _, remaining = self._diagnose_skill(name, args, state)
            if inst is not None:
                if name == OverworldExpedition.name:
                    card_hit("C-258", "近场常规目标卡住，派发铁后远征")
                    self._fallback_explore_turn += 1
                else:
                    self._routine_explore_candidate = (inst, scout_preference if name == "scout_island" else "")
                    if defer_expedition:
                        card_hit("C-1222", "暂缓钻石后长途远征，保留常规近场探索")
                return PlanDecision(inst, "rule", reason)
            if remaining is not None:
                shortest_cooldown = min(shortest_cooldown or remaining, remaining)
        return PlanDecision(None, "idle", "", cooldown_remaining_s=shortest_cooldown)

    def _finish_wood_stock_attempt(self, name: str, *, ok: bool, skill: Optional[Skill] = None) -> None:
        pending, self._wood_stock_pending = self._wood_stock_pending, None
        if pending is None or pending[0].name != name or (skill is not None and pending[0] is not skill):
            return
        if ok:
            self._wood_stock_failures = None
        elif (site := _WoodStockSite.observe(pending[1])) is not None:
            prev = self._wood_stock_failures
            count = min(2, prev.count + 1) if prev is not None and not prev.site.left_for(site, None) else 1
            self._wood_stock_failures = _WoodStockFailures(site, count, self._clock() + _WOOD_STOCK_RETRY_S)

    def _wood_stock_allowed(self, state: State) -> bool:
        site = _WoodStockSite.observe(state)
        if site is None or is_underground(state):
            return False
        if (failures := self._wood_stock_failures) is None:
            return True

        shaft = memo_for(state).get_mine_shaft(dimension="overworld")
        entry = shaft["entry"] if shaft else None
        if failures.site.left_for(site, entry):
            self._wood_stock_failures = None
        elif failures.count >= 2 and self._clock() < failures.retry_at:
            return not (best_pickaxe(state) or best_axe(state))
        return True

    def _choose_night_mine_wait(self, state: State) -> Optional[PlanDecision]:
        if self.target_goal:
            return None
        st = state.snapshot()
        if (is_night_pickaxe_window(st) and total_cobble(state) >= NIGHT_FALLBACK_COBBLE_CAP
                and (pick := best_pickaxe(state)) in STONE_OR_BETTER_PICKS
                and (pos := st.get("pos")) and is_in_known_mine(state, pos)
                and safe_for_night_work(state, st, clear_dist=12.0)):
            if (seal := self._choose_dusk_mine_seal(state, st)) is not None:
                card_hit("C-1229", "圆石已足仍有可封矿梯，先封口继续作业而非原地等天亮")
                return seal
            # Local cooking, lease pickup and iron gear have already had priority.
            if (pick in IRON_OR_BETTER_PICKS
                    and (block := self.environment_block(MineDiamond.goal)) is not None
                    and block.wake_on == "chunk_moved"
                    and (has_equipped_armor(state) or state.count("shield"))
                    and not has_active_iron_lease(state)):
                # Loose ore is not pending core work once the smelting goal is done.
                iron = self.ledger_map.get(SmeltIron.name)
                if not (SmeltIron.has_iron_input(state) and iron in self.active_goals
                        and not is_goal_achieved(iron, state, self.completed_advancements)):
                    card_hit("C-941", "采钻需换区块且无核心炉务，跳过矿道等天亮")
                    return None
            if (pick not in IRON_OR_BETTER_PICKS
                    and (block := self.environment_block(SmeltIron.goal)) is not None
                    and block.wake_on == "chunk_moved"
                    and (has_equipped_armor(state) or state.count("shield"))
                    and not SmeltIron.has_furnace_work(state)
                    and not (state.count("raw_copper") or state.count("copper_ingot"))):
                card_hit("C-1142", "石镐或铜镐探铁需换区块且无待处理铁铜料，跳过矿道等天亮")
                return None
            card_hit("C-242", "安全矿道圆石已足，原地等待而非外迁")
            return PlanDecision(None, "idle", "夜间圆石库存已足，留在矿道等待就地作业", idle_wake_on="day")
        return None

    def _choose_idle_unstick(
        self, state: State, previous: Optional[tuple[tuple[str, int, int, int], float]],
        *, pit_block: Optional[EnvBlocked] = None,
    ) -> Optional[PlanDecision]:
        active = [(key, block, error) for key, block in self._environment_blocks.items()
                  if (error := block.error) is not None]
        movable = [entry for entry in active if entry[2].wake_on in _IDLE_UNSTICK_WAKES]
        if not active or (len(movable) != len(active) and not any(
            (key == ScoutIsland.goal and error.wake_on in _IDLE_UNSTICK_WAKES)
            or (key.startswith(SurveyIsland.goal.partition("{")[0]) and error.wake_on == "survey_spiral_ready")
            for key, _, error in active
        )):
            return None
        tier_pit = pit_block is not None
        if tier_pit and is_night_shelter_window(state.st):
            return None
        st = state.snapshot()
        pos = st.get("pos")
        if (not isinstance(pos, (list, tuple)) or len(pos) != 3
                or not all(isinstance(n, (int, float)) and math.isfinite(n) for n in pos)
                or not st.get("on_ground") or st.get("ready") is False or st.get("alive") is False
                or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
                or state.in_safe_mode or state.is_in_sealed_shelter()
                or state.safety_intent or state.active_escape_intent):
            return None
        foot = tuple(map(math.floor, pos))
        if tier_pit:
            if not scout_pit_recovery_available(state, foot):
                return None
        elif scout_trapped(state, foot):
            return None
        cell = (state.world_scope()[0], *foot)
        if not tier_pit:
            now = self._clock()
            since = previous[1] if previous is not None and previous[0] == cell else now
            self._idle_unstick_since = cell, since
            if now - since < _IDLE_UNSTICK_AFTER_S:
                return None
            for key, history in list(self._idle_unstick_attempts.items()):
                while history and now - history[0] >= _IDLE_UNSTICK_WINDOW_S:
                    history.popleft()
                if not history:
                    del self._idle_unstick_attempts[key]
            history = self._idle_unstick_attempts.get(cell)
            if history is not None and len(history) >= SCOUT_EXIT_LIMIT:
                return None
        if is_underground(state):
            return self._choose_surface_return(state, "地下不能用地表外迁解除空转")
        # This dispatch has its own local route; the regular scout suspension still applies.
        scout, _, _ = self._diagnose_skill("scout_island", {"radius": 12}, state, ignore_environment=True)
        if not isinstance(scout, ScoutIsland):
            return None
        scout_key = scout.cooldown_key(state)
        scout_block = next((entry for entry in movable if entry[0] == scout_key), None)
        oldest = min(movable, key=lambda entry: entry[1].active_since(), default=None)
        releasable = tuple(entry for entry in (oldest, scout_block) if entry is not None)

        def on_escape() -> None:
            for key, block, error in releasable:
                if self._environment_blocks.get(key) is block and block.error is error:
                    block.release_active()
                    if block.pending is None and not block.blocked_cells:
                        del self._environment_blocks[key]
                    card_hit("C-378", f"确认新脚格落地，解除 {key} 环境挂起")

        if tier_pit:
            scout.enable_idle_recovery(state, foot, on_escape, pit_block, confirmed_pit=True)
            return PlanDecision(scout, "rule", "探路反复落坑，改用近场破障或垫步", environment_recovery=True)

        if history is None:
            history = self._idle_unstick_attempts[cell] = deque()
        history.append(now)
        scout.enable_idle_recovery(state, foot, on_escape, scout_block[2] if scout_block else None)
        self._idle_unstick_since = None
        reason = (f"同脚格空闲 {now - since:.0f}s，派 scout_island 物理脱困"
                  f"（5 分钟内第 {len(history)}/{SCOUT_EXIT_LIMIT} 次；"
                  f"确认离开后才解除 {oldest[0] if oldest else '本站位'} 挂起）")
        card_hit("C-376", reason)
        return PlanDecision(scout, "rule", reason, environment_recovery=True)

    def _blocked_recovery_target(self, state: State) -> Optional[tuple[str, EnvBlocked]]:
        if not self._environment_blocks:
            return None
        targets = self.target_goal or tuple(g.id for g in self.active_goals)
        if excluded := self.first_iron_exclusions(state):
            targets = tuple(gid for gid in normalize_goal_ids(targets) if gid not in excluded)
        hub = None
        for gid, block in self.blocked_targets(state, targets, refresh=False).items():
            if block.wake_on not in _IDLE_UNSTICK_WAKES and block.wake_on not in (
                "wheat_seed_search_ready", "food_source_moved",
            ):
                continue
            if (gid in self._abandoned_goals or gid in self._hub_suspensions
                    or is_goal_stopped_out(self.ledger_map[gid], self.ep_goal_fails, self.ep_goal_elapsed)):
                continue
            if not self.is_hub_goal(gid):
                return gid, block
            if hub is None:
                hub = gid, block
        return hub

    def _environment_stall(
        self, state: State, target: Optional[tuple[str, EnvBlocked]], *,
        ranked_goal_id: Optional[str] = None, routine_explore_exhausted: bool = False,
    ) -> Optional[PlanDecision]:
        if target is None and ranked_goal_id is None:
            return None
        st = state.snapshot()
        if is_night_shelter_window(st) or shelter_at_stance(state, st) is not None:
            return None
        goal_explore_exhausted = False
        if target is not None:
            gid, block = target
            reason = f"目标 {gid} 因环境挂起（{block.missing_predicate}），无可用外迁"
            card_hit("C-340", "目标环境挂起且无可用外迁或冷却期限")
        elif routine_explore_exhausted:
            gid = ranked_goal_id
            goal_explore_exhausted = (
                self._goal_routine_explore_streak.get(gid, 0) >= _ROUTINE_EXPLORE_GOAL_STREAK_LIMIT
            )
            if goal_explore_exhausted:
                card_hit("C-722", f"{gid} 连续常规探图达跨区块上限，交给目标止损")
                reason = f"目标 {gid} 无可启动技能，已用尽跨区块常规探索预算"
            else:
                reason = f"目标 {gid} 无可启动技能，已用尽本区块常规探索预算"
        else:
            survey_prefix = SurveyIsland.goal.partition("{")[0]
            if self.environment_block(ScoutIsland.goal) is None and not any(
                key.startswith(survey_prefix) and block.error is not None
                for key, block in self._environment_blocks.items()
            ):
                return None
            gid = ranked_goal_id
            reason = f"目标 {gid} 无可启动技能，且探索受环境挂起"
            card_hit("C-411", "白天目标无法启动且探索挂起，进入同位空转止损")
        card_hit("C-1501", "环境停滞空转补 15 秒唤醒期限，交给空转填充或下一拍复核")
        return PlanDecision(
            None, "idle", reason,
            blocked_goal_id=gid, env_stalled=True,
            routine_goal_explore_exhausted=goal_explore_exhausted,
            idle_wake_on=ROUTINE_EXPLORE_WAKE, cooldown_remaining_s=_IDLE_RECHECK_S,
        )

    def _record_explore_fallback_dispatch(self, preference: str) -> None:
        self._fallback_explore_turn += 1
        if preference:
            card_hit("C-435", preference)

    def _iron_pick_explore_wait(
        self, state: State, goal_id: str | None, reason: str, *, iron_rush: bool = False,
    ) -> Optional[PlanDecision]:
        if goal_id == "iron_tools" or (iron_rush and goal_id in FIRST_IRON_GOALS):
            remaining = self._iron_pick_explore.admit(state, self._clock())
            if remaining is not None:
                if goal_id != "iron_tools":
                    card_hit("C-1592", f"首镐主轴 {goal_id} 连续短探无新发现，暂缓外迁")
                return PlanDecision(None, "idle", f"{reason}：连续外迁无新地标，暂缓",
                                    blocked_goal_id=goal_id, cooldown_remaining_s=remaining,
                                    idle_wake_on=ROUTINE_EXPLORE_WAKE)
        return None

    def _observe_goal_env_recovery(self, state: State, goal_id: str, error: EnvBlocked) -> _GoalEnvRecovery:
        key = state.world_scope()[0], goal_id
        streak = self._goal_env_recovery_streak.get(key)
        if streak is None:
            streak = self._goal_env_recovery_streak[key] = _GoalEnvRecovery()
        if not state.inventory_dirty and state.inventory is not None:
            materials = dict(_EnvironmentFailure.observe_inventory(error, state))
            goal = self.ledger_map[goal_id].for_state(state, self.completed_advancements)
            for expr in (*goal.prereq_items, *goal.done_items):
                _, count, need, _ = eval_item_expr(state, expr)
                materials[expr] = min(count, need)
            if any(item in streak.materials and count > streak.materials[item] for item, count in materials.items()):
                streak.attempts = 0
            streak.materials = materials
        return streak

    def _campaign_explore_decision(
        self, state: State, skill: Optional[Skill], reason: str, target: Optional[tuple[str, EnvBlocked]],
        *, ranked_goal_id: Optional[str] = None,
        iron_rush: bool = False, chunk_wake: bool = False, explore_cooldown: Optional[float] = None,
    ) -> Optional[PlanDecision]:
        if skill is not None and skill.name not in ("scout_island", "survey_island"):
            return PlanDecision(skill, "rule", reason, objective_deferred=skill.name == ReturnToSurface.name)
        # A terrain-confirmed islet can explain dry_ground blocks that aren't relocation targets.
        if (ocean := self._choose_ocean_departure(state, allow_islet_recovery=True)) is not None:
            return ocean
        if (hold := self._hold_diamond_shaft(state)) is not None:
            return hold
        candidate = self._routine_explore_candidate
        if target is None:
            streak = self._goal_routine_explore_streak.get(ranked_goal_id, 0) if ranked_goal_id is not None else 0
            if not iron_rush and streak >= _ROUTINE_EXPLORE_GOAL_STREAK_LIMIT:
                return self._environment_stall(
                    state, None, ranked_goal_id=ranked_goal_id, routine_explore_exhausted=True,
                )
            if skill is None:
                return None
            if iron_rush:
                if (wait := self._iron_pick_explore_wait(state, ranked_goal_id, reason, iron_rush=True)) is not None:
                    return wait
                card_hit("C-372", "首镐主轴无可启动步骤，仅派附近脱困")
                return PlanDecision(skill, "rule", reason, environment_recovery=True)
            if ranked_goal_id is not None:
                key = self._env_recovery_cell(state), ranked_goal_id
                attempts = self._routine_explore_counts.get(key, 0)
                if attempts >= _ROUTINE_EXPLORE_PER_GOAL_CELL:
                    card_hit("C-542", f"{ranked_goal_id} 本区块常规探图已两次，停止重复派发")
                    return self._environment_stall(
                        state, None, ranked_goal_id=ranked_goal_id, routine_explore_exhausted=True,
                    )
            alternating = candidate if candidate is not None and skill is candidate[0] else None
            if ranked_goal_id == "iron_tools":
                if (wait := self._iron_pick_explore_wait(state, ranked_goal_id, reason)) is not None:
                    return wait
                if alternating is not None:
                    self._record_explore_fallback_dispatch(alternating[1])
            elif alternating is not None or ranked_goal_id is None:
                remaining = self._routine_explore.admit(state, self._clock())
                if remaining is not None:
                    if alternating is None:
                        card_hit("C-704", "无可推进目标，低位探图也遵守无新发现退避")
                    # This wait must not trigger tactical cooldown clearing or another relocation.
                    return PlanDecision(None, "idle", "常规探图无新发现，暂缓再次外扩",
                                        cooldown_remaining_s=remaining, idle_wake_on=ROUTINE_EXPLORE_WAKE)
                if alternating is not None:
                    self._record_explore_fallback_dispatch(alternating[1])
            if ranked_goal_id is not None:
                self._routine_explore_counts[key] = attempts + 1
                if ranked_goal_id != "iron_tools":
                    self._goal_routine_explore_streak[ranked_goal_id] = streak + 1
            return PlanDecision(skill, "rule", reason, routine_fallback=True)
        if (stop := self._focused_relocation_stop()) is not None:
            return stop
        cell = self._env_recovery_cell(state)
        attempts = self._env_recovery_counts.get(cell, 0)
        streak = None
        if not self.target_goal or self._autonomous_target:
            streak = self._observe_goal_env_recovery(state, *target)
            if streak.attempts >= _AUTONOMOUS_ENV_RELOCATION_LIMIT:
                stall = self._environment_stall(state, target)
                if stall is not None:
                    card_hit("C-1385", f"{target[0]} 连续六次环境外迁，跳过再次外迁并交给目标止损")
                    stall.routine_goal_explore_exhausted = True
                return stall
        if chunk_wake and skill is None:
            if explore_cooldown is not None:
                return PlanDecision(None, "idle", "等待首镐外迁技能就绪",
                                    cooldown_remaining_s=explore_cooldown)
            elif attempts >= _FIRST_IRON_SURVEY_AFTER:
                now = self._clock()
                until = self._first_iron_relocate_until.get(cell)
                if until is None:
                    until = self._first_iron_relocate_until[cell] = now + _FIRST_IRON_RELOCATE_BACKOFF_S
                    card_hit("C-372", "首镐外迁仍在原区块，暂停重派 30 秒")
                if now < until:
                    return PlanDecision(None, "idle", "首镐外迁未换区块，等待重新观察",
                                        cooldown_remaining_s=until - now)
                return self._environment_stall(state, target)
        # 已用尽预算时，不因探图技能冷却而推迟停滞升级。
        if attempts >= self._max_env_recovery_per_cell:
            stall = self._environment_stall(state, target)
            if stall is not None:
                card_hit("C-431", f"{target[0]} 已用尽本区块外迁预算，交给停滞升级")
            return stall
        if skill is None:
            return None
        if (wait := self._iron_pick_explore_wait(state, target[0], reason)) is not None:
            return wait
        self._env_recovery_counts[cell] = attempts + 1
        if streak is not None:
            streak.attempts += 1
        if candidate is not None and skill is candidate[0]:
            self._record_explore_fallback_dispatch(candidate[1])
        if chunk_wake:
            card_hit("C-372", f"首镐换区块脱困：{skill.name} {skill.args['radius']} 格")
            if target[1].wake_on == "cell_or_inventory_changed":
                card_hit("C-610", f"{target[1].missing_predicate} 区域挂起，派发 {skill.name} {skill.args['radius']} 格")
        return self._mark_focused_relocation(PlanDecision(skill, "rule", reason, environment_recovery=True))

    def choose(
        self, state: State, *, shelter_fallback: Optional[PlanDecision] = None,
        night_surface_hold: Optional[PlanDecision] = None,
    ) -> PlanDecision:
        idle_since, self._idle_unstick_since = self._idle_unstick_since, None
        self._last_selected_goal_id = None
        self._wood_stock_pending = None
        self.refresh_environment_blocks(state)
        nether_open.note_nether_stance(state)
        if shelter_fallback is None:
            self._day_shelter.attempt = None
            urgent = (self.choose_urgent_survival_or_safe_mode(state) or self._required_surface_return(state)
                      or self._choose_diamond_resume(state, sealed=state.is_in_sealed_shelter())
                      or self._choose_brake_response(state))
            if urgent is not None:
                return urgent
            postponed: list[PlanDecision] = []
            proactive = self._choose_proactive_dispatch(state, shelter_fallback=postponed)
            if proactive is not None:
                return proactive
            shelter_fallback = postponed[0] if postponed else None
        choice = self._gate_surface_dispatch(
            state, self._choose_goal_or_fallback(
                state, idle_since, shelter_fallback=shelter_fallback, night_surface_hold=night_surface_hold,
            ),
        )
        if (choice.skill is None and not (choice.idle_wake_on or choice.safety_escape
                                         or choice.routine_goal_explore_exhausted)
                and self._first_iron_phase(state) and (cooling := self._first_iron_cooldown(state)) is not None):
            gid, remaining = cooling
            card_hit("C-372", f"{gid} 冷却且无可执行工作，保留空转升级信号")
            choice = replace(choice, reason=f"目标 {gid} 环境冷却且无可执行工作",
                             cooldown_blocked=True, blocked_goal_id=gid, cooldown_remaining_s=remaining)
        return record_shelter_yield(choice) if shelter_fallback is not None else choice

    def _goal_decision(self, skill: Skill, reason: str, *, for_goal_id: str | None = None) -> PlanDecision:
        if self._last_selected_goal_id == FULL_DIAMOND_ARMOR:
            card_hit("C-475", f"全套钻甲阶段派发 {skill.name} {skill.args}")
        goal_id = for_goal_id or self._last_selected_goal_id
        if for_goal_id and skill.name in DYNAMIC_SUPPLY_SKILLS.get(for_goal_id, ()):
            card_hit("C-1254", f"{for_goal_id} 派发备料步骤 {skill.name}")
        if goal_id == "iron_tools" and skill.name == "craft_gear" and skill.args.get("item") == "crafting_table":
            card_hit("C-789", "铁镐缺可达工作台，派 craft_gear 就地合台")
        if reason.startswith(("定向目标 ", "重建核心装备：")):
            card_hit("C-1170", f"{reason} → {skill.name}")
        return PlanDecision(skill, "rule", reason, goal_work_for=goal_id)

    def _choose_goal_or_fallback(
        self, state: State, idle_since: Optional[tuple[tuple[str, int, int, int], float]],
        *, shelter_fallback: Optional[PlanDecision] = None,
        night_surface_hold: Optional[PlanDecision] = None,
    ) -> PlanDecision:
        # 3) 目标台账解析与按性价比顺序派发
        iron_rush = self.first_iron_rush(state)
        iron_cooling = not iron_rush and self._first_iron_phase(state) and self._first_iron_cooldown(state) is not None
        opportunity_reasons: list[tuple[str, str]] = []
        ranked = self._rank(state, opportunity_reasons=opportunity_reasons)
        explore_reason = ""
        sleep_wait_reason = ""
        if not ranked:
            # 被动小目标不因缺机会而盲探；已备料但缺亲本的繁殖是次级例外。
            for gid, reason in opportunity_reasons:
                if gid in ("tame_an_animal", "sleep_in_bed", "deflect_arrow"):
                    continue
                if gid == "breed_an_animal" and (
                    not reason.endswith(BREED_PAIR_MISSING)
                    or not _feeding_route(self.ledger_map[gid].args_dict, state)
                    or not CORE_MAINLINE_GOALS.isdisjoint(self._hub_suspensions)
                    or (self._environment_blocks and any(
                        error.wake_on == "cooldown"
                        for error in self.blocked_targets(state, CORE_MAINLINE_GOALS, refresh=False).values()
                    ))
                ):
                    card_hit("C-866", "跳过不满足外迁条件的繁殖机会缺失")
                    continue
                explore_reason = reason
                break
            if opportunity_reasons and not explore_reason:
                sleep_wait_reason = next((reason for gid, reason in opportunity_reasons if gid == "sleep_in_bed"), "")
                if sleep_wait_reason:
                    card_hit("C-704", "睡眠机会不足，不以此触发外迁")
                elif any(gid == "tame_an_animal" for gid, _ in opportunity_reasons):
                    card_hit("C-524", "驯服机会缺失，不以此触发外迁")
                if not iron_rush and any(gid == "deflect_arrow" for gid, _ in opportunity_reasons):
                    card_hit("C-721", "挡箭机会挂起，不以此触发外迁")
        quota = self._post_diamond_quota(state)
        if (ranked or night_surface_hold is not None or explore_reason
                or (iron_rush and not self.target_goal) or quota is not None):
            cooling_goal_id: Optional[str] = None
            shortest_cooldown = None
            mine_retry = None
            iron_pick_rejection = ""
            autonomous = not self.target_goal or self._autonomous_target

            def defer_step(skill: Skill, root_id: str) -> bool:
                nonlocal night_surface_hold
                if night_surface_hold is not None:
                    return not self._night_hold_local_step(state, skill, root_id)
                if (autonomous and is_night_shelter_window(state.st)
                        and self._requires_surface_skill(skill.name, state, skill.args) and is_underground(state)
                        and (hold := self._night_mine_surface_wait(
                            state, skill.name, food_return=self._mine_food_return_needed(state, state.st),
                            resume_diamond=False,
                        )) is not None and hold.night_mine_surface_hold):
                    night_surface_hold = hold
                    card_hit("C-1604", "规则队列暂缓夜间返表目标，继续寻找地下目标或补矿")
                    return True
                return False

            for step in ranked:
                g = step.step_goal
                if stored := self._rebuild_stock(step, state):
                    return self._goal_decision(stored, self._gear_reason(step, f"从已知箱子取 {stored.args['item']}"))
                if iron_rush and (kit := self._opening_kit_step(g.id, state)) is not None:
                    self._last_selected_goal_id = g.id
                    card_hit("C-372", "采铁前一次补齐石器与熔炉")
                    return self._goal_decision(kit, self._gear_reason(step, "一次备齐开局石器与熔炉"))
                if (fill := chain_chest_fill(state, step.chain)) is not None:
                    if (stored := self._chest_supply(state, {fill[0]: fill[1]})) is not None:
                        self._last_selected_goal_id = fill[2]
                        return self._goal_decision(
                            stored, self._gear_reason(step, f"从营地箱取回 {fill[0]} 补齐 {fill[2]}"),
                        )
                ready = all(check_item_expr(state, expr) for expr in g.prereq_items)
                needs_return = overworld_return_needed(g, state)
                funded_pick = (g.id == "iron_tools" and g.skill == CraftIronGear.name
                               and state.count("iron_ingot") >= IRON_PICK_INGOTS and not needs_return)
                if funded_pick and not ready and (sticks := state.count("stick")) < 2:
                    iron_pick_rejection = f"craft_iron_gear 木棍不足（{sticks}/2）"
                if ready or needs_return:
                    if g.id == "prep_wood" and (ocean := self._choose_ocean_departure(state)) is not None:
                        return ocean
                    inst, why_not, remaining = self._diagnose_goal_skill(g, g.args_dict, state)
                    if inst is not None:
                        if defer_step(inst, step.root_goal.id):
                            continue
                        self._last_selected_goal_id = g.id
                        if inst.name == ReturnToOverworld.name:
                            card_hit("C-609", "规则队列的主世界目标先执行返门")
                            return self._goal_decision(inst, f"先经下界门返回主世界，再推进 {g.id}")
                        if g.id == "enter_the_end" and end_entry_priority(state, memo_for(state)):
                            card_hit("C-1078", "规则派发先兑现已知活动门或满眼门框")
                        if iron_cooling and g.id not in FIRST_IRON_GOALS:
                            card_hit("C-372", f"首镐环境冷却，推进支线 {g.id}")
                        return self._goal_decision(
                            inst, self._gear_reason(step, why_not or f"推进目标 {g.id}（{g.title}）"),
                        )
                    if funded_pick:
                        iron_pick_rejection = why_not
                    if remaining is not None:
                        cooling_goal_id = cooling_goal_id or g.id
                        shortest_cooldown = min(shortest_cooldown or remaining, remaining)
                        mine_retry = earlier_mine_retry(mine_retry, g.id, g.skill, remaining, state=state)
                if not needs_return and (not ready or g.gather_when_blocked):
                    if not ready and (stored := self._chest_prerequisite(state, g.prereq_items)) is not None:
                        self._last_selected_goal_id = g.id
                        return self._goal_decision(stored, self._gear_reason(step, f"从附近箱子补齐 {g.id} 的前置物资"))
                    for req_expr, fb_skill, fb_args in self._goal_supplies(g, state):
                        inst, why, remaining, owner = self._diagnose_supply(g, req_expr, fb_skill, fb_args, state)
                        if inst is not None:
                            if defer_step(inst, step.root_goal.id):
                                continue
                            self._last_selected_goal_id = owner
                            if iron_cooling and owner not in FIRST_IRON_GOALS:
                                card_hit("C-372", f"首镐环境冷却，为支线 {owner} 补料")
                            return self._goal_decision(inst, self._gear_reason(step, why), for_goal_id=g.id)
                        if funded_pick and why and iron_pick_rejection:
                            iron_pick_rejection += f"；补料受阻：{why}"
                        if remaining is not None:
                            cooling_goal_id = cooling_goal_id or owner
                            shortest_cooldown = min(shortest_cooldown or remaining, remaining)
                            if owner == g.id:
                                mine_retry = earlier_mine_retry(mine_retry, g.id, fb_skill, remaining, state=state)

            prep = choose_post_diamond_preparation(self, state, quota) if quota is not None else None
            if prep is not None and prep.skill is not None and (
                night_surface_hold is None or not self._elective_mine_departure(state, prep)
            ):
                return prep

            if night_surface_hold is not None:
                if shelter_fallback is not None:
                    return shelter_fallback
                if night_surface_hold.night_mine_surface_hold:
                    if (mine := self._resume_night_diamond_prep(state)) is not None:
                        return mine
                return self._choose_explore_fallback(
                    state, scout_radius=36, scout_reason=night_surface_hold.reason,
                    night_surface_hold=night_surface_hold,
                )

            if (wait := self._choose_night_mine_wait(state)) is not None:
                return wait

            if shelter_fallback is not None:
                return shelter_fallback

            if (wait := self._focused_lava_chain_dawn_wait(state)) is not None:
                return wait

            post_diamond_surface = (
                quota is not None and state.world_scope()[0] == "overworld" and not is_underground(state)
            )
            post_diamond_day = (post_diamond_surface and is_daytime(state) is True
                                and not is_night_shelter_window(state.st))
            defer_expedition = post_diamond_surface and not post_diamond_field_ready(state)
            if defer_expedition and not post_diamond_day:
                card_hit("C-1021", "当前不是安全白天地表，不绕过计分准备派普通探索")
                return PlanDecision(None, "idle", "白天安全落地后才继续钻石后的外迁或计分准备",
                                    idle_wake_on="day" if is_night_shelter_window(state.st) else ROUTINE_EXPLORE_WAKE)

            if prep is not None:
                if (recovery := self._choose_idle_unstick(state, idle_since)) is not None:
                    card_hit("C-1222", "就绪倒计时不抢占同脚格物理脱困")
                    return recovery
                card_hit("C-1222", "无可派脱困，短等即将就绪的计分准备")
                return post_diamond_daytime_recheck(prep)

            # 其他可执行目标已先尝试；冷却时只有确实有环境挂起的目标才值得外迁。
            top_goal_id = ranked[0].step_goal.id if ranked else None
            if top_goal_id:
                explore_reason = f"目标 {top_goal_id} 未找到可启动技能"
                if top_goal_id == "iron_tools" and iron_pick_rejection:
                    explore_reason += f"（{iron_pick_rejection}）"
                if ranked[0].gear_prereq and self.target_goal:
                    explore_reason = self._gear_reason(ranked[0], explore_reason)
            elif not explore_reason:
                explore_reason = "首镐主轴无可启动步骤"
            env_target = self._blocked_recovery_target(state)
            env_goal_id = None
            chunk_wake = False
            if env_target is not None:
                env_goal_id, error = env_target
                explore_reason = f"目标 {env_goal_id} 因环境挂起（{error.missing_predicate}）"
                if env_goal_id == "iron_tools" and state.count("iron_ingot") >= IRON_PICK_INGOTS:
                    explore_reason = f"目标 iron_tools 的 craft_iron_gear 受阻（{error}）"
                chunk_wake = iron_rush and any(
                    (failure := block.active_failure) is not None and failure.error is error and failure.regional
                    for block in self._environment_blocks.values()
                )
            if env_goal_id not in CORE_MAINLINE_GOALS and (
                wait := _wait_for_mine_retry(state, mine_retry)
            ) is not None:
                if env_goal_id is not None:
                    card_hit("C-318", f"井下采矿线仅短冷却，不因 {env_goal_id} 环境挂起返表外迁")
                return wait
            if env_goal_id is None and not iron_cooling:
                if not post_diamond_day and SmeltIron.waiting_for_pick_replacement(state):
                    card_hit("C-1501", "补镐等待改为 15 秒唤醒，允许填充接管周期性复核")
                    return PlanDecision(None, "idle", "等待补齐石镐或更好的镐",
                                        idle_wake_on="cooldown", cooldown_remaining_s=_IDLE_RECHECK_S)
                if cooling_goal_id is not None:
                    if is_underground(state) and (wait := self._wait_for_underground_cooldown(state)) is not None:
                        return wait
                    if (ocean := self._campaign_explore_decision(state, None, "", None)) is not None:
                        return ocean
                    if (recovery := self._choose_idle_unstick(state, idle_since)) is not None:
                        return recovery
                    idle = PlanDecision(
                        None, "idle",
                        iron_pick_rejection if cooling_goal_id == "iron_tools" and iron_pick_rejection
                        else f"目标 {cooling_goal_id} 处于失败冷却期",
                        cooldown_blocked=True, blocked_goal_id=cooling_goal_id,
                        cooldown_remaining_s=shortest_cooldown,
                    )
                    return post_diamond_daytime_recheck(idle) if post_diamond_day else idle

            sc_radius = 32 if best_pickaxe(state) not in STONE_OR_BETTER_PICKS else 36
            fallback = self._choose_explore_fallback(
                state,
                scout_radius=sc_radius,
                survey_reason=f"{explore_reason}，先扇区外扩体检",
                scout_reason=f"{explore_reason}，外迁探索",
                iron_rush=iron_rush,
                chunk_wake=chunk_wake,
                defer_expedition=defer_expedition,
            )
            if fallback.mine_recovery or fallback.safety_escape or is_underground(state):
                return fallback
            fb_cooling = fallback.cooldown_remaining_s
            decision = self._campaign_explore_decision(
                state, fallback.skill, fallback.reason, env_target, ranked_goal_id=top_goal_id,
                iron_rush=iron_rush, chunk_wake=chunk_wake, explore_cooldown=fb_cooling,
            )
            if decision is not None and (
                decision.skill is not None or decision.routine_goal_explore_exhausted
                or not post_diamond_day or decision.mine_recovery or decision.safety_escape
            ):
                return decision
            if fb_cooling is not None:
                shortest_cooldown = min(shortest_cooldown or fb_cooling, fb_cooling)
            if (recovery := self._choose_idle_unstick(state, idle_since)) is not None:
                return recovery
            if decision is not None:
                return post_diamond_daytime_recheck(decision)
            if shortest_cooldown is None and (
                stall := self._environment_stall(state, env_target, ranked_goal_id=top_goal_id)
            ) is not None:
                return post_diamond_daytime_recheck(stall) if post_diamond_day else stall
            first_iron_wait = self._first_iron_owns_idle(state, shortest_cooldown)
            card_hit("C-1501", "无可用技能兜底补 15 秒唤醒期限，交给空转填充")
            idle = PlanDecision(
                None,
                "idle",
                f"目标 {top_goal_id} 无符合 verified={self.min_verified} 且可启动的技能"
                if top_goal_id and not (top_goal_id == "iron_tools" and iron_pick_rejection) else explore_reason,
                cooldown_blocked=shortest_cooldown is not None,
                blocked_goal_id=cooling_goal_id or env_goal_id or top_goal_id,
                cooldown_remaining_s=(shortest_cooldown if shortest_cooldown is not None
                                      else None if first_iron_wait else _IDLE_RECHECK_S),
                idle_wake_on=None if first_iron_wait else "cooldown",
            )
            return post_diamond_daytime_recheck(idle) if post_diamond_day else idle

        if shelter_fallback is not None:
            return shelter_fallback

        if self.target_goal:
            if blocked := self.blocked_targets(state, self.target_goal, refresh=False):
                if len(blocked) == 1 and isinstance(pause := blocked.get(SleepInBed.name), BedWindowPause):
                    card_hit("C-704", "聚焦睡眠仅等待时间窗口，不离开已知床位外迁")
                    return PlanDecision(None, "idle", "等待睡眠窗口开放", idle_wake_on=pause.wake_on)
                if is_underground(state):
                    reason = "聚焦目标挂起，地下不能外迁探索"
                    if self.brake_blocks(ReturnToSurface.name, state):
                        card_hit("C-1572", "聚焦目标及返表均受阻，转入已有井下作业兜底")
                        return self._choose_explore_fallback(state, scout_radius=36, scout_reason=reason)
                    return self._choose_surface_return(state, reason)
                if (len(blocked) == 1 and isinstance(trade_pause := blocked.get("trade"), VillageDeparturePaused)
                        and trade_pause.wake_on == "day" and not is_night_shelter_window(state.st)):
                    card_hit("C-1214", "避难窗口已过但天未亮，定向交易等待而不外迁")
                    return PlanDecision(None, "idle", "等待白天再赴已知交易地点",
                                        objective_deferred=True, idle_wake_on="day")
                if (ocean := self._campaign_explore_decision(state, None, "", None)) is not None:
                    return ocean
                if (stop := self._focused_relocation_stop()) is not None:
                    return stop
                cell = self._env_recovery_cell(state)
                if self._env_recovery_counts.get(cell, 0) < self._max_env_recovery_per_cell:
                    fallback = self._choose_explore_fallback(
                        state, scout_radius=36, scout_first=True,
                        scout_reason="聚焦目标因环境挂起，外迁重新观察",
                        survey_reason="聚焦目标因环境挂起，分扇区外扩体检",
                    )
                    if fallback.skill is not None:
                        if fallback.skill.name not in _OUTWARD_EXPLORATION:
                            return fallback
                        reason = fallback.reason
                        if "iron_tools" in blocked and state.count("iron_ingot") >= IRON_PICK_INGOTS:
                            reason = f"目标 iron_tools 的 craft_iron_gear 受阻（{blocked['iron_tools']}），外迁探索"
                        if (wait := self._iron_pick_explore_wait(
                            state, "iron_tools" if "iron_tools" in blocked else None, reason,
                        )) is not None:
                            return wait
                        self._env_recovery_counts[cell] = self._env_recovery_counts.get(cell, 0) + 1
                        candidate = self._routine_explore_candidate
                        if candidate is not None and fallback.skill is candidate[0]:
                            self._record_explore_fallback_dispatch(candidate[1])
                        if fallback.skill.name == SurveyIsland.name:
                            card_hit("C-1385", "聚焦环境挂起采用扇区体检，而非连续短探")
                        return self._mark_focused_relocation(replace(fallback, reason=reason, environment_recovery=True))
                if (recovery := self._choose_idle_unstick(state, idle_since)) is not None:
                    return recovery
                st = state.snapshot()
                if is_night_shelter_window(st):
                    reason = "聚焦目标挂起，夜间无法外迁"
                    if safe_for_night_work(state, st, clear_dist=12.0) and (
                        shelter := self._night_surface_guard(state, st, reason)
                    ) is not None and (shelter.skill is not None or shelter.safety_escape):
                        card_hit("C-1178", "聚焦目标夜间无法外迁，改派既有避险流程")
                        return replace(shelter, objective_deferred=True)
                    # The engine verifies the refuge before treating dawn as a scheduled wait.
                    card_hit("C-1178", "聚焦目标夜间无可派避险，交执行层确认能否等天亮")
                    return PlanDecision(None, "idle", f"{reason}，等候天亮或安全作业",
                                        objective_deferred=True, idle_wake_on="day")
                card_hit("C-1501", "聚焦目标环境阻塞补 15 秒复核唤醒")
                return PlanDecision(None, "idle", "等待聚焦目标的环境条件变化",
                                    idle_wake_on=ROUTINE_EXPLORE_WAKE, cooldown_remaining_s=_IDLE_RECHECK_S)
            exhausted = self.targets_exhausted(state)
            focus_ids = set() if self._autonomous_target else set(normalize_goal_ids(self.target_goal))
            suspended = sorted(focus_ids & set(self._hub_suspensions))
            if not exhausted and suspended:
                # 仅被枢纽挂起时不记 EnvBlocked，沿用停滞恢复派发返表或外迁。
                reason = (
                    "返表后离开井口再恢复"
                    if self._hub_suspensions[suspended[0]].requires_surface_relocation(state)
                    else "复核位移或冷却解锁"
                )
                card_hit("C-1552", f"聚焦目标 {suspended[0]} 仅被枢纽挂起，补 15 秒复核与环境停滞信号")
                return PlanDecision(None, "idle", f"聚焦目标 {suspended[0]} 挂起中，{reason}",
                                    blocked_goal_id=suspended[0], env_stalled=True,
                                    idle_wake_on=ROUTINE_EXPLORE_WAKE, cooldown_remaining_s=_IDLE_RECHECK_S)
            return PlanDecision(
                None,
                "idle",
                f"聚焦目标 {self.target_goal} 本轮已止损" if exhausted else f"等待聚焦目标 {self.target_goal} 恢复",
                stop_episode=exhausted,
            )

        if (wait := self._choose_night_mine_wait(state)) is not None:
            return wait

        # 常规战役模式：已激活台账目标全部达成后维持基础物资安全库存并持续探索
        if total_logs(state) * 4 + total_planks(state) < 8 and self._wood_stock_allowed(state):
            if stored := self._chest_prerequisite(state, ("@wood_equiv>=8",)):
                return PlanDecision(stored, "rule", "从附近箱子补齐木料安全库存", routine_fallback=True)
            gw = self._try_make("gather_wood", {"count": 3}, state)
            if gw is not None:
                self._wood_stock_pending = (gw, state)
                return PlanDecision(gw, "rule", "维持木料安全库存", routine_fallback=True)

        if total_cobble(state) < 16:
            ms = self._try_make("mine_stone", {"count": 8}, state)
            if ms is not None:
                return PlanDecision(ms, "rule", "维持圆石垫块与建造库存", routine_fallback=True)

        env_target = self._blocked_recovery_target(state)
        fallback = self._choose_explore_fallback(
            state,
            scout_radius=36,
            survey_reason="当前无可推进目标，优先分扇区外扩体检并唤醒挂起枢纽",
            scout_reason="基础石器齐备，持续扫描岛屿结构与矿脉",
        )
        if fallback.mine_recovery or fallback.safety_escape or is_underground(state):
            return fallback
        if (
            decision := self._campaign_explore_decision(state, fallback.skill, fallback.reason, env_target)
        ) is not None:
            return decision
        if (recovery := self._choose_idle_unstick(state, idle_since)) is not None:
            return recovery
        # _rank() filters out env-blocked chains; a fully blocked campaign reaches this exit.
        if (fb_cooling := fallback.cooldown_remaining_s) is None and (
            stall := self._environment_stall(state, env_target)
        ) is not None:
            return stall
        first_iron_wait = self._first_iron_owns_idle(state, fb_cooling)
        card_hit("C-1501", "无符合验证等级兜底技能时补 15 秒唤醒期限，交给空转填充")
        return PlanDecision(
            None,
            "idle",
            sleep_wait_reason or f"无符合 verified={self.min_verified} 且可启动的兜底技能",
            cooldown_blocked=fb_cooling is not None,
            cooldown_remaining_s=(fb_cooling if fb_cooling is not None
                                  else None if first_iron_wait else _IDLE_RECHECK_S),
            idle_wake_on=None if first_iron_wait else "cooldown",
        )


class CampaignPlanner:
    """薄规划分派器：对外保持 `select()` 等接口不变，按 `strategy` 分派 `legacy` 或委托 `StrategyOrchestrator`。"""

    def __init__(
        self, *, mode: str = "campaign", strategy: Optional[str] = "rule", focus_skill: Optional[str] = None,
        focus_args: Optional[dict] = None, use_llm: bool = False, llm: Optional[LLMClient] = None,
        min_verified: str = "offline", registry: Optional[dict[str, type[Skill]]] = None,
        on_llm_telemetry: Optional[Callable[[dict], None]] = None,
        on_objective_telemetry: Optional[Callable[[dict], None]] = None,
        target_goal: Optional[str] = None, ledger: tuple[GoalSpec, ...] = GOALS,
        include_stages: Optional[Collection[str]] = None, telemetry: Optional[Mapping[str, Mapping[str, Any]]] = None,
        review_interval_s: Optional[float] = None, require_iron: Optional[bool] = None, max_seconds: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        subgoal_provider: Optional[Callable[[State], Optional[Mapping[str, Any]]]] = None,
        reserve_provider: Optional[Callable[[State], Any]] = None,
        mine_surface_observer: Callable[[State], bool | None] | None = None,
        read_block: BlockReader | None = None,
        hub_cooldown_s: float = DEFAULT_HUB_COOLDOWN_S,
        hub_wake_dist: float = DEFAULT_HUB_WAKE_MOVE_DIST,
        hub_max_restarts: int = DEFAULT_HUB_MAX_RESTARTS,
        recon_interval_s: Optional[float] = None,
        recon_initial_delay_s: Optional[float] = None,
    ):
        from .strategy import DEFAULT_STRATEGY_REVIEW_S, StrategyOrchestrator, env_bool, env_float

        resolved_recon_interval = (
            env_float("MC_RECON_INTERVAL_S", DEFAULT_RECON_INTERVAL_S)
            if recon_interval_s is None
            else max(0.0, float(recon_interval_s))
        )
        resolved_recon_delay = (
            env_float("MC_RECON_INITIAL_DELAY_S", DEFAULT_RECON_INITIAL_DELAY_S)
            if recon_initial_delay_s is None
            else max(0.0, float(recon_initial_delay_s))
        )

        resolved_strategy = ("llm" if use_llm else "rule") if strategy is None else strategy
        if mode not in ("campaign", "focus"):
            raise ValueError(f"mode 只能是 'campaign' 或 'focus'；收到 {mode!r}")
        if resolved_strategy not in STRATEGIES:
            raise ValueError(f"strategy 只能是 {STRATEGIES} 之一；收到 {resolved_strategy!r}")
        if mode == "focus" and not focus_skill:
            raise ValueError("focus 模式必须指定 focus_skill")

        self.mode, self.strategy = mode, resolved_strategy
        self.use_llm = use_llm and resolved_strategy != "legacy"
        self.focus_skill, self.focus_args = focus_skill, dict(focus_args or {})
        self.llm = llm or (LLMClient() if (self.use_llm or resolved_strategy == "llm") else None)
        self.min_verified, self.target_goal = min_verified, target_goal
        self.registry = REGISTRY if registry is None else registry
        self.reservations = ReservationBook()
        self._active_material_consumer: Optional[str] = None
        self._void_resume: tuple[PlanDecision, str | None] | None = None
        self.rules = RulePlanner(
            self.registry, ledger=ledger, include_stages=include_stages,
            target_goal=target_goal, telemetry=telemetry, min_verified=min_verified,
            reservations=self.reservations,
            hub_cooldown_s=hub_cooldown_s,
            hub_wake_dist=hub_wake_dist,
            hub_max_restarts=hub_max_restarts,
            recon_interval_s=resolved_recon_interval,
            recon_initial_delay_s=resolved_recon_delay,
            clock=clock,
            read_block=read_block,
        )
        self.on_llm_telemetry, self.on_objective_telemetry = on_llm_telemetry, on_objective_telemetry
        self.review_interval_s = (
            env_float("MC_STRATEGY_REVIEW_S", DEFAULT_STRATEGY_REVIEW_S) if review_interval_s is None else max(0.0, float(review_interval_s))
        )
        self.require_iron = env_bool("MC_STRATEGY_REQUIRE_IRON", False) if require_iron is None else bool(require_iron)
        self.max_seconds, self._clock = max(0.0, float(max_seconds)), clock
        self._started_mono = self._clock()
        self._last_pre_mine_food_scout_at: Optional[float] = None
        self._food_prep: Optional[Skill] = None
        self._pre_mine_wood: Optional[Skill] = None
        self._mine_feedback: tuple[tuple, tuple[str, ...]] | None = None
        self._mine_surface_observer = mine_surface_observer
        self.subgoal_provider = self._subgoal_snapshot if subgoal_provider is None else subgoal_provider
        self.reserve_provider = self._reservation_snapshot if reserve_provider is None else reserve_provider
        self._last_selected_goal_id: Optional[str] = None
        self._held_idle: tuple[str | None, int] = (None, 0)
        self._strategy: StrategyOrchestrator = StrategyOrchestrator(self, clock=self._clock)
        self.rules._campaign_copper_targets = lambda: (obj.goal_id,) if (obj := self.current_objective) else ()
        self._configure_campaign_goal_gates()

    def enable_background_skill_choice(self) -> None:
        if self.mode == "campaign" and self.strategy == "rule" and self.use_llm:
            self._strategy.enable_background_skill_choice()

    @property
    def scheduler(self) -> Optional[DecisionScheduler]: return self._strategy.scheduler
    @property
    def current_objective(self) -> Optional[Objective]: return self._strategy.current_objective
    @current_objective.setter
    def current_objective(self, obj: Optional[Objective]) -> None: self._strategy.current_objective = obj

    @property
    def relog_target_goal(self) -> Optional[str]:
        obj = self.current_objective
        return self._last_selected_goal_id or (obj.goal_id if obj else self.target_goal)

    @property
    def recent_objectives(self) -> deque[ObjectiveRecord]: return self._strategy.recent_objectives

    def set_objective(self, obj: Optional[Objective], *, now: Optional[float] = None) -> None:
        self._strategy.set_objective(obj, now=now)

    def _configure_campaign_goal_gates(self) -> None:
        campaign = self.mode == "campaign"
        strategic = campaign and (self.strategy == "llm" or (self.strategy == "rule" and not self.use_llm))
        autonomous = campaign and not self.target_goal
        self.rules._gate_campaign_tiers = strategic
        self.rules._strategic_landmark_work = strategic and autonomous
        self.rules._set_first_iron_gate(autonomous)

    def release_target_goal(self, state: State, *, stopped_out: bool) -> None:
        self.rules.release_target_goal(state, stopped_out=stopped_out)
        self.target_goal = self._last_selected_goal_id = None
        self.mode = "campaign"
        self._configure_campaign_goal_gates()
        self.set_objective(None)  # Also invalidate model work from the focused planning context.

    def rule_objective(self, state: State, *, exclude_goals: Collection[str] = (), now: Optional[float] = None) -> Optional[Objective]:
        return self._strategy.rule_objective(state, exclude_goals=exclude_goals, now=now)

    def build_context(self, state: State, **kwargs: Any) -> DecisionContext:
        return self._strategy.build_context(state, **kwargs)

    def _subgoal_snapshot(self, state: State) -> dict[str, Any]:
        eval_all = getattr(subgoals_mod, "evaluate_all_subgoals", None)
        if callable(eval_all):
            try:
                evaluated = eval_all(state, reservations=self.reservations)
            except TypeError:
                evaluated = eval_all(state)
            if isinstance(evaluated, Mapping):
                return dict(evaluated)

        st = state.snapshot()
        dim = str(st.get("dimension") or "overworld")
        memo = memo_for(state)
        stations = memo.query("station", dimension=dim)
        station_names = {e.block for e in stations if e.block}
        has_table = (
            state.count("crafting_table") > 0
            or "crafting_table" in station_names
            or has_known_table(st.get("pos"))
        )
        has_furnace = state.count("furnace") > 0 or "furnace" in station_names
        structures = memo.query("structure", dimension=dim)
        landmark_tags = sorted({e.tag for e in structures if e.tag})
        has_portal = (
            any(e.tag == "ruined_portal" for e in structures)
            or bool(memo.query("obsidian", dimension=dim))
        )
        hostile = st.get("nearest_hostile")
        if isinstance(hostile, Mapping) and hostile:
            safe_enc = subgoals_mod.safe_encounter(
                state,
                hostile,
                str(hostile.get("name") or "hostile"),
                dimension=dim,
                retreat_safe=not state.in_safe_mode,
                min_health=12.0,
            )
        else:
            safe_enc = bool(
                not state.in_safe_mode
                and float(st.get("health", 20)) >= 12.0
                and not any(st.get(h) for h in ("in_lava", "in_water", "submerged", "on_fire"))
            )
        return {
            "item_available": {
                item: item_available(state, item, count, allocatable=self.reservations.available(state, item))
                for item, count in (("iron_ingot", 3), ("diamond", 4), ("wheat_seeds", 3))
            },
            "tool_ready": {tier: tool_ready(state, "pickaxe", tier, 1) for tier in ("iron", "diamond")},
            "station_ready": {"crafting_table": has_table, "furnace": has_furnace},
            "landmark_reachable": landmark_tags if landmark_tags else False,
            "safe_encounter": safe_enc,
            "active_portal": has_portal,
        }

    def _reservation_snapshot(self, state: State) -> dict[str, Any]:
        return {
            "有效": self.reservations.observe(state) and not state.inventory_dirty,
            "账项": [f"{r.item}×{r.count}({r.mode})" for r in self.reservations.entries],
        }

    def release_skill_materials(self) -> None:
        if self._active_material_consumer is not None:
            self.reservations.release(self._active_material_consumer)
            self._active_material_consumer = None

    def abandon_goal(self, goal_id: Optional[str], *, state: Optional[State] = None) -> bool:
        return self.rules.abandon_goal(goal_id, state=state)

    def clear_tactical_cooldowns(
        self, state: State, goal_id: Optional[str] = None, *, include_relocate: bool = False
    ) -> list[str]:
        return self.rules.clear_tactical_cooldowns(state, goal_id=goal_id, include_relocate=include_relocate)

    def make_relocate_skill(self, state: State, *, minimum_distance: float = 0.0) -> Optional[Skill]:
        return self.rules.make_relocate_skill(state, minimum_distance=minimum_distance)

    def plan_relog_cover(self, state: State) -> Optional[Skill]:
        return self.rules._choose_local_cover(state, before_relog=True)

    def set_cooldown_stalled(self, stalled: bool) -> None:
        self._strategy.set_cooldown_stalled(stalled)

    def plan_relog_escape(self, state: State) -> Optional[PlanDecision]:
        return self.rules._choose_safety_escape(state, relog_reason="重连后原区块仍有主动敌怪")

    def record_close_hurt_receipt(self, state: State, extra: dict) -> None:
        self.rules.record_close_hurt_receipt(state, extra)

    def reset_close_fight(self) -> None:
        self.rules.reset_close_fight()

    def record_environment_block(
        self, skill: Skill, error: EnvBlocked, state: State, *, elapsed_s: Optional[float] = None,
    ) -> None:
        self.release_skill_materials()
        if (self._strategy.records_side_attempt(skill.name)
                and not brake_ledger.temporary_worksite_failure(str(error), error)):
            self._strategy.on_skill_outcome(skill.name, ok=False, elapsed_s=elapsed_s or 0.0)
            if (isinstance(error, LandmarkRouteBlocked) and error.wake_on == "chunk_moved"
                    and landmark_route_cooling(state, state.st, error.label, memo_for(state))):
                # The shared anchor/region TTL applies to all goals on this route, even without movement.
                card_hit("C-1082", f"{error.label} 地标失败只用共享路线冷却，不再要求换区块")
                self._last_selected_goal_id = self.rules._last_selected_goal_id = None
                return
        self.rules.record_environment_block(skill, error, state, elapsed_s=elapsed_s)
        self._last_selected_goal_id = None
        if skill is self._pre_mine_wood:
            self._pre_mine_wood = None
        if skill is self._food_prep:
            self._food_prep = None

    def record_session_interruption(self, skill: Skill, *, elapsed_s: float) -> None:
        # Defer optional construction without charging the interrupted goal or cooling the skill.
        self.rules._day_shelter.finish_attempt(
            skill.name, False, elapsed_s, self.rules.completed_advancements, self.rules.active_goals,
            skill=skill, session_interrupted=True,
        )

    def blocked_targets(self, state: State, target_goals: Any, *, refresh: bool = True) -> dict[str, EnvBlocked]:
        return self.rules.blocked_targets(state, target_goals, refresh=refresh)

    def record_skill_outcome(
        self, skill_name: str, *, ok: bool, elapsed_s: float = 0.0,
        completed_advs: Collection[str] = (), count_for_stop_loss: bool = True,
    ) -> None:
        self.release_skill_materials()
        if self._food_prep is not None and skill_name == self._food_prep.name:
            self._food_prep = None
            count_for_stop_loss = False
        if (wood := self._pre_mine_wood) is not None and skill_name == wood.name:
            self._pre_mine_wood = None
            if not ok:
                # 保留引擎的普通冷却，寻路连败的延长冷却最多 30 秒。
                remaining = skill_base._COOLDOWN.get(wood._fail_key(), 0.0) - time.time()
                if remaining > _PRE_MINE_WOOD_MAX_BACKOFF_S:
                    wood.mark_failed(cooldown_s=_PRE_MINE_WOOD_MAX_BACKOFF_S)
            self.rules.completed_advancements.update(completed_advs)
            return  # 行前补给不消耗采矿目标的失败次数或技能时间。
        if skill_name == ReturnToSurface.name:
            self.rules.completed_advancements.update(completed_advs)
            self._last_selected_goal_id = self.rules._last_selected_goal_id = None
            return
        if self._last_selected_goal_id and self.rules._last_selected_goal_id is None:
            self.rules._last_selected_goal_id = self._last_selected_goal_id
        side_attempt = self._strategy.records_side_attempt(skill_name)
        self.rules.record_skill_outcome(
            skill_name, ok=ok, elapsed_s=elapsed_s, completed_advs=completed_advs,
            count_for_stop_loss=count_for_stop_loss and not side_attempt,
        )
        if self.strategy != "legacy":
            self._strategy.on_skill_outcome(
                skill_name, ok=ok, elapsed_s=elapsed_s, count_for_stop_loss=count_for_stop_loss,
            )
        self._last_selected_goal_id = None

    def side_trip_interrupt(self, state: State, decision: PlanDecision) -> Optional[str]:
        return self._strategy.side_trip_interrupt(state, decision)

    def _select_legacy_skill_llm(self, state: State, recent_failures: list[str]) -> PlanDecision:
        from .strategy_async import select_legacy_skill_llm
        return select_legacy_skill_llm(self, state, recent_failures)

    def _select_focus(self, state: State) -> PlanDecision:
        assert self.focus_skill is not None
        self.rules.refresh_environment_blocks(state)
        st = state.snapshot()
        refuge = shelter_at_stance(state, st)
        if (state.respawn_corpse is not None or night_respawn_eligible(state)
                or (refuge is not None and (refuge.get("kind") == BURY_MODE or refuge.get("stalled_recovery")))):
            if (survival := self.rules.choose_urgent_survival_or_safe_mode(state)) is not None:
                self._last_selected_goal_id = self.rules._last_selected_goal_id = None
                return survival
        if refuge is None:
            entry = self.rules._choose_unsettled_shelter(state, st, read_block=self.rules._read_block, allow_entry=False)
            if entry is not None:
                self._last_selected_goal_id = self.rules._last_selected_goal_id = None
                return entry
        self._last_selected_goal_id = self.target_goal if (self.target_goal in self.rules.ledger_map) else None
        if (escape := self.rules._choose_safety_escape(state, close_only=True)) is not None:
            self._last_selected_goal_id = None
            return escape
        if state.in_safe_mode:
            return _safe_mode_idle(state, f"safe_mode 冷却中（{state.safe_mode_remaining:.0f}s）")
        if getattr(state, "safety_intent", None) and "emergency_escape" in self.registry:
            esc = self.rules._choose_safety_escape(state)
            if esc is not None:
                return esc
        if (brake := self.rules._choose_brake_response(state)) is not None:
            self._last_selected_goal_id = self.rules._last_selected_goal_id = None
            return brake
        if self.rules.brake_blocks(self.focus_skill, state):
            return PlanDecision(None, "idle", f"focus 技能 {self.focus_skill} 因同因连撞暂不可用")
        cls = self.registry.get(self.focus_skill)
        if cls is not None and not skill_choice.meets_verification(cls, self.min_verified):
            return PlanDecision(None, "idle", f"focus 技能 {self.focus_skill} 需要 verified={self.min_verified}，当前为 {cls.verified}")
        skill = make(self.focus_skill, self.focus_args, registry=self.registry)
        if (environment := self.rules.environment_block(skill.cooldown_key(state))) is not None:
            return PlanDecision(None, "idle", f"focus 技能环境挂起: {environment}")
        if reason := type(skill).blocked(state):
            return PlanDecision(None, "idle", f"focus 技能前置未满足: {reason}")
        if skill.is_cooling(state):
            return PlanDecision(
                None, "idle", f"focus 目标 {skill.goal} 冷却中",
                cooldown_blocked=True, blocked_goal_id=self.target_goal,
                cooldown_remaining_s=max(0.0, skill_base._COOLDOWN.get(skill.cooldown_key(state), 0.0) - time.time()),
            )
        if not skill.can_start(state):
            return PlanDecision(None, "idle", f"focus 技能参数 {self.focus_args} 当前不可启动")
        if not self.rules._materials_ready(skill, state):
            return PlanDecision(None, "idle", "技能所需物资不足、已被预留或库存待刷新")
        return PlanDecision(skill, "focus", f"定向验收 {skill}")

    def _pre_mine_surface_status(
        self, state: State, skill: Skill, *, fuel_resupply: bool = False,
    ) -> Optional[Mapping[str, Any]]:
        if (self.mode != "campaign" or skill.args.get("collect_only")
                or (self.target_goal and skill.name != "mine_diamond")):
            return None
        if isinstance(skill, SmeltIron) and skill.has_furnace_work(state) and not fuel_resupply:
            return None
        if is_daytime(state) is not True:
            return None
        st = state.snapshot()
        if is_night_shelter_window(st) or not hostile_clear(st, 12.0) or not _at_overworld_mine_surface(state, st):
            return None
        return st

    def _apply_pre_mine_food_gate(self, state: State, choice: PlanDecision) -> PlanDecision:
        """白天地表首铁可直通；缺粮时优先补给，避免找不到食物就罚站。"""
        skill = choice.skill
        if skill is None:
            return choice
        force_wide = self.rules._food_search.needs_wide_search(state)
        ordinary_retry = force_wide and isinstance(skill, GatherFood) and skill.attempted_scope == GatherFood.goal
        if not ordinary_retry and not food_sensitive_departure(skill, state):
            return choice
        st = state.snapshot()
        if daytime_food_shortage(state, st, force_wide=force_wide):
            if (choice.safety_escape or choice.mine_recovery or (choice.environment_recovery and not ordinary_retry)
                    or (not ordinary_retry and critical_food_shortage(state)
                        and not food_sensitive_departure(skill, state, critical=True))):
                return choice
            if (meal := choose_day_food(self.rules, state, st)) is not None:
                return replace(meal, objective=choice.objective, objective_source=choice.objective_source,
                               objective_trigger=choice.objective_trigger)
            if ordinary_retry:
                return replace(choice, skill=None, source="idle", reason="宽域补粮和备选食源暂不可用，短期复核",
                               objective_deferred=True, idle_wake_on=FOOD_RECHECK_WAKE,
                               cooldown_remaining_s=FOOD_RECHECK_S, blocked_goal_id=GatherFood.name)
            return choice
        if (self.mode == "campaign" and skill.name != "mine_stone"
                and not (choice.safety_escape or choice.mine_recovery or choice.environment_recovery)):
            dusk = in_dusk_food_window(st)
            if ((dusk or is_daytime(state) is True and not is_night_shelter_window(st))
                    and (prep := choose_food_prep(self.rules, state, st, dusk=dusk, departing=True)) is not None):
                return replace(
                    prep, objective=choice.objective, objective_source=choice.objective_source,
                    objective_trigger=choice.objective_trigger,
                )
        if skill.name not in ("smelt_iron", "mine_diamond"):
            return choice
        st = self._pre_mine_surface_status(state, choice.skill)
        if st is None:
            return choice
        if day_food_opportunistic(state, st):
            card_hit("C-1380", "白天血食足，保留原作业，不为行前食物底仓盲搜")
            return choice
        food = float(st.get("food", 20))
        hp = float(st.get("health", 20))
        if choice.skill.name == "mine_diamond" and diamond_survival_ready(state, hp):
            return choice
        if (choice.skill.name == "smelt_iron" and self.rules.first_iron_rush(state)
                and not first_iron_needs_food(food, hp)):
            if _needs_surface_food(food, hp) or self.rules._has_first_iron(state):
                card_hit("C-372", "首镐前血食达标，跳过采铁前补粮")
            return choice
        if choice.skill.name == "smelt_iron" and not _needs_surface_food(food, hp) and not self.rules._has_first_iron(state):
            return choice
        restore = effective_food_restore(state)
        if restore >= 8:
            return choice

        if choice.skill.name == "smelt_iron" and food >= 14:
            first_iron = (
                "minecraft:story/smelt_iron" not in self.rules.completed_advancements
                or not state.count("iron_pickaxe")
            )
            if (first_iron and hp >= 16) or state.count("bread") or state.count("wheat") >= 3:
                return choice
            if self.rules._try_make("catch_fish", {}, state) is not None and any(
                eye_to_block_dist(st, site.pos) <= 16 for site in memo_for(state).query("water")
            ):
                return choice

        gf = self.rules._try_make(
            "gather_food", {"target_restore": TWO_DAY_FOOD_RESTORE, "cook": True, "hunt": True}, state,
        )
        if gf is not None:
            return PlanDecision(gf, "rule", f"下矿前食物底仓不足(有效={restore}<8)，白天先在地表补粮")

        now = self._clock()
        last_scout = self._last_pre_mine_food_scout_at
        if (
            (last_scout is None or now - last_scout >= 600.0)
            and any(state.count(s) for s in _SURVIVAL_SWORDS)
            and self.rules.environment_block("survival:gather_food") is not None
        ):
            sc = self.rules._try_make("scout_island", {"radius": 12}, state)
            if sc is not None:
                if (ocean := self.rules._choose_ocean_departure(state, allow_islet_recovery=True)) is not None:
                    self._last_selected_goal_id = self.rules._last_selected_goal_id = None
                    card_hit("C-732", "下矿前寻粮短探将离开孤台，改派离岛寻岸")
                    return ocean
                self._last_pre_mine_food_scout_at = now
                return PlanDecision(sc, "rule", f"下矿前食物底仓不足(有效={restore}<8)，短程外迁寻粮（600s 内一次）")
        # 没有可派发的补粮动作时保留原计划；在这里返回 idle 不会触发脱困。
        return choice

    def _apply_pre_mine_wood_gate(self, state: State, choice: PlanDecision) -> PlanDecision:
        if choice.skill is None or choice.skill.name not in _PRE_MINE_WOOD_SKILLS:
            return choice
        fuel_short = (mine_fuel_log_shortfall(state) if not state.inventory_dirty and iron_pick_count(state)
                      and choice.skill.name in ("mine_diamond", "smelt_iron")
                      and not (isinstance(choice.skill, SmeltIron) and has_active_iron_lease(state)) else 0)
        if self._pre_mine_surface_status(state, choice.skill, fuel_resupply=bool(fuel_short)) is None:
            return choice
        is_diamond = choice.skill.name == "mine_diamond"
        axe = None
        axe_ready = False
        fuel_only = False
        if fuel_short and choice.skill.name == "smelt_iron" and choice.skill.has_furnace_work(state):
            name, args, deficit = "gather_wood", {"count": fuel_short}, 0
            fuel_only = True
            reason = "炼铁前先补四块原木或八个煤的燃料底仓"
        elif is_diamond:
            supply = diamond_departure_supply(state)
            if supply is None and not fuel_short:
                return choice
            fuel_only = supply is None
            name, args = supply or ("gather_wood", {"count": fuel_short})
            reason = "深钻行前先备四原木等量木料及随身工作台"
            budget = 16 if state.count("crafting_table") else 20
            deficit = budget - 4 * total_logs(state) - total_planks(state) - state.count("stick")
        else:
            logs = pre_mine_wood_equivalent(state.count)
            if logs >= PRE_MINE_LOG_EQUIV and not fuel_short:
                return choice
            iron_rush = self.rules.first_iron_rush(state)
            if iron_rush and choice.skill.name == "mine_stone" and starter_pick_wood_ready(state):
                card_hit("C-372", "先采开局圆石，采铁木料等石斧")
                return choice
            shortfall = max(0, PRE_MINE_LOG_EQUIV - logs)
            fuel_only = not shortfall
            axe_ready = iron_rush and has_starter_axe(state)
            if iron_rush and choice.skill.name == "smelt_iron" and not axe_ready:
                axe = self.rules._try_make("craft_gear", {"item": "stone_axe"}, state)
            name, args = "gather_wood", {"count": shortfall if axe_ready else min(4, shortfall)}
            reason = f"下矿前木料不足 ({logs}/{PRE_MINE_LOG_EQUIV} 等效原木)，先在地表补木"
            deficit = 4 * shortfall - total_planks(state) % 4
        if choice.low_food_local_work and total_logs(state) >= opening_window.OPENING_LOGS:
            card_hit("C-1591", f"本地 {choice.skill.name} 已有开局原木，跳过下矿行前补木")
            return choice
        if name == "gather_wood" and fuel_short:
            args = {**args, "count": max(fuel_short, args["count"])}
            reason = "下矿或炼铁前先补四块原木或八个煤的燃料底仓"
        stored = None
        if name == "gather_wood" and memo_for(state).has_chest_stock(dimension=state.world_scope()[0]):
            if fuel_short:
                stored = self.rules._chest_supply(state, mine_fuel_stock_requests(state, fuel_short))
            if stored is None and deficit > 0:
                stored = self.rules._chest_supply(state, wood_requests(state, deficit))
        supply_skill, _, cooldown = ((stored or axe, "", None) if stored or axe
                                     else self.rules._diagnose_skill(name, args, state))
        if supply_skill is None and cooldown is None:
            return choice  # 环境挂起等无法补料的情况仍可推进采矿。
        if fuel_only and cooldown is not None:
            return choice  # A failed optional reserve trip must not veto burning the available planks.
        surface = self._mine_surface_observer(state) if self._mine_surface_observer is not None else None
        if surface is not True:
            if surface is False:
                card_hit("C-267", "站位仍在矿道，跳过预防性补木并保留原采矿决策")
            return choice
        self._last_selected_goal_id = self.rules._last_selected_goal_id = None
        if stored is not None:
            if fuel_short:
                card_hit("C-1234", f"燃料底仓不足，先就地取箱补给 {stored.args}")
            return replace(choice, skill=stored, source="rule", routine_fallback=False, reason="从附近箱子补齐下矿木料")
        if axe is not None:
            card_hit("C-372", "采铁前先就地制斧，再补下矿木料")
            return replace(choice, skill=axe, source="rule", reason="先合成石斧再补下矿木料")
        if cooldown is not None:
            # 不标为采矿目标冷却，避免引擎放弃目标或提前解除补木退避。
            retry = "地表补木" if name == "gather_wood" else "合成随身工作台"
            return replace(choice, skill=None, source="idle", reason=f"下矿前等待重新尝试{retry}",
                           idle_wake_on="pre_mine_supply_retry", cooldown_remaining_s=cooldown)
        work = replace(choice, skill=supply_skill, source="rule", routine_fallback=False, reason=reason)
        if name == "gather_wood":
            if (ocean := self.rules._choose_ocean_departure(state, allow_islet_recovery=True)) is not None:
                card_hit("C-732", "下矿前补木将离开孤台，改派离岛寻岸")
                return ocean
            work = self.rules._gate_surface_dispatch(state, work)
            if work.skill is not supply_skill:
                return work
            self._pre_mine_wood = supply_skill
            if fuel_short:
                card_hit("C-1234", f"燃料底仓不足，先补 {args['count']} 块原木再下矿或炼铁")
            if axe_ready and args["count"] > 4:
                card_hit("C-372", "石斧到手，一趟补齐采铁木料")
        if is_diamond:
            card_hit("C-475", f"确认地表下钻前派发 {name} {args}")
        return work

    def _latch_mine_failure(self, state: State, failures: list[str]) -> None:
        scope = state.world_scope(), state.st.get("server")
        snapshot = scope, tuple(failures)
        previous, self._mine_feedback = self._mine_feedback, snapshot
        if failures and snapshot != previous and (previous is None or previous[0] == scope):
            latest = failures[-1]
            if not latest.startswith(f"{ReturnToSurface.name}:") and _reports_unreturned_underground(latest):
                remember_underground(state)

    def brake_main_path(self, decision: PlanDecision, state: State) -> bool:
        skill = decision.skill
        if skill is None or decision.objective_deferred or decision.environment_recovery or decision.safety_escape:
            return False
        if decision.source == "focus":
            return skill.name == self.focus_skill
        gid = self.rules._last_selected_goal_id or self._last_selected_goal_id or decision.goal_work_for
        goal = self.rules.ledger_map.get(gid)
        return goal is not None and goal.for_state(state).skill == skill.name

    def _choose_idle_filler(self, state: State, idle: PlanDecision, *, immediate: bool = False) -> Optional[PlanDecision]:
        wake = idle.idle_wake_on
        recovery_hold = wake in HEALTH_RECOVERY_WAKES
        if (self.mode != "campaign" or self.target_goal or idle.skill is not None or idle.safety_escape
                or idle.stop_episode or not (recovery_hold or wake in
                (None, "day", "cooldown", HELD_LOOP_WAKE, MINE_RETURN_WAKE, MINE_RETRY_WAKE, ROUTINE_EXPLORE_WAKE))):
            return None
        if wake == HELD_LOOP_WAKE and not immediate:
            return None  # Held-loop planning already tried the filler against its exclusion set.
        if wake == MINE_RETRY_WAKE and idle.blocked_goal_id in PORTAL_CHAIN_GOALS:
            return None  # Preserve the local obsidian retry deadline.
        if immediate and wake not in (None, "cooldown", HELD_LOOP_WAKE):
            # 有明确冷却期限的等待可以派安全短工；避险/天光/矿道等待保留各自的唤醒逻辑。
            return None
        remaining = idle.cooldown_remaining_s
        if remaining is not None and remaining < FILLER_MIN_COOLDOWN_S:
            if remaining >= 1.0:
                card_hit("C-795", "主线剩余冷却不足 8 秒，保留原调度")
            return None
        if remaining is None and wake is None and not idle.env_stalled and not immediate:
            card_hit("C-831", "没有冷却期限或挂起信号，瞬时空档不派填充")
            return None
        skill = choose_idle_work(self.rules, state, night_hold=wake == "day", recovery_hold=recovery_hold,
                                 immediate=immediate)
        if skill is None:
            return None
        return PlanDecision(skill, "idle_filler", idle.reason, objective_deferred=True, filler=True, idle_wake_on=wake,
                            cooldown_remaining_s=idle.cooldown_remaining_s)

    def _gate_dispatch(self, state: State, choice: PlanDecision) -> PlanDecision:
        choice = self.rules._gate_surface_dispatch(state, choice)
        return self._apply_pre_mine_wood_gate(state, self._apply_pre_mine_food_gate(state, choice))

    def _resolve_held_loop(self, state: State, choice: PlanDecision, recent_failures: list[str]) -> PlanDecision:
        def blocked_goal(decision: PlanDecision) -> str | None:
            if decision.skill is None or decision.safety_escape or decision.objective_deferred:
                return None
            for gid in (getattr(decision.objective, "goal_id", None), decision.goal_work_for,
                        self._last_selected_goal_id, decision.skill.goal):
                if gid in held:
                    return gid
            return None

        control = self.rules.breakout
        now = self._clock()
        held = control.held_goals(now) if control is not None and choice.skill is not None else ()
        if not held or (gid := blocked_goal(choice)) is None:
            self._held_idle = None, 0
            return choice

        self._last_selected_goal_id = self.rules._last_selected_goal_id = None
        card_hit("C-1352", "回环目标解绑，短冷却期间允许安全填充")
        if self._strategy.drop_held_objective(state, now=now):
            choice = self._gate_dispatch(state, self._select_skill(state, recent_failures))
            now = self._clock()
            held = control.held_goals(now)
            if (gid := blocked_goal(choice)) is None:
                self._held_idle = None, 0
                return choice

        idle = PlanDecision(None, "idle", "同因回环目标暂挂起", objective_deferred=True,
                            idle_wake_on=HELD_LOOP_WAKE, blocked_goal_id=gid,
                            cooldown_remaining_s=control.goal_hold_remaining(gid, now))
        if (filler := self._choose_idle_filler(state, idle, immediate=True)) is not None:
            if filler.skill.goal not in held and filler.skill.name not in held:
                self._held_idle = None, 0
                card_hit("C-1534", "同因回环目标暂挂起，改派安全填充短工")
                return filler

        last_gid, count = self._held_idle
        count = count + 1 if last_gid == gid else 1
        self._held_idle = gid, count
        if count >= 3 and self.mode == "campaign" and not self.target_goal:
            # An empty menu may gain a viable goal before the hold expires.
            if count % 3 == 0:
                card_hit("C-1578", "回环挂起超过 45 秒，强制换目标")
                blocked_obj = choice.objective or self.current_objective
                excluded = held | {blocked_obj.goal_id} if blocked_obj is not None else held
                if (alternate := self._strategy.reselect_held_loop(state, excluded, now=now)) is not None:
                    alternate = self._gate_dispatch(state, alternate)
                    if blocked_goal(alternate) is None and (
                        alternate.skill is not None or alternate.safety_escape or alternate.stop_episode
                    ):
                        self._held_idle = None, 0
                        return alternate
            self._last_selected_goal_id = self.rules._last_selected_goal_id = None
            if (work := choose_held_loop_work(self.rules, state, held)) is not None:
                self._held_idle = None, 0
                card_hit("C-1578", "回环挂起时派生产短工")
                return replace(idle, skill=work, source="idle_filler", filler=True,
                               reason=f"回环挂起时派生产短工：{work.name}")
            idle.reason = "同因回环重选后暂无安全作业"

        idle.reason += f"：{gid}（剩余冷却 {idle.cooldown_remaining_s:.1f}s）"
        return idle

    def select(self, state: State, recent_failures: list[str]) -> PlanDecision:
        self._food_prep = None
        self._pre_mine_wood = None
        self.rules._wood_stock_pending = None
        self.rules._day_shelter.attempt = None
        bind_reservation_book(state, self.reservations)
        self.release_skill_materials()
        if not self.reservations.observe(state) and not state.inventory_dirty:
            self.reservations.reset(state)
        slots = _camp_plan.empty_slot_count(state)
        if (slots is not None and slots <= PRESSURE_SLOTS and not state.inventory_dirty
                and not self.reservations.stale and self.reservations.entries):
            if (_mining_or_craft_skill(self.focus_skill or "") if self.mode == "focus" else any(
                _mining_or_craft_skill(goal.skill) and goal.id not in self.rules._abandoned_goals
                and not is_prereq_satisfied(goal, state, self.rules.completed_advancements)
                for goal in self.rules.active_goals
            )):
                self.reservations.trim_background_shelter_stock()
        _camp_plan.observe_camp_advancements(state, self.rules.completed_advancements)
        self._latch_mine_failure(state, recent_failures)
        choice = self._gate_dispatch(state, self._select_skill(state, recent_failures))
        choice = self._resolve_held_loop(state, choice, recent_failures)
        if (choice.skill is None and choice.idle_wake_on != HELD_LOOP_WAKE
                and (choice.objective or choice.objective_trigger or (self.scheduler and self.scheduler.has_pending()))):
            if (filler := self._choose_idle_filler(state, choice, immediate=True)) is not None:
                card_hit("C-1343", "原 C-1315：目标无战术技能或模型仍在后台，立即派生产性短工")
                choice = replace(
                    filler, work_budget_s=8.0, objective=choice.objective,
                    objective_source=choice.objective_source, objective_trigger=choice.objective_trigger,
                )
        if choice.mine_recovery:
            self._pre_mine_wood = None
            self._last_selected_goal_id = self.rules._last_selected_goal_id = None
        if choice.objective_deferred and choice.skill is not None and choice.skill.name in ("gather_food", "eat_food"):
            self._food_prep = choice.skill
            self._last_selected_goal_id = self.rules._last_selected_goal_id = None
            self._strategy._objective_skill_name = None
        if choice.skill is not None:
            self.rules._idle_unstick_since = None
        # 异步技能可替换 routine_fallback；只给实际选中的补库存实例记账。
        if (pending := self.rules._wood_stock_pending) is not None and choice.skill is not pending[0]:
            self.rules._wood_stock_pending = None
        if isinstance(choice.skill, SmeltIron):
            choice.skill.allow_copper_handoff &= not self.rules.copper_target_goals()
            if choice.skill.allow_copper_handoff and state.count("raw_copper") and self.rules.first_iron_rush(state):
                choice.skill.allow_copper_handoff = False
                card_hit("C-372", "首镐前不接续铜炉")
        # Only log the selected substitute after all strategy and departure gates, never while probing menus.
        if (choice.source == "rule" and choice.skill is not None and choice.skill.name == "manage_camp_chest"
                and choice.skill.args["mode"] == "withdraw" and (item := choice.skill.args.get("item"))):
            count = choice.skill.args["count"]
            if source := next(withdraw_requests(state, {item: count}), None):
                _, _, cell, amount = source
                distance = eye_to_block_dist(state.st, cell)
                card_hit("C-1143", f"派发取箱补料 {item} ×{amount}（随身目标 {count}），箱位 {cell}，眼距 {distance:.1f} 格")
        if (self.target_goal and choice.source == "llm" and choice.skill is not None
                and choice.skill.name in (ScoutIsland.name, SurveyIsland.name) and (
                    choice.environment_recovery or (
                        self.rules.blocked_targets(state, self.target_goal, refresh=False)
                        and not self.rules._rank(state)
                    )
                )):
            if (stop := self.rules._focused_relocation_stop()) is not None:
                return stop
            choice.environment_recovery = True
            self.rules._mark_focused_relocation(choice)
        if choice.skill is None or not (plan := _material_plan(choice.skill, state)):
            return choice
        consumer = f"{self._last_selected_goal_id or 'skill'}:{choice.skill.goal}"
        if not self.reservations.reserve_plan(
            state, consumer, plan, for_pick=_uses_pick_reserve(choice.skill),
            craft_item=choice.skill.args["item"] if choice.skill.name == "craft_iron_gear" else None,
        ):
            return replace(choice, skill=None, source="idle", reason="技能所需物资不足、已被预留或库存待刷新")
        self._active_material_consumer = consumer
        return choice

    def retry_void_interruption(self, decision: PlanDecision) -> None:
        # Re-select focused scouting after a void interruption without charging the completed-move budget.
        if not (decision.safety_escape or decision.filler or decision.focused_env_relocation):
            self._void_resume = decision, self._last_selected_goal_id

    def _select_skill(self, state: State, recent_failures: list[str]) -> PlanDecision:
        if self.rules.breakout is not None and self.rules.breakout.pending_level(self._clock()) is not None:
            urgent = self.rules.choose_urgent_survival_or_safe_mode(state)
            if urgent is not None:
                self._last_selected_goal_id = None
                return urgent
            if (remedy := choose_breakout(self.rules, state)) is not None:
                self._last_selected_goal_id = None
                return remedy
        if state.get_in_wall() is not None:
            if (escape := self.rules.choose_urgent_survival_or_safe_mode(state)) is not None:
                return escape
            if state.get_in_wall() is not None:
                return PlanDecision(None, "idle", "复核窒息状态", safety_escape=True)
        if state.has_contact_fire() or mine_exit_recovery_active(state):
            self._last_selected_goal_id = self.rules._last_selected_goal_id = None
            recovery = self.rules.choose_urgent_survival_or_safe_mode(state)
            if recovery is not None:
                return recovery
        if is_underground(state) and (self.mode == "focus" or (self.strategy == "rule" and self.use_llm)):
            recovery = (self.rules.choose_urgent_survival_or_safe_mode(state)
                        or self.rules._required_surface_return(state, allow_pickaxe_prep=self.mode != "focus"))
            recovery = recovery or self.rules._choose_diamond_resume(state, sealed=state.is_in_sealed_shelter())
            if recovery is not None:
                return recovery
            if self.mode == "focus" and self.focus_skill in _SURFACE_SKILLS:
                if self.focus_skill in _SURFACE_TRIP_SKILLS:
                    card_hit("C-1161", f"地下定向任务 {self.focus_skill} 先返表")
                return self.rules._choose_surface_return(state, f"{self.focus_skill} 需要地表站位")
        if self._void_resume is not None:
            if (urgent := self.rules.choose_urgent_survival_or_safe_mode(state)) is not None:
                return urgent
            decision, goal = self._void_resume
            self._void_resume = None
            old = decision.skill
            if self.registry.get(old.name) is type(old):
                skill = self.rules._try_make(old.name, old.args, state)
                if skill is not None:
                    self._last_selected_goal_id = self.rules._last_selected_goal_id = goal
                    return replace(decision, skill=skill, reason="低伤落地后从新观察重新开始")
        if self.mode == "focus":
            return self._select_focus(state)
        if self.strategy == "legacy":
            dec = self.rules.choose(state)
            self._last_selected_goal_id = self.rules._last_selected_goal_id
            return dec
        if self.strategy == "rule" and self.use_llm:
            if self.scheduler is not None:
                from .strategy_async import select_background_skill_menu

                return select_background_skill_menu(self._strategy, state, recent_failures)
            return self._select_legacy_skill_llm(state, recent_failures)
        return self._strategy.select(state, recent_failures)
