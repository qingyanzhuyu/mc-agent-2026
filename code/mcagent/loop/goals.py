"""目标台账与性价比依赖解析器（对应 docs/09 判据表与 docs/11 任务性价比分层）。

核心职责（遵循 AGENTS.md §9.3 一文件一职责）：
1. 用纯数据 `GoalSpec` 声明每个阶段目标的分值、前置依赖、负责技能、完成判据（服务端进度 + 背包代理双轨）、
   单轮止损线（`budget_s` / `max_fails_per_ep`）、晋级阶段（`draft` -> `candidate` -> `graduated` -> `live`）
   及自动修单收窄白名单（`editable_files`）。
2. 提供无副作用的状态评估与链路性价比（`path_score / path_cost`）排序函数，让 `RulePlanner` 与
   `CampaignPlanner` 无需手写冗长 `if-else` 即可按实测/估算成本自动推进，并严格兼容 `keepInventory` 开/关。
3. 严守单候选目标纪律（同一时刻最多 1 个 `stage == "candidate"`），确保挂机优化的分数与耗时变化可精确归因。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from ..cardhit import card_hit
from ..runtime import Replan, State, has_equipped_armor
from ..skills import REGISTRY, bind_args
from ..skills import nether_open
from ..skills.combat import _HUNT_DISTANCE
from ..skills.combat_materials import AMMO, ARROWS, craftable_arrow_ready, crossbow_shot_ready, crossbow_wood_ready
from ..skills.combat_scene import SKELETONS
from ..skills.diamond import DIAMOND_ARMOR_ORDER, DIAMOND_MAX_ATTEMPT_S, _already_has_gear, diamond_mining_supplied
from ..skills.enchant import known_enchanting_table
from ..skills.enchant_lapis import GatherEnchantLapis
from ..skills.expedition import VILLAGE_TRAVEL_RADIUS, OverworldExpedition
from ..skills.furnace_lease import lease_book_for
from ..skills.iron_gear import (
    IRON_ARMOR_REINFORCEMENT, first_iron_helmet_due, iron_armor_slot_protected,
    iron_pick_lost, next_iron_armor, opening_iron_armor,
)
from ..skills.items import STONE_OR_BETTER_PICKS, bare, best_pickaxe, first_armor_trim_template
from ..skills.mine_return import is_in_known_mine, mine_pick_prep_item
from ..skills.nether_cast import cast_supplied
from ..skills.nether_cast_access import lava_anchors
from ..skills.nether_gold import in_nether, wearing_gold_armor
from ..skills.nether_mining import _durable_pick, obsidian_water_prep_needed, obsidian_work_hint
from ..skills.nether_portal import cast_scaffold, nether_preflight_ready
from ..skills.nether_site import portal_igniter
from ..skills.night_shelter import hostile_clear, is_night_shelter_window, safe_for_night_work
from ..skills.pick_budget import (
    BUCKET_KIT_ITEMS, BUCKET_KIT_SIZE, bucket_kit_priority, iron_pick_count, iron_pick_replacement_urgent,
)
from ..skills.recipes import RECIPES
from ..skills.ruined_portal import ruined_portal_site
from ..skills.side_glass import glass_lease_state
from ..skills.sightline import block_cell, block_center, eye_to_block_dist, feet_pos
from ..skills.surface_return import is_underground
from ..skills.stronghold import known_end_entry
from ..skills.string_gather import string_source_observed
from ..skills.strider_supply import strider_rod_supplied, strider_saddle_supplied
from ..skills.survival_camp import (
    _can_sleep_now, bed_planks_available, bed_preparation, can_shear_for_bed, dusk_bed_target, has_existing_bed,
    known_bed_for_sleep, needs_wool_for_bed, plan_wool_dyeing, same_color_wool_count,
)
from ..skills.survival_food import cooked_food_count, inventory_food_restore, wool_weapon
from ..skills.surface_return import is_underground
from ..skills.t2_overworld import (
    HIVE_OPPORTUNITY_RADIUS, TACTICAL_FISHING_RADIUS, GatherGlowInk, HarvestHoneyAndWax,
    carried_dried_ghast_ready, fishing_bucket_ready, waxed_copper_nearby,
)
from ..skills.t2_workstations import CureZombieVillager, brewing_bottle_supplied
from ..skills.t3_biomes import SpyglassObserve, tadpole_source_ready
from ..skills.target import bullseye_kit_ready, bullseye_preparation_ready
from ..skills.village_run import (
    VILLAGE_RUN_DISTANCE, village_escort_ready, village_plan_ready, village_run_anchor,
)
from ..skills.wool_hunt import bed_shears_funded
from ..skills.water_source import remembered_water
from ..skills.wool_surface import WOOL_RADIUS, wool_hunt_blocker, wool_landmark_window, wool_opportunity
from ..skills.world_memo import GoalEnvRank, WorldResourceMemo, memo_for
from ..skills.deep_dark import GOALS as DEEP_DARK_GOALS, KILL_GOAL, mining_context, mining_detour_target
from . import subgoals
from .goal_chest import chest_has_item as _chest_has_item
from .diamond_push import (
    DIAMOND_READINESS_GOALS, EXACT_SIDE_TARGET_GOALS, FULL_DIAMOND_ARMOR, LAVA_FOLLOWUP_GOALS, NATURAL_OPPORTUNITY_GOALS,
    QUICK_OPPORTUNITY_PRIORITY, READY_SCORE_OPPORTUNITY_GOALS, REINFORCE_IRON_ARMOR,
    diamond_armor_is_optional, diamond_cost, diamond_goal_needs_pick,
    diamond_goal_priority, diamond_push_ready, diamond_survival_ready, golem_opportunity_ready, next_diamond_armor,
    diamond_milestone_reached, diamond_pick_available, diamond_pick_earned, iron_armor_earned,
    post_iron_core_active, post_iron_core_priority, quick_opportunity_goal,
    side_target_confirmed_reachable,
    tactical_fishing_live_fish_seen, tactical_fishing_opportunity_reason,
)
from .gear_rebuild import (
    campaign_rebuild_goal, focus_gear_prerequisite, rebuild_armor_spec, recovery_stock_ready, trial_gear_gated,
)
from .goal_environment import goal_env_scope
from .objective_opportunities import (
    DIAMOND_BEFORE_LAVA_GOALS, LAVA_OPPORTUNITY_GOALS, bullseye_opportunity_ready, enchant_goal_blocker,
    enchant_inputs_ready, first_diamond_precedes_lava, has_ominous_bottle_source,
    has_surface_lava_lead, immediate_opportunity_ready, lodestone_goal_blocker, lodestone_inputs_ready,
    nearby_hostile_observed,
    opening_score_ready, sniper_opportunity_ready,
    shiny_gear_completed,
)
from .pick_restore import iron_pick_restore_needed, iron_pick_restore_spec
from .side_goal_prep import (
    copper_supply_available, dynamic_supplies, lodestone_redstone_available, side_prep_cost, supply_predicate,
    supply_table_available,
)
from .starter_skills import (
    can_afford_gear,
    gear_prerequisite_ready,
    known_gear_table,
    total_cobble,
    total_logs,
    total_planks,
)

GOAL_STAGES: tuple[str, ...] = ("draft", "candidate", "graduated", "live")
DEFAULT_CAMPAIGN_STAGES: tuple[str, ...] = ("candidate", "graduated", "live")
OFFICIAL_CAMPAIGN_STAGES: tuple[str, ...] = ("graduated", "live")
GOAL_TIERS: tuple[str, ...] = ("T0_PREP", "T1", "T2", "T3", "T4_PREP", "T4")
PICKAXE_PREP_GOAL = "prep_wooden_pickaxe"
_IRON_BOOTS_INGOTS = dict(RECIPES["iron_boots"].ingredients)["iron_ingot"]
_IRON_BOOTS_INPUT = f"iron_ingot>={_IRON_BOOTS_INGOTS}"
_STONE_PICK_INPUT = "cobblestone|cobbled_deepslate>=3"
_WAX_ON_READY = "@wax_on_ready"
_ENCHANT_LAPIS_INPUT = "lapis_lazuli>=1"
_BREW_BOTTLE_INPUT = "@brewing_bottle"
_BREW_REDSTONE_SUPPLY = ("redstone>=1", "gather_redstone", (("count", 1),))
_BREW_GLASS_SUPPLY = ("glass>=3", "smelt_glass", (("count", 3),))


def _brewing_sand_supply(count):
    return f"sand|red_sand>={count}", "gather_sand", (("count", count),)


_ENCHANT_LAPIS_SUPPLY = (_ENCHANT_LAPIS_INPUT, GatherEnchantLapis.name, ())
PORTAL_CHAIN_GOALS = frozenset(("form_obsidian", "enter_the_nether"))
PORTAL_ARMOR_RETRY_S = 60.0
PORTAL_OBSIDIAN_COUNT = 10
_PORTAL_OBSIDIAN_STOCK = f"obsidian>={PORTAL_OBSIDIAN_COUNT}"
_PORTAL_IGNITER_INPUT = "flint_and_steel|fire_charge>=1"
_PORTAL_FLINT_SUPPLY = ("flint|flint_and_steel|fire_charge>=1", "gather_flint", ())
_PORTAL_IGNITION_IRON = ("iron_ingot|flint_and_steel|fire_charge>=1", "smelt_iron", (("count", 1),))
_PORTAL_CRAFT_IGNITER = (_PORTAL_IGNITER_INPUT, "craft_iron_gear", (("item", "flint_and_steel"),))
_OBSIDIAN_BUCKET_SUPPLY = ("bucket|water_bucket>=1", "craft_iron_gear", (("item", "bucket"),))
_OBSIDIAN_WATER_SUPPLY = ("water_bucket>=1", "mine_obsidian", (("fill_bucket", True),))
_BUCKET_KIT_INPUT = f"{'|'.join(BUCKET_KIT_ITEMS)}>={BUCKET_KIT_SIZE}"
_BUCKET_INGOTS = dict(RECIPES["bucket"].ingredients)["iron_ingot"]
_BUCKET_SMELT = (f"iron_ingot>={_BUCKET_INGOTS}", "smelt_iron", (("count", _BUCKET_INGOTS),))
_BUCKET_KIT_CRAFT = (_BUCKET_KIT_INPUT, "craft_iron_gear", (("item", "bucket"),))
_SHIELD_INPUT = "shield>=1"
_SHIELD_SUPPLY = (
    ("shield|iron_ingot>=1", "smelt_iron", (("count", 1),)),
    ("@wood_equiv>=6", "gather_wood", (("count", 2),)),
    (_SHIELD_INPUT, "craft_iron_gear", (("item", "shield"),)),
)
_NETHER_FORTRESS_GOALS = frozenset(("find_fortress", "obtain_blaze_rod"))
_NETHER_BUNKER_INPUT = "@nether_bunker"
_NETHER_GOLD_ARMOR_INPUT = "@nether_gold_armor"
_NETHER_FORTRESS_INPUTS = (_NETHER_BUNKER_INPUT, _NETHER_GOLD_ARMOR_INPUT)
_NETHER_FORTRESS_SUPPLY = (
    (_NETHER_BUNKER_INPUT, "build_spawn_shelter", (("mode", "nether_bunker"),)),
    (_NETHER_GOLD_ARMOR_INPUT, "prepare_nether_armor", ()),
)
_NETHER_BLAZE_SHIELD_SUPPLY = (
    # Use carried iron ore or a ready lease; the Nether has no local iron ore or ordinary logs.
    ("shield|iron_ingot>=1", "smelt_iron", (("count", 1), ("stock_only", True))),
    (_SHIELD_INPUT, "craft_iron_gear", (("item", "shield"),)),
)

# These dependencies may back off or relocate but must not be retired for the episode.
CORE_MAINLINE_GOALS = frozenset({
    "prep_wood", "mine_stone", "upgrade_tools", "prep_furnace", "smelt_iron",
    "iron_tools", "mine_diamond", "shiny_gear", "prep_diamond_pickaxe", FULL_DIAMOND_ARMOR,
    "form_obsidian", "enter_the_nether",
})

IRON_OR_BETTER_PICKS: frozenset[str] = frozenset({
    "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe",
})

FIRST_IRON_GOALS = frozenset({
    "prep_wood", PICKAXE_PREP_GOAL, "mine_stone", "upgrade_tools",
    "prep_stone_sword", "prep_furnace", "smelt_iron", "iron_tools",
})
FIRST_IRON_TERMINAL_GOALS = ("smelt_iron", "iron_tools")


def first_iron_can_sleep(state: State) -> bool:
    return (
        bare(state.st.get("dimension")) == "overworld"
        and (_can_sleep_now(state.st) is True or dusk_bed_target(state, state.st) is not None)
        and (has_existing_bed(state) or (same_color_wool_count(state) >= 3 and bed_planks_available(state) >= 3))
    )


def first_iron_needs_food(food: float, hp: float) -> bool:
    return food < 12 or hp < 14


def obsidian_pick_ready(state: State) -> bool:
    return not state.inventory_dirty and _durable_pick(state) is not None


def portal_frame_supplied(state: State) -> bool:
    return (not state.inventory_dirty and state.count("obsidian") >= memo_for(state).portal_obsidian_target()
            and portal_igniter(state) is not None)


@dataclass(frozen=True)
class GoalSpec:
    """目标台账单行定义。"""

    id: str
    title: str
    tier: str                                  # "T0_PREP" | "T1" | "T2" | "T3" | "T4_PREP" | "T4"
    score: int                                 # RULES v2 分值（前置准备项允许为 0）
    skill: str                                 # 达成该目标的主技能名
    skill_args: tuple[tuple[str, Any], ...] = ()
    prereq_goals: tuple[str, ...] = ()         # 前置目标 id
    prereq_items: tuple[str, ...] = ()         # 启动主技能前需满足的物资表达式
    done_advancements: tuple[str, ...] = ()    # 服务端确认达成 advancement id
    done_items: tuple[str, ...] = ()           # 背包达成代理判据表达式
    must_hold_for_children: bool = False       # 作为下游前置时，是否要求当前持有
    gather_fallbacks: tuple[tuple[str, str, tuple[tuple[str, Any], ...]], ...] = ()
    budget_s: float = 180.0                    # 单轮时间预算参考/止损上限（秒）
    max_fails_per_ep: int = 0                  # 单轮最大允许失败次数（0=不限，靠技能指数冷却退避）
    stop_loss: bool = False                    # 是否启用硬时间预算止损（T2/T3 或高风险支线开启）
    est_cost_s: float = 30.0                   # 尚无实测遥测时的静态耗时初值（秒）
    stage: str = "draft"                       # "draft" | "candidate" | "graduated" | "live"
    editable_files: tuple[str, ...] = ()       # GOAL_MISS 自动修复时允许改动的收窄白名单
    held_items: tuple[str, ...] = ()            # 下游所需实物，未指定时沿用 done_items
    gather_when_blocked: bool = False          # 允许主技能先观察复用场景，无法启动时再尝试补料
    done_predicates: tuple[str, ...] = ()      # 子目标/世界记忆复合达成谓词表达式
    requires_landmarks: tuple[str, ...] = ()   # 静默地标/群系先验门控（支持 "a|b" OR 表达式）
    biome_evidence_entities: tuple[str, ...] = ()  # 非空时，群系门控要求确认到访或邻近实体佐证
    requires_biome_visit: bool = False         # 地标门控仅接受 /status 已到访群系，不接受指纹地标
    est_cost_without_items_s: Optional[float] = None  # 缺料时保留补料成本
    requires_prereq_items_to_plan: bool = False       # 缺触发物资时不展开整条机会链
    rebuild_armor: bool = False               # Live recovery view; not part of the static scoring graph.

    @property
    def args_dict(self) -> dict[str, Any]:
        return dict(self.skill_args)

    def active_prereqs(self, state: State, completed_advs: Collection[str] = ()) -> tuple[str, ...]:
        if self.id == KILL_GOAL and immediate_opportunity_ready(
            self.id, state, state.st, memo_for(state), completed_advs=completed_advs,
        ):
            return ()  # A hostile kill at the catalyst also earns kill_a_mob.
        if self.id == "obtain_armor" and self.skill == "craft_iron_gear" and iron_pick_lost(state, completed_advs):
            return ("iron_tools",)
        if self.id in (PICKAXE_PREP_GOAL, "upgrade_tools") and mine_pick_prep_item(
            state, stone_plus=self.id == "upgrade_tools",
        ) is not None:
            return ()
        if (self.id == "upgrade_tools" and check_item_expr(state, _STONE_PICK_INPUT)
                and mine_pick_prep_item(state) is None):
            return ()  # Existing stone stock can replace a lost pick without first crafting a wooden one.
        if self.id == "ol_betsy" and state.count("crossbow") and crossbow_shot_ready(state):
            return ()  # A looted crossbow with usable ammo needs no smelting prerequisite.
        if self.id == "shoot_arrow" and not state.inventory_dirty and (state.count("bow") or state.count("crossbow")):
            return ()  # A carried weapon does not need the wood-gathering prerequisite.
        if self.id == "enchant_item" and not state.inventory_dirty and (
            state.count("enchanting_table") or known_enchanting_table(state)
            or (state.count("diamond") >= 2 and (state.count("obsidian") >= 4 or diamond_pick_available(state)))
            or (not state.count("lapis_lazuli") and (state.count("diamond") >= 2 or diamond_pick_available(state)))
        ):
            return ()  # Existing supplies or lapis-only preparation need no mining advancement.
        if self.id == "prep_spyglass" and supply_table_available(state):
            return ()
        if self.id == "lava_bucket" and not state.inventory_dirty and state.count("bucket"):
            return tuple(pid for pid in self.prereq_goals if pid not in ("smelt_iron", "iron_tools"))
        if self.id == "wax_off" and waxed_copper_nearby(state, state.st, memo_for(state)):
            return ()  # An observed waxed block does not require waxing a second one.
        if self.id == "form_obsidian" and not state.count("obsidian") and (
            ruined_portal_site(state) is not None
            or (bare(state.st.get("dimension") or "overworld") == "overworld"
                and _chest_has_item(state, "obsidian"))
        ):
            return ()  # Chest loot or a nearby overworld camp chest can supply the frame without a diamond pick.
        if self.id == "enter_the_nether":
            if portal_frame_supplied(state):
                card_hit("C-1077", "门框黑曜石和点火物已齐，不再查前置进度")
                return ()
            memo = memo_for(state)
            if memo.has_active_portal(dimension="overworld"):
                card_hit("C-908", "已知活动门，跳过黑曜石和钻石镐前置")
                return ()
            if first_diamond_precedes_lava(state, memo, completed_advs):
                if cast_supplied(state) or portal_cast_needs_ignition(state) or _portal_cast_prep_iron(state) is not None:
                    card_hit("C-1608", "跳过浇筑捷径，先完成钻石护体和钻石镐")
                # Even an already-scored form_obsidian must not hide the missing gear.
                return ("shiny_gear", "prep_diamond_pickaxe", *self.prereq_goals)
            if cast_supplied(state):
                card_hit("C-908", "已知活动门或可铸门，跳过黑曜石和钻石镐前置")
                return ()
            if (memo_for(state).portal_obsidian_target() < PORTAL_OBSIDIAN_COUNT
                    and obsidian_pick_ready(state) and portal_igniter(state)):
                return ()  # The build skill rechecks and gathers only the live frame deficit.
            if portal_cast_needs_ignition(state):
                return ()  # Ignition is a casting input, not a prerequisite to mine a frame.
            if _portal_cast_prep_iron(state) is not None:
                return ()  # Iron for the cast kit is a live material deficit, not a mining advancement.
            if bare(state.st.get("dimension") or "overworld") == "overworld" and obsidian_pick_ready(state):
                # Held tools can pursue frame stock before acquiring iron for ignition.
                return tuple(pid for pid in self.prereq_goals if pid != "smelt_iron")
        if self.id == "find_fortress" and in_nether(state.st):
            return ()  # The current dimension proves entry even before the advancement arrives.
        if self.id == "enter_the_end" and known_end_entry(memo_for(state)):
            card_hit("C-1078", "已有要塞或末地门地标，规划无需前置定位进度")
            return ()
        if self.id == "netherite_armor" and not state.count("netherite_upgrade_smithing_template"):
            return ("prep_netherite_upgrade_set", FULL_DIAMOND_ARMOR)
        if self.id == "minecraft_trials_edition" and not iron_pick_count(state):
            if _trial_tunnel_opportunity(state, memo_for(state)):
                return ()  # C-705: a short underground detour may still use a stone pick.
        return self.prereq_goals

    def for_state(self, state: State, completed_advs: Collection[str] = ()) -> GoalSpec:
        if self.id in _NETHER_FORTRESS_GOALS:
            if not in_nether(state.st):
                return replace(self, prereq_items=(), gather_fallbacks=())
            inputs = _NETHER_FORTRESS_INPUTS
            if self.id == "obtain_blaze_rod":
                inputs = (*inputs, _SHIELD_INPUT)
            return replace(self, prereq_items=inputs)
        if self.id == "brew_potion":
            redstone = _BREW_REDSTONE_SUPPLY[0]
            if brewing_bottle_supplied(state):
                return replace(self, prereq_items=(redstone,), gather_fallbacks=(_BREW_REDSTONE_SUPPLY,))
            sand = () if glass_lease_state(state) is not None else (_brewing_sand_supply(3 - state.count("glass")),)
            return replace(self, prereq_items=(redstone, _BREW_BOTTLE_INPUT),
                           gather_fallbacks=(_BREW_REDSTONE_SUPPLY, *sand, _BREW_GLASS_SUPPLY))
        if self.prereq_items and (supplies := dynamic_supplies(self.id, state)) is not None:
            return replace(self, gather_fallbacks=supplies)
        if self.id == "use_lodestone" and self.gather_fallbacks and not lodestone_redstone_available(
            state, state.st, memo_for(state),
        ):
            return replace(self, gather_fallbacks=())
        if self.id == "sleep_in_bed" and bed_preparation(state, state.snapshot()) is not None:
            return replace(self, gather_when_blocked=True)
        if (self.id == REINFORCE_IRON_ARMOR and not self.rebuild_armor
                and (piece := next_iron_armor(state)) is not None):
            return replace(self, skill_args=(("item", piece), ("reinforce", True)))
        if self.id == "spyglass_at_ghast" and state.count("spyglass"):
            return replace(self, gather_fallbacks=())  # Observation failures do not call for more copper.
        if self.id == "obtain_armor" and self.skill == "craft_iron_gear" and (plan := opening_iron_armor(state)):
            item, ingots = plan
            need = f"iron_ingot>={ingots}"
            shortage = ingots - state.count("iron_ingot")
            fallbacks = ()
            if shortage > 0:
                args = (("count", shortage),)
                if not iron_pick_count(state):
                    args += (("stock_only", True), ("async_lease", False))
                fallbacks = ((need, "smelt_iron", args),)
            return replace(self, skill_args=(("item", item),), prereq_items=(need,), gather_fallbacks=fallbacks)
        if self.id == "lava_bucket" and not state.inventory_dirty and state.count("bucket"):
            if bucket_kit_priority(state):
                card_hit("C-1339", "装岩浆已有一只空桶，不把两桶套装作为前置")
            return self
        spends_kit_iron = (self.id == "lava_bucket"
                           or (self.id == "obtain_armor" and self.skill == "craft_iron_gear")
                           or (self.id == "deflect_arrow" and not state.count("shield")
                               and (not iron_pick_count(state) or first_iron_helmet_due(state))))
        if spends_kit_iron and bucket_kit_priority(state):
            if _BUCKET_KIT_INPUT in self.prereq_items:
                return self
            if self.id == "obtain_armor" and state.count("iron_ingot") >= _IRON_BOOTS_INGOTS:
                card_hit("C-1084", "留铁做桶推迟铁甲目标")
            return replace(self, prereq_items=(_BUCKET_KIT_INPUT, *self.prereq_items),
                           gather_fallbacks=(_BUCKET_SMELT, _BUCKET_KIT_CRAFT, *self.gather_fallbacks))
        if (self.id == "obtain_armor" and self.skill == "craft_iron_gear" and _SHIELD_INPUT not in self.prereq_items
                and not state.count("shield") and not iron_pick_replacement_urgent(state)):
            return replace(self, prereq_items=(_SHIELD_INPUT, *self.prereq_items),
                           gather_fallbacks=(*_SHIELD_SUPPLY, *self.gather_fallbacks))
        if self.id == "form_obsidian" and not self.prereq_items:
            water_inputs = _obsidian_water_inputs(state)
            if water_inputs:
                return replace(self, prereq_items=(water_inputs[-1][0],),
                               gather_fallbacks=(*self.gather_fallbacks, *water_inputs))
        if self.id == "enter_the_nether" and not self.prereq_items:
            memo = memo_for(state)
            if memo.has_active_portal(dimension="overworld"):
                return self
            if first_diamond_precedes_lava(state, memo, completed_advs):
                return self  # The diamond prerequisites come before any dynamic portal-supply step.
            if memo.portal_obsidian_target() < PORTAL_OBSIDIAN_COUNT and (
                portal_frame_supplied(state) or obsidian_pick_ready(state) or cast_supplied(state)
            ):
                return self  # Reverify the remembered frame before spending on a supply trip.
            if portal_cast_needs_ignition(state):
                card_hit("C-1579", "有水桶和可用岩浆线索，优先补点火物，不先采十块黑曜石")
                return replace(self, prereq_items=(_PORTAL_IGNITER_INPUT,),
                               gather_fallbacks=(_PORTAL_IGNITION_IRON, _PORTAL_FLINT_SUPPLY, _PORTAL_CRAFT_IGNITER))
            iron = _portal_cast_prep_iron(state)
            if iron is not None and (shortfall := iron - state.count("iron_ingot")) > 0:
                need = f"iron_ingot>={iron}"
                card_hit("C-1258", "已知岩浆源，先补铸门工具所缺的铁锭，不展开钻镐链")
                return replace(self, prereq_items=(need,),
                               gather_fallbacks=((need, "smelt_iron", (("count", shortfall),)),))
            dry_work_first = not state.count("water_bucket") and obsidian_work_hint(state)
            if (not state.inventory_dirty and state.st.get("pos") and not state.count("water_bucket")
                    and state.count("obsidian") < PORTAL_OBSIDIAN_COUNT
                    and not dry_work_first
                    and state.count("lava_bucket") < PORTAL_OBSIDIAN_COUNT
                    and (iron is not None or cast_supplied(state))
                    and (not is_underground(state) or remembered_water(state))):
                card_hit("C-1278", "铸门铁料齐备且有地表或台账取水机会，先装水再派铸门")
                return replace(self, prereq_items=(_OBSIDIAN_WATER_SUPPLY[0],),
                               gather_fallbacks=(_OBSIDIAN_BUCKET_SUPPLY,
                                                 _obsidian_water_supply(state, PORTAL_OBSIDIAN_COUNT)))
            if iron is not None:
                card_hit("C-1258", "铸门桶铁料齐备，不等钻石镐")
                return replace(self, prereq_items=(_OBSIDIAN_BUCKET_SUPPLY[0],),
                               gather_fallbacks=(_OBSIDIAN_BUCKET_SUPPLY,))
            if (state.count("obsidian") < PORTAL_OBSIDIAN_COUNT
                    and state.world_scope()[0] == "overworld" and (dry_work_first or not cast_supplied(state))
                    and (obsidian_pick_ready(state) or ruined_portal_site(state) is not None)):
                # Only a diamond-tier pick, or a lootable chest, can honestly produce frame stock.
                obsidian_fallback = (_PORTAL_OBSIDIAN_STOCK, "mine_obsidian", (("count", PORTAL_OBSIDIAN_COUNT),))
                water_prep = _obsidian_water_inputs(state, count=PORTAL_OBSIDIAN_COUNT)
                return replace(self, prereq_items=(_PORTAL_OBSIDIAN_STOCK,),
                               gather_fallbacks=(*water_prep, obsidian_fallback, *self.gather_fallbacks))
        if self.id == "enchant_item" and self.gather_fallbacks:
            if not state.count("lapis_lazuli"):
                # Confirm lapis before spending the time and diamonds on a new station.
                return replace(self, prereq_items=(_ENCHANT_LAPIS_INPUT,), gather_fallbacks=(_ENCHANT_LAPIS_SUPPLY,))
            if state.count("enchanting_table") or known_enchanting_table(state):
                return replace(self, prereq_items=(_ENCHANT_LAPIS_INPUT,), gather_fallbacks=())
        if self.id != FULL_DIAMOND_ARMOR or (item := next_diamond_armor(state)) is None:
            return self
        args = (("item", item),)
        if _already_has_gear(item, state):
            return replace(self, skill_args=args, prereq_items=(), gather_fallbacks=())
        cost = diamond_cost(item)
        need = f"diamond>={cost}"
        return replace(
            self, skill_args=args, prereq_items=(need,),
            gather_fallbacks=(*_diamond_pick_fallbacks(cost), (need, "mine_diamond", (("count", cost),))),
        )


def _nether_bunker_ready(memo: WorldResourceMemo) -> bool:
    camp = memo.get_camp(dimension="the_nether")
    return isinstance(camp, Mapping) and int(camp.get("shelter_tier", 0)) >= 1


def portal_cast_needs_ignition(state: State) -> bool:
    return (
        state.ready and not state.inventory_dirty and state.world_scope()[0] == "overworld"
        and state.count("obsidian") < PORTAL_OBSIDIAN_COUNT
        and state.count("water_bucket") > 0 and (lava := state.count("lava_bucket")) > 0
        and portal_igniter(state) is None and not (state.count("flint") and state.count("iron_ingot"))
        and (lava >= PORTAL_OBSIDIAN_COUNT or bool(lava_anchors(state)))
    )


def _portal_cast_prep_iron(state: State) -> int | None:
    """Iron needed to fund a witnessed cast route before investing in a diamond pick."""
    if (not state.ready or state.inventory_dirty or state.world_scope()[0] != "overworld"
            or state.count("obsidian") >= PORTAL_OBSIDIAN_COUNT or obsidian_pick_ready(state)
            or not iron_pick_count(state)):
        return None
    igniter = portal_igniter(state)
    if igniter is None and not state.count("flint"):
        return None
    bucket_iron = 0 if state.count("bucket") or state.count("water_bucket") else _BUCKET_INGOTS
    ignition_iron = 0 if igniter else 1
    iron = bucket_iron + ignition_iron
    if not bucket_iron and state.count("iron_ingot") >= iron:
        return None  # cast_supplied already covers the complete kit.
    return iron if lava_anchors(state) else None


def _obsidian_water_supply(state: State, count: int):
    if obsidian_pick_ready(state):
        need, skill, args = _OBSIDIAN_WATER_SUPPLY
        return need, skill, (*args, ("mine_first", True), ("count", count))
    return _OBSIDIAN_WATER_SUPPLY


def _obsidian_water_inputs(state: State, *, count=1):
    if obsidian_water_prep_needed(state):
        if obsidian_pick_ready(state) and not state.count("bucket"):
            card_hit("C-1616", "持钻石级镐缺桶时先派现场查矿，不把合桶设成硬前置")
            return ()
        smelt = () if state.count("bucket") else (_BUCKET_SMELT,)
        return (*smelt, _OBSIDIAN_BUCKET_SUPPLY, _obsidian_water_supply(state, count))
    if (state.count("water_bucket") and not state.count("obsidian") and bucket_kit_priority(state)
            and state.count("iron_ingot") >= _BUCKET_INGOTS):
        return (_BUCKET_KIT_CRAFT,)
    return ()


@dataclass(frozen=True)
class GoalPlanStep:
    """经链路性价比排序后的可执行目标步。"""

    step_goal: GoalSpec                        # 当前应当立即执行的最近未满足目标（前置或根目标本身）
    root_goal: GoalSpec                        # 驱动该前置链路的顶层收益目标
    chain: tuple[GoalSpec, ...]                # 从 step_goal 到 root_goal 的未满足链路
    path_score: int                            # 整条未完成链路合计可解锁分值
    path_cost: float                           # 整条未完成链路预计/实测耗时成本（秒）
    roi: float                                 # path_score / path_cost
    shared_dependents: int = 1                 # 共享 step_goal 的可执行计分目标数
    marginal_roi: Optional[float] = None       # 共享子图分摊后的边际性价比（无共享时等于 roi）
    gear_prereq: Optional[str] = None


# ============================================================================
# 静态目标台账（按 docs/10 推进批次与 docs/11 T1 依赖链排列）
# - 已跑通的基础木石链标为 graduated；
# - 待逐个接入的新技能目标标为 draft，接入时每次仅将 1 个目标改为 candidate。
# ============================================================================

_STARTER_EDITABLE: tuple[str, ...] = (
    "code/mcagent/loop/starter_skills.py",
    "code/tests/test_loop_soak.py",
)

_COMBAT_EDITABLE = ("code/mcagent/skills/combat.py", "code/mcagent/skills/combat_materials.py",
                    "code/mcagent/skills/combat_scene.py", "code/tests/test_combat.py")
_T2_OVERWORLD_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t2_overworld.py",
    "code/tests/test_stage2_overworld.py",
)
_END_RUSH_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/end_rush.py",
    "code/tests/test_stage2_end_rush.py",
)
_T2_TRIALS_ORIENTED_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t2_trials_oriented.py",
    "code/tests/test_stage2_trials_oriented.py",
)
_T3_BIOMES_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t3_biomes.py",
    "code/tests/test_stage2_t3_biomes.py",
)
_T4_QUICK_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t4_quick_exploits.py",
    "code/tests/test_stage3_base_and_wave_a.py",
)
_T4_END_FROGS_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t4_end_and_frogs.py",
    "code/tests/test_stage3_base_and_wave_a.py",
)
_T4_ARBALISTIC_HEIGHT_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t4_arbalistic_and_height.py",
    "code/tests/test_stage3_wave_b.py",
)
_T4_NETHER_ENDGAME_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t4_nether_endgame.py",
    "code/tests/test_stage3_wave_b.py",
)
_T4_OMINOUS_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t4_ominous_combat.py",
    "code/tests/test_stage3_wave_c.py",
)
_T4_STRIDER_TRIDENT_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/t4_strider_and_trident.py",
    "code/tests/test_stage3_wave_d.py",
)
_ARCHAEOLOGY_SNIFFER_EDITABLE: tuple[str, ...] = (
    "code/mcagent/skills/archaeology_sniffer.py",
    "code/tests/test_archaeology_sniffer.py",
)
_FISHING_STOCK = ("fishing_rod|string>=2", "gather_string",
                  (("count", 2), ("product", "fishing_rod")))
_BOW_STOCK = ("bow|string>=3", "gather_string", (("count", 3), ("product", "bow")))
_CROSSBOW_STOCK = ("crossbow|string>=2", "gather_string",
                   (("count", 2), ("product", "crossbow")))
_STRING_GOAL_STOCK = {
    "fishy_business": _FISHING_STOCK[0], "shoot_arrow": _BOW_STOCK[0],
    "ol_betsy": _CROSSBOW_STOCK[0], "whos_the_pillager_now": _CROSSBOW_STOCK[0],
}
_ARROW_STOCK = (f"{'|'.join(ARROWS)}>=1", "hunt_mob",
                (("target", "skeleton"), ("drop", "arrow"), ("count", 1)))


def _stick_fallbacks(count: int, *, ranged_weapon_ok: bool = False):
    prefix = "@ranged_weapon_or:" if ranged_weapon_ok else ""
    return (
        (f"{prefix}@stick_stock:{count}>=1", "gather_wood", (("count", 2),)),
        (f"{prefix}stick>={count}", "craft_gear", (("item", "stick"),)),
    )


_IRON_PICK_SMELT_FALLBACK = ("iron_ingot>=3", "smelt_iron", (("count", 6),))


def _diamond_pick_fallbacks(count: int, *, include_sticks: bool = True):
    # Skip all iron-pick supplies when existing picks or known diamond stock suffice.
    ready = f"@diamond_pick_ready:{count}"
    return (
        (f"{ready}:{_IRON_PICK_SMELT_FALLBACK[0]}", *_IRON_PICK_SMELT_FALLBACK[1:]),
        (f"{ready}>=1", "craft_iron_gear", (("item", "iron_pickaxe"),)),
        *((f"{ready}:{expr}", name, args) for expr, name, args in (_stick_fallbacks(2) if include_sticks else ())),
    )


def _day_bed_wool_opportunity(state: State, status: Mapping[str, Any]):
    funded_shears = bed_shears_funded(state)
    if not (funded_shears or wool_weapon(state)):
        return None
    radius = WOOL_RADIUS if funded_shears or wool_landmark_window(state, status) else 16
    return wool_opportunity(state, status, radius=radius, allow_landmark=True, allow_early_landmark=funded_shears)


def day_bed_prep_ready(state: State, status: Mapping[str, Any], completed_advs: Collection[str]) -> bool:
    if bed_preparation(state, status) is not None:
        return True
    if state.inventory_dirty or wool_hunt_blocker(state, status, dedicated=True) or has_existing_bed(state):
        return False
    if needs_wool_for_bed(state):
        if (opportunity := _day_bed_wool_opportunity(state, status)) is not None:
            if opportunity.flock is not None:
                card_hit("C-430", "白天备床按 64 格内已知羊群放行")
                return True
            if (state.count("shears") or best_pickaxe(state) in STONE_OR_BETTER_PICKS
                    or "minecraft:story/upgrade_tools" in completed_advs):
                return True
        if not state.count("shears"):
            return False
    return not check_item_expr(state, "@bed_wood>=3") and not is_in_known_mine(state, feet_pos(status))


GOALS: tuple[GoalSpec, ...] = (
    # ---- 批次 0：起步木石与冶炼底座（已集成并离线+联调验证，stage="graduated"） ----
    GoalSpec(
        id="prep_wood",
        title="采集起步原木",
        tier="T0_PREP",
        score=0,
        skill="gather_wood",
        skill_args=(("count", 7),),
        done_items=("@wood_for_pickaxe>=1",),
        must_hold_for_children=False,
        budget_s=90.0,
        est_cost_s=35.0,
        stage="graduated",
        editable_files=_STARTER_EDITABLE,
    ),
    GoalSpec(
        id=PICKAXE_PREP_GOAL,
        title="补齐任意镐",
        tier="T0_PREP",
        score=0,
        skill="craft_gear",
        skill_args=(("item", "wooden_pickaxe"),),
        prereq_goals=("prep_wood",),
        prereq_items=("@pickaxe_prep_ready>=1",),
        done_items=("@any_pickaxe>=1",),
        must_hold_for_children=True,
        gather_fallbacks=(
            ("@pickaxe_prep_ready>=1", "gather_wood", (("count", 3),)),
        ),
        budget_s=90.0,
        est_cost_s=15.0,
        stage="graduated",
        editable_files=_STARTER_EDITABLE,
    ),
    GoalSpec(
        id="mine_stone",
        title="石器时代（采集圆石）",
        tier="T1",
        score=5,
        skill="mine_stone",
        skill_args=(("count", 16),),
        prereq_goals=("prep_wooden_pickaxe",),
        done_advancements=("minecraft:story/mine_stone",),
        done_items=("cobblestone|cobbled_deepslate|blackstone>=3",),
        must_hold_for_children=False,
        budget_s=120.0,
        est_cost_s=38.0,
        stage="graduated",
        editable_files=_STARTER_EDITABLE,
    ),
    GoalSpec(
        id="upgrade_tools",
        title="获得升级（合成石镐）",
        tier="T1",
        score=5,
        skill="craft_gear",
        skill_args=(("item", "stone_pickaxe"),),
        prereq_goals=("prep_wooden_pickaxe", "mine_stone"),
        prereq_items=("@stone_pick_prep_ready>=1",),
        done_advancements=("minecraft:story/upgrade_tools",),
        done_items=("@stone_plus_pickaxe>=1",),  # card_hit: 无（静态台账判据）
        must_hold_for_children=True,
        gather_fallbacks=(
            (_STONE_PICK_INPUT, "mine_stone", (("count", 8),)),
            ("@stone_pick_prep_ready>=1", "gather_wood", (("count", 2),)),
        ),
        budget_s=150.0,
        est_cost_s=20.0,
        stage="graduated",
        editable_files=_STARTER_EDITABLE,
    ),
    GoalSpec(
        id="prep_stone_sword",
        title="合成石剑防身",
        tier="T0_PREP",
        score=0,
        skill="craft_gear",
        skill_args=(("item", "stone_sword"),),
        prereq_goals=("upgrade_tools",),
        prereq_items=("@gear_ready:stone_sword>=1",),
        done_items=("stone_sword|iron_sword|diamond_sword|netherite_sword>=1",),
        must_hold_for_children=False,
        gather_fallbacks=(
            ("cobblestone|cobbled_deepslate>=2", "mine_stone", (("count", 6),)),
            ("@gear_ready:stone_sword>=1", "gather_wood", (("count", 2),)),
        ),
        budget_s=120.0,
        est_cost_s=20.0,
        stage="graduated",
        editable_files=_STARTER_EDITABLE,
    ),
    GoalSpec(
        id="prep_furnace",
        title="合成熔炉（冶炼前置）",
        tier="T0_PREP",
        score=0,
        skill="craft_gear",
        skill_args=(("item", "furnace"),),
        prereq_goals=("upgrade_tools", "prep_stone_sword"),
        prereq_items=("@gear_ready:furnace>=1",),
        done_items=("furnace>=1",),
        held_items=("@furnace_ready>=1",),
        must_hold_for_children=True,
        gather_fallbacks=(
            ("cobblestone|cobbled_deepslate>=8", "mine_stone", (("count", 8),)),
            ("@gear_ready:furnace>=1", "gather_wood", (("count", 2),)),
        ),
        budget_s=150.0,
        est_cost_s=25.0,
        stage="graduated",
        editable_files=_STARTER_EDITABLE,
    ),

    # ---- 批次 1：铁器线（docs/11 §二 合计 30 分，逐个置 candidate 优化） ----
    GoalSpec(
        id="smelt_iron",
        title="来硬的（冶炼出铁锭）",
        tier="T1",
        score=5,
        skill="smelt_iron",
        skill_args=(("count", 12),),  # card_hit: 无（派发参数，井下分支独立打点）
        prereq_goals=("upgrade_tools", "prep_furnace"),
        done_advancements=("minecraft:story/smelt_iron",),
        done_items=("iron_ingot>=1",),
        must_hold_for_children=False,
        budget_s=540.0,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/iron.py", "code/tests/test_iron.py"),
    ),
    GoalSpec(
        id="iron_tools",
        title="这不是铁镐么（合成铁镐）",
        tier="T1",
        score=5,
        skill="craft_iron_gear",
        skill_args=(("item", "iron_pickaxe"),),
        prereq_goals=("smelt_iron",),
        prereq_items=("iron_ingot>=3", "stick>=2"),
        done_advancements=("minecraft:story/iron_tools",),
        done_items=("iron_pickaxe>=1",),
        must_hold_for_children=True,
        held_items=("@iron_plus_pickaxe>=1",),
        gather_fallbacks=(
            _IRON_PICK_SMELT_FALLBACK,
            *_stick_fallbacks(2),
        ),
        budget_s=150.0,
        est_cost_s=15.0,
        est_cost_without_items_s=30.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/iron_gear.py", "code/tests/test_iron.py"),
    ),
    GoalSpec(
        id="obtain_armor",
        title="整装上阵（任意铁甲入包）",
        tier="T1",
        score=5,
        skill="craft_iron_gear",
        skill_args=(("item", "iron_boots"),),
        prereq_items=(_IRON_BOOTS_INPUT,),
        done_advancements=("minecraft:story/obtain_armor",),
        done_items=("iron_helmet|iron_chestplate|iron_leggings|iron_boots>=1",),
        gather_fallbacks=(
            (_IRON_BOOTS_INPUT, "smelt_iron", (("count", 6),)),
        ),
        budget_s=150.0,
        max_fails_per_ep=3,
        est_cost_s=15.0,
        est_cost_without_items_s=35.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/iron_gear.py", "code/tests/test_iron.py"),
    ),
    GoalSpec(
        id=REINFORCE_IRON_ARMOR,
        title="补甲保命（铁胸甲、铁头盔、铁护腿）",
        tier="T0_PREP",
        score=0,
        skill="craft_iron_gear",
        skill_args=(("item", "iron_chestplate"), ("reinforce", True)),
        prereq_goals=("obtain_armor",),
        done_predicates=(REINFORCE_IRON_ARMOR,),
        est_cost_s=15.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/iron_gear.py", "code/tests/test_armor_up.py"),
    ),
    GoalSpec(
        id="lava_bucket",
        title="热腾腾的（装满一桶岩浆）",
        tier="T1",
        score=15,
        skill="fill_lava_bucket",
        prereq_goals=("smelt_iron", "iron_tools"),
        prereq_items=("bucket>=1",),
        done_advancements=("minecraft:story/lava_bucket",),
        done_items=("lava_bucket>=1",),
        gather_fallbacks=(
            ("bucket|iron_ingot>=3", "smelt_iron", (("count", 6),)),
            ("bucket>=1", "craft_iron_gear", (("item", "bucket"),)),
        ),
        budget_s=210.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=50.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/iron_lava.py", "code/tests/test_iron.py"),
    ),

    # ---- 批次 2：顺手生存项（床、种地、繁殖） ----
    GoalSpec(
        id="sleep_in_bed",
        title="甜蜜的梦（实际入睡；白天绑定重生点不计分）",
        tier="T1",
        score=5,
        skill="sleep_in_bed",
        prereq_items=("@bed_wool_source", "@bed_wood>=3"),
        done_advancements=("minecraft:adventure/sleep_in_bed",),
        gather_fallbacks=(
            ("@bed_shears_if_funded", "craft_iron_gear", (("item", "shears"),)),
            ("@bed_wool_source", "gather_food", (("for_wool", True), ("cook", False))),
            ("@bed_wood>=3", "gather_wood", (("count", 2),)),
        ),
        budget_s=150.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=12.0,
        est_cost_without_items_s=45.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/survival_camp.py", "code/mcagent/skills/spawn_bed.py",
                        "code/mcagent/skills/survival_food.py",
                        "code/tests/test_day1_wool_bed.py"),
    ),
    GoalSpec(
        id="plant_seed",
        title="开荒垦地（种下一颗种子）",
        tier="T1",
        score=5,
        skill="plant_seed",
        prereq_goals=("prep_wood",),
        done_advancements=("minecraft:husbandry/plant_seed",),
        budget_s=90.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=90.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/survival.py", "code/mcagent/skills/survival_farm.py",
                        "code/tests/test_survival.py"),
    ),
    GoalSpec(
        id="breed_an_animal",
        title="成双成对（繁殖一对动物）",
        tier="T1",
        score=5,
        skill="breed_animal",
        prereq_goals=("prep_wood",),
        done_advancements=("minecraft:husbandry/breed_an_animal",),
        budget_s=150.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=55.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/survival.py", "code/mcagent/skills/survival_farm.py",
                        "code/tests/test_survival.py"),
    ),

    # ---- 批次 3：战斗、盾牌与线系（合计 60 分） ----
    GoalSpec(
        id="kill_a_mob",
        title="怪物猎人（击杀任一敌对生物）",
        tier="T1",
        score=10,
        skill="hunt_mob",
        prereq_goals=("prep_stone_sword",),
        done_advancements=("minecraft:adventure/kill_a_mob",),
        budget_s=120.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=40.0,
        stage="graduated",
        editable_files=_COMBAT_EDITABLE,
    ),
    GoalSpec(
        id="deflect_arrow",
        title="抱歉，今天不行（举盾挡住弹射物）",
        tier="T1",
        score=15,
        skill="deflect_skeleton_arrow",
        prereq_goals=("smelt_iron",),
        prereq_items=(_SHIELD_INPUT,),
        done_advancements=("minecraft:story/deflect_arrow",),
        gather_fallbacks=_SHIELD_SUPPLY,
        budget_s=180.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=55.0,
        stage="graduated",
        editable_files=_COMBAT_EDITABLE,
    ),
    GoalSpec(
        id="shoot_arrow",
        title="瞄准目标（射箭命中实体）",
        tier="T1",
        score=5,
        skill="shoot_mob",
        prereq_goals=("prep_wood",),
        prereq_items=(_BOW_STOCK[0],),
        done_advancements=("minecraft:adventure/shoot_arrow",),
        gather_when_blocked=True,
        gather_fallbacks=(
            _BOW_STOCK,
            (_ARROW_STOCK[0], "craft_gear", (("item", "arrow"),)),
            _ARROW_STOCK,
            *_stick_fallbacks(3, ranged_weapon_ok=True),
        ),
        budget_s=150.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=45.0,
        stage="graduated",
        editable_files=_COMBAT_EDITABLE,
    ),
    GoalSpec(
        id="ol_betsy",
        title="扣下悬刀（用弩射出一箭）",
        tier="T1",
        score=15,
        skill="fire_crossbow",
        prereq_goals=("smelt_iron",),  # 对挡板发射不要求先击杀。
        prereq_items=(_CROSSBOW_STOCK[0],),
        done_advancements=("minecraft:adventure/ol_betsy",),
        gather_when_blocked=True,
        gather_fallbacks=(
            _CROSSBOW_STOCK,
            (f"{'|'.join(AMMO)}>=1", "craft_gear", (("item", "arrow"),)),
            (f"{'|'.join(AMMO)}>=1", _ARROW_STOCK[1], _ARROW_STOCK[2]),
            ("@crossbow_or:iron_ingot>=2", "smelt_iron", (("count", 2),)),
            ("@crossbow_wood>=1", "gather_wood", (("count", 2),)),
        ),
        budget_s=150.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=150.0,
        stage="graduated",
        editable_files=_COMBAT_EDITABLE,
    ),
    GoalSpec(
        id="fishy_business",
        title="腥味生意（自然水域钓上一条鱼）",
        tier="T1",
        score=15,
        skill="catch_fish",
        prereq_goals=("prep_wood",),
        prereq_items=(_FISHING_STOCK[0],),
        done_advancements=("minecraft:husbandry/fishy_business",),
        gather_when_blocked=True,
        gather_fallbacks=(
            _FISHING_STOCK,
            *_stick_fallbacks(3),
        ),
        budget_s=240.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=95.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/survival.py", "code/mcagent/skills/survival_fish.py",
                        "code/tests/test_survival.py"),
    ),

    # ---- 批次 4：深层钻石与下界门（首颗钻石与凑够 4 颗分别估算成本） ----
    GoalSpec(
        id="mine_diamond",
        title="钻石！（深层掘进与暴露面扫描）",
        tier="T1",
        score=15,
        skill="mine_diamond",
        skill_args=(("count", 4),),
        prereq_goals=("iron_tools",),
        prereq_items=("@diamond_pick_ready:4>=1",),
        done_advancements=("minecraft:story/mine_diamond",),
        done_items=("diamond>=1",),
        must_hold_for_children=False,
        gather_when_blocked=True,
        gather_fallbacks=_diamond_pick_fallbacks(4),
        budget_s=DIAMOND_MAX_ATTEMPT_S,
        est_cost_s=260.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/diamond.py", "code/mcagent/skills/diamond_site.py",
                        "code/tests/test_diamond.py"),
    ),
    GoalSpec(
        id="shiny_gear",
        title="钻石护体（4 颗钻石合钻石靴拿 60 分）",
        tier="T1",
        score=60,
        skill="craft_diamond_gear",
        skill_args=(("item", "diamond_boots"),),
        prereq_goals=("mine_diamond",),
        prereq_items=("diamond>=4",),
        done_advancements=("minecraft:story/shiny_gear",),
        done_items=("diamond_helmet|diamond_chestplate|diamond_leggings|diamond_boots>=1",),
        gather_when_blocked=True,
        gather_fallbacks=(
            *_diamond_pick_fallbacks(4),
            ("diamond>=4", "mine_diamond", (("count", 4),)),
        ),
        budget_s=120.0,
        max_fails_per_ep=3,
        est_cost_s=95.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/diamond.py", "code/mcagent/skills/diamond_site.py",
                        "code/tests/test_diamond.py"),
    ),
    GoalSpec(
        id="prep_diamond_pickaxe",
        title="合成钻石镐（黑曜石采掘前置）",
        tier="T0_PREP",
        score=0,
        skill="craft_diamond_gear",
        skill_args=(("item", "diamond_pickaxe"),),
        prereq_goals=("mine_diamond", "shiny_gear"),
        prereq_items=("diamond>=3",),
        done_items=("@diamond_plus_pickaxe>=1",),
        must_hold_for_children=True,
        gather_when_blocked=True,
        gather_fallbacks=(
            *_diamond_pick_fallbacks(3, include_sticks=False),
            ("diamond>=3", "mine_diamond", (("count", 3),)),
            *_stick_fallbacks(2),
        ),
        budget_s=120.0,
        est_cost_s=25.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/diamond.py", "code/mcagent/skills/diamond_site.py",
                        "code/tests/test_diamond.py"),
    ),
    GoalSpec(
        id=FULL_DIAMOND_ARMOR,
        title="全套钻石甲（逐件采钻、合成并穿戴）",
        tier="T0_PREP",
        score=0,
        skill="craft_diamond_gear",
        skill_args=(("item", "diamond_chestplate"),),
        prereq_goals=("shiny_gear", "prep_diamond_pickaxe"),
        prereq_items=("diamond>=8",),
        gather_when_blocked=True,
        gather_fallbacks=(*_diamond_pick_fallbacks(8), ("diamond>=8", "mine_diamond", (("count", 8),))),
        held_items=tuple(f"{item}|{item.replace('diamond_', 'netherite_', 1)}>=1" for item in DIAMOND_ARMOR_ORDER),
        done_predicates=(FULL_DIAMOND_ARMOR,),
        must_hold_for_children=True,
        budget_s=600.0,
        est_cost_s=420.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/diamond.py", "code/tests/test_diamond_push.py"),
    ),
    GoalSpec(
        id="form_obsidian",
        title="冰桶挑战（获取黑曜石）",
        tier="T1",
        score=15,
        skill="mine_obsidian",
        skill_args=(("count", 1),),
        prereq_goals=("prep_diamond_pickaxe",),
        done_advancements=("minecraft:story/form_obsidian",),
        done_items=("obsidian>=1",),
        gather_when_blocked=True,
        gather_fallbacks=(
            ("@diamond_plus_pickaxe>=1", "craft_diamond_gear", (("item", "diamond_pickaxe"),)),
        ),
        budget_s=240.0,
        est_cost_s=85.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/nether.py", "code/mcagent/skills/nether_mining.py",
                        "code/mcagent/skills/nether_site.py", "code/tests/test_nether.py"),
    ),
    GoalSpec(
        id="enter_the_nether",
        title="勇往直下（搭建并点燃进入下界门）",
        tier="T1",
        score=30,
        skill="build_and_enter_portal",
        prereq_goals=("form_obsidian", "smelt_iron"),
        done_advancements=("minecraft:story/enter_the_nether",),
        gather_when_blocked=True,
        gather_fallbacks=(
            _PORTAL_FLINT_SUPPLY, _PORTAL_IGNITION_IRON, _PORTAL_CRAFT_IGNITER,
        ),
        budget_s=240.0,
        est_cost_s=95.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/nether.py", "code/mcagent/skills/nether_portal.py",
                        "code/mcagent/skills/nether_mining.py", "code/mcagent/skills/nether_site.py",
                        "code/tests/test_nether.py"),
    ),
    GoalSpec(
        id="enchant_item",
        title="附魔师（附魔一件物品）",
        tier="T1",
        score=30,
        skill="enchant_item",
        prereq_goals=("mine_diamond",),
        prereq_items=(_ENCHANT_LAPIS_INPUT, "obsidian>=4", "diamond>=2"),
        gather_when_blocked=True,
        gather_fallbacks=(
            _ENCHANT_LAPIS_SUPPLY,
            ("obsidian>=4", "mine_obsidian", (("count", 4),)),
            ("diamond>=2", "mine_diamond", (("count", 4),)),
            # C-1310: 书架/砂轮/村庄取书命中在 gather_enchant_book_material 本体。
            ("book>=1", "gather_enchant_book_material", ()),
        ),
        done_advancements=("minecraft:story/enchant_item",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/enchant.py", "code/tests/test_enchant.py"),
    ),
    GoalSpec(
        id="use_lodestone",
        title="天涯共此石（指南针绑定磁石）",
        tier="T2",
        score=15,
        skill="attune_lodestone",
        prereq_goals=("iron_tools",),
        gather_when_blocked=True,
        gather_fallbacks=(("compass|redstone>=1", "gather_redstone", (("count", 1),)),),
        done_advancements=("minecraft:adventure/use_lodestone",),
        budget_s=320.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=240.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/lodestone.py", "code/tests/test_lodestone.py"),
    ),
    GoalSpec(
        id="bullseye",
        title="正中靶心（远距离命中标靶中心）",
        tier="T1",
        score=15,
        skill="hit_bullseye",
        prereq_items=("@bullseye_ready",),
        gather_when_blocked=True,
        done_advancements=("minecraft:adventure/bullseye",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=75.0,
        est_cost_without_items_s=220.0,
        stage="graduated",
        editable_files=("code/mcagent/skills/target.py", "code/tests/test_target.py"),
    ),

    # v2 计分表不计此进度；由远征解锁现有地标分池，完成判据仍以服务端为准。
    GoalSpec(
        id="adventuring_time",
        title="探索的时光（陆路与近岸远征，寻找未访群系）",
        tier="T4_PREP",
        score=0,
        skill="overworld_expedition",
        done_advancements=("minecraft:adventure/adventuring_time",),
        budget_s=420.0,
        est_cost_s=420.0,
        stage="graduated",
    ),

    # ---- Stage 2 Batch 1：结构与群系勘探（5 goals / 165 pts） ----
    GoalSpec(
        id="follow_ender_eye",
        title="隔墙有眼（投掷末影之眼定位要塞）",
        tier="T2",
        score=60,
        skill="discover_structure",
        skill_args=(("structure", "stronghold"),),
        done_advancements=("minecraft:story/follow_ender_eye",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=320.0,
        stage="graduated",
        requires_landmarks=("stronghold",),
    ),
    GoalSpec(
        id="find_fortress",
        title="阴森堡垒（定位并进入下界要塞）",
        tier="T2",
        score=30,
        skill="discover_structure",
        skill_args=(("structure", "nether_fortress"),),
        prereq_goals=("enter_the_nether",),
        gather_fallbacks=_NETHER_FORTRESS_SUPPLY,
        done_advancements=("minecraft:nether/find_fortress",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
    ),
    GoalSpec(
        id="find_bastion",
        title="光辉岁月（定位并进入猪灵堡垒）",
        tier="T2",
        score=30,
        skill="discover_structure",
        skill_args=(("structure", "bastion_remnant"),),
        prereq_goals=("enter_the_nether",),
        # 没有金甲进猪灵堡垒等于把装备留在下界：先备金甲再远行（C-1520）。
        prereq_items=(_NETHER_GOLD_ARMOR_INPUT,),
        gather_fallbacks=(
            (_NETHER_GOLD_ARMOR_INPUT, "prepare_nether_armor", ()),
            *((_NETHER_BUNKER_INPUT, "build_spawn_shelter", (("mode", "nether_bunker"),)),),
        ),
        done_advancements=("minecraft:nether/find_bastion",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
    ),
    GoalSpec(
        id="minecraft_trials_edition",
        title="我的世界：试炼版（定位并踏入试炼密室）",
        tier="T2",
        score=15,
        skill="discover_structure",
        skill_args=(("structure", "trial_chambers"),),
        prereq_goals=("iron_tools",),
        done_advancements=("minecraft:adventure/minecraft_trials_edition",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        requires_landmarks=("trial_chambers",),
    ),
    GoalSpec(
        id="explore_nether",
        title="热门旅游景点（探索全部下界群系）",
        tier="T3",
        score=30,
        skill="discover_structure",
        skill_args=(("structure", "nether_biomes"),),
        prereq_goals=("enter_the_nether",),
        done_advancements=("minecraft:nether/explore_nether",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=300.0,
        stage="graduated",
    ),

    # ---- Stage 2 Batch 2A：工作站、锻造与炼药线（5 goals / 180 pts） ----
    GoalSpec(
        id="trade",
        title="这交易划算吗（与村民完成交易）",
        tier="T2",
        score=15,
        skill="trade_villager",
        prereq_items=("@trade_village_nearby",),
        gather_fallbacks=(("@trade_village_nearby", OverworldExpedition.name, (("destination", "village"),)),),
        done_advancements=("minecraft:adventure/trade",),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=150.0,
        stage="graduated",
        requires_landmarks=("village",),
    ),
    GoalSpec(
        id="trim_with_any_armor_pattern",
        title="锻造新风尚（为盔甲锻造纹饰）",
        tier="T2",
        score=30,
        skill="trim_armor",
        prereq_items=("@armor_trim_template>=1",),
        requires_prereq_items_to_plan=True,
        done_advancements=("minecraft:adventure/trim_with_any_armor_pattern",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=60.0,  # card_hit: 无（静态估时；合成盔甲路径独立打点）
        stage="graduated",
    ),
    GoalSpec(
        id="obtain_netherite_hoe",
        title="终极奉献（锻造下界合金锄）",
        tier="T3",
        score=60,
        skill="smith_netherite_hoe",
        prereq_goals=("obtain_ancient_debris", "loot_bastion"),
        done_advancements=("minecraft:husbandry/obtain_netherite_hoe",),
        done_items=("netherite_hoe>=1",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=240.0,
        stage="graduated",
        requires_landmarks=("bastion_remnant",),
    ),
    GoalSpec(
        id="brew_potion",
        title="本地酿造厂（酿造一瓶药水）",
        tier="T2",
        score=15,
        skill="brew_potion",
        skill_args=(("recipe", "mundane"),),
        prereq_goals=("obtain_blaze_rod",),
        prereq_items=(_BREW_REDSTONE_SUPPLY[0], _BREW_BOTTLE_INPUT),
        gather_when_blocked=True,
        gather_fallbacks=(_BREW_REDSTONE_SUPPLY, _brewing_sand_supply(3), _BREW_GLASS_SUPPLY),
        done_advancements=("minecraft:nether/brew_potion",),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=150.0,
        stage="graduated",
    ),
    GoalSpec(
        id="cure_zombie_villager",
        title="僵尸科医生（弱化并治愈僵尸村民）",
        tier="T3",
        score=60,
        skill="cure_zombie_villager",
        done_advancements=("minecraft:story/cure_zombie_villager",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=320.0,
        stage="graduated",
    ),

    # ---- Stage 2 Batch 2B：下界核心线（7 goals / 230 pts） ----
    GoalSpec(
        id="obtain_ancient_debris",
        title="深藏在地下（挖掘远古残骸）",
        tier="T2",
        score=60,
        skill="mine_ancient_debris",
        prereq_goals=("enter_the_nether", "prep_diamond_pickaxe"),
        done_advancements=("minecraft:nether/obtain_ancient_debris",),
        done_items=("ancient_debris>=1",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=220.0,
        stage="graduated",
    ),
    GoalSpec(
        id="obtain_blaze_rod",
        title="与火共舞（击杀烈焰人获取烈焰棒）",
        tier="T2",
        score=30,
        skill="hunt_blaze",
        # 一趟拿到 2 根算完成本趟（C-1520）：酿造与后续链都要用，少于 2 根会再来一趟。
        skill_args=(("count", 2),),
        prereq_goals=("find_fortress",),
        gather_fallbacks=(*_NETHER_FORTRESS_SUPPLY, *_NETHER_BLAZE_SHIELD_SUPPLY),
        done_advancements=("minecraft:nether/obtain_blaze_rod",),
        done_items=("blaze_rod>=1",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        requires_landmarks=("nether_fortress",),
    ),
    GoalSpec(
        id="loot_bastion",
        title="战利品（掠夺猪灵堡垒宝箱）",
        tier="T2",
        score=30,
        skill="loot_bastion",
        prereq_goals=("find_bastion",),
        done_advancements=("minecraft:nether/loot_bastion",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        requires_landmarks=("bastion_remnant",),
    ),
    GoalSpec(
        id="charge_respawn_anchor",
        title="锚已就绪（充能重生锚）",
        tier="T2",
        score=30,
        skill="charge_respawn_anchor",
        prereq_goals=("obtain_crying_obsidian",),
        done_advancements=("minecraft:nether/charge_respawn_anchor",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
    ),
    GoalSpec(
        id="obtain_crying_obsidian",
        title="谁在切洋葱（交易或获取哭泣的黑曜石）",
        tier="T2",
        score=15,
        skill="distract_piglin",
        skill_args=(("mode", "barter_crying_obsidian"),),
        prereq_goals=("enter_the_nether",),
        done_advancements=("minecraft:nether/obtain_crying_obsidian",),
        done_items=("crying_obsidian>=1",),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
    ),
    GoalSpec(
        id="distract_piglin",
        title="噢，闪亮亮（投掷金锭吸引猪灵）",
        tier="T2",
        score=5,
        skill="distract_piglin",
        skill_args=(("mode", "distract"),),
        prereq_goals=("enter_the_nether",),
        done_advancements=("minecraft:nether/distract_piglin",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=120.0,
        stage="graduated",
    ),
    GoalSpec(
        id="get_wither_skull",
        title="怪异的头颅（击杀凋灵骷髅获取头颅）",
        tier="T3",
        score=60,
        skill="hunt_wither_skull",
        prereq_goals=("find_fortress",),
        done_advancements=("minecraft:nether/get_wither_skull",),
        done_items=("wither_skeleton_skull>=1",),
        budget_s=540.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=360.0,
        stage="graduated",
        requires_landmarks=("nether_fortress",),
    ),

    # ---- Stage 2 Batch 2C：主世界 T2 顺手高分项（14 goals / 260 pts） ----
    GoalSpec(
        id="summon_iron_golem",
        title="招募援助（建造铁傀儡）",
        tier="T2",
        score=30,
        skill="summon_iron_golem",
        prereq_items=("@golem_ready",),
        done_advancements=("minecraft:adventure/summon_iron_golem",),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=110.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
    ),
    GoalSpec(
        id="sniper_duel",
        title="狙击手的对决（远距射杀骷髅）",
        tier="T2",
        score=30,
        skill="sniper_duel",
        prereq_items=("@sniper_ready",),
        done_advancements=("minecraft:adventure/sniper_duel",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
    ),
    GoalSpec(
        id="make_sign_glow",
        title="发光发热（用荧光墨囊点亮告示牌）",
        tier="T2",
        score=30,
        skill="make_sign_glow",
        prereq_items=("glow_ink_sac>=1",),
        gather_fallbacks=(("glow_ink_sac>=1", GatherGlowInk.name, ()),),
        done_advancements=("minecraft:husbandry/make_a_sign_glow",),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
    ),
    GoalSpec(
        id="axolotl_in_a_bucket",
        title="最萌捕手（用水桶捕获美西螈）",
        tier="T2",
        score=30,
        skill="catch_aquatic_mob",
        skill_args=(("target", "axolotl"),),
        prereq_goals=("smelt_iron",),
        prereq_items=("bucket|water_bucket>=1",),
        done_advancements=("minecraft:husbandry/axolotl_in_a_bucket",),
        gather_fallbacks=(
            ("bucket|water_bucket|iron_ingot>=3", "smelt_iron", (("count", 3),)),
            ("bucket|water_bucket>=1", "craft_iron_gear", (("item", "bucket"),)),
        ),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("lush_caves",),
    ),
    GoalSpec(
        id="tactical_fishing",
        title="战术性钓鱼（用水桶捞起鱼）",
        tier="T2",
        score=15,
        skill="catch_aquatic_mob",
        skill_args=(("target", "fish"), ("radius", TACTICAL_FISHING_RADIUS)),
        prereq_goals=("smelt_iron",),
        prereq_items=("@fishing_bucket_ready",),
        done_advancements=("minecraft:husbandry/tactical_fishing",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=50.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
    ),
    GoalSpec(
        id="tame_an_animal",
        title="永恒的伙伴（驯服一只动物）",
        tier="T2",
        score=15,
        skill="tame_animal",
        done_advancements=("minecraft:husbandry/tame_an_animal",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=30.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
    ),
    GoalSpec(
        id="safely_harvest_honey",
        title="与蜂共舞（篝火下安全采蜜）",
        tier="T2",
        score=15,
        skill="harvest_honey_wax",
        skill_args=(("mode", "honey"), ("radius", HIVE_OPPORTUNITY_RADIUS)),
        prereq_items=("@honey_bottle", "@honey_fire"),
        done_advancements=("minecraft:husbandry/safely_harvest_honey",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=140.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("bee_nest",),
    ),
    GoalSpec(
        id="wax_on",
        title="涂蜡（给铜块涂蜜脾）",
        tier="T2",
        score=15,
        skill="harvest_honey_wax",
        skill_args=(("mode", "wax_on"),),
        prereq_goals=("prep_wood",),
        prereq_items=(_WAX_ON_READY,),
        done_advancements=("minecraft:husbandry/wax_on",),
        gather_fallbacks=((_WAX_ON_READY, "smelt_iron", (("count", 2),)),),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=140.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("bee_nest",),
    ),
    GoalSpec(
        id="wax_off",
        title="脱蜡（用斧给涂蜡铜块脱蜡）",
        tier="T2",
        score=5,
        skill="harvest_honey_wax",
        skill_args=(("mode", "wax_off"), ("radius", HIVE_OPPORTUNITY_RADIUS)),
        prereq_goals=("wax_on",),
        prereq_items=("@wax_off_ready",),
        done_advancements=("minecraft:husbandry/wax_off",),
        gather_fallbacks=(("@wax_off_ready", "gather_wood", (("count", 2),)),),
        budget_s=180.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=100.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("bee_nest",),
    ),
    GoalSpec(
        id="avoid_vibration",
        title="潜行避声（潜行靠近幽匿感测体）",
        tier="T2",
        score=15,
        skill="biome_quick_action",
        skill_args=(("action", "avoid_vibration"),),
        done_advancements=("minecraft:adventure/avoid_vibration",),
        budget_s=240.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("deep_dark",),
    ),
    GoalSpec(
        id="brush_armadillo",
        title="轻刷犰狳（用刷子刷取犰狳鳞甲）",
        tier="T2",
        score=15,
        skill="biome_quick_action",
        skill_args=(("action", "brush_armadillo"),),
        prereq_items=("brush|feather>=1", "brush|copper_ingot>=1"),
        done_advancements=("minecraft:adventure/brush_armadillo",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("savanna|badlands",),
        biome_evidence_entities=("armadillo",),
    ),
    GoalSpec(
        id="walk_on_powder_snow_with_leather_boots",
        title="轻功雪上漂（穿皮革靴踩细雪）",
        tier="T2",
        score=15,
        skill="biome_quick_action",
        skill_args=(("action", "powder_snow"),),
        prereq_items=("@leather_boots",),
        done_advancements=("minecraft:adventure/walk_on_powder_snow_with_leather_boots",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("powder_snow",),
    ),
    GoalSpec(
        id="place_dried_ghast_in_water",
        title="干涸恶魂入水（放置干涸恶魂块并浸水）",
        tier="T2",
        score=15,
        skill="biome_quick_action",
        skill_args=(("action", "dried_ghast"),),
        prereq_goals=("enter_the_nether",),
        done_advancements=("minecraft:husbandry/place_dried_ghast_in_water",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("dried_ghast|soul_sand_valley",),
    ),
    GoalSpec(
        id="whos_the_pillager_now",
        title="现在谁才是掠夺者（用弩击杀掠夺者）",
        tier="T2",
        score=15,
        skill="biome_quick_action",
        skill_args=(("action", "crossbow_pillager"),),
        prereq_goals=("ol_betsy",),
        prereq_items=(_CROSSBOW_STOCK[0], "crossbow|iron_ingot>=1", "arrow|spectral_arrow|tipped_arrow>=2"),
        done_advancements=("minecraft:adventure/whos_the_pillager_now",),
        gather_fallbacks=(
            ("arrow|spectral_arrow|tipped_arrow>=2", "hunt_mob", (("target", "skeleton"), ("drop", "arrow"), ("count", 2))),
            _CROSSBOW_STOCK,
            ("crossbow|iron_ingot>=1", "smelt_iron", (("count", 2),)),
        ),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T2_OVERWORLD_EDITABLE,
        requires_landmarks=("pillager_outpost",),
    ),

    # ---- Stage 2 Batch 2D：末地冲刺线（4 goals / 210 pts） ----
    GoalSpec(
        id="enter_the_end",
        title="结束了？（填补末地传送门框并进入末地）",
        tier="T2",
        score=60,
        skill="enter_the_end",
        prereq_goals=("follow_ender_eye",),
        done_advancements=("minecraft:story/enter_the_end",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=280.0,
        stage="graduated",
        editable_files=_END_RUSH_EDITABLE,
    ),
    GoalSpec(
        id="enter_end_gateway",
        title="远程折跃（向末地折跃门投掷末影珍珠前往外岛）",
        tier="T2",
        score=30,
        skill="enter_end_gateway",
        prereq_goals=("enter_the_end",),
        done_advancements=("minecraft:end/enter_end_gateway",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        editable_files=_END_RUSH_EDITABLE,
    ),
    GoalSpec(
        id="find_end_city",
        title="在游戏尽头的城市（跨岛探索并抵达末地城）",
        tier="T3",
        score=60,
        skill="find_end_city",
        prereq_goals=("enter_end_gateway",),
        done_advancements=("minecraft:end/find_end_city",),
        budget_s=540.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=320.0,
        stage="graduated",
        editable_files=_END_RUSH_EDITABLE,
    ),
    GoalSpec(
        id="levitate",
        title="这上面的风景不错（在末地城借潜影贝漂浮抬升 50 格）",
        tier="T3",
        score=60,
        skill="levitate_fifty",
        prereq_goals=("find_end_city",),
        done_advancements=("minecraft:end/levitate",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=280.0,
        stage="graduated",
        editable_files=_END_RUSH_EDITABLE,
    ),

    # ---- Stage 2 Batch 2E：试炼密室与朝向放置线（5 goals / 120 pts） ----
    GoalSpec(
        id="under_lock_and_key",
        title="上锁的宝库（用试炼钥匙开启宝库）",
        tier="T2",
        score=30,
        skill="unlock_trial_vault",
        prereq_goals=("minecraft_trials_edition",),
        prereq_items=("trial_key|ominous_trial_key|netherite_sword|diamond_sword|iron_sword|stone_sword|netherite_axe|diamond_axe|iron_axe|stone_axe|mace>=1",),
        done_advancements=("minecraft:adventure/under_lock_and_key",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        editable_files=_T2_TRIALS_ORIENTED_EDITABLE,
        requires_landmarks=("trial_chambers",),
    ),
    GoalSpec(
        id="who_needs_rockets",
        title="谁还需要火箭？（向脚下发射风弹弹跳 7 格以上）",
        tier="T2",
        score=30,
        skill="wind_charge_bounce",
        prereq_goals=("minecraft_trials_edition",),
        prereq_items=("wind_charge|breeze_rod|netherite_sword|diamond_sword|iron_sword|stone_sword|netherite_axe|diamond_axe|iron_axe|stone_axe|mace>=1",),
        done_advancements=("minecraft:adventure/who_needs_rockets",),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T2_TRIALS_ORIENTED_EDITABLE,
        requires_landmarks=("trial_chambers",),
    ),
    GoalSpec(
        id="lighten_up",
        title="点亮它（点亮氧化铜灯并刮除氧化层）",
        tier="T2",
        score=15,
        skill="scrape_lit_copper_bulb",
        prereq_goals=("minecraft_trials_edition",),
        prereq_items=("netherite_axe|diamond_axe|iron_axe|copper_axe|stone_axe|golden_axe|wooden_axe>=1",),
        done_advancements=("minecraft:adventure/lighten_up",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=150.0,
        stage="graduated",
        editable_files=_T2_TRIALS_ORIENTED_EDITABLE,
        requires_landmarks=("trial_chambers",),
    ),
    GoalSpec(
        id="read_power_of_chiseled_bookshelf",
        title="知识的力量（比较器读取雕纹书架红石信号）",
        tier="T2",
        score=15,
        skill="read_chiseled_bookshelf",
        prereq_items=("@bookshelf_ready",),
        done_advancements=("minecraft:adventure/read_power_of_chiseled_bookshelf",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=140.0,
        stage="graduated",
        editable_files=_T2_TRIALS_ORIENTED_EDITABLE,
    ),
    GoalSpec(
        id="heart_transplanter",
        title="换心术（在苍白橡木原木间对齐放置嘎枝之心）",
        tier="T2",
        score=30,
        skill="transplant_creaking_heart",
        prereq_goals=("prep_wood",),
        done_advancements=("minecraft:adventure/heart_transplanter",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        editable_files=_T2_TRIALS_ORIENTED_EDITABLE,
        requires_landmarks=("pale_garden",),
    ),

    # ---- Stage 2 Batch 2F：群系与生态专项 T3 线（10 goals / 270 pts） ----
    GoalSpec(
        id="kill_mob_near_sculk_catalyst",
        title="它蔓延了（在幽匿催发体旁击杀生物）",
        tier="T3",
        score=30,
        skill="kill_near_sculk_catalyst",
        prereq_goals=("kill_a_mob",),
        done_advancements=("minecraft:adventure/kill_mob_near_sculk_catalyst",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=260.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("deep_dark",),
    ),
    GoalSpec(
        id="kill_axolotl_target",
        title="友谊的治愈力量！（协助美西螈击杀猎物）",
        tier="T3",
        score=30,
        skill="assist_axolotl_hunt",
        prereq_goals=("kill_a_mob",),
        done_advancements=("minecraft:husbandry/kill_axolotl_target",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=260.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("lush_caves",),
    ),
    GoalSpec(
        id="remove_wolf_armor",
        title="剪断关系（用剪刀卸下狼铠）",
        tier="T3",
        score=30,
        skill="manage_wolf_armor",
        skill_args=(("mode", "remove"),),
        prereq_goals=("smelt_iron", "tame_an_animal", "brush_armadillo"),
        done_advancements=("minecraft:husbandry/remove_wolf_armor",),
        gather_when_blocked=True,
        gather_fallbacks=(("shears>=1", "craft_iron_gear", (("item", "shears"),)),),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=480.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("savanna|badlands",),
        biome_evidence_entities=("wolf", "armadillo"),
    ),
    GoalSpec(
        id="repair_wolf_armor",
        title="完好如初（用犰狳鳞甲修复狼铠）",
        tier="T3",
        score=30,
        skill="manage_wolf_armor",
        skill_args=(("mode", "repair"),),
        prereq_goals=("tame_an_animal", "brush_armadillo"),
        prereq_items=("armadillo_scute>=1",),
        done_advancements=("minecraft:husbandry/repair_wolf_armor",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=480.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("savanna|badlands",),
        biome_evidence_entities=("wolf", "armadillo"),
    ),
    GoalSpec(
        id="allay_deliver_item_to_player",
        title="找到一个好朋友（让悦灵递送物品）",
        tier="T3",
        score=30,
        skill="allay_deliver_item",
        prereq_goals=("prep_wood",),
        done_advancements=("minecraft:husbandry/allay_deliver_item_to_player",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=240.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("pillager_outpost",),
    ),
    GoalSpec(
        id="ride_a_boat_with_a_goat",
        title="羊帆起航！（与山羊同乘一艘船）",
        tier="T3",
        score=30,
        skill="boat_with_goat",
        prereq_goals=("prep_wood",),
        done_advancements=("minecraft:husbandry/ride_a_boat_with_a_goat",),
        gather_when_blocked=True,
        gather_fallbacks=(("@wood_equiv>=5", "gather_wood", (("count", 2),)),),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=240.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("goat|jagged_peaks|frozen_peaks|snowy_slopes",),
    ),
    GoalSpec(
        id="silk_touch_nest",
        title="举巢搬迁（用精准采集挖下蜂巢）",
        tier="T3",
        score=30,
        skill="silk_touch_bee_nest",
        prereq_goals=("enchant_item",),  # enchant_item 不保证附魔出 silk_touch，由 SilkTouchBeeNest.blocked() 强拦截
        done_advancements=("minecraft:husbandry/silk_touch_nest",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=260.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("bee_nest",),
    ),
    GoalSpec(
        id="tadpole_in_a_bucket",
        title="呱呱坠桶（用水桶捞起蝌蚪）",
        tier="T3",
        score=30,
        skill="catch_tadpole",
        prereq_goals=("smelt_iron",),
        done_advancements=("minecraft:husbandry/tadpole_in_a_bucket",),
        gather_when_blocked=True,
        gather_fallbacks=(("bucket|water_bucket>=1", "craft_iron_gear", (("item", "bucket"),)),),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=220.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
    ),
    GoalSpec(
        id="prep_spyglass",
        title="准备望远镜（用铜锭与紫水晶碎片合成）",
        tier="T3",
        score=0,
        skill="spyglass_observe",
        skill_args=(("target", "prepare"),),
        done_items=("spyglass>=1",),
        must_hold_for_children=True,
        prereq_goals=("prep_wood",),
        prereq_items=("copper_ingot>=2",),
        gather_when_blocked=True,
        gather_fallbacks=(("copper_ingot>=2", "smelt_copper", (("target_ingots", 2),)),),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=25.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
    ),
    GoalSpec(
        id="spyglass_at_ghast",
        title="那是气球吗？（用望远镜观察恶魂）",
        tier="T3",
        score=15,
        skill="spyglass_observe",
        skill_args=(("target", "ghast"),),
        prereq_goals=("prep_spyglass", "enter_the_nether"),
        done_advancements=("minecraft:adventure/spyglass_at_ghast",),
        gather_when_blocked=True,
        gather_fallbacks=(("copper_ingot>=2", "smelt_copper", (("target_ingots", 2),)),),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
    ),
    GoalSpec(
        id="spyglass_at_parrot",
        title="那是鸟吗？（用望远镜观察鹦鹉）",
        tier="T3",
        score=15,
        skill="spyglass_observe",
        skill_args=(("target", "parrot"),),
        prereq_goals=("prep_spyglass",),
        done_advancements=("minecraft:adventure/spyglass_at_parrot",),
        budget_s=300.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        editable_files=_T3_BIOMES_EDITABLE,
        requires_landmarks=("jungle|parrot",),
    ),

    # ---- Stage 3 (Wave A, T4_PREP + T4)：高分收口与巧取（2 项准备 + 7 项计分，全部 stage="draft"） ----
    GoalSpec(
        id="prep_ominous_bottle",
        title="预备不祥之瓶（清剿掠夺者前哨站队长）",
        tier="T4_PREP",
        score=0,
        skill="sweep_outpost_captain",
        prereq_goals=("smelt_iron",),
        done_items=("ominous_bottle>=1",),
        must_hold_for_children=True,
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T4_QUICK_EDITABLE,
        requires_landmarks=("pillager_outpost",),
    ),
    GoalSpec(
        id="prep_two_cakes",
        title="预备蛋糕与音符盒（为悦灵生日做准备）",
        tier="T4_PREP",
        score=0,
        skill="allay_cake_birthday",
        skill_args=(("prep_only", True),),
        prereq_goals=("trade",),
        done_items=("cake>=2", "note_block>=1"),
        must_hold_for_children=True,
        budget_s=240.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=130.0,
        stage="graduated",
        editable_files=_T4_QUICK_EDITABLE,
        requires_landmarks=("village",),
    ),
    GoalSpec(
        id="crafters_crafting_crafters",
        title="合成器合成合成器",
        tier="T4",
        score=15,
        skill="crafter_chain",
        prereq_items=("@crafter_ready",),
        prereq_goals=("iron_tools",),
        gather_when_blocked=True,
        done_advancements=("minecraft:adventure/crafters_crafting_crafters",),
        budget_s=240.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=120.0,
        stage="graduated",
        editable_files=_T4_QUICK_EDITABLE,
    ),
    GoalSpec(
        id="craft_decorated_pot_using_only_sherds",
        title="慎重修复（仅用陶片合成饰纹陶罐）",
        tier="T4",
        score=30,
        skill="decorated_pot_sherds",
        done_advancements=("minecraft:adventure/craft_decorated_pot_using_only_sherds",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T4_QUICK_EDITABLE,
        requires_landmarks=("trial_chambers|archaeology",),
    ),
    GoalSpec(
        id="play_jukebox_in_meadows",
        title="草甸之声（在草甸演奏唱片机）",
        tier="T4",
        score=30,
        skill="jukebox_meadow",
        prereq_goals=("minecraft_trials_edition", "mine_diamond"),
        # 机会门控：音乐唱片无确定性合成路径（依赖试炼宝库/箱子/骷髅射杀苦力怕掉落），
        # 前置达成后若仍无任意 music_disc_*，由 prereq_items 机会门控静默跳过，避免反复触发 blocked() 空转。
        prereq_items=("@music_disc>=1",),
        done_advancements=("minecraft:adventure/play_jukebox_in_meadows",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        editable_files=_T4_QUICK_EDITABLE,
        requires_landmarks=("meadow",),
        requires_biome_visit=True,
    ),
    GoalSpec(
        id="voluntary_exile",
        title="自我放逐（击杀袭击队长）",
        tier="T4",
        score=30,
        skill="sweep_outpost_captain",
        prereq_goals=("smelt_iron",),
        done_advancements=("minecraft:adventure/voluntary_exile",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T4_QUICK_EDITABLE,
        requires_landmarks=("pillager_outpost",),
    ),
    GoalSpec(
        id="allay_deliver_cake_to_note_block",
        title="生日快乐歌（让悦灵向音符盒递送蛋糕）",
        tier="T4",
        score=30,
        skill="allay_cake_birthday",
        prereq_goals=("allay_deliver_item_to_player", "prep_two_cakes"),
        done_advancements=("minecraft:husbandry/allay_deliver_cake_to_note_block",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=190.0,
        stage="graduated",
        editable_files=_T4_QUICK_EDITABLE,
        requires_landmarks=("pillager_outpost",),
    ),
    GoalSpec(
        id="elytra",
        title="天空即为极限（在末地船获取鞘翅）",
        tier="T4",
        score=60,
        skill="loot_end_ship_elytra",
        prereq_goals=("find_end_city",),
        done_advancements=("minecraft:end/elytra",),
        done_items=("elytra>=1",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=260.0,
        stage="graduated",
        editable_files=_T4_END_FROGS_EDITABLE,
    ),
    GoalSpec(
        id="leash_all_frog_variants",
        title="用拴绳牵引所有青蛙变种",
        tier="T4",
        score=60,
        skill="leash_frog_variants",
        prereq_goals=("tadpole_in_a_bucket",),
        done_advancements=("minecraft:husbandry/leash_all_frog_variants",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=300.0,
        stage="graduated",
        editable_files=_T4_END_FROGS_EDITABLE,
        # 温度变体按技能就地观察，不要求跨维度；这里只门控产蝌蚪的沼泽。
        requires_landmarks=("swamp|mangrove_swamp",),
    ),
    GoalSpec(
        id="froglights",
        title="聚光灯下（集齐三种蛙明灯入包）",
        tier="T4",
        score=60,
        skill="collect_froglights",
        prereq_goals=("leash_all_frog_variants", "enter_the_nether"),
        done_advancements=("minecraft:husbandry/froglights",),
        done_items=("ochre_froglight>=1", "verdant_froglight>=1", "pearlescent_froglight>=1"),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=300.0,
        stage="graduated",
        editable_files=_T4_END_FROGS_EDITABLE,
        requires_landmarks=("basalt_deltas|bastion_remnant",),
    ),

    # ---- Stage 3 (Wave B, T4_PREP + T4)：高空贸易、劲弩手与下界终局（7 项准备 + 5 项计分，全部 stage="draft"） ----
    GoalSpec(
        id="prep_high_altitude_portal",
        title="预备建筑高度上限门户（高空传送门与村民位）",
        tier="T4_PREP",
        score=0,
        skill="trade_world_height",
        skill_args=(("prep_only", True),),
        prereq_goals=("trade", "enter_the_nether"),
        done_predicates=("landmark_reachable:high_altitude_portal",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=220.0,
        stage="graduated",
        editable_files=_T4_ARBALISTIC_HEIGHT_EDITABLE,
        requires_landmarks=("village",),
    ),
    GoalSpec(
        id="prep_piercing_iv_crossbow",
        title="预备穿透 IV 弩（为劲弩手一箭五雕做准备）",
        tier="T4_PREP",
        score=0,
        skill="arbalistic_trench_shot",
        skill_args=(("prep_only", True), ("prep_mode", "crossbow")),
        prereq_goals=("trade", "enchant_item", "ol_betsy"),
        done_predicates=("enchantment_ready:crossbow:piercing>=4",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=210.0,
        stage="graduated",
        editable_files=_T4_ARBALISTIC_HEIGHT_EDITABLE,
    ),
    GoalSpec(
        id="prep_five_unique_mobs_pack",
        title="预备五种独立低血生物桶包（为劲弩手堑壕一击做准备）",
        tier="T4_PREP",
        score=0,
        skill="arbalistic_trench_shot",
        skill_args=(("prep_only", True), ("prep_mode", "mobs")),
        prereq_goals=("tactical_fishing", "tadpole_in_a_bucket"),
        done_predicates=("mob_collection_ready>=5",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T4_ARBALISTIC_HEIGHT_EDITABLE,
    ),
    GoalSpec(
        id="prep_looting_sword",
        title="预备抢夺附魔剑（提升凋灵骷髅头颅掉率）",
        tier="T4_PREP",
        score=0,
        skill="summon_and_trap_wither",
        skill_args=(("mode", "prep_looting"),),
        prereq_goals=("trade", "enchant_item"),
        done_predicates=("enchantment_ready:sword:looting>=3",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=200.0,
        stage="graduated",
        editable_files=_T4_NETHER_ENDGAME_EDITABLE,
    ),
    GoalSpec(
        id="prep_wither_3_skulls",
        title="预备 3 颗凋灵骷髅头颅（召唤凋灵前置）",
        tier="T4_PREP",
        score=0,
        skill="summon_and_trap_wither",
        skill_args=(("mode", "prep_skulls"),),
        prereq_goals=("find_fortress", "get_wither_skull", "prep_looting_sword"),
        done_items=("wither_skeleton_skull>=3",),
        must_hold_for_children=True,
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=300.0,
        stage="graduated",
        editable_files=_T4_NETHER_ENDGAME_EDITABLE,
        requires_landmarks=("nether_fortress",),
    ),
    GoalSpec(
        id="prep_nether_star",
        title="预备下界之星（下界基岩顶卡死并击杀凋灵）",
        tier="T4_PREP",
        score=0,
        skill="summon_and_trap_wither",
        skill_args=(("mode", "nether_roof_trap"),),
        prereq_goals=("summon_wither",),
        done_items=("nether_star>=1",),
        must_hold_for_children=True,
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T4_NETHER_ENDGAME_EDITABLE,
    ),
    GoalSpec(
        id="prep_netherite_upgrade_set",
        title="预备全套下界合金升级模板与下界合金锭（各 4 份）",
        tier="T4_PREP",
        score=0,
        skill="craft_netherite_armor_set",
        skill_args=(("prep_only", True),),
        prereq_goals=("obtain_ancient_debris", "loot_bastion", "trade"),
        done_items=("netherite_upgrade_smithing_template>=4", "netherite_ingot>=4"),
        must_hold_for_children=True,
        budget_s=540.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=340.0,
        stage="graduated",
        editable_files=_T4_NETHER_ENDGAME_EDITABLE,
        requires_landmarks=("bastion_remnant",),
    ),
    GoalSpec(
        id="trade_at_world_height",
        title="星际贸易（在建筑高度上限与村民交易）",
        tier="T4",
        score=60,
        skill="trade_world_height",
        prereq_goals=("prep_high_altitude_portal",),
        done_advancements=("minecraft:adventure/trade_at_world_height",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_T4_ARBALISTIC_HEIGHT_EDITABLE,
        requires_landmarks=("village",),
    ),
    GoalSpec(
        id="arbalistic",
        title="劲弩手（单发弩箭穿透击杀五种不同生物）",
        tier="T4",
        score=100,
        skill="arbalistic_trench_shot",
        prereq_goals=("prep_piercing_iv_crossbow", "prep_five_unique_mobs_pack"),
        done_advancements=("minecraft:adventure/arbalistic",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=150.0,
        stage="graduated",
        editable_files=_T4_ARBALISTIC_HEIGHT_EDITABLE,
    ),
    GoalSpec(
        id="netherite_armor",
        title="残骸裹身（合成并装备全套下界合金盔甲）",
        tier="T4",
        score=100,
        skill="craft_netherite_armor_set",
        prereq_goals=(FULL_DIAMOND_ARMOR, "prep_netherite_upgrade_set"),
        done_advancements=("minecraft:nether/netherite_armor",),
        done_items=(
            "netherite_helmet>=1",
            "netherite_chestplate>=1",
            "netherite_leggings>=1",
            "netherite_boots>=1",
        ),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=120.0,
        stage="graduated",
        editable_files=_T4_NETHER_ENDGAME_EDITABLE,
        requires_landmarks=("bastion_remnant",),
    ),
    GoalSpec(
        id="summon_wither",
        title="凋零山庄（召唤凋灵）",
        tier="T4",
        score=100,
        skill="summon_and_trap_wither",
        skill_args=(("mode", "summon_only"),),
        prereq_goals=("prep_wither_3_skulls",),
        done_advancements=("minecraft:nether/summon_wither",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=120.0,
        stage="graduated",
        editable_files=_T4_NETHER_ENDGAME_EDITABLE,
    ),
    GoalSpec(
        id="create_beacon",
        title="带信标回家（放置并激活信标）",
        tier="T4",
        score=60,
        skill="activate_beacon",
        prereq_goals=("prep_nether_star",),
        done_advancements=("minecraft:nether/create_beacon",),
        budget_s=240.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=90.0,
        stage="graduated",
        editable_files=_T4_NETHER_ENDGAME_EDITABLE,
    ),

    # ---- Stage 3 (Wave C, T4_PREP + T4)：不祥宝库、微型村袭击与不死图腾（1 项准备 + 3 项计分，全部 stage="draft"） ----
    GoalSpec(
        id="prep_micro_village_bunker",
        title="预备微型隔离村碉堡（密封村民、床、钟与4格射击塔）",
        tier="T4_PREP",
        score=0,
        skill="win_micro_village_raid",
        skill_args=(("prep_only", True),),
        prereq_goals=("trade",),
        done_predicates=("landmark_reachable:micro_village_bunker",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=160.0,
        stage="graduated",
        editable_files=_T4_OMINOUS_EDITABLE,
        requires_landmarks=("village",),
    ),
    GoalSpec(
        id="revaulting",
        title="宝库寻宝（开启不祥试炼宝库）",
        tier="T4",
        score=60,
        skill="unlock_ominous_vault",
        prereq_goals=("prep_ominous_bottle", "minecraft_trials_edition"),
        done_advancements=("minecraft:adventure/revaulting",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=240.0,
        stage="graduated",
        editable_files=_T4_OMINOUS_EDITABLE,
        requires_landmarks=("trial_chambers",),
    ),
    GoalSpec(
        id="hero_of_the_village",
        title="村庄英雄（赢得微型村袭击并亲手补刀）",
        tier="T4",
        score=60,
        skill="win_micro_village_raid",
        prereq_goals=("prep_ominous_bottle", "prep_micro_village_bunker"),
        done_advancements=("minecraft:adventure/hero_of_the_village",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=280.0,
        stage="graduated",
        editable_files=_T4_OMINOUS_EDITABLE,
        requires_landmarks=("village",),
    ),
    GoalSpec(
        id="totem_of_undying",
        title="超越生死（受控触发不死图腾）",
        tier="T4",
        score=60,
        skill="trigger_totem_safely",
        prereq_goals=("hero_of_the_village",),
        done_advancements=("minecraft:adventure/totem_of_undying",),
        budget_s=300.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=140.0,
        stage="graduated",
        editable_files=_T4_OMINOUS_EDITABLE,
        requires_landmarks=("village",),
    ),

    # ---- Stage 3 (Wave D, T4)：炽足兽跨维度骑行与三叉戟机会投掷（3 项计分，+150 分，全部 stage="draft"） ----
    GoalSpec(
        id="ride_strider",
        title="这船真长腿（骑乘炽足兽并用诡异菌钓竿加速）",
        tier="T4",
        score=30,
        skill="ride_strider_boost",
        prereq_goals=("enter_the_nether",),
        done_advancements=("minecraft:nether/ride_strider",),
        budget_s=240.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=120.0,
        stage="graduated",
        editable_files=_T4_STRIDER_TRIDENT_EDITABLE,
    ),
    GoalSpec(
        id="ride_strider_in_overworld_lava",
        title="感觉像在家一样（在主世界岩浆骑炽足兽直线 50 格）",
        tier="T4",
        score=60,
        skill="ride_strider_overworld",
        prereq_goals=("ride_strider",),
        done_advancements=("minecraft:nether/ride_strider_in_overworld_lava",),
        budget_s=480.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=260.0,
        stage="graduated",
        editable_files=_T4_STRIDER_TRIDENT_EDITABLE,
    ),
    GoalSpec(
        id="throw_trident",
        title="抖包袱（被动机会持有三叉戟时投掷命中）",
        tier="T4",
        score=60,
        skill="throw_opportunistic_trident",
        prereq_goals=(),  # 被动机会钩子：持有三叉戟（试炼宝库/溺尸掉落）即解锁，无三叉戟时由 prereq_items 与 skill.blocked() 双重拦截
        prereq_items=("trident>=1",),
        done_advancements=("minecraft:adventure/throw_trident",),
        budget_s=120.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=30.0,
        stage="graduated",
        editable_files=_T4_STRIDER_TRIDENT_EDITABLE,
    ),

    # ---- 生态与考古线（4 项计分，+135 分，全部 stage="draft"） ----
    GoalSpec(
        id="salvage_sherd",
        title="探古寻源（考古结构刷可疑沙/沙砾出陶片）",
        tier="T2",
        score=15,
        skill="brush_archaeology",
        skill_args=(("target", "sherd"),),
        done_advancements=("minecraft:adventure/salvage_sherd",),
        budget_s=240.0,
        max_fails_per_ep=3,
        stop_loss=True,
        est_cost_s=110.0,
        stage="graduated",
        editable_files=_ARCHAEOLOGY_SNIFFER_EDITABLE,
        requires_landmarks=("archaeology|warm_ocean_ruins",),
    ),
    GoalSpec(
        id="obtain_sniffer_egg",
        title="嗅探之谜（暖水海底废墟刷可疑沙子获得嗅探兽蛋）",
        tier="T3",
        score=30,
        skill="brush_archaeology",
        skill_args=(("target", "sniffer_egg"),),
        done_advancements=("minecraft:husbandry/obtain_sniffer_egg",),
        done_items=("sniffer_egg>=1",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=180.0,
        stage="graduated",
        editable_files=_ARCHAEOLOGY_SNIFFER_EDITABLE,
        requires_landmarks=("warm_ocean_ruins|warm_ocean|archaeology",),
    ),
    GoalSpec(
        id="plant_any_sniffer_seed",
        title="昔日重现（种植火把花种子或瓶子草荚果）",
        tier="T3",
        score=30,
        skill="hatch_and_raise_sniffer",
        skill_args=(("mode", "plant_seed"),),
        prereq_goals=("obtain_sniffer_egg",),
        done_advancements=("minecraft:husbandry/plant_any_sniffer_seed",),
        budget_s=360.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=220.0,
        stage="graduated",
        editable_files=_ARCHAEOLOGY_SNIFFER_EDITABLE,
        requires_landmarks=("warm_ocean_ruins|warm_ocean|archaeology",),
    ),
    GoalSpec(
        id="feed_snifflet",
        title="小小嗅探兽（用火把花种子喂食幼年嗅探兽）",
        tier="T4",
        score=60,
        skill="hatch_and_raise_sniffer",
        skill_args=(("mode", "feed_snifflet"),),
        prereq_goals=("obtain_sniffer_egg",),
        done_advancements=("minecraft:husbandry/feed_snifflet",),
        budget_s=420.0,
        max_fails_per_ep=2,
        stop_loss=True,
        est_cost_s=260.0,
        stage="graduated",
        editable_files=_ARCHAEOLOGY_SNIFFER_EDITABLE,
        requires_landmarks=("warm_ocean_ruins|warm_ocean|archaeology",),
    ),
)

_NETHER_END_ADV_PREFIXES: tuple[str, ...] = (
    "minecraft:nether/",
    "minecraft:end/",
    "minecraft:story/enter_the_nether",
    "minecraft:story/enter_the_end",
)
_NETHER_END_EXTRA_IDS: frozenset[str] = frozenset({
    "enter_the_nether",
    "enter_the_end",
    "enter_end_gateway",
    "find_end_city",
    "levitate",
    "elytra",
    "place_dried_ghast_in_water",
    "spyglass_at_ghast",
    "prep_wither_3_skulls",
    "prep_nether_star",
    "prep_netherite_upgrade_set",
    "netherite_armor",
    "obtain_netherite_hoe",
    "froglights",
})


def _is_nether_or_end_goal(goal: GoalSpec) -> bool:
    return goal.id in _NETHER_END_EXTRA_IDS or any(
        adv.startswith(_NETHER_END_ADV_PREFIXES) for adv in goal.done_advancements
    )


def _tighten_nether_end_stop_loss(goals: tuple[GoalSpec, ...]) -> tuple[GoalSpec, ...]:
    """兑现 docs/11 §八：下界与末地高风险支线收紧止损，核心通道豁免。"""
    out: list[GoalSpec] = []
    for g in goals:
        if g.id in CORE_MAINLINE_GOALS or not _is_nether_or_end_goal(g):
            out.append(g)
            continue
        floor_s = 180.0 if g.tier in {"T2", "T3"} else 120.0
        tightened_budget = max(floor_s, round(g.budget_s * 0.5, 1))
        tightened_fails = min(g.max_fails_per_ep, 2) if g.max_fails_per_ep > 0 else 2
        out.append(replace(g, budget_s=tightened_budget, max_fails_per_ep=tightened_fails, stop_loss=True))
    return tuple(out)


GOALS = _tighten_nether_end_stop_loss(GOALS)
NETHER_END_HIGH_RISK_GOALS: frozenset[str] = frozenset(g.id for g in GOALS if _is_nether_or_end_goal(g))
GOAL_MAP: dict[str, GoalSpec] = {g.id: g for g in GOALS}


# ============================================================================
# 物资表达式求值与目标达成判据
# ============================================================================

def _gear_ready_for_goal(state: State, item: str) -> bool:
    assume_no_table = not known_gear_table(state)
    ready = gear_prerequisite_ready(state, item, assume_no_table=assume_no_table)
    if (not ready and assume_no_table and item in ("wooden_pickaxe", "stone_pickaxe")
            and gear_prerequisite_ready(state, item, assume_no_table=False)):
        card_hit("C-530", f"{item} 目标同时预算工作台，木料不足时继续补木")
    return ready


def eval_item_expr(state: State, expr: str) -> tuple[bool, int, int, str]:
    """求值单条物资判据表达式，返回 `(是否满足, 当前数量, 需要数量, 可读说明)`。"""
    raw = expr.strip()
    if ">=" in raw:
        lhs, rhs = raw.split(">=", 1)
        lhs = lhs.strip()
        need = max(1, int(rhs.strip()))
    else:
        lhs = raw
        need = 1

    if lhs.startswith("@ranged_weapon_or:"):
        if state.count("bow") or state.count("crossbow"):
            return True, need, need, f"已有弓或弩 ({need}/{need})"
        lhs = lhs.removeprefix("@ranged_weapon_or:")

    if lhs == "@trade_village_nearby":
        # Only C-978's supplied short escort must run before the village visit.
        anchor = village_run_anchor(
            state, state.st, include_blocked=True, max_distance=VILLAGE_TRAVEL_RADIUS,
        )
        near = anchor is not None and eye_to_block_dist(state.st, anchor) <= VILLAGE_RUN_DISTANCE
        if near:
            cur = int(not village_escort_ready(state, state.st))
        elif anchor is not None:
            # Use the expedition when its loadout gate is open; otherwise the trade skill
            # itself can walk the same bounded route with its own daylight/hp checks.
            cur = int(bool(OverworldExpedition.blocked(state, destination="village")))
            card_hit("C-1517", "已知村庄只剩远征航程，按远征或直达分层接近")
        else:
            cur = 0
        return cur >= need, cur, need, f"村庄交易近场 ({cur}/{need})"
    if lhs == "@bed_shears_if_funded":
        cur = int(not bed_shears_funded(state))
        return cur >= need, cur, need, f"有余铁且缺床料时先做剪刀 ({cur}/{need})"
    if lhs == "@bed_wool_source":
        cur = int(not needs_wool_for_bed(state) or can_shear_for_bed(state, state.snapshot()))
        return cur >= need, cur, need, f"床或羊毛来源 ({cur}/{need})"
    if lhs == "@bed_wood":
        cur = need if has_existing_bed(state) else bed_planks_available(state)
        return cur >= need, cur, need, f"造床木板当量 ({cur}/{need})"
    if lhs == "@crossbow_wood":
        cur = int(crossbow_wood_ready(state))
        return cur >= need, cur, need, f"弩及其备料用木材 ({cur}/{need})"
    if lhs.startswith("@crossbow_or:") or lhs == "crossbow|string":
        # A finished crossbow meets the whole threshold; ordinary | sums quantities.
        lhs = "string" if lhs == "crossbow|string" else lhs.removeprefix("@crossbow_or:")
        carried = bool(state.count("crossbow"))
        cur = need if carried else state.count(lhs)
        if lhs == "string" and (carried or need <= cur < 4):
            card_hit("C-604", "已持弩或已有两根线，不补四根线")
        elif lhs == "iron_ingot" and cur < need:
            card_hit("C-604", "缺弩且铁锭不足，启用两锭补铁候选")
        return cur >= need, cur, need, f"弩或 {lhs} ({cur}/{need})"

    if lhs.startswith("@diamond_pick_ready:"):
        batch, _, resource = lhs.removeprefix("@diamond_pick_ready:").partition(":")
        missing = int(batch) - state.count("diamond")
        if diamond_mining_supplied(state, missing, bare(state.st.get("dimension"))):
            return True, need, need, f"已有可用采钻镐或足够钻石（目标 {batch}）"
        if not resource:
            return False, 0, need, f"缺少有耐久的采钻镐（钻石目标 {batch}）"
        lhs = resource

    if lhs == _NETHER_BUNKER_INPUT:
        cur = int(_nether_bunker_ready(memo_for(state)))
        label = "已记账的下界碉堡"
        if not cur:
            card_hit("C-1362", "要塞与烈焰棒目标等待已建下界碉堡")
    elif lhs == _NETHER_GOLD_ARMOR_INPUT:
        cur = int(not state.inventory_dirty and wearing_gold_armor(state))
        label = "已穿戴的金甲"
        if not cur:
            card_hit("C-1362", "要塞与烈焰棒目标等待实际穿戴一件金甲")
    elif lhs == "@logs":
        cur = total_logs(state)
        label = "原木"
    elif lhs == "@planks":
        cur = total_planks(state)
        label = "木板"
    elif lhs == "@wood_equiv":
        cur = total_logs(state) * 4 + total_planks(state)
        label = "木板当量"
    elif lhs == "@cobble":
        cur = total_cobble(state)
        label = "圆石"
    elif lhs == "@any_pickaxe":
        cur = 1 if best_pickaxe(state) is not None else 0
        label = "任意镐"
    elif lhs == "@stone_plus_pickaxe":
        cur = 1 if best_pickaxe(state) in STONE_OR_BETTER_PICKS else 0
        label = "石镐及以上"
    elif lhs == "@iron_plus_pickaxe":
        cur = int(iron_pick_count(state) > 0)
        label = "铁镐及以上"
    elif lhs == "@diamond_plus_pickaxe":
        cur = int(diamond_pick_available(state))
        label = "钻石镐及以上"
    elif lhs == "@wood_for_pickaxe":
        ready = (
            best_pickaxe(state) is not None
            or _gear_ready_for_goal(state, "wooden_pickaxe")
        )
        cur = 1 if ready else 0
        label = "木镐所需原木/木板"
    elif lhs.startswith("@stick_stock:"):
        target = int(lhs.split(":", 1)[1])
        cur = int(state.count("stick") >= target or can_afford_gear(state, "stick"))
        label = f"已持 {target} 木棍或可继续制作"
    elif lhs == "@furnace_ready":
        ready = state.count("furnace") >= 1 or state.count("blast_furnace") >= 1
        if not ready:
            st_pos = state.st.get("pos") if isinstance(state.st, Mapping) else None
            dim = str((state.st.get("dimension") if isinstance(state.st, Mapping) else None) or "overworld").removeprefix("minecraft:").strip().lower() or "overworld"
            if isinstance(st_pos, (list, tuple)) and len(st_pos) >= 3:
                cur3 = (float(st_pos[0]), float(st_pos[1]), float(st_pos[2]))
                leases = lease_book_for(state).active_leases(dimension=dim)
                ready = any(math.dist(cur3, (l.pos[0] + 0.5, l.pos[1] + 0.5, l.pos[2] + 0.5)) <= 48.0 for l in leases)
                if not ready:
                    m = memo_for(state)
                    stations = list(m.stations("furnace", dimension=dim)) + list(m.stations("blast_furnace", dimension=dim))
                    ready = any(
                        math.dist(cur3, (p[0] + 0.5, p[1] + 0.5, p[2] + 0.5)) <= 24.0
                        for p in stations
                    )
        cur = 1 if ready else 0
        label = "背包或附近可用熔炉"
    elif lhs == _WAX_ON_READY:
        cur = int(HarvestHoneyAndWax.wax_on_supplied(state))
        label = "蜜脾、剪刀或预留外 2 铁锭"
    elif lhs == "@fishing_bucket_ready":
        cur = int(fishing_bucket_ready(state, state.st, memo_for(state)))
        label = "水桶、空桶或富余铁锭与近场工作台"
    elif lhs == "@pickaxe_prep_ready":
        cur = int(mine_pick_prep_item(state) is not None
                  or _gear_ready_for_goal(state, "wooden_pickaxe"))
        label = "可补任意镐的材料"
    elif lhs == "@stone_pick_prep_ready":
        cur = int(mine_pick_prep_item(state, stone_plus=True) is not None
                  or _gear_ready_for_goal(state, "stone_pickaxe"))
        label = "可补石镐的材料"
    elif lhs.startswith("@gear_ready:"):
        gear_item = lhs.split(":", 1)[1].strip()
        cur = int(_gear_ready_for_goal(state, gear_item))
        label = f"合成 {gear_item} 所需材料与工作台条件"
    elif lhs == "@armor_trim_template":
        cur = int(first_armor_trim_template(state) is not None)
        label = "任意盔甲纹饰锻造模板"
    elif lhs == "@music_disc":
        inv = state.inventory or {}
        disc_names = {
            str(it.get("name") or "").removeprefix("minecraft:").strip().lower()
            for it in (*(inv.get("items") or ()), inv.get("held"), inv.get("offhand"))
            if isinstance(it, Mapping)
        }
        held_row = inv.get("held") if isinstance(inv.get("held"), Mapping) else None
        held_name = str(held_row.get("name") or "").removeprefix("minecraft:").strip().lower() if held_row else ""
        held_cnt = int(held_row.get("count", 0)) if held_row else 0
        cur = sum(
            max(state.count(n), held_cnt if n == held_name else 0)
            for n in disc_names
            if n.startswith("music_disc_")
        )
        label = "任意音乐唱片"
    elif lhs == "fishing_rod|string":
        cur = need if state.count("fishing_rod") else state.count("string")
        label = lhs
    elif lhs == "bow|string":
        cur = need if state.count("bow") or state.count("crossbow") else state.count("string")
        label = lhs
    elif lhs == _BREW_BOTTLE_INPUT:
        cur = int(brewing_bottle_supplied(state))
        label = "水瓶、玻璃瓶或三块玻璃"
    elif lhs.startswith("@") and (supplied := supply_predicate(state, lhs)) is not None:
        cur = supplied
        label = lhs
    else:
        names = [x.strip() for x in lhs.split("|") if x.strip()]
        cur = sum(state.count(n) for n in names)
        label = lhs

    return cur >= need, cur, need, f"{label} ({cur}/{need})"


def check_item_expr(state: State, expr: str) -> bool:
    return eval_item_expr(state, expr)[0]


def string_goal_weight(goal_id: str, state: State, memo: Any, *, is_day: Optional[bool] = None) -> float:
    stock = _STRING_GOAL_STOCK.get(goal_id)
    if not stock or bare(state.st.get("dimension") or "overworld") != "overworld" or check_item_expr(state, stock):
        return 1.0
    day = _resolve_is_day(state, is_day)
    if string_source_observed(state, memo, is_day=day):
        return 1.0
    # A blind web scan is still possible, but only confirmed daylight allows hunting as well.
    weight = 0.15 if day is True else 0.05
    card_hit("C-612", f"{goal_id} 缺线且未见可用来源，排序乘 {weight}")
    return weight


def end_goal_bypasses_iron(goal_id: str, state: State) -> bool:
    if goal_id not in ("enter_the_end", "enter_end_gateway", "find_end_city", "levitate", "elytra"):
        return False
    dim = state.world_scope()[0]
    return dim == "the_end" or (
        goal_id == "enter_the_end" and dim == "overworld" and known_end_entry(memo_for(state))
    )


def end_entry_priority(state: State, memo) -> bool:
    return (state.world_scope()[0] == "overworld" and state.ready and state.hp >= 8
            and known_end_entry(memo, confirmed_only=True))


def goal_opportunity_available(
    goal: GoalSpec, state: State, *, memo: Any = None, completed_advs: Collection[str] = (),
    allow_diamond_prereqs: bool = False,
) -> bool:
    if goal.id in DEEP_DARK_GOALS:
        known = memo_for(state) if memo is None else memo
        if mining_context(state, state.st, known):
            return immediate_opportunity_ready(goal.id, state, state.st, known, completed_advs=completed_advs)
    if goal.id == "cure_zombie_villager":
        if CureZombieVillager.opportunity_ready(state, memo):
            card_hit("C-1415", "持有治疗物资或实见近场目标，不要求酿造进度与地标")
            return True
        return False
    if goal.id in _NETHER_FORTRESS_GOALS and in_nether(state.st):
        if state.inventory_dirty:
            return False  # Wait for fresh stock and armor slots before selecting work.
        if not hostile_clear(state.st, 12.0) and not _nether_bunker_ready(memo_for(state) if memo is None else memo):
            card_hit("C-1362", "下界缺碉堡且近处有敌怪，暂缓要塞线准备")
            return False
    if goal.id == "enter_the_end":
        if state.world_scope()[0] == "the_end" or state.count("ender_eye"):
            return True
        return known_end_entry(memo if memo is not None else memo_for(state))
    if goal.id == "place_dried_ghast_in_water" and not allow_diamond_prereqs:
        # Fixed targets can still probe for their own acquisition route.
        return goal_landmarks_satisfied(goal, memo if memo is not None else memo_for(state), state=state)
    if trial_gear_gated(goal):
        # Live gear, not an advancement or a reason for this side chain to start smelting.
        if not (not state.inventory_dirty and iron_pick_count(state) and subgoals.effective_armor_points(state) >= 6):
            known = memo_for(state) if memo is None else memo
            if goal.id == "minecraft_trials_edition":
                if _trial_tunnel_opportunity(state, known):
                    return True
                if (state.world_scope()[0] == "overworld" and not state.inventory_dirty
                        and diamond_milestone_reached(state, completed_advs)
                        and goal_landmarks_satisfied(goal, known, state=state)):
                    # Entry requires no combat; the prerequisite still restores a missing travel pick.
                    card_hit("C-1159", "钻石阶段的已知试炼密室仅需踏入，缺铁级镐先补镐，不等战斗护甲")
                    return True
            if goal_landmarks_satisfied(goal, known, state=state):
                card_hit("C-638", f"暂缓已有地标的 {goal.id}：等待当前护甲值 ≥6 和铁级镐")
            return False
    if goal.id == "tadpole_in_a_bucket":
        st = state.snapshot()
        available = tadpole_source_ready(state, st, memo if memo is not None else memo_for(state))
        if not available and bare(st.get("biome")) in ("swamp", "mangrove_swamp") and state.count("slime_ball") < 2:
            card_hit("C-1374", "仅到访沼泽且粘液球不足，没有实见捕捞来源，跳过蝌蚪目标")
        return available
    if goal.id == "bullseye":
        known = memo_for(state) if memo is None else memo
        st = state.snapshot()
        if not bullseye_opportunity_ready(state, st, known):
            return bullseye_preparation_ready(state, st, known) or (
                not state.inventory_dirty and bool(iron_pick_count(state))
                and bool(dynamic_supplies(goal.id, state, known))
            )
        if "minecraft:adventure/shoot_arrow" not in completed_advs:
            card_hit("C-812", "铁阶与标靶射击物资齐备，未完成 shoot_arrow 也放行靶心")
        return True
    if goal.id == "sniper_duel":
        return sniper_opportunity_ready(goal, state, state.snapshot(), memo if memo is not None else memo_for(state))
    if goal.id == "enchant_item":
        if enchant_goal_blocker(state, state.st, memo if memo is not None else memo_for(state)):
            return False
        if ("minecraft:story/form_obsidian" not in completed_advs and state.count("lapis_lazuli")
                and (diamond_milestone_reached(state, completed_advs) or not goal.active_prereqs(state))):
            card_hit("C-1195", "已有钻石或可复用附魔台，不等冰桶挑战即开放附魔目标")
        return True
    if goal.id == "use_lodestone":
        if lodestone_goal_blocker(state, state.st, memo if memo is not None else memo_for(state)):
            card_hit("C-1228", "无磁石兑现条件或安全铁红石预算，跳过盲派")
            return False
        return True
    if goal.id == "summon_iron_golem":
        return golem_opportunity_ready(state, memo=memo, allow_iron_prep=True)
    if goal.id == "adventuring_time":
        return not OverworldExpedition.blocked(state, destination="frontier")
    if goal.id == "prep_spyglass":
        if allow_diamond_prereqs:
            return True  # A fixed target may source copper/chest stock before finding a shard.
        return copper_supply_available(state) and SpyglassObserve.preparation_opportunity(state, memo)
    if (goal.id in ("ol_betsy", "shoot_arrow", "fishy_business")
            and bare(state.st.get("dimension") or "overworld") == "overworld"
            and not check_item_expr(state, _STRING_GOAL_STOCK[goal.id])):
        resolved_day = _resolve_is_day(state)
        memo = memo_for(state) if memo is None else memo
        if not string_source_observed(state, memo, is_day=resolved_day):
            if goal.id != "ol_betsy":
                if resolved_day is True and not is_underground(state):
                    card_hit("C-872", f"{goal.id} 白天地表缺线且未见线源，暂缓目标")
                else:
                    card_hit("C-818", f"{goal.id} 缺线，且地下或未确认白昼时没有可用线源，暂缓目标")
            elif resolved_day is True:
                card_hit("C-604", "白天缺弩和两根线，未见可采线索，暂不选扣下悬刀")
                card_hit("C-612", "白天缺弩且无同层蜘蛛或矿井线索，暂缓扣下悬刀")
            else:
                card_hit("C-760", "未确认白昼且缺弩缺线，无可采矿井线索，暂缓扣下悬刀")
            return False
    if goal.id == "ol_betsy" and not any(state.count(item) for item in AMMO):
        # Match the existing skeleton hunt fallback; other hostiles don't unlock it.
        if not nearby_hostile_observed(
            state, state.st, memo_for(state) if memo is None else memo, names=("skeleton",), radius=_HUNT_DISTANCE,
        ):
            if not craftable_arrow_ready(state):
                card_hit("C-760", "弩无可用弹药且近场未见可猎取箭的骷髅，暂缓扣下悬刀")
                return False
            card_hit("C-949", "无箭无近场骷髅，原地合箭放行扣下悬刀")
    if goal.id == "trade":
        st = state.st or {}
        known = memo_for(state) if memo is None else memo
        if bare(st.get("dimension")) == "overworld" and known.landmarks("village"):
            village = village_run_anchor(state, st, known, max_distance=VILLAGE_TRAVEL_RADIUS)
            if village is None or not village_plan_ready(state, st, village):
                return False
            if eye_to_block_dist(st, village) > VILLAGE_RUN_DISTANCE:
                card_hit("C-1517", "已知村庄在远征航程内，保留定向交易目标")
            elif village_escort_ready(state, st, known):
                card_hit("C-978", "安全白昼开放短程赴村的交易目标")
    if (goal.id == "obtain_armor" and goal.skill == "craft_iron_gear" and not iron_pick_count(state)
            and not iron_pick_lost(state, completed_advs)):
        if (plan := opening_iron_armor(state, completed_advs)) is None:
            card_hit("C-569", "首镐前现有铁料不足以制作铁靴，不展开铁甲补料链")
            return False
        card_hit("C-1343", f"原 C-1298：没有首把铁镐，现有铁料已可筹齐 {plan[0]}")
    if goal.id == "lava_bucket":
        dim = state.world_scope()[0]
        m = memo_for(state) if memo is None else memo
        if not m.query("lava_source", dimension=dim):
            if not has_surface_lava_lead(m, dim):
                card_hit("C-330", "未见岩浆源，不给岩浆桶分配目标成本")
                return False
            card_hit("C-1366", "没有旧岩浆源记录，允许岩浆池或地表地标进入战术复核")
        if not state.count("bucket") and not iron_pick_count(state):
            card_hit("C-330", "未持有首把铁级镐，延后需要新桶的目标")
            return False
    if goal.id == REINFORCE_IRON_ARMOR:
        if goal.rebuild_armor:
            return not state.inventory_dirty
        return iron_armor_earned(state, completed_advs) and next_iron_armor(state) is not None
    if not allow_diamond_prereqs and diamond_goal_needs_pick(goal.id, state):
        return False
    return not goal.requires_prereq_items_to_plan or (
        not state.inventory_dirty and all(check_item_expr(state, expr) for expr in goal.prereq_items)
    )


def is_goal_held_in_state(goal: GoalSpec, state: State) -> bool:
    """检查当前背包是否实际持有下游所需物资。"""
    held_items = goal.held_items or goal.done_items
    return bool(held_items) and all(check_item_expr(state, expr) for expr in held_items)


def _eval_done_predicate(state: State, expr: str, memo: Any = None) -> bool:
    """求值单条子目标/世界记忆复合达成谓词。"""
    raw = expr.strip()
    if not raw:
        return False
    if ">=" in raw:
        lhs, rhs = raw.split(">=", 1)
        lhs = lhs.strip()
        try:
            threshold = int(rhs.strip())
        except ValueError:
            return False
    else:
        lhs = raw
        threshold = 1

    if lhs == FULL_DIAMOND_ARMOR:
        return not state.inventory_dirty and next_diamond_armor(state) is None
    if lhs == REINFORCE_IRON_ARMOR:
        return not state.inventory_dirty and all(
            iron_armor_slot_protected(state, piece) for piece in IRON_ARMOR_REINFORCEMENT
        )

    if lhs.startswith("enchantment_ready:"):
        parts = lhs.split(":", 2)
        if len(parts) != 3:
            return False
        _, item_tag, enchant_id = parts
        item_tag, enchant_id = item_tag.strip(), enchant_id.strip()
        if not item_tag or not enchant_id:
            return False
        return subgoals.enchantment_ready(state, item_tag, enchant_id, threshold)

    if lhs == "mob_collection_ready":
        return subgoals.mob_collection_ready(state, min_unique=threshold)

    if lhs.startswith("landmark_reachable:"):
        kind = lhs.split(":", 1)[1].strip()
        if not kind:
            return False
        m = memo if memo is not None else memo_for(state)
        return bool(hasattr(m, "has_landmark") and m.has_landmark(kind, dimension="overworld"))

    return False


def is_goal_achieved(
    goal: GoalSpec,
    state: State,
    completed_advs: Collection[str] = (),
    *,
    memo: Any = None,
) -> bool:
    """检查某目标在本局是否已达成（服务端确认 advancement、背包代理判据或复合谓词任一成立）。"""
    if goal.done_advancements and any(a in completed_advs for a in goal.done_advancements):
        return True
    if goal.id == "shiny_gear" and shiny_gear_completed(state, completed_advs):
        return True
    if goal.done_items and all(check_item_expr(state, expr) for expr in goal.done_items):
        return True
    if goal.done_predicates:
        m = memo if memo is not None else memo_for(state)
        if all(_eval_done_predicate(state, expr, m) for expr in goal.done_predicates):
            return True
    return False


def is_prereq_satisfied(
    goal: GoalSpec,
    state: State,
    completed_advs: Collection[str] = (),
    *,
    memo: Any = None,
) -> bool:
    """作为下游目标前置时的满足判定：工具/工作站类前置要求当前背包确实持有（兼容 keepInventory=False）。"""
    if goal.id in ("iron_tools", "prep_diamond_pickaxe", "prep_spyglass") and state.inventory_dirty:
        return False
    if goal.must_hold_for_children and (goal.held_items or goal.done_items):
        return is_goal_held_in_state(goal, state)
    return is_goal_achieved(goal, state, completed_advs, memo=memo)


_LANDMARK_DIMS: tuple[str, ...] = ("overworld", "the_nether", "the_end")


def _biome_matches(alt: str, visited_biome: str) -> bool:
    """支持精确群系名与子变种前缀/后缀匹配（如 savanna -> windswept_savanna / savanna_plateau）。"""
    b = str(visited_biome).removeprefix("minecraft:").strip().lower()
    if not b or not alt:
        return False
    return b == alt or b.startswith(f"{alt}_") or b.endswith(f"_{alt}") or f"_{alt}_" in b


def _landmark_req_satisfied(
    req: str, memo: Any, *, state: State | None = None,
    biome_evidence_entities: tuple[str, ...] = (), requires_biome_visit: bool = False,
) -> bool:
    """For evidence-gated goals, do not fall back to navigation-only biome sightings."""
    alts = [a.strip().lower() for a in str(req).split("|") if a.strip()]
    if not alts:
        return True
    if memo is None:
        return False
    if biome_evidence_entities:
        evidence = getattr(memo, "has_biome_evidence", None)
        if not callable(evidence):
            return False
        st = (state.st or {}) if state is not None else {}
        cur_dim = str(st.get("dimension") or "overworld").removeprefix("minecraft:").strip().lower()
        return any(evidence(
            req, dimension=dim, pos=st.get("pos") if dim == cur_dim else None,
            entities=biome_evidence_entities,
        ) for dim in _LANDMARK_DIMS)
    has_lm = getattr(memo, "has_landmark", None)
    get_biomes = getattr(memo, "biomes", None)
    for dim in _LANDMARK_DIMS:
        if not requires_biome_visit and callable(has_lm) and any(has_lm(alt, dimension=dim) for alt in alts):
            return True
        if callable(get_biomes):
            visited = get_biomes(dimension=dim) or ()
            for alt in alts:
                if any(_biome_matches(alt, vb) for vb in visited):
                    return True
    return False


def goal_landmarks_satisfied(goal: GoalSpec, memo: Any, *, state: State | None = None) -> bool:
    """检查目标所需的全部结构地标/生物群系先验是否已在 WorldResourceMemo 中探明。"""
    return not unmet_required_landmarks(goal, memo, state=state)


def unmet_required_landmarks(goal: GoalSpec, memo: Any, *, state: State | None = None) -> tuple[str, ...]:
    """返回目标当前尚未在 WorldResourceMemo 中探明的地标/群系先验表达式元组。"""
    if not goal.requires_landmarks or (goal.id == "wax_on" and state is not None and state.count("honeycomb")):
        return ()
    if goal.id == "place_dried_ghast_in_water" and state is not None and carried_dried_ghast_ready(state):
        card_hit("C-1416", "主世界背包已有干涸恶魂块，免找采集地标")
        return ()
    if memo is None:
        return tuple(goal.requires_landmarks)
    if goal.id == "wax_off" and state is not None and waxed_copper_nearby(state, state.st, memo):
        return ()
    if goal.id in DEEP_DARK_GOALS and state is not None and mining_detour_target(state, state.st, memo, goal.id):
        return ()  # A nearby sculk block is evidence even without a deep_dark biome landmark.
    unmet = tuple(req for req in goal.requires_landmarks if not _landmark_req_satisfied(
        req, memo, state=state, biome_evidence_entities=goal.biome_evidence_entities,
        requires_biome_visit=goal.requires_biome_visit,
    ))
    if unmet and goal.id == "prep_ominous_bottle" and state is not None:
        # A recently observed patrol is a valid source even without a structure anchor.
        if has_ominous_bottle_source(state, state.snapshot(), memo):
            card_hit("C-690", "近期近场掠夺者或卫道士观测替代前哨站地标")
            return ()
        if memo.has_landmark("trial_chambers", dimension=state.world_scope()[0]):
            card_hit("C-690", "仅有试炼密室地标，不满足不祥之瓶的来源前置")
    if unmet and goal.id == "brush_armadillo" and any(_landmark_req_satisfied(req, memo) for req in unmet):
        card_hit("C-341", "仅有群系到访或地标线索，拦下刷犰狳目标")
    return unmet


def chain_landmarks_satisfied(chain: Sequence[GoalSpec], memo: Any, *, state: State | None = None) -> bool:
    """检查未满足前置链路上的每个目标节点是否都满足地标/群系先验。"""
    return all(goal_landmarks_satisfied(node, memo, state=state) for node in chain)


def goal_defers_to_smelting(
    goal: GoalSpec, state: State, completed_advs: Collection[str],
) -> bool:
    """Don't advertise the removal chain as the reason to start smelting."""
    return goal.id == "remove_wolf_armor" and not is_prereq_satisfied(
        GOAL_MAP["smelt_iron"], state, completed_advs,
    )


_RISKY_LANDMARKS = frozenset({"trial_chambers", "trial_vault_ominous", "pillager_outpost", "deep_dark", "ancient_city"})
_NEARBY_LANDMARK_RADIUS = 128.0


def _trial_tunnel_opportunity(state: State, memo: Any) -> bool:
    st = state.st
    pos = st.get("pos")
    if (not pos or pos[1] > 24 or state.world_scope()[0] != "overworld" or state.hp < 14
            or state.safety_intent or st.get("on_ground") is False
            or best_pickaxe(state) not in STONE_OR_BETTER_PICKS
            or not safe_for_night_work(state, st, clear_dist=8, min_hp=14)):
        return False
    from ..skills.surface_return import confirmed_surface

    # Ranking uses cached evidence only; excavation must independently confirm a roof and dry footing.
    x, y, z = block_cell(pos)
    return confirmed_surface(state) != (x, y, z) and any(
        (cell[0] - x) ** 2 + (cell[2] - z) ** 2 <= 96 ** 2
        and not memo.is_blocked(cell, dimension="overworld", category="landmark")
        for cell in memo.landmarks("trial_chambers", dimension="overworld")
    )


def _locality_bonus_multiplier(
    goal: GoalSpec, state: State, memo: Any, *, is_day: Optional[bool] = None,
) -> float:
    """Weight only observed near-field opportunities in the current dimension."""
    if not goal.requires_landmarks or not state.count("iron_pickaxe") or state.safety_intent:
        return 1.0
    st = state.st
    dim = state.world_scope()[0]
    if dim == "overworld" and (_resolve_is_day(state, is_day) is not True or is_night_shelter_window(st)):
        return 1.0
    if not safe_for_night_work(state, st, clear_dist=8.0, min_hp=8.0) or state.hp <= 8.0:
        return 1.0
    protected = state.count("shield") or _has_iron_protection(state)
    if not (protected or any(state.count(sword) for sword in _SWORD_ITEMS)):
        return 1.0
    positions = getattr(memo, "biome_or_landmark_positions", None)
    if not callable(positions):
        return 1.0
    try:
        origin = feet_pos(st)
    except Replan:
        return 1.0
    distance = 0.0
    for req in goal.requires_landmarks:
        nearest = math.inf
        risky = False
        for alt in req.split("|"):
            tag = bare(alt).strip().lower()
            d = min((math.dist(origin, block_center(cell)) for cell in positions(tag, dimension=dim)),
                    default=math.inf)
            is_risky = tag in _RISKY_LANDMARKS
            if d < nearest or (d == nearest and is_risky):
                nearest, risky = d, is_risky
        if nearest > _NEARBY_LANDMARK_RADIUS or (risky and not (protected and state.hp >= 14.0)):
            return 1.0
        distance = max(distance, nearest)
    mult = 1.60 - 0.25 * distance / _NEARBY_LANDMARK_RADIUS
    card_hit("C-333", f"已探明近场支线 {goal.id} 排序提权 {mult:.2f}x")
    return mult


# ============================================================================
# 台账契约核验、阶段过滤与链路性价比排序
# ============================================================================

def validate_ledger(
    ledger: tuple[GoalSpec, ...] = GOALS,
    registry: Optional[Mapping[str, Any]] = None,
) -> list[str]:
    """校验目标台账静态合法性：唯一 ID、无环依赖、单 candidate 纪律、已激活目标技能参数契约。"""
    reg = REGISTRY if registry is None else registry
    errors: list[str] = []
    by_id: dict[str, GoalSpec] = {}

    for g in ledger:
        if not g.id:
            errors.append("存在空目标 id")
            continue
        if g.id in by_id:
            errors.append(f"重复的目标 id: {g.id}")
            continue
        by_id[g.id] = g
        if g.stage not in GOAL_STAGES:
            errors.append(f"{g.id}: 非法 stage={g.stage!r}")
        if g.tier not in GOAL_TIERS:
            errors.append(f"{g.id}: 非法 tier={g.tier!r}")
        if g.score < 0:
            errors.append(f"{g.id}: score 不能为负数 ({g.score})")
        if g.est_cost_s <= 0:
            errors.append(f"{g.id}: est_cost_s 必须 > 0 ({g.est_cost_s})")

    candidates = [g.id for g in ledger if g.stage == "candidate"]
    if len(candidates) > 1:
        errors.append(f"单目标晋级纪律违规：同一时刻最多允许 1 个 candidate 目标，当前有 {candidates}")

    referenced_prereqs = {pid for g in ledger for pid in g.prereq_goals if pid in by_id}
    for g in ledger:
        for pid in g.prereq_goals:
            if pid not in by_id:
                errors.append(f"{g.id}: 引用了不存在的前置目标 {pid!r}")
        if g.id in referenced_prereqs and not (g.done_advancements or g.done_items or g.done_predicates):
            errors.append(
                f"{g.id}: 作为下游目标前置（prereq_goals）必须至少配置 done_advancements、done_items 或 done_predicates 之一"
            )

        if g.stage in DEFAULT_CAMPAIGN_STAGES:
            cls = reg.get(g.skill)
            if cls is None:
                errors.append(f"{g.id} (stage={g.stage}): 主技能 {g.skill!r} 未在 skills.REGISTRY 注册")
            else:
                _, arg_errs = bind_args(cls, g.args_dict)
                if arg_errs:
                    errors.append(f"{g.id}: 主技能参数 {g.args_dict} 不符合契约: {' | '.join(arg_errs)}")
            for _, fb_skill, fb_args in g.gather_fallbacks:
                fb_cls = reg.get(fb_skill)
                if fb_cls is None:
                    errors.append(f"{g.id}: 补料技能 {fb_skill!r} 未在 skills.REGISTRY 注册")
                else:
                    _, fb_errs = bind_args(fb_cls, dict(fb_args))
                    if fb_errs:
                        errors.append(f"{g.id}: 补料技能 {fb_skill} 参数非法: {' | '.join(fb_errs)}")

    # 依赖有向无环图（DAG）检测
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(gid: str) -> None:
        if gid in visited or gid not in by_id:
            return
        if gid in visiting:
            errors.append(f"目标前置依赖存在环路，涉及 {gid!r}")
            return
        visiting.add(gid)
        for pid in by_id[gid].prereq_goals:
            _dfs(pid)
        visiting.remove(gid)
        visited.add(gid)

    for gid in by_id:
        _dfs(gid)

    return errors


def normalize_goal_ids(target: Any) -> tuple[str, ...]:
    """把聚焦目标统一成去重有序的 id 元组：接受 None、"a"、"a,b" 或 ["a", "b"]。

    单目标聚焦是多目标的特例；多个目标表示「同一轮里一起追」，用来暴露只有并行时才出现的
    抢材料、共享状态与规划摇摆问题。
    """
    if not target:
        return ()
    parts = target.split(",") if isinstance(target, str) else list(target)
    out: list[str] = []
    for part in parts:
        gid = str(part).strip()
        if gid and gid not in out:
            out.append(gid)
    return tuple(out)


def resolve_active_goals(
    ledger: tuple[GoalSpec, ...] = GOALS,
    *,
    include_stages: Collection[str] = DEFAULT_CAMPAIGN_STAGES,
    target_goal: Any = None,
    state: State | None = None,
) -> tuple[GoalSpec, ...]:
    """解析定向目标的前置闭包；已确认持有空桶时，裁掉取岩浆的炼铁与铁镐前置。"""
    by_id = {g.id: g for g in ledger}
    targets = normalize_goal_ids(target_goal)
    if targets:
        unknown = [gid for gid in targets if gid not in by_id]
        if unknown:
            raise KeyError(f"未知目标 id: {', '.join(unknown)}（可选: {', '.join(by_id)}）")
        needed: set[str] = set()

        def _collect(gid: str) -> None:
            if gid in needed or gid not in by_id:
                return
            needed.add(gid)
            goal = by_id[gid]
            prereqs = goal.active_prereqs(state) if state is not None and gid in ("lava_bucket", "obtain_armor") else goal.prereq_goals
            for pid in prereqs:
                _collect(pid)

        for gid in targets:
            _collect(gid)
        return tuple(g for g in ledger if g.id in needed)

    allowed = set(include_stages)
    return tuple(g for g in ledger if g.stage in allowed)


_QUICK_CRAFT_SKILLS = frozenset({"craft_gear", "craft_iron_gear", "craft_diamond_gear"})


def craft_inputs_ready(goal: GoalSpec, state: State) -> bool:
    return _craft_materials_ready(goal.for_state(state), state)


def _craft_materials_ready(goal: GoalSpec, state: State) -> bool:
    return (goal.skill in _QUICK_CRAFT_SKILLS and bool(goal.prereq_items)
            and not state.inventory_dirty
            and all(check_item_expr(state, expr) for expr in goal.prereq_items))


def effective_goal_cost(
    goal: GoalSpec,
    telemetry: Optional[Mapping[str, Mapping[str, Any]]] = None,
    *,
    state: Optional[State] = None,
) -> float:
    """估算实测或静态成本；原料齐备时最多计 15 秒制作，不重算备料成本。"""
    if goal.id == "ol_betsy" and state is not None and not state.inventory_dirty:
        if crossbow_shot_ready(state):
            card_hit("C-604", "扣下悬刀已有武器材料和弹药，剩余成本按 25 秒估算")
            return 25.0
        ammo = sum(bool(state.count(item)) for item in AMMO)
        if ((state.count("crossbow") or (state.count("string") >= 2 and state.count("iron_ingot")))
                and (ammo == 1 and any(state.count(item) for item in ARROWS)
                     or ammo == 0 and state.count("flint") and state.count("feather"))):
            card_hit("C-1345", "弩和本地弹药接近齐备，按 35 秒估值而不受历史未命中惩罚")
            return 35.0
    # 持种时只计播种；历史遥测混入了找种子的用时。
    if (goal.id == "plant_seed" and state is not None and not state.inventory_dirty
            and any(state.count(seed) for seed in _EARLY_PLANT_SEEDS)):
        return 25.0
    if goal.id == "sleep_in_bed" and state is not None and not state.inventory_dirty:
        if not needs_wool_for_bed(state):
            return goal.est_cost_s if check_item_expr(state, "@bed_wood>=3") else 24.0
        if same_color_wool_count(state) and wool_opportunity(state, state.snapshot()):
            return 28.0
    if (goal.id == "enchant_item" and state is not None and not state.inventory_dirty
            and state.count("lapis_lazuli") >= 1 and (state.st.get("xp_level") or 0) >= 1):
        if enchant_inputs_ready(state, state.st):
            card_hit("C-1195", "附魔台与附魔材料齐备，排序只计制作和附魔耗时")
            return 30.0
        has_table = state.count("enchanting_table") > 0 or known_enchanting_table(state)
        if has_table or (diamond_pick_available(state)
                         and (state.count("obsidian") >= 4 or state.count("diamond") >= 2)):
            cost = 75.0 if has_table or state.count("book") else 95.0
            card_hit("C-1236", f"附魔准齐备按 {cost:.0f} 秒估值，不计历史未命中惩罚")
            return cost
    if goal.id == "use_lodestone" and state is not None:
        memo = memo_for(state)
        if lodestone_inputs_ready(state, state.st, memo):
            card_hit("C-1228", "磁石与指南针已齐料，估值按 35 秒且不计历史未命中惩罚")
            return 35.0
        if lodestone_redstone_available(state, state.st, memo):
            card_hit("C-1345", "磁石只缺指南针的一份红石，依可采台账估算补料及绑定")
            return 55.0
    if goal.id in ("wax_off", "make_sign_glow") and state is not None and immediate_opportunity_ready(
        goal.id, state, state.st, memo_for(state),
    ):
        card_hit("C-1374", f"{goal.id} 有近场方块及所需物资，按 15 秒估值")
        return 15.0
    funded = state is not None and _craft_materials_ready(goal, state)
    estimate = goal.est_cost_s
    prep_cost = side_prep_cost(goal, state, check_item_expr) if state is not None else 0
    if goal.id == "bullseye":
        if state is not None:
            st, memo = state.snapshot(), memo_for(state)
            if bullseye_preparation_ready(state, st, memo):
                card_hit("C-1374", "靶心持弓弩且有箭及标靶补料来源，按 45 秒估值")
                return 45.0
        if state is None or not bullseye_kit_ready(state, st, memo):
            # A previous shot doesn't estimate the time to source missing materials.
            return estimate + prep_cost if prep_cost else goal.est_cost_without_items_s or estimate
    elif not funded and goal.est_cost_without_items_s is not None:
        estimate = goal.est_cost_without_items_s
    cost = max(1.0, estimate)
    using_estimate = True
    row = telemetry.get(goal.id) if telemetry else None
    if isinstance(row, Mapping):
        episodes = int(row.get("episodes", 0) or 0)
        if episodes > 0:
            hits = int(row.get("hits", 0) or 0)
            p50_s = float(row.get("p50_elapsed_s", 0.0) or 0.0)
            if hits > 0 and p50_s > 0.0:
                hit_rate = float(row.get("hit_rate", 0.0) or 0.0)
                cost = max(1.0, p50_s / max(0.15, hit_rate))
                using_estimate = False
            elif episodes >= 3 and hits == 0:
                cost *= 4.0
    if goal.id == "ol_betsy" and (using_estimate or cost < estimate):
        # Fast historical shots don't estimate the time to restock.
        cost = max(cost, estimate)
        card_hit("C-760", "弩射尚未备妥，采用至少 150 秒的备料成本")
    if goal.id == "bullseye" and using_estimate:
        card_hit("C-812", "标靶与弓箭齐备或可就地合成，使用已备料成本")
    return min(cost, 15.0) if funded else (max(cost, estimate + prep_cost) if prep_cost else cost)


def is_goal_stopped_out(
    goal: GoalSpec,
    ep_goal_fails: Optional[Mapping[str, int]] = None,
    ep_goal_elapsed: Optional[Mapping[str, float]] = None,
) -> bool:
    """检查目标在本轮内是否已触及失败次数上限或硬时间止损线。"""
    if goal.max_fails_per_ep > 0 and ep_goal_fails is not None:
        if int(ep_goal_fails.get(goal.id, 0)) >= goal.max_fails_per_ep:
            return True
    if goal.stop_loss and goal.budget_s > 0.0 and ep_goal_elapsed is not None:
        if float(ep_goal_elapsed.get(goal.id, 0.0)) >= goal.budget_s:
            return True
    return False


_SHARED_SUBGRAPH_WEIGHT: float = 0.35
_SHARED_SUBGRAPH_CAP: int = 6
HUB_DOWNSTREAM_THRESHOLD: int = 5


def compute_downstream_counts(ledger: Collection[GoalSpec] = GOALS) -> dict[str, int]:
    """计算台账 DAG 中每个目标的传递下游依赖节点总数（不含自身）。"""
    by_id = {g.id: g for g in ledger}
    children: dict[str, list[str]] = {gid: [] for gid in by_id}
    for g in ledger:
        for pid in g.prereq_goals:
            if pid in children:
                children[pid].append(g.id)
    counts: dict[str, int] = {}
    for gid in by_id:
        seen: set[str] = set()
        stack = list(children[gid])
        while stack:
            cur = stack.pop()
            if cur not in seen and cur != gid:
                seen.add(cur)
                stack.extend(children.get(cur, ()))
        counts[gid] = len(seen)
    return counts


def compute_hub_goal_ids(
    ledger: Collection[GoalSpec] = GOALS,
    *,
    min_downstream: int = HUB_DOWNSTREAM_THRESHOLD,
) -> frozenset[str]:
    """自动由台账 DAG 下游闭包识别核心枢纽目标集合（下游节点数 >= min_downstream，无需硬编码）。"""
    threshold = max(1, int(min_downstream))
    counts = compute_downstream_counts(ledger)
    return frozenset(gid for gid, cnt in counts.items() if cnt >= threshold)


def _collect_unmet_chain(
    root: GoalSpec,
    state: State,
    by_id: Mapping[str, GoalSpec],
    *,
    completed_advs: Collection[str],
    ep_goal_fails: Optional[Mapping[str, int]],
    ep_goal_elapsed: Optional[Mapping[str, float]],
    suspended_goals: Collection[str],
    memo: Any,
    allow_diamond_prereqs: bool = False,
    node_available: Optional[Callable[[GoalSpec], bool]] = None,
) -> Optional[list[GoalSpec]]:
    """Return unmet goals in prerequisite-first order, or None for a blocked chain."""
    chain: list[GoalSpec] = []
    seen: set[str] = set()

    def _walk(node: GoalSpec, is_root: bool) -> bool:
        if node.id in seen:
            return True
        if not is_root and is_prereq_satisfied(node, state, completed_advs, memo=memo):
            return True
        if node.id in suspended_goals or is_goal_stopped_out(node, ep_goal_fails, ep_goal_elapsed):
            return False
        if not goal_opportunity_available(
            node, state, memo=memo, completed_advs=completed_advs, allow_diamond_prereqs=allow_diamond_prereqs,
        ):
            return False
        if node_available is not None and not node_available(node):
            return False
        for pid in node.active_prereqs(state, completed_advs):
            parent = by_id.get(pid)
            if parent is not None and not _walk(parent, False):
                return False
        seen.add(node.id)
        chain.append(node)
        return True

    if not _walk(root, True):
        return None
    if len(chain) > 1:
        card_hit("C-535", "共用遍历构建含未满足前置的目标链")
    elif (stock := _STRING_GOAL_STOCK.get(root.id)) and root.id != "whos_the_pillager_now" and (
        check_item_expr(state, stock) and not is_goal_achieved(GOAL_MAP["kill_a_mob"], state, completed_advs, memo=memo)
    ):
        card_hit("C-612", f"{root.id} 丝线或成品达标，不再等待怪物猎人")
    return chain


def compute_goal_marginal_rois(
    state: State,
    active_goals: Collection[GoalSpec],
    *,
    completed_advs: Collection[str] = (),
    target_goal: Any = None,
    ep_goal_fails: Optional[Mapping[str, int]] = None,
    ep_goal_elapsed: Optional[Mapping[str, float]] = None,
    telemetry: Optional[Mapping[str, Mapping[str, Any]]] = None,
    suspended_goals: Collection[str] = (),
    memo: Any = None,
) -> dict[str, float]:
    """计算每个可执行根目标在共享子图分摊后的边际 ROI，供战略菜单超长时做 Top-K 截断。"""
    resolved_memo = memo if memo is not None else memo_for(state)
    goals_tuple = tuple(g.for_state(state, completed_advs) for g in active_goals)
    by_id = {g.id: g for g in goals_tuple}
    target_ids = set(normalize_goal_ids(target_goal))

    chains: list[tuple[GoalSpec, list[GoalSpec]]] = []
    node_dependents: dict[str, set[str]] = {}
    for g in goals_tuple:
        if is_goal_achieved(g, state, completed_advs, memo=resolved_memo):
            continue
        if g.id not in target_ids and goal_defers_to_smelting(g, state, completed_advs):
            continue
        chain = _collect_unmet_chain(
            g, state, by_id, completed_advs=completed_advs, ep_goal_fails=ep_goal_fails,
            ep_goal_elapsed=ep_goal_elapsed, suspended_goals=suspended_goals, memo=resolved_memo,
        )
        if not chain:
            continue
        if (
            g.id not in target_ids
            and len(chain) == 1
            and chain[0].id == g.id
            and g.prereq_items
            and not g.gather_fallbacks
            and not all(check_item_expr(state, expr) for expr in g.prereq_items)
        ):
            continue
        if g.id not in target_ids and not chain_landmarks_satisfied(chain, resolved_memo, state=state):
            continue
        chains.append((g, chain))
        if g.score > 0:
            for x in chain:
                node_dependents.setdefault(x.id, set()).add(g.id)

    out: dict[str, float] = {}
    for g, chain in chains:
        p_score = sum(x.score for x in chain if not is_goal_achieved(x, state, completed_advs, memo=resolved_memo))
        amortized_cost = 0.0
        for x in chain:
            raw_x_cost = effective_goal_cost(x, telemetry, state=state)
            share_count = len(node_dependents.get(x.id, ()))
            extra_shares = min(_SHARED_SUBGRAPH_CAP, max(0, share_count - 1))
            amortized_cost += raw_x_cost / (1.0 + _SHARED_SUBGRAPH_WEIGHT * extra_shares)
        out[g.id] = round(p_score / max(1.0, amortized_cost), 4) if p_score > 0 else 0.0
    return out


_SWORD_ITEMS: tuple[str, ...] = ("stone_sword", "iron_sword", "diamond_sword", "netherite_sword")
_IRON_PLUS_ARMOR_ITEMS: tuple[str, ...] = (
    "iron_helmet",
    "iron_chestplate",
    "iron_leggings",
    "iron_boots",
    "diamond_helmet",
    "diamond_chestplate",
    "diamond_leggings",
    "diamond_boots",
    "netherite_helmet",
    "netherite_chestplate",
    "netherite_leggings",
    "netherite_boots",
)
_WOOL_COLORS: tuple[str, ...] = (
    "white",
    "orange",
    "magenta",
    "light_blue",
    "yellow",
    "lime",
    "pink",
    "gray",
    "light_gray",
    "cyan",
    "purple",
    "blue",
    "brown",
    "green",
    "red",
    "black",
)
_BED_ITEMS: tuple[str, ...] = tuple(f"{c}_bed" for c in _WOOL_COLORS)
_WOOL_ITEMS: tuple[str, ...] = tuple(f"{c}_wool" for c in _WOOL_COLORS)
_EARLY_RISKY_ROOT_GOALS: frozenset[str] = frozenset({
    "kill_a_mob",
    "shoot_arrow",
    "ol_betsy",
    "bullseye",
    "sniper_duel",
    "voluntary_exile",
    "two_birds_one_arrow",
    "arbalistic",
    "hero_of_the_village",
    "adventuring_time",
    "explore_nether",
    "find_fortress",
    "find_bastion",
    "minecraft_trials_edition",
    "revaulting",
})
_EARLY_IRON_SCORE_GOALS = frozenset({"iron_tools", "obtain_armor", "lava_bucket"})
_EARLY_PLANT_SEEDS = ("wheat_seeds", "pumpkin_seeds", "melon_seeds", "beetroot_seeds")
_NAKED_POST_IRON_RISKY_ROOTS: frozenset[str] = frozenset({
    "mine_diamond",
    "shiny_gear",
    "prep_diamond_pickaxe",
    FULL_DIAMOND_ARMOR,
    "form_obsidian",
    "enter_the_nether",
})
_NIGHT_UNDERGROUND_GOALS: frozenset[str] = frozenset({
    "smelt_iron",
    "mine_diamond",
    "form_obsidian",
    "mine_stone",
    "upgrade_tools",
    "prep_furnace",
    "iron_tools",
    "obtain_armor",
    REINFORCE_IRON_ARMOR,
    "shiny_gear",
    "prep_diamond_pickaxe",
    FULL_DIAMOND_ARMOR,
    "enchant_item",
})
_NIGHT_SURFACE_GOALS: frozenset[str] = frozenset({
    "prep_wood",
    "plant_seed",
    "breed_an_animal",
    "fishy_business",
    "tactical_fishing",
})
_NIGHT_COMBAT_GOALS: frozenset[str] = frozenset({
    "kill_a_mob",
    "deflect_arrow",
    "shoot_arrow",
    "ol_betsy",
    "bullseye",
    "sniper_duel",
    "voluntary_exile",
})
_HIGH_NIGHT_RISK_WEIGHT = 0.15


def _has_iron_protection(state: State) -> bool:
    return has_equipped_armor(state) or any(state.count(a) >= 1 for a in _IRON_PLUS_ARMOR_ITEMS)


def _deflect_is_ready(root_id: str, state: State, hp: float, shield: bool, iron_ingots: int) -> bool:
    return root_id == "deflect_arrow" and hp >= 12.0 and (
        shield or (iron_ingots >= 1 and total_planks(state) >= 6)
    )


def _night_activity_weight(
    step_id: str, root_id: str, *, armor: bool, shield: bool, hp: float, deflect_ready: bool,
    armor_fallback: bool = False,
) -> float:
    if step_id in _NIGHT_SURFACE_GOALS:
        return 0.5 if armor or shield else _HIGH_NIGHT_RISK_WEIGHT
    if step_id in _NIGHT_COMBAT_GOALS or root_id in _NIGHT_COMBAT_GOALS:
        # Ready deflection has its own ranking; its skill still checks combat safety.
        return 1.0 if deflect_ready or (armor and shield and hp >= 16.0) else _HIGH_NIGHT_RISK_WEIGHT
    if armor_fallback and root_id == FULL_DIAMOND_ARMOR:
        return 1.0
    return 1.6 if step_id in _NIGHT_UNDERGROUND_GOALS else 1.0


def has_taming_items(state: State) -> bool:
    return any(state.count(item) >= 1 for item in ("bone", "cod", "salmon"))


def _resolve_is_day(state: State, explicit: Optional[bool] = None) -> Optional[bool]:
    """解析昼夜布尔态（优先使用显式参数，其次 state.st.is_day 或 time_of_day）。"""
    if explicit is not None:
        return bool(explicit)
    st = state.st or {}
    if isinstance(st.get("is_day"), bool):
        return st["is_day"]
    tod = st.get("time_of_day")
    if isinstance(tod, (int, float)) and not isinstance(tod, bool) and math.isfinite(tod):
        tick = float(tod) % 24000.0
        return not (state.config.night_start <= tick < state.config.night_end)
    return None


def night_objective_is_risky(state: State, st: Mapping[str, Any], step_id: str, root_id: str) -> bool:
    """沿用夜间工作安全门，以及规则排序中最重的夜间活动降权。"""
    if (bare(st.get("dimension") or "overworld").strip().lower() or "overworld") != "overworld":
        return False
    if _resolve_is_day(state) is not False and not is_night_shelter_window(st):
        return False
    if not safe_for_night_work(state, st, clear_dist=12.0):
        return True
    hp, shield = float(st.get("health", 20.0)), state.count("shield") >= 1
    return _night_activity_weight(
        step_id, root_id, armor=_has_iron_protection(state), shield=shield, hp=hp,
        deflect_ready=_deflect_is_ready(root_id, state, hp, shield, state.count("iron_ingot")),
    ) == _HIGH_NIGHT_RISK_WEIGHT


def _has_sleep_bed_ready(state: State, memo: Any) -> bool:
    """判断背包内或记忆点位中是否已有可立即睡觉/成床的床或羊毛储备。"""
    if any(state.count(bed) >= 1 for bed in _BED_ITEMS):
        return True
    if any(state.count(wool) >= 3 for wool in _WOOL_ITEMS):
        return True
    return known_bed_for_sleep(state, memo=memo)


def survival_readiness_multiplier(
    step_goal: GoalSpec,
    root_goal: GoalSpec,
    state: State,
    completed_advs: Collection[str],
    *,
    active_goals_by_id: Optional[Mapping[str, GoalSpec]] = None,
    memo: Any = None,
    is_day: Optional[bool] = None,
) -> float:
    """计算生存就绪度门控与主世界昼夜双轨排序倍率（仅影响排序优先级，不修改原始 ROI 字段）。"""
    st = state.st or {}
    raw_hp = st.get("health", 20.0)
    try:
        hp = float(raw_hp) if raw_hp is not None and not isinstance(raw_hp, bool) else 20.0
    except (TypeError, ValueError):
        hp = 20.0
    if not math.isfinite(hp):
        hp = 20.0

    dim = str(st.get("dimension") or "overworld").removeprefix("minecraft:").strip().lower() or "overworld"
    resolved_memo = memo if memo is not None else memo_for(state)
    resolved_day = _resolve_is_day(state, is_day)

    has_sword = any(state.count(s) >= 1 for s in _SWORD_ITEMS)
    has_food_reserve = cooked_food_count(state) >= 6 or inventory_food_restore(state) >= 18
    has_shield = state.count("shield") >= 1
    has_iron_armor = _has_iron_protection(state)

    lookup = active_goals_by_id if active_goals_by_id is not None else GOAL_MAP
    smelt_iron_spec = lookup.get("smelt_iron") or GOAL_MAP["smelt_iron"]
    betsy_ready = (step_goal.id == root_goal.id == "ol_betsy"
                   and is_goal_achieved(smelt_iron_spec, state, completed_advs, memo=resolved_memo)
                   and crossbow_shot_ready(state))

    mult = 1.0

    # (a) Nearby trial entry needs no combat equipment; other risky goals keep the readiness gate.
    if (step_goal.id == root_goal.id == "minecraft_trials_edition"
            and not any(adv in completed_advs for adv in root_goal.done_advancements)
            and _trial_tunnel_opportunity(state, resolved_memo)):
        card_hit("C-705", "低处持镐且 96 格内有试炼密室，提权只需踏入的探索目标")
        mult *= 1.6
    elif not betsy_ready and not (has_sword and has_food_reserve) and root_goal.id in _EARLY_RISKY_ROOT_GOALS:
        mult *= 0.35

    # (b) Post-Iron Survival Foundation Gate
    iron_ingots = state.count("iron_ingot")
    if (
        root_goal.id in _EARLY_IRON_SCORE_GOALS
        and (iron_ingots >= 3 or (
            smelt_iron_spec is not None and any(a in completed_advs for a in smelt_iron_spec.done_advancements)
        ))
        and not is_goal_achieved(root_goal, state, completed_advs, memo=resolved_memo)
    ):
        mult *= 2.5

    iron_stage_started = (
        (smelt_iron_spec is not None and is_goal_achieved(smelt_iron_spec, state, completed_advs, memo=resolved_memo))
        or iron_ingots >= 1
        or state.count("iron_pickaxe") >= 1
    )
    if iron_stage_started:
        if not has_iron_armor and not has_shield:
            if root_goal.id in _NAKED_POST_IRON_RISKY_ROOTS or (
                dim == "overworld" and root_goal.id in NETHER_END_HIGH_RISK_GOALS
            ):
                if root_goal.id in DIAMOND_READINESS_GOALS and diamond_survival_ready(state, hp):
                    card_hit("C-330", f"{root_goal.id} 血食达标，无甲无盾也不乘 0.2")
                else:
                    mult *= 0.2
            elif root_goal.id == "allay_deliver_item_to_player":
                mult *= 0.25

    deflect_ready = _deflect_is_ready(root_goal.id, state, hp, has_shield, iron_ingots)
    if deflect_ready:
        hostile = st.get("nearest_hostile")
        skeleton_observed = isinstance(hostile, Mapping) and bare(hostile.get("name")) in SKELETONS
        overworld_night = dim == "overworld" and resolved_day is False
        mult *= 3.5 if has_shield and (overworld_night or skeleton_observed) else 2.8
    elif root_goal.id == "tactical_fishing" and (state.count("bucket") or state.count("water_bucket")):
        mult *= 2.5

    # (d) KeepInventory=False Nether/End Camp-Protection Gate (docs/11 §八 + docs/15)
    # 仅在铁器已具基础护甲/盾牌准备跨维时介入，避免与早期/裸装基础门叠加破坏既有分段斜率。
    if (
        dim == "overworld"
        and iron_stage_started
        and (has_iron_armor or has_shield)
        and root_goal.id in NETHER_END_HIGH_RISK_GOALS
    ):
        overworld_camp = resolved_memo.get_camp(dimension="overworld") if resolved_memo is not None else None
        has_camp_kit = bool(resolved_memo is not None and resolved_memo.camp_has_recovery_kit(dimension="overworld"))
        has_shelter = isinstance(overworld_camp, Mapping) and int(overworld_camp.get("shelter_tier", 0)) >= 1
        if not (has_camp_kit or has_shelter):
            mult *= 0.35

    sleep_goal = step_goal.id == "sleep_in_bed" or root_goal.id == "sleep_in_bed"
    bed_ready = False
    if dim == "overworld" and sleep_goal:
        if resolved_day is True and day_bed_prep_ready(state, st, completed_advs):
            return mult * 2.8
        bed_ready = _has_sleep_bed_ready(state, resolved_memo)
        if not bed_ready:
            bed_ready = resolved_day is False and plan_wool_dyeing(state) is not None
            if not bed_ready and not (
                hasattr(resolved_memo, "has_landmark")
                and (resolved_memo.has_landmark("sheep_flock", dimension=dim)
                     or resolved_memo.has_landmark("sheep", dimension=dim))
            ):
                mult *= 0.15
        if _can_sleep_now(st) is True and bed_ready and resolved_day is not False:
            return mult * 6.0

    # (c) Day/Night Dual-Track Weighting (Overworld only)
    if resolved_day is not None and dim == "overworld":
        if resolved_day is False:
            mult *= 6.0 if bed_ready else _night_activity_weight(
                step_goal.id, root_goal.id, armor=has_iron_armor, shield=has_shield, hp=hp,
                deflect_ready=deflect_ready,
                armor_fallback=(root_goal.id == FULL_DIAMOND_ARMOR and diamond_armor_is_optional(state, completed_advs)),
            )
        else:
            if sleep_goal:
                mult *= 0.1
            if step_goal.id == "kill_a_mob" and not st.get("nearest_hostile") and state.count("string") < 2:
                mult *= 0.15

    # 工序或根目标缺线都要降权；下游目标不能跳过前置工序的采线成本。
    string_weight = string_goal_weight(step_goal.id, state, resolved_memo, is_day=resolved_day)
    if step_goal.id != root_goal.id:
        string_weight = min(string_weight, string_goal_weight(root_goal.id, state, resolved_memo, is_day=resolved_day))
    mult *= string_weight

    # 提权只给能直接执行的驯服步骤，不给其前置目标。
    if (step_goal.id == root_goal.id == "tame_an_animal"
            and immediate_opportunity_ready("tame_an_animal", state, st, resolved_memo)):
        card_hit("C-613", "24 格内实见匹配食物的狼猫或可试乘坐骑，提权即时驯服")
        mult *= 3.5
    if betsy_ready:
        card_hit("C-604", "铁后已有可射弹药与弩或其材料，扣下悬刀排序乘 3.5")
        mult *= 3.5
    if (dim == "overworld" and step_goal.id == root_goal.id and not state.inventory_dirty
            and root_goal.id in ("ol_betsy", "bullseye")):
        target_stock = state.count("target") or (state.count("hay_block") >= 1 and state.count("redstone") >= 4)
        if target_stock or (root_goal.id == "ol_betsy" and state.count("arrow")):
            card_hit("C-1208", f"有标靶备料或弩射有箭，{root_goal.id} 的当前步骤排序乘 2")
            mult *= 2.0
    if (step_goal.id == root_goal.id == "charge_respawn_anchor"
            and dim in ("nether", "the_nether") and state.count("crying_obsidian") >= 6):
        card_hit("C-618", "下界已有六块哭泣黑曜石，直接充能目标提权")
        mult *= 2.5

    if step_goal.id == root_goal.id == "enchant_item" and enchant_inputs_ready(state, st):
        card_hit("C-1195", "实际附魔配方和经验齐备，排序乘 2.5")
        mult *= 2.5

    if dim == "overworld" and step_goal.id == root_goal.id:
        if root_goal.id == "use_lodestone" and lodestone_inputs_ready(state, st, resolved_memo):
            card_hit("C-622", "磁石与指南针齐料，磁石目标提权 2.5 倍")
            mult *= 2.5
        elif root_goal.id == "crafters_crafting_crafters" and not REGISTRY["crafter_chain"].blocked(state):
            card_hit("C-622", "合成器链齐料，目标提权 3 倍")
            mult *= 3.0

    if (step_goal.id == root_goal.id == "ride_strider" and dim in ("nether", "the_nether")
            and strider_saddle_supplied(state) and strider_rod_supplied(state)):
        card_hit("C-651", "下界炽足兽备料达标，目标排序乘 2.5")
        mult *= 2.5

    return mult


def gear_preparation_view(goal: GoalSpec, state: State, completed_advs: Collection[str]) -> GoalSpec:
    """Keep recovery on the existing ledger IDs without reopening their scoring history."""
    if goal.id == "iron_tools":
        restore = iron_pick_restore_spec(goal, state)
        goal = restore if any(adv in completed_advs for adv in goal.done_advancements) else replace(
            restore, score=goal.score, done_advancements=goal.done_advancements,
        )
    elif goal.id == REINFORCE_IRON_ARMOR:
        goal = rebuild_armor_spec(goal, state)
    elif goal.id == "prep_diamond_pickaxe":
        goal = replace(goal, prereq_goals=("iron_tools",) if not iron_pick_count(state)
                       and state.count("diamond") < 3 else ())
    if goal.prereq_goals and recovery_stock_ready(goal, state):
        return replace(goal, prereq_goals=())  # Take observed supplies before checking acquisition sites.
    if (goal.id in (REINFORCE_IRON_ARMOR, "prep_diamond_pickaxe", "prep_spyglass") and not goal.prereq_goals
            and goal.prereq_items and all(check_item_expr(state, need) for need in goal.prereq_items)
            and not state.count(goal.args_dict.get("item") or "spyglass")
            and not known_gear_table(state) and not can_afford_gear(state, "crafting_table")):
        return replace(goal, prereq_goals=("prep_wood",))
    return goal


def rank_actionable_goals(
    state: State,
    active_goals: tuple[GoalSpec, ...],
    *,
    completed_advs: Collection[str] = (),
    target_goal: Any = None,
    ep_goal_fails: Optional[Mapping[str, int]] = None,
    ep_goal_elapsed: Optional[Mapping[str, float]] = None,
    telemetry: Optional[Mapping[str, Mapping[str, Any]]] = None,
    suspended_goals: Collection[str] = (),
    memo: Any = None,
    is_day: Optional[bool] = None,
    allow_diamond_prereqs: bool = False,
    chain_available: Optional[Callable[[Sequence[GoalSpec]], bool]] = None,
    first_iron_only: bool = False,
    portal_step_cooling: Optional[Callable[[GoalSpec], bool]] = None,
    focused_gear: bool = True,
    armor_rebuild_goal: Optional[GoalSpec] = None,
    rebuild_goal: Optional[str] = None,
) -> list[GoalPlanStep]:
    """对所有尚未达成且未触发止损的目标计算未满足前置链，按共享子图边际性价比降序返回可执行步列表。"""
    resolved_memo = memo if memo is not None else memo_for(state)
    active_goals = tuple(g.for_state(state, completed_advs) for g in active_goals)
    by_id = {g.id: g for g in active_goals}
    order_idx = {g.id: idx for idx, g in enumerate(active_goals)}
    target_ids = set(normalize_goal_ids(target_goal))
    backoff_memo = resolved_memo if isinstance(resolved_memo, WorldResourceMemo) else memo_for(state)
    if not target_ids and not first_iron_only:
        rebuild_goal = campaign_rebuild_goal(state, backoff_memo, completed_advs, _resolve_is_day(state, is_day))
    focus_preps = {}
    if target_ids and focused_gear:
        if all(gid in suspended_goals or (
            (g := by_id.get(gid)) is not None and is_goal_stopped_out(g, ep_goal_fails, ep_goal_elapsed)
        ) for gid in target_ids):
            return []
        if armor_rebuild_goal is not None:
            by_id[REINFORCE_IRON_ARMOR] = armor_rebuild_goal
        if "prep_diamond_pickaxe" in target_ids and not diamond_pick_available(state):
            rebuild_goal = "prep_diamond_pickaxe"
        for gid in target_ids:
            if (g := by_id.get(gid)) is not None:
                if (prep := focus_gear_prerequisite(g, state, resolved_memo, completed_advs)) in by_id:
                    focus_preps[gid] = prep
    gear_views = set(focus_preps.values()) | {rebuild_goal}
    if "prep_diamond_pickaxe" in gear_views and not iron_pick_count(state):
        gear_views.add("iron_tools")
    for gid in gear_views:
        if gid in by_id:
            by_id[gid] = gear_preparation_view(by_id[gid], state, completed_advs)
    restore = None
    if "iron_tools" in by_id and iron_pick_restore_needed(
        state, active_goals, completed_advs, target_ids=target_ids, memo=backoff_memo,
    ):
        base_pick = by_id["iron_tools"]
        restore = gear_preparation_view(base_pick, state, completed_advs) if base_pick.done_advancements else base_pick
        by_id["iron_tools"] = restore
    core_active = not target_ids and post_iron_core_active(state, completed_advs)
    diamond_ready = not target_ids and diamond_push_ready(state, _resolve_is_day(state, is_day))
    detour = next((gid for gid in DEEP_DARK_GOALS if not target_ids and gid in by_id
                   and immediate_opportunity_ready(gid, state, state.st, backoff_memo, completed_advs=completed_advs)
                   and not is_goal_achieved(by_id[gid], state, completed_advs, memo=backoff_memo)), None)
    status = state.snapshot() if core_active or diamond_ready or detour else None
    scope = goal_env_scope(state)
    env_ranks = {}
    defer_armor_to_recovery = not target_ids and diamond_armor_is_optional(state, completed_advs)

    def allow_node(node: GoalSpec) -> bool:
        if defer_armor_to_recovery and node.id == FULL_DIAMOND_ARMOR:
            return False  # Only the deterministic post-diamond fallback can spend surplus diamonds.
        if node.id not in env_ranks:
            env_ranks[node.id] = backoff_memo.goal_env_rank(scope, node.id)
        return env_ranks[node.id] != GoalEnvRank.BLOCKED

    node_available = allow_node
    if first_iron_only:
        sleep_ready = first_iron_can_sleep(state)
        frame_ready = portal_frame_supplied(state)
        armor_ready = opening_iron_armor(state, completed_advs) is not None
        deferred_for_rush = False

        def allow_first_iron_node(node: GoalSpec) -> bool:
            nonlocal deferred_for_rush
            if (node.id in FIRST_IRON_GOALS or (node.id == "sleep_in_bed" and sleep_ready)
                    or (node.id == "obtain_armor" and armor_ready)
                    or (node.id == "enter_the_nether" and frame_ready)
                    or end_goal_bypasses_iron(node.id, state)):
                return allow_node(node)
            # Golem chains already passed the safety and surplus-material opportunity gate.
            if node.id == "summon_iron_golem":
                return allow_node(node)
            if (node.id == "enchant_item" and not node.active_prereqs(state)
                    and immediate_opportunity_ready(node.id, state, state.st, resolved_memo)):
                card_hit("C-1195", "首铁前已能直接附魔，不展开科技准备链")
                return allow_node(node)
            if (node.id == "tame_an_animal" and not state.inventory_dirty
                    and immediate_opportunity_ready(node.id, state, state.st, resolved_memo)
                    and allow_node(node)):
                card_hit("C-613", "首镐前仅放行现场可执行的驯服步骤")
                return True
            if not deferred_for_rush:
                card_hit("C-372", "规则排序推迟非首镐目标")
                deferred_for_rush = True
            return False

        node_available = allow_first_iron_node

    # 第 1 遍：收集所有可执行、未达成、未止损的 (root_goal, chain)，并统计共享子图依赖度
    actionable_chains: list[tuple[GoalSpec, list[GoalSpec], Optional[str]]] = []
    node_dependents: dict[str, set[str]] = {}
    node_downstream_score: dict[str, int] = {}
    portal_goal = by_id.get("enter_the_nether")
    ignition_focus = (
        target_ids == {"enter_the_nether"} and portal_goal is not None
        and portal_goal.prereq_items == (_PORTAL_IGNITER_INPUT,)
    )
    for spec in active_goals:
        if ignition_focus and spec.id not in target_ids:
            # The static focus closure still contains frame mining and its ancestors.
            # Don't run them as independent goals when the live cast route supersedes them.
            continue
        g = by_id[spec.id]
        prep = focus_preps.get(g.id)
        if prep and (g.id in suspended_goals or is_goal_stopped_out(g, ep_goal_fails, ep_goal_elapsed)):
            continue
        if is_goal_achieved(g, state, completed_advs, memo=resolved_memo):
            continue
        if g.id not in target_ids and goal_defers_to_smelting(g, state, completed_advs):
            continue
        if (
            g.id not in target_ids
            and not g.prereq_goals
            and g.prereq_items
            and not g.gather_fallbacks
            and not all(check_item_expr(state, expr) for expr in g.prereq_items)
        ):
            continue
        chain = _collect_unmet_chain(
            by_id[prep] if prep else g, state, by_id, completed_advs=completed_advs, ep_goal_fails=ep_goal_fails,
            ep_goal_elapsed=ep_goal_elapsed, suspended_goals=suspended_goals, memo=resolved_memo,
            allow_diamond_prereqs=allow_diamond_prereqs,
            node_available=node_available,
        )
        if not chain:
            continue
        if (
            g.id not in target_ids
            and len(chain) == 1
            and chain[0].id == g.id
            and g.prereq_items
            and not g.gather_fallbacks
            and not all(check_item_expr(state, expr) for expr in g.prereq_items)
        ):
            continue
        if g.id not in target_ids and any(
            not (core_active and node.id in EXACT_SIDE_TARGET_GOALS)
            and not goal_landmarks_satisfied(node, resolved_memo, state=state)
            for node in chain
        ):
            continue
        # 先剔除不可推进的链，再给共享前置计收益；排序后同一步只保留一条链。
        if chain_available is not None and not chain_available(chain):
            continue
        if chain_available is None and any(
            node.id == "tactical_fishing" and tactical_fishing_opportunity_reason(
                state, status if status is not None else state.snapshot(), resolved_memo,
                radius=node.args_dict.get("radius", TACTICAL_FISHING_RADIUS),
            )
            for node in chain
        ):
            continue
        if any(
            (core_active or node.id == "prep_ominous_bottle"
             or (chain_available is None and node.id == "tame_an_animal"))
            and side_target_confirmed_reachable(
                node, state, status if status is not None else state.snapshot(), resolved_memo,
                completed_advs=completed_advs,
            )
            and not (node.id == g.id == "minecraft_trials_edition" and _trial_tunnel_opportunity(state, resolved_memo))
            for node in chain
        ):
            if core_active:
                card_hit("C-387", f"战术排序暂缓缺少近场目标证据的 {g.id}")
            continue
        if prep:
            chain.append(g)
        actionable_chains.append((g, chain, prep))
        if g.score > 0:
            for x in chain:
                deps = node_dependents.setdefault(x.id, set())
                if g.id not in deps:
                    deps.add(g.id)
                    node_downstream_score[x.id] = node_downstream_score.get(x.id, 0) + g.score

    # 第 2 遍：保留原始 path_score / path_cost / roi，同时按共享子图分摊成本计算 marginal_roi 排序
    raw_candidates: list[tuple[tuple[bool, int, int, int, float, float, int], GoalPlanStep]] = []
    direct_end_entry = not target_ids and end_entry_priority(state, resolved_memo)
    for g, chain, prep in actionable_chains:
        env_retry = any(env_ranks.get(node.id) == GoalEnvRank.RETRY_LAST for node in chain)
        if (not env_retry and not target_ids and g.id == "enter_the_nether"
                and state.world_scope()[0] == "overworld"
                and state.count("obsidian") < PORTAL_OBSIDIAN_COUNT
                and not resolved_memo.has_active_portal(dimension="overworld")
                and not cast_supplied(state) and ruined_portal_site(state) is None
                and env_ranks.get("form_obsidian") == GoalEnvRank.RETRY_LAST):
            env_retry = True
        p_score = sum(x.score for x in chain if not is_goal_achieved(x, state, completed_advs, memo=resolved_memo))
        p_cost = amortized_cost = 0.0
        for x in chain:
            raw_x_cost = effective_goal_cost(x, telemetry, state=state)
            p_cost += raw_x_cost
            share_count = len(node_dependents.get(x.id, ()))
            extra_shares = min(_SHARED_SUBGRAPH_CAP, max(0, share_count - 1))
            amortized_cost += raw_x_cost / (1.0 + _SHARED_SUBGRAPH_WEIGHT * extra_shares)
        roi = p_score / max(1.0, p_cost)

        m_roi = p_score / max(1.0, amortized_cost) if p_score > 0 else 0.0
        step_shared = max(1, len(node_dependents.get(chain[0].id, ())))

        if g.id in target_ids:
            mult = 1.0
        else:
            mult = survival_readiness_multiplier(
                chain[0],
                g,
                state,
                completed_advs,
                active_goals_by_id=by_id,
                memo=resolved_memo,
                is_day=is_day,
            )
            # 下界开局顺序（C-1520）：先扫描写台账，要塞优先、无金甲不去堡垒、群系目标只在差一个时专程补。
            mult *= nether_open.nether_order_weight(g.id, state, resolved_memo)
            if (
                p_score > 0 and len(chain) == 1 and g.requires_landmarks
                and all(check_item_expr(state, expr) for expr in g.prereq_items)
                and all(
                    pid not in suspended_goals and (parent := by_id.get(pid) or GOAL_MAP.get(pid)) is not None
                    and is_prereq_satisfied(parent, state, completed_advs, memo=resolved_memo)
                    for pid in g.prereq_goals
                )
            ):
                mult *= _locality_bonus_multiplier(g, state, resolved_memo, is_day=is_day)
        sleep_prio = (
            1
            if (
                g.id not in target_ids
                and g.id == "sleep_in_bed"
                and chain[0].id == "sleep_in_bed"
                and mult >= 5.0
            )
            else 0
        )
        village_prio = 0
        if not target_ids and g.id == chain[0].id == "trade" and _resolve_is_day(state, is_day) is True:
            village_prio = int(village_run_anchor(state, state.st, resolved_memo) is not None)
        prio = (
            not env_retry,
            1 if g.id in target_ids else 0,
            max(2 * sleep_prio, village_prio),
            1 if p_score > 0 else 0,
            round(m_roi * mult, 6),
            round(roi * mult, 6),
            -order_idx[g.id],
        )
        step = GoalPlanStep(
            step_goal=chain[0],
            root_goal=g,
            chain=tuple(chain),
            path_score=p_score,
            path_cost=round(p_cost, 1),
            roi=round(roi, 4),
            shared_dependents=step_shared,
            marginal_roi=round(m_roi, 4),
            gear_prereq=prep or (g.id if g.id == rebuild_goal else None),
        )
        if g.id == step.step_goal.id == "leash_all_frog_variants" and "minecraft:story/enter_the_end" not in completed_advs:
            card_hit("C-337", "未进末地也可直接推进青蛙变体")
        raw_candidates.append((prio, step))

    if (rebuild_goal == "prep_diamond_pickaxe" and not diamond_pick_earned(completed_advs, backoff_memo)
            and not iron_pick_replacement_urgent(state)
            and any(prio[0] and step.root_goal.id == step.step_goal.id == "enchant_item"
                    for prio, step in raw_candidates)
            and immediate_opportunity_ready("enchant_item", state, state.st, backoff_memo)):
        card_hit("C-1195", "当前铁镐够用且附魔已就绪，首次钻镐不享受重建优先权")
        rebuild_goal = None

    # Before the post-diamond milestone, preserve the existing portal tie-break.
    portal_before_armor = False
    if (not target_ids and state.world_scope()[0] == "overworld" and obsidian_pick_ready(state)
            and any(step.step_goal.id == FULL_DIAMOND_ARMOR for _, step in raw_candidates)):
        portal_steps = {step.step_goal.id: step.step_goal for _, step in raw_candidates
                        if step.step_goal.id in PORTAL_CHAIN_GOALS}
        if portal_step_cooling is not None and any(map(portal_step_cooling, portal_steps.values())):
            card_hit("C-1077", "下界链仅短冷却，本拍不以零分全套钻甲兜底")
            raw_candidates = [(prio, step) for prio, step in raw_candidates
                              if step.step_goal.id != FULL_DIAMOND_ARMOR]
        else:
            portal_before_armor = any(prio[0] and step.step_goal.id in PORTAL_CHAIN_GOALS
                                      for prio, step in raw_candidates)
            if portal_before_armor:
                card_hit("C-1077", "有可用钻石镐，黑曜石与下界门优先于零分全套钻甲")

    def defer_armor(step: GoalPlanStep) -> bool:
        return portal_before_armor and step.step_goal.id == FULL_DIAMOND_ARMOR

    if not target_ids and first_diamond_precedes_lava(state, resolved_memo, completed_advs) and any(
        prio[0] and step.step_goal.id in DIAMOND_BEFORE_LAVA_GOALS for prio, step in raw_candidates
    ):
        remaining = [
            item for item in raw_candidates if item[1].step_goal.id not in LAVA_OPPORTUNITY_GOALS
            and (item[1].root_goal.id not in LAVA_OPPORTUNITY_GOALS
                 or item[1].step_goal.id in DIAMOND_BEFORE_LAVA_GOALS)
        ]
        if len(remaining) < len(raw_candidates):
            raw_candidates = remaining
            card_hit("C-1608", "战术暂缓岩浆与铸门，先完成钻石护体和钻石镐")

    if core_active or diamond_ready or detour:
        has_iron_pick = bool(iron_pick_count(state))
        golem_ready = core_active and any(
            prio[0] and step.root_goal.id == step.step_goal.id == "summon_iron_golem"
            and all(check_item_expr(state, expr) for expr in step.step_goal.prereq_items)
            for prio, step in raw_candidates
        )

        def core_rank(item):
            prio, step = item
            root_id, step_id = step.root_goal.id, step.step_goal.id
            sleep_now = root_id == step_id == "sleep_in_bed" and immediate_opportunity_ready(
                root_id, state, status, resolved_memo,
            )
            diamond_priority = diamond_goal_priority(root_id, step_id, state) if diamond_ready else 0
            # Underground casts without mold stock keep their normal priority: the skill must find a backed face.
            if (root_id == step_id == "enter_the_nether"
                    and state.count("obsidian") < resolved_memo.portal_obsidian_target()
                    and cast_supplied(state) and nether_preflight_ready(state)
                    and cast_scaffold(state)):
                if golem_ready:
                    card_hit("C-644", "钻后铁傀儡可立即开工，铸门沿用常规铁后顺序")
                else:
                    diamond_priority = QUICK_OPPORTUNITY_PRIORITY
                    card_hit("C-908", "铸门与行前物资齐备，优先于再挖钻石")
            quick_ready = (
                root_id == step_id and quick_opportunity_goal(root_id, state)
                and not (root_id == "enter_the_nether" and golem_ready)
                and (root_id != "tactical_fishing" or tactical_fishing_live_fish_seen(state, status, resolved_memo))
                and all(check_item_expr(state, expr) for expr in step.step_goal.prereq_items)
                and immediate_opportunity_ready(
                    root_id, state, status, resolved_memo, animal=step.root_goal.args_dict.get("animal", "auto"),
                    completed_advs=completed_advs,
                )
            )
            if quick_ready:
                diamond_priority = QUICK_OPPORTUNITY_PRIORITY
                if root_id == "breed_an_animal":
                    card_hit("C-824", "白天地表近场繁殖已就绪，战术排序提前兑现")
                elif root_id in NATURAL_OPPORTUNITY_GOALS:
                    card_hit("C-937", f"{root_id} 白天地表近场已就绪，战术排序提前兑现")
                elif root_id in READY_SCORE_OPPORTUNITY_GOALS:
                    card_hit("C-907", f"齐料且安全，战术将 {root_id} 排在铁后核心线前")
                    if root_id in ("summon_iron_golem", "ol_betsy", "trim_with_any_armor_pattern"):
                        card_hit("C-1390", f"{root_id} 齐料且站位安全，战术排序立即兑现")
                elif root_id == "lava_bucket":
                    card_hit("C-1359", "有空桶和近场可用岩浆源，战术排序提前兑现岩浆桶")
                elif root_id in LAVA_FOLLOWUP_GOALS:
                    card_hit("C-1366", f"装桶后铸造物资和岩浆线索就绪，战术提前 {root_id}")
            opening_score = opening_score_ready(step.root_goal, step.step_goal, state, status,
                                                resolved_memo, completed_advs)
            post_pick_boots = (opening_score and has_iron_pick and root_id == "obtain_armor"
                              and step.step_goal.args_dict.get("item") == "iron_boots")
            return (direct_end_entry and prio[0] and root_id == step_id == "enter_the_end",
                    step.root_goal.id == rebuild_goal or step.root_goal is restore,
                    not defer_armor(step), prio[0], sleep_now, opening_score and not post_pick_boots,
                    diamond_priority == QUICK_OPPORTUNITY_PRIORITY or post_pick_boots,
                    diamond_priority or (post_iron_core_priority(root_id) if core_active else 0), prio)

        raw_candidates.sort(key=core_rank, reverse=True)
        if raw_candidates:
            first = raw_candidates[0][1]
            if (any(step.step_goal.id == "mine_diamond" for _, step in raw_candidates)
                    and opening_score_ready(first.root_goal, first.step_goal, state, status,
                                            resolved_memo, completed_advs)):
                card_hit("C-1234", f"先派 {first.root_goal.id}，后派首次采钻")
            if first.root_goal.id == first.step_goal.id == "tactical_fishing":
                card_hit("C-780", "近岸捞鱼已就绪，战术排序优先兑现后再推进铁后主线")
            elif diamond_ready and diamond_goal_priority(first.root_goal.id, first.step_goal.id, state):
                if any(step.root_goal.id == "obtain_armor" for _, step in raw_candidates):
                    card_hit("C-475", f"战术排序将 {first.root_goal.id} 排在铁甲前")
            elif core_active and post_iron_core_priority(first.root_goal.id):
                if any(not post_iron_core_priority(step.root_goal.id) for _, step in raw_candidates):
                    card_hit("C-387", "战术排序将铁后核心步骤排在支线之前")
    else:
        raw_candidates.sort(
            key=lambda item: (
                direct_end_entry and item[0][0] and item[1].root_goal.id == item[1].step_goal.id == "enter_the_end",
                item[1].root_goal.id == rebuild_goal or item[1].root_goal is restore,
                not defer_armor(item[1]), item[0],
            ), reverse=True,
        )

    deduped: list[GoalPlanStep] = []
    seen_step_ids: set[str] = set()
    for _, step in raw_candidates:
        if step.step_goal.id in seen_step_ids:
            continue
        seen_step_ids.add(step.step_goal.id)
        deduped.append(step)
    if deduped and deduped[0].root_goal is restore:
        card_hit("C-688", f"已得铁镐进度但无可用镐，优先展开补镐步骤 {deduped[0].step_goal.id}")
    return deduped


def diagnose_goal_gap(
    goal: GoalSpec,
    state: State,
    completed_advs: Collection[str] = (),
    ledger: tuple[GoalSpec, ...] = GOALS,
    *,
    memo: Any = None,
) -> dict[str, Any]:
    """诊断目标当前尚未达成的精确卡点（已完成前置、缺失前置、瓶颈目标与物资缺口）。"""
    goal = goal.for_state(state, completed_advs)
    resolved_memo = memo if memo is not None else memo_for(state)
    by_id = {g.id: g for g in ledger}
    ordered_prereqs: list[GoalSpec] = []
    seen: set[str] = set()

    def _collect_prereqs(node: GoalSpec) -> None:
        for pid in node.active_prereqs(state, completed_advs):
            p = by_id.get(pid)
            if p is None or p.id in seen:
                continue
            _collect_prereqs(p)
            seen.add(p.id)
            ordered_prereqs.append(p)

    _collect_prereqs(goal)
    completed_prereqs = [p.id for p in ordered_prereqs if is_prereq_satisfied(p, state, completed_advs, memo=resolved_memo)]
    missing_prereqs = [p.id for p in ordered_prereqs if not is_prereq_satisfied(p, state, completed_advs, memo=resolved_memo)]

    bottleneck = by_id[missing_prereqs[0]].for_state(state, completed_advs) if missing_prereqs else goal
    missing_items: list[str] = []
    expected_items = bottleneck.done_items
    if bottleneck.id != goal.id and bottleneck.must_hold_for_children:
        expected_items = bottleneck.held_items or expected_items
    for expr in (*bottleneck.prereq_items, *expected_items):
        ok, _, _, desc = eval_item_expr(state, expr)
        if not ok and desc not in missing_items:
            missing_items.append(desc)
    for req_expr, _, _ in bottleneck.gather_fallbacks:
        ok, _, _, desc = eval_item_expr(state, req_expr)
        if not ok and desc not in missing_items:
            missing_items.append(desc)

    if bottleneck.id != goal.id:
        summary = f"目标 {goal.id} 卡在前置 {bottleneck.id}（{bottleneck.title}），缺口：{', '.join(missing_items) or '尚未执行完成'}"
    else:
        summary = f"目标 {goal.id}（{goal.title}）前置已齐备，缺口：{', '.join(missing_items) or '待触发达成判据'}"

    return {
        "goal_id": goal.id,
        "goal_title": goal.title,
        "tier": goal.tier,
        "score": goal.score,
        "skill": goal.skill,
        "skill_args": goal.args_dict,
        "completed_prereqs": completed_prereqs,
        "missing_prereqs": missing_prereqs,
        "bottleneck_goal_id": bottleneck.id,
        "bottleneck_skill": bottleneck.skill,
        "missing_items": missing_items,
        "editable_files": list(goal.editable_files),
        "summary": summary,
    }


def load_goal_telemetry(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """读取隔离落盘的挂机实测成本 JSON（不存在或损坏时安全回退空字典）。"""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        goals_obj = data.get("goals") if isinstance(data, dict) else None
        return dict(goals_obj) if isinstance(goals_obj, dict) else {}
    except Exception:
        return {}
