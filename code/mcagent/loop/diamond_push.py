"""Post-iron progression, equipment upgrades and shared side-target evidence."""
from __future__ import annotations

from itertools import chain
import math

from ..cardhit import card_hit
from ..runtime import Replan, is_night_shelter_window
from ..skills.animal_husbandry import FEEDS
from ..skills.archaeology_sniffer import ARCHAEOLOGY_LANDMARKS
from ..skills.axolotl_hunt import axolotl_capture_blocked, axolotl_hunt_blocked
from ..skills.deep_dark import AVOID_GOAL, GOALS as DEEP_DARK_GOALS, deep_dark_target_blocked
from ..skills.diamond import (
    DIAMOND_ARMOR_ORDER, _already_has_gear, diamond_armor_equipped, diamond_gear_inputs_ready, diamond_night_site,
)
from ..skills.iron_gear import (
    EARLY_IRON_GEAR, FIRST_IRON_BOOTS_INGOTS, _affordable, first_pick_and_armor_funded, iron_pick_lost,
    next_early_iron_gear, next_iron_armor, opening_iron_armor,
)
from ..skills.items import bare
from ..skills.mine_return import is_in_known_mine
from ..skills.night_shelter import covered_landmark_mine, is_night_pickaxe_window, safe_for_night_work
from ..skills.pick_budget import (
    IRON_ARMOR_ORDER, IRON_PICK_INGOTS, deep_descent_pick_deficit, iron_pick_count, iron_pick_entries,
    iron_pick_replacement_due, iron_pick_reserve, iron_pick_status, total_iron_pick_durability,
)
from ..skills.recipes import RECIPES
from ..skills.sightline import block_center, feet_pos
from ..skills.surface_return import is_underground
from ..skills.survival_farm import breeding_flock_anchor
from ..skills.survival_fish import FISH_WATER_RADIUS, cached_cast_water_seen
from ..skills.survival_food import cooked_food_count, inventory_food_restore
from ..skills.t2_overworld import (
    HIVE_OPPORTUNITY_RADIUS, TACTICAL_FISHING_RADIUS, TAMING_ENTITY_TYPES, TAMING_RADIUS, _FISH_WATER_MIN_Y,
    BiomeQuickAction, CatchAquaticMob, SummonIronGolem, carried_dried_ghast_ready, fishing_bucket_ready,
    fishing_stance_safe, fishing_water_anchor_seen, live_fish, observed_taming_target, waxed_copper_nearby,
)
from ..skills.t3_biomes import KillNearSculkCatalyst, SilkTouchBeeNest, tadpole_source_ready
from ..skills.world_memo import memo_for
from .subgoals import tool_ready

DIAMOND_DEFERRED_GOALS = frozenset({
    "wax_on", "breed_an_animal", "tame_an_animal", "plant_seed",
    "heart_transplanter", "safely_harvest_honey", "crafters_crafting_crafters",
    "brush_armadillo", "tadpole_in_a_bucket", "leash_all_frog_variants", "axolotl_in_a_bucket",
    "ride_a_boat_with_a_goat", "spyglass_at_parrot",
})
SMALL_GOALS = DIAMOND_DEFERRED_GOALS | {"lava_bucket", "sleep_in_bed", "tactical_fishing"}
FULL_DIAMOND_ARMOR = "full_diamond_armor"
REINFORCE_IRON_ARMOR = "reinforce_iron_armor"
DIAMOND_GEAR_PHASES = ("shiny_gear", "prep_diamond_pickaxe", FULL_DIAMOND_ARMOR)
DIAMOND_READINESS_GOALS = frozenset(("mine_diamond", *DIAMOND_GEAR_PHASES))
_MIN_PICK_USES = 80


POST_IRON_CORE_ORDER = (
    "iron_tools", REINFORCE_IRON_ARMOR, "mine_diamond", "shiny_gear", "obtain_armor",
    "prep_diamond_pickaxe",
    "summon_iron_golem",
    "form_obsidian", "enter_the_nether",
)
POST_IRON_CORE_GOALS = frozenset((*POST_IRON_CORE_ORDER, "smelt_iron"))
_CORE_PRIORITY = {goal: priority for priority, goal in enumerate(
    reversed((*POST_IRON_CORE_ORDER, "smelt_iron")), start=1,
)}
_DIAMOND_PRIORITY = {
    goal: priority for priority, goal in enumerate(
        ("prep_diamond_pickaxe", "mine_diamond", "shiny_gear", REINFORCE_IRON_ARMOR),
        start=len(_CORE_PRIORITY) + 1,
    )
}
_FUNDED_BOOTS_PRIORITY = max(_DIAMOND_PRIORITY.values()) + 1
QUICK_OPPORTUNITY_PRIORITY = _FUNDED_BOOTS_PRIORITY + 1
HIVE_GOALS = frozenset({"wax_on", "safely_harvest_honey"})
NATURAL_OPPORTUNITY_GOALS = HIVE_GOALS | {"tadpole_in_a_bucket"}
READY_SCORE_OPPORTUNITY_GOALS = frozenset({
    "use_lodestone", "crafters_crafting_crafters", "enchant_item", "make_sign_glow", "wax_off",
    "summon_iron_golem", "ol_betsy", "trim_with_any_armor_pattern",
})
LAVA_FOLLOWUP_GOALS = frozenset({"form_obsidian", "enter_the_nether"})
QUICK_OPPORTUNITY_GOALS = (
    NATURAL_OPPORTUNITY_GOALS | READY_SCORE_OPPORTUNITY_GOALS | LAVA_FOLLOWUP_GOALS | DEEP_DARK_GOALS
    | {"tactical_fishing", "breed_an_animal", "lava_bucket", "shoot_arrow"}
)
# Sleep has its own timed opportunity.
IMMEDIATE_OPPORTUNITY_GOALS = QUICK_OPPORTUNITY_GOALS | {"deflect_arrow", "tame_an_animal"}
_ANIMAL_TARGETS = {
    "brush_armadillo": ("armadillo",),
    "ride_a_boat_with_a_goat": ("goat",),
    "spyglass_at_parrot": ("parrot",),
    "leash_all_frog_variants": ("frog", "tadpole"),
    "tame_an_animal": TAMING_ENTITY_TYPES,
    "breed_an_animal": tuple(FEEDS),
}
EXACT_SIDE_TARGET_GOALS = frozenset((
    *_ANIMAL_TARGETS, "tadpole_in_a_bucket", "axolotl_in_a_bucket", "kill_axolotl_target", "heart_transplanter",
))
_SURFACE_GOALS = frozenset(_ANIMAL_TARGETS) | HIVE_GOALS | {
    "heart_transplanter", "plant_seed",
}
_SURFACE_LANDMARKS = frozenset({
    "bee_nest", "village", "pillager_outpost", "meadow", "powder_snow",
    "savanna", "badlands", "swamp", "mangrove_swamp", "jungle", "goat", "jagged_peaks",
    "frozen_peaks", "snowy_slopes", "pale_garden", "warm_ocean", "warm_ocean_ruins",
})
_UNDERGROUND_LANDMARKS = frozenset({
    "deep_dark", "ancient_city", "lush_caves", "axolotl", "trial_chambers",
    "trial_chambers_entrance", "trial_vault_ominous", "amethyst_geode", "mineshaft",
})
_OCEAN_SURFACE_Y = 63
SIDE_TRIP_MAX_S = 600.0
SIDE_TRIP_COOLDOWN_S = 1800.0


def quick_opportunity_goal(goal_id, state):
    # Local shots and bucket runs do not displace first-pick work.
    return goal_id in QUICK_OPPORTUNITY_GOALS and (
        goal_id not in ("lava_bucket", "shoot_arrow") or (not state.inventory_dirty and iron_pick_count(state) > 0)
    )


def diamond_milestone_reached(state, completed_advs):
    return ("minecraft:story/mine_diamond" in completed_advs
            or "minecraft:story/mine_diamond" in state.completed_advancements
            or (not state.inventory_dirty and state.count("diamond") > 0))


def diamond_pick_available(state):
    return not state.inventory_dirty and any(name != "iron_pickaxe" for name, _, _ in iron_pick_entries(state))


def observe_diamond_pick(state):
    if diamond_pick_available(state):
        memo_for(state).record_diamond_pick()


def diamond_pick_earned(completed_advs, memo):
    # Unlike iron_tools, the pick craft itself has no vanilla advancement.
    return "prep_diamond_pickaxe" in completed_advs or memo.has_diamond_pick_history()


def _side_landmark_requirements(goal, state):
    if goal.id == "prep_spyglass" and not state.count("amethyst_shard") and not state.count("spyglass"):
        return ("amethyst_geode",)
    if goal.id == "wax_on" and state.count("honeycomb"):
        return ()  # In-hand wax is handled by the immediate-opportunity path.
    if goal.id == "place_dried_ghast_in_water" and carried_dried_ghast_ready(state):
        card_hit("C-1416", "随身干涸恶魂块无需估算采集路线")
        return ()  # The acquisition route is irrelevant once the block is in hand.
    return goal.requires_landmarks


def _water_breathing_ready(status):
    return any(
        bare(effect.get("name")) == "water_breathing"
        and type(duration := effect.get("duration_s")) in (int, float) and duration > 0
        for effect in status.get("effects") or () if isinstance(effect, dict)
    )


def side_landmark_travel(goal, state, status, memo):
    """Estimate travel on an available route; memory evidence alone does not clear a route veto."""
    from ..skills.landmark_nav import available_landmark_anchors, landmark_route_cooling

    requirements = _side_landmark_requirements(goal, state)
    if not requirements:
        return None
    try:
        origin = feet_pos(status)
    except Replan:
        return None
    dim = state.world_scope()[0]
    underground = dim == "overworld" and (covered_landmark_mine(state, status) or is_underground(state))
    travel, needs_surface = 0.0, False
    for req in requirements:
        if landmark_route_cooling(state, status, req, memo):
            return None
        best = None
        nearest = math.inf
        tags = req.split("|")
        archaeology = "archaeology" in tags
        arch_cooling = archaeology and landmark_route_cooling(state, status, ARCHAEOLOGY_LANDMARKS, memo)
        # The brush skill tries actual ruins before falling back to the biome.
        known_ruins = archaeology and "warm_ocean" in tags and memo.biome_or_landmark_positions(
            ARCHAEOLOGY_LANDMARKS, dimension=dim,
        )
        needs_breath = archaeology and not _water_breathing_ready(status)
        for tag in tags:
            if (arch_cooling and tag in ("archaeology", "warm_ocean_ruins", "warm_ocean")
                    or tag == "warm_ocean" and known_ruins
                    or ("|" in req and landmark_route_cooling(state, status, tag, memo))):
                continue
            buried = dim == "overworld" and tag in _UNDERGROUND_LANDMARKS
            for pos in available_landmark_anchors(
                memo, memo.biome_or_landmark_positions(tag, dimension=dim), dimension=dim,
            ):
                if tag == "bee_nest" and memo.is_region_blocked(f"nest_campfire:{dim}", pos):
                    continue
                distance = math.dist(origin, block_center(pos))
                if distance < nearest:
                    nearest, best = distance, (pos, buried, tag)
        if best is None:
            return None
        pos, buried, tag = best
        # Do not price a dry fallback when the brush skill would head to the nearer wet anchor.
        if needs_breath:
            if tag == "warm_ocean":
                return None
            if tag in ("archaeology", "warm_ocean_ruins"):
                warm_ruins = memo.biome_or_landmark_positions("warm_ocean_ruins", dimension=dim)
                wet_cells = {
                    cell for cell in chain(warm_ruins, memo.biome_or_landmark_positions("archaeology", dimension=dim))
                    if cell[1] < _OCEAN_SURFACE_Y
                }
                if pos in wet_cells:
                    if pos not in warm_ruins:
                        card_hit("C-1176", "无水下呼吸，挂起仅以考古标签登记的水下锚点路线")
                    return None
        surface = not buried or not underground
        needs_surface |= surface
        if buried and underground:
            travel += nearest * 2.0
        elif dim == "overworld" and (buried or underground):
            # A mixed trip walks horizontally and cuts (or retraces) the height change.
            travel += math.hypot(origin[0] - pos[0] - 0.5, origin[2] - pos[2] - 0.5) / 4.0
            travel += 2.0 * abs(origin[1] - pos[1] - 0.5)
        else:
            travel += nearest / 4.0
    return travel, needs_surface


def side_trip_estimate(goal, chain, state, status, memo, *, telemetry, failed, timed_out):
    """Return (ROI, full ETA), a reason to suspend, or None for a non-trip objective."""
    from .goals import check_item_expr, effective_goal_cost
    from .side_goal_prep import PREPARABLE_SIDE_GOALS

    if (goal.score <= 0 and goal.id != "prep_spyglass") or goal.id in POST_IRON_CORE_GOALS:
        return None
    requirements = _side_landmark_requirements(goal, state)
    local_prep = not requirements and goal.id in PREPARABLE_SIDE_GOALS
    if not requirements and not local_prep:
        return None
    route = (0.0, False) if local_prep else side_landmark_travel(goal, state, status, memo)
    if route is None:
        if any(memo.biome_or_landmark_positions(req, dimension=state.world_scope()[0]) for req in requirements):
            return "已知地标无可用路线（冷却或水下呼吸未就绪）"
        return None  # No remembered route; ordinary local-opportunity gates still apply.
    travel, surface = route
    if goal.id == "prep_spyglass" and surface:
        return None  # Zero-score geode prep only takes the local underground work slot.
    for node in chain:
        if node.skill == SilkTouchBeeNest.name and (state.inventory_dirty or SilkTouchBeeNest.blocked(state)):
            return "精准采集工具未就绪，不为支线展开随机附魔链"
        if node.id in ("prep_diamond_pickaxe", FULL_DIAMOND_ARMOR):
            return "钻石镐或全套钻甲未就绪，不为支线展开采钻链"
    # Count each outstanding dependency once, including work already identified by the ledger.
    # A parrot trip can also include a separate trip through a nearby amethyst route.
    if goal.id == "spyglass_at_parrot":
        for node in chain[:-1]:
            if node.id == "prep_spyglass" and not state.count("amethyst_shard"):
                geode_route = side_landmark_travel(node, state, status, memo)
                if geode_route is not None:
                    travel += geode_route[0]
    eta = travel + sum(max(node.est_cost_s, effective_goal_cost(node, telemetry, state=state)) for node in chain)
    prereqs_met = len(chain) == 1 and all(check_item_expr(state, expr) for expr in chain[0].prereq_items)
    confidence = (1.0 if local_prep else 0.75 if prereqs_met else 0.5) * (0.5 if failed else 1.0)
    if timed_out:
        confidence *= 0.25
    if surface and state.world_scope()[0] == "overworld" and (
        status.get("is_day") is False or is_night_shelter_window(status)
    ):
        confidence *= 0.5
    return goal.score * confidence / max(1.0, eta), eta


def underground_side_work(goal, step, state, status, memo):
    """Only a covered, local tactical step may take the mine-work slot at night."""
    if not (state.world_scope()[0] == "overworld"
            and (covered_landmark_mine(state, status) or is_underground(state, recorded_only=True))
            and status.get("on_ground") is True and safe_for_night_work(state, status, clear_dist=12.0)):
        return False
    if step.id == "prep_spyglass":
        if state.count("amethyst_shard"):
            return True  # Finish the local craft after collecting the shard.
        route = side_landmark_travel(step, state, status, memo)
        return route is not None and not route[1]
    if step.id != goal.id and not step.requires_landmarks:
        return False
    route = side_landmark_travel(step, state, status, memo)
    return route is not None and not route[1]


def golem_opportunity_ready(state, *, memo=None, allow_iron_prep=False):
    from .objective_opportunities import immediate_opportunity_ready

    if state.inventory_dirty:
        return False
    memo = memo_for(state) if memo is None else memo
    if immediate_opportunity_ready("summon_iron_golem", state, state.st, memo):
        return True
    if allow_iron_prep:
        from .side_goal_prep import golem_iron_supply

        return bool(golem_iron_supply(state, memo))
    return False


def post_iron_core_active(state, completed_advs):
    return "minecraft:story/enter_the_nether" not in completed_advs and (
        "minecraft:story/smelt_iron" in completed_advs
        or state.count("iron_ingot") > 0 or state.count("iron_pickaxe") > 0
        or ("minecraft:adventure/summon_iron_golem" not in completed_advs
            and golem_opportunity_ready(state))
    )


def post_iron_core_priority(goal_id):
    priority = _CORE_PRIORITY.get(goal_id, 0)
    if goal_id == FULL_DIAMOND_ARMOR and not priority:
        card_hit("C-859", "全套钻甲按零核心优先级参与排序，不再挂起正分支线")
    return priority


def diamond_goal_priority(root_id, step_id, state):
    """Raise executable diamond phases, not their unmet wood/stone/iron dependencies."""
    if step_id not in (root_id, "mine_diamond"):
        return 0
    if root_id == step_id == "shiny_gear" and diamond_gear_inputs_ready("diamond_boots", state):
        return _FUNDED_BOOTS_PRIORITY
    if root_id == FULL_DIAMOND_ARMOR:
        card_hit("C-562", "全套钻甲不再抢跑，黑曜石与下界门可优先排序")
    return _DIAMOND_PRIORITY.get(root_id, 0)


def _near_unblocked(memo, dim, origin, pos, radius, *, height=None, block=False):
    x, _, z = block_center(pos) if block else pos
    return (
        (height is None or abs(pos[1] - origin[1]) <= height)
        and math.hypot(x - origin[0], z - origin[2]) <= radius
        and not memo.is_blocked(pos, dimension=dim)
    )


def _surface_blocked(state, dim, origin):
    return state.is_in_sealed_shelter() or (dim == "overworld" and is_in_known_mine(state, origin))


def tactical_fishing_live_fish_seen(state, st, memo, *, radius=TACTICAL_FISHING_RADIUS):
    """Return True when a live fish was recently observed within tactical fishing range."""
    try:
        origin = feet_pos(st)
    except Replan:
        return False
    rows = memo.recent_objective_entities(state.world_scope(), max_age_s=12)
    radius = min(radius, TACTICAL_FISHING_RADIUS)
    return any(live_fish(row) and math.dist(origin, row["pos"]) <= radius for row in rows)


def tactical_fishing_opportunity_reason(state, st, memo, *, radius=TACTICAL_FISHING_RADIUS):
    try:
        origin = feet_pos(st)
    except Replan:
        return "缺少当前位置，无法确认附近有可捞的鱼"
    live = tactical_fishing_live_fish_seen(state, st, memo, radius=radius)
    dim = state.world_scope()[0]
    if not live and (origin[1] < _FISH_WATER_MIN_Y or _surface_blocked(state, dim, origin)):
        card_hit("C-1609", "地下或未见活鱼时禁止捞鱼切断钻石主线")
        return "身处地下矿道或掩体且未见活鱼，不返表盲目捞鱼"
    if not live and not fishing_water_anchor_seen(state, st, memo):
        return "附近没有观察到可捞的鱼"
    if not fishing_stance_safe(state, st):
        return "捞鱼需要主世界脚下实心的岸边站位（夜间要有顶或在矿道里）"
    if not iron_pick_count(state):
        return "捞鱼须先备齐铁级镐"
    if not fishing_bucket_ready(state, st, memo):
        return "捞鱼缺桶，且无法保留备镐铁料并就地造桶"
    if not live:
        card_hit("C-1205", "近期未见活鱼，按 96 格内未冷却水域线索放行战术捞鱼")
    return ""


def hive_opportunity_reason(goal, state, status, memo):
    dim = state.world_scope()[0]
    try:
        origin = feet_pos(status)
    except Replan:
        return "未观测到可用蜂巢（缺少当前位置）"
    if status.get("alive") is False or dim != "overworld" or _surface_blocked(state, dim, origin):
        return "未观测到可用蜂巢（不在可前往蜂巢的地表，或身处地下矿道/封口洞）"
    if goal.id == "wax_on" and state.count("honeycomb"):
        return ""
    height = 12 if goal.id == "safely_harvest_honey" else 10
    if any(_near_unblocked(memo, dim, origin, pos, HIVE_OPPORTUNITY_RADIUS, height=height, block=True)
           for pos in memo.landmarks("bee_nest", dimension=dim)):
        return ""
    return f"未观测到可用蜂巢（需水平 48 格、高差 {height} 格内且未处于不可达冷却）"


def _fishing_opportunity_reason(state, status, memo):
    if not is_underground(state):
        return ""
    origin = feet_pos(status)
    dim = state.world_scope()[0]
    if (
        cached_cast_water_seen(state, status)
        or any(math.dist(origin, block_center(water.pos)) <= FISH_WATER_RADIUS
               for water in memo.query("water", dimension=dim))
        or any(math.dist(origin, block_center(pos)) <= FISH_WATER_RADIUS
               and not memo.is_blocked(pos, dimension=dim)
               for pos in memo.biome_or_landmark_positions("river|ocean", dimension=dim))
    ):
        return ""
    card_hit("C-700", "矿道内没有近场水域线索，目标筛选跳过 fishy_business")
    return "身处地下矿道且近处没有已观测水域，暂缓钓鱼目标"


def side_target_confirmed_reachable(goal, state, status, memo, *, completed_advs=()) -> str:
    """Require observed, nearby candidates; the skill still checks actual paths and line of sight."""
    gid = goal.id
    if gid in POST_IRON_CORE_GOALS:
        return ""
    if gid in HIVE_GOALS:
        return hive_opportunity_reason(goal, state, status, memo)
    if gid == "tadpole_in_a_bucket":
        return "" if tadpole_source_ready(state, status, memo) else "无近场蝌蚪、蛙卵或可用粘液球繁殖线索"
    if gid == "wax_off" and waxed_copper_nearby(state, status, memo):
        return ""
    if gid == "place_dried_ghast_in_water" and carried_dried_ghast_ready(state):
        card_hit("C-1416", "随身干涸恶魂块替代近场采集地标")
        return ""
    if gid == "fishy_business":
        return _fishing_opportunity_reason(state, status, memo)
    if gid == "kill_axolotl_target":
        reason = axolotl_hunt_blocked(state, status, memo)
        if reason and memo.has_landmark("lush_caves", dimension=state.world_scope()[0]):
            card_hit("C-906", f"战略暂缓协助美西螈：{reason}")
        return reason
    if gid == "axolotl_in_a_bucket":
        radius = goal.args_dict.get("radius", CatchAquaticMob.params["radius"].default)
        return axolotl_capture_blocked(state, status, memo, radius, require_anchor=True)
    if gid in DEEP_DARK_GOALS:
        if gid == AVOID_GOAL:
            radius = goal.args_dict.get("radius", BiomeQuickAction.params["radius"].default)
            return deep_dark_target_blocked(state, status, memo, gid, radius, require_anchor=True)
        radius = goal.args_dict.get("radius", KillNearSculkCatalyst.params["radius"].default)
        return KillNearSculkCatalyst.blocked(state, status=status, memo=memo, radius=radius, require_anchor=True)
    if gid == "prep_ominous_bottle":
        from .objective_opportunities import local_opportunity_reason

        return local_opportunity_reason(goal, state, status, memo, completed_advs=completed_advs)
    if gid == "tame_an_animal":
        if observed_taming_target(state, status, memo):
            return ""
        return f"附近未实见 {TAMING_RADIUS} 格内可安全试乘的坐骑或有对应食物的狼猫"
    species = _ANIMAL_TARGETS.get(gid)
    if species is None and gid not in _SURFACE_GOALS and not goal.requires_landmarks:
        return ""
    scope = state.world_scope()
    dim = scope[0]
    try:
        origin = feet_pos(status)
    except Replan:
        return "缺少当前位置，无法确认支线目标在近场"
    surface = gid in _SURFACE_GOALS or (
        dim == "overworld" and any(
            set(req.split("|")) <= _SURFACE_LANDMARKS for req in goal.requires_landmarks
        )
    )
    if surface and _surface_blocked(state, dim, origin) and (
        state.is_in_sealed_shelter() or goal.score <= 0 or not diamond_armor_is_optional(state, completed_advs)
    ):
        return "身处地下矿道或封口洞，暂缓纯地表目标"
    if gid == "heart_transplanter":
        # Exact resource cells survive coalescing of pale-garden landmark anchors.
        observed = (e.pos for e in memo.query("structure", dimension=dim) if e.block == "creaking_heart")
        if any(_near_unblocked(memo, dim, origin, pos, 32, height=12, block=True)
               for pos in chain(memo.landmarks("creaking_heart", dimension=dim), observed)):
            return ""
        return "附近未实见可达嘎枝之心，仅有苍白之园线索不足"
    if species is not None:
        if gid == "breed_an_animal":
            animal = goal.args_dict.get("animal", "auto")
            if animal != "auto":
                species = (animal,)
        for row in memo.recent_objective_entities(scope, max_age_s=50):
            health = row.get("health")
            if bare(row.get("name")) not in species or (isinstance(health, (int, float)) and health <= 0):
                continue
            if _near_unblocked(memo, dim, origin, row["pos"], 48):
                return ""
        if gid == "breed_an_animal":
            from .objective_opportunities import immediate_opportunity_ready

            # Keep the 48-block prefilter from dropping the ready-to-feed 64-block opportunity.
            if (breeding_flock_anchor(state, status, animal, memo, max_dist=48)
                    or immediate_opportunity_ready(gid, state, status, memo, animal=animal)):
                return ""
        if any(_near_unblocked(memo, dim, origin, pos, 48, block=True)
               for pos in memo.entity_landmark_positions(species, dimension=dim)):
            return ""
        return "附近未观察到可达的成对动物" if gid == "breed_an_animal" else "附近未实见可达的对应动物"
    from ..skills.nether_return import overworld_return_needed

    returning = bool(goal.requires_landmarks and overworld_return_needed(goal, state))
    if returning:
        dim = "overworld"
    origins = memo.active_portals(dimension=dim) if returning else (origin,)
    for req in goal.requires_landmarks:
        if not any(
            (any(_near_unblocked(memo, dim, at, pos, 48, block=True) for at in origins)
             if origins else not memo.is_blocked(pos, dimension=dim))
            for pos in memo.biome_or_landmark_positions(req, dimension=dim)
        ):
            return f"附近没有已记录且未受阻的目标地标：{req}"
    return ""


def diamond_survival_ready(state, hp):
    if hp < 14:
        return False
    if cooked_food_count(state) >= 4:
        return True
    restore = inventory_food_restore(state)
    if restore >= 16 or (hp >= 20 and state.st.get("food") == 20):
        card_hit("C-387", "熟食不足四份时凭食物储备或当前血饱放行采钻")
        return True
    if restore > 0:
        card_hit("C-475", "血量达标且有可回复饱食度的食物，放行钻石线")
        return True
    return False


def next_diamond_armor(state):
    return next((item for item in DIAMOND_ARMOR_ORDER if not diamond_armor_equipped(item, state)), None)


def diamond_cost(item):
    return next(qty for ingredient, qty in RECIPES[item].ingredients if ingredient == "diamond")


def diamond_departure_supply(state):
    from .starter_skills import can_afford_gear, total_logs, total_planks

    reserve = 4 * total_logs(state) + total_planks(state) + state.count("stick")
    if state.count("crafting_table"):
        if reserve >= 16:
            return None
        deficit = 16 - reserve
    else:
        # Keep the four planks spent on the table out of the descent reserve.
        if reserve >= 20 and can_afford_gear(state, "crafting_table"):
            return "craft_gear", {"item": "crafting_table"}
        deficit = 20 - reserve
    return "gather_wood", {"count": min(4, max(1, math.ceil(deficit / 4)))}


def diamond_goal_needs_pick(goal_id, state):
    # Downstream diamond goals inherit the first-diamond gate through their prerequisite.
    # Once that prerequisite is complete, their own supply chain may replace a broken pick.
    if goal_id == "mine_diamond" and not state.count("diamond") and not tool_ready(state, "pickaxe", "iron"):
        card_hit("C-330", "缺采钻镐且钻石不足，不从钻石目标回派炼铁")
        return True
    return False


def _diamond_push_context_ready(state, is_day):
    st = state.st
    hp = st.get("health")
    return (bare(st.get("dimension") or "overworld") == "overworld"
            and not state.inventory_dirty
            and (iron_pick_status(state) == "ok" or tool_ready(state, "pickaxe", "iron", _MIN_PICK_USES))
            and type(hp) in (int, float) and math.isfinite(hp) and diamond_survival_ready(state, hp)
            and ((is_day is True and not is_night_pickaxe_window(st)) or diamond_night_site(state, st)))


def _deep_descent_deficit_with_iron(state):
    pos = state.st.get("pos")
    return (state.count("iron_ingot") >= IRON_PICK_INGOTS and isinstance(pos, (list, tuple)) and len(pos) == 3
            and type(pos[1]) in (int, float) and math.isfinite(pos[1])
            and total_iron_pick_durability(state) > 0
            and deep_descent_pick_deficit(state, pos[1]))


def diamond_armor_is_optional(state, completed_advs) -> bool:
    return (not state.inventory_dirty and _SHINY_GEAR in completed_advs and state.count("diamond_pickaxe") > 0
            and not state.count("netherite_upgrade_smithing_template"))


def diamond_stock_quota(state, completed_advs) -> int | None:
    """Held diamond budget for scoring and replacing a worn primary pick."""
    if not diamond_armor_is_optional(state, completed_advs):
        return None
    primary = max(
        (300 if left is None else left for name, _, left in iron_pick_entries(state) if name == "diamond_pickaxe"),
        default=0,  # Owned but no usable pick entry (exhausted).
    )
    return (0 if "minecraft:story/enchant_item" in completed_advs else 2) + (3 if primary < 300 else 0)


def diamond_push_ready(state, is_day):
    if not _diamond_push_context_ready(state, is_day):
        return False
    if diamond_armor_is_optional(state, state.completed_advancements) and not state.is_in_sealed_shelter():
        # Open mine work and field crafting should go through the scoring queue.
        # Sealed shelters retain their separate safe in-place work and exit restrictions.
        if next_diamond_armor(state) is not None:
            card_hit("C-943", "钻石护体和钻镐已达成，解除全套钻甲的矿道直推")
        return False
    if iron_pick_replacement_due(state) and _deep_descent_deficit_with_iron(state):
        from .starter_skills import CraftGear

        # Defer only for a replacement the current pick and bucket budgets permit.
        spare = CraftGear(item="iron_pickaxe")
        if spare.can_start(state) and not spare.is_cooling(state):
            card_hit("C-413", "深钻耐久不足且可补铁镐，暂不加权直推采钻")
            return False
    return True


_SHINY_GEAR = "minecraft:story/shiny_gear"
_OBTAIN_ARMOR = "minecraft:story/obtain_armor"
_EARLY_IRON_COST = {item: dict(RECIPES[item].ingredients)["iron_ingot"] for item in EARLY_IRON_GEAR}
_IRON_UPGRADES = tuple((item, dict(RECIPES[item].ingredients)["iron_ingot"]) for item in IRON_ARMOR_ORDER
                       if item not in _EARLY_IRON_COST)


def iron_armor_earned(state, completed_advs) -> bool:
    return _OBTAIN_ARMOR in completed_advs or any(state.count(piece) for piece in IRON_ARMOR_ORDER)


def is_protection_upgrade(upgrade) -> bool:
    return upgrade is not None and (
        upgrade[3] == REINFORCE_IRON_ARMOR
        or (upgrade[0] == "craft_diamond_gear" and upgrade[1]["item"] == "diamond_boots")
        or (upgrade[3] == "obtain_armor" and upgrade[1]["item"] in ("iron_boots", "iron_helmet"))
    )


def iron_armor_upgrade(state, *, earned: bool):
    if earned and (item := next_iron_armor(state)) is not None:
        return ("craft_iron_gear", {"item": item, "reinforce": True},
                f"按当前铁料预算补齐并穿戴 {item}", REINFORCE_IRON_ARMOR)
    return None


def next_core_gear_upgrade(state, completed_advs, *, first_armor=True) -> tuple[str, dict, str, str | None] | None:
    """Choose an in-bag upgrade; callers still enforce safety, worksite and cooldown."""
    if state.inventory_dirty:
        return None
    shiny_done = _SHINY_GEAR in completed_advs or any(_already_has_gear(item, state) for item in DIAMOND_ARMOR_ORDER)
    boots = "diamond_boots"
    if not diamond_armor_equipped(boots, state) and (
        _already_has_gear(boots, state)
        or (not diamond_armor_is_optional(state, completed_advs) and diamond_gear_inputs_ready(boots, state))
    ):
        return "craft_diamond_gear", {"item": boots}, "优先取得并穿戴钻石靴", None if shiny_done else "shiny_gear"
    armor_earned = iron_armor_earned(state, completed_advs)
    if upgrade := iron_armor_upgrade(state, earned=armor_earned):
        return upgrade
    if not _already_has_gear("diamond_pickaxe", state):
        # If we lost the mining pick, three diamonds can restore the ability to mine the fourth.
        if (shiny_done or not tool_ready(state, "pickaxe", "iron")) and diamond_gear_inputs_ready("diamond_pickaxe", state):
            return ("craft_diamond_gear", {"item": "diamond_pickaxe"},
                    "钻石与木料已齐，升级钻石镐", "prep_diamond_pickaxe")
    elif (piece := next_diamond_armor(state)) is not None:
        if _already_has_gear(piece, state) or diamond_gear_inputs_ready(piece, state):
            if not diamond_armor_is_optional(state, completed_advs):
                return "craft_diamond_gear", {"item": piece}, f"补齐并穿戴 {piece}", FULL_DIAMOND_ARMOR
            card_hit("C-943", f"材料已齐也不抢派零分 {piece}，交还目标排序")

    if iron_pick_lost(state, completed_advs):
        return None
    if first_armor:
        if not armor_earned and first_pick_and_armor_funded(state, FIRST_IRON_BOOTS_INGOTS):
            return None
        if plan := opening_iron_armor(state, completed_advs):
            item, cost = plan
            if state.count("iron_ingot") >= cost:
                if item == "iron_boots":
                    card_hit("C-1343", "原 C-1298：在首镐和铁靴不能同时备齐时，用现有铁锭先造铁靴")
                return "craft_iron_gear", {"item": item}, f"用现有铁锭先制作首件铁甲 {item}", "obtain_armor"
            from ..skills.iron import carried_iron_input_count

            if carried_iron_input_count(state):
                return None  # Keep partial ingots until carried ore can finish the recipe.
    surplus = state.count("iron_ingot") - iron_pick_reserve(state, "iron_ingot")
    if surplus <= 0:
        return None
    armor_goal = None if armor_earned else "obtain_armor"
    item = next_early_iron_gear(state)
    if item and not (armor_earned and item == "iron_helmet"):
        if surplus < _EARLY_IRON_COST[item] or not _affordable(item, state):
            return None
        card_hit("C-611", f"首镐后的铁料优先制作 {item}")
        return "craft_iron_gear", {"item": item}, f"用现有铁锭优先补齐 {item}", (
            armor_goal if item == "iron_helmet" else None
        )
    if armor_earned:
        return None  # Subsequent armor uses the reinforcement budget above.
    for item, cost in _IRON_UPGRADES:
        if surplus >= cost and not state.count(item) and not _already_has_gear(
            "diamond_" + item.removeprefix("iron_"), state,
        ):
            return "craft_iron_gear", {"item": item}, f"用富余铁锭补齐 {item}", armor_goal
    return None
