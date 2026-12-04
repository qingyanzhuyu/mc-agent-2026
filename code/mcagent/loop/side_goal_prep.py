"""Bounded supply steps for side goals. The ledger still owns selection and dispatch."""
from ..cardhit import card_hit
from ..skills.combat import _HUNT_DISTANCE
from ..skills.combat_materials import ARROWS, craftable_arrow_ready
from ..skills.copper_smelt import SmeltCopper
from ..skills.furnace_lease import IRON_LEASE_PICKUP_LEAD_S
from ..skills.iron import SmeltIron, carried_iron_input_count, departure_iron_lease
from ..skills.lodestone import lodestone_missing_only_redstone
from ..skills.night_shelter import safe_for_night_work
from ..skills.ore_ledger import query_harvestable_memo_ores
from ..skills.pick_budget import iron_pick_count
from ..skills.side_glass import GatherSand, SmeltGlass, glass_fuel_capacity, glass_lease_state, sand_stock
from ..skills.side_materials import GatherCoal, GatherLeather, GatherRawCopper, GatherRedstone
from ..skills.sightline import eye_to_block_dist
from ..skills.string_gather import string_source_observed
from ..skills.t2_overworld import (
    HarvestHoneyAndWax, SniperDuel, SummonIronGolem, _can_craft_campfire, _can_craft_glass_bottle, _can_craft_sticks,
    _can_get_leather_boots, _count_logs, _count_planks,
)
from ..skills.t2_trials_oriented import ReadChiseledBookshelf, bookshelf_opening_stock, bookshelf_wood_ready
from ..skills.t4_quick_exploits import CrafterChain, _crafter_plan
from ..skills.target import HitBullseye
from ..skills.world_memo import memo_for
from .starter_skills import can_afford_gear, known_gear_table

HONEY = "safely_harvest_honey"
BOOTS = "walk_on_powder_snow_with_leather_boots"
BOOKSHELF = "read_power_of_chiseled_bookshelf"
CRAFTER = "crafters_crafting_crafters"
BULLSEYE = "bullseye"
SNIPER = "sniper_duel"
GOLEM = "summon_iron_golem"
PREPARABLE_SIDE_GOALS = frozenset({HONEY, BOOTS, BOOKSHELF, CRAFTER, BULLSEYE, SNIPER,
                                  "spyglass_at_parrot", "ol_betsy", "shoot_arrow"})
DYNAMIC_SUPPLY_SKILLS = {
    HONEY: frozenset({"gather_sand", "smelt_glass", "craft_gear", "gather_coal", "gather_wood"}),
    BOOTS: frozenset({"gather_leather"}),
    BOOKSHELF: frozenset({"gather_wood"}),
    CRAFTER: frozenset({"gather_redstone", "smelt_iron", "gather_wood"}),
    BULLSEYE: frozenset({"gather_redstone", "gather_string", "gather_wood", "craft_gear", "hunt_mob"}),
    SNIPER: frozenset({"gather_string", "gather_wood", "craft_gear", "hunt_mob"}),
    GOLEM: frozenset({"smelt_iron"}),
    "prep_spyglass": frozenset({"gather_raw_copper", "smelt_copper"}),
}

_READY = {
    "@honey_bottle": _can_craft_glass_bottle,
    "@honey_fire": _can_craft_campfire,
    "@wax_off_ready": HarvestHoneyAndWax._can_wax_off,
    "@leather_boots": _can_get_leather_boots,
    "@bookshelf_ready": lambda state: not ReadChiseledBookshelf.blocked(state),
    "@bookshelf_wood": bookshelf_wood_ready,
    "@crafter_ready": lambda state: not CrafterChain.blocked(state),
    "@bullseye_ready": lambda state: not HitBullseye.blocked(state),
    "@sniper_ready": lambda state: not SniperDuel.blocked(state),
    "@golem_ready": lambda state: not SummonIronGolem.blocked(state),
    "@glass_fuel": lambda state: glass_fuel_capacity(state, reserve_campfire=True) >= 3 - state.count("glass"),
}


def supply_predicate(state, name):
    evaluate = _READY.get(name)
    return None if evaluate is None else int(evaluate(state))


def _step(requirement, skill, **args):
    return requirement, skill, tuple(args.items())


def _wood(requirement, count):
    return _step(requirement, "gather_wood", count=count)


def _pending_honey(state):
    steps = []
    if not _can_craft_campfire(state):
        if not state.count("coal") and not state.count("charcoal"):
            if GatherCoal.blocked(state):
                return ()
            steps.append(_step("coal|charcoal>=1", GatherCoal.name, count=1))
        if _count_logs(state) < 3 or not _can_craft_sticks(state, 3, reserve_logs=3):
            steps.append(_wood("@honey_fire", 4))
    if not _can_craft_glass_bottle(state):
        sand = 3 - state.count("glass")
        if glass_lease_state(state) is None:
            st = state.st
            near_furnace = st.get("pos") and any(
                eye_to_block_dist(st, pos) <= 4
                for pos in memo_for(state).stations("furnace", dimension=state.world_scope()[0])
            )
            if not state.count("furnace") and not near_furnace:
                if not can_afford_gear(state, "furnace"):
                    return ()
                steps.append(_step("furnace>=1", "craft_gear", item="furnace"))
            if glass_fuel_capacity(state, reserve_campfire=True) < sand:
                coals = state.count("coal") + state.count("charcoal")
                if not GatherCoal.blocked(state):
                    if not any(skill == GatherCoal.name for _, skill, _ in steps):
                        steps.append(_step(f"coal|charcoal>={coals + 1}", GatherCoal.name,
                                           count=state.count("coal") + 1))
                elif not any(skill == "gather_wood" for _, skill, _ in steps):
                    steps.append(_wood("@glass_fuel", 3))
            if sand_stock(state) < sand:
                if reason := GatherSand.blocked(state):
                    card_hit("C-1292", f"缺沙且无法派发采沙，挂起采蜜备料：{reason}")
                    return ()
                steps.append(_step(f"sand|red_sand>={sand}", GatherSand.name, count=sand))
        steps.append(_step("@honey_bottle", SmeltGlass.name, count=3, reserve_campfire=True))
    return tuple(steps)


def _stocked_iron_step(state, amount, *, partial=False, stock_only=False):
    if amount < 1 or state.inventory_dirty:
        return None
    ingots = state.count("iron_ingot")
    pickup_eta = IRON_LEASE_PICKUP_LEAD_S if stock_only else 30
    if (lease := departure_iron_lease(state, max_eta_s=pickup_eta)) is not None and (partial or lease.count >= amount):
        count = min(lease.count, amount)
        return _step(f"iron_ingot>={ingots + count}", SmeltIron.name, count=count, collect_only=True)
    raw = (carried_iron_input_count(state) if stock_only
           else state.count("raw_iron") + state.count("raw_iron_block") * 9)
    if raw >= amount or (partial and raw):
        count = min(raw, amount)
        if stock_only:
            if SmeltIron.blocked(state):
                return None
            return _step(f"iron_ingot>={ingots + count}", SmeltIron.name, count=count,
                         stock_only=True, async_lease=False)
        return _step(f"iron_ingot>={ingots + count}", SmeltIron.name, count=count)
    return None


def golem_iron_supply(state, memo=None):
    golem = SummonIronGolem
    if state.inventory_dirty or golem.site_blocker(state):
        return ()
    if (head := golem.pumpkin_material(state, memo)) is None:
        return ()
    block_short = golem.iron_shortfall(state)
    short = golem.iron_shortfall(state, carve=True) if head == "pumpkin" else block_short
    if not short:
        return ()
    # Preserve the legacy in-stock shears step, even below the wider supply threshold.
    if not block_short and (step := _stocked_iron_step(state, short)):
        return (step,)
    ingots = state.count("iron_ingot")
    if ingots + state.count("raw_iron") + 9 * state.count("iron_block") < 18:
        return ()
    count = min(short, SmeltIron.params["count"].max)
    if step := _stocked_iron_step(state, count, partial=True, stock_only=True):
        card_hit("C-1390", "铁傀儡南瓜路线就绪，分批收取或熔炼现有铁料")
        return (step,)
    st = state.st
    if (SmeltIron.has_furnace_work(state) or SmeltIron.prospecting_cooling()
            or st.get("on_ground") is not True or not safe_for_night_work(state, st, clear_dist=8.0)
            or SmeltIron.blocked(state) or not query_harvestable_memo_ores(state, ("iron_ore",), max_dist=16)):
        return ()
    card_hit("C-1390", "铁傀儡已备过半铁料且近场有已观察铁矿，派有界补采")
    return (_step(f"iron_ingot>={ingots + count}", SmeltIron.name, count=count, async_lease=False),)


def _pending_crafter(state):
    if state.inventory_dirty:
        return ()
    missing = _crafter_plan(state).missing
    if not missing:
        return ()
    redstone_available = not GatherRedstone.blocked(state)
    iron_stock = state.count("iron_ingot") + state.count("raw_iron") + 9 * state.count("raw_iron_block")
    incremental = bool(iron_pick_count(state) and (iron_stock >= 8 or redstone_available))
    incomplete = False
    steps = []
    for item, amount in missing:
        total = state.count(item) + amount
        requirement = f"{item}>={total}"
        if item == "redstone" and redstone_available:
            steps.append(_step(requirement, GatherRedstone.name, count=total))
        elif item == "iron_ingot" and (step := _stocked_iron_step(state, amount, partial=incremental)):
            steps.append(step)
            if step[0] != requirement:
                card_hit("C-1345", "合成器铁料未齐，只安排熔炼或收取现有库存")
        elif item == "#planks":
            goal = _count_planks(state) + _count_logs(state) * 4 + amount
            steps.append(_wood(f"@wood_equiv>={goal}", max(1, (amount + 3) // 4)))
        else:
            if not incremental:
                return ()
            incomplete = True
    if incomplete and steps:
        card_hit("C-1345", "合成器仍有未满足前置，保留可推进的备料步骤")
    return tuple(steps)


def lodestone_redstone_available(state, status, memo):
    return lodestone_missing_only_redstone(state, status, memo) and not GatherRedstone.blocked(state)


def _pending_ranged(goal_id, state, memo):
    if state.inventory_dirty or (not state.count("bow") and state.count("crossbow") and state.count("firework_rocket")):
        return ()
    bullseye = goal_id == BULLSEYE
    plan = HitBullseye.assisted_shot_plan(state, memo) if bullseye else SniperDuel.loadout_plan(state)
    shortages = dict(plan.missing)
    status = state.st
    result = []
    ammo_parts = {"flint", "feather", "arrow"}
    local_arrow = ("arrow" in shortages or (bullseye and ("arrow", 1) in plan.steps)) and craftable_arrow_ready(state)
    if local_arrow or ammo_parts.intersection(shortages):
        need = 4 if goal_id == SNIPER else 1
        requirement = f"{'|'.join(ARROWS)}>={need}"
        if local_arrow:
            result.append(_step(requirement, "craft_gear", item="arrow"))
        else:
            # Without batch ingredients, only a witnessed nearby skeleton can justify the hunt.
            from .objective_opportunities import nearby_hostile_observed

            if not nearby_hostile_observed(state, status, memo, names=("skeleton",), radius=_HUNT_DISTANCE):
                return ()
            result.append(_step(requirement, "hunt_mob", target="skeleton", drop="arrow", count=need))
        for item in ammo_parts:
            shortages.pop(item, None)
    if "string" in shortages:
        from .context import is_daytime

        if not string_source_observed(state, memo, is_day=is_daytime(state)):
            return ()
        result.insert(0, _step("string>=3", "gather_string", count=3))
        del shortages["string"]
    if "stick" in shortages:
        if can_afford_gear(state, "stick"):
            result.append(_step(f"stick>={state.count('stick') + shortages['stick']}", "craft_gear", item="stick"))
        else:
            result.append(_wood(f"@stick_stock:{state.count('stick') + shortages['stick']}", 2))
        del shortages["stick"]
    if "redstone" in shortages and not GatherRedstone.blocked(state):
        step = _step("redstone>=4", GatherRedstone.name, count=4)
        if local_arrow:
            result.append(step)
        else:
            result.insert(0, step)
        del shortages["redstone"]
    if shortages:
        return ()
    if bullseye and ("hay_block", 1) in plan.steps:
        result.append(_step("hay_block>=1", "craft_gear", item="hay_block"))
        card_hit("C-1374", "靶心备料用小麦合成干草块，先排可用箭矢和顺采红石")
    if local_arrow:
        card_hit("C-1345", f"{goal_id} 用随身燧石和羽毛合箭，不派骷髅补箭")
    return tuple(result)


def _copper_ore_supply(state):
    remaining = 2 - state.count("copper_ingot")
    if remaining <= state.count("raw_copper") or GatherRawCopper.blocked(state) or SmeltIron.has_furnace_work(state):
        return ()
    if glass_fuel_capacity(state) < remaining:
        return ()
    st = state.st
    dim = state.world_scope()[0]
    if not any(state.count(kind) or any(
        eye_to_block_dist(st, p) <= 6 for p in memo_for(state).stations(kind, dimension=dim)
    ) for kind in ("furnace", "blast_furnace")) and not can_afford_gear(state, "furnace"):
        return ()
    return (_step(f"raw_copper>={remaining}", GatherRawCopper.name, count=remaining),)


def dynamic_supplies(goal_id, state, memo=None):
    """None = not managed here. Empty = no executable supply route (or already supplied)."""
    if goal_id == "prep_spyglass":
        if state.count("copper_ingot") >= 2:
            return ()
        ore = () if SmeltCopper(target_ingots=2).can_start(state) else _copper_ore_supply(state)
        return (*ore, _step("copper_ingot>=2", SmeltCopper.name, target_ingots=2))
    if goal_id == HONEY:
        return _pending_honey(state)
    if goal_id == BOOTS:
        return () if _can_get_leather_boots(state) or GatherLeather.blocked(state) else (
            _step("@leather_boots", GatherLeather.name, count=4),
        )
    if goal_id == BOOKSHELF:
        return () if not bookshelf_opening_stock(state) or bookshelf_wood_ready(state) else (
            _wood("@bookshelf_wood", 4),
        )
    if goal_id == CRAFTER:
        return _pending_crafter(state)
    if goal_id == GOLEM:
        return golem_iron_supply(state, memo)
    if goal_id in (BULLSEYE, SNIPER):
        return _pending_ranged(goal_id, state, memo_for(state) if memo is None else memo)
    return None


def side_prep_cost(goal, state, check_item_expr):
    """Charge pending work, not a flat missing-items penalty or the score of the next action."""
    if goal.id == "prep_spyglass":
        return ((0 if state.count("copper_ingot") >= 2 else 35 + 20 * bool(_copper_ore_supply(state)))
                + (0 if state.count("amethyst_shard") else 45))
    if goal.id == "ol_betsy":
        return 0  # Its existing 150 s not-ready floor already budgets the crossbow supply chain.
    if goal.id == "shoot_arrow" and craftable_arrow_ready(state):
        # Ammo already has an in-skill recipe; still charge string/wood if those are pending.
        local_ammo = True
    else:
        local_ammo = False
    if goal.id not in PREPARABLE_SIDE_GOALS and goal.id != GOLEM:
        return 0
    eta = {"gather_sand": 25, "smelt_glass": 35, "gather_wood": 30, "gather_coal": 15,
           "gather_leather": 45, "gather_string": 35, "gather_redstone": 20,
           "smelt_iron": 35, "craft_gear": 10, "hunt_mob": 40}
    steps = dynamic_supplies(goal.id, state)
    if steps is None:
        steps = goal.gather_fallbacks
    cost = sum(eta.get(skill, 0) for expr, skill, _ in steps
               if not (local_ammo and skill == "hunt_mob") and not check_item_expr(state, expr))
    if goal.id == HONEY and not state.count("glass_bottle"):
        cost += 8
    return cost


def copper_supply_available(state):
    return (state.count("copper_ingot") >= 2 or SmeltCopper(target_ingots=2).can_start(state)
            or bool(_copper_ore_supply(state)))


def supply_table_available(state):
    return known_gear_table(state) or state.count("crafting_table") or can_afford_gear(state, "crafting_table")
