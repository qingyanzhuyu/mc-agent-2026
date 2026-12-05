"""Work against observed interior faces without walking or opening the shelter."""
from __future__ import annotations

from time import monotonic, sleep

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Replan, Safety
from .base import Skill, failure, rec
from .camp_plan import is_protected_cell, record_protected_cell
from .combat_control import check_interrupted
from .furnace import _is_inventory_full, _take_with_space
from .furnace_lease import best_fuel_for, collect_leased, lease_book_for, load_and_lease, queued_fuel_capacity
from .items import AIR, STONE_OR_BETTER_PICKS, bare, best_pickaxe, stack_remaining_durability
from .mine_shelter import (
    KIND as MINE_SHELTER, _picks, check_mine_seals, mine_work_ready, mine_work_safe, mine_work_scope, repair_mine_cut,
)
from .mining import prepare_mining_pick
from .night_furnace import local_iron_furnaces
from .night_shelter import (
    DEEP_MINE_NO_FOOD_MINE_FLOOR, DEEP_MINE_WORK_MIN_FOOD,
    _HARD_DIG_BLOCKS, _SHORT_SOFT_FLOORS, _SOFT_DIG_BLOCKS, _WORK_CREEPER_RADIUS, _box_shell, _box_solid,
    _can_dig_cell, _is_finite_num, _is_solid_stable, _known_box_solid, is_night_shelter_window,
    safe_for_night_work, safe_for_shelter_work, shelter_at_stance, shelter_hazard, shelter_static_allowed,
    shelter_work_blocker,
    shelter_exit_needs_pick, shelter_exit_pick_work_safe,
    should_open_shelter,
)
from .pick_budget import bucket_kit_count, bucket_kit_priority, iron_pick_replacement_urgent, iron_pick_reserve
from .pick_budget import permits_iron_pick_replacement, stone_budget_limited
from .recipes import RECIPES
from .registry import register
from .shelter_terrain import needs_dry_state, point_block_or_empty, point_blocks, section_blocks, shelter_blocks
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, TEMP_STATION_REACH, block_cell, can_reach_block, eye_to_block_dist,
    face_neighbors, sight_envelope,
)
from .voxel_cache import track_local_mutation, voxel_cache_for
from .windows import window_amount, window_section, window_view
from .world_memo import memo_for
from .workstations import _TEMP_EXCAVATABLE, TempStationUnavailable, temp_station

_FOOD_STATIONS = ("smoker", "furnace")
_IRON_STATIONS = ("blast_furnace", "furnace")
_SHELTER_FURNACE_LOAD_KEY = "shelter_furnace_load"
_SHELTER_FURNACE_LOAD_RETRY_S = 120.0
_MINE_FURNACE_PLACEMENT_KEY = "mine_shelter_furnace_placement"
_MINE_FURNACE_RECESS_KEY = "mine_shelter_furnace_recess"
_MINE_LEASE_REACH_KEY = "mine_shelter_lease_reach"
_IRON_PICKS = ("iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe")
_IRON_GEAR = ("iron_sword", "iron_chestplate", "iron_leggings", "iron_helmet", "iron_boots")
_STONE = frozenset({"stone", "cobblestone", "deepslate", "cobbled_deepslate"})
_COAL_ORES = frozenset({"coal_ore", "deepslate_coal_ore"})
_IRON_ORES = frozenset({"iron_ore", "deepslate_iron_ore"})
_DIAMOND_ORES = frozenset({"diamond_ore", "deepslate_diamond_ore"})
MINING_DROPS = ("coal", "raw_iron", "diamond")
NIGHT_FALLBACK_COBBLE_CAP = 64
_WOOD_COBBLE_CAP = 16
_SOFT_BUDGET_PROBE_INTERVAL_S = 30.0
_RECESS_SHELTERS = frozenset({"dig3_fill1", "alcove", "burrow"})
_RECESS_STATIONS = ("furnace", "crafting_table")
_RECESS_AIR = AIR - {"void_air"}
_COVER = _SOFT_DIG_BLOCKS | _HARD_DIG_BLOCKS | _DIAMOND_ORES | {
    "bedrock", "crafting_table", *_FOOD_STATIONS, *_IRON_STATIONS,
}


def _recorded_shelter_leases(state, info, book):
    stations = info.get("work_stations") or {}
    mine = info.get("kind") == MINE_SHELTER
    for kind in (*_FOOD_STATIONS, "blast_furnace"):
        if (pos := stations.get(kind)) is not None:
            if mine and eye_to_block_dist(state.st, pos) > STATION_EYE_REACH:
                continue
            lease = book.get_lease(pos, dimension=info["dim"])
            if lease and lease.station_kind == kind and lease.consumer in ("gather_food", "smelt_shelter_iron"):
                yield lease


def _shelter_iron_load_deferred(state, info):
    book = lease_book_for(state)
    for lease in _recorded_shelter_leases(state, info, book):
        if lease.consumer == SmeltShelterIron.name and book.iron_window_deferred(lease):
            card_hit("C-1284", "封口铁炉批次开窗暂缓，不另派装炉")
            return True
    return False


def _shelter_leases(state, info):
    if not info:
        return
    book = lease_book_for(state)
    for lease in _recorded_shelter_leases(state, info, book):
        if book.iron_window_deferred(lease):
            card_hit("C-1284", "跳过开窗暂缓的封口炉批次，不按到期成品唤醒")
            continue
        yield lease
    if info.get("kind") == MINE_SHELTER and (pos := state.st.get("pos")):
        # Sealing a mine starts a new worksite, but does not transfer or discard
        # the field smelter's already-loaded batch.
        st = state.st
        stance = block_cell(pos)
        for lease in book.active_leases(dimension=info["dim"]):
            if (lease.consumer == "smelt_iron" and lease.expected_output == "iron_ingot"
                    and not book.iron_window_deferred(lease)
                    and eye_to_block_dist(st, lease.pos) <= STATION_EYE_REACH
                    and _mine_furnace_face(info, lease.pos)
                    and not voxel_cache_for(state).is_unreachable(
                        _MINE_LEASE_REACH_KEY, lease.pos, dimension=info["dim"], stance_cell=stance,
                    )):
                yield lease


def next_shelter_lease_check(state, info, *, after):
    return min((lease.ready_at for lease in _shelter_leases(state, info) if lease.ready_at > after),
               default=float("inf"))


def _ready_leases(state, info, consumer, *, now=None):
    now = monotonic() if now is None else now
    return (
        lease for lease in _shelter_leases(state, info)
        if lease.ready_at <= now and (
            lease.consumer == consumer or (consumer == "smelt_shelter_iron" and lease.consumer == "smelt_iron")
        )
    )


def _idle_shelter_furnace(state, book, pos, dim):
    return (
        book.get_lease(pos, dimension=dim) is None
        and not voxel_cache_for(state).is_unreachable(_SHELTER_FURNACE_LOAD_KEY, pos, dimension=dim)
    )


def _can_load(state, st, info, kinds, *, can_place=True):
    stations = info.get("work_stations", {})
    book = lease_book_for(state)
    mine = info.get("kind") == MINE_SHELTER
    reach = STATION_EYE_REACH if mine else TEMP_STATION_REACH
    return (
        any((pos := stations.get(kind)) is not None and _idle_shelter_furnace(state, book, pos, info["dim"])
            and eye_to_block_dist(st, pos) <= reach
            for kind in kinds)
        or (can_place and any(kind not in stations and state.count(kind)
                              and _can_place_station(st, info, kind, carried=True) for kind in kinds)
            and best_fuel_for(state, 1, allow_lava_bucket=False) is not None
            and (not mine or bool(_mine_station_slots(state, st, info))))
    )


def night_pickaxe_target(state, *, assume_no_table=True):
    from ..loop.starter_skills import known_gear_table
    from .recipes import craft_table_cooling

    target = _affordable_night_pickaxe(state, assume_no_table=assume_no_table)
    if assume_no_table or target is None or known_gear_table(state):
        return target
    if (info := shelter_at_stance(state, state.st)) is not None:
        table = info.get("work_stations", {}).get("crafting_table")
        if table is not None and not craft_table_cooling(state, table):
            return target
    funded = _affordable_night_pickaxe(state, assume_no_table=True)
    if funded != target:
        card_hit("C-530", f"夜间无已知工作台，不派发木料不足的 {target}")
    return funded


def _affordable_night_pickaxe(state, *, assume_no_table):
    from ..loop.starter_skills import can_afford_gear

    pick = best_pickaxe(state)
    if pick not in STONE_OR_BETTER_PICKS:
        if can_afford_gear(state, "stone_pickaxe", assume_no_table=assume_no_table):
            return "stone_pickaxe"
        if pick is None and can_afford_gear(state, "wooden_pickaxe", assume_no_table=assume_no_table):
            return "wooden_pickaxe"
    return None


def shelter_mining_suspended(info):
    # This deadline schedules an observation, not a retry of the digging skill.
    return bool(info and not info.get("opening") and "soft_budget_probe_at" in info)


def shelter_mining_spent(info):
    return bool(info and (info.get("mining_exhausted") or shelter_mining_suspended(info)))


def _mining_site(state, info):
    return state.world_scope(), block_cell(info["pos"]), tuple(map(tuple, _seal_cells(info))), info.get("entered_at")


def shelter_mining_safety_pause(state, info):
    pause = info.get("mining_safety_pause")
    if pause and not info.get("opening") and info.get("cap") and pause[0] == _mining_site(state, info):
        return pause
    return None


def clear_shelter_mining_safety_pause(state, info=None):
    if info is None:
        info = state.get_sealed_shelter()
    if info and info.pop("mining_safety_pause", None) is not None:
        state.set_sealed_shelter(info)


def shelter_mining_allowed(state, st, info, *, descent=False, client=None):
    if info.get("kind") in ("surface_box", "spawn_shelter"):
        return False
    if descent:
        return (state.is_in_sealed_shelter()
                and safe_for_night_work(state, st, clear_dist=12.0, client=client, verify_isolation=True))
    return safe_for_shelter_work(state, st)


def shelter_descent_ready(state, st, info, *, client=None):
    from ..loop.starter_skills import total_cobble

    if not (st.get("on_ground") is True and shelter_static_allowed(state, st, info)
            and shelter_mining_allowed(state, st, info, descent=True, client=client)
            and (pick := best_pickaxe(state)) in STONE_OR_BETTER_PICKS
            and not shelter_mining_safety_pause(state, info)
            and next(_shelter_leases(state, info), None) is None):
        return False
    if shelter_mining_spent(info):
        return True
    if info.get("covered_ore_empty_for") != pick:
        return False
    cobble = total_cobble(state)
    return cobble >= NIGHT_FALLBACK_COBBLE_CAP or stone_budget_limited(state, cobble)


def shelter_meal_ready(state, st):
    from ..loop.starter_skills import best_food

    hp, food = st.get("health"), st.get("food")
    return (isinstance(hp, (int, float)) and hp < 16 and isinstance(food, (int, float)) and food < 20
            and best_food(state) is not None)


def shelter_furnace_craft_ready(state, st, info, *, looking_for_table=False):
    from ..loop.starter_skills import can_afford_gear
    from .recipes import craft_table_cooling

    if info.get("craft_worksite_blocked") or any(state.count(kind) for kind in _IRON_STATIONS):
        return False
    table = info.get("work_stations", {}).get("crafting_table")
    if looking_for_table or (table is not None and not craft_table_cooling(state, table)):
        return can_afford_gear(state, "furnace", assume_no_table=False)
    return (_can_place_station(st, info, "crafting_table", carried=state.count("crafting_table"))
            and can_afford_gear(state, "furnace", assume_no_table=True))


def _gear_candidates(state, *, has_table, first_iron=False, armor_earned=False):
    from ..loop.starter_skills import can_afford_gear
    from .iron_gear import IRON_ARMOR_REINFORCEMENT, _can_craft, iron_gear_protection_allowed

    if state.count("iron_ingot"):
        first = ("iron_pickaxe", "shield") if iron_pick_replacement_urgent(state) else ("shield", "iron_pickaxe")
        buckets = ("bucket",) if bucket_kit_priority(state) else ()
        for item in (*buckets, *first, *_IRON_GEAR):
            if armor_earned and item in IRON_ARMOR_REINFORCEMENT:
                continue  # These pieces use ordered reinforcement.
            if item == "iron_pickaxe" and not permits_iron_pick_replacement(state):
                continue
            if item not in ("bucket", "iron_pickaxe") and state.count(item):
                continue
            if item == "iron_sword" and (state.count("diamond_sword") or state.count("netherite_sword")):
                continue
            if _can_craft(item, state, None if has_table else {}):
                if first_iron and item != "iron_pickaxe" and not (item == "shield" and state.hp < 12):
                    card_hit("C-372", "封口内优先留铁锭合成首镐")
                    continue
                if not iron_gear_protection_allowed(state, item):
                    continue
                yield "craft_iron_gear", {"item": item}
    # The station observer deliberately tests a hypothetical table before searching the room.
    if (item := _affordable_night_pickaxe(state, assume_no_table=not has_table)) is not None:
        yield "craft_gear", {"item": item}
    if (not any(state.count(s) for s in ("stone_sword", "iron_sword", "diamond_sword", "netherite_sword"))
            and can_afford_gear(state, "stone_sword", assume_no_table=not has_table)):
        yield "craft_gear", {"item": "stone_sword"}


def _smelt_inputs(state):
    from .survival_food import raw_meat_count

    return bool(raw_meat_count(state) or state.count("kelp")), bool(state.count("raw_iron"))


def _could_craft_furnace(state, info, food, iron, *, has_table):
    from ..loop.starter_skills import can_afford_gear

    stations = info.get("work_stations", {})
    return (
        "furnace" not in stations and not state.count("furnace")
        and ((food and not any(kind in stations or state.count(kind) for kind in _FOOD_STATIONS))
             or (iron and not any(kind in stations or state.count(kind) for kind in _IRON_STATIONS)))
        and best_fuel_for(state, 1, allow_lava_bucket=False) is not None
        and can_afford_gear(state, "furnace", assume_no_table=not has_table)
    )


def shelter_station_needs(state, info, *, now):
    """Look for station types only when an inventory job or a due local lease needs them."""
    food, iron = _smelt_inputs(state)
    kinds = {lease.station_kind for lease in _shelter_leases(state, info) if lease.ready_at <= now}
    if food:
        kinds.update(_FOOD_STATIONS)
    if iron:
        kinds.update(_IRON_STATIONS)
    # Reuse a table even when the inventory cannot afford to make one.
    st = state.snapshot()
    if not info.get("craft_worksite_blocked") and (
        next(_gear_candidates(state, has_table=True), None)
        or _could_craft_furnace(state, info, food, iron, has_table=True)
        or (shelter_descent_ready(state, st, info)
            and shelter_furnace_craft_ready(state, st, info, looking_for_table=True))
    ):
        kinds.add("crafting_table")
    return kinds


def shelter_score_craft_candidates(state, info):
    if (state.inventory_dirty or state.st.get("food", 20) < 8
            or not shelter_static_allowed(state, state.st, info)):
        return
    iron = state.count("iron_ingot") - iron_pick_reserve(state, "iron_ingot")
    for item in ("flint_and_steel", "shears", "bucket", "fishing_rod", "compass"):
        if item == "bucket":
            if bucket_kit_count(state) != 1 or not bucket_kit_priority(state):
                continue
        elif item == "shears" and not (
            memo_for(state).landmarks("sheep_flock") or memo_for(state).landmarks("bee_nest")
            or state.count("pumpkin")
        ):
            continue
        elif state.count(item):
            continue
        if all((iron if material == "iron_ingot" else state.count(material)) >= count
               for material, count in RECIPES[item].ingredients):
            yield "craft_iron_gear", {"item": item}


def shelter_work_candidates(
    state, info, *, now=None, extra_work=(), protection_work=(), first_iron=False, defer_food=False,
    armor_earned=False, client=None,
):
    """Inventory prerequisites and priority shared by the waiting skill and planner."""
    from ..loop.starter_skills import total_cobble

    st = state.snapshot()
    if not shelter_static_allowed(state, st, info):
        return
    if shelter_meal_ready(state, st):
        yield "eat_food", {}
    now = monotonic() if now is None else now
    local_leases = tuple(_shelter_leases(state, info))
    food_due = any(lease.consumer == "gather_food" and lease.ready_at <= now for lease in local_leases)
    iron_due = any(lease.consumer == SmeltShelterIron.name and lease.ready_at <= now for lease in local_leases)
    cook = {"cook": True, "hunt": False, "shelter_only": True}
    if food_due:
        yield "gather_food", cook
    if iron_due:
        yield SmeltShelterIron.name, {}
    can_mine = shelter_mining_allowed(state, st, info)
    has_table = "crafting_table" in info.get("work_stations", {})
    table_work_possible = not info.get("craft_worksite_blocked") and (
        has_table or _can_place_station(st, info, "crafting_table", carried=state.count("crafting_table"))
    )
    # At low health, use the newly verified recess for a carried furnace before making gear.
    furnace_first = low_health_station_work(st, info) and info.get("station_recess") is not None and (
        "furnace" not in info.get("work_stations", {}) and state.count("furnace")
    )
    protection = ((name, args) for name, args in protection_work
                  if not first_iron and (table_work_possible or state.count(args["item"])))
    if not furnace_first:
        yield from protection
    if extra_work and not local_leases and not shelter_mining_safety_pause(state, info) and (
        can_mine or shelter_mining_allowed(state, st, info, descent=True, client=client)
    ):
        for name, args in extra_work:
            if name == "mine_diamond":
                if not (shelter_mining_spent(info) or shelter_descent_ready(state, st, info)):
                    yield name, args
            elif can_mine:
                yield name, args
    if table_work_possible and not furnace_first:
        yield from _gear_candidates(state, has_table=has_table, first_iron=first_iron, armor_earned=armor_earned)
    food, iron = _smelt_inputs(state)
    if food and not food_due and defer_food:
        card_hit("C-372", "封口内血食达标，不主动投炉烹食")
        food = False
    if food and not food_due and _can_load(state, st, info, _FOOD_STATIONS):
        yield "gather_food", cook
    if (iron and not iron_due and _can_load(state, st, info, _IRON_STATIONS)
            and not _shelter_iron_load_deferred(state, info)):
        yield SmeltShelterIron.name, {}
    if furnace_first:
        yield from protection
        if table_work_possible:
            yield from _gear_candidates(state, has_table=has_table, first_iron=first_iron, armor_earned=armor_earned)
    if table_work_possible and _could_craft_furnace(state, info, food, iron, has_table=has_table):
        yield "craft_gear", {"item": "furnace"}
    yield from shelter_score_craft_candidates(state, info)
    # A mining batch must not keep the bot away from the first local output check.
    if not can_mine or local_leases:
        return
    entered_at = info.get("entered_at")
    if entered_at is not None and now - entered_at < 25.0:
        return
    if shelter_mining_spent(info) or shelter_mining_safety_pause(state, info):
        return
    pick = best_pickaxe(state)
    cobble = total_cobble(state)
    if pick == "wooden_pickaxe" and cobble < _WOOD_COBBLE_CAP:
        yield "mine_stone", {"count": 12}
    elif pick in STONE_OR_BETTER_PICKS:
        remaining = NIGHT_FALLBACK_COBBLE_CAP - cobble
        conserve = stone_budget_limited(state, cobble)
        if remaining > 0 and not conserve:
            if remaining < 12:
                card_hit("C-242", "封口兜底采石仅补到圆石库存上限")
            yield "mine_stone", {"count": min(12, remaining)}
        elif info.get("covered_ore_pick") == pick:
            yield "mine_stone", {"count": 12}
        elif remaining > 0 and conserve:
            card_hit("C-328", "封口洞内圆石已足，跳过耗镐补石")
        else:
            card_hit("C-242", "封口圆石已足且无可采矿石，跳过兜底采石")


def _sight_cells(st, targets):
    reach = max(DIG_EYE_REACH, STATION_EYE_REACH)
    return {cell for target in targets if eye_to_block_dist(st, target) <= reach
            for cell in sight_envelope(st, target)}


class _WorkTerrain:
    """Share section and point evidence within one action-free worksite observation."""

    def __init__(self, ex, st, dim, cells, *, sight_targets=(), needs_state=needs_dry_state, force=True, reason):
        self.ex, self.force = ex, force
        exact = set(cells)
        sight = _sight_cells(st, sight_targets)
        observed = section_blocks(ex.client, exact | sight, dimension=dim, force=force,
                                  needs_state=needs_state, solid_only=sight - exact, reason=reason)
        self.blocks = {cell: block for cell, block in observed.items() if cell in exact}
        # A point fallback for LOS is not reused for a later forced material check.
        self.sight = observed

    def batch(self, cells):
        missing = [cell for cell in cells if cell not in self.blocks]
        if missing:
            fetched = point_blocks(self.ex.client, missing, force=self.force)
            self.blocks.update(fetched)
            self.sight.update(fetched)
        return self.blocks

    def block(self, cell):
        if cell not in self.blocks:
            # Match the old single-read policy (not_loaded/not_ready -> no evidence).
            block = self.blocks[cell] = point_block_or_empty(self.ex, cell, force=self.force)
            if block:
                self.sight[cell] = block
        return self.blocks[cell]

    def reachable(self, st, cell, *, reach):
        return can_reach_block(
            self.ex, st, cell, reach=reach, cache=self.sight,
            read_block=lambda p: point_block_or_empty(self.ex, p, force=self.force),
        )


def _work_reachable(ex, st, info, cell, *, reason):
    if eye_to_block_dist(st, cell) > DIG_EYE_REACH:
        return False
    terrain = _WorkTerrain(ex, st, info["dim"], (), sight_targets=(cell,),
                           needs_state=None, force=False, reason=reason)
    return terrain.reachable(st, cell, reach=DIG_EYE_REACH)


def _seal_cells(info):
    plan = info.get("exit_plan", {})
    if info.get("kind") == "surface_box" and not plan.get("bed_cells"):
        return _box_shell(block_cell(info["pos"]))
    return plan.get("seal_cells") or (tuple(info["cap"]),)


def shelter_seals_intact(ex, state, info):
    if info.get("wall_gap") or info.get("seal_unverified"):
        card_hit("C-1541", "洞壁壁龛回收后未回填，封口复核判为未封严")
        return False
    if info.get("kind") == "spawn_shelter":
        from .spawn_shelter import spawn_shelter_seals_intact

        return spawn_shelter_seals_intact(ex, info)
    bed_air, bed_shell = info.get("bed_recess_air", ()), info.get("bed_recess_shell", ())
    seals = tuple(p for p in _seal_cells(info) if p not in bed_air)
    surface_box = info.get("kind") == "surface_box"
    blocks = shelter_blocks(ex.client, (*seals, *bed_shell), dimension=info["dim"], force=True,
                            needs_state=needs_dry_state, solid_only=set(seals).difference(bed_shell) if surface_box else (),
                            reason="work-seals")
    solid = _box_solid if surface_box else _is_solid_stable
    return all(solid(blocks.get(p)) for p in seals) and all(_known_box_solid(blocks.get(p)) for p in bed_shell)


def shelter_surroundings_clear(ex, state, info):
    if not shelter_seals_intact(ex, state, info):
        return False
    # /status may report a closer zombie even when a creeper is within blast range.
    types = ["creeper"]
    if low_health_station_work(state.st, info):
        types.extend(("vex", "evoker", "warden"))
    try:
        return ex.client.get_entities(radius=_WORK_CREEPER_RADIUS, types=types).get("entities") == []
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return False
        raise


def mark_shelter_craft_path_blocked(ex, state, shelter, error, *, item):
    """Stop dispatching table work only for the seal that saw this craft fail."""
    if shelter is None or failure(error)[0] != "path_not_found":
        return
    # The gateway may have moved toward a different table before reporting failure.
    try:
        st = state.refresh_status(ex.client, max_age_s=0)
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return
    current = shelter_at_stance(state, st)
    if (current is None or current.get("craft_worksite_blocked")
            or any(current.get(key) != shelter.get(key) for key in ("pos", "dim", "entered_at"))
            or not state.is_in_sealed_shelter()):
        return
    current["craft_worksite_blocked"] = True
    state.set_sealed_shelter(current)
    card_hit("C-745", f"{item} 合成寻路失败，暂停本次封口内的工作台合成")


def require_shelter_worksite(ex, state, *, mining_site=None, excavating=False):
    st = state.refresh_status(ex.client, max_age_s=0)
    info = shelter_at_stance(state, st)
    if (not info or not info.get("cap")
            or (mining_site is not None and info.get("kind") in ("surface_box", "spawn_shelter"))):
        raise Replan("未确认仍位于封口作业站位")
    if info.get("opening"):
        raise Replan("避难所已开始打开出口，停止室内作业")
    if mining_site is not None and _mining_site(state, info) != mining_site:
        raise Replan("已离开原封口采石站位")
    if should_open_shelter(state, st):
        if shelter_hazard(state, st):
            raise Replan("避难所出现需立即撤离的险情")
        raise Replan("避难所已到黎明出洞时段")
    if info.get("kind") == MINE_SHELTER:
        if (mining_site is not None or excavating or not mine_work_safe(state, st, info, in_place=True, client=ex.client)
                or not check_mine_seals(ex, state, info)):
            raise Replan("矿道的就地工位或封口未通过复核")
        if st["food"] < DEEP_MINE_WORK_MIN_FOOD:
            card_hit("C-1023", "深层矿道无粮，复核封口后放行原地炉台作业")
        return st, info
    if not is_night_shelter_window(st):
        raise Replan("避难所已到黎明出洞时段")
    if mining_site is None:
        if not shelter_static_allowed(state, st, info):
            raise Replan("避难所不适合继续就地作业：状态不安全")
        if excavating and not shelter_mining_allowed(state, st, info, descent=True, client=ex.client):
            raise Replan("避难所不适合继续开挖工位")
        if not shelter_surroundings_clear(ex, state, info):
            raise Replan("未确认封口完好及八格内无危险敌怪，暂停室内作业")
        return st, info
    blocker = shelter_work_blocker(state, st)
    if not shelter_seals_intact(ex, state, info):
        raise Replan("未能确认避难所封口完好，暂停室内作业")
    if blocker:
        site = f"{info['dim']}:{mining_site[1]} seal={mining_site[2]}"
        # Don't turn an urgent Safety evacuation into an in-place mining wait.
        if any(h["severity"] == "urgent" and h["kind"] in ("flee", "void_risk")
               for h in Safety(state.config).hazards(state)):
            raise Replan(f"洞内采石需立即撤离：{blocker} {site}")
        info["mining_safety_pause"] = (mining_site, blocker)
        state.set_sealed_shelter(info)
        card_hit("C-249", f"暂停洞内采石 {blocker} {site}")
        raise Replan(f"洞内采石安全复查失败，暂挂：{blocker} {site}")
    if shelter_mining_safety_pause(state, info):
        raise Replan("洞内采石仍在等待安全状态稳定")
    return st, info


def _room(info):
    x, y, z = block_cell(info["pos"])
    air = {(x, y, z), (x, y + 1, z), *info.get("work_air", ())}
    reserved = set(_seal_cells(info))
    plan = info.get("exit_plan", {})
    if "anchor_cell" in plan:
        reserved.add(plan["anchor_cell"])
    # The route needs intact stair supports, including the first support at stance height.
    if info.get("kind") == MINE_SHELTER:
        reserved.update(info.get("breach_plugs", ()))
        reserved.update(info.get("stair_reserved", ()))
        reserved.update((x, y + dy, z) for x, y, z in info["mine_cells"] for dy in (0, 1, 2))
    reserved.update((x, y + dy, z) for x, y, z in info.get("exit_cells", ()) for dy in (-1, 0, 1, 2))
    reserved.update(info.get("work_stations", {}).values())
    reserved.update(info.get("bed_recess_air", ()))
    reserved.update(info.get("bed_recess_shell", ()))
    if (table := info.get("bed_table")) is not None:
        reserved.add(table)
    return air, reserved


def low_health_station_work(st, info):
    hp = st.get("health")
    return info.get("kind") in _RECESS_SHELTERS and _is_finite_num(hp) and hp < 14.0


def _can_place_station(st, info, kind, *, carried):
    if low_health_station_work(st, info):
        return bool(info.get("work_air")) or (
            kind in _RECESS_STATIONS and carried and info.get("station_recess") is not None
        )
    # Surface boxes can be exactly one column wide with all walls vital to the seal.
    return info.get("kind") != "surface_box" or bool(info.get("work_air"))


def _station_recess(ex, state, st, info, *, only=None, expected_air=None, occupied=None, foot_only=False, available=None):
    from .nav import overlaps_player_aabb

    if st.get("on_ground") is not True:
        return None

    x, y, z = block_cell(st["pos"] if foot_only else info["pos"])
    _, reserved = _room(info)
    reserved.add(tuple(info["cap"]))
    interior = {(x, y, z), (x, y + 1, z)}
    cells = {p for inside in interior for p in face_neighbors(inside) if p[1] == inside[1]}
    if foot_only:
        cells = {p for p in cells if p[1] == y}
    if only is not None:
        cells.intersection_update((only,))
    dim, memo = info["dim"], memo_for(state)
    cells = {p for p in cells - reserved if not is_protected_cell(p) and not memo.is_blocked(p, dimension=dim)
             and not overlaps_player_aabb(st["pos"], p) and (available is None or available(p))}
    if not cells:
        return None
    observed = _face_observation_cells(cells)
    terrain = _WorkTerrain(ex, st, dim, observed, sight_targets=cells, reason="work-station-recess")
    blocks = terrain.batch(observed)
    pick = best_pickaxe(state)
    # Prefer a bounded empty niche to making a cut. Only the inward face may be air.
    for cell in sorted(cells, key=lambda p: (bare(blocks.get(p, {}).get("name")) not in _RECESS_AIR,
                                            eye_to_block_dist(st, p), p)):
        block = blocks.get(cell, {})
        name = bare(block.get("name"))
        if occupied is not None:
            if name != occupied:
                continue
        elif expected_air is not None and (name in _RECESS_AIR) != expected_air:
            continue
        if occupied is None and name not in _RECESS_AIR and not (
            name in _TEMP_EXCAVATABLE and name not in _SHORT_SOFT_FLOORS
            and _known_box_solid(block) and _can_dig_cell(block, has_pick=bool(pick))[0]
        ):
            continue
        if (all(bare(blocks.get(p, {}).get("name")) in _RECESS_AIR if p in interior
                else _known_box_solid(blocks.get(p)) and bare(blocks[p]["name"]) not in _SHORT_SOFT_FLOORS
                for p in face_neighbors(cell))
                and terrain.reachable(st, cell, reach=TEMP_STATION_REACH)):
            return cell
    return None


def observe_shelter_station_recess(ex, state, st, info, kinds):
    """Called only after observing intact seals and nearby entities."""
    if not low_health_station_work(st, info):
        return info
    stations = info.get("work_stations", {})
    needed = ("crafting_table" in kinds and "crafting_table" not in stations and state.count("crafting_table")) or (
        "furnace" in kinds and "furnace" not in stations and state.count("furnace")
        and best_fuel_for(state, 1, allow_lava_bucket=False) is not None
    )
    cell = _station_recess(ex, state, st, info) if needed else None
    if cell != info.get("station_recess"):
        info = {**info, "station_recess": cell}
        state.set_sealed_shelter(info)
    return info


def check_shelter_station_recess(ex, state, cell, *, kind, digging=False, tool=None, reclaim=False, fallback=False):
    st, info = require_shelter_worksite(ex, state)
    geometry = info
    if reclaim and info.get("work_stations", {}).get(kind) == cell:
        geometry = {**info, "work_stations": {k: p for k, p in info["work_stations"].items() if k != kind}}
    if ((not fallback and info.get("station_recess") != cell) or _station_recess(
        ex, state, st, geometry, only=cell, expected_air=not digging, occupied=kind if reclaim else None,
        foot_only=fallback,
    ) != cell):
        if not fallback and info.pop("station_recess", None) is not None:
            state.set_sealed_shelter(info)
        raise Replan("避难所单格工位不再由干燥实壁包围")
    if not (reserve := info.get("exit_pick_uses")):
        return
    inventory = state.refresh_inventory(ex.client)
    held = inventory.get("held") or {}
    dig_pick = (tool or bare(held.get("name"))) if digging else None
    reclaim_pick = best_pickaxe(state) if kind == "furnace" else bare(held.get("name"))
    for pick in {dig_pick, reclaim_pick}:
        if pick and pick.endswith("_pickaxe"):
            uses = int(pick == dig_pick) + int(pick == reclaim_pick)
            copies = [row for row in inventory.get("items", ()) if bare(row.get("name")) == pick]
            if bare(held.get("name")) == pick:
                copies.append(held)
            if not copies or any((stack_remaining_durability(row) or 0) < reserve + uses for row in copies):
                raise Replan("保留出洞用的镐耐久，暂停开凿临时工位")


def _mine_station_slots(state, st, info):
    from .field import _support_cells
    from .nav import overlaps_player_aabb

    # Keep stations off the stance, ascent and plugs.
    air, reserved = _room(info)
    pos = st["pos"]
    stance = block_cell(pos)
    candidates = {p for p in face_neighbors(stance)
                  if p[1] == stance[1] and p in air and p not in reserved and not is_protected_cell(p)}
    if not candidates:
        return candidates
    supports = set(_support_cells(pos))
    clear = {p for p in candidates if p not in supports and not overlaps_player_aabb(pos, p)}
    if not clear:
        card_hit("C-1185", "封口矿道炉位与玩家碰撞箱或脚底承重重叠，跳过便携炉")
        return clear
    cache, dim = voxel_cache_for(state), info["dim"]
    return {p for p in clear
            if not cache.is_unreachable(_MINE_FURNACE_PLACEMENT_KEY, p, dimension=dim, stance_cell=stance)}


def _can_make_mine_furnace_recess(state, st, info):
    return (mine_work_ready(state, st, info) and not voxel_cache_for(state).is_unreachable(
        _MINE_FURNACE_RECESS_KEY, block_cell(st["pos"]), dimension=info["dim"],
    ))


def _make_mine_station_recess(ex, state, st, info, *, kind, available=None):
    """Open at most one fully walled foot-level cell without changing the retreat route."""
    origin, epoch = block_cell(st["pos"]), ex._preempt_epoch

    cell = _station_recess(ex, state, st, info, expected_air=False, foot_only=True, available=available)
    if cell is not None:
        allowed = _picks(state, info["exit_pick_uses"] + 1)
        pick = yield from prepare_mining_pick(ex, state, allowed=allowed, stop_on=lambda: ("hurt", "death"))
        st, live = require_shelter_worksite(ex, state)
        if block_cell(st["pos"]) != origin or ex._preempt_epoch != epoch or live["scope"] != info["scope"]:
            raise Replan("开凿矿道工位前站位或安全条件变化")
        if (mine_work_ready(state, st, live, frozenset((pick,)), client=ex.client,
                            table_recess=kind == "crafting_table")
                and _station_recess(ex, state, st, live, only=cell, expected_air=False, foot_only=True,
                                    available=available) == cell):
            live["pending_cut"] = cell
            state.set_sealed_shelter(live)
            with track_local_mutation(ex, state, cell, kind="dig"):
                result = ex.dig(list(cell), collect=False, tool=pick, stop_on=("hurt", "death"), retries=0)
            reason = "night_mine_furnace_recess" if kind == "furnace" else "night_mine_table_recess"
            yield rec("dig", result, pos=list(cell), reason=reason, collect=False)
            check_interrupted(result)
            if ex._preempt_epoch != epoch:
                raise Replan("开凿矿道工位被安全调度抢占，先复核开凿格")
            if (yield from repair_mine_cut(ex, state, live)):
                return live
            if cell in live["work_air"]:
                if kind == "crafting_table":
                    card_hit("C-1337", "没有离路台位，保留封口和撤离耐久开凿单格台龛")
                else:
                    card_hit("C-1229", "保留原封口和撤离耐久，确认矿内单格炉龛")
                return live
    if kind == "furnace":
        voxel_cache_for(state).mark_unreachable(
            _MINE_FURNACE_RECESS_KEY, origin, dimension=info["dim"], ttl_s=_SHELTER_FURNACE_LOAD_RETRY_S,
        )
    return info


def _mine_furnace_face(info, cell):
    return (cell not in info["exit_plan"]["seal_cells"] and cell not in info["breach_plugs"]
            and any(p in info["work_air"] for p in face_neighbors(cell)))


def _known_mine_furnaces(state, st, info):
    return {
        cell for cell in local_iron_furnaces(state, st)
        if _mine_furnace_face(info, cell)
    }


def observe_shelter_stations(ex, state, st, info, kinds):
    """Verify only requested interior stations, never scan beyond the enclosure."""
    from .recipes import craft_table_cooling

    recorded = info.get("work_stations", {})
    if info.get("kind") == "spawn_shelter":
        # Only the camp interior can supply stations; do not adopt adjacent outdoor blocks.
        cx, y, cz = info["center"]
        faces = {(cx + dx, y, cz + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1)}
    elif info.get("kind") == MINE_SHELTER:
        faces = _known_mine_furnaces(state, st, info) | set(recorded.values())
    else:
        air, _ = _room(info)
        faces = {cell for interior in air for cell in face_neighbors(interior)} - air
    if info.get("kind") == "surface_box":
        exit_columns = {cell[::2] for cell in info.get("exit_cells", ())}
        faces.intersection_update(cell for cell in _seal_cells(info) if cell[::2] not in exit_columns)
    else:
        seals = set(_seal_cells(info))
        if (table := info.get("exit_plan", {}).get("bed_table")) is not None:
            seals.discard(table)
        faces.difference_update(seals)
    cells = sorted(faces)
    terrain = _WorkTerrain(ex, st, info["dim"], cells, sight_targets=cells,
                           needs_state=None, reason="work-station-observation")
    blocks = terrain.batch(cells)
    stations = {kind: cell for kind, cell in recorded.items() if kind not in kinds}
    reach = STATION_EYE_REACH if info.get("kind") == MINE_SHELTER else TEMP_STATION_REACH
    for cell in cells:
        kind = bare(blocks.get(cell, {}).get("name"))
        if (kind in kinds and (kind not in stations or cell == recorded.get(kind))
                and terrain.reachable(st, cell, reach=reach)):
            if kind == "crafting_table" and craft_table_cooling(state, cell):
                card_hit("C-307", "避难所观测跳过仍在冷却的工作台")
                continue
            stations[kind] = cell
    if stations != recorded:
        info = {**info, "work_stations": stations}
        state.set_sealed_shelter(info)
    return info


def _face_candidates(state, st, info, cells, air, reserved):
    x, y, z = block_cell(info["pos"])
    dim, memo = info["dim"], memo_for(state)
    frontier = []
    for dist, cell in sorted((eye_to_block_dist(st, p), p) for p in cells - air - reserved):
        if dist > DIG_EYE_REACH:
            break
        if (y - 1 <= cell[1] <= y + 1 and (cell[0], cell[2]) != (x, z)
                and not is_protected_cell(cell) and not memo.is_blocked(cell, dimension=dim)):
            frontier.append(cell)
    return frontier


def _face_observation_cells(frontier):
    return set(frontier).union(neighbor for cell in frontier for neighbor in face_neighbors(cell))


def _mining_frontier(ex, state, st, info, *, reason):
    air, reserved = _room(info)
    cells = {p for cell in air for p in face_neighbors(cell)}
    frontier = _face_candidates(state, st, info, cells, air, reserved)
    terrain = _WorkTerrain(ex, st, info["dim"], _face_observation_cells(frontier),
                           sight_targets=frontier, reason=reason)
    return frontier, terrain, air


def _covered_face(st, frontier, terrain, air, *, materials, has_pick, probe=False):
    if probe:
        # On the point fallback, only matching blocks need their neighbors checked.
        observed = terrain.batch(frontier)
        frontier = (cell for cell in frontier if bare(observed.get(cell, {}).get("name")) in materials)
    for cell in frontier:
        neighbors = face_neighbors(cell)
        blocks = terrain.batch((cell, *neighbors))
        block = blocks.get(cell, {})
        name = bare(block.get("name"))
        if name not in materials or not _is_solid_stable(block):
            continue
        ok, needs_pick = _can_dig_cell(block, has_pick=has_pick)
        if name in _DIAMOND_ORES:
            ok, needs_pick = has_pick and block.get("diggable") is not False, True
        if not ok:
            continue
        for neighbor in neighbors:
            nb = blocks.get(neighbor, {})
            nb_name = bare(nb.get("name"))
            if (_is_solid_stable(nb) and (nb_name in _COVER or nb_name.endswith("_planks"))
                    or (neighbor in air and neighbor[1] >= cell[1] and nb_name in AIR)):
                continue
            break
        else:
            if terrain.reachable(st, cell, reach=DIG_EYE_REACH):
                return cell, needs_pick, name
    return None


def require_exit_pick_reserve(ex, state, info, *, needs_pick):
    if (reserve := info.get("exit_pick_uses")):
        held = state.refresh_inventory(ex.client).get("held") or {}
        durability = held.get("durability")
        held_pick = bare(held.get("name")).endswith("_pickaxe")
        if (needs_pick or held_pick) and (not isinstance(durability, (list, tuple))
                                          or not durability or durability[0] <= reserve):
            raise EnvBlocked("保留出洞用的镐耐久", missing_predicate="shelter_pick_durability",
                             searched_volume="手持镐", wake_on="cell_or_inventory_changed")


def _dig_face(ex, state, info, cell, *, collect, needs_pick):
    require_exit_pick_reserve(ex, state, info, needs_pick=needs_pick)
    try:
        result = ex.dig(list(cell), collect=collect, stop_on=("hurt", "death"))
    except Replan as exc:
        if failure(exc)[0] == "protected_region":
            record_protected_cell(cell, memo_for(state), info["dim"])
        raise
    voxel_cache_for(state).invalidate(cell, dimension=info["dim"])
    if result.get("dug"):
        state.set_sealed_shelter({**info, "work_air": (*info.get("work_air", ()), cell)})
    yield rec("dig", result, pos=list(cell))
    if cause := result.get("interrupted_by"):
        raise Replan(f"洞内开挖中断：{cause}")
    if not result.get("dug"):
        raise Replan("洞内开挖未确认净空")
    state.refresh_inventory(ex.client)
    return result


def _mining_ores(pick):
    ores = _COAL_ORES
    if pick in STONE_OR_BETTER_PICKS:
        ores |= _IRON_ORES
    if pick in _IRON_PICKS:
        ores |= _DIAMOND_ORES
    return ores


def shelter_mining_probe_due(state, info, *, now):
    from ..loop.starter_skills import total_cobble

    if info.get("mining_exhausted"):
        return False
    if shelter_mining_suspended(info):
        return now >= info["soft_budget_probe_at"]
    cobble = total_cobble(state)
    return best_pickaxe(state) in STONE_OR_BETTER_PICKS and (
        cobble >= NIGHT_FALLBACK_COBBLE_CAP or stone_budget_limited(state, cobble)
    )


def refresh_shelter_mining_evidence(ex, state, st, info, *, now):
    """Check covered faces during the existing wait poll, without digging or unsealing."""
    from ..loop.starter_skills import total_cobble

    suspended = shelter_mining_suspended(info)
    cobble = total_cobble(state)
    ore_only = cobble >= NIGHT_FALLBACK_COBBLE_CAP or stone_budget_limited(state, cobble)
    if not suspended and not ore_only:
        return
    pick = best_pickaxe(state)
    if not pick or (ore_only and pick not in STONE_OR_BETTER_PICKS):
        return
    ores = _mining_ores(pick)
    frontier, terrain, air = _mining_frontier(ex, state, st, info, reason="work-mining-probe")
    target = _covered_face(st, frontier, terrain, air, materials=ores if ore_only else ores | _STONE,
                           has_pick=True, probe=True)
    if suspended:
        if target is not None and shelter_seals_intact(ex, state, info):
            del info["soft_budget_probe_at"]
        else:
            info["soft_budget_probe_at"] = now + _SOFT_BUDGET_PROBE_INTERVAL_S
            target = None
    if ore_only:
        previous_ore = info.pop("covered_ore_pick", None)
        previous_empty = info.pop("covered_ore_empty_for", None)
        observed_ore = pick if target is not None else None
        observed_empty = pick if (target is None and not info.get("opening")
                                  and not shelter_mining_safety_pause(state, info)) else None
        if observed_ore is not None:
            info["covered_ore_pick"] = observed_ore
        if observed_empty is not None:
            info["covered_ore_empty_for"] = observed_empty
            if previous_empty != observed_empty:
                card_hit("C-285", "圆石已足且已探明无安全暴露矿面，允许封口下矿")
        if not suspended and (previous_ore, previous_empty) == (observed_ore, observed_empty):
            return
    else:
        info.pop("covered_ore_empty_for", None)
    state.set_sealed_shelter(info)


def _soft_budget_blocked():
    return EnvBlocked(
        "洞内剥离表土后仍未触及石面，本洞采石暂挂",
        missing_predicate="covered_hard_mining_face",
        searched_volume="避难站位眼距内的实体侧壁",
        wake_on="shelter_hard_face",
    )


def mine_in_shelter(ex, state, count, *, prepare_pick, check_pick):
    """Expand the side cavity from the original stance; never dig the seal or floor underfoot."""
    from ..loop.starter_skills import total_cobble

    info = state.get_sealed_shelter()
    if not info or not info.get("cap") or not info.get("pos"):
        raise Replan("未确认原封口采石站位")
    mining_site = _mining_site(state, info)

    state.refresh_inventory(ex.client)
    before_cobble = total_cobble(state)
    before_drops = {item: state.count(item) for item in MINING_DROPS}
    dug_rock = False

    def gained_material():
        return total_cobble(state) > before_cobble or any(
            state.count(item) > before for item, before in before_drops.items()
        )

    # After an unproductive budget, check once more for exhaustion without digging again.
    for index in range(count + 1):
        if index == count and gained_material():
            return
        st, info = require_shelter_worksite(ex, state, mining_site=mining_site)
        if shelter_mining_suspended(info):
            raise _soft_budget_blocked()
        if info.pop("covered_ore_pick", None) is not None:
            state.set_sealed_shelter(info)
        if info.pop("covered_ore_empty_for", None) is not None:
            state.set_sealed_shelter(info)
        pick = best_pickaxe(state)
        if not pick:
            raise Replan("洞内采矿没有可用的镐")
        cobble = total_cobble(state)
        if pick == "wooden_pickaxe" and cobble >= _WOOD_COBBLE_CAP:
            card_hit("C-243", "洞内木镐采石达到 16 块，结束本批")
            if gained_material():
                return
            raise Replan("洞内木镐采石库存已达上限")
        ore_only = cobble >= NIGHT_FALLBACK_COBBLE_CAP or stone_budget_limited(state, cobble)
        ores = _mining_ores(pick)
        materials = ores if ore_only else ores | _STONE
        frontier, terrain, air = _mining_frontier(ex, state, st, info, reason="work-mining-frontier")
        target = hard_face = _covered_face(st, frontier, terrain, air, materials=materials,
                                           has_pick=True, probe=ore_only)
        if target is None and not ore_only:
            target = _covered_face(st, frontier, terrain, air, materials=_SOFT_DIG_BLOCKS, has_pick=False)
        if target is None:
            if gained_material():
                return
            if ore_only:
                raise Replan("洞内圆石库存已足，未确认可安全采挖的暴露矿石")
            state.set_sealed_shelter({**info, "mining_exhausted": True})
            raise EnvBlocked("洞内可安全开挖侧壁已耗尽且未采到石头/矿石",
                             missing_predicate="covered_mining_face",
                             searched_volume="避难站位眼距内的实体侧壁", wake_on="cell_or_inventory_changed")
        if index == count:
            if dug_rock:
                raise Replan("洞内采矿掉落物未入包")
            if hard_face is not None:
                raise Replan("洞内已露出可采石面，本趟开挖预算已用尽")
            state.set_sealed_shelter({**info, "soft_budget_probe_at": monotonic() + _SOFT_BUDGET_PROBE_INTERVAL_S})
            raise _soft_budget_blocked()
        cell, needs_pick, name = target
        if needs_pick:
            if not (yield from prepare_pick(ex, state, name, cell, reserve=info.get("exit_pick_uses") or 0)):
                raise Replan("洞内矿石缺少合规镐，保留矿块")
            st, info = require_shelter_worksite(ex, state, mining_site=mining_site)
            if not _work_reachable(ex, st, info, cell, reason="work-mining-reach-recheck"):
                raise Replan("洞内采矿站位已经变化")
        if ore_only:
            card_hit("C-242", "封口库存达上限，仅挖已核验可采矿石")
        result = yield from _dig_face(ex, state, info, cell, collect=needs_pick, needs_pick=needs_pick)
        if needs_pick:
            check_pick(state, result)
            dug_rock = True


def _local_station(ex, state, st, info, kinds, *, idle_furnace=False):
    from .recipes import craft_table_cooling

    reach = STATION_EYE_REACH if info.get("kind") == MINE_SHELTER else TEMP_STATION_REACH
    book = lease_book_for(state)
    stations = info.get("work_stations", {})
    cells = [(kind, stations[kind]) for kind in kinds if kind in stations]
    if not cells:
        return None
    cells.sort(key=lambda pair: eye_to_block_dist(st, pair[1]))
    station_cells = {cell for _, cell in cells}
    terrain = _WorkTerrain(ex, st, info["dim"], station_cells, sight_targets=station_cells,
                           reason="work-station-search")
    for kind, cell in cells:
        if kind == "crafting_table" and craft_table_cooling(state, cell):
            card_hit("C-307", "避难所制装不再复用超时工作台")
            continue
        if (bare(terrain.block(cell).get("name")) == kind
                and terrain.reachable(st, cell, reach=reach)
                and (not idle_furnace or _idle_shelter_furnace(state, book, cell, info["dim"]))):
            return kind, cell
    return None


def shelter_crafting_table(ex, state, st):
    """Observe an existing interior workbench without placing, crafting, or moving."""
    info = shelter_at_stance(state, st)
    if info is None:
        return None
    if (station := _local_station(ex, state, st, info, ("crafting_table",))) is not None:
        return station[1]
    observed = observe_shelter_stations(ex, state, st, info, ("crafting_table",))
    return observed.get("work_stations", {}).get("crafting_table")


def craft_shelter_exit_pick(ex, state, st, info, item):
    """Only restore the exit tool; do not reopen general work or carve new bench space."""
    from ..loop.gear_table_wait import suspend_gear_table
    from ..loop.starter_skills import (
        _GEAR_NEEDS, _TABLE_CRAFT_FAILURE_TTL_S, CraftTableStanceBlocked, _craft_with_space,
        _prepare_gear_sticks, _prepare_recipe_planks, _table_world,
    )

    if best_pickaxe(state) is not None:
        return
    if info is None or not shelter_exit_needs_pick(state, info):
        raise Replan("已离开需要补镐的避难所出口")
    origin, world, epoch = block_cell(st["pos"]), _table_world(state, st), ex._preempt_epoch
    pos, entered_at = info["pos"], info.get("entered_at")

    def check():
        now = state.refresh_status(ex.client, max_age_s=0)
        current = shelter_at_stance(state, now)
        if (current is None or current["pos"] != pos or current.get("entered_at") != entered_at
                or _table_world(state, now) != world or block_cell(now["pos"]) != origin
                or ex._preempt_epoch != epoch or not shelter_exit_pick_work_safe(state, now)):
            raise Replan("避难所补镐站位或安全状态已改变")

    check()
    planks, sticks, _ = _GEAR_NEEDS[item]
    yield from _prepare_gear_sticks(ex, state, sticks, check_safety=check)
    yield from _prepare_recipe_planks(ex, state, planks, item, check_safety=check)

    def craft_here(table):
        yield from _craft_with_space(ex, state, item, table_pos=list(table), table_world=world,
                                     verify_landing=True, check_safety=check)

    # Keep both the open stair and the original vertical escape column clear.
    reserved = {cell[::2] for cell in (*info.get("exit_cells", ()), tuple(info["entrance"]), tuple(info["cap"]),
                                    *info["exit_plan"].get("seal_cells", ()))}
    try:
        yield from temp_station(ex, state, st, work=craft_here, check=check, reserve_planks=planks,
                                excavate=False, available=lambda cell: cell[::2] not in reserved)
    except TempStationUnavailable as exc:
        if exc.missing_supplies:
            raise suspend_gear_table(state, state.st, item) from exc
        raise CraftTableStanceBlocked(
            monotonic() + _TABLE_CRAFT_FAILURE_TTL_S, message="避难所出口旁未确认安全补镐工位",
        ) from exc


def smelt_in_shelter(ex, state, *, input_item, output_item, kinds, consumer):
    state.refresh_inventory(ex.client)
    _, info = require_shelter_worksite(ex, state)
    for lease in _ready_leases(state, info, consumer):
        field_lease = lease.consumer == "smelt_iron"

        def check_station():
            _require_shelter_station(ex, state, lease.station_kind, lease.pos, field_lease=field_lease)

        if (yield from collect_leased(ex, state, lease, check_safety=check_station)) > 0:
            if field_lease:
                card_hit("C-1216", "不拆矿道封口，原地取回封口前炉批中的铁锭")
            card_hit("C-243", f"封口内取成品 {lease.expected_output}")
            return False
        raise Replan("避难所熔炉暂未确认有可取成品")
    return (yield from load_in_shelter(
        ex, state, input_item=input_item, output_item=output_item, kinds=kinds, consumer=consumer,
    ))


def shelter_food_ready(state, st, info):
    return (
        next(_ready_leases(state, info, "gather_food"), None) is not None
        or (_smelt_inputs(state)[0] and _can_load(state, st, info, _FOOD_STATIONS))
    )


def load_in_shelter(ex, state, *, input_item, output_item, kinds, consumer):
    count = min(6, state.count(input_item))
    if count <= 0:
        raise Replan("避难所无可收取成品或缺少冶炼原料")
    carried = next(((n, fuel) for n in range(count, 0, -1)
                    if (fuel := best_fuel_for(state, n, allow_lava_bucket=False)) is not None), None)
    st, info = require_shelter_worksite(ex, state)
    station = _local_station(ex, state, st, info, kinds, idle_furnace=True)
    if station is None:
        info = observe_shelter_stations(ex, state, st, info, kinds)
        station = _local_station(ex, state, st, info, kinds, idle_furnace=True)
    if station is not None:
        kind, pos = station
        return (yield from _load_at_shelter_station(
            ex, state, input_item, output_item, consumer, count, carried, kind, pos,
        ))
    if carried is None:
        raise Replan("没有可用燃料维护临时熔炉")
    mine = info.get("kind") == MINE_SHELTER
    stations = info.get("work_stations", {})
    kind = next((kind for kind in kinds if kind not in stations and state.count(kind)
                 and _can_place_station(st, info, kind, carried=True)), None)
    fallback = consumer == SmeltShelterIron.name and (kind or "furnace") == "furnace" and (
        info["kind"] not in ("surface_box", "spawn_shelter") and state.count("furnace")
        and "furnace" not in stations
    )
    if fallback:
        kind = "furnace"
    slots = _mine_station_slots(state, st, info) if mine else None
    if mine and not fallback and kind == "furnace" and not slots and _can_make_mine_furnace_recess(state, st, info):
        info = yield from _make_mine_station_recess(ex, state, st, info, kind=kind)
        slots = _mine_station_slots(state, st, info)
    if ((not fallback and not _can_place_station(st, info, kind or "furnace", carried=kind is not None))
            or (mine and not fallback and (kind is None or not slots))
            or (kind is None and "furnace" in stations)):
        raise EnvBlocked("避难所没有安全熔炉位", missing_predicate="covered_station:furnace",
                         searched_volume="避难站位四侧", wake_on="cell_or_inventory_changed")
    kind = kind or "furnace"
    origin = block_cell(st["pos"])
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def check_site():
        now, current = require_shelter_worksite(ex, state)
        if (block_cell(now["pos"]) != origin or state.world_scope() != scope or ex._preempt_epoch != epoch
                or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("临时避难所熔炉已不在原工位或被安全调度抢占") from ApiError("interrupted")
        return now, current

    def smelt_here(pos):
        from .survival_food import _load_temporary_furnace_batch

        _, current = check_site()
        state.set_sealed_shelter({
            **current, "work_stations": {**current.get("work_stations", {}), kind: pos},
        })

        def check_station():
            _require_shelter_station(ex, state, kind, pos, worksite=check_site())

        target = {"pos": list(pos)}
        check_station()
        view = yield from window_view(ex, target)
        check_interrupted(view)
        if (bare(view.get("window")) not in (kind, "furnace")
                or any((view.get("sections") or {}).get(slot) != [] for slot in ("input", "fuel", "output"))):
            raise Replan("临时避难所熔炉未确认空炉")
        qty, fuel = carried
        lease = yield from _load_temporary_furnace_batch(
            ex, state, target, kind, input_item, output_item, qty, fuel, consumer, check_station,
        )
        card_hit("C-243", f"封口内装炉 {input_item}")

        deadline = lease.ready_at + 10.0
        while monotonic() < deadline:
            check_station()
            view = yield from window_view(ex, target)
            check_interrupted(view)
            if window_amount(view, "output", output_item) >= qty:
                if (yield from collect_leased(ex, state, lease, view=view, check_safety=check_station)) == qty:
                    card_hit("C-981", f"封口临时炉原地收回 {qty} 份 {output_item}")
                    return True
                break
            if not window_section(view, "input"):
                break
            delay = min(1.0, deadline - monotonic())
            if delay > 0:
                sleep(delay)
            yield rec("wait_shelter_smelt", pos=list(pos))
        raise Replan("临时避难所熔炉未确认取完成品，保留租约")

    book = lease_book_for(state)

    def available(pos):
        return _idle_shelter_furnace(state, book, pos, info["dim"])

    try:
        return (yield from temp_station(
            ex, state, st, kind, reuse=False, check=check_site, work=smelt_here, slots=slots,
            available=available, excavate=not mine and not fallback and shelter_mining_allowed(state, st, info),
            shelter_furnace_fallback=fallback,
        ))
    except TempStationUnavailable as exc:
        if not mine or exc.nearby_hostile or exc.missing_supplies:
            raise
        check_site()
        cache = voxel_cache_for(state)
        for pos in slots:
            cache.mark_unreachable(_MINE_FURNACE_PLACEMENT_KEY, pos, dimension=info["dim"],
                                   stance_cell=origin, ttl_s=_SHELTER_FURNACE_LOAD_RETRY_S)
        card_hit("C-1185", "封口矿道便携炉位复核或放置失败，退避原站位的候选格")
        raise EnvBlocked("避难所没有安全熔炉位：候选格未通过放置复核",
                         missing_predicate="covered_station:furnace", searched_volume="已记录的矿道炉位",
                         wake_on="cooldown", retry_after_s=_SHELTER_FURNACE_LOAD_RETRY_S) from exc


def _load_at_shelter_station(ex, state, input_item, output_item, consumer, count, carried, kind, pos):
    def check_station():
        _require_shelter_station(ex, state, kind, pos)

    target, dim = {"pos": list(pos)}, state.world_scope()[0]

    def defer(reason):
        voxel_cache_for(state).mark_unreachable(
            _SHELTER_FURNACE_LOAD_KEY, pos, dimension=dim, ttl_s=_SHELTER_FURNACE_LOAD_RETRY_S,
        )
        card_hit("C-746", f"封口炉短期不可装料，暂缓派发 {pos}")
        return Replan(reason)

    try:
        check_station()
        view = yield from window_view(ex, target)
        if bare(view.get("window")) not in (kind, "furnace"):
            raise defer("避难所工位未确认是预期的熔炉窗口")
        if output := window_section(view, "output"):
            item, amount = bare(output[0].get("name")), output[0].get("count")
            if len(output) != 1 or not item or type(amount) is not int or amount < 1:
                raise defer("避难所熔炉成品槽观测不明确，停止装料")
            yield from _take_with_space(ex, state, target, view, "output", item, amount, check_safety=check_station)
            card_hit("C-746", f"封口装炉前取回已有成品 {item}")
            if item == output_item:
                return False
            check_station()
            view = yield from window_view(ex, target)
            if window_section(view, "output"):
                raise defer("避难所熔炉仍有成品，先收取再装料")
        if window_section(view, "input"):
            raise defer("避难所熔炉仍有原料，先处理已有炉批")

        queued = queued_fuel_capacity(view)
        if queued is None and window_section(view, "fuel"):
            raise defer("避难所熔炉燃料槽观测不明确，停止装料")
        capacity = queued[1] if queued else 0
        carried_batch = carried[0] if carried else 0
        funded = max(capacity, carried_batch)
        if not funded:
            raise defer("避难所熔炉槽内燃料不足，背包也没有可用燃料")
        if funded < count:
            count = funded
            if count > carried_batch:
                card_hit("C-747", f"封口炉按槽内燃料缩为 {count} 个 {input_item} 的炉批")
        fuel_item, fuel_count = carried[1] if carried else (None, 0)
        yield from load_and_lease(
            ex, state, pos, station_kind=kind, input_item=input_item, count=count,
            fuel_item=fuel_item, fuel_count=fuel_count, expected_output=output_item, consumer=consumer,
            view=view, check_safety=check_station,
        )
    except Replan as exc:
        if failure(exc)[0] in ("no_window", "out_of_reach", "section_full") or _is_inventory_full(exc):
            raise defer(str(exc)) from exc
        raise
    if queued is not None and capacity < count:
        card_hit("C-746", f"封口炉槽内燃料不足或不兼容，换用 {fuel_item}")
    card_hit("C-243", f"封口内装炉 {input_item}")
    return True


def _require_shelter_station(ex, state, kind, pos, *, worksite=None, field_lease=False):
    st, info = require_shelter_worksite(ex, state) if worksite is None else worksite
    terrain = _WorkTerrain(ex, st, info["dim"], (pos,), sight_targets=(pos,),
                           needs_state=None, reason="work-station-lease")
    block = terrain.block(pos)
    mine = info.get("kind") == MINE_SHELTER
    reach = STATION_EYE_REACH if mine else TEMP_STATION_REACH
    inside = (mine and _mine_furnace_face(info, pos)) if field_lease else (
        info.get("work_stations", {}).get(kind) == pos
    )
    if not (inside and bare(block.get("name")) == kind and terrain.reachable(st, pos, reach=reach)):
        if field_lease and mine:
            voxel_cache_for(state).mark_unreachable(
                _MINE_LEASE_REACH_KEY, pos, dimension=info["dim"], stance_cell=block_cell(st["pos"]),
            )
        raise Replan("室内熔炉已不在当前可达工作位")


@register
class SmeltShelterIron(Skill):
    name = "smelt_shelter_iron"
    verified = "live"
    description = "在封闭避难所原地冶炼粗铁，不出洞找炉"
    goal = "acq:iron_ingot"

    @classmethod
    def failure_scope(cls, goal, state):
        info = shelter_at_stance(state, state.st)
        return (mine_work_scope(f"{cls.goal}:shelter_furnace", info)
                if info is not None and info.get("kind") == MINE_SHELTER else cls.goal)

    @property
    def attempted_scope(self):
        return getattr(self, "_work_scope", self.goal)

    @classmethod
    def ready_to_collect(cls, state, info):
        return next(_ready_leases(state, info, cls.name), None) is not None

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        info = shelter_at_stance(state, st)
        if not info or not (
            mine_work_safe(state, st, info, in_place=True)
            if info.get("kind") == MINE_SHELTER else shelter_static_allowed(state, st, info)
        ):
            return "仅在安全的封闭避难所内冶炼"
        if cls.ready_to_collect(state, info):
            return ""
        if _shelter_iron_load_deferred(state, info):
            return "封口铁炉开窗暂缓，等待已有批次"
        mine = info.get("kind") == MINE_SHELTER
        if state.count("raw_iron") and (
            _can_load(state, st, info, _IRON_STATIONS,
                      can_place=not mine or st["food"] >= DEEP_MINE_NO_FOOD_MINE_FLOOR)
            or (mine and (_known_mine_furnaces(state, st, info) or (
                state.count("furnace") and best_fuel_for(state, 1, allow_lava_bucket=False) is not None
                and _can_make_mine_furnace_recess(state, st, info)
            )))
        ):
            return ""
        return "没有可就地冶炼的粗铁、燃料或空闲熔炉"

    def run(self, ex, state):
        self._work_scope = self.failure_scope(self.goal, state)
        self._loaded = yield from smelt_in_shelter(
            ex, state, input_item="raw_iron", output_item="iron_ingot", kinds=_IRON_STATIONS, consumer=self.name,
        )
        if self._loaded and self._work_scope != self.goal:
            card_hit("C-967", "深层封口内完成粗铁装炉，不走矿道出口")

    def verify_done(self, state, before_counts):
        return "" if self._loaded or state.count("iron_ingot") > before_counts.get("iron_ingot", 0) else "未确认装炉或取回铁锭"
