"""Work against observed interior faces without walking or opening the shelter."""
from __future__ import annotations

from time import monotonic

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Replan, Safety
from .base import Skill, failure, rec
from .camp_plan import is_protected_cell, record_protected_cell
from .furnace import _is_inventory_full, _take_with_space
from .furnace_lease import best_fuel_for, collect_leased, lease_book_for, load_and_lease, queued_fuel_capacity
from .items import AIR, STONE_OR_BETTER_PICKS, bare, best_pickaxe
from .mine_shelter import KIND as MINE_SHELTER, check_mine_seals, mine_work_safe, mine_work_scope
from .night_furnace import local_iron_furnaces
from .night_shelter import (
    _HARD_DIG_BLOCKS, _SOFT_DIG_BLOCKS, _WORK_CREEPER_RADIUS, _box_shell, _box_solid,
    _can_dig_cell, _is_solid_stable, deep_sealed_mine, hostile_clear, is_night_shelter_window, safe_for_shelter_work,
    shelter_at_stance, shelter_hazard, shelter_static_allowed, shelter_work_blocker, should_open_shelter,
)
from .nav import overlaps_player_aabb
from .pick_budget import iron_pick_count, stone_budget_limited
from .registry import register
from .shelter_terrain import needs_dry_state, point_block_or_empty, point_blocks, section_blocks, shelter_blocks
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist, feet_pos, sight_envelope,
)
from .voxel_cache import voxel_cache_for
from .windows import window_section, window_view
from .world_memo import memo_for
from .workstations import record_placed_station

_FOOD_STATIONS = ("smoker", "furnace")
_IRON_STATIONS = ("blast_furnace", "furnace")
_SHELTER_FURNACE_LOAD_KEY = "shelter_furnace_load"
_SHELTER_FURNACE_LOAD_RETRY_S = 120.0
_IRON_PICKS = ("iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe")
_IRON_GEAR = ("iron_pickaxe", "shield", "iron_sword", "iron_chestplate", "iron_leggings", "iron_helmet", "iron_boots")
_STONE = frozenset({"stone", "cobblestone", "deepslate", "cobbled_deepslate"})
_COAL_ORES = frozenset({"coal_ore", "deepslate_coal_ore"})
_IRON_ORES = frozenset({"iron_ore", "deepslate_iron_ore"})
_DIAMOND_ORES = frozenset({"diamond_ore", "deepslate_diamond_ore"})
MINING_DROPS = ("coal", "raw_iron", "diamond")
NIGHT_FALLBACK_COBBLE_CAP = 64
_WOOD_COBBLE_CAP = 16
_SOFT_BUDGET_PROBE_INTERVAL_S = 30.0
_COVER = _SOFT_DIG_BLOCKS | _HARD_DIG_BLOCKS | _DIAMOND_ORES | {
    "bedrock", "crafting_table", *_FOOD_STATIONS, *_IRON_STATIONS,
}


def _shelter_leases(state, info):
    if not info or not (stations := info.get("work_stations")):
        return
    book = lease_book_for(state)
    for kind in (*_FOOD_STATIONS, "blast_furnace"):
        if (pos := stations.get(kind)) is not None:
            if info.get("kind") == MINE_SHELTER and eye_to_block_dist(state.st, pos) > STATION_EYE_REACH:
                continue
            lease = book.get_lease(pos, dimension=info["dim"])
            if lease and lease.station_kind == kind and lease.consumer in ("gather_food", "smelt_shelter_iron"):
                yield lease


def next_shelter_lease_check(state, info, *, after):
    return min((lease.ready_at for lease in _shelter_leases(state, info) if lease.ready_at > after),
               default=float("inf"))


def _ready_leases(state, info, consumer, *, now=None):
    now = monotonic() if now is None else now
    return (lease for lease in _shelter_leases(state, info) if lease.consumer == consumer and lease.ready_at <= now)


def _idle_shelter_furnace(state, book, pos, dim):
    return (
        book.get_lease(pos, dimension=dim) is None
        and not voxel_cache_for(state).is_unreachable(_SHELTER_FURNACE_LOAD_KEY, pos, dimension=dim)
    )


def _can_load(state, info, kinds, *, can_place):
    stations = info.get("work_stations", {})
    book = lease_book_for(state)
    return (
        any((pos := stations.get(kind)) is not None and _idle_shelter_furnace(state, book, pos, info["dim"])
            and (info.get("kind") != MINE_SHELTER or eye_to_block_dist(state.st, pos) <= STATION_EYE_REACH)
            for kind in kinds)
        or (can_place and any(kind not in stations and state.count(kind) for kind in kinds)
            and best_fuel_for(state, 1, allow_lava_bucket=False) is not None)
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


def shelter_mining_allowed(state, st, info):
    return info.get("kind") not in ("surface_box", "spawn_shelter") and safe_for_shelter_work(state, st)


def shelter_descent_ready(state, st, info):
    from ..loop.starter_skills import total_cobble

    if not (st.get("on_ground") is True and shelter_static_allowed(state, st, info)
            and shelter_mining_allowed(state, st, info) and hostile_clear(st, 12.0)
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
    return (_can_place_station(info, can_excavate=shelter_mining_allowed(state, st, info))
            and can_afford_gear(state, "furnace", assume_no_table=True))


def _gear_candidates(state, *, has_table, first_iron=False, armor_earned=False):
    from ..loop.starter_skills import can_afford_gear
    from .iron_gear import IRON_ARMOR_REINFORCEMENT, _can_craft

    pick = best_pickaxe(state)
    if state.count("iron_ingot"):
        for item in _IRON_GEAR:
            if armor_earned and item in IRON_ARMOR_REINFORCEMENT:
                continue  # These pieces use the ordered reinforcement step and its spare-pick budget.
            if item == "iron_pickaxe":
                count = iron_pick_count(state)
                if count == 1 and can_afford_gear(state, item, assume_no_table=not has_table):
                    yield "craft_gear", {"item": item}
                if count:
                    continue
            elif state.count(item):
                continue
            if item == "iron_sword" and (state.count("diamond_sword") or state.count("netherite_sword")):
                continue
            if _can_craft(item, state, None if has_table else {}):
                if first_iron and item != "iron_pickaxe" and not (item == "shield" and state.hp < 12):
                    card_hit("C-372", "封口内优先留铁锭合成首镐")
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


def shelter_work_candidates(
    state, info, *, now=None, extra_work=(), protection_work=(), first_iron=False, defer_food=False,
    armor_earned=False,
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
    can_place = _can_place_station(info, can_excavate=can_mine)
    has_table = "crafting_table" in info.get("work_stations", {})
    table_work_possible = (has_table or can_place) and not info.get("craft_worksite_blocked")
    if not first_iron:
        for name, args in protection_work:
            if table_work_possible or state.count(args["item"]):
                yield name, args
    if can_mine and not local_leases and not shelter_mining_safety_pause(state, info):
        for name, args in extra_work:
            if name != "mine_diamond" or not (shelter_mining_spent(info) or shelter_descent_ready(state, st, info)):
                yield name, args
    if table_work_possible:
        yield from _gear_candidates(state, has_table=has_table, first_iron=first_iron, armor_earned=armor_earned)
    food, iron = _smelt_inputs(state)
    if food and not food_due and defer_food:
        card_hit("C-372", "封口内血食达标，不主动投炉烹食")
        food = False
    if food and not food_due and _can_load(state, info, _FOOD_STATIONS, can_place=can_place):
        yield "gather_food", cook
    if iron and not iron_due and _can_load(state, info, _IRON_STATIONS, can_place=can_place):
        yield SmeltShelterIron.name, {}
    if table_work_possible and _could_craft_furnace(state, info, food, iron, has_table=has_table):
        yield "craft_gear", {"item": "furnace"}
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


def _neighbors(cell):
    x, y, z = cell
    return ((x - 1, y, z), (x + 1, y, z), (x, y - 1, z), (x, y + 1, z), (x, y, z - 1), (x, y, z + 1))


def _below(cell):
    x, y, z = cell
    return x, y - 1, z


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
    if info.get("kind") == "spawn_shelter":
        from .spawn_shelter import spawn_shelter_seals_intact

        return spawn_shelter_seals_intact(ex, info)
    seals = _seal_cells(info)
    surface_box = info.get("kind") == "surface_box"
    blocks = shelter_blocks(ex.client, seals, dimension=info["dim"], force=True,
                            needs_state=needs_dry_state, solid_only=set(seals) if surface_box else (),
                            reason="work-seals")
    solid = _box_solid if surface_box else _is_solid_stable
    return all(solid(blocks.get(p)) for p in seals)


def shelter_surroundings_clear(ex, state, info):
    if not shelter_seals_intact(ex, state, info):
        return False
    # /status may report a closer zombie even when a creeper is within blast range.
    try:
        return ex.client.get_entities(radius=_WORK_CREEPER_RADIUS, types=["creeper"]).get("entities") == []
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
    if should_open_shelter(state, st) or not is_night_shelter_window(st):
        if shelter_hazard(state, st):
            raise Replan("避难所出现需立即撤离的险情")
        raise Replan("避难所已到黎明出洞时段")
    if info.get("kind") == MINE_SHELTER:
        if (mining_site is not None or excavating or not deep_sealed_mine(state, st)
                or not mine_work_safe(state, st, info) or not check_mine_seals(ex, state, info)):
            raise Replan("深层矿道的就地工位或封口未通过复核")
        return st, info
    if mining_site is None:
        if not shelter_static_allowed(state, st, info):
            raise Replan("避难所不适合继续就地作业：状态不安全")
        if excavating and not shelter_mining_allowed(state, st, info):
            raise Replan("避难所不适合继续开挖工位")
        if not shelter_surroundings_clear(ex, state, info):
            raise Replan("未确认封口完好及八格内无苦力怕，暂停室内作业")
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
        reserved.update((x, y + dy, z) for x, y, z in info["mine_cells"] for dy in (0, 1, 2))
    reserved.update((x, y + dy, z) for x, y, z in info.get("exit_cells", ()) for dy in (-1, 0, 1, 2))
    reserved.update(info.get("work_stations", {}).values())
    return air, reserved


def _can_place_station(info, *, can_excavate, stance=None):
    if info.get("kind") in ("surface_box", "spawn_shelter"):
        return False
    if can_excavate:
        return True
    air, reserved = _room(info)
    if stance is None:
        stance = block_cell(info["pos"])
    return any(not is_protected_cell(p) for p in _station_slots(stance, reserved) & air)


def _known_mine_furnaces(state, st, info):
    return {
        cell for cell in local_iron_furnaces(state, st)
        if cell not in info["exit_plan"]["seal_cells"] and cell not in info["breach_plugs"]
        and any(p in info["work_air"] for p in _neighbors(cell))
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
        faces = {cell for interior in air for cell in _neighbors(interior)} - air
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
    for cell in cells:
        kind = bare(blocks.get(cell, {}).get("name"))
        if (kind in kinds and (kind not in stations or cell == recorded.get(kind))
                and terrain.reachable(st, cell, reach=STATION_EYE_REACH)):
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
    return set(frontier).union(neighbor for cell in frontier for neighbor in _neighbors(cell))


def _mining_frontier(ex, state, st, info, *, reason):
    air, reserved = _room(info)
    cells = {p for cell in air for p in _neighbors(cell)}
    frontier = _face_candidates(state, st, info, cells, air, reserved)
    terrain = _WorkTerrain(ex, st, info["dim"], _face_observation_cells(frontier),
                           sight_targets=frontier, reason=reason)
    return frontier, terrain, air


def _covered_face(st, frontier, terrain, air, *, materials, has_pick, probe=False, allow_hand_stone=False):
    if probe:
        # On the point fallback, only matching blocks need their neighbors checked.
        observed = terrain.batch(frontier)
        frontier = (cell for cell in frontier if bare(observed.get(cell, {}).get("name")) in materials)
    for cell in frontier:
        neighbors = _neighbors(cell)
        blocks = terrain.batch((cell, *neighbors))
        block = blocks.get(cell, {})
        name = bare(block.get("name"))
        if name not in materials or not _is_solid_stable(block):
            continue
        ok, needs_pick = _can_dig_cell(block, has_pick=has_pick)
        if allow_hand_stone and not has_pick and name == "stone":
            ok, needs_pick = block.get("diggable") is not False, False
        elif name in _DIAMOND_ORES:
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


def _open_pickless_table_slot(ex, state, st, info, terrain, frontier, upper, air):
    """Open at most one covered side cell without spending a pickaxe use."""
    walls = upper | {_below(p) for p in upper}
    blocks = terrain.batch(walls)

    # Reuse an eye-level slot if a previous dig succeeded but placement did not.
    for cell in sorted(upper & air):
        if (not is_protected_cell(cell) and bare(blocks.get(cell, {}).get("name")) in AIR
                and _is_solid_stable(blocks.get(_below(cell)))
                and terrain.reachable(st, cell, reach=STATION_EYE_REACH)):
            card_hit("C-301", "失镐时复用已开出的齐眼工作台位")
            return cell

    # _covered_face also checks that the block directly below an eye-level slot is solid.
    soft = [p for p in frontier if p in upper and bare(blocks.get(p, {}).get("name")) in _SOFT_DIG_BLOCKS]
    target = _covered_face(st, soft, terrain, air, materials=_SOFT_DIG_BLOCKS, has_pick=False)
    if target is not None:
        card_hit("C-301", "失镐时清理有承重的齐眼软土壁放工作台")
    elif (not info.get("work_stations")
            and all(bare(blocks.get(p, {}).get("name")) == "stone" for p in walls)
            and night_pickaxe_target(state, assume_no_table=False) is not None):
        target = _covered_face(st, [p for p in frontier if p in walls], terrain, air,
                               materials={"stone"}, has_pick=False, allow_hand_stone=True)
        if target is not None:
            card_hit("C-301", "失镐时徒手清出一格封闭石壁放工作台补镐")
    if target is None:
        return None
    cell, _, _ = target
    require_shelter_worksite(ex, state, excavating=True)
    yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=False)
    return cell


def _station_slots(stance, reserved):
    return {p for p in _neighbors(stance) if p[1] == stance[1] and p not in reserved}


def _local_station(ex, state, kinds, *, idle_furnace=False, allow_place=True):
    from .recipes import craft_table_cooling

    st, info = require_shelter_worksite(ex, state)
    air, reserved = _room(info)
    mine = info.get("kind") == MINE_SHELTER
    stance = block_cell(st["pos"] if mine else info["pos"])
    book = lease_book_for(state)
    stations = info.get("work_stations", {})
    table = stations.get("crafting_table")
    if "crafting_table" in kinds and table is not None and craft_table_cooling(state, table):
        card_hit("C-307", "避难所制装不再复用超时工作台")
        stations = {kind: pos for kind, pos in stations.items() if kind != "crafting_table"}

    item = None if not allow_place or info.get("kind") == "surface_box" else next(
        (kind for kind in kinds if state.count(kind) and kind not in stations), None)
    slots = _station_slots(stance, reserved) if item is not None else set()
    open_slots = slots & air
    pick = best_pickaxe(state) if slots else None
    upper = set()
    if item == "crafting_table" and not open_slots and pick is None:
        # Exclude the entire column if either height belongs to the seal or exit.
        upper = {(x, y + 1, z) for x, y, z in slots if (x, y + 1, z) not in reserved}
    frontier = _face_candidates(state, st, info, slots | upper, air, reserved) if slots else []
    station_cells = {cell for kind in kinds if (cell := stations.get(kind)) is not None}
    slot_cells = open_slots | upper
    sight_targets = station_cells | slot_cells | set(frontier)
    exact = station_cells | slot_cells | {_below(p) for p in slot_cells} | _face_observation_cells(frontier)
    terrain = _WorkTerrain(ex, st, info["dim"], exact, sight_targets=sight_targets, reason="work-station-search")

    for kind in kinds:
        cell = stations.get(kind)
        if (cell is not None and bare(terrain.block(cell).get("name")) == kind
                and terrain.reachable(st, cell, reach=STATION_EYE_REACH)
                and (not idle_furnace or _idle_shelter_furnace(state, book, cell, info["dim"]))):
            return kind, cell
    can_excavate = not mine and shelter_mining_allowed(state, st, info)
    if item is None or not _can_place_station(info, can_excavate=can_excavate, stance=stance):
        return None
    cell = next((p for p in sorted(open_slots) if not is_protected_cell(p) and _station_space(st, p, terrain)), None)
    if cell is None and not can_excavate:
        return None
    if cell is None and upper:
        cell = yield from _open_pickless_table_slot(ex, state, st, info, terrain, frontier, upper, air)
        if cell is not None:
            st, info = require_shelter_worksite(ex, state, excavating=True)
    if cell is None:
        target = _covered_face(st, [p for p in frontier if p in slots], terrain, air,
                               materials=_SOFT_DIG_BLOCKS | _STONE, has_pick=bool(pick))
        if target is None:
            return None
        cell, needs_pick, _ = target
        if needs_pick:
            yield rec("equip", ex.equip(pick, "hand", stop_on=("hurt", "death")), item=pick)
        st, info = require_shelter_worksite(ex, state, excavating=True)
        if not _work_reachable(ex, st, info, cell, reason="work-station-dig-recheck"):
            raise Replan("洞内工作站位已经变化")
        yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=needs_pick)
    st, info = require_shelter_worksite(ex, state)
    terrain = _WorkTerrain(ex, st, info["dim"], (cell, _below(cell)), sight_targets=(cell,),
                           reason="work-slot-recheck")
    if not _station_space(st, cell, terrain):
        raise Replan("室内工位已不满足净空、承重或触达条件")
    receipt = ex.place(item, pos=list(cell), stop_on=("hurt", "death"))
    voxel_cache_for(state).invalidate(cell, dimension=info["dim"])
    yield rec("place", receipt, item=item, pos=list(cell))
    if receipt.get("interrupted_by"):
        raise Replan("室内工位未确认放置成功")
    terrain = _WorkTerrain(ex, st, info["dim"], (cell,), needs_state=None, reason="work-station-readback")
    if bare(terrain.block(cell).get("name")) != item:
        raise Replan("室内工位未确认放置成功")
    record_placed_station(state, item, cell, dimension=info["dim"])
    state.set_sealed_shelter({**info, "work_stations": {**stations, item: cell},
                              "work_air": tuple(p for p in info.get("work_air", ()) if p != cell)})
    return item, cell


def _station_space(st, cell, terrain):
    return (
        not overlaps_player_aabb(feet_pos(st), cell)
        and bare(terrain.block(cell).get("name")) in AIR
        and _is_solid_stable(terrain.block(_below(cell)))
        and terrain.reachable(st, cell, reach=STATION_EYE_REACH)
    )


def shelter_crafting_table(ex, state):
    from ..loop.starter_skills import _prepare_recipe_planks
    from .recipes import craft_recipe

    station = yield from _local_station(ex, state, ("crafting_table",))
    if station is None and not state.count("crafting_table"):
        st, info = require_shelter_worksite(ex, state)
        if not _can_place_station(info, can_excavate=shelter_mining_allowed(state, st, info)):
            raise EnvBlocked("避难所没有安全工作台位", missing_predicate="covered_station:crafting_table",
                             searched_volume="避难站位四侧", wake_on="cell_or_inventory_changed")
        yield from _prepare_recipe_planks(ex, state, 4, "crafting_table")
        yield from craft_recipe(ex, state, "crafting_table")
        station = yield from _local_station(ex, state, ("crafting_table",))
    if station is None:
        raise EnvBlocked("避难所没有安全工作台位", missing_predicate="covered_station:crafting_table",
                         searched_volume="避难站位四侧", wake_on="cell_or_inventory_changed")
    return list(station[1])


def smelt_in_shelter(ex, state, *, input_item, output_item, kinds, consumer):
    state.refresh_inventory(ex.client)
    st, info = require_shelter_worksite(ex, state)
    for lease in _ready_leases(state, info, consumer):
        def check_station():
            _require_shelter_station(ex, state, lease.station_kind, lease.pos)

        if (yield from collect_leased(ex, state, lease, check_safety=check_station)) > 0:
            card_hit("C-243", f"封口内取成品 {lease.expected_output}")
            return False
        raise Replan("避难所熔炉暂未确认有可取成品")
    if (info.get("kind") == MINE_SHELTER
            and _known_mine_furnaces(state, st, info).difference(info.get("work_stations", {}).values())):
        observe_shelter_stations(ex, state, st, info, kinds)
    return (yield from load_in_shelter(
        ex, state, input_item=input_item, output_item=output_item, kinds=kinds, consumer=consumer,
    ))


def shelter_food_ready(state, st, info):
    return (
        next(_ready_leases(state, info, "gather_food"), None) is not None
        or (_smelt_inputs(state)[0] and _can_load(
            state, info, _FOOD_STATIONS,
            can_place=_can_place_station(info, can_excavate=shelter_mining_allowed(state, st, info)),
        ))
    )


def load_in_shelter(ex, state, *, input_item, output_item, kinds, consumer):
    count = min(6, state.count(input_item))
    if count <= 0:
        raise Replan("避难所无可收取成品或缺少冶炼原料")
    carried = next(((n, fuel) for n in range(count, 0, -1)
                    if (fuel := best_fuel_for(state, n, allow_lava_bucket=False)) is not None), None)
    station = yield from _local_station(ex, state, kinds, idle_furnace=True, allow_place=carried is not None)
    if station is None:
        raise EnvBlocked("避难所没有安全熔炉位", missing_predicate="covered_station:furnace",
                         searched_volume="避难站位四侧", wake_on="cell_or_inventory_changed")
    kind, pos = station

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


def _require_shelter_station(ex, state, kind, pos):
    st, info = require_shelter_worksite(ex, state)
    terrain = _WorkTerrain(ex, st, info["dim"], (pos,), sight_targets=(pos,),
                           needs_state=None, reason="work-station-lease")
    block = terrain.block(pos)
    if (info.get("work_stations", {}).get(kind) != pos or bare(block.get("name")) != kind
            or not terrain.reachable(st, pos, reach=STATION_EYE_REACH)):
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
    def blocked(cls, state):
        st = state.snapshot()
        info = shelter_at_stance(state, st)
        if not info or not (
            (deep_sealed_mine(state, st) and mine_work_safe(state, st, info))
            if info.get("kind") == MINE_SHELTER else shelter_static_allowed(state, st, info)
        ):
            return "仅在安全的封闭避难所内冶炼"
        if next(_ready_leases(state, info, cls.name), None):
            return ""
        mine = info.get("kind") == MINE_SHELTER
        can_place = _can_place_station(
            info, can_excavate=not mine and shelter_mining_allowed(state, st, info),
            stance=block_cell(st["pos"]) if mine else None,
        )
        if state.count("raw_iron") and (_can_load(state, info, _IRON_STATIONS, can_place=can_place)
                                        or (mine and _known_mine_furnaces(state, st, info))):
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
