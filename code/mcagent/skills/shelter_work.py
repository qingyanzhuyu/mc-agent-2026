"""Work against observed interior faces without walking or opening the shelter."""
from __future__ import annotations

from time import monotonic

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan, Safety
from .base import Skill, failure, rec
from .camp_plan import is_protected_cell, record_protected_cell
from .field import place_block
from .furnace_lease import best_fuel_for, collect_leased, lease_book_for, load_and_lease
from .items import AIR, STONE_OR_BETTER_PICKS, bare, best_pickaxe
from .night_shelter import (
    _HARD_DIG_BLOCKS, _SOFT_DIG_BLOCKS, _can_dig_cell, _is_solid_stable,
    is_night_shelter_window, safe_for_shelter_work, shelter_at_stance, shelter_hazard,
    shelter_work_blocker, should_open_shelter,
)
from .registry import register
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_FOOD_STATIONS = ("smoker", "furnace")
_IRON_STATIONS = ("blast_furnace", "furnace")
_IRON_PICKS = ("iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe")
_IRON_GEAR = ("iron_pickaxe", "shield", "iron_sword", "iron_chestplate", "iron_leggings", "iron_helmet", "iron_boots")
_STONE = frozenset({"stone", "cobblestone", "deepslate", "cobbled_deepslate"})
_COAL_ORES = frozenset({"coal_ore", "deepslate_coal_ore"})
_IRON_ORES = frozenset({"iron_ore", "deepslate_iron_ore"})
_DIAMOND_ORES = frozenset({"diamond_ore", "deepslate_diamond_ore"})
MINING_DROPS = ("coal", "raw_iron", "diamond")
NIGHT_FALLBACK_COBBLE_CAP = 64
_SOFT_BUDGET_PROBE_INTERVAL_S = 30.0
_COVER = _SOFT_DIG_BLOCKS | _HARD_DIG_BLOCKS | _DIAMOND_ORES | {
    "bedrock", "crafting_table", *_FOOD_STATIONS, *_IRON_STATIONS,
}


def _ready_leases(state, info, consumer):
    stations = info.get("work_stations", {})
    if stations:
        for lease in lease_book_for(state).ready_leases(dimension=info["dim"]):
            if lease.consumer == consumer and lease.pos == stations.get(lease.station_kind):
                yield lease


def _can_load(state, info, kinds):
    if best_fuel_for(state, 1, allow_lava_bucket=False) is None:
        return False
    stations = info.get("work_stations", {})
    book = lease_book_for(state)
    return any(
        book.get_lease(stations[kind], dimension=info["dim"]) is None if kind in stations else state.count(kind) > 0
        for kind in kinds
    )


def night_pickaxe_target(state, *, assume_no_table=True):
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


def shelter_work_candidates(state, info, *, now=None):
    """Inventory prerequisite and priority shared by the waiting skill and the planner."""
    from ..loop.starter_skills import can_afford_gear, total_cobble
    from .survival_food import has_ready_food_lease, raw_meat_count

    if not info.get("cap") or info.get("kind") == "surface_box":
        return
    pick = best_pickaxe(state)
    if state.count("iron_ingot"):
        for item in _IRON_GEAR:
            if state.count(item) or (item == "iron_pickaxe" and pick in _IRON_PICKS):
                continue
            if item == "iron_sword" and (state.count("diamond_sword") or state.count("netherite_sword")):
                continue
            yield "craft_iron_gear", {"item": item}
    needs_table = "crafting_table" not in info.get("work_stations", {})
    if (item := night_pickaxe_target(state, assume_no_table=needs_table)) is not None:
        yield "craft_gear", {"item": item}
    if (not any(state.count(s) for s in ("stone_sword", "iron_sword", "diamond_sword", "netherite_sword"))
            and can_afford_gear(state, "stone_sword", assume_no_table=needs_table)):
        yield "craft_gear", {"item": "stone_sword"}

    raw_food, raw_iron = raw_meat_count(state) or state.count("kelp"), state.count("raw_iron")
    if (raw_food and _can_load(state, info, _FOOD_STATIONS)) or has_ready_food_lease(state):
        yield "gather_food", {"cook": True, "hunt": False}
    if (raw_iron and _can_load(state, info, _IRON_STATIONS)) or next(_ready_leases(state, info, SmeltShelterIron.name), None):
        yield SmeltShelterIron.name, {}
    if ((raw_food or raw_iron) and "furnace" not in info.get("work_stations", {}) and not state.count("furnace")
            and best_fuel_for(state, 1, allow_lava_bucket=False) is not None
            and can_afford_gear(state, "furnace", assume_no_table=needs_table)):
        yield "craft_gear", {"item": "furnace"}
    entered_at = info.get("entered_at")
    if entered_at is not None and (monotonic() if now is None else now) - entered_at < 25.0:
        return
    if info.get("mining_exhausted") or shelter_mining_suspended(info) or shelter_mining_safety_pause(state, info):
        return
    cobble = total_cobble(state)
    if pick == "wooden_pickaxe" and cobble < 16:
        yield "mine_stone", {"count": 12}
    elif pick in STONE_OR_BETTER_PICKS:
        remaining = NIGHT_FALLBACK_COBBLE_CAP - cobble
        if remaining > 0:
            if remaining < 12:
                card_hit("C-242", "封口兜底采石仅补到圆石库存上限")
            yield "mine_stone", {"count": min(12, remaining)}
        elif info.get("covered_ore_pick") == pick:
            yield "mine_stone", {"count": 12}
        else:
            card_hit("C-242", "封口圆石已足且无可采矿石，跳过兜底采石")


def _neighbors(cell):
    x, y, z = cell
    return ((x - 1, y, z), (x + 1, y, z), (x, y - 1, z), (x, y + 1, z), (x, y, z - 1), (x, y, z + 1))


def _seal_cells(info):
    return info.get("exit_plan", {}).get("seal_cells") or (tuple(info["cap"]),)


def shelter_seals_intact(ex, state, info):
    seals = _seal_cells(info)
    blocks = voxel_cache_for(state).get_blocks_batch(ex.client, seals, dimension=info["dim"], force=True)
    return all(_is_solid_stable(blocks.get(p)) for p in seals)


def require_shelter_worksite(ex, state, *, mining_site=None):
    st = state.refresh_status(ex.client, max_age_s=0)
    info = shelter_at_stance(state, st)
    if not info or not info.get("cap") or info.get("kind") == "surface_box":
        raise Replan("未确认仍位于封口作业站位")
    if info.get("opening"):
        raise Replan("避难所已开始打开出口，停止室内作业")
    if mining_site is not None and _mining_site(state, info) != mining_site:
        raise Replan("已离开原封口采石站位")
    if should_open_shelter(state, st) or not is_night_shelter_window(st):
        if shelter_hazard(state, st):
            raise Replan("避难所出现需立即撤离的险情")
        raise Replan("避难所已到黎明出洞时段")
    blocker = shelter_work_blocker(state, st)
    if blocker and mining_site is None:
        raise Replan(f"避难所不适合继续就地作业：{blocker}")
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
    if mining_site is not None and shelter_mining_safety_pause(state, info):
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
    reserved.update((x, y + dy, z) for x, y, z in info.get("exit_cells", ()) for dy in (-1, 0, 1, 2))
    reserved.update(info.get("work_stations", {}).values())
    return air, reserved


def observe_shelter_table(ex, state, st, info):
    """Record only an existing table reachable from observed interior air."""
    air, _ = _room(info)
    stations = dict(info.get("work_stations", {}))
    recorded = stations.pop("crafting_table", None)
    faces = {cell for interior in air for cell in _neighbors(interior)} - air
    faces.difference_update(_seal_cells(info))
    blocks = voxel_cache_for(state).get_blocks_batch(ex.client, sorted(faces), dimension=info["dim"], force=True)
    for cell, block in blocks.items():
        if (bare(block.get("name")) == "crafting_table"
                and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH, cache=blocks)):
            stations["crafting_table"] = cell
            break
    if stations.get("crafting_table") != recorded:
        info = {**info, "work_stations": stations}
        state.set_sealed_shelter(info)
    return info


def _covered_face(ex, state, st, info, *, materials, has_pick, cells=None, probe=False, allow_hand_stone=False):
    air, reserved = _room(info)
    if cells is None:
        cells = {p for cell in air for p in _neighbors(cell)}
    x, y, z = block_cell(info["pos"])
    dim = info["dim"]
    memo, vc = memo_for(state), voxel_cache_for(state)

    def eligible_cells():
        for dist, cell in sorted((eye_to_block_dist(st, p), p) for p in cells - air - reserved):
            if dist > DIG_EYE_REACH:
                break
            if (y - 1 <= cell[1] <= y + 1 and (cell[0], cell[2]) != (x, z)
                    and not is_protected_cell(cell) and not memo.is_blocked(cell, dimension=dim)):
                yield cell

    if probe:
        # Only matching blocks need fresh neighbor and sightline checks.
        frontier = tuple(eligible_cells())
        observed = vc.get_blocks_batch(ex.client, frontier, dimension=dim, force=True)
        candidates = (cell for cell in frontier if bare(observed.get(cell, {}).get("name")) in materials)
    else:
        candidates = eligible_cells()
    for cell in candidates:
        neighbors = _neighbors(cell)
        blocks = vc.get_blocks_batch(ex.client, (cell, *neighbors), dimension=dim, force=True)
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
            if can_reach_block(ex, st, cell, reach=DIG_EYE_REACH, cache=blocks):
                return cell, needs_pick, name
    return None


def _dig_face(ex, state, info, cell, *, collect, needs_pick):
    if (reserve := info.get("exit_pick_uses")):
        held = state.refresh_inventory(ex.client).get("held") or {}
        durability = held.get("durability")
        held_pick = bare(held.get("name")).endswith("_pickaxe")
        if (needs_pick or held_pick) and (not isinstance(durability, (list, tuple))
                                          or not durability or durability[0] <= reserve):
            raise EnvBlocked("保留出洞用的镐耐久", missing_predicate="shelter_pick_durability",
                             searched_volume="手持镐", wake_on="cell_or_inventory_changed")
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


def refresh_shelter_mining_evidence(ex, state, st, info, *, now):
    """Check covered faces during the existing wait poll, without digging or unsealing."""
    from ..loop.starter_skills import total_cobble

    suspended = shelter_mining_suspended(info)
    if info.get("mining_exhausted") or (suspended and now < info["soft_budget_probe_at"]):
        return
    ore_only = total_cobble(state) >= NIGHT_FALLBACK_COBBLE_CAP
    if not suspended and not ore_only:
        return
    pick = best_pickaxe(state)
    if not pick or (ore_only and pick not in STONE_OR_BETTER_PICKS):
        return
    ores = _mining_ores(pick)
    target = _covered_face(ex, state, st, info, materials=ores if ore_only else ores | _STONE,
                           has_pick=True, probe=True)
    if suspended:
        if target is not None and shelter_seals_intact(ex, state, info):
            del info["soft_budget_probe_at"]
        else:
            info["soft_budget_probe_at"] = now + _SOFT_BUDGET_PROBE_INTERVAL_S
            target = None
    if ore_only:
        observed_pick = pick if target is not None else None
        previous = info.pop("covered_ore_pick", None)
        if observed_pick is not None:
            info["covered_ore_pick"] = observed_pick
        if not suspended and previous == observed_pick:
            return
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
        pick = best_pickaxe(state)
        if not pick:
            raise Replan("洞内采矿没有可用的镐")
        ore_only = total_cobble(state) >= NIGHT_FALLBACK_COBBLE_CAP
        ores = _mining_ores(pick)
        materials = ores if ore_only else ores | _STONE
        target = hard_face = _covered_face(ex, state, st, info, materials=materials, has_pick=True, probe=ore_only)
        if target is None and not ore_only:
            target = _covered_face(ex, state, st, info, materials=_SOFT_DIG_BLOCKS, has_pick=False)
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
            if not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
                raise Replan("洞内采矿站位已经变化")
        if ore_only:
            card_hit("C-242", "封口库存达上限，仅挖已核验可采矿石")
        result = yield from _dig_face(ex, state, info, cell, collect=needs_pick, needs_pick=needs_pick)
        if needs_pick:
            check_pick(state, result)
            dug_rock = True


def _open_pickless_table_slot(ex, state, st, info, slots, air, reserved):
    """Open at most one covered side cell without spending a pickaxe use."""
    # Exclude the entire column if either height belongs to the seal or exit.
    lower = {(x, y, z) for x, y, z in slots if (x, y + 1, z) not in reserved}
    upper = {(x, y + 1, z) for x, y, z in lower}
    walls = lower | upper
    if not walls:
        return None
    blocks = voxel_cache_for(state).get_blocks_batch(ex.client, walls, dimension=info["dim"], force=True)

    # Reuse an eye-level slot if a previous dig succeeded but placement did not.
    for cell in sorted(upper & air):
        x, y, z = cell
        if (not is_protected_cell(cell) and bare(blocks.get(cell, {}).get("name")) in AIR
                and _is_solid_stable(blocks.get((x, y - 1, z)))
                and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH, cache=blocks)):
            card_hit("C-301", "失镐时复用已开出的齐眼工作台位")
            return cell

    # _covered_face also checks that the block directly below an eye-level slot is solid.
    soft = {p for p in upper if bare(blocks.get(p, {}).get("name")) in _SOFT_DIG_BLOCKS}
    target = _covered_face(ex, state, st, info, materials=_SOFT_DIG_BLOCKS, has_pick=False, cells=soft)
    if target is not None:
        card_hit("C-301", "失镐时清理有承重的齐眼软土壁放工作台")
    elif (not info.get("work_stations")
            and all(bare(blocks.get(p, {}).get("name")) == "stone" for p in walls)
            and night_pickaxe_target(state, assume_no_table=False) is not None):
        target = _covered_face(ex, state, st, info, materials={"stone"}, has_pick=False,
                               cells=walls, allow_hand_stone=True)
        if target is not None:
            card_hit("C-301", "失镐时徒手清出一格封闭石壁放工作台补镐")
    if target is None:
        return None
    cell, _, _ = target
    yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=False)
    return cell


def _station_slots(stance, reserved):
    return {p for p in _neighbors(stance) if p[1] == stance[1] and p not in reserved}


def _local_station(ex, state, kinds, *, idle_furnace=False):
    st, info = require_shelter_worksite(ex, state)
    air, reserved = _room(info)
    stance = block_cell(info["pos"])
    book = lease_book_for(state)
    stations = info.get("work_stations", {})
    for kind in kinds:
        cell = stations.get(kind)
        if (cell is not None and bare(ex.client.get_block(list(cell)).get("name")) == kind
                and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH)
                and (not idle_furnace or book.get_lease(cell, dimension=info["dim"]) is None)):
            return kind, cell
    item = next((kind for kind in kinds if state.count(kind) and kind not in stations), None)
    if item is None:
        return None
    slots = _station_slots(stance, reserved)
    open_slots = slots & air
    cell = next((p for p in sorted(open_slots) if not is_protected_cell(p)
                 and bare(ex.client.get_block(list(p)).get("name")) in AIR
                 and can_reach_block(ex, st, p, reach=STATION_EYE_REACH)), None)
    if cell is None:
        pick = best_pickaxe(state)
        if item == "crafting_table" and not open_slots and pick is None:
            cell = yield from _open_pickless_table_slot(ex, state, st, info, slots, air, reserved)
            if cell is not None:
                _, info = require_shelter_worksite(ex, state)
    if cell is None:
        target = _covered_face(ex, state, st, info, materials=_SOFT_DIG_BLOCKS | _STONE, has_pick=bool(pick), cells=slots)
        if target is None:
            return None
        cell, needs_pick, _ = target
        if needs_pick:
            yield rec("equip", ex.equip(pick, "hand", stop_on=("hurt", "death")), item=pick)
            st, info = require_shelter_worksite(ex, state)
            if not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
                raise Replan("洞内工作站位已经变化")
        yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=needs_pick)
        _, info = require_shelter_worksite(ex, state)
    yield from place_block(ex, state, item, cell)
    state.set_sealed_shelter({**info, "work_stations": {**stations, item: cell},
                              "work_air": tuple(p for p in info.get("work_air", ()) if p != cell)})
    return item, cell


def shelter_crafting_table(ex, state):
    from ..loop.starter_skills import _prepare_recipe_planks
    from .recipes import craft_recipe

    station = yield from _local_station(ex, state, ("crafting_table",))
    if station is None and not state.count("crafting_table"):
        yield from _prepare_recipe_planks(ex, state, 4, "crafting_table")
        yield from craft_recipe(ex, state, "crafting_table")
        station = yield from _local_station(ex, state, ("crafting_table",))
    if station is None:
        raise EnvBlocked("避难所没有安全工作台位", missing_predicate="covered_station:crafting_table",
                         searched_volume="避难站位四侧", wake_on="cell_or_inventory_changed")
    return list(station[1])


def smelt_in_shelter(ex, state, *, input_item, output_item, kinds, consumer):
    st, info = require_shelter_worksite(ex, state)
    for lease in _ready_leases(state, info, consumer):
        if can_reach_block(ex, st, lease.pos, reach=STATION_EYE_REACH) and (
            yield from collect_leased(ex, state, lease)
        ) > 0:
            return False
    return (yield from load_in_shelter(
        ex, state, input_item=input_item, output_item=output_item, kinds=kinds, consumer=consumer,
    ))


def load_in_shelter(ex, state, *, input_item, output_item, kinds, consumer):
    for count in range(min(6, state.count(input_item)), 0, -1):
        if (fuel := best_fuel_for(state, count, allow_lava_bucket=False)) is not None:
            break
    else:
        raise Replan("避难所无可收取成品或缺少冶炼原料、燃料")
    station = yield from _local_station(ex, state, kinds, idle_furnace=True)
    if station is None:
        raise EnvBlocked("避难所没有安全熔炉位", missing_predicate="covered_station:furnace",
                         searched_volume="避难站位四侧", wake_on="cell_or_inventory_changed")
    kind, pos = station
    require_shelter_worksite(ex, state)
    yield from load_and_lease(ex, state, pos, station_kind=kind, input_item=input_item, count=count,
                              fuel_item=fuel[0], fuel_count=fuel[1], expected_output=output_item, consumer=consumer)
    return True


@register
class SmeltShelterIron(Skill):
    name = "smelt_shelter_iron"
    verified = "live"
    description = "在封闭避难所原地冶炼粗铁，不出洞找炉"
    goal = "acq:iron_ingot"

    @classmethod
    def blocked(cls, state):
        st = state.snapshot()
        info = shelter_at_stance(state, st)
        if (not info or not info.get("cap") or info.get("kind") == "surface_box"
                or not safe_for_shelter_work(state, st)):
            return "仅在安全的封闭避难所内冶炼"
        if next(_ready_leases(state, info, cls.name), None) or (state.count("raw_iron") and _can_load(state, info, _IRON_STATIONS)):
            return ""
        return "没有可就地冶炼的粗铁、燃料或空闲熔炉"

    def run(self, ex, state):
        self._loaded = yield from smelt_in_shelter(
            ex, state, input_item="raw_iron", output_item="iron_ingot", kinds=_IRON_STATIONS, consumer=self.name,
        )

    def verify_done(self, state, before_counts):
        return "" if self._loaded or state.count("iron_ingot") > before_counts.get("iron_ingot", 0) else "未确认装炉或取回铁锭"
