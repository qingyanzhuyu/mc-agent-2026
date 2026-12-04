"""Local Nether gold supply: exposed ore, a nearby furnace, and protective boots."""
from __future__ import annotations

import math
import os
import time
from collections.abc import Generator
from itertools import pairwise

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from .base import failure, rec
from .combat_control import entity_dead
from .field import (
    DropNotCollected, LocalMoveMiss, _cell, _drop_name, _grounded, _is_safe_support, _observed_block,
    _stance_cells, _standable_cell, _support_snapshot, approach_move_limit, collect_drops, equip_item, mine_block_batch,
    move_local, place_block, scan_blocks, scan_entities,
)
from .furnace import inspect_furnace
from .furnace_lease import best_fuel_for, collect_leased, lease_book_for, load_and_lease
from .items import AIR, PICKAXE_ORDER, SkillTerrain, bare
from .mining import sort_ore_candidates
from .nether_site import _center
from .observations import refresh_inventory
from .ore_ledger import _dry_edge
from .recipes import _table_position, craft_recipe, crafting_table_unavailable
from .shelter_repair import local_failure
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, can_reach_block, voxel_line_cells
from .windows import window_section
from .workstations import reclaim_field_station

GOLD_ARMOR = (("golden_helmet", "head"), ("golden_chestplate", "torso"),
              ("golden_leggings", "legs"), ("golden_boots", "feet"))
GOLD_ORE = "nether_gold_ore"
GOLD_PER_BOOTS = 4
NUGGETS_PER_INGOT = 9
BARTER_LIMIT = 8
_RADIUS = 24
_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DANGEROUS_NEIGHBORS = frozenset({"lava", "flowing_lava", "fire", "soul_fire", "magma_block"})
_NEUTRAL = frozenset({"enderman", "zombified_piglin"})
_GOLD_NAMES = frozenset(item for item, _ in GOLD_ARMOR)


def in_nether(st):
    return bare((st or {}).get("dimension")) in {"the_nether", "nether"}


def wearing_gold_armor(state):
    armor = state.inventory.get("armor") or {}
    return isinstance(armor, dict) and any(
        bare((armor.get(slot) or {}).get("name")) in _GOLD_NAMES
        for slot in ("head", "torso", "chest", "legs", "feet")
    )


def ensure_gold_armor(ex: Executor, state: State, *, optional: bool = False) -> Generator[dict, None, bool]:
    """Wear a carried piece unless already protected by gold armor."""
    state.refresh_inventory(ex.client)
    if wearing_gold_armor(state):
        return True
    for piece, slot in GOLD_ARMOR:
        if not state.count(piece):
            continue
        scope, epoch = state.world_scope(), ex._preempt_epoch
        try:
            yield from equip_item(ex, state, piece, slot)
        except (ApiError, Replan) as exc:
            if (not optional or state.world_scope() != scope or ex._preempt_epoch != epoch
                    or not local_failure(exc, {"missing_item", "equip_failed", "replan"})):
                raise
            yield rec("equip", item=piece, slot=slot, error_code=failure(exc)[0])
            return False
        if optional:
            card_hit("C-592", "跨门前顺手穿戴已有金甲")
        return True
    return False


def gold_pick(state):
    for item in PICKAXE_ORDER:
        for row in state.inventory.get("items") or ():
            if bare(row.get("name")) != item or row.get("count", 0) < 1:
                continue
            durability = row.get("durability")
            if isinstance(durability, (tuple, list)) and durability and durability[0] <= 0:
                continue
            if any(bare(e.get("name")) == "silk_touch" for e in row.get("enchantments") or ()):
                continue
            return item
    return None


def nether_work_guard(ex, state):
    """Hold life/world identity and the damage baseline across observation-only waits."""
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hp, hurt_at = state.hp, state.last_hurt_at

    def check():
        st = state.refresh_status(ex.client, max_age_s=0)
        if not in_nether(st) or state.world_scope() != scope or not state.ready or st.get("alive") is False:
            raise Replan("已离开下界或角色未就绪，停止金料作业")
        if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
            raise Replan("下界金料作业被安全层抢占")
        if state.hp < 14 or state.hp < hp or state.last_hurt_at > hurt_at:
            raise Replan("血量不足或受伤，停止下界金料作业")
        if not _grounded(ex, st):
            raise Replan("下界金料作业未确认干燥承重站位")
        return st

    return check


def level_lane_clear(ex, st, dest):
    """Prove a floor-backed corridor with at most one reversible cardinal step."""
    start = st["pos"]
    sy, dy = _cell(start)[1], _cell(dest)[1]
    if abs(sy - dy) > 1 or math.dist(start, dest) > _RADIUS:
        return False
    ray = voxel_line_cells(start, (dest[0], start[1], dest[2]))
    cells = set(ray)
    for (x, y, z), (nx, _, nz) in pairwise(ray):
        if x != nx and z != nz:
            cells.update(((nx, y, z), (x, y, nz)))
    levels = (sy,) if sy == dy else (sy, dy)
    names = _support_snapshot(
        ex, (c for x, _, z in cells for y in levels
             for c in _stance_cells((x, y, z))), dimension=st.get("dimension"),
    )
    if sy == dy:
        return all(_standable_cell(ex, cell, names=names) for cell in cells)

    y = sy
    if not _standable_cell(ex, ray[0], names=names):
        return False
    for (x, _, z), (nx, _, nz) in pairwise(ray):
        diagonal = x != nx and z != nz
        if diagonal and not (_standable_cell(ex, (nx, y, z), names=names)
                             and _standable_cell(ex, (x, y, nz), names=names)):
            return False
        if _standable_cell(ex, (nx, y, nz), names=names):
            continue
        step = (nx, dy, nz)
        if (y == dy or diagonal or not _standable_cell(ex, step, names=names)
                or _dry_edge(ex, _center((x, y, z)), _center(step), {}, single_step=True) is None):
            return False
        y = dy
    if y != dy:
        return False
    card_hit("C-1354", "下界通道通过一格台阶的实底、净空与防液体复核")
    return True


def _check_work(check, *, mining=False):
    st = check()
    hostile = st.get("nearest_hostile") or {}
    name, dist = bare(hostile.get("name")), hostile.get("dist")
    if name and name not in _NEUTRAL and (dist is None or dist < (8 if mining or name != "piglin" else 3.5)):
        raise Replan(f"{name} 逼近，停止下界金料作业")
    return st


def _ore_safe(ex, ore, st):
    x, y, z = ore
    sx, sy, sz = _cell(st["pos"])
    if (x, z) == (sx, sz) or not sy <= y <= sy + 1:
        return False
    below = (x, y - 1, z)
    neighbors = ((x, y + 1, z), *((x + dx, y, z + dz) for dx, dz in _CARDINALS))
    footing = (x, y - 2, z)
    terrain = SkillTerrain(ex, (below, footing, *neighbors))
    # A head-height ore can drop through one clear foot cell, but not into an open shaft.
    floor = terrain.geometry_name(below)
    if floor in AIR and y == sy + 1:
        floor = terrain.geometry_name(footing)
    return _is_safe_support(floor) and all(
        (name := terrain.geometry_name(cell)) and name not in _DANGEROUS_NEIGHBORS for cell in neighbors
    )


def _mine_nuggets(ex, state, needed, check):
    scan = scan_blocks(ex, state, GOLD_ORE, radius=_RADIUS, limit=32, verify=False)
    if not scan["ready"]:
        raise Replan("加载中，暂不能扫描下界金矿")
    goal = state.count("gold_nugget") + needed
    for row in sort_ore_candidates(state.pos, scan["blocks"]):
        st = _check_work(check, mining=True)
        ore = _cell(row["pos"])
        if not _ore_safe(ex, ore, st):
            continue
        pick = gold_pick(state)
        if pick is None:
            break
        if not can_reach_block(ex, st, ore, reach=DIG_EYE_REACH):
            x, _, z = ore
            stands = [(x + dx + 0.5, _cell(st["pos"])[1], z + dz + 0.5) for dx, dz in _CARDINALS]
            for dest in sorted(stands, key=lambda p: math.dist(st["pos"], p)):
                if (can_reach_block(ex, {**st, "pos": dest}, ore, reach=DIG_EYE_REACH)
                        and level_lane_clear(ex, st, dest)):
                    break
            else:
                continue
            move_limit = int(approach_move_limit(_RADIUS))

            def check_start(start):
                _check_work(check, mining=True)
                if os.getenv("MCAGENT_CARD_HITS") and _RADIUS < math.dist(start["pos"], dest) <= move_limit:
                    card_hit("C-939", "共用裕度放行原半径外的下界采金站位")

            try:
                yield from move_local(ex, state, dest, rng=0, max_distance=move_limit, retries=0,
                                      stop_on=("hurt", "death"), check_start=check_start)
            except LocalMoveMiss:
                continue
            st = _check_work(check, mining=True)
            if not _ore_safe(ex, ore, st) or not can_reach_block(ex, st, ore, reach=DIG_EYE_REACH):
                continue
        # Mining gold can anger even a piglin that accepts the player's armor.
        scan = scan_entities(ex, state, "piglin", radius=20)
        if not scan["ready"]:
            raise Replan("未就绪，停止采下界金矿")
        if any(not entity_dead(e) and math.dist(e["pos"], ore) <= 16 for e in scan["entities"]):
            continue
        card_hit("C-608", "挖掘干燥且有承重的暴露下界金矿补金粒")
        try:
            yield from mine_block_batch(ex, state, (ore,), block_types=GOLD_ORE, drop="gold_nugget", tool=pick)
        except DropNotCollected:
            st = _check_work(check, mining=True)
            drops = scan_entities(ex, state, "item", radius=6)
            if not drops["ready"]:
                raise Replan("未就绪，停止捡金粒")
            observed = [e for e in drops["entities"] if _drop_name(e) == "gold_nugget"
                        and level_lane_clear(ex, st, e["pos"])]
            yield from collect_drops(ex, state, "gold_nugget", radius=6, observed=observed)
        if state.count("gold_nugget") >= goal:
            return


def _smelt_gold(ex, state, needed, check):
    st = _check_work(check)
    scan = scan_blocks(ex, state, "furnace", radius=5, limit=4)
    if not scan["ready"]:
        raise Replan("加载中，暂不能扫描熔炉")
    book = lease_book_for(state)
    for block in scan["blocks"]:
        pos = block["pos"]
        if not can_reach_block(ex, st, pos, reach=STATION_EYE_REACH):
            continue
        lease = book.get_lease(pos, dimension=st["dimension"])
        if lease is not None and lease.consumer != "nether_gold":
            continue
        if lease is None:
            count = min(needed, state.count("raw_gold"))
            if not count or not (fuel := best_fuel_for(state, count, allow_lava_bucket=False)):
                continue
            _check_work(check)
            view = yield from inspect_furnace(ex, {"pos": pos})
            if any(window_section(view, slot) for slot in ("input", "fuel", "output")):
                continue
            card_hit("C-608", "用近场空闲熔炉冶炼随身粗金")
            lease = yield from load_and_lease(ex, state, pos, input_item="raw_gold", count=count,
                                             fuel_item=fuel[0], fuel_count=fuel[1], consumer="nether_gold",
                                             view=view, check_safety=lambda: _check_work(check))
        deadline = lease.ready_at + 4.0
        while True:
            _check_work(check)
            now = time.monotonic()
            if now >= lease.ready_at:
                if (yield from collect_leased(ex, state, lease, check_safety=lambda: _check_work(check))):
                    return
                if now >= deadline:
                    return
            time.sleep(1.0)
            yield rec("wait_nether_gold", pos=pos)


def _gold_table(ex, state, check):
    st = _check_work(check)
    try:
        return (yield from _table_position(ex, state, local_only=True)), False
    except EnvBlocked:
        if not state.count("crafting_table"):
            return None, False
    x, y, z = _cell(st["pos"])
    offsets = _CARDINALS
    hostile = st.get("nearest_hostile") or {}
    if bare(hostile.get("name")) == "piglin":
        scan = scan_entities(ex, state, "piglin", radius=8)
        if not scan["ready"]:
            raise Replan("加载中，暂不能选下界工作台站位")
        target = next((e for e in scan["entities"] if e["id"] == hostile.get("id")), None)
        if target is not None:
            px, _, pz = target["pos"]
            # A nearby piglin prevents station recovery. Don't leave the table
            # between the player and the piglin when they still need to trade.
            offsets = sorted(offsets, key=lambda d: d[0] * (px - x - 0.5) + d[1] * (pz - z - 0.5))
    for dx, dz in offsets:
        pos = (x + dx, y, z + dz)
        if (_standable_cell(ex, pos) and bare(_observed_block(ex, pos).get("name")) in AIR
                and can_reach_block(ex, st, pos, reach=STATION_EYE_REACH)):
            if offsets is not _CARDINALS and (dx, dz) == offsets[0] and (dx, dz) != _CARDINALS[0]:
                card_hit("C-608", "便携工作台优先放在背离交易猪灵的一侧")
            yield from place_block(ex, state, "crafting_table", pos, check_status=lambda _: _check_work(check))
            return pos, True
    return None, False


def prepare_nether_gold(ex, state, *, check=None, wear=True):
    """Supply one lure ingot, or prepare a trade stash and protection."""
    check = check or nether_work_guard(ex, state)
    check()
    refresh_inventory(ex, state)
    armor = wear and not wearing_gold_armor(state) and not any(state.count(item) for item, _ in GOLD_ARMOR)
    ingots = state.count("gold_ingot")
    if not wear and ingots:
        if ingots >= GOLD_PER_BOOTS or state.count("gold_nugget") >= NUGGETS_PER_INGOT:
            card_hit("C-1354", "无甲诱饵已有金锭，跳过额外合金或制靴")
        return
    target = 1 + (GOLD_PER_BOOTS if armor else 0)
    available = ingots + state.count("gold_nugget") // NUGGETS_PER_INGOT
    # Work toward armor on a goldless entry, but don't mine just to enlarge an existing trade stash.
    if available < target and (not ingots or armor and available == GOLD_PER_BOOTS):
        st = check()
        if state.count("raw_gold") or any(lease.consumer == "nether_gold" for lease in
                                         lease_book_for(state).active_leases(dimension=st["dimension"])):
            yield from _smelt_gold(ex, state, target - available, check)
        missing = (target - state.count("gold_ingot")) * NUGGETS_PER_INGOT - state.count("gold_nugget")
        # Don't interrupt an already funded trade to mine near a piglin.
        threat = st.get("nearest_hostile") or {}
        if missing > 0 and gold_pick(state) and (bare(threat.get("name")) != "piglin" or (threat.get("dist") or 0) >= 8):
            yield from _mine_nuggets(ex, state, missing, check)

    ingots = state.count("gold_ingot")
    limit = BARTER_LIMIT + (GOLD_PER_BOOTS if armor else 0) if wear else target
    goal = min(limit, ingots + state.count("gold_nugget") // NUGGETS_PER_INGOT)
    pos, portable = None, False
    if goal > ingots or (armor and ingots >= GOLD_PER_BOOTS):
        pos, portable = yield from _gold_table(ex, state, check)
        if pos is None and not ingots:
            raise crafting_table_unavailable()
    if pos is not None and goal > ingots:
        card_hit("C-608", "在近场工作台把金粒合成交易金锭")
        if not wear:
            card_hit("C-1354", "无金甲诱饵只合成一锭，不为金靴补金")
        yield from craft_recipe(ex, state, "gold_ingot", goal_qty=goal, table_pos=pos,
                                check_request=lambda: _check_work(check), allow_slot_clear=False)
    if pos is not None and armor and state.count("gold_ingot") >= GOLD_PER_BOOTS:
        yield from craft_recipe(ex, state, "golden_boots", table_pos=pos,
                                check_request=lambda: _check_work(check), allow_slot_clear=False)
        card_hit("C-608", "用四锭优先合成下界防身金靴")
    if wear:
        check()
        yield from ensure_gold_armor(ex, state)
    if portable:
        check()
        yield from reclaim_field_station(ex, state, "crafting_table", pos, newly_placed=True, portable_table=True)
