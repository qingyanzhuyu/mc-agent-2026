"""Acquire obsidian from observed deposits or cast it from lava on dry ground."""
from __future__ import annotations

import time
from itertools import chain, islice
from math import dist

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .camp_plan import empty_slot_count
from .combat_control import check_interrupted
from .declutter import drop_junk_in_place
from .field import _drop_name, equip_item, scan_blocks, scan_entities
from .gravel import GravelSweep, _ROLLS, dig_gravel, gravel_face, has_ignition_material, recycle_gravel
from .interaction import use_item_on
from .iron_lava import (
    build_lava_bank, lava_at_stance_edge, mine_lava_sources, observe_lava_source, plug_lava_flows,
    remember_lava_stance, return_to_mine_lava_stance, stationary_lava_footing, underground_lava_site,
    visit_lava_bank,
)
from .items import AIR, NAV_FAIL_CODES, PICKAXE_ORDER, bare
from .landmark_nav import (
    _ANCHOR_CLUSTER_HEIGHT, _ANCHOR_CLUSTER_RADIUS, _MAX_ANCHOR_CLUSTERS, _MAX_LEG, _ROUTE_COOLDOWN_S, SURFACE_LAVA_MIN_Y,
    LandmarkRouteBlocked, available_landmark_anchors, goto_known_landmark_or_biome, walk_to_landmark_anchor,
)
from .lava_expedition import bypass_memo_lava_edge, can_depart_for_memo_lava, expedition_cooling, visit_memo_lava
from .lava_mine_route import LavaTreadBlocked, walk_recorded_lava_route
from .lava_source_trace import trace_lava_source
from .lava_tunnel import LAVA_SCAN_RADIUS, LavaTunnel, LavaTunnelMiss, lava_tunnel_range, lava_underground, underground_lava_sources
from .mine_return import ensure_crafting_table_ready
from .mining_terrain import has_mining_view, mining_block, mining_name, section_mining_blocks
from .night_shelter import safe_for_night_work
from .nav import NavRouteBlocked
from .nether_site import (
    GRAVITY, OBSIDIAN, PORTAL, _above, _approach, _cell, _center, _dimension,
    _flag, _ground, _grounded_status, _near, _neighbors, _pos, _stable_block, _stance_clear, _standing, _walk,
    portal_igniter,
)
from .observations import observe_block
from .ore_ledger import verify_or_deplete_memo_ore
from .reach import settle_dry_landing
from .recipes import RECIPES, craft_recipe
from .ruined_portal import ruined_portal_site, visit_ruined_portal
from .sightline import DIG_EYE_REACH, block_center, can_see_block, eye_pos, eye_to_block_dist, ray_clear_to_point, voxel_line_cells
from .structure_loot import RUINED_PORTAL_LOOTED
from .surface_return import is_underground
from .terrain_scan import OCCLUDED
from .water_source import (
    WATER_SAME_LAYER_DROP, WATER_SEARCH_RADIUS, WATER_TYPES, cast_water_floor, cast_water_ledger, is_water_source,
    remember_scoop, remembered_water, scan_surface_water, surface_water_stands, verified_water_source,
)
from .windows import is_storage_window, take_container_item, window_amount, window_view
from .world_memo import is_lava_bucket_source, memo_for, nearest_water_source

_CONTAINERS = ("chest", "trapped_chest", "barrel")
_HAZARDS = frozenset({"fire", "soul_fire", "magma_block", "powder_snow", PORTAL})
_LAVA = frozenset({"lava", "flowing_lava"})
_WINDOW_UNREACHABLE = {
    "out_of_reach", "out_of_range", "path_not_found", "cannot_interact", "not_loaded", "no_window", "stalled",
}
_PICKS = PICKAXE_ORDER[:2]
_LAVA_RADIUS = 32
_LAVA_LIMIT = 48
_OBSIDIAN_RADIUS = 24
_MINE_OBSIDIAN_RADIUS = 64
_MEMO_OBSIDIAN_RADIUS = 192
_MEMO_OBSIDIAN_HEIGHT = 64
_SURFACE_OBSIDIAN_GRADE = 16
_LOCAL_OBSIDIAN_ROUTE = 12
_WATER_PREP_RADIUS = 12
_MINE_WATER_RADIUS = 24
_WATER_PREP_COOLDOWN_S = 90.0
_WATER_SCOOP = "water_scoop"


def _durable_pick(state):
    inv = state.inventory
    slots = [*inv.get("items", ()), inv.get("held")]
    for item in _PICKS:
        for slot in slots:
            if not slot or bare(slot.get("name")) != item:
                continue
            durability = slot.get("durability")
            if (isinstance(durability, (list, tuple)) and durability
                    and type(durability[0]) is int and durability[0] > 0):
                return item
    return None


def _obsidian_pick_env() -> EnvBlocked:
    """No diamond-tier pick can take obsidian items out of a deposit or a cast cell."""
    card_hit("C-1507", "无钻石镐不采黑曜石，挂起至背包变化")
    return EnvBlocked(
        "容器未补足黑曜石，采掘需要有可见剩余耐久的钻石镐或下界合金镐",
        missing_predicate="diamond_pickaxe",
        searched_volume="背包内钻石镐或下界合金镐的可见耐久",
        wake_on="inventory_changed",
    )


def _cool_cast_leads(state, *, reason):
    """This run proved the known cast leads cannot turn into collectable obsidian now."""
    memo = memo_for(state)
    leads = [p for p in memo.lava_candidates(dimension="overworld", origin=state.st)
             if not memo.cast_anchor_cooling(p)
             and not memo.is_blocked(p, dimension="overworld", category="lava_source")
             and not memo.is_blocked(p, dimension="overworld", category="landmark")]
    if not leads:
        return
    card_hit("C-1507", f"浇铸路线走不通，{len(leads)} 个岩浆锚点转冷却：{reason}")
    for pos in leads:
        memo.cool_cast_anchor(pos, dimension="overworld", reason=reason)


def _surface_memo_obsidian_in_range(status, pos):
    gap = abs(_pos(status)[1] - pos[1])
    if (gap > _MEMO_OBSIDIAN_HEIGHT or (gap > _SURFACE_OBSIDIAN_GRADE and pos[1] < 0)
            or not _near(status, pos, radius=_MEMO_OBSIDIAN_RADIUS)):
        return False
    if gap > _SURFACE_OBSIDIAN_GRADE:
        card_hit("C-1626", "地表采纳高差 16–64 格的台账黑曜石线索")
    return True


def underground_obsidian_lead(state):
    """Only dimension-local ore or a buried pool can justify staying below ground."""
    st = state.st
    memo = memo_for(state)
    if any(entry.block == OBSIDIAN and _near(st, entry.pos, radius=_MINE_OBSIDIAN_RADIUS)
           for entry in memo.query(OBSIDIAN, origin=_pos(st))):
        return True
    return any(
        (pool.sky is False or pool.route_kind in ("mine", "stairs", "cave")
         or (pool.sky is None and pool.route_kind != "surface" and pool.pos[1] < SURFACE_LAVA_MIN_Y))
        and any(_near(st, pos, radius=_MINE_OBSIDIAN_RADIUS) for pos in (pool.sources or (pool.pos,)))
        for pool in memo.lava_pools(origin=st)
    )


def obsidian_water_prep_needed(state):
    st = state.st
    if (_dimension(st) != "overworld" or not st.get("pos")
            or state.count(OBSIDIAN) or state.count("water_bucket")
            or ruined_portal_site(state, need_frame=bool(_durable_pick(state))) is not None):
        return False
    memo = memo_for(state)
    if not (state.count("bucket") or state.count("iron_ingot") >= RECIPES["bucket"].ingredients[0][1]
            or memo.query("lava_source", dimension="overworld")):
        return False
    if obsidian_work_hint(state):
        card_hit("C-1616", "存在黑曜石台账作业线索，先验矿面再考虑备水")
        return False
    return True


def obsidian_work_hint(state):
    """Memo evidence defers water prep; the skill rechecks the dig site."""
    st = state.st
    if _dimension(st) != "overworld" or not st.get("pos") or not _durable_pick(state):
        return False
    surface = not is_underground(state)
    return any(entry.block == OBSIDIAN and (
        _near(st, entry.pos, radius=_OBSIDIAN_RADIUS if surface else _MINE_OBSIDIAN_RADIUS)
        or (surface and _surface_memo_obsidian_in_range(st, entry.pos))
    ) for entry in memo_for(state).query(OBSIDIAN, dimension="overworld"))


def _stance_cells(pos):
    return _ground(pos), pos, _above(pos)


def _standable(ex, pos, evidence, *, force=False):
    floor, feet, head = _stance_cells(pos)
    return (_stable_block(mining_block(ex, floor, force=force, snapshot=evidence), stance=True)
            and _stance_clear(mining_block(ex, feet, force=force, snapshot=evidence))
            and _stance_clear(mining_block(ex, head, force=force, snapshot=evidence)))


def _work_standing(ex, status, *, force=False):
    if not force and not has_mining_view(ex):
        return _standing(ex, status)
    if not _grounded_status(status):
        return False
    pos = _cell(_pos(status))
    evidence = section_mining_blocks(ex, _stance_cells(pos), force=force)
    return _standable(ex, pos, evidence, force=force)


def _recover_work_standing(ex, state, status, dimension):
    """Try one exact horizontal step from a grounded pose, then verify landing."""
    if not _grounded_status(status):
        return False
    start = _cell(_pos(status))
    neighbors = _neighbors(start)
    evidence = section_mining_blocks(ex, (cell for pos in neighbors for cell in _stance_cells(pos)), force=True)
    dest = next((pos for pos in neighbors if _standable(ex, pos, evidence, force=True)), None)
    if dest is None:
        return False
    card_hit("C-857", "黑曜石开工站位不合格，挪向同层安全邻格")
    try:
        receipt = ex.move_to(pos=_center(dest), rng=0, retries=0, stop_on=("hurt", "death"))
    except Replan as exc:
        code, extra = failure(exc)
        if code not in (*NAV_FAIL_CODES, "timeout") or "抢占" in str(exc):
            raise
        yield rec("move_to", pos=list(dest), error_code=code, error=extra)
        return False
    yield rec("move_to", receipt, pos=list(dest), from_cell=list(start))
    after = state.refresh_status(ex.client, max_age_s=0)
    return (not receipt.get("interrupted_by") and not receipt.get("dimension_changed")
            and _dimension(after) == dimension and after.get("health", 20) >= status.get("health", 20)
            and _work_standing(ex, after, force=True) and _cell(_pos(after)) == dest)


def _line_clear(ex, source, target, *, wet=False):
    """Confirm a short exposed face before asking an action that can auto-path."""
    allowed = AIR | {"water"} if wet else AIR
    if not has_mining_view(ex):
        return can_see_block(ex, source, target, passable=allowed, face_fallback=True)
    cells = [cell for cell in voxel_line_cells(eye_pos(source), block_center(target)) if cell != target]
    evidence = section_mining_blocks(ex, cells, need_props=False, opaque=cells)
    return can_see_block(ex, source, target, passable=allowed, face_fallback=True, cache=evidence)


def _work_corridor(start, dest, axes):
    current = list(start)
    steps = []
    for axis in axes:
        while current[axis] != dest[axis]:
            current[axis] += 1 if current[axis] < dest[axis] else -1
            steps.append(tuple(current))
    return steps


def _work_route(ex, status, target):
    start = _cell(_pos(status))
    if target[::2] != start[::2] and _near(status, target, radius=3.75):
        return []
    x, _, z = target
    stands = [(x + dx, start[1], z + dz) for dx, dz in
              ((1, 0), (-1, 0), (0, 1), (0, -1))]
    candidates = [site for site in stands
                  if _near({"pos": _center(site), "sneaking": status.get("sneaking")}, target, radius=3.75)]
    if not has_mining_view(ex):
        routes = [_approach(ex, start, site) for site in candidates]
        return min((route for route in routes if route is not None), key=len, default=None)
    return _work_route_to(ex, start, candidates, max_steps=6)


def _work_route_to(ex, start, candidates, *, max_steps):
    corridors = [
        [_work_corridor(start, site, axes) for axes in ((0, 2), (2, 0))]
        for site in candidates
        if abs(start[0] - site[0]) + abs(start[2] - site[2]) <= max_steps
    ]
    evidence = section_mining_blocks(ex, (cell for routes in corridors for route in routes
                                          for step in route for cell in _stance_cells(step)))
    # Keep each site's original axis preference and observe unknowns only on attempted routes.
    best = None
    for routes in corridors:
        for route in routes:
            if all(_standable(ex, step, evidence) for step in route):
                if best is None or len(route) < len(best):
                    best = route
                break
    return best


def _at_work_site(ex, state, dimension, target, *, wet=False, reach=3.75):
    status = state.refresh_status(ex.client, max_age_s=0)
    return (_dimension(status) == dimension and _work_standing(ex, status)
            and _cell(_pos(status))[::2] != target[::2] and _near(status, target, radius=reach)
            and _line_clear(ex, status, target, wet=wet))


def _still_safe(ex, state, dimension, target, health, *, reach=4, standing=_work_standing):
    status = state.refresh_status(ex.client, max_age_s=0)
    return (_dimension(status) == dimension and standing(ex, status)
            and status.get("health", 20) >= health and _near(status, target, radius=reach))


def _take_available(ex, state, item, goal_qty, dimension):
    """Only open observed nearby containers, one take operation per request."""
    found = scan_blocks(ex, state, _CONTAINERS, radius=8, limit=3)
    for hit in found["blocks"]:
        pos = tuple(hit["pos"])
        status = state.refresh_status(ex.client, max_age_s=0)
        route = _work_route(ex, status, pos)
        if route is None:
            continue
        yield from _walk(ex, state, route, dimension)
        if not _at_work_site(ex, state, dimension, pos) or mining_name(ex, pos) != hit["name"]:
            continue
        target = {"pos": list(pos)}
        try:
            view = yield from window_view(ex, target)
        except Replan as exc:
            code, _ = failure(exc)
            if code not in _WINDOW_UNREACHABLE:
                raise
            yield rec("window_view", target=target, error_code=code)
            continue
        if (not is_storage_window(view, hit["name"])
                or not _at_work_site(ex, state, dimension, pos)):
            continue
        state.refresh_inventory(ex.client)
        available = window_amount(view, "container", item)
        take = min(goal_qty - state.count(item), available)
        if take > 0:
            taken = yield from take_container_item(ex, state, target, "container", item, take, view=view)
            if state.count(item) >= goal_qty:
                return
            if taken.get("inventory_full"):
                raise Replan(
                    f"从容器取出 {item} 时背包已满（inventory_full，本次实收 {taken['count']} 个，"
                    f"现持 {state.count(item)}/{goal_qty}），剩余物品留在容器内，请先腾出空位"
                )


def _ore_environment(ex, pos, *, force=False, protecting_water=None):
    """Inspect the exposed block, its six faces and whether the drop has solid floor."""
    floor, roof = _ground(pos), _above(pos)
    around = (*_neighbors(pos), floor, roof)
    cells = (pos, *around) if protecting_water is None else (pos, *around, protecting_water)
    evidence = section_mining_blocks(ex, cells, force=force)
    block = mining_block(ex, pos, snapshot=evidence)
    if bare(block.get("name")) != OBSIDIAN or block.get("diggable") is False:
        return "unsafe"
    names = {}
    for near in around:
        snapshot = mining_block(ex, near, snapshot=evidence)
        name = bare(snapshot.get("name"))
        if (not name or name == OCCLUDED or _flag(snapshot, "waterlogged")
                or name in _HAZARDS or name == "bubble_column"):
            return "unsafe"
        names[near] = name
    if names[roof] in GRAVITY:
        return "unsafe"
    if _LAVA.intersection(names.values()):
        # Only the floor may still be lava. Water must already touch the ore,
        # not merely be somewhere near it (e.g. an upper lip with no spill).
        if (protecting_water is None or names[floor] not in _LAVA
                or any(names[p] in _LAVA for p in around if p != floor)
                or names.get(protecting_water if protecting_water[1] == pos[1] else roof) != "water"):
            return "lava"
        water = mining_block(ex, protecting_water, snapshot=evidence, force=force)
        return "wet" if bare(water.get("name")) == "water" and is_water_source(water) else "lava"
    if not _stable_block(mining_block(ex, floor, snapshot=evidence)):
        return "unsafe"
    return "wet" if "water" in names.values() else "dry"


def _water_bank_route(ex, status, pos):
    start = _cell(_pos(status))
    stands = _neighbors((pos[0], start[1], pos[2]))
    return _work_route_to(ex, start, (
        stand for stand in stands
        if stand != start and _near(_center(stand), pos, radius=3.25)
        and _line_clear(ex, {**status, "pos": _center(stand)}, pos)
    ), max_steps=_WATER_PREP_RADIUS)


def _water_candidates(state, blocks, radius):
    st = state.st
    memo, dimension = memo_for(state), _dimension(st)
    candidates = dict.fromkeys(chain(
        (tuple(block["pos"]) for block in blocks if is_water_source(block)
         and (bare(block.get("name")) != "water"
              or not memo.water_source_blocked(tuple(block["pos"]), dimension=dimension))),
        remembered_water(state),
    ))
    return sorted((p for p in candidates if _near(st, p, radius=radius)),
                  key=lambda p: eye_to_block_dist(st, p))[:12]


def _fetch_water(ex, state, dimension, *, allow_no_gain=False, approach=False, source=None, source_only=False,
                 mine_local=False, restore_stance=False, excluded=()):
    if state.count("water_bucket"):
        return True
    if not state.count("bucket"):
        return False
    if source_only:
        positions = (source,)
    else:
        radius, limit = (_WATER_PREP_RADIUS, 12) if approach else (8, 6)
        if mine_local:
            radius, limit = _MINE_WATER_RADIUS, 24
            found = scan_blocks(ex, state, "water", radius=radius, limit=limit,
                                properties={"level": "0"}, verify=False)
        else:
            found = scan_blocks(ex, state, WATER_TYPES, radius=radius, limit=limit)
        if not found["ready"]:
            return False
        positions = (_water_candidates(state, found["blocks"], radius) if approach else
                     (tuple(block["pos"]) for block in found["blocks"] if is_water_source(block)))
        if source is not None:
            positions = chain((source,), (p for p in positions if p != source))
    status = state.st
    if _dimension(status) != dimension or not _work_standing(ex, status):
        return False
    reach = 3.25 if approach else 3.75
    memo = memo_for(state)
    wet = mine_local
    start = _cell(_pos(status))

    def restore(route):
        if restore_stance and route:
            yield from _walk(ex, state, (*reversed(route[:-1]), start), dimension, allow_steps=mine_local)

    scope, epoch = state.world_scope(), ex._preempt_epoch
    unconfirmed = False
    for pos in positions:
        if pos in excluded or memo.is_blocked(pos, dimension=dimension, category=_WATER_SCOOP):
            continue
        if not (block := verified_water_source(ex, state, pos, dimension)):
            continue
        route = ()
        if not _at_work_site(ex, state, dimension, pos, reach=reach, wet=wet):
            status = state.st
            if not approach or _dimension(status) != dimension or not _work_standing(ex, status):
                continue
            route = _work_target_route(ex, status, pos, wet=True, reach=reach,
                                       max_steps=_MINE_WATER_RADIUS) if mine_local else _water_bank_route(ex, status, pos)
            if not route:
                continue
            yield from _walk(ex, state, route, dimension, allow_steps=mine_local)
            if (not _at_work_site(ex, state, dimension, pos, reach=reach, wet=wet)
                    or not (block := verified_water_source(ex, state, pos, dimension))):
                yield from restore(route)
                continue
        old_full = state.count("water_bucket")
        try:
            evidence = yield from use_item_on(ex, state, list(pos), "bucket", stop_on=("hurt", "death"))
        except Replan as exc:
            code, detail = failure(exc)
            if code in ("cannot_interact", "out_of_range", "out_of_reach", "inventory_full") and not (
                detail.get("interrupted_by") or detail.get("dimension_changed") or detail.get("cause")
            ):
                yield rec("interact", pos=list(pos), item="bucket", error_code=code)
                yield from restore(route)
                continue
            raise
        check_interrupted(evidence["receipt"])
        waited = state.count("water_bucket") <= old_full
        if waited:
            time.sleep(0.25)
            # use_item_on already read the bag; bypass that cached snapshot.
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("取水被安全状态或世界变更中断")
        if state.count("water_bucket") <= old_full:
            memo.mark_unreachable(pos, dimension=dimension, category=_WATER_SCOOP,
                                  error_code="water_scoop_unconfirmed", cooldown_s=_WATER_PREP_COOLDOWN_S)
            card_hit("C-1349", "舀水复读后仍未入包，仅冷却该源格")
            unconfirmed = True
            yield from restore(route)
            if not state.count("bucket"):
                break
            continue
        if waited:
            card_hit("C-1349", "短等复读确认延迟入包的水桶")
        remember_scoop(ex, state, pos, block)
        yield from restore(route)
        return True
    if unconfirmed and not allow_no_gain:
        raise Replan("舀水后未确认空桶变为水桶")
    return False


def _try_memo_cast_water(ex, state, *, local_only=False):
    """Try one exact ledger lead before ordinary scans and biome hints."""
    if (not state.count("bucket") or state.count("water_bucket")
            or (state.count("bucket") > 1 and empty_slot_count(state) == 0)):
        return False
    status = state.refresh_status(ex.client, max_age_s=0)
    if not state.ready or _dimension(status) != "overworld" or not status.get("pos"):
        return False
    memo, y = memo_for(state), status["pos"][1]
    source = nearest_water_source(memo, status, "overworld", y,
                                  max_dist=_WATER_PREP_RADIUS if local_only else WATER_SEARCH_RADIUS)
    if source is None or not _work_standing(ex, status):
        return False
    cell = source.pos
    if memo.is_blocked(cell, dimension="overworld", category=_WATER_SCOOP):
        return False
    underground = _obsidian_underground(ex, state)
    if not underground and cell[1] < cast_water_floor(y):
        card_hit("C-1497", f"地表备水跳过低 {y - cell[1]:g} 格的台账水源，改走同层扫描")
        return False
    if not underground and cell[1] < y - WATER_SAME_LAYER_DROP:
        if source.water_access == "mine":
            card_hit("C-1497", f"地表备水跳过低 {y - cell[1]:g} 格的矿道水源，改走同层扫描")
            return False
        # A valley lake below a hilltop stance is a normal surface walk, not a mine trip.
        card_hit("C-1569", f"台账静水低于站位 {y - cell[1]:g} 格，仍在露天水位线内，步行下坡取水")
    if _near(status, cell, radius=_WATER_PREP_RADIUS):
        card_hit("C-1193", "先复核近处水源台账，不发近场取水扫描")
        if (yield from _fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True,
                                    source=cell, source_only=True)):
            return True
        # An action miss cools only that cell, not the route to the whole bank.
        if not local_only and not memo.is_blocked(cell, dimension="overworld", category=_WATER_SCOOP):
            memo.fail_water_source(cell)
        return False

    buried = source.water_access == "mine" or (source.water_access != "surface" and underground
                                                and abs(cell[1] - y) <= _ANCHOR_CLUSTER_HEIGHT)
    if underground and not buried:
        if not (yield from walk_recorded_lava_route(ex, state, None)) or _obsidian_underground(ex, state):
            return False  # No verified exit; the water bank itself has not failed.
    card_hit("C-1193", "按台账源格直接前往水岸或已知矿道")
    filled = yield from _visit_water_anchors(ex, state, (cell,), buried=buried, ledger=True)
    if filled and not underground and not buried:
        yield from _return_from_water_bank(ex, state, status)
    return filled


def _require_cast_water(ex, state):
    if state.count("water_bucket"):
        return
    if not state.count("bucket"):
        card_hit("C-1245", "浇铸缺空桶，跳过水源扫描与远行")
        raise EnvBlocked("浇铸备水需要至少一个空桶", missing_predicate="bucket",
                         searched_volume="背包", wake_on="inventory_changed")
    if state.count("bucket") > 1 and empty_slot_count(state) == 0:
        yield from drop_junk_in_place(ex, state, target_slots=1)
        if empty_slot_count(state) == 0:
            yield from drop_junk_in_place(ex, state, target_slots=1, aggressive=True)
            if empty_slot_count(state):
                card_hit("C-1349", "多空桶满包，按紧急配额就地腾出装水槽")
        if empty_slot_count(state) == 0:
            raise EnvBlocked("装水需要一格空位拆分空桶堆叠",
                             missing_predicate="water_bucket_space", searched_volume="背包空位",
                             wake_on="cell_or_inventory_changed")
    if _obsidian_underground(ex, state):
        if (yield from _try_memo_cast_water(ex, state, local_only=True)):
            return
        if (yield from _fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True,
                                    mine_local=True, restore_stance=True)):
            card_hit("C-1616", "出井前从 24 格内已核验的干路静水源装桶")
            return
    if (yield from _try_memo_cast_water(ex, state)):
        return
    if (yield from _fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True)):
        card_hit("C-1077", "浇铸前从近场水源或水源台账装水")
        if _obsidian_underground(ex, state):
            card_hit("C-1067", "地下浇铸前就地舀水并确认水桶入包")
        return
    underground = _obsidian_underground(ex, state)
    from_surface = not underground
    remembered = remembered_water(state)
    reason = "未确认可通行的出井路线，无法搜索地表水源"
    if underground:
        buried = (p for p in remembered if p[1] < SURFACE_LAVA_MIN_Y)
        if (yield from _visit_water_anchors(ex, state, buried, buried=True)):
            return
        if (yield from walk_recorded_lava_route(ex, state, None)) and not _obsidian_underground(ex, state):
            card_hit("C-1077", "井下缺水，沿主井踏格出井后走地表水源")
            underground = False
            if (yield from _fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True)):
                return

    if not underground:
        departure = state.st
        # Same-layer ledger water first, then the valley lake a hilltop can walk down to.
        filled = yield from _visit_water_anchors(ex, state, cast_water_ledger(state))
        if not filled:
            sources = scan_surface_water(ex, state)
            card_hit("C-1219", "近场与台账未装水，回退到 96 格静水扫描")
            filled = yield from _visit_water_anchors(ex, state, sources, scanned=True)
            reason = "96 格内未发现露面静水" if not sources else "未从 96 格内静水确认干燥岸位并舀水入包"
        if filled:
            # The underground caster already handles re-entry via the recorded shaft.
            if from_surface:
                yield from _return_from_water_bank(ex, state, departure)
            return

    card_hit("C-1219", f"备水失败，冷却 {_WATER_PREP_COOLDOWN_S:g} 秒：{reason}")
    raise EnvBlocked(f"浇铸需要水桶：{reason}", missing_predicate="water_bucket",
                     searched_volume="近场 12 格（井下 24 格）、水源台账与可出井时的地表 96 格",
                     wake_on="cooldown", retry_after_s=_WATER_PREP_COOLDOWN_S)


def _visit_water_anchors(ex, state, anchors, *, buried=False, scanned=False, ledger=False):
    memo = memo_for(state)
    status = state.st
    candidates = (p for p in anchors if (buried or _near(status, p, radius=WATER_SEARCH_RADIUS + 1))
                  and not memo.water_source_blocked(p, dimension="overworld")
                  and not memo.is_blocked(p, dimension="overworld", category=_WATER_SCOOP))
    if scanned:
        candidates = sorted(candidates, key=lambda p: eye_to_block_dist(status, p))
    candidates = list(available_landmark_anchors(memo, candidates, dimension="overworld"))
    # A fresh scan can see more sources than the near-field pass's bounded result.
    if not scanned and not ledger:
        candidates = [p for p in candidates if not _near(status, p, radius=_WATER_PREP_RADIUS)]
    for _ in range(_MAX_ANCHOR_CLUSTERS):
        if not candidates:
            break
        cell = candidates[0]
        x, y, z = cell
        cluster, alternate = [], []
        for anchor in candidates:
            same_bank = (max(abs(anchor[0] - x), abs(anchor[2] - z)) <= _ANCHOR_CLUSTER_RADIUS
                         and abs(anchor[1] - y) <= _ANCHOR_CLUSTER_HEIGHT)
            (cluster if same_bank else alternate).append(anchor)
        candidates = alternate
        if len(cluster) > 1:
            card_hit("C-1113", "远距水源按水平簇只选一个代表格")
        arrived = False
        wide_bank = False
        try:
            if buried:
                arrived = yield from walk_recorded_lava_route(ex, state, cell)
            else:
                yield from walk_to_landmark_anchor(
                    ex, state, state.st, cell, label="water_source", surface=True,
                    final_stands=lambda _: surface_water_stands(cell),
                    follow_surface_grade=scanned or ledger or not _near(state.st, cell, radius=_MAX_LEG),
                    cool_on_failure=False,
                )
                at = _cell(_pos(state.st))
                wide_bank = max(abs(at[0] - x), abs(at[2] - z)) > 3
                if wide_bank:
                    card_hit("C-1245", "抵达水源线索三格搜索范围外的干岸，复核近岸水源")
                arrived = True
        except (LandmarkRouteBlocked, NavRouteBlocked):
            pass
        except EnvBlocked as exc:
            if exc.missing_predicate != "walkable_surface_departure":
                raise
            # One trapped bank must not end the whole water errand.
            card_hit("C-1497", "水源岸起脚受困，仅冷却该岸并试下一处")
        except Replan as exc:
            code, detail = failure(exc)
            if code not in NAV_FAIL_CODES + ("timeout", "read_timeout") or (
                detail.get("interrupted_by") or detail.get("dimension_changed") or detail.get("cause") == "stop"
            ):
                raise
        if arrived:
            # A scoop timeout is not a route miss. Let Executor's ambiguous
            # outcome stop this trip instead of interacting at another bank.
            if (yield from _fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True,
                                       source=cell, source_only=ledger and not wide_bank)):
                card_hit("C-1077", "抵达水源附近并确认水桶入包")
                if not buried and not scanned:
                    card_hit("C-1219", "复核台账水域线索并装好水桶")
                return True
            if memo.is_blocked(cell, dimension="overworld", category=_WATER_SCOOP):
                continue
        for anchor in cluster:
            memo.fail_water_source(anchor)
            memo.mark_unreachable(anchor, dimension="overworld", category="landmark",
                                  error_code="route_blocked", cooldown_s=_ROUTE_COOLDOWN_S)
        card_hit("C-1113", "水源路线或岸边舀水失败，冷却同簇地标")
    else:
        if candidates:
            card_hit("C-1113", "远距水源簇预算耗尽，跳过剩余同类线索")
    return False


def _return_from_water_bank(ex, state, departure):
    start = _cell(_pos(departure))
    if _cell(_pos(state.st)) == start:
        return
    card_hit("C-1219", "完成地表装水后沿干地航点返回出发格")
    try:
        yield from walk_to_landmark_anchor(
            ex, state, state.st, start, label="water_bucket_return", surface=True,
            final_stands=lambda _: [start], follow_surface_grade=True, cool_on_failure=False,
        )
    except (LandmarkRouteBlocked, NavRouteBlocked) as exc:
        # Keep the verified water and safe bank; the next skill rechecks its worksite.
        yield rec("water_bucket_return_blocked", pos=list(start), reason=str(exc))


def obsidian_cast_missing_buckets(state):
    water_usable = state.count("bucket") + state.count("water_bucket")
    return max(0, 1 - water_usable, 2 - water_usable - state.count("lava_bucket"))


def _ensure_cast_kit(ex, state):
    missing = obsidian_cast_missing_buckets(state)
    if missing > 0:
        iron = missing * RECIPES["bucket"].ingredients[0][1]
        if state.count("iron_ingot") < iron:
            raise EnvBlocked(f"浇铸需要两个桶且至少一个可装水，缺 {missing} 个桶（需 {iron} 铁锭）",
                             missing_predicate="obsidian_cast_buckets", searched_volume="随身桶和铁锭",
                             wake_on="cell_or_inventory_changed")
        table = yield from ensure_crafting_table_ready(ex, state, local_only=True)
        if table is None:
            raise EnvBlocked("浇铸补桶需要可达工作台",
                             missing_predicate="station_ready:crafting_table", searched_volume="近场工作台",
                             wake_on="cell_or_inventory_changed")
        yield from craft_recipe(ex, state, "bucket", goal_qty=state.count("bucket") + missing, table_pos=table)
        if obsidian_cast_missing_buckets(state):
            raise Replan("浇铸所需的第二个桶未确认入包")
        card_hit("C-1077", "就地用铁锭补足两个浇铸桶")

    yield from _require_cast_water(ex, state)


def _cool_ore(ex, state, pos, dimension):
    """Pour once from dry ground, then let block reads decide whether cooling succeeded."""
    if dimension != "overworld" or not (state.count("water_bucket") or state.count("bucket")):
        return False
    status = state.refresh_status(ex.client, max_age_s=0)
    current = _cell(_pos(status))
    banned_columns = {p[::2] for p in (current, *_neighbors(current))}
    candidates = [side for side in _neighbors(pos) if side[::2] not in banned_columns]
    terrain = section_mining_blocks(ex, (cell for side in candidates for cell in (side, _ground(side))))
    targets = [side for side in candidates
               if mining_name(ex, side, snapshot=terrain) in AIR
               and _stable_block(mining_block(ex, _ground(side), snapshot=terrain))
               and _near(status, _ground(side), radius=3.75)]
    if not targets or not (yield from _fetch_water(ex, state, dimension)):
        return False
    water = targets[0]
    anchor = _ground(water)
    status = state.refresh_status(ex.client, max_age_s=0)
    current = _cell(_pos(status))
    if (not _at_work_site(ex, state, dimension, anchor)
            or not _line_clear(ex, status, water)
            or mining_name(ex, water) not in AIR or not _stable_block(mining_block(ex, anchor))):
        return False
    # §4.4：bot 站得比承载格高时传承载格即倒在顶面；平齐或更低时传目标空气格，避免倒在侧面。
    pour_pos = list(anchor) if current[1] > anchor[1] else list(water)
    old_empty, old_full = state.count("bucket"), state.count("water_bucket")
    evidence = yield from use_item_on(ex, state, pour_pos, "water_bucket")
    state.refresh_inventory(ex.client)
    if (evidence["receipt"].get("changed") is False
            or state.count("bucket") != old_empty + 1 or state.count("water_bucket") != old_full - 1):
        raise Replan("放水后未确认水桶变为空桶")
    if not _at_work_site(ex, state, dimension, pos, wet=True):
        raise Replan("放水后作业站位被水流影响，停止采掘")
    return mining_name(ex, water, force=True) == "water" and _ore_environment(ex, pos) == "wet"


def _dig_obsidian(ex, state, pos, dimension, *, dry=False, check_site=None, reach=3.75, check=None,
                  standing=_work_standing, protecting_water=None):
    if any(pos in row.cells for row in memo_for(state).partial_portals(dimension=dimension)):
        return
    pick = _durable_pick(state)
    if pick is None:
        raise _obsidian_pick_env()
    yield from equip_item(ex, state, pick, min_durability=1)
    if check is not None:
        check()
    allowed = {"dry"} if dry else {"dry", "wet"}
    collect = protecting_water is None
    status = state.refresh_status(ex.client, max_age_s=0)
    if ((check_site is not None and not check_site(status))
            or _dimension(status) != dimension or not standing(ex, status)
            or _cell(_pos(status))[::2] == pos[::2] or not _near(status, pos, radius=reach)
            or not _line_clear(ex, status, pos, wet=not dry)
            or _ore_environment(ex, pos, force=dry or not collect,
                                protecting_water=protecting_water) not in allowed):
        return
    current = observe_block(ex, list(pos), force=True)
    if bare(current.get("name")) != OBSIDIAN or current.get("harvest_tool_ok") is False:
        raise Replan("矿面未确认现持钻石级镐可采")
    before, health = state.count(OBSIDIAN), state.hp
    if dry and not state.count("water_bucket"):
        card_hit("C-1616", "无水桶仍从已复核的干燥作业位先挖黑曜石")
    if not collect:
        card_hit("C-1289", "保留贴矿水流，原地破块并禁用自动走入岩浆池拾取")
    try:
        result = ex.dig(list(pos), collect=collect, stop_on=("hurt", "death"))
    except Replan as exc:
        code, extra = failure(exc)
        if code not in {"dig_unconfirmed", "out_of_reach", "protected_region"}:
            raise
        yield rec("dig", item=OBSIDIAN, pos=list(pos), error_code=code, error=extra)
        if check is not None:
            check()
        state.refresh_inventory(ex.client)
        if not _still_safe(ex, state, dimension, pos, health, reach=max(4, reach), standing=standing):
            raise Replan("黑曜石挖掘未确认且站位变化，停止采掘") from exc
        return
    yield rec("dig", result, item=OBSIDIAN, pos=list(pos))
    check_interrupted(result)
    if check is not None:
        check()
    state.refresh_inventory(ex.client)
    cleared = AIR if dry else AIR | {"water"}
    if (result.get("warning") or (collect and state.count(OBSIDIAN) <= before)
            or mining_name(ex, pos, force=True) not in cleared):
        raise Replan("挖掘后未同时确认目标格变化和黑曜石入包，请检查掉落和液体"
                     if collect else "深池挖掘后未确认黑曜石格已安全清除")
    memo_for(state).mark_depleted(pos, category=OBSIDIAN, dimension=dimension)
    if not _still_safe(ex, state, dimension, pos, health, reach=max(4, reach), standing=standing):
        raise Replan("采后站位有变化，重新确认承重再继续")
    return True


def _lava_source(block):
    return bare(block.get("name")) == "lava" and is_lava_bucket_source("lava", block.get("properties"))


def _cast_water_cells(ex, pos, options, *, force=False, allow_deep=False):
    """Water must land on solid ground beside the lava or over its open lip."""
    roof, floor = _above(pos), _ground(pos)
    evidence = section_mining_blocks(ex, (pos, roof, floor, *options, *map(_ground, options)), force=force)
    if force:
        block = mining_block(ex, pos, force=True, snapshot=evidence)
        memo_for(ex.state).observe_lava(pos, block, dimension=_dimension(ex.state.st), fresh=True)
        if not _lava_source(block):
            return []
    support = mining_block(ex, floor, force=force, snapshot=evidence)
    if not _stable_block(support) and not (
            allow_deep and pos[1] >= SURFACE_LAVA_MIN_Y and bare(support.get("name")) in _LAVA):
        return []
    open_top = mining_name(ex, roof, force=force, snapshot=evidence) in AIR
    return [water for water in options if (water[1] == pos[1] or open_top)
            and mining_name(ex, water, force=force, snapshot=evidence) in AIR
            and _stable_block(mining_block(ex, _ground(water), force=force, snapshot=evidence))]


def _can_pour(ex, status, pos, water, *, reach=3.75):
    stand = _cell(_pos(status))
    if (stand[::2] == pos[::2] or stand[1] < water[1]
            or (stand[1] == water[1] and abs(stand[0] - water[0]) + abs(stand[2] - water[2]) < 2)
            or not _near(status, pos, radius=reach) or not _near(status, water, radius=reach)):
        return False
    # §4.4: passing the air cell targets its support's top face, not the lava.
    x, y, z = water
    return (ray_clear_to_point(ex, eye_pos(status), (x + 0.5, y + 0.01, z + 0.5))
            and _line_clear(ex, status, pos))


def _cast_step_clear(ex, start, ledge, *, force=False):
    lower = ledge if ledge[1] < start[1] else start
    high_y = max(start[1], ledge[1])
    headroom = [(lower[0], y, lower[2]) for y in range(lower[1] + 2, high_y + 2)]
    evidence = section_mining_blocks(ex, (*_stance_cells(ledge), *headroom), force=force)
    return (_standable(ex, ledge, evidence, force=force)
            and all(mining_name(ex, cell, snapshot=evidence, force=force) in AIR for cell in headroom))


def _shallow_cast_bank(ex, status, start, pos, waters):
    """Find a dry bank at lava height or one above, within two cardinal steps."""
    seen = {start}
    frontier = [(start, [])]
    for depth in range(2):
        next_frontier = []
        for here, path in frontier:
            for y in range(here[1], pos[1] - 1, -1):
                for ledge in _neighbors((here[0], y, here[2])):
                    if ledge in seen or not _cast_step_clear(ex, here, ledge):
                        continue
                    seen.add(ledge)
                    view = {**status, "pos": _center(ledge)}
                    if lava_at_stance_edge(ex, view):
                        continue
                    if y < start[1]:
                        water = next((p for p in waters if _can_pour(ex, view, pos, p)), None)
                        if water is not None:
                            return [*path, ledge], water
                    if depth == 0:
                        next_frontier.append((ledge, [ledge]))
        frontier = next_frontier
    return None


def _higher_cast_bank(ex, status, start, pos, waters):
    from .nether_cast import dry_bank_routes

    x, y, z = pos
    stands = ((x + dx, sy, z + dz) for sy in (y, y + 1)
              for dx in range(-3, 4) for dz in range(-3, 4)
              if abs(x + dx - start[0]) + abs(z + dz - start[2]) <= _LOCAL_OBSIDIAN_ROUTE)
    pours = {}
    for stand in stands:
        view = {**status, "pos": _center(stand)}
        if (water := next((p for p in waters if _can_pour(ex, view, pos, p)), None)) is not None:
            pours[stand] = water
    for stand, route in dry_bank_routes(ex, start, pours, min_y=start[1], max_y=y + 1,
                                       max_steps=_LOCAL_OBSIDIAN_ROUTE, reserved={pos, _above(pos), *waters}):
        if not any(lava_at_stance_edge(ex, {**status, "pos": _center(step)}) for step in route):
            return route, pours[stand]
    return None


def _cast_site(ex, status, pos):
    start = _cell(_pos(status))
    x, y, z = pos
    height = start[1] - y
    if not -2 <= height <= 3:
        return None
    rim = _neighbors(pos)
    if not (waters := _cast_water_cells(ex, pos, (*rim, *map(_above, rim)), allow_deep=True)):
        return None
    if height == -2:
        return _higher_cast_bank(ex, status, start, pos, waters)
    deep_high_bank = height == 2 and mining_name(ex, _ground(pos)) in _LAVA
    if deep_high_bank and (lower_bank := _shallow_cast_bank(ex, status, start, pos, waters)) is not None:
        card_hit("C-1289", "深池优先选低岸，保留排水后拾取的可逆高差")
        return lower_bank
    if stationary_lava_footing(ex, status):
        water = next((p for p in waters if _can_pour(ex, status, pos, p)), None)
        if water is not None:
            return [], water
    if height in (-1, 3):
        # At +3 the lava center is outside eye reach. At -1 water would be
        # above our feet. Try one dry step instead of relaxing either guard.
        step_y = start[1] + (1 if height == -1 else -1)
        for ledge in _neighbors((start[0], step_y, start[2])):
            view = {**status, "pos": _center(ledge)}
            water = next((p for p in waters if _can_pour(ex, view, pos, p)), None)
            if water is not None and _cast_step_clear(ex, start, ledge):
                return [ledge], water
        return None
    stands = [(x + dx, start[1], z + dz) for dx in range(-3, 4) for dz in range(-3, 4)
              if (dx or dz) and _near(_center((x + dx, start[1], z + dz)), pos, radius=3.75)]
    stands.sort(key=lambda p: abs(p[0] - start[0]) + abs(p[2] - start[2]))
    evidence = section_mining_blocks(ex, (cell for stand in stands for cell in _stance_cells(stand)))
    for stand in stands:
        if not _standable(ex, stand, evidence):
            continue
        view = status if stand == start else {**status, "pos": _center(stand)}
        water = next((p for p in waters if _can_pour(ex, view, pos, p)), None)
        if water is not None:
            route = _work_route_to(ex, start, (stand,), max_steps=2 * _LAVA_RADIUS)
            if route is not None:
                return route, water
    if height == 2 and not deep_high_bank:
        return _shallow_cast_bank(ex, status, start, pos, waters)
    return None


def _cast_landing(ex, state, status):
    if status.get("on_ground") is not False:
        return status
    scope, epoch = state.world_scope(), ex._preempt_epoch
    landed = settle_dry_landing(ex, state)
    if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent
            or landed.get("health", 20) < status.get("health", 20)):
        raise Replan("浇铸等落地时受伤、切换世界或被抢占")
    if _grounded_status(landed):
        card_hit("C-1289", "浇铸岸短等后确认干燥落地，再复核站位")
    return landed


def _cast_status(ex, state, stance, health, *, allow_shallow_water=False):
    status = _cast_landing(ex, state, state.refresh_status(ex.client, max_age_s=0))
    pos = status.get("pos")
    if _dimension(status) == "overworld" and pos and status.get("health", 20) >= health:
        same_cell = _cell(pos) == stance
        if same_cell and stationary_lava_footing(ex, status):
            return status
        if (allow_shallow_water and status.get("ready") is True and status.get("alive") is not False
                and status.get("on_ground") is True and not any(status.get(flag) for flag in
                    ("in_lava", "on_fire", "submerged", "in_vehicle"))
                and dist(pos, _center(stance)) <= 2.5
                and (status.get("in_water") or (not same_cell and stationary_lava_footing(ex, status)))):
            card_hit("C-1625", "浇铸后未受伤且近岸落地，允许浅水沾脚或轻推")
            return status
    raise Replan("浇铸后已离开原干燥站位或受伤，停止岩浆作业")


def _walk_to_cast_site(ex, state, status, route, *, lava_y):
    start = _cell(_pos(status))
    if not route or route[-1][1] == start[1]:
        yield from _walk(ex, state, route, "overworld")
        return
    health = status.get("health", 20)
    here = start
    fresh = _cast_status(ex, state, here, health)
    for ledge in route:
        if (not _cast_step_clear(ex, here, ledge, force=True)
                or lava_at_stance_edge(ex, {**fresh, "pos": _center(ledge)})):
            raise Replan("浇铸换层前未确认邻格承重、净空和无近身岩浆")
        if ledge[1] != here[1] and here[1] == start[1]:
            if start[1] == lava_y - 2:
                card_hit("C-1397", "沿已核验干燥阶梯从低处登上可浇铸岸")
            elif start[1] == lava_y + 2:
                card_hit("C-1245", "从高两格的地表下已核验短阶进入干燥浇铸岸")
            else:
                card_hit("C-898", "从原先高差门槛外经干燥单阶进入可浇铸站位")
        receipt = ex.move_to(pos=_center(ledge), rng=0, retries=0, stop_on=("hurt", "death"))
        yield rec("move_to", receipt, pos=list(ledge))
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("浇铸换层移动被打断或切换维度")
        fresh = _cast_status(ex, state, ledge, health)
        here = ledge


def _dig_protected_cast(ex, state, pos, water, stance, health):
    """Leave the source in place until the exposed floor has had time to cool."""
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def check_site(st):
        if state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent:
            raise Replan("深池浇铸期间切换世界或被抢占")
        return _cell(_pos(st)) == stance and st.get("health", 20) >= health

    for attempt in range(5):
        check_site(_cast_status(ex, state, stance, health))
        if _ore_environment(ex, pos, force=True, protecting_water=water) in ("dry", "wet"):
            break
        if attempt == 4:
            return False
        yield rec("wait_obsidian_cast", pos=list(pos), reason="protect_drop")
        time.sleep(0.15)
    if not (yield from _dig_obsidian(
            ex, state, pos, "overworld", standing=stationary_lava_footing, protecting_water=water,
            check_site=check_site)):
        return False
    for attempt in range(5):
        check_site(_cast_status(ex, state, stance, health))
        if _stable_block(mining_block(ex, _ground(pos), force=True)):
            return True
        if attempt < 4:
            yield rec("wait_obsidian_cast", pos=list(pos), reason="cool_drop_floor")
            time.sleep(0.15)
    return False


def _pour_and_recover(ex, state, pos, water, status, *, reach=3.75, mine_deep=False):
    stance, health = _cell(_pos(status)), status.get("health", 20)
    empty, full = state.count("bucket"), state.count("water_bucket")
    scope, epoch = state.world_scope(), ex._preempt_epoch
    converted = False

    def confirm_conversion():
        nonlocal converted
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("发现浇铸结果前世界或安全状态已变化")
        if mining_name(ex, pos, force=True) != OBSIDIAN:
            return
        converted = True
        memo = memo_for(state)
        memo.record_seen(OBSIDIAN, OBSIDIAN, pos, dimension="overworld")
        card_hit("C-1616", "岩浆已凝固，收水前登记可复核的黑曜石")
        memo.record_lava_success(pos, dimension="overworld")
        card_hit("C-1232", "岩浆凝成黑曜石，登记该处成功并扣除已浇铸源格")

    def observe_pour(receipt):
        if not receipt.get("dimension_changed") and not receipt.get("interrupted_by"):
            confirm_conversion()

    card_hit("C-591", "从干燥承重格向静止岩浆源旁倒水")
    evidence = yield from use_item_on(ex, state, water, "water_bucket", stop_on=("hurt", "death"),
                                     on_receipt=observe_pour)
    check_interrupted(evidence["receipt"])
    target = evidence["receipt"].get("target")
    if (state.count("bucket") != empty + 1 or state.count("water_bucket") != full - 1
            or (target is not None and target != list(water))):
        raise Replan("未确认水桶倒在已复核的落水格")

    # Water may take several game ticks to reach the lava, especially over the lip.
    for attempt in range(5):
        status = _cast_status(ex, state, stance, health, allow_shallow_water=True)
        if not converted:
            confirm_conversion()
        if converted or attempt == 4:
            break
        yield rec("wait_obsidian_cast", pos=list(pos))
        time.sleep(0.15)
    mined = False
    if converted and mine_deep:
        if abs(stance[1] - pos[1]) <= 1:
            mined = yield from _dig_protected_cast(ex, state, pos, water, stance, health)
        status = _cast_status(ex, state, stance, health, allow_shallow_water=True)

    source = mining_block(ex, water, force=True)
    if (bare(source.get("name")) == "water" and is_water_source(source)
            and _near(status, water, radius=reach) and _line_clear(ex, status, water, wet=True)):
        try:
            evidence = yield from use_item_on(ex, state, water, "bucket", stop_on=("hurt", "death"))
        except Replan as exc:
            code, detail = failure(exc)
            if (code not in ("cannot_interact", "out_of_range", "out_of_reach")
                    or detail.get("interrupted_by") or detail.get("dimension_changed") or detail.get("cause")):
                raise
            yield rec("interact", pos=list(water), item="bucket", error_code=code)
        else:
            check_interrupted(evidence["receipt"])
    if (state.world_scope() != scope or ex._preempt_epoch != epoch
            or state.safety_intent or state.get_active_escape()):
        raise Replan("收水后安全状态变化")
    _cast_status(ex, state, stance, health, allow_shallow_water=True)
    if state.count("bucket") != empty or state.count("water_bucket") != full:
        if not _obsidian_underground(ex, state):
            raise Replan("收水后未确认水桶回到背包")
        card_hit("C-1616", "原泼水格收水失败，留在井下查找其他 24 格内静水源")
        if not (yield from _fetch_water(ex, state, "overworld", allow_no_gain=True, approach=True,
                                       mine_local=True, restore_stance=True, excluded=(water,))):
            # The water may drain or have cooled multiple cells; don't discard the work.
            return mined if mine_deep else converted
        _cast_status(ex, state, stance, health, allow_shallow_water=True)
    if converted:
        card_hit("C-591", "已确认岩浆凝固为黑曜石且水桶收回")
    return mined if mine_deep else converted

def _mine_pour_cell(ex, status, pos):
    rim = _neighbors(pos)
    # §4.4: the air target must have a solid support. The air directly above a lava
    # source doesn't, so use a supported side/upper lip and let water reach the source.
    options = _cast_water_cells(ex, pos, (*map(_above, rim), *rim), force=True)
    walls = section_mining_blocks(ex, (p for water in options for p in _neighbors(water)), force=True)
    options.sort(key=lambda water: -sum(
        _stable_block(mining_block(ex, p, force=True, snapshot=walls)) for p in _neighbors(water)
    ))
    return next((water for water in options if _can_pour(ex, status, pos, water, reach=DIG_EYE_REACH)), None)


def _cast_mine_source(ex, state, status, pos, water, *, return_to_stance=False):
    scope, epoch = state.world_scope(), ex._preempt_epoch
    stance, health = _cell(_pos(status)), status["health"]
    work_stance = stance

    def check_site(fresh, *, check_flows=True):
        return (state.world_scope() == scope and ex._preempt_epoch == epoch
                and _dimension(fresh) == "overworld" and _cell(_pos(fresh)) == work_stance
                and fresh["health"] >= health and not state.safety_intent
                and stationary_lava_footing(ex, fresh)
                and (not check_flows or not lava_at_stance_edge(ex, fresh, except_source=pos)))

    if not state.count(OBSIDIAN) and empty_slot_count(state) == 0:
        yield from drop_junk_in_place(ex, state, target_slots=1)
        if empty_slot_count(state) == 0:
            return
    fresh = state.refresh_status(ex.client, max_age_s=0)
    if (not check_site(fresh, check_flows=False)
            or not safe_for_night_work(state, fresh, clear_dist=8.0, min_hp=8.0)):
        return
    if not (yield from plug_lava_flows(ex, state, fresh, pos)):
        memo_for(state).record_lava_failure(pos)
        return
    fresh = state.refresh_status(ex.client, max_age_s=0)
    if not check_site(fresh):
        return
    if not _cast_water_cells(ex, pos, (water,), force=True):
        memo_for(state).cool_cast_anchor(pos, dimension="overworld", reason="取水格复核失败")
        return
    if not _can_pour(ex, fresh, pos, water, reach=DIG_EYE_REACH):
        return
    remember_lava_stance(ex, state, fresh, pos)
    if not (yield from _pour_and_recover(ex, state, pos, water, fresh, reach=DIG_EYE_REACH)):
        return
    card_hit("C-1077", "实心站位就地浇铸地下源格并收回水")
    if (yield from _wait_cast_drain(ex, pos)) != "dry":
        return  # Leave cooled blocks intact while there is still lava at the drop.
    fresh = _cast_status(ex, state, stance, health, allow_shallow_water=True)
    work_stance = _cell(_pos(fresh))
    before = state.count(OBSIDIAN)
    yield from _dig_obsidian(ex, state, pos, "overworld", dry=True, reach=DIG_EYE_REACH,
                            check_site=check_site, standing=stationary_lava_footing)
    if return_to_stance:
        yield from return_to_mine_lava_stance(ex, state, stance, scope=scope, epoch=epoch)
    elif state.count(OBSIDIAN) > before:
        yield from _return_to_cast_level(ex, state, stance[1])
    if state.count(OBSIDIAN) > before:
        card_hit("C-982", "矿道里浇水成黑曜石并挖走")


def try_cast_mine_obsidian(ex, state, status, goal_qty, *, sources=None):
    """Use an already prepared kit without moving the calling miner away from its stance."""
    if (state.count(OBSIDIAN) >= goal_qty or not state.count("water_bucket")
            or obsidian_cast_missing_buckets(state) or not _durable_pick(state)
            or not underground_lava_site(ex, state, status) or not stationary_lava_footing(ex, status)):
        return
    if sources is None:
        sources = mine_lava_sources(ex, state, status)
    for pos in sources:
        status = state.refresh_status(ex.client, max_age_s=0)
        if _near(status, pos, radius=DIG_EYE_REACH) and (water := _mine_pour_cell(ex, status, pos)) is not None:
            yield from _cast_mine_source(ex, state, status, pos, water, return_to_stance=True)
        if state.count(OBSIDIAN) >= goal_qty or not _durable_pick(state) or not state.count("water_bucket"):
            return


def _wait_cast_drain(ex, pos):
    for attempt in range(5):
        condition = _ore_environment(ex, pos, force=True)
        if condition != "wet" or attempt == 4:
            return condition
        yield rec("wait_obsidian_cast", pos=list(pos), reason="drain")
        time.sleep(0.15)


def _reach_obsidian_route(ex, state, source, sweep, *, join_cache=None):
    try:
        return (yield from walk_recorded_lava_route(
            ex, state, source, join_cache=join_cache, report_stall=True,
            on_waypoint=lambda pose: sweep.collect(ex, state, pose, excluded=(source,)),
        ))
    except LavaTreadBlocked as err:
        if join_cache is not None:
            join_cache.clear()  # Bypass excavation can change the join geometry.
        return (yield from bypass_memo_lava_edge(ex, state, source, err))


def _prefer_local_memo_obsidian(ex, state, goal_qty, memo, status):
    if next(_local_memo_obsidian(memo, status), None) is not None:
        card_hit("C-1625", "地下倒水前从当前站位优先复核 24 格内台账黑曜石并干挖")
        yield from _rescan_underground_obsidian(ex, state, goal_qty)


def _cast_underground_obsidian(ex, state, goal_qty, sweep, *, source=None, tried=None, ledger_only=False,
                               local_only=False):
    if tried is None:
        tried = set()
    observed = () if ledger_only else (tuple(block["pos"]) for block in scan_blocks(
        ex, state, "lava", radius=LAVA_SCAN_RADIUS, limit=_LAVA_LIMIT,
        properties={"level": 0}, verify=False)["blocks"])
    if source is not None:
        observed = chain((source,), observed)
    status = state.st
    if status.get("ready") is not True or _dimension(status) != "overworld":
        raise Replan("地下岩浆扫描期间区块未就绪或维度变化")
    memo = memo_for(state)
    checked_cell = _cell(_pos(status))
    yield from _prefer_local_memo_obsidian(ex, state, goal_qty, memo, status)
    if state.count(OBSIDIAN) >= goal_qty:
        return
    status = state.st
    positions = [p for p in underground_lava_sources(ex, state, status, observed)
                 if p not in tried and not expedition_cooling(memo, p)
                 and (not local_only or _near(status, p, radius=_OBSIDIAN_RADIUS))
                 and _stable_block(mining_block(ex, _ground(p), force=True))]
    if (source is not None and source not in positions and _near(status, source, radius=_OBSIDIAN_RADIUS)):
        yield from _rescan_underground_obsidian(ex, state, goal_qty)
        if state.count(OBSIDIAN) >= goal_qty:
            return
    if not positions:
        return
    if not local_only:
        yield from _ensure_cast_kit(ex, state)
    here = _cell(_pos(state.st))
    lead = source if source in positions else positions[0]
    if (here != _cell(_pos(status))
            and (not _obsidian_underground(ex, state) or not lava_tunnel_range(here, lead))):
        arrived = yield from _after_lava_approach(
            ex, state, goal_qty, _reach_obsidian_route(ex, state, lead, sweep))
        if state.count(OBSIDIAN) >= goal_qty:
            return
        if not arrived:
            memo.cool_cast_anchor(lead, dimension="overworld", reason="地下岩浆锚点路线未走到")
            return
        card_hit("C-1077", "装好水后沿旧矿道返回地下浇铸区")
    tunnel = LavaTunnel(ex, state, state.st)
    for pos in positions:
        if not state.count("water_bucket"):
            break  # Harvest dry cast cells before another attempt to supply water.
        status = state.refresh_status(ex.client, max_age_s=0)
        if not _durable_pick(state):
            raise _obsidian_pick_env()
        if memo.lava_cooling(pos) or memo.cast_anchor_cooling(pos):
            continue
        if not observe_lava_source(ex, state, pos):
            yield from _rescan_underground_obsidian(ex, state, goal_qty)
            if state.count(OBSIDIAN) >= goal_qty:
                return
            memo.cool_cast_anchor(pos, dimension="overworld", reason="实读源格已不是可装桶的静止岩浆源")
            continue
        water = _mine_pour_cell(ex, status, pos) if stationary_lava_footing(ex, status) else None
        if water is None and (yield from build_lava_bank(ex, state, status, pos)):
            status = state.st
            water = _mine_pour_cell(ex, status, pos)
        if water is None:
            try:
                arrival = yield from tunnel.approach(
                    pos, lambda pose, p: None if lava_at_stance_edge(ex, pose) else _mine_pour_cell(ex, pose, p),
                    require_retreat=False,
                )
            except LavaTunnelMiss:
                break
            if arrival is None:
                memo.cool_cast_anchor(pos, dimension="overworld", reason="地下源格找不到干燥浇铸岸")
                continue  # A recorded route may reach a closer end of the mine.
            status, water = arrival
        bank = _cell(_pos(status))
        if bank != checked_cell:
            yield from _prefer_local_memo_obsidian(ex, state, goal_qty, memo, status)
            if state.count(OBSIDIAN) >= goal_qty:
                return
            status = state.st
            checked_cell = bank
            if _cell(_pos(status)) != bank:
                return  # The dry harvest moved us; the selected pour geometry is stale.
        if not safe_for_night_work(state, status, clear_dist=8.0, min_hp=8.0):
            raise Replan("黑曜石作业点附近有威胁，停止浇铸")
        tried.add(pos)
        yield from sweep.collect(ex, state, status, excluded=(pos, water))
        yield from _cast_mine_source(ex, state, status, pos, water)
        if state.count(OBSIDIAN) >= goal_qty:
            return
    if not state.count("water_bucket"):
        # A failed recovery can leave multiple cooled blocks; take them before fetching more water.
        yield from mine_local_dry_obsidian(ex, state, goal_qty, underground=True)


def _cast_expedition(ex, state, goal_qty, sweep, tried):
    if not state.count("water_bucket") or not _durable_pick(state):
        return False
    # Pouring the carried water frees the bucket used to recover it.
    if not (state.count("bucket") or state.count("lava_bucket")):
        return False
    # Get portal stock while already at the lake. Do not invalidate an advancement
    # run that safely brought back the smaller quantity its caller asked for.
    target = max(10, goal_qty)

    def cast(source):
        if not state.count("bucket"):
            card_hit("C-1273", "双桶均装满仍按浇铸套件抵达作业点，倒水后回收")
        before = state.count(OBSIDIAN)
        yield from _rescan_underground_obsidian(ex, state, target)
        if state.count(OBSIDIAN) >= goal_qty:
            return True
        yield from _cast_underground_obsidian(ex, state, target, sweep, source=source, tried=tried)
        if (gain := state.count(OBSIDIAN) - before) > 0:
            card_hit("C-1140", f"地下远征在 {source} 浇铸实收 {gain} 块，现持 {state.count(OBSIDIAN)}/{target}")
        return state.count(OBSIDIAN) >= goal_qty

    try:
        yield from visit_memo_lava(ex, state, cast, excluded=tried)
    except EnvBlocked as err:
        if err.missing_predicate != "deep_lava_route":
            raise
        yield from _rescan_underground_obsidian(ex, state, goal_qty)
        if state.count(OBSIDIAN) < goal_qty:
            raise
    return state.count(OBSIDIAN) >= goal_qty


def _return_to_cast_level(ex, state, y):
    """The dig endpoint can walk into the cleared cell to collect the drop."""
    status = _cast_landing(ex, state, state.st)
    here = _cell(_pos(status))
    if here[1] == y and _grounded_status(status):
        return
    if here[1] != y - 1:
        raise Replan("拾取后离开浇铸层，需重新寻找干燥站位")
    health = state.hp
    _cast_status(ex, state, here, health)
    ledges = _neighbors(_above(here))
    headroom = _above(_above(here))
    evidence = section_mining_blocks(ex, (headroom, *(cell for p in ledges for cell in _stance_cells(p))),
                                     force=True)
    if (mining_name(ex, headroom, force=True, snapshot=evidence) not in AIR
            or (ledge := next((p for p in ledges if _standable(ex, p, evidence)), None)) is None):
        raise Replan("拾取后未确认可安全登回浇铸层")
    card_hit("C-591", "拾取落入浅坑，从已复核的干燥邻格回到浇铸层")
    yield rec("move_to", ex.move_to(pos=_center(ledge), rng=0, stop_on=("hurt", "death")), pos=list(ledge))
    _cast_status(ex, state, ledge, health)


def _mine_cooled_source(ex, state, status, pos):
    route = _work_route(ex, status, pos)
    if route is None:
        return
    yield from _walk(ex, state, route, "overworld")
    yield from _dig_obsidian(ex, state, pos, "overworld", dry=True)


def _pick_up_deep_cast(ex, state, pos, stance, health, before):
    """Only approach the drop after drainage and a dry, reversible route are verified."""
    for attempt in range(5):
        status = _cast_status(ex, state, stance, health)
        cells = _stance_cells(pos)
        evidence = section_mining_blocks(ex, cells, force=True)
        if _standable(ex, pos, evidence, force=True):
            break
        if attempt == 4:
            return
        yield rec("wait_obsidian_cast", pos=list(pos), reason="drain_drop")
        time.sleep(0.15)
    state.refresh_inventory(ex.client)
    if state.count(OBSIDIAN) > before:
        return
    if lava_at_stance_edge(ex, {**status, "pos": _center(pos)}):
        return
    drops = scan_entities(ex, state, "item", radius=5)
    if not any(_drop_name(drop) == OBSIDIAN and _cell(drop["pos"]) == pos for drop in drops["entities"]):
        return
    entries = _neighbors((pos[0], stance[1], pos[2]))
    route = _work_route_to(ex, stance, (p for p in entries if _cast_step_clear(ex, p, pos)), max_steps=4)
    if route is None:
        return
    yield from _walk_to_cast_site(ex, state, status, [*route, pos], lava_y=pos[1])
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if state.count(OBSIDIAN) > before:
        card_hit("C-1289", "池底已凝固且排水后沿已核验干路收取黑曜石")
    yield from _walk_to_cast_site(ex, state, state.st, [*reversed(route), stance], lava_y=pos[1])


def _cast_obsidian(ex, state, goal_qty, sweep, *, remembered=None, failures=None, local_only=False):
    if remembered is None:
        found = scan_blocks(ex, state, "lava", radius=_LAVA_RADIUS, limit=_LAVA_LIMIT,
                            properties={"level": "0"}, verify=False)
        positions = dict.fromkeys(tuple(block["pos"]) for block in found["blocks"])
        memo = memo_for(state)
        leads = (p for p in memo.lava_candidates(origin=state.st)
                 if p not in positions and p[1] >= SURFACE_LAVA_MIN_Y and _near(state.st, p, radius=_LAVA_RADIUS))
        for lead in islice(leads, 4):
            if (source := trace_lava_source(ex, state, lead)) is not None:
                positions[source] = None
    else:
        positions = remembered
    positions = [pos for pos in positions if pos[1] >= SURFACE_LAVA_MIN_Y]
    if len(positions) > 1:
        floors = section_mining_blocks(ex, map(_ground, positions), need_props=False)
        solid_first, deep_last = [], []
        reordered = False
        for pos in positions:
            if mining_name(ex, _ground(pos), snapshot=floors) in _LAVA:
                deep_last.append(pos)
            else:
                reordered |= bool(deep_last)
                solid_first.append(pos)
        if reordered:
            card_hit("C-1289", "将列表中下覆岩浆的候选排到可先复核实底的候选之后")
        positions = chain(solid_first, deep_last)
    if failures is None:
        failures = set()
    memo = memo_for(state)

    def miss(pos):
        if pos not in failures:
            failures.add(pos)
            if local_only:
                return  # A failed ore stance does not disqualify this source for a portal mold.
            memo.record_lava_failure(pos)
            # A far anchor has no local cast site by construction; the surface lead trip still owns it.
            if _near(state.st, pos, radius=8):
                memo.cool_cast_anchor(pos, dimension="overworld", reason="已在池边仍未有干燥浇铸岸")

    deferred = []
    for pos in positions:
        if memo.lava_cooling(pos, dimension="overworld") or memo.cast_anchor_cooling(pos):
            continue
        status = _cast_landing(ex, state, state.refresh_status(ex.client, max_age_s=0))
        if _dimension(status) != "overworld" or not stationary_lava_footing(ex, status):
            raise Replan("先确认主世界干燥承重格，再浇铸黑曜石")
        if _durable_pick(state) is None:
            raise _obsidian_pick_env()
        before = state.count(OBSIDIAN)
        observed = mining_block(ex, pos)
        if bare(observed.get("name")) == OBSIDIAN:
            # An earlier pour can cool several of the observed source cells.
            if _ore_environment(ex, pos) == "dry":
                _remember_dry_obsidian(state, pos, "overworld")
                yield from _mine_cooled_source(ex, state, status, pos)
            else:
                deferred.append(pos)
        elif _lava_source(observed) and observe_lava_source(ex, state, pos):
            site = _cast_site(ex, status, pos)
            if site is None and (yield from build_lava_bank(ex, state, status, pos)):
                status = state.st
                site = _cast_site(ex, status, pos)
            if site is None:
                miss(pos)
                continue
            route, water = site
            stance = route[-1] if route else _cell(_pos(status))
            before_supply = _cell(_pos(state.st))
            if local_only:
                if not state.count("water_bucket"):
                    break
            else:
                yield from _ensure_cast_kit(ex, state)
            status = state.refresh_status(ex.client, max_age_s=0)
            if _cell(_pos(status)) != before_supply:
                if (site := _cast_site(ex, status, pos)) is None:
                    continue
                route, water = site
                stance = route[-1] if route else _cell(_pos(status))
            yield from _walk_to_cast_site(ex, state, status, route, lava_y=pos[1])
            health = status.get("health", 20)
            status = _cast_status(ex, state, stance, health)
            yield from sweep.collect(ex, state, status, excluded=(pos, water))
            status = _cast_status(ex, state, stance, health)
            if not safe_for_night_work(state, status, clear_dist=8.0, min_hp=8.0):
                continue
            if not (yield from plug_lava_flows(ex, state, status, pos)):
                miss(pos)
                continue
            status = _cast_status(ex, state, stance, health)
            if (not _cast_water_cells(ex, pos, (water,), force=True, allow_deep=True)
                    or not _can_pour(ex, status, pos, water)):
                if not local_only:
                    memo.cool_cast_anchor(pos, dimension="overworld", reason="浇铸前收水或倒水复核失败")
                continue
            remember_lava_stance(ex, state, status, pos, route=route)
            deep = mining_name(ex, _ground(pos), force=True) in _LAVA
            if deep:
                card_hit("C-1289", "已核验干岸和落水格，开始浇铸下覆岩浆的地表源格")
                if (yield from _pour_and_recover(ex, state, pos, water, status, mine_deep=True)):
                    yield from _pick_up_deep_cast(ex, state, pos, stance, health, before)
            elif (yield from _pour_and_recover(ex, state, pos, water, status)):
                card_hit("C-1077", "携双桶在地表岩浆源旁浇铸并收回水")
                if (yield from _wait_cast_drain(ex, pos)) == "dry":
                    _cast_status(ex, state, stance, health)
                    yield from _dig_obsidian(ex, state, pos, "overworld", dry=True, standing=stationary_lava_footing)
                else:
                    deferred.append(pos)
        if state.count(OBSIDIAN) >= goal_qty:
            return
        if state.count(OBSIDIAN) > before:
            yield from _return_to_cast_level(ex, state, _cell(_pos(status))[1])

    # A source that was still bordered by lava can become safe after casting its neighbor.
    for pos in deferred:
        if _ore_environment(ex, pos) != "dry":
            continue
        _remember_dry_obsidian(state, pos, "overworld")
        status = state.refresh_status(ex.client, max_age_s=0)
        if _dimension(status) != "overworld" or not _work_standing(ex, status):
            raise Replan("先确认主世界干燥承重格，再采已浇铸的黑曜石")
        before = state.count(OBSIDIAN)
        yield from _mine_cooled_source(ex, state, status, pos)
        if state.count(OBSIDIAN) > before:
            card_hit("C-591", "相邻岩浆凝固后补采此前不安全的黑曜石")
        if state.count(OBSIDIAN) >= goal_qty:
            return
        if state.count(OBSIDIAN) > before:
            yield from _return_to_cast_level(ex, state, _cell(_pos(status))[1])


def _remember_dry_obsidian(state, pos, dimension):
    if dimension == "overworld":
        memo_for(state).record_seen(OBSIDIAN, OBSIDIAN, pos, dimension="overworld")
        card_hit("C-1616", "现场复核干燥黑曜石，写入主世界台账")


def _mine_obsidian_cells(ex, state, goal_qty, dimension, cells, *, underground, remembered=False, dry_only=False):
    memo = memo_for(state)
    cooled = False
    dry_only = underground or dry_only
    frames = tuple(row.cells for row in memo.partial_portals(dimension=dimension))
    for pos in cells:
        if any(pos in frame for frame in frames):
            continue
        if not _durable_pick(state):
            raise _obsidian_pick_env()
        if remembered and not verify_or_deplete_memo_ore(
            ex, state, pos, expected_names=(OBSIDIAN,), category=OBSIDIAN, dimension=dimension,
        ):
            continue
        condition = _ore_environment(ex, pos)
        if condition == "dry" and not remembered:
            _remember_dry_obsidian(state, pos, dimension)
        if condition == "unsafe" or condition == "lava" and cooled:
            continue
        if dry_only and condition != "dry":
            continue
        status = state.refresh_status(ex.client, max_age_s=0)
        if underground and (_dimension(status) != dimension or not _work_standing(ex, status, force=True)):
            return
        route = _work_route(ex, status, pos)
        steps = False
        if route is None or not route and not _line_clear(ex, status, pos, wet=not dry_only):
            route = _work_target_route(ex, status, pos, wet=not dry_only, max_steps=_OBSIDIAN_RADIUS)
            steps = True
        if route is None:
            continue
        yield from _walk(ex, state, route, dimension, allow_steps=steps)
        if not _at_work_site(ex, state, dimension, pos, wet=not dry_only):
            continue
        condition = _ore_environment(ex, pos)
        if condition == "lava" and not cooled and not dry_only and (state.count("water_bucket") or state.count("bucket")):
            cooled = True
            if not (yield from _cool_ore(ex, state, pos, dimension)):
                continue
        elif condition not in (("dry",) if dry_only else ("dry", "wet")):
            continue
        if remembered:
            card_hit("C-1314", "台账黑曜石已实读并核验采面与干燥站位，直接开挖")
        yield from _dig_obsidian(ex, state, pos, dimension, dry=dry_only)
        if state.count(OBSIDIAN) >= goal_qty:
            return


def _work_target_stands(ex, status, target, *, wet, reach):
    stands = ((a, y + dy, b)
              for a, y, b in _neighbors(target) for dy in (0, 1, -1, 2, -2))
    return [p for p in sorted(stands, key=lambda p: eye_to_block_dist(status, p))
            if _near(_center(p), target, radius=reach)
            and _standable(ex, p, None)
            and _line_clear(ex, {**status, "pos": _center(p)}, target, wet=wet)]


def _work_target_route(ex, status, target, *, wet, reach=3.75, max_steps=_LOCAL_OBSIDIAN_ROUTE):
    from .nether_cast import dry_bank_routes

    start = _cell(_pos(status))
    stands = _work_target_stands(ex, status, target, wet=wet, reach=reach)
    if not stands:
        return None
    flat = _work_route_to(ex, start, (p for p in stands if p[1] == start[1]), max_steps=max_steps)
    if flat is not None:
        return flat
    found = next(dry_bank_routes(ex, start, stands, min_y=min(start[1], target[1] - 2),
                                 max_y=max(start[1], target[1] + 2), max_steps=max_steps,
                                 reserved={target, _above(target)}), None)
    return found[1] if found is not None else None


def _mine_nearby_obsidian(ex, state, goal_qty, dimension, *, underground=False, excluded=(), dry_only=False):
    if not _durable_pick(state):
        raise _obsidian_pick_env()
    found = scan_blocks(ex, state, OBSIDIAN, radius=_OBSIDIAN_RADIUS, limit=16)
    yield from _mine_obsidian_cells(ex, state, goal_qty, dimension, (
        pos for block in found["blocks"] if (pos := tuple(block["pos"])) not in excluded
    ), underground=underground, dry_only=dry_only)


def _local_memo_obsidian(memo, status):
    return (entry.pos for entry in memo.query(OBSIDIAN, origin=_pos(status))
            if entry.block == OBSIDIAN and _near(status, entry.pos, radius=_OBSIDIAN_RADIUS))


def mine_local_dry_obsidian(ex, state, goal_qty, *, underground):
    """Verify existing ore without fetching water or leaving the local work area."""
    local = list(islice(_local_memo_obsidian(memo_for(state), state.st), 16))
    yield from _mine_obsidian_cells(ex, state, goal_qty, "overworld", local, underground=underground,
                                    remembered=True, dry_only=True)
    if state.count(OBSIDIAN) < goal_qty:
        yield from _mine_nearby_obsidian(ex, state, goal_qty, "overworld", underground=underground,
                                        excluded=local, dry_only=True)


def _rescan_underground_obsidian(ex, state, goal_qty):
    if _obsidian_underground(ex, state):
        card_hit("C-1624", "地下岩浆路线复核后，从当前落脚点重查并开采已冷却黑曜石")
        yield from mine_local_dry_obsidian(ex, state, goal_qty, underground=True)


def _after_lava_approach(ex, state, goal_qty, approach):
    try:
        arrived = yield from approach
    except EnvBlocked as err:
        if err.missing_predicate != "deep_lava_route":
            raise
        yield from _rescan_underground_obsidian(ex, state, goal_qty)
        if state.count(OBSIDIAN) >= goal_qty:
            return False
        raise
    yield from _rescan_underground_obsidian(ex, state, goal_qty)
    return arrived


def _visit_underground_obsidian(ex, state, cells, goal_qty):
    join_cache = {}
    for pos in cells:
        status = state.st
        if not _obsidian_underground(ex, state) or not _near(status, pos, radius=_MINE_OBSIDIAN_RADIUS):
            continue
        if not _near(status, pos, radius=_OBSIDIAN_RADIUS):
            arrived = yield from walk_recorded_lava_route(ex, state, pos, join_cache=join_cache)
            if not arrived or not _near(state.st, pos, radius=_OBSIDIAN_RADIUS):
                continue
        card_hit("C-1624", "沿已记录干燥矿道走近 24–64 格内的台账黑曜石并复核矿面")
        yield from mine_local_dry_obsidian(ex, state, goal_qty, underground=True)
        if state.count(OBSIDIAN) >= goal_qty:
            return


def _approach_buried_memo_obsidian(ex, state, pos, check):
    check(state.st)
    if _near(state.st, pos, radius=_OBSIDIAN_RADIUS):
        return True
    card_hit("C-1626", "前往高差超过 16 格的台账黑曜石，先复走已记录矿道")
    yield from walk_recorded_lava_route(ex, state, pos, check_status=check)
    status = state.refresh_status(ex.client, max_age_s=0)
    check(status)
    if _near(status, pos, radius=_OBSIDIAN_RADIUS):
        return True

    here = _cell(_pos(status))
    if dist(here[::2], pos[::2]) > _OBSIDIAN_RADIUS:
        # Only this staging leg follows the surface; its endpoint is not the ore.
        yield from walk_to_landmark_anchor(
            ex, state, status, pos, label=OBSIDIAN, approach=(pos[0], here[1], pos[2]),
            surface=True, check_status=check, cool_on_failure=False,
        )
        status = state.refresh_status(ex.client, max_age_s=0)
        check(status)
        if _near(status, pos, radius=_OBSIDIAN_RADIUS):
            return True

    drop = _cell(_pos(status))[1] - pos[1]
    if not 0 < drop <= _MEMO_OBSIDIAN_HEIGHT or not _durable_pick(state):
        return False
    card_hit("C-1626", "旧矿道未到黑曜石作业范围，从干地开凿下行阶梯")
    tunnel = LavaTunnel.for_descent(ex, state, status, depth_limit=drop)
    try:
        arrival = yield from tunnel.approach(
            pos, lambda st, target: True if _line_clear(ex, st, target) else None,
        )
    except LavaTunnelMiss:
        return False
    return arrival is not None and _near(state.st, pos, radius=_OBSIDIAN_RADIUS)


def _visit_memo_obsidian(ex, state, cells, goal_qty):
    memo = memo_for(state)
    scope, epoch, hp, hurt = state.world_scope(), ex._preempt_epoch, state.hp, state.last_hurt_at

    def check(status):
        if (state.world_scope() != scope or ex._preempt_epoch != epoch or status.get("health", 20) < hp
                or state.last_hurt_at > hurt or state.safety_intent or not _grounded_status(status)):
            raise Replan("前往台账黑曜石途中未保持干燥落地或被打断")

    trips_left = _MAX_ANCHOR_CLUSTERS

    for pos in cells:
        status = state.refresh_status(ex.client, max_age_s=0)
        if not _durable_pick(state) or _obsidian_underground(ex, state):
            return
        if not _surface_memo_obsidian_in_range(status, pos):
            continue
        gap = _pos(status)[1] - pos[1]
        off_grade = abs(gap) > _SURFACE_OBSIDIAN_GRADE
        if not _near(status, pos, radius=_LOCAL_OBSIDIAN_ROUTE):
            if not trips_left:
                continue
            trips_left -= 1

            def final_stands(cur):
                if not off_grade and abs(cur[1] - pos[1]) > 6:
                    return []  # Follow the surface grade instead of a final hop across a cliff.
                return _work_target_stands(ex, {**status, "pos": cur}, pos, wet=True, reach=3.75)

            try:
                if gap > _SURFACE_OBSIDIAN_GRADE:
                    if not (yield from _approach_buried_memo_obsidian(ex, state, pos, check)):
                        raise LandmarkRouteBlocked(OBSIDIAN)
                    check(state.st)
                    yield from mine_local_dry_obsidian(ex, state, goal_qty, underground=True)
                    if state.count(OBSIDIAN) >= goal_qty:
                        return
                    continue
                yield from walk_to_landmark_anchor(
                    ex, state, status, pos, label=OBSIDIAN, surface=not off_grade,
                    follow_surface_grade=not off_grade, final_stands=final_stands,
                    check_status=check, cool_on_failure=False,
                )
            except (LandmarkRouteBlocked, NavRouteBlocked):
                memo.mark_unreachable(pos, category=OBSIDIAN, block=OBSIDIAN, reason="route_blocked")
                continue
        yield from _mine_obsidian_cells(ex, state, goal_qty, "overworld", (pos,),
                                        underground=False, remembered=True)
        if state.count(OBSIDIAN) >= goal_qty:
            return


def _obsidian_underground(ex, state):
    status = state.st
    return _dimension(status) == "overworld" and (
        lava_underground(state, ex) or underground_lava_site(ex, state, status)
    )


def mine_pool_portal_stock(ex, state, goal_qty, *, reserve_lava_for_frame=False):
    """Use only observed dry ore and nearby still lava; no supply expedition."""
    if (not _durable_pick(state) or not portal_igniter(state)
            or not safe_for_night_work(state, state.st, clear_dist=8.0, min_hp=8.0)):
        return
    memo = memo_for(state)
    underground = _obsidian_underground(ex, state)
    yield from mine_local_dry_obsidian(ex, state, goal_qty, underground=underground)
    if state.count(OBSIDIAN) >= goal_qty:
        return
    if reserve_lava_for_frame and not state.count(OBSIDIAN):
        card_hit("C-1616", "未找到可直接开采的门框材料，保留岩浆源给原地铸门")
        return
    found = scan_blocks(ex, state, "lava", radius=_OBSIDIAN_RADIUS, limit=_LAVA_LIMIT,
                        properties={"level": "0"}, verify=False)
    sources = tuple(pos for hit in found["blocks"] if _lava_source(hit)
                    and not memo.lava_cooling(pos := tuple(hit["pos"]))
                    and not memo.cast_anchor_cooling(pos))
    if len(sources) < goal_qty - state.count(OBSIDIAN):
        return
    if not state.count("water_bucket") and not (yield from _fetch_water(
        ex, state, "overworld", approach=True, allow_no_gain=True, mine_local=True, restore_stance=True,
    )):
        return
    card_hit("C-1616", "当前池边静止岩浆与已采黑曜石够补门框，就地凝固取料")
    sweep = GravelSweep(for_obsidian=True)
    if underground:
        yield from _cast_underground_obsidian(ex, state, goal_qty, sweep, local_only=True)
    else:
        yield from _cast_obsidian(ex, state, goal_qty, sweep, remembered=sources, local_only=True)


def _approach_surface_cast_lead(ex, state, pos):
    before = state.st
    scope, epoch, hurt = state.world_scope(), ex._preempt_epoch, state.last_hurt_at
    try:
        if (yield from goto_known_landmark_or_biome(
            ex, state, ("lava_source", "surface_lava"), only_anchor=pos, allow_excavate=False,
        )):
            card_hit("C-870", "近场黑曜石不足，抵达台账岩浆锚点后复扫浇铸")
            return True
        return False
    except (LandmarkRouteBlocked, NavRouteBlocked):
        pass
    except Replan as err:
        code, detail = failure(err)
        if (code not in NAV_FAIL_CODES + ("timeout", "read_timeout")
                or detail.get("dimension_changed") or detail.get("interrupted_by") or detail.get("cause")):
            raise
    # A failed final walk to the mapped cell can still land on dry ground within scan range.
    after = state.refresh_status(ex.client, max_age_s=0)
    if (state.world_scope() != scope or ex._preempt_epoch != epoch or state.last_hurt_at > hurt
            or after.get("health", 20) < before.get("health", 20)
            or state.safety_intent or state.get_active_escape()):
        raise Replan("前往台账岩浆途中受伤、切换世界或被抢占")
    if (_pos(after) and _cell(_pos(after)) != _cell(_pos(before))
            and eye_to_block_dist(after, pos) <= min(_LAVA_RADIUS, eye_to_block_dist(before, pos) - 1)
            and stationary_lava_footing(ex, after)
            and safe_for_night_work(state, after, clear_dist=8.0, min_hp=8.0)):
        card_hit("C-1397", "岩浆锚点未走到，但已抵达干燥近岸，复扫当前可用源格")
        return True
    return False


def _harvest_ruined_portal(ex, state, goal_qty):
    trip = yield from visit_ruined_portal(ex, state, need_frame=bool(_durable_pick(state)))
    if trip is None:
        return False
    if state.count(OBSIDIAN) >= goal_qty or not _durable_pick(state):
        return True
    # Start higher so removing a lower block doesn't destroy the upper block's safe drop floor.
    scan_limit = 32
    frame = trip.scan((OBSIDIAN,), scan_limit, radius=16)
    confirmed = len(frame) < scan_limit
    dug = False
    for pos in sorted(frame, key=lambda cell: -cell[1]):
        before = state.count(OBSIDIAN)
        if before >= goal_qty or not _durable_pick(state) or (not before and not empty_slot_count(state)):
            break
        if _ore_environment(ex, pos) != "dry":
            continue
        if not (yield from trip.approach(pos, 3.75)):
            confirmed = False
            continue
        yield from _dig_obsidian(ex, state, pos, "overworld", dry=True, check=trip.status)
        if state.count(OBSIDIAN) > before:
            card_hit("C-989", "废弃门残框黑曜石实收入包")
            dug = True
        else:
            confirmed = False
    else:
        # Digging may expose new frame blocks. Don't retire a site with a dry block still present.
        if confirmed and (not dug or not any(
            _ore_environment(ex, pos, force=True) == "dry"
            for pos in trip.scan((OBSIDIAN,), scan_limit, radius=16)
        )):
            memo_for(state).record_landmark(RUINED_PORTAL_LOOTED, trip.site.cell)
            card_hit("C-1104", "持钻石级镐检查后，废弃门框无剩余安全黑曜石")
    return True


def _harvest_obsidian(ex, state, goal_qty, dimension):
    underground = _obsidian_underground(ex, state)
    memo = memo_for(state)
    if not _durable_pick(state):
        # A cast cell can only be recovered with a diamond-tier pick, so the coarse
        # enter_the_nether check must stop trusting lava leads until the bag changes.
        if dimension == "overworld":
            _cool_cast_leads(state, reason="无钻石级镐，浇铸产物无法收取")
        raise _obsidian_pick_env()
    local, distant = [], []
    for entry in memo.query(OBSIDIAN, dimension=dimension, origin=_pos(state.st)):
        if entry.block != OBSIDIAN:
            continue
        status = state.st
        if (not underground and dimension == "overworld"
                and abs(_pos(status)[1] - entry.pos[1]) > _SURFACE_OBSIDIAN_GRADE
                and _surface_memo_obsidian_in_range(status, entry.pos)):
            distant.append(entry.pos)
        elif _near(status, entry.pos, radius=_OBSIDIAN_RADIUS):
            local.append(entry.pos)
        elif underground and _near(state.st, entry.pos, radius=_MINE_OBSIDIAN_RADIUS):
            distant.append(entry.pos)
        elif not underground and dimension == "overworld" and _surface_memo_obsidian_in_range(state.st, entry.pos):
            distant.append(entry.pos)
    local = dict.fromkeys(local[:16])
    yield from _mine_obsidian_cells(ex, state, goal_qty, dimension, local,
                                    underground=underground, remembered=True)
    if state.count(OBSIDIAN) >= goal_qty:
        return
    yield from _mine_nearby_obsidian(ex, state, goal_qty, dimension, underground=underground, excluded=local)
    if state.count(OBSIDIAN) >= goal_qty:
        return
    if underground and distant:
        if not local:
            yield from _visit_underground_obsidian(ex, state, distant[:4], goal_qty)
            if state.count(OBSIDIAN) >= goal_qty:
                return
        distant.clear()
    if distant and not state.count("water_bucket"):
        yield from _visit_memo_obsidian(ex, state, distant[:16], goal_qty)
        if state.count(OBSIDIAN) >= goal_qty:
            return
        distant.clear()
    if dimension == "overworld":
        sweep = GravelSweep(for_obsidian=True)
        tried = set()
        surface_failures = set()
        missed_surface_banks = []
        # A verified pool is cast before a distant memo haul: pour water, then dig the product.
        for pool in memo.lava_pools(dimension=dimension, origin=state.st)[:4]:
            if pool.stance is None:
                continue
            source = min((p for p in pool.sources
                          if p not in tried and not expedition_cooling(memo, p) and not memo.lava_cooling(p)),
                         key=lambda p: eye_to_block_dist(_center(pool.stance), p), default=None)
            if source is None:
                continue
            card_hit("C-1507", "有钻石镐先浇铸已验证岩浆岸，再考虑远处台账黑曜石")
            buried = pool.sky is False or pool.route_kind in ("mine", "stairs", "cave") or source[1] < SURFACE_LAVA_MIN_Y
            if buried:
                if not can_depart_for_memo_lava(ex, state, state.st):
                    continue
                if not state.count("water_bucket") and state.count("bucket") and not _obsidian_underground(ex, state):
                    yield from _require_cast_water(ex, state)
                    card_hit("C-1219", "沿已登记矿道下矿前已装好浇铸水桶")
            approach = visit_lava_bank(ex, state, pool, source)
            if buried or _obsidian_underground(ex, state):
                approach = _after_lava_approach(ex, state, goal_qty, approach)
            arrived = yield from approach
            if state.count(OBSIDIAN) >= goal_qty:
                return
            if not arrived:
                # The expedition fallback owns deep-route failures, including C-1218 bypasses.
                if not buried:
                    missed_surface_banks.append((pool.sources, source))
                continue
            card_hit("C-1232", "优先在台账已验证的岩浆岸边浇铸")
            if buried or _obsidian_underground(ex, state):
                yield from _cast_underground_obsidian(ex, state, goal_qty, sweep, source=source,
                                                     tried=tried, ledger_only=True)
            else:
                near_sources = (p for p in pool.sources if _near(state.st, p, radius=_LAVA_RADIUS))
                yield from _cast_obsidian(ex, state, goal_qty, sweep,
                                          remembered=tuple(islice(near_sources, _LAVA_LIMIT)),
                                          failures=surface_failures)
            if state.count(OBSIDIAN) >= goal_qty:
                return
    if distant:
        yield from _visit_memo_obsidian(ex, state, distant[:16], goal_qty)
        if state.count(OBSIDIAN) >= goal_qty:
            return
    searched = f"{_OBSIDIAN_RADIUS} 格露面矿点、同维度黑曜石台账，8 格内最多 3 个容器"
    if dimension == "overworld":
        underground = _obsidian_underground(ex, state)
        if underground:
            yield from _cast_underground_obsidian(ex, state, goal_qty, sweep, tried=tried)
        else:
            yield from _cast_obsidian(ex, state, goal_qty, sweep, failures=surface_failures)
            if state.count(OBSIDIAN) < goal_qty:
                yield from _cast_carried_obsidian(ex, state, goal_qty)
        if state.count(OBSIDIAN) >= goal_qty:
            return

        anchors = memo.lava_candidates(dimension=dimension, origin=state.st)
        pools = memo.lava_pools(dimension=dimension)
        covered = {p for pool in pools if pool.sky is False or pool.route_kind in ("mine", "stairs", "cave")
                   for p in (pool.sources or (pool.pos,))}
        deep = {p for p in anchors if p[1] < SURFACE_LAVA_MIN_Y or p in covered}
        pool_keys = {source: pool.pos for pool in pools for source in pool.sources}
        swept_surface = set()
        join_cache = {}
        for pos in anchors:  # Preserve source-first ordering across surface and buried leads.
            if pos in tried or memo.lava_cooling(pos) or memo.cast_anchor_cooling(pos):
                continue
            if pos in deep:
                if expedition_cooling(memo, pos) or not can_depart_for_memo_lava(ex, state, state.st):
                    continue
                if not state.count("water_bucket") and state.count("bucket") and not _obsidian_underground(ex, state):
                    yield from _require_cast_water(ex, state)
                    card_hit("C-1219", "沿已登记矿道下矿前已装好浇铸水桶")
                arrived = yield from _after_lava_approach(
                    ex, state, goal_qty, _reach_obsidian_route(ex, state, pos, sweep, join_cache=join_cache))
                if state.count(OBSIDIAN) >= goal_qty:
                    return
                if not arrived:
                    continue
                card_hit("C-1077", "近处不够，沿矿道到台账地下岩浆点复核")
                if state.count(OBSIDIAN) < goal_qty:
                    yield from _cast_underground_obsidian(ex, state, goal_qty, sweep, source=pos, tried=tried)
            elif (pool_keys.get(pos, pos) not in swept_surface
                  and not _obsidian_underground(ex, state) and not _near(state.st, pos, radius=8)
                  and not memo.is_blocked(pos, category="landmark", dimension=dimension)):
                yield from _ensure_cast_kit(ex, state)
                if not (yield from _approach_surface_cast_lead(ex, state, pos)):
                    memo.cool_cast_anchor(pos, dimension=dimension, reason="台账地表岩浆锚点路线未走到")
                    continue
                swept_surface.add(pool_keys.get(pos, pos))
                if pos in pool_keys and any(p not in pool_keys for p in deep):
                    card_hit("C-1616", "优先到已知静止源地表池，不先绕去无源矿道线索")
                if _obsidian_underground(ex, state):
                    yield from _cast_underground_obsidian(ex, state, goal_qty, sweep, tried=tried)
                else:
                    yield from _cast_obsidian(ex, state, goal_qty, sweep, failures=surface_failures)
                    if state.count(OBSIDIAN) < goal_qty:
                        yield from _cast_carried_obsidian(ex, state, goal_qty)
            if state.count(OBSIDIAN) >= goal_qty:
                return
        if (yield from _cast_expedition(ex, state, goal_qty, sweep, tried)):
            return
        for sources, source in missed_surface_banks:
            if surface_failures.isdisjoint(sources):
                memo.record_lava_failure(source, dimension=dimension)
        searched += f"，{_LAVA_RADIUS} 格露面岩浆源、台账和已记录矿道"
        if (any(expedition_cooling(memo, p) for p in deep)
                or any(pool.status == "bad" and (pool.pos[1] < SURFACE_LAVA_MIN_Y
                       or pool.sky is False or pool.route_kind in ("mine", "stairs", "cave"))
                       for pool in memo.lava_pools(dimension=dimension, include_unavailable=True))):
            raise EnvBlocked(f"地下岩浆路线暂在冷却，黑曜石实持 {state.count(OBSIDIAN)}/{goal_qty}",
                             missing_predicate="safe_obsidian_source", searched_volume=searched,
                             wake_on="cooldown", retry_after_s=30.0)
    raise EnvBlocked(f"安全来源耗尽，黑曜石实持 {state.count(OBSIDIAN)}/{goal_qty}",
                     missing_predicate="safe_obsidian_source",
                     searched_volume=searched,
                     wake_on="chunk_moved")


def _cast_carried_obsidian(ex, state, goal_qty):
    if not state.count("cobblestone"):
        return
    if state.count("lava_bucket") or any(
        _near(state.st, p, radius=12) for p in memo_for(state).lava_candidates(origin=state.st)
    ):
        from .nether_obsidian_cast import cast_obsidian_in_mold

        if state.count("lava_bucket") and not state.count("water_bucket"):
            yield from _ensure_cast_kit(ex, state)
        yield from cast_obsidian_in_mold(ex, state, goal_qty)


_GRAVEL_RADIUS = 32
_GRAVEL_LIMIT = 16


def _gravel_approach(ex, status, pos):
    start = _cell(_pos(status))
    if gravel_face(ex, status, pos):
        return []
    # Stay on observed dry ground, beside the column rather than underneath it.
    stands = [
        stand for stand in _neighbors((pos[0], start[1], pos[2]))
        if _near(_center(stand), pos, radius=3.75)
        and gravel_face(ex, {**status, "pos": _center(stand)}, pos)
    ]
    return _work_route_to(ex, start, stands, max_steps=2 * _GRAVEL_RADIUS)


def _gather_flint(ex, state, dimension, *, portal_only=False):
    if portal_igniter(state) is not None:
        return
    swept_portal = False
    if dimension == "overworld":
        swept_portal = (yield from visit_ruined_portal(ex, state)) is not None
        if swept_portal and (state.count("flint") or portal_igniter(state) is not None):
            return
    if portal_only:
        return  # One recorded site per supply attempt; ordinary crafting/mining can follow.
    rolls = yield from recycle_gravel(ex, state, dimension, remaining=_ROLLS)
    if has_ignition_material(state):
        return
    if not swept_portal:
        yield from _take_available(ex, state, "flint", 1, dimension)
    if has_ignition_material(state):
        return
    found = scan_blocks(ex, state, "gravel", radius=_GRAVEL_RADIUS, limit=_GRAVEL_LIMIT, verify=False)
    memo = memo_for(state)
    st = state.st
    candidates = {tuple(block["pos"]) for block in found["blocks"]}
    for pos in candidates:
        memo.record_seen("gravel", "gravel", pos, dimension=dimension)
    candidates.update(entry.pos for entry in memo.query("gravel", dimension=dimension, origin=st["pos"])
                      if eye_to_block_dist(st, entry.pos) <= _GRAVEL_RADIUS)
    attempts = _GRAVEL_LIMIT
    for pos in sorted(candidates, key=lambda p: (eye_to_block_dist(st, p), p))[:_GRAVEL_LIMIT]:
        status = state.refresh_status(ex.client, max_age_s=0)
        if mining_name(ex, pos, force=True) in AIR:
            memo.forget_seen("gravel", pos, dimension=dimension)
            continue
        route = _gravel_approach(ex, status, pos)
        if route is None:
            continue
        yield from _walk(ex, state, route, dimension)
        while attempts:
            status = state.refresh_status(ex.client, max_age_s=0)
            if not _work_standing(ex, status) or _dimension(status) != dimension:
                raise Replan("未确认安全的砾石作业站位")
            before = state.count("gravel")
            if not (yield from dig_gravel(ex, state, status, pos, purpose="gather_flint")):
                break
            attempts -= 1
            if state.count("flint"):
                card_hit("C-983", "32格内找到砾石堆挖出燧石")
                return
            if state.count("gravel") > before and rolls:
                rolls = yield from recycle_gravel(ex, state, dimension, remaining=rolls)
                if has_ignition_material(state):
                    return
            # A falling block may refill the same opening; re-read it, don't demand air.
            if mining_name(ex, pos, force=True) in AIR:
                memo.forget_seen("gravel", pos, dimension=dimension)
                break
        if not attempts:
            break
    if not rolls and state.count("gravel"):
        raise EnvBlocked("本轮已用完砾石刷燧石次数，下轮可继续",
                         missing_predicate="flint_drop", searched_volume="本轮最多 30 次随身砾石循环",
                         wake_on="cooldown", retry_after_s=15)
    raise EnvBlocked("有限范围内未见可安全取得的燧石",
                     missing_predicate="accessible_flint",
                     searched_volume="随身砾石，8 格内最多 3 个容器，32 格内最多 16 处露面或台账砾石",
                     wake_on="cell_or_inventory_changed")
