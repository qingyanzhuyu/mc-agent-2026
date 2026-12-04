"""Harvest Nether glowstone from observed dry terrain without auto-approach or auto-pickup."""
from __future__ import annotations

from time import sleep

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .field import _cell, _drop_name, _observed_block, scan_blocks, scan_entities
from .items import AIR, SkillTerrain, bare
from .nether_site import CARDINAL, FLUID, GRAVITY, SOLID, _approach, _center, _dimension, _stable, _standing, _walk
from .observations import refresh_inventory
from .ore_ledger import _dry_edge, _walk_edge
from .recipes import craft_recipe
from .shelter_repair import local_failure
from .sightline import can_reach_block, eye_to_block_dist
from .terrain_scan import OCCLUDED
from .voxel_cache import track_local_mutation

_AIR = AIR - {"void_air"}
_HAZARDS = FLUID | {"", "unknown", "flowing_lava", "flowing_water", "magma_block", "fire", "soul_fire",
                    "void_air", "campfire", "soul_campfire", "nether_portal", "powder_snow"}
_OVERHEAD_HAZARDS = _HAZARDS | GRAVITY
_DRY_COLUMN = _AIR | {"glowstone"}
_RADIUS = 32
_LIMIT = 40
_REACH = 4.2  # Stay inside even the local bridge's dig auto-approach threshold.
_STOP_ON = ("hurt", "death")


def _dry_landing_area(terrain, x, y, z, top):
    for dx, dz in CARDINAL:
        nx, nz = x + dx, z + dz
        # A one-block step beside the drop is fine; a cliff or fluid is not.
        floor = terrain.geometry_name((nx, y - 1, nz))
        if floor in _AIR:
            floor = terrain.geometry_name((nx, y - 2, nz))
        if floor != OCCLUDED and floor not in SOLID and not floor.endswith("_ore"):
            return False
        if any(terrain.geometry_name((nx, h, nz)) in _HAZARDS for h in range(y, top + 1)):
            return False
    return True


def _safe_drop_site(ex, pos, y):
    x, by, z = pos
    if not 0 <= by - y <= 4 or not _stable(ex, (x, y - 1, z)):
        return False
    top = max(y + 1, by)
    sides = [(x + dx, h, z + dz) for dx, dz in CARDINAL for h in range(y - 2, top + 1)]
    vertical = [(x, h, z) for h in range(y, by)]
    above = (x, by + 1, z)
    terrain = SkillTerrain(ex, (*sides, *vertical, above), fresh=True)
    return (terrain.geometry_name(above) not in _OVERHEAD_HAZARDS
            and all(terrain.name(cell) in _DRY_COLUMN for cell in vertical)
            and _dry_landing_area(terrain, x, y, z, top))


def _safe_stance(ex, state, check_status):
    st = state.refresh_status(ex.client, max_age_s=0)
    check_status(st)
    if not _standing(ex, st):
        raise Replan("采萤石前未确认干燥落脚和承重")
    return st


def _lower_route(ex, st, pos):
    """Reach a dry pickup tier by at most two cardinal, single-block descents."""
    start = st["pos"]
    y = _cell(start)[1]
    tiers = {h for h in (y - 1, y - 2) if _safe_drop_site(ex, pos, h)}
    if not tiers:
        return None

    def descend(src):
        x, h, z = _cell(src)
        h -= 1
        for dx, dz in CARDINAL:
            dest = tuple(_center((x + dx, h, z + dz)))
            if _dry_edge(ex, src, dest, {}, single_step=True) is None:
                continue
            if h in tiers and can_reach_block(ex, {**st, "pos": dest}, pos, reach=_REACH,
                                              passable=_AIR, reject_waterlogged=True):
                return (dest,)
            if h - 1 in tiers and (route := descend(dest)):
                return (dest, *route)
        return None

    return descend(start)


def _pick_up(ex, state, check_status, available):
    # Item entities may still be airborne or have pickup delay right after a break.
    attempted = set()
    for delay in (0.0, 0.25, 0.45):
        if delay:
            sleep(delay)
        st = _safe_stance(ex, state, check_status)
        refresh_inventory(ex, state)
        if _material_units(state) > available:
            return
        scan = scan_entities(ex, state, "item", radius=6)
        if not scan["ready"]:
            raise Replan("下界未就绪，停止拾取萤石")
        start = _cell(st["pos"])
        for drop in scan["entities"]:
            if _drop_name(drop) not in ("glowstone_dust", "glowstone"):
                continue
            cell = _cell(drop["pos"])
            if cell in attempted or not (route := _approach(ex, start, cell)):
                continue
            if not _safe_drop_site(ex, cell, start[1]):
                continue
            attempted.add(cell)
            yield from _walk(ex, state, route, _dimension(st))
            refresh_inventory(ex, state)
            if _material_units(state) > available:
                return
            break


def _material_units(state):
    return 4 * state.count("glowstone") + state.count("glowstone_dust")


def _compact(ex, state, goal, check_request):
    have = state.count("glowstone")
    craft_to = min(goal, have + state.count("glowstone_dust") // 4)
    if craft_to > have:
        card_hit("C-618", "重生锚补料：萤石粉四合一")
        yield from craft_recipe(ex, state, "glowstone", goal_qty=craft_to, allow_slot_clear=False,
                                check_request=check_request)


def supply_glowstone(ex, state, goal, *, check_status):
    """Prepare total carried blocks, keeping existing dust and actual pickups in the budget."""
    def check_request():
        check_status(state.refresh_status(ex.client, max_age_s=0))

    yield from _compact(ex, state, goal, check_request)
    if state.count("glowstone") >= goal:
        return
    scan = scan_blocks(ex, state, "glowstone", radius=_RADIUS, limit=_LIMIT,
                       skill_name="charge_respawn_anchor", verify=False)
    if not scan["ready"]:
        raise Replan("下界未就绪，停止寻找萤石")
    st = _safe_stance(ex, state, check_status)
    for block in sorted(scan["blocks"], key=lambda block: eye_to_block_dist(st, block["pos"])):
        pos = _cell(block["pos"])
        st = _safe_stance(ex, state, check_status)
        y = _cell(st["pos"])[1]
        if -2 <= pos[1] - y < 0:
            route = _lower_route(ex, st, pos)
            if route is None:
                continue
            src = tuple(st["pos"])
            scope, epoch = state.world_scope(), ex._preempt_epoch
            dim = bare(st.get("dimension"))
            for dest in route:
                if (yield from _walk_edge(ex, state, src, dest, dim=dim, scope=scope, epoch=epoch,
                                          single_step=True, reason="glowstone_lower_ledge")) is None:
                    raise Replan("未能走到已核验的萤石下阶")
                card_hit("C-618", "沿已核验干燥下阶接近低位萤石")
                src = dest
            st = _safe_stance(ex, state, check_status)
            y = _cell(st["pos"])[1]
        if not _safe_drop_site(ex, pos, y):
            continue
        if not can_reach_block(ex, st, pos, reach=_REACH, passable=_AIR, reject_waterlogged=True):
            start = _cell(st["pos"])
            for dx, dz in CARDINAL:
                stand = (pos[0] + dx, y, pos[2] + dz)
                if not (route := _approach(ex, start, stand)):
                    continue
                if not can_reach_block(ex, {**st, "pos": _center(stand)}, pos, reach=_REACH,
                                       passable=_AIR, reject_waterlogged=True):
                    continue
                yield from _walk(ex, state, route, _dimension(st))
                st = _safe_stance(ex, state, check_status)
                break
            else:
                continue
            if (not _safe_drop_site(ex, pos, y)
                    or not can_reach_block(ex, st, pos, reach=_REACH, passable=_AIR, reject_waterlogged=True)):
                continue
        if bare(_observed_block(ex, pos, force=True).get("name")) != "glowstone":
            continue
        fresh = _safe_stance(ex, state, check_status)
        if fresh["pos"] != st["pos"] and (
            _cell(fresh["pos"])[1] != y
            or not can_reach_block(ex, fresh, pos, reach=_REACH, passable=_AIR, reject_waterlogged=True)
        ):
            continue
        card_hit("C-618", "重生锚补料：从已核实的干地开采可达萤石")
        available = _material_units(state)
        try:
            with track_local_mutation(ex, state, pos, dimension=state.world_scope()[0]):
                receipt = ex.dig(pos, collect=False, retries=0, stop_on=_STOP_ON)
        except Replan as exc:
            if not local_failure(exc, ("protected_region", "dig_unconfirmed", "nothing_to_dig", "out_of_reach")):
                raise
            yield rec("dig", pos=pos, error_code=failure(exc)[0])
            continue
        yield rec("dig", receipt, pos=pos, collect=False)
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("采萤石期间动作中断或切换维度")
        yield from _pick_up(ex, state, check_status, available)
        if _material_units(state) >= 4 * goal:
            yield from _compact(ex, state, goal, check_request)
            return
    yield from _compact(ex, state, goal, check_request)
    raise EnvBlocked(f"已核实的干地萤石不足（现有 {state.count('glowstone')}/{goal} 块）",
                     missing_predicate="safe_glowstone", searched_volume=f"半径 {_RADIUS} 格、至多 {_LIMIT} 个候选",
                     wake_on="chunk_moved")
