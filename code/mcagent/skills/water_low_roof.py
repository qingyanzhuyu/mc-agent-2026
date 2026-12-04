"""Bounded terrain repair for a shallow water cell blocked by a low ceiling."""
from __future__ import annotations

import math
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError, _is_falling_block
from ..runtime import Replan
from . import nav_control
from .action_cell_backoff import cell_action_blocked
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .camp_plan import is_protected_cell
from .items import bare, best_pickaxe, is_safe_solid_floor
from .sightline import block_cell, can_reach_block
from .terrain_scan import WATERLOGGABLE_OR_SNOW_PROPS, terrain_blocks
from .tunnel_seal import protected_tunnel_seal
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

_FAILURES = WeakKeyDictionary()
_FAILURE_LIMIT = 3
_STOP = ("hurt", "death")
_NOTCH_BLOCKS = {"grass_block", "dirt", "stone"}
_DIG_REJECTIONS = {"dig_unconfirmed", "nothing_to_dig", "out_of_reach", "protected_region", "undiggable"}


def shore_failure_site(state, st):
    pos = st.get("pos")
    if st.get("in_water") is True and pos and st.get("alive") and not st.get("dimension_changing"):
        return state.world_scope(), state.connection_epoch, block_cell(pos)
    return None


def repeated_shore_failure(state, start, st, *, failed):
    if not failed or start is None or start != shore_failure_site(state, st):
        _FAILURES.pop(state, None)
        return False
    site, count = _FAILURES.get(state, (None, 0))
    count = min(_FAILURE_LIMIT, count + 1) if site == start else 1
    _FAILURES[state] = start, count
    return count == _FAILURE_LIMIT


def _up(cell, dy=1):
    x, y, z = cell
    return x, y + dy, z


def _name(block):
    if (block.get("properties") or {}).get("waterlogged") in (True, "true"):
        return ""
    return bare(block.get("name"))


def _solid(name):
    info = BLOCK_TABLE.get(name)
    return bool(info and info.collision == "block" and not info.fluid)


def _safe(name, *, water=False):
    info = BLOCK_TABLE.get(name)
    return bool(info and not info.danger and name != "void_air"
                and (not info.fluid or (water and nav_control.is_water_block(name))))


def _floor(name):
    return _safe(name) and nav_control._full(name) and is_safe_solid_floor(name)


def _local_blocks(ex, dim, cells):
    return terrain_blocks(ex.client, cells, dimension=dim, force=True, opaque=False,
                          need_props=WATERLOGGABLE_OR_SNOW_PROPS, reason="低顶水格开口前后复核方块与流体")


def _edit_neighbors(cell):
    x, y, z = cell
    return (cell, _up(cell), _up(cell, -1), *((x + dx, y, z + dz) for dx, dz in nav_control._CARDINAL))


def _lane(ex, pos, dest, names, protected, *, jump):
    """Validate the same swept lane before the edit (projected) and before pressing."""
    target = (dest[0] + 0.5, dest[1], dest[2] + 0.5)
    dx, dz, dist = nav_control._unit(pos, target)
    reach = dist + 0.15
    start = block_cell(pos)
    if (dest[1] != start[1] + int(jump)
            or abs(start[0] - dest[0]) + abs(start[2] - dest[2]) != 1 or protected(dest)
            or not nav_control._guard(ex, pos, dx, dz, reach, landing=dest if jump else None,
                                      swim=True, jump=jump, protected_fn=protected, seen=names.copy(), snapshot={})):
        return None
    return math.atan2(-dx, -dz)


def try_low_roof_exit(ex, state, st, *, protected_fn=is_protected_cell):
    """None: no low-roof case. False: still not confirmed ashore. True: verified dry."""
    if not nav_control.available(ex) or (site := shore_failure_site(state, st)) is None:
        return None
    scope, connection, origin = site
    dim = scope[0]
    if dim != "overworld":
        return None
    x, y, z = origin
    banks = [(x + dx, y, z + dz) for dx, dz in nav_control._CARDINAL]
    roof_cells = [_up(cell, 2) for cell in (origin, *banks)]
    evidence = _local_blocks(ex, dim, (*roof_cells, *banks, *(_up(b) for b in banks)))
    names = {cell: _name(block) for cell, block in evidence.items()}
    if not (_solid(names[roof_cells[0]]) or any(
        _solid(names[roof]) and _floor(names[bank]) and names[_up(bank)] in nav_control._OPEN
        for bank, roof in zip(banks, roof_cells[1:])
    )):
        return None

    memo = memo_for(state)
    seal = protected_tunnel_seal(state)
    damage = state.damage_epoch

    def protected(cell):
        return (protected_fn(cell) or memo.is_blocked(cell) or memo.is_near_void_edge(cell, margin=3)
                or (seal is not None and tuple(cell) in seal.cells))

    def check(latest):
        st_pos = latest.get("pos")
        if (state.world_scope() != scope or state.connection_epoch != connection or state.damage_epoch != damage
                or not latest.get("alive") or not latest.get("ready") or not st_pos
                or any(latest.get(flag) for flag in ("in_lava", "on_fire", "in_vehicle", "dimension_changing"))
                or state.in_safe_mode or state.get_in_wall() or state.get_support().get("risk")):
            raise Replan("低顶水格脱困期间安全状态已变化")
        return block_cell(st_pos)

    def fresh():
        latest = state.refresh_status(ex.client, max_age_s=0)
        return latest, check(latest)

    def check_takeoff():
        latest = state.snapshot()
        cell = check(latest)
        if (latest.get("in_water") is not True or protected(cell)
                or cell != block_cell(st["pos"]) or math.dist(st["pos"], latest["pos"]) > 0.15):
            raise Replan("低顶水格脱困的起步位置已变化")

    def observe(bank, inland):
        candidates = (_up(origin, 2), _up(bank, 2), bank)
        return _local_blocks(ex, dim, (
            *((a, h, b) for a, _, b in (origin, bank, inland) for h in range(y - 1, y + 4)),
            *(p for cell in candidates for p in _edit_neighbors(cell)),
        ))

    rejected = set()

    def safe_neighbors(cell, names, *, notch):
        return (not _is_falling_block(names[_up(cell)])
                and all(_safe(names[p], water=notch and p[1] == y) for p in _edit_neighbors(cell)))

    def cuttable(cell, blocks, names, *, notch):
        block = blocks[cell]
        name = names[cell]
        return (cell not in rejected and not protected(cell) and not cell_action_blocked(state, "dig", cell)
                and _safe(name) and _solid(name) and BLOCK_TABLE[name].diggable and not _is_falling_block(name)
                and block.get("diggable") is not False
                and safe_neighbors(cell, names, notch=notch)
                and can_reach_block(ex, st, cell, passable=nav_control._SWIM_CLEAR,
                                    reject_waterlogged=True, cache=blocks))

    def cut(cell, *, notch):
        state.refresh_inventory(ex.client)
        tool = best_pickaxe(state) or "hand"
        check_takeoff()
        card_hit("C-1408", "挖开同高岸口" if notch else "清除水格或登岸路径的低顶板")
        try:
            result = ex.dig(list(cell), collect=False, tool=tool, stop_on=_STOP, retries=0)
        except (ApiError, Replan) as err:
            code, details = failure(err)
            if code not in _DIG_REJECTIONS or details.get("interrupted_by") or details.get("dimension_changed") or "抢占" in str(err):
                raise
            rejected.add(cell)
            yield rec("dig", pos=cell, collect=False, tool=tool, error_code=code)
            return False
        yield rec("dig", result, pos=cell, collect=False, tool=tool)
        if result.get("interrupted_by") or result.get("dimension_changed"):
            raise Replan("低顶水格开口被打断")
        voxel_cache_for(state).invalidate(cell, dimension=dim)
        return True

    def cross(dest, yaw, *, jump):
        check_takeoff()
        if not (yield from nav_control._pulse(ex, "low_roof_shore" if jump else "low_roof_level_exit",
                                              forward=True, jump=jump, yaw=yaw, ms=500, stop_on=_STOP)):
            return False
        yield from nav_control._release(ex)
        after, _ = nav_control._after_jump(ex, state, st["pos"])
        arrived = check(after)
        if arrived != origin or after.get("in_water") is False:
            _FAILURES.pop(state, None)
        return arrived == dest and not protected(dest) and nav_control.on_dry_ground(ex, after)

    missed_bank = False

    for bank in banks:
        inland = (2 * bank[0] - x, y, 2 * bank[2] - z)
        opened_roofs = set()
        # At most the two y+2 obstructions, then one control attempt or one notch.
        for _ in range(3):
            st, current = fresh()
            if current != origin or st.get("in_water") is not True or protected(origin):
                return False
            blocks = observe(bank, inland)
            names = {cell: _name(block) for cell, block in blocks.items()}
            if any(names[p] not in nav_control._OPEN or not safe_neighbors(p, names, notch=False)
                   for p in opened_roofs):
                return False
            if not (nav_control.is_water_block(names[origin]) and _floor(names[_up(origin, -1)])
                    and _floor(names[bank])):
                break
            roofs = [p for p in (_up(origin, 2), _up(bank, 2)) if _solid(names[p])]
            raised = _up(bank)
            if all(cuttable(p, blocks, names, notch=False) for p in roofs):
                projected = names | dict.fromkeys(roofs, "air")
                if (yaw := _lane(ex, st["pos"], raised, projected, protected, jump=True)) is not None:
                    if not roofs:
                        if missed_bank:
                            card_hit("C-1408", "前一次短控仍在水中，改试另一侧已核验的岸")
                        if (yield from cross(raised, yaw, jump=True)):
                            return True
                        missed_bank = True
                        break
                    if (yield from cut(roofs[0], notch=False)):
                        rejected.add(roofs[0])  # An unchanged receipt must not reissue the dig.
                        opened_roofs.add(roofs[0])
                    continue
            if (not roofs or names[bank] not in _NOTCH_BLOCKS or not _floor(names[_up(bank, -1)])
                    or names[_up(bank)] not in nav_control._OPEN or not cuttable(bank, blocks, names, notch=True)
                    or _lane(ex, st["pos"], bank, names | {bank: "air"}, protected, jump=False) is None):
                break
            if not (yield from cut(bank, notch=True)):
                break
            st, current = fresh()
            if current != origin or st.get("in_water") is not True or protected(origin):
                return False
            blocks = observe(bank, inland)
            names = {cell: _name(block) for cell, block in blocks.items()}
            if (not _floor(names[_up(bank, -1)]) or names[bank] not in nav_control._SWIM_CLEAR
                    or not safe_neighbors(bank, names, notch=True)
                    or (yaw := _lane(ex, st["pos"], bank, names, protected, jump=False)) is None):
                break
            # Adjacent source water can flood the cut. Only enter it if there is
            # a proven continuation onto a dry, supported inland tread.
            if nav_control.is_water_block(names[bank]):
                tread = _up(inland)
                center = (bank[0] + 0.5, y, bank[2] + 0.5)
                if not _floor(names[inland]) or _lane(ex, center, tread, names, protected, jump=True) is None:
                    break
            if (yield from cross(bank, yaw, jump=False)):
                return True
            st, current = fresh()
            if current == bank and st.get("in_water") is True and not protected(bank):
                names = {cell: _name(block) for cell, block in observe(bank, inland).items()}
                if (_floor(names[inland]) and (yaw := _lane(ex, st["pos"], _up(inland), names,
                                                           protected, jump=True)) is not None):
                    card_hit("C-1408", "岸口回灌后从齐平水格改登内侧干地")
                    return (yield from cross(_up(inland), yaw, jump=True))
                return False
            break
    return False
