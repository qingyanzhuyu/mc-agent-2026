"""Bed and temporary workbench sites reachable from the sealed stance."""
from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import rec
from .camp_plan import is_protected_cell
from .field import place_block
from .items import AIR, bare, best_pickaxe
from .mine_return import _can_spend_planks, _plank_types
from .nav import overlaps_player_aabb
from .night_shelter import _box_neighbors, _can_dig_cell, _in_spawn_column, _known_box_solid, safe_for_night_work
from .recipes import craft_table_cooling
from .shelter_terrain import needs_dry_state, point_block_or_empty, shelter_blocks
from .shelter_work import _dig_face, _room, _seal_cells, require_shelter_worksite, shelter_crafting_table
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block
from .survival import _PLANKS, _SUPPORT, _above, _neighbors
from .survival_camp import (
    _bed_head, _bed_placement, _shelter_bed_cells, _sleep_window, prepare_shelter_bed_table, sleep_clearance,
)
from .world_memo import memo_for


def require_shelter_sleep(ex, state):
    st, info = require_shelter_worksite(ex, state)
    _sleep_window(st, state)
    if not state.is_in_sealed_shelter() or not safe_for_night_work(state, st, clear_dist=sleep_clearance(state)):
        raise Replan("封口内未确认八格敌怪净空及安全站位")
    return st, info


def _diggable(block, pick):
    if bare(block.get("name")) in AIR:
        return True, False
    if not _known_box_solid(block):
        return False, False
    return _can_dig_cell(block, has_pick=bool(pick), allow_planks=True)


def _recess_plan(ex, state, st, info):
    """Keep a full outer shell, leaving the original stance, roof and exit intact."""
    origin = block_cell(st["pos"])
    stance = {origin, _above(origin)}
    _, reserved = _room(info)
    if info["kind"] == "surface_box":
        # Only a side partition can be replaced by the farther shell.
        reserved.difference_update(_seal_cells(info))
        reserved.update(info.get("work_stations", {}).values())
        reserved.update(_above(p, dy) for p in info["exit_cells"] for dy in (-1, 0, 1, 2))
    reserved.add(tuple(info["cap"]))
    memo = memo_for(state)
    dim = info["dim"]
    spawn = memo.get_spawn(dimension=dim)
    plans = []
    for foot in _neighbors(origin):
        head = _bed_head(st, foot)
        if head is None or any(overlaps_player_aabb(st["pos"], p) for p in (foot, head)):
            continue
        # Upper blocks before lower; near column before far so the cuts stay in sight.
        cells = (_above(foot), foot, _above(head), head)
        if any(p in reserved or _in_spawn_column(p, spawn) or is_protected_cell(p)
               or memo.is_blocked(p, dimension=dim) for p in cells):
            continue
        shell = {p for cell in cells for p in _box_neighbors(cell)} - set(cells) - stance
        plans.append((cells, tuple(sorted(shell))))
    blocks = shelter_blocks(ex.client, (p for cells, shell in plans for p in (*cells, *shell)),
                            dimension=dim, force=True, needs_state=needs_dry_state, reason="shelter-bed-recess")
    pick = best_pickaxe(state)
    return next(((cells, shell) for cells, shell in plans
                 if all(_known_box_solid(blocks[p]) for p in shell)
                 and all(bare(blocks[_above(p, -1)].get("name")) in _SUPPORT for p in cells[1::2])
                 and all(_diggable(blocks[p], pick)[0] for p in cells)), None)


def _open_bed_recess(ex, state, st, info):
    cells = info.get("bed_recess_air")
    if not cells:
        plan = _recess_plan(ex, state, st, info)
        if plan is None:
            raise EnvBlocked("没有观察到保留外壁和出口的两格床位", missing_predicate="sealed_bed_space",
                             searched_volume="封口站位四侧及其外壁", wake_on="cell_or_inventory_changed")
        cells, shell = plan
        # Publish the replacement seal before the first cut so interruption preserves its checks.
        state.set_sealed_shelter({**info, "bed_recess_air": cells, "bed_recess_shell": shell})
    for cell in cells:
        st, info = require_shelter_sleep(ex, state)
        block = point_block_or_empty(ex, cell, force=True)
        if bare(block.get("name")) in AIR:
            continue
        pick = best_pickaxe(state)
        ok, needs_pick = _diggable(block, pick)
        if not ok or is_protected_cell(cell) or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
            raise Replan("床龛侧壁不可安全原地开挖")
        if needs_pick and bare((state.inventory.get("held") or {}).get("name")) != pick:
            yield rec("equip", ex.equip(pick, "hand", stop_on=("hurt", "death")), item=pick)
            st, info = require_shelter_sleep(ex, state)
            if (_diggable(point_block_or_empty(ex, cell, force=True), pick) != (True, True)
                    or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH)):
                raise Replan("床龛开挖目标已变化")
        card_hit("C-679", "确认外壁、顶板及出口仍封闭，原地扩凿床龛")
        yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=needs_pick)
    return tuple(cells[1::2])


def prepare_shelter_bed_site(ex, state, *, needs_table, pair):
    """Confirm a covered pair and, if needed, borrow its foot cell as a workbench."""
    def require():
        return require_shelter_sleep(ex, state)

    st, info = require()
    if needs_table and (temp := info.get("bed_table")) is not None:
        if (bare(point_block_or_empty(ex, temp, force=True).get("name")) == "crafting_table"
                and not craft_table_cooling(state, temp)
                and can_reach_block(ex, st, temp, reach=STATION_EYE_REACH)):
            cells = info.get("bed_recess_air")
            return pair or (tuple(cells[1::2]) if cells else (temp, _bed_head(st, temp))), temp
        yield from clear_shelter_bed_table(ex, state)
        st, info = require()
    table = shelter_crafting_table(ex, state, st) if needs_table else None
    if needs_table:
        info = state.get_sealed_shelter()
    place_table = needs_table and table is None
    if place_table and not state.count("crafting_table"):
        if (not _can_spend_planks(tuple(map(state.count, _PLANKS)), (4, 3)) and max(_plank_types(state)) < 7):
            raise EnvBlocked("床需三块木板；无室内工作台时合台另需四块", missing_predicate="bed_and_table_planks",
                             searched_volume="当前背包和封口内工位", wake_on="cell_or_inventory_changed")
    if not needs_table and info.get("bed_table") is not None:
        yield from clear_shelter_bed_table(ex, state)
        st, info = require()
    if pair is None:
        if info["kind"] in ("spawn_shelter", "mine"):
            interior = _shelter_bed_cells(info)
            pair = _bed_placement(ex, st, accepts=lambda foot, head: foot in interior and head in interior, air_only=True)
        else:
            pair = yield from _open_bed_recess(ex, state, st, info)
            st, _ = require()
    foot, head = _bed_placement(ex, st, pair=pair, air_only=True)
    if not place_table:
        return (foot, head), table
    if not state.count("crafting_table"):
        yield from prepare_shelter_bed_table(ex, state, check_safety=require)

    def check(_):
        stance, current = require()
        if (is_protected_cell(foot) or foot in current.get("exit_cells", ())
                or not can_reach_block(ex, stance, foot, reach=STATION_EYE_REACH)):
            raise Replan("封口内临时工作台位已不可安全放置")

    def remember(cell, _):
        current = state.get_sealed_shelter()
        if current is None:
            raise Replan("放台后已离开封口避难所")
        state.set_sealed_shelter({**current, "bed_table": cell})
        card_hit("C-679", "用床脚格临时放台，合床后腾还床位")

    yield from place_block(ex, state, "crafting_table", foot, check_status=check, on_confirmed=remember)
    return (foot, head), foot


def clear_shelter_bed_table(ex, state):
    if (cell := (state.get_sealed_shelter() or {}).get("bed_table")) is None:
        return
    st, info = require_shelter_sleep(ex, state)
    name = bare(point_block_or_empty(ex, cell, force=True).get("name"))
    if name == "crafting_table":
        if is_protected_cell(cell) or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
            raise Replan("封口内无法安全拆除临时工作台")
        # §4.2: Do not send automatic collection toward the dropped item.
        yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=False)
        _, info = require_shelter_sleep(ex, state)
        name = bare(point_block_or_empty(ex, cell, force=True).get("name"))
    if name not in AIR:
        raise Replan("临时工作台位未确认净空")
    memo_for(state).remove_station("crafting_table", cell, dimension=info["dim"], exact=True)
    if (stations := info.get("work_stations")) and stations.get("crafting_table") == cell:
        del stations["crafting_table"]
    del info["bed_table"]
    state.set_sealed_shelter(info)
