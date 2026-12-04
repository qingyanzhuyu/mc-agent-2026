"""Prepare a bed bay from inside the seal, without pathing out of the shelter."""
from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import rec
from .camp_plan import is_protected_cell
from .field import place_block
from .items import AIR, bare, best_pickaxe
from .mine_return import _make_local_planks, _plank_stock
from .nav import overlaps_player_aabb
from .night_shelter import _can_dig_cell, _in_spawn_column, _known_box_solid, safe_for_night_work
from .recipes import craft_recipe
from .shelter_terrain import needs_dry_state, point_block_or_empty, shelter_blocks
from .shelter_work import (
    _dig_face, _neighbors as faces, _room, _seal_cells, observe_shelter_stations, require_shelter_worksite,
)
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, can_reach_block
from .survival import _SUPPORT, _above, _cell, _neighbors, _plank_plan
from .survival_camp import _bed_head, _bed_placement, _sleep_window, sleep_clearance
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
    """Keep the original stance; the gateway aims past the bed foot toward its head."""
    origin = _cell(st["pos"])
    interior = {origin, _above(origin)}
    _, reserved = _room(info)
    # A surface-box side wall can become an interior partition, never its exit or cap.
    if info["kind"] == "surface_box":
        reserved.difference_update(_seal_cells(info))
        reserved.update(info.get("work_stations", {}).values())
        reserved.update(_above(p, dy) for p in info.get("exit_cells", ()) for dy in (-1, 0, 1, 2))
    reserved.add(tuple(info["cap"]))
    memo = memo_for(state)
    dim = info["dim"]
    spawn = memo.get_spawn(dimension=dim)
    plans = []
    for foot in _neighbors(origin):
        head = _bed_head(st, foot)
        if head is None or head in interior:
            continue
        if any(overlaps_player_aabb(st["pos"], p) for p in (foot, head)):
            continue
        # Remove the nearer column before the farther column, heads before feet.
        cells = (_above(foot), foot, _above(head), head)
        if any(p in reserved or _in_spawn_column(p, spawn) or is_protected_cell(p)
               or memo.is_blocked(p, dimension=dim) for p in cells):
            continue
        shell = {p for cell in cells for p in faces(cell)} - set(cells) - interior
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
        plan = None if info["kind"] == "spawn_shelter" else _recess_plan(ex, state, st, info)
        if plan is None:
            raise EnvBlocked("没有观察到保留外壁和出口的两格床位", missing_predicate="sealed_bed_space",
                             searched_volume="封口站位四侧及其外壁", wake_on="cell_or_inventory_changed")
        cells, shell = plan
        # Register the replacement shell before cutting; even an interrupted cut stays enclosed.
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
        card_hit("C-679", "保留顶板、外壁及出口，原地扩出床位")
        yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=needs_pick)


def prepare_shelter_bed_site(ex, state, *, needs_table):
    st, info = require_shelter_sleep(ex, state)

    def require():
        return require_shelter_sleep(ex, state)

    if (temp := info.get("bed_table")) is not None:
        if bare(point_block_or_empty(ex, temp, force=True).get("name")) == "crafting_table":
            if needs_table:
                state.set_sealed_shelter({**info, "work_stations": {**info.get("work_stations", {}), "crafting_table": temp}})
            return
    if needs_table:
        info = observe_shelter_stations(ex, state, st, info, {"crafting_table"})
    place_table = needs_table and "crafting_table" not in info.get("work_stations", {})
    if place_table and not state.count("crafting_table") and _plank_stock(state, include_inputs=True) < 7:
        raise EnvBlocked("床需要三块木板；此处没有工作台，合台另需四块", missing_predicate="bed_and_table_planks",
                         searched_volume="当前背包和封口内可达工作台", wake_on="cell_or_inventory_changed")
    try:
        foot, _ = _bed_placement(ex, st, sheltered=True)
    except EnvBlocked:
        yield from _open_bed_recess(ex, state, st, info)
        st, _ = require()
        foot, _ = _bed_placement(ex, st, sheltered=True)
    if not place_table:
        return
    if not state.count("crafting_table"):
        yield from _make_local_planks(ex, state, 7)
        require()
        if not _plank_plan(state, 7):
            raise Replan("未核实床和工作台合计所需的七块木板")
        yield from craft_recipe(ex, state, "crafting_table", check_request=require)

    def check(_):
        stance, current = require()
        if (is_protected_cell(foot) or foot in current.get("exit_cells", ())
                or not can_reach_block(ex, stance, foot, reach=STATION_EYE_REACH)):
            raise Replan("封口内临时工作台位已不可安全放置")

    def remember(cell, _):
        if (current := state.get_sealed_shelter()) is None:
            raise Replan("放台后已离开封口避难所")
        state.set_sealed_shelter({**current, "bed_table": cell,
                                  "work_stations": {**current.get("work_stations", {}), "crafting_table": cell}})
        card_hit("C-679", "放台借用床脚格，合床后腾还床位")

    yield from place_block(ex, state, "crafting_table", foot, check_status=check, on_confirmed=remember)


def clear_shelter_bed_table(ex, state):
    if (cell := (state.get_sealed_shelter() or {}).get("bed_table")) is None:
        return
    st, info = require_shelter_sleep(ex, state)
    name = bare(point_block_or_empty(ex, cell, force=True).get("name"))
    if name == "crafting_table":
        if is_protected_cell(cell) or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
            raise Replan("封口内无法安全拆除临时工作台")
        # §4.2 collect may path toward drops. Leave the drop rather than leave the stance.
        yield from _dig_face(ex, state, info, cell, collect=False, needs_pick=False)
        _, info = require_shelter_sleep(ex, state)
        name = bare(point_block_or_empty(ex, cell, force=True).get("name"))
    if name not in AIR:
        raise Replan("临时工作台位未确认净空")
    del info["bed_table"]
    info["work_stations"] = {kind: pos for kind, pos in info.get("work_stations", {}).items() if pos != cell}
    state.set_sealed_shelter(info)
