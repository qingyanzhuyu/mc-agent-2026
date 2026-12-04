"""Preflight and prepare a two-column bed pad without leaving the stance."""
from dataclasses import dataclass
from functools import cache

from ..cardhit import card_hit
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .camp_plan import is_protected_cell, record_protected_cell
from .field import is_placement_space, place_block
from .items import AIR, PASSABLE_COVER, PLACEABLE_BLOCKS, best_pickaxe
from .mine_return import recorded_mine_waypoints
from .nav import PLACE_REACH, overlaps_player_aabb
from .night_shelter import (
    _block_name, _can_dig_cell, _is_gravity_block, _is_solid_stable, _is_waterlogged, _terrain_reader,
)
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, block_cell, can_reach_block
from .survival import _SUPPORT, _above, _neighbors, _site_missing
from .survival_camp import _bed_head, _bed_placement
from .voxel_cache import track_local_mutation
from .world_memo import memo_for


_OPEN = AIR | PASSABLE_COVER
_DANGER = {"water", "flowing_water", "bubble_column", "lava", "flowing_lava", "powder_snow",
           "magma_block", "cactus", "fire", "soul_fire", "campfire", "soul_campfire",
           "wither_rose", "sweet_berry_bush", "pointed_dripstone"}
_AIR = {"name": "air"}
_STOP = ("hurt", "death")


@dataclass(frozen=True)
class BedSite:
    pair: tuple[tuple[int, int, int], tuple[int, int, int]]
    # Every edit records the expected before and after name.
    edits: tuple[tuple[tuple[int, int, int], str, str], ...] = ()


def _bed_reservations(state):
    memo = memo_for(state)
    camp = memo.get_camp() or {}
    shaft = memo.get_mine_shaft() or {}
    stations = set(memo.stations())
    stations.update(tuple(camp[key]) for key in ("bed", "chest", "crafting_table", "furnace") if camp.get(key))
    stations.update(map(tuple, camp.get("chests", {}).values()))
    if bed := memo.get_respawn_bed():
        stations.update((bed["pos"], bed["foot"]))
    route = [*shaft.get("route", ()), *shaft.get("diamond_spine", ())]
    for cell in (shaft.get("entry"), shaft.get("lowest_pos"), camp.get("mine_entry")):
        if cell is not None:
            route.append(cell)
    for shelter in (False, True):
        for trail in recorded_mine_waypoints(state, shelter=shelter):
            route.extend(trail)
    stations.update(_above(block_cell(cell), dy) for cell in route for dy in (-1, 0, 1, 2))
    if (shelter := state.get_sealed_shelter()) and shelter.get("dim", "overworld") == "overworld":
        stations.update(_above(block_cell(cell), dy) for cell in shelter.get("exit_cells", ()) for dy in (-1, 0, 1, 2))

    @cache
    def writable(cell):
        return cell not in stations and not is_protected_cell(cell) and not memo.is_blocked(cell)

    return writable


def _dry(block):
    name = _block_name(block)
    return bool(name) and name not in _DANGER and not _is_gravity_block(name) and not _is_waterlogged(block)


def _stable_floor(block):
    return _block_name(block) in _SUPPORT and _is_solid_stable(block) and _dry(block)


def _reader(ex, cells):
    read = _terrain_reader(ex.client, cells, dimension="overworld", reason="bed-pad")
    return cache(lambda cell: read((cell,))[cell])


def _ring(pair):
    return {cell for half in pair for cell in _neighbors(half) if cell not in pair}


def _standable(read, cell):
    return (_stable_floor(read(_above(cell, -1)))
            and all(_block_name(block := read(_above(cell, dy))) in _OPEN and _dry(block) for dy in (0, 1)))


def _exit_columns(read, origin):
    """Find the stance's existing one-step exits, including stairs."""
    for cell in _neighbors(origin):
        if _standable(read, cell) or (
            _block_name(read(_above(origin, 2))) in AIR and _standable(read, _above(cell))
        ) or (
            _block_name(read(_above(cell))) in AIR and _standable(read, _above(cell, -1))
        ):
            yield cell


def _pad_edits(ex, state, st, pair, read, writable, headroom):
    foot, head = pair
    origin = block_cell(st["pos"])
    if origin[1] != foot[1]:
        return None
    if (_bed_head(st, foot) != head or any(not writable(p) or overlaps_player_aabb(st["pos"], p) for p in pair)):
        return None
    ring = _ring(pair)
    if not all(_dry(read(_above(p, dy))) for p in (*pair, *ring) for dy in (0, 1, 2)):
        return None
    if headroom == 2 and not all(_block_name(read(_above(p, 2))) in AIR for p in pair):
        return None

    # A bed must not occupy the only existing way off this stance. For a spawn
    # bed, also confirm at least one dry landing beside the bed itself.
    if (not _stable_floor(read(_above(origin, -1)))
            or (headroom == 2 and not any(_standable(read, p) for p in ring))):
        return None
    exits = set(_exit_columns(read, origin))
    if exits and exits.issubset(pair):
        return None

    simulated = {}

    def after(cell):
        return simulated[cell] if cell in simulated else read(cell)

    def reachable(cell, reach, *, sneak=None):
        return can_reach_block(ex, st, cell, reach=reach, sneaking=sneak, passable=_OPEN,
                               reject_waterlogged=True, read_block=after)

    def editable(cell):
        return (writable(cell) and not overlaps_player_aabb(st["pos"], cell)
                and all(_dry(after(p)) for p in (*_neighbors(cell), _above(cell), _above(cell, -1))))

    edits = []
    # Strip at most two blocks per column, top-down, without cutting ceilings above open space.
    has_pick = bool(best_pickaxe(state))
    for dy in (1, 0):
        for half in pair:
            cell = _above(half, dy)
            block = after(cell)
            name = _block_name(block)
            if name in AIR:
                continue
            cover = is_placement_space(block)
            if (not editable(cell) or name.endswith("_ore") or name in {"farmland", "dirt_path"}
                    or (dy == 1 and not cover and _block_name(after(half)) in _OPEN)
                    or not (cover or _can_dig_cell(block, has_pick=has_pick)[0])
                    or not reachable(cell, DIG_EYE_REACH)):
                return None
            simulated[cell] = _AIR
            edits.append((cell, name, "air"))

    stock = {}
    for half in reversed(pair):  # Keep the near support from masking a farther fill.
        cell = _above(half, -1)
        block = after(cell)
        if _stable_floor(block):
            continue
        # Only one layer, on observed dry solid footing. No cantilever or void bridge.
        name = _block_name(block)
        if (name not in AIR or not editable(cell) or not _stable_floor(after(_above(cell, -1)))
                or not reachable(cell, PLACE_REACH, sneak=True)):
            return None
        item = next((b for b in PLACEABLE_BLOCKS if state.count(b) > stock.get(b, 0)), None)
        if item is None:
            return None
        stock[item] = stock.get(item, 0) + 1
        simulated[cell] = {"name": item}
        edits.append((cell, name, item))
    if edits and not _standable(read, origin):
        return None
    return tuple(edits) if reachable(foot, STATION_EYE_REACH) else None


def plan_open_bed_site(ex, state, st, *, accepts=lambda _f, _h: True, headroom=1):
    """Natural beds win; otherwise fully simulate the least-edit pad at this stance."""
    x, y, z = block_cell(st["pos"])
    cells = ((x + dx, y + dy, z + dz) for dx in range(-4, 5) for dz in range(-4, 5) for dy in range(-2, 3))
    read = _reader(ex, cells)
    writable = _bed_reservations(state)

    @cache
    def edits_for(foot, head):
        return _pad_edits(ex, state, st, (foot, head), read, writable, headroom) if accepts(foot, head) else None

    try:
        pair = _bed_placement(ex, st, air_only=True, accepts=lambda f, h: edits_for(f, h) == ())
    except EnvBlocked:
        best = None
        for dx in range(-2, 3):
            for dz in range(-2, 3):
                if dx == dz == 0:
                    continue
                foot = x + dx, y, z + dz
                head = _bed_head(st, foot)
                if head is not None and (edits := edits_for(foot, head)) is not None:
                    if best is None or len(edits) < len(best.edits):
                        best = BedSite((foot, head), edits)
        if best is not None:
            return best
        raise _site_missing("未确认不挡出口的干燥两格床位或可平整平台", "supported_bed_space", 3, 24) from None
    return BedSite(pair)


def require_open_bed_site(ex, state, st, site, *, headroom=1):
    """Re-observe both columns and the remaining plan before each write."""
    cells = (_above(p, dy) for p in (*site.pair, *_ring(site.pair)) for dy in range(-2, 3))
    if _pad_edits(ex, state, st, site.pair, _reader(ex, cells), _bed_reservations(state), headroom) != site.edits:
        raise Replan("两格床位、承重、撤离路线或平整动作已变化")


def prepare_open_bed_site(ex, state, site, *, check, headroom=1):
    """Use §4.2–4.3 actions only after checking the whole remaining plan."""
    scope, epoch = state.world_scope(), ex._preempt_epoch

    def guard(st):
        check(st)
        if state.world_scope() != scope or ex._preempt_epoch != epoch or state.is_in_sealed_shelter():
            raise Replan("床位平整期间站位或世界已变化，或作业被安全层抢占")
        require_open_bed_site(ex, state, st, remaining, headroom=headroom)

    for index, (cell, before, after) in enumerate(site.edits):
        remaining = BedSite(site.pair, site.edits[index:])
        if after not in AIR:
            def confirmed(_cell, _block):
                card_hit("C-1234", "在已复核实底上补平床位承重")

            yield from place_block(ex, state, after, cell, check_status=guard, on_confirmed=confirmed)
            continue
        state.refresh_inventory(ex.client)
        guard(state.refresh_status(ex.client, max_age_s=0))
        step = rec("dig", pos=list(cell), reason="bed_pad")
        try:
            with track_local_mutation(ex, state, cell):
                receipt = ex.dig(list(cell), collect=False, stop_on=_STOP, retries=0)
            step = rec("dig", receipt, pos=list(cell), reason="bed_pad")
            if (_block_name(_reader(ex, (cell,))(cell)) not in AIR or _block_name({"name": receipt.get("dug")}) != before
                    or receipt.get("dimension_changed") or receipt.get("interrupted_by")
                    or receipt.get("stop_reason") == "interrupted" or state.world_scope() != scope):
                raise Replan("未确认床位切削安全完成")
            card_hit("C-1234", "原地挖平已复核的两格床位")
        except Replan as exc:
            if failure(exc)[0] == "protected_region":
                record_protected_cell(cell, memo_for(state), "overworld")
            raise
        finally:
            yield step
    remaining = BedSite(site.pair)
    guard(state.refresh_status(ex.client, max_age_s=0))
    return remaining
