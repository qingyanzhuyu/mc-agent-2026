"""Bounded surface resupply for an urgent corpse descent."""
from __future__ import annotations

from math import ceil, dist

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import rec
from .camp_plan import is_protected_cell
from .corpse_descent import _DESCENT_PICK_USES, _SEAL_BLOCKS
from .field import _support_cells
from .iron_trip import _wood_bill
from .items import OPEN_AIR, PICKAXE_ORDER, SOLID_SUPPORT, STONE_OR_BETTER_PICKS, bare
from .mine_return import _dry_reentry_cells, prepare_crafting_table_spot
from .mine_shaft import _cut_reachable
from .mine_shelter import _picks
from .mining import CARDINALS, _nearby_work_tables, dry_footing, matches_fluid
from .mining_terrain import mining_blocks
from .nav import _stand_waypoint, move_segmented
from .night_shelter import _in_spawn_column
from .observations import refresh_inventory
from .pick_budget import iron_pick_reserve
from .recipes import RECIPES, _at_table, _ingredient_items, craft_recipe, craft_table_cooling
from .sightline import block_cell, eye_to_block_dist, feet_pos, foot_center
from .voxel_cache import voxel_cache_for
from .workstations import record_placed_station
from .world_memo import memo_for

STARTER_KIT_RADIUS = 16
STARTER_KIT_SECONDS = 35
_WOOD_STOCK = _ingredient_items("#logs")
_LOGS = tuple(name for name in _WOOD_STOCK if name.endswith("_log") and not name.startswith("stripped_"))
_PLANKS = _ingredient_items("#planks")
_STONE = ("stone", "cobblestone")
_SOIL = ("grass_block", "dirt")
_SOIL_LAYERS = 3
_COBBLE = "cobblestone"
_TABLE = "crafting_table"
_WOOD_PICK = "wooden_pickaxe"
_STONE_PICK = "stone_pickaxe"
_PICK_COST = 3
_MINING_PICKS = STONE_OR_BETTER_PICKS | {_WOOD_PICK}
_STOP = ("hurt", "death")


def _sources(client, origin, names, *, depth=2, limit=24):
    find = getattr(client, "find_blocks", None)
    if not callable(find):
        return ()
    try:
        rows = find(types=list(names), radius=STARTER_KIT_RADIUS, limit=limit).get("blocks") or ()
    except ApiError as exc:
        if exc.code not in ("not_ready", "not_loaded"):
            raise
        return ()
    surface_y = block_cell(origin)[1] - depth
    return tuple(dict.fromkeys(
        cell for row in rows if bare(row.get("name")) in names
        and dist(foot_center(cell := block_cell(row["pos"])), origin) <= STARTER_KIT_RADIUS
        and cell[1] >= surface_y and not is_protected_cell(cell)
    ))


def _stone_sources(client, origin):
    return _sources(client, origin, _STONE, depth=6, limit=64)


def _soil_sources(client, origin, spawn):
    return tuple(cell for cell in _sources(client, origin, _SOIL, limit=128)
                 if not _in_spawn_column(cell, spawn))


def _kit_spawn(state, origin):
    return memo_for(state).get_spawn(dimension=state.world_scope()[0]) or block_cell(origin)


def _stick_planks(state, goal):
    return 2 * ceil(max(0, goal - state.count("stick")) / RECIPES["stick"].output)


def starter_kit_possible(state, origin, client):
    """Dispatch on carried supplies or positive near-field evidence; execution proves reach and stock."""
    picks = _picks(state, 1, _MINING_PICKS)
    stock = any(state.count(item) for item in (*_PLANKS, *_WOOD_STOCK))
    if state.count(_COBBLE) >= _SEAL_BLOCKS + _PICK_COST and stock:
        return True
    if _stone_sources(client, origin):
        return bool(picks or stock or _sources(client, origin, _LOGS))
    soil = _soil_sources(client, origin, _kit_spawn(state, origin))
    if not soil:
        return False
    if not picks:
        planks = _PICK_COST + _stick_planks(state, 4 + iron_pick_reserve(state, "stick"))
        table_cost = 0 if state.count(_TABLE) or _sources(client, origin, (_TABLE,)) else 4
        if _wood_bill(state, table_cost, planks) is None and not _sources(client, origin, _LOGS):
            return False
    cache = voxel_cache_for(state)
    dim = state.world_scope()[0]
    # Bound the planner-side point reads: the nearest open-topped cover already proves a quarry.
    nearest = sorted(soil, key=lambda cell: dist(foot_center(cell), origin))[:16]
    return any(bare(cache.get_block(client, (x, y + 1, z), dimension=dim).get("name")) in OPEN_AIR
               for x, y, z in nearest)


def prepare_starter_kit(ex, state, origin, *, deadline, check):
    dim = state.world_scope()[0]

    def local(cell):
        return dist(foot_center(cell), origin) <= STARTER_KIT_RADIUS

    def worksite():
        st = check()
        here = block_cell(feet_pos(st))
        if not local(here) or not dry_footing(ex, here, SOLID_SUPPORT, allow_cover=True):
            raise Replan("捡尸起步补给未确认16格内干燥实底")
        return st

    def walk(dest):
        for step in move_segmented(ex, state, dest, rng=0, deadline=deadline, hop_timeout=5,
                                   max_hops=4, shore_on_wet=False, waypoint_allowed=local):
            yield step
            worksite()

    def unchanged(receipt):
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("捡尸起步补给动作被中断")

    def craft(item, goal=1, *, table=None):
        yield from craft_recipe(ex, state, item, goal_qty=goal, table_pos=table, empty_retries=0,
                                allow_slot_clear=False, check_request=worksite)
        worksite()

    def harvest(cell, names, tool):
        st = worksite()
        x, y, z = cell
        # Find an adjacent dry stance rather than digging any block under the footprint.
        if cell in _support_cells(feet_pos(st)) or not _cut_reachable(ex, st, cell):
            stands = sorted(((x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in (0, 1, -1)),
                            key=lambda p: dist(feet_pos(st), foot_center(p)))
            dest = _stand_waypoint(ex, state, dim, [p for p in stands if local(p)], support=SOLID_SUPPORT)
            if dest is None:
                return False
            yield from walk(dest)
            st = worksite()
            if not _cut_reachable(ex, st, cell):
                return False
        neighbors = ((x, y + 1, z), (x, y - 1, z), *((x + dx, y, z + dz) for dx, dz in CARDINALS))
        blocks = mining_blocks(ex, (cell, *neighbors), state=state, force=True)
        block = blocks[cell]
        name = bare(block.get("name"))
        if name not in names or block.get("diggable") is False or any(map(matches_fluid, blocks.values())):
            return False
        drop = name if names == _LOGS else _COBBLE
        before = state.count(drop)
        if cell in _support_cells(feet_pos(worksite())):
            return False
        receipt = ex.dig(list(cell), collect=True, tool=tool, retries=0, stop_on=_STOP)
        yield rec("dig", receipt, pos=cell, reason="corpse_starter_kit")
        unchanged(receipt)
        worksite()
        refresh_inventory(ex, state)
        return state.count(drop) > before

    def strip_tread(here, dest, top, pick, spawn):
        x, y, z = dest
        column = [(x, yy, z) for yy in range(y - 1, max(top, y + 2) + 1)]
        blocks = mining_blocks(ex, column, state=state, force=True)
        floor, *opening = column
        if (bare(blocks[floor].get("name")) not in SOLID_SUPPORT
                or any(matches_fluid(block) for block in blocks.values())):
            return False
        cuts = []
        for cell in reversed(opening):
            name = bare(blocks[cell].get("name"))
            if name in OPEN_AIR:
                continue
            soil = name in _SOIL and top - _SOIL_LAYERS < cell[1] <= top
            stone = cell == dest and name in _STONE
            if (not (soil or stone) or is_protected_cell(cell) or _in_spawn_column(cell, spawn)
                    or blocks[cell].get("diggable") is False):
                return False
            cuts.append((cell, name, stone))
        for cell, name, stone in cuts:
            x, y, z = cell
            neighbors = ((x, y + 1, z), (x, y - 1, z), *((x + dx, y, z + dz) for dx, dz in CARDINALS))
            fresh = mining_blocks(ex, (cell, *neighbors), state=state, force=True)
            st = worksite()
            if (bare(fresh[cell].get("name")) != name or fresh[cell].get("diggable") is False
                    or any(not bare(b.get("name")) or matches_fluid(b) for b in fresh.values())
                    or cell in _support_cells(feet_pos(st)) or not _cut_reachable(ex, st, cell)):
                return False
            if not stone:
                card_hit("C-1401", "没有近场裸石，从干燥台阶剥开表土")
            receipt = ex.dig(list(cell), collect=stone, tool=pick if stone else "hand", retries=0, stop_on=_STOP)
            yield rec("dig", receipt, pos=cell, collect=stone, reason="corpse_starter_kit_soil")
            unchanged(receipt)
            landed = block_cell(feet_pos(worksite()))
            if landed[1] < dest[1]:
                # Collecting a drop may leave the bot on a neighbouring tread; the
                # caller walks back to dest. Falling below it voids the bench.
                raise Replan("捡尸表层采石跌出已核验的台阶")
            if stone:
                refresh_inventory(ex, state)
        return _dry_reentry_cells(ex, here, (dest,))

    def strip_cobble(goal, allowed, *, reserve=0):
        spawn = _kit_spawn(state, origin)
        st = worksite()
        sources = _soil_sources(ex.client, origin, spawn)
        for x, top, z in sorted(sources, key=lambda p: eye_to_block_dist(st, p)):
            stands = sorted(((x - dx, top + 1, z - dz) for dx, dz in CARDINALS),
                            key=lambda p: dist(feet_pos(st), foot_center(p)))
            stand = _stand_waypoint(ex, state, dim, [p for p in stands if local(p)], support=SOLID_SUPPORT)
            if stand is None:
                continue
            if block_cell(feet_pos(st)) != block_cell(stand):
                yield from walk(stand)
            start = block_cell(stand)
            route = [start]
            dx, dz = x - start[0], z - start[2]
            # The first stone can be at most one step below the current stance.
            # After it, extend the same bench so collection can never lead down a pit.
            bench_y = None
            for _ in range(_SOIL_LAYERS + goal - state.count(_COBBLE)):
                here = route[-1]
                dest = here[0] + dx, bench_y if bench_y is not None else here[1] - 1, here[2] + dz
                need = goal - state.count(_COBBLE)
                picks = _picks(state, reserve + need, allowed)
                if (not picks or not local(dest) or dest[1] < top - _SOIL_LAYERS
                        or _in_spawn_column(dest, spawn) or is_protected_cell(dest)):
                    break
                tool = next(pick for pick in reversed(PICKAXE_ORDER) if pick in picks)
                before = state.count(_COBBLE)
                if not (yield from strip_tread(here, dest, top, tool, spawn)):
                    break
                if block_cell(feet_pos(worksite())) != dest:
                    yield from walk(foot_center(dest))
                route.append(dest)
                if state.count(_COBBLE) > before:
                    bench_y = dest[1]
                if state.count(_COBBLE) >= goal:
                    break
            for cell in reversed(route[:-1]):
                yield from walk(foot_center(cell))
            if state.count(_COBBLE) >= goal:
                return
            st = worksite()

    def gather_cobble(cells, goal, allowed, *, reserve=0):
        st = worksite()
        for cell in sorted(cells, key=lambda p: eye_to_block_dist(st, p)):
            need = goal - state.count(_COBBLE)
            if need <= 0:
                return
            picks = _picks(state, reserve + need, allowed)
            if not picks:
                break
            tool = next(pick for pick in reversed(PICKAXE_ORDER) if pick in picks)
            yield from harvest(cell, _STONE, tool)
        if state.count(_COBBLE) < goal:
            # Exposed stone from a slope can be out of reach; the cover underfoot may still quarry it.
            yield from strip_cobble(goal, allowed, reserve=reserve)
        if state.count(_COBBLE) < goal:
            raise Replan("捡尸起步补给未从近场采齐封口和制镐圆石")

    st = worksite()
    refresh_inventory(ex, state)
    missing = max(0, _SEAL_BLOCKS - state.count(_COBBLE))
    if _picks(state, _DESCENT_PICK_USES + missing):
        if missing:
            yield from gather_cobble(_stone_sources(ex.client, origin), _SEAL_BLOCKS,
                                    STONE_OR_BETTER_PICKS, reserve=_DESCENT_PICK_USES)
        return

    cobble_goal = _SEAL_BLOCKS + _PICK_COST  # Ring-fence both seal blocks before paying the recipe.
    missing = max(0, cobble_goal - state.count(_COBBLE))
    stone = _stone_sources(ex.client, origin) if missing else ()
    if missing and not stone and not _soil_sources(ex.client, origin, _kit_spawn(state, origin)):
        raise Replan("捡尸起步补给未观察到近场表层石头或可剥表土")
    wooden = missing > 0 and not _picks(state, missing, _MINING_PICKS)
    stick_goal = 2 * (1 + wooden) + iron_pick_reserve(state, "stick")
    stick_cost = _stick_planks(state, stick_goal)
    pick_planks = 3 if wooden else 0

    def find_table(st):
        return next((p for p in _nearby_work_tables(ex, st)
                     if local(p) and not craft_table_cooling(state, p) and _at_table(ex, state, list(p))), None)

    table = find_table(st)

    def wood_bill():
        return _wood_bill(state, 4 if table is None and not state.count(_TABLE) else 0, stick_cost + pick_planks)

    bill = wood_bill()
    if bill is None:
        for cell in sorted(_sources(ex.client, origin, _LOGS), key=lambda p: eye_to_block_dist(st, p)):
            if (yield from harvest(cell, _LOGS, "hand")):
                st = worksite()
                table = find_table(st)
                if (bill := wood_bill()) is not None:
                    break
        else:
            raise Replan("捡尸起步补给缺少近场木料")
    for plank, goal in bill.items():
        yield from craft(plank, goal)
    if table is None:
        if not state.count(_TABLE):
            yield from craft(_TABLE)
        spot = yield from prepare_crafting_table_spot(ex, state, worksite(), clear_cover=False, preserve_route=True)
        if spot is None or not local(block_cell(spot)):
            raise Replan("捡尸起步补给没有安全的就地工作台位")
        worksite()
        receipt = ex.place(_TABLE, pos=spot, retries=0, stop_on=_STOP)
        yield rec("place", receipt, item=_TABLE, pos=spot, reason="corpse_starter_kit")
        unchanged(receipt)
        worksite()
        table = block_cell(spot)
        if not _at_table(ex, state, spot):
            raise Replan("捡尸起步补给未确认工作台已放置且可达")
        record_placed_station(state, _TABLE, table)
    table_stance = foot_center(block_cell(feet_pos(worksite())))
    yield from craft("stick", stick_goal)
    if wooden:
        yield from craft(_WOOD_PICK, state.count(_WOOD_PICK) + 1, table=table)
    if state.count(_COBBLE) < cobble_goal:
        yield from gather_cobble(stone, cobble_goal, _MINING_PICKS)
    if not _at_table(ex, state, list(table)):
        yield from walk(table_stance)
    yield from craft(_STONE_PICK, state.count(_STONE_PICK) + 1, table=table)
