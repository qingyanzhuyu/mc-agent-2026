"""Preflight the three-column sleeping room from an already grounded stance."""

from .camp_plan import is_protected_cell
from .items import AIR
from .night_shelter import (
    _CAP_SIGHT_PASSABLE, _CARDINAL_DIRS, _block_name, _box_exits, _box_neighbors, _box_probe_cells,
    _can_dig_cell, _in_spawn_column, _known_box_solid, _landing_cells, _pickless_box_stock,
    _terrain, safe_for_night_work,
)
from .nav import PLACE_REACH
from .recipes import craft_table_cooling
from .sightline import can_reach_block, eye_to_block_dist
from .survival import _SUPPORT
from .survival_camp import bed_shelter_supply

# Surface work needs time for an entire shell, unlike a quick single-column seal.
_SURFACE_CLEARANCE = 24.0
_PIT_CLEARANCE = 12.0


def _bed_cells(base, dx, dz):
    x, y, z = base
    return (x + dx, y, z + dz), (x + 2 * dx, y, z + 2 * dz)


def _room(base, pair):
    air = {cell for stance in (base, *pair) for cell in _landing_cells(stance)[1:]}
    floor = {_landing_cells(stance)[0] for stance in (base, *pair)}
    shell = {edge for cell in air for edge in _box_neighbors(cell)} - air - floor
    return air, floor, shell


def _stance(base):
    x, y, z = base
    return {"pos": (x + 0.5, y, z + 0.5)}


def _bed_floor(block):
    return _block_name(block) in _SUPPORT and _known_box_solid(block)


def _place_order(ex, base, snap, pending, exit_blocks):
    """Place far cells before near cells, checking LOS against each simulated placement."""
    stand = _stance(base)
    world = snap.copy()
    order = []
    for phase in (pending - exit_blocks, pending & exit_blocks):
        remaining = sorted(phase, key=lambda c: (-eye_to_block_dist(stand, c), c))
        while remaining:
            target = next((cell for cell in remaining if (
                any(_known_box_solid(world.get(neighbor)) for neighbor in _box_neighbors(cell))
                and can_reach_block(ex, stand, cell, reach=PLACE_REACH, sneaking=True,
                                    passable=_CAP_SIGHT_PASSABLE, read_block=lambda c: world.get(c, {}))
            )), None)
            if target is None:
                return None
            order.append(target)
            world[target] = {"name": "dirt"}
            remaining.remove(target)
    return order


def _surface_box(ex, state, base, snap, *, spawn, needs_bed, table_stock, items):
    x, y, z = base
    roof = (x, y + 2, z)
    planks = sum(state.count(item) for item in items if item.endswith("_planks"))
    other = sum(state.count(item) for item in items if not item.endswith("_planks"))
    for dx, dz in _CARDINAL_DIRS:
        pair = _bed_cells(base, dx, dz)
        air, floor, shell = _room(base, pair)
        if (not all(_bed_floor(snap.get(cell)) for cell in floor)
                or not all(_block_name(snap.get(cell)) in AIR and not is_protected_cell(cell) for cell in air)):
            continue
        pending = {cell for cell in shell if not _known_box_solid(snap.get(cell))}
        if any(not _writable_air(snap, cell, spawn) for cell in pending):
            continue
        sides = ((x - dz, y, z + dx), (x + dz, y, z - dx))
        for exit_cell, cut in _box_exits(snap, base, pending):
            if exit_cell[1] != y or exit_cell == pair[0]:
                continue
            table, make_table = _wall_table(state, sides, snap, cut, table_stock,
                                            can_insert=lambda cell: cell in pending)
            if needs_bed and table is None:
                continue
            reserve = (3 if needs_bed else 0) + (4 if make_table else 0)
            budget = other + max(0, planks - reserve) + int(table in pending)
            if budget < len(pending):
                continue
            order = _place_order(ex, base, snap, pending, set(cut))
            if order is None and budget > len(pending):
                # One external brace anchors the roof without filling an interior cell.
                for wx, wy, wz in sorted(shell):
                    brace = (wx, wy + 1, wz)
                    if wy != y + 1 or brace[::2] == exit_cell[::2] or not _writable_air(snap, brace, spawn):
                        continue
                    order = _place_order(ex, base, snap, pending | {brace}, set(cut))
                    if order is not None:
                        break
            if order is not None:
                return {"mode": "surface_box", "stand_y": y, "cap_cell": roof, "order": order,
                        "exit": exit_cell, "items": items, "wall_stations": {"crafting_table": table} if table else {},
                        "seal_cells": tuple(sorted(shell | floor)), "bed_cells": pair,
                        "make_bed_table": make_table, "preserve_bed_planks": needs_bed}
    return None


def _writable_air(snap, cell, spawn):
    return (_block_name(snap.get(cell)) in AIR and not is_protected_cell(cell) and not _in_spawn_column(cell, spawn))


def _wall_table(state, sides, snap, cut, table_stock, *, can_insert):
    for cell in sides:
        if (cell not in cut and _block_name(snap.get(cell)) == "crafting_table"
                and not craft_table_cooling(state, cell)):
            return cell, False
    if table_stock:
        for cell in sides:
            if cell not in cut and not craft_table_cooling(state, cell) and can_insert(cell):
                return cell, not state.count("crafting_table")
    return None, False


def _pit_room(state, base, snap, pit, *, spawn, needs_bed, table_stock, cap_item):
    x, _, z = base
    stand = (x, pit["stand_y"], z)
    for dx, dz in _CARDINAL_DIRS:
        if (dx, dz) == pit["exit_dir"]:
            continue
        pair = _bed_cells(stand, dx, dz)
        air, floor, shell = _room(stand, pair)
        shell.remove(pit["cap_cell"])
        if (not all(_bed_floor(snap.get(cell)) for cell in floor)
                or not all(_known_box_solid(snap.get(cell)) for cell in shell)):
            continue
        # Keep expansion work short and never spend pick durability reserved for the exit.
        dig = tuple(cell for foot in pair for cell in (_landing_cells(foot)[2], foot))

        def soft_cut(cell):
            block = snap.get(cell)
            return (_known_box_solid(block) and _can_dig_cell(block, has_pick=False)[0]
                    and not is_protected_cell(cell) and not _in_spawn_column(cell, spawn))

        if not all(map(soft_cut, dig)):
            continue
        sx, sy, sz = stand
        sides = ((sx - dz, sy, sz + dx), (sx + dz, sy, sz - dx))
        exit_floor = (sx + pit["exit_dir"][0], sy, sz + pit["exit_dir"][1])
        table, make_table = _wall_table(
            state, sides, snap, (exit_floor,), table_stock,
            can_insert=lambda cell: soft_cut(cell) and all(
                _known_box_solid(snap.get(edge)) for edge in _box_neighbors(cell) if edge not in air),
        )
        if needs_bed and table is None:
            continue
        return {**pit, "bed_cells": pair, "bed_digs": dig, "bed_cap_item": cap_item,
                "bed_table": table, "make_bed_table": make_table,
                "seal_cells": tuple(sorted(shell | floor | {pit["cap_cell"]}))}
    return None


def bed_shelter_start_safe(state, st, mode):
    clearance = _SURFACE_CLEARANCE if mode == "surface_box" else _PIT_CLEARANCE
    return st.get("on_ground") is True and safe_for_night_work(state, st, clear_dist=clearance)


def plan_bed_shelter(ex, state, st, base, pit, *, dim, spawn, allow_vertical):
    if not allow_vertical or (supply := bed_shelter_supply(state, st)) is None:
        return None
    needs_bed, table_stock = supply
    items, _ = _pickless_box_stock(state, allow_rock=True)
    cap = next((item for item in items if not item.endswith("_planks")
                and _can_dig_cell({"name": item}, has_pick=False)[0]), None)
    if pit and cap and bed_shelter_start_safe(state, st, "dig3_fill1"):
        stand = (base[0], pit["stand_y"], base[2])
        cells = set()
        for dx, dz in _CARDINAL_DIRS:
            if (dx, dz) != pit["exit_dir"]:
                air, floor, shell = _room(stand, _bed_cells(stand, dx, dz))
                cells.update(air | floor | shell)
                cells.update(edge for cell in shell if cell[1] == stand[1] for edge in _box_neighbors(cell))
        snap = _terrain(ex.client, sorted(cells), dimension=dim, force=True, reason="预检封顶坑内床位及嵌台背墙")
        if plan := _pit_room(state, base, snap, pit, spawn=spawn, needs_bed=needs_bed,
                             table_stock=table_stock, cap_item=cap):
            return plan, snap
    if not bed_shelter_start_safe(state, st, "surface_box"):
        return None
    cells = set(_box_probe_cells(base))
    for dx, dz in _CARDINAL_DIRS:
        air, floor, shell = _room(base, _bed_cells(base, dx, dz))
        cells.update(air | floor | shell)
        for x, y, z in shell:
            cells.update(_box_neighbors((x, y, z)))
            if y == base[1] + 1:
                cells.update(_box_neighbors((x, y + 1, z)))
    snap = _terrain(ex.client, sorted(cells), dimension=dim, force=True, reason="预检原地睡床围盒及黎明出口")
    if plan := _surface_box(ex, state, base, snap, spawn=spawn, needs_bed=needs_bed,
                           table_stock=table_stock, items=items):
        return plan, snap
    return None
