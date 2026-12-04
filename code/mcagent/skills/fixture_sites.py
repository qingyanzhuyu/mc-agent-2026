"""Bounded approaches for fixtures outside in-place interaction reach."""
from __future__ import annotations

from math import dist

from ..runtime import Replan
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .field import _grounded, _observed_block
from .items import NAV_FAIL_CODES, OPEN_AIR, SkillTerrain, bare, is_safe_solid_floor, standing_cells
from .sightline import block_cell, foot_center
from .world_memo import is_tree_support

FIXTURE_RADIUS = 8
CARDINAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_MOVE_MISSES = (*NAV_FAIL_CODES, "timeout", "read_timeout", "target_solid", "target_unloaded")


def dry_fixture_floor(block):
    name = bare(block.get("name"))
    info = BLOCK_TABLE.get(name)
    return (info is not None and info.collision == "block" and not info.fluid
            and not waterlogged(block) and is_safe_solid_floor(block) and not is_tree_support(name))


def waterlogged(block):
    return (block.get("properties") or {}).get("waterlogged") in (True, "true")


def raised(cell, dy):
    return cell[0], cell[1] + dy, cell[2]


def extended_fixture_paths(ex, st):
    """At most four steps on a freshly observed, flat, dry cardinal corridor."""
    origin = block_cell(st["pos"])
    x, y, z = origin
    rays = [tuple((x + dx * step, y, z + dz * step) for step in range(1, 5)) for dx, dz in CARDINAL]
    terrain = SkillTerrain(ex, standing_cells(cell for ray in rays for cell in ray), fresh=True)
    for ray in rays:
        length = 0
        for cell in ray:
            if (terrain.geometry_name(cell) not in OPEN_AIR or terrain.geometry_name(raised(cell, 1)) not in OPEN_AIR
                    or not dry_fixture_floor(terrain.block(raised(cell, -1)))):
                break
            length += 1
        # Farthest stance covers the largest useful search volume; try one midpoint too.
        if length:
            yield (origin, *ray[:length])
        if length >= 3:
            yield (origin, *ray[:2])


def within_fixture_radius(origin, cell):
    return dist(origin, foot_center(cell)) <= FIXTURE_RADIUS


def move_to_fixture_stance(ex, path, check):
    """Recheck the selected corridor, then make one bounded non-editing approach."""
    now = check()
    if block_cell(now["pos"]) != path[0] or not _grounded(ex, now, force=True):
        raise Replan("扩搜工位前起步站位已变化")
    for cell in path[1:]:
        if (not dry_fixture_floor(_observed_block(ex, raised(cell, -1), force=True))
                or any(bare(_observed_block(ex, p, force=True).get("name")) not in OPEN_AIR
                       for p in (cell, raised(cell, 1)))):
            return False
    dest = foot_center(path[-1])
    try:
        receipt = ex.move_to(pos=list(dest), rng=0.3, timeout=4.0, stop_on=("hurt", "death"))
    except Replan as exc:
        code, detail = failure(exc)
        if (code not in _MOVE_MISSES or detail.get("interrupted_by") or detail.get("dimension_changed")
                or detail.get("cause") in ("hurt", "death", "stop")):
            raise
        yield rec("move_to", pos=list(dest), error_code=code, reason="fixture_stance")
    else:
        yield rec("move_to", receipt, pos=list(dest), reason="fixture_stance")
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("扩搜工位移动中断")
    now = check()
    return block_cell(now["pos"]) == path[-1] and _grounded(ex, now, force=True)
