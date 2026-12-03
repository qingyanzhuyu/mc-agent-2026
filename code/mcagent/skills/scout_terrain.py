"""Sparse outer-ring surface observations for ScoutIsland's saturated land scan."""
from __future__ import annotations

import math

from .items import bare, is_clear_space
from .terrain_scan import OCCLUDED, section_names, terrain_blocks

_RADII = (14, 20, 26)
_RAYS = tuple((math.cos(i * math.tau / 8), math.sin(i * math.tau / 8)) for i in range(8))
_STAND_OFFSETS = (2, 0, -2, -4, -6, -10, -14, -18)
_CLEARANCE_OFFSETS = frozenset(dy + h for dy in _STAND_OFFSETS for h in (0, 1))
_COLUMN_OFFSETS = tuple(sorted(_CLEARANCE_OFFSETS | {dy - 1 for dy in _STAND_OFFSETS}))


def sample_outer_land(client, cache, origin, *, dimension, radius, ground_types) -> list[dict]:
    """Scan the sampled outer columns, resolving snow and hidden ground as needed."""
    ox, oy, oz = origin
    fy = math.floor(oy)
    columns = [
        (math.floor(ox + d * ux), math.floor(oz + d * uz))
        for d in _RADII if d <= radius for ux, uz in _RAYS
    ]
    cells = [(x, fy + dy, z) for x, z in columns for dy in _COLUMN_OFFSETS]
    reason = "侦察饱和地表外环净空与落脚地材"
    names = section_names(client, cells, dimension=dimension, reason=reason)
    blocks = terrain_blocks(
        client, (cell for cell in cells if (name := names.get(cell)) is None
                 or (name == "snow" and cell[1] - fy in _CLEARANCE_OFFSETS)),
        cache=cache, dimension=dimension, names={}, require_snapshot=True, reason=reason,
    )

    def clear(cell):
        return is_clear_space(blocks.get(cell, names.get(cell)))

    candidates, hidden_floors = [], []
    for x, z in columns:
        for dy in _STAND_OFFSETS:
            y = fy + dy
            floor = (x, y - 1, z)
            name = bare(blocks[floor].get("name")) if floor in blocks else names.get(floor, "")
            if (name == OCCLUDED or name in ground_types) and clear((x, y, z)) and clear((x, y + 1, z)):
                candidates.append((floor, name))
                if name == OCCLUDED:
                    hidden_floors.append(floor)

    hidden = terrain_blocks(client, hidden_floors, cache=cache, dimension=dimension,
                            names={}, require_snapshot=True, reason=reason) if hidden_floors else {}
    land = []
    for floor, name in candidates:
        if name == OCCLUDED:
            name = bare(hidden.get(floor, {}).get("name"))
        if name in ground_types:
            land.append({"name": name, "pos": list(floor)})
    return land
