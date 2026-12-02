"""Sparse outer-ring surface observations for ScoutIsland's saturated land scan."""
from __future__ import annotations

import math

from .items import bare, is_clear_space
from .voxel_cache import client_get_blocks_batch

_RADII = (14, 20, 26)
_RAYS = tuple((math.cos(i * math.tau / 8), math.sin(i * math.tau / 8)) for i in range(8))
_STAND_OFFSETS = (2, 0, -2, -4, -6, -10, -14, -18)
_COLUMN_OFFSETS = tuple(sorted({dy + h for dy in _STAND_OFFSETS for h in (-1, 0, 1)}))


def sample_outer_land(client, cache, origin, *, dimension, radius, ground_types) -> list[dict]:
    """Check the floor, feet and head at all sampled heights in one batch."""
    ox, oy, oz = origin
    fy = math.floor(oy)
    columns = [
        (math.floor(ox + d * ux), math.floor(oz + d * uz))
        for d in _RADII if d <= radius for ux, uz in _RAYS
    ]
    cells = [(x, fy + dy, z) for x, z in columns for dy in _COLUMN_OFFSETS]
    blocks = (cache.get_blocks_batch(client, cells, dimension=dimension, require_snapshot=True)
              if cache is not None else client_get_blocks_batch(client, cells))
    land = []
    for x, z in columns:
        for dy in _STAND_OFFSETS:
            y = fy + dy
            name = bare(blocks.get((x, y - 1, z), {}).get("name"))
            if (name in ground_types and is_clear_space(blocks.get((x, y, z)))
                    and is_clear_space(blocks.get((x, y + 1, z)))):
                land.append({"name": name, "pos": [x, y - 1, z]})
    return land
