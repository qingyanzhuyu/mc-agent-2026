"""Sparse outer-ring surface observations for ScoutIsland's saturated land scan."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from .items import bare, is_clear_space
from .terrain_scan import OCCLUDED, has_terrain_view, section_names, terrain_blocks

_RADII = (14, 20, 26)
_RAYS = tuple((math.cos(i * math.tau / 8), math.sin(i * math.tau / 8)) for i in range(8))
_STAND_OFFSETS = (2, 0, -2, -4, -6, -10, -14, -18)
_CLEARANCE_OFFSETS = frozenset(dy + h for dy in _STAND_OFFSETS for h in (0, 1))
_COLUMN_OFFSETS = tuple(sorted(_CLEARANCE_OFFSETS | {dy - 1 for dy in _STAND_OFFSETS}))


def sample_outer_land(client, cache, origin, *, dimension, radius, ground_types) -> list[dict]:
    """Scan sampled outer columns without treating missing section evidence as clear."""
    ox, oy, oz = origin
    fy = math.floor(oy)
    columns = [
        (math.floor(ox + d * ux), math.floor(oz + d * uz))
        for d in _RADII if d <= radius for ux, uz in _RAYS
    ]
    cells = [(x, fy + dy, z) for x, z in columns for dy in _COLUMN_OFFSETS]
    reason = "侦察饱和地表外环净空与落脚地材"
    terrain = has_terrain_view(client)
    names = {}
    if terrain:
        names = section_names(
            client, cells, dimension=dimension, reason=reason,
            token_wait_until=client.terrain_view.now() + 1.1,
            on_token_wait=lambda: card_hit("C-823", "外环地表预取区块段短等令牌回补"),
        )
        terrain = client.supports("get_section") is not False

    point_cells = cells
    if terrain:
        # Missing section evidence stays unknown; only snow needs point state here.
        if any(cell not in names for cell in cells):
            card_hit("C-823", "外环地表区块段缺格保留未知，不逐格补查")
        point_cells = [cell for cell in cells if names.get(cell) == "snow" and cell[1] - fy in _CLEARANCE_OFFSETS]
    blocks = terrain_blocks(
        client, point_cells,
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
