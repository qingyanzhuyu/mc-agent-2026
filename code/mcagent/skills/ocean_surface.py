"""Observed ascent from deep overworld water, including under a thin platform."""
from __future__ import annotations

import math
from itertools import product
from typing import Any, Mapping

from ..runtime import Replan

from .items import AIR
from .nav import PLAYER_HEIGHT
from .nav_control import _sweep, is_water_block
from .sightline import Point3, block_cell, feet_pos

SEA_SURFACE_Y = 63  # First air block above open overworld ocean.
_OPEN = AIR - {"void_air"}
_HALF_WIDTH = 0.35  # Include /status position rounding in the player's swept footprint.
_EXIT_RADIUS = 3


def surface_wave_pos(st: Mapping[str, Any], *, min_oxygen: float) -> Point3 | None:
    """A sea-level water sample eligible to be bobbing, before terrain proof."""
    oxygen = st.get("oxygen")
    if (st.get("in_water") is not True or st.get("in_lava")
            or str(st.get("dimension") or "overworld").removeprefix("minecraft:") != "overworld"
            or type(oxygen) not in (int, float) or not math.isfinite(oxygen) or oxygen < min_oxygen):
        return None
    try:
        pos = feet_pos(st)
    except Replan:
        return None
    return pos if SEA_SURFACE_Y - 2 <= pos[1] < SEA_SURFACE_Y + 1 else None


def deep_ocean_surface_keys(view, pos):
    """One bounded control; unknown/hazardous cells never prove a route to air."""
    x, y, z = block_cell(pos)
    if view is None or not SEA_SURFACE_Y - 15 <= y < SEA_SURFACE_Y:
        return None
    depth = range(y - 1, SEA_SURFACE_Y)
    top = (SEA_SURFACE_Y, SEA_SURFACE_Y + 1)
    here = _sweep(pos, half_width=_HALF_WIDTH)
    names = view.prefetch_names((a, h, b) for a, b in here for h in range(y - 1, top[-1] + 1))

    def open_column(a, b):
        return (all(is_water_block(names.get((a, h, b))) for h in depth)
                and all(names.get((a, h, b)) in _OPEN for h in top))

    if all(open_column(a, b) for a, b in here):
        return {"jump": True, "ms": 600}
    # Lateral motion does not need a seabed. It needs a verified water corridor
    # at the current depth and a reachable column with unobstructed air above it.
    offsets = range(-_EXIT_RADIUS, _EXIT_RADIUS + 1)
    exits = sorted(((x + a, z + b) for a, b in product(offsets, repeat=2) if (a, b) != (0, 0)),
                   key=lambda cell: (cell[0] + 0.5 - pos[0]) ** 2 + (cell[1] + 0.5 - pos[2]) ** 2)
    names.update(view.prefetch_names((a, h, b) for a, b in exits for h in range(y - 1, top[-1] + 1)))
    body = range(y, math.ceil(pos[1] + PLAYER_HEIGHT))
    for a, b in exits:
        if not open_column(a, b):
            continue
        dx, dz = a + 0.5 - pos[0], b + 0.5 - pos[2]
        length = math.hypot(dx, dz)
        swept = _sweep(pos, dx / length, dz / length, max(length, 0.8), half_width=_HALF_WIDTH)
        if all(is_water_block(names.get((cx, y - 1, cz))) and is_water_block(names.get((cx, y, cz)))
               and all(is_water_block(name := names.get((cx, h, cz))) or name in _OPEN for h in body)
               for cx, cz in swept):
            return {"forward": True, "yaw": math.atan2(-dx, -dz), "pitch": 0,
                    "ms": min(600, max(150, int(280 * length)))}
    return None
