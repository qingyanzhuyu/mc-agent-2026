"""Observed lava buffer and bounded egress for a bot already inside that buffer."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..runtime import _dry_grounded
from . import nav_control
from .items import bare
from .sightline import block_cell
from .terrain_scan import READ_ONLY_TERRAIN_MAX_AGE_S, terrain_blocks

LAVA_BLOCKS = frozenset({"lava", "flowing_lava"})
UNVERIFIED_LAVA_BUFFER = LAVA_BLOCKS | {"", "unknown", "void_air"}


def lava_buffer_cells(cell):
    x, y, z = cell
    return ((x + dx, y + dy, z + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1) for dy in (-2, -1, 0, 1))


def lava_buffer_snapshot(ex, state, cells):
    return terrain_blocks(ex.client, cells, dimension=state.st.get("dimension"),
                          max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, reason="核验干地岩浆缓冲带")


def lava_buffer_clear(ex, state, treads):
    cells = {cell for tread in treads for cell in lava_buffer_cells(tread)}
    blocks = lava_buffer_snapshot(ex, state, cells)
    if any(bare(blocks.get(cell, {}).get("name")) in UNVERIFIED_LAVA_BUFFER for cell in cells):
        card_hit("C-1230", "岩浆缓冲带或未观测格阻断干地动作")
        return False
    return True


def retreat_from_lava(ex, state, st, *, reason, stop_on):
    """Only leave by a guarded dry sweep that opens distance from the observed pool."""
    scope = state.world_scope(), state.connection_epoch
    if not nav_control.available(ex):
        return st
    for _ in range(2):
        if (not _dry_grounded(st) or not st.get("pos") or st.get("in_vehicle")
                or st.get("alive") is False or st.get("ready") is False or state.get_in_wall()
                or state.has_contact_fire(st) or (state.world_scope(), state.connection_epoch) != scope):
            break
        pos = st["pos"]
        here = block_cell(pos)
        adjacent = {cell for x, z in nav_control._sweep(pos) for cell in lava_buffer_cells((x, here[1], z))}
        names = terrain_blocks(ex.client, adjacent, dimension=scope[0][0], force=True,
                               reason="落脚周围新鲜岩浆缓冲带")
        lava = {cell for cell, blk in names.items() if bare(blk.get("name")) in LAVA_BLOCKS}
        if not lava:
            break

        def distance(x, z):
            return min((x - a - 0.5) ** 2 + (z - c - 0.5) ** 2 for a, _, c in lava)

        reach = 1.15
        options = []
        before = distance(pos[0], pos[2])
        for dx, dz in nav_control._CARDINAL:
            after = distance(pos[0] + dx, pos[2] + dz)
            if after > before and all((pos[0] - x - 0.5) * dx + (pos[2] - z - 0.5) * dz >= 0
                                      for x, _, z in lava):
                options.append((after, dx, dz))
        for _, dx, dz in sorted(options, reverse=True):
            sweep = nav_control._sweep(pos, dx, dz, reach)
            edge = {cell for x, z in sweep for cell in lava_buffer_cells((x, here[1], z))} - adjacent
            new = terrain_blocks(ex.client, edge, dimension=scope[0][0], force=True,
                                 reason="退向干地的扫掠缓冲带")
            if (any(not bare(new.get(cell, {}).get("name")) or bare(new[cell]["name"]) in LAVA_BLOCKS
                    for cell in edge) or not nav_control._guard(ex, pos, dx, dz, reach)):
                continue
            card_hit("C-1230", f"{reason}：沿核验干地短走，远离岩浆缓冲带")
            ok = yield from nav_control._pulse(ex, reason, forward=True, yaw=math.atan2(-dx, -dz),
                                               ms=200, stop_on=stop_on)
            st = state.refresh_status(ex.client, max_age_s=0)
            after = st.get("pos")
            if not ok or not after or distance(after[0], after[2]) <= before + .05:
                return st
            break
        else:
            break
    return st
