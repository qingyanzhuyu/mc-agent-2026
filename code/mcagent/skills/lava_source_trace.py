"""Recheck a recorded lava lead and trace a short, observed path upstream."""
from ..cardhit import card_hit
from .items import bare
from .mining_terrain import mining_block
from .nether_site import _above, _neighbors
from .world_memo import memo_for

_LEVELS = {str(level): level for level in range(16)}


def trace_lava_source(ex, state, lead):
    """Follow decreasing horizontal levels or the column feeding falling lava."""
    scope, memo = state.world_scope(), memo_for(state)
    dim = scope[0]
    if memo.lava_cooling(lead, dimension=dim):
        return None
    frontier = [(lead, 16)]
    levels = {}
    for depth in range(4):
        upstream = []
        for cell, downstream in frontier:
            if cell not in levels:
                block = mining_block(ex, cell, force=True)
                raw = (block.get("properties") or {}).get("level")
                level = _LEVELS.get(str(raw)) if bare(block.get("name")) == "lava" else None
                levels[cell] = (level, block)
            level, block = levels[cell]
            if level is None or (downstream < 8 and level >= downstream):
                continue
            if level == 0 and not memo.lava_cooling(cell, dimension=dim):
                if state.world_scope() != scope:
                    return None
                memo.observe_lava(cell, block, dimension=dim, fresh=True)
                if depth:
                    card_hit("C-1314", "沿已观测流浆向上游复核到静止源格")
                return cell
            if depth < 3 and level > 0:
                if level >= 8:
                    upstream.append((_above(cell), level))
                else:
                    upstream.extend((p, level) for p in _neighbors(cell))
        frontier = list(dict.fromkeys(upstream))
        if not frontier:
            break
    return None
