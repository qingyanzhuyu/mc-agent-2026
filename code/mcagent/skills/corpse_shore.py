"""Build a one- or two-block pickup stance from dry land, never from water."""
from math import dist

from ..cardhit import card_hit
from ..runtime import Replan
from .base import rec
from .items import AIR, bare
from .mining import CARDINALS
from .nav import PLACE_REACH, _dry_stance, _hop_stance, _wet_block
from .sightline import can_reach_block, feet_pos, foot_center
from .terrain_scan import WATERLOGGABLE_OR_SNOW_PROPS, terrain_blocks
from .voxel_cache import track_local_mutation, voxel_cache_for

_WATER = frozenset({"water", "flowing_water"})
_DRY_AIR = AIR - {"void_air"}


def _adjacent(cell):
    x, y, z = cell
    return ((x + dx, y, z + dz) for dx, dz in CARDINALS)


def _headroom(blocks, cell):
    return all(bare((block := blocks.get(p, {})).get("name")) in _DRY_AIR and not _wet_block(block)
               for p in _hop_stance(cell)[:2])


def _pad_ready(blocks, cell):
    return bare(blocks.get(_hop_stance(cell)[2], {}).get("name")) in _WATER and _headroom(blocks, cell)


def build_corpse_pad(ex, state, dim, target, *, guard, travel):
    """Walk from a verified bank onto new dry support close enough to pick up drops."""
    origin = yield from guard()
    x, y, z = target
    ends = [(x + dx, y + dy, z + dz) for dy in (0, 1)
            for dx, dz in (*CARDINALS, (0, 0))]
    # Don't replace water in the drop's own block; build beside it or below it.
    ends.remove((x, y + 1, z))
    cells = dict.fromkeys(p for end in ends for mid in (end, *_adjacent(end))
                          for p in (mid, *_adjacent(mid)))
    cache = voxel_cache_for(state)

    def observe(positions):
        return terrain_blocks(ex.client, positions, dimension=dim, cache=cache, force=True,
                              need_props=WATERLOGGABLE_OR_SNOW_PROPS, opaque=False,
                              reason="查验捡尸圆石落脚点的水格、净空和干岸")

    blocks = observe(p for cell in cells for p in _hop_stance(cell))
    stock = state.count("cobblestone")
    routes = []
    for end in ends:
        if not _pad_ready(blocks, end):
            continue
        for neighbor in _adjacent(end):
            if _dry_stance(blocks, neighbor, shore=True):
                routes.append((neighbor, end))
            elif stock >= 2 and _pad_ready(blocks, neighbor):
                routes.extend((bank, neighbor, end) for bank in _adjacent(neighbor)
                              if _dry_stance(blocks, bank, shore=True))
    route = min(routes, key=lambda r: (len(r), dist(foot_center(r[-1]), foot_center(target)),
                                      dist(origin, foot_center(r[0]))), default=None)
    if route is None:
        raise Replan("死亡点旁未确认可从干岸铺一至两格圆石")
    start, *pads = route
    yield from travel(foot_center(start))
    for dest in pads:
        yield from guard()
        st = state.st
        blocks = observe((*_hop_stance(start), *_hop_stance(dest)))
        floor = _hop_stance(dest)[2]
        if (not _dry_stance(blocks, start, shore=True) or not _pad_ready(blocks, dest)
                or dist(feet_pos(st), foot_center(start)) > 0.6
                or not can_reach_block(ex, st, floor, reach=PLACE_REACH)):
            raise Replan("捡尸垫块失去干地支撑、视线或净空")
        with track_local_mutation(ex, state, floor, dimension=dim):
            result = ex.place("cobblestone", list(floor), stop_on=("hurt", "death"), retries=0)
        yield rec("place", result, item="cobblestone", pos=list(floor), reason="corpse_shore_pad")
        yield from guard()
        if not _dry_stance(observe(_hop_stance(dest)), dest, shore=True):
            raise Replan("未确认捡尸圆石已形成干燥站位")
        card_hit("C-1344", "用圆石在浅水尸点旁形成干燥站位（C-1323）")
        yield from travel(foot_center(dest))
        start = dest
    return foot_center(start)
