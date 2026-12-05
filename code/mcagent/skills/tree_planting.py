"""Plant carried saplings on observed soil without leaving the current stance."""
from ..cardhit import card_hit
from ..runtime import Replan
from .base import failure, rec
from .items import AIR, bare
from .mining import CARDINALS
from .nav import overlaps_player_aabb
from .scout_terrain import safe_wood_stance
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block
from .terrain_scan import terrain_blocks
from .voxel_cache import track_local_mutation
from .world_memo import memo_for

_SAPLINGS = ("oak_sapling", "birch_sapling", "spruce_sapling", "jungle_sapling", "acacia_sapling",
             "cherry_sapling", "mangrove_propagule", "dark_oak_sapling", "pale_oak_sapling")
_GIANT_ONLY = {"dark_oak_sapling", "pale_oak_sapling"}
_SOIL = {"dirt", "grass_block", "coarse_dirt", "podzol", "rooted_dirt", "moss_block", "mud", "muddy_mangrove_roots"}
_OPEN = AIR - {"void_air"}


def plant_carried_sapling(ex, state, *, protected):
    stock = [item for item in _SAPLINGS if state.count(item) >= (4 if item in _GIANT_ONLY else 1)]
    if not stock or not safe_wood_stance(state, state.st):
        return False
    st = state.refresh_status(ex.client, max_age_s=0)
    if not safe_wood_stance(state, st):
        return False
    scope, epoch = state.world_scope(), ex._preempt_epoch
    origin = block_cell(st["pos"])
    memo = memo_for(state)
    x, y, z = origin
    singles = [((x + dx, y, z + dz),) for dx, dz in CARDINALS]
    giants = [tuple((x + dx * a, y, z + dz * b) for a in (1, 2) for b in (0, 1))
              for dx in (1, -1) for dz in (1, -1)]
    blocks = terrain_blocks(
        ex.client, ((a, y + h, b) for footprints in (singles, giants if any(i in _GIANT_ONLY for i in stock) else [])
                    for cells in footprints for a, _, b in cells for h in range(-1, 4)),
        dimension=scope[0], force=True, reason="脚边种树核验泥土和上方净空",
    )

    def suitable(cell, item):
        a, _, b = cell
        soil = bare(blocks.get((a, y - 1, b), {}).get("name"))
        return (soil in _SOIL and (soil not in ("mud", "muddy_mangrove_roots") or item == "mangrove_propagule")
                and not protected(cell) and not overlaps_player_aabb(st["pos"], cell)
                and all(bare(blocks.get((a, y + h, b), {}).get("name")) in _OPEN for h in range(4))
                and can_reach_block(ex, st, cell, reach=DIG_EYE_REACH, cache=blocks))

    planted = False
    for item in stock:
        for cells in giants if item in _GIANT_ONLY else singles:
            if not all(suitable(cell, item) for cell in cells):
                continue
            for cell in cells:
                now = state.refresh_status(ex.client, max_age_s=0)
                if (state.world_scope() != scope or ex._preempt_epoch != epoch
                        or block_cell(now.get("pos") or state.pos) != origin or not safe_wood_stance(state, now)
                        or overlaps_player_aabb(now["pos"], cell)):
                    raise Replan("种树时站位或安全状态变化")
                try:
                    with track_local_mutation(ex, state, cell, kind="place", dimension=scope[0]):
                        result = ex.place(item, pos=list(cell), retries=0, stop_on=("hurt", "death"))
                except Replan as err:
                    code, detail = failure(err)
                    if (code not in {"protected_region", "no_support", "occupied", "place_failed", "out_of_reach"}
                            or detail.get("cause") or detail.get("interrupted_by") or detail.get("dimension_changed")):
                        raise
                    yield rec("place", item=item, pos=cell, error_code=code)
                    if planted or code == "protected_region":
                        return planted
                    break
                yield rec("place", result, item=item, pos=cell, reason="plant_sapling")
                if result.get("interrupted_by") or result.get("dimension_changed"):
                    raise Replan("种树期间被安全层抢占或世界变化")
                if bare(result.get("placed")) != item:
                    return planted
                memo.record_landmark("planted_sapling", cell, dimension=scope[0], meta={"block": item})
                card_hit("C-1587", "把背包里的树苗种在脚边并登记位置")
                planted = True
            else:
                state.refresh_inventory(ex.client)
                return True
    return planted
