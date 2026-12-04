"""Search hints for an Overworld bucket trip. A hint is never permission to scoop."""
from itertools import chain

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .items import bare
from .sightline import block_cell
from .world_memo import is_water_bucket_source, memo_for

WATER_TYPES = ("water", "water_cauldron")
WATER_SEARCH_RADIUS = 96


def is_water_source(block):
    return is_water_bucket_source(bare(block.get("name")), block.get("properties"))


def remembered_water(state):
    memo = memo_for(state)
    return dict.fromkeys(chain(
        (entry.pos for entry in memo.query("water")),
        memo.biome_or_landmark_positions("water_source|river|ocean|lake|lush_caves|dripstone_caves"),
    ))


def remember_scoop(state, pos, block):
    # Store the exact verified source as well as the feature near it. A later trip
    # still re-reads the source: a single source or a cauldron may have been drained.
    memo = memo_for(state)
    name = bare(block.get("name"))
    memo.mark_reachable(pos, category="water", block=name)
    memo.record_landmark("water_source", pos, meta={"block": name})
    card_hit("C-1219", "确认水桶入包，登记取水位置")


def scan_surface_water(ex, state):
    """§3.3 typed scan of exposed level-zero water; no approach to flowing water."""
    status = state.refresh_status(ex.client, max_age_s=0)
    if not state.ready or state.world_scope()[0] != "overworld":
        raise Replan("地表找水前区块未就绪或维度变化")
    scope, epoch = state.world_scope(), ex._preempt_epoch
    try:
        found = ex.client.find_blocks(types=["water"], radius=WATER_SEARCH_RADIUS,
                                      limit=64, properties={"level": 0})
    except ApiError as exc:
        if exc.code in ("not_ready", "not_loaded"):
            raise Replan("地表找水时区块尚未就绪") from exc
        raise
    after = state.refresh_status(ex.client, max_age_s=0)
    if (not state.ready or state.world_scope() != scope or ex._preempt_epoch != epoch
            or after.get("pos") != status.get("pos") or after.get("health", 20) < status.get("health", 20)):
        raise Replan("地表找水期间站位或安全状态变化")
    return {block_cell(row["pos"]) for row in found.get("blocks") or ()
            if row.get("pos") and is_water_source(row)}
