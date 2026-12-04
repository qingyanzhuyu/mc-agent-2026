"""One-cell cobblestone crossings for observed, same-level supply routes."""
from ..cardhit import card_hit
from ..runtime import Replan
from .base import failure, rec
from .items import AIR, SOLID_SUPPORT, bare, is_clear_space
from .mining import matches_fluid
from .mining_terrain import mining_block, mining_blocks
from .night_shelter import hostile_clear
from .reach_check import _protected
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block
from .voxel_cache import track_local_mutation


def place_one_cell_bridge(ex, state, gap, *, gap_kind):
    """Place one floor block from a dry bank to a second verified dry bank.

    No step is made until the caller re-observes the placed floor. Unknown
    support/headroom, wider gaps, and waterlogged clearance are rejected.
    """
    st = state.refresh_status(ex.client, max_age_s=0)
    if (st.get("ready") is not True or st.get("alive") is not True or not st.get("pos")
            or st.get("on_ground") is not True or state.in_safe_mode or state.active_escape_intent
            or state.safety_intent or state.get_recent_hurt() or not hostile_clear(st, 12)
            or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))):
        return False
    if not state.count("cobblestone"):
        return False
    sx, y, sz = block_cell(st["pos"])
    x, gy, z = gap
    dx, dz = x - sx, z - sz
    if gy != y - 1 or abs(dx) + abs(dz) != 1:
        return False
    near = (sx, gy, sz)
    far = (x + dx, gy, z + dz)
    clearance = [(bx, gy + h, bz) for bx, _, bz in (near, gap, far) for h in (1, 2)]
    if any(_protected(state, cell) for cell in (gap, far, *clearance[2:])):
        return False
    scope, epoch = state.world_scope(), ex._preempt_epoch
    dim = scope[0]
    blocks = mining_blocks(ex, (near, gap, far, *clearance), dimension=dim, force=True)
    name = bare(blocks[gap].get("name"))
    if ((name != "water" if gap_kind == "water" else name not in AIR - {"void_air"})
            or not all(bare(blocks[c].get("name")) in SOLID_SUPPORT and not matches_fluid(blocks[c])
                       for c in (near, far))
            or not all(is_clear_space(blocks[c]) and bare(blocks[c].get("name")) != "void_air"
                       and not matches_fluid(blocks[c]) for c in clearance)
            or not can_reach_block(ex, st, gap, reach=DIG_EYE_REACH, cache=blocks)):
        return False
    if state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent:
        raise Replan("垫桥前世界或安全状态变化")
    if gap_kind == "water":
        card_hit("C-1343", "原 C-1316：两端干地均可落脚，用一块圆石跨水沟补木")
    else:
        card_hit("C-1343", "原 C-1316：在近铁同层短路补一格圆石承重")
    try:
        with track_local_mutation(ex, state, gap, kind="place", dimension=dim):
            result = ex.place("cobblestone", list(gap), retries=0, stop_on=("hurt", "death"))
    except Replan as exc:
        code, extra = failure(exc)
        if (code not in {"no_support", "occupied", "protected_region", "place_failed", "out_of_reach"}
                or extra.get("cause") or extra.get("interrupted_by") or extra.get("dimension_changed")):
            raise
        yield rec("place", item="cobblestone", pos=list(gap), error_code=code)
        return False
    yield rec("place", result, item="cobblestone", pos=list(gap), reason="supplies_bridge")
    if (result.get("interrupted_by") or result.get("dimension_changed") or state.world_scope() != scope
            or ex._preempt_epoch != epoch or state.safety_intent):
        raise Replan("垫桥被安全层抢占或世界变化")
    return bare(mining_block(ex, gap, dimension=dim, force=True).get("name")) == "cobblestone"
