"""Open the one solid block that hides a remembered lava source from above.

The lava ledger records every lava block a scan returns, including the top of a
covered lava lake: a level-0 source sits one block below a stone roof. The bucket
chain can stand on the dry ledge beside it, but ``can_reach_block`` never finds a
line of sight, so the expedition walks past, burns its budget and cools the pool.
Lava cannot rise, so cutting that single cover block from the dry side is safe and
turns the stance into a real work bank.
"""
from __future__ import annotations

from collections.abc import Generator

from ..cardhit import card_hit
from ..runtime import Executor, Replan, State
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .items import SOLID_SUPPORT, bare, best_pickaxe
from .nav import overlaps_player_aabb
from .sightline import DIG_EYE_REACH, Cell, block_cell, can_reach_block
from .voxel_cache import get_block_snapshot
from .world_memo import is_lava_bucket_source

_NOT_SOLID = frozenset({"", "air", "cave_air", "void_air", "unknown", "occluded"})
_FLUIDS = frozenset({"lava", "flowing_lava", "water", "flowing_water"})
_RETRYABLE_CUT_CODES = frozenset({"out_of_reach", "protected_region", "dig_unconfirmed"})
_PICK_RANK = {
    "wooden_pickaxe": 0, "golden_pickaxe": 0, "stone_pickaxe": 1, "copper_pickaxe": 1,
    "iron_pickaxe": 2, "diamond_pickaxe": 3, "netherite_pickaxe": 3,
}
_REQUIRED_RANK = {"wooden": 0, "stone": 1, "iron": 2, "diamond": 3}


def _solid_dry(block) -> bool:
    name = bare(block.get("name"))
    info = BLOCK_TABLE.get(name)
    return (bool(name) and name not in _NOT_SOLID and name in SOLID_SUPPORT
            and not (info and (info.fluid or info.danger or info.falling)))


def covered_source_roof(
    ex: Executor, status, source, *, reach: float = DIG_EYE_REACH, pick: str | None = None,
) -> Cell | None:
    """The single cover block above a source this stance cannot see, or None.

    Only a source strictly below the feet is eligible: lava cannot flow up into the
    stance, so opening the roof never floods the tread we stand on.
    """
    if not isinstance(status.get("pos"), (list, tuple)) or len(status["pos"]) < 3 or not source:
        return None
    stance = block_cell(status["pos"])
    sx, sy, sz = block_cell(source)
    if not 1 <= stance[1] - sy <= 2:
        return None
    cover = (sx, sy + 1, sz)
    if cover[::2] == stance[::2]:
        return None  # Our own feet/head column, not a side cover.
    if overlaps_player_aabb(status["pos"], cover):
        return None
    above = get_block_snapshot(ex.client, (sx, sy + 2, sz), force=True)
    above_name = bare(above.get("name"))
    above_info = BLOCK_TABLE.get(above_name)
    if above_name in _FLUIDS or (above_info and above_info.falling):
        return None  # Water or gravel above would pour into the opened source.
    block = get_block_snapshot(ex.client, cover, force=True)
    if not _solid_dry(block) or block.get("diggable") is False:
        return None
    info = BLOCK_TABLE.get(bare(block.get("name")))
    required = _REQUIRED_RANK.get(info.min_pickaxe) if info and info.min_pickaxe else 0
    if pick is not None and required > _PICK_RANK.get(pick, 0):
        return None  # Obsidian and iron-tier covers are not worth breaking a stone trip.
    if not can_reach_block(ex, status, cover, reach=reach):
        return None
    return cover


def _source_is_level_zero(ex: Executor, source) -> bool:
    block = get_block_snapshot(ex.client, source, force=True)
    return is_lava_bucket_source(bare(block.get("name")), block.get("properties"))


def _cut_pick(state: State, allowed_picks) -> str | None:
    pick = best_pickaxe(state)
    if pick and (not allowed_picks or pick in allowed_picks):
        return pick
    return next((p for p in (allowed_picks or ()) if state.count(p)), None)


def open_covered_source(
    ex: Executor, state: State, status, source, *, reach: float = DIG_EYE_REACH,
    allowed_picks=None, protected=None,
) -> Generator[dict, None, bool]:
    """Cut the solid block above a hidden level-0 source from the current dry stance.

    One action per yield. Returns False (no action) when the source is already
    visible, when the cover is not a plain solid block, or when any fluid/falling
    block sits above it.
    """
    if not _source_is_level_zero(ex, source):
        return False
    pick = _cut_pick(state, allowed_picks)
    if pick is None:
        return False
    cover = covered_source_roof(ex, status, source, reach=reach, pick=pick)
    if cover is None:
        return False
    if protected is not None and protected(cover):
        return False
    try:
        receipt = ex.dig(list(cover), collect=False, tool=pick, stop_on=("hurt", "death"), retries=0)
    except Replan as err:
        if failure(err)[0] in _RETRYABLE_CUT_CODES:
            return False
        raise
    yield rec("dig", receipt, pos=list(cover), reason="lava_cover_open")
    if receipt.get("interrupted_by") or receipt.get("stop_reason") == "interrupted":
        raise Replan("开岩浆盖板时动作被中断")
    if receipt.get("dimension_changed"):
        raise Replan("开岩浆盖板期间维度已改变")
    card_hit("C-1556", f"从未被遮挡的干地挖开岩浆源 {tuple(source)} 正上方盖板 {cover}，打通装桶视线")
    return True
