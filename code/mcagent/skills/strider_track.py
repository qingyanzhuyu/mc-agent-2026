"""Lava and roof checks for the overworld strider track."""
from __future__ import annotations

from collections.abc import Generator, Mapping
from typing import Any

from ..cardhit import card_hit
from ..runtime import Executor, State
from .interaction import use_item_on
from .items import PLACEABLE_BLOCKS, bare, pick_placeable, total_placeable
from .observations import observe_block, refresh_inventory
from .sightline import DIG_EYE_REACH, STATION_EYE_REACH, Cell, can_reach_block
from .t2_trials_oriented import _place_cell
from .voxel_cache import client_get_blocks_batch

_SCANNED_ROOFS = (
    "cobblestone", "cobbled_deepslate", "deepslate", "stone", "tuff", "andesite", "diorite", "granite",
    "dirt", "grass_block", "netherrack", "basalt", "blackstone", "obsidian", "bedrock", "oak_planks", "spruce_planks",
    "birch_planks", "dark_oak_planks", "sandstone", "bricks", "stone_bricks", "glass",
)
TRACK_SCAN_TYPES = ("lava", *_SCANNED_ROOFS)
_ROOF_TYPES = frozenset(_SCANNED_ROOFS).union(PLACEABLE_BLOCKS)


def is_lava_source(blk: Mapping[str, Any]) -> bool:
    return bare(blk.get("name")) == "lava" and (blk.get("properties") or {}).get("level") in (None, 0, "0")


def verify_overworld_lava_track(
    ex: Executor, state: State, st: dict, start_cell: Cell, dx: int, dz: int,
    grid: dict[Cell, dict], length: int = 55, *, allow_repair: bool = False,
) -> Generator[dict, None, int]:
    """Return the confirmed prefix length; the capped sphere may omit any track cell."""
    sx, ly, sz = start_cell
    roof_span = range(2, 16 if ly <= -50 else 7)
    for i in range(length):
        x, z = sx + i * dx, sz + i * dz
        cell = (x, ly, z)
        if cell not in grid:
            grid[cell] = observe_block(ex, cell, force=True)
            card_hit("C-416", "轨道广扫缺少待验岩浆格，定点复查")
        lava = grid[cell]
        if not is_lava_source(lava):
            if not lava.get("name") or not (
                allow_repair and state.count("lava_bucket") >= 1 and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH)
            ):
                return i
            yield from use_item_on(ex, state, cell, "lava_bucket")
            if not is_lava_source(blk := observe_block(ex, cell)):
                return i
            grid[cell] = blk

        roof_cells = [(x, ly + dy, z) for dy in roof_span]
        if any((blk := grid.get(at)) and bare(blk.get("name")) in _ROOF_TYPES for at in roof_cells):
            continue
        missing = [at for at in roof_cells if at not in grid]
        if missing:
            grid.update(client_get_blocks_batch(ex.client, missing, use_cache=False))
            card_hit("C-416", "轨道广扫缺少待验顶棚，批查该列未观测格")
            if any(bare(grid[at].get("name")) in _ROOF_TYPES for at in missing):
                continue
        roof = (x, ly + 3, z)
        if not grid[roof].get("name") or not (
            allow_repair and total_placeable(state) >= 1 and can_reach_block(ex, st, roof, reach=DIG_EYE_REACH)
        ):
            return i
        blk_name = pick_placeable(state)
        yield from _place_cell(ex, state, blk_name, roof)
        refresh_inventory(ex, state)
        grid[roof] = {"name": blk_name, "pos": list(roof)}
    return length
