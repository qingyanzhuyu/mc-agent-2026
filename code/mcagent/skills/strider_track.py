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
from .terrain_scan import OCCLUDED, section_names, terrain_block, terrain_blocks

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
    dim = st.get("dimension")
    scope = state.world_scope()
    reason = "炽足兽轨道整段核验岩浆与顶棚，岩浆源仍读取液位"

    def roof_cells(x, z):
        return [(x, ly + dy, z) for dy in roof_span]

    def scan_missing(start):
        def missing():
            for i in range(start, length):
                x, z = sx + i * dx, sz + i * dz
                cell = (x, ly, z)
                if cell not in grid:
                    yield cell
                roof = roof_cells(x, z)
                if not any(bare(grid.get(at, {}).get("name")) in _ROOF_TYPES for at in roof):
                    yield from (at for at in roof if at not in grid)

        return section_names(ex.client, missing(), dimension=dim, force=True, reason=reason)

    names = scan_missing(0)
    for i in range(length):
        x, z = sx + i * dx, sz + i * dz
        cell = (x, ly, z)
        lava = grid.get(cell)
        if lava is None:
            name = names.get(cell)
            if not name or name in (OCCLUDED, "lava") or allow_repair:
                lava = observe_block(ex, cell, force=True)
                if lava.get("name"):
                    grid[cell] = lava
                card_hit("C-416", "轨道广扫缺少待验岩浆格，定点复查")
            else:
                # Known non-lava proves only that the intact track stops here.
                return i
        elif bare(lava.get("name")) == "lava" and (lava.get("properties") or {}).get("level") is None:
            # The capped find_blocks result (especially a summary row) may omit liquid level.
            lava = grid[cell] = observe_block(ex, cell, force=True)
        if not is_lava_source(lava):
            if not lava.get("name") or not (
                allow_repair and state.count("lava_bucket") >= 1 and can_reach_block(ex, st, cell, reach=STATION_EYE_REACH)
            ):
                return i
            yield from use_item_on(ex, state, cell, "lava_bucket")
            grid.clear()
            st = state.refresh_status(ex.client, max_age_s=0)
            if state.world_scope() != scope:
                return i
            if not is_lava_source(blk := observe_block(ex, cell, force=True)):
                return i
            grid[cell] = blk
            names = scan_missing(i)

        roof = roof_cells(x, z)
        if any(bare(grid.get(at, {}).get("name")) in _ROOF_TYPES or (
            at not in grid and names.get(at) in _ROOF_TYPES
        ) for at in roof):
            continue
        missing = [at for at in roof if at not in grid and names.get(at) in (None, OCCLUDED)]
        if missing:
            blocks = terrain_blocks(ex.client, missing, names={}, dimension=dim, force=True, reason=reason)
            grid.update((at, block) for at, block in blocks.items() if block.get("name"))
            card_hit("C-416", "轨道广扫缺少待验顶棚，批查该列未观测格")
            if any(bare(grid.get(at, {}).get("name")) in _ROOF_TYPES for at in missing):
                continue
        roof = (x, ly + 3, z)
        roof_name = bare(grid.get(roof, {}).get("name")) if roof in grid else names.get(roof)
        if not roof_name or roof_name == OCCLUDED or not (
            allow_repair and total_placeable(state) >= 1 and can_reach_block(ex, st, roof, reach=DIG_EYE_REACH)
        ):
            return i
        blk_name = pick_placeable(state)
        yield from _place_cell(ex, state, blk_name, roof)
        grid.clear()
        st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope:
            return i
        refresh_inventory(ex, state)
        names = scan_missing(i)
        block = terrain_block(ex.client, roof, names=names, dimension=dim, force=True, opaque=False, reason=reason)
        if bare(block.get("name")) not in _ROOF_TYPES:
            return i
        grid[roof] = block
    return length
