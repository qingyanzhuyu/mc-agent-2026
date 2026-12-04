"""Read-only worksite check before a side goal starts a new iron batch."""
from __future__ import annotations

from types import SimpleNamespace

from ..client import ApiError
from ..runtime import Replan, State
from ..skills.furnace_lease import lease_book_for
from ..skills.iron import stations_for_item
from ..skills.items import bare
from ..skills.mine_return import _find_adjacent_table_spot
from ..skills.mining_terrain import mining_name, section_mining_blocks
from ..skills.night_shelter import hostile_clear
from ..skills.recipes import craft_window_backoff_reason
from ..skills.sightline import STATION_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from ..skills.world_memo import memo_for
from .starter_skills import (
    _craft_floor, _craft_tables_at, _dry_craft_stance, _excluded_table_spots,
    _is_protected, _table_world, can_afford_gear,
)


def furnace_worksite(state: State, client, *, check_table: bool) -> tuple[bool, bool]:
    """Return (usable iron furnace, local furnace crafting plan). Memo entries aren't block evidence."""
    kinds = stations_for_item("raw_iron")
    if not state.inventory_dirty and any(state.count(kind) for kind in kinds):
        return True, False
    st = state.snapshot()
    if client is None or not callable(getattr(client, "find_blocks", None)) or not _dry_craft_stance(state, st):
        return False, False
    scope = state.world_scope()
    dim = scope[0]
    feet = block_cell(st["pos"])
    terrain = SimpleNamespace(client=client, state=state)  # Read-only input for terrain helpers.
    check_table = (check_table and not state.inventory_dirty and hostile_clear(st, 8.0)
                   and can_afford_gear(state, "furnace", assume_no_table=False))
    types = (*kinds, "crafting_table") if check_table else kinds

    def still_here() -> bool:
        now = state.snapshot()
        return state.world_scope() == scope and now.get("pos") == st["pos"] and _dry_craft_stance(state, now)

    book = lease_book_for(state)
    memo = memo_for(state)
    world = _table_world(state, st)
    cooled_tables = _craft_tables_at(state, world, feet) if check_table else {}
    table_ready = False
    try:
        # §3.3 scans from the bot, not from its eyes; leave room for the eye height and block offset.
        found = client.find_blocks(types=list(types), radius=6, limit=12).get("blocks") or ()
        if not still_here() or (found and not _craft_floor(terrain, st["pos"])):
            return False, False
        candidates = []
        for block in found:
            kind = bare(block.get("name"))
            if kind not in types:
                continue
            try:
                pos = block_cell(block.get("pos"))
            except Replan:
                continue
            if kind == "crafting_table":
                if (pos in cooled_tables or _is_protected(pos)
                        or memo.is_blocked(pos, dimension=dim, category="station")):
                    continue
            elif (book.get_lease(pos, dimension=dim)
                  or book.unleased_iron_window_retry_mode(pos, feet, scope=scope) == "deferred"):
                continue
            candidates.append((kind, pos))
        names = section_mining_blocks(
            terrain, (pos for _, pos in candidates if eye_to_block_dist(st, pos) <= STATION_EYE_REACH),
            dimension=dim, force=True, need_props=False,
        )
        rays = {}
        for kind, pos in candidates:
            if kind == "crafting_table" and table_ready:
                continue
            if (can_reach_block(terrain, st, pos, reach=STATION_EYE_REACH, reject_waterlogged=True, cache=rays)
                    and mining_name(terrain, pos, dimension=dim, force=True, snapshot=names) == kind):
                if kind != "crafting_table":
                    return still_here(), False
                table_ready = True
        if (check_table and not table_ready and can_afford_gear(state, "furnace")
                and (state.count("crafting_table") or not craft_window_backoff_reason(state, "crafting_table"))):
            table_ready = _find_adjacent_table_spot(
                terrain, state, st, clear_cover=False, preserve_route=True,
                preserve_exit=True,
                excluded=_excluded_table_spots(state, (scope, st.get("server"), feet)).union(cooled_tables),
            ) is not None
        return False, table_ready and still_here()
    except ApiError as exc:
        if exc.code not in ("not_loaded", "not_ready"):
            raise
        return False, False
