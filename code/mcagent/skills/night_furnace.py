"""Station evidence and local retry suppression for ordinary night smelting."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..runtime import Replan
from .furnace_lease import lease_book_for
from .items import bare
from .sightline import (
    EYE_HEIGHT_STANDING, STATION_EYE_REACH, Cell, Point3, block_cell, block_center, eye_pos, feet_pos,
)
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for

if TYPE_CHECKING:
    from ..runtime import State

_IRON_FURNACES = ("blast_furnace", "furnace")
_RETRY_DISTANCE = 6.0


def _carried(state: State) -> frozenset[str]:
    return frozenset(kind for kind in _IRON_FURNACES if state.count(kind) > 0)


def held_iron_furnaces(state: State) -> frozenset[str]:
    return frozenset() if state.inventory_dirty else _carried(state)


def _known_iron_furnaces(state: State, center: Point3, radius: float) -> set[Cell]:
    dim = state.world_scope()[0]
    memo, cache = memo_for(state), voxel_cache_for(state)
    cells = set(cache.observed_positions(
        _IRON_FURNACES, dimension=dim, origin=tuple(v - 0.5 for v in center), radius=radius, after=-math.inf,
    ))
    # Memo's furnace family also includes smokers; independent observed evidence above wins.
    smokers = set(memo.stations("smoker", dimension=dim))
    cells.update(cell for cell in memo.stations("furnace", dimension=dim)
                 if cell not in smokers and math.dist(center, block_center(cell)) <= radius)
    return cells


def local_iron_furnaces(state: State, st) -> frozenset[Cell]:
    """Station candidates in eye reach; execution confirms block type and line of sight."""
    try:
        center, feet = eye_pos(st), block_cell(st["pos"])
    except (KeyError, Replan):
        return frozenset()
    cells = _known_iron_furnaces(state, center, STATION_EYE_REACH)
    if not cells:
        return frozenset()
    scope = state.world_scope()
    dim = scope[0]
    memo, cache, book = memo_for(state), voxel_cache_for(state), lease_book_for(state)
    return frozenset(
        cell for cell in cells
        if not memo.is_blocked(cell, dimension=dim, category="station")
        and book.get_lease(cell, dimension=dim) is None
        and book.unleased_iron_window_retry_mode(cell, feet, scope=scope) != "deferred"
        and ((kind := bare(cache.peek_block(cell, dimension=dim).get("name"))) in _IRON_FURNACES or not kind)
    )


@dataclass(frozen=True, slots=True)
class NightFurnaceFailure:
    scope: tuple[str, int, int]
    server: str | None
    origin: Point3
    known: frozenset[Cell]
    held: frozenset[str]

    @classmethod
    def observe(cls, state: State, st) -> NightFurnaceFailure | None:
        try:
            origin = feet_pos(st)
        except Replan:
            return None
        # Include stations that could enter eye reach without truly leaving this work area.
        radius = _RETRY_DISTANCE + EYE_HEIGHT_STANDING + STATION_EYE_REACH
        return cls(state.world_scope(), st.get("server"), origin,
                   frozenset(_known_iron_furnaces(state, origin, radius)), _carried(state))

    def blocks(self, state: State, st, local: frozenset[Cell], held: frozenset[str]) -> bool:
        try:
            origin = feet_pos(st)
        except Replan:
            return True
        return (
            state.world_scope() == self.scope and st.get("server") == self.server
            and math.dist(origin, self.origin) < _RETRY_DISTANCE
            and local.issubset(self.known) and held.issubset(self.held)
        )
