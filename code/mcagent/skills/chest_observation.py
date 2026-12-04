"""Observation-backed shape, access location, and stock for camp and field chests."""
from __future__ import annotations

from ..runtime import Executor, Replan, State
from .camp_access import ChestGeometry
from .camp_plan import aggregate_container, state_snap
from .items import bare
from .mine_return import is_underground_in_mine, recorded_mine_waypoints, recorded_workings
from .observations import observe_block
from .sightline import Cell, block_cell, feet_pos
from .windows import is_storage_window
from .world_memo import memo_for


_CLOCKWISE = {"north": (1, 0), "east": (0, 1), "south": (-1, 0), "west": (0, -1)}


def chest_location(ex: Executor, state: State, *, previous: dict | None = None) -> dict:
    stand = block_cell(feet_pos(state_snap(state)))
    sealed = state.is_in_sealed_shelter()
    shelter = (state.get_sealed_shelter() or {}) if sealed else {}
    workings = recorded_workings(state, stand)
    entry = workings[0] if workings else None
    if entry is None and shelter.get("kind") == "mine":
        for anchor in (shelter.get("pos"), *shelter.get("exit_cells", ())):
            if anchor and (workings := recorded_workings(state, anchor)):
                entry = workings[0]
                break
        if entry is None:
            for route in recorded_mine_waypoints(state, shelter=True):
                if any(block_cell(node) == stand for node in route):
                    entry = block_cell(route[0])
                    break
    if (previous and previous["stand"] == list(stand) and previous["sealed_shelter"] == sealed
            and previous["underground"] is not None and (entry is None or previous["mine_entry"] == list(entry))):
        return {}  # Reuse the observed location for another open from the same stance.
    underground = (entry is not None or (sealed and shelter.get("kind") != "surface_box")
                   or is_underground_in_mine(ex, state))
    return {"stand": stand, "sealed_shelter": sealed, "mine_entry": entry, "underground": underground}


def _chest_partner(ex: Executor, cell: Cell, geometry: ChestGeometry) -> Cell | None:
    # A left half connects clockwise from its facing; a right half connects counterclockwise.
    if geometry.body not in ("chest", "trapped_chest") or geometry.kind not in ("left", "right"):
        return None
    if (offset := _CLOCKWISE.get(geometry.facing)) is None:
        return None
    dx, dz = offset
    sign = 1 if geometry.kind == "left" else -1
    x, y, z = cell
    partner = x + sign * dx, y, z + sign * dz
    other = observe_block(ex, partner, force=True)
    props = other.get("properties") or {}
    opposite = "right" if sign == 1 else "left"
    return partner if (bare(other.get("name")) == geometry.body and props.get("type") == opposite
                       and props.get("facing") == geometry.facing) else None


def record_opened_chest(ex: Executor, state: State, cell: Cell, view: dict, geometry: ChestGeometry,
                        scope: tuple[str, int, int], epoch: int) -> None:
    memo = memo_for(state)
    partner = _chest_partner(ex, cell, geometry)
    location = chest_location(ex, state, previous=memo.chest_record(cell, dimension=scope[0]))
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("登记开箱站位时世界或安全状态已变")
    memo.record_chest(cell, dimension=scope[0], partner=partner, items=aggregate_container(view), **location)


def save_chest_view(state: State, dim: str, cell: Cell, view: dict, source: str) -> None:
    memo = memo_for(state)
    if view.get("interrupted_by") or view.get("dimension_changed"):
        raise Replan("存取后开箱确认被中断")
    if not is_storage_window(view):
        memo.invalidate_chest(cell, dimension=dim, reason="not_storage_window")
        raise Replan("存取后窗口未确认是箱子")
    memo.update_chest_items(cell, aggregate_container(view), dimension=dim, source=source)
