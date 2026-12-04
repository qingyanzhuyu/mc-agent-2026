"""Read-only API evidence shared by the local skill domains."""
from __future__ import annotations

import math
from dataclasses import dataclass
from time import monotonic

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import CONTACT_FIRE_BLOCKS, Replan, State, _move_coordinate, _move_position, _same_hostile
from .items import bare
from .voxel_cache import VoxelCache, get_block_snapshot, voxel_cache_for

WORKSITE_HOSTILE_Y_GAP = 4.0
_HOSTILE_SCAN_AGE_S = 0.75


def worksite_hostile_position(st, hostile, state, client, *, radius):
    """Match the §3.1 nearest hostile to direct, cached, or fresh §3.5 evidence."""
    pos = hostile.get("pos")
    if _move_position(pos):
        return pos
    distance = hostile.get("dist")
    if state is None or type(hostile.get("id")) is not int or not _move_coordinate(distance):
        return None
    origin = tuple(st["pos"])
    now = monotonic()
    scan = max((s for s in state.recent_entity_observations(after=now - _HOSTILE_SCAN_AGE_S)
                if s.origin == origin and s.radius >= distance and (not s.types or "hostile" in s.types)),
               key=lambda s: s.observed_at, default=None)
    if scan is not None:
        for row in scan.rows:
            if _same_hostile(hostile, row) and abs(math.dist(origin, row["pos"]) - distance) <= 0.5:
                return row["pos"]
    observe = getattr(client, "get_entities", None)
    if not callable(observe):
        return None
    scope = state.world_scope()
    try:
        result = observe(radius=radius, types=["hostile"])
    except ApiError:
        return None
    if result.get("ready") is False or state.world_scope() != scope:
        return None
    rows = result.get("entities") or []
    state.record_entity_observation(scope, now, origin, radius, ("hostile",), rows)
    return next((row["pos"] for row in rows
                 if isinstance(row, dict) and _same_hostile(hostile, row) and _move_position(row.get("pos"))), None)


@dataclass(frozen=True)
class CachedTerrain:
    """Read-only terrain input for candidate checks outside skill execution."""

    cache: VoxelCache
    dimension: str


def observation_state(ex) -> State | None:
    state = getattr(ex, "state", None)
    # Check the actual type: a Mock can synthesize .state or spoof __class__.
    return state if issubclass(type(state), State) else None


def observe_block(ex, pos, *, require_snapshot: bool = True, force: bool = False) -> dict:
    """§3.4 block evidence; only explicit name-only reads may accept a partial from the view."""
    if isinstance(ex, CachedTerrain):
        return ex.cache.peek_block(pos, dimension=ex.dimension, require_snapshot=require_snapshot)
    try:
        if (state := observation_state(ex)) is not None:
            return voxel_cache_for(state).get_block(
                ex.client, pos, dimension=state.st.get("dimension") or "overworld",
                require_snapshot=require_snapshot, force=force, name_only=not require_snapshot,
            )
        return get_block_snapshot(ex.client, pos, force=force, name_only=not require_snapshot)
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return {}
        raise


def fire_landing_blocked(ex, state: State, cell: tuple[int, int, int], dimension: str) -> bool:
    """Only veto remembered landing cells, not the server's unobserved A* path."""
    x, y, z = cell
    for at in (cell, (x, y + 1, z)):
        if not state.is_known_fire_cell(at, dimension):
            continue
        name = bare(observe_block(ex, at, force=True).get("name"))
        state.note_fire_cell(at, dimension, name)
        if not name or name in CONTACT_FIRE_BLOCKS:
            card_hit("C-227", "导航落点排除同维度近期火格")
            return True
    return False


def refresh_inventory(ex, state) -> dict:
    """§3.2 fresh bag snapshot for a skill's material or outcome check."""
    state.invalidate_inventory()
    try:
        return state.refresh_inventory(ex.client)
    except ApiError as exc:
        if exc.code == "not_ready":
            raise Replan("世界加载尚未就绪（not_ready），请等区块与实体到齐后重读背包") from exc
        raise


def completed_advancements(ex, *, require_ready: bool = True) -> set[str]:
    """§3.7 visible completed IDs without their namespace prefix."""
    try:
        observed = ex.client.advancements(status="completed", include_recipes=False)
    except ApiError as exc:
        if exc.code == "not_ready":
            return set()
        raise
    if require_ready and observed.get("ready") is not True:
        return set()
    return {bare(row["id"]) for row in observed.get("advancements") or ()
            if row.get("id") and row.get("status") == "completed"}
