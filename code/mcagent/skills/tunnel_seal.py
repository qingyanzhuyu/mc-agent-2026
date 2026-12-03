"""Short-lived evidence that the last two-block tunnel seal separates a nearby mob."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, Any

from ..client import ApiError, Client
from ..runtime import Replan, effective_hostile_flee_dist
from .items import PLACEABLE_BLOCKS, bare
from .sightline import Cell, block_cell, feet_pos, point3, voxel_line_cells
from .voxel_cache import get_block_snapshot

if TYPE_CHECKING:
    from ..runtime import State

_SEAL_TTL_S = 25.0


@dataclass(frozen=True, slots=True)
class TunnelSeal:
    foot: Cell
    stance: Cell
    hostile_id: int
    world: tuple[tuple[str, int, int], int]
    hurt_at: float
    hurt_seq: int | None
    health: float
    sealed_at: float = field(default_factory=monotonic)

    def applies(self, state: State, st: dict) -> bool:
        hostile = st.get("nearest_hostile")
        intent = state.safety_intent
        health = st.get("health")
        intent_kind = (intent.get("kind") or intent.get("intent")) if isinstance(intent, dict) else intent
        return (
            monotonic() - self.sealed_at < _SEAL_TTL_S
            and (state.world_scope(), state.connection_epoch) == self.world
            and state.last_hurt_at <= self.hurt_at and state.last_hurt_seq == self.hurt_seq
            and type(health) in (int, float) and health >= self.health
            and st.get("ready") is not False and st.get("alive") is not False and st.get("on_ground") is True
            and not any(st.get(key) for key in ("in_water", "submerged", "in_vehicle", "in_lava", "on_fire"))
            and not state.get_in_wall() and not state.has_contact_fire(st) and not state.get_support().get("risk")
            and intent_kind != "void_risk"
            and not (isinstance(intent, dict) and intent.get("source") == "hurt_interrupt"
                     and intent.get("at", 0.0) >= self.sealed_at)
            and isinstance(hostile, dict) and hostile.get("id") == self.hostile_id
        )


def tunnel_hostile_isolated(state: State, st: dict, client: Any) -> bool:
    seal = state.tunnel_seal
    if seal is None or not seal.applies(state, st):
        return False
    get_entities = getattr(client, "get_entities", None)
    if not callable(get_entities):
        return False
    try:
        pos = feet_pos(st)
        if block_cell(pos) != seal.stance:
            return False
        radius = max(12.0, effective_hostile_flee_dist(state, "skeleton"), state.config.creeper_urgent_dist)
        kwargs = {"timeout": 2.0} if isinstance(client, Client) else {}
        rows = get_entities(radius=radius, types=["hostile"], **kwargs).get("entities")
        # Don't hide an actionable second mob behind the first entry in /status.
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            return False
        if rows[0].get("id") != seal.hostile_id:
            return False
        mob = point3(rows[0].get("pos"), label="敌怪脚底坐标")
        x, y, z = seal.foot
        # Check the actual seal column in the horizontal ray. Endermen can be on
        # the lower side of the passage, with their head still at tunnel height.
        lower = 2 if bare(rows[0].get("name")) == "enderman" else 0
        if not y - lower <= mob[1] < y + 1:
            return False
        if seal.foot not in voxel_line_cells((pos[0], y + 0.5, pos[2]), (mob[0], y + 0.5, mob[2]))[1:-1]:
            return False
        for cell in (seal.foot, (x, y + 1, z)):
            block = get_block_snapshot(client, cell, force=True, dimension=seal.world[0][0])
            if bare(block.get("name")) not in PLACEABLE_BLOCKS:
                return False
    except (ApiError, Replan):
        return False
    # Observation calls can race with a new hurt/status from the safety monitor.
    latest = state.st
    return state.tunnel_seal is seal and latest.get("pos") == st.get("pos") and seal.applies(state, latest)
