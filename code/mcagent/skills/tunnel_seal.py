"""Short-lived evidence that the last two-block tunnel seal separates a nearby mob."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import dist
from time import monotonic
from typing import TYPE_CHECKING, Any

from ..cardhit import card_hit
from ..client import ApiError, Client
from ..runtime import Replan, effective_hostile_flee_dist
from .items import PLACEABLE_BLOCKS, SOLID_SUPPORT, bare
from .sightline import Cell, Point3, block_cell, eye_pos, feet_pos, point3, voxel_line_cells
from .voxel_cache import get_block_snapshot

if TYPE_CHECKING:
    from ..runtime import State

_SEAL_TTL_S = 25.0
_SEAL_PROTECT_S = 30.0
_NEAR_THREAT_DIST = 9.5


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

    @property
    def cells(self) -> tuple[Cell, Cell]:
        x, y, z = self.foot
        return self.foot, (x, y + 1, z)

    def recent(self, state: State, max_age_s: float) -> bool:
        return (monotonic() - self.sealed_at < max_age_s
                and (state.world_scope(), state.connection_epoch) == self.world)

    def applies(self, state: State, st: dict) -> bool:
        hostile = st.get("nearest_hostile")
        intent = state.safety_intent
        health = st.get("health")
        intent_kind = (intent.get("kind") or intent.get("intent")) if isinstance(intent, dict) else intent
        return (
            self.recent(state, _SEAL_TTL_S)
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


def protected_tunnel_seal(state: State) -> TunnelSeal | None:
    """Protect the blocks briefly even if changed threats invalidate the hold."""
    seal = state.tunnel_seal
    return seal if seal is not None and seal.recent(state, _SEAL_PROTECT_S) else None


def _behind_other_wall(client: Any, st: dict, pos: Point3, mob: Point3, seal: TunnelSeal) -> bool:
    # Confirm both body and eye cover. An unloaded cell or a partial block
    # is not evidence that an off-axis mob is isolated.
    ey, my = eye_pos(st), eye_pos(mob)
    body_start = (pos[0], pos[1] + 0.5, pos[2])
    body_end = (mob[0], mob[1] + 0.5, mob[2])
    seal_cells = seal.cells
    dim = seal.world[0][0]
    return all(any(
        cell not in seal_cells and bare(get_block_snapshot(client, cell, force=True, dimension=dim).get("name"))
        in SOLID_SUPPORT
        for cell in voxel_line_cells(start, end)[1:-1]
    ) for start, end in ((ey, my), (body_start, body_end)))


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
        # §3.5 caps the scan at 40 entities; a saturated list is not complete.
        if not isinstance(rows, list) or not 0 < len(rows) < 40:
            return False
        seen_original = False
        expanded = len(rows) > 1
        y = seal.foot[1]
        ray_start = (pos[0], y + 0.5, pos[2])
        for row in rows:
            if not isinstance(row, dict):
                return False
            original = row.get("id") == seal.hostile_id
            seen_original |= original
            mob = point3(row.get("pos"), label="敌怪脚底坐标")
            distance = dist(pos, mob)
            name = bare(row.get("name"))
            # Keep longer-range threats in play when the safety threshold is larger.
            if not original and distance > _NEAR_THREAT_DIST:
                threshold = effective_hostile_flee_dist(state, name)
                if name == "creeper":
                    threshold = max(threshold, state.config.creeper_urgent_dist)
                if distance >= threshold:
                    continue
            if abs(mob[1] - y) <= 2 and seal.foot in voxel_line_cells(
                ray_start, (mob[0], y + 0.5, mob[2]),
            )[1:-1]:
                expanded |= not y - (2 if name == "enderman" else 0) <= mob[1] < y + 1
            elif not _behind_other_wall(client, st, pos, mob, seal):
                return False
            else:
                expanded = True
        if not seen_original:
            return False
        for cell in seal.cells:
            block = get_block_snapshot(client, cell, force=True, dimension=seal.world[0][0])
            if bare(block.get("name")) not in PLACEABLE_BLOCKS:
                return False
    except (ApiError, Replan):
        return False
    # Observation calls can race with a new hurt/status from the safety monitor.
    latest = state.st
    if state.tunnel_seal is not seal or latest.get("pos") != st.get("pos") or not seal.applies(state, latest):
        return False
    if expanded:
        card_hit("C-849", "双格封道仍完整，台阶或其他敌怪未破坏隔离")
    return True
