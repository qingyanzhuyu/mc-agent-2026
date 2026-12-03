"""Safety preemption for threats that approach an occupied Overworld bed."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..runtime import _accepts_keyword, _mob_name, _move_coordinate, _move_position
from .base import rec
from .escape import _adjacent_dry_retreat
from .nav_control import control_flee_burst
from .sightline import block_center
from .survival_camp import _BEDS
from .voxel_cache import voxel_cache_for

_CREEPER_RADIUS = 10
_OTHER_HOSTILE_RADIUS = 6
_BED_RADIUS = 2


def observe_bed_threat(client, st):
    """Use §3.5, since §3.1's nearest hostile can mask a creeper."""
    nearest = st.get("nearest_hostile") or {}
    dist = nearest.get("dist")
    if _move_coordinate(dist) and dist > _CREEPER_RADIUS:
        return None
    observe = client.get_entities
    options = {"timeout": 0.75} if _accepts_keyword(observe, "timeout") else {}
    result = observe(radius=_CREEPER_RADIUS, types=["hostile"], **options)
    if result.get("ready") is False:
        return None
    best, rank = None, (True, math.inf)
    for mob in result.get("entities") or ():
        if not isinstance(mob, dict) or mob.get("type") != "hostile":
            continue
        pos, hp = mob.get("pos"), mob.get("health")
        if not _move_position(pos) or (_move_coordinate(hp) and hp <= 0):
            continue
        name = _mob_name(mob)
        creeper = name == "creeper"
        dist = math.dist(st["pos"], pos)
        if dist <= (_CREEPER_RADIUS if creeper else _OTHER_HOSTILE_RADIUS) and (not creeper, dist) < rank:
            best, rank = (name, dist, tuple(pos)), (not creeper, dist)
    return best


def find_occupied_bed(client, pos):
    # The sleeping pose can straddle the block boundary; don't guess its bed from floor(pos).
    result = client.find_blocks(types=list(_BEDS), radius=_BED_RADIUS, limit=1,
                                properties={"part": "head", "occupied": True})
    for row in result.get("blocks") or ():
        cell = row.get("pos")
        if _move_position(cell) and math.dist(pos, block_center(cell)) <= _BED_RADIUS:
            return cell
    return None


def wake_and_retreat(ex, state, sleeping_pos, scope, bed, threat):
    """§4.4: clicking the bed toggles sleep, so re-read after /stop and never retry blindly."""
    st = state.refresh_status(ex.client, force_network=True)
    pos = st.get("pos")
    if ((state.world_scope(), state.connection_epoch) != scope or st.get("ready") is not True
            or st.get("alive") is False or st.get("is_sleeping") is not True
            or not _move_position(pos) or tuple(pos) != sleeping_pos):
        return
    card_hit("C-862", "卧床期间近敌逼近，抢占点床唤醒并撤离")
    receipt = ex.interact(pos=bed, stop_on=("death",), retries=0)
    yield rec("interact", receipt, pos=bed, purpose="bed_threat_wake")
    if receipt.get("woke") is not True or receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        return

    st = state.refresh_status(ex.client, force_network=True)
    if ((state.world_scope(), state.connection_epoch) != scope or st.get("is_sleeping") is not False
            or st.get("ready") is not True or st.get("alive") is False):
        return
    if (yield from control_flee_burst(ex, state, threat)):
        return
    # A short, dry fallback when there is no verified sprint-jump runway.
    st = state.snapshot()
    pos = st.get("pos")
    if ((state.world_scope(), state.connection_epoch) != scope or not _move_position(pos)
            or st.get("is_sleeping") is not False or st.get("ready") is not True or st.get("alive") is False
            or st.get("on_ground") is not True or any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle"))):
        return
    dx, dz = pos[0] - threat[0], pos[2] - threat[2]
    if (length := math.hypot(dx, dz)) and (cell := _adjacent_dry_retreat(
        ex, tuple(pos), dx / length, dz / length, voxel_cache_for(state), st["dimension"],
    )) is not None:
        target = [cell[0] + 0.5, cell[1], cell[2] + 0.5]
        yield rec("move_to", ex.move_to(pos=target, rng=0, timeout=1.0, retries=0, stop_on=("death",)),
                  pos=target, purpose="bed_threat_retreat")
