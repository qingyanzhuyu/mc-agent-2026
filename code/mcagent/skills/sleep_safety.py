"""Safety preemption for threats that approach an occupied Overworld bed."""
from __future__ import annotations

import math

from ..cardhit import card_hit
from ..runtime import Replan, _accepts_keyword, _mob_name, _move_coordinate, _move_position, _sleeping_overworld
from .base import Skill, failure, rec
from .escape import _adjacent_dry_retreat
from .items import bare
from .nav_control import control_flee_burst
from .observations import observe_block
from .sightline import STATION_EYE_REACH, block_center, can_reach_block
from .survival_camp import _BED_FACING, _BEDS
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


def _confirmed_clicked_bed(ex, st, cell):
    """Verify the occupied head of the bed from this episode's successful sleep click."""
    if not can_reach_block(ex, st, cell, reach=STATION_EYE_REACH):
        return None
    block = observe_block(ex, cell, force=True)
    name, props = bare(block.get("name")), block.get("properties") or {}
    if name not in _BEDS:
        return None
    if props.get("part") == "foot":
        facing = props.get("facing")
        if facing not in _BED_FACING:
            return None
        dx, dz = _BED_FACING[facing]
        x, y, z = cell
        head = observe_block(ex, (x + dx, y, z + dz), force=True)
        props = head.get("properties") or {}
        if bare(head.get("name")) != name or props.get("facing") != facing:
            return None
    if props.get("part") == "head" and props.get("occupied") in (True, "true"):
        return cell
    return None


def _same_live_session(state, st, scope):
    return ((state.world_scope(), state.connection_epoch) == scope
            and st.get("ready") is True and st.get("alive") is not False)


class WakeTimedOutSleeper(Skill):
    """Rule-only cleanup after deciding to stop waiting for a night skip."""

    name = "wake_timed_out_sleeper"
    goal = "survival:wake_timed_out_sleeper"

    def __init__(self, scope, clicked_bed):
        super().__init__()
        self.scope = scope
        self.clicked_bed = clicked_bed

    def run(self, ex, state):
        st = state.refresh_status(ex.client, force_network=True)
        if not _same_live_session(state, st, self.scope) or not _sleeping_overworld(st):
            return
        bed = (_confirmed_clicked_bed(ex, st, self.clicked_bed) if self.clicked_bed is not None
               else find_occupied_bed(ex.client, st["pos"]))
        if bed is None:
            return
        fresh = state.refresh_status(ex.client, force_network=True)
        if (not _same_live_session(state, fresh, self.scope) or not _sleeping_overworld(fresh)
                or fresh["pos"] != st["pos"]):
            return
        # §4.4: clicking toggles sleep. Never retry if the first click may have woken us.
        if self.clicked_bed is not None:
            card_hit("C-1186", "超时后点本次入睡时记录且已复核占用的床")
        card_hit("C-1061", "超时后复核仍卧床，点床唤醒一次")
        receipt = ex.interact(pos=bed, stop_on=("death",), retries=0)
        yield rec("interact", receipt, pos=bed, purpose="sleep_timeout_wake")
        after = state.refresh_status(ex.client, force_network=True)
        if _same_live_session(state, after, self.scope) and after.get("is_sleeping") is not False:
            raise Replan("跳夜超时后点床，未确认已结束睡眠")


def wake_and_retreat(ex, state, sleeping_pos, scope, bed, threat):
    """§4.4: clicking the bed toggles sleep, so re-read after /stop and never retry blindly."""
    st = state.refresh_status(ex.client, force_network=True)
    pos = st.get("pos")
    if (not _same_live_session(state, st, scope) or st.get("is_sleeping") is not True
            or not _move_position(pos) or tuple(pos) != sleeping_pos):
        return
    card_hit("C-862", "卧床期间近敌逼近，抢占点床唤醒并撤离")
    for attempt in range(2):
        try:
            receipt = ex.interact(pos=bed, stop_on=("death",), retries=0)
        except Replan as exc:
            code, extra = failure(exc)
            if (code != "cannot_sleep" and not (code == "replan" and str(exc) == "cannot_sleep")
                    or extra.get("cause") == "death" or extra.get("dimension_changed")):
                return
            woke = False
            yield rec("interact", pos=bed, purpose="bed_threat_wake", error="cannot_sleep")
        else:
            yield rec("interact", receipt, pos=bed, purpose="bed_threat_wake")
            if receipt.get("woke") is not True or receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                return
            woke = True

        st = state.refresh_status(ex.client, force_network=True)
        if not _same_live_session(state, st, scope):
            return
        if st.get("is_sleeping") is False:
            if not woke:
                card_hit("C-1024", "点床超时但状态已确认下床，直接撤离")
            break
        pos = st.get("pos")
        if (attempt or woke or st.get("is_sleeping") is not True
                or not _move_position(pos) or tuple(pos) != sleeping_pos):
            return
        card_hit("C-1024", "点床超时后确认仍在原床，紧急抢占内补试一次")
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
