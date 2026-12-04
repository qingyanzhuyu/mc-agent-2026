"""Bounded last-resort tactics after two observed local flee stalls."""
from __future__ import annotations

import math
import time

from ..cardhit import card_hit
from .base import rec
from .combat_control import check_interrupted, level_backstep_clear
from .combat_eval import decide_combat_or_flee, observe_nearby_hostiles, stalled_flee_kind
from .encounter import _held_weapon_name, pillar_up, wait_attack_cooldown, weapon_cooldown_s
from .escape import (
    _avoids_recent_seal, _is_fast_breachable, _is_soft_overhang, _try_seal_underground_tunnel, _tunnel_mouth,
    is_dry_landing,
)
from .items import AIR, SOLID_SUPPORT, SkillTerrain, bare, best_pickaxe, total_placeable
from .safety_escape import _active_safety_kind
from .sightline import block_cell, can_reach_block, feet_pos, point3
from .tunnel_seal import tunnel_hostile_isolated
from .voxel_cache import voxel_cache_for

_OPEN_HEADROOM = AIR - {"void_air"}


def can_defend_from_stance(state, st):
    return (is_dry_landing(st) and state.hp > 0 and st.get("in_air") is not True
            and _active_safety_kind(state) != "void_risk" and state.get_in_wall() is None
            and not state.has_contact_fire(st) and not state.get_support().get("risk"))


def _safe_stance(state, st, scope):
    return (state.world_scope(), state.connection_epoch) == scope and can_defend_from_stance(state, st)


def _wall_pocket(ex, state, st, target, scope):
    """Cut one dry, walled cell directly away from the mob, then seal the old stance."""
    threat = point3(target["pos"])
    origin = block_cell(st["pos"])
    x, y, z = origin
    ax, az = st["pos"][0] - threat[0], st["pos"][2] - threat[2]
    if math.hypot(ax, az) < 0.1:
        return None
    dx, dz = ((1 if ax > 0 else -1), 0) if abs(ax) >= abs(az) else (0, (1 if az > 0 else -1))
    nx, nz = x + dx, z + dz
    pocket = nx, y, nz
    cuts = ((nx, y + 1, nz), pocket)
    shell = [(nx, y - 1, nz), (nx, y + 2, nz), (x, y + 2, z)]
    for dy in (0, 1):
        shell.extend(((nx + dx, y + dy, nz + dz), (nx - dz, y + dy, nz + dx),
                      (nx + dz, y + dy, nz - dx), (x - dz, y + dy, z + dx), (x + dz, y + dy, z - dx)))
    if not _avoids_recent_seal(state, *cuts):
        return None
    terrain = SkillTerrain(ex, (*cuts, *shell), fresh=True)
    if not all(terrain.name(p) in SOLID_SUPPORT for p in shell):
        return None
    pick = best_pickaxe(state)
    blocks = [terrain.block(p) for p in cuts]
    if not all(bare(b.get("name")) in SOLID_SUPPORT and _is_fast_breachable(b, bool(pick)) for b in blocks):
        return None
    card_hit("C-970", "濒死且无法垫高，向远敌侧开凿已核验的干燥封闭壁龛")
    if pick and any(not _is_soft_overhang(bare(b.get("name"))) for b in blocks) and _held_weapon_name(state, st) != pick:
        yield rec("equip", ex.equip(pick), item=pick, tactical="stalled_cover")
    for cell in cuts:
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope) or block_cell(st["pos"]) != origin or not can_reach_block(ex, st, cell):
            return False
        result = ex.dig(pos=list(cell), collect=False, stop_on=("death",))
        yield rec("dig", result, pos=list(cell), tactical="stalled_cover")
        check_interrupted(result)
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _safe_stance(state, st, scope) or block_cell(st["pos"]) != origin:
        return False
    entrance = [nx + 0.5, st["pos"][1], nz + 0.5]
    result = ex.move_to(pos=entrance, rng=0, timeout=1.2, retries=0, stop_on=("death",))
    yield rec("move_to", result, pos=entrance, tactical="stalled_cover")
    check_interrupted(result)
    st = state.refresh_status(ex.client, max_age_s=0)
    if not _safe_stance(state, st, scope) or block_cell(st["pos"]) != pocket:
        return False
    threat = next((e["pos"] for e in observe_nearby_hostiles(ex, state, radius=6, require_entities=True)
                   if e.get("id") == target["id"] and e.get("pos") is not None), None)
    if threat is None or _tunnel_mouth(tuple(st["pos"]), tuple(threat))[0] != origin:
        return False
    sealed = yield from _try_seal_underground_tunnel(ex, state, st, threat, voxel_cache_for(state), scope[0][0])
    return sealed and tunnel_hostile_isolated(state, state.st, ex.client)


def _take_cover(ex, state, st, target, kind, scope, blocks):
    """Prefer a jump-place pillar. A short pillar buys room, not verified clearance."""
    x, y, z = block_cell(st["pos"])
    terrain = SkillTerrain(ex, ((x, y + 2, z), (x, y + 3, z)), fresh=True)
    pillar = blocks and terrain.name((x, y + 2, z)) in _OPEN_HEADROOM
    if pillar:
        height = 2 if blocks >= 2 and terrain.name((x, y + 3, z)) in _OPEN_HEADROOM else 1
        card_hit("C-970", "贴身苦力怕或近战残血撤退停滞，优先原地跳垫")
        if (yield from pillar_up(ex, state, height=height)):
            return True, False
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope):
            return True, False
    if kind == "melee" and blocks >= 2 and target.get("pos") is not None:
        sealed = yield from _wall_pocket(ex, state, st, target, scope)
        if sealed is not None:
            return True, sealed
    return (True, False) if pillar else None


def stalled_flee_defense(ex, state):
    """Return (defensive dispatch used, sealed). Never chase or replace physical escape."""
    scope = (state.world_scope(), state.connection_epoch)
    last_hit = 0.0
    weapon = None
    for _ in range(3):
        if last_hit:
            wait_attack_cooldown(last_hit, weapon_cooldown_s(weapon))
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope):
            break
        if state.inventory_dirty:
            state.refresh_inventory(ex.client)
        decision = decide_combat_or_flee(ex, state, stalled=True)
        target = decision.target or {}
        kind = stalled_flee_kind(target)
        if not kind:
            break
        blocks = total_placeable(state)
        if kind == "creeper" or (blocks and (state.hp <= 3 or decision.action != "fight")):
            cover = yield from _take_cover(ex, state, st, target, kind, scope, blocks)
            if cover is not None:
                return cover
        if decision.action != "fight":
            break
        weapon = decision.weapon
        if _held_weapon_name(state, st) != weapon:
            yield rec("equip", ex.equip(weapon), item=weapon, tactical="stalled_counterattack")
            st = state.refresh_status(ex.client, max_age_s=0)
            if not _safe_stance(state, st, scope):
                return True, False
            decision = decide_combat_or_flee(ex, state, stalled=True)
            target = decision.target or {}
            kind = stalled_flee_kind(target)
            if kind == "creeper" or (kind and state.hp <= 3 and blocks):
                cover = yield from _take_cover(ex, state, st, target, kind, scope, blocks)
                if cover is not None:
                    return cover
            if decision.action != "fight" or decision.weapon != weapon:
                return True, False
        # §4.6 chase=false faces the observed target without ever pathfinding toward it.
        card_hit("C-970", "两次水平位移不足 0.35m，贴身近战怪改为原地单击反击")
        result = ex.attack(target["id"], timeout_ms=600, max_hits=1, chase=False, weapon="hand", stop_on=("death",))
        last_hit = time.monotonic()
        yield rec("attack", result, entity_id=target["id"], weapon=weapon, tactical="stalled_counterattack")
        check_interrupted(result)
        if not result.get("hits"):
            break
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope):
            break
        if state.hp <= 3 and blocks and not result.get("killed"):
            nearby = decide_combat_or_flee(ex, state, stalled=True).target or {}
            if kind := stalled_flee_kind(nearby):
                cover = yield from _take_cover(ex, state, st, nearby, kind, scope, blocks)
                if cover is not None:
                    return cover
        if target.get("pos") is not None:
            x, y, z = feet_pos(st)
            tx, _, tz = point3(target["pos"])
            if math.hypot(tx - x, tz - z) >= 0.1:
                yaw = math.atan2(x - tx, z - tz)
                if level_backstep_clear(ex, st, yaw, distance=0.5):
                    pos = [x + 0.5 * math.sin(yaw), y, z + 0.5 * math.cos(yaw)]
                    yield rec("move_to", ex.move_to(pos=pos, rng=0, timeout=0.8, retries=0, stop_on=("death",)),
                              pos=pos, tactical="stalled_backstep")
        if result.get("killed"):
            break
    return bool(last_hit), False
