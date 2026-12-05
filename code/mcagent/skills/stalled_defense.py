"""Last-resort cover and standing counterattacks after observed retreat stalls."""
from __future__ import annotations

import math
import time
from contextlib import closing

from ..cardhit import card_hit
from ..client import ApiError, _is_falling_block
from ..runtime import Replan, safety_hostiles_overwhelming, safety_mob_screened
from .base import failure, rec
from .combat_control import check_interrupted, dry_combat_stance, level_backstep_clear
from .combat_eval import (
    RANGED_MOBS, STALLED_FLEE_CONTACT_RANGE, STALLED_FLEE_COUNTER_DETECT_RANGE,
    STALLED_FLEE_STRIKE_RANGE, STALLED_FLEE_TRACK_RANGE, best_melee_weapon,
    _counterattack_terrain_blocked, decide_combat_or_flee, evaluate_combat_power, observe_nearby_hostiles,
    stalled_flee_kind,
)
from .encounter import _held_weapon_name, _target_aim_point, pillar_up, wait_attack_cooldown, weapon_cooldown_s
from .escape import (
    _avoids_recent_seal, _is_fast_breachable, _is_soft_overhang, _try_seal_underground_tunnel, _tunnel_mouth,
    is_dry_landing,
)
from .camp_plan import is_protected_cell
from .items import (
    AIR, PLACEABLE_BLOCKS, SOLID_SUPPORT, SkillTerrain, bare, best_pickaxe, pick_placeable, total_placeable,
)
from .safety_escape import _active_safety_kind
from .sightline import (
    ENTITY_EYE_REACH, block_cell, can_reach_block, eye_pos, eye_to_point_dist, feet_pos, point3,
    ray_clear_to_point,
)
from .stalled_cover import emergency_stalled_cover
from .tunnel_seal import tunnel_hostile_isolated
from .voxel_cache import voxel_cache_for

_OPEN_HEADROOM = AIR - {"void_air"}
_COUNTER_COVER_HP = 8
_MAX_STRIKES = 4
_RETURN_WAIT_S = 1.2
_EXTENDED_RETURN_WAIT_S = 2.0
_RETURN_POLL_S = 0.15
_PILLAR_STRIKE_RANGE = 3.5
_LOW_HP_LAST_STAND = frozenset({"zombie", "husk", "zombie_villager", "spider", "cave_spider", "drowned"})
_PILLAR_RANGED_RADIUS = 16  # Same outer threat ring as the tactical evaluator.
# §3.5 does not expose mob equipment; don't assume drowned or piglins are melee-only.
_PILLAR_RANGED = RANGED_MOBS | {
    "drowned", "piglin", "witch", "blaze", "ghast", "shulker", "breeze", "guardian",
    "elder_guardian", "evoker", "warden", "wither", "ender_dragon",
}


def can_defend_from_stance(state, st):
    return (is_dry_landing(st) and dry_combat_stance(st) and state.hp > 0 and st.get("in_air") is not True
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
        return False
    dx, dz = ((1 if ax > 0 else -1), 0) if abs(ax) >= abs(az) else (0, (1 if az > 0 else -1))
    nx, nz = x + dx, z + dz
    pocket = nx, y, nz
    cuts = ((nx, y + 1, nz), pocket)
    shell = [(nx, y - 1, nz), (nx, y + 2, nz), (x, y + 2, z)]
    for dy in (0, 1):
        shell.extend(((nx + dx, y + dy, nz + dz), (nx - dz, y + dy, nz + dx),
                      (nx + dz, y + dy, nz - dx), (x - dz, y + dy, z + dx), (x + dz, y + dy, z - dx)))
    if not _avoids_recent_seal(state, *cuts):
        return False
    terrain = SkillTerrain(ex, (*cuts, *shell), fresh=True)
    if not all(terrain.name(p) in SOLID_SUPPORT for p in shell):
        return False
    pick = best_pickaxe(state)
    blocks = [terrain.block(p) for p in cuts]
    if not all(bare(b.get("name")) in SOLID_SUPPORT and _is_fast_breachable(b, bool(pick)) for b in blocks):
        return False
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


def _pillar_hostiles(ex, state):
    hostiles = observe_nearby_hostiles(ex, state, radius=_PILLAR_RANGED_RADIUS, require_entities=True)
    if any(bare(mob.get("name")).strip().lower() in _PILLAR_RANGED for mob in hostiles):
        return None
    return hostiles


def _defend_pillar(ex, state, top, scope, target_id):
    # Releasing continuous jump can leave the bot airborne for the remainder of a jump.
    deadline = time.monotonic() + 0.5
    st = state.refresh_status(ex.client, max_age_s=0)
    while st.get("on_ground") is False and _above_pillar(st, top) and time.monotonic() < deadline:
        time.sleep(0.05)
        st = state.refresh_status(ex.client, max_age_s=0)
    if not _safe_stance(state, st, scope) or block_cell(st["pos"]) != top:
        return False
    support = top[0], top[1] - 1, top[2]
    if SkillTerrain(ex, (support,), fresh=True).name(support) not in PLACEABLE_BLOCKS:
        return False

    hp = state.hp
    for strikes in range(_MAX_STRIKES + 1):
        if not _safe_stance(state, st, scope) or block_cell(st["pos"]) != top or state.hp < hp:
            return False
        hostiles = _pillar_hostiles(ex, state)
        if hostiles is None:
            return False
        target = None
        for mob in hostiles:
            if mob["dist"] > _PILLAR_STRIKE_RANGE:
                break
            if (stalled_flee_kind(mob, radius=_PILLAR_STRIKE_RANGE) != "melee" or mob.get("pos") is None
                    or st["pos"][1] - point3(mob["pos"])[1] < 2.0):
                return False  # A climber or another enemy now reaches our perch.
            if mob["id"] == target_id:
                target = mob
        if target is None or strikes == _MAX_STRIKES or state.in_safe_mode:
            return True
        weapon = best_melee_weapon(state, st)
        aim = _target_aim_point(target)
        if not weapon or eye_to_point_dist(st, aim) > ENTITY_EYE_REACH or not ray_clear_to_point(ex, eye_pos(st), aim):
            return True

        card_hit("C-1029", "两格柱顶站稳，向下原地补刀且不追击")
        try:
            result = ex.attack(target_id, timeout_ms=600, max_hits=1, chase=False, weapon=weapon, stop_on=("death",))
        except (ApiError, Replan) as err:
            code, _ = failure(err)
            if code not in ("no_such_entity", "out_of_reach", "blocked_by_wall"):
                raise
            yield rec("attack", entity_id=target_id, weapon=weapon, tactical="stalled_pillar_defense", error_code=code)
            target_id = None
        else:
            landed_at = time.monotonic()
            yield rec("attack", result, entity_id=target_id, weapon=weapon, tactical="stalled_pillar_defense")
            check_interrupted(result)
            if result.get("killed") or not result.get("hits"):
                target_id = None
            elif strikes + 1 < _MAX_STRIKES:
                interval_ms = result.get("interval_ms")
                wait_attack_cooldown(landed_at, max(
                    weapon_cooldown_s(weapon), interval_ms / 1000 if type(interval_ms) in (int, float) else 0,
                ))
        st = state.refresh_status(ex.client, max_age_s=0)


def _above_pillar(st, top):
    pos = st.get("pos")
    return (pos is not None and st.get("alive") is not False and st.get("ready") is not False
            and not (st.get("in_water") or st.get("in_lava"))
            and block_cell(pos)[::2] == top[::2] and pos[1] >= top[1])


def _take_cover(ex, state, st, target, scope, blocks, *, kind, legacy_cover, allow_pocket):
    x, y, z = block_cell(st["pos"])
    terrain = SkillTerrain(ex, ((x, y + 2, z), (x, y + 3, z)), fresh=True)
    height = 0
    if terrain.name((x, y + 2, z)) in _OPEN_HEADROOM:
        if blocks >= 2 and terrain.name((x, y + 3, z)) in _OPEN_HEADROOM:
            height = 2
        elif legacy_cover:
            height = 1
    if height and kind == "melee" and _pillar_hostiles(ex, state) is None:
        height = 0  # An exposed pillar is not cover from ranged attacks.
    if height == 2 and kind == "melee":
        card_hit("C-1029", "连续两次近战撤退停滞，优先原地垫高两格")
        yield from pillar_up(ex, state, height=2)
        if (yield from _defend_pillar(ex, state, (x, y + 2, z), scope, target["id"])):
            card_hit("C-1029", "确认两格柱顶护身完成，免验水平撤退")
            return "pillar"
        return False  # A failed perch goes back to ordinary escape, not a ground-combat backstep.
    if height:
        card_hit("C-970", "贴身险情或击退留下空窗，优先原地跳垫")
        if (yield from pillar_up(ex, state, height=height)):
            return "pillar"
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope):
            return None
    if kind == "creeper" and target["dist"] > STALLED_FLEE_CONTACT_RANGE:
        def check_stance(fresh):
            return _safe_stance(state, fresh, scope) and block_cell(fresh["pos"]) == (x, y, z)

        if check_stance(st) and (yield from emergency_stalled_cover(ex, state, st, target, check_stance)):
            return "sealed"
    if allow_pocket and blocks >= 2 and target.get("pos") is not None:
        if (yield from _wall_pocket(ex, state, st, target, scope)):
            return "sealed"
    return None


def _backstep(ex, st, target_pos):
    x, y, z = feet_pos(st)
    tx, _, tz = point3(target_pos)
    if math.hypot(tx - x, tz - z) < 0.1:
        return
    yaw = math.atan2(x - tx, z - tz)
    if level_backstep_clear(ex, st, yaw, distance=0.5):
        pos = [x + 0.5 * math.sin(yaw), y, z + 0.5 * math.cos(yaw)]
        result = ex.move_to(pos=pos, rng=0, timeout=0.8, retries=0, stop_on=("death",))
        yield rec("move_to", result, pos=pos, tactical="stalled_backstep")
        check_interrupted(result)


class StalledDefense:
    """Defense progress survives a preemption between actions, including during cover."""

    def __init__(self, counter_target=None, *, breakout=None):
        self.counter_target = counter_target
        self.breakout = breakout
        self.acted = False
        self.struck = False
        self.killed = False

    def run(self, ex, state):
        steps = (_defend(ex, state) if self.counter_target is None
                 else _locked_counterattack(ex, state, self.counter_target, breakout=self.breakout))
        with closing(steps) as gen:
            while True:
                try:
                    step = next(gen)
                except StopIteration as done:
                    return done.value
                result = step.get("result")
                if step["op"] == "attack" and result:
                    self.struck |= bool(result.get("hits"))
                    self.killed |= bool(result.get("killed"))
                if result and not step.get("error_code") and (
                    (step["op"] == "dig" and result.get("dug"))
                    or (step["op"] == "place" and result.get("placed"))
                    or (step["op"] == "attack" and (result.get("hits") or result.get("killed")))
                ):
                    self.acted = True
                yield step


def _counter_cover(ex, state, st, target, scope):
    base = block_cell(st["pos"])

    def check_stance(fresh):
        return _safe_stance(state, fresh, scope) and block_cell(fresh["pos"]) == base

    if (yield from emergency_stalled_cover(ex, state, st, target, check_stance)):
        return "sealed"
    st = state.refresh_status(ex.client, max_age_s=0)
    if check_stance(st) and (blocks := total_placeable(state)):
        return (yield from _take_cover(
            ex, state, st, target, scope, blocks, kind="melee", legacy_cover=True, allow_pocket=True,
        )) or None
    return None


def _dig_stance_ok(state, st, scope) -> bool:
    return ((state.world_scope(), state.connection_epoch) == scope and st.get("ready") is not False
            and st.get("alive") is not False and st.get("on_ground") is True and state.hp > 0
            and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
            and not state.has_contact_fire(st) and state.get_in_wall() is None
            and not state.get_support().get("risk"))


def _dig_down_cover(ex, state, st, target, scope):
    """Empty hands: cut two cells under us and cap the shaft with any placeable block.

    Returns "sealed" only after reading the placed cap back; anything else returns None
    so the caller can fall through to the ordinary retreat.
    """
    if bare(target.get("name")).strip().lower() == "creeper":
        return None
    pos = st.get("pos")
    if not _dig_stance_ok(state, st, scope) or pos is None:
        return None
    dist = target.get("dist")
    if type(dist) not in (int, float) or dist > STALLED_FLEE_COUNTER_DETECT_RANGE:
        return None
    x, y, z = block_cell(pos)
    cap = (x, y, z)
    floors = ((x, y - 1, z), (x, y - 2, z))
    walls = tuple((x + dx, y + dy, z + dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                  for dy in (-1, -2))
    terrain = SkillTerrain(ex, (*floors, *walls, cap), fresh=True)
    for cell in floors:
        block = terrain.block(cell)
        name = bare(block.get("name"))
        if (name not in SOLID_SUPPORT or _is_falling_block(name) or block.get("diggable") is False
                or is_protected_cell(cell)):
            return None
    if any(bare(terrain.block(cell).get("name")) not in SOLID_SUPPORT for cell in walls):
        return None
    if bare(terrain.name(cap)) not in _OPEN_HEADROOM or bare(terrain.name((x, y + 1, z))) not in _OPEN_HEADROOM:
        return None
    card_hit("C-1514", "无近战武器且贴身达门槛，原地下挖两格并封顶")
    for cell in floors:
        if not _dig_stance_ok(state, state.refresh_status(ex.client, max_age_s=0), scope):
            return None
        try:
            result = ex.dig(pos=list(cell), collect=True, tool=None, stop_on=("death",))
        except (ApiError, Replan) as err:
            code, _ = failure(err)
            yield rec("dig", pos=list(cell), collect=True, error_code=code, tactical="stalled_dig_cover")
            return None
        yield rec("dig", result, pos=list(cell), collect=True, tactical="stalled_dig_cover")
        check_interrupted(result)
        deadline = time.monotonic() + 2.0
        while state.st.get("on_ground") is not True and time.monotonic() < deadline:
            time.sleep(_RETURN_POLL_S)
            state.refresh_status(ex.client, max_age_s=0)
    fresh = state.refresh_status(ex.client, max_age_s=0)
    fresh_pos = fresh.get("pos") if isinstance(fresh, dict) else None
    if (fresh_pos is None or not _dig_stance_ok(state, fresh, scope)
            or block_cell(fresh_pos) != (x, y - 2, z)):
        return None
    state.refresh_inventory(ex.client)
    item = pick_placeable(state)
    if not item:
        return None
    try:
        result = ex.place(item, pos=list(cap), stop_on=("death",))
    except (ApiError, Replan) as err:
        code, _ = failure(err)
        yield rec("place", item=item, pos=list(cap), error_code=code, tactical="stalled_dig_cover")
        return None
    yield rec("place", result, item=item, pos=list(cap), tactical="stalled_dig_cover")
    check_interrupted(result)
    if bare(SkillTerrain(ex, (cap,), fresh=True).name(cap)) != bare(item):
        return None
    card_hit("C-1514", "两格竖井封顶后重新读取，原地掩护已建立")
    return "sealed"


def _locked_counterattack(ex, state, identity, *, breakout=None):
    """Hold this target through knockback and cooldown; physical hazards can still preempt."""
    scope = (state.world_scope(), state.connection_epoch)
    name, target_id = identity
    last_hit = None
    weapon, retreat_hp, strike_range = breakout or (None, _COUNTER_COVER_HP, STALLED_FLEE_STRIKE_RANGE)
    cooldown = 0.0
    wait_until = None
    waiting_for_reach = False
    while True:
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope):
            return None
        seen = observe_nearby_hostiles(ex, state, radius=max(6.0, STALLED_FLEE_TRACK_RANGE), require_entities=True)
        if safety_hostiles_overwhelming(state, st, ex.client, rows=seen):
            return None
        target = next((mob for mob in seen if mob["id"] == target_id and bare(mob["name"]) == name), None)
        if target is None:
            if breakout is not None:
                return None  # A vanished target is not a confirmed L5 kill or seal.
            return "clear"
        if breakout is not None and state.inventory_dirty:
            state.refresh_inventory(ex.client)
        if breakout is not None and (not weapon or state.count(weapon) < 1 or state.hp < retreat_hp):
            # The seal accepts soil or planks too; requiring rock here would 0s-fail a dispatched cover.
            if not total_placeable(state):
                return None
            if best_pickaxe(state) and not state.count("cobblestone"):
                card_hit("C-1391", "L5 有镐但无圆石，改用泥土或木板围盒")
            base = block_cell(st["pos"])
            if (yield from emergency_stalled_cover(
                ex, state, st, target,
                lambda fresh: _safe_stance(state, fresh, scope) and block_cell(fresh["pos"]) == base,
                cobblestone_only=True,
            )):
                card_hit("C-1342", "L5 已围成可验收且能出洞的四壁封顶")
                return "sealed"
            return None  # Do not wait or swing after a failed seal.
        if (breakout is None and not (best_melee_weapon(state, st) or best_pickaxe(state))
                and target["dist"] <= strike_range):
            if (yield from _dig_down_cover(ex, state, st, target, scope)) == "sealed":
                return "sealed"
            if total_placeable(state):
                if (cover := (yield from _counter_cover(ex, state, st, target, scope))) is not None:
                    return cover
            return None  # Do not keep backpedalling empty-handed; the caller falls back to escape.
        close = [mob for mob in seen if mob["dist"] <= strike_range
                 and not safety_mob_screened(state, st, mob, client=ex.client)]
        if evaluate_combat_power(state, close).force_flee:
            return None  # A new hard-veto threat takes precedence over the locked melee target.
        if state.inventory_dirty:
            state.refresh_inventory(ex.client)
        last_stand = (state.hp <= 4 and len(seen) == 1 and len(close) == 1
                      and bare(close[0]["name"]).strip().lower() in _LOW_HP_LAST_STAND)
        if last_stand:
            card_hit("C-1514", f"残血 {state.hp:.1f} 仍对单只 {bare(close[0]['name'])} 原地还手")
        if (breakout is None and state.hp < retreat_hp and not last_stand) or state.in_safe_mode:
            return (yield from _counter_cover(ex, state, st, target, scope))
        if last_hit is not None:
            wait_attack_cooldown(last_hit, cooldown)
            last_hit = None
            continue  # Recheck stance, HP and the same target after the cooldown.
        extended = (breakout is None and strike_range < target["dist"] <= STALLED_FLEE_COUNTER_DETECT_RANGE)
        aim = _target_aim_point(target) if target.get("pos") is not None else None
        reachable = aim is not None and eye_to_point_dist(st, aim) <= ENTITY_EYE_REACH
        if target["dist"] > strike_range and not (extended and reachable):
            if breakout is not None:
                return None
            now = time.monotonic()
            if wait_until is None or (extended and not waiting_for_reach):
                waiting_for_reach = extended
                wait_until = now + (_EXTENDED_RETURN_WAIT_S if extended else _RETURN_WAIT_S)
                if extended:
                    card_hit("C-1347", "锁定近战怪尚未进入眼距，原地有界等近")
            remaining = wait_until - now
            if remaining <= 0:
                if waiting_for_reach:
                    card_hit("C-1347", "等近超时仍挥不到锁定目标，改试原地掩护")
                    return (yield from _counter_cover(ex, state, st, target, scope)) or "hold"
                break
            time.sleep(min(_RETURN_POLL_S, remaining))
            continue
        if (not reachable or abs(st["pos"][1] - target["pos"][1]) > 2.5
                or safety_mob_screened(state, st, target, client=ex.client)
                or _counterattack_terrain_blocked(ex.client, state, st, target, fresh=True)
                or not ray_clear_to_point(ex, eye_pos(st), aim)):
            if extended or waiting_for_reach:
                return (yield from _counter_cover(ex, state, st, target, scope)) or "hold"
            break
        weapon = weapon if breakout is not None else best_melee_weapon(state, st) or best_pickaxe(state) or "hand"
        if breakout is None and weapon == "hand":
            cover = yield from _counter_cover(ex, state, st, target, scope)
            return cover if cover is not None else "hold"
        # §4.6: chase=false faces the target automatically, without chasing or auto-pickup.
        if extended:
            card_hit("C-1347", "锁定目标在旧挥击圈外但眼距和射线通过，原地挥击")
        card_hit("C-1328", f"两次撤退无位移后锁定 {name}，原地用 {weapon} 反击")
        try:
            result = ex.attack(target_id, timeout_ms=600, max_hits=1, chase=False, weapon=weapon, stop_on=("death",))
        except (ApiError, Replan) as err:
            code, _ = failure(err)
            if code not in ("no_such_entity", "out_of_reach", "blocked_by_wall"):
                raise
            yield rec("attack", entity_id=target_id, weapon=weapon, tactical="stalled_counterattack", error_code=code)
            if code != "no_such_entity" and (extended or waiting_for_reach):
                return (yield from _counter_cover(ex, state, st, target, scope)) or "hold"
            break
        last_hit = time.monotonic()
        interval = result.get("interval_ms")
        actual_weapon = result.get("weapon", _held_weapon_name(state, st) if weapon == "hand" else weapon)
        cooldown = max(weapon_cooldown_s(actual_weapon),
                       interval / 1000 if type(interval) in (int, float) else 0)
        yield rec("attack", result, entity_id=target_id, weapon=weapon, tactical="stalled_counterattack")
        check_interrupted(result)
        if result.get("killed"):
            state.refresh_status(ex.client, max_age_s=0)
            return "fought"
        if not result.get("hits"):
            break
        wait_until = None
        waiting_for_reach = False
    if breakout is not None:
        return None
    # Don't report a kill or seal when the world hasn't confirmed either. Pace rechecks
    # of inaccessible enemies or impossible cover without entering the flee fallback.
    time.sleep(_RETURN_WAIT_S)
    return "hold"


def _defend(ex, state):
    scope = (state.world_scope(), state.connection_epoch)
    locked_id = None
    cool_since = None
    cooldown_s = 0.0
    wait_until = None
    strikes = 0
    cover_checked = 0
    equipped_this_round = False
    while True:
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope):
            return None
        if state.inventory_dirty:
            state.refresh_inventory(ex.client)
        decision = decide_combat_or_flee(ex, state, stalled=True, locked_target_id=locked_id)
        target = decision.target
        if not target:
            break
        kind = stalled_flee_kind(target, radius=STALLED_FLEE_TRACK_RANGE)
        blocks = total_placeable(state)
        critical = state.hp <= 3
        out_of_reach = target["dist"] > STALLED_FLEE_STRIKE_RANGE
        cover_priority = 2 if critical or kind == "creeper" else 1
        legacy_cover = cover_priority == 2 or decision.action != "fight" or not stalled_flee_kind(target)
        if (blocks and cover_priority > cover_checked
                and (legacy_cover or (kind == "melee" and blocks >= 2))):
            cover_checked = cover_priority
            if kind == "creeper" and target["dist"] > STALLED_FLEE_CONTACT_RANGE:
                card_hit("C-1347", "对旧贴身圈外苦力怕执行原地掩护")
            cover = yield from _take_cover(
                ex, state, st, target, scope, blocks, kind=kind, legacy_cover=legacy_cover,
                allow_pocket=kind == "melee" and critical,
            )
            if cover is False:
                return None
            if cover:
                return cover
            continue  # Cover may have moved us or changed the equipped tool; recheck before a swing.
        if decision.action != "fight" or strikes >= _MAX_STRIKES:
            break
        if out_of_reach:
            # Recheck only the locked target after knockback, without chasing it.
            now = time.monotonic()
            if wait_until is None:
                wait_until = now + _RETURN_WAIT_S
                card_hit("C-970", "反击击退目标后原地有界复查，不因离开 3 格触发圈退出")
            remaining = wait_until - now
            if remaining <= 0:
                break
            time.sleep(min(remaining, _RETURN_POLL_S))
            continue
        if cool_since is not None:
            wait_attack_cooldown(cool_since, cooldown_s)
            cool_since = None
            continue  # A creeper or new critical HP can preempt the next swing during cooldown.
        weapon = decision.weapon
        locked_id = target["id"]
        if _held_weapon_name(state, st) != weapon:
            if equipped_this_round:
                break
            equipped_this_round = True
            yield rec("equip", ex.equip(weapon), item=weapon, tactical="stalled_counterattack")
            continue
        # §4.6 chase=false faces the observed target without pathfinding toward it.
        card_hit("C-970", "两次水平位移不足 0.35m，贴身近战怪改为有界原地反击")
        try:
            result = ex.attack(locked_id, timeout_ms=600, max_hits=1, chase=False, weapon="hand", stop_on=("death",))
        except (ApiError, Replan) as err:
            code, _ = failure(err)
            if code not in ("out_of_reach", "blocked_by_wall"):
                raise
            yield rec("attack", entity_id=locked_id, weapon=weapon, tactical="stalled_counterattack", error_code=code)
            break
        cool_since = time.monotonic()
        interval_ms = result.get("interval_ms")
        cooldown_s = max(weapon_cooldown_s(weapon), interval_ms / 1000 if type(interval_ms) in (int, float) else 0)
        yield rec("attack", result, entity_id=locked_id, weapon=weapon, tactical="stalled_counterattack")
        check_interrupted(result)
        if not (result.get("hits") or result.get("killed")):
            break
        strikes += 1
        wait_until = None
        cover_checked = 0
        equipped_this_round = False
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _safe_stance(state, st, scope):
            return None
        if target.get("pos") is not None and (state.hp > 3 or not blocks):
            yield from _backstep(ex, st, target["pos"])
        if result.get("killed"):
            return "fought"
    return "fought" if strikes else None
