"""One optional village encounter: fixed three-block perch, no live-golem pursuit."""
from __future__ import annotations

import math
from itertools import product
from time import monotonic, sleep

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from . import nav, nav_control, sightline
from .base import failure, rec
from .combat_control import check_interrupted, control_available, entity_dead
from .encounter import _aim_angles, weapon_cooldown_s
from .field import LocalMoveMiss, equip_item, settle_local_status
from .items import AIR, AXE_ORDER, PICKAXE_ORDER, bare, pick_placeable, total_placeable
from .observations import observe_block, refresh_inventory
from .voxel_cache import get_cached_blocks

_STOP = ("hurt", "death")
_CLEAR = AIR - {"void_air"}
_WEAPONS = ("netherite_sword", "diamond_sword", "iron_sword", "copper_sword", "stone_sword", *AXE_ORDER[:5])
_TOO_CLOSE = 2.1
_UNSAFE_SESSION = {"dead", "not_connected", "not_ready", "wrong_server", "network", "interrupted"}
_IGNORED = {"item", "experience_orb", "arrow", "spectral_arrow"}


def _entities(ex, radius, *types):
    payload = ex.client.get_entities(radius=radius, types=list(types) or None)
    rows = payload.get("entities")
    if payload.get("ready") is False or not isinstance(rows, list) or len(rows) >= 40:
        raise Replan("铁傀儡战术无法确认附近实体")
    for row in rows:
        if type(row.get("id")) is not int or not row.get("name"):
            raise Replan("铁傀儡战术收到不完整的实体观测")
        if not entity_dead(row):
            sightline.point3(row.get("pos"), label="铁傀儡附近实体坐标")
            yield row


def _golems(ex):
    return tuple(e for e in _entities(ex, 20, "iron_golem") if bare(e["name"]) == "iron_golem")


def _horizontal(a, b):
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _at_column(st, base, height):
    pos = sightline.feet_pos(st)
    return (st.get("on_ground") is True and not st.get("jumping") and (st.get("speed") or 0) <= 0.3
            and abs(pos[1] - base[1] - height) <= 0.1 and _horizontal(pos, nav._hop_center(base)) <= 0.2)


def _space_clear(ex, base, placed=(), *, force=False):
    x, y, z = base
    stem = [(x, y + h, z) for h in range(len(placed))]
    # At the top there is room for a queued jump plus the player's full hitbox.
    air = [(x, y + h, z) for h in range(len(placed), 7)]
    # No adjacent step/slab/roof may let a golem gain height within melee distance.
    air.extend((x + dx, y + h, z + dz) for dx, dz in product(range(-4, 5), repeat=2)
               if (dx or dz) and math.hypot(max(0, abs(dx) - 0.5), max(0, abs(dz) - 0.5)) <= 3.5
               for h in range(3))
    ring = [(x + dx, y, z + dz) for dx, dz in product((-1, 0, 1), repeat=2) if dx or dz or not placed]
    blocks = get_cached_blocks(ex, [*air, *stem, *(p for c in ring for p in nav._hop_stance(c))], force=force)
    return (all(bare(blocks.get(cell, {}).get("name")) in _CLEAR for cell in air)
            and all(bare(blocks.get(cell, {}).get("name")) == name for cell, name in zip(stem, placed))
            and all(nav._dry_stance(blocks, cell, shore=True) for cell in ring))


def _aim(ex, st, target, others=(), *, force=False):
    eye = sightline.eye_pos(st)
    x, y, z = target["pos"]
    for inset in (0.6, 0.3, 0.0):
        point = (x + max(-inset, min(inset, eye[0] - x)), y + 2.55,
                 z + max(-inset, min(inset, eye[2] - z)))
        d = math.dist(eye, point)
        if not 0 < d <= 3:
            continue
        # Exclude collateral entities along the full §4.16 ray. The bound is
        # intentionally wider/taller than the normal villager/player hitbox.
        direction = tuple((b - a) / d for a, b in zip(eye, point))
        blocked = False
        for row in others:
            px, py, pz = row["pos"]
            center = px, py + 1.2, pz
            t = max(0, min(3, sum((p - a) * u for p, a, u in zip(center, eye, direction))))
            if math.dist(center, tuple(a + t * u for a, u in zip(eye, direction))) < 2:
                blocked = True
                break
        if blocked:
            continue
        blocks = get_cached_blocks(ex, sightline.voxel_line_cells(eye, point), force=force)
        if (bare(blocks.get(sightline.block_cell(point), {}).get("name")) in _CLEAR
                and sightline.ray_clear_to_point(ex, eye, point, passable=_CLEAR, reject_waterlogged=True, cache=blocks)):
            return point
    return None


def _path_clear(ex, origin, base, golems):
    point = nav._hop_center(base)
    if abs(origin[1] - point[1]) > 0.1:
        return False
    dx, dz, length = nav_control._unit(origin, point)
    for row in golems:
        pos = row["pos"]
        t = min(length, max(0.0, (pos[0] - origin[0]) * dx + (pos[2] - origin[2]) * dz))
        if _horizontal(pos, (origin[0] + t * dx, origin[1], origin[2] + t * dz)) < _TOO_CLOSE:
            return False
    lane = [(x, base[1], z) for x, z in nav_control._sweep(origin, dx, dz, length)]
    blocks = get_cached_blocks(ex, [p for c in lane for p in nav._hop_stance(c)])
    return all(nav._dry_stance(blocks, cell, shore=True) for cell in lane)


def _exit_direction(ex, base, height, threats):
    """A bounded walking pulse in a checked lane, not an A* route with unknown detours."""
    x, y, z = base
    stance = x, y + height, z
    center = nav._hop_center(stance)
    for dx, dz in nav._CARDINAL_DIRS:
        lip = center[0] + 0.6 * dx, center[1], center[2] + 0.6 * dz
        end = center[0] + 2.4 * dx, center[1], center[2] + 2.4 * dz
        if any((center[0] - r["pos"][0]) * dx + (center[2] - r["pos"][2]) * dz < 0
               or _horizontal(end, r["pos"]) < 3.2
               or (height >= 2 and _horizontal(lip, r["pos"]) < 2.9) for r in threats):
            continue
        lane = [(lx, y, lz) for lx, lz in nav_control._sweep(center, dx, dz, 4.5) if (lx, lz) != (x, z)]
        air = [(lx, y + h, lz) for lx, _, lz in lane for h in range(2, height + 2)]
        dry = (*lane, stance)
        blocks = get_cached_blocks(ex, [*air, *(p for c in dry for p in nav._hop_stance(c))], force=True)
        if all(nav._dry_stance(blocks, c, shore=True) for c in dry) and all(
            bare(blocks.get(p, {}).get("name")) in _CLEAR for p in air
        ):
            return dx, dz
    return None


def _retreat(trip, base):
    if not trip.owns_actions():
        return
    ex, state = trip.ex, trip.state
    st = settle_local_status(ex, state)
    if (not trip.owns_actions() or not st.get("ready") or not st.get("alive") or not st.get("pos")
            or any(st.get(k) for k in ("in_water", "in_lava", "on_fire", "in_vehicle", "held_controls"))
            or any(bare(e.get("name")) == "speed" for e in st.get("effects") or ())):
        return
    height = round(st["pos"][1] - base[1])
    if not 0 <= height <= 3 or not _at_column(st, base, height):
        return
    threats = (*_entities(ex, 16, "hostile"), *_golems(ex))
    direction = _exit_direction(ex, base, height, threats)
    if direction is not None:
        latest = state.refresh_status(ex.client, max_age_s=0)
        if latest.get("pos") != st["pos"] or not _at_column(latest, base, height) or not trip.owns_actions():
            return
        dx, dz = direction
        result = ex.control(forward=True, yaw=math.atan2(-dx, -dz), ms=650, stop_on=_STOP)
        yield rec("golem_retreat", result)
        check_interrupted(result)


def _scene(trip, target_id, *, grounded=True):
    st = trip.status(grounded=grounded, min_hp=16)
    # Status is an additional guard, not proof of absence of all nearby hostiles.
    if any(_entities(trip.ex, 16, "hostile")):
        raise Replan("铁傀儡附近 16 格内出现敌怪")
    golems = _golems(trip.ex)
    return st, golems, next((e for e in golems if e["id"] == target_id), None)


def _elevated_threat(base, golems):
    return any(e["pos"][1] > base[1] + 0.1 and _horizontal(nav._hop_center(base), e["pos"]) <= 6.5 for e in golems)


def _build(trip, base, target_id):
    ex, state = trip.ex, trip.state
    center = nav._hop_center(base)
    placed = []
    try:
        if ex.posture(jump=True).get("jumping") is not True:
            raise Replan("铁傀儡垫柱未确认开始跳跃")
        for h in range(3):
            cell = base[0], base[1] + h, base[2]
            _, golems, target = _scene(trip, target_id, grounded=False)
            if (target is None or abs(target["pos"][1] - base[1]) > 0.1 or _elevated_threat(base, golems)
                    or any(_horizontal(center, row["pos"]) < _TOO_CLOSE for row in golems)
                    or bare(observe_block(ex, cell, force=True).get("name")) not in _CLEAR):
                raise Replan("垫柱位置或铁傀儡站位已不安全")
            item = pick_placeable(state)
            deadline = monotonic() + 1.2
            while True:
                st = trip.status(grounded=False, min_hp=16)
                pos = sightline.feet_pos(st)
                if _horizontal(pos, center) > 0.2:
                    raise Replan("铁傀儡垫柱时站位偏移")
                if not st.get("on_ground") and cell[1] + 1 <= pos[1] <= cell[1] + 1.35 and not nav.overlaps_player_aabb(pos, cell):
                    break
                if monotonic() >= deadline:
                    raise Replan("铁傀儡垫柱未确认安全跳跃高度")
                sleep(0.04)
            result = ex.place(item, pos=list(cell), stop_on=_STOP, retries=0)
            yield rec("place", result, pos=list(cell), item=item, tactic="golem_perch")
            check_interrupted(result)
            if (bare(result.get("placed")) != item or result.get("pos") not in (cell, list(cell))
                    or bare(observe_block(ex, cell, force=True).get("name")) != item):
                raise Replan("铁傀儡垫柱放置未确认")
            placed.append(item)
            state.refresh_inventory(ex.client)
    finally:
        if trip.owns_actions():
            try:
                st = state.refresh_status(ex.client, max_age_s=0)
                if st.get("ready") and st.get("alive") and trip.owns_actions():
                    ex.posture(jump=False)
            except (ApiError, Replan):
                pass  # A disconnected or preempted action is no longer ours to control.
    return placed


def _strike(trip, base, placed, target_id, weapon):
    ex, state = trip.ex, trip.state
    settle_local_status(ex, state)
    if not _at_column(trip.status(min_hp=16), base, 3) or not _space_clear(ex, base, placed, force=True):
        raise Replan("铁傀儡三格垫柱未确认站稳")
    yield from equip_item(ex, state, weapon)
    last = None
    cooldown_ms = 1250 if weapon == "copper_axe" else math.ceil(1000 * weapon_cooldown_s(weapon))
    for _ in range(24):
        st, golems, target = _scene(trip, target_id)
        if not _at_column(st, base, 3) or _elevated_threat(base, golems):
            raise Replan("三格垫柱不再安全，停止挥击")
        if target is None:
            return last
        if not -0.4 <= target["pos"][1] - base[1] <= 0.1:
            raise Replan("铁傀儡离开垫柱附近的安全高度")
        top = base[0], base[1] + 2, base[2]
        if bare(observe_block(ex, top, force=True).get("name")) != placed[-1]:
            raise Replan("铁傀儡垫柱顶块已改变")
        others = (e for e in _entities(ex, 8) if e["id"] != target_id and bare(e["name"]) not in _IGNORED
                  and not (e.get("type") == "player" and e["name"] == st.get("username")))
        aim = _aim(ex, st, target, tuple(others), force=True)
        if aim is None:
            raise Replan("铁傀儡不在原地安全挥击范围或可能误击其他实体")
        latest = trip.status(min_hp=16)
        if not _at_column(latest, base, 3) or sightline.eye_pos(latest) != sightline.eye_pos(st):
            raise Replan("铁傀儡挥击前站位已改变")
        yaw, pitch = _aim_angles(sightline.eye_pos(latest), aim)
        result = ex.control(hit=1, yaw=yaw, pitch=pitch, ms=cooldown_ms, stop_on=_STOP)
        yield rec("golem_hit", result, entity_id=target_id)
        check_interrupted(result)
        hits = result.get("hits") or ()
        if len(hits) != 1 or (hits[0].get("entity") or {}).get("id") != target_id:
            raise Replan("未获得唯一目标的定点挥击回执")
        if last is None:
            card_hit("C-305", "三格铁傀儡垫柱站稳并收到定点挥击回执")
        last = sightline.point3(target["pos"])
    if _scene(trip, target_id)[2] is not None:
        raise Replan("铁傀儡达到定点挥击上限，停止交战")
    return last


def gather_golem_iron(trip):
    ex, state = trip.ex, trip.state
    st = trip.status()
    if st["health"] < 16 or st.get("jumping") or not control_available(ex):
        return False
    refresh_inventory(ex, state)
    before = state.count("iron_ingot")
    weapon = next((w for w in _WEAPONS if state.count(w)), None)
    if (weapon is None or before >= 8 or total_placeable(state) < 3
            or (state.count("shield") and any(state.count(p) for p in PICKAXE_ORDER[:3]))
            or any(_entities(ex, 16, "hostile"))):
        return False
    golems = _golems(ex)
    origin = sightline.feet_pos(st)
    if not golems or any(_horizontal(origin, e["pos"]) < _TOO_CLOSE for e in golems):
        return False
    target = min(golems, key=lambda e: math.dist(origin, e["pos"]))
    gx, _, gz = sightline.block_cell(target["pos"])
    here = sightline.block_cell(origin)
    y = here[1]
    if abs(target["pos"][1] - y) > 0.1 or abs(origin[1] - y) > 0.1:
        return False
    sites = ((gx + dx, y, gz + dz) for dx, dz in product(range(-3, 4), repeat=2))
    base = None
    for cell in sorted(sites, key=lambda c: (c != here, math.dist(origin, nav._hop_center(c)))):
        point = nav._hop_center(cell)
        if monotonic() >= trip.deadline:
            return False
        if (math.dist(origin, point) <= 18 and _aim(ex, (point[0], y + 3, point[2]), target)
                and _path_clear(ex, origin, cell, golems) and _space_clear(ex, cell)
                and _exit_direction(ex, cell, 0, golems) is not None):
            base = cell
            break
    if base is None:
        return False
    pos = nav._hop_center(base)
    if not _at_column(st, base, 0):
        st, golems, target = _scene(trip, target["id"])
        if target is None or not _path_clear(ex, st["pos"], base, golems):
            return False
        try:
            yield from trip.move(pos, timeout=5)
        except LocalMoveMiss:
            return False
        except (ApiError, Replan) as exc:
            if failure(exc)[0] not in {"path_not_found", "stalled", "stalled_early", "timeout", "move_timeout"} or not trip.owns_actions():
                raise
            yield rec("golem_approach_skip", error_code=failure(exc)[0])
            return False
    target_id = target["id"]
    st, golems, target = _scene(trip, target_id)
    if not _at_column(st, base, 0) or target is None:
        return False
    if _elevated_threat(base, golems) or any(_horizontal(pos, row["pos"]) < _TOO_CLOSE for row in golems):
        yield from _retreat(trip, base)
        return False
    if not _space_clear(ex, base, force=True):
        return False
    if not _at_column(trip.status(min_hp=16), base, 0):
        return False
    try:
        placed = yield from _build(trip, base, target_id)
        last = yield from _strike(trip, base, placed, target_id, weapon)
        if last is not None:
            def safe_to_descend():
                st, golems, target = _scene(trip, target_id)
                return _at_column(st, base, 3) and target is None and not any(
                    _horizontal(st["pos"], e["pos"]) <= 12 for e in golems
                )

            if safe_to_descend() and (yield from trip.pickup("iron_ingot", before, last, authorize=safe_to_descend)):
                card_hit("C-305", "村庄铁傀儡掉落的铁锭已入背包")
                return True
    except (ApiError, Replan) as exc:
        code, extra = failure(exc)
        if (code not in _UNSAFE_SESSION or extra.get("cause") == "hurt") and not extra.get("dimension_changed"):
            yield rec("golem_abort", error_code=code, reason=str(exc))
            try:
                yield from _retreat(trip, base)
            except (ApiError, Replan) as retreat_error:
                yield rec("golem_retreat_skip", error_code=failure(retreat_error)[0])
        raise
    yield from _retreat(trip, base)
    return False
