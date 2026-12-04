"""Bounded sheep approach and inventory-verified wool pickup (L2)."""
from math import ceil, dist, floor
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Replan, State
from .animal_husbandry import protects_parent
from .base import failure, rec
from .combat_control import check_interrupted, check_preempted
from .field import _drop_name
from .food_forage import FOOD_MOVE_FAILURES, collect_visible_drops, forage_move
from .interaction import use_item_on
from .items import AIR, PASSABLE_COVER, bare
from .landmark_nav import LandmarkRouteBlocked, walk_to_landmark_anchor
from .mine_return import is_in_known_mine
from .nav import NavRouteBlocked
from .pick_budget import iron_pick_replacement_urgent
from .recipes import RECIPES
from .sightline import ENTITY_EYE_REACH, block_cell, eye_pos, eye_to_point_dist, feet_pos, point3, ray_clear_to_point
from .survival_camp import _WOOLS, has_existing_bed, needs_wool_for_bed, plan_wool_dyeing, same_color_wool_count
from .wool_surface import (
    WOOL_CLEARANCE, WOOL_DIRECT_LANDMARK_RADIUS, WOOL_RADIUS, WOOL_SCAN_RADIUS, WOOL_SIGHTING_S, cool_wool_landmark,
    flock_stance, hostile_near_segment, nearest_wool_landmark, surface_cell, wool_hunt_blocker,
    wool_landmark_min_distance, wool_opportunity, wool_sheep,
)

_STOP_ON = ("hurt", "death")
_TOP_UP_RADIUS = 32
_MAX_FLOCK_CANDIDATES = 4
_FAR_FLOCK_RANGE = 6
_FAR_FLOCK_TRAVEL_BUDGET_S = 60.0
_FLOCK_ARRIVAL_SLACK = 0.5
_ATTACK_FAILURES = FOOD_MOVE_FAILURES | {"not_found", "no_such_entity", "blocked_by_wall"}
_SHEAR_UNAVAILABLE = frozenset({"missing_item", "unsupported_api"})
_SWING_CLEAR = AIR | PASSABLE_COVER
_SHEEP_COOLDOWN_S = 90.0
_SHEEP_COOLDOWNS: WeakKeyDictionary[State, tuple[tuple[str, int, int], dict[int, float]]] = WeakKeyDictionary()
_SHEARS_INGOTS = RECIPES["shears"].ingredients[0][1]


def bed_shears_funded(state):
    return (not state.inventory_dirty and not state.count("shears")
            and state.count("iron_ingot") >= _SHEARS_INGOTS
            and not iron_pick_replacement_urgent(state) and needs_wool_for_bed(state))


def sheep_cooldowns(state):
    scope = state.world_scope()
    entry = _SHEEP_COOLDOWNS.get(state)
    if entry is None or entry[0] != scope:
        entry = _SHEEP_COOLDOWNS[state] = (scope, {})
    deadlines = entry[1]
    now = monotonic()
    for eid in [eid for eid, until in deadlines.items() if until <= now]:
        del deadlines[eid]
    return deadlines


def cool_sheep(cooldowns, eid):
    cooldowns[eid] = monotonic() + _SHEEP_COOLDOWN_S


def sheep_priority(state, sheep):
    wool = bare(sheep.get("color")).removesuffix("_wool") + "_wool"
    # Known matching wool first, then unknown color before a known mismatch.
    return (-state.count(wool), 1) if wool in _WOOLS else (0, 0)


def _matching_sheep(state, sheep):
    wool = bare(sheep.get("color")).removesuffix("_wool") + "_wool"
    return wool_sheep(sheep) and (
        wool not in _WOOLS or state.count(wool) > 0 or not same_color_wool_count(state)
    )


def nearby_wool_top_up(state, st):
    stock = same_color_wool_count(state)
    if ((0 < stock < 3 or state.count("shears")) and stock < 3
            and not has_existing_bed(state) and plan_wool_dyeing(state) is None):
        opportunity = wool_opportunity(state, st, radius=_TOP_UP_RADIUS, allow_landmark=True,
                                       matches=lambda sheep: _matching_sheep(state, sheep))
        if opportunity is not None and (
            opportunity.flock is None or dist(feet_pos(st), flock_stance(opportunity.flock)) <= _TOP_UP_RADIUS
        ):
            return opportunity
    return None


def wool_total(state):
    return sum(map(state.count, _WOOLS))


def wool_pickup(state, gained, eid, mode):
    same_color = same_color_wool_count(state)
    card_hit("C-023", f"{mode}: wool_pickup, same_color={same_color}")
    return rec("wool_pickup", gained=gained, same_color=same_color, entity_id=eid, mode=mode)


def _scene(ex, state, status, *, kind="sheep", radius=WOOL_SCAN_RADIUS):
    scope, observed_at = state.world_scope(), monotonic()
    try:
        result = ex.client.get_entities(radius=radius, types=[kind] if kind == "hostile" else [kind, "hostile"])
    except ApiError as exc:
        if exc.code == "not_ready":
            raise Replan("世界实体未就绪，停止捕羊") from exc
        raise
    rows = result.get("entities")
    if not isinstance(rows, list) or len(rows) >= 40 or result.get("ready") is False:
        return (), None
    relevant = []
    for row in rows:
        if not isinstance(row, dict):
            return (), None
        if bare(row.get("dimension")) not in ("", "overworld"):
            continue
        try:
            point3(row.get("pos"))
        except Replan:
            if (row.get("type") == "hostile" and row.get("alive") is not False) or bare(row.get("name")) == "sheep":
                return (), None
            continue
        relevant.append(row)
    if kind == "sheep":
        state.record_entity_observation(scope, observed_at, feet_pos(status), radius,
                                        ("sheep", "hostile"), relevant)
    return relevant, observed_at


def _pickup_stances(pos):
    x, y, z = block_cell(pos)
    yield pos[0], y, pos[2]
    yield x + 0.5, y - 1, z + 0.5
    # A supported neighboring center can be within pickup distance without stepping over the edge.
    for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cx, cz = x + dx + 0.5, z + dz + 0.5
        if (cx - pos[0]) ** 2 + (cz - pos[2]) ** 2 <= 1.0:
            yield cx, y, cz


def collect_wool_drops(ex, state, targets, *, deadline, refresh, move=None):
    def approach(drop):
        st = refresh()
        if st is None:
            return False
        here = feet_pos(st)
        for pos in _pickup_stances(point3(drop)):
            if dist(here, pos) > 8 or not surface_cell(state, ex.client, pos, mine_mouth=True):
                continue
            rows, seen_at = _scene(ex, state, st, kind="hostile", radius=WOOL_CLEARANCE + 8)
            if seen_at is None or hostile_near_segment(rows, here, pos):
                return False
            timeout = min(4.0, deadline - monotonic())
            if timeout <= 0 or monotonic() - seen_at >= WOOL_SIGHTING_S:
                return False
            card_hit("C-438", "羊毛兜底：移向已复核承重和净空的拾取站位")
            if move is None:
                yield from forage_move(ex, pos, rng=0.5, timeout=timeout, reason="wool_pickup_fallback",
                                       stop_on=_STOP_ON)
                refresh()
            else:
                yield from move(pos, 0.5, timeout, "wool_pickup_fallback")
            return True
        return False

    yield from collect_visible_drops(ex, state, targets, deadline=deadline, radius=8, max_targets=2,
                                     approach=approach)


def _far_flock_leg(ex, state, status, flock, deadline, validate):
    """Use the shared dry surface stages, and never substitute a remote sighting for a rescan."""
    def check(st):
        validate(st)
        if wool_hunt_blocker(state, st, dedicated=True):
            raise Replan("远羊群路线不再满足同一世界的安全白天条件")

    def before_leg():
        if monotonic() >= deadline:
            raise LandmarkRouteBlocked("wool_landmark", reason="远羊群航段已用完时限")
        check(state.refresh_status(ex.client, max_age_s=0))

    try:
        check(status)
        yield from walk_to_landmark_anchor(
            ex, state, status, flock, label="wool_landmark", surface=True,
            before_leg=before_leg, check_status=check, cool_on_failure=False,
        )
    except (LandmarkRouteBlocked, NavRouteBlocked):
        cool_wool_landmark(state, flock, reason="远羊群分段路线未到达")
        return None
    fresh = state.refresh_status(ex.client, max_age_s=0)
    check(fresh)
    here = feet_pos(fresh)
    if (dist(here, flock_stance(flock)) > _FAR_FLOCK_RANGE + _FLOCK_ARRIVAL_SLACK
            or not surface_cell(state, ex.client, here)):
        cool_wool_landmark(state, flock, reason="远羊群路线未确认干燥落点")
        return None
    card_hit("C-1298", "安全白天分段到达 64 格外的记忆羊群，刷新羊与敌怪观测")
    return _FAR_FLOCK_RANGE


def _flock_leg(ex, state, st, rows, seen_at, flock, deadline, move, validate):
    """Return whether movement was attempted and the rescan radius if arrival was confirmed."""
    here, target = feet_pos(st), flock_stance(flock)
    distance = dist(here, target)
    if distance > WOOL_DIRECT_LANDMARK_RADIUS:
        rescan = yield from _far_flock_leg(ex, state, st, flock, deadline, validate)
        return True, rescan
    if distance <= 2:
        cool_wool_landmark(state, flock, reason="已在地标旁，未发现可取毛的羊")
        return False, None
    if not surface_cell(state, ex.client, target):
        cool_wool_landmark(state, flock, reason="地标未确认干燥地表站位")
        return False, None
    if distance > WOOL_RADIUS:
        rows, seen_at = _scene(ex, state, st, kind="hostile", radius=ceil(distance + WOOL_CLEARANCE))
    if (seen_at is None or hostile_near_segment(rows, here, target)
            or monotonic() - seen_at >= WOOL_SIGHTING_S or monotonic() >= deadline):
        return False, None
    validate(st)
    rng = WOOL_CLEARANCE if distance > WOOL_RADIUS else 2
    ok, after = yield from move(target, rng, 14.0, "wool_landmark")
    if not ok or dist(feet_pos(after), target) > rng + _FLOCK_ARRIVAL_SLACK:
        card_hit("C-912", "羊群地标未到达，只短冷却目标，不发起复扫")
        cool_wool_landmark(state, flock, reason="移动未到达羊群地标")
        return True, None
    card_hit("C-430", "近场无羊，已接近台账羊群地标，准备复扫")
    return True, rng


def _blocked():
    # After backoff, re-evaluate live sightings and available flock landmarks.
    card_hit("C-023", "未拾到羊毛，冷却 50 秒后按新观测重试，不永久封锁羊 ID")
    return EnvBlocked("附近未找到可安全猎取并拾获羊毛的羊", missing_predicate="wool_source",
                      searched_volume="地表近场、已知矿口或可用羊群地标", wake_on="cooldown", retry_after_s=50.0)


def _take_wool(ex, state, eid, pos, deadline, observed_at, *, shear, mode, validate, refresh):
    remaining = deadline - monotonic()
    if remaining < 0.05 or monotonic() - observed_at >= WOOL_SIGHTING_S:
        return False, None
    validate(state.snapshot())
    if shear:
        try:
            card_hit("C-639", "白天备床优先剪羊毛而非击杀")
            evidence = yield from use_item_on(ex, state, eid, "shears", stop_on=_STOP_ON)
        except Replan as exc:
            code, extra = failure(exc)
            if extra.get("cause") in _STOP_ON or "抢占" in str(exc):
                raise
            if code == "replan" and not state.count("shears"):
                code = "missing_item"
            if code not in _SHEAR_UNAVAILABLE and code not in _ATTACK_FAILURES and code != "cannot_interact":
                raise
            yield rec("interact", entity_id=eid, pos=pos, item="shears", error_code=code, mode=mode)
            refresh()
            return False, code
        check_interrupted(evidence["receipt"])
        validate(evidence["after"]["status"])
        card_hit("C-639", "白天使用剪刀交互已返回，核实羊毛拾取")
        return True, None

    result, code = None, None
    try:
        state.foraging_passive = True
        result = ex.attack(eid, timeout_ms=min(2500, int(remaining * 1000)), chase=False, stop_on=_STOP_ON)
    except Replan as exc:
        code, extra = failure(exc)
        if code not in _ATTACK_FAILURES or extra.get("cause") in _STOP_ON or "抢占" in str(exc):
            raise
    finally:
        state.foraging_passive = False
    yield rec("attack", result, entity_id=eid, pos=pos, error_code=code, mode=mode)
    check_interrupted(result or {})
    refresh()
    return bool(result and result.get("killed") is True), code


def _harvest_sheep(ex, state, eid, anchor, deadline, *, shear, mode, dedicated, validate, refresh, move, radius):
    hops, swings = 2, 3
    reason = "time_budget"
    code = None
    while monotonic() < deadline:
        st = refresh()
        if reason := wool_hunt_blocker(state, st, dedicated=dedicated):
            break
        here = feet_pos(st)
        rows, observed_at = _scene(ex, state, st, radius=radius + WOOL_CLEARANCE)
        sheep = next((e for e in rows if e.get("id") == eid and wool_sheep(e)), None)
        if sheep is None:
            reason = "sheep_gone_or_scan_full"
            break
        if not shear and protects_parent(state, sheep, rows):
            reason = "protected_breeding_parent"
            break
        pos = point3(sheep["pos"])
        distance = dist(here, pos)
        if distance > radius or (anchor is not None and dist(anchor, pos) > radius):
            reason = "sheep_outside_radius"
            break
        if hostile_near_segment(rows, here, pos):
            reason = "hostile_clearance"
            break
        if not surface_cell(state, ex.client, here) or not surface_cell(state, ex.client, pos):
            reason = "no_surface_stance"
            break
        if monotonic() - observed_at >= WOOL_SIGHTING_S:
            reason = "stale_sheep_sighting"
            break
        if distance >= 3.2 or eye_to_point_dist(st, pos) > ENTITY_EYE_REACH:
            if not hops:
                reason = "approach_budget"
                break
            hops -= 1
            ok, after = yield from move(pos, 2, 12.0 if dedicated else 6.0, mode)
            if reason := wool_hunt_blocker(state, after, dedicated=dedicated):
                break
            if not ok:
                end = feet_pos(after)
                if not dedicated or dist(here, end) < 2 or dist(end, pos) >= distance:
                    reason = "approach_failed"
                    break
                if monotonic() < deadline:
                    card_hit("C-023", "接近超时后有至少两格有效位移，按新站位复扫羊")
            continue
        aim = (pos[0], pos[1] + 0.6, pos[2])
        if not ray_clear_to_point(ex, eye_pos(st), aim, passable=_SWING_CLEAR, reject_waterlogged=True):
            reason = "blocked_by_wall"
            break
        taken, code = yield from _take_wool(ex, state, eid, pos, deadline, observed_at,
                                          shear=shear, mode=mode, validate=validate, refresh=refresh)
        if taken:
            if shear and radius == _TOP_UP_RADIUS:
                card_hit("C-510", "白天在已核实的安全羊群旁用剪刀备床料")
            return pos, None
        swings -= 1
        if shear:
            reason = "not_sheared"
            break
        if not swings:
            reason = "not_killed"
            break
    yield rec("wool_hunt_blocked", entity_id=eid, reason=reason or "time_budget", mode=mode)
    return None, code


def gather_bed_wool(ex, state, st, deadline, *, dedicated, weapon, settle_hop, attempted=None,
                    max_failures=4, max_kills=None):
    if bed_shears_funded(state):
        if dedicated:
            raise Replan("已有余铁，先制作备床剪刀再取羊毛")
        return
    top_up = nearby_wool_top_up(state, st) if dedicated else None
    radius = _TOP_UP_RADIUS if top_up is not None else WOOL_RADIUS
    opportunity = top_up or wool_opportunity(state, st, dedicated=dedicated, allow_landmark=dedicated)
    if opportunity is None:
        if dedicated:
            raise _blocked()
        return
    scope, hp, hurt_at, epoch = state.world_scope(), state.hp, state.last_hurt_at, ex._preempt_epoch
    mode = "wool_dedicated" if dedicated else "wool_opportunistic"
    if not dedicated:
        card_hit("C-023", "补粮已足，仍可顺手追本轮看到的近场羊")

    def validate(_):
        check_preempted(ex, state, epoch)
        if state.world_scope() != scope or state.hp < hp or state.last_hurt_at > hurt_at:
            raise Replan("捕羊期间受击或世界变化，交回安全层")

    def refresh():
        status = state.refresh_status(ex.client, max_age_s=0)
        validate(status)
        return status

    def refresh_pickup():
        status = refresh()
        return None if wool_hunt_blocker(state, status, dedicated=dedicated) else status

    def move(pos, rng, cap, reason):
        timeout = min(cap, deadline - monotonic())
        if timeout <= 0:
            return False, refresh()
        validate(state.snapshot())
        if reason == "wool_dedicated" and timeout > 6:
            card_hit("C-023", "专程接近羊的单步预算放宽至最多 12 秒")
        ok = yield from forage_move(ex, pos, rng=rng, timeout=timeout, reason=reason, stop_on=_STOP_ON)
        after = refresh()
        if not wool_hunt_blocker(state, after, dedicated=dedicated, require_ground=False):
            after = yield from settle_hop(ex, state, after, deadline, validate)
        return ok, after

    here = feet_pos(st)
    if (entry := opportunity.exit_pos) is not None:
        rows, seen_at = _scene(ex, state, st, radius=WOOL_RADIUS + radius + WOOL_CLEARANCE)
        if (seen_at is None or not surface_cell(state, ex.client, entry, mine_mouth=True)
                or hostile_near_segment(rows, here, entry)
                or not any(wool_sheep(e) and (top_up is None or _matching_sheep(state, e))
                           and dist(entry, e["pos"]) <= radius
                           and not hostile_near_segment(rows, entry, e["pos"])
                           and surface_cell(state, ex.client, e["pos"]) for e in rows)
                or monotonic() - seen_at >= WOOL_SIGHTING_S or monotonic() >= deadline):
            yield rec("wool_hunt_blocked", reason="mine_exit_not_dry_or_clear", mode=mode)
            raise _blocked()
        card_hit("C-023", "矿口仅需干实承重和两格净空，允许悬檐下返表捕羊")
        _, st = yield from move(entry, 0, 12.0, "wool_mine_return")
        if wool_hunt_blocker(state, st, dedicated=True) or block_cell(feet_pos(st)) != block_cell(entry):
            raise _blocked()

    anchor = None if dedicated else here
    attempted = set() if attempted is None else attempted
    shear = state.count("shears") > 0
    if shear and not dedicated:
        card_hit("C-1251", "补粮后顺手取羊毛改用剪刀，不击杀亲本")
    shear_tries = 0
    unavailable = False
    failed = harvested = gained = 0
    followed_flock = None
    tried_flocks: set[tuple[int, int, int]] = set()
    rescan_range = None
    far_travel_budgeted = False

    while (monotonic() < deadline and (max_kills is None or harvested < max_kills)
           and needs_wool_for_bed(state)):
        if failed >= max_failures or (shear and (unavailable or not state.count("shears") or shear_tries >= 4)):
            break
        st = refresh()
        if wool_hunt_blocker(state, st, dedicated=dedicated):
            break
        here = feet_pos(st)
        rows, seen_at = _scene(ex, state, st, radius=radius + WOOL_CLEARANCE)
        sheep = [(distance, e) for e in rows
                 if (wool_sheep(e) if top_up is None else _matching_sheep(state, e))
                 and (distance := dist(here, e["pos"])) <= radius]
        if rescan_range is not None:
            if not sheep:
                flock_dist = dist(here, flock_stance(followed_flock))
                arrived = flock_dist <= rescan_range + _FLOCK_ARRIVAL_SLACK
                empty = seen_at is not None and not any(bare(row.get("name")) == "sheep" for row in rows)
                scan_origin = (here if arrived and empty and not is_in_known_mine(state, here)
                               and surface_cell(state, ex.client, here) else None)
                if scan_origin is not None and flock_dist > rescan_range:
                    card_hit("C-912", "落脚略超寻路半径，仍采纳干地无羊复扫")
                cool_wool_landmark(state, followed_flock, reason="接近后复扫未发现可取毛的羊",
                                   scan_origin=scan_origin)
            rescan_range = None
        cooldowns = sheep_cooldowns(state)
        choices = [(*sheep_priority(state, e), distance, e["id"]) for distance, e in sheep
                   if e["id"] not in attempted and (not shear or e["id"] not in cooldowns)
                   and (anchor is None or dist(anchor, e["pos"]) <= radius)
                   and (shear or not protects_parent(state, e, rows))
                   and not hostile_near_segment(rows, here, e["pos"])]
        if not choices:
            if (dedicated and followed_flock is None and not sheep and seen_at is not None
                    and not is_in_known_mine(state, here)):
                beyond = wool_landmark_min_distance(state, st)
                for i in range(_MAX_FLOCK_CANDIDATES - len(tried_flocks)):
                    now = monotonic()
                    if (now >= deadline or now - seen_at >= WOOL_SIGHTING_S
                            or (flock := nearest_wool_landmark(state, here, tried=tried_flocks, beyond=beyond)) is None):
                        break
                    validate(st)
                    if i == 0 and not surface_cell(state, ex.client, here):
                        break
                    if tried_flocks:
                        card_hit("C-917", "前一处羊群地标未能出发，按高差加权尝试下一处未冷却地标")
                    tried_flocks.add(flock)
                    if not far_travel_budgeted and dist(here, flock_stance(flock)) > WOOL_DIRECT_LANDMARK_RADIUS:
                        deadline += _FAR_FLOCK_TRAVEL_BUDGET_S
                        far_travel_budgeted = True
                    moved, rescan_range = yield from _flock_leg(
                        ex, state, st, rows, seen_at, flock, deadline, move, validate)
                    if moved:
                        # Even a failed move may invalidate this position and scan.
                        followed_flock = flock
                        break
                if rescan_range is not None:
                    continue
            break
        # Preserve the oldest-failure fallback for weapon hunts, not for shearing.
        choice = min(choices, key=lambda c: (cooldowns.get(c[-1], 0.0), c))
        if cooldowns and choice != min(choices):
            card_hit("C-438", f"捕羊绕过仍冷却的首选，改试羊 {choice[-1]}")
        eid = choice[-1]
        if top_up is not None and choice[-2] > WOOL_RADIUS:
            card_hit("C-510", "在 24–32 格内现场复核同色羊，提前补齐床料")
        attempted.add(eid)
        if shear:
            shear_tries += 1
        if failed:
            card_hit("C-023", "前一只羊失败，改试另一只观测到的羊")
        inv = state.refresh_inventory(ex.client)
        if not shear and weapon and bare((inv.get("held") or {}).get("name")) != weapon:
            if monotonic() >= deadline:
                break
            validate(st)
            result = ex.equip(weapon, "hand", stop_on=_STOP_ON)
            yield rec("equip", result, item=weapon, mode=mode)
            check_interrupted(result)
        before = wool_total(state)
        harvested_at, code = yield from _harvest_sheep(
            ex, state, eid, anchor, deadline, shear=shear, mode=mode, dedicated=dedicated,
            validate=validate, refresh=refresh, move=move, radius=radius,
        )
        if harvested_at is None:
            if shear:
                card_hit("C-1272", "剪毛目标失败，冷却该羊，不改用武器")
                unavailable |= code in _SHEAR_UNAVAILABLE
            cool_sheep(cooldowns, eid)
            failed += 1
            continue
        if shear:
            # §3.5 may omit sheared state; don't re-shear this target on immediate replans.
            cool_sheep(cooldowns, eid)
        else:
            cooldowns.pop(eid, None)
        harvested += 1
        # Only inventory deltas count as progress, for both shearing and standing attacks (§4.4/§4.6).
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        got = wool_total(state) - before
        if got <= 0 and monotonic() < deadline:
            st = refresh()
            if wool_hunt_blocker(state, st, dedicated=dedicated):
                break
            rows, seen_at = _scene(ex, state, st, kind="item", radius=WOOL_CLEARANCE + 8)
            here = feet_pos(st)
            for drop in rows:
                if drop.get("type") != "item" or _drop_name(drop) not in _WOOLS or dist(drop["pos"], harvested_at) > 3:
                    continue
                x, y, z = point3(drop["pos"])
                pos = (x, floor(y), z)
                if hostile_near_segment(rows, here, pos) or not surface_cell(state, ex.client, pos):
                    continue
                if monotonic() - seen_at >= WOOL_SIGHTING_S:
                    break
                yield from move(pos, 0.5, 4.0, "wool_pickup_move")
                state.invalidate_inventory()
                state.refresh_inventory(ex.client)
                got = wool_total(state) - before
                break
            if got <= 0 and monotonic() < deadline:
                yield from collect_wool_drops(ex, state, _WOOLS, deadline=deadline, refresh=refresh_pickup, move=move)
                got = wool_total(state) - before
        if got > 0:
            gained += got
            if shear:
                card_hit("C-639", "白天剪羊后已核实羊毛入包")
            yield wool_pickup(state, got, eid, "wool_shear" if shear else mode)
        else:
            failed += 1
            yield rec("wool_hunt_blocked", entity_id=eid, reason="wool_not_collected", mode=mode)
    if dedicated and not gained and (top_up is not None or needs_wool_for_bed(state)):
        raise _blocked()
