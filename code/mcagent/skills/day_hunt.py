"""Overworld daylight isolation and bounded, dry spider approaches (§3.4–3.5, §4.1)."""
from __future__ import annotations

from math import dist
from time import monotonic, sleep
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .combat_materials import SWORDS
from .field import _grounded, _standable_cell, settle_local_status
from .items import AIR, NAV_FAIL_CODES, PASSABLE_COVER, bare
from .observations import observe_block
from .sightline import block_cell, eye_pos, feet_pos, point3, ray_clear_to_point, voxel_line_cells
from .surface_return import _MissingVoxels, _sky_obstruction

SPIDER_RADIUS = 16
SPIDER_REACH = 2.9
STRONG_SWORDS = frozenset(SWORDS[:-2])
STOP_ON = ("hurt", "death")
SUN_MOBS = frozenset(("zombie", "skeleton", "stray", "husk"))
_RANGED_OR_FLYING = frozenset(("ghast", "phantom", "blaze", "ender_dragon", "guardian", "elder_guardian",
                               "pillager", "witch", "evoker", "illusioner", "breeze", "shulker", "bogged", "parched"))
_DRY_SPACE = AIR | PASSABLE_COVER
_spider_misses = WeakKeyDictionary()


def overworld_day(st):
    return st.get("is_day") is True and bare(st.get("dimension")) == "overworld"


def living(row):
    health = row.get("health")
    return health is None or (type(health) in (int, float) and health > 0)


def _threat_rows(st, rows, target_id):
    origin = feet_pos(st)
    for row in rows:
        name = bare(row.get("name"))
        if (row.get("id") == target_id or not living(row) or name == "spider"
                or name in _RANGED_OR_FLYING
                or (row.get("type") != "hostile" and name not in SUN_MOBS and name != "creeper")):
            continue
        try:
            pos = point3(row.get("pos"))
        except Replan:
            yield row, name, None, None
        else:
            yield row, name, pos, dist(origin, pos)


def day_hunt_clear(ex, st, rows, target_id, *, rescan=None):
    """Both distance samples use the bot's same position; its own movement is not pursuit."""
    if len(rows) >= 40:
        return False
    nearest = st.get("nearest_hostile") or {}
    if (type(nearest.get("dist")) in (int, float) and nearest["dist"] <= 8
            and nearest.get("id") != target_id and bare(nearest.get("name")) != "spider"
            and not any(row.get("id") == nearest.get("id") for row in rows)):
        return False  # Status alone cannot locate or classify the unobserved threat safely.
    previous = {}
    for row, name, _, distance in _threat_rows(st, rows, target_id):
        if distance is None or (distance <= 8 and name == "creeper") or (distance <= 5 and name in SUN_MOBS):
            return False
        previous[row["id"]] = distance
    # Cached planner hints nominate candidates, never authorize an action.
    if rescan is None or not any(d <= 8 for d in previous.values()):
        return True
    sleep(0.05)  # One game tick; two requests in the same tick are not useful motion evidence.
    current = rescan()
    if len(current) >= 40:
        return False
    for row, name, pos, distance in _threat_rows(st, current, target_id):
        if distance is None:
            return False
        if distance > 8:
            continue
        if name == "creeper" or (distance <= 5 and name in SUN_MOBS):
            return False
        if row["id"] not in previous or distance >= previous[row["id"]]:
            continue
        if name in SUN_MOBS and not st.get("raining") and not st.get("thundering"):
            try:
                x, y, z = block_cell(pos)
                if _sky_obstruction(ex, (x, y - 1, z), force=False, leaves_block=True) is None:
                    continue
            except _MissingVoxels:
                pass  # Unknown sky is not evidence of sun exposure.
        return False
    return True


def spider_candidate(row, origin):
    if bare(row.get("name")) != "spider" or not living(row) or type(row.get("id")) is not int:
        return False
    try:
        pos = point3(row.get("pos"))
    except Replan:
        return False  # /status.nearest_hostile normally has no coordinates.
    return abs(block_cell(pos)[1] - block_cell(origin)[1]) <= 2 and dist(origin, pos) <= SPIDER_RADIUS


def _spider_failures(state):
    scope = state.world_scope()
    saved_scope, misses = _spider_misses.get(state, (None, None))
    if saved_scope != scope:
        misses = {}
        _spider_misses[state] = scope, misses
    return misses


def spider_cooling(state, entity_id):
    miss = _spider_misses.get(state)
    return bool(miss and miss[0] == state.world_scope() and
                (attempt := miss[1].get(entity_id)) and monotonic() < attempt[1])


def spider_retry_remaining(state):
    miss = _spider_misses.get(state)
    if miss is None or miss[0] != state.world_scope():
        return None
    now = monotonic()
    return min((retry_at - now for _, retry_at, _ in miss[1].values() if retry_at > now), default=None)


def spider_approach_failed(state, entity_id, code=None):
    failures = _spider_failures(state)
    now = monotonic()
    for eid in tuple(failures):
        if failures[eid][2] <= now:
            del failures[eid]
    previous, _, _ = failures.get(entity_id, (0, 0, 0))
    count = previous + 1
    cooldown = 90 if count >= 2 else 60 if code == "path_not_found" else 0
    failures[entity_id] = count, now + cooldown, now + (cooldown if count >= 2 else 180)


def spider_approach_succeeded(state, entity_id):
    miss = _spider_misses.get(state)
    if miss is not None and miss[0] == state.world_scope():
        miss[1].pop(entity_id, None)


def can_swing_spider(ex, st, aim):
    eye = eye_pos(st)
    return dist(eye, aim) <= SPIDER_REACH and ray_clear_to_point(
        ex, eye, aim, passable=_DRY_SPACE, reject_waterlogged=True,
    )


def _dry_headroom(ex, cell):
    row = observe_block(ex, cell)
    return bare(row.get("name")) in _DRY_SPACE and (row.get("properties") or {}).get("waterlogged") not in (True, "true")


def _dry_step(ex, start, end):
    if not (_standable_cell(ex, end) and all(_dry_headroom(ex, (end[0], end[1] + dy, end[2])) for dy in (0, 1))):
        return False
    if start[1] == end[1]:
        return True
    x, y, z = start if start[1] < end[1] else end
    return _dry_headroom(ex, (x, y + 2, z))


def short_spider_approach(ex, st, spider, *, min_distance=2):
    """Precheck a dry walking corridor of level and single-block steps, not a flat ray."""
    start, dest = feet_pos(st), point3(spider["pos"])
    here, end = block_cell(start), block_cell(dest)
    if abs(here[1] - end[1]) > 2 or not min_distance < dist(start, dest) <= SPIDER_RADIUS:
        return None
    for x, _, z in list(voxel_line_cells((start[0], 0, start[2]), (dest[0], 0, dest[2])))[1:]:
        px, py, pz = here
        for y in (py, py + 1, py - 1):
            next_cell = (x, y, z)
            if abs(y - end[1]) > 2 or ((x, z) == (end[0], end[2]) and y != end[1]):
                continue
            if not _dry_step(ex, here, next_cell):
                continue
            if x != px and z != pz and not any(
                _dry_step(ex, here, corner) and _dry_step(ex, corner, next_cell)
                for corner in ((x, py, pz), (px, py, z), (x, y, pz), (px, y, z))
            ):
                continue
            here = next_cell
            break
        else:
            return None
    return dest if here == end else None


class SpiderApproachMiss(Replan):
    """The target could not be approached; callers may select a different spider."""


def approach_spider(ex, state, st, spider, dest):
    if dest is None:
        spider_approach_failed(state, spider["id"])
        raise SpiderApproachMiss("未确认到蜘蛛的干燥台阶路线")
    if block_cell(st["pos"])[1] != block_cell(dest)[1]:
        card_hit("C-791", "高差 1~2 格寻路接近蜘蛛")
    epoch, scope = ex._preempt_epoch, state.world_scope()
    try:
        result = ex.move_to(pos=list(dest), rng=2, retries=0, stop_on=STOP_ON)
    except (ApiError, Replan) as exc:
        code, _ = failure(exc)
        if (code not in (*NAV_FAIL_CODES, "timeout", "stalled_early") or ex._preempt_epoch != epoch
                or state.world_scope() != scope or "抢占" in str(exc)):
            raise
        spider_approach_failed(state, spider["id"], code)
        yield rec("move_to", entity=spider["id"], pos=dest, error_code=code)
        raise SpiderApproachMiss(f"蜘蛛接近未到达：{code}") from exc
    yield rec("move_to", result, entity=spider["id"], pos=dest)
    after = settle_local_status(ex, state)
    if (result.get("interrupted_by") or result.get("dimension_changed") or state.world_scope() != scope
            or ex._preempt_epoch != epoch or not _grounded(ex, after, force=True)):
        raise Replan("蜘蛛接近中断或未确认干地落脚，停止追击")
    if dist(feet_pos(after), dest) > 2.65:
        spider_approach_failed(state, spider["id"])
        raise SpiderApproachMiss("寻路后未确认到达蜘蛛附近")
    return after
