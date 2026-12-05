"""地表应急采食与寻粮外迁（L2）。"""
from __future__ import annotations

import math
from collections.abc import Generator
from time import monotonic, sleep
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .combat_control import check_preempted, dry_combat_stance, hostile_near
from .field import _drop_name, _stance_cells, _standable_cell, _support_snapshot, scan_blocks, scan_entities
from .items import AIR, NAV_FAIL_CODES, SkillTerrain, bare
from .night_shelter import _dry_shore_route
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block, feet_pos
from .observations import observe_block
from .survival import _stand_for
from .world_memo import memo_for

_FORAGE_GROUND: tuple[str, ...] = (
    "grass_block", "dirt", "coarse_dirt", "podzol", "rooted_dirt", "moss_block", "sand",
)
FOOD_MOVE_FAILURES = frozenset((*NAV_FAIL_CODES, "timeout", "out_of_reach", "read_timeout"))
_KELP_BLOCKS = ("kelp", "kelp_plant")
_KELP_SIGHTLINE = AIR | {"water", "seagrass", "tall_seagrass", *_KELP_BLOCKS}
SHORE_KELP_RADIUS = 8
APPLE_LEAVES = ("oak_leaves", "dark_oak_leaves")
_APPLE_DIG_LIMIT = 4
LOCAL_FOOD_RADIUS = 12
LOCAL_FOOD_RETRY_S = 60.0
EMPTY_FOOD_RETRY_S = 180.0
EMPTY_FOOD_SITE_RADIUS = 48.0  # A relocation must leave the original animal scan.
_empty_food_sites = WeakKeyDictionary()
_source_misses = WeakKeyDictionary()


def food_source_cooling(state, source, *, inputs=None):
    miss = _source_misses.get(state, {}).get(source)
    return (miss is not None and miss[0] == state.world_scope() and miss[3] == inputs
            and monotonic() < miss[2] and math.dist(miss[1], state.pos) < LOCAL_FOOD_RADIUS)


def cool_food_source(state, source, *, inputs=None):
    _source_misses.setdefault(state, {})[source] = (
        state.world_scope(), tuple(state.pos), monotonic() + LOCAL_FOOD_RETRY_S, inputs,
    )


def empty_food_site_wait(state, status):
    """Return (last scan timestamp, retry delay) for this site's current miss."""
    if not status.get("pos") or not (entry := _empty_food_sites.get(state)) or entry[0] != state.world_scope():
        return 0.0, 0.0
    here = feet_pos(status)
    now = monotonic()
    for pos, until, observed_at in reversed(entry[1]):
        if until > now and math.dist(pos, here) < EMPTY_FOOD_SITE_RADIUS:
            return observed_at, until - now
    return 0.0, 0.0

def cool_empty_food_site(state, pos):
    scope, now = state.world_scope(), monotonic()
    entry = _empty_food_sites.get(state)
    sites = [] if entry is None or entry[0] != scope else [
        (old, until, observed_at) for old, until, observed_at in entry[1] if until > now and old != pos
    ]
    _empty_food_sites[state] = scope, [*sites[-7:], (pos, now + EMPTY_FOOD_RETRY_S, now)]


def _apple_stance(ex, state, epoch):
    st = state.refresh_status(ex.client, max_age_s=0)
    check_preempted(ex, state, epoch)
    if hostile_near(st):
        raise Replan("采苹果时近敌，交回安全调度")
    if not st.get("on_ground") or not dry_combat_stance(st):
        card_hit("C-701", "脚位湿滑或离地，结束本轮苹果采集而不打断补粮")
        return None
    return st


def harvest_oak_apples(ex, state, *, deadline: float):
    """A bounded ground-level sweep; never climb a canopy or dig its supporting leaves."""
    scan = scan_blocks(ex, state, APPLE_LEAVES, radius=5, limit=12, verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描橡树叶")
    epoch = ex._preempt_epoch
    before = state.count("apple")
    dug = False
    attempts = 0
    for row in scan["blocks"]:
        if monotonic() >= deadline:
            break
        if (st := _apple_stance(ex, state, epoch)) is None:
            return
        pos = row["pos"]
        x, y, z = block_cell(st["pos"])
        if (pos[1] < y or tuple(pos) == (x, y, z) or not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH)):
            continue
        block = observe_block(ex, pos, force=True)
        if (bare(block.get("name")) not in APPLE_LEAVES or block.get("diggable") is False
                or str((block.get("properties") or {}).get("persistent")).lower() == "true"):
            continue
        if attempts == 0:
            card_hit("C-701", "从干地挖可见天然橡树叶找苹果")
        attempts += 1
        card_hit("C-880", "挖橡树叶时禁用自动拾取，避免追树冠掉落物")
        if (yield from _dig_forage(ex, pos, collect=False, tool="hand")):
            dug = True
            state.refresh_inventory(ex.client)
            if state.count("apple") > before:
                return
        if attempts == _APPLE_DIG_LIMIT:
            card_hit("C-701", "四次挖叶仍未捡到苹果，停止挖叶")
            break
    if dug and _apple_stance(ex, state, epoch) is not None:
        yield from collect_visible_drops(ex, state, {"apple"}, deadline=deadline, radius=5, max_targets=1)


def _dig_forage(ex, pos, *, collect: bool = True, tool=None):
    try:
        res = ex.dig(pos, collect=collect, tool=tool, stop_on=("hurt", "death"), retries=0)
    except Replan as exc:
        code, extra = failure(exc)
        if (code not in {"nothing_to_dig", "out_of_reach", "dig_unconfirmed", "protected_region"}
                or extra.get("interrupted_by") or extra.get("dimension_changed")
                or extra.get("cause") in ("hurt", "death") or "抢占" in str(exc)):
            raise
        yield rec("dig", pos=pos, error_code=code)
        return False
    yield rec("dig", res, pos=pos)
    if res.get("interrupted_by") or res.get("dimension_changed"):
        raise Replan("采食挖掘被中断或切换维度")
    return True


def forage_move(ex, pos, *, rng, timeout: float, reason: str, stop_on=None):
    if timeout <= 0:
        return False
    try:
        res = ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0, stop_on=stop_on,
                         avoid_recent_stalls=True) if stop_on else (
            ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0, avoid_recent_stalls=True)
        )
    except Replan as exc:
        code, extra = failure(exc)
        if code not in FOOD_MOVE_FAILURES or extra.get("cause") in ("hurt", "death") or "抢占" in str(exc):
            raise
        if code == "unreachable_recent":
            card_hit("C-404", f"觅食跳过近期早停的站位：{reason}")
        yield rec("move_to", pos=pos, error_code=code, reason=reason)
        return False
    yield rec("move_to", res, pos=pos, reason=reason)
    if res.get("interrupted_by") or res.get("dimension_changed"):
        raise Replan("觅食移动被中断或切换维度")
    return True


def _nearby_pickup_stance(ex, st, drop, cell, deadline, *, shore_route=None):
    """Search near the drop, including dry land one step below it."""
    if st.get("on_ground") is not True or not dry_combat_stance(st):
        return None
    here = feet_pos(st)
    if abs(drop[1] - here[1]) > 1.5 or math.dist(here, drop) > 3.5:
        return None
    x, y, z = cell
    candidates = []
    for dy in ((0, -1, 1) if shore_route is not None else (0, -1)):
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0 and shore_route is None:
                    continue
                pos = (x + dx + 0.5, y + dy, z + dz + 0.5)
                # A neighboring center must be close to the drop on both horizontal axes.
                if (abs(pos[0] - drop[0]) <= 1.0 and abs(pos[2] - drop[2]) <= 1.0
                        and abs(pos[1] - here[1]) <= 1.5 and math.dist(here, pos) <= 3.5):
                    candidates.append(pos)
    candidates.sort(key=lambda pos: (math.hypot(pos[0] - drop[0], pos[2] - drop[2]), math.dist(here, pos)))
    if not candidates or monotonic() >= deadline:
        return None
    names = _support_snapshot(ex, (c for pos in candidates for c in _stance_cells(block_cell(pos))),
                              dimension=st.get("dimension"))
    return next((pos for pos in candidates if monotonic() < deadline
                 and _standable_cell(ex, pos, names=names)
                 and (shore_route is None or shore_route(pos))), None)


def collect_visible_drops(ex, state, targets, *, deadline: float, radius: int, max_targets: int, approach=None,
                          local_fallback_targets=()):
    """优先拾取常规目标；仅在近场备选确认入包时返回 True。"""
    if monotonic() >= deadline:
        return
    scan = scan_entities(ex, state, "item", radius=radius)
    if not scan["ready"]:
        raise Replan("世界实体加载尚未就绪（not_ready），暂无法扫描食物掉落物")
    attempted = set()
    entities = scan["entities"]
    if local_fallback_targets:
        entities = sorted(entities, key=lambda entity: _drop_name(entity) in local_fallback_targets)
    for entity in entities:
        if len(attempted) >= max_targets or monotonic() >= deadline:
            break
        pos = entity["pos"]
        item = _drop_name(entity)
        local_fallback = item in local_fallback_targets
        if local_fallback:
            st = state.snapshot()
            if (st.get("on_ground") is not True or not dry_combat_stance(st) or hostile_near(st)
                    or math.dist(feet_pos(st), pos) > LOCAL_FOOD_RADIUS):
                continue
        elif item not in targets:
            continue
        cell = block_cell(pos)
        if cell in attempted:
            continue
        before, epoch = state.count(item), ex._preempt_epoch
        fallback = False
        if approach is not None:
            moved = yield from approach(pos)
            if not moved:
                continue
        else:
            dest = pos
            fallback = not _standable_cell(ex, pos)
            if fallback:
                dest = _nearby_pickup_stance(ex, state.snapshot(), pos, cell, deadline)
                if dest is None:
                    continue
            timeout = min(4.0, deadline - monotonic())
            if timeout <= 0:
                break
            if fallback or local_fallback:
                check_preempted(ex, state, epoch)
            if fallback:
                card_hit("C-642", "掉落格不可站，改从已复核的低一级或相邻干地拾取")
            moved = yield from forage_move(ex, dest, rng=0.5, timeout=timeout, reason="food_pickup",
                                           stop_on=("hurt", "death") if fallback or local_fallback else None)
        attempted.add(cell)
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        # A short approach can arrive before a fresh drop is eligible for pickup.
        if moved and state.count(item) <= before and (remaining := min(0.5, deadline - monotonic())) > 0:
            check_preempted(ex, state, epoch)
            if not fallback:
                card_hit("C-952", "直接或自定义靠近掉落后未入包，等待拾取并复读")
            sleep(remaining)
            check_preempted(ex, state, epoch)
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
        if local_fallback and state.count(item) > before:
            return True


def _kelp_pickup_range(feet, drop):
    return (abs(feet[0] - drop[0]) <= 1.0 and abs(feet[2] - drop[2]) <= 1.0
            and -0.5 <= drop[1] - feet[1] <= 1.5)


def harvest_shore_kelp(ex, state, *, deadline: float) -> Generator[dict, None, None]:
    """从干岸挖浅水海带，只从有干地路线的站位接漂浮掉落。"""
    if monotonic() >= deadline:
        return
    scan = scan_blocks(ex, state, _KELP_BLOCKS, radius=SHORE_KELP_RADIUS, limit=6, skill_name="gather_food", verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描海带")
    blocks = scan["blocks"]
    if not blocks:
        return
    terrain = None
    scope, epoch = state.world_scope(), ex._preempt_epoch
    bank = None
    dug = False
    attempted_dig = False

    def shore_status():
        nonlocal bank
        st = state.refresh_status(ex.client, max_age_s=0)
        check_preempted(ex, state, epoch)
        if state.world_scope() != scope or st.get("ready") is False or st.get("alive") is False:
            raise Replan("采海带期间世界或角色状态已变化")
        if not st.get("pos") or hostile_near(st):
            raise Replan("站位或近敌状态变化，停止采海带")
        if st.get("in_water") or st.get("submerged"):
            if (bank is not None and not (st.get("in_lava") or st.get("on_fire") or st.get("in_vehicle"))
                    and math.dist(feet_pos(st), bank) <= 6
                    and _dry_shore_route(ex, state, block_cell(bank), block_cell(bank), scope[0])):
                check_preempted(ex, state, epoch)
                card_hit("C-1025", "采海带时涉水，尝试退到复核过的原干岸脚格")
                yield from forage_move(ex, bank, rng=0, timeout=3, reason="kelp_return_to_shore",
                                       stop_on=("hurt", "death"))
                after = state.refresh_status(ex.client, max_age_s=0)
                check_preempted(ex, state, epoch)
                if (state.world_scope() == scope and after.get("alive") is not False
                        and after.get("ready") is not False and after.get("on_ground") is True
                        and dry_combat_stance(after) and after.get("pos")
                        and block_cell(after["pos"]) == block_cell(bank)):
                    raise Replan("采海带时涉水，已退回干岸")
            raise Replan("采海带时涉水，未确认回到干岸")
        if st.get("on_ground") is not True or not dry_combat_stance(st):
            raise Replan("站位或近敌状态变化，停止采海带")
        x, y, z = block_cell(st["pos"])
        bank = (x + 0.5, y, z + 0.5)
        return st

    def approach_drop(drop):
        st = yield from shore_status()
        here = feet_pos(st)
        if _kelp_pickup_range(here, drop):
            return True  # Let the pickup delay elapse without moving.

        def dry_route(dest):
            return (_kelp_pickup_range(dest, drop)
                    and _dry_shore_route(ex, state, block_cell(here), block_cell(dest), scope[0]))

        stand = _nearby_pickup_stance(ex, st, drop, block_cell(drop), deadline, shore_route=dry_route)
        timeout = min(3, deadline - monotonic())
        if stand is None or timeout <= 0:
            return False
        check_preempted(ex, state, epoch)
        card_hit("C-1025", "只沿复核过的干地靠近漂浮海带")
        yield from forage_move(ex, stand, rng=0, timeout=timeout, reason="shore_kelp_pickup",
                               stop_on=("hurt", "death"))
        after = yield from shore_status()
        return _kelp_pickup_range(feet_pos(after), drop)

    st = yield from shore_status()
    approached = False
    for index, block in enumerate(blocks):
        if monotonic() >= deadline:
            break
        if index:
            st = yield from shore_status()
        pos = block["pos"]
        if pos[1] < math.floor(st["pos"][1]) - 2:
            continue
        if not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, passable=_KELP_SIGHTLINE):
            if approached:
                continue
            aim = tuple(v + 0.5 for v in pos)
            stand = _stand_for(
                ex, st, aim, reach=DIG_EYE_REACH, max_distance=6,
                clear=lambda feet: can_reach_block(ex, {"pos": feet, "sneaking": st.get("sneaking")},
                                                    pos, reach=DIG_EYE_REACH, passable=_KELP_SIGHTLINE),
            )
            if (stand is None
                    or not _dry_shore_route(ex, state, block_cell(st["pos"]), block_cell(stand), scope[0])):
                continue
            approached = True
            check_preempted(ex, state, epoch)
            moved = yield from forage_move(ex, stand, rng=0.5, timeout=min(3, deadline - monotonic()),
                                          reason="shore_kelp", stop_on=("hurt", "death"))
            st = yield from shore_status()
            if not moved:
                continue
            if not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH, passable=_KELP_SIGHTLINE):
                continue
        if terrain is None:
            terrain = SkillTerrain(ex, (b["pos"] for b in blocks[index:]))
        if terrain.name(pos) not in _KELP_BLOCKS:
            continue
        if terrain.used_section:
            card_hit("C-489", "浅水海带从区块段复核采集候选")
        if monotonic() >= deadline:
            break
        terrain = None  # Dig can also remove the rest of a kelp column.
        check_preempted(ex, state, epoch)
        attempted_dig = True
        card_hit("C-701", "优先从干岸采海带补粮")
        card_hit("C-1025", "从干岸挖海带，关闭网关自动追拾")
        dug = (yield from _dig_forage(ex, pos, collect=False)) or dug
    if attempted_dig:
        yield from shore_status()
    if dug:
        yield from collect_visible_drops(ex, state, {"kelp"}, deadline=deadline, radius=4, max_targets=6,
                                         approach=approach_drop)
        yield from shore_status()
    state.refresh_inventory(ex.client)


def forage_surface_stride(ex, state, *, deadline: float, recovery: bool) -> Generator[dict, None, bool]:
    """尝试一次陆地外迁；卡死恢复只选短距站位，且必须实测水平位移。"""
    if monotonic() >= deadline:
        return False
    min_dist, radius = (4.0, 10) if recovery else (16.0, 32)
    st = state.refresh_status(ex.client, max_age_s=0) or {}
    pos = st.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return False
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    if (st.get("ready") is False or st.get("alive") is False or st.get("on_ground") is not True
            or (not recovery and py < 56.0)
            or any(st.get(key) for key in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))):
        return False
    hostile = st.get("nearest_hostile") or {}
    if isinstance(hostile, dict):
        try:
            if float(hostile.get("dist", 99.0)) < 12.0:
                return False
        except (TypeError, ValueError):
            pass
    try:
        found = ex.client.find_blocks(types=list(_FORAGE_GROUND), radius=radius, limit=250) or {}
    except ApiError as exc:
        if exc.code in ("not_ready", "not_loaded"):
            return False
        raise
    dim = bare(st.get("dimension") or "overworld").strip().lower() or "overworld"
    memo = memo_for(state)
    visited = memo.visited_grid_cells(dimension=dim)
    cands: list[tuple[int, float, list[float]]] = []
    for blk in found.get("blocks") or ():
        bp = blk.get("pos") if isinstance(blk, dict) else None
        if not isinstance(bp, (list, tuple)) or len(bp) < 3:
            continue
        bx, by, bz = int(bp[0]), int(bp[1]), int(bp[2])
        d = math.hypot(bx + 0.5 - px, bz + 0.5 - pz)
        dy = abs(by + 1 - py)
        if not min_dist <= d <= radius or dy > (4.0 if recovery else 8.0):
            continue
        rank = (0, math.hypot(d, dy)) if recovery else (int((bx // 32, bz // 32) in visited), -d)
        cands.append((*rank, [bx + 0.5, float(by + 1), bz + 0.5]))
    cands.sort(key=lambda r: (r[0], r[1]))
    dest = next((dest for _, _, dest in cands[:12]
                 if monotonic() < deadline and _standable_cell(ex, dest)), None)
    timeout = min(4.0 if recovery else 6.0, deadline - monotonic())
    if dest is None or timeout <= 0:
        return False
    reason = "food_hunt_recovery_stride" if recovery else "food_forage_stride"
    yield from forage_move(ex, dest, rng=1, timeout=timeout, reason=reason)
    after = state.refresh_status(ex.client, max_age_s=0)
    ap = after.get("pos")
    if (after.get("dimension") != st.get("dimension") or after.get("alive") is False
            or after.get("ready") is False or not isinstance(ap, (list, tuple)) or len(ap) != 3):
        return False
    if math.hypot(ap[0] - px, ap[2] - pz) < (3.0 if recovery else 6.0):
        return False
    memo.mark_grid_visited(ap, dimension=dim)
    return True
