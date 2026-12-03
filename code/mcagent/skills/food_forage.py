"""地表应急采食与寻粮外迁（L2）。"""
from __future__ import annotations

import math
from collections.abc import Generator
from time import monotonic, sleep

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .combat_control import check_preempted, dry_combat_stance
from .field import _drop_name, _stance_cells, _standable_cell, _support_snapshot, scan_blocks, scan_entities
from .items import AIR, NAV_FAIL_CODES, SkillTerrain, bare
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block, feet_pos
from .world_memo import memo_for

_FORAGE_GROUND: tuple[str, ...] = (
    "grass_block", "dirt", "coarse_dirt", "podzol", "rooted_dirt", "moss_block", "sand",
)
FOOD_MOVE_FAILURES = frozenset((*NAV_FAIL_CODES, "timeout", "out_of_reach", "read_timeout"))
_KELP_BLOCKS = ("kelp", "kelp_plant")
_KELP_SIGHTLINE = AIR | {"water", "seagrass", "tall_seagrass", *_KELP_BLOCKS}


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


def _nearby_pickup_stance(ex, st, drop, cell, deadline):
    """Search near the drop, including dry land one step below it."""
    if st.get("on_ground") is not True or not dry_combat_stance(st):
        return None
    here = feet_pos(st)
    if abs(drop[1] - here[1]) > 1.5 or math.dist(here, drop) > 3.5:
        return None
    x, y, z = cell
    candidates = []
    for dy in (0, -1):
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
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
    return next((pos for pos in candidates if monotonic() < deadline and _standable_cell(ex, pos, names=names)), None)


def collect_visible_drops(ex, state, targets, *, deadline: float, radius: int, max_targets: int, approach=None):
    """有界拾取并复读背包；自定义 approach(pos) 须验证站位，发出移动才返回 True。"""
    if monotonic() >= deadline:
        return
    scan = scan_entities(ex, state, "item", radius=radius)
    if not scan["ready"]:
        raise Replan("世界实体加载尚未就绪（not_ready），暂无法扫描食物掉落物")
    attempted = set()
    for entity in scan["entities"]:
        if len(attempted) >= max_targets or monotonic() >= deadline:
            break
        pos = entity["pos"]
        item = _drop_name(entity)
        if item not in targets:
            continue
        cell = block_cell(pos)
        if cell in attempted:
            continue
        settle_on_no_gain = None
        if approach is not None:
            if not (yield from approach(pos)):
                continue
        else:
            dest = pos
            fallback = not _standable_cell(ex, pos)
            if fallback:
                epoch = ex._preempt_epoch
                dest = _nearby_pickup_stance(ex, state.snapshot(), pos, cell, deadline)
                if dest is None:
                    continue
                before = state.count(item)
            timeout = min(4.0, deadline - monotonic())
            if timeout <= 0:
                break
            if fallback:
                check_preempted(ex, state, epoch)
                card_hit("C-642", "掉落格不可站，改从已复核的低一级或相邻干地拾取")
            moved = yield from forage_move(ex, dest, rng=0.5, timeout=timeout, reason="food_pickup",
                                           stop_on=("hurt", "death") if fallback else None)
            if fallback and moved:
                settle_on_no_gain = (before, epoch)
        attempted.add(cell)
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        if settle_on_no_gain is not None:
            before, epoch = settle_on_no_gain
            # A short approach can arrive before a fresh drop is eligible for pickup.
            if state.count(item) <= before and (remaining := min(0.5, deadline - monotonic())) > 0:
                check_preempted(ex, state, epoch)
                sleep(remaining)
                check_preempted(ex, state, epoch)
                state.invalidate_inventory()
                state.refresh_inventory(ex.client)


def harvest_shore_kelp(ex, state, *, deadline: float) -> Generator[dict, None, None]:
    """从岸上挖可见的浅水海带，使用挖掘接口自带的近场拾取。"""
    if monotonic() >= deadline:
        return
    scan = scan_blocks(ex, state, _KELP_BLOCKS, radius=5, limit=4, skill_name="gather_food", verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描海带")
    blocks = scan["blocks"]
    terrain = None
    for index, block in enumerate(blocks):
        if monotonic() >= deadline:
            break
        st = state.refresh_status(ex.client, max_age_s=0)
        if (st.get("on_ground") is not True or not st.get("pos")
                or st.get("in_water") or st.get("submerged") or st.get("in_lava")):
            break
        pos = block["pos"]
        if pos[1] < math.floor(st["pos"][1]) - 2 or not can_reach_block(
            ex, st, pos, reach=DIG_EYE_REACH, passable=_KELP_SIGHTLINE,
        ):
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
        try:
            res = ex.dig(pos, collect=True)
        except Replan as exc:
            code, _ = failure(exc)
            if code not in ("nothing_to_dig", "out_of_reach", "dig_unconfirmed", "protected_region") or "抢占" in str(exc):
                raise
            yield rec("dig", pos=pos, error_code=code)
        else:
            yield rec("dig", res, pos=pos)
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
