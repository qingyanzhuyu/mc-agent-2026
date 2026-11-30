"""地表应急采食与寻粮外迁（L2）。"""
from __future__ import annotations

import math
from collections.abc import Generator

from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .field import _drop_name, _standable_cell, scan_blocks, scan_entities
from .items import AIR, bare
from .observations import observe_block
from .sightline import DIG_EYE_REACH, can_reach_block
from .world_memo import memo_for

_FORAGE_GROUND: tuple[str, ...] = (
    "grass_block", "dirt", "coarse_dirt", "podzol", "rooted_dirt", "moss_block", "sand",
)
_NAV_ERRS: frozenset[str] = frozenset({
    "path_not_found", "unreachable", "timeout", "move_timeout", "stalled", "out_of_reach",
})
_KELP_BLOCKS = ("kelp", "kelp_plant")
_KELP_SIGHTLINE = AIR | {"water", "seagrass", "tall_seagrass", *_KELP_BLOCKS}


def collect_fallen_apples(ex, state) -> Generator[dict, None, None]:
    """只尝试一个有承重和净空的近处苹果掉落点。"""
    scan = scan_entities(ex, state, "item", radius=8)
    if not scan["ready"]:
        raise Replan("世界实体加载尚未就绪（not_ready），暂无法扫描苹果")
    for entity in scan["entities"]:
        pos = entity["pos"]
        if _drop_name(entity) != "apple" or not _standable_cell(ex, pos):
            continue
        try:
            res = ex.move_to(pos=pos, rng=0.5, timeout=6.0, retries=0)
        except Replan as exc:
            code, _ = failure(exc)
            if code not in _NAV_ERRS:
                raise
            yield rec("move_to", pos=pos, error_code=code)
        else:
            yield rec("move_to", res, pos=pos)
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        return


def harvest_shore_kelp(ex, state) -> Generator[dict, None, None]:
    """从岸上挖可见的浅水海带，使用挖掘接口自带的近场拾取。"""
    scan = scan_blocks(ex, state, _KELP_BLOCKS, radius=5, limit=4, skill_name="gather_food", verify=False)
    if not scan["ready"]:
        raise Replan("世界区块加载尚未就绪（not_ready），暂无法扫描海带")
    for block in scan["blocks"]:
        st = state.refresh_status(ex.client, max_age_s=0)
        if (st.get("on_ground") is not True or not st.get("pos")
                or st.get("in_water") or st.get("submerged") or st.get("in_lava")):
            break
        pos = block["pos"]
        if pos[1] < math.floor(st["pos"][1]) - 2 or not can_reach_block(
            ex, st, pos, reach=DIG_EYE_REACH, passable=_KELP_SIGHTLINE,
        ):
            continue
        if bare(observe_block(ex, pos).get("name")) not in _KELP_BLOCKS:
            continue
        try:
            res = ex.dig(pos, collect=True)
        except Replan as exc:
            code, _ = failure(exc)
            if code not in ("nothing_to_dig", "out_of_reach", "dig_unconfirmed", "protected_region"):
                raise
            yield rec("dig", pos=pos, error_code=code)
        else:
            yield rec("dig", res, pos=pos)
    state.refresh_inventory(ex.client)


def forage_surface_stride(ex, state, *, min_dist: float = 16.0, radius: int = 32) -> Generator[dict, None, bool]:
    """白天身处地表且周边无食物源时，主动向未访地表陆地外迁一步（16~32 格）以扩大觅食覆盖。"""
    st = state.refresh_status(ex.client, max_age_s=0) or {}
    pos = st.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return False
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    if py < 56.0 or st.get("in_water") or st.get("submerged") or st.get("in_lava"):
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
        if d < min_dist or abs((by + 1) - py) > 8.0:
            continue
        in_vis = 1 if (bx // 32, bz // 32) in visited else 0
        cands.append((in_vis, -d, [bx + 0.5, float(by + 1), bz + 0.5]))
    if not cands:
        return False
    cands.sort(key=lambda r: (r[0], r[1]))
    for _, _, dest in cands[:2]:
        try:
            res = ex.move_to(pos=dest, rng=2, timeout=20.0)
        except TypeError:
            try:
                res = ex.move_to(pos=dest, rng=2)
            except Replan as err:
                code, _ = failure(err)
                if code not in _NAV_ERRS:
                    raise
                yield rec("move_to", pos=dest, error_code=code, reason="food_forage_stride")
                continue
        except Replan as err:
            code, _ = failure(err)
            if code not in _NAV_ERRS:
                raise
            yield rec("move_to", pos=dest, error_code=code, reason="food_forage_stride")
            continue
        yield rec("move_to", res, pos=dest, reason="food_forage_stride")
        st_after = state.refresh_status(ex.client, max_age_s=0) or {}
        ap = st_after.get("pos") or dest
        if isinstance(ap, (list, tuple)) and len(ap) >= 3:
            memo.mark_grid_visited(ap, dimension=dim)
            if math.hypot(float(ap[0]) - px, float(ap[2]) - pz) >= 6.0:
                return True
    return False
