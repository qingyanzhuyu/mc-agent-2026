"""L2 已知地标与群系锚点导航原语（不注册、不触碰 nav.py 真机基线常量）。

供 T2/T3/T4 群系与结构技能统一调用：当原地扫描未发现目标方块或生物时，
从 `WorldResourceMemo` 取出当前维度下最近的地标或群系锚点并导航前往后再复扫。
"""
from __future__ import annotations

import math
from collections.abc import Generator, Sequence

from ..cardhit import card_hit
from ..runtime import Executor, Replan, State
from . import nav
from .base import failure, rec
from .items import bare
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .sightline import Cell, Point3, block_cell, block_center, eye_to_block_dist, feet_pos
from .world_memo import memo_for


_MAX_LEG = 28.0
_MIN_HOP = 20.0
_LEG_TIMEOUT = 12.0
_MAX_LEGS = 8
_LANDMARK_SUPPORT = nav._HOP_SUPPORT | {"moss_block", "pale_moss_block", "soul_sand", "soul_soil"}


def _norm_dim(state: State) -> str:
    raw = (state.st or {}).get("dimension") or "overworld"
    dim = bare(str(raw)).strip().lower()
    if dim in ("nether", "the_nether"):
        return "the_nether"
    if dim in ("end", "the_end"):
        return "the_end"
    return dim or "overworld"


def _collect_anchor_cells(state: State, kinds: str | Sequence[str], *, dimension: str) -> list[tuple[int, int, int]]:
    memo = memo_for(state)
    reqs = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    cells: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    query_fn = getattr(memo, "biome_or_landmark_positions", None)
    for req in reqs:
        if not isinstance(req, str) or not req.strip():
            continue
        found = (
            query_fn(req, dimension=dimension)
            if callable(query_fn)
            else memo.landmarks(req, dimension=dimension)
        )
        for cell in found:
            if cell not in seen:
                seen.add(cell)
                cells.append(cell)
    return cells


def select_landmark_anchor(
    state: State, st: dict, kinds: str | Sequence[str], *, min_dist: float = 8.0,
) -> tuple[str, tuple[int, int, int]] | None:
    """Select the nearest anchor outside min_dist without moving or refreshing status."""
    dim = _norm_dim(state)
    best_dist = float("inf")
    best_cell = None
    for cell in _collect_anchor_cells(state, kinds, dimension=dim):
        try:
            distance = eye_to_block_dist(st, cell)
        except Replan:
            continue
        if min_dist < distance < best_dist:
            best_dist, best_cell = distance, cell
    return (dim, best_cell) if best_cell is not None else None


def _landmark_leg(ex: Executor, dest: Point3, *, rng: int, timeout: float, label: str) -> Generator[dict, None, None]:
    pos = list(dest)
    try:
        receipt = ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0)
    except Replan as err:
        yield rec("move_to", pos=pos, landmark=label, timeout=timeout, error_code=failure(err)[0])
        raise
    yield rec("move_to", receipt, pos=pos, landmark=label, timeout=timeout)
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        raise Replan("地标导航被打断或切换维度")


def _horizontal_distance(a: Point3, b: Point3) -> float:
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _toward_landmark(cur: Point3, dest: Point3, distance: float, attempted: set[Cell]) -> list[Cell]:
    # Aim just inside the bound so snapping to a block centre does not overshoot it.
    fraction = (_MAX_LEG - 0.75) / distance
    guide = (
        cur[0] + (dest[0] - cur[0]) * fraction,
        cur[1] + max(-5.0, min(5.0, (dest[1] - cur[1]) * fraction)),
        cur[2] + (dest[2] - cur[2]) * fraction,
    )
    return [cell for cell in nav._corridor_waypoints(cur, guide, _MAX_LEG)
            if cell not in attempted and _horizontal_distance(cur, nav._hop_center(cell)) >= _MIN_HOP]


def _check_landmark_travel(state: State, st: dict, previous_hp: float) -> None:
    night = is_night_shelter_window(st)
    # Existing night-only skills may still travel, but need the stricter night-work clearance.
    if (state.safety_intent or st.get("on_ground") is False
            or not safe_for_night_work(state, st, clear_dist=12.0 if night else 8.0,
                                       min_hp=14.0 if night else 8.0)
            or st.get("health", 20.0) <= 8 or st.get("health", 20.0) < previous_hp):
        raise Replan("地标分段导航遇险或受伤，交由避险")


def walk_to_landmark_anchor(
    ex: Executor, state: State, st: dict, cell: tuple[int, int, int], *, label: str, rng: int = 4,
) -> Generator[dict, None, None]:
    cx, _, cz = block_center(cell)
    dest = (cx, float(cell[1]), cz)
    cur = feet_pos(st)
    rng = max(1, int(rng))
    if _horizontal_distance(cur, dest) <= _MAX_LEG:
        yield from _landmark_leg(ex, dest, rng=rng, timeout=30.0, label=label)
        state.refresh_status(ex.client, max_age_s=0)
        return

    scope, epoch = state.world_scope(), ex._preempt_epoch
    hp = st.get("health", 20.0)
    attempted: set[Cell] = set()
    for leg in range(_MAX_LEGS):
        _check_landmark_travel(state, st, hp)
        distance = _horizontal_distance(cur, dest)
        final = distance <= _MAX_LEG
        if final:
            target = dest  # A landmark may itself be a solid block; keep the approach radius.
        else:
            candidates = _toward_landmark(cur, dest, distance, attempted)
            target = nav._stand_waypoint(ex, state, scope[0], candidates, support=_LANDMARK_SUPPORT)
            if target is None:
                raise nav.NavRouteBlocked("向地标无已观察到的干燥航点")
        if state.world_scope() != scope or ex._preempt_epoch != epoch or state.safety_intent:
            raise Replan("地标分段导航被抢占或世界已变化")
        if leg == 0:
            card_hit("C-333", f"远距地标 {label} 改走已核实的干燥航点")
        yield from _landmark_leg(ex, target, rng=rng if final else 0, timeout=_LEG_TIMEOUT, label=label)
        st = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            raise Replan("地标分段导航被抢占或世界已变化")
        _check_landmark_travel(state, st, hp)
        hp, cur = st.get("health", 20.0), feet_pos(st)
        if math.dist(cur, dest) <= rng or math.dist(block_cell(cur), cell) <= rng:
            return
        if final:
            raise nav.NavRouteBlocked("地标末段未到达接近范围")
        if distance - _horizontal_distance(cur, dest) < 1.0:
            attempted.add(block_cell(target))
            if len(attempted) >= 2:
                raise nav.NavRouteBlocked("地标分段导航连续两段无进展")
        else:
            attempted.clear()
    raise nav.NavRouteBlocked("地标分段导航已耗尽本轮航段预算")


def goto_known_landmark_or_biome(
    ex: Executor,
    state: State,
    kinds: str | Sequence[str],
    *,
    rng: int = 4,
    min_dist: float = 8.0,
) -> Generator[dict, None, bool]:
    """L2 原语：若当前维度台账已记录目标地标或群系锚点，导航至最近锚点并返回 `True`。

    - 严格复用 `sightline.eye_to_block_dist` 排序与测距（AGENTS.md §9.2 #8）；
    - 若最近锚点已在 `min_dist` 格内，不发多余 `move_to`，返回 `False`；
    - 远距使用已确认可站立的航点，每次移动都先 yield，再复查状态。
    """
    st = state.refresh_status(ex.client, max_age_s=0)
    label_check = kinds if isinstance(kinds, str) else ",".join(str(k) for k in kinds)
    hp = (st or {}).get("health")
    hp_crit = min(6.0, float(getattr(getattr(state, "config", None), "hp_crit", 6.0) or 6.0))
    if (
        isinstance(hp, (int, float))
        and not isinstance(hp, bool)
        and float(hp) <= hp_crit
        and not any(tag in label_check.lower() for tag in ("bunker", "shelter", "camp"))
    ):
        # 残血危急（<=6.0，如刚逃离蜘蛛/苦力怕仅剩 0.9~2.0 血）严禁立即折返奔赴野外结构地标撞回怪堆（避难所/碉堡回撤除外）
        return False
    anchor = select_landmark_anchor(state, st, kinds, min_dist=min_dist)
    if anchor is None:
        return False
    yield from walk_to_landmark_anchor(ex, state, st, anchor[1], label=label_check, rng=rng)
    return True


__all__ = ["goto_known_landmark_or_biome"]
