"""L2 已知地标与群系锚点导航原语（不注册、不触碰 nav.py 真机基线常量）。

供 T2/T3/T4 群系与结构技能统一调用：当原地扫描未发现目标方块或生物时，
从 `WorldResourceMemo` 取出当前维度下最近的地标或群系锚点并导航前往后再复扫。
"""
from __future__ import annotations

import math
from collections.abc import Collection, Generator, Iterable, Iterator, Sequence
from time import monotonic, sleep

from requests import Timeout

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from . import nav
from .base import failure, rec
from .items import bare
from .night_shelter import is_night_shelter_window, safe_for_night_work
from .sightline import Cell, Point3, block_cell, block_center, eye_to_block_dist, feet_pos
from .world_memo import WorldResourceMemo, memo_for


_MAX_LEG = 28.0
_MIN_HOP = 20.0
_LEG_TIMEOUT = 12.0
_MAX_LEGS = 8
_DEEP_VERTICAL_GAP = 12.0
_LANDMARK_SUPPORT = nav._HOP_SUPPORT | {"moss_block", "pale_moss_block", "soul_sand", "soul_soil"}


class LandmarkRouteBlocked(EnvBlocked):
    def __init__(self, label: str) -> None:
        super().__init__(
            f"地标 {label} 位于地下或地形阻隔，地表暂不可达",
            missing_predicate=f"reachable_landmark:{label}",
            searched_volume="地标锚点分段路线",
            wake_on="chunk_moved",
        )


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


def available_landmark_anchors(
    memo: WorldResourceMemo, cells: Iterable[Cell], *, dimension: str,
) -> Iterator[Cell]:
    for cell in cells:
        if memo.is_blocked(cell, dimension=dimension, category="landmark"):
            card_hit("C-414", f"跳过冷却中的地标锚点 {cell}")
            continue
        yield cell


def select_landmark_anchor(
    state: State, st: dict, kinds: str | Sequence[str], *, min_dist: float = 8.0, excluded: Collection[Cell] = (),
) -> tuple[str, tuple[int, int, int]] | None:
    """Select the nearest anchor outside min_dist without moving or refreshing status."""
    dim = _norm_dim(state)
    best_dist = float("inf")
    best_cell = None
    cells = (cell for cell in _collect_anchor_cells(state, kinds, dimension=dim) if cell not in excluded)
    for cell in available_landmark_anchors(memo_for(state), cells, dimension=dim):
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


def landmark_travel_ready(state: State, st: dict, *, night: bool) -> bool:
    return (st.get("on_ground") is not False
            and safe_for_night_work(state, st, clear_dist=12.0 if night else 8.0,
                                    min_hp=14.0 if night else 8.0)
            and (night or st.get("health", 20.0) > 8.0))


def _check_landmark_interruption(ex: Executor, state: State, scope: tuple[str, int, int], epoch: int) -> None:
    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        raise Replan("地标分段导航被抢占或世界已变化")
    if state.safety_intent:
        raise Replan("地标分段导航遇险或受伤，交由避险")


def _check_landmark_damage(before: dict, after: dict) -> None:
    hp, previous_hp = after.get("health", 20.0), before.get("health", 20.0)
    if type(hp) in (float, int) and type(previous_hp) in (float, int) and hp < previous_hp:
        raise Replan("地标分段导航遇险或受伤，交由避险")


def _sample_landmark_landing(
    ex: Executor, state: State, st: dict, scope: tuple[str, int, int], epoch: int,
) -> dict:
    deadline = monotonic() + 0.4
    while st.get("on_ground") is False and deadline - monotonic() > 0.1:
        sleep(0.1)
        _check_landmark_interruption(ex, state, scope, epoch)
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        try:
            st = state.refresh_status(ex.client, max_age_s=0, timeout_s=remaining)
        except TimeoutError:
            break
        except ApiError as err:
            if err.code != "network" or not isinstance(err.__cause__, Timeout):
                raise
            break
        _check_landmark_interruption(ex, state, scope, epoch)
    if st.get("on_ground") is True:
        card_hit("C-417", "地标出发短时复读确认落地")
    return st


def _check_landmark_travel(state: State, st: dict) -> None:
    night = is_night_shelter_window(st)
    if not landmark_travel_ready(state, st, night=night):
        wake_on = "day" if night else "health_or_clear_area"
        card_hit("C-417", f"地标安全出行门槛不满足，挂起至 {wake_on}")
        raise EnvBlocked(
            "地标安全出行条件不足", missing_predicate="safe_landmark_travel",
            searched_volume="地标安全出行门槛", wake_on=wake_on,
        )


def _cool_landmark_route(state: State, cell: Cell, dimension: str, label: str) -> LandmarkRouteBlocked:
    memo_for(state).mark_unreachable(cell, dimension=dimension, category="landmark", error_code="route_blocked")
    return LandmarkRouteBlocked(label)


def walk_to_landmark_anchor(
    ex: Executor, state: State, st: dict, cell: Cell, *, label: str, rng: int = 4, approach: Cell | None = None,
) -> Generator[dict, None, None]:
    # Some callers select a stand cell beside the landmark; cooldown still belongs to the anchor.
    approach = cell if approach is None else approach
    cx, _, cz = block_center(approach)
    dest = (cx, float(approach[1]), cz)
    field_travel = not any(tag in label.lower() for tag in ("shelter", "bunker", "camp"))
    rng = max(1, int(rng))
    scope, epoch = state.world_scope(), ex._preempt_epoch
    attempted: set[Cell] = set()
    for leg in range(_MAX_LEGS):
        _check_landmark_interruption(ex, state, scope, epoch)
        if field_travel and st.get("on_ground") is False:
            landed = _sample_landmark_landing(ex, state, st, scope, epoch)
            _check_landmark_interruption(ex, state, scope, epoch)
            if leg:
                _check_landmark_damage(st, landed)
            st = landed
        cur = feet_pos(st)
        distance = _horizontal_distance(cur, dest)
        final = distance <= _MAX_LEG
        direct = leg == 0 and final
        deep_final = final and abs(cur[1] - dest[1]) >= _DEEP_VERTICAL_GAP
        # A nearby shelter allows retreat; a segmented trip still needs safe departure.
        if field_travel or not direct:
            _check_landmark_travel(state, st)
        if final:
            target = dest  # A landmark may itself be a solid block; keep the approach radius.
        else:
            candidates = _toward_landmark(cur, dest, distance, attempted)
            target = nav._stand_waypoint(ex, state, scope[0], candidates, support=_LANDMARK_SUPPORT)
        _check_landmark_interruption(ex, state, scope, epoch)
        if target is None:
            after = state.refresh_status(ex.client, max_age_s=0)
            _check_landmark_interruption(ex, state, scope, epoch)
            _check_landmark_damage(st, after)
            _check_landmark_travel(state, after)
            card_hit("C-518", f"地标 {label} 分段无已观察到的干燥航点，冷却锚点 {cell}")
            raise _cool_landmark_route(state, cell, scope[0], label)
        if leg == 0 and not final:
            card_hit("C-333", f"远距地标 {label} 改走已核实的干燥航点")
        try:
            yield from _landmark_leg(ex, target, rng=rng if final else 0,
                                     timeout=30.0 if direct else _LEG_TIMEOUT, label=label)
        except Replan as err:
            if (deep_final and state.world_scope() == scope and ex._preempt_epoch == epoch
                    and not state.safety_intent):
                code, extra = failure(err)
                if not extra.get("target_unloaded") and (
                    isinstance(err, nav.NavRouteBlocked) or code in ("stalled", "path_not_found")
                ):
                    after = state.refresh_status(ex.client, max_age_s=0)
                    _check_landmark_interruption(ex, state, scope, epoch)
                    _check_landmark_damage(st, after)
                    _check_landmark_travel(state, after)
                    card_hit("C-414", f"地标 {label} 高差末段受阻，冷却锚点 {cell}")
                    raise _cool_landmark_route(state, cell, scope[0], label) from err
            raise
        after = state.refresh_status(ex.client, max_age_s=0)
        _check_landmark_interruption(ex, state, scope, epoch)
        _check_landmark_damage(st, after)
        if direct and not deep_final:
            return
        st = after
        cur = feet_pos(st)
        if math.dist(cur, dest) <= rng or math.dist(block_cell(cur), approach) <= rng:
            return
        if final:
            if deep_final:
                _check_landmark_travel(state, st)
                card_hit("C-414", f"地标 {label} 高差末段受阻，冷却锚点 {cell}")
                raise _cool_landmark_route(state, cell, scope[0], label)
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
    try_alternate_anchors: bool = False,
) -> Generator[dict, None, bool]:
    """L2 原语：若当前维度台账已记录目标地标或群系锚点，导航至最近锚点并返回 `True`。

    - 严格复用 `sightline.eye_to_block_dist` 排序与测距（AGENTS.md §9.2 #8）；
    - 若最近锚点已在 `min_dist` 格内，不发多余 `move_to`，返回 `False`；
    - 远距使用已确认可站立的航点，每次移动都先 yield，再复查状态。
    - 有可导航锚点但出行门槛不满足时挂起当前目标，而非回报未找到锚点。
    - 分段无干燥航点或高差末段确认受阻时冷却锚点；允许备选时改试其他未冷却锚点。
    """
    st = state.refresh_status(ex.client, max_age_s=0)
    label_check = kinds if isinstance(kinds, str) else ",".join(str(k) for k in kinds)
    tried: set[Cell] = set()
    blocked = None
    while (anchor := select_landmark_anchor(state, st, kinds, min_dist=min_dist, excluded=tried)) is not None:
        if blocked is not None:
            card_hit("C-414", f"绕过受阻地标，改试 {label_check} 备选锚点")
        try:
            yield from walk_to_landmark_anchor(ex, state, st, anchor[1], label=label_check, rng=rng)
        except LandmarkRouteBlocked as err:
            if not try_alternate_anchors:
                raise
            blocked = err
            tried.add(anchor[1])
            st = state.st
        else:
            return True
    if blocked is not None:
        raise blocked
    return False


__all__ = ["goto_known_landmark_or_biome"]
