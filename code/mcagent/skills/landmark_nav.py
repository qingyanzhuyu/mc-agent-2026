"""L2 已知地标与群系锚点导航原语（不注册、不触碰 nav.py 真机基线常量）。

供 T2/T3/T4 群系与结构技能统一调用：当原地扫描未发现目标方块或生物时，
从 `WorldResourceMemo` 取出当前维度下最近的地标或群系锚点并导航前往后再复扫。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from time import monotonic, sleep

from requests import Timeout

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import EnvBlocked, Executor, Replan, State
from . import nav
from .base import failure, rec
from .buried_landmark import (
    CAVE_ENTRY_MIN_HP, DEFAULT_BURIED_MIN_HP, GEODE_APPROACH_BUDGET_S, PASSIVE_GEODE_MIN_HP,
    BuriedRouteBlocked, BuriedTravel, CAVE_LANDMARK_FINGERPRINTS, FINGERPRINTS, GEODE_UNDERGROUND_Y,
    access_route, blocked_access, buried_access_retry_remaining, buried_work_ready, is_buried,
    is_buried_route_failure, nearby_shaft_route, shallow_cave_anchor, underground_start,
)
from .diamond_camp import (
    TRIAL_TUNNEL_MAX_DIST, TRIAL_TUNNEL_MAX_DROP,
    trial_tunnel_budget_s, trial_tunnel_cells, trial_tunnel_ready,
)
from .items import STONE_OR_BETTER_PICKS, bare, norm_dim
from .landmark_surface import SurfaceRepairMiss, repair_surface_leg
from .mine_return import is_in_known_mine, is_underground_in_mine
from .mining import dry_footing
from .night_shelter import covered_landmark_mine, hostile_clear, is_night_shelter_window, safe_for_night_work
from .reach_check import move_or_fallback
from .safety_escape import EmergencyEscape
from .sightline import Cell, Point3, block_cell, block_center, eye_to_block_dist, feet_pos
from .surface_departure import recover_surface_departure
from .world_memo import WorldResourceMemo, memo_for


_MAX_LEG = 28.0
_MIN_HOP = 20.0
_LEG_TIMEOUT = 12.0
_MAX_LEGS = 8
_DEEP_VERTICAL_GAP = 12.0
_ROUTE_COOLDOWN_S = 120.0
_ANCHOR_CLUSTER_RADIUS = 8
_ANCHOR_CLUSTER_HEIGHT = 4
_MAX_ANCHOR_CLUSTERS = 3
_LANDMARK_SUPPORT = nav._HOP_SUPPORT | {"moss_block", "pale_moss_block", "soul_sand", "soul_soil"}
_BURIED_ENTRY_RADIUS = 8
_NEARBY_DESCENT_RADIUS = 4
_LOCAL_MINE_RADIUS = 128
_TRIAL_ANCHOR_RISE = 3  # BuriedTravel's room check can see fingerprints this far above the tread.
SURFACE_LAVA_MIN_Y = 50  # Matches passive surface_lava registration in world_memo.
_GEODE_DESCENT_RADIUS = 48
_GEODE_INTERRUPTION_COOLDOWN_S = 180.0
_MAX_RESUMES = 3
_MIN_DAY_HP = 6.0
_SAFETY_PAUSE = "地标分段导航遇险或受伤，交由避险"
_SURFACE_REPAIR_LANDMARKS = frozenset({"bee_nest", "beehive", "village", "pillager_outpost"})
_SIDE_TRIP_DESCENTS = frozenset({"trial_chambers", *CAVE_LANDMARK_FINGERPRINTS})


class LandmarkTravelPaused(Replan):
    """A checked-in route, not a failed skill attempt."""


@dataclass
class _LandmarkResume:
    scope: tuple[str, int, int]
    label: str
    anchor: Cell
    resumes: int
    leg: int
    attempted: set[Cell]
    stalled_hops: int
    failed_final: Cell | None
    # Keep the exact in-flight target, including its arrival rules, across an escape.
    pending: tuple[Point3, bool, int, bool, bool] | None


def _landmark_label(kinds: str | Sequence[str]) -> str:
    return kinds if isinstance(kinds, str) else ",".join(kinds)


def pending_landmark_route(
    state: State, resume_key: str | None, kinds: str | Sequence[str] | None = None,
) -> _LandmarkResume | None:
    routes = getattr(state, "_landmark_resume", None)
    saved = routes.get(resume_key) if routes and resume_key is not None else None
    if saved is not None:
        if saved.scope != state.world_scope():
            routes.pop(resume_key)
        elif kinds is None or saved.label == _landmark_label(kinds):
            return saved
    return None


class LandmarkRouteBlocked(EnvBlocked):
    def __init__(
        self, label: str, *, cooling: bool = False, reason: str = "", all_anchors_cooling: bool = False,
    ) -> None:
        self.label = label
        self.reason = reason
        message = f"地标 {label} 位于地下或地形阻隔，地表暂不可达"
        if cooling:
            message = f"地标 {label} 本区块路线冷却中"
        elif reason:
            message = f"地标 {label} 航段受阻：{reason}"
        if all_anchors_cooling:
            message += "；全部候选锚点路线冷却中"
        super().__init__(
            message,
            missing_predicate=f"reachable_landmark:{label}",
            searched_volume="地标锚点分段路线",
            wake_on="cooldown" if all_anchors_cooling else "chunk_moved",
            retry_after_s=_ROUTE_COOLDOWN_S if all_anchors_cooling else 0.0,
        )


def _landmark_dimension(state: State) -> str:
    """Fold short vanilla aliases only when matching navigable landmark anchors."""
    dim = norm_dim((state.st or {}).get("dimension")).lower()
    if dim == "nether":
        card_hit("C-885", "地标路线保留下界短别名映射")
        return "the_nether"
    if dim == "end":
        card_hit("C-885", "地标路线保留末地短别名映射")
        return "the_end"
    return dim


def _collect_anchor_cells(
    memo: WorldResourceMemo, kinds: str | Sequence[str], *, dimension: str, underground_lava: bool = False,
) -> list[Cell]:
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
        if req in ("lava_source", "water"):
            # Known liquid sources can be resource entries rather than landmarks.
            found.extend(entry.pos for entry in memo.query(req, dimension=dimension))
        if not underground_lava and dimension == "overworld" and req in ("lava_source", "surface_lava"):
            # Older memo files can contain low cells tagged as surface lava as well.
            found = [cell for cell in found if cell[1] >= SURFACE_LAVA_MIN_Y]
        for cell in found:
            if cell not in seen:
                seen.add(cell)
                cells.append(cell)
    return cells


def _nearby_landmark_anchors(
    state: State, kinds: str | Sequence[str], cell: Cell, *, dimension: str, underground_lava: bool = False,
) -> Iterator[Cell]:
    x, y, z = cell
    for neighbor in _collect_anchor_cells(memo_for(state), kinds, dimension=dimension, underground_lava=underground_lava):
        nx, ny, nz = neighbor
        if (neighbor != cell and abs(ny - y) <= _ANCHOR_CLUSTER_HEIGHT
                and max(abs(nx - x), abs(nz - z)) <= _ANCHOR_CLUSTER_RADIUS):
            yield neighbor


def available_landmark_anchors(
    memo: WorldResourceMemo, cells: Iterable[Cell], *, dimension: str,
) -> Iterator[Cell]:
    for cell in cells:
        if memo.is_blocked(cell, dimension=dimension, category="landmark"):
            card_hit("C-414", f"跳过冷却中的地标锚点 {cell}")
            continue
        yield cell


def select_landmark_anchor(
    state: State, st: dict, kinds: str | Sequence[str], *, min_dist: float = 8.0,
    max_distance: float = math.inf, excluded: Collection[Cell] = (), only_anchor: Cell | None = None,
    cave_kind: str | None = None, memo: WorldResourceMemo | None = None,
) -> tuple[str, tuple[int, int, int]] | None:
    """Select the nearest available anchor; buried caves can require travel even within min_dist."""
    dim = _landmark_dimension(state)
    best_dist = float("inf")
    best_cell = None
    memo = memo_for(state) if memo is None else memo
    cells = (cell for cell in _collect_anchor_cells(memo, kinds, dimension=dim)
             if cell not in excluded and (only_anchor is None or cell == only_anchor))
    for cell in available_landmark_anchors(memo, cells, dimension=dim):
        try:
            distance = eye_to_block_dist(st, cell)
        except Replan:
            continue
        needs_descent = (cave_kind is not None and (is_buried(cave_kind, st, cell)
                         or (cave_kind == "trial_chambers" and feet_pos(st)[1] - cell[1] >= 2)))
        if (distance <= max_distance and distance < best_dist
                and (distance > min_dist or needs_descent)):
            best_dist, best_cell = distance, cell
    return (dim, best_cell) if best_cell is not None else None


def _cave_entry_blocker(state: State, st: dict, dim: str) -> str:
    if (dim == "overworld" and safe_for_night_work(state, st, clear_dist=8, min_hp=CAVE_ENTRY_MIN_HP)
            and buried_work_ready(state, st, min_hp=CAVE_ENTRY_MIN_HP)):
        return ""
    return f"地下通路需要主世界安全站位、生命至少 {CAVE_ENTRY_MIN_HP} 且 8 格内无威胁"


def cave_landmark_blocked(
    state: State, st: dict, memo: WorldResourceMemo, kind: str, *,
    kinds: str | Sequence[str] | None = None, max_distance: float = math.inf,
    max_horizontal: float = math.inf, require_anchor: bool = False, only_anchor: Cell | None = None,
) -> str:
    """Check the anchor used by the live scan's excavation fallback, without RPCs."""
    kinds = kind if kinds is None else kinds
    dim = _landmark_dimension(state)
    try:
        here = block_cell(feet_pos(st))
    except Replan:
        return "缺少当前位置，无法确认洞穴入口"
    if landmark_route_cooling(state, st, kind, memo):
        return f"洞穴地标 {kind} 本区块路线冷却中"
    anchor = select_landmark_anchor(state, st, kinds, max_distance=max_distance, cave_kind=kind,
                                    only_anchor=only_anchor, memo=memo)
    missing = f"附近没有已记录且未受阻的洞穴地标：{kind}"
    if anchor is None:
        cells = _collect_anchor_cells(memo, kinds, dimension=dim)
        if cells and all(memo.is_blocked(cell, dimension=dim, category="landmark", error_code="buried_route_blocked")
                         for cell in cells):
            card_hit("C-972", f"{kind} 地下通路锚点均在冷却，暂缓启动")
            return f"洞穴地标 {kind} 地下通路冷却中"
        # A near same-layer anchor can be scanned without traveling to it.
        if require_anchor and not any(
            eye_to_block_dist(st, cell) <= min(8, max_distance)
            for cell in available_landmark_anchors(memo, cells, dimension=dim)
        ):
            return missing
        return ""
    target = anchor[1]
    if _horizontal_distance(here, target) > max_horizontal:
        return missing
    buried = is_buried(kind, st, target)
    route = access_route(state, here, kind, target, partial=True)
    if not (buried or route or is_in_known_mine(state, here, require_record=True)):
        return ""
    reason = _cave_entry_blocker(state, st, dim)
    if not reason:
        if buried_access_retry_remaining(state, dim, kind, target) > 0:
            reason = "地下结构入口仍在冷却"
        elif ((buried or route) and not (route and route[2])
              and not any(state.count(pick) for pick in STONE_OR_BETTER_PICKS)):
            reason = "地下通路需要石镐或更好的镐，或已记录的完整入口"
    if reason:
        card_hit("C-972", f"{kind} 地下通路门控：{reason}")
    return reason


def _landmark_leg(
    ex: Executor, dest: Point3, *, rng: int, timeout: float, label: str, stop_on: tuple[str, ...] = (),
) -> Generator[dict, None, None]:
    pos = list(dest)
    try:
        kwargs = {"stop_on": stop_on} if stop_on else {}
        receipt = ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0, **kwargs)
    except Replan as err:
        yield rec("move_to", pos=pos, landmark=label, timeout=timeout, error_code=failure(err)[0])
        raise
    yield rec("move_to", receipt, pos=pos, landmark=label, timeout=timeout)
    if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
        message = "晶洞导航被打断或切换维度" if label == "amethyst_geode" else "地标导航被打断或切换维度"
        raise Replan(message) from ApiError("interrupted", extra=receipt)


def _horizontal_distance(a: Point3, b: Point3) -> float:
    return math.hypot(a[0] - b[0], a[2] - b[2])


def _near_trial_level(kind: str | None, current: Cell, target: Cell) -> bool:
    return (kind == "trial_chambers" and 0 <= target[1] - current[1] <= _TRIAL_ANCHOR_RISE
            and _horizontal_distance(current, target) <= _LOCAL_MINE_RADIUS)


def _surface_waypoint(
    ex: Executor, state: State, dim: str, cur: Point3, cell: Cell, *, label: str, excluded: Cell | None = None,
    surface_support: frozenset[str] = _LANDMARK_SUPPORT, near_anchor_height: bool = False,
    buried_entry: bool = False,
) -> Point3 | None:
    x, anchor_y, z = cell
    y = math.floor(cur[1])
    offsets = sorted(((dx, dz) for dx in range(-3, 4) for dz in range(-3, 4)),
                     key=lambda d: abs(d[0]) + abs(d[1]))
    ys = (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6)
    candidates = [(x + dx, y + dy, z + dz) for dx, dz in offsets for dy in ys
                  if (x + dx, y + dy, z + dz) != excluded
                  and (not buried_entry or y + dy > anchor_y)
                  and (not near_anchor_height or (abs(y + dy - anchor_y) <= _ANCHOR_CLUSTER_HEIGHT
                       and math.dist(cur, nav._hop_center((x + dx, y + dy, z + dz))) <= _MAX_LEG))]
    waypoint = nav._stand_waypoint(ex, state, dim, candidates, support=surface_support)
    if (waypoint is None and not buried_entry and not near_anchor_height and abs(anchor_y - y) > 6
            and not is_buried(label, {"pos": cur}, cell)):
        anchor_ys = [anchor_y + dy for dy in (0, 1, -1, 2, -2, 3, -3) if abs(anchor_y + dy - y) > 6]
        candidates = [(x + dx, ny, z + dz) for dx, dz in offsets for ny in anchor_ys
                      if (x + dx, ny, z + dz) != excluded]
        waypoint = nav._stand_waypoint(ex, state, dim, candidates, support=surface_support)
        if waypoint is not None:
            card_hit("C-798", f"地标 {label} 在锚点高度找到干燥实底站位")
    if waypoint is not None and surface_support != _LANDMARK_SUPPORT:
        card_hit("C-738", f"地表开阶落点按地下入口承重规则选为 {block_cell(waypoint)}")
    return waypoint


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


def _short_surface_waypoint(
    ex: Executor, state: State, dim: str, cur: Point3, dest: Point3,
    excluded: Collection[Cell | None], support: frozenset[str],
) -> Point3 | None:
    """Probe closer and slightly off-axis when the standard corridor has no safe stance."""
    dx, dy, dz = (b - a for a, b in zip(cur, dest))
    remaining = math.dist(cur, dest)
    horizontal = math.hypot(dx, dz)
    side_x, side_z = (0, 4) if abs(dx) >= abs(dz) else (4, 0)
    candidates = {}
    for limit in (12.0, 6.0):
        fraction = min(1.0, limit / horizontal) if horizontal else 1.0
        for side in (0, -1, 1):
            guide = (cur[0] + dx * fraction + side * side_x,
                     cur[1] + max(-4.0, min(4.0, dy * fraction)),
                     cur[2] + dz * fraction + side * side_z)
            if guide == cur:
                continue
            for cell in nav._corridor_waypoints(cur, guide, limit):
                point = nav._hop_center(cell)
                if cell not in excluded and math.dist(point, dest) <= remaining - 1:
                    candidates[cell] = None
    return nav._stand_waypoint(ex, state, dim, list(candidates), support=support,
                              reason="复查地表短段和偏移干燥落点")


_NEUTRAL_ROUTE_MOBS = frozenset({"enderman"})
_DAY_NEUTRAL_ROUTE_MOBS = frozenset({"spider"})
_ROUTE_HOSTILE_RANGE = 8.0
_ROUTE_LAYER_GAP = 2.0


def _route_heading(st: Mapping[str, Any], dest: Any = None) -> tuple[float, float] | None:
    """优先用实际地标方向，其次用当前朝向；都没有时返回 None（保守拦近敌）。"""
    pos = st.get("pos")
    if dest is not None and isinstance(pos, Sequence) and len(pos) >= 3:
        try:
            dx, dz = float(dest[0]) - float(pos[0]), float(dest[2]) - float(pos[2])
        except (TypeError, ValueError, IndexError):
            dx = dz = 0.0
        if math.hypot(dx, dz) > 1e-6:
            return dx, dz
    yaw = st.get("yaw")
    if type(yaw) in (int, float) and math.isfinite(yaw):
        return -math.sin(yaw), -math.cos(yaw)
    return None


def _hostile_ahead(st: Mapping[str, Any], heading: tuple[float, float] | None) -> tuple[str, float] | None:
    """路线前方 8 格内会主动攻击的怪；身后、隔层与中立怪不算。"""
    hostile = st.get("nearest_hostile")
    if not isinstance(hostile, Mapping):
        return None
    name = bare(hostile.get("name")) or "hostile"
    if name in _NEUTRAL_ROUTE_MOBS:
        return None
    if name in _DAY_NEUTRAL_ROUTE_MOBS and st.get("is_day") is True:
        return None
    pos, mob = st.get("pos"), hostile.get("pos")
    if not (isinstance(pos, Sequence) and len(pos) >= 3 and isinstance(mob, Sequence) and len(mob) >= 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in (*pos[:3], *mob[:3]))):
        dist = hostile.get("dist")
        if type(dist) in (int, float) and math.isfinite(dist) and dist < _ROUTE_HOSTILE_RANGE:
            return name, float(dist)
        return None
    dx, dy, dz = (float(mob[i]) - float(pos[i]) for i in range(3))
    if abs(dy) >= _ROUTE_LAYER_GAP:
        return None
    distance = math.dist((0.0, 0.0), (dx, dz))
    if distance <= 1e-6 or distance >= _ROUTE_HOSTILE_RANGE:
        return None
    if heading is not None and heading[0] * dx + heading[1] * dz <= 0.0:
        return None
    return name, distance


_BLOCKER_LABELS = {
    "airborne": "悬空", "health": "血量不足", "recent_hurt": "刚受伤", "not_ready": "状态未就绪",
    "not_alive": "已阵亡", "safe_mode": "安全模式", "in_water": "涉水", "submerged": "浸没",
    "in_lava": "岩浆", "on_fire": "着火", "in_vehicle": "载具", "food": "食物不足",
    "sealed_state": "封口洞状态", "hostile_clearance": "近敌未清", "hostile": "路线前方近敌",
}


_POINT_BLANK_TRAVEL_HOSTILE = 3.0


def _point_blank_hostile(st: Mapping[str, Any]) -> bool:
    """C-1561：只有贴身敌怪算硬风险；距离未知不当作敌情证据。"""
    hostile = st.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, Mapping) else hostile
    if type(dist) not in (int, float) or not math.isfinite(dist):
        return False
    return dist < _POINT_BLANK_TRAVEL_HOSTILE


def _day_travel_open(state: State, st: Mapping[str, Any]) -> bool:
    """C-1561：白天血量≥12、饱食≥10、无贴身敌怪就出发，不再要求其它安全出行条件。"""
    hp, food = st.get("health"), st.get("food")
    return (st.get("is_day") is True and st.get("ready") is not False and st.get("alive") is not False
            and type(hp) in (int, float) and math.isfinite(hp) and hp >= 12.0
            and type(food) in (int, float) and math.isfinite(food) and food >= 10.0
            and not any(st.get(flag) for flag in
                        ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))
            and not state.in_safe_mode and not state.safety_intent and not state.get_active_escape()
            and not _point_blank_hostile(st))


def landmark_travel_blocker(
    state: State, st: Mapping[str, Any], *, night: bool, ignore_recent_hurt: bool = False,
    dest: Any = None,
) -> str:
    """返回白天/夜间地标出行不满足的那一条，供 card_hit 与挂起文案复用。"""
    from .night_shelter import night_work_safety

    reason = ""
    if st.get("on_ground") is False:
        reason = "airborne"
    elif not night and _point_blank_hostile(st):
        hostile = st.get("nearest_hostile") or {}
        dist = hostile.get("dist") if isinstance(hostile, Mapping) else 0.0
        reason = f"hostile:{bare(hostile.get('name')) or 'hostile'}@{float(dist):.1f}m"
    elif not night and _day_travel_open(state, st):
        card_hit("C-1561", "白天血量≥12、饱食≥10、无贴身敌怪，地标出行直接放行")
        return ""
    else:
        hp = st.get("health", 20.0)
        if type(hp) not in (int, float) or not math.isfinite(hp) or hp <= _MIN_DAY_HP:
            reason = "health"
        else:
            blocker, _ = night_work_safety(
                state, st, clear_dist=_ROUTE_HOSTILE_RANGE, min_hp=10.0 if night else _MIN_DAY_HP,
                ignore_recent_hurt=ignore_recent_hurt,
            )
            if blocker and (night or blocker != "hostile_clearance"):
                reason = blocker
            elif blocker and (ahead := _hostile_ahead(st, _route_heading(st, dest))) is not None:
                reason = f"hostile:{ahead[0]}@{ahead[1]:.1f}m"
    if not reason:
        return ""
    label = _BLOCKER_LABELS.get(reason.split(":", 1)[0], reason)
    card_hit("C-1530", f"地标出行门槛不满足：{label}（{reason}）")
    return reason


def landmark_travel_ready(
    state: State, st: Mapping[str, Any], *, night: bool, ignore_recent_hurt: bool = False,
    dest: Any = None,
) -> bool:
    return not landmark_travel_blocker(state, st, night=night, ignore_recent_hurt=ignore_recent_hurt, dest=dest)


def _landmark_escape_pending(state: State) -> bool:
    # Travel and worksite guards already apply their own hostile clearance and wading rules.
    return bool(state.get_active_escape()) or EmergencyEscape._has_active_hazard(
        state, state.st, include_precautionary=False,
    )


def _check_landmark_interruption(
    ex: Executor, state: State, scope: tuple[str, int, int], epoch: int,
    pause: Callable[[], Replan],
) -> None:
    if state.world_scope() != scope or not state.st.get("alive", True):
        raise Replan("地标分段导航被抢占或世界已变化")
    if ex._preempt_epoch != epoch or _landmark_escape_pending(state):
        raise pause()
    if state.safety_intent:
        card_hit("C-1351", "无实际险情或抢占，地标导航不被残留或非紧急意图拦住")


def _check_landmark_damage(
    before: dict, after: dict, pause: Callable[[], Replan], *, reported_hp=None,
) -> bool:
    hp, previous_hp = after.get("health", 20.0), before.get("health", 20.0)
    if type(hp) in (float, int) and type(reported_hp) in (float, int):
        hp = min(hp, reported_hp)
    if type(hp) in (float, int) and type(previous_hp) in (float, int) and hp < previous_hp:
        if previous_hp - hp >= 4.0 or hp <= _MIN_DAY_HP:
            raise pause()
        card_hit("C-1080", "地标航段小伤后继续走")
        return True
    return False


def _sample_landmark_landing(
    ex: Executor, state: State, st: dict, check_interruption: Callable[[], None],
) -> dict:
    deadline = monotonic() + 0.4
    while st.get("on_ground") is False and deadline - monotonic() > 0.1:
        sleep(0.1)
        check_interruption()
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
        check_interruption()
    if st.get("on_ground") is True:
        card_hit("C-417", "地标出发短时复读确认落地")
    return st


def _check_landmark_travel(
    state: State, st: dict, *, passive_geode: bool, ignore_recent_hurt: bool = False, dest: Point3 | None = None,
) -> None:
    night = is_night_shelter_window(st)
    ready = (buried_work_ready(state, st, min_hp=PASSIVE_GEODE_MIN_HP) if passive_geode
             else landmark_travel_ready(state, st, night=night, ignore_recent_hurt=ignore_recent_hurt, dest=dest))
    if not ready:
        wake_on = "day" if night else "health_or_clear_area"
        card_hit("C-417", f"地标安全出行门槛不满足，挂起至 {wake_on}")
        raise EnvBlocked(
            "地标安全出行条件不足", missing_predicate="safe_landmark_travel",
            searched_volume="地标安全出行门槛", wake_on=wake_on,
        )
    if not passive_geode:
        hp = st.get("health", 20.0)
        if (night and (hp < 14.0 or not hostile_clear(st, 12.0))) or (not night and hp <= 8.0):
            card_hit("C-1080", "按放宽后的血量或敌距门槛允许地标出行")


def _landmark_region(state: State, st: Mapping, label: str) -> tuple[str, tuple[int, ...]]:
    dimension, death_epoch, dimension_epoch = state.world_scope()
    x, _, z = block_cell(feet_pos(st))
    return f"landmark_route:{dimension}:{label}", (death_epoch, dimension_epoch, x // 16, z // 16)


def landmark_route_cooling(state: State, st: Mapping, label: str, memo: WorldResourceMemo) -> bool:
    return bool(st.get("pos")) and memo.is_region_blocked(*_landmark_region(state, st, label))


def _cool_landmark_route(
    state: State, st: dict, cell: Cell, dimension: str, label: str, *, underground_lava: bool = False,
    reason: str = "",
    anchor_cooldown_s: float = _ROUTE_COOLDOWN_S,
) -> LandmarkRouteBlocked:
    memo = memo_for(state)
    memo.mark_unreachable(cell, dimension=dimension, category="landmark",
                          error_code="route_blocked", cooldown_s=anchor_cooldown_s)
    if anchor_cooldown_s > _ROUTE_COOLDOWN_S:
        card_hit("C-1162", f"{label} 干路确认受阻，延长锚点和同簇路线冷却至 {anchor_cooldown_s:g} 秒")
    cooled_neighbors = 0
    for neighbor in _nearby_landmark_anchors(
        state, label.split(","), cell, dimension=dimension, underground_lava=underground_lava,
    ):
        if memo.is_blocked(neighbor, dimension=dimension, category="landmark"):
            continue
        memo.mark_unreachable(neighbor, dimension=dimension, category="landmark",
                              error_code="route_blocked", cooldown_s=anchor_cooldown_s)
        cooled_neighbors += 1
    if cooled_neighbors:
        card_hit("C-1027", f"地标 {label} 路线受阻，追加冷却同簇 {cooled_neighbors} 个锚点")
    key, chunk = _landmark_region(state, st, label)
    memo.record_blocked_region(key, chunk, ttl_s=_ROUTE_COOLDOWN_S)
    card_hit("C-546", f"地标 {label} 路线受阻，冷却失败区块 120 秒")
    return LandmarkRouteBlocked(label, reason=reason)


def walk_to_landmark_anchor(
    ex: Executor, state: State, st: dict, cell: Cell, *, label: str, rng: int = 4, approach: Cell | None = None,
    surface: bool = False, surface_support: frozenset[str] = _LANDMARK_SUPPORT,
    before_leg: Callable[[], None] | None = None, passive_geode: bool = False,
    check_status: Callable[[dict], None] | None = None,
    final_stands: Callable[[Point3], list[Cell]] | None = None,
    follow_surface_grade: bool = False, resume_key: str | None = None,
    buried: BuriedTravel | None = None, cool_on_failure: bool = True,
    cross_gap: Callable[[dict], Generator[dict, None, bool]] | None = None,
    anchor_cooldown_s: float = _ROUTE_COOLDOWN_S,
    stance_ready: Callable[[dict], bool] | None = None,
    max_legs: int | None = None,
) -> Generator[dict, None, None]:
    # Some callers select a stand cell beside the landmark; cooldown still belongs to the anchor.
    pinned_approach = (approach is not None and not surface) or final_stands is not None
    approach = cell if approach is None else approach
    cx, _, cz = block_center(approach)
    anchor_dest = (cx, float(approach[1]), cz)
    dest = anchor_dest
    field_travel = not any(tag in label.lower() for tag in ("shelter", "bunker", "camp"))
    rng = max(0, int(rng))
    scope, epoch = state.world_scope(), ex._preempt_epoch
    saved = pending_landmark_route(state, resume_key, label)
    if saved is not None and saved.anchor != cell:
        saved = None
    resumes = saved.resumes if saved else 0
    next_leg = saved.leg if saved else 0
    attempted = saved.attempted if saved else set()
    stalled_hops = saved.stalled_hops if saved else 0
    failed_final = saved.failed_final if saved else None
    pending = saved.pending if saved else None
    minor_hurt = False
    leg_limit = max_legs if max_legs is not None else (16 if follow_surface_grade else _MAX_LEGS)
    # A second waypoint can still be testing the same trapped departure, not a later leg.
    first_cell = None
    check_departure = field_travel and scope[0] == "overworld" and (buried is None or surface)
    repair_surface = (scope[0] == "overworld" and buried is None and final_stands is None
                      and bool(_SURFACE_REPAIR_LANDMARKS.intersection(label.split(","))))
    repairs_left = 2
    repair_reason = ""

    def cool(status):
        if repair_reason:
            card_hit("C-1184", f"地表地标 {label} 短距修路未通过：{repair_reason}")
        if not cool_on_failure:
            return LandmarkRouteBlocked(label, reason=repair_reason)
        return _cool_landmark_route(
            state, status, cell, scope[0], label, underground_lava=final_stands is not None,
            reason=repair_reason, anchor_cooldown_s=anchor_cooldown_s,
        )

    def pause() -> Replan:
        if resume_key is None:
            return Replan(_SAFETY_PAUSE)
        if saved is None:
            routes = getattr(state, "_landmark_resume", None)
            if routes is None:
                routes = state._landmark_resume = {}
            routes[resume_key] = _LandmarkResume(
                scope, label, cell, resumes, next_leg, attempted, stalled_hops, failed_final, pending,
            )
            card_hit("C-1080", f"保留地标 {label} 第 {next_leg + 1} 航段，交由避险")
        return LandmarkTravelPaused(_SAFETY_PAUSE)

    def check_interruption() -> None:
        _check_landmark_interruption(ex, state, scope, epoch, pause)

    def check_damage(before: dict, after: dict, *, reported_hp=None) -> bool:
        nonlocal minor_hurt
        minor = _check_landmark_damage(before, after, pause, reported_hp=reported_hp)
        minor_hurt |= minor
        return minor

    def guard(status: dict) -> Generator[dict, None, dict]:
        if buried is not None:
            yield from buried.ready(status)
            return state.st
        if not passive_geode and stance_ready is not None and stance_ready(status):
            if status.get("in_water") is True:
                card_hit("C-1285", "未浸没涉水站位按捞鱼安全条件通过地标出行复核")
            return status
        _check_landmark_travel(state, status, passive_geode=passive_geode, ignore_recent_hurt=minor_hurt, dest=cell)
        return status

    def recover_departure(status):
        nonlocal check_departure, repair_reason
        pos = feet_pos(status)
        if (not check_departure or block_cell(pos) != first_cell
                or _horizontal_distance(pos, cell) <= 24):
            return False
        check_departure = False
        if before_leg is not None:
            before_leg()
        moved = yield from recover_surface_departure(ex, state)
        check_interruption()
        if moved:
            repair_reason = ""
            attempted.clear()
        return moved

    def repair(status: dict, guide: Point3) -> Generator[dict, None, dict | None]:
        nonlocal repairs_left, repair_reason
        if (not repair_surface or not repairs_left or leg + 1 >= leg_limit
                or feet_pos(status)[1] - anchor_dest[1] >= _DEEP_VERTICAL_GAP):
            return None
        repairs_left -= 1

        def check() -> dict:
            check_interruption()
            fresh = state.refresh_status(ex.client, max_age_s=0)
            check_interruption()
            if check_damage(status, fresh):
                raise pause()
            _check_landmark_travel(state, fresh, passive_geode=False, ignore_recent_hurt=minor_hurt, dest=guide)
            if check_status is not None:
                check_status(fresh)
            return fresh

        try:
            repaired = yield from repair_surface_leg(ex, state, check(), guide, check=check)
        except Replan as err:
            code, extra = failure(err)
            if (not isinstance(err, SurfaceRepairMiss)
                    and (code not in ("path_not_found", "stalled", "no_support", "place_failed",
                                      "blocked_by_self", "protected_region", "dig_unconfirmed", "out_of_reach")
                         or extra.get("dimension_changed") or extra.get("interrupted_by") or extra.get("cause"))):
                raise
            check()
            repair_reason = str(err)
            return None
        repair_reason = ""
        return repaired

    if saved is not None and _landmark_escape_pending(state):
        raise EnvBlocked(
            "地标行程仍在等避险结束", missing_predicate="safe_landmark_travel",
            searched_volume="地标路线断点", wake_on="health_or_clear_area",
        )
    # At most one attempt spends a resume, and only once the departure guard passes.
    for leg in range(min(next_leg, leg_limit - 1), leg_limit):
        check_interruption()
        if field_travel and st.get("on_ground") is False:
            landed = _sample_landmark_landing(ex, state, st, check_interruption)
            check_interruption()
            if leg:
                check_damage(st, landed)
            st = landed
        # A nearby shelter allows retreat; a segmented trip still needs safe departure.
        if field_travel or leg or surface or _horizontal_distance(feet_pos(st), dest) > _MAX_LEG:
            st = yield from guard(st)
        cur = feet_pos(st)
        if leg == 0:
            first_cell = block_cell(cur)
        elif block_cell(cur) != first_cell:
            check_departure = False
        if surface:
            dest = (cx, cur[1], cz)
        distance = _horizontal_distance(cur, dest)
        progress_start = math.dist(cur, anchor_dest) if follow_surface_grade else distance
        final = distance <= _MAX_LEG
        direct = leg == 0 and final and not surface
        arrival_rng = 0 if surface or final_stands is not None else (2 if failed_final is not None else rng)
        exact = arrival_rng == 0
        deep_final = final and abs(cur[1] - dest[1]) >= _DEEP_VERTICAL_GAP
        if check_status is not None:
            check_status(st)
        resuming = saved is not None
        if resuming:
            state._landmark_resume.pop(resume_key)
            saved = None
            if resumes >= _MAX_RESUMES or next_leg >= leg_limit:
                card_hit("C-1080", f"地标 {label} 续走预算耗尽，冷却锚点")
                raise cool(st)
            resumes += 1
            card_hit("C-1080", f"地标 {label} 从第 {leg + 1} 航段继续（第 {resumes} 次）")
        next_leg = leg
        if pending is not None:
            target, final, arrival_rng, direct, deep_final = pending
            exact = arrival_rng == 0
            reached = (block_cell(cur) == block_cell(target) if exact or not final
                       else math.dist(cur, target) <= arrival_rng or math.dist(block_cell(cur), approach) <= arrival_rng)
            if reached and st.get("on_ground") is not False:
                if final:
                    return
                pending = None
                attempted.clear()
                stalled_hops = 0
                continue
            if resuming and (not final or surface or final_stands is not None):
                # Revalidate just the saved stance, without searching for a new waypoint.
                support = surface_support if follow_surface_grade or final else _LANDMARK_SUPPORT
                target = nav._stand_waypoint(ex, state, scope[0], [block_cell(target)], support=support)
        else:
            if final:
                # Surface travel aims for a dry stand cell, not the buried block.
                if final_stands is not None:
                    target = nav._stand_waypoint(ex, state, scope[0], final_stands(cur), support=surface_support)
                else:
                    target = (_surface_waypoint(ex, state, scope[0], cur, approach, label=label, excluded=failed_final,
                                                surface_support=surface_support,
                                                near_anchor_height=follow_surface_grade,
                                                buried_entry=buried is not None) if surface else dest)
                if target is None and surface and buried is not None:
                    # A cliff or water directly over the anchor may leave a dry rim nearby.
                    x, y, z = approach[0], math.floor(cur[1]), approach[2]
                    radius = _BURIED_ENTRY_RADIUS
                    offsets = sorted(((dx, dz) for dx in range(-radius, radius + 1)
                                      for dz in range(-radius, radius + 1) if dx * dx + dz * dz <= radius * radius),
                                     key=lambda d: d[0] * d[0] + d[1] * d[1])
                    stands = [(x + dx, y + dy, z + dz) for dx, dz in offsets for dy in (0, 1, -1, 2, -2, 3, -3)
                              if (x + dx, y + dy, z + dz) != failed_final and y + dy > approach[1]]
                    target = nav._stand_waypoint(ex, state, scope[0], stands, support=surface_support)
                    if target is not None:
                        card_hit("C-1079", f"{label} 正上方无干地，选附近干燥实底开挖")
            else:
                candidates = _toward_landmark(cur, anchor_dest if follow_surface_grade else dest, distance, attempted)
                support = surface_support if follow_surface_grade else _LANDMARK_SUPPORT
                target = nav._stand_waypoint(ex, state, scope[0], candidates, support=support)
                if target is None and surface and buried is not None:
                    target = _short_surface_waypoint(ex, state, scope[0], cur, dest, attempted, surface_support)
                    if target is not None:
                        card_hit("C-1079", f"{label} 地表远段受阻，沿较短干燥航点接近开挖点")
            if follow_surface_grade and (target is None or (not final and stalled_hops)):
                short = _short_surface_waypoint(ex, state, scope[0], cur, anchor_dest,
                                                attempted | {failed_final}, surface_support)
                if short is not None:
                    card_hit("C-989", "废弃门常规航段受阻，改走已核实的近程干地")
                    target, final = short, False
        pending = None if target is None else (target, final, arrival_rng, direct, deep_final)
        check_interruption()
        if target is None:
            after = state.refresh_status(ex.client, max_age_s=0)
            check_interruption()
            if field_travel and after.get("on_ground") is False:
                after = _sample_landmark_landing(ex, state, after, check_interruption)
                check_interruption()
                if after.get("on_ground") is True:
                    card_hit("C-1138", "无航点退出前短时复读确认落地")
            check_damage(st, after)
            after = yield from guard(after)
            if surface and cross_gap is not None and leg + 1 < leg_limit:
                crossing, cross_gap = cross_gap, None
                crossed = yield from crossing(after)
                after = state.refresh_status(ex.client, max_age_s=0)
                check_interruption()
                check_damage(st, after)
                after = yield from guard(after)
                if crossed:
                    st = after
                    attempted.clear()
                    stalled_hops = 0
                    continue
            if (repaired := (yield from repair(after, dest))) is not None:
                st = repaired
                attempted.clear()
                stalled_hops = 0
                continue
            if repair_reason:
                after = state.st
            if check_status is not None:
                check_status(after)
            if (yield from recover_departure(after)):
                card_hit("C-1139", "无首段航点时先脱离起脚陷坑，再重算地标路线")
                st, stalled_hops, failed_final = state.st, 0, None
                continue
            card_hit("C-518", f"地标 {label} 分段无已观察到的干燥航点，冷却锚点 {cell}")
            if follow_surface_grade:
                raise cool(after) from nav.NoObservedWaypoint("常规走廊与短距偏移均无干燥航点")
            raise cool(after)
        if final and exact and st.get("on_ground") is not False and block_cell(cur) == block_cell(target):
            return
        if leg == 0 and not final:
            card_hit("C-333", f"远距地标 {label} 改走已核实的干燥航点")
        if before_leg is not None:
            before_leg()
        try:
            yield from _landmark_leg(ex, target, rng=arrival_rng if final else 0,
                                     timeout=30.0 if direct else _LEG_TIMEOUT, label=label,
                                     stop_on=("hurt", "death") if check_status is not None or buried is not None else ())
        except GeneratorExit:
            if (resume_key is not None and scope == state.world_scope() and state.st.get("alive", True)
                    and (ex._preempt_epoch != epoch or _landmark_escape_pending(state))):
                pause()
            raise
        except Replan as err:
            code, extra = failure(err)
            cause = extra.get("cause") or extra.get("interrupted_by")
            if code == "dead" or cause == "death" or extra.get("dimension_changed"):
                raise
            check_interruption()
            if code == "interrupted" and cause == "hurt" and check_status is None and not passive_geode:
                after = state.refresh_status(ex.client, max_age_s=0)
                check_interruption()
                if check_damage(st, after, reported_hp=extra.get("health")):
                    st = after
                    continue  # A bounded leg retry, retaining the actual target.
            # For allay delivery preserve the early-watchdog/mine-exit path.
            outpost = label == "pillager_outpost" and not deep_final
            if outpost and extra.get("cause") == "stop":
                raise
            timed_out = code in ("timeout", "read_timeout")
            if (extra.get("target_unloaded") and final_stands is None) or not (
                isinstance(err, nav.NavRouteBlocked) or code in ("stalled", "path_not_found") or timed_out
            ):
                raise
            after = state.refresh_status(ex.client, max_age_s=0)
            check_interruption()
            if field_travel and after.get("on_ground") is False:
                after = _sample_landmark_landing(ex, state, after, check_interruption)
                check_interruption()
                if after.get("on_ground") is True:
                    card_hit("C-1138", "航段超时或受阻后短时复读确认落地")
            check_damage(st, after)
            if check_status is not None:
                check_status(after)
            after = yield from guard(after)
            pending = None
            if code != "path_not_found" or block_cell(feet_pos(after)) != first_cell:
                check_departure = False
            if not timed_out and (repaired := (yield from repair(after, target))) is not None:
                st = repaired
                attempted.clear()
                stalled_hops = 0
                continue
            if repair_reason:
                after = state.st
            if (outpost or final or stalled_hops >= 1) and code == "path_not_found":
                if (yield from recover_departure(after)):
                    card_hit("C-1139", "首段原地寻路失败时先脱困，再重算地标路线")
                    st, stalled_hops, failed_final = state.st, 0, None
                    continue
            if outpost and not cool_on_failure:
                raise cool(after) from err
            if not final:
                attempted.add(block_cell(target))
                stalled_hops += 1
                if stalled_hops < 2 and leg + 1 < leg_limit:
                    card_hit("C-695", f"地标 {label} 中段受阻，排除航点后改走偏移航点")
                    st = after
                    continue
            elif (failed_final is None and arrival_rng < 2 and leg + 1 < leg_limit
                  and not (pinned_approach and exact)):
                # A caller-pinned exact entry cannot be replaced by a nearby stance.
                failed_final = block_cell(target)
                card_hit("C-695", f"地标 {label} 末段受阻，改走干燥邻格或放宽接近范围")
                st = after
                continue
            if deep_final:
                if timed_out:
                    card_hit("C-663", f"地标 {label} 高差末段超时，冷却锚点 {cell}")
                card_hit("C-414", f"地标 {label} 高差末段受阻，冷却锚点 {cell}")
            if not deep_final or failed_final is not None:
                card_hit("C-695", f"地标 {label} 航段受阻，冷却锚点 {cell}")
            raise cool(after) from err
        after = state.refresh_status(ex.client, max_age_s=0)
        if (not final and after.get("on_ground") is not False
                and block_cell(feet_pos(after)) == block_cell(target)):
            # A verified hop is already complete, even if escape later backs away from it.
            pending = None
            next_leg = leg + 1
            attempted.clear()
            stalled_hops = 0
        check_interruption()
        check_damage(st, after)
        pending = None
        if block_cell(feet_pos(after)) != first_cell:
            check_departure = False
        if buried is not None:
            after = yield from guard(after)
        if check_status is not None:
            check_status(after)
        if direct and not deep_final and not exact:
            return
        st = after
        cur = feet_pos(st)
        if exact:
            if final and st.get("on_ground") is not False and block_cell(cur) == block_cell(target):
                return
        elif math.dist(cur, dest) <= arrival_rng or math.dist(block_cell(cur), approach) <= arrival_rng:
            return
        if final:
            if (repaired := (yield from repair(st, target))) is not None:
                st = repaired
                attempted.clear()
                stalled_hops = 0
                continue
            if repair_reason:
                raise cool(state.st)
            if failed_final is not None:
                st = yield from guard(st)
                card_hit("C-695", f"地标 {label} 补试末段仍未到达，冷却锚点 {cell}")
                raise cool(st)
            if surface:
                raise nav.NavRouteBlocked("未到达深埋地标上方的开工站位")
            if deep_final:
                st = yield from guard(st)
                card_hit("C-414", f"地标 {label} 高差末段受阻，冷却锚点 {cell}")
                raise cool(st)
            if final_stands is not None:
                raise cool(st)
            raise nav.NavRouteBlocked("地标末段未到达接近范围")
        progress_end = math.dist(cur, anchor_dest) if follow_surface_grade else _horizontal_distance(cur, dest)
        if progress_start - progress_end < 1.0:
            attempted.add(block_cell(target))
            if len(attempted) >= 2:
                raise nav.NavRouteBlocked("地标分段导航连续两段无进展")
        else:
            attempted.clear()
            stalled_hops = 0
    raise nav.NavRouteBlocked("地标分段导航已耗尽本轮航段预算")


def _recover_surface_entry(
    travel: BuriedTravel, entry: Cell, target: Cell,
) -> Generator[dict, None, Cell | None]:
    ex, state = travel.ex, travel.state
    x, y, z = entry
    step = 3
    neighbors = ((x + dx, y + dy, z + dz)
                 for dx in range(-step, step + 1) for dz in range(-step, step + 1) for dy in (0, -1, 1)
                 if (dx or dz) and dx * dx + dy * dy + dz * dz <= step * step)
    for cell in sorted(neighbors, key=lambda cell: math.dist(entry, cell)):
        if _horizontal_distance(cell, target) > _BURIED_ENTRY_RADIUS:
            continue
        if not dry_footing(ex, cell, travel.solid, allow_cover=True):
            continue
        if travel.check(state.refresh_status(ex.client, force_network=True)) != entry:
            raise travel.blocked("开凿入口换位前已偏离落脚格")
        travel.check_budget()
        dest = list(nav._hop_center(cell))
        card_hit("C-738", f"{travel.kind} 入口复检失败，短步换到干燥实底邻格 {cell}")
        receipt = ex.move_to(pos=dest, rng=0, timeout=6, retries=0, stop_on=("hurt", "death"))
        yield rec("move_to", receipt, pos=dest, landmark=travel.kind, reason="buried_structure_reentry")
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("地下结构入口换位被打断或切换维度")
        if travel.check(state.refresh_status(ex.client, force_network=True)) != cell:
            raise travel.blocked(f"未到达地下结构入口邻格: {cell}")
        travel.require_dry_entry(cell)
        return cell
    return None


def _cave_connection(
    travel: BuriedTravel, current: Cell, target: Cell, path: Sequence[Cell],
) -> tuple[Point3 | None, bool]:
    """Select an observed same-level entry into a recorded path, or a stance by the anchor."""
    ex, state, dim = travel.ex, travel.state, travel.scope[0]
    y = current[1]
    entries = sorted((p for p in path if p[1] == y and _horizontal_distance(current, p) <= _BURIED_ENTRY_RADIUS),
                     key=lambda p: _horizontal_distance(current, p))
    if entries and (dest := nav._stand_waypoint(ex, state, dim, entries, support=travel.solid)) is not None:
        return dest, True
    # A distant stand beside a buried structure does not establish a route through the mine.
    near_anchor_limit = _MAX_LEG if travel.kind in CAVE_LANDMARK_FINGERPRINTS else _BURIED_ENTRY_RADIUS
    if abs(y - target[1]) > 2 or _horizontal_distance(current, target) > near_anchor_limit:
        return None, False
    x, _, z = target
    stands = [(x + dx, y, z + dz) for dx, dz in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
    return nav._stand_waypoint(ex, state, dim, stands, support=travel.solid), False


def trial_mine_tunnel_ready(
    state: State, st: Mapping[str, Any], current: Cell, target: Cell, *, in_mine: bool,
) -> bool:
    """C-1561：已知试炼密室坐标时，从当前矿道直接朝它挖阶梯，不再要求同层接入。"""
    if (not in_mine or st.get("alive") is False or st.get("on_ground") is not True
            or state.safety_intent or state.world_scope()[0] != "overworld"):
        return False
    if target[1] - current[1] > _TRIAL_ANCHOR_RISE or current[1] - target[1] > TRIAL_TUNNEL_MAX_DROP:
        return False
    if _horizontal_distance(current, target) > TRIAL_TUNNEL_MAX_DIST:
        return False
    return any(state.count(pick) for pick in STONE_OR_BETTER_PICKS)


def approach_buried_structure(
    ex: Executor, state: State, st: dict, kind: str, target: Cell, *, excavate: bool,
    force_descent: bool = False, strict_cave_entry: bool = False,
) -> Generator[dict, None, bool | None]:
    """None leaves normal landmark navigation in charge; a bool means the recorded route handled it."""
    dim = _landmark_dimension(state)
    if kind not in FINGERPRINTS or dim != "overworld":
        return None
    current = block_cell(feet_pos(st))
    access = access_route(state, current, kind, target, partial=excavate)
    local_geode_descent = (
        excavate and kind == "amethyst_geode" and target[1] < current[1] < GEODE_UNDERGROUND_Y
        and _horizontal_distance(current, target) <= _GEODE_DESCENT_RADIUS
    )
    shallow = shallow_cave_anchor(kind, st, target)
    covered = covered_landmark_mine(state, st)
    in_mine = covered or is_underground_in_mine(ex, state)
    cave_underground = kind in CAVE_LANDMARK_FINGERPRINTS and in_mine
    can_start_locally = excavate and not (access and current in access[1])
    local_start = can_start_locally and (target[1] <= current[1] or _near_trial_level(kind, current, target)) and (
        (cave_underground and _horizontal_distance(current, target) <= _LOCAL_MINE_RADIUS)
        or underground_start(ex, current, target)
        or (kind == "stronghold" and in_mine and not covered
            and _horizontal_distance(current, target) <= _LOCAL_MINE_RADIUS)
    )
    # C-1533: a camp or sealed mine cuts a sealed tunnel to a recorded trials anchor even past 128 blocks.
    trial_tunnel = (excavate and kind == "trial_chambers" and in_mine
                    and target[1] <= current[1] and trial_tunnel_ready(state, st, target))
    trial_start = trial_tunnel and can_start_locally
    trial_mine_start = (can_start_locally and not local_start and kind == "trial_chambers" and in_mine
                        and (not covered or trial_start)
                        and target[1] <= current[1] + _TRIAL_ANCHOR_RISE
                        and (_horizontal_distance(current, target) <= _LOCAL_MINE_RADIUS or trial_start))
    local_start = local_start or trial_mine_start
    # C-1561: when no local/camp route exists, a known trials coordinate in this mine is enough
    # to cut a stair toward it; no same-level access is required first.
    trial_known = (not local_start and can_start_locally
                   and trial_mine_tunnel_ready(state, st, current, target, in_mine=in_mine))
    if trial_known:
        local_start = True
    buried = is_buried(kind, st, target) and (excavate or not shallow)
    if not (in_mine or local_geode_descent or local_start or access or buried
            or (excavate and force_descent and target[1] < current[1])):
        return None
    strict_cave = strict_cave_entry and kind in ("deep_dark", "lush_caves")
    if strict_cave and (reason := _cave_entry_blocker(state, st, dim)):
        card_hit("C-972", f"{kind} 地下通路门控：{reason}")
        raise blocked_access(kind, reason, route_failed=False, target=target)
    passive_geode = excavate and kind == "amethyst_geode"
    if trial_tunnel:
        card_hit("C-1533", f"试炼密室锚点 {target} 距矿道 {_horizontal_distance(current, target):.0f} 格，"
                            f"改修封闭隧道（本趟 {trial_tunnel_budget_s(current, target):g}s）")
    travel = BuriedTravel(
        ex, state, kind, st, target=target, check_now=False,
        min_hp=CAVE_ENTRY_MIN_HP if strict_cave else (PASSIVE_GEODE_MIN_HP if passive_geode else DEFAULT_BURIED_MIN_HP),
        budget_s=(GEODE_APPROACH_BUDGET_S if passive_geode
                  else (trial_tunnel_budget_s(current, target) if trial_tunnel else None)),
        segment_cells=trial_tunnel_cells(current, target) if trial_tunnel else None,
    )
    if not access and not excavate and not in_mine:
        card_hit("C-415", f"{kind} 未登记入口，后续技能不直走地下坐标")
        raise travel.blocked("地下地标尚未登记可安全通行的入口", route_failed=False)
    shaft = nearby_shaft_route(state, kind, target) if excavate and not access else ()
    path = access[1] if access else shaft
    if local_geode_descent and current not in path:
        # Reuse known stairs we are already on, not a remote entrance above or behind us.
        access, shaft, path = None, (), ()
    complete = access is not None and access[2]
    connection = None
    joins_path = False
    if in_mine and current not in path and not local_geode_descent:
        connection, joins_path = _cave_connection(travel, current, target, path)
        if connection is None:
            if local_start and not complete:
                if trial_known:
                    card_hit("C-1561", f"已知试炼密室 {target}，从当前矿道直接开阶梯，不要求同层接入")
                # Preserve the existing covered descent without retreating to a shaft mouth.
                path = ()
            elif cave_underground:
                card_hit("C-940", f"{kind} 无同层衔接，井下挂起而不走地表路线")
                raise travel.blocked(f"洞穴地标 {kind} 无同层安全通路", route_failed=False)
            else:
                card_hit("C-1300", f"{kind} 锚点 {target} 无同层或矿井接入，井下挂起并冷却")
                raise travel.blocked(f"地下结构 {kind} 无同层或矿井接入，待出井后重试", route_failed=False)
    current = yield from travel.ready(st)
    st = state.st
    if (shaft and connection is None and local_start and current != shaft[-1] and current in shaft
            and _near_trial_level(kind, current, target)):
        shaft = path = ()
        card_hit("C-1301", "试炼密室：从当前矿梯踏格水平开凿，不继续走到井底")
    local_only = connection is not None and not joins_path
    if not (complete or local_only):
        state.refresh_inventory(ex.client)
        if not any(state.count(pick) for pick in STONE_OR_BETTER_PICKS):
            raise travel.blocked("开凿地下结构入口需要石镐或更好的镐", route_failed=False)
    entry = path[0] if path else current
    if connection is None and local_start and path and current not in path:
        # Rejoin an existing access at a nearby tread instead of climbing back to its mouth.
        # A complete route is already the preferred way in, even if the rejoin is farther away.
        rejoin = min((cell for cell in path if cell[1] <= current[1] + 2),
                     key=lambda cell: math.dist(current, cell), default=None) if access else None
        if rejoin is not None and (complete or math.dist(current, rejoin) <= 8):
            entry = rejoin
        elif not complete:
            path = ()
    try:
        joined = False
        if connection is not None:
            dest_cell = block_cell(connection)
            joined = current != dest_cell
            if joined:
                travel.require_dry_entry(current)
                travel.check_budget()
                if cave_underground:
                    card_hit("C-940", f"{kind} 井下接入{'已知阶梯' if joins_path else '锚点附近'}的同层落脚格")
                else:
                    card_hit("C-1300", f"{kind} 井下使用已核验同层落脚格，跳过地表路线")
                result = yield from move_or_fallback(
                    ex, state, connection, purpose="cave_landmark_connection", rng=0, allow_edits=False,
                    max_direct_dy=2, deadline=monotonic() + _LEG_TIMEOUT,
                )
                if not result["ok"]:
                    raise travel.blocked(f"洞穴地标 {kind} 同层衔接受阻", route_failed=False) from result["error"]
                current = yield from travel.ready(state.st)
                if current != dest_cell:
                    raise travel.blocked(f"未确认到达 {kind} 同层落脚格", route_failed=False)
            if local_only:
                travel.clear_backoff()
                return joined
        elif cave_underground and current in shaft and not buried:
            card_hit("C-940", f"{kind} 井下近层地标复用脚下已知通路")
        if path:
            approached = current not in path
            if approached:
                travel.require_dry_entry(entry)
                yield from walk_to_landmark_anchor(
                    ex, state, st, target, label=kind, rng=0, approach=entry,
                    before_leg=travel.check_budget, buried=travel,
                )
            moved = yield from travel.follow(state.st, path)
            if complete:
                travel.clear_backoff()
                return joined or approached or moved
            route = list(path)
            if access:
                card_hit("C-705", f"{kind} 从已保存的地下通路末端续挖")
            elif shaft[-1][1] >= 20 or not 0 <= shaft[-1][1] - target[1] <= 2 or math.dist(shaft[-1], target) > 64:
                card_hit("C-705", f"{kind} 使用放宽深度和水平距离门槛后可复用的矿道")
            else:
                card_hit("C-415", f"{kind} 复用相近同层主矿井")
        elif local_geode_descent:
            travel.require_dry_entry(current)
            route = [current]
            card_hit("C-670", f"晶洞从当前地下干燥站位 {current} 开始斜掘")
        elif local_start:
            travel.require_dry_entry(current)
            route = [current]
            if trial_mine_start or (kind == "trial_chambers" and target[1] > current[1]):
                card_hit("C-1301", "试炼密室：从当前矿道开凿，允许同层或略高的指纹")
            if cave_underground and target[1] == current[1]:
                card_hit("C-1079", f"{kind} 井下无已知衔接，在目标同层开路")
            card_hit("C-705", f"{kind} 从低处有顶板的干燥站位就地开挖")
        elif (excavate and kind in _SIDE_TRIP_DESCENTS and not covered
              and (kind != "trial_chambers" or force_descent)
              and current[1] > target[1] and _horizontal_distance(current, target) <= _NEARBY_DESCENT_RADIUS
              and travel.has_dry_entry(current)):
            route = [current]
            card_hit("C-1184", f"{kind} 从就近干燥站位 {current} 开挖可返程阶梯")
        else:
            card_hit("C-415", f"{kind} 深埋地标改走地表入口")
            try:
                yield from walk_to_landmark_anchor(
                    ex, state, st, target, label=kind, rng=0, surface=True, surface_support=travel.solid,
                    before_leg=travel.check_budget, buried=travel, cool_on_failure=False,
                )
            except (LandmarkRouteBlocked, nav.NavRouteBlocked) as err:
                # When the exact overhead column is unreachable, keep the last dry tread nearby.
                entry = yield from travel.ready(state.refresh_status(ex.client, max_age_s=0))
                if (entry[1] <= target[1] or _horizontal_distance(entry, target) > _BURIED_ENTRY_RADIUS
                        or not travel.has_dry_entry(entry)):
                    raise _cool_landmark_route(state, state.st, target, dim, kind) from err
                card_hit("C-1079", f"{kind} 地表末段不通，从已抵达的干燥近邻 {entry} 下掘")
            else:
                entry = travel.check(state.st)
            if entry[1] <= target[1] or _horizontal_distance(entry, target) > _BURIED_ENTRY_RADIUS:
                raise travel.blocked("未到达地标正上方 8 格")
            if not travel.has_dry_entry(entry):
                neighbor = yield from _recover_surface_entry(travel, entry, target)
                if neighbor is None:
                    raise travel.blocked(f"结构入口净空或承重不安全: {entry}")
                entry = neighbor
            route = [entry]
            if not access and not shaft:
                card_hit("C-1079", f"{kind} 无登记入口或相近矿井，在干燥地表站位 {entry} 开挖阶梯")
        anchor = access[0] if access and path else target
        if kind in CAVE_LANDMARK_FINGERPRINTS:
            card_hit("C-696", f"{kind} 已确认开凿站位，开始{'同层平推' if route[-1][1] <= anchor[1] else '阶梯下掘'}")
        if shallow:
            card_hit("C-972", f"{kind} 浅埋锚点从已核实的安全入口 {route[-1]} 下探")
        yield from travel.excavate(route, anchor, underground=bool(path) or local_start or local_geode_descent)
        travel.clear_backoff()
        return True
    except Replan as err:
        if not is_buried_route_failure(err):
            raise
        if state.world_scope() == travel.scope and ex._preempt_epoch == travel.epoch:
            memo = memo_for(state)
            if access and path and not complete:
                memo.record_landmark(kind, access[0], dimension=dim,
                                     meta={"access_route": None, "access_complete": False})
            memo.mark_unreachable(target, dimension=dim, category="landmark",
                                  error_code="buried_route_blocked", cooldown_s=180.0)
            card_hit("C-674", f"{kind} 地下通路受阻，冷却地标锚点 180 秒")
        if isinstance(err, BuriedRouteBlocked):
            raise
        raise travel.blocked(str(err)) from err


def walk_or_excavate_landmark(
    ex: Executor, state: State, st: dict, cell: Cell, *, label: str, rng: int, approach: Cell | None = None,
    dig_kind: str | None = None, passive_geode: bool = False, resume_key: str | None = None,
    strict_cave_entry: bool = False, check_status: Callable[[dict], None] | None = None,
    anchor_cooldown_s: float = _ROUTE_COOLDOWN_S,
    stance_ready: Callable[[dict], bool] | None = None,
    max_legs: int | None = None,
) -> Generator[dict, None, bool]:
    """Use buried routing in a mine; otherwise try walking before a buried approach."""
    dim, scope, epoch = _landmark_dimension(state), state.world_scope(), ex._preempt_epoch
    kind = dig_kind or label
    if dim == "overworld" and kind in FINGERPRINTS and (
        covered_landmark_mine(state, st) or is_underground_in_mine(ex, state)
    ):
        card_hit("C-1300", f"{kind} 井下地标导航先校验地下接入，不走地表航段")
        return bool((yield from approach_buried_structure(
            ex, state, st, kind, cell, excavate=dig_kind is not None, strict_cave_entry=strict_cave_entry,
        )))
    may_dig = dig_kind in FINGERPRINTS and dim == "overworld" and (
        (pos := feet_pos(st))[1] > cell[1] or _near_trial_level(dig_kind, block_cell(pos), cell)
    )
    try:
        yield from walk_to_landmark_anchor(
            ex, state, st, cell, label=label, rng=rng, approach=approach, passive_geode=passive_geode,
            cool_on_failure=not may_dig, resume_key=resume_key, check_status=check_status,
            anchor_cooldown_s=anchor_cooldown_s, stance_ready=stance_ready, max_legs=max_legs,
        )
    except Replan as err:
        if not may_dig or not (isinstance(err, LandmarkRouteBlocked) or is_buried_route_failure(err)):
            raise
        after = state.refresh_status(ex.client, max_age_s=0)
        pause = lambda: Replan(_SAFETY_PAUSE)
        _check_landmark_interruption(ex, state, scope, epoch, pause)
        _check_landmark_damage(st, after, pause)
        pos = feet_pos(after)
        downhill = pos[1] > cell[1]
        if downhill or _near_trial_level(dig_kind, block_cell(pos), cell):
            if downhill:
                card_hit("C-1079", f"{dig_kind} 直达路线受阻，先尝试开凿阶梯再冷却")
            entered = yield from approach_buried_structure(ex, state, after, dig_kind, cell, excavate=True,
                                                          force_descent=downhill, strict_cave_entry=strict_cave_entry)
            if entered is not None:
                if not downhill:
                    card_hit("C-1301", "试炼密室：直达路线受阻后改用近层地下通路")
                return entered
        raise _cool_landmark_route(state, after, cell, dim, label, anchor_cooldown_s=anchor_cooldown_s) from err
    return True


def goto_known_landmark_or_biome(
    ex: Executor,
    state: State,
    kinds: str | Sequence[str],
    *,
    rng: int = 4,
    min_dist: float = 8.0,
    max_distance: float = math.inf,
    try_alternate_anchors: bool = False,
    allow_excavate: bool = True,
    only_anchor: Cell | None = None,
    resume_key: str | None = None,
    respect_region_cooldown: bool = True,
    strict_cave_entry: bool = False,
    check_status: Callable[[dict], None] | None = None,
    anchor_cooldown_s: float = _ROUTE_COOLDOWN_S,
    stance_ready: Callable[[dict], bool] | None = None,
    max_legs: int | None = None,
) -> Generator[dict, None, bool]:
    """L2 原语：若当前维度台账已记录目标地标或群系锚点，导航至最近锚点并返回 `True`。

    - 严格复用 `sightline.eye_to_block_dist` 排序与测距（AGENTS.md §9.2 #8）；
    - 近于 `min_dist` 的地标不移动，除非近处的洞穴或试炼密室锚点需要下探。
    - 不使用超过 `max_distance` 眼距的锚点（含备选）。
    - 指定 `only_anchor` 时，只尝试该已记录锚点，不改选其他地标。
    - 远距使用已确认可站立的航点，每次移动都先 yield，再复查状态。
    - 有可导航锚点但出行门槛不满足时挂起当前目标，而非回报未找到锚点。
    - 分段无干燥航点或确认受阻时冷却锚点和同簇近邻；允许备选时每簇只试一个锚点，最多尝试三簇。
    - 同区块重试前检查 120 秒冷却；已按锚点独立管理回退的调用方可关闭区域门槛。
    - 本轮全部候选地表通路都在冷却时按时间唤醒；调用者可为锚点指定更长的冷却期。
    - 地下锚点默认可开凿；`allow_excavate=False` 的调用者只使用已经验证的通路。
    - 调用方可提供更贴合任务的 `stance_ready`；它不替代地形、受伤或抢占复核。
    """
    st = state.refresh_status(ex.client, max_age_s=0)
    label_check = _landmark_label(kinds)
    tags = tuple(bare(req).strip().lower() for req in label_check.replace("|", ",").split(","))
    cave_kind = next(("lush_caves" if tag == "axolotl" else tag for tag in tags
                      if tag in CAVE_LANDMARK_FINGERPRINTS or tag == "axolotl"), None) if allow_excavate else None
    if allow_excavate and tags == ("trial_chambers",):
        cave_kind = "trial_chambers"
    memo = memo_for(state)

    def buried_kind_for(dim: str, cell: Cell) -> str | None:
        if dim == "overworld":
            for tag in tags:
                kind = "lush_caves" if allow_excavate and tag == "axolotl" else tag
                if kind in FINGERPRINTS and (
                    cell in _collect_anchor_cells(memo, tag, dimension=dim)
                    or access_route(state, block_cell(feet_pos(st)), kind, cell, partial=allow_excavate) is not None
                ):
                    if tag != kind:
                        card_hit("C-696", "使用美西螈锚点查找繁茂洞穴通路")
                    return kind
        return None

    def check_anchor_cooldown(blocked: LandmarkRouteBlocked | None = None) -> None:
        dim = _landmark_dimension(state)
        has_candidate = False
        for cell in _collect_anchor_cells(memo, kinds, dimension=dim):
            if only_anchor is not None and cell != only_anchor:
                continue
            try:
                if not min_dist < eye_to_block_dist(st, cell) <= max_distance:
                    continue
            except Replan:
                return
            if not memo.is_blocked(cell, dimension=dim, category="landmark", error_code="route_blocked"):
                return
            has_candidate = True
        if has_candidate:
            card_hit("C-1162", f"{label_check} 全部候选干路冷却，挂起改为按时间唤醒")
            raise LandmarkRouteBlocked(
                label_check, reason=blocked.reason if blocked is not None else "", all_anchors_cooling=True,
            ) from (blocked.__cause__ if blocked is not None else None)

    if (saved := pending_landmark_route(state, resume_key, label_check)) is not None:
        if only_anchor is None or only_anchor == saved.anchor:
            dim = _landmark_dimension(state)
            return (yield from walk_or_excavate_landmark(
                ex, state, st, saved.anchor, label=label_check, rng=rng,
                dig_kind=buried_kind_for(dim, saved.anchor) if allow_excavate else None,
                passive_geode=allow_excavate and label_check == "amethyst_geode" and dim == "overworld",
                resume_key=resume_key,
                check_status=check_status,
                strict_cave_entry=strict_cave_entry,
                anchor_cooldown_s=anchor_cooldown_s, stance_ready=stance_ready, max_legs=max_legs,
            ))
    if respect_region_cooldown and landmark_route_cooling(state, st, label_check, memo):
        check_anchor_cooldown()
        card_hit("C-546", f"本区块仍在冷却，跳过 {label_check} 地标重试")
        raise LandmarkRouteBlocked(label_check, cooling=True)
    tried: set[Cell] = set()
    blocked = None
    failed_clusters = 0
    while (anchor := select_landmark_anchor(
        state, st, kinds, min_dist=min_dist, max_distance=max_distance, excluded=tried, only_anchor=only_anchor,
        cave_kind=cave_kind, memo=memo,
    )) is not None:
        if blocked is not None:
            card_hit("C-414", f"绕过受阻地标，改试 {label_check} 备选锚点")
        geode_attempt = allow_excavate and label_check == "amethyst_geode" and anchor[0] == "overworld"
        if geode_attempt:
            scope, epoch = state.world_scope(), ex._preempt_epoch
            hp, hurt_at = st.get("health", 20.0), state.last_hurt_at
        buried_kind = buried_kind_for(*anchor)
        try:
            if buried_kind is not None:
                entered = yield from approach_buried_structure(
                    ex, state, st, buried_kind, anchor[1], excavate=allow_excavate,
                    strict_cave_entry=strict_cave_entry,
                )
                if entered is not None:
                    return entered
            return (yield from walk_or_excavate_landmark(
                ex, state, st, anchor[1], label=label_check, rng=rng,
                dig_kind=buried_kind if allow_excavate else None, passive_geode=geode_attempt,
                resume_key=resume_key,
                strict_cave_entry=strict_cave_entry,
                check_status=check_status,
                anchor_cooldown_s=anchor_cooldown_s, stance_ready=stance_ready, max_legs=max_legs,
            ))
        except LandmarkRouteBlocked as err:
            blocked = err
            st = state.st
            if not try_alternate_anchors:
                break
            failed_clusters += 1
            if failed_clusters >= _MAX_ANCHOR_CLUSTERS:
                card_hit("C-1027", f"地标 {label_check} 已试满 {failed_clusters} 个失败锚点簇，停止备选导航")
                break
            tried.add(anchor[1])
            # Keep the cluster excluded even if its memo cooldown expires mid-trip.
            tried.update(_nearby_landmark_anchors(state, kinds, anchor[1], dimension=anchor[0]))
        except (Replan, GeneratorExit) as err:
            if geode_attempt and scope == state.world_scope():
                code, extra = failure(err)
                interrupted_by = extra.get("interrupted_by") or extra.get("cause")
                after_hp = state.st.get("health", 20.0)
                if (code != "dead" and interrupted_by != "death" and not extra.get("dimension_changed")
                        and (interrupted_by == "hurt" or ex._preempt_epoch != epoch or state.safety_intent
                             or state.last_hurt_at > hurt_at
                             or (type(hp) in (int, float) and type(after_hp) in (int, float) and after_hp < hp))):
                    memo_for(state).mark_unreachable(
                        anchor[1], dimension=anchor[0], category="landmark",
                        error_code="geode_safety_interrupted", cooldown_s=_GEODE_INTERRUPTION_COOLDOWN_S,
                    )
                    card_hit("C-670", f"晶洞导航遇险，冷却当前锚点 {_GEODE_INTERRUPTION_COOLDOWN_S:g} 秒并交回安全层")
                    if isinstance(err, Replan):
                        raise EnvBlocked(
                            "晶洞导航遇险，已冷却当前锚点", missing_predicate="reachable_landmark:amethyst_geode",
                            searched_volume="晶洞导航路线", wake_on="cooldown",
                            retry_after_s=_GEODE_INTERRUPTION_COOLDOWN_S,
                        ) from err
            raise
    check_anchor_cooldown(blocked)
    if blocked is not None:
        raise blocked
    if allow_excavate and (dim := _landmark_dimension(state)) == "overworld":
        kind = next(("lush_caves" if tag == "axolotl" else tag
                     for tag in tags if tag in FINGERPRINTS or tag == "axolotl"), None)
        if kind is not None:
            cells = (only_anchor,) if only_anchor is not None else _collect_anchor_cells(memo, kinds, dimension=dim)
            if cells and all(memo.is_blocked(cell, dimension=dim, category="landmark",
                                             error_code="buried_route_blocked") for cell in cells):
                card_hit("C-803", f"{label_check} 全部锚点地下通路仍在冷却，不尝试地表导航")
                raise blocked_access(kind, f"地标 {label_check} 地下通路锚点冷却中")
    return False


__all__ = ["goto_known_landmark_or_biome"]
