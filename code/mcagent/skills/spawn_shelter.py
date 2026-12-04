"""出生点保护区外缘 Tier 1 圆石防爆避难所与下界门 3×3 圆石碉堡 L3 技能（docs/15）。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import partial
import math
from time import monotonic
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..client import ApiError, Client
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .camp_plan import is_protected_cell, record_protected_cell, state_dim, state_snap
from .field import place_block, scan_blocks, settle_local_status
from .items import AIR, PASSABLE_COVER, bare, is_clear_space, is_safe_solid_floor
from .mining import matches_fluid
from .nav import (
    NavRouteBlocked, NoObservedWaypoint, SegmentedRouteLimit, escape_water_to_dry_shore,
    is_hop_cluster_blocked, move_segmented, overlaps_player_aabb,
)
from .nav_control import available as control_available
from .night_shelter import (
    ShelterExitBlocked, _CAP_BLOCK_ORDER, _box_solid, hostile_clear, is_night_shelter_window, night_work_safety,
)
from .observations import observe_block, refresh_inventory
from .reach_check import DIRECT_SEGMENT_RETRY_RANGE
from .registry import register
from .shelter_repair import (
    APPROACH_RADIUS, BLAST_BLOCKS as _BLAST_BLOCKS, MAX_FAILED_STANDS, MOVE_FAILURES, STOP_ON,
    RepairMoves, ShelterWorkBlocked, approach_radius, can_repair_shell_terrain, check_receipt, clearable_gap,
    confirmed_shell_block, dry_block, dry_grounded as _dry_grounded, floor_is_dry, local_failure, observe_landing,
    observe_shell, pad_support, repair_target, repairable_terrain_cell, route_signature, shell_order, stand_is_dry,
    stand_position,
)
from .shelter_site import (
    Cell,
    DoorDirection,
    ShelterTerrainBlocked,
    _DOOR_DIRECTIONS,
    _NO_SITE,
    _pick_pad_block,
    confirm_shelter_stance,
    evaluate_shelter_site,
    is_clearable_cover,
    level_shelter_footprint,
    select_shelter_site,
    shelter_block_reader,
    shelter_door_directions,
    shelter_door_open,
    shelter_exit_cells,
    shelter_exit_cell_is_dry,
    shelter_passage,
    shelter_stance_cells,
)
from .shelter_terrain import needs_dry_state, point_block_or_empty, section_blocks, shelter_blocks
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, Point3, block_cell, can_see_block, eye_to_block_dist, feet_pos, sight_envelope,
)
from .world_memo import BED_BLOCKS, ShelterWork, memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

_DOORS: tuple[str, ...] = ("oak_door", "spruce_door", "birch_door", "jungle_door", "acacia_door",
                           "dark_oak_door", "mangrove_door", "cherry_door", "bamboo_door", "pale_oak_door")
_BED_SET: frozenset[str] = frozenset(BED_BLOCKS)
_MIN_SHELTER_COBBLE, _MIN_BUNKER_COBBLE = 36, 20
_NORMAL_BUILD_STOCK = 48
_SHELL_SIZE, _PRIORITY_GAPS = 55, 8
_ROOF_STANCE_MISSES = 4
_RETURN_RADIUS, _RETURN_MAX_RISE, _RETURN_HURT_S = 16.0, 3, 15.0
_WORK_PAUSE_S, _ROUTE_RECHECK_S = 60.0, 10.0
_MIN_SHELTER_Y = 55
_UNREACHABLE_MOVES = {"timeout", "read_timeout", "stalled", "path_not_found"}
_LOCAL_CELL_FAILURES = _UNREACHABLE_MOVES | {
    "place_failed", "blocked_by_self", "occupied", "no_support", "use_window_api",
}
_SITE_MOVE_FAILURES = MOVE_FAILURES
_SITE_MOVE_TIMEOUT_S = 12.0
_SITE_RETRY_S = 120.0
_SITE_RETRY_DIST = 6.0
_SITE_SEARCH_ATTEMPTS = 3
_SITE_SEARCH_PAUSE_S = 60.0
_SITE_SEARCH_PAUSE_DIST = 12.0
_SITE_SEARCH_PAUSE_REASON = "此接近区域的避难所地基选址暂挂"
_NIGHT_FALLBACK_PAUSE_S = 600.0  # Covers a full shelter window at normal tick rate.
_NIGHT_FALLBACK_PAUSE_REASON = "本夜已安全挖洞避险，暂缓建造出生点避难所"
_TERRAIN_PAUSE_DIST = 24
_TERRAIN_PAUSE_REASON = "此区域未找到可用避难所地基，暂缓重扫"
_SITE_SEARCH_FAILED = "多个避难所地基不可达或无法试放"
_PROBE_PASSABLE = AIR | PASSABLE_COVER
_NO_COLLECT_COVER = frozenset({
    "leaf_litter", "short_grass", "tall_grass", "short_dry_grass", "tall_dry_grass",
    "fern", "large_fern", "snow",
})


@dataclass(frozen=True)
class _SiteFailure:
    retry_at: float
    center: Cell
    origin: Point3
    window_opened: bool = False


class _ShelterSiteUnreachable(Replan):
    """Failed to approach the site or repeatedly failed to reach its construction cells."""


class _ShelterSiteApproachBlocked(_ShelterSiteUnreachable):
    """The site could not be reached or used for a first trial placement."""


@dataclass(frozen=True)
class _SiteSearchPause:
    scope: tuple
    departure: Point3
    retry_at: float


@dataclass
class _SiteMoves:
    consecutive_failures: int = 0
    window_place_failed: bool = False


def _cell_failure_code(exc: Replan) -> str:
    # 安全抢占优先于 Executor 附带的底层动作错误码。
    if str(exc).startswith("动作被安全层抢占:"):
        return "safety_preempt"
    return failure(exc)[0]


def _shelter_scope(state: "State", st: Mapping[str, Any]) -> tuple:
    return state.world_scope(), st.get("server")


def _site_failure_log(state: "State", scope: tuple) -> list[_SiteFailure]:
    entry = getattr(state, "_shelter_site_failures", None)
    if entry is None or entry[0] != scope:
        entry = state._shelter_site_failures = (scope, [])
    return entry[1]


def _site_search_pause(state: "State", st: Mapping[str, Any]) -> _SiteSearchPause | None:
    pause = getattr(state, "_shelter_site_search_pause", None)
    if pause is None or pause.scope != _shelter_scope(state, st):
        return None
    try:
        x, _, z = feet_pos(st)
    except Replan:
        return pause  # No observed position change.
    sx, _, sz = pause.departure
    return pause if math.hypot(x - sx, z - sz) < _SITE_SEARCH_PAUSE_DIST else None


def _pause_site_search(state: "State", scope: tuple, departure: Point3, failed_sites: list[_SiteFailure]) -> None:
    now = monotonic()
    # An expiring center provides new evidence; wake once rather than waiting out a longer pause.
    expires_at = min(
        (site.retry_at for site in failed_sites
         if site.retry_at > now and math.dist(site.origin, departure) < _SITE_RETRY_DIST),
        default=math.inf,
    )
    state._shelter_site_search_pause = _SiteSearchPause(scope, departure, min(now + _SITE_SEARCH_PAUSE_S, expires_at))


def _night_fallback_paused(state: "State", st: Mapping[str, Any]) -> bool:
    pause = getattr(state, "_shelter_night_fallback_pause", None)
    if pause is None or pause[0] != _shelter_scope(state, st):
        return False
    if monotonic() < pause[1] and is_night_shelter_window(st):
        return True
    state._shelter_night_fallback_pause = None
    return False


def _trial_site_blocked(failed_sites: list[_SiteFailure], excluded: set[Cell]) -> EnvBlocked | None:
    now = monotonic()
    delay = min((site.retry_at - now for site in failed_sites
                 if site.window_opened and site.center in excluded and site.retry_at > now), default=None)
    if delay is None:
        return None
    return EnvBlocked(
        _SITE_SEARCH_FAILED, missing_predicate="shelter_trial_placement",
        searched_volume="出生点外缘环带", wake_on="cooldown", retry_after_s=min(delay, _SITE_SEARCH_PAUSE_S),
    )


def _terrain_scan_paused(state: "State", st: Mapping[str, Any]) -> bool:
    pause = getattr(state, "_shelter_terrain_pause", None)
    if pause is None or monotonic() >= pause.retry_at or pause.scope != _shelter_scope(state, st):
        return False
    try:
        x, _, z = block_cell(st.get("pos"))
    except Replan:
        return True  # No observed horizontal movement.
    sx, _, sz = pause.departure
    if math.hypot(x - sx, z - sz) > _TERRAIN_PAUSE_DIST:
        return False
    if x // 16 != sx // 16 or z // 16 != sz // 16:
        card_hit("C-499", "跨区块但未离开地基扫描失败区，保持选址退避")
    return True


@dataclass
class _WorkPause:
    center: Cell
    scope: tuple
    sides: frozenset[str]
    damage: float
    hp: float
    deadline: float
    recheck_at: float
    route: tuple
    read_route: Any


def _work_side(center, pos):
    x, _, z = block_cell(pos)
    dx, dz = x - center[0], z - center[2]
    if max(abs(dx), abs(dz)) < 3:
        return "inside"
    if abs(dx) > abs(dz):
        return "east" if dx > 0 else "west"
    return "south" if dz > 0 else "north"


def _recent_damage(state):
    return max(state.last_hurt_at, getattr(state, "_spawn_shelter_hurt_at", 0.0))


def shelter_resume_paused(state: "State", *, observe=False) -> bool:
    pause = getattr(state, "_spawn_shelter_pause", None)
    if pause is None:
        return False
    st = state_snap(state)
    now, pos = monotonic(), st.get("pos")
    if (now >= pause.deadline or _shelter_scope(state, st) != pause.scope or st.get("alive") is False
            or _recent_damage(state) > pause.damage or st.get("health", pause.hp) < pause.hp
            or (pos and _work_side(pause.center, pos) not in pause.sides)):
        if observe:
            state._spawn_shelter_pause = None
        return False
    if observe and now >= pause.recheck_at and _dry_grounded(st):
        pause.recheck_at = now + _ROUTE_RECHECK_S
        try:
            route = pause.read_route()
        except ApiError:
            return True
        if any(a is not None and b is not None and a != b for a, b in zip(pause.route, route)):
            state._spawn_shelter_pause = None
            return False
    return True


def _resume_blocked(reason):
    return EnvBlocked(f"避难所续建接近区域已挂起：{reason}", missing_predicate="shelter_resume_route",
                      searched_volume="原蓝图与当前接近通路", wake_on="shelter_resume_ready")


def _suspend_work(state, moves, work, origin, reason):
    st = state.snapshot()
    moves.check(st)
    columns = sorted(moves.watched | moves.failed | set(shelter_passage(work.center, work.direction)))
    read_route = partial(route_signature, moves.ex, columns)
    try:
        route = read_route()
    except ApiError:
        route = (None,) * len(columns)
    moves.check(state.snapshot())
    now = monotonic()
    state._spawn_shelter_pause = _WorkPause(
        work.center, _shelter_scope(state, st),
        frozenset(_work_side(work.center, p) for p in (origin, st.get("pos") or origin)),
        _recent_damage(state), st.get("health", 20), now + _WORK_PAUSE_S, now + _ROUTE_RECHECK_S, route, read_route,
    )
    card_hit("C-245", "原址无安全站位或通路，同侧接近区域挂起 60 秒")
    yield rec("shelter_work_suspended", pos=list(work.center), reason=reason, confirmed=len(work.confirmed))
    raise _resume_blocked(reason)


def _best_work(works, st, materials, *, priority_only=False):
    if not st.get("pos"):
        return None
    here = block_cell(st["pos"])
    candidates = []
    for work in works:
        distance = math.dist(st["pos"], stand_position(work.stand))
        if (is_protected_cell(work.center) or abs(here[1] - work.stand[1]) > _RETURN_MAX_RISE
                or distance > _RETURN_RADIUS):
            continue
        missing = _SHELL_SIZE - len(work.confirmed)
        priority = work.foundation_ready and missing <= _PRIORITY_GAPS
        if (priority_only and not priority) or materials < (missing if priority else _NORMAL_BUILD_STOCK):
            continue
        center = work.center
        remote = here[1] != center[1] or max(abs(here[0] - center[0]), abs(here[2] - center[2])) > APPROACH_RADIUS
        candidates.append((work, remote, distance))
    best = min(candidates, key=lambda row: (not row[0].foundation_ready, -len(row[0].confirmed), row[1], row[2]),
               default=None)
    return (best[0], best[1]) if best else None


def _return_safe(state, st):
    hostile = st.get("nearest_hostile") or {}
    damage = _recent_damage(state)
    return (_dry_grounded(st) and not state.in_safe_mode and not state.has_contact_fire(st)
            and float(hostile.get("dist", math.inf)) >= 12
            and not (damage > 0 and monotonic() - damage < _RETURN_HURT_S))


def near_complete_shelter_ready(state: "State") -> bool:
    st = state_snap(state)
    if state_dim(state) != "overworld" or shelter_resume_paused(state):
        return False
    works = memo_for(state).shelter_works(dimension="overworld", server=st.get("server"))
    best = _best_work(works, st, _blast_block_count(state), priority_only=True)
    return bool(best and (not best[1] or _return_safe(state, st)))


def _work_guard(state, scope, st):
    damage, hp = _recent_damage(state), st.get("health", 20)

    def check(current):
        nonlocal hp
        _check_site_world(state, current, scope)
        if any(current.get(k) for k in ("in_lava", "on_fire", "in_vehicle")) or state.has_contact_fire(current):
            raise Replan("避难所施工遇到危险状态")
        current_hp = current.get("health", hp)
        if current_hp < hp or _recent_damage(state) > damage:
            raise Replan("避难所施工期间受到伤害") from ApiError("interrupted", "hurt", {"cause": "hurt"})
        hp = current_hp

    return check


def _require_dry_settled(ex, state, check):
    st = observe_landing(ex, state, check, settle=True)
    if not st.get("pos") or not _dry_grounded(st):
        raise ShelterWorkBlocked("unsettled")
    return st


def _shelter_block(ex: "Executor", cell: Cell, *, reason: str, force: bool = False) -> dict:
    if (block := section_blocks(ex.client, (cell,), force=force, reason=reason).get(cell)) is not None:
        return block
    return point_block_or_empty(ex, cell, force=force)


def _needs_probe_state(name: str) -> bool:
    return name in _PROBE_PASSABLE and needs_dry_state(name)


def _shelter_reachable(
    ex: "Executor", source: Mapping[str, Any] | Point3, cell: Cell, *, reach: float, reject_waterlogged: bool = False,
) -> bool:
    if eye_to_block_dist(source, cell) > reach:
        return False
    client = ex.client
    cache = read_block = None
    if issubclass(type(client), Client):
        cells = tuple(sight_envelope(source, cell))
        cache = section_blocks(
            client, cells, solid_only=cells,
            needs_state=_needs_probe_state if reject_waterlogged else None, reason="shelter_construction_sightline",
        )
        read_block = partial(point_block_or_empty, ex)
    return can_see_block(
        ex, source, cell, passable=_PROBE_PASSABLE if reject_waterlogged else AIR,
        reject_waterlogged=reject_waterlogged, cache=cache, read_block=read_block,
    )


def _placement_reachable(ex: "Executor", st: Mapping[str, Any], cell: Cell, *, reach: float = STATION_EYE_REACH) -> bool:
    return (
        _dry_grounded(st)
        and not overlaps_player_aabb(feet_pos(st), cell)
        and _shelter_reachable(ex, st, cell, reach=reach, reject_waterlogged=True)
    )


def _check_site_world(state: "State", st: Mapping[str, Any], scope: tuple) -> None:
    if st.get("ready") is False or st.get("alive") is False or _shelter_scope(state, st) != scope:
        raise Replan("接近避难所期间世界或角色状态已变化")


def _approach_site(ex: "Executor", state: "State", st: dict, scope: tuple, center: Cell, stand: Cell):
    origin = feet_pos(st)
    x, y, z = stand
    dest = [x + 0.5, y, z + 0.5]
    if st.get("in_lava") or st.get("in_vehicle"):
        raise Replan("当前状态无法安全接近避难所地基")
    try:
        receipt = ex.move_to(pos=dest, rng=0, timeout=_SITE_MOVE_TIMEOUT_S, retries=0, stop_on=("hurt", "death"))
    except Replan as exc:
        code = _cell_failure_code(exc)
        if code not in _SITE_MOVE_FAILURES or failure(exc)[1].get("dimension_changed"):
            raise
        after = state.refresh_status(ex.client, max_age_s=0)
        _check_site_world(state, after, scope)
    else:
        yield rec("move_to", receipt, pos=dest, reason="shelter_site_approach")
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            raise Replan("接近避难所地基时移动被打断或切换维度")
        after = settle_local_status(ex, state)
        _check_site_world(state, after, scope)
        if _dry_grounded(after) and block_cell(after.get("pos")) == stand and confirm_shelter_stance(ex, stand):
            return after
        code = "no_safe_landing"
    _site_failure_log(state, scope).append(_SiteFailure(monotonic() + _SITE_RETRY_S, center, origin))
    yield rec("shelter_approach_blocked", pos=dest, center=list(center), error_code=code)
    raise _ShelterSiteApproachBlocked("未能到达已观察到的避难所施工站位")


def _blast_block_count(state: "State") -> int:
    return sum(state.count(b) for b in _BLAST_BLOCKS)


def _pick_blast_block(ex: "Executor", state: "State") -> Optional[str]:
    if state.inventory_dirty:
        state.refresh_inventory(ex.client)
    return next((b for b in _BLAST_BLOCKS if state.count(b) >= 1), None)


def _site_is_valid(ex: "Executor", cx: int, cy: int, cz: int, *, radius: int = 2) -> bool:
    return evaluate_shelter_site(ex, cx, cy, cz, radius=radius) is not None


def _shift_placement_stance(ex: "Executor", state: "State", st: dict, cell: Cell, reach: float, *, check=None):
    origin = feet_pos(st)
    overlapping = overlaps_player_aabb(origin, cell)
    if overlapping:
        card_hit("C-248", "当前碰撞箱与待放格重叠，改查安全施工邻位")
    x, y, z = block_cell(origin)
    # Centering the current column can clear an edge overlap. Also allow one
    # cardinal step up or down, e.g. out of a shallow foundation hole.
    points = [(x + 0.5, y, z + 0.5)]
    points.extend(
        (x + dx + 0.5, y + dy, z + dz + 0.5)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)) for dy in (0, 1, -1)
    )
    if not overlapping:
        # A wall already laid or a recessed pad can need a different sightline.
        points.extend(
            (x + dx + 0.5, y, z + dz + 0.5)
            for dx in range(-2, 3) for dz in range(-2, 3) if abs(dx) + abs(dz) > 1
        )
    points.sort(key=partial(math.dist, origin))
    candidates = [
        point for point in points
        if point != origin and not overlaps_player_aabb(point, cell) and eye_to_block_dist(point, cell) <= reach
    ]
    read = shelter_block_reader(
        ex, (at for point in candidates for at in shelter_stance_cells(block_cell(point))),
        force=True, reason="shelter_placement_stances",
    )
    for point in candidates:
        if (stand_is_dry(read, block_cell(point))
                and _shelter_reachable(ex, point, cell, reach=reach, reject_waterlogged=True)):
            break
    else:
        yield rec("shelter_approach_blocked", pos=list(cell), error_code="no_safe_stance")
        return False

    scope = _shelter_scope(state, st)
    dest = list(point)
    try:
        result = ex.move_to(pos=dest, rng=0, timeout=2.0, retries=0, stop_on=("hurt", "death"))
    except Replan as exc:
        if not local_failure(exc, _SITE_MOVE_FAILURES):
            raise
        yield rec("shelter_approach_blocked", pos=dest, error_code=_cell_failure_code(exc))
        if check is None:
            _check_site_world(state, state.refresh_status(ex.client, max_age_s=0), scope)
            return False
    else:
        yield rec("move_to", result, pos=dest, target=list(cell), reason="shelter_placement_stance")
        check_receipt(result)
    after = (_require_dry_settled(ex, state, check) if check else state.refresh_status(ex.client, max_age_s=0))
    _check_site_world(state, after, scope)
    stand = block_cell(point)
    return (_placement_reachable(ex, after, cell, reach=reach)
            and block_cell(after.get("pos")) == stand
            and _exit_cell_is_dry(ex, stand, reason="shelter_placement_landing"))


def _approach_cell(
    ex: "Executor",
    state: "State",
    cell: tuple[int, int, int],
    *,
    reach: float = STATION_EYE_REACH,
    avoid_overlap: bool = False,
    moves: Optional[_SiteMoves] = None,
    check=None,
):
    st = (_require_dry_settled(ex, state, check) if check else state.refresh_status(ex.client, max_age_s=0))
    if st.get("in_water") or st.get("submerged"):
        if not (yield from escape_water_to_dry_shore(ex, state)):
            return False
        st = state.refresh_status(ex.client, max_age_s=0)
    if avoid_overlap or check:
        if _placement_reachable(ex, st, cell, reach=reach):
            return True
        if not _dry_grounded(st):
            return False
        if eye_to_block_dist(st, cell) <= reach + 2.0 or overlaps_player_aabb(feet_pos(st), cell):
            return (yield from _shift_placement_stance(ex, state, st, cell, reach, check=check))
    elif eye_to_block_dist(st, cell) <= reach:
        return True
    dest: list[float] = [float(cell[0]), float(cell[1]), float(cell[2])]
    if avoid_overlap:
        cur = st.get("pos") or state.pos
        dx, dz = float(cur[0]) - (cell[0] + 0.5), float(cur[2]) - (cell[2] + 0.5)
        horiz = math.hypot(dx, dz)
        if horiz >= 0.5:
            step = min(1.5, horiz)
            dest = [round(cell[0] + 0.5 + dx / horiz * step, 2), float(cur[1]), round(cell[2] + 0.5 + dz / horiz * step, 2)]
        else:
            dest = [cell[0] + 1.5, float(cell[1] + 1), cell[2] + 0.5]
    try:
        yield from move_segmented(ex, state, dest, rng=2, shore_on_wet=check is None)
    except NavRouteBlocked as exc:
        yield rec("shelter_approach_blocked", pos=dest, error_code=failure(exc)[0])
        if check:
            st = _require_dry_settled(ex, state, check)
            if (_placement_reachable(ex, st, cell, reach=reach)
                    and _exit_cell_is_dry(ex, block_cell(st["pos"]), reason="shelter_placement_landing")):
                if moves is not None:
                    moves.consecutive_failures = 0
                return True
        if moves is not None:
            moves.consecutive_failures += 1
            if moves.consecutive_failures >= 3:
                raise _ShelterSiteUnreachable("连续三次无法到达避难所施工点") from exc
        return False
    if avoid_overlap or check:
        st = (_require_dry_settled(ex, state, check) if check else state.refresh_status(ex.client, max_age_s=0))
        if not _placement_reachable(ex, st, cell, reach=reach):
            if _dry_grounded(st):
                return (yield from _shift_placement_stance(ex, state, st, cell, reach, check=check))
            return False
    if moves is not None:
        moves.consecutive_failures = 0
    return True


def _clear_if_needed(
    ex: "Executor", state: "State", cell: tuple[int, int, int], *,
    skip_names: frozenset[str] = frozenset(), moves: Optional[_SiteMoves] = None,
    in_place: bool = False, check=None, cover_only: bool = False,
):
    before = _shelter_block(ex, cell, reason="shelter_clear_target", force=check is not None)
    if cover_only and not repairable_terrain_cell(cell, before):
        return False
    bname = bare(before.get("name"))
    if not bname or bname in AIR or bname in skip_names:
        return True
    if bname in ("bedrock", "obsidian", "nether_portal", "water", "lava", "flowing_water", "flowing_lava"):
        return False
    if not in_place and not (yield from _approach_cell(ex, state, cell, reach=DIG_EYE_REACH, moves=moves, check=check)):
        return False
    # 削平得到的泥土等仍供垫基；施工净空中的覆盖物不主动拾取。
    collect = bname not in _NO_COLLECT_COVER and not bname.endswith("_leaves")
    if check or not collect:
        if check:
            st = _require_dry_settled(ex, state, check)
        # Dig eligibility is an action guard, not the registry's static metadata.
        current = observe_block(ex, cell, force=True)
        current_name = bare(current.get("name"))
        if current_name in AIR or current_name in skip_names:
            return True
        if current_name != bname or current.get("diggable") is False:
            return False
        if check and (is_protected_cell(cell) or not dry_block(current)
                      or not _shelter_reachable(ex, st, cell, reach=DIG_EYE_REACH, reject_waterlogged=True)):
            return False
    tool = None
    if bname == "snow":
        card_hit("C-1058", "施工清除薄雪不拾取，回执标明无需掉落")
        if not any(bare(stack.get("name")).endswith("_shovel") for stack in state.inventory.get("items") or ()):
            # §4.2: hand 保留当前主手，无铲时不自动切换到斧或镐。
            tool = "hand"
            card_hit("C-1058", "无铲清雪，保留主手而不自动换工具")
    elif not collect:
        card_hit("C-276", "施工清除落叶、树叶或草，不主动拾取")
    target = list(cell)
    try:
        receipt = ex.dig(target, collect=collect, tool=tool, stop_on=("hurt", "death"))
    except Replan as exc:
        code = _cell_failure_code(exc)
        if not local_failure(exc, _LOCAL_CELL_FAILURES | {"dig_unconfirmed"}):
            raise
        if code == "dig_unconfirmed":
            card_hit("C-1058", "施工挖掘未确认，仅跳过该格并保留地基验收")
        yield rec("dig", pos=target, error_code=code)
        return False
    yield rec("dig", receipt, pos=target, collect=collect)
    check_receipt(receipt)
    if check:
        check(state.snapshot())
    return collect or bare(_shelter_block(ex, cell, force=True, reason="shelter_dig_result").get("name")) in AIR


def _place_structural(
    ex: "Executor", state: "State", cell: tuple[int, int, int], item: str, *,
    memo: Any, dim: str, moves: Optional[_SiteMoves] = None,
    probe: bool = False, check=None, confirm=None,
):
    if probe:
        st = (_require_dry_settled(ex, state, check) if check else state.refresh_status(ex.client, max_age_s=0))
        px, py, pz = block_cell(st.get("pos"))
        if cell[0] == px and cell[2] == pz and abs(cell[1] - py) <= 1:
            return False
        if not _placement_reachable(ex, st, cell):
            return False
    before = _shelter_block(ex, cell, reason="shelter_place_target", force=check is not None)
    cur_name = bare(before.get("name"))
    if cur_name == bare(item) or (item != "chest" and cur_name in _BLAST_BLOCKS):
        if probe:
            return False
        if confirm and not confirmed_shell_block(before):
            return False
        if confirm:
            confirm(cell, before)
        return True
    if probe and not clearable_gap(before):
        return False
    if cur_name and cur_name not in AIR:
        if is_clearable_cover(cur_name):
            if not (yield from _clear_if_needed(ex, state, cell, moves=moves, in_place=probe, check=check)):
                return False
        else:
            return False
    if state.count(item) < 1:
        return False
    if not probe and not (yield from _approach_cell(ex, state, cell, avoid_overlap=True, moves=moves, check=check)):
        return False
    if probe and cur_name not in AIR and not _placement_reachable(ex, state.refresh_status(ex.client, max_age_s=0), cell):
        return False

    def guard(st):
        check(st)
        if not _dry_grounded(st):
            st = _require_dry_settled(ex, state, check)
        if not _placement_reachable(ex, st, cell):
            code = "blocked_by_self" if overlaps_player_aabb(feet_pos(st), cell) else "out_of_reach"
            raise Replan(f"避难所放置 {cell} 前站位已变化") from ApiError(code)

    try:
        def placed_chest(pos, _block):
            memo.record_chest(pos, dimension=dim, role="camp", items={}, placed=True,
                              stand=block_cell(state.pos), underground=False)

        observed = yield from place_block(ex, state, item, cell, check_status=guard if check else None,
                                          on_confirmed=placed_chest if item == "chest" else confirm)
        return confirm is None or confirmed_shell_block(observed)
    except Replan as exc:
        code = _cell_failure_code(exc)
        if code == "protected_region":
            record_protected_cell(cell, memo, dim)
            raise
        if not local_failure(exc, _LOCAL_CELL_FAILURES | {"out_of_reach"}):
            raise
        if code == "blocked_by_self":
            card_hit("C-248", "放置阶段再次重叠，保留已放块，仅记当前施工格失败")
        elif code == "use_window_api":
            if moves is not None:
                moves.window_place_failed = True
            card_hit("C-1056", "施工格放置误开界面，交回建造流程跳过该格")
            if check is not None:
                return False  # Guarded place_block already yielded the failed action.
        yield rec("place", item=item, pos=list(cell), error_code=code)
        return False


def shelter_blueprint(cx: int, cy: int, cz: int, *, direction: DoorDirection = (0, 1)) -> dict[str, Any]:
    """5×5 shelter with the entrance and facilities rotated together."""
    fx, fz = direction

    def rotate(dx: int, dy: int, dz: int) -> Cell:
        return cx + dx * fz + dz * fx, cy + dy, cz - dx * fx + dz * fz

    door_cells = (rotate(0, 0, 2), rotate(0, 1, 2))
    wall_cells = [(cx + dx, cy + dy, cz + dz) for dy in (0, 1) for dx in range(-2, 3) for dz in range(-2, 3)
                  if max(abs(dx), abs(dz)) == 2 and (cx + dx, cy + dy, cz + dz) not in door_cells]
    roof_cells = [(cx + dx, cy + 2, cz + dz) for dx in range(-2, 3) for dz in range(-2, 3)]
    # 箱子坐标独立非相邻（kit 与 vault 隔 1 格防合大箱，bulk 在对角），上方 cy+1 严格保持 AIR
    chests = {"kit": rotate(-1, 0, -1), "vault": rotate(1, 0, -1), "bulk": rotate(1, 0, 1)}
    return {
        "center": (cx, cy, cz), "wall_cells": wall_cells, "roof_cells": roof_cells, "door_cells": door_cells,
        "chests": chests, "chest_headroom": [(x, y + 1, z) for x, y, z in chests.values()],
        "furnace": rotate(-1, 0, 0), "crafting_table": rotate(-1, 0, 1),
        "torch": rotate(0, 1, -1), "bed": rotate(1, 0, 0), "mine_entry": rotate(0, -1, -1),
    }


def _place_shelter_facilities(
    ex: "Executor", state: "State", bp: Mapping[str, Any], dim: str, memo: Any, *, clear, place,
):
    placed_stations: dict[str, list[int]] = {}
    placed_chests: dict[str, list[int]] = {}
    camp = memo.get_camp(dimension=dim) or {}
    existing_chests = dict(camp.get("chests") or {})
    if camp.get("chest") and "kit" not in existing_chests:
        existing_chests["kit"] = list(camp["chest"])

    # 1. 清理箱顶净空（cy+1 必须为 AIR 防无法开箱）
    for head_cell in bp["chest_headroom"]:
        yield from clear(ex, state, head_cell)

    # 2. 按需放置独立单箱（kit -> vault -> bulk）
    for role in ("kit", "vault", "bulk"):
        if role in existing_chests:
            placed_chests[role] = list(existing_chests[role])
            continue
        refresh_inventory(ex, state)
        if state.count("chest") < 1:
            break
        pos = bp["chests"][role]
        yield from clear(ex, state, pos, skip_names=frozenset({"chest"}))
        if (yield from place(ex, state, pos, "chest", memo=memo, dim=dim)):
            placed_chests[role] = list(pos)
            memo.record_station("chest", pos, dimension=dim)

    # 3. 室内工作台 / 熔炉 / 火把 / 床
    for kind in ("crafting_table", "furnace"):
        if camp.get(kind):
            placed_stations[kind] = list(camp[kind])
            continue
        refresh_inventory(ex, state)
        if state.count(kind) >= 1:
            pos = bp[kind]
            yield from clear(ex, state, pos, skip_names=frozenset({kind}))
            if (yield from place(ex, state, pos, kind, memo=memo, dim=dim)):
                placed_stations[kind] = list(pos)
                memo.record_station(kind, pos, dimension=dim)

    refresh_inventory(ex, state)
    if state.count("torch") >= 1:
        tpos = bp["torch"]
        if bare(_shelter_block(ex, tpos, reason="shelter_torch_space").get("name")) in AIR:
            yield from place(ex, state, tpos, "torch", memo=memo, dim=dim)

    if not camp.get("bed"):
        bed_item = next((b for b in BED_BLOCKS if state.count(b) >= 1), None)
        if bed_item is not None:
            bpos = bp["bed"]
            yield from clear(ex, state, bpos, skip_names=_BED_SET)
            if (yield from place(ex, state, bpos, bed_item, memo=memo, dim=dim)):
                placed_stations["bed"] = list(bpos)
                memo.record_station("bed", bpos, dimension=dim)

    return placed_chests, placed_stations


def _exit_position(ex: "Executor", state: "State", check) -> Sequence[float]:
    return _require_dry_settled(ex, state, check)["pos"]


def _exit_cell_is_dry(ex: "Executor", cell: Cell, *, reason: str) -> bool:
    read = shelter_block_reader(ex, shelter_stance_cells(cell), force=True, reason=reason)
    return shelter_exit_cell_is_dry(read, cell)


def _walk_exit_cell(ex: "Executor", state: "State", cell: Cell, *, check):
    if not _exit_cell_is_dry(ex, cell, reason="shelter_exit_walk_stance"):
        raise ShelterWorkBlocked(f"避难所通道格 {cell} 没有干燥净空或实底")
    x, y, z = cell
    target = [x + 0.5, y, z + 0.5]
    before = _exit_position(ex, state, check)
    if math.dist(before, target) > 0.15:
        result = ex.move_to(pos=target, rng=0, timeout=6, retries=0, stop_on=STOP_ON)
        yield rec("move_to", result, pos=target, reason="shelter_exit_walk")
        check_receipt(result)
        if math.dist(_exit_position(ex, state, check), target) > 0.18:
            raise ShelterWorkBlocked(f"避难所通道未实际走到 {cell}")


def _switch_shelter_door(
    ex: "Executor", state: "State", threshold: Cell, stance: Cell, door: str, *, opened: bool, check,
):
    pos = _exit_position(ex, state, check)
    x, y, z = threshold
    upper = (x, y + 1, z)
    if block_cell(pos) != stance or not _shelter_reachable(ex, state_snap(state), upper, reach=STATION_EYE_REACH):
        raise ShelterWorkBlocked(f"无法从站位 {stance} 操作避难所门 {threshold}")

    # §3.4, not the section palette, reports whether the installed halves are open.
    read = partial(observe_block, ex, force=True)
    current = shelter_door_open(read, threshold, door)
    if current is opened:
        return
    if current is None:
        raise ShelterWorkBlocked(f"避难所门 {threshold} 两半状态未确认")
    result = ex.interact(pos=list(upper), stop_on=STOP_ON)
    yield rec("interact", result, pos=list(threshold), stance=list(stance), reason="shelter_door", opened=opened)
    check_receipt(result)
    if shelter_door_open(read, threshold, door) is not opened:
        raise ShelterWorkBlocked(f"避难所门 {threshold} 未{'打开' if opened else '关上'}")


def _cross_open_door(ex: "Executor", state: "State", passage: tuple[Cell, Cell, Cell], door: str, *, check):
    start, threshold, end = passage
    pos = _exit_position(ex, state, check)
    if block_cell(pos) not in (start, threshold):
        raise ShelterWorkBlocked(f"避难所门 {threshold} 缺少起始站位 {start}")
    cells = tuple(at for cell in passage for at in shelter_stance_cells(cell))
    target = [end[0] + 0.5, end[1], end[2] + 0.5]
    before = list(pos)
    # An open door still has a full-height collision shape. Use bounded, sneaking
    # control across the inspected straight passage rather than targeting it with A*.
    for _ in range(8):
        check(state.snapshot())
        read = shelter_block_reader(ex, cells, force=True, reason="shelter_door_passage")
        if not _safe_passage(read, passage, door, opened=True):
            raise ShelterWorkBlocked(f"避难所门 {threshold} 通道状态变化")
        dx, dz = target[0] - pos[0], target[2] - pos[2]
        distance = math.hypot(dx, dz)
        result = ex.control(forward=True, sneak=True, yaw=math.atan2(-dx, -dz),
                            ms=min(350, max(80, int(distance * 700))))
        yield rec("control", result, pos=target, door=list(threshold), reason="shelter_exit_walk")
        check_receipt(result)
        after = _exit_position(ex, state, check)
        if math.dist(after, target) <= 0.18:
            yield rec("shelter_exit_verified", door=list(threshold), start=before, end=list(after))
            return
        if block_cell(after) not in passage or math.dist(after, target) >= math.dist(pos, target) - 0.03:
            break
        pos = after
    raise ShelterWorkBlocked(f"未实际通过避难所门 {threshold} 到达 {end}")


def _safe_passage(read, passage, door="", *, opened=None):
    inner, threshold, outer = passage
    if not stand_is_dry(read, inner) or not stand_is_dry(read, outer):
        return False
    if not door:
        return stand_is_dry(read, threshold)
    x, y, z = threshold
    actual = shelter_door_open(read, threshold, door)
    return floor_is_dry(read((x, y - 1, z))) and actual is not None and (opened is None or actual is opened)


def _repair_enter(moves, st, passage, door, *, witness=False):
    inner, threshold, outer = passage
    ex, state, check = moves.ex, moves.state, moves.check
    if not witness and block_cell(st["pos"]) == inner:
        return st
    while len(moves.failed) < MAX_FAILED_STANDS:
        routes = moves.routes(block_cell(st["pos"]))
        if not witness and inner in routes:
            if (after := (yield from moves.walk(st, routes[inner]))) is not None:
                return after
        elif outer in routes:
            after = yield from moves.walk(st, routes[outer])
            if after is not None:
                if door:
                    yield from _switch_shelter_door(ex, state, threshold, outer, door, opened=True, check=check)
                    yield from _cross_open_door(ex, state, passage[::-1], door, check=check)
                    return (yield from moves.ground())
                if (after := (yield from moves.walk(after, (threshold, inner)))) is not None:
                    return after
                break
        elif witness and inner in routes and door:
            if (yield from moves.walk(st, routes[inner])) is not None:
                yield from _switch_shelter_door(ex, state, threshold, inner, door, opened=True, check=check)
                yield from _cross_open_door(ex, state, passage, door, check=check)
                yield from _cross_open_door(ex, state, passage[::-1], door, check=check)
                return (yield from moves.ground())
        else:
            break
        st = yield from moves.ground()
    raise ShelterWorkBlocked("entry_unreachable")


def _roof_stance(moves, st, passage, door, cell):
    center = moves.bp["center"]
    here = block_cell(st["pos"])
    outside = approach_radius(center, here) > 2
    rim = approach_radius(center, cell) == 2
    current = repair_target(moves.ex, st, cell)
    if outside == rim and current is not None:
        return st, current

    routes = moves.routes(here)
    for side in (rim, not rim):
        if side == outside and current is not None:
            return st, current
        path = moves.repair_path(routes, cell, outside=side)
        if path is not None:
            st = yield from moves.walk(st, path)
        elif side != outside and door:
            # A real open door still has collision. Plan on each side separately,
            # then cross only via the checked straight passage.
            start, threshold, end = passage[::-1] if outside else passage
            if start not in routes or not _safe_passage(moves.read, passage, door):
                continue
            path = (() if repair_target(moves.ex, stand_position(end), cell) is not None else
                    moves.repair_path(moves.routes(end), cell, outside=side))
            if path is None:
                continue
            if (yield from moves.walk(st, routes[start])) is None:
                return None
            yield from _switch_shelter_door(moves.ex, moves.state, threshold, start, door, opened=True,
                                            check=moves.check)
            yield from _cross_open_door(moves.ex, moves.state, (start, threshold, end), door, check=moves.check)
            st = yield from moves.ground()
            st = yield from moves.walk(st, path)
        else:
            continue
        if st is not None and (target := repair_target(moves.ex, st, cell)) is not None:
            return st, target
        return None
    return None


def _place_shelter_roof(moves, passage, door, work, cells, place):
    last_pos = None
    misses = 0
    for cell in cells:
        if cell in work.confirmed:
            continue
        st = yield from moves.ground()
        item = _pick_blast_block(moves.ex, moves.state)
        if item is None:
            break
        failures = len(moves.failed)
        stance = yield from _roof_stance(moves, st, passage, door, cell)
        while stance is None and failures < len(moves.failed) < MAX_FAILED_STANDS:
            # A failed edge is no longer in the dry route graph. Try its
            # alternate from the actual landing before skipping this target.
            failures = len(moves.failed)
            after = yield from moves.ground()
            stance = yield from _roof_stance(moves, after, passage, door, cell)
        if stance is not None:
            misses = 0
            st, target = stance
            if (approach_radius(work.center, cell) == 2
                    and approach_radius(work.center, block_cell(st["pos"])) > 2):
                card_hit("C-1270", "从已核验干燥外侧站位施工屋顶外圈")
            yield from place(st, cell, target, item)
            continue
        pos = feet_pos((yield from moves.ground()))
        misses = misses + 1 if pos == last_pos == feet_pos(st) else 1
        last_pos = pos
        yield rec("shelter_approach_blocked", pos=list(cell), error_code="no_safe_stance")
        if misses >= _ROOF_STANCE_MISSES:
            card_hit("C-1270", "同位连续四格屋顶无安全站位，保留施工进度并挂起")
            raise ShelterWorkBlocked("roof_no_safe_stance")


def _terrain_repair_stance(moves, passage, door, cell):
    """Try the current side first; use the witnessed doorway if the wall hides the repair."""
    for side in range(2):
        st = yield from moves.ground()
        if repair_target(moves.ex, st, cell) is not None:
            return True
        path = moves.repair_path(moves.routes(block_cell(st["pos"])), cell)
        if path is not None and (st := (yield from moves.walk(st, path))) is not None:
            if repair_target(moves.ex, st, cell) is not None:
                return True
        if side or not _safe_passage(moves.read, passage, door):
            break
        # Only enter if the passage is still usable; never breach the completed wall.
        st = yield from moves.ground()
        stand = block_cell(st["pos"])
        if approach_radius(moves.bp["center"], stand) < 2 or stand == passage[1]:
            break
        yield from _repair_enter(moves, st, passage, door)
    return False


def _repair_shell_terrain(moves, passage, door, inspection, clear):
    ex, state, read = moves.ex, moves.state, moves.read
    for cell in (*inspection.floor, *inspection.airspace):
        pad = cell in inspection.floor
        support = pad_support(cell) if pad else None
        if pad and not floor_is_dry(read(support)):
            break
        current = read(cell)
        if (pad and floor_is_dry(current)) or (not pad and bare(current.get("name")) in AIR):
            continue
        if not repairable_terrain_cell(cell, current):
            break
        if pad:
            if state.inventory_dirty:
                refresh_inventory(ex, state)
            item = _pick_pad_block(state)
            if item is None:
                break
        if not (yield from _terrain_repair_stance(moves, passage, door, cell)):
            continue
        if pad and not floor_is_dry(read(support)):
            break
        current = read(cell)
        if not repairable_terrain_cell(cell, current):
            break
        if bare(current.get("name")) not in AIR and not (
            yield from clear(ex, state, cell, in_place=True, cover_only=True)
        ):
            continue
        if not pad:
            continue

        def guard(st):
            moves.check(st)
            block = read(cell)
            if (not _placement_reachable(ex, st, cell) or not dry_block(block)
                    or bare(block.get("name")) not in AIR or is_protected_cell(cell)
                    or not floor_is_dry(read(support))):
                raise Replan(f"避难所补垫格 {cell} 或站位已变化") from ApiError("occupied")

        try:
            yield from place_block(ex, state, item, cell, check_status=guard)
        except Replan as exc:
            if not local_failure(exc, _LOCAL_CELL_FAILURES | {"out_of_reach"}):
                raise
            break


def _repair_shell_cell(moves, st, cell, before, remember):
    ex, state = moves.ex, moves.state
    if confirmed_shell_block(before):
        remember(cell, before)
        return True
    if not clearable_gap(before) or is_protected_cell(cell):
        raise ShelterWorkBlocked("obstructed_shell")
    item = _pick_blast_block(ex, state)
    if item is None:
        raise Replan("原址保留已确认进度，防爆建材已耗尽")

    def guard(current):
        moves.check(current)
        if not _dry_grounded(current):
            current = _require_dry_settled(ex, state, moves.check)
        if current.get("pos") != st["pos"] and (
            not current.get("pos") or not stand_is_dry(moves.read, block_cell(current["pos"]))
            or repair_target(ex, current, cell) is None
        ):
            raise Replan("原址施工站位移位") from ApiError("out_of_reach")

    try:
        if bare(before.get("name")) not in AIR:
            latest = moves.read(cell)
            if confirmed_shell_block(latest):
                remember(cell, latest)
                return True
            if not clearable_gap(latest) or bare(latest.get("name")) != bare(before.get("name")):
                return False
            receipt = ex.dig(list(cell), collect=False, stop_on=STOP_ON, retries=0)
            yield rec("dig", receipt, pos=list(cell), reason="shelter_resume")
            check_receipt(receipt)
            st = yield from moves.ground()
            cleared = repair_target(ex, st, cell)
            if not cleared or bare(cleared.get("name")) not in AIR:
                return False
        observed = yield from place_block(ex, state, item, cell, check_status=guard, on_confirmed=remember)
    except Replan as exc:
        if not local_failure(exc, _LOCAL_CELL_FAILURES | {"out_of_reach", "dig_unconfirmed"}):
            raise
        code = failure(exc)[0]
        if code == "use_window_api":
            card_hit("C-1056", "续建放置误开界面，按原有逻辑尝试其它站位")
        else:
            yield rec("shelter_repair_blocked", pos=list(cell), error_code=code)
        yield from moves.ground()
        return False
    remember(cell, observed)  # Also record an already-filled cell discovered by the precheck.
    return confirmed_shell_block(observed)


def build_nether_bunker_flow(ex: "Executor", state: "State", memo: Any, *, skill_name: str = "build_spawn_shelter"):
    """在下界门或当前位置周围建造 3×3 内腔圆石碉堡，并按需合成/放置应急补给箱。"""
    st = state.refresh_status(ex.client, max_age_s=0)
    cx, cy, cz = block_cell(st.get("pos"))
    scan = scan_blocks(ex, state, ("nether_portal",), radius=12, limit=4, skill_name=skill_name)
    if scan.get("ready") is True and (blks := scan.get("blocks") or ()):
        pcell = block_cell(blks[0]["pos"])
        cx, cy, cz = pcell[0], min(pcell[1], cy) if abs(pcell[1] - cy) <= 2 else pcell[1], pcell[2]
    placed = 0
    # 3×3 内腔：22 格墙（留门）、一格屋檐作屋顶贴面、9 格顶。外角不围内腔。
    door = {(cx, cy, cz + 2), (cx, cy + 1, cz + 2)}
    cells = [
        (cx + dx, cy + dy, cz + dz) for dy in (0, 1) for dx in range(-2, 3) for dz in range(-2, 3)
        if (abs(dx) == 2) != (abs(dz) == 2) and (cx + dx, cy + dy, cz + dz) not in door
    ] + [(cx - 2, cy + 2, cz)] + [
        (cx + dx, cy + 2, cz + dz) for dx in (-1, 0, 1) for dz in (0, -1, 1)
    ]
    for cell in cells:
        if (blk := _pick_blast_block(ex, state)) is None:
            break
        # The structural placement guard already refuses portal and obsidian.
        if (yield from _place_structural(ex, state, cell, blk, memo=memo, dim="the_nether")):
            placed += 1
    if placed == len(cells):
        card_hit("C-592", "32 格预算内完成下界碉堡")
    chest_pos: Optional[tuple[int, int, int]] = None
    refresh_inventory(ex, state)
    if state.count("chest") < 1:
        planks = sum(int(r.get("count", 0) or 0) for r in ((state.inventory or {}).get("items") or ())
                     if bare(r.get("name")).endswith("_planks"))
        if planks >= 8 and (
            any(math.dist(c, (cx, cy, cz)) <= 6.0 for c in memo.stations("crafting_table", dimension="the_nether"))
            or bool(scan_blocks(ex, state, ("crafting_table",), radius=6, limit=1, skill_name=skill_name).get("blocks"))
        ):
            try:
                yield rec("craft", ex.craft("chest", 1), item="chest", count=1)
            except Replan:
                pass
            refresh_inventory(ex, state)
    if state.count("chest") >= 1:
        for cand in ((cx - 1, cy, cz - 1), (cx + 1, cy, cz - 1), (cx - 1, cy, cz + 1), (cx + 1, cy, cz + 1)):
            head = (cand[0], cy + 1, cand[2])
            read = shelter_block_reader(
                ex, (cand, head), dimension="the_nether", needs_state=None, reason="shelter_nether_chest_spaces",
            )
            if bare(read(cand).get("name")) in AIR and bare(read(head).get("name")) in AIR:
                if (yield from _place_structural(ex, state, cand, "chest", memo=memo, dim="the_nether")):
                    chest_pos = cand
                    memo.record_landmark("nether_portal_depot", cand, dimension="the_nether", meta={"block": "chest"})
                    break
    memo.set_camp([cx, cy, cz], dimension="the_nether", chest=list(chest_pos) if chest_pos else None,
                  shelter_tier=1, chest_role="kit" if chest_pos else None)
    return {"mode": "nether_bunker", "center": [cx, cy, cz], "placed": placed, "chest": list(chest_pos) if chest_pos else None}


def near_complete_shelter_offer(state: "State") -> bool:
    return near_complete_shelter_ready(state)


def _tier1_home_blocker(camp: Mapping[str, Any] | None) -> str:
    if camp is not None and camp.get("home_room") is not None:
        card_hit("C-1360", "已有室内据点，阻止重复建造 Tier 1 避难所")
        return "主世界已有室内据点，无需另建 Tier 1 避难所"
    return ""


@register
class BuildSpawnShelter(Skill):
    name = "build_spawn_shelter"
    description = "在出生点保护区外缘建造5x5圆石防爆避难所或下界门3x3圆石碉堡"
    params = {"mode": Param(str, "避难所建造模式", default="tier1_shelter", choices=("tier1_shelter", "nether_bunker"))}
    goal = "camp:shelter:{mode}"
    verified = "live"
    cooldown_s = 20.0
    started_new_tier1 = False
    near_complete_only = False  # Internal dispatch constraint, not a model parameter.

    @classmethod
    def blocked(cls, state: "State") -> str:
        st = state_snap(state)
        if st.get("ready") is False:
            return "世界加载尚未就绪"
        if st.get("alive") is False:
            return "角色未存活，无法建造避难所"
        dim = bare(st.get("dimension") or "overworld").strip() or "overworld"
        if dim not in ("overworld", "the_nether", "nether"):
            return f"维度 {dim} 不支持避难所建造"
        stock = _blast_block_count(state)
        if dim in ("the_nether", "nether") and stock < _MIN_BUNKER_COBBLE:
            return f"防爆建材不足（需至少 {_MIN_BUNKER_COBBLE} 块）"
        if dim == "overworld":
            if _night_fallback_paused(state, st):
                return _NIGHT_FALLBACK_PAUSE_REASON
            pos = st.get("pos")
            if isinstance(pos, Sequence) and len(pos) >= 2:
                try:
                    if float(pos[1]) < _MIN_SHELTER_Y:
                        return f"主世界建造避难所需 Y >= {_MIN_SHELTER_Y}"
                except (TypeError, ValueError):
                    pass
            memo = memo_for(state)
            camp = memo.get_camp(dimension=dim)
            if isinstance(camp, Mapping) and int(camp.get("shelter_tier", 0)) >= 1:
                return "主世界已建成 Tier 1 或更高等级的避难所"
            if reason := _tier1_home_blocker(camp):
                return reason
            if shelter_resume_paused(state):
                return "此接近区域的避难所续建暂挂"
            works = memo.shelter_works(dimension=dim, server=st.get("server"))
            if best := _best_work(works, st, stock):
                return "原工地接近的安全条件未满足" if best[1] and not _return_safe(state, st) else ""
            if stock < _MIN_SHELTER_COBBLE:
                return f"防爆建材不足（需至少 {_MIN_SHELTER_COBBLE} 块）"
            if _terrain_scan_paused(state, st):
                return _TERRAIN_PAUSE_REASON
            if (pause := _site_search_pause(state, st)) is not None and monotonic() < pause.retry_at:
                return _SITE_SEARCH_PAUSE_REASON
        return ""

    def can_start(self, state: "State") -> bool:
        if self.blocked(state):
            return False
        mode, dim = self.args["mode"], state_dim(state)
        if mode == "nether_bunker":
            return dim in ("the_nether", "nether")
        return mode == "tier1_shelter" and dim == "overworld"

    def run(self, ex: "Executor", state: "State"):
        self._build_result: Optional[dict[str, Any]] = None
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get("ready") is False or st.get("alive") is False:
            raise Replan("世界未就绪或角色未存活，停止建造避难所")
        dim, memo = state_dim(state), memo_for(state)
        if self.args["mode"] == "nether_bunker":
            if dim not in ("the_nether", "nether"):
                raise Replan("nether_bunker 模式仅在下界执行")
            self._build_result = yield from build_nether_bunker_flow(ex, state, memo, skill_name=self.name)
            return
        if dim != "overworld":
            raise Replan("tier1_shelter 模式仅在主世界执行")
        self.started_new_tier1 = False
        scope = _shelter_scope(state, st)
        check = _work_guard(state, scope, st)
        check(st)
        try:
            self._build_result = yield from self._run_tier1(ex, state, memo, dim, scope, st, check)
        except Replan as exc:
            if failure(exc)[1].get("cause") == "hurt":
                state._spawn_shelter_hurt_at = monotonic()
            raise

    def _run_tier1(self, ex, state, memo, dim, scope, st, check):
        if reason := _tier1_home_blocker(memo.get_camp(dimension=dim)):
            raise Replan(reason)
        if _night_fallback_paused(state, st):
            raise Replan(_NIGHT_FALLBACK_PAUSE_REASON)
        if shelter_resume_paused(state, observe=True):
            raise _resume_blocked("接近条件未变")
        state._spawn_shelter_pause = None
        if self.near_complete_only and not near_complete_shelter_offer(state):
            raise Replan("近完工避难所已不可续建")
        works = memo.shelter_works(dimension=dim, server=scope[1])
        excluded: set[Cell] = set()
        if works:
            refresh_inventory(ex, state)
            stock = _blast_block_count(state)
            if best := _best_work(works, st, stock, priority_only=self.near_complete_only):
                work, remote = best
                return (yield from self._resume_tier1_site(ex, state, memo, dim, scope, work, remote, check))
            if stock < _MIN_SHELTER_COBBLE:
                raise Replan("当前建材不足以新建避难所，原址尚不能收口")
            for work in works:
                # Don't overlap a low-stock or currently out-of-range blueprint with a new one.
                x, y, z = work.center
                excluded.update((x + dx, y + dy, z + dz)
                                for dx in range(-4, 5) for dy in range(-3, 4) for dz in range(-4, 5))
        if _terrain_scan_paused(state, st):
            raise Replan(_TERRAIN_PAUSE_REASON)
        pause = _site_search_pause(state, st)
        if pause is not None:
            if monotonic() < pause.retry_at:
                raise Replan(_SITE_SEARCH_PAUSE_REASON)
            # Consume the same-area retry before any scan. Only fresh failure evidence rearms it.
            state._shelter_site_search_pause = None
            card_hit("C-264", "同接近区域解挂，本轮仅重新选址一次")
        departure = feet_pos(st)
        attempts = 1 if pause is not None else _SITE_SEARCH_ATTEMPTS
        approach_failures = 0
        failed_sites = _site_failure_log(state, scope)
        for _ in range(attempts):
            st = state.snapshot()
            check(st)
            now, origin = monotonic(), feet_pos(st)
            failed_sites[:] = [row for row in failed_sites if row.retry_at > now]
            blocked = {row.center for row in failed_sites if math.dist(row.origin, origin) < _SITE_RETRY_DIST}
            unavailable = excluded | blocked
            try:
                if self.near_complete_only:
                    raise Replan("近完工续建不允许重新选址")
                self.started_new_tier1 = True
                site = select_shelter_site(ex, state, dim, excluded=unavailable)
            except EnvBlocked as exc:
                flat_site_miss = exc.missing_predicate == "shelter_flat_site" and str(exc) == _NO_SITE
                if isinstance(exc, ShelterTerrainBlocked):
                    check(state.snapshot())
                    state._shelter_terrain_pause = _SiteSearchPause(scope, exc.origin, monotonic() + exc.retry_after_s)
                    card_hit("C-499", "已加载地形无可用地基，暂缓同区重扫")
                elif flat_site_miss and (trial_block := _trial_site_blocked(failed_sites, unavailable)):
                    check(state.refresh_status(ex.client, max_age_s=0))
                    _pause_site_search(state, scope, departure, failed_sites)
                    raise trial_block from exc
                elif blocked or pause is not None:
                    check(state.refresh_status(ex.client, max_age_s=0))
                    _pause_site_search(state, scope, departure, failed_sites)
                    card_hit("C-264", "地基扫描耗尽，同接近区域暂挂")
                    raise Replan(_SITE_SEARCH_FAILED if flat_site_miss and (excluded or blocked) else str(exc)) from exc
                if flat_site_miss:
                    if excluded:
                        # A filtered scan can miss because we rejected usable sites, not because the terrain is unsuitable.
                        raise EnvBlocked(
                            _SITE_SEARCH_FAILED, missing_predicate="shelter_site_access",
                            searched_volume=exc.searched_volume, wake_on=exc.wake_on, retry_after_s=exc.retry_after_s,
                        ) from exc
                    current = state.snapshot()
                    if is_night_shelter_window(current):
                        from .brake_remedies import dig_in_shelter_fallback

                        check(current)
                        if (yield from dig_in_shelter_fallback(ex, state, max_wait_s=0)):
                            _pause_site_search(state, scope, departure, failed_sites)
                            state._shelter_night_fallback_pause = (scope, monotonic() + _NIGHT_FALLBACK_PAUSE_S)
                            card_hit("C-1319", "挖洞避险成功，同世界夜间即使换区也不重派出生点避难所")
                            card_hit("C-891", "临时避险后不等待天亮，挂起同区域选址并交回调度")
                            # Record the safety outcome without marking the permanent build as complete.
                            yield rec("shelter_dig_in_fallback", {"completed_safely": True})
                            raise Replan(_SITE_SEARCH_FAILED) from exc
                raise
            center = site["center"]
            try:
                result = yield from self._build_tier1_site(ex, state, memo, dim, site, scope, check)
            except _ShelterSiteApproachBlocked:
                approach_failures += 1
                yield rec("unreachable_site_skip", pos=list(center))
            except Replan as exc:
                if _cell_failure_code(exc) != "protected_region":
                    raise
                record_protected_cell(center, memo, dim)
                yield rec("protected_region_skip", pos=list(center))
            else:
                if result is not None:
                    return result
            excluded.add(center)
        trial_block = _trial_site_blocked(failed_sites, excluded | blocked)
        if approach_failures == attempts or trial_block is not None:
            check(state.snapshot())
            _pause_site_search(state, scope, departure, failed_sites)
            card_hit("C-264", "本轮地基均无法接近试放，同接近区域暂挂")
        if trial_block is not None:
            raise trial_block
        if pause is not None or failed_sites:
            raise Replan(_SITE_SEARCH_FAILED)
        raise EnvBlocked(
            _SITE_SEARCH_FAILED, missing_predicate="shelter_site_access",
            searched_volume="出生点外缘环带", wake_on="chunk_moved",
        )

    def _build_tier1_site(self, ex, state, memo, dim, site, scope, check):
        center = site["center"]
        read = shelter_block_reader(ex, shelter_exit_cells(center), dimension=dim, force=True,
                                    reason="shelter_exit_directions")
        directions = shelter_door_directions(read, center)
        direction = next(directions, None)
        if direction is None:
            yield rec("shelter_exit_blocked", pos=list(center))
            return None
        bp = shelter_blueprint(*center, direction=direction)
        passage = shelter_passage(center, direction)
        refresh_inventory(ex, state)
        door = next((item for item in _DOORS if state.count(item)), "") if control_available(ex) else ""
        bypass = next(directions, None) if door else None
        bypass_passage = shelter_passage(center, bypass) if bypass is not None else ()
        repair = RepairMoves(ex, state, bp, check)
        moves = _SiteMoves()
        clear = partial(_clear_if_needed, moves=moves, check=check)
        place = partial(_place_structural, moves=moves, check=check)
        pad_set = set(site["pad_cells"])
        trim_set = set(site["trim_cells"])
        probe_cells = [
            c for c in bp["wall_cells"]
            if c[1] == center[1] and (c[0], c[1] - 1, c[2]) not in pad_set and c not in trim_set
            and (not bypass_passage or c != bypass_passage[1])
        ]
        st = state.refresh_status(ex.client, max_age_s=0)
        check(st)
        stand = block_cell(st.get("pos"))
        if not (stand[1] == center[1] and stand not in bp["wall_cells"] and stand_is_dry(read, stand)
                and any(_placement_reachable(ex, st, cell) for cell in probe_cells)):
            stand = min(
                (c for c in site["stand_cells"] if c not in bp["wall_cells"] and any(
                    probe != c and eye_to_block_dist((c[0] + 0.5, c[1], c[2] + 0.5), probe) <= STATION_EYE_REACH
                    for probe in probe_cells
                )),
                key=lambda c: (math.dist(c, center), eye_to_block_dist(st, c)),
                default=None,
            )
            if stand is None:
                return None
            st = yield from _approach_site(ex, state, st, scope, center, stand)
            check(st)

        # Only probe in place. Confirm placement before earthwork or camp registration.
        work = ShelterWork(center, direction, set(), stand)

        def register_trial(cell, observed):
            check(state.snapshot())
            if confirmed_shell_block(observed):
                work.confirmed.add(cell)
                memo.record_shelter_work(work, dimension=dim, server=scope[1])
                card_hit("C-245", "试放经无缓存后验，登记蓝图与站位 (未成营地)")

        for probe_cell in probe_cells:
            if not _placement_reachable(ex, st, probe_cell):
                continue
            blk = _pick_blast_block(ex, state)
            if blk is None:
                raise Replan("防爆建材已耗尽")
            if (yield from place(ex, state, probe_cell, blk, memo=memo, dim=dim, probe=True, confirm=register_trial)):
                break
        else:
            if moves.window_place_failed:
                _site_failure_log(state, scope).append(
                    _SiteFailure(monotonic() + _SITE_RETRY_S, center, feet_pos(st), window_opened=True),
                )
                card_hit("C-1056", "试放误开界面且无其它试放成功，该地基短期避让")
                raise _ShelterSiteApproachBlocked("此地基无可用试放格")
            return None

        try:
            yield from self._level_foundation(ex, state, memo, dim, scope, work, repair, site, clear, place)
            return (yield from self._build_shell(
                ex, state, memo, dim, scope, bp, work, repair, passage, door, bypass_passage,
                clear, place, placement_moves=moves,
            ))
        except Replan as exc:
            if not self._local_work_block(exc):
                raise
            yield from self._pause_blocked_work(state, repair, work, st["pos"], exc)

    @staticmethod
    def _local_work_block(exc):
        return isinstance(exc, (ShelterWorkBlocked, _ShelterSiteUnreachable)) or local_failure(exc, MOVE_FAILURES)

    @staticmethod
    def _pause_blocked_work(state, moves, work, origin, exc):
        reason = str(exc)
        if reason != "no_safe_landing":
            try:
                yield from moves.ground(settle=reason != "unsettled")
            except ShelterWorkBlocked as landing:
                reason = str(landing)
        yield from _suspend_work(state, moves, work, origin, reason)

    @staticmethod
    def _level_foundation(ex, state, memo, dim, scope, work, repair, site, clear, place):
        shell = set(shell_order(repair.bp))
        pads = set(site["pad_cells"])
        cuts = (set(site["foliage_cells"]) | set(site["trim_cells"])) - pads
        shell_cuts = cuts & shell
        read = shelter_block_reader(
            ex, shell_cuts, dimension=dim, force=True, reason="shelter_structure_before_earthwork",
        )
        prior = len(work.confirmed)
        for cell in shell_cuts:
            if confirmed_shell_block(read(cell)):
                work.confirmed.add(cell)
        if len(work.confirmed) > prior:
            memo.record_shelter_work(work, dimension=dim, server=scope[1])
            card_hit("C-271", "整地保留本蓝图已核验的防爆结构格")

        def clear_earth(ex, state, cell, *, skip_names):
            if cell in shell:
                skip_names = skip_names.union(_BLAST_BLOCKS)
            return (yield from clear(ex, state, cell, skip_names=skip_names))

        for attempt in range(2):
            try:
                yield from level_shelter_footprint(
                    ex, state, work.center, memo=memo, dim=dim, clear_fn=clear_earth, place_fn=place,
                    site_eval=site, skip_cells=work.confirmed,
                )
                break
            except ShelterWorkBlocked as exc:
                if str(exc) != "unsettled" or attempt:
                    raise
                # Re-read ground before suspending; already cleared/padded cells are skipped on the retry.
                yield from repair.ground(settle=False)
                card_hit("C-245", "整地中断后已复核落稳，重跑尚未完成的整地格")

        read = repair.read
        if any(not floor_is_dry(read(cell)) for cell in pads):
            card_hit("C-248", "地基垫格未全部确认，候选不进入砌墙验收")
            raise ShelterWorkBlocked("unsafe_foundation_pad")
        for cell in cuts - work.confirmed:
            observed = read(cell)
            if bare(observed.get("name")) not in AIR:
                if cell not in shell or not confirmed_shell_block(observed):
                    raise ShelterWorkBlocked("unsafe_foundation_cut")
                work.confirmed.add(cell)
        if not _safe_passage(read, shelter_passage(work.center, work.direction)):
            raise ShelterWorkBlocked("unsafe_foundation_entry")
        repair.status()
        work.foundation_ready = True
        memo.record_shelter_work(work, dimension=dim, server=scope[1])

    @staticmethod
    def _shell_recorder(state, memo, dim, scope, work, check):
        def remember(cell, observed):
            check(state.snapshot())
            if confirmed_shell_block(observed) and cell not in work.confirmed:
                work.confirmed.add(cell)
                memo.confirm_shelter_cell(work.center, cell, dimension=dim, server=scope[1])
                if len(work.confirmed) == 2:
                    card_hit("C-245", "普通结构格经无缓存后验，更新施工进度")

        return remember

    def _build_shell(self, ex, state, memo, dim, scope, bp, work, moves, passage, door, bypass_passage,
                     clear, place, *, placement_moves):
        inner, threshold, _ = passage
        check = moves.check
        walk = partial(_walk_exit_cell, ex, state, check=check)

        installed_door = ""
        if bypass_passage:
            # Test the first opening before closing any of the bypass wall. If
            # placement or interaction leaves an unusable door, the bypass remains.
            for cell in (*bypass_passage, *reversed(bypass_passage[:2]), inner):
                yield from walk(cell)
            if not _exit_cell_is_dry(ex, threshold, reason="shelter_door_space"):
                raise Replan(f"避难所门洞 {threshold} 已被占用")
            if (yield from place(ex, state, threshold, door, memo=memo, dim=dim)):
                yield from _switch_shelter_door(ex, state, threshold, inner, door, opened=True, check=check)
                installed_door = door
            elif not _exit_cell_is_dry(ex, threshold, reason="shelter_door_failed_placement"):
                raise Replan(f"避难所门安装失败且门洞 {threshold} 不再畅通")

        # Keep the bypass unbuilt until the installed door is known to pass.
        if installed_door:
            yield from _cross_open_door(ex, state, passage, installed_door, check=check)
            yield from _cross_open_door(ex, state, passage[::-1], installed_door, check=check)

        remember = self._shell_recorder(state, memo, dim, scope, work, check)
        placement_moves.window_place_failed = False
        ordered = shell_order(bp)
        walls = len(bp["wall_cells"])
        for cell in ordered[:walls]:
            if cell not in work.confirmed and (blk := _pick_blast_block(ex, state)) is not None:
                yield from place(ex, state, cell, blk, memo=memo, dim=dim, confirm=remember)

        def place_roof(_st, cell, _target, item):
            return (yield from place(ex, state, cell, item, memo=memo, dim=dim, confirm=remember))

        yield from _place_shelter_roof(moves, passage, installed_door, work, ordered[walls:], place_roof)
        if len(work.confirmed) != _SHELL_SIZE:
            if placement_moves.window_place_failed:
                card_hit("C-1056", "墙顶其余格已尝试，保留进度并暂挂未完成原址")
                raise ShelterWorkBlocked("shell_placement_opened_window")
            raise Replan(f"避难所未完成：仅确认 {len(work.confirmed)}/{_SHELL_SIZE} 个墙体与屋顶格")
        st = yield from moves.ground()
        if approach_radius(work.center, block_cell(st["pos"])) > 2:
            yield from _repair_enter(moves, st, passage, installed_door)
        return (yield from self._finish_tier1_site(
            ex, state, memo, dim, scope, work, moves, passage, installed_door, clear, place, resumed=False,
        ))

    def _resume_tier1_site(self, ex, state, memo, dim, scope, work, remote, check):
        origin = feet_pos(state.snapshot())
        bp = shelter_blueprint(*work.center, direction=work.direction)
        passage = shelter_passage(work.center, work.direction)
        moves = RepairMoves(ex, state, bp, check)
        entered = False
        try:
            st = yield from moves.ground(shore=not remote)
            if remote:
                if not _return_safe(state, st):
                    raise Replan("原工地接近的安全条件未满足")
                if (st := (yield from moves.return_to_stand(st, work.stand))) is None:
                    raise ShelterWorkBlocked("old_stand_unreachable")
                if not _return_safe(state, st):
                    raise Replan("原工地接近后的安全条件未满足")
                card_hit("C-245", "限时接近返回已验工地站位（允许三格高差）")
            if not work.foundation_ready:
                shell = set(shell_order(bp))

                def read_for_level(cell):
                    observed = moves.read(cell)
                    if cell in shell and confirmed_shell_block(observed):
                        work.confirmed.add(cell)
                        return {"name": "air"}  # A finished wall is not a terrain bump.
                    return observed

                site = evaluate_shelter_site(ex, *work.center, _read=read_for_level)
                if site is None or not _safe_passage(moves.read, passage):
                    raise ShelterWorkBlocked("unsafe_foundation")
                yield from _repair_enter(moves, st, passage, "", witness=True)
                entered = True
                level_moves = _SiteMoves()
                yield from self._level_foundation(
                    ex, state, memo, dim, scope, work, moves, site,
                    partial(_clear_if_needed, moves=level_moves, check=check),
                    partial(_place_structural, moves=level_moves, check=check),
                )
                card_hit("C-245", "原址续整地，仅补鲜读仍需整平的格")
            return (yield from self._repair_site(ex, state, memo, dim, scope, work, moves, passage, entered=entered))
        except Replan as exc:
            if not self._local_work_block(exc):
                raise
            yield from self._pause_blocked_work(state, moves, work, origin, exc)

    def _repair_site(self, ex, state, memo, dim, scope, work, moves, passage, *, entered=False):
        bp, read, check = moves.bp, moves.read, moves.check
        inspection = observe_shell(ex, bp)
        confirmed, gaps = inspection.confirmed, inspection.gaps
        moves.status()
        work.confirmed = confirmed
        memo.record_shelter_work(work, dimension=dim, server=scope[1])
        if gaps and (inspection.floor or inspection.obstructed_gaps
                     or any(not dry_block(block) for block in inspection.airspace.values())
                     or any(is_protected_cell(cell) for cell in gaps)):
            yield rec("shelter_shell_unverified", pos=list(work.center), **inspection.details())
            raise ShelterWorkBlocked("unsafe_shell")
        door = bare(read(passage[1]).get("name"))
        door = door if door in _DOORS else ""
        if (door and not control_available(ex)) or (gaps and not _safe_passage(read, passage, door)):
            raise ShelterWorkBlocked("unsafe_exit")
        early = len(gaps) > _PRIORITY_GAPS
        if _blast_block_count(state) < (_NORMAL_BUILD_STOCK if early else len(gaps)):
            raise Replan(f"复核后原址仍缺 {len(gaps)} 格，当前防爆建材不足")
        st = yield from moves.ground()
        if early:
            if not entered:
                st = yield from _repair_enter(moves, st, passage, door, witness=True)
                entered = True
            card_hit("C-245", "大缺口在正常建材与实走入口核验后续建")
        else:
            card_hit("C-245", "缺格不超过 8，原址优先收口")
        yield rec("shelter_resume", pos=list(work.center), confirmed=len(confirmed), missing=len(gaps))

        remember = self._shell_recorder(state, memo, dim, scope, work, check)
        roof = set(bp["roof_cells"])
        walls = tuple(cell for cell in gaps if cell not in roof)
        tried: dict[Cell, set[Cell]] = {cell: set() for cell in walls}
        for cell in walls:
            if len(moves.failed) >= MAX_FAILED_STANDS:
                break
            st = yield from moves.ground()
            if (target := repair_target(ex, st, cell)) is None:
                continue
            here = block_cell(st["pos"])
            tried[cell].add(here)
            if (yield from _repair_shell_cell(moves, st, cell, target, remember)):
                card_hit("C-245", "从当前核验站位直接补齐缺格")
            else:
                moves.failed.add(here)

        for cell in walls:
            while cell not in work.confirmed and len(tried[cell]) < 2 and len(moves.failed) < MAX_FAILED_STANDS:
                st = yield from moves.ground()
                here = block_cell(st["pos"])
                target = repair_target(ex, st, cell) if here not in tried[cell] else None
                if target is None:
                    paths = moves.routes(here)
                    path = moves.repair_path(paths, cell, tried[cell])
                    if path is None:
                        if not door or entered or passage[0] in paths:
                            break
                        yield from _repair_enter(moves, st, passage, door)
                        entered = True
                        continue
                    here = path[-1]
                    tried[cell].add(here)
                    st = yield from moves.walk(st, path)
                    if st is None:
                        continue
                    target = repair_target(ex, st, cell)
                    if target is None:
                        moves.failed.add(here)
                        continue
                    card_hit("C-245", "沿干燥连通通路抵达缺格施工站位")
                tried[cell].add(here)
                if not (yield from _repair_shell_cell(moves, st, cell, target, remember)):
                    moves.failed.add(here)

        def repair_roof(st, cell, target, _item):
            return (yield from _repair_shell_cell(moves, st, cell, target, remember))

        yield from _place_shelter_roof(moves, passage, door, work, (c for c in gaps if c in roof), repair_roof)
        if len(work.confirmed) != _SHELL_SIZE:
            raise ShelterWorkBlocked("repair_unreachable")
        return (yield from self._finish_tier1_site(
            ex, state, memo, dim, scope, work, moves, passage, door,
            partial(_clear_if_needed, check=check), partial(_place_structural, check=check),
            resumed=True, initial_shell=inspection if not gaps else None,
        ))

    def _finish_tier1_site(self, ex, state, memo, dim, scope, work, moves, passage, door, clear, place, *,
                           resumed, initial_shell=None):
        bp, read, check = moves.bp, moves.read, moves.check
        outer = passage[-1]
        verify_shell = partial(self._verify_tier1_shell, memo, dim, scope, work, moves, passage, door, clear)
        if (initial_shell is not None and (initial_shell.floor or initial_shell.airspace)
                or not _safe_passage(read, passage, door)):
            yield from verify_shell(inspection=initial_shell)
        if resumed:
            st = yield from moves.ground()
            yield from _repair_enter(moves, st, passage, door)
        placed_chests, placed_stations = yield from _place_shelter_facilities(
            ex, state, bp, dim, memo, clear=clear, place=place,
        )
        yield from self._witness_tier1_exit(ex, state, moves, passage, door, resumed=resumed)
        confirmed, repaired = yield from verify_shell()
        if repaired:
            yield from self._witness_tier1_exit(ex, state, moves, passage, door, resumed=True)
            confirmed, _ = yield from verify_shell(repair=False)
        st = _require_dry_settled(ex, state, check)
        if block_cell(st["pos"]) != outer or not _safe_passage(read, passage, door, opened=False if door else None):
            raise ShelterWorkBlocked("exit_unreachable")
        tier = 2 if len(placed_chests) >= 3 else 1
        memo.set_camp(
            list(work.center), dimension=dim, chests=placed_chests or None,
            shelter_tier=tier, mine_entry=list(bp["mine_entry"]), **placed_stations,
        )
        retry_at = _refuge_cooldowns(state, scope[0]).pop(work.center, None)
        if retry_at is not None and monotonic() < retry_at:
            card_hit("C-869", "营地全壳及出口验收通过，解除原址冷却")
        memo.clear_shelter_work(work.center, dimension=dim, server=scope[1])
        if resumed:
            card_hit("C-245", "原址全壳与实走出口均验收，升为正式营地")
        return {
            "mode": "tier1_shelter", "center": list(work.center), "placed": len(confirmed),
            "shelter_tier": tier, "chests": placed_chests, "mine_entry": list(bp["mine_entry"]),
        }

    @staticmethod
    def _verify_tier1_shell(memo, dim, scope, work, moves, passage, door, clear, *, inspection=None, repair=True):
        ex, bp = moves.ex, moves.bp
        if inspection is None:
            inspection = observe_shell(ex, bp)
        repaired = False
        if (repair and not inspection.gaps and (inspection.floor or inspection.airspace)
                and can_repair_shell_terrain(ex, inspection)):
            card_hit("C-1163", "全壳已齐，先补有实底的低格或清除干燥地被")
            yield rec("shelter_shell_repair", pos=list(work.center), **inspection.details())
            yield from _repair_shell_terrain(moves, passage, door, inspection, clear)
            inspection = observe_shell(ex, bp)
            repaired = True
        if inspection.gaps or inspection.floor or inspection.airspace:
            work.confirmed = inspection.confirmed
            memo.record_shelter_work(work, dimension=dim, server=scope[1])
            reason = "shell_not_verified"
            if not inspection.gaps:
                reason = "shell_terrain_not_verified"
                card_hit("C-1163", "全壳已齐但地基或净空仍不安全，记录具体格并保留原址")
            yield rec("shelter_shell_unverified", pos=list(work.center), reason=reason, **inspection.details())
            raise ShelterWorkBlocked(reason)
        return inspection.confirmed, repaired

    @staticmethod
    def _witness_tier1_exit(ex, state, moves, passage, door, *, resumed):
        inner, threshold, outer = passage
        check = moves.check
        walk = partial(_walk_exit_cell, ex, state, check=check)
        if resumed:
            st = yield from moves.ground()
            st = yield from _repair_enter(moves, st, passage, door)
        else:
            yield from walk(inner)
        if door:
            switch = partial(_switch_shelter_door, ex, state, threshold, door=door, check=check)
            cross = partial(_cross_open_door, ex, state, door=door, check=check)
            yield from switch(inner, opened=True)
            yield from cross(passage)
            yield from switch(outer, opened=False)
            yield from switch(outer, opened=True)
            yield from cross(passage[::-1])
            yield from cross(passage)
            yield from switch(outer, opened=False)
        else:
            start = list(state.pos)
            if resumed:
                if (yield from moves.walk(st, (threshold, outer))) is None:
                    raise ShelterWorkBlocked("exit_unreachable")
            else:
                yield from walk(threshold)
                yield from walk(outer)
            yield rec("shelter_exit_verified", door=list(threshold), start=start, end=list(state.pos))

    def verify_done(self, state: "State", before_counts: Optional[dict[str, int]] = None) -> str:
        dim = "the_nether" if self.args["mode"] == "nether_bunker" else "overworld"
        camp = memo_for(state).get_camp(dimension=dim)
        res = getattr(self, "_build_result", None)
        if not isinstance(res, Mapping) or res.get("mode") != self.args["mode"]:
            return "尚未完成避难所建造流程"
        if not isinstance(camp, Mapping) or int(camp.get("shelter_tier", 0)) < 1:
            return "世界记忆未确认避难所等级升级至 Tier 1+"
        return ""


_REFUGE_KIND = "spawn_shelter"
_REFUGE_RADIUS = 48.0
_REFUGE_RETRY_S = 300.0
_REFUGE_WOUNDED_RADIUS = 16.0
_REFUGE_WOUNDED_HP = 10.0
_REFUGE_CLOSE_ENTRY_RADIUS = 4.5
_REFUGE_CLOSE_CENTER_RADIUS = 5.0
_REFUGE_CLEAR_DIST = 12.0
_REFUGE_THREAT_RETRY_S = 120.0
_REFUGE_HURT = "回营期间受伤"
_REFUGE_HOSTILE = "回营期间发现 12 格内敌怪"


class _RefugeCheckFailed(Replan):
    """Observed shell, entrance, or sealing material failed preflight."""


def _refuge_cooldowns(state: "State", world_scope: tuple[str, int, int]) -> dict[Cell, float]:
    entry = getattr(state, "_spawn_refuge_cooldowns", None)
    if entry is None or entry[0] != world_scope:
        entry = state._spawn_refuge_cooldowns = (world_scope, {})
    return entry[1]


def _record_refuge_threat(state: "State", scope: tuple[str, int, int], center: Cell, reason: str) -> None:
    now = monotonic()
    backoff = {key: until for key, until in getattr(state, "_refuge_threat_backoff", {}).items()
               if key[0] == scope and until > now}
    backoff[scope, center] = now + _REFUGE_THREAT_RETRY_S
    state._refuge_threat_backoff = backoff
    card_hit("C-946", f"{reason}，营地威胁冷却 120 秒")


def _foot_center(cell: Cell) -> Point3:
    x, y, z = cell
    return x + 0.5, y, z + 0.5


def _near_refuge_entry(pos: Point3, center: Cell, passage: tuple[Cell, Cell, Cell] | None = None) -> bool:
    if math.dist(pos, _foot_center(center)) <= _REFUGE_CLOSE_CENTER_RADIUS:
        return True
    # Until preflight confirms a door, the memo only gives the possible approaches.
    passages = (passage,) if passage is not None else (
        shelter_passage(center, direction) for direction in _DOOR_DIRECTIONS
    )
    return any(math.dist(pos, _foot_center(cell)) <= _REFUGE_CLOSE_ENTRY_RADIUS
               for _, entry, outer in passages for cell in (entry, outer))


def _camp_approach_blocker(state: "State", st: Mapping[str, Any]) -> str:
    if not _dry_grounded(st) or state.get_in_wall() is not None:
        return "stance"
    return night_work_safety(state, st, clear_dist=_REFUGE_CLEAR_DIST, min_hp=4.0)[0]


def nearby_spawn_refuge(state: "State", st: Mapping[str, Any]) -> dict | None:
    """Recorded camp within safe approach range; callers enforce their own time window."""
    blocker = _camp_approach_blocker(state, st)
    if blocker and blocker != "hostile_clearance":
        return None
    from .surface_return import is_underground

    if state.is_in_sealed_shelter() or is_underground(state):
        return None
    camp = recorded_spawn_shelter(state)
    if camp is None:
        return None
    try:
        center = block_cell(camp["pos"])
        pos = feet_pos(st)
        distance = math.dist(pos, _foot_center(center))
    except Replan:
        return None
    if distance > _REFUGE_RADIUS:
        return None
    night = is_night_shelter_window(st)
    if blocker and not (night and _near_refuge_entry(pos, center)):
        return None
    if night and distance > _REFUGE_WOUNDED_RADIUS and st.get("health", 20.0) < _REFUGE_WOUNDED_HP:
        card_hit("C-946", "夜间低血跳过 16 格外的营地")
        return None
    scope = state.world_scope()
    cooldowns = _refuge_cooldowns(state, scope)
    if (retry_at := cooldowns.get(center)) is not None:
        if monotonic() < retry_at:
            return None
        del cooldowns[center]
    backoff = getattr(state, "_refuge_threat_backoff", None)
    if backoff and backoff.get((scope, center), 0.0) > monotonic():
        return None
    return camp


def spawn_shelter_shell_cells(center: Cell) -> tuple[Cell, ...]:
    bp = shelter_blueprint(*center)
    return (*bp["wall_cells"], *bp["roof_cells"], *bp["door_cells"])


def recorded_spawn_shelter(state: "State") -> dict | None:
    dim = state_dim(state)
    if dim == "overworld" and (camp := memo_for(state).get_camp(dimension=dim)) and camp["shelter_tier"] >= 1:
        return camp
    return None


def _refuge_plug_material(name: str) -> bool:
    return name == "dirt" or name.endswith("_planks")


def _refuge_plug_at(block: Mapping[str, Any], cell: Cell) -> str:
    name = bare(block.get("name"))
    if (_refuge_plug_material(name) and not matches_fluid(block)
            and block.get("diggable") is not False and not is_protected_cell(cell)):
        return name
    return ""


def _refuge_shell(ex: "Executor", center: Cell):
    # The memo does not store door orientation. Read the four possible thresholds
    # and require the rest of the original wall and roof to still be intact.
    cells = spawn_shelter_shell_cells(center)
    blocks = shelter_blocks(ex.client, cells, force=True, needs_state=needs_dry_state,
                            solid_only=cells, reason="camp_refuge_shell")
    if not all(blocks.values()):
        raise Replan("营地墙顶尚未完整观测")
    for direction in _DOOR_DIRECTIONS:
        passage = shelter_passage(center, direction)
        x, y, z = passage[1]
        threshold = (passage[1], (x, y + 1, z))
        shell = tuple(p for p in cells if p not in threshold)
        if not all(_box_solid(blocks.get(p)) for p in shell):
            continue
        name = bare(blocks[threshold[0]].get("name"))
        if name in _DOORS and shelter_door_open(blocks.__getitem__, passage[1], name) is not None:
            if control_available(ex):
                return passage, threshold, shell, name, ()
        elif all(bare(blocks[p].get("name")) in AIR for p in threshold):
            return passage, threshold, shell, "", ()
        elif all(plug := tuple(_refuge_plug_at(blocks[p], p) for p in threshold)):
            return passage, threshold, shell, "", plug
    raise _RefugeCheckFailed("营地墙顶不完整或没有可安全关闭的入口")


def _refuge_entry(ex: "Executor", state: "State", center: Cell):
    passage, threshold, shell, door, existing_plug = _refuge_shell(ex, center)
    inner, entry, outer = passage
    plug = ""
    if not door:
        refresh_inventory(ex, state)
        plug = next((item for item in _CAP_BLOCK_ORDER
                     if _refuge_plug_material(item) and state.count(item) >= 2), "")
        if not plug or any(is_protected_cell(p) for p in threshold):
            raise _RefugeCheckFailed("无门营地缺少可徒手拆除的临时封口")
    x, y, z = entry
    support_cell = (x, y - 1, z)
    cells = (*shelter_stance_cells(inner), support_cell, *shelter_stance_cells(outer))
    read = shelter_block_reader(ex, cells, force=True, reason="camp_refuge_passage")
    blocks = {cell: read(cell) for cell in cells}
    if not all(blocks.values()):
        raise Replan("营地入口尚未完整观测")
    support = blocks[support_cell]
    if (not is_safe_solid_floor(support) or matches_fluid(support)
            or not all(shelter_exit_cell_is_dry(blocks.__getitem__, p) for p in (inner, outer))):
        raise _RefugeCheckFailed("营地入口没有确认的干燥通道")
    return passage, threshold, shell, door, existing_plug, plug


def spawn_shelter_seals_intact(ex: "Executor", info: Mapping[str, Any], *, force: bool = False) -> bool:
    plan = info["exit_plan"]
    cells, threshold = plan["seal_cells"], plan["threshold"]
    blocks = shelter_blocks(ex.client, cells, force=force, needs_state=needs_dry_state,
                            solid_only=cells, reason="camp_refuge_seals")
    if not all(_box_solid(blocks.get(p)) for p in cells):
        return False
    if door := plan["door"]:
        return shelter_door_open(partial(observe_block, ex, force=True), threshold[0], door) is False
    blocks = shelter_blocks(ex.client, threshold, force=True, needs_state=needs_dry_state,
                            reason="camp_refuge_plug")
    return all(bare(blocks[p].get("name")) == plan["plug"] and _box_solid(blocks[p]) for p in threshold)


def _camp_exit_landing(ex: "Executor", outer: Cell, *, allow_step_down: bool) -> Cell | None:
    floor, _, head = cells = shelter_stance_cells(outer)
    read = shelter_block_reader(
        ex, (*cells, pad_support(floor)), force=True, reason="camp_refuge_exit",
    )
    if stand_is_dry(read, outer):
        return outer
    # A doorway without a door can take a single stair down if there is also
    # room for the player's head while stepping off the higher threshold.
    top = read(head)
    if (allow_step_down and dry_block(top) and is_clear_space(top) and stand_is_dry(read, floor)):
        return floor
    return None


def _camp_exit_blocked(reason: str) -> ShelterExitBlocked:
    card_hit("C-1242", f"营地出口暂挂，保留避难记录：{reason}")
    return ShelterExitBlocked(
        reason, missing_predicate="camp_refuge_exit_landing",
        searched_volume="记录的营地门洞与门外落脚列", wake_on="cooldown", retry_after_s=30.0,
    )


def leave_spawn_shelter(ex: "Executor", state: "State", info: Mapping[str, Any], *, prepare: bool):
    plan = info["exit_plan"]
    inner, threshold, outer = passage = plan["passage"]
    scope = _shelter_scope(state, state.snapshot())

    def check(st):
        _check_site_world(state, st, scope)

    here = block_cell(_exit_position(ex, state, check))
    if here == outer or (info.get("opening") and here == info["exit_cells"][-1]):
        return
    if here not in (inner, threshold):
        raise _camp_exit_blocked("角色不在记录的营地门洞或室内起步格")
    landing = _camp_exit_landing(ex, outer, allow_step_down=not plan["door"])
    if landing is None:
        raise _camp_exit_blocked("营地门外没有确认干燥净空及实底的安全落点")
    if not info.get("opening") or landing != info["exit_cells"][-1]:
        state.set_sealed_shelter({**info, "exit_cells": (threshold, landing), "opening": True,
                                  "dawn_exit": info["dawn_exit"] if info.get("opening") else prepare})
    if door := plan["door"]:
        if here == inner:
            yield from _switch_shelter_door(ex, state, threshold, inner, door, opened=True, check=check)
        yield from _cross_open_door(ex, state, passage, door, check=check)
        yield from _switch_shelter_door(ex, state, threshold, outer, door, opened=False, check=check)
        return
    read = partial(observe_block, ex, force=True)
    for cell in reversed(plan["threshold"]):
        name = bare(read(cell).get("name"))
        if name in AIR:
            continue
        if (name != plan["plug"] or is_protected_cell(cell)
                or not _shelter_reachable(ex, state.snapshot(), cell, reach=DIG_EYE_REACH, reject_waterlogged=True)):
            raise Replan("营地临时封口已变化，不能安全拆除")
        receipt = ex.dig(list(cell), collect=False, stop_on=("hurt", "death"))
        yield rec("dig", receipt, pos=list(cell), reason="camp_shelter_unplug")
        if receipt.get("interrupted_by") or bare(read(cell).get("name")) not in AIR:
            raise Replan("未确认营地临时封口拆除")
        _exit_position(ex, state, check)
    yield from _walk_exit_cell(ex, state, threshold, check=check)
    if landing == outer:
        yield from _walk_exit_cell(ex, state, outer, check=check)
        return
    if _camp_exit_landing(ex, outer, allow_step_down=True) != landing:
        raise _camp_exit_blocked("从门槛复核时，门外下阶落点已变化")
    card_hit("C-1242", "营地原出口失去承重，从无门门槛走已复核的一格下阶")
    try:
        yield from _walk_exit_cell(ex, state, landing, check=check)
    except (ApiError, Replan) as exc:
        if not isinstance(exc, ShelterWorkBlocked) and not local_failure(exc, _UNREACHABLE_MOVES):
            raise
        raise _camp_exit_blocked("未能从门槛走到已复核的门外下阶") from exc


@register
class EnterSpawnShelter(Skill):
    name = "enter_spawn_shelter"
    description = "夜间回到附近已建成的营地避难所并从室内封门"
    goal = "safety:enter_spawn_shelter"
    cooldown_s = 45.0

    @classmethod
    def blocked(cls, state: "State") -> str:
        st = state_snap(state)
        if is_night_shelter_window(st) and nearby_spawn_refuge(state, st) is not None:
            return ""
        return "没有可安全返回的附近主世界 Tier 1+ 避难所"

    def run(self, ex: "Executor", state: "State"):
        st = state.refresh_status(ex.client, max_age_s=0)
        hurt_at = state.last_hurt_at
        if not is_night_shelter_window(st) or (camp := nearby_spawn_refuge(state, st)) is None:
            raise Replan("不再满足夜间回营的安全条件")
        center = block_cell(camp["pos"])
        scope, hp = _shelter_scope(state, st), st.get("health", 20.0)
        threat = ""
        passage = None
        took_near_entry = False
        took_extended_entry = False

        def observed_threat(status) -> str:
            health = status.get("health", hp)
            if state.last_hurt_at > hurt_at or (isinstance(health, (int, float)) and health < hp):
                return _REFUGE_HURT
            if not hostile_clear(status, _REFUGE_CLEAR_DIST):
                return _REFUGE_HOSTILE
            return ""

        def eligible_for_backoff(status, reason) -> bool:
            if reason == _REFUGE_HURT:
                return True
            health = status.get("health", hp)
            if reason != _REFUGE_HOSTILE or not (isinstance(health, (int, float)) and health < _REFUGE_WOUNDED_HP):
                return False
            try:
                return not _near_refuge_entry(feet_pos(status), center, passage)
            except Replan:
                return False

        def check(status) -> bool:
            nonlocal threat, hp, took_near_entry, took_extended_entry
            _check_site_world(state, status, scope)
            reason = observed_threat(status)
            if reason:
                continue_approach = False
                if reason == _REFUGE_HOSTILE:
                    pos = feet_pos(status)
                    health = status.get("health", hp)
                    continue_approach = _near_refuge_entry(pos, center, passage) or (
                        isinstance(health, (int, float)) and health >= _REFUGE_WOUNDED_HP
                        and math.dist(pos, _foot_center(center)) <= _REFUGE_WOUNDED_RADIUS
                    )
                if not continue_approach:
                    if eligible_for_backoff(status, reason):
                        threat = reason
                    raise Replan(reason)
            blocker = _camp_approach_blocker(state, status)
            if not is_night_shelter_window(status) or (blocker and blocker != "hostile_clearance"):
                raise Replan("回营期间站位不安全")
            if reason == _REFUGE_HOSTILE:
                # Distinguish the original C-946 exemption from newly allowed approaches.
                if passage is not None and math.dist(pos, _foot_center(passage[1])) <= 4.0:
                    if not took_near_entry:
                        took_near_entry = True
                        card_hit("C-946", "敌怪靠近时优先进入四格内已核验可封闭的营地")
                elif not took_extended_entry:
                    took_extended_entry = True
                    card_hit("C-1164", "夜间近营或血量达标，发现敌怪仍继续回营检查")
            hp = status.get("health", hp)
            return False  # A safety check does not replace the destination check in move_segmented.

        try:
            try:
                plan = _refuge_entry(ex, state, center)
            except _RefugeCheckFailed as exc:
                # Observations may overlap Safety's polling. Do not blame the camp if danger arrived.
                check(state.refresh_status(ex.client, max_age_s=0))
                _refuge_cooldowns(state, scope[0])[center] = monotonic() + _REFUGE_RETRY_S
                card_hit("C-869", f"营地入口预检失败，原址冷却 300 秒：{exc}")
                raise
            passage = plan[0]
            with closing(self._enter(ex, state, camp, center, check, plan)) as entry_steps:
                for step in entry_steps:
                    receipt = step["result"]
                    if isinstance(receipt, dict) and receipt.get("interrupted_by") == "hurt":
                        threat = _REFUGE_HURT
                        yield step
                        raise Replan(threat) from ApiError("interrupted", "hurt", {**receipt, "cause": "hurt"})
                    yield step
        except (Replan, ApiError, GeneratorExit) as exc:
            # Safety can close the generator at a yield before the next route check.
            if not threat:
                _, detail = failure(exc)
                if detail.get("cause") == "hurt" or detail.get("interrupted_by") == "hurt":
                    threat = _REFUGE_HURT
                else:
                    status = state.snapshot()
                    if _shelter_scope(state, status) == scope:
                        reason = observed_threat(status)
                        if eligible_for_backoff(status, reason):
                            threat = reason
            if threat:
                _record_refuge_threat(state, scope[0], center, threat)
            raise

    def _enter(self, ex: "Executor", state: "State", camp: dict, center: Cell, check, plan):
        passage, threshold, shell, door, existing_plug, plug = plan
        inner, entry, outer = passage
        st = state.refresh_status(ex.client, max_age_s=0)
        check(st)
        here = block_cell(st["pos"])
        cx, cy, cz = center
        inside = here[1] == cy and max(abs(here[0] - cx), abs(here[2] - cz)) <= 1
        if not inside and here != entry:
            # Segment toward a known safe landing, without detouring into water recovery.
            target = _foot_center(outer)
            try:
                yield from move_segmented(ex, state, target, max_hops=7, deadline=monotonic() + 22,
                                          rng=0, shore_on_wet=False, reached=check)
            except (NoObservedWaypoint, SegmentedRouteLimit):
                st = state.refresh_status(ex.client, max_age_s=0)
                check(st)
                current = feet_pos(st)
                if (abs(target[1] - current[1]) > 6 or math.dist(current, target) > DIRECT_SEGMENT_RETRY_RANGE
                        or is_hop_cluster_blocked(state, outer, dimension="overworld")
                        or not _exit_cell_is_dry(ex, outer, reason="camp_refuge_direct_retry")):
                    raise
                from ..loop.wood_migration import Waterline

                waterline = Waterline(ex, state, "overworld", radius=math.ceil(DIRECT_SEGMENT_RETRY_RANGE) + 1)
                if waterline.toward(current, target) is not None:
                    raise
                card_hit("C-905", "营地门外分段受阻，尝试一次干地近距有界直达")
                result = ex.move_to(pos=target, rng=0, timeout=8.0, retries=0, stop_on=STOP_ON,
                                    avoid_recent_stalls=True)
                yield rec("move_to", result, pos=target, reason="camp_refuge_direct_retry")
                check_receipt(result)
                st = state.refresh_status(ex.client, max_age_s=0)
                check(st)
                if math.dist(feet_pos(st), target) > 0.18:
                    raise Replan("未确认有界直达已到营地门外")
            else:
                check(state.snapshot())
        if existing_plug and not inside:
            for cell, material in zip(reversed(threshold), reversed(existing_plug)):
                st = _require_dry_settled(ex, state, check)
                before = observe_block(ex, cell, force=True)
                if (block_cell(st["pos"]) != outer or _refuge_plug_at(before, cell) != material
                        or not _shelter_reachable(ex, st, cell, reach=DIG_EYE_REACH, reject_waterlogged=True)):
                    raise Replan("未从营地门外确认可安全拆除临时封口")
                card_hit("C-744", "从营地门外拆除上次留下的临时封口")
                receipt = ex.dig(list(cell), collect=False, stop_on=("hurt", "death"))
                yield rec("dig", receipt, pos=list(cell), reason="camp_shelter_unplug")
                check_receipt(receipt)
                after = observe_block(ex, cell, force=True)
                if bare(after.get("name")) not in AIR or matches_fluid(after):
                    raise Replan("未确认营地临时封口拆除")
        if door and not inside:
            if here != entry:
                yield from _switch_shelter_door(ex, state, entry, outer, door, opened=True, check=check)
            yield from _cross_open_door(ex, state, passage[::-1], door, check=check)
        else:
            if not inside:
                yield from _walk_exit_cell(ex, state, entry, check=check)
                check(state.snapshot())
            yield from _walk_exit_cell(ex, state, inner, check=check)
        check(state.snapshot())
        info = {
            "kind": _REFUGE_KIND, "dim": "overworld", "pos": _foot_center(inner), "center": center,
            "cap": (inner[0], inner[1] + 2, inner[2]), "exit_cells": (entry, outer),
            "exit_plan": {"passage": passage, "threshold": threshold, "seal_cells": shell, "door": door, "plug": plug},
            "work_stations": {},
        }
        # Retain the way out if Safety interrupts while the door or plug is closing.
        state.set_sealed_shelter({**info, "opening": True, "dawn_exit": False})
        if door:
            yield from _switch_shelter_door(ex, state, entry, inner, door, opened=False, check=check)
        else:
            for cell in reversed(threshold):
                st = state.refresh_status(ex.client, max_age_s=0)
                check(st)
                block = observe_block(ex, cell, force=True)
                if (block_cell(st["pos"]) != inner or bare(block.get("name")) not in AIR or matches_fluid(block)
                        or not _placement_reachable(ex, st, cell)):
                    raise Replan("未从室内确认可封闭营地门洞")
                yield from place_block(ex, state, plug, cell)
            card_hit("C-472", "无门营地从室内用可徒手拆除的方块封口")
        st = state.refresh_status(ex.client, max_age_s=0)
        check(st)
        if block_cell(st["pos"]) != inner or not spawn_shelter_seals_intact(ex, info, force=True):
            raise Replan("未确认角色在完整封闭的营地内")
        info["entered_at"] = monotonic()
        for kind in ("crafting_table", "furnace"):
            if (pos := camp.get(kind)) is not None:
                cell = block_cell(pos)
                if (cell[1] == cy and max(abs(cell[0] - cx), abs(cell[2] - cz)) <= 1
                        and bare(observe_block(ex, cell, force=True).get("name")) == kind
                        and _shelter_reachable(ex, st, cell, reach=STATION_EYE_REACH)):
                    info["work_stations"][kind] = cell
        state.set_sealed_shelter(info)
        card_hit("C-472", "已确认营地室内落脚及完整封口，转入夜间室内作业")

    def verify_done(self, state: "State", before_counts=None) -> str:
        info = state.get_sealed_shelter()
        return "" if info and info.get("kind") == _REFUGE_KIND and state.is_in_sealed_shelter() else "未确认回营封口"
