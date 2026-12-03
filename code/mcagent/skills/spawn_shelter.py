"""出生点保护区外缘 Tier 1 圆石防爆避难所与下界门 3×3 圆石碉堡 L3 技能（docs/15）。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
import math
from time import monotonic
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..client import ApiError, Client
from ..runtime import EnvBlocked, Replan
from .base import Param, Skill, failure, rec
from .camp_plan import record_protected_cell, state_dim, state_snap
from .field import place_block, scan_blocks, settle_local_status
from .items import AIR, NAV_FAIL_CODES, PASSABLE_COVER, bare
from .nav import NavRouteBlocked, escape_water_to_dry_shore, move_segmented, overlaps_player_aabb
from .nav_control import available as control_available
from .observations import observe_block, refresh_inventory
from .registry import register
from .shelter_site import (
    Cell,
    DoorDirection,
    ShelterTerrainBlocked,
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
from .shelter_terrain import needs_dry_state, point_block_or_empty, section_blocks
from .sightline import (
    DIG_EYE_REACH, STATION_EYE_REACH, Point3, block_cell, can_see_block, eye_to_block_dist, feet_pos, sight_envelope,
)
from .world_memo import BED_BLOCKS, memo_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

_BLAST_BLOCKS: tuple[str, ...] = ("cobblestone", "cobbled_deepslate", "stone_bricks", "blackstone")
_DOORS: tuple[str, ...] = ("oak_door", "spruce_door", "birch_door", "jungle_door", "acacia_door",
                           "dark_oak_door", "mangrove_door", "cherry_door", "bamboo_door", "pale_oak_door")
_BED_SET: frozenset[str] = frozenset(BED_BLOCKS)
_MIN_SHELTER_COBBLE, _MIN_BUNKER_COBBLE = 36, 20
_MIN_SHELTER_Y = 55
_UNREACHABLE_MOVES = frozenset({"timeout", "stalled", "path_not_found"})
_LOCAL_CELL_FAILURES = _UNREACHABLE_MOVES | {"place_failed", "blocked_by_self", "occupied", "no_support"}
_SITE_MOVE_FAILURES = _UNREACHABLE_MOVES.union(NAV_FAIL_CODES)
_SITE_MOVE_TIMEOUT_S = 12.0
_SITE_RETRY_S = 120.0
_SITE_RETRY_DIST = 6.0
_SITE_SEARCH_ATTEMPTS = 3
_SITE_SEARCH_PAUSE_S = 60.0
_SITE_SEARCH_PAUSE_DIST = 12.0
_SITE_SEARCH_PAUSE_REASON = "此接近区域的避难所地基选址暂挂"
_TERRAIN_PAUSE_DIST = 24
_TERRAIN_PAUSE_REASON = "此区域未找到可用避难所地基，暂缓重扫"
_SITE_SEARCH_FAILED = "多个避难所地基不可达或无法试放"
_PROBE_PASSABLE = AIR | PASSABLE_COVER
_NO_COLLECT_COVER = frozenset({
    "leaf_litter", "short_grass", "tall_grass", "short_dry_grass", "tall_dry_grass",
    "fern", "large_fern",
})
_SiteFailure = tuple[float, Cell, Point3]


class _ShelterSiteUnreachable(Replan):
    """Failed to approach the site or repeatedly failed to reach its construction cells."""


class _ShelterSiteApproachBlocked(_ShelterSiteUnreachable):
    """The site could not be reached for its first trial placement."""


@dataclass(frozen=True)
class _SiteSearchPause:
    scope: tuple
    departure: Point3
    retry_at: float


@dataclass
class _SiteMoves:
    consecutive_failures: int = 0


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
        (until for until, _, start in failed_sites if until > now and math.dist(start, departure) < _SITE_RETRY_DIST),
        default=math.inf,
    )
    state._shelter_site_search_pause = _SiteSearchPause(scope, departure, min(now + _SITE_SEARCH_PAUSE_S, expires_at))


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


def _dry_grounded(st: Mapping[str, Any]) -> bool:
    return (
        st.get("ready") is not False and st.get("alive") is not False
        and st.get("on_ground") is True
        and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle"))
    )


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
    _site_failure_log(state, scope).append((monotonic() + _SITE_RETRY_S, center, origin))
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


def _shift_placement_stance(ex: "Executor", state: "State", st: dict, cell: Cell, reach: float):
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
        if (shelter_exit_cell_is_dry(read, block_cell(point))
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
        code = _cell_failure_code(exc)
        if code not in _SITE_MOVE_FAILURES or failure(exc)[1].get("dimension_changed"):
            raise
        _check_site_world(state, state.refresh_status(ex.client, max_age_s=0), scope)
        yield rec("shelter_approach_blocked", pos=dest, error_code=code)
        return False
    yield rec("move_to", result, pos=dest, target=list(cell), reason="shelter_placement_stance")
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("避难所施工站位短移被打断或切换维度")
    after = state.refresh_status(ex.client, max_age_s=0)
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
):
    st = state.refresh_status(ex.client, max_age_s=0)
    if st.get("in_water") or st.get("submerged"):
        if not (yield from escape_water_to_dry_shore(ex, state)):
            return False
        st = state.refresh_status(ex.client, max_age_s=0)
    if avoid_overlap:
        if _placement_reachable(ex, st, cell, reach=reach):
            return True
        if not _dry_grounded(st):
            return False
        if eye_to_block_dist(st, cell) <= reach + 2.0 or overlaps_player_aabb(feet_pos(st), cell):
            return (yield from _shift_placement_stance(ex, state, st, cell, reach))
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
        yield from move_segmented(ex, state, dest, rng=2)
    except NavRouteBlocked as exc:
        yield rec("shelter_approach_blocked", pos=dest, error_code=failure(exc)[0])
        if moves is not None:
            moves.consecutive_failures += 1
            if moves.consecutive_failures >= 3:
                raise _ShelterSiteUnreachable("连续三次无法到达避难所施工点") from exc
        return False
    if avoid_overlap:
        st = state.refresh_status(ex.client, max_age_s=0)
        if not _placement_reachable(ex, st, cell, reach=reach):
            if _dry_grounded(st):
                return (yield from _shift_placement_stance(ex, state, st, cell, reach))
            return False
    if moves is not None:
        moves.consecutive_failures = 0
    return True


def _clear_if_needed(
    ex: "Executor", state: "State", cell: tuple[int, int, int], *,
    skip_names: frozenset[str] = frozenset(), moves: Optional[_SiteMoves] = None,
    in_place: bool = False,
):
    bname = bare(_shelter_block(ex, cell, reason="shelter_clear_target").get("name"))
    if not bname or bname in AIR or bname in skip_names:
        return True
    if bname in ("bedrock", "obsidian", "nether_portal", "water", "lava", "flowing_water", "flowing_lava"):
        return False
    if not in_place and not (yield from _approach_cell(ex, state, cell, reach=DIG_EYE_REACH, moves=moves)):
        return False
    # 削平得到的泥土等仍供垫基；仅施工净空里的落叶、草和树叶不主动拾取。
    collect = bname not in _NO_COLLECT_COVER and not bname.endswith("_leaves")
    if not collect:
        # Dig eligibility is an action guard, not the registry's static metadata.
        current = observe_block(ex, cell, force=True)
        current_name = bare(current.get("name"))
        if current_name in AIR:
            return True
        if current_name != bname or current.get("diggable") is False:
            return False
        card_hit("C-276", "施工清除落叶、树叶或草，不主动拾取")
    target = list(cell)
    try:
        receipt = ex.dig(target, collect=collect, stop_on=("hurt", "death"))
    except Replan as exc:
        code = _cell_failure_code(exc)
        if code not in _LOCAL_CELL_FAILURES:
            raise
        yield rec("dig", pos=target, error_code=code)
        return False
    yield rec("dig", receipt, pos=target)
    if cause := receipt.get("interrupted_by"):
        raise Replan(f"避难所清障中断：{cause}") from ApiError("interrupted", extra=receipt)
    return collect or bare(_shelter_block(ex, cell, force=True, reason="shelter_dig_result").get("name")) in AIR


def _place_structural(
    ex: "Executor", state: "State", cell: tuple[int, int, int], item: str, *,
    memo: Any, dim: str, moves: Optional[_SiteMoves] = None,
    probe: bool = False,
):
    if probe:
        st = state.refresh_status(ex.client, max_age_s=0)
        px, py, pz = block_cell(st.get("pos"))
        if cell[0] == px and cell[2] == pz and abs(cell[1] - py) <= 1:
            return False
        if not _placement_reachable(ex, st, cell):
            return False
    cur_name = bare(_shelter_block(ex, cell, reason="shelter_place_target").get("name"))
    if cur_name == bare(item) or cur_name in _BLAST_BLOCKS:
        return not probe
    if cur_name and cur_name not in AIR:
        if is_clearable_cover(cur_name):
            if not (yield from _clear_if_needed(ex, state, cell, moves=moves, in_place=probe)):
                return False
        else:
            return False
    if state.count(item) < 1:
        return False
    if not probe and not (yield from _approach_cell(ex, state, cell, avoid_overlap=True, moves=moves)):
        return False
    if probe and cur_name not in AIR and not _placement_reachable(ex, state.refresh_status(ex.client, max_age_s=0), cell):
        return False
    try:
        yield from place_block(ex, state, item, cell)
        return True
    except Replan as exc:
        code = _cell_failure_code(exc)
        if code == "protected_region":
            record_protected_cell(cell, memo, dim)
            raise
        if code not in _LOCAL_CELL_FAILURES:
            raise
        if code == "blocked_by_self":
            card_hit("C-248", "放置阶段再次重叠，保留已放块，仅记当前施工格失败")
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


def _exit_position(ex: "Executor", state: "State") -> Sequence[float]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if (not st.get("pos") or not st.get("on_ground") or st.get("ready") is False
            or st.get("alive") is False or st.get("in_water") or st.get("submerged") or st.get("in_lava")
            or state_dim(state) != "overworld"):
        raise Replan("避难所出口验证时没有干燥的主世界落脚站位")
    return st["pos"]


def _exit_cell_is_dry(ex: "Executor", cell: Cell, *, reason: str) -> bool:
    read = shelter_block_reader(ex, shelter_stance_cells(cell), force=True, reason=reason)
    return shelter_exit_cell_is_dry(read, cell)


def _walk_exit_cell(ex: "Executor", state: "State", cell: Cell):
    if not _exit_cell_is_dry(ex, cell, reason="shelter_exit_walk_stance"):
        raise Replan(f"避难所通道格 {cell} 没有干燥净空或实底")
    x, y, z = cell
    target = [x + 0.5, y, z + 0.5]
    before = _exit_position(ex, state)
    if math.dist(before, target) > 0.15:
        result = ex.move_to(pos=target, rng=0, timeout=6, retries=0)
        yield rec("move_to", result, pos=target, reason="shelter_exit_walk")
        if math.dist(_exit_position(ex, state), target) > 0.18:
            raise Replan(f"避难所通道未实际走到 {cell}")


def _switch_shelter_door(ex: "Executor", state: "State", threshold: Cell, stance: Cell, door: str, *, opened: bool):
    pos = _exit_position(ex, state)
    x, y, z = threshold
    upper = (x, y + 1, z)
    if block_cell(pos) != stance or not _shelter_reachable(ex, state_snap(state), upper, reach=STATION_EYE_REACH):
        raise Replan(f"无法从站位 {stance} 操作避难所门 {threshold}")

    # §3.4, not the section palette, reports whether the installed halves are open.
    read = partial(observe_block, ex, force=True)
    current = shelter_door_open(read, threshold, door)
    if current is opened:
        return
    if current is None:
        raise Replan(f"避难所门 {threshold} 两半状态未确认")
    result = ex.interact(pos=list(upper))
    yield rec("interact", result, pos=list(threshold), stance=list(stance), reason="shelter_door", opened=opened)
    if shelter_door_open(read, threshold, door) is not opened:
        raise Replan(f"避难所门 {threshold} 未{'打开' if opened else '关上'}")


def _cross_open_door(ex: "Executor", state: "State", passage: tuple[Cell, Cell, Cell], door: str):
    start, threshold, end = passage
    pos = _exit_position(ex, state)
    if block_cell(pos) != start:
        raise Replan(f"避难所门 {threshold} 缺少起始站位 {start}")
    read = shelter_block_reader(
        ex, (at for cell in passage for at in shelter_stance_cells(cell)),
        force=True, reason="shelter_door_passage",
    )
    if not all(shelter_exit_cell_is_dry(read, cell, open_door=door if cell == threshold else "")
               for cell in passage):
        raise Replan(f"避难所门 {threshold} 通道状态变化")
    target = [end[0] + 0.5, end[1], end[2] + 0.5]
    before = list(pos)
    # An open door still has a full-height collision shape. Use bounded, sneaking
    # control across the inspected straight passage rather than targeting it with A*.
    for _ in range(8):
        dx, dz = target[0] - pos[0], target[2] - pos[2]
        distance = math.hypot(dx, dz)
        result = ex.control(forward=True, sneak=True, yaw=math.atan2(-dx, -dz),
                            ms=min(350, max(80, int(distance * 700))))
        yield rec("control", result, pos=target, door=list(threshold), reason="shelter_exit_walk")
        if result.get("interrupted_by"):
            raise Replan("穿越避难所门时移动被中断") from ApiError("interrupted", str(result["interrupted_by"]))
        after = _exit_position(ex, state)
        if math.dist(after, target) <= 0.18:
            yield rec("shelter_exit_verified", door=list(threshold), start=before, end=list(after))
            return
        if block_cell(after) not in passage or math.dist(after, target) >= math.dist(pos, target) - 0.03:
            break
        pos = after
    raise Replan(f"未实际通过避难所门 {threshold} 到达 {end}")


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
    # The optional resume implementation supplies the readiness check.
    ready = globals().get("near_complete_shelter_ready")
    return ready is not None and ready(state)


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
        if dim not in ("overworld", "the_nether"):
            return f"维度 {dim} 不支持避难所建造"
        min_req = _MIN_BUNKER_COBBLE if dim == "the_nether" else _MIN_SHELTER_COBBLE
        if _blast_block_count(state) < min_req:
            return f"防爆建材不足（需至少 {min_req} 块圆石/深板岩/黑石）"
        if dim == "overworld":
            pos = st.get("pos")
            if isinstance(pos, Sequence) and len(pos) >= 2:
                try:
                    if float(pos[1]) < _MIN_SHELTER_Y:
                        return f"主世界建造避难所需 Y >= {_MIN_SHELTER_Y}"
                except (TypeError, ValueError):
                    pass
            camp = memo_for(state).get_camp(dimension=dim)
            if isinstance(camp, Mapping) and int(camp.get("shelter_tier", 0)) >= 1:
                return "主世界已建成 Tier 1 或更高等级的避难所"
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
            return dim == "the_nether"
        return mode == "tier1_shelter" and dim == "overworld"

    def run(self, ex: "Executor", state: "State"):
        self._build_result: Optional[dict[str, Any]] = None
        st = state.refresh_status(ex.client, max_age_s=0)
        if st.get("ready") is False or st.get("alive") is False:
            raise Replan("世界未就绪或角色未存活，停止建造避难所")
        dim, memo = state_dim(state), memo_for(state)
        if self.args["mode"] == "nether_bunker":
            if dim != "the_nether":
                raise Replan("nether_bunker 模式仅在下界执行")
            self._build_result = yield from build_nether_bunker_flow(ex, state, memo, skill_name=self.name)
            return
        if dim != "overworld":
            raise Replan("tier1_shelter 模式仅在主世界执行")
        if self.near_complete_only and not near_complete_shelter_offer(state):
            raise Replan("近完工避难所已不可续建")
        if _terrain_scan_paused(state, st):
            raise Replan(_TERRAIN_PAUSE_REASON)

        scope = _shelter_scope(state, st)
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
        excluded: set[Cell] = set()
        failed_sites = _site_failure_log(state, scope)
        for _ in range(attempts):
            st = state.snapshot()
            _check_site_world(state, st, scope)
            now, origin = monotonic(), feet_pos(st)
            failed_sites[:] = [row for row in failed_sites if row[0] > now]
            blocked = {center for _, center, start in failed_sites if math.dist(start, origin) < _SITE_RETRY_DIST}
            try:
                if self.near_complete_only:
                    raise Replan("近完工续建不允许重新选址")
                self.started_new_tier1 = True
                site = select_shelter_site(ex, state, dim, excluded=excluded | blocked)
            except EnvBlocked as exc:
                if isinstance(exc, ShelterTerrainBlocked):
                    _check_site_world(state, state.snapshot(), scope)
                    state._shelter_terrain_pause = _SiteSearchPause(scope, exc.origin, monotonic() + exc.retry_after_s)
                    card_hit("C-499", "已加载地形无可用地基，暂缓同区重扫")
                elif blocked or pause is not None:
                    _check_site_world(state, state.refresh_status(ex.client, max_age_s=0), scope)
                    _pause_site_search(state, scope, departure, failed_sites)
                    card_hit("C-264", "地基扫描耗尽，同接近区域暂挂")
                    raise Replan(str(exc)) from exc
                raise
            center = site["center"]
            try:
                self._build_result = yield from self._build_tier1_site(ex, state, memo, dim, site, scope)
            except _ShelterSiteUnreachable as exc:
                if isinstance(exc, _ShelterSiteApproachBlocked):
                    approach_failures += 1
                yield rec("unreachable_site_skip", pos=list(center))
            except Replan as exc:
                if _cell_failure_code(exc) != "protected_region":
                    raise
                record_protected_cell(center, memo, dim)
                yield rec("protected_region_skip", pos=list(center))
            if self._build_result is not None:
                return
            excluded.add(center)
        if approach_failures == attempts:
            _check_site_world(state, state.snapshot(), scope)
            _pause_site_search(state, scope, departure, failed_sites)
            card_hit("C-264", "本轮地基均无法接近试放，同接近区域暂挂")
        if pause is not None or failed_sites:
            raise Replan(_SITE_SEARCH_FAILED)
        raise EnvBlocked(
            _SITE_SEARCH_FAILED, missing_predicate="shelter_flat_site",
            searched_volume="出生点外缘环带", wake_on="chunk_moved",
        )

    def _build_tier1_site(self, ex: "Executor", state: "State", memo: Any, dim: str, site: dict[str, Any], scope: tuple):
        center = site["center"]
        read = shelter_block_reader(ex, shelter_exit_cells(center), dimension=dim, force=True,
                                    reason="shelter_exit_directions")
        directions = shelter_door_directions(read, center)
        direction = next(directions, None)
        if direction is None:
            yield rec("shelter_exit_blocked", pos=list(center))
            return None
        bp = shelter_blueprint(*center, direction=direction)
        inner, threshold, outer = passage = shelter_passage(center, direction)
        refresh_inventory(ex, state)
        door = next((item for item in _DOORS if state.count(item)), "") if control_available(ex) else ""
        bypass = next(directions, None) if door else None
        bypass_passage = shelter_passage(center, bypass) if bypass is not None else ()
        moves = _SiteMoves()
        clear = partial(_clear_if_needed, moves=moves)
        place = partial(_place_structural, moves=moves)
        pad_set = set(site["pad_cells"])
        trim_set = set(site["trim_cells"])
        probe_cells = [
            c for c in bp["wall_cells"]
            if c[1] == center[1] and (c[0], c[1] - 1, c[2]) not in pad_set and c not in trim_set
            and (not bypass_passage or c != bypass_passage[1])
        ]
        st = state.refresh_status(ex.client, max_age_s=0)
        _check_site_world(state, st, scope)
        if not any(_placement_reachable(ex, st, cell) for cell in probe_cells):
            stand = min(
                (c for c in site["stand_cells"] if any(
                    probe != c and eye_to_block_dist((c[0] + 0.5, c[1], c[2] + 0.5), probe) <= STATION_EYE_REACH
                    for probe in probe_cells
                )),
                key=lambda c: (math.dist(c, center), eye_to_block_dist(st, c)),
                default=None,
            )
            if stand is None:
                return None
            st = yield from _approach_site(ex, state, st, scope, center, stand)

        # Only probe in place. Confirm placement before earthwork or camp registration.
        for probe_cell in probe_cells:
            if not _placement_reachable(ex, st, probe_cell):
                continue
            blk = _pick_blast_block(ex, state)
            if blk is None:
                raise Replan("防爆建材已耗尽")
            if (yield from place(ex, state, probe_cell, blk, memo=memo, dim=dim, probe=True)):
                break
        else:
            return None

        # Only re-read planned cuts that intersect the rotated shell. A wall
        # finished during an earlier attempt can look like a terrain bump.
        structural_cells = set(bp["wall_cells"]).union(bp["roof_cells"])
        skip_cells = [probe_cell]
        cuts = [c for c in (*site["foliage_cells"], *site["trim_cells"]) if c in structural_cells]
        read = shelter_block_reader(
            ex, cuts, dimension=dim, force=True, needs_state=None, reason="shelter_structure_before_earthwork",
        )
        for cell in cuts:
            name = bare(read(cell).get("name"))
            if not name:
                raise Replan(f"整地前未能确认避难所结构格 {cell}")
            if name in _BLAST_BLOCKS:
                skip_cells.append(cell)
        if len(skip_cells) > 1:
            card_hit("C-271", "新建整地保留本蓝图已核验的防爆结构格")

        # 用已验证的方案整平；实际挖/放动作仍逐格复核。
        earthwork = yield from level_shelter_footprint(
            ex, state, center, memo=memo, dim=dim, clear_fn=clear, place_fn=place,
            site_eval=site, skip_cells=skip_cells,
        )
        if earthwork["padded"] < len(pad_set):
            card_hit("C-248", "地基垫格未全部确认，候选不进入砌墙验收")
            return None
        placed = 1
        # 再清室内净空（保证中心与箱顶均为 AIR），随后砌墙封顶
        skip_keep = frozenset({"chest", "furnace", "crafting_table", "torch"}) | _BED_SET
        for dx, dz, dy in ((dx, dz, dy) for dx in (-1, 0, 1) for dz in (-1, 0, 1) for dy in (0, 1)):
            yield from clear(ex, state, (center[0] + dx, center[1] + dy, center[2] + dz), skip_names=skip_keep)

        installed_door = ""
        if bypass_passage:
            # Test the first opening before closing any of the bypass wall. If
            # placement or interaction leaves an unusable door, the bypass remains.
            for cell in (*bypass_passage, *reversed(bypass_passage[:2]), inner):
                yield from _walk_exit_cell(ex, state, cell)
            if not _exit_cell_is_dry(ex, threshold, reason="shelter_door_space"):
                raise Replan(f"避难所门洞 {threshold} 已被占用")
            if (yield from place(ex, state, threshold, door, memo=memo, dim=dim)):
                yield from _switch_shelter_door(ex, state, threshold, inner, door, opened=True)
                installed_door = door
            elif not _exit_cell_is_dry(ex, threshold, reason="shelter_door_failed_placement"):
                raise Replan(f"避难所门安装失败且门洞 {threshold} 不再畅通")

        # Keep the bypass unbuilt until the installed door is known to pass.
        if installed_door:
            yield from _cross_open_door(ex, state, passage, installed_door)
            yield from _cross_open_door(ex, state, passage[::-1], installed_door)

        # Work the corners before the neighboring side blocks hide them, and
        # close the roof from the perimeter inward to preserve sightlines.
        cx, _, cz = center

        def outside_first(c: Cell) -> int:
            return -abs(c[0] - cx) - abs(c[2] - cz)

        walls = sorted(bp["wall_cells"], key=lambda c: (c[1], outside_first(c)))
        roof = sorted(bp["roof_cells"], key=outside_first)
        for cell in (*walls, *roof):
            if cell == probe_cell:
                continue
            if (blk := _pick_blast_block(ex, state)) is None:
                break
            if (yield from place(ex, state, cell, blk, memo=memo, dim=dim)):
                placed += 1
        required = len(bp["wall_cells"]) + len(bp["roof_cells"])
        if placed < required:
            raise Replan(f"避难所未完成：仅确认 {placed}/{required} 个墙体与屋顶格")
        placed_chests, placed_stations = yield from _place_shelter_facilities(
            ex, state, bp, dim, memo, clear=clear, place=place,
        )
        yield from _walk_exit_cell(ex, state, inner)
        if installed_door:
            yield from _cross_open_door(ex, state, passage, installed_door)
            yield from _switch_shelter_door(ex, state, threshold, outer, installed_door, opened=False)
            yield from _switch_shelter_door(ex, state, threshold, outer, installed_door, opened=True)
            yield from _cross_open_door(ex, state, passage[::-1], installed_door)
            yield from _cross_open_door(ex, state, passage, installed_door)
            yield from _switch_shelter_door(ex, state, threshold, outer, installed_door, opened=False)
        else:
            start = list(state.pos)
            yield from _walk_exit_cell(ex, state, threshold)
            yield from _walk_exit_cell(ex, state, outer)
            yield rec("shelter_exit_verified", door=list(threshold), start=start, end=list(state.pos))

        tier = 2 if len(placed_chests) >= 3 else 1
        memo.set_camp(list(center), dimension=dim, chests=placed_chests or None,
                      shelter_tier=tier, mine_entry=list(bp["mine_entry"]), **placed_stations)
        return {"mode": "tier1_shelter", "center": list(center), "placed": placed,
                "shelter_tier": tier, "chests": placed_chests, "mine_entry": list(bp["mine_entry"])}

    def verify_done(self, state: "State", before_counts: Optional[dict[str, int]] = None) -> str:
        dim = "the_nether" if self.args["mode"] == "nether_bunker" else "overworld"
        camp = memo_for(state).get_camp(dimension=dim)
        res = getattr(self, "_build_result", None)
        if not isinstance(res, Mapping) or res.get("mode") != self.args["mode"]:
            return "尚未完成避难所建造流程"
        if not isinstance(camp, Mapping) or int(camp.get("shelter_tier", 0)) < 1:
            return "世界记忆未确认避难所等级升级至 Tier 1+"
        return ""
