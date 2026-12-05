"""L2 战术原语：`move_to` 被拒之后的手动兜底与脱困策略。

这三段序列先在 `probe --pathfinding --manual-only` 里真机跑通（本地 1.21.11 靶场，
见 docs/06 2026-11-14 01:33），再原样搬到这里；probe 现在直接导入本文件做验收，
所以"测过的"和"上场的"是同一份代码。

每个原语都是生成器：**每发一个阻塞动作 yield 一条记录**。L3 技能用 `yield from` 组合，
probe 用 `for rec in ...` 收集证据。它们不进注册表，模型选不到。

要挖/要放哪些格由调用方给出，且**必须来自当场观察**（`find_blocks` / `get_block`），
不能是模型给的数字。原语只负责把这串格子安全地做完。
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Callable, Generator, Iterator, Optional, Sequence
from time import monotonic, sleep

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Fatal, Replan
from . import nav_control
from .action_cell_backoff import attempt_cell_action, cell_action_blocked
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .furnace_lease import has_active_furnace_lease
from .items import (
    AIR,
    AXE_ORDER,
    NAV_FAIL_CODES,
    PASSABLE_COVER,
    PICKAXE_ORDER,
    PLACEABLE_BLOCKS,
    bare,
    is_clear_space,
    is_safe_solid_floor,
    pick_placeable,
    total_placeable,
)
from .mining import SOLID_SUPPORT, MiningToolUnavailable
from .observations import fire_landing_blocked, observe_block, refresh_inventory
from .ore_ledger import DIAMOND_OR_BETTER_PICK_ORDER, required_picks_for_ore
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist
from .terrain_scan import (
    OCCLUDED, WATERLOGGABLE_OR_SNOW_PROPS, has_terrain_view, section_names, terrain_block, terrain_blocks,
)
from .voxel_cache import get_block_snapshot, voxel_cache_for

if TYPE_CHECKING:
    from ..runtime import Executor, State

Pos = Sequence[float]

#: 离待放格中心超过这个距离就先走近一步（真机实测值，改之前先重跑 probe）
PLACE_REACH = 3.5
#: 玩家水平半宽 0.3 + 半格 0.5，再留一点余量：小于它说明人和这一格水平重叠
SELF_OVERLAP = 0.81
PLAYER_HEIGHT = 1.8


def overlaps_player_aabb(player_pos: Pos, block_pos: Pos) -> bool:
    """Test a full block against the standing player's box, with horizontal margin."""
    px, py, pz = player_pos
    bx, by, bz = block_pos
    return (
        abs(px - (bx + 0.5)) < SELF_OVERLAP
        and abs(pz - (bz + 0.5)) < SELF_OVERLAP
        and py < by + 1.0
        and py + PLAYER_HEIGHT > by
    )


_CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))

#: 破拆时上方不能是重力或液体方块，否则会掉落伤害或淹没
_UNSAFE_ROOF_BLOCKS: frozenset[str] = frozenset({
    "water", "lava", "flowing_water", "flowing_lava", "bubble_column",
    "sand", "red_sand", "gravel", "suspicious_sand", "suspicious_gravel",
    "anvil", "chipped_anvil", "damaged_anvil", "pointed_dripstone",
})

#: 自动脱困绝不能破坏的方块（基岩、功能方块、黑曜石、容器、传送门、流体）
_FORBIDDEN_BREACH_BLOCKS: frozenset[str] = frozenset({
    "bedrock", "obsidian", "crying_obsidian",
    "crafting_table", "furnace", "blast_furnace", "smoker",
    "chest", "trapped_chest", "ender_chest", "barrel",
    "end_portal_frame", "spawner", "trial_spawner", "vault",
    "enchanting_table", "anvil", "chipped_anvil", "damaged_anvil",
    "brewing_stand", "beacon", "tnt", "reinforced_deepslate",
    "water", "lava", "flowing_water", "flowing_lava", "bubble_column",
    "fire", "soul_fire", "nether_portal", "end_portal", "end_gateway",
})

#: 无镐时也允许徒手挖掘的软方块
_SOFT_BREACH_BLOCKS: frozenset[str] = frozenset({
    "snow", "snow_block", "powder_snow", "cobweb", "dirt", "grass_block",
    "coarse_dirt", "rooted_dirt", "podzol", "mycelium", "mud",
    "muddy_mangrove_roots", "clay", "sand", "red_sand", "gravel",
    "soul_sand", "soul_soil", "moss_block", "pale_moss_block",
    "farmland", "dirt_path", "hay_block", "sweet_berry_bush",
})

_BRIDGE_GAP_BLOCKS: frozenset[str] = AIR | {"water", "flowing_water"}

_HOP_TIMEOUT_CODES = frozenset({"timeout", "read_timeout", "move_timeout", "stalled"})
_HOP_FAILURES = _HOP_TIMEOUT_CODES | frozenset(NAV_FAIL_CODES)
_HOP_BLACKLIST = "segmented_move"
_DRY_AIR = AIR - {"void_air"}
_WET_BLOCKS = frozenset({"water", "flowing_water", "bubble_column", "kelp", "kelp_plant", "seagrass", "tall_seagrass"})
_HOP_SUPPORT = SOLID_SUPPORT | frozenset(PLACEABLE_BLOCKS) | {
    "sand", "red_sand", "gravel", "podzol", "mycelium", "mud", "packed_mud",
    "bedrock", "obsidian", "blackstone", "basalt", "nether_bricks", "end_stone",
}
_SHORE_SUPPORT_TYPES = tuple(sorted(_HOP_SUPPORT))


class NavRouteBlocked(Replan):
    """Route cannot proceed. Safety preemption and session errors are not route failures."""

    def __init__(self, message: str, *, waypoint: Pos | None = None):
        super().__init__(message)
        self.waypoint = waypoint


class NoObservedWaypoint(NavRouteBlocked):
    """No initial intermediate stance; no movement attempt was spent."""


class SegmentedRouteLimit(NavRouteBlocked):
    """Segment budget or cluster cooldown stopped the route, not a safety veto."""


class UnsafeSegmentedRoute(NavRouteBlocked):
    """Do not retry this route by skipping the segmented planner's safety checks."""


def _nav_status(ex: "Executor", state: "State", previous: Optional[dict] = None) -> dict:
    st = state.refresh_status(ex.client, max_age_s=0)
    if (not st.get("pos") or st.get("ready") is False or st.get("alive") is False
            or (previous is not None and (previous.get("dimension"), previous.get("last_death")) !=
                (st.get("dimension"), st.get("last_death")))):
        raise Replan("导航期间角色状态或世界已变化")
    return st


def _wet(st: dict) -> bool:
    return bool(st.get("in_water") or st.get("submerged"))


def _wet_block(block: dict) -> bool:
    return (bare(block.get("name")) in _WET_BLOCKS
            or (block.get("properties") or {}).get("waterlogged") in (True, "true"))


def _hop_center(cell: tuple[int, int, int]) -> tuple[float, float, float]:
    x, y, z = cell
    return x + 0.5, y, z + 0.5


def _hop_cluster(pos: Pos) -> tuple[int, int, int]:
    x, y, z = block_cell(pos)
    return x // 4, y // 4, z // 4


def is_hop_cluster_blocked(state: "State", cell: Pos, *, dimension: str) -> bool:
    """Whether segmented navigation currently cools the cell's target cluster."""
    return voxel_cache_for(state).is_unreachable(_HOP_BLACKLIST, _hop_cluster(cell), dimension=dimension)


def _hop_stance(cell: tuple[int, int, int]) -> tuple[tuple[int, int, int], ...]:
    x, y, z = cell
    return cell, (x, y + 1, z), (x, y - 1, z)


def _dry_stance(
    blocks: dict, cell: tuple[int, int, int], *, shore: bool = False, support: frozenset[str] = _HOP_SUPPORT,
) -> bool:
    feet, head, floor = (blocks.get(p, {}) for p in _hop_stance(cell))
    return (bare(floor.get("name")) in support
            and not any(_wet_block(b) for b in (floor, feet, head))
            and all(bare(b.get("name")) in _DRY_AIR if shore else is_clear_space(b) for b in (feet, head)))


#: 放宽落脚时仍必须拒绝的流体/火格（普通实心地面不等于干地白名单）
_LANDING_HAZARD_BLOCKS = frozenset({
    "water", "flowing_water", "lava", "flowing_lava", "bubble_column",
    "fire", "soul_fire", "magma_block", "campfire", "soul_campfire",
})


def _landing_hazard(block: dict) -> bool:
    return _wet_block(block) or bare(block.get("name")) in _LANDING_HAZARD_BLOCKS


def _ordinary_stance(blocks: dict, cell: tuple[int, int, int]) -> bool:
    """放宽落脚：任何可用实心地面 + 净空脚/头，不要求干地白名单。"""
    feet, head, floor = (blocks.get(p, {}) for p in _hop_stance(cell))
    name = bare(floor.get("name"))
    info = BLOCK_TABLE.get(name) if name else None
    return (is_safe_solid_floor(floor) and (info is None or info.collision == "block")
            and is_clear_space(feet) and is_clear_space(head)
            and not any(_landing_hazard(b) for b in (floor, feet, head)))


def _relaxed_landing_ok(blocks: dict, cell: tuple[int, int, int]) -> bool:
    """精确到达：未读到的格子放行；已读到的落地格必须是实心地面，流体/火照旧拒绝。"""
    feet, head, floor = (blocks.get(p, {}) for p in _hop_stance(cell))
    if any(_landing_hazard(b) for b in (feet, head, floor)):
        return False
    if bare(floor.get("name")):
        return is_safe_solid_floor(floor)
    return True


def _stance_sections(ex, dim, candidates, *, reason):
    return section_names(ex.client, (p for cell in candidates for p in _hop_stance(cell)),
                         reason=reason, dimension=dim)


def _stand_waypoint(
    ex: "Executor", state: "State", dim: str, candidates: list[tuple[int, int, int]], *, shore: bool = False,
    support: frozenset[str] = _HOP_SUPPORT, names: Mapping[tuple[int, int, int], str] | None = None,
    reason: str = "沿分段走廊批量观察候选落点", relaxed: bool = False,
) -> Optional[Pos]:
    cache = voxel_cache_for(state)
    pending = [cell for cell in candidates
               if not cache.is_unreachable(_HOP_BLACKLIST, _hop_cluster(cell), dimension=dim)
               and not fire_landing_blocked(ex, state, cell, dim)]
    if names is None:
        names = _stance_sections(ex, dim, pending, reason=reason)
    if names:
        for cell in pending:
            feet, head, floor = _hop_stance(cell)
            if any(p in names and not (names[p] in _DRY_AIR if shore else is_clear_space(names[p]))
                   for p in (feet, head)):
                continue
            if (floor_name := names.get(floor)) and floor_name != OCCLUDED and floor_name not in support:
                continue
            blocks = terrain_blocks(
                ex.client, (feet, head, floor), names=names, reason=reason,
                dimension=dim, cache=cache, need_props=True, opaque=False,
            )
            if _dry_stance(blocks, cell, shore=shore, support=support):
                return _hop_center(cell)
    else:
        for start in range(0, len(pending), 8):
            group = pending[start:start + 8]
            blocks = terrain_blocks(
                ex.client, [p for cell in group for p in _hop_stance(cell)], names=names, dimension=dim,
                cache=cache, reason=reason,
            )
            for cell in group:
                if _dry_stance(blocks, cell, shore=shore, support=support):
                    return _hop_center(cell)
    if not relaxed:
        return None
    # 第二次从同一候选集里挑普通实心地面：不要求干地白名单，允许 1 格落差（走廊 grade 已带下落）。
    for start in range(0, len(pending), 8):
        group = pending[start:start + 8]
        blocks = terrain_blocks(
            ex.client, [p for cell in group for p in _hop_stance(cell)], names=names, dimension=dim,
            cache=cache, reason=reason,
        )
        for cell in group:
            if _ordinary_stance(blocks, cell):
                card_hit("C-1554", "分段近点无已观察干地，按普通实心地面+1格落差放行")
                return _hop_center(cell)
    return None


def _blacklist_hop(state: "State", dim: str, target: Pos, dest: Pos) -> None:
    cache = voxel_cache_for(state)
    for cluster in {_hop_cluster(target), _hop_cluster(dest)}:
        cache.mark_unreachable(_HOP_BLACKLIST, cluster, dimension=dim, ttl_s=180.0)


def _move_hop(ex: "Executor", state: "State", st: dict, target: Pos, *, dest: Pos,
              rng: float, timeout: float, reason: str, track_move_cells: bool = False) -> Generator[dict, None, dict]:
    dim = str(st.get("dimension") or "overworld")

    def move():
        return ex.move_to(pos=list(target), rng=rng, timeout=timeout, retries=0, avoid_recent_stalls=True)

    try:
        result = attempt_cell_action(state, "move_to", target, move) if track_move_cells else move()
    except Replan as err:
        code, _ = failure(err)
        if code not in _HOP_FAILURES or _is_preemption(err):
            raise
        if code in _HOP_TIMEOUT_CODES:
            _blacklist_hop(state, dim, target, dest)
        yield rec("move_to", pos=list(target), route_target=list(dest), reason=reason, timeout=timeout, error_code=code)
        raise NavRouteBlocked(str(err), waypoint=target) from err
    yield rec("move_to", result, pos=list(target), route_target=list(dest), reason=reason, timeout=timeout)
    if result.get("interrupted_by") or result.get("dimension_changed"):
        raise Replan("分段移动被打断或切换维度")
    after = _nav_status(ex, state, st)
    if math.dist(st["pos"], after["pos"]) < 0.1 and not result.get("partial"):
        _blacklist_hop(state, dim, target, dest)
        raise NavRouteBlocked(f"分段移动卡停: {target}", waypoint=target)
    if result.get("partial"):
        raise NavRouteBlocked(f"分段移动只到达了部分路程: {target}")
    return after


def escape_water_to_dry_shore(ex: "Executor", state: "State") -> Generator[dict, None, bool]:
    """Try one observed, dry landing within 8 blocks; leave harder rescues to Safety."""
    st = _nav_status(ex, state)
    if st.get("in_lava"):
        return False
    if not _wet(st):
        return True
    cur = st["pos"]
    dim = str(st.get("dimension") or "overworld")
    # §3.3: query exposed ground rather than enumerate the water volume.
    found = ex.client.find_blocks(types=list(_SHORE_SUPPORT_TYPES), radius=8, limit=500)
    candidates = []
    for block in found.get("blocks") or ():
        if _wet_block(block):
            continue
        x, y, z = block_cell(block["pos"])
        cell = (x, y + 1, z)
        if 0 <= cell[1] - cur[1] <= 6 and math.dist(cur, _hop_center(cell)) <= 8:
            candidates.append(cell)
    candidates.sort(key=lambda cell: math.dist(cur, _hop_center(cell)))
    target = _stand_waypoint(ex, state, dim, candidates, shore=True, reason="批量核验八格内候选干岸")
    if target is None:
        return False
    st = _nav_status(ex, state, st)
    if st.get("in_lava"):
        return False
    if not _wet(st):
        return True
    cur = st["pos"]
    if not 0 <= target[1] - cur[1] <= 6 or math.dist(cur, target) > 8:
        return False
    try:
        after = yield from _move_hop(ex, state, st, target, dest=target, rng=0, timeout=6.0, reason="dry_shore")
    except NavRouteBlocked:
        after = _nav_status(ex, state, st)
    return not _wet(after) and not after.get("in_lava") and block_cell(after["pos"]) == block_cell(target)


def _corridor_waypoints(cur: Pos, dest: Pos, limit: float, grade: tuple[int, int] = (-6, 6),
                        *, offsets: tuple[int, ...] = (0, -1, 1)) -> list[tuple[int, int, int]]:
    dx, dy, dz = (b - a for a, b in zip(cur, dest))
    dist = math.dist(cur, dest)
    scale = min(1.0, limit / dist, 6 / abs(dy) if dy else 1.0)
    ox, oz = (0, 1) if abs(dx) >= abs(dz) else (1, 0)
    candidates: dict[tuple[int, int, int], None] = {}
    for fraction in (1.0, 0.75, 0.5):
        x, y, z = block_cell((cur[0] + dx * scale * fraction, cur[1] + dy * scale * fraction,
                              cur[2] + dz * scale * fraction))
        for dy_off in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
            for off in offsets:
                cell = (x + off * ox, y + dy_off, z + off * oz)
                point = _hop_center(cell)
                if (grade[0] <= point[1] - cur[1] <= grade[1] and math.dist(point, cur) <= limit
                        and math.dist(point, dest) < dist - 0.5):
                    candidates[cell] = None
    return list(candidates)


def move_segmented(
    ex: "Executor", state: "State", dest: Pos, *, max_hop: float = 10.0, hop_timeout: float = 12.0,
    avoid_water: bool = True, rng: float = 1.0,
    max_hops: int | None = None, deadline: float | None = None, grade: tuple[int, int] = (-6, 6),
    shore_on_wet: bool = True,
    reached: Callable[[dict], bool] | None = None,
    track_move_cells: bool = False,
    widen_dry_corridor: bool = False,
    waypoint_allowed: Callable[[tuple[int, int, int]], bool] | None = None,
    relaxed_waypoints: bool = False,
) -> Generator[dict, None, dict]:
    """Bound each request, pick observed intermediate stances and recheck arrival (§4.1)."""
    if max_hop <= 0 or hop_timeout <= 0:
        raise ValueError("max_hop and hop_timeout must be positive")
    cell = block_cell(dest)
    # §4.1: integer X/Z refer to the center, including for precise movement.
    point = tuple(v + 0.5 if i != 1 and v == cell[i] else v for i, v in enumerate(dest))
    st = _nav_status(ex, state)
    if st.get("in_lava"):
        raise Replan("分段移动停止：身处岩浆，交由避险")
    if avoid_water and _wet(st):
        if not shore_on_wet or not (yield from escape_water_to_dry_shore(ex, state)):
            raise UnsafeSegmentedRoute("分段移动停止：未能登上 8 格内干岸")
        st = _nav_status(ex, state, st)
    dim = str(st.get("dimension") or "overworld")
    cache = voxel_cache_for(state)

    def arrived(pos: Pos) -> bool:
        if rng < 1:
            return math.dist(pos, point) <= 0.16
        return math.dist(pos, point) <= rng or math.dist(block_cell(pos), cell) <= rng

    hops = 0
    while not arrived(st["pos"]):
        cur = st["pos"]
        if (max_hops is not None and hops >= max_hops) or (deadline is not None and monotonic() >= deadline):
            raise SegmentedRouteLimit("分段移动耗尽路点或时间预算")
        if is_hop_cluster_blocked(state, cell, dimension=dim):
            raise SegmentedRouteLimit(f"分段目标格簇暂不可达: {cell}")
        limit = min(max_hop, 8.0 if _wet(st) else 10.0)
        distance = math.dist(cur, point)
        final = distance <= limit and grade[0] <= point[1] - cur[1] <= grade[1]
        if final:
            if waypoint_allowed is not None and not waypoint_allowed(cell):
                raise UnsafeSegmentedRoute(f"分段终点不在本次许可的干地路线内: {cell}")
            if track_move_cells and cell_action_blocked(state, "move_to", cell):
                message = f"分段终点 {cell} 移动格仍在退避"
                card_hit("C-783", message)
                raise NavRouteBlocked(message, waypoint=point) from ApiError("unreachable_recent", message)
            if fire_landing_blocked(ex, state, cell, dim):
                raise UnsafeSegmentedRoute(f"分段目标为近期火格: {cell}")
            if avoid_water:
                # A loose arrival vetoes fluid; a precise arrival also requires a safe floor material.
                blocks = terrain_blocks(
                    ex.client, _hop_stance(cell), cache=cache, dimension=dim,
                    reason="分段终点的脚格、头格与承重", opaque=rng >= 1,
                    need_props=WATERLOGGABLE_OR_SNOW_PROPS,
                )
                blocked = any(_wet_block(b) or bare(b.get("name")) in ("lava", "flowing_lava")
                              for b in blocks.values())
                if relaxed_waypoints:
                    # 放宽只豁免「没观察到干地/开窗几何」；水、岩浆、火读到照旧拒绝，未读到放行。
                    blocked = blocked or any(_landing_hazard(b) for b in blocks.values())
                    permitted = rng >= 1 or _relaxed_landing_ok(blocks, cell)
                    if rng < 1 and permitted and not _dry_stance(blocks, cell):
                        card_hit("C-1554", "分段近点无已观察干地，按普通实心地面+1格落差放行")
                else:
                    permitted = rng >= 1 or _dry_stance(blocks, cell)
                if blocked or not permitted:
                    raise UnsafeSegmentedRoute(f"分段目标不是干燥落点: {cell}")
            target = point
        else:
            candidates = _corridor_waypoints(cur, point, limit, grade)
            if waypoint_allowed is not None:
                candidates = [p for p in candidates if waypoint_allowed(p)]
            if track_move_cells:
                open_cells = [p for p in candidates if not cell_action_blocked(state, "move_to", p)]
                if len(open_cells) != len(candidates):
                    card_hit("C-783", "分段接近熔炉时跳过退避中的落点")
                candidates = open_cells
            target = _stand_waypoint(ex, state, dim, candidates, relaxed=relaxed_waypoints)
            if target is None and widen_dry_corridor:
                banks = _corridor_waypoints(cur, point, limit, grade, offsets=(-2, 2, -3, 3))
                if waypoint_allowed is not None:
                    banks = [p for p in banks if waypoint_allowed(p)]
                target = _stand_waypoint(ex, state, dim, banks, shore=True, reason="捡尸分段绕开非干地中间点")
                if target is not None:
                    card_hit("C-1102", "直行中间点无干地，改走旁边已确认的干地")
            if target is None:
                error = NavRouteBlocked if hops else NoObservedWaypoint
                raise error(f"向 {cell} 无已观察到的安全短跳落点")
        budget = min(12.0, hop_timeout)
        if deadline is not None:
            budget = min(budget, deadline - monotonic())
            if budget <= 0:
                raise SegmentedRouteLimit("分段观察耗尽时间预算")
        if budget < 2.0:
            card_hit("C-1286", "分段寻路剩余预算不到两秒，未发移动请求")
            raise SegmentedRouteLimit("分段移动剩余时间不足两秒")
        hops += 1
        st = yield from _move_hop(ex, state, st, target, dest=point, rng=rng if final else 0,
                                  timeout=budget, reason="segmented_move", track_move_cells=track_move_cells)
        if st.get("in_lava"):
            raise Replan("分段移动结束于岩浆，交由避险")
        if avoid_water and _wet(st):
            if shore_on_wet:
                yield from escape_water_to_dry_shore(ex, state)
            raise UnsafeSegmentedRoute("分段移动经过水域，停止原路线")
        if reached is not None and reached(st):
            return st
        if final and not arrived(st["pos"]):
            raise NavRouteBlocked(f"分段移动未到达目标: {cell}")
        if not final and (block_cell(st["pos"]) != block_cell(target) or math.dist(st["pos"], point) >= distance):
            raise NavRouteBlocked(f"分段移动没有到达下一路点: {target}")
    return st


def _is_protected(protected_fn: Optional[Callable[[Pos], bool]], pos: Pos) -> bool:
    if protected_fn is None:
        return False
    try:
        return bool(protected_fn(pos))
    except Exception:
        return False


def _read_block(ex: "Executor", pos: Pos, *, force: bool = False) -> Optional[dict]:
    """读取指定位置方块属性；若区块未加载则安全返回 None，遇到参数等错误照常抛出。"""
    p = list(pos) if isinstance(pos, (list, tuple)) else pos
    try:
        res = get_block_snapshot(ex.client, p, force=force)
    except ApiError as e:
        if e.code in ("not_loaded", "not_ready"):
            return None
        raise
    return res if isinstance(res, dict) else None


def _geometry_name(block: str | dict | None) -> str:
    return bare(block.get("name")) if isinstance(block, dict) else block or ""


def _local_geometry(ex, state, cells, *, reason, names=None, force=False):
    """Prefetch a read-only recovery phase; use exact reads for missing names and snow state."""
    dim = str(state.st.get("dimension") or "overworld")
    use_view = has_terrain_view(ex.client)
    if names is None:
        names = section_names(ex.client, cells, reason=reason, dimension=dim, force=force)

    def read(cell, *, need_props=True, opaque=True):
        cell = tuple(cell)
        name = names.get(cell)
        if name and (opaque or name != OCCLUDED) and (not need_props or name != "snow"):
            return name
        if not use_view:
            return _read_block(ex, cell, force=force)
        return terrain_block(ex.client, cell, names={}, reason=reason, dimension=dim,
                             force=force, require_snapshot=need_props) or None

    return read


def _order_directions(start_pos: Sequence[float], dest: Optional[Pos]) -> list[tuple[int, int]]:
    """若有目的地方向，按点积从大到小稳定排序水平四方向。"""
    if dest is not None and len(dest) >= 3:
        try:
            dx_target = float(dest[0]) - float(start_pos[0])
            dz_target = float(dest[2]) - float(start_pos[2])
            if math.isfinite(dx_target) and math.isfinite(dz_target):
                return sorted(_CARDINAL_DIRS, key=lambda d: d[0] * dx_target + d[1] * dz_target, reverse=True)
        except (TypeError, ValueError):
            pass
    return list(_CARDINAL_DIRS)


def is_resource_wood(name: str) -> bool:
    return name.endswith(("_log", "_wood", "crimson_stem", "warped_stem", "crimson_hyphae", "warped_hyphae"))


def _is_axe_block(name: str) -> bool:
    return is_resource_wood(name) or name == "crafting_table" or name.endswith("_planks")


def _is_forbidden_breach_name(name: str) -> bool:
    if not name:
        return True
    if name in _FORBIDDEN_BREACH_BLOCKS:
        return True
    if name.endswith("_ore") or name == "ore" or required_picks_for_ore(name):
        return True
    if name.endswith("_shulker_box") or name == "shulker_box":
        return True
    if name.endswith("_bed") or name == "bed":
        return True
    return False


def _is_soft_cover(name: str) -> bool:
    return (
        name == "snow"
        or name in PASSABLE_COVER
        or name == "cobweb"
        or (name.endswith("_leaves") and len(name) > len("_leaves"))
    )


def _is_soft_breach_name(name: str) -> bool:
    return name in AIR or name in _SOFT_BREACH_BLOCKS or _is_soft_cover(name)


def _can_breach_block(blk: Optional[dict], has_pick: bool, has_axe: bool) -> bool:
    if blk is None or blk.get("diggable") is False:
        return False
    name = bare(blk.get("name", "")).strip()
    if not name or _is_forbidden_breach_name(name):
        return False
    if _is_soft_breach_name(name):
        return True
    return has_pick or (has_axe and _is_axe_block(name))


def _is_preemption(e: BaseException) -> bool:
    code, _ = failure(e)
    return code in ("replan", "interrupted") or "抢占" in str(e)


def _step_recover(ex: "Executor", state: "State", target_pos: list[float], *,
                  protect: nav_control.Protect = None, sneak: bool = False,
                  unstick_on_stall: bool = True) -> Iterator[dict]:
    """Try guarded direct movement before the existing one-shot pathfinder."""
    from . import pillar_descent

    # 孤柱顶不是有效的回退点：向上走只会把 bot 送回“探索全失败”的柱顶（C-1559）。
    # 同层/向下的落脚是正常脱困方向，保留原有行为。
    current = state.st.get("pos") if isinstance(state.st, dict) else None
    if (current is None or block_cell(target_pos)[1] > block_cell(current)[1]) and \
            pillar_descent.is_isolated_pillar_top(ex, state, target_pos):
        card_hit("C-1559", "回退点是孤柱顶，不再回柱顶")
        return
    if fire_landing_blocked(ex, state, block_cell(target_pos), str(state.st.get("dimension") or "overworld")):
        raise NavRouteBlocked(f"局部移动目标为近期火格: {target_pos}")
    if state.st.get("in_water") or state.st.get("submerged"):
        if (yield from nav_control.control_shore_climb(
            ex, state, tuple(map(math.floor, target_pos)), protected_fn=protect,
        )):
            return
    elif (yield from nav_control.control_step_to(ex, state, target_pos, sneak=sneak, protected_fn=protect)):
        return
    if state.st.get("alive") is False:
        return
    try:
        res = ex.move_to(pos=target_pos, rng=0.5, timeout=20.0, retries=0)
        yield rec("move_to_recover", res, pos=target_pos)
    except Replan as e:
        if _is_preemption(e):
            raise
        code, _ = failure(e)
        if code in NAV_FAIL_CODES or code == "timeout":
            yield rec("move_to_recover", pos=target_pos, error_code=code, error_msg=str(e))
            if code == "stalled" and unstick_on_stall:
                yield from nav_control.control_unstick(ex, state, target_pos, protected_fn=protect)
        else:
            raise


def _fresh_pos(ex: "Executor", state: "State") -> list[float]:
    pos = state.refresh_status(ex.client, max_age_s=0).get("pos")
    if not pos:
        raise Replan("status 里没有坐标，无法继续手动兜底")
    return pos


def _release_sneak(ex: "Executor") -> None:
    try:
        ex.posture(sneak=False)
    except Exception:
        pass  # 收尾不能再抛：这里可能正处在抢占路径上


def _invalidate_voxel(state: "State", pos: Pos) -> None:
    voxel_cache_for(state).invalidate(pos, dimension=str((state.st or {}).get("dimension") or "overworld"))


def _usable_stack(stack: Mapping) -> bool:
    durability = stack.get("durability")
    return (stack.get("count", 1) > 0 and
            (durability is None or (
                isinstance(durability, (list, tuple)) and len(durability) == 2
                and type(durability[0]) is int and durability[0] > 0)))


def _best_dig_tool(inv: dict, order: tuple[str, ...]) -> str:
    usable = {bare(stack.get("name")) for stack in inv.get("items") or ()
              if isinstance(stack, Mapping) and _usable_stack(stack)}
    return next((item for item in order if item in usable), "")


def _held_tool_name(held: object) -> str:
    if isinstance(held, Mapping):
        return bare(held.get("name")) if _usable_stack(held) else ""
    return bare(held) if isinstance(held, str) else ""


def _prepare_dig_tool(
    ex: "Executor", state: "State", order: tuple[str, ...], *,
    last_equipped: str = "", required: bool = False,
) -> Generator[dict, None, tuple[str, bool]]:
    inv = state.refresh_inventory(ex.client)
    tool = _best_dig_tool(inv, order)
    if not tool:
        if required:
            raise MiningToolUnavailable("挖掘前缺所需等级的可用镐")
        return last_equipped, False
    held = (_held_tool_name(inv["held"]) if "held" in inv
            else last_equipped or _held_tool_name(state.st.get("held")))
    if held == tool:
        return last_equipped, False
    try:
        result = ex.equip(tool, "hand")
    except Replan as exc:
        code, _ = failure(exc)
        if not required or code != "missing_item":
            raise
        yield rec("equip", item=tool, error_code=code)
        raise MiningToolUnavailable(f"装备前失去可用的 {tool}") from exc
    yield rec("equip", result, item=tool)
    inv = state.refresh_inventory(ex.client)
    held = _held_tool_name(inv.get("held", result.get("held", result.get("equipped"))))
    if held != tool or not _best_dig_tool(inv, (tool,)):
        if required:
            raise MiningToolUnavailable(f"挖掘前未能确认手持可用的 {tool}")
        raise Replan(f"挖掘前未能确认手持可用的 {tool}")
    return tool, True


def prepare_wood_axe(ex: "Executor", state: "State") -> Iterator[dict]:
    """Equip the best usable axe if one is available; wood is hand-diggable."""
    yield from _prepare_dig_tool(ex, state, AXE_ORDER)


def _breach_blocks(
    ex: "Executor", state: "State", blocks: Sequence[Pos], *,
    automatic: bool = False, protected_fn: Optional[Callable[[Pos], bool]] = None,
) -> Iterator[dict]:
    def protected(pos: Pos) -> bool:
        return has_active_furnace_lease(state, pos) or (automatic and _is_protected(protected_fn, pos))

    if any(protected(pos) for pos in blocks):
        raise NavRouteBlocked("破障路径包含保护格或活跃熔炉租约")
    last_equipped = ""
    for pos in blocks:
        blk = _read_block(ex, pos, force=True) or {}
        name = bare(blk.get("name")).strip()
        if name in AIR:
            continue
        if not name or name == OCCLUDED or blk.get("diggable") is False or (automatic and _is_forbidden_breach_name(name)):
            raise NavRouteBlocked(f"破障格 {pos} 未确认可挖")
        wood = _is_axe_block(name)
        needs_pick = not (wood or _is_soft_breach_name(name))
        equipped = False
        if needs_pick:
            picks = (DIAMOND_OR_BETTER_PICK_ORDER if name in ("obsidian", "crying_obsidian")
                     else required_picks_for_ore(name) or PICKAXE_ORDER)
            last_equipped, equipped = yield from _prepare_dig_tool(
                ex, state, picks, last_equipped=last_equipped, required=True,
            )
        elif wood:
            last_equipped, equipped = yield from _prepare_dig_tool(ex, state, AXE_ORDER, last_equipped=last_equipped)
        if equipped:
            blk = _read_block(ex, pos, force=True) or {}
            current = bare(blk.get("name")).strip()
            if current in AIR:
                continue
            if current != name or blk.get("diggable") is False:
                raise NavRouteBlocked(f"装备工具后破障格 {pos} 已变化")
        if protected(pos):
            raise NavRouteBlocked(f"破障格 {pos} 已受保护")
        if needs_pick and blk.get("harvest_tool_ok") is False:
            raise MiningToolUnavailable(f"手持镐无法采掘 {name}")
        res = ex.dig(pos)
        _invalidate_voxel(state, pos)
        yield rec("dig", res, pos=pos)


def breach_1x2(ex: "Executor", state: "State", blocks: Sequence[Pos]) -> Iterator[dict]:
    """Dig explicit cells in order; recheck the best usable tool before every hard cut."""
    yield from _breach_blocks(ex, state, blocks)


def sneak_bridge(ex: "Executor", state: "State", blocks: Sequence[Pos],
                 item: Optional[str] = None) -> Iterator[dict]:
    """潜行着从近到远铺 `blocks`（桥面格，按离人由近到远排好）。结束或被打断都会松开潜行。"""
    entered = ex.posture(sneak=True)
    try:  # 从进入潜行起就要保证能松开：第一个 yield 也可能是被切走的地方
        yield rec("posture", entered, sneak=True)
        for idx, pos in enumerate(blocks):
            cur = _fresh_pos(ex, state)
            center = [pos[0] + 0.5, pos[1] + 0.5, pos[2] + 0.5]
            if idx > 0 and math.dist(cur, center) > PLACE_REACH:
                prev = blocks[idx - 1]
                edge = [prev[0] + 0.5, prev[1] + 1, prev[2] + 0.5]
                if not (yield from nav_control.control_step_to(ex, state, edge, sneak=True)):
                    yield rec("move_to_bridge", ex.move_to(pos=edge, rng=1, timeout=20.0, retries=0), pos=edge)
                ex.posture(sneak=True)
            state.refresh_inventory(ex.client)
            block = pick_placeable(state, item)
            res = ex.place(block, pos)
            _invalidate_voxel(state, pos)
            yield rec("place", res, item=block, pos=pos)
    finally:
        _release_sneak(ex)
    yield {"op": "posture", "sneak": False}


class StepUpOverlap(Replan):
    """垫块站位不合适，调用者可以换点，不是安全抢占。"""

_StepUpOverlap = StepUpOverlap


def step_up_1x2(ex: "Executor", state: "State", blocks: Sequence[Pos],
                item: Optional[str] = None) -> Iterator[dict]:
    """按 `blocks` 的顺序在相邻两列交替垫块往上走。

    脚下那一格直接放会被服务端拒绝（`blocked_by_self`，真机已证实），所以要两列交替：
    首格重叠时尝试退到安全的当前格中心，否则由调用者换点；后续格重叠时先迈到上一块顶上。
    移动后复查站位，已有方块的格跳过。
    """
    dim = str(state.st.get("dimension") or "overworld")
    reason = "交替垫高前核验可用的放置格"
    names = None
    use_view = has_terrain_view(ex.client)

    def air_at(pos):
        if (name := names.get(block_cell(pos))) is None:
            # Keep the live read's error policy, including unloaded cells.
            name = bare(get_block_snapshot(ex.client, pos, force=use_view, dimension=dim).get("name"))
        return name in AIR

    last: Optional[Pos] = None
    for i, pos in enumerate(blocks):
        if names is None:
            names = section_names(ex.client, (block_cell(p) for p in blocks[i:]), reason=reason, dimension=dim)
        if air_at(pos):
            cur = _fresh_pos(ex, state)
            if overlaps_player_aabb(cur, pos):
                if last is None:
                    x, y, z = map(math.floor, cur)
                    top = [x + 0.5, float(y), z + 0.5]
                    if (cur[1] != y or state.st.get("on_ground") is not True
                            or overlaps_player_aabb(top, pos)):
                        raise StepUpOverlap(f"首个垫块 {pos} 与自身站位重叠")
                    geometry = _local_geometry(ex, state, _hop_stance((x, y, z)),
                                               reason="首个垫块与人重叠时核验回中所需的承重和净空")
                    if (not is_safe_solid_floor(geometry((x, y - 1, z), opaque=False))
                            or not all(is_clear_space(geometry((x, y + dy, z))) for dy in (0, 1))):
                        raise StepUpOverlap(f"首个垫块 {pos} 与自身站位重叠")
                    # 同格微调必须到格心，不能在 0.4 格内原地返回。
                    yield rec("step_up_to", ex.move_to(pos=top, rng=0, timeout=2.0, retries=0), pos=top)
                else:
                    top = [last[0] + 0.5, last[1] + 1, last[2] + 0.5]
                    if not (yield from nav_control.control_step_to(ex, state, top)):
                        yield rec("step_up_to", ex.move_to(pos=top, rng=0.4, timeout=20.0, retries=0), pos=top)
                if overlaps_player_aabb(_fresh_pos(ex, state), pos):
                    raise StepUpOverlap(f"移动后垫块 {pos} 仍与自身站位重叠")
                dim = str(state.st.get("dimension") or "overworld")
                names = section_names(ex.client, (block_cell(pos),),
                                      reason="移动避开垫块后重新确认目标格为空气", dimension=dim, force=True)
                if not air_at(pos):
                    names = None
                    last = pos
                    continue
            state.refresh_inventory(ex.client)
            block = pick_placeable(state, item)
            res = ex.place(block, pos)
            _invalidate_voxel(state, pos)
            names = None
            yield rec("place", res, item=block, pos=pos)
        last = pos


def recover_move(
    ex: "Executor",
    state: "State",
    dest: Optional[Pos] = None,
    *,
    protected_fn: Optional[Callable[[Pos], bool]] = None,
    min_displacement: float = 0.8,
    stalled: bool = False,
) -> Iterator[dict]:
    """L2 战术兜底：move_to 被拒或卡死后，就地观察并按四种战术逐级尝试脱困。"""
    start_pos = list(_fresh_pos(ex, state))
    cur = start_pos
    protect = None if protected_fn is None else lambda cell: _is_protected(protected_fn, cell)
    unstick_attempted = (
        nav_control.available(ex)
        and (stalled or state.st.get("on_ground") in (False, 0))
        and not (state.st.get("in_water") or state.st.get("submerged") or state.st.get("in_lava"))
    )
    if unstick_attempted:
        freed = yield from nav_control.control_unstick(ex, state, dest, protected_fn=protect)
        cur = _fresh_pos(ex, state)
        if state.st.get("alive") is False or (freed and math.dist(cur, start_pos) >= min_displacement):
            return
    fx, fy, fz = map(math.floor, cur)

    def _step(target: list[float], *, sneak: bool = False) -> Iterator[dict]:
        return _step_recover(ex, state, target, protect=protect, sneak=sneak, unstick_on_stall=not unstick_attempted)

    def _moved_enough() -> bool:
        cur = _fresh_pos(ex, state)
        return math.dist(cur, start_pos) >= min_displacement

    # Step 1: 清理自身所在垂直两格（软方块/落雪/蜘蛛网等）
    dim = str(state.st.get("dimension") or "overworld")
    cover_cells = ((fx, fy, fz), (fx, fy + 1, fz))
    names = None
    for i, cell in enumerate(cover_cells):
        if names is None:
            names = section_names(ex.client, cover_cells[i:], dimension=dim,
                                  reason="脱困时扫描自身脚格与头格的可清理覆盖物")
        if (cover := names.get(cell)) and cover != OCCLUDED and not _is_soft_cover(cover):
            continue
        pos = list(cell)
        blk = _read_block(ex, pos, force=True)
        if blk is None:
            continue
        name = bare(blk.get("name", "")).strip()
        if (
            name not in AIR
            and _is_soft_cover(name)
            and blk.get("diggable") is not False
            and not _is_protected(protected_fn, pos)
        ):
            try:
                res = ex.dig(pos)
                _invalidate_voxel(state, pos)
                yield rec("dig", res, pos=pos)
            except Replan as e:
                if _is_preemption(e):
                    raise
                code, _ = failure(e)
                yield rec("dig", pos=pos, error_code=code)
            names = None
            if _moved_enough():
                return

    # Step 2: 按目标方向对水平四方向排序
    dirs = _order_directions(cur, dest)

    # Step 3 (tactic a): 迈向无障碍的相邻格 (水平/上一格/下一格)
    geometry = _local_geometry(
        ex, state, ((x, fy + dy, z) for x, z in ((fx, fz), *((fx + dx, fz + dz) for dx, dz in dirs))
                    for dy in range(-2, 3)),
        reason="近场脱困预读四邻同层与上下层净空和地面",
    )
    tactic_a_attempted = False
    for dx, dz in dirs:
        if tactic_a_attempted:
            break
        nx, nz = fx + dx, fz + dz
        for ny in (fy, fy + 1, fy - 1):
            if _is_protected(protected_fn, [nx, ny, nz]) or _is_protected(protected_fn, [nx, ny + 1, nz]):
                continue
            if not is_safe_solid_floor(geometry([nx, ny - 1, nz], opaque=False)):
                continue
            if not all(is_clear_space(geometry([nx, y, nz])) for y in (ny, ny + 1)):
                continue
            if ny == fy + 1 and not is_clear_space(geometry([fx, fy + 2, fz])):
                continue
            if ny == fy - 1 and not is_clear_space(geometry([nx, fy + 1, nz])):
                continue

            tactic_a_attempted = True
            yield from _step([nx + 0.5, float(ny), nz + 0.5])
            if _moved_enough():
                return
            break

    # Step 4 (tactic b): breach_1x2 破拆挡路障碍
    inv = state.refresh_inventory(ex.client)
    has_pick = bool(_best_dig_tool(inv, PICKAXE_ORDER))
    has_axe = bool(_best_dig_tool(inv, AXE_ORDER))

    reason = "近场破障前预读候选挡路方块、顶板与脚下支撑"
    names = section_names(
        ex.client, ((fx + dx, fy + dy, fz + dz) for dx, dz in dirs for dy in range(-1, 3)),
        reason=reason, dimension=str(state.st.get("dimension") or "overworld"),
    )
    geometry = _local_geometry(ex, state, (), reason=reason, names=names)
    for dx, dz in dirs:
        nx, nz = fx + dx, fz + dz
        if all((name := names.get((nx, fy + dy, nz))) and name != "snow" and is_clear_space(name)
               for dy in (0, 1)):
            continue
        b_top = _read_block(ex, [nx, fy + 1, nz], force=True)
        b_bot = _read_block(ex, [nx, fy, nz], force=True)
        b_floor = geometry([nx, fy - 1, nz], opaque=False)
        roof_name = _geometry_name(geometry([nx, fy + 2, nz], need_props=False, opaque=False)).strip()

        if b_top is None or b_bot is None:
            continue
        if is_clear_space(b_top) and is_clear_space(b_bot):
            continue
        if not is_safe_solid_floor(b_floor):
            continue
        if not roof_name or roof_name == OCCLUDED or roof_name in _UNSAFE_ROOF_BLOCKS:
            continue
        blocks = [[nx, fy + 1, nz], [nx, fy, nz]]
        if any(_is_protected(protected_fn, pos) or has_active_furnace_lease(state, pos) for pos in blocks):
            continue
        if not (_can_breach_block(b_top, has_pick, has_axe) and _can_breach_block(b_bot, has_pick, has_axe)):
            continue

        breach_failed = False
        try:
            yield from _breach_blocks(ex, state, blocks, automatic=True, protected_fn=protected_fn)
        except Replan as e:
            if _is_preemption(e):
                raise
            code, _ = failure(e)
            yield rec("breach_recover", pos=[nx, fy, nz], error_code=code)
            breach_failed = True

        if _moved_enough():
            return

        if not breach_failed:
            landing = (nx, fy, nz)
            feet, head, floor = _hop_stance(landing)
            read = _local_geometry(ex, state, (feet, head, floor), force=True,
                                   reason="破障后重新扫描落点净空与承重")
            if (is_clear_space(read(feet)) and is_clear_space(read(head))
                    and is_safe_solid_floor(read(floor, opaque=False))):
                yield from _step([nx + 0.5, float(fy), nz + 0.5])
                if _moved_enough():
                    return
        break

    # Step 5 (tactic c): step_up_1x2 垫高翻越 2 格高台
    state.refresh_inventory(ex.client)
    if total_placeable(state) >= 2:
        geometry = _local_geometry(
            ex, state, ((x, fy + dy, z) for x, z in ((fx, fz), *((fx + dx, fz + dz) for dx, dz in dirs))
                        for dy in range(-1, 4)),
            reason="垫高脱困前预读高台与侧柱净空和支撑",
        )
        own_head = _geometry_name(geometry([fx, fy + 1, fz], need_props=False))
        bot_col_ok = (
            own_head in AIR
            and not _is_protected(protected_fn, [fx, fy + 1, fz])
            and all(is_clear_space(geometry([fx, fy + dy, fz])) for dy in (2, 3))
        )
        if bot_col_ok:
            cur = _fresh_pos(ex, state)
            for dx, dz in dirs:
                nx, nz = fx + dx, fz + dz
                b_n0 = geometry([nx, fy, nz])
                b_n1 = geometry([nx, fy + 1, nz], opaque=False)
                if b_n0 is None or is_clear_space(b_n0) or not is_safe_solid_floor(b_n1):
                    continue
                if not all(is_clear_space(geometry([nx, fy + dy, nz])) for dy in (2, 3)):
                    continue
                if _is_protected(protected_fn, [nx, fy + 2, nz]) or _is_protected(protected_fn, [nx, fy + 3, nz]):
                    continue

                candidates: list[tuple[int, tuple[int, int], bool]] = []
                for adx, adz in _CARDINAL_DIRS:
                    if (adx, adz) == (dx, dz):
                        continue
                    ax, az = fx + adx, fz + adz
                    if overlaps_player_aabb(cur, (ax, fy, az)):
                        continue
                    if _is_protected(protected_fn, [ax, fy, az]) or _is_protected(protected_fn, [ax, fy + 1, az]):
                        continue
                    if not is_safe_solid_floor(geometry([ax, fy - 1, az], opaque=False)):
                        continue
                    if not all(is_clear_space(geometry([ax, fy + dy, az])) for dy in (1, 2)):
                        continue
                    side_foot = (ax, fy, az)
                    name_a0 = _geometry_name(geometry(side_foot, need_props=False, opaque=False)).strip()
                    if name_a0 in AIR:
                        candidates.append((0, (ax, az), False))
                    elif _is_soft_cover(name_a0):
                        b_a0 = _read_block(ex, side_foot, force=True) or {}
                        if _is_soft_cover(bare(b_a0.get("name")).strip()) and b_a0.get("diggable") is not False:
                            candidates.append((1, (ax, az), True))

                if not candidates:
                    continue

                candidates.sort(key=lambda c: c[0])
                _, (ax, az), need_dig = candidates[0]

                if need_dig:
                    dig_ok = True
                    try:
                        res = ex.dig([ax, fy, az])
                        _invalidate_voxel(state, [ax, fy, az])
                        yield rec("dig", res, pos=[ax, fy, az])
                    except Replan as e:
                        if _is_preemption(e):
                            raise
                        code, _ = failure(e)
                        yield rec("dig", pos=[ax, fy, az], error_code=code)
                        dig_ok = False
                    if not dig_ok:
                        if _moved_enough():
                            return
                        break

                step_up_failed = False
                try:
                    yield from step_up_1x2(ex, state, [[ax, fy, az], [fx, fy + 1, fz]])
                except Replan as e:
                    if _is_preemption(e):
                        raise
                    code, _ = failure(e)
                    yield rec("step_up_recover", pos=[fx, fy + 1, fz], error_code=code)
                    step_up_failed = True

                if step_up_failed:
                    if _moved_enough():
                        return
                    break

                # step_up_1x2 停在相邻柱顶 [ax+0.5, fy+1, az+0.5]，必须再迈上目标高台顶面再检查位移
                yield from _step([nx + 0.5, float(fy + 2), nz + 0.5])
                if _moved_enough():
                    return
                break

    # Step 6 (tactic d): sneak_bridge 潜行搭桥跨空隙
    state.refresh_inventory(ex.client)
    avail = total_placeable(state)
    if avail >= 1:
        geometry = _local_geometry(
            ex, state, ((fx + k * dx, fy + dy, fz + k * dz)
                        for dx, dz in dirs for k in range(1, 5) for dy in (-1, 0, 1)),
            reason="搭桥前批量核验四向间隙与对岸承重",
        )
        tactic_d_attempted = False
        for dx, dz in dirs:
            if tactic_d_attempted:
                break
            bridge_cells: list[Pos] = []
            for k in range(1, 5):
                cx, cz = fx + k * dx, fz + k * dz
                b_floor = geometry([cx, fy - 1, cz], opaque=False)
                b_h0 = geometry([cx, fy, cz])
                b_h1 = geometry([cx, fy + 1, cz])

                if not (is_clear_space(b_h0) and is_clear_space(b_h1)):
                    break

                if (
                    k >= 2
                    and is_safe_solid_floor(b_floor)
                    and not _is_protected(protected_fn, [cx, fy, cz])
                    and not _is_protected(protected_fn, [cx, fy + 1, cz])
                ):
                    if avail >= len(bridge_cells) and len(bridge_cells) > 0:
                        tactic_d_attempted = True
                        bridge_failed = False
                        try:
                            yield from sneak_bridge(ex, state, bridge_cells)
                        except Replan as e:
                            if _is_preemption(e):
                                raise
                            code, _ = failure(e)
                            yield rec(
                                "bridge_recover",
                                pos=bridge_cells[-1],
                                error_code=code,
                            )
                            bridge_failed = True

                        if bridge_failed:
                            if _moved_enough():
                                return
                            break

                        # 搭完桥后跨过桥面踏上安全陆地，再判定位移是否脱困
                        yield from _step([cx + 0.5, float(fy), cz + 0.5], sneak=True)
                        if _moved_enough():
                            return
                    break

                if (
                    k <= 3
                    and _geometry_name(b_floor) in _BRIDGE_GAP_BLOCKS
                    and not _is_protected(protected_fn, [cx, fy - 1, cz])
                ):
                    bridge_cells.append([cx, fy - 1, cz])
                else:
                    break


_SOLID_FLOOR: frozenset[str] = frozenset(PLACEABLE_BLOCKS) | {
    "grass_block",
    "coarse_dirt",
    "deepslate",
}


def _footprint(pos: Pos) -> list[tuple[int, int, int]]:
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    floor_y = math.floor(y - 0.01)
    return sorted({
        (math.floor(x + dx), floor_y, math.floor(z + dz))
        for dx in (-0.35, 0.35)
        for dz in (-0.35, 0.35)
    })


def _supported(ex: "Executor", state: "State", pos: Pos) -> bool:
    """检查玩家脚下四个碰撞角是否均踩在实体方块上。"""
    footprint = _footprint(pos)
    read = _local_geometry(ex, state, footprint, reason="补挖前核验当前脚位四角承重")
    return all(_geometry_name(read(cell, need_props=False, opaque=False)) in _SOLID_FLOOR for cell in footprint)


def _dig_stand(ex: "Executor", state: "State", cur: Pos, target: Pos) -> Optional[list[float]]:
    """从当前格四邻寻找距离目标更近且脚下有支撑、头脚空间为空气的站位。"""
    x, y, z = map(math.floor, cur)
    tx, tz = math.floor(target[0]), math.floor(target[2])
    sides = [(x + dx, z + dz) for dx, dz in _CARDINAL_DIRS]
    sides.sort(
        key=lambda p: eye_to_block_dist([p[0] + 0.5, float(y), p[1] + 0.5], target, sneaking=False)
    )
    candidates = [(sx, y, sz) for sx, sz in sides if (sx, sz) != (tx, tz)
                  and eye_to_block_dist((sx + 0.5, y, sz + 0.5), target, sneaking=False) <= 4.0]
    read = _local_geometry(
        ex, state, (p for cell in candidates for p in _hop_stance(cell)),
        reason="补挖换位预读四邻净空和承重",
    )
    for cell in candidates:
        feet, head, floor = _hop_stance(cell)  # The centered 0.7-wide footprint fits in one cell.
        if (_geometry_name(read(floor, need_props=False, opaque=False)) in _SOLID_FLOOR
                and all(_geometry_name(read(p, need_props=False)) in AIR for p in (feet, head))):
            sx, sy, sz = cell
            return [sx + 0.5, float(sy), sz + 0.5]
    return None


def dig_with_recovery(
    ex: "Executor",
    state: "State",
    pos: Pos,
    *,
    collect: bool = True,
    target_name: str | None = None,
    tool: str | None = None,
    stop_on: Sequence[str] | None = None,
    allow_step: bool = True,
    before_retry: Callable[[], Iterator[dict]] | None = None,
    check_stance: Callable[[dict], dict | None] | None = None,
) -> Generator[dict, None, dict]:
    """§4.2 确认迟到的方块变化，或在安全站位原地/换位补挖一次。

    站位回调可返回补读后的状态；只校验时返回 None。
    """
    if has_active_furnace_lease(state, pos):
        raise Replan(f"禁止挖掘活跃熔炉租约 {pos}")
    original = bare(target_name) if target_name is not None else bare(
        observe_block(ex, pos, require_snapshot=False).get("name")
    )
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hp, hurt_at = state.hp, state.last_hurt_at
    dig_args = {"collect": collect, "stop_on": stop_on}
    if tool is not None:
        dig_args["tool"] = tool

    try:
        result = ex.dig(pos, **dig_args)
    except Replan as pending:
        code, _ = failure(pending)
        if code != "dig_unconfirmed" or "抢占" in str(pending):
            raise
        yield rec("dig", pos=pos, error_code=code)
        sleep(0.2)

        def guard_interrupt() -> None:
            if ex._preempt_epoch != epoch:
                raise Replan("挖掘恢复被安全层抢占")
            if state.world_scope() != scope or (
                stop_on and "hurt" in stop_on and (state.hp < hp or state.last_hurt_at > hurt_at)
            ):
                raise pending

        def recovery_stance() -> dict:
            guard_interrupt()
            st = state.refresh_status(ex.client, max_age_s=0)
            guard_interrupt()
            if check_stance is not None:
                st = check_stance(st) or st
            if (not st.get("pos") or not st.get("ready") or not st.get("alive", True)
                    or st.get("on_ground") is not True or st.get("sneaking") or _wet(st)
                    or st.get("in_lava") or st.get("on_fire") or not _supported(ex, state, st["pos"])):
                raise pending
            return st

        st = recovery_stance()
        stand = None
        while True:
            block = observe_block(ex, pos, force=True)
            current = bare(block.get("name"))
            if not current:
                raise
            if current in AIR or (original and current != original):
                guard_interrupt()
                _invalidate_voxel(state, pos)
                refresh_inventory(ex, state)
                guard_interrupt()
                card_hit("C-503", "挖掘未确认后鲜读证实原目标已消失，不重挖")
                return {"dug": original, "remaining_block": current}
            if not original or block.get("diggable") is False:
                raise
            if not allow_step or stand is not None:
                break
            stand = _dig_stand(ex, state, st["pos"], pos)
            if stand is None:
                break
            guard_interrupt()
            moved = ex.move_to(pos=stand, rng=0.35, stop_on=stop_on)
            yield rec("move_to", moved, pos=stand)
            if moved.get("interrupted_by"):
                raise Replan("挖掘恢复换位被中断") from ApiError("interrupted", extra=moved)
            st = recovery_stance()
            if math.dist(st["pos"], stand) > 0.35:
                raise

        if not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH):
            raise
        if before_retry is not None:
            yield from before_retry()
        guard_interrupt()
        card_hit("C-503", "目标方块仍在且复核安全可达，补挖一次")
        try:
            result = ex.dig(pos, **dig_args)
        except Replan as retry_err:
            retry_code, _ = failure(retry_err)
            if retry_code == "dig_unconfirmed":
                yield rec("dig", pos=pos, error_code=retry_code)
            elif retry_code == "nothing_to_dig" and "抢占" not in str(retry_err):
                yield rec("dig", pos=pos, error_code=retry_code)
                guard_interrupt()
                current = bare(observe_block(ex, pos, force=True).get("name"))
                if current and (current in AIR or (original and current != original)):
                    guard_interrupt()
                    _invalidate_voxel(state, pos)
                    refresh_inventory(ex, state)
                    guard_interrupt()
                    card_hit("C-1030", "补挖返回 nothing_to_dig 后鲜读证实原目标已消失")
                    return {"dug": original, "remaining_block": current}
            raise
    _invalidate_voxel(state, pos)
    yield rec("dig", result, pos=pos, collect=collect)
    return result
