"""首批高性价比基础生存 L3 技能（对应 docs/11 §二/§七 T1 底仓前置）。

遵守 AGENTS.md §9.2 全部硬规则：
- 只收标量参数，绝不收坐标与实体 id；
- 每发一个阻塞动作立即 `yield rec(...)`；
- 动作一律经由 `Executor`，绝不直调 `Client` 动作方法；
- 每个技能自带 `verify_done(state, before_counts)` 声明自己的成功判据，供主循环核对；
- 默认 `verified = "offline"`，真机验收留档前不混入正式赛默认菜单。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import replace
from itertools import chain, islice
import math
import time
from typing import TYPE_CHECKING, Generator, Iterator, Optional
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import ApiError, Client
from ..runtime import EnvBlocked, Replan, has_equipped_armor
from ..skills import escape, nav, nav_control
from ..skills.batch_dig import DIG_TARGET_ERRORS, FAST_DIG_REACH, _STONE_DROPS, batch_dig_and_collect
from ..skills.base import REQUIRED, Param, Skill, failure, rec
from ..skills.camp_plan import empty_slot_count, full_without_pickup_stack
from ..skills.copper_mining import COPPER_DIG_BUDGET, COPPER_ORE_FAMILY, collect_bonus_copper
from ..skills.declutter import DropUnconfirmed, drop_junk_in_place
from ..skills.field import _drop_name, collect_drops, settle_local_status
from ..skills.furnace_lease import has_active_furnace_lease
from ..skills.gravel import GravelSweep
from ..skills.items import (
    AIR, NAV_FAIL_CODES, STONE_OR_BETTER_PICKS, bare, best_axe, best_pickaxe, is_clear_space,
    is_safe_solid_floor, pick_placeable, total_placeable,
)
from ..skills.mine_return import (
    backtrack_mine_treads,
    carve_crafting_table_recess, craft_mine_exit_pick, has_return_mine_trail, invalidate_mine_trails, is_underground_in_mine,
    mine_pick_prep_item, open_crafting_table_spot, prepare_crafting_table_spot, record_mine_trail, record_scout_mine_return,
    recorded_workings, redirect_directions,
    recover_mine_prep_pick, return_to_surface_from_mine,
)
from ..skills.mining import (
    CARDINALS, SOLID_SUPPORT, WATER_BLOCKS, MineStepUnsafe, MiningToolUnavailable, matches_fluid, prepare_mining_pick,
    _footing, _safe_footing, night_local_furnace_ready, night_mine_pick_ready, recenter_for_dig,
    try_craft_night_furnace, try_craft_spare_iron_pick, try_craft_spare_stone_pick,
)
from ..skills.night_shelter import (
    hostile_clear, is_night_pickaxe_window, is_night_shelter_window, safe_for_night_work, shelter_at_stance,
)
from ..skills.observations import observe_block
from ..skills.ore_ledger import (
    _ORE_PRODUCTS,
    mine_reachable_ores_and_record, ore_category, pickaxe_for_ore, record_ore_observations, required_picks_for_ore,
)
from ..skills.pick_budget import (
    IRON_PICK_INGOTS, IRON_PICK_STICKS, iron_pick_status, iron_pick_stock_covered, stone_budget_limited,
)
from ..skills.reach import settle_dry_landing
from ..skills.reach_check import DIRECT_SEGMENT_RETRY_RANGE, known_stair_route, log_base_stance, move_or_fallback, reach_hint
from ..skills.recipes import (
    CRAFT_EMPTY_RETRIES, EDIBLE_FOODS, EMERGENCY_HEAL_FOODS, KNOWN_TABLES, LAST_RESORT_FOODS, RECIPES,
    CraftWindowFault, _craft_needs_empty_slot,
    check_craft_window_backoff, clear_craft_slot_before_request, craft_bag_counts, craft_once,
    confirm_craft_window, craft_recipe, craft_table_cooling, craft_window_backoff_reason, ensure_craft_slot,
    has_craft_materials,
    is_empty_craft_receipt, recheck_empty_craft,
)
from ..skills.registry import register
from ..skills.scout_breakout import (
    ScoutBreakout, forward_waypoint, observe_breakout_timber, projection, waypoint_rank,
)
from ..skills.scout_escape import scout_escape_step, scout_has_close_hostile
from ..skills.scout_recovery import scout_local_exit, scout_trapped
from ..skills.scout_terrain import sample_outer_land
from ..skills.shelter_work import (
    MINING_DROPS, mine_in_shelter, observe_shelter_stations, require_shelter_worksite, shelter_crafting_table,
)
from ..skills.sightline import (
    API_DIG_EYE_REACH, DIG_EYE_REACH, STATION_EYE_REACH,
    block_cell, block_center, can_reach_block, eye_pos, eye_to_block_dist, voxel_line_cells,
)
from ..skills.spawn_shelter import recorded_spawn_shelter, spawn_shelter_shell_cells
from ..skills.survival import _on_ground
from ..skills.surface_return import pack_mine_table
from ..skills.terrain_scan import OCCLUDED, has_terrain_view, section_block, section_names, terrain_blocks
from ..skills.voxel_cache import has_batch_get_blocks, track_local_mutation
from ..skills.workstations import is_station_block, reclaim_field_station
from ..skills.world_memo import WorldResourceMemo, is_tree_support, memo_for, reset_all_world_memos, structure_tags_for
from . import wood_canopy
from .gear_table_wait import gear_table_block, suspend_gear_table
from .wood_migration import (
    Waterline, can_swim, cool_wood_water_route, remember_night_water, scan_distant_wood, scout_coast, scout_heading,
    water_entry_locked, wood_across_water_blocked, wood_water_route_cooling, wooded_radar,
)

if TYPE_CHECKING:
    from ..runtime import Executor, State
    from ..skills.safety_escape import BlockReader

ALL_LOGS: tuple[str, ...] = (
    "oak_log", "birch_log", "spruce_log", "jungle_log",
    "acacia_log", "dark_oak_log", "cherry_log", "mangrove_log", "pale_oak_log",
)
ALL_PLANKS: tuple[str, ...] = (
    "oak_planks", "birch_planks", "spruce_planks", "jungle_planks",
    "acacia_planks", "dark_oak_planks", "cherry_planks", "mangrove_planks", "pale_oak_planks",
)
STONE_Targets: tuple[str, ...] = ("stone", "cobblestone", "deepslate", "cobbled_deepslate")
_STONE_BATCH_SIZE = 4
_STARTER_HOP_S = 12.0
_WOOD_STALL_CODES = frozenset({"stalled", "move_timeout", "timeout", "read_timeout"})
_WOOD_CLUSTER_FAIL_CODES = _WOOD_STALL_CODES | {"path_not_found"}
_WOOD_LOCAL_DIG_FAILURES = frozenset({"dig_unconfirmed", "out_of_reach"})
_WOOD_WATER_BLOCKS = WATER_BLOCKS | {"kelp", "kelp_plant", "seagrass", "tall_seagrass"}
_WOOD_EXPAND_ABOVE = 8
_WOOD_LOW_TRUNK_DY = 6
_WOOD_MAX_BASE_RISE = 10
_WOOD_GENTLE_SLOPE_MAX = 0.65
_WOOD_GENTLE_MAX_RISE = 24
_WOOD_GENTLE_MIN_HORIZ = 12.0
_WOOD_HIGH_BASE_LOCAL_COOLDOWN_HORIZ = 16.0
_STARTER_MOVE_FAILURES = _WOOD_STALL_CODES.union(NAV_FAIL_CODES)
_STONE_STAND_CACHE = "mine_stone:stand"
_MUD_PEEL = ("mud", "muddy_mangrove_roots", "clay", "rooted_dirt")
PEEL_SURFACE: tuple[str, ...] = ("grass_block", "dirt", "coarse_dirt", "podzol", "leaf_litter", *_MUD_PEEL)
_SCOUT_BIOME_GROUND = (
    "terracotta", "red_terracotta", "orange_terracotta", "yellow_terracotta",
    "white_terracotta", "light_gray_terracotta", "brown_terracotta",
    "red_sand", "red_sandstone", "mud", "muddy_mangrove_roots", "podzol", "mycelium",
    "snow_block", "calcite", "deepslate", "moss_block", "pale_moss_block", "clay", "dirt_path",
)
SAFE_GROUND: tuple[str, ...] = (
    "grass_block", "dirt", "coarse_dirt", "stone", "cobblestone",
    "sand", "sandstone", "gravel", "andesite", "diorite", "granite", "tuff", "oak_planks", "pale_oak_planks",
    *_SCOUT_BIOME_GROUND,
)
_SCOUT_UNSTABLE_STEP_FLOORS = frozenset({"sand", "red_sand", "gravel", "mud", "dirt_path"})
_SCOUT_STRUCTURE_TAGS = frozenset({"village", "stronghold", "ruined_portal", "bee_nest"})
# /get_block 没有碰撞形状，只用已知整块地形证明坑壁，不能把树叶或地被算进去。
_SCOUT_PIT_WALLS = SOLID_SUPPORT | {
    "bedrock", "rooted_dirt", "podzol", "mycelium", "mud", "packed_mud", "moss_block",
    "pale_moss_block", "sand", "red_sand", "gravel", "snow_block",
    "netherrack", "blackstone", "basalt", "end_stone",
}
_SCOUT_PILLAR_BLOCKS = frozenset({"cobblestone", "dirt", "cobbled_deepslate"})
_SOFT_LOS_BLOCKS: frozenset[str] = frozenset({
    "oak_leaves", "birch_leaves", "spruce_leaves", "jungle_leaves", "acacia_leaves", "dark_oak_leaves",
    "cherry_leaves", "mangrove_leaves", "pale_oak_leaves", "azalea_leaves", "flowering_azalea_leaves",
    "snow", "snow_layer", "short_grass", "tall_grass", "fern", "large_fern", "vine", "dead_bush",
    "cobweb", "leaf_litter", "moss_carpet", "azalea", "flowering_azalea", "sweet_berry_bush", "bamboo",
})

# 运行期动态记录触发过 protected_region 的点位、已放置工作台与脱困落点（非硬编码坐标，符合 §2B.1）
PROTECTED_ZONES: list[tuple[float, float]] = []
VISITED_ANCHORS: list[tuple[float, float]] = []
RECENT_RECOVERY_LANDINGS: deque[tuple[float, float, float]] = deque(maxlen=10)


def reset_world_memo() -> None:
    PROTECTED_ZONES.clear()
    VISITED_ANCHORS.clear()
    KNOWN_TABLES.clear()
    RECENT_RECOVERY_LANDINGS.clear()
    _TABLE_PLACE_FAILURES.clear()
    _TABLE_CRAFT_FAILURES.clear()
    reset_all_world_memos()
    invalidate_mine_trails(reason="reset_world_memo")
    try:
        from ..skills.voxel_cache import reset_all_voxel_caches
        reset_all_voxel_caches()
    except ImportError:
        pass


def _lazy_skill_mod(name: str):
    try:
        return __import__(f"mcagent.skills.{name}", fromlist=[name])
    except ImportError:
        return None


def _voxel_cache(state: "State"):
    mod = _lazy_skill_mod("voxel_cache")
    return mod.voxel_cache_for(state) if mod is not None else None


def _reach_mod():
    return _lazy_skill_mod("reach")


def _escape_mod():
    return _lazy_skill_mod("escape")


def _bounded_move_to(ex: "Executor", pos, *, rng=2, timeout: float = _STARTER_HOP_S):
    try:
        return ex.move_to(pos=pos, rng=rng, timeout=timeout, retries=0)
    except TypeError:
        return ex.move_to(pos=pos, rng=rng)


def _starter_move_failure(ex: "Executor", err: Replan) -> str:
    if isinstance(err, EnvBlocked) or "抢占" in str(err):
        raise err
    code, _ = failure(err)
    # Executor 已止住真正的 HTTP ReadTimeout；显式 read_timeout 回执也要止动。
    if code == "network" and "ReadTimeout:" in str(err):
        return "read_timeout"
    if code not in _STARTER_MOVE_FAILURES:
        raise err
    if code == "read_timeout":
        ex.stop()
    return code


def _scout_anchor_cluster(pos) -> tuple[int, int, int]:
    x, y, z = pos
    return math.floor(x / 3), math.floor(y / 3), math.floor(z / 3)


def _record_memo_attr(memo, attr: str, kind: str, pos, dim: str) -> None:
    if callable(fn := getattr(memo, attr, None)):
        try:
            fn(kind, pos, dimension=dim)
        except TypeError:
            fn(kind, pos)


def _record_station(memo, kind: str, pos, dim: str) -> None:
    _record_memo_attr(memo, "record_station", kind, pos, dim)


def _record_landmark(memo, kind: str, pos, dim: str) -> None:
    _record_memo_attr(memo, "record_landmark", kind, pos, dim)


def same_scout_recovery_area(pos, other) -> bool:
    return math.hypot(pos[0] - other[0], pos[2] - other[2]) <= 5.0 and abs(pos[1] - other[1]) <= 2.0


def _is_repeated_scout_landing(pos) -> bool:
    return sum(same_scout_recovery_area(pos, old) for old in RECENT_RECOVERY_LANDINGS) >= 2


def _record_recovery_landing(arrived) -> bool:
    pt = (float(arrived[0]), float(arrived[1]), float(arrived[2]))
    if _is_repeated_scout_landing(pt):
        return False
    RECENT_RECOVERY_LANDINGS.append(pt)
    return True


def _get_block(ex: "Executor", vc, pos, dim: str = "overworld", *, force: bool = False) -> dict:
    return vc.get_block(ex.client, pos, dimension=dim, force=force) if vc is not None else ex.client.get_block(pos)


def _scan_block(ex: "Executor", vc, pos, dim, names, *, opaque=False, need_props=False, force=False):
    """Use phase evidence first, retaining the caller's original single-read error policy."""
    if names is not None and (
        block := section_block(names, block_cell(pos), opaque=opaque, need_props=need_props)
    ) is not None:
        return block
    if issubclass(type(ex.client), Client):
        return ex.client._read_block(pos, use_cache=not force, terrain_fallback=True)
    if need_props and vc is not None:
        return vc.get_block(ex.client, pos, dimension=dim, force=force, require_snapshot=True)
    return _get_block(ex, vc, pos, dim, force=force)


def _snow_layers(name: str) -> bool:
    return name == "snow"


def _prefetch_blocks(ex: "Executor", vc, positions, dim: str, *, reason: str):
    if has_terrain_view(ex.client):
        return section_names(ex.client, positions, dimension=dim, reason=reason)
    if vc is not None and has_batch_get_blocks(ex.client):
        vc.get_blocks_batch(ex.client, positions, dimension=dim)
    return {}


def _record_known_table(pos) -> None:
    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
        pt = (float(pos[0]), float(pos[1]), float(pos[2]))
        if all(math.dist(pt, old) > 1.0 for old in KNOWN_TABLES):
            KNOWN_TABLES.append(pt)


def _forget_known_table(pos) -> None:
    KNOWN_TABLES[:] = [t for t in KNOWN_TABLES if math.dist(t, pos) > 1.0]


def has_known_table(
    pos, radius: float = 16.0, *, memo: WorldResourceMemo | None = None, dimension: str = "overworld",
) -> bool:
    if not (isinstance(pos, (list, tuple)) and len(pos) >= 3):
        return False
    p = (float(pos[0]), float(pos[1]), float(pos[2]))
    return any(
        math.dist(p, t) <= radius and not _is_protected(t)
        and (memo is None or not memo.is_blocked(t, dimension=dimension, category="station"))
        for t in KNOWN_TABLES
    )


def known_gear_table(state: "State") -> bool:
    """Whether the gear budget may reuse a carried or nearby recorded table."""
    if state.count("crafting_table") > 0:
        return True
    pos = state.st.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return False
    dim = state.world_scope()[0]
    memo = memo_for(state)
    return has_known_table(pos, memo=memo, dimension=dim) or any(
        math.dist(pos, block_center(table)) <= 24.0
        and not memo.is_blocked(table, dimension=dim, category="station")
        for table in memo.stations("crafting_table", dimension=dim)
    )


def _mark_protected(pos) -> None:
    if isinstance(pos, (list, tuple)) and len(pos) >= 3:
        PROTECTED_ZONES.append((float(pos[0]), float(pos[2])))


def _is_protected(pos, radius: float = 6.0, *, state: "State | None" = None) -> bool:
    if not (isinstance(pos, (list, tuple)) and len(pos) >= 3):
        return False
    x, z = float(pos[0]), float(pos[2])
    return (any(math.hypot(x - px, z - pz) <= radius for px, pz in PROTECTED_ZONES)
            or (state is not None and has_active_furnace_lease(state, pos)))


def _is_under_feet(player_pos: list[float], block_pos: list) -> bool:
    fx, fy, fz = math.floor(player_pos[0]), player_pos[1], math.floor(player_pos[2])
    return int(block_pos[0]) == fx and int(block_pos[2]) == fz and float(block_pos[1]) <= fy


def _refresh_stance(
    ex: "Executor", state: "State", *, timeout_s: float | None = None,
) -> tuple[dict, list[float]]:
    st = state.refresh_status(ex.client, max_age_s=0, timeout_s=timeout_s)
    cur = st.get("pos") or state.pos
    return (st if st.get("pos") else {**st, "pos": cur}), cur


def _near_segment_retry(st, cur, dest) -> bool:
    return (not nav._wet(st) and abs(dest[1] - cur[1]) <= 6
            and math.dist(cur, dest) <= DIRECT_SEGMENT_RETRY_RANGE)


def _dim_of(st: dict) -> str:
    return str(st.get("dimension") or "overworld")


def _check_night_starter(state: "State", st: dict, *, clear_dist: float = 12.0) -> None:
    if (bare(st.get("dimension") or "overworld") != "overworld" or st.get("on_ground") is False
            or not safe_for_night_work(state, st, clear_dist=clear_dist) or shelter_at_stance(state, st) is not None):
        raise Replan("夜间险情或已在避难所内，停止露天开局作业")


def _check_night_starter_stance(
    state: "State", st: dict, origin: list[float], *, radius: float, min_health: float, clear_dist: float = 12.0,
) -> None:
    _check_night_starter(state, st, clear_dist=clear_dist)
    if (not (cur := st.get("pos")) or st.get("health", 20) < min_health or math.dist(cur, origin) > radius):
        raise Replan("夜间开局受伤或偏离允许作业范围")


def _refresh_night_starter_stance(
    ex: "Executor", state: "State", origin: list[float], *, radius: float, min_health: float,
    clear_dist: float = 12.0,
) -> tuple[dict, list[float]]:
    st, cur = _refresh_stance(ex, state)
    _check_night_starter_stance(state, st, origin, radius=radius, min_health=min_health, clear_dist=clear_dist)
    return st, cur


def _check_local_action(result: dict) -> None:
    if cause := result.get("interrupted_by"):
        raise Replan(f"就地作业中断：{cause}")


def _nearby_starter_blocks(ex: "Executor", origin, materials: tuple[str, ...], *, radius: int, limit: int) -> list[list]:
    """Use one live scan, bounded independently of the server's radius and limit."""
    found = ex.client.find_blocks(types=list(materials), radius=radius, limit=limit)
    floor_y = math.floor(origin[1])
    return [
        list(pos) for block in (found.get("blocks") or ())[:limit]
        if _is_valid_pos3(pos := block.get("pos")) and bare(block.get("name")) in materials
        and floor_y - 1 <= pos[1] <= floor_y + 2
        and math.dist(origin, block_center(pos)) <= radius
        and not _is_under_feet(origin, pos) and not _is_protected(pos)
    ]


def _run_nav_recovery(
    ex: "Executor", state: "State", cur: list[float], *, dest=None, min_displacement: float = 0.8,
    stalled: bool = False,
    protected_fn=_is_protected, observe_step=None,
) -> Generator[dict, None, tuple[bool, list[float]]]:
    """调用 L2 地形脱困原语并复测位移，返回 `(escaped, after_pos)`。"""
    before_pos = list(cur)
    try:
        moves = nav.recover_move(
            ex, state, dest=dest, protected_fn=protected_fn,
            min_displacement=min_displacement, stalled=stalled,
        )
        if observe_step is None:
            yield from moves
        else:
            with closing(moves):
                for step in moves:
                    observe_step(step)
                    yield step
    except Replan as rec_err:
        if failure(rec_err)[0] not in NAV_FAIL_CODES:
            raise
    _, after = _refresh_stance(ex, state)
    return math.dist(after, before_pos) >= min_displacement, after


def _probe_block_name(
    ex: "Executor", pos, vc=None, dim: str = "overworld", *, force: bool = False,
    names=None, reason: str | None = None,
) -> Optional[str]:
    """只读查询目标格方块名；未加载或未就绪时返回 None。"""
    try:
        if reason is not None:
            names = section_names(ex.client, (block_cell(pos),), dimension=dim, reason=reason, force=force)
        if names is not None:
            name = names.get(block_cell(pos))
            if name and name != OCCLUDED:
                return bare(name)
        if force and isinstance(ex.client, Client):
            block = ex.client.get_block(pos, use_cache=False)
        elif names is not None:
            block = _scan_block(ex, vc, pos, dim, names, force=force)
        else:
            block = _get_block(ex, vc, pos, dim, force=force)
        name = bare(block.get("name"))
        return None if name in (OCCLUDED, "unknown") else name
    except ApiError as e:
        if e.code in ("not_loaded", "not_ready"):
            return None
        raise


def _fluid_cells(pos):
    x, y, z = block_cell(pos)
    return ((x, y - 1, z), (x, y + 1, z),
            *((x + dx, y + dy, z + dz) for dy in (0, 1, 2) for dx, dz in CARDINALS))


def _touches_fluid(ex: "Executor", pos, *, vc=None, dim: str = "overworld", names=None, force=False) -> bool:
    """检查六邻面和上方两层的侧邻；缺少方块观测时不能确认干燥。"""
    cells = _fluid_cells(pos)
    blocks = terrain_blocks(
        ex.client, cells, cache=vc, dimension=dim, names=names, force=force, opaque=False,
        need_props=True, require_snapshot=True, reason="采石核对邻域流体及含水方块",
    )
    return any(not (block := blocks.get(cell)) or bare(block.get("name")) in ("", OCCLUDED, "unknown")
               or matches_fluid(block) for cell in cells)


def _clear_los(
    ex: "Executor", state: "State", st: dict, target, *,
    max_clear: int = 2, reach: float = DIG_EYE_REACH, vc=None, dim: str = "overworld",
    soft_only: bool = False, protect_fluids: bool = False, check_stance: Callable[[dict], dict | None] | None = None,
    protected_fn: Callable[[list[int]], bool] | None = None,
) -> Generator[dict, None, bool]:
    """优先调用 `reach.clear_line_of_sight` 清理软遮挡，缺失时回退内联软方块清理。"""
    if eye_to_block_dist(st, target) > reach:
        return False

    def protected_berm(cell):
        if _is_protected(cell):
            return True
        try:
            if _touches_fluid(ex, cell, vc=vc, dim=dim):
                card_hit("C-484", "采石清视线跳过邻域未确认干燥的遮挡格")
                return True
        except ApiError:
            # reach 的回调异常会被视为不保护；观察失败时不能放行挖掘。
            return True
        return False

    base_protection = protected_berm if protect_fluids else _is_protected

    def protected_cell(cell: list[int]) -> bool:
        return base_protection(cell) or (protected_fn is not None and protected_fn(cell))

    reach_mod = _reach_mod()
    if reach_mod is not None and hasattr(reach_mod, "clear_line_of_sight"):
        return (yield from reach_mod.clear_line_of_sight(
            ex, state, target, max_clear=max_clear, reach=reach, protected_fn=protected_cell, soft_only=soft_only,
            check_stance=check_stance,
        ))
    cur, tcell, eye = st.get("pos") or state.pos, (int(target[0]), int(target[1]), int(target[2])), eye_pos(st)
    ecell, cleared = (math.floor(eye[0]), math.floor(eye[1]), math.floor(eye[2])), 0
    ray = voxel_line_cells(eye, block_center(tcell))
    names = None
    for cell in ray:
        if cleared >= max_clear or cell in (ecell, tcell):
            continue
        if names is None:
            names = section_names(ex.client, (at for at in ray if at not in (ecell, tcell)),
                                  dimension=dim, reason="开局备用清障射线")
        bname = _probe_block_name(ex, list(cell), vc=vc, dim=dim, names=names)
        if names.get(cell) == bname and bname in _SOFT_LOS_BLOCKS:
            bname = _probe_block_name(ex, list(cell), vc=vc, dim=dim, force=True)
        if not bname or bname in AIR:
            continue
        if bname not in _SOFT_LOS_BLOCKS or _is_under_feet(cur, list(cell)) or protected_cell(list(cell)):
            break
        if check_stance is not None:
            fresh = state.refresh_status(ex.client, max_age_s=0)
            checked = check_stance(fresh)
            if checked is not None and checked is not fresh and (
                eye_to_block_dist(checked, cell) > reach or _is_under_feet(checked["pos"], cell)
            ):
                break
        try:
            yield from nav.dig_with_recovery(
                ex, state, list(cell), collect=False, target_name=bname, allow_step=False, check_stance=check_stance,
            )
            cleared += 1
            names = None
        except Replan as e:
            if (code := failure(e)[0]) in ("unreachable", "dig_timeout", "path_not_found"):
                yield rec("dig", pos=list(cell), error_code=code)
                break
            raise
    return can_reach_block(ex, _refresh_stance(ex, state)[0], tcell, reach=reach)


def _scout_hits(summary: object, dimension: str) -> dict[str, list[str]]:
    blocks_map = (summary.get("blocks") or {}) if isinstance(summary, dict) else {}
    if isinstance(blocks_map, list):
        seen = {bare(b.get("name", "")) for b in blocks_map if isinstance(b, dict)}
    elif isinstance(blocks_map, dict):
        seen = {bare(k) for k in blocks_map}
    else:
        return {}
    return {tag: hits for tag, hits in structure_tags_for(seen, dimension=dimension).items()
            if tag in _SCOUT_STRUCTURE_TAGS}


def _record_scout_landmarks(memo, summary: object, hits: dict[str, list[str]], cur: list[float], dim: str) -> None:
    if not hits:
        return
    blocks_map = (summary.get("blocks") or {}) if isinstance(summary, dict) else {}
    for tag, hit_names in hits.items():
        positions: list[list] = []
        if isinstance(blocks_map, dict):
            for bn in hit_names:
                info = blocks_map.get(bn)
                p = (info.get("nearest") or info.get("pos")) if isinstance(info, dict) else None
                if isinstance(p, (list, tuple)) and len(p) >= 3:
                    positions.append(list(p[:3]))
        elif isinstance(blocks_map, list):
            for b in blocks_map:
                if isinstance(b, dict) and bare(b.get("name", "")) in hit_names:
                    p = b.get("pos")
                    if isinstance(p, (list, tuple)) and len(p) >= 3:
                        positions.append(list(p[:3]))
        _record_landmark(memo, tag, min(positions, key=lambda p: math.dist(cur, p)) if positions else list(cur), dim)


def _can_dig_wood(ex: "Executor", st: dict, pos) -> bool:
    # The local bridge auto-paths before digging beyond 4.2, using standing eye height.
    if st.get("sneaking") and eye_to_block_dist(st, pos, sneaking=False) > FAST_DIG_REACH:
        return False
    return can_reach_block(ex, st, pos, reach=FAST_DIG_REACH)

def _no_wood_blocked() -> EnvBlocked:
    return EnvBlocked(
        "半径 64 内及已知原木台账均没有可砍的裸露原木（或均在保护区/不可达处）",
        missing_predicate="exposed_log", searched_volume="半径 64 + 共享原木台账", wake_on="chunk_moved",
    )


def _dry_wood_shore_blocked() -> EnvBlocked:
    card_hit("C-367", "登岸未确认且无可直接采集的原木，交回寻岸")
    return EnvBlocked(
        "身处水中且未能登岸，先外迁或寻岸后再补木",
        missing_predicate="dry_wood_shore", searched_volume="本轮登岸路线与近身原木",
        wake_on="cell_or_inventory_changed",
    )


def _beside_wood_shore(ex: "Executor", site: tuple[int, int, int]) -> bool:
    x, y, z = site
    cells = [(x + dx, y + dy, z + dz) for dx, dz in CARDINALS for dy in (0, -1)]
    # Waterlogging on a solid neighbour alone doesn't make this a water route.
    return any(bare(block.get("name")) in _WOOD_WATER_BLOCKS
               for block in terrain_blocks(ex.client, cells, force=True,
                                           reason="补木核对岸边水面").values())


def _wood_water_cells(pt: tuple[int, int, int]):
    x, y, z = pt
    neighbors = [(x, y + 1, z), *((x + dx, y, z + dz) for dx, dz in CARDINALS)]
    if y <= 61:
        # 深水船体也可能只从底面露出；低海拔本身不是有水的证据。
        neighbors.append((x, y - 1, z))
    return neighbors


def _is_submerged_wood_log(
    ex: "Executor", vc, pt: tuple[int, int, int], dim: str, *, force: bool = False, names=None,
) -> bool:
    if bare(dim) != "overworld":
        return False
    blocks = terrain_blocks(
        ex.client, _wood_water_cells(pt), cache=vc, dimension=dim, force=force, names=names,
        reason="补木核对原木邻水",
    )
    return any(bare(block.get("name")) in _WOOD_WATER_BLOCKS for block in blocks.values())


def _is_buried_mineshaft_log(cur: Sequence[float], pos: Sequence[float], dim: str, underground: bool) -> bool:
    """露天地表补木不追深层结构原木；已在地下时仍可利用它们。"""
    return not underground and bare(dim) == "overworld" and cur[1] >= 55.0 and pos[1] < min(48, cur[1] - 16.0)


def _is_floating_canopy_log(ex: "Executor", vc, pt: tuple[int, int, int], dim: str, *, names) -> bool:
    """检查原木是否悬空在真实地表上方 >=4 格（树干底部已被砍空，move_to(rng=3) 必然 stalled）。"""
    x, y, z = pt
    for dy in range(1, 11):
        cell = (x, y - dy, z)
        name = _probe_block_name(ex, cell, vc=vc, dim=dim, names=names)
        if dy <= 4:
            if not name or (name not in AIR and not name.endswith("_leaves")):
                return False
        elif name and name not in AIR and not name.endswith("_leaves"):
            return True
    return False


def _log_base_depth(y, cur) -> int:
    return 16 if y > cur[1] + _WOOD_EXPAND_ABOVE else 8


def _resolve_log_base(
    ex: "Executor", vc, pt: tuple[int, int, int], cur: list[float], dim: str, *, names=None,
) -> tuple[tuple[int, int, int], Optional[str]]:
    """沿树干下探到最低一节原木，避免直接寻路高处树冠。"""
    x, y, z = pt
    resolved_name = None
    depth = _log_base_depth(y, cur)
    if names is None:
        names = section_names(ex.client, ((x, y - dy, z) for dy in range(1, depth + 1)),
                              dimension=dim, reason="补木原木柱下探")
    for _ in range(depth):
        below = _probe_block_name(ex, [x, y - 1, z], vc=vc, dim=dim, names=names)
        if below not in ALL_LOGS:
            break
        y, resolved_name = y - 1, below
    return (x, y, z), resolved_name


def _collect_live_woods(
    ex: "Executor", st: dict, cur: list[float], dim: str,
    memo: WorldResourceMemo, vc, cur_cell: tuple[int, int, int],
    bad_positions: set[tuple[int, int, int]], blocks: list,
    resolved_bases: dict[tuple[int, int, int], tuple[tuple[int, int, int], Optional[str]]],
    *, buried_log: Callable[[Sequence[float]], bool], direct_only: bool = False,
) -> tuple[list[dict], set[tuple[int, int, int]]]:
    cands: list[dict] = []
    live_keys: set[tuple[int, int, int]] = set()
    seen_pts: set[tuple[int, int, int]] = set()
    names = None
    for b in blocks:
        p = b.get("pos") if isinstance(b, dict) else None
        if not (isinstance(p, list) and len(p) == 3):
            continue
        raw_pt = (int(p[0]), int(p[1]), int(p[2]))
        if buried_log(raw_pt):
            card_hit("C-444", "地表补木跳过当前站位下方的深层实时候选")
            continue
        live_keys.add(raw_pt)
        if raw_pt in bad_positions or (vc and vc.is_unreachable("gather_wood", raw_pt, dimension=dim, stance_cell=cur_cell)):
            continue
        if direct_only:
            if not _can_dig_wood(ex, st, raw_pt):
                continue
            pt, base_name = raw_pt, None
        else:
            if raw_pt not in resolved_bases:
                if names is None:
                    bases = (
                        tuple(map(int, p)) for row in blocks
                        if isinstance(row, dict) and isinstance(p := row.get("pos"), list) and _is_valid_pos3(p)
                    )
                    names = section_names(
                        ex.client, ((x, y - dy, z) for x, y, z in bases
                                    if (x, y, z) not in resolved_bases and (x, y, z) not in bad_positions
                                    and not buried_log((x, y, z))
                                    for dy in range(1, _log_base_depth(y, cur) + 1)),
                        dimension=dim, reason="补木批量核对候选树干柱",
                    )
                resolved_bases[raw_pt] = _resolve_log_base(ex, vc, raw_pt, cur, dim, names=names)
            pt, base_name = resolved_bases[raw_pt]
            if pt != raw_pt and buried_log(pt):
                card_hit("C-444", "地表补木不寻路到下探发现的深层原木基部")
                continue
        live_keys.add(pt)
        if pt in seen_pts:
            continue
        seen_pts.add(pt)
        if (
            pt in bad_positions or memo.is_blocked(pt, dimension=dim, category="wood")
            or (vc is not None and vc.is_unreachable("gather_wood", pt, dimension=dim, stance_cell=cur_cell))
            or _is_under_feet(cur, list(pt)) or _is_protected(pt)
        ):
            continue
        cands.append({"pos": [pt[0], pt[1], pt[2]], "name": base_name or bare(b.get("name", "")), "from_memo": False, "memo_status": "live"})
    return cands, live_keys


def total_logs(state: "State") -> int:
    return sum(state.count(x) for x in ALL_LOGS)


def total_planks(state: "State") -> int:
    return sum(state.count(x) for x in ALL_PLANKS)


def total_cobble(state: "State") -> int:
    return state.count("cobblestone") + state.count("cobbled_deepslate")


def best_food(state: "State", *, exclude: Optional[str] = None) -> Optional[str]:
    hp = state.st.get("health")
    if type(hp) in (int, float) and hp <= 10:
        for item in EMERGENCY_HEAL_FOODS:
            if item != exclude and state.count(item) > 0:
                return item
    for item in EDIBLE_FOODS:
        if item != exclude and state.count(item) > 0:
            return item
    food = state.st.get("food")
    hungry_health = type(hp) in (int, float) and hp <= 12
    hungry_day = state.st.get("is_day") is True and not is_night_shelter_window(state.st)
    if (hungry_health or hungry_day) and type(food) in (int, float) and food < 18:
        if (exclude != "rotten_flesh" and state.count("rotten_flesh")
                and not (hungry_health and any(state.count(item) for item in EMERGENCY_HEAL_FOODS))):
            return "rotten_flesh"
    if (type(hp) in (int, float) and hp <= 8) or (type(food) in (int, float) and food <= 6):
        return next((item for item in LAST_RESORT_FOODS if item != exclude and state.count(item) > 0), None)
    return None


def eat_threat_reason(st: Mapping) -> str:
    """残血近敌时，逃生技能冷却也不能站桩进食。"""
    hp = st.get("health")
    if not isinstance(hp, (int, float)) or isinstance(hp, bool) or not 0 <= hp <= 4:
        return ""
    hostile = st.get("nearest_hostile")
    dist = hostile.get("dist") if isinstance(hostile, Mapping) else None
    if isinstance(dist, (int, float)) and not isinstance(dist, bool) and 0 <= dist <= 6:
        return "残血且敌怪在近处，先脱险再进食"
    return ""


def _planks_for_log(log_name: str) -> str:
    cand = f"{log_name.removesuffix('_log')}_planks"
    return cand if cand in ALL_PLANKS else "oak_planks"


# 配方需求：(所需木板数, 所需木棍数, 所需圆石数)
_GEAR_NEEDS: dict[str, tuple[int, int, int]] = {
    "wooden_pickaxe": (3, 2, 0), "stone_pickaxe": (0, 2, 3), "stone_axe": (0, 2, 3),
    "iron_pickaxe": (0, IRON_PICK_STICKS, 0),
    "stone_sword": (0, 1, 2), "furnace": (0, 0, 8),
    "crafting_table": (4, 0, 0),
}
CRAFT_TABLE_WORKSITE = "crafting_table_worksite"
NIGHT_LOCAL_FURNACE_WORKSITE = "station_ready:furnace"
NIGHT_LOCAL_PICK_WORKSITE = "night_local_pick_worksite"
_TABLE_PLACE_FAILURE_TTL_S = 60.0
_TABLE_CRAFT_FAILURE_TTL_S = 60.0
_TABLE_APPROACH_MAX_HEIGHT = 6.0
_TABLE_APPROACH_STALL_CODES = frozenset({"stalled", "path_not_found", "timeout", "move_timeout"})
_TableCell = tuple[int, int, int]
_TableWorld = tuple[tuple[str, int, int], str | None]
_TablePlaceSite = tuple[tuple[str, int, int], str | None, _TableCell]
_TABLE_PLACE_FAILURES: WeakKeyDictionary[State, dict[tuple[_TablePlaceSite, _TableCell], float]] = WeakKeyDictionary()
_TABLE_CRAFT_FAILURES: WeakKeyDictionary[State, dict[tuple[_TableWorld, _TableCell, _TableCell], float]] = WeakKeyDictionary()


def _excluded_table_spots(state: "State", site: _TablePlaceSite) -> set[_TableCell]:
    failed = _TABLE_PLACE_FAILURES.get(state)
    if not failed:
        return set()
    now = time.monotonic()
    for key in [key for key, until in failed.items() if until <= now]:
        del failed[key]
    return {cell for where, cell in failed if where == site}


def can_afford_gear(state: "State", item: str, *, assume_no_table: bool = True) -> bool:
    if item == "stick":
        return total_planks(state) + 4 * total_logs(state) >= 2 or state.count("bamboo") >= 2
    if item == "crafting_table":
        assume_no_table = False
    if item not in _GEAR_NEEDS:
        return False
    if item == "iron_pickaxe" and state.count("iron_ingot") < IRON_PICK_INGOTS:
        return False
    p_need, s_need, c_need = _GEAR_NEEDS[item]
    if total_cobble(state) < c_need:
        return False
    return _can_prepare_gear_wood(state, p_need, s_need, assume_no_table=assume_no_table)


def gear_prerequisite_ready(state: "State", item: str, *, assume_no_table: bool = False) -> bool:
    # A payable recipe may look for a table once before falling back to supplies.
    return can_afford_gear(state, item, assume_no_table=assume_no_table) and gear_table_block(state, item) is None


def _can_prepare_gear_wood(state: "State", p_need: int, s_need: int, *, assume_no_table: bool) -> bool:
    missing_sticks = max(0, s_need - state.count("stick"))
    recipes = ([2] * math.ceil(missing_sticks / 4)
               + ([4] if state.count("crafting_table") < 1 and assume_no_table else [])
               + ([p_need] if p_need else []))
    # ep-0087 local-target 拒绝了 2 birch + 1 oak 合木镐；保守按每次配方同种备料，覆盖任意可用树种。
    potential = tuple(state.count(p) + state.count(lg) * 4 for p, lg in zip(ALL_PLANKS, ALL_LOGS))

    def payable(stacks: tuple[int, ...], rem: list[int]) -> bool:
        if not rem:
            return True
        need = rem[0]
        choices = [i for i, c in enumerate(stacks) if c >= need]
        return bool(choices) and all(
            payable(tuple(c - need if j == i else c for j, c in enumerate(stacks)), rem[1:]) for i in choices
        )

    return payable(potential, recipes)


def _gear_craft_backoff(state: "State", target: str, *, make_table: bool = True) -> str:
    if reason := craft_window_backoff_reason(state, target):
        return reason
    if target == "stick":
        return ""
    planks, sticks, _ = _GEAR_NEEDS[target]
    if (reason := craft_window_backoff_reason(state, "stick")) and state.count("stick") < sticks:
        return reason
    if (planks and (reason := craft_window_backoff_reason(state, "oak_planks"))
            and all(state.count(p) < planks for p in ALL_PLANKS)):
        return reason
    if (make_table and target != "crafting_table" and (reason := craft_window_backoff_reason(state, "crafting_table"))
            and state.count("crafting_table") < 1 and not has_known_table(state.pos)):
        card_hit("C-348", "基础装备需要新制工作台，2×2 槽位退避中不派发")
        return reason
    return ""


def _is_valid_pos3(pos: object) -> bool:
    return (
        isinstance(pos, (list, tuple))
        and len(pos) == 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pos)
    )


class CraftTableStanceBlocked(EnvBlocked):
    """A timed worksite suspension, not evidence that the table is missing."""

    def __init__(
        self, retry_at: float, *, message: str = "当前站位在工作台合成卡停区内，等待安全换位或退避到期",
    ) -> None:
        super().__init__(
            message,
            missing_predicate=CRAFT_TABLE_WORKSITE,
            searched_volume="当前工作台及可见的近场干燥落脚位",
            wake_on="cell_inventory_or_night_changed",
        )
        self.retry_at = retry_at


def _table_world(state: "State", st: dict) -> _TableWorld:
    return state.world_scope(), st.get("server")


def _craft_tables_at(state: "State", world: _TableWorld, feet: _TableCell) -> dict[_TableCell, float]:
    failed = _TABLE_CRAFT_FAILURES.get(state)
    if not failed:
        return {}
    now = time.monotonic()
    for key in [key for key, until in failed.items() if until <= now]:
        del failed[key]
    blocked: dict[_TableCell, float] = {}
    for (scope, table, start), until in failed.items():
        if (world == scope and feet[1] == start[1]
                and (feet[0] - start[0]) ** 2 + (feet[2] - start[2]) ** 2 <= 4):
            blocked[table] = max(blocked.get(table, 0.0), until)
    return blocked


def _dry_craft_stance(state: "State", st: dict) -> bool:
    return (
        _is_valid_pos3(st.get("pos")) and st.get("on_ground") is True
        and st.get("alive") is not False and st.get("ready") is not False
        and not state.in_safe_mode
        and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
    )


def _craft_floor(ex: "Executor", pos, *, block=None) -> bool:
    if block is None:
        x, _, z = block_cell(pos)
        block = observe_block(ex, (x, math.floor(pos[1] - 0.01), z), force=True)
    return is_safe_solid_floor(block) and not matches_fluid(block)


def _craft_contact(ex: "Executor", st: dict, table, *, check_floor: bool) -> bool:
    dim = _dim_of(st)
    if check_floor:
        x, _, z = block_cell(st["pos"])
        cell = (x, math.floor(st["pos"][1] - 0.01), z)
        names = section_names(ex.client, (cell, block_cell(table)), dimension=dim, force=True,
                              reason="工作台换位核对干燥踏面和原台")
        if not _craft_floor(ex, st["pos"], block=section_block(names, cell, opaque=False, need_props=True)):
            return False
    else:
        names = None
    return _probe_block_name(ex, table, dim=dim, force=True, names=names) == "crafting_table"


def _craft_reposition(ex: "Executor", state: "State", st: dict, world: _TableWorld,
                      table: _TableCell) -> list[float] | None:
    """Find a dry, continuous short walk or a single backed rise, with a visible table at the end."""
    x, y, z = block_cell(st["pos"])
    blocks: dict[_TableCell, dict] = {}
    names = section_names(
        ex.client, chain(((x, y + 2, z),),
                         ((x + n * dx, y + dy, z + n * dz)
                          for dx, dz in CARDINALS for n in (1, 2, 3) for dy in range(-1, 2)),
                         ((x + dx, y + 2, z + dz) for dx, dz in CARDINALS)),
        dimension=_dim_of(st), force=True, reason="工作台换位连续干地与净空",
    )

    def read(cell: _TableCell) -> dict:
        if cell not in blocks:
            block = section_block(names, cell, opaque=False, need_props=True)
            blocks[cell] = observe_block(ex, cell, force=True) if block is None else block
        return blocks[cell]

    def clear(cell: _TableCell) -> bool:
        if names.get(cell) == OCCLUDED:
            return False
        block = read(cell)
        return is_clear_space(block) and not matches_fluid(block)

    for dy, steps in ((1, 1), (0, 1), (0, 2), (0, 3)):
        if dy and not clear((x, y + 2, z)):
            continue
        for dx, dz in CARDINALS:
            dest = (x + steps * dx, y + dy, z + steps * dz)
            if table in _craft_tables_at(state, world, dest):
                continue
            pos = [dest[0] + 0.5, float(dest[1]), dest[2] + 0.5]
            stance = {**st, "pos": pos}
            if eye_to_block_dist(stance, table) > STATION_EYE_REACH:
                continue
            for n in range(1, steps + 1):
                cx, cy, cz = x + n * dx, y + dy, z + n * dz
                floor = read((cx, cy - 1, cz))
                if (bare(floor.get("name")) not in SOLID_SUPPORT or matches_fluid(floor)
                        or not clear((cx, cy, cz)) or not clear((cx, cy + 1, cz))):
                    break
            else:
                if can_reach_block(ex, stance, table, reach=STATION_EYE_REACH, reject_waterlogged=True, cache=blocks):
                    return pos
    return None


def _try_craft_reposition(ex: "Executor", state: "State", world: _TableWorld, table: _TableCell,
                          *, health: float, hurt_at: float) -> Generator[dict, None, _TableCell | None]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if (_table_world(state, st) != world or st.get("alive") is False or st.get("ready") is False
            or state.hp < health or state.last_hurt_at > hurt_at):
        raise Replan("合成卡停后受伤或世界状态已变化") from None
    if (is_night_pickaxe_window(st) or is_night_shelter_window(st)
            or shelter_at_stance(state, st) is not None or not hostile_clear(st, 8.0)
            or not _dry_craft_stance(state, st)
            or not _craft_contact(ex, st, table, check_floor=True)):
        return None
    dest = _craft_reposition(ex, state, st, world, table)
    if dest is None:
        return None
    card_hit("C-189", "合成卡停后只尝试一次已核验的不同落脚位")
    try:
        moved = ex.move_to(pos=dest, rng=0, timeout=6.0, retries=0, stop_on=("hurt", "death"))
    except Replan as err:
        code, extra = failure(err)
        if (code not in _STARTER_MOVE_FAILURES or "抢占" in str(err)
                or any(extra.get(k) for k in ("cause", "interrupted_by", "dimension_changed"))):
            raise
        yield rec("move_to", pos=dest, error_code=code, reason="craft_stance_reposition")
        return None
    yield rec("move_to", moved, pos=dest, reason="craft_stance_reposition")
    _check_local_action(moved)
    if moved.get("dimension_changed"):
        raise Replan("合成换位期间切换了维度") from None
    return block_cell(dest)


def _wait_craft_inventory_sync(
    ex: "Executor", state: "State", item: str, before: int, *, max_polls: int = 6, sleep_s: float = 0.05,
) -> int:
    """实机 /craft 返回后服务端 set_slot 可能延迟 1-2 tick，短暂复查背包避免误判产出为 0。"""
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if state.count(item) > before:
        return state.count(item)
    for _ in range(max_polls):
        time.sleep(sleep_s)
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        if state.count(item) > before:
            return state.count(item)
    return state.count(item)


def _craft_with_space(
    ex: "Executor", state: "State", item: str, *, table_pos: Optional[list] = None,
    check_safety: Callable[[], None] | None = None,
    empty_retries: int = CRAFT_EMPTY_RETRIES,
    table_world: _TableWorld | None = None, verify_landing: bool = False,
) -> Iterator[dict]:
    """事前保护满包合成，保留静默空合成及失效工作台恢复。"""
    retried_for_space = False
    cleared_before_craft = False
    retry = 0
    table_cell = block_cell(table_pos) if table_world is not None else None
    repositioned_to = None
    failed_until = 0.0
    while True:
        if check_safety is not None:
            check_safety()
        check_craft_window_backoff(state, item)
        inv = state.refresh_inventory(ex.client)
        before = state.count(item)
        bag_before = craft_bag_counts(state, inv)
        if item == "iron_pickaxe":
            if iron_pick_stock_covered(state):
                raise Replan("已持有足够耐久的备用铁级镐")
            if not has_craft_materials(item, bag_before):
                raise Replan("合成铁镐前未确认背包有三块铁锭和两根木棍")
        st = None
        fields = {}
        if table_cell is not None:
            st = state.refresh_status(ex.client, max_age_s=0)
            if _table_world(state, st) != table_world:
                raise Replan("合成前已离开原工作台会话")
            if repositioned_to is not None and (
                state.hp < reposition_health or state.last_hurt_at > reposition_hurt_at
            ):
                raise Replan("合成换位期间受伤")
            if not _dry_craft_stance(state, st):
                card_hit("C-189", "合成前未证实干燥落地，拒绝合成")
                if nav._wet(st):
                    card_hit("C-373", "合成前复核发现涉水，挂起工作台工位")
                    raise CraftTableStanceBlocked(
                        time.monotonic() + _TABLE_CRAFT_FAILURE_TTL_S, message="合成前站位涉水，等待登岸",
                    )
                if failed_until:
                    raise CraftTableStanceBlocked(failed_until)
                raise Replan("合成前未确认已落地且干燥")
            feet = block_cell(st["pos"])
            if until := _craft_tables_at(state, table_world, feet).get(table_cell):
                card_hit("C-189", "同工作台同高失败脚格邻域仍在退避，跳过合成")
                raise CraftTableStanceBlocked(until)
            if ((repositioned_to is not None and feet != repositioned_to)
                    or not _craft_contact(ex, st, table_pos, check_floor=verify_landing or repositioned_to is not None)
                    or not can_reach_block(ex, st, table_pos, reach=STATION_EYE_REACH, reject_waterlogged=True)):
                if failed_until:
                    raise CraftTableStanceBlocked(failed_until)
                card_hit("C-189", "放台或走近后未证实实底或工作台原地可交互，拒绝合成")
                raise Replan("合成前未确认实底或工作台原地可交互")
            # §4.8 takes no table coordinate. This is the client's checked candidate only.
            fields = {"candidate_table": table_pos, "request_feet": feet}
            hurt_at = state.last_hurt_at
        scope = state.world_scope()
        if _craft_needs_empty_slot(item, inv):
            yield from clear_craft_slot_before_request(
                ex, state, item, inv, can_clear=not (cleared_before_craft or retried_for_space),
                check_safety=check_safety,
            )
            cleared_before_craft = True
            continue  # 腾格后重验安全、工位和铁镐预算，并更新合成基线。
        try:
            result = craft_once(ex, state, item, before, bag_before, table_pos=table_pos)
        except Replan as e:
            code, extra = failure(e)
            if (st is not None and code in ("stalled", "path_not_found") and "抢占" not in str(e)
                    and not any(extra.get(k) for k in ("cause", "interrupted_by", "dimension_changed"))):
                now = state.refresh_status(ex.client, max_age_s=0)
                failed_feet = block_cell(now["pos"]) if _is_valid_pos3(now.get("pos")) else None
                same_world = (_table_world(state, now) == table_world
                              and now.get("alive") is not False and now.get("ready") is not False)
                if same_world:
                    state.invalidate_inventory()
                    inv = state.refresh_inventory(ex.client)
                gained = state.count(item) - before if same_world else 0
                safe = same_world and state.hp >= st.get("health", 20) and state.last_hurt_at <= hurt_at
                if gained <= 0 and safe:
                    failed_until = time.monotonic() + _TABLE_CRAFT_FAILURE_TTL_S
                    _TABLE_CRAFT_FAILURES.setdefault(state, {})[table_world, table_cell, feet] = failed_until
                    card_hit("C-189", "合成回执卡停且背包无成品，记录工作台及请求前脚格")
                yield rec("craft", item=item, count=1, retry=retry, error_code=code, **fields,
                          failure_feet=failed_feet, confirmed_gain=max(0, gained))
                if not safe:
                    raise Replan("合成卡停后受伤或世界状态已变化") from None
                if gained > 0:
                    return
                if (repositioned_to is None and check_safety is None
                        and has_craft_materials(item, craft_bag_counts(state, inv))):
                    reposition_health, reposition_hurt_at = st.get("health", 20), hurt_at
                    repositioned_to = yield from _try_craft_reposition(
                        ex, state, table_world, table_cell, health=reposition_health, hurt_at=hurt_at,
                    )
                    if repositioned_to is not None:
                        continue
                card_hit("C-189", "合成卡停无法安全换位或补试已失败，挂起三阶合成工位")
                raise CraftTableStanceBlocked(failed_until) from None
            yield rec("craft", item=item, count=1, retry=retry, error_code=code, **fields)
            if code != "inventory_full" or retried_for_space or retry:
                raise
            inv = state.refresh_inventory(ex.client)
            if state.count(item) > before:
                return
            gained = extra.get("gained")
            if isinstance(gained, (int, float)) and not isinstance(gained, bool) and gained > 0:
                if table_pos is None or _wait_craft_inventory_sync(ex, state, item, before) > before:
                    return
                raise Replan(f"合成 {item} 后背包数量未增加") from e
            if cleared_before_craft:
                raise
            has_space = yield from ensure_craft_slot(ex, state, inv, check_safety, item=item)
            if state.count(item) > before:
                return
            if not has_space:
                raise
            retried_for_space = True
            continue

        yield rec("craft", result, item=item, count=1, retry=retry, **fields)
        if check_safety is not None or table_cell is not None:
            _check_local_action(result)
        after = state.count(item)
        if after <= before:
            after = _wait_craft_inventory_sync(ex, state, item, before)
        if after > before:
            confirm_craft_window(state, item, scope)
            return
        if not is_empty_craft_receipt(result):
            if table_pos is None:
                return
            raise Replan(f"合成 {item} 后背包数量未增加")
        slots = state.inventory.get("empty_slots")
        full = type(slots) is int and slots == 0
        if (
            not retried_for_space and (full or retry < empty_retries)
            and after == before
            and (recipe := RECIPES.get(item)) is not None
            and (not recipe.requires_table or _is_valid_pos3(table_pos))
        ):
            inventory, after, can_retry = recheck_empty_craft(
                ex, state, item, before, bag_before, scope=scope, table=table_pos,
            )
            if after > before:
                confirm_craft_window(state, item, scope)
                return
            slots = inventory.get("empty_slots")
            if can_retry and type(slots) is int and slots == 0:
                if cleared_before_craft:
                    raise Replan(f"合成 {item} 后背包仍满，未确认产出（gained=0）")
                has_space = yield from ensure_craft_slot(ex, state, inventory, check_safety, item=item)
                if state.count(item) > before:
                    return
                if has_space:
                    card_hit("C-309", "静默空合成确认腾出槽位后重试")
                    retried_for_space = True
                    retry += 1
                    continue
            elif can_retry and retry < empty_retries:
                retry += 1
                continue
        # 合成未确认，不进入 CraftGear 的成功后回收。
        station = "，需核实工作台" if table_pos is not None else ""
        raise Replan(f"合成 {item} 后背包数量未增加（gained=0，已原地重试 {retry} 次{station}）")


def _prepare_recipe_planks(
    ex: "Executor", state: "State", needed: int, target: str, *,
    check_safety: Callable[[], None] | None = None,
) -> Iterator[dict]:
    """每次配方前现查同种木板；最多 needed 次有进展的转化，动作后立即让出。"""
    for _ in range(needed):
        if max(state.count(p) for p in ALL_PLANKS) >= needed:
            return
        logs = [lg for lg in ALL_LOGS if state.count(lg) > 0]
        if not logs:
            raise Replan(f"合成 {target} 同种木板不足：单次需 {needed}，需补充原木")
        plank_item = _planks_for_log(max(logs, key=lambda lg: (state.count(_planks_for_log(lg)), state.count(lg))))
        before = state.count(plank_item)
        yield from _craft_with_space(ex, state, plank_item, check_safety=check_safety)
        state.refresh_inventory(ex.client)
        if state.count(plank_item) <= before:
            raise Replan(f"合成 {plank_item} 后木板未增加，停止准备 {target}")
    if max(state.count(p) for p in ALL_PLANKS) < needed:
        raise Replan(f"合成 {target} 同种木板仍不足：单次需 {needed}，停止转化原木")


def _prepare_gear_sticks(
    ex: "Executor", state: "State", needed: int, *, check_safety: Callable[[], None] | None = None,
) -> Iterator[dict]:
    while state.count("stick") < needed:
        yield from _prepare_recipe_planks(ex, state, 2, "stick", check_safety=check_safety)
        before = state.count("stick")
        yield from _craft_with_space(ex, state, "stick", check_safety=check_safety)
        state.refresh_inventory(ex.client)
        if state.count("stick") <= before:
            raise Replan("合成 stick 后木棍未增加，停止准备工具")


def starter_pick_wood_ready(state: "State") -> bool:
    """Budget wood for the stone pick even if the quarry needs a new table."""
    planks, sticks, _ = _GEAR_NEEDS["stone_pickaxe"]
    return _can_prepare_gear_wood(state, planks, sticks, assume_no_table=True)


def has_starter_axe(state: "State") -> bool:
    return best_axe(state) not in (None, "wooden_axe", "golden_axe")


def missing_starter_kit(state: "State", *, furnace_ready: bool = False) -> Iterator[str]:
    if not has_starter_axe(state):
        yield "stone_axe"
    if not any(state.count(item) for item in ("stone_sword", "iron_sword", "diamond_sword", "netherite_sword")):
        yield "stone_sword"
    if not (furnace_ready or state.count("furnace") or state.count("blast_furnace")):
        yield "furnace"


def starter_kit_stone_shortfall(state: "State", *, furnace_ready: bool = False) -> int:
    """Signed cobble deficit for the kit after the stone pick, net of what is already held."""
    return sum(_GEAR_NEEDS[item][2] for item in missing_starter_kit(state, furnace_ready=furnace_ready)) - total_cobble(state)


def _finish_starter_kit(
    ex: "Executor", state: "State", craft_item: Callable[[str], Iterator[dict]], *,
    check_safety: Callable[[], None] | None,
) -> Generator[dict, None, bool]:
    """Batch affordable gear at this table; report whether all kit items are ready."""
    if best_pickaxe(state) not in ("stone_pickaxe", "copper_pickaxe"):
        return True

    # The live furnace worksite check itself uses the craft stance helpers here.
    from .side_iron import furnace_worksite

    furnace_ready, _ = furnace_worksite(state, ex.client, check_table=False)
    short_on_stone = starter_kit_stone_shortfall(state, furnace_ready=furnace_ready) > 0
    for item in missing_starter_kit(state, furnace_ready=furnace_ready):
        if short_on_stone and item != "stone_axe":
            break  # An axe helps immediately; hold the rest for the next batch.
        if (not can_afford_gear(state, item, assume_no_table=False)
                or _gear_craft_backoff(state, item, make_table=False)):
            continue
        yield from _prepare_gear_sticks(ex, state, _GEAR_NEEDS[item][1], check_safety=check_safety)
        yield from craft_item(item)
        card_hit("C-372", f"同一张工作台顺手合成 {item}")
    return not any(missing_starter_kit(state, furnace_ready=furnace_ready))


def _craft_field_gear_here(
    ex: "Executor", state: "State", item: str, *, make_table: bool,
    check_safety: Callable[[], None] | None = None, opening_kit: bool = False,
) -> Generator[dict, None, bool]:
    """Try a reachable workstation or place a temporary one; never path to a table."""
    if not can_afford_gear(state, item, assume_no_table=False):
        return False
    st, _ = _refresh_stance(ex, state)
    table_world = _table_world(state, st) if opening_kit else None
    if opening_kit and not _dry_craft_stance(state, st):
        return False
    dim = _dim_of(st)
    cooled = _craft_tables_at(state, table_world, block_cell(st["pos"])) if table_world is not None else ()
    nearby = ex.client.find_blocks(types=["crafting_table"], radius=5, limit=5) or {}
    table = None
    for row in nearby.get("blocks") or ():
        pos = row.get("pos")
        if not _is_valid_pos3(pos):
            continue
        if craft_table_cooling(state, pos):
            card_hit("C-307", "就地制斧跳过仍在冷却的工作台")
            continue
        if opening_kit and (block_cell(pos) in cooled or _is_protected(pos)
                            or _probe_block_name(ex, pos, dim=dim, force=True) != "crafting_table"):
            continue
        if can_reach_block(ex, st, pos, reach=STATION_EYE_REACH):
            table = pos
            break
    newly_placed = table is None
    if newly_placed:
        if not state.count("crafting_table") and not (
            make_table and can_afford_gear(state, item, assume_no_table=True)
        ):
            return False
        table = yield from prepare_crafting_table_spot(
            ex, state, st, clear_cover=False, preserve_route=opening_kit, preserve_exit=opening_kit,
        )
        if table is None or _is_protected(table):
            return False

    _, sticks, _ = _GEAR_NEEDS[item]
    yield from _prepare_gear_sticks(ex, state, sticks, check_safety=check_safety)
    if newly_placed:
        if not state.count("crafting_table"):
            yield from _prepare_recipe_planks(ex, state, 4, "crafting_table", check_safety=check_safety)
            yield from _craft_with_space(ex, state, "crafting_table", check_safety=check_safety)
        if check_safety is not None:
            check_safety()
        if opening_kit:
            now, _ = _refresh_stance(ex, state)
            if (_table_world(state, now) != table_world or not _dry_craft_stance(state, now)
                    or block_cell(now["pos"]) != block_cell(st["pos"])):
                raise Replan("备料期间已离开原放台站位")
            if (yield from prepare_crafting_table_spot(
                ex, state, now, clear_cover=False, preserve_route=True, preserve_exit=True, expected_pos=table,
            )) is None:
                return False
        placed = ex.place("crafting_table", pos=table)
        if not opening_kit:
            _record_station(memo_for(state), "crafting_table", table, dim)
        yield rec("place", placed, item="crafting_table", pos=table, reason="field_gear")
        if opening_kit:
            _check_local_action(placed)
            if placed.get("dimension_changed"):
                raise Replan("放工作台期间切换了维度")

    def craft_local(recipe: str) -> Iterator[dict]:
        return _craft_with_space(
            ex, state, recipe, table_pos=table, check_safety=check_safety, empty_retries=1,
            table_world=table_world, verify_landing=opening_kit,
        )

    yield from craft_local(item)
    if opening_kit:
        _record_station(memo_for(state), "crafting_table", table, dim)
        complete = yield from _finish_starter_kit(ex, state, craft_local, check_safety=check_safety)
        if newly_placed and not complete:
            _record_known_table(table)
            card_hit("C-372", "保留采石区工作台供开局套装补齐后复用")
            return True
    if newly_placed:
        if check_safety is not None:
            check_safety()
        _refresh_stance(ex, state)
        state.refresh_inventory(ex.client)
        yield from reclaim_field_station(
            ex, state, "crafting_table", table, dimension=dim, newly_placed=True, portable_table=True,
        )
    return True

_ALL_EAT_FOODS = (*EDIBLE_FOODS, *EMERGENCY_HEAL_FOODS, *LAST_RESORT_FOODS)



@register
class EatFood(Skill):
    name = "eat_food"
    description = "食用背包食物恢复饱食度与血量"
    params = {}
    goal = "survive:eat"
    cooldown_s = 3.0  # card_hit: 无（只缩短默认失败冷却）
    verified = "live"
    shelter_only = False
    night_recovery = False

    @classmethod
    def blocked(cls, state: "State") -> str:
        if reason := eat_threat_reason(state.st):
            return reason
        return "饱食度已满" if float(state.st.get("food", 20)) >= 20 else ("" if best_food(state) else "背包没有可食用食物")

    def run(self, ex: "Executor", state: "State") -> Iterator[dict]:
        self._ate_confirmed = False
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        item = best_food(state)
        if not item:
            raise Replan("背包没有可食用食物")
        self._food_count_before = sum(state.count(f) for f in _ALL_EAT_FOODS)
        bites = 0
        retry_available = True
        rejected_item = None
        while bites < 3:
            if self.shelter_only:
                st, _ = require_shelter_worksite(ex, state)
            elif self.night_recovery:
                st = state.refresh_status(ex.client, max_age_s=0)
                if (st.get("on_ground") is not True or not is_night_shelter_window(st)
                        or shelter_at_stance(state, st) is not None
                        or not safe_for_night_work(state, st, clear_dist=12.0, min_hp=10.0)):
                    card_hit("C-285", "夜间地表进食前安全条件变化，取消进食")
                    raise Replan("夜间地表进食前安全条件已变化")
            else:
                st = state.st
            if reason := eat_threat_reason(st):
                raise Replan(reason)
            if self.shelter_only:
                card_hit("C-285", "封口和近场安全复核通过，原地进食")
            elif self.night_recovery:
                card_hit("C-285", "夜间地表安全复核通过，优先进食回血")
            before_food = float(st.get("food", 20))
            before_hp = float(st.get("health", 20))
            before_count = state.count(item)
            try:
                res = ex.use_item(item)
            except Replan as err:
                cause = err.__cause__
                # 安全抢占可能也带原始缺物品错误；只处理 Executor 原样透传的拒绝。
                if not isinstance(cause, ApiError) or cause.code != "missing_item" or str(err) != str(cause):
                    raise
                state.invalidate_inventory()
                if not retry_available:
                    raise
                retry_available = False
                rejected_item = item  # The rejected slot can stay visible for the rest of this burst.
                yield rec("use_item", item=item, error_code=cause.code)
                state.refresh_inventory(ex.client)
                state.refresh_status(ex.client, max_age_s=0)
                replacement = best_food(state, exclude=rejected_item)
                if replacement is None:
                    raise
                if not bites:
                    self._food_count_before = sum(state.count(f) for f in _ALL_EAT_FOODS)
                item = replacement
                continue
            fb, fa = res.get("food_before"), res.get("food")
            receipt_confirms = type(fb) in (int, float) and type(fa) in (int, float) and fa > fb
            yield rec("use_item", res, item=item)
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
            after_count = state.count(item)
            st_after = state.refresh_status(ex.client, max_age_s=0) or {}
            cur_food_after = float(st_after.get("food", 20))
            if not (receipt_confirms or after_count < before_count or cur_food_after > before_food):
                # Preserve the single retry for a no-op immediately after closing a window.
                if not retry_available or cur_food_after >= 20 or eat_threat_reason(st_after):
                    break
                retry_available = False
                continue

            self._ate_confirmed = True
            bites += 1
            if item in EMERGENCY_HEAL_FOODS:
                card_hit("C-628", "低血优先进食金苹果")
            elif item in LAST_RESORT_FOODS:
                card_hit("C-628", "无其他食物时应急进食腐肉")
                if 8 < before_hp <= 12 and 6 < before_food < 18:
                    card_hit("C-701", "残血时应急吃腐肉，把饱食补到回血线")
                elif before_hp > 12 and 6 < before_food < 18 and st.get("is_day") is True:
                    card_hit("C-969", "白天缺普通食物，确认吃腐肉补饱食")
            elif item in {
                "cooked_rabbit", "pumpkin_pie", "rabbit_stew", "mushroom_stew", "beetroot_soup",
                "honey_bottle", "dried_kelp", "cookie", "beetroot", "potato", "cod", "salmon", "rabbit",
            }:
                card_hit("C-628", f"食用原白名单未覆盖的 {item}")

            # §4.5 可先确认饱食上涨，槽位扣减包还没到。不要拿旧槽位续吃。
            slot_pending = after_count >= before_count
            if slot_pending:
                state.invalidate_inventory()
            hp = st_after.get("health")
            if (bites == 3 or eat_threat_reason(st_after) or type(hp) not in (int, float)
                    or hp >= 16 or cur_food_after >= (20 if hp < 12 else 18)):
                break
            if slot_pending:
                state.refresh_inventory(ex.client)
                if state.count(item) >= before_count:
                    state.invalidate_inventory()
                    break
            item = best_food(state, exclude=rejected_item)
            if item is None:
                break
            card_hit("C-628", "残血且未达饱食目标，继续下一口")

    def verify_done(self, state: "State", before_counts: dict[str, int]) -> str:
        before_food = getattr(self, "_food_count_before", None)
        if before_food is None:
            before_food = sum(before_counts.get(f, 0) for f in _ALL_EAT_FOODS)
        after_food = sum(state.count(f) for f in _ALL_EAT_FOODS)
        cur_food = float((state.st or {}).get("food", 0))
        ate_confirmed = getattr(self, "_ate_confirmed", False)
        return (
            "eat_food 结束但食物未消耗且饱食度未满"
            if (after_food >= before_food and cur_food < 20 and not ate_confirmed)
            else ""
        )


def _jump_stalled_scout_step(
    ex: "Executor", st: dict, origin: tuple[int, int, int], nx: int, nz: int,
) -> Generator[dict, None, bool]:
    """Try one short jump onto a backed stair, without relying on the pathfinder."""
    ix, fy, iz = origin
    dx, dz = nx - ix, nz - iz
    x, y, z = st["pos"]
    if (
        abs(dx) + abs(dz) != 1 or tuple(map(math.floor, (x, y, z))) != origin
        or y != fy or not st.get("on_ground") or not st.get("alive", True)
        or st.get("in_vehicle") or st.get("in_water") or st.get("in_lava")
        or st.get("on_fire")
        or (st.get("speed") or 0) > 0.1
        or not callable(getattr(ex.client, "control", None))
    ):
        return False
    lateral = z - iz if dx else x - ix
    if abs(lateral - 0.5) > 0.2 + 1e-9:
        return False
    bx, bz = nx + dx, nz + dz
    side = -1 if lateral < 0.5 else 1
    names = section_names(
        ex.client, chain(
            ((ix, y, iz) for y in range(fy - 1, fy + 4)),
            ((nx, y, nz) for y in range(fy, fy + 4)),
            ((bx, y, bz) for y in range(fy + 1, fy + 4)),
            ((x + side * abs(dz), y, z + side * abs(dx))
             for x, z in ((ix, iz), (nx, nz), (bx, bz)) for y in range(fy, fy + 4)
             if abs(lateral - 0.5) > 0.15),
        ),
        dimension=_dim_of(st), force=True, reason="侦察卡步跳跃核对稳定踏面与侧翼",
    )

    def read(x: int, y: int, z: int, *, opaque: bool = False) -> str:
        if (name := names.get((x, y, z))) and (opaque or name != OCCLUDED):
            return bare(name)
        return bare(ex.client.get_block([x, y, z], use_cache=False).get("name"))

    def stable(name: str) -> bool:
        return name in SAFE_GROUND and name not in _SCOUT_UNSTABLE_STEP_FLOORS

    def benign(name: str) -> bool:
        return name in AIR or stable(name)

    try:
        if not (stable(read(ix, fy - 1, iz)) and stable(read(nx, fy, nz)) and stable(read(bx, fy + 1, bz))):
            return False
        if any(read(x, y, z, opaque=True) not in AIR for x, y, z in (
            (ix, fy, iz), (ix, fy + 1, iz), (ix, fy + 2, iz), (nx, fy + 1, nz), (nx, fy + 2, nz),
        )):
            return False
        if not all(benign(read(x, y, z)) for x, y, z in (
            (ix, fy + 3, iz), (nx, fy + 3, nz), (bx, fy + 2, bz), (bx, fy + 3, bz),
        )):
            return False
        # /status rounds to 0.1; at a reported 0.3/0.7 the 0.6-wide body may overlap the flank.
        if abs(lateral - 0.5) > 0.15:
            if not all(benign(read(x + side * abs(dz), y, z + side * abs(dx)))
                       for x, z in ((ix, iz), (nx, nz), (bx, bz)) for y in range(fy, fy + 4)):
                return False
    except ApiError as e:
        if e.code not in ("not_loaded", "not_ready"):
            raise
        return False

    yaw = math.atan2(-dx, -dz)
    try:
        result = ex.control(forward=True, jump=True, yaw=yaw, ms=400, stop_on=("hurt", "death"))
    except Replan as e:
        code, _ = failure(e)
        if code not in NAV_FAIL_CODES and code != "unsupported_api":
            raise
        yield rec("control", yaw=yaw, error_code=code, reason="scout_stalled_step")
    else:
        yield rec("control", result, yaw=yaw, reason="scout_stalled_step")
    return True


@register
class ScoutIsland(Skill):
    name = "scout_island"
    description = "扫描周边资源与结构指纹并沿实心陆地向外探索"
    params = {"radius": Param(int, "扫描半径", default=32, min=12, max=64)}
    goal = "explore:island"
    cooldown_s = 12.0
    verified = "live"
    wood_descent: wood_canopy.CanopyLogRouteBlocked | None = None
    chunk_wake_distance: float = 0.0  # Internal relocation hint, not a model-selectable parameter.
    brake_relocation_distance: float = 0.0
    escape_only: bool = False  # Internal safety dispatch, never exposed to the model.

    _idle_recovery: Optional[tuple[tuple[str, int, int], tuple[int, int, int], Callable[[], None], Optional[EnvBlocked]]] = None
    _confirmed_pit_recovery: bool = False

    def enable_idle_recovery(self, state: "State", cell: tuple[int, int, int],
                             on_escape: Callable[[], None], blocked: Optional[EnvBlocked], *,
                             confirmed_pit: bool = False) -> None:
        # Internal dispatch mode, not a model-selectable argument.
        self._idle_recovery = state.world_scope(), cell, on_escape, blocked
        self._confirmed_pit_recovery = confirmed_pit

    def _local_exit(self, ex: "Executor", state: "State", st: dict, cur: list[float]) -> Generator[dict, None, bool]:
        dim, memo = _dim_of(st), memo_for(state)
        if state.is_in_sealed_shelter() or (self._idle_recovery is None and bare(dim) != "overworld"):
            return False
        spawn = memo.get_spawn(dimension=dim)

        def protected(pos) -> bool:
            x, y, z = map(math.floor, pos)
            return (_is_protected(pos, state=state)
                    or (spawn is not None and (x, z) == (spawn[0], spawn[2]) and y < spawn[1]))

        return (yield from scout_local_exit(
            ex, state, protected=protected, avoid=memo.scout_stalled_headings(cur, dimension=dim),
            may_walk=self._idle_recovery is not None,
            confirmed_pit=self._confirmed_pit_recovery,
        ))

    def run(self, ex: "Executor", state: "State") -> Iterator[dict]:
        active_escape = state.get_active_escape()
        if self.escape_only or (active_escape == "flee" and scout_has_close_hostile(state.st)):
            card_hit("C-1028", "脱敌探路跳过资源、水线和地形外环扫描")
            try:
                state.set_active_escape("flee")  # Same threat must not preempt its own retreat.
                yield from scout_escape_step(ex, state)
            finally:
                state.set_active_escape(active_escape)
            return

        st, cur = _refresh_stance(ex, state)
        dim, memo = _dim_of(st), memo_for(state)
        attempted_water_escape = False

        def _try_water_escape() -> Generator[dict, None, bool]:
            nonlocal attempted_water_escape, st, cur
            esc = _escape_mod()
            if attempted_water_escape or not nav._wet(st) or esc is None or not hasattr(esc, "escape_water_to_shore"):
                return False
            attempted_water_escape = True
            remember_night_water(state)
            before_esc = list(cur)
            esc_res = yield from esc.escape_water_to_shore(ex, state)
            st, cur = _refresh_stance(ex, state)
            if esc_res and _dim_of(st) == dim and nav_control.on_dry_ground(ex, st):
                VISITED_ANCHORS.append((float(cur[0]), float(cur[2])))
                if _is_valid_pos3(cur):
                    memo.mark_grid_visited(cur, dimension=dim)
                return True
            if _dim_of(st) == dim and math.hypot(cur[0] - before_esc[0], cur[2] - before_esc[2]) >= 0.8:
                card_hit("C-367", "寻岸已横移但未确认登岸，不把水格写入探索锚点")
                return True
            return False

        def _escape_before_scout() -> Generator[dict, None, None]:
            nonlocal st, cur
            card_hit("C-709", "探图站位已涉水，先寻干岸且不发起短渡")
            remember_night_water(state)
            yield from nav.escape_water_to_dry_shore(ex, state)
            st, cur = _refresh_stance(ex, state)
            if _dim_of(st) == dim and nav_control.on_dry_ground(ex, st):
                VISITED_ANCHORS.append((float(cur[0]), float(cur[2])))
                memo.mark_grid_visited(cur, dimension=dim)
            elif _dim_of(st) != dim or not (yield from _try_water_escape()):
                raise Replan("探图站位已在水中，未确认干岸，停止陆地寻路")

        if nav._wet(st):
            yield from _escape_before_scout()
            return

        surfaced = False
        if self._idle_recovery is not None:
            scope, cell, on_escape, blocked = self._idle_recovery
            if state.world_scope() == scope and block_cell(cur) == cell and (yield from self._local_exit(ex, state, st, cur)):
                on_escape()
                return
            raise blocked or EnvBlocked(
                "同格脱困未确认新落脚点，保留探图挂起", missing_predicate="safe_scout_route",
                searched_volume="已观察的相邻踏步与落脚面", wake_on="cell_or_inventory_changed",
            )
        r = int(self.args["radius"])
        overworld = dim.removeprefix("minecraft:") == "overworld"
        if overworld and is_underground_in_mine(ex, state):
            scope = state.world_scope()
            start_y = float(cur[1])
            shaft = memo.get_mine_shaft(dimension=dim)
            exit_y = None
            if shaft and (math.dist(cur, shaft["entry"]) <= 96.0 or math.dist(cur, shaft["lowest_pos"]) <= 24.0):
                exit_y = float(shaft["entry"][1])
            try:
                surfaced = yield from return_to_surface_from_mine(ex, state, target_y=exit_y)
                st, cur = _refresh_stance(ex, state)
                if not surfaced and st.get("alive", True):
                    vc = _voxel_cache(state)
                    if not vc.is_unreachable("scout_mine_recovery", cur, dimension=dim):
                        blocked_at = list(cur)
                        moved, cur = yield from _run_nav_recovery(ex, state, cur)
                        st = state.st
                        if moved and st.get("alive", True):
                            surfaced = yield from return_to_surface_from_mine(ex, state, target_y=exit_y)
                            st, cur = _refresh_stance(ex, state)
                        elif not moved:
                            vc.mark_unreachable("scout_mine_recovery", blocked_at, dimension=dim)
            except EnvBlocked as err:
                if (exit_y is None and err.missing_predicate == "mine_exit_pickaxe"
                        and (yield from self._local_exit(ex, state, *_refresh_stance(ex, state)))):
                    return
                # 无已知井口的反复落坑，仍按离坑或背包变化唤醒，不因坑内挪步重派。
                if (
                    exit_y is None and err.missing_predicate == "mine_exit_pickaxe"
                    and _is_repeated_scout_landing(state.pos)
                ):
                    err.wake_on = "pit_exit_or_inventory_changed"
                raise
            if not st.get("alive", True):
                raise Replan("矿井返表途中角色死亡")
            if not surfaced:
                if float(cur[1]) - start_y >= 0.8:
                    record_scout_mine_return(ex, state, cur, scope=scope, surfaced=False)
                    raise Replan("地下矿道已抬升但尚未返表，从新站位重新规划")
                if exit_y is None and (yield from self._local_exit(ex, state, st, cur)):
                    return
                repeated_pit = exit_y is None and _is_repeated_scout_landing(cur)
                raise EnvBlocked(
                    "身处地下矿道，已知返程和近场脱困均未能返表，停止扫描安全陆地",
                    missing_predicate="mine_exit_route",
                    searched_volume="已知返程路点、有界向上阶梯与近场脱困",
                    wake_on="pit_exit_or_inventory_changed" if repeated_pit else "cell_or_inventory_changed",
                )
            record_scout_mine_return(ex, state, cur, scope=scope, surfaced=True)
            # 旧轨迹也可能误中露天凹坑；原地确认露天时仍允许普通凹坑脱困。
            surfaced = float(cur[1]) >= start_y + 0.5

        scout_start_pos = list(cur)
        brake_distance = self.brake_relocation_distance

        def _brake_offset(x: float, z: float) -> float:
            return math.hypot(x - scout_start_pos[0], z - scout_start_pos[2])

        underground = not surfaced and overworld and cur[1] < 58.0
        stalled_exit = False
        stalled_step = False

        def _remember_early_stall(origin, dest, code, message) -> bool:
            if code != "stalled" or message != "stalled_early":
                return False
            heading = scout_heading(origin, dest)
            if heading is None:
                return False
            memo.record_scout_stall(origin, heading, dimension=dim)
            return True

        if _is_valid_pos3(cur) and not nav._wet(st):
            memo.mark_grid_visited(cur, dimension=dim)
        summary = ex.client.find_blocks(radius=r, limit=64)
        memo.ingest_find_blocks(summary, dimension=dim, origin=st)
        hits = _scout_hits(summary, dim)
        _record_scout_landmarks(memo, summary, hits, cur, dim)

        anchor_cache = _voxel_cache(state)
        skipped_cooled_anchor = False

        def anchor_cooling(dest) -> bool:
            nonlocal skipped_cooled_anchor
            if scout_trapped(state, block_cell(dest)):
                card_hit("C-378", "ScoutIsland 略过已确认的困点落脚格")
                skipped_cooled_anchor = True
                return True
            if anchor_cache and anchor_cache.is_unreachable(self.name, _scout_anchor_cluster(dest), dimension=dim):
                skipped_cooled_anchor = True
                return True
            return False

        def cool_anchor(dest) -> None:
            if anchor_cache is not None:
                anchor_cache.mark_unreachable(self.name, _scout_anchor_cluster(dest), dimension=dim)

        breakout = memo.get_scout_breakout(dimension=dim) if overworld else None
        logs = total_logs(state)
        if breakout is not None and logs:
            memo.set_scout_breakout(None, dimension=dim)
            breakout = None
        breakout_allowed = (
            breakout is not None and not underground and st.get("on_ground") is True and st.get("alive", True)
            and not any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
            and not is_night_shelter_window(st) and not state.is_in_sealed_shelter()
            and not state.safety_intent and not state.active_escape_intent
        )

        def known_wood():
            return [e for e in memo.query("wood", dimension=dim, origin=st)
                    if e.status in ("untested", "reachable") and not _is_protected(e.pos)]

        woods = known_wood() if not logs else []
        wood_structure = False
        if breakout is not None and not woods:
            wood_structure, scanned = observe_breakout_timber(
                ex.client, memo, st, dim, scan=(r, ALL_LOGS + ALL_PLANKS) if breakout_allowed else None,
                usable_pos=lambda p: _is_valid_pos3(p) and not _is_protected(p, state=state),
            )
            if scanned:
                woods = known_wood()
        if breakout is not None and (woods or wood_structure):
            memo.set_scout_breakout(None, dimension=dim)
            card_hit("C-392", "确认原木或木结构证据，解除无木突围锁定")
            breakout_allowed = False

        target_wood, cur_wood_dist = None, 0.0
        if woods and (cand_dist := eye_to_block_dist(st, woods[0].pos)) > 28.0:
            target_wood, cur_wood_dist = woods[0], cand_dist
        wood_radar = (wooded_radar(memo, cur, dim) if overworld and not underground and not logs
                      and not (state.safety_intent or state.active_escape_intent) else None)
        badlands_detour = wood_radar is not None and bare(st.get("biome")).endswith("badlands")
        waterline = Waterline(ex, state, dim)
        across_banks = []

        # limit 适度放大至 250~350 以覆盖近处地表之外的远端陆地（bot_session.js 上限 500）
        land_radius, land_limit = min(r, 28), min(350, max(250, r * 7))
        land = ex.client.find_blocks(types=list(SAFE_GROUND), radius=land_radius, limit=land_limit)
        land_blocks = land.get("blocks") or []
        if overworld and (edges := memo.void_edges(dimension=dim)):
            if st.get("on_ground") and any(math.hypot(cur[0] - x, cur[2] - z) <= 10.0 for x, z in edges):
                x, y, z = map(math.floor, cur)
                if is_safe_solid_floor(_probe_block_name(
                    ex, [x, y - 1, z], anchor_cache, dim, reason="侦察立足地面撤销虚空边界",
                )):
                    memo.prune_void_edges_near(cur, dimension=dim)
            for block in land_blocks:
                p = block.get("pos")
                if isinstance(p, list) and len(p) == 3 and bare(block.get("name")) in SAFE_GROUND:
                    memo.prune_void_edges_near(p, dimension=dim)
        visited_grid = memo.visited_grid_cells(dimension=dim)
        cursor = memo.get_spiral_cursor(dimension=dim)
        theta = 2.0 * math.pi * (int(cursor["sector"]) % 8) / 8.0
        sux, suz = math.cos(theta), math.sin(theta)
        spawn = memo.get_spawn(dimension=dim)
        if spawn is not None:
            vx = float(spawn[0]) + float(cursor["radius"]) * sux - float(cur[0])
            vz = float(spawn[2]) + float(cursor["radius"]) * suz - float(cur[2])
            if (vlen := math.hypot(vx, vz)) >= 4.0:
                sux, suz = vx / vlen, vz / vlen
        recent_anchors = VISITED_ANCHORS[-24:]

        def near_recent_anchor(x: float, z: float) -> bool:
            return any(math.hypot(x - vx, z - vz) <= 6.0 for vx, vz in recent_anchors)

        naked_on_surface = (
            float(cur[1]) >= 56.0
            and not has_equipped_armor(state)
            and not any(state.count(w) > 0 for w in ("wooden_sword", "stone_sword", "iron_sword", "diamond_sword", "netherite_sword"))
        )
        cands, climb_cands, downhill_cands = [], [], []
        highland = overworld and cur[1] >= 75.0 and not st.get("in_water")
        outer_positions = set()
        wake_hop = self.chunk_wake_distance + 2.0 if self.chunk_wake_distance > 0.0 else 0.0

        def supplemental_land():
            # chain reaches this only after the original scan has filled the candidate lists.
            if len(land_blocks) < land_limit or land_radius < 14:
                return
            scanned = {tuple(p) for b in land_blocks if isinstance(p := b.get("pos"), list) and len(p) == 3}
            if (any(c[2] <= -max(wake_hop, 12.0) for c in cands) and (not highland or downhill_cands)
                    and any(math.hypot(x - cur[0], z - cur[2]) >= 14.0 for x, _, z in scanned)):
                return
            extra = sample_outer_land(ex.client, anchor_cache, cur, dimension=dim, radius=land_radius, ground_types=SAFE_GROUND)
            if overworld and memo.void_edges(dimension=dim):
                for b in extra:
                    memo.prune_void_edges_near(b["pos"], dimension=dim)
            outer_positions.update(tuple(b["pos"]) for b in extra if tuple(b["pos"]) not in scanned)
            if outer_positions:
                card_hit("C-427", "地表扫描近场饱和，补入净空已确认的外环落脚块")
                yield from (b for b in extra if tuple(b["pos"]) in outer_positions)

        for b in chain(land_blocks, supplemental_land()):
            p = b.get("pos")
            if not (isinstance(p, list) and len(p) == 3) or _is_protected(p, radius=8.0):
                continue
            if naked_on_surface and float(p[1]) < 54.0:
                continue
            if surfaced and float(p[1]) + 1.0 < scout_start_pos[1] - 2.0:
                continue  # 刚返表，不选井口以下的矿道站位。
            if memo.is_near_void_edge(p, dimension=dim, margin=8.0):
                continue
            dist = math.hypot(p[0] - cur[0], p[2] - cur[2])
            visited_pen = sum(2 if d < 8.0 else (1 if d < 14.0 else 0)
                              for vx, vz in recent_anchors for d in (math.hypot(p[0] - vx, p[2] - vz),))
            in_visited_grid = (math.floor(p[0]) // 32, math.floor(p[2]) // 32) in visited_grid
            # 仅对远距候选（>=12 格）优先奖励未访 32x32 粗网格，避免贴着网格边界的 5-9 格碎步压过 20+ 格远移
            grid_visited_pen = 0 if (not in_visited_grid and dist >= 12.0) else 1
            spiral_proj = (p[0] - cur[0]) * sux + (p[2] - cur[2]) * suz
            if target_wood is not None:
                cw = eye_to_block_dist({"pos": [p[0] + 0.5, p[1] + 1.0, p[2] + 0.5], "sneaking": st.get("sneaking")}, target_wood.pos)
                closer_to_wood = 0 if cw < cur_wood_dist - 8.0 else 1
                wood_order = cw if closer_to_wood == 0 else -dist
            else:
                closer_to_wood, wood_order = 1, -dist
            stand_dy = p[1] + 1 - cur[1]
            ground = bare(b.get("name"))
            if dist >= 5.0 and abs(stand_dy) <= 10.0:
                cands.append((grid_visited_pen, visited_pen, -dist, closer_to_wood, wood_order, -spiral_proj, ground, p))
            elif dist >= 3.0 and 10.0 < stand_dy <= 28.0:
                climb_cands.append((grid_visited_pen, visited_pen, stand_dy, closer_to_wood, wood_order, -spiral_proj, ground, p))
            elif highland and dist >= 5.0 and p[1] >= 54.0 and -18.0 <= stand_dy < -10.0:
                downhill_cands.append((grid_visited_pen, visited_pen, -dist, closer_to_wood, wood_order, -spiral_proj, ground, p))
            elif 2.0 <= dist < 5.0 and abs(stand_dy) <= 3.0 and (
                badlands_detour or (overworld and not underground and not nav._wet(st) and abs(stand_dy) <= 1.0
                                    and waterline.toward(cur, (p[0] + 0.5, p[1] + 1, p[2] + 0.5)) is not None)
            ):
                cands.append((grid_visited_pen, visited_pen, -dist, closer_to_wood, wood_order, -spiral_proj, ground, p))
        using_downhill = not cands and bool(downhill_cands)
        if using_downhill:
            cands = downhill_cands

        direction = None
        turned = False
        if breakout_allowed:
            if breakout.heading is None and (cands or climb_cands):
                breakout = ScoutBreakout.choose(cur, spawn or cur, (c[-1] for c in chain(cands, climb_cands)))
                memo.set_scout_breakout(breakout, dimension=dim)
                card_hit("C-392", "无木且补木挂起，从实见陆地锁定突围方位")
            if breakout.heading is not None:
                bearing = math.radians(breakout.heading)
                direction = math.cos(bearing), math.sin(bearing)

        attempted_recovery = False
        attempted_surface_route = False
        checked_canopy = False
        repeated_landing: Optional[list[float]] = None
        tried_stair_edges: set[tuple[tuple[int, int, int], int, int]] = set()

        def _dry_landed() -> bool:
            return (_dim_of(st) == dim and st.get("on_ground") and st.get("alive", True)
                    and not any(st.get(flag) for flag in ("in_water", "in_lava", "in_vehicle", "on_fire")))

        def _brake_landed() -> bool:
            if not _dry_landed() or nav._wet(st) or _brake_offset(cur[0], cur[2]) < brake_distance:
                return False
            x, y, z = block_cell(cur)
            support = _probe_block_name(
                ex, (x, y - 1, z), anchor_cache, dim, reason="连撞外迁核对禁区外实际落脚支撑",
            )
            return is_safe_solid_floor(support) and not is_tree_support(support)

        def _record_breakout_hop(origin=None) -> None:
            nonlocal breakout, turned
            if (direction is None or not _dry_landed() or st.get("submerged")
                    or state.safety_intent or state.active_escape_intent):
                return
            advanced = origin is not None and projection(direction, origin, cur) >= 1.0
            updated = breakout.after_hop(advanced=advanced)
            if updated != breakout:
                turned = updated.heading != breakout.heading
                breakout = updated
                memo.set_scout_breakout(breakout, dimension=dim)

        def _record_land_arrival(origin) -> None:
            _record_breakout_hop(origin)
            VISITED_ANCHORS.append((float(cur[0]), float(cur[2])))
            if _is_valid_pos3(cur):
                memo.mark_grid_visited(cur, dimension=dim)

        def _suspend_unchanged_exit(*, no_land: bool = False) -> Generator[dict, None, bool]:
            mine_stalled = underground and stalled_exit
            if not (mine_stalled or stalled_step or no_land or checked_canopy or repeated_landing is not None):
                return False
            end_st, end = _refresh_stance(ex, state)
            if (
                _dim_of(end_st) != dim or not end_st.get("alive", True)
                or any(end_st.get(flag) for flag in ("in_water", "in_lava", "in_vehicle", "on_fire"))
            ):
                return False
            if repeated_landing is not None and same_scout_recovery_area(end, repeated_landing):
                if end_st.get("on_ground") is False:
                    return False
                if (yield from self._local_exit(ex, state, end_st, end)):
                    return True
                raise EnvBlocked(
                    "探索反复落在同一凹坑，其他安全出口和上阶均未能脱困 "
                    f"(pos={[round(float(v), 1) for v in end]}, pick={best_pickaxe(state)}, "
                    f"placeables={total_placeable(state)}, protected={_is_protected(end)})",
                    missing_predicate="safe_scout_route",
                    searched_volume="可见陆地及近场落脚点、上阶和返程路点",
                    wake_on="pit_exit_or_inventory_changed",
                )
            if (
                math.dist(end, scout_start_pos) < 0.8
                and tuple(map(math.floor, end)) == tuple(map(math.floor, scout_start_pos))
            ):
                if (yield from self._local_exit(ex, state, end_st, end)):
                    return True
                if mine_stalled:
                    why = "地下寻路和近场脱困未能离开原处，挂起探图"
                elif stalled_step:
                    why = "近场阶梯卡停且其他安全路线未能离开原处，挂起探图"
                else:
                    why = "周边未找到可安全落脚的新陆地方块，近场恢复也未离开原处"
                raise EnvBlocked(
                    why,
                    missing_predicate="mine_exit_route" if mine_stalled else "safe_scout_route",
                    searched_volume="可见陆地及近场落脚点、上阶和返程路点",
                    wake_on="cell_or_inventory_changed",
                )
            return False

        def _crosses_water(dest) -> bool:
            if underground or nav._wet(st) or waterline.toward(cur, dest) is None:
                return False
            across_banks.append(dest)
            if water_entry_locked(state):
                card_hit("C-435", "夜间或返岸冷却期跳过跨水探陆落点")
            return True

        def _near_dry_retry(dest) -> bool:
            # Above ground the caller has already excluded observed crossings.
            return (_near_segment_retry(st, cur, dest)
                    and (not underground or waterline.toward(cur, dest) is None))

        def _try_coast_migration() -> Generator[dict, None, bool]:
            nonlocal st, cur
            if not across_banks or underground:
                return False
            st, cur = _refresh_stance(ex, state)
            if _dim_of(st) != dim:
                raise Replan("探图期间切换维度，停止短渡")
            if nav._wet(st):
                yield from _escape_before_scout()
                return True
            # Banks came from observed, clear anchors. A forest bearing only orders them.
            bearing = wood_radar.pos if wood_radar is not None else (target_wood.pos if target_wood else None)
            if bearing is not None:
                across_banks.sort(key=lambda dest: math.hypot(dest[0] - bearing[0] - 0.5, dest[2] - bearing[2] - 0.5))
            landed = yield from scout_coast(
                ex, state, waterline, cur, across_banks, lambda p: _is_protected(p, state=state),
            )
            if landed is None:
                return False
            st, cur = _refresh_stance(ex, state)
            if not landed and not nav._wet(st) and st.get("on_ground") is False:
                st = settle_dry_landing(ex, state)
                cur = st.get("pos") or cur
            if nav._wet(st):
                card_hit("C-435", "短渡或回撤未登岸，直接转就近寻岸")
                yield from _try_water_escape()
                if not nav_control.on_dry_ground(ex, st):
                    raise Replan("渡水后已尝试就近寻岸，仍未确认干地")
                return True
            if landed and _dim_of(st) == dim and nav_control.on_dry_ground(ex, st):
                VISITED_ANCHORS.append((float(cur[0]), float(cur[2])))
                memo.mark_grid_visited(cur, dimension=dim)
                return True
            return False

        def _try_canopy_descent() -> Generator[dict, None, bool]:
            """Use only observed, supported steps off the canopy, not a direct drop to distant land."""
            nonlocal st, cur, checked_canopy
            if dim.removeprefix("minecraft:") != "overworld" or any(
                st.get(flag) for flag in ("in_water", "in_lava", "in_vehicle", "on_fire")
            ):
                return False
            ix, fy, iz = map(math.floor, cur)
            support = _probe_block_name(ex, [ix, fy - 1, iz], dim=dim, reason="侦察树冠短降起点支撑")
            if not is_tree_support(support or ""):
                return False
            checked_canopy = True

            st = settle_dry_landing(ex, state)
            cur = st.get("pos") or state.pos
            if not _dry_landed() or tuple(map(math.floor, cur)) != (ix, fy, iz):
                return False
            # Two cardinal steps at most; an intermediate cell must be level and have its own floor.
            columns = [(ix + dx, iz + dz) for dx in range(-2, 3) for dz in range(-2, 3)
                       if 1 <= abs(dx) + abs(dz) <= 2]

            def descent_levels() -> tuple[dict[tuple[int, int], int], set[tuple[int, int]]]:
                blocks = terrain_blocks(
                    ex.client, ((x, y, z) for x, z in columns for y in range(fy - 4, fy + 2)),
                    dimension=dim, force=True, opaque=False, need_props=_snow_layers, reason="侦察树冠短降路线",
                )
                levels, tree_columns = {}, set()
                for x, z in columns:
                    if not is_clear_space(blocks.get((x, fy + 1, z))):
                        continue
                    for y in range(fy, fy - 5, -1):
                        block = blocks.get((x, y, z))
                        if is_clear_space(block):
                            continue
                        name = bare((block or {}).get("name"))
                        tree = is_tree_support(name)
                        if y < fy and (tree or name in SAFE_GROUND and name not in _SCOUT_UNSTABLE_STEP_FLOORS):
                            if not _is_protected((x, y + 1, z)):
                                levels[x, z] = y + 1
                                if tree:
                                    tree_columns.add((x, z))
                        break
                return levels, tree_columns

            dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))

            def drop_cells(levels):
                for dx, dz in dirs:
                    x, z = ix + dx, iz + dz
                    if (level := levels.get((x, z))) == fy:
                        yield from ((x + ax, y, z + az) for ax, az in dirs
                                    if (y := levels.get((x + ax, z + az))) is not None and y < fy)
                    elif level is not None:
                        yield x, level, z

            levels, tree_columns = descent_levels()
            drops = set(drop_cells(levels))

            def descent_order(p):
                if handoff is None:
                    progress = 0
                elif not wood_canopy.same_canopy(handoff.origin, (p[0] + 0.5, p[1], p[2] + 0.5)):
                    progress = 0
                else:
                    # Prefer a one-block drop with a known onward step over bouncing back onto a dead end.
                    progress = 1 if any(
                        0 < p[1] - levels.get((p[0] + dx, p[2] + dz), p[1]) <= 3 for dx, dz in dirs
                    ) else 2
                return progress, p[1], abs(p[0] - ix) + abs(p[2] - iz), p

            ordered_drops = sorted(drops, key=descent_order)
            if brake_distance > 0:
                outside_drops = [p for p in ordered_drops if _brake_offset(p[0] + 0.5, p[2] + 0.5) >= brake_distance]
                if len(outside_drops) < len(ordered_drops):
                    card_hit("C-833", "树冠短降跳过禁区内落脚格")
                ordered_drops = outside_drops

            def on_tree(p):
                return (p[0], p[2]) in tree_columns

            tree_was_first = bool(ordered_drops and on_tree(ordered_drops[0]))
            ordered_drops.sort(key=on_tree)
            usable = drops
            for x, y, z in ordered_drops[:3]:
                if usable is None:
                    fresh_levels, _ = descent_levels()
                    usable = set(drop_cells(fresh_levels))
                if (x, y, z) not in usable:
                    continue
                if has_terrain_view(ex.client):
                    usable = None
                dest = [x + 0.5, float(y), z + 0.5]
                if tree_was_first and (x, z) not in tree_columns:
                    card_hit("C-658", "ScoutIsland 短降优先尝试非树冠落点")
                try:
                    moved = _bounded_move_to(ex, dest, rng=0.4, timeout=8.0)
                except Replan as e:
                    code = _starter_move_failure(ex, e)
                    yield rec("move_to", pos=dest, error_code=code, reason="scout_canopy_descent")
                else:
                    yield rec("move_to", moved, pos=dest, reason="scout_canopy_descent")
                    _check_local_action(moved)
                st = settle_dry_landing(ex, state)
                cur = st.get("pos") or state.pos
                cell = tuple(map(math.floor, cur))
                if not _dry_landed():
                    return False
                if cell == (x, y, z):
                    VISITED_ANCHORS.append((float(cur[0]), float(cur[2])))
                    memo.mark_grid_visited(cur, dimension=dim)
                    return True
                if cell != (ix, fy, iz):
                    return False
            return False

        handoff = self.wood_descent
        if handoff is not None:
            # A one-block step may lead to another safe step but does not reopen wood by itself.
            for _ in range(2):
                if state.world_scope() != handoff.scope or not (yield from _try_canopy_descent()):
                    break
                if handoff.landed_outside(state, st):
                    card_hit("C-209", "ScoutIsland 经已核验的短降落点离开旧树冠")
                    return
            raise Replan("未确认离开旧树冠，停止短降")

        def _try_staircase_climb_out(
            *,
            allow_above_sea: bool = False,
            min_target_y: Optional[float] = None,
            goal_y: Optional[float] = None,
        ) -> Generator[dict, None, bool]:
            """被周围方块围困在矿井/地表凹坑时，优先持镐或徒手挖软壁开 1~4 级 1x2 阶梯，否则用两列交替 step_up_1x2 连续垫块搭路脱困。"""
            nonlocal st, cur, stalled_exit, stalled_step
            if not allow_above_sea and cur[1] >= 62.0:
                return False
            start_y = float(cur[1])
            has_higher_goal = goal_y is not None and goal_y > start_y + 0.5
            if start_y >= 62.0 and not has_higher_goal:
                ix, fy, iz = block_cell(cur)
                sides = [(ix + dx, iz + dz) for dx, dz in CARDINALS]
                walls = terrain_blocks(
                    ex.client, ((x, y, z) for x, z in sides for y in (fy, fy + 1)),
                    cache=_voxel_cache(state), dimension=dim, opaque=False, require_snapshot=True,
                    reason="侦察地表三面坑壁",
                )
                if sum(any(bare(walls.get((x, y, z), {}).get("name")) in _SCOUT_PIT_WALLS
                           for y in (fy, fy + 1)) for x, z in sides) < 3:
                    card_hit("C-412", "地表无更高目标且未证实三面坑壁，拒绝向上开梯或垫块")
                    return False
            vc = _voxel_cache(state)
            unsafe = {"water", "lava", "flowing_water", "flowing_lava", "bedrock", "crafting_table"}
            liquids = {"water", "lava", "flowing_water", "flowing_lava"}
            falling_solids = {"sand", "red_sand", "gravel"}
            soft_diggable = {
                "dirt", "grass_block", "coarse_dirt", "podzol", "rooted_dirt",
                "sand", "red_sand", "gravel", "mud", "clay", "snow_block", "snow",
                "short_grass", "tall_grass", "leaf_litter",
            }
            harvestable_placeable = {
                "dirt", "grass_block", "coarse_dirt", "podzol", "rooted_dirt",
                "sand", "red_sand", "gravel", "mud", "clay",
            }
            pickaxe_harvestable = {
                "stone", "cobblestone", "deepslate", "cobbled_deepslate",
                "andesite", "diorite", "granite", "tuff", "sandstone", "red_sandstone", "netherrack",
            }
            target_y = max(start_y, float(min_target_y) if min_target_y is not None else start_y)
            climb_cap_y = (
                min(start_y + 5.0, goal_y)
                if has_higher_goal
                else target_y + 3.5
            )

            def cardinal_cells(x, y, z, depths, heights):
                return ((x + dx * d, y + h, z + dz * d)
                        for dx, dz in CARDINALS for d in depths for h in heights)

            names = {}

            def material(pos):
                return bare(_scan_block(ex, vc, pos, dim, names).get("name", ""))

            def clear_at(x, y, z):
                return is_clear_space(_scan_block(ex, vc, [x, y, z], dim, names,
                                                  opaque=True, need_props=_snow_layers))

            def corridor(x, y, z, dx, dz, length):
                for k in range(1, length + 1):
                    px, pz = x + dx * k, z + dz * k
                    mid_b = clear_at(px, y, pz)
                    mid_h = clear_at(px, y + 1, pz)
                    mid_f = material([px, y - 1, pz])
                    if not (mid_f and mid_f not in AIR and mid_f not in unsafe and mid_b and mid_h):
                        break
                    yield k

            def step_cells(x, y, z, dirs):
                yield x, y + 2, z
                yield from ((x + dx, y + h, z + dz) for dx, dz in dirs for h in range(4))

            # 若身处已知保护区（禁挖禁放），先沿远离最近保护区中心的方向移出 6 格边界再开梯/搭路
            if _is_protected(cur, radius=6.0) and PROTECTED_ZONES:
                nearest_p = min(PROTECTED_ZONES, key=lambda pt: math.hypot(cur[0] - pt[0], cur[2] - pt[1]))
                away_x, away_z = cur[0] - nearest_p[0], cur[2] - nearest_p[1]
                away_len = math.hypot(away_x, away_z)
                ux, uz = (away_x / away_len, away_z / away_len) if away_len >= 0.1 else (1.0, 0.0)
                ordered_dirs = sorted(
                    ((1, 0), (-1, 0), (0, 1), (0, -1)),
                    key=lambda d: -(d[0] * ux + d[1] * uz),
                )
                ix0, fy0, iz0 = math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2])
                exit_names = None
                for dx, dz in ordered_dirs:
                    if exit_names is None:
                        exit_names = section_names(
                            ex.client, cardinal_cells(ix0, fy0, iz0, range(1, 8), (-1, 0, 1)),
                            dimension=dim, reason="侦察脱离保护区连续干地与净空",
                        )
                    names = exit_names
                    best_k = 0
                    for best_k in corridor(ix0, fy0, iz0, dx, dz, 7):
                        px, pz = ix0 + dx * best_k, iz0 + dz * best_k
                        if not _is_protected([px + 0.5, float(fy0), pz + 0.5], radius=6.0):
                            break
                    if best_k >= 1:
                        exit_dest = [ix0 + dx * best_k + 0.5, float(fy0), iz0 + dz * best_k + 0.5]
                        exit_names = None
                        try:
                            moved_p = _bounded_move_to(ex, exit_dest, rng=0.4)
                        except Replan as e:
                            code = _starter_move_failure(ex, e)
                            yield rec("move_to", pos=exit_dest, fingerprints=hits, error_code=code)
                            continue
                        yield rec("move_to", moved_p, pos=exit_dest, fingerprints=hits)
                        _check_local_action(moved_p)
                        st, cur = _refresh_stance(ex, state)
                        if not _is_protected(cur, radius=6.0):
                            break

            def _is_soft(name: str) -> bool:
                return name in soft_diggable or name.endswith("_leaves")

            def _valid_step_dir(
                ix: int, fy: int, iz: int, dx: int, dz: int, has_pick: bool,
                *, allow_falling_solid: bool = False,
            ) -> bool:
                nx, nz = ix + dx, iz + dz
                if ((ix, fy, iz), nx, nz) in tried_stair_edges:
                    return False
                if (_is_protected([nx, fy, nz])
                        or any(_is_protected([nx, fy + k, nz], state=state) for k in (1, 2))):
                    return False
                floor_n = material([nx, fy, nz])
                if not floor_n or floor_n in AIR or floor_n in unsafe:
                    return False
                roof_n = material([nx, fy + 3, nz])
                head_n = material([ix, fy + 2, iz])
                s1_n = material([nx, fy + 1, nz])
                s2_n = material([nx, fy + 2, nz])
                if roof_n in liquids or any(bn in unsafe for bn in (head_n, s1_n, s2_n)):
                    return False
                if head_n and head_n not in AIR and _is_protected([ix, fy + 2, iz], state=state):
                    return False
                if not allow_falling_solid and roof_n in falling_solids:
                    return False
                if not has_pick and any(bn and bn not in AIR and not _is_soft(bn) for bn in (head_n, s1_n, s2_n)):
                    return False
                return True

            dug_any_stair = False
            last_stair_dir: Optional[tuple[int, int]] = None
            state.refresh_inventory(ex.client)
            # 已知上方目标高度（如地表 Y=64）时单次允许连续挖 8 级，避免每挖 2 级就退回外层重规划+12s冷却+3次死寻路；
            # 无明确 goal_y（如纯地下盲探）时维持 2 级步进保持快响应。
            stair_max_steps = 8 if (goal_y is not None and float(goal_y) > start_y + 1.5) else 4
            stair_stop_y = (
                min(start_y + 8.0, float(goal_y)) - 0.2
                if (goal_y is not None and float(goal_y) > start_y + 1.5)
                else target_y + 1.5
            )
            for _step in range(stair_max_steps):
                if float(cur[1]) > stair_stop_y:
                    break
                pick = best_pickaxe(state)
                ix, fy, iz = math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2])
                chosen_dir = None
                used_falling_solid = False
                overhead_cells: list[list[int]] = [[ix, fy + 2, iz]]
                dir_order: list[tuple[int, int]] = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                if last_stair_dir in dir_order:
                    dir_order.remove(last_stair_dir)
                    dir_order.insert(0, last_stair_dir)
                if has_terrain_view(ex.client):
                    names = section_names(
                        ex.client, chain(step_cells(ix, fy, iz, dir_order),
                                         cardinal_cells(ix, fy, iz, range(1, 5), range(-1, 4))),
                        dimension=dim, reason="侦察挖阶梯候选和接近路线",
                    )
                else:
                    names = _prefetch_blocks(
                        ex, vc, list(step_cells(ix, fy, iz, dir_order)), dim, reason="侦察挖阶梯相邻候选",
                    )
                for allow_fs in (False, True):
                    for dx, dz in dir_order:
                        if _valid_step_dir(ix, fy, iz, dx, dz, bool(pick), allow_falling_solid=allow_fs):
                            chosen_dir = (ix + dx, fy, iz + dz)
                            used_falling_solid = allow_fs
                            last_stair_dir = (dx, dz)
                            break
                    if chosen_dir is not None:
                        break
                if chosen_dir is None:
                    # 凹坑中央四邻均为空时，沿四向扫描 1~3 格内的坑壁并先贴近再向上挖阶梯；
                    # 先找非流沙/砂砾顶，若四向全为沙/砂砾坑则降级允许向沙/砂砾方向开凿。
                    approach_names = names
                    for allow_fs in (False, True):
                        for step_dist in (1, 2, 3):
                            for dx, dz in dir_order:
                                if approach_names is None:
                                    approach_names = section_names(
                                        ex.client, cardinal_cells(ix, fy, iz, range(1, 5), range(-1, 4)),
                                        dimension=dim, reason="侦察坑内接近可开凿阶梯",
                                    )
                                names = approach_names
                                mx, mz = ix + dx * step_dist, iz + dz * step_dist
                                if not _valid_step_dir(mx, fy, mz, dx, dz, bool(pick), allow_falling_solid=allow_fs):
                                    continue
                                path_clear = max(corridor(ix, fy, iz, dx, dz, step_dist), default=0) == step_dist
                                if not path_clear:
                                    continue
                                step_dest = [mx + 0.5, float(fy), mz + 0.5]
                                approach_names = None
                                try:
                                    moved_m = _bounded_move_to(ex, step_dest, rng=0.4)
                                except Replan as e:
                                    code = _starter_move_failure(ex, e)
                                    yield rec("move_to", pos=step_dest, fingerprints=hits, error_code=code)
                                    continue
                                yield rec("move_to", moved_m, pos=step_dest, fingerprints=hits)
                                _check_local_action(moved_m)
                                st, cur = _refresh_stance(ex, state)
                                ix, fy, iz = math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2])
                                names = section_names(
                                    ex.client, chain(step_cells(ix, fy, iz, ((dx, dz),)),
                                                     step_cells(mx, fy, mz, ((dx, dz),)) if step_dist == 1 else ()),
                                    dimension=dim, reason="侦察贴壁移动后重新选阶",
                                )
                                if _valid_step_dir(ix, fy, iz, dx, dz, bool(pick), allow_falling_solid=allow_fs):
                                    chosen_dir = (ix + dx, fy, iz + dz)
                                    overhead_cells = [[ix, fy + 2, iz]]
                                    used_falling_solid = allow_fs
                                    last_stair_dir = (dx, dz)
                                elif step_dist == 1 and _valid_step_dir(mx, fy, mz, dx, dz, bool(pick), allow_falling_solid=allow_fs):
                                    chosen_dir = (mx + dx, fy, mz + dz)
                                    overhead_cells = [[mx, fy + 2, mz]]
                                    used_falling_solid = allow_fs
                                    last_stair_dir = (dx, dz)
                                break
                            if chosen_dir is not None:
                                break
                        if chosen_dir is not None:
                            break
                if chosen_dir is None:
                    break
                nx, fy, nz = chosen_dir
                dig_targets = [
                    p for p in (*overhead_cells, [nx, fy + 1, nz], [nx, fy + 2, nz])
                    if (bn := material(p)) and bn not in AIR
                ]
                if dig_targets and pick and bare((state.st.get("held") or {}).get("name")) != pick:
                    yield rec("equip", ex.equip(pick, "hand"), item=pick)
                    st, cur = _refresh_stance(ex, state)
                stair_dig_aborted = False
                dig_names = names
                for i, dig_pos in enumerate(dig_targets):
                    if dig_names is None:
                        dig_names = section_names(
                            ex.client, (block_cell(p) for p in dig_targets[i:]),
                            dimension=dim, force=True, reason="侦察挖阶后重新核对剩余挖掘格",
                        )
                    if i:
                        name = bare(_scan_block(ex, vc, dig_pos, dim, dig_names, force=True).get("name"))
                        if name in AIR:
                            continue
                        if not name or name in unsafe or (not pick and not _is_soft(name)):
                            stair_dig_aborted = True
                            break
                    dig_names = None
                    try:
                        # 挖脱困阶梯一律 collect=False，避免官方服每挖一块额外触发 2~5s 捡掉落物寻路
                        yield from nav.dig_with_recovery(ex, state, dig_pos, collect=False)
                    except Replan as e:
                        code_dig, _ = failure(e)
                        if code_dig == "nothing_to_dig":
                            vc and vc.invalidate(dig_pos, dimension=dim)
                            yield rec("dig", pos=dig_pos, error_code="nothing_to_dig")
                            continue
                        if code_dig == "protected_region":
                            _mark_protected(dig_pos)
                            stair_dig_aborted = True
                            break
                        raise
                    vc and vc.invalidate(dig_pos, dimension=dim)
                    dug_any_stair = True
                    # 沙/砂砾顶开挖后若塌落补位，最多补清 2 块防止卡住阶梯口
                    if used_falling_solid:
                        for _ in range(2):
                            refill = bare(_get_block(ex, vc, dig_pos, dim, force=True).get("name", ""))
                            if refill not in falling_solids:
                                break
                            try:
                                yield from nav.dig_with_recovery(ex, state, dig_pos, collect=False, target_name=refill)
                            except Replan as e:
                                if failure(e)[0] == "nothing_to_dig":
                                    vc and vc.invalidate(dig_pos, dimension=dim)
                                    break
                                if failure(e)[0] == "protected_region":
                                    _mark_protected(dig_pos)
                                    stair_dig_aborted = True
                                    break
                                raise
                            vc and vc.invalidate(dig_pos, dimension=dim)
                    if stair_dig_aborted:
                        break
                if stair_dig_aborted:
                    break
                up_dest = [nx + 0.5, float(fy + 1), nz + 0.5]
                before_step_pos = list(cur)
                origin = (overhead_cells[0][0], fy, overhead_cells[0][2])
                if underground:
                    tried_stair_edges.add((origin, nx, nz))
                try:
                    moved_u = _bounded_move_to(ex, up_dest, rng=0.4)
                except Replan as e:
                    code = _starter_move_failure(ex, e)
                    yield rec("move_to", pos=up_dest, fingerprints=hits, error_code=code)
                    if overworld and code == "stalled":
                        stalled_exit = stalled_step = True
                        tried_stair_edges.add((origin, nx, nz))
                        # /stop can release a stuck pathfinder mid-hop; reobserve after landing.
                        st = settle_dry_landing(ex, state)
                        cur = st.get("pos") or state.pos
                        if (
                            _dim_of(st) == dim and st.get("pos")
                            and (yield from _jump_stalled_scout_step(ex, st, origin, nx, nz))
                        ):
                            st = settle_dry_landing(ex, state)
                            cur = st.get("pos") or state.pos
                        if not _dry_landed():
                            return False
                        if tuple(map(math.floor, cur)) != (nx, fy + 1, nz):
                            continue
                    else:
                        st, cur = _refresh_stance(ex, state)
                        if not underground:
                            break
                else:
                    yield rec("move_to", moved_u, pos=up_dest, fingerprints=hits)
                    _check_local_action(moved_u)
                    st, cur = _refresh_stance(ex, state)
                if underground:
                    if tuple(map(math.floor, cur)) != (nx, fy + 1, nz):
                        continue
                elif math.dist(cur, before_step_pos) < 0.35:
                    break
                if pick and bare((st.get("held") or {}).get("name")) != pick:
                    state.refresh_inventory(ex.client)

            escaped_up = float(cur[1]) > target_y + 0.5
            # 挖阶梯未成功抬升（或仅跨上了已有 1 格低台但仍远低于目标高度）时，用两列交替 step_up_1x2 连续搭块攀升（最多 5 级），
            # 背包无垫块时优先就近安全挖取 1~3 块软土（有镐时亦自动挖石头获取圆石）充当垫脚料；途中遇到高一格坑沿即直接跨出。
            if (not escaped_up) or (not dug_any_stair and float(cur[1]) < climb_cap_y - 0.2):
                state.refresh_inventory(ex.client)
                if total_placeable(state) == 0:
                    ix, fy, iz = math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2])
                    pick_h = best_pickaxe(state)
                    allowed_harvest = harvestable_placeable | (pickaxe_harvestable if pick_h else set())
                    harvested = 0
                    harvest_names = None
                    for dy_off in (0, -1):
                        if harvested >= 3:
                            break
                        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            if harvested >= 3:
                                break
                            hp = [ix + dx, fy + dy_off, iz + dz]
                            if _is_protected(hp, state=state):
                                continue
                            if harvest_names is None:
                                harvest_names = section_names(
                                    ex.client, (
                                        (ix + dx + ax, fy + dy, iz + dz + az)
                                        for dx, dz in CARDINALS for ax, az in ((0, 0), *CARDINALS)
                                        for dy in (-2, -1, 0, 1)
                                    ),
                                    dimension=dim, reason="侦察垫脚料材质及邻近流体",
                                )
                            names = harvest_names
                            hname = material(hp)
                            if hname not in allowed_harvest:
                                continue
                            if dy_off == -1:
                                under_h = material([hp[0], hp[1] - 1, hp[2]])
                                if not under_h or under_h in AIR or under_h in unsafe:
                                    continue
                            near_liquid = any(
                                material([hp[0] + adx, hp[1] + ady, hp[2] + adz]) in liquids
                                for adx, ady, adz in ((0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
                            )
                            if near_liquid:
                                continue
                            harvest_names = None
                            if hname in pickaxe_harvestable and pick_h and bare((state.st.get("held") or {}).get("name")) != pick_h:
                                yield rec("equip", ex.equip(pick_h, "hand"), item=pick_h)
                                st, cur = _refresh_stance(ex, state)
                            try:
                                yield from nav.dig_with_recovery(ex, state, hp, collect=True, target_name=hname)
                            except Replan as e:
                                code_h, _ = failure(e)
                                if code_h in ("replan", "interrupted") or "抢占" in str(e):
                                    raise
                                if code_h == "protected_region":
                                    _mark_protected(hp)
                                continue
                            vc and vc.invalidate(hp, dimension=dim)
                            harvested += 1
                    if harvested > 0:
                        state.refresh_inventory(ex.client)
                        st, cur = _refresh_stance(ex, state)

                # 宽坑中央搭柱前先贴近坑壁（1~3 格内），确保搭到顶后可直接跨上坑沿而非悬在坑中央孤柱上
                if total_placeable(state) > 0:
                    ix, fy, iz = math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2])

                    def wall_route_names():
                        return section_names(
                            ex.client, cardinal_cells(ix, fy, iz, range(1, 5), (-1, 0, 1)),
                            dimension=dim, reason="侦察搭柱前寻找连续干地与坑壁",
                        )

                    approach_names = names = wall_route_names()
                    adjacent_wall = any(
                        (wn := material([ix + dx, fy, iz + dz]))
                        and wn not in AIR and wn not in unsafe
                        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    )
                    if not adjacent_wall:
                        approached = False
                        for step_dist in (1, 2, 3):
                            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                if approach_names is None:
                                    approach_names = wall_route_names()
                                names = approach_names
                                wx, wz = ix + dx * (step_dist + 1), iz + dz * (step_dist + 1)
                                wall_n = material([wx, fy, wz])
                                if not wall_n or wall_n in AIR or wall_n in unsafe:
                                    continue
                                path_clear = max(corridor(ix, fy, iz, dx, dz, step_dist), default=0) == step_dist
                                if not path_clear:
                                    continue
                                wall_dest = [ix + dx * step_dist + 0.5, float(fy), iz + dz * step_dist + 0.5]
                                approach_names = None
                                try:
                                    moved_w = _bounded_move_to(ex, wall_dest, rng=0.4)
                                except Replan as e:
                                    code = _starter_move_failure(ex, e)
                                    yield rec("move_to", pos=wall_dest, fingerprints=hits, error_code=code)
                                    continue
                                yield rec("move_to", moved_w, pos=wall_dest, fingerprints=hits)
                                _check_local_action(moved_w)
                                st, cur = _refresh_stance(ex, state)
                                approached = True
                                break
                            if approached:
                                break

                pillar_cols: set[tuple[int, int]] = set()
                for _layer in range(6):
                    if float(cur[1]) >= climb_cap_y - 0.2:
                        break
                    ix, fy, iz = math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2])
                    names = section_names(
                        ex.client, ((ix, fy + dy, iz) for dy in (2, 3)),
                        dimension=dim, reason="侦察搭柱头顶净空及顶板",
                    )
                    head_blk = _scan_block(ex, vc, [ix, fy + 2, iz], dim, names, need_props=_snow_layers)
                    if not is_clear_space(head_blk):
                        head_name = bare(head_blk.get("name", ""))
                        roof_above = material([ix, fy + 3, iz])
                        state.refresh_inventory(ex.client)
                        pick = best_pickaxe(state)
                        can_clear_head = (
                            bool(head_name)
                            and head_name not in unsafe
                            and roof_above not in liquids
                            and not _is_protected([ix, fy + 2, iz], state=state)
                            and (bool(pick) or _is_soft(head_name))
                        )
                        if not can_clear_head:
                            break
                        if pick and bare((state.st.get("held") or {}).get("name")) != pick:
                            yield rec("equip", ex.equip(pick, "hand"), item=pick)
                            st, cur = _refresh_stance(ex, state)
                        head_cleared = True
                        for _ in range(3):
                            try:
                                yield from nav.dig_with_recovery(ex, state, [ix, fy + 2, iz], collect=False)
                            except Replan as e:
                                code_d, _ = failure(e)
                                if code_d in ("replan", "interrupted") or "抢占" in str(e):
                                    raise
                                if code_d == "protected_region":
                                    _mark_protected([ix, fy + 2, iz])
                                if code_d == "nothing_to_dig":
                                    vc and vc.invalidate([ix, fy + 2, iz], dimension=dim)
                                    break
                                head_cleared = False
                                break
                            vc and vc.invalidate([ix, fy + 2, iz], dimension=dim)
                            refill_h = bare(_get_block(ex, vc, [ix, fy + 2, iz], dim, force=True).get("name", ""))
                            if refill_h not in falling_solids:
                                break
                        if not head_cleared:
                            break

                    # 已至少抬升 1 格后，先检查是否已触达非搭柱坑沿（高 1 格且上方两格净空）：跨出无需额外垫块
                    if _layer > 0:
                        stepped_rim = False
                        rim_names = None
                        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            rx, rz = ix + dx, iz + dz
                            if (rx, rz) in pillar_cols or _is_protected([rx, fy, rz]):
                                continue
                            if rim_names is None:
                                rim_names = section_names(
                                    ex.client, cardinal_cells(ix, fy, iz, (1,), (0, 1, 2)),
                                    dimension=dim, reason="侦察搭柱跨出非搭柱坑沿",
                                )
                            names = rim_names
                            rim_floor = material([rx, fy, rz])
                            if not rim_floor or rim_floor in AIR or rim_floor in unsafe:
                                continue
                            if not (clear_at(rx, fy + 1, rz) and clear_at(rx, fy + 2, rz)):
                                continue
                            rim_dest = [rx + 0.5, float(fy + 1), rz + 0.5]
                            before_rim_y = float(cur[1])
                            rim_names = None
                            try:
                                moved_r = _bounded_move_to(ex, rim_dest, rng=0.4)
                            except Replan as e:
                                code = _starter_move_failure(ex, e)
                                yield rec("move_to", pos=rim_dest, fingerprints=hits, error_code=code)
                                continue
                            yield rec("move_to", moved_r, pos=rim_dest, fingerprints=hits)
                            _check_local_action(moved_r)
                            st, cur = _refresh_stance(ex, state)
                            if float(cur[1]) >= before_rim_y + 0.5:
                                stepped_rim = True
                                break
                        if stepped_rim:
                            break

                    if _layer >= 5:
                        break
                    state.refresh_inventory(ex.client)
                    avail_blocks = total_placeable(state)
                    if avail_blocks < 1:
                        break

                    # 挑选相邻列构建 1 块或两列交替 2 块台阶
                    names = section_names(
                        ex.client, chain(
                            cardinal_cells(ix, fy, iz, (1,), range(-2, 3)),
                            ((ix + dx + ax, fy + 1, iz + dz + az)
                             for dx, dz in CARDINALS for ax, az in CARDINALS),
                        ),
                        dimension=dim, reason="侦察交替垫脚列净空及支撑",
                    )
                    step_options: list[tuple[tuple[int, int, int], int, int, list[list[int]]]] = []
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, nz = ix + dx, iz + dz
                        if _is_protected([nx, fy, nz]):
                            continue
                        if not (
                            clear_at(nx, fy, nz) and clear_at(nx, fy + 1, nz) and clear_at(nx, fy + 2, nz)
                        ):
                            continue
                        below1_blk = _scan_block(ex, vc, [nx, fy - 1, nz], dim, names, need_props=_snow_layers)
                        below1 = bare(below1_blk.get("name", ""))
                        place_seq: list[list[int]] = []
                        if below1 and below1 not in AIR and below1 not in unsafe:
                            place_seq = [[nx, fy, nz]]
                        elif is_clear_space(below1_blk) and not _is_protected([nx, fy - 1, nz]):
                            below2 = material([nx, fy - 2, nz])
                            if below2 and below2 not in AIR and below2 not in unsafe:
                                place_seq = [[nx, fy - 1, nz], [nx, fy, nz]]
                        if not place_seq or avail_blocks < len(place_seq):
                            continue
                        is_partner = 0 if (_layer > 0 and (nx, nz) in pillar_cols) else 1
                        near_wall = 0 if any(
                            (wn := material([nx + wdx, fy + 1, nz + wdz]))
                            and wn not in AIR and wn not in unsafe
                            for wdx, wdz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        ) else 1
                        step_options.append(((is_partner, near_wall, len(place_seq)), nx, nz, place_seq))

                    if not step_options:
                        break
                    if cur[1] >= 64.0:
                        x, y, z = block_cell(cur)
                        below = [(x, y - 1, z), (x, y - 2, z)]
                        sides = [(x + dx, y - 1, z + dz) for dx, dz in CARDINALS]
                        base = terrain_blocks(
                            ex.client, below + sides, cache=vc, dimension=dim, opaque=False, require_snapshot=True,
                            reason="侦察孤柱垫块材质与周围悬空",
                        )
                        if (all(bare(base.get(p, {}).get("name")) in _SCOUT_PILLAR_BLOCKS for p in below)
                                and sum(bare(base.get(p, {}).get("name")) in AIR for p in sides) >= 3):
                            card_hit("C-412", "脚下两格为垫块且三面悬空，停止续垫孤柱")
                            return False
                    step_options.sort(key=lambda item: item[0])
                    climbed_layer = False
                    for _, nx, nz, place_seq in step_options:
                        up_dest = [nx + 0.5, float(fy + 1), nz + 0.5]
                        before_y = float(cur[1])
                        try:
                            pref = pick_placeable(state)
                            use_item = pref if state.count(pref) >= len(place_seq) else None
                            yield from nav.step_up_1x2(ex, state, place_seq, item=use_item)
                            for placed_p in place_seq:
                                vc and vc.invalidate(placed_p, dimension=dim)
                            moved_u = _bounded_move_to(ex, up_dest, rng=0.4)
                            yield rec("move_to", moved_u, pos=up_dest, fingerprints=hits)
                            _check_local_action(moved_u)
                            st, cur = _refresh_stance(ex, state)
                        except Replan as e:
                            code_s, _ = failure(e)
                            if code_s in ("replan", "interrupted") or "抢占" in str(e):
                                raise
                            if code_s == "protected_region":
                                _mark_protected(place_seq[0])
                            if code_s in _STARTER_MOVE_FAILURES:
                                code_s = _starter_move_failure(ex, e)
                                yield rec("move_to", pos=up_dest, fingerprints=hits, error_code=code_s)
                            continue
                        if float(cur[1]) >= before_y + 0.5:
                            pillar_cols.add((ix, iz))
                            pillar_cols.add((nx, nz))
                            climbed_layer = True
                            break
                    if not climbed_layer:
                        break
                if underground:
                    st, cur = _refresh_stance(ex, state)
                escaped_up = float(cur[1]) > target_y + 0.5

            if escaped_up:
                RECENT_RECOVERY_LANDINGS.clear()
                VISITED_ANCHORS.append((float(cur[0]), float(cur[2])))
                if _is_valid_pos3(cur):
                    memo.mark_grid_visited(cur, dimension=dim)
            return escaped_up

        def _recover_with_guard(dest_hint) -> Generator[dict, None, bool]:
            nonlocal st, cur, repeated_landing

            def excluded(pos) -> bool:
                return (_is_protected(pos) or scout_trapped(state, block_cell(pos))
                        or (direction is not None and projection(direction, origin, pos) <= 0.0)
                        or (bool(cooled) and scout_heading(origin, pos) in cooled))

            def observe(step: dict) -> None:
                nonlocal saw_early_stall, cooled
                if step["op"] == "move_to_recover" and _remember_early_stall(
                    origin, step["pos"], step.get("error_code"), step.get("error_msg"),
                ):
                    saw_early_stall = True
                    cooled = memo.scout_stalled_headings(origin, dimension=dim)

            # recover_move 每轮只选一个有净空的相邻落点；仍在同一干燥格才重观察一次。
            for _ in range(2):
                origin = cur
                cooled = memo.scout_stalled_headings(origin, dimension=dim)
                saw_early_stall = False
                hint = dest_hint
                if hint is not None and cooled and scout_heading(origin, hint) in cooled:
                    hint = None
                escaped, arrived = yield from _run_nav_recovery(
                    ex, state, origin, dest=hint, stalled=stalled_exit, protected_fn=excluded, observe_step=observe,
                )
                st, cur = state.st, arrived
                if (
                    escaped or not saw_early_stall or _dim_of(st) != dim
                    or not st.get("on_ground") or not st.get("alive", True)
                    or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
                    or tuple(map(math.floor, cur)) != tuple(map(math.floor, origin))
                ):
                    break
            if not escaped:
                return False
            st, cur = _refresh_stance(ex, state)
            if not _record_recovery_landing(arrived):
                repeated_landing = arrived
                return False
            VISITED_ANCHORS.append((float(arrived[0]), float(arrived[2])))
            if _is_valid_pos3(arrived):
                memo.mark_grid_visited(arrived, dimension=dim)
            return True

        def _try_final_local_recovery(dest_hint) -> Generator[dict, None, bool]:
            if (yield from _recover_with_guard(dest_hint)):
                return True
            if repeated_landing is None:
                return False
            # The distant anchor list omits nearby rims. Verify a real higher landing
            # before treating a short, partially open pit as a targeted ascent.
            rim_y = None
            if cur[1] >= 62.0:
                ix, _, iz = block_cell(cur)
                rims = []
                for row in land.get("blocks") or []:
                    if not _is_valid_pos3(p := row.get("pos")):
                        continue
                    x, y, z = block_cell(p)
                    if (1 <= abs(x - ix) + abs(z - iz) <= 4
                            and 1.5 < y + 1 - cur[1] <= 5.0 and y + 1 > scout_start_pos[1] + 0.5
                            and not _is_protected((x, y + 1, z))
                            and not memo.is_near_void_edge(p, dimension=dim, margin=8.0)):
                        rims.append((x, y, z))
                if rims:
                    cells = terrain_blocks(
                        ex.client, ((x, y + dy, z) for x, y, z in rims for dy in (0, 1, 2)),
                        cache=_voxel_cache(state), dimension=dim, opaque=False, require_snapshot=True,
                        need_props=_snow_layers, reason="侦察反复落回困点时的近处高沿",
                    )
                    rim_y = min((
                        y + 1.0 for x, y, z in rims
                        if bare(cells.get((x, y, z), {}).get("name")) in _SCOUT_PIT_WALLS
                        and all(is_clear_space(cells.get((x, y + dy, z))) for dy in (1, 2))
                    ), default=None)
                    if rim_y is not None:
                        card_hit("C-412", "复落地表后找到经复核的近处高沿，以高沿为爬升目标")
            # A short descent and a climb back to the original step is not progress.
            return (yield from _try_staircase_climb_out(
                allow_above_sea=True, min_target_y=scout_start_pos[1], goal_y=rim_y,
            ))

        def _try_known_surface_route(
            *, above_y: Optional[float] = None,
        ) -> Generator[dict, None, tuple[bool, Optional[float]]]:
            """每轮最多一次：尝试已知高处站点或草地，复测位移与高度。"""
            nonlocal st, cur, stalled_exit, attempted_surface_route
            if attempted_surface_route:
                return False, None
            attempted_surface_route = True
            min_y = max(float(cur[1]), above_y) if above_y is not None else float(cur[1])
            surface_targets: list[list[float]] = []
            station_cells: list[tuple[int, int, int]] = []
            if hasattr(memo, "stations"):
                station_cells.extend(memo.stations(dimension=dim))
            for kt in KNOWN_TABLES:
                station_cells.append((math.floor(kt[0]), math.floor(kt[1]), math.floor(kt[2])))
            seen_st: set[tuple[int, int, int]] = set()
            for sc in station_cells:
                if sc in seen_st or sc[1] <= min_y + 1.5 or _is_protected(sc):
                    continue
                seen_st.add(sc)
                if eye_to_block_dist(st, sc) <= 48.0:
                    surface_targets.append([sc[0] + 0.5, float(sc[1]), sc[2] + 0.5])
            try:
                grass = ex.client.find_blocks(types=["grass_block", "sand"], radius=min(max(r, 32), 48), limit=30)
                for gb in (grass.get("blocks") or []):
                    gp = gb.get("pos")
                    if isinstance(gp, list) and len(gp) == 3 and gp[1] > min_y + 1.5 and not _is_protected(gp, radius=8.0):
                        surface_targets.append([gp[0] + 0.5, float(gp[1] + 1), gp[2] + 0.5])
            except ApiError:
                pass
            surface_targets.sort(
                key=lambda t: (
                    abs(t[1] - cur[1]) > 24.0,
                    math.hypot(t[0] - cur[0], t[2] - cur[2]) < 2.5,
                    math.hypot(t[0] - cur[0], t[2] - cur[2]),
                )
            )
            cooled = memo.scout_stalled_headings(cur, dimension=dim)
            attempts = 0
            for dest in surface_targets:
                if attempts >= 4:
                    break
                if (cooled and scout_heading(cur, dest) in cooled) or anchor_cooling(dest):
                    continue
                if _crosses_water(dest):
                    continue
                attempts += 1
                before_s = list(cur)
                try:
                    moved_s = yield from move_or_fallback(
                        ex, state, dest, purpose=self.name, rng=2, timeout=_STARTER_HOP_S,
                        move_fields={"fingerprints": hits}, shore_on_wet=False,
                        allow_direct_after_segments=_near_dry_retry(dest),
                        on_near_retry=lambda: card_hit("C-905", "ScoutIsland 已知地表路线改走干地近距有界直达"),
                    )
                    if not moved_s["ok"]:
                        raise moved_s["error"]
                except Replan as e:
                    code = _starter_move_failure(ex, e)
                    cool_anchor(dest)
                    if isinstance(e, nav.NavRouteBlocked) and e.waypoint is not None:
                        cool_anchor(e.waypoint)
                    stalled_exit |= code == "stalled"
                    message = str(e)
                    _remember_early_stall(before_s, dest, code, message)
                    st, cur = _refresh_stance(ex, state)
                    if nav._wet(st):
                        card_hit("C-435", "地表路线意外入水，停止寻路并转寻岸")
                        if (yield from _try_water_escape()):
                            return True, None
                        raise Replan("地表路线入水，未确认登岸") from e
                    cooled = memo.scout_stalled_headings(cur, dimension=dim)
                    continue
                _check_local_action(moved_s)
                st, cur = _refresh_stance(ex, state)
                if nav._wet(st):
                    card_hit("C-435", "地表路线回执后仍在水中，转寻岸")
                    if (yield from _try_water_escape()):
                        return True, None
                    raise Replan("地表路线入水，未确认登岸")
                # 防止官方服务端因同 X/Z（水平距 <= rng）直接返 ok=true 却原地未攀升（如地下 Y=52 目标正上方 Y=63）
                climbed = (float(cur[1]) - float(before_s[1])) >= 0.8
                reached = math.dist(cur, dest) <= 3.0
                if (
                    (above_y is not None and cur[1] <= above_y + 0.5)
                    or math.dist(cur, before_s) < 0.8 or (not climbed and not reached)
                ):
                    cool_anchor(dest)
                    cooled = memo.scout_stalled_headings(cur, dimension=dim)
                    continue
                VISITED_ANCHORS.append((float(cur[0]), float(cur[2])))
                if _is_valid_pos3(cur):
                    memo.mark_grid_visited(cur, dimension=dim)
                return True, None

            return False, min((float(t[1]) for t in surface_targets), default=None)

        def _try_underground_surface_escape() -> Generator[dict, None, bool]:
            climbed, surface_goal_y = yield from _try_known_surface_route()
            if climbed:
                return True
            return (yield from _try_staircase_climb_out(
                allow_above_sea=surface_goal_y is not None,
                goal_y=surface_goal_y,
            ))

        if nav._wet(st):
            yield from _escape_before_scout()
            return

        if not cands and not climb_cands:
            if surfaced or (yield from _try_canopy_descent()):
                return
            if (yield from _try_underground_surface_escape()):
                return
            if (yield from _try_final_local_recovery(list(target_wood.pos) if target_wood is not None else None)):
                return
            _record_breakout_hop()
            if (yield from _suspend_unchanged_exit(no_land=not skipped_cooled_anchor)):
                return
            raise Replan("周边未找到可安全落脚的新陆地方块（防虚空不盲走）")

        radar = wood_radar
        if (direction is None and radar is None and target_wood is None and not underground
                and not state.safety_intent and not state.active_escape_intent):
            radar = memo.query_unvisited_radar_direction(cur, dimension=dim)

        def radar_progress(pos) -> float:
            tx, _, tz = radar.pos
            before = (tx + 0.5 - cur[0]) ** 2 + (tz + 0.5 - cur[2]) ** 2
            after = (tx - pos[0]) ** 2 + (tz - pos[2]) ** 2
            return max(0.0, before - after)

        if direction is not None:
            base = spawn or scout_start_pos
            scout_order = lambda c: waypoint_rank(direction, scout_start_pos, base, c[-1])
            cands.sort(key=scout_order)
            climb_cands.sort(key=scout_order)
        else:
            # 落水时先找最近的干岸；陆地沿访问惩罚、已知远木或螺旋方向排序。
            scout_order = (lambda x: (-x[2], x[1])) if st.get("in_water") else (
                lambda x: (x[3], x[0], x[1], x[4] if target_wood is not None else x[5], x[2])
            )
            cands.sort(key=scout_order)
            climb_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        land_exploration = _dry_landed() and not (nav._wet(st) or underground or using_downhill)
        deferred_land = set()
        if direction is None and land_exploration and len(cands) > 1:
            # range=2 can turn an 8-block target into only 6 blocks of travel.
            for candidate in cands:
                x, y, z = candidate[-1]
                if math.hypot(x + 0.5 - cur[0], z + 0.5 - cur[2]) <= 8.0 or near_recent_anchor(x + 0.5, z + 0.5):
                    deferred_land.add((x, y, z))
            if len(deferred_land) == len(cands):
                deferred_land.clear()
        if direction is None and radar is not None:
            # Stable sort: keep the existing ordering for candidates not approaching the hint.
            cands.sort(key=lambda x: -radar_progress(x[-1]))
            climb_cands.sort(key=lambda x: -radar_progress(x[-1]))
        def steep_anchor(candidate) -> bool:
            p = candidate[-1]
            cell = (p[0], p[1] + 1, p[2])
            if (badlands_detour and radar_progress(p) > 0
                    and math.hypot(cell[0] + 0.5 - cur[0], cell[2] + 0.5 - cur[2]) < 5
                    and abs(cell[1] - cur[1]) <= 3):
                return False
            hint = reach_hint(state, cell)
            return hint == "too_high" or (hint == "too_low" and not known_stair_route(state, cell))

        if direction is None:
            first_anchor = next(chain(cands, climb_cands), None)
            cands.sort(key=steep_anchor)
            climb_cands.sort(key=steep_anchor)
            if first_anchor is not None and cands and cands[0] is not first_anchor and steep_anchor(first_anchor):
                card_hit("C-381", "探索优先验证低高差陆地，陡坡落点排后")
        if deferred_land:
            first_land = cands[0]
            cands.sort(key=lambda c: (steep_anchor(c), tuple(c[-1]) in deferred_land))
            if cands[0] is not first_land:
                card_hit("C-431", "常规陆地探索优先尝试更远且未近访的落点")
        seek_chunk_exit = direction is None and wake_hop > 0.0 and land_exploration
        if seek_chunk_exit:
            cx, cz = math.floor(scout_start_pos[0]) // 16 * 16, math.floor(scout_start_pos[2]) // 16 * 16

            def inside_origin_chunk(ground_pos) -> bool:
                # move_to can stop two blocks short; leave margin past the chunk border.
                x, _, z = ground_pos
                return cx - 2 <= x < cx + 18 and cz - 2 <= z < cz + 18

            cands.sort(key=lambda c: (steep_anchor(c), inside_origin_chunk(c[-1]), c[2] > -wake_hop))
        if not using_downhill and outer_positions:
            # Keep ordinary land first, but let the new descent compete if those routes cannot be used.
            cands.extend(sorted((c for c in downhill_cands if tuple(c[-1]) in outer_positions), key=scout_order))

        def short_brake_hop(candidate) -> bool:
            x, _, z = candidate[-1]
            return _brake_offset(x + 0.5, z + 0.5) < wake_hop

        if brake_distance > 0:
            cands.sort(key=short_brake_hop)
            climb_cands.sort(key=short_brake_hop)
        cooled = memo.scout_stalled_headings(cur, dimension=dim)

        def _is_cooled(dest) -> bool:
            return bool(cooled) and scout_heading(cur, dest) in cooled

        attempts = 0

        def _waypoints(*, report_skips=False):
            checked = []
            ordered = chain(cands, climb_cands)
            near_order = False
            while (candidate := next(ordered, None)) is not None:
                ground, chosen = candidate[-2], candidate[-1]
                dest = [chosen[0] + 0.5, chosen[1] + 1, chosen[2] + 0.5]
                if brake_distance > 0 and _brake_offset(dest[0], dest[2]) < brake_distance:
                    if report_skips:
                        card_hit("C-833", "连撞外迁跳过仍在起点禁区内的候选落点")
                    continue
                if direction is not None and not forward_waypoint(direction, cur, dest):
                    continue
                if (_is_cooled(dest) or anchor_cooling(dest)
                        or any(math.dist(dest, old) < 3.0 and not _is_cooled(old) for old in checked)):
                    continue
                checked.append(dest)
                yield ground, chosen, dest
                if attempts and not near_order and direction is None:
                    # 首跳保持探索优先级；失败或未到达后按当前站位先试近处。
                    ordered = iter(sorted(
                        chain(cands, climb_cands),
                        key=lambda c: (
                            brake_distance > 0 and short_brake_hop(c),
                            not using_downhill and c[-1][1] + 1 - scout_start_pos[1] < -10.0,
                            steep_anchor(c), seek_chunk_exit and inside_origin_chunk(c[-1]),
                            tuple(c[-1]) in deferred_land,
                            math.dist(cur, (c[-1][0] + 0.5, c[-1][1] + 1, c[-1][2] + 0.5)),
                        ),
                    ))
                    near_order = True

        # The original verification and move limits also bound which anchors may be tried.
        vc_head = anchor_cache
        probe_budget = 16
        view_enabled = has_terrain_view(ex.client)

        def anchor_head_cells(positions):
            return ((ch[0], ch[1] + dy, ch[2]) for ch in positions for dy in (1, 2))

        first = [ch for _, ch, _ in islice(_waypoints(), probe_budget)]

        names = _prefetch_blocks(
            ex, vc_head, list(anchor_head_cells(first)), dim, reason="侦察探索锚点批量净空",
        )
        last_nav_err = None
        short_revisit = False
        for ground, chosen, dest in islice(_waypoints(report_skips=True), probe_budget):
            crosses_chunk = seek_chunk_exit and not inside_origin_chunk(chosen)
            if crosses_chunk and _probe_block_name(ex, chosen, vc_head, dim, force=True) not in SAFE_GROUND:
                continue
            if not crosses_chunk and names is None:
                names = section_names(
                    ex.client, anchor_head_cells(chain((chosen,), (c[-1] for c in chain(cands, climb_cands)))),
                    dimension=dim, reason="侦察移动后重新核对探索锚点净空",
                )
            try:
                if any(not is_clear_space(_scan_block(
                    ex, vc_head, cell, dim, None if crosses_chunk else names,
                    opaque=True, need_props=_snow_layers, force=crosses_chunk,
                )) for cell in anchor_head_cells((chosen,))):
                    continue
            except ApiError as e:
                if e.code == "not_loaded":
                    continue
                raise
            if _crosses_water(dest):
                continue
            attempts += 1
            before_c = list(cur)
            if crosses_chunk:
                card_hit("C-372", "首镐外迁选择经净空校验且越过区块边界余量的落脚点")
            if radar is not None and attempts == 1 and radar_progress(chosen) > 0:
                card_hit("C-259", "ScoutIsland 选中雷达方向的安全落点")
                if wood_radar is not None:
                    card_hit("C-435", "缺木外迁沿林地方向采用已确认的落脚点")
            if direction is not None and attempts == 1:
                card_hit("C-392", "按锁定方位选中前向安全落点，覆盖原探索排序")
            if chosen[1] + 1 - scout_start_pos[1] < -10.0:
                card_hit("C-366", "ScoutIsland 扩大高地下坡窗口并通过净空校验")
                if not using_downhill:
                    card_hit("C-427", "常规落脚路线没用上，尝试外环下坡")
            if ground in _SCOUT_BIOME_GROUND:
                card_hit("C-366", "ScoutIsland 采用新增群系地表落脚点")
            if view_enabled:
                names = None
            local_detour = (badlands_detour and radar_progress(chosen) > 0
                            and math.hypot(dest[0] - cur[0], dest[2] - cur[2]) < 5)
            if local_detour:
                card_hit("C-435", "恶地沿可见近处坡阶精确落脚")
            rng = 0.4 if local_detour else 2
            if rng == 2 and brake_distance > 0 and _brake_offset(dest[0], dest[2]) < brake_distance + rng:
                rng = 0.4
                card_hit("C-833", "连撞外迁边界附近精确落脚，避免两格容差提前停步")
            try:
                moved = yield from move_or_fallback(
                    ex, state, dest, purpose=self.name, rng=rng,
                    timeout=_STARTER_HOP_S, move_fields={"fingerprints": hits}, shore_on_wet=False,
                    allow_direct_after_segments=brake_distance == 0 and _near_dry_retry(dest),
                    on_near_retry=lambda: card_hit("C-905", "ScoutIsland 探陆落点改走干地近距有界直达"),
                )
                if not moved["ok"]:
                    raise moved["error"]
            except Replan as e:
                code = _starter_move_failure(ex, e)
                cool_anchor(dest)
                if isinstance(e, nav.NavRouteBlocked) and e.waypoint is not None:
                    cool_anchor(e.waypoint)
                last_nav_err = e
                stalled_exit |= code == "stalled"
                message = str(e)
                early_stall = _remember_early_stall(before_c, dest, code, message)
                st, cur = _refresh_stance(ex, state)
                if brake_distance <= 0:
                    _record_breakout_hop(before_c)
                if nav._wet(st):
                    card_hit("C-435", "探陆寻路误入水，冷却落点后先寻岸")
                    if not (yield from _try_water_escape()) or (brake_distance > 0 and nav._wet(st)):
                        raise Replan("探陆寻路入水，停止陆地外迁") from e
                    if brake_distance <= 0:
                        return
                if brake_distance > 0:
                    if _brake_landed():
                        card_hit("C-833", "寻路未报到达，但已核验禁区外干地落脚")
                        _record_land_arrival(before_c)
                        return
                    _record_breakout_hop(before_c)
                elif code == "stalled" and not early_stall and not attempted_recovery and not surfaced and not turned:
                    attempted_recovery = True
                    if (yield from _recover_with_guard(dest)):
                        return
                if attempts >= 3 or turned:
                    break
                cooled = memo.scout_stalled_headings(cur, dimension=dim)
                continue
            _check_local_action(moved)
            st, cur = _refresh_stance(ex, state)
            if nav._wet(st):
                cool_anchor(dest)
                card_hit("C-435", "探陆回执成功却仍在水中，冷却落点后先寻岸")
                if not (yield from _try_water_escape()) or (brake_distance > 0 and nav._wet(st)):
                    raise Replan("探陆寻路入水，停止陆地外迁")
                if brake_distance <= 0:
                    return
            if brake_distance > 0:
                keep_trying = not _brake_landed()
                if not keep_trying and near_recent_anchor(cur[0], cur[2]):
                    card_hit("C-833", "已在禁区外干地站稳，历史足迹不触发续走")
            else:
                arrived = cur
                revisited = (
                    land_exploration and _dry_landed() and not nav._wet(st)
                    and abs(arrived[1] - scout_start_pos[1]) <= 1.0
                    and math.dist(arrived, scout_start_pos) < 4.0
                    and near_recent_anchor(arrived[0], arrived[2])
                )
                if revisited:
                    short_revisit = True
                    card_hit("C-431", "陆地短跳落回最近锚点，冷却目标且不记为完成")
                # 防止同 X/Z 假成功：原地未位移且距目标仍 > 3 格时不视为到达，继续尝试或转脱困
                keep_trying = (revisited or (math.dist(arrived, before_c) < 0.8 and math.dist(arrived, dest) > 3.0)
                               or (direction is not None and projection(direction, before_c, arrived) < 1.0)
                               or (repeated_landing is not None and same_scout_recovery_area(arrived, repeated_landing)))
                if not keep_trying and overworld and _dry_landed():
                    ax, ay, az = block_cell(arrived)
                    floor = (ax, ay - 1, az)
                    if floor != tuple(chosen) and is_tree_support(_probe_block_name(
                        ex, floor, anchor_cache, dim, reason="侦察范围内停步后的实际支撑",
                    ) or ""):
                        keep_trying = True
                        card_hit("C-658", "ScoutIsland 不把目标附近的树冠停步记作抵达陆地")
            if keep_trying:
                cool_anchor(dest)
                _record_breakout_hop()
                if attempts >= 3 or turned:
                    break
                cooled = memo.scout_stalled_headings(cur, dimension=dim)
                continue
            _record_land_arrival(before_c)
            return

        # 外迁失败时保留已确认的地表站位，不再走凹坑脱困。
        if nav._wet(st):
            yield from _escape_before_scout()
            return
        if brake_distance > 0:
            if ((yield from _try_canopy_descent()) or (yield from _try_coast_migration())) and _brake_landed():
                return
            card_hit("C-833", "禁区外未确认落脚，停止外迁而不执行普通近场回退")
            raise Replan("连撞外迁未找到禁区外的干燥非树冠落点") from last_nav_err
        if surfaced or (yield from _try_canopy_descent()) or (yield from _try_coast_migration()):
            return
        if attempts == 0 and across_banks and not total_logs(state) and water_entry_locked(state):
            raise wood_across_water_blocked()
        if attempts == 0 and (yield from _try_underground_surface_escape()):
            return
        # 有更高的陆地站位或身处低处才优先向上；地表水平弹跳不能当作凹坑证据。
        high_stand_ys = [float(c[-1][1] + 1.0) for c in cands + climb_cands if float(c[-1][1] + 1.0) > cur[1] + 1.5]
        if high_stand_ys or cur[1] < 62.0:
            climb_goal = min(high_stand_ys) if high_stand_ys else 64.0
            if (yield from _try_staircase_climb_out(
                allow_above_sea=True, goal_y=climb_goal,
                min_target_y=scout_start_pos[1] if repeated_landing is not None else None,
            )):
                return
        elif any(same_scout_recovery_area(cur, old) for old in RECENT_RECOVERY_LANDINGS):
            card_hit("C-412", "地表没有更高候选，水平恢复弹跳不再触发盲目垫高")
        short_revisit = short_revisit and not stalled_exit and repeated_landing is None
        if not attempted_recovery and not turned and (not short_revisit or (direction is not None and _dry_landed())):
            fallback_dest = cands[0][-1] if cands else (list(target_wood.pos) if target_wood is not None else None)
            if (yield from _try_final_local_recovery(fallback_dest)):
                return
        if underground and repeated_landing is not None:
            prior_height = max(float(cur[1]), float(scout_start_pos[1]))
            climbed, _ = yield from _try_known_surface_route(above_y=prior_height)
            if climbed:
                RECENT_RECOVERY_LANDINGS.clear()
                return
        if direction is not None and _dry_landed() and repeated_landing is None:
            if attempts == 0:
                _record_breakout_hop()
            if turned:
                raise Replan("无木突围连续三跳受阻，换向后重新观察安全陆地")
            raise Replan("无木突围方位暂未找到可达落点，保留方位及受阻计数")
        if short_revisit and repeated_landing is None:
            raise Replan("陆地探索短跳回到近期锚点，未找到有效外迁路线")
        if (yield from _suspend_unchanged_exit(no_land=attempts == 0 and not skipped_cooled_anchor)):
            return
        if last_nav_err is not None:
            raise EnvBlocked(
                f"已观察陆地及恢复路线均不可达: {last_nav_err}", missing_predicate="safe_scout_route",
                searched_volume="优先陆地落点及近场恢复路线", wake_on="cell_or_inventory_changed",
            ) from last_nav_err
        raise Replan("周边未找到有两格空气的安全新陆地站位（防虚空不盲走）")

    def verify_done(self, state: "State", before_counts: dict[str, int]) -> str:
        return "" if state.st.get("alive", True) else "探索途中角色死亡"


class _WoodDigs:
    """Confirm a single cut, retry only from its original footing, and share trip failures."""

    def __init__(self, ex: Executor, state: State, memo: WorldResourceMemo, vc):
        self.ex, self.state, self.memo, self.vc = ex, state, memo, vc
        self.bad_positions: set[tuple[int, int, int]] = set()
        self.last_unconfirmed: Replan | None = None
        self.unconfirmed_site = None
        self.stop = False

    def _cool(self, cell, name, dim, stance, code):
        x, y, z = cell
        below = (x, y - 1, z)
        above = [(x, y + dy, z) for dy in range(1, 17)]
        names = section_names(self.ex.client, chain((below,), above), dimension=dim,
                              reason="补木失败后核对树干基部")
        column = [(cell, name)]
        base_support = _probe_block_name(self.ex, below, vc=self.vc, dim=dim, names=names)
        if base_support and base_support not in ALL_LOGS:
            # Only suppress the contiguous trunk above a confirmed base, never lower or neighboring logs.
            for upper in above:
                upper_name = _probe_block_name(self.ex, upper, vc=self.vc, dim=dim, names=names)
                if upper_name not in ALL_LOGS:
                    break
                column.append((upper, upper_name))
        card_hit("C-601", "原木不可达，立即冷却失败格和基部相连的上层原木")
        for blocked, block in column:
            self.bad_positions.add(blocked)
            self.memo.mark_unreachable(blocked, dimension=dim, category="wood", error_code=code, block=block)
            if self.vc is not None:
                self.vc.mark_unreachable("gather_wood", blocked, dimension=dim, stance_cell=stance)

    def cut(self, pos, name, *, collect=True, check_stance=None) -> Generator[dict, None, dict]:
        ex, state = self.ex, self.state
        site = block_cell(state.pos)
        scope, server, epoch = state.world_scope(), state.st.get("server"), ex._preempt_epoch
        hp, hurt_at = state.hp, state.last_hurt_at
        was_wet = nav._wet(state.st)
        dim = _dim_of(state.st)
        logs_before = state.count(name) if collect else 0

        unsafe_stance = "补木挖掘后站位或安全状态变化，停止恢复"

        def check_safety(status):
            if (ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent"
                    or state.world_scope() != scope or status.get("server") != server
                    or not status.get("ready") or not status.get("alive", True) or state.in_safe_mode
                    or state.hp < hp or state.last_hurt_at > hurt_at
                    or not _is_valid_pos3(status.get("pos")) or nav._wet(status) != was_wet
                    or any(status.get(flag) for flag in ("in_lava", "in_vehicle", "on_fire"))):
                raise Replan(unsafe_stance)

        def check(status, *, allow_shift=False):
            check_safety(status)
            settling = not was_wet and status.get("on_ground") is False
            if settling:
                status = settle_dry_landing(ex, state)
                check_safety(status)
                if status.get("on_ground") is not True:
                    raise Replan(unsafe_stance)
            landing = block_cell(status["pos"])
            if landing != site:
                dx, dy, dz = (land - start for land, start in zip(landing, site))
                if (not allow_shift or was_wet or status.get("on_ground") is not True
                        or dx * dx + dz * dz > 4 or abs(dy) > 1
                        or not _safe_footing(_footing(ex, landing, force=True), SOLID_SUPPORT, allow_cover=True)):
                    raise Replan(unsafe_stance)
            if check_stance is not None:
                check_stance(status)
            if landing != site:
                card_hit("C-761", "单块补木自动拾取后短移，已确认新脚格干燥承重")
            if settling:
                card_hit("C-761", "补木短暂离地后已安全落地，使用落地状态恢复")
            return status

        def check_retry(status):
            status = check(status, allow_shift=collect)
            if block_cell(status["pos"]) != site:
                raise Replan("补木 dig_unconfirmed 后已离开原脚格，跳过回中") from ApiError("dig_unconfirmed")
            if (was_wet or status.get("on_ground") is not True or status.get("sneaking")
                    or _is_under_feet(status["pos"], pos) or _is_protected(pos, state=state)
                    or not _safe_footing(footing := _footing(ex, site, force=True), SOLID_SUPPORT, allow_cover=True)
                    or not _can_dig_wood(ex, status, pos)):
                raise Replan("补木 dig_unconfirmed 后无法安全补挖") from ApiError("dig_unconfirmed")
            if not _safe_footing(footing, SOLID_SUPPORT):
                card_hit("C-668", "补木未确认后放行脚下有实底的干燥地被，继续回中补挖")
            return status

        def realign():
            check_retry(state.st)
            x, y, z = site
            home = [x + 0.5, float(y), z + 0.5]
            card_hit("C-601", "原木未确认且仍在，先在已验证的原脚格内回中")
            try:
                yield from recenter_for_dig(ex, home)
            except Replan as exc:
                if failure(exc)[0] not in _STARTER_MOVE_FAILURES or "抢占" in str(exc):
                    raise
                check(state.refresh_status(ex.client, max_age_s=0))
                raise Replan("补木 dig_unconfirmed 回中失败") from ApiError("dig_unconfirmed")
            status = check_retry(state.refresh_status(ex.client, max_age_s=0))
            if math.dist(status["pos"], home) > 0.15:
                raise Replan("补木 dig_unconfirmed 回中未到位") from ApiError("dig_unconfirmed")

        try:
            result = yield from nav.dig_with_recovery(
                ex, state, pos, target_name=name, collect=collect, stop_on=("hurt", "death"),
                allow_step=False, check_stance=lambda status: check(status, allow_shift=collect), before_retry=realign,
            )
        except Replan as exc:
            code, _ = failure(exc)
            previous, self.unconfirmed_site = self.unconfirmed_site, None
            if code not in _WOOD_LOCAL_DIG_FAILURES or "抢占" in str(exc):
                raise
            status = check(state.refresh_status(ex.client, max_age_s=0),
                           allow_shift=collect and code == "dig_unconfirmed")
            self._cool(block_cell(pos), name, dim, site, code)
            if code == "out_of_reach":
                yield rec("dig", pos=pos, error_code=code)
            elif block_cell(status["pos"]) != site:
                card_hit("C-761", "拾取短移后跳过原脚格回中补挖，只冷却未确认的原木")
            else:
                self.last_unconfirmed = exc
                self.unconfirmed_site = (dim, site)
                if previous == self.unconfirmed_site:
                    card_hit("C-601", "同脚格连续两块原木未确认，结束本轮补木")
                    self.stop = True
            raise
        self.unconfirmed_site = None
        if "remaining_block" in result:
            self.memo.mark_depleted(pos, dimension=dim, category="wood")
            card_hit("C-601", "鲜读确认原木已变化，继续补木而不回中重挖")
            if collect and state.count(name) <= logs_before:
                # A late block update confirms the cut, not that /dig finished picking up.
                center = block_center(pos)
                drops = ex.client.get_entities(radius=4, types=["item"]).get("entities") or ()
                nearby = [drop for drop in drops
                          if type(drop.get("id")) is int and _is_valid_pos3(p := drop.get("pos"))
                          and math.dist(p, center) <= 1.5]
                if nearby:
                    check(state.refresh_status(ex.client, max_age_s=0), allow_shift=True)
                    gained = yield from collect_drops(ex, state, name, radius=4, max_targets=1, observed=nearby)
                    check_safety(state.st)
                    if check_stance is not None:
                        check_stance(state.st)
                    if gained:
                        card_hit("C-761", "原木鲜读确认已碎，补拾掉落物并确认入包")
        return result


def _ensure_wood_space(ex: "Executor", state: "State", name: str, *, phase: str) -> Iterator[dict]:
    if state.inventory_dirty:
        state.refresh_inventory(ex.client)
    if not full_without_pickup_stack(state, (name,)):
        return
    card_hit("C-916", f"补木{phase}背包已满且无法合并 {name}，尝试就地腾槽")
    yield from drop_junk_in_place(ex, state, target_slots=1)
    if full_without_pickup_stack(state, (name,)):
        card_hit("C-926", f"补木{phase}常规清包未腾槽，按紧急配额为 {name} 清槽")
        yield from drop_junk_in_place(ex, state, target_slots=1, aggressive=True)
    if full_without_pickup_stack(state, (name,)):
        raise EnvBlocked(
            f"背包已满，{phase}无法为 {name} 腾出空槽",
            missing_predicate="wood_pickup_space", searched_volume="同类原木堆叠与就地清包白名单",
            wake_on="inventory_changed",
        )


@register
class GatherWood(Skill):
    name = "gather_wood"
    verified = "live"
    description = "寻找附近裸露原木并砍伐收集"
    params = {
        "count": Param(int, "要砍几块原木", default=3, min=1, max=16),
        "night_start": Param(bool, "夜间开局仅短程补木", default=False),
    }
    goal = "acq:wood"
    cooldown_s = 20.0

    _axe_logs_spent = 0
    _batch_dig_errors = DIG_TARGET_ERRORS | {"stalled"}

    def _cool_move_target(
        self, memo, vc, bad_positions, target, dim, code, block, *, high_target, submerged=False, no_waypoint=False,
    ):
        memo.mark_unreachable(target, dimension=dim, category="wood", error_code=code, reason=code, block=block)
        width = below = above = 0
        if no_waypoint or code in _WOOD_CLUSTER_FAIL_CODES:
            if no_waypoint:
                card_hit("C-807", "原木接近无短跳落点，冷却树簇后换候选")
            # 高位失败不封掉下方可能可达的同一树干。
            above = 4
            if submerged or not high_target:
                width, below = 2, 4
        elif submerged:
            width = below = above = 2
        tx, ty, tz = target
        for x in range(tx - width, tx + width + 1):
            for y in range(ty - below, ty + above + 1):
                for z in range(tz - width, tz + width + 1):
                    cell = (x, y, z)
                    bad_positions.add(cell)
                    vc and vc.mark_unreachable(self.name, cell, dimension=dim)

    def _climb_path_failure_step(self, ex: "Executor", state: "State", cell: tuple[int, int, int]) -> Generator[dict, None, bool]:
        # 已开的干燥上阶优先；不为补木向井底退步、拆墙或盲跳。
        x, y, z = cell
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if _is_protected((x + dx, y + 1, z + dz), state=state):
                continue
            landed = yield from nav_control.control_climb_stair(ex, state, (dx, dz), start_cell=cell)
            if landed is not None:
                return landed  # 最多一次实际起跳，且只认可踩稳在目标上阶。
        return False

    def _maybe_craft_axe(
        self, ex: "Executor", state: "State", *, check_safety: Callable[[], None] | None = None,
    ) -> Iterator[dict]:
        if best_axe(state):
            return
        if _gear_craft_backoff(state, "stone_axe", make_table=False):
            card_hit("C-279", "合成窗退避中，补木跳过制斧备料与找台")
            return

        before = total_logs(state)
        scope, server, epoch = state.world_scope(), state.st.get("server"), ex._preempt_epoch
        hp, hurt_at = state.hp, state.last_hurt_at
        try:
            yield from _craft_field_gear_here(ex, state, "stone_axe", make_table=False, check_safety=check_safety)
        except CraftWindowFault:
            if check_safety is not None:
                check_safety()
                st = state.st
            else:
                st = state.refresh_status(ex.client, max_age_s=0)
            if ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent":
                raise Replan("制斧期间被安全层抢占，停止补木")
            if (state.world_scope() != scope or st.get("server") != server
                    or st.get("ready") is not True or st.get("alive") is not True):
                raise Replan("制斧后世界代次变化或角色未就绪，停止补木")
            if (not _is_valid_pos3(st.get("pos")) or st.get("on_ground") is not True
                    or any(st.get(flag) for flag in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
                    or state.in_safe_mode or state.get_in_wall() is not None
                    or state.hp < hp or state.last_hurt_at > hurt_at or shelter_at_stance(state, st) is not None
                    or (check_safety is None and not hostile_clear(st, 8.0))):
                raise Replan("制斧后站位不安全，停止补木")
            card_hit("C-279", "制斧链合成窗故障已复核背包和站位，继续补木")
        finally:
            self._axe_logs_spent = max(0, before - total_logs(state))

    def _gather_trunk(
        self, ex: Executor, state: State, target, name: str, remaining: int, *,
        dim: str, vc, wood_digs: _WoodDigs, excluded: Callable[[tuple[int, int, int]], bool],
        night_origin: list[float] | None = None, night_radius: float = 0, night_hp: float = 0,
    ) -> Generator[dict, None, int]:
        """Batch a contiguous column, then make one bounded pickup sweep."""
        if remaining < 2 or name not in ALL_LOGS:
            return 0
        st = state.refresh_status(ex.client, max_age_s=0)
        origin = st.get("pos")
        if not _is_valid_pos3(origin) or st.get("on_ground") is not True or nav._wet(st):
            return 0
        origin_cell = block_cell(origin)
        scope, server, epoch = state.world_scope(), st.get("server"), ex._preempt_epoch
        hp, hurt_at = st.get("health", 20), state.last_hurt_at

        stance_cell = origin_cell
        unsafe_stance = "同树干连挖站位或安全状态变化"

        def check_safety(status):
            if (ex._preempt_epoch != epoch or (state.safety_intent or {}).get("severity") == "urgent"
                    or state.world_scope() != scope or status.get("server") != server or _dim_of(status) != dim
                    or not _is_valid_pos3(status.get("pos"))
                    or not status.get("ready") or not status.get("alive", True) or state.in_safe_mode
                    or status.get("health", 20) < hp or state.last_hurt_at > hurt_at or nav._wet(status)
                    or any(status.get(flag) for flag in ("in_lava", "in_vehicle", "on_fire"))):
                raise Replan(unsafe_stance)

        def check_site(status):
            nonlocal stance_cell
            check_safety(status)
            settling = status.get("on_ground") is False
            if settling:
                status = settle_dry_landing(ex, state)
                check_safety(status)
            if status.get("on_ground") is not True:
                raise Replan(unsafe_stance)
            if night_origin is not None:
                _check_night_starter_stance(state, status, night_origin, radius=night_radius, min_health=night_hp)
            landing = block_cell(status["pos"])
            if landing != stance_cell:
                if landing != origin_cell:
                    # Bound the shift to the original worksite, not each successive footstep.
                    dx, dy, dz = (land - start for land, start in zip(landing, origin_cell))
                    if (dx * dx + dz * dz > 2 or abs(dy) > 1
                            or not _safe_footing(_footing(ex, landing, force=True), SOLID_SUPPORT, allow_cover=True)):
                        raise Replan(unsafe_stance)
                    card_hit("C-799", "同树干连挖短移后确认新脚格干燥承重，继续作业")
                stance_cell = landing
            if settling:
                card_hit("C-799", "同树干连挖短暂离地后确认安全落地，继续作业")
            return status

        def can_cut(cell, status, *, force=False):
            return (not _is_under_feet(status["pos"], cell) and not _is_protected(cell, state=state)
                    and _can_dig_wood(ex, status, cell)
                    and _probe_block_name(ex, cell, vc=vc, dim=dim, force=force) == name
                    and not excluded(cell))

        x, y, z = root = block_cell(target)
        if not can_cut(root, st):
            return 0
        positions = deque([root])
        limit = min(remaining, 4)
        for direction, append in ((-1, positions.appendleft), (1, positions.append)):
            for n in range(1, limit):
                cell = (x, y + direction * n, z)
                if len(positions) == limit or not can_cut(cell, st):
                    break
                append(cell)
        if len(positions) < 2:
            return 0

        dug = 0
        error = None
        for cell in positions:
            if dug:
                st = state.refresh_status(ex.client, max_age_s=0)
            st = check_site(st)
            if not can_cut(cell, st, force=True):
                break
            pos = list(cell)
            if not dug:
                card_hit("C-347", "同站位连挖同一树干，关闭逐块寻路拾取")
            try:
                with track_local_mutation(ex, state, cell, dimension=dim):
                    result = yield from wood_digs.cut(pos, name, collect=False, check_stance=check_site)
            except Replan as exc:
                code, _ = failure(exc)
                if "抢占" in str(exc) or (code not in self._batch_dig_errors and code != "protected_region"):
                    raise
                if code not in _WOOD_LOCAL_DIG_FAILURES:
                    yield rec("dig", pos=pos, error_code=code)
                if code == "protected_region":
                    raise
                error = exc
                break
            _check_local_action(result)
            if result.get("dimension_changed") or bare(result.get("dug")) != name:
                raise Replan("同树干连挖后原木或世界变化")
            dug += 1
            if result.get("warning"):
                break

        if dug:
            check_site(state.refresh_status(ex.client, max_age_s=0))
            drops = ex.client.get_entities(radius=6, types=["item"]).get("entities") or ()
            # Only drops below this cut span and near the trunk; never chase another tree.
            top = positions[dug - 1][1] + 1.5
            local = [
                drop for drop in drops if type(drop.get("id")) is int and _is_valid_pos3(p := drop.get("pos"))
                and math.hypot(p[0] - (x + 0.5), p[2] - (z + 0.5)) <= 1.5 and origin[1] - 1 <= p[1] <= top
                and (night_origin is None or math.dist(night_origin, p) <= night_radius)
                and _drop_name(drop) == name
            ]
            if local:
                for step in _ensure_wood_space(ex, state, name, phase="拾取前"):
                    yield step
                    check_site(state.refresh_status(ex.client, max_age_s=0))
            yield from collect_drops(ex, state, name, dug, radius=6, max_targets=dug, observed=local)
        if error is not None:
            raise error
        return dug

    def _gather_nearby_at_night(self, ex: "Executor", state: "State", st: dict, origin: list[float]) -> Iterator[dict]:
        _check_night_starter(state, st)
        radius = 8
        candidates = _nearby_starter_blocks(ex, origin, ALL_LOGS, radius=radius, limit=8)
        candidates.sort(key=lambda pos: (
            not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH), eye_to_block_dist(st, pos),
        ))
        start_logs, want = total_logs(state), min(self.args["count"], 3)
        hp = st.get("health", 20)
        if candidates:
            def check_safety() -> None:
                _refresh_night_starter_stance(ex, state, origin, radius=1.0, min_health=hp)

            yield from self._maybe_craft_axe(ex, state, check_safety=check_safety)
            start_logs = total_logs(state)
        moved = False
        digs = 0
        vc = _voxel_cache(state)
        dim = _dim_of(st)
        memo = memo_for(state)
        wood_digs = _WoodDigs(ex, state, memo, vc)
        waterline = Waterline(ex, state, dim, radius=radius)
        skipped_across_water = False

        def handle_wet_approach(after, before, target):
            if not nav._wet(after):
                return
            cool_wood_water_route(vc, dim, before, target)
            remember_night_water(state)
            card_hit("C-435", "夜间补木误入水，冷却出发站位的原木簇并寻岸")
            yield from escape.escape_water_to_shore(ex, state)
            after, _ = _refresh_stance(ex, state)
            if _dim_of(after) != dim or not nav_control.on_dry_ground(ex, after):
                raise _dry_wood_shore_blocked()
            raise wood_across_water_blocked()

        def cooled(cell):
            return cell in wood_digs.bad_positions or memo.is_blocked(cell, dimension=dim, category="wood")

        def check_stance(status):
            _check_night_starter_stance(state, status, origin, radius=radius, min_health=hp)

        candidate_cells = set(map(block_cell, candidates))
        names = None
        for pos in candidates:
            st, cur = _refresh_night_starter_stance(ex, state, origin, radius=radius, min_health=hp)
            if _is_under_feet(cur, pos) or cooled(block_cell(pos)):
                continue
            if wood_water_route_cooling(vc, dim, cur, pos):
                skipped_across_water = True
                continue
            if waterline.toward(cur, block_center(pos)) is not None:
                cool_wood_water_route(vc, dim, cur, pos)
                card_hit("C-435", "夜间短程补木跳过并冷却隔水原木簇")
                skipped_across_water = True
                continue
            if not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH):
                if moved or (vc and vc.is_unreachable(self.name, pos, dimension=dim)):
                    continue
                moved = True
                names = None
                try:
                    result = ex.move_to(pos=pos, rng=2, timeout=4.0, retries=0, stop_on=("hurt", "death"))
                except Replan as e:
                    code = _starter_move_failure(ex, e)
                    vc and vc.mark_unreachable(self.name, pos, dimension=dim)
                    yield rec("move_to", pos=pos, error_code=code)
                    after, _ = _refresh_stance(ex, state)
                    yield from handle_wet_approach(after, cur, pos)
                    continue
                yield rec("move_to", result, pos=pos)
                state.invalidate_inventory()  # Walking can fill the last slot by passive pickup.
                _check_local_action(result)
                st, after = _refresh_stance(ex, state)
                yield from handle_wet_approach(st, cur, pos)
                check_stance(st)
                cur = after
                if _is_under_feet(cur, pos) or not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH):
                    continue
            if names is None:
                names = section_names(
                    ex.client, (block_cell(p) for p in candidates if eye_to_block_dist(st, p) <= DIG_EYE_REACH),
                    dimension=dim, reason="夜间短程补木核对候选原木",
                )
            if (name := _probe_block_name(ex, pos, dim=dim, names=names)) not in ALL_LOGS:
                continue
            names = None
            yield from nav.prepare_wood_axe(ex, state)
            yield from _ensure_wood_space(ex, state, name, phase="开砍前")
            try:
                batch = yield from self._gather_trunk(
                    ex, state, pos, name, want - digs, dim=dim, vc=vc, wood_digs=wood_digs,
                    excluded=lambda cell: cell not in candidate_cells or cooled(cell),
                    night_origin=origin, night_radius=radius, night_hp=hp,
                )
                if batch:
                    digs += batch
                else:
                    result = yield from wood_digs.cut(pos, name, check_stance=check_stance)
                    _check_local_action(result)
                    digs += 1
            except Replan as exc:
                if failure(exc)[0] not in _WOOD_LOCAL_DIG_FAILURES or "抢占" in str(exc):
                    raise
                state.refresh_inventory(ex.client)
                if wood_digs.stop or total_logs(state) - start_logs >= want:
                    break
                continue
            state.refresh_inventory(ex.client)
            if total_logs(state) - start_logs >= want or digs >= want:
                break
        if total_logs(state) == start_logs:
            if wood_digs.last_unconfirmed is not None:
                raise wood_digs.last_unconfirmed
            if skipped_across_water:
                raise wood_across_water_blocked()
            raise Replan("短程补木未找到可安全触及的原木")

    def run(self, ex: "Executor", state: "State") -> Iterator[dict]:
        self._axe_logs_spent = 0
        st, cur = _refresh_stance(ex, state)
        if shelter_at_stance(state, st) is not None:
            raise Replan("封口避难所中不出洞补木")

        tried_shore = shore_encountered = False

        def try_shore(st, cur):
            nonlocal tried_shore, shore_encountered
            if not nav._wet(st):
                tried_shore = False
            elif not tried_shore:
                tried_shore = shore_encountered = True
                remember_night_water(state)
                card_hit("C-367", "补木先尝试登岸，不从水中寻路去树")
                landed = yield from escape.escape_water_to_shore(ex, state)
                st, cur = _refresh_stance(ex, state)
                if not nav._wet(st):
                    if st.get("on_ground") is not True or (not landed and not nav_control.on_dry_ground(ex, st)):
                        raise _dry_wood_shore_blocked()
                    tried_shore = False
            return st, cur

        st, cur = yield from try_shore(st, cur)
        state.refresh_inventory(ex.client)
        if self.args["night_start"]:
            if nav._wet(st):
                raise _dry_wood_shore_blocked()
            yield from self._gather_nearby_at_night(ex, state, st, cur)
            if total_logs(state):
                memo_for(state).set_scout_breakout(None, dimension=_dim_of(st))
            return
        underground = not nav._wet(st) and is_underground_in_mine(ex, state)
        mine_site = (state.world_scope(), block_cell(cur)) if not nav._wet(st) else None
        if underground:
            near_logs = ex.client.find_blocks(types=list(ALL_LOGS), radius=10, limit=8) or {}
            has_level_log = any(
                isinstance(b.get("pos"), list) and len(b["pos"]) == 3
                and abs(float(b["pos"][1]) - cur[1]) <= 4.0
                for b in (near_logs.get("blocks") or [])
            )
            if not has_level_log:
                returned = yield from return_to_surface_from_mine(ex, state)
                if not returned and is_underground_in_mine(ex, state):
                    raise EnvBlocked(
                        "身处地下矿道，当前站位无可通行的返程路线，停止盲搜地表原木",
                        missing_predicate="mine_exit_route",
                        searched_volume="半径 10 内同层原木、已知回程锚点与有界向上阶梯",
                        wake_on="cell_or_inventory_changed",
                    )
                st, cur = yield from try_shore(*_refresh_stance(ex, state))
                mine_site = None

        state.refresh_inventory(ex.client)
        if not nav._wet(st):
            yield from self._maybe_craft_axe(ex, state)
        start_logs, want, memo, vc = total_logs(state), int(self.args["count"]), memo_for(state), _voxel_cache(state)

        preferred_species: Optional[str] = next((lg for lg in ALL_LOGS if state.count(lg) >= 1), None)
        wood_digs = _WoodDigs(ex, state, memo, vc)
        bad_positions = wood_digs.bad_positions
        last_nav_err: Optional[Replan] = None
        used_recovery = False
        attempts = stale_memo_skips = consecutive_stalls = dig_stalls = 0
        skipped_submerged = False
        stalled_site: Optional[tuple[str, tuple[int, int, int]]] = None
        move_stall_site: Optional[tuple[str, tuple[int, int, int]]] = None
        no_path_cell: Optional[tuple[int, int, int]] = None
        no_path_count = 0
        retry_nearest = False
        scan_pos: Optional[tuple[float, ...]] = None
        scan_time = 0.0
        scan_dim = ""
        scan_wet = False
        cached_near_blocks: list[dict] = []
        cached_r64_blocks: Optional[list[dict]] = None
        resolved_bases = {}
        dug_since_scan = False
        log_types = list(ALL_LOGS)
        waterline = Waterline(ex, state, _dim_of(st))
        skipped_across_water = False

        def buried_log(pos: Sequence[float]) -> bool:
            nonlocal underground, mine_site
            if not _is_buried_mineshaft_log(cur, pos, dim, underground=False):
                return False
            # 只有换站后遇到深层候选时才重读地下证据，复用开场判断。
            site = state.world_scope(), block_cell(cur)
            if site != mine_site:
                underground = is_underground_in_mine(ex, state)
                mine_site = site
            return not underground

        def scan_logs(radius: int) -> list[dict]:
            found = ex.client.find_blocks(types=log_types, radius=radius, limit=radius)
            blocks = found.get("blocks") or []
            wood_blocks = [
                b for b in blocks
                if not (isinstance(b, dict) and _is_valid_pos3(p := b.get("pos")) and buried_log(p))
            ]
            if len(wood_blocks) != len(blocks):
                card_hit("C-444", "补木扫描排除深层原木，不登记共享 wood 台账")
            memo.ingest_find_blocks({"blocks": wood_blocks}, dimension=dim, origin=st, category="wood")
            vc and vc.ingest_find_blocks(found, dimension=dim, client=ex.client)
            return wood_blocks

        def leave_unexpected_water(status, pos, before, target):
            cool_wood_water_route(vc, dim, before, target)
            card_hit("C-435", "补木接近后仍在水中，冷却出发站位的原木簇并寻岸")
            status, _ = yield from try_shore(status, pos)
            if _dim_of(status) != dim or nav._wet(status):
                raise _dry_wood_shore_blocked()
            raise wood_across_water_blocked()

        while total_logs(state) - start_logs < want and attempts < want + 6 and stale_memo_skips < 32:
            st, cur = yield from try_shore(*_refresh_stance(ex, state))
            wet = nav._wet(st)
            dim = _dim_of(st)
            if bare(dim) != waterline.dim:
                waterline = Waterline(ex, state, dim)
            cur_cell = (math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2]))
            vc and vc.clear_stance_blacklist_if_moved(cur)
            canopy_stalls = wood_canopy.active_stalls(state, cur) if not wet else ()

            def canopy_cooling(pos) -> bool:
                return any(stall.covers(pos) for stall in canopy_stalls) and not _can_dig_wood(ex, st, pos)

            now = time.monotonic()
            reused_scan = not (
                scan_pos is None or dim != scan_dim or wet != scan_wet or dug_since_scan
                or math.dist(cur, scan_pos) >= 6.0 or now - scan_time >= 15.0
            )
            if not reused_scan:
                scan_pos, scan_time, scan_dim = tuple(cur), now, dim
                scan_wet = wet
                cached_near_blocks = scan_logs(7 if wet else 32)
                cached_r64_blocks = None
                resolved_bases.clear()
                dug_since_scan = False
            cands, _ = _collect_live_woods(
                ex, st, cur, dim, memo, vc, cur_cell, bad_positions, cached_near_blocks, resolved_bases,
                buried_log=buried_log, direct_only=wet,
            )
            if canopy_stalls:
                cands = [b for b in cands if not canopy_cooling(b["pos"])]

            memo_fallback = not wet and not cands
            expand_high = not wet and bool(cached_near_blocks) and all(
                isinstance(b, dict) and _is_valid_pos3(b.get("pos")) and b["pos"][1] > cur[1] + _WOOD_EXPAND_ABOVE
                for b in cached_near_blocks
            )
            if memo_fallback or expand_high:
                # None 表示尚未扩搜；空列表也是有效快照。
                if cached_r64_blocks is None:
                    if expand_high:
                        card_hit("C-367", "近扫只见高位原木，扩搜低高差树干")
                    cached_r64_blocks = scan_logs(64)
                    reused_scan = False
                expanded, live_keys = _collect_live_woods(
                    ex, st, cur, dim, memo, vc, cur_cell, bad_positions, cached_r64_blocks, resolved_bases,
                    buried_log=buried_log,
                )
                if canopy_stalls:
                    expanded = [b for b in expanded if not canopy_cooling(b["pos"])]
                low_trunks = [b for b in expanded if abs(b["pos"][1] - cur[1]) <= _WOOD_LOW_TRUNK_DY] if expand_high else []
                cands = low_trunks or expanded or cands
            if memo_fallback:
                cooled_wood = vc is not None and any(
                    vc.is_unreachable(self.name, pt, dimension=dim, stance_cell=cur_cell) for pt in live_keys
                )
                if canopy_stalls:
                    cooled_wood |= any(canopy_cooling(pt) for pt in live_keys)
                for entry in memo.query("wood", dimension=dim, origin=st, include_unreachable=True):
                    pt = entry.pos
                    if buried_log(pt):
                        card_hit("C-444", "地表补木跳过已登记在共享 wood 台账中的深层原木")
                        continue
                    if pt in live_keys or pt in bad_positions or _is_under_feet(cur, pt) or _is_protected(pt):
                        continue
                    if (vc and vc.is_unreachable(self.name, pt, dimension=dim, stance_cell=cur_cell)) or canopy_cooling(pt):
                        cooled_wood = True
                        continue
                    if memo.is_blocked(pt, dimension=dim, category="wood"):
                        continue
                    cands.append({"pos": [pt[0], pt[1], pt[2]], "name": entry.block, "from_memo": True, "memo_status": entry.status})
                if (not cands and cooled_wood and not skipped_submerged and not skipped_across_water and last_nav_err is None
                        and not bad_positions
                        and stalled_site is None and total_logs(state) == start_logs):
                    card_hit("C-496", "原木候选仍在寻路冷却，等待区块外迁后再试")
                    raise EnvBlocked(
                        "原木候选仍在寻路冷却", missing_predicate="reachable_log_route",
                        searched_volume="半径 64 内可见原木和共享台账", wake_on="chunk_moved",
                    )

            if not cands:
                if wet and wood_digs.last_unconfirmed is None and total_logs(state) == start_logs:
                    raise _dry_wood_shore_blocked()
                break

            if preferred_species is None:
                preferred_species = bare(cands[0].get("name", "")) or None

            max_low_y = cur[1] + _WOOD_MAX_BASE_RISE

            def wood_order(b):
                pos = b["pos"]
                dist = eye_to_block_dist(st, pos)
                x, _, z = block_center(pos)
                return (
                    float(pos[1]) > max_low_y,  # 仍选到高位时，本轮没有低位候选。
                    abs(block_cell(pos)[1] - cur_cell[1]) > 2,
                    b["from_memo"],
                    b["memo_status"] not in ("live", "reachable", "untested"),
                    float(pos[1]) > cur[1] + 4.0 and dist > FAST_DIG_REACH,
                    dist if retry_nearest else 0.0,
                    not (preferred_species and bare(b.get("name", "")) == preferred_species and dist <= 18.0),
                    dist > FAST_DIG_REACH,
                    round(math.hypot(x - cur[0], z - cur[2]), 3),
                    b["memo_status"] != "reachable",
                    float(pos[1]),
                )

            chosen = min(cands, key=wood_order)
            target, from_memo = chosen["pos"], bool(chosen["from_memo"])
            raw_key = t_key = (int(target[0]), int(target[1]), int(target[2]))
            dy = t_key[1] - cur[1]
            if dy > _WOOD_MAX_BASE_RISE:
                # 活扫候选已经下探过；台账里的原木仍要按实际树干基部评估。
                if from_memo:
                    base, _ = _resolve_log_base(ex, vc, t_key, cur, dim)
                    if base != t_key:
                        if (base in bad_positions or _is_under_feet(cur, base) or _is_protected(base)
                                or memo.is_blocked(base, dimension=dim, category="wood")
                                or (vc and vc.is_unreachable(self.name, base, dimension=dim, stance_cell=cur_cell))):
                            bad_positions.add(t_key)
                            stale_memo_skips += 1
                            continue
                        target, t_key = list(base), base
                        dy = t_key[1] - cur[1]
                if dy > _WOOD_MAX_BASE_RISE:
                    horiz = math.hypot(t_key[0] + 0.5 - cur[0], t_key[2] + 0.5 - cur[2])
                    if (horiz < _WOOD_GENTLE_MIN_HORIZ or dy > _WOOD_GENTLE_MAX_RISE
                            or dy / max(horiz, 1.0) > _WOOD_GENTLE_SLOPE_MAX):
                        card_hit("C-367", "树干基部仍过高，当前站位不寻路到树梢")
                        bad_positions.update((raw_key, t_key))
                        if vc is not None:
                            if horiz < _WOOD_HIGH_BASE_LOCAL_COOLDOWN_HORIZ:
                                vc.mark_unreachable(self.name, t_key, dimension=dim, stance_cell=cur_cell)
                            else:
                                card_hit("C-490", "远距树干坡度或高差超限，仅在本轮跳过")
                        last_nav_err = Replan("没有可砍的裸露原木：已验证的树干基部高出站位超过十格")
                        stale_memo_skips += 1
                        continue

            dist = eye_to_block_dist(st, target)
            check_log = from_memo and dist <= 36.0
            check_water = not wet and bare(dim) == "overworld"
            check_canopy = dist > FAST_DIG_REACH
            x, y, z = t_key
            names = section_names(
                ex.client, chain(
                    (t_key,) if check_log else (),
                    _wood_water_cells(t_key) if check_water else (),
                    ((x, y - dy, z) for dy in range(1, 11)) if check_canopy else (),
                ),
                dimension=dim, reason="补木核对选中原木、邻水和树冠下方",
            )
            if check_log:
                probed = _probe_block_name(ex, target, vc=vc, dim=dim, names=names)
                if probed is not None and probed not in ALL_LOGS:
                    memo.mark_depleted(t_key, dimension=dim, category="wood")
                    bad_positions.add(t_key)
                    stale_memo_skips += 1
                    continue
                if probed is None and dist <= DIG_EYE_REACH:
                    bad_positions.add(t_key)
                    stale_memo_skips += 1
                    continue
            if check_water and wood_water_route_cooling(vc, dim, cur, t_key):
                skipped_across_water = True
                bad_positions.update((raw_key, t_key))
                stale_memo_skips += 1
                continue
            if check_water and water_entry_locked(state) and waterline.toward(cur, block_center(target)) is not None:
                cool_wood_water_route(vc, dim, cur, t_key)
                card_hit("C-435", "夜间或返岸冷却期不寻路、不挖拾隔水原木")
                skipped_across_water = True
                bad_positions.update((raw_key, t_key))
                stale_memo_skips += 1
                continue

            if check_water and _is_submerged_wood_log(ex, vc, t_key, dim, names=names):
                card_hit("C-356", "观察到原木邻水，跳过并冷却沉船原木簇")
                self._cool_move_target(
                    memo, vc, bad_positions, t_key, dim, "submerged_log", chosen["name"],
                    high_target=False, submerged=True,
                )
                skipped_submerged = True
                stale_memo_skips += 1
                continue

            if check_canopy and _is_floating_canopy_log(ex, vc, t_key, dim, names=names):
                bad_positions.update((t_key[0], t_key[1] + dy, t_key[2]) for dy in range(5))
                memo.mark_unreachable(
                    t_key, dimension=dim, category="wood", error_code="floating_canopy", block=chosen["name"],
                )
                vc and vc.mark_unreachable("gather_wood", t_key, dimension=dim, stance_cell=cur_cell)
                stale_memo_skips += 1
                continue

            attempts += 1
            reobserve_target = False
            remote_memo = from_memo and dist > 36.0
            if not wet and (remote_memo or not _can_dig_wood(ex, st, target)):
                if not remote_memo and eye_to_block_dist(st, target) <= FAST_DIG_REACH:
                    before = cur
                    reobserve_target = True
                    yield from _clear_los(ex, state, st, target, max_clear=2, reach=FAST_DIG_REACH, vc=vc, dim=dim, soft_only=True)
                    st, cur = _refresh_stance(ex, state)
                    if nav._wet(st):
                        yield from leave_unexpected_water(st, cur, before, t_key)
                if remote_memo or not _can_dig_wood(ex, st, target):
                    before = cur
                    if check_water and waterline.toward(cur, block_center(target)) is not None:
                        if can_swim(state, st) and dist <= 21:
                            protected = lambda p: _is_protected(p, state=state)
                            bank = log_base_stance(ex, state, target, protected=protected)
                            if bank is not None:
                                if (yield from scout_coast(ex, state, waterline, cur, (bank,), protected)):
                                    scan_pos = None
                                    continue
                                st, cur = _refresh_stance(ex, state)
                                if nav._wet(st):
                                    yield from leave_unexpected_water(st, cur, before, t_key)
                                if st.get("on_ground") is False:
                                    raise _dry_wood_shore_blocked()
                        cool_wood_water_route(vc, dim, before, t_key)
                        card_hit("C-435", "隔水原木无可用近岸短渡，不发陆地寻路")
                        bad_positions.update((raw_key, t_key))
                        skipped_across_water = True
                        continue
                    move_site = (dim, block_cell(cur))
                    high_target = t_key[1] - move_site[1][1] > 2
                    canopy_scope = (
                        state.world_scope() if bare(dim) == "overworld" and cur[1] - t_key[1] >= 4
                        and wood_canopy.dry_landed(st) else None
                    )
                    try:
                        approach = log_base_stance(
                            ex, state, target, protected=lambda p: _is_protected(p, state=state),
                        ) if high_target else None
                        if high_target and approach is None:
                            self._cool_move_target(
                                memo, vc, bad_positions, t_key, dim, "unreachable", chosen["name"], high_target=True,
                            )
                            last_nav_err = Replan("没有可砍的裸露原木：高位原木缺少可站的树干基部")
                            continue
                        if approach is not None:
                            card_hit("C-381", "高位原木改为接近已确认的干燥树干基部")
                            if dy > _WOOD_MAX_BASE_RISE:
                                card_hit("C-490", "无低位原木，沿缓坡接近已确认落脚点的高处树干")
                        reobserve_target = True
                        dest = approach if approach is not None else nav._hop_center(t_key)
                        direct_retry = (
                            wood_canopy.dry_landed(st) and abs(dest[1] - cur[1]) <= 6
                            and math.dist(cur, dest) <= DIRECT_SEGMENT_RETRY_RANGE
                            # The original log already passed the waterline check above.
                            and (approach is None or waterline.toward(cur, approach) is None)
                        )
                        result = yield from move_or_fallback(
                            ex, state, approach if approach is not None else target,
                            purpose=self.name, rng=0.4 if approach is not None else 3, timeout=_STARTER_HOP_S,
                            reached=None if approach is not None else lambda st: _can_dig_wood(ex, st, target),
                            allow_direct_after_segments=direct_retry, shore_on_wet=False,
                        )
                        if not result["ok"]:
                            raise result["error"]
                    except GeneratorExit:
                        last = self.last or {}
                        if last.get("op") == "move_to" and (code := last.get("error_code")) in _STARTER_MOVE_FAILURES:
                            self._cool_move_target(
                                memo, vc, bad_positions, t_key, dim, code, chosen["name"], high_target=high_target,
                            )
                        raise
                    except Replan as e:
                        code = _starter_move_failure(ex, e)
                        after, after_pos = _refresh_stance(ex, state)
                        if nav._wet(after):
                            yield from leave_unexpected_water(after, after_pos, before, t_key)
                        # Executor 会把 HTTP ReadTimeout 归一为 timeout；此处也覆盖显式 read_timeout。
                        submerged = code in ("read_timeout", "timeout", "path_not_found") and _is_submerged_wood_log(
                            ex, vc, t_key, dim, force=True,
                        )
                        if submerged:
                            card_hit("C-356", "原木寻路失败后确认邻水，按沉船簇冷却")
                        retry_nearest = True
                        if code == "stalled":
                            stalled_site = move_site
                        if code == "path_not_found" and not submerged:
                            move_cell = block_cell(cur)
                            no_path_count = no_path_count + 1 if no_path_cell == move_cell else 1
                            no_path_cell = move_cell
                        else:
                            no_path_cell, no_path_count = None, 0
                        recover_step = no_path_count == 2 and not used_recovery
                        recover_stance = (code == "stalled" and not used_recovery and not high_target
                                          and state.st.get("on_ground") is not False)
                        # Use the request origin, not the stance a stalled path or recovery left us on.
                        canopy_origin = None
                        if code in _WOOD_STALL_CODES and not submerged and canopy_scope is not None:
                            if state.world_scope() != canopy_scope:
                                raise
                            x, y, z = move_site[1]
                            if any(wood_canopy.same_canopy(stall.origin, cur) for stall in canopy_stalls) or (
                                (_probe_block_name(ex, (x, y - 1, z), vc=vc, dim=dim,
                                                   reason="补木卡停后核对出发树冠") or "").endswith("_leaves")
                            ):
                                canopy_origin = tuple(cur)
                        recovering = recover_stance or recover_step
                        escaped = False
                        if recovering:
                            recover_st, cur = _refresh_stance(ex, state)
                            if nav._wet(recover_st):
                                yield from leave_unexpected_water(recover_st, cur, before, t_key)
                        try:
                            if recovering:
                                used_recovery = True
                                if recover_step:
                                    escaped = yield from self._climb_path_failure_step(ex, state, move_cell)
                                else:
                                    if canopy_origin is not None and state.world_scope() != canopy_scope:
                                        raise
                                    escaped, _ = yield from _run_nav_recovery(ex, state, cur, dest=target, stalled=True)
                        finally:
                            if not escaped and canopy_origin is None and not nav._wet(state.st):
                                self._cool_move_target(
                                    memo, vc, bad_positions, t_key, dim, code, chosen["name"],
                                    high_target=high_target, submerged=submerged,
                                    no_waypoint=isinstance(e, nav.NoObservedWaypoint),
                                )
                        if nav._wet(state.st):
                            yield from leave_unexpected_water(state.st, state.pos, before, t_key)
                        direct_dig = False
                        if canopy_origin is not None:
                            # Recovery refreshes the stance after its last action.
                            st = state.st if recovering else _refresh_stance(ex, state)[0]
                            if st.get("on_ground") is False:
                                st = settle_dry_landing(ex, state)
                            if state.world_scope() != canopy_scope or not wood_canopy.dry_landed(st):
                                raise
                            cur = st["pos"]
                            direct_dig = not _is_under_feet(cur, target) and _can_dig_wood(ex, st, target)
                            if direct_dig:
                                reused_scan = True  # Recheck the log before digging from the new stance.
                                moved_for_target = True
                                card_hit("C-209", "恢复后视线与眼距已可直接砍伐，不再寻路")
                            elif wood_canopy.same_canopy(canopy_origin, cur):
                                escaped = False
                                prior = wood_canopy.remember_stall(state, canopy_origin, t_key, cur)
                                card_hit("C-209", "低处树簇寻路失败后仍在同冠，保留出发邻域冷却")
                                if prior is not None:
                                    memo.advance_spiral_cursor(dimension=dim)
                                    card_hit("C-209", "同冠第二个树簇失败，挂起补木直到安全离冠或冷却到期")
                                    raise wood_canopy.CanopyLogRouteBlocked(state, prior) from e
                            else:
                                escaped = True
                        if not direct_dig:
                            if escaped:
                                # 卡的是旧站位而非目标；已确认移位，可从新站位重新选目标。
                                consecutive_stalls, move_stall_site = 0, None
                                stalled_site = None
                                no_path_cell, no_path_count = None, 0
                                scan_pos = None
                                continue
                            last_nav_err = e
                            if code in _WOOD_STALL_CODES:
                                consecutive_stalls = consecutive_stalls + 1 if move_stall_site == move_site else 1
                                move_stall_site = move_site
                            else:
                                consecutive_stalls, move_stall_site = 0, None
                            if consecutive_stalls >= 2:
                                memo.advance_spiral_cursor(dimension=dim)
                                end_st, end = _refresh_stance(ex, state)
                                if nav._wet(end_st):
                                    yield from leave_unexpected_water(end_st, end, before, t_key)
                                break
                            continue
                        reachable = True
                    else:
                        _check_local_action(result)
                        consecutive_stalls, move_stall_site = 0, None
                        no_path_cell, no_path_count = None, 0
                        st, cur = _refresh_stance(ex, state)
                        if nav._wet(st):
                            yield from leave_unexpected_water(st, cur, before, t_key)
                        reachable = _can_dig_wood(ex, st, target)
                    if not reachable and eye_to_block_dist(st, target) <= FAST_DIG_REACH:
                        yield from _clear_los(ex, state, st, target, max_clear=2, reach=FAST_DIG_REACH, vc=vc, dim=dim, soft_only=True)
                        st, cur = _refresh_stance(ex, state)
                        if nav._wet(st):
                            yield from leave_unexpected_water(st, cur, before, t_key)
                        reachable = _can_dig_wood(ex, st, target)
                    if not reachable:
                        # A range-based move can return before the log is actually within dig reach.
                        self._cool_move_target(
                            memo, vc, bad_positions, t_key, dim, "unreachable", chosen["name"], high_target=high_target,
                        )
                        if move_site == (_dim_of(st), block_cell(cur)):
                            stalled_site = move_site
                        retry_nearest = True
                        continue

            target_name = chosen["name"]
            cached_target = reused_scan and not from_memo
            if cached_target or reobserve_target:
                if from_memo:
                    st, cur = _refresh_stance(ex, state)
                if _dim_of(st) != dim:
                    continue
                # 复用扫描或移动、清障后，真正挖前确认该格仍是原木。
                probed = _probe_block_name(ex, target, vc=vc, dim=dim, force=True, reason="补木挖前复核原木")
                if probed is not None and probed not in ALL_LOGS:
                    memo.mark_depleted(t_key, dimension=dim, category="wood")
                    bad_positions.add(t_key)
                    continue
                if probed is None:
                    bad_positions.add(t_key)
                    continue
                target_name = probed

            no_path_cell, no_path_count = None, 0
            dig_key, batched = t_key, False
            try:
                if reobserve_target:
                    state.invalidate_inventory()
                yield from nav.prepare_wood_axe(ex, state)
                yield from _ensure_wood_space(ex, state, bare(target_name), phase="开砍前")
                if wet:
                    st, cur = _refresh_stance(ex, state)
                    if _dim_of(st) != dim or _is_under_feet(cur, target) or not _can_dig_wood(ex, st, target):
                        continue
                    card_hit("C-367", "登岸未成，只砍当前眼距及视线可达原木")
                else:
                    def excluded(cell: tuple[int, int, int]) -> bool:
                        return (cell in bad_positions or memo.is_blocked(cell, dimension=dim, category="wood")
                                or (vc is not None and vc.is_unreachable(
                                    self.name, cell, dimension=dim, stance_cell=block_cell(cur),
                                ))
                                or (cell != t_key and _is_submerged_wood_log(ex, vc, cell, dim)))

                    with closing(self._gather_trunk(
                        ex, state, target, bare(target_name), want - (total_logs(state) - start_logs),
                        dim=dim, vc=vc, wood_digs=wood_digs, excluded=excluded,
                    )) as trunk:
                        for step in trunk:
                            if step["op"] == "dig":
                                batched, dig_key = True, tuple(step["pos"])
                                receipt = step["result"] or {}
                                if bare(receipt.get("dug")) in ALL_LOGS and not (
                                    receipt.get("interrupted_by") or receipt.get("dimension_changed")
                                ):
                                    dug_since_scan = True
                                    memo.mark_depleted(dig_key, dimension=dim, category="wood")
                            yield step
                if not batched:
                    dug_res = yield from wood_digs.cut(target, bare(target_name))
                    _check_local_action(dug_res)
                    dug_since_scan = bare(dug_res.get("dug")) in ALL_LOGS
                    if vc is not None:
                        vc.invalidate(t_key, dimension=dim)
                    memo.mark_reachable(t_key, dimension=dim, category="wood", block=chosen["name"])
                    after_name = _probe_block_name(ex, target, vc=vc, dim=dim)
                    if after_name is not None and after_name not in ALL_LOGS:
                        memo.mark_depleted(t_key, dimension=dim, category="wood")
                consecutive_stalls, move_stall_site, dig_stalls = 0, None, 0
                retry_nearest = False
            except Replan as e:
                code, _ = failure(e)
                if code == "protected_region":
                    _mark_protected(dig_key)
                    memo.mark_protected(dig_key, dimension=dim, category="wood", block=chosen["name"])
                    raise Replan(f"原木 {list(dig_key)} 位于出生点保护区，已标记外迁") from e
                if code in _WOOD_LOCAL_DIG_FAILURES and "抢占" not in str(e):
                    state.refresh_inventory(ex.client)
                    if wood_digs.stop:
                        break
                    continue
                if "抢占" not in str(e) and (
                    code in ("unreachable", "dig_timeout", "path_not_found", "stalled")
                    or batched and code in self._batch_dig_errors
                ):
                    bad_positions.add(dig_key)
                    memo.mark_unreachable(dig_key, dimension=dim, category="wood", error_code=code, block=chosen["name"])
                    if vc is not None:
                        vc.mark_unreachable(self.name, dig_key, dimension=dim, stance_cell=block_cell(cur))
                    last_nav_err = e
                    if batched:
                        state.refresh_inventory(ex.client)
                    else:
                        yield rec("dig", pos=target, error_code=code)
                    if code == "stalled":
                        stalled_site = (dim, block_cell(cur))
                        retry_nearest = True
                        dig_stalls += 1
                        if dig_stalls >= 2:
                            break
                    continue
                raise
            state.refresh_inventory(ex.client)

        if wood_digs.last_unconfirmed is not None and total_logs(state) - start_logs < want:
            raise wood_digs.last_unconfirmed

        if total_logs(state) <= start_logs:
            if nav._wet(state.st):
                raise _dry_wood_shore_blocked()
            repeated_move_stall = move_stall_site if consecutive_stalls >= 2 else None
            if repeated_move_stall is not None or stalled_site is not None or no_path_count >= 2:
                end_st, end = _refresh_stance(ex, state)
                was_airborne = end_st.get("on_ground") is False
                if was_airborne:
                    # /stop can release the pathfinder mid-hop. Compare the landed cell.
                    end_st = settle_dry_landing(ex, state)
                    end = end_st.get("pos") or state.pos
                end_site = (_dim_of(end_st), block_cell(end))
                if nav._wet(end_st):
                    raise _dry_wood_shore_blocked()
                if (end_st.get("on_ground") is True and end_site == repeated_move_stall
                        and (shore_encountered or _beside_wood_shore(ex, end_site[1]))):
                    card_hit("C-367", "涉水或邻水站位两次原木寻路卡停未获木，换岸后重试")
                    raise EnvBlocked(
                        "水岸站位连续寻路原木卡停，挂起补木并先外迁换岸",
                        missing_predicate="reachable_wood_site", searched_volume="同站位两次寻路与近场恢复路线",
                        wake_on="chunk_moved",
                    ) from last_nav_err
                if end_st.get("on_ground") is False and last_nav_err is not None:
                    raise last_nav_err
                if end_st.get("on_ground") is True and (
                    end_site == repeated_move_stall or end_site == stalled_site
                    or (no_path_count >= 2 and end_site == (dim, no_path_cell))
                ):
                    if was_airborne:
                        card_hit("C-268", "补木寻路结束后复查落地，同格无产出，挂起补木")
                    raise EnvBlocked(
                        "同站位找不到可砍原木，接近或挖掘受阻，挂起补木",
                        missing_predicate="reachable_log_route",
                        searched_volume="已尝试的原木目标与可用的近场恢复路线",
                        wake_on="cell_or_inventory_changed",
                    ) from last_nav_err
            if last_nav_err is not None:
                card_hit("C-496", "候选原木及安全接近路线已用尽，等待区块外迁后再试")
                raise EnvBlocked(
                    f"候选原木及安全接近路线已用尽: {last_nav_err}", missing_predicate="reachable_log_route",
                    searched_volume="已尝试的树干基部和原木簇", wake_on="chunk_moved",
                ) from last_nav_err
            if skipped_across_water:
                raise wood_across_water_blocked()
            if cached_r64_blocks == []:
                scan_distant_wood(ex, state, memo, _dim_of(state.st), skip_log=buried_log)
            if total_logs(state) == 0 and bare(dim) == "overworld":
                memo.arm_scout_breakout(dimension=dim)
            raise _no_wood_blocked()
        memo.set_scout_breakout(None, dimension=dim)

    def verify_done(self, state: "State", before_counts: dict[str, int]) -> str:
        before = sum(before_counts.get(k, 0) for k in ALL_LOGS)
        return "gather_wood 正常结束但未采到原木" if total_logs(state) + self._axe_logs_spent <= before else ""


@register
class CraftGear(Skill):
    name = "craft_gear"
    params = {
        "item": Param(
            str,
            "stick 限不足两根且有2木板/2竹子（原木可拆）；石镐缺棍缺木先 gather_wood",
            choices=("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "stone_axe", "stone_sword", "furnace", "stick",
                     "crafting_table"),
            default="wooden_pickaxe",
        ),
    }
    description = "合成基础装备；缺木先用 gather_wood 补木"
    goal = "craft:{item}"
    cooldown_s = 20.0
    verified = "live"
    _OWNED_REASON = "已持有成品或可替代的镐"
    _mine_exit_recovery = False
    _pickaxe_prep = False
    _stone_plus_prep = False
    _mining_pick_restock = False
    _night_local = False
    _night_read_block: BlockReader | None = None
    night_pick_scope = "night_mine:stone_pickaxe"
    night_furnace_scope = "night_mine:furnace"
    _PICKAXE_PREP_KEY = "craft:any_pickaxe"
    _STONE_PICK_PREP_KEY = "craft:stone_plus_pickaxe"
    opening_kit: bool = False

    @classmethod
    def for_pickaxe_prep(cls, item: str, *, local: bool, stone_plus: bool = False) -> "CraftGear":
        skill = cls(item=item)
        if local:
            skill.goal = cls._STONE_PICK_PREP_KEY if stone_plus else cls._PICKAXE_PREP_KEY
        skill._pickaxe_prep = True
        skill._stone_plus_prep = stone_plus
        return skill

    @classmethod
    def for_mining_pick_restock(cls, item: str) -> "CraftGear":
        skill = cls(item=item)
        skill.goal = f"mining_restock:{item}"
        skill._mining_pick_restock = True
        return skill

    @classmethod
    def for_mine_exit(cls, item: str | None) -> "CraftGear":
        skill = cls(item=item or "stone_pickaxe")
        skill.goal = "mine_exit:pickaxe"
        skill._mine_exit_recovery = True
        return skill

    @classmethod
    def for_night_mine_pick(cls) -> "CraftGear":
        skill = cls(item="stone_pickaxe")
        skill.goal = cls.night_pick_scope
        skill._night_local = True
        return skill

    @classmethod
    def for_night_furnace(cls, *, read_block: BlockReader | None = None) -> "CraftGear":
        skill = cls(item="furnace")
        skill.goal = cls.night_furnace_scope
        skill._night_local = True
        skill._night_read_block = read_block
        return skill

    @classmethod
    def blocked(cls, state: "State") -> str:
        return cls._item_availability(state, first_only=True)[0]

    @classmethod
    def menu_entry(cls, state: "State") -> tuple[str, dict[str, Param]]:
        reason, available = cls._item_availability(state)
        item = cls.params["item"]
        if reason or available == item.choices:
            return reason, cls.params
        card_hit("C-184", "战术菜单过滤不可启动的 craft_gear 配方")
        return "", {"item": replace(item, choices=available,
                                    default=item.default if item.default in available else REQUIRED)}

    @classmethod
    def _item_availability(cls, state: "State", *, first_only: bool = False) -> tuple[str, tuple[str, ...]]:
        available = []
        missing = []
        for target in cls.params["item"].choices:
            reason = cls._item_blocker(state, target)
            if not reason:
                if first_only:
                    return "", (target,)
                available.append(target)
            elif reason != cls._OWNED_REASON:
                missing.append(f"{target}：{reason}")
        if available:
            return "", tuple(available)
        return "；".join(missing) or cls._OWNED_REASON, ()

    @classmethod
    def _item_blocker(cls, state: "State", target: str) -> str:
        if target == "iron_pickaxe":
            if iron_pick_stock_covered(state):
                return cls._OWNED_REASON
            if state.count("iron_ingot") < IRON_PICK_INGOTS:
                return f"铁锭不足（需 {IRON_PICK_INGOTS} 块）"
        elif state.count(target) >= (2 if target == "stick" else 1) or (
            target == "wooden_pickaxe" and best_pickaxe(state) is not None
        ):
            return cls._OWNED_REASON
        if target == "crafting_table":
            return _gear_craft_backoff(state, target) if can_afford_gear(state, target) else "缺少四块同种木板"
        if can_afford_gear(state, target, assume_no_table=False):
            if gear_table_block(state, target) is not None:
                return "当前站位无可达工作台，先补原木或安全换位找台"
            return _gear_craft_backoff(state, target)
        if target == "stick":
            return "缺少制棍用的木板、原木或竹子"
        _, sticks, cobble = _GEAR_NEEDS[target]
        if total_cobble(state) < cobble:
            return f"圆石不足（需 {cobble} 块）"
        if target in ("stone_pickaxe", "iron_pickaxe", "stone_axe"):
            return f"需 {sticks} 根木棍，缺少制棍的木板或原木，先用 gather_wood 补木"
        return "缺少木板或原木"

    def can_start(self, state: "State") -> bool:
        if self._night_local:
            if self.args["item"] == "stone_pickaxe":
                return night_mine_pick_ready(state, state.st)
            return night_local_furnace_ready(state, state.st, read_block=self._night_read_block)
        if self._mining_pick_restock:
            return can_afford_gear(state, self.args["item"], assume_no_table=False)
        if self._pickaxe_prep and mine_pick_prep_item(state, stone_plus=self._stone_plus_prep) is not None:
            return True
        return not self._item_blocker(state, str(self.args["item"]))

    @classmethod
    def material_plan(cls, args: dict, state: "State") -> tuple[tuple[str, int, str], ...]:
        if args["item"] != "iron_pickaxe":
            return ()
        plan = (("iron_ingot", IRON_PICK_INGOTS, "consume"),)
        # 缺棍时现做；只预留从现有库存消耗的木棍。
        if sticks := min(state.count("stick"), _GEAR_NEEDS["iron_pickaxe"][1]):
            return (*plan, ("stick", sticks, "consume"))
        return plan

    def run(self, ex: "Executor", state: "State") -> Iterator[dict]:
        if self._mining_pick_restock:
            pick = self.args["item"]
            craft = try_craft_spare_iron_pick if pick == "iron_pickaxe" else try_craft_spare_stone_pick
            if not (yield from craft(ex, state, reserved_columns=(), can_carve=False, replace_worn=True)):
                raise Replan(f"当前站位无法安全就地补造 {pick}")
            return
        if self._mine_exit_recovery:
            yield from craft_mine_exit_pick(ex, state)
            return
        target = str(self.args["item"])
        if self._night_local:
            if target == "stone_pickaxe":
                crafted = yield from try_craft_spare_stone_pick(ex, state, night_local=True)
                predicate = NIGHT_LOCAL_PICK_WORKSITE
            else:
                crafted = yield from try_craft_night_furnace(ex, state)
                predicate = NIGHT_LOCAL_FURNACE_WORKSITE
            if not crafted:
                card_hit("C-285", f"夜间无安全近场工位合成 {target}，等待脚格或库存改变")
                raise EnvBlocked(
                    f"当前没有干燥净空站位、可达工作台或不占退路的空气放台格，暂停就地合成 {target}",
                    missing_predicate=predicate, searched_volume="当前脚格、可交互工作台及相邻空气格",
                    wake_on="cell_or_inventory_changed",
                )
            return
        st, origin = _refresh_stance(ex, state)
        if target == "stick":
            state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        local_pick = None
        if self._pickaxe_prep:
            pick = best_pickaxe(state)
            has_pick = pick in STONE_OR_BETTER_PICKS if self._stone_plus_prep else pick is not None
            if has_pick:
                return
            local_pick = mine_pick_prep_item(state, stone_plus=self._stone_plus_prep)
            if self._stone_plus_prep and local_pick is None:
                raise Replan("井下就地补石镐的条件已变化")
            if local_pick is not None:
                if (yield from recover_mine_prep_pick(ex, state, stone_plus=self._stone_plus_prep)):
                    if self._stone_plus_prep:
                        card_hit("C-497", "原矿道就地恢复石级镐能力，免返表")
                    else:
                        card_hit("C-221", "矿道就地补镐已确认入包，交还目标规划")
                    return
                st, origin = _refresh_stance(ex, state)
                if not can_afford_gear(state, target, assume_no_table=False):
                    target = local_pick
        before_target = state.count(target)
        reason = self._item_blocker(state, target) if target == "iron_pickaxe" else _gear_craft_backoff(state, target)
        if reason:
            raise Replan(reason)
        shelter = shelter_at_stance(state, st)
        craft_pick = target in ("stone_pickaxe", "wooden_pickaxe")
        night_starter = (
            shelter is None and best_pickaxe(state) not in STONE_OR_BETTER_PICKS
            and (is_night_pickaxe_window(st) if craft_pick else
                 target in ("stick", "stone_sword", "stone_axe") and is_night_shelter_window(st))
        )
        clear_dist = 10.0 if craft_pick else 12.0
        hp = st.get("health", 20)

        def check_local() -> None:
            if shelter is not None:
                require_shelter_worksite(ex, state)
            else:
                _refresh_night_starter_stance(ex, state, origin, radius=1.0, min_health=hp, clear_dist=clear_dist)

        check_safety = check_local if shelter is not None or night_starter else None
        if target == "stick":
            if total_planks(state) < 2 and state.count("bamboo") < 2:
                yield from _prepare_recipe_planks(ex, state, 2, "stick", check_safety=check_safety)
            if check_safety is not None:
                check_safety()
            if before_target == 1:
                card_hit("C-789", "仅剩一根木棍，执行补棍合成")
            yield from craft_recipe(ex, state, "stick", goal_qty=state.count("stick") + 1)
            return
        if target == "crafting_table":
            yield from _prepare_recipe_planks(ex, state, _GEAR_NEEDS[target][0], target, check_safety=check_safety)
            yield from _craft_with_space(ex, state, target, check_safety=check_safety)
            return
        p_need, s_need, c_need = _GEAR_NEEDS[target]
        dim = _dim_of(st)
        table_world = _table_world(state, st)
        if total_cobble(state) < c_need:
            raise Replan(f"合成 {target} 圆石不足：需 {c_need}，现 {total_cobble(state)}")
        if not can_afford_gear(state, target, assume_no_table=False):
            card_hit("C-212", f"{target} 即使有台也付不起配方，跳过寻台")
            raise Replan(f"合成 {target} 木板不足：同种材料无法完成木棍及目标配方，需补充原木")
        if local_pick is None and (wait := gear_table_block(state, target)):
            raise wait

        def craft_table_recipe(
            item: str, table: list, *, avoid_on_timeout: bool = False, verify_landing: bool = False,
        ) -> Iterator[dict]:
            try:
                yield from _craft_with_space(ex, state, item, table_pos=table, check_safety=check_safety,
                                             table_world=table_world, verify_landing=verify_landing)
            except CraftWindowFault:
                if (avoid_on_timeout and _table_world(state, state.snapshot()) == table_world
                        and not craft_table_cooling(state, table)):
                    # craft_once already cools the candidate when inventory is unchanged.
                    _forget_known_table(table)
                    memo_for(state).mark_unreachable(
                        table, dimension=dim, category="station", error_code="window_timeout", block="crafting_table",
                    )
                    card_hit("C-322", "已有工作台合成窗超时且未确认产出，按台位暂避")
                raise

        batch_kit = self.opening_kit and local_pick is None and target in (
            "stone_pickaxe", "stone_axe", "stone_sword", "furnace",
        )

        def finish_gear(table: list, *, avoid_on_timeout: bool = False) -> Generator[dict, None, bool]:
            if batch_kit:
                def craft_local(item: str) -> Iterator[dict]:
                    return craft_table_recipe(item, table, avoid_on_timeout=avoid_on_timeout, verify_landing=True)

                return (yield from _finish_starter_kit(ex, state, craft_local, check_safety=check_safety))

            if target == "stone_pickaxe":
                state.refresh_inventory(ex.client)
                if (total_cobble(state) >= 6 and not best_axe(state)
                        and can_afford_gear(state, "stone_axe", assume_no_table=False)):
                    yield from _prepare_gear_sticks(ex, state, 2, check_safety=check_safety)
                    yield from craft_table_recipe("stone_axe", table, avoid_on_timeout=avoid_on_timeout)
            return True

        if shelter is not None:
            st, shelter = require_shelter_worksite(ex, state)
            if not can_afford_gear(state, target, assume_no_table=True):
                shelter = observe_shelter_stations(ex, state, st, shelter, ("crafting_table",))
                if "crafting_table" not in shelter.get("work_stations", {}):
                    raise suspend_gear_table(state, st, target)
            yield from _prepare_gear_sticks(ex, state, s_need, check_safety=check_local)
            table = yield from shelter_crafting_table(ex, state)
            yield from _prepare_recipe_planks(ex, state, p_need, target, check_safety=check_local)
            try:
                yield from _craft_with_space(ex, state, target, table_pos=table, check_safety=check_local,
                                             table_world=table_world, verify_landing=True)
                yield from finish_gear(table)
            except CraftTableStanceBlocked:
                # Sealed work only uses the original stance; C-189 cannot reposition here.
                current = shelter_at_stance(state, state.snapshot())
                if (current is not None and not current.get("craft_worksite_blocked")
                        and current["pos"] == shelter["pos"] and current.get("dim") == shelter.get("dim")
                        and current.get("entered_at") == shelter.get("entered_at")
                        and state.is_in_sealed_shelter()):
                    current["craft_worksite_blocked"] = True
                    state.set_sealed_shelter(current)
                    card_hit("C-361", "封口内工作台合成卡停且不能安全换位，本次封口停止派发三阶合成")
                raise
            state.refresh_inventory(ex.client)
            return

        def local_placement_allowed(now: dict, *, require_ground: bool = True) -> bool:
            return (_is_valid_pos3(now.get("pos")) and now.get("ready") is not False and now.get("alive") is not False
                    and (not require_ground or now.get("on_ground") is True) and not state.in_safe_mode
                    and not any(now.get(k) for k in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
                    and hostile_clear(now, clear_dist if night_starter else 8.0))

        def settle_local_table_stance(now: dict) -> dict:
            def safe_to_wait(status: dict) -> bool:
                return (local_placement_allowed(status, require_ground=False)
                        and (not night_starter or safe_for_night_work(state, status, clear_dist=clear_dist)))

            if (now.get("on_ground") is not False or not safe_to_wait(now)
                    or not can_afford_gear(state, target, assume_no_table=True)):
                return now

            health, hurt_at = state.hp, state.last_hurt_at
            poll_s = 0.1
            deadline = time.monotonic() + 0.6
            while time.monotonic() + poll_s < deadline:
                time.sleep(poll_s)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    now, _ = _refresh_stance(ex, state, timeout_s=remaining)
                except TimeoutError:
                    break
                if (_table_world(state, now) != table_world or not safe_to_wait(now)
                        or state.hp < health or state.last_hurt_at > hurt_at):
                    raise Replan("等待落地期间会话或安全状态变化")
                if now.get("on_ground") is not False:
                    if now.get("on_ground") is True:
                        card_hit("C-349", "短时复读取到安全落地，恢复就地工位检查")
                    break
            return now

        if night_starter:
            st = settle_local_table_stance(st)
            if nav._wet(st):
                card_hit("C-373", "夜间开局不寻路登岸，涉水时挂起工作台工位")
                raise CraftTableStanceBlocked(
                    time.monotonic() + _TABLE_CRAFT_FAILURE_TTL_S, message="夜间合成站位涉水，等待安全登岸",
                )
            _check_night_starter(state, st, clear_dist=clear_dist)
        memo = memo_for(state)

        valid_tables: list[dict] = []
        seen_table_cells: set[_TableCell] = set()
        skipped_tables: set[_TableCell] = set()
        skipped_cooled_table = False
        approach_stalled = False

        def _add_table_cand(pos_raw, *, from_memo: bool) -> None:
            nonlocal skipped_cooled_table, approach_stalled
            if not _is_valid_pos3(pos_raw) or _is_protected(pos_raw):
                return
            cell = block_cell(pos_raw)
            if cell in skipped_tables:
                return
            if memo.is_blocked(pos_raw, dimension=dim, category="station"):
                if not approach_stalled:
                    approach_stalled = any(
                        memo.is_blocked(pos_raw, dimension=dim, category="station", error_code=code)
                        for code in ("stalled", "stalled_early", "unreachable_recent")
                    )
                if not skipped_cooled_table:
                    skipped_cooled_table = craft_table_cooling(state, pos_raw)
                return
            if cell in seen_table_cells:
                return
            if eye_to_block_dist(st, pos_raw) > 64.0:
                return
            seen_table_cells.add(cell)
            valid_tables.append({"name": "crafting_table", "pos": list(cell), "from_memo": from_memo})

        def scan_nearby_tables(radius: int) -> None:
            nearby_resp = ex.client.find_blocks(types=["crafting_table"], radius=radius, limit=5)
            memo.ingest_find_blocks(nearby_resp, dimension=dim, origin=st, category="station")
            for b in nearby_resp.get("blocks") or []:
                if isinstance(b.get("pos"), list) and len(b["pos"]) == 3:
                    _add_table_cand(b["pos"], from_memo=False)

        def scan_tables() -> None:
            nonlocal skipped_cooled_table, approach_stalled
            valid_tables.clear()
            seen_table_cells.clear()
            skipped_cooled_table = approach_stalled = False
            scan_nearby_tables(5 if night_starter else 16)
            if not night_starter:
                for e in memo.query("station", dimension=dim, origin=st):
                    if e.block == "crafting_table" and e.status in ("untested", "reachable"):
                        _add_table_cand(e.pos, from_memo=True)
                if hasattr(memo, "stations"):
                    for spos in memo.stations("crafting_table", dimension=dim):
                        _add_table_cand(spos, from_memo=True)
                camp = memo.get_camp(dimension=dim) if hasattr(memo, "get_camp") else None
                if isinstance(camp, dict) and camp.get("crafting_table") is not None:
                    _add_table_cand(camp["crafting_table"], from_memo=True)
                for kpos in KNOWN_TABLES:
                    _add_table_cand(kpos, from_memo=True)
            valid_tables.sort(key=lambda b: eye_to_block_dist(st, b["pos"]))

        scan_tables()

        def record_table(pos: list) -> None:
            _record_known_table(pos)
            memo.mark_reachable(pos, dimension=dim, category="station", block="crafting_table")
            _record_station(memo, "crafting_table", pos, dim)

        def probe_table(pos: list, *, force: bool = False, names=None) -> Optional[str]:
            name = _probe_block_name(ex, pos, dim=dim, force=force, names=names)
            if name is not None and name != "crafting_table":
                _forget_known_table(pos)
                memo.mark_depleted(pos, dimension=dim, category="station")
                memo.remove_station("crafting_table", pos, dimension=dim)
            return name

        def require_materials(*, assume_no_table: bool) -> None:
            if not can_afford_gear(state, target, assume_no_table=assume_no_table):
                if assume_no_table and can_afford_gear(state, target, assume_no_table=False):
                    raise suspend_gear_table(state, st, target)
                raise Replan(f"合成 {target} 木板不足：同种材料无法完成目标配方，需补充原木")

        def cooled_tables(now: dict) -> dict[_TableCell, float]:
            if not _is_valid_pos3(now.get("pos")):
                return {}
            return _craft_tables_at(state, table_world, block_cell(now["pos"]))

        def skip_cooled_table(pos: list) -> bool:
            if tuple(pos) in cooled_tables(st):
                card_hit("C-189", "选台跳过当前站位尚未解禁的工作台")
                return True
            return False

        def prepare_table() -> Iterator[dict]:
            if state.count("crafting_table") < 1:
                yield from _prepare_recipe_planks(ex, state, 4, "crafting_table", check_safety=check_safety)
                yield from _craft_with_space(ex, state, "crafting_table", check_safety=check_safety)
                state.refresh_inventory(ex.client)

        def can_place_local_table(now: dict) -> bool:
            return local_placement_allowed(now) and can_afford_gear(state, target, assume_no_table=True)

        def placement_site(now: dict) -> _TablePlaceSite:
            return state.world_scope(), now.get("server"), block_cell(now.get("pos") or state.pos)

        def has_recess_pick(now: dict) -> bool:
            held = (state.inventory or {}).get("held", now.get("held"))
            return (bare((held or {}).get("name")) in STONE_OR_BETTER_PICKS
                    or best_pickaxe(state) in STONE_OR_BETTER_PICKS)

        def table_worksite_blocked(message: str) -> EnvBlocked:
            return EnvBlocked(
                message, missing_predicate=CRAFT_TABLE_WORKSITE,
                searched_volume="眼前工作台、相邻脚格与头格、可封闭侧壁",
                wake_on="cell_inventory_or_night_changed",
            )

        def prepare_local_table_spot(
            now: dict, *, excluded: set[_TableCell], preserve_exit: bool, just_surfaced: bool = False,
        ) -> Generator[dict, None, tuple[Optional[list], dict]]:
            site = placement_site(now)
            if just_surfaced and (site[:2] != table_world or not local_placement_allowed(now)
                                  or shelter_at_stance(state, now) is not None):
                raise Replan("就地放台前站位已不安全或会话已切换")
            health, hurt_at = state.hp, state.last_hurt_at
            spot = yield from prepare_crafting_table_spot(
                ex, state, now, clear_cover=False, preserve_route=True, excluded=excluded, preserve_exit=preserve_exit,
            )
            if spot is not None:
                return spot, now
            spot = yield from prepare_crafting_table_spot(
                ex, state, now, clear_cover=True, preserve_route=True, excluded=excluded, preserve_exit=preserve_exit,
            )
            now = state.snapshot()
            if (not local_placement_allowed(now) or placement_site(now) != site
                    or state.hp < health or state.last_hurt_at > hurt_at
                    or (just_surfaced and shelter_at_stance(state, now) is not None)):
                raise Replan("清理放台落点时站位、会话或安全状态变化")
            if spot is not None:
                if just_surfaced:
                    card_hit("C-693", "返表落点没有安全空气格，清理地被后取得放台位")
                else:
                    card_hit("C-313", "没有安全空气格时清理地被，就地放工作台")
            return spot, now

        def place_with_recovery(spot: list, *, local: bool) -> Generator[dict, None, tuple[list, bool]]:
            site = placement_site(state.snapshot())
            health, hurt_at = state.hp, state.last_hurt_at

            def still_safe(now: dict) -> bool:
                return (local_placement_allowed(now) and placement_site(now)[:2] == site[:2]
                        and state.hp >= health and state.last_hurt_at <= hurt_at
                        and shelter_at_stance(state, now) is None)

            for retry in (False, True):
                try:
                    placed = ex.place("crafting_table", pos=spot)
                except Replan as e:
                    code, extra = failure(e)
                    if (code != "place_failed" or "抢占" in str(e) or extra.get("cause")
                            or extra.get("interrupted_by") or extra.get("dimension_changed")):
                        raise
                    yield rec("place", item="crafting_table", pos=spot, error_code=code)
                    now = state.refresh_status(ex.client, max_age_s=0)
                    if not still_safe(now):
                        raise
                    name = _probe_block_name(ex, spot, force=True)
                    if name == "crafting_table" and can_reach_block(
                        ex, now, spot, reach=STATION_EYE_REACH, reject_waterlogged=True,
                    ):
                        card_hit("C-261", "放台失败后无缓存确认工作台已落且可达")
                        record_table(spot)
                        # The block exists, but the failed receipt doesn't establish ownership.
                        return spot, False
                    if name not in AIR or placement_site(now) != site:
                        raise
                    state.invalidate_inventory()
                    state.refresh_inventory(ex.client)
                    if state.count("crafting_table") < 1:
                        raise
                    _TABLE_PLACE_FAILURES.setdefault(state, {})[site, tuple(spot)] = (
                        time.monotonic() + _TABLE_PLACE_FAILURE_TTL_S
                    )
                    if not retry:
                        alternate = yield from prepare_crafting_table_spot(
                            ex, state, now, clear_cover=False, preserve_route=True,
                            excluded=_excluded_table_spots(state, site).union(cooled_tables(now)),
                        )
                        latest = state.snapshot()
                        if not still_safe(latest) or placement_site(latest) != site:
                            raise
                        if alternate is not None and not nav.overlaps_player_aabb(latest["pos"], alternate):
                            card_hit("C-261", "放台拒绝后同脚格只补试一个已核验空气格")
                            spot = alternate
                            continue
                    card_hit("C-261", "无可补试落点或补试也被拒，挂起三阶合成工位")
                    raise table_worksite_blocked(f"当前站位放台被拒，暂无可补试落点：{e}") from e
                if not (placed.get("interrupted_by") or placed.get("dimension_changed")):
                    record_table(spot)
                step = rec("place", placed, item="crafting_table", pos=spot)
                if local:
                    step["reason"] = "craft_gear_local_table"
                yield step
                _check_local_action(placed)
                if placed.get("dimension_changed"):
                    raise Replan("放工作台期间切换了维度")
                return spot, True

        def place_table(
            spot: Optional[list] = None, *, preserve_route: bool = False, surface_cell: _TableCell | None = None,
        ) -> Generator[dict, None, tuple[list, bool]]:
            local = spot is not None
            try:
                if spot is None:
                    now, _ = _refresh_stance(ex, state)
                    just_surfaced = surface_cell is not None and block_cell(now["pos"]) == surface_cell
                    if preserve_route and (_table_world(state, now) != table_world or not local_placement_allowed(now)):
                        raise Replan("就地放台前站位已不安全或会话已切换")
                    if night_starter:
                        _check_night_starter(state, now, clear_dist=clear_dist)
                    excluded = _excluded_table_spots(state, placement_site(now))
                    cooled = cooled_tables(now)
                    excluded.update(cooled)
                    if just_surfaced:
                        spot, _ = yield from prepare_local_table_spot(
                            now, excluded=excluded, preserve_exit=True, just_surfaced=True,
                        )
                    else:
                        mine_worksite = not night_starter and is_underground_in_mine(ex, state)
                        spot = yield from prepare_crafting_table_spot(
                            ex, state, now, clear_cover=not excluded,
                            preserve_route=mine_worksite or preserve_route or bool(excluded),
                            excluded=excluded, preserve_exit=mine_worksite,
                        )
                    if spot is None and night_starter and not excluded:
                        spot = yield from carve_crafting_table_recess(ex, state, now, check_safety=check_local)
                    if spot is None:
                        if cooled:
                            raise CraftTableStanceBlocked(min(cooled.values()))
                        reason = ("当前站位的失败落点仍在冷却，未找到其它安全空位" if excluded
                                  else "当前站位没有可达工作台或可安全放台的空位")
                        raise table_worksite_blocked(reason)
                    if check_safety is not None:
                        check_safety()
                return (yield from place_with_recovery(spot, local=local))
            except Replan as e:
                if failure(e)[0] == "protected_region":
                    _mark_protected(state.pos)
                    memo.mark_protected(state.pos, dimension=dim)
                    raise Replan("当前位置处于出生点保护区，无法放置工作台") from e
                raise

        def craft_at_table(table: list, *, newly_placed: bool) -> Iterator[dict]:
            yield from craft_table_recipe(target, table, avoid_on_timeout=not newly_placed, verify_landing=True)
            pick_ready = local_pick is not None and best_pickaxe(state) is not None
            if not pick_ready:
                complete = yield from finish_gear(table, avoid_on_timeout=not newly_placed)
                if newly_placed and not complete:
                    card_hit("C-372", "保留就地工作台，等开局套装材料补齐")
                    return
            if newly_placed and not night_starter:
                reclaimed = yield from pack_mine_table(ex, state, table)
                if not reclaimed and not pick_ready:
                    reclaimed = yield from reclaim_field_station(
                        ex, state, "crafting_table", table, dimension=dim, newly_placed=True,
                    )
                if reclaimed:
                    _forget_known_table(table)
            if pick_ready:
                if self._stone_plus_prep:
                    card_hit("C-497", "原矿道就地恢复石级镐能力，免返表")
                else:
                    card_hit("C-221", "矿道就地补镐已确认入包，交还目标规划")

        def confirm_table(pos: list, *, names=None) -> bool:
            # Scan results and memo entries can be stale; line of sight does not prove block type.
            if probe_table(pos, force=True, names=names) == "crafting_table":
                return True
            skipped_tables.add(tuple(pos))
            return False

        def table_reachable(pos: list) -> bool:
            return can_reach_block(ex, st, pos, reach=STATION_EYE_REACH, reject_waterlogged=True)

        def watchdog_stopped(err: Replan, code: str, extra: dict) -> bool:
            # Executor normalizes its own watchdog /stop, not an external interruption.
            return (code == "stalled" and str(err) == "stalled_early"
                    and all(extra.get(k) in (None, "stop") for k in ("cause", "interrupted_by")))

        def reuse_local_table(tpos: list, *, verify_landing: bool = False) -> Generator[dict, None, bool]:
            nonlocal st
            require_materials(assume_no_table=False)
            prepared = False
            for step in chain(
                _prepare_gear_sticks(ex, state, s_need, check_safety=check_safety),
                _prepare_recipe_planks(ex, state, p_need, target, check_safety=check_safety),
            ):
                prepared = True
                yield step
            if prepared:
                st, _ = _refresh_stance(ex, state)
                if _table_world(state, st) != table_world or st.get("alive") is False or st.get("ready") is False:
                    raise Replan("备料期间已离开原工作台会话")
                if not confirm_table(tpos) or skip_cooled_table(tpos) or not table_reachable(tpos):
                    return False
            if verify_landing:
                yield from craft_at_table(tpos, newly_placed=False)
            else:
                yield from craft_table_recipe(target, tpos, avoid_on_timeout=True, verify_landing=batch_kit)
            record_table(tpos)
            if not verify_landing:
                if local_pick is not None and best_pickaxe(state) is not None:
                    if self._stone_plus_prep:
                        card_hit("C-497", "原矿道就地恢复石级镐能力，免返表")
                    else:
                        card_hit("C-221", "矿道就地补镐已确认入包，交还目标规划")
                elif batch_kit:
                    yield from finish_gear(tpos, avoid_on_timeout=True)
            return True

        def reachable_local_table(now: dict, *, recovering: bool = False) -> list | None:
            nearby = sorted(
                (dist, pos) for row in valid_tables if tuple(pos := row["pos"]) not in skipped_tables
                and (dist := eye_to_block_dist(now, pos)) <= STATION_EYE_REACH
            )
            if not nearby:
                return None
            cooled = cooled_tables(now)
            names = section_names(ex.client, (block_cell(pos) for _, pos in nearby), dimension=dim, force=True,
                                  reason="工作台就地复用候选")
            for _, pos in nearby:
                if tuple(pos) in cooled:
                    card_hit("C-189", "选台跳过当前站位尚未解禁的工作台")
                    continue
                if recovering and memo.is_blocked(pos, dimension=dim, category="station"):
                    continue
                if (confirm_table(pos, names=names)
                        and can_reach_block(ex, now, pos, reach=STATION_EYE_REACH, reject_waterlogged=True)):
                    return pos
            return None

        # 先复用眼前的台，不让同一批候选里的高处旧台触发返表。
        # 涉水时即使眼距够也不备料，交给下面的接近路径先尝试登岸。
        if not nav._wet(st) and (tpos := reachable_local_table(st)) is not None:
            if (yield from reuse_local_table(tpos)):
                return

        def on_local_level(pos: list) -> bool:
            cur = st.get("pos") or state.pos
            return (abs(pos[1] - cur[1]) <= _TABLE_APPROACH_MAX_HEIGHT
                    and eye_to_block_dist(st, pos) <= 16.0)

        def safe_after_approach(now: dict, health: float, hurt_at: float, *, require_ground: bool = True) -> bool:
            return (_table_world(state, now) == table_world and local_placement_allowed(now, require_ground=require_ground)
                    and state.hp >= health and state.last_hurt_at <= hurt_at
                    and shelter_at_stance(state, now) is None)

        if not night_starter and local_placement_allowed(st):
            for tb in valid_tables:
                tpos = tb["pos"]
                if (tuple(tpos) in skipped_tables or not on_local_level(tpos)
                        or tpos[1] > st["pos"][1] + 2.0 or skip_cooled_table(tpos)):
                    continue
                if not (has_return_mine_trail(state, st["pos"]) or is_underground_in_mine(ex, state)):
                    break
                if not confirm_table(tpos):
                    continue
                watchdog = False
                if not table_reachable(tpos):
                    health, hurt_at = state.hp, state.last_hurt_at
                    card_hit("C-183", "井下真台不能原地交互，在放台或返表之前短距接近")
                    try:
                        moved = _bounded_move_to(ex, tpos)
                    except Replan as e:
                        code, extra = failure(e)
                        watchdog = watchdog_stopped(e, code, extra)
                        if (extra.get("dimension_changed")
                                or (not watchdog and (extra.get("cause") or extra.get("interrupted_by")))):
                            raise
                        yield rec("move_to", pos=tpos, error_code=_starter_move_failure(ex, e))
                    else:
                        yield rec("move_to", moved, pos=tpos)
                        _check_local_action(moved)
                        if moved.get("dimension_changed"):
                            raise Replan("接近工作台期间切换了维度")
                    st, _ = _refresh_stance(ex, state)
                    if st.get("on_ground") is False and safe_after_approach(st, health, hurt_at, require_ground=False):
                        card_hit("C-183", "短距接近后尚未落地，短等干地落脚再核验工作台")
                        st = settle_dry_landing(ex, state)
                    if not safe_after_approach(st, health, hurt_at):
                        raise Replan("接近工作台期间会话或安全状态变化")
                    if not confirm_table(tpos):
                        continue
                if (not skip_cooled_table(tpos) and table_reachable(tpos) and _craft_floor(ex, st["pos"])
                        and (yield from reuse_local_table(tpos, verify_landing=True))):
                    card_hit("C-183", "短程找台后确认井下工作台可交互，复用而不返表或放台")
                    return
                # Bounded attempt failed; do not retry this table or blacklist it globally.
                skipped_tables.add(tuple(tpos))
                if watchdog:
                    card_hit("C-183", "短距接近被看门狗早停，本轮跳过该台并继续选台或兜底")

        if skipped_tables:
            valid_tables = [tb for tb in valid_tables if tuple(tb["pos"]) not in skipped_tables]

        def try_place_local_table(
            *, recovery: str = "", surface_cell: _TableCell | None = None,
        ) -> Generator[dict, None, bool]:
            nonlocal st
            if not night_starter:
                st = settle_local_table_stance(st)
            if not can_place_local_table(st):
                return False
            scope, server, site = placement_site(st)
            mine_worksite = not night_starter and is_underground_in_mine(ex, state)
            just_surfaced = surface_cell is not None and site == surface_cell
            preserve_exit = mine_worksite or just_surfaced
            health, hurt_at = state.hp, state.last_hurt_at
            excluded = _excluded_table_spots(state, (scope, server, site))
            excluded.update(cooled_tables(st))
            spot, st = yield from prepare_local_table_spot(
                st, excluded=excluded, preserve_exit=preserve_exit, just_surfaced=just_surfaced,
            )
            try_recess = spot is None and mine_worksite and has_recess_pick(st)
            if spot is not None or try_recess:
                yield from _prepare_gear_sticks(ex, state, s_need, check_safety=check_safety)
                yield from prepare_table()
                yield from _prepare_recipe_planks(ex, state, p_need, target, check_safety=check_safety)
                if night_starter:
                    st, cur = _refresh_night_starter_stance(
                        ex, state, origin, radius=1.0, min_health=hp, clear_dist=clear_dist,
                    )
                else:
                    st, cur = _refresh_stance(ex, state)
                if (state.world_scope() != scope or _dim_of(st) != dim or st.get("server") != server
                        or st.get("alive") is False or st.get("ready") is False):
                    raise Replan("备料期间已离开原放台会话")
                if shelter_at_stance(state, st) is not None:
                    raise Replan("备料期间已进入避难所，重新核实室内工作台")
                if (block_cell(cur) == site and local_placement_allowed(st) and state.count("crafting_table")
                        and can_afford_gear(state, target, assume_no_table=False)):
                    if try_recess and has_recess_pick(st):
                        def check_recess_safety() -> None:
                            now, _ = _refresh_stance(ex, state)
                            if (_table_world(state, now) != (scope, server) or not local_placement_allowed(now)
                                    or state.hp < health or state.last_hurt_at > hurt_at
                                    or shelter_at_stance(state, now) is not None):
                                raise Replan("井下开凿工作台凹位期间站位不安全")

                        # Prepare all materials before digging so the recess can be filled immediately.
                        spot = yield from carve_crafting_table_recess(
                            ex, state, st, check_safety=check_recess_safety, preserve_route=True, excluded=excluded,
                        )
                        if spot is not None:
                            card_hit("C-303", "井下无安全空位，改在已确认的侧壁凹位就地放台")
                    elif spot is not None:
                        spot = yield from prepare_crafting_table_spot(
                            ex, state, st, clear_cover=False, preserve_route=True, expected_pos=spot,
                            excluded=excluded, preserve_exit=preserve_exit,
                        )
                    if spot is not None:
                        table, newly_placed = yield from place_table(spot)
                        if recovery:
                            card_hit("C-691", recovery)
                        if skipped_cooled_table:
                            card_hit("C-307", "基础装备跳过超时旧台，改用已安全就地放置的工作台")
                        yield from craft_at_table(table, newly_placed=newly_placed)
                        return True
            return False

        # A verified spot is cheaper than returning to the mine entrance or pathing to remote tables.
        if (yield from try_place_local_table()):
            return

        surface_cell: _TableCell | None = None
        cur_pos_now = st.get("pos") or state.pos
        underground_now = not night_starter and is_underground_in_mine(ex, state)
        recovery_health, recovery_hurt_at = state.hp, state.last_hurt_at
        checked_cell = block_cell(cur_pos_now)

        def open_local_spot(now: dict) -> bool:
            if not can_place_local_table(now):
                return False
            excluded = _excluded_table_spots(state, placement_site(now))
            excluded.update(cooled_tables(now))
            return open_crafting_table_spot(
                ex, state, now, excluded=excluded, preserve_exit=is_underground_in_mine(ex, state),
            ) is not None

        def higher_table_available() -> bool:
            cooled = cooled_tables(st)
            return any(tb["pos"][1] > cur_pos_now[1] + 2.0 and tuple(tb["pos"]) not in skipped_tables
                       and tuple(tb["pos"]) not in cooled and not craft_table_cooling(state, tb["pos"])
                       for tb in valid_tables)

        def safe_recovery_stance(now: dict) -> bool:
            return safe_after_approach(now, recovery_health, recovery_hurt_at)

        def try_recovered_worksite(
            placement_hit: str, *, surface_cell: _TableCell | None = None,
        ) -> Generator[dict, None, bool]:
            nonlocal st
            st = settle_local_table_stance(st)
            if not safe_recovery_stance(st):
                return False
            scan_nearby_tables(5)
            tpos = reachable_local_table(st, recovering=True)
            if tpos is not None and _craft_floor(ex, st["pos"]):
                if (yield from reuse_local_table(tpos, verify_landing=True)):
                    card_hit("C-691", "返程落脚后复用已可达的工作台，不再继续返表找台")
                    return True
            return (yield from try_place_local_table(recovery=placement_hit, surface_cell=surface_cell))

        if underground_now and can_place_local_table(st) and not higher_table_available():
            def short_worksite(now: dict) -> bool:
                return safe_recovery_stance(now) and (
                    reachable_local_table(now, recovering=True) is not None or open_local_spot(now)
                )

            found_worksite = yield from backtrack_mine_treads(ex, state, short_worksite)
            if found_worksite or block_cell(state.pos) != checked_cell:
                st, cur_pos_now = _refresh_stance(ex, state)
                if not safe_recovery_stance(st):
                    raise Replan("矿道短退后无法确认安全作业站位")
                if (yield from try_recovered_worksite("短退到已验证的矿阶空位，就地放台")):
                    return
                checked_cell = block_cell(cur_pos_now)
                underground_now = is_underground_in_mine(ex, state)

        local_level_tables = [tb for tb in valid_tables if on_local_level(tb["pos"])]
        table_names = section_names(
            ex.client, (block_cell(tb["pos"]) for tb in local_level_tables if tb.get("from_memo")),
            dimension=dim, reason="工作台同高度台账核对",
        )
        local_level_tables = [
            tb for tb in local_level_tables if not tb.get("from_memo")
            or _probe_block_name(ex, tb["pos"], dim=dim, names=table_names) == "crafting_table"
        ]
        if (
            not self._stone_plus_prep and not night_starter
            and ((local_pick is not None and underground_now and not local_level_tables)
                 or (higher_table_available()
                     and ((underground_now and not local_level_tables) or has_return_mine_trail(state, cur_pos_now))))
        ):
            if local_pick is None and (
                state.count("crafting_table") or can_afford_gear(state, target, assume_no_table=True)
            ):
                card_hit("C-699", "井下有就地工位材料但无安全工位，挂起而非为高处旧台返表")
                raise table_worksite_blocked("井下有就地放台材料，但当前站位没有安全工位")

            def target_gained() -> bool:
                if self._pickaxe_prep:
                    return state.world_scope() == table_world[0] and best_pickaxe(state) is not None
                return state.count(target) > before_target

            def stop_at_worksite(now: dict) -> bool:
                nonlocal checked_cell
                if not safe_recovery_stance(now):
                    return False
                cell = block_cell(now["pos"])
                if cell == checked_cell:
                    return False
                checked_cell = cell
                if reachable_local_table(now, recovering=True) is not None and _craft_floor(ex, now["pos"]):
                    card_hit("C-691", "矿道上升到可原地复用的旧台，停止继续返表")
                    return True
                # When the climb needs a pick, leave its existing bootstrapping path intact.
                if (not craft_pick or best_pickaxe(state) is not None) and open_local_spot(now):
                    card_hit("C-691", "矿道上升到安全放台空位，停止继续返表")
                    return True
                return False

            surfaced = yield from return_to_surface_from_mine(
                ex, state, stop_after_pick=target_gained if craft_pick else None,
                stop_at_stance=stop_at_worksite,
            )
            state.refresh_inventory(ex.client)
            if target_gained():
                if self._pickaxe_prep:
                    card_hit("C-221", "返表补到任意镐，取消该前置剩余返表动作")
                card_hit("C-283", "返表后确认目标已入包，结束 craft_gear 不再找台")
                return
            st, cur_pos_now = _refresh_stance(ex, state)
            if (_table_world(state, st) != table_world or state.hp < recovery_health
                    or state.last_hurt_at > recovery_hurt_at or st.get("alive") is False or st.get("ready") is False):
                raise Replan("矿道返程后会话或安全状态变化")
            if surfaced:
                surface_cell = block_cell(cur_pos_now)
            if (yield from try_recovered_worksite("返程落脚后优先在安全空位放随身工作台", surface_cell=surface_cell)):
                return
            if surfaced:
                scan_tables()
                card_hit("C-693", "返表后从新站位重扫并重排工作台候选")
            else:
                valid_tables = sorted(
                    (tb for tb in valid_tables if tuple(tb["pos"]) not in skipped_tables),
                    key=lambda tb: eye_to_block_dist(st, tb["pos"]),
                )

        if local_pick is not None and (self._stone_plus_prep or night_starter or is_underground_in_mine(ex, state)):
            # Do not start another remote workbench approach on the same failed site.
            raise table_worksite_blocked("井下未找到安全可用的补镐工位")

        active_table_pos = None
        stalled_approaches = 0
        legacy_stalls = True
        place_after_cutoff = False
        table_names = None
        table_waterline = None
        for tb in valid_tables:
            tpos, from_memo = tb["pos"], bool(tb.get("from_memo"))
            if skip_cooled_table(tpos):
                continue
            if abs(tpos[1] - st["pos"][1]) > _TABLE_APPROACH_MAX_HEIGHT and can_place_local_table(st):
                place_after_cutoff = True
                if from_memo:
                    card_hit("C-313", "旧工作台高差过大，停止寻台并改为就地放台")
                else:
                    card_hit("C-373", "扫描到的工作台高差过大，停止寻台并改为就地放台")
                break
            if from_memo and eye_to_block_dist(st, tpos) <= 36.0:
                if table_names is None:
                    table_names = section_names(
                        ex.client, (block_cell(row["pos"]) for row in valid_tables if row.get("from_memo")
                                    and eye_to_block_dist(st, row["pos"]) <= 36.0),
                        dimension=dim, reason="工作台接近路线台账核对",
                    )
                probed = probe_table(tpos, names=table_names)
                if probed is not None and probed != "crafting_table":
                    continue
                if probed is None and eye_to_block_dist(st, tpos) <= STATION_EYE_REACH:
                    continue
            if nav._wet(st) or not can_reach_block(ex, st, tpos, reach=STATION_EYE_REACH):
                if night_starter:
                    continue
                table_names = None
                try:
                    direct_retry = _near_segment_retry(st, st["pos"], tpos)
                    if direct_retry:
                        if table_waterline is None:
                            table_waterline = Waterline(ex, state, dim, radius=math.ceil(DIRECT_SEGMENT_RETRY_RANGE) + 1)
                        direct_retry = table_waterline.toward(st["pos"], tpos) is None
                    moved = yield from move_or_fallback(
                        ex, state, tpos, purpose=self.name, rng=2, timeout=30.0,
                        reached=lambda st: can_reach_block(ex, st, tpos, reach=STATION_EYE_REACH),
                        allow_direct_after_segments=direct_retry,
                        on_near_retry=lambda: card_hit("C-905", "CraftGear 现有工作台改走干地近距有界直达"),
                    )
                    if not moved["ok"]:
                        raise moved["error"]
                except GeneratorExit:
                    # Abort can close the flow immediately after its failed movement receipt.
                    last = self.last or {}
                    code = last.get("error_code")
                    if last.get("op") == "move_to" and code in _STARTER_MOVE_FAILURES:
                        _forget_known_table(tpos)
                        memo.mark_unreachable(
                            tpos, dimension=dim, category="station", error_code=code, reason=code,
                            block="crafting_table",
                        )
                    raise
                except Replan as e:
                    code, extra = failure(e)
                    watchdog = watchdog_stopped(e, code, extra)
                    if ((code not in NAV_FAIL_CODES and code not in _TABLE_APPROACH_STALL_CODES) or "抢占" in str(e)
                            or extra.get("dimension_changed")
                            or (not watchdog and (extra.get("cause") or extra.get("interrupted_by")))):
                        raise
                    st, _ = _refresh_stance(ex, state)
                    if _table_world(state, st) != table_world:
                        raise Replan("接近工作台期间离开了原会话") from e
                    if nav._wet(st):
                        break  # 登岸未成不是某张台的路线故障；换台会重复同一次登岸。
                    if watchdog:
                        approach_stalled = True
                        card_hit("C-358", "寻台被移动看门狗早停，暂避失败台位并继续找安全工位")
                    if code == "unreachable_recent":
                        approach_stalled = True
                        card_hit("C-404", "工作台路线在冷却，跳过旧台并继续找备选工位")
                    _forget_known_table(tpos)
                    memo.mark_unreachable(
                        tpos, dimension=dim, category="station", error_code=code, reason=code, block="crafting_table",
                    )
                    # unreachable 包括高差预判拦截；已有路线冷却不算一次新失败。
                    if code not in _TABLE_APPROACH_STALL_CODES and code != "unreachable":
                        continue
                    stalled_approaches += 1
                    legacy_stalls = legacy_stalls and from_memo and code != "unreachable"
                    if stalled_approaches < 2:
                        continue
                    place_after_cutoff = can_place_local_table(st)
                    if legacy_stalls and place_after_cutoff:
                        card_hit("C-313", "旧工作台连续两次寻路失败，停止寻台并改为就地放台")
                    else:
                        card_hit("C-373", "连续两次寻台失败，停止接近剩余工作台")
                    break
                stalled_approaches = 0
                legacy_stalls = True
                _check_local_action(moved)
                if moved.get("dimension_changed"):
                    raise Replan("接近工作台期间切换了维度")
                st, _ = _refresh_stance(ex, state)
                if _table_world(state, st) != table_world:
                    raise Replan("接近工作台期间离开了原会话")
                if skip_cooled_table(tpos):
                    continue
                if from_memo and probe_table(tpos) != "crafting_table":
                    _forget_known_table(tpos)
                    continue
                if not can_reach_block(ex, st, tpos, reach=STATION_EYE_REACH):
                    _forget_known_table(tpos)
                    memo.mark_unreachable(tpos, dimension=dim, category="station", error_code="unreachable", block="crafting_table")
                    continue
            active_table_pos = tpos
            break

        if nav._wet(st):
            card_hit("C-373", "未取得干燥合成站位，挂起工作台工位")
            raise CraftTableStanceBlocked(
                time.monotonic() + _TABLE_CRAFT_FAILURE_TTL_S, message="当前站位涉水，等待登岸后再合成",
            )
        if stalled_approaches >= 2 and not place_after_cutoff:
            raise CraftTableStanceBlocked(
                time.monotonic() + _TABLE_CRAFT_FAILURE_TTL_S, message="连续两次寻台失败且无法就地放台",
            )
        if active_table_pos is None and not place_after_cutoff and (cooled := cooled_tables(st)):
            # No alternative table was found; respect the worksite backoff.
            card_hit("C-189", "失败站位无其它工位可用，等待站位变化或退避到期")
            raise CraftTableStanceBlocked(min(cooled.values()))
        if active_table_pos is None and approach_stalled:
            st = settle_local_table_stance(st)
            if not can_place_local_table(st):
                card_hit("C-404", "受阻台位没有备选且无法就地放台，挂起合成工位")
                raise CraftTableStanceBlocked(time.monotonic() + _TABLE_CRAFT_FAILURE_TTL_S)
        require_materials(assume_no_table=active_table_pos is None)

        yield from _prepare_gear_sticks(ex, state, s_need, check_safety=check_safety)

        reusing_table = active_table_pos is not None
        newly_placed_table = False
        if not reusing_table:
            yield from prepare_table()
            active_table_pos, newly_placed_table = yield from place_table(
                preserve_route=place_after_cutoff or approach_stalled, surface_cell=surface_cell,
            )
        yield from _prepare_recipe_planks(ex, state, p_need, target, check_safety=check_safety)
        yield from craft_at_table(active_table_pos, newly_placed=newly_placed_table)
        if reusing_table:
            record_table(active_table_pos)

    def verify_done(self, state: "State", before_counts: dict[str, int]) -> str:
        if self._mine_exit_recovery:
            return ""  # Recovery can finish via a verified exit or directed progress, not just crafting.
        if self._stone_plus_prep:
            return "" if best_pickaxe(state) in STONE_OR_BETTER_PICKS else "井下补镐未确认持有石镐或更好的镐"
        if self._pickaxe_prep:
            return "任意镐前置结束但背包未确认持有镐" if best_pickaxe(state) is None else ""
        target = str(self.args["item"])
        return f"craft_gear({target}) 结束但背包数量未增加" if state.count(target) <= before_counts.get(target, 0) else ""


class NightStarterStoneBlocked(EnvBlocked):
    def __init__(self) -> None:
        super().__init__(
            "夜间开局站位未观察到可安全触及的石头",
            missing_predicate="reachable_night_starter_stone",
            searched_volume="半径 5 格内最多 16 个暴露石块及站位视线",
            wake_on="cell_inventory_or_night_changed",
        )


class StoneSiteBlocked(EnvBlocked):
    """采石路线耗尽；仅在现场确认悬空时记录可尝试脱困的站位。"""

    def __init__(self, *, stair_steps: int, approach_moves: int, canopy_cell: tuple[int, int, int] | None):
        super().__init__(
            "附近未找到可安全挖掘的石头或非悬空表土",
            missing_predicate="safe_stone_or_supported_surface",
            searched_volume=f"半径 24 内裸露石头；尝试安全阶梯 {stair_steps} 级、浅层接近 {approach_moves} 次",
            wake_on="chunk_moved",
        )
        self.canopy_cell = canopy_cell

    def is_canopy_at(self, pos: object) -> bool:
        return self.canopy_cell is not None and _is_valid_pos3(pos) and block_cell(pos) == self.canopy_cell


def _stone_stair_cell(pos) -> tuple[int, int, int]:
    # 泥巴、灵魂沙等 7/8 高碰撞盒仍占脚下整格。
    return math.floor(pos[0]), math.floor(pos[1] + 0.15), math.floor(pos[2])


def _is_unsupported_stone_stance(ex: "Executor", cur: list[float], vc, dim: str) -> bool:
    if bare(dim) != "overworld":
        return False
    x, z = math.floor(cur[0]), math.floor(cur[2])
    under_y = math.floor(cur[1] - 0.01)
    names = section_names(ex.client, ((x, under_y - depth, z) for depth in range(4)),
                          dimension=dim, force=True, reason="采石挂起前核对脚下树冠与悬空")
    canopy = False
    for depth in range(4):
        name = _probe_block_name(ex, [x, under_y - depth, z], vc=vc, dim=dim, force=True, names=names)
        leaves = bool(name and name.endswith("_leaves"))
        if depth == 0 and (leaves or name == "mangrove_roots"):
            canopy = True
        elif canopy:
            if leaves or is_clear_space(name) or name in WATER_BLOCKS:
                card_hit("C-393", "叶面或红树根下四格内有断层，按树冠悬空处理")
                return True
        elif not leaves and not is_clear_space(name):
            return False
    return not canopy


_STONE_BONUS_PICKUPS = ("cobblestone", "raw_iron", "coal", "raw_copper", "cobbled_deepslate")


def _stone_cut_drop(name: str) -> str:
    return _STONE_DROPS.get(name) or _ORE_PRODUCTS.get(name.removeprefix("deepslate_"), name)


def _ensure_stone_space(
    ex: "Executor", state: "State", items: tuple[str, ...] = ("cobblestone",), *, phase: str = "采石前",
) -> Generator[dict, None, bool]:
    if state.inventory_dirty:
        state.refresh_inventory(ex.client)
    if not full_without_pickup_stack(state, items):
        return False
    card_hit("C-936", f"{phase}背包已满且掉落不能合并，尝试就地腾槽")
    try:
        yield from drop_junk_in_place(ex, state, target_slots=1, protected=("cobblestone", "cobbled_deepslate"))
    except DropUnconfirmed:
        # /inventory 已复读；未腾出空间时按背包变化挂起，不继续挖。
        pass
    if full_without_pickup_stack(state, items):
        raise EnvBlocked(
            "背包已满，无法为圆石或伴生矿腾出空槽",
            missing_predicate="stone_pickup_space", searched_volume="同类掉落堆叠与就地清包白名单",
            wake_on="inventory_changed",
        )
    return True


@register
class MineStone(Skill):
    name = "mine_stone"
    verified = "live"
    description = "装备镐安全挖掘石头收集圆石（自动剥离表土并严禁挖脚下）"
    params = {
        "count": Param(int, "期望采集圆石数（含升镐消耗）", default=8, min=1, max=32),
        "night_start": Param(bool, "夜间木镐开局仅就地采石", default=False),
        "night_fallback": Param(bool, "无床夜间普通补库存采石", default=False),
    }
    goal = "acq:cobblestone"
    cooldown_s = 20.0
    _upgrade_spent = 0
    opening_kit: bool = False

    _APPROACH_TIMEOUT_S = _STARTER_HOP_S
    _STAIR_TIMEOUT_S = 8.0
    _SURFACE_FAIL_LIMIT = 2
    _STONE_COOLDOWN_S = 180.0
    _STAIR_STEP_LIMIT = 10
    _STAIR_FLUIDS = WATER_BLOCKS | {"kelp", "kelp_plant", "seagrass", "tall_seagrass", "lava", "flowing_lava"}
    _DRY_DIGDOWN_GROUND = ("grass_block", "dirt", "mud", "coarse_dirt", "sandstone", "terracotta", "clay", "stone")
    _FALLING_BLOCKS = frozenset({"sand", "red_sand", "gravel"})
    _ORDINARY_ROCK = frozenset((*STONE_Targets, "andesite", "diorite", "granite", "tuff"))
    _CHEAP_PICKS = ("copper_pickaxe", "stone_pickaxe")

    def _collected(self, state: "State", start: int) -> int:
        return total_cobble(state) - start + self._upgrade_spent

    def _maybe_upgrade_pick(
        self, ex: "Executor", state: "State", remaining: int, *,
        check_safety: Callable[[], None] | None = None,
    ) -> Iterator[dict]:
        if (self._upgrade_spent or (not self.opening_kit and remaining <= 2)
                or best_pickaxe(state) not in ("wooden_pickaxe", None)
                or not can_afford_gear(state, "stone_pickaxe", assume_no_table=False)):
            return
        st, cur = _refresh_stance(ex, state)
        stance = (_dim_of(st), *map(math.floor, cur))
        if stance in self._upgrade_attempted:
            return
        self._upgrade_attempted.add(stance)
        before = total_cobble(state)
        if (yield from _craft_field_gear_here(
            ex, state, "stone_pickaxe", make_table=True, check_safety=check_safety,
            opening_kit=self.opening_kit,
        )):
            self._upgrade_spent = max(0, before - total_cobble(state))
            if remaining > 0:
                yield from self._prepare_pickaxe(ex, state)

    @classmethod
    def blocked(cls, state: "State") -> str:
        if not (pick := best_pickaxe(state)):
            return "背包没有镐"
        if stone_budget_limited(state, total_cobble(state)):
            shelter = shelter_at_stance(state, state.snapshot())
            if shelter is not None and shelter.get("covered_ore_pick") == pick:
                return ""  # mine_in_shelter 已切到只采可达矿石。
            card_hit("C-328", "圆石库存已足且铁级镐不足，跳过采石派发")
            return "圆石库存已足，暂缓采石以节省铁级镐"
        return ""

    @staticmethod
    def _require_pickaxe(state: "State") -> str:
        pick = best_pickaxe(state)
        if not pick:
            raise Replan("背包已无镐，停止采石并重新准备工具")
        return pick

    def _prepare_pickaxe(
        self, ex: "Executor", state: "State", *, ordinary: bool = False, reserve: int = 0, keep_held: bool = False,
    ) -> Iterator[dict]:
        # equip/dig 会使背包失效；不能凭旧 status.held 或技能启动时的工具继续挖石。
        inv = state.refresh_inventory(ex.client)
        held = inv.get("held", state.st.get("held")) or {}
        held_name = bare(held.get("name"))
        if keep_held and held_name in self._CHEAP_PICKS and state.count(held_name):
            return
        pick = self._require_pickaxe(state)
        best = pick
        if ordinary:
            cheap = None
            for entry in chain((held,), inv.get("items") or ()):
                if not isinstance(entry, Mapping):
                    continue
                name = bare(entry.get("name"))
                if name not in self._CHEAP_PICKS:
                    continue
                dur = entry.get("durability")
                if not (isinstance(dur, (list, tuple)) and dur and type(dur[0]) is int and dur[0] > reserve):
                    continue
                cheap = name
                if name == held_name or name == self._CHEAP_PICKS[0]:
                    break
            if cheap is not None:
                pick = cheap
        yield from self._equip_mining_pick(ex, state, inv, pick)
        if pick != best:
            card_hit("C-204", "普通岩石选用有余量的石镐或铜镐而非默认镐")

    def _equip_mining_pick(self, ex: "Executor", state: "State", inv: dict, pick: str) -> Iterator[dict]:
        held = inv.get("held", state.st.get("held")) or {}
        if bare(held.get("name")) != pick:
            yield rec("equip", ex.equip(pick, "hand"), item=pick)
            inv = state.refresh_inventory(ex.client)
            self._require_pickaxe(state)
            if not state.count(pick) or ("held" in inv and bare((inv.get("held") or {}).get("name")) != pick):
                raise Replan("装备镐后手持未确认，停止采石并重新观察工具")

    def _prepare_stair_pickaxe(
        self, ex: "Executor", state: "State", name: str, pos, *, reserve: int = 0,
    ) -> Generator[dict, None, bool]:
        ore_picks = required_picks_for_ore(name)
        if ore_picks:
            state.refresh_inventory(ex.client)
            pick = pickaxe_for_ore(state, name)
            if pick is None:
                record_ore_observations(state, ({"name": name, "pos": pos},))
                card_hit("C-204", "缺少合规镐，保留实测矿块并跳过开挖")
                return False
            yield from prepare_mining_pick(ex, state, allowed=frozenset((pick,)))
        elif name in PEEL_SURFACE:
            if name in _MUD_PEEL:
                card_hit("C-393", "阶梯剥离泥土覆盖层，不切换到镐")
        elif (
            name not in ("sand", "red_sand", "gravel", "snow", "snow_layer", "snow_block", "powder_snow", "leaves")
            and not name.endswith("_leaves")
        ):
            yield from self._prepare_pickaxe(ex, state, ordinary=name in self._ORDINARY_ROCK, reserve=reserve)
        if name in STONE_Targets or ore_picks:
            yield from _ensure_stone_space(ex, state, (_stone_cut_drop(name),), phase="开阶或洞内挖掘前")
        return True

    def _check_dig_tool(self, state: "State", result: dict) -> None:
        if result.get("warning"):
            raise Replan(f"挖掘工具告警，停止采石：{result['warning']}")
        self._require_pickaxe(state)

    @staticmethod
    def _supports_station(ex, pos, vc, dim, *, names=None, force=False) -> bool:
        x, y, z = block_cell(pos)
        if is_station_block(_probe_block_name(ex, [x, y + 1, z], vc=vc, dim=dim, names=names, force=force)):
            card_hit("C-507", "跳过营地设施正下方的采石候选")
            return True
        return False

    @staticmethod
    def _lava_cells(pos):
        x, y, z = map(int, pos)
        return ((x + 1, y, z), (x - 1, y, z), (x, y, z + 1), (x, y, z - 1), (x, y + 1, z), (x, y - 1, z))

    @classmethod
    def _touches_lava(cls, ex: "Executor", pos, vc=None, dim: str = "overworld", *, names=None, force=False) -> bool:
        """检查目标方块六邻面是否紧邻岩浆，严禁挖破岩浆池引火烧身。"""
        neighbors = cls._lava_cells(pos)
        if names is None:
            names = section_names(ex.client, neighbors, dimension=dim, force=force, reason="采石核对作业面邻接熔岩")
        for nb in neighbors:
            name = bare(_scan_block(ex, vc, nb, dim, names, opaque=True, force=force).get("name"))
            if name in ("lava", "flowing_lava"):
                return True
        return False

    @staticmethod
    def _stair_cells(x, y, z, prev_cell=None):
        cells = [(x, y - 1, z), (x, y + 3, z), *((x, y + dy, z) for dy in (0, 1, 2))]
        for dx, dz in CARDINALS:
            nx, nz = x + dx, z + dz
            if prev_cell is None or (nx, nz) != (prev_cell[0], prev_cell[2]):
                cells.extend((nx, y + dy, nz) for dy in (0, 1, 2))
        return cells

    @classmethod
    def _safe_stair_column(cls, ex, x, y, z, vc, dim, *, prev_cell=None, force=False, protected_fn=None) -> bool:
        return cls._read_safe_stair_column(
            ex, x, y, z, vc, dim, prev_cell=prev_cell, force=force, protected_fn=protected_fn,
        ) is not None

    @classmethod
    def _read_safe_stair_column(cls, ex, x, y, z, vc, dim, *, prev_cell=None, force=False, names=None,
                                protected_fn=None):
        if protected_fn is not None and any(protected_fn((x, y + dy, z)) for dy in (0, 1, 2)):
            return None
        cells = cls._stair_cells(x, y, z, prev_cell)
        floor_pos, roof_pos = cells[:2]
        blocks = terrain_blocks(
            ex.client, cells, cache=vc, dimension=dim, names=names, force=force, opaque=False,
            need_props=True, require_snapshot=True, reason="采石阶梯列干地与含水方块",
        )
        floor = blocks.get(floor_pos, {})
        if not is_safe_solid_floor(floor) or bare(floor.get("name")).endswith(("_leaves", "_log", "_wood")):
            return None
        # 挖开三格净空后，不能让顶板流体或落沙/砾石灌入。
        roof = bare(blocks.get(roof_pos, {}).get("name"))
        if not roof or roof in cls._STAIR_FLUIDS or roof in cls._FALLING_BLOCKS:
            return None
        if any(is_station_block(blocks.get((x, y + dy, z), {}).get("name")) for dy in range(4)):
            card_hit("C-507", "采石阶梯避开营地设施及其支撑列")
            return None
        if prev_cell is not None and vc is not None and any(
            vc.is_unreachable("mine_stone", (x, y + dy, z), dimension=dim, stance_cell=prev_cell)
            for dy in range(3)
        ):
            return None
        if any(matches_fluid(block, cls._STAIR_FLUIDS) for block in blocks.values()):
            card_hit("C-369", "采石阶梯列内或邻格有流体或含水方块，拒绝下探")
            return None
        return blocks if all(bare(blocks.get(cell, {}).get("name")) not in ("", OCCLUDED, "unknown")
                             for cell in cells) else None

    @staticmethod
    def _stair_column_has_tools(ex, state, x, y, z, dim, blocks) -> bool:
        ores = []
        for clear_y in (y + 2, y + 1, y):
            pos = [x, clear_y, z]
            name = bare(blocks[x, clear_y, z].get("name"))
            if required_picks_for_ore(name):
                ores.append({"name": name, "pos": pos})
        if ores:
            record_ore_observations(state, ores, dimension=dim)
            state.refresh_inventory(ex.client)
            if any(pickaxe_for_ore(state, ore["name"]) is None for ore in ores):
                card_hit("C-198", "预检矿种所需镐级不足，未开挖即换列")
                return False
        return True

    def _stair_start_dirs(self, ex, state, start, vc, dim, memo, stair_columns, *, protected_fn=None):
        ix, fy, iz = start
        if has_terrain_view(ex.client):
            names = section_names(
                ex.client, (cell for dx, dz in CARDINALS
                            for cell in self._stair_cells(ix + dx, fy - 1, iz + dz, start)),
                dimension=dim, reason="采石四向开阶候选地形与矿种",
            )
        else:
            names = _prefetch_blocks(
                ex, vc, [(ix + dx, fy + k, iz + dz) for dx, dz in CARDINALS for k in (-2, 0, 2)],
                dim, reason="采石四向开阶候选地形与矿种",
            )
        for dx, dz in CARDINALS:
            sx, sz = ix + dx, iz + dz
            cell = (sx, fy - 1, sz)
            if ((sx, sz) in stair_columns
                    or self._stone_cell_protected(state, cell, "开阶选向跳过活跃熔炉租约列", stair=True)
                    or (vc and vc.is_unreachable(_STONE_STAND_CACHE, cell, dimension=dim))
                    or memo.is_blocked(cell, dimension=dim, unreachable_cooldown_s=0)):
                continue
            blocks = self._read_safe_stair_column(
                ex, sx, fy - 1, sz, vc, dim, prev_cell=start, names=names, protected_fn=protected_fn,
            )
            if blocks is not None and self._stair_column_has_tools(ex, state, sx, fy - 1, sz, dim, blocks):
                yield dx, dz

    def _dry_digdown_landing(self, ex, site, vc, dim, *, force=False) -> bool:
        x, y, z = site
        floor, head = (x, y - 1, z), (x, y + 1, z)
        blocks = terrain_blocks(
            ex.client, [floor, site, head], cache=vc, dimension=dim, force=force, opaque=False,
            need_props=True, require_snapshot=True, reason="采石干地起阶点承重、净空与流体",
        )
        return (
            bare(blocks[floor].get("name")) in self._DRY_DIGDOWN_GROUND
            and is_clear_space(blocks[site]) and is_clear_space(blocks[head])
            and not any(matches_fluid(block, self._STAIR_FLUIDS) for block in blocks.values())
        )

    def _find_dry_digdown_site(self, ex, state, cur, vc, dim, memo, stair_columns, tried, *, radius=14):
        """Rank observed solid terrain by height, then distance; reject wet or unworkable starts."""
        found = ex.client.find_blocks(types=list(self._DRY_DIGDOWN_GROUND), radius=radius, limit=128)
        current = _stone_stair_cell(cur)
        ranked = []
        for row in found.get("blocks") or ():
            if not _is_valid_pos3(pos := row.get("pos")) or pos[1] < 63:
                continue
            x, y, z = block_cell(pos)
            site = (x, y + 1, z)
            if (site == current or site in tried or (x, z) in stair_columns
                    or self._stone_cell_protected(state, site, "寻干地跳过活跃熔炉租约落点")
                    or (vc and vc.is_unreachable(_STONE_STAND_CACHE, site, dimension=dim))
                    or memo.is_blocked(site, dimension=dim, unreachable_cooldown_s=0)):
                continue
            ranked.append((-y, math.hypot(x + 0.5 - cur[0], z + 0.5 - cur[2]), site))
        for _, _, site in sorted(ranked):
            if (self._dry_digdown_landing(ex, site, vc, dim)
                    and next(self._stair_start_dirs(ex, state, site, vc, dim, memo, stair_columns), None) is not None):
                return site
        return None

    def _dig_stair_block(self, ex, state, pos, name, vc, dim, *, check_stair) -> Generator[dict, None, dict | None]:
        def prepare():
            if not (yield from self._prepare_stair_pickaxe(ex, state, name, pos)):
                raise MiningToolUnavailable("采石开阶缺少合规镐")
            st = state.refresh_status(ex.client, max_age_s=0)
            for _ in range(4):
                if (st.get("on_ground") is not False or not st.get("alive", True)
                        or st.get("in_water") or st.get("submerged") or st.get("in_lava")):
                    break
                time.sleep(0.05)
                st = state.refresh_status(ex.client, max_age_s=0)
            check_stair(st)
            if has_active_furnace_lease(state, pos):
                card_hit("C-494", "开阶发刀或补挖前发现活跃熔炉租约，放弃该列")
                raise MineStepUnsafe("cut", "阶梯挖掘格已有活跃熔炉租约")
            if _is_under_feet(st.get("pos") or state.pos, pos):
                raise MineStepUnsafe("cut", "拒绝挖阶梯脚下方块")
            # 装备或恢复移动期间方块可能变化，不能按旧方块的镐级发刀。
            try:
                blk = _get_block(ex, vc, pos, dim, force=True)
            except ApiError as err:
                if err.code not in ("not_loaded", "not_ready"):
                    raise
                blk = {}
            check_stair(st, observed_block=blk)
            actual = bare(blk.get("name"))
            if actual != name:
                if required_picks_for_ore(actual):
                    record_ore_observations(state, ({"name": actual, "pos": pos},), dimension=dim)
                raise MineStepUnsafe("cut", "阶梯方块发生变化")

        try:
            yield from prepare()
            with closing(nav.dig_with_recovery(
                ex, state, pos, collect=name not in PEEL_SURFACE, target_name=name, before_retry=prepare,
            )) as digging:
                while True:
                    try:
                        step = next(digging)
                    except StopIteration as done:
                        return done.value
                    yield step
                    # 未确认的挖掘也可能打开水路；在原语补挖或换位前先复核。
                    check_stair(state.refresh_status(ex.client, max_age_s=0), recheck_column=True)
        except MiningToolUnavailable:
            card_hit("C-198", "挖掘或补挖前合规镐已不可用，换列保矿")
            return None
        except MineStepUnsafe:
            return None

    @staticmethod
    def _require_dry_surface_stance(ex: "Executor", state: "State", st: dict, *, settle: bool = True) -> dict:
        if _on_ground(st):
            return st
        if (settle and st.get("on_ground") is not True and st.get("ready") is True and st.get("alive") is True
                and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))):
            scope, epoch = state.world_scope(), ex._preempt_epoch
            hp, hurt_at = state.hp, state.last_hurt_at
            if state.in_safe_mode or (state.safety_intent or {}).get("severity") == "urgent":
                raise Replan("采石等待落地前被安全层抢占")
            landed = settle_local_status(ex, state)
            if (ex._preempt_epoch != epoch or state.in_safe_mode
                    or (state.safety_intent or {}).get("severity") == "urgent"
                    or state.world_scope() != scope or landed.get("server") != st.get("server")
                    or state.hp < hp or state.last_hurt_at > hurt_at):
                raise Replan("采石等待落地时被抢占、受伤或世界状态变化")
            if _on_ground(landed) and landed.get("pos"):
                card_hit("C-523", "采石站位短等后确认干燥落地，继续作业")
                return landed
        card_hit("C-468", "采石站位未干燥落地，挂起并等待干地")
        raise EnvBlocked(
            "采石站位未确认干燥落地，先登岸或落稳再采石",
            missing_predicate="mine_stone_dry_stance", searched_volume="当前角色站位", wake_on="dry_ground",
        )

    @classmethod
    def _refresh_dry_surface_stance(cls, ex: "Executor", state: "State") -> tuple[dict, list[float]]:
        st, cur = _refresh_stance(ex, state)
        # move_to 靠近目标即返回，走下一级时第一帧可能仍在空中。
        if st.get("on_ground") is False:
            scope, server, epoch = state.world_scope(), st.get("server"), ex._preempt_epoch
            hp, hurt_at = state.hp, state.last_hurt_at
            poll_s = 0.1
            deadline = time.monotonic() + 0.6
            while (st.get("ready") is True and st.get("alive") is True
                   and not any(st.get(k) for k in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))):
                if (ex._preempt_epoch != epoch or state.in_safe_mode
                        or (state.safety_intent or {}).get("severity") == "urgent"
                        or state.world_scope() != scope or st.get("server") != server
                        or state.hp < hp or state.last_hurt_at > hurt_at):
                    raise Replan("采石等待落地时被抢占、受伤或世界状态变化")
                if _on_ground(st):
                    card_hit("C-511", "干地短等确认落地，继续采石")
                    return st, cur
                if st.get("on_ground") is not False or time.monotonic() + poll_s >= deadline:
                    break
                time.sleep(poll_s)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    st, cur = _refresh_stance(ex, state, timeout_s=remaining)
                except TimeoutError:
                    break
        # 此路径已有自己的 0.6s 等待预算，不再开启第二轮。
        cls._require_dry_surface_stance(ex, state, st, settle=False)
        return st, cur

    @classmethod
    def _move(cls, ex, pos, *, rng, timeout) -> dict:
        try:
            moved = _bounded_move_to(ex, pos, rng=rng, timeout=timeout)
        except Replan as err:
            return rec("move_to", pos=pos, error_code=_starter_move_failure(ex, err))
        if moved.get("interrupted_by"):
            raise Replan(f"采石移动中断：{moved['interrupted_by']}")
        return rec("move_to", moved, pos=pos)

    @staticmethod
    def _block_stone_cluster(memo, bad_positions, target, dim, code) -> None:
        x, y, z = target
        for dx in range(-3, 4):
            dy_span = 3 - abs(dx)
            for dy in range(-dy_span, dy_span + 1):
                dz_span = dy_span - abs(dy)
                for dz in range(-dz_span, dz_span + 1):
                    cell = (x + dx, y + dy, z + dz)
                    bad_positions.add(cell)
                    if not memo.is_blocked(cell, dimension=dim, category="stone", unreachable_cooldown_s=0):
                        memo.mark_unreachable(cell, dimension=dim, category="stone", error_code=code)

    @staticmethod
    def _stone_cell_protected(state, pos, lease_hit: str, *, stair: bool = False) -> bool:
        memo = memo_for(state)
        dim = state.st.get("dimension") or state.world_scope()[0]
        if memo.is_respawn_bed_cell(pos, dimension=dim) or (stair and any(
            memo.is_respawn_bed_cell((pos[0], pos[1] + dy, pos[2]), dimension=dim) for dy in (1, 2, 3)
        )):
            card_hit("C-800", "采石跳过会挖到任一重生床格的候选")
            return True
        if _is_protected(pos, state=state):
            if has_active_furnace_lease(state, pos):
                card_hit("C-494", lease_hit)
            return True
        if stair:
            x, y, z = pos
            # 脚格已检查；余下三格覆盖净空和紧邻顶板。
            if any(has_active_furnace_lease(state, (x, y + dy, z)) for dy in (1, 2, 3)):
                card_hit("C-494", lease_hit)
                return True
        return False

    def _protects_camp_shell(self, pos, dim) -> bool:
        if dim == "overworld" and self._camp_shell and tuple(pos) in self._camp_shell:
            card_hit("C-472", "采石避开已建成营地的墙顶")
            return True
        return False

    def _stone_available(self, state, pos, memo, bad_positions, vc, dim, cur_cell) -> bool:
        return (
            tuple(pos) not in bad_positions
            and not self._stone_cell_protected(state, pos, "选石跳过活跃熔炉租约方块")
            and not self._protects_camp_shell(pos, dim)
            and not (vc and vc.is_unreachable("mine_stone", pos, dimension=dim, stance_cell=cur_cell))
            and not memo.is_blocked(pos, dimension=dim, category="stone", unreachable_cooldown_s=self._STONE_COOLDOWN_S)
            and not memo.is_blocked(pos, dimension=dim)
        )

    def _surface_candidates(self, ex, state, st, cur, cur_cell, stones, memo, bad_positions, vc, dim, *, local_only):
        ranked = []
        for pos in stones:
            y = pos[1]
            if y < cur[1] - 2.0 or _is_under_feet(cur, pos):
                continue
            dist = eye_to_block_dist(st, pos)
            if local_only and dist > DIG_EYE_REACH:
                continue
            if not (y <= cur[1] + 2.5 or (y <= cur[1] + 4.0 and dist <= 8.0) or dist <= DIG_EYE_REACH):
                continue
            if not self._stone_available(state, pos, memo, bad_positions, vc, dim, cur_cell):
                continue
            if y < cur[1] - 1.5:
                if dist > DIG_EYE_REACH or not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH):
                    continue
                card_hit("C-393", "眼距与视线已确认，纳入脚斜下方的浅石")
            ranked.append((dist, pos))
        ranked.sort(key=lambda item: item[0])
        return [pos for _, pos in ranked]

    def _shallow_stone_approach(self, ex, state, cur, stones, tried, vc, dim):
        shallow = [p for p in stones[:4] if math.floor(cur[1]) - 2 <= p[1] < cur[1] - 1.5]
        names = section_names(
            ex.client, (
                cell for p in shallow for x, y, z in (tuple(map(int, p)),)
                for cell in chain(((x, y, z), (x, y + 1, z)),
                                  (c for dx, dz in CARDINALS for c in self._stair_cells(x + dx, y + 1, z + dz)))
            ),
            dimension=dim, reason="采石浅层接近目标材质与邻列安全",
        )
        for p in shallow:
            if (_probe_block_name(ex, p, vc=vc, dim=dim, names=names) not in STONE_Targets
                    or self._supports_station(ex, p, vc, dim, names=names)):
                continue
            x, y, z = map(int, p)
            sides = sorted(((x + dx, z + dz) for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))),
                           key=lambda q: math.hypot(q[0] + 0.5 - cur[0], q[1] + 0.5 - cur[2]))
            for sx, sz in sides:
                key = (sx, y + 1, sz)
                if (key in tried
                        or self._stone_cell_protected(state, key, "浅层接近跳过活跃熔炉租约站位")
                        or (vc and vc.is_unreachable(_STONE_STAND_CACHE, key, dimension=dim))):
                    continue
                tried.add(key)
                blocks = self._read_safe_stair_column(ex, sx, y + 1, sz, vc, dim, names=names)
                if blocks is not None and all(bare(blocks[sx, y + dy, sz].get("name")) in AIR for dy in (1, 2, 3)):
                    return p, [sx + 0.5, y + 1, sz + 0.5]
        return None

    def _stone_work_face(self, ex, st, cur, target, cands, limit, *, vc, dim):
        """Grow a connected face from observed stone, allowing earlier digs to open the ray."""
        face = [target]
        if limit <= 1 or eye_to_block_dist(st, target) > FAST_DIG_REACH:
            return face
        cleared = {"name": "air"}
        sight_cache = {tuple(target): cleared}
        selected = {tuple(target)}
        rejected = set()
        names = section_names(
            ex.client, (cell for pos in cands if eye_to_block_dist(st, pos) <= FAST_DIG_REACH
                        for cell in chain((block_cell(pos),), _fluid_cells(pos))),
            dimension=dim, reason="采石扩展连通作业面材质及邻域流体",
        )
        while len(face) < limit:
            for pos in cands:
                cell = tuple(pos)
                if cell in selected or cell in rejected or _is_under_feet(cur, pos):
                    continue
                if not any(sum(abs(a - b) for a, b in zip(cell, pt)) == 1 for pt in selected):
                    continue
                if not can_reach_block(ex, st, pos, reach=FAST_DIG_REACH, cache=sight_cache):
                    continue
                if (_probe_block_name(ex, pos, vc=vc, dim=dim, names=names) not in STONE_Targets
                        or self._supports_station(ex, pos, vc, dim, names=names)):
                    rejected.add(cell)
                    continue
                if _touches_fluid(ex, pos, vc=vc, dim=dim, names=names):
                    card_hit("C-484", "采石批量工作面跳过邻域未确认干燥的石块")
                    rejected.add(cell)
                    continue
                face.append(pos)
                selected.add(cell)
                sight_cache[cell] = cleared
                break
            else:
                break
        return face

    def _mine_nearby_at_night(self, ex: "Executor", state: "State", st: dict, origin: list[float]) -> Iterator[dict]:
        _check_night_starter(state, st)
        state.refresh_inventory(ex.client)
        if best_pickaxe(state) != "wooden_pickaxe":
            raise Replan("夜间短程采石仅用于木镐开局")
        candidates = _nearby_starter_blocks(ex, origin, STONE_Targets, radius=5, limit=16)
        dim = _dim_of(st)
        memo = memo_for(state)
        candidates = [
            pos for pos in candidates
            if not memo.is_respawn_bed_cell(pos, dimension=dim) and not self._protects_camp_shell(pos, dim)
        ]
        candidates.sort(key=lambda pos: eye_to_block_dist(st, pos))
        start_cobble, want = total_cobble(state), min(self.args["count"], 16)
        hp = st.get("health", 20)

        def check_safety() -> None:
            _refresh_night_starter_stance(ex, state, origin, radius=1.0, min_health=hp)

        digs = 0
        if candidates:
            yield from self._maybe_upgrade_pick(ex, state, want, check_safety=check_safety)

        while candidates and digs < want:
            yield from self._prepare_pickaxe(ex, state, ordinary=True)
            st, cur = _refresh_night_starter_stance(ex, state, origin, radius=1.0, min_health=hp)
            dim = _dim_of(st)
            names = section_names(
                ex.client, (cell for pos in candidates if eye_to_block_dist(st, pos) <= DIG_EYE_REACH
                            for cell in chain((block_cell(pos),), self._lava_cells(pos))),
                dimension=dim, reason="夜间短程采石材质与邻接熔岩",
            )
            for i, pos in enumerate(candidates):
                if (_is_under_feet(cur, pos) or not can_reach_block(ex, st, pos, reach=DIG_EYE_REACH)
                        or (name := _probe_block_name(ex, pos, dim=dim, names=names)) not in STONE_Targets
                        or self._supports_station(ex, pos, None, dim, names=names)
                        or self._touches_lava(ex, pos, dim=dim, names=names)):
                    continue
                candidates.pop(i)
                break
            else:
                break

            def check_dig_stance(st: dict) -> None:
                _check_night_starter_stance(state, st, origin, radius=1.0, min_health=hp)
                if _is_under_feet(st["pos"], pos) or self._touches_lava(ex, pos):
                    raise Replan("夜间开局采石补挖前目标不再安全")

            if (yield from _ensure_stone_space(ex, state, (_stone_cut_drop(name),), phase="夜间露头采石前")):
                check_dig_stance(state.refresh_status(ex.client, max_age_s=0))
            result = yield from nav.dig_with_recovery(
                ex, state, pos, target_name=name, stop_on=("hurt", "death"), allow_step=False,
                before_retry=lambda: self._prepare_pickaxe(ex, state, ordinary=True),
                check_stance=check_dig_stance,
            )
            _check_local_action(result)
            digs += 1
            state.refresh_inventory(ex.client)
            remaining = want - self._collected(state, start_cobble)
            if not result.get("warning") and (self.opening_kit or (remaining > 0 and candidates)):
                yield from self._maybe_upgrade_pick(ex, state, remaining, check_safety=check_safety)
            if remaining <= 0:
                return
            self._check_dig_tool(state, result)
        if not digs:
            card_hit("C-364", "夜间开局原地无可安全触及石块，挂起该站位采石")
            raise NightStarterStoneBlocked()
        if self._collected(state, start_cobble) <= 0:
            raise Replan("夜间开局已挖石，但未捡到圆石")

    def run(self, ex: "Executor", state: "State") -> Iterator[dict]:
        self._upgrade_spent = 0
        self._upgrade_attempted: set[tuple[str, int, int, int]] = set()
        st, cur = _refresh_stance(ex, state)
        camp = recorded_spawn_shelter(state)
        self._camp_shell = frozenset(spawn_shelter_shell_cells(block_cell(camp["pos"]))) if camp else frozenset()
        self._shelter_mining = shelter_at_stance(state, st) is not None
        if self._shelter_mining:
            yield from mine_in_shelter(
                ex, state, self.args["count"], prepare_pick=self._prepare_stair_pickaxe, check_pick=self._check_dig_tool,
            )
            return
        if self.args["night_start"]:
            yield from self._mine_nearby_at_night(ex, state, st, cur)
            return

        def check_surface_stance(status: dict) -> dict:
            return self._require_dry_surface_stance(ex, state, status)

        check_surface_stance(st)
        trail_scope = state.world_scope()

        state.refresh_inventory(ex.client)
        start_cobble, want, memo, vc = total_cobble(state), int(self.args["count"]), memo_for(state), _voxel_cache(state)
        yield from self._maybe_upgrade_pick(ex, state, want)
        yield from self._prepare_pickaxe(ex, state, keep_held=True)
        bad_positions: set[tuple[int, int, int]] = set()
        last_unconfirmed = None
        stair_origin: Optional[tuple[int, int, int, int, int]] = None
        stair_step, stair_steps_taken, approach_moves = 0, 0, 0
        surface_move_fails = 0
        start_local_stair = False
        stones: list[list] = []
        scan_origin: tuple[str, float, float] | None = None
        stair_columns: set[tuple[int, int]] = set()
        route = ()
        if self.shaft_redirect:
            route = recorded_workings(state, state.pos)
            stair_columns.update((x, z) for x, _, z in route)
            start_local_stair = bool(route)
        tried_approaches: set[tuple[int, int, int]] = set()
        scanned_ores_once = False
        copper_budget = COPPER_DIG_BUDGET
        gravel = GravelSweep()

        def require_dry_stair_stance(status):
            nonlocal stair_origin
            if status.get("in_water") or status.get("submerged") or status.get("in_lava"):
                stair_origin = None
                card_hit("C-369", "采石检测到角色入水或岩浆，停止阶梯作业并交还安全层")
                raise Replan("采石阶梯作业中角色已入水或岩浆，停止下探")

        def protects_camp_shell(pos):
            return self._protects_camp_shell(pos, dim)

        def approach_stone(stone, dest, *, rng):
            nonlocal surface_move_fails, start_local_stair, stair_origin
            stance = check_surface_stance(state.refresh_status(ex.client, max_age_s=0))
            move = self._move(ex, dest, rng=rng, timeout=self._APPROACH_TIMEOUT_S)
            stair_origin = None  # 即使失败也可能有部分位移。
            code = move.get("error_code")
            if code is None:
                surface_move_fails = 0
            else:
                if vc is not None:
                    key = self.name if dest is stone else _STONE_STAND_CACHE
                    vc.mark_unreachable(key, dest, dimension=dim)
            if code is not None and eye_to_block_dist(stance, stone) > DIG_EYE_REACH:
                self._block_stone_cluster(memo, bad_positions, tuple(map(int, stone)), dim, code)
                surface_move_fails += 1
                start_local_stair = surface_move_fails == self._SURFACE_FAIL_LIMIT
            return move

        try:
            from ..skills.mine_shaft import column_touches_natural_cave, plug_cave_breach
        except ImportError:
            column_touches_natural_cave = None
            plug_cave_breach = None

        # 阶梯换向可能单独占一轮，不能截断十级下探。
        for _ in range(want + 2 * self._STAIR_STEP_LIMIT + 6):
            remaining = want - self._collected(state, start_cobble)
            if remaining <= 0:
                return
            yield from self._maybe_upgrade_pick(ex, state, remaining)
            st, cur = self._refresh_dry_surface_stance(ex, state)
            dim = _dim_of(st)
            cur_cell = (math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2]))
            vc and vc.clear_stance_blacklist_if_moved(cur)
            yield from gravel.collect(ex, state, st, excluded=self._camp_shell)
            if not scanned_ores_once:
                scanned_ores_once = True
                if (yield from _ensure_stone_space(ex, state, _STONE_BONUS_PICKUPS, phase="顺采伴生矿前")):
                    st, cur = self._refresh_dry_surface_stance(ex, state)
                    dim = _dim_of(st)
                    cur_cell = block_cell(cur)
                ores_mined = yield from mine_reachable_ores_and_record(
                    ex, state, scan_radius=8, max_mine=3, dimension=dim,
                    excluded=bad_positions, skip_target_ores=False, allow_scan=True,
                    excluded_bonus_ores=COPPER_ORE_FAMILY,
                )
                if ores_mined:
                    st, cur = self._refresh_dry_surface_stance(ex, state)
                    dim = _dim_of(st)
                    cur_cell = (math.floor(cur[0]), math.floor(cur[1]), math.floor(cur[2]))
                    if self._collected(state, start_cobble) >= want:
                        return
                if copper_budget >= 2:
                    yield from _ensure_stone_space(ex, state, _STONE_BONUS_PICKUPS, phase="顺采铜矿前")
                    if full_without_pickup_stack(state, ("raw_copper",)):
                        card_hit("C-936", "其他掉落能合并但粗铜无拾取空间，跳过顺采铜矿")
                    else:
                        copper_attempts = yield from collect_bonus_copper(
                            ex, state, budget=copper_budget, excluded=bad_positions,
                        )
                        if copper_attempts:
                            copper_budget -= copper_attempts
                            st, cur = self._refresh_dry_surface_stance(ex, state)
                            dim = _dim_of(st)
                            cur_cell = block_cell(cur)
            stair_cell = _stone_stair_cell(cur)
            if stair_origin is not None:
                ox, oy, oz, dx, dz = stair_origin
                prev = stair_step - 1
                if stair_cell != (ox + prev * dx, oy - prev, oz + prev * dz):
                    stair_origin = None

            local_only = surface_move_fails >= self._SURFACE_FAIL_LIMIT
            cands = []
            if start_local_stair:
                # 远距失败或已抵达干地后，跳过露头搜索，直接从实测站位开阶梯。
                start_local_stair = False
            else:
                if (scan_origin is not None and dim == scan_origin[0]
                        and math.hypot(cur[0] - scan_origin[1], cur[2] - scan_origin[2]) <= 4.0):
                    cands = self._surface_candidates(
                        ex, state, st, cur, cur_cell, stones, memo, bad_positions, vc, dim, local_only=local_only,
                    )
                if not cands:
                    found = ex.client.find_blocks(types=list(STONE_Targets), radius=24, limit=48)
                    vc and vc.ingest_find_blocks(found, dimension=dim, client=ex.client)
                    stones = [list(pos) for b in found.get("blocks") or [] if _is_valid_pos3(pos := b.get("pos"))]
                    scan_origin = (dim, cur[0], cur[2])
                    cands = self._surface_candidates(
                        ex, state, st, cur, cur_cell, stones, memo, bad_positions, vc, dim, local_only=local_only,
                    )
            target = cands[0] if cands else None

            if target is None:
                if last_unconfirmed is not None:
                    if self._collected(state, start_cobble) > 0:
                        return
                    raise last_unconfirmed
                require_dry_stair_stance(st)
                can_open_stair = True
                if stair_origin is None and stair_steps_taken < self._STAIR_STEP_LIMIT:
                    ix, fy, iz = stair_cell
                    stair_columns.add((ix, iz))
                    safe_stair_dirs = list(self._stair_start_dirs(
                        ex, state, stair_cell, vc, dim, memo, stair_columns, protected_fn=protects_camp_shell,
                    ))
                    if self.shaft_redirect and route and len(safe_stair_dirs) > 1:
                        directions = redirect_directions(route, cur_cell, CARDINALS[0], self.shaft_redirect)
                        safe_stair_dirs.sort(key=directions.index)
                    if self.args["night_fallback"] and is_night_pickaxe_window(st):
                        state.refresh_inventory(ex.client)
                        can_open_stair = iron_pick_status(state) == "ok"
                        if safe_stair_dirs and not can_open_stair:
                            card_hit("C-328", "铁级镐不足，夜间兜底采石不开新长梯")
                    if safe_stair_dirs and can_open_stair:
                        chosen_dir = safe_stair_dirs[0]
                        if callable(column_touches_natural_cave) and len(safe_stair_dirs) > 1:
                            non_cave_dir = next(
                                (
                                    d for d in safe_stair_dirs
                                    if not column_touches_natural_cave(
                                        ex, [ix + d[0], fy - 1, iz + d[1]], prev_cell=(ix, fy, iz),
                                    )
                                ),
                                None,
                            )
                            if non_cave_dir is not None:
                                chosen_dir = non_cave_dir
                        stair_origin, stair_step = (ix, fy, iz, chosen_dir[0], chosen_dir[1]), 1
                        if fy != cur_cell[1]:
                            card_hit("C-393", "以非整高地面的上方整格为起点开阶")
                if stair_origin is not None and stair_steps_taken < self._STAIR_STEP_LIMIT:
                    ox, ofy, oz, dx, dz = stair_origin
                    sx, sy, sz = ox + stair_step * dx, ofy - stair_step, oz + stair_step * dz
                    cell = (sx, sy, sz)
                    # 临时远距冷却不阻止就地开挖；永久的保护和耗尽记录仍有效。
                    eligible = ((sx, sz) not in stair_columns
                                and not self._stone_cell_protected(state, cell, "开阶步进遇到活跃熔炉租约列，重新选向", stair=True)
                                and not (vc and vc.is_unreachable(_STONE_STAND_CACHE, cell, dimension=dim))
                                and not memo.is_blocked(cell, dimension=dim, unreachable_cooldown_s=0))
                    stair_blocks = self._read_safe_stair_column(
                        ex, sx, sy, sz, vc, dim, prev_cell=stair_cell, force=True,
                        protected_fn=protects_camp_shell,
                    ) if eligible else None
                    if stair_blocks is not None and (
                        stair_step == 1 or self._stair_column_has_tools(ex, state, sx, sy, sz, dim, stair_blocks)
                    ):
                        prev_cell = stair_cell

                        def check_stair(status, *, recheck_column=False, observed_block=None):
                            nonlocal stair_origin
                            require_dry_stair_stance(status)
                            if matches_fluid(observed_block, self._STAIR_FLUIDS) or (
                                recheck_column and not self._safe_stair_column(
                                    ex, sx, sy, sz, vc, dim, prev_cell=prev_cell, force=True,
                                    protected_fn=protects_camp_shell,
                                )
                            ):
                                stair_origin = None
                                card_hit("C-369", "采石在挖掘或进入前复查到不安全阶梯，停止当前下探")
                                raise Replan("阶梯出现流体或无法确认干燥安全，停止下探")

                        stair_columns.add((sx, sz))
                        stair_steps_taken += 1
                        reobserve_stair = False
                        dug_stair_cells: dict[int, str] = {}
                        cut_cells = tuple((sx, clear_y, sz) for clear_y in (sy + 2, sy + 1, sy))
                        cut_names = None
                        for clear_y in (sy + 2, sy + 1, sy):
                            clear_pos = [sx, clear_y, sz]
                            if has_active_furnace_lease(state, clear_pos):
                                card_hit("C-494", "开阶清格遇到活跃熔炉租约，放弃该列")
                                stair_origin, reobserve_stair = None, True
                                break
                            if stair_blocks is not None:
                                blk = stair_blocks[sx, clear_y, sz]
                            else:
                                if cut_names is None:
                                    cut_names = section_names(
                                        ex.client, cut_cells, dimension=dim, force=True,
                                        reason="采石开阶净空待挖材质与含水状态",
                                    )
                                blk = _scan_block(ex, vc, clear_pos, dim, cut_names, need_props=True, force=True)
                            bname = bare(blk.get("name", ""))
                            check_stair(st, observed_block=blk)
                            if bname and bname not in AIR and bname != "crafting_table":
                                stair_blocks = cut_names = None  # The dig can expose or flood the rest of the column.
                                dug_res = yield from self._dig_stair_block(
                                    ex, state, clear_pos, bname, vc, dim, check_stair=check_stair,
                                )
                                if dug_res is None:
                                    stair_origin, reobserve_stair = None, True
                                    break
                                dug_stair_cells[clear_y] = bname
                                if bname in STONE_Targets:
                                    bad_positions.add((sx, clear_y, sz))
                                vc and vc.invalidate_radius([sx, clear_y, sz], radius=1, dimension=dim)
                                if callable(plug_cave_breach):
                                    px, py, pz = prev_cell
                                    known_stair_air = {
                                        (px, py + dy, pz) for dy in (0, 1, 2)
                                    } | {(sx, dy_k, sz) for dy_k in dug_stair_cells}
                                    if (yield from plug_cave_breach(
                                        ex, state, [sx, clear_y, sz],
                                        known_air=known_stair_air,
                                        player_cell=prev_cell,
                                    )):
                                        if self._collected(state, start_cobble) >= want:
                                            return
                                        # 封堵的 /place 会占用主手，转向前把镐换回来。
                                        yield from self._prepare_pickaxe(ex, state)
                                        stair_origin, reobserve_stair = None, True
                                        break
                                state.refresh_inventory(ex.client)
                                remaining = want - self._collected(state, start_cobble)
                                if not dug_res.get("warning"):
                                    yield from self._maybe_upgrade_pick(ex, state, remaining)
                                if remaining <= 0:
                                    return
                                self._check_dig_tool(state, dug_res)
                        if reobserve_stair:
                            continue
                        cut_names = None
                        for clear_y in (sy + 2, sy + 1, sy):
                            clear_pos = [sx, clear_y, sz]
                            if has_active_furnace_lease(state, clear_pos):
                                card_hit("C-494", "开阶净空复查遇到活跃熔炉租约，放弃该列")
                                stair_origin, reobserve_stair = None, True
                                break
                            if cut_names is None:
                                cut_names = section_names(ex.client, cut_cells, dimension=dim, force=True,
                                                          reason="采石入阶前复核整列净空及含水状态")
                            blk = _scan_block(ex, vc, clear_pos, dim, cut_names, need_props=True, force=True)
                            check_stair(st, observed_block=blk)
                            bname = bare(blk.get("name", ""))
                            prev_name = dug_stair_cells.get(clear_y)
                            if bname not in AIR:
                                # 只允许刚挖过的非重力实心块原位回滚补挖一次。
                                if (not bname or bname != prev_name
                                        or bname in self._FALLING_BLOCKS or bname in ("crafting_table", "bedrock")):
                                    raise Replan("阶梯净空发生变化，停止进入并重新观察")
                                cut_names = None
                                check_stair(state.refresh_status(ex.client, max_age_s=0), recheck_column=True)
                                dug_res = yield from self._dig_stair_block(
                                    ex, state, clear_pos, bname, vc, dim, check_stair=check_stair,
                                )
                                if dug_res is None:
                                    stair_origin, reobserve_stair = None, True
                                    break
                                vc and vc.invalidate_radius(clear_pos, radius=1, dimension=dim)
                                state.refresh_inventory(ex.client)
                                remaining = want - self._collected(state, start_cobble)
                                if not dug_res.get("warning"):
                                    yield from self._maybe_upgrade_pick(ex, state, remaining)
                                if remaining <= 0:
                                    return
                                self._check_dig_tool(state, dug_res)
                                if bare(_get_block(ex, vc, clear_pos, dim, force=True).get("name")) not in AIR:
                                    raise Replan("阶梯净空发生变化，停止进入并重新观察")
                            if category := ore_category(prev_name):
                                memo.mark_depleted(clear_pos, dimension=dim, category=category)
                        if reobserve_stair:
                            continue
                        check_stair(state.refresh_status(ex.client, max_age_s=0), recheck_column=True)
                        step_dest = [sx + 0.5, float(sy), sz + 0.5]
                        start_cell = _stone_stair_cell(state.pos)
                        move = self._move(ex, step_dest, rng=1, timeout=self._STAIR_TIMEOUT_S)
                        yield move
                        after, landed = _refresh_stance(ex, state)
                        require_dry_stair_stance(after)
                        if "error_code" in move:
                            stair_origin = None
                            vc and vc.mark_unreachable(_STONE_STAND_CACHE, cell, dimension=dim)
                            continue
                        if start_cell == prev_cell and _stone_stair_cell(landed) == cell:
                            px, py, pz = prev_cell
                            record_mine_trail(
                                state, ((px + 0.5, float(py), pz + 0.5), step_dest),
                                scope=trail_scope, extend=True,
                            )
                        if memo.get_mine_shaft(dimension=dim) is None:
                            memo.set_mine_shaft(
                                (ox, ofy, oz), dimension=dim, lowest_y=sy, lowest_pos=(sx, sy, sz), heading=(dx, dz),
                            )
                        else:
                            memo.update_mine_shaft(
                                dimension=dim, lowest_y=sy, lowest_pos=(sx, sy, sz), heading=(dx, dz),
                            )
                        scanned_ores_once = False
                        scan_origin = None
                        stair_step += 1
                        continue
                    stair_origin = None
                    continue

                if self._collected(state, start_cobble) > 0:
                    return
                if not local_only and approach_moves < 3:
                    shallow = self._shallow_stone_approach(
                        ex, state, cur, [
                            p for p in stones if self._stone_available(state, p, memo, bad_positions, vc, dim, cur_cell)
                        ],
                        tried_approaches, vc, dim,
                    )
                    if shallow is not None:
                        stone, dest = shallow
                        approach_moves += 1
                        yield approach_stone(stone, dest, rng=1)
                        continue
                if (can_open_stair and stair_steps_taken < self._STAIR_STEP_LIMIT and approach_moves < 3
                        and bare(dim) == "overworld" and st.get("on_ground") and not st.get("in_vehicle")):
                    site = self._find_dry_digdown_site(ex, state, cur, vc, dim, memo, stair_columns, tried_approaches)
                    if site is not None:
                        tried_approaches.add(site)
                        approach_moves += 1
                        x, y, z = site
                        dest = [x + 0.5, float(y), z + 0.5]
                        card_hit("C-393", "本地无安全下阶列，移动到已核验的干地起阶点")
                        move = self._move(ex, dest, rng=0, timeout=self._APPROACH_TIMEOUT_S)
                        yield move
                        after, landed = _refresh_stance(ex, state)
                        require_dry_stair_stance(after)
                        if (_dim_of(after) != dim or not after.get("on_ground") or after.get("in_vehicle")
                                or after.get("alive") is False or after.get("ready") is False):
                            raise Replan("寻干地后未确认同维度稳定落地，停止采石")
                        if _stone_stair_cell(landed) == site:
                            if not self._dry_digdown_landing(ex, site, vc, dim, force=True):
                                raise Replan("寻干地落脚点已不适合开阶，停止采石")
                            start_local_stair = True
                        elif vc is not None:
                            vc.mark_unreachable(_STONE_STAND_CACHE, site, dimension=dim)
                        continue
                canopy_cell = cur_cell if _is_unsupported_stone_stance(ex, cur, vc, dim) else None
                card_hit("C-125", "采石与浅层接近无安全路线，按区块挂起采石")
                raise StoneSiteBlocked(
                    stair_steps=stair_steps_taken,
                    approach_moves=approach_moves,
                    canopy_cell=canopy_cell,
                )

            t_key = (int(target[0]), int(target[1]), int(target[2]))
            names = section_names(ex.client, chain((t_key,), _fluid_cells(t_key)),
                                  dimension=dim, reason="采石露头目标材质及邻域流体")
            if ((target_name := _probe_block_name(ex, target, vc=vc, dim=dim, names=names)) not in STONE_Targets
                    or self._supports_station(ex, target, vc, dim, names=names)):
                bad_positions.add(t_key)
                continue
            if _touches_fluid(ex, t_key, vc=vc, dim=dim, names=names):
                card_hit("C-484", "浅层采石跳过邻域未确认干燥的目标")
                bad_positions.add(t_key)
                vc and vc.mark_unreachable("mine_stone", t_key, dimension=dim, stance_cell=cur_cell)
                continue
            reobserve_target = False
            if not can_reach_block(ex, st, target, reach=DIG_EYE_REACH):
                if eye_to_block_dist(st, target) <= DIG_EYE_REACH:
                    reobserve_target = True
                    yield from _clear_los(
                        ex, state, st, target, max_clear=1, reach=DIG_EYE_REACH, vc=vc, dim=dim,
                        protect_fluids=True, check_stance=check_surface_stance,
                        protected_fn=lambda pos: (
                            tuple(pos) in bad_positions
                            or protects_camp_shell(pos)
                            or (vc is not None and vc.is_unreachable(
                                "mine_stone", pos, dimension=dim, stance_cell=cur_cell,
                            ))
                            or self._supports_station(ex, pos, vc, dim)
                        ),
                    )
                    st, cur = self._refresh_dry_surface_stance(ex, state)
                if not can_reach_block(ex, st, target, reach=DIG_EYE_REACH):
                    if local_only:
                        bad_positions.add(t_key)
                        continue
                    move = approach_stone(target, target, rng=2)
                    failed = "error_code" in move
                    if failed and t_key not in bad_positions:
                        bad_positions.add(t_key)
                    yield move
                    if failed:
                        continue
                    reobserve_target = True
            dig_pos, dug_res = target, None
            try:
                yield from self._prepare_pickaxe(ex, state, ordinary=True)
                st, cur = self._refresh_dry_surface_stance(ex, state)
                cur_cell = block_cell(cur)
                if _is_under_feet(cur, target) or not can_reach_block(ex, st, target, reach=API_DIG_EYE_REACH):
                    bad_positions.add(t_key)
                    vc and vc.mark_unreachable("mine_stone", t_key, dimension=dim, stance_cell=cur_cell)
                    continue
                if reobserve_target:
                    if _dim_of(st) != dim:
                        continue
                    names = section_names(
                        ex.client, chain((t_key,), _fluid_cells(t_key)),
                        dimension=dim, force=True, reason="采石接近后复核目标材质及邻域流体",
                    )
                    if ((target_name := _probe_block_name(ex, target, vc=vc, dim=dim, force=True, names=names))
                            not in STONE_Targets
                            or self._supports_station(ex, target, vc, dim, names=names, force=True)):
                        bad_positions.add(t_key)
                        continue
                    if _touches_fluid(ex, t_key, vc=vc, dim=dim, names=names, force=True):
                        card_hit("C-484", "浅层采石跳过邻域未确认干燥的目标")
                        bad_positions.add(t_key)
                        continue
                yield from _ensure_stone_space(ex, state, (_stone_cut_drop(target_name),), phase="露头采石前")
                before_dig_count = self._collected(state, start_cobble)
                held = state.inventory.get("held", st.get("held")) or {}
                durability = held.get("durability")
                limit = 1
                if isinstance(durability, (list, tuple)) and durability and isinstance(durability[0], int):
                    remaining = want - before_dig_count
                    limit = min(_STONE_BATCH_SIZE, durability[0], remaining)
                    if best_pickaxe(state) == "wooden_pickaxe":
                        to_upgrade = _GEAR_NEEDS["stone_pickaxe"][2] - total_cobble(state)
                        if (0 < to_upgrade <= remaining and (self.opening_kit or to_upgrade < remaining - 2)
                                and _can_prepare_gear_wood(state, 0, 2, assume_no_table=False)):
                            limit = min(limit, to_upgrade)
                slots = empty_slot_count(state)
                if limit > 1 and slots is not None and slots < 2:
                    card_hit("C-936", "背包余槽不足两格，逐块确认拾取后再挖")
                    limit = 1
                positions = self._stone_work_face(ex, st, cur, target, cands, limit, vc=vc, dim=dim)
                for step in batch_dig_and_collect(
                    ex, state, positions, check_stance=check_surface_stance,
                    expected_pick=bare(held.get("name")) if len(positions) > 1 else None,
                ):
                    if step["op"] == "dig":
                        dig_pos = step["pos"]
                        if step["result"] is not None:
                            dug_res = step["result"]
                            bad_positions.add(tuple(dig_pos))
                        elif step.get("error_code") == "dig_unconfirmed":
                            cur_cell = block_cell(state.pos)  # 换位补挖后可能已离开原站位。
                    yield step
            except Replan as e:
                code, _ = failure(e)
                if "抢占" in str(e):
                    raise
                if code == "protected_region":
                    _mark_protected(dig_pos)
                    memo.mark_protected(dig_pos, dimension=dim)
                    raise Replan(f"方块 {list(dig_pos)} 位于出生点保护区，已标记外迁") from e
                if code in DIG_TARGET_ERRORS:
                    bad_positions.add(tuple(dig_pos))
                    vc and vc.mark_unreachable("mine_stone", dig_pos, dimension=dim, stance_cell=cur_cell)
                    if code == "dig_unconfirmed":
                        card_hit("C-507", "挖掘最终未确认，将单格记入采石冷却并重新选点")
                        last_unconfirmed = e
                    state.refresh_inventory(ex.client)
                    continue
                raise
            if dug_res is None:
                bad_positions.add(t_key)
                continue
            state.refresh_inventory(ex.client)
            remaining = want - self._collected(state, start_cobble)
            if not dug_res.get("warning"):
                yield from self._maybe_upgrade_pick(ex, state, remaining)
            if remaining <= 0:
                return
            self._check_dig_tool(state, dug_res)
            if self._collected(state, start_cobble) <= before_dig_count and dig_pos == positions[-1]:
                bad_positions.update((bx, by, bz)
                                     for bx in range(t_key[0] - 2, t_key[0] + 3)
                                     for by in range(t_key[1] - 2, t_key[1] + 3)
                                     for bz in range(t_key[2] - 2, t_key[2] + 3))

        if self._collected(state, start_cobble) <= 0:
            if last_unconfirmed is not None:
                raise last_unconfirmed
            raise Replan("剥离表土后仍未采集到圆石")

    def verify_done(self, state: "State", before_counts: dict[str, int]) -> str:
        if getattr(self, "_shelter_mining", False) and any(
            state.count(item) > before_counts.get(item, 0) for item in MINING_DROPS
        ):
            return ""
        before = before_counts.get("cobblestone", 0) + before_counts.get("cobbled_deepslate", 0)
        return "mine_stone 结束但未采到圆石" if self._collected(state, before) <= 0 else ""
