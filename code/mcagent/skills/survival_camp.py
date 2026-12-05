"""夜间复用或建造安全床位并验证睡眠。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
import math
import re
from time import monotonic
from weakref import WeakKeyDictionary

from ..cardhit import card_hit
from ..client import FATAL, ApiError
from ..runtime import EnvBlocked, Replan, State
from .base import Param, Skill, failure, rec
from .camp_plan import is_protected_cell, record_protected_cell, state_snap
from .combat_control import check_interrupted, check_preempted
from .field import (
    LocalMoveMiss, _standable_cell, is_placement_space, move_local, place_block,
    scan_blocks, scan_entities,
)
from .home_room import active_home, check_home_work
from .home_room_bed import home_bed_ready, use_home_bed
from .interaction import use_item_on
from .items import AIR, PASSABLE_COVER, SkillTerrain, bare, standing_cells
from .nav import overlaps_player_aabb
from .night_shelter import safe_for_night_work, shelter_at_stance, shelter_static_allowed
from .observations import CachedTerrain, observe_block
from .recipes import (
    RECIPES, _craft_needs_empty_slot, _ingredient_items, craft_item_verified, craft_recipe, craft_table_cooling,
    craft_window_backoff_reason, crafting_table_unavailable,
)
from .registry import register
from .sightline import (
    DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH, block_cell, block_center, can_reach_block,
    eye_pos, eye_to_block_dist, feet_pos, voxel_line_cells,
)
from .survival import (
    _PLANKS, _SLEEP_PROGRESS, _SUPPORT, _above, _approach, _can_reach,
    _fresh_inventory, _has_progress, _neighbors, _on_ground, _plank_plan,
    _site_missing, _stand_for,
)
from .voxel_cache import voxel_cache_for
from .world_memo import memo_for


_BEDS = tuple(item for item in RECIPES if item.endswith("_bed"))
_COLORS = tuple(item.removesuffix("_bed") for item in _BEDS)
_WOOLS = tuple(f"{color}_wool" for color in _COLORS)
_DYE_SOURCES: dict[str, tuple[tuple[str, int], ...]] = {
    "white_dye": (("bone_meal", 1), ("lily_of_the_valley", 1)), "blue_dye": (("lapis_lazuli", 1), ("cornflower", 1)),
    "black_dye": (("ink_sac", 1), ("wither_rose", 1)), "brown_dye": (("cocoa_beans", 1),),
    "yellow_dye": (("dandelion", 1), ("sunflower", 2)), "light_blue_dye": (("blue_orchid", 1),),
    "red_dye": (("poppy", 1), ("red_tulip", 1), ("beetroot", 1), ("rose_bush", 2)), "gray_dye": (("closed_eyeblossom", 1),),
    "orange_dye": (("orange_tulip", 1), ("open_eyeblossom", 1), ("torchflower", 1)), "magenta_dye": (("allium", 1), ("lilac", 2)),
    "pink_dye": (("pink_tulip", 1), ("pink_petals", 1), ("peony", 2), ("cactus_flower", 1)), "cyan_dye": (("pitcher_plant", 2),),
    "light_gray_dye": (("azure_bluet", 1), ("oxeye_daisy", 1), ("white_tulip", 1)),
}
_BED_RADIUS, _CAMP_BED_RADIUS = 12, 48
_BED_SITE_RETRY_S = 30.0
BED_DUSK_TICK, BED_NIGHT_START, _NIGHT_END = 11500, 12542, 23459
_BED_CRAFT_HURT_BACKOFF_S = 30.0
_BED_CRAFT_HURT_UNTIL: WeakKeyDictionary[State, float] = WeakKeyDictionary()
_BOUND_BED_RETRY_S = 30.0
_FAR_BED_RETRY_S = 60.0
_MISSING_BED_WOOL = "自制床需要 3 块同色羊毛，请剪同色羊或补齐同色羊毛"
_BED_RETRY: WeakKeyDictionary[State, tuple[tuple[str, int, int], float, str]] = WeakKeyDictionary()
_BED_TO_RECLAIM: WeakKeyDictionary[State, tuple[tuple[str, int, int], tuple[int, int, int], str]] = WeakKeyDictionary()
_SLEEP_SKIP_BACKOFF: WeakKeyDictionary[State, str | None] = WeakKeyDictionary()
_VILLAGE_BED_RADIUS = 16
_VILLAGE_BED_TAG = "village_bed"
_BED_FACING = {"east": (1, 0), "west": (-1, 0), "south": (0, 1), "north": (0, -1)}
_STRING_PER_WOOL = 4
_BED_OPEN = AIR | PASSABLE_COVER
_HOSTILE_MOB_NAMES = frozenset({
    "zombie", "skeleton", "creeper", "spider", "cave_spider", "enderman", "witch",
    "drowned", "husk", "stray", "bogged", "phantom", "pillager", "vindicator",
    "evoker", "ravager", "slime", "breeze", "silverfish", "vex", "guardian",
    "warden", "piglin_brute", "blaze", "ghast", "wither_skeleton", "zoglin",
    "hoglin", "magma_cube", "shulker",
})


def is_area_hostile_free(ex, state, *, radius: float = 30.0) -> bool:
    """确认当前状态与 30 格扫描范围内均无敌对生物，供野外临时床安全回收判定使用。"""
    st = state_snap(state)
    nh = st.get("nearest_hostile")
    if nh is not None:
        if isinstance(nh, Mapping):
            dist = nh.get("dist")
            if isinstance(dist, (int, float)) and not isinstance(dist, bool) and math.isfinite(float(dist)):
                if float(dist) <= radius:
                    return False
            else:
                return False
        else:
            return False

    query_radius = int(radius) if float(radius).is_integer() else radius
    try:
        raw = ex.client.get_entities(radius=query_radius)
    except Exception:
        return False

    entities = (raw.get("entities") if isinstance(raw, Mapping) else raw) or ()
    raw_pos = st.get("pos")
    origin = (
        (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
        if isinstance(raw_pos, Sequence) and not isinstance(raw_pos, (str, bytes)) and len(raw_pos) >= 3
        else None
    )
    for ent in entities:
        if not isinstance(ent, Mapping):
            continue
        ename = bare(ent.get("name")).strip().lower()
        if ent.get("type") != "hostile" and ename not in _HOSTILE_MOB_NAMES:
            continue
        edist = ent.get("dist")
        if isinstance(edist, (int, float)) and not isinstance(edist, bool) and math.isfinite(float(edist)):
            if float(edist) <= radius:
                return False
            continue
        epos = ent.get("pos")
        if origin is not None and isinstance(epos, Sequence) and not isinstance(epos, (str, bytes)) and len(epos) >= 3:
            if math.dist(origin, (float(epos[0]), float(epos[1]), float(epos[2]))) <= radius:
                return False
            continue
        return False
    return True


def sleep_clearance(state):
    # §3.1 gives only player-to-mob distance. Vanilla checks a box around the bed;
    # the server's sleep receipt remains authoritative.
    return 8.0 if state.is_in_sealed_shelter() else 8.5


def bed_reclaim_ready(state, st):
    pending = _BED_TO_RECLAIM.get(state)
    if pending is None:
        return False
    scope, pos, _ = pending
    if scope != state.world_scope() or memo_for(state).is_respawn_bed_cell(pos):
        _BED_TO_RECLAIM.pop(state, None)
        return False
    radius = sleep_clearance(state) if state.is_in_sealed_shelter() else 30.0
    if (st.get("is_sleeping") is not False or not _on_ground(st)
            or not safe_for_night_work(state, st, clear_dist=radius)):
        return False
    try:
        return eye_to_block_dist(st, pos) <= DIG_EYE_REACH
    except Replan:
        return False


def _portable_bed(state, pos, bed):
    memo = memo_for(state)
    return not (memo.is_respawn_bed_cell(pos) or is_protected_cell(pos)
                or memo.is_camp_station("bed", pos, dimension="overworld")
                or _is_village_bed(_village_bed_rows(memo, include_unreachable=True), pos, bed))


def _reclaim_bed_if_safe(ex, state, pos, bed: str, after_st):
    """醒后仅回收仍可触达、周围无近敌的非保护区临时床，并销账。"""
    if not isinstance(after_st, Mapping) or after_st.get("is_sleeping") is not False:
        return False
    if after_st.get("alive") is False:
        return False
    if not _portable_bed(state, pos, bed):
        return False
    try:
        if not can_reach_block(ex, after_st, pos, reach=DIG_EYE_REACH):
            return False
    except Exception:
        return False
    radius = sleep_clearance(state) if state.is_in_sealed_shelter() else 30.0
    if not is_area_hostile_free(ex, state, radius=radius) or bare(observe_block(ex, pos, force=True).get("name")) != bed:
        return False
    try:
        res_dig = ex.dig(list(pos), collect=True)
    except (Replan, ApiError) as exc:
        code = failure(exc)[0]
        if code == "protected_region":
            record_protected_cell(pos, memo_for(state), "overworld")
        if code in ("interrupted", "dead", "not_connected", "death_loop_cooldown") or "抢占" in str(exc):
            raise
        return False
    voxel_cache_for(state).invalidate(pos, dimension="overworld")
    memo_for(state).remove_station("bed", pos, dimension="overworld")
    yield rec("dig", res_dig, pos=list(pos), collect=True, item=bed, reason="reclaim_bed_30m_safe")
    return True


def bed_day_tick(status):
    tod = status.get("time_of_day")
    return tod % 24000 if type(tod) in (int, float) and math.isfinite(tod) else None


def _can_sleep_now(status):
    """§4.4 / §8 1.3.4：原版早夜 12542 起（早于 is_day 翻转的 13000）及雷暴均可入睡并返回 slept: true。"""
    if status.get("thundering") is True:
        return True
    if (tick := bed_day_tick(status)) is not None:
        return BED_NIGHT_START <= tick <= _NIGHT_END
    return (not status["is_day"]) if isinstance(status.get("is_day"), bool) else None


def defer_sleep_skip(state, status):
    _SLEEP_SKIP_BACKOFF[state] = status.get("server")


def sleep_skip_deferred(state, status):
    if (state not in _SLEEP_SKIP_BACKOFF or _SLEEP_SKIP_BACKOFF[state] != status.get("server")
            or bare(status.get("dimension")) != "overworld"):
        return False
    if status.get("ready") is True and _can_sleep_now(status) is False:
        _SLEEP_SKIP_BACKOFF.pop(state, None)
        return False
    return True


_DAYTIME_DENIAL = re.compile(r"白天|\b(?:not night|can only sleep at night)\b", re.IGNORECASE)


def daytime_sleep_denial(error):
    while error is not None:
        detail = str(error)
        if _DAYTIME_DENIAL.search(detail):
            return detail
        error = error.__cause__
    return None


def _sleep_window(status, state=None, *, travelling=False):
    if status.get("ready") is not True or status.get("alive") is not True:
        raise Replan("世界加载尚未就绪或角色未存活（not_ready），请等 ready=true 后再睡")
    if bare(status.get("dimension")) != "overworld":
        raise Replan("只有确认在主世界才能点床睡觉，请先返回主世界")
    if state is not None and sleep_skip_deferred(state, status):
        raise Replan("本夜跳夜超时，暂缓再次入睡")
    can_sleep = _can_sleep_now(status)
    if can_sleep is False and not travelling:
        if status.get("is_day") is False:
            card_hit("C-645", "世界时钟不在入睡窗口，拒绝 is_day 的夜间误判")
        raise EnvBlocked("现在是白天，等到夜晚再尝试睡觉", missing_predicate="sleep_at_night",
                         searched_volume="当前主世界 /status 昼夜快照", wake_on="night")
    if can_sleep is None:
        raise Replan("缺少当前主世界的昼夜信息，请刷新状态")
    if not _on_ground(status):
        raise Replan("睡前未确认安全站立，先离开液体或恢复安全站位")
    clearance = sleep_clearance(state) if state is not None else 8.5
    danger = status.get("nearest_hostile")
    if danger is not None and (not isinstance(danger, Mapping) or type(d := danger.get("dist")) not in (int, float)
                               or not math.isfinite(d) or d <= clearance):
        raise Replan("床边附近有敌对生物，请让安全层处理后再睡")


def _fresh_sleep_status(ex, state):
    status = state.refresh_status(ex.client, max_age_s=0)
    _sleep_window(status, state)
    return status


def _held_bed(state): return next((item for item in _BEDS if state.count(item)), None)
def _wool_bed(state): return next((b for b, w in zip(_BEDS, _WOOLS) if state.count(w) >= 3), None)
def _partial_wool(state): wool = max(_WOOLS, key=state.count); return wool if state.count(wool) else None
def _sheared_bed(state, wool): return _wool_bed(state) if wool is None else (wool.removesuffix("_wool") + "_bed" if state.count(wool) >= 3 else None)


def _remembered_bed_cells(memo):
    cells = memo.stations("bed", dimension="overworld")
    if (camp_bed := (memo.get_camp(dimension="overworld") or {}).get("bed")) is not None:
        cell = tuple(camp_bed)
        if cell not in cells:
            cells.append(cell)
    return cells


def _local_sleep_beds_only(state, pos):
    from .mine_return import is_in_known_mine

    return state.is_in_sealed_shelter() or (
        pos is not None and is_in_known_mine(state, pos, require_record=True)
    )


def known_bed_for_sleep(state, *, memo=None, local_only=None) -> bool:
    status = state.snapshot()
    if bare(status.get("dimension")) != "overworld":
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    memo = memo_for(state) if memo is None else memo
    local_stance = _local_sleep_beds_only(state, origin)
    if local_only is None:
        local_only = local_stance
    if memo.get_respawn_bed() is None and not local_only and not local_stance and _nearby_village_beds(status, memo):
        return True
    borrowed = _village_bed_rows(memo, include_unreachable=True)
    for pos in _remembered_bed_cells(memo):
        if any(math.dist(pos, row.pos) <= 1.5 for row in borrowed):
            continue
        dist = math.dist(origin, block_center(pos))
        if (dist > _CAMP_BED_RADIUS
                or memo.is_blocked(pos, dimension="overworld", category="station")):
            card_hit("C-995", "睡眠派发忽略超距或已阻塞的台账床位")
            continue
        if local_only and dist > _BED_RADIUS:
            card_hit("C-974", "矿道或封口不把 12 格外的自有床当作可用近床")
            continue
        return True
    return False


def _nearby_known_bed(state, status):
    origin = status.get("pos")
    if origin is None:
        return False
    memo = memo_for(state)
    camp = memo.get_camp(dimension="overworld") or {}
    camp_bed = camp.get("bed")
    if (camp_bed is not None and math.dist(origin, camp_bed) <= _CAMP_BED_RADIUS
            and not memo.is_blocked(camp_bed, dimension="overworld", category="station")):
        return True
    return any(math.dist(origin, block_center(pos)) <= _BED_RADIUS
               and not memo.is_blocked(pos, dimension="overworld", category="station")
               for pos in memo.stations("bed", dimension="overworld"))


def _shelter_bed_cells(info):
    if info.get("kind") == "spawn_shelter":
        x, y, z = info["center"]
        return {(x + dx, y, z + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1)}
    return {*info.get("work_air", ()), *info.get("bed_recess_air", ()),
            *info.get("exit_plan", {}).get("bed_cells", ())}


def _sheltered_bed_reachable(state, status, pos, read_block=None):
    terrain = CachedTerrain(voxel_cache_for(state), status["dimension"])

    def read(cell):
        block = observe_block(terrain, cell, require_snapshot=False)
        if block or read_block is None:
            return block
        try:
            return read_block(cell)
        except ApiError as exc:
            if exc.kind == FATAL:
                raise
            return {}

    return (eye_to_block_dist(status, pos) <= STATION_EYE_REACH
            and bare(read(pos).get("name")) in _BEDS
            and can_reach_block(terrain, status, pos, reach=STATION_EYE_REACH, read_block=read))


def shelter_sleep_ready(state, status, *, read_block=None, existing_only=False):
    """A portable bed, local ingredients, or an observed bed reachable without leaving."""
    if (_can_sleep_now(status) is not True or not state.is_in_sealed_shelter()
            or (info := shelter_at_stance(state, status)) is None):
        return False
    memo = memo_for(state)
    if bound := memo.get_respawn_bed():
        # Do not wake for a new bed when it would overwrite an existing spawn point.
        return _sheltered_bed_reachable(state, status, bound["pos"], read_block)
    if not existing_only and (
        _held_bed(state) or ((_plank_plan(state, 3) or bed_planks_available(state) >= 3)
                            and (_wool_bed(state) or plan_wool_dyeing(state)))
    ):
        return True
    interior = _shelter_bed_cells(info)
    return bool(interior) and any(
        pos in interior and not memo.is_blocked(pos, dimension="overworld", category="station")
        and _sheltered_bed_reachable(state, status, pos, read_block)
        for pos in _remembered_bed_cells(memo)
    )


def _cool_sleep_after_missing_far_bed(state, status, memo):
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    radius = _BED_RADIUS if _local_sleep_beds_only(state, origin) else _CAMP_BED_RADIUS
    if not (any(math.dist(origin, block_center(pos)) > radius for pos in _remembered_bed_cells(memo))
            or any(eye_to_block_dist(status, row.pos) > _VILLAGE_BED_RADIUS
                   for row in _village_bed_rows(memo, include_unreachable=True))):
        return False
    _BED_RETRY[state] = (state.world_scope(), monotonic() + _FAR_BED_RETRY_S,
                         "已知床位超距且缺少自制床料，暂缓重试")
    card_hit("C-974", "远床不可用且缺少可用羊毛，暂停睡眠重试 60 秒")
    return True


_BED_AWAKE_HOSTILE_M = 8.0


def _bed_hostile_in_reach(state, status) -> bool:
    """C-1561：只有 8 格内、同一层、中间没有已观测实心墙的敌怪才值得先避险。"""
    hostile = status.get("nearest_hostile")
    if not isinstance(hostile, Mapping):
        return False
    dist = hostile.get("dist")
    if type(dist) not in (int, float) or not math.isfinite(dist) or dist > _BED_AWAKE_HOSTILE_M:
        return False
    pos, mob = status.get("pos"), hostile.get("pos")
    if not (isinstance(pos, Sequence) and isinstance(mob, Sequence)
            and len(pos) >= 3 and len(mob) >= 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in (*pos[:3], *mob[:3]))):
        return True  # 8 格内但缺坐标：当作可能贴身的敌情。
    if abs(float(mob[1]) - float(pos[1])) >= 2.0:
        return False  # 上层或下层的敌怪不在合床这一层的通路上。
    if math.hypot(float(mob[0]) - float(pos[0]), float(mob[2]) - float(pos[2])) > _BED_AWAKE_HOSTILE_M:
        return False
    cache = voxel_cache_for(state)
    dim = state.world_scope()[0]
    try:
        ray = voxel_line_cells(
            (float(pos[0]), float(pos[1]) + 1.62, float(pos[2])),
            (float(mob[0]), float(mob[1]) + 1.0, float(mob[2])),
        )[1:-1]
    except Replan:
        return True
    for cell in ray:
        name = bare(cache.peek_block(cell, dimension=dim).get("name"))
        if name and name not in AIR and name not in PASSABLE_COVER:
            return False  # 已观测到中间的实心墙，这个敌怪没有直线通路。
    return True


def _bed_craft_blocker(state, status):
    if _can_sleep_now(status) is not True:
        return ""
    if monotonic() < _BED_CRAFT_HURT_UNTIL.get(state, 0.0):
        return "合成床受击后暂缓重试"
    if state.is_in_sealed_shelter():
        if not safe_for_night_work(state, status, clear_dist=sleep_clearance(state)):
            return "封口内尚未确认敌怪净空或角色安全"
        return ""
    if _bed_hostile_in_reach(state, status):
        card_hit("C-1561", "8 格内同层且有通路的敌怪仍先避险再合床")
        return "8 格内有同层可接近的敌怪，先避险再合成床"
    from ..loop.subgoals import effective_armor_points

    if effective_armor_points(state, status) <= 0.0:
        return "夜间露天无甲，先进入封闭掩体再合成床"
    if (state.in_safe_mode or status.get("ready") is False or status.get("alive") is False
            or any(status.get(flag) for flag in ("in_water", "submerged", "in_lava", "on_fire", "in_vehicle"))):
        return "角色状态不适合夜间就地合成床"
    card_hit("C-1561", "合床原地进行，不再要求清空 24 格或其它夜宿条件")
    return ""


def _fresh_bed_craft_status(ex, state):
    status = state.refresh_status(ex.client, max_age_s=0)
    if reason := _bed_craft_blocker(state, status):
        card_hit("C-451", f"现场取消自制床：{reason}")
        raise Replan(reason)
    _sleep_window(status, state)
    return status


def has_existing_bed(state):
    if room := active_home(state):
        return _held_bed(state) is not None or (memo_for(state).get_camp() or {}).get("bed") == list(room.bed_foot)
    return _held_bed(state) is not None or known_bed_for_sleep(state)


def same_color_wool_count(state):
    return max((state.count(item) for item in _WOOLS), default=0)


def needs_wool_for_bed(state):
    return not (has_existing_bed(state) or same_color_wool_count(state) >= 3 or plan_wool_dyeing(state))


def can_shear_for_bed(state, status):
    if not state.count("shears") or _can_sleep_now(status) is not True:
        return False
    from .wool_surface import nearby_shearable_sheep

    return nearby_shearable_sheep(state, status, radius=8)


def bed_planks_available(state):
    """Count craftable planks after reserving wood for a table if none is known nearby."""
    from .mine_return import _plank_types

    stock = _plank_types(state)
    total = sum(stock)
    if total < 3 or state.count("crafting_table"):
        return total
    if state.is_in_sealed_shelter():
        table = (state.get_sealed_shelter() or {}).get("work_stations", {}).get("crafting_table")
        if table is not None and not craft_table_cooling(state, table):
            return total
        return total - 4 if max(stock, default=0) >= 4 else 0
    status = state.snapshot()
    memo = memo_for(state)
    try:
        if any(eye_to_block_dist(status, pos) <= 16
               and not memo.is_blocked(pos, dimension="overworld", category="station")
               for pos in memo.stations("crafting_table", dimension="overworld")):
            return total
    except Replan:
        pass  # No valid player position for a remembered table.
    return total - 4 if max(stock, default=0) >= 4 else 0


def bed_shelter_supply(state, status):
    """Return (must craft bed, can supply wall table), with the bed wood reserved."""
    tick = bed_day_tick(status)
    if (_can_sleep_now(status) is not True or (tick is not None and tick > _NIGHT_END - 400)
            or memo_for(state).get_respawn_bed() is not None):
        return None
    held_table = bool(state.count("crafting_table"))
    if _held_bed(state):
        return False, held_table
    if not _wool_bed(state) or max(map(state.count, _PLANKS)) < 3:
        return None
    if monotonic() < _BED_CRAFT_HURT_UNTIL.get(state, 0.0):
        return None
    from .mine_return import _can_spend_planks, _plank_types

    table_stock = held_table or (state.inventory.get("empty_slots") != 0 and (
        _can_spend_planks(tuple(map(state.count, _PLANKS)), (4, 3)) or max(_plank_types(state)) >= 7
    ))
    return True, table_stock


def prepare_shelter_bed_table(ex, state, *, check_safety):
    from ..loop.starter_skills import _prepare_recipe_planks
    from .mine_return import _can_spend_planks

    if not _can_spend_planks(tuple(map(state.count, _PLANKS)), (4, 3)):
        yield from _prepare_recipe_planks(ex, state, 7, "crafting_table", check_safety=check_safety)
    yield from craft_recipe(ex, state, "crafting_table", allow_slot_clear=False,
                            empty_retries=0, check_request=check_safety)
    if max(map(state.count, _PLANKS)) < 3:
        raise Replan("嵌台后未确认留有自制床的木板")


def _record_bed_memo(state, pos, bed) -> None:
    memo = memo_for(state)
    memo.record_station(bed, pos, dimension="overworld")
    camp = memo.get_camp(dimension="overworld")
    if isinstance(camp, dict) and camp.get("bed") is None and camp.get("pos") is not None and math.dist(camp["pos"], pos) <= 16:
        memo.set_camp(camp["pos"], dimension="overworld", bed=pos)


def _is_camp_bed(memo, pos):
    camp = memo.get_camp()
    bed = camp.get("bed") if camp else None
    return ((bed is not None and math.dist(pos, bed) <= 1.5)
            or (memo.get_station_meta("bed", pos) or {}).get("scope") == "camp")


def _village_bed_rows(memo, *, origin=None, include_unreachable=False):
    return [row for row in memo.query("station", origin=origin, include_unreachable=include_unreachable)
            if row.tag == _VILLAGE_BED_TAG and row.block in _BEDS]


def _is_village_bed(rows, pos, bed):
    return any(row.block == bed and math.dist(row.pos, pos) <= 1 for row in rows)


def _nearby_village_beds(status, memo):
    if (status.get("ready") is not True or status.get("alive") is not True
            or bare(status.get("dimension")) != "overworld"):
        return []
    try:
        origin = eye_pos(status)
    except Replan:
        return []
    return [row for row in _village_bed_rows(memo, origin=origin)
            if eye_to_block_dist(status, row.pos) <= _VILLAGE_BED_RADIUS
            and not _is_camp_bed(memo, row.pos)]


def nearby_village_bed(state) -> bool:
    """Read-only dispatch hint; sleep rechecks the bed, landing and night safety."""
    status, memo = state.snapshot(), memo_for(state)
    return (memo.get_respawn_bed() is None and not _local_sleep_beds_only(state, status.get("pos"))
            and bool(_nearby_village_beds(status, memo)))


def _recorded_bed_target(status, memo, *, local_only=False):
    if bare(status.get("dimension")) != "overworld":
        return None
    try:
        origin = feet_pos(status)
    except Replan:
        return None
    dim = "overworld"
    radius = _BED_RADIUS if local_only else _CAMP_BED_RADIUS
    if (bound := memo.get_respawn_bed(dimension=dim)) is not None:
        pos = bound["pos"]
        dist = math.dist(origin, block_center(pos))
        return (pos, dist) if dist <= radius else None
    borrowed = _village_bed_rows(memo, include_unreachable=True)
    nearest = None
    distance = radius
    for pos in _remembered_bed_cells(memo):
        dist = math.dist(origin, block_center(pos))
        if (dist <= distance and not memo.is_blocked(pos, dimension=dim, category="station")
                and not any(math.dist(pos, row.pos) <= 1.5 for row in borrowed)):
            nearest, distance = pos, dist
    return (nearest, distance) if nearest is not None else None


def dusk_bed_target(state, status, *, memo=None):
    tick = bed_day_tick(status)
    if tick is None or not BED_DUSK_TICK <= tick < BED_NIGHT_START or _can_sleep_now(status):
        return None
    memo = memo_for(state) if memo is None else memo
    local_only = _held_bed(state) is None and _local_sleep_beds_only(state, status.get("pos"))
    if (target := _recorded_bed_target(status, memo, local_only=local_only)) is None:
        return None
    if memo.get_respawn_bed() is None and _nearby_village_beds(status, memo):
        return None
    pos, distance = target
    # Straight-line distance is only a lower bound; allow 1 block/s plus 10 s
    # for routing and approach. The actual click always checks the live clock.
    if distance > 6 and BED_NIGHT_START - tick <= 20 * (distance + 10):
        return pos


def _craft_planks_from_log(ex, state):
    for plank in _PLANKS:
        recipe = RECIPES[plank]
        if all(sum(state.count(n) for n in _ingredient_items(ing)) >= need for ing, need in recipe.ingredients):
            yield from craft_recipe(ex, state, plank, goal_qty=state.count(plank) + recipe.output)
            if _plank_plan(state, 3):
                return


@dataclass(frozen=True)
class _WoolDyePlan:
    """混色羊毛染色凑床方案。"""

    color: str
    target_wool: str
    target_bed: str
    dye_item: str
    dyes_needed: int
    direct_dyes: int
    dye_source_crafts: tuple[tuple[str, int], ...]
    reserved_items: tuple[tuple[str, int, str], ...]


def plan_wool_dyeing(state) -> _WoolDyePlan | None:
    """当持有至少 3 块混色羊毛时，规划消耗染料与原材料的最小染色方案。"""
    if _wool_bed(state) is not None:
        return None
    wool_counts = {w: state.count(w) for w in _WOOLS if state.count(w) > 0}
    if sum(wool_counts.values()) < 3:
        return None

    best_key: tuple[int, int, int, int] | None = None
    best_plan: _WoolDyePlan | None = None
    for idx, c in enumerate(_COLORS):
        target_wool, dye_item = f"{c}_wool", f"{c}_dye"
        owned_target = state.count(target_wool)
        dyes_needed = 3 - owned_target
        direct = min(dyes_needed, state.count(dye_item))
        shortfall, source_crafts = dyes_needed - direct, []
        for src_item, yield_qty in _DYE_SOURCES.get(dye_item, ()):
            if shortfall <= 0:
                break
            avail = state.count(src_item)
            batches = min(avail, math.ceil(shortfall / yield_qty)) if avail > 0 else 0
            if batches > 0:
                source_crafts.append((src_item, batches))
                shortfall = max(0, shortfall - batches * yield_qty)
        if shortfall > 0:
            continue

        reserved = [(target_wool, owned_target, "consume")] if owned_target > 0 else []
        donor_left = dyes_needed
        for wool, qty in wool_counts.items():
            if wool != target_wool and donor_left > 0:
                take = min(donor_left, qty)
                reserved.append((wool, take, "consume"))
                donor_left -= take
        if direct > 0:
            reserved.append((dye_item, direct, "consume"))
        reserved.extend((s, b, "consume") for s, b in source_crafts)

        rank = (dyes_needed, len(source_crafts), sum(b for _, b in source_crafts), idx)
        if best_key is None or rank < best_key:
            best_key, best_plan = rank, _WoolDyePlan(c, target_wool, f"{c}_bed", dye_item, dyes_needed, direct, tuple(source_crafts), tuple(reserved))
    return best_plan


def _craft_until(ex, state, item: str, target_qty: int, max_steps: int, fail_label: str, *, protected=None):
    """逐次手搓合成直到持有量达到 target_qty，严格遵守 1 阻塞动作 = 1 yield。"""
    for _ in range(max_steps):
        if state.count(item) >= target_qty:
            break
        if not (yield from craft_item_verified(ex, state, item, slot_clear_protected=protected)):
            raise Replan(f"{fail_label} {item} 后背包未确认增加")


def _dye_mixed_wool_for_bed(ex, state):
    """按最优染色方案补齐染料并将混色羊毛逐一染成同色，返回目标床名。"""
    plan = plan_wool_dyeing(state)
    if plan is None:
        return None
    yield from _craft_until(
        ex, state, plan.dye_item, plan.dyes_needed, plan.dyes_needed, "合成染料",
        protected=tuple(source for source, _ in _DYE_SOURCES.get(plan.dye_item, ())),
    )
    yield from _craft_until(
        ex, state, plan.target_wool, 3, plan.dyes_needed, "染色羊毛", protected=(*_WOOLS, plan.dye_item),
    )
    if state.count(plan.target_wool) < 3:
        raise Replan(f"染色后仍未凑齐 3 块 {plan.target_wool}")
    return plan.target_bed


def _safe_string_wool_work(state, status):
    if (status.get("ready") is not True or status.get("alive") is not True
            or bare(status.get("dimension")) != "overworld" or _can_sleep_now(status) is None
            or status.get("is_sleeping") or status.get("held_controls") or not _on_ground(status)
            or state.safety_intent or state.active_escape_intent or state.get_in_wall()
            or state.has_contact_fire(status) or not safe_for_night_work(state, status, clear_dist=12.0)):
        return False
    if state.is_in_sealed_shelter():
        info = shelter_at_stance(state, status)
        if not info or not info.get("cap") or info.get("hunt_window") or not shelter_static_allowed(state, status, info):
            return False
    return not _bed_craft_blocker(state, status)


def _can_make_string_wool(state, status):
    return (state.count("string") >= _STRING_PER_WOOL and needs_wool_for_bed(state)
            and _safe_string_wool_work(state, status)
            and not _craft_needs_empty_slot("white_wool", state.inventory)
            and not craft_window_backoff_reason(state, "white_wool"))


def bed_preparation_source(state, status):
    if state.inventory_dirty:
        return None
    if _can_make_string_wool(state, status):
        return "string"
    from .village_run import village_bed_source

    return "village" if village_bed_source(state, status) is not None else None


def bed_preparation(state, status):
    """Supply work is separate from readiness to sleep."""
    if source := bed_preparation_source(state, status):
        return "@bed_wool_source", "gather_food", {"for_wool": True, "cook": False, "bed_source": source}
    return None


def string_wool_reservation(state):
    batches = min(state.count("string") // _STRING_PER_WOOL, 3 - state.count("white_wool"))
    return (("string", batches * _STRING_PER_WOOL, "consume"),) if batches > 0 else ()


def craft_string_wool(ex, state, status):
    if not _can_make_string_wool(state, status):
        raise Replan("现场未确认可安全将线合成羊毛")
    scope, epoch = state.world_scope(), ex._preempt_epoch
    sheltered = state.is_in_sealed_shelter()

    def check():
        check_preempted(ex, state, epoch)
        fresh = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or state.is_in_sealed_shelter() != sheltered
                or not _safe_string_wool_work(state, fresh)):
            raise Replan("线制羊毛前已离开安全工位或世界已变化")
        if sheltered:
            from .shelter_work import require_shelter_worksite

            require_shelter_worksite(ex, state)

    for _ in range(3 - state.count("white_wool")):
        if not _can_make_string_wool(state, state.snapshot()):
            break
        with closing(craft_recipe(
            ex, state, "white_wool", goal_qty=state.count("white_wool") + 1, shelter_only=sheltered,
            empty_retries=0, allow_slot_clear=False, check_request=check,
        )) as work:
            while True:
                try:
                    step = next(work)
                except StopIteration as done:
                    result = done.value
                    break
                yield step
                receipt = step["result"] or {}
                if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                    raise Replan("线制羊毛被安全层或世界变更中断")
        check()
        if result["gained"] != 1:
            raise Replan("未核实合成后收到 1 块白色羊毛")
        consumed = result["consumed"]
        if consumed == {"string": _STRING_PER_WOOL}:
            card_hit("C-1343", "原 C-1298：背包核实每四根线手搓一块白色羊毛")
        elif (len(consumed) == 2 and consumed.get("white_dye") == 1
              and any(item != "white_wool" and item in _WOOLS and qty == 1 for item, qty in consumed.items())):
            card_hit("C-1343", "原 C-1298：网关改走同产物染色，核实白羊毛入包且未扣线")
        else:
            raise Replan("白色羊毛合成未确认合法线配方或染色配方的材料扣除")


def _bed_half_supported(terrain, pos):
    return terrain.is_air(_above(pos)) and terrain.name(_above(pos, -1)) in _SUPPORT


def _bed_observed(ex, pos, bed, head=None):
    others = (head,) if head is not None else _neighbors(pos)
    terrain = SkillTerrain(ex, standing_cells((pos, *others)))

    def observed(cell):
        return terrain.geometry_name(cell) == bed and _bed_half_supported(terrain, cell)

    return observed(pos) and any(observed(cell) for cell in others)


def _village_bed_pair(ex, pos, bed, observed):
    def usable(cell, block):
        props = block.get("properties") or {}
        return (bare(block.get("name")) == bed and props.get("occupied") not in (True, "true")
                and bare(observe_block(ex, _above(cell, -1), force=True).get("name")) in _SUPPORT
                and all(bare(observe_block(ex, _above(cell, dy), force=True).get("name")) in AIR for dy in (1, 2)))

    if not usable(pos, observed):
        return None
    props = observed.get("properties") or {}
    part = props.get("part")
    facing = _BED_FACING.get(props.get("facing"))
    if facing is not None and part in ("head", "foot"):
        dx, dz = facing
        sign = 1 if part == "foot" else -1
        candidates = ((pos[0] + sign * dx, pos[1], pos[2] + sign * dz),)
    else:
        candidates = _neighbors(pos)
    for other in candidates:
        block = observe_block(ex, other, force=True)
        other_props = block.get("properties") or {}
        if (part in ("head", "foot") and other_props.get("part") == part
                or facing is not None and other_props.get("facing") not in (None, props["facing"])):
            continue
        if usable(other, block):
            return other
    return None


def register_village_beds(ex, state, radius, *, local):
    """Record observed pairs with a viable stand, without adopting them into camp."""
    scope = state.world_scope()
    scan = scan_blocks(ex, state, _BEDS, radius=radius, limit=16, verify=False)
    status = state.snapshot()
    if not scan["ready"] or not _on_ground(status) or state.world_scope() != scope:
        raise Replan("村庄床位扫描期间世界已变化或未确认落地")
    memo = memo_for(state)
    seen = set()
    previous = _village_bed_rows(memo, include_unreachable=True)
    for row in scan["blocks"]:
        pos, bed = tuple(row["pos"]), row["name"]
        if (pos in seen or bed not in _BEDS or not local(pos) or _is_camp_bed(memo, pos)
                or memo.is_blocked(pos, category="station")):
            continue
        block = observe_block(ex, pos, force=True)
        other = _village_bed_pair(ex, pos, bed, block)
        if (other is None or not local(other) or _is_camp_bed(memo, other)
                or _stand_for(ex, status, reach=STATION_EYE_REACH, block_pos=pos) is None):
            continue
        # Keep the previously recorded half so the station and resource cells agree.
        if any(row.block == bed and row.pos == other for row in previous):
            continue
        if state.world_scope() != scope:
            raise Replan("村庄床位确认期间世界已变化")
        seen.update((pos, other))
        memo.record_station(bed, pos, scope="field")
        memo.record_seen("station", bed, pos, tag=_VILLAGE_BED_TAG, status="reachable")
        card_hit("C-258", "登记已核实的村庄床位")


def _clear_destroyed_bound_bed(ex, state, memo, bound):
    scope = state.world_scope()
    if scope[0] != "overworld":
        return False
    pos, foot, bed = bound["pos"], bound["foot"], bound["bed"]
    names = tuple(bare(observe_block(ex, cell, force=True).get("name")) for cell in (pos, foot))
    if state.world_scope() != scope or any(name in ("", "unknown", "occluded", bed) for name in names):
        return False
    memo.clear_respawn_bed()
    memo.remove_station("bed", pos, exact=True)
    memo.remove_station("bed", foot, exact=True)
    card_hit("C-860", "复读两格确认已绑定床被毁，清除重生点和床站记录")
    return True


def _forget_missing_bed(memo, pos, name):
    if name and name not in _BEDS and name not in ("unknown", "occluded"):
        memo.remove_station("bed", pos, dimension="overworld", exact=True)
        card_hit("C-995", "鲜读确认台账床格已无床，清理床站和营地记录")
        return True
    return False


def _existing_bed(ex, state, *, local_only=False):
    status = state.refresh_status(ex.client, max_age_s=0)
    memo = memo_for(state)
    if (bound := memo.get_respawn_bed()) is not None:
        pos, bed, foot = bound["pos"], bound["bed"], bound["foot"]
        if _bed_observed(ex, pos, bed, foot):
            if ((not local_only or can_reach_block(ex, status, pos, reach=STATION_EYE_REACH))
                    and _stand_for(ex, status, block_pos=pos) is not None):
                return pos, bed
            return None
        if not _clear_destroyed_bound_bed(ex, state, memo, bound):
            return None
    interior = _shelter_bed_cells(state.get_sealed_shelter() or {}) if local_only else ()
    candidates = scan_blocks(ex, state, _BEDS, radius=_BED_RADIUS, limit=8)["blocks"]
    borrowed = _village_bed_rows(memo, include_unreachable=True)
    for row in candidates:
        pos = tuple(row["pos"])
        if ((not local_only or pos in interior)
                and not _is_village_bed(borrowed, pos, row["name"])
                and _bed_observed(ex, pos, row["name"])
                and (not local_only or can_reach_block(ex, status, pos, reach=STATION_EYE_REACH))
                and _stand_for(ex, status, block_center(pos), block_pos=pos) is not None):
            return pos, row["name"]
    return None


def _bed_head(status, foot):
    """§4.3 places against the solid floor, re-aiming at its top-face center."""
    px, _, pz = status["pos"]
    fx, _, fz = block_center(foot)
    dx, dz = fx - px, fz - pz
    # /status rounds to tenths; the server may choose either axis near a diagonal.
    if abs(abs(dx) - abs(dz)) <= 0.11:
        return None
    x, y, z = foot
    if abs(dx) > abs(dz):
        return x + (1 if dx > 0 else -1), y, z
    return x, y, z + (1 if dz > 0 else -1)


def _bed_placement(ex, status, *, accepts=None, pair=None, air_only=False):
    """Pick two same-height cells, or recheck a shelter's reserved bed pair."""
    origin = block_cell(status["pos"])
    if pair is not None:
        pairs = [pair] if _bed_head(status, pair[0]) == pair[1] else []
        feet = (pair[0],)
    else:
        x, y, z = origin
        feet = dict.fromkeys((*_neighbors(origin, radius=2), *(
            (x + dx, y, z + dz) for dx in range(-2, 3) for dz in range(-2, 3) if dx or dz
        )))
        pairs = [(foot, head) for foot in feet if (head := _bed_head(status, foot)) is not None]
    terrain = SkillTerrain(ex, standing_cells((origin, *feet, *(head for _, head in pairs))))

    def open_slot(cell):
        name = terrain.geometry_name(cell)
        if air_only:
            return name in AIR and _bed_half_supported(terrain, cell)
        return (name in _BED_OPEN and _bed_half_supported(terrain, cell)
                and (name in AIR or is_placement_space(terrain.block(cell))))

    def read_geometry(cell):
        return {"name": terrain.geometry_name(cell)}

    for foot, head in pairs:
        if (not any(overlaps_player_aabb(status["pos"], cell) for cell in (foot, head))
                and open_slot(foot) and open_slot(head)
                and (accepts is None or accepts(foot, head))
                and can_reach_block(ex, status, foot, reach=STATION_EYE_REACH, passable=_BED_OPEN,
                                    read_block=read_geometry)):
            if terrain.used_section:
                card_hit("C-712", "用区块段选中有承重和净空的两格床位")
            return foot, head
    raise _site_missing("未观察到可安全容纳两格床的平面，请换平坦位置", "supported_bed_space", 3, len(pairs))


def _place_bed(ex, state, bed, foot, head, *, check_site, on_confirmed=None):
    scope = state.world_scope()

    def check_placement(stance):
        check_site(stance, foot, head)
        terrain = SkillTerrain(ex, standing_cells((foot, head)), fresh=True)
        if (state.world_scope() != scope or _bed_head(stance, foot) != head
                or not all(terrain.is_air(cell) and _bed_half_supported(terrain, cell) for cell in (foot, head))
                or not can_reach_block(ex, stance, foot, reach=STATION_EYE_REACH, passable=_BED_OPEN)):
            raise Replan("摆床前站位朝向或两格床位已变化")
        card_hit("C-712", "按已复核的床脚和床头方向摆床")

    yield from place_block(ex, state, bed, foot, check_status=check_placement, on_confirmed=on_confirmed)


def _shear_for_wool(ex, state, reserved_wool):
    """§4.4 支持剪毛；与捕羊共用目标退避和现场拾取。"""
    from .wool_hunt import collect_wool_drops, cool_sheep, sheep_cooldowns, wool_total
    from .wool_surface import wool_sheep

    candidates = [e for e in scan_entities(ex, state, "sheep", radius=8)["entities"] if wool_sheep(e)]
    cooldowns = sheep_cooldowns(state)
    scope, hp, hurt_at, epoch = state.world_scope(), state.hp, state.last_hurt_at, ex._preempt_epoch
    targets = (reserved_wool,) if reserved_wool else _WOOLS

    def refresh():
        status = _fresh_sleep_status(ex, state)
        check_preempted(ex, state, epoch)
        if state.world_scope() != scope or state.hp < hp or state.last_hurt_at > hurt_at:
            raise Replan("剪羊期间受击或世界变化，交回安全层")
        return status

    ranked = sorted(candidates, key=lambda e: cooldowns.get(e["id"], 0.0))
    for index, animal in enumerate(ranked[:3]):
        eid = animal["id"]
        status = refresh()
        if eid != candidates[index]["id"]:
            card_hit("C-438", f"剪羊避开冷却中的优先目标，改试羊 {eid}")
        stand = _stand_for(ex, status, animal["pos"])
        if stand is None:
            cool_sheep(cooldowns, eid)
            continue
        try:
            yield from _approach(ex, state, status, stand, animal["pos"], avoid_recent_stalls=True)
        except LocalMoveMiss:
            refresh()
            cool_sheep(cooldowns, eid)
            continue
        fresh = refresh()
        cur = next((r for r in scan_entities(ex, state, "sheep", radius=8)["entities"]
                    if r["id"] == eid and wool_sheep(r)), None)
        if cur is None or not _can_reach(fresh, cur["pos"], ENTITY_EYE_REACH):
            cool_sheep(cooldowns, eid)
            continue
        before = wool_total(state)
        try:
            evidence = yield from use_item_on(ex, state, eid, "shears")
        except Replan as exc:
            code, extra = failure(exc)
            if code not in ("no_such_entity", "cannot_interact", "out_of_reach") or extra.get("cause") or "抢占" in str(exc):
                raise
            yield rec("interact", entity_id=eid, item="shears", error_code=code)
            refresh()
            cool_sheep(cooldowns, eid)
            continue
        check_interrupted(evidence["receipt"])
        _fresh_inventory(ex, state)
        if (bed := _sheared_bed(state, reserved_wool)) is None:
            yield from collect_wool_drops(ex, state, targets, deadline=monotonic() + 8.0, refresh=refresh)
            bed = _sheared_bed(state, reserved_wool)
        if wool_total(state) > before:
            cooldowns.pop(eid, None)
        else:
            cool_sheep(cooldowns, eid)
        if bed is not None:
            return bed
    return None


def _defer_bed_craft_after_hurt(state):
    # Generic failure cooldowns are capped by the loop and may be cleared by idle recovery.
    _BED_CRAFT_HURT_UNTIL[state] = monotonic() + _BED_CRAFT_HURT_BACKOFF_S
    card_hit("C-451", "合成床受击中断，暂停自制床 30 秒")


def _craft_bed(ex, state, bed, table, *, shelter_only, check_request=None):
    crafted = False
    try:
        for step in craft_recipe(ex, state, bed, table_pos=table, shelter_only=shelter_only,
                                 check_request=check_request):
            receipt = step["result"] or {}
            if receipt.get("interrupted_by") == "hurt":
                _defer_bed_craft_after_hurt(state)
                yield step
                break
            crafted |= step["op"] == "craft"
            yield step
        else:
            if crafted and state.count(bed):
                card_hit("C-023", "背包已核实合成床")
            return
    except (Replan, ApiError) as exc:
        _, extra = failure(exc)
        if extra.get("cause", extra.get("interrupted_by")) == "hurt":
            _defer_bed_craft_after_hurt(state)
        raise
    raise ApiError("interrupted", "合成床受击中断", receipt)


def wake_from_bed(ex, state, pos):
    """§4.4 / §8 1.3.4：睡着时再点床触发起床，woke=true 表示服务端已确认下床，2s 未下床报 cannot_sleep。"""
    try:
        evidence = yield from use_item_on(ex, state, pos)
    except Replan as exc:
        if failure(exc)[0] == "cannot_sleep":
            raise Replan("点击床起床失败：2 秒内服务端未确认下床（cannot_sleep）") from exc
        raise
    if evidence["receipt"].get("woke") is not True or evidence["after"]["status"].get("is_sleeping") is True:
        raise Replan("点床起床后未确认 woke=true 且脱离 is_sleeping 状态")
    return evidence


def _click_bed(ex, state, pos):
    try:
        return (yield from use_item_on(ex, state, pos))
    except Replan as exc:
        if failure(exc)[0] == "cannot_sleep":
            raise Replan("点床或下床未被服务端确认（cannot_sleep），请检查周围敌对或床位状态") from exc
        raise


def _since_seq(ex, state):
    snap = ex.client.events(since=state.last_seq, limit=30)
    return None if snap.get("has_more") else snap.get("last_seq", state.last_seq)


def _sleep_confirmed(ex, evidence, since, *, already_achieved):
    receipt, after = evidence["receipt"], evidence["after"]["status"]
    if bare(after.get("dimension")) != "overworld" or after.get("alive") is not True:
        raise Replan("点床后未确认角色仍活着且处于主世界")
    if receipt.get("slept") is False:
        if receipt.get("daytime") is True and _can_sleep_now(after) is False:
            raise EnvBlocked("现在是白天（daytime=true），点床仅绑定重生点未入睡",
                             missing_predicate="sleep_at_night", searched_volume="当前主世界 /status 昼夜快照", wake_on="night")
        raise Replan("点床返回 slept=false，服务端拒绝入睡，请检查昼夜时间或床边环境")
    if not already_achieved and _has_progress(ex, _SLEEP_PROGRESS):
        return {"advancement_confirmed": True}
    if after.get("is_sleeping") is True:
        return {"observed_sleeping": True, "advancement_confirmed": False}
    if since is not None and receipt.get("slept") is True:
        after_events = ex.client.events(since=since, limit=30).get("events") or ()
        if any(e.get("type") == "sleep" and e.get("seq", -1) > since for e in after_events):
            return {"observed_sleep_event": True, "advancement_confirmed": False}
    raise Replan("点床回执后未复核到睡眠状态、事件或睡眠进度")


def _borrow_village_bed(ex, state, status, choices, *, already_achieved):
    scope = state.world_scope()
    memo = memo_for(state)

    def check(fresh):
        if state.world_scope() != scope:
            raise Replan("接近村庄床位时世界已变化")
        if memo.get_respawn_bed() is not None or _local_sleep_beds_only(state, fresh.get("pos")):
            raise Replan("矿道、封口或已有绑定床时不外出借用村床")
        _sleep_window(fresh, state)
        if not safe_for_night_work(state, fresh, clear_dist=sleep_clearance(state)):
            raise Replan("当前村床附近未确认安全")

    for row in choices[:4]:
        pos, bed = row.pos, row.block
        block = observe_block(ex, pos, force=True)
        name = bare(block.get("name"))
        if name and name != bed and name not in ("unknown", "occluded"):
            _forget_missing_bed(memo, pos, name)
            continue
        stand = (_stand_for(ex, status, reach=STATION_EYE_REACH, block_pos=pos)
                 if _village_bed_pair(ex, pos, bed, block) is not None else None)
        if stand is not None and stand != tuple(status["pos"]):
            try:
                status = yield from move_local(ex, state, stand, rng=0.5, retries=0, require_move=True,
                                               max_distance=_VILLAGE_BED_RADIUS,
                                               check_start=check, stop_on=("hurt", "death"))
            except LocalMoveMiss as exc:
                _, info = failure(exc)
                if info.get("interrupted_by") or info.get("dimension_changed") or info.get("cause") in ("hurt", "death", "stop"):
                    raise
                stand = None
        status = state.refresh_status(ex.client, max_age_s=0)
        check(status)
        if (stand is None or not _standable_cell(ex, status["pos"])
                or not can_reach_block(ex, status, pos, reach=STATION_EYE_REACH, reject_waterlogged=True)
                or _village_bed_pair(ex, pos, bed, observe_block(ex, pos, force=True)) is None):
            memo.mark_unreachable(pos, category="station", error_code="borrowed_bed_unavailable")
            continue
        if status.get("is_sleeping") is True:
            return
        since = _since_seq(ex, state)
        status = state.refresh_status(ex.client, max_age_s=0)
        check(status)
        try:
            receipt = ex.interact(pos=list(pos), stop_on=("hurt", "death"), retries=0)
        except Replan as exc:
            if failure(exc)[0] == "cannot_sleep":
                if daytime_sleep_denial(exc) is None:
                    memo.mark_unreachable(pos, category="station", error_code="cannot_sleep")
                else:
                    card_hit("C-645", "村床仅因白天拒睡，保留原床位")
            raise
        yield rec("interact", receipt, item=None, pos=list(pos))
        after = state.refresh_status(ex.client, max_age_s=0)
        if receipt.get("interrupted_by") or receipt.get("dimension_changed") or state.world_scope() != scope:
            raise Replan("借用村庄床位时点床交互被中断")
        evidence = {"receipt": receipt, "after": {"status": after}}
        verified = _sleep_confirmed(ex, evidence, since, already_achieved=already_achieved)
        card_hit("C-258", "借用已登记的村庄床位并确认睡眠")
        card_hit("C-1343", "原 C-1298：无已绑重生床，直接使用并确认村床睡眠")
        yield rec("verify_sleep", verified)
        return
    raise Replan("附近村庄床位已不可用或不可达")


@register
class SleepInBed(Skill):
    name = "sleep_in_bed"
    goal = "goal:sleep_in_bed"
    description = "夜间优先复用安全的床并确认实际睡眠"
    verified = "live"
    params = {
        "repeat": Param(bool, "已有进度时仍入睡跳过黑夜", default=False),
        "reclaim": Param(bool, "醒后回收仍可安全够到的临时床", default=False),
    }
    ready_materials_only = False

    @classmethod
    def blocked(cls, state):
        status = state.snapshot()
        if not (status.get("ready") is True and bare(status.get("dimension")) == "overworld"):
            return "缺少已就绪的主世界状态"
        if bed_reclaim_ready(state, status):
            return ""
        if sleep_skip_deferred(state, status):
            return "本夜跳夜超时，暂缓再次入睡"
        if status.get("is_sleeping") is True:
            return ""
        retry = _BED_RETRY.get(state)
        if retry is not None and retry[0] == state.world_scope() and monotonic() < retry[1]:
            return retry[2]
        if (room := active_home(state, status)) is not None and (
                room.contains(status["pos"]) or not state.is_in_sealed_shelter()):
            try:
                check_home_work(state, status)
            except Replan as exc:
                return str(exc)
            return "" if home_bed_ready(state, room) else "室内据点缺床或同色床料"
        needs_wool = needs_wool_for_bed(state)
        if needs_wool and state.count("shears") and _can_sleep_now(status) is True:
            if can_shear_for_bed(state, status):
                needs_wool = False
            else:
                card_hit("C-639", "夜间仅持剪刀且未观测到 8 格内可剪的羊，不派睡眠")
        if not needs_wool:
            if (reason := _bed_craft_blocker(state, status)) and not (
                    _held_bed(state) or _nearby_known_bed(state, status) or nearby_village_bed(state)):
                card_hit("C-451", f"睡眠候选让位于避险/其他工作：{reason}")
                return reason
            return ""
        return "尚无床或足够羊毛，也未确认夜间可在附近剪毛"

    def can_start(self, state):
        st = state.snapshot()
        if self.args["reclaim"]:
            return bed_reclaim_ready(state, st)
        return not sleep_skip_deferred(state, st) and (
            st.get("is_sleeping") is True or _can_sleep_now(st) is True or dusk_bed_target(state, st) is not None
        )

    @classmethod
    def material_plan(cls, args: dict, state) -> tuple[tuple[str, int, str], ...]:
        if args.get("reclaim") or state.snapshot().get("is_sleeping") is True or nearby_village_bed(state):
            return ()
        if bed := _held_bed(state):
            return ((bed, 1, "consume"),)
        if not (planks := _plank_plan(state, 3)):
            return ()
        if bed := _wool_bed(state):
            return ((bed.removesuffix("_bed") + "_wool", 3, "consume"), *planks)
        if dye_plan := plan_wool_dyeing(state):
            return (*dye_plan.reserved_items, *planks)
        if state.count("shears"):
            wool = _partial_wool(state)
            return (("shears", 1, "borrow"), *(((wool, state.count(wool), "consume"),) if wool else ()), *planks)
        return ()

    def run(self, ex, state):
        scope = state.world_scope()
        if self.args["reclaim"]:
            after = state.refresh_status(ex.client, max_age_s=0)
            if bed_reclaim_ready(state, after):
                _, pos, bed = _BED_TO_RECLAIM.pop(state)
                before = state.count(bed)
                if (yield from _reclaim_bed_if_safe(ex, state, pos, bed, after)):
                    _fresh_inventory(ex, state)
                    if state.count(bed) > before:
                        card_hit("C-510", "自然醒来后回收临时床以便下次跳夜")
            return
        already_achieved = _has_progress(ex, _SLEEP_PROGRESS)
        if already_achieved and not self.args["repeat"] and not nearby_village_bed(state):
            return
        status = state.refresh_status(ex.client, max_age_s=0)
        if bare(status.get("dimension")) == "overworld" and status.get("is_sleeping") is True:
            return
        if (room := active_home(state, status)) is not None and (
                room.contains(status["pos"]) or not state.is_in_sealed_shelter()):
            yield from use_home_bed(ex, state, room, sleep=True, already_achieved=already_achieved)
            return
        memo = memo_for(state)
        sheltered = state.is_in_sealed_shelter()
        room_pair = check_shelter = None
        if sheltered:
            from .shelter_bed import clear_shelter_bed_table, prepare_shelter_bed_site, require_shelter_sleep

            def check_shelter():
                return require_shelter_sleep(ex, state)

            status, info = check_shelter()
            if memo.get_respawn_bed() is None:
                room_pair = info.get("exit_plan", {}).get("bed_cells")
        dusk_bed = None if sheltered else dusk_bed_target(state, status, memo=memo)
        _sleep_window(status, state, travelling=dusk_bed is not None)
        if dusk_bed is not None:
            try:
                yield from self._travel_to_bed(ex, state, dusk_bed, status, early=True)
            except LocalMoveMiss:
                bound = memo.get_respawn_bed()
                if bound is None or not _clear_destroyed_bound_bed(ex, state, memo, bound):
                    raise
            status = _fresh_sleep_status(ex, state)
        if (memo.get_respawn_bed() is None and not sheltered
                and not _local_sleep_beds_only(state, status.get("pos")) and (choices := _nearby_village_beds(status, memo))):
            yield from _borrow_village_bed(ex, state, status, choices, already_achieved=already_achieved)
            return
        if already_achieved and not self.args["repeat"]:
            return
        if room_pair:
            foot, head = room_pair
            name = bare(observe_block(ex, foot, force=True).get("name"))
            existing = (foot, name) if name in _BEDS and _bed_observed(ex, foot, name, head) else None
        else:
            existing = _existing_bed(ex, state, local_only=sheltered)
        target = None
        if existing is None and not sheltered:
            status = _fresh_sleep_status(ex, state)
            local_only = _held_bed(state) is None and _local_sleep_beds_only(state, status.get("pos"))
            target = _recorded_bed_target(status, memo, local_only=local_only)
            if target is not None and target[1] > 6:
                try:
                    yield from self._travel_to_bed(ex, state, target[0], status)
                except LocalMoveMiss:
                    pass  # Preserve the portable bed / craft fallback.
                else:
                    existing = _existing_bed(ex, state)
        bound = memo.get_respawn_bed()
        if bound is not None and existing is None:
            # Clicking any other bed would overwrite the server's verified spawn point.
            # The loop caps generic failures below this bed-specific retry window.
            _BED_RETRY[state] = (state.world_scope(), monotonic() + _BOUND_BED_RETRY_S,
                                 "已绑定重生床不可达，暂缓重试")
            card_hit("C-860", "保留未确认被毁的重生床，暂停重试 30 秒")
            raise Replan("已绑定的重生床当前不可达，保留重生点")
        head = None
        if existing:
            pos, bed = existing
            if room_pair:
                head = room_pair[1]
            if bound is not None:
                head = bound["foot"]  # _bed_observed takes the opposite half as its last argument.
        else:
            from .bed_site import plan_open_bed_site, prepare_open_bed_site, require_open_bed_site

            if target is not None and target[1] <= 6 and state.world_scope() == scope:
                pos = target[0]
                name = bare(observe_block(ex, pos, force=True).get("name"))
                if state.world_scope() == scope:
                    _forget_missing_bed(memo, pos, name)
            _fresh_inventory(ex, state)
            bed = _held_bed(state)
            pair = room_pair
            if bed is None:
                craft_status = _fresh_bed_craft_status(ex, state)
                bed = _wool_bed(state)
                dye_plan = plan_wool_dyeing(state) if bed is None else None
                far_bed_retry = (bed is None and dye_plan is None and not state.count("shears")
                                 and _cool_sleep_after_missing_far_bed(state, craft_status, memo))
                if self.ready_materials_only and not sheltered and bed is None and dye_plan is None:
                    card_hit("C-372", "现场复核无床且没有足够现成的同色或可染床料，不另觅羊")
                    raise Replan("首镐前只用已核实的床或可备齐的 3 块同色羊毛")
                if far_bed_retry:
                    raise Replan(_MISSING_BED_WOOL)
                if not _plank_plan(state, 3):
                    yield from _craft_planks_from_log(ex, state)
                    if not _plank_plan(state, 3):
                        raise Replan("自制床缺 3 块木板，请补料或寻找可复用床")
                if bed is None and dye_plan is not None:
                    bed = yield from _dye_mixed_wool_for_bed(ex, state)
                if bed is None and not sheltered and state.count("shears"):
                    bed = yield from _shear_for_wool(ex, state, _partial_wool(state))
                    if bed is None:
                        _cool_sleep_after_missing_far_bed(state, state.snapshot(), memo)
                if bed is None:
                    raise Replan(_MISSING_BED_WOOL)
                status = _fresh_bed_craft_status(ex, state)
                if sheltered:
                    pair, table = yield from prepare_shelter_bed_site(ex, state, needs_table=True, pair=room_pair)
                    card_hit("C-451", "封闭掩体内自制床仅使用避难所工作站")
                else:
                    plan_open_bed_site(ex, state, status)

                    from .mine_return import ensure_crafting_table_ready

                    table = yield from ensure_crafting_table_ready(ex, state, reserve_planks=3, local_only=True)
                    _fresh_bed_craft_status(ex, state)
                    if table is None:
                        raise crafting_table_unavailable()
                yield from _craft_bed(ex, state, bed, table, shelter_only=sheltered, check_request=check_shelter)
                if sheltered:
                    yield from clear_shelter_bed_table(ex, state)
            elif sheltered:
                pair, _ = yield from prepare_shelter_bed_site(ex, state, needs_table=False, pair=room_pair)
            fresh = _fresh_sleep_status(ex, state)
            if sheltered:
                pos, head = _bed_placement(ex, fresh, pair=pair, air_only=True)
            else:
                site = plan_open_bed_site(ex, state, fresh)

                def check_pad(stance):
                    if state.world_scope() != scope:
                        raise Replan("床位平整前世界已变化")
                    _sleep_window(stance, state)
                    if site.edits and not safe_for_night_work(state, stance, clear_dist=12.0):
                        raise Replan("床位平整需要干燥站位和敌怪净空")

                site = yield from prepare_open_bed_site(ex, state, site, check=check_pad)
                pos, head = site.pair

            def check_site(stance, _foot, _head):
                if sheltered:
                    fresh, _ = check_shelter()
                    if tuple(fresh["pos"]) != tuple(stance["pos"]):
                        raise Replan("摆床前已离开原避难站位")
                else:
                    if state.is_in_sealed_shelter() or state.world_scope() != scope:
                        raise Replan("摆床前避难站位或世界已变化")
                    _sleep_window(stance, state)
                    require_open_bed_site(ex, state, stance, site)

            before = state.count(bed)
            yield from _place_bed(ex, state, bed, pos, head, check_site=check_site)
            _fresh_inventory(ex, state)
            if before - state.count(bed) != 1:
                raise Replan("摆床后未确认消耗一张床")
            if not _bed_observed(ex, pos, bed, head):
                raise Replan("摆床后未确认预定方向的两格床体")
            if room_pair:
                card_hit("C-681", "封口内从独立站位摆床，两格床体已验收")
            elif sheltered:
                card_hit("C-679", "原地摆床并确认床龛内两格床体")
        _record_bed_memo(state, pos, bed)
        status = _fresh_sleep_status(ex, state)
        bed_target = block_center(pos)
        stand = _stand_for(ex, status, bed_target, block_pos=pos)
        if stand is None or (sheltered and stand != tuple(status["pos"])):
            raise _site_missing("未复核到床边可达安全站位", "reachable_bed", _BED_RADIUS, 8)
        fresh = yield from _approach(ex, state, status, stand, bed_target, block_pos=pos)
        _sleep_window(fresh, state)
        if not _bed_observed(ex, pos, bed, head):
            raise Replan("点床前未确认两格床体、承重与上方净空")
        if fresh.get("is_sleeping") is True:
            return
        if check_shelter is not None:
            check_shelter()
        since = _since_seq(ex, state)
        evidence = yield from _click_bed(ex, state, pos)
        if evidence["receipt"].get("woke") is True:
            after_wake = evidence["after"]["status"]
            if after_wake.get("is_sleeping") is True:
                raise Replan("点床返回 woke=true，但角色状态仍为睡眠中")
            if not already_achieved and _has_progress(ex, _SLEEP_PROGRESS):
                card_hit("C-023", "已唤醒且核实甜蜜的梦进度")
                yield rec("verify_sleep", {"advancement_confirmed": True, "woke": True})
                yield from _reclaim_bed_if_safe(ex, state, pos, bed, after_wake)
                return
            _sleep_window(after_wake, state)
            if not _bed_observed(ex, pos, bed, head):
                raise Replan("下床后复读未确认两格床体、承重与上方净空")
            if check_shelter is not None:
                check_shelter()
            since = _since_seq(ex, state)
            evidence = yield from _click_bed(ex, state, pos)
        verified = _sleep_confirmed(ex, evidence, since, already_achieved=already_achieved)
        card_hit("C-023", "已核实甜蜜的梦进度" if verified["advancement_confirmed"] else "已核实入睡")
        after = evidence["after"]["status"]
        if after.get("is_sleeping") is True and state.world_scope() == scope and _portable_bed(state, pos, bed):
            _BED_TO_RECLAIM[state] = (scope, pos, bed)
        yield rec("verify_sleep", verified)
        if after.get("is_sleeping") is not True:
            yield from _reclaim_bed_if_safe(ex, state, pos, bed, after)

    @staticmethod
    def _travel_to_bed(ex, state, pos, status, *, early=False):
        scope = state.world_scope()
        bed = bare(observe_block(ex, pos, force=True).get("name"))
        if state.world_scope() != scope:
            raise Replan("复核床位期间世界已变化")
        if bed not in _BEDS:
            memo = memo_for(state)
            if not memo.is_respawn_bed_cell(pos):
                _forget_missing_bed(memo, pos, bed)
            raise LocalMoveMiss("已登记床位未确认仍有床")
        max_distance = _CAMP_BED_RADIUS + 2
        stand = (_stand_for(ex, status, block_pos=pos, max_distance=max_distance)
                 if _bed_observed(ex, pos, bed) else None)
        if stand is None:
            raise LocalMoveMiss("已登记床位缺少安全落脚点或已不存在")

        def check_start(fresh):
            tick = bed_day_tick(fresh)
            travelling = early and tick is not None and BED_DUSK_TICK <= tick < BED_NIGHT_START
            _sleep_window(fresh, state, travelling=travelling)
            if travelling:
                card_hit("C-645", "按路程在黄昏提前走向已登记床位，不提前点床")

        yield from move_local(
            ex, state, stand, rng=0.5, max_distance=max_distance, retries=0, stop_on=("hurt", "death"),
            check_start=check_start,
        )
