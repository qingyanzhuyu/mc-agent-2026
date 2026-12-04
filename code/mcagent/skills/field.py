"""有界现场观察与物资操作。坐标和实体记录由调用者当场观察。"""
from __future__ import annotations

import math
import time
from itertools import islice

from mcagent.cardhit import card_hit

from ..client import ApiError, Client
from ..runtime import EnvBlocked, Replan
from .base import failure, rec
from .items import (
    AIR, NAV_FAIL_CODES, PASSABLE_COVER, PLACEABLE_BLOCKS, SOLID_SUPPORT, bare, is_clear_space, is_standable_top,
)
from .mining import dry_footing, recenter_for_dig
from .nav import overlaps_player_aabb
from .observations import fire_landing_blocked, observation_state
from .observations import observe_block as _observed_block
from .sightline import API_DIG_EYE_REACH, block_cell, can_reach_block
from .terrain_scan import (
    OCCLUDED, READ_ONLY_TERRAIN_MAX_AGE_S, has_terrain_view, section_names, terrain_block, terrain_blocks,
)
from .voxel_cache import has_batch_get_blocks, voxel_cache_for
from .world_memo import harvest_passive_landmarks


_UNSAFE_SUPPORT = AIR | {"water", "lava", "bubble_column", "fire", "soul_fire",
                         "powder_snow", "magma_block", "cactus", "campfire", "soul_campfire"}
_WINTER_SUPPORT = frozenset({"snow_block", "packed_ice", "blue_ice"})
_FIELD_SUPPORT = frozenset(PLACEABLE_BLOCKS) | _WINTER_SUPPORT | {
    "grass_block", "coarse_dirt", "rooted_dirt", "podzol", "mycelium", "bedrock", "obsidian",
    "sand", "red_sand", "gravel", "clay", "mud", "stone_bricks", "deepslate", "end_stone", "blackstone", "basalt", "soul_soil",
    "bricks", "glass", "nether_bricks", "crimson_planks", "warped_planks", "moss_block",
}
_KNOWN_SUPPORT = _FIELD_SUPPORT | SOLID_SUPPORT
# 矿石后缀原本已放行，不算本次新增的站位。
_NEW_MINE_SUPPORT = frozenset(name for name in SOLID_SUPPORT - _FIELD_SUPPORT if not name.endswith("_ore"))
_SLOTS = {"hand", "off-hand", "head", "torso", "legs", "feet"}
SOLID_SURFACE_STANCE = "solid_surface_stance"


def _bounded(value, lo, hi, label):
    if type(value) is not int or not lo <= value <= hi:
        raise Replan(f"{label} 必须是 {lo}–{hi} 的整数")


def _position(value):
    if (isinstance(value, (list, tuple)) and len(value) == 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in value)):
        return tuple(value)
    raise Replan("缺少当前观测到的有效三维坐标")


def _cell(value):
    return block_cell(_position(value))


def _state_dim(state) -> str:
    return str((state.st or {}).get("dimension") or "overworld")


def _block_matches(block, names, properties=None, mature=None):
    return (bare(block.get("name")) in names
            and all((block.get("properties") or {}).get(key) == value
                    for key, value in (properties or {}).items())
            and (mature is None or block.get("mature") is mature))


def _finish_scan(state, snapshot, observed_at, radius, key, hits, *, ready=True):
    if ready:
        harvest_passive_landmarks(
            state, snapshot=snapshot, biome=snapshot.get("biome"),
            blocks=hits if key == "blocks" else None,
            entities=hits if key == "entities" else None,
        )
    return {
        "status": "found" if hits else "unknown",
        key: hits,
        "ready": ready,
        "origin": snapshot.get("pos"),
        "dimension": snapshot.get("dimension"),
        "radius": radius,
        "observed_at": observed_at,
    }


def scan_blocks(
    ex, state, types=None, *, radius=16, limit=12, properties=None, mature=None, skill_name: str = "", verify: bool = True,
):
    """§3.1、§3.3–3.4：ready=true 时复读最多 limit 个暴露候选；加载期间返回 ready=false。"""
    _bounded(radius, 1, 64, "方块搜索半径")
    _bounded(limit, 1, 64, "方块搜索条数")
    names = {bare(name) for name in ([types] if isinstance(types, str) else types or ())}
    raw_rtt = getattr(getattr(ex, "client", None), "smoothed_rtt_s", 0.0)
    client_rtt = float(raw_rtt) if isinstance(raw_rtt, (int, float)) and not isinstance(raw_rtt, bool) else 0.0
    status_max_age = 0.8 if client_rtt > 0.20 else 0
    snapshot = state.refresh_status(ex.client, max_age_s=status_max_age)
    observed_at = time.monotonic()
    if snapshot.get("ready") is False:
        return _finish_scan(state, snapshot, observed_at, radius, "blocks", [], ready=False)
    cache = voxel_cache_for(state)
    dim = str(snapshot.get("dimension") or "overworld")
    stance_cell = None
    raw_pos = snapshot.get("pos")
    if (isinstance(raw_pos, (list, tuple)) and len(raw_pos) == 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in raw_pos)):
        cache.clear_stance_blacklist_if_moved(raw_pos)
        stance_cell = _cell(raw_pos)
    try:
        found = ex.client.find_blocks(types=sorted(names) or None, radius=radius,
                                      limit=limit, properties=properties, mature=mature)
    except ApiError as exc:
        if exc.code in ("not_ready", "not_loaded"):
            return _finish_scan(state, snapshot, observed_at, radius, "blocks", [], ready=False)
        raise
    cache.ingest_find_blocks(found, dimension=dim, client=ex.client)
    blocks = found.get("blocks") or []
    if isinstance(blocks, dict):
        summaries = sorted(blocks.items(), key=lambda entry: entry[1].get("dist", math.inf))
        blocks = ({"name": name, "pos": summary.get("nearest"), "dist": summary.get("dist")}
                  for name, summary in summaries)
    filtered = []
    for candidate in islice(blocks, limit):
        if not candidate.get("pos") or not (name := bare(candidate.get("name"))):
            continue
        pos = _cell(candidate["pos"])
        if cache.is_unreachable(skill_name, pos, dimension=dim, stance_cell=stance_cell):
            continue
        filtered.append((candidate, name, pos))
    # 广谱普查（types=None 且无属性过滤）或显式 verify=False 时直接信任刚返回的 /find_blocks，
    # 消除官方高 RTT 下 17~64 次串行 /get_block 复查造成的 15~45s 卡顿。
    skip_verify = (not verify) or (not names and properties is None and mature is None)
    if skip_verify:
        hits = [{**candidate, "pos": list(pos), "name": name} for candidate, name, pos in filtered]
        return _finish_scan(state, snapshot, observed_at, radius, "blocks", hits)
    reason = "有界方块搜索用区块段排除已变更候选，命中仍复读完整快照"
    section = section_names(ex.client, (pos for _, _, pos in filtered), dimension=dim,
                            max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, reason=reason)

    def may_match(name, pos):
        seen = section.get(pos)
        return not seen or seen == OCCLUDED or (seen in names if names else seen == name)

    prefetched = {}
    if len(filtered) > 1 and has_batch_get_blocks(ex.client):
        cells = [pos for _, name, pos in filtered if may_match(name, pos)]
        if has_terrain_view(ex.client):
            prefetched = terrain_blocks(ex.client, cells, names={}, dimension=dim,
                                        max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, reason=reason)
        else:
            prefetched = cache.get_blocks_batch(ex.client, cells, dimension=dim, force=True)
    hits = []
    for candidate, name, pos in filtered:
        if not may_match(name, pos):
            cache.invalidate(pos, dimension=dim)
            continue
        if pos in prefetched:
            observed = prefetched[pos]
        elif has_terrain_view(ex.client):
            observed = terrain_block(ex.client, pos, names={}, dimension=dim,
                                     max_age_s=READ_ONLY_TERRAIN_MAX_AGE_S, reason=reason)
        else:
            observed = _observed_block(ex, pos)
        if not isinstance(observed, dict):
            observed = {}
        if _block_matches(observed, names or {name}, properties, mature):
            hits.append({**candidate, **observed, "pos": list(pos), "name": bare(observed["name"])})
        else:
            cache.invalidate(pos, dimension=dim)
    return _finish_scan(state, snapshot, observed_at, radius, "blocks", hits)


def scan_entities(ex, state, types=None, *, radius=32, limit=40):
    """§3.1、§3.5：ready=true 后区块和实体已到齐；重生/切维度期间 ready=false 返回未就绪空快照。"""
    _bounded(radius, 1, 128, "实体搜索半径")
    _bounded(limit, 1, 40, "实体搜索条数")
    names = [bare(types)] if isinstance(types, str) else [bare(name) for name in types or ()]
    snapshot = state.refresh_status(ex.client, max_age_s=0)
    scope = state.world_scope()
    observed_at = time.monotonic()
    if snapshot.get("ready") is False:
        return _finish_scan(state, snapshot, observed_at, radius, "entities", [], ready=False)
    try:
        entities = ex.client.get_entities(radius=radius, types=names or None).get("entities") or []
    except ApiError as exc:
        if exc.code == "not_ready":
            return _finish_scan(state, snapshot, observed_at, radius, "entities", [], ready=False)
        raise
    hits = [
        entity for entity in entities[:limit]
        if type(entity.get("id")) is int and entity.get("pos")
        and (not names or bare(entity.get("name")) in names or entity.get("type") in names)
    ]
    state.record_entity_observation(scope, observed_at, snapshot.get("pos"), radius, names, entities)
    return _finish_scan(state, snapshot, observed_at, radius, "entities", hits)


def _is_safe_support(name: str) -> bool:
    return name in _KNOWN_SUPPORT or name.endswith("_ore")


def _support_snapshot(ex, cells, *, dimension=None, force=False):
    return section_names(getattr(ex, "client", None), cells, dimension=dimension, force=force,
                         reason="场地移动复核先扫支撑和净空的区块段")


def _support_block(ex, cell, names, *, dimension=None, force=False, opaque=False, need_props=False):
    if has_terrain_view(getattr(ex, "client", None)):
        return terrain_block(ex.client, cell, names=names, dimension=dimension, force=force, opaque=opaque,
                             need_props=need_props, reason="场地移动复核先扫支撑和净空的区块段")
    return _observed_block(ex, cell, force=force)


def _support_name(ex, cell, names, *, dimension=None, force=False, opaque=False):
    if (name := names.get(cell)) and (opaque or name != OCCLUDED):
        return name
    return bare(_support_block(ex, cell, names, dimension=dimension, force=force, opaque=opaque).get("name"))


def _safe_support(ex, pos, *, force=False):
    cell = _cell(pos)
    names = _support_snapshot(ex, (cell,), force=force)
    name = _support_name(ex, cell, names, force=force)
    return _is_safe_support(name)


_PASSABLE = AIR | PASSABLE_COVER


def _stance_cells(cell):
    x, y, z = cell
    return (x, y - 1, z), cell, (x, y + 1, z)


def _standable_cell(ex, pos, *, names=None, allow_surface_snow=False):
    """当前可见整格站位；局部移动和撤离的前置证据。"""
    x, y, z = _cell(pos)
    if (state := observation_state(ex)) is not None and fire_landing_blocked(ex, state, (x, y, z), _state_dim(state)):
        return False
    cells = _stance_cells((x, y, z))
    dim = _state_dim(state) if state is not None else None
    if names is None:
        names = _support_snapshot(ex, cells, dimension=dim)
    floor = _support_name(ex, cells[0], names, dimension=dim)
    known_floor = _is_safe_support(floor)
    if not (known_floor or is_standable_top(floor)):
        return False
    if not all(_support_name(ex, cell, names, dimension=dim, opaque=True) in _PASSABLE for cell in cells[1:]):
        if not allow_surface_snow or not dry_footing(ex, (x, y, z), SOLID_SUPPORT, surface=True):
            return False
        card_hit("C-741", "探铁移位前复核干燥薄雪，不把它当作净空阻挡")
    if floor in _NEW_MINE_SUPPORT:
        card_hit("C-442", "局部站位通过新增地下岩石承重与净空检查")
    if not known_floor:
        card_hit("C-1100", "局部移动站位通过新增表面的承重与净空检查")
    return True


def _ground_support(ex, status, *, force=False, names=None) -> bool | None:
    """Return None if no solid support was found but at least one column is unknown."""
    if (status.get("on_ground") is not True or not status.get("alive", True)
            or status.get("in_lava") or status.get("in_water")
            or status.get("in_vehicle") or status.get("on_fire")):
        return False
    unknown = False
    cells = tuple(_support_cells(status.get("pos")))
    dim = status.get("dimension")
    if names is None:
        names = _support_snapshot(ex, cells, dimension=dim, force=force)
    for cell in cells:
        name = names.get(cell)
        if not name or name in ("snow", OCCLUDED):
            block = _support_block(ex, cell, names, dimension=dim, force=force, need_props=True)
            name = bare(block.get("name"))
            if name == "snow":
                # is_clear_space 默认缺失层数为 1；承重复核必须有实际层数。
                if "layers" not in (block.get("properties") or {}):
                    unknown = True
                    continue
                if not is_clear_space(block):
                    continue
        if _is_safe_support(name) or is_standable_top(name):
            if name in _WINTER_SUPPORT:
                card_hit("C-687", "整块雪或坚冰通过当前落脚承重复核")
            return True
        if name in ("ice", "snow"):
            x, y, z = cell
            below = _support_name(ex, (x, y - 1, z), names, dimension=dim, force=force)
            if _is_safe_support(below) or is_standable_top(below):
                if name == "ice":
                    card_hit("C-687", "普通冰正下方有实心承重")
                else:
                    card_hit("C-687", "薄雪正下方有实心承重")
                return True
            unknown |= not below
        else:
            unknown |= not name
    return None if unknown else False


def _grounded(ex, status, *, force=False, names=None):
    return _ground_support(ex, status, force=force, names=names) is True


def _support_cells(pos):
    x, y, z = _position(pos)
    support_y = math.floor(y - 0.01)
    # 与 SafetyMonitor 一致，在一位小数的 /status 坐标下复核碰撞箱覆盖范围。
    columns = dict.fromkeys(((math.floor(x), math.floor(z)), *(
        (math.floor(x + dx), math.floor(z + dz))
        for dx in (-0.35, 0.35) for dz in (-0.35, 0.35)
    )))
    for cx, cz in columns:
        yield cx, support_y, cz


def _same_support_stance(before, after):
    """A fresh pose can reuse a negative support observation only over the same footprint."""
    return before == after or (
        after is not None and _cell(before) == _cell(after)
        and tuple(_support_cells(before)) == tuple(_support_cells(after))
    )


class LocalMoveMiss(Replan):
    """局部目标未到达，调用者可从重读后的位置换目标。"""


def settle_local_status(ex, state):
    # reach -> nav -> furnace_lease already depends on field during discovery.
    from .reach import settle_dry_landing

    return settle_dry_landing(ex, state, delays=(0.05,) * 6, sleep_fn=time.sleep)


def approach_move_limit(radius: float, *, reach: float = 0.0, slack: float = 4.0,
                        cap: float = 64.0) -> float:
    """Allow for a nearby stance and position drift without widening the scan."""
    return float(min(cap, max(radius, math.ceil(radius + max(0.0, reach) + slack))))


def move_local(ex, state, pos, *, rng=1, max_distance=16, require_move=False, retries=None, entity_id=None,
               stop_on=None, check_start=None, avoid_recent_stalls=False, allow_surface_snow=False):
    """§3.1、§3.4、§4.1：验证站位；指定已观测掉落物时走到实体的拾取距离。"""
    if type(rng) not in (int, float) or not 0 <= rng <= 4:
        raise Replan("局部移动到达范围必须在 0–4 格之间")
    _bounded(max_distance, 1, 64, "局部移动最远范围")
    pos = _position(pos)
    before = state.refresh_status(ex.client, max_age_s=0)
    if check_start is not None:
        check_start(before)
    distance = math.dist(_position(before.get("pos")), pos)
    if distance > max_distance:
        raise LocalMoveMiss(f"目标超出局部移动范围 {max_distance} 格")
    if entity_id is None and not require_move and distance <= rng + 0.09 and _grounded(ex, before):
        return before
    names = None
    if entity_id is not None and has_terrain_view(ex.client):
        names = _support_snapshot(
            ex, (*_stance_cells(_cell(pos)), *_support_cells(before.get("pos"))),
            dimension=before.get("dimension"),
        )
    if not _standable_cell(ex, pos, names=names, allow_surface_snow=allow_surface_snow):
        raise LocalMoveMiss(f"位置 {pos} 的承重和两格净空尚未确认")
    if entity_id is not None and not _grounded(ex, before, names=names):
        raise Replan("尝试拾取前未确认安全落脚")
    target = {"pos": list(pos)} if entity_id is None else {"entity_id": entity_id}
    options = {} if retries is None else {"retries": retries}
    if stop_on is not None:
        options["stop_on"] = stop_on
    if avoid_recent_stalls:
        options["avoid_recent_stalls"] = True
    miss = None
    try:
        if entity_id is None:
            receipt = ex.move_to(**target, rng=rng, **options)
        else:
            receipt = ex.move_to(**target, rng=0.5, timeout=4, **options)
    except Replan as exc:
        code, extra = failure(exc)
        if retries is None and entity_id is None and not avoid_recent_stalls:
            raise
        if code not in (*NAV_FAIL_CODES, "timeout", "no_such_entity") or "抢占" in str(exc):
            raise
        miss = exc
        receipt = {}
        yield rec("move_to", **target, error_code=code, error=extra)
    else:
        yield rec("move_to", receipt, **target)
    after = settle_local_status(ex, state)
    if receipt.get("dimension_changed") or after.get("dimension") != before.get("dimension"):
        raise Replan("局部移动发生维度变化，需复核落地安全")
    if receipt.get("interrupted_by") or after.get("alive") is False or after.get("ready") is False:
        raise Replan("局部移动已中断或角色未就绪，需复核落地安全")
    if miss is not None:
        raise LocalMoveMiss(str(miss)) from miss
    # GoalNear 的停步距离与 /status 坐标舍入允许少量误差；
    # 上层仍以眼距/视线或背包增量验收。
    arrival_range = rng if entity_id is None else 0.5
    if math.dist(_position(after.get("pos")), pos) > arrival_range + 0.65 or not _grounded(ex, after, force=True):
        raise LocalMoveMiss(f"移动后未确认安全到达 {pos} 附近")
    return after


def is_placement_space(block):
    """空气，或可挖且未含水的地表覆盖物。"""
    name = bare(block.get("name"))
    return name in AIR or (
        name in PASSABLE_COVER
        and block.get("diggable") is not False
        and (block.get("properties") or {}).get("waterlogged") not in (True, "true")
    )


def _fresh_block(ex, pos):
    client = ex.client
    try:
        return client.get_block(pos, use_cache=False) if isinstance(client, Client) else client.get_block(pos)
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return {}
        raise


def clear_placement_cover(ex, state, pos, stance):
    """仅清理原地可达的覆盖物；缓存可用于选址，不可用于授权挖掘。"""
    if not can_reach_block(
        ex, stance, pos, reach=API_DIG_EYE_REACH, passable=_PASSABLE, reject_waterlogged=True,
    ):
        raise Replan(f"放置前无法安全清理 {pos} 的地表覆盖物")
    target = list(pos)
    before = _fresh_block(ex, target)
    if bare(before.get("name")) in AIR:
        return
    if not is_placement_space(before):
        raise Replan(f"放置前 {pos} 空位未确认")
    scope, epoch = state.world_scope(), ex._preempt_epoch
    hp, hurt_at = state.hp, state.last_hurt_at
    dim = _state_dim(state)

    def dig_cover():
        try:
            return ex.dig(target, collect=False)
        finally:
            voxel_cache_for(state).invalidate(pos, dimension=dim)

    try:
        receipt = dig_cover()
    except Replan as exc:
        code, detail = failure(exc)
        if (code != "dig_unconfirmed" or "抢占" in str(exc) or detail.get("interrupted_by")
                or detail.get("dimension_changed") or detail.get("cause") in ("hurt", "death", "server_changed")):
            raise
        yield rec("dig", pos=target, error_code=code)
        origin = _cell(stance.get("pos"))

        def checked_stance():
            current = state.refresh_status(ex.client, max_age_s=0)
            if ex._preempt_epoch != epoch:
                raise Replan("清理覆盖物恢复被安全层抢占")
            if state.world_scope() != scope or current.get("server") != stance.get("server"):
                raise Replan("清理覆盖物恢复期间世界已变化") from ApiError("interrupted")
            if (not current.get("ready") or not current.get("pos") or _cell(current["pos"]) != origin
                    or current.get("sneaking") or state.hp < hp or state.last_hurt_at > hurt_at
                    or not _grounded(ex, current, force=True)):
                raise exc
            return current

        checked_stance()
        block = _fresh_block(ex, target)
        original = bare(before.get("name"))
        if bare(block.get("name")) in AIR:
            card_hit("C-680", "清覆土未确认后鲜读已是空气，不补挖")
            return
        if bare(block.get("name")) != original or not is_placement_space(block):
            raise
        if not dry_footing(ex, origin, _KNOWN_SUPPORT, allow_cover=True):
            raise
        x, y, z = origin
        home = [x + 0.5, float(y), z + 0.5]
        card_hit("C-680", "清覆土未确认且原覆盖物仍在，安全回中后复核补挖")
        yield from recenter_for_dig(ex, home)
        current = checked_stance()
        block = _fresh_block(ex, target)
        if bare(block.get("name")) in AIR:
            card_hit("C-680", "回中后鲜读覆盖物已消失，不补挖")
            return
        if (bare(block.get("name")) != original or not is_placement_space(block)
                or math.dist(current["pos"], home) > 0.15
                or not can_reach_block(ex, current, pos, reach=API_DIG_EYE_REACH,
                                       passable=_PASSABLE, reject_waterlogged=True)):
            raise
        receipt = dig_cover()
    yield rec("dig", receipt, pos=target)
    cell = _cell(pos)
    names = section_names(ex.client, (cell,), dimension=_state_dim(state), force=True,
                          reason="清理覆盖物后用区块段复核目标是否为空")
    name = names.get(cell) or bare(_fresh_block(ex, target).get("name"))
    if name not in AIR:
        raise Replan(f"清理覆盖物后 {pos} 空位未确认")


def place_block(ex, state, item, pos, *, expected_block=None, properties=None, check_status=None, on_confirmed=None):
    """§3.4、§4.2–4.3：必要时清理落点覆盖物，以世界方块确认放置。"""
    item = bare(item)
    pos = _cell(pos)
    names = {bare(expected_block or item)}
    before = (_fresh_block(ex, pos) if properties
              else _observed_block(ex, pos, force=check_status is not None))
    if _block_matches(before, names, properties):
        return before
    if not is_placement_space(before):
        raise Replan(f"放置前 {pos} 空位未确认")
    state.refresh_inventory(ex.client)
    if state.count(item) < 1:
        raise Replan(f"缺少要放置的 {item}")
    stance = state.refresh_status(ex.client, max_age_s=0)
    if check_status is not None:
        check_status(stance)
    if overlaps_player_aabb(_position(stance.get("pos")), pos):
        raise Replan(f"放置点 {pos} 与自身站位重叠") from ApiError("blocked_by_self")
    if bare(before.get("name")) not in AIR:
        if check_status is not None:
            raise Replan(f"放置前 {pos} 空位已变化") from ApiError("occupied")
        yield from clear_placement_cover(ex, state, pos, stance)
        stance = state.refresh_status(ex.client, max_age_s=0)
        if overlaps_player_aabb(_position(stance.get("pos")), pos):
            raise Replan(f"放置点 {pos} 与自身站位重叠") from ApiError("blocked_by_self")
    cache = voxel_cache_for(state)
    dimension = _state_dim(state)
    if check_status is None:
        receipt = ex.place(item, pos=list(pos))
        cache.invalidate(pos, dimension=dimension)
        yield rec("place", receipt, item=item, pos=list(pos))
        after = _fresh_block(ex, pos) if properties else _observed_block(ex, pos)
        if not _block_matches(after, names, properties):
            raise Replan(f"放置后 {pos} 未确认 {expected_block or item} 及要求属性")
    else:
        # Commit verified progress before yielding: Safety may discard the generator at that boundary.
        step = rec("place", item=item, pos=list(pos))
        try:
            uncertain = None
            try:
                receipt = ex.place(item, pos=list(pos), stop_on=("hurt", "death"))
                step = rec("place", receipt, item=item, pos=list(pos))
            except Replan as exc:
                code, detail = failure(exc)
                step["error_code"] = code
                if (code not in ("place_failed", "timeout", "read_timeout") or detail.get("dimension_changed")
                        or detail.get("interrupted_by") or detail.get("cause") in ("hurt", "death") or "抢占" in str(exc)):
                    raise
                receipt, uncertain = {}, exc
            finally:
                cache.invalidate(pos, dimension=dimension)
            if receipt.get("dimension_changed"):
                raise Replan("放置期间切换维度") from ApiError("dimension_changed", extra=receipt)
            if cause := receipt.get("interrupted_by"):
                raise Replan(f"放置中断：{cause}") from ApiError("interrupted", str(cause), {"cause": cause})
            after = _fresh_block(ex, pos) if properties else _observed_block(ex, pos, force=True)
            if not _block_matches(after, names, properties):
                if uncertain is not None:
                    raise uncertain
                raise Replan(f"放置后 {pos} 未确认 {expected_block or item}") from ApiError("place_failed")
            if uncertain is not None:
                step["confirmed_after_error"] = step.pop("error_code")
            if on_confirmed is not None:
                on_confirmed(pos, after)
        finally:
            yield step
    from .workstations import record_placed_station
    record_placed_station(state, after.get("name") or item, pos, dimension=_state_dim(state))
    return after


def _slot_item(inventory, slot):
    if slot == "hand":
        return inventory.get("held") or {}
    if slot == "off-hand":
        return inventory.get("offhand") or {}
    armor = inventory.get("armor") or {}
    return (armor.get(slot) or (armor.get("chest") if slot == "torso" else None)) or {}


def _equip_matches(entry, item, min_durability):
    if bare(entry.get("name")) != item:
        return False
    durability = entry.get("durability")
    if min_durability is None:
        return not durability or durability[0] > 0
    return bool(durability and durability[0] >= min_durability)


def equip_item(ex, state, item, slot="hand", *, min_durability=None):
    """§3.2、§4.10：从背包检查实际槽位，最小耐久未知时不得通过该前置。"""
    slot = {"chest": "torso", "offhand": "off-hand"}.get(slot, slot)
    if slot not in _SLOTS:
        raise Replan(f"没有该装备槽 {slot}")
    if min_durability is not None:
        _bounded(min_durability, 1, 10000, "最低耐久")
    item = bare(item)
    entry = _slot_item(state.refresh_inventory(ex.client), slot)
    if _equip_matches(entry, item, min_durability):
        return entry
    if state.count(item) < 1:
        raise Replan(f"背包缺少装备 {item}")
    yield rec("equip", ex.equip(item, slot), item=item, slot=slot)
    entry = _slot_item(state.refresh_inventory(ex.client), slot)
    if not _equip_matches(entry, item, min_durability):
        raise Replan(f"装备后 {slot} 未确认 {item} 或所需耐久")
    return entry


_MINE_EYE_REACH = API_DIG_EYE_REACH


def _has_silk_touch(entry) -> bool:
    return any(
        isinstance(ench, dict) and bare(ench.get("name")) == "silk_touch"
        and type(ench.get("level")) is int and ench["level"] > 0
        for ench in ((entry or {}).get("enchantments") or ())
    )


def _local_mine_target(ex, state, pos, names, *, force=False, allow_ground_cover=False):
    """Keep the final ray consistent with diamond approach when ground cover is permitted."""
    status = state.refresh_status(ex.client, max_age_s=0)
    cur = _position(status.get("pos"))
    if _cell(cur)[::2] == pos[::2] and pos[1] < cur[1]:
        return {}
    ray_cache = {} if allow_ground_cover else None
    through_cover = False
    if not can_reach_block(ex, status, pos, reach=_MINE_EYE_REACH, face_fallback=not allow_ground_cover,
                           reject_waterlogged=allow_ground_cover, cache=ray_cache):
        if not allow_ground_cover or not can_reach_block(
            ex, status, pos, reach=_MINE_EYE_REACH, passable=_PASSABLE,
            reject_waterlogged=True, face_fallback=False, cache=ray_cache,
        ):
            return {}
        through_cover = True
    block = _observed_block(ex, pos, force=force)
    if not _block_matches(block, names):
        return {}
    if through_cover and force and block.get("diggable") is not False and block.get("harvest_tool_ok") is not False:
        card_hit("C-1211", "按穿过干燥地被的视线复核，从原站位采钻")
    return block


class DropNotCollected(Replan):
    """挖掘及目标格变化均已确认，唯一未确认的是掉落入包。"""


def mine_block_batch(ex, state, positions, *, block_types, drop, count=1, tool=None, max_blocks=16,
                     skill_name: str = "", keep_equipped_tool=False, allow_ground_cover=False):
    """§3.2、§3.4、§4.2：逐格复核眼距和实收；keep_equipped_tool 禁止自动换掉主手工具。"""
    _bounded(count, 1, 64, "本批采集数量")
    _bounded(max_blocks, 1, 64, "本批采集格数")
    names = {bare(name) for name in ([block_types] if isinstance(block_types, str) else block_types)}
    names -= _UNSAFE_SUPPORT
    if not names:
        raise Replan("缺少可采集的安全方块类型")
    drop = bare(drop)
    inv = state.refresh_inventory(ex.client)
    initial = state.count(drop)
    if tool is not None and state.count(bare(tool)) < 1:
        raise Replan(f"缺少采收工具 {tool}")
    candidates = dict.fromkeys(_cell(pos) for pos in islice(positions, max_blocks))
    cache = voxel_cache_for(state)
    dim = _state_dim(state)
    equipped = tool is None
    last_dig_error: Replan | None = None
    for pos in candidates:
        if skill_name and cache.is_unreachable(skill_name, pos, dimension=dim):
            continue
        block = _local_mine_target(ex, state, pos, names, force=equipped, allow_ground_cover=allow_ground_cover)
        if not block:
            continue
        if not equipped:
            yield from equip_item(ex, state, tool)
            inv = state.inventory
            equipped = True
            # §3.4 harvest_tool_ok describes the currently held item, not the block alone.
            block = _local_mine_target(ex, state, pos, names, force=True, allow_ground_cover=allow_ground_cover)
            if not block:
                continue
        if block.get("diggable") is False or block.get("harvest_tool_ok") is False:
            raise Replan(f"无法安全采收 {pos} 的 {block['name']}，请换工具或矿点")
        before = state.count(drop)
        held_before = bare(_slot_item(inv, "hand").get("name"))
        scope = state.world_scope()
        hp, last_hurt = state.hp, state.last_hurt_at
        try:
            if keep_equipped_tool:
                receipt = ex.dig(list(pos), collect=True, tool="hand", stop_on=("hurt", "death"))
            else:
                receipt = ex.dig(list(pos), collect=True, stop_on=("hurt", "death"))
        except Replan as exc:
            # §4.2 / §8 1.3.10 ①：斜下方挖掘可能先走近，失败后也须刷新站位与背包。
            state.refresh_status(ex.client, max_age_s=0)
            inv = state.refresh_inventory(ex.client)
            code, extra = failure(exc)
            if code in {"dig_unconfirmed", "out_of_reach", "protected_region"}:
                last_dig_error = exc
                yield rec("dig", pos=list(pos), error_code=code, error=extra)
                continue
            raise
        cache.invalidate(pos, dimension=_state_dim(state))
        yield rec("dig", receipt, pos=list(pos))
        if cause := receipt.get("interrupted_by"):
            raise Replan(f"挖掘中断：{cause}") from ApiError("interrupted", extra=receipt)
        status = state.refresh_status(ex.client, max_age_s=0)
        if state.world_scope() != scope or status.get("alive") is False or status.get("ready") is False:
            raise Replan("挖掘后维度或生存状态变化，请重新观察")
        if state.hp < hp or state.last_hurt_at > last_hurt:
            raise Replan("挖掘后检测到受击，停止采收")
        inv = state.refresh_inventory(ex.client)
        after, warning = state.count(drop), receipt.get("warning")
        if warning or after <= before:
            if drop not in names and _has_silk_touch(_slot_item(inv, "hand")):
                raise Replan(f"挖掘后未收到 {drop}：手持工具带有 silk_touch（精准采集），请换无精准采集的工具")
            if held_before and not _equip_matches(_slot_item(inv, "hand"), held_before, None):
                raise Replan("挖掘后手持工具已变化或损坏，请重新装备")
        names_after = section_names(ex.client, (pos,), dimension=dim, force=True,
                                    reason="挖掘后用区块段复核目标身份变化")
        remaining = names_after.get(pos)
        if not remaining or remaining == OCCLUDED:
            remaining = bare(_observed_block(ex, pos, force=True).get("name"))
        if not remaining or remaining == bare(block.get("name")):
            raise Replan(f"挖掘后未确认目标格 {pos} 已发生改变")
        if warning:
            raise Replan(f"挖掘后背包未确认安全采收 {drop}，检查工具：{warning}")
        if after <= before:
            raise DropNotCollected(f"挖掘后背包未确认增加 {drop}，检查掉落位置")
        if after >= initial + count:
            return after - initial
    if last_dig_error is not None:
        code, extra = failure(last_dig_error)
        raise Replan(
            f"近处矿点挖掘未获服务端确认或不可触达（{code}，eye_dist={extra.get('eye_dist')}）"
        ) from last_dig_error
    raise EnvBlocked(f"已观察的近处矿点不足以采齐 {count} 个 {drop}",
                     missing_predicate=f"reachable_blocks:{drop}",
                     searched_volume=f"近处 5 格、至多 {max_blocks} 个观测候选",
                     wake_on="chunk_moved")


def _drop_name(entity):
    item = entity.get("item")
    if not isinstance(item, str):
        return ""
    name, sep, count = item.rpartition("x")
    return bare(name if sep and count.isascii() and count.isdigit() and int(count) > 0 else item)


_DROP_MAX_FALL = 3


def _drop_landing(ex, pos, *, names, dimension):
    """Find the first dry stance below the drop, without projecting through a barrier."""
    x, y, z = _cell(pos)
    if names is None:
        names = {}
    for height in range(y, y - _DROP_MAX_FALL - 1, -1):
        cell = (x, height, z)
        name = _support_name(ex, cell, names, dimension=dimension, opaque=True)
        if name not in _PASSABLE:
            break
        if name in PASSABLE_COVER:
            block = _observed_block(ex, cell)
            if (bare(block.get("name")) not in _PASSABLE
                    or (block.get("properties") or {}).get("waterlogged") in (True, "true")):
                break
        if height < y and _standable_cell(ex, cell, names=names):
            return (x + 0.5, height, z + 0.5)
    return None


def _drop_stance_cells(entities, attempted, item):
    for entity in entities:
        if not isinstance(entity, dict) or entity.get("id") in attempted or _drop_name(entity) != item:
            continue
        try:
            x, y, z = _cell(entity["pos"])
            for height in range(y - _DROP_MAX_FALL - 1, y + 2):
                yield x, height, z
        except (KeyError, Replan):
            # Let the actual candidate walk retain its normal validation order.
            continue


class DropPickupUnconfirmed(Replan):
    """尝试靠近现场掉落物后，背包未确认收齐。"""


def collect_drops(ex, state, item, count=1, *, radius=8, max_targets=4, observed=None, walk_to_drop=None):
    """§3.2、§3.5、§4.1：局部拾取，返回实收量；walk_to_drop 自行验证并执行整条干路。"""
    _bounded(count, 1, 64, "本批拾取数量")
    _bounded(radius, 1, 16, "掉落物搜索半径")
    _bounded(max_targets, 1, 8, "掉落物移动预算")
    item = bare(item)
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    initial = state.count(item)
    gained = 0
    attempted = set()
    for _ in range(max_targets):
        if observed is None:
            scan = scan_entities(ex, state, "item", radius=radius)
            if scan.get("ready") is False:
                raise Replan(f"世界加载尚未就绪（not_ready），暂无法扫描 {item} 掉落物")
            candidates = scan["entities"]
        else:
            candidates = observed
        names = None
        dim = _state_dim(state)
        if walk_to_drop is None and isinstance(candidates, (list, tuple)):
            names = _support_snapshot(ex, _drop_stance_cells(candidates, attempted, item), dimension=dim)
        for target in candidates:
            if target["id"] in attempted or _drop_name(target) != item:
                continue
            pos = target["pos"]
            if walk_to_drop is not None:
                break
            landing = None
            if not _standable_cell(ex, pos, names=names):
                landing = _drop_landing(ex, pos, names=names, dimension=dim)
                if landing is None:
                    continue
            break
        else:
            break
        attempted.add(target["id"])
        if walk_to_drop is not None:
            yield from walk_to_drop(pos)
        elif landing is not None:
            def check_start(status):
                if not _grounded(ex, status):
                    raise Replan("尝试拾取前未确认安全落脚")

            # Move to the checked ground, not to the still-airborne entity.
            card_hit("C-538", "半空掉落物改走下方已确认的干燥落脚格")
            try:
                yield from move_local(ex, state, landing, rng=0.5, max_distance=radius,
                                      require_move=True, retries=0, stop_on=("hurt", "death"),
                                      check_start=check_start)
            except LocalMoveMiss:
                pass  # A failed move can still pick the item up en route.
            else:
                time.sleep(0.2)
        elif observed is None:
            try:
                # §4.1: range < 1 微调到目标；普通 GoalNear 可能停在拾取范围外。
                yield from move_local(ex, state, pos, rng=0.5, max_distance=radius, require_move=True)
            except Replan as exc:
                code, extra = failure(exc)
                if code not in ("path_not_found", "unreachable") or "抢占" in str(exc):
                    raise
                yield rec("move_to", pos=pos, error_code=code, error=extra)
        else:
            try:
                yield from move_local(ex, state, pos, max_distance=radius,
                                      entity_id=target["id"], retries=0)
            except LocalMoveMiss:
                pass  # 即使寻路失败或实体消失，也可能在途中已经拾取。
        # move_to 不会使运行时背包缓存失效，必须显式刷新再核对实际拾取。
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        gained = state.count(item) - initial
        if gained >= count:
            return gained
    if observed is not None:
        return gained
    if attempted:
        raise DropPickupUnconfirmed(f"向 {item} 掉落物移动后未确认拾齐 {count} 个，重新观察后再选点")
    raise EnvBlocked(f"未观察到可局部拾取的 {item} 掉落物",
                     missing_predicate=f"visible_drop:{item}",
                     searched_volume=f"半径 {radius} 格、最多 40 个实体",
                     wake_on="chunk_moved")
