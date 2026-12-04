"""Stage 2 Wave 2 试炼密室与朝向放置 L2 原语（3 项）+ L3 技能（5 项）。"""
from __future__ import annotations

import math
from collections.abc import Callable, Generator, Mapping, Sequence
from functools import partial
from time import monotonic, sleep

from ..cardhit import card_hit
from ..runtime import RECENT_MOVE_STALL_S, EnvBlocked, Executor, Replan, State
from .base import Param, Skill, rec
from .buried_landmark import access_route, filter_buried_hits, is_buried
from .encounter import combat_melee
from .enchant import _craft_plan
from .entity_search import search_entities
from .field import DropPickupUnconfirmed, collect_drops, equip_item, place_block, scan_blocks, scan_entities
from .interaction import _clear_posture, use_item_on
from .items import AIR, STONE_OR_BETTER_PICKS, SkillTerrain, bare, stack_remaining_durability, standing_cells
from .landmark_nav import (
    LandmarkRouteBlocked, LandmarkTravelPaused, goto_known_landmark_or_biome, landmark_travel_ready,
    pending_landmark_route,
    select_landmark_anchor, walk_to_landmark_anchor,
)
from .night_shelter import _hostile_dist, is_night_shelter_window
from .observations import observe_block, refresh_inventory
from .reach_check import move_or_fallback
from .recipes import RECIPES, WOODEN_SLAB_PLANKS, _ingredient_items, _table_position, craft_item_verified, craft_recipe
from .registry import register
from .sightline import (
    DIG_EYE_REACH,
    ENTITY_EYE_REACH,
    STATION_EYE_REACH,
    block_cell,
    can_reach_block,
    eye_to_block_dist,
    eye_to_point_dist,
)
from .t_common import (
    approach_entity,
    cell_overlaps as _overlaps_player,
    cell_point as _pt,
    chunk_env_blocked as _env_blocked,
    find_retreat,
    gate_ready,
    inv_dict_entries,
    pick_melee,
    place_station_cell,
    raw_skill_dim as _dim,
    require_scan_ready as _ready_scan,
)
from .voxel_cache import voxel_cache_for
from .workstations import TempStationUnavailable, temp_station
from .world_memo import memo_for

_place_cell = partial(place_station_cell, dimension_of=_dim, record_station=False)

_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_OFFSETS_6 = ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0))
_FACING_DELTA = {"north": (0, 0, -1), "south": (0, 0, 1), "east": (1, 0, 0), "west": (-1, 0, 0)}
_DELTA_FACING = {v: k for k, v in _FACING_DELTA.items()}
_TRIAL_HOSTILES = ("breeze", "bogged", "skeleton", "stray", "zombie", "husk", "spider", "cave_spider", "slime", "silverfish")
_AXES = ("netherite_axe", "diamond_axe", "iron_axe", "copper_axe", "stone_axe", "golden_axe", "wooden_axe")
_BOOKS = ("book", "enchanted_book", "writable_book", "written_book")
_UNWAXED_OX_BULBS = ("exposed_copper_bulb", "weathered_copper_bulb", "oxidized_copper_bulb")
_ALL_OX_BULBS = _UNWAXED_OX_BULBS + tuple(f"waxed_{b}" for b in _UNWAXED_OX_BULBS)
_OX_STAGE = {"copper_bulb": 0, "exposed_copper_bulb": 1, "weathered_copper_bulb": 2, "oxidized_copper_bulb": 3}
_TRIAL_CHAMBERS = "trial_chambers"
_PALE_GARDEN = "pale_garden"

def _is_lit(blk: dict) -> bool: return (blk.get("properties") or {}).get("lit") in (True, "true")
def _pick_axe(state: State) -> str | None: return next((a for a in _AXES if state.count(a) >= 1), None)
def _has_silk_val(obj: object) -> bool:
    if isinstance(obj, str): return bare(obj) == "silk_touch"
    if isinstance(obj, Mapping):
        if bare(obj.get("name") or obj.get("id")) == "silk_touch":
            lvl = obj.get("level", obj.get("lvl", 1))
            return isinstance(lvl, int) and not isinstance(lvl, bool) and lvl > 0
        return any((bare(k) == "silk_touch" and ((isinstance(v, int) and not isinstance(v, bool) and v > 0) or v is True))
                   or (bare(k) in ("enchantments", "levels") and _has_silk_val(v)) for k, v in obj.items())
    return isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray)) and any(_has_silk_val(el) for el in obj)
def _find_silk_tool(state: State) -> str | None:
    return next((n for r in inv_dict_entries(state) if (n := bare(r.get("name"))) and n not in ("book", "enchanted_book")
                 and state.count(n) >= 1 and (_has_silk_val(r.get("enchantments")) or _has_silk_val(r.get("components")))), None)
def _has_landmark_context(state: State, kind: str) -> bool:
    cur_biome = bare((state.st or {}).get("biome")).strip().lower()
    alts = [a.strip().lower() for a in kind.split("|") if a.strip()]
    if cur_biome and any(cur_biome == a or cur_biome.startswith(f"{a}_") or cur_biome.endswith(f"_{a}") for a in alts):
        return True
    memo = memo_for(state)
    dim = _dim(state)
    pos_fn = getattr(memo, "biome_or_landmark_positions", None)
    if callable(pos_fn) and pos_fn(kind, dimension=dim):
        return True
    return any(memo.has_landmark(a, dimension=dim) for a in alts)


def _has_trial_pick(state: State) -> bool:
    for row in inv_dict_entries(state):
        if row.get("count", 0) > 0 and bare(row.get("name")) in STONE_OR_BETTER_PICKS:
            left = stack_remaining_durability(row)
            if left is None or left > 0:
                return True
    return False


def _needs_trial_excavation(state: State) -> bool:
    st = state.st
    # Include nearby anchors: a local chamber fingerprint is not a buried approach.
    anchor = select_landmark_anchor(state, st, _TRIAL_CHAMBERS, min_dist=0)
    return bool(anchor and anchor[0] == "overworld" and is_buried(_TRIAL_CHAMBERS, st, anchor[1])
                and access_route(state, block_cell(st["pos"]), _TRIAL_CHAMBERS, anchor[1]) is None)


def _missing_trial_entry_pick(state: State) -> str:
    if not _has_trial_pick(state) and _needs_trial_excavation(state):
        card_hit("C-871", "试炼密室无完整入口且缺少可用石镐，暂不派发")
        return "开凿试炼密室入口需要可用的石镐或更好的镐"
    return ""


def _allow_trial_excavation(state: State, landmark: str) -> bool:
    if landmark != _TRIAL_CHAMBERS or not _has_trial_pick(state):
        return False
    if _needs_trial_excavation(state):
        card_hit("C-871", "地标 trial_chambers 启用地下通路开凿")
    return True


def _req_blks_or_landmark(
    ex: Executor, state: State, types, radius: int, msg: str, pred: str, landmark: str, *,
    skill_name: str = "", try_alternate_anchors: bool = False, limit: int = 12,
    resume_key: str | None = None,
) -> Generator[dict, None, list[dict]]:
    def nearby():
        hits = _ready_scan(scan_blocks(ex, state, types, radius=radius, limit=limit, skill_name=skill_name))["blocks"]
        if landmark == _PALE_GARDEN:
            _require_pale_garden_day(state.st)
        return filter_buried_hits(state.st, landmark, hits)

    pale_travel = landmark == _PALE_GARDEN and try_alternate_anchors
    if not (pale_travel and pending_landmark_route(state, resume_key, landmark)):
        if blocks := nearby():
            return blocks
    if pale_travel:
        if blocks := (yield from _scan_pale_garden_anchors(ex, state, nearby, resume_key=resume_key)):
            return blocks
    elif (yield from goto_known_landmark_or_biome(
        ex, state, landmark, try_alternate_anchors=try_alternate_anchors,
        allow_excavate=_allow_trial_excavation(state, landmark),
    )) and (blocks := nearby()):
        return blocks
    raise _env_blocked(msg, pred, f"半径 {radius} 格")

def _req_ents_or_landmark(ex: Executor, state: State, types, radius: int, msg: str, pred: str, landmark: str) -> Generator[dict, None, list[dict]]:
    def nearby(hits, _radius):
        local_hits = filter_buried_hits(state.st, landmark, hits)
        if len(local_hits) < len(hits):
            card_hit("C-871", "隔层旋风人不再作为直接行走目标")
        return local_hits

    return (yield from search_entities(
        ex, state, types, radius, msg, pred, landmarks=landmark, select=nearby,
        allow_excavate=lambda: _allow_trial_excavation(state, landmark),
    ))

def _pick_switch_craft(state: State) -> str | None:
    if state.count("stick") >= 1 and state.count("cobblestone") >= 1: return "lever"
    if state.count("stone") >= 1: return "stone_button"
    for r in inv_dict_entries(state):
        if (n := bare(r.get("name"))).endswith("_planks") and state.count(n) >= 1:
            return f"{n.removesuffix('_planks')}_button"
    return None

def _find_place_cell(ex: Executor, st: dict, radius: int = 3) -> tuple[int, int, int] | None:
    ox, oy, oz = block_cell(st["pos"])
    cells = [(ox + dx, oy + dy, oz + dz) for dy in (0, -1, 1) for dx in range(-radius, radius + 1)
             for dz in range(-radius, radius + 1) if not _overlaps_player((ox + dx, oy + dy, oz + dz), st["pos"])]
    terrain = SkillTerrain(ex, ((x, y + dy, z) for x, y, z in cells for dy in (0, -1)))
    cands = [c for c in cells if terrain.is_air(c) and terrain.is_floor((c[0], c[1] - 1, c[2]))
             and can_reach_block(ex, st, c, reach=DIG_EYE_REACH)]
    if terrain.used_section:
        card_hit("C-489", "试炼放置点使用分节地形筛选")
    return min(cands, key=lambda c: eye_to_block_dist(st, c)) if cands else None

def _craft_item(ex: Executor, state: State, item: str, *, err_msg: str | None = None) -> Generator[dict, None, None]:
    if not (yield from craft_item_verified(ex, state, item)):
        raise Replan(err_msg or f"合成 {item} 后背包数量未增加")

def _dig_pale_garden_block(
    ex: Executor, state: State, cell: tuple[int, int, int], *, tool: str | None = None,
) -> Generator[dict, None, None]:
    st = yield from _approach_block(ex, state, cell, reach=DIG_EYE_REACH)
    if tool is not None:
        yield from equip_item(ex, state, tool, "hand")
        st = state.refresh_status(ex.client, max_age_s=0)
        if not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
            st = yield from _approach_block(ex, state, cell, reach=DIG_EYE_REACH)
    _require_pale_garden_day(st)
    receipt = ex.dig(list(cell), collect=True)
    voxel_cache_for(state).invalidate(cell, dimension=_dim(state))
    yield rec("dig", receipt, pos=list(cell))
    refresh_inventory(ex, state)

def _pick_switch(state: State) -> str | None:
    for item in ("lever", "stone_button"):
        if state.count(item) >= 1: return item
    return next((n for r in (state.inventory or {}).get("items") or ()
                 if isinstance(r, dict) and (n := bare(r.get("name"))).endswith("_button") and state.count(n) >= 1), None)

def _standable_near_block(ex: Executor, target: tuple[int, int, int], origin: Sequence[float], *, reach: float = STATION_EYE_REACH, clear=None, terrain: SkillTerrain | None = None, fallback_reach: float | None = None) -> tuple[int, int, int] | None:
    tx, ty, tz = target
    cells = [(tx + dx, ty + dy, tz + dz) for dy in (0, -1, 1, -2, 2) for dx in range(-3, 4)
             for dz in range(-3, 4) if not (dx == 0 and dz == 0 and abs(dy) <= 1)]
    if terrain is None:
        terrain = SkillTerrain(ex, standing_cells(cells))

    def candidates(max_reach):
        return [c for c in cells if (clear is None or clear(c))
                and terrain.is_standable(c) and can_reach_block(ex, _pt(c), target, reach=max_reach)]

    cands = candidates(reach)
    if not cands and fallback_reach is not None:
        cands = candidates(fallback_reach)
    if cands and terrain.used_section:
        card_hit("C-489", "试炼目标接近站位使用分节地形筛选")
    return min(cands, key=lambda c: math.dist(_pt(c), origin)) if cands else None

def _approach_block(ex: Executor, state: State, target: tuple[int, int, int], *, reach: float = STATION_EYE_REACH) -> Generator[dict, None, dict]:
    st = state.refresh_status(ex.client, max_age_s=0)
    if can_reach_block(ex, st, target, reach=reach) and not _overlaps_player(target, st["pos"]): return st
    cache, dim = voxel_cache_for(state), _dim(state)
    attempted = set()
    cooling = False

    def reachable(now):
        return (not _overlaps_player(target, now["pos"])
                and can_reach_block(ex, now, target, reach=max(reach, DIG_EYE_REACH)))

    for _ in range(2):
        origin = block_cell(st["pos"])

        def available(cell):
            nonlocal cooling
            if cell in attempted:
                return False
            if cache.is_unreachable("trial_block_approach", cell, dimension=dim, stance_cell=origin):
                cooling = True
                return False
            return True

        dest_cell = _standable_near_block(
            ex, target, st["pos"], reach=reach, clear=available,
            fallback_reach=DIG_EYE_REACH if reach < DIG_EYE_REACH else None,
        )
        if dest_cell is None:
            break
        attempted.add(dest_cell)
        moved = yield from move_or_fallback(
            ex, state, _pt(dest_cell), purpose="trial_block_approach", rng=1, allow_edits=False, reached=reachable,
        )
        st = state.snapshot()
        if moved["ok"] and reachable(st):
            return st
        cache.mark_unreachable("trial_block_approach", dest_cell, dimension=dim, stance_cell=origin,
                               ttl_s=RECENT_MOVE_STALL_S)
        card_hit("C-404", "试炼目标接近失败，暂避该站位并尝试备选")
    if not attempted and not cooling:
        raise _env_blocked(f"目标 {list(target)} 附近无安全可达站位", "standable_approach", "目标附近 3 格")
    raise EnvBlocked(f"目标 {list(target)} 附近无安全可达站位", missing_predicate="standable_approach",
                     searched_volume="目标附近 3 格", wake_on="cooldown", retry_after_s=RECENT_MOVE_STALL_S)

def _oriented_candidates(ex: Executor, cell: tuple[int, int, int], origin: Sequence[float], *, want_axis: str | None, max_sides: int) -> list[tuple[int, int, int]]:
    bx, by, bz = cell
    dy_order = (1, 0, -1, -2, 2) if want_axis == "y" else (0, -1, 1, -2, 2)
    sides = [[(bx + dx * r, by + dy, bz + dz * r) for r in (1, 2) for dy in dy_order]
             for dx, dz in _CARDINALS]
    vertical = [(bx + dx, by + dy, bz + dz) for dx, dz in ((0, 0), *_CARDINALS) for dy in (2, 1, -1, -2)
                if not (dx == 0 and dz == 0 and abs(dy) <= 1)] if want_axis == "y" else []
    terrain = SkillTerrain(ex, standing_cells(c for group in (*sides, vertical) for c in group))
    cur_cell, cands, seen = block_cell(origin), [], set()
    for side in sides:
        hit = next((c for c in side if c not in seen and terrain.is_standable(c)
                    and can_reach_block(ex, _pt(c), cell, reach=DIG_EYE_REACH)), None)
        if hit is not None:
            seen.add(hit)
            cands.append(hit)
    if len(cands) < max_sides:
        for cand in vertical:
            if cand not in seen and terrain.is_standable(cand) and can_reach_block(ex, _pt(cand), cell, reach=DIG_EYE_REACH):
                seen.add(cand)
                cands.append(cand)
    if cands and terrain.used_section:
        card_hit("C-489", "定向放置使用分节地形筛选多侧站位")
    cands.sort(key=lambda c: (0 if c == cur_cell else 1, math.dist(_pt(c), origin)))
    return cands[:max_sides]

# ---- L2 原语（不注册）

def place_oriented(ex: Executor, state: State, pos: Sequence[float], item: str, *, want_facing: str | None = None, want_axis: str | None = None, max_sides: int = 4) -> Generator[dict, None, dict]:
    """绕目标格多侧站位放置方块并复核朝向/轴向；错向时挖回换侧重试。"""
    cell, item = block_cell(pos), bare(item)
    refresh_inventory(ex, state)
    if state.count(item) < 1: raise Replan(f"背包缺少要放置的 {item}")
    if not SkillTerrain(ex, (cell,)).is_air(cell): raise Replan(f"放置格 {list(cell)} 非空，无法定向放置 {item}")
    st = state.refresh_status(ex.client, max_age_s=0)
    cands = _oriented_candidates(ex, cell, st["pos"], want_axis=want_axis, max_sides=max(1, int(max_sides)))
    if not cands:
        if not _overlaps_player(cell, st["pos"]) and can_reach_block(ex, st, cell, reach=DIG_EYE_REACH): cands = [block_cell(st["pos"])]
        else: raise Replan(f"放置格 {list(cell)} 周围无可达站位")
    last_facing, last_axis = None, None
    for idx, cand in enumerate(cands):
        st, dest = state.refresh_status(ex.client, max_age_s=0), list(_pt(cand))
        if block_cell(st["pos"]) != cand and math.dist(st["pos"], dest) > 0.6:
            yield rec("move_to", ex.move_to(pos=dest, rng=1), pos=dest)
            st = state.refresh_status(ex.client, max_age_s=0)
        if _overlaps_player(cell, st["pos"]) or eye_to_block_dist(st, cell) > DIG_EYE_REACH or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH): continue
        refresh_inventory(ex, state)
        if state.count(item) < 1: raise Replan(f"背包缺少要放置的 {item}")
        yield from _place_cell(ex, state, item, cell)
        blk = ex.client.get_block(list(cell))
        if bare(blk.get("name")) in AIR: raise Replan(f"放置 {item} 后 {list(cell)} 仍为空气")
        props = blk.get("properties") or {}
        last_facing, last_axis = props.get("facing"), props.get("axis")
        if (want_facing is None or last_facing == want_facing) and (want_axis is None or last_axis == want_axis): return blk
        if idx < len(cands) - 1:
            dig_r = ex.dig(list(cell), collect=True)
            voxel_cache_for(state).invalidate(cell, dimension=_dim(state))
            yield rec("dig", dig_r, pos=list(cell))
            refresh_inventory(ex, state)
    raise Replan(f"{item} 朝向不匹配：期望 facing={want_facing}/axis={want_axis}，实测 facing={last_facing}/axis={last_axis}")

def power_block_once(ex: Executor, state: State, target_pos: Sequence[float]) -> Generator[dict, None, dict]:
    """在目标相邻空位放置拉杆或按钮并触发一次红石脉冲。"""
    refresh_inventory(ex, state)
    if (sw := _pick_switch(state)) is None: raise Replan("背包缺少拉杆或按钮")
    tcell, st = block_cell(target_pos), state.refresh_status(ex.client, max_age_s=0)
    cells = [(tcell[0] + dx, tcell[1] + dy, tcell[2] + dz) for dx, dy, dz in _OFFSETS_6]

    def pick_adj(cur, reach):
        terrain = SkillTerrain(ex, cells)
        adj = next((c for c in cells if terrain.is_air(c) and not _overlaps_player(c, cur["pos"])
                    and can_reach_block(ex, cur, c, reach=reach)), None)
        if terrain.used_section:
            card_hit("C-489", "红石开关使用分节地形筛选相邻空格")
        return adj

    if (adj := pick_adj(st, STATION_EYE_REACH)) is None:
        st = yield from _approach_block(ex, state, tcell, reach=STATION_EYE_REACH)
        adj = pick_adj(st, DIG_EYE_REACH)
    if adj is None: raise Replan(f"目标 {list(tcell)} 旁无可达空位放置 {sw}")
    yield from _place_cell(ex, state, sw, adj)
    yield rec("interact", ex.interact(pos=list(adj), item=None), pos=list(adj), item=None)
    return {"switch_pos": list(adj), "item": sw, "target": ex.client.get_block(list(tcell)), "switch": ex.client.get_block(list(adj))}

def clear_trial_wave(ex: Executor, state: State, radius: int = 24, max_kills: int = 8, min_hp: float = 10.0) -> Generator[dict, None, int]:
    """清理半径内试炼密室敌对生物，带血量止损与击杀上限。"""
    cleared = 0
    for _ in range(max_kills):
        st = state.refresh_status(ex.client, max_age_s=0)
        if not st.get("alive", True) or float(st.get("health", 20)) < min_hp:
            raise Replan(f"血量低于止损线 {min_hp:.1f}，中止清怪")
        hostiles = [e for e in (_ready_scan(scan_entities(ex, state, _TRIAL_HOSTILES, radius=radius)).get("entities") or ()) if bare(e.get("name")) in _TRIAL_HOSTILES]
        if not hostiles: return cleared
        target = min(hostiles, key=lambda e: eye_to_point_dist(st, e["pos"]))
        refresh_inventory(ex, state)
        if (weapon := pick_melee(state)) is not None:
            yield from equip_item(ex, state, weapon, "hand")
        if eye_to_point_dist(st, target["pos"]) > 4.5:
            dest = [float(target["pos"][0]), float(target["pos"][1]), float(target["pos"][2])]
            yield rec("move_to", ex.move_to(pos=dest, rng=2), pos=dest)
            st = state.refresh_status(ex.client, max_age_s=0)
            if not st.get("alive", True) or float(st.get("health", 20)) < min_hp:
                raise Replan(f"接近敌对生物后血量低于 {min_hp:.1f}，中止清怪")
        if (retreat := find_retreat(ex, st, target["pos"])) is None: raise Replan("近战清怪缺少同高安全退路格")
        yield from combat_melee(ex, state, target, retreat_pos=retreat, radius=min(16, radius))
        cleared += 1
    return cleared

# ---- L3 注册技能

class _TrialSkill(Skill):
    verified, _done_msg, _delta_keys = "offline", "未确认技能完成", ()
    def _begin(self, ex: Executor, state: State) -> dict:
        self._done = False
        refresh_inventory(ex, state)
        st = state.refresh_status(ex.client, max_age_s=0)
        if reason := self.blocked(state): raise Replan(reason)
        return st
    def run(self, ex: Executor, state: State):
        try: yield from self._run(ex, state)
        finally:
            if any(state.st.get(k) for k in ("sneaking", "blocking", "jumping")):
                _clear_posture(ex, state, sneak=False, shield=False, jump=False)
    def _run(self, ex: Executor, state: State): raise NotImplementedError
    def verify_done(self, state: State, before_counts: dict | None = None) -> str:
        ok = getattr(self, "_done", False) or (bool(before_counts) and any(state.count(k) < before_counts.get(k, 0) for k in self._delta_keys))
        return "" if ok else self._done_msg

@register
class UnlockTrialVault(_TrialSkill):
    name, goal, description = "unlock_trial_vault", "t2:under_lock_and_key", "前往试炼密室清怪/刷钥匙并用试炼钥匙开启宝库"
    verified = "live"
    params = {"radius": Param(int, "搜索宝库半径", default=32, min=8, max=64), "clear_wave": Param(bool, "解锁前清试炼怪", default=True)}
    _done_msg, _delta_keys = "未确认试炼宝库解锁", ("trial_key", "ominous_trial_key")
    @classmethod
    def blocked(cls, state: State) -> str:
        has_key = state.count("trial_key") >= 1 or state.count("ominous_trial_key") >= 1
        can_farm = state.hp >= 10 and pick_melee(state) is not None and _has_landmark_context(state, _TRIAL_CHAMBERS)
        return (gate_ready(state, has_key or can_farm, "背包缺少试炼钥匙（trial_key / ominous_trial_key），且未具备试炼密室清笼条件")
                or _missing_trial_entry_pick(state))
    def _farm_trial_key(self, ex: Executor, state: State, radius: int) -> Generator[dict, None, None]:
        st = state.refresh_status(ex.client, max_age_s=0)
        if not st.get("alive", True) or float(st.get("health", 20)) < 10.0 or pick_melee(state) is None:
            raise Replan("背包缺少试炼钥匙，且血量或近战武器不足以安全刷取试炼刷怪笼")
        spawners = yield from _req_blks_or_landmark(ex, state, "trial_spawner", radius, f"半径 {radius} 格内未发现试炼刷怪笼，无法刷取试炼钥匙", "visible_block:trial_spawner", _TRIAL_CHAMBERS, skill_name=self.name)
        st = state.refresh_status(ex.client, max_age_s=0)
        spos = block_cell(min(spawners, key=lambda b: eye_to_block_dist(st, b["pos"]))["pos"])
        yield from _approach_block(ex, state, spos, reach=DIG_EYE_REACH)
        yield from clear_trial_wave(ex, state, radius=min(radius, 24), max_kills=8, min_hp=10.0)
        refresh_inventory(ex, state)
        if state.count("trial_key") < 1 and state.count("ominous_trial_key") < 1:
            try:
                yield from collect_drops(ex, state, "trial_key", count=1, radius=12)
            except (EnvBlocked, Replan):
                pass
            refresh_inventory(ex, state)
        if state.count("trial_key") < 1 and state.count("ominous_trial_key") < 1:
            raise _env_blocked("清理试炼刷怪笼波次后未获得试炼钥匙（trial_key）", "item:trial_key", f"半径 {radius} 格")
    def _run(self, ex: Executor, state: State):
        st, radius, clear_wave = self._begin(ex, state), self.args["radius"], self.args["clear_wave"]
        if state.count("trial_key") < 1 and state.count("ominous_trial_key") < 1:
            yield from self._farm_trial_key(ex, state, radius)
        blocks = yield from _req_blks_or_landmark(ex, state, "vault", radius, f"半径 {radius} 格内未发现试炼宝库", "visible_block:vault", _TRIAL_CHAMBERS, skill_name=self.name)
        st = state.refresh_status(ex.client, max_age_s=0)
        vault = min(blocks, key=lambda b: (1 if (b.get("properties") or {}).get("vault_state") == "inactive" else 0, eye_to_block_dist(st, b["pos"])))
        vpos = block_cell(vault["pos"])
        if clear_wave and any(bare(e.get("name")) in _TRIAL_HOSTILES for e in (scan_entities(ex, state, _TRIAL_HOSTILES, radius=min(16, radius)).get("entities") or ())):
            yield from clear_trial_wave(ex, state, radius=min(radius, 24), max_kills=8)
        yield from _approach_block(ex, state, vpos, reach=STATION_EYE_REACH)
        refresh_inventory(ex, state)
        vprops = observe_block(ex, list(vpos)).get("properties") or {}
        key = "ominous_trial_key" if (vprops.get("ominous") in (True, "true") and state.count("ominous_trial_key") >= 1) else ("trial_key" if state.count("trial_key") >= 1 else "ominous_trial_key")
        before_k, before_vs = state.count(key), vprops.get("vault_state")
        ev = yield from use_item_on(ex, state, vpos, key)
        after_vs = ((ev["after"].get("block") or {}).get("properties") or {}).get("vault_state")
        if state.count(key) >= before_k and after_vs == before_vs and ev["receipt"].get("changed") is not True:
            raise Replan("解锁宝库后未确认钥匙消耗或宝库状态变化")
        self._done = True

@register
class WindChargeBounce(_TrialSkill):
    name, goal, description = "wind_charge_bounce", "t2:who_needs_rockets", "备齐或合成风弹后向脚下发射确认垂直弹跳达标"
    verified = "live"
    params = {"target_dy": Param(int, "目标弹跳高度", default=7, min=7, max=16)}
    _done_msg, _delta_keys = "未确认风弹弹跳达到目标高度", ("wind_charge",)
    @classmethod
    def blocked(cls, state: State) -> str:
        if not state.ready: return "世界尚未就绪（ready=false）"
        if state.hp < 10: return f"生命值过低（{state.hp:.1f} < 10）"
        if state.count("wind_charge") >= 1 or state.count("breeze_rod") >= 1:
            return ""  # 能就地弹跳；只有实测净空不足才需要寻路。
        if pick_melee(state) is None or not _has_landmark_context(state, _TRIAL_CHAMBERS):
            return "背包缺少风弹（wind_charge）或旋风棒（breeze_rod），且未具备试炼密室击杀旋风人条件"
        return _missing_trial_entry_pick(state)
    def _ensure_wind_charge(self, ex: Executor, state: State) -> Generator[dict, None, None]:
        if state.count("wind_charge") >= 1: return
        if state.count("breeze_rod") < 1:
            weapon = pick_melee(state)
            if weapon is None: raise Replan("背包缺少风弹/旋风棒且无近战武器击杀旋风人")
            breezes = yield from _req_ents_or_landmark(ex, state, "breeze", 32, "半径 32 格内未发现旋风人（breeze），无法获取旋风棒", "visible_entity:breeze", _TRIAL_CHAMBERS)
            st = state.refresh_status(ex.client, max_age_s=0)
            breeze = min(breezes, key=lambda e: eye_to_point_dist(st, e["pos"]))
            yield from equip_item(ex, state, weapon, "hand")
            distance = eye_to_point_dist(st, breeze["pos"])
            if distance > 32:
                st = yield from approach_entity(ex, state, breeze, stand_radius=2, wide=True)
            elif distance > ENTITY_EYE_REACH:
                dest = [float(breeze["pos"][0]), float(breeze["pos"][1]), float(breeze["pos"][2])]
                yield rec("move_to", ex.move_to(pos=dest, rng=2), pos=dest)
                st = state.refresh_status(ex.client, max_age_s=0)
            if not st.get("alive", True) or float(st.get("health", 20)) < 10.0:
                raise Replan("接近旋风人后血量低于 10.0，中止战斗")
            if (retreat := find_retreat(ex, st, breeze["pos"])) is None:
                raise Replan("击杀旋风人缺少同高安全退路格")
            yield from combat_melee(ex, state, breeze, retreat_pos=retreat, radius=16)
            refresh_inventory(ex, state)
            if state.count("breeze_rod") < 1 and state.count("wind_charge") < 1:
                try:
                    yield from collect_drops(ex, state, "breeze_rod", count=1, radius=12)
                except (EnvBlocked, Replan):
                    pass
                refresh_inventory(ex, state)
            if state.count("breeze_rod") < 1 and state.count("wind_charge") < 1:
                raise _env_blocked("击杀旋风人后未获得旋风棒（breeze_rod）", "item:breeze_rod", "半径 12 格掉落物")
        if state.count("wind_charge") < 1 and state.count("breeze_rod") >= 1:
            yield from _craft_item(ex, state, "wind_charge", err_msg="用旋风棒合成风弹后背包未确认增加 wind_charge")
    def _run(self, ex: Executor, state: State):
        st, target_dy = self._begin(ex, state), self.args["target_dy"]
        if state.count("wind_charge") < 1:
            yield from self._ensure_wind_charge(ex, state)
            st = state.refresh_status(ex.client, max_age_s=0)

        def clear_above(pos):
            cx, cy, cz = block_cell(pos)
            cells = [(cx, cy + dy, cz) for dy in range(1, target_dy + 3)]
            terrain = SkillTerrain(ex, cells)
            clear = all(terrain.is_air(c) for c in cells)
            if terrain.used_section:
                card_hit("C-489", "风弹弹跳使用分节地形复核头顶净空")
            return clear

        if not clear_above(st["pos"]):
            if reason := _missing_trial_entry_pick(state):
                raise EnvBlocked(reason, missing_predicate="buried_access:trial_chambers",
                                 searched_volume="当前站位上方和试炼地标台账", wake_on="cell_or_inventory_changed")
            if (yield from goto_known_landmark_or_biome(
                ex, state, _TRIAL_CHAMBERS, allow_excavate=_allow_trial_excavation(state, _TRIAL_CHAMBERS),
            )):
                st = state.refresh_status(ex.client, max_age_s=0)
            if not clear_above(st["pos"]):
                raise Replan(f"头顶净空不足 {target_dy + 2} 格，无法安全风弹弹跳")
        x, start_y, z = float(st["pos"][0]), float(st["pos"][1]), float(st["pos"][2])
        aim = [x, start_y - 0.5, z]
        yield rec("use_item", ex.use_item("wind_charge", target={"pos": aim}), item="wind_charge", target={"pos": aim})
        max_y = start_y
        for _ in range(5):
            max_y = max(max_y, float(state.refresh_status(ex.client, max_age_s=0)["pos"][1]))
            if max_y - start_y >= target_dy: break
        refresh_inventory(ex, state)
        if max_y - start_y < target_dy: raise Replan(f"风弹弹跳高度不足（{max_y - start_y:.1f} < {target_dy}）")
        self._done = True

@register
class ScrapeLitCopperBulb(_TrialSkill):
    name, goal, description = "scrape_lit_copper_bulb", "t2:lighten_up", "前往试炼密室点亮氧化铜灯并用斧刮除氧化层"
    verified = "live"
    params = {"radius": Param(int, "搜索铜灯半径", default=32, min=8, max=64)}
    _done_msg = "未确认点亮并刮除氧化铜灯"
    @classmethod
    def blocked(cls, state: State) -> str:
        return gate_ready(state, _pick_axe(state) is not None, "背包缺少斧头") or _missing_trial_entry_pick(state)
    def _run(self, ex: Executor, state: State):
        st, radius = self._begin(ex, state), self.args["radius"]
        blocks = yield from _req_blks_or_landmark(ex, state, _ALL_OX_BULBS, radius, f"半径 {radius} 格内未发现氧化铜灯", "visible_block:oxidized_copper_bulb", _TRIAL_CHAMBERS, skill_name=self.name)
        st = state.refresh_status(ex.client, max_age_s=0)
        target = min(blocks, key=lambda b: (1 if bare(b["name"]).startswith("waxed_") else 0, 0 if _is_lit(b) else 1, eye_to_block_dist(st, b["pos"])))
        pos = block_cell(target["pos"])
        yield from _approach_block(ex, state, pos, reach=STATION_EYE_REACH)
        blk = ex.client.get_block(list(pos))
        if not _is_lit(blk):
            refresh_inventory(ex, state)
            if _pick_switch(state) is None and (sw_craft := _pick_switch_craft(state)) is not None:
                yield from _craft_item(ex, state, sw_craft, err_msg=f"合成通电开关 {sw_craft} 失败")
            yield from power_block_once(ex, state, pos)
            blk = ex.client.get_block(list(pos))
            if not _is_lit(blk): raise Replan(f"给铜灯 {list(pos)} 通电后仍未点亮")
        if (axe := _pick_axe(state)) is None: raise Replan("背包缺少斧头")
        if bare(blk.get("name")).startswith("waxed_"):
            yield from use_item_on(ex, state, pos, axe)
            blk = ex.client.get_block(list(pos))
            if bare(blk.get("name")).startswith("waxed_"): raise Replan(f"刮蜡后铜灯 {list(pos)} 仍带蜡")
        before_name = bare(blk.get("name"))
        yield from use_item_on(ex, state, pos, axe)
        after = ex.client.get_block(list(pos))
        after_name = bare(after.get("name"))
        if _OX_STAGE.get(after_name, 99) >= _OX_STAGE.get(before_name, -1) or not _is_lit(after):
            raise Replan(f"刮除氧化层未确认点亮降级（{before_name} -> {after_name}, lit={_is_lit(after)}）")
        self._done = True


def _bookshelf_opening_plan(state):
    required = {"comparator": 1}
    if not any(state.count(book) for book in _BOOKS):
        required["book"] = 1
    return _craft_plan(state, required, {"comparator", "redstone_torch", "book", "paper"})


def bookshelf_opening_stock(state):
    return not _bookshelf_opening_plan(state).missing


def _bookshelf_wood_plan(state):
    if state.count("chiseled_bookshelf"):
        return ()
    planks = {name: state.count(name) for name in _ingredient_items("#planks")}
    slabs_needed = sum(state.count(name) for name in WOODEN_SLAB_PLANKS) < 3
    plank_goal = 9 if slabs_needed else 6
    # First find a matched slab recipe; then fill the remaining mixed-plank deficit.
    logs = {p: (sum(state.count(item) for item in _ingredient_items(RECIPES[p].ingredients[0][0])),
                RECIPES[p].output) for p in planks if p in RECIPES}
    slab = next((name for name, plank in WOODEN_SLAB_PLANKS.items() if planks.get(plank, 0) >= 3), None)
    if slabs_needed and slab is None:
        slab = next((name for name, plank in WOODEN_SLAB_PLANKS.items()
                     if plank in logs and planks[plank] + math.prod(logs[plank]) >= 3), None)
        if slab is None:
            return None
    selected = WOODEN_SLAB_PLANKS[slab] if slabs_needed else None
    steps = []
    total = sum(planks.values())
    for plank in sorted(logs, key=lambda p: p != selected):
        available, output = logs[plank]
        missing = max(plank_goal - total, 3 - planks[plank] if plank == selected else 0)
        gained = min(available, math.ceil(missing / output)) * output if missing > 0 else 0
        if gained:
            steps.append((plank, planks[plank] + gained))
            total += gained
    if total < plank_goal:
        return None
    if slabs_needed:
        steps.append((slab, 3))
    return (*steps, ("chiseled_bookshelf", 1))


def bookshelf_wood_ready(state):
    return _bookshelf_wood_plan(state) is not None


def _bookshelf_craft_plan(state):
    opening = _bookshelf_opening_plan(state)
    if opening.missing:
        missing = "、".join(f"{item} ×{count}" for item, count in opening.missing)
        return [], f"书架试验缺少比较器或书籍材料：{missing}"
    wood = _bookshelf_wood_plan(state)
    if wood is None:
        return [], "缺少制作雕纹书架及同种木台阶的木材"
    return (*opening.steps, *wood), ""


def _craft_bookshelf_parts(ex: Executor, state: State, st: dict, steps):
    reserve = sum(
        count for item, _ in steps for name, count in RECIPES[item].ingredients
        if name == "#planks" or name == WOODEN_SLAB_PLANKS.get(item)
    )
    for item, qty in steps:
        if not RECIPES[item].requires_table:
            yield from craft_recipe(ex, state, item, goal_qty=qty)
    if not any(RECIPES[item].requires_table for item, _ in steps):
        return
    st = state.refresh_status(ex.client, max_age_s=0)

    def craft_at(table):
        card_hit("C-965", "工作台已就位，按库存缺额自合比较器或雕纹书架")
        for item, qty in steps:
            if RECIPES[item].requires_table:
                yield from craft_recipe(ex, state, item, goal_qty=qty, table_pos=table)
                if item == "chiseled_bookshelf":
                    card_hit("C-1254", "木板与木台阶自合雕纹书架，无下界进度依赖")

    yield from temp_station(ex, state, st, work=craft_at, reserve_planks=reserve)


@register
class ReadChiseledBookshelf(_TrialSkill):
    name, goal, description = "read_chiseled_bookshelf", "t2:read_chiseled_bookshelf", "摆放比较器与雕纹书架并放入书籍触发信号"
    verified = "live"
    params = {"radius": Param(int, "搜索或放置半径", default=16, min=4, max=32)}
    _done_msg, _delta_keys = "未确认比较器读取雕纹书架", _BOOKS
    @classmethod
    def blocked(cls, state: State) -> str:
        if not state.ready:
            return "世界尚未就绪（ready=false）"
        return _bookshelf_craft_plan(state)[1]
    def _find_pair(self, ex: Executor, st: dict, radius: int) -> tuple[tuple[int, int, int], str | None] | None:
        ox, oy, oz = block_cell(st["pos"])
        lim, fallback = min(radius, 4), None
        cells = [(ox + dx, oy + dy, oz + dz) for dy in (0, -1, 1) for dx in range(-lim, lim + 1)
                 for dz in range(-lim, lim + 1) if not _overlaps_player((ox + dx, oy + dy, oz + dz), st["pos"])]
        terrain = SkillTerrain(ex, ((x + dx, y + dy, z + dz) for x, y, z in cells
                                    for dx, dz in ((0, 0), *_CARDINALS) for dy in (0, -1)))
        for x, y, z in cells:
            c = (x, y, z)
            if not terrain.is_air(c) or not terrain.is_floor((x, y - 1, z)) or not can_reach_block(ex, st, c, reach=DIG_EYE_REACH):
                continue
            dirs = [(dx, dz) for dx, dz in _CARDINALS
                    if terrain.is_air((x + dx, y, z + dz)) and terrain.is_floor((x + dx, y - 1, z + dz))]
            if len(dirs) == 4:
                fallback = (c, None)
                break
            if dirs and fallback is None:
                fallback = (c, _DELTA_FACING[(dirs[0][0], 0, dirs[0][1])])
        if terrain.used_section:
            card_hit("C-489", "比较器与书架使用分节地形筛选相邻空位")
        return fallback
    def _run(self, ex: Executor, state: State):
        st = self._begin(ex, state)
        steps, reason = _bookshelf_craft_plan(state)
        if reason:
            raise Replan(reason)
        if steps:
            yield from _craft_bookshelf_parts(ex, state, st, steps)
            st = state.refresh_status(ex.client, max_age_s=0)
        if (pair := self._find_pair(ex, st, self.args["radius"])) is None:
            raise _env_blocked("附近缺少相邻两格平整空位摆放比较器与雕纹书架", "clear_pair:comparator_bookshelf", f"半径 {self.args['radius']} 格")
        comp_pos, want_facing = pair
        comp_blk = yield from place_oriented(ex, state, comp_pos, "comparator", want_facing=want_facing)
        facing = (comp_blk.get("properties") or {}).get("facing")
        if facing not in _FACING_DELTA: raise Replan(f"比较器未返回有效朝向 facing={facing!r}")
        dx, dy, dz = _FACING_DELTA[facing]
        shelf_pos = (comp_pos[0] + dx, comp_pos[1] + dy, comp_pos[2] + dz)
        yield from place_oriented(ex, state, shelf_pos, "chiseled_bookshelf")
        yield from _approach_block(ex, state, shelf_pos, reach=STATION_EYE_REACH)
        refresh_inventory(ex, state)
        if (book := next((b for b in _BOOKS if state.count(b) >= 1), None)) is None: raise Replan("背包缺少可放入书架的书籍")
        before_b, before_comp, before_shelf = state.count(book), ex.client.get_block(list(comp_pos)), ex.client.get_block(list(shelf_pos))
        ev = yield from use_item_on(ex, state, shelf_pos, book)
        after_comp, after_shelf = ex.client.get_block(list(comp_pos)), ev["after"].get("block") or ex.client.get_block(list(shelf_pos))
        if not (state.count(book) < before_b or after_shelf.get("properties") != before_shelf.get("properties") or after_comp.get("properties") != before_comp.get("properties") or ev["receipt"].get("changed") is True):
            raise Replan("放入书籍后未确认消耗或书架/比较器状态更新")
        self._done = True


def _require_pale_garden_day(st: dict) -> None:
    if is_night_shelter_window(st):
        card_hit("C-702", "夜间暂缓苍白之园采集，等白天再入林")
        raise EnvBlocked(
            "夜间暂缓在苍白之园采集嘎枝之心或原木",
            missing_predicate="daylight:pale_garden", searched_volume="苍白之园", wake_on="day",
        )


def _settle_pale_garden_travel(
    ex: Executor, state: State, travel_context: tuple, anchor: tuple[int, int, int],
) -> bool:
    # Keep the shared travel gate, including its three-second recent-hurt window.
    deadline = monotonic() + 3.25
    while True:
        st = state.refresh_status(ex.client, max_age_s=0)
        hostile = st.get("nearest_hostile")
        distance = _hostile_dist(hostile, st.get("pos")) if isinstance(hostile, Mapping) else None
        with state._lock:
            intent = state.safety_intent
            if ((state.world_scope(), state.connection_epoch, ex._preempt_epoch) != travel_context
                    or not st.get("alive", True) or st.get("ready") is False or state.hp < 12
                    or state.get_active_escape() or state.get_in_wall() is not None or state.has_contact_fire(st)
                    or (hostile and (distance is None or distance <= 5))
                    or (intent and (intent.get("severity"), intent.get("kind")) != ("soft", "flee"))
                    or eye_to_block_dist(st, anchor) > 64):
                return False
            _require_pale_garden_day(st)
            if landmark_travel_ready(state, st, night=False):
                # A distant flee hint no longer blocks travel; never erase a newer urgent intent.
                if intent:
                    state.set_safety_intent(None)
                return True
        remaining = deadline - monotonic()
        if remaining <= 0:
            return False
        sleep(min(0.25, remaining))


def _scan_pale_garden_anchors(
    ex: Executor, state: State, nearby: Callable[[], list[dict]], *, resume_key: str | None,
) -> Generator[dict, None, list[dict]]:
    retries = 2

    def visit(anchor: tuple[str, tuple[int, int, int]] | None = None) -> Generator[dict, None, bool]:
        nonlocal retries
        while True:
            st = state.refresh_status(ex.client, max_age_s=0)
            _require_pale_garden_day(st)
            context = state.world_scope(), state.connection_epoch, ex._preempt_epoch
            try:
                if anchor is None:
                    return (yield from goto_known_landmark_or_biome(
                        ex, state, _PALE_GARDEN, try_alternate_anchors=True, resume_key=resume_key,
                    ))
                yield from walk_to_landmark_anchor(ex, state, st, anchor[1], label=_PALE_GARDEN, resume_key=resume_key)
                return True
            except LandmarkTravelPaused:
                saved = pending_landmark_route(state, resume_key, _PALE_GARDEN)
                if (not retries or saved is None or eye_to_block_dist(st, saved.anchor) > 64
                        or not _settle_pale_garden_travel(ex, state, context, saved.anchor)):
                    raise
                retries -= 1
                card_hit("C-702", "苍白之园近距地标导航轻险后恢复，续走已保存的航段")

    if (yield from visit()) and (blocks := nearby()):
        return blocks

    # The first goto performs route-failure fallback; from here, scan after each
    # distinct arrival so a reachable but fruitless anchor does not end the search.
    visited = set()
    nearest = select_landmark_anchor(state, state.st, _PALE_GARDEN, min_dist=-1)
    if nearest is not None and eye_to_block_dist(state.st, nearest[1]) <= 8:
        visited.add(nearest[1])
    for _ in range(3):
        anchor = select_landmark_anchor(state, state.st, _PALE_GARDEN, excluded=visited)
        if anchor is None:
            break
        visited.add(anchor[1])
        card_hit("C-702", "苍白之园当前锚点未见材料，前往未冷却的备选锚点复扫")
        try:
            yield from visit(anchor)
        except LandmarkRouteBlocked:
            continue
        if blocks := nearby():
            return blocks
    return []


def _collect_heart_material(ex: Executor, state: State, item: str, before: int) -> Generator[dict, None, bool]:
    if state.count(item) <= before:
        card_hit("C-702", f"嘎枝采集后 {item} 未立即入包，扫描并拾取掉落")
        try:
            yield from collect_drops(ex, state, item, count=1, radius=8, max_targets=3)
        except (EnvBlocked, DropPickupUnconfirmed):
            pass  # A delayed pickup can still show up in the final inventory.
        refresh_inventory(ex, state)
    return state.count(item) > before


@register
class TransplantCreakingHeart(_TrialSkill):
    name, goal, description = "transplant_creaking_heart", "t2:heart_transplanter", "在苍白之园采集或合成嘎枝之心并垂直夹心摆放"
    verified = "live"
    params = {"radius": Param(int, "采集与放置搜索半径", default=24, min=6, max=48)}
    _done_msg, _delta_keys = "未确认嘎枝之心垂直夹心摆放完成", ("creaking_heart",)
    @classmethod
    def blocked(cls, state: State) -> str:
        ready_bag = state.count("creaking_heart") >= 1 and state.count("pale_oak_log") >= 2
        craft_bag = (state.count("resin_block") >= 1 or state.count("resin_clump") >= 9) and state.count("pale_oak_log") >= 4
        return gate_ready(state, ready_bag or craft_bag or _has_landmark_context(state, "pale_garden"),
                          "背包缺少嘎枝之心与 2 个苍白橡木原木，且尚未探明苍白之园（pale_garden）")
    def _harvest_pale_oak_logs(self, ex: Executor, state: State, target_count: int, radius: int) -> Generator[dict, None, None]:
        while state.count("pale_oak_log") < target_count:
            need = target_count - state.count("pale_oak_log")
            logs = yield from _req_blks_or_landmark(
                ex, state, "pale_oak_log", radius, f"半径 {radius} 格内未发现苍白橡木原木（还需 {need} 块）",
                "visible_block:pale_oak_log", _PALE_GARDEN, skill_name=self.name, try_alternate_anchors=True,
                resume_key=self.goal,
            )
            st = state.refresh_status(ex.client, max_age_s=0)
            target = block_cell(min(logs, key=lambda b: eye_to_block_dist(st, b["pos"]))["pos"])
            before = state.count("pale_oak_log")
            yield from _dig_pale_garden_block(ex, state, target, tool=_pick_axe(state))
            if state.count("pale_oak_log") <= before:
                raise Replan("砍伐苍白橡木原木后背包未确认增加 pale_oak_log")

    def _craft_heart(self, ex: Executor, state: State, radius: int) -> Generator[dict, None, None]:
        def craft_at(table):
            for item in ("resin_block", "creaking_heart"):
                result = yield from craft_recipe(ex, state, item, table_pos=table)
                if result["gained"] > 0:
                    card_hit("C-702", f"嘎枝之心配方链合成并入包 {item}")

        # Reserve two logs for the recipe and two for placement, not for making the table.
        reserve = (("pale_oak_log", 4),)
        st = state.refresh_status(ex.client, max_age_s=0)
        try:
            yield from temp_station(ex, state, st, work=craft_at, reserve_inputs=reserve)
        except TempStationUnavailable as err:
            if err.nearby_hostile:
                raise
            try:
                table = yield from _table_position(ex, state)
            except EnvBlocked:
                if not err.missing_supplies or state.count("pale_oak_log") >= 5:
                    raise err from None
                yield from self._harvest_pale_oak_logs(ex, state, 5, radius)
                card_hit("C-702", "无工作台时多采一根苍白原木，保留夹心所需四根")
                st = state.refresh_status(ex.client, max_age_s=0)
                yield from temp_station(ex, state, st, work=craft_at, reserve_inputs=reserve)
            else:
                yield from craft_at(table)

    def _ensure_creaking_heart(self, ex: Executor, state: State, radius: int) -> Generator[dict, None, None]:
        if state.count("creaking_heart") >= 1:
            return
        if state.count("resin_block") < 1:
            silk = _find_silk_tool(state)
            search_radius = max(radius, 48)
            while state.count("resin_clump") < 9:
                sources = yield from _req_blks_or_landmark(
                    ex, state, ("resin_clump", "creaking_heart"), search_radius,
                    f"半径 {search_radius} 格内未发现树脂团或自然嘎枝之心",
                    "visible_block:resin_clump", _PALE_GARDEN, limit=24, skill_name=self.name,
                    try_alternate_anchors=True, resume_key=self.goal,
                )
                st = state.refresh_status(ex.client, max_age_s=0)
                _require_pale_garden_day(st)
                preferred = "creaking_heart" if silk else "resin_clump"
                blk = min(sources, key=lambda b: (b["name"] != preferred, eye_to_block_dist(st, b["pos"])))
                if eye_to_block_dist(st, blk["pos"]) > radius:
                    card_hit("C-702", "扩半径搜到原搜索范围之外的树脂团或嘎枝之心")
                heart = blk["name"] == "creaking_heart"
                tool = (silk or _pick_axe(state)) if heart else None
                drop = "creaking_heart" if heart and silk else "resin_clump"
                before = state.count(drop)
                yield from _dig_pale_garden_block(ex, state, block_cell(blk["pos"]), tool=tool)
                gained = yield from _collect_heart_material(ex, state, drop, before)
                if gained and drop == "creaking_heart":
                    return
                if not gained and drop == "resin_clump":
                    raise Replan("采集苍白之园树脂团后背包未确认增加 resin_clump")
        yield from self._harvest_pale_oak_logs(ex, state, 4, radius)
        yield from self._craft_heart(ex, state, radius)
    def _find_column(self, ex: Executor, st: dict, radius: int) -> tuple[int, int, int] | None:
        ox, oy, oz = block_cell(st["pos"])
        lim = min(radius, 4)
        # Includes all candidate columns and the floor/body/head of each nearby stance.
        extent = lim + 3
        terrain = SkillTerrain(ex, ((ox + dx, oy + dy, oz + dz) for dy in range(-4, 5)
                                    for dx in range(-extent, extent + 1) for dz in range(-extent, extent + 1)))
        for dy in (0, -1, 1):
            for dx in range(-lim, lim + 1):
                for dz in range(-lim, lim + 1):
                    x, y, z = base = (ox + dx, oy + dy, oz + dz)
                    if _overlaps_player(base, st["pos"]) or not terrain.is_floor((x, y - 1, z)):
                        continue
                    if all(terrain.is_air((x, y + h, z)) for h in (0, 1, 2)) and _standable_near_block(
                        ex, base, st["pos"], reach=DIG_EYE_REACH, terrain=terrain,
                    ) is not None:
                        if terrain.used_section:
                            card_hit("C-489", "嘎枝之心使用分节地形筛选三格净空柱")
                        return base
        return None
    def _run(self, ex: Executor, state: State):
        st, radius = self._begin(ex, state), self.args["radius"]
        if not state.count("creaking_heart") or state.count("pale_oak_log") < 2:
            _require_pale_garden_day(st)
        yield from self._ensure_creaking_heart(ex, state, radius)
        yield from self._harvest_pale_oak_logs(ex, state, 2, radius)
        st = state.refresh_status(ex.client, max_age_s=0)
        if (base := self._find_column(ex, st, radius)) is None:
            raise _env_blocked("附近缺少 3 格垂直空位摆放嘎枝之心", "clear_column_3:creaking_heart", f"半径 {radius} 格")
        bot, mid, top = base, (base[0], base[1] + 1, base[2]), (base[0], base[1] + 2, base[2])
        yield from place_oriented(ex, state, bot, "pale_oak_log", want_axis="y")
        yield from place_oriented(ex, state, mid, "creaking_heart", want_axis="y")
        yield from place_oriented(ex, state, top, "pale_oak_log", want_axis="y")
        checks = ((bot, "pale_oak_log"), (mid, "creaking_heart"), (top, "pale_oak_log"))
        if not all(bare((b := ex.client.get_block(list(p))).get("name")) == name and (b.get("properties") or {}).get("axis") == "y" for p, name in checks):
            raise Replan("摆放后未确认三格竖向苍白橡木-嘎枝之心-苍白橡木结构与 axis=y")
        self._done = True
