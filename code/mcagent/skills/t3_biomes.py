"""Stage 2 Wave 3 群系 T3 技能：1 项 L2 引诱原语 + 8 项 L3 注册技能（+270 pts）。"""
from __future__ import annotations

import math, sys
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic, time
from weakref import WeakKeyDictionary

from ..client import ApiError, FATAL
from ..cardhit import card_hit
from ..runtime import EnvBlocked, Executor, Replan, State, has_equipped_armor
from .allay_approach import ALLAY_RADIUS, allay_approach_blocked, approach_allay_outpost
from .axolotl_hunt import (
    AXOLOTL_HUNT_RADIUS, AXOLOTL_LANDMARKS, AXOLOTL_RELEASE_RADIUS, axolotl_hunt_blocked, live_axolotl,
)
from .base import Param, Skill, _COOLDOWN, rec
from .buried_landmark import (
    GEODE_MAX_DESCENT, PASSIVE_GEODE_MIN_HP, BuriedTravel,
    blocked_access, buried_access_retry_remaining, buried_work_ready, filter_cave_targets,
)
from .camp_plan import empty_slot_count
from .declutter import drop_junk_in_place
from .deep_dark import (
    CATALYST, KILL_GOAL, deep_dark_target_blocked, entry_block as deep_dark_entry_block,
    mining_context, underground_catalyst_ready, underground_trip,
)
from .encounter import _ARROWS, combat_melee, shoot_projectile
from .entity_search import search_entities
from .field import (DropNotCollected, _grounded, collect_drops, equip_item, mine_block_batch,
                    move_local, place_block, scan_blocks, scan_entities)
from .interaction import _clear_posture, use_item_on
from .items import AIR, PICKAXE_ORDER, STONE_OR_BETTER_PICKS, SkillTerrain, bare, is_clear_space
from .landmark_nav import goto_known_landmark_or_biome
from .mine_return import ensure_crafting_table_ready
from .observations import observe_block, refresh_inventory
from .reach_check import _protected, move_or_fallback
from .recipes import RECIPES, craft_item_verified, craft_recipe, crafting_table_unavailable
from .registry import register
from .sightline import (DIG_EYE_REACH, ENTITY_EYE_REACH, STATION_EYE_REACH, Cell, block_cell,
                        block_center, can_reach_block, can_see_block, eye_to_block_dist, eye_to_point_dist, feet_pos, point3)
from .surface_return import is_underground
from .t_common import (
    _block_approach_cells,
    approach_entity,
    approach_interaction_block as _approach_block,
    cell_overlaps as _overlaps,
    cell_point as _pt,
    chunk_env_blocked as _env_blocked,
    find_place_cell as _find_place_cell,
    find_retreat,
    gate_ready,
    inv_dict_entries as _inv_entries,
    normalized_skill_dim,
    pick_melee,
    raw_skill_dim as _dim,
    require_scan_ready as _ready,
    standable_near as _standable_near,
)
from .voxel_cache import voxel_cache_for
from .workstations import find_known_station, reclaim_field_station, record_placed_station
from .world_memo import WorldResourceMemo, memo_for


def _approach_ent(
    ex: Executor, state: State, ent: Mapping, *, reach: float = ENTITY_EYE_REACH,
) -> Generator[dict, None, dict]:
    st = state.refresh_status(ex.client, max_age_s=0)
    pos = ent["pos"]
    if eye_to_point_dist(st, pos) <= reach:
        return st
    x, y, z = feet_pos(st)
    if abs(pos[1] - y) <= 4 and math.hypot(pos[0] - x, pos[2] - z) <= 8:
        return (yield from approach_entity(ex, state, ent, reach=reach, stand_radius=2))
    if eye_to_point_dist(st, pos) > 32:
        return (yield from approach_entity(ex, state, ent, reach=reach, stand_radius=2, wide=True))
    stand = _standable_near(ex, pos, (x, y, z), 2)
    dest = _pt(stand) if stand is not None else pos
    card_hit("C-940", "远距或高差实体接近改用有界导航，不开凿或垫高")
    result = yield from move_or_fallback(
        ex, state, dest, purpose="biome_entity_approach", rng=2, allow_edits=False,
        max_direct_dy=4, deadline=monotonic() + 8, reached=lambda s: eye_to_point_dist(s, pos) <= reach,
    )
    if not result["ok"]:
        raise result["error"]
    if eye_to_point_dist(state.st, pos) > reach:
        raise Replan("有界接近后实体仍超出眼距")
    return state.st


_AQUATIC_PREY = ("drowned", "guardian", "elder_guardian", "squid", "glow_squid", "cod", "salmon", "pufferfish", "tropical_fish", "tadpole")
_BOAT_WOODS = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak")
_BOATS = tuple(f"{w}_boat" for w in _BOAT_WOODS) + ("bamboo_raft",)
_ALLAY_PREF = ("cobblestone", "dirt", "oak_planks", "stick", "apple", "cookie")
_NON_KILLABLE = frozenset({"player", "item", "experience_orb", "boat", "chest_boat", "minecart", "armor_stand", "allay", "villager", "iron_golem", "wolf", "cat", "axolotl"})
_GEODE = "amethyst_geode"
_CLUSTER = "amethyst_cluster"
_CLUSTER_RADIUS = 16
_CLUSTER_MAX_DY = 6
_GEODE_PREP_MAX_Y = 62
_GEODE_PREP_MAX_PATH = 40

def _biome_health_blocked(state: State) -> str:
    hp = (state.st or {}).get("health")
    hp_crit = float(getattr(getattr(state, "config", None), "hp_crit", 6.0) or 6.0)
    if isinstance(hp, (int, float)) and not isinstance(hp, bool) and float(hp) <= hp_crit:
        return f"残血危急(hp={hp:g}<={hp_crit:g})，暂停高风险群系/结构探索优先回血"
    return ""


_biome_gate = partial(gate_ready, guard=_biome_health_blocked)


def _req_ents(ex: Executor, state: State, types, radius: int, msg: str, pred: str) -> list[dict]:
    ents = _ready(scan_entities(ex, state, types, radius=radius))["entities"]
    if not ents: raise _env_blocked(msg, pred, f"半径 {radius} 格实体")
    return ents
def _req_blks(ex: Executor, state: State, types, radius: int, msg: str, pred: str, skill: str = "",
              *, buried_kind: str | None = None) -> list[dict]:
    blks = _ready(scan_blocks(ex, state, types, radius=radius, limit=8, skill_name=skill))["blocks"]
    if buried_kind is not None:
        blks = filter_cave_targets(ex, state.st, buried_kind, blks)
    if not blks: raise _env_blocked(msg, pred, f"半径 {radius} 格")
    return blks
def _req_ents_or_landmark(ex: Executor, state: State, types, radius: int, msg: str, pred: str, landmark: str) -> Generator[dict, None, list[dict]]:
    return (yield from search_entities(ex, state, types, radius, msg, pred, landmarks=landmark))
def _req_blks_or_landmark(ex: Executor, state: State, types, radius: int, msg: str, pred: str,
                          landmark: str, skill: str = "", *, allow_excavate: bool = False) -> Generator[dict, None, list[dict]]:
    buried_kind = landmark if allow_excavate else None

    def nearby() -> list[dict]:
        return _req_blks(ex, state, types, radius, msg, pred, skill=skill, buried_kind=buried_kind)

    try:
        return nearby()
    except EnvBlocked:
        if not (yield from goto_known_landmark_or_biome(
            ex, state, landmark, allow_excavate=allow_excavate,
            strict_cave_entry=buried_kind is not None,
        )):
            raise
        return nearby()
def _has_bow(state: State) -> bool: return state.count("bow") >= 1 and any(state.count(a) >= 1 for a in _ARROWS)
def _pick_boat(state: State) -> str | None:
    return next((b for b in _BOATS if state.count(b) >= 1), None) or next(
        (n for r in _inv_entries(state) if (n := bare(r.get("name"))) and state.count(n) >= 1 and n.endswith(("_boat", "_raft")) and "chest" not in n), None)
def _wood_log_count(state: State, wood: str) -> int:
    return sum(state.count(n) for n in (f"{wood}_log", f"{wood}_wood", f"stripped_{wood}_log", f"stripped_{wood}_wood"))
def _boat_craft_plan(state: State) -> tuple[str, str] | None:
    for wood in _BOAT_WOODS:
        if state.count(f"{wood}_planks") >= 5:
            return (f"{wood}_boat", f"{wood}_planks")
    if state.count("bamboo_planks") >= 5:
        return ("bamboo_raft", "bamboo_planks")
    for wood in _BOAT_WOODS:
        if state.count(f"{wood}_planks") + _wood_log_count(state, wood) * 4 >= 5:
            return (f"{wood}_boat", f"{wood}_planks")
    if state.count("bamboo_planks") + (state.count("bamboo_block") + state.count("stripped_bamboo_block")) * 2 >= 5:
        return ("bamboo_raft", "bamboo_planks")
    return None
def _can_craft_shears(state: State) -> bool: return state.count("iron_ingot") >= 2
def _can_craft_wolf_armor(state: State) -> bool: return state.count("armadillo_scute") >= 6
def _can_craft_spyglass(state: State) -> bool:
    return all(state.count(item) >= count for item, count in RECIPES["spyglass"].ingredients)


def _cluster_candidate(state: State, cell: tuple[int, int, int]) -> bool:
    feet = block_cell(state.pos)
    return (not _overlaps(cell, state.pos) and not (cell[::2] == feet[::2] and cell[1] < feet[1])
            and not _protected(state, cell))


def _near_cluster_candidate(state: State, cell: Cell) -> bool:
    return abs(cell[1] - state.pos[1]) <= _CLUSTER_MAX_DY and _cluster_candidate(state, cell)


def _geode_route(state: State, memo: WorldResourceMemo) -> tuple[Cell | None, float | None]:
    st = state.st
    x, y, z = block_cell(st["pos"])
    target, nearest, retry = None, math.inf, None
    for cell in memo.landmarks(_GEODE, dimension="overworld"):
        ax, ay, az = cell
        dy = abs(ay - y)
        if dy > GEODE_MAX_DESCENT or abs(ax - x) + dy + abs(az - z) > _GEODE_PREP_MAX_PATH:
            card_hit("C-947", "跳过高差超过 24 格或阶梯路程估计超过 40 格的晶洞锚点")
            continue
        remaining = buried_access_retry_remaining(state, "overworld", _GEODE, cell)
        if remaining > 0:
            retry = remaining if retry is None else min(retry, remaining)
            continue
        if not memo.is_blocked(cell, dimension="overworld", category="landmark"):
            dist = eye_to_block_dist(st, cell)
            if dist < nearest:
                target, nearest = cell, dist
    return target, retry


def _geode_prep_blocked(state: State, memo: WorldResourceMemo | None = None) -> str:
    st = state.st
    if (normalized_skill_dim(state) != "overworld" or not (pos := st.get("pos"))
            or pos[1] >= _GEODE_PREP_MAX_Y or not _geode_pick(state)):
        return "需要在主世界低于 Y=62 的作业区持无精准采集的石级或更好的镐"
    if not buried_work_ready(state, st, min_hp=PASSIVE_GEODE_MIN_HP):
        card_hit("C-947", "晶洞备料前拦截不安全站位、血量或敌情")
        return "晶洞备料站位、血量或敌情不安全"
    if any(_near_cluster_candidate(state, cell) for cell in voxel_cache_for(state).observed_positions(
        {_CLUSTER}, dimension="overworld", origin=pos, radius=_CLUSTER_RADIUS, after=monotonic() - 15.0,
    )):
        return ""
    target, retry = _geode_route(state, memo_for(state) if memo is None else memo)
    if target is not None:
        return ""
    if retry is not None:
        card_hit("C-947", "派发前拦截仍在入口退避期的晶洞")
        return "晶洞入口仍在冷却"
    return "附近没有可短程尝试的晶洞或成熟紫水晶簇"


def _scan_spyglass_clusters(ex: Executor, state: State) -> list[Cell]:
    hits = _ready(scan_blocks(ex, state, _CLUSTER, radius=_CLUSTER_RADIUS, limit=8,
                              skill_name="spyglass_observe"))["blocks"]
    return sorted(
        (cell for hit in hits if _near_cluster_candidate(state, cell := block_cell(hit["pos"]))),
        key=lambda cell: eye_to_block_dist(state.st, cell),
    )


def _gather_spyglass_shard(ex: Executor, state: State) -> Generator[dict, None, None]:
    start = state.st
    cells = _scan_spyglass_clusters(ex, state)
    st = state.st
    travel = BuriedTravel(ex, state, _GEODE, start, min_hp=PASSIVE_GEODE_MIN_HP, check_now=False)
    travel.check(st)
    near = bool(cells)
    if not near:
        anchor, retry = _geode_route(state, memo_for(state))
        if anchor is None:
            if retry is not None:
                raise blocked_access(_GEODE, "晶洞入口仍在冷却", route_failed=False, delay=retry)
            raise _env_blocked("附近未发现成熟紫水晶簇", f"visible_block:{_CLUSTER}", "附近同层 16 格")
        yield from goto_known_landmark_or_biome(
            ex, state, _GEODE, only_anchor=anchor, allow_excavate=True, min_dist=0.0,
        )
        cells = _scan_spyglass_clusters(ex, state)
        st = state.st
        if not cells:
            raise _env_blocked("附近未发现成熟紫水晶簇", f"visible_block:{_CLUSTER}", "晶洞入口附近 16 格")
    travel.require_dry_entry(travel.check(st))

    def reachable(cell) -> bool:
        return _cluster_candidate(state, cell) and can_reach_block(
            ex, st, cell, reach=DIG_EYE_REACH, reject_waterlogged=True, face_fallback=True,
        )

    cell = next((cell for cell in cells if reachable(cell)), None)
    if cell is not None and near:
        card_hit("C-947", "原站位可达成熟紫水晶簇，跳过晶洞导航")
    if cell is None:
        for cell in cells:
            stands = _block_approach_cells(ex, cell, reach=DIG_EYE_REACH, section_hit="区块段筛选紫水晶簇接近站位")
            stand = min((c for c in stands if not (c[::2] == cell[::2] and c[1] > cell[1])),
                        key=lambda c: math.dist(_pt(c), st["pos"]), default=None)
            if stand is not None:
                break
        else:
            raise _env_blocked("成熟紫水晶簇旁没有安全落脚格", "standable_approach", "成熟簇附近 3 格")
        st = yield from move_local(ex, state, _pt(stand), rng=0, max_distance=_CLUSTER_RADIUS + 4,
                                   retries=0, stop_on=("hurt", "death"), check_start=travel.check)
        travel.require_dry_entry(travel.check(st))
        if not reachable(cell):
            raise Replan("接近后仍不能安全触达紫水晶簇")
    state.refresh_inventory(ex.client)
    if empty_slot_count(state) == 0:
        yield from drop_junk_in_place(ex, state, target_slots=1)
        st = state.refresh_status(ex.client, max_age_s=0)
        travel.require_dry_entry(travel.check(st))
        if empty_slot_count(state) == 0 or not reachable(cell):
            raise Replan("采紫水晶簇前未确认可达且有空背包格，保留成熟簇")
        card_hit("C-670", "满包就地腾出碎片空格后继续采成熟簇")
    pick = _geode_pick(state)
    if pick is None:
        raise Replan("开路后没有无精准采集的石级或更好的镐，停止采紫水晶簇")
    try:
        yield from mine_block_batch(ex, state, (cell,), block_types=_CLUSTER, drop="amethyst_shard",
                                    tool=pick, keep_equipped_tool=True)
    except DropNotCollected:
        travel.require_dry_entry(travel.check(state.refresh_status(ex.client, max_age_s=0)))
        refresh_inventory(ex, state)
        if not state.count("amethyst_shard"):
            yield from collect_drops(ex, state, "amethyst_shard", max_targets=1)
    card_hit("C-670", "用镐开采成熟簇并确认紫水晶碎片入包")


def _wolf_has_armor(wolf: Mapping) -> bool: return bool(wolf.get("has_armor") or wolf.get("armor") or wolf.get("wolf_armor"))
def _wolf_armor_full_durability(wolf: Mapping) -> bool:
    if wolf.get("armor_damaged") is False: return True
    if "armor_damage" in wolf and wolf.get("armor_damage") == 0: return True
    dur = wolf.get("armor_durability")
    if isinstance(dur, Sequence) and not isinstance(dur, (str, bytes)) and len(dur) >= 2 and isinstance(dur[0], (int, float)) and isinstance(dur[1], (int, float)):
        return dur[0] >= dur[1]
    if isinstance(dur, Mapping):
        cur, mx = dur.get("current", dur.get("cur")), dur.get("max")
        if isinstance(cur, (int, float)) and isinstance(mx, (int, float)): return cur >= mx
    wa = wolf.get("wolf_armor") if isinstance(wolf.get("wolf_armor"), Mapping) else (wolf.get("armor") if isinstance(wolf.get("armor"), Mapping) else None)
    if isinstance(wa, Mapping):
        if wa.get("damaged") is False: return True
        if "damage" in wa and wa.get("damage") == 0: return True
        wdur = wa.get("durability")
        if isinstance(wdur, Sequence) and not isinstance(wdur, (str, bytes)) and len(wdur) >= 2 and isinstance(wdur[0], (int, float)) and isinstance(wdur[1], (int, float)):
            return wdur[0] >= wdur[1]
    return False
def _pick_allay_item(state: State) -> str | None:
    return next((i for i in _ALLAY_PREF if state.count(i) >= 2), None) or next(
        (n for r in (state.inventory or {}).get("items") or () if isinstance(r, dict) and (n := bare(r.get("name"))) and state.count(n) >= 2), None)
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
    return next((n for r in _inv_entries(state) if (n := bare(r.get("name"))) and n not in ("book", "enchanted_book")
                 and state.count(n) >= 1 and (_has_silk_val(r.get("enchantments")) or _has_silk_val(r.get("components")))), None)


def _geode_pick(state: State) -> str | None:
    # Equip-by-name cannot distinguish two stacks of the same pickaxe type.
    silk = {name for row in _inv_entries(state)
            if (name := bare(row.get("name"))) in STONE_OR_BETTER_PICKS
            and (_has_silk_val(row.get("enchantments")) or _has_silk_val(row.get("components")))}
    return next((pick for pick in PICKAXE_ORDER
                 if pick in STONE_OR_BETTER_PICKS and pick not in silk and state.count(pick)), None)


def _craft_item(ex: Executor, state: State, item: str, *, need_table: bool = True, err_msg: str | None = None) -> Generator[dict, None, None]:
    tpos: tuple[int, int, int] | None = None
    newly_placed = False
    if need_table:
        st = state.refresh_status(ex.client, max_age_s=0)
        tables = _ready(scan_blocks(ex, state, "crafting_table", radius=16, limit=5))["blocks"]
        if tables:
            tpos = block_cell(min(tables, key=lambda b: eye_to_block_dist(st, b["pos"]))["pos"])
            record_placed_station(state, "crafting_table", tpos, dimension=_dim(state))
            if not can_reach_block(ex, st, tpos, reach=STATION_EYE_REACH):
                yield from _approach_block(ex, state, tpos, reach=STATION_EYE_REACH)
        elif (known := find_known_station(ex, state, "crafting_table", max_dist=16.0)) is not None:
            if not can_reach_block(ex, st, known, reach=STATION_EYE_REACH):
                yield from _approach_block(ex, state, known, reach=STATION_EYE_REACH)
            tpos = known
        elif state.count("crafting_table") >= 1:
            if (pcell := _find_place_cell(ex, st)) is not None:
                yield from place_block(ex, state, "crafting_table", pcell)
                tpos = pcell
                newly_placed = True
    if not (yield from craft_item_verified(ex, state, item, table_pos=tpos)):
        raise Replan(err_msg or f"合成 {item} 后背包数量未增加")
    if tpos is not None and newly_placed:
        yield from reclaim_field_station(ex, state, "crafting_table", tpos, newly_placed=newly_placed)
def _check_hp(st: dict, min_hp: float = 10.0) -> None:
    if not st.get("alive", True) or float(st.get("health", 20)) < min_hp: raise Replan(f"血量低于 {min_hp:.0f}，触发止损")

# ---- L2 原语（不注册）
def lure_entity(ex: Executor, state: State, entity_types: str | Sequence[str], bait_item: str, target_pos: Sequence[float], radius: int = 24) -> Generator[dict, None, dict]:
    """手持诱饵接近并沿安全路点将指定实体引诱至 target_pos 附近（4.5 格内）。"""
    bait, tpos = bare(bait_item), tuple(float(v) for v in target_pos)
    refresh_inventory(ex, state)
    if state.count(bait) < 1: raise Replan(f"背包缺少诱饵 {bait}")
    yield from equip_item(ex, state, bait, "hand")
    st = state.refresh_status(ex.client, max_age_s=0)
    ent = min(_req_ents(ex, state, entity_types, radius, f"半径 {radius} 格内未发现可引诱实体", f"visible_entity:{entity_types}"), key=lambda e: eye_to_point_dist(st, e["pos"]))
    if math.dist(ent["pos"], tpos) <= 4.5: return ent
    if eye_to_point_dist(st, ent["pos"]) > 6.0:
        yield from _approach_ent(ex, state, ent, reach=5.5)
        ent = next((e for e in _ready(scan_entities(ex, state, entity_types, radius=max(radius, 24)))["entities"] if e["id"] == ent["id"]), None)
        if ent is None: raise Replan("接近后引诱目标实体丢失")
    for _ in range(6):
        if math.dist(ent["pos"], tpos) <= 4.5: return ent
        st = state.refresh_status(ex.client, max_age_s=0)
        dist = math.dist(st["pos"], tpos)
        wp = tuple(a + (b - a) * (1.0 if dist <= 4.0 else 4.0 / dist) for a, b in zip(st["pos"], tpos))
        if (cell := _standable_near(ex, wp, st["pos"], 2)) is None: raise Replan("引诱路径缺少安全可站立路点")
        dest = list(_pt(cell)); yield rec("move_to", ex.move_to(pos=dest, rng=1), pos=dest)
        ent = next((e for e in _ready(scan_entities(ex, state, entity_types, radius=max(radius, 24)))["entities"] if e["id"] == ent["id"]), None)
        if ent is None: raise Replan("引诱途中目标实体丢失")
    if math.dist(ent["pos"], tpos) <= 4.5: return ent
    raise Replan("引诱路点耗尽，实体仍未到达目标位置附近")

# ---- L3 技能基类与 8 项注册技能
class _BiomeSkill(Skill):
    verified, _done_msg = "offline", "未确认群系技能完成"
    def _begin(self, ex: Executor, state: State, *, check_start: bool = True) -> dict:
        self._done = False; refresh_inventory(ex, state)
        st = state.refresh_status(ex.client, max_age_s=0)
        if check_start:
            if reason := self.blocked(state): raise Replan(reason)
            if not self.can_start(state): raise Replan(f"{self.name} 当前参数条件不满足")
        return st
    def run(self, ex: Executor, state: State):
        try: yield from self._run(ex, state)
        finally:
            if any(state.st.get(k) for k in ("sneaking", "blocking", "jumping")): _clear_posture(ex, state, sneak=False, shield=False, jump=False)
    def _run(self, ex: Executor, state: State): raise NotImplementedError
    def verify_done(self, state: State, before_counts: dict | None = None) -> str:
        return "" if (getattr(self, "_done", False) or (bool(before_counts) and self._delta_done(state, before_counts))) else self._done_msg
    def _delta_done(self, state: State, before: dict) -> bool: return False

@register
class KillNearSculkCatalyst(_BiomeSkill):
    name, goal, description = "kill_near_sculk_catalyst", "t3:sculk_catalyst", "在幽匿催发体 8 格内击杀生物触发幽匿蔓延"
    verified = "live"
    params = {"radius": Param(int, "搜索幽匿催发体半径", default=24, min=8, max=64)}
    _done_msg = "未确认在幽匿催发体 8 格内完成击杀"
    @classmethod
    def blocked(cls, state: State, *, status=None, memo=None, radius=None, require_anchor=False) -> str:
        if reason := deep_dark_target_blocked(
            state, state.st if status is None else status, memo_for(state) if memo is None else memo,
            KILL_GOAL, cls.params["radius"].default if radius is None else radius, require_anchor=require_anchor,
        ):
            return reason
        return cls._weapon_blocked(state)

    @classmethod
    def _weapon_blocked(cls, state: State) -> str:
        return _biome_gate(state, pick_melee(state) is not None or (not is_underground(state) and _has_bow(state)),
                           "缺少近战武器，或地表可用的弓箭")

    def can_start(self, state: State) -> bool:
        return not self.blocked(state, radius=self.args["radius"])

    def _run(self, ex: Executor, state: State):
        # Refresh before deciding whether the live scan needs the stricter buried approach.
        st, radius = self._begin(ex, state, check_start=False), self.args["radius"]
        if reason := deep_dark_entry_block(state) or self._weapon_blocked(state):
            raise Replan(reason)
        detour = mining_context(state, st, memo_for(state))
        if detour or is_underground(state):
            if not detour and not underground_catalyst_ready(state, radius):
                raise Replan("地下未发现近场催发体和可引导的敌怪")
            yield from underground_trip(ex, state, KILL_GOAL, radius=radius, detour=detour)
            self._done = True
            return
        cats = yield from _req_blks_or_landmark(
            ex, state, CATALYST, radius, f"半径 {radius} 格内未发现幽匿催发体",
            "visible_block:sculk_catalyst", "deep_dark", self.name, allow_excavate=True,
        )
        st = state.refresh_status(ex.client, max_age_s=0)
        ccenter = block_center(min(cats, key=lambda b: eye_to_block_dist(st, b["pos"]))["pos"])
        mobs = [e for e in _ready(scan_entities(ex, state, None, radius=radius))["entities"]
                if e.get("type") in ("hostile", "animal", "other") and bare(e.get("name")) not in _NON_KILLABLE and math.dist(e["pos"], ccenter) <= 8.0]
        if not mobs: raise _env_blocked("幽匿催发体 8 格内未发现可击杀生物", "mob_near:sculk_catalyst", "催发体 8 格内")
        target = min(mobs, key=lambda e: (0 if e.get("type") == "hostile" else 1, math.dist(e["pos"], ccenter)))
        if (weapon := pick_melee(state)) is not None:
            yield from equip_item(ex, state, weapon, "hand")
            st = yield from _approach_ent(ex, state, target, reach=ENTITY_EYE_REACH); _check_hp(st)
            fresh = next((e for e in _ready(scan_entities(ex, state, bare(target["name"]), radius=radius))["entities"] if e["id"] == target["id"]), None)
            if fresh is None or math.dist(fresh["pos"], ccenter) > 8.0: raise Replan("目标生物已离开幽匿催发体 8 格范围")
            if (retreat := find_retreat(ex, st, fresh["pos"])) is None: raise Replan("催发体附近缺少同高安全退路")
            yield from combat_melee(ex, state, fresh, retreat_pos=retreat, radius=min(16, radius))
        else:
            if (retreat := find_retreat(ex, st, target["pos"])) is None: raise Replan("远程击杀缺少同高安全退路")
            yield from shoot_projectile(ex, state, entity=target, weapon="bow", retreat_pos=retreat, max_distance=min(32, radius))
        self._done = True

def _scan_axolotls(ex: Executor, state: State, radius: int) -> list[dict]:
    hits = _ready(scan_entities(ex, state, "axolotl", radius=radius))["entities"]
    return filter_cave_targets(ex, state.st, "lush_caves", [row for row in hits if live_axolotl(row)], entity=True)


@register
class AssistAxolotlHunt(_BiomeSkill):
    name, goal, description = "assist_axolotl_hunt", "t3:axolotl_hunt", "协助美西螈击杀水生猎物触发并肩作战"
    verified = "live"
    params = {"radius": Param(int, "搜索美西螈与猎物半径", default=24, min=8, max=64)}
    _done_msg = "未确认协助美西螈击杀水生猎物"
    @classmethod
    def blocked(cls, state: State) -> str:
        if reason := _biome_gate(state, pick_melee(state, allow_trident=True) is not None, "缺少近战武器（剑/斧/三叉戟/重锤）"):
            return reason

        if reason := axolotl_hunt_blocked(state, state.snapshot(), memo_for(state)):
            card_hit("C-906", f"技能门槛暂缓协助美西螈：{reason}")
            return reason
        return ""
    def _run(self, ex: Executor, state: State):
        self._begin(ex, state)
        radius = self.args["radius"]

        def local_axolotls(rows, _radius):
            return filter_cave_targets(ex, state.st, "lush_caves", [row for row in rows if live_axolotl(row)], entity=True)

        def release_bucket():
            if not state.count("axolotl_bucket"):
                return []
            waters = _ready(scan_blocks(ex, state, "water", radius=min(radius, AXOLOTL_RELEASE_RADIUS),
                                        limit=6, skill_name=self.name))["blocks"]
            if waters := filter_cave_targets(ex, state.st, "lush_caves", waters):
                wpos = block_cell(min(waters, key=lambda b: eye_to_block_dist(state.st, b["pos"]))["pos"])
                yield from _approach_block(ex, state, wpos, reach=STATION_EYE_REACH)
                yield from use_item_on(ex, state, wpos, "axolotl_bucket")
                return _scan_axolotls(ex, state, radius)
            return []

        def at_empty_anchor(_kind, _cell):
            return (yield from release_bucket())

        axos = yield from search_entities(
            ex, state, "axolotl", radius, f"半径 {radius} 格内未发现美西螈", "visible_entity:axolotl",
            landmarks="|".join(AXOLOTL_LANDMARKS), allow_excavate=True, select=local_axolotls,
            on_scan_miss=release_bucket, at_empty_anchor=at_empty_anchor, max_distance=AXOLOTL_HUNT_RADIUS,
            strict_cave_entry=True,
        )
        st = state.refresh_status(ex.client, max_age_s=0)
        axo = min(axos, key=lambda e: eye_to_point_dist(st, e["pos"]))
        if eye_to_point_dist(st, axo["pos"]) > radius:
            card_hit("C-1081", "从扩大搜索的远距美西螈接近后再扫近身猎物")
            yield from _approach_ent(ex, state, axo, reach=6.0)
        observed = _ready(scan_entities(ex, state, _AQUATIC_PREY, radius=radius))["entities"]
        feet_y = feet_pos(state.st)[1]
        preys = []
        off_layer = False
        for entity in observed:
            if math.dist(entity["pos"], axo["pos"]) > 16.0:
                continue
            if abs(entity["pos"][1] - feet_y) > 6:
                off_layer = True
                continue
            preys.append(entity)
        if off_layer:
            card_hit("C-940", "跳过与玩家高差超过 6 格的水生猎物")
        if not preys:
            raise _env_blocked("美西螈 16 格内未发现同层水生猎物", "visible_entity:aquatic_prey", "美西螈 16 格内且玩家上下 6 格")
        prey = min(preys, key=lambda e: math.dist(e["pos"], axo["pos"]))
        if (weapon := pick_melee(state, allow_trident=True)) is None: raise Replan("背包缺少近战武器")
        yield from equip_item(ex, state, weapon, "hand")
        st = yield from _approach_ent(ex, state, prey, reach=ENTITY_EYE_REACH); _check_hp(st)
        if (retreat := find_retreat(ex, st, prey["pos"])) is not None and _grounded(ex, st):
            yield from combat_melee(ex, state, prey, retreat_pos=retreat, radius=min(16, radius), land_control=False)
        else:
            receipt = ex.attack(prey["id"], timeout_ms=8000, stop_on=("hurt", "death"))
            yield rec("attack", receipt, entity_id=prey["id"])
            if receipt.get("killed") is not True: raise Replan("水生协助攻击未确认击杀猎物")
        self._done = True

@register
class ManageWolfArmor(_BiomeSkill):
    name, goal, description = "manage_wolf_armor", "t3:wolf_armor_{mode}", "备齐剪刀或狼铠后脱下狼铠或用犰狳鳞甲修复狼铠"
    verified = "live"
    params = {"mode": Param(str, "操作模式", default="repair", choices=("remove", "repair")), "radius": Param(int, "搜索驯服狼半径", default=24, min=8, max=64)}
    _done_msg = "未确认脱下或修复狼铠"
    @classmethod
    def blocked(cls, state: State) -> str:
        ok = state.count("shears") >= 1 or _can_craft_shears(state) or state.count("armadillo_scute") >= 1
        return _biome_gate(state, ok, "背包缺少剪刀（或 2 个铁锭合成剪刀）或犰狳鳞甲")
    def can_start(self, state: State) -> bool:
        if self.blocked(state): return False
        return (state.count("shears") >= 1 or _can_craft_shears(state)) if self.args["mode"] == "remove" else state.count("armadillo_scute") >= 1
    def _delta_done(self, state: State, before: dict) -> bool:
        return state.count("wolf_armor") > before.get("wolf_armor", 0) if self.args["mode"] == "remove" else state.count("armadillo_scute") < before.get("armadillo_scute", 0)
    def _run(self, ex: Executor, state: State):
        st, mode, radius = self._begin(ex, state), self.args["mode"], self.args["radius"]
        wolves = yield from _req_ents_or_landmark(ex, state, "wolf", radius, f"半径 {radius} 格内未发现狼", "visible_entity:wolf", "wolf|taiga")
        st = state.refresh_status(ex.client, max_age_s=0)
        wolf = min(wolves, key=lambda e: (0 if e.get("tamed") else 1, 0 if _wolf_has_armor(e) else 1, eye_to_point_dist(st, e["pos"])))
        if mode == "remove":
            if state.count("shears") < 1:
                if not _can_craft_shears(state): raise Replan("背包缺少剪刀且铁锭不足 2 个，无法合成剪刀")
                yield from _craft_item(ex, state, "shears", need_table=False, err_msg="用铁锭合成剪刀后背包未确认增加 shears")
            if not _wolf_has_armor(wolf):
                if state.count("wolf_armor") < 1 and _can_craft_wolf_armor(state):
                    yield from _craft_item(ex, state, "wolf_armor", need_table=True, err_msg="用犰狳鳞甲合成狼铠后背包未确认增加 wolf_armor")
                if state.count("wolf_armor") >= 1:
                    yield from _approach_ent(ex, state, wolf, reach=ENTITY_EYE_REACH)
                    before_put = state.count("wolf_armor")
                    ev_put = yield from use_item_on(ex, state, wolf["id"], "wolf_armor")
                    if state.count("wolf_armor") >= before_put and ev_put["receipt"].get("changed") is not True:
                        raise Replan("给驯服狼穿戴狼铠后未确认生效")
                elif "has_armor" in wolf and wolf.get("has_armor") is False:
                    raise Replan("驯服狼尚未穿戴狼铠，且背包缺少 wolf_armor 或 6 个 armadillo_scute 合成狼铠")
            yield from _approach_ent(ex, state, wolf, reach=ENTITY_EYE_REACH)
            before_wa = state.count("wolf_armor")
            yield from use_item_on(ex, state, wolf["id"], "shears")
            if state.count("wolf_armor") <= before_wa:
                raise Replan("狼铠操作 remove 未确认生效")
        else:
            if "has_armor" in wolf and not _wolf_has_armor(wolf):
                raise _env_blocked("驯服狼尚未穿戴狼铠，无法执行狼铠修复", "wolf_armor:damaged", f"半径 {radius} 格实体", wake_on="chunk_moved")
            if _wolf_armor_full_durability(wolf):
                raise _env_blocked("驯服狼所穿狼铠当前满耐久，无法消耗犰狳鳞甲修复", "wolf_armor:damaged", f"半径 {radius} 格实体", wake_on="chunk_moved")
            yield from _approach_ent(ex, state, wolf, reach=ENTITY_EYE_REACH)
            before_sc = state.count("armadillo_scute")
            ev = yield from use_item_on(ex, state, wolf["id"], "armadillo_scute")
            if state.count("armadillo_scute") >= before_sc and ev["receipt"].get("changed") is not True:
                raise _env_blocked("使用犰狳鳞甲修复狼铠未消耗（狼铠可能满耐久或未穿戴受损狼铠），挂起等待受损后重试", "wolf_armor:damaged", f"半径 {radius} 格实体", wake_on="chunk_moved")
        self._done = True

@register
class AllayDeliverItem(_BiomeSkill):
    name, goal, description = "allay_deliver_item", "t3:allay_deliver", "给悦灵物品并丢出同类物品等待其捡回交付"
    verified = "live"
    params = {"radius": Param(int, "搜索悦灵半径", default=ALLAY_RADIUS, min=8, max=64)}
    _done_msg = "未确认悦灵交付同类物品"
    @classmethod
    def blocked(cls, state: State) -> str:
        return cls._requirements(state) or allay_approach_blocked(state)

    @classmethod
    def _requirements(cls, state: State) -> str:
        base = _biome_gate(state, _pick_allay_item(state) is not None, "背包缺少数量 >= 2 的可丢弃同类物品")
        if base:
            return base
        hp = (state.st or {}).get("health")
        if isinstance(hp, (int, float)) and not isinstance(hp, bool) and float(hp) <= 10.0 and not has_equipped_armor(state):
            return f"无甲低血(hp={hp:g}<=10)，禁止前往掠夺者前哨站寻找悦灵"
        return ""
    def _run(self, ex: Executor, state: State):
        self._done = False
        refresh_inventory(ex, state)
        state.refresh_status(ex.client, max_age_s=0)
        if reason := self._requirements(state):
            raise Replan(reason)
        radius = self.args["radius"]
        msg = f"半径 {radius} 格内未发现悦灵"
        try:
            allays = _req_ents(ex, state, "allay", radius, msg, "visible_entity:allay")
        except EnvBlocked:
            if not (yield from approach_allay_outpost(ex, state)):
                raise
            allays = _req_ents(ex, state, "allay", radius, msg, "visible_entity:allay")
        st = state.refresh_status(ex.client, max_age_s=0)
        allay = min(allays, key=lambda e: eye_to_point_dist(st, e["pos"]))
        if (item := _pick_allay_item(state)) is None: raise Replan("背包缺少数量 >= 2 的可交付物品")
        yield from _approach_ent(ex, state, allay, reach=ENTITY_EYE_REACH)
        before_hand = state.count(item)
        yield from use_item_on(ex, state, allay["id"], item)
        if (after_hand := state.count(item)) >= before_hand: raise Replan(f"交予悦灵 {item} 后未确认背包数量减少")
        receipt = ex.drop(item, 1); yield rec("drop", receipt, item=item, count=1)
        delivered = bool(receipt.get("delivered"))
        for _ in range(6):
            state.refresh_status(ex.client, max_age_s=0); refresh_inventory(ex, state)
            if state.count(item) >= after_hand: delivered = True; break
        if not delivered: raise Replan(f"等待悦灵捡回并交付 {item} 未在轮询窗口内确认")
        self._done = True

@register
class BoatWithGoat(_BiomeSkill):
    name, goal, description = "boat_with_goat", "t3:boat_goat", "备齐或合成木船并在山羊旁放船引诱上船同乘后下船"
    verified = "live"
    params = {"radius": Param(int, "搜索山羊半径", default=24, min=8, max=64)}
    _done_msg = "未确认与山羊同乘船并安全下船"
    @classmethod
    def blocked(cls, state: State) -> str:
        return _biome_gate(state, _pick_boat(state) is not None or _boat_craft_plan(state) is not None,
                           "背包缺少船/竹筏，且无足够同种木板（>=5）或原木（>=2）合成木船")
    def _ensure_boat(self, ex: Executor, state: State) -> Generator[dict, None, str]:
        if (boat := _pick_boat(state)) is not None: return boat
        if (plan := _boat_craft_plan(state)) is None:
            raise Replan("背包缺少船且同种木板/原木不足以合成木船")
        boat_item, planks_item = plan
        while state.count(planks_item) < 5:
            yield from _craft_item(ex, state, planks_item, need_table=False, err_msg=f"合成木板 {planks_item} 后背包数量未增加")
        yield from _craft_item(ex, state, boat_item, need_table=True, err_msg=f"合成木船 {boat_item} 后背包数量未增加")
        if (boat := _pick_boat(state)) is None: raise Replan(f"合成 {boat_item} 后背包仍未找到可用木船")
        return boat
    def _find_boat_cell(self, ex: Executor, gpos: Sequence[float], ppos: Sequence[float]) -> list[Cell]:
        gx, gy, gz = block_cell(gpos)
        cells = [(gx + dx, gy + dy, gz + dz) for dy in (0, -1, 1) for dx in range(-2, 3) for dz in range(-2, 3)
                 if not _overlaps((gx + dx, gy + dy, gz + dz), ppos)
                 and not _overlaps((gx + dx, gy + dy, gz + dz), gpos)]
        # A boat centered in a cell extends into neighboring columns.
        terrain = SkillTerrain(ex, ((gx + dx, gy + dy, gz + dz) for dy in range(-2, 3)
                                    for dx in range(-3, 4) for dz in range(-3, 4)))
        supported = [(x, y, z) for x, y, z in cells if terrain.is_clear((x, y, z))
                     and terrain.is_clear((x, y + 1, z))
                     and (terrain.is_floor((x, y - 1, z)) or terrain.name((x, y - 1, z)) == "water")]
        roomy = [(x, y, z) for x, y, z in supported if all(
            terrain.is_clear((x + dx, y + dy, z + dz))
            for dx in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dz for dy in (0, 1)
        )]
        if len(roomy) < len(supported):
            card_hit("C-1105", "排除水平船体净空不足的落船位")
        if terrain.used_section:
            card_hit("C-489", "山羊同船使用分节地形筛选船位")

        def rank(cell: Cell) -> tuple[bool, float, float]:
            x, y, z = cell
            eye_dist = eye_to_block_dist(ppos, (x, y - 1, z))
            return eye_dist > STATION_EYE_REACH, math.dist(_pt(cell), gpos), eye_dist

        return sorted(roomy, key=rank)

    def _clear_boat_cover(self, ex: Executor, state: State, cell: Cell) -> Generator[dict, None, bool]:
        block = observe_block(ex, cell, force=True)
        if bare(block.get("name")) in AIR:
            return True
        if not is_clear_space(block) or _protected(state, cell) or _overlaps(cell, state.st):
            return False
        st = yield from _approach_block(ex, state, cell, reach=DIG_EYE_REACH)
        block = observe_block(ex, cell, force=True)
        if bare(block.get("name")) in AIR:
            return True
        if (not is_clear_space(block) or _overlaps(cell, st)
                or not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH)):
            return False
        card_hit("C-1105", "放船前清除薄雪或可通行地表覆盖物")
        yield rec("dig", ex.dig(pos=cell, collect=False), pos=cell, collect=False)
        return bare(observe_block(ex, cell, force=True).get("name")) in AIR

    @staticmethod
    def _boat_ray_block(ex: Executor, cell: Cell) -> dict:
        block = observe_block(ex, cell)
        # Foot-level cover is not a full voxel. Keep unknowns and thicker snow
        # opaque; the gateway still confirms the actual placement.
        if is_clear_space(block) and bare(block.get("name")) not in AIR:
            return {**block, "name": "air"}
        return block

    @staticmethod
    def _boats_at(ex: Executor, state: State, pos: Sequence[float]) -> list[dict]:
        return [e for e in _ready(scan_entities(ex, state, None, radius=8))["entities"]
                if ((n := bare(e.get("name"))) in ("boat", "chest_boat", "raft") or n.endswith(("_boat", "_raft")))
                and math.dist(e["pos"], pos) <= 2.0]

    def _run(self, ex: Executor, state: State):
        st, radius = self._begin(ex, state), self.args["radius"]
        boat_item = yield from self._ensure_boat(ex, state)
        goats = yield from _req_ents_or_landmark(ex, state, "goat", radius, f"半径 {radius} 格内未发现山羊", "visible_entity:goat", "goat|jagged_peaks|frozen_peaks|snowy_slopes")
        st = state.refresh_status(ex.client, max_age_s=0)
        goat = min(goats, key=lambda e: eye_to_point_dist(st, e["pos"]))
        st = yield from _approach_ent(ex, state, goat, reach=5.0)
        candidates = self._find_boat_cell(ex, goat["pos"], st["pos"])
        if not candidates:
            raise _env_blocked("山羊附近缺少放置船的平坦空位", "clear_site:boat", "山羊周边 2 格")
        for i, cell in enumerate(candidates):
            if _overlaps(cell, state.st) or not (yield from self._clear_boat_cover(ex, state, cell)):
                continue
            floor_cell, boat_pos = (cell[0], cell[1] - 1, cell[2]), _pt(cell)
            st = state.refresh_status(ex.client, max_age_s=0)
            if not can_reach_block(ex, st, floor_cell, reach=STATION_EYE_REACH):
                if can_reach_block(ex, st, floor_cell, reach=STATION_EYE_REACH, reject_waterlogged=True,
                                   read_block=partial(self._boat_ray_block, ex)):
                    card_hit("C-1105", "放船视线不把薄雪和地被当作整格遮挡")
                else:
                    st = yield from _approach_block(ex, state, floor_cell, reach=STATION_EYE_REACH)
            if _overlaps(cell, st):
                continue
            before_ids = {e["id"] for e in self._boats_at(ex, state, boat_pos)}
            before_count = state.count(boat_item)
            ev = yield from use_item_on(ex, state, floor_cell, boat_item)
            consumed = state.count(boat_item) < before_count
            boat_ent = min((e for e in self._boats_at(ex, state, boat_pos) if e["id"] not in before_ids),
                           key=lambda e: math.dist(e["pos"], boat_pos), default=None)
            if ev["receipt"].get("changed") is False and not consumed and boat_ent is None:
                if i + 1 < len(candidates):
                    card_hit("C-1105", "放船未改变世界且船未消耗，切换其他落船位")
                continue
            break
        else:
            raise Replan("山羊附近候选落船位均未能放船")

        if state.count("wheat") >= 1:
            yield from lure_entity(ex, state, ("goat",), "wheat", boat_ent["pos"] if boat_ent else boat_pos, radius=radius)
        if boat_ent is None:
            boat_ent = min((e for e in self._boats_at(ex, state, boat_pos) if e["id"] not in before_ids),
                           key=lambda e: math.dist(e["pos"], boat_pos), default=None)
        if boat_ent is None:
            raise Replan("放置船后未扫描到船实体")
        yield from _approach_ent(ex, state, boat_ent, reach=ENTITY_EYE_REACH)
        riding = True
        try:
            ev = yield from use_item_on(ex, state, boat_ent["id"])
            if not (bool(ev["after"]["status"].get("in_vehicle")) or ev["receipt"].get("changed") is True or ev["receipt"].get("mounted") is True):
                riding = False; raise Replan("右键船后未确认进入载具")
            yield rec("dismount", ex.dismount()); riding = False
        finally:
            if riding and state.st.get("alive") is not False:
                try:
                    if state.refresh_status(ex.client, max_age_s=0).get("in_vehicle"): ex.dismount()
                except (ApiError, Replan):
                    if sys.exc_info()[0] is None: raise
        self._done = True

@register
class SilkTouchBeeNest(_BiomeSkill):
    """保守策略：API `/get_block` 不暴露蜂巢内部蜜蜂数，优先夜间/雨天（蜜蜂归巢）或巢旁可见蜜蜂时精准采集，可选放营火。"""
    name, goal, description = "silk_touch_bee_nest", "t3:silk_nest", "夜间或蜜蜂归巢时用精准采集工具完整挖取蜂巢"
    verified = "live"
    params = {"radius": Param(int, "搜索蜂巢半径", default=24, min=8, max=64)}
    _done_msg = "未确认精准采集获得蜂巢"
    @classmethod
    def blocked(cls, state: State) -> str: return _biome_gate(state, _find_silk_tool(state) is not None, "背包缺少带精准采集（silk_touch）附魔的工具")
    def _delta_done(self, state: State, before: dict) -> bool: return state.count("bee_nest") > before.get("bee_nest", 0)
    def _is_night_or_rain(self, st: dict) -> bool:
        rain = bool(st.get("is_raining") or st.get("raining") or str(st.get("weather") or "").lower() in ("rain", "thunder"))
        tod = st.get("time_of_day", st.get("time"))
        night = (isinstance(tod, (int, float)) and not isinstance(tod, bool) and (12500 <= int(tod) % 24000 <= 23500)) or (tod is None and st.get("is_day") is False)
        return rain or night
    def _run(self, ex: Executor, state: State):
        st, radius = self._begin(ex, state), self.args["radius"]
        nests = yield from _req_blks_or_landmark(ex, state, "bee_nest", radius, f"半径 {radius} 格内未发现自然蜂巢", "visible_block:bee_nest", "bee_nest", self.name)
        st = state.refresh_status(ex.client, max_age_s=0)
        npos = block_cell(min(nests, key=lambda b: eye_to_block_dist(st, b["pos"]))["pos"])
        # API /get_block 不暴露蜂巢内部蜜蜂数：导航到锚点后仍严格复核夜间/雨天归巢，或巢旁可见蜜蜂（黄昏前活跃蜂巢）
        if not self._is_night_or_rain(st):
            if not any(math.dist(e["pos"], block_center(npos)) <= 16.0 for e in _ready(scan_entities(ex, state, "bee", radius=radius))["entities"]):
                raise _env_blocked("非夜间/雨天且蜂巢旁未见蜜蜂，保守等待入夜归巢再挖", "bee_nest_occupied:night_or_rain", f"半径 {radius} 格", wake_on="night")
        st = yield from _approach_block(ex, state, npos, reach=DIG_EYE_REACH)
        if state.count("campfire") >= 1:
            nx, ny, nz = npos
            cells = [(nx, ny - d, nz) for d in (1, 2, 3)]
            terrain = SkillTerrain(ex, ((x, y + dy, z) for x, y, z in cells for dy in (0, -1)))
            cpos = None
            if not any(terrain.name(c) in ("campfire", "soul_campfire") for c in cells):
                cpos = next((c for c in cells if terrain.is_air(c) and terrain.is_floor((nx, c[1] - 1, nz))
                             and not _overlaps(c, st["pos"]) and can_reach_block(ex, st, c, reach=DIG_EYE_REACH)), None)
            if terrain.used_section:
                card_hit("C-489", "精准采集蜂巢使用分节地形检查营火")
            if cpos is not None:
                yield from place_block(ex, state, "campfire", cpos)
        yield from equip_item(ex, state, _find_silk_tool(state), "hand")
        yield from _approach_block(ex, state, npos, reach=DIG_EYE_REACH)
        before_n, receipt = state.count("bee_nest"), ex.dig(list(npos), collect=True)
        voxel_cache_for(state).invalidate(npos, dimension=_dim(state)); yield rec("dig", receipt, pos=list(npos))
        refresh_inventory(ex, state)
        if state.count("bee_nest") <= before_n: raise Replan("精准采集蜂巢后背包未确认获得 bee_nest")
        self._done = True

_TADPOLE_RADIUS = 24
_TADPOLE_SWAMPS = ("swamp", "mangrove_swamp")
_FROGSPAWN = "frogspawn"
_FROGSPAWN_CHECK_S = 45.0
_FROGSPAWN_WATCH_S = 720.0
_TADPOLE_EMPTY_COOLDOWN_S = 120.0
_TADPOLE_ENTITY_AGE_S = 12.0


@dataclass(frozen=True, slots=True)
class _TadpoleWatch:
    scope: tuple[str, int, int]
    cell: Cell
    egg: bool  # False is the site of two confirmed feeds, not a frogspawn observation.
    retry_at: float
    expires_at: float


_TADPOLE_WATCHES: WeakKeyDictionary[State, _TadpoleWatch] = WeakKeyDictionary()


def _tadpole_watch(state, scope, origin, radius, now):
    watch = _TADPOLE_WATCHES.get(state)
    if (watch is not None and watch.scope == scope and now < watch.expires_at
            and math.dist(origin, block_center(watch.cell)) <= radius):
        return watch
    return None


def _tadpole_region(scope, pos):
    dim, death, dimension = scope
    x, _, z = block_cell(pos)
    return f"catch_tadpole:{dim}", (death, dimension, x // 16, z // 16)


def _tadpole_site_allowed(memo, scope, pos):
    return not (memo.is_region_blocked(*_tadpole_region(scope, pos))
                or memo.is_blocked(pos, dimension=scope[0]))


def _live_tadpole_source(row, name):
    hp = row.get("health")
    return (bare(row.get("name")) == name and type(row.get("id")) is int
            and row.get("alive") is not False
            and (hp is None or (type(hp) in (int, float) and hp > 0)))


def _local_tadpole_entities(rows, names, memo, scope, origin, radius):
    for row in rows:
        name = bare(row.get("name"))
        if name not in names or not _live_tadpole_source(row, name):
            continue
        try:
            pos = point3(row.get("pos"))
        except Replan:
            continue
        if math.dist(origin, pos) <= radius and _tadpole_site_allowed(memo, scope, pos):
            yield row


def _tadpole_observations(state, memo, scope, now):
    # A newer scan (even an empty one) supersedes older sightings it covers.
    scans = state.recent_entity_observations(after=now - _TADPOLE_ENTITY_AGE_S)
    newer = []
    seen = set()
    sources = (*scans, None)  # The roadside memo is also populated by callers without a State scan.
    for scan in sources:
        rows = scan.rows if scan is not None else memo.recent_objective_entities(
            scope, max_age_s=_TADPOLE_ENTITY_AGE_S,
        )
        for row in rows:
            name = bare(row.get("name"))
            identity = name, row["id"]
            if name not in ("frog", "tadpole") or identity in seen:
                continue
            seen.add(identity)
            if not any((not old.types or name in old.types or row.get("type") in old.types)
                       and math.dist(old.origin, row["pos"]) <= old.radius for old in newer):
                yield row
        if scan is not None:
            newer.append(scan)


def tadpole_source_ready(state: State, status: Mapping, memo: WorldResourceMemo) -> bool:
    """Read-only near-field source gate; the skill re-observes before interacting."""
    scope = state.world_scope()
    if (scope[0] != "overworld" or normalized_skill_dim(status) != scope[0]
            or status.get("ready") is False or status.get("alive") is False
            or time() < _COOLDOWN.get(CatchTadpole.goal, 0.0)):
        return False
    try:
        origin = feet_pos(status)
    except Replan:
        return False
    if not _tadpole_site_allowed(memo, scope, origin):
        return False
    now = monotonic()
    bait = not state.inventory_dirty and state.count("slime_ball") >= 2
    names = ("tadpole", "frog") if bait else ("tadpole",)
    frog = False
    for row in _local_tadpole_entities(_tadpole_observations(state, memo, scope, now), names,
                                       memo, scope, origin, _TADPOLE_RADIUS):
        if bare(row["name"]) == "tadpole":
            return True
        frog = True
    if _tadpole_watch(state, scope, origin, _TADPOLE_RADIUS, now) is not None:
        # Ambient entity scans wake the goal on a live tadpole; don't dispatch empty hatch checks.
        return False
    # A live voxel observation is evidence of a block; an entity/tag named frogspawn is not.
    if any(math.dist(origin, block_center(cell)) <= _TADPOLE_RADIUS
           and _tadpole_site_allowed(memo, scope, cell)
           for cell in voxel_cache_for(state).observed_positions(
               {_FROGSPAWN}, origin=origin, radius=_TADPOLE_RADIUS + 1, dimension=scope[0], after=0,
           )):
        return True
    return bait and (frog or bare(status.get("biome")) in _TADPOLE_SWAMPS or any(
        math.dist(origin, block_center(cell)) <= _TADPOLE_RADIUS and _tadpole_site_allowed(memo, scope, cell)
        for cell in memo.biome_or_landmark_positions("|".join(_TADPOLE_SWAMPS), dimension=scope[0])
    ))


def _wait_for_tadpole(watch):
    # EnvBlocked is a Replan, but a timed wake does not report a missing
    # environment/ordinary skill failure to the campaign stop-loss.
    raise EnvBlocked(
        "已实见蛙卵，稍后复核孵化" if watch.egg else "两只青蛙均已消耗饲料，稍后观察产卵",
        missing_predicate="tadpole_incubation", searched_volume=f"近场 {watch.cell}",
        wake_on="cooldown", retry_after_s=max(0.001, watch.retry_at - monotonic()),
    )


def _observe_tadpole_entities(ex, state, memo, scope, radius):
    scan = _ready(scan_entities(ex, state, ("tadpole", "frog"), radius=radius))
    if state.world_scope() != scope:
        raise Replan("观察蝌蚪和青蛙时世界已变化")
    return _local_tadpole_entities(scan["entities"], ("tadpole", "frog"), memo, scope, feet_pos(scan["origin"]), radius)


def _observe_frogspawn(ex, state, memo, scope, radius):
    scan = _ready(scan_blocks(ex, state, _FROGSPAWN, radius=radius, limit=4, skill_name="catch_tadpole"))
    if state.world_scope() != scope:
        raise Replan("观察蛙卵时世界已变化")
    origin = feet_pos(scan["origin"])
    return min((block_cell(row["pos"]) for row in scan["blocks"]
                if math.dist(origin, block_center(row["pos"])) <= radius
                and _tadpole_site_allowed(memo, scope, row["pos"])),
               key=lambda cell: math.dist(origin, block_center(cell)), default=None)


def survey_pending_frogspawn(ex: Executor, state: State) -> None:
    """Recheck due local breeding and incubation watches without dispatching a skill."""
    watch = _TADPOLE_WATCHES.get(state)
    now = monotonic()
    if watch is None or not watch.retry_at <= now < watch.expires_at:
        return
    scope, st = state.world_scope(), state.snapshot()
    if (watch.scope != scope or scope[0] != "overworld" or not st.get("ready")
            or st.get("alive") is False or state.safety_intent):
        return
    try:
        origin = feet_pos(st)
    except Replan:
        return
    if math.dist(origin, block_center(watch.cell)) > _TADPOLE_RADIUS:
        return
    memo = memo_for(state)
    if not _tadpole_site_allowed(memo, scope, watch.cell):
        return
    _TADPOLE_WATCHES[state] = replace(watch, retry_at=min(watch.expires_at, now + _FROGSPAWN_CHECK_S))
    try:
        if watch.egg:
            card_hit("C-1407", "到期复查实见蛙卵的孵化站点")
            if not any(bare(row["name"]) == "tadpole" for row in
                       _observe_tadpole_entities(ex, state, memo, scope, _TADPOLE_RADIUS)):
                # Refresh the egg cell's evidence; absence doesn't prove hatching.
                observe_block(ex, watch.cell, force=True)
            return
        egg = _observe_frogspawn(ex, state, memo, scope, _TADPOLE_RADIUS)
    except Replan:
        return
    except ApiError as exc:
        if exc.kind == FATAL:
            raise
        return
    if egg is not None:
        now = monotonic()
        _TADPOLE_WATCHES[state] = _TadpoleWatch(
            scope, egg, True, now + _FROGSPAWN_CHECK_S, now + _FROGSPAWN_WATCH_S,
        )
        card_hit("C-1374", f"沿途复核投喂点已产蛙卵 {egg}，继续等候实见活蝌蚪")


def _watch_frogspawn(state, scope, cell):
    now = monotonic()
    watch = _TadpoleWatch(scope, cell, True, now + _FROGSPAWN_CHECK_S, now + _FROGSPAWN_WATCH_S)
    card_hit("C-1374", f"登记实见蛙卵方块 {cell}，非阻塞等候孵化")
    _defer_tadpole_watch(state, watch)


def _defer_tadpole_watch(state, watch):
    watch = replace(watch, retry_at=min(watch.expires_at, monotonic() + _FROGSPAWN_CHECK_S))
    _TADPOLE_WATCHES[state] = watch
    _wait_for_tadpole(watch)


def _tadpole_target_in_reach(ex, state, memo, scope, radius, ent):
    st = state.st
    if eye_to_point_dist(st, ent["pos"]) <= ENTITY_EYE_REACH:
        return ent
    yield from _approach_ent(ex, state, ent, reach=ENTITY_EYE_REACH)
    name = bare(ent["name"])
    for fresh in _observe_tadpole_entities(ex, state, memo, scope, radius):
        if (bare(fresh["name"]) == name and fresh["id"] == ent["id"]
                and eye_to_point_dist(state.st, fresh["pos"]) <= ENTITY_EYE_REACH):
            return fresh
    raise Replan(f"接近后未确认 {name} 仍存活且可达")


def _breed_tadpole_source(ex, state, memo, scope, radius, frogs):
    first, second = sorted(frogs.values(), key=lambda row: eye_to_point_dist(state.st, row["pos"]))[:2]
    for target in (first, second):
        if target is second:
            target = next((row for row in _observe_tadpole_entities(ex, state, memo, scope, radius)
                           if bare(row["name"]) == "frog" and row["id"] == second["id"]), None)
            if target is None:
                raise Replan("第二只青蛙已离开近场或不再存活")
        target = yield from _tadpole_target_in_reach(ex, state, memo, scope, radius, target)
        before = state.count("slime_ball")
        if before < 1:
            raise Replan("背包缺少供青蛙消耗的粘液球")
        eid = target["id"]
        receipt = ex.interact(entity_id=eid, item="slime_ball", retries=0)
        yield rec("interact", receipt, item="slime_ball", entity_id=eid)
        refresh_inventory(ex, state)
        if state.world_scope() != scope:
            raise Replan("确认青蛙投喂时世界已变化")
        if state.count("slime_ball") != before - 1:
            memo.record_blocked_region(*_tadpole_region(scope, feet_pos(state.st)), ttl_s=_TADPOLE_EMPTY_COOLDOWN_S)
            raise Replan("喂食青蛙后未确认消耗一颗粘液球")
    now = monotonic()
    watch = _TadpoleWatch(scope, block_cell(target["pos"]), False, now + _FROGSPAWN_CHECK_S,
                          now + _TADPOLE_EMPTY_COOLDOWN_S)
    _TADPOLE_WATCHES[state] = watch
    card_hit("C-1374", "确认两只不同活蛙各消耗一颗粘液球；只记录待产卵线索")
    if (egg := _observe_frogspawn(ex, state, memo, scope, radius)) is not None:
        _watch_frogspawn(state, scope, egg)
    _defer_tadpole_watch(state, watch)


@register
class CatchTadpole(_BiomeSkill):
    name, goal, description = "catch_tadpole", "t3:tadpole_bucket", "近场捞蝌蚪，或喂食两只青蛙后等待实见蛙卵孵化"
    verified = "live"
    params = {"radius": Param(int, "近场搜索半径", default=_TADPOLE_RADIUS, min=8, max=_TADPOLE_RADIUS)}
    _done_msg = "未确认捕获蝌蚪装桶"
    @classmethod
    def blocked(cls, state: State) -> str:
        return _biome_gate(state, state.count("water_bucket") >= 1 or state.count("bucket") >= 1, "背包缺少水桶（water_bucket）或空桶（bucket）")
    def _delta_done(self, state: State, before: dict) -> bool: return state.count("tadpole_bucket") > before.get("tadpole_bucket", 0)
    def _ensure_water_bucket(self, ex: Executor, state: State, radius: int) -> Generator[dict, None, None]:
        if state.count("water_bucket") >= 1: return
        st = state.refresh_status(ex.client, max_age_s=0)
        waters = _ready(scan_blocks(ex, state, "water", radius=min(radius, 24), limit=8, skill_name=self.name))["blocks"]
        if not waters:
            raise _env_blocked("背包仅有空桶且附近未发现水源，无法装水捕捞蝌蚪", "visible_block:water", f"半径 {min(radius, 24)} 格")
        wblk = min(waters, key=lambda b: (0 if (b.get("properties") or {}).get("level") in (None, 0, "0") else 1, eye_to_block_dist(st, b["pos"])))
        wpos = block_cell(wblk["pos"])
        yield from _approach_block(ex, state, wpos, reach=STATION_EYE_REACH)
        before_wb = state.count("water_bucket")
        yield from use_item_on(ex, state, wpos, "bucket")
        if state.count("water_bucket") <= before_wb:
            raise Replan("向水源使用空桶后未确认获得水桶（water_bucket）")
    def _run(self, ex: Executor, state: State):
        st, radius = self._begin(ex, state), self.args["radius"]
        memo, scope = memo_for(state), state.world_scope()
        if scope[0] != "overworld":
            raise Replan("蝌蚪来源仅在主世界查找")
        origin = feet_pos(st)
        if not _tadpole_site_allowed(memo, scope, origin):
            raise Replan("当前蝌蚪搜索区仍在冷却或不可达")
        entities = list(_observe_tadpole_entities(ex, state, memo, scope, radius))
        tad = min((row for row in entities if bare(row["name"]) == "tadpole"),
                  key=lambda row: eye_to_point_dist(state.st, row["pos"]), default=None)
        if tad is not None:
            origin = feet_pos(state.st)
            yield from self._ensure_water_bucket(ex, state, radius)
            if state.world_scope() != scope:
                raise Replan("为蝌蚪备水时世界已变化")
            if feet_pos(state.st) != origin:
                tad = next((row for row in _observe_tadpole_entities(ex, state, memo, scope, radius)
                            if bare(row["name"]) == "tadpole" and row["id"] == tad["id"]), None)
                if tad is None:
                    raise Replan("装水后未重新观察到活蝌蚪")
            tad = yield from _tadpole_target_in_reach(ex, state, memo, scope, radius, tad)
            before = state.count("tadpole_bucket")
            yield from use_item_on(ex, state, tad["id"], "water_bucket")
            if state.count("tadpole_bucket") <= before:
                raise Replan("捕捞蝌蚪后未确认获得蝌蚪桶")
            _TADPOLE_WATCHES.pop(state, None)
            self._done = True
            card_hit("C-1374", "以背包增量确认成功捕获活蝌蚪")
            return
        watch = _tadpole_watch(state, scope, origin, radius, monotonic())
        if watch is not None:
            if monotonic() < watch.retry_at:
                _wait_for_tadpole(watch)
            if watch.egg and _tadpole_site_allowed(memo, scope, watch.cell):
                name = bare(observe_block(ex, watch.cell, force=True).get("name"))
                if state.world_scope() != scope:
                    raise Replan("复核蛙卵时世界已变化")
                if not name or name == _FROGSPAWN:
                    _defer_tadpole_watch(state, watch)
                # A vanished egg is not proof of hatching. Only a real tadpole scan can confirm it.
                _TADPOLE_WATCHES.pop(state, None)
        if (egg := _observe_frogspawn(ex, state, memo, scope, radius)) is not None:
            _watch_frogspawn(state, scope, egg)
        if watch is not None and not watch.egg:
            _defer_tadpole_watch(state, watch)
        if state.count("slime_ball") >= 2:
            frogs = {row["id"]: row for row in entities if bare(row["name"]) == "frog"}
            if len(frogs) >= 2:
                yield from _breed_tadpole_source(ex, state, memo, scope, radius, frogs)
                return
        memo.record_blocked_region(*_tadpole_region(scope, origin), ttl_s=_TADPOLE_EMPTY_COOLDOWN_S)
        card_hit("C-1374", "近场无蝌蚪、实见蛙卵或可投喂双亲，冷却区域而不走空沼泽")
        raise EnvBlocked("近场没有活蝌蚪、蛙卵或可投喂的两只活蛙",
                         missing_predicate="tadpole_source", searched_volume=f"半径 {radius} 格实体与方块",
                         wake_on="cooldown", retry_after_s=_TADPOLE_EMPTY_COOLDOWN_S)

@register
class SpyglassObserve(_BiomeSkill):
    name, goal, description = "spyglass_observe", "t3:spyglass_{target}", "采料制望远镜，或用它观察恶魂或鹦鹉"
    verified = "live"
    params = {
        "target": Param(str, "观察恶魂或鹦鹉；prepare 只备望远镜", default="parrot", choices=("ghast", "parrot", "prepare")),
        "radius": Param(int, "搜索目标半径", default=48, min=8, max=64),
    }
    _done_msg = "未确认望远镜观察目标生物"

    @staticmethod
    def preparation_opportunity(state: State, memo: WorldResourceMemo | None = None) -> bool:
        if state.count("spyglass") or state.count("amethyst_shard"):
            return True
        return not (_biome_gate(state, True, "") or _geode_prep_blocked(state, memo))

    @classmethod
    def blocked(cls, state: State) -> str:
        if reason := _biome_gate(state, state.count("spyglass") > 0 or state.count("copper_ingot") >= 2,
                                 "背包缺少望远镜；需要 2 铜锭和 1 紫水晶碎片"):
            return reason
        if state.count("spyglass") or state.count("amethyst_shard"):
            return ""
        # All targets without shards reach the same passive acquisition path.
        return _geode_prep_blocked(state)
    def _run(self, ex: Executor, state: State):
        st, target, radius = self._begin(ex, state), self.args["target"], self.args["radius"]
        if state.count("spyglass") < 1:
            if not state.count("amethyst_shard"):
                yield from _gather_spyglass_shard(ex, state)
            if not _can_craft_spyglass(state):
                raise Replan("采集后未确认备齐 2 铜锭和 1 紫水晶碎片")
            table = yield from ensure_crafting_table_ready(ex, state)
            if table is None:
                raise crafting_table_unavailable(supplies_can_wake=True)
            yield from craft_recipe(ex, state, "spyglass", table_pos=table)
            card_hit("C-670", "制成望远镜并确认入包")
            if target == "prepare":
                card_hit("C-1254", "完成铜锭和紫水晶备料并制成望远镜")
            st = state.refresh_status(ex.client, max_age_s=0)
        if target == "prepare":
            self._done = True
            return
        if target == "parrot":
            ents = yield from _req_ents_or_landmark(ex, state, target, radius, f"半径 {radius} 格内未发现 {target}", f"visible_entity:{target}", "jungle|parrot")
            st = state.refresh_status(ex.client, max_age_s=0)
        else:
            ents = _req_ents(ex, state, target, radius, f"半径 {radius} 格内未发现 {target}", f"visible_entity:{target}")
        visible = [e for e in ents if can_see_block(ex, st, e["pos"])]
        if not visible: raise _env_blocked(f"半径 {radius} 格内 {target} 视线均被遮挡", f"visible_los:{target}", f"半径 {radius} 格视线")
        ent = min(visible, key=lambda e: eye_to_point_dist(st, e["pos"]))
        yield rec("look", ex.look(entity_id=ent["id"]), entity_id=ent["id"])
        receipt = ex.use_item("spyglass", target={"entity_id": ent["id"]}, ms=600)
        yield rec("use_item", receipt, item="spyglass", target={"entity_id": ent["id"]}, ms=600)
        if isinstance(receipt, dict) and receipt.get("ok") is False: raise Replan(f"望远镜观察 {target} 返回失败回执")
        self._done = True
