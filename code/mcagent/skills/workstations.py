"""统一工作站台账记账、现场核验销账与四级安全回收辅助原语（L2，不注册到 REGISTRY）。

分级回收规则：
1. 野外新放（`newly_placed=True` 且非 `camp` 基地设施）且不在保护区：
   `smithing_table`、`jukebox` 用完即收；`crafting_table` 通常仅在远处/深地下用斧回收，现场升工具的便携台除外。
2. 有镐且清空才收（`TIER2_PICKAXE_RECLAIM`）：`furnace`、`blast_furnace`、`smoker`、`anvil`、`chipped_anvil`、`damaged_anvil`、`stonecutter`、`brewing_stand`、`crafter`、`grindstone`
   —— 须持有木镐及以上（防徒手挖碎销毁）；若为熔炼站还必须无活跃 `FurnaceLease` 且确认炉内已取空；
   收空铁炉可显式允许回收非营地的已登记野炉，并要求更高镐级和入包空间。
3. 高价值严苛工具回收（`TIER3_DIAMOND_PICK_RECLAIM`）：`enchanting_table`
   —— 须持有钻石镐或下界合金镐才允许回收，否则只记台账不拆；
4. 绝不自动拆除（`NEVER_AUTO_RECLAIM` + 全部 `camp` 基地设施 + 床位另走 30 格无怪策略）：
   `chest`、`trapped_chest`、`barrel`、`ender_chest`、`campfire`、`soul_campfire`、`respawn_anchor`、`beacon`。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from itertools import product
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .block_table import BLOCK_TABLE
from .camp_plan import _PLAIN_STACK_FIELDS, empty_slot_count
from .fixture_sites import extended_fixture_paths, move_to_fixture_stance, raised, within_fixture_radius
from .furnace_lease import lease_book_for
from .items import (
    AIR, PASSABLE_COVER, PICKAXE_ORDER, PLACEABLE_BLOCKS, SOLID_SUPPORT, SkillTerrain, bare, best_axe,
    best_pickaxe, is_safe_solid_floor, stack_remaining_durability,
)
from .sightline import (
    DIG_EYE_REACH, TEMP_STATION_REACH, block_cell, can_reach_block, eye_pos, eye_to_block_dist, feet_pos,
    foot_center,
)
from .voxel_cache import voxel_cache_for
from .world_memo import BED_BLOCKS, CATEGORY_BLOCKS, ledger_dimension, memo_for


def _state_snap(state: Any) -> dict:
    snap = getattr(state, "snapshot", None)
    if callable(snap):
        data = snap()
        if isinstance(data, Mapping):
            return dict(data)
    st = getattr(state, "st", None)
    return dict(st) if isinstance(st, Mapping) else {}


def _is_protected_cell(cell: tuple[int, int, int]) -> bool:
    try:
        from .camp_plan import is_protected_cell
        return bool(is_protected_cell(cell))
    except Exception:
        return False


def _record_protected_cell(cell: tuple[int, int, int], memo: Any, dim: str) -> None:
    try:
        from .camp_plan import record_protected_cell
        record_protected_cell(cell, memo, dim)
    except Exception:
        pass

if TYPE_CHECKING:
    from ..runtime import Executor, State

STATION_BLOCKS: frozenset[str] = frozenset(CATEGORY_BLOCKS.get("station", ())) | frozenset(BED_BLOCKS)

TIER1_IMMEDIATE_RECLAIM: frozenset[str] = frozenset({
    "smithing_table", "jukebox",
})
TIER2_PICKAXE_RECLAIM: frozenset[str] = frozenset({
    "furnace", "blast_furnace", "smoker",
    "anvil", "chipped_anvil", "damaged_anvil",
    "stonecutter", "brewing_stand", "crafter", "grindstone",
})
TIER3_DIAMOND_PICK_RECLAIM: frozenset[str] = frozenset({
    "enchanting_table",
})
NEVER_AUTO_RECLAIM: frozenset[str] = frozenset({
    "chest", "trapped_chest", "barrel", "ender_chest",
    "campfire", "soul_campfire", "respawn_anchor", "beacon",
})
_SMELTING_STATIONS: frozenset[str] = frozenset({"furnace", "blast_furnace", "smoker"})
_CRAFTING_TABLE_KEEP_RADIUS = 32.0
_DIAMOND_OR_BETTER_PICKS: tuple[str, ...] = ("netherite_pickaxe", "diamond_pickaxe")


def is_station_block(name: Any) -> bool:
    b = bare(name).strip().lower()
    if not b:
        return False
    return b in STATION_BLOCKS or (len(b) > 4 and b.endswith("_bed"))


def record_placed_station(
    state: "State",
    item: Any,
    pos: Any,
    *,
    dimension: Optional[str] = None,
    scope: Optional[str] = None,
) -> bool:
    """若放置的方块属于工作站/功能块，自动登记至 `WorldResourceMemo` 并标注 camp/field 作用域。"""
    kind = bare(item).strip().lower()
    if not is_station_block(kind):
        return False
    dim = ledger_dimension(state, dimension)
    try:
        cell = block_cell(pos)
        memo_for(state).record_station(kind, cell, dimension=dim, scope=scope)
        return True
    except Exception:
        return False


def verify_or_prune_station(
    ex: "Executor",
    state: "State",
    kind: str,
    pos: Any,
    *,
    dimension: Optional[str] = None,
    expected_names: Optional[Collection[str]] = None,
) -> bool:
    """现场核验台账工作站是否仍在原地；若已消失或被替换为其他方块则立即从台账销账。"""
    dim = ledger_dimension(state, dimension)
    try:
        cell = block_cell(pos)
    except Exception:
        return False
    return _verify_station_cell(SkillTerrain(ex, (cell,), direct=True), state, kind, cell, dim, expected_names)


def _verify_station_cell(terrain, state, kind, cell, dim, expected_names) -> bool:
    k = bare(kind).strip().lower()
    allowed = {bare(n).strip().lower() for n in expected_names} if expected_names else {k}
    if k == "furnace" and not expected_names:
        allowed |= {"blast_furnace", "smoker"}
    elif k == "anvil" and not expected_names:
        allowed |= {"chipped_anvil", "damaged_anvil"}
    elif k == "bed" and not expected_names:
        allowed |= set(BED_BLOCKS)
    elif k == "chest" and not expected_names:
        allowed |= {"trapped_chest", "barrel"}

    try:
        bname = terrain.name(cell).strip().lower()
    except ApiError as exc:
        if exc.code in ("not_loaded", "not_ready"):
            return False
        raise
    if bname and (bname in allowed or (k == "bed" and bname.endswith("_bed"))):
        return True
    # 方块已不在原位（被拆/被苦力怕炸毁/过期脏数据）-> 立即销账清理
    memo_for(state).remove_station(k, cell, dimension=dim)
    voxel_cache_for(state).invalidate(cell, dimension=dim)
    return False


def find_known_station(
    ex: "Executor",
    state: "State",
    kind: str,
    *,
    dimension: Optional[str] = None,
    max_dist: float = 32.0,
    expected_names: Optional[Collection[str]] = None,
    verify: bool = True,
) -> Optional[tuple[int, int, int]]:
    """按距离从近到远查询 `WorldResourceMemo` 中同维度可用工作站；不可用旧记录自动销账。"""
    dim = ledger_dimension(state, dimension)
    memo = memo_for(state)
    cands = memo.stations(kind, dimension=dim)
    if not cands:
        return None
    st = _state_snap(state)
    pos = st.get("pos")
    origin: Optional[tuple[float, float, float]] = None
    if isinstance(pos, Sequence) and not isinstance(pos, (str, bytes)) and len(pos) >= 3:
        try:
            origin = (float(pos[0]), float(pos[1]), float(pos[2]))
        except (TypeError, ValueError):
            origin = None
    ranked: list[tuple[float, tuple[int, int, int]]] = []
    for cell in cands:
        if memo.is_blocked(cell, dimension=dim, category="station"):
            continue
        dist = math.dist(origin, (cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5)) if origin is not None else 0.0
        if origin is not None and dist > max_dist:
            continue
        ranked.append((dist, cell))
    ranked.sort(key=lambda item: item[0])
    if not verify:
        return ranked[0][1] if ranked else None
    terrain = SkillTerrain(ex, (cell for _, cell in ranked), direct=True)
    for _, cell in ranked:
        if _verify_station_cell(terrain, state, kind, cell, dim, expected_names):
            if terrain.used_section:
                card_hit("C-489", "工作站台账按距离批量核验")
            return cell
    return None


def can_reclaim_station(
    state: "State",
    kind: str,
    pos: Any,
    *,
    dimension: Optional[str] = None,
    newly_placed: bool = False,
    furnace_emptied: bool = True,
    portable_table: bool = False,
    allow_registered_field: bool = False,
    min_picks: Collection[str] | None = None,
) -> tuple[bool, str, Optional[str]]:
    """按分级回收规则返回 `(可回收, 原因, 需装备的工具名或None)`。"""
    k = bare(kind).strip().lower()
    if not newly_placed and not (allow_registered_field and k in _SMELTING_STATIONS):
        return False, "复用已有工作站不自动拆除", None
    if not k or k in NEVER_AUTO_RECLAIM or k.endswith("_bed") or k == "bed":
        return False, f"{k} 属于禁止自动拆除类型", None
    dim = ledger_dimension(state, dimension)
    try:
        cell = block_cell(pos)
    except Exception:
        return False, "坐标无效", None
    if _is_protected_cell(cell):
        return False, "位于保护区内禁止拆除", None
    memo = memo_for(state)
    if memo.is_camp_station(k, cell, dimension=dim):
        return False, "基地常驻工作站禁止自动拆除", None
    if not newly_placed and cell not in memo.stations(k, dimension=dim):
        return False, "未登记的野外工作站不自动拆除", None

    if k == "crafting_table":
        axe = best_axe(state)
        if portable_table:
            return True, "portable_crafting_table", axe
        if not axe:
            return False, "无斧时保留工作台供复用", None
        camp = memo.get_camp(dimension=dim)
        spawn = memo.get_spawn(dimension=dim)
        if dim == "overworld" and camp is None and spawn is None:
            return False, "营地与出生点尚未确认，保留工作台供复用", None
        for anchor in (camp["pos"] if camp else None, spawn):
            if anchor is not None and math.dist(cell, anchor) <= _CRAFTING_TABLE_KEEP_RADIUS:
                # 沿用 mine_return 的高度判据：Y≤56 且比地表锚点至少低 8 格。
                if dim != "overworld" or cell[1] > min(56, anchor[1] - 8):
                    return False, "营地或出生点附近保留工作台供复用", None
        return True, "field_crafting_table_axe", axe

    if k in TIER1_IMMEDIATE_RECLAIM:
        return True, "tier1_immediate", None

    if k in TIER2_PICKAXE_RECLAIM:
        if min_picks is None:
            pick = best_pickaxe(state)
            if not pick:
                return False, f"无镐禁止徒手挖碎 {k}", None
        else:
            if state.inventory_dirty:
                return False, "未确认当前背包，保留工作站", None
            stacks = state.inventory.get("items") or ()
            picks = {
                name for stack in stacks
                if (name := bare(stack.get("name"))) in min_picks and stack.get("count", 0) > 0
                and (stack_remaining_durability(stack) or 0) > 0
            }
            pick = next((name for name in PICKAXE_ORDER if name in picks), None)
            if not pick:
                return False, f"无合格的可用镐，保留 {k}", None
            if not empty_slot_count(state) and not any(
                bare(stack.get("name")) == k and 0 < stack.get("count", 0) < 64
                and stack.keys() <= _PLAIN_STACK_FIELDS for stack in stacks
            ):
                return False, f"无入包空间，保留 {k}", None
        if k in _SMELTING_STATIONS:
            if not furnace_emptied:
                return False, f"{k} 炉内未清空暂不回收", None
            if lease_book_for(state).get_lease(cell, dimension=dim) is not None:
                return False, f"{k} 存在活跃熔炉租约暂不回收", None
        return True, "tier2_pickaxe", pick

    if k in TIER3_DIAMOND_PICK_RECLAIM:
        pick = next((p for p in _DIAMOND_OR_BETTER_PICKS if state.count(p) >= 1), None)
        if not pick:
            return False, f"无钻石/下界合金镐禁止拆除 {k}", None
        return True, "tier3_diamond_pick", pick

    return False, f"{k} 未纳入自动回收白名单，保留在台账中", None


def _reclaim_stance_safe(st: dict) -> bool:
    nh = st.get("nearest_hostile")
    dist = nh.get("dist") if isinstance(nh, Mapping) else None
    return not (st.get("alive") is False or (
        isinstance(dist, (int, float)) and not isinstance(dist, bool) and math.isfinite(dist) and dist < 8.0
    ))


def _reclaim_interrupted(ex: "Executor", epoch: int, exc: Replan | ApiError) -> bool:
    code, extra = failure(exc)
    return (
        ex._preempt_epoch != epoch or "抢占" in str(exc)
        or code in ("interrupted", "dead", "not_connected", "death_loop_cooldown", "void_risk")
        or bool(extra.get("dimension_changed")) or extra.get("cause") in ("hurt", "death", "server_changed")
    )


def _recover_station_drop(ex, state, kind, before, origin, scope, epoch, *, check=None):
    from .combat_control import dry_combat_stance
    from .food_forage import collect_visible_drops, forage_move
    from .mining import dry_footing

    def check_scope():
        if (ex._preempt_epoch != epoch or state.world_scope() != scope
                or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan(f"{kind} 掉落复核被抢占或原世界已变化")

    check_scope()
    if check is None:
        card_hit("C-842", "拆下工作台未确认入包，等 0.3 秒后复读背包")
        sleep(0.3)
    else:
        sleep(0.5)
        check()
    check_scope()
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if state.count(kind) > before:
        return True

    deadline = monotonic() + 2.0
    approached = False

    def approach(drop):
        nonlocal approached
        st = _state_snap(state)  # collect_visible_drops just refreshed status for the scan.
        feet = feet_pos(st)
        if (block_cell(feet) != origin or math.dist(feet, drop) > (1.6 if approached else 2.0)
                or st.get("on_ground") is not True or (check is None and not _reclaim_stance_safe(st))
                or not dry_combat_stance(st) or state.in_safe_mode
                or not dry_footing(ex, origin, SOLID_SUPPORT, allow_cover=True)):
            return False
        # Lean toward the drop without entering a one-block alcove or leaving the mine stance.
        x, _, z = origin
        dx = min(0.84, max(0.16, drop[0] - x))
        dz = min(0.84, max(0.16, drop[2] - z))
        dest = (x + dx, feet[1], z + dz)
        timeout = deadline - monotonic()
        if timeout <= 0:
            return False
        check_scope()
        if approached:
            card_hit("C-952", "工作台仍在近场，按复扫位置再靠近或原地等拾取")
            if math.dist(feet, dest) <= 0.15:  # Already within the precise move tolerance (§4.1).
                return True
        approached = True
        if not (0.32 <= dx <= 0.68 and 0.32 <= dz <= 0.68):
            card_hit("C-952", "在原干燥承重脚格内贴向工作台掉落一侧")
        if check is None:
            card_hit("C-842", "在已核实承重的原脚格内靠近工作台掉落")
        else:
            check()
        yield from forage_move(ex, dest, rng=0, timeout=timeout, reason="reclaim_station_pickup",
                               stop_on=("hurt", "death"))
        return True  # Even a failed move can pick up the item en route.

    # Re-scan once if the first approach missed: the drop may have shifted as it landed.
    for _ in range(2):
        yield from collect_visible_drops(ex, state, {kind}, deadline=deadline,
                                         radius=2, max_targets=1, approach=approach)
        check_scope()
        if state.count(kind) > before:
            return True
        if not approached or monotonic() >= deadline:
            break
    return False


def reclaim_field_station(
    ex: "Executor",
    state: "State",
    kind: str,
    pos: Any,
    *,
    dimension: Optional[str] = None,
    newly_placed: bool = False,
    furnace_emptied: bool = True,
    portable_table: bool = False,
    before_dig: Callable[[], Generator[dict, None, bool]] | None = None,
    allow_registered_field: bool = False,
    min_picks: Collection[str] | None = None,
    exact_remove: bool = False,
    skip_equip: bool = False,
    dig_retries: int | None = None,
) -> Generator[dict, None, bool]:
    """L2 原语：满足分级门禁时原地（或近距）回收野外临时工作站并从 `WorldResourceMemo` 销账。

    严格遵守 1 阻塞动作 = 1 `yield`；任何可恢复失败均安全降级返回 `False`（保留台账，不阻断已完成的主技能）。
    依赖新鲜窗口证据的回收者可在装备工具之后、发出挖掘之前通过 before_dig 重新核验。
    exact_remove 仅凭同一世界内的目标方块挖掘回执销账；skip_equip 使用 /dig 的自动选镐。
    新放工作台禁用网关寻路拾取，以原脚格内实收数量判定；未入包时返回 False 并记录掉落提示。
    """
    allowed, _why, req_tool = can_reclaim_station(
        state, kind, pos, dimension=dimension, newly_placed=newly_placed, furnace_emptied=furnace_emptied,
        portable_table=portable_table, allow_registered_field=allow_registered_field, min_picks=min_picks,
    )
    if not allowed:
        return False

    dim = ledger_dimension(state, dimension)
    k = bare(kind).strip().lower()
    cell = block_cell(pos)
    epoch = ex._preempt_epoch
    check_pickup = newly_placed and k == "crafting_table"
    scope = state.world_scope() if exact_remove or check_pickup else None

    st = _state_snap(state)
    if not _reclaim_stance_safe(st):
        return False

    try:
        if k == "crafting_table":
            if not can_reach_block(ex, st, cell, reach=DIG_EYE_REACH):
                return False
            if portable_table and SkillTerrain(ex, (cell,), direct=True).name(cell) != k:
                return False
        elif eye_to_block_dist(st, cell) > DIG_EYE_REACH:
            return False
    except Exception:
        return False

    if req_tool and not skip_equip:
        held = bare((((getattr(state, "inventory", None) or {}).get("held") or {}).get("name")) or ((st.get("held") or {}).get("name")))
        if held != req_tool:
            try:
                res_eq = ex.equip(req_tool, slot="hand")
                yield rec("equip", res_eq, item=req_tool, slot="hand", reason="reclaim_station")
            except (Replan, ApiError) as exc:
                code = failure(exc)[0]
                if code in ("interrupted", "dead", "not_connected", "death_loop_cooldown") or "抢占" in str(exc):
                    raise
                return False

    dig_options = {} if dig_retries is None else {"retries": dig_retries}
    if before_dig is not None:
        try:
            ready = yield from before_dig()
        except (Replan, ApiError) as exc:
            if not allow_registered_field or _reclaim_interrupted(ex, epoch, exc):
                raise
            return False
        if not ready:
            return False
        dig_options["stop_on"] = ("hurt", "death")
        if (allow_registered_field or min_picks is not None) and (
            not _reclaim_stance_safe(_state_snap(state)) or not can_reclaim_station(
                state, k, cell, dimension=dim, newly_placed=newly_placed, furnace_emptied=furnace_emptied,
                portable_table=portable_table, allow_registered_field=allow_registered_field, min_picks=min_picks,
            )[0]
        ):
            return False

    before = None
    if check_pickup:
        state.refresh_inventory(ex.client)
        before = state.count(k)
    collect = not check_pickup
    try:
        if allow_registered_field and k in _SMELTING_STATIONS:
            card_hit("C-296", "铁批收空且无活跃租约，单次挖回野炉")
        if check_pickup:
            card_hit("C-919", "拆新放工作台关闭网关自动寻路拾取")
        res_dig = ex.dig(list(cell), collect=collect, **dig_options)
    except (Replan, ApiError) as exc:
        code = failure(exc)[0]
        if code == "protected_region":
            _record_protected_cell(cell, memo_for(state), dim)
        if ((exact_remove and _reclaim_interrupted(ex, epoch, exc))
                or code in ("interrupted", "dead", "not_connected", "death_loop_cooldown") or "抢占" in str(exc)):
            raise
        return False

    if res_dig.get("interrupted_by") or res_dig.get("dimension_changed"):
        yield rec("dig", res_dig, pos=list(cell), collect=collect, item=k, reason="reclaim_station")
        raise Replan("工作站回收中断或切换维度")
    if (exact_remove or check_pickup) and (bare(res_dig.get("dug")) != k or state.world_scope() != scope):
        yield rec("dig", res_dig, pos=list(cell), collect=collect, item=k, reason="reclaim_station")
        return False

    voxel_cache_for(state).invalidate(cell, dimension=dim)
    memo_for(state).remove_station(k, cell, dimension=dim, exact=exact_remove)
    if getattr(ex, "client", None) is not None:
        try:
            if check_pickup:
                state.invalidate_inventory()
            state.refresh_inventory(ex.client)
        except ApiError as exc:
            if not exact_remove or _reclaim_interrupted(ex, epoch, exc):
                raise
    yield rec("dig", res_dig, pos=list(cell), collect=collect, item=k, reason="reclaim_station")
    if before is not None and state.count(k) <= before:
        if not (yield from _recover_station_drop(ex, state, k, before, block_cell(st["pos"]), scope, epoch)):
            yield rec("station_drop_pending", pos=list(cell), item=k, dimension=dim)
            return False
    return True


_TEMP_FACES = ((0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0))
_TEMP_AIR = AIR - {"void_air"}
TEMP_STATION_PASSABLE = _TEMP_AIR | PASSABLE_COVER | {"snow", "grass", "sunflower", "lilac", "rose_bush", "peony"}
_TEMP_SOFT = frozenset({
    "dirt", "coarse_dirt", "rooted_dirt", "grass_block", "sand", "red_sand", "gravel", "clay",
    "mud", "podzol", "mycelium", "snow_block", "moss_block", "pale_moss_block",
})
_TEMP_EXCAVATABLE = SOLID_SUPPORT | _TEMP_SOFT
_TEMP_CELL_MISSES = frozenset({
    "blocked_by_self", "dig_unconfirmed", "no_support", "not_diggable", "occupied",
    "out_of_reach", "place_failed", "protected_region", "unreachable_recent", "use_window_api",
})


class TempStationUnavailable(Replan):
    """Local station failure; not evidence that the goal or area is unreachable."""

    def __init__(self, message, *, nearby_hostile=False, missing_supplies=False):
        super().__init__(message)
        self.nearby_hostile = nearby_hostile
        self.missing_supplies = missing_supplies


class MineTableUnavailable(TempStationUnavailable):
    """No usable local table or safe surface fallback in a mine."""


def require_temp_station_clear(st):
    from .night_shelter import _hostile_dist

    if isinstance(hostile := st.get("nearest_hostile"), Mapping):
        if (distance := _hostile_dist(hostile, st.get("pos"))) is not None and distance <= 3.0:
            raise TempStationUnavailable("近敌在 3 格内，暂停临时工位", nearby_hostile=True)


def _temp_faces(cell):
    x, y, z = cell
    return ((x + dx, y + dy, z + dz) for dx, dy, dz in _TEMP_FACES)


def _temp_solid(name):
    info = BLOCK_TABLE.get(name)
    return info is not None and info.collision == "block" and not info.fluid and name not in TEMP_STATION_PASSABLE


def _temp_wet(block):
    info = BLOCK_TABLE.get(bare(block.get("name")))
    return bool(info and info.fluid) or (block.get("properties") or {}).get("waterlogged") in (True, "true")


def _temp_reachable(ex, st, cell, *, read_block=None):
    return eye_to_block_dist(st, cell) <= TEMP_STATION_REACH and can_reach_block(
        ex, st, cell, reach=TEMP_STATION_REACH, passable=TEMP_STATION_PASSABLE,
        reject_waterlogged=True, read_block=read_block,
    )


def _existing_temp_station(ex, state, st, kind, allowed):
    from .recipes import craft_table_cooling

    dim = state.world_scope()[0]
    cells = set(memo_for(state).stations(kind, dimension=dim))
    found = ex.client.find_blocks(types=[kind], radius=6, limit=24) or {}
    cells.update(block_cell(row["pos"]) for row in found.get("blocks") or () if row.get("pos") is not None)
    nearby = sorted((cell for cell in cells if eye_to_block_dist(st, cell) <= TEMP_STATION_REACH),
                    key=lambda cell: (eye_to_block_dist(st, cell), cell))
    terrain = SkillTerrain(ex, nearby, fresh=True)
    for cell in nearby:
        if (allowed(cell) and not (kind == "crafting_table" and craft_table_cooling(state, cell))
                and _temp_reachable(ex, st, cell, read_block=terrain.block)
                and _verify_station_cell(terrain, state, kind, cell, dim, (kind,))):
            return cell
    return None


def _make_temp_station(ex, state, st, kind, check, reserve_planks, reserve_inputs, ensure_space, *, use_home):
    from .recipes import RECIPES, _craft_needs_empty_slot, _ingredient_items, craft_recipe

    def craft(item, *, qty=1, table=None):
        if ensure_space is not None and _craft_needs_empty_slot(item, state.refresh_inventory(ex.client)):
            yield from ensure_space()
        return (yield from craft_recipe(
            ex, state, item, goal_qty=qty, table_pos=table, allow_slot_clear=ensure_space is None, check_request=check,
        ))

    if kind == "furnace":
        stone, count = RECIPES[kind].ingredients[0]
        if sum(state.count(name) for name in _ingredient_items(stone)) < count:
            raise TempStationUnavailable("临时熔炉缺少 8 块造炉石料", missing_supplies=True)
        yield from temp_station(ex, state, st, work=lambda pos: craft(kind, table=pos),
                               check=check, ensure_space=ensure_space, use_home=use_home)
        return
    if kind != "crafting_table":
        raise TempStationUnavailable(f"背包没有便携 {kind}", missing_supplies=True)

    planks = _ingredient_items("#planks")
    needed = 4 + reserve_planks
    total = sum(state.count(name) for name in planks)
    if total < needed or max(state.count(name) for name in planks) < 4:
        def convertible(name):
            inputs = _ingredient_items(RECIPES[name].ingredients[0][0])
            stock = sum(state.count(log) for log in inputs)
            for ingredient, quantity in reserve_inputs:
                reserved = _ingredient_items(ingredient)
                if any(log in reserved and state.count(log) for log in inputs):
                    stock = min(stock, sum(state.count(log) for log in reserved) - quantity)
            return max(0, stock)

        sources = [(name, RECIPES[name].output, convertible(name)) for name in planks]
        if (total + sum(out * count for _, out, count in sources) < needed
                or max(state.count(name) + out * count for name, out, count in sources) < 4):
            raise TempStationUnavailable(f"临时工作台缺少可用的 {needed} 块木板（含配方预留）", missing_supplies=True)
        # The gateway may reject a table recipe paid with mixed species.
        sources.sort(key=lambda row: (state.count(row[0]) + row[1] * row[2] >= 4, state.count(row[0])), reverse=True)
        for name, out, _ in sources:
            required = max(needed - total, 4 - state.count(name) if max(state.count(p) for p in planks) < 4 else 0)
            count = min(convertible(name), (required + out - 1) // out)
            if count > 0:
                yield from craft(name, qty=state.count(name) + count * out)
                total = sum(state.count(p) for p in planks)
            if total >= needed and max(state.count(p) for p in planks) >= 4:
                break
        else:
            raise TempStationUnavailable("合成临时工作台会消耗目标配方预留材料", missing_supplies=True)
    yield from craft(kind)


def _temp_sites(ex, state, st, allowed, excavate, hand_stone=False, *, slots=None, recess=None):
    from .field import _support_cells
    from .nav import overlaps_player_aabb
    from .night_shelter import shelter_at_stance

    pos = feet_pos(st)
    feet, eye = block_cell(pos), eye_pos(st)
    supports = set(_support_cells(pos))
    reach = TEMP_STATION_REACH
    candidates = slots if slots is not None else product(*(
        range(math.ceil(a - reach - 0.5), math.floor(a + reach - 0.5) + 1) for a in eye
    ))
    cells = [cell for cell in candidates if cell not in supports and eye_to_block_dist(st, cell) <= reach
             and not overlaps_player_aabb(pos, cell) and not _is_protected_cell(cell)]
    cells.sort(key=lambda p: (eye_to_block_dist(st, p), p))
    terrain = SkillTerrain(ex, (p for cell in cells for p in (cell, *_temp_faces(cell))), fresh=True)
    dig_sites = []
    for cell in cells:
        name = terrain.geometry_name(cell)
        if name in TEMP_STATION_PASSABLE:
            if ((name in _TEMP_AIR or excavate and slots is None)
                    and any(_temp_solid(terrain.geometry_name(p)) for p in _temp_faces(cell))
                    and _temp_reachable(ex, st, cell, read_block=terrain.block) and allowed(cell)):
                yield cell, name, False
        elif (excavate and (slots is None or cell == recess) and name in _TEMP_EXCAVATABLE
              and feet[1] <= cell[1] <= feet[1] + 1
              and abs(cell[0] - feet[0]) + abs(cell[2] - feet[2]) == 1):
            dig_sites.append((cell, name))
    if not dig_sites:
        return
    # Do not break a purpose-built shelter seal just to create a recess.
    seals = ()
    if (shelter := shelter_at_stance(state, st)) is not None:
        if shelter.get("kind") == "spawn_shelter":
            from .spawn_shelter import spawn_shelter_shell_cells

            seals = spawn_shelter_shell_cells(block_cell(shelter.get("center") or shelter["pos"]))
        else:
            from .shelter_work import _seal_cells

            seals = _seal_cells(shelter)
    pick = best_pickaxe(state)
    for cell, name in dig_sites:
        if (cell not in seals and (name in _TEMP_SOFT or pick or hand_stone and name == "stone")
                and _temp_reachable(ex, st, cell, read_block=terrain.block) and allowed(cell)):
            yield cell, name, True


def temp_station_site(ex, state, st, *, excavate=True, available=None):
    """Read-only worksite evidence; actions always revalidate the cell."""
    return next((p for p, _, _ in _temp_sites(ex, state, st, available or (lambda _: True), excavate)), None)


def _temp_position(ex, state, st, kind, checked_stance, allowed, excavate, hand_stone, placed, excavation_tool,
                   *, on_carve=None, slots=None, recess=None, check_recess=None, carved=None,
                   attempted=None, foot_level_furnace=False):
    from .field import _fresh_block, _support_cells
    from .nav import overlaps_player_aabb

    dim = state.world_scope()[0]
    epoch = ex._preempt_epoch
    memo = memo_for(state)
    carried = state.count(kind)

    def usable(cell, now):
        feet = feet_pos(now)
        return (not _is_protected_cell(cell) and allowed(cell) and not overlaps_player_aabb(feet, cell)
                and cell not in _support_cells(feet) and _temp_reachable(ex, now, cell))

    def has_anchor(cell):
        if foot_level_furnace:
            x, y, z = cell
            floor = _fresh_block(ex, (x, y - 1, z))
            return (_temp_solid(bare(floor.get("name"))) and not _temp_wet(floor)
                    and is_safe_solid_floor(floor))
        return any(_temp_solid(bare(_fresh_block(ex, p).get("name"))) for p in _temp_faces(cell))

    def usable_recess(faces):
        names = [bare(block.get("name")) for block in faces]
        roof = BLOCK_TABLE.get(names[-1])
        return (any(_temp_solid(name) for name in names) and all(
            name in BLOCK_TABLE and not _temp_wet(block) for name, block in zip(names, faces)
        ) and roof is not None and not roof.falling)

    excavated = False
    for cell, name, dig in _temp_sites(ex, state, st, allowed, excavate, hand_stone, slots=slots, recess=recess):
        if dig and excavated:
            break
        pos = list(cell)
        now = checked_stance()
        if not usable(cell, now):
            continue
        before = _fresh_block(ex, cell)
        if _temp_wet(before):
            continue
        actual = bare(before.get("name"))
        tool = None
        if dig:
            faces = [_fresh_block(ex, p) for p in _temp_faces(cell)]
            if actual != name or before.get("diggable") is False or not usable_recess(faces):
                continue
            if name not in _TEMP_SOFT:
                if excavation_tool is not None:
                    tool = excavation_tool(name)
                    if tool is None:
                        continue
                elif name.endswith("_ore"):
                    from .ore_ledger import pickaxe_for_ore

                    tool = pickaxe_for_ore(state, name)
                    if tool is None:
                        continue
                else:
                    from .mine_return import _exit_conservation_pick

                    tool = _exit_conservation_pick(name, state.inventory) or best_pickaxe(state)
                    if tool is None and not (hand_stone and name == "stone" and all(
                        _temp_solid(bare(b.get("name"))) for p, b in zip(_temp_faces(cell), faces)
                        if p[::2] != block_cell(now["pos"])[::2]
                    )):
                        continue
        elif (actual not in TEMP_STATION_PASSABLE or ((not excavate or slots is not None) and actual not in _TEMP_AIR)
              or not has_anchor(cell)):
            continue

        if dig or actual not in _TEMP_AIR:
            if cell == recess:
                check_recess(cell, digging=True, tool=tool)
            if attempted is not None:
                attempted.add(cell)
            try:
                receipt = ex.dig(pos, collect=False, retries=0, stop_on=("hurt", "death"), tool=tool)
            except (ApiError, Replan) as exc:
                code, _ = failure(exc)
                if code not in _TEMP_CELL_MISSES or _reclaim_interrupted(ex, epoch, exc):
                    raise
                if code == "protected_region":
                    _record_protected_cell(cell, memo, dim)
                yield rec("dig", pos=pos, collect=False, reason="temp_station_site", error_code=code)
                continue
            voxel_cache_for(state).invalidate(cell, dimension=dim)
            excavated |= dig
            if dig and carved is not None and bare(receipt.get("dug")) == name:
                carved.add(cell)
            if cell == recess and bare(receipt.get("dug")) == name:
                card_hit("C-1026", f"低血封口内为随身 {kind} 开凿一格干燥壁龛")
            if bare(receipt.get("dug")) == "snow" and receipt.get("warning") == "no proper tool: block drops nothing":
                card_hit("C-1111", "临时工位清雪回执记录不拾取，适用工具告警豁免")
            yield rec("dig", receipt, pos=pos, collect=False, reason="temp_station_site")
            if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
                raise Replan("临时工位清理中断") from ApiError("interrupted", extra=receipt)
            if tool is not None and receipt.get("tool") is not None and bare(receipt["tool"]) != tool:
                raise Replan(f"临时工位开凿未使用指定工具 {tool}")
            now = checked_stance()
            if dig and not usable_recess([_fresh_block(ex, p) for p in _temp_faces(cell)]):
                raise Replan("开凿临时工位后相邻方块变动，停止放置")
            if not usable(cell, now) or bare(_fresh_block(ex, cell).get("name")) not in _TEMP_AIR or not has_anchor(cell):
                continue
            if dig and on_carve is not None:
                on_carve()

        if cell == recess:
            check_recess(cell)
        if attempted is not None:
            attempted.add(cell)
        if foot_level_furnace:
            card_hit("C-1585", f"常规炉位不可用，尝试脚旁实底炉位 {cell}")

        try:
            receipt = ex.place(kind, pos=pos, retries=0, stop_on=("hurt", "death"))
        except (ApiError, Replan) as exc:
            code, extra = failure(exc)
            if (code not in _TEMP_CELL_MISSES | {"timeout", "read_timeout"} or extra.get("interrupted_by")
                    or _reclaim_interrupted(ex, epoch, exc)):
                raise
            if code == "protected_region":
                _record_protected_cell(cell, memo, dim)
            receipt = {"confirmed_after_error": code}
        voxel_cache_for(state).invalidate(cell, dimension=dim)
        if receipt.get("interrupted_by") or receipt.get("dimension_changed"):
            yield rec("place", receipt, item=kind, pos=pos, reason="temp_station")
            raise Replan("临时工位放置中断") from ApiError("interrupted", extra=receipt)

        confirmed = bare(_fresh_block(ex, cell).get("name")) == kind
        if confirmed and bare(receipt.get("placed")) == kind and receipt.get("pos") == pos:
            owned = True
        else:
            state.invalidate_inventory()
            state.refresh_inventory(ex.client)
            owned = state.count(kind) < carried
        if owned and confirmed:
            placed.append(cell)
            record_placed_station(state, kind, cell, dimension=dim, scope="field")
            if dig:
                card_hit("C-981", f"没有可放空格，单格开凿并放置临时 {kind}")
        yield rec("place", receipt, item=kind, pos=pos, reason="temp_station")
        if confirmed and owned:
            return cell
        if owned:
            raise Replan(f"放置临时 {kind} 后数量变化但未确认方块")
    raise TempStationUnavailable(f"4 格内未能放置临时 {kind}")


def _extend_temp_table(ex, state, st, check, allowed, reuse, placed):
    origin = feet_pos(st)
    for path in extended_fixture_paths(ex, st):
        lane = {p for step in path for p in (step, raised(step, 1), raised(step, -1))}

        def permitted(cell):
            return cell not in lane and within_fixture_radius(origin, cell) and allowed(cell)

        preview = {**st, "pos": foot_center(path[-1]), "sneaking": False}
        existing = _existing_temp_station(ex, state, preview, "crafting_table", permitted) if reuse else None
        site = None if existing is not None else next(
            (cell for cell, _, _ in _temp_sites(ex, state, preview, permitted, False)), None,
        )
        if existing is None and site is None:
            continue
        if not (yield from move_to_fixture_stance(ex, path, check)):
            break
        now = check()
        if existing is not None:
            if (cell := _existing_temp_station(ex, state, now, "crafting_table", permitted)) is not None:
                card_hit("C-1231", "扩搜八格，从已核验干地接近并复用工作台")
                return cell
            break
        try:
            cell = yield from _temp_position(ex, state, now, "crafting_table", check, permitted, False, False,
                                             placed, None, slots=(site,))
        except TempStationUnavailable as exc:
            if exc.nearby_hostile:
                raise
            break
        card_hit("C-1231", "原地无落点，扩搜八格并在已核验干地放置工作台")
        return cell
    raise TempStationUnavailable("8 格内未能安全放置临时 crafting_table")


def _reclaim_temp_station(ex, state, kind, cell, scope, epoch, checked_stance, *,
                          check_recess=None, preserve_shelter_exit=False):
    from .field import _fresh_block, _support_cells
    from .furnace import _take_with_space
    from .mine_shelter import mine_plug_pick, mine_shelter_at_stance
    from .night_shelter import shelter_at_stance
    from .windows import window_section, window_view

    dim = scope[0]
    memo = memo_for(state)
    book = lease_book_for(state) if kind in _SMELTING_STATIONS else None

    def reserved():
        camp_pos = (memo.get_camp(dimension=dim) or {}).get("furnace" if book is not None else kind)
        return (camp_pos is not None and block_cell(camp_pos) == cell) or (
            book is not None and book.get_lease(cell, dimension=dim) is not None
        )

    def check():
        now = checked_stance()
        if (now.get("on_ground") is False
                or any(now.get(key) for key in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))
                or reserved() or cell in _support_cells(feet_pos(now)) or not _temp_reachable(ex, now, cell)
                or bare(_fresh_block(ex, cell).get("name")) != kind):
            raise TempStationUnavailable(f"临时 {kind} 不再可原地回收")
        return now

    if reserved() or bare(_fresh_block(ex, cell).get("name")) != kind:
        return
    tool = None
    if book is not None:
        state.refresh_inventory(ex.client)
        if (tool := best_pickaxe(state)) is None:
            return
        check()
        target = {"pos": list(cell)}
        view = yield from window_view(ex, target)
        sections = view.get("sections") or {}
        if (bare(view.get("window")) not in _SMELTING_STATIONS or not {"input", "fuel", "output"} <= sections.keys()
                or window_section(view, "input") or window_section(view, "output")):
            return
        if fuel := window_section(view, "fuel"):
            if len(fuel) != 1:
                return
            row = fuel[0]
            check()
            yield from _take_with_space(ex, state, target, view, "fuel", bare(row.get("name")), row["count"],
                                        check_safety=check)
            check()
            view = yield from window_view(ex, target)
            if any((view.get("sections") or {}).get(slot) != [] for slot in ("input", "output", "fuel")):
                return
    now = check()
    state.refresh_inventory(ex.client)
    if book is not None and (shelter := (shelter_at_stance if preserve_shelter_exit
                                        else mine_shelter_at_stance)(state, now)) is not None:
        # Furnace pickup is optional; preserve enough uses to reopen the recorded exit.
        spare_tool = mine_plug_pick(state, (shelter.get("exit_pick_uses") or 0) + 1)
        if spare_tool is None:
            card_hit("C-1083", "保留矿道出口耐久，不拆临时炉")
            return
        if spare_tool != tool:
            card_hit("C-1083", f"改用有余量的 {spare_tool} 回收临时炉")
        tool = spare_tool
    before = state.count(kind)
    pos = list(cell)
    if check_recess is not None:
        check_recess(cell, reclaim=True)
    try:
        receipt = ex.dig(pos, collect=True, tool=tool, stop_on=("hurt", "death"), retries=0)
    except (ApiError, Replan) as exc:
        code, extra = failure(exc)
        if code != "dig_unconfirmed" or extra.get("interrupted_by") or _reclaim_interrupted(ex, epoch, exc):
            raise
        receipt = {"error_code": code}
    interrupted = (receipt.get("interrupted_by") or receipt.get("dimension_changed")
                   or state.world_scope() != scope or ex._preempt_epoch != epoch)
    removed = bare(receipt.get("dug")) == kind and not interrupted
    missing = False
    if not interrupted:
        voxel_cache_for(state).invalidate(cell, dimension=dim)
        if not removed:
            actual = bare(_fresh_block(ex, cell).get("name"))
            interrupted = state.world_scope() != scope or ex._preempt_epoch != epoch
            missing = bool(actual) and actual != kind and not interrupted
            if missing:
                card_hit("C-1086", "临时工位拆除未确认，复查原方块已不存在后清账")
    if removed or missing:
        memo.remove_station(kind, cell, dimension=dim, exact=True)
        shelter = state.get_sealed_shelter()
        stations = shelter.get("work_stations", {}) if shelter else {}
        if stations.get(kind) == cell:
            state.set_sealed_shelter({**shelter, "work_stations": {k: p for k, p in stations.items() if k != kind}})
    yield rec("dig", receipt, pos=pos, item=kind, reason="temp_station_reclaim")
    if interrupted:
        raise Replan("临时工位回收中断") from ApiError("interrupted", extra=receipt)
    if removed:
        state.invalidate_inventory()
        state.refresh_inventory(ex.client)
        if state.count(kind) <= before and not (yield from _recover_station_drop(
                ex, state, kind, before, block_cell(now["pos"]), scope, epoch, check=checked_stance)):
            yield rec("station_drop_pending", pos=pos, item=kind, dimension=dim)
    return removed or missing


def _shelter_room_interior(info):
    """Cells the sealed shelter already treats as its protected interior."""
    x, y, z = block_cell(info["pos"])
    inside = {(x, y, z), (x, y + 1, z)}
    for key in ("work_air", "mine_cells", "exit_cells", "breach_plugs", "bed_recess_air"):
        inside.update(info.get(key, ()))
    return inside


def _fill_open_station_recess(ex, state, cell, scope, epoch):
    """Plug a carved station niche that opens the sealed shelter to the outside.

    A niche fully enclosed by solid blocks except the interior face is a useful work
    recess and stays open. One with any exposed face is a hole a mob can climb through.
    """
    from .field import _fresh_block, _support_cells
    from .nav import overlaps_player_aabb
    from .night_shelter import shelter_at_stance
    from .shelter_terrain import point_blocks

    if state.world_scope() != scope or ex._preempt_epoch != epoch:
        return
    now = state.refresh_status(ex.client, max_age_s=0)
    if now.get("ready") is False or now.get("alive") is False:
        return
    info = shelter_at_stance(state, now)
    if info is None or info.get("kind") == "mine" or info.get("opening"):
        return
    inside = _shelter_room_interior(info)
    faces = tuple(_temp_faces(cell))
    try:
        blocks = point_blocks(ex.client, faces, force=True)
    except ApiError:
        return
    if all(neighbour in inside or _temp_solid(bare(blocks.get(neighbour, {}).get("name")))
           for neighbour in faces):
        return
    feet = feet_pos(now)
    if not _temp_reachable(ex, now, cell) or overlaps_player_aabb(feet, cell) or cell in _support_cells(feet):
        return
    actual = bare(_fresh_block(ex, cell).get("name"))
    if _temp_solid(actual):
        return
    state.refresh_inventory(ex.client)
    item = next((name for name in PLACEABLE_BLOCKS if state.count(name) > 0), None)
    if item is None:
        state.set_sealed_shelter({**info, "wall_gap": list(cell), "seal_unverified": True})
        card_hit("C-1541", "临时工位回收后洞壁壁龛仍开放且无垫块，标记封口未封严待重封")
        return
    try:
        receipt = ex.place(item, pos=list(cell), retries=0, stop_on=("hurt", "death"))
    except (ApiError, Replan) as exc:
        if _reclaim_interrupted(ex, epoch, exc):
            raise
        state.set_sealed_shelter({**info, "wall_gap": list(cell), "seal_unverified": True})
        card_hit("C-1541", f"临时工位回收后回填洞壁失败 {failure(exc)[0]}，标记封口未封严待重封")
        return
    yield rec("place", receipt, item=item, pos=list(cell), reason="temp_station_backfill")
    if (receipt.get("interrupted_by") or receipt.get("dimension_changed")
            or bare(receipt.get("placed")) != item):
        state.set_sealed_shelter({**info, "wall_gap": list(cell), "seal_unverified": True})
        card_hit("C-1541", "临时工位回收后回填未确认，标记封口未封严待重封")
        return
    card_hit("C-1541", f"临时工位回收后已回填开放洞壁 {cell}，封口恢复")


def temp_station(ex, state, st, kind="crafting_table", *, work, reuse=True, available=None,
                 excavate=True, check=None, reserve_planks=0, ensure_space=None, hand_stone=False,
                 excavation_tool=None, reserve_inputs=(), on_carve=None, slots=None, extend=False, use_home=True,
                 shelter_furnace_fallback=False):
    """Run ``work(cell)`` in reach, reclaiming only blocks owned by this invocation.

    ``extend`` permits one short dry approach for an outdoor table, not longer placement reach.
    ``use_home=False`` keeps a field fallback out of reserved home fixtures.
    ``shelter_furnace_fallback`` permits one off-route foot-level recess after a placement miss.
    """
    # An explicit slot set is for placing a carried station in a known work area.
    from .home_room import active_home, ensure_home_fixture
    from .mine_shelter import KIND as MINE_SHELTER
    from .mine_shelter import mine_work_ready
    from .night_shelter import DEEP_MINE_NO_FOOD_MINE_FLOOR, deep_sealed_mine, shelter_at_stance
    from .recipes import craft_table_cooling
    from .shelter_work import (
        _RECESS_STATIONS, _can_make_mine_furnace_recess, _make_mine_station_recess, _mine_station_slots, _room,
        _station_recess, check_shelter_station_recess, low_health_station_work,
        require_shelter_worksite,
    )

    if kind != "crafting_table" and kind not in _SMELTING_STATIONS:
        raise ValueError(f"不支持的临时工位：{kind}")
    allowed = available or (lambda _: True)
    scope, epoch = state.world_scope(), ex._preempt_epoch
    health, hurt_at = state.hp, state.last_hurt_at
    mine_table = kind == "crafting_table" and (info := shelter_at_stance(state, st)) is not None and (
        info.get("kind") == MINE_SHELTER
    )
    carve_mine_table = mine_table and excavate
    origin = block_cell(st["pos"]) if mine_table else None

    def checked_stance():
        now = state.refresh_status(ex.client, max_age_s=0)
        if (state.world_scope() != scope or ex._preempt_epoch != epoch
                or now.get("ready") is False or now.get("alive") is False
                or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("临时工位被安全调度抢占或会话变化")
        if state.hp < health or state.last_hurt_at > hurt_at:
            raise Replan("临时工位受到伤害，交还安全调度") from ApiError("interrupted", "hurt", {"cause": "hurt"})
        food = now.get("food", 20)
        if type(food) in (int, float) and food < DEEP_MINE_NO_FOOD_MINE_FLOOR and deep_sealed_mine(state, now):
            raise Replan("封口矿道饱食不足八，只可使用现有工位，不设置或回收临时工位")
        require_temp_station_clear(now)
        if mine_table:
            now, current = require_shelter_worksite(ex, state)
            if block_cell(now["pos"]) != origin or current.get("kind") != MINE_SHELTER:
                raise Replan("矿道合成工位的已核验站位发生变化")
        if check is not None:
            check()
        return now

    def cleanup(cell):
        if state.world_scope() != scope or ex._preempt_epoch != epoch:
            return
        try:
            removed = yield from _reclaim_temp_station(
                ex, state, kind, cell, scope, epoch, checked_stance,
                check_recess=check_recess if cell == recess else None,
                preserve_shelter_exit=shelter_furnace_fallback,
            )
        except (ApiError, Replan) as exc:
            if _reclaim_interrupted(ex, epoch, exc):
                raise
            yield rec("temp_station_retained", item=kind, pos=list(cell), error_code=failure(exc)[0])
            return
        if removed and cell in carved:
            yield from _fill_open_station_recess(ex, state, cell, scope, epoch)

    st = checked_stance()
    room = active_home(state, st)
    if use_home and room is not None and room.contains(st.get("pos")) and kind == "crafting_table":
        cell = room.crafting_table
        if allowed(cell) and slots is None and not craft_table_cooling(state, cell):
            if block_cell(st["pos"]) == room.stand:
                cell = yield from ensure_home_fixture(ex, state, room, kind, reserve_planks=reserve_planks)
            else:
                terrain = SkillTerrain(ex, (cell,), fresh=True)
                if (not _temp_reachable(ex, st, cell, read_block=terrain.block)
                        or not _verify_station_cell(terrain, state, kind, cell, scope[0], (kind,))):
                    cell = None
            if cell is not None:
                checked_stance()
                card_hit("C-1241", "室内合成直接用预留工作台，不使用临时工位回收路径")
                return (yield from work(cell))
        raise TempStationUnavailable("当前室内站位不能使用预留工作台", missing_supplies=True)
    if not use_home and room is not None:
        reserved = {room.crafting_table, room.furnace, room.chest, room.bed_foot, room.bed_head}
        reserved.update(room.cell(depth, dy=dy) for depth in (-1, 0, 1) for dy in (0, 1))
        field_allowed = allowed
        allowed = lambda cell: cell not in reserved and field_allowed(cell)
        if room.contains(st.get("pos")):
            card_hit("C-1337", "现场临时工位避开据点预留格，且不破坏据点墙面")
            excavate = False
    if reuse and (cell := _existing_temp_station(ex, state, st, kind, allowed)) is not None:
        checked_stance()
        return (yield from work(cell))
    state.refresh_inventory(ex.client)
    if mine_table:
        slots = _mine_station_slots(state, st, info)
        excavate = False
        if not slots and not (carve_mine_table and mine_work_ready(
            state, st, info, client=ex.client, table_recess=True,
        )):
            card_hit("C-1337", "缺台位且不满足安全开凿条件，保留矿道封口")
            raise MineTableUnavailable("矿道内没有已核验的离路工作台位，也不满足安全开凿条件")
    if slots is not None and not mine_table and not state.count(kind):
        raise TempStationUnavailable(f"背包没有便携 {kind}", missing_supplies=True)
    recess = None
    check_recess = None
    if (info := shelter_at_stance(state, st)) is not None and low_health_station_work(st, info):
        recess = info.get("station_recess") if kind in _RECESS_STATIONS and state.count(kind) else None
        _, reserved = _room(info)
        slots = set(info.get("work_air", ())) - reserved
        if recess is not None:
            slots.add(recess)

            def check_recess(cell, **action):
                check_shelter_station_recess(ex, state, cell, kind=kind, **action)

        excavate = recess is not None
    if not state.count(kind):
        try:
            yield from _make_temp_station(
                ex, state, st, kind, checked_stance, reserve_planks, reserve_inputs, ensure_space, use_home=use_home,
            )
        except TempStationUnavailable as exc:
            if mine_table and exc.missing_supplies:
                card_hit("C-1337", "封口矿道缺造台木料，不开凿或拆封")
                raise MineTableUnavailable(str(exc), missing_supplies=True) from exc
            raise
        st = checked_stance()
    placed = []
    carved: set[tuple[int, int, int]] = set()
    attempted = set() if shelter_furnace_fallback else None

    def position_station(now, candidates, *, permit=allowed, cut=excavate, niche=recess, verify=check_recess,
                         foot_level_furnace=False):
        return (yield from _temp_position(
            ex, state, now, kind, checked_stance, permit, cut, hand_stone, placed, excavation_tool,
            on_carve=on_carve, slots=candidates, recess=niche, check_recess=verify, carved=carved,
            attempted=attempted, foot_level_furnace=foot_level_furnace,
        ))

    def position_mine_table():
        if slots:
            try:
                return (yield from position_station(st, slots))
            except TempStationUnavailable as exc:
                if exc.nearby_hostile or placed:
                    raise
        now = checked_stance()
        live = shelter_at_stance(state, now)
        if carve_mine_table and mine_work_ready(state, now, live, client=ex.client, table_recess=True):
            carved = yield from _make_mine_station_recess(ex, state, now, live, kind=kind, available=allowed)
            now = checked_stance()
            if candidates := _mine_station_slots(state, now, carved) - slots:
                if on_carve is not None:
                    on_carve()
                try:
                    return (yield from position_station(now, candidates))
                except TempStationUnavailable as exc:
                    if exc.nearby_hostile or placed:
                        raise
        card_hit("C-1337", "封口矿道无可放台的安全侧凹，交还调度")
        raise MineTableUnavailable("矿道内没有已核验的离路工作台位")

    def position_shelter_furnace(miss):
        nonlocal recess, check_recess
        now = checked_stance()
        if (now.get("on_ground") is not True
                or any(now.get(key) for key in ("in_water", "submerged", "in_lava", "in_vehicle", "on_fire"))):
            raise miss
        if (live := shelter_at_stance(state, now)) is None or not live.get("cap"):
            raise miss
        _, reserved = _room(live)
        reserved.add(tuple(live["cap"]))
        dim = scope[0]
        memo = memo_for(state)

        def permit(cell):
            return cell not in reserved and not memo.is_blocked(cell, dimension=dim) and allowed(cell)

        x, y, z = block_cell(now["pos"])
        candidates = {(x - 1, y, z), (x + 1, y, z), (x, y, z - 1), (x, y, z + 1)}
        candidates.difference_update(attempted)
        try:
            cell = yield from position_station(now, candidates, permit=permit, cut=False, niche=None,
                                               foot_level_furnace=True)
        except TempStationUnavailable as exc:
            if exc.nearby_hostile or placed or carved:
                raise
            now = checked_stance()

            def untried(cell):
                return cell not in attempted and permit(cell)

            if live.get("kind") == MINE_SHELTER:
                if not _can_make_mine_furnace_recess(state, now, live):
                    raise miss
                opened = yield from _make_mine_station_recess(ex, state, now, live, kind=kind, available=untried)
                now = checked_stance()
                candidates = _mine_station_slots(state, now, opened) - set(live["work_air"])
                cell = yield from position_station(now, candidates, permit=untried, cut=False, niche=None,
                                                   foot_level_furnace=True)
            else:
                niche = _station_recess(ex, state, now, live, expected_air=False, foot_only=True, available=untried)
                if niche is None:
                    raise miss

                def verify(cell, **action):
                    check_shelter_station_recess(ex, state, cell, kind=kind, fallback=True, **action)

                recess, check_recess = niche, verify
                cell = yield from position_station(now, (niche,), permit=permit, cut=True, niche=niche,
                                                   verify=verify, foot_level_furnace=True)
        return cell

    try:
        try:
            cell = yield from (position_mine_table() if mine_table else position_station(st, slots))
        except TempStationUnavailable as exc:
            if shelter_furnace_fallback and not exc.nearby_hostile and not exc.missing_supplies and not placed:
                cell = yield from position_shelter_furnace(exc)
            elif (extend and kind == "crafting_table" and slots is None and excavate
                    and shelter_at_stance(state, st) is None and not exc.nearby_hostile and not placed):
                cell = yield from _extend_temp_table(ex, state, checked_stance(), checked_stance, allowed, reuse, placed)
            else:
                raise
        now = checked_stance()
        if mine_table and placed:
            live = shelter_at_stance(state, now)
            state.set_sealed_shelter({**live, "work_stations": {**live.get("work_stations", {}), kind: cell}})
        result = yield from work(cell)
        if placed and result is not False:
            card_hit("C-981", f"完成临时 {kind} 作业，交回收")
    except (ApiError, Replan) as exc:
        if placed and not _reclaim_interrupted(ex, epoch, exc):
            yield from cleanup(placed[0])
        raise
    # Do not emit actions on GeneratorExit; safety owns the executor on abort.
    if placed:
        yield from cleanup(cell)
    return result
