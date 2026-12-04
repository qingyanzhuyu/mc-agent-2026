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
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Optional

from ..cardhit import card_hit
from ..client import ApiError
from ..runtime import Replan
from .base import failure, rec
from .camp_plan import _PLAIN_STACK_FIELDS, empty_slot_count
from .furnace_lease import lease_book_for
from .items import PICKAXE_ORDER, SOLID_SUPPORT, SkillTerrain, bare, best_axe, best_pickaxe, norm_dim, stack_remaining_durability
from .sightline import DIG_EYE_REACH, block_cell, can_reach_block, eye_to_block_dist, feet_pos
from .voxel_cache import voxel_cache_for
from .world_memo import BED_BLOCKS, CATEGORY_BLOCKS, memo_for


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


def _norm_dim(state: Any, dimension: Optional[str]) -> str:
    return norm_dim(dimension or _state_snap(state).get("dimension")).lower()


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
    dim = _norm_dim(state, dimension)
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
    dim = _norm_dim(state, dimension)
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
    dim = _norm_dim(state, dimension)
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
    dim = _norm_dim(state, dimension)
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


def _recover_crafting_table(ex, state, before, origin, scope, epoch):
    from .combat_control import dry_combat_stance
    from .food_forage import collect_visible_drops, forage_move
    from .mining import dry_footing

    def check_scope():
        if (ex._preempt_epoch != epoch or state.world_scope() != scope
                or (state.safety_intent or {}).get("severity") == "urgent"):
            raise Replan("工作台掉落复核被抢占或原世界已变化")

    check_scope()
    card_hit("C-842", "拆下工作台未确认入包，等 0.3 秒后复读背包")
    sleep(0.3)
    check_scope()
    state.invalidate_inventory()
    state.refresh_inventory(ex.client)
    if state.count("crafting_table") > before:
        return True

    deadline = monotonic() + 2.0
    approached = False

    def approach(drop):
        nonlocal approached
        st = _state_snap(state)  # collect_visible_drops just refreshed status for the scan.
        feet = feet_pos(st)
        if (block_cell(feet) != origin or math.dist(feet, drop) > (1.6 if approached else 2.0)
                or st.get("on_ground") is not True or not _reclaim_stance_safe(st)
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
        card_hit("C-842", "在已核实承重的原脚格内靠近工作台掉落")
        yield from forage_move(ex, dest, rng=0, timeout=timeout, reason="reclaim_station_pickup",
                               stop_on=("hurt", "death"))
        return True  # Even a failed move can pick up the item en route.

    # Re-scan once if the first approach missed: the drop may have shifted as it landed.
    for _ in range(2):
        yield from collect_visible_drops(ex, state, {"crafting_table"}, deadline=deadline,
                                         radius=2, max_targets=1, approach=approach)
        check_scope()
        if state.count("crafting_table") > before:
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

    dim = _norm_dim(state, dimension)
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
        if not (yield from _recover_crafting_table(ex, state, before, block_cell(st["pos"]), scope, epoch)):
            yield rec("station_drop_pending", pos=list(cell), item=k, dimension=dim)
            return False
    return True
